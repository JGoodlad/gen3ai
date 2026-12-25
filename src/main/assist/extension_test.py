"""The extension: its own JavaScript tests, its tables and manifest, its words against the prober's, and its rows
against the live client's. Node only; no browser and no network beyond this machine."""
from __future__ import annotations

import base64
import gzip
import hashlib
import json
import re
import subprocess
import threading
import zipfile
from typing import Any, Dict, List

import numpy as np
import pytest

from main.assist import package, tables
from main.assist import service as S
from utils.paths import repo_path, src_path

HERE = src_path("main", "assist")
EXT = HERE / "extension"


def node(*args: str, stdin: str = "") -> str:
    r = subprocess.run(["node", *args], input=stdin, capture_output=True, text=True, timeout=180)
    assert r.returncode == 0, r.stdout[-4000:] + r.stderr[-4000:]
    return r.stdout


def test_the_javascript_tests_pass():
    out = node("--test", *map(str, sorted((HERE / "js_tests").glob("*.test.mjs"))))
    assert int(re.search(r"# pass (\d+)", out).group(1)) >= 18 and "# fail 0" in out


def test_the_tables_are_what_the_repo_says():
    assert tables.TABLES_PATH.read_text() == tables.dumps(tables.build_tables()), "python -m main.assist.tables --write"


def test_the_manifest_grants_little_and_runs_only_its_own_code():
    m = json.loads((EXT / "manifest.json").read_text())
    digest = hashlib.sha256(base64.b64decode(m["key"])).hexdigest()[:32]
    assert "".join(chr(97 + int(c, 16)) for c in digest) == S.EXTENSION_ID
    assert set(m["permissions"]) == {"offscreen", "unlimitedStorage"} and "host_permissions" not in m
    assert m["content_security_policy"]["extension_pages"].startswith("script-src 'self' 'wasm-unsafe-eval';")
    sites = {x for c in m["content_scripts"] for x in c["matches"]}
    from main.assist.demo import PAGE_PORT
    assert sites == {"*://play.pokemonshowdown.com/*", "*://*.psim.us/*", f"http://*:{PAGE_PORT}/*"}
    for p in (*EXT.glob("*.js"), *EXT.glob("*.html")):
        t = p.read_text()
        assert not re.search(r"(src|from|import\()\s*=?\s*['\"]https?:", t), f"{p.name} loads code from elsewhere"
        assert not re.search(r"\binnerHTML\b|\beval\(|new Function", t), p.name


def test_the_extension_never_starts_a_game_or_chats():
    """The only thing it ever writes to the socket is autoplay's /choose, and only through the one send."""
    core = (EXT / "core.js").read_text()
    assert re.findall(r"t: 'send'.*", core) == [next(ln.strip().split("page.port.postMessage({ ")[1] for ln in core.splitlines()
                                                    if "t: 'send'" in ln)]
    assert "|/choose ${best.token}" in core
    for p in EXT.glob("*.js"):
        for cmd in ("/search", "/challenge", "/accept", "/pm", "/msg", "/join", "/trn"):
            assert cmd not in p.read_text(), (p.name, cmd)


def test_the_zip_holds_exactly_the_extension_and_rebuilds_the_same(tmp_path):
    a, b = tmp_path / "a.zip", tmp_path / "b.zip"
    vendor = tmp_path / "vendor"
    (vendor / "ort").mkdir(parents=True)
    (vendor / "ort" / "x.wasm").write_bytes(b"w")
    names = package.build(a, vendor)
    package.build(b, vendor)
    assert a.read_bytes() == b.read_bytes() and "gen3ai-addon/vendor/ort/x.wasm" in names
    assert not [n for n in package.build(b, tmp_path / "none") if "vendor" in n]
    assert "gen3ai-addon/manifest.json" in names and not [n for n in names if "test" in n or n.endswith("package.json")]
    with zipfile.ZipFile(a) as z:
        m = json.loads(z.read("gen3ai-addon/manifest.json"))
    want = [m["background"]["service_worker"], m["options_ui"]["page"], *m["icons"].values(),
            *(j for c in m["content_scripts"] for j in c["js"])]
    assert all(f"gen3ai-addon/{f}" in names for f in want)


def _arrays(z: Any, k: int) -> Dict[str, np.ndarray]:
    return {n.split("/", 1)[1]: z[n] for n in z.files if n.startswith(f"{k}/")}


def _capture(rows: List[Dict[str, np.ndarray]]) -> Dict[str, Any]:
    """The prober's capture dict (``model_capture.capture``) over the same arrays: what its views read."""
    import torch

    from agents.model.damage_tables import _hp_typed_nums
    from agents.observation.belief_labels import HP_TYPE_NAMES
    from main.prober.model import ObsOffsets, ProbeModel
    from main.prober.model_capture import HP_TYPE_TOP, ITEM_BELIEF_TOP, MOVE_BELIEF_TOP, NATURE_BELIEF_TOP, _topk
    from agents.observation import constants as OC
    from agents.observation.state_encoder import Gen3ObservationEncoder, load_mappings

    st = lambda n: np.stack([r[n] for r in rows])                      # noqa: E731
    k = rows[0]["intent_p"].shape[0] - 8
    cap: Dict[str, Any] = {
        "intent_p": st("intent_p"), "intent_live": st("intent_live"), "intent_cand": st("intent_cand"), "intent_k": k,
        "seat_revealed": st("seat_revealed"), "slot_is_hyp": st("slot_is_hyp"), "slot_pi": st("slot_pi")}
    p = torch.as_tensor(st("move_p"))
    hp = torch.tensor(list(_hp_typed_nums()))
    typed = p.index_select(-1, hp)
    col = p.clone()
    col[..., hp] = 0.0
    col[..., 237] = typed.sum(-1).clamp(max=1.0)
    v, i, fl = _topk(col, MOVE_BELIEF_TOP)
    sv, si, _ = _topk(typed / typed.sum(-1, keepdim=True).clamp_min(1e-12), HP_TYPE_TOP)
    iv, ii, ifl = _topk(torch.as_tensor(st("item_p")), ITEM_BELIEF_TOP)
    nv, ni, _ = _topk(torch.as_tensor(st("nature_p")), NATURE_BELIEF_TOP)
    cap.update({"belief_move_nums": i.numpy(), "belief_move_p": v.numpy(), "belief_move_floor": fl.numpy(),
                "belief_move_hp_type": si.numpy(), "belief_move_hp_type_p": sv.numpy(), "belief_item_nums": ii.numpy(),
                "belief_item_p": iv.numpy(), "belief_item_floor": ifl.numpy(), "belief_spread": st("spread"),
                "belief_nature_nums": ni.numpy(), "belief_nature_p": nv.numpy(), "hp_type_names": list(HP_TYPE_NAMES)})
    enc = Gen3ObservationEncoder(load_mappings())
    pm = ProbeModel(None, ObsOffsets.from_encoder(enc), pokemon_encoder=enc.pokemon_encoder, our_team_off=OC.OFFSET_OUR_TEAM,
                    opp_team_off=OC.OFFSET_OPP_TEAM)
    facts = [pm.opp_slot_facts(r["row"]) for r in rows]
    cap["teams"] = [pm.team_species(r["row"]) for r in rows]
    cap["opp_active"] = [f["active"] for f in facts]
    cap["opp_revealed_moves"] = [f["revealed_moves"] for f in facts]
    return cap


def test_the_panels_words_are_the_probers():
    """``decode.js`` against ``intent_view`` / ``scouting_view`` on real decisions: names, order, seen marks, numbers."""
    from main.prober.engine.readout import intent_view
    from main.prober.engine.scouting import scouting_view
    z = np.load(HERE / "testdata" / "readout.npz")
    rows = [_arrays(z, k) for k in range(6)]
    enc = [{"row": S.encode_arrays({"r": r["row"].astype(np.float32)})["r"],
            "outputs": S.encode_arrays({n: v for n, v in r.items() if n not in ("row", "mask")})} for r in rows]
    got = json.loads(node(str(HERE / "js_tests" / "decode.mjs"), stdin=json.dumps(enc)))
    cap = _capture(rows)
    revealed = 0
    for i, g in enumerate(got):
        want = sorted(intent_view(cap, i, None)["candidates"], key=lambda c: -c["p"])
        assert [(c["id"], c["seen"]) for c in want] == [(c["id"], c["seen"]) for c in g["intent"]]
        assert np.allclose([c["p"] for c in want], [c["p"] for c in g["intent"]], atol=1e-9)
        assert abs(sum(c["p"] for c in g["intent"]) - 1) < 1e-5
        w = scouting_view(cap, i)
        assert g["team"]["hidden"] == w["unseen"]["n"]
        pi = rows[i]["species_pi"]
        assert abs(sum(r["p"] for r in g["team"]["rows"]) + g["team"]["rest"] - w["unseen"]["n"]) < 1e-3
        for r in g["team"]["rows"][:3]:
            assert r["p"] == pytest.approx(float(np.sort(pi)[::-1][g["team"]["rows"].index(r)]))
        by = {m["id"]: m for m in w["mons"]}
        assert set(by) == {m["id"] for m in g["mons"]} and g["mons"][0]["active"] == w["mons"][0]["active"]
        for m in g["mons"]:
            t = by[m["id"]]
            revealed += 1
            assert sorted(x["id"] for x in m["seen"]) == sorted(cap["opp_revealed_moves"][i][m["slot"]])
            top = {x["id"]: x["p"] for x in t["moves"]}
            ours = {x["id"]: x["p"] for x in g["belief"][m["slot"]]}
            for mid, p in top.items():                 # equal probabilities (shown moves, all 1) have no order to compare
                assert p < 0.02 or ours[mid] == pytest.approx(p, abs=6e-4), mid
            for x in m["guesses"]:
                assert x["id"] not in {y["id"] for y in m["seen"]} and x["p"] == pytest.approx(top[x["id"]], abs=6e-4)
            if not m["item"]["seen"]:
                assert [x["name"] for x in m["item"]["guesses"]] == [x["name"] for x in t["item"]]
            assert [x["name"] for x in m["nature"]] == [x["name"] for x in t["spread"]["nature"]][:2]
            assert m["stats"]["spe"] == pytest.approx(t["spread"]["stats"]["spe"], abs=0.06)
            assert m["range"]["spe"] == t["spread"]["range"]["spe"]
    assert revealed > 10


@pytest.mark.integration
def test_the_addons_rows_are_the_live_clients(tmp_path, monkeypatch):
    """One recorded battle: the page's messages through the extension's session and the box == ``LiveBattle``, every
    decision's frame byte for byte, across page reloads and a lost reader."""
    from main.assist.e2e.live_parity import check_battle
    from main.live.halt import HALT_ENV, read_halt
    monkeypatch.setenv(HALT_ENV, str(tmp_path / "halt.json"))
    monkeypatch.setattr(S, "catalogue_key", lambda: ())
    rec = json.loads(gzip.decompress((HERE / "testdata" / "battle.json.gz").read_bytes()))
    svc = S.Service("none", [], engine=object())
    srv = S.AssistServer(svc, host="127.0.0.1", port=0, token="k" * 40, origin="chrome-extension://x")
    threading.Thread(target=srv.serve_forever, daemon=True).start()
    try:
        out = json.loads(node(str(HERE / "js_tests" / "replay.mjs"), f"http://127.0.0.1:{srv.server_address[1]}", "k" * 40,
                              stdin=json.dumps(rec)))
    finally:
        srv.shutdown()
        srv.server_close()
    assert out["dead"] is None and read_halt() is None and len(out["frames"]) == len(rec["decisions"]) > 20
    choices = {json.loads(d["raw"])["rqid"]: d["token"] for d in rec["decisions"]}
    v = check_battle(rec["room"], rec["name"], rec["team"], rec["messages"], choices, out["frames"])
    assert v["ok"] and v["decisions"] == len(rec["decisions"]), v
    flipped = [f.replace('"b64":"A', '"b64":"B', 1) if i == 3 else f for i, f in enumerate(out["frames"])]
    assert flipped == out["frames"] or not check_battle(rec["room"], rec["name"], rec["team"], rec["messages"], choices, flipped)["ok"]


@pytest.mark.slow
@pytest.mark.integration
def test_the_browser_readers_rows_are_the_live_clients(tmp_path):
    """The WASM build of the same Rust reader: every frame of the recorded battle byte for byte, and the same refusal."""
    from main.assist.build_browser import build_reader
    installed = subprocess.run(["rustup", "target", "list", "--installed"], capture_output=True, text=True, check=False).stdout
    if "wasm32-wasip1" not in installed:
        pytest.skip("needs `rustup target add wasm32-wasip1`")
    build_reader(tmp_path / "reader.wasm")
    rec = json.loads(gzip.decompress((HERE / "testdata" / "battle.json.gz").read_bytes()))
    out = json.loads(node(str(HERE / "js_tests" / "wasm.mjs"), str(tmp_path / "reader.wasm"), str(repo_path("data", "pokemon")),
                          stdin=json.dumps(rec)))
    assert out["dead"] is None and out["frames"] == [d["raw"] for d in rec["decisions"]]
    (kind, why), (again, _) = out["refusals"]
    assert kind == again == "ReaderRefused" and "zzznotakeyword" in why


def test_an_export_is_published_only_when_the_gate_passes():
    from main.assist import export_onnx as X
    good: Dict[str, Any] = {"rows": X.MIN_ROWS, "changed_best_action": [], "changed_integer_rows": [],
                            "max_abs_difference": {"logp": 1e-5, "win_prob": 1e-6, "spread": 2e-4}}
    assert X.verdict(good)
    for bad in ({"rows": X.MIN_ROWS - 1}, {"changed_best_action": [7]}, {"changed_integer_rows": [7]},
                {"max_abs_difference": {"logp": 2 * X.MAX_P, "spread": 0.0}}, {"max_abs_difference": {"logp": 0.0, "spread": 2 * X.MAX_STAT}}):
        assert not X.verdict({**good, **bad}), bad


def test_the_readouts_outputs_are_the_ones_the_extension_reads():
    from main.assist.readout import OUTPUTS
    js = (EXT / "network.js").read_text()
    names = re.findall(r"'(\w+)'", js[js.index("["):js.index("]")])
    assert names == [n for n, _ in OUTPUTS]
