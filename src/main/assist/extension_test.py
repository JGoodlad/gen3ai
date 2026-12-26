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
from pathlib import Path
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
    """The only thing it ever writes to a socket is the Watch scene's /choose, through the one send, which the page hook
    lets through only on the demo's own page in that scene (``js_tests/hook.test.mjs`` plays every other page)."""
    core = (EXT / "core.js").read_text()
    assert re.findall(r"t: 'send'.*", core) == [next(ln.strip().split("page.port.postMessage({ ")[1] for ln in core.splitlines()
                                                    if "t: 'send'" in ln)]
    assert "|/choose ${best.token}" in core and "if (!mayAutoplay(b))" in core and "/v1/autoplay" not in core + (EXT / "box.js").read_text()
    hook = (EXT / "hook.js").read_text()
    from main.assist.demo import PAGE_PORT
    assert f"const DEMO_PORT = '{PAGE_PORT}';" in hook and "const send = watching() && data.t === 'send' && autoplayable(data.text) && senders.get(data.c);" in hook
    assert hook.count("senders.get(") == 1 and "auto && watching()" in (EXT / "content.js").read_text()
    # no setting turns it on: all the settings page and the stored settings hold about it is the Watch scene's pause
    assert not re.search(r"autoplay", (EXT / "options.html").read_text(), re.I)
    assert re.findall(r"auto\w*", (EXT / "store.js").read_text().split("DEFAULTS")[1]) == ["autoDelay"]
    for p in EXT.glob("*.js"):
        for cmd in ("/search", "/challenge", "/accept", "/pm", "/msg", "/join", "/trn"):
            assert cmd not in p.read_text(), (p.name, cmd)


def test_only_one_file_presses_a_control_of_the_client_and_nothing_sends_a_forfeit():
    """``press.js`` is the one place the add-on presses a button the Showdown client drew (its own Forfeit, for "Forfeit,
    mark inconclusive", and its own move or switch button, for a mark under it; each on the person's own click;
    ``js_tests/press.test.mjs`` plays every case). No other file calls
    ``click()`` on anything but its own download link, none dispatches an event into the page, and none writes a forfeit."""
    clicks = {p.name: len(re.findall(r"\.click\(\)", p.read_text())) for p in EXT.glob("*.js")}
    assert {k: v for k, v in clicks.items() if v} == {"press.js": 1, "options.js": 1}
    press = (EXT / "press.js").read_text()
    assert "if (!ev || ev.isTrusted !== true) return false;" in press and "if (ev.isTrusted !== true || this.busy.has(el)) return;" in press
    assert "if (!ev || ev.isTrusted !== true) return 'not the person';" in press
    assert press.count("button.click();") == 1 and press.count("press(") == 3          # its definition, and its two uses
    for p in EXT.glob("*.js"):
        t = p.read_text()
        assert not re.search(r"dispatchEvent\(|\.submit\(\)|requestSubmit\(", t), p.name
        if p.name not in ("choice.js",):                       # (which only READS what a client sent)
            assert "/forfeit" not in t.replace("/closeand /inopener /forfeit", "").replace("/closeand /inopener /closeand /forfeit", ""), p.name
    m = json.loads((EXT / "manifest.json").read_text())
    assert m["content_scripts"][1]["js"].index("press.js") < m["content_scripts"][1]["js"].index("content.js")
    assert "press.js" not in m["content_scripts"][0]["js"], "never in the page's own world"


def test_only_one_file_moves_showdowns_own_picture_and_it_presses_sends_and_creates_nothing():
    """``picture.js`` is the one place the add-on moves the Showdown client's own battle picture, and only that of a
    FINISHED battle (the look-back; ``js_tests/picture.test.mjs`` plays every case). It runs in the page's own world, as
    it must to reach the client's battle, and so it is held tighter than any other file: it presses nothing, sends and
    receives nothing, creates nothing, and of the client's own functions it calls only its pause and its "go to turn".
    No other file names those functions or the client's battle at all, and the one script that talks to it
    (``content.js``) can say four things: where is the picture, go to the start of a turn, watch, stop watching."""
    m = json.loads((EXT / "manifest.json").read_text())
    assert m["content_scripts"][0]["world"] == "MAIN" and m["content_scripts"][0]["js"] == ["choice.js", "hook.js", "picture.js"]
    assert "picture.js" not in m["content_scripts"][1]["js"] and "world" not in m["content_scripts"][1]
    pic = (EXT / "picture.js").read_text()
    for word in (".click(", "dispatchEvent", ".send(", "fetch(", "WebSocket", "XMLHttpRequest", "createElement", "innerHTML", "localStorage", ".submit(", "requestSubmit(",
                 ".play(", ".reset(", "setQueue", "/choose", "/forfeit", "chrome.", "import "):
        assert word not in pic, f"picture.js holds {word!r}"
    # of the client's own: its pause (the room's own in the older client) and its "go to turn", once each; every step looks
    # again at whether the battle is finished, before and after
    assert sorted(re.findall(r"\b(?:r\.room|r\.battle|battle)\.(pause|seekTurn|\w*[sS]eek\w*|skipTurn|play|resume|ffto)\(", pic)) == ["pause", "pause", "seekTurn"]
    assert pic.count("notFinished(r)") >= 3 and "if (why) return { ok: false, why };" in pic
    # it answers its own port only, with where the picture is; what it is told is one of four things
    assert pic.count("postMessage(") == 3 and all("port" in ln for ln in pic.splitlines() if "postMessage(" in ln)
    assert sorted(re.findall(r"m\.t === '(\w+)'", pic)) == ["goto", "unwatch", "watch", "where"]
    # no other file moves the picture, or reaches for the client's battle
    for p in EXT.glob("*.js"):
        if p.name == "picture.js":
            continue
        t = p.read_text()
        for word in ("seekTurn", "stepQueue", "currentStep", ".seeking", "atQueueEnd", "skipTurn", "/ffto", "app.rooms", "PS.rooms"):
            assert word not in t, (p.name, word)
        assert not re.search(r"\.pause\(\)|\.resume\(\)", t), p.name
    content = (EXT / "content.js").read_text()
    assert "postMessage('gen3ai-picture', location.origin, [pictureChannel.port2]);" in content and content.count("picture.postMessage(") == 1
    assert "picture: ({ t, n, room, turn }) => ['where', 'goto', 'watch', 'unwatch'].includes(t) && picture.postMessage({ t, n, room, turn })," in content
    # the panel never talks to the picture but through that one handler, and never while it is not looking back
    panel = (EXT / "panel.js").read_text()
    assert set(re.findall(r"this\.on\.picture\?\.\(\{ t(?:: '(\w+)')?", panel)) == {"watch", "unwatch", ""} and "this.on.picture?.({ t, n: lb.asked.n, room: lb.room" in panel


def test_the_zip_holds_exactly_the_extension_and_rebuilds_the_same(tmp_path):
    a, b = tmp_path / "a.zip", tmp_path / "b.zip"
    vendor = tmp_path / "vendor"
    (vendor / "ort").mkdir(parents=True)
    (vendor / "ort" / "x.wasm").write_bytes(b"w")
    names = package.build(a, vendor)
    package.build(b, vendor)
    assert a.read_bytes() == b.read_bytes() and "gen3ai-addon/vendor/ort/x.wasm" in names
    assert not [n for n in package.build(b, tmp_path / "none") if "vendor" in n]
    assert names[-1] == "gen3ai-addon/manifest.json" and not [n for n in names if "test" in n or n.endswith("package.json")]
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


def rust_tool(name: str) -> str:
    """``cargo`` or ``rustup``, from the PATH or rustup's own folder. A machine without it FAILS here, naming what to install:
    a skip would leave the reader and the calculation the add-on ships untested, and the run green."""
    import shutil
    home = Path.home() / ".cargo" / "bin" / name
    found = shutil.which(name) or (str(home) if home.is_file() else None)
    if found is None:
        pytest.fail(f"{name} is not installed (looked on the PATH and in {home.parent}): these tests build the add-on's Rust reader. "
                    "Install Rust with rustup (https://rustup.rs), then `rustup target add wasm32-wasip1`", pytrace=False)
    return found


def need_wasm_target() -> None:
    """The Rust target the browser's reader is built for; a toolchain without it FAILS, naming the command that adds it."""
    r = subprocess.run([rust_tool("rustup"), "target", "list", "--installed"], capture_output=True, text=True, check=False)
    if "wasm32-wasip1" not in r.stdout.split():
        pytest.fail(f"the Rust target wasm32-wasip1 is not installed: run `rustup target add wasm32-wasip1`. {r.stderr.strip()}".strip(), pytrace=False)


def test_a_missing_rust_tool_or_target_fails_and_says_what_to_install(monkeypatch, tmp_path):
    monkeypatch.setattr(Path, "home", lambda: tmp_path)
    monkeypatch.setenv("PATH", str(tmp_path))
    for name in ("cargo", "rustup"):
        with pytest.raises(pytest.fail.Exception, match=f"{name} is not installed .*rustup target add wasm32-wasip1"):
            rust_tool(name)
    fake = tmp_path / "rustup"                    # (a toolchain without the target)
    fake.write_text("#!/bin/sh\necho x86_64-unknown-linux-gnu\n")
    fake.chmod(0o755)
    with pytest.raises(pytest.fail.Exception, match="wasm32-wasip1 is not installed: run `rustup target add wasm32-wasip1`"):
        need_wasm_target()


@pytest.fixture(scope="module")
def reader_wasm(tmp_path_factory: pytest.TempPathFactory) -> str:
    """The module the add-on ships (the reader and the damage calculation), built once for the tests below."""
    from main.assist.build_browser import build_reader
    rust_tool("cargo")
    need_wasm_target()
    out = tmp_path_factory.mktemp("wasm") / "reader.wasm"
    build_reader(out)
    return str(out)


@pytest.mark.slow
@pytest.mark.integration
def test_the_browser_readers_rows_are_the_live_clients(reader_wasm):
    """The WASM build of the same Rust reader: every frame of the recorded battle byte for byte, and the same refusal."""
    rec = json.loads(gzip.decompress((HERE / "testdata" / "battle.json.gz").read_bytes()))
    out = json.loads(node(str(HERE / "js_tests" / "wasm.mjs"), reader_wasm, str(repo_path("data", "pokemon")), stdin=json.dumps(rec)))
    assert out["dead"] is None and out["frames"] == [d["raw"] for d in rec["decisions"]]
    (kind, why), (again, _) = out["refusals"]
    assert kind == again == "ReaderRefused" and "zzznotakeyword" in why


#: (stream, the caller named in full, our team) of ``src/rust_sim/tests/vectors/called_move_tags``: Showdown master's own
#: simulator's lines, which name a calling move as ``[from] move: Mirror Move`` where the pinned engine writes ``[from] Mirror Move``.
MASTER_STREAMS = (
    ("mirrormove_p1", "Mirror Move", "Pidgeot|||keeneye|mirrormove,return|Hardy|85,85,85,85,85,85|M||||"),
    ("mirrormove_p2", "Mirror Move", "Snorlax|||immunity|bodyslam,curse|Hardy|85,85,85,85,85,|M||||"),
    ("assist_p1", "Assist", "Skitty|||cutecharm|assist,doubleedge|Hardy|85,85,85,85,85,85|F||||]Snorlax|||immunity|bodyslam,earthquake,surf,icebeam|Hardy|85,85,85,85,85,85|M||||"),
    ("chain_p1", "Nature Power", "Clefable|||cutecharm|metronome,softboiled|Hardy|85,85,85,85,85,85|F||||"),
)


@pytest.mark.slow
@pytest.mark.integration
def test_both_readers_read_showdown_masters_called_move_tag_alike(reader_wasm):
    """The box's reader and the in-browser reader on the public server's form of a called move (the lines that were
    refused before the reader learnt it): neither refuses, and every decision's frame is the same, byte for byte."""
    from main.live.reader import LiveReader
    vectors = repo_path("src", "rust_sim", "tests", "vectors", "called_move_tags")
    for stem, caller, team in MASTER_STREAMS:
        text = (vectors / f"{stem}.txt").read_text()
        assert f"|[from] move: {caller}" in text, stem
        side, name = stem[-2:], "me" if stem.endswith("p1") else "foe"
        box, write = [], []
        r = LiveReader()
        try:
            r.open(side, name, team)
            for ln in text.split("\n"):
                if ln.startswith(">choice "):
                    r.choose(ln[len(">choice "):])
                elif ln:
                    write.append(ln)
                    if ln.startswith("|request|"):
                        f = r.feed(write)
                        if f is not None:
                            box.append(f.raw)
                        write = []
            if write:
                r.feed(write)
        finally:
            r.close()
        out = json.loads(node(str(HERE / "js_tests" / "stream.mjs"), reader_wasm, str(repo_path("data", "pokemon")), side, name, team, stdin=text))
        assert out["refused"] is None, (stem, out["refused"])
        assert len(box) >= 2 and out["frames"] == box, f"{stem}: the two readers differ ({len(out['frames'])} frames in the browser, {len(box)} on the box)"


#: What the fuzz must have met, at least this often in its 2,500 cases (seed 20261225): each class the damage rules name.
FUZZ_MUST_SEE = {"damage": 1400, "crit compared": 1200, "fixed": 80, "fixed_range": 8, "ohko": 40, "status move": 300, "no damage: immune": 40,
                 "no damage: TryHit": 15, "no damage: Try": 20, "  with item on the attacker": 900, "  with ability on the attacker": 1000,
                 "  with weather": 400, "  with screen": 400, "  with stages": 900, "  with multi-hit": 90, "  with variable power": 200, "  with Explosion": 20,
                 "  with Hidden Power": 10, "  with not very effective": 200, "  with super effective": 150, "  with levels below 100": 400}


@pytest.mark.slow
@pytest.mark.integration
def test_the_damage_numbers_are_showdowns_own(reader_wasm):
    """The exported calculation against ``deps/pokemon-showdown``'s ``getDamage``: the sixteen rolls with the crit off and
    on, fixed amounts, "no damage" verdicts, the chance to hit and the speed, exactly, on seeded random cases."""
    r = subprocess.run(["node", str(HERE / "e2e" / "calc_fuzz.mjs"), f"--wasm={reader_wasm}", f"--data={repo_path('data', 'pokemon')}", "--seed=20261225",
                        "--cases=2500", "--show=3"], capture_output=True, text=True, timeout=900)
    assert r.returncode == 0, r.stdout[-6000:] + r.stderr[-2000:]
    rep = json.loads(r.stdout[:r.stdout.index("\n}") + 2])
    assert rep["failed"] == 0 and rep["compared"] >= 2400
    thin = {k: (rep["seen"].get(k, 0), n) for k, n in FUZZ_MUST_SEE.items() if rep["seen"].get(k, 0) < n}
    assert not thin, f"the fuzz no longer reaches (seen, wanted): {thin}"


#: What the whole-hit check must have met, at least this often in its 3,000 cases (seed 20261226).
HIT_MUST_SEE = {"damage": 1500, "fixed": 120, "ohko": 60, "immune": 80, "fails": 80, "  with a Substitute up": 900, "  with the Substitute broken": 450,
                "  with the Substitute held": 280, "  with a multi-hit move through a Substitute": 50, "  with hits after the Substitute broke": 20,
                "  with a fixed amount into a Substitute": 50, "  with a one-hit KO into a Substitute": 25, "  with a KO": 250, "  with a crit": 300,
                "status move stopped by the Substitute": 60, "status move past the Substitute": 120,
                # what a move that does no damage is FOR (``rules.rs`` ``effect``): that it works, and each kind of reason it does not
                "a move that does no damage: it does what it is for": 300, "a move that does no damage: fails (already has it)": 90,
                "a move that does no damage: fails (its Substitute)": 250, "a move that does no damage: fails (Safeguard)": 20,
                "a move that does no damage: fails (Mist)": 25, "a move that does no damage: fails (its type)": 8,
                "a move that does no damage: fails (Clear Body)": 5, "a move that does no damage: fails (it has no one to bring in)": 40,
                "a move that does no damage: fails (it works only on the other sex)": 8}


@pytest.mark.slow
@pytest.mark.integration
def test_a_whole_hit_in_showdowns_simulator_ends_where_the_numbers_say(reader_wasm):
    """What ``getDamage`` cannot see (a Substitute, each hit of a multi-hit move, False Swipe, the gates before the damage):
    the move is used in ``deps/pokemon-showdown``'s simulator with every die named, and the calculation must say where the
    target ends, its HP and what is left of its Substitute, to the point; a status move, whether a Substitute stops it, and
    whether it does what it is for to this target (its status, temporary states or stat stages change exactly when the
    calculation says it works)."""
    r = subprocess.run(["node", str(HERE / "e2e" / "hit_fuzz.mjs"), f"--wasm={reader_wasm}", f"--data={repo_path('data', 'pokemon')}", "--seed=20261226",
                        "--cases=5000", "--show=3"], capture_output=True, text=True, timeout=900)
    assert r.returncode == 0, r.stdout[-6000:] + r.stderr[-2000:]
    rep = json.loads(r.stdout[:r.stdout.index("\n}") + 2])
    assert rep["failed"] == 0 and rep["compared"] >= 4700
    thin = {k: (rep["seen"].get(k, 0), n) for k, n in HIT_MUST_SEE.items() if rep["seen"].get(k, 0) < n}
    assert not thin, f"the whole-hit check no longer reaches (seen, wanted): {thin}"


@pytest.mark.slow
@pytest.mark.integration
def test_the_defects_seen_in_real_games_stay_fixed(reader_wasm, tmp_path):
    """``testdata/cases``: each defect a real game showed, as a short battle recorded from the simulator (``e2e/make_case.mjs``)
    and what the panel must say at the decision where it went wrong: a KO through a Substitute, a Hidden Power answered
    for one believed type, an Explosion with no number, a switch out of a Magnet Pull shown as playable and a second Protect
    as certain, a taunted Pokemon's Calm Mind listed, a status move into a Pokemon that already has a status, a Toxic into a
    Swampert that had just used Refresh shown bare, a Choice Band taken for likely after two different moves, a hit that Counter or
    Mirror Coat turns back; and the moves
    a Disable, an Encore, a Choice Band or Torment stop, and
    Endure against a KO figure. Every recorded case is also re-made
    from its script and must come out the same: a record nobody can make again proves nothing."""
    (tmp_path / "sets.json").write_text(json.dumps(tables.build_sets()))
    out = json.loads(node(str(HERE / "js_tests" / "cases.mjs"), reader_wasm, str(repo_path("data", "pokemon")), str(tmp_path / "sets.json")).splitlines()[-1])
    assert out["failed"] == 0 and out["cases"] >= 10
    # (Counter for a Physical move and for Hidden Power, Mirror Coat for a Special one; a Ghost and a Dark type of ours are
    # not hit by them; behind a Substitute nothing returns)
    assert out["facts"]["counter"]["turn1"] == {"earthquake": "counter", "surf": "mirrorcoat", "hiddenpower": "counter", "protect": None}
    assert out["facts"]["counter"]["turn2"]["earthquake"] == "they have shown Counter" and out["facts"]["counter"]["turn2"]["surf"] is None
    assert out["facts"]["counter"]["turn3"] == {"sludgebomb": None, "thunderbolt": None, "hiddenpower": None, "icepunch": "mirrorcoat"}
    assert out["facts"]["counter"]["turn4"]["crunch"] is None and set(out["facts"]["counter"]["turn5"].values()) == {None}
    # (a Choice Band they have not shown is an "if" after one move, and ruled out after two different ones in one stay)
    assert len(out["facts"]["band"]["turn2"]) == 1 and "if it holds a Choice Band" in out["facts"]["band"]["turn2"][0] and out["facts"]["band"]["turn3"] == []
    assert out["facts"]["cure"]["turn3"] == "they have shown Refresh and can cure it"
    assert out["facts"]["cure"]["turn7"] == "Natural Cure: cured when it switches out" and out["facts"]["cure"]["turn8"].startswith("may have Natural Cure (")
    assert out["facts"]["trapped"]["turn7"]["verdict"] == "likely" and out["facts"]["trapped"]["turn10"]["verdict"] == "certain"
    assert out["facts"]["fails_on"]["turn2"] == "fails on Machamp (already badly poisoned); burns Nidoking if they switch to it (93%)"
    assert out["facts"]["taunt"]["turn4"]["calmmind"] == "Taunt" and out["facts"]["locks"]["endure"] == {"n": 1, "chance": 0.5}
    for spec in sorted((HERE / "e2e" / "cases").glob("*.json")):
        made = json.loads(node(str(HERE / "e2e" / "make_case.mjs"), str(spec)))
        assert made == json.loads((HERE / "testdata" / "cases" / spec.name).read_text()), f"{spec.name}: the record is not what its script makes"
    assert out["facts"]["substitute, assumed"]["earthquake"]["text"] == "breaks its Substitute"
    assert out["facts"]["hidden_power"]["headline"]["text"].startswith("Grass 4×")


@pytest.mark.slow
@pytest.mark.integration
def test_a_saved_game_holds_nothing_of_the_other_player_in_the_browser_or_on_the_box(reader_wasm, tmp_path):
    """``js_tests/save.mjs`` plays one battle in Showdown's simulator three times, the same but for the other player's name
    and typed nicknames (a species' name that is also part of our own, a move's name, an identity of ours, regex characters),
    and records each with the add-on's saver. What the browser stores and what it sends must be the same bytes whoever the
    other player was; a marked name, a marked nickname and the room's id must be nowhere in them; and the reader must give
    the same frames on the saved lines as on the lines they came from. The pieces then go to the box's saver: the file it
    writes holds none of the marks either, and reads back whole."""
    from main.assist import saved_games as G
    out = json.loads(node(str(HERE / "js_tests" / "save.mjs"), reader_wasm, str(repo_path("data", "pokemon"))).splitlines()[-1])
    c = out["checks"]
    assert c["same_bytes_whoever_they_were"] and c["marked_strings_stored"] == [] and c["hostile_strings_stored"] == []
    assert c["same_frames_from_the_saved_lines"] and c["frames"] >= 6
    assert c["left_after_the_box_answered"] == [] and c["settled_with_the_box_away"] is True and c["seq_runs_on"] and c["divider_kept"]
    assert c["look_back_copy_kept"] == 1, "the finished game's look-back copy is in the browser's store, under the checks above"
    assert c["dropped"] == "chat chat join join join room timer unknown"
    assert c["kept"] == {
        "player": ["|player|p1|Tyranitar Fan||", "|player|p2|Opponent|1|"], "title": "|title|Tyranitar Fan vs. Opponent",
        "side": "|-sidestart|p2: Opponent|Spikes", "wisher": "|-heal|p2a: Vaporeon|100/100 tox|[from] move: Wish|[wisher] Vaporeon",
        "benched": ["|-curestatus|p2: Vaporeon|tox|[silent]"], "forfeit": "|-message|Opponent forfeited.", "win": "|win|Tyranitar Fan",
        "error": "|error|[Invalid choice] Can't move: Your Skarmory doesn't have a move 9", "drag": c["kept"]["drag"]}
    assert c["kept"]["drag"].startswith("|drag|p2a: ") and c["end"]["result"] == "win" and c["head"][0]["name"] == "Tyranitar Fan" and "room" not in c["head"][0]
    # every choice the client sent, with what became of it, under the reader's own tokens
    assert [d["choices"] for d in c["decisions"][:4]] == [["/choose move 3|2 stood"], ["/choose move 1|4 cancelled", "/choose switch 2|4 stood"],
                                                          ["/choose move 1|6 stood"], ["/choose move 9|8 refused", "/choose move 4|8 stood"]]
    assert [d["final"] for d in c["decisions"][:4]] == ["move toxic", "switch Skarmory", "move spikes", "move toxic"]
    # a choice the page never sent (the timer's): not seen, never agreement; what the battle then showed is beside it, marked
    unseen = c["decisions"][6]
    assert unseen == {"turn": 7, "choices": [], "seen": False, "final": None, "inferred": "move drillpeck", "agreed": None, "agreed_inferred": False, "ms": None}
    assert all(d["seen"] and d["inferred"] is None for d in c["decisions"][:6])
    assert [p[0] for p in c["pieces"]] == list(range(len(c["pieces"]))) and [p[1] for p in c["pieces"]] == sorted(p[1] for p in c["pieces"])
    # the box: each piece once, the file whole, and none of the marks in its bytes
    for name in ("pieces", "marked"):
        sv = G.Saver(tmp_path / name)
        for p in out[name]:
            assert sv.save(p)["sha256"] == p["sha256"] and sv.save(p)["next"] == p["piece"] + 1
        (f,) = (tmp_path / name).iterdir()
        got = G.read_game(f)
        assert len(got["pieces"]) == len(out[name]) and got["events"][0]["k"] == "head" and got["events"][-1]["k"] == "end"
        raw = G.read_bytes(f).decode()
        assert f.name.endswith(".jsonl.gz"), "a finished game is kept gzipped"
        assert not [m for m in out["marks"] if m in raw or m.lower() in raw.lower()], "a marked name, nickname or the room id is on the box"
        assert f.name.startswith(G.room_key(out["token"], "public", out["room"])) and G.find(tmp_path / name, out["token"], out["room"]) == [f]


def test_the_recorded_cases_are_what_their_scripts_record(tmp_path):
    """Each ``testdata/cases/NAME.json`` is exactly what ``e2e/make_case.mjs`` records from ``e2e/cases/NAME.json`` today."""
    scripts = sorted((HERE / "e2e" / "cases").glob("*.json"))
    assert len(scripts) >= 3
    for spec in scripts:
        assert node(str(HERE / "e2e" / "make_case.mjs"), str(spec)).strip() == (HERE / "testdata" / "cases" / spec.name).read_text().strip(), spec.name


@pytest.mark.slow
@pytest.mark.integration
def test_every_recorded_hit_is_one_of_the_rolls_shown_for_the_true_set(reader_wasm):
    """The recorded battle, read line by line: before each damaging move the calculation is asked with the opponent's true
    set entered, and the damage that followed must be one of its sixteen rolls (the crit's sixteen for a crit)."""
    out = json.loads(node(str(HERE / "js_tests" / "hits.mjs"), reader_wasm, str(repo_path("data", "pokemon")), str(HERE / "testdata" / "battle_opponent.txt"),
                          stdin=gzip.decompress((HERE / "testdata" / "battle.json.gz").read_bytes()).decode()))
    assert out["outside"] == [] and out["inside"] == out["hits"] >= 16 and out["crits"] >= 3 and out["ours"] >= 4 and out["theirs"] >= 12, out
    assert not [k for k in out["skipped"] if k.startswith("a move the table does not hold")], out["skipped"]


@pytest.mark.slow
@pytest.mark.integration
def test_the_calculations_own_unit_tests_pass():
    """``reader_wasm``'s Rust unit tests (the KO arithmetic against a count over every roll), built for this machine."""
    import os

    from main.assist.build_browser import CACHE
    r = subprocess.run([rust_tool("cargo"), "test", "--release", "--locked"], cwd=HERE / "reader_wasm", capture_output=True, text=True, timeout=900,
                       env={**os.environ, "CARGO_TARGET_DIR": str(CACHE / "cargo_target")})
    assert r.returncode == 0 and re.search(r"test result: ok\. [1-9]\d* passed; 0 failed", r.stdout), r.stdout[-3000:] + r.stderr[-3000:]


def test_the_sets_for_the_damage_numbers_are_smogons():
    """``vendor/sets.json``: usage statistics through the facade, the likeliest first, and nothing from our own teams."""
    import inspect
    sets = tables.build_sets()["species"]
    assert len(sets) > 150 and {"tyranitar", "blissey", "skarmory", "swampert"} <= set(sets)
    for sid, s in sets.items():
        ws = [w for _, _, w in s["spreads"]]
        assert 1 <= len(ws) <= tables.SET_SPREADS and ws == sorted(ws, reverse=True) and sum(ws) <= 1.0001, sid
        assert all(len(evs) == 6 and sum(evs) <= 510 for _, evs, _ in s["spreads"]), sid
        assert len(s["items"]) <= tables.SET_ITEMS and all(0 < p <= 1 for _, _, p in s["items"] + s["abilities"]), sid
    src = inspect.getsource(tables.build_sets)
    assert "priors." in src and not re.search(r"team|pool", src.split('"""')[2])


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


def test_the_networks_part_is_byte_for_byte_the_same_with_the_ladder_set_table_on_and_off():
    """THE LADDER SET TABLE changes what "Their sets" and the lines about unshown moves say, never the network's part.
    The recorded decisions of ``readout.npz`` are drawn by the core's own code (``extension/present.js``) with no table
    and with the box's answers made by ``ladder_sets.py`` itself, and saved by the add-on's saver
    (``js_tests/sets_identity.mjs``): the network's rows, its percentages, the pick, the win estimate, the forecast's
    names, order and shares, the trapping marks and every saved ``advice`` event are equal; the saved ``shown`` view
    says per opposing Pokemon which source drew its set line; and the table did answer (no vacuous pass)."""
    from main.assist.ladder_sets import LadderSets
    z = np.load(HERE / "testdata" / "readout.npz")
    rows = [_arrays(z, k) for k in range(6)]
    enc = [{"row": S.encode_arrays({"r": r["row"].astype(np.float32)})["r"],
            "outputs": S.encode_arrays({n: v for n, v in r.items() if n not in ("row", "mask")}), "mask": r["mask"].astype(int).tolist()} for r in rows]
    decoded = json.loads(node(str(HERE / "js_tests" / "decode.mjs"), stdin=json.dumps(enc)))
    table = LadderSets()
    fold = lambda m: "hiddenpower" if m.startswith("hiddenpower") else m      # noqa: E731
    for e, d in zip(enc, decoded):
        e["answers"] = {}
        for m in d["mons"]:
            shown = sorted({fold(x["id"]) for x in m["seen"]})
            e["answers"][f"{m['id']}|{','.join(shown)}"] = table.answer(m["id"], shown)
    out = json.loads(node(str(HERE / "js_tests" / "sets_identity.mjs"), stdin=json.dumps(enc)).splitlines()[-1])
    res = out["results"]
    assert len(res) == 6
    for r in res:
        assert r["same"] and r["advice_equal"] and r["decoder_field_kept"], r
        assert set(r["sources_off"]) == {"network"} and {s for _, s in r["sources"]} <= {"ladder", "usage"}, r
    assert any(s == "ladder" for r in res for _, s in r["sources"]), "the table never answered: the comparison proves nothing"
    assert any(r["guesses_differ"] for r in res) and any(r["lines_differ"] for r in res), "the table changed nothing that is shown"
    saved = out["saved"]
    assert len(saved["advice_on"]) == 6 and saved["advice_on"] == saved["advice_off"], "the saved advice events differ"
    assert saved["shown_sources"] and all(src and set(src) <= {"ladder", "usage"} for src in saved["shown_sources"])
    assert all(set(src) == {"network"} for src in saved["shown_sources_off"])
