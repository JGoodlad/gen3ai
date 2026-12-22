"""Pins COOL's read tools: the manifest and its tool (``make_files.py``), what the cross tool's ``cool`` entry
writes against what the FROZEN rule (``cool_rule.py gate``) takes, the registered schedule seed 2 included, and
(Amendment 0) the Kakuna spec and its writer (``make_spec.py``) against the rule's ``verdict``.

Every file here is a stand-in under ``tmp_path``: no model, no game, nothing under ``models/`` or the archive. The
committed manifest, spec and logs are read (never the files they name). ``cool_rule.py`` is loaded by path and
only its ``FILES`` / ``G1`` paths are pointed at the stand-ins; none of its arithmetic is touched.

    PYTHONPATH=<worktree>/src python -m pytest designs/research_state/measurements/cool_2026-12-22/cool_tools_test.py -q
"""
from __future__ import annotations

import dataclasses
import hashlib
import importlib.util
import json
import re
import time
from pathlib import Path
from types import SimpleNamespace

import pytest

from main.reads import models as RM
from main.reads.spec import ModelRef
from main.refcal import cross as C
from main.refcal import spec as SP
from main.refcal.cross_test import play, plan_in
from main.refcal.spec_test import COOL_ROWS, H1_ROWS, cool_doc, h1_doc, make_world
from utils.paths import repo_path

HERE = Path(__file__).resolve().parent
MEAS = HERE.parent
H1_DIR = MEAS / "h1_opp_t_2026-12-21"
U = ("forum72", "heldout72_hpfix", "p72")
SEEDS = (7381, 7382, 7383)
COOL, H1 = "cool", "h1_opp_t"


def _load(name: str, where: Path = HERE):
    spec = importlib.util.spec_from_file_location(f"cool_tools_{where.name}_{name}", where / f"{name}.py")
    assert spec is not None and spec.loader is not None
    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)
    return mod


MF, RULE, H1_RULE = _load("make_files"), _load("cool_rule"), _load("h1_rule", H1_DIR)
MS = _load("make_spec")


def sha(path: Path) -> str:
    return hashlib.sha256(Path(path).read_bytes()).hexdigest()


def renamed(text: str) -> str:
    """H1 OPP-T's text with the lever arm renamed ``opt`` -> ``cool``."""
    return re.sub(r"\bopt\b", "cool", text).replace("opt_", "cool_")


# ------------------------------------------------------------------- the committed manifest, rule and logs
def test_the_tools_names_are_the_frozen_rules_and_the_registrys():
    reg = SP.registration(COOL)
    assert (RULE.REPORT_SCHEMA, RULE.ROWS, RULE.U, RULE.PAIRS, RULE.PLAY_PIN, RULE.SCHEDULE_SEED) == (
        reg.report_schema, COOL_ROWS, SP.LEGS[:3], SP.PAIRS, SP.PLAY_PIN, reg.schedule_seed)
    assert RULE.SCHEDULE_SEED == 2 and RULE.READ_NAME == "cool_kakuna_2026-12-22"
    assert (RULE.FILES, RULE.SPEC) == (HERE / "files.json", HERE / "read_spec_kakuna.json")
    assert HERE / reg.rule_file == HERE / "cool_rule.py" and HERE / "files.json" == repo_path(reg.manifest)
    assert (MF.OUT, MF.SEEDS, MF.TARGET) == (RULE.FILES, RULE.SEEDS, 480_000_170)
    assert sorted(MF.MODES) == ["archive", "arm", "check", "register", "slots"]          # no half-dose mode


def test_the_frozen_rule_is_h1s_arithmetic_under_cools_names():
    """No statistic, floor, multiplier, boundary or class word differs from H1 OPP-T's rule; the bootstrap's seed
    and the names do."""
    same = ("U", "SEEDS", "PLAY_PIN", "PAIRS", "LEVELS", "SIGMA_F", "Z90", "T90_2DF", "EPS", "B_S", "AHEAD", "BEHIND",
            "NOT_SEP", "INCONCLUSIVE")
    assert {k: getattr(RULE, k) for k in same} == {k: getattr(H1_RULE, k) for k in same}
    assert (RULE.SIGMA_F, RULE.EPS, RULE.Z90) == (0.5, 0.005, pytest.approx(1.6448536269514722))
    assert (RULE.AHEAD, RULE.BEHIND, RULE.NOT_SEP, RULE.INCONCLUSIVE) == (
        "AHEAD", "BEHIND", "NOT-SEPARATED", "INCONCLUSIVE")
    assert (RULE.BOOT, H1_RULE.BOOT) == ({"draws": 10000, "seed": 20261222}, {"draws": 10000, "seed": 20261221})
    assert RULE.ROWS == tuple(r.replace("opt_", "cool_") for r in H1_RULE.ROWS) and H1_RULE.ROWS == H1_ROWS
    assert not hasattr(H1_RULE, "SCHEDULE_SEED")
    for d in ([1.5, 1.5, 1.5], [0.5, 0.5, 0.5], [-1.5, -1.5, -1.5], [4.0, 0.0, -1.0], [0.79, 0.8, 0.81]):
        vg = {r: 0.0992 + 0.001 * n for n, r in enumerate(RULE.ROWS)}
        h = {**{f"ctl_s{s}": 50.0 for s in SEEDS}, **{f"cool_s{s}": 50.0 + x for s, x in zip(SEEDS, d)}}
        theirs = H1_RULE.gate_stat({k.replace("cool_", "opt_"): v for k, v in h.items()},
                                   {k.replace("cool_", "opt_"): v for k, v in vg.items()})
        assert RULE.gate_stat(h, vg) == theirs
    for lo, hi in ((0.006, 2.0), (0.004, 2.0), (-2.0, -0.006), (-2.0, -0.004), (-1.0, 1.0)):
        assert RULE.classify(lo, hi) == H1_RULE.classify(lo, hi)
    assert RULE.verdict({"class": "NOT-SEPARATED"}) == dict(
        H1_RULE.verdict({"class": "NOT-SEPARATED"}), schema="cool_verdict_v1")


def test_the_committed_logs_are_h1s_up_to_the_names_and_the_power_simulations_seed():
    for name in ("selfcheck.log", "kakuna_power.log"):
        assert (HERE / name).read_text() == renamed((H1_DIR / name).read_text())
    assert (HERE / "selfcheck.log").read_text().endswith("SELFCHECK PASS\n")
    assert "  FAIL  " not in (HERE / "selfcheck.log").read_text()
    assert (HERE / "noise.log").read_text() == renamed((H1_DIR / "noise.log").read_text()).replace(
        "an H1 pair's two forks", "a COOL pair's two forks").replace("(the H1 parents)", "(the COOL parents)")
    power, theirs = (HERE / "power.log").read_text().splitlines(), (H1_DIR / "power.log").read_text().splitlines()
    assert power[0] == theirs[0].replace("seed 20261221", "seed 20261222") and "V_FLOOR 0.2328" in power[0]
    assert power[1] == theirs[1] and power[-1] == theirs[-1] and len(power) == len(theirs)
    # the Monte Carlo rows: the same designs, and every figure within 0.011 of H1's (another seed's draw)
    for mine, his in zip(power[2:10], theirs[2:10]):
        a, b = re.findall(r"[0-9.]+", mine), re.findall(r"[0-9.]+", his)
        assert len(a) == len(b) == 11 and a[:2] == b[:2]
        assert all(abs(float(x) - float(y)) < 0.011 for x, y in zip(a, b))


def test_the_committed_gate_manifest_is_the_three_control_rows_or_the_armed_six():
    """Until COOL's files amendment (`arm`) the manifest holds three rows and the cross tool refuses it; after it,
    six. The control rows are H1 OPP-T's, entry for entry."""
    doc = json.loads((HERE / "files.json").read_text())
    g1 = json.loads((MEAS / "g1_refcal_2026-12-19" / "files.json").read_text())
    h1 = json.loads((H1_DIR / "files.json").read_text())
    ids = [e["id"] for e in doc["calibrated"]]
    assert ids in (list(COOL_ROWS[:3]), list(COOL_ROWS))
    assert doc["references"] == g1["references"] and doc["schema"] == "cool_files_v1"
    assert (doc["play_pin"], doc["panels"], doc["pairs"]) == (SP.PLAY_PIN, list(U), 500)
    assert doc["calibrated"][:3] == h1["calibrated"][:3]
    assert MF.CTL_SHA == _load("make_files", H1_DIR).CTL_SHA
    for e, s in zip(doc["calibrated"][:3], SEEDS):
        d = f"/home/goodlad/gen3ai_archive/x76_swap_dose/finals/r1/rb_x76_swapdose_s{s}"
        assert (e["family"], e["seed"], e["sha256"], e["path"], e["finals_json"], e["parent"]) == (
            "ctl", s, MF.CTL_SHA[s], f"{d}/final_model.zip", f"{d}/finals.json", f"rb_x74_swapdose_s{s - 10}")
    for e, s in zip(doc["calibrated"][3:], SEEDS):
        d = f"/home/goodlad/gen3ai_archive/cool/finals/rb_cool_s{s}"
        assert (e["family"], e["seed"], e["path"], e["finals_json"]) == (
            "cool", s, f"{d}/final_model.zip", f"{d}/finals.json") and e["step"] >= MF.TARGET
    if len(ids) == 3:
        with pytest.raises(SP.SpecError, match="3 calibrated files and 7 references, not 6 and 7"):
            SP.manifest(COOL)
        with pytest.raises(SystemExit, match="are not the registered six"):
            RULE._registered()
    else:
        assert SP.manifest(COOL) == doc and list(RULE._registered()[0]) == list(COOL_ROWS)


# ----------------------------------------------------------------------------- make_files.py on a stand-in box
@pytest.fixture()
def box(tmp_path, monkeypatch):
    """A stand-in box: X76's three archived finals with their records, G1's manifest of seven references, and three
    ENDED fork run dirs. ``make_files.py``'s roots and output point into it."""
    arch, models, reg = tmp_path / "archive", tmp_path / "models", tmp_path / "reg"
    reg.mkdir()
    refs = []
    for n in range(7):
        f = models / f"ref{n}" / "final_model.zip"
        f.parent.mkdir(parents=True)
        f.write_bytes(f"reference {n}".encode())
        refs.append({"id": f"ref{n}", "run": f"ref{n}", "sha256": sha(f), "path": str(f), "sha_record": "stand-in"})
    g1 = tmp_path / "g1" / "files.json"
    g1.parent.mkdir()
    g1.write_text(json.dumps({"schema": "g1_refcal_files_v1", "play_pin": SP.PLAY_PIN, "panels": list(U),
                              "pairs": 500, "calibrated": [], "references": refs}))
    ctl_sha = {}
    for s in SEEDS:
        d = arch / "x76_swap_dose" / "finals" / "r1" / f"rb_x76_swapdose_s{s}"
        d.mkdir(parents=True)
        (d / "final_model.zip").write_bytes(f"control final {s}".encode())
        ctl_sha[s] = sha(d / "final_model.zip")
        (d / "finals.json").write_text(json.dumps({"schema": "x72_finals_v1", "seed": s, "step": 480_025_000 + s,
                                                   "files": {"final_model.zip": {"sha256": ctl_sha[s]}}}))
        run = models / f"rb_cool_s{s}"
        (run / "checkpoints").mkdir(parents=True)
        for f in MF.COPIED:
            (run / f).write_bytes(f"fork {s} {f}".encode())
        (run / "metadata.json").write_text(json.dumps({"num_timesteps": 480_000_170 + s}))
        for step in (460_000_090, 470_000_150 + s, 480_000_170 + s):
            (run / "checkpoints" / f"checkpoint_{step}_steps.zip").write_bytes(f"fork {s} node {step}".encode())
    for name, value in (("ARCHIVE", arch), ("MODELS", models), ("G1_FILES", g1), ("OUT", reg / "files.json"),
                        ("CTL_SHA", ctl_sha)):
        monkeypatch.setattr(MF, name, value)
    monkeypatch.setattr(RULE, "FILES", reg / "files.json")
    monkeypatch.setattr(RULE, "G1", g1.parent)
    monkeypatch.setitem(SP.REGISTRATIONS, COOL, dataclasses.replace(SP.REGISTRATIONS[COOL], manifest=str(MF.OUT)))
    return SimpleNamespace(tmp=tmp_path, arch=arch, models=models, g1=g1, ctl_sha=ctl_sha,
                           runs=[models / f"rb_cool_s{s}" for s in SEEDS])


def tree(root: Path) -> dict:
    return {str(p.relative_to(root)): sha(p) for p in sorted(root.rglob("*")) if p.is_file()}


def test_register_writes_three_control_rows_which_the_cross_tool_and_the_rule_refuse(box, capsys):
    assert MF.check() == 0 and "files.json: not written yet" in capsys.readouterr().out
    assert MF.MODES["register"]() is None
    doc = json.loads(MF.OUT.read_text())
    assert [e["id"] for e in doc["calibrated"]] == list(COOL_ROWS[:3]) and len(doc["references"]) == 7
    assert doc["references"] == json.loads(box.g1.read_text())["references"] and doc["schema"] == "cool_files_v1"
    assert [e["sha256"] for e in doc["calibrated"]] == [box.ctl_sha[s] for s in SEEDS]
    assert f"3 rows, 7 references; sha256 {sha(MF.OUT)}" in capsys.readouterr().out
    with pytest.raises(SP.SpecError, match="3 calibrated files and 7 references, not 6 and 7"):
        C.plan("forum72", registration=COOL)
    with pytest.raises(SystemExit, match="are not the registered six"):
        RULE._registered()
    assert MF.check() == 0
    # the steps of the files amendment out of order are refused, and nothing is written under the archive's cool
    with pytest.raises(SystemExit, match="finals.json is missing: the archive step has not written"):
        MF.arm()
    with pytest.raises(SystemExit, match="holds no three fork rows yet: run `arm` first"):
        MF.slots()
    assert not (box.arch / "cool").exists()


@pytest.mark.parametrize("damage, why", [
    (lambda b: (b.arch / "x76_swap_dose/finals/r1/rb_x76_swapdose_s7382/final_model.zip").write_bytes(b"other"),
     "its finals.json records"),
    (lambda b: (b.models / "ref3/final_model.zip").write_bytes(b"other"), "reference ref3: .* G1's manifest registers"),
])
def test_register_refuses_a_control_file_or_a_reference_off_its_record(box, damage, why):
    damage(box)
    with pytest.raises(SystemExit, match=why):
        MF.register()
    assert not MF.OUT.exists()


def test_register_holds_the_control_to_section_3s_sha256(box, monkeypatch):
    monkeypatch.setattr(MF, "CTL_SHA", {**box.ctl_sha, 7383: "0" * 64})
    with pytest.raises(SystemExit, match="PREREG §3 registers 0000"):
        MF.register()
    assert not MF.OUT.exists()


def test_archive_arm_and_slots_fix_the_three_forks_and_never_write_a_run_dir(box, capsys):
    MF.register()
    before = tree(box.models)
    # a fork that has not ended refuses the whole step before any copy
    md = box.runs[2] / "metadata.json"
    good = md.read_text()
    md.write_text(json.dumps({"num_timesteps": 479_999_999}))
    with pytest.raises(SystemExit, match="rb_cool_s7383: recorded step 479999999 is below the target 480000170"):
        MF.archive()
    md.write_text(good)
    (box.runs[1] / "final_model.magnet.pt").rename(box.runs[1] / "kept")
    with pytest.raises(SystemExit, match=r"rb_cool_s7382: \['final_model.magnet.pt'\] missing"):
        MF.archive()
    (box.runs[1] / "kept").rename(box.runs[1] / "final_model.magnet.pt")
    assert not (box.arch / "cool").exists()
    MF.archive()
    for s, run in zip(SEEDS, box.runs):
        d = box.arch / "cool" / "finals" / f"rb_cool_s{s}"
        assert sorted(p.name for p in d.iterdir()) == sorted([*MF.COPIED, "finals.json"])
        rec = json.loads((d / "finals.json").read_text())
        assert (rec["schema"], rec["seed"], rec["run"], rec["step"], rec["source_dir"]) == (
            "x72_finals_v1", s, f"rb_cool_s{s}", 480_000_170 + s, str(run))
        assert {f: rec["files"][f]["sha256"] for f in MF.COPIED} == {f: sha(run / f) for f in MF.COPIED}
    MF.archive()                                                      # a second run copies nothing and agrees
    (box.arch / "cool/finals/rb_cool_s7381/model_config.json").write_bytes(b"other bytes")
    with pytest.raises(SystemExit, match="already holds other bytes"):
        MF.archive()
    (box.arch / "cool/finals/rb_cool_s7381/model_config.json").write_bytes(
        (box.runs[0] / "model_config.json").read_bytes())
    capsys.readouterr()
    MF.arm()
    doc = json.loads(MF.OUT.read_text())
    assert [e["id"] for e in doc["calibrated"]] == list(COOL_ROWS) == list(RULE.ROWS)
    assert f"6 rows, 7 references; sha256 {sha(MF.OUT)}" in capsys.readouterr().out
    for e, s in zip(doc["calibrated"][3:], SEEDS):
        d = box.arch / "cool" / "finals" / f"rb_cool_s{s}"
        assert (e["family"], e["seed"], e["step"], e["sha256"], e["path"], e["finals_json"], e["parent"]) == (
            "cool", s, 480_000_170 + s, sha(d / "final_model.zip"), str(d / "final_model.zip"),
            str(d / "finals.json"), f"rb_x74_swapdose_s{s - 10}")
    # the armed manifest is what the cross tool and the frozen rule take
    assert SP.manifest(COOL) == doc
    assert [f.id for f in SP.load([*doc["calibrated"], *doc["references"]], registration_name=COOL)][:6] == list(COOL_ROWS)
    cells, shas = C.plan("forum72", registration=COOL)
    assert len(cells) == 42 and shas["row_ids"] == list(COOL_ROWS) and shas["schedule_seed"] == 2
    rows, ref_ids, ref_shas = RULE._registered()
    assert rows == {e["id"]: e["sha256"] for e in doc["calibrated"]} and len(ref_ids) == len(ref_shas) == 7
    with pytest.raises(SystemExit, match="this step runs once, on the registration's manifest"):
        MF.arm()
    assert MF.check() == 0
    # the slots: the spec's `final` refs are not ready before the step and settle on the slot's file after it
    def ref_of(s):
        r = MS.spec()["models"][f"cool_s{s}"]["ref"]
        move = lambda p: p.replace(MS.ARCHIVE, str(box.arch))  # noqa: E731
        return ModelRef(kind="final", run=move(r["run"]), min_step=r["min_step"], quiet_s=r["quiet_s"],
                        done_marker=(move(r["done_marker"][0]), r["done_marker"][1]))

    def step_of(z):
        return int(json.loads((Path(z).parent / "metadata.json").read_text())["num_timesteps"])

    later = time.time() + 301
    assert all(isinstance(RM.settled_final(ref_of(s), now=later, step_of=step_of), RM.NotReady) for s in SEEDS)
    MF.slots()
    root = box.arch / "cool" / "kakuna_slots"
    marker = (root / "SLOTS_VERIFIED").read_text().splitlines()
    assert marker[0] == MF.MARKER_TEXT == "COOL KAKUNA SLOTS VERIFIED" and len(marker) == 4
    for s, line in zip(SEEDS, marker[1:]):
        slot = root / f"cool_s{s}"
        assert sorted(p.name for p in slot.iterdir()) == sorted(MF.SLOTTED)
        assert line == f"cool_s{s} {sha(slot / 'final_model.zip')} step {480_000_170 + s}"
        assert sha(slot / "final_model.zip") == doc["calibrated"][3 + SEEDS.index(s)]["sha256"]
        assert RM.settled_final(ref_of(s), now=later, step_of=step_of) == slot / "final_model.zip"
        assert isinstance(RM.settled_final(ref_of(s), now=time.time(), step_of=step_of), RM.NotReady)   # not quiet yet
    assert MS.MARKER == [f"{MS.SLOTS}/SLOTS_VERIFIED", MF.MARKER_TEXT]
    (root / "cool_s7382" / "final_model.zip").write_bytes(b"other bytes")
    with pytest.raises(SystemExit, match="already holds other bytes"):
        MF.slots()
    # no step wrote, moved or removed anything under a run dir
    assert tree(box.models) == before
    # `check` names a file that changed
    Path(doc["calibrated"][4]["path"]).write_bytes(b"retrained")
    capsys.readouterr()
    assert MF.check() == 1 and "cool_s7382: sha256 differs" in capsys.readouterr().out


# --------------------------------------------- what the cross tool writes against what the FROZEN rule takes
#: a cell's five-way pair counts (ascending pair score from the row's side): 50.0 pp, 52.0 pp
EVEN, PLUS2 = [100, 50, 200, 50, 100], [90, 50, 200, 50, 110]


def played_legs(world, registration, lever_cells, legs=U):
    """Plan, record and READ each leg of ``registration`` in the stand-in ``world`` (each leg in its own ledger
    root): the three control rows' cells hold :data:`EVEN`, the three lever rows' ``lever_cells``. Returns
    {leg: the path of the leg's ``report.json``, as ``main.refcal.cross`` wrote it}."""
    cells = {n: (EVEN if n < 21 else lever_cells) for n in range(42)}
    out = {}
    for leg in legs:
        p = plan_in(world, leg, registration=registration)
        ledger = world.tmp / f"ledger_{registration}_{leg}"
        play(ledger, p.shas, cells=cells)
        assert C.read(p.work, ledger)["outcome"] == "READ"
        out[leg] = p.work / "report.json"
    return out


@pytest.fixture()
def gate_world(tmp_path, monkeypatch):
    """The armed gate manifest on stand-in files, and the frozen rule's two manifest paths pointed at it."""
    w = make_world(tmp_path, monkeypatch, registration=COOL, doc=cool_doc())
    g1 = tmp_path / "g1"
    g1.mkdir()
    (g1 / "files.json").write_text(json.dumps({"references": w.doc["references"]}))
    monkeypatch.setattr(RULE, "FILES", w.path)
    monkeypatch.setattr(RULE, "G1", g1)
    w.g1 = g1 / "files.json"
    return w


def test_the_reports_the_cool_entry_writes_are_exactly_what_the_frozen_gate_takes(gate_world, capsys):
    reports = played_legs(gate_world, COOL, PLUS2, legs=SP.LEGS)
    rows, ref_ids, ref_shas = RULE._registered()
    for leg in SP.LEGS:
        rep = json.loads(reports[leg].read_text())
        assert RULE.leg_problems(rep, leg, rows, ref_ids, ref_shas, pool=leg == "pool") == []
        assert rep["schema"] == RULE.REPORT_SCHEMA == "cool_leg_v1" and rep["row_ids"] == list(RULE.ROWS)
        # the gate is played on schedule seed 2, both arms: the report names it, the rows on record carry it, and
        # the frozen rule takes no report that does not
        assert rep["schedule_seed"] == 2 == RULE.SCHEDULE_SEED == SP.registration(COOL).schedule_seed
        shas = json.loads((reports[leg].parent / "shas.json").read_text())
        argv = C.play_argv("PY", reports[leg].parent, shas, "cuda", gate_world.tmp)
        assert argv[argv.index("--seed") + 1] == "2"
        rows_on_record = C.request_rows(gate_world.tmp / f"ledger_{COOL}_{leg}", shas["family"], shas["request"])
        assert len(rows_on_record) == 42 and {r["seed"]["schedule_seed"] for r in rows_on_record} == {2}
    legs = [str(reports[leg]) for leg in U]
    out = RULE.gate(legs[::-1], str(reports["pool"]))                 # the order the legs are handed in is free
    assert out["inconclusive"] == [] and out["rows"] == list(RULE.ROWS) and out["legs"] == list(U)
    assert (out["schema"], out["prereg"]) == ("cool_gate_v1", SP.registration(COOL).prereg)
    # the statistic on hand-built cells: every control cell 50.0 pp, every fork cell 52.0 pp
    assert out["H_pp"] == pytest.approx({**{r: 50.0 for r in RULE.ROWS[:3]}, **{r: 52.0 for r in RULE.ROWS[3:]}})
    assert out["d_pp"] == pytest.approx({"s7381": 2.0, "s7382": 2.0, "s7383": 2.0}) and out["D_pp"] == pytest.approx(2.0)
    assert out["s2_pp2"] == pytest.approx(0.0, abs=1e-18) and out["labels"] == []
    assert out["v_pp2"] == out["v_floor_pp2"] == pytest.approx(2 * 0.5 ** 2 / 3 + out["v_game_pp2"])
    assert out["lo_pp"] == pytest.approx(2.0 - RULE.Z90 * out["v_floor_pp2"] ** 0.5) and out["lo_pp"] > 1.0
    assert (out["class"], out["next"], out["at_boundary"]) == ("AHEAD", "PLAY-KAKUNA", False)
    assert out["reported"]["per_panel_D_pp"] == pytest.approx({leg: 2.0 for leg in U})
    assert out["reported"]["pair_redraw_bootstrap"]["seed"] == 20261222
    pool = out["reported"]["pool"]
    assert "not_read" not in pool and pool["D_pp"] == pytest.approx(2.0)
    # the CLI: the class and the file
    gate_json = gate_world.tmp / "gate.json"
    assert RULE.main(["gate", "--legs", *legs, "--pool", str(reports["pool"]), "--out", str(gate_json)]) == 0
    said = capsys.readouterr().out
    assert said.startswith("COOL gate: AHEAD -> PLAY-KAKUNA; D = +2.00 pp [+1.") and "\n  - " not in said
    assert json.loads(gate_json.read_text())["class"] == "AHEAD"
    assert RULE.main(["verdict", "--gate", str(gate_json), "--out", str(gate_world.tmp / "verdict.json")]) == 0
    assert "COOL verdict: AHEAD, KAKUNA NOT YET READ" in capsys.readouterr().out
    verdict = json.loads((gate_world.tmp / "verdict.json").read_text())
    assert (verdict["schema"], verdict["kakuna"], verdict["candidate"]) == ("cool_verdict_v1", "PENDING", None)


def test_equal_arms_read_not_separated_and_the_gate_plays_no_kakuna_game(gate_world):
    reports = played_legs(gate_world, COOL, EVEN)
    out = RULE.gate([str(reports[leg]) for leg in U])
    assert (out["class"], out["next"], out["D_pp"]) == ("NOT-SEPARATED", "NO-KAKUNA-GAME", pytest.approx(0.0))
    assert RULE.verdict(out)["label"] == "NOT-AHEAD (NOT-SEPARATED)"
    assert (RULE.verdict(out)["candidate"], RULE.verdict(out)["kakuna"]) == (False, "NOT-PLAYED")
    with pytest.raises(SystemExit, match="the gate is not AHEAD: no Kakuna game is registered"):
        RULE.verdict(out, {"rule": "b1_kakuna"})


def test_the_frozen_gate_takes_nothing_but_the_three_registered_legs(gate_world, tmp_path_factory, monkeypatch):
    reports = played_legs(gate_world, COOL, PLUS2, legs=SP.LEGS)
    legs = [str(reports[leg]) for leg in U]

    def inconclusive(paths, why):
        out = RULE.gate(paths)
        assert (out["class"], out["next"]) == ("INCONCLUSIVE", "NO-KAKUNA-GAME") and "D_pp" not in out
        assert any(why in p for p in out["inconclusive"]), out["inconclusive"]
        assert RULE.verdict(out)["label"] == "GATE-INCONCLUSIVE"

    inconclusive([legs[0], legs[0], legs[2]], "not one each of")
    inconclusive([legs[0], legs[1], str(reports["pool"])], "not one each of")
    # a rehearsal's report never reads
    reh = plan_in(gate_world, "p72", rehearsal_pairs=2, registration=COOL)
    play(gate_world.tmp / "ledger_rehearsal", reh.shas)
    assert C.read(reh.work, gate_world.tmp / "ledger_rehearsal")["outcome"] == "REHEARSAL"
    inconclusive([legs[0], legs[1], str(reh.work / "report.json")], "p72: read is False, not True")
    # an edited report: other bytes in a row, a cell short of 500 pairs, an INCONCLUSIVE leg
    rep = json.loads(reports["p72"].read_text())
    for edit, why in ((lambda r: r["row_sha256"].__setitem__(4, "f" * 64), "p72: row_sha256 is"),
                      (lambda r: r["pair_counts"][5][6].__setitem__(2, 199), "pair_counts is not 6 x 7 cells of exactly"),
                      (lambda r: r.update(read=False, inconclusive=["a cell is missing"]), "lists inconclusive reasons"),
                      (lambda r: r.update(play_pin="0" * 40), "p72: play_pin is"),
                      (lambda r: r.update(regime_ids=json.loads(reports["forum72"].read_text())["regime_ids"]),
                       "two legs share a regime id"),
                      (lambda r: r["played_on"][0].update(device="cpu"), "not one venue")):
        bad = json.loads(json.dumps(rep))
        edit(bad)
        (gate_world.tmp / "edited.json").write_text(json.dumps(bad))
        inconclusive([legs[0], legs[1], str(gate_world.tmp / "edited.json")], why)
    # H1 OPP-T's gate reports (the same control files, its own schema, rows and schedule seed) are never COOL's
    h1 = make_world(tmp_path_factory.mktemp("h1"), monkeypatch, registration=H1, doc=h1_doc())
    theirs = [str(p) for p in played_legs(h1, H1, PLUS2).values()]
    inconclusive(theirs, "schema is 'h1_opp_t_leg_v1'")
    inconclusive(theirs, "the leg was not played on the registered schedule seed 2 (its report names 1)")


SEED_REASON = "the leg was not played on the registered schedule seed 2"


@pytest.mark.parametrize("edit, named", [
    (lambda r: r.pop("schedule_seed"), "None"),                       # a report that names no seed: one played on 0
    (lambda r: r.update(schedule_seed=1), "1"),                       # H1 OPP-T's seed
    (lambda r: r.update(schedule_seed=0), "0"),                       # G3's
    (lambda r: r.update(schedule_seed="2"), "'2'"),
    (lambda r: r.update(schedule_seed=2.0), "2.0"),
    (lambda r: r.update(schedule_seed=True), "True"),
])
def test_a_leg_that_does_not_name_schedule_seed_2_is_inconclusive(gate_world, capsys, edit, named):
    """The check H1 OPP-T's rule does not have: a report with no ``schedule_seed``, or another, is no leg of COOL."""
    reports = played_legs(gate_world, COOL, PLUS2, legs=SP.LEGS)
    legs = [str(reports[leg]) for leg in U]
    assert RULE.gate(legs, str(reports["pool"]))["class"] == "AHEAD"
    for leg in U:                                                     # whichever of the three legs it is
        bad = json.loads(reports[leg].read_text())
        edit(bad)
        path = gate_world.tmp / f"off_seed_{leg}.json"
        path.write_text(json.dumps(bad))
        out = RULE.gate([str(path) if x == leg else str(reports[x]) for x in U])
        assert (out["class"], out["next"]) == ("INCONCLUSIVE", "NO-KAKUNA-GAME") and "D_pp" not in out
        assert out["inconclusive"] == [f"{leg}: {SEED_REASON} (its report names {named})"]
    # the CLI names the reason and exits 6
    gate_json = gate_world.tmp / "gate.json"
    assert RULE.main(["gate", "--legs", legs[0], legs[1], str(path), "--out", str(gate_json)]) == 6
    said = capsys.readouterr().out
    assert said.startswith("COOL gate: INCONCLUSIVE -> NO-KAKUNA-GAME\n  - p72: " + SEED_REASON)
    # the pool report too: it is REPORTED, so the class stands and the pool's figure is withheld with the reason
    pool = json.loads(reports["pool"].read_text())
    edit(pool)
    (gate_world.tmp / "off_seed_pool.json").write_text(json.dumps(pool))
    out = RULE.gate(legs, str(gate_world.tmp / "off_seed_pool.json"))
    assert out["class"] == "AHEAD" and out["reported"]["pool"] == {
        "not_read": [f"pool: {SEED_REASON} (its report names {named})"]}


# ------------------------------------------------------- Amendment 0: the Kakuna spec, and the verdict on a record
def _strip(spec):
    """A Kakuna spec without the fields H1's and COOL's are registered to differ in."""
    d = json.loads(json.dumps(spec))
    d.update(read=None, prereg=None, note=None)
    d["anchor"]["kakuna"]["unit_seeds"] = None
    d["decision"]["params"]["bootstrap"]["seed"] = None
    for m in d["models"].values():
        if m["ref"]["kind"] == "final":
            m["ref"].update(run=Path(m["ref"]["run"]).name, done_marker=None)
    return d


def test_the_committed_spec_is_the_writers_and_is_h1s_with_the_rows_renamed():
    text = (HERE / "read_spec_kakuna.json").read_text()
    spec = json.loads(text)
    assert spec == MS.spec() and text == json.dumps(MS.spec(), indent=1) + "\n"
    digest = hashlib.sha256(text.encode()).hexdigest()
    at_pin = json.loads((HERE / "check_spec_at_pin.txt").read_text())
    assert (at_pin["sha256"], at_pin["sha256_final"], at_pin["read"], at_pin["rule"]) == (
        digest, True, RULE.READ_NAME, "b1_kakuna")
    assert at_pin["pin"] == {"commit": RULE.PLAY_PIN, "files": [], "head": RULE.PLAY_PIN, "is_head": True,
                             "play_path_differs_at_head": 0}
    assert sorted(at_pin["models"]) == sorted(RULE.ROWS)
    # what PREREG §8.1 fixes
    assert (spec["read"], spec["pin"], spec["decision"]["rule"]) == (RULE.READ_NAME, RULE.PLAY_PIN, "b1_kakuna")
    assert spec["prereg"] == "designs/research_state/measurements/cool_2026-12-22/PREREG.md"
    group = spec["anchor"]["kakuna"]
    assert (group["opponent"], group["teamsets"], group["unit_seeds"], group["models"]) == (
        "metamon:Kakuna", [*U, "home72"], "940-979", list(RULE.ROWS))
    p = spec["decision"]["params"]
    assert p["games_per_panel"] == 800 == 40 * 20 and 6 * 4 * 800 == 19_200 and p["level"] == 0.9
    # the names `cool_rule.py verdict` reads
    assert set(p["contrasts"]) == {"cool_U", "cool_home", "cool_F", "cool_H", "cool_P"}
    assert p["nets"] == {"cool_net": ["cool_home", "cool_U"]}
    assert p["reported_contrasts"] == ["cool_F", "cool_H", "cool_P"]
    assert p["contrasts"]["cool_U"] == {"arms": {"cool": 1, "ctl": -1}, "panels": list(U)}
    assert p["contrasts"]["cool_home"] == {"arms": {"cool": 1, "ctl": -1}, "panels": ["home72"]}
    # the six files: the control pinned at the manifest's (§3's) sha256, the forks on the slots `make_files.py` fills
    rows = {e["id"]: e for e in json.loads((HERE / "files.json").read_text())["calibrated"]}
    slots = MF.ARCHIVE / "cool" / "kakuna_slots"
    for s in SEEDS:
        ctl, cool = spec["models"][f"ctl_s{s}"], spec["models"][f"cool_s{s}"]
        assert (ctl["arm"], ctl["seed"], ctl["ref"]) == ("ctl", s, {
            "kind": "pinned", "sha256": rows[f"ctl_s{s}"]["sha256"], "path": rows[f"ctl_s{s}"]["path"]})
        assert (cool["arm"], cool["seed"], cool["ref"]) == ("cool", s, {
            "kind": "final", "run": str(slots / f"cool_s{s}"), "min_step": MF.TARGET, "quiet_s": 300,
            "done_marker": [str(slots / "SLOTS_VERIFIED"), MF.MARKER_TEXT]})
    # H1's spec with the rows renamed: every other field is equal
    h1 = json.loads(renamed((H1_DIR / "read_spec_kakuna.json").read_text()))
    assert _strip(spec) == _strip(h1)
    assert (h1["anchor"]["kakuna"]["unit_seeds"], h1["decision"]["params"]["bootstrap"]["seed"]) == ("900-939", 20261221)
    assert p["bootstrap"] == {"draws": 10000, "seed": 20261222}


def test_the_frozen_verdict_reads_the_committed_specs_names_and_sha256(gate_world):
    """`cool_rule.py verdict` on a stand-in record shaped by the COMMITTED spec: its read name, its sha256, its
    contrast and net names, and the manifest's six files. Nothing of a real record is read."""
    spec = json.loads(RULE.SPEC.read_text())
    params = spec["decision"]["params"]
    con = lambda psi, cls: {"psi_pp": psi, "lo_pp": psi - 2, "hi_pp": psi + 2, "class": cls, "at_boundary": False}  # noqa: E731
    rec = {"rule": spec["decision"]["rule"], "read": spec["read"],
           "spec_sha256": hashlib.sha256(RULE.SPEC.read_bytes()).hexdigest(), "completeness": {"class": "COMPLETE"},
           "models": {e["id"]: {"sha256": e["sha256"]} for e in gate_world.doc["calibrated"]},
           "decision": {"decision": {"class": "CLASSIFIED"},
                        "contrasts": {k: con(2.5 if k == "cool_U" else 0.0, "POSITIVE" if k == "cool_U" else "SPANS-ZERO")
                                      for k in params["contrasts"]},
                        "nets": {k: {"sum_pp": 2.5, "sign": ">= 0", "at_boundary": False,
                                     "reported_interval": {"lo_pp": -0.5, "hi_pp": 5.5}} for k in params["nets"]}}}
    assert list(rec["models"]) == list(spec["models"])
    gate = {"class": "AHEAD", "D_pp": 2.0, "lo_pp": 1.2, "hi_pp": 2.8}
    assert RULE.void_reasons(rec) == []
    out = RULE.verdict(gate, rec)
    assert (out["label"], out["candidate"], out["kakuna"]) == ("CANDIDATE (U POSITIVE)", True, "READ")
    assert set(out["reported"]) == set(params["reported_contrasts"])
    for edit, why in ((lambda r: r.update(read="h1_opp_t_kakuna_2026-12-21"), "not cool_kakuna_2026-12-22"),
                      (lambda r: r.update(spec_sha256="0" * 64), "not the registered"),
                      (lambda r: r["models"]["cool_s7382"].update(sha256="0" * 64), "are not the registered six")):
        bad = json.loads(json.dumps(rec))
        edit(bad)
        assert RULE.verdict(gate, bad)["label"] == "VOID" and any(why in w for w in RULE.void_reasons(bad))
    # each label of §9's table, from the record's classes alone
    for u_cls, net, want in (("SPANS-ZERO", ">= 0", "CANDIDATE (U NOT RESOLVED)"), ("POSITIVE", "< 0", "PRICE-TOO-HIGH"),
                             ("NEGATIVE", ">= 0", "NOT-A-CANDIDATE (U NEGATIVE)")):
        r2 = json.loads(json.dumps(rec))
        r2["decision"]["contrasts"]["cool_U"]["class"] = u_cls
        r2["decision"]["nets"]["cool_net"]["sign"] = net
        assert RULE.verdict(gate, r2)["label"] == want
