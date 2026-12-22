"""Pins Amendment 0's read tools of H1 OPP-T (PREREG §5.4): the manifests and their tool (``make_files.py``), the
Kakuna spec and its writer (``make_spec.py``), what the cross tool's ``h1_opp_t`` entry writes against what the
FROZEN rule (``h1_rule.py gate`` / ``verdict``) takes, and the REPORTED half-dose figure (``half_dose_report.py``).

Every file here is a stand-in under ``tmp_path``: no model, no game, nothing under ``models/`` or the archive. The
committed manifests and spec are read (never the files they name). ``h1_rule.py`` is loaded by path and only its
``FILES`` / ``G1`` paths are pointed at the stand-ins; none of its arithmetic is touched.

    PYTHONPATH=<worktree>/src python -m pytest designs/research_state/measurements/h1_opp_t_2026-12-21/read_tools_test.py -q
"""
from __future__ import annotations

import dataclasses
import hashlib
import importlib.util
import json
import time
from pathlib import Path
from types import SimpleNamespace

import pytest

from main.reads import models as RM
from main.reads.spec import ModelRef
from main.refcal import cross as C
from main.refcal import spec as SP
from main.refcal.cross_test import play, plan_in
from main.refcal.spec_test import H1_HALF_ROWS, H1_ROWS, h1_doc, h1_half_doc, make_world
from utils.paths import repo_path

HERE = Path(__file__).resolve().parent
MEAS = HERE.parent
U = ("forum72", "heldout72_hpfix", "p72")
SEEDS = (7381, 7382, 7383)
H1, H1H = "h1_opp_t", "h1_opp_t_half"
GATE_WORDS = ("AHEAD", "NOT-SEPARATED", "BEHIND")


def _load(name: str):
    spec = importlib.util.spec_from_file_location(f"h1_read_tools_{name}", HERE / f"{name}.py")
    assert spec is not None and spec.loader is not None
    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)
    return mod


MF, MS, RULE, HD = _load("make_files"), _load("make_spec"), _load("h1_rule"), _load("half_dose_report")
PREREG = (HERE / "PREREG.md").read_text()


def sha(path: Path) -> str:
    return hashlib.sha256(Path(path).read_bytes()).hexdigest()


# ------------------------------------------------------------------- the committed manifests, spec and logs
def test_the_tools_names_are_the_frozen_rules_and_the_registrys():
    h1, half = SP.registration(H1), SP.registration(H1H)
    assert (RULE.REPORT_SCHEMA, RULE.ROWS, RULE.U, RULE.PAIRS, RULE.PLAY_PIN) == (
        h1.report_schema, H1_ROWS, SP.LEGS[:3], SP.PAIRS, SP.PLAY_PIN)
    assert (RULE.FILES, RULE.SPEC) == (HERE / "files.json", HERE / "read_spec_kakuna.json")
    assert HERE / h1.rule_file == HERE / "h1_rule.py" and HERE / "files.json" == repo_path(h1.manifest)
    assert (HD.REPORT_SCHEMA, HD.ROWS, HD.FILES) == (half.report_schema, H1_HALF_ROWS, repo_path(half.manifest))
    assert HD.RULE == HERE / "h1_rule.py" and HERE / half.rule_file == HERE / "half_dose_report.py"
    assert [HD.gate_row(r) for r in HD.ROWS] == list(RULE.ROWS)
    assert (MF.OUT, MF.OUT_HALF, MF.SEEDS, MF.U) == (RULE.FILES, HD.FILES, RULE.SEEDS, RULE.U)
    assert MF.TARGET == MS.TARGET_STEP == 480_000_170 and "--steps 480000170" in PREREG


def test_the_committed_gate_manifest_is_the_three_control_rows_or_the_armed_six():
    """Until Amendment 1 (`arm`) the manifest holds three rows and the cross tool refuses it; after it, six."""
    doc = json.loads((HERE / "files.json").read_text())
    g1 = json.loads((MEAS / "g1_refcal_2026-12-19" / "files.json").read_text())
    ids = [e["id"] for e in doc["calibrated"]]
    assert ids in (list(H1_ROWS[:3]), list(H1_ROWS))
    assert doc["references"] == g1["references"] and doc["schema"] == "h1_opp_t_files_v1"
    assert (doc["play_pin"], doc["panels"], doc["pairs"]) == (SP.PLAY_PIN, list(U), 500)
    for e, s in zip(doc["calibrated"][:3], SEEDS):
        d = f"/home/goodlad/gen3ai_archive/x76_swap_dose/finals/r1/rb_x76_swapdose_s{s}"
        assert (e["family"], e["seed"], e["sha256"], e["path"], e["finals_json"], e["parent"]) == (
            "ctl", s, MF.CTL_SHA[s], f"{d}/final_model.zip", f"{d}/finals.json", f"rb_x74_swapdose_s{s - 10}")
        assert f"`{e['sha256']}`" in PREREG and f"{e['step']:,}" in PREREG              # §3's table
    for e, s in zip(doc["calibrated"][3:], SEEDS):
        d = f"/home/goodlad/gen3ai_archive/h1_opp_t/finals/rb_h1_oppt_s{s}"
        assert (e["family"], e["seed"], e["path"], e["finals_json"]) == (
            "opt", s, f"{d}/final_model.zip", f"{d}/finals.json") and e["step"] >= MF.TARGET
    if len(ids) == 3:
        with pytest.raises(SP.SpecError, match="3 calibrated files and 7 references, not 6 and 7"):
            SP.manifest(H1)
        with pytest.raises(SystemExit, match="are not the registered six"):
            RULE._registered()
    else:
        assert SP.manifest(H1) == doc and list(RULE._registered()[0]) == list(H1_ROWS)


def test_the_committed_half_dose_manifest_names_section_6_1s_control_nodes():
    doc = json.loads((HERE / "files_half.json").read_text())
    g1 = json.loads((MEAS / "g1_refcal_2026-12-19" / "files.json").read_text())
    ids = [e["id"] for e in doc["calibrated"]]
    assert ids in (list(H1_HALF_ROWS[:3]), list(H1_HALF_ROWS))
    assert doc["references"] == g1["references"] and doc["schema"] == "h1_opp_t_half_files_v1"
    for e, s in zip(doc["calibrated"][:3], SEEDS):
        step = MF.CTL_HALF_STEP[s]
        assert (e["family"], e["seed"], e["step"], e["finals_json"], e["legs"]) == ("ctl10", s, step, None, list(U))
        assert e["path"] == (f"/home/goodlad/dev/gen3ai/models/rb_x76_swapdose_s{s}/checkpoints/"
                             f"checkpoint_{step}_steps.zip")
    assert "`rb_x76_swapdose_s738N/checkpoints/checkpoint_470000143_steps.zip`, `…470000238…`, `…470000200…`" in PREREG
    for e, s in zip(doc["calibrated"][3:], SEEDS):
        assert (e["family"], e["seed"], e["finals_json"], e["legs"]) == ("opt10", s, None, list(U))
        assert MF.HALF_LO <= e["step"] < MF.HALF_HI and f"/rb_h1_oppt_s{s}/checkpoints/" in e["path"]
    # no file is both a gate row and a half-dose row
    gate = {e["sha256"] for e in json.loads((HERE / "files.json").read_text())["calibrated"]}
    assert not gate & {e["sha256"] for e in doc["calibrated"]}
    if len(ids) == 3:
        with pytest.raises(SP.SpecError, match="3 calibrated files and 7 references, not 6 and 7"):
            SP.manifest(H1H)
        with pytest.raises(SystemExit, match="are not the registered six"):
            HD.registered()
    else:
        assert SP.manifest(H1H) == doc


def _strip(spec):
    """A Kakuna spec without the fields G3's and H1's are registered to differ in."""
    d = json.loads(json.dumps(spec))
    d.update(read=None, prereg=None, note=None)
    d["anchor"]["kakuna"]["unit_seeds"] = None
    d["decision"]["params"]["bootstrap"]["seed"] = None
    for m in d["models"].values():
        if m["ref"]["kind"] == "final":
            m["ref"].update(run=Path(m["ref"]["run"]).name, done_marker=None)
    return d


def test_the_committed_spec_is_the_writers_and_is_g3s_with_the_rows_renamed():
    text = (HERE / "read_spec_kakuna.json").read_text()
    spec = json.loads(text)
    assert spec == MS.spec() and text == json.dumps(MS.spec(), indent=1) + "\n"
    digest = hashlib.sha256(text.encode()).hexdigest()
    at_pin = json.loads((HERE / "check_spec_at_pin.txt").read_text())
    assert (at_pin["sha256"], at_pin["sha256_final"], at_pin["read"], at_pin["rule"]) == (
        digest, True, RULE.READ_NAME, "b1_kakuna")
    assert at_pin["pin"] == {"commit": RULE.PLAY_PIN, "files": [], "head": RULE.PLAY_PIN, "is_head": True,
                             "play_path_differs_at_head": 0}
    assert at_pin["models"] == list(RULE.ROWS)
    # what PREREG §8.1 fixes
    assert (spec["read"], spec["pin"], spec["decision"]["rule"]) == (RULE.READ_NAME, RULE.PLAY_PIN, "b1_kakuna")
    group = spec["anchor"]["kakuna"]
    assert (group["opponent"], group["teamsets"], group["unit_seeds"], group["models"]) == (
        "metamon:Kakuna", [*U, "home72"], "900-939", list(RULE.ROWS))
    p = spec["decision"]["params"]
    assert p["games_per_panel"] == 800 == 40 * 20 and 6 * 4 * 800 == 19_200 and p["level"] == 0.9
    # the names `h1_rule.py verdict` reads
    assert set(p["contrasts"]) == {"opt_U", "opt_home", "opt_F", "opt_H", "opt_P"}
    assert p["nets"] == {"opt_net": ["opt_home", "opt_U"]} and p["reported_contrasts"] == ["opt_F", "opt_H", "opt_P"]
    assert p["contrasts"]["opt_U"] == {"arms": {"opt": 1, "ctl": -1}, "panels": list(U)}
    assert p["contrasts"]["opt_home"] == {"arms": {"opt": 1, "ctl": -1}, "panels": ["home72"]}
    # the six files: the control pinned at the manifest's (§3's) sha256, the forks on the slots `make_files.py` fills
    rows = {e["id"]: e for e in json.loads((HERE / "files.json").read_text())["calibrated"]}
    slots = MF.ARCHIVE / "h1_opp_t" / "kakuna_slots"
    for s in SEEDS:
        ctl, opt = spec["models"][f"ctl_s{s}"], spec["models"][f"opt_s{s}"]
        assert (ctl["arm"], ctl["seed"], ctl["ref"]) == ("ctl", s, {
            "kind": "pinned", "sha256": rows[f"ctl_s{s}"]["sha256"], "path": rows[f"ctl_s{s}"]["path"]})
        assert (opt["arm"], opt["seed"], opt["ref"]) == ("opt", s, {
            "kind": "final", "run": str(slots / f"opt_s{s}"), "min_step": MF.TARGET, "quiet_s": 300,
            "done_marker": [str(slots / "SLOTS_VERIFIED"), MF.MARKER_TEXT]})
    # G3's spec with the rows renamed: every other field is equal
    g3 = json.loads((MEAS / "g3_sixes_2026-12-20" / "read_spec_kakuna.json").read_text().replace("six", "opt"))
    assert _strip(spec) == _strip(g3)
    assert (g3["anchor"]["kakuna"]["unit_seeds"], g3["decision"]["params"]["bootstrap"]["seed"]) == ("800-839", 20261220)
    assert p["bootstrap"] == {"draws": 10000, "seed": 20261221}


def test_the_unit_seeds_are_the_block_the_registered_rule_gives_and_no_committed_spec_names_one():
    log = (HERE / "unit_seeds_check.log").read_text()
    assert log.rstrip().endswith("THE BLOCK BY THE REGISTERED RULE: 900-939")
    assert "3. block 900-939: seeds named by a committed spec: 0; seeds carried by an archived cell directory: 0" in log
    # a tripwire on the committed specs as they are NOW (files named `*spec*.json`; the log above is the full
    # check, archive included): a read registered after Amendment 0 must not name one of this read's unit seeds
    mine, seen = set(range(900, 940)), 0
    for f in MEAS.rglob("*spec*.json"):
        try:
            d = json.loads(f.read_text())
        except ValueError:
            continue
        if f.parent == HERE or not (isinstance(d, dict) and d.get("schema") == "gen3_read_spec_v1"):
            continue
        for name, a in (d.get("anchor") or {}).items():
            named, seen = set(), seen + 1
            for part in str(a.get("unit_seeds")).split(","):
                lo, _, hi = part.strip().partition("-")
                named |= set(range(int(lo), int(hi or lo) + 1))
            assert not named & mine, f"{f}: group {name} names a unit seed in 900-939, H1 OPP-T's registered block"
    assert seen >= 126 and f"({seen} groups;" in log or seen > 126     # the log's own count, or a spec landed since


def test_the_kakuna_reach_log_is_g3s_up_to_the_arm_name():
    g3 = (MEAS / "g3_sixes_2026-12-20" / "kakuna_power.log").read_text()
    assert (HERE / "kakuna_power.log").read_text() == g3.replace("six", "opt")
    assert "opt_U (three unfamiliar panels): SE 1.02 pp, 90 % half-width 2.18 pp" in g3.replace("six", "opt")


# ----------------------------------------------------------------------------- make_files.py on a stand-in box
@pytest.fixture()
def box(tmp_path, monkeypatch):
    """A stand-in box: X76's three archived finals with their records, their 470M checkpoints, G1's manifest of
    seven references, and three ENDED fork run dirs. ``make_files.py``'s roots and outputs point into it."""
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
        ck = models / f"rb_x76_swapdose_s{s}" / "checkpoints"
        ck.mkdir(parents=True)
        (ck / f"checkpoint_{MF.CTL_HALF_STEP[s]}_steps.zip").write_bytes(f"control 470M node {s}".encode())
        run = models / f"rb_h1_oppt_s{s}"
        (run / "checkpoints").mkdir(parents=True)
        for f in MF.COPIED:
            (run / f).write_bytes(f"fork {s} {f}".encode())
        (run / "metadata.json").write_text(json.dumps({"num_timesteps": 480_000_170 + s}))
        for step in (460_000_090, 469_000_083, 470_000_150 + s, 471_000_194, 480_000_170 + s):
            (run / "checkpoints" / f"checkpoint_{step}_steps.zip").write_bytes(f"fork {s} node {step}".encode())
        (run / "checkpoints" / f"checkpoint_{470_000_150 + s}_steps.json").write_text("{}")
    for name, value in (("ARCHIVE", arch), ("MODELS", models), ("G1_FILES", g1), ("OUT", reg / "files.json"),
                        ("OUT_HALF", reg / "files_half.json"), ("CTL_SHA", ctl_sha)):
        monkeypatch.setattr(MF, name, value)
    monkeypatch.setattr(RULE, "FILES", reg / "files.json")
    monkeypatch.setattr(RULE, "G1", g1.parent)
    monkeypatch.setattr(HD, "FILES", reg / "files_half.json")
    monkeypatch.setattr(HD, "G1_FILES", g1)
    for name, out in ((H1, MF.OUT), (H1H, MF.OUT_HALF)):
        monkeypatch.setitem(SP.REGISTRATIONS, name, dataclasses.replace(SP.REGISTRATIONS[name], manifest=str(out)))
    return SimpleNamespace(tmp=tmp_path, arch=arch, models=models, g1=g1, ctl_sha=ctl_sha,
                           runs=[models / f"rb_h1_oppt_s{s}" for s in SEEDS])


def tree(root: Path) -> dict:
    return {str(p.relative_to(root)): sha(p) for p in sorted(root.rglob("*")) if p.is_file()}


def test_register_writes_three_control_rows_which_the_cross_tool_and_the_rule_refuse(box, capsys):
    assert MF.MODES["register"]() is None
    doc = json.loads(MF.OUT.read_text())
    assert [e["id"] for e in doc["calibrated"]] == list(H1_ROWS[:3]) and len(doc["references"]) == 7
    assert doc["references"] == json.loads(box.g1.read_text())["references"]
    assert [e["sha256"] for e in doc["calibrated"]] == [box.ctl_sha[s] for s in SEEDS]
    assert f"3 rows, 7 references; sha256 {sha(MF.OUT)}" in capsys.readouterr().out
    with pytest.raises(SP.SpecError, match="3 calibrated files and 7 references, not 6 and 7"):
        C.plan("forum72", registration=H1)
    with pytest.raises(SystemExit, match="are not the registered six"):
        RULE._registered()
    assert MF.check() == 0
    # the steps of Amendment 1 out of order are refused, and nothing is written under the archive's h1_opp_t
    with pytest.raises(SystemExit, match="finals.json is missing: the archive step has not written"):
        MF.arm()
    with pytest.raises(SystemExit, match="holds no three fork rows yet: run `arm` first"):
        MF.slots()
    assert not (box.arch / "h1_opp_t").exists()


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
    with pytest.raises(SystemExit, match="rb_h1_oppt_s7383: recorded step 479999999 is below the target 480000170"):
        MF.archive()
    md.write_text(good)
    (box.runs[1] / "final_model.magnet.pt").rename(box.runs[1] / "kept")
    with pytest.raises(SystemExit, match=r"rb_h1_oppt_s7382: \['final_model.magnet.pt'\] missing"):
        MF.archive()
    (box.runs[1] / "kept").rename(box.runs[1] / "final_model.magnet.pt")
    assert not (box.arch / "h1_opp_t").exists()
    MF.archive()
    for s, run in zip(SEEDS, box.runs):
        d = box.arch / "h1_opp_t" / "finals" / f"rb_h1_oppt_s{s}"
        assert sorted(p.name for p in d.iterdir()) == sorted([*MF.COPIED, "finals.json"])
        rec = json.loads((d / "finals.json").read_text())
        assert (rec["schema"], rec["seed"], rec["run"], rec["step"], rec["source_dir"]) == (
            "x72_finals_v1", s, f"rb_h1_oppt_s{s}", 480_000_170 + s, str(run))
        assert {f: rec["files"][f]["sha256"] for f in MF.COPIED} == {f: sha(run / f) for f in MF.COPIED}
    MF.archive()                                                      # a second run copies nothing and agrees
    (box.arch / "h1_opp_t/finals/rb_h1_oppt_s7381/model_config.json").write_bytes(b"other bytes")
    with pytest.raises(SystemExit, match="already holds other bytes"):
        MF.archive()
    (box.arch / "h1_opp_t/finals/rb_h1_oppt_s7381/model_config.json").write_bytes(
        (box.runs[0] / "model_config.json").read_bytes())
    capsys.readouterr()
    MF.arm()
    doc = json.loads(MF.OUT.read_text())
    assert [e["id"] for e in doc["calibrated"]] == list(H1_ROWS) == list(RULE.ROWS)
    assert f"6 rows, 7 references; sha256 {sha(MF.OUT)}" in capsys.readouterr().out
    for e, s in zip(doc["calibrated"][3:], SEEDS):
        d = box.arch / "h1_opp_t" / "finals" / f"rb_h1_oppt_s{s}"
        assert (e["family"], e["seed"], e["step"], e["sha256"], e["path"], e["finals_json"], e["parent"]) == (
            "opt", s, 480_000_170 + s, sha(d / "final_model.zip"), str(d / "final_model.zip"),
            str(d / "finals.json"), f"rb_x74_swapdose_s{s - 10}")
    # the armed manifest is what the cross tool and the frozen rule take
    assert SP.manifest(H1) == doc
    assert [f.id for f in SP.load([*doc["calibrated"], *doc["references"]], registration_name=H1)][:6] == list(H1_ROWS)
    cells, shas = C.plan("forum72", registration=H1)
    assert len(cells) == 42 and shas["row_ids"] == list(H1_ROWS)
    rows, ref_ids, ref_shas = RULE._registered()
    assert rows == {e["id"]: e["sha256"] for e in doc["calibrated"]} and len(ref_ids) == len(ref_shas) == 7
    with pytest.raises(SystemExit, match="this step runs once, on the registration's manifest"):
        MF.arm()
    assert MF.check() == 0
    # the slots: the spec's `final` refs are not ready before the step and settle on the slot's file after it
    def ref_of(s):
        r = MS.spec()["models"][f"opt_s{s}"]["ref"]
        move = lambda p: p.replace(MS.ARCHIVE, str(box.arch))
        return ModelRef(kind="final", run=move(r["run"]), min_step=r["min_step"], quiet_s=r["quiet_s"],
                        done_marker=(move(r["done_marker"][0]), r["done_marker"][1]))

    def step_of(z):
        return int(json.loads((Path(z).parent / "metadata.json").read_text())["num_timesteps"])

    later = time.time() + 301
    assert all(isinstance(RM.settled_final(ref_of(s), now=later, step_of=step_of), RM.NotReady) for s in SEEDS)
    MF.slots()
    root = box.arch / "h1_opp_t" / "kakuna_slots"
    marker = (root / "SLOTS_VERIFIED").read_text().splitlines()
    assert marker[0] == MF.MARKER_TEXT == MS.MARKER[1] and len(marker) == 4
    for s, line in zip(SEEDS, marker[1:]):
        slot = root / f"opt_s{s}"
        assert sorted(p.name for p in slot.iterdir()) == sorted(MF.SLOTTED)
        assert line == f"opt_s{s} {sha(slot / 'final_model.zip')} step {480_000_170 + s}"
        assert sha(slot / "final_model.zip") == doc["calibrated"][3 + SEEDS.index(s)]["sha256"]
        assert RM.settled_final(ref_of(s), now=later, step_of=step_of) == slot / "final_model.zip"
        assert isinstance(RM.settled_final(ref_of(s), now=time.time(), step_of=step_of), RM.NotReady)   # not quiet yet
    (root / "opt_s7382" / "final_model.zip").write_bytes(b"other bytes")
    with pytest.raises(SystemExit, match="already holds other bytes"):
        MF.slots()
    # no step wrote, moved or removed anything under a run dir
    assert tree(box.models) == before
    # `check` names a file that changed
    Path(doc["calibrated"][4]["path"]).write_bytes(b"retrained")
    capsys.readouterr()
    assert MF.check() == 1 and "opt_s7382: sha256 differs" in capsys.readouterr().out


def test_the_half_dose_manifest_takes_each_forks_lowest_checkpoint_at_or_above_470m(box, capsys):
    MF.MODES["register-half"]()
    doc = json.loads(MF.OUT_HALF.read_text())
    assert [e["id"] for e in doc["calibrated"]] == list(H1_HALF_ROWS[:3])
    for e, s in zip(doc["calibrated"], SEEDS):
        f = box.models / f"rb_x76_swapdose_s{s}" / "checkpoints" / f"checkpoint_{MF.CTL_HALF_STEP[s]}_steps.zip"
        assert (e["family"], e["step"], e["path"], e["sha256"], e["finals_json"], e["legs"]) == (
            "ctl10", MF.CTL_HALF_STEP[s], str(f), sha(f), None, list(U))
    with pytest.raises(SP.SpecError, match="3 calibrated files and 7 references, not 6 and 7"):
        C.plan("forum72", registration=H1H)
    with pytest.raises(SystemExit, match="are not the registered six"):
        HD.registered()
    before = tree(box.models)
    # a fork whose 470M node is gone is refused: the next checkpoint is never substituted
    node = box.runs[1] / "checkpoints" / "checkpoint_470007532_steps.zip"
    kept = node.read_bytes()
    node.unlink()
    with pytest.raises(SystemExit, match=r"no checkpoint in \[470000000, 471000000\) \(the lowest at or above "
                                         r"470000000 is 471000194\): the fork's 470M node is gone"):
        MF.arm_half()
    node.write_bytes(kept)
    assert [e["id"] for e in json.loads(MF.OUT_HALF.read_text())["calibrated"]] == list(H1_HALF_ROWS[:3])
    capsys.readouterr()
    MF.MODES["arm-half"]()
    doc = json.loads(MF.OUT_HALF.read_text())
    assert [e["id"] for e in doc["calibrated"]] == list(H1_HALF_ROWS) == list(HD.ROWS)
    for e, s, run in zip(doc["calibrated"][3:], SEEDS, box.runs):
        f = run / "checkpoints" / f"checkpoint_{470_000_150 + s}_steps.zip"
        assert (e["family"], e["seed"], e["step"], e["path"], e["sha256"], e["finals_json"], e["legs"]) == (
            "opt10", s, 470_000_150 + s, str(f), sha(f), None, list(U))
    assert SP.manifest(H1H) == doc and len(C.plan("p72", registration=H1H)[0]) == 42
    assert list(HD.registered()[0]) == list(H1_HALF_ROWS)
    with pytest.raises(SystemExit, match="this step runs once"):
        MF.arm_half()
    assert tree(box.models) == before and MF.check() == 0
    out = capsys.readouterr().out
    assert "files.json: not written yet" in out and "files_half.json: 6 rows and 7 references re-hashed: all equal" in out


# --------------------------------------------- what the cross tool writes against what the FROZEN rule takes
#: a cell's five-way pair counts (ascending pair score from the row's side): 50.0 pp, 52.0 pp, 51.0 pp
EVEN, PLUS2, PLUS1 = [100, 50, 200, 50, 100], [90, 50, 200, 50, 110], [95, 50, 200, 50, 105]


def played_legs(world, registration, lever_cells, legs=U, **kw):
    """Plan, record and READ each leg of ``registration`` in the stand-in ``world`` (each leg in its own ledger
    root): the three control rows' cells hold :data:`EVEN`, the three lever rows' ``lever_cells``. Returns
    {leg: the path of the leg's ``report.json``, as ``main.refcal.cross`` wrote it}."""
    cells = {n: (EVEN if n < 21 else lever_cells) for n in range(42)}
    out = {}
    for leg in legs:
        p = plan_in(world, leg, registration=registration)
        ledger = world.tmp / f"ledger_{registration}_{leg}"
        play(ledger, p.shas, cells=cells, **kw.get(leg, {}))
        assert C.read(p.work, ledger)["outcome"] == "READ"
        out[leg] = p.work / "report.json"
    return out


@pytest.fixture()
def gate_world(tmp_path, monkeypatch):
    """The armed gate manifest on stand-in files, and the frozen rule's two manifest paths pointed at it."""
    w = make_world(tmp_path, monkeypatch, registration=H1, doc=h1_doc())
    g1 = tmp_path / "g1"
    g1.mkdir()
    (g1 / "files.json").write_text(json.dumps({"references": w.doc["references"]}))
    monkeypatch.setattr(RULE, "FILES", w.path)
    monkeypatch.setattr(RULE, "G1", g1)
    w.g1 = g1 / "files.json"
    return w


def test_the_reports_the_h1_entry_writes_are_exactly_what_the_frozen_gate_takes(gate_world, capsys):
    reports = played_legs(gate_world, H1, PLUS2, legs=SP.LEGS)
    rows, ref_ids, ref_shas = RULE._registered()
    for leg in SP.LEGS:
        rep = json.loads(reports[leg].read_text())
        assert RULE.leg_problems(rep, leg, rows, ref_ids, ref_shas, pool=leg == "pool") == []
        assert rep["schema"] == RULE.REPORT_SCHEMA == "h1_opp_t_leg_v1" and rep["row_ids"] == list(RULE.ROWS)
        # Amendment 2: the gate is played on schedule seed 1, both arms; the report names it, and the frozen rule,
        # which reads no seed, takes the report as it is
        assert rep["schedule_seed"] == 1 == SP.registration(H1).schedule_seed
        shas = json.loads((reports[leg].parent / "shas.json").read_text())
        argv = C.play_argv("PY", reports[leg].parent, shas, "cuda", gate_world.tmp)
        assert argv[argv.index("--seed") + 1] == "1"
        rows_on_record = C.request_rows(gate_world.tmp / f"ledger_{H1}_{leg}", shas["family"], shas["request"])
        assert len(rows_on_record) == 42 and {r["seed"]["schedule_seed"] for r in rows_on_record} == {1}
    legs = [str(reports[leg]) for leg in U]
    out = RULE.gate(legs[::-1], str(reports["pool"]))                 # the order the legs are handed in is free
    assert out["inconclusive"] == [] and out["rows"] == list(RULE.ROWS) and out["legs"] == list(U)
    # the statistic on hand-built cells: every control cell 50.0 pp, every fork cell 52.0 pp
    assert out["H_pp"] == pytest.approx({**{r: 50.0 for r in RULE.ROWS[:3]}, **{r: 52.0 for r in RULE.ROWS[3:]}})
    assert out["d_pp"] == pytest.approx({"s7381": 2.0, "s7382": 2.0, "s7383": 2.0}) and out["D_pp"] == pytest.approx(2.0)
    assert out["s2_pp2"] == pytest.approx(0.0, abs=1e-18) and out["labels"] == []
    assert out["v_pp2"] == out["v_floor_pp2"] == pytest.approx(2 * 0.5 ** 2 / 3 + out["v_game_pp2"])
    assert out["lo_pp"] == pytest.approx(2.0 - RULE.Z90 * out["v_floor_pp2"] ** 0.5) and out["lo_pp"] > 1.0
    assert (out["class"], out["next"], out["at_boundary"]) == ("AHEAD", "PLAY-KAKUNA", False)
    assert out["reported"]["per_panel_D_pp"] == pytest.approx({leg: 2.0 for leg in U})
    pool = out["reported"]["pool"]
    assert "not_read" not in pool and pool["D_pp"] == pytest.approx(2.0)
    # the CLI, as §7 runs it: the class and the file
    gate_json = gate_world.tmp / "gate.json"
    assert RULE.main(["gate", "--legs", *legs, "--pool", str(reports["pool"]), "--out", str(gate_json)]) == 0
    said = capsys.readouterr().out
    assert said.startswith("H1 OPP-T gate: AHEAD -> PLAY-KAKUNA; D = +2.00 pp [+1.") and "\n  - " not in said
    assert json.loads(gate_json.read_text())["class"] == "AHEAD"
    assert RULE.main(["verdict", "--gate", str(gate_json), "--out", str(gate_world.tmp / "verdict.json")]) == 0
    assert "AHEAD, KAKUNA NOT YET READ" in capsys.readouterr().out


def test_equal_arms_read_not_separated_and_the_gate_plays_no_kakuna_game(gate_world):
    reports = played_legs(gate_world, H1, EVEN)
    out = RULE.gate([str(reports[leg]) for leg in U])
    assert (out["class"], out["next"], out["D_pp"]) == ("NOT-SEPARATED", "NO-KAKUNA-GAME", pytest.approx(0.0))
    assert RULE.verdict(out)["label"] == "NOT-AHEAD (NOT-SEPARATED)"


def test_the_frozen_gate_takes_nothing_but_the_three_registered_legs(gate_world, tmp_path_factory, monkeypatch):
    reports = played_legs(gate_world, H1, PLUS2, legs=SP.LEGS)
    legs = [str(reports[leg]) for leg in U]

    def inconclusive(paths, why):
        out = RULE.gate(paths)
        assert (out["class"], out["next"]) == ("INCONCLUSIVE", "NO-KAKUNA-GAME") and "D_pp" not in out
        assert any(why in p for p in out["inconclusive"]), out["inconclusive"]

    inconclusive([legs[0], legs[0], legs[2]], "not one each of")
    inconclusive([legs[0], legs[1], str(reports["pool"])], "not one each of")
    # a rehearsal's report never reads
    reh = plan_in(gate_world, "p72", rehearsal_pairs=2, registration=H1)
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
    # the half-dose leg's reports (its own schema and rows) are never the gate's
    half = make_world(tmp_path_factory.mktemp("half"), monkeypatch, registration=H1H, doc=h1_half_doc())
    inconclusive([str(p) for p in played_legs(half, H1H, PLUS1).values()], "schema is 'h1_opp_t_half_leg_v1'")


def test_the_frozen_verdict_reads_the_committed_specs_names_and_sha256(gate_world):
    """`h1_rule.py verdict` on a stand-in record shaped by the COMMITTED spec: its read name, its sha256, its
    contrast and net names, and the manifest's six files. Nothing of a real record is read."""
    spec = json.loads(RULE.SPEC.read_text())
    params = spec["decision"]["params"]
    con = lambda psi, cls: {"psi_pp": psi, "lo_pp": psi - 2, "hi_pp": psi + 2, "class": cls, "at_boundary": False}
    rec = {"rule": spec["decision"]["rule"], "read": spec["read"],
           "spec_sha256": hashlib.sha256(RULE.SPEC.read_bytes()).hexdigest(), "completeness": {"class": "COMPLETE"},
           "models": {e["id"]: {"sha256": e["sha256"]} for e in gate_world.doc["calibrated"]},
           "decision": {"decision": {"class": "CLASSIFIED"},
                        "contrasts": {k: con(2.5 if k == "opt_U" else 0.0, "POSITIVE" if k == "opt_U" else "SPANS-ZERO")
                                      for k in params["contrasts"]},
                        "nets": {k: {"sum_pp": 2.5, "sign": ">= 0", "at_boundary": False,
                                     "reported_interval": {"lo_pp": -0.5, "hi_pp": 5.5}} for k in params["nets"]}}}
    assert list(rec["models"]) == list(spec["models"])
    gate = {"class": "AHEAD", "D_pp": 2.0, "lo_pp": 1.2, "hi_pp": 2.8}
    assert RULE.void_reasons(rec) == []
    out = RULE.verdict(gate, rec)
    assert (out["label"], out["candidate"], out["kakuna"]) == ("CANDIDATE (U POSITIVE)", True, "READ")
    assert set(out["reported"]) == set(params["reported_contrasts"])
    for edit, why in ((lambda r: r.update(read="g3_sixes_kakuna_2026-12-20"), "not h1_opp_t_kakuna_2026-12-21"),
                      (lambda r: r.update(spec_sha256="0" * 64), "not the registered"),
                      (lambda r: r["models"]["opt_s7382"].update(sha256="0" * 64), "are not the registered six")):
        bad = json.loads(json.dumps(rec))
        edit(bad)
        assert RULE.verdict(gate, bad)["label"] == "VOID" and any(why in w for w in RULE.void_reasons(bad))


# ------------------------------------------------------------------------- the REPORTED half-dose figure, D10
@pytest.fixture()
def half_world(tmp_path, monkeypatch):
    w = make_world(tmp_path, monkeypatch, registration=H1H, doc=h1_half_doc())
    (tmp_path / "g1.json").write_text(json.dumps({"references": w.doc["references"]}))
    monkeypatch.setattr(HD, "FILES", w.path)
    monkeypatch.setattr(HD, "G1_FILES", tmp_path / "g1.json")
    return w


def test_d10_is_the_gates_statistic_on_the_half_dose_rows_and_carries_no_class(half_world, capsys):
    reports = played_legs(half_world, H1H, PLUS1)
    legs = [str(reports[leg]) for leg in U]
    # the REPORTED half-dose leg stays on schedule seed 0 (Amendment 2 moves the gate alone): its report names none
    assert SP.registration(H1H).schedule_seed == 0
    assert all("schedule_seed" not in json.loads(reports[leg].read_text()) for leg in U)
    out = HD.report(legs[::-1])
    assert (out["status"], out["decides"], out["not_reported"], out["rows"]) == (
        "REPORTED", "nothing", [], list(H1_HALF_ROWS))
    assert out["H_pp"] == pytest.approx({**{r: 50.0 for r in H1_HALF_ROWS[:3]}, **{r: 51.0 for r in H1_HALF_ROWS[3:]}})
    assert out["D10_pp"] == pytest.approx(1.0) and out["d10_pp"] == pytest.approx({f"s{s}": 1.0 for s in SEEDS})
    assert out["per_panel_D10_pp"] == pytest.approx({leg: 1.0 for leg in U})
    # the frozen rule's own arithmetic on the same cells, under the gate's row names
    h, vg = {}, {}
    for r, cell in zip(RULE.ROWS, [EVEN] * 3 + [PLUS1] * 3):
        h[r], vg[r] = RULE.file_stats([[cell] * 7] * 3)
    st = RULE.gate_stat(h, vg)
    assert (out["D10_pp"], out["lo_pp"], out["hi_pp"], out["v_pp2"], out["v_floor_pp2"], out["s2_pp2"]) == pytest.approx(
        (st["D_pp"], st["lo_pp"], st["hi_pp"], st["v_pp2"], st["v_floor_pp2"], st["s2_pp2"]))
    assert out["variance_that_ran"] == "the floor" and out["student_t_2df"] == st["reported"]["student_t_2df"]
    # REPORTED: none of the gate's class words, in the record or in what is printed (this interval excludes zero)
    assert st["class"] == "AHEAD" and out["lo_pp"] > 0
    text = json.dumps(out)
    assert not {"class", "next", "at_boundary", "labels"} & set(out) and not any(w in text for w in GATE_WORDS)
    path = half_world.tmp / "half_dose.json"
    assert HD.main(["--legs", *legs, "--out", str(path)]) == 0
    said = capsys.readouterr().out
    assert said.startswith("H1 OPP-T half-dose leg, REPORTED (decides nothing; no class): D10 = +1.00 pp [+0.")
    assert not any(w in said for w in GATE_WORDS) and json.loads(path.read_text()) == json.loads(json.dumps(out))


def test_d10_is_not_reported_from_anything_but_the_three_registered_half_dose_legs(half_world, tmp_path_factory,
                                                                                  monkeypatch, capsys):
    reports = played_legs(half_world, H1H, PLUS1)
    legs = [str(reports[leg]) for leg in U]
    out_path = str(half_world.tmp / "out.json")
    assert HD.main(["--legs", legs[0], legs[0], legs[2], "--out", out_path]) == 6
    said = capsys.readouterr().out
    assert "D10 NOT REPORTED" in said and "not one each of" in said and "D10 =" not in said
    assert "D10_pp" not in json.loads(Path(out_path).read_text())
    # the gate's own reports are not the half-dose leg's
    gate = make_world(tmp_path_factory.mktemp("gate"), monkeypatch, registration=H1, doc=h1_doc())
    theirs = [str(p) for p in played_legs(gate, H1, PLUS2).values()]
    out = HD.report(theirs)
    assert any("schema is 'h1_opp_t_leg_v1'" in p for p in out["not_reported"]) and "D10_pp" not in out
    # a manifest that still holds the three control nodes alone
    doc = dict(half_world.doc, calibrated=half_world.doc["calibrated"][:3])
    half_world.path.write_text(json.dumps(doc))
    with pytest.raises(SystemExit, match="are not the registered six"):
        HD.report(legs)
