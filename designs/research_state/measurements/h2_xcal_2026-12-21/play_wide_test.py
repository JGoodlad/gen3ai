"""Pins H2's pass-1 player (Amendment 2): which cells it names on the COMMITTED manifest, and what it refuses.
No registered file is opened or hashed, no ledger is written and nothing is played."""
import importlib.util
import json
import types
from pathlib import Path

import pytest

from main.refcal import cross as C
from main.refcal import spec as SP

HERE = Path(__file__).resolve().parent
_spec = importlib.util.spec_from_file_location("h2_play_wide_under_test", HERE / "play_wide.py")
M = importlib.util.module_from_spec(_spec)
_spec.loader.exec_module(M)
PIN = "15136b61634b667bb9da5ccc6647ff9265238829"


def plan(leg, rehearsal_pairs=None, registration="h2_xcal"):
    """main.refcal.cross.plan's (cells, shas) from the committed manifest, without hashing a file."""
    assert registration == "h2_xcal"
    reh = rehearsal_pairs is not None
    doc = SP.manifest("h2_xcal")
    ents = SP.rehearsal_entries(doc, "h2_xcal") if reh else SP.leg_entries(doc, leg, "h2_xcal")
    rows = SP.load(ents, verify=False, registration_name="h2_xcal")
    cols = SP.load(doc["references"], verify=False, registration_name="h2_xcal")
    pairs = 500 if not reh else rehearsal_pairs
    shas = {**C._names(leg, reh, "h2_xcal"), "pairs": pairs, "batch_pairs": min(500, pairs),
            "rows": [f.sha256 for f in rows], "cols": [f.sha256 for f in cols], "row_ids": [f.id for f in rows],
            "col_ids": [f.id for f in cols], "row_files": [f.path for f in rows], "col_files": [f.path for f in cols]}
    return [[r.path, c.path] for r in rows for c in cols], shas


def width(path):
    """BOUNDARY-1's wide runs are rb_b1w_* and rb_b1wb_*; its narrow ones record 128; a P* fork records none."""
    return 256 if "/rb_b1w" in path else (128 if "/rb_b1" in path else None)


DOC = SP.manifest("h2_xcal")
FAMILY = {e["path"]: e["family"] for e in DOC["calibrated"]}


@pytest.mark.parametrize("leg,rows,cells", [("forum72", 9, 343), ("heldout72_hpfix", 3, 168), ("p72", 3, 168)])
def test_pass_1_is_the_legs_wide_rows_against_the_seven_references(leg, rows, cells):
    plan_cells, shas = plan(leg)
    sub, ids = M.wide_cells(plan_cells, shas, DOC, leg, width)
    assert len(plan_cells) == cells and len(ids) == rows and len(sub) == rows * 7
    assert all(FAMILY[c[0]] in M.WIDE_FAMILIES and c in plan_cells and c[1] in shas["col_files"] for c in sub)
    assert sub == [c for c in plan_cells if c in sub], "pass 1 keeps the plan's order"
    rest = [c for c in plan_cells if c not in sub]
    assert len(rest) == cells - rows * 7 and not any(FAMILY[c[0]] in M.WIDE_FAMILIES for c in rest)
    assert {width(c[0]) for c in sub} == {256} and 256 not in {width(c[0]) for c in rest}


def test_a_rehearsals_pass_1_is_its_one_wide_row():
    plan_cells, shas = plan("p72", rehearsal_pairs=2)
    sub, ids = M.wide_cells(plan_cells, shas, DOC, "p72", width)
    assert ids == ["b100w_s5103"] and len(sub) == 7 and len(plan_cells) == 21


def test_refuses_a_wide_row_count_that_is_not_the_registered_one():
    plan_cells, shas = plan("p72")
    i = shas["row_ids"].index("b100w_s5103")
    for k in ("rows", "row_ids", "row_files"):
        shas[k] = shas[k][:i] + shas[k][i + 1:]
    with pytest.raises(M.PassRefused, match="2 wide rows, not the registered 3"):
        M.wide_cells([c for c in plan_cells if "rb_b1w_s5103" not in c[0]], shas, DOC, "p72", width)


@pytest.mark.parametrize("lie", [lambda p: 128 if "rb_b1w_s5103" in p else width(p),      # a wide family, narrow file
                                 lambda p: 256 if "rb_x35_c0_s3501" in p else width(p)])  # a wide file, another family
def test_refuses_when_the_family_and_the_recorded_architecture_disagree(lie):
    plan_cells, shas = plan("heldout72_hpfix")
    with pytest.raises(M.PassRefused, match="disagree"):
        M.wide_cells(plan_cells, shas, DOC, "heldout72_hpfix", lie)


def test_refuses_a_cell_outside_the_legs_plan_and_a_cell_named_twice():
    plan_cells, shas = plan("p72")
    wide_file = next(c[0] for c in plan_cells if FAMILY[c[0]] in M.WIDE_FAMILIES)
    with pytest.raises(M.PassRefused, match="1 outside the leg's plan"):
        M.wide_cells(plan_cells + [[wide_file, "/not/a/reference.zip"]], shas, DOC, "p72", width)
    with pytest.raises(M.PassRefused, match="each once"):
        M.wide_cells(plan_cells + [[wide_file, shas["col_files"][0]]], shas, DOC, "p72", width)


def test_refuses_a_plan_row_that_is_not_the_manifests_file_or_leg():
    plan_cells, shas = plan("p72")
    moved = dict(shas, row_files=["/elsewhere.zip"] + shas["row_files"][1:])
    with pytest.raises(M.PassRefused, match="not the manifest's"):
        M.wide_cells(plan_cells, moved, DOC, "p72", width)
    f_cells, f_shas = plan("forum72")                       # forum72's plan holds 50M wide rows that p72 does not play
    with pytest.raises(M.PassRefused, match="not rows of the leg p72"):
        M.wide_cells(f_cells, f_shas, DOC, "p72", width)


def test_recorded_width_reads_the_runs_own_config(tmp_path):
    for run, cfg in (("wide", {"arch": {"d_model": 256}}), ("old", {"lr": 1})):
        d = tmp_path / "models" / run / "checkpoints"
        d.mkdir(parents=True)
        (d.parent / "model_config.json").write_text(json.dumps(cfg))
    assert M.recorded_width(str(tmp_path / "models" / "wide" / "checkpoints" / "a.zip")) == 256
    assert M.recorded_width(str(tmp_path / "models" / "old" / "final_model.zip")) is None
    with pytest.raises(M.PassRefused):
        M.recorded_width(str(tmp_path / "nowhere" / "a.zip"))


class Runner:
    def __init__(self, head=PIN, register=0, play=0):
        self.calls, self.head, self.register, self.play = [], head, register, play

    def __call__(self, argv, **kw):
        self.calls.append(list(argv))
        if argv[0] == "git":
            return types.SimpleNamespace(returncode=0, stdout=self.head + "\n" if "rev-parse" in argv else "", stderr="")
        return types.SimpleNamespace(returncode=self.register if "family-register" in argv else self.play)


@pytest.fixture
def stubbed(monkeypatch):
    monkeypatch.setattr(M.C, "plan", lambda leg, rehearsal_pairs=None, registration="h2_xcal": plan(leg, rehearsal_pairs))
    monkeypatch.setattr(M.C, "venue_check", lambda shas, device, root: None)
    monkeypatch.setattr(M.C, "request_rows", lambda root, family, request: [])
    short = {"cells": []}
    monkeypatch.setattr(M, "short_cells", lambda shas, wide, rows: short["cells"])
    return short


def test_play_registers_the_legs_family_then_plays_only_the_subset_into_the_legs_request(tmp_path, stubbed):
    run = Runner()
    work = tmp_path / "pass1"
    assert M.play("p72", tmp_path, work, tmp_path / "root", cpus="1-2", run=run, py="PY", width_of=width) == 0
    reg, played = [c for c in run.calls if c[0] != "git"]
    assert "family-register" in reg and reg[reg.index("--id") + 1] == "h2xcal_p72_h2h"
    assert reg[reg.index("--rule") + 1] == SP.family_rule("p72", "h2_xcal")
    assert played[:5] == ["nice", "-n", "19", "taskset", "-c"] and played[5] == "1-2"

    def arg(k):
        return played[played.index(k) + 1]

    assert (arg("--request"), arg("--family"), arg("--seed"), arg("--pairs"), arg("--panel"), arg("--device")) == \
        ("h2xcal_p72", "h2xcal_p72_h2h", "0", "500", "p72", "cpu")
    assert arg("--cells") == str(work / "cells_plan.json")
    sub = json.loads((work / "cells_plan.json").read_text())
    assert len(sub) == 21 and all(FAMILY[c[0]] in M.WIDE_FAMILIES for c in sub)
    assert json.loads((work / "pass1.json").read_text())["cells_of_the_leg"] == 168


def test_play_exits_4_on_a_failed_or_short_play_3_on_a_refusal_and_5_off_the_pin(tmp_path, stubbed):
    assert M.play("p72", tmp_path, tmp_path / "a", tmp_path / "r", cpus="1", run=Runner(play=1), py="PY",
                  width_of=width) == 4
    stubbed["cells"] = ["b100w_s5103 vs x67_s6701"]
    assert M.play("p72", tmp_path, tmp_path / "b", tmp_path / "r", cpus="1", run=Runner(), py="PY", width_of=width) == 4
    stubbed["cells"] = []
    refused = Runner(register=1)
    assert M.play("p72", tmp_path, tmp_path / "c", tmp_path / "r", cpus="1", run=refused, py="PY", width_of=width) == 3
    assert not any("play-many" in c for c in refused.calls), "nothing is played after a refused family"
    off = Runner(head="0" * 40)
    assert M.play("p72", tmp_path, tmp_path / "d", tmp_path / "r", cpus="1", run=off, py="PY", width_of=width) == 5
    assert all(c[0] == "git" for c in off.calls)
    drive_dir = tmp_path / "e"
    drive_dir.mkdir()
    (drive_dir / "shas.json").write_text("{}")
    assert M.play("p72", tmp_path, drive_dir, tmp_path / "r", cpus="1", run=Runner(), py="PY", width_of=width) == 3
