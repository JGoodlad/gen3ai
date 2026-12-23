"""Pins H2's second-engine tail player (Amendment 3): which cells it names on the COMMITTED manifest, and what it
refuses. No registered file is opened or hashed, no ledger is written and nothing is played."""
import importlib.util
import json
from pathlib import Path

import pytest

HERE = Path(__file__).resolve().parent


def _load(name, file):
    spec = importlib.util.spec_from_file_location(name, HERE / file)
    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)
    return mod


T = _load("h2_play_tail_under_test", "play_tail.py")
W = _load("h2_play_wide_test_helpers", "play_wide_test.py")
plan, width, DOC, FAMILY, PIN = W.plan, W.width, W.DOC, W.FAMILY, W.PIN
WIDE = T.PW.WIDE_FAMILIES


@pytest.mark.parametrize("part,n,size", [("pass1", 25, 63), ("pass2", 130, 280)])
def test_the_tail_is_the_far_end_of_its_pass_last_cell_first(part, n, size):
    cells, shas = plan("forum72")
    sub, _ = T.tail_cells(cells, shas, DOC, "forum72", part, n, width)
    pool = [c for c in cells if (FAMILY[c[0]] in WIDE) == (part == "pass1")]
    assert len(pool) == size and sub == pool[::-1][:n]
    assert all((FAMILY[c[0]] in WIDE) == (part == "pass1") and c in cells for c in sub)
    front = pool[:size - n]
    assert not any(c in sub for c in front), "the first engine's cells from the front are not the tail's"


def test_refuses_a_count_that_leaves_the_first_engine_nothing_and_an_unknown_part():
    cells, shas = plan("forum72")
    for n in (0, -1, 63, 64, True):
        with pytest.raises(T.PW.PassRefused, match="--cells"):
            T.tail_cells(cells, shas, DOC, "forum72", "pass1", n, width)
    with pytest.raises(T.PW.PassRefused, match="--cells"):
        T.tail_cells(cells, shas, DOC, "forum72", "pass2", 280, width)
    with pytest.raises(T.PW.PassRefused, match="part"):
        T.tail_cells(cells, shas, DOC, "forum72", "pool", 3, width)
    with pytest.raises(T.PW.PassRefused, match="disagree"):               # play_wide's own refusals hold here too
        T.tail_cells(cells, shas, DOC, "forum72", "pass2", 3, lambda p: None)


class Runner(W.Runner):
    pass


@pytest.fixture
def stubbed(monkeypatch):
    monkeypatch.setattr(T.C, "plan", lambda leg, rehearsal_pairs=None, registration="h2_xcal": plan(leg, rehearsal_pairs))
    monkeypatch.setattr(T.C, "venue_check", lambda shas, device, root: None)
    monkeypatch.setattr(T.C, "request_rows", lambda root, family, request: [])
    state = {"pass1_short": [], "tail_short": 0}
    monkeypatch.setattr(T.PW, "short_cells", lambda shas, wide, rows: state["pass1_short"])
    monkeypatch.setattr(T, "short_of", lambda shas, cells, rows: state["tail_short"])
    return state


def test_play_names_only_the_tail_in_the_legs_request_on_the_given_cores(tmp_path, stubbed):
    run = Runner()
    work = tmp_path / "tail"
    assert T.play("forum72", "pass2", 5, tmp_path, work, tmp_path / "root", cpus="0-4", run=run, py="PY",
                  width_of=width) == 0
    reg, played = [c for c in run.calls if c[0] != "git"]
    assert reg[reg.index("--id") + 1] == "h2xcal_forum72_h2h"
    assert played[5] == "0-4" and played[played.index("--request") + 1] == "h2xcal_forum72"
    assert played[played.index("--seed") + 1] == "0" and played[played.index("--device") + 1] == "cpu"
    sub = json.loads((work / "cells_plan.json").read_text())
    assert len(sub) == 5 and not any(FAMILY[c[0]] in WIDE for c in sub)
    assert json.loads((work / "tail.json").read_text())["part"] == "pass2"


def test_play_refuses_pass_2_before_pass_1_is_whole_and_reports_a_short_tail(tmp_path, stubbed):
    stubbed["pass1_short"] = ["b100w_s5103 vs x67_s6701"]
    early = Runner()
    assert T.play("forum72", "pass2", 5, tmp_path, tmp_path / "a", tmp_path / "r", cpus="1", run=early, py="PY",
                  width_of=width) == 3
    assert not any("play-many" in c for c in early.calls)
    assert T.play("forum72", "pass1", 5, tmp_path, tmp_path / "b", tmp_path / "r", cpus="1", run=Runner(), py="PY",
                  width_of=width) == 0, "the tail of pass 1 does not wait for pass 1"
    stubbed["pass1_short"], stubbed["tail_short"] = [], 2
    assert T.play("forum72", "pass2", 5, tmp_path, tmp_path / "c", tmp_path / "r", cpus="1", run=Runner(), py="PY",
                  width_of=width) == 4
    stubbed["tail_short"] = 0
    assert T.play("forum72", "pass2", 5, tmp_path, tmp_path / "d", tmp_path / "r", cpus="1", run=Runner(play=1),
                  py="PY", width_of=width) == 4
    assert T.play("forum72", "pass2", 5, tmp_path, tmp_path / "e", tmp_path / "r", cpus="1",
                  run=Runner(head="0" * 40), py="PY", width_of=width) == 5
    used = tmp_path / "f"
    used.mkdir()
    (used / "pass1.json").write_text("{}")
    assert T.play("forum72", "pass1", 5, tmp_path, used, tmp_path / "r", cpus="1", run=Runner(), py="PY",
                  width_of=width) == 3


def test_short_of_counts_cells_below_their_planned_pairs():
    cells, shas = plan("p72")
    a, b = cells[0], cells[1]
    sha = {**dict(zip(shas["row_files"], shas["rows"])), **dict(zip(shas["col_files"], shas["cols"]))}
    rows = [{"player": {"sha256": sha[a[0]]}, "opponent": {"sha256": sha[a[1]]}, "pairs": {"n_pairs": 500}},
            {"player": {"sha256": sha[b[0]]}, "opponent": {"sha256": sha[b[1]]}, "pairs": {"n_pairs": 499}}]
    assert T.short_of(shas, [a, b, cells[2]], rows) == 2
