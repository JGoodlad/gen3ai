"""X73's entropy floor reader (``main.x73.floor``): the marks from the PARENT's step, the frozen rule's floor and
comparison RUN on the reader's numbers, the statistic on real TensorBoard event files, the readiness of each mark,
and the unchanged forks read but never judged. Nothing touches ``models/``."""
from __future__ import annotations

import json
import statistics
import subprocess
import sys

import numpy as np
import pytest

from main.x72 import floor as X72
from main.x73 import floor as FL
from main.x73 import forks as F
from main.x73.forks_test import DIR, ENT_TAG, GAP, STOP, make_fork, parents_of, prereg, world, write_tb  # noqa: F401

OWN = "events.out.tfevents.1800000000.host.1.0"


def f32(x: float) -> float:
    """What a TensorBoard ``simple_value`` holds of ``x``."""
    return float(np.float32(x))


def where(world):  # noqa: F811
    return {"models_dir": world[0], "marker_dir": world[1]}


def rows(par: F.Parent, n: int, ent, *, first: int = 1):
    """``n`` own points GAP apart from the parent's step + ``first`` x GAP, written in step order (a second of
    wall time a GAP)."""
    return [(par.step + (first + i) * GAP, 1.8e9 + first + i, {ENT_TAG: -(ent(i) if callable(ent) else ent)})
            for i in range(n)]


# ---------------------------------------------------------------------------------------- the registered tables
def test_the_marks_the_points_and_the_floor_are_the_registrations(world):  # noqa: F811
    text, rule = prereg(), F.rule()
    assert "**The marks:** parent step + 5M, + 10M, + 15M and the fork's end." in text
    assert ("the mean of a swap fork's last 20 points of −`train/entropy_loss` at or before a mark, the fork's own "
            "points only (cut at its fork step), the later-written of two rows at one step kept; fewer than 20 "
            "points is NOT-READY, a HOLD at that mark") in text
    assert FL.MARKS == ("5M", "10M", "15M", "end") and FL.POINTS == 20 and X72.TAG == ENT_TAG
    par = parents_of(world)[0]
    assert par.step == STOP + 29_001                     # the final's own step, not the leg level
    assert [FL.mark_step(par, m) for m in FL.MARKS] == [par.step + 5_000_000, par.step + 10_000_000,
                                                        par.step + 15_000_000, None]
    with pytest.raises(FL.FloorError):
        FL.mark_step(par, "20M")
    assert "**X72's floor, unchanged: 0.24188438802957535 nats**" in text
    assert rule["FLOOR_NATS"] == 0.24188438802957535 == X72.floor_nats() and rule["FLOOR_EPS"] == 1e-9
    assert "Unchanged forks are read and reported, never judged." in text


# ------------------------------------------------------------------------------------------------- the statistic
def test_the_statistic_is_the_last_20_own_points_at_or_before_the_parent_steps_mark(world):  # noqa: F811
    models, _markers = world
    par = parents_of(world)[0]
    # point i sits at the parent's step + (i + 1) x GAP: +5M holds points 0..49, its last twenty are 30..49
    make_fork(models, 7351, par, ent=lambda i: 0.60 - 0.002 * i)
    rec = FL.read("5M", [7351], **where(world))
    got = rec["forks"][0]
    want = statistics.mean(f32(0.60 - 0.002 * i) for i in range(30, 50))
    assert (rec["outcome"], got["status"], got["mark_step"]) == ("NOT-FIRED", "READ", par.step + 5_000_000)
    assert got["stat_nats"] == pytest.approx(want, abs=1e-12) and got["points"] == 20
    assert (got["first_step"], got["last_step"]) == (par.step + 31 * GAP, par.step + 50 * GAP)
    assert got["parent_step"] == par.step and rec["judged"] == [7351] and FL.exit_code(rec) == 0
    # the parent's inherited curve (0.01 nats, far under the floor) never enters: the cut is the fork step
    assert got["min_nats"] > 0.5
    # the leg level + 5M is NOT the mark: the point at the parent's step + 50 x GAP lies past it and is counted
    assert par.step + 50 * GAP > STOP + 5_000_000
    assert FL.read("15M", [7351], **where(world))["forks"][0]["mark_step"] == par.step + 15_000_000


def test_a_swap_fork_under_the_floor_fires_and_the_frozen_cli_agrees(world):  # noqa: F811
    models, _markers = world
    pars = parents_of(world)
    make_fork(models, 7351, pars[0], ent=lambda i: 0.60 if i < 60 else 0.20)     # collapses after +6M
    make_fork(models, 7352, pars[1], ent=0.45)
    assert FL.exit_code(FL.read("5M", [7351, 7352], **where(world))) == 0
    rec = FL.read("10M", [7352, 7351], **where(world))
    assert (rec["outcome"], rec["fired"], rec["below_floor"], rec["judged"]) == ("FIRED", True, [7351], [7351, 7352])
    assert FL.exit_code(rec) == FL.EXIT_FIRED == 10
    assert rec["floor_nats"] == F.rule()["FLOOR_NATS"]
    # the registered CLI on the same numbers: the same answer and the same exit code
    cmd = rec["rule_command"].split()
    assert cmd[:3] == ["python", F.RULE_FILE, "floor"] and len(cmd) == 5
    out = subprocess.run([sys.executable, str(DIR / "x73_rule.py"), "floor", *cmd[3:]], capture_output=True, text=True)
    assert out.returncode == 10 and json.loads(out.stdout)["fired_index"] == [0]


def test_a_statistic_within_1e_9_of_the_floor_fires_nothing_and_is_recorded(world, monkeypatch):  # noqa: F811
    models, _markers = world
    par = parents_of(world)[0]
    make_fork(models, 7351, par, ent=0.30)
    bar = F.rule()["FLOOR_NATS"]
    for delta, fired, near in ((0.0, False, [7351]), (-5e-10, False, [7351]), (-2e-9, True, [])):
        monkeypatch.setattr(X72, "statistic", lambda pts, step, d=delta: {"stat_nats": bar + d, "points": 20})
        rec = FL.read("5M", [7351], **where(world))
        assert (rec["fired"], rec["within_1e-9_of_the_floor"]) == (fired, near), delta


def test_an_unchanged_fork_is_read_and_reported_never_judged(world):  # noqa: F811
    models, _markers = world
    par = parents_of(world)[0]
    make_fork(models, 7361, par, ent=0.05)                # far under the floor
    make_fork(models, 7351, par, ent=0.45)
    rec = FL.read("10M", [7361, 7351], **where(world))
    ctl = next(x for x in rec["forks"] if x["seed"] == 7361)
    assert ctl["status"] == "READ" and ctl["judged"] is False and ctl["stat_nats"] == pytest.approx(f32(0.05))
    assert (rec["outcome"], rec["fired"], rec["judged"], rec["reported_only"]) == ("NOT-FIRED", False, [7351], [7361])
    assert rec["rule_command"].split()[3:] == [repr(next(x for x in rec["forks"] if x["seed"] == 7351)["stat_nats"])]
    alone = FL.read("10M", [7361], **where(world))
    assert (alone["outcome"], alone["rule_command"], FL.exit_code(alone)) == ("NOT-FIRED", None, 0)


# ------------------------------------------------------------------------------------------------- the readiness
def test_a_mark_is_not_ready_until_a_point_past_it_exists_and_twenty_lie_before_it(world):  # noqa: F811
    models, _markers = world
    par = parents_of(world)[0]
    d = make_fork(models, 7351, par)
    write_tb(d, OWN, rows(par, 50, 0.10))                 # the last point sits exactly AT the +5M mark
    rec = FL.read("5M", [7351], **where(world))
    assert (rec["outcome"], rec["not_ready"], FL.exit_code(rec)) == ("NOT-READY", [7351], FL.EXIT_NOT_READY)
    assert "has not passed the mark" in rec["forks"][0]["reason"] and rec["fired"] is False
    write_tb(d, OWN, rows(par, 51, 0.10))                 # one point past it: READY, and under the floor
    assert FL.exit_code(FL.read("5M", [7351], **where(world))) == FL.EXIT_FIRED
    # fewer than 20 own points at or before the mark: NOT-READY (a HOLD at that mark), never a statistic
    write_tb(d, OWN, rows(par, 19, 0.10, first=32) + rows(par, 1, 0.10, first=51))
    rec = FL.read("5M", [7351], **where(world))
    assert rec["outcome"] == "NOT-READY" and "19 own point(s)" in rec["forks"][0]["reason"]
    assert "stat_nats" not in rec["forks"][0]
    # no run dir yet: NOT-READY
    assert FL.read("5M", [7352], **where(world))["forks"][0]["reason"].startswith("no run dir")


def _launching(models, seed):
    """A fork's run dir as the launcher leaves it BEFORE the trainer's first save: logs, the compile cache and
    the pool's snapshots dir, and no lineage record (the 2026-12-03 X73W HOLD at fork 7351's first floor poll)."""
    d = models / F.run_name(seed)
    for sub in ("compile_cache", "snapshots"):
        (d / sub).mkdir(parents=True, exist_ok=True)
    (d / "launcher_child.full.log").write_text("starting ...\n")
    return d


def test_a_run_dir_before_its_lineage_record_is_not_ready_at_every_mark(world):  # noqa: F811
    models, _markers = world
    _launching(models, 7351)
    for mark in FL.MARKS:
        rec = FL.read(mark, [7351], **where(world))
        assert (rec["outcome"], rec["not_ready"], FL.exit_code(rec)) == ("NOT-READY", [7351], FL.EXIT_NOT_READY)
        assert rec["forks"][0]["reason"] == "no lineage record yet (metadata.json not written)"


def test_a_run_dir_with_points_past_the_mark_and_no_lineage_record_is_refused(world, capsys):  # noqa: F811
    models, markers = world
    par = parents_of(world)[0]
    d = _launching(models, 7351)
    write_tb(d, OWN, rows(par, 50, 0.45))                 # the last point sits AT +5M: nothing past it yet
    assert FL.exit_code(FL.read("5M", [7351], **where(world))) == FL.EXIT_NOT_READY
    write_tb(d, OWN, rows(par, 51, 0.45))                 # one point past +5M and still no record: refused
    with pytest.raises(FL.FloorError, match="no lineage record .* already pass the 5M mark"):
        FL.read("5M", [7351], **where(world))
    assert FL.exit_code(FL.read("10M", [7351], **where(world))) == FL.EXIT_NOT_READY   # +10M not passed yet
    end = [(par.target + 24_000, 1.9e9, {ENT_TAG: -0.45})]
    write_tb(d, OWN, rows(par, 51, 0.45) + end)           # a point at the target: the END is passed too
    with pytest.raises(FL.FloorError, match="already pass the end mark"):
        FL.read("end", [7351], **where(world))
    args = ["read", "--mark", "5M", "--models-dir", str(models), "--marker-dir", str(markers), "--seed", "7351"]
    assert FL.main(args) == FL.EXIT_REFUSED and "REFUSED" in capsys.readouterr().err


def test_a_corrupt_lineage_record_is_refused_not_waited_on(world, capsys):  # noqa: F811
    models, markers = world
    d = _launching(models, 7351)
    (d / "metadata.json").write_text('{"lineage": {"fork_st')        # a torn write
    with pytest.raises(FL.FloorError):
        FL.read("5M", [7351], **where(world))
    args = ["read", "--mark", "5M", "--models-dir", str(models), "--marker-dir", str(markers), "--seed", "7351"]
    assert FL.main(args) == FL.EXIT_REFUSED and "REFUSED" in capsys.readouterr().err


def test_the_end_is_the_first_point_at_or_past_the_target_with_its_two_rows(world):  # noqa: F811
    models, _markers = world
    par = parents_of(world)[0]
    d = make_fork(models, 7351, par, ent=0.45)
    rec = FL.read("end", [7351], **where(world))
    got = rec["forks"][0]
    assert (got["status"], got["mark_step"], got["rows_at_mark_step"]) == ("READ", par.target + 24_000, 2)
    assert got["superseded"] == 1 and rec["outcome"] == "NOT-FIRED"       # the earlier of the two rows is dropped
    n = (par.target - par.step) // GAP
    write_tb(d, OWN, rows(par, n, 0.45))                  # still training: no point at or past the target
    rec = FL.read("end", [7351], **where(world))
    assert rec["outcome"] == "NOT-READY" and "has not ended" in rec["forks"][0]["reason"]
    end = [(par.target + 24_000, 1.9e9, {ENT_TAG: -0.45})]
    write_tb(d, OWN, rows(par, n, 0.45) + end)            # the last step holds ONE row: the final update's is missing
    rec = FL.read("end", [7351], **where(world))
    assert rec["outcome"] == "NOT-READY" and "holds 1 row(s)" in rec["forks"][0]["reason"]
    # the later-written of the two rows is the one kept: the end statistic holds it
    write_tb(d, OWN, rows(par, n, 0.45) + end + [(par.target + 24_000, 1.9e9 + 60, {ENT_TAG: -0.05})])
    got = FL.read("end", [7351], **where(world))["forks"][0]
    assert got["stat_nats"] == pytest.approx((19 * f32(0.45) + f32(0.05)) / 20, abs=1e-12)


# -------------------------------------------------------------------------------------------------- the refusals
def test_a_fork_step_that_is_not_the_parents_and_a_moved_parent_are_refused(world, capsys):  # noqa: F811
    models, markers = world
    par = parents_of(world)[0]
    make_fork(models, 7351, par, fork_step=STOP)          # the leg level, not the final's own step
    with pytest.raises(FL.FloorError, match="not the parent final's step"):
        FL.read("5M", [7351], **where(world))
    args = ["read", "--mark", "5M", "--models-dir", str(models), "--marker-dir", str(markers)]
    assert FL.main([*args, "--seed", "7351"]) == FL.EXIT_REFUSED
    with pytest.raises(F.ForksError):
        FL.read("5M", [7341], **where(world))
    (models / par.run / "final_model.zip").write_bytes(b"moved")
    assert FL.main([*args, "--seed", "7361"]) == FL.EXIT_REFUSED
    assert "REFUSED" in capsys.readouterr().err


def test_the_cli_writes_the_record_and_exits_by_the_outcome(world, tmp_path, capsys):  # noqa: F811
    models, markers = world
    pars = parents_of(world)
    make_fork(models, 7353, pars[2], ent=0.10)
    out = tmp_path / "job" / "floor_10M.json"
    args = ["read", "--models-dir", str(models), "--marker-dir", str(markers), "--seed", "7353"]
    assert FL.main([*args, "--mark", "10M", "--out", str(out)]) == FL.EXIT_FIRED
    rec = json.loads(out.read_text())
    assert rec == json.loads(capsys.readouterr().out) and rec["below_floor"] == [7353]
    assert rec["forks"][0]["parent"] == "rb_b1c_s5110" and rec["registration"] == F.PREREG
    assert FL.main([*args, "--seed", "7363", "--mark", "5M"]) == FL.EXIT_FIRED     # 7363 has no run: still FIRED
    assert FL.main(["read", "--models-dir", str(models), "--marker-dir", str(markers), "--seed", "7363", "--mark",
                    "5M"]) == FL.EXIT_NOT_READY
