"""X73's entropy floor, read from a fork's TensorBoard at one MARK (PREREG §7). Read-only: safe on a live run.

    python -m main.x73.floor read --seed 7351 --mark {5M,10M,15M,end} [--models-dir D] [--marker-dir J] [--out F]

**The statistic** [§7, X72's unchanged]: the mean of a fork's last 20 points of -``train/entropy_loss`` at or
before the mark, the fork's OWN points only (cut at its fork step), the later-written of two rows at one step kept.
The points, ``clean`` and the mean are :mod:`main.x72.floor`'s own functions (``raw_points``, ``clean``,
``statistic``), imported and not restated.

**The marks** [§7]: the PARENT's step + 5M, + 10M, + 15M, and the fork's END. The parent's step is its final's own
(:func:`main.x73.forks.load_parent`; 300,029,717 for ``rb_b1c_s5101``), NOT the leg level: ``main.x72.floor`` fixes
X72's marks at the previous round's target, which no X73 fork has. The fork's lineage record must name that same
step as its fork step, or the read is refused. The END's step is the run's own: the first point at or past the
pair's target (the marker's ``stop_step`` + 20,000,000), where the launch stops.

**The floor and the comparison are the frozen rule file's**, RUN and never restated: ``x73_rule.py``'s ``floor``
(0.24188438802957535 nats; it FIRES iff a statistic is below it by more than 1e-9 nats, and records a value within
1e-9). The output carries the exact ``x73_rule.py floor <e>`` command for the same number.

**Only a SWAP fork is judged.** An unchanged fork (seeds 7361..7363) is read and reported with ``judged: false``
and never fires [§7: "Unchanged forks are read and reported, never judged"].

**When a mark is READY** (a statistic is a function of the mark, never of when it is read):

* a +5M / +10M / +15M mark: once a point STRICTLY past the mark exists (rows are written in step order);
* the END: once the fork's last step holds its two rows (``gen3_final_update_dump_v1``). Read it after the launch
  has exited.

Before that, and with fewer than 20 own points at or before the mark [§7], the fork is NOT-READY: nothing is
compared, and at that mark it is a HOLD for the chain. So is a fork whose run dir exists before its lineage record
(``metadata.json``, written at the trainer's first save) does, while no entropy row has passed the mark; a run that
HAS trained past the mark with no record is refused (it can never become readable by waiting). The same holds
while an events file is still being written (a ``*.tmp`` in ``tb/``: the inherited prefix, written just AFTER the
record and renamed; ``main.ops.run_ref.scalar_events`` skips it): NOT-READY while no row has passed the mark,
refused once one has (a ``.tmp`` that outlives training is a torn write, not a wait).

Exit codes: 0 every requested fork read, none below the floor · 10 FIRED · 5 NOT-READY (and none fired) ·
3 refused (the parent does not verify, an unreadable run, a fork step that is not the parent's) · 2 usage.
"""
from __future__ import annotations

import argparse
import datetime as _dt
import json
import os
import sys
from pathlib import Path
from typing import Any, Dict, List, Optional, Sequence

from main.x72 import floor as X72
from main.x73 import forks as F

#: mark -> steps past the PARENT's step; the END has no offset (its step is the run's own) [§7]
OFFSETS = {"5M": 5_000_000, "10M": 10_000_000, "15M": 15_000_000}
END = "end"
MARKS = (*OFFSETS, END)
POINTS = X72.POINTS
READ, NOT_READY = "READ", "NOT-READY"
FIRED, CLEAR = "FIRED", "NOT-FIRED"
EXIT_OK, EXIT_USAGE, EXIT_REFUSED, EXIT_NOT_READY, EXIT_FIRED = 0, 2, 3, 5, 10
FloorError = X72.FloorError


def mark_step(parent: F.Parent, mark: str) -> Optional[int]:
    """The step of a +5M / +10M / +15M mark of a fork of ``parent``; None for the END (read from the run)."""
    if mark not in MARKS:
        raise FloorError(f"mark {mark!r} is not one of {list(MARKS)}")
    return None if mark == END else parent.step + OFFSETS[mark]


def _fork_step(run_dir: Path) -> Any:
    try:
        return F._dict(F._json(Path(run_dir) / "metadata.json").get("lineage")).get("fork_step")
    except F.ForksError as exc:
        raise FloorError(str(exc)) from exc


def _points_past(run_dir: Path, step: int, *, at_or_past: bool = False) -> int:
    """How many entropy rows the run's ``tb/`` holds past ``step`` (at or past it with ``at_or_past``), read with
    no fork boundary: used only before the lineage record exists, where an inherited row (at or before the fork
    step, so before every mark) cannot pass a mark anyway."""
    from main.ops.run_ref import scalar_events

    rows = scalar_events(Path(run_dir), [X72.TAG], include_inherited=True, supersede=False).get(X72.TAG, [])
    return sum(1 for e in rows if (e.step >= step if at_or_past else e.step > step))


def _writing(run_dir: Path) -> List[str]:
    """The events files the run's ``tb/`` holds mid-write (``*tfevents*.tmp``), by name."""
    tb = Path(run_dir) / "tb"
    return sorted(p.name for p in tb.rglob("*tfevents*.tmp")) if tb.is_dir() else []


def read_run(run_dir: Path, parent: F.Parent, mark: str) -> Dict[str, Any]:
    """One fork at one mark: ``{"status": READ, "stat_nats", ...}`` or ``{"status": NOT-READY, "reason"}``."""
    want = mark_step(parent, mark)
    if not Path(run_dir).is_dir():
        return {"status": NOT_READY, "reason": f"no run dir {run_dir}"}
    if not (Path(run_dir) / "metadata.json").exists():
        # The launcher creates the dir (logs, compile cache) before the trainer's first save writes the record.
        # That gap is NOT-READY, but only while no point has passed the mark: a run that trained past it with no
        # lineage record is refused, never NOT-READY forever.
        past = _points_past(run_dir, parent.target if want is None else want, at_or_past=want is None)
        if past:
            raise FloorError(f"{run_dir}: no lineage record (metadata.json) although {past} point(s) already pass "
                             f"the {mark} mark: the run cannot be placed")
        return {"status": NOT_READY, "reason": "no lineage record yet (metadata.json not written)"}
    writing = _writing(run_dir)
    if writing:
        # The record is written BEFORE the inherited prefix (model_build: save_model_snapshot, then inherit_tb's
        # <name>.tmp + rename): the reader can land between them (2026-12-03 X73W HOLD at fork 7352's +5M poll).
        past = _points_past(run_dir, parent.target if want is None else want, at_or_past=want is None)
        if past:
            raise FloorError(f"{run_dir}: events file(s) {writing} still being written although {past} point(s) "
                             f"already pass the {mark} mark: a torn write, not a wait")
        return {"status": NOT_READY, "reason": f"events file(s) being written ({', '.join(writing)})"}
    fork = _fork_step(run_dir)
    if fork != parent.step:
        raise FloorError(f"{run_dir}: the lineage record's fork step is {fork!r}, not the parent final's step "
                         f"{parent.step:,}: the marks cannot be placed")
    raw = X72.raw_points(Path(run_dir))
    pts, dropped = X72.clean(raw)
    base: Dict[str, Any] = {"own_points": len(pts), "superseded": dropped,
                            "last_own_step": pts[-1].step if pts else None}
    if want is None:
        ends = [p.step for p in pts if p.step >= parent.target]
        if not ends:
            return {"status": NOT_READY, **base,
                    "reason": f"no point at or past the target {parent.target:,}: the fork has not ended"}
        step = ends[0]
        rows = sum(1 for p in raw if p.step == step)
        if rows < X72.END_ROWS:
            return {"status": NOT_READY, **base, "mark_step": step,
                    "reason": f"step {step:,} holds {rows} row(s); a launch's last step holds {X72.END_ROWS} "
                              f"(the final update's row is not on disk, or the launch did not end here)"}
        base["rows_at_mark_step"] = rows
    else:
        step = want
        if not pts or pts[-1].step <= step:
            return {"status": NOT_READY, **base, "mark_step": step,
                    "reason": f"no point past step {step:,} yet: the fork has not passed the mark"}
    at = sum(1 for p in pts if p.step <= step)
    if at < POINTS:
        return {"status": NOT_READY, **base, "mark_step": step,
                "reason": f"{at} own point(s) at or before step {step:,}: the statistic is the mean of the last "
                          f"{POINTS} (PREREG §7: fewer is NOT-READY, a HOLD at that mark)"}
    return {"status": READ, "mark_step": step, **X72.statistic(pts, step), **base}


def read(mark: str, seeds: Sequence[int], *, models_dir: Optional[Path] = None, marker_dir: Optional[Path] = None,
         now: Optional[_dt.datetime] = None) -> Dict[str, Any]:
    """The floor at one mark for the named forks, in the launch order. Only swap forks are compared."""
    if mark not in MARKS:
        raise FloorError(f"mark {mark!r} is not one of {list(MARKS)}")
    for s in seeds:
        F.arm_of(s)
    picked = [s for s in F.ORDER if s in set(seeds)]
    if not picked:
        raise FloorError("no fork named (--seed)")
    models = F._models(models_dir)
    forks = []
    for seed in picked:
        par = F.load_parent(F.parent_index(seed), models_dir=models, marker_dir=marker_dir)
        run = F.run_name(seed)
        forks.append({"seed": seed, "run": run, "arm": F.arm_of(seed), "judged": F.arm_of(seed) == F.SWAP,
                      "parent": par.run, "parent_step": par.step, "target": par.target,
                      **read_run(models / run, par, mark)})
    judged = [x for x in forks if x["judged"] and x["status"] == READ]
    stats = [x["stat_nats"] for x in judged]
    cmp_ = F.rule()["floor"](stats)                       # the frozen comparison, on the swap forks' numbers only
    below = [judged[i]["seed"] for i in cmp_["fired_index"]]
    near = [judged[i]["seed"] for i in cmp_["near_boundary"]]
    waiting = [x["seed"] for x in forks if x["status"] != READ]
    outcome = FIRED if cmp_["fired"] else NOT_READY if waiting else CLEAR
    stamp = (now or _dt.datetime.now(_dt.timezone.utc)).isoformat(timespec="seconds")
    return {"registration": F.PREREG, "mark": mark, "outcome": outcome, "fired": bool(cmp_["fired"]),
            "below_floor": below, "within_1e-9_of_the_floor": near, "floor_nats": cmp_["floor_nats"],
            "judged": [x["seed"] for x in judged], "reported_only": [x["seed"] for x in forks if not x["judged"]],
            "not_ready": waiting, "forks": forks,
            "rule_command": (f"python {F.RULE_FILE} floor " + " ".join(repr(x) for x in stats)) if stats else None,
            "read_at": stamp}


def exit_code(rec: Dict[str, Any]) -> int:
    return {FIRED: EXIT_FIRED, NOT_READY: EXIT_NOT_READY, CLEAR: EXIT_OK}[rec["outcome"]]


def main(argv: Optional[Sequence[str]] = None) -> int:
    ap = argparse.ArgumentParser(prog="python -m main.x73.floor", description=(__doc__ or "").split("\n\n")[0])
    sub = ap.add_subparsers(dest="cmd", required=True)
    p = sub.add_parser("read", help="the floor statistic of each named fork at one mark, against the floor")
    p.add_argument("--mark", required=True, choices=MARKS)
    p.add_argument("--seed", type=int, action="append", required=True, help="a fork to read (repeatable)")
    p.add_argument("--models-dir", default=None, help="default: the run archive (models/)")
    p.add_argument("--marker-dir", default=None, help=f"default: {F.MARKERS}")
    p.add_argument("--out", default=None, help="also write the JSON record here (replaced atomically)")
    a = ap.parse_args(argv)
    try:
        rec = read(a.mark, a.seed, models_dir=Path(a.models_dir) if a.models_dir else None,
                   marker_dir=Path(a.marker_dir) if a.marker_dir else None)
    except (FloorError, F.ForksError) as exc:
        print(f"REFUSED: {exc}", file=sys.stderr)
        return EXIT_REFUSED
    text = json.dumps(rec, indent=1)
    if a.out:
        out = Path(a.out)
        out.parent.mkdir(parents=True, exist_ok=True)
        tmp = out.with_name(out.name + f".tmp{os.getpid()}")
        tmp.write_text(text + "\n", encoding="utf-8")
        os.replace(tmp, out)
    print(text)
    return exit_code(rec)


if __name__ == "__main__":
    sys.exit(main())
