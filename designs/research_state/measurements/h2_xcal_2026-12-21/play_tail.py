"""H2 XCAL, a SECOND ENGINE on a leg (PREREG Amendment 3): the LAST n cells of one pass, last cell first, into the
leg's own request, while the first engine plays the same pass from its first cell.

    play_tail.py --leg <leg> --part pass1|pass2 --cells N --work-dir <its own dir> --ledger-root <root> [--cpus LIST]

``pass1`` is :mod:`play_wide`'s subset (the wide rows x the references); ``pass2`` is every other cell of the leg's
plan. Both are two architectures, so each is a play the pin allows. The cells are disjoint from the first engine's
by position (it plays from the front), and by the ledger whatever happens: a batch is claimed once, a recorded cell
is skipped by any later play, and a cell another live engine holds refuses the play that asks for it (exit 4, re-run).

As ``play_wide.py``, it builds nothing of its own (the plan, the family's rule text, the venue check, the play argv,
the wrapper and the pin's environment are ``main.refcal.cross``'s and ``main.x73.cross``'s) and it reads nothing. It
REFUSES (exit 3, nothing played) unless ``play_wide.wide_cells`` accepts the leg, 0 < N < the part's cell count, and,
for ``pass2``, every pass-1 cell already holds its planned pairs (no cell of pass 2 is played before pass 1 is
whole). Exit 0 = its N cells hold their planned pairs; 4 = the play failed or left one short; 5 = the pin.
"""
from __future__ import annotations

import argparse
import importlib.util
import json
import os
import subprocess
import sys
from collections.abc import Callable, Mapping, Sequence
from pathlib import Path
from typing import Any

from main.refcal import cross as C
from main.refcal import spec as SP
from main.x73 import cross as X73

_spec = importlib.util.spec_from_file_location("h2_play_wide", Path(__file__).resolve().parent / "play_wide.py")
assert _spec is not None and _spec.loader is not None
PW = importlib.util.module_from_spec(_spec)
_spec.loader.exec_module(PW)

PARTS = ("pass1", "pass2")
EXIT_OK, EXIT_REFUSED, EXIT_PLAY, EXIT_HOLD = PW.EXIT_OK, PW.EXIT_REFUSED, PW.EXIT_PLAY, PW.EXIT_HOLD


def tail_cells(cells: Sequence[Sequence[str]], shas: Mapping[str, Any], doc: Mapping[str, Any], leg: str, part: str,
               n: int, width_of: Callable[[str], int | None] = PW.recorded_width) -> tuple[list[list[str]], list[str]]:
    """``(the tail's cells, the wide rows' ids)``: the last ``n`` cells of ``part`` in the plan's order, last first.
    :class:`play_wide.PassRefused` names what is off."""
    if part not in PARTS:
        raise PW.PassRefused(f"part {part!r} is not one of {PARTS}")
    wide_part, wide = PW.wide_cells(cells, shas, doc, leg, width_of)
    in_wide = {tuple(c) for c in wide_part}
    pool = wide_part if part == "pass1" else [list(c) for c in cells if tuple(c) not in in_wide]
    if isinstance(n, bool) or not isinstance(n, int) or not 0 < n < len(pool):
        raise PW.PassRefused(f"--cells {n!r} is not in 1..{len(pool) - 1}: the tail of {part} leaves the first "
                             f"engine at least its first cell of the {len(pool)}")
    out = pool[::-1][:n]
    plan = {tuple(c) for c in cells}
    if any(tuple(c) not in plan for c in out) or len({tuple(c) for c in out}) != n:
        raise PW.PassRefused("the tail would name a cell outside the leg's plan, or one twice")
    return out, wide


def short_of(shas: Mapping[str, Any], cells: Sequence[Sequence[str]], rows: Sequence[Mapping[str, Any]]) -> int:
    """How many of ``cells`` (file paths) hold fewer recorded pairs than planned. Counts only."""
    got, pairs = X73.pairs_on_record(rows), int(shas["pairs"])
    sha = {**dict(zip(shas["row_files"], shas["rows"])), **dict(zip(shas["col_files"], shas["cols"]))}
    return sum(1 for r, c in cells if got.get((sha[r], sha[c]), 0) < pairs)


def play(leg: str, part: str, n: int, pin_dir: Path, work: Path, root: Path, *, cpus: str | None = None,
         rehearsal_pairs: int | None = None, run: Callable[..., Any] = subprocess.run, py: str | None = None,
         width_of: Callable[[str], int | None] = PW.recorded_width) -> int:
    work = Path(work)
    work.mkdir(parents=True, exist_ok=True)
    log = work / "run.log"

    def say(msg: str) -> None:
        print(msg, flush=True)
        with open(log, "a", encoding="utf-8") as f:
            f.write(msg + "\n")

    try:
        probs = X73._pin_problems(Path(pin_dir), run)
        if probs:
            say(f"[h2 tail] HOLD (exit {EXIT_HOLD}): {'; '.join(probs)}")
            return EXIT_HOLD
        try:
            cells, shas = C.plan(leg, rehearsal_pairs=rehearsal_pairs, registration=PW.REGISTRATION)
            doc = SP.manifest(PW.REGISTRATION)
        except SP.SpecError as exc:
            raise PW.PassRefused(str(exc)) from exc
        sub, wide = tail_cells(cells, shas, doc, leg, part, n, width_of)
        if (work / "shas.json").exists() or (work / "pass1.json").exists():
            raise PW.PassRefused(f"{work} is a drive's or pass 1's work dir: the tail has its own")
        py = py or os.environ.get("GEN3AI_PYTHON") or sys.executable
        cpus = X73._agent_cpus(cpus)
        env = X73._pin_env(Path(pin_dir), cpu=True)
        env.setdefault("TORCHINDUCTOR_CACHE_DIR", str(work / "inductor_cache"))
        with open(log, "a", encoding="utf-8") as lf:
            reg = run([py, "-m", "main.eval_ledger", "family-register", "--root", str(root), "--id", shas["family"],
                       "--decision-kind", "ab_verdict", "--rule", C.family_rule(shas), "--protocol", C.PROTOCOL,
                       "--commit", C.PLAY_PIN], cwd=str(pin_dir), env=env, stdout=lf, stderr=subprocess.STDOUT)
        if reg.returncode != 0:
            raise PW.PassRefused(f"family-register exited {reg.returncode} (see {log})")
        try:
            C.venue_check(shas, "cpu", Path(root))
        except C.CrossRefused as exc:
            raise PW.PassRefused(str(exc)) from exc
        if part == "pass2":
            short = PW.short_cells(shas, wide, C.request_rows(Path(root), shas["family"], shas["request"]))
            if short:
                raise PW.PassRefused(f"pass 1 is not whole ({len(short)} of its cells are short): no cell of pass 2 "
                                     f"is played before it is")
        (work / "cells_plan.json").write_text(json.dumps(sub, indent=1))
        (work / "tail.json").write_text(json.dumps(
            {"registration": PW.REGISTRATION, "leg": leg, "part": part, "rehearsal": bool(shas["rehearsal"]),
             "pairs": shas["pairs"], "family": shas["family"], "request": shas["request"], "cells": len(sub),
             "cells_of_the_leg": len(cells)}, indent=1))
        say(f"[h2 tail] {shas['cross']}{' REHEARSAL' if shas['rehearsal'] else ''}: the last {len(sub)} cells of "
            f"{part}, last first, x {shas['pairs']} pairs on cpu; family {shas['family']}, request "
            f"{shas['request']}; ledger {root}")
        argv = X73.venue_argv(C.play_argv(py, work, shas, "cpu", Path(root)), "cpu", cpus)
        say("[h2 tail] play: " + " ".join(argv))
        with open(log, "a", encoding="utf-8") as lf:
            played = run(argv, cwd=str(pin_dir), env=env, stdout=lf, stderr=subprocess.STDOUT)
        short_n = short_of(shas, sub, C.request_rows(Path(root), shas["family"], shas["request"]))
        if played.returncode != 0 or short_n:
            say(f"[h2 tail] exit {EXIT_PLAY}: play-many exited {played.returncode}; {short_n} of {len(sub)} tail "
                f"cells are short; re-run to resume")
            return EXIT_PLAY
    except PW.PassRefused as exc:
        say(f"[h2 tail] REFUSED (exit {EXIT_REFUSED}): {exc}")
        return EXIT_REFUSED
    say(f"[h2 tail] done: {len(sub)} cells hold their {shas['pairs']} pairs; nothing is read here")
    return EXIT_OK


def main(argv: Sequence[str] | None = None) -> int:
    ap = argparse.ArgumentParser(description=(__doc__ or "").split("\n\n")[0])
    ap.add_argument("--leg", required=True, choices=sorted(PW.WIDE_ROWS))
    ap.add_argument("--part", required=True, choices=PARTS)
    ap.add_argument("--cells", required=True, type=int, help="how many cells from the far end of the part")
    ap.add_argument("--work-dir", required=True, help="the tail's own directory")
    ap.add_argument("--ledger-root", required=True)
    ap.add_argument("--pin-dir", default="/home/goodlad/dev/gen3ai-reads/x72_kakuna_15136b61")
    ap.add_argument("--cpus", default=None, help="default: the agent cores (utils.core_split)")
    ap.add_argument("--rehearsal-pairs", type=int, default=None)
    a = ap.parse_args(argv)
    return play(a.leg, a.part, a.cells, Path(a.pin_dir), Path(a.work_dir), Path(a.ledger_root), cpus=a.cpus,
                rehearsal_pairs=a.rehearsal_pairs)


if __name__ == "__main__":
    sys.exit(main())
