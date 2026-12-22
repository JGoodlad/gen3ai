"""H2 XCAL, PASS 1 of a leg (PREREG Amendment 2): the WIDE rows against the references, into the leg's own request.

WHY. The play pin (``15136b61``) serves at most two architectures an engine (its ``main/h2h/arch.py``, ``MAX_GROUPS``),
and every leg of H2 holds three: the references with every P* fork, BOUNDARY-1's narrow files, BOUNDARY-1's wide
(width-256) files. ``main.refcal.cross drive`` on a whole leg is refused at the play tool's pre-flight, on any venue.
A leg is therefore TWO plays into its ONE request: this file plays the wide rows x the 7 references (two
architectures); then the registered ``drive`` plays the rest, since the pin's pre-flight sorts only the cells that
hold no row yet (two architectures again), and reads the leg ONCE.

    play_wide.py --leg <leg> --work-dir <pass-1 dir> --ledger-root <root> [--cpus LIST] [--rehearsal-pairs N]

It builds nothing of its own: the plan, the family's rule text, the venue check, the play argv, the venue wrapper and
the pin's environment are ``main.refcal.cross``'s and ``main.x73.cross``'s, so a cell's request, family, label, seed,
pairs and panel are the registered leg's. It only chooses WHICH planned cells this play names, and REFUSES (exit 3,
nothing registered, nothing played) unless:

* the leg's wide rows, taken from the manifest by family (:data:`WIDE_FAMILIES`), are the registered count
  (:data:`WIDE_ROWS`; one in a rehearsal);
* the architecture agrees with the family: every wide row's run recorded ``d_model`` 256 and no other row's did;
* every cell it names is a cell of the leg's plan (a planned wide row against a planned reference), each once.

It reads nothing: no score, no report. Exit 0 = every pass-1 cell holds its planned pairs; 3 = refused; 4 = the play
failed or left a cell short (re-run to resume: recorded batches are skipped); 5 = the pin checkout does not verify.
The work dir is this pass's own (never the leg's ``drive`` work dir): it holds the subset ``cells_plan.json``,
``pass1.json`` (names and counts only) and ``run.log``.
"""
from __future__ import annotations

import argparse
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

REGISTRATION = "h2_xcal"
#: the manifest families whose files are BOUNDARY-1's width-256 runs (W and WB at 50M, W at 100M)
WIDE_FAMILIES = ("b50w", "b50wb", "b100w")
WIDE_D_MODEL = 256
#: the registered count of wide rows a leg (PREREG §3: nine of forum72's 49 rows, three of the other legs' 24)
WIDE_ROWS = {"forum72": 9, "heldout72_hpfix": 3, "p72": 3}
#: a rehearsal's rows are the first narrow and the first wide BOUNDARY-1 file at 100M and the first C0 file
REHEARSAL_WIDE_ROWS = 1
EXIT_OK, EXIT_REFUSED, EXIT_PLAY, EXIT_HOLD = 0, 3, 4, 5


class PassRefused(Exception):
    """Pass 1 is not the registered subset: nothing is registered and nothing is played."""


def recorded_width(path: str) -> int | None:
    """The ``d_model`` the run of the checkpoint at ``path`` recorded in its ``model_config.json`` (``None`` when it
    recorded none: runs older than the width toggle). The run dir is the one directly under a ``models`` directory."""
    p = Path(path)
    for d in p.parents:
        if d.parent.name == "models":
            cfg = d / "model_config.json"
            if not cfg.is_file():
                raise PassRefused(f"{cfg} is missing: the architecture of {path} cannot be read")
            return _find_width(json.loads(cfg.read_text()))
    raise PassRefused(f"{path} is not under a models/<run>/ directory")


def _find_width(doc: Any) -> int | None:
    if isinstance(doc, dict):
        if isinstance(doc.get("d_model"), int):
            return int(doc["d_model"])
        for v in doc.values():
            got = _find_width(v)
            if got is not None:
                return got
    return None


def wide_cells(cells: Sequence[Sequence[str]], shas: Mapping[str, Any], doc: Mapping[str, Any], leg: str,
               width_of: Callable[[str], int | None] = recorded_width) -> tuple[list[list[str]], list[str]]:
    """``(the pass-1 cells, the wide rows' ids)``: the cells of the leg's plan (``cells`` and ``shas`` are
    ``main.refcal.cross.plan``'s) whose row is a wide row of the manifest ``doc``, in the plan's order.
    :class:`PassRefused` names what is off."""
    reh = bool(shas["rehearsal"])
    planned = dict(zip(shas["row_ids"], shas["row_files"]))
    by_id = {e["id"]: e for e in doc["calibrated"]}
    unknown = sorted(set(planned) - set(by_id))
    if unknown:
        raise PassRefused(f"planned rows {unknown} are not rows of the manifest")
    wide = [i for i in shas["row_ids"] if by_id[i]["family"] in WIDE_FAMILIES]
    off_leg = [i for i in wide if leg not in by_id[i]["legs"]]
    if off_leg:
        raise PassRefused(f"wide rows {off_leg} are not rows of the leg {leg} in the manifest")
    want = REHEARSAL_WIDE_ROWS if reh else WIDE_ROWS.get(leg)
    if want is None:
        raise PassRefused(f"{leg} is not a leg this registration plays")
    if len(wide) != want:
        raise PassRefused(f"the leg {leg}{' (rehearsal)' if reh else ''} plans {len(wide)} wide rows, not the "
                          f"registered {want}")
    for i, path in planned.items():
        if by_id[i]["path"] != path:
            raise PassRefused(f"row {i}: the plan's file {path} is not the manifest's {by_id[i]['path']}")
        w = width_of(path)
        if (i in wide) != (w == WIDE_D_MODEL):
            raise PassRefused(f"row {i} (family {by_id[i]['family']}) recorded d_model {w}: the family and the "
                              f"architecture disagree about whether it is a width-{WIDE_D_MODEL} file")
    wide_files = {planned[i] for i in wide}
    cols = list(shas["col_files"])
    plan = [tuple(c) for c in cells]
    out = [list(c) for c in plan if c[0] in wide_files]
    outside = [c for c in out if tuple(c) not in set(plan) or c[1] not in cols]
    if outside or len(out) != len(wide) * len(cols) or len({tuple(c) for c in out}) != len(out):
        raise PassRefused(f"pass 1 would name {len(out)} cells ({len(outside)} outside the leg's plan), not the "
                          f"{len(wide)} wide rows x {len(cols)} references, each once")
    return out, wide


def short_cells(shas: Mapping[str, Any], wide_ids: Sequence[str], rows: Sequence[Mapping[str, Any]]) -> list[str]:
    """The pass-1 cells whose recorded rows hold fewer pairs than planned (``[]`` = pass 1 is whole). Counts only."""
    got, pairs = X73.pairs_on_record(rows), int(shas["pairs"])
    sha = dict(zip(shas["row_ids"], shas["rows"]))
    return [f"{i} vs {ci}" for i in wide_ids for c, ci in zip(shas["cols"], shas["col_ids"])
            if got.get((sha[i], c), 0) < pairs]


def play(leg: str, pin_dir: Path, work: Path, root: Path, *, device: str = "cpu", cpus: str | None = None,
         rehearsal_pairs: int | None = None, run: Callable[..., Any] = subprocess.run,
         py: str | None = None, width_of: Callable[[str], int | None] = recorded_width) -> int:
    work = Path(work)
    work.mkdir(parents=True, exist_ok=True)
    log = work / "run.log"

    def say(msg: str) -> None:
        print(msg, flush=True)
        with open(log, "a", encoding="utf-8") as f:
            f.write(msg + "\n")

    try:
        if device not in X73.VENUES:
            raise PassRefused(f"device {device!r} is not one of {sorted(X73.VENUES)}")
        probs = X73._pin_problems(Path(pin_dir), run)
        if probs:
            say(f"[h2 pass 1] HOLD (exit {EXIT_HOLD}): {'; '.join(probs)}")
            return EXIT_HOLD
        try:
            cells, shas = C.plan(leg, rehearsal_pairs=rehearsal_pairs, registration=REGISTRATION)
            doc = SP.manifest(REGISTRATION)
        except SP.SpecError as exc:
            raise PassRefused(str(exc)) from exc
        sub, wide = wide_cells(cells, shas, doc, leg, width_of)
        if (work / "shas.json").exists():
            raise PassRefused(f"{work} holds a leg's shas.json: pass 1 has its own work dir, never the drive's")
        (work / "cells_plan.json").write_text(json.dumps(sub, indent=1))
        (work / "pass1.json").write_text(json.dumps(
            {"registration": REGISTRATION, "leg": leg, "rehearsal": bool(shas["rehearsal"]), "pairs": shas["pairs"],
             "family": shas["family"], "request": shas["request"], "wide_rows": wide, "cells": len(sub),
             "cells_of_the_leg": len(cells)}, indent=1))
        py = py or os.environ.get("GEN3AI_PYTHON") or sys.executable
        cpus = X73._agent_cpus(cpus)
        env = X73._pin_env(Path(pin_dir), cpu=device == "cpu")
        env.setdefault("TORCHINDUCTOR_CACHE_DIR", str(work / "inductor_cache"))
        say(f"[h2 pass 1] {shas['cross']}{' REHEARSAL' if shas['rehearsal'] else ''}: {len(sub)} of the leg's "
            f"{len(cells)} cells (the {len(wide)} wide rows x {len(shas['cols'])} references) x {shas['pairs']} pairs "
            f"on {device}; family {shas['family']}, request {shas['request']}; ledger {root}")
        with open(log, "a", encoding="utf-8") as lf:
            reg = run([py, "-m", "main.eval_ledger", "family-register", "--root", str(root), "--id", shas["family"],
                       "--decision-kind", "ab_verdict", "--rule", C.family_rule(shas), "--protocol", C.PROTOCOL,
                       "--commit", C.PLAY_PIN], cwd=str(pin_dir), env=env, stdout=lf, stderr=subprocess.STDOUT)
        if reg.returncode != 0:
            raise PassRefused(f"family-register exited {reg.returncode} (see {log})")
        try:
            C.venue_check(shas, device, Path(root))
        except C.CrossRefused as exc:
            raise PassRefused(str(exc)) from exc
        argv = X73.venue_argv(C.play_argv(py, work, shas, device, Path(root)), device, cpus)
        say("[h2 pass 1] play: " + " ".join(argv))
        with open(log, "a", encoding="utf-8") as lf:
            played = run(argv, cwd=str(pin_dir), env=env, stdout=lf, stderr=subprocess.STDOUT)
        short = short_cells(shas, wide, C.request_rows(Path(root), shas["family"], shas["request"]))
        if played.returncode != 0 or short:
            say(f"[h2 pass 1] exit {EXIT_PLAY}: play-many exited {played.returncode}; {len(short)} of {len(sub)} "
                f"pass-1 cells are short; re-run to resume")
            return EXIT_PLAY
    except PassRefused as exc:
        say(f"[h2 pass 1] REFUSED (exit {EXIT_REFUSED}): {exc}")
        return EXIT_REFUSED
    say(f"[h2 pass 1] done: {len(sub)} cells hold their {shas['pairs']} pairs; nothing is read here: `drive` plays "
        f"the leg's other {len(cells) - len(sub)} cells and reads the leg once")
    return EXIT_OK


def main(argv: Sequence[str] | None = None) -> int:
    ap = argparse.ArgumentParser(description=(__doc__ or "").split("\n\n")[0])
    ap.add_argument("--leg", required=True, choices=sorted(WIDE_ROWS))
    ap.add_argument("--work-dir", required=True, help="THIS pass's own directory (never the leg's drive work dir)")
    ap.add_argument("--ledger-root", required=True, help="the leg's ledger root (a rehearsal: its own)")
    ap.add_argument("--pin-dir", default="/home/goodlad/dev/gen3ai-reads/x72_kakuna_15136b61")
    ap.add_argument("--device", default="cpu", choices=sorted(X73.VENUES))
    ap.add_argument("--cpus", default=None, help="default: the agent cores (utils.core_split)")
    ap.add_argument("--rehearsal-pairs", type=int, default=None)
    a = ap.parse_args(argv)
    return play(a.leg, Path(a.pin_dir), Path(a.work_dir), Path(a.ledger_root), device=a.device, cpus=a.cpus,
                rehearsal_pairs=a.rehearsal_pairs)


if __name__ == "__main__":
    sys.exit(main())
