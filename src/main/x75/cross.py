"""X75's three REPORTED END CROSSES (PREREG §9; §15's row "the three end crosses"): plan, load step, driver, reader.

They decide nothing and carry no class. Once each after the stop, three 3 x 3 matrices, every row against every
column, **9 cells x 4,000 mirrored pairs** each (:mod:`main.x75.spec` holds the nine files and their sha256):

* ``end_vs_l300``: each fork's last archived leg-end final x the three archive parents' 300M finals; family
  ``x75_end_vs_l300_h2h``.
* ``end_vs_nom``: the same end files x the three ``nom`` files (X72's round-4 finals); family ``x75_end_vs_nom_h2h``.
* ``l300_vs_nom``: the parents' 300M finals x the ``nom`` files; family ``x75_l300_vs_nom_h2h``.

The request of each is this tool's name (the registration names the family only): the family without ``_h2h``.
Every file is taken through :func:`main.x75.spec.load`: at its registered archive path, re-hashed against its
registered sha256 and against the record beside it. A file that is gone or moved refuses THAT cross (exit 3);
nothing is substituted.

**Protocol: X70's cross at X75's pin** (:func:`play_argv`): ``main.h2h play-many`` at the PLAY PIN
(:data:`PLAY_PIN`, ``15136b61``, the lineages' training pin and :mod:`main.x73.cross`'s), both sides greedy, batches
of 500 pairs, schedule seed 0, the players' eval team builder (no panel), ``--oracle-reveal-mode off``, purpose
``ab``, label ``x75_b1_dose``. The games and the family registration run from the play-pin checkout on ITS code
(``cwd`` and ``PYTHONPATH``); the plan and the read run on this checkout's, through
``main.h2h.cross.look_cells`` / ``matrix_from_cells``. A cell's score is the ledger cell's (wins + half the draws
over the games), in pp, from the ROW's side. The venue wrappers, the pin check, the load step, the venue / pin /
seed check of the rows and the hold on a batch with no row are :mod:`main.x73.cross`'s (the same pin).

**The load step** (:func:`main.x73.cross.load_check`): before a family is registered or a game played, every file
of the cross is loaded by the play tool's own loader at the pin, on the CPU. A file the pin cannot load is a HOLD
(exit 5), nothing played. §9 leaves "the play tool at this pin loads the ``nom`` files for an in-house cross"
UNVERIFIED and says a refusal drops the two ``nom`` crosses, nothing else: each cross loads only its own six
files, so ``end_vs_l300`` plays whatever the ``nom`` files do. ``load-check`` runs the step alone.

**The read** (:func:`read`) writes ``<work dir>/report.json`` (``"decides": "nothing"``), ``cells.json`` and
``read.json``, and NEVER an ``h.json`` or a ``d.json``: nothing it writes is a rule's input.

* every cell present, ``OK``, holding EXACTLY 4,000 completed pairs and no voided pair: ``matrix_pp`` is the 3 x 3
  and the statistic is **X70's ``rect_stat``, run from X70's frozen rule file** (:func:`main.x72.cross.x70_rule`;
  never restated here) with the cell variance of 4,000 pairs: ``delta_hat_pp`` (the mean lead of the rows over the
  columns) and ``interval90_pp``. No class, no reading; exit 0.
* otherwise ``INCONCLUSIVE`` (exit 6): no matrix, no statistic, and ``inconclusive`` lists every reason (a missing
  cell, a non-OK cell, a duplicate, a cell outside the plan, fewer OR more than 4,000 pairs, a row with a voided
  pair or an aborted game: the play tool at the pin writes none, so such a row is not read on its completed pairs).

**A cell with a batch still to play is a HOLD, not a read** (:func:`unplayed`; X73's guard): while a planned cell's
rows hold fewer pairs than planned and no read exists, :func:`read` writes nothing but ``incomplete_hold.json`` and
exits 5; a re-run of ``drive`` plays the missing batches (``main.h2h`` skips the recorded ones) and then reads.
``--accept-incomplete`` reads the cross as it stands (``INCONCLUSIVE``), only in a work dir whose earlier ``drive``
already ended on missing batches.

**REFUSED, nothing read, nothing written (exit 7):** the request's rows name more than one device / backend (one
venue a cross), a commit other than the play pin, or a schedule seed other than 0; or the request holds no row.

**One look a cross.** A work dir that holds ``read.json`` is finished: a second ``drive`` on it exits 5. A work dir
belongs to one cross; a plan that no longer matches its ``shas.json`` exits 5 too.

    python -m main.x75.cross drive --cross end_vs_l300 --pin-dir <checkout at the play pin> --work-dir W1 --device cuda
    python -m main.x75.cross drive --cross end_vs_nom  --pin-dir <checkout at the play pin> --work-dir W2 --device cuda
    python -m main.x75.cross drive --cross l300_vs_nom --pin-dir <checkout at the play pin> --work-dir W3 --device cuda
    python -m main.x75.cross plan --cross K --work-dir W           # the two files only, nothing played
    python -m main.x75.cross load-check --pin-dir <checkout at the play pin> [--cross K ...]
    python -m main.x75.cross venue-check --work-dir W --device cuda
    python -m main.x75.cross read --work-dir W                     # re-derive the read from the ledger (no game)

``drive``'s exit codes are X70's driver's: 0 read, 2 usage, 3 the plan or the family registration refused (a
registered file gone or moved), 4 play failed (re-run to resume), 5 HOLD (the pin checkout does not verify; a file
does not load at the pin; the work dir is finished or another cross's; a planned batch has no row), 6 INCONCLUSIVE,
7 REFUSED rows. On ``cuda`` the caller holds the GPU lease (its token in the environment): the play runs under
``scripts/ops/gpu_lock.sh`` and ``mem_cap.sh 32`` with no run bound and a ``TORCHINDUCTOR_CACHE_DIR`` of its own
(the caller's, else ``<work dir>/inductor_cache``); on ``cpu`` at nice 19 on the agent cores under ``mem_cap.sh 24``
with three threads.

``--rehearsal-pairs N`` is a REHEARSAL of the tool path (a tiny count): family ``x75_rehearsal_h2h``, request
``x75_rehearsal_<kind>``, and the matrix and the statistic go under ``rehearsal_matrix_pp`` / ``rehearsal_stat``.
"""
from __future__ import annotations

import argparse
import datetime as _dt
import json
import os
import subprocess
import sys
from pathlib import Path
from typing import Any, Callable, Dict, List, Mapping, Optional, Sequence, Tuple

from agents.training import eval_ledger as L
from main.x72 import cross as XC
from main.x73 import cross as X73
from main.x75 import spec as SP

#: the pin the crosses are played at [PREREG §9]: the lineages' training pin, X73's play pin
PLAY_PIN = X73.PLAY_PIN
PAIRS = SP.PAIRS
BATCH_PAIRS = 500
SCHEDULE_SEED = 0
PROTOCOL = "gen3_eval_protocol_v1_h2h"
LABEL = SP.LABEL
REHEARSAL_FAMILY = "x75_rehearsal_h2h"
REHEARSAL_RULE = "a rehearsal of main.x75.cross's tool path: no registered read, no class"
VENUES = X73.VENUES
CrossRefused = XC.CrossRefused
EXIT_OK, EXIT_USAGE, EXIT_REFUSED, EXIT_PLAY, EXIT_HOLD, EXIT_INCONCLUSIVE, EXIT_ROWS = 0, 2, 3, 4, 5, 6, 7
#: written in the work dir each time a drive or a read ends on a planned batch with no row; the file, its writer
#: and ``--accept-incomplete``'s terms are :mod:`main.x73.cross`'s (the same guard)
HOLD_FILE = X73.HOLD_FILE
#: where the reading of a row with a voided pair or an aborted game is written down (module docstring)
VOID_CITE = "designs/tools/x75_tools.md: the conservative reading; PREREG §9 names no such row"


# ------------------------------------------------------------------------------------------------------- the plan
def kind_of(kind: str) -> SP.CrossSpec:
    kinds = SP.x75_crosses()
    if kind not in kinds:
        raise SP.SpecError(f"cross {kind!r} is not one of {sorted(kinds)}")
    return kinds[kind]


def plan(kind: str, *, archive: Optional[Path] = None,
         rehearsal_pairs: Optional[int] = None) -> Tuple[List[List[str]], Dict[str, Any]]:
    """``(cells, shas)`` of §9's cross ``kind``: ``cells`` is ``main.h2h play-many --cells``' list (rows outer),
    ``shas`` names the cross for the reader. A registered file that is gone, moved or off its record is
    :class:`main.x75.spec.SpecError`; so is the statistic's file not reproducing X70's banked interval."""
    cs = kind_of(kind)
    reh = rehearsal_pairs is not None
    pairs = PAIRS if rehearsal_pairs is None else int(rehearsal_pairs)
    if reh and not 0 < pairs < PAIRS:
        raise SP.SpecError(f"--rehearsal-pairs {rehearsal_pairs!r} is not in 1..{PAIRS - 1}")
    try:
        XC.x70_rule()
    except XC.F.FinalsError as exc:
        raise SP.SpecError(str(exc)) from exc
    rows, cols = SP.load(cs.rows, archive), SP.load(cs.cols, archive)
    shas = [f.sha256 for f in (*rows, *cols)]
    if len(set(shas)) != len(shas):
        raise SP.SpecError(f"the cross {cs.cross} names the same file twice (sha256 {sorted(shas)}): six distinct "
                           f"files are registered")
    doc = {"cross": cs.cross, "kind": cs.kind, "pairs": pairs, "batch_pairs": min(BATCH_PAIRS, pairs),
           "family": REHEARSAL_FAMILY if reh else cs.family,
           "request": f"x75_rehearsal_{cs.kind}" if reh else cs.request, "rehearsal": reh, "play_pin": PLAY_PIN,
           "row_group": cs.rows, "col_group": cs.cols,
           "rows": [f.sha256 for f in rows], "cols": [f.sha256 for f in cols],
           "row_seeds": [f.seed for f in rows], "col_seeds": [f.seed for f in cols],
           "row_runs": [f.run for f in rows], "col_runs": [f.run for f in cols],
           "row_files": [f.path for f in rows], "col_files": [f.path for f in cols],
           "row_steps": [f.step for f in rows], "col_steps": [f.step for f in cols]}
    return [[r.path, c.path] for r in rows for c in cols], doc


def family_rule(shas: Mapping[str, Any]) -> str:
    """The rule text the cross's family is registered with."""
    return REHEARSAL_RULE if shas["rehearsal"] else kind_of(shas["kind"]).rule


def _registered(shas: Mapping[str, Any]) -> Tuple[int, str, str, str, str]:
    """``(pairs, family, request, row group, column group)`` a plan must carry to be a REGISTERED cross."""
    cs = kind_of(shas["kind"])
    return PAIRS, cs.family, cs.request, cs.rows, cs.cols


def _shas(work: Path) -> Dict[str, Any]:
    p = work / "shas.json"
    if not p.is_file():
        raise CrossRefused(EXIT_USAGE, f"{p}: no plan in this work dir (python -m main.x75.cross plan)")
    doc: Dict[str, Any] = json.loads(p.read_text())
    return doc


# ---------------------------------------------------------------------------------------------------- the ledger
def _ledger_root(root: Optional[Path]) -> Path:
    return Path(root) if root is not None else L.archive_ledger_root()


#: The rows of the cross's family, read to check the venue, the pin and the seed BEFORE any cell is pooled: an A/B
#: family at the h2h protocol, greedy on both sides, mirrored, across runs (the terms of
#: ``main.h2h.cross.FAMILY_READ_OFF``, which the cells are read under; declared here because the reader gate wants
#: each reader's own declaration, and pinned equal to it by test).
ROWS_READ = L.ReaderDecl(
    name="main.x75.cross.rows", purposes=frozenset({"ab"}),
    regime=L.RegimeFilter(protocol="gen3_eval_protocol_v1_h2h", play="greedy", opponent_play="greedy", mirrored=True),
    requests="family", selection="include", flags_ok=frozenset(), inference="across_runs",
    decision_kind="ab_verdict")


def request_rows(root: Path, family: str, request_id: str) -> List[Mapping[str, Any]]:
    rows = L.read(ROWS_READ, root=root, family=family).rows
    return [r for r in rows if (r.get("request") or {}).get("id") == request_id]


def venue_check(shas: Mapping[str, Any], device: str, root: Path) -> None:
    """Before playing or resuming: the request's recorded rows, if any, are one registered cross played on
    ``device`` (a cross is finished on the device its first batch was played on)."""
    rows = request_rows(root, shas["family"], shas["request"])
    probs = X73.row_problems(rows)
    other = {k: n for k, n in X73.venues(rows).items() if k[0].split(":")[0] != device}
    if other:
        where = ", ".join(f"{d}/{b} x{n} rows" for (d, b), n in sorted(other.items()))
        probs.append(f"request {shas['request']} already holds rows played on {where}; it is finished on that "
                     f"device, never on '{device}' (one venue a cross)")
    if probs:
        raise CrossRefused(EXIT_ROWS, "; ".join(probs))


# ------------------------------------------------------------------------------------- what a re-run can still play
def unplayed(shas: Mapping[str, Any], rows: Sequence[Mapping[str, Any]]) -> List[str]:
    """Each planned cell whose recorded rows hold fewer pairs (completed + voided) than planned: a batch that was
    never recorded, which a re-run of ``drive`` plays (``[]`` = every planned batch has its row)."""
    got, pairs = X73.pairs_on_record(rows), int(shas["pairs"])
    return [f"{rr} vs {cr}: {got.get((r, c), 0)} of {pairs} planned pairs hold a row"
            for r, rr in zip(shas["rows"], shas["row_runs"]) for c, cr in zip(shas["cols"], shas["col_runs"])
            if got.get((r, c), 0) < pairs]


def voided_cells(rows: Sequence[Mapping[str, Any]]) -> List[str]:
    """An INCONCLUSIVE reason for each cell with a voided pair or an aborted game on record."""
    return [X73.void_reason(v, VOID_CITE) for v in sorted(X73.voids_on_record(rows).values())]


# ------------------------------------------------------------------------------------------------------ the read
def read(work: Path, root: Path, *, accept_incomplete: bool = False,
         now: Optional[_dt.datetime] = None) -> Dict[str, Any]:
    """Read the planned cross from the ledger and write ``cells.json``, ``report.json`` and ``read.json`` (module
    docstring). Returns the read record; :class:`CrossRefused` (exit 7) when the rows are not one registered cross,
    and (exit 5, only ``incomplete_hold.json`` written) while a planned batch has no row, no read exists and
    ``accept_incomplete`` is off."""
    import main.h2h.cross as X

    shas = _shas(work)
    pairs, reh = int(shas["pairs"]), bool(shas["rehearsal"])
    try:
        want = _registered(shas)
    except SP.SpecError as exc:
        raise CrossRefused(EXIT_REFUSED, f"{work / 'shas.json'}: {exc}") from exc
    got = (pairs, shas["family"], shas["request"], shas["row_group"], shas["col_group"])
    if (got[3:] != want[3:] or len(shas["rows"]) != len(SP.SEEDS) or len(shas["cols"]) != len(SP.SEEDS)
            or (not reh and got != want) or (reh and shas["family"] != REHEARSAL_FAMILY)):
        raise CrossRefused(EXIT_REFUSED, f"{work / 'shas.json'} is not the registered cross {shas['cross']} (pairs, "
                                         f"family, request, rows, columns: {want})")
    rows = request_rows(root, shas["family"], shas["request"])
    if not rows:
        raise CrossRefused(EXIT_ROWS, f"request {shas['request']} holds no row under {root}: nothing was played, so "
                                      f"there is nothing to read (the look is not spent)")
    probs = X73.row_problems(rows)
    if probs:
        raise CrossRefused(EXIT_ROWS, "; ".join(probs) + " (nothing was read)")
    when = X73.utc(now)
    held = X73.incomplete_problem(work, unplayed(shas, rows), accept_incomplete, when)
    if held:
        raise CrossRefused(*held)
    cells = X.look_cells(root, shas["family"], shas["request"], PROTOCOL)
    m = X.matrix_from_cells(cells, shas["rows"], shas["cols"], min_pairs=pairs)
    reasons = list(m.inconclusive)
    reasons += [f"cell {c['player']} vs {c['opponent']}: {c['n_pairs']} completed pairs > the registered {pairs}"
                for c in m.cells if c["n_pairs"] > pairs]
    reasons += voided_cells(rows)
    matrix = [list(r) for r in m.h] if m.h is not None and not reasons else []
    rep: Dict[str, Any] = {
        "decides": "nothing", "cross": shas["cross"], "kind": shas["kind"], "read": bool(matrix) and not reh,
        "inconclusive": reasons, "pairs": pairs, "row_group": shas["row_group"], "col_group": shas["col_group"],
        "rows": shas["row_runs"], "cols": shas["col_runs"], "row_seeds": shas["row_seeds"],
        "col_seeds": shas["col_seeds"], "row_sha256": shas["rows"], "col_sha256": shas["cols"],
        "row_steps": shas["row_steps"], "col_steps": shas["col_steps"], "family": shas["family"],
        "request": shas["request"], "play_pin": PLAY_PIN, "rehearsal": reh,
        "played_on": [{"device": d, "backend": b, "rows": n} for (d, b), n in sorted(X73.venues(rows).items())],
        "games": 2 * sum(int(c["n_pairs"]) for c in m.cells),
        "statistic": f"{XC.X70_RULE} rect_stat, cell variance 2500 / (2 x {pairs}) pp^2"}
    if matrix:
        rule = XC.x70_rule()
        stat = rule["rect_stat"](matrix, cv=rule["cell_var"](pairs))
        rep.update({"rehearsal_matrix_pp": matrix, "rehearsal_stat": stat} if reh else {"matrix_pp": matrix, **stat})
    outcome = "INCONCLUSIVE" if reasons else ("REHEARSAL" if reh else "REPORTED")
    rec = dict(rep, outcome=outcome, n_cells_read=len(cells), cells=list(m.cells), read_at=when)
    (work / "cells.json").write_text(json.dumps(list(m.cells), indent=1))
    (work / "report.json").write_text(json.dumps(rep, indent=1))
    (work / "read.json").write_text(json.dumps(rec, indent=1))
    return rec


# ---------------------------------------------------------------------------------------------------- the driver
def play_argv(py: str, work: Path, shas: Mapping[str, Any], device: str, root: Path) -> List[str]:
    """``main.h2h play-many`` as registered (X70's protocol), without the venue's wrappers."""
    return [py, "-m", "main.h2h", "play-many", "--cells", str(work / "cells_plan.json"),
            "--pairs", str(shas["pairs"]), "--batch-pairs", str(shas["batch_pairs"]), "--seed", str(SCHEDULE_SEED),
            "--device", device, "--purpose", "ab", "--family", shas["family"], "--request", shas["request"],
            "--label", LABEL if not shas["rehearsal"] else "x75_rehearsal", "--oracle-reveal-mode", "off",
            "--out", str(root)]


def _plan(kind: str, archive: Optional[Path],
          rehearsal_pairs: Optional[int]) -> Tuple[List[List[str]], Dict[str, Any]]:
    try:
        return plan(kind, archive=archive, rehearsal_pairs=rehearsal_pairs)
    except SP.SpecError as exc:
        raise CrossRefused(EXIT_REFUSED, str(exc)) from exc


def _load_hold(shas: Mapping[str, Any], probs: Sequence[str]) -> str:
    """The HOLD message of a load refusal; a ``nom`` cross says what §9 registered for it."""
    why = "; ".join(probs)
    if kind_of(shas["kind"]).needs_nom:
        why += (" (PREREG §9: a refusal of the nom files drops the two nom crosses, end_vs_nom and l300_vs_nom, "
                "nothing else)")
    return why


def drive(kind: str, pin_dir: Path, work: Path, device: str, *, ledger_root: Optional[Path] = None,
          archive: Optional[Path] = None, rehearsal_pairs: Optional[int] = None, accept_incomplete: bool = False,
          run: Callable[..., Any] = subprocess.run, py: Optional[str] = None, cpus: Optional[str] = None) -> int:
    """Plan, check the load at the pin, register the family, check the venue, play (or resume), read ONCE. Returns
    the exit code (module docstring). A planned batch with no row after the play is a HOLD (exit 5, no read) that
    a re-run resumes; ``accept_incomplete`` reads it instead, and only after an earlier drive here ended that way.
    ``run`` is ``subprocess.run`` (the tests pass a recorder)."""
    work = Path(work)
    work.mkdir(parents=True, exist_ok=True)
    log = work / "run.log"

    def say(msg: str) -> None:
        print(msg, flush=True)
        with open(log, "a", encoding="utf-8") as f:
            f.write(msg + "\n")

    try:
        if device not in VENUES:
            raise CrossRefused(EXIT_USAGE, f"device {device!r} is not one of {sorted(VENUES)}")
        if (work / "read.json").is_file():
            raise CrossRefused(EXIT_HOLD, f"{work / 'read.json'} exists: this cross's ONE look is spent (no top-up, "
                                          f"no replay); `read` re-derives it from the ledger without a game")
        if accept_incomplete and X73.accept_problem(work):
            raise CrossRefused(EXIT_USAGE, str(X73.accept_problem(work)))
        probs = X73._pin_problems(Path(pin_dir), run)
        if probs:
            raise CrossRefused(EXIT_HOLD, "; ".join(probs))
        cells, shas = _plan(kind, archive, rehearsal_pairs)
        XC.write_plan(work, cells, shas)
        root = _ledger_root(ledger_root)
        py = py or os.environ.get("GEN3AI_PYTHON") or sys.executable
        cpus = X73._agent_cpus(cpus)
        files = sorted({f for c in cells for f in c})
        probs = X73.load_check(Path(pin_dir), files, run=run, py=py, cpus=cpus, log=log)
        if probs:
            raise CrossRefused(EXIT_HOLD, _load_hold(shas, probs))
        env = X73._pin_env(Path(pin_dir), cpu=device == "cpu")
        env.setdefault("TORCHINDUCTOR_CACHE_DIR", str(work / "inductor_cache"))
        say(f"[x75 cross] {shas['cross']}{' REHEARSAL' if shas['rehearsal'] else ''} (REPORTED, decides nothing): "
            f"{len(cells)} cells x {shas['pairs']} pairs on {device}; family {shas['family']}, request "
            f"{shas['request']}; ledger {root}; play pin {PLAY_PIN[:8]} at {pin_dir}; {len(files)} files load at the "
            f"pin; TORCHINDUCTOR_CACHE_DIR {env['TORCHINDUCTOR_CACHE_DIR']}")
        with open(log, "a", encoding="utf-8") as lf:
            reg = run([py, "-m", "main.eval_ledger", "family-register", "--root", str(root), "--id", shas["family"],
                       "--decision-kind", "ab_verdict", "--rule", family_rule(shas),
                       "--protocol", PROTOCOL, "--commit", PLAY_PIN],
                      cwd=str(pin_dir), env=env, stdout=lf, stderr=subprocess.STDOUT)
        if reg.returncode != 0:
            raise CrossRefused(EXIT_REFUSED, f"family-register exited {reg.returncode} (see {log})")
        venue_check(shas, device, root)
        argv = X73.venue_argv(play_argv(py, work, shas, device, root), device, cpus)
        say("[x75 cross] play: " + " ".join(argv))
        with open(log, "a", encoding="utf-8") as lf:
            played = run(argv, cwd=str(pin_dir), env=env, stdout=lf, stderr=subprocess.STDOUT)
        if played.returncode != 0 and not accept_incomplete:
            short = unplayed(shas, request_rows(root, shas["family"], shas["request"]))
            if short:
                X73.note_hold(work, short, f"play-many exited {played.returncode}", X73.utc())
            raise CrossRefused(EXIT_PLAY, f"play-many exited {played.returncode} (see {log}); re-run to resume")
        if played.returncode != 0:
            say(f"[x75 cross] play-many exited {played.returncode} again (see {log}); --accept-incomplete: reading "
                f"the cross as it stands")
        rec = read(work, root, accept_incomplete=accept_incomplete)
    except CrossRefused as exc:
        say(f"[x75 cross] {'HOLD' if exc.code == EXIT_HOLD else 'REFUSED'} (exit {exc.code}): {exc}")
        return exc.code
    return _report(rec, say)


def _report(rec: Mapping[str, Any], say: Callable[[str], None] = print) -> int:
    say(f"[x75 cross] {rec['cross']} (REPORTED, decides nothing): {rec['outcome']}; {rec['n_cells_read']} cell(s) "
        f"read, {rec['games']} games" + "".join(f"\n  - {r}" for r in rec["inconclusive"]))
    if rec["read"]:
        lo, hi = rec["interval90_pp"]
        say(f"[x75 cross] D = {rec['delta_hat_pp']:+.2f} pp, 90 % interval [{lo:+.2f}, {hi:+.2f}] (X70's rect_stat, "
            f"{rec['shape'][0]} x {rec['shape'][1]} at {rec['pairs']} pairs a cell): {SP.WHAT[rec['row_group']]} "
            f"over {SP.WHAT[rec['col_group']]}; no class")
    return EXIT_INCONCLUSIVE if rec["inconclusive"] else EXIT_OK


def load_check_cli(pin_dir: Path, kinds: Sequence[str], archive: Optional[Path] = None, *,
                   run: Callable[..., Any] = subprocess.run, say: Callable[[str], None] = print) -> int:
    """The load step alone, a cross at a time (each on its own six files): exit 0 when every named cross's files
    load at the pin, 5 when one does not (the line names which crosses are dropped), 3 when a file does not verify."""
    probs = X73._pin_problems(pin_dir, run)
    if probs:
        raise CrossRefused(EXIT_HOLD, "; ".join(probs))
    code = EXIT_OK
    for kind in kinds:
        cells, shas = _plan(kind, archive, None)
        files = sorted({f for c in cells for f in c})
        probs = X73.load_check(pin_dir, files, run=run)
        if probs:
            say(f"LOAD-HOLD {shas['cross']}: {_load_hold(shas, probs)}")
            code = EXIT_HOLD
        else:
            say(f"LOAD-OK {shas['cross']}: {len(files)} file(s) load in the play tool at the pin {PLAY_PIN[:8]}: "
                + ", ".join(files))
    return code


def main(argv: Optional[Sequence[str]] = None) -> int:
    kinds = sorted(SP.x75_crosses())
    ap = argparse.ArgumentParser(prog="python -m main.x75.cross", description=(__doc__ or "").split("\n\n")[0])
    sub = ap.add_subparsers(dest="cmd", required=True)

    def common(p: argparse.ArgumentParser, planned: bool) -> None:
        p.add_argument("--work-dir", required=True, help="this ONE cross's directory (plan, log, read)")
        p.add_argument("--ledger-root", default=None, help="default: the run archive's _ledger")
        if planned:
            p.add_argument("--cross", required=True, choices=kinds, help="which of §9's three end crosses")
            p.add_argument("--archive", default=None, help="default: the gen3ai archive ($GEN3AI_ARCHIVE_DIR)")
            p.add_argument("--rehearsal-pairs", type=int, default=None, help="a tool-path rehearsal, never a look")

    common(sub.add_parser("plan", help="verify the cross's six files; write cells_plan.json and shas.json"), True)
    v = sub.add_parser("venue-check", help="exit 7 if the request already holds rows of another venue / pin / seed")
    common(v, False)
    v.add_argument("--device", required=True, choices=sorted(VENUES))
    accept = ("read a cross whose planned batches are not all recorded as it stands (INCONCLUSIVE, the look spent); "
              "taken only after a drive in this work dir ended on a missing batch")
    rd = sub.add_parser("read", help="re-derive the read from the ledger (no game)")
    common(rd, False)
    rd.add_argument("--accept-incomplete", action="store_true", help=accept)
    d = sub.add_parser("drive", help="plan, load at the pin, register, check the venue, play or resume, read ONCE")
    common(d, True)
    d.add_argument("--accept-incomplete", action="store_true", help=accept)
    d.add_argument("--pin-dir", required=True, help="a checkout at the play pin with clean src/ and data/")
    d.add_argument("--device", required=True, choices=sorted(VENUES))
    lc = sub.add_parser("load-check", help="the load step alone: each named cross's six files load in the play tool "
                                           "at the pin; exit 5 = a HOLD of the crosses named in its lines")
    lc.add_argument("--pin-dir", required=True, help="a checkout at the play pin with clean src/ and data/")
    lc.add_argument("--cross", action="append", default=None, choices=kinds, help="repeatable; default: all three")
    lc.add_argument("--archive", default=None, help="default: the gen3ai archive ($GEN3AI_ARCHIVE_DIR)")
    a = ap.parse_args(argv)

    def opt(name: str) -> Optional[Path]:
        return Path(getattr(a, name)) if getattr(a, name, None) else None

    try:
        if a.cmd == "load-check":
            picked = [k for k, _r, _c in SP.KINDS if not a.cross or k in a.cross]
            return load_check_cli(Path(a.pin_dir), picked, opt("archive"))
        work = Path(a.work_dir)
        if a.cmd == "drive":
            return drive(a.cross, Path(a.pin_dir), work, a.device, ledger_root=opt("ledger_root"),
                         archive=opt("archive"), rehearsal_pairs=a.rehearsal_pairs,
                         accept_incomplete=a.accept_incomplete)
        if a.cmd == "plan":
            cells, shas = _plan(a.cross, opt("archive"), a.rehearsal_pairs)
            XC.write_plan(work, cells, shas)
            print(f"{len(cells)} cells planned in {work} x {shas['pairs']} pairs: {shas['cross']} "
                  f"({work / 'cells_plan.json'})")
            return EXIT_OK
        root = _ledger_root(opt("ledger_root"))
        if a.cmd == "venue-check":
            venue_check(_shas(work), a.device, root)
            print(f"venue OK: nothing recorded for this request off '{a.device}'")
            return EXIT_OK
        return _report(read(work, root, accept_incomplete=a.accept_incomplete))
    except CrossRefused as exc:
        print(f"REFUSED (exit {exc.code}): {exc}", file=sys.stderr)
        return exc.code


if __name__ == "__main__":
    sys.exit(main())
