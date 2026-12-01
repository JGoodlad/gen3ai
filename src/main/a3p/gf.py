"""X35-A3′'s GUARD, G-F (the A3 PREREG's §15.5): its cells file, its load step, its driver and its reader.

Rows = the three A3′ finals ``rb_x35_a3p_s3501..s3503`` (:func:`main.a3p.units.forks`: each judged by its own
record), columns = the eight banked C0 finals ``rb_x35_c0_s3501..s3508`` (:func:`main.x72.finals.load_c0`: each at
its registered sha256, the first three also the registered list's), every row against every column: **24 cells x
1,000 mirrored pairs** (48,000 games). The cells file is ``<work dir>/cells_plan.json`` (``main.h2h play-many
--cells``' list, rows outer) with ``shas.json`` beside it.

**Protocol: X70's cross, unchanged** (:func:`play_argv`): ``main.h2h play-many`` at the PLAY PIN
(:data:`PLAY_PIN`, ``333a73dd``: it loads both a ``9e97cad5`` final and a ``f4b25238`` one, §15.5), both sides
greedy, batches of 500 pairs, schedule seed 0, the players' eval team builder (no panel), ``--oracle-reveal-mode
off``, purpose ``ab``, label ``x35_a3p``. The family ``x35_a3p_gf_h2h`` and the request ``x35_a3p_forks_vs_c0`` are
this tool's names (§15.5 names neither; A3's own were ``x35_a3_gf_h2h`` / ``x35_a3_forks_vs_c0``). The games and
the family registration run from the play-pin checkout on ITS code (``cwd`` and ``PYTHONPATH``); the plan and the
read run on this checkout's, through ``main.h2h.cross.look_cells`` / ``matrix_from_cells``. A cell's score is the
ledger cell's (wins + half the draws over the games), in pp, from the A3′ fork's side. The venue wrappers, the
venue / pin / seed check of the rows and the plan files are :mod:`main.x72.cross`'s (the same pin and protocol).

**The load step** (:func:`load_check`): before a family is registered or a game played, every planned file is
loaded by the play tool's own loader at the pin, on the CPU (:mod:`main.x73.cross`'s snippet). A file the pin
cannot load is a HOLD (exit 5), nothing played. ``load-check`` runs it alone on the forks named, so the first A3′
final can be tried hours before the cross (§15.11 leaves "``333a73dd`` loads an A3′ final" UNVERIFIED).

**The read** (:func:`read`) writes ``<work dir>/gf.json`` ALWAYS, ``cells.json`` and ``read.json``. ``gf.json`` is
the verdict's second input (``python -m main.a3p.decide <eprime.json> <gf.json>``):

* every cell present, ``OK``, holding EXACTLY 1,000 completed pairs and no voided pair: ``h_pp`` is the 3 x 8 and
  ``stat`` is the rule's own ``guard_f`` on it (FAIL / HOLDS at 95 %, D and the 90 % interval), RUN from the rule
  file; exit 0;
* otherwise ``INCONCLUSIVE`` (exit 6): ``h_pp`` is ``[]`` and ``inconclusive`` lists every reason (a missing cell,
  a non-OK cell, a duplicate, fewer OR more than 1,000 pairs, a row with a voided pair or an aborted game). The
  rule answers a missing G-F with ``INCONCLUSIVE``.

**Why exactly 1,000 is §15.6's row (PREREG §16, Amendment 2, item 1).** The play tool at the pin never voids a
pair: a 250-turn game is a DRAW, and a batch with a game missing is an error that records nothing and is replayed
whole at the same seed (executed 2026-12-01). So a cell holds 0, 500 or 1,000 completed pairs, and "missing" or
"> 25 % unfinished" is exactly "not 1,000". A row that carries a voided pair cannot come from the registered tool:
G-F is ``INCONCLUSIVE`` (:func:`voided_cells`), never read on its completed pairs.

**A cell with a batch still to play is a HOLD, not a read** (:func:`unplayed`). While a planned
cell's rows hold fewer pairs than planned and no read exists, :func:`read` writes NOTHING but ``incomplete_hold.json``
and raises exit 5: the look is not spent, and a re-run of ``drive`` plays the missing batches (``main.h2h`` skips the
recorded ones) and then reads. ``--accept-incomplete`` (``drive`` and ``read``) reads the cross as it stands,
``INCONCLUSIVE`` by §15.6's "a cell missing": it is taken ONLY in a work dir whose earlier ``drive`` already ended
on missing batches (``incomplete_hold.json`` exists; exit 2 otherwise), and ``drive`` still plays first, so a read
with a missing cell is written only after a re-run could not complete it. Never a silent read.

**REFUSED, nothing read, nothing written (exit 7; a HOLD, the look is not spent):** the request's rows name more
than one device / backend (one venue for the whole cross, §15.5), a commit other than the play pin, or a schedule
seed other than 0; or the request holds no row at all.

**One look.** :func:`drive` resumes an interrupted play (``main.h2h`` skips the recorded batches) and then reads
ONCE: a work dir that holds ``read.json`` is finished, and a second ``drive`` on it exits 5. A plan that no longer
matches its ``shas.json`` (a file moved) exits 5 too.

    python -m main.a3p.gf plan --work-dir W                          # the cells file only, nothing played
    python -m main.a3p.gf load-check --pin-dir <checkout at the play pin> [--seed 3501 ...]
    python -m main.a3p.gf drive --pin-dir <checkout at the play pin> --work-dir W --device cuda [--accept-incomplete]
    python -m main.a3p.gf venue-check --work-dir W --device cuda
    python -m main.a3p.gf read --work-dir W                          # re-derive the read from the ledger (no game)

``drive``'s exit codes are X70's driver's: 0 read, 2 usage, 3 the plan or the family registration refused, 4 play
failed (re-run to resume), 5 HOLD (the pin checkout does not verify; a file does not load at the pin; the work dir
is finished or another cross's; a planned batch has no row: re-run to resume), 6 INCONCLUSIVE, 7 REFUSED rows
(above). On ``cuda`` the caller holds the GPU lease
(its token in the environment): the play runs under ``scripts/ops/gpu_lock.sh`` and ``mem_cap.sh 32`` with NO run
bound (the first batch compiles the eval graphs cold) and a ``TORCHINDUCTOR_CACHE_DIR`` of its own (the caller's,
else ``<work dir>/inductor_cache``). On ``cpu`` at nice 19 on the agent cores under ``mem_cap.sh 24`` with three
threads, as X70's.

``--rehearsal-pairs N`` is a REHEARSAL of the tool path (a CPU check with a tiny count): family
``x35_a3p_rehearsal_h2h``, its own request, and ``h_pp`` is ALWAYS ``[]`` (the matrix goes to ``rehearsal_h_pp``,
with no statistic), so no rehearsal can be handed to the rule as G-F.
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
from main.a3p import units as U
from main.x72 import cross as XC
from main.x72 import finals as XF
from main.x73 import cross as X73

#: the pin the cross is played at [§15.5]: X70's and CE-3d's play pin
PLAY_PIN = "333a73ddda7829b9ccdf9e17ef04624eb40edeba"
PAIRS = 1000          # [§15.5; a3p_rule.GF_PAIRS]
BATCH_PAIRS = 500
SCHEDULE_SEED = 0
PROTOCOL = "gen3_eval_protocol_v1_h2h"
CROSS = "x35_a3p_gf"
FAMILY = "x35_a3p_gf_h2h"
REQUEST = "x35_a3p_forks_vs_c0"
LABEL = "x35_a3p"
FAMILY_RULE = (f"{U.PREREG} §15.5, §15.6: G-F, the three A3′ finals x the eight C0 finals, 24 cells x 1,000 "
               f"mirrored pairs, one look; a3prime/a3p_rule.py decide")
REHEARSAL_FAMILY = "x35_a3p_rehearsal_h2h"
REHEARSAL_REQUEST = "x35_a3p_rehearsal_gf"
REHEARSAL_RULE = "a rehearsal of main.a3p.gf's tool path: no registered read, no class"
VENUES = XC.VENUES
CrossRefused = XC.CrossRefused
EXIT_OK, EXIT_USAGE, EXIT_REFUSED, EXIT_PLAY, EXIT_HOLD, EXIT_INCONCLUSIVE, EXIT_ROWS = 0, 2, 3, 4, 5, 6, 7
#: written in the work dir each time a drive or a read ends on a planned batch with no row (module docstring)
HOLD_FILE = "incomplete_hold.json"


# ------------------------------------------------------------------------------------------------------- the plan
def plan(*, models_dir: Optional[Path] = None, rehearsal_pairs: Optional[int] = None,
         seeds: Optional[Sequence[int]] = None) -> Tuple[List[List[str]], Dict[str, Any]]:
    """``(cells, shas)``: ``cells`` is ``main.h2h play-many --cells``' list (rows outer), ``shas`` names the cross
    for the reader. A file that does not verify is :class:`main.a3p.units.UnitsError`. ``seeds`` narrows the rows
    (the load step only: a plan of fewer than three rows is never a registered cross)."""
    reh = rehearsal_pairs is not None
    pairs = PAIRS if rehearsal_pairs is None else int(rehearsal_pairs)
    if reh and not 0 < pairs < PAIRS:
        raise U.UnitsError(f"--rehearsal-pairs {rehearsal_pairs!r} is not in 1..{PAIRS - 1}")
    doc = U.registered()
    rows = U.load([(U.SIDES[0], s) for s in (seeds or U.SEEDS)], models_dir=models_dir, doc=doc)
    try:
        cols = XF.load_c0(models_dir=U.models(models_dir))
    except XF.FinalsError as exc:
        raise U.UnitsError(str(exc)) from exc
    listed = [e["sha256"] for e in doc["control_finals"]]
    if [c.sha256 for c in cols[:len(listed)]] != listed:
        raise U.UnitsError("the first three C0 columns are not the registered list's control finals (sha256)")
    shas = [f.sha256 for f in (*rows, *cols)]
    if len(set(shas)) != len(shas):
        raise U.UnitsError(f"the cross names the same file twice (sha256 {sorted(shas)}): three A3′ finals and "
                           f"eight C0 finals are registered")
    out = {"cross": CROSS, "pairs": pairs, "batch_pairs": min(BATCH_PAIRS, pairs),
           "family": REHEARSAL_FAMILY if reh else FAMILY, "request": REHEARSAL_REQUEST if reh else REQUEST,
           "rehearsal": reh, "play_pin": PLAY_PIN,
           "rows": [f.sha256 for f in rows], "cols": [f.sha256 for f in cols],
           "row_seeds": [f.seed for f in rows], "col_seeds": [f.seed for f in cols],
           "row_runs": [f.run for f in rows], "col_runs": [f.run for f in cols],
           "row_files": [f.path for f in rows], "col_files": [f.path for f in cols],
           "row_steps": [f.step for f in rows], "col_steps": [f.step for f in cols]}
    return [[r.path, c.path] for r in rows for c in cols], out


def family_rule(shas: Mapping[str, Any]) -> str:
    """The rule text the cross's family is registered with."""
    return REHEARSAL_RULE if shas["rehearsal"] else FAMILY_RULE


def _shas(work: Path) -> Dict[str, Any]:
    p = work / "shas.json"
    if not p.is_file():
        raise CrossRefused(EXIT_USAGE, f"{p}: no plan in this work dir (python -m main.a3p.gf plan)")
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
    name="main.a3p.gf.rows", purposes=frozenset({"ab"}),
    regime=L.RegimeFilter(protocol="gen3_eval_protocol_v1_h2h", play="greedy", opponent_play="greedy", mirrored=True),
    requests="family", selection="include", flags_ok=frozenset(), inference="across_runs",
    decision_kind="ab_verdict")


def request_rows(root: Path, family: str, request_id: str) -> List[Mapping[str, Any]]:
    rows = L.read(ROWS_READ, root=root, family=family).rows
    return [r for r in rows if (r.get("request") or {}).get("id") == request_id]


def venue_check(shas: Mapping[str, Any], device: str, root: Path) -> None:
    """Before playing or resuming: the request's recorded rows, if any, are one registered cross played on
    ``device`` (one venue for the whole cross, §15.5)."""
    rows = request_rows(root, shas["family"], shas["request"])
    probs = XC.row_problems(rows)
    other = {k: n for k, n in XC.venues(rows).items() if k[0].split(":")[0] != device}
    if other:
        where = ", ".join(f"{d}/{b} x{n} rows" for (d, b), n in sorted(other.items()))
        probs.append(f"request {shas['request']} already holds rows played on {where}; it is finished on that "
                     f"device, never on '{device}' (one venue for the whole cross)")
    if probs:
        raise CrossRefused(EXIT_ROWS, "; ".join(probs))


# ------------------------------------------------------------------------------------- what a re-run can still play
def unplayed(shas: Mapping[str, Any], rows: Sequence[Mapping[str, Any]]) -> List[str]:
    """Each planned cell whose recorded rows hold fewer pairs (completed + voided) than planned: a batch that was
    never recorded, which a re-run of ``drive`` plays (``[]`` = every planned batch has its row)."""
    got: Dict[Tuple[Any, Any], int] = {}
    for r in rows:
        k = ((r.get("player") or {}).get("sha256"), (r.get("opponent") or {}).get("sha256"))
        pr = r.get("pairs") or {}
        got[k] = got.get(k, 0) + int(pr.get("n_pairs") or 0) + int(pr.get("voided") or 0)
    pairs = int(shas["pairs"])
    return [f"{rr} vs {cr}: {got.get((r, c), 0)} of {pairs} planned pairs hold a row"
            for r, rr in zip(shas["rows"], shas["row_runs"]) for c, cr in zip(shas["cols"], shas["col_runs"])
            if got.get((r, c), 0) < pairs]


def voided_cells(rows: Sequence[Mapping[str, Any]]) -> List[str]:
    """An INCONCLUSIVE reason for each cell with a voided pair or an aborted game on record. The play tool at the
    pin writes neither (module docstring), so such a row is not the registered cross's and is never read on its
    completed pairs (PREREG §16, Amendment 2, item 1)."""
    acc: Dict[Tuple[str, str], List[int]] = {}
    for r in rows:
        nv = int((r.get("pairs") or {}).get("voided") or 0)
        na = int((r.get("counts") or {}).get("aborted") or 0)
        if nv or na:
            a = acc.setdefault((str(r["player"]["id"]), str(r["opponent"]["id"])), [0, 0])
            a[0], a[1] = a[0] + nv, a[1] + na
    return [f"cell {p} vs {o}: {nv} voided pair(s) and {na} aborted game(s) on record; the play tool at the pin "
            f"writes none, so the cell is not read (PREREG §16 item 1)" for (p, o), (nv, na) in sorted(acc.items())]


def _note_hold(work: Path, short: Sequence[str], why: str, when: str) -> None:
    p = work / HOLD_FILE
    holds: List[Dict[str, Any]] = json.loads(p.read_text()) if p.is_file() else []
    holds.append({"at": when, "why": why, "unplayed": list(short)})
    p.write_text(json.dumps(holds, indent=1))


def _accept_problem(work: Path) -> Optional[str]:
    """Why ``--accept-incomplete`` is not taken in ``work`` (None when it is)."""
    if (work / HOLD_FILE).is_file():
        return None
    return (f"--accept-incomplete is taken only after a `drive` in this work dir ended on a planned batch with no "
            f"row ({work / HOLD_FILE} does not exist): run `drive` without it first")


def _utc(now: Optional[_dt.datetime]) -> str:
    return (now or _dt.datetime.now(_dt.timezone.utc)).isoformat(timespec="seconds")


# ------------------------------------------------------------------------------------------------------ the read
def read(work: Path, root: Path, *, accept_incomplete: bool = False,
         now: Optional[_dt.datetime] = None) -> Dict[str, Any]:
    """Read the planned cross from the ledger and write ``cells.json``, ``gf.json``, ``read.json`` (module
    docstring). Returns the read record; :class:`CrossRefused` (exit 7) when the rows are not one registered
    cross, and (exit 5, only ``incomplete_hold.json`` written) while a planned batch has no row, no read exists
    and ``accept_incomplete`` is off."""
    import main.h2h.cross as X

    shas = _shas(work)
    pairs, reh = int(shas["pairs"]), bool(shas["rehearsal"])
    if not reh and ((pairs, shas["family"], shas["request"]) != (PAIRS, FAMILY, REQUEST)
                    or len(shas["rows"]) != len(U.SEEDS) or len(shas["cols"]) != len(XF.C0)):
        raise CrossRefused(EXIT_REFUSED, f"{work / 'shas.json'} is not the registered cross {CROSS} (pairs, family, "
                                         f"request: {(PAIRS, FAMILY, REQUEST)}; {len(U.SEEDS)} x {len(XF.C0)})")
    rows = request_rows(root, shas["family"], shas["request"])
    if not rows:
        raise CrossRefused(EXIT_ROWS, f"request {shas['request']} holds no row under {root}: nothing was played, so "
                                      f"there is nothing to read (the look is not spent)")
    probs = XC.row_problems(rows)
    if probs:
        raise CrossRefused(EXIT_ROWS, "; ".join(probs) + " (nothing was read)")
    when = _utc(now)
    short = unplayed(shas, rows)
    if short and not (work / "read.json").is_file():
        if not accept_incomplete:
            _note_hold(work, short, "a read was asked for", when)
            named = "; ".join(short[:3]) + (" ..." if len(short) > 3 else "")
            raise CrossRefused(EXIT_HOLD, f"{len(short)} planned cell(s) have a batch with no row ({named}): nothing "
                                          f"was read and the look is not spent. Re-run `drive` to play them "
                                          f"(recorded batches are skipped); only if a re-run still cannot, "
                                          f"`--accept-incomplete` reads the cross as it stands (INCONCLUSIVE)")
        prob = _accept_problem(work)
        if prob:
            raise CrossRefused(EXIT_USAGE, prob)
    cells = X.look_cells(root, shas["family"], shas["request"], PROTOCOL)
    m = X.matrix_from_cells(cells, shas["rows"], shas["cols"], min_pairs=pairs)
    reasons = list(m.inconclusive)
    reasons += [f"cell {c['player']} vs {c['opponent']}: {c['n_pairs']} completed pairs > the registered {pairs}"
                for c in m.cells if c["n_pairs"] > pairs]
    reasons += voided_cells(rows)
    matrix = [list(r) for r in m.h] if m.h is not None and not reasons else []
    gf: Dict[str, Any] = {
        "cross": shas["cross"], "h_pp": [] if reh else matrix, "pairs": pairs, "rows": shas["row_runs"],
        "cols": shas["col_runs"], "row_seeds": shas["row_seeds"], "col_seeds": shas["col_seeds"],
        "row_sha256": shas["rows"], "col_sha256": shas["cols"], "row_steps": shas["row_steps"],
        "col_steps": shas["col_steps"], "inconclusive": reasons, "family": shas["family"],
        "request": shas["request"], "play_pin": PLAY_PIN, "rehearsal": reh, "rule": U.RULE_FILE, "stat": None,
        "played_on": [{"device": d, "backend": b, "rows": n} for (d, b), n in sorted(XC.venues(rows).items())]}
    if reh:
        gf["rehearsal_h_pp"] = matrix
    elif matrix:
        gf["stat"] = U.rule()["guard_f"](matrix)
    outcome = "INCONCLUSIVE" if reasons else ("REHEARSAL" if reh else "READ")
    rec = dict(gf, outcome=outcome, n_cells_read=len(cells), cells=list(m.cells), read_at=when,
               decide=f"python -m main.a3p.decide <eprime.json> {work / 'gf.json'} --out <verdict.json>")
    (work / "cells.json").write_text(json.dumps(list(m.cells), indent=1))
    (work / "gf.json").write_text(json.dumps(gf, indent=1))
    (work / "read.json").write_text(json.dumps(rec, indent=1))
    return rec


# ---------------------------------------------------------------------------------------------------- the driver
def play_argv(py: str, work: Path, shas: Mapping[str, Any], device: str, root: Path) -> List[str]:
    """``main.h2h play-many`` as registered (X70's protocol), without the venue's wrappers."""
    return [py, "-m", "main.h2h", "play-many", "--cells", str(work / "cells_plan.json"),
            "--pairs", str(shas["pairs"]), "--batch-pairs", str(shas["batch_pairs"]), "--seed", str(SCHEDULE_SEED),
            "--device", device, "--purpose", "ab", "--family", shas["family"], "--request", shas["request"],
            "--label", LABEL if not shas["rehearsal"] else "x35_a3p_rehearsal", "--oracle-reveal-mode", "off",
            "--out", str(root)]


def _pin_problems(pin_dir: Path, run: Callable[..., Any]) -> List[str]:
    head = run(["git", "-C", str(pin_dir), "rev-parse", "HEAD"], capture_output=True, text=True)
    if head.returncode != 0 or head.stdout.strip() != PLAY_PIN:
        return [f"{pin_dir} is at {head.stdout.strip() or 'no commit'}, not the play pin {PLAY_PIN}"]
    dirty = run(["git", "-C", str(pin_dir), "status", "--porcelain", "--untracked-files=no", "--", "src", "data"],
                capture_output=True, text=True)
    if dirty.returncode != 0 or dirty.stdout.strip():
        return [f"{pin_dir} has tracked changes under src/ or data/: {dirty.stdout.strip()[:200]!r}"]
    return []


def _pin_env(pin_dir: Path, cpu: bool) -> Dict[str, str]:
    env = dict(os.environ, PYTHONPATH=str(Path(pin_dir) / "src"), GEN3AI_SHARED_COMPILE_CACHE="0")
    if cpu:
        env["CUDA_VISIBLE_DEVICES"] = ""
    return env


def _agent_cpus(cpus: Optional[str]) -> str:
    if cpus is not None:
        return cpus
    from utils.core_split import agent_cpus

    return agent_cpus()


def load_check(pin_dir: Path, files: Sequence[str], *, run: Callable[..., Any] = subprocess.run,
               py: Optional[str] = None, cpus: Optional[str] = None, log: Optional[Path] = None) -> List[str]:
    """Why a file does NOT load in the play tool at the pin (``[]`` = every file loads): the pin's own resolver,
    record checks and strict loader, on the CPU, from the pin checkout. One problem line names the refusal."""
    py = py or os.environ.get("GEN3AI_PYTHON") or sys.executable
    argv = X73.load_argv(py, list(files), _agent_cpus(cpus))
    got = run(argv, cwd=str(pin_dir), env=_pin_env(Path(pin_dir), cpu=True), capture_output=True, text=True)
    out, err = str(getattr(got, "stdout", "") or ""), str(getattr(got, "stderr", "") or "")
    if log is not None:
        with open(log, "a", encoding="utf-8") as f:
            f.write(out + err)
    ok = {ln.split()[2] for ln in out.splitlines() if ln.startswith("LOAD-OK ") and len(ln.split()) >= 3}
    missing = [f for f in files if f not in ok]
    if got.returncode == 0 and not missing:
        return []
    tail = " | ".join(ln.strip() for ln in (err or out).strip().splitlines()[-3:])[:600]
    return [f"the play tool at the pin {PLAY_PIN[:8]} did not load {missing or list(files)} (exit {got.returncode}): "
            f"{tail}"]


def _plan(models_dir: Optional[Path], rehearsal_pairs: Optional[int],
          seeds: Optional[Sequence[int]] = None) -> Tuple[List[List[str]], Dict[str, Any]]:
    try:
        return plan(models_dir=models_dir, rehearsal_pairs=rehearsal_pairs, seeds=seeds)
    except U.UnitsError as exc:
        raise CrossRefused(EXIT_REFUSED, str(exc)) from exc


def drive(pin_dir: Path, work: Path, device: str, *, ledger_root: Optional[Path] = None,
          models_dir: Optional[Path] = None, rehearsal_pairs: Optional[int] = None, accept_incomplete: bool = False,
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
            raise CrossRefused(EXIT_HOLD, f"{work / 'read.json'} exists: G-F's ONE look is spent (no top-up, no "
                                          f"replay); `read` re-derives it from the ledger without a game")
        if accept_incomplete and _accept_problem(work):
            raise CrossRefused(EXIT_USAGE, str(_accept_problem(work)))
        probs = _pin_problems(Path(pin_dir), run)
        if probs:
            raise CrossRefused(EXIT_HOLD, "; ".join(probs))
        cells, shas = _plan(models_dir, rehearsal_pairs)
        XC.write_plan(work, cells, shas)
        root = _ledger_root(ledger_root)
        py = py or os.environ.get("GEN3AI_PYTHON") or sys.executable
        cpus = _agent_cpus(cpus)
        files = sorted({f for c in cells for f in c})
        probs = load_check(Path(pin_dir), files, run=run, py=py, cpus=cpus, log=log)
        if probs:
            raise CrossRefused(EXIT_HOLD, "; ".join(probs))
        env = _pin_env(Path(pin_dir), cpu=device == "cpu")
        env.setdefault("TORCHINDUCTOR_CACHE_DIR", str(work / "inductor_cache"))
        say(f"[a3p gf] {shas['cross']}{' REHEARSAL' if shas['rehearsal'] else ''}: {len(cells)} cells x "
            f"{shas['pairs']} pairs on {device}; family {shas['family']}, request {shas['request']}; ledger {root}; "
            f"play pin {PLAY_PIN[:8]} at {pin_dir}; {len(files)} files load at the pin; TORCHINDUCTOR_CACHE_DIR "
            f"{env['TORCHINDUCTOR_CACHE_DIR']}")
        with open(log, "a", encoding="utf-8") as lf:
            reg = run([py, "-m", "main.eval_ledger", "family-register", "--root", str(root), "--id", shas["family"],
                       "--decision-kind", "ab_verdict", "--rule", family_rule(shas),
                       "--protocol", PROTOCOL, "--commit", PLAY_PIN],
                      cwd=str(pin_dir), env=env, stdout=lf, stderr=subprocess.STDOUT)
        if reg.returncode != 0:
            raise CrossRefused(EXIT_REFUSED, f"family-register exited {reg.returncode} (see {log})")
        venue_check(shas, device, root)
        argv = XC.venue_argv(play_argv(py, work, shas, device, root), device, cpus)
        say("[a3p gf] play: " + " ".join(argv))
        with open(log, "a", encoding="utf-8") as lf:
            played = run(argv, cwd=str(pin_dir), env=env, stdout=lf, stderr=subprocess.STDOUT)
        if played.returncode != 0 and not accept_incomplete:
            short = unplayed(shas, request_rows(root, shas["family"], shas["request"]))
            if short:
                _note_hold(work, short, f"play-many exited {played.returncode}", _utc(None))
            raise CrossRefused(EXIT_PLAY, f"play-many exited {played.returncode} (see {log}); re-run to resume")
        if played.returncode != 0:
            say(f"[a3p gf] play-many exited {played.returncode} again (see {log}); --accept-incomplete: reading the "
                f"cross as it stands")
        rec = read(work, root, accept_incomplete=accept_incomplete)
    except CrossRefused as exc:
        say(f"[a3p gf] {'HOLD' if exc.code == EXIT_HOLD else 'REFUSED'} (exit {exc.code}): {exc}")
        return exc.code
    return _report(rec, say)


def _report(rec: Mapping[str, Any], say: Callable[[str], None] = print) -> int:
    say(f"[a3p gf] {rec['cross']}: {rec['outcome']}; {rec['n_cells_read']} cell(s) read"
        + "".join(f"\n  - {r}" for r in rec["inconclusive"]))
    st = rec.get("stat")
    if st:
        what = "FAILS" if st["fail"] else "HOLDS" if st["holds"] else "is within the band of -2.0 (near_boundary)"
        say(f"[a3p gf] D = {st['d_pp']:+.2f} pp, 95 % interval [{st['interval95_pp'][0]:+.2f}, "
            f"{st['interval95_pp'][1]:+.2f}], 90 % [{st['interval90_pp'][0]:+.2f}, {st['interval90_pp'][1]:+.2f}]: "
            f"G-F {what}")
    say("[a3p gf] a REHEARSAL: nothing to decide" if rec["rehearsal"] else f"[a3p gf] next: {rec['decide']}")
    return EXIT_INCONCLUSIVE if rec["inconclusive"] else EXIT_OK


def main(argv: Optional[Sequence[str]] = None) -> int:
    ap = argparse.ArgumentParser(prog="python -m main.a3p.gf", description=(__doc__ or "").split("\n\n")[0])
    sub = ap.add_subparsers(dest="cmd", required=True)

    def common(p: argparse.ArgumentParser, planned: bool) -> None:
        p.add_argument("--work-dir", required=True, help="this ONE cross's directory (plan, log, read)")
        p.add_argument("--ledger-root", default=None, help="default: the run archive's _ledger")
        if planned:
            p.add_argument("--models-dir", default=None, help="default: the run archive (models/)")
            p.add_argument("--rehearsal-pairs", type=int, default=None, help="a tool-path rehearsal, never a look")

    common(sub.add_parser("plan", help="verify the eleven finals; write cells_plan.json and shas.json"), True)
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
    lc = sub.add_parser("load-check", help="the load step alone: the named forks' finals and the eight C0 finals "
                                           "load in the play tool at the pin; exit 5 = a HOLD")
    lc.add_argument("--models-dir", default=None, help="default: the run archive (models/)")
    lc.add_argument("--pin-dir", required=True, help="a checkout at the play pin with clean src/ and data/")
    lc.add_argument("--seed", type=int, action="append", default=None, choices=U.SEEDS,
                    help="an A3′ fork (repeatable; default: all three)")
    a = ap.parse_args(argv)

    def opt(name: str) -> Optional[Path]:
        return Path(getattr(a, name)) if getattr(a, name, None) else None

    try:
        if a.cmd == "load-check":
            probs = _pin_problems(Path(a.pin_dir), subprocess.run)
            if probs:
                raise CrossRefused(EXIT_HOLD, "; ".join(probs))
            cells, _shas_doc = _plan(opt("models_dir"), None, sorted(set(a.seed)) if a.seed else None)
            files = sorted({f for c in cells for f in c})
            probs = load_check(Path(a.pin_dir), files)
            if probs:
                raise CrossRefused(EXIT_HOLD, "; ".join(probs))
            print(f"LOAD-OK: {len(files)} file(s) load in the play tool at the pin {PLAY_PIN[:8]}: "
                  + ", ".join(files))
            return EXIT_OK
        work = Path(a.work_dir)
        if a.cmd == "drive":
            return drive(Path(a.pin_dir), work, a.device, ledger_root=opt("ledger_root"),
                         models_dir=opt("models_dir"), rehearsal_pairs=a.rehearsal_pairs,
                         accept_incomplete=a.accept_incomplete)
        if a.cmd == "plan":
            cells, shas = _plan(opt("models_dir"), a.rehearsal_pairs)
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
