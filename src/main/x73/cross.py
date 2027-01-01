"""X73's CROSSES: plan, driver and reader of the PAIRED cross (PREREG §5.1), whose ``d.json`` is what ``x73_rule.py
decide`` reads, and of §5.3's REPORTED fork-against-parent cross (``--reported``, the last part of each section).

**The paired cross (DECIDES).** For each parent p (1..3, the registered order) the swap fork of p is the PLAYER and
the unchanged fork of p the opponent: **3 cells x 16,000 mirrored pairs**. Only the same-parent cells exist. Every
file is a RUN-DIR final taken through :func:`main.x73.forks.load_forks`: each parent re-hashed against its Segment B
marker, each fork judged by its own record (§9), and, for a registered cross, each fork's VOID-guard record
(:mod:`main.x73.guards`, ``<guards dir>/<run>.guards.json``) saying NO guard is VOID for the bytes the cross would
play. A cell is played only with both forks valid (§9): one refusal names every problem of every fork.

**Protocol: X70's deciding cross with the cell size a parameter** (:func:`play_argv`): ``main.h2h play-many`` at the
PLAY PIN (:data:`PLAY_PIN`, the training pin of all eight files), both sides greedy, batches of 500 pairs, schedule
seed 0, the players' eval team builder (no panel), ``--oracle-reveal-mode off``, purpose ``ab``, label
``x73_ent_stack``, family ``x73_swap_vs_ctl_h2h``, request ``x73_swap_vs_ctl``. The games and the family
registration run from the play-pin checkout on ITS code (``cwd`` and ``PYTHONPATH``); the plan and the read run on
this checkout's, through ``main.h2h.cross.look_cells`` / ``matrix_from_cells``. A cell's score is the ledger cell's
(wins + half the draws over the games), in pp, from the SWAP fork's side.

**The load step** (:func:`load_check`; PREREG §4.2 item 2): before a family is registered or a game played, every
planned file is loaded by the play tool's own loader at the pin, on the CPU. A file the pin cannot load is a HOLD
(exit 5), nothing played. ``load-check`` runs it alone on the forks that exist, so the first swap final can be tried
hours before the cross.

**The read** (:func:`read`) writes ``<work dir>/d.json`` ALWAYS, ``cells.json`` and ``read.json``. ``d.json`` is the
frozen rule's input: ``score_pp`` / ``pairs`` / ``ok``, one entry a parent in order.

* every cell present, ``OK``, holding EXACTLY 16,000 completed pairs and no voided pair: exit 0;
* otherwise ``INCONCLUSIVE`` (exit 6): ``inconclusive`` lists every reason (a missing cell, a non-OK cell, a
  duplicate, a cell outside the plan, fewer OR more than 16,000 pairs, a row with a voided pair or an aborted
  game), the cell's ``ok`` is false (every cell's, when the reason is not one cell's), and the frozen ``decide``
  answers ``INCONCLUSIVE``: no statistic is computed.

**A cell with a batch still to play is a HOLD, not a read** (:func:`unplayed`). §5.1 reads a cell "after the
driver's resume", and ``main.h2h play-many`` can exit 0 with a batch unrecorded (it drops a batch whose ledger claim
was voided while it played). So while a planned cell's rows hold fewer pairs than planned and no read exists,
:func:`read` writes NOTHING but ``incomplete_hold.json`` and raises exit 5: the look is not spent, and a re-run of
``drive`` plays the missing batches (``main.h2h`` skips the recorded ones) and then reads. ``--accept-incomplete``
(``drive`` and ``read``) reads the cross as it stands, ``INCONCLUSIVE`` by §5.1's "a cell missing": it is taken
ONLY in a work dir whose earlier ``drive`` already ended on missing batches (``incomplete_hold.json`` exists; exit 2
otherwise), and ``drive`` still plays first, so a read with a missing cell is written only after a re-run could
not complete it. Never a silent read. The reported cross and a rehearsal hold the same way.

**A row with a voided pair or an aborted game is never read on its completed pairs** (:func:`voids_on_record`).
The play tool at the pin writes neither: its ``src/main/h2h`` is the A3′ play pin's, where this was executed
(a batch with a game missing records nothing and is replayed whole; the A3 PREREG's §16.1). With batches of 500 a
cell so holds a multiple of 500 completed pairs, and a voided pair inside the plan already leaves the cell short
of 16,000. A voided row beside 16,000 completed pairs is not the registered tool's: the cell's ``ok`` is false, the
conservative reading (§5.1 names no such row).

**REFUSED, nothing read, nothing written (exit 7; a HOLD, the look is not spent):** the request's rows name more
than one device / backend (one venue a cross, X70 §14.2), a commit other than the play pin, or a schedule seed other
than 0; or the request holds no row at all.

**One look.** :func:`drive` resumes an interrupted play (``main.h2h`` skips the recorded batches) and then reads
ONCE: a work dir that holds ``read.json`` is finished, and a second ``drive`` on it exits 5. A work dir belongs to
one cross; a plan that no longer matches its ``shas.json`` (a file moved) exits 5 too.

    python -m main.x73.cross drive --pin-dir <checkout at the play pin> --work-dir W --guards-dir G --device cuda
    python -m main.x73.cross drive ... --accept-incomplete        # only after a drive here held on a missing batch
    python -m main.x73.cross plan --work-dir W --guards-dir G     # the two files only, nothing played
    python -m main.x73.cross load-check --pin-dir <checkout at the play pin> [--seed 7351 ...]
    python -m main.x73.cross venue-check --work-dir W --device cuda
    python -m main.x73.cross read --work-dir W                    # re-derive the read from the ledger (no game)

``drive``'s exit codes are X70's driver's: 0 read, 2 usage, 3 the plan or the family registration refused, 4 play
failed (re-run to resume), 5 HOLD (the pin checkout does not verify; a file does not load at the pin; the work dir
is finished or another cross's; the reported cross before the deciding one; a planned batch has no row: re-run to
resume), 6 INCONCLUSIVE, 7 REFUSED rows (above).
On ``cuda`` the caller holds the GPU lease (its token in the environment): the play runs under
``scripts/ops/gpu_lock.sh`` and ``mem_cap.sh 32`` with NO run bound (the first batch compiles the eval graphs cold;
BOUNDARY-1's 720 s bound killed exactly that, PREREG §5.2), and with a ``TORCHINDUCTOR_CACHE_DIR`` of its own
(the caller's, else ``<work dir>/inductor_cache``). On ``cpu`` at nice 19 on the agent cores under ``mem_cap.sh 24``
with three threads, as X70's.

``--rehearsal-pairs N`` is a REHEARSAL of the tool path (a CPU check with a tiny count): family
``x73_rehearsal_h2h``, its own request, no guard records needed, and ``d.json``'s three lists are ALWAYS empty (the
scores go to ``rehearsal_score_pp``), so no rehearsal can be handed to the rule as the cross.

**The REPORTED cross (PREREG §5.3; it decides nothing and carries no class).** Each fork against its OWN parent,
6 cells x 2,000 mirrored pairs, the same pin and protocol, family ``x73_fork_vs_parent_h2h``; the request
``x73_fork_vs_parent`` is this tool's name (the registration names the family only). Played after the deciding
cross: ``drive --reported`` HOLDs (exit 5) while the deciding request holds no row.

    python -m main.x73.cross drive --reported --pin-dir <checkout at the play pin> --work-dir W2 --guards-dir G --device cuda

Its read writes ``report.json`` (``"decides": "nothing"``): each fork's lead over its parent, and the second,
noisier estimate of D, the mean over parents of (swap fork vs parent) - (unchanged fork vs parent), with the
GAME-NOISE interval only (the frozen file's ``cell_var`` and ``Z90``). It writes ``cells.json`` and ``read.json``,
and NEVER a ``d.json``. The cell rule, the refusals, the hold on a batch with no row, the one look a work dir and
the exit codes are the paired cross's.
"""
from __future__ import annotations

import argparse
import datetime as _dt
import json
import math
import os
import subprocess
import sys
from pathlib import Path
from typing import Any, Callable, Dict, List, Mapping, Optional, Sequence, Tuple

from agents.training import eval_ledger as L
from main.x73 import forks as F
from main.x73 import guards as G
from utils.paths import repo_path

#: the pin the crosses are played at [PREREG §5.2]: the training pin of all eight files
PLAY_PIN = F.PIN
PAIRS = 16000          # [PREREG §5.1; x73_rule.PAIRS]
BATCH_PAIRS = 500
SCHEDULE_SEED = 0
PROTOCOL = "gen3_eval_protocol_v1_h2h"
FAMILY = "x73_swap_vs_ctl_h2h"
REQUEST = "x73_swap_vs_ctl"
LABEL = "x73_ent_stack"
FAMILY_RULE = (f"{F.PREREG} §5.1, §6: for each parent the swap fork x its own unchanged fork, 3 cells x 16,000 "
               f"mirrored pairs, one look; x73_rule.py decide")
#: §5.3's REPORTED cross: pairs a cell, its family [PREREG §5.3] and this tool's request name
REPORTED_PAIRS = 2000
REPORTED_FAMILY = "x73_fork_vs_parent_h2h"
REPORTED_REQUEST = "x73_fork_vs_parent"
REPORTED_RULE = (f"{F.PREREG} §5.3: REPORTED, decides nothing, no class: each fork x its own parent, 6 cells x 2,000 "
                 f"mirrored pairs, after the deciding cross; the game-noise interval only")
REHEARSAL_FAMILY = "x73_rehearsal_h2h"
REHEARSAL_RULE = "a rehearsal of main.x73.cross's tool path: no registered read, no class"
#: the mem_cap a venue's play declares (GB) and its extra play flags [X70's drive_cross.sh]
VENUES: Dict[str, Tuple[str, Tuple[str, ...]]] = {"cuda": ("32", ()), "cpu": ("24", ("--threads", "3",
                                                                                 "--torch-threads", "3"))}
EXIT_OK, EXIT_USAGE, EXIT_REFUSED, EXIT_PLAY, EXIT_HOLD, EXIT_INCONCLUSIVE, EXIT_ROWS = 0, 2, 3, 4, 5, 6, 7
#: written in the work dir each time a drive or a read ends on a planned batch with no row (module docstring)
HOLD_FILE = "incomplete_hold.json"
#: the load step, run at the play pin on ITS code: the play tool's own resolver, record checks and strict loader
LOAD_SNIPPET = """\
import sys
from main.h2h.arch import _load_host
from main.h2h.play import check_core_flags, check_team_source, resolve_player
for spec in sys.argv[1:]:
    ref = resolve_player(spec)
    check_core_flags(ref)
    check_team_source(ref)
    _load_host(ref)
    print("LOAD-OK", ref.sha256, ref.zip_path, flush=True)
"""
#: the load step's memory cap (GB) and short-lane bound (s): eight 37 MB finals loaded in ~5 s at 0.6 GB (measured)
LOAD_CAP = ("--max-s", "600", "12")


class CrossRefused(Exception):
    """A refusal with the driver's exit code."""

    def __init__(self, code: int, why: str):
        super().__init__(why)
        self.code = code


# ------------------------------------------------------------------------------------------------------- the plan
def guard_problems(fork: F.Fork, guards_dir: Path) -> List[str]:
    """Why ``fork``'s VOID-guard record does NOT clear the bytes the cross would play (``[]`` = it does)."""
    path = G.record_path(Path(guards_dir), fork.run)
    if not path.is_file():
        return [f"{fork.run}: no VOID-guard record {path} (python -m main.x73.guards fork --seed {fork.seed} "
                f"--out {path})"]
    try:
        rec = json.loads(path.read_text(encoding="utf-8"))
    except (OSError, ValueError) as exc:
        return [f"{path}: unreadable ({exc})"]
    want = {"schema": G.SCHEMA, "run": fork.run, "seed": fork.seed, "pin": F.PIN}
    off = {k: rec.get(k) for k, v in want.items() if rec.get(k) != v} if isinstance(rec, dict) else {"record": None}
    if off:
        return [f"{path}: names {off}, not {want}"]
    probs: List[str] = []
    if rec.get("void") is not False:
        bad = [g.get("guard") for g in rec.get("guards") or [] if isinstance(g, dict) and g.get("status") != G.PASS]
        probs.append(f"{fork.run}: its VOID-guard record is not clear (void {rec.get('void')!r}; {bad}): a VOID is a "
                     f"HOLD, PREREG §9")
    if rec.get("final_sha256") != fork.sha256:
        probs.append(f"{fork.run}: its VOID-guard record judged a final at sha256 "
                     f"{str(rec.get('final_sha256'))[:12]}, not the file now there ({fork.sha256[:12]})")
    return probs


def plan(*, reported: bool = False, models_dir: Optional[Path] = None, marker_dir: Optional[Path] = None,
         guards_dir: Optional[Path] = None,
         rehearsal_pairs: Optional[int] = None) -> Tuple[List[List[str]], Dict[str, Any]]:
    """``(cells, shas)``: ``cells`` is ``main.h2h play-many --cells``' list (parents outer; the reported cross:
    the swap fork's cell, then the unchanged fork's), ``shas`` names the cross for the reader. A parent or a fork
    that does not verify is :class:`main.x73.forks.ForksError`."""
    reh = rehearsal_pairs is not None
    full = REPORTED_PAIRS if reported else PAIRS
    pairs = full if rehearsal_pairs is None else int(rehearsal_pairs)
    if reh and not 0 < pairs < full:
        raise F.ForksError(f"--rehearsal-pairs {rehearsal_pairs!r} is not in 1..{full - 1}")
    if guards_dir is None and not reh:
        raise F.ForksError("a registered cross needs each fork's VOID-guard record: --guards-dir (PREREG §9: a cell "
                           "is played only with both forks valid)")
    parents, forks = F.load_forks(F.ORDER, models_dir=models_dir, marker_dir=marker_dir)
    shas = [x.sha256 for x in (*parents, *forks)]
    if len(set(shas)) != len(shas):
        raise F.ForksError(f"the cross names the same file twice (sha256 {sorted(shas)}): three parents and six "
                           f"distinct forks are registered")
    probs = [p for f in forks for p in guard_problems(f, Path(guards_dir))] if guards_dir is not None else []
    if probs:
        raise F.ForksError("; ".join(probs))
    by = {f.seed: f for f in forks}
    cells: List[Dict[str, Any]] = []
    for par in parents:
        swap, ctl = (by[s] for s in F.pair(par.index))
        sides: List[Tuple[F.Fork, Any]] = [(swap, par), (ctl, par)] if reported else [(swap, ctl)]
        for player, opp in sides:
            cells.append({"parent": par.run, "parent_index": par.index, "arm": player.arm,
                          "player_run": player.run, "player_seed": player.seed, "player_sha256": player.sha256,
                          "player_file": player.path, "player_step": player.step,
                          "opponent_run": opp.run, "opponent_sha256": opp.sha256, "opponent_file": opp.path,
                          "opponent_step": opp.step})
    tag = "fork_vs_parent" if reported else "swap_vs_ctl"
    doc = {"cross": f"x73_{tag}", "reported": reported, "pairs": pairs, "batch_pairs": min(BATCH_PAIRS, pairs),
           "family": REHEARSAL_FAMILY if reh else REPORTED_FAMILY if reported else FAMILY,
           "request": f"x73_rehearsal_{tag}" if reh else REPORTED_REQUEST if reported else REQUEST,
           "rehearsal": reh, "play_pin": PLAY_PIN, "cells": cells,
           "parents": [{"run": p.run, "tag": p.tag, "stop_step": p.stop_step, "target": p.target, "sha256": p.sha256,
                        "step": p.step} for p in parents],
           "guards_dir": str(guards_dir) if guards_dir is not None else None}
    return [[c["player_file"], c["opponent_file"]] for c in cells], doc


def family_rule(shas: Mapping[str, Any]) -> str:
    """The rule text the cross's family is registered with."""
    return REHEARSAL_RULE if shas["rehearsal"] else REPORTED_RULE if shas["reported"] else FAMILY_RULE


def _registered(shas: Mapping[str, Any]) -> Tuple[int, str, str]:
    """``(pairs, family, request)`` a plan must carry to be a REGISTERED cross (a rehearsal is none)."""
    return (REPORTED_PAIRS, REPORTED_FAMILY, REPORTED_REQUEST) if shas["reported"] else (PAIRS, FAMILY, REQUEST)


def write_plan(work: Path, cells: List[List[str]], shas: Dict[str, Any]) -> None:
    """Write ``cells_plan.json`` and ``shas.json``; a work dir that holds another cross's ``shas.json`` is a HOLD."""
    work.mkdir(parents=True, exist_ok=True)
    old = work / "shas.json"
    if old.is_file() and json.loads(old.read_text()) != shas:
        raise CrossRefused(EXIT_HOLD, f"{old} is another cross's plan (or a planned file moved): a work dir belongs "
                                      f"to ONE cross and nothing in it was overwritten")
    (work / "cells_plan.json").write_text(json.dumps(cells, indent=1))
    old.write_text(json.dumps(shas, indent=1))


def _shas(work: Path) -> Dict[str, Any]:
    p = work / "shas.json"
    if not p.is_file():
        raise CrossRefused(EXIT_USAGE, f"{p}: no plan in this work dir (python -m main.x73.cross plan)")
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
    name="main.x73.cross.rows", purposes=frozenset({"ab"}),
    regime=L.RegimeFilter(protocol="gen3_eval_protocol_v1_h2h", play="greedy", opponent_play="greedy", mirrored=True),
    requests="family", selection="include", flags_ok=frozenset(), inference="across_runs",
    decision_kind="ab_verdict")


def request_rows(root: Path, family: str, request_id: str) -> List[Mapping[str, Any]]:
    rows = L.read(ROWS_READ, root=root, family=family).rows
    return [r for r in rows if (r.get("request") or {}).get("id") == request_id]


def venues(rows: Sequence[Mapping[str, Any]]) -> Dict[Tuple[str, str], int]:
    """``{(device, backend): rows}`` (``cpu`` / ``eager`` on the agent cores, ``cuda`` / ``graph`` on the card)."""
    where: Dict[Tuple[str, str], int] = {}
    for r in rows:
        c = r.get("compute") or {}
        k = (str(c.get("device")), str(c.get("backend")))
        where[k] = where.get(k, 0) + 1
    return where


def _where(where: Mapping[Tuple[str, str], int]) -> str:
    return ", ".join(f"{d}/{b} x{n} rows" for (d, b), n in sorted(where.items()))


def row_problems(rows: Sequence[Mapping[str, Any]], schedule_seed: int = SCHEDULE_SEED,
                 play_pin: str = PLAY_PIN) -> List[str]:
    """Why the request's rows are NOT one registered cross (a refusal before any cell is pooled). ``schedule_seed``
    is the one seed the rows may carry: this cross's :data:`SCHEDULE_SEED`, or the seed a caller's registration
    plays on (``main.refcal.cross``); ``play_pin`` the one commit, likewise."""
    probs: List[str] = []
    where = venues(rows)
    if len(where) > 1:
        probs.append(f"the cross was played on more than one device/backend: {_where(where)} (one venue a cross)")
    commits = sorted({str(r.get("commit")) for r in rows} - {play_pin})
    if commits:
        probs.append(f"rows played at {commits}, not the play pin {play_pin[:8]}")
    seeds = sorted({str((r.get("seed") or {}).get("schedule_seed")) for r in rows} - {str(int(schedule_seed))})
    if seeds:
        probs.append(f"rows with schedule seed {seeds}, not {int(schedule_seed)}")
    return probs


def venue_check(shas: Mapping[str, Any], device: str, root: Path) -> None:
    """Before playing or resuming: the request's recorded rows, if any, are one registered cross played on
    ``device`` (a cross is finished on the device its first batch was played on)."""
    rows = request_rows(root, shas["family"], shas["request"])
    probs = row_problems(rows)
    other = {k: n for k, n in venues(rows).items() if k[0].split(":")[0] != device}
    if other:
        probs.append(f"request {shas['request']} already holds rows played on {_where(other)}; it is finished on "
                     f"that device, never on '{device}' (one venue a cross)")
    if probs:
        raise CrossRefused(EXIT_ROWS, "; ".join(probs))


def deciding_played(root: Path) -> bool:
    """The deciding cross's request holds a row (§5.3: the reported cross is played after it)."""
    try:
        return bool(request_rows(root, FAMILY, REQUEST))
    except L.ReaderDeclError:                      # the deciding family is not registered: it never started
        return False


# ------------------------------------------------------------------------------------- what a re-run can still play
# The one-look guard of a planned cross, shared with :mod:`main.a3p.gf` (the same driver shape at another pin):
# what the rows hold per cell, the hold file, and the terms ``--accept-incomplete`` is taken on.
def pairs_on_record(rows: Sequence[Mapping[str, Any]]) -> Dict[Tuple[Any, Any], int]:
    """``{(player sha256, opponent sha256): pairs}``: the pairs (completed + voided) each cell's rows hold, which
    is the batches that were recorded (a batch ``main.h2h`` skips on a re-run)."""
    got: Dict[Tuple[Any, Any], int] = {}
    for r in rows:
        k = ((r.get("player") or {}).get("sha256"), (r.get("opponent") or {}).get("sha256"))
        pr = r.get("pairs") or {}
        got[k] = got.get(k, 0) + int(pr.get("n_pairs") or 0) + int(pr.get("voided") or 0)
    return got


def voids_on_record(rows: Sequence[Mapping[str, Any]]) -> Dict[Tuple[Any, Any], Tuple[str, str, int, int]]:
    """``{(player sha256, opponent sha256): (player id, opponent id, voided pairs, aborted games)}`` for each cell
    whose rows carry a voided pair or an aborted game (``{}`` = none does)."""
    acc: Dict[Tuple[Any, Any], Tuple[str, str, int, int]] = {}
    for r in rows:
        nv = int((r.get("pairs") or {}).get("voided") or 0)
        na = int((r.get("counts") or {}).get("aborted") or 0)
        if nv or na:
            k = (r["player"].get("sha256"), r["opponent"].get("sha256"))
            old = acc.get(k, (str(r["player"]["id"]), str(r["opponent"]["id"]), 0, 0))
            acc[k] = (old[0], old[1], old[2] + nv, old[3] + na)
    return acc


def void_reason(void: Tuple[str, str, int, int], cite: str) -> str:
    """The INCONCLUSIVE reason of a cell with a voided pair or an aborted game on record."""
    p, o, nv, na = void
    return (f"cell {p} vs {o}: {nv} voided pair(s) and {na} aborted game(s) on record; the play tool at the pin "
            f"writes none, so the cell is not read ({cite})")


def unplayed(shas: Mapping[str, Any], rows: Sequence[Mapping[str, Any]]) -> List[str]:
    """Each planned cell whose recorded rows hold fewer pairs (completed + voided) than planned: a batch that was
    never recorded, which a re-run of ``drive`` plays (``[]`` = every planned batch has its row)."""
    got, pairs = pairs_on_record(rows), int(shas["pairs"])
    held = [(c, got.get((c["player_sha256"], c["opponent_sha256"]), 0)) for c in shas["cells"]]
    return [f"{c['player_run']} vs {c['opponent_run']}: {n} of {pairs} planned pairs hold a row"
            for c, n in held if n < pairs]


def utc(now: Optional[_dt.datetime] = None) -> str:
    return (now or _dt.datetime.now(_dt.timezone.utc)).isoformat(timespec="seconds")


def note_hold(work: Path, short: Sequence[str], why: str, when: str) -> None:
    """Append one entry to ``<work>/incomplete_hold.json``: a drive or a read ended on a batch with no row."""
    p = work / HOLD_FILE
    holds: List[Dict[str, Any]] = json.loads(p.read_text()) if p.is_file() else []
    holds.append({"at": when, "why": why, "unplayed": list(short)})
    p.write_text(json.dumps(holds, indent=1))


def accept_problem(work: Path) -> Optional[str]:
    """Why ``--accept-incomplete`` is not taken in ``work`` (None when it is)."""
    if (work / HOLD_FILE).is_file():
        return None
    return (f"--accept-incomplete is taken only after a `drive` in this work dir ended on a planned batch with no "
            f"row ({work / HOLD_FILE} does not exist): run `drive` without it first")


def incomplete_problem(work: Path, short: Sequence[str], accept_incomplete: bool,
                       when: str) -> Optional[Tuple[int, str]]:
    """The reader's one-look guard: ``(exit code, why)`` when ``short`` (:func:`unplayed`) forbids the read, None
    when it may be written. With no read in ``work`` yet, a batch with no row is a HOLD (exit 5; the hold file is
    appended, nothing else written) unless ``accept_incomplete``, which itself needs an earlier hold (exit 2). A
    work dir that holds ``read.json`` is re-derived as it is."""
    if not short or (work / "read.json").is_file():
        return None
    if accept_incomplete:
        prob = accept_problem(work)
        return (EXIT_USAGE, prob) if prob else None
    note_hold(work, short, "a read was asked for", when)
    named = "; ".join(short[:3]) + (" ..." if len(short) > 3 else "")
    return (EXIT_HOLD, f"{len(short)} planned cell(s) have a batch with no row ({named}): nothing was read and the "
                       f"look is not spent. Re-run `drive` to play them (recorded batches are skipped); only if a "
                       f"re-run still cannot, `--accept-incomplete` reads the cross as it stands (INCONCLUSIVE)")


# ------------------------------------------------------------------------------------------------------ the read
#: where the reading of a row with a voided pair or an aborted game is written down (module docstring)
VOID_CITE = "designs/tools/x73_tools.md: the conservative reading; PREREG §5.1 names no such row"


def _cell_reads(shas: Mapping[str, Any], cells: Sequence[Any],
                rows: Sequence[Mapping[str, Any]]) -> Tuple[List[Dict[str, Any]], List[str]]:
    """Each planned cell against the ledger's cells: ``(per cell {score_pp, n_pairs, ok, reasons, info}, the
    reasons that are not one cell's)``. The cell rule is ``main.h2h.cross.matrix_from_cells``' (missing, listed
    twice, non-OK, short), plus MORE than the registered pairs, plus a voided pair or an aborted game in the
    cell's ``rows``."""
    import main.h2h.cross as X

    pairs, voids = int(shas["pairs"]), voids_on_record(rows)
    planned = {(c["player_sha256"], c["opponent_sha256"]) for c in shas["cells"]}
    out: List[Dict[str, Any]] = []
    for c in shas["cells"]:
        key = (c["player_sha256"], c["opponent_sha256"])
        m = X.matrix_from_cells([x for x in cells if (x.player, x.opponent) == key], [key[0]], [key[1]],
                                min_pairs=pairs)
        info = dict(m.cells[0]) if m.cells else None
        reasons = list(m.inconclusive)
        if info is not None and info["n_pairs"] > pairs:
            reasons.append(f"cell {info['player']} vs {info['opponent']}: {info['n_pairs']} completed pairs > the "
                           f"registered {pairs}")
        if key in voids:
            reasons.append(void_reason(voids[key], VOID_CITE))
        score = info["score_pp"] if info is not None and math.isfinite(info["score_pp"]) else None
        out.append({"score_pp": score, "n_pairs": info["n_pairs"] if info is not None else 0,
                    "ok": not reasons and score is not None, "reasons": reasons, "info": info})
    extra = sorted({(x.player, x.opponent) for x in cells} - planned)
    return out, ([f"{len(extra)} cell(s) of the request outside the plan"] if extra else [])


def read(work: Path, root: Path, *, accept_incomplete: bool = False,
         now: Optional[_dt.datetime] = None) -> Dict[str, Any]:
    """Read the planned cross from the ledger and write ``cells.json``, ``d.json`` (the paired cross) or
    ``report.json`` (the reported one) and ``read.json`` (module docstring). Returns the read record;
    :class:`CrossRefused` (exit 7) when the rows are not one registered cross, and (exit 5, only
    ``incomplete_hold.json`` written) while a planned batch has no row, no read exists and ``accept_incomplete``
    is off."""
    import main.h2h.cross as X

    shas = _shas(work)
    pairs, reh = int(shas["pairs"]), bool(shas["rehearsal"])
    if not reh and (pairs, shas["family"], shas["request"]) != _registered(shas):
        raise CrossRefused(EXIT_REFUSED, f"{work / 'shas.json'} is not the registered cross {shas['cross']} "
                                         f"(pairs, family, request: {_registered(shas)})")
    rows = request_rows(root, shas["family"], shas["request"])
    if not rows:
        raise CrossRefused(EXIT_ROWS, f"request {shas['request']} holds no row under {root}: nothing was played, so "
                                      f"there is nothing to read (the look is not spent)")
    probs = row_problems(rows)
    if probs:
        raise CrossRefused(EXIT_ROWS, "; ".join(probs) + " (nothing was read)")
    when = utc(now)
    held = incomplete_problem(work, unplayed(shas, rows), accept_incomplete, when)
    if held:
        raise CrossRefused(*held)
    cells = X.look_cells(root, shas["family"], shas["request"], PROTOCOL)
    got, loose = _cell_reads(shas, cells, rows)
    reasons = [r for g in got for r in g["reasons"]] + loose
    infos = [g["info"] for g in got if g["info"] is not None]
    common = {"cross": shas["cross"], "pairs": pairs, "family": shas["family"], "request": shas["request"],
              "play_pin": PLAY_PIN, "rehearsal": reh, "inconclusive": reasons,
              "parents": [p["run"] for p in shas["parents"]], "planned": shas["cells"],
              "played_on": [{"device": d, "backend": b, "rows": n} for (d, b), n in sorted(venues(rows).items())]}
    (work / "cells.json").write_text(json.dumps(infos, indent=1))
    if shas["reported"]:
        return _read_reported(work, common, got, reasons, len(cells), infos, when)
    scores = [g["score_pp"] for g in got]
    done = [g["n_pairs"] for g in got]
    ok = [bool(g["ok"]) and not loose for g in got]
    d = dict(common, score_pp=[] if reh else scores, pairs=[] if reh else done, ok=[] if reh else ok,
             registered_pairs=pairs,
             swap_runs=[c["player_run"] for c in shas["cells"]], ctl_runs=[c["opponent_run"] for c in shas["cells"]],
             swap_sha256=[c["player_sha256"] for c in shas["cells"]],
             ctl_sha256=[c["opponent_sha256"] for c in shas["cells"]])
    if reh:
        d.update(rehearsal_score_pp=scores, rehearsal_pairs=done, rehearsal_ok=ok)
    outcome = "INCONCLUSIVE" if reasons else ("REHEARSAL" if reh else "READ")
    rec = dict(d, outcome=outcome, n_cells_read=len(cells), cells=infos, read_at=when,
               decide=f"python {F.RULE_FILE} decide {work / 'd.json'}")
    (work / "d.json").write_text(json.dumps(d, indent=1))
    (work / "read.json").write_text(json.dumps(rec, indent=1))
    return rec


def _read_reported(work: Path, common: Mapping[str, Any], got: Sequence[Mapping[str, Any]], reasons: List[str],
                   n_cells: int, infos: List[Dict[str, Any]], when: str) -> Dict[str, Any]:
    """§5.3's REPORT: each fork's lead over its parent and the second estimate of D with the game-noise interval
    only (the frozen file's ``cell_var`` and ``Z90``); no class, no reading, no ``d.json``."""
    reh, pairs, planned = bool(common["rehearsal"]), int(common["pairs"]), common["planned"]
    rep: Dict[str, Any] = dict(common, decides="nothing", read=not reasons and not reh)
    if not reasons:
        rule = F.rule()
        cv, z = rule["cell_var"](pairs), rule["Z90"]
        half = z * math.sqrt(cv)
        per = [{"parent": c["parent"], "arm": c["arm"], "fork": c["player_run"], "lead_pp": g["score_pp"] - 50.0,
                "lo_pp": g["score_pp"] - 50.0 - half, "hi_pp": g["score_pp"] - 50.0 + half}
               for c, g in zip(planned, got)]
        diffs = [per[2 * i]["lead_pp"] - per[2 * i + 1]["lead_pp"] for i in range(len(per) // 2)]
        d2 = math.fsum(diffs) / len(diffs)
        h2 = z * math.sqrt(2.0 * cv / len(diffs))
        stat = {"fork_vs_parent": per, "swap_minus_ctl_pp": diffs, "D2_pp": d2, "interval90_pp": [d2 - h2, d2 + h2],
                "half_pp": h2,
                "statistic": (f"D2 = the mean over parents of (swap fork vs parent) - (unchanged fork vs parent); "
                              f"GAME NOISE ONLY: z(0.95) sqrt(2 x cell_var / {len(diffs)}), cell_var = "
                              f"2500 / (2 x {pairs}) pp^2 ({F.RULE_FILE} cell_var, Z90)")}
        rep.update({"rehearsal_stat": stat} if reh else stat)
    outcome = "INCONCLUSIVE" if reasons else ("REHEARSAL" if reh else "REPORTED")
    rec = dict(rep, outcome=outcome, n_cells_read=n_cells, cells=infos, read_at=when)
    (work / "report.json").write_text(json.dumps(rep, indent=1))
    (work / "read.json").write_text(json.dumps(rec, indent=1))
    return rec


# ---------------------------------------------------------------------------------------------------- the driver
def play_argv(py: str, work: Path, shas: Mapping[str, Any], device: str, root: Path) -> List[str]:
    """``main.h2h play-many`` as registered (X70's protocol), without the venue's wrappers."""
    return [py, "-m", "main.h2h", "play-many", "--cells", str(work / "cells_plan.json"),
            "--pairs", str(shas["pairs"]), "--batch-pairs", str(shas["batch_pairs"]), "--seed", str(SCHEDULE_SEED),
            "--device", device, "--purpose", "ab", "--family", shas["family"], "--request", shas["request"],
            "--label", LABEL if not shas["rehearsal"] else "x73_rehearsal", "--oracle-reveal-mode", "off",
            "--out", str(root)]


def venue_argv(play: Sequence[str], device: str, cpus: str) -> List[str]:
    """The play under its venue's wrappers: the card through the GPU lock, the CPU at nice 19 on the agent cores.
    Neither carries a run bound: the first batch on the card compiles the eval graphs cold (PREREG §5.2)."""
    cap, extra = VENUES[device]
    ops = repo_path("scripts", "ops")
    capped = [str(ops / "mem_cap.sh"), cap, *play, *extra]
    if device == "cuda":
        return [str(ops / "gpu_lock.sh"), *capped]
    return ["nice", "-n", "19", "taskset", "-c", cpus, *capped]


def load_argv(py: str, files: Sequence[str], cpus: str) -> List[str]:
    """The load step: the play tool's loader on each file, on the CPU, niced on the agent cores, capped."""
    return ["nice", "-n", "19", "taskset", "-c", cpus, str(repo_path("scripts", "ops") / "mem_cap.sh"), *LOAD_CAP,
            py, "-c", LOAD_SNIPPET, *files]


def _pin_problems(pin_dir: Path, run: Callable[..., Any], play_pin: str = PLAY_PIN) -> List[str]:
    head = run(["git", "-C", str(pin_dir), "rev-parse", "HEAD"], capture_output=True, text=True)
    if head.returncode != 0 or head.stdout.strip() != play_pin:
        return [f"{pin_dir} is at {head.stdout.strip() or 'no commit'}, not the play pin {play_pin}"]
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
    record checks and strict loader, on the CPU, from the pin checkout. One problem line names the first refusal."""
    py = py or os.environ.get("GEN3AI_PYTHON") or sys.executable
    argv = load_argv(py, list(files), _agent_cpus(cpus))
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


def drive(pin_dir: Path, work: Path, device: str, *, reported: bool = False, ledger_root: Optional[Path] = None,
          models_dir: Optional[Path] = None, marker_dir: Optional[Path] = None, guards_dir: Optional[Path] = None,
          rehearsal_pairs: Optional[int] = None, accept_incomplete: bool = False,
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
        if accept_incomplete and accept_problem(work):
            raise CrossRefused(EXIT_USAGE, str(accept_problem(work)))
        probs = _pin_problems(Path(pin_dir), run)
        if probs:
            raise CrossRefused(EXIT_HOLD, "; ".join(probs))
        cells, shas = _plan(reported, models_dir, marker_dir, guards_dir, rehearsal_pairs)
        write_plan(work, cells, shas)
        root = _ledger_root(ledger_root)
        if reported and not shas["rehearsal"] and not deciding_played(root):
            raise CrossRefused(EXIT_HOLD, f"the reported cross is played AFTER the deciding one (PREREG §5.3): "
                                          f"request {REQUEST} holds no row under {root}")
        py = py or os.environ.get("GEN3AI_PYTHON") or sys.executable
        cpus = _agent_cpus(cpus)
        files = sorted({f for c in cells for f in c})
        probs = load_check(Path(pin_dir), files, run=run, py=py, cpus=cpus, log=log)
        if probs:
            raise CrossRefused(EXIT_HOLD, "; ".join(probs))
        env = _pin_env(Path(pin_dir), cpu=device == "cpu")
        env.setdefault("TORCHINDUCTOR_CACHE_DIR", str(work / "inductor_cache"))
        say(f"[x73 cross] {shas['cross']}: {len(cells)} cells x {shas['pairs']} pairs on {device}; family "
            f"{shas['family']}, request {shas['request']}; ledger {root}; play pin {PLAY_PIN[:8]} at {pin_dir}; "
            f"{len(files)} files load at the pin; TORCHINDUCTOR_CACHE_DIR {env['TORCHINDUCTOR_CACHE_DIR']}")
        with open(log, "a", encoding="utf-8") as lf:
            reg = run([py, "-m", "main.eval_ledger", "family-register", "--root", str(root), "--id", shas["family"],
                       "--decision-kind", "ab_verdict", "--rule", family_rule(shas),
                       "--protocol", PROTOCOL, "--commit", PLAY_PIN],
                      cwd=str(pin_dir), env=env, stdout=lf, stderr=subprocess.STDOUT)
        if reg.returncode != 0:
            raise CrossRefused(EXIT_REFUSED, f"family-register exited {reg.returncode} (see {log})")
        venue_check(shas, device, root)
        argv = venue_argv(play_argv(py, work, shas, device, root), device, cpus)
        say("[x73 cross] play: " + " ".join(argv))
        with open(log, "a", encoding="utf-8") as lf:
            played = run(argv, cwd=str(pin_dir), env=env, stdout=lf, stderr=subprocess.STDOUT)
        if played.returncode != 0 and not accept_incomplete:
            short = unplayed(shas, request_rows(root, shas["family"], shas["request"]))
            if short:
                note_hold(work, short, f"play-many exited {played.returncode}", utc())
            raise CrossRefused(EXIT_PLAY, f"play-many exited {played.returncode} (see {log}); re-run to resume")
        if played.returncode != 0:
            say(f"[x73 cross] play-many exited {played.returncode} again (see {log}); --accept-incomplete: reading "
                f"the cross as it stands")
        rec = read(work, root, accept_incomplete=accept_incomplete)
    except CrossRefused as exc:
        say(f"[x73 cross] {'HOLD' if exc.code == EXIT_HOLD else 'REFUSED'} (exit {exc.code}): {exc}")
        return exc.code
    return _report(rec, say)


def _plan(reported: bool, models_dir: Optional[Path], marker_dir: Optional[Path], guards_dir: Optional[Path],
          rehearsal_pairs: Optional[int]) -> Tuple[List[List[str]], Dict[str, Any]]:
    try:
        return plan(reported=reported, models_dir=models_dir, marker_dir=marker_dir, guards_dir=guards_dir,
                    rehearsal_pairs=rehearsal_pairs)
    except F.ForksError as exc:
        raise CrossRefused(EXIT_REFUSED, str(exc)) from exc


def _report(rec: Mapping[str, Any], say: Callable[[str], None] = print) -> int:
    what = f"{rec['cross']} (REPORTED, decides nothing)" if "decides" in rec else rec["cross"]
    say(f"[x73 cross] {what}: {rec['outcome']}; {rec['n_cells_read']} cell(s) read"
        + "".join(f"\n  - {r}" for r in rec["inconclusive"]))
    if "decides" not in rec:
        say(f"[x73 cross] next: {rec['decide']}")
    elif rec["read"]:
        lo, hi = rec["interval90_pp"]
        say(f"[x73 cross] D2 = {rec['D2_pp']:+.2f} pp, 90 % game-noise interval [{lo:+.2f}, {hi:+.2f}]; no class")
    return EXIT_INCONCLUSIVE if rec["inconclusive"] else EXIT_OK


def main(argv: Optional[Sequence[str]] = None) -> int:
    ap = argparse.ArgumentParser(prog="python -m main.x73.cross", description=(__doc__ or "").split("\n\n")[0])
    sub = ap.add_subparsers(dest="cmd", required=True)

    def where(p: argparse.ArgumentParser) -> None:
        p.add_argument("--models-dir", default=None, help="default: the run archive (models/)")
        p.add_argument("--marker-dir", default=None, help=f"default: {F.MARKERS}")

    def common(p: argparse.ArgumentParser, planned: bool) -> None:
        p.add_argument("--work-dir", required=True, help="this ONE cross's directory (plan, log, read)")
        p.add_argument("--ledger-root", default=None, help="default: the run archive's _ledger")
        if planned:
            where(p)
            p.add_argument("--reported", action="store_true",
                           help="§5.3's REPORTED cross: each fork against its own parent, 2,000 pairs a cell")
            p.add_argument("--guards-dir", default=None,
                           help="where each fork's VOID-guard record <run>.guards.json is (required unless a rehearsal)")
            p.add_argument("--rehearsal-pairs", type=int, default=None, help="a tool-path rehearsal, never a look")

    common(sub.add_parser("plan", help="verify the parents, the forks and their guard records; write the plan"), True)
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
    lc = sub.add_parser("load-check", help="the load step alone: the named forks' finals (and their parents') load "
                                           "in the play tool at the pin; exit 5 = a HOLD")
    where(lc)
    lc.add_argument("--pin-dir", required=True, help="a checkout at the play pin with clean src/ and data/")
    lc.add_argument("--seed", type=int, action="append", default=None, help="a fork (repeatable; default: all six)")
    a = ap.parse_args(argv)

    def opt(name: str) -> Optional[Path]:
        return Path(getattr(a, name)) if getattr(a, name, None) else None

    try:
        if a.cmd == "load-check":
            return _load_check_cli(Path(a.pin_dir), a.seed, opt("models_dir"), opt("marker_dir"))
        work = Path(a.work_dir)
        if a.cmd == "drive":
            return drive(Path(a.pin_dir), work, a.device, reported=a.reported, ledger_root=opt("ledger_root"),
                         models_dir=opt("models_dir"), marker_dir=opt("marker_dir"), guards_dir=opt("guards_dir"),
                         rehearsal_pairs=a.rehearsal_pairs, accept_incomplete=a.accept_incomplete)
        if a.cmd == "plan":
            cells, shas = _plan(a.reported, opt("models_dir"), opt("marker_dir"), opt("guards_dir"), a.rehearsal_pairs)
            write_plan(work, cells, shas)
            print(f"{len(cells)} cells planned in {work} x {shas['pairs']} pairs: {shas['cross']}")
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


def _load_check_cli(pin_dir: Path, seeds: Optional[Sequence[int]], models_dir: Optional[Path],
                    marker_dir: Optional[Path]) -> int:
    probs = _pin_problems(pin_dir, subprocess.run)
    if probs:
        raise CrossRefused(EXIT_HOLD, "; ".join(probs))
    try:
        picked = [s for s in F.ORDER if s in set(seeds)] if seeds else list(F.ORDER)
        for s in seeds or ():
            F.arm_of(s)
        parents, forks = F.load_forks(picked, models_dir=models_dir, marker_dir=marker_dir)
    except F.ForksError as exc:
        raise CrossRefused(EXIT_REFUSED, str(exc)) from exc
    files = sorted({f.path for f in forks} | {parents[f.parent - 1].path for f in forks})
    probs = load_check(pin_dir, files)
    if probs:
        raise CrossRefused(EXIT_HOLD, "; ".join(probs))
    print(f"LOAD-OK: {len(files)} file(s) load in the play tool at the pin {PLAY_PIN[:8]}: " + ", ".join(files))
    return EXIT_OK


if __name__ == "__main__":
    sys.exit(main())
