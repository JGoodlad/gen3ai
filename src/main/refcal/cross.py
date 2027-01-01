"""The fixed-reference cross (G1 REF-CAL's PREREG §5, step (b)): plan, load step, driver, reader.

ONE rectangular cross, played once a LEG: a registration's rows (the manifest's ``calibrated``, in its order)
against its fixed references (columns), every row against every column, 500 mirrored pairs a cell. The
REGISTRATION (``--registration``, :data:`main.refcal.spec.REGISTRATIONS`) names the rows: ``g1`` (the default) is
G1 REF-CAL, the **47 calibrated files** against the **7 fixed references**, **329 cells**; ``g3_sixes`` is G3
SIXES' gate cross, 6 rows (three control files, three lever forks) against 7 references, 42 cells; ``h2_xcal`` is
H2 XCAL, 49 banked files against the 7 references, **each row on the panels of its own banked Kakuna contrast
only** (the manifest's per-row ``legs``: 49 rows on ``forum72``, 24 on ``heldout72_hpfix`` and on ``p72``; 679
cells in all) and no ``pool`` leg; ``h1_opp_t`` is H1 OPP-T's gate cross, 6 rows (three control files, three lever
forks) against the 7 references, 42 cells, on the four legs; ``h1_opp_t_half`` is its REPORTED half-dose leg, 6 rows
(the 470M nodes of the same six lineages) on the three panels and no ``pool`` leg. ``avg3`` is AVG's cross, 6 rows (three
finals, three averages of checkpoints) on the three panels and no ``pool`` leg; ``cool`` is COOL's gate cross, 6 rows
(H1's three control files, three lever forks) against the 7 references, 42 cells, on the four legs. The files are the registration's committed manifest's (:mod:`main.refcal.spec`), each taken through
:func:`main.refcal.spec.load`: at its registered path and re-hashed against its registered sha256. A manifest
that is not the registered shape, or a file that is gone or moved, refuses the plan (exit 3); nothing is
substituted. The four legs (``--leg``) are three registered team panels, ``forum72``, ``heldout72_hpfix`` and
``p72`` (both sides draw from the panel), and ``pool`` (the players' eval team builder), which is REPORTED beside
the three and decides nothing; a leg the registration does not play refuses the plan (exit 3). A leg has its own
family ``<prefix>_<leg>_h2h``, request ``<prefix>_<leg>`` (G1's prefix is ``refcal``, G3's ``g3sixes``, H2's
``h2xcal``, H1's ``h1oppt`` and ``h1oppthalf``, AVG's ``avg3``, COOL's ``cool``) and work dir.

This tool decides nothing and carries no statistic, interval or class: the registration's frozen rule file beside
its PREREG (G1: ``refcal_rule.py``) reads the legs' ``report.json``.

**Protocol: X70's cross at the files' pin, plus the panel** (:func:`play_argv`): ``main.h2h play-many`` at the PLAY
PIN (:data:`PLAY_PIN`, ``15136b61``, :mod:`main.x73.cross`'s and the manifests'), both sides greedy, batches of 500
pairs, the registration's schedule seed (:attr:`main.refcal.spec.Registration.schedule_seed`: 0 unless it registers
another), ``--oracle-reveal-mode off``, purpose ``ab``, the registration's label (``g1_refcal``), and ``--panel
<leg>`` on a panel leg (never on ``pool``). The games and the family registration run from the
play-pin checkout on ITS code (``cwd`` and ``PYTHONPATH``); the plan and the read run on this checkout's. A cell's
score is the ledger cell's (wins + half the draws over the games), in pp, from the ROW's side. The venue wrappers,
the pin check, the load step, the venue / pin / seed check of the rows and the hold on a batch with no row are
:mod:`main.x73.cross`'s (the same pin).

**The load step** (:func:`main.x73.cross.load_check`): before a family is registered or a game played, every file
of the plan (G1: all 54; a rehearsal's 10) is loaded by the play tool's own loader at the pin, on the CPU. A file
the pin cannot load is a HOLD (exit 5), nothing played. ``load-check`` runs the step alone on every file of the
registration.

**The read** (:func:`read`) writes ``<work dir>/report.json`` (the registration's report schema, G1's
``g1_refcal_leg_v1``; ``"decides": "nothing"``), ``cells.json`` and ``read.json``, and NEVER an ``h.json`` or a
``d.json``.

* every cell present, ``OK``, holding EXACTLY 500 completed pairs and no voided pair, under ONE regime:
  ``matrix_pp`` is the rows x references matrix (G1: 47 x 7), ``pair_counts`` each cell's pentanomial (ascending
  pair score from the row's side) and ``row_means_pp`` the row means; ``"read": true``; exit 0.
* otherwise ``INCONCLUSIVE`` (exit 6): no matrix, and ``inconclusive`` lists every reason (a missing cell, a
  non-OK cell, a duplicate, a cell outside the plan, fewer OR more than 500 pairs, a row with a voided pair or an
  aborted game: the play tool at the pin writes none, so such a row is not read on its completed pairs; the
  request's rows under more than one ``regime_id``: rows of two regimes are never pooled, so no cell is read).

The rows are read a regime at a time (``eval_ledger.read_by_regime``; a panel is part of the regime, and the
rehearsal family is shared by the four legs), the cells from the request's one regime under the terms of
``main.h2h.cross.look_cells``, through ``main.h2h.cross.matrix_from_cells``.

**A cell with a batch still to play is a HOLD, not a read** (:func:`unplayed`; X73's guard): while a planned cell's
rows hold fewer pairs than planned and no read exists, :func:`read` writes nothing but ``incomplete_hold.json`` and
exits 5; a re-run of ``drive`` plays the missing batches (``main.h2h`` skips the recorded ones) and then reads.
``--accept-incomplete`` reads the leg as it stands (``INCONCLUSIVE``), only in a work dir whose earlier ``drive``
already ended on missing batches.

**REFUSED, nothing read, nothing written (exit 7):** the request's rows name more than one device / backend (one
venue a leg), a commit other than the play pin, or a schedule seed other than the registration's (so a row of
another seed is never pooled into a cell, and never stands in for a batch the registration has not played); or the
request holds no row.

**One look a leg.** A work dir that holds ``read.json`` is finished: a second ``drive`` on it exits 5. A work dir
belongs to one leg of one registration; a plan that no longer matches its ``shas.json`` exits 5 too. A planned
work dir's ``shas.json`` names its registration (``"registration"``; G1's carries no such key), and ``read`` and
``venue-check`` take it from there: a typed ``--registration`` that disagrees is a usage error (exit 2). It names
the schedule seed too when that is not 0 (``"schedule_seed"``, as ``report.json`` and ``read.json`` then do); the
seed PLAYED and CHECKED is always the registration's own (a rehearsal's: the reserved rehearsal seed, below), and
a plan whose seed is not that one is not the registered leg (exit 3).

    python -m main.refcal.cross drive --leg <leg> --pin-dir <checkout at the play pin> --work-dir W --device cuda
    python -m main.refcal.cross plan --leg <leg> --work-dir W      # the two plan files only, nothing played
    python -m main.refcal.cross load-check --pin-dir <checkout at the play pin>
    python -m main.refcal.cross venue-check --work-dir W --device cuda
    python -m main.refcal.cross read --work-dir W                  # re-derive the read from the ledger (no game)

Every subcommand takes ``--registration`` (a name of :data:`main.refcal.spec.REGISTRATIONS`; default ``g1``).

``drive``'s exit codes are X70's driver's: 0 read, 2 usage, 3 the plan or the family registration refused (the
manifest is not the registered shape; a cell that another registration plays and neither declares,
``designs/tools/deals.md``; a registered file gone or moved), 4 play failed (re-run to resume), 5 HOLD
(the pin checkout does not verify; a file does not load at the pin; the work dir is finished, another leg's or
another registration's; a planned batch has no row), 6 INCONCLUSIVE, 7 REFUSED rows. On ``cuda`` the caller holds
the GPU lease (its token in the environment): the play runs under ``scripts/ops/gpu_lock.sh`` and ``mem_cap.sh
32`` with no run bound and a ``TORCHINDUCTOR_CACHE_DIR`` of its own (the caller's, else ``<work
dir>/inductor_cache``); on ``cpu`` at nice 19 on the agent cores under ``mem_cap.sh 24`` with three threads.

``--rehearsal-pairs N`` is a REHEARSAL of the tool path (a tiny count): the registration's rehearsal rows (G1: the
first calibrated file of each family, 21 cells; G3, H1 and AVG: the first control file alone, 7 cells, never a lever
fork; H2: the first narrow and the first wide BOUNDARY-1 file at 100M and the first C0 file, 21 cells)
against the references, family ``<prefix>_rehearsal_h2h``, request ``<prefix>_rehearsal_<leg>``, and the matrix
goes under ``rehearsal_matrix_pp`` / ``rehearsal_pair_counts``, so no rehearsal can be handed to the rule. **It is
played on the reserved seed** :data:`main.refcal.spec.REHEARSAL_SEED`, never the registration's: its plan, its
``play-many --seed``, its row check and its report name that seed, so its games are no cell's counted games (on the
registration's own seed it played the first N pairs of the first control file's cells before the read). A rehearsal
work dir planned before that (no seed, or the registration's) is refused as not the plan it names (exit 3).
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
from main.refcal import spec as SP
from main.x72 import cross as XC
from main.x73 import cross as X73

#: the pin the legs are played at [PREREG §5]: the files' training pin, X73's play pin, the manifest's ``play_pin``
PLAY_PIN = X73.PLAY_PIN
if SP.PLAY_PIN != PLAY_PIN:
    raise ImportError(f"main.refcal.spec.PLAY_PIN {SP.PLAY_PIN} is not main.x73.cross.PLAY_PIN {PLAY_PIN}: the "
                      f"pin check, the load step and the row check here are X73's")
PAIRS = SP.PAIRS
BATCH_PAIRS = 500
#: the DEFAULT registration's schedule seed, and X73's; a leg is played and checked on its OWN registration's
#: (:func:`schedule_seed_of`)
SCHEDULE_SEED = SP.registration().schedule_seed
PROTOCOL = "gen3_eval_protocol_v1_h2h"
DEFAULT_REGISTRATION = SP.DEFAULT_REGISTRATION
#: G1's own label, rehearsal label and report schema (the default registration's)
LABEL = SP.LABEL
REHEARSAL_LABEL = SP.registration().rehearsal_label
REPORT_SCHEMA = SP.registration().report_schema
VENUES = X73.VENUES
CrossRefused = XC.CrossRefused
EXIT_OK, EXIT_USAGE, EXIT_REFUSED, EXIT_PLAY, EXIT_HOLD, EXIT_INCONCLUSIVE, EXIT_ROWS = 0, 2, 3, 4, 5, 6, 7
#: written in the work dir each time a drive or a read ends on a planned batch with no row; the file, its writer
#: and ``--accept-incomplete``'s terms are :mod:`main.x73.cross`'s (the same guard)
HOLD_FILE = X73.HOLD_FILE
#: where the reading of a row with a voided pair or an aborted game is written down (module docstring): G1's
VOID_CITE = "designs/tools/refcal_tools.md: the conservative reading; PREREG §5 names no such row"


def void_cite(registration: str = DEFAULT_REGISTRATION) -> str:
    """:data:`VOID_CITE` in the registration's own words (its PREREG's section, when the cross has one)."""
    section = SP.registration(registration).section
    return ("designs/tools/refcal_tools.md: the conservative reading; "
            + (f"PREREG {section} names no such row" if section else "its PREREG names no such row"))


def registration_of(shas: Mapping[str, Any]) -> str:
    """The registration a work dir's ``shas.json`` names: its ``registration``, G1 when it carries none (a G1 work
    dir never does)."""
    return str(shas.get("registration", DEFAULT_REGISTRATION))


def schedule_seed_of(shas: Mapping[str, Any]) -> int:
    """The schedule seed the leg of ``shas`` is played and checked on: its REGISTRATION's
    (:attr:`main.refcal.spec.Registration.schedule_seed`), or, for a rehearsal, the reserved
    :data:`main.refcal.spec.REHEARSAL_SEED` that no registration plays (:func:`main.refcal.spec.play_seed`); never
    a value read from the work dir."""
    return SP.play_seed(registration_of(shas), bool(shas.get("rehearsal")))


def _seed_words(shas: Mapping[str, Any]) -> str:
    """The seed as a log line names it: the registration's own words (none at 0), or the rehearsal's reserved seed."""
    if shas.get("rehearsal"):
        return f", schedule seed {SP.REHEARSAL_SEED} (the rehearsal seed: no registration plays it)"
    return SP.registration(registration_of(shas)).seed_words


# ------------------------------------------------------------------------------------------------------- the plan
def _names(leg: str, rehearsal: bool, registration: str = DEFAULT_REGISTRATION) -> Dict[str, Any]:
    family, request = SP.leg_names(leg, rehearsal, registration)
    names: Dict[str, Any] = {"cross": SP.cross_name(leg, registration), "leg": leg, "panel": SP.panel_of(leg),
                             "family": family, "request": request, "rehearsal": rehearsal,
                             "play_pin": SP.registration(registration).play_pin}
    if registration != DEFAULT_REGISTRATION:           # a G1 plan carries no such key (the work dirs on disk)
        names["registration"] = registration
    seed = SP.play_seed(registration, rehearsal)       # a rehearsal: the reserved seed, never the registration's
    if seed:                                           # a plan on seed 0 carries no such key (the work dirs on disk)
        names["schedule_seed"] = seed
    return names


def plan(leg: str, *, rehearsal_pairs: Optional[int] = None,
         registration: str = DEFAULT_REGISTRATION) -> Tuple[List[List[str]], Dict[str, Any]]:
    """``(cells, shas)`` of the leg ``leg`` of ``registration``: ``cells`` is ``main.h2h play-many --cells``' list
    (rows outer), ``shas`` names the leg for the reader. A registration that is not known, a manifest that is not
    the registered one, a cell another registration plays that neither declares
    (:func:`main.refcal.spec.fresh_deals`), or a registered file that is gone, moved or off its record, is
    :class:`main.refcal.spec.SpecError`."""
    reh = rehearsal_pairs is not None
    names = _names(leg, reh, registration)
    pairs = PAIRS if rehearsal_pairs is None else int(rehearsal_pairs)
    if reh and not 0 < pairs < PAIRS:
        raise SP.SpecError(f"--rehearsal-pairs {rehearsal_pairs!r} is not in 1..{PAIRS - 1}")
    doc = SP.manifest(registration)
    SP.fresh_deals(registration)                       # before a file is hashed: a cell another registration plays
    rows = SP.load(SP.rehearsal_entries(doc, registration) if reh else SP.leg_entries(doc, leg, registration),
                   registration_name=registration)
    cols = SP.load(doc["references"], registration_name=registration)
    shas = {**names, "pairs": pairs, "batch_pairs": min(BATCH_PAIRS, pairs),
            "rows": [f.sha256 for f in rows], "cols": [f.sha256 for f in cols],
            "row_ids": [f.id for f in rows], "col_ids": [f.id for f in cols],
            "row_files": [f.path for f in rows], "col_files": [f.path for f in cols],
            "row_steps": [f.step for f in rows]}
    return [[r.path, c.path] for r in rows for c in cols], shas


def family_rule(shas: Mapping[str, Any]) -> str:
    """The rule text the leg's family is registered with."""
    return SP.REHEARSAL_RULE if shas["rehearsal"] else SP.family_rule(shas["leg"], registration_of(shas))


def plan_problem(shas: Mapping[str, Any]) -> Optional[str]:
    """Why a work dir's ``shas.json`` is NOT the registered leg it names (None = it is): its registration
    (:func:`registration_of`), the leg's names, the pairs, and the manifest's rows and columns in order (a
    rehearsal: the rehearsal's names, a count below the registered one and the rehearsal's rows). No file is
    opened but the manifest."""
    reh = bool(shas.get("rehearsal"))
    registration = registration_of(shas)
    try:
        want = _names(str(shas.get("leg")), reh, registration)
        doc = SP.manifest(registration)
    except SP.SpecError as exc:
        return str(exc)
    rows = SP.load(SP.rehearsal_entries(doc, registration) if reh
                   else SP.leg_entries(doc, str(shas.get("leg")), registration), verify=False)
    cols = SP.load(doc["references"], verify=False)
    want.update({"rows": [f.sha256 for f in rows], "cols": [f.sha256 for f in cols],
                 "row_ids": [f.id for f in rows], "col_ids": [f.id for f in cols]})
    pairs = shas.get("pairs")
    if not reh:
        want.update({"pairs": PAIRS, "batch_pairs": min(BATCH_PAIRS, PAIRS)})
    elif not (isinstance(pairs, int) and 0 < pairs < PAIRS):
        return f"a rehearsal of {pairs!r} pairs a cell is not in 1..{PAIRS - 1}"
    else:
        want["batch_pairs"] = min(BATCH_PAIRS, pairs)
    off = sorted(k for k, v in want.items() if shas.get(k) != v)
    if "schedule_seed" not in want and "schedule_seed" in shas:    # a seed named by a plan of a seed-0 registration
        off = sorted([*off, "schedule_seed"])
    return f"{', '.join(off)} differ from the registration's" if off else None


def _shas(work: Path) -> Dict[str, Any]:
    p = work / "shas.json"
    if not p.is_file():
        raise CrossRefused(EXIT_USAGE, f"{p}: no plan in this work dir (python -m main.refcal.cross plan)")
    doc: Dict[str, Any] = json.loads(p.read_text())
    return doc


def _typed_registration_problem(work: Path, shas: Mapping[str, Any], typed: Optional[str]) -> None:
    """A typed ``--registration`` that is not the planned work dir's is a usage error (the work dir decides)."""
    if typed is not None and typed != registration_of(shas):
        raise CrossRefused(EXIT_USAGE, f"--registration {typed} is not this work dir's: {work / 'shas.json'} is a "
                                       f"plan of the registration {registration_of(shas)}")


# ---------------------------------------------------------------------------------------------------- the ledger
def _ledger_root(root: Optional[Path]) -> Path:
    return Path(root) if root is not None else L.archive_ledger_root()


#: The rows of the leg's family: an A/B family at the h2h protocol, greedy on both sides, mirrored, across runs
#: (the terms of ``main.h2h.cross.FAMILY_READ_OFF``, which ``look_cells`` reads a look under; declared here because
#: the reader gate wants each reader's own declaration, and pinned equal to it by test). They are read a REGIME at
#: a time: a panel is part of the regime, the rehearsal family holds one regime a rehearsed leg, and the read must
#: NAME a second regime in a leg's request (INCONCLUSIVE), not fail on it.
ROWS_READ = L.ReaderDecl(
    name="main.refcal.cross.rows", purposes=frozenset({"ab"}),
    regime=L.RegimeFilter(protocol="gen3_eval_protocol_v1_h2h", play="greedy", opponent_play="greedy", mirrored=True),
    requests="family", selection="include", flags_ok=frozenset(), inference="across_runs",
    decision_kind="ab_verdict")


def request_rows(root: Path, family: str, request_id: str) -> List[Mapping[str, Any]]:
    """The rows of ``request_id``, of every regime the family holds (:func:`regime_ids` names them)."""
    by = L.read_by_regime(ROWS_READ, root=root, family=family)
    return [r for got in by.values() for r in got.rows if (r.get("request") or {}).get("id") == request_id]


def regime_ids(rows: Sequence[Mapping[str, Any]]) -> List[str]:
    """The distinct ``regime_id`` of ``rows``, sorted: a leg is ONE regime (its panel's, or the pool's)."""
    return sorted({str(r["regime"]["regime_id"]) for r in rows})


def team_source_problem(panel: Optional[str], rows: Sequence[Mapping[str, Any]]) -> Optional[str]:
    """Why the rows' team source is NOT the leg's (``None`` = it is): a panel leg's rows all name that registered
    panel (``main.h2h.panel.panel_team_source``'s label), the pool leg's name none. ``--panel`` is the leg's one
    lever, so a typed panel that did not take effect must never be read as the leg (recorded != effective)."""
    sources = sorted({str(r["regime"].get("team_source")) for r in rows})
    if panel is None:
        bad = [x for x in sources if x.startswith("registered panel ")]
        return f"the pool leg's rows name a registered panel as their team source: {bad}" if bad else None
    bad = [x for x in sources if not x.startswith(f"registered panel {panel} (")]
    return f"the leg's rows do not all draw from the registered panel {panel}: team source {bad}" if bad else None


def request_cells(root: Path, family: str, request_id: str, regime_id: str) -> List[Any]:
    """The cells (``eval_ledger.cells``) of the request's rows under ONE regime: ``main.h2h.cross.look_cells``'
    read (the same declared terms, the same ``looks``), narrowed to ``regime_id``."""
    got = L.read(ROWS_READ, root=root, family=family, regime_id=regime_id)
    return list(dict(L.looks(got)).get(request_id, []))


def venue_check(shas: Mapping[str, Any], device: str, root: Path) -> None:
    """Before playing or resuming: the request's recorded rows, if any, are one registered leg played on
    ``device`` (a leg is finished on the device its first batch was played on)."""
    rows = request_rows(root, shas["family"], shas["request"])
    probs = X73.row_problems(rows, schedule_seed_of(shas), SP.registration(registration_of(shas)).play_pin)
    other = {k: n for k, n in X73.venues(rows).items() if k[0].split(":")[0] != device}
    if other:
        where = ", ".join(f"{d}/{b} x{n} rows" for (d, b), n in sorted(other.items()))
        probs.append(f"request {shas['request']} already holds rows played on {where}; it is finished on that "
                     f"device, never on '{device}' (one venue a leg)")
    if probs:
        raise CrossRefused(EXIT_ROWS, "; ".join(probs))


# ------------------------------------------------------------------------------------- what a re-run can still play
def unplayed(shas: Mapping[str, Any], rows: Sequence[Mapping[str, Any]]) -> List[str]:
    """Each planned cell whose recorded rows hold fewer pairs (completed + voided) than planned: a batch that was
    never recorded, which a re-run of ``drive`` plays (``[]`` = every planned batch has its row)."""
    got, pairs = X73.pairs_on_record(rows), int(shas["pairs"])
    return [f"{ri} vs {ci}: {got.get((r, c), 0)} of {pairs} planned pairs hold a row"
            for r, ri in zip(shas["rows"], shas["row_ids"]) for c, ci in zip(shas["cols"], shas["col_ids"])
            if got.get((r, c), 0) < pairs]


def voided_cells(rows: Sequence[Mapping[str, Any]], registration: str = DEFAULT_REGISTRATION) -> List[str]:
    """An INCONCLUSIVE reason for each cell with a voided pair or an aborted game on record."""
    cite = void_cite(registration)
    return [X73.void_reason(v, cite) for v in sorted(X73.voids_on_record(rows).values())]


# ------------------------------------------------------------------------------------------------------ the read
def read(work: Path, root: Path, *, accept_incomplete: bool = False,
         now: Optional[_dt.datetime] = None) -> Dict[str, Any]:
    """Read the planned leg from the ledger and write ``cells.json``, ``report.json`` and ``read.json`` (module
    docstring). Returns the read record; :class:`CrossRefused` (exit 3) when the plan is not the registered leg,
    (exit 7) when the rows are not one registered cross, and (exit 5, only ``incomplete_hold.json`` written) while
    a planned batch has no row, no read exists and ``accept_incomplete`` is off."""
    import main.h2h.cross as X

    shas = _shas(work)
    off = plan_problem(shas)
    if off:
        raise CrossRefused(EXIT_REFUSED, f"{work / 'shas.json'} is not the registered leg it names: {off}")
    pairs, reh = int(shas["pairs"]), bool(shas["rehearsal"])
    registration = registration_of(shas)
    try:
        rows = request_rows(root, shas["family"], shas["request"])
    except L.ReaderDeclError as exc:               # e.g. the family is not registered under this root: never driven
        raise CrossRefused(EXIT_ROWS, f"family {shas['family']} is not readable under {root} ({exc}): nothing was "
                                      f"read (the look is not spent)") from exc
    if not rows:
        raise CrossRefused(EXIT_ROWS, f"request {shas['request']} holds no row under {root}: nothing was played, so "
                                      f"there is nothing to read (the look is not spent)")
    probs = X73.row_problems(rows, schedule_seed_of(shas), SP.registration(registration_of(shas)).play_pin)
    if probs:
        raise CrossRefused(EXIT_ROWS, "; ".join(probs) + " (nothing was read)")
    when = X73.utc(now)
    held = X73.incomplete_problem(work, unplayed(shas, rows), accept_incomplete, when)
    if held:
        raise CrossRefused(*held)
    regimes = regime_ids(rows)
    cells: List[Any] = []
    if len(regimes) == 1:
        cells = request_cells(root, shas["family"], shas["request"], regimes[0])
        m = X.matrix_from_cells(cells, shas["rows"], shas["cols"], min_pairs=pairs)
        reasons = list(m.inconclusive)
        reasons += [f"cell {c['player']} vs {c['opponent']}: {c['n_pairs']} completed pairs > the registered {pairs}"
                    for c in m.cells if c["n_pairs"] > pairs]
    else:                                          # rows of two regimes are never pooled: no cell is read
        m = X.MatrixFromCells(h=None, inconclusive=())
        reasons = [f"request {shas['request']} holds rows under {len(regimes)} regimes {regimes}: a leg is ONE "
                   f"regime (its panel's, or the pool's), and rows of different regimes are never pooled"]
    reasons += voided_cells(rows, registration)
    off_panel = team_source_problem(shas["panel"], rows)
    if off_panel:
        reasons.append(off_panel)
    nr, nc = len(shas["rows"]), len(shas["cols"])
    if not reasons and (m.h is None or len(m.cells) != nr * nc):
        reasons.append("the matrix is not whole: a planned cell has no finite score")
    whole = not reasons
    rep: Dict[str, Any] = {
        "schema": SP.registration(registration).report_schema, "decides": "nothing", "cross": shas["cross"],
        "leg": shas["leg"], "panel": shas["panel"], "read": whole and not reh, "rehearsal": reh,
        "inconclusive": reasons, "pairs": pairs, "family": shas["family"], "request": shas["request"], "play_pin": shas["play_pin"],
        "played_on": [{"device": d, "backend": b, "rows": n} for (d, b), n in sorted(X73.venues(rows).items())],
        "regime_ids": regimes, "games": 2 * sum(int(c["n_pairs"]) for c in m.cells),
        "row_ids": shas["row_ids"], "row_sha256": shas["rows"], "col_ids": shas["col_ids"],
        "col_sha256": shas["cols"]}
    if schedule_seed_of(shas):                         # the seed every row was checked against; none is named at 0
        rep["schedule_seed"] = schedule_seed_of(shas)
    if whole:
        assert m.h is not None
        matrix = [list(r) for r in m.h]
        counts = [[list(m.cells[nc * i + j]["pairs"]) for j in range(nc)] for i in range(nr)]
        means = [math.fsum(r) / nc for r in matrix]
        pre = "rehearsal_" if reh else ""
        rep.update({f"{pre}matrix_pp": matrix, f"{pre}pair_counts": counts, f"{pre}row_means_pp": means})
    outcome = "INCONCLUSIVE" if reasons else ("REHEARSAL" if reh else "READ")
    rec = dict(rep, outcome=outcome, n_cells_read=len(cells), cells=list(m.cells), read_at=when,
               team_sources=sorted({str(r["regime"].get("team_source")) for r in rows}))
    if registration != DEFAULT_REGISTRATION:           # read.json names it (G1's never did); report.json's schema does
        rec["registration"] = registration
    (work / "cells.json").write_text(json.dumps(list(m.cells), indent=1))
    (work / "report.json").write_text(json.dumps(rep, indent=1))
    (work / "read.json").write_text(json.dumps(rec, indent=1))
    return rec


# ---------------------------------------------------------------------------------------------------- the driver
def play_argv(py: str, work: Path, shas: Mapping[str, Any], device: str, root: Path) -> List[str]:
    """``main.h2h play-many`` as registered (X70's protocol, plus the leg's panel), without the venue's wrappers."""
    reg = SP.registration(registration_of(shas))
    argv = [py, "-m", "main.h2h", "play-many", "--cells", str(work / "cells_plan.json"),
            "--pairs", str(shas["pairs"]), "--batch-pairs", str(shas["batch_pairs"]), "--seed", str(schedule_seed_of(shas)),
            "--device", device, "--purpose", "ab", "--family", shas["family"], "--request", shas["request"],
            "--label", reg.label if not shas["rehearsal"] else reg.rehearsal_label, "--oracle-reveal-mode", "off",
            "--out", str(root)]
    return argv + (["--panel", str(shas["panel"])] if shas["panel"] is not None else [])


def _plan(leg: str, rehearsal_pairs: Optional[int],
          registration: str = DEFAULT_REGISTRATION) -> Tuple[List[List[str]], Dict[str, Any]]:
    try:
        return plan(leg, rehearsal_pairs=rehearsal_pairs, registration=registration)
    except SP.SpecError as exc:
        raise CrossRefused(EXIT_REFUSED, str(exc)) from exc


def drive(leg: str, pin_dir: Path, work: Path, device: str, *, ledger_root: Optional[Path] = None,
          rehearsal_pairs: Optional[int] = None, accept_incomplete: bool = False,
          run: Callable[..., Any] = subprocess.run, py: Optional[str] = None, cpus: Optional[str] = None,
          registration: str = DEFAULT_REGISTRATION) -> int:
    """Plan, check the load at the pin, register the family, check the venue, play (or resume), read ONCE. Returns
    the exit code (module docstring). A planned batch with no row after the play is a HOLD (exit 5, no read) that
    a re-run resumes; ``accept_incomplete`` reads it instead, and only after an earlier drive here ended that way.
    A work dir that holds another leg's or another registration's plan is a HOLD (exit 5), nothing overwritten.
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
            raise CrossRefused(EXIT_HOLD, f"{work / 'read.json'} exists: this leg's ONE look is spent (no top-up, "
                                          f"no replay); `read` re-derives it from the ledger without a game")
        if accept_incomplete and X73.accept_problem(work):
            raise CrossRefused(EXIT_USAGE, str(X73.accept_problem(work)))
        probs = X73._pin_problems(Path(pin_dir), run, SP.registration(registration).play_pin)
        if probs:
            raise CrossRefused(EXIT_HOLD, "; ".join(probs))
        cells, shas = _plan(leg, rehearsal_pairs, registration)
        XC.write_plan(work, cells, shas)
        root = _ledger_root(ledger_root)
        py = py or os.environ.get("GEN3AI_PYTHON") or sys.executable
        cpus = X73._agent_cpus(cpus)
        files = sorted({f for c in cells for f in c})
        probs = X73.load_check(Path(pin_dir), files, run=run, py=py, cpus=cpus, log=log)
        if probs:
            raise CrossRefused(EXIT_HOLD, "; ".join(probs))
        env = X73._pin_env(Path(pin_dir), cpu=device == "cpu")
        env.setdefault("TORCHINDUCTOR_CACHE_DIR", str(work / "inductor_cache"))
        say(f"[refcal cross] {shas['cross']}{' REHEARSAL' if shas['rehearsal'] else ''} (decides nothing): "
            f"{len(cells)} cells x {shas['pairs']} pairs on {device}{_seed_words(shas)}; "
            f"panel {shas['panel'] or 'none (the pool)'}; "
            f"family {shas['family']}, request {shas['request']}; ledger {root}; play pin {shas['play_pin'][:8]} at "
            f"{pin_dir}; {len(files)} files load at the pin; TORCHINDUCTOR_CACHE_DIR "
            f"{env['TORCHINDUCTOR_CACHE_DIR']}")
        with open(log, "a", encoding="utf-8") as lf:
            reg = run([py, "-m", "main.eval_ledger", "family-register", "--root", str(root), "--id", shas["family"],
                       "--decision-kind", "ab_verdict", "--rule", family_rule(shas),
                       "--protocol", PROTOCOL, "--commit", shas["play_pin"]],
                      cwd=str(pin_dir), env=env, stdout=lf, stderr=subprocess.STDOUT)
        if reg.returncode != 0:
            raise CrossRefused(EXIT_REFUSED, f"family-register exited {reg.returncode} (see {log})")
        venue_check(shas, device, root)
        argv = X73.venue_argv(play_argv(py, work, shas, device, root), device, cpus)
        say("[refcal cross] play: " + " ".join(argv))
        with open(log, "a", encoding="utf-8") as lf:
            played = run(argv, cwd=str(pin_dir), env=env, stdout=lf, stderr=subprocess.STDOUT)
        if played.returncode != 0 and not accept_incomplete:
            short = unplayed(shas, request_rows(root, shas["family"], shas["request"]))
            if short:
                X73.note_hold(work, short, f"play-many exited {played.returncode}", X73.utc())
            raise CrossRefused(EXIT_PLAY, f"play-many exited {played.returncode} (see {log}); re-run to resume")
        if played.returncode != 0:
            say(f"[refcal cross] play-many exited {played.returncode} again (see {log}); --accept-incomplete: "
                f"reading the leg as it stands")
        rec = read(work, root, accept_incomplete=accept_incomplete)
    except CrossRefused as exc:
        say(f"[refcal cross] {'HOLD' if exc.code == EXIT_HOLD else 'REFUSED'} (exit {exc.code}): {exc}")
        return exc.code
    return _report(rec, say)


def _report(rec: Mapping[str, Any], say: Callable[[str], None] = print) -> int:
    say(f"[refcal cross] {rec['cross']} (decides nothing): {rec['outcome']}; {rec['n_cells_read']} cell(s) read, "
        f"{rec['games']} games; regime {', '.join(rec['regime_ids'])}"
        + "".join(f"\n  - {r}" for r in rec["inconclusive"]))
    matrix = rec.get("matrix_pp") or rec.get("rehearsal_matrix_pp")
    if matrix:
        reg = SP.registration(registration_of(rec))
        grand = math.fsum(x for r in matrix for x in r) / (len(matrix) * len(matrix[0]))
        say(f"[refcal cross] grand mean {grand:.2f} pp over the {len(matrix)} x {len(matrix[0])} matrix at "
            f"{rec['pairs']} pairs a cell (the rows' score against the references); no statistic and no class "
            f"here: {reg.rule_file} reads the three panel legs")
    return EXIT_INCONCLUSIVE if rec["outcome"] == "INCONCLUSIVE" else EXIT_OK


def load_check_cli(pin_dir: Path, *, run: Callable[..., Any] = subprocess.run,
                   say: Callable[[str], None] = print, registration: str = DEFAULT_REGISTRATION) -> int:
    """The load step alone, on every file of the registration (G1: all 54; every row whatever its legs): exit 0
    when every file loads in the play tool at the pin, 5 when one does not (or the pin checkout does not verify),
    3 when a registered file does not verify."""
    probs = X73._pin_problems(pin_dir, run, SP.registration(registration).play_pin)
    if probs:
        raise CrossRefused(EXIT_HOLD, "; ".join(probs))
    try:
        doc = SP.manifest(registration)
        every = SP.load([*doc["calibrated"], *doc["references"]], registration_name=registration)
    except SP.SpecError as exc:
        raise CrossRefused(EXIT_REFUSED, str(exc)) from exc
    tag = SP.registration(registration).prefix
    files = sorted({f.path for f in every})
    probs = X73.load_check(pin_dir, files, run=run)
    if probs:
        say(f"LOAD-HOLD {tag}: {'; '.join(probs)}")
        return EXIT_HOLD
    say(f"LOAD-OK {tag}: {len(files)} file(s) load in the play tool at the pin "
        f"{SP.registration(registration).play_pin[:8]}:"
        + "".join(f"\n  {f}" for f in files))
    return EXIT_OK


def main(argv: Optional[Sequence[str]] = None) -> int:
    ap = argparse.ArgumentParser(prog="python -m main.refcal.cross", description=(__doc__ or "").split("\n\n")[0])
    sub = ap.add_subparsers(dest="cmd", required=True)

    def registered(p: argparse.ArgumentParser, planned: bool) -> None:
        how = ("the registered read whose rows are played" if planned else
               "a planned work dir's shas.json decides; a typed one that disagrees is a usage error")
        p.add_argument("--registration", default=None, choices=sorted(SP.REGISTRATIONS),
                       help=f"{how} (default: {DEFAULT_REGISTRATION})")

    def common(p: argparse.ArgumentParser, planned: bool) -> None:
        registered(p, planned)
        p.add_argument("--work-dir", required=True, help="this ONE leg's directory (plan, log, read)")
        p.add_argument("--ledger-root", default=None, help="default: the run archive's _ledger")
        if planned:
            p.add_argument("--leg", required=True, choices=[*SP.LEGS, *SP.EXTRA_LEGS], help="which leg")
            p.add_argument("--rehearsal-pairs", type=int, default=None, help="a tool-path rehearsal, never a look")

    common(sub.add_parser("plan", help="verify the registration's files; write cells_plan.json and shas.json"), True)
    v = sub.add_parser("venue-check", help="exit 7 if the request already holds rows of another venue, of another "
                                           "pin or off the registration's schedule seed")
    common(v, False)
    v.add_argument("--device", required=True, choices=sorted(VENUES))
    accept = ("read a leg whose planned batches are not all recorded as it stands (INCONCLUSIVE, the look spent); "
              "taken only after a drive in this work dir ended on a missing batch")
    rd = sub.add_parser("read", help="re-derive the read from the ledger (no game)")
    common(rd, False)
    rd.add_argument("--accept-incomplete", action="store_true", help=accept)
    d = sub.add_parser("drive", help="plan, load at the pin, register, check the venue, play or resume, read ONCE")
    common(d, True)
    d.add_argument("--accept-incomplete", action="store_true", help=accept)
    d.add_argument("--pin-dir", required=True, help="a checkout at the play pin with clean src/ and data/")
    d.add_argument("--device", required=True, choices=sorted(VENUES))
    lc = sub.add_parser("load-check", help="the load step alone: every file of the registration loads in the play "
                                           "tool at the pin; exit 5 = a HOLD")
    registered(lc, True)
    lc.add_argument("--pin-dir", required=True, help="a checkout at the play pin with clean src/ and data/")
    a = ap.parse_args(argv)

    try:
        if a.cmd == "load-check":
            return load_check_cli(Path(a.pin_dir), registration=a.registration or DEFAULT_REGISTRATION)
        work = Path(a.work_dir)
        ledger = Path(a.ledger_root) if a.ledger_root else None
        if a.cmd == "drive":
            return drive(a.leg, Path(a.pin_dir), work, a.device, ledger_root=ledger,
                         rehearsal_pairs=a.rehearsal_pairs, accept_incomplete=a.accept_incomplete,
                         registration=a.registration or DEFAULT_REGISTRATION)
        if a.cmd == "plan":
            cells, shas = _plan(a.leg, a.rehearsal_pairs, a.registration or DEFAULT_REGISTRATION)
            XC.write_plan(work, cells, shas)
            print(f"{len(cells)} cells planned in {work} x {shas['pairs']} pairs: {shas['cross']} "
                  f"({work / 'cells_plan.json'})")
            return EXIT_OK
        root = _ledger_root(ledger)
        planned_shas = _shas(work)
        _typed_registration_problem(work, planned_shas, a.registration)
        if a.cmd == "venue-check":
            venue_check(planned_shas, a.device, root)
            print(f"venue OK: nothing recorded for this request off '{a.device}'")
            return EXIT_OK
        return _report(read(work, root, accept_incomplete=a.accept_incomplete))
    except CrossRefused as exc:
        print(f"REFUSED (exit {exc.code}): {exc}", file=sys.stderr)
        return exc.code


if __name__ == "__main__":
    sys.exit(main())
