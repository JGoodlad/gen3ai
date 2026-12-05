"""X35-A3′'s DECIDER, E′ (the A3 PREREG's §15.4): the plan, the driver and the read of its 64,000 games.

Six targets (:mod:`main.a3p.units`), per target two cells in X71's protocol (the Rust eval core on CPU, greedy
against greedy, seed 20261020, the five pinned offense teams, the same teams and deals in every cell):

    k0   the target against ITSELF, the reference copy on the offense pin    8,000 games (1,600 a team)
    r    its ONE fresh responder's FINAL (training seed 7113) against it     4,000 games (800 a team)

**C0 s3501's ``k0`` is X71's banked cell, reused, never replayed** (§15.4): X71's twelve banked chunks are
re-verified against its ``SHA256SUMS`` (:func:`main.x72.probe.banked`), the chunk ``read/ledger/c0__k0.json`` must
name C0 s3501's registered sha256 as both sides and the registered count, and the plan carries the chunk's own
sha256. Every other cell is new: five ``k0`` (40,000 games) and six responder cells (24,000).

**The same game.** The cells are played by the by-path player X72's probe built and checked against X71's banked
cells game for game (``main/x72/probe_play.py``, run with ``-P`` on the PLAY checkout's code), and :func:`drive`
HOLDs unless that checkout is AT :data:`PLAY_COMMIT` (§15.4's commit, which must also be the one X71's record
names) with clean ``src/`` and ``data/``. The player refuses unless its team files are the banked ones (index, key,
sha1) and each file hashes to the plan.

**The responders** (:func:`check_responder`) are read FINISHED and only when their own record says they are the
registered ones (§15.9): X71's reader's check (:func:`main.x72.probe.check_responder`: +5,000,000, the target's
file and step, the offense pin, ``ent_coef`` 0.05, no magnet, seed 7113, no pin but ``9e97cad5``), plus the fork
parent's sha256 REQUIRED and the frozen rate 5.6e-05. The launch-log rows of §15.9 are the window chain's
(:mod:`main.a3p.units`).

**The read** is ``<work dir>/eprime.json``, written ONCE: ``units`` (the rule's input, ``[wins, finished,
attempted]`` a cell), the rule's own ``unit_problems`` and, when there is none, its ``e_prime`` (E′ with its 90 %
interval, and §15.5 item 1's REPORTED E_raw and dk0), all RUN from ``a3prime/a3p_rule.py``; ``x71_c0``, X71's
banked C0 s3501 unit (§15.5 item 2); and ``fork_dose`` / ``lr_moved``, §15.9's ``LR-MOVED`` label of each fork
(:func:`fork_dose`), which the verdict carries. It holds no class: the class is ``python -m main.a3p.decide
eprime.json gf.json``.

    python -m main.a3p.eprime plan [--play-dir P]                    # the files, judged; nothing played
    python -m main.a3p.eprime drive --play-dir P --work-dir W [--lane I/N]
    python -m main.a3p.eprime drive --play-dir P --work-dir W2 --rehearsal-games 1 --target a3ps3501 --k0-only

``drive``: plan, one cell a heavy slot (``mem_cap.sh --max-run-s``, nice 19, the agent cores, CUDA hidden,
``OMP_NUM_THREADS=1`` as X71's read ran; never an outer ``timeout``), then the read. The meter overrides that
variable with four forward threads, and the player makes the idle ones sleep (``probe_play.py``, T70), which is what
lets lanes share the agent cores. It resumes: a banked cell is never replayed. ``--lane I/N`` plays
only lane I's share of the cells (N lanes, balanced by games) and writes no read; ``drive`` without it plays what
is left and reads, and HOLDs while a lane holds its lock. Exit codes (X71's driver's): 0 the read is written and
every unit is readable (or a lane's share is banked), 2 usage, 3 the plan or a cell REFUSED, 4 a cell failed, 5 HOLD
(the venue; the work dir is locked, inside a checkout or ``models/``, or another plan's), 6 the read is written
with an unreadable unit (the rule answers ``INCONCLUSIVE``), 8 a cell ran past its bound or banked nothing. A
second ``drive`` on a finished work dir plays and writes nothing.

``--rehearsal-games N`` is a REHEARSAL of the tool path (N games a team, 2N for ``k0``; X71's banked cell is NOT
reused): its cells go to ``W/rehearsal_ledger`` and ``W/rehearsal.json`` holds counts only; it never writes a read.
With ``--target TAG`` (repeatable) and ``--k0-only`` it needs only those targets' files: the LOAD STEP of an A3′
final at the play commit, hours before the read (§15.11 leaves that load UNVERIFIED).

The responders' recorded repo-relative team paths are read from the working directory: ``drive`` reads them in
the PLAY checkout, ``plan`` there too with ``--play-dir``, else in this checkout.
"""
from __future__ import annotations

import argparse
import fcntl
import json
import os
import subprocess
import sys
from pathlib import Path
from typing import Any, Callable, Dict, List, Mapping, Optional, Sequence, Tuple

from main.a3p import units as U
from main.x35 import a3p as K
from main.x72 import finals as XF
from main.x72 import probe as XP
from utils.hashing import sha256_file
from utils.paths import repo_path

#: X71's play commit [§15.4; = X71's ``record/read/play_commit``, checked at every plan]
PLAY_COMMIT = "62c4fe050537ff33141e04c1d225c83aaf9b4731"
#: X71's protocol [§15.4]
READ_SEED = 20261020
G, G0 = 4_000, 8_000
N_TEAMS = 5
REGIME = "greedy-vs-greedy"
CELLS = ("k0", "r")
#: the responders [§15.4, §15.9]
RESP_SEED = K.RESP_SEEDS[0]
FORK_LR = 5.6e-05
#: §15.9's LR-MOVED label: a fork whose ``lr_median`` differs from C0's by more than 10 %
C0_LR_MEDIAN = 1.005e-04
LR_MOVED_BAR = 0.10
#: the one reused cell: the target, its cell, X71's target tag and the chunk in X71's record
REUSED = ("c0s3501", "k0")
X71_TAG = "c0"
X71_CHUNK = "read/ledger/c0__k0.json"
#: the by-path player (X72's probe's; it imports nothing of this checkout's tools)
PLAYER = Path(XP.__file__).with_name("probe_play.py")

CHUNK_SCHEMA = "a3p_eprime_chunk_v1"
REHEARSAL_SCHEMA = "a3p_eprime_rehearsal_chunk_v1"
PLAN_SCHEMA = "a3p_eprime_plan_v1"
READ_SCHEMA = "a3p_eprime_v1"
READ = "eprime.json"
#: one cell's heavy slot: X71's driver's cap and bound (its cells peaked at 0.81 GB; k0 took ~49 min). A rehearsal
#: cell is a normal bounded job too, never the 10-minute short lane: on 2026-12-01, at a load average of 12, the
#: engine alone took 150 s to come up and two 10-game cells were killed at the short lane's 630 s.
MEM_GB = 8
CHUNK_MAX_S = 7200
REHEARSAL_MAX_S = 1800

EXIT_OK, EXIT_USAGE, EXIT_REFUSED, EXIT_CHUNK, EXIT_HOLD, EXIT_INCONCLUSIVE, EXIT_BOUND = 0, 2, 3, 4, 5, 6, 8
MEM_CAP_BOUND_RC = 89
PLAYER_REFUSED_RC = 3


class EPrimeRefused(Exception):
    def __init__(self, code: int, why: str) -> None:
        super().__init__(why)
        self.code = code


# ------------------------------------------------------------------------------------------------- the records
def check_responder(run_dir: Path, target: U.Final, run: Any) -> List[str]:
    """Why ``run_dir`` is NOT the registered responder of ``target`` (``[]`` = it is; module docstring). ``run`` is
    ``best_response_gap.read_exploiter``'s record of it."""
    run_dir = Path(run_dir)
    name = run_dir.name
    probs = XP.check_responder(run_dir, XF.Final(0, target.seed, target.run, target.path, target.sha256,
                                                 target.step, "run"), RESP_SEED, run)
    if not (run_dir / "final_model.zip").is_file():
        return probs
    md = U.metadata(run_dir)
    parent = ((md.get("lineage") or {}).get("fork_parent") or {}).get("sha256")
    if parent is None:
        probs.append(f"{name}: its record names no fork parent sha256 (a responder is a FORK of its target's final "
                     f"by sha256)")
    cli = md.get("cli_args") or {}
    lr = cli.get("fork_lr")
    if not isinstance(lr, (int, float)) or isinstance(lr, bool) or abs(float(lr) - FORK_LR) > 1e-12 \
            or cli.get("fork_lr_freeze") is not True:
        probs.append(f"{name}: recorded --fork-lr {lr!r} / --fork-lr-freeze {cli.get('fork_lr_freeze')!r}, not the "
                     f"frozen rate {FORK_LR:g}")
    return [p if "§15.9" in p else f"{p} ({K.TAG} §15.9)" for p in probs]


def x71_banked(record: Optional[Path], c0: Optional[U.Final]) -> Dict[str, Any]:
    """X71's banked cells, verified, with the ONE cell this read reuses judged: X71's play commit is §15.4's, and
    (with ``c0``, C0 s3501's verified final) the chunk names that file as both sides at the registered count."""
    try:
        b = XP.banked(record)
    except XP.ProbeRefused as exc:
        raise EPrimeRefused(EXIT_REFUSED, str(exc)) from exc
    probs: List[str] = []
    if b["play_commit"] != PLAY_COMMIT:
        probs.append(f"X71's record names the play commit {b['play_commit']}, not §15.4's {PLAY_COMMIT}")
    if c0 is not None:
        rec = Path(record) if record is not None else repo_path(*XP.X71_RECORD.split("/"))
        chunk = json.loads((rec / X71_CHUNK).read_text())
        want = {"sha256": c0.sha256, "target_sha256": c0.sha256, "games_per_team": G0 // N_TEAMS, "seed": READ_SEED,
                "regime": REGIME, "cell": "k0", "target_tag": X71_TAG}
        off = {k: chunk.get(k) for k, v in want.items() if chunk.get(k) != v}
        if off:
            probs.append(f"X71's {X71_CHUNK} is not C0 s3501's k0 cell: {off} (wanted {want})")
    if probs:
        raise EPrimeRefused(EXIT_REFUSED, "; ".join(probs))
    return b


# ------------------------------------------------------------------------------------------------- the plan
def plan(*, models_dir: Optional[Path] = None, record: Optional[Path] = None,
         rehearsal_games: Optional[int] = None, only: Optional[Sequence[str]] = None, k0_only: bool = False,
         teams_root: Optional[Path] = None) -> Dict[str, Any]:
    """The read's files, each judged: the six targets, the six FINISHED responders by their records, X71's banked
    cell. A refusal names every problem at once. ``only`` / ``k0_only`` narrow a REHEARSAL to some targets (and to
    their ``k0`` cell); the registered read takes neither."""
    from agents.training import best_response_gap as E

    reh = rehearsal_games is not None
    if reh and not 1 <= int(rehearsal_games or 0) < G // N_TEAMS:
        raise EPrimeRefused(EXIT_USAGE, f"--rehearsal-games {rehearsal_games}: 1..{G // N_TEAMS - 1} games a team")
    if (only or k0_only) and not reh:
        raise EPrimeRefused(EXIT_USAGE, "--target / --k0-only narrow a REHEARSAL only: the registered read is six "
                                        "targets x two cells (§15.4)")
    tags = list(U.TAGS)
    for t in only or ():
        if t not in U.TAGS:
            raise EPrimeRefused(EXIT_USAGE, f"--target {t!r} is not one of {list(U.TAGS)}")
    if only:
        tags = [t for t in U.TAGS if t in set(only)]
    try:
        doc = U.registered()
        md = U.models(models_dir)
    except U.UnitsError as exc:
        raise EPrimeRefused(EXIT_REFUSED, str(exc)) from exc
    probs: List[str] = []
    finals: Dict[str, U.Final] = {}
    for t in tags:
        try:
            finals[t] = U.target(*U.side_seed(t), models_dir=md, doc=doc)
        except U.UnitsError as exc:
            probs.append(str(exc))
    b = x71_banked(record, None if reh else finals.get(REUSED[0]))
    with U.cwd(teams_root):
        try:
            teamsets = E.load_teamsets()
        except E.RunReadError as exc:
            raise EPrimeRefused(EXIT_REFUSED, str(exc)) from exc
    per = {"k0": G0 // N_TEAMS, "r": G // N_TEAMS}
    if reh:
        per = {"k0": 2 * int(rehearsal_games or 0), "r": int(rehearsal_games or 0)}
    units: Dict[str, Any] = {}
    for t, f in finals.items():
        reuse = None
        if (t, "k0") == REUSED and not reh:
            reuse = {"record": XP.X71_RECORD, "chunk": X71_CHUNK, "sha256": b["chunks"][X71_CHUNK]}
        cells: Dict[str, Any] = {"k0": {"path": f.path, "sha256": f.sha256, "games_per_team": per["k0"],
                                        "reuses": reuse}}
        rd = md / U.responder_run(t)
        if not k0_only:
            found: List[str] = []
            if not rd.is_dir():
                found.append(f"{rd.name}: no such run under {md}")
            else:
                try:
                    with U.cwd(teams_root):
                        run = E.read_exploiter(str(rd), teamsets)
                    found = check_responder(rd, f, run)
                    if list(run.teams) != b["team_paths"]:
                        found.append(f"{rd.name}: its recorded trainee teams {list(run.teams)} are not the files "
                                     f"X71's cells were played on {b['team_paths']}")
                except (E.BestResponseGapError, U.UnitsError, OSError, ValueError) as exc:   # an unreadable
                    # record, or one whose evals name another target
                    found.append(f"{rd.name}: {exc}")
            probs += found
            if not found:
                cells["r"] = {"path": str(rd / "final_model.zip"), "sha256": sha256_file(rd / "final_model.zip"),
                              "games_per_team": per["r"], "reuses": None}
        units[t] = {"side": f.side, "seed": f.seed, "target_run": f.run, "target": f.path, "target_step": f.step,
                    "target_sha256": f.sha256, "responder_run": rd.name, "cells": cells}
    if probs:
        raise EPrimeRefused(EXIT_REFUSED, "the read's files are not the registered ones:\n  " + "\n  ".join(probs))
    return {"schema": PLAN_SCHEMA, "prereg": U.PREREG, "rehearsal": reh, "play_commit": b["play_commit"],
            "seed": READ_SEED, "regime": REGIME, "team_paths": b["team_paths"], "teams": b["teams"],
            "x71_transport": b["transport"], "units": units}


def played(p: Mapping[str, Any]) -> List[Tuple[str, str]]:
    """The plan's cells that are PLAYED (not reused), in plan order."""
    return [(t, c) for t, u in p["units"].items() for c in CELLS if c in u["cells"] and not u["cells"][c]["reuses"]]


def lane_cells(p: Mapping[str, Any], n: int) -> List[List[Tuple[str, str]]]:
    """The played cells in ``n`` lanes, balanced by games: the largest cell first, each to the lightest lane (the
    lowest lane on a tie). A function of the plan and ``n`` alone, so N drivers agree without talking."""
    cells = sorted(played(p), key=lambda tc: -int(p["units"][tc[0]]["cells"][tc[1]]["games_per_team"]))
    lanes: List[List[Tuple[str, str]]] = [[] for _ in range(n)]
    load = [0] * n
    for t, c in cells:
        i = load.index(min(load))
        lanes[i].append((t, c))
        load[i] += int(p["units"][t]["cells"][c]["games_per_team"])
    return lanes


def want(p: Mapping[str, Any], t: str, cell: str) -> Dict[str, Any]:
    """What the chunk of ``(t, cell)`` must say, and what the player is asked to play (X71's chunk identity plus
    the team paths and the playing commit)."""
    u = p["units"][t]
    c = u["cells"][cell]
    return {"schema": REHEARSAL_SCHEMA if p["rehearsal"] else CHUNK_SCHEMA, "target_tag": t, "cell": cell,
            "path": c["path"], "sha256": c["sha256"], "target": u["target"], "target_sha256": u["target_sha256"],
            "team_paths": list(p["team_paths"]), "teams": [list(x) for x in p["teams"]], "seed": p["seed"],
            "games_per_team": c["games_per_team"], "regime": p["regime"], "play_commit": p["play_commit"]}


def chunk_file(ledger: Path, t: str, cell: str) -> Path:
    return Path(ledger) / f"{t}__{cell}.json"


def banked_chunk(ledger: Path, w: Mapping[str, Any]) -> Optional[Dict[str, Any]]:
    """The banked chunk of ``w``'s cell, or ``None``; one banked for another read is a refusal, never replayed
    over."""
    f = chunk_file(ledger, w["target_tag"], w["cell"])
    if not f.is_file():
        return None
    got: Dict[str, Any] = json.loads(f.read_text())
    seen = {k: got.get(k) for k in w}
    if seen != dict(w):
        diff = {k: (seen[k], w[k]) for k in w if seen[k] != w[k]}
        raise EPrimeRefused(EXIT_REFUSED, f"{f}: banked for another read (banked, wanted): {diff}")
    return got


def _sums(counts: Mapping[str, Mapping[str, Any]]) -> Dict[str, int]:
    return {k: sum(int(c[k]) for c in counts.values()) for k in ("wins", "finished", "attempted", "ties")}


def collect(p: Mapping[str, Any], ledger: Path, *, record: Optional[Path] = None) -> Dict[str, Any]:
    """Every planned cell from its banked chunk (the reused one from X71's record, re-verified): ``{cells,
    by_team}`` keyed by target then cell."""
    cells: Dict[str, Dict[str, Dict[str, int]]] = {}
    by_team: Dict[str, Dict[str, Dict[str, List[int]]]] = {}
    keys = sorted(x[1] for x in p["teams"])
    for t, u in p["units"].items():
        for cell in CELLS:
            if cell not in u["cells"]:
                continue
            reuse = u["cells"][cell]["reuses"]
            if reuse:
                b = x71_banked(record, None)
                if b["chunks"].get(reuse["chunk"]) != reuse["sha256"]:
                    raise EPrimeRefused(EXIT_REFUSED, f"X71's {reuse['chunk']} is not the chunk the plan reuses "
                                                      f"(sha256 {reuse['sha256'][:12]})")
                cells.setdefault(t, {})[cell] = dict(b["cells"][X71_TAG][cell])
                by_team.setdefault(t, {})[cell] = dict(b["by_team"][X71_TAG][cell])
                continue
            w = want(p, t, cell)
            got = banked_chunk(ledger, w)
            f = chunk_file(ledger, t, cell)
            if got is None:
                raise EPrimeRefused(EXIT_REFUSED, f"{f.name} is not banked (play first)")
            if sorted(got["counts"]) != keys:
                raise EPrimeRefused(EXIT_REFUSED, f"{f}: its teams are {sorted(got['counts'])}")
            if got.get("transport") != p["x71_transport"]:
                raise EPrimeRefused(EXIT_REFUSED, f"{f}: played on {got.get('transport')!r}, X71's banked cells on "
                                                  f"{p['x71_transport']!r}")
            agg = _sums(got["counts"])
            if agg["attempted"] != w["games_per_team"] * N_TEAMS:
                raise EPrimeRefused(EXIT_REFUSED, f"{f}: {agg['attempted']} games attempted, planned "
                                                  f"{w['games_per_team'] * N_TEAMS}")
            cells.setdefault(t, {})[cell] = agg
            by_team.setdefault(t, {})[cell] = {k: [c["wins"], c["finished"]] for k, c in got["counts"].items()}
    return {"cells": cells, "by_team": by_team}


def fork_dose(p: Mapping[str, Any]) -> Dict[str, Dict[str, Any]]:
    """§15.9's dose row of each A3′ fork, by fork seed (``main.dose.read_run`` on its run dir): ``lr_median``, its
    ratio to C0's registered 1.005e-04, and ``lr_moved`` = the ratio is off 1 by more than 10 % (the ``LR-MOVED``
    label, never a VOID; ``None`` when the run states no rate: the read lists the seed under ``lr_unknown`` and
    ``decide`` refuses until the caller rules it)."""
    from main import dose

    out: Dict[str, Dict[str, Any]] = {}
    for u in p["units"].values():
        if u["side"] != U.SIDES[0]:
            continue
        row = dose.read_run(str(Path(u["target"]).parent))
        lr = row.get("lr_median")
        ratio = float(lr) / C0_LR_MEDIAN if isinstance(lr, (int, float)) and not isinstance(lr, bool) else None
        out[str(u["seed"])] = {"run": u["target_run"], "lr_median": lr, "ratio_to_c0": ratio,
                               "lr_moved": None if ratio is None else abs(ratio - 1.0) > LR_MOVED_BAR,
                               "n_epochs": row.get("n_epochs"), "effective_batch": row.get("effective_batch"),
                               "source": row.get("source"), "error": row.get("error")}
    return out


def read_doc(p: Mapping[str, Any], ledger: Path, *, record: Optional[Path] = None) -> Dict[str, Any]:
    """The read document (module docstring) from the banked chunks. A rehearsal plan is refused: its cells are not
    the registered counts."""
    if p["rehearsal"]:
        raise EPrimeRefused(EXIT_REFUSED, "a rehearsal has no read")
    got = collect(p, ledger, record=record)
    rule = U.rule()
    units: Dict[str, Dict[str, Dict[str, List[int]]]] = {}
    for t, u in p["units"].items():
        units.setdefault(u["side"], {})[str(u["seed"])] = {
            c: [got["cells"][t][c][k] for k in ("wins", "finished", "attempted")] for c in CELLS}
    probs = rule["unit_problems"](units)
    reuse = p["units"][REUSED[0]]["cells"][REUSED[1]]["reuses"]
    doses = fork_dose(p)
    return {"schema": READ_SCHEMA, "prereg": U.PREREG, "rule": U.RULE_FILE, "decides": "nothing by itself: the "
            "class is `python -m main.a3p.decide <this file> <gf.json>`", "units": units,
            "unit_problems": probs, "stat": None if probs else rule["e_prime"](units), "x71_c0": rule["x71_c0"](),
            "cells": got["cells"], "by_team": got["by_team"], "transport": p["x71_transport"],
            "regime": p["regime"], "seed": p["seed"], "play_commit": p["play_commit"], "banked": reuse,
            "fork_dose": doses, "lr_moved": sorted(s for s, d in doses.items() if d["lr_moved"]),
            "lr_unknown": sorted(s for s, d in doses.items() if d["lr_moved"] is None),
            "plan": dict(p)}


def exit_of(doc: Mapping[str, Any]) -> int:
    return EXIT_INCONCLUSIVE if doc["unit_problems"] else EXIT_OK


# ------------------------------------------------------------------------------------------------- the driver
def _venue_problems(play_dir: Path, run: Callable[..., Any]) -> List[str]:
    head = run(["git", "-C", str(play_dir), "rev-parse", "HEAD"], capture_output=True, text=True)
    if head.returncode != 0 or head.stdout.strip() != PLAY_COMMIT:
        return [f"{play_dir} is at {head.stdout.strip() or 'no commit'}, and §15.4 plays every cell at X71's play "
                f"commit {PLAY_COMMIT}"]
    dirty = run(["git", "-C", str(play_dir), "status", "--porcelain", "--untracked-files=no", "--", "src", "data"],
                capture_output=True, text=True)
    if dirty.returncode != 0 or dirty.stdout.strip():
        return [f"{play_dir} has tracked changes under src/ or data/: {dirty.stdout.strip()[:200]!r}"]
    return []


def _inside(path: Path, root: Path) -> bool:
    return (os.path.realpath(path) + os.sep).startswith(os.path.realpath(root) + os.sep)


def play_argv(py: str, play_dir: Path, want_file: Path, out: Path, cpus: str, *, mem_gb: int = MEM_GB,
              max_s: int = CHUNK_MAX_S) -> List[str]:
    """One cell's command: the by-path player on the play checkout's code, in rule 5b's shape, its RUN time
    bounded (queue wait never counts)."""
    return ["nice", "-n", "19", "taskset", "-c", cpus, str(repo_path("scripts", "ops") / "mem_cap.sh"),
            "--name", f"a3p_eprime_{out.stem}", "--max-run-s", str(int(max_s)), str(int(mem_gb)), py, "-P",
            str(PLAYER),
            "--want", str(want_file), "--out", str(out), "--checkout", str(play_dir)]


def _lock(path: Path, why: str, *, shared: bool = False) -> Any:
    f = open(path, "a")
    try:
        fcntl.flock(f, (fcntl.LOCK_SH if shared else fcntl.LOCK_EX) | fcntl.LOCK_NB)
    except OSError as exc:
        f.close()
        raise EPrimeRefused(EXIT_HOLD, why) from exc
    return f


def _locks(work: Path, lane: Optional[Tuple[int, int]]) -> List[Any]:
    """This driver's lock(s). The READING driver holds ``lock`` exclusively; a lane holds it SHARED (so the read
    waits for every lane, and no lane starts under a reading driver) and its own lane lock exclusively. One lane
    count a work dir (``lanes.json``)."""
    if lane is None:
        return [_lock(work / "lock", f"another driver holds {work / 'lock'}: a lane is still playing, or another "
                                     f"reading driver runs (the read waits for every lane)")]
    i, n = lane
    held = [_lock(work / "lock", f"a reading driver holds {work / 'lock'}: no lane starts under it", shared=True)]
    try:
        nf = work / "lanes.json"
        if nf.is_file() and json.loads(nf.read_text()) != {"lanes": n}:
            raise EPrimeRefused(EXIT_HOLD, f"{nf} names another lane count than {n}: one split of the cells a "
                                           f"work dir")
        held.append(_lock(work / f"lock.lane{i}of{n}", f"another driver holds lane {i}/{n} of {work}"))
        nf.write_text(json.dumps({"lanes": n}))
    except EPrimeRefused:
        for f in held:
            f.close()
        raise
    return held


def parse_lane(text: Optional[str]) -> Optional[Tuple[int, int]]:
    if text is None:
        return None
    try:
        i, n = (int(x) for x in text.split("/"))
    except ValueError as exc:
        raise EPrimeRefused(EXIT_USAGE, f"--lane {text!r} is not I/N") from exc
    if not 1 <= i <= n <= 4:
        raise EPrimeRefused(EXIT_USAGE, f"--lane {text!r}: 1 <= I <= N <= 4 (the heavy slots admit four jobs)")
    return i, n


def drive(play_dir: Path, work: Path, *, models_dir: Optional[Path] = None, record: Optional[Path] = None,
          rehearsal_games: Optional[int] = None, only: Optional[Sequence[str]] = None, k0_only: bool = False,
          lane: Optional[Tuple[int, int]] = None, run: Callable[..., Any] = subprocess.run,
          py: Optional[str] = None, cpus: Optional[str] = None, mem_gb: int = MEM_GB,
          max_s: Optional[int] = None) -> int:
    """Plan, play the cells not banked yet (one a heavy slot), write the read ONCE. Returns the exit code (module
    docstring). ``run`` is ``subprocess.run`` (the tests pass a recorder). ``max_s`` bounds one cell's run
    (default :data:`CHUNK_MAX_S`; a rehearsal's :data:`REHEARSAL_MAX_S`)."""
    work, play_dir = Path(work), Path(play_dir)
    locks: List[Any] = []

    def say(msg: str) -> None:
        print(msg, flush=True)
        with open(work / "run.log", "a", encoding="utf-8") as f:
            f.write(msg + "\n")

    try:
        try:
            try:
                archive = U.models(models_dir)
            except U.UnitsError as exc:
                raise EPrimeRefused(EXIT_REFUSED, str(exc)) from exc
            for root, what in ((repo_path(), "this checkout"), (play_dir, "the play checkout"),
                               (archive, "models/")):
                if _inside(work, root):
                    print(f"[a3p eprime] HOLD (exit {EXIT_HOLD}): the work dir {work} is inside {what}", flush=True)
                    return EXIT_HOLD
            work.mkdir(parents=True, exist_ok=True)
            locks = _locks(work, lane)
            out = work / READ
            if out.is_file():
                doc = json.loads(out.read_text())
                say(f"[a3p eprime] DONE before: {out} exists (the read is written ONCE); nothing was played or read")
                return exit_of(doc)
            probs = _venue_problems(play_dir, run)
            if probs:
                raise EPrimeRefused(EXIT_HOLD, "; ".join(probs))
            p = plan(models_dir=models_dir, record=record, rehearsal_games=rehearsal_games, only=only,
                     k0_only=k0_only, teams_root=play_dir)
            pf = work / ("rehearsal_plan.json" if p["rehearsal"] else "plan.json")
            text = json.dumps(p, indent=1, sort_keys=True) + "\n"
            if pf.is_file() and pf.read_text() != text:
                raise EPrimeRefused(EXIT_HOLD, f"{pf} is another plan (a file moved, or another read's work dir)")
            pf.write_text(text)
            ledger = work / ("rehearsal_ledger" if p["rehearsal"] else "ledger")
            ledger.mkdir(exist_ok=True)
            py = py or os.environ.get("GEN3AI_PYTHON") or sys.executable
            env = dict(os.environ, PYTHONPATH=str(play_dir / "src"), CUDA_VISIBLE_DEVICES="", OMP_NUM_THREADS="1")
            env.pop("GEN3AI_TEST_ALLOW_GPU", None)
            if cpus is None:
                from utils.core_split import agent_cpus

                cpus = agent_cpus()
            mine = played(p) if lane is None else lane_cells(p, lane[1])[lane[0] - 1]
            say(f"[a3p eprime]{' REHEARSAL' if p['rehearsal'] else ''}"
                + (f" lane {lane[0]}/{lane[1]}" if lane else "")
                + f": {len(mine)} of {len(played(p))} played cell(s) are this driver's; play commit "
                  f"{p['play_commit'][:8]} at {play_dir}; ledger {ledger}")
            for t, cell in mine:
                w = want(p, t, cell)
                if banked_chunk(ledger, w) is not None:
                    say(f"[a3p eprime] {t}/{cell}: banked before")
                    continue
                wf = ledger / f"want_{t}__{cell}.json"
                wf.write_text(json.dumps(w, indent=1, sort_keys=True) + "\n")
                bound = max_s if max_s is not None else REHEARSAL_MAX_S if p["rehearsal"] else CHUNK_MAX_S
                argv = play_argv(py, play_dir, wf, chunk_file(ledger, t, cell), cpus, mem_gb=mem_gb, max_s=bound)
                say(f"[a3p eprime] {t}/{cell}: " + " ".join(argv))
                with open(work / "run.log", "a", encoding="utf-8") as lf:
                    rc = run(argv, cwd=str(play_dir), env=env, stdout=lf, stderr=subprocess.STDOUT).returncode
                if rc == PLAYER_REFUSED_RC:
                    raise EPrimeRefused(EXIT_REFUSED, f"{t}/{cell}: the player REFUSED (see {work / 'run.log'})")
                if rc == MEM_CAP_BOUND_RC:
                    raise EPrimeRefused(EXIT_BOUND, f"{t}/{cell}: ran past its bound and banked nothing (an "
                                                    f"indivisible cell: measure the rate before raising "
                                                    f"--max-chunk-s)")
                if rc != 0:
                    raise EPrimeRefused(EXIT_CHUNK, f"{t}/{cell}: the player exited {rc} (see {work / 'run.log'}); "
                                                    f"re-run to resume")
                if banked_chunk(ledger, w) is None:
                    raise EPrimeRefused(EXIT_BOUND, f"{t}/{cell}: the player exited 0 and banked nothing")
            if lane is not None:
                say(f"[a3p eprime] lane {lane[0]}/{lane[1]}: its share is banked; the read is `drive` without "
                    f"--lane, once every lane ends")
                return EXIT_OK
            if p["rehearsal"]:
                got = collect(p, ledger, record=record)
                (work / "rehearsal.json").write_text(json.dumps(
                    {"schema": "a3p_eprime_rehearsal_v1", "note": "a REHEARSAL of the tool path: counts only, no "
                     "statistic, never a read", "cells": got["cells"], "by_team": got["by_team"]},
                    indent=1, sort_keys=True) + "\n")
                say(f"[a3p eprime] REHEARSAL: {len(played(p))} cell(s) banked in {ledger} (no read)")
                return EXIT_OK
            doc = read_doc(p, ledger, record=record)
            with open(out, "x", encoding="utf-8") as f:
                f.write(json.dumps(doc, indent=1, sort_keys=True) + "\n")
        except EPrimeRefused as exc:
            msg = f"[a3p eprime] {'HOLD' if exc.code == EXIT_HOLD else 'REFUSED'} (exit {exc.code}): {exc}"
            say(msg) if work.is_dir() else print(msg, flush=True)
            return exc.code
        say(_summary(doc, out))
        return exit_of(doc)
    finally:
        for f in locks:
            f.close()


def _summary(doc: Mapping[str, Any], out: Path) -> str:
    lines = [f"[a3p eprime] READ: {out}"]
    st = doc.get("stat")
    if st is None:
        lines += [f"  - unreadable: {p}" for p in doc["unit_problems"]]
    else:
        rep = st["reported"]
        lines.append(f"  E′ = {st['e_prime_pp']:+.2f} pp, 90 % interval [{st['interval90_pp'][0]:+.2f}, "
                     f"{st['interval90_pp'][1]:+.2f}] (df {st['df']:.2f}); mean L(c0) "
                     f"{st['control']['mean_l_pp']:+.2f} pp, lower end {st['control']['lower_pp']:+.2f}")
        lines.append(f"  reported, no class: E_raw {rep['e_raw_pp']:+.2f} pp [{rep['e_raw_interval90_pp'][0]:+.2f}, "
                     f"{rep['e_raw_interval90_pp'][1]:+.2f}]; dk0 {rep['dk0_pp']:+.2f} pp "
                     f"[{rep['dk0_interval90_pp'][0]:+.2f}, {rep['dk0_interval90_pp'][1]:+.2f}]")
        lines += [f"  - near a boundary: {n}" for n in st["near_boundary"]]
    for seed, d in sorted((doc.get("fork_dose") or {}).items()):
        if d["lr_moved"] is None:
            lines.append(f"  - a3p s{seed}: no lr_median on record ({d['error']}): rule LR-MOVED by hand "
                         f"(decide --lr-moved {seed} or --lr-not-moved {seed}; decide refuses without one)")
        elif d["lr_moved"]:
            lines.append(f"  - a3p s{seed}: LR-MOVED (lr_median {d['lr_median']:.4g}, {d['ratio_to_c0']:.3f} x C0's): "
                         f"the label travels with the class")
    lines.append(f"  next: python -m main.a3p.decide {out} <gf.json> --out <verdict.json>")
    return "\n".join(lines)


def main(argv: Optional[Sequence[str]] = None) -> int:
    ap = argparse.ArgumentParser(prog="python -m main.a3p.eprime", description=(__doc__ or "").split("\n\n")[0])
    sub = ap.add_subparsers(dest="cmd", required=True)
    for name in ("plan", "drive"):
        q = sub.add_parser(name)
        q.add_argument("--models-dir", type=Path, default=None, help="where the runs are (default: main's models/)")
        q.add_argument("--x71-record", type=Path, default=None, help="X71's record (default: this checkout's)")
        q.add_argument("--rehearsal-games", type=int, default=None, help="REHEARSAL: games a team; no read")
        q.add_argument("--target", action="append", default=None, choices=U.TAGS,
                       help="REHEARSAL only: narrow to this target (repeatable)")
        q.add_argument("--k0-only", action="store_true", help="REHEARSAL only: the k0 cells alone (no responder)")
        q.add_argument("--play-dir", type=Path, required=name == "drive", default=None,
                       help="a checkout AT X71's play commit, Rust eval core built (plan: where the recorded team "
                            "files are read; default this checkout)")
        if name == "drive":
            q.add_argument("--work-dir", type=Path, required=True, help="outside every checkout and models/")
            q.add_argument("--lane", default=None, help="I/N: play only lane I's share of the cells; no read")
            q.add_argument("--mem-gb", type=int, default=MEM_GB)
            q.add_argument("--max-chunk-s", type=int, default=None,
                           help=f"one cell's run bound (default {CHUNK_MAX_S}; a rehearsal's {REHEARSAL_MAX_S})")
    a = ap.parse_args(argv)
    paths = {k: (None if v is None else Path(os.path.abspath(v))) for k, v in vars(a).items()
             if k in ("models_dir", "x71_record", "play_dir", "work_dir")}
    try:
        if a.cmd == "plan":
            print(json.dumps(plan(models_dir=paths["models_dir"], record=paths["x71_record"],
                                  rehearsal_games=a.rehearsal_games, only=a.target, k0_only=a.k0_only,
                                  teams_root=paths["play_dir"] or repo_path()), indent=1, sort_keys=True))
            return EXIT_OK
        play_dir, work = paths["play_dir"], paths["work_dir"]
        assert play_dir is not None and work is not None
        return drive(play_dir, work, models_dir=paths["models_dir"], record=paths["x71_record"],
                     rehearsal_games=a.rehearsal_games, only=a.target, k0_only=a.k0_only,
                     lane=parse_lane(a.lane), mem_gb=a.mem_gb, max_s=a.max_chunk_s)
    except EPrimeRefused as exc:
        print(f"[a3p eprime] REFUSED: {exc}", file=sys.stderr)
        return exc.code


if __name__ == "__main__":
    raise SystemExit(main())
