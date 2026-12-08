"""X75's VOID guards (PREREG §11; the reader's spec is §16.11), read on ONE finished leg. Read-only everywhere.

    python -m main.x75.guards leg --run rb_x75_b1c_s5101 --leg 1 --launcher-log L --rc N --dry-run D --starts S --out F
    python -m main.x75.guards standin --run rb_x73_ctl_s7361 --launcher-log L --rc N --dry-run D --starts S --out F

``L`` is the launcher's own log of THAT launch, ``N`` the launcher's exit code, ``D`` the transcript of the launcher's
``--dry-run`` the chain took before that launch and ``S`` the chain's ``<leg>.starts.tsv`` (§16.6). All four are the
CHAIN's records: this reader cannot see them otherwise, so a missing one is a usage error, never a pass.

**A leg.** Leg 1 is the FORK of the archive copy of the parent's 300M final into the new run dir, to 350,000,000;
leg 2 is a RESTART of the fork run from its own ``final_model.zip``, to 400,000,000 (§3, §4.1). A launch holds one
or more STARTS of the child: the launch itself, then one for each restart inside it.

**One record a leg** (schema ``x75_void_guards_v1``): every guard with ``PASS`` or ``VOID`` and what was read,
``void``, ``void_guards`` and the sha256 of the ``final_model.zip`` judged. **A VOID is a HOLD** (§11): this reader
relaunches nothing. A guard that cannot be read is VOID, never a pass. Leg 1's record holds the ten guards of
:data:`GUARDS`; leg 2's the eight without ``pool_seed`` and ``inherit`` (§16.11 item 6 is leg 1's).

* ``finished``: the launcher's exit code 0; the launcher log's ``Last step`` at or past the leg's target;
  ``final_model.zip``; the newest periodic checkpoint within 98,304 steps (one rollout) of the last step and not
  past it.
* ``k9b``: K9(b) PASS over the fork's OWN rows through the leg's step, by the X35 kit's reader
  (``main.x35.batch.k9b_read``, the function behind ``python -m main.x35.kit k9b --run-dir``: it cuts at the fork
  step; ``main.b1.look check-run`` is not a fork's judge). The reader's cut is the parent's step; the full child
  log exists and no rotation of it carries the non-finite FATAL line; and the rows COVER the fork's steps, in
  integers: judged rows x 98,304 x 10 >= 9 x (last step - fork step).
* ``pin``: the launcher log names the pin and no other; ``pin_history`` is ONE entry at the pin (a restart of a
  fork keeps one entry); torch ``2.8.0+cu126`` in ``metadata.json`` and in that entry.
* ``parent``: leg 1: the dry run's role line ``FORK of <the archive parent dir>``, the lineage record (role
  ``fork``; the fork parent's run name, sha256, step and directory) and ``main.sidecar_audit`` (no pin split, no
  sidecar off the run's pin, the run's hash the pin). Leg 2: the dry run's role line ``RESTART of <the fork run's
  dir>``.
* ``starts``: every row of the starts file loaded the file §11 allows for its kind of start, and passed §16.6
  item 2. :func:`starts` holds the rule; in short: the rows are the launcher log's ``Child PID N started`` lines,
  pid for pid; the launch loads the argv's ``--model``; an interval restart loads the run's own
  ``final_model_interrupted.zip``; any other restart is a crash restart and loads the file the launcher's line
  names, inside the run's own dir; the child's ``Loading existing model from`` line of that start agrees; the
  hyperparameter table's row ``|    ent_coef   | 0.0125   |`` follows every start, no row at another value; and
  neither ``[MAGNET] --magnet-kl-coef`` nor ``[ModelVersion] FATAL`` is in this launch's child output or its
  launcher log. Leg 1's first start also shows §16.6 item 3's ``[LearnerSeed]`` line at the parent's step.
* ``pool_seed`` (leg 1): ``snapshots/pool_seed.json`` is schema 2, 20 snapshots, none dropped, none later, seeded
  from the parent (its name and the directory the fork was made from) at the parent's step, and the startup line
  ``[step filter <= N: ...]`` agrees.
* ``inherit`` (leg 1): ``tb/INHERITED_FROM.json`` names that parent, that directory and that step (``fork_step``
  and ``truncated_at_step``).
* ``matchup``: the LAST entry of ``metadata.json``'s ``matchup_history`` carries the parents' matchup hash.
* ``lever``: ``ent_coef`` 0.0125 in ``metadata.json`` and its ``cli_args``; ``magnet_kl_coef`` 0.0 or absent
  (``metadata.json``, ``model_config.json``, ``cli_args``) and no magnet sidecar; ``cli_args.seed`` the lineage's;
  ``fork_lr`` None and ``lr_frozen`` false in ``metadata.json``'s ``dose`` block.
* ``dose``: ``main.dose`` reads 10 epochs and an effective batch of 65,536, shape stable.

REPORTED beside them, never a guard: the leg's first learning rate against the parent's (leg 2: leg 1's) last,
``lr_median`` and ``lr_last`` from ``main.dose``, the entropy's last-20 mean (``main.x72.floor``'s statistic at the
last step), ``time/fps``, ``torch_version``, ``init_num_threads``, and how ``original_command`` (the lineage's
first launch) and ``launcher_command`` (this launch) differ from §4.1's argv.

**A stand-in** (``standin``) is one of X73's three unchanged forks of the same parents at the same pin, judged by
the same code under X73's parameters: the leg-1 fork form made from the parent's RUN DIR, typed seed 7361..7363,
target 320,000,000, a 24-hour interval and no ``--log-level``. Its record says ``"standin": true``. ``leg`` refuses
any run that is not X75's.

Exit codes: 0 no guard is VOID · 3 VOID (a HOLD) · 2 usage (a missing input, an unknown run or leg).
"""
from __future__ import annotations

import argparse
import contextlib
import datetime as _dt
import json
import os
import re
import shlex
import sys
from dataclasses import dataclass, field
from functools import cached_property
from pathlib import Path
from typing import Any, Callable, Dict, List, Mapping, Optional, Sequence, Tuple

from main.x73 import forks as X73
from utils.hashing import sha256_file
from utils.paths import gen3ai_archive_dir, main_models_dir

SCHEMA = "x75_void_guards_v1"
PREREG = "designs/research_state/measurements/x75_b1_dose_2026-12-07/PREREG.md"
PASS, VOID = "PASS", "VOID"
FORK, RESTART = "FORK", "RESTART"

# ------------------------------------------------------------------------------- X75's parameter set (the ONE copy)
#: parent run -> (its 300M final's step, that file's sha256, the lineage's ``--seed``) [PREREG §2.1]
PARENTS: Dict[str, Tuple[int, str, int]] = {
    "rb_b1c_s5101": (300_029_717, "cdcc7f76735dcff5f3c7f8fb4b95bf111fcd4992e4f8f287da35e22c91c06b74", 5101),
    "rb_b1c_s5102": (300_028_635, "9289ce5e5ec35cb4a0f65eae114b604b8d360ab0c8bd1eab547dac726198f807", 5102),
    "rb_b1c_s5110": (300_032_754, "586e4805961f190d176e7f2e98974c55ea75a9bdeb024df04b1b0d3463a89c0a", 5110),
}
#: the fork run of a lineage [PREREG §2.1]
RUN_FORMAT = "rb_x75_b1c_s{seed}"
#: leg -> its ``--steps`` [PREREG §3, §16.2]
TARGETS: Dict[int, int] = {1: 350_000_000, 2: 400_000_000}
#: the training pin of every leg [PREREG §3, §16.2]
PIN = "15136b61634b667bb9da5ccc6647ff9265238829"
#: the torch every leg runs and records [PREREG §4.2, §11]
TORCH = "2.8.0+cu126"
#: ``--restart-interval-hours`` of every leg [PREREG §3, §4.1]
INTERVAL_HOURS = 6
#: the archive parents live at ``<archive>/x75_b1_dose/parents/<parent>/`` [PREREG §2.1, §16.1]
ARCHIVE_SUBDIR = ("x75_b1_dose", "parents")
#: the lever's record: no lever [PREREG §2.1, §11]
ENT_COEF = 0.0125
#: the parents' matchup hash, which a fork must still carry [PREREG §11]
MATCHUP_HASH = "fb823b7177"
#: one rollout: the newest checkpoint is within it of the last step, and a K9(b) row stands for it [PREREG §11]
ONE_ROLLOUT = 98_304
#: K9(b)'s rows cover at least this share of the fork's steps "through the leg's step" [PREREG §11], in integers
COVER_NUM, COVER_DEN = 9, 10
N_EPOCHS, EFFECTIVE_BATCH = 10, 65_536          # [PREREG §11]
POOL_SEED_SCHEMA, POOL_SNAPSHOTS = 2, 20        # [PREREG §11, §16.6 item 3]
#: X73's unchanged forks' target: Segment B's stop level + X73's 20,000,000 (its PREREG §2)
STANDIN_TARGET = 300_000_000 + X73.FORK_STEPS
STANDIN_INTERVAL_HOURS = 24

# ------------------------------------------------------------------------------------------- the pin's line forms
#: each is the pin's own print (``designs/tools/x75_tools.md`` cites the source lines at ``15136b61``)
START_RE = re.compile(r"Child PID (\d+) started")
INTERVAL_FORMAT = "Restart interval ({minutes:.1f}m) elapsed — restarting at rollout boundary"   # [PREREG §11 (b)]
RESTART_RE = re.compile(r"Restarting from (\S+)\s*$")
CRASH_RESTART_RE = re.compile(r"Auto-restart #\d+ after crash from (\S+)\s*$")
ATTACH_RE = re.compile(r"^=+ child attached .*\(pid (\d+)\) =+\s*$")
LOAD_RE = re.compile(r"^Loading existing model from (.+?)\s*$")
ENT_ROW = re.compile(r"ent_coef   \| (\S+)")
CTL_ROW = "|    ent_coef   | 0.0125   |"                         # [PREREG §16.6 item 2]
MAGNET_LINE = "[MAGNET] --magnet-kl-coef"
VERSION_FATAL = "[ModelVersion] FATAL"
SEED_LINE = "[LearnerSeed] --seed {seed}:"                       # [PREREG §16.6 item 3]
SEED_AT = "for the segment at step {step:,}"
FILTER_RE = re.compile(r"\[step filter <= (\d+): ")
FILTER_OFF = "step filter OFF"
ROLE_RE = re.compile(r"^\s*role\s*:\s*(\S+) of (.+?)\s*$")
STEPS_RE = re.compile(r"^\s*steps\s*:\s*--steps [\d,]+ vs checkpoint at ([\d,]+)")
INTERRUPTED = "final_model_interrupted.zip"
#: the kinds of a starts row [PREREG §16.6 item 1]
LAUNCH, INTERVAL, CRASH = "launch", "interval", "crash"

GUARDS = ("finished", "k9b", "pin", "parent", "starts", "pool_seed", "inherit", "matchup", "lever", "dose")
#: read on the FORK launch only [PREREG §16.11 item 6]
LEG1_ONLY = ("pool_seed", "inherit")
EXIT_OK, EXIT_USAGE, EXIT_VOID = 0, 2, 3

Check = Tuple[List[str], Dict[str, Any]]


class GuardError(ValueError):
    """An input a guard needs is missing or unreadable: that guard is VOID with this as its problem."""


class UsageError(ValueError):
    """Not a leg this reader knows, or a missing input: exit 2."""


# ------------------------------------------------------------------------------------------------- the leg judged
@dataclass(frozen=True)
class Spec:
    """One judged launch: what the registration says it is. Built by :func:`leg_spec` / :func:`standin_spec`."""
    run: str                        # the judged run
    seed: int                       # the lineage's ``--seed``
    leg: int                        # 1 | 2
    form: str                       # FORK | RESTART: the launch's role
    target: int                     # the leg's ``--steps``
    parent_run: str
    parent_step: int
    parent_sha256: str
    parent_dir: Path                # the directory the fork was made FROM
    models: Path                    # the run archive
    interval_hours: int
    log_level: Optional[str]        # the typed ``--log-level`` (None: untyped)
    standin: bool

    @property
    def run_dir(self) -> Path:
        return self.models / self.run

    @property
    def model(self) -> Path:
        """The launch's ``--model``: what its FIRST start loads."""
        return (self.parent_dir if self.form == FORK else self.run_dir) / "final_model.zip"

    @property
    def guards(self) -> Tuple[str, ...]:
        return GUARDS if self.form == FORK else tuple(g for g in GUARDS if g not in LEG1_ONLY)


def run_name(seed: int) -> str:
    return RUN_FORMAT.format(seed=seed)


def archive_parents_dir() -> Path:
    """Where the archive parents live by default (``$GEN3AI_ARCHIVE_DIR`` moves the archive)."""
    return gen3ai_archive_dir().joinpath(*ARCHIVE_SUBDIR)


def _models(models_dir: Optional[Path]) -> Path:
    m = Path(models_dir) if models_dir is not None else main_models_dir()
    if m is None or not Path(m).is_dir():
        raise UsageError("no run archive (models/) to read from: set $GEN3AI_MODELS_DIR or pass --models-dir")
    return Path(m)


def leg_spec(run: str, leg: int, *, models_dir: Optional[Path] = None, archive_parents: Optional[Path] = None,
             parents: Optional[Mapping[str, Tuple[int, str, int]]] = None) -> Spec:
    """Leg ``leg`` (1 | 2) of the fork run ``run``. ``parents`` replaces §2.1's table (tests: a synthetic file
    cannot hash to a registered sha256); the CLI never passes it."""
    table = dict(PARENTS if parents is None else parents)
    by_run = {run_name(v[2]): k for k, v in table.items()}
    if run not in by_run:
        raise UsageError(f"{run!r} is not an X75 fork run ({sorted(by_run)}); a stand-in is read by `standin`")
    if isinstance(leg, bool) or leg not in TARGETS:
        raise UsageError(f"leg {leg!r} is not one of {sorted(TARGETS)}")
    parent = by_run[run]
    step, sha, seed = table[parent]
    arch = Path(archive_parents) if archive_parents is not None else archive_parents_dir()
    return Spec(run=run, seed=seed, leg=leg, form=FORK if leg == 1 else RESTART, target=TARGETS[leg],
                parent_run=parent, parent_step=step, parent_sha256=sha, parent_dir=arch / parent,
                models=_models(models_dir), interval_hours=INTERVAL_HOURS, log_level="periodic", standin=False)


def standins() -> Dict[str, Tuple[int, str]]:
    """X73's three unchanged forks: run -> (its typed seed, its parent), from X73's own tables."""
    fmt, seeds = X73.ARMS[X73.CTL]
    return {fmt.format(seed=s): (s, X73.PARENTS[i]) for i, s in enumerate(seeds)}


def standin_spec(run: str, *, models_dir: Optional[Path] = None,
                 parents: Optional[Mapping[str, Tuple[int, str, int]]] = None) -> Spec:
    """An X73 unchanged fork under X73's parameters (module docstring): the leg-1 fork form from the parent's RUN
    DIR."""
    table = dict(PARENTS if parents is None else parents)
    known = standins()
    if run not in known:
        raise UsageError(f"{run!r} is not a stand-in ({sorted(known)})")
    seed, parent = known[run]
    step, sha, _seed = table[parent]
    models = _models(models_dir)
    return Spec(run=run, seed=seed, leg=1, form=FORK, target=STANDIN_TARGET, parent_run=parent, parent_step=step,
                parent_sha256=sha, parent_dir=models / parent, models=models,
                interval_hours=STANDIN_INTERVAL_HOURS, log_level=None, standin=True)


def registered_argv(spec: Spec, *, first: bool = False) -> List[str]:
    """§4.1's launcher argv (after ``python -m main.launcher``) of this launch; ``first`` = of the lineage's FIRST
    launch (leg 1's fork), which ``original_command`` keeps through every later leg."""
    head = ["--restart-interval-hours", str(spec.interval_hours), "--pin-commit", PIN, "--model"]
    level = ["--log-level", spec.log_level] if spec.log_level else []
    if first or spec.form == FORK:
        steps = spec.target if spec.form == FORK else TARGETS[1]
        return [*head, str(spec.parent_dir / "final_model.zip"), "--steps", str(steps), "--device", "cuda", *level,
                "--seed", str(spec.seed), "--run-name", spec.run]
    return [*head, str(spec.model), "--steps", str(spec.target), "--device", "cuda", *level]


# ---------------------------------------------------------------------------------------------- reading the inputs
def _text(path: Path) -> str:
    return Path(path).read_text(encoding="utf-8", errors="replace")


def _json(path: Path) -> Dict[str, Any]:
    try:
        doc = json.loads(Path(path).read_text(encoding="utf-8"))
    except (OSError, ValueError) as exc:
        raise GuardError(f"{path}: unreadable ({exc})") from exc
    if not isinstance(doc, dict):
        raise GuardError(f"{path}: not a JSON object")
    return doc


def _dict(x: Any) -> Dict[str, Any]:
    return x if isinstance(x, dict) else {}


def _num(x: Any, want: float) -> bool:
    return not isinstance(x, bool) and isinstance(x, (int, float)) and float(x) == want


def _real(path: Any, base: Optional[Path] = None) -> str:
    """The real path of ``path`` (``~`` expanded); a relative one is read against ``base``."""
    p = Path(str(path)).expanduser()
    return os.path.realpath(p if p.is_absolute() or base is None else Path(base) / p)


@dataclass(frozen=True)
class Start:
    """One start of the child, as the LAUNCHER's log tells it: its pid and the restart lines since the start before
    it (none at the launch)."""
    pid: int
    interval: bool                  # the interval line (:data:`INTERVAL_FORMAT`) stands before this start
    restarting: Tuple[str, ...]     # the names of ``Restarting from <file>`` lines before it
    crash: Tuple[str, ...]          # the names of ``Auto-restart #n after crash from <file>`` lines before it

    @property
    def named(self) -> Optional[str]:
        """The file the launcher's LAST restart line before this start names."""
        return self.crash[-1] if self.crash else self.restarting[-1] if self.restarting else None


def launcher_starts(text: str, interval_hours: float) -> List[Start]:
    """Every ``Child PID N started`` of a launcher log, in order."""
    want = INTERVAL_FORMAT.format(minutes=interval_hours * 60.0)
    out: List[Start] = []
    interval, restarting, crash = False, [], []         # type: bool, List[str], List[str]
    for ln in text.splitlines():
        m = START_RE.search(ln)
        if m is not None:
            out.append(Start(int(m.group(1)), interval, tuple(restarting), tuple(crash)))
            interval, restarting, crash = False, [], []
        elif want in ln:
            interval = True
        elif (c := CRASH_RESTART_RE.search(ln)) is not None:
            crash.append(c.group(1))
        elif (r := RESTART_RE.search(ln)) is not None:
            restarting.append(r.group(1))
    return out


@dataclass(frozen=True)
class Row:
    """One row of the chain's starts file [PREREG §16.6]: TAB-separated, five columns, no header."""
    epoch: float
    pid: int
    kind: str                       # LAUNCH | INTERVAL | CRASH
    file: str                       # the launch: the argv's ``--model``; a restart: the name the launcher's line names
    offset: int                     # the byte size of the child's full log when the chain saw this start


def read_starts(path: Path) -> List[Row]:
    """The chain's ``<leg>.starts.tsv``. :class:`GuardError` on any row that is not the five registered columns."""
    rows: List[Row] = []
    for n, ln in enumerate(_text(path).splitlines(), 1):
        if not ln.strip():
            continue
        cols = ln.split("\t")
        try:
            if len(cols) != 5 or cols[2] not in (LAUNCH, INTERVAL, CRASH) or not cols[3].strip():
                raise ValueError("not <epoch> <pid> <launch|interval|crash> <file> <offset>")
            row = Row(float(cols[0]), int(cols[1]), cols[2], cols[3].strip(), int(cols[4]))
            if row.offset < 0:
                raise ValueError("a negative offset")
        except ValueError as exc:
            raise GuardError(f"{path} row {n}: {exc} ({ln[:160]!r})") from exc
        rows.append(row)
    return rows


@dataclass
class ChildBlock:
    """One ``child attached`` block of the child's full log: what the guards read of that process."""
    pid: int
    log: str                        # the file its marker is in
    begin: int                      # the marker line's byte position in that file
    end: Optional[int] = None       # the next marker's position in the same file (None: the block runs to its end)
    loads: List[str] = field(default_factory=list)
    ent_rows: List[str] = field(default_factory=list)
    ctl_rows: int = 0               # how many lines are exactly :data:`CTL_ROW`
    banned: List[str] = field(default_factory=list)
    seed_lines: List[str] = field(default_factory=list)


@dataclass
class ChildScan:
    logs: List[str]                 # oldest first: the highest rotation, ..., ``.1``, then the live file
    sizes: Dict[str, int]
    live: bool
    blocks: List[ChildBlock]
    nonfinite: List[str]            # the files carrying the non-finite FATAL line
    filters: List[int]              # every ``[step filter <= N`` of the child's own output
    filter_off: bool


def child_logs(run_dir: Path) -> List[Path]:
    """The child's full log, OLDEST FIRST: the launcher rotates ``.log`` -> ``.log.1`` -> ... at 64 MiB (the highest
    number is the oldest), so the order of time is the rotations by falling number, then the live file."""
    live = Path(run_dir) / "launcher_child.full.log"
    rot = sorted(((int(p.name.rsplit(".", 1)[1]), p) for p in Path(run_dir).glob(live.name + ".*")
                  if p.name.rsplit(".", 1)[1].isdigit() and p.is_file()), reverse=True)
    return [p for _n, p in rot] + ([live] if live.is_file() else [])


def scan_child(run_dir: Path, nonfinite_line: str) -> ChildScan:
    """One pass over every rotation of the child's full log (it is APPENDED across legs)."""
    paths = child_logs(run_dir)
    scan = ChildScan([p.name for p in paths], {p.name: p.stat().st_size for p in paths},
                     (Path(run_dir) / "launcher_child.full.log").is_file(), [], [], [], False)
    block: Optional[ChildBlock] = None
    for p in paths:
        pos = 0
        with open(p, "rb") as fh:
            for raw in fh:
                at, pos = pos, pos + len(raw)
                ln = raw.decode("utf-8", errors="replace")
                if ln.startswith("=") and (m := ATTACH_RE.match(ln)) is not None:
                    if block is not None and block.log == p.name:
                        block.end = at
                    block = ChildBlock(int(m.group(1)), p.name, at)
                    scan.blocks.append(block)
                    continue
                if nonfinite_line in ln and p.name not in scan.nonfinite:
                    scan.nonfinite.append(p.name)
                if "step filter" in ln:
                    scan.filters += [int(n) for n in FILTER_RE.findall(ln)]
                    scan.filter_off = scan.filter_off or FILTER_OFF in ln
                if block is None:
                    continue                # the tail of a block whose head a rotation dropped
                if ln.startswith("Loading") and (m := LOAD_RE.match(ln)) is not None:
                    block.loads.append(m.group(1))
                elif "ent_coef" in ln and (e := ENT_ROW.search(ln)) is not None:
                    block.ent_rows.append(e.group(1))
                    block.ctl_rows += ln.rstrip("\r\n") == CTL_ROW
                elif MAGNET_LINE in ln or VERSION_FATAL in ln:
                    block.banned.append(ln.strip()[:160])
                elif ln.startswith("[LearnerSeed]"):
                    block.seed_lines.append(ln.strip()[:200])
    return scan


class Launch:
    """One launch's inputs, each read once and shared by the guards."""

    def __init__(self, spec: Spec, launcher_log: Path, rc: int, dry_run: Path, starts: Path,
                 k9b_reader: Optional[Callable[[str], Any]] = None) -> None:
        self.spec, self.launcher_log, self.rc = spec, Path(launcher_log), rc
        self.dry_run, self.starts_file, self.k9b_reader = Path(dry_run), Path(starts), k9b_reader

    @cached_property
    def log_text(self) -> str:
        return _text(self.launcher_log)

    @cached_property
    def summary(self) -> Any:
        from main.ops.arm_chain import armend

        return armend.parse_launcher_log(self.log_text)

    @cached_property
    def starts(self) -> List[Start]:
        return launcher_starts(self.log_text, self.spec.interval_hours)

    @cached_property
    def child(self) -> ChildScan:
        from main.x35 import batch as B

        return scan_child(self.spec.run_dir, B.K9B_NONFINITE_LINE)

    @cached_property
    def metadata(self) -> Dict[str, Any]:
        return _json(self.spec.run_dir / "metadata.json")

    @cached_property
    def dry_lines(self) -> List[str]:
        return _text(self.dry_run).splitlines()

    @cached_property
    def blocks(self) -> List[ChildBlock]:
        """This launch's blocks of the child log: the LAST consecutive run of ``child attached`` blocks whose pids
        are exactly the launcher log's starts, in order. :class:`GuardError` when the child log holds no such run."""
        pids = [s.pid for s in self.starts]
        have = [b.pid for b in self.child.blocks]
        if not pids:
            raise GuardError("the launcher log shows no 'Child PID N started' line: no start can be read")
        for i in range(len(have) - len(pids), -1, -1):
            if have[i:i + len(pids)] == pids:
                return self.child.blocks[i:i + len(pids)]
        raise GuardError(f"the child's full log holds no consecutive 'child attached' blocks for this launch's "
                         f"{len(pids)} start(s) (pids {pids}); its last blocks are pids {have[-8:] or 'none'}: the "
                         f"launcher log is not this run's, or the child log lost them")


# ------------------------------------------------------------------------------------------------------ the guards
def finished(spec: Spec, launch: Launch) -> Check:
    from main.ops.arm_chain import armend

    d = spec.run_dir
    summ = launch.summary
    ckpts = armend.checkpoint_steps(str(d))
    newest = ckpts[-1] if ckpts else None
    last = summ.last_step
    probs: List[str] = []
    if launch.rc != 0:
        probs.append(f"the launcher exited {launch.rc}, not 0")
    if last is None or last < spec.target:
        probs.append(f"Last step {last if last is None else format(last, ',')} is short of the target "
                     f"{spec.target:,}")
    if not (d / "final_model.zip").is_file():
        probs.append("final_model.zip ABSENT")
    if last is not None and (newest is None or not 0 <= last - newest <= ONE_ROLLOUT):
        probs.append(f"the newest checkpoint {newest} is not within {ONE_ROLLOUT:,} steps of the last step {last:,}")
    return probs, {"launcher_rc": launch.rc, "last_step": last, "target": spec.target, "newest_checkpoint": newest,
                   "restarts": summ.restarts}


def k9b(spec: Spec, launch: Launch) -> Check:
    """K9(b) over the fork's own rows: the X35 kit's read, the full child log present, no FATAL in any rotation, and
    the rows covering the fork's steps through this leg (exact integers)."""
    from main.x35 import batch as B

    got = (launch.k9b_reader or B.k9b_read)(str(spec.run_dir)).as_dict()
    child = launch.child
    last = launch.summary.last_step
    family = B.K9B_SNAPSHOT_TAGS if got.get("overlap") else B.K9B_TAGS
    counts = [_dict(got.get("rows_after_fork")).get(k) for k in family]
    rows = min(counts) if counts and all(isinstance(c, int) and not isinstance(c, bool) for c in counts) else None
    probs: List[str] = []
    if got["verdict"] != B.PASS:
        probs.append(f"K9(b) is {got['verdict']}, not PASS: {'; '.join([*got['fires'], *got['reasons']])}")
    if got.get("fork_step") != spec.parent_step:
        probs.append(f"the K9(b) reader cut at step {got.get('fork_step')!r}, not the parent's {spec.parent_step}: "
                     f"the rows judged are not the fork's own")
    if not child.live:
        probs.append("no launcher_child.full.log: the child's non-finite FATAL cannot be excluded")
    if child.nonfinite:
        probs.append(f"the child log carries '{B.K9B_NONFINITE_LINE}' ({', '.join(child.nonfinite)})")
    span = None if last is None else last - spec.parent_step
    if rows is None or span is None:
        probs.append(f"the coverage cannot be read (judged rows {rows!r}, Last step {last!r})")
    elif rows * ONE_ROLLOUT * COVER_DEN < COVER_NUM * span:
        probs.append(f"K9(b) judged {rows:,} row(s), which stand for {rows * ONE_ROLLOUT:,} of the fork's {span:,} "
                     f"steps through this leg: under {COVER_NUM}/{COVER_DEN} of them")
    return probs, {"judge": "main.x35.batch.k9b_read (python -m main.x35.kit k9b --run-dir)", "k9b": got,
                   "child_logs": child.logs, "judged_rows": rows, "steps_since_fork": span,
                   "coverage": f"{rows} x {ONE_ROLLOUT} x {COVER_DEN} >= {COVER_NUM} x {span}",
                   "coverage_ratio": round(rows * ONE_ROLLOUT / span, 6) if rows is not None and span else None}


def pin(spec: Spec, launch: Launch) -> Check:
    named = launch.summary.pins
    md = launch.metadata
    hist = md.get("pin_history")
    entries = [_dict(e) for e in hist] if isinstance(hist, list) else []
    pins = [e.get("git_hash") for e in entries]
    torches = [e.get("torch") for e in entries]
    probs: List[str] = []
    if named != [PIN]:
        probs.append(f"the launcher log names pin(s) {[p[:8] for p in named] or 'none'}, not {PIN[:8]} only")
    if pins != [PIN]:
        probs.append(f"pin_history holds {[str(p)[:8] for p in pins] or 'nothing'}, not ONE entry at {PIN[:8]}")
    if md.get("torch_version") != TORCH:
        probs.append(f"metadata.json torch_version is {md.get('torch_version')!r}, not {TORCH}")
    if torches != [TORCH]:
        probs.append(f"pin_history records torch {torches or 'nothing'}, not {TORCH} in its one entry")
    return probs, {"launcher_log_pins": named, "pin_history": pins, "torch_version": md.get("torch_version"),
                   "pin_history_torch": torches}


def parent(spec: Spec, launch: Launch) -> Check:
    """Leg 1: the dry run's ``FORK of`` line, the lineage record and the sidecar audit. Leg 2: the dry run's
    ``RESTART of`` line (the lineage record and the audit are REPORTED in the facts, never judged)."""
    from main import sidecar_audit

    d = spec.run_dir
    roles = [(m.group(1), m.group(2)) for m in (ROLE_RE.match(ln) for ln in launch.dry_lines) if m]
    of = spec.parent_dir if spec.form == FORK else d
    probs: List[str] = []
    if len(roles) != 1 or roles[0][0] != spec.form or _real(roles[0][1]) != _real(of):
        probs.append(f"the dry run's role line(s) {[' of '.join(r) for r in roles] or 'none'} is not "
                     f"'{spec.form} of {of}'")
    facts: Dict[str, Any] = {"dry_run_role": [" of ".join(r) for r in roles]}
    if spec.form != FORK:
        try:
            lin = _dict(launch.metadata.get("lineage"))
            facts.update(lineage_role=lin.get("role"),
                         fork_parent_sha256=_dict(lin.get("fork_parent")).get("sha256"))
        except GuardError as exc:
            facts.update(lineage_role=None, lineage_unread=str(exc))
        return probs, facts
    lin = _dict(launch.metadata.get("lineage"))
    fp = _dict(lin.get("fork_parent"))
    if lin.get("role") != "fork" or fp.get("run_name") != spec.parent_run or fp.get("sha256") != spec.parent_sha256:
        probs.append(f"the lineage record is role {lin.get('role')!r}, parent {fp.get('run_name')!r} at sha256 "
                     f"{str(fp.get('sha256'))[:12]}, not a FORK of {spec.parent_run} ({spec.parent_sha256[:12]}): "
                     f"the wrong parent")
    for name, got in (("lineage.fork_step", lin.get("fork_step")),
                      ("lineage.fork_parent.num_timesteps", fp.get("num_timesteps"))):
        if isinstance(got, bool) or got != spec.parent_step:
            probs.append(f"{name} is {got!r}, not the parent final's step {spec.parent_step:,}")
    if not fp.get("run_dir") or _real(fp.get("run_dir")) != _real(spec.parent_dir):
        probs.append(f"lineage.fork_parent.run_dir is {fp.get('run_dir')!r}, not {spec.parent_dir}: the fork was "
                     f"not made from the registered directory")
    audit = sidecar_audit.audit_run(str(d))
    if audit["pin_split"] or audit["n_mismatched"] or audit["git_hash"] != PIN:
        probs.append(f"main.sidecar_audit: run hash {str(audit['git_hash'])[:8]}, pin split {audit['pin_split']}, "
                     f"{audit['n_mismatched']} of {audit['n_sidecars']} sidecar(s) off the run's pin")
    facts.update(lineage_role=lin.get("role"), fork_parent_run_dir=fp.get("run_dir"),
                 sidecars=audit["n_sidecars"], sidecars_off_pin=audit["n_mismatched"])
    return probs, facts


def starts(spec: Spec, launch: Launch) -> Check:
    """§16.11 item 5: every row of the chain's starts file loaded the file §11 allows for its kind of start, and
    passed §16.6 item 2.

    (i) The rows are the launcher log's ``Child PID N started`` lines, pid for pid. (ii) Row 1 is the ``launch`` with
    the argv's ``--model``. A later start is an ``interval`` restart when the launcher log holds the interval line
    since the start before it: it must also hold ``Restarting from final_model_interrupted.zip`` and the row names
    that file. Any other restart is a ``crash`` restart: the launcher's line (``Auto-restart #n after crash from
    <file>``, the pin's form; ``Restarting from <file>`` is accepted too) names the file, the row names the same,
    and the row's kind is the one the launcher log shows. (iii) The child's ``Loading existing model from`` line of
    that start, exactly one, is that file: the ``--model`` path at the launch, the run's own
    ``final_model_interrupted.zip`` after an interval, the named file inside the run's own dir (the root or
    ``checkpoints/``) after a crash. (iv) The start's hyperparameter table holds :data:`CTL_ROW` and no ``ent_coef``
    row at another value; neither banned string is in this launch's child output or its launcher log.

    **A start's child output is its ``child attached (pid N)`` block**, not the bytes from the row's OFFSET: the
    launcher writes that marker before its ``Child PID`` line, so the block always holds the load line, where a
    window cut at an OFFSET the chain took some seconds late would have lost it. The OFFSET must lie INSIDE its
    pid's block (from the newline before the marker to the block's end in that file), which ties the chain's row to
    the bytes that were read."""
    d = spec.run_dir
    base = spec.models.parent           # a relative ``--model`` is the launcher's: typed from the checkout's root
    inside = {_real(d), _real(d / "checkpoints")}
    rows = read_starts(launch.starts_file)
    seen = launch.starts
    probs: List[str] = []
    facts: Dict[str, Any] = {"rows": len(rows), "launcher_starts": [s.pid for s in seen]}
    if [r.pid for r in rows] != [s.pid for s in seen]:
        return [f"the starts file holds {len(rows)} row(s) (pids {[r.pid for r in rows]}); the launcher log shows "
                f"{len(seen)} 'Child PID N started' line(s) (pids {[s.pid for s in seen]})"], facts
    out: List[Dict[str, Any]] = []
    banned = [ln.strip()[:160] for ln in launch.log_text.splitlines() if MAGNET_LINE in ln or VERSION_FATAL in ln]
    for i, (row, start, block) in enumerate(zip(rows, seen, launch.blocks), 1):
        who = f"start {i} (pid {row.pid}, {row.kind})"
        named = start.named
        shown = LAUNCH if i == 1 else INTERVAL if start.interval else CRASH if named else None
        fact: Dict[str, Any] = {"start": i, "pid": row.pid, "kind": row.kind, "launcher_shows": shown,
                                "row_file": row.file, "launcher_named": named, "loaded": list(block.loads),
                                "offset": row.offset, "block": [block.log, block.begin, block.end],
                                "ent_coef_rows": sorted(set(block.ent_rows))}
        out.append(fact)
        if i == 1 and (start.interval or named):
            probs.append(f"{who}: a restart line stands before the launch's first child start")
        if shown is None:
            probs.append(f"{who}: the launcher log holds no restart line between the start before it and this one")
        elif row.kind != shown:
            probs.append(f"{who}: the launcher log shows this start as {shown}")
        # (ii) the file the launcher starts from, as the chain recorded it
        want: Optional[str] = None
        if shown == LAUNCH:
            want = _real(spec.model)
            if _real(row.file, base) != want:
                probs.append(f"{who}: the row names {row.file}, not the argv's --model {spec.model}")
        elif shown == INTERVAL:
            want = _real(d / INTERRUPTED)
            if start.restarting != (INTERRUPTED,) or start.crash:
                probs.append(f"{who}: after the interval line the launcher log holds 'Restarting from' "
                             f"{list(start.restarting) or 'nothing'} (crash lines: {list(start.crash)}), not "
                             f"'Restarting from {INTERRUPTED}' alone")
            if os.path.basename(row.file) != INTERRUPTED:
                probs.append(f"{who}: the row names {row.file}, not {INTERRUPTED}")
        elif shown == CRASH:
            if os.path.basename(row.file) != named:
                probs.append(f"{who}: the row names {row.file}, not the file the launcher's line names ({named})")
        # the OFFSET lies inside this pid's block of the child log
        end = block.end if block.end is not None else launch.child.sizes[block.log]
        if not block.begin - 1 <= row.offset <= end:
            probs.append(f"{who}: its OFFSET {row.offset} is outside pid {block.pid}'s block of {block.log} "
                         f"(bytes {block.begin}..{end}): the row is not this start's")
        # (iii) the file the child loaded
        if len(block.loads) != 1:
            probs.append(f"{who} printed {len(block.loads)} 'Loading existing model from' line(s), not one")
        else:
            real = _real(block.loads[0], base)
            fact["relative"] = not Path(block.loads[0]).is_absolute()
            if shown == CRASH:
                if os.path.dirname(real) not in inside or os.path.basename(real) != named:
                    probs.append(f"{who}: the child loaded {block.loads[0]}, not {named} inside the run's own dir")
            elif want is not None and real != want:
                probs.append(f"{who}: the child loaded {block.loads[0]}, not " + (
                    f"the argv's --model {spec.model}" if shown == LAUNCH else f"the run's own {INTERRUPTED}"))
        # (iv) §16.6 item 2
        if block.ctl_rows < 1 or set(block.ent_rows) != {"0.0125"}:
            probs.append(f"{who}: the hyperparameter table's ent_coef row(s) read "
                         f"{sorted(set(block.ent_rows)) or 'none'} ({block.ctl_rows} exactly '{CTL_ROW}'), not that "
                         f"row only")
        banned += block.banned
        # §16.6 item 3's third record: the fork's first start seeds the learner at the parent's step
        if i == 1 and spec.form == FORK:
            head, at = SEED_LINE.format(seed=spec.seed), SEED_AT.format(step=spec.parent_step)
            fact["learner_seed"] = block.seed_lines
            if not any(ln.startswith(head) and at in ln for ln in block.seed_lines):
                probs.append(f"{who}: no '{head}' line holding '{at}' (it reads {block.seed_lines or 'none'})")
    if banned:
        probs.append(f"a '{MAGNET_LINE}' or '{VERSION_FATAL}' line in this launch ({len(banned)}): {banned[0]!r}")
    facts.update(starts=out, banned_lines=len(banned), child_logs=launch.child.logs)
    return probs, facts


def pool_seed(spec: Spec, launch: Launch) -> Check:
    from agents.training.pool_seed import SEED_RECORD_FILE, pool_dir_for, snapshot_step

    rec = _json(Path(pool_dir_for(str(spec.run_dir))) / SEED_RECORD_FILE)
    fs, names, dropped = rec.get("fork_step"), rec.get("snapshots"), rec.get("dropped_steps")
    names = names if isinstance(names, list) else []
    probs: List[str] = []
    if rec.get("schema") != POOL_SEED_SCHEMA:
        probs.append(f"pool_seed.json schema {rec.get('schema')!r} != {POOL_SEED_SCHEMA}")
    if rec.get("parent_run_name") != spec.parent_run:
        probs.append(f"seeded from {rec.get('parent_run_name')!r}, not {spec.parent_run}")
    if not rec.get("parent_run_dir") or _real(rec.get("parent_run_dir")) != _real(spec.parent_dir):
        probs.append(f"seeded from the directory {rec.get('parent_run_dir')!r}, not {spec.parent_dir}")
    if len(names) != POOL_SNAPSHOTS or rec.get("n_snapshots") != POOL_SNAPSHOTS:
        probs.append(f"{len(names)} snapshot(s) seeded (n_snapshots {rec.get('n_snapshots')!r}), not "
                     f"{POOL_SNAPSHOTS}")
    if dropped != []:
        probs.append(f"dropped_steps is {dropped!r}, not empty: the seed dropped part of the parent's pool")
    if fs is None:
        probs.append("fork_step is NULL (seeded UNFILTERED)")
    elif isinstance(fs, bool) or fs != spec.parent_step:
        probs.append(f"fork_step {fs} != the parent final's step {spec.parent_step}")
    else:
        late = [n for n in names if (st := snapshot_step(str(n))) is None or st > fs]
        if late:
            probs.append(f"seeded snapshot(s) later than fork_step {fs} (or unnamed): {late[:4]}")
    child = launch.child
    filters = sorted(set([int(n) for n in FILTER_RE.findall(launch.log_text)] + child.filters))
    if FILTER_OFF in launch.log_text or child.filter_off:
        probs.append("the startup line says the step filter is OFF")
    if not filters:
        probs.append("no startup '[step filter <= N: ...]' line in the launcher log or the child log")
    elif filters != [spec.parent_step]:
        probs.append(f"the startup line's step filter {filters} != the parent final's step {spec.parent_step}")
    return probs, {"fork_step": fs, "parent_run_name": rec.get("parent_run_name"),
                   "parent_run_dir": rec.get("parent_run_dir"), "n_snapshots": len(names), "dropped_steps": dropped,
                   "startup_filter": filters}


def inherit(spec: Spec, launch: Launch) -> Check:
    from agents.training.tb_inherit import PROVENANCE_BASENAME, tb_dir_of

    inh = _json(Path(tb_dir_of(str(spec.run_dir))) / PROVENANCE_BASENAME)
    probs: List[str] = []
    if inh.get("parent_run_name") != spec.parent_run:
        probs.append(f"tb/{PROVENANCE_BASENAME} names the parent {inh.get('parent_run_name')!r}, not "
                     f"{spec.parent_run}")
    if not inh.get("parent_run_dir") or _real(inh.get("parent_run_dir")) != _real(spec.parent_dir):
        probs.append(f"tb/{PROVENANCE_BASENAME} names the directory {inh.get('parent_run_dir')!r}, not "
                     f"{spec.parent_dir}")
    for key in ("fork_step", "truncated_at_step"):
        if isinstance(inh.get(key), bool) or inh.get(key) != spec.parent_step:
            probs.append(f"tb/{PROVENANCE_BASENAME} {key} is {inh.get(key)!r}, not the parent final's step "
                         f"{spec.parent_step}")
    return probs, {k: inh.get(k) for k in ("parent_run_name", "parent_run_dir", "fork_step", "truncated_at_step")}


def matchup(spec: Spec, launch: Launch) -> Check:
    hist = launch.metadata.get("matchup_history")
    hashes = [_dict(e).get("hash") for e in hist] if isinstance(hist, list) else []
    probs: List[str] = []
    if not hashes:
        probs.append("metadata.json holds no matchup_history entry: the fork's matchup cannot be read")
    elif hashes[-1] != MATCHUP_HASH:
        probs.append(f"the last matchup_history hash is {hashes[-1]!r}, not the parents' {MATCHUP_HASH}")
    return probs, {"matchup_hashes": hashes}


def lever(spec: Spec, launch: Launch) -> Check:
    """The lever's RECORD: there is none. The ``dose`` block read is ``metadata.json``'s ``dose`` key."""
    d = spec.run_dir
    md = launch.metadata
    cli = _dict(md.get("cli_args"))
    cfg = _json(d / "model_config.json")
    probs: List[str] = []
    for name, got in (("metadata.json ent_coef", md.get("ent_coef")), ("cli_args.ent_coef", cli.get("ent_coef"))):
        if not _num(got, ENT_COEF):
            probs.append(f"{name} is {got!r}, not {ENT_COEF} (no lever)")
    magnets = {"metadata.json": md.get("magnet_kl_coef"), "model_config.json": cfg.get("magnet_kl_coef"),
               "cli_args": cli.get("magnet_kl_coef")}
    for name, got in magnets.items():
        if got is not None and not _num(got, 0.0):
            probs.append(f"{name} magnet_kl_coef is {got!r}, not 0.0 or absent")
    sidecars = sorted(str(f.relative_to(d)) for pat in ("*.magnet.pt", "checkpoints/*.magnet.pt") for f in d.glob(pat))
    if sidecars:
        probs.append(f"a magnet sidecar ({', '.join(sidecars[:3])})")
    if isinstance(cli.get("seed"), bool) or cli.get("seed") != spec.seed:
        probs.append(f"cli_args.seed is {cli.get('seed')!r}, not the lineage's {spec.seed}")
    block = md.get("dose")
    if not isinstance(block, dict) or "fork_lr" not in block or "lr_frozen" not in block:
        probs.append("metadata.json holds no dose block with fork_lr and lr_frozen: the learning-rate lever cannot "
                     "be read")
    elif block["fork_lr"] is not None or block["lr_frozen"] is not False:
        probs.append(f"metadata.json dose block: fork_lr {block['fork_lr']!r}, lr_frozen {block['lr_frozen']!r}, "
                     f"not None and false (the parents' KL controller continues)")
    return probs, {"ent_coef": md.get("ent_coef"), "cli_ent_coef": cli.get("ent_coef"), "magnet_kl_coef": magnets,
                   "magnet_sidecars": sidecars, "cli_seed": cli.get("seed"),
                   "dose_block": {k: _dict(block).get(k) for k in ("fork_lr", "lr_frozen")},
                   "dose_block_source": "metadata.json: dose"}


def dose(spec: Spec, launch: Launch) -> Check:
    from main import dose as D

    got = D.read_run(str(spec.run_dir))
    probs: List[str] = []
    if got.get("error"):
        probs.append(f"main.dose: {got['error']}")
    elif (got["n_epochs"], got["effective_batch"]) != (N_EPOCHS, EFFECTIVE_BATCH) or not got["shape_stable"]:
        probs.append(f"main.dose reads {got['n_epochs']} epochs, effective batch {got['effective_batch']} "
                     f"(stable: {got['shape_stable']}), not {N_EPOCHS} and {EFFECTIVE_BATCH:,}")
    return probs, {k: got.get(k) for k in ("n_epochs", "effective_batch", "shape_stable", "lr_median", "lr_last",
                                           "source", "num_timesteps")}


CHECKS: Dict[str, Callable[[Spec, Launch], Check]] = {
    "finished": finished, "k9b": k9b, "pin": pin, "parent": parent, "starts": starts, "pool_seed": pool_seed,
    "inherit": inherit, "matchup": matchup, "lever": lever, "dose": dose}


# ----------------------------------------------------------------------------------- REPORTED (decides nothing)
def _typed(command: Any) -> List[str]:
    """The tokens a recorded launcher command typed, the script dropped."""
    try:
        return shlex.split(str(command or ""))[1:]
    except ValueError:
        return []


def argv_differs(md: Mapping[str, Any], spec: Spec) -> Dict[str, Optional[str]]:
    """How the two recorded commands differ from §4.1's (None = it is it)."""
    out: Dict[str, Optional[str]] = {}
    for key, want in (("original_command", registered_argv(spec, first=True)),
                      ("launcher_command", registered_argv(spec))):
        got = _typed(md.get(key))
        out[key] = None if got == want else f"{key} typed {' '.join(got)!r}, §4.1 registers {' '.join(want)!r}"
    return out


def _try(read: Callable[[], Any]) -> Any:
    """A REPORTED number, or why it could not be read (never a guard). A reader that refuses prints its refusal to
    stdout (``main.ops.run_ref.refuse``): it goes to stderr here, so the CLI's stdout is the record alone."""
    try:
        with contextlib.redirect_stdout(sys.stderr):
            return read()
    except (Exception, SystemExit) as exc:  # noqa: BLE001
        return f"unread ({type(exc).__name__}: {str(exc)[:200]})"


def leg_rates(spec: Spec, launch: Launch) -> Dict[str, Any]:
    """The leg's first learning rate against the last one before it: the checkpoint sidecars' ``lr`` on each side
    of the step the leg started from (leg 1: the parent's step, and the parent's recorded ``dose.lr_now``; leg 2:
    the dry run's ``vs checkpoint at N``, and leg 1's last sidecar)."""
    d = spec.run_dir
    if spec.form == FORK:
        begin: Optional[int] = spec.parent_step
    else:
        found = [int(m.group(1).replace(",", "")) for m in (STEPS_RE.match(ln) for ln in launch.dry_lines) if m]
        begin = found[0] if len(found) == 1 else None
    if begin is None:
        raise GuardError("the dry run holds no one 'steps : --steps N vs checkpoint at M' line")
    cars = sorted((int(c["num_timesteps"]), float(c["lr"])) for c in (
        _json(p) for p in (d / "checkpoints").glob("checkpoint_*_steps.json")))
    after = [c for c in cars if c[0] > begin]
    before = [c for c in cars if c[0] <= begin]
    if spec.form == FORK:
        prev: Any = _dict(_json(spec.parent_dir / "metadata.json").get("dose")).get("lr_now")
    else:
        prev = before[-1][1] if before else None
    return {"leg_began_at": begin, "lr_first": after[0][1] if after else None,
            "lr_first_at": after[0][0] if after else None, "lr_before": prev}


def entropy_last20(spec: Spec, launch: Launch) -> Any:
    from main.x72 import floor as X72

    pts, _dropped = X72.clean(X72.raw_points(spec.run_dir))
    return X72.statistic(pts, pts[-1].step if pts else 0)


def fps(spec: Spec, launch: Launch) -> Dict[str, Any]:
    from main.ops.run_ref import scalar_events

    ev = scalar_events(spec.run_dir, ["time/fps"]).get("time/fps", [])
    vals = sorted(float(e.value) for e in ev)
    return {"launcher_log_fps": launch.summary.fps, "tb_time_fps_points": len(vals),
            "tb_time_fps_median": vals[len(vals) // 2] if vals else None,
            "tb_time_fps_last": float(ev[-1].value) if ev else None}


def reported(spec: Spec, launch: Launch, by: Mapping[str, Mapping[str, Any]]) -> Dict[str, Any]:
    try:
        md: Dict[str, Any] = launch.metadata
    except (GuardError, OSError):
        md = {}
    return {"learning_rate": _try(lambda: leg_rates(spec, launch)), "lr_median": by["dose"].get("lr_median"),
            "lr_last": by["dose"].get("lr_last"), "entropy_last20": _try(lambda: entropy_last20(spec, launch)),
            "fps": _try(lambda: fps(spec, launch)), "torch_version": md.get("torch_version"),
            "init_num_threads": md.get("init_num_threads"), "num_timesteps": md.get("num_timesteps"),
            "argv_differs": argv_differs(md, spec) if md else None}


# ------------------------------------------------------------------------------------------------------ the record
def judge(spec: Spec, launcher_log: Path, rc: int, dry_run: Path, starts_file: Path, *,
          now: Optional[_dt.datetime] = None, k9b_reader: Optional[Callable[[str], Any]] = None) -> Dict[str, Any]:
    """§11's VOID list on the launch ``spec`` names: the record (module docstring). A guard that raises is VOID with
    the error as its problem."""
    d = spec.run_dir
    launch = Launch(spec, launcher_log, rc, dry_run, starts_file, k9b_reader)
    guards: List[Dict[str, Any]] = []
    for name in spec.guards:
        try:
            probs, facts = CHECKS[name](spec, launch) if d.is_dir() else ([f"no run dir {d}"], {})
        except Exception as exc:  # noqa: BLE001  (a guard that cannot be read is VOID, never a pass)
            probs, facts = [f"the guard could not be read ({type(exc).__name__}: {str(exc)[:400]})"], {}
        guards.append({"guard": name, "status": VOID if probs else PASS, "problems": probs, **facts})
    final = d / "final_model.zip"
    stamp = (now or _dt.datetime.now(_dt.timezone.utc)).isoformat(timespec="seconds")
    return {"schema": SCHEMA, "registration": PREREG, "run": spec.run, "seed": spec.seed, "leg": spec.leg,
            "target": spec.target, "pin": PIN,
            "parent": {"run": spec.parent_run, "sha256": spec.parent_sha256, "step": spec.parent_step,
                       "dir": str(spec.parent_dir)},
            "void": any(g["status"] == VOID for g in guards),
            "void_guards": [g["guard"] for g in guards if g["status"] == VOID],
            "final_sha256": sha256_file(final) if final.is_file() else None, "standin": spec.standin,
            "guards": guards,
            "reported": reported(spec, launch, {g["guard"]: g for g in guards}) if d.is_dir() else None,
            "inputs": {"launcher_log": str(launcher_log), "launcher_rc": rc, "dry_run": str(dry_run),
                       "starts": str(starts_file), "run_dir": str(d), "models_dir": str(spec.models)},
            "read_at": stamp}


def main(argv: Optional[Sequence[str]] = None) -> int:
    ap = argparse.ArgumentParser(prog="python -m main.x75.guards", description=(__doc__ or "").split("\n\n")[0])
    sub = ap.add_subparsers(dest="cmd", required=True)

    def common(p: argparse.ArgumentParser) -> None:
        p.add_argument("--launcher-log", required=True, help="the launcher's own log of THIS launch")
        p.add_argument("--rc", type=int, required=True, help="the launcher's exit code")
        p.add_argument("--dry-run", required=True, help="the launcher --dry-run transcript taken before this launch")
        p.add_argument("--starts", required=True, help="the chain's starts file: one TAB-separated row a child "
                                                       "start, <epoch> <pid> <launch|interval|crash> <file> <offset>")
        p.add_argument("--out", default=None, help="also write the record here (replaced atomically)")
        p.add_argument("--models-dir", default=None, help="default: the run archive (models/)")

    leg = sub.add_parser("leg", help="§11's VOID list on one finished leg of one lineage; exit 3 = a VOID (a HOLD)")
    leg.add_argument("--run", required=True, help="the fork run: rb_x75_b1c_s5101 | ..s5102 | ..s5110")
    leg.add_argument("--leg", type=int, required=True, help="1 = the FORK to 350M; 2 = the RESTART to 400M")
    common(leg)
    leg.add_argument("--archive-parents", default=None,
                     help="the archive parents' root (default: <archive>/x75_b1_dose/parents)")
    stand = sub.add_parser("standin", help="the same guards on an X73 unchanged fork, under X73's parameters; the "
                                           "record says standin: true")
    stand.add_argument("--run", required=True, help="rb_x73_ctl_s7361 | rb_x73_ctl_s7362 | rb_x73_ctl_s7363")
    common(stand)
    a = ap.parse_args(argv)
    try:
        models = Path(a.models_dir) if a.models_dir else None
        if a.cmd == "leg":
            spec = leg_spec(a.run, a.leg, models_dir=models,
                            archive_parents=Path(a.archive_parents) if a.archive_parents else None)
        else:
            spec = standin_spec(a.run, models_dir=models)
        for name in ("launcher_log", "dry_run", "starts"):
            if not Path(getattr(a, name)).is_file():
                raise UsageError(f"--{name.replace('_', '-')} {getattr(a, name)}: no such file")
    except UsageError as exc:
        print(f"USAGE: {exc}", file=sys.stderr)
        return EXIT_USAGE
    rec = judge(spec, Path(a.launcher_log), a.rc, Path(a.dry_run), Path(a.starts))
    text = json.dumps(rec, indent=1, default=str)
    if a.out:
        out = Path(a.out)
        out.parent.mkdir(parents=True, exist_ok=True)
        tmp = out.with_name(out.name + f".tmp{os.getpid()}")
        tmp.write_text(text + "\n", encoding="utf-8")
        os.replace(tmp, out)
    print(text)
    return EXIT_VOID if rec["void"] else EXIT_OK


if __name__ == "__main__":
    sys.exit(main())
