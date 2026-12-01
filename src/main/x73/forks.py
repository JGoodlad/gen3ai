"""X73's PARENTS and FORKS: the registration's tables (PREREG §2, §3), each parent read from Segment B's marker, and
the part of §9's VOID list a fork's OWN RECORD shows.

* **A parent** (:func:`load_parent`) is one Segment B candidate, read from its marker
  ``<markers>/<run>.candidate`` (``main.b1.plateau_read.read_marker``, the chain's own shape check). Its
  ``final_model.zip`` must hash to the marker's ``final_sha256``; anything else is a :class:`ForksError` (a HOLD,
  §2). The pair's target is the marker's ``stop_step`` + 20,000,000; the parent's STEP is its final's own
  (``metadata.json``'s ``num_timesteps``, which every save writes), the step the floor's marks start from (§7).
* **A fork** (:func:`load_fork`) is one of the six run dirs of §3. X73 plays RUN-DIR finals (nothing overwrites
  them: no fork is resumed), so a fork is taken by re-hashing its ``final_model.zip`` and judging its record.
* :func:`record_problems` is what the fork's own files show of §9: the final (and the magnet sidecar on a swap
  fork, none on an unchanged one); a step at or past the pair's target; ``pin_history`` of exactly ONE entry at the
  pin; the lever (swap: ``ent_coef`` 0.0 in ``metadata.json`` and its ``cli_args``, ``magnet_kl_coef`` 0.05 with
  ``magnet_refresh_steps`` 2,000,000 in ``model_config.json``; unchanged: ``ent_coef`` 0.0125, ``magnet_kl_coef``
  0.0 or absent); the parent (the lineage record's fork parent = the marker's run, its sha256 and its step); the
  pair's target as the fork's own typed ``--steps``; the registered seed and run name. What only the launch shows
  (the exit code, ``Last step``, the newest checkpoint, K9(b), the launcher log's pin, the banner, the pool seed,
  ``main.dose``, ``magnet/refreshes``, the sidecar audit) is :mod:`main.x73.guards`'.
* :func:`registered_argv` is §4.1's command for one fork. A fork whose ``original_command`` differs from it is
  REPORTED (:func:`argv_differs`), never refused: §9 lists no such VOID.

    python -m main.x73.forks parents             # G2: the three markers and each parent's sha256; exit 3 = a HOLD
    python -m main.x73.forks verify --seed 7351  # one fork's record (repeatable; default: all six); exit 3 = a problem
    python -m main.x73.forks argv --seed 7351    # §4.1's launcher argv for that fork, one token a line

No torch: this sits under the cross's plan, which must not open a CUDA context.
"""
from __future__ import annotations

import argparse
import json
import runpy
import shlex
import sys
from dataclasses import asdict, dataclass
from pathlib import Path
from typing import Any, Dict, List, Optional, Sequence, Tuple

from main.b1 import plateau_read as PR
from utils.hashing import sha256_file
from utils.paths import main_models_dir, repo_path

PREREG = "designs/research_state/measurements/ent_stack_2026-11-28/PREREG.md"
RULE_FILE = "designs/research_state/measurements/ent_stack_2026-11-28/x73_rule.py"
#: the three parents, in the registered order [PREREG §2; x73_rule.PARENTS]
PARENTS: Tuple[str, ...] = ("rb_b1c_s5101", "rb_b1c_s5102", "rb_b1c_s5110")
SWAP, CTL = "swap", "ctl"
#: arm -> (run-name format, the seeds in parent order) [PREREG §3's table]
ARMS: Dict[str, Tuple[str, Tuple[int, ...]]] = {SWAP: ("rb_x73_swap_s{seed}", (7351, 7352, 7353)),
                                                CTL: ("rb_x73_ctl_s{seed}", (7361, 7362, 7363))}
#: the launch order: swap first within each parent [PREREG §3 "Order"]
ORDER: Tuple[int, ...] = (7351, 7361, 7352, 7362, 7353, 7363)
#: the training pin of every launch, and the play pin [PREREG §3, §5.2]
PIN = "15136b61634b667bb9da5ccc6647ff9265238829"
#: a pair's target is its parent's ``stop_step`` + this [PREREG §2]
FORK_STEPS = 20_000_000
#: the lever as the record must show it [PREREG §9]
ENT_COEF: Dict[str, float] = {SWAP: 0.0, CTL: 0.0125}
MAGNET_KL_COEF = 0.05
MAGNET_REFRESH_STEPS = 2_000_000
#: where Segment B's chain wrote its markers (read-only here) [PREREG §2]
MARKERS = PR.MARKERS
EXIT_OK, EXIT_USAGE, EXIT_REFUSED = 0, 2, 3


class ForksError(ValueError):
    """A parent or a fork that is missing, moved, or not what the registration says it is: a refusal (a HOLD)."""


@dataclass(frozen=True)
class Parent:
    index: int              # 1..3, the registered order
    run: str
    tag: str                # PLATEAU / NOT-PLATEAUED: recorded, never a selection [§2]
    stop_step: int          # the leg level the candidate stopped at
    target: int             # the pair's ``--steps``: stop_step + 20,000,000
    path: str               # the final_model.zip the pair forks
    sha256: str
    step: int               # the final's own step (the fork step; the floor's marks start here)
    newest_checkpoint: int
    status: str


@dataclass(frozen=True)
class Fork:
    seed: int
    arm: str
    run: str
    parent: int             # the parent's index, 1..3
    path: str               # the final_model.zip a cross plays
    sha256: str
    step: int


def rule() -> Dict[str, Any]:
    """The frozen rule file, RUN (its ``floor``, ``cell_var``, ``Z90`` and ``decide`` are never restated here)."""
    return runpy.run_path(str(repo_path(RULE_FILE)))


def arm_of(seed: int) -> str:
    for arm, (_fmt, seeds) in ARMS.items():
        if not isinstance(seed, bool) and seed in seeds:
            return arm
    raise ForksError(f"seed {seed!r} is not an X73 fork ({list(ORDER)})")


def run_name(seed: int) -> str:
    return ARMS[arm_of(seed)][0].format(seed=seed)


def parent_index(seed: int) -> int:
    """1..3: which parent the fork of ``seed`` starts from."""
    return ARMS[arm_of(seed)][1].index(seed) + 1


def pair(p: int) -> Tuple[int, int]:
    """``(swap seed, unchanged seed)`` of parent ``p`` (1..3)."""
    if isinstance(p, bool) or p not in (1, 2, 3):
        raise ForksError(f"parent {p!r} is not one of 1..3")
    return ARMS[SWAP][1][p - 1], ARMS[CTL][1][p - 1]


def _models(models_dir: Optional[Path]) -> Path:
    m = Path(models_dir) if models_dir is not None else main_models_dir()
    if m is None or not Path(m).is_dir():
        raise ForksError("no run archive (models/) to read from: set $GEN3AI_MODELS_DIR or pass --models-dir")
    return Path(m)


def _markers(marker_dir: Optional[Path]) -> Path:
    return Path(marker_dir) if marker_dir is not None else Path(MARKERS).expanduser()


def _json(path: Path) -> Dict[str, Any]:
    try:
        doc = json.loads(path.read_text(encoding="utf-8"))
    except (OSError, ValueError) as exc:
        raise ForksError(f"{path}: unreadable ({exc})") from exc
    if not isinstance(doc, dict):
        raise ForksError(f"{path}: not a JSON object")
    return doc


def _step(md: Dict[str, Any], where: Path) -> int:
    s = md.get("num_timesteps")
    if isinstance(s, bool) or not isinstance(s, int):
        raise ForksError(f"{where}: metadata.json holds no integer num_timesteps ({s!r})")
    return s


def _dict(x: Any) -> Dict[str, Any]:
    return x if isinstance(x, dict) else {}


# ---------------------------------------------------------------------------------------------------- the parents
def load_parent(p: int, *, models_dir: Optional[Path] = None, marker_dir: Optional[Path] = None) -> Parent:
    """Parent ``p`` (1..3), VERIFIED: its marker has the chain's shape, its final hashes to the marker's sha256,
    and the final's own step lies in the leg the marker names. Anything else is :class:`ForksError` (a HOLD)."""
    pair(p)
    run = PARENTS[p - 1]
    marker = _markers(marker_dir) / f"{run}.candidate"
    if not marker.is_file():
        raise ForksError(f"{run}: no marker {marker} (a run with no marker means X73 does not launch, PREREG §2)")
    try:
        m = PR.read_marker(marker, run)
    except (PR.PlateauReadError, OSError) as exc:
        raise ForksError(str(exc)) from exc
    d = _models(models_dir) / run
    z = d / "final_model.zip"
    if not z.is_file():
        raise ForksError(f"{run}: no final_model.zip under {d.parent}")
    got = sha256_file(z)
    if got != m["final_sha256"]:
        raise ForksError(f"{run}: final_model.zip has sha256 {got[:12]}, not its marker's {m['final_sha256'][:12]} "
                         f"(the parent moved: a HOLD, PREREG §2)")
    step = _step(_json(d / "metadata.json"), d)
    if not m["stop_step"] <= step < m["stop_step"] + FORK_STEPS:
        raise ForksError(f"{run}: metadata.json is at step {step:,}, not in the leg its marker stopped at "
                         f"({m['stop_step']:,}): the record beside the final is not the final's")
    return Parent(p, run, m["tag"], m["stop_step"], m["stop_step"] + FORK_STEPS, str(z), got, step,
                  m["newest_checkpoint"], m["status"])


def load_parents(*, models_dir: Optional[Path] = None, marker_dir: Optional[Path] = None) -> List[Parent]:
    """The three parents in order; every problem of every parent in ONE refusal."""
    out, probs = [], []
    for p in (1, 2, 3):
        try:
            out.append(load_parent(p, models_dir=models_dir, marker_dir=marker_dir))
        except ForksError as exc:
            probs.append(str(exc))
    if probs:
        raise ForksError("; ".join(probs))
    return out


# ------------------------------------------------------------------------------------------------------ the forks
def registered_argv(seed: int, parent: Parent) -> List[str]:
    """§4.1's launcher argv for the fork of ``seed`` (after ``python -m main.launcher``)."""
    arm = arm_of(seed)
    lever = ["--ent-coef", "0", "--magnet-kl-coef", "0.05"] if arm == SWAP else []
    return ["--restart-interval-hours", "24", "--pin-commit", PIN, "--model", parent.path, "--steps",
            str(parent.target), "--device", "cuda", *lever, "--seed", str(seed), "--run-name", run_name(seed)]


def _typed(md: Dict[str, Any]) -> List[str]:
    """The tokens the fork's FIRST launch typed (``original_command``, which no restart rewrites), script dropped."""
    try:
        return shlex.split(str(md.get("original_command") or ""))[1:]
    except ValueError:
        return []


def argv_differs(run_dir: Path, seed: int, parent: Parent) -> Optional[str]:
    """REPORTED, never a refusal: how the fork's ``original_command`` differs from §4.1's argv (None = it is it)."""
    try:
        got = _typed(_json(Path(run_dir) / "metadata.json"))
    except ForksError as exc:
        return str(exc)
    want = registered_argv(seed, parent)
    return None if got == want else f"original_command typed {' '.join(got)!r}, §4.1 registers {' '.join(want)!r}"


def _num(x: Any, want: float) -> bool:
    return not isinstance(x, bool) and isinstance(x, (int, float)) and float(x) == want


def record_problems(run_dir: Path, seed: int, parent: Parent) -> List[str]:
    """Why the files in ``run_dir`` are NOT the finished fork of ``seed`` from ``parent`` by their own record
    (module docstring; PREREG §9). ``[]`` = they are."""
    arm, run, d = arm_of(seed), run_name(seed), Path(run_dir)
    if parent.index != parent_index(seed):
        return [f"{run}: parent {parent.index} ({parent.run}) is not this fork's (parent {parent_index(seed)})"]
    need = ["final_model.zip", "metadata.json", "model_config.json"] + (["final_model.magnet.pt"] if arm == SWAP else [])
    missing = [f for f in need if not (d / f).is_file() or (d / f).stat().st_size == 0]
    if missing:
        return [f"{run}: missing or empty {', '.join(missing)} in {d}"]
    try:
        md, cfg = _json(d / "metadata.json"), _json(d / "model_config.json")
        step = _step(md, d)
    except ForksError as exc:
        return [str(exc)]
    probs: List[str] = []
    if step < parent.target:
        probs.append(f"{run}: final at {step:,}, short of the pair's target {parent.target:,} (not finished)")
    hist = md.get("pin_history")
    pins = [e.get("git_hash") if isinstance(e, dict) else None for e in hist] if isinstance(hist, list) else []
    if pins != [PIN]:
        probs.append(f"{run}: pin_history names {[str(p)[:8] for p in pins] or 'nothing'}, not ONE entry at the pin "
                     f"{PIN[:8]}")
    cli = _dict(md.get("cli_args"))
    want = ENT_COEF[arm]
    for name, got in (("metadata.json ent_coef", md.get("ent_coef")), ("cli_args.ent_coef", cli.get("ent_coef"))):
        if not _num(got, want):
            probs.append(f"{run}: {name} is {got!r}, not {want} (the lever)")
    kl, refresh = cfg.get("magnet_kl_coef"), cfg.get("magnet_refresh_steps")
    if arm == SWAP:
        if not _num(kl, MAGNET_KL_COEF) or refresh != MAGNET_REFRESH_STEPS:
            probs.append(f"{run}: model_config.json magnet_kl_coef {kl!r} / magnet_refresh_steps {refresh!r}, not "
                         f"{MAGNET_KL_COEF} / {MAGNET_REFRESH_STEPS:,} (the lever)")
    else:
        if kl is not None and not _num(kl, 0.0):
            probs.append(f"{run}: model_config.json magnet_kl_coef is {kl!r} on an unchanged fork (0.0 or absent)")
        sidecars = sorted(str(f.relative_to(d)) for f in d.glob("*.magnet.pt")) + \
            sorted(str(f.relative_to(d)) for f in d.glob("checkpoints/*.magnet.pt"))
        if sidecars:
            probs.append(f"{run}: a magnet sidecar on an unchanged fork ({', '.join(sidecars[:3])})")
    lin = _dict(md.get("lineage"))
    fp = _dict(lin.get("fork_parent"))
    named = fp.get("run_name") or Path(str(fp.get("run_dir") or "")).name
    if lin.get("role") != "fork" or named != parent.run or fp.get("sha256") != parent.sha256:
        probs.append(f"{run}: the lineage record is role {lin.get('role')!r}, parent {named!r} at sha256 "
                     f"{str(fp.get('sha256'))[:12]}, not a FORK of {parent.run} ({parent.sha256[:12]}): the wrong "
                     f"parent")
    for name, got in (("lineage.fork_step", lin.get("fork_step")),
                      ("lineage.fork_parent.num_timesteps", fp.get("num_timesteps"))):
        if got != parent.step:
            probs.append(f"{run}: {name} is {got!r}, not the parent final's step {parent.step:,}")
    typed = _typed(md)
    steps = typed[typed.index("--steps") + 1] if "--steps" in typed[:-1] else None
    if steps != str(parent.target):
        probs.append(f"{run}: launched with --steps {steps!r}, not the pair's target {parent.target} (the two forks "
                     f"of a pair share one target)")
    for name, exp in (("seed", seed), ("run_name", run)):
        if cli.get(name) != exp:
            probs.append(f"{run}: cli_args.{name} is {cli.get(name)!r}, not {exp!r}")
    return probs


def load_fork(seed: int, *, parent: Optional[Parent] = None, models_dir: Optional[Path] = None,
              marker_dir: Optional[Path] = None) -> Fork:
    """The finished fork of ``seed``, VERIFIED by its own record and hashed, or :class:`ForksError`."""
    run = run_name(seed)
    par = parent or load_parent(parent_index(seed), models_dir=models_dir, marker_dir=marker_dir)
    d = _models(models_dir) / run
    if not d.is_dir():
        raise ForksError(f"{run}: no run dir under {d.parent}")
    probs = record_problems(d, seed, par)
    if probs:
        raise ForksError("; ".join(probs))
    z = d / "final_model.zip"
    return Fork(seed, arm_of(seed), run, par.index, str(z), sha256_file(z), _step(_json(d / "metadata.json"), d))


def load_forks(seeds: Sequence[int] = ORDER, *, models_dir: Optional[Path] = None,
               marker_dir: Optional[Path] = None) -> Tuple[List[Parent], List[Fork]]:
    """``(the three parents, the forks of seeds)``; every problem of every file in ONE refusal."""
    parents = load_parents(models_dir=models_dir, marker_dir=marker_dir)
    out, probs = [], []
    for seed in seeds:
        try:
            out.append(load_fork(seed, parent=parents[parent_index(seed) - 1], models_dir=models_dir))
        except ForksError as exc:
            probs.append(str(exc))
    if probs:
        raise ForksError("; ".join(probs))
    return parents, out


def main(argv: Optional[Sequence[str]] = None) -> int:
    ap = argparse.ArgumentParser(prog="python -m main.x73.forks", description=(__doc__ or "").split("\n\n")[0])
    sub = ap.add_subparsers(dest="cmd", required=True)

    def common(p: argparse.ArgumentParser, seeded: bool) -> None:
        p.add_argument("--models-dir", default=None, help="default: the run archive (models/)")
        p.add_argument("--marker-dir", default=None, help=f"default: {MARKERS}")
        if seeded:
            p.add_argument("--seed", type=int, action="append", default=None, help="a fork (repeatable)")

    common(sub.add_parser("parents", help="G2: the three markers, each parent's final re-hashed against its own"), False)
    common(sub.add_parser("verify", help="re-hash and judge the record of each named fork (default: all six)"), True)
    common(sub.add_parser("argv", help="§4.1's launcher argv of each named fork, one token a line"), True)
    a = ap.parse_args(argv)
    models = Path(a.models_dir) if a.models_dir else None
    markers = Path(a.marker_dir) if a.marker_dir else None
    try:
        if a.cmd == "parents":
            print(json.dumps([asdict(p) for p in load_parents(models_dir=models, marker_dir=markers)], indent=1))
            return EXIT_OK
        seeds = [s for s in ORDER if s in set(a.seed)] if a.seed else list(ORDER)
        for s in a.seed or ():
            arm_of(s)
        if a.cmd == "verify":
            _parents, forks = load_forks(seeds, models_dir=models, marker_dir=markers)
            print(json.dumps([asdict(f) for f in forks], indent=1))
            return EXIT_OK
        if len(seeds) != 1:
            raise ForksError("argv prints ONE fork's command: give exactly one --seed")
        par = load_parent(parent_index(seeds[0]), models_dir=models, marker_dir=markers)
        print("\n".join(registered_argv(seeds[0], par)))
        return EXIT_OK
    except ForksError as exc:
        print(f"REFUSED: {exc}", file=sys.stderr)
        return EXIT_REFUSED


if __name__ == "__main__":
    sys.exit(main())
