"""X35-A3′'s UNITS: the six targets of §15.4, each judged by its own record, and the rule file every reader runs.

A target is the final of one main run: the three A3′ forks ``rb_x35_a3p_s3501..s3503`` (side ``a3p``) and C0's
finals ``rb_x35_c0_s3501..s3503`` (side ``c0``). :func:`target` is the ONLY way a reader takes one:

* a C0 final is BANKED: it must hash to the registered list ``a3prime/opponents_a3p.json`` at its registered step
  (:func:`main.x35.a3p.target`);
* an A3′ final is judged by its own record, the part of §15.9's VOID list a RECORD shows: at or past
  300,000,170, ``ent_coef`` 0.05, ``magnet_kl_coef`` 0, 10 epochs, effective batch 65,536, no pin but ``9e97cad5``
  (the kit's check, the one a responder's launch goes through), and a FORK of the registered parent
  (``rb_x26_s2601`` @280,000,170 by sha256) at its own seed (:func:`fork_lineage_problems`).

What only the LAUNCH shows (the banner, a VOID line, the first table rows, the launcher's exit code, K9(b), the dose
row) is the window chain's arm-end check (§15.13 items 5 and 6) and is never re-read here: an unrepaired VOID is
declared to the verdict's verb (``python -m main.a3p.decide --void``).

Every refusal names every problem at once (:class:`UnitsError`). ``models/`` is only read.
"""
from __future__ import annotations

import contextlib
import json
import os
import runpy
from dataclasses import dataclass
from pathlib import Path
from typing import Any, Dict, Iterator, List, Mapping, Optional, Sequence, Tuple

from main.x35 import a3p as K
from utils.paths import main_models_dir, repo_path

PREREG = K.A3P_PREREG
RULE_FILE = "designs/research_state/measurements/x35_a3_main_exploiters_2026-11-16/a3prime/a3p_rule.py"
SIDES = (K.FORK_ARM, "c0")
SEEDS = K.FORK_SEEDS
#: the six targets in §15.8's order (the two sides interleaved): ``a3ps3501``, ``c0s3501``, ``a3ps3502``, ...
TAGS: Tuple[str, ...] = tuple(arm[len("a3pr_"):] for arm in K.RESPONDER_ARMS)


class UnitsError(ValueError):
    """A file that is missing, moved, or not what §15 registers: a refusal, never a guess."""


@dataclass(frozen=True)
class Final:
    side: str         # "a3p" or "c0"
    seed: int         # the main run's seed (3501..3503)
    run: str
    path: str         # the final_model.zip a cell plays
    sha256: str
    step: int

    @property
    def tag(self) -> str:
        return tag(self.side, self.seed)


def tag(side: str, seed: int) -> str:
    t = f"{side}s{int(seed)}"
    if t not in TAGS:
        raise UnitsError(f"({side!r}, {seed!r}) is not one of the six targets {list(TAGS)}")
    return t


def arm(t: str) -> str:
    """The kit arm of target ``t``'s responder."""
    if t not in TAGS:
        raise UnitsError(f"{t!r} is not one of the six targets {list(TAGS)}")
    return f"a3pr_{t}"


def responder_run(t: str) -> str:
    return K.run_format(arm(t)).format(seed=K.RESP_SEEDS[0])


def models(models_dir: Optional[Path]) -> Path:
    d = Path(models_dir) if models_dir is not None else main_models_dir()
    if d is None or not Path(d).is_dir():
        raise UnitsError(f"no run archive at {d!r} (--models-dir)")
    return Path(d)


def registered() -> Dict[str, Any]:
    """The registered list, refused unless §15 is the registered amendment in this checkout and the list hashes to
    its registered sha256."""
    why = K.registration_problem()
    if why is not None:
        raise UnitsError(f"A3′ is not registered in this checkout: {why}")
    try:
        return K.load_opponents()
    except K.A3PError as exc:
        raise UnitsError(str(exc)) from exc


_RULE: Dict[str, Dict[str, Any]] = {}


def rule() -> Dict[str, Any]:
    """The rule file, RUN (its statistic and classes are never restated in ``src/``)."""
    path = str(repo_path(RULE_FILE))
    if path not in _RULE:
        _RULE[path] = runpy.run_path(path)
    return _RULE[path]


def metadata(run_dir: Path) -> Dict[str, Any]:
    f = Path(run_dir) / "metadata.json"
    try:
        md = json.loads(f.read_text(encoding="utf-8"))
    except (OSError, ValueError) as exc:
        raise UnitsError(f"{Path(run_dir).name}: metadata.json is unreadable ({exc})") from exc
    return md if isinstance(md, dict) else {}


def fork_lineage_problems(run_dir: Path, doc: Mapping[str, Any], seed: int) -> List[str]:
    """§15.9: an A3′ fork's record is a FORK of the registered parent by sha256, at the parent's step, at its own
    seed (``[]`` = it is)."""
    name = Path(run_dir).name
    md = metadata(run_dir)
    lin = md.get("lineage") if isinstance(md.get("lineage"), dict) else {}
    par = lin.get("fork_parent") if isinstance(lin.get("fork_parent"), dict) else {}
    want = doc["parent"]
    probs: List[str] = []
    if lin.get("role") != "fork":
        probs.append(f"{name}: recorded lineage role {lin.get('role')!r}, not 'fork'")
    if par.get("sha256") != want["sha256"]:
        probs.append(f"{name}: forked from a file with sha256 {str(par.get('sha256'))[:12]}, not the registered "
                     f"parent's {want['sha256'][:12]} ({want['run']} @{int(want['step']):,})")
    if lin.get("fork_step") != int(want["step"]):
        probs.append(f"{name}: forked at {lin.get('fork_step')!r}, not at the parent's step {int(want['step']):,}")
    got = (md.get("cli_args") or {}).get("seed")
    if got != int(seed):
        probs.append(f"{name}: recorded seed {got!r}, not {seed}")
    return [f"{p} ({K.TAG} §15.9)" for p in probs]


def target(side: str, seed: int, *, models_dir: Optional[Path] = None,
           doc: Optional[Mapping[str, Any]] = None) -> Final:
    """The target ``(side, seed)``, VERIFIED (module docstring), or :class:`UnitsError`."""
    t = tag(side, seed)
    doc = registered() if doc is None else doc
    md = models(models_dir)
    try:
        got = K.target(arm(t), str(md), floor=int(doc["parent"]["step"]) + K.L_FORK, doc=doc)
    except K.A3PError as exc:
        raise UnitsError(str(exc)) from exc
    if side == K.FORK_ARM:
        probs = fork_lineage_problems(Path(got["path"]).parent, doc, seed)
        if probs:
            raise UnitsError("; ".join(probs))
    return Final(side, int(seed), got["run"], got["path"], got["sha256"], int(got["step"]))


def load(pairs: Sequence[Tuple[str, int]], *, models_dir: Optional[Path] = None,
         doc: Optional[Mapping[str, Any]] = None) -> List[Final]:
    """The named targets in order; every problem of every one in ONE refusal."""
    doc = registered() if doc is None else doc
    out, probs = [], []
    for side, seed in pairs:
        try:
            out.append(target(side, seed, models_dir=models_dir, doc=doc))
        except UnitsError as exc:
            probs.append(str(exc))
    if probs:
        raise UnitsError("; ".join(probs))
    return out


def forks(*, models_dir: Optional[Path] = None, doc: Optional[Mapping[str, Any]] = None) -> List[Final]:
    """The three A3′ finals in seed order."""
    return load([(K.FORK_ARM, s) for s in SEEDS], models_dir=models_dir, doc=doc)


def side_seed(t: str) -> Tuple[str, int]:
    side, seed = K.target_of(arm(t))
    return side, int(seed)


@contextlib.contextmanager
def cwd(path: Optional[Path]) -> Iterator[None]:
    """Run a block from ``path`` (``None``: where we are): a run's recorded team paths are repo-relative."""
    if path is None:
        yield
        return
    old = os.getcwd()
    os.chdir(path)
    try:
        yield
    finally:
        os.chdir(old)
