"""What a ``--model`` RESUME does to a run's recorded ``cli_args``, and what each rewritten key is judged on instead.

``metadata.json`` is rewritten at every save and its ``cli_args`` is the LAST process's namespace. After a typed
``--model`` launch (phase 2, and every restart child after it: :func:`process_kind` ``"resume"``) some keys no longer
hold what the run is: the resume neither types nor inherits them, so they read the parser's default, the un-desugared
sugar or an ``"inherited"`` label. A guard that compares them with the FRESH argv's values refuses a sound run
(PLAIN-1's 100M guard, 2026-12-27: ``allow_nonproduction_arch`` and ``damage_matrices``).

:func:`rewrites` DERIVES the set from the trainer's own classes, so a flag added there is covered here:

========== ===================================================== ================================================
kind       the keys                                              what a resumed run is judged on
========== ===================================================== ================================================
consent    ``launch_flags.PER_LAUNCH``, group ``consent``        its immutable ``original_command`` carries the flag
umbrella   ``PER_LAUNCH``, group ``fresh-only`` (``arch``, the    its ``model_config.json``: every field the registered
           ``unified_*`` sugar, ``damage_matrices``)             argv resolves (:func:`architecture_problems`)
shape      ``recipe_surface.INERT_ON_RESUME`` less ``lr``        ``metadata.json``'s top level (:data:`TRUE_KEYS`)
label      ``<field>_source`` of a recorded field                nothing: the field itself is inherited and compared
========== ===================================================== ================================================

``lr`` is NOT excused, though the trainer calls it inert: the optimizer's rate is the checkpoint's, but the KL
controller's ceiling is 2 x ``args.lr`` (``main.train.callbacks``), so a resume that does not type the lever's
``--lr`` really trains under another ceiling, and is refused. The other ``PER_LAUNCH`` groups (host, process, fork
act) are not carried by a resume either, and no record stands for them: a lever there was really dropped, so they
stay compared and :func:`dropped_reason` says why. Every other key is inherited, and compared in ``cli_args``.

A resumed process must also hold a consent, umbrella or label at the value a resume leaves (:func:`resume_value`):
anything else was typed on the resume, and is named.
"""
from __future__ import annotations

import json
import shlex
from functools import lru_cache
from pathlib import Path
from typing import Any, List, Mapping, Optional

CONSENT, UMBRELLA, SHAPE, LABEL = "consent", "umbrella", "shape", "label"
#: ``metadata.json``'s TOP-LEVEL fields that hold the run's true rollout shape after any resume (``cli_args``' copies
#: are inert on one).
TRUE_KEYS = ("batch_size", "n_steps")


def process_kind(cli: Mapping[str, Any]) -> str:
    """What launched a run's LAST process: ``fresh`` (no ``--model``), ``restart`` (the launcher's own six-hour
    restart child, which keeps the fresh argv's ``--run-name`` beside its ``--model``) or ``resume`` (a typed
    ``--model`` command: phase 2, and every restart child after it)."""
    if cli.get("model") is None:
        return "fresh"
    return "restart" if cli.get("run_name") is not None else "resume"


def same(a: Any, b: Any) -> bool:
    return bool(json.loads(json.dumps(a, default=str)) == json.loads(json.dumps(b, default=str)))


@lru_cache(maxsize=1)
def rewrites() -> Mapping[str, str]:
    """``cli_args`` key -> its kind, for every key a resume rewrites and something else stands for (module docstring)."""
    from main.train.launch_flags import PER_LAUNCH
    from main.train.recipe_surface import INERT_ON_RESUME

    groups = {"consent": CONSENT, "fresh-only": UMBRELLA}
    out = {k: groups[p.group] for k, p in PER_LAUNCH.items() if p.group in groups}
    out.update({k: SHAPE for k in INERT_ON_RESUME if k in TRUE_KEYS})
    out.update({f"{f}_source": LABEL for f in recorded_fields()})
    return out


@lru_cache(maxsize=1)
def recorded_fields() -> "frozenset[str]":
    """The fields ``model_config.json`` records (``ModelVersion``'s)."""
    import dataclasses

    from agents.model.model_version import ModelVersion

    return frozenset(f.name for f in dataclasses.fields(ModelVersion))


def dropped_reason(key: str) -> Optional[str]:
    """Why a resume does not carry ``key`` though nothing stands for it, or ``None`` (it is carried, or excused)."""
    from main.train.launch_flags import PER_LAUNCH

    if key == "lr":
        return "a resume does not carry it, and the KL controller's ceiling is 2 x it"
    p = PER_LAUNCH.get(key)
    return None if p is None or key in rewrites() else f"a resume does not carry it: {p.reason}"


def resume_value(kind: str, value: Any) -> bool:
    """Is ``value`` what a resume that typed nothing leaves on a key of ``kind``? (The shape keys are inert.)"""
    if kind == LABEL:
        return bool(value == "inherited")
    return kind == SHAPE or value in (None, False, "off")


def kind_drift(key: str, a: Mapping[str, Any], b: Mapping[str, Any]) -> bool:
    """Is a difference in ``key`` between two runs' last processes their KINDS' doing, never a run's? Only between
    different kinds, only on a rewritten key, and only where a resumed side holds what a resume leaves."""
    kind = rewrites().get(key)
    if kind is None or process_kind(a) == process_kind(b):
        return False
    return all(resume_value(kind, c.get(key)) for c in (a, b) if process_kind(c) == "resume")


def architecture_problems(run_dir: Path, recorded: Mapping[str, Any]) -> List[str]:
    """``model_config.json`` against ``recorded``: every field of it the run's registered argv resolves, at the pin
    (:func:`main.b1.fresh.lever_check`'s ``recorded``). A missing file or field is a problem, never a pass."""
    try:
        mc = json.loads((run_dir / "model_config.json").read_text())
    except (OSError, ValueError) as e:
        return [f"model_config.json cannot be read ({type(e).__name__}): the run's architecture is unshown"]
    if not isinstance(mc, dict):
        return ["model_config.json is not an object: the run's architecture is unshown"]
    return [f"model_config.json has no {k} (its argv resolves {want!r} at the pin)" if k not in mc
            else f"model_config.json {k} {mc[k]!r} is not its argv's {want!r} at the pin"
            for k, want in sorted(recorded.items()) if k not in mc or not same(mc[k], want)]


def _carries(original_command: Any, key: str) -> bool:
    try:
        return "--" + key.replace("_", "-") in shlex.split(str(original_command or ""))
    except ValueError:
        return False


def expected_problems(md: Mapping[str, Any], expected: Mapping[str, Any]) -> List[str]:
    """``expected`` (what the run's registered argv resolves at the pin, by ``cli_args`` key) against the run's record.
    A fresh or restart process: every key in ``cli_args``, exactly. A resumed one: a rewritten key on what it stands
    for (module docstring), every other key in ``cli_args``."""
    cli = md.get("cli_args") or {}
    resumed = process_kind(cli) == "resume"
    probs: List[str] = []
    for k, want in sorted(expected.items()):
        got, kind = cli.get(k), rewrites().get(k) if resumed else None
        if kind is None:
            if not same(got, want):
                why = dropped_reason(k) if resumed else None
                probs.append(f"cli_args.{k} {got!r} is not its argv's {want!r} at the pin" + (f" ({why})" if why else ""))
            continue
        if not resume_value(kind, got) and not same(got, want):
            probs.append(f"cli_args.{k} {got!r} was typed on the resume: its argv resolves {want!r} at the pin")
        if kind == CONSENT and _carries(md.get("original_command"), k) != bool(want):
            probs.append(f"original_command {'does not carry' if want else 'carries'} --{k.replace('_', '-')}, which its "
                         f"argv resolves to {want!r}")
        if kind == SHAPE and not same(md.get(k), want):
            probs.append(f"metadata.json's {k} {md.get(k)!r} is not its argv's {want!r} at the pin")
    return probs

