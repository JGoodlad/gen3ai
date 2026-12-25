"""HOW THE LEARNER'S EDGE BIAS IS ASSEMBLED — a run-time switch on `EdgeBias` (`gen3_edge_bias_assembly_v1`, T42).

`EdgeBias.forward` adds 17 families' mapped cells into the dense attention bias ``[B, 4, n, n]``. Its default,
``slices``, does one read-modify-write slice assignment per family and direction; each one's backward clones the
whole bias gradient (`team_transformer.assemble_blocks` has the arithmetic). ``blocks`` queues the same writes in
the same order and builds the bias once with `torch.cat`.

WHAT IT CHANGES. Time and memory traffic in a forward that is BACKPROPAGATED. Not the numbers: in eager mode the
forward and every gradient are bit-identical (`edge_bias_assembly_test.py`: random blocks, the production
extractor, and the K9 learner golden's whole update under ``blocks``). A compiled graph may reassociate; R1's
startup gate and canary judge it like any other compiled micro-step.

WHO GETS IT. The LEARNER's live policy only, through `--edge-bias-assembly` (`apply_run_assembly`, called from
`apply_training_hparams` before the R1 compile). It is an attribute, not a parameter or a buffer: the state dict
is unchanged, so T2, eval and every snapshot (built from a state dict) keep ``slices`` and the served numerics
do not move. Without a backward ``blocks`` is one extra full-size copy and buys nothing.
"""
from __future__ import annotations

from typing import Any, List, Optional

import torch

from agents.model.team_transformer import EDGE_BIAS_ASSEMBLIES, EdgeBias

DEFAULT_ASSEMBLY = "slices"


def _edge_modules(module: torch.nn.Module) -> List[EdgeBias]:
    return [m for m in module.modules() if isinstance(m, EdgeBias)]


def set_assembly(module: torch.nn.Module, assembly: str) -> int:
    """Set every `EdgeBias` under ``module`` to ``assembly`` (`EDGE_BIAS_ASSEMBLIES`); returns how many were set
    (0 for a network with no edge families). A compiled region that traced the module before this call is stale:
    set it BEFORE `compile_regions.install`."""
    if assembly not in EDGE_BIAS_ASSEMBLIES:
        raise ValueError(f"edge-bias assembly must be one of {EDGE_BIAS_ASSEMBLIES}, got {assembly!r}")
    mods = _edge_modules(module)
    for m in mods:
        m.assembly = assembly
    return len(mods)


def assembly_of(module: torch.nn.Module) -> str:
    """The one assembly every `EdgeBias` under ``module`` uses (``slices`` when there is none); a MIX raises."""
    kinds = {m.assembly for m in _edge_modules(module)}
    if len(kinds) > 1:
        raise RuntimeError(f"the edge-bias modules are at MIXED assemblies {sorted(kinds)}: set_assembly sets them all")
    return kinds.pop() if kinds else DEFAULT_ASSEMBLY


def apply_run_assembly(model: Any, assembly: Optional[str]) -> int:
    """The run flag's one application (`apply_training_hparams`): record ``model.edge_bias_assembly`` and set the
    live policy's `EdgeBias`. ``None`` (a namespace without the dest: the learner golden, a test) is ``slices``."""
    mode = str(assembly or DEFAULT_ASSEMBLY)
    if mode not in EDGE_BIAS_ASSEMBLIES:
        raise ValueError(f"--edge-bias-assembly must be one of {EDGE_BIAS_ASSEMBLIES}, got {mode!r}")
    model.edge_bias_assembly = mode
    return set_assembly(model.policy, mode)
