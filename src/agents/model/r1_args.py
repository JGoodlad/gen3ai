"""R1's ARGUMENT TUPLE (`compile_regions._r1_args`): its layout and the accessors every reader takes it through.

`_r1_args` returns ``(policy, obs, actions, action_masks, old_log_prob, old_values, advantages, returns, static
[, magnet column])``: CE-3d's magnet column (`--magnet-kl-coef` > 0, `gen3_magnet_kl_v1`) FOLLOWS the static, so the
static is never ``args[-1]`` (2026-12-05: `main.ops.diag_bf16_canary` read ``args[-1]`` and died on a magnet run after
its compile; `compile_regions.golden_row_losses` read it too, where the column's missing attributes defaulted
silently).
"""
from __future__ import annotations

from typing import Any, Optional, Tuple

import torch

from agents.model import compile_trainer as ct

R1_OLD_LOG_PROB_INDEX = 4
R1_STATIC_INDEX = 8
R1_MAGNET_INDEX = 9


def r1_static_of(args: Tuple[Any, ...]) -> Any:
    """R1's static (`MicroStatic`) from an `_r1_args` tuple, at its declared position. Raises `CompileTrainerError`
    when that slot is not a `MicroStatic` (never read a tensor as the static)."""
    from agents.training.instrumented_ppo.micro_step import MicroStatic
    st = args[R1_STATIC_INDEX] if len(args) > R1_STATIC_INDEX else None
    if not isinstance(st, MicroStatic):
        raise ct.CompileTrainerError(
            f"R1's arguments: slot {R1_STATIC_INDEX} is {type(st).__name__}, not the MicroStatic (`_r1_args`' layout: "
            f"{len(args)} arguments)")
    return st


def r1_magnet_of(args: Tuple[Any, ...]) -> Optional[torch.Tensor]:
    """CE-3d's magnet column from an `_r1_args` tuple (None with the magnet off). Raises `CompileTrainerError` when the
    tuple's length disagrees with its static's `magnet_coef` (a column without the term, or the term without one)."""
    coef = float(r1_static_of(args).magnet_coef)
    want = R1_MAGNET_INDEX + int(coef > 0.0)
    if len(args) != want:
        raise ct.CompileTrainerError(f"R1's arguments: {len(args)} with magnet_coef {coef} (want {want})")
    return args[R1_MAGNET_INDEX] if coef > 0.0 else None
