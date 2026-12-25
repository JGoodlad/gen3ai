"""THE ADVANTAGE FILTER (`--adv-filter-fraction k`, `gen3_adv_filter_v1`; default 1.0 = OFF, today's update).

WHAT. Each update trains on the fraction ``k`` of the rollout's rows with the largest ABSOLUTE advantage and never
forwards the rest: every pass over the buffer costs ``k`` of what it costs today. It is the "top-advantage filter"
of Sokota et al. 2025 (Ataraxos, arXiv 2511.07312 §S3.4: the 0.75 quantile of |advantage|) and of the Generals.io
agent (arXiv 2606.23348 §V-E: k = 25 %), built as both describe it:

* the advantages are normalised over the WHOLE rollout first, ``z = (A - mean) / (std + 1e-8)``, and the rows are
  ranked by ``|z|`` (so a row is kept for mattering, whichever way: the filter does not push toward chosen actions);
* ALL loss terms (policy, value / win-prob, entropy, every belief and intent term) are computed on the kept rows
  only, in micro-batches of the unchanged size; nothing is reweighted;
* the kept count is a whole number of micro-batches: ``round(k * rows / batch_size) * batch_size``, at least one.

HOW (three small pieces, each a no-op at 1.0):

1. `prepare`, once per update before the epoch loop and after K9(b) and the label alignment (they read the whole
   buffer): `select` ranks the rows and sets ``RolloutBuffer.row_subset``; the buffer's own ``get()`` then permutes
   those rows. NO ARRAY IS WRITTEN: a served row carries its stored advantage, return, value, behaviour log-prob,
   mask and observation, so the value targets and the PPO ratio are exactly the unfiltered update's for that row.
2. the advantage R1 receives is ``z`` at the ROLLOUT's mean and std (`normalised`), and R1's own per-micro-batch
   normalisation is OFF for a filtered run (`TrainSetup._micro_static`). Normalising inside a micro-batch of kept
   rows would divide by THEIR spread (about twice the rollout's at k = 0.25) and shrink every kept row's weight;
   this way a kept row's policy-gradient weight is what the unfiltered update gives it, up to the sampling noise
   of a 2,048-row mean and std.
3. `release` after the loop clears the subset, so nothing later reads a filtered buffer by accident.

WHAT IT DOES TO THE STATISTICS (read these before reading a filtered run's TensorBoard):

* ``train/approx_kl``, ``train/clip_fraction`` and their per-epoch series are means over the rows TRAINED, never
  diluted by dropped rows: the KL→LR controller reads the quantity PPO's trust region is defined on. It is not
  the policy's movement over the whole rollout (dropped rows move only through what the kept rows teach), and
  how the two compare at one learning rate is UNMEASURED; the rate the controller settles at is a recipe effect
  a read of this lever reports.
* ``train/value_loss``, ``win_prob/*`` (loss, Brier, calibration) and every ``belief/*`` loss are over the kept
  rows, which are by construction the rows where the critic was most wrong: they read WORSE than an unfiltered
  run's and do not compare with it. ``train/explained_variance`` and ``signal/*`` stay over the whole rollout.
* THE CRITIC'S SELECTION EFFECT is real and neither paper corrects it: the value loss sees a row only when the
  outcome surprised the critic. ``adv_filter/return_mean_kept_minus_all`` and ``adv_filter/win_label_kept_minus_all``
  report how far the kept rows' targets sit from the rollout's every update; calibration is the read's guard.

The optimizer steps per pass fall with the rows (`dose.optimizer_steps_per_epoch` on the kept count); a launch
whose kept rows do not hold one full accumulation group is refused (`check_shape`).
"""
from __future__ import annotations

from typing import TYPE_CHECKING, Any, Dict, NamedTuple, Optional

import numpy as np

if TYPE_CHECKING:
    import torch

from main.exit_codes import FatalConfigError

#: The micro-step's own epsilon (`micro_step.micro_step`: ``adv.std() + 1e-8``).
EPS = 1e-8
TAG = "adv_filter"


class AdvFilterError(FatalConfigError):
    """A filtered update that cannot be what the flag says (a bad fraction, a shape with no full accumulation
    group, a lever it does not combine with). Deterministic: `FATAL_CONFIG`, no restart loop."""


class Selection(NamedTuple):
    """One update's selection. ``rows``: the kept flat row indices (``RolloutBuffer.get()``'s env-major layout),
    ascending. ``mean`` / ``std``: the WHOLE rollout's raw-advantage mean and unbiased std (float64), the
    normalisation every kept row receives. ``threshold``: the smallest kept ``|z|``."""
    rows: np.ndarray
    mean: float
    std: float
    threshold: float
    n_all: int


def fraction_of(model: Any) -> float:
    return float(getattr(model, "adv_filter_fraction", 1.0) or 1.0)


def on(model: Any) -> bool:
    """Is ``model``'s update filtered? The ONE predicate: the R1 static declared at startup, the per-update
    selection, the advantage hand-over and the dose all read it."""
    return fraction_of(model) < 1.0


def check_fraction(fraction: float) -> float:
    f = float(fraction)
    if not (0.0 < f <= 1.0) or f != f:
        raise AdvFilterError(f"--adv-filter-fraction must be in (0, 1], got {fraction!r} (1.0 = off)")
    return f


def kept_rows(n_rows: int, batch_size: int, fraction: float) -> int:
    """How many rows a filtered update trains on: ``round(fraction * n_rows / batch_size)`` whole micro-batches,
    at least one, never more than the rollout holds. At 1.0, ``n_rows``."""
    f = check_fraction(fraction)
    n, b = int(n_rows), int(batch_size)
    if n <= 0 or b <= 0 or n % b:
        raise AdvFilterError(f"an update of {n:,} rows must be a positive multiple of the micro-batch {b:,}")
    if f >= 1.0:
        return n
    micro = int(np.floor(f * n / b + 0.5))          # round half up: independent of banker's rounding
    return max(1, min(micro, n // b)) * b


def check_shape(n_rows: int, batch_size: int, grad_accum_steps: int, fraction: float) -> int:
    """`kept_rows`, REFUSING two shapes. (1) The kept count rounds to the whole rollout (a rollout of one micro-batch,
    or a fraction within half a micro-batch of 1): the run would train unfiltered under a filter's name; found by
    the CPU smoke, whose 2,048-row update is one 2,048-row micro-batch. (2) The kept rows hold no full accumulation
    group: the update would take one optimizer step per pass on a batch nobody declared (and the noise-scale probe,
    which reads a full group, would go dark). Called at launch (`combination_checks`) and again by `prepare`."""
    k = kept_rows(n_rows, batch_size, fraction)
    accum = max(1, int(grad_accum_steps or 1))
    if fraction < 1.0 and k >= int(n_rows):
        raise AdvFilterError(
            f"--adv-filter-fraction {fraction:g} would keep EVERY row: an update of {int(n_rows):,} rows is "
            f"{int(n_rows) // int(batch_size)} micro-batch(es) of {int(batch_size):,}, and the kept count is a whole "
            f"number of micro-batches (at least one). The run would train unfiltered while recording a filter. "
            f"Use a --batch-size that cuts the update into more micro-batches, or leave the filter off.")
    if fraction < 1.0 and k < int(batch_size) * accum:
        raise AdvFilterError(
            f"--adv-filter-fraction {fraction:g} keeps {k:,} of {int(n_rows):,} rows = {k // int(batch_size)} "
            f"micro-batches of {int(batch_size):,}, fewer than ONE accumulation group (--grad-accum-steps {accum} "
            f"= an effective batch of {int(batch_size) * accum:,}). Type the --grad-accum-steps this arm means: "
            f"at most {k // int(batch_size)} (one optimizer step per pass), or a divisor of it for more steps.")
    return k


def select(advantages_flat: np.ndarray, batch_size: int, fraction: float) -> Selection:
    """Rank the rollout's rows by ``|z|`` and keep `kept_rows` of them. Deterministic: a stable sort, so rows
    tied at the threshold are kept in row order. ``advantages_flat`` is the raw GAE advantage of every row in
    ``get()``'s flat layout; it is read, never written."""
    a = np.asarray(advantages_flat, dtype=np.float64).reshape(-1)
    if not np.isfinite(a).all():
        raise AdvFilterError("the advantage filter was handed a non-finite advantage (K9(c)'s buffer check runs "
                             "before it; this buffer skipped it)")
    k = kept_rows(a.size, batch_size, fraction)
    mean = float(a.mean())
    std = float(a.std(ddof=1)) if a.size > 1 else 0.0
    z = np.abs((a - mean) / (std + EPS))
    order = np.argsort(-z, kind="stable")[:k]
    return Selection(rows=np.sort(order).astype(np.int64), mean=mean, std=std,
                     threshold=float(z[order[-1]]), n_all=int(a.size))


def flat(buf: Any, arr: np.ndarray) -> np.ndarray:
    """A per-row array of ``buf`` in ``get()``'s flat row order, whether or not ``get()`` has flattened it."""
    if bool(getattr(buf, "generator_ready", False)):
        return np.asarray(arr).reshape(int(buf.buffer_size) * int(buf.n_envs), -1)
    return type(buf).swap_and_flatten(np.asarray(arr))


def selection_tags(buf: Any, sel: Selection) -> Dict[str, float]:
    """The ``adv_filter/*`` scalars of one selection (module docs): what was kept, and how far the kept rows'
    value targets sit from the rollout's."""
    a = flat(buf, buf.advantages).reshape(-1).astype(np.float64)
    z = (a - sel.mean) / (sel.std + EPS)
    zk = z[sel.rows]
    ret = flat(buf, buf.returns).reshape(-1).astype(np.float64)
    out = {
        f"{TAG}/kept_fraction": float(sel.rows.size) / float(sel.n_all),
        f"{TAG}/kept_rows": float(sel.rows.size),
        f"{TAG}/abs_adv_threshold": sel.threshold,
        f"{TAG}/kept_abs_adv_mean": float(np.abs(zk).mean()),
        f"{TAG}/all_abs_adv_mean": float(np.abs(z).mean()),
        f"{TAG}/kept_positive_frac": float((zk > 0).mean()),
        f"{TAG}/return_mean_kept_minus_all": float(ret[sel.rows].mean() - ret.mean()),
    }
    obs = getattr(buf, "observations", None)
    if isinstance(obs, dict) and "win_target" in obs and "win_mask" in obs:
        t = flat(buf, obs["win_target"]).reshape(sel.n_all, -1)[:, 0].astype(np.float64)
        m = flat(buf, obs["win_mask"]).reshape(sel.n_all, -1)[:, 0].astype(np.float64)
        if m.sum() > 0 and m[sel.rows].sum() > 0:
            out[f"{TAG}/win_label_kept_minus_all"] = float(
                (t[sel.rows] * m[sel.rows]).sum() / m[sel.rows].sum() - (t * m).sum() / m.sum())
    return out


def prepare(model: Any) -> Optional[Selection]:
    """Select this update's rows (module docs, piece 1). None and NOTHING touched when the filter is off."""
    if not on(model):
        return None
    buf = model.rollout_buffer
    if getattr(buf, "is_weights", None) is not None:
        raise AdvFilterError("--adv-filter-fraction does not combine with --overlap-collect: the decoupled update "
                             "weights each row AFTER normalising it per micro-batch, the filter normalises over the "
                             "rollout (one lever per arm)")
    n = int(buf.buffer_size) * int(buf.n_envs)
    check_shape(n, int(model.batch_size), int(getattr(model, "grad_accum_steps", 1) or 1), fraction_of(model))
    sel = select(flat(buf, buf.advantages), int(model.batch_size), fraction_of(model))
    buf.row_subset = sel.rows
    model._adv_filter_selection = sel
    for k, v in selection_tags(buf, sel).items():
        model.logger.record(k, v)
    return sel


def release(model: Any) -> None:
    """After the epoch loop: the subset is this update's, not the buffer's (module docs, piece 3)."""
    if on(model):
        model.rollout_buffer.row_subset = None
        model._adv_filter_selection = None


def normalised(advantages: Any, sel: Selection) -> Any:
    """The advantage R1 receives for a micro-batch of kept rows: the micro-step's own expression at the ROLLOUT's
    statistics instead of the micro-batch's (module docs, piece 2). A torch tensor in, the same dtype out."""
    return (advantages - sel.mean) / (sel.std + EPS)


def gate_advantages(model: Any, advantages: "torch.Tensor") -> "torch.Tensor":
    """The advantage argument the compile gate hands R1 for its fixture rows (`compile_regions._r1_advantages`): the
    SAME tensor when the run is not filtered. A filtered run's static turns R1's own normalisation off and `train()`
    hands R1 the advantage normalised at the rollout's statistics; the gate has no rollout, so it normalises the
    fixture rows at THEIR OWN statistics: the values R1's own normalisation would have computed, so every gate
    judges the function a filtered update runs."""
    if not on(model) or not bool(getattr(model, "normalize_advantage", True)):
        return advantages
    a = advantages.detach().double().reshape(-1)
    std = float(a.std()) if a.numel() > 1 else 0.0
    sel = Selection(rows=np.arange(int(a.numel()), dtype=np.int64), mean=float(a.mean()), std=std, threshold=0.0,
                    n_all=int(a.numel()))
    out: "torch.Tensor" = normalised(advantages, sel)
    return out
