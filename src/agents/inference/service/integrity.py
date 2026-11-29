"""THE HOST-SIDE INTEGRITY CHECK on what a flush hands out (`gen3_t2_output_integrity_v1`).

The decision forward derives every output from the mask it was sent (``decision.masked_logp``, ``engine.decide``):
an illegal entry is exactly ``-inf``, the legal ones are a normalised log-distribution, greedy is the row's argmax.
So the host can verify, against the mask the CALLER submitted (the ticket's own copy, which never crossed the
device), that what came back is a decision for those rows, without a second forward. It cannot say the legal
log-probs are the RIGHT ones: a row served from another state with the same mask passes (K9(b) recomputes a
sample of the trainee's rows for that). It says the device and both transfers carried THIS flush's masks through.

WHY (rb_b1c_s5110, 2026-11-28 18:17 PST): the GPU's firmware stopped answering (NVRM Xid 175, then 154 "GPU Reset
Required"), CUDA raised nothing in the process, and the service handed out log-probs that were finite where the
mask forbade the action. The keyed draw picked one and the env core's legality guard stopped the run. That guard
is the last line, not the first: it sees only an ILLEGAL pick, so a wrong pick that happens to be legal trains.
"""
from __future__ import annotations

from typing import Callable, Dict, Optional

import numpy as np

from agents.inference.service.spec import OutputIntegrityError

#: ``|logsumexp(legal log-probs)|`` above this is not a distribution. Healthy rows measure <= 8.4e-7 (the 5,568
#: served rows the three Segment B runs stored in ``behaviour_violations.jsonl``: graph backend, bf16 trunk), and
#: the fp32 bound is half an ulp of the largest legal PRE-mask log-prob, which reaches 1e-3 only past a logit gap
#: of 1e4. No healthy row is within three orders of magnitude of the bar.
NORM_BAR = 1e-3


def failures(logp: np.ndarray, value: np.ndarray, greedy: np.ndarray, mask: np.ndarray) -> Dict[str, np.ndarray]:
    """Per CONDITION of the output contract, the ``[n]`` bool rows that break it (every array all-False = sound)."""
    n, a = mask.shape
    legal = np.where(mask, logp, -np.inf)                 # a sound row's `logp` itself
    top = legal.max(axis=1)                               # the best legal log-prob (NaN if a legal entry is NaN)
    in_range = (greedy >= 0) & (greedy < a)
    picked = logp[np.arange(n), np.where(in_range, greedy, 0)]
    with np.errstate(invalid="ignore", over="ignore", divide="ignore"):
        norm = top + np.log(np.exp(legal.astype(np.float64) - top[:, None]).sum(axis=1))
        unnormalised = ~(np.abs(norm) <= NORM_BAR)        # written so a NaN fails
    return {
        "a log-prob finite exactly where the mask allows the action": (np.isfinite(logp) != mask).any(axis=1),
        "-inf where the mask forbids it": (~np.isneginf(logp) & ~mask).any(axis=1),
        "the legal log-probs normalised": unnormalised,
        "a finite V": ~np.isfinite(value),
        "greedy = the best legal action": ~(in_range & (picked == top)),
    }


def check_host_outputs(logp: np.ndarray, value: np.ndarray, greedy: np.ndarray, mask: np.ndarray, *,
                       where: str, owner: Optional[Callable[[int], str]] = None) -> None:
    """Raise `OutputIntegrityError` unless ``(logp [n, A], value [n], greedy [n])`` is a decision for ``mask [n, A]``
    (every row of which has a legal action: ``InferenceService.submit`` refuses one that has none). ``owner``
    names whose row a failing one is."""
    broken = {name: rows for name, rows in failures(logp, value, greedy, mask).items() if rows.any()}
    if not broken:
        return
    failing = np.logical_or.reduce(list(broken.values()))
    r = int(np.flatnonzero(failing)[0])
    whose = f" ({owner(r)})" if owner is not None else ""
    raise OutputIntegrityError(
        f"{where}: {int(failing.sum())} of {mask.shape[0]} rows are NOT a decision for the mask they were "
        f"submitted with (" + "; ".join(f"{int(rows.sum())} without {name}" for name, rows in broken.items())
        + f"). First: row {r}{whose}, mask {''.join('1' if b else '0' for b in mask[r])}, logp {logp[r].tolist()}, "
        f"value {float(value[r])!r}, greedy {int(greedy[r])}. The forward derives all of these from the mask it "
        "was sent, so the DEVICE or a TRANSFER did not compute the function of its inputs: a GPU fault (look for "
        "NVRM / Xid lines in `journalctl -k`), never a caller mistake. Nothing of this flush is handed out, and "
        "the weights on this device are UNTRUSTED.")
