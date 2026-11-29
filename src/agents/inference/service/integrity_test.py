"""`gen3_t2_output_integrity_v1`: the host-side check on a flush's outputs (``integrity.check_host_outputs``).

Each refusal below is a shape a served row took, or could take, when the device or a transfer did not compute the
function of its inputs (rb_b1c_s5110, 2026-11-28: a hung GPU, no CUDA error, a log-prob finite where the mask
forbade the action). The sound rows are the decision forward's own (``decision.masked_logp``), so the check and the
forward cannot drift apart. The service's use of it (one check per flush, the arena poison) is ``service_test.py``.
"""
from __future__ import annotations

import numpy as np
import pytest
import torch

from agents.inference.service import OutputIntegrityError
from agents.inference.service.decision import masked_logp
from agents.inference.service.integrity import NORM_BAR, check_host_outputs, failures

A = 11          # switches 0..5, moves 6..9, Struggle 10


def _masks() -> np.ndarray:
    """Every shape of legal set the env core writes: moves + switches, a forced switch, a trapped active,
    Struggle, a single legal action."""
    rows = ["01111011110", "11101011110", "01100000000", "00000011110", "00000000001", "00010000000",
            "01111000001", "11111011110"]
    return np.array([[c == "1" for c in r] for r in rows], dtype=bool)


def _sound(scale: float = 6.0, seed: int = 0):
    mask = np.tile(_masks(), (8, 1))                                  # 64 rows
    g = torch.Generator().manual_seed(seed)
    raw = torch.randn(mask.shape[0], A, generator=g) * scale
    logp_t = masked_logp(raw, torch.as_tensor(mask))
    value = torch.rand(mask.shape[0], generator=g).numpy().astype(np.float32)
    return logp_t.numpy().copy(), value, logp_t.argmax(-1).numpy().copy(), mask


@pytest.mark.parametrize("scale", [0.0, 1.0, 6.0, 40.0, 400.0])
def test_the_decision_forwards_own_rows_pass(scale):
    """Sound at every logit scale, a 400-logit spread included (the illegal actions then hold all the pre-mask
    mass, the case that costs the second normalisation its precision), and far inside the bar."""
    logp, value, greedy, mask = _sound(scale)
    check_host_outputs(logp, value, greedy, mask, where="test")
    legal = np.where(mask, logp, -np.inf).astype(np.float64)
    norm = np.log(np.exp(legal).sum(axis=1))
    assert float(np.abs(norm).max()) < NORM_BAR / 100, "a sound row within two orders of magnitude of the bar"
    assert not any(rows.any() for rows in failures(logp, value, greedy, mask).values())


def _corruptions():
    def finite_where_forbidden(lp, v, g, m):      # THE FAULT: a pickable log-prob at an action the mask forbids
        r = int(np.flatnonzero(~m[:, 4])[0])
        lp[r, 4] = -1.25

    def another_states_rows(lp, v, g, m):         # a stale / misrouted flush: sound rows, served to other masks
        lp[:] = np.roll(lp, 1, axis=0)
        g[:] = np.roll(g, 1)

    def zeros(lp, v, g, m):
        lp[:] = 0.0
        g[:] = 0

    def the_arena_poison(lp, v, g, m):            # `Engine._poison_host`: a transfer that never landed
        lp[:] = np.nan
        v[:] = np.nan
        g[:] = -1

    def a_legal_action_impossible(lp, v, g, m):
        r, c = np.argwhere(m & (lp < lp.max(axis=1, keepdims=True)))[0]
        lp[r, c] = -np.inf

    def nan_at_a_forbidden_action(lp, v, g, m):   # not finite, so the legal PATTERN still matches the mask
        r, c = np.argwhere(~m)[0]
        lp[r, c] = np.nan

    def plus_inf_at_a_forbidden_action(lp, v, g, m):
        r, c = np.argwhere(~m)[0]
        lp[r, c] = np.inf

    def unnormalised(lp, v, g, m):                # the right pattern and argmax, not a distribution
        lp[5] = np.where(m[5], lp[5] + 0.01, lp[5])

    def one_log_prob_bit_flipped(lp, v, g, m):    # the exponent's low bit of a legal entry that holds real mass
        r, c = np.argwhere(m & (lp < -0.5) & (lp > -2.0))[0]      # (a change under the bar's 1e-3 of mass is
        lp.view(np.uint32)[r, c] ^= np.uint32(1 << 23)            # invisible here, and moves the row by less)

    def value_nan(lp, v, g, m):
        v[9] = np.nan

    def value_inf(lp, v, g, m):
        v[9] = np.inf

    def greedy_out_of_range(lp, v, g, m):
        g[2] = A

    def greedy_negative(lp, v, g, m):
        g[2] = -1

    def greedy_legal_but_not_the_best(lp, v, g, m):
        r = int(np.flatnonzero(m.sum(axis=1) > 1)[0])
        g[r] = int(np.flatnonzero(m[r] & (lp[r] < lp[r].max()))[0])

    def greedy_forbidden(lp, v, g, m):
        r, c = np.argwhere(~m)[0]
        g[r] = c

    return [finite_where_forbidden, another_states_rows, zeros, the_arena_poison, a_legal_action_impossible,
            nan_at_a_forbidden_action, plus_inf_at_a_forbidden_action, unnormalised, one_log_prob_bit_flipped,
            value_nan, value_inf, greedy_out_of_range, greedy_negative, greedy_legal_but_not_the_best,
            greedy_forbidden]


@pytest.mark.parametrize("corrupt", _corruptions(), ids=lambda f: f.__name__)
def test_a_row_that_is_not_a_decision_for_its_mask_is_refused(corrupt):
    logp, value, greedy, mask = _sound()
    corrupt(logp, value, greedy, mask)
    with pytest.raises(OutputIntegrityError, match="NOT a decision for the mask") as err:
        check_host_outputs(logp, value, greedy, mask, where="T2 flush 7, slot 3")
    assert str(err.value).startswith("T2 flush 7, slot 3: ") and "UNTRUSTED" in str(err.value)


def test_the_refusal_names_the_first_failing_row_its_mask_and_what_was_served():
    logp, value, greedy, mask = _sound()
    r = int(np.flatnonzero(~mask[:, 4])[2])
    logp[r, 4] = -1.25                                 # one row of 64, with every other condition still true of it
    with pytest.raises(OutputIntegrityError) as err:
        check_host_outputs(logp, value, greedy, mask, where="w")
    text = str(err.value)
    assert "1 of 64 rows" in text and f"First: row {r}, mask {''.join('1' if b else '0' for b in mask[r])}" in text
    assert "1 without a log-prob finite exactly where the mask allows the action" in text
    assert "1 without -inf where the mask forbids it" in text and "-1.25" in text
    assert "without the legal log-probs normalised" not in text and "without greedy" not in text
    assert "without a finite V" not in text


def test_the_bar_sits_three_orders_of_magnitude_from_a_sound_row_and_refuses_past_it():
    """Deterministic on both sides (rule 8): the offsets tested are a factor 2 from the bar, never at it."""
    logp, value, greedy, mask = _sound()
    for off, refused in ((NORM_BAR / 2, False), (NORM_BAR * 2, True), (-NORM_BAR / 2, False), (-NORM_BAR * 2, True)):
        lp = np.where(mask, logp + np.float32(off), logp)
        got = failures(lp, value, greedy, mask)["the legal log-probs normalised"]
        assert bool(got.all()) is refused and bool(got.any()) is refused, off
