"""THE ADVANTAGE FILTER (`--adv-filter-fraction`, `instrumented_ppo/adv_filter.py`, gen3_adv_filter_v1).

What each group pins, and what its revert does:

* THE SELECTION — the kept rows are the top fraction by |advantage normalised over the whole rollout|, whichever
  the sign, a whole number of micro-batches, deterministic on ties, and the input is never written.
* THE BUFFER — at 1.0 nothing changes (the same permutation from the same RNG draw); below it every epoch serves
  exactly the kept rows, once each, and every served row carries ITS OWN stored advantage, return, value,
  log-prob, action, mask and observation (a row / label misalignment fails here), in every device-batch mode.
* A REAL UPDATE on the K9 golden's rows — what R1 is handed (the rollout-normalised advantage, the untouched
  returns and behaviour log-probs, its own normalisation off), what the logger says (KL and clip fraction are
  means over the micro-batches TRAINED, never diluted by dropped rows; explained variance and `signal/*` stay
  over the whole rollout), how many optimizer steps were taken (the dose block's count), that the buffer's
  arrays are byte-identical afterwards and the selection is released.
* OFF IS TODAY — at 1.0 nothing of the filter runs and R1 receives the buffer's own advantages (the update's bytes
  on that default path are `learner_golden_test.py`'s).
* THE COMPILE GATE'S INPUTS — a filtered run's R1 static and the advantage the gate hands it describe the same
  function as the unfiltered R1 on the same rows.
* THE REFUSALS — a fraction out of range, a shape with no full accumulation group, the overlap's weights.
"""
from __future__ import annotations

from types import SimpleNamespace

import numpy as np
import pytest
import torch

from agents.training import dose
from agents.training.instrumented_ppo import adv_filter as AF
from agents.training.rollout_buffer import RolloutBuffer


# ------------------------------------------------------------------------------------------ the selection
def test_kept_rows_is_a_whole_number_of_micro_batches_and_production_keeps_twelve():
    assert AF.kept_rows(98_304, 2_048, 0.25) == 24_576 == 12 * 2_048
    assert AF.kept_rows(98_304, 2_048, 1.0) == 98_304
    assert AF.kept_rows(64, 16, 0.5) == 32
    assert AF.kept_rows(64, 16, 0.3) == 16            # 1.2 micro-batches rounds to 1
    assert AF.kept_rows(64, 16, 0.4) == 32            # 1.6 rounds to 2
    assert AF.kept_rows(96, 16, 0.25) == 32           # 1.5 rounds half UP
    assert AF.kept_rows(64, 16, 0.01) == 16           # never fewer than one micro-batch
    assert AF.kept_rows(64, 16, 0.999) == 64          # never more than the rollout
    for bad in (0.0, -0.1, 1.5, float("nan")):
        with pytest.raises(AF.AdvFilterError, match="must be in"):
            AF.kept_rows(64, 16, bad)
    with pytest.raises(AF.AdvFilterError, match="multiple of the micro-batch"):
        AF.kept_rows(70, 16, 0.5)


def test_the_dose_modules_row_count_is_the_learners():
    """`dose.trained_rows` restates `kept_rows` (it must stay torch-free): the two agree on every shape."""
    for n, b in ((98_304, 2_048), (64, 16), (96, 16), (4_096, 512), (2_304, 384)):
        for f in (1.0, 0.75, 0.5, 0.4, 0.3, 0.25, 0.1, 0.01):
            assert dose.trained_rows(n, b, f) == AF.kept_rows(n, b, f), (n, b, f)


def test_select_keeps_the_largest_absolute_normalised_advantages_of_either_sign():
    rng = np.random.default_rng(0)
    a = rng.normal(0.3, 2.0, size=4_096).astype(np.float32)
    a[7], a[11] = -50.0, 40.0                          # one decisive row of each sign
    before = a.copy()
    sel = AF.select(a, 512, 0.25)
    assert np.array_equal(a, before), "the selection wrote the advantages"
    assert sel.rows.dtype == np.int64 and sel.rows.size == 1_024 and sel.n_all == 4_096
    assert np.array_equal(sel.rows, np.unique(sel.rows)), "rows are ascending and unique"
    assert 7 in sel.rows and 11 in sel.rows, "a large NEGATIVE advantage is kept like a positive one"
    a64 = a.astype(np.float64)
    assert sel.mean == a64.mean() and sel.std == a64.std(ddof=1), "the statistics are the WHOLE rollout's"
    z = np.abs((a64 - sel.mean) / (sel.std + AF.EPS))
    dropped = np.setdiff1d(np.arange(a.size), sel.rows)
    assert z[sel.rows].min() >= z[dropped].max(), "a dropped row outranks a kept one"
    assert sel.threshold == z[sel.rows].min()
    # ranked by |z|, not by |A|: with a mean far from zero the two orders differ, and |z| is the one kept
    shifted = np.array([10.0, 10.2, 9.0, 11.5, 10.1, 9.9, 10.05, 12.0], dtype=np.float32)      # mean 10.34
    assert AF.select(shifted, 2, 0.25).rows.tolist() == [2, 7], "9.0 is further from the mean than 11.5"
    assert sorted(np.argsort(-np.abs(shifted))[:2].tolist()) == [3, 7]


def test_select_is_deterministic_and_ties_at_the_threshold_keep_the_earliest_rows():
    a = np.array([1.0, -1.0, 1.0, -1.0, 1.0, -1.0, 1.0, -1.0], dtype=np.float32)     # every |z| equal
    one, two = AF.select(a, 2, 0.5), AF.select(a.copy(), 2, 0.5)
    assert one.rows.tolist() == two.rows.tolist() == [0, 1, 2, 3]
    with pytest.raises(AF.AdvFilterError, match="non-finite"):
        AF.select(np.array([1.0, np.nan, 2.0, 3.0], dtype=np.float32), 2, 0.5)


def test_a_shape_with_no_full_accumulation_group_is_refused_and_names_the_fix():
    with pytest.raises(AF.AdvFilterError, match="--grad-accum-steps") as e:
        AF.check_shape(98_304, 2_048, 32, 0.25)        # production's accumulation: 12 kept micro-batches < 32
    assert "24,576" in str(e.value) and "at most 12" in str(e.value)
    assert AF.check_shape(98_304, 2_048, 12, 0.25) == 24_576
    assert AF.check_shape(98_304, 2_048, 6, 0.25) == 24_576
    assert AF.check_shape(98_304, 2_048, 32, 1.0) == 98_304     # off: never refused


def test_a_filter_that_would_keep_every_row_is_refused_not_run_as_a_silent_no_op():
    """The CPU smoke's shape: a 2,048-row update is ONE 2,048-row micro-batch, the kept count is at least one
    micro-batch, so 0.25 kept everything and the run logged `adv_filter/kept_fraction` 1. Refused now."""
    with pytest.raises(AF.AdvFilterError, match="EVERY row"):
        AF.check_shape(2_048, 2_048, 1, 0.25)
    with pytest.raises(AF.AdvFilterError, match="EVERY row"):
        AF.check_shape(64, 16, 1, 0.9)                 # 3.6 micro-batches of 4 round to all 4
    assert AF.check_shape(2_048, 256, 1, 0.25) == 512
    assert AF.check_shape(2_048, 2_048, 1, 1.0) == 2_048        # off: never refused


# ------------------------------------------------------------------------------------------ the buffer
def _golden():
    from agents.training import learner_golden as LG
    model = LG.build_learner()
    LG.load_buffer_into(model)
    return model


@pytest.fixture(scope="module")
def golden_model():
    """ONE K9 golden learner with its buffer loaded (64 real labelled rows), READ-ONLY for the tests that share it:
    a learner build is seconds, and a test that only reads does not need its own."""
    return _golden()


@pytest.fixture(scope="module")
def golden_buffer(golden_model):
    return golden_model.rollout_buffer


def _serve(buf, batch, epochs, seed):
    np.random.seed(seed)
    out = [[s for s in buf.get(batch)] for _ in range(epochs)]
    return out, np.random.get_state()[1][:8].tolist()


def test_without_a_subset_get_is_the_permutation_it_always_was(golden_buffer):
    buf = golden_buffer
    assert buf.row_subset is None and RolloutBuffer.row_subset is None
    n = buf.buffer_size * buf.n_envs
    served, rng_after = _serve(buf, 16, 2, seed=5)
    np.random.seed(5)
    want = [np.random.permutation(n) for _ in range(2)]
    assert rng_after == np.random.get_state()[1][:8].tolist(), "get() draws exactly one permutation per epoch"
    ret = buf.returns.reshape(-1)
    for ep, perm in zip(served, want):
        assert len(ep) == n // 16
        assert np.array_equal(np.concatenate([s.returns.numpy() for s in ep]), ret[perm])


@pytest.mark.parametrize("mode", ["host", "resident", "staged"])
def test_with_a_subset_every_epoch_serves_exactly_those_rows_each_with_its_own_fields(mode):
    import agents.training.instrumented_ppo.device_batches as DB

    buf = _golden().rollout_buffer
    n = buf.buffer_size * buf.n_envs
    sel = AF.select(AF.flat(buf, buf.advantages), 16, 0.5)
    buf.row_subset = sel.rows
    with DB.device_samples(buf, force=True, mode=mode):
        served, rng_after = _serve(buf, 16, 3, seed=9)
    np.random.seed(9)
    want = [sel.rows[np.random.permutation(sel.rows.size)] for _ in range(3)]
    assert rng_after == np.random.get_state()[1][:8].tolist(), "one permutation of the KEPT count per epoch"
    flat = {k: getattr(buf, k).reshape(n, -1) for k in ("advantages", "returns", "values", "log_probs", "actions",
                                                        "action_masks")}
    for ep, idx in zip(served, want):
        assert len(ep) == sel.rows.size // 16 and all(int(s.returns.shape[0]) == 16 for s in ep)
        assert sorted(idx.tolist()) == sel.rows.tolist()
        got = {"advantages": np.concatenate([s.advantages.numpy() for s in ep]),
               "returns": np.concatenate([s.returns.numpy() for s in ep]),
               "values": np.concatenate([s.old_values.numpy() for s in ep]),
               "log_probs": np.concatenate([s.old_log_prob.numpy() for s in ep]),
               "actions": np.concatenate([s.actions.numpy().reshape(-1) for s in ep]),
               "action_masks": np.concatenate([s.action_masks.numpy() for s in ep])}
        for k, v in got.items():
            assert np.array_equal(v.reshape(len(idx), -1), flat[k][idx]), f"{k}: a served row is not its stored row"
        for key, arr in buf.observations.items():
            rows = np.concatenate([s.observations[key].numpy() for s in ep])
            assert np.array_equal(rows.reshape(len(idx), -1), arr.reshape(n, -1)[idx]), f"obs {key} misaligned"
    buf.reset()
    assert buf.row_subset is None, "reset() must drop the selection"


def test_the_fit_checks_fixture_buffer_starts_without_a_selection():
    from agents.training import update_fit as UF

    model = _golden()
    model.rollout_buffer.row_subset = np.arange(16, dtype=np.int64)
    out, _src = UF.fixture_buffer(model)
    assert out.row_subset is None


# ------------------------------------------------------------------------------------------ a real update
class _Spy:
    """Records what the buffer serves and what R1 receives during one `train()`."""

    def __init__(self, model, monkeypatch):
        self.inds, self.calls, self.steps, self._obs = [], [], 0, []
        orig_get = RolloutBuffer._get_samples

        def get_samples(buf, batch_inds, env=None):
            self.inds.append(np.array(batch_inds, copy=True))
            return orig_get(buf, batch_inds, env)
        monkeypatch.setattr(RolloutBuffer, "_get_samples", get_samples)
        region = model._micro_region

        def micro_region(retained_graph=False):
            fn = region(retained_graph)

            def call(*args):
                out = fn(*args)
                # the update's own call of a micro-batch comes first; a gradient probe re-runs R1 on the same rows
                if not any(args[1] is seen for seen in self._obs):
                    self._obs.append(args[1])
                    self.calls.append({"adv": args[6].detach().clone(), "returns": args[7].detach().clone(),
                                       "old_logp": args[4].detach().clone(), "static": args[8],
                                       "kl": float(out.metrics["approx_kl/"][0]),
                                       "clip": float(out.metrics["clip_fractions/"][0])})
                return out
            return call
        monkeypatch.setattr(model, "_micro_region", micro_region)
        opt_step = model.policy.optimizer.step

        def step(*a, **k):
            self.steps += 1
            return opt_step(*a, **k)
        monkeypatch.setattr(model.policy.optimizer, "step", step)


def _filtered_update(monkeypatch, fraction=0.5, accum=1):
    from agents.training import learner_golden as LG

    model = _golden()
    model.adv_filter_fraction = fraction
    model.grad_accum_steps = accum
    buf = model.rollout_buffer
    n = buf.buffer_size * buf.n_envs
    before = {k: getattr(buf, k).copy() for k in ("advantages", "returns", "values", "log_probs", "actions",
                                                  "action_masks")}
    before["win_target"] = buf.observations["win_target"].copy()
    raw = AF.flat(buf, buf.advantages).reshape(-1).copy()
    want = AF.select(raw, model.batch_size, fraction)
    spy = _Spy(model, monkeypatch)
    n_updates = model._n_updates
    np.random.seed(LG.UPDATE_SEED)
    torch.manual_seed(LG.UPDATE_SEED)
    model.train()
    return model, spy, before, raw, want, n, n_updates


def test_a_filtered_update_trains_the_kept_rows_only_and_hands_r1_undistorted_inputs(monkeypatch):
    model, spy, before, raw, want, n, n_updates = _filtered_update(monkeypatch, fraction=0.5, accum=1)
    buf = model.rollout_buffer
    b, kept = model.batch_size, want.rows.size
    assert kept == 32 and len(spy.inds) == len(spy.calls) == model.n_epochs * kept // b
    per_epoch = kept // b
    for e in range(model.n_epochs):
        rows = np.concatenate(spy.inds[e * per_epoch:(e + 1) * per_epoch])
        assert sorted(rows.tolist()) == want.rows.tolist(), "an epoch did not serve exactly the kept rows once"
    flat_ret = before["returns"].swapaxes(0, 1).reshape(n)
    flat_lp = before["log_probs"].swapaxes(0, 1).reshape(n)
    for inds, call in zip(spy.inds, spy.calls):
        assert call["static"].normalize_advantage is False, "R1 must not normalise a micro-batch of kept rows again"
        assert int(call["adv"].shape[0]) == b
        z = (torch.as_tensor(raw[inds]) - want.mean) / (want.std + AF.EPS)
        assert torch.equal(call["adv"], z.to(call["adv"].dtype)), "R1's advantage is not the rollout-normalised one"
        assert np.array_equal(call["returns"].numpy(), flat_ret[inds]), "the VALUE TARGETS of the kept rows moved"
        assert np.array_equal(call["old_logp"].numpy(), flat_lp[inds]), "the behaviour log-probs moved"
    # the kept rows are the heavy ones: their mean |z| is above the rollout's
    z_all = np.abs((raw - want.mean) / (want.std + AF.EPS))
    assert z_all[want.rows].mean() > z_all.mean()

    # the buffer is exactly as collected, and the selection is released
    for k, v in before.items():
        now = buf.observations[k] if k == "win_target" else getattr(buf, k)
        assert np.array_equal(np.asarray(now).reshape(-1), v.swapaxes(0, 1).reshape(-1) if v.ndim >= 2
                              else v.reshape(-1)), f"train() changed the buffer's {k}"
    assert buf.row_subset is None

    # KL and clip fraction: means over the micro-batches TRAINED (16 rows each), in the logger's own arithmetic
    log = model.logger.name_to_value
    last = [np.float32(c["kl"]) for c in spy.calls[-per_epoch:]]
    assert log["train/approx_kl"] == pytest.approx(float(np.mean(last)), rel=1e-6)
    assert log["train/clip_fraction"] == pytest.approx(float(np.mean([c["clip"] for c in spy.calls])), rel=1e-6)
    for e in range(model.n_epochs):
        chunk = spy.calls[e * per_epoch:(e + 1) * per_epoch]
        assert log[f"train/approx_kl_epoch_{e}"] == pytest.approx(float(np.mean([np.float32(c["kl"]) for c in chunk])),
                                                                 rel=1e-6)
    assert np.isfinite(log["train/approx_kl"]) and log["train/approx_kl"] > 0.0
    # THE KL->LR CONTROLLER folds `train/approx_kl` into its EMA. Under the filter that tag is the last pass's mean
    # over the rows trained (asserted above), and the controller takes it unchanged: no dilution by dropped rows
    # (which would read half of it at K = 0.5 and RAISE the rate), no missing reading.
    from unittest.mock import MagicMock

    from agents.training.adaptive_lr_callback import TwoPhaseLRCallback
    cb = TwoPhaseLRCallback(initial_lr=3e-4, total_steps=100, anneal_start_steps=90, anneal_min_lr=1e-6,
                            ema_alpha=0.2, cooldown_rollouts=0, verbose=0)
    cb.model = MagicMock()
    cb.model.logger.name_to_value = {"train/approx_kl": log["train/approx_kl"]}
    cb._current_lr = 3e-4
    cb._adapt_lr_from_kl()
    assert cb._kl_ema == log["train/approx_kl"]

    # statistics that describe the ROLLOUT stay over every row
    from stable_baselines3.common.utils import explained_variance

    from agents.training.instrumented_ppo.signal_metrics import advantage_density_metrics
    assert log["train/explained_variance"] == pytest.approx(
        float(explained_variance(buf.values.flatten(), buf.returns.flatten())), rel=1e-6)
    assert log["signal/adv_raw_std"] == pytest.approx(advantage_density_metrics(raw)["adv_raw_std"], rel=1e-6)

    # the filter's own tags
    assert log["adv_filter/kept_fraction"] == 0.5 and log["adv_filter/kept_rows"] == 32.0
    assert log["adv_filter/abs_adv_threshold"] == pytest.approx(want.threshold)
    assert log["adv_filter/kept_abs_adv_mean"] > log["adv_filter/all_abs_adv_mean"]
    flat_r = before["returns"].swapaxes(0, 1).reshape(n).astype(np.float64)
    assert log["adv_filter/return_mean_kept_minus_all"] == pytest.approx(flat_r[want.rows].mean() - flat_r.mean())

    # steps and counters: the dose block's arithmetic is what train() did
    block = dose.dose_block(model)
    assert spy.steps == model.n_epochs * block["optimizer_steps_per_epoch"] == model.n_epochs * 2
    assert block["adv_filter_fraction"] == 0.5 and block["trained_rows_per_update"] == 32
    assert block["updates_per_env_step"] == pytest.approx(model.n_epochs * 2 / n)
    assert model._n_updates == n_updates + model.n_epochs


def test_off_runs_nothing_of_the_filter_and_hands_r1_the_buffers_own_advantages(golden_model, monkeypatch):
    """At 1.0 (the default) no part of the filter runs: no selection, no subset, R1 normalises per micro-batch and
    receives the buffer's own advantage tensor, and the dose block is the unfiltered one. That the update's BYTES
    are today's is `learner_golden_test.py`'s claim on this same default path (it builds this learner and trains
    it); this test does not repeat that update."""
    model = golden_model
    assert model.adv_filter_fraction == 1.0 and not AF.on(model)

    def boom(*_a, **_k):
        raise AssertionError("the selection ran with the filter off")
    monkeypatch.setattr(AF, "select", boom)
    assert AF.prepare(model) is None and model.rollout_buffer.row_subset is None
    AF.release(model)
    assert not hasattr(model, "_adv_filter_selection")
    assert model._micro_static(model._resolve_fold_flags()).normalize_advantage is True
    sample = SimpleNamespace(advantages=torch.arange(4.0), is_weights=None)
    assert model._micro_advantages(sample) is sample.advantages
    assert not any(k.startswith("adv_filter/") for k in model.logger.name_to_value)
    block = dose.dose_block(model)
    assert "adv_filter_fraction" not in block and "trained_rows_per_update" not in block


# ------------------------------------------------------------------------------------------ the compile gate
def test_the_gate_judges_a_filtered_r1_on_the_function_the_unfiltered_r1_computes():
    """A filtered run declares R1 with its own normalisation OFF and hands it normalised advantages. On the gate's
    fixture rows that pair must be the unfiltered R1 (normalisation ON, raw advantages): same loss, same
    gradient, to fp32 rounding. A mismatch here is a gate that passes a different function from the one trained."""
    from agents.model import compile_regions as CR
    from agents.training import learner_golden as LG
    from agents.training.instrumented_ppo.micro_step import micro_step

    model = LG.build_learner(trunk_precision="fp32")
    b = CR.r1_batch(model, int(model.batch_size))
    off_args = CR._r1_args(model, b)
    assert off_args[8].normalize_advantage is True and off_args[6] is b.advantages
    model.adv_filter_fraction = 0.5
    on_args = CR._r1_args(model, b)
    assert on_args[8].normalize_advantage is False
    assert on_args[8]._replace(normalize_advantage=True) == off_args[8], "the filter moved another static"
    want = (b.advantages - b.advantages.mean()) / (b.advantages.std() + 1e-8)
    assert torch.allclose(on_args[6], want, rtol=1e-5, atol=1e-6)

    def loss_and_grad(args):
        model.policy.optimizer.zero_grad(set_to_none=True)
        out = micro_step(*args)
        out.loss.backward()
        g = torch.cat([p.grad.reshape(-1) for p in model.policy.parameters() if p.grad is not None])
        return float(out.loss.detach()), g.clone()
    l_off, g_off = loss_and_grad(off_args)
    l_on, g_on = loss_and_grad(on_args)
    assert l_on == pytest.approx(l_off, rel=1e-5, abs=1e-6)
    assert float((g_on - g_off).norm() / g_off.norm()) < 1e-4


# ------------------------------------------------------------------------------------------ the refusals
def test_prepare_refuses_the_overlaps_weights_and_a_shape_nobody_declared():
    model = _golden()
    model.adv_filter_fraction = 0.5
    model.grad_accum_steps = 3                         # 32 kept rows = 2 micro-batches < one group of 3
    with pytest.raises(AF.AdvFilterError, match="accumulation group"):
        AF.prepare(model)
    assert model.rollout_buffer.row_subset is None
    model.grad_accum_steps = 1
    model.rollout_buffer.is_weights = np.ones_like(model.rollout_buffer.advantages)
    with pytest.raises(AF.AdvFilterError, match="--overlap-collect"):
        AF.prepare(model)
    assert model.rollout_buffer.row_subset is None


def test_a_filtered_micro_batch_without_a_selection_is_an_error_never_an_unnormalised_update():
    model = _golden()
    model.adv_filter_fraction = 0.5
    sample = next(iter(model.rollout_buffer.get(16)))
    with pytest.raises(AF.AdvFilterError, match="no selection"):
        model._micro_advantages(sample)


def test_the_trainer_flag_is_off_by_default_and_refuses_a_fraction_out_of_range():
    from main.train.parser import build_parser

    p = build_parser()
    assert p.get_default("adv_filter_fraction") == 1.0
    assert p.parse_args(["--adv-filter-fraction", "0.25"]).adv_filter_fraction == 0.25
    for bad in ("0", "1.5", "-0.25", "quarter"):
        with pytest.raises(SystemExit):
            p.parse_args(["--adv-filter-fraction", bad])
