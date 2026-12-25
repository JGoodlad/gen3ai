"""THE ANNEALED ANCHOR (`--magnet-anneal-steps`, `gen3_magnet_anneal_v1`; `agents.training.magnet`): GROW-1's hand-over
from a distilled checkpoint to PPO. On the K9 learner and its committed buffer, fp32 trunk, and on the magnet's state.

* the weight is ``max(0, 1 − age / N)``, hand values, exactly 1.0 at age 0 and exactly 0.0 from age N on; an annealed
  anchor is never due for a refresh;
* **the phase changes at the right step**: a process that starts at age N − 1 holds an ACTIVE anchor, one that starts
  at age N holds an EXPIRED one (no slot, no column, no R1 coefficient), and the expired anchor is still the run's
  saved state, so a resume or a fork of that checkpoint does not re-anchor;
* **the fold**: `train()` applies the weight on R1's own magnet term in the eager tail; the update at weight w is the
  update of a constant coefficient β · w (and is not the update at β), and ``train/magnet_coef`` records β · w;
* **weight 0 is plain PPO, bit for bit**: the process that crossed the end (slot, column, the term folded at 0) makes
  the update the process that started after it makes (no magnet at all), which is the recorded fp32 golden;
* the refusals, and the flag's class (a RECORDED run flag: a restart and a fork restore it);
* **with the advantage filter** (`--adv-filter-fraction`): the anchor's term is taken over the KEPT rows (its column
  rides the rows), at the anneal's weight.
"""
from __future__ import annotations

from types import SimpleNamespace
from typing import Any, List

import numpy as np
import pytest
import torch as th

from agents.training import learner_golden as LG
from agents.training import magnet as M
from main.train.parser import build_parser

N = 1000
BETA = 1.0


# ----------------------------------------------------------------------------------------------- the state
class _Policy(th.nn.Module):
    def __init__(self, seed: int = 0) -> None:
        super().__init__()
        th.manual_seed(seed)
        self.lin = th.nn.Linear(4, 3)


def _model(*, coef: float = BETA, anneal: int = N, steps: int = 0) -> Any:
    return SimpleNamespace(policy=_Policy(), magnet_kl_coef=coef, magnet_refresh_steps=10, magnet_anneal_steps=anneal,
                           num_timesteps=steps, ent_coef=0.0)


def _attach(model: Any, **kw: Any) -> List[str]:
    said: List[str] = []
    M.attach(model, model_path=kw.get("model_path"), same_run=kw.get("same_run", False),
             saved_coef=kw.get("saved_coef", 0.0), say=said.append)
    return said


def test_the_weight_is_linear_in_the_age_exactly_one_at_zero_and_exactly_zero_from_N_on():
    mag = M.Magnet(_Policy(), step=5000, refresh_steps=10, origin="t", anneal_steps=N)
    got = [mag.weight(5000 + age) for age in (0, 1, 250, 500, 999, 1000, 1001, 10 ** 9)]
    assert got == [1.0, 1.0 - 1 / 1000, 0.75, 0.5, 1.0 - 999 / 1000, 0.0, 0.0, 0.0]
    assert [mag.expired(5000 + age) for age in (0, 999, 1000, 1001)] == [False, False, True, True]


def test_no_anneal_is_weight_one_forever_and_the_trailing_magnet_still_refreshes():
    mag = M.Magnet(_Policy(), step=0, refresh_steps=10, origin="t")
    assert mag.anneal_steps == 0 and [mag.weight(s) for s in (0, 10, 10 ** 9)] == [1.0, 1.0, 1.0]
    assert not mag.expired(10 ** 9) and mag.due(10) and not mag.due(9)


def test_an_annealed_anchor_is_static_it_is_never_due_for_a_refresh():
    """Fails on revert: with the cadence rule alone the anchor would become the current weights at age 10 and the
    'anchor to the distilled checkpoint' would follow the policy."""
    mag = M.Magnet(_Policy(), step=0, refresh_steps=10, origin="t", anneal_steps=N)
    assert not any(mag.due(s) for s in (10, 11, 999, 1000, 10 ** 9))
    model = _model()
    model._magnet = mag
    loads: List[Any] = []
    svc = SimpleNamespace(load=lambda *a: loads.append(a))
    model.num_timesteps = 500
    assert M.refresh_if_due(svc, 3, model) is False and loads == [] and mag.step == 0 and mag.refreshes == 0


def test_the_phase_changes_at_the_right_step_active_at_age_N_minus_one_expired_at_age_N(tmp_path):
    """The run's anchor was set at step 5000. A process that starts at 5999 (age N − 1) has the term at weight 1/N; a
    process that starts at 6000 (age N) has no term: no T2 slot (`is_active`), R1's coefficient 0
    (`effective_coef`). The anchor is still held and still saved, so the next resume or fork reads the same answer."""
    src = _model(steps=5000)
    _attach(src)
    side = M.sidecar_path(str(tmp_path / "checkpoint_5999_steps.zip"))
    src._magnet.save(side)

    def start(at: int) -> Any:
        m = _model(steps=at)
        said = _attach(m, model_path=str(tmp_path / "checkpoint_5999_steps.zip"), same_run=True, saved_coef=BETA)
        return m, said

    live, said = start(5999)
    assert live._magnet.step == 5000 and live._magnet.active and M.is_active(live)
    assert M.effective_coef(live) == BETA and M.anneal_weight(live) == 1.0 - 999 / 1000
    assert "STATIC" in said[-1]

    done, said = start(6000)
    assert done._magnet is not None and done._magnet.step == 5000 and not done._magnet.active
    assert not M.is_active(done) and M.effective_coef(done) == 0.0 and M.anneal_weight(done) == 1.0
    assert "past its anneal" in said[-1] and "plain PPO" in said[-1]
    # ... and it is still the run's state: the commit writes it, and what it writes re-reads as the same anchor
    again = M.save_sidecar(done, str(tmp_path / "checkpoint_7000_steps.zip"))
    assert again is not None
    fork = _model(steps=7000)
    _attach(fork, model_path=str(tmp_path / "checkpoint_7000_steps.zip"), same_run=False)
    assert fork._magnet.step == 5000 and not fork._magnet.active            # a fork of it does NOT re-anchor


def test_a_fork_of_a_file_without_a_sidecar_anchors_at_the_loaded_weights_at_full_weight():
    """GROW-1's stage B: the distilled run had no magnet, so its final has no sidecar; the fork's anchor is the loaded
    weights at the loaded step, and the anneal starts at weight 1."""
    fork = _model(steps=20_000_000)
    said = _attach(fork, model_path="/nowhere/final_model.zip", same_run=False)
    mag = fork._magnet
    assert mag.step == 20_000_000 and mag.equals(fork.policy) and mag.active
    assert M.anneal_weight(fork) == 1.0 and "the loaded weights of /nowhere/final_model.zip" in said[-1]
    fork.num_timesteps = 20_000_000 + N // 4
    assert M.anneal_weight(fork) == 0.75


def test_an_anneal_with_no_anchor_and_a_negative_anneal_are_refused():
    from main.exit_codes import TrainExitCode, exit_code_for
    with pytest.raises(M.MagnetError, match="no anchor to anneal") as e:
        _attach(_model(coef=0.0))
    assert exit_code_for(e.value) == int(TrainExitCode.FATAL_CONFIG)
    with pytest.raises(M.MagnetError, match="must be >= 0"):
        _attach(_model(anneal=-1))
    with pytest.raises(M.MagnetError, match="must be >= 0"):
        M.Magnet(_Policy(), step=0, refresh_steps=10, origin="t", anneal_steps=-5)


def test_off_is_off_no_magnet_object_and_the_declared_coefficient_reads_as_it_always_did():
    off = _model(coef=0.0, anneal=0)
    _attach(off)
    assert off._magnet is None and not M.is_active(off) and M.effective_coef(off) == 0.0 and M.anneal_weight(off) == 1.0
    bare = SimpleNamespace(magnet_kl_coef=0.05)              # a hand-built learner with a column and no magnet object
    assert M.effective_coef(bare) == 0.05 and M.anneal_weight(bare) == 1.0


# ----------------------------------------------------------------------------------------------- the flag
def test_the_flag_is_off_by_default_and_a_recorded_run_flag():
    from main.train import launch_flags as LF
    p = build_parser()
    assert p.get_default("magnet_anneal_steps") == 0
    assert p.parse_args(["--magnet-anneal-steps", "10000000"]).magnet_anneal_steps == 10_000_000
    assert "magnet_anneal_steps" in LF.RECORDED_DESTS and "magnet_anneal_steps" not in LF.RESTART_ONLY_DESTS


def test_the_anneal_without_the_coefficient_is_a_launch_time_refusal():
    from main.train.combination_checks import COMBINATION_CHECKS as CHECKS
    by = {c.name: c for c in CHECKS}
    chk = by["magnet_anneal_needs_magnet_kl"]
    assert chk.exit_style == "fatal_config"
    assert chk.predicate(SimpleNamespace(magnet_anneal_steps=10, magnet_kl_coef=0.0))
    assert chk.predicate(SimpleNamespace(magnet_anneal_steps=10, magnet_kl_coef=None))
    assert not chk.predicate(SimpleNamespace(magnet_anneal_steps=10, magnet_kl_coef=1.0))
    assert not chk.predicate(SimpleNamespace(magnet_anneal_steps=0, magnet_kl_coef=0.0))


# ----------------------------------------------------------------------------------------------- the learner
def _uniform_column(rb: Any) -> np.ndarray:
    return M.masked_uniform_logp(th.as_tensor(rb.action_masks)).numpy().astype(np.float32)


_UPDATES: dict = {}


def _update(*, coef: float, anneal: int = 0, age: int = 0, column: bool = True) -> Any:
    """One whole `train()` of the K9 fp32 learner on its committed buffer with the magnet as declared: the anchor set
    ``age`` env steps before the update. Returns ``(fingerprint, learner)``; each distinct update is run once per
    session (the tests only read what it returns)."""
    key = (float(coef), int(anneal), int(age), bool(column))
    if key not in _UPDATES:
        _UPDATES[key] = _run_update(coef=coef, anneal=anneal, age=age, column=column)
    return _UPDATES[key]


def _light(model: Any) -> Any:
    """Skip the optional telemetry probes of `train()` (the gradient balance, the rank probe, the per-term noise
    sampler: most of a 64-row update's wall time). The update's bytes do not move: learning is bit-identical with
    the diagnostics on and off (`diagnostics_cadence.py`'s guarantee, pinned by `diagnostics_cadence_test.py`), and
    the weight-zero test below reproduces the recorded golden this way."""
    model.diagnostics_every = 1000
    model._diagnostics_ran_in_process = True
    model.rank_probe_every_update = False
    model.noise_terms_every_update = False
    model.num_timesteps = int(model.n_steps) * int(model.n_envs)        # rollout index 1: not a cadence update
    return model


def _run_update(*, coef: float, anneal: int, age: int, column: bool) -> Any:
    model = _light(LG.build_learner(trunk_precision="fp32"))
    model.magnet_kl_coef, model.magnet_anneal_steps = float(coef), int(anneal)
    step = int(getattr(model, "num_timesteps", 0) or 0)
    if coef > 0.0:
        model._magnet = M.Magnet(model.policy, step=step - int(age), refresh_steps=10 ** 9, origin="test",
                                 anneal_steps=anneal)
    rb = model.rollout_buffer

    def plant() -> None:
        if column:
            rb.magnet_logp = _uniform_column(rb)
    return LG.compute(model, before_train=plant), model


def _flat(model: Any) -> th.Tensor:
    return th.cat([p.detach().reshape(-1).double() for p in model.policy.parameters()])


def test_at_age_zero_nothing_is_folded_the_update_is_the_declared_coefficients_bit_for_bit():
    fp_full, _ = _update(coef=BETA)
    fp_0, m0 = _update(coef=BETA, anneal=N, age=0)
    assert fp_0["post_params_sha256"] == fp_full["post_params_sha256"]
    assert m0.logger.name_to_value[M.TAG_COEF] == BETA


def test_the_update_at_weight_w_is_the_update_of_a_constant_coefficient_beta_times_w_and_not_of_beta():
    """β = 1, N = 1000, age 750: w = 0.25. Fails on revert (no tail fold: the annealed update IS the β = 1 update), on
    a fold with the wrong sign or scale, and on a weight read from anything but the anchor's age."""
    fp_full, full = _update(coef=BETA)                                 # the declared β, no anneal
    fp_w, annealed = _update(coef=BETA, anneal=N, age=750)             # w = 0.25, folded in the tail
    fp_c, const = _update(coef=BETA * 0.25)                            # a constant coefficient of 0.25, no anneal
    assert fp_full["init_params_sha256"] == fp_w["init_params_sha256"] == fp_c["init_params_sha256"]
    a, c, f = _flat(annealed), _flat(const), _flat(full)
    moved = float((a - f).norm())                 # the anneal changed the update ...
    same = float((a - c).norm())                  # ... into the constant-coefficient one, to float rounding
    assert moved > 1e-4, moved
    assert same < 1e-3 * moved, (same, moved)
    assert annealed.logger.name_to_value[M.TAG_COEF] == pytest.approx(0.25, abs=1e-12)
    assert M.TAG_COEF not in full.logger.name_to_value                 # no anneal declared: no tag
    assert np.isfinite(annealed.logger.name_to_value[M.TAG_KL])        # the KL meter is the term's, before any weight


def test_weight_zero_is_plain_PPO_bit_for_bit_the_crossing_process_and_the_next_one_make_the_same_update():
    """RESUME EQUALITY across the end of the anneal. The process that crossed age N still holds the slot and the
    column and folds R1's term at weight 0; the process that starts after it holds an expired anchor and no term at
    all. Both make the update a learner with no magnet makes: the recorded fp32 golden's bytes."""
    recorded = LG.entry_fp32()
    fp_cross, crossing = _update(coef=BETA, anneal=N, age=N)           # in-process: active, w = 0
    assert crossing._magnet.active and M.anneal_weight(crossing) == 0.0
    assert crossing.logger.name_to_value[M.TAG_COEF] == 0.0
    assert fp_cross["init_params_sha256"] == recorded["init_params_sha256"]
    assert fp_cross["post_params_sha256"] == recorded["post_params_sha256"]

    model = _light(LG.build_learner(trunk_precision="fp32"))           # the next process: `attach` finds it expired
    model.magnet_kl_coef, model.magnet_anneal_steps = BETA, N
    now = int(model.num_timesteps)
    model._magnet = M.Magnet(model.policy, step=now - N, refresh_steps=10 ** 9, origin="test", anneal_steps=N)
    model._magnet.active = not model._magnet.expired(now)
    assert not M.is_active(model)
    fp_next = LG.compute(model)                                        # no column in the buffer: none is needed
    assert LG.diff(recorded, fp_next) == []
    assert M.TAG_KL not in model.logger.name_to_value and M.TAG_COEF not in model.logger.name_to_value


def test_the_fit_checks_fill_input_follows_the_term_not_the_declared_coefficient():
    """An expired anchor declares no T2 slot, so the startup dry update must not ask for its column."""
    from agents.training import update_fit as UF
    live = SimpleNamespace(magnet_kl_coef=BETA, _magnet=SimpleNamespace(active=True))
    dead = SimpleNamespace(magnet_kl_coef=BETA, _magnet=SimpleNamespace(active=False))
    assert UF._magnet_on(live) and not UF._magnet_on(dead)
    assert not UF._magnet_on(SimpleNamespace(magnet_kl_coef=0.0))


def test_with_the_advantage_filter_the_anchors_term_is_taken_over_the_kept_rows(monkeypatch):
    """The two levers compose by construction: the filter chooses the rows `get()` serves, and the anchor's column is
    gathered with them, so every anchor row R1 scores is a KEPT row, each kept row once per pass, at weight β · w.
    The column here codes each row's own flat index, so a misaligned or unfiltered gather shows."""
    from agents.training.instrumented_ppo import adv_filter as AF
    from agents.training.instrumented_ppo import micro_step as MS

    model = _light(LG.build_learner(trunk_precision="fp32"))
    model.magnet_kl_coef, model.magnet_anneal_steps = BETA, N
    model.adv_filter_fraction, model.grad_accum_steps = 0.5, 1
    model._magnet = M.Magnet(model.policy, step=int(model.num_timesteps) - 750, refresh_steps=10 ** 9, origin="test",
                             anneal_steps=N)
    rb = model.rollout_buffer
    seen: list = []
    real = MS.reverse_kl_rows

    def spy(logp, masks_bool, magnet_logp):
        seen.append(magnet_logp.detach().clone())
        return real(logp, masks_bool, magnet_logp)
    monkeypatch.setattr(MS, "reverse_kl_rows", spy)
    kept: dict = {}

    def plant() -> None:
        n_steps, n_envs = rb.buffer_size, rb.n_envs
        code = (np.arange(n_envs)[None, :] * n_steps + np.arange(n_steps)[:, None]).astype(np.float32)   # env-major
        assert AF.flat(rb, code).reshape(-1).tolist() == list(range(n_steps * n_envs))
        rb.magnet_logp = (-(code[..., None] + 1.0) * np.ones((1, 1, rb.mask_dims), dtype=np.float32)).astype(np.float32)
        raw = AF.flat(rb, rb.advantages).reshape(-1).copy()
        kept["rows"] = set(int(i) for i in AF.select(raw, model.batch_size, 0.5).rows)
    LG.compute(model, before_train=plant)
    assert kept["rows"] and len(kept["rows"]) == (rb.buffer_size * rb.n_envs) // 2
    # the update's own micro-batches (a gradient probe re-runs R1 on rows already served: a subset of these)
    served = [int(round(-float(v) - 1.0)) for batch in seen for v in batch[:, 0]]
    assert set(served) == kept["rows"], (sorted(set(served) - kept["rows"])[:5], len(set(served)))
    assert len(served) >= model.n_epochs * len(kept["rows"])            # every kept row in every pass
    assert model.logger.name_to_value[M.TAG_COEF] == pytest.approx(0.25, abs=1e-12)
    assert np.isfinite(model.logger.name_to_value[M.TAG_KL])
