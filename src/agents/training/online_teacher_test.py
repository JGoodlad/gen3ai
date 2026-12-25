"""THE ONLINE TEACHER (`gen3_online_teacher_v1`, GROW-1 stage A; `agents.training.online_teacher`): the two loss
terms, the fold in `train()`'s eager tail, the teacher's load and its refusals, the records, the stop measure.

On hand-built rows, on the K9 learner with its committed buffer (fp32 trunk), and on fresh checkpoints in ``tmp_path``.
Each test fails on a revert of the thing it names.
"""
from __future__ import annotations

import json
import math
from types import SimpleNamespace
from typing import Any, Dict, List, Tuple

import numpy as np
import pytest
import torch as th

from agents.model import compile_regions as cr
from agents.training import learner_golden as LG
from agents.training import online_teacher as OT
from agents.training.instrumented_ppo.micro_step import micro_step
from main.train.parser import build_parser

BATCH = 16


# ----------------------------------------------------------------------------------------------- the two terms
def _logp(logits: List[List[float]], mask: List[List[int]]) -> Tuple[th.Tensor, th.Tensor]:
    """Masked, normalised log-probabilities the way the policy makes them: an illegal logit pushed to about −1e8."""
    z = th.tensor(logits, dtype=th.float64)
    m = th.tensor(mask, dtype=th.bool)
    z = th.where(m, z, th.full_like(z, -1e8))
    return (z - th.logsumexp(z, -1, keepdim=True)), m


def _column(probs: List[List[float]], mask: th.Tensor, junk: float = 0.0) -> th.Tensor:
    """A teacher column: log p on legal entries, ``junk`` (0.0 by `fill_columns`' contract) on illegal ones."""
    p = th.tensor(probs, dtype=th.float64)
    return th.where(mask, th.log(p.clamp(min=1e-300)), th.full_like(p, junk))


def test_the_policy_term_is_the_hand_computed_forward_KL_over_the_LEGAL_actions():
    """Row 0: three legal actions, student uniform (logits 0), teacher (0.5, 0.25, 0.25):
    KL = 0.5 ln(0.5 · 3) + 2 · 0.25 ln(0.25 · 3) = 0.5 ln 1.5 + 0.5 ln 0.75. Row 1: two legal, student (0.8, 0.2),
    teacher (0.5, 0.5): KL = 0.5 ln(0.5 / 0.8) + 0.5 ln(0.5 / 0.2)."""
    logp, m = _logp([[0.0, 0.0, 0.0, 7.0], [math.log(0.8), 3.0, math.log(0.2), -2.0]],
                    [[1, 1, 1, 0], [1, 0, 1, 0]])
    col = _column([[0.5, 0.25, 0.25, 0.0], [0.5, 0.0, 0.5, 0.0]], m)
    kl = OT.forward_kl_rows(logp, m, col)
    want = [0.5 * math.log(1.5) + 0.5 * math.log(0.75), 0.5 * math.log(0.5 / 0.8) + 0.5 * math.log(0.5 / 0.2)]
    assert kl.tolist() == pytest.approx(want, abs=1e-12)
    assert want[0] > 1e-3 and want[1] > 1e-3


def test_the_direction_is_the_TEACHERs_expectation_not_the_students():
    """Teacher nearly one-hot, student uniform over two: forward KL = ln 2 − H(teacher) ≈ 0.637; the reverse
    direction (the anchor's) is ≈ 1.61. Fails if the two arguments are swapped."""
    logp, m = _logp([[0.0, 0.0]], [[1, 1]])
    t = [[0.99, 0.01]]
    col = _column(t, m)
    fwd = float(OT.forward_kl_rows(logp, m, col))
    h_t = -(0.99 * math.log(0.99) + 0.01 * math.log(0.01))
    assert fwd == pytest.approx(math.log(2) - h_t, abs=1e-12)
    from agents.training.magnet import reverse_kl_rows
    rev = float(reverse_kl_rows(logp, m, col))
    assert rev == pytest.approx(0.5 * math.log(0.5 / 0.99) + 0.5 * math.log(0.5 / 0.01), abs=1e-12)
    assert rev > 2 * fwd


def test_an_ILLEGAL_entry_contributes_nothing_to_the_value_or_the_gradient_whatever_it_holds():
    """The column may hold anything on an illegal action (T2 itself serves −inf there) and the student's illegal
    logit may be anything: the term and its gradient are those of the legal entries alone."""
    mask = [[1, 0, 1, 0, 1]]
    probs = [[0.2, 0.0, 0.3, 0.0, 0.5]]

    def run(illegal_logit: float, junk: float) -> Tuple[float, th.Tensor]:
        z = th.tensor([[0.3, illegal_logit, -0.4, illegal_logit, 1.1]], dtype=th.float64, requires_grad=True)
        m = th.tensor(mask, dtype=th.bool)
        zz = th.where(m, z, th.full_like(z, -1e8))
        logp = zz - th.logsumexp(zz, -1, keepdim=True)
        kl = OT.forward_kl_rows(logp, m, _column(probs, m, junk=junk)).sum()
        kl.backward()
        return float(kl.detach()), z.grad.clone()

    base, g0 = run(0.0, 0.0)
    for illegal_logit, junk in ((50.0, 0.0), (0.0, 123.0), (-7.0, float("-inf")), (3.0, float("inf"))):
        v, g = run(illegal_logit, junk)
        assert v == base and th.equal(g, g0), (illegal_logit, junk)
    assert th.isfinite(g0).all() and g0[0, 1] == 0.0 and g0[0, 3] == 0.0 and g0.abs().sum() > 1e-3
    # d KL / d z_a on a legal action is π_S(a) − π_T(a): the cross-entropy's gradient
    z = th.tensor([0.3, -0.4, 1.1], dtype=th.float64)
    want = th.softmax(z, -1) - th.tensor([0.2, 0.3, 0.5], dtype=th.float64)
    assert th.allclose(g0[0, [0, 2, 4]], want, atol=1e-12)


def test_the_KL_to_the_students_own_distribution_is_exactly_zero_with_a_zero_gradient():
    z = th.tensor([[0.3, -0.4, 1.1, 0.0]], dtype=th.float64, requires_grad=True)
    m = th.tensor([[1, 1, 1, 0]], dtype=th.bool)
    zz = th.where(m, z, th.full_like(z, -1e8))
    logp = zz - th.logsumexp(zz, -1, keepdim=True)
    own = th.where(m, logp.detach(), th.zeros_like(logp))
    kl = OT.forward_kl_rows(logp, m, own).sum()
    kl.backward()
    assert float(kl.detach()) == 0.0 and float(z.grad.abs().max()) < 1e-15


def test_the_value_term_is_the_hand_computed_cross_entropy_and_its_gradient_is_p_minus_the_teachers():
    """p = 0.5 (z = 0): BCE = ln 2 whatever the target. p = 0.75 (z = ln 3), target 0.25:
    BCE = −0.25 ln 0.75 − 0.75 ln 0.25. The excess over H(target) is the Bernoulli KL, 0 where p = target. Through
    the sigmoid the gradient with respect to the win LOGIT is p − target."""
    z = th.tensor([0.0, math.log(3.0), math.log(3.0)], dtype=th.float64, requires_grad=True)
    t = th.tensor([0.9, 0.25, 0.75], dtype=th.float64)
    bce = OT.value_bce_rows(th.sigmoid(z), t)
    want = [math.log(2.0), -0.25 * math.log(0.75) - 0.75 * math.log(0.25), -0.75 * math.log(0.75) - 0.25 * math.log(0.25)]
    assert bce.tolist() == pytest.approx(want, abs=1e-6)
    bce.sum().backward()
    assert z.grad.tolist() == pytest.approx([0.5 - 0.9, 0.75 - 0.25, 0.0], abs=1e-6)
    kl = OT.value_kl_rows(th.sigmoid(z.detach()), t)
    assert float(kl[2]) == pytest.approx(0.0, abs=1e-6) and float(kl[1]) == pytest.approx(
        0.25 * math.log(0.25 / 0.75) + 0.75 * math.log(0.75 / 0.25), abs=1e-6)
    # a certain teacher (0 or 1) has entropy 0, not NaN
    assert OT.bernoulli_entropy(th.tensor([0.0, 1.0, 0.5])).tolist() == pytest.approx([0.0, 0.0, math.log(2.0)])
    # a saturated student (p exactly 0 or 1 in fp32) gives a FINITE loss and gradient, never a NaN
    zs = th.tensor([60.0, -200.0], requires_grad=True)
    sat = OT.value_bce_rows(th.sigmoid(zs), th.tensor([0.3, 0.7]))
    sat.sum().backward()
    assert th.isfinite(sat).all() and th.isfinite(zs.grad).all() and float(sat.detach().min()) > 4.0


def test_agreement_counts_the_decided_rows_only_one_legal_action_and_a_teacher_tie_are_excluded():
    logp, m = _logp([[2.0, 0.0, 0.0], [0.0, 2.0, 0.0], [5.0, 0.0, 0.0], [0.0, 1.0, 0.0], [0.0, 3.0, 0.0]],
                    [[1, 1, 1], [1, 1, 1], [1, 0, 0], [1, 1, 0], [1, 1, 1]])
    col = _column([[0.6, 0.3, 0.1],      # decided, the student agrees
                   [0.6, 0.3, 0.1],      # decided, the student picks another action
                   [1.0, 0.0, 0.0],      # one legal action: not a decision
                   [0.5, 0.5, 0.0],      # the teacher's top two tie exactly: excluded, never passed by rounding
                   [0.2, 0.2 + 5e-5, 0.6 - 5e-5]], m)    # top-2 gap far above TIE_EPS: decided, disagrees
    agree, counted = OT.agreement_rows(logp.float(), m, col.float())
    assert counted.tolist() == [1.0, 1.0, 0.0, 0.0, 1.0]
    assert agree.tolist() == [1.0, 0.0, 0.0, 0.0, 0.0]
    near = _column([[0.5 + 1e-6, 0.5 - 1e-6, 0.0]], m[3:4])       # a gap of 4e-6 nats: inside TIE_EPS
    assert OT.agreement_rows(logp[3:4].float(), m[3:4], near.float())[1].tolist() == [0.0]


# ----------------------------------------------------------------------------------------------- the fold
@pytest.fixture(scope="module")
def pair():
    """The student (the K9 fp32 learner) and a TEACHER of the same surface with other weights (seeded noise on a
    copy), as an `OnlineTeacher`; plus the teacher's columns for the student's committed buffer, computed by the
    eager reference of what a T2 slot serves (`decision.policy_reference`)."""
    import copy

    from agents.inference.service.decision import policy_reference
    student = LG.build_learner(trunk_precision="fp32")
    LG.load_buffer_into(student)
    tpol = copy.deepcopy(student.policy)
    g = th.Generator().manual_seed(77)
    with th.no_grad():
        for p in tpol.parameters():
            p.add_(th.randn(p.shape, generator=g) * 3e-2)
    teacher = OT.OnlineTeacher(tpol, path="/nowhere/teacher.zip", sha256="ab" * 32, record={}, policy_coef=1.0,
                               value_coef=0.5)
    rb = student.rollout_buffer
    n = rb.buffer_size * rb.n_envs
    obs = th.as_tensor(rb.observations["observation"].reshape(n, -1))
    mask = th.as_tensor(rb.action_masks.reshape(n, -1) > 0)
    lp, v = policy_reference(tpol, obs, mask)
    logp = np.where(mask.numpy(), lp.numpy(), 0.0).astype(np.float32).reshape(rb.buffer_size, rb.n_envs, -1)
    value = v.numpy().astype(np.float32).reshape(rb.buffer_size, rb.n_envs)
    return SimpleNamespace(student=student, teacher=teacher, logp=logp, value=value)


def _micro(model: Any, pair: Any, *, old_shift: float = 0.0, slice_: int = 0):
    """One R1 micro-batch of the K9 rows and the matching slice of the teacher's columns, as `train()` hands them.
    ``old_shift`` is added to the rows' behaviour log-probabilities: PPO's ratio, and so its policy-gradient term
    and that term's gradient, move with it; nothing else of the loss reads them."""
    b = cr.r1_batch(model, BATCH, slice_)
    args = list(cr._r1_args(model, b))
    args[4] = args[4] + old_shift
    idx = b.fixture_rows
    tl = th.as_tensor(pair.logp.reshape(-1, pair.logp.shape[-1])[idx])
    tv = th.as_tensor(pair.value.reshape(-1)[idx])
    data = SimpleNamespace(observations=args[1], teacher_logp=tl, teacher_value=tv)
    return args, data


def _grad(model: Any, loss: th.Tensor) -> th.Tensor:
    model.policy.zero_grad(set_to_none=True)
    loss.backward()
    g = th.cat([(p.grad if p.grad is not None else th.zeros_like(p)).reshape(-1) for p in model.policy.parameters()])
    model.policy.zero_grad(set_to_none=True)
    return g.clone()


def _fold(model: Any, pair: Any, **kw: Any):
    model.policy.set_training_mode(True)
    args, data = _micro(model, pair, **kw)
    mo = micro_step(*args)
    out = OT.fold(pair.teacher, mo, data)
    return mo, out, data


def test_the_fold_is_the_two_teacher_terms_plus_the_auxiliaries_and_PPOs_terms_send_no_gradient(pair):
    """THE PHASE'S LOSS. The fold's gradient must not depend on PPO's ratio at all (the policy-gradient term is
    cancelled exactly), and it must equal the gradient of [R1 with the policy-gradient, entropy and outcome terms at
    coefficient 0] + the two teacher terms. Fails on revert of any one cancellation."""
    m = pair.student
    mo, out, data = _fold(m, pair)
    g = _grad(m, out.loss)
    # (1) shift the behaviour log-probs by 0.1 (a ratio of 0.905, inside the clip): R1's own gradient moves, the
    # fold's gradient does not move by one bit
    m.policy.set_training_mode(True)
    g_r1 = _grad(m, micro_step(*_micro(m, pair)[0]).loss)
    g_r1_shift = _grad(m, micro_step(*_micro(m, pair, old_shift=0.1)[0]).loss)
    assert float((g_r1 - g_r1_shift).norm()) > 1e-3 * float(g_r1.norm())
    _mo2, out2, _ = _fold(m, pair, old_shift=0.1)
    assert th.equal(_grad(m, out2.loss), g)
    # (2) the reference: R1 at zero PPO coefficients, plus the teacher terms built by hand from its outputs
    args, _ = _micro(m, pair)
    st0 = args[8]._replace(policy_grad_coef=0.0, ent_coef=0.0, vf_coef=0.0)
    m.policy.set_training_mode(True)
    ref = micro_step(*args[:8], st0)
    kl = OT.forward_kl_rows(ref.logp.float(), ref.masks_bool, data.teacher_logp).mean()
    bce = OT.value_bce_rows(ref.values, data.teacher_value).mean()
    g_ref = _grad(m, ref.loss + 1.0 * kl + 0.5 * bce)
    scale = float(g_ref.norm())
    assert scale > 1e-3 and float((g - g_ref).norm()) < 1e-5 * scale, (float((g - g_ref).norm()), scale)
    # (3) and it is NOT R1's own gradient: the phase changed the objective
    assert float((g - g_r1).norm()) > 1e-2 * scale
    # the two live terms are what K9(c) names
    assert set(out.terms) == {"teacher_policy", "teacher_value"}
    assert float(out.terms["teacher_policy"]) == pytest.approx(float(kl), rel=1e-6)
    assert float(out.terms["teacher_value"]) == pytest.approx(0.5 * float(bce), rel=1e-6)


def test_no_gradient_reaches_the_teacher_and_the_columns_carry_none(pair):
    m, t = pair.student, pair.teacher
    assert all(not p.requires_grad for p in t.policy.parameters()) and not t.policy.training
    before = [p.detach().clone() for p in t.policy.parameters()]
    _mo, out, data = _fold(m, pair)
    assert not data.teacher_logp.requires_grad and not data.teacher_value.requires_grad
    out.loss.backward()
    assert all(p.grad is None for p in t.policy.parameters())
    assert all(th.equal(a, b) for a, b in zip(before, t.policy.parameters()))
    m.policy.zero_grad(set_to_none=True)
    opt_params = {id(p) for group in m.policy.optimizer.param_groups for p in group["params"]}
    assert not opt_params & {id(p) for p in t.policy.parameters()}


def test_the_fold_refuses_a_buffer_without_columns_and_outputs_that_carry_no_gradient(pair):
    from main.exit_codes import TrainExitCode, exit_code_for
    m = pair.student
    m.policy.set_training_mode(True)
    args, data = _micro(m, pair)
    mo = micro_step(*args)
    with pytest.raises(OT.TeacherError, match="no teacher columns") as e:
        OT.fold(pair.teacher, mo, SimpleNamespace(observations=args[1], teacher_logp=None, teacher_value=None))
    assert exit_code_for(e.value) == int(TrainExitCode.FATAL_CONFIG)
    with pytest.raises(OT.TeacherError, match="carry no gradient"):
        OT.fold(pair.teacher, mo._replace(values=mo.values.detach()), data)   # a route that detached the critic
    with pytest.raises(OT.TeacherError, match="carry no gradient"):
        OT.fold(pair.teacher, mo._replace(logp=mo.logp.detach()), data)
    with pytest.raises(OT.TeacherError, match="stock sb3 policy"):
        OT.fold(pair.teacher, mo._replace(logp=None), data)
    m.policy.zero_grad(set_to_none=True)


def _light(model: Any) -> Any:
    """Skip the optional telemetry probes of `train()` (the gradient balance, the rank probe, the per-term noise
    sampler: most of a 64-row update's wall time). The update's bytes do not move: learning is bit-identical with
    the diagnostics on and off (`diagnostics_cadence.py`'s guarantee, pinned by `diagnostics_cadence_test.py`), and
    the OFF test below reproduces the recorded golden this way."""
    model.diagnostics_every = 1000
    model._diagnostics_ran_in_process = True
    model.rank_probe_every_update = False
    model.noise_terms_every_update = False
    model.num_timesteps = int(model.n_steps) * int(model.n_envs)        # rollout index 1: not a cadence update
    return model


def _train(pair: Any, *, on: bool, updates: int = 1, lr: float = 0.0) -> Tuple[Any, List[Dict[str, float]]]:
    """``updates`` whole `train()` calls of a fresh K9 fp32 learner on its committed buffer, the teacher on or off.
    Returns the learner and each update's recorded scalars."""
    model = _light(LG.build_learner(trunk_precision="fp32"))
    if lr:
        for group in model.policy.optimizer.param_groups:
            group["lr"] = lr
        model.lr_schedule = lambda _p: lr
    model._online_teacher = pair.teacher if on else None
    logs: List[Dict[str, float]] = []

    def plant() -> None:
        rb = model.rollout_buffer
        rb.teacher_logp, rb.teacher_value = pair.logp.copy(), pair.value.copy()
    for _ in range(updates):
        LG.compute(model, before_train=plant)
        logs.append(dict(model.logger.name_to_value))
    return model, logs


def test_OFF_one_whole_update_is_the_recorded_golden_even_with_the_columns_in_the_buffer(pair):
    """Today's runs are unchanged: with no teacher the update reproduces the K9 fp32 golden's bytes, columns planted
    in the buffer or not, and records no ``teacher/*`` scalar."""
    plain = _light(LG.build_learner(trunk_precision="fp32"))
    assert OT.active(plain) is None                                        # the default

    def plant() -> None:
        rb = plain.rollout_buffer
        rb.teacher_logp, rb.teacher_value = pair.logp.copy(), pair.value.copy()
    fp = LG.compute(plain, before_train=plant)
    assert LG.diff(LG.entry_fp32(), fp) == []
    assert not [k for k in plain.logger.name_to_value if k.startswith("teacher/")]


def test_ON_a_whole_update_records_the_meters_and_is_not_the_update_without_a_teacher(pair):
    """One whole `train()` with the teacher: every ``teacher/*`` meter of the update is recorded and finite (the
    held-out family is the FIRST pass), PPO's own scalars are still scored, and the learner that comes out is not the
    recorded golden's."""
    model, logs = _train(pair, on=True)
    first = logs[0]
    for tag in (OT.TAG_POLICY_KL, OT.TAG_VALUE_KL, OT.TAG_HELDOUT_KL, OT.TAG_HELDOUT_AGREE, OT.TAG_HELDOUT_ROWS,
                OT.TAG_VALUE_ABS_ERR):
        assert tag in first and np.isfinite(first[tag]), tag
    assert first[OT.TAG_HELDOUT_KL] > 1e-4 and 0.0 <= first[OT.TAG_HELDOUT_AGREE] <= 1.0
    assert first[OT.TAG_HELDOUT_ROWS] > 0
    # PPO's own scalars are still scored (the terms are computed, only their gradient is gone)
    assert np.isfinite(first["train/policy_gradient_loss"]) and np.isfinite(first["train/entropy_loss"])
    assert model.rollout_buffer.teacher_logp is not None             # train() reads the columns, never drops them
    assert LG.params_sha256(model) != LG.entry_fp32()["post_params_sha256"]


@pytest.mark.slow          # ship gate (2026-12-25): 13.4 s beside a live run (three updates), 48.7 s with the probes on
def test_ON_repeated_updates_drive_the_KL_down(pair):
    """Distillation works on the learner: over three updates on the same rows the first-pass KL falls and the
    critic closes on the teacher's win probability."""
    _model, logs = _train(pair, on=True, updates=3, lr=1e-3)
    first, last = logs[0], logs[-1]
    assert last[OT.TAG_HELDOUT_KL] < 0.7 * first[OT.TAG_HELDOUT_KL], (first[OT.TAG_HELDOUT_KL], last[OT.TAG_HELDOUT_KL])
    assert last[OT.TAG_VALUE_ABS_ERR] < first[OT.TAG_VALUE_ABS_ERR]


def test_the_update_is_a_function_of_its_inputs_the_same_learner_and_columns_give_the_same_bytes(pair):
    """Resume equality at the learner: nothing of the phase lives outside the learner, the buffer's columns and the
    teacher (a file). Two processes that hold the same three make the same update, bit for bit."""
    a, _ = _train(pair, on=True)
    b, _ = _train(pair, on=True)
    assert all(th.equal(p, q) for p, q in zip(a.policy.parameters(), b.policy.parameters()))


# ----------------------------------------------------------------------------------------------- the columns
def test_the_teacher_columns_ride_every_device_batch_mode_with_their_rows(pair):
    from agents.training.instrumented_ppo.device_batches import device_samples
    m = pair.student
    out: Dict[str, List[Any]] = {}
    for mode in ("host", "resident", "staged"):
        LG.load_buffer_into(m)
        rb = m.rollout_buffer
        rb.teacher_logp, rb.teacher_value = pair.logp.copy(), pair.value.copy()
        np.random.seed(5)
        with device_samples(rb, force=True, mode=mode):
            out[mode] = [(s.teacher_logp.clone(), s.teacher_value.clone(), s.action_masks.clone(), s.old_log_prob.clone())
                         for s in rb.get(BATCH)]
    assert len(out["host"]) == (rb.buffer_size * rb.n_envs) // BATCH
    for mode in ("resident", "staged"):
        for (a, b, c, d), (a2, b2, c2, d2) in zip(out["host"], out[mode]):
            assert th.equal(a, a2) and th.equal(b, b2) and th.equal(c, c2) and th.equal(d, d2)
    tl, tv, mask, _ = out["host"][0]
    assert tl.shape == mask.shape and tv.shape == (BATCH,) and tl.dtype == th.float32
    assert (tl[mask < 0.5] == 0.0).all()                      # the column's contract: 0.0 on illegal entries
    LG.load_buffer_into(m)
    assert m.rollout_buffer.teacher_logp is None and m.rollout_buffer.teacher_value is None       # reset drops them
    assert next(iter(m.rollout_buffer.get(BATCH))).teacher_logp is None


class _Ticket:
    def __init__(self, lp: np.ndarray, v: np.ndarray) -> None:
        self._out = (lp, v, None)

    def host(self) -> Tuple[np.ndarray, np.ndarray, None]:
        return self._out


class _Svc:
    """A T2 stand-in: uniform over the legal actions (−inf on illegal ones, as T2 serves), value = a function of
    the row's first observation cell."""

    def __init__(self, cap: int, value=lambda obs: 1.0 / (1.0 + np.exp(-obs[:, 0]))) -> None:
        self.spec = SimpleNamespace(max_rows_per_flush=cap)
        self.calls: List[Tuple[int, int]] = []
        self.value = value

    def submit(self, slot: int, obs: np.ndarray, mask: np.ndarray, _priority: Any) -> _Ticket:
        self.calls.append((int(slot), len(obs)))
        legal = mask.astype(bool)
        lp = np.where(legal, -np.log(legal.sum(-1, keepdims=True)), -np.inf).astype(np.float32)
        return _Ticket(lp, self.value(obs).astype(np.float32))

    def flush(self) -> None:
        return None


def _buffer(n_steps: int = 5, n_envs: int = 3, n_act: int = 4) -> Any:
    rng = np.random.default_rng(3)
    mask = (rng.random((n_steps, n_envs, n_act)) < 0.6).astype(np.float32)
    mask[..., 0] = 1.0
    return SimpleNamespace(buffer_size=n_steps, n_envs=n_envs, action_masks=mask,
                           observations={"observation": rng.normal(size=(n_steps, n_envs, 6)).astype(np.float32)})


def test_fill_columns_serves_every_row_through_the_teacher_slot_and_zeroes_illegal_entries():
    buf, svc = _buffer(), _Svc(cap=4)
    logp, value = OT.fill_columns(svc, 9, buf)
    assert [s for s, _n in svc.calls] == [9] * 4 and [n for _s, n in svc.calls] == [4, 4, 4, 3]
    legal = buf.action_masks > 0
    assert logp.shape == legal.shape and logp.dtype == np.float32 and (logp[~legal] == 0.0).all()
    np.testing.assert_allclose(logp[legal], (-np.log(legal.sum(-1, keepdims=True)) * np.ones_like(logp))[legal], rtol=1e-6)
    want = 1.0 / (1.0 + np.exp(-buf.observations["observation"][..., 0]))
    assert value.shape == (5, 3) and value.dtype == np.float32
    np.testing.assert_allclose(value, want, rtol=1e-6)


def test_a_teacher_value_that_is_not_a_probability_or_a_non_finite_log_prob_is_the_typed_non_finite_fatal():
    from main.exit_codes import NonFiniteLearnerError
    with pytest.raises(NonFiniteLearnerError, match="not a probability"):
        OT.fill_columns(_Svc(cap=64, value=lambda obs: obs[:, 0] * 10.0), 0, _buffer())    # a shaped value, not a p
    with pytest.raises(NonFiniteLearnerError, match="not a probability"):
        OT.fill_columns(_Svc(cap=64, value=lambda obs: np.full(len(obs), np.nan)), 0, _buffer())

    class _Bad(_Svc):
        def submit(self, slot, obs, mask, _priority):
            t = super().submit(slot, obs, mask, _priority)
            lp = t.host()[0].copy()
            lp[0, 0] = np.nan                                   # action 0 is always legal
            return _Ticket(lp, t.host()[1])
    with pytest.raises(NonFiniteLearnerError, match="not finite on a legal action"):
        OT.fill_columns(_Bad(cap=64), 0, _buffer())


def test_the_teacher_slot_follows_evals_in_a_group_of_its_own_architecture_at_the_full_bucket():
    """`build_collector`'s slot arithmetic for the teacher: appended after the caller's extra slots (eval consumes
    those positionally), a NEW slot group when its architecture is not the trainee's, capped like the trainee's slot;
    and the declaration and the policy must come together."""
    from agents.training.rust_rollout import build as B
    from agents.training.rust_rollout import store as S

    class _P(th.nn.Module):
        def __init__(self, width: int) -> None:
            super().__init__()
            self.lin = th.nn.Linear(width, 3)
            self._w = width

        def _get_constructor_parameters(self):          # `_arch_key` reads a policy's constructor
            return {"width": self._w}
    student, teacher = _P(4), _P(8)
    plan = SimpleNamespace(routes=lambda: [])
    extra = [("evaltrainee", student), ("evalsentinel", student)]
    groups, trainee, ids = B.slot_groups_with_extra(plan, {}, student, 1, extra + [("teacher", teacher)])
    assert [(n, k) for n, k, _t in groups] == [("trainee0", 3), ("teacher1", 1)] and trainee == [0] and ids == [1, 2, 3]
    assert groups[-1][2] is teacher
    # a teacher of the trainee's own architecture joins the trainee's group (still its own slot)
    same, _t, ids2 = B.slot_groups_with_extra(plan, {}, student, 1, extra + [("teacher", _P(4))])
    assert [(n, k) for n, k, _x in same] == [("trainee0", 4)] and ids2 == [1, 2, 3]
    decl = B.RustEnvDecl(n_envs=256, device="cpu", backend="eager", teacher=True)
    assert decl.slot_bucket_caps(4, trainee + [ids[-1]]) == (256, 64, 64, 256)        # trainee, eval, eval, TEACHER
    with pytest.raises(S.CollectorError, match="must be declared together"):
        B.build_collector(decl, obs_space=SimpleNamespace(spaces={}), trainee_policy=student, plan=plan, sources=None,
                          trainee_builder=None, opponent_builder=None)
    with pytest.raises(S.CollectorError, match="must be declared together"):
        B.build_collector(B.RustEnvDecl(n_envs=256, device="cpu", backend="eager"), obs_space=SimpleNamespace(spaces={}),
                          trainee_policy=student, plan=plan, sources=None, trainee_builder=None, opponent_builder=None,
                          teacher_policy=teacher)


def test_the_collector_declaration_refuses_the_fork_arm_the_overlap_and_the_magnet():
    OT.validate_decl(teacher=False, magnet=True, fork=object(), overlap=True)             # off: nothing to refuse
    OT.validate_decl(teacher=True, magnet=False, fork=None, overlap=False)
    for kw, word in ((dict(fork=object()), "fork arm"), (dict(overlap=True), "overlap-collect"),
                     (dict(magnet=True), "magnet")):
        with pytest.raises(ValueError, match=word):
            OT.validate_decl(**{"teacher": True, "magnet": False, "fork": None, "overlap": False, **kw})


# ----------------------------------------------------------------------------------------------- the teacher file
@pytest.fixture(scope="module")
def saved(tmp_path_factory):
    """A fresh production-surface checkpoint with its run records, the teacher FILE of the load tests; and a student
    (another seed) with its current-code version."""
    from agents.model.snapshot import current_model_version
    from agents.observation.state_encoder import load_mappings
    from main.fresh_checkpoint import build_fresh_model, save_fresh_checkpoint

    run = tmp_path_factory.mktemp("teacher_run")
    zip_path = save_fresh_checkpoint(run, seed=31, num_timesteps=12345)
    student, _args, _pk = build_fresh_model(seed=32)
    return SimpleNamespace(run=run, zip=str(zip_path), sha=OT.sha256_file(zip_path), student=student,
                           version=current_model_version(load_mappings()))


def _load(saved: Any, **kw: Any) -> OT.OnlineTeacher:
    args = dict(student_policy=saved.student.policy, current_version=saved.version)
    args.update(kw)
    path = args.pop("path", saved.zip)
    sha = args.pop("sha256", saved.sha)
    return OT.load_teacher(path, sha, **args)


def test_the_teacher_loads_by_path_and_hash_frozen_and_its_record_says_what_it_is(saved):
    t = _load(saved)
    r = t.record
    assert t.sha256 == saved.sha == r["sha256"] and r["path"] == saved.zip and r["num_timesteps"] == 12345
    assert r["parameters"] > 1_000_000 and r["served_precision"] == "fp32" and r["obs_semantics_gap"] is None
    assert (r["policy_coef"], r["value_coef"]) == (1.0, 0.5) and t.model_id() == f"teacher:{saved.sha[:12]}"
    assert not t.policy.training and all(not p.requires_grad for p in t.policy.parameters())
    assert getattr(t.policy, "optimizer", None) is None or not any(
        p.requires_grad for g in t.policy.optimizer.param_groups for p in g["params"])


def test_no_hash_a_malformed_hash_and_another_files_hash_are_refused(saved):
    for sha, word in ((None, "needs --online-teacher-sha256"), ("", "needs --online-teacher-sha256"),
                      ("abc", "needs --online-teacher-sha256"), (saved.sha.upper()[:63] + "G", "needs --online-teacher"),
                      ("0" * 64, "not the declared")):
        with pytest.raises(OT.TeacherError, match=word):
            _load(saved, sha256=sha)


def test_a_run_directory_and_a_missing_file_are_refused_the_teacher_is_one_named_zip(saved):
    with pytest.raises(OT.TeacherError, match="not a checkpoint .zip file"):
        _load(saved, path=str(saved.run))
    with pytest.raises(OT.TeacherError, match="not a checkpoint .zip file"):
        _load(saved, path=saved.zip[:-4])                       # the name without .zip
    with pytest.raises(OT.TeacherError, match="not a checkpoint .zip file"):
        _load(saved, path=str(saved.run / "absent.zip"))


def test_a_re_saved_teacher_is_another_file_the_hash_names_the_bytes(saved, tmp_path):
    import shutil
    copy = tmp_path / "run" / "final_model.zip"
    copy.parent.mkdir()
    shutil.copy(saved.zip, copy)
    shutil.copy(saved.run / "model_config.json", copy.parent / "model_config.json")
    assert _load(saved, path=str(copy)).sha256 == saved.sha     # the same bytes elsewhere: the same teacher
    with open(copy, "ab") as fh:
        fh.write(b"\0")
    with pytest.raises(OT.TeacherError, match="not the declared"):
        _load(saved, path=str(copy))


def test_another_observation_width_action_count_reveal_mode_or_critic_is_refused_with_no_override(saved, monkeypatch):
    import gymnasium as gym

    from agents.model import snapshot as SN
    real = SN.load_foreign_opponent

    def patched(mutate):
        def load(path, version, device="cpu", **kw):
            model, foreign = real(path, version, device=device, **kw)
            return mutate(model, foreign)
        monkeypatch.setattr(SN, "load_foreign_opponent", load)

    def wide(model, foreign):
        sp = model.policy.observation_space.spaces
        n = sp["observation"].shape[0] + 1
        model.policy.observation_space = gym.spaces.Dict(
            {**sp, "observation": gym.spaces.Box(-np.inf, np.inf, (n,), np.float32)})
        return model, foreign
    patched(wide)
    with pytest.raises(OT.TeacherError, match="its observation is"):
        _load(saved, obs_gap="accept")

    def actions(model, foreign):
        model.policy.action_space = gym.spaces.Discrete(12)
        return model, foreign
    patched(actions)
    with pytest.raises(OT.TeacherError, match="12 actions"):
        _load(saved, obs_gap="accept")

    def critic(model, foreign):
        model.policy._critic_mode = "shaped"
        return model, foreign
    patched(critic)
    with pytest.raises(OT.TeacherError, match="not the win-prob critic"):
        _load(saved, obs_gap="accept")
    monkeypatch.setattr(SN, "load_foreign_opponent", real)
    with pytest.raises(OT.TeacherError, match="--oracle-reveal off, the student runs under species"):
        _load(saved, oracle_reveal="species", obs_gap="accept")


def test_older_observation_semantics_are_refused_by_default_and_recorded_when_accepted(saved, tmp_path):
    """A teacher whose run recorded config v161 trained under marker 151; this code reads observations at the last
    marker of `OBS_SEMANTICS_HISTORY`. Refused naming the markers; with the consent, loaded and the gap recorded."""
    import shutil

    from agents.model.model_version.constants import OBS_SEMANTICS_HISTORY, OBS_SEMANTICS_VERSION
    old = tmp_path / "old_run"
    old.mkdir()
    shutil.copy(saved.zip, old / "final_model.zip")
    cfg = json.loads((saved.run / "model_config.json").read_text())
    cfg["config_version"] = 161
    (old / "model_config.json").write_text(json.dumps(cfg))
    path = str(old / "final_model.zip")
    newer = [row[0] for row in OBS_SEMANTICS_HISTORY if row[0] > 161]
    assert newer and OBS_SEMANTICS_VERSION == newer[-1]                      # the premise: markers moved since v161
    with pytest.raises(OT.TeacherError, match="observation semantics 151") as e:
        _load(saved, path=path)
    assert all(str(v) in str(e.value) for v in newer) and "--online-teacher-obs-gap accept" in str(e.value)
    t = _load(saved, path=path, obs_gap="accept")
    gap = t.record["obs_semantics_gap"]
    assert gap["trained"] == 151 and gap["current"] == OBS_SEMANTICS_VERSION
    assert [c["version"] for c in gap["changes"]] == newer and all(c["reason"] for c in gap["changes"])
    assert t.record["config_version"] == 161
    with pytest.raises(OT.TeacherError, match="not one of"):
        _load(saved, path=path, obs_gap="maybe")
    assert OT.obs_semantics_gap(None)["trained"] is None                     # no recorded version: an unknown gap


# ----------------------------------------------------------------------------------------------- attach, the records
def _ns(saved: Any, **kw: Any) -> SimpleNamespace:
    base = dict(online_teacher=saved.zip, online_teacher_sha256=saved.sha, online_teacher_policy_coef=None,
                online_teacher_value_coef=None, online_teacher_obs_gap=None, oracle_reveal="off",
                trunk_precision="bf16")
    base.update(kw)
    return SimpleNamespace(**base)


def _student(saved: Any, **kw: Any) -> SimpleNamespace:
    base = dict(policy=saved.student.policy, vf_coef=0.5, magnet_kl_coef=0.0)
    base.update(kw)
    return SimpleNamespace(**base)


def test_attach_off_holds_no_teacher_and_a_hash_without_a_file_is_refused(saved):
    m = _student(saved)
    assert OT.attach(m, _ns(saved, online_teacher=None, online_teacher_sha256=None), current_version=saved.version,
                     model_path=None, same_run=False) is None
    assert m._online_teacher is None and OT.active(m) is None
    with pytest.raises(OT.TeacherError, match="without --online-teacher"):
        OT.attach(m, _ns(saved, online_teacher=None), current_version=saved.version, model_path=None, same_run=False)


def test_attach_on_a_fresh_run_loads_the_teacher_states_both_precisions_and_stashes_the_record(saved):
    m, ns, said = _student(saved, vf_coef=0.25), _ns(saved), []
    t = OT.attach(m, ns, current_version=saved.version, model_path=None, same_run=False, say=said.append)
    assert OT.active(m) is t and (t.policy_coef, t.value_coef) == (1.0, 0.25)       # the value term: the run's vf-coef
    rec = ns._online_teacher_record
    assert rec["sha256"] == saved.sha and rec["student_trunk_precision"] == "bf16" and rec["served_precision"] == "fp32"
    assert rec["student_parameters"] > 0 and rec["parameters"] > 0
    assert "served fp32" in said[0] and "trains at bf16" in said[0] and "SCORED, not trained" in said[0]
    typed = _ns(saved, online_teacher_policy_coef=2.0, online_teacher_value_coef=0.0)
    t2 = OT.attach(_student(saved), typed, current_version=saved.version, model_path=None, same_run=False,
                   say=lambda _m: None)
    assert (t2.policy_coef, t2.value_coef) == (2.0, 0.0)
    with pytest.raises(OT.TeacherError, match="one must be positive"):
        OT.attach(_student(saved), _ns(saved, online_teacher_policy_coef=0.0, online_teacher_value_coef=0.0),
                  current_version=saved.version, model_path=None, same_run=False, say=lambda _m: None)


def test_the_advantage_filter_is_refused_in_the_distillation_phase(saved):
    """The filter keeps the rows with the largest absolute advantage; distillation trains no advantage term."""
    with pytest.raises(OT.TeacherError, match="--adv-filter-fraction 0.25"):
        OT.attach(_student(saved, adv_filter_fraction=0.25), _ns(saved), current_version=saved.version,
                  model_path=None, same_run=False)
    assert OT.attach(_student(saved, adv_filter_fraction=1.0), _ns(saved), current_version=saved.version,
                     model_path=None, same_run=False, say=lambda _m: None) is not None


def test_a_FORK_with_the_flag_and_an_active_magnet_are_refused(saved):
    from agents.training import magnet as M
    with pytest.raises(OT.TeacherError, match="on a FORK"):
        OT.attach(_student(saved), _ns(saved), current_version=saved.version,
                  model_path="/elsewhere/final_model.zip", same_run=False)
    m = _student(saved, magnet_kl_coef=1.0)
    m._magnet = M.Magnet(th.nn.Linear(2, 2), step=0, refresh_steps=10, origin="t")
    assert M.is_active(m)
    with pytest.raises(OT.TeacherError, match="active magnet"):
        OT.attach(m, _ns(saved), current_version=saved.version, model_path=None, same_run=False)


def test_a_restart_must_meet_the_teacher_the_run_recorded(saved, tmp_path):
    """The phase is the run's record: a restart with no teacher (it would silently become PPO), with another file's
    bytes, or with other coefficients is refused; the run's own flags pass."""
    run = tmp_path / "student_run"
    run.mkdir()
    m, ns = _student(saved), _ns(saved)
    t = OT.attach(m, ns, current_version=saved.version, model_path=None, same_run=False, say=lambda _m: None)
    assert OT.recorded_teacher(str(run)) is None
    OT.check_recorded(SimpleNamespace(_online_teacher=None), str(run))             # nothing recorded, nothing held
    (run / "metadata.json").write_text(json.dumps({"lineage": {"role": "fresh", "online_teacher": t.record}}))
    assert OT.recorded_teacher(str(run))["sha256"] == saved.sha
    OT.check_recorded(m, str(run))                                                 # the run's own teacher: fine
    with pytest.raises(OT.TeacherError, match="silently continue as PPO"):
        OT.check_recorded(SimpleNamespace(_online_teacher=None), str(run))
    other = OT.OnlineTeacher(t.policy, path=t.path, sha256="f" * 64, record={**t.record, "sha256": "f" * 64},
                             policy_coef=1.0, value_coef=0.5)
    with pytest.raises(OT.TeacherError, match="sha256: recorded"):
        OT.check_recorded(SimpleNamespace(_online_teacher=other), str(run))
    recoef = OT.OnlineTeacher(t.policy, path=t.path, sha256=t.sha256, record={**t.record, "value_coef": 1.0},
                              policy_coef=1.0, value_coef=1.0)
    with pytest.raises(OT.TeacherError, match="value_coef: recorded 0.5, now 1.0"):
        OT.check_recorded(SimpleNamespace(_online_teacher=recoef), str(run))
    plain = tmp_path / "ppo_run"
    plain.mkdir()
    (plain / "metadata.json").write_text(json.dumps({"lineage": {"role": "fresh", "teachers": []}}))
    with pytest.raises(OT.TeacherError, match="does not start distilling in the middle"):
        OT.check_recorded(m, str(plain))


def test_the_lineage_block_names_the_teacher_and_the_role_stays_fresh(saved, tmp_path):
    from main.train.run_io import _run_lineage, _teacher_hparams
    ns = _ns(saved, exploiter=None)
    t = OT.attach(_student(saved), ns, current_version=saved.version, model_path=None, same_run=False,
                  say=lambda _m: None)
    block = _run_lineage(ns, str(tmp_path / "student"), model_path=None, fork_step=0)
    assert block["role"] == "fresh" and block["fork_parent"] is None
    assert len(block["teachers"]) == 1 and block["teachers"][0]["sha256"] == saved.sha
    assert block["online_teacher"]["sha256"] == saved.sha and block["online_teacher"]["parameters"] == t.record["parameters"]
    assert block["online_teacher"]["student_parameters"] == t.record["student_parameters"]
    plain = _run_lineage(SimpleNamespace(exploiter=None), str(tmp_path / "ppo"), model_path=None, fork_step=0)
    assert plain["teachers"] == [] and "online_teacher" not in plain          # a run without one: the block it had
    assert _teacher_hparams(SimpleNamespace(_online_teacher=t)) == {"online_teacher": t.record}
    assert _teacher_hparams(SimpleNamespace()) == {}


# ----------------------------------------------------------------------------------------------- the flags
def test_the_flags_are_off_by_default_and_restart_only_a_fork_never_inherits_them():
    from main.train import launch_flags as LF
    p = build_parser()
    dests = ("online_teacher", "online_teacher_sha256", "online_teacher_policy_coef", "online_teacher_value_coef",
             "online_teacher_obs_gap")
    assert all(p.get_default(d) is None for d in dests)
    assert set(dests) <= LF.RESTART_ONLY_DESTS and not set(dests) & LF.RECORDED_DESTS
    ns = p.parse_args(["--online-teacher", "/x/t.zip", "--online-teacher-sha256", "0" * 64,
                       "--online-teacher-obs-gap", "accept"])
    assert (ns.online_teacher, ns.online_teacher_obs_gap) == ("/x/t.zip", "accept")


def test_the_refused_combinations_are_launch_time_checks():
    from main.train.combination_checks import COMBINATION_CHECKS
    by = {c.name: c for c in COMBINATION_CHECKS}
    on = dict(online_teacher="/x/t.zip", online_teacher_sha256="0" * 64, magnet_kl_coef=0.0, fork_fraction=0.0,
              overlap_collect=False, adv_filter_fraction=1.0)
    for name, bad in (("online_teacher_needs_sha256", dict(online_teacher_sha256=None)),
                      ("online_teacher_vs_adv_filter", dict(adv_filter_fraction=0.25)),
                      ("online_teacher_vs_magnet_kl", dict(magnet_kl_coef=1.0)),
                      ("online_teacher_vs_fork_arm", dict(fork_fraction=0.1)),
                      ("online_teacher_vs_overlap_collect", dict(overlap_collect=True))):
        chk = by[name]
        assert chk.exit_style == "fatal_config"
        assert not chk.predicate(SimpleNamespace(**on)), name
        assert chk.predicate(SimpleNamespace(**{**on, **bad})), name
        off = {**on, **bad, "online_teacher": None, "online_teacher_sha256": None}
        assert not chk.predicate(SimpleNamespace(**off)), name
    assert by["online_teacher_needs_sha256"].predicate(SimpleNamespace(online_teacher=None, online_teacher_sha256="0" * 64))


# ----------------------------------------------------------------------------------------------- the stop measure
def _pts(*values: float, step: int = 100) -> List[Tuple[int, float]]:
    return [(step * (i + 1), v) for i, v in enumerate(values)]


def test_the_stop_measure_on_hand_series_plateau_rising_cap_and_too_few_readings():
    kw = dict(window_steps=400, min_gain=0.005, cap_steps=10_000)
    # eight readings, two full windows of four: recent 0.80, earlier 0.60: rising
    v = OT.stop_measure(_pts(0.5, 0.6, 0.6, 0.7, 0.8, 0.8, 0.8, 0.8), **kw)
    assert (v.stop, v.reason) == (False, "rising") and v.recent == pytest.approx(0.8) and v.earlier == pytest.approx(0.6)
    assert v.gain == pytest.approx(0.2)
    # recent 0.801, earlier 0.800: a gain of 0.001 < 0.005: plateau
    v = OT.stop_measure(_pts(0.80, 0.80, 0.80, 0.80, 0.80, 0.80, 0.80, 0.804), **kw)
    assert (v.stop, v.reason) == (True, "plateau") and v.gain == pytest.approx(0.001)
    # a FALL is a plateau too (it is not rising), and the rule reads raw readings: one noisy point does not hide it
    assert OT.stop_measure(_pts(0.9, 0.9, 0.9, 0.9, 0.8, 0.8, 0.8, 0.8), **kw).reason == "plateau"
    # fewer than two full windows: never a stop
    v = OT.stop_measure(_pts(0.8, 0.8, 0.8, 0.8, 0.8), **kw)
    assert (v.stop, v.reason) == (False, "too few readings")
    assert OT.stop_measure([], **kw) == OT.StopVerdict(False, "no reading", None, None, None)
    # the cap stops whatever the trend
    v = OT.stop_measure(_pts(0.1, 0.2, 0.3, 0.4, 0.5, 0.6, 0.7, 0.8, step=1250), window_steps=5000, min_gain=0.005,
                        cap_steps=10_000)
    assert (v.stop, v.reason) == (True, "cap")
    with pytest.raises(ValueError):
        OT.stop_measure(_pts(0.5), window_steps=0, min_gain=0.0, cap_steps=1)


def test_the_stop_measure_is_decided_at_the_bar_exactly_a_gain_equal_to_the_bar_is_not_a_plateau():
    """`gain < min_gain` stops; equality continues. Dyadic values, so the comparison is exact (root rule 8)."""
    pts = _pts(0.5, 0.5, 0.5, 0.5, 0.75, 0.75, 0.75, 0.75)
    assert OT.stop_measure(pts, window_steps=400, min_gain=0.25, cap_steps=10 ** 9).reason == "rising"
    assert OT.stop_measure(pts, window_steps=400, min_gain=0.5, cap_steps=10 ** 9).reason == "plateau"


def test_the_handover_check_compares_the_students_brier_with_the_teachers_on_the_same_updates():
    s = _pts(0.30, 0.26, 0.240, 0.236, 0.232)
    t = _pts(0.22, 0.22, 0.230, 0.230, 0.230)
    v = OT.handover_check(s, t, window_steps=300, max_excess=0.01)          # the last three updates
    assert v.ok and v.reason == "calibrated"
    assert v.student_brier == pytest.approx(0.236) and v.teacher_brier == pytest.approx(0.230)
    assert v.excess == pytest.approx(0.006)
    v = OT.handover_check(s, t, window_steps=500, max_excess=0.01)          # all five: the early critic is in it
    assert not v.ok and v.excess == pytest.approx((0.30 + 0.26 + 0.24 + 0.236 + 0.232) / 5 - 0.226)
    assert not OT.handover_check([], t, window_steps=300, max_excess=0.01).ok
    assert not OT.handover_check(s[:-1], t, window_steps=300, max_excess=0.01).ok       # not the same updates: HOLD
    # a student BETTER than the teacher on real outcomes passes (the bar is one-sided)
    assert OT.handover_check(_pts(0.2, 0.2), _pts(0.25, 0.25), window_steps=200, max_excess=0.0).ok
    assert OT.handover_check(_pts(0.25, 0.25), _pts(0.25, 0.25), window_steps=200, max_excess=0.0).ok   # equal: pass
