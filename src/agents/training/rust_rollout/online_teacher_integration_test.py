"""The online teacher on the real env core (`gen3_online_teacher_v1`, GROW-1 stage A; CPU: T2 eager, the self-check
build, p2 a seeded random policy) — `agents.training.online_teacher` through the collector and a whole ``learn()``.

The STUDENT is a perturbed fresh policy of ANOTHER architecture than the teacher's (four trunk rounds against the
production surface's three: more parameters, other state-dict keys), the TEACHER a perturbed fresh production policy
saved to a file and loaded by path and sha256 the way a launch loads it (`online_teacher.attach`).

* **the slot**: one more T2 slot, the last, in a slot group of its own (the teacher's architecture is not the
  trainee's), and nothing ever loads into it after startup;
* **the columns are the TEACHER's function on the student's rows**: the log-probabilities and the win probability the
  eager reference of the teacher gives on the buffer's own observations and masks, 0.0 on illegal actions, and they
  are not the student's own;
* **a whole ``learn()``** distils: every update records the ``teacher/*`` meters, the first-pass (held-out) KL
  falls and agreement rises across rollouts, the critic closes on the teacher's win probability, the teacher's
  weights never move, and the games are played under ``fatal`` K9(b);
* **a restart**: the same file and hash attached to a NEW learner and a NEW collector serve the same columns for the
  same rows bit for bit; another file is refused before anything is built;
* **the startup fit check's dry update** trains WITH the teacher terms on columns the real slot serves, and leaves the
  learner and the live buffer as they were.
"""
from __future__ import annotations

from types import SimpleNamespace
from typing import Any, Dict, List

import numpy as np
import pytest
import torch as th

from agents.training import online_teacher as OT
from agents.training.rust_rollout import testkit as TK
from agents.training.rust_rollout.build import RustEnvDecl
from agents.training.rust_vec_env import RustVecEnv

pytestmark = [pytest.mark.sim, pytest.mark.integration, pytest.mark.slow]  # real-core rollouts: module fixtures

N, N_STEPS = 3, 32
ROLLOUT = N * N_STEPS


@pytest.fixture(scope="module")
def spaces():
    TK.build_selfcheck()
    return TK.production_spaces()


@pytest.fixture(scope="module")
def teacher_file(tmp_path_factory):
    """A perturbed fresh production checkpoint with its run records: the teacher's FILE, its sha256, and the
    current-code version a load checks it against."""
    from agents.model.model_version import ModelVersion
    from agents.model.parity_probe import PERTURB_SCALE, perturb_
    from agents.model.snapshot import current_model_version, save_model_snapshot
    from agents.observation.state_encoder import load_mappings
    from main.fresh_checkpoint import build_fresh_model

    run = tmp_path_factory.mktemp("teacher_run")
    model, args, pk = build_fresh_model(seed=41, num_timesteps=1_000_000)
    perturb_(model.policy, seed=4141, scale=PERTURB_SCALE, keyed=False)
    model.save(str(run / "final_model"))
    version = ModelVersion.from_layout_and_policy_kwargs(
        pk["features_extractor_kwargs"]["layout"], pk, vf_coef=args.vf_coef,
        move_belief_coef=args.move_belief_coef, spread_belief_coef=args.spread_belief_coef,
        opp_belief_aux_coef=args.opp_belief_aux_coef,
        hp_type_belief_coef=args.hp_type_belief_coef, item_belief_coef=args.item_belief_coef)
    save_model_snapshot(str(run), version, git_hash="test")
    path = str(run / "final_model.zip")
    return SimpleNamespace(path=path, sha=OT.sha256_file(path), version=current_model_version(load_mappings()))


def _flags(teacher_file, **kw: Any) -> SimpleNamespace:
    base = dict(online_teacher=teacher_file.path, online_teacher_sha256=teacher_file.sha,
                online_teacher_policy_coef=None, online_teacher_value_coef=None, online_teacher_obs_gap=None,
                oracle_reveal="off", trunk_precision="fp32")
    base.update(kw)
    return SimpleNamespace(**base)


def _setup(spaces, teacher_file, *, seed: int = 11, n_epochs: int = 1, flags: Any = None, lr: float = 3e-4):
    """A distilling run's learner and collector, in the order a launch builds them: the student (four trunk rounds),
    `online_teacher.attach`, then the env's startup (which declares T2's teacher slot)."""
    from main.train.production_args import production_args
    _args, obs, act = spaces
    student_args = production_args()
    student_args.trunk_layers = 4                      # the STUDENT's architecture: one more round than the teacher's

    def build(m):
        decl = RustEnvDecl(n_envs=N, threads=2, front="ffi", profile="selfcheck", n_steps=N_STEPS, micro_batch=N_STEPS,
                           device="cpu", backend="eager", run_seed=seed, gamma=1.0, gae_lambda=0.8,
                           teacher=OT.active(m) is not None)
        return TK.collector_for(m, obs, decl=decl)
    env = RustVecEnv(n_envs=N, observation_space=obs, action_space=act, build=build)
    model = TK.fresh_model(env, n_steps=N_STEPS, batch_size=N_STEPS, n_epochs=n_epochs, policy_args=student_args,
                           learning_rate=lr)
    said: List[str] = []
    OT.attach(model, flags if flags is not None else _flags(teacher_file), current_version=teacher_file.version,
              model_path=None, same_run=False, say=said.append)
    col = env.startup(model)
    return env, model, col, said


def _reference(model, buf) -> Dict[str, np.ndarray]:
    """The teacher's eager function on the buffer's rows (`decision.policy_reference`: what a slot must serve)."""
    from agents.inference.service.decision import policy_reference
    n = int(buf.buffer_size) * int(buf.n_envs)
    obs = th.as_tensor(buf.observations["observation"].reshape(n, -1))
    mask = th.as_tensor(buf.action_masks.reshape(n, -1) > 0)
    lp, v = policy_reference(OT.active(model).policy, obs, mask)
    return dict(logp=lp.numpy().reshape(buf.buffer_size, buf.n_envs, -1), value=v.numpy().reshape(buf.buffer_size, buf.n_envs),
                legal=mask.numpy().reshape(buf.buffer_size, buf.n_envs, -1))


@pytest.fixture(scope="module")
def run(spaces, teacher_file):
    """R0; a weight move and an ``after_update``; R1. Every T2 load after startup is recorded."""
    env, model, col, said = _setup(spaces, teacher_file)
    cb = TK.NullCallback()
    out: Dict[str, Any] = dict(env=env, model=model, col=col, said=said, loads=[])
    real_load = col.svc.load

    def spy(slot, policy, model_id):
        out["loads"].append((int(slot), str(model_id)))
        return real_load(slot, policy, model_id)
    col.svc.load = spy
    try:
        assert col.collect(model, cb, model.rollout_buffer)                       # R0
        buf = model.rollout_buffer
        out["r0"] = dict(logp=np.array(buf.teacher_logp, copy=True), value=np.array(buf.teacher_value, copy=True),
                         ref=_reference(model, buf), mu=np.array(buf.log_probs, dtype=np.float64),
                         acts=buf.actions.reshape(N_STEPS, N).astype(np.int64),
                         obs=np.array(buf.observations["observation"], copy=True),
                         masks=np.array(buf.action_masks, copy=True))
        TK.perturb_weights(model, 1)
        col.after_update(model)
        assert col.collect(model, cb, model.rollout_buffer)                       # R1
        buf = model.rollout_buffer
        out["r1"] = dict(logp=np.array(buf.teacher_logp, copy=True), value=np.array(buf.teacher_value, copy=True),
                         ref=_reference(model, buf))
    except BaseException:
        env.close()
        raise
    yield out
    env.close()


def test_the_teacher_slot_is_the_last_T2_slot_in_a_group_of_its_own(run):
    col, model = run["col"], run["model"]
    assert col.teacher_slot is not None and col.magnet_slot is None
    assert col.teacher_slot not in col.trainee_slots and col.teacher_slot not in col.extra_slots
    assert col.teacher_slot == len(col.svc._slots) - 1
    groups = col.svc.spec.groups
    assert len(groups) >= 2 and groups[-1].name.startswith("teacher") and groups[-1].n_slots == 1
    assert groups[-1].template is OT.active(model).policy                  # the slot's weights ARE the teacher's
    student_keys = set(model.policy.state_dict())
    teacher_keys = set(OT.active(model).policy.state_dict())
    assert student_keys != teacher_keys and len(student_keys) > len(teacher_keys)      # another architecture
    assert "served fp32" in run["said"][0]


def test_the_columns_are_the_teachers_function_on_the_students_rows_legal_actions_only(run):
    for key in ("r0", "r1"):
        r = run[key]
        ref, logp, value = r["ref"], r["logp"], r["value"]
        legal = ref["legal"]
        assert logp.shape == legal.shape and logp.dtype == np.float32 and value.dtype == np.float32
        assert (~legal).any() and (logp[~legal] == 0.0).all()                      # exactly 0.0 on illegal actions
        np.testing.assert_allclose(logp[legal], ref["logp"][legal], atol=1e-5)
        np.testing.assert_allclose(value, ref["value"], atol=1e-5)
        np.testing.assert_allclose(np.where(legal, np.exp(logp.astype(np.float64)), 0.0).sum(-1), 1.0, atol=1e-5)
        assert value.min() >= 0.0 and value.max() <= 1.0 and float(value.std()) > 1e-4
    # ... and NOT the student's own policy: at the played action the teacher's log-prob is not the behaviour's
    r0 = run["r0"]
    at_action = np.take_along_axis(r0["logp"], r0["acts"][..., None], axis=-1)[..., 0].astype(np.float64)
    assert np.abs(at_action - r0["mu"].reshape(N_STEPS, N)).max() > 1e-3


def test_nothing_is_ever_loaded_into_the_teacher_slot_after_startup(run):
    slot = run["col"].teacher_slot
    assert run["loads"] and all(s != slot for s, _m in run["loads"])       # the trainee's reloads, never the teacher's


def test_a_restart_serves_the_same_columns_for_the_same_rows_and_another_file_is_refused(run, spaces, teacher_file,
                                                                                         tmp_path):
    """RESUME EQUALITY of the phase's state: the teacher is a file. A new learner and a new collector that attach the
    same path and hash serve, for run 1's rows, the columns run 1 trained on, bit for bit."""
    r0 = run["r0"]
    env2, model2, col2, _said = _setup(spaces, teacher_file, seed=23)
    try:
        buf = SimpleNamespace(buffer_size=N_STEPS, n_envs=N, observations={"observation": r0["obs"]},
                              action_masks=r0["masks"])
        logp, value = OT.fill_columns(col2.svc, col2.teacher_slot, buf)
        assert np.array_equal(logp, r0["logp"]) and np.array_equal(value, r0["value"])
    finally:
        env2.close()
    import shutil
    other = tmp_path / "other" / "final_model.zip"
    other.parent.mkdir()
    shutil.copy(teacher_file.path, other)
    with open(other, "ab") as fh:
        fh.write(b"\0")
    with pytest.raises(OT.TeacherError, match="not the declared"):
        _setup(spaces, teacher_file, flags=_flags(teacher_file, online_teacher=str(other)))


def test_a_whole_learn_distils_records_its_meters_and_never_moves_the_teacher(spaces, teacher_file):
    """Measured on this fixture (2026-12-24, lr 1e-4, four passes): the first-pass KL falls from 0.026 to 0.002-0.005
    over nine rollouts, first-pass agreement rises from 0.10 to 0.26-0.59, and the critic's distance to the teacher's
    win probability falls from 0.17 to 0.04-0.08. The bars below are far inside those gaps."""
    env, model, col, _said = _setup(spaces, teacher_file, n_epochs=4, lr=1e-4)
    model.behaviour_check = "fatal"
    teacher = OT.active(model)
    before = [p.detach().clone() for p in teacher.policy.parameters()]
    try:
        dumps = TK.record_dumps(model)
        model.learn(total_timesteps=8 * ROLLOUT)
        rows = [d for d in dumps if OT.TAG_POLICY_KL in d]
        assert len(rows) == int(model._n_updates) // 4 >= 5                     # n_epochs = 4: one row per update
        for d in rows:
            for tag in (OT.TAG_POLICY_KL, OT.TAG_VALUE_KL, OT.TAG_HELDOUT_KL, OT.TAG_HELDOUT_ROWS, OT.TAG_VALUE_ABS_ERR):
                assert tag in d and np.isfinite(d[tag]), tag
            assert d[OT.TAG_POLICY_KL] >= 0.0 and d[OT.TAG_VALUE_KL] >= -1e-6
        # the fill's own fact rides the collection's dump (the launch's final dump is the last update's alone)
        passes = [d[OT.TAG_FORWARD_MS] for d in dumps if OT.TAG_FORWARD_MS in d]
        assert len(passes) >= len(rows) - 1 and all(ms >= 0.0 for ms in passes)
        held = [d[OT.TAG_HELDOUT_KL] for d in rows]
        err = [d[OT.TAG_VALUE_ABS_ERR] for d in rows]
        agree = [d[OT.TAG_HELDOUT_AGREE] for d in rows if OT.TAG_HELDOUT_AGREE in d]
        # THE KL FALLS, on rows the student had not trained on when they were scored (each rollout is new games)
        assert held[0] > 1e-2 and float(np.mean(held[-3:])) < 0.5 * held[0], held
        assert float(np.mean(err[-3:])) < 0.7 * err[0], err                    # the critic closes on the teacher's
        assert len(agree) == len(rows) and all(0.0 <= a <= 1.0 for a in agree)
        assert float(np.mean(agree[-3:])) > agree[0] + 0.05, agree             # and the top action agrees more often
        # the first update trained on its rows for four passes: its all-pass KL sits below its first pass
        assert rows[0][OT.TAG_POLICY_KL] < 0.8 * rows[0][OT.TAG_HELDOUT_KL]
        # PPO's scalars are scored beside it, and the student moved while the teacher did not
        assert all(np.isfinite(d["train/policy_gradient_loss"]) for d in rows)
        assert all(th.equal(a, b) for a, b in zip(before, teacher.policy.parameters()))
        assert model.rollout_buffer.teacher_logp is not None and model.rollout_buffer.teacher_value is not None
        assert not [k for d in dumps for k in d if k.startswith("magnet/")]
    finally:
        env.close()


def test_the_startup_dry_update_trains_with_the_served_teacher_columns_and_leaves_the_run_alone(spaces, teacher_file):
    """The launch's order: `online_teacher.attach`, the env's startup (T2's teacher slot), then the update-fit check,
    whose dry update runs ONE real `train()` on a fixture rollout no fill made. Without its fill input the first
    CUDA launch would die at step 0 (the magnet's did). Fails on revert of `update_fit.FILL_INPUTS`' teacher rows."""
    from agents.training import update_fit as UF
    env, model, col, _said = _setup(spaces, teacher_file)
    try:
        live = model.rollout_buffer
        before = [p.detach().clone() for p in model.policy.parameters()]
        seen: Dict[str, Any] = {}
        real_train = type(model).train

        def spy(self):
            buf = self.rollout_buffer
            assert buf is not live
            seen["logp"] = np.array(buf.teacher_logp, copy=True)
            seen["value"] = np.array(buf.teacher_value, copy=True)
            seen["ref"] = _reference(self, buf)
            real_train(self)
        model.train = spy.__get__(model)
        r = UF.dry_update(model)
        del model.train
        assert r.oom is None and r.rows == ROLLOUT
        assert OT.TAG_POLICY_KL in r.metric_keys and OT.TAG_FORWARD_MS not in r.metric_keys    # a dry pass is not a fill
        legal = seen["ref"]["legal"]
        np.testing.assert_allclose(seen["logp"][legal], seen["ref"]["logp"][legal], atol=1e-5)
        np.testing.assert_allclose(seen["value"], seen["ref"]["value"], atol=1e-5)
        assert all(th.equal(a, b) for a, b in zip(before, model.policy.parameters()))          # restored exactly
        assert live.teacher_logp is None and live.teacher_value is None and model.rollout_buffer is live
        assert col.check_lifecycle() is not None
    finally:
        env.close()
