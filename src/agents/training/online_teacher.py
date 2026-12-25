"""THE ONLINE TEACHER — distil a frozen teacher of ANOTHER architecture into the learner, on the learner's own games
(`gen3_online_teacher_v1`; GROW-1 stage A; `designs/training/online_teacher.md`).

    loss = [the auxiliary terms, unchanged]
           + c_pi · mean_rows KL(π_T(·|s) ‖ π_S(·|s))                 over each row's LEGAL actions
           + c_v  · mean_rows BCE(p_S(s), p_T(s))                     the student's win probability, the teacher's

``--online-teacher <zip> --online-teacher-sha256 <hex>`` (unset = OFF, the default: nothing below is built). π_S, p_S
are the LEARNER's (the student: p_S is the sigmoid of its win logit, R1's critic value); π_T, p_T the teacher's, on the
SAME observation row and the SAME legal mask the student's decision was made on.

WHERE IT COMES FROM. Loxias (pkmn.ai/wiki/projects/Loxias) grows its network in stages: each larger size starts from
the last by ONLINE distillation (the student plays its own games and regresses onto the teacher's policy by KL and onto
its value, on the states the student visits), then PPO with a KL anchor to the distilled checkpoint annealed 1 → 0
(`agents.training.magnet`, `--magnet-anneal-steps`), then plain PPO; it reports that offline distillation overfit and
collapsed. Our own offline students agreed with their teacher LESS than the starting network did (X65, X66).

WHOSE ACTIONS. The student's own sampled actions drive every game: the collector, the opponents and the buffer are
the run's own. The teacher never acts.

THE DIRECTION is the FORWARD KL, KL(π_T ‖ π_S) = Σ_legal π_T · (log π_T − log π_S): the expectation under the TEACHER,
so the student must put mass wherever the teacher does (the anchor of the next phase is the reverse one). No
temperature.

WHAT IS NOT TRAINED. R1 computes its PPO loss as always (its compiled program is untouched). `train()`'s eager tail
subtracts R1's own policy-gradient, entropy and win-prob (outcome) terms from R1's loss and adds the two teacher
terms (`fold`), built from R1's OUTPUTS alone (`MicroOut.logp`, `MicroOut.values`: no stash is read, so no later
forward can disturb them, and a compiled R1 hands both over through its own backward): each cancelled term's cotangent is 1 − 1 = 0 exactly, so it sends no gradient, while its value is
still SCORED every update (``train/policy_gradient_loss``, ``win_prob/*`` and the calibration meters describe the
student's play on real outcomes). The run's recorded recipe therefore stays the PPO recipe its fork will train with.
The belief bank and the opponent-intent term keep their own labels and coefficients.

WHERE THE TEACHER'S OUTPUTS COME FROM. T2, at the FILL (the trailing magnet's mechanism): one extra slot, in a slot
group of the TEACHER's architecture, serves every row of the filled buffer once and the collector writes
`RolloutBuffer.teacher_logp` (``[n_steps, n_envs, n_actions]``, 0.0 on illegal entries) and
`RolloutBuffer.teacher_value` (``[n_steps, n_envs]``, the teacher's win probability). T2 serves the fp32 function
whatever the student trains at. The columns are numpy arrays: no graph reaches the teacher, whose parameters are
frozen, in no optimizer and in no checkpoint.

THE STATE is nothing: the teacher is a FILE, named by path and sha256, re-read and re-hashed at every process start.
The flags are RESTART-ONLY rows (`main.train.launch_flags`): a same-run restart restores them from the run's record
and a fork never inherits them.

HELD-OUT BY CONSTRUCTION. Every rollout is new games, so in the FIRST pass over a rollout each row is scored before
the student has trained on it: the first-pass agreement and KL (``teacher/heldout_*``) are a test-then-train read on
the student's own state distribution. `stop_measure` is the registered plateau rule on that series.
"""
from __future__ import annotations

import hashlib
import json
import os
import re
import time
from typing import Any, Callable, Dict, List, NamedTuple, Optional, Sequence, Tuple

import numpy as np
import torch as th

from agents.training.lifecycle_decl import startup_builder
from main.exit_codes import FatalConfigError, NonFiniteLearnerError

#: TensorBoard tags (one producer each). ``policy_kl`` / ``value_kl`` are the two trained terms' means over every
#: micro-batch of the update, before their coefficients (nats); the ``heldout_*`` family is the FIRST pass only.
TAG_POLICY_KL = "teacher/policy_kl"
TAG_VALUE_KL = "teacher/value_kl"
TAG_HELDOUT_KL = "teacher/heldout_kl"
TAG_HELDOUT_AGREE = "teacher/heldout_agree"
TAG_HELDOUT_ROWS = "teacher/heldout_rows"
TAG_VALUE_ABS_ERR = "teacher/heldout_value_abs_err"
TAG_STUDENT_BRIER = "teacher/student_brier_outcome"
TAG_TEACHER_BRIER = "teacher/teacher_brier_outcome"
TAG_FORWARD_MS = "teacher/forward_ms"
TAGS = (TAG_POLICY_KL, TAG_VALUE_KL, TAG_HELDOUT_KL, TAG_HELDOUT_AGREE, TAG_HELDOUT_ROWS, TAG_VALUE_ABS_ERR,
        TAG_STUDENT_BRIER, TAG_TEACHER_BRIER, TAG_FORWARD_MS)

#: A row whose teacher's two best legal log-probabilities lie within this is EXCLUDED from the agreement count (root
#: rule 8: a tie is not decided by rounding), as is a row with one legal action. Both are counted out, never passed.
TIE_EPS = 1e-4
#: R1's terms the fold cancels (those present): the PPO policy-gradient term, the entropy bonus, the outcome BCE.
CANCELLED_TERMS = ("policy", "entropy", "win_prob")
#: `--online-teacher-obs-gap`'s choices: what a teacher trained under OLDER observation semantics does at load.
OBS_GAP_MODES = ("refuse", "accept")
#: What the inference slots serve (`slots.served_replica`): the fp32 function, whatever the learner trains at.
SERVED_PRECISION = "fp32"
_SHA256 = re.compile(r"^[0-9a-f]{64}$")


class TeacherError(FatalConfigError):
    """A teacher the run cannot have: no hash, a wrong hash, another observation or action space, a combination the
    columns cannot serve. A restart meets the same file and flags, so it exits `FATAL_CONFIG` (never restarted)."""


# ----------------------------------------------------------------------------------------------- the two loss terms
def forward_kl_rows(logp: th.Tensor, masks_bool: th.Tensor, teacher_logp: th.Tensor) -> th.Tensor:
    """KL(π_T ‖ π_S) per row over the LEGAL actions: ``Σ_legal π_T · (log π_T − log π_S)``.

    ``logp`` is the student's masked, normalised log-probabilities (R1's output: an illegal entry is finite, about
    −1e8); ``teacher_logp`` the buffer column (finite on legal entries, 0.0 on illegal ones by `fill_columns`'
    contract). The inner ``where`` reads the column on legal entries only (exp(0.0) = 1 on an illegal one would be a
    probability), the outer one sums legal entries only, so an illegal entry contributes exactly 0 to the value and
    to the gradient whatever either tensor holds there. The gradient reaches ``logp`` alone."""
    zero = logp.new_zeros(())
    tl = th.where(masks_bool, teacher_logp, zero)
    pt = th.where(masks_bool, th.exp(tl), zero)
    return th.where(masks_bool, pt * (tl - logp), zero).sum(-1)


def bernoulli_entropy(p: th.Tensor) -> th.Tensor:
    """H(Bernoulli(p)) in nats, with 0 · log 0 = 0."""
    return -(th.xlogy(p, p) + th.xlogy(1.0 - p, 1.0 - p))


#: The student's win probability is clamped into [VALUE_EPS, 1 − VALUE_EPS] before its logs are taken (fp32 holds
#: 1 − 1e-7). Inside the clamp the gradient with respect to the win LOGIT is p_S − p_T; a critic saturated past it
#: (|logit| > 16) gets none. The teacher's probabilities seen so far lie in [8.5e-5, 0.99989] (|logit| < 9.4).
VALUE_EPS = 1e-7


def value_bce_rows(win_prob: th.Tensor, teacher_value: th.Tensor) -> th.Tensor:
    """BCE(p_S, p_T) per row: the cross-entropy of the student's win PROBABILITY (R1's critic value, the sigmoid of
    its win logit) against the teacher's (a soft label in [0, 1]): ``−p_T · log p_S − (1 − p_T) · log(1 − p_S)``.
    Its minimum over p_S is at p_S = p_T, where it equals H(p_T); `value_kl_rows` is the excess. Through the sigmoid
    its gradient with respect to the student's win logit is p_S − p_T."""
    p = win_prob.reshape(-1).float().clamp(VALUE_EPS, 1.0 - VALUE_EPS)
    t = teacher_value.reshape(-1).float()
    return -(t * th.log(p) + (1.0 - t) * th.log1p(-p))


def value_kl_rows(win_prob: th.Tensor, teacher_value: th.Tensor) -> th.Tensor:
    """KL(Bernoulli(p_T) ‖ Bernoulli(p_S)) per row = BCE − H(p_T): 0 where the student's win probability is the
    teacher's. The METER (the trained term is the BCE; they differ by a constant of the data)."""
    return value_bce_rows(win_prob, teacher_value) - bernoulli_entropy(teacher_value.reshape(-1).float())


def agreement_rows(logp: th.Tensor, masks_bool: th.Tensor, teacher_logp: th.Tensor
                   ) -> Tuple[th.Tensor, th.Tensor]:
    """``(agree, counted)`` per row, both float 0/1: the student's best legal action IS the teacher's, over the rows
    that are COUNTED: at least two legal actions and the teacher's top-2 gap at least `TIE_EPS`."""
    neg = th.full_like(teacher_logp, float("-inf"))
    tl = th.where(masks_bool, teacher_logp, neg)
    sl = th.where(masks_bool, logp.detach(), neg)
    n_legal = masks_bool.sum(-1)
    top2 = th.topk(tl, k=min(2, tl.shape[-1]), dim=-1).values
    gap = top2[..., 0] - top2[..., -1]                      # inf with one legal action (excluded by n_legal anyway)
    counted = (n_legal >= 2) & (gap >= TIE_EPS)
    agree = (sl.argmax(-1) == tl.argmax(-1)) & counted
    return agree.float(), counted.float()


# ----------------------------------------------------------------------------------------------- the fold
class FoldOut(NamedTuple):
    loss: th.Tensor                  # R1's loss with its PPO terms cancelled and the two teacher terms added
    terms: Dict[str, th.Tensor]      # {"teacher_policy", "teacher_value"}: the live coefficient-weighted terms
    flat: th.Tensor                  # one float32 DEVICE tensor of the micro-batch's meters (`METER_KEYS`)


#: `FoldOut.flat`'s slots.
METER_KEYS = ("policy_kl", "value_kl", "agree_sum", "agree_n", "value_abs_err", "student_brier_sum",
              "teacher_brier_sum", "brier_n")


def fold(teacher: "OnlineTeacher", mo: Any, rollout_data: Any) -> FoldOut:
    """`train()`'s eager-tail fold for ONE micro-batch (module docstring): no forward, no stash read or write. ``mo``
    is R1's `MicroOut`: its masked log-probabilities and its critic values (the win probabilities) are the student's
    side of both terms."""
    tl, tv = getattr(rollout_data, "teacher_logp", None), getattr(rollout_data, "teacher_value", None)
    if tl is None or tv is None:
        raise TeacherError("--online-teacher is on but the rollout buffer has no teacher columns: the collector's "
                           "fill writes them (`agents.training.online_teacher.fill_columns`); this buffer was "
                           "filled without them")
    if mo.logp is None or mo.masks_bool is None:
        raise TeacherError("--online-teacher needs the masked policy's log-probabilities (R1's `MicroOut.logp`); a "
                           "stock sb3 policy has none")
    if not (mo.logp.requires_grad and mo.values.requires_grad):
        raise TeacherError("--online-teacher: R1's log-probabilities or critic values carry no gradient outside the "
                           "region, so the teacher terms would train nothing. Refused rather than run an update "
                           "that only looks like distillation")
    logp, mask = mo.logp.float(), mo.masks_bool
    p = mo.values.reshape(-1).float()
    tv = tv.reshape(-1).float()
    kl = forward_kl_rows(logp, mask, tl)
    bce = value_bce_rows(p, tv)
    t_pi = teacher.policy_coef * kl.mean()
    t_v = teacher.value_coef * bce.mean()
    loss = mo.loss
    for name in CANCELLED_TERMS:
        term = mo.terms.get(name)
        if isinstance(term, th.Tensor):
            loss = loss - term
    loss = loss + t_pi + t_v
    with th.no_grad():
        agree, counted = agreement_rows(logp, mask, tl)
        obs = rollout_data.observations
        wt, wm = obs.get("win_target"), obs.get("win_mask")
        if wt is not None and wm is not None:
            wt, wm = wt.reshape(-1).float(), wm.reshape(-1).float()
            sb, tb, bn = (((p - wt) ** 2) * wm).sum(), (((tv - wt) ** 2) * wm).sum(), wm.sum()
        else:
            sb = tb = bn = p.new_zeros(())
        flat = th.stack([kl.mean(), (bce - bernoulli_entropy(tv)).mean(), agree.sum(), counted.sum(),
                         (p - tv).abs().mean(), sb, tb, bn]).to(th.float32)
    return FoldOut(loss, {"teacher_policy": t_pi, "teacher_value": t_v}, flat)


class Meters:
    """One `train()`'s teacher meters: every micro-batch's trained-term means, and the FIRST pass's held-out sums."""

    def __init__(self) -> None:
        self.policy_kl: List[float] = []
        self.value_kl: List[float] = []
        self.first: Dict[str, List[float]] = {k: [] for k in METER_KEYS}

    def reader(self, epoch: int) -> Callable[[np.ndarray], None]:
        def apply(host: np.ndarray) -> None:
            vals = dict(zip(METER_KEYS, (float(x) for x in host.tolist())))
            self.policy_kl.append(vals["policy_kl"])
            self.value_kl.append(vals["value_kl"])
            if epoch == 0:
                for k, v in vals.items():
                    self.first[k].append(v)
        return apply

    def record(self, logger: Any) -> None:
        """The update's ``teacher/*`` scalars. A sum with no row behind it (no counted row, no finished game in the
        first pass) records nothing: absence is not a zero."""
        if not self.policy_kl:
            return
        logger.record(TAG_POLICY_KL, float(np.mean(self.policy_kl)))
        logger.record(TAG_VALUE_KL, float(np.mean(self.value_kl)))
        f = self.first
        if f["policy_kl"]:
            logger.record(TAG_HELDOUT_KL, float(np.mean(f["policy_kl"])))
            logger.record(TAG_VALUE_ABS_ERR, float(np.mean(f["value_abs_err"])))
        n = float(np.sum(f["agree_n"]))
        logger.record(TAG_HELDOUT_ROWS, n)
        if n > 0:
            logger.record(TAG_HELDOUT_AGREE, float(np.sum(f["agree_sum"])) / n)
        bn = float(np.sum(f["brier_n"]))
        if bn > 0:
            logger.record(TAG_STUDENT_BRIER, float(np.sum(f["student_brier_sum"])) / bn)
            logger.record(TAG_TEACHER_BRIER, float(np.sum(f["teacher_brier_sum"])) / bn)


# ----------------------------------------------------------------------------------------------- the teacher
def sha256_file(path: "str | os.PathLike[str]") -> str:
    h = hashlib.sha256()
    with open(os.fspath(path), "rb") as fh:
        for block in iter(lambda: fh.read(1 << 20), b""):
            h.update(block)
    return h.hexdigest()


def _recorded_config_version(config_path: str) -> Optional[int]:
    """The config version the teacher's run RECORDED (the raw file: `ModelVersion.from_json_file` migrates it)."""
    try:
        with open(config_path, "r", encoding="utf-8") as fh:
            raw = json.load(fh)
        v = raw.get("config_version")
        return int(v) if v is not None else None
    except (OSError, ValueError, TypeError):
        return None


def obs_semantics_gap(config_version: Optional[int]) -> Optional[Dict[str, Any]]:
    """None when a file recorded at ``config_version`` was trained under TODAY's observation semantics; else
    ``{trained, current, changes: [{version, reason}]}`` (`OBS_SEMANTICS_HISTORY`; a version below the first marker,
    or none recorded, reads as trained under an unknown older meaning: ``trained`` None)."""
    from agents.model.model_version.constants import OBS_SEMANTICS_HISTORY, OBS_SEMANTICS_VERSION
    marks = [row[0] for row in OBS_SEMANTICS_HISTORY if config_version is not None and row[0] <= int(config_version)]
    trained = marks[-1] if marks else None
    if trained == OBS_SEMANTICS_VERSION:
        return None
    changes = [{"version": int(row[0]), "reason": str(row[1])} for row in OBS_SEMANTICS_HISTORY
               if trained is None or row[0] > trained]
    return {"trained": trained, "current": int(OBS_SEMANTICS_VERSION), "changes": changes}


class OnlineTeacher:
    """The frozen teacher of one run: its policy (CPU, eval, no gradient), its file's identity and the two
    coefficients. Built ONCE, by `attach`, before the collector declares T2's slots."""

    # @startup_builder: the load is a startup acquisition (an inference-only model: no optimizer, no buffer).
    @startup_builder
    def __init__(self, policy: Any, *, path: str, sha256: str, record: Dict[str, Any], policy_coef: float,
                 value_coef: float) -> None:
        if not (float(policy_coef) >= 0.0 and float(value_coef) >= 0.0) or float(policy_coef) + float(value_coef) <= 0:
            raise TeacherError(f"--online-teacher-policy-coef {policy_coef} / --online-teacher-value-coef {value_coef}: "
                               f"both must be >= 0 and one must be positive")
        self.policy = policy
        self.path = str(path)
        self.sha256 = str(sha256)
        self.record = dict(record)
        self.policy_coef = float(policy_coef)
        self.value_coef = float(value_coef)
        policy.set_training_mode(False)
        for p in policy.parameters():
            p.requires_grad_(False)

    def model_id(self) -> str:
        return f"teacher:{self.sha256[:12]}"


def _n_params(policy: Any) -> int:
    """The policy's trained parameters (each tensor once; the detached ride-along heads, which no forward reads and
    no slot serves, left out)."""
    return int(sum(p.numel() for name, p in policy.named_parameters() if not name.startswith("ridealong.")))


def load_teacher(path: str, sha256: Optional[str], *, student_policy: Any, current_version: Any,
                 oracle_reveal: str = "off", obs_gap: str = "refuse", policy_coef: float = 1.0,
                 value_coef: float = 0.5) -> OnlineTeacher:
    """Load and check the teacher (module docstring). REFUSED, each by name (`TeacherError`):

    * a path that is not one ``.zip`` file (a run directory is not a file, and a hash pins a file);
    * no ``--online-teacher-sha256``, a malformed one, or a file whose bytes hash to something else;
    * a human-replay clone (it enters a run only through ``--human-data``);
    * no ``model_config.json`` beside it, or another architecture signature (`load_foreign_opponent`);
    * another observation width, another action count, another oracle-reveal mode, a critic that is not the
      win-prob critic (the value target must be a win probability), on either side;
    * observation semantics older than today's, unless ``obs_gap`` is ``accept`` (then the gap is recorded).

    NOT refused: another trunk width, depth or token set; another auxiliary-head set; ride-along heads."""
    from agents.model.critic_mode import is_winprob
    from agents.model.snapshot import load_foreign_opponent
    from agents.training.rust_rollout.store import KEY_OBSERVATION
    from utils.human_models import refuse_human_model

    if obs_gap not in OBS_GAP_MODES:
        raise TeacherError(f"--online-teacher-obs-gap {obs_gap!r} is not one of {OBS_GAP_MODES}")
    p = os.path.abspath(os.path.expanduser(str(path)))
    if not (p.endswith(".zip") and os.path.isfile(p)):
        raise TeacherError(f"--online-teacher {path}: not a checkpoint .zip file. Name the file itself: a run "
                           f"directory resolves to whatever the run left on disk, and a hash pins one file")
    if not sha256 or not _SHA256.match(str(sha256).strip().lower()):
        raise TeacherError(f"--online-teacher {path} needs --online-teacher-sha256 <64 lowercase hex digits> (got "
                           f"{sha256!r}): the teacher is named by its bytes, so a restart cannot meet another file")
    want = str(sha256).strip().lower()
    have = sha256_file(p)
    if have != want:
        raise TeacherError(f"--online-teacher {p}: the file's sha256 is {have}, not the declared {want}. The teacher "
                           f"is not the file this run was given (a re-saved, moved or thinned checkpoint)")
    try:
        refuse_human_model(p, "--online-teacher")
    except Exception as exc:                                    # noqa: BLE001 - the guard's own typed error, renamed
        raise TeacherError(str(exc)) from exc
    try:
        model, foreign = load_foreign_opponent(p, current_version, device="cpu")
    except Exception as exc:                                    # noqa: BLE001 - every load failure is this refusal
        raise TeacherError(f"--online-teacher {p} cannot be loaded as a frozen model of this code: {exc}") from exc
    pol = model.policy
    s_obs = student_policy.observation_space.spaces[KEY_OBSERVATION].shape
    t_space = getattr(pol.observation_space, "spaces", {}).get(KEY_OBSERVATION)
    t_obs = None if t_space is None else t_space.shape
    if t_obs != s_obs:
        raise TeacherError(f"--online-teacher {p}: its observation is {t_obs}, the student's {s_obs}. A teacher is "
                           f"served the student's own observation rows, so the two must be the same vector")
    s_act, t_act = int(student_policy.action_space.n), int(pol.action_space.n)
    if t_act != s_act:
        raise TeacherError(f"--online-teacher {p}: it chooses among {t_act} actions, the student among {s_act}")
    t_reveal = str(getattr(foreign, "oracle_reveal", None) or "off")
    if t_reveal != str(oracle_reveal or "off"):
        raise TeacherError(f"--online-teacher {p}: it was trained under --oracle-reveal {t_reveal}, the student runs "
                           f"under {oracle_reveal or 'off'}: the observation's contents differ")
    for who, crit in (("the teacher", getattr(pol, "_critic_mode", getattr(foreign, "critic", None))),
                      ("the student", getattr(student_policy, "_critic_mode", None))):
        if not is_winprob(crit):
            raise TeacherError(f"--online-teacher {p}: {who}'s critic is {crit!r}, not the win-prob critic. The value "
                               f"term regresses one win probability onto the other")
    cfg_dir = os.path.dirname(p)
    cfg = next((os.path.join(d, "model_config.json") for d in (cfg_dir, os.path.dirname(cfg_dir))
                if os.path.exists(os.path.join(d, "model_config.json"))), None)
    recorded_cv = _recorded_config_version(cfg) if cfg else None
    gap = obs_semantics_gap(recorded_cv)
    if gap is not None and obs_gap != "accept":
        marks = ", ".join(str(c["version"]) for c in gap["changes"])
        raise TeacherError(
            f"--online-teacher {p}: it was trained under observation semantics {gap['trained']} (config "
            f"v{recorded_cv}) and this code reads observations at {gap['current']}: {len(gap['changes'])} marker(s) "
            f"moved since ({marks}; `OBS_SEMANTICS_HISTORY`). Under this code the file is not the function that was "
            f"trained and measured. Run the student at the teacher's pin, or pass --online-teacher-obs-gap accept to "
            f"distil the function this code reads (the gap is then recorded in the run's lineage)")
    from agents.training.lineage import checkpoint_num_timesteps
    record = {
        "path": p, "sha256": have, "num_timesteps": checkpoint_num_timesteps(p),
        "config_version": recorded_cv, "arch_signature": str(getattr(foreign, "arch_signature", None)),
        "parameters": _n_params(pol), "d_model": int(getattr(foreign, "d_model", 0) or 0) or None,
        "trunk_layers": int(getattr(foreign, "trunk_layers", 0) or 0) or None,
        "trained_trunk_precision": getattr(foreign, "trunk_precision", None),
        "served_precision": SERVED_PRECISION, "obs_semantics_gap": gap,
        "policy_coef": float(policy_coef), "value_coef": float(value_coef),
        "loss": "policy_coef * KL(teacher || student) over legal actions + value_coef * BCE(student win probability, "
                "teacher win probability); R1's policy-gradient, entropy and outcome terms cancelled",
    }
    return OnlineTeacher(pol, path=p, sha256=have, record=record, policy_coef=policy_coef, value_coef=value_coef)


def active(model: Any) -> Optional[OnlineTeacher]:
    """The run's teacher, or None (OFF)."""
    return getattr(model, "_online_teacher", None)


def attach(model: Any, args: Any, *, current_version: Any, model_path: Optional[str], same_run: bool,
           say: Callable[[str], None] = print) -> Optional[OnlineTeacher]:
    """STARTUP (after the load and `apply_training_hparams`, after `magnet.attach`, before the collector): load the
    run's teacher and hold it as ``model._online_teacher``; None when ``--online-teacher`` is unset.

    REFUSED beside `load_teacher`'s list: a FORK (stage A is a fresh student; extend it by resuming the same run, and
    hand it over by forking WITHOUT the flag); an active magnet (the anchor is the next phase); the advantage filter
    (`--adv-filter-fraction` < 1: it ranks rows by a quantity this phase does not train)."""
    path = getattr(args, "online_teacher", None)
    sha = getattr(args, "online_teacher_sha256", None)
    if not path:
        if sha:
            raise TeacherError("--online-teacher-sha256 without --online-teacher: there is no file to check")
        model._online_teacher = None
        return None
    if model_path and not same_run:
        raise TeacherError(f"--online-teacher on a FORK of {model_path} is refused: distillation (GROW-1 stage A) is "
                           f"a FRESH student. Extend a distillation by resuming its own run; hand it over to PPO by "
                           f"forking its checkpoint WITHOUT --online-teacher (designs/training/online_teacher.md)")
    from agents.training import magnet as _magnet
    if _magnet.is_active(model):
        raise TeacherError("--online-teacher with an active magnet (--magnet-kl-coef > 0) is refused: the anchor is "
                           "the phase AFTER distillation, on a fork of the distilled checkpoint")
    if float(getattr(model, "adv_filter_fraction", 1.0) or 1.0) < 1.0:
        raise TeacherError(f"--online-teacher with --adv-filter-fraction {float(model.adv_filter_fraction):g} is "
                           f"refused: the filter ranks rows by an advantage this phase does not train on (every row "
                           f"carries a teacher target). Filter the PPO phases, on the fork")
    vf = float(getattr(model, "vf_coef", 0.5))
    pc = getattr(args, "online_teacher_policy_coef", None)
    vc = getattr(args, "online_teacher_value_coef", None)
    teacher = load_teacher(str(path), sha, student_policy=model.policy, current_version=current_version,
                           oracle_reveal=str(getattr(args, "oracle_reveal", None) or "off"),
                           obs_gap=str(getattr(args, "online_teacher_obs_gap", None) or "refuse"),
                           policy_coef=1.0 if pc is None else float(pc), value_coef=vf if vc is None else float(vc))
    student_precision = str(getattr(args, "trunk_precision", None) or "fp32")
    teacher.record["student_parameters"] = _n_params(model.policy)
    teacher.record["student_trunk_precision"] = student_precision
    model._online_teacher = teacher
    args._online_teacher_record = dict(teacher.record)           # `run_io._run_lineage` writes it once
    r = teacher.record
    gap = r["obs_semantics_gap"]
    say(f"🎓 [TEACHER] --online-teacher {teacher.path} (sha256 {teacher.sha256[:16]}…, step "
        f"{r['num_timesteps'] if r['num_timesteps'] is not None else '?'}, {r['parameters']:,} parameters, config "
        f"v{r['config_version']}) teaches this student ({r['student_parameters']:,} parameters) ON THE STUDENT'S OWN "
        f"GAMES: loss = {teacher.policy_coef:g} · KL(teacher ‖ student) over the legal actions + "
        f"{teacher.value_coef:g} · BCE(student win probability, teacher win probability) + the auxiliary terms. PPO's "
        f"policy-gradient, entropy and outcome terms are SCORED, not trained. The teacher is served {SERVED_PRECISION} "
        f"by one extra T2 slot (it trained at {r['trained_trunk_precision'] or 'an unrecorded precision'}); the "
        f"student trains at {student_precision}."
        + (f" ⚠️ OBSERVATION-SEMANTICS GAP ACCEPTED: the teacher trained at marker {gap['trained']}, this code reads "
           f"{gap['current']} ({len(gap['changes'])} markers moved): the student learns the function THIS code reads."
           if gap else ""))
    return teacher


def recorded_teacher(model_dir: str) -> Optional[Dict[str, Any]]:
    """The teacher block the run's IMMUTABLE lineage recorded (``metadata.json`` ``lineage.online_teacher``), or None
    (a run that never distilled, or no metadata yet)."""
    try:
        with open(os.path.join(os.fspath(model_dir), "metadata.json"), "r", encoding="utf-8") as fh:
            meta = json.load(fh)
    except (OSError, ValueError):
        return None
    block = (meta.get("lineage") or {}).get("online_teacher") if isinstance(meta, dict) else None
    return dict(block) if isinstance(block, dict) else None


def check_recorded(model: Any, model_dir: str) -> None:
    """A SAME-RUN restart keeps the phase the run recorded. REFUSED: a run that recorded a teacher restarted without
    one (it would silently turn into PPO), with another file's bytes, or with other coefficients; and a run that
    recorded none restarted with one (`attach` refuses that as the fork it is not, but a typed flag reaches here)."""
    rec, now = recorded_teacher(model_dir), active(model)
    if rec is None and now is None:
        return
    if rec is None:
        raise TeacherError(f"--online-teacher on a restart of {model_dir}, whose record holds no teacher: a run does "
                           f"not start distilling in the middle. Start a fresh student")
    if now is None:
        raise TeacherError(f"{model_dir} recorded a teacher (sha256 {str(rec.get('sha256'))[:16]}…) and this restart "
                           f"has none: it would silently continue as PPO. Restart with the run's own flags; hand the "
                           f"checkpoint over to PPO by FORKING it")
    moved = [f"{k}: recorded {rec.get(k)!r}, now {now.record.get(k)!r}"
             for k in ("sha256", "policy_coef", "value_coef") if rec.get(k) != now.record.get(k)]
    if moved:
        raise TeacherError(f"a restart of {model_dir} changes its distillation ({'; '.join(moved)}): the teacher and "
                           f"the two coefficients are the run's, fixed at its first start")


# ----------------------------------------------------------------------------------------------- the collector's side
def fill_columns(svc: Any, slot: int, buf: Any) -> Tuple[np.ndarray, np.ndarray]:
    """``(teacher_logp [n_steps, n_envs, n_actions] f32 with 0.0 on illegal entries, teacher_value [n_steps, n_envs]
    f32)`` for every row of the filled buffer: T2's teacher ``slot`` on the rows' own observations and masks, in
    flushes of at most the declared arena. Called at the FILL, on the main thread."""
    from agents.inference.service.spec import Priority
    from agents.training.rust_rollout.store import KEY_OBSERVATION

    n_steps, n_envs = int(buf.buffer_size), int(buf.n_envs)
    n = n_steps * n_envs
    obs = buf.observations[KEY_OBSERVATION].reshape(n, -1)
    mask = buf.action_masks.reshape(n, -1)
    legal = mask.astype(bool)
    step = max(1, int(svc.spec.max_rows_per_flush))
    logp = np.zeros((n, legal.shape[1]), dtype=np.float32)
    value = np.zeros((n,), dtype=np.float32)
    for s in range(0, n, step):
        e = min(n, s + step)
        t = svc.submit(int(slot), obs[s:e], mask[s:e], Priority.ROLLOUT)
        svc.flush()
        lp, v, _g = t.host()
        np.copyto(logp[s:e], lp, where=legal[s:e])
        value[s:e] = np.asarray(v, dtype=np.float32).reshape(-1)
    if not np.isfinite(logp).all():
        raise NonFiniteLearnerError("the teacher's log-probabilities are not finite on a legal action (T2's teacher "
                                    "slot): the distillation term would poison the update")
    if not (np.isfinite(value).all() and float(value.min(initial=0.0)) >= 0.0 and float(value.max(initial=0.0)) <= 1.0):
        raise NonFiniteLearnerError("the teacher's value is not a probability in [0, 1] on every row (T2's teacher "
                                    "slot): the value term would regress a win probability onto something else")
    return logp.reshape(n_steps, n_envs, -1), value.reshape(n_steps, n_envs)


def fill(svc: Any, slot: int, model: Any) -> None:
    """`RustCollector._fill`'s step: write the buffer's two teacher columns and record the pass's wall time."""
    if active(model) is None:
        raise TeacherError("the collector declares a teacher slot but the learner holds no teacher (`attach` did not "
                           "run)")
    t0 = time.perf_counter()
    model.rollout_buffer.teacher_logp, model.rollout_buffer.teacher_value = fill_columns(svc, slot,
                                                                                         model.rollout_buffer)
    logger = getattr(model, "_logger", None)
    if logger is not None:
        logger.record(TAG_FORWARD_MS, 1000.0 * (time.perf_counter() - t0))


def validate_decl(*, teacher: bool, magnet: bool, fork: Any, overlap: bool) -> None:
    """Refuse a collector declaration the teacher's columns cannot serve (`RustEnvDecl.__post_init__`)."""
    if not teacher:
        return
    if fork is not None:
        raise ValueError("RustEnvDecl: --online-teacher cannot combine with the fork arm (--fork-fraction > 0): the "
                         "teacher's columns are defined for the buffer's played rows only")
    if overlap:
        raise ValueError("RustEnvDecl: --online-teacher cannot combine with --overlap-collect: the teacher's pass runs "
                         "on the main thread at the fill, while the overlap's worker owns the T2 flush")
    if magnet:
        raise ValueError("RustEnvDecl: --online-teacher cannot combine with an active magnet: the anchor is the phase "
                         "after distillation")


# ----------------------------------------------------------------------------------------------- the stop measure
class StopVerdict(NamedTuple):
    stop: bool
    reason: str
    recent: Optional[float]
    earlier: Optional[float]
    gain: Optional[float]


def stop_measure(points: Sequence[Tuple[int, float]], *, window_steps: int, min_gain: float,
                 cap_steps: int) -> StopVerdict:
    """THE REGISTERED STOP RULE of a distillation, a pure function of the run's ``teacher/heldout_agree`` points
    ``(step, value)`` (raw readings, never an EMA: a trend fitted through an EMA reads noise as a rise).

    * ``recent``  = the mean over the last ``window_steps`` env steps (steps in ``(last − W, last]``);
    * ``earlier`` = the mean over the window before it (``(last − 2W, last − W]``);
    * STOP ``plateau`` when both windows hold a reading and ``recent − earlier < min_gain``;
    * STOP ``cap`` when the last reading is at or past ``cap_steps``, whatever the trend;
    * else CONTINUE. Fewer than two full windows of readings is CONTINUE (``too few readings``), never a stop.

    It says when teaching has stopped paying on the meter it reads. It is not a strength verdict: agreement and
    strength have come apart before (ledger L04499), so the hand-over is licensed by the cross, not by this."""
    if int(window_steps) <= 0 or int(cap_steps) <= 0 or not float(min_gain) >= 0.0:
        raise ValueError("stop_measure: window_steps and cap_steps must be positive and min_gain >= 0")
    pts = sorted((int(s), float(v)) for s, v in points)
    if not pts:
        return StopVerdict(False, "no reading", None, None, None)
    last = pts[-1][0]
    w = int(window_steps)
    rec = [v for s, v in pts if last - w < s <= last]
    ear = [v for s, v in pts if last - 2 * w < s <= last - w]
    recent = float(np.mean(rec)) if rec else None
    earlier = float(np.mean(ear)) if ear else None
    gain = (recent - earlier) if (recent is not None and earlier is not None) else None
    if last >= int(cap_steps):
        return StopVerdict(True, "cap", recent, earlier, gain)
    if gain is None or pts[0][0] > last - 2 * w + w // 2:
        return StopVerdict(False, "too few readings", recent, earlier, gain)
    if gain < float(min_gain):
        return StopVerdict(True, "plateau", recent, earlier, gain)
    return StopVerdict(False, "rising", recent, earlier, gain)


class HandoverVerdict(NamedTuple):
    ok: bool
    reason: str
    student_brier: Optional[float]
    teacher_brier: Optional[float]
    excess: Optional[float]


def handover_check(student: Sequence[Tuple[int, float]], teacher: Sequence[Tuple[int, float]], *, window_steps: int,
                   max_excess: float) -> HandoverVerdict:
    """IS THE STUDENT'S CRITIC FIT TO DRIVE PPO? A pure function of the run's ``teacher/student_brier_outcome`` and
    ``teacher/teacher_brier_outcome`` points: both are Brier scores against the REAL outcomes of the student's own
    games, on the SAME rows of the same rollouts, in the first pass. Over the last ``window_steps`` env steps:

        excess = mean(student Brier) − mean(teacher Brier)        PASS iff excess <= max_excess

    The teacher's own Brier on those rows is the yardstick, so the bar needs no absolute level: it asks that the
    critic PPO inherits predicts the student's real results no worse than the teacher's does, within ``max_excess``.
    HOLD (never a pass) when either series has no reading in the window or the two windows hold different steps."""
    if int(window_steps) <= 0 or not float(max_excess) >= 0.0:
        raise ValueError("handover_check: window_steps must be positive and max_excess >= 0")
    s, t = dict((int(a), float(b)) for a, b in student), dict((int(a), float(b)) for a, b in teacher)
    if not s or not t:
        return HandoverVerdict(False, "no reading", None, None, None)
    last = max(max(s), max(t))
    ss = {k: v for k, v in s.items() if last - int(window_steps) < k <= last}
    tt = {k: v for k, v in t.items() if last - int(window_steps) < k <= last}
    if not ss or set(ss) != set(tt):
        return HandoverVerdict(False, "the two series do not cover the same updates in the window", None, None, None)
    sb, tb = float(np.mean(list(ss.values()))), float(np.mean(list(tt.values())))
    excess = sb - tb
    ok = excess <= float(max_excess)
    return HandoverVerdict(ok, "calibrated" if ok else "the student's critic is behind the teacher's on real outcomes",
                           sb, tb, excess)
