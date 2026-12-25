"""The learner's ROLLOUT BUFFER — ours (`gen3_owned_rollout_buffer_v1`; `designs/endstate/design_own_ppo_loop.md` §3.3).

Until deletion pass U4 the learner's buffer was sb3-contrib's ``MaskableDictRolloutBuffer``. This is that
buffer, written out OPERATION FOR OPERATION for the one layout the learner uses — a ``Dict`` observation
of ``Box`` (or ``MultiBinary``) spaces, each stored at its own shape, and a ``Discrete`` action — so the K9 learner golden (which fills it from the pinned
rollout and runs one ``train()``) is bit-identical. Any other layout is REFUSED at construction, never
approximated.

THE CONTRACT ``train()`` and the K9 golden rest on (each property is load-bearing):

* **Storage**: host ``numpy`` arrays, ``[buffer_size, n_envs, ...]`` until the first ``get()``: one array per
  observation key (the key's own dtype), ``actions`` (``[.., 1]``, the action space's dtype), ``rewards`` /
  ``returns`` / ``episode_starts`` / ``values`` / ``log_probs`` / ``advantages`` (float32), ``action_masks``
  (``[.., n_actions]``, float32, ones until written). ``reset()`` re-allocates every one of them.
  The writers are the Rust collector's two fills (``rust_rollout/store.py``: ``_copy_rows`` writes the
  arrays in place, then ``pos`` / ``full``) and, in tests, the toy collector's ``add``.
* **``get(batch_size)``**: ONE ``np.random.permutation(buffer_size * n_envs)`` from the GLOBAL numpy RNG
  per call (one call per epoch), drawn BEFORE the flatten; the first call flattens every array in place
  (axes 0/1 swapped, so a flat row index is ``env * buffer_size + step``); then consecutive
  ``batch_size`` slices of the permutation, each served by ``_get_samples``. `device_batches` replaces
  ``_get_samples`` / ``get`` on the INSTANCE for one update and depends on exactly this shape.
* **``_get_samples``**: a ``th.tensor`` COPY of each field's rows on the buffer's device — values,
  log-probs, advantages and returns flattened to 1-D, the masks reshaped to ``[-1, n_actions]`` — as a
  `RolloutSamples`.
* **The X14 importance weights** (``is_weights``, `gen3_overlap_norm_then_weight_v1`): ``None`` after every
  ``reset()``; a decoupled-PPO update under ``--overlap-collect`` writes them (``[buffer_size, n_envs]`` float32,
  `rust_rollout.overlap.proximal_transform`) BESIDE the raw advantages, never into them. While present they ride
  ``get()`` like a ``FLAT`` array (`flat_fields`) and each micro-batch carries its rows' weights as
  ``RolloutSamples.is_weights``; absent (every serial run) the buffer and its micro-batches are exactly as above.
* **The magnet column** (``magnet_logp``, `gen3_magnet_kl_v1`, `agents.training.magnet`): ``None`` after every
  ``reset()``; under ``--magnet-kl-coef > 0`` the collector's fill writes the magnet's masked log-probabilities of
  every row (``[buffer_size, n_envs, n_actions]`` float32, 0.0 on illegal entries). While present it rides ``get()``
  like a ``FLAT`` array and each micro-batch carries its rows as ``RolloutSamples.magnet_logp``.
* **The row subset** (``row_subset``, `gen3_adv_filter_v1`, `instrumented_ppo.adv_filter`): ``None`` after every
  ``reset()`` and in every run that leaves ``--adv-filter-fraction`` at 1.0. While set (flat row indices in
  ``get()``'s env-major layout, a whole number of micro-batches), ``get()`` permutes THOSE rows instead of all of
  them: one ``np.random.permutation(len(row_subset))`` per call. No array is touched, so every served row carries
  its own advantage, return, value, log-prob, mask and observation exactly as stored.
* **The teacher columns** (``teacher_logp``, ``teacher_value``, `gen3_online_teacher_v1`,
  `agents.training.online_teacher`): ``None`` after every ``reset()``; under ``--online-teacher`` the collector's
  fill writes the teacher's masked log-probabilities (the magnet column's layout) and its win probability
  (``[buffer_size, n_envs]`` float32) of every row. Always written together; they ride ``get()`` the same way.
* **Window GAE** (``compute_returns_and_advantage``, the fixed-window trigger's fill and the toy
  collector): sb3's arithmetic, step for step, with ``returns = advantages + values``. The complete-game
  fill computes its own per game (``store.game_gae``, the same operations) and writes the arrays.

It stays on the HOST, deliberately: a device-resident buffer (the design's first sketch) would undo the
staged micro-batch path `device_batches` chose for memory — ~2 micro-batches on the card instead of the
whole flattened buffer (`gen3_device_batch_mode_v1`).
"""
from __future__ import annotations

from typing import Any, Dict, Iterator, NamedTuple, Optional, Tuple

import numpy as np
import torch as th
from gymnasium import spaces


class RolloutSamples(NamedTuple):
    """One micro-batch, as ``train()`` reads it (sb3-contrib's ``MaskableDictRolloutBufferSamples`` fields)."""

    observations: Dict[str, th.Tensor]
    actions: th.Tensor
    old_values: th.Tensor
    old_log_prob: th.Tensor
    advantages: th.Tensor
    returns: th.Tensor
    action_masks: th.Tensor
    #: X14's per-row truncated importance weight w = min(pi_prox / mu, cap) (`gen3_overlap_norm_then_weight_v1`):
    #: None unless a decoupled-PPO update wrote ``RolloutBuffer.is_weights``. Not one of sb3's fields.
    is_weights: Optional[th.Tensor] = None
    #: The magnet's masked log-probabilities of these rows, ``[batch, n_actions]`` (`gen3_magnet_kl_v1`): None unless
    #: the collector filled ``RolloutBuffer.magnet_logp`` (`--magnet-kl-coef > 0`). Not one of sb3's fields.
    magnet_logp: Optional[th.Tensor] = None
    #: The online teacher's masked log-probabilities ``[batch, n_actions]`` and win probability ``[batch]`` of these
    #: rows (`gen3_online_teacher_v1`): None unless the collector filled them (`--online-teacher`). Not sb3 fields.
    teacher_logp: Optional[th.Tensor] = None
    teacher_value: Optional[th.Tensor] = None


class RolloutBufferLayoutError(TypeError):
    """A buffer was asked for a layout the learner never uses (named)."""


def get_device(device: Any = "auto") -> th.device:
    """sb3's ``get_device``: ``"auto"`` is cuda; a cuda request on a box without one is the cpu."""
    if device == "auto":
        device = "cuda"
    device = th.device(device)
    if device.type == th.device("cuda").type and not th.cuda.is_available():
        return th.device("cpu")
    return device


class RolloutBuffer:
    """See the module docstring. The constructor's signature is the one sb3's ``_setup_model`` calls
    (``rollout_buffer_class(n_steps, obs_space, act_space, device, gamma=, gae_lambda=, n_envs=)``)."""

    #: The flat per-row arrays beside the observation dict, in the order ``get()`` flattens them.
    FLAT = ("actions", "values", "log_probs", "advantages", "returns", "action_masks")
    #: The flat per-row array a decoupled-PPO update adds (module docstring); flattened only while present.
    IS_WEIGHTS = "is_weights"
    #: The per-row array the magnet adds (module docstring); flattened only while present.
    MAGNET_LOGP = "magnet_logp"
    #: The two per-row arrays the online teacher adds (`agents.training.online_teacher`); flattened only while present.
    TEACHER_LOGP = "teacher_logp"
    TEACHER_VALUE = "teacher_value"

    observations: Dict[str, np.ndarray]
    is_weights: Optional[np.ndarray]
    magnet_logp: Optional[np.ndarray]
    teacher_logp: Optional[np.ndarray]
    teacher_value: Optional[np.ndarray]
    #: The rows ``get()`` serves (module docstring); None = every row. Not a per-row array: never flattened. A
    #: class default too, so a buffer restored from an older pickle serves every row.
    row_subset: Optional[np.ndarray] = None

    def __init__(self, buffer_size: int, observation_space: Any, action_space: Any, device: Any = "auto",
                 gae_lambda: float = 1, gamma: float = 0.99, n_envs: int = 1):
        if not isinstance(observation_space, spaces.Dict):
            raise RolloutBufferLayoutError(f"RolloutBuffer stores a Dict observation, not {type(observation_space).__name__}")
        bad = {k: type(sp).__name__ for k, sp in observation_space.spaces.items()
               if not isinstance(sp, (spaces.Box, spaces.MultiBinary))}
        if bad:
            raise RolloutBufferLayoutError(f"RolloutBuffer stores Box / MultiBinary observation keys only; not {bad}")
        if not isinstance(action_space, spaces.Discrete):
            raise RolloutBufferLayoutError(f"RolloutBuffer stores a Discrete action, not {type(action_space).__name__}")
        self.buffer_size = buffer_size
        self.observation_space = observation_space
        self.action_space = action_space
        self.obs_shape = {k: tuple(sp.shape) for k, sp in observation_space.spaces.items()}
        self.action_dim = 1
        self.pos = 0
        self.full = False
        self.device = get_device(device)
        self.n_envs = n_envs
        self.gae_lambda = gae_lambda
        self.gamma = gamma
        self.generator_ready = False
        self.reset()

    # ------------------------------------------------------------------ storage
    def reset(self) -> None:
        """Re-allocate every array at ``[buffer_size, n_envs, ...]``; ``pos`` 0, not full, not flattened."""
        self.mask_dims = int(self.action_space.n)
        self.action_masks = np.ones((self.buffer_size, self.n_envs, self.mask_dims), dtype=np.float32)
        self.observations = {}
        for key, shape in self.obs_shape.items():
            self.observations[key] = np.zeros((self.buffer_size, self.n_envs, *shape),
                                              dtype=self.observation_space[key].dtype)
        self.actions = np.zeros((self.buffer_size, self.n_envs, self.action_dim), dtype=self.action_space.dtype)
        self.rewards = np.zeros((self.buffer_size, self.n_envs), dtype=np.float32)
        self.returns = np.zeros((self.buffer_size, self.n_envs), dtype=np.float32)
        self.episode_starts = np.zeros((self.buffer_size, self.n_envs), dtype=np.float32)
        self.values = np.zeros((self.buffer_size, self.n_envs), dtype=np.float32)
        self.log_probs = np.zeros((self.buffer_size, self.n_envs), dtype=np.float32)
        self.advantages = np.zeros((self.buffer_size, self.n_envs), dtype=np.float32)
        self.is_weights = None
        self.magnet_logp = None
        self.row_subset = None
        self.teacher_logp = None
        self.teacher_value = None
        self.generator_ready = False
        self.pos = 0
        self.full = False

    def flat_fields(self) -> Tuple[str, ...]:
        """``FLAT``, plus ``is_weights`` while a decoupled-PPO update has written them and ``magnet_logp`` while
        the collector has filled it."""
        return (self.FLAT + ((self.IS_WEIGHTS,) if self.is_weights is not None else ())
                + ((self.MAGNET_LOGP,) if self.magnet_logp is not None else ())
                + ((self.TEACHER_LOGP, self.TEACHER_VALUE) if self.teacher_logp is not None else ()))

    def size(self) -> int:
        return self.buffer_size if self.full else self.pos

    def add(self, obs: Dict[str, np.ndarray], action: np.ndarray, reward: np.ndarray, episode_start: np.ndarray,
            value: th.Tensor, log_prob: th.Tensor, action_masks: Optional[np.ndarray] = None) -> None:
        """Write one vector step at ``pos`` (the toy collector's writer; the Rust fills write the arrays)."""
        if action_masks is not None:
            self.action_masks[self.pos] = action_masks.reshape((self.n_envs, self.mask_dims))
        if len(log_prob.shape) == 0:
            log_prob = log_prob.reshape(-1, 1)
        for key in self.observations.keys():
            self.observations[key][self.pos] = np.array(obs[key])
        action = action.reshape((self.n_envs, self.action_dim))
        self.actions[self.pos] = np.array(action)
        self.rewards[self.pos] = np.array(reward)
        self.episode_starts[self.pos] = np.array(episode_start)
        self.values[self.pos] = value.clone().cpu().numpy().flatten()
        self.log_probs[self.pos] = log_prob.clone().cpu().numpy()
        self.pos += 1
        if self.pos == self.buffer_size:
            self.full = True

    # ------------------------------------------------------------------ window GAE
    def compute_returns_and_advantage(self, last_values: th.Tensor, dones: np.ndarray) -> None:
        """GAE(λ) over the window, bootstrapping each env's last row with ``last_values`` unless ``dones``;
        ``returns = advantages + values`` (the TD(λ) target)."""
        last_values = last_values.clone().cpu().numpy().flatten()  # type: ignore[assignment]
        last_gae_lam: Any = 0
        for step in reversed(range(self.buffer_size)):
            if step == self.buffer_size - 1:
                next_non_terminal = 1.0 - dones.astype(np.float32)
                next_values = last_values
            else:
                next_non_terminal = 1.0 - self.episode_starts[step + 1]
                next_values = self.values[step + 1]
            delta = self.rewards[step] + self.gamma * next_values * next_non_terminal - self.values[step]
            last_gae_lam = delta + self.gamma * self.gae_lambda * next_non_terminal * last_gae_lam
            self.advantages[step] = last_gae_lam
        self.returns = self.advantages + self.values

    # ------------------------------------------------------------------ reading
    @staticmethod
    def swap_and_flatten(arr: np.ndarray) -> np.ndarray:
        """``[n_steps, n_envs, ...]`` -> ``[n_envs * n_steps, ...]`` (env-major), a trailing 1 for a 2-D array."""
        shape = arr.shape
        if len(shape) < 3:
            shape = (*shape, 1)
        return arr.swapaxes(0, 1).reshape(shape[0] * shape[1], *shape[2:])

    def get(self, batch_size: Optional[int] = None) -> Iterator[RolloutSamples]:
        """One epoch's micro-batches (module docstring: the permutation is drawn FIRST, then the flatten)."""
        assert self.full, ""
        if self.row_subset is None:
            indices = np.random.permutation(self.buffer_size * self.n_envs)
        else:           # gen3_adv_filter_v1: the kept rows only, in a fresh random order
            indices = self.row_subset[np.random.permutation(len(self.row_subset))]
        if not self.generator_ready:
            for key, obs in self.observations.items():
                self.observations[key] = self.swap_and_flatten(obs)
            for tensor in self.flat_fields():
                self.__dict__[tensor] = self.swap_and_flatten(self.__dict__[tensor])
            self.generator_ready = True
        n_rows = len(indices)
        if batch_size is None:
            batch_size = n_rows
        start_idx = 0
        while start_idx < n_rows:
            yield self._get_samples(indices[start_idx: start_idx + batch_size])
            start_idx += batch_size

    def to_torch(self, array: np.ndarray, copy: bool = True) -> th.Tensor:
        if copy:
            return th.tensor(array, device=self.device)
        return th.as_tensor(array, device=self.device)

    def _get_samples(self, batch_inds: np.ndarray, env: Any = None) -> RolloutSamples:
        return RolloutSamples(
            observations={key: self.to_torch(obs[batch_inds]) for (key, obs) in self.observations.items()},
            actions=self.to_torch(self.actions[batch_inds]),
            old_values=self.to_torch(self.values[batch_inds].flatten()),
            old_log_prob=self.to_torch(self.log_probs[batch_inds].flatten()),
            advantages=self.to_torch(self.advantages[batch_inds].flatten()),
            returns=self.to_torch(self.returns[batch_inds].flatten()),
            action_masks=self.to_torch(self.action_masks[batch_inds].reshape(-1, self.mask_dims)),
            is_weights=(None if self.is_weights is None
                        else self.to_torch(self.is_weights[batch_inds].flatten())),
            magnet_logp=(None if self.magnet_logp is None
                         else self.to_torch(self.magnet_logp[batch_inds].reshape(-1, self.mask_dims))),
            teacher_logp=(None if self.teacher_logp is None
                          else self.to_torch(self.teacher_logp[batch_inds].reshape(-1, self.mask_dims))),
            teacher_value=(None if self.teacher_logp is None
                           else self.to_torch(self.teacher_value[batch_inds].flatten())),
        )
