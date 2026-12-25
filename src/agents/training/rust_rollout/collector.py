"""THE HOST LOOP — the trainer's rollout on the Rust env core (M5 Lane G; package docstring).

One host STEP:

1. p2's POLICY rows are submitted to their T2 slots (Lane E's ``PolicyOpponentServer.submit``); an
   EXTERNAL route's p2 (a harness only) is answered by the caller's function;
2. the trainee's rows (every env with ``need[:, 0]``) are submitted to the trainee's T2 slot — the SAME
   flush serves both (T2 lanes replay the slots concurrently);
3. ONE ``flush``;
4. p2's actions (greedy, or the route's sample); the trainee's action is the KEYED DRAW
   (``keyed_draw``: key = (run seed, trainee stream, env, episode, dec_n)) from the served log-probs,
   its behaviour log-prob μ(a|s) and V(s) are kept, and the row is written into the arena WITH the
   policy version T2 served;
5. ``core.step()``;
6. every env whose game ended closes its game (reward, the raw flags, the learner's re-label, the
   outcome, a tie vs the stall forfeit — F-LD-4), and every env whose ``episode`` MOVED is re-staged:
   its next route (Lane E's ``after_op``, F-LE-4), teams and seed (``teams.TeamStager``).

THE FORK PHASE (``COLLECT_PHASES``; declared only with ``--fork-fraction > 0``, ``fork.py``): after the
trigger fires and BEFORE the fill, the fork arm branches contested decisions of the games that ended since
its last pass and inserts each branch game into the completed-game FIFO right after its parent. It is the
Rust core's equivalent of the Python core's post-collect window (the win-prob labels → PBRS →
frozen-φ, in callbacks and ``RolloutProbes``; the Python core's fork-arm callback is deleted): on this core the labels and GAE are
already per game, and the fork must precede the fill because the update's buffer has a fixed shape.

``collect`` repeats host steps until the trigger fires, firing the training callbacks' ``step`` event (``loop_callbacks``) once per ``n_envs``
trainee decisions (a "vec step"; every step-counted cadence compares ``num_timesteps`` against a
boundary, so a ragged host step does not move it), then fills the learner's buffer. ``after_update`` LOADS the new weights into T2 (a
declared in-place load, parity-verified) and bumps the version; with PER-GAME VERSION PINNING
(declared, OFF by default) the new weights go to a FREE trainee slot and every game in progress
keeps the slot — the version — it started with.

THE DECLARED LIFECYCLE: ``startup`` (the caller) builds the core (``Core::new`` validates every team
of the table by use), T2 (compiles, captures, parity) and the arena; then nothing is acquired.
``check_lifecycle`` reads every ``*_after_freeze`` counter (core + T2) after each update and raises
`LifecycleViolation` on a non-zero one (T2's reserved-byte growth, the one acquisition visible
under ``expandable_segments``, is counted and warned instead — ``reserved_growth``); a process-front-end RESPAWN is the one counted steady-state
event, allowed up to a DECLARED budget (F-LB-1) — its games are cut, the core is RESET.
"""
from __future__ import annotations

import time
from dataclasses import dataclass, field
from typing import Any, Callable, Dict, List, Mapping, Optional, Sequence, Tuple

import numpy as np

from agents.training import keyed_draw as KD
from agents.training.rust_rollout import store as S
from agents.training.rust_rollout.teams import TeamStager
from agents.training.rust_rollout.trigger import TriggerError


#: The collector's phases, in order (``collect``). ``fork`` exists only when the fork arm is declared
#: (``--fork-fraction > 0``, ``rust_rollout/fork.py``; ``designs/training/forks.md`` §14.2): it runs AFTER the
#: trigger fires and BEFORE the fill, because a branch game joins the completed-game FIFO beside its parent.
COLLECT_PHASES = ("play", "fork", "fill")


#: T2's FATAL lifecycle counters (any non-zero one raises) and its COUNTED reserved-growth pair
#: (``gen3_t2_reserved_after_freeze_v1``; reported, fatal only once armed).
T2_LIFECYCLE_KEYS = ("compiles_after_freeze", "captures_after_freeze", "cuda_segments_after_freeze")
T2_RESERVED_KEYS = ("cuda_reserved_bytes_after_freeze", "cuda_reserved_growths_after_freeze")


class LifecycleViolation(S.CollectorError):
    """A resource acquired after the freeze (a non-zero ``*_after_freeze`` counter), or a respawn
    beyond the declared budget."""


@dataclass
class CollectorConfig:
    n_envs: int
    trigger: Any                          # SampleTrigger
    gamma: float
    gae_lambda: float
    run_seed: int
    turn_limit: int
    capacity: int
    max_game_rows: int
    label_keys: Tuple[str, ...]
    respawn_budget: int = 0
    victory_value: float = 1.0
    fork: bool = False                    # the fork arm is declared (the arena tracks turns + branch rows)


@dataclass
class CollectorStats:
    host_steps: int = 0
    trainee_decisions: int = 0
    p2_policy_decisions: int = 0
    p2_external_decisions: int = 0
    games_ended: int = 0
    games_cut: int = 0
    quarantines: int = 0
    respawns: int = 0
    updates: int = 0
    near_boundary: int = 0
    seconds: Dict[str, float] = field(default_factory=lambda: {
        "submit": 0.0, "flush": 0.0, "gpu_wait": 0.0, "opp_draw": 0.0, "draw": 0.0, "write": 0.0, "core": 0.0,
        "post": 0.0, "fill": 0.0})


class RustCollector:
    """See the module docstring. ``core`` is a started ``FfiCore`` / ``ProcCore`` whose spec declared
    ``plan.spec_rows(...)`` as its opponents; ``svc`` a STARTED inference service; ``trainee_slots``
    the global T2 slots of the trainee (``--trainee-slots``, 1 by default); ``opponents`` Lane E's
    ``RustEnvOpponents``; ``server`` its ``PolicyOpponentServer`` (None when no policy route);
    ``external_p2(cols, envs) -> actions`` answers p2 on an EXTERNAL route (harnesses only)."""

    def __init__(self, cfg: CollectorConfig, *, core: Any, obs_space: Any, svc: Any, trainee_slots: Sequence[int],
                 opponents: Any, server: Any, stager: TeamStager,
                 external_p2: Optional[Callable[[Mapping[str, np.ndarray], np.ndarray], np.ndarray]] = None):
        from agents.inference.service.reserved_growth import ReservedGrowthWatch
        from agents.training.reward_term_stats import RewardTermAccumulator

        self.cfg = cfg
        self._t2_reserved = ReservedGrowthWatch("the rollout collector's lifecycle check: T2")
        self.n = int(cfg.n_envs)
        self.core, self.svc = core, svc
        self.cols = core.cols
        if int(core.n) != self.n:
            raise S.CollectorError(f"the core declares {core.n} envs, the collector {self.n}")
        self.trainee_slots = [int(s) for s in trainee_slots]
        if not self.trainee_slots:
            raise S.CollectorError("the collector needs at least one trainee slot")
        self.opponents, self.server, self.stager = opponents, server, stager
        self.external_p2 = external_p2
        self.obs_space = obs_space
        self.sources = S.obs_key_sources(obs_space, cfg.label_keys)
        self.store = S.RowStore(obs_space, cfg.capacity, fork=bool(cfg.fork))
        self.log = S.GameLog(self.store, self.n, gamma=cfg.gamma, gae_lambda=cfg.gae_lambda,
                             max_game_rows=cfg.max_game_rows)
        self.version = 0
        self.slot_version = {s: 0 for s in self.trainee_slots}
        self.current_slot = self.trainee_slots[0]
        self.env_slot = np.full(self.n, self.current_slot, dtype=np.int64)
        self.last_turn = np.zeros(self.n, dtype=np.int64)
        self.cur_class = np.zeros(self.n, dtype=np.int64)
        self.cur_episode = np.zeros(self.n, dtype=np.int64)
        self.ep_start_time = np.zeros(self.n, dtype=np.float64)
        self.p2_policy_by_env = np.zeros(self.n, dtype=np.int64)
        self._klass = np.array([r.klass for r in opponents.routes], dtype=np.int64)
        self.stats = CollectorStats()
        self._pending_decisions = 0
        self._infos: List[dict] = []
        self.last_fill: Optional[S.FillReport] = None
        self.last_versions: Optional[np.ndarray] = None
        self.hooks: List[Any] = []            # harness recorders: .episode_started / .p2 / .trainee
        #: the `reward/` export's accumulator (`drain_reward_terms`): the terminal is the ONE term
        self.reward_terms = RewardTermAccumulator(("win_loss",))
        self._t_start = time.time()
        self._started = False
        #: the fork arm (``fork.RustForkPass``), attached by ``build_collector`` when declared; None = OFF
        self.fork: Any = None
        #: X14's overlap runner (``overlap.OverlapRunner``), attached by ``build_collector`` when declared; None = OFF
        self.overlap: Any = None
        #: CE-3d's T2 magnet slot (``build_collector``, ``agents.training.magnet``); None = OFF
        self.magnet_slot: Optional[int] = None
        self.teacher_slot: Optional[int] = None      # GROW-1 stage A (`agents.training.online_teacher`); None = OFF
        self.cur_route = np.zeros(self.n, dtype=np.int64)
        self.cur_model_id: List[Optional[str]] = [None] * self.n

    # ------------------------------------------------------------------ startup
    def start(self) -> None:
        """Stage every env's first episode, RESET, stage the second (declared-lifecycle startup)."""
        c = self.cols
        self.opponents.stage_all(c)
        self.stager.stage(c, range(self.n), self.opponents.staged, np.zeros(self.n, dtype=np.int64))
        self.core.reset()
        self._restage(self.opponents.after_op(c))
        self._started = True

    def _restage(self, moved: np.ndarray) -> None:
        if moved.size == 0:
            return
        c = self.cols
        self.stager.started(moved)
        self.cur_class[moved] = self._klass[c["opp_route"][moved].astype(np.int64)]
        if self.fork is not None:
            self._fork_episode_started(moved)
        self.cur_episode[moved] = c["episode"][moved]
        self.ep_start_time[moved] = time.time()
        self.env_slot[moved] = self.current_slot
        for h in self.hooks:
            h.episode_started(self, moved)
        self.stager.stage(c, moved, self.opponents.staged[moved], c["episode"][moved].astype(np.int64) + 1)

    # ------------------------------------------------------------------ one host step
    def host_step(self) -> int:
        """One host step (module docs): ``prepare`` (every action chosen) → ``step_core`` → ``finish``.
        Returns the trainee decisions it played."""
        k = self.prepare()
        self.step_core()
        self.finish()
        return k

    def prepare(self) -> int:
        """Everything before the core STEP: p2's policy rows and the trainee's rows to T2, ONE flush, the
        wait for its outputs, p2's actions, the trainee's keyed draw, the rows into the arena. Timers
        (``stats.seconds``): ``submit`` (gathering + submits), ``flush`` (the flush CALL — it only
        LAUNCHES the replays), ``gpu_wait`` (the host waiting for the forward: ``ticket.host()``),
        ``opp_draw`` (p2's greedy / sample), ``draw`` (the trainee's keyed draw), ``write`` (the arena).
        Returns the trainee rows it prepared."""
        c = self.cols
        st = self.stats
        sec = st.seconds
        t0 = time.perf_counter()
        pend = self.server.submit(c) if self.server is not None else None
        if self.external_p2 is not None:
            ext = np.flatnonzero((c["need"][:, 1] == 1) & (c["opp_slot"] < 0))
            if ext.size:
                c["action"][ext, 1] = np.asarray(self.external_p2(c, ext), dtype=np.int32)
                st.p2_external_decisions += int(ext.size)
        envs1 = np.flatnonzero(c["need"][:, 0] == 1)
        tickets: List[Tuple[np.ndarray, Any]] = []
        if envs1.size:
            from agents.inference.service.spec import Priority

            slots = self.env_slot[envs1]
            for s in np.unique(slots):
                rows = envs1[slots == s]
                tickets.append((rows, self.svc.submit(int(s), c["obs"][rows, 0], c["mask"][rows, 0],
                                                      Priority.ROLLOUT)))
        t1 = time.perf_counter()
        if pend is not None or tickets:
            self.svc.flush()
        t2 = time.perf_counter()
        wait = 0.0
        if pend is not None:
            w0, d0 = self.server.stats.wait_s, self.server.stats.draw_s
            served = self.server.complete(c, pend)
            wait += self.server.stats.wait_s - w0
            sec["opp_draw"] += self.server.stats.draw_s - d0
            self.p2_policy_by_env[served] += 1
            st.p2_policy_decisions += int(served.size)
        k = int(envs1.size)
        if k:
            logp = np.empty((k, c["mask"].shape[2]), dtype=np.float32)
            value = np.empty(k, dtype=np.float32)
            version = np.empty(k, dtype=np.int64)
            pos = {int(e): j for j, e in enumerate(envs1.tolist())}
            tw = time.perf_counter()
            for rows, t in tickets:
                lp, v, _g = t.host()
                at = np.fromiter((pos[int(e)] for e in rows), dtype=np.int64, count=rows.size)
                logp[at] = lp
                value[at] = v
                version[at] = self.slot_version[int(self.env_slot[rows[0]])]
            t3 = time.perf_counter()
            wait += t3 - tw
            u = KD.keyed_uniforms(self.cfg.run_seed, KD.STREAM_TRAINEE, envs1, c["episode"][envs1],
                                  c["dec_n"][envs1, 0])
            act, margin = KD.keyed_actions(logp, u)
            blogp = logp[np.arange(k), act]
            st.near_boundary += int((margin < KD.NEAR_MARGIN).sum())
            t4 = time.perf_counter()
            slots_ = self.store.alloc(k)
            S.write_rows(self.store, slots_, c, envs1, label_keys=self.cfg.label_keys,
                         opp_class=self.cur_class[envs1], actions=act, logp=blogp, values=value,
                         version=version, u=u, margin=margin,
                         starts=(c["dec_n"][envs1, 0] == 0).astype(np.float32),
                         logp_all=logp, served_by=self.env_slot[envs1])
            self.log.add(envs1, slots_)
            self.last_turn[envs1] = c["turn"][envs1]
            c["action"][envs1, 0] = act
            for h in self.hooks:
                h.trainee(self, envs1, logp, act, blogp, value, u, slots_)
            t5 = time.perf_counter()
            sec["draw"] += t4 - t3
            sec["write"] += t5 - t4
        for h in self.hooks:
            h.p2(self)
        sec["submit"] += t1 - t0
        sec["flush"] += t2 - t1
        sec["gpu_wait"] += wait
        self._prepared = k
        return k

    def step_core(self) -> None:
        """The core STEP (GIL released while the core runs: the process front end blocks in ``os.read``,
        the FFI in a ctypes call) — the phase an overlapped host can run on a worker thread."""
        t6 = time.perf_counter()
        self.core.step()
        self.stats.seconds["core"] += time.perf_counter() - t6

    def finish(self) -> None:
        """After the STEP: games that ended, re-staging (``post``); the step's counters."""
        t7 = time.perf_counter()
        self._after_step()
        self.stats.seconds["post"] += time.perf_counter() - t7
        self.stats.host_steps += 1
        self.stats.trainee_decisions += int(getattr(self, "_prepared", 0))
        self._prepared = 0

    def _fork_episode_started(self, moved: np.ndarray) -> None:
        """The fork arm: which route and which MODEL each new episode plays (a branch is played against
        that model only while its slot still serves it — ``fork.py`` §14.4)."""
        c = self.cols
        routes = self.opponents.routes
        for e in moved.tolist():
            r = int(c["opp_route"][e])
            self.cur_route[e] = r
            rt = routes[r] if 0 <= r < len(routes) else None
            self.cur_model_id[e] = (self.svc.model_id(int(rt.slot)) if rt is not None and rt.kind == "policy"
                                    else None)

    def _after_step(self) -> None:
        c = self.cols
        done = np.flatnonzero(c["done"] == 1)
        if self.fork is not None:
            self._finished = {(int(f["env"]), int(f["episode"])): f.get("script") for f in self.core.finished()} \
                if done.size else {}
        for e in done.tolist():
            term, trunc = bool(c["terminated"][e]), bool(c["truncated"][e])
            if not (term or trunc):                          # quarantined IN PROGRESS (refused = 1)
                self.stats.quarantines += 1
                self._observe_rows(self.log.cut(e), 0.0)
                self.stats.games_cut += 1
                continue
            self._end_game(e, term, trunc)
        self._restage(self.opponents.after_op(c))

    def _end_game(self, e: int, term: bool, trunc: bool) -> None:
        c = self.cols
        reward = float(c["reward"][e])
        won = 1.0 if reward > 0.0 else 0.0
        p1_forfeit = bool(trunc and self.last_turn[e] >= self.cfg.turn_limit)
        draw = bool(trunc and not won and not p1_forfeit)
        klass = int(self.cur_class[e])
        g = self.log.end(e, reward=reward, outcome=won, draw=draw, forfeit=p1_forfeit, terminated=term,
                         truncated=trunc, episode=int(self.cur_episode[e]), opp_class=klass)
        if g is None:
            return
        if self.fork is not None:
            from agents.training.rust_rollout.fork import GameRecord

            self.fork.capture(GameRecord(
                env=int(e), episode=g.episode, slots=g.slots, run_seed=int(self.cfg.run_seed),
                route=int(self.cur_route[e]), model_id=self.cur_model_id[e], opp_class=klass,
                script=getattr(self, "_finished", {}).get((int(e), g.episode))))
        self.stats.games_ended += 1
        self._observe_rows(g.length, reward)
        self.stager.record_outcome(e, won, klass)
        self._infos.append({
            "episode": {"r": reward, "l": g.length, "t": round(time.time() - self._t_start, 6)},
            "win_outcome": won, "win_draw": float(draw), "opponent_class": klass,
            "rust_env": {"env": e, "episode": g.episode, "terminated": term, "truncated": trunc,
                         "forfeit": p1_forfeit, "versions": g.versions}})

    def _observe_rows(self, n_rows: int, terminal: float) -> None:
        """The `reward/` term export, per trainee DECISION (``process_turn_reward``'s cadence): a game's
        ``n_rows`` decisions carry 0 but the last, which carries the terminal."""
        if n_rows <= 0:
            return
        for _ in range(n_rows - 1):
            self.reward_terms.observe(_ZERO, 0.0)
        self.reward_terms.observe(_Terminal(terminal), terminal)

    # ------------------------------------------------------------------ the PPO hook
    def ready(self) -> bool:
        return self.cfg.trigger.ready(self.log.completed_rows)

    def collect(self, model: Any, callback: Any, rollout_buffer: Any) -> bool:
        """``collect_rollouts``' contract for the learner (module docs). Returns False iff a callback
        stopped training."""
        if not self._started:
            raise S.CollectorError("collect before start(): the declared startup has not run")
        snap = self._snapshot()
        callback.on_rollout_start()
        if not self._play_until_ready(model, callback):
            return False
        if self.fork is not None:                       # COLLECT_PHASES: play -> FORK -> fill
            self.fork.run(self, model)
        self._fill(model, callback, snap)
        return True

    def _play_until_ready(self, model: Any, callback: Any) -> bool:
        """Host steps until the trigger is ready, each one's decisions delivered to the callbacks at once.
        False iff a callback stopped training."""
        while not self.ready():
            try:
                k = self.host_step()
            except Exception as exc:
                if not self._is_respawned_death(exc):
                    raise
                self.recover_respawn()
                k = 0
            if not self._deliver(model, callback, k):
                return False
        return True

    def _deliver(self, model: Any, callback: Any, k: int) -> bool:
        """One host step's ``k`` trainee decisions into ``num_timesteps``, and the callbacks' ``step`` event
        once per ``n_envs`` decisions, each with the infos accumulated since the last one. False iff a callback
        stopped training."""
        model.num_timesteps += k
        self._pending_decisions += k
        while self._pending_decisions >= self.n:
            self._pending_decisions -= self.n
            infos, self._infos = self._infos, []
            dones = np.ones(len(infos), dtype=bool)
            callback.update_locals({"infos": infos, "dones": dones})   # loop_callbacks.STEP_LOCALS
            if not callback.on_step():
                return False
            model._update_info_buffer(infos, dones)
        return True

    def collect_after_overlap(self, model: Any, callback: Any, rollout_buffer: Any, played: Any) -> bool:
        """X14 (`overlap.py`): the rollout the WORKER played during the last update, delivered on the learner's
        thread — ``on_rollout_start``, then every host step's decisions and infos REPLAYED through `_deliver` in
        the order played (the same ``step`` events at the same ``num_timesteps`` as a serial collection), then
        any host steps still needed (none when the worker reached the trigger), the fill and ``on_rollout_end``.
        Called after ``after_update`` (T2 already holds the new weights). False iff a callback stopped
        training."""
        callback.on_rollout_start()
        played_infos, self._infos = self._infos, []
        taken = 0
        for k, upto in played.steps:
            self._infos.extend(played_infos[taken:upto])
            taken = upto
            if not self._deliver(model, callback, k):
                self._infos.extend(played_infos[taken:])
                return False
        self._infos.extend(played_infos[taken:])
        tail0 = self.stats.host_steps
        if not self._play_until_ready(model, callback):
            return False
        self._fill(model, callback, played.snap)
        logger = getattr(model, "_logger", None)
        if logger is not None:
            logger.record("overlap/play_ms", 1000.0 * max(0.0, played.t_done - played.t_begin))
            logger.record("overlap/join_wait_ms", 1000.0 * played.join_wait_s)
            logger.record("overlap/host_steps_overlapped", float(len(played.steps)))
            logger.record("overlap/host_steps_tail", float(self.stats.host_steps - tail0))
        return True

    def _fill(self, model: Any, callback: Any, snap: Dict[str, float]) -> None:
        """The trigger fired: fill the learner's buffer, publish the fill's records, ``on_rollout_end``."""
        t0 = time.perf_counter()
        self._ensure_buffer(model)
        rep, versions = S.fill_complete(model.rollout_buffer, self.log, self.cfg.trigger.take(),
                                        current_version=self.version)
        self.stats.seconds["fill"] += time.perf_counter() - t0
        self.last_fill, self.last_versions = rep, versions
        model._rust_fill = rep
        model._rust_row_versions = versions
        model._rust_row_provenance = rep.provenance       # K9(b)'s violation dump (consistency._dump)
        model._rust_version = self.version
        if self.overlap is not None:          # X14: the decoupled update's proximal log-probs, by T2 (= the learner now)
            t1 = time.perf_counter()
            model._overlap_prox = self.overlap.proximal_logp(model.rollout_buffer)
            logger = getattr(model, "_logger", None)
            if logger is not None:
                logger.record("overlap/prox_forward_ms", 1000.0 * (time.perf_counter() - t1))
        if self.magnet_slot is not None:      # CE-3d: the magnet's log-probs of this buffer's rows, by T2's magnet slot
            from agents.training import magnet as M

            M.fill(self.svc, self.magnet_slot, model)
        if self.teacher_slot is not None:     # GROW-1 stage A: the teacher's log-probs and win probability of these rows
            from agents.training import online_teacher as OT

            OT.fill(self.svc, self.teacher_slot, model)
        self._record(model, snap)
        callback.on_rollout_end()

    def _snapshot(self) -> Dict[str, float]:
        st = self.stats
        out = {k: float(getattr(st, k)) for k in ("host_steps", "trainee_decisions", "p2_policy_decisions",
                                                  "p2_external_decisions", "games_ended", "games_cut",
                                                  "quarantines", "near_boundary")}
        out.update({f"s_{k}": v for k, v in st.seconds.items()})
        out["t"] = time.perf_counter()
        return out

    def _record(self, model: Any, snap: Dict[str, float]) -> None:
        """``rust_env/*``: this rollout's collector read (per-phase ms per host step, decisions/s, games)."""
        logger = getattr(model, "_logger", None)
        if logger is None:
            return
        now = self._snapshot()
        d = {k: now[k] - snap[k] for k in snap}
        steps = max(1.0, d["host_steps"])
        logger.record("rust_env/host_steps", d["host_steps"])
        logger.record("rust_env/trainee_decisions_per_s", d["trainee_decisions"] / max(1e-9, d["t"]))
        logger.record("rust_env/trainee_rows_per_host_step", d["trainee_decisions"] / steps)
        for k in ("submit", "flush", "gpu_wait", "opp_draw", "draw", "write", "core", "post"):
            logger.record(f"rust_env/{k}_ms_per_host_step", 1000.0 * d[f"s_{k}"] / steps)
        logger.record("rust_env/fill_ms", 1000.0 * d["s_fill"])
        for k in ("p2_policy_decisions", "games_ended", "games_cut", "quarantines", "near_boundary"):
            logger.record(f"rust_env/{k}", d[k])
        if self.server is not None:
            logger.record("rust_env/p2_near_boundary_total", float(getattr(self.server, "near_boundary", 0)))
        logger.record("rust_env/version", float(self.version))
        logger.record("rust_env/arena_live_rows", float(self.store.live_count))

    def _ensure_buffer(self, model: Any) -> None:
        """The learner's buffer is ``[n_steps, n_envs]`` for THIS update (target / n_envs). A new size is
        a new buffer object (the learner's `rollout_buffer.RolloutBuffer`, whose ``reset()``
        re-allocates every array anyway)."""
        n_steps = self.cfg.trigger.take() // self.n
        micro = int(getattr(model, "batch_size", 0) or 0)
        if micro and (n_steps * self.n) % micro:
            # the trigger's quantum is lcm(batch_size, n_envs), so this cannot happen unless the
            # learner's micro-batch moved under a built collector: a ragged micro-batch is a second
            # compiled shape (declared lifecycle) and the no-drop rule forbids trimming it — refuse
            raise TriggerError(f"an update of {n_steps * self.n:,} rows does not divide by the learner's "
                               f"micro-batch {micro:,}: every micro-batch must be full (no padding, no drop)")
        buf = model.rollout_buffer
        if int(buf.buffer_size) == n_steps and int(buf.n_envs) == self.n:
            return
        model.n_steps = n_steps
        model.rollout_buffer = type(buf)(n_steps, buf.observation_space, buf.action_space, device=buf.device,
                                         gamma=buf.gamma, gae_lambda=buf.gae_lambda, n_envs=self.n)

    # ------------------------------------------------------------------ after an update
    def after_update(self, model: Any) -> None:
        """The learner stepped: LOAD its weights into T2 (the current slot) and bump the version. Then
        the lifecycle check."""
        self.version += 1
        self.stats.updates += 1
        target = self.current_slot
        self.svc.load(target, model.policy, f"trainee:v{self.version}")
        self.slot_version[target] = self.version
        self.env_slot[:] = target
        if self.overlap is not None:          # X14: the weights T2 now serves, kept for K9(b) on the stale rows
            self.overlap.snapshots.take(model.policy, self.version)
            self.overlap.warm = True
        if self.magnet_slot is not None:      # CE-3d: the magnet trails; at its boundary it becomes these weights
            from agents.training import magnet as M

            M.refresh_if_due(self.svc, self.magnet_slot, model)
        self.check_lifecycle()

    def check_lifecycle(self) -> Dict[str, int]:
        after = dict(self.core.after_freeze())
        spawns = int(after.pop("PROC_SPAWNS_AFTER_FREEZE", 0))
        bad = {k: v for k, v in after.items() if v}
        svc_bad = {k: int(self.svc.counters.get(k, 0)) for k in
                   ("compiles_after_freeze", "captures_after_freeze", "cuda_segments_after_freeze")
                   if int(self.svc.counters.get(k, 0))}
        if bad or svc_bad:
            raise LifecycleViolation(f"resources acquired after the freeze: core {bad}, T2 {svc_bad}")
        if spawns > self.cfg.respawn_budget:
            raise LifecycleViolation(f"{spawns} core respawns exceed the declared budget {self.cfg.respawn_budget}")
        # T2's reserved-byte growth (the one acquisition visible under expandable_segments): counted and
        # warned, fatal only once `reserved_growth.RESERVED_GROWTH_POISONS` is armed
        why = self._t2_reserved.check(self.svc.counters)
        if why is not None:
            raise LifecycleViolation(why)
        return {**after, "PROC_SPAWNS_AFTER_FREEZE": spawns, **{k: int(self.svc.counters.get(k, 0)) for k in
                (*T2_LIFECYCLE_KEYS, *T2_RESERVED_KEYS)}}

    # ------------------------------------------------------------------ a dead core child
    @staticmethod
    def _is_respawned_death(exc: BaseException) -> bool:
        """A process-front-end child death with a FRESH core already up (``auto_respawn``) — the one
        recoverable failure. Every other core failure POISONS the core (F-LA-1) and propagates."""
        try:
            from utils.rust_env.proc import CoreProcessDied
        except Exception:                               # pragma: no cover
            return False
        return isinstance(exc, CoreProcessDied) and bool(getattr(exc, "respawned", False))

    def recover_respawn(self) -> int:
        """After ``CoreProcessDied`` with auto-respawn (F-LB-1 / F-LB-2 — the DECLARED policy): the death is
        COUNTED (``PROC_SPAWNS_AFTER_FREEZE``) and checked against the declared respawn budget; every game
        in progress is CUT (no outcome — its rows released and counted, never trained on); the run seed
        moves to a new segment (a fresh core restarts its episode ordinals at 0, and the keyed draws and
        battle seeds must not repeat the segment's first episodes); every env is re-staged and the core
        RESET from the staged inputs the mapping kept. Returns the rows cut."""
        self.stats.respawns += 1
        spawns = int(self.core.after_freeze().get("PROC_SPAWNS_AFTER_FREEZE", self.stats.respawns))
        if spawns > self.cfg.respawn_budget:
            raise LifecycleViolation(f"core respawn #{spawns} exceeds the declared budget {self.cfg.respawn_budget}")
        cut = 0
        for e in range(self.n):
            n0 = len(self.log.cur[e])
            if n0:
                self.log.cut(e)
                self.stats.games_cut += 1
                cut += n0
        seed = int(KD.draw_keys(self.cfg.run_seed, 11, 0, self.stats.respawns, 0)) & 0x7FFFFFFFFFFF
        self.cfg.run_seed = seed
        self.stager.run_seed = seed
        if self.server is not None:
            self.server.run_seed = seed
        c = self.cols
        self.opponents._last_episode[:] = -1            # a fresh core restarts its ordinals: every env "moved"
        self.opponents.stage_all(c)
        self.stager.stage(c, range(self.n), self.opponents.staged, np.zeros(self.n, dtype=np.int64))
        self.core.reset()
        self._restage(self.opponents.after_op(c))
        return cut

    def close(self) -> None:
        if self.overlap is not None:
            self.overlap.close()
        if self.fork is not None:
            self.fork.close()
        try:
            self.core.close()
        except Exception:
            pass


class _Terminal:
    """A ``RewardBreakdown``-shaped view of one terminal reward (``win_loss``), for the term export."""

    __slots__ = ("win_loss",)

    def __init__(self, r: float):
        self.win_loss = float(r)


_ZERO = _Terminal(0.0)
