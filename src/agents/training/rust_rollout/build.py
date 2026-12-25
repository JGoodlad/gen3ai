"""The collector's STARTUP DECLARATION and its build (M5 Lane G; package docstring).

``RustEnvDecl`` is everything the steady state will ever use, named before anything starts (the M5
DECLARED LIFECYCLE): the env count and worker threads, the front end (``proc`` — the default for
training: a core fault must not take the learner's optimizer and GPU context with it — or ``ffi``),
the build profile, the trigger's target (which sizes the row arena), the terminal / stall rules,
the refusal and respawn budgets, the inference backend, buckets and lanes.
``build_collector`` acquires it all and returns a ``RustCollector`` ready for ``start()``.

T2 SLOT GROUPS (F-LE-7): one group per ARCHITECTURE, in the route table's slot order, so a global T2
slot id IS the plan's slot id: the policy routes (pool, each stable, the exploiter) and then the
trainee's slot(s); consecutive routes whose weights share
a state-dict signature and forward fingerprint share a group (and its compiled buckets), so the
production pool + trainee is ONE group. Every template holds REAL weights (the trainee's own policy;
a stable / exploiter checkpoint), as T2's parity gate asks.

BUCKETS (F-LE-9, decided 2026-09-29): ``(8, n_envs)`` by default — 8 serves an opponent slot's rows
(every per-slot count in Lane E's 600-step read at 48 envs / pool 20 was 1–6, 94 % were 1–4; padding is nearly free at
small batches, 1.06 → 1.23 ms from 2 → 8 rows), ``n_envs`` the trainee's batch (≤ N rows every step)
and any opponent slot with more than 8 rows (a small pool early in a run). Lane E's 2 / 4 / 16 are
dropped: 16 served nothing, and 2 / 4 each cost a compile (~75 s on 2.5.1) and a capture per slot for
a sub-0.2 ms saving. The SIZING study (order constraint 5) re-reads it at its N.

PER-SLOT CAPS (gen3_slot_bucket_caps_v1, 2026-10-01): every slot but the trainee's captures only the
buckets <= ``opponent_bucket_cap`` (64; ``--t2-opponent-bucket-cap``), and 64 joins the default set when
N > 64 — so the default at N = 256 is ``(8, 64, 256)``, the trainee's slot captures all three and every
other slot ``(8, 64)``. Rows beyond a slot's largest bucket are chunked (a small early pool's 80-240
rows per slot replay as 64-row chunks). WHY: each lane holds its own CUDA-graph pool sized by its
largest capture; uncapped at N = 256 that was 8 lanes x 232 MiB (1.81 GiB) of a 12 GiB card, capped it
is one 232 MiB pool plus seven ~60 MiB. The trainee's rows replay at the same bucket as before.
"""
from __future__ import annotations

from dataclasses import dataclass, field
from typing import Any, Callable, Dict, List, Mapping, Optional, Sequence, Tuple

import numpy as np

from agents.training.rust_rollout import store as S
from agents.training.rust_rollout.collector import CollectorConfig, RustCollector
from agents.training.rust_rollout.teams import TeamStager, TeamTable
from agents.training.rust_rollout.trigger import trigger_for
from utils.rust_env.protocol import oracle_reveal_label

FRONTS = ("proc", "ffi")
PROFILES = ("release", "selfcheck")
NAMES = ("rgone", "rgtwo")
#: The smallest DEFAULT T2 bucket (BUCKETS above): no default launch compiles the policy forward below it, so the
#: extractor's CUDA inference compile cell runs at it (`extractor_compiles_test.py`; at B = 2 Triton 3.4.0 fails
#: one fused kernel, `designs/training/compile_flags.md` "Triton RemoveLayoutConversions at XBLOCK 16").
MIN_BUCKET = 8


@dataclass(frozen=True)
class RustEnvDecl:
    n_envs: int
    threads: int = 8
    front: str = "proc"
    profile: str = "release"
    n_steps: int = 2048
    micro_batch: int = 2048
    target: int = 0
    gamma: float = 1.0
    gae_lambda: float = 0.8
    run_seed: int = 0
    turn_limit: int = 250
    terminal: Optional[Dict[str, Any]] = None
    refusal_budget: int = 64
    respawn_budget: int = 2
    bank_dir: Optional[str] = None
    device: str = "cuda"
    backend: str = "graph"
    buckets: Tuple[int, ...] = ()
    lanes: int = 0
    trainee_slots: int = 1
    max_game_rows: int = 0
    op_timeout: Optional[float] = None
    policy_seed: int = 0
    #: gen3_slot_bucket_caps_v1: the largest bucket a NON-trainee slot (pool / stable / exploiter
    #: opponents, eval's extra slots) captures; 0 = no caps (every slot captures every bucket).
    opponent_bucket_cap: int = 64
    #: gen3_t2_lead_lanes_v1 (``--t2-lead-trainee``; T25 perf lever 4, default OFF): the trainee's T2 slot(s)
    #: are the service's LEAD slots — launched first in every flush, each on a lane of its own
    #: (``ServiceSpec.lead_slots``). Launch order and lane binding only; every decision is the same forward.
    lead_trainee: bool = False
    #: X45 gen3_t2_grouped_forward_v1 (``--t2-grouped-opponents``; default OFF): every slot group's OPPONENT slots
    #: (the policy routes: pool, stables, exploiter — never the trainee's or eval's) are T2 GROUPED slots, served by
    #: ONE grouped forward per host step (``ServiceSpec.grouped_slots``). A group with one opponent slot stays per-slot.
    grouped_opponents: bool = False
    #: the fork arm's declaration (``fork.ForkDecl``; ``designs/training/forks.md`` §14). None = OFF —
    #: nothing of the arm is built, and the arena, the obs keys and the FIFO are exactly as without it.
    fork: Any = None
    #: the ORACLE REVEAL spec (``--oracle-reveal``; ``encoder::oracle``; its LABEL) the core's observations are built
    #: at: the run's RECORDED mode, shared by the training pool and the eval core (``build_eval_core`` reads its
    #: ``collector_decl``). ``off`` = the production observation, byte-identical.
    oracle_reveal: str = "off"
    #: X14 (``--overlap-collect``, gen3_overlap_collect_v1; default OFF): the next rollout is played on a worker
    #: thread while the learner updates (``overlap.OverlapRunner``, built here at startup). OFF builds none of it.
    overlap: bool = False
    #: CE-3d (``--magnet-kl-coef`` > 0, gen3_magnet_kl_v1; default OFF): ONE more T2 slot of the trainee's slot group,
    #: declared after every other slot, holds the trailing MAGNET's weights and serves the filled buffer's rows once
    #: per rollout (``agents.training.magnet``). OFF declares no slot: the slot table is exactly as without it.
    magnet: bool = False
    #: GROW-1 stage A (``--online-teacher``, gen3_online_teacher_v1; default OFF): ONE more T2 slot, declared after
    #: every other slot but the magnet's, in a slot group of the TEACHER's architecture (the policy handed to
    #: ``build_collector(teacher_policy=...)``), serves the filled buffer's rows once per rollout
    #: (``agents.training.online_teacher``). OFF declares no slot: the slot table is exactly as without it.
    teacher: bool = False

    def __post_init__(self) -> None:
        if self.front not in FRONTS:
            raise ValueError(f"RustEnvDecl.front {self.front!r} not in {FRONTS}")
        if self.profile not in PROFILES:
            raise ValueError(f"RustEnvDecl.profile {self.profile!r} not in {PROFILES}")
        # any spec the training observation honours, normalised to its LABEL (a refused lever raises, by name)
        object.__setattr__(self, "oracle_reveal", oracle_reveal_label(self.oracle_reveal))  # frozen
        if self.oracle_reveal != "off" and self.fork is not None:
            raise ValueError("RustEnvDecl: the fork arm's successor rows are encoded by chains WITHOUT the oracle reveal, "
                             "so --oracle-reveal != off cannot combine with --fork-fraction > 0")
        from agents.training.rust_rollout.overlap import validate_decl
        validate_decl(overlap=bool(self.overlap), fork=self.fork, device=str(self.device), backend=str(self.backend))
        from agents.training.magnet import validate_decl as _magnet_validate
        _magnet_validate(magnet=bool(self.magnet), fork=self.fork, overlap=bool(self.overlap))
        from agents.training.online_teacher import validate_decl as _teacher_validate
        _teacher_validate(teacher=bool(self.teacher), magnet=bool(self.magnet), fork=self.fork,
                          overlap=bool(self.overlap))

    @property
    def resolved_buckets(self) -> Tuple[int, ...]:
        if self.buckets:
            return tuple(sorted(set(int(b) for b in self.buckets)))
        n, cap = max(MIN_BUCKET, int(self.n_envs)), int(self.opponent_bucket_cap)
        # the cap is itself a bucket when the trainee's is larger: an opponent slot's 20-80 rows then
        # replay at the cap, not at 8-row chunks
        return tuple(sorted({MIN_BUCKET, n} | ({cap} if MIN_BUCKET < cap < n else set())))

    def lead_slots(self, trainee_slots: Sequence[int]) -> Tuple[int, ...]:
        """gen3_t2_lead_lanes_v1: T2's LEAD slots — the trainee's, with ``lead_trainee``; else none (OFF)."""
        return tuple(int(s) for s in trainee_slots) if self.lead_trainee else ()

    def grouped_slots(self, group_sizes: Sequence[int], n_opponent_slots: int) -> Tuple[int, ...]:
        """X45: T2's GROUPED slots — per slot group (``group_sizes``, in slot order), its opponent slots (global ids
        below ``n_opponent_slots``: the policy routes come first) when there are at least two; else none (OFF)."""
        if not self.grouped_opponents:
            return ()
        out: List[int] = []
        start = 0
        for n in group_sizes:
            members = [s for s in range(start, start + int(n)) if s < int(n_opponent_slots)]
            if len(members) >= 2:
                out.extend(members)
            start += int(n)
        return tuple(out)

    def slot_bucket_caps(self, n_slots: int, trainee_slots: Sequence[int]) -> Tuple[int, ...]:
        """gen3_slot_bucket_caps_v1: one cap per global slot — the trainee's slots every bucket, every
        other slot the buckets <= ``opponent_bucket_cap`` (rows beyond are CHUNKED). Each lane's private
        graph pool is sized by its largest capture, so only the trainee's lane holds the N-row bucket's
        (measured 2026-10-01, 31 slots x (8, 256) x 8 lanes: 8 pools x 232 MiB; a 64-row pool is 60).
        Empty (no caps) when ``opponent_bucket_cap`` is 0."""
        b = self.resolved_buckets
        cap = int(self.opponent_bucket_cap)
        if cap <= 0:
            return ()
        tr = {int(s) for s in trainee_slots}
        return tuple(b[-1] if s in tr else max(b[0], cap) for s in range(int(n_slots)))

    @property
    def resolved_max_game_rows(self) -> int:
        return int(self.max_game_rows) or (2 * int(self.turn_limit) + 16)

    def capacity(self, trigger: Any) -> int:
        n = int(self.n_envs)
        per_env = 2 * self.resolved_max_game_rows
        fork_rows = self.fork.row_budget(int(trigger.target)) if self.fork is not None else 0
        return int(trigger.target) + n * per_env + fork_rows


def core_label_families(obs_space: Any) -> Tuple[str, ...]:
    """The Lane-C label families the learner's observation space needs (a family is declared iff one
    of its keys is in the space; every core key in the space must be covered)."""
    from utils.rust_env import columns as C

    keys = set(obs_space.spaces)
    fams = tuple(f for f, ks in C.LABEL_FAMILIES.items() if keys & set(ks))
    covered = {k for f in fams for k in C.LABEL_FAMILIES[f]}
    missing = sorted(k for f, ks in C.LABEL_FAMILIES.items() for k in ks if k in keys and k not in covered)
    if missing:
        raise ValueError(f"label keys {missing} are core keys no declared family writes")
    return fams


def _arch_key(policy: Any) -> Tuple[Any, str]:
    from agents.inference.service.slots import forward_fingerprint, served_state_dict, state_signature

    return state_signature(served_state_dict(policy)), forward_fingerprint(policy)


def slot_groups(plan: Any, templates: Mapping[int, Any], trainee_policy: Any, n_trainee: int
                ) -> Tuple[List[Tuple[str, int, Any]], List[int]]:
    """``([(group name, n_slots, template)], trainee global slots)`` — module docs. ``templates`` maps
    a policy route's slot to the policy whose architecture (and weights) that slot serves."""
    groups, trainee, _extra = slot_groups_with_extra(plan, templates, trainee_policy, n_trainee, ())
    return groups, trainee


def slot_groups_with_extra(plan: Any, templates: Mapping[int, Any], trainee_policy: Any, n_trainee: int,
                           extra: Sequence[Tuple[str, Any]]
                           ) -> Tuple[List[Tuple[str, int, Any]], List[int], List[int]]:
    """:func:`slot_groups` plus EXTRA slots declared after the trainee's (M5 Lane H: eval's trainee,
    sentinel and fixed-opponent slots), each ``(family, template)``; a run of the trainee's architecture
    joins the trainee's group (the same compiled buckets). Returns the extra slots' global ids too."""
    runs: List[List[Any]] = []            # [name, n, template, key]
    for r in plan.routes():
        if r.kind != "policy":
            continue
        pol = templates[int(r.slot)]
        key = _arch_key(pol)
        fam = r.family.split(":")[0]
        if runs and runs[-1][3] == key:
            runs[-1][1] += 1
        else:
            runs.append([f"{fam}{len(runs)}", 1, pol, key])
    tkey = _arch_key(trainee_policy)
    first_trainee = sum(r[1] for r in runs)
    if runs and runs[-1][3] == tkey:
        runs[-1][1] += n_trainee
    else:
        runs.append([f"trainee{len(runs)}", n_trainee, trainee_policy, tkey])
    first_extra = first_trainee + n_trainee
    for fam, pol in extra:
        key = tkey if pol is trainee_policy else _arch_key(pol)
        if runs[-1][3] == key:
            runs[-1][1] += 1
        else:
            runs.append([f"{fam}{len(runs)}", 1, pol, key])
    return ([(name, n, tpl) for name, n, tpl, _ in runs], list(range(first_trainee, first_trainee + n_trainee)),
            list(range(first_extra, first_extra + len(extra))))


def open_core(decl: RustEnvDecl, spec_json: str) -> Any:
    """The env core behind the declared front end (the process child by default)."""
    nan = decl.profile == "selfcheck"
    if decl.front == "ffi":
        from utils.rust_env import ffi

        return ffi.FfiCore(spec_json, lib=ffi.load(ffi.default_path(decl.profile), nan_poison=nan))
    from utils.rust_env import proc

    return proc.ProcCore(spec_json, binary=proc.default_path(decl.profile), nan_poison=nan, auto_respawn=True,
                         op_timeout=decl.op_timeout)


@dataclass
class OpponentSources:
    """Where every policy route's weights come from (the ``load`` callable resolves a model id)."""

    pool: Any = None                                      # SnapshotPool (self-play) or None
    stable: Dict[str, Any] = field(default_factory=dict)  # label -> loaded policy
    exploiter: Any = None                                 # loaded policy or None
    self_play_fraction: float = 0.0

    def policy_for(self, model_id: str) -> Any:
        """The weight set behind ``model_id`` — EVERY source stays on the CPU (`_require_cpu`): T2's slot is
        the only copy that serves, and a source on the card is a second copy of it."""
        kind, _, rest = model_id.partition(":")
        if kind == "pool":
            step = int(rest.partition("@")[0])      # "<step>" or "<step>@<revision>" (SnapshotPool.model_id)
            entry = next(e for e in self.pool._entries if e.step == step)
            return self._require_cpu(self.pool.load_model(entry).policy.eval(), model_id)
        if kind == "stable":
            return self._require_cpu(self.stable[rest], model_id)
        if kind == "exploiter":
            return self._require_cpu(self.exploiter, model_id)
        raise KeyError(model_id)

    @staticmethod
    def _require_cpu(pol: Any, model_id: str) -> Any:
        on_card = sorted({str(p.device) for p in pol.parameters() if p.device.type != "cpu"})
        if on_card:
            from agents.training.learner_lifecycle import FATAL_TAG, LazyAcquisitionError
            raise LazyAcquisitionError(
                f"{FATAL_TAG} — weight source {model_id} was loaded onto {on_card}: a route's load is a "
                f"DECLARED LOAD into its T2 slot, so the source itself must stay on the CPU — a device "
                f"copy is a duplicate of the slot (a pool snapshot: a new allocation at every promotion; "
                f"a stable / exploiter opponent: one for the run) (gen3_declared_slot_load_v1)")
        return pol


#: A route's weight refresh may leave at most this much NEW memory allocated on the card (the
#: allocator's granularity): it is a DECLARED LOAD into an existing T2 slot (gen3_declared_slot_load_v1).
SLOT_LOAD_ALLOC_TOLERANCE = 1 << 20


def _allocated(device: Any) -> int:
    import torch
    dev = torch.device(device)
    return int(torch.cuda.memory_allocated(dev)) if dev.type == "cuda" and torch.cuda.is_available() else 0


def checked_slot_load(svc: Any, slot: int, policy_fn: Callable[[], Any], model_id: str, device: Any,
                      allocated: Callable[[Any], int] = _allocated) -> int:
    """``svc.load(slot, policy_fn(), model_id)``, refusing a load that leaves memory allocated on the
    card (a typed `LazyAcquisitionError`, FATAL_CONFIG): a pool refresh is a declared load into an
    existing slot, never a new allocation. Returns the bytes it left allocated (<= the tolerance)."""
    before = allocated(device)
    svc.load(int(slot), policy_fn(), model_id)
    grew = allocated(device) - before
    if grew > SLOT_LOAD_ALLOC_TOLERANCE:
        from agents.training.learner_lifecycle import FATAL_TAG, LazyAcquisitionError
        raise LazyAcquisitionError(
            f"{FATAL_TAG} — loading {model_id} into T2 slot {slot} left {grew / (1 << 20):.1f} MiB NEWLY "
            f"allocated on {device}: a slot refresh is a DECLARED LOAD, never an acquisition "
            f"(gen3_declared_slot_load_v1)")
    return grew


def build_collector(decl: RustEnvDecl, *, obs_space: Any, trainee_policy: Any, plan: Any, sources: OpponentSources,
                    trainee_builder: Any, opponent_builder: Any, route_builders: Optional[Mapping[int, Any]] = None,
                    external_p2: Optional[Callable[..., np.ndarray]] = None, team_wr_tracking: bool = True,
                    emit: Callable[[str], None] = print, svc: Any = None,
                    extra_slots: Sequence[Tuple[str, Any]] = (), teacher_policy: Any = None) -> RustCollector:
    """Acquire everything ``decl`` names and return the collector (``start()`` is the caller's). ``svc``: an
    already STARTED service with this plan's slot layout (a benchmark's arms share one; training builds
    its own)."""
    import time

    from agents.inference.service import InferenceService, ServiceSpec, SlotGroupSpec
    from agents.training import rust_env_opponents as E
    from utils.rust_env import episode as EP
    from utils.rust_env import protocol as P
    from utils.rust_env import columns as C

    if bool(decl.teacher) != (teacher_policy is not None):
        raise S.CollectorError("RustEnvDecl.teacher and build_collector(teacher_policy=...) must be declared together: "
                               "a teacher slot needs the teacher's policy, and a policy without the slot serves nothing")
    n = int(decl.n_envs)
    fe = getattr(trainee_policy, "features_extractor", None)
    if fe is not None and "forward" in vars(fe):
        raise S.CollectorError(
            "the trainee policy's extractor carries an instance-level `forward` (--compile-trainer's patch): T2 "
            "deep-copies the policy as its slot templates, and a copied bound forward runs the ORIGINAL extractor "
            "— start the Rust env BEFORE the trainer compile (model_build._start_rust_env), or pass an uncompiled "
            "load of the checkpoint")
    trig = trigger_for(n_envs=n, n_steps=decl.n_steps, micro_batch=decl.micro_batch, target=decl.target)
    fams = core_label_families(obs_space)
    label_keys = tuple(k for f in fams for k in C.LABEL_FAMILIES[f])

    # ---- T2: one group per architecture, in slot order; the trainee last
    templates: Dict[int, Any] = {}
    for r in plan.routes():
        if r.kind != "policy":
            continue
        if r.family == "pool":
            templates[int(r.slot)] = trainee_policy
        elif r.family.startswith("stable:"):
            templates[int(r.slot)] = sources.stable[r.family.split(":", 1)[1]]
        else:
            templates[int(r.slot)] = sources.exploiter
    # CE-3d: the magnet's slot is the LAST declared (after eval's), of the trainee's architecture and so of its group
    # GROW-1 stage A: the online teacher's slot follows eval's (its own architecture, so its own group unless it is
    # the trainee's); `RustEnvDecl` refuses it beside the magnet, so at most one of the two trails the table
    declared_extra = (list(extra_slots) + ([("teacher", teacher_policy)] if decl.teacher else [])
                      + ([("magnet", trainee_policy)] if decl.magnet else []))
    groups, trainee_slots, extra_ids = slot_groups_with_extra(plan, templates, trainee_policy,
                                                              int(decl.trainee_slots), declared_extra)
    magnet_slot: Optional[int] = extra_ids.pop() if decl.magnet else None
    teacher_slot: Optional[int] = extra_ids.pop() if decl.teacher else None
    # the magnet and the teacher serve whole rollouts, so each captures the trainee's full bucket (never a lead slot:
    # neither plays a game)
    full_bucket_slots = (list(trainee_slots) + ([magnet_slot] if magnet_slot is not None else [])
                         + ([teacher_slot] if teacher_slot is not None else []))
    n_slots = sum(g[1] for g in groups)
    lanes = int(decl.lanes) or (min(n_slots, 8) if str(decl.device).startswith("cuda") else 1)
    buckets = decl.resolved_buckets
    t0 = time.perf_counter()
    shared = svc is not None
    if shared and len(getattr(svc, "_slots", ())) != n_slots:
        raise S.CollectorError(f"the shared service declares {len(svc._slots)} slots; this plan needs {n_slots}")
    svc = svc if shared else InferenceService(ServiceSpec(
        groups=tuple(SlotGroupSpec(name, k, tpl) for name, k, tpl in groups), device=decl.device,
        backend=decl.backend, buckets=buckets, lanes=lanes,
        slot_bucket_caps=decl.slot_bucket_caps(n_slots, full_bucket_slots),
        lead_slots=decl.lead_slots(trainee_slots),
        grouped_slots=decl.grouped_slots([g[1] for g in groups], int(plan.n_policy_slots)),
        # T2's startup CONCURRENT gate puts one full chunk of the largest bucket per slot into ONE flush,
        # so the declared arena must hold n_slots x the largest bucket (F-LG-4: T2 does not check it).
        max_rows_per_flush=max(1024, 4 * n, buckets[-1] * 4, n_slots * buckets[-1]))).startup()
    emit(f"🦀 [RUST ENV] T2 {'SHARED' if shared else 'up'} in {time.perf_counter() - t0:.1f}s: {len(groups)} slot group(s) "
         f"{[(g[0], g[1]) for g in groups]}, trainee slot(s) {trainee_slots}, buckets {buckets} (non-trainee "
         f"slots <= {decl.opponent_bucket_cap or 'uncapped'}), lanes {lanes}"
         f"{', the trainee LEADS (own lane, launched first)' if decl.lead_trainee else ''}"
         f"{', opponents GROUPED (one vmapped forward per group, X45)' if decl.grouped_opponents else ''}, "
         f"backend {decl.backend} on {decl.device}")

    # ---- the opponents (Lane E)
    routes = plan.routes()

    def load(route: int, model_id: str) -> None:
        checked_slot_load(svc, int(routes[route].slot), lambda: sources.policy_for(model_id), model_id,
                          decl.device)

    stable_ids = [f"stable:{s.label}" for s in plan.stable]
    ex_id = "exploiter:target" if plan.exploiter is not None else None
    host = E.RustEnvOpponents(plan, n, load=load, pool=sources.pool, stable_ids=stable_ids, exploiter_id=ex_id,
                              self_play_fraction=float(sources.self_play_fraction),
                              pool_rng_seeds=[int(decl.run_seed) * 1000 + 5000 + i for i in range(n)],
                              rng_seeds=[int(decl.run_seed) * 1000 + i for i in range(n)])
    server = None
    if plan.n_policy_slots:
        server = E.PolicyOpponentServer(plan, svc, n, policy_seed=int(decl.policy_seed), seed_stride=1,
                                        run_seed=int(decl.run_seed), sampling="keyed")

    # ---- teams + the core
    table = TeamTable()
    stager = TeamStager(table, n, trainee_builder=trainee_builder, opponent_builder=opponent_builder,
                        route_builders=route_builders, run_seed=int(decl.run_seed),
                        team_wr_tracking=team_wr_tracking)
    terminal = decl.terminal if decl.terminal is not None else EP.PRODUCTION_TERMINAL
    spec = P.spec_json(n=n, threads=int(decl.threads), teams=list(table.teams), names=NAMES,
                       turn_limit=int(decl.turn_limit), refusal_budget=int(decl.refusal_budget),
                       bank_dir=decl.bank_dir, labels=fams, terminal=terminal,
                       opponents=plan.spec_rows(bots="external" if external_p2 is not None else "core"),
                       oracle_reveal=decl.oracle_reveal)
    t1 = time.perf_counter()
    core = open_core(decl, spec)
    emit(f"🦀 [RUST ENV] core up in {time.perf_counter() - t1:.1f}s: {n} envs x {decl.threads} threads "
         f"({decl.front} front end, {decl.profile} build), {len(table)} teams validated by use, label "
         f"families {list(fams)}, {len(routes)} routes")
    cfg = CollectorConfig(n_envs=n, trigger=trig, gamma=float(decl.gamma), gae_lambda=float(decl.gae_lambda),
                          run_seed=int(decl.run_seed), turn_limit=int(decl.turn_limit),
                          capacity=decl.capacity(trig), max_game_rows=decl.resolved_max_game_rows,
                          label_keys=label_keys,
                          respawn_budget=int(decl.respawn_budget),
                          victory_value=float(terminal["victory_value"]), fork=decl.fork is not None)
    col = RustCollector(cfg, core=core, obs_space=obs_space, svc=svc, trainee_slots=trainee_slots,
                        opponents=host, server=server, stager=stager, external_p2=external_p2)
    if decl.fork is not None:
        from agents.training.rust_rollout import fork as FK
        from utils.rust_env import ffi as F

        FK.check_terminal(terminal)
        FK.check_obs_keys(list(obs_space.spaces))
        col.fork = FK.RustForkPass(decl.fork, lib_path=F.default_path(decl.profile), nan_poison=decl.profile == "selfcheck",
                                   turn_limit=int(decl.turn_limit), victory_value=float(terminal["victory_value"]),
                                   target_hi=int(trig.target), max_rows_per_flush=int(svc.spec.max_rows_per_flush),
                                   obs_dim=int(obs_space.spaces[S.KEY_OBSERVATION].shape[0]), emit=emit)
    col.decl = decl
    col.extra_slots = extra_ids      # M5 Lane H: the declared eval slots (``extra_slots``' order)
    col.magnet_slot = magnet_slot    # CE-3d: T2's magnet slot (None = OFF); its weights are the caller's to load
    col.teacher_slot = teacher_slot  # GROW-1 stage A: T2's teacher slot (None = OFF); the template IS the teacher
    if teacher_slot is not None:
        emit(f"🦀 [RUST ENV] TEACHER slot {teacher_slot} (--online-teacher, GROW-1): one slot of the teacher's "
             f"architecture at the full bucket {buckets[-1]}; it serves every row of the filled buffer once per rollout")
    if magnet_slot is not None:
        emit(f"🦀 [RUST ENV] MAGNET slot {magnet_slot} (--magnet-kl-coef, CE-3d): one more slot of the trainee's group "
             f"at the full bucket {buckets[-1]}; it serves every row of the filled buffer once per rollout")
    if decl.overlap:                 # X14: the worker thread, its CUDA stream and the behaviour snapshots, at startup
        from agents.training.rust_rollout.overlap import OverlapRunner

        col.overlap = OverlapRunner(col, trainee_policy)
        emit(f"🦀 [RUST ENV] OVERLAP ON (--overlap-collect, X14): the next rollout plays on a worker thread during "
             f"each update from the process's 2nd update on (rows one version stale; decoupled-PPO objective; K9(b) on "
             f"a behaviour snapshot, {col.overlap.snapshots.nbytes / 2**20:.1f} MiB)")
    emit(f"🦀 [RUST ENV] collector: {trig.describe()}; arena {cfg.capacity:,} rows; opponent sampling "
         "keyed (gen3_keyed_draw_v1)")
    return col


def trainee_spaces(args: Any, mappings: Any = None) -> Tuple[Any, Any]:
    """``(observation_space, action_space)`` of the trainee this run's args declare — built by
    ``agents.training.trainee_spaces`` with NO env constructed (deletion pass U2), the same declaration
    the Python core's ``Gen3Env`` builds its space through, so a checkpoint loads identically on either."""
    from agents.training.trainee_spaces import trainee_spaces as _spaces
    return _spaces(args, mappings)
