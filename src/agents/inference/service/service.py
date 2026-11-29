"""THE INFERENCE SERVICE (M5 Lane T2): fixed weight slots x fixed buckets, a declared lifecycle.

Design, measurements and the API contract: ``designs/endstate/program_rust_core.md`` §2, the "T2
DESIGN" paragraph. In one breath: ``InferenceService(spec).startup()`` builds every slot replica in
stacked storage, builds the ``Engine`` (arenas, lanes, one compiled forward per bucket captured as
one CUDA graph per slot x bucket — backend ``graph`` — or one AOT package per group x bucket),
parity-gates EVERY slot x bucket (and, with lanes, every slot at once) on the committed real-obs
fixture, and FREEZES. After the freeze a ``flush()`` only packs, copies, replays and copies out —
it compiles, captures and allocates nothing, and three ``*_after_freeze`` counters prove it on
every call (plus a counted, warned reserved-byte growth, the one acquisition visible under
``expandable_segments:True``) — each charged only for what T2 itself did: memory that grew on T2's OWN streams
(``reserved_growth.StreamAttribution``, gen3_t2_stream_attribution_v1), dynamo graphs compiled and fp32 matmul-precision
changes made on T2's OWN thread (``guard_attribution``, gen3_t2_guard_attribution_v1); what a learner does beside a
worker-thread flush (X14's overlap) is counted FOREIGN. This module is the API, the scheduling and the lifecycle; ``engine.py`` executes.

Not thread-safe: one caller loop drives it (the M5 env core is in-process). Results are views into
the arenas, valid until the next ``flush()`` (a later read is a `CallerError`, never stale data).
"""
from __future__ import annotations

import contextlib
import threading
import time
from dataclasses import dataclass
import re
from typing import Any, Callable, Dict, FrozenSet, Iterator, List, Optional, Tuple

import numpy as np
import torch

from agents.action.ordering_integrity import check_obs_move_order
from agents.inference.service import guard_attribution as GA
from agents.inference.service import reserved_growth as RG
from agents.inference.service.engine import Engine, PlanItem
from agents.inference.service.integrity import check_host_outputs
from agents.inference.service.parity import ParityReport, fixture_rows, gate_slot, judge
from agents.inference.service.slots import SlotGroup
from agents.model.parity_probe import PERTURB_SEED, perturbed_parameters, rung_seed
from agents.inference.service.spec import (
    CallerError, LifecycleViolation, OutputIntegrityError, ParityFailure, Priority, ServiceError, ServiceSpec,
    VacuousParity,
)

#: The path label of a real-weights verdict taken with the vacuity guard waived — only ever after a
#: perturbed rung passed on the same slot and graph (`ParityReport.path`).
_WAIVED = "real (vacuity waived)"


def _vacuous_detail(exc: BaseException) -> str:
    """The ``<quantity> spread <x> <= bar <y>`` clause of a vacuity refusal (or the whole message)."""
    m = re.search(r"VACUOUS — (.*?)\. A quantity", str(exc))
    return m.group(1) if m else str(exc)



@dataclass
class Decision:
    """``logp [n, A]`` (illegal = -inf), ``value [n]``, ``greedy [n]`` — device tensors."""

    logp: torch.Tensor
    value: torch.Tensor
    greedy: torch.Tensor

    def numpy(self) -> Tuple[np.ndarray, np.ndarray, np.ndarray]:
        return self.logp.cpu().numpy(), self.value.cpu().numpy(), self.greedy.cpu().numpy()


class Ticket:
    """One submitted request. ``result()`` after the flush that served it (and before the next)."""

    def __init__(self, svc: "InferenceService", slot: int, obs: np.ndarray, mask: np.ndarray,
                 priority: Priority, seq: int):
        self._svc, self.slot, self.obs, self.mask = svc, slot, obs, mask
        self.priority, self.seq, self.n = priority, seq, int(obs.shape[0])
        self._epoch: Optional[int] = None
        self._off = -1

    @property
    def done(self) -> bool:
        return self._epoch is not None

    def result(self) -> Decision:
        svc = self._svc
        if svc._poison is not None:
            raise LifecycleViolation(f"the service is POISONED ({svc._poison}); no result is valid")
        if self._epoch is None:
            raise CallerError(f"ticket {self.seq} (slot {self.slot}) has not been served — flush()")
        if self._epoch != svc._epoch:
            raise CallerError(f"ticket {self.seq}: its result was overwritten by a later flush "
                              "(results are valid until the next flush; copy what you keep)")
        sl = slice(self._off, self._off + self.n)
        e = svc.engine
        return Decision(e.out_logp[sl], e.out_value[sl], e.out_greedy[sl])

    def host(self) -> Tuple[np.ndarray, np.ndarray, np.ndarray]:
        """``(logp, value, greedy)`` as NumPy VIEWS into the pinned host output arena (the flush
        copied every output there in one transfer). Waits for that transfer; same validity rule
        as ``result()``: copy what you keep before the next flush."""
        self.result()                                   # the validity checks
        e = self._svc.engine
        e.wait_host()
        self._svc._verify_host()                        # the whole flush, once (gen3_t2_output_integrity_v1)
        sl = slice(self._off, self._off + self.n)
        return e.host_out[0][sl].numpy(), e.host_out[1][sl].numpy(), e.host_out[2][sl].numpy()


def _alloc_marks(device: torch.device) -> RG.Marks:
    """`reserved_growth.Marks` on ``device``: three CUMULATIVE ``torch.cuda.memory_stats`` counters read from ONE
    call (all 0 off CUDA).

    ``segment.all.allocated`` counts the default caching allocator's ``cudaMalloc`` segments; under
    ``expandable_segments:True`` (the launcher's setting for every child) it reads 0 forever.
    ``reserved_bytes.all.allocated`` counts every byte the allocator ever added to its reservation,
    an expandable segment's newly MAPPED pages included (K6 measured reserved steps of +36 / +120 MiB
    under ``expandable_segments`` while the segment counters read 0) — cumulative, so a release
    (``empty_cache``) inside the window can never cancel a growth. ``reserved_bytes.all.freed`` tells
    `RG.StreamAttribution` that a release happened (its per-stream baseline must be re-read)."""
    if device.type != "cuda":
        return RG.Marks(0, 0, 0)
    st = torch.cuda.memory_stats(device)
    return RG.Marks(int(st.get("segment.all.allocated", 0)), int(st.get("reserved_bytes.all.allocated", 0)),
                    int(st.get("reserved_bytes.all.freed", 0)))


def _alloc_segments(device: torch.device) -> List[Dict[str, Any]]:
    """The caching allocator's segments on ``device`` (``torch.cuda.memory_snapshot()``: each carries its ``stream``,
    ``total_size``, ``address`` and ``is_expandable``) — read by `RG.StreamAttribution` only when a mark moved."""
    if device.type != "cuda":
        return []
    idx = device.index if device.index is not None else torch.cuda.current_device()
    return [seg for seg in torch.cuda.memory_snapshot() if int(seg.get("device", idx)) == idx]


def _t2_streams(engine: Any, device: torch.device) -> FrozenSet[int]:
    """The streams T2 allocates on in a window: its lanes' streams and the CALLING thread's current stream (the
    learner's default stream in a serial run, the overlap worker's own stream under X14)."""
    if device.type != "cuda":
        return frozenset()
    lanes = [int(s.cuda_stream) for s in getattr(engine, "streams", ())]
    return frozenset(lanes + [int(torch.cuda.current_stream(device).cuda_stream)])


def _dynamo_graphs() -> int:
    from agents.model.compile_control import dynamo_graphs_total

    return dynamo_graphs_total()


def _graph_marks() -> Any:
    """`compile_control.GraphMarks` (the per-thread ledger of dynamo graph compiles, instrumented on first read) or
    ``None`` when torch's counter is not the shape it expects (the guard then books the window process-wide)."""
    from agents.model.compile_control import thread_graph_marks

    return thread_graph_marks()


class InferenceService:
    def __init__(self, spec: ServiceSpec):
        spec.validate()
        self.spec = spec
        self.device = torch.device(spec.device)
        self.buckets: Tuple[int, ...] = tuple(int(b) for b in spec.buckets)
        self.state = "DECLARED"
        self.counters: Dict[str, int] = {
            "compiles_after_freeze": 0, "captures_after_freeze": 0,
            "cuda_segments_after_freeze": 0, "cuda_reserved_bytes_after_freeze": 0,
            "cuda_reserved_growths_after_freeze": 0, "rows_served": 0, "rows_padded": 0, "batches": 0,
            "loads": 0, "flushes": 0, **{k: 0 for k in RG.ATTRIBUTION_KEYS}, **{k: 0 for k in GA.GUARD_ATTRIBUTION_KEYS}}
        self.batches_by_bucket: Dict[int, int] = {b: 0 for b in self.buckets}
        self.startup_reports: List[ParityReport] = []
        #: How many parity verdicts each PATH produced (``ParityReport.path``: the perturbed rung's
        #: seed and scale kept) — startup and loads. In ``stats()``.
        self.parity_paths: Dict[str, int] = {}
        self.startup_seconds: Dict[str, float] = {}
        #: Wall seconds every ``load`` spent (copy + both copy checks + the every-bucket gate), summed.
        self.load_seconds = 0.0
        self._pending: List[Ticket] = []
        self._seq = 0
        self._epoch = 0
        self._poison: Optional[str] = None
        #: gen3_t2_output_integrity_v1: the last flush's ``(slot, seq, arena offset, the ticket's own mask)`` and
        #: the epoch whose host outputs `_verify_host` has passed.
        self._served: List[Tuple[int, int, int, np.ndarray]] = []
        self._verified = -1
        #: gen3_t2_stream_attribution_v1: which part of a window's growth is T2's (its counters join ``counters``)
        self._attr = RG.StreamAttribution(lambda: _alloc_segments(self.device), self.counters)

    # ------------------------------------------------------------------ lifecycle
    def _require(self, *states: str) -> None:
        if self._poison is not None:
            raise LifecycleViolation(f"the service is POISONED ({self._poison}); every call refuses")
        if self.state not in states:
            raise LifecycleViolation(f"{self.state}: this call needs state {states}")

    def _die(self, why: str, exc: Optional[BaseException] = None) -> None:
        self._poison = why
        self.state = "POISONED"
        if exc is not None and not isinstance(exc, ServiceError):
            raise LifecycleViolation(why) from exc

    @contextlib.contextmanager
    def _frozen_guard(self, where: str) -> Iterator[None]:
        """Count what a steady-state call acquired; a compile, a capture or a new segment poisons the
        service. RESERVED-byte growth (the only acquisition visible under ``expandable_segments``)
        is counted and warned — ``reserved_growth.RESERVED_GROWTH_POISONS`` says why it does not poison yet.
        Segments and reserved bytes are T2's OWN: what grew on T2's streams (`RG.StreamAttribution`,
        gen3_t2_stream_attribution_v1) — a learner allocation on another stream in the same window is FOREIGN.
        Dynamo graphs and the fp32 matmul precision are T2's OWN the same way, by THREAD (`GA`,
        gen3_t2_guard_attribution_v1): the thread that entered the guard is T2's, so a learner compile or precision
        change on another thread in the window is FOREIGN (counted, never fatal)."""
        tid = threading.get_ident()
        g0, c0 = _dynamo_graphs(), self.engine.captures
        gm0, pr0 = _graph_marks(), GA.PRECISION.read()
        m0 = _alloc_marks(self.device)
        self._attr.enter(m0)
        streams = _t2_streams(self.engine, self.device)
        yield
        own = self._attr.exit(m0, _alloc_marks(self.device), streams)
        compiles = GA.attribute_compiles(gm0, _graph_marks(), tid, _dynamo_graphs() - g0)
        dg, ds, dr = compiles.own, own.own_segments, own.own_bytes
        dc = self.engine.captures - c0
        self.counters["compiles_after_freeze"] += max(dg, 0)
        self.counters[GA.FOREIGN_COMPILES_KEY] += compiles.foreign
        self.counters[GA.COMPILE_FALLBACKS_KEY] += int(compiles.fallback)
        self.counters["cuda_segments_after_freeze"] += max(ds, 0)
        self.counters["captures_after_freeze"] += max(dc, 0)
        why = RG.note_growth(self.counters, where, dr)      # counted + warned; fatal only once armed
        if why is not None and ds <= 0:
            self._die(why)
            raise LifecycleViolation(why)
        if dg > 0 or ds > 0 or dc > 0:
            why = (f"{where} acquired after the freeze: {dg} dynamo graphs, {ds} CUDA segments, "
                   f"{dc} graph captures (the declared lifecycle allows none)")
            self._die(why)
            raise LifecycleViolation(why)
        verdict = GA.PRECISION.verdict(self._precision, pr0, tid)
        if verdict.kind == GA.FOREIGN:
            GA.note_foreign(self.counters, GA.FOREIGN_PRECISION_KEY, f"{where}: {verdict.detail}")
        elif verdict.kind != GA.OK:
            self.counters[GA.PRECISION_FALLBACKS_KEY] += int(verdict.kind == GA.UNKNOWN)
            why = f"{where}: {verdict.detail}"
            self._die(why)
            raise LifecycleViolation(why)

    def startup(self) -> "InferenceService":
        self._require("DECLARED")
        self.state = "STARTING"
        try:
            self._startup()
        except BaseException as exc:
            self._die(f"startup failed: {type(exc).__name__}: {exc}", exc)
            raise
        self.state = "FROZEN"
        return self

    def _startup(self) -> None:
        t0 = time.perf_counter()
        GA.PRECISION.install()                  # gen3_t2_guard_attribution_v1: record WHO sets the matmul precision / compiles a graph
        _graph_marks()                          # (an unavailable ledger is a counted fallback at the guard, not a startup failure)
        self._precision = torch.get_float32_matmul_precision()
        self.groups =[SlotGroup(g, self.device) for g in self.spec.groups]
        dims = {(int(g.policies[0].observation_space["observation"].shape[0]),
                 int(g.policies[0].action_space.n)) for g in self.groups}
        if len(dims) != 1:
            raise ServiceError(f"slot groups disagree on (obs_dim, n_actions): {sorted(dims)}")
        self.obs_dim, self.n_actions = dims.pop()
        self._slots: List[Tuple[int, int]] = [(gi, i) for gi, g in enumerate(self.groups)
                                              for i in range(g.n_slots)]
        self.engine = Engine(groups=self.groups, slots=self._slots, device=self.device,
                             buckets=self.buckets, backend=self.spec.backend,
                             max_rows=int(self.spec.max_rows_per_flush), lanes=int(self.spec.lanes),
                             obs_dim=self.obs_dim, n_actions=self.n_actions,
                             artifact_dir=self.spec.artifact_dir,
                             slot_caps=tuple(int(c) for c in self.spec.slot_bucket_caps),
                             lead_slots=tuple(int(x) for x in self.spec.lead_slots),
                             grouped=tuple(int(x) for x in self.spec.grouped_slots))
        if self.spec.backend == "aot":
            from agents.inference.service import aot

            aot.check_available()
        self.startup_seconds["allocate"] = time.perf_counter() - t0
        t1 = time.perf_counter()
        self.engine.build()
        self.startup_seconds["build"] = time.perf_counter() - t1
        t2 = time.perf_counter()
        for gi, g in enumerate(self.groups):
            for i in range(g.n_slots):
                for b in self.engine.slot_buckets[self._slots.index((gi, i))]:
                    self.startup_reports.extend(self._gate(gi, i, b))
        for b in self.buckets:                  # every slot AT ONCE: lanes replay concurrently
            self.startup_reports.extend(self._gate_concurrent(b))
        self.startup_seconds["parity"] = time.perf_counter() - t2
        if self.device.type == "cuda":
            torch.cuda.synchronize(self.device)

    # ------------------------------------------------------------------ slots
    def slot(self, group: str, index: int) -> int:
        """The global slot id of ``group``'s ``index``-th slot."""
        self._require("FROZEN")
        names = [g.name for g in self.groups]
        if group not in names:
            raise CallerError(f"no slot group {group!r} (declared: {names})")
        gi = names.index(group)
        if not 0 <= int(index) < self.groups[gi].n_slots:
            raise CallerError(f"slot group {group!r} has {self.groups[gi].n_slots} slots, not {index}")
        return self._slots.index((gi, int(index)))

    def model_id(self, slot: int) -> str:
        gi, i = self._slot(slot)
        return self.groups[gi].model_ids[i]

    def _slot(self, slot: int) -> Tuple[int, int]:
        if not 0 <= int(slot) < len(self._slots):
            raise CallerError(f"slot {slot} is not declared (0..{len(self._slots) - 1})")
        return self._slots[int(slot)]

    def load(self, slot: int, policy: Any, model_id: str) -> ParityReport:
        """Copy ``policy``'s weights into ``slot`` (in place), then VERIFY the slot twice over:

        1. the slot's storage is BIT-EXACT with ``policy``'s state dict on every key and alias
           (`SlotGroup.verify_copy`, P10 F3, `gen3_slot_copy_verify_v1`) — the parity gate's eager
           reference is the slot's own replica, whose parameters are views into the same storage the
           served forward reads, so parity alone cannot tie the slot to ``policy``;
        2. the parity gate at EVERY bucket the slot serves (P10 F8, `gen3_load_gates_every_bucket_v1`)
           — a miscompile can be weight-dependent, so a bucket the new weights were never judged at
           is not proven; then the copy is checked again, which also proves the perturbed rungs
           restored the slot bit-exactly.

        A mismatch is `SlotArchMismatch` (the slot is untouched); a copy or parity failure POISONS the
        service (the weights are in the slot and disagree with what was asked for, or with eager).
        Returns the first REAL-weights report (the smallest bucket's)."""
        self._require("FROZEN")
        gi, i = self._slot(slot)
        group = self.groups[gi]
        sd = group.check_loadable(policy)
        where = f"load(slot {slot}, {model_id!r})"
        t0 = time.perf_counter()
        try:
            with self._frozen_guard(where):
                group.copy_in(i, sd)
                group.verify_copy(i, sd, where)
        except ParityFailure as exc:
            self._die(f"{where} failed: {exc}")
            raise
        group.model_ids[i] = str(model_id)
        self.counters["loads"] += 1
        reports: List[ParityReport] = []
        try:
            for b in self.engine.slot_buckets[slot]:
                reports.extend(self._gate(gi, i, b))
            with self._frozen_guard(where):
                group.verify_copy(i, sd, f"{where} after its parity gate")
        except ParityFailure as exc:
            self._die(f"{where} failed parity: {exc}")
            raise
        self.load_seconds += time.perf_counter() - t0
        return reports[0]

    def _gate_concurrent(self, b: int) -> List[ParityReport]:
        """ONE flush carrying every slot's fixture rows (a full chunk of bucket ``b``), so every
        lane replays at the same time, each slot judged against its own eager reference. The
        per-slot gate runs one slot per flush and can never see two lanes interfere (the shared
        cuBLAS-workspace defect read 0.048 on log-probs only under concurrency).

        FLAT weights (gen3_fresh_parity_probe_v1, gen3_parity_perturb_ladder_v1): if any slot's
        comparison is vacuous, the flush is re-run with EVERY slot perturbed in place (a different
        seed per slot, so concurrent slots compute different functions) up the declared ladder until
        one rung is informative, then once more on the real weights with the vacuity guard waived;
        the real reports come first."""
        on_b = [s for s in range(len(self._slots)) if b in self.engine.slot_buckets[s]]
        # X45: a grouped range serves its slots in ONE forward, so one flush carrying every slot's rows is
        # also the only gate that judges each slot's decision taken TOGETHER with the others (lanes or not)
        grouped = any(sum(1 for s in on_b if s in rng[3]) >= 2 for rng in self.engine.ranges)
        lanes = self.engine.n_lanes >= 2 and len(on_b) >= 2 and len({self.engine.lane_of(s) for s in on_b}) >= 2
        if not (lanes or grouped):
            return []
        try:
            return self._concurrent_once(b, tag="", allow_vacuous=False, path="real")
        except VacuousParity as exc:
            def at(scale: float, k: int) -> List[ParityReport]:
                base = rung_seed(k)
                path = f"perturbed seed={base}+slot scale={scale:g}"
                with contextlib.ExitStack() as stack:
                    for s, (gi, i) in enumerate(self._slots):
                        stack.enter_context(perturbed_parameters(
                            self.groups[gi].policies[i], seed=base + s, scale=scale))
                    return self._concurrent_once(b, tag=f" [{path}]", allow_vacuous=False, path=path)
            probe = self._climb(at, exc, where=f"{self.spec.backend} CONCURRENT bucket={b}")
            return self._concurrent_once(b, tag="", allow_vacuous=True,
                                         path=_WAIVED) + probe

    def _climb(self, judge_at: Callable[[float, int], List[ParityReport]], vacuous: VacuousParity,
               *, where: str) -> List[ParityReport]:
        """gen3_parity_perturb_ladder_v1: judge at each rung of ``spec.perturb_ladder`` IN ORDER and
        return the FIRST informative rung's reports. A rung that is still vacuous moves on; any other
        `ParityFailure` (a real divergence) raises at once. No informative rung ⇒ `VacuousParity`
        naming every rung's spreads — fail-closed, never a pass."""
        tried = [f"real weights: {_vacuous_detail(vacuous)}"]
        # `ServiceSpec.validate` already bounds every rung at `PERTURB_MAX_SCALE` (the bars' calibrated range).
        ladder = tuple(self.spec.perturb_ladder)
        for scale, k in ladder:
            try:
                return judge_at(float(scale), int(k))
            except VacuousParity as exc:
                tried.append(f"scale {float(scale):g} seed+{int(k)}: {_vacuous_detail(exc)}")
        raise VacuousParity(
            f"{where}: VACUOUS on the real weights and on every rung of the declared perturbation "
            f"ladder {ladder or '(EMPTY — the perturbed path is disabled)'} (seed {PERTURB_SEED}) — "
            f"{'; '.join(tried)}. A comparison that does not vary cannot tell a miscompile from a "
            f"match, so the slot is REFUSED (not passed). A NaN-free policy whose V / log-probs no "
            f"rung moves is degenerate — inspect its heads before serving it.") from vacuous

    def _concurrent_once(self, b: int, *, tag: str, allow_vacuous: bool,
                         path: str) -> List[ParityReport]:
        guard = self._frozen_guard if self.state == "FROZEN" else self._startup_guard
        obs, mask = fixture_rows(self.obs_dim, b)
        plan: List[PlanItem] = [(s, gi, i, obs, mask) for s, (gi, i) in enumerate(self._slots)
                                if b in self.engine.slot_buckets[s]]   # gen3_slot_bucket_caps_v1
        self._epoch += 1
        with guard(f"concurrent parity bucket={b}"):
            offsets, _ = self.engine.execute(plan)
        if self.device.type == "cuda":
            torch.cuda.current_stream(self.device).synchronize()
        e = self.engine
        o = torch.as_tensor(obs, device=self.device)
        m = torch.as_tensor(mask, device=self.device)
        reports = []
        for (s, gi, i, _, _), off in zip(plan, offsets):
            sl = slice(off, off + b)
            reports.append(judge(
                where=f"{self.spec.backend} CONCURRENT lanes={e.n_lanes}{' grouped' if s in e.grouped_of else ''} "
                  f"slot={s} bucket={b}{tag}",
                policy=self.groups[gi].policies[i], obs=o, mask=m,
                served=(e.out_logp[sl].clone(), e.out_value[sl].clone(), e.out_greedy[sl].clone()),
                allow_vacuous=allow_vacuous, path=path))
        self._count(reports)
        return reports

    def _gate(self, gi: int, i: int, b: int) -> Tuple[ParityReport, ...]:
        g = self.groups[gi]
        guard = self._frozen_guard if self.state == "FROZEN" else self._startup_guard
        where = f"{self.spec.backend} group={g.name} slot={i} bucket={b}"

        slot = self._slots.index((gi, i))

        def serve(obs: np.ndarray, mask: np.ndarray) -> Tuple[torch.Tensor, ...]:
            n = obs.shape[0]
            if n not in (b, b - 1):
                raise ServiceError(f"parity rows {n} do not exercise bucket {b}")
            self._epoch += 1                     # a gate run overwrites the output arena
            with guard(f"parity {where}"):       # the service's own execution only, through the
                self.engine.execute([(slot, gi, i, obs, mask)])      # REAL staging path
            e = self.engine
            if self.device.type == "cuda":
                torch.cuda.current_stream(self.device).synchronize()
            return (e.out_logp[:n].clone(), e.out_value[:n].clone(), e.out_greedy[:n].clone())

        def run(path: str, *, tag: str = "", allow_vacuous: bool = False) -> Tuple[ParityReport, ...]:
            reports = gate_slot(where=f"{where}{tag}", policy=g.policies[i], obs_dim=self.obs_dim,
                                bucket=b, device=self.device, serve=serve,
                                allow_vacuous=allow_vacuous, path=path)
            self._count(reports)
            return reports

        try:
            return run("real")
        except VacuousParity as exc:
            # FLAT weights cannot judge the slot: a FRESH policy (zero-init pointer head ⇒ constant
            # log-probs, gen3_fresh_parity_probe_v1) or a COLLAPSED critic (a saturated win-prob
            # head ⇒ constant V, gen3_parity_perturb_ladder_v1). Judge the SAME slot and graph on a
            # seeded perturbation of its weights — in place (the slot's parameters are views into
            # the group's stacked storage, which the graphs read), restored bit-exactly, private RNG
            # — at the first INFORMATIVE rung of the declared ladder, then the real weights with the
            # vacuity guard waived. The real report stays first (`load` returns reports[0]).
            def at(scale: float, k: int) -> List[ParityReport]:
                seed = rung_seed(k)
                path = f"perturbed seed={seed} scale={scale:g}"
                with perturbed_parameters(g.policies[i], seed=seed, scale=scale):
                    return list(run(path, tag=f" [{path}]"))
            probe = self._climb(at, exc, where=where)
            return run(_WAIVED, allow_vacuous=True) + tuple(probe)

    def _count(self, reports: Any) -> None:
        for r in reports:
            self.parity_paths[r.path] = self.parity_paths.get(r.path, 0) + 1

    @contextlib.contextmanager
    def _startup_guard(self, where: str) -> Iterator[None]:
        yield

    # ------------------------------------------------------------------ requests
    def submit(self, slot: int, obs: Any, mask: Any, priority: Priority = Priority.ROLLOUT) -> Ticket:
        self._require("FROZEN")
        self._slot(slot)
        # COPIED: a caller's rows are often a view into a buffer its env core rewrites on the next
        # step (Lane A/B's column mappings); a ticket must hold what was submitted, not what that
        # buffer holds at flush time.
        o = np.array(obs, dtype=np.float32, order="C", copy=True)
        m = np.array(mask, dtype=bool, order="C", copy=True)
        if o.ndim != 2 or o.shape[1] != self.obs_dim:
            raise CallerError(f"obs must be [n, {self.obs_dim}] float32, got {o.shape}")
        if m.shape != (o.shape[0], self.n_actions):
            raise CallerError(f"mask must be [n, {self.n_actions}] bool, got {m.shape}")
        if o.shape[0] < 1:
            raise CallerError("a request needs at least one row")
        if o.shape[0] > self.spec.max_rows_per_flush:
            raise CallerError(f"{o.shape[0]} rows exceed max_rows_per_flush "
                              f"{self.spec.max_rows_per_flush} (the declared arena)")
        if not m.any(axis=1).all():
            raise CallerError("a row with no legal action has no decision to serve")
        # gen3_move_legality_by_id_v1: THE model boundary for every served row (rollout, opponents, eval)
        # — our active's request-order block must map one-to-one onto its sorted move slots and agree
        # with the mask it is served with, or the model would score / gate the wrong move. RAISES
        # (`OrderingMismatchError`): a data-integrity failure, never a caller mistake to retry.
        check_obs_move_order(o, m, where=f"InferenceService.submit(slot {int(slot)})")
        t = Ticket(self, int(slot), o, m, Priority(priority), self._seq)
        self._seq += 1
        self._pending.append(t)
        return t

    def score(self, slot: int, obs: Any, mask: Any, priority: Priority = Priority.ROLLOUT) -> Decision:
        """Submit + flush for a synchronous caller (serves anything else pending too)."""
        t = self.submit(slot, obs, mask, priority)
        self.flush()
        if not t.done:                                  # a lower class beyond the filler budget
            self.drain()
        return t.result()

    @property
    def pending_rows(self) -> Dict[str, int]:
        out = {p.name: 0 for p in Priority}
        for t in self._pending:
            out[t.priority.name] += t.n
        return out

    def _chunks(self, n: int, slot: Optional[int] = None) -> List[Tuple[int, int]]:
        return self.engine.chunks(n, slot)

    def flush(self) -> int:
        """Serve every ROLLOUT row, then up to ``filler_batches_per_flush`` batches of the rest."""
        return self._flush(filler_budget=int(self.spec.filler_batches_per_flush))

    def drain(self) -> int:
        """Serve everything pending, one arena-full per flush."""
        total = 0
        while self._pending:
            total += self._flush(filler_budget=None)
        return total

    def _flush(self, filler_budget: Optional[int]) -> int:
        self._require("FROZEN")
        R = int(self.spec.max_rows_per_flush)
        rollout = [t for t in self._pending if t.priority == Priority.ROLLOUT]
        rows = sum(t.n for t in rollout)
        if rows > R:
            raise CallerError(f"{rows} ROLLOUT rows pending exceed max_rows_per_flush {R} "
                              "(the declared arena); flush more often or declare a larger arena")
        admitted = list(rollout)
        used = 0
        for t in sorted((t for t in self._pending if t.priority != Priority.ROLLOUT),
                        key=lambda t: (t.priority, t.seq)):         # FIFO within a class: stop,
            if filler_budget is not None:                            # never skip ahead
                need = len(self._chunks(t.n, t.slot))
                if filler_budget == 0 or (used > 0 and used + need > filler_budget):
                    break
                used += need
            if rows + t.n > R:
                break
            admitted.append(t)
            rows += t.n
        if not admitted:
            return 0
        self._epoch += 1
        plan: List[PlanItem] = []
        for t in admitted:
            gi, i = self._slot(t.slot)
            plan.append((t.slot, gi, i, t.obs, t.mask))
        try:
            with self._frozen_guard("flush"):
                offsets, per_bucket = self.engine.execute(plan)
        except BaseException as exc:         # a half-served flush must never be read as served
            if self._poison is None:
                self._die(f"flush failed mid-way: {type(exc).__name__}: {exc}")
            raise
        for t, off in zip(admitted, offsets):
            t._off, t._epoch = off, self._epoch
        self._served = [(t.slot, t.seq, t._off, t.mask) for t in admitted]
        for b, k in per_bucket.items():
            self.batches_by_bucket[b] += k
            self.counters["batches"] += k
        self.counters["rows_padded"] += sum(b * k for b, k in per_bucket.items()) - rows
        done = {id(t) for t in admitted}
        self._pending = [t for t in self._pending if id(t) not in done]
        self.counters["flushes"] += 1
        self.counters["rows_served"] += rows
        return rows

    def _verify_host(self) -> None:
        """gen3_t2_output_integrity_v1: at the FIRST host read of a flush (its transfer has landed), EVERY row the
        flush served is checked against the mask its ticket was submitted with (``integrity.check_host_outputs``).
        The whole flush, not the reader's own rows: one row that is not a decision for its mask means the device
        or a transfer did not compute the function of its inputs, and then no row of the flush is evidence of
        anything. A failure POISONS the service, so nothing of the flush (or after it) is handed out."""
        if self._verified == self._epoch:
            return
        served = sorted(self._served, key=lambda s: s[2])        # by arena offset: the rows are contiguous from 0
        mask = np.concatenate([m for _, _, _, m in served])
        rows = mask.shape[0]

        def owner(r: int) -> str:
            slot, seq, off, _m = [s for s in served if s[2] <= r][-1]
            return f"slot {slot}, ticket {seq}, its row {r - off}"

        logp, value, greedy = (a.numpy()[:rows] for a in self.engine.host_out)
        try:
            check_host_outputs(logp, value, greedy, mask, owner=owner,
                               where=f"T2 flush {self._epoch} ({len(served)} tickets, {rows} rows)")
        except OutputIntegrityError as exc:
            self._die(f"output integrity: {exc}")
            raise
        self._verified = self._epoch

    # ------------------------------------------------------------------ reporting
    def stats(self) -> Dict[str, Any]:
        out: Dict[str, Any] = dict(self.counters)
        out["state"] = self.state
        out["batches_by_bucket"] = dict(self.batches_by_bucket)
        out["slots"] = len(getattr(self, "_slots", ()))
        eng = getattr(self, "engine", None)
        out["graphs"] = len(eng.graphs) if eng is not None else 0
        out["packages"] = len(eng.packages) if eng is not None else 0
        out["lanes"] = eng.n_lanes if eng is not None else 0
        if self.spec.lead_slots:                # gen3_t2_lead_lanes_v1 (absent when OFF)
            out["lead_slots"] = [int(x) for x in self.spec.lead_slots]
        if self.spec.grouped_slots:             # X45 gen3_t2_grouped_forward_v1 (absent when OFF)
            out["grouped_slots"] = [int(x) for x in self.spec.grouped_slots]
            out["grouped_rounds"] = int(eng.grouped_rounds) if eng is not None else 0
        out["startup_seconds"] = dict(self.startup_seconds)
        out["load_seconds"] = float(self.load_seconds)
        out["parity_paths"] = dict(self.parity_paths)
        return out
