"""CPU BENCHMARK of the edge-bias assembly (`gen3_edge_bias_assembly_v1`, `edge_bias_assembly.py`): the learner's
micro-step with `EdgeBias` at ``slices`` (the default) against ``blocks``, on the K9 learner golden's real rows.

    python -m agents.model.edge_bias_assembly_benchmark --rows 256 --reps 7 --out result.json

TWO READS, both interleaved (slices, blocks, blocks, slices, ...) so drift on a shared box lands on both arms,
each on two clocks: ``wall`` and ``cpu`` (this thread's CPU time, which does not count time spent descheduled;
read ``cpu`` when the load average is above the cores the process may use):

* ``micro_step``: one eager forward of R1 (`instrumented_ppo.micro_step.micro_step`, every production loss) and
  its backward, timed separately;
* ``edge_only``: `EdgeBias.forward` alone on the inputs that forward handed it, and the backward of a fixed
  cotangent through it. This is the part the flag changes.

It also CHECKS what it times: the two arms' losses and every parameter gradient must be bit-identical, or it exits
non-zero without a result.

🚨 A CPU number. The GPU runs R1 compiled; whether Inductor already fuses the slice writes there is UNMEASURED
(`designs/endstate/design_compute_efficiency.md` §1.4). Never quote this ratio as a GPU saving.
A benchmark warns, it never stretches: the load average is recorded, never used to rescale.
"""
from __future__ import annotations

import argparse
import json
import os
import statistics
import sys
import time
from typing import Any, Dict, List, Optional, Sequence, Tuple

import torch

from agents.model.edge_bias_assembly import set_assembly
from agents.model.team_transformer import EDGE_BIAS_ASSEMBLIES, EdgeBias


#: (wall ms, this thread's CPU ms). On a shared box the wall clock counts time spent descheduled; the thread's
#: CPU time does not (one torch thread, so it is the work done). Both are reported; neither is rescaled.
_Ms = Tuple[float, float]


def _now() -> Tuple[float, float]:
    return time.perf_counter(), time.thread_time()


def _ms(a: Tuple[float, float], b: Tuple[float, float]) -> _Ms:
    return 1000.0 * (b[0] - a[0]), 1000.0 * (b[1] - a[1])


def _r1_args(model: Any, rows: int) -> Tuple[Any, ...]:
    from agents.model.compile_regions import r1_batch

    b = r1_batch(model, rows)
    st = model._micro_static(model._resolve_fold_flags())
    return (model.policy, b.obs, b.actions, b.action_masks, b.old_log_prob, b.old_values, b.advantages,
            b.returns, st)


def _grads(model: Any) -> List[Optional[torch.Tensor]]:
    return [None if p.grad is None else p.grad.detach().clone() for p in model.policy.parameters()]


def _one_micro(model: Any, args: Tuple[Any, ...]) -> Tuple[_Ms, _Ms, torch.Tensor, List[Optional[torch.Tensor]]]:
    from agents.training.instrumented_ppo.micro_step import micro_step

    model.policy.optimizer.zero_grad(set_to_none=True)
    t0 = _now()
    out = micro_step(*args)
    t1 = _now()
    out.loss.backward()
    t2 = _now()
    return _ms(t0, t1), _ms(t1, t2), out.loss.detach().clone(), _grads(model)


def _capture_edge_call(model: Any, args: Tuple[Any, ...]) -> Tuple[EdgeBias, Tuple[Any, ...], Dict[str, Any]]:
    """The (module, args, kwargs) of the ONE `EdgeBias.forward` a micro-step makes, detached copies."""
    from agents.training.instrumented_ppo.micro_step import micro_step

    edge = next((m for m in model.policy.modules() if isinstance(m, EdgeBias)), None)
    if edge is None:
        raise SystemExit("this network has no EdgeBias (edge families off): nothing to benchmark")
    seen: List[Tuple[Tuple[Any, ...], Dict[str, Any]]] = []

    def det(v: Any) -> Any:
        if isinstance(v, torch.Tensor):
            return v.detach().clone()
        if isinstance(v, dict):
            return {k: det(x) for k, x in v.items()}
        if isinstance(v, (tuple, list)):
            return type(v)(det(x) for x in v)
        return v

    h = edge.register_forward_pre_hook(lambda _m, a, kw: seen.append((det(a), det(kw))), with_kwargs=True)
    try:
        with torch.no_grad():
            micro_step(*args)
    finally:
        h.remove()
    if len(seen) != 1:
        raise SystemExit(f"expected one EdgeBias call per micro-step, saw {len(seen)}")
    return edge, seen[0][0], seen[0][1]


def _one_edge(edge: EdgeBias, a: Tuple[Any, ...], kw: Dict[str, Any], cot: torch.Tensor
              ) -> Tuple[_Ms, _Ms, torch.Tensor, List[torch.Tensor]]:
    for p in edge.parameters():
        p.grad = None
    bias = a[0].clone()                                  # the slice path writes into it
    t0 = _now()
    out = edge(bias, *a[1:], **kw)
    t1 = _now()
    (out * cot).sum().backward()
    t2 = _now()
    return (_ms(t0, t1), _ms(t1, t2), out.detach().clone(),
            [p.grad.detach().clone() for p in edge.parameters() if p.grad is not None])


def _same(a: Sequence[Optional[torch.Tensor]], b: Sequence[Optional[torch.Tensor]]) -> bool:
    return len(a) == len(b) and all((x is None and y is None) or (x is not None and y is not None and torch.equal(x, y))
                                    for x, y in zip(a, b))


def _summary(ms: Dict[str, List[Tuple[_Ms, _Ms]]]) -> Dict[str, Any]:
    """Per arm and per clock (``wall`` / ``cpu``): the median forward, backward and total, and the blocks / slices
    ratio of each median."""
    out: Dict[str, Any] = {}
    for ci, clock in enumerate(("wall", "cpu")):
        per: Dict[str, Any] = {}
        for arm, rows in ms.items():
            f, b = [r[0][ci] for r in rows], [r[1][ci] for r in rows]
            tot = [x + y for x, y in zip(f, b)]
            per[arm] = {"forward_ms_median": statistics.median(f), "backward_ms_median": statistics.median(b),
                        "total_ms_median": statistics.median(tot), "total_ms_min": min(tot), "n": len(rows)}
        per["blocks_over_slices"] = {q: per["blocks"][f"{q}_ms_median"] / per["slices"][f"{q}_ms_median"]
                                     for q in ("forward", "backward", "total")}
        out[clock] = per
    return out


def run(rows: int, reps: int, trunk_precision: str) -> Dict[str, Any]:
    from agents.training import learner_golden as L

    torch.set_num_threads(1)
    model = L.build_learner(trunk_precision=trunk_precision)
    args = _r1_args(model, rows)
    order = [EDGE_BIAS_ASSEMBLIES[i] for i in (0, 1, 1, 0)] * ((reps + 1) // 2)
    micro: Dict[str, List[Tuple[_Ms, _Ms]]] = {a: [] for a in EDGE_BIAS_ASSEMBLIES}
    ref: Dict[str, Tuple[torch.Tensor, List[Optional[torch.Tensor]]]] = {}
    for arm in ["slices", "blocks"] + order:             # the first pair warms both arms and is not timed
        set_assembly(model.policy, arm)
        f, b, loss, grads = _one_micro(model, args)
        if arm in ref and len(micro[arm]) < reps:
            micro[arm].append((f, b))
        ref.setdefault(arm, (loss, grads))
    equal = (torch.equal(ref["slices"][0], ref["blocks"][0]) and _same(ref["slices"][1], ref["blocks"][1]))

    edge, ea, ekw = _capture_edge_call(model, args)
    cot = torch.randn(ea[0].shape, generator=torch.Generator().manual_seed(0))
    only: Dict[str, List[Tuple[_Ms, _Ms]]] = {a: [] for a in EDGE_BIAS_ASSEMBLIES}
    eref: Dict[str, Tuple[torch.Tensor, List[torch.Tensor]]] = {}
    for arm in ["slices", "blocks"] + order * 3:
        edge.assembly = arm
        f, b, out, grads = _one_edge(edge, ea, ekw, cot)
        if arm in eref and len(only[arm]) < 3 * reps:
            only[arm].append((f, b))
        eref.setdefault(arm, (out, grads))
    set_assembly(model.policy, "slices")
    edge_equal = torch.equal(eref["slices"][0], eref["blocks"][0]) and _same(eref["slices"][1], eref["blocks"][1])
    return {"schema": "gen3_edge_bias_assembly_benchmark_v2", "device": "cpu", "rows": rows, "reps": reps,
            "trunk_precision": trunk_precision, "torch": torch.__version__, "torch_threads": torch.get_num_threads(),
            "bias_shape": list(ea[0].shape), "families": sorted(edge.families),
            "loadavg": list(os.getloadavg()), "cpus": sorted(os.sched_getaffinity(0)),
            "bit_identical": {"micro_step_loss_and_gradients": bool(equal), "edge_output_and_gradients": bool(edge_equal)},
            "micro_step": _summary(micro), "edge_only": _summary(only),
            "note": "CPU, eager. Not a GPU number: the GPU runs R1 compiled and its share is unmeasured."}


def main(argv: Optional[Sequence[str]] = None) -> int:
    p = argparse.ArgumentParser(prog="python -m agents.model.edge_bias_assembly_benchmark",
                                description=(__doc__ or "").split("\n")[0])
    p.add_argument("--rows", type=int, default=256, help="micro-batch rows (production's is 2,048)")
    p.add_argument("--reps", type=int, default=7, help="timed micro-steps per arm")
    p.add_argument("--trunk-precision", default="fp32", choices=("fp32", "bf16"),
                   help="fp32 by default: CPU bf16 autocast is a slow path that hides the part being measured")
    p.add_argument("--out", default="", help="write the JSON here as well as printing it")
    a = p.parse_args(argv)
    res = run(a.rows, a.reps, a.trunk_precision)
    text = json.dumps(res, indent=1)
    print(text)
    if a.out:
        with open(a.out, "w") as f:
            f.write(text + "\n")
    ok = all(res["bit_identical"].values())
    if not ok:
        print("FAIL: the two assemblies are not bit-identical; the timings above are not a result", file=sys.stderr)
    return 0 if ok else 1


if __name__ == "__main__":
    sys.exit(main())
