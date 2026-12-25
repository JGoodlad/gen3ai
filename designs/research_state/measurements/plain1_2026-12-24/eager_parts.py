"""One EAGER micro-step of production under the profiler with CUDA timing, by component: which part of our network the card's time
goes to (the review's §2.6 cell 6; backlog T44's question). Labels and the forward / backward attribution are those of
`../compute_efficiency_2026-10-16/component_cost.py`, whose CPU table it stands beside; each op's DEVICE time replaces its CPU time.

    python eager_parts.py <cfg.json>      # {argv, out, device, quick}; run by gpu_profile.py

Eager, not compiled: the shares say where the arithmetic and the small kernels are, not what the compiled update spends.
"""
import importlib.util
import json
import shlex
import sys
from collections import defaultdict
from pathlib import Path

HERE = Path(__file__).resolve().parent


def main():
    cfg = json.loads(Path(sys.argv[1]).read_text())
    spec = importlib.util.spec_from_file_location("component_cost", HERE.parent / "compute_efficiency_2026-10-16" / "component_cost.py")
    CC = importlib.util.module_from_spec(spec)
    path = list(sys.path)
    spec.loader.exec_module(CC)
    sys.path[:] = path                       # that file puts ITS checkout first; this run's code is the pin's
    import torch as th
    from torch.profiler import ProfilerActivity, profile

    import agents.training.instrumented_ppo.micro_step as MS
    from agents.model import compile_regions as cr
    from agents.training import learner_golden as LG
    from agents.training.gpu_bench_update import _move_optimizers, resolved_args

    dev = cfg["device"]
    cuda = dev == "cuda"
    rows, reps = (64, 1) if cfg["quick"] else (2048, 20)
    args = resolved_args(shlex.split(cfg["argv"]), dev)
    model = LG.build_learner(args=args, trunk_precision="bf16" if cuda else "fp32")
    LG.load_buffer_into(model)
    pol = model.policy.to(dev)
    model.device = th.device(dev)
    _move_optimizers(model, th.device(dev))
    b = cr.r1_batch(model, rows)             # on the extractor's device
    st = model._micro_static(model._resolve_fold_flags())

    def micro():
        pol.set_training_mode(True)
        out = MS.micro_step(pol, b.obs, b.actions, b.action_masks, b.old_log_prob, b.old_values, b.advantages, b.returns, st)
        out.loss.backward()
        pol.optimizer.zero_grad(set_to_none=True)

    CC.instrument(pol)
    for _ in range(3 if cuda else 1):
        micro()
    acts = [ProfilerActivity.CPU] + ([ProfilerActivity.CUDA] if cuda else [])
    with profile(activities=acts) as prof:
        for _ in range(reps):
            micro()
        if cuda:
            th.cuda.synchronize()

    def own(e):
        return float(e.self_device_time_total if cuda else e.self_cpu_time_total)

    def tree(e):
        return own(e) + sum(tree(c) for c in e.cpu_children)
    fwd, bwd, seq = defaultdict(float), defaultdict(float), {}

    def in_bwd(e):
        while e is not None:
            if e.name.startswith("autograd::engine::evaluate_function"):
                return True
            e = e.cpu_parent
        return False
    evs = [e for e in prof.events() if str(getattr(e, "device_type", "")).endswith("CPU")]
    roots = []
    for e in evs:
        if e.name.startswith("autograd::engine::evaluate_function"):
            roots.append(e)
        elif not e.name.startswith(("mod:", "meth:")) and not in_bwd(e):
            lab = CC._label_of(e)
            if e.sequence_nr is not None and e.sequence_nr >= 0:
                seq[(e.thread, e.sequence_nr)] = lab
                seq.setdefault(e.sequence_nr, lab)
            fwd[lab] += own(e)
    for r in roots:
        lab = "(accumulate_grad)" if "AccumulateGrad" in r.name else seq.get(r.sequence_nr, "(backward: unmatched)")
        bwd[lab] += tree(r)
    total = sum(fwd.values()) + sum(bwd.values())
    res = {"rows": rows, "reps": reps, "clock": "device" if cuda else "cpu", "total_ms_per_micro_step": total / reps / 1e3,
           "by_label": {k: {"forward_ms": fwd.get(k, 0) / reps / 1e3, "backward_ms": bwd.get(k, 0) / reps / 1e3,
                            "share": (fwd.get(k, 0) + bwd.get(k, 0)) / total if total else None}
                        for k in sorted(set(fwd) | set(bwd), key=lambda k: -(fwd.get(k, 0) + bwd.get(k, 0)))}}
    Path(cfg["out"]).write_text(json.dumps(res, indent=1))
    print(f"{total / reps / 1e3:.1f} ms a micro-step, {len(res['by_label'])} labels")


if __name__ == "__main__":
    main()
