"""GROW-1's memory cell, its two CPU halves (``mem_cell.sh`` drives them; DRAFT §6.2). It reads no game result.

    python mem_cell.py argv a|b --name <cell> --out <dir> [--micro 1024] [--quick]    # one token a line
    python mem_cell.py read <out-dir> <cell> [--quick]                                # exit 0 fits · 3 does not fit · 1 HOLD

``argv``: the committed launch argv, the launcher's own flags dropped, the step target and names replaced. ``read``: the fit check's
``update_fit.json`` and the run's own TensorBoard rows. The memory bar is the TRAINER'S OWN (``update_fit.FIT_HEADROOM_MIB``):
a launch that leaves less than 1,024 MiB of the card free of its measured demand is refused at startup."""
import argparse
import json
import re
import sys
from pathlib import Path

HERE = Path(__file__).resolve().parent
LAUNCHER = ("--restart-interval-hours", "--pin-commit")
CYCLES = {"a": 6, "b": 4}
#: a pass's cost bar: stage A's 20M in at most 3.7 GPU-h, stage B's 40M in at most 13.1 (§8 is priced at 1,800 and 945 steps/s)
SPS_FLOOR = {"a": 1500.0, "b": 850.0}
HEADROOM_MIB, STEADY_FREE_MIB = 1024.0, 512.0
#: --debug's own rollout target cannot be resumed: smoke_driver.sh's typed shape
QUICK = ["--debug", "--rollout-target-samples", "2048", "--device", "cpu"]
ROWS, QUICK_ROWS = 98_304, 2_048


def replace(tokens, flag, value):
    out = list(tokens)
    out[out.index(flag) + 1] = str(value)
    return out


def newest_a(out):
    """The file stage B forks: what the last stage-A cell that finished left, and its step."""
    for name in ("cycle_a_1024", "cycle_a"):
        run = out / "models" / f"rb_grow1cell_{name}"
        if (run / "final_model.zip").is_file():
            return run / "final_model.zip", json.loads((run / "metadata.json").read_text())
    sys.exit(f"{out}: no stage-A cell left a final_model.zip")


def cmd_argv(a):
    t = (HERE / f"argv_stage_{a.stage}_s5501.txt").read_text().split()
    for f in LAUNCHER:
        i = t.index(f)
        del t[i:i + 2]
    rows = QUICK_ROWS if a.quick else ROWS
    # a target one row past the N-1st update: the loop then runs exactly N rollouts of the target size
    n = 3 if a.quick else CYCLES[a.stage]
    steps = int((n - 1) * rows * 1.05) + 1
    t = replace(t, "--run-name", f"rb_grow1cell_{a.name}") + ["--run-dir", f"{a.out}/models/rb_grow1cell_{a.name}"]
    if a.stage == "a":
        if a.micro != 2048:
            t = replace(replace(t, "--batch-size", a.micro), "--grad-accum-steps", 2048 // a.micro)
    else:
        zip_path, meta = newest_a(Path(a.out))
        steps += int(meta["num_timesteps"])
        t = replace(t, "--model", zip_path)
        t = replace(t, "--grad-accum-steps", 32 * 2048 // int(meta["batch_size"]) if not a.quick else 2)
    t = replace(t, "--steps", steps)
    if a.quick:
        t = replace(t, "--device", "cpu")
        # a fork's micro-batch is its checkpoint's, but the startup check of the rollout target reads the typed one
        t = replace(t, "--n-epochs", 1) + ["--batch-size", "256"] if a.stage == "b" else replace(t, "--batch-size", 256)
        t += [x for x in QUICK if x not in ("--device", "cpu")]
    print("\n".join(t))
    return 0


def cmd_read(a):
    from main.ops.run_ref import scalar_events
    out, run = Path(a.out), Path(a.out) / "models" / f"rb_grow1cell_{a.cell}"
    stage = "b" if a.cell.startswith("cycle_b") else "a"
    rc = int((out / f"{a.cell}.rc").read_text())
    log = (out / f"{a.cell}.log").read_text(errors="replace")
    fit_p = run / "update_fit.json"
    fit = json.loads(fit_p.read_text()) if fit_p.is_file() else {}
    oom = bool(re.search(r"out of memory|OutOfMemoryError|UpdateWontFit", log)) or bool(fit.get("oom"))
    pas = "teacher/forward_ms" if stage == "a" else "magnet/forward_ms"
    tags = ["train/train_ms", "rollout/collect_ms", "rollout/collect_decisions", pas, "train/approx_kl", "train/learning_rate",
            "lifecycle/cuda_update_peak_reserved_mib", "lifecycle/cuda_rollout_peak_reserved_mib", "lifecycle/cuda_device_free_mib"]
    if stage == "a":
        tags.append("teacher/heldout_agree")
    ev = scalar_events(run, tags) if run.is_dir() else {}
    v = {k: [float(e.value) for e in ev.get(k, [])] for k in tags}
    wall = [float(e.wall_time) for e in ev.get("rollout/collect_ms", [])]
    n = min(len(v["train/train_ms"]), len(v["rollout/collect_ms"]))
    print(f"[mem cell {a.cell}] exit {rc}, {n} cycles logged, out of memory: {oom}")
    peak = max(v["lifecycle/cuda_update_peak_reserved_mib"] + v["lifecycle/cuda_rollout_peak_reserved_mib"] + [0.0])
    free = min(v["lifecycle/cuda_device_free_mib"] + [float("inf")])
    if fit:
        print(f"  startup fit check: demand {fit['demand_mib']:.0f} MiB of the {fit['card_mib']:.0f} this process can have, headroom "
              f"{fit['headroom_mib']:.0f} (refused under {HEADROOM_MIB:.0f}); T2 and the teacher hold {fit['floor_alloc_mib']:.0f} before it")
    print(f"  the run: peak reserved {peak:.0f} MiB (the largest of every update's and every rollout's); least device memory free {free:.0f} MiB")
    sps = cyc = 0.0
    if n >= 3:
        # the first two cycles carry the pool's loads and the first games; a cycle's wall is between two rows of one tag
        walls = [b - c for b, c in zip(wall[2:], wall[1:-1])]
        cyc = sorted(walls)[len(walls) // 2]
        med = {k: sorted(v[k][2:])[len(v[k][2:]) // 2] / 1000 for k in tags[:2]}
        fwd = sorted(v[pas])[len(v[pas]) // 2] / 1000 if v[pas] else float("nan")
        dec = sorted(v["rollout/collect_decisions"][2:])[len(v["rollout/collect_decisions"][2:]) // 2]
        rest = cyc - med["rollout/collect_ms"] - med["train/train_ms"]
        sps = dec / cyc if cyc > 0 else 0.0
        print(f"  cycle wall {cyc:.1f} s = collect {med['rollout/collect_ms']:.1f} + update {med['train/train_ms']:.1f} + other {rest:.1f}; {sps:.0f} steps/s; "
              f"the {'teacher' if stage == 'a' else 'anchor'}'s pass {fwd:.2f} s is {'INSIDE the rollout wall' if rest < fwd / 2 else 'NOT shown inside the rollout wall'}")
    print("  REPORTED, no bar: KL an update " + str([round(x, 4) for x in v["train/approx_kl"]]) + ", rate "
          + str([f"{x:.2e}" for x in v["train/learning_rate"]]) + (", first-pass agreement with the teacher "
          + str([round(x, 3) for x in v["teacher/heldout_agree"]]) if stage == "a" else ""))
    if a.quick:
        ok = rc == 0 and n >= 3 and bool(v[pas])
        print(f"  QUICK: the code path {'ran end to end; the numbers mean nothing' if ok else 'DID NOT finish'}")
        return 0 if ok else 1
    if oom or (fit and fit["headroom_mib"] < HEADROOM_MIB) or free < STEADY_FREE_MIB:
        print(f"[mem cell {a.cell}] NOFIT")
        return 3
    bad = [w for ok, w in ((rc == 0, "exit 0"), (bool(fit), "the fit check's record"), (n >= CYCLES[stage], f"{CYCLES[stage]} cycles"),
                           (bool(v[pas]), f"{pas} is logged"), (peak > 0, "the peaks are logged"),
                           (sps >= SPS_FLOOR[stage], f"at least {SPS_FLOOR[stage]:.0f} steps/s")) if not ok]
    print(f"[mem cell {a.cell}] " + ("HOLD, missing: " + "; ".join(bad) if bad else "FITS"))
    return 1 if bad else 0


def main():
    ap = argparse.ArgumentParser()
    sub = ap.add_subparsers(dest="cmd", required=True)
    p = sub.add_parser("argv")
    p.add_argument("stage", choices=("a", "b"))
    p.add_argument("--name", required=True)
    p.add_argument("--out", required=True)
    p.add_argument("--micro", type=int, default=2048, choices=(2048, 1024))
    p.add_argument("--quick", action="store_true")
    p.set_defaults(fn=cmd_argv)
    p = sub.add_parser("read")
    p.add_argument("out")
    p.add_argument("cell")
    p.add_argument("--quick", action="store_true")
    p.set_defaults(fn=cmd_read)
    a = ap.parse_args()
    return a.fn(a)


if __name__ == "__main__":
    sys.exit(main())
