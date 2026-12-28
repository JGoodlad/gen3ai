"""BATCH-LONG (DRAFT §7): the reading of gpu_cells.sh. ``PYTHONPATH=<this checkout>/src python gpu_cells_read.py <out-dir>``.
No game result is read. Exit 0 = every bar of §7 holds for the arm's cell (``batch4x2`` or ``batch4``); 1 = a bar failed (HOLD: nothing launches)."""
import json
import re
import sys
from pathlib import Path

from main.ops.run_ref import scalar_events

out, bad = Path(sys.argv[1]), []
HEADROOM_MIB, SPS_FLOOR, HOST_GIB, KL_CEILING = 1024.0, 1000.0, 30.0, 0.04
arm_cells = [c for c in ("batch4x2", "batch4") if (out / "models" / f"rb_batchlong_cell_{c}").is_dir()]
if not arm_cells:
    bad.append("no cell of the arm ran")
for cell, rows, accum in (("batch4x2", 393216, 128), ("batch4", 393216, 128), ("ctl1", 98304, 32)):
    run = out / "models" / f"rb_batchlong_cell_{cell}"
    if not run.is_dir():
        continue
    fit = json.loads((run / "update_fit.json").read_text())
    dose = json.loads((run / "metadata.json").read_text())["dose"]
    ev = scalar_events(run, ["train/train_ms", "rollout/collect_ms", "rollout/collect_decisions", "train/effective_batch", "magnet/forward_ms",
                             "train/approx_kl", "train/learning_rate"])
    ms = [[e.value for e in ev[t]] for t in ("train/train_ms", "rollout/collect_ms", "rollout/collect_decisions")]
    n = min(len(m) for m in ms)
    sps = sum(ms[2][:n]) / (sum(ms[0][:n]) + sum(ms[1][:n])) * 1000 if n else 0.0
    log = (out / f"{cell}.log").read_text(errors="replace")
    host = re.search(r"peak ([0-9.]+) GB of cap", log)
    host_gib = float(host.group(1)) if host else float("inf")
    print(f"{cell}: rows {fit['rows']}, demand {fit['demand_mib']:.0f} MiB, headroom {fit['headroom_mib']:.0f} MiB (X76: 8,942 and 1,830); "
          f"{n} updates at {sps:.0f} steps/s; train {[round(x / 1000, 1) for x in ms[0]]} s, collect {[round(x / 1000, 1) for x in ms[1]]} s; "
          f"KL {[round(e.value, 4) for e in ev['train/approx_kl']]}; host peak {host_gib} GB")
    if cell == "ctl1":
        continue
    eff = {e.value for e in ev["train/effective_batch"]}
    for ok, what in ((fit["rows"] == rows and dose["rollout_rows"] == rows, "the update holds 393,216 rows"),
                     (eff == {float(accum * 2048)}, f"the logged effective batch is 262,144 (it is {sorted(eff)})"),
                     (dose["optimizer_steps_per_epoch"] == 2, "two optimizer steps an epoch, as the control's"),
                     (fit["headroom_mib"] >= HEADROOM_MIB, f"headroom on the card >= {HEADROOM_MIB:.0f} MiB"),
                     (sps >= SPS_FLOOR, f"at least {SPS_FLOOR:.0f} steps/s"),
                     (max((e.value for e in ev["train/approx_kl"]), default=9.0) <= KL_CEILING, f"the KL of each update <= {KL_CEILING}"),
                     (host_gib <= HOST_GIB, f"the process tree's host peak <= {HOST_GIB:.0f} GB")):
        print(("  ok    " if ok else "  FAIL  ") + what)
        if not ok:
            bad.append(what)
print("BATCH-LONG CELLS " + ("HOLD: " + "; ".join(bad) if bad else "PASS"))
sys.exit(1 if bad else 0)
