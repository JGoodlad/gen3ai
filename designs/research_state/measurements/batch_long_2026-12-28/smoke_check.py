"""BATCH-LONG (DRAFT §6.2): what the CPU smoke's records show. No game result is read: records, step counts and four
training scalars. ``PYTHONPATH=<this checkout>/src python smoke_check.py <run dir>``; exit 1 on any failed check."""
import json
import sys
from pathlib import Path

from main.ops.run_ref import scalar_events

run, bad = Path(sys.argv[1]), []


def check(ok, what):
    print(("ok    " if ok else "FAIL  ") + what)
    if not ok:
        bad.append(what)


m = json.loads((run / "metadata.json").read_text())
ca, dose = m["cli_args"], m["dose"]
check((ca["rollout_target_samples"], ca["grad_accum_steps"]) == (8192, 4), f"the record holds the two typed flags: {ca['rollout_target_samples']}, {ca['grad_accum_steps']}")
check((dose["rollout_rows"], dose["effective_batch"], dose["optimizer_steps_per_epoch"]) == (8192, 8192, 1),
      f"the dose block: {dose['rollout_rows']} rows an update, effective batch {dose['effective_batch']}, {dose['optimizer_steps_per_epoch']} optimizer step(s) an epoch")
T = ["train/effective_batch", "rollout/collect_decisions", "train/approx_kl", "train/learning_rate", "magnet/refreshes", "magnet/age_steps", "train/magnet_kl"]
ev = scalar_events(run, T)
eff = [e.value for e in ev["train/effective_batch"]]
check(set(eff) == {8192.0}, f"the LOGGED effective batch at every update: {sorted(set(eff))} (what the guard reads)")
steps = sorted({e.step for e in ev["train/effective_batch"]})
fork = int((m.get("lineage") or {}).get("fork_step") or 8194)
end = int(m["num_timesteps"])
n = round((end - fork) / 8192)
check(n == 3 and abs(end - fork - n * 8192) < 512, f"{n} updates from step {fork} to {end}: one update is 8,192 decisions")
check(len(ev["train/magnet_kl"]) >= 2, f"the magnet's term was trained on the larger buffer ({len(ev['train/magnet_kl'])} rows)")
print("logged steps", steps)
print("magnet age at each fill", [int(e.value) for e in ev["magnet/age_steps"]], "refreshes", [int(e.value) for e in ev["magnet/refreshes"]])
print("learning rate", [f"{e.value:.3e}" for e in ev["train/learning_rate"]], "kl", [f"{e.value:.4f}" for e in ev["train/approx_kl"]])
print("BATCH-LONG SMOKE CHECK " + ("FAIL" if bad else "PASS"))
sys.exit(1 if bad else 0)
