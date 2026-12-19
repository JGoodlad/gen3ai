"""The X14 `--overlap-collect` throughput A/B of 2026-12-18, read from the arms' own TensorBoard rows (a frozen record).

    PYTHONPATH=src python3 designs/research_state/measurements/tput_2026-12-18/read_x14.py <runs-dir> [--json OUT]

The definitions are the 2026-10-20 battery reader's (`../gpu_window_battery_2026-10-20/x14_read.py`): the unit is one
dump (one rollout end); one segment per process; the first 3 dumps of each process are dropped; fps is the cycle's WALL
fps, (step_k - step_{k-1}) / (wall_k - wall_{k-1}) from the event wall times (never `time/fps`, a cumulative average).
Runs are named ``rb_x14ab3_<off|on>_r<N>_s2601``; the arms are paired by repetition in launch order and pooled. The bar
for "worth a learning A/B" is ratio >= 1.10 (X14 README 3.1); a ratio within 1e-9 relative of it is AT_BAR (rule 8).
The K9(b) arm-end read is `main.x35.batch.k9b_read` (AM-6's ceilings; `behaviour_snapshot/*` required on an ON arm).
Read-only, CPU.
"""
from __future__ import annotations

import argparse
import json
import math
import os
import re
import statistics
import sys
from pathlib import Path
from typing import Any

BURN_IN = 3
BAR = 1.10
DUMP = "rollout/collect_ms"
TAGS = ("rollout/collect_ms", "train/train_ms", "time/fps", "lifecycle/cuda_update_peak_reserved_mib",
        "overlap/play_ms", "overlap/join_wait_ms", "overlap/prox_forward_ms", "overlap/is_ess",
        "overlap/is_weight_truncated_frac", "overlap/behaviour_kl", "behaviour_snapshot/excluded_frac",
        "behaviour_snapshot/max_abs_dlogp_judged", "rust_env/gpu_wait_ms_per_host_step", "train/selfplay_fraction")


def _q(xs: list[float], p: float) -> float:
    s = sorted(xs)
    pos = p * (len(s) - 1)
    lo = int(math.floor(pos))
    hi = min(lo + 1, len(s) - 1)
    return s[lo] + (s[hi] - s[lo]) * (pos - lo)


def _stats(xs: list[float]) -> dict[str, float] | None:
    xs = [float(x) for x in xs if math.isfinite(x)]
    if not xs:
        return None
    return {"n": len(xs), "median": statistics.median(xs), "q25": _q(xs, 0.25), "q75": _q(xs, 0.75),
            "min": min(xs), "max": max(xs)}


def read_arm(run_dir: str) -> dict[str, Any]:
    from tensorboard.backend.event_processing.event_accumulator import EventAccumulator

    from main.x35 import batch as XB
    from main.x35.tbrows import fork_step, own_event_files

    fork = fork_step(run_dir)
    segs = []
    for f in own_event_files(run_dir):
        ea = EventAccumulator(f, size_guidance={"scalars": 0})
        ea.Reload()
        avail = set(ea.Tags().get("scalars", []))
        rows = {t: sorted((int(e.step), float(e.value), float(e.wall_time)) for e in ea.Scalars(t)
                          if fork is None or int(e.step) > fork) for t in TAGS if t in avail}
        if rows.get(DUMP):
            segs.append((min(r[2] for r in rows[DUMP]), f, rows))
    segs.sort()
    kept: list[dict[str, Any]] = []
    n_dumps = 0
    for si, (_w, _f, rows) in enumerate(segs):
        dumps = rows[DUMP]
        n_dumps += len(dumps)
        by = {t: {s: v for s, v, _ in rs} for t, rs in rows.items()}
        for k, (step, _v, wall) in enumerate(dumps, 1):
            if k <= BURN_IN:
                continue
            pstep, _pv, pwall = dumps[k - 2]
            if wall - pwall <= 0 or step <= pstep:
                continue
            rec = {"segment": si, "k": k, "step": step, "cycle_s": wall - pwall, "fps_wall": (step - pstep) / (wall - pwall)}
            rec.update({t: by[t][step] for t in TAGS if step in by.get(t, {})})
            kept.append(rec)
    k9 = XB.k9b_read(run_dir).as_dict()
    log = Path(run_dir) / "launcher_child.full.log"
    growth = log.read_text(errors="replace").count("grew the CUDA reservation") if log.is_file() else None
    pins: list[str] = []
    try:
        pins = [str(h.get("git_hash")) for h in json.loads((Path(run_dir) / "metadata.json").read_text()).get("pin_history") or []]
    except (OSError, ValueError):
        pass
    return {"run_dir": run_dir, "fork_step": fork, "n_segments": len(segs), "n_dumps": n_dumps, "n_cycles": len(kept),
            "fps_wall": _stats([r["fps_wall"] for r in kept]), "cycle_s": _stats([r["cycle_s"] for r in kept]),
            "fps_wall_per_cycle": [round(r["fps_wall"], 1) for r in kept],
            "tags": {t: _stats([r[t] for r in kept if t in r]) for t in TAGS},
            "t2_growth_warnings": growth, "pin_history": pins,
            "k9b": {"verdict": k9.get("verdict"), "max_after_fork": k9.get("max_after_fork"), "fires": k9.get("fires"),
                    "reasons": k9.get("reasons")}}


def main() -> int:
    ap = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    ap.add_argument("runs_dir")
    ap.add_argument("--json", default=None)
    a = ap.parse_args()
    arms: dict[str, dict[str, Any]] = {}
    for d in sorted(os.listdir(a.runs_dir)):
        m = re.fullmatch(r"rb_x14ab3_(off|on)_(r\d+)_s2601", d)
        if m:
            arms[f"{m.group(1)}_{m.group(2)}"] = read_arm(os.path.join(a.runs_dir, d))
    out: dict[str, Any] = {"burn_in": BURN_IN, "bar": BAR, "arms": arms, "pairs": {}}
    for rep in sorted({k.split("_")[1] for k in arms}):
        off, on = arms.get(f"off_{rep}"), arms.get(f"on_{rep}")
        if off and on and off["fps_wall"] and on["fps_wall"]:
            out["pairs"][rep] = on["fps_wall"]["median"] / off["fps_wall"]["median"]
    pool = {arm: [x for k, v in arms.items() if k.startswith(arm + "_") for x in v["fps_wall_per_cycle"]] for arm in ("off", "on")}
    if pool["off"] and pool["on"]:
        r = statistics.median(pool["on"]) / statistics.median(pool["off"])
        out["pooled"] = {"off": _stats(pool["off"]), "on": _stats(pool["on"]), "ratio": r,
                         "verdict": "AT_BAR" if abs(r - BAR) <= 1e-9 * BAR else "CLEARS" if r > BAR else "BELOW"}
    text = json.dumps(out, indent=1)
    if a.json:
        Path(a.json).write_text(text + "\n")
    for k, v in arms.items():
        f, t = v["fps_wall"], v["tags"]
        g = lambda tag: (t.get(tag) or {}).get("median")  # noqa: E731
        print(f"{k}: cycles {v['n_cycles']} (segments {v['n_segments']}, dumps {v['n_dumps']}) wall fps median "
              f"{f['median']:.0f} [{f['q25']:.0f}, {f['q75']:.0f}] min {f['min']:.0f} max {f['max']:.0f} | cycle "
              f"{v['cycle_s']['median']:.1f}s update {g('train/train_ms')} collect {g('rollout/collect_ms')} "
              f"play {g('overlap/play_ms')} join {g('overlap/join_wait_ms')} prox {g('overlap/prox_forward_ms')} "
              f"ess {g('overlap/is_ess')} trunc {g('overlap/is_weight_truncated_frac')} peak MiB "
              f"{g('lifecycle/cuda_update_peak_reserved_mib')} | K9(b) {v['k9b']['verdict']} {v['k9b']['max_after_fork']} "
              f"| T2 growth warnings {v['t2_growth_warnings']} | pin {v['pin_history']}" if f else f"{k}: NO KEPT CYCLES")
    print("pairs (ON / OFF median wall fps):", {k: round(v, 4) for k, v in out["pairs"].items()})
    if "pooled" in out:
        print(f"pooled: OFF {out['pooled']['off']['median']:.0f} (n {out['pooled']['off']['n']}) ON "
              f"{out['pooled']['on']['median']:.0f} (n {out['pooled']['on']['n']}) ratio {out['pooled']['ratio']:.4f} "
              f"-> {out['pooled']['verdict']} (bar {BAR})")
    return 0


if __name__ == "__main__":
    sys.exit(main())
