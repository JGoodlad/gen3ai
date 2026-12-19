"""The finer-T2-bucket throughput A/B at X77's pin and recipe (2026-12-18), read from the arms' own records (a frozen record).

    PYTHONPATH=src python3 designs/research_state/measurements/t2_buckets_x77_2026-12-18/read_arms.py <runs-dir> <logs-dir> [--json OUT]

The cycle definitions are `../tput_2026-12-18/read_x14.py`'s (the 2026-10-20 battery reader's): the unit is one dump (one
rollout end); the first 3 dumps of each process are dropped; fps is the cycle's WALL fps, (step_k - step_{k-1}) /
(wall_k - wall_{k-1}) from the event wall times (never `time/fps`, a cumulative average). Runs are named
``rb_buckets_<off|on|b3>_r<N>_s9182``; ON = `--t2-buckets 8,16,32,64,256`, B3 = `--t2-buckets 8,16,64,256` (a third set,
added during the read). Each of ON and B3 is pooled against the pooled OFF arms. Beside the cycles it reads, per arm: the per-rollout
integer signature of ALL dumps (env steps, host steps, opponent decisions, games ended / cut), which two arms of one seed
share for as long as they play the same games; the startup lines of the launcher log (T2 up, the shared compile cache,
the update-fit check, the first dump); `update_fit.json` and `cuda_ledger.json`; the card samples and the memory cap's
peak; the K9(b) arm-end read (`main.x35.batch.k9b_read`, AM-6's ceilings). Read-only, CPU.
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
DUMP = "rollout/collect_ms"
TAGS = ("rollout/collect_ms", "train/train_ms", "time/fps", "lifecycle/cuda_update_peak_reserved_mib",
        "rust_env/gpu_wait_ms_per_host_step", "rust_env/core_ms_per_host_step", "rust_env/host_steps",
        "rust_env/p2_policy_decisions", "rust_env/games_ended", "rust_env/games_cut", "rust_env/near_boundary",
        "rust_env/p2_near_boundary_total", "rust_env/trainee_rows_per_host_step", "rust_env/fill_ms",
        "train/selfplay_fraction", "rollout/ep_len_mean", "rollout/ep_rew_mean")
SIGNATURE = ("rust_env/host_steps", "rust_env/p2_policy_decisions", "rust_env/games_ended", "rust_env/games_cut")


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


def _hms(s: str) -> int:
    h, m, sec = (int(x) for x in s.split(":"))
    return 3600 * h + 60 * m + sec


def read_startup(cell: str, logs: Path, run_dir: Path) -> dict[str, Any]:
    out: dict[str, Any] = {}
    ll = logs / f"{cell}.launcher.log"
    text = ll.read_text(errors="replace") if ll.is_file() else ""
    m = re.search(r"T2 up in ([0-9.]+)s: (.*)", text)
    if m:
        out["t2_up_s"] = float(m.group(1))
        out["t2_line"] = m.group(2)[:300]
    m = re.search(r"\[CompileCache\] (SHARED-\w+) (\S+)[^\n]*?\((warm|cold)[^)]*\)", text)
    if m:
        out["compile_cache"] = {"verdict": m.group(1), "entry": os.path.basename(m.group(2)), "state": m.group(3)}
    else:
        m = re.search(r"\[CompileCache\] ([^\n]{0,260})", text)
        if m:
            out["compile_cache"] = {"line": m.group(1)}
    stamps = re.findall(r"^\[(\d\d:\d\d:\d\d)\]", text, flags=re.M)
    if stamps:
        out["launcher_first_event"] = stamps[0]
    m = re.search(r"mem_cap\] done: \S+ exit (\d+) · peak ([0-9.]+) GB of cap ([0-9.]+) GB", text)
    if m:
        out["mem_cap"] = {"exit": int(m.group(1)), "peak_gb": float(m.group(2)), "cap_gb_at_launch": float(m.group(3))}
    for name in ("update_fit.json", "cuda_ledger.json"):
        p = run_dir / name
        if p.is_file():
            d = json.loads(p.read_text())
            if name == "update_fit.json":
                out["update_fit"] = {k: d.get(k) for k in ("demand_mib", "peak_alloc_mib", "device_free_mib", "card_mib",
                                                           "headroom_mib", "headroom_required_mib", "oom", "rows")}
            else:
                out["cuda_ledger"] = [{"step": r["step"], "reserved_mib": r["reserved_mib"], "d_reserved_mib": r["d_reserved_mib"],
                                       "allocated_mib": round(r["allocated_mib"], 1), "device_free_mib": r["device_free_mib"]}
                                      for r in d.get("rows", [])]
    card = logs / f"{cell}.card.log"
    if card.is_file():
        used = []
        for line in card.read_text().splitlines():
            parts = line.split()
            if len(parts) == 3 and parts[2].split(",")[0].isdigit():
                used.append(int(parts[2].split(",")[0]))
        if used:
            out["card_used_mib_nvidia_smi"] = {"max": max(used), "median": statistics.median(used), "samples": len(used)}
    child = run_dir / "launcher_child.full.log"
    if child.is_file():
        ctext = child.read_text(errors="replace")
        out["t2_growth_warnings"] = ctext.count("grew the CUDA reservation")
        out["fatal_lines"] = len(re.findall(r"FATAL", ctext))
        out["k9b_mismatch_warnings"] = ctext.count("BEHAVIOUR-POLICY MISMATCH")
    return out


def read_arm(run_dir: str, cell: str, logs: Path) -> dict[str, Any]:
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
    signature: list[dict[str, Any]] = []
    n_dumps = 0
    first_dump_wall = None
    for si, (_w, _f, rows) in enumerate(segs):
        dumps = rows[DUMP]
        n_dumps += len(dumps)
        by = {t: {s: v for s, v, _ in rs} for t, rs in rows.items()}
        prev_step = fork
        for k, (step, _v, wall) in enumerate(dumps, 1):
            if first_dump_wall is None:
                first_dump_wall = wall
            sig = {"k": k, "step": step, "env_steps": None if prev_step is None else step - prev_step}
            sig.update({t.split("/")[1]: int(by[t][step]) for t in SIGNATURE if step in by.get(t, {})})
            signature.append(sig)
            prev_step = step
            if k <= BURN_IN:
                continue
            pstep, _pv, pwall = dumps[k - 2]
            if wall - pwall <= 0 or step <= pstep:
                continue
            rec = {"segment": si, "k": k, "step": step, "cycle_s": wall - pwall, "fps_wall": (step - pstep) / (wall - pwall)}
            rec.update({t: by[t][step] for t in TAGS if step in by.get(t, {})})
            kept.append(rec)
    k9 = XB.k9b_read(run_dir).as_dict()
    pins: list[str] = []
    cli: dict[str, Any] = {}
    try:
        meta = json.loads((Path(run_dir) / "metadata.json").read_text())
        pins = [str(h.get("git_hash")) for h in meta.get("pin_history") or []]
        cli = {k: (meta.get("cli_args") or {}).get(k) for k in ("t2_buckets", "trunk_precision", "seed", "magnet_kl_coef",
                                                                 "n_envs", "rollout_target_samples", "n_epochs")}
    except (OSError, ValueError):
        pass
    startup = read_startup(cell, logs, Path(run_dir))
    return {"run_dir": run_dir, "fork_step": fork, "n_segments": len(segs), "n_dumps": n_dumps, "n_cycles": len(kept),
            "fps_wall": _stats([r["fps_wall"] for r in kept]), "cycle_s": _stats([r["cycle_s"] for r in kept]),
            "fps_wall_per_cycle": [round(r["fps_wall"], 1) for r in kept],
            "tags": {t: _stats([r[t] for r in kept if t in r]) for t in TAGS},
            "signature": signature, "first_dump_wall": first_dump_wall, "startup": startup, "pin_history": pins,
            "cli_args": cli,
            "k9b": {"verdict": k9.get("verdict"), "max_after_fork": k9.get("max_after_fork"), "fires": k9.get("fires"),
                    "reasons": k9.get("reasons")}}


def _same_prefix(a: list[dict[str, Any]], b: list[dict[str, Any]]) -> int:
    n = 0
    for x, y in zip(a, b):
        if {k: v for k, v in x.items()} != {k: v for k, v in y.items()}:
            break
        n += 1
    return n


def main() -> int:
    ap = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    ap.add_argument("runs_dir")
    ap.add_argument("logs_dir")
    ap.add_argument("--json", default=None)
    a = ap.parse_args()
    arms: dict[str, dict[str, Any]] = {}
    for d in sorted(os.listdir(a.runs_dir)):
        m = re.fullmatch(r"rb_buckets_(off|on|b3)_(r\d+)_s9182", d)
        if m:
            cell = f"{m.group(1)}_{m.group(2)}"
            arms[cell] = read_arm(os.path.join(a.runs_dir, d), cell, Path(a.logs_dir))
    out: dict[str, Any] = {"burn_in": BURN_IN, "arms": arms, "pairs": {}, "pooled": {}, "same_games_prefix": {}}
    for rep in sorted({k.split("_")[1] for k in arms}):
        off, on = arms.get(f"off_{rep}"), arms.get(f"on_{rep}")
        if off and on and off["fps_wall"] and on["fps_wall"]:
            out["pairs"][rep] = on["fps_wall"]["median"] / off["fps_wall"]["median"]
    import random
    pool = {arm: [x for k, v in arms.items() if k.startswith(arm + "_") for x in v["fps_wall_per_cycle"]] for arm in ("off", "on", "b3")}
    for arm in ("on", "b3"):
        if pool["off"] and pool[arm]:
            rng = random.Random(20261218)
            rs = sorted(statistics.median(rng.choices(pool[arm], k=len(pool[arm]))) / statistics.median(rng.choices(pool["off"], k=len(pool["off"])))
                        for _ in range(20000))
            out["pooled"][arm] = {"off": _stats(pool["off"]), "arm": _stats(pool[arm]),
                                  "ratio": statistics.median(pool[arm]) / statistics.median(pool["off"]),
                                  "ratio_resampled_95": [rs[int(0.025 * len(rs))], rs[int(0.975 * len(rs)) - 1]]}
    names = sorted(arms)
    for i, x in enumerate(names):
        for y in names[i + 1:]:
            out["same_games_prefix"][f"{x}|{y}"] = _same_prefix(arms[x]["signature"], arms[y]["signature"])
    text = json.dumps(out, indent=1)
    if a.json:
        Path(a.json).write_text(text + "\n")
    for k, v in arms.items():
        f, t, s = v["fps_wall"], v["tags"], v["startup"]
        g = lambda tag: (t.get(tag) or {}).get("median")  # noqa: E731
        print(f"{k}: cycles {v['n_cycles']} (dumps {v['n_dumps']}) wall fps median {f['median']:.0f} [{f['q25']:.0f}, {f['q75']:.0f}] "
              f"min {f['min']:.0f} max {f['max']:.0f} | cycle {v['cycle_s']['median']:.1f}s update {g('train/train_ms')} "
              f"collect {g('rollout/collect_ms')} gpu_wait/host step {g('rust_env/gpu_wait_ms_per_host_step')} host steps "
              f"{g('rust_env/host_steps')} | update peak MiB {g('lifecycle/cuda_update_peak_reserved_mib')} | K9(b) "
              f"{v['k9b']['verdict']} {v['k9b']['max_after_fork']} | startup {json.dumps(s)[:900]} | buckets {v['cli_args']}"
              if f else f"{k}: NO KEPT CYCLES | startup {json.dumps(s)[:900]}")
    print("pairs (ON / OFF median wall fps):", {k: round(v, 4) for k, v in out["pairs"].items()})
    for arm, p in out["pooled"].items():
        print(f"pooled {arm} / off: OFF {p['off']['median']:.0f} (n {p['off']['n']}) {arm.upper()} {p['arm']['median']:.0f} "
              f"(n {p['arm']['n']}) ratio {p['ratio']:.4f} resampled 95 % {[round(x, 4) for x in p['ratio_resampled_95']]}")
    print("dumps with an equal integer signature from the first (same games):", out["same_games_prefix"])
    return 0


if __name__ == "__main__":
    sys.exit(main())
