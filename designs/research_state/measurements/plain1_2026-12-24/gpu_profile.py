"""PLAIN-1's GPU profile (the review's §2.6), the first item of its window: does the plain arm cost what production costs?

    python gpu_profile.py list                                   # the cells, their argvs and expected minutes; touches nothing
    python gpu_profile.py run --out <DIR> [--budget-min 60]      # inside the lease, card visible, nice 0, trainer cores
    python gpu_profile.py run --out <DIR> --quick                # the CPU code path: tiny shapes, the numbers mean nothing
    python gpu_profile.py verdict --out <DIR> [--license <driver dir>]   # the registered reading; writes PROFILE_OK on LAUNCH

It runs AT THE PIN: PYTHONPATH=<the pin's checkout>/src, cwd there. Every cell but the last is a phase of the frozen suite
(`agents.training.gpu_bench_suite`, suite_version 1) with only its argv changed, each in its own subprocess with a cold
compile, as the 2026-10-19 cells were; the last, `eager_parts`, is eager_parts.py. INCREMENTAL: a finished cell is skipped on a
re-run. A cell is STARTED only if its expected minutes fit what is left of the budget; one that does not is recorded as OWED, never
dropped silently, and is run by the same command with a larger budget. nvidia-smi is sampled ten times a second throughout.

TIER A decides (about 47 minutes): the update and the collection of production and of the plain arm.
  cost of a cycle of 98,304 decisions = the update at ten passes (first pass + 9 x the marginal pass) + one collected rollout
  rho = plain's / production's.   VERDICT (PREREG §4, its lower bound moved from 0.80 by Amendment 1 after the profile read 0.668):
      LAUNCH   0.60 < rho < 1.25, both update gates PASS, the plain update's peak under 10,240 MiB
      HOLD     anything else (a bound within 0.005: HOLD)
TIER B informs GROW-1 and the review's table, and decides nothing here.
"""
import argparse
import json
import os
import subprocess
import sys
import time
from pathlib import Path

HERE = Path(__file__).resolve().parent
PIN = "15136b61634b667bb9da5ccc6647ff9265238829"
LEVER = json.loads((HERE / "fresh_arm_plain1.json").read_text())["lever"]
CORE = LEVER[:LEVER.index("--d-model")]                 # what the plain arm switches off, without its size
BASE = ["--arch", "production", "--ent-coef", "0.0125"]
ALLOW = "--allow-nonproduction-arch"
FAMILIES = "d1,d2,d3,d4,s1,s3,v,t,x,g,c4,c1,c3,c2,c5,h"   # production's families without r: r's rows ARE the event tokens
# name: (tier, phase, extra argv, expected minutes)
CELLS = {
    "update_production": ("A", "update_bf16", [], 6),
    "update_plain": ("A", "update_bf16", LEVER, 6),
    "collect_plain": ("A", "collect", LEVER, 18),
    "collect_production": ("A", "collect", [], 18),
    "update_production_256": ("B", "update_bf16", ["--d-model", "256", "--trunk-ffn-dim", "512", ALLOW], 6),
    "update_plain_nohistory_384x4": ("B", "update_bf16", [*CORE, "--no-history-events", "--d-model", "384", "--trunk-ffn-dim", "768",
                                                          "--trunk-layers", "4"], 6),
    "update_production_nohistory": ("B", "update_bf16", ["--no-history-events", "--edge-bias-families", FAMILIES, ALLOW], 6),
    "update_production_noedges": ("B", "update_bf16", ["--edge-bias-families", "off", ALLOW], 6),
    "eager_parts": ("B", "eager", [], 4),
}
RHO_LO, RHO_HI, EDGE, PEAK_MIB = 0.60, 1.25, 0.005, 10_240.0


def suite():
    from agents.training import gpu_bench_suite as GS
    return GS


def config(name, out, quick):
    tier, phase, extra, _m = CELLS[name]
    d = out / name
    argv = " ".join([*BASE, *extra])
    if phase == "eager":
        return {"name": name, "argv": argv, "out": str(d / "phases" / "eager.json"), "device": "cpu" if quick else "cuda", "quick": quick}
    cfg = suite().phase_config(phase, quick, "cpu" if quick else "cuda", str(d))
    cfg["argv"] = argv
    return cfg


def head():
    from utils.paths import repo_root
    return subprocess.run(["git", "-C", str(repo_root()), "rev-parse", "HEAD"], capture_output=True, text=True, check=False).stdout.strip()


def run(a):
    if head() != PIN:
        print(f"REFUSED: the code on PYTHONPATH is at {head()[:12]}, not the pin {PIN[:12]}", file=sys.stderr)
        return 2
    out = Path(a.out).resolve()
    out.mkdir(parents=True, exist_ok=True)
    path = out / "profile.json"
    doc = json.loads(path.read_text()) if path.exists() else {"schema": "gen3_plain1_gpu_profile_v1", "pin": PIN, "quick": bool(a.quick),
                                                              "cells": {}, "started": time.strftime("%F %T")}
    if doc["quick"] != bool(a.quick):
        print("REFUSED: this directory holds the other mode's cells", file=sys.stderr)
        return 2

    def save():
        tmp = path.with_suffix(".tmp")
        tmp.write_text(json.dumps(doc, indent=1, default=str))
        tmp.replace(path)
    t0, spent0 = time.time(), sum(c.get("wall_s", 0) for c in doc["cells"].values())
    smi = None
    if not a.quick:
        fh = open(out / "nvsmi_100ms.csv", "a")
        smi = subprocess.Popen(["nvidia-smi", "--query-gpu=timestamp,utilization.gpu,memory.used,power.draw,clocks.sm,temperature.gpu",
                                "--format=csv,noheader,nounits", "-lms", "100"], stdout=fh, stderr=subprocess.DEVNULL)
    try:
        for name, (tier, phase, _x, minutes) in CELLS.items():
            if a.cells and name not in a.cells.split(","):
                continue
            if doc["cells"].get(name, {}).get("status") in ("ok", "oom"):
                continue
            left = a.budget_min - (spent0 + time.time() - t0) / 60
            if not a.quick and minutes > left:
                doc["cells"][name] = {"tier": tier, "status": "OWED", "why": f"{minutes} min expected, {left:.1f} left of {a.budget_min}"}
                save()
                print(f"{name}: OWED ({doc['cells'][name]['why']})", flush=True)
                continue
            d = out / name
            (d / "phases").mkdir(parents=True, exist_ok=True)
            (d / "logs").mkdir(parents=True, exist_ok=True)
            cfg, t1 = config(name, out, a.quick), time.time()
            print(f"{name}: START {time.strftime('%T')} ({minutes} min expected)", flush=True)
            if phase == "eager":
                cp = d / "phases" / "eager.cfg.json"
                cp.write_text(json.dumps(cfg))
                with open(d / "logs" / "eager.log", "w") as lf:
                    try:
                        rc = subprocess.run([sys.executable, "-u", str(HERE / "eager_parts.py"), str(cp)], stdout=lf, stderr=lf,
                                            timeout=900, check=False).returncode
                    except subprocess.TimeoutExpired:
                        rc = None
                body = json.loads(Path(cfg["out"]).read_text()) if Path(cfg["out"]).exists() else {}
                body["status"] = "ok" if rc == 0 else "timeout" if rc is None else f"exit {rc}"
            else:
                body = suite()._run_phase(phase, cfg, d, 25.0 if phase == "collect" else 15.0)
            body.update(tier=tier, argv=cfg["argv"], wall_s=time.time() - t1, t_start=t1, t_end=time.time())
            doc["cells"][name] = body
            save()
            print(f"{name}: {body['status']} in {body['wall_s']:.0f} s", flush=True)
    finally:
        if smi is not None:
            smi.terminate()
            smi.wait(timeout=10)
    return 0


def cycle(doc, arm):
    u, c = doc["cells"].get(f"update_{arm}", {}), doc["cells"].get(f"collect_{arm}", {})
    if u.get("status") != "ok" or c.get("status") != "ok":
        return None, f"{arm}: update {u.get('status')}, collection {c.get('status')}"
    steps = u["shape"]["rows"]
    s = c["summary"]
    collect = s["wall_s_median"] * steps / (s["env_steps_per_s_median"] * s["wall_s_median"])     # a rollout of exactly `steps` rows
    return {"update_s": u["train"]["update_s_est"], "marginal_pass_s": u["train"]["marginal_epoch_s"], "collect_s": collect,
            "gpu_wait_s": s["gpu_wait_s_per_rollout_median"], "cycle_s": u["train"]["update_s_est"] + collect,
            "sec_per_1M_steps": (u["train"]["update_s_est"] + collect) / steps * 1e6, "peak_reserved_mib": u.get("peak_reserved_mib"),
            "gate": (u.get("gate") or {}).get("verdict"), "params": u["shape"]["params"]}, None


def verdict(a):
    out = Path(a.out)
    doc = json.loads((out / "profile.json").read_text())
    rows, why = {}, []
    for arm in ("production", "plain"):
        rows[arm], bad = cycle(doc, arm)
        if bad:
            why.append(bad)
    rho = None
    if not why:
        rho = rows["plain"]["cycle_s"] / rows["production"]["cycle_s"]
        if not (RHO_LO + EDGE < rho < RHO_HI - EDGE):
            why.append(f"rho {rho:.3f} is not inside ({RHO_LO}, {RHO_HI})")
        why += [f"{k}: the compile parity gate reads {r['gate']}" for k, r in rows.items() if r["gate"] != "PASS"]
        if not (rows["plain"]["peak_reserved_mib"] or 1e9) < PEAK_MIB:
            why.append(f"the plain update's peak is {rows['plain']['peak_reserved_mib']} MiB")
    if doc.get("quick"):
        why.append("a --quick profile licenses nothing")
    res = {"verdict": "LAUNCH" if not why else "HOLD", "why": why, "rho": rho, "arms": rows,
           "tier_b": {n: {"status": c.get("status"), "update_s": (c.get("train") or {}).get("update_s_est"),
                          "marginal_pass_s": (c.get("train") or {}).get("marginal_epoch_s"), "peak_reserved_mib": c.get("peak_reserved_mib"),
                          "gate": (c.get("gate") or {}).get("verdict")} for n, c in doc["cells"].items() if c.get("tier") == "B"}}
    (out / "verdict.json").write_text(json.dumps(res, indent=1, default=str))
    print(json.dumps(res, indent=1, default=str))
    if a.license and not why:
        Path(a.license).mkdir(parents=True, exist_ok=True)
        (Path(a.license) / "PROFILE_OK").write_text(f"rho {rho:.4f} {time.strftime('%F %T')} {out / 'verdict.json'}\n")
    return 0 if not why else 3


def main():
    ap = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    sub = ap.add_subparsers(dest="cmd", required=True)
    sub.add_parser("list")
    r = sub.add_parser("run")
    r.add_argument("--out", required=True)
    r.add_argument("--budget-min", type=float, default=60.0)
    r.add_argument("--quick", action="store_true")
    r.add_argument("--cells", default="", help="a comma list (the rehearsal)")
    v = sub.add_parser("verdict")
    v.add_argument("--out", required=True)
    v.add_argument("--license", help="the driver's directory: PROFILE_OK is written there on LAUNCH")
    a = ap.parse_args()
    if a.cmd == "list":
        for n, (t, p, x, m) in CELLS.items():
            print(f"{t}  {n:30s} {p:12s} {m:3d} min  {' '.join([*BASE, *x])}")
        print(f"tier A {sum(c[3] for c in CELLS.values() if c[0] == 'A')} min, all {sum(c[3] for c in CELLS.values())} min")
        return 0
    return run(a) if a.cmd == "run" else verdict(a)


if __name__ == "__main__":
    os.environ.setdefault("PYTHONUNBUFFERED", "1")
    sys.exit(main())
