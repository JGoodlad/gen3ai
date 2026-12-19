"""X14-P's reader (SCREEN.md §5, §6): a frozen record of how the screen's numbers were computed, never a tool.

    PYTHONPATH=src python3 read_pilot.py points --models <archive> --out points.json     # after the four runs
    PYTHONPATH=src python3 read_pilot.py decide --points points.json --cells cells.json --out decision.json

`points` reads each run dir (read-only): the wall clock of SCREEN §5, the read checkpoints with their sha256, the
VOID guards a run dir can show, and the reported mechanism rows. `decide` takes the cells `main.h2h play-many`
printed (its JSON summaries, concatenated into one list) and applies §6. CPU only; it plays nothing.
"""
from __future__ import annotations

import argparse
import hashlib
import json
import math
import os
import re
import statistics
import sys
from pathlib import Path
from typing import Any

PIN = "136f01e7136dd23ef1b671898f1c8c6bc4f294a2"
SEEDS = (1401, 1402)
RUNS = {(arm, s): f"rb_x14p_{arm}_s{s}" for arm in ("off", "on") for s in SEEDS}
DUMP = "rollout/collect_ms"
MATCHED_STEPS = 15_000_000
FLOOR_PP = 1.76          # main.b1.cross.FLOOR_PP: the seed-SD floor at 15M
T90_2DF = 2.920          # t_{0.95, 2}
RULE8_EPS = 1e-9
MIN_PAIRS = 1000
BURN_IN = 3
REPORT_TAGS = ("rollout/collect_ms", "train/train_ms", "train/learning_rate", "train/approx_kl", "train/clip_fraction",
               "train/entropy_loss", "train/selfplay_fraction", "lifecycle/cuda_update_peak_reserved_mib",
               "rust_env/gpu_wait_ms_per_host_step", "overlap/play_ms", "overlap/join_wait_ms",
               "overlap/prox_forward_ms", "overlap/is_ess", "overlap/is_weight_truncated_frac", "overlap/behaviour_kl",
               "overlap/is_weight_mean", "behaviour_snapshot/excluded_frac", "behaviour_snapshot/max_abs_dlogp_judged",
               "behaviour/max_abs_dlogp_judged", "staleness/rows_age_0_share", "staleness/rows_age_1_share",
               "staleness/rows_age_2plus_share", "staleness/probe_age_1_approx_kl", "staleness/probe_age_1_clip_frac")


def _sha256(path: str) -> str:
    h = hashlib.sha256()
    with open(path, "rb") as f:
        for chunk in iter(lambda: f.read(1 << 20), b""):
            h.update(chunk)
    return h.hexdigest()


def _stats(xs: list[float]) -> dict[str, float] | None:
    xs = [float(x) for x in xs if math.isfinite(x)]
    if not xs:
        return None
    return {"n": len(xs), "median": statistics.median(xs), "mean": statistics.fmean(xs), "min": min(xs), "max": max(xs)}


def _segments(run_dir: str) -> tuple[list[dict[str, Any]], list[str]]:
    """One segment per event file that holds a dump row, in time order; rows = {tag: [(step, value, wall)]}."""
    from tensorboard.backend.event_processing.event_accumulator import EventAccumulator

    from main.x35.tbrows import own_event_files

    segs, all_tags = [], set()
    for f in own_event_files(run_dir):
        ea = EventAccumulator(f, size_guidance={"scalars": 0})
        ea.Reload()
        avail = set(ea.Tags().get("scalars", []))
        all_tags |= avail
        rows = {t: sorted((int(e.step), float(e.value), float(e.wall_time)) for e in ea.Scalars(t))
                for t in avail if t == DUMP or t in REPORT_TAGS or t.startswith(("overlap/", "staleness/"))}
        if rows.get(DUMP):
            walls = [r[2] for r in rows[DUMP]]
            segs.append({"file": os.path.basename(f), "first_wall": min(walls), "last_wall": max(walls), "rows": rows})
    segs.sort(key=lambda s: s["first_wall"])
    return segs, sorted(all_tags)


def _k9b(run_dir: str, name: str) -> dict[str, Any]:
    """AM-6's ceilings on a FRESH run's own rows: `main.x35.batch.judge_k9b` with fork step 0 (`k9b_read` reads forks)."""
    from main.x35 import batch as XB
    from main.x35.tbrows import load_segments

    tag_of = dict(XB.K9B_TAGS, **XB.K9B_SNAPSHOT_TAGS)
    segs = load_segments(run_dir, list(tag_of.values()) + [XB.K9B_OVERLAP_TAG], after_step=0)
    series: dict[str, list[tuple[int, float]]] = {k: [] for k in tag_of}
    n_overlap = 0
    for seg in segs:
        for key, tag in tag_of.items():
            series[key] += seg.rows.get(tag, [])
        n_overlap += len(seg.rows.get(XB.K9B_OVERLAP_TAG, []))
    evidence = XB.recorded_overlap(run_dir)
    if n_overlap:
        evidence.append(f"{n_overlap} own {XB.K9B_OVERLAP_TAG} row(s)")
    log = Path(run_dir) / "launcher_child.full.log"
    text = log.read_text(errors="replace") if log.is_file() else ""
    return XB.judge_k9b(name, 0, series, text, overlap=bool(evidence), overlap_evidence=evidence).as_dict()


def read_run(models: str, arm: str, seed: int) -> dict[str, Any]:
    name = RUNS[(arm, seed)]
    run_dir = os.path.join(models, name)
    segs, tags = _segments(run_dir)
    t0 = segs[0]["first_wall"]
    gaps = [(segs[i]["last_wall"], segs[i + 1]["first_wall"]) for i in range(len(segs) - 1)]

    def wall(mtime: float) -> float:
        return mtime - t0 - sum(b - a for a, b in gaps if b <= mtime)

    ckpts = []
    for f in sorted(os.listdir(os.path.join(run_dir, "checkpoints"))):
        m = re.fullmatch(r"checkpoint_(\d+)_steps\.zip", f)
        if m:
            p = os.path.join(run_dir, "checkpoints", f)
            ckpts.append({"step": int(m.group(1)), "path": p, "wall_s": wall(os.path.getmtime(p))})
    ckpts.sort(key=lambda c: c["step"])
    final = os.path.join(run_dir, "final_model.zip")
    meta = json.loads((Path(run_dir) / "metadata.json").read_text())
    hashes = sorted({str(meta.get("git_hash"))} | {str(h.get("git_hash")) for h in meta.get("pin_history") or []})
    crash_dir = Path(run_dir) / "crashes"
    n_crash = len(list(crash_dir.glob("restart_err_*"))) if crash_dir.is_dir() else 0
    log = Path(run_dir) / "launcher_child.full.log"
    text = log.read_text(errors="replace") if log.is_file() else ""
    # the cycle rows: every dump after the 3rd of each process
    cycles: list[dict[str, float]] = []
    overlap_missing = 0
    for seg in segs:
        dumps = seg["rows"][DUMP]
        by = {t: {s: v for s, v, _ in rs} for t, rs in seg["rows"].items()}
        for k, (step, _v, w) in enumerate(dumps, 1):
            if arm == "on" and k >= 3 and step not in by.get("overlap/play_ms", {}):
                overlap_missing += 1   # the dump after a process's 2nd update, and every later one, carries overlap rows
            if k <= BURN_IN:
                continue
            pstep, _pv, pw = dumps[k - 2]
            if w - pw <= 0 or step <= pstep:
                continue
            rec = {"step": step, "cycle_s": w - pw, "fps_wall": (step - pstep) / (w - pw)}
            rec.update({t: by[t][step] for t in by if step in by[t]})
            cycles.append(rec)
    n_overlap_rows = sum(len(seg["rows"].get("overlap/play_ms", [])) for seg in segs)
    k9 = _k9b(run_dir, name)
    void: list[str] = []
    if any(h != PIN for h in hashes):
        void.append(f"a recorded git hash is not the pin: {hashes}")
    if n_crash > 1:
        void.append(f"{n_crash} crash restarts")
    if k9.get("verdict") != "PASS":
        void.append(f"K9(b) {k9.get('verdict')}: {k9.get('reasons')}")
    if arm == "on" and (n_overlap_rows == 0 or overlap_missing):
        void.append(f"overlap rows: {n_overlap_rows} in all, {overlap_missing} dump(s) from a process's 3rd on without one")
    if arm == "off" and any(t.startswith("overlap/") for t in tags):
        void.append("an OFF run has overlap/* rows")
    if re.search(r"CUDA error|device-side assert|Xid", text):
        void.append("a CUDA fault line in the child log")
    last_step = segs[-1]["rows"][DUMP][-1][0]
    return {"run": name, "arm": arm, "seed": seed, "run_dir": run_dir, "t0": t0, "n_processes": len(segs),
            "restart_gaps_s": [b - a for a, b in gaps], "crash_restarts": n_crash, "git_hashes": hashes,
            "last_dump_step": last_step, "final": {"path": final, "wall_s": wall(os.path.getmtime(final)),
                                                   "step": int(meta.get("num_timesteps") or last_step)},
            "checkpoints": ckpts, "k9b": {k: k9.get(k) for k in ("verdict", "reasons", "max_after_fork", "fires")},
            "t2_growth_warnings": text.count("grew the CUDA reservation"), "void": void,
            "fps_wall": _stats([c["fps_wall"] for c in cycles]), "cycle_s": _stats([c["cycle_s"] for c in cycles]),
            "tags": {t: _stats([c[t] for c in cycles if t in c]) for t in sorted({k for c in cycles for k in c}
                                                                                 - {"step", "cycle_s", "fps_wall"})},
            "lr_last20": _stats([c["train/learning_rate"] for c in cycles[-20:] if "train/learning_rate" in c])}


def points(models: str) -> dict[str, Any]:
    runs = {f"{arm}_s{s}": read_run(models, arm, s) for arm in ("off", "on") for s in SEEDS}
    w_star = statistics.fmean(runs[f"off_s{s}"]["final"]["wall_s"] for s in SEEDS)
    read: dict[str, Any] = {}
    for s in SEEDS:
        off = runs[f"off_s{s}"]
        read[f"off_s{s}"] = {"what": "final", **off["final"], "sha256": _sha256(off["final"]["path"])}
        on = runs[f"on_s{s}"]
        inside = [c for c in on["checkpoints"] if c["wall_s"] <= w_star]
        if on["final"]["wall_s"] <= w_star:
            pick = {"what": "final (the run ended inside W*: a FINDING)", **on["final"]}
        else:
            pick = {"what": "the last periodic checkpoint inside W*", **max(inside, key=lambda c: c["step"])}
        read[f"on_s{s}"] = {**pick, "sha256": _sha256(pick["path"])}
        ms = min((c for c in on["checkpoints"] if c["step"] >= MATCHED_STEPS), key=lambda c: c["step"])
        read[f"on_s{s}_matched_steps"] = {"what": "the first checkpoint >= 15M", **ms, "sha256": _sha256(ms["path"])}
    return {"pin": PIN, "w_star_s": w_star, "read": read, "runs": runs}


def decide(pts: dict[str, Any], cells: list[dict[str, Any]], reference_sha: str) -> dict[str, Any]:
    by = {(c["player_sha256"], c["opponent_sha256"]): c for c in cells}
    regimes = sorted({c["regime_id"] for c in cells})
    s: dict[str, float] = {}
    reasons: list[str] = []
    for key, rp in pts["read"].items():
        c = by.get((rp["sha256"], reference_sha))
        if c is None or c["pairs"] < MIN_PAIRS:
            if not key.endswith("_matched_steps"):
                reasons.append(f"{key}: the cell against R is missing or short ({None if c is None else c['pairs']} pairs)")
            continue
        s[key] = 100.0 * c["score"]
    for key, r in pts["runs"].items():
        if r["void"]:
            reasons.append(f"{key} VOID: {r['void']}")
    if len(regimes) != 1:
        reasons.append(f"the cells are on {len(regimes)} regimes: {regimes}")
    cross = {}
    for a in SEEDS:
        for b in SEEDS:
            c = by.get((pts["read"][f"on_s{a}"]["sha256"], pts["read"][f"off_s{b}"]["sha256"]))
            if c is not None:
                cross[f"on_s{a} vs off_s{b}"] = {"score_pp": 100.0 * c["score"], "pairs": c["pairs"], "se_pp": c["se_pp"]}
    out: dict[str, Any] = {"S_pp": s, "regimes": regimes, "reasons": reasons, "reported_cross": cross,
                           "reported_cross_mean_minus_50": (statistics.fmean(v["score_pp"] for v in cross.values()) - 50.0)
                           if len(cross) == 4 else None}
    if reasons:
        out["verdict"] = "INCONCLUSIVE"
        return out
    on = [s[f"on_s{x}"] for x in SEEDS]
    off = [s[f"off_s{x}"] for x in SEEDS]
    d = statistics.fmean(on) - statistics.fmean(off)
    s_on, s_off = statistics.stdev(on), statistics.stdev(off)
    se = math.sqrt((max(s_on, FLOOR_PP) ** 2 + max(s_off, FLOOR_PP) ** 2) / 2.0)
    u, lo = d + T90_2DF * se, d - T90_2DF * se
    out.update({"D_pp": d, "sd_on_pp": s_on, "sd_off_pp": s_off, "SE_pp": se, "interval90_pp": [lo, u],
                "verdict": "INCONCLUSIVE" if abs(u) <= RULE8_EPS else "DROP" if u < 0 else "PROMOTE"})
    ms = [s.get(f"on_s{x}_matched_steps") for x in SEEDS]
    if all(v is not None for v in ms):
        out["reported_matched_steps_D_pp"] = statistics.fmean(ms) - statistics.fmean(off)  # type: ignore[arg-type]
    return out


def main() -> int:
    ap = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    sub = ap.add_subparsers(dest="verb", required=True)
    p = sub.add_parser("points")
    p.add_argument("--models", required=True)
    p.add_argument("--out", required=True)
    q = sub.add_parser("decide")
    q.add_argument("--points", required=True)
    q.add_argument("--cells", required=True)
    q.add_argument("--reference-sha256", default="4047f43806619825bb4054590662c7e47b16e67f69e59c3156a5da561c367c0b")
    q.add_argument("--out", required=True)
    a = ap.parse_args()
    if a.verb == "points":
        res = points(a.models)
    else:
        res = decide(json.loads(Path(a.points).read_text()), json.loads(Path(a.cells).read_text()), a.reference_sha256)
    Path(a.out).write_text(json.dumps(res, indent=1) + "\n")
    print(json.dumps({k: v for k, v in res.items() if k != "runs"}, indent=1))
    return 0


if __name__ == "__main__":
    sys.exit(main())
