"""Compare two cells of `neutrality_rollout.py` (a frozen record of what ran). Read-only, CPU, numpy only.

    python3 neutrality_compare.py <cell A dir> <cell B dir> [--json OUT]

Per rollout and per side (the opponents' decisions, the trainee's decisions), rows are matched by the keyed draw's own
key (env, episode, decision number in the episode). A matched pair is a SAME-STATE pair when both cells served it on a
bit-identical observation row (equal 64-bit hashes). A different action at a same-state pair is a FLIP: the two cells'
networks were asked the same question and the keyed draw (the same uniform in both cells) chose differently. Rows after
a flip in the same game are on different states and are counted as DOWNSTREAM, not compared.

Reported per side: matched keys, same-state pairs, flips (each listed with its log-prob rows' max |delta|), greedy
(argmax) differences on same-state pairs, and over the same-state pairs the log-probs' count of bitwise differences and
max |delta| on the entries legal in both (legal: finite and above -1e8; an entry legal in one cell only is a LEGALITY
MISMATCH), plus the trainee's value max |delta|. Beside them: the rollout's counters and the trainee buffer's array
sha256s. Every count is an integer; the float deltas are reported and decide nothing.
"""
from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path
from typing import Any, Dict

import numpy as np

LEGAL_FLOOR = -1e8


def _keys(z: Any, side: str) -> np.ndarray:
    k = np.stack([z[f"{side}.env"].astype(np.int64), z[f"{side}.episode"].astype(np.int64),
                  z[f"{side}.dec_n"].astype(np.int64)], axis=1)
    return k


def _index(k: np.ndarray) -> Dict[tuple, int]:
    return {tuple(r): i for i, r in enumerate(k.tolist())}


def compare_side(za: Any, zb: Any, side: str) -> Dict[str, Any]:
    ka, kb = _keys(za, side), _keys(zb, side)
    ia, ib = _index(ka), _index(kb)
    out: Dict[str, Any] = {"rows": [int(ka.shape[0]), int(kb.shape[0])],
                           "duplicate_keys": [int(ka.shape[0] - len(ia)), int(kb.shape[0] - len(ib))]}
    common = [k for k in ia if k in ib]
    out["matched_keys"] = len(common)
    out["keys_only_in_one"] = [len(ia) - len(common), len(ib) - len(common)]
    if not common:
        return out
    xa = np.fromiter((ia[k] for k in common), dtype=np.int64, count=len(common))
    xb = np.fromiter((ib[k] for k in common), dtype=np.int64, count=len(common))
    same = za[f"{side}.obs_hash"][xa] == zb[f"{side}.obs_hash"][xb]
    out["same_state_pairs"] = int(same.sum())
    out["downstream_pairs"] = int((~same).sum())
    xa, xb = xa[same], xb[same]
    la, lb = za[f"{side}.logp"][xa], zb[f"{side}.logp"][xb]
    aa, ab = za[f"{side}.action"][xa], zb[f"{side}.action"][xb]
    lega = np.isfinite(la) & (la > LEGAL_FLOOR)
    legb = np.isfinite(lb) & (lb > LEGAL_FLOOR)
    both = lega & legb
    with np.errstate(invalid="ignore"):
        d = np.where(both, np.abs(la.astype(np.float64) - lb.astype(np.float64)), 0.0)
    out["legality_mismatch_entries"] = int((lega != legb).sum())
    out["logp_entries_legal_both"] = int(both.sum())
    out["logp_entries_bits_differ"] = int(((la.view(np.uint32) != lb.view(np.uint32)) & both).sum())
    out["logp_rows_bits_differ"] = int((((la.view(np.uint32) != lb.view(np.uint32)) & both).any(axis=1)).sum())
    out["logp_max_abs_delta"] = float(d.max()) if d.size else 0.0
    out["logp_rows_delta_gt"] = {"1e-6": int((d.max(axis=1) > 1e-6).sum()), "1e-5": int((d.max(axis=1) > 1e-5).sum()),
                                 "1e-4": int((d.max(axis=1) > 1e-4).sum()), "1e-3": int((d.max(axis=1) > 1e-3).sum())}
    ga = np.where(lega, la, -np.inf).argmax(axis=1)
    gb = np.where(legb, lb, -np.inf).argmax(axis=1)
    out["argmax_differ"] = int((ga != gb).sum())
    if f"{side}.greedy" in za.files:
        out["greedy_differ"] = int((za[f"{side}.greedy"][xa] != zb[f"{side}.greedy"][xb]).sum())
    flip = np.flatnonzero(aa != ab)
    out["flips"] = int(flip.size)
    keys = _keys(za, side)[xa]
    out["flip_list"] = [{"env": int(keys[i, 0]), "episode": int(keys[i, 1]), "dec_n": int(keys[i, 2]),
                         "action": [int(aa[i]), int(ab[i])], "row_max_abs_dlogp": float(d[i].max()),
                         "logp_of_the_two_actions_a": [float(la[i, aa[i]]), float(la[i, ab[i]])],
                         "logp_of_the_two_actions_b": [float(lb[i, aa[i]]), float(lb[i, ab[i]])]} for i in flip[:40]]
    if f"{side}.value" in za.files:
        va, vb = za[f"{side}.value"][xa].astype(np.float64), zb[f"{side}.value"][xb].astype(np.float64)
        out["value_max_abs_delta"] = float(np.abs(va - vb).max()) if va.size else 0.0
        out["value_bits_differ"] = int((za[f"{side}.value"][xa].view(np.uint32) != zb[f"{side}.value"][xb].view(np.uint32)).sum())
    if f"{side}.u" in za.files:
        out["keyed_uniform_differ"] = int((za[f"{side}.u"][xa] != zb[f"{side}.u"][xb]).sum())
    if f"{side}.slot" in za.files:
        out["slot_differ"] = int((za[f"{side}.slot"][xa] != zb[f"{side}.slot"][xb]).sum())
    return out


def compare_rollout(da: Path, db: Path, idx: int) -> Dict[str, Any]:
    ja = json.loads((da / f"rollout_{idx}.json").read_text())
    jb = json.loads((db / f"rollout_{idx}.json").read_text())
    za, zb = np.load(da / f"rollout_{idx}.npz"), np.load(db / f"rollout_{idx}.npz")
    out: Dict[str, Any] = {"index": idx, "env_steps": [ja["env_steps"], jb["env_steps"]],
                           "counters": [ja["counters"], jb["counters"]],
                           "counters_equal": ja["counters"] == jb["counters"] and ja["env_steps"] == jb["env_steps"],
                           "server_near_boundary_total": [ja["server_near_boundary_total"], jb["server_near_boundary_total"]],
                           "opponent": compare_side(za, zb, "opp"), "trainee": compare_side(za, zb, "tr")}
    names = sorted(n for n in set(ja["buffer"]) | set(jb["buffer"])
                   if "sha256" in (ja["buffer"].get(n) or {}) and "sha256" in (jb["buffer"].get(n) or {}))
    eq = [n for n in names if ja["buffer"][n]["sha256"] == jb["buffer"][n]["sha256"]]
    out["trainee_buffer"] = {"arrays": len(names), "arrays_sha256_equal": len(eq),
                             "differing": [n for n in names if n not in eq][:60]}
    return out


def main() -> int:
    ap = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    ap.add_argument("a")
    ap.add_argument("b")
    ap.add_argument("--json", default=None)
    args = ap.parse_args()
    da, db = Path(args.a), Path(args.b)
    n = min(len(list(da.glob("rollout_*.json"))), len(list(db.glob("rollout_*.json"))))
    res: Dict[str, Any] = {"a": str(da), "b": str(db), "rollouts": [compare_rollout(da, db, i) for i in range(n)]}
    tot: Dict[str, Dict[str, int]] = {}
    for side in ("opponent", "trainee"):
        tot[side] = {k: sum(int(r[side].get(k, 0)) for r in res["rollouts"])
                     for k in ("matched_keys", "same_state_pairs", "downstream_pairs", "flips", "argmax_differ",
                               "legality_mismatch_entries", "logp_rows_bits_differ")}
        tot[side]["rows_a"] = sum(r[side]["rows"][0] for r in res["rollouts"])
        tot[side]["rows_b"] = sum(r[side]["rows"][1] for r in res["rollouts"])
    res["totals"] = tot
    res["logp_max_abs_delta"] = {side: max((r[side].get("logp_max_abs_delta", 0.0) for r in res["rollouts"]), default=0.0)
                                 for side in ("opponent", "trainee")}
    res["bit_identical"] = bool(n) and all(
        r["counters_equal"] and r["trainee_buffer"]["arrays_sha256_equal"] == r["trainee_buffer"]["arrays"]
        and all(r[s]["rows"][0] == r[s]["rows"][1] == r[s].get("same_state_pairs") and r[s]["flips"] == 0
                and r[s]["logp_rows_bits_differ"] == 0 for s in ("opponent", "trainee")) for r in res["rollouts"])
    for r in res["rollouts"]:
        for side in ("opponent", "trainee"):
            o = {k: v for k, v in r[side].items() if k != "flip_list"}
            print(f"rollout {r['index']} {side}: {json.dumps(o)}")
            for f in r[side].get("flip_list", []):
                print(f"    FLIP {json.dumps(f)}")
        print(f"rollout {r['index']}: env steps {r['env_steps']} counters_equal {r['counters_equal']} "
              f"{r['counters'] if not r['counters_equal'] else ''} near-boundary totals {r['server_near_boundary_total']} "
              f"| buffer arrays sha256-equal {r['trainee_buffer']['arrays_sha256_equal']} of {r['trainee_buffer']['arrays']}")
    print("TOTALS:", json.dumps(tot), "max |dlogp| on same-state pairs:", res["logp_max_abs_delta"],
          "BIT-IDENTICAL" if res["bit_identical"] else "NOT bit-identical")
    if args.json:
        Path(args.json).write_text(json.dumps(res, indent=1) + "\n")
    return 0


if __name__ == "__main__":
    sys.exit(main())
