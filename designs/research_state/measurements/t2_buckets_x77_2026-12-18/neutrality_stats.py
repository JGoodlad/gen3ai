"""How far two cells' served log-probs sit apart on SAME-STATE decisions (a frozen record). Read-only, CPU, numpy only.

    python3 neutrality_stats.py <cell A dir> <cell B dir> [--json OUT]

`neutrality_compare.py` counts flips and reports the largest |delta log-prob| over every legal entry, which an action of
probability 1e-18 can set. This reads the same pairs in the units a decision is made in: per row the total-variation
distance between the two cells' action distributions (half the L1 distance of the probabilities), the largest
|delta log-prob| over the actions with probability >= 1e-3 in either cell, and for the trainee the |delta value|;
each as max and quantiles over the same-state pairs of all rollouts.
"""
from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path
from typing import Any, Dict

import numpy as np


def _q(x: np.ndarray) -> Dict[str, float]:
    if not x.size:
        return {}
    return {"n": int(x.size), "p50": float(np.quantile(x, 0.5)), "p99": float(np.quantile(x, 0.99)),
            "p99.9": float(np.quantile(x, 0.999)), "max": float(x.max())}


def side_stats(da: Path, db: Path, side: str, n: int) -> Dict[str, Any]:
    tv, dl, dv, blocks = [], [], [], []
    for i in range(n):
        za, zb = np.load(da / f"rollout_{i}.npz"), np.load(db / f"rollout_{i}.npz")
        ka = {tuple(r): j for j, r in enumerate(np.stack([za[f"{side}.env"], za[f"{side}.episode"], za[f"{side}.dec_n"]], 1).tolist())}
        kb = {tuple(r): j for j, r in enumerate(np.stack([zb[f"{side}.env"], zb[f"{side}.episode"], zb[f"{side}.dec_n"]], 1).tolist())}
        common = [k for k in ka if k in kb]
        xa = np.fromiter((ka[k] for k in common), dtype=np.int64, count=len(common))
        xb = np.fromiter((kb[k] for k in common), dtype=np.int64, count=len(common))
        same = za[f"{side}.obs_hash"][xa] == zb[f"{side}.obs_hash"][xb]
        xa, xb = xa[same], xb[same]
        la, lb = za[f"{side}.logp"][xa].astype(np.float64), zb[f"{side}.logp"][xb].astype(np.float64)
        pa, pb = np.exp(la), np.exp(lb)                      # exp(-inf) = 0: an illegal action
        tv.append(0.5 * np.abs(pa - pb).sum(axis=1))
        likely = (pa >= 1e-3) | (pb >= 1e-3)
        with np.errstate(invalid="ignore"):
            d = np.where(likely, np.abs(la - lb), 0.0)
        dl.append(d.max(axis=1))
        if f"{side}.value" in za.files:
            dv.append(np.abs(za[f"{side}.value"][xa].astype(np.float64) - zb[f"{side}.value"][xb].astype(np.float64)))
        blocks.append(int(same.sum()))
    out = {"same_state_pairs": blocks, "total_variation": _q(np.concatenate(tv)),
           "max_abs_dlogp_on_actions_p_ge_1e-3": _q(np.concatenate(dl))}
    if dv:
        out["abs_dvalue"] = _q(np.concatenate(dv))
    return out


def main() -> int:
    ap = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    ap.add_argument("a")
    ap.add_argument("b")
    ap.add_argument("--json", default=None)
    args = ap.parse_args()
    da, db = Path(args.a), Path(args.b)
    n = min(len(list(da.glob("rollout_*.json"))), len(list(db.glob("rollout_*.json"))))
    res = {"a": str(da), "b": str(db), "opponent": side_stats(da, db, "opp", n), "trainee": side_stats(da, db, "tr", n)}
    print(json.dumps(res, indent=1))
    if args.json:
        Path(args.json).write_text(json.dumps(res, indent=1) + "\n")
    return 0


if __name__ == "__main__":
    sys.exit(main())
