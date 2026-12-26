"""THE JUDGES' TEST, as registered in ``designs/tools/luck_judges.md`` §3: does a judge's difference at a seat's
departures predict the RESULT of the game, in both directions, and beyond what an action nobody played predicts.

The unit is a seat-game; the resampling unit is its CLUSTER (a game's two seats; a deal's two players). Every
statistic is an ordinary least-squares slope of the real result on sums of the judge's differences, with the start
estimate, the known-teams luck and the player's role as covariates with free coefficients; intervals are percentile
bootstrap over clusters, seeded. Pure numpy; no simulator.

``python -m main.luck.judge_stats --lines <judge lines.jsonl ...> --luck <validate lines.jsonl ...> --roles
<roles.json> --out <result.json>``
"""
from __future__ import annotations

import argparse
import json
import sys
from typing import Any, Dict, List, Optional, Sequence, Tuple

import numpy as np

#: a difference is CLEAR (a verdict would be shown) at this size or more, and at twice its standard error or more
FLOOR = 0.05
WIDEN = 2.0
BOOT, SEED = 4000, 20261225


def clear(delta: float, se: Optional[float]) -> bool:
    return abs(delta) >= FLOOR and se is not None and np.isfinite(se) and abs(delta) >= WIDEN * se


# ------------------------------------------------------------------------------------------------ a seat-game's row
def seat_row(rec: Dict[str, Any]) -> Tuple[Optional[Dict[str, float]], str]:
    """The regressors of one judged seat-game, or ``(None, why)`` when it does not enter (registration §3.2)."""
    if not rec.get("ok"):
        return None, "not read: " + str(rec.get("error", ""))[:60]
    if rec.get("ended_by") != "played" or rec.get("result") is None:
        return None, f"ended_by {rec.get('ended_by')}"
    row = {k: 0.0 for k in ("x", "z", "xp", "xn", "x0", "zp", "zn", "z0", "xb", "n_dep", "n_clear", "n_b", "n_pos",
                            "n_neg")}
    for d in rec["decisions"]:
        if not d.get("usable"):
            return None, "a decision without a judgement"
        if d.get("agreed"):
            continue
        a, se = float(d["a_delta"]), d.get("a_se")
        row["x"] += a
        row["n_dep"] += 1
        if clear(a, se):
            row["xp" if a > 0 else "xn"] += a
            row["n_pos" if a > 0 else "n_neg"] += 1
            row["n_clear"] += 1
            if d.get("b_delta") is not None:
                row["xb"] += float(d["b_delta"])
                row["n_b"] += 1
        else:
            row["x0"] += a
        p = d.get("a_delta_placebo")
        if p is not None:
            p = float(p)
            row["z"] += p
            dj = np.asarray(d["a_placebo"], dtype=np.float64) - np.asarray(d["a_pick"], dtype=np.float64)
            if clear(p, float(dj.std(ddof=1) / np.sqrt(len(dj))) if len(dj) > 1 else None):
                row["zp" if p > 0 else "zn"] += p
            else:
                row["z0"] += p
    row.update(y=float(rec["result"]), start=float(rec["start"]), n_dec=float(rec["n_decisions"]))
    return row, ""


# ------------------------------------------------------------------------------------------------ the regression
def ols(y: np.ndarray, cols: Sequence[np.ndarray]) -> np.ndarray:
    """Least-squares coefficients of ``y`` on ``cols`` (the caller supplies any intercept or indicator columns)."""
    return np.linalg.lstsq(np.column_stack(cols), y, rcond=None)[0]


def design(rows: Sequence[Dict[str, float]], roles: Sequence[str], names: Sequence[str]) -> Tuple[np.ndarray, List[np.ndarray]]:
    """``y`` and the columns: the named regressors, then start, luck, and one indicator per role."""
    y = np.array([r["y"] for r in rows])
    cols = [np.array([r[n] for r in rows]) for n in names]
    cols += [np.array([r["start"] for r in rows]), np.array([r["luck"] for r in rows])]
    for role in sorted(set(roles)):
        cols.append(np.array([1.0 if q == role else 0.0 for q in roles]))
    return y, cols


def slopes(rows: Sequence[Dict[str, float]], roles: Sequence[str], clusters: Sequence[str], names: Sequence[str],
           contrasts: Sequence[Tuple[str, str]] = (), boot: int = BOOT, seed: int = SEED) -> Dict[str, Dict[str, float]]:
    """The slope of each named regressor and each contrast ``a - b``: the point estimate, the 95 % percentile
    interval over ``boot`` cluster resamples, and the share of resamples at or below zero (the one-sided p)."""
    y, cols = design(rows, roles, names)
    X = np.column_stack(cols)
    k = len(names)

    def stat(beta: np.ndarray) -> List[float]:
        return [float(beta[i]) for i in range(k)] + [float(beta[names.index(a)] - beta[names.index(b)])
                                                     for a, b in contrasts]

    point = stat(np.linalg.lstsq(X, y, rcond=None)[0])
    ids = sorted(set(clusters))
    members = {c: [i for i, q in enumerate(clusters) if q == c] for c in ids}
    rng = np.random.default_rng(seed)
    draws = []
    for _ in range(boot):
        pick = rng.integers(0, len(ids), len(ids))
        idx = [i for j in pick for i in members[ids[j]]]
        draws.append(stat(np.linalg.lstsq(X[idx], y[idx], rcond=None)[0]))
    D = np.array(draws)
    out = {}
    for j, name in enumerate(list(names) + [f"{a}-{b}" for a, b in contrasts]):
        lo, hi = np.quantile(D[:, j], [0.025, 0.975])
        out[name] = {"slope": point[j], "low": float(lo), "high": float(hi), "p_le_0": float((D[:, j] <= 0).mean())}
    return out


def mean_ci(values: Sequence[float], boot: int = BOOT, seed: int = SEED) -> Dict[str, float]:
    """A mean with its 95 % percentile bootstrap interval (the values are the clusters)."""
    v = np.asarray(values, dtype=np.float64)
    rng = np.random.default_rng(seed)
    m = v[rng.integers(0, len(v), (boot, len(v)))].mean(axis=1)
    lo, hi = np.quantile(m, [0.025, 0.975])
    return {"mean": float(v.mean()), "low": float(lo), "high": float(hi), "n": int(len(v))}


# ------------------------------------------------------------------------------------------------ the verdicts
def t1(s: Dict[str, Dict[str, float]], x: str = "x", contrast: Optional[str] = "x-z") -> str:
    """Registration §3.3. PASS: the slope's interval is above 0, and the contrast with the action nobody played is
    above 0. CALIBRATED: PASS and the slope's interval holds 1. MARKER: the slope clears 0 but the contrast does not.
    FAIL: the slope's interval holds 0 with a point estimate below 0.5. Else INCONCLUSIVE."""
    b = s[x]
    if b["low"] > 0:
        if contrast is not None and not s[contrast]["low"] > 0:
            return "MARKER"
        return "CALIBRATED" if b["low"] <= 1.0 <= b["high"] else "PASS"
    if b["slope"] < 0.5:
        return "FAIL"
    return "INCONCLUSIVE"


def t2(s: Dict[str, Dict[str, float]]) -> Dict[str, bool]:
    """Registration §3.4, per direction: the slope of the clear differences of that sign is above 0 (one-sided,
    Holm over the two directions at 0.05), AND it exceeds the slope of the clear differences of the same sign of the
    action nobody played (one-sided 0.05)."""
    p = {"choice": s["xp"]["p_le_0"], "pick": s["xn"]["p_le_0"]}
    order = sorted(p, key=lambda d: p[d])
    holm = {order[0]: p[order[0]] < 0.025}
    holm[order[1]] = holm[order[0]] and p[order[1]] < 0.05
    guard = {"choice": s["xp-zp"]["p_le_0"] < 0.05, "pick": s["xn-zn"]["p_le_0"] < 0.05}
    return {d: bool(holm[d] and guard[d]) for d in ("choice", "pick")}


def t3(d: Dict[str, float]) -> str:
    """Registration §3.5: the stronger player's judged total minus the weaker one's, by deal. PASS: the interval is
    above 0. FAIL: below 0. Else INCONCLUSIVE."""
    if d["low"] > 0:
        return "PASS"
    if d["high"] < 0:
        return "FAIL"
    return "INCONCLUSIVE"


# ------------------------------------------------------------------------------------------------ the whole test
def analyse(lines: Sequence[Dict[str, Any]], luck: Dict[Tuple[str, str], float],
            roles: Dict[str, Dict[str, str]], boot: int = BOOT) -> Dict[str, Any]:
    """Every registered statistic. ``roles[path] = {"p1": role, "p2": role, "cluster": id}``; a seat without a role
    is not part of the test. ``luck[(path, side)]`` is the known-teams luck total."""
    rows, rl, cl, keys = [], [], [], []
    left: Dict[str, int] = {}
    planned = 0
    for rec in lines:
        info = roles.get(rec["path"])
        if info is None or rec["side"] not in info:
            continue
        planned += 1
        row, why = seat_row(rec)
        if row is not None and (rec["path"], rec["side"]) not in luck:
            row, why = None, "no known-teams luck"
        if row is None:
            left[why.split(":")[0]] = left.get(why.split(":")[0], 0) + 1
            continue
        row["luck"] = luck[(rec["path"], rec["side"])]
        rows.append(row)
        rl.append(info[rec["side"]])
        cl.append(info["cluster"])
        keys.append((rec["path"], rec["side"]))
    out: Dict[str, Any] = {"planned": planned, "entered": len(rows), "left_out": left, "clusters": len(set(cl)),
                           "by_role": {r: rl.count(r) for r in sorted(set(rl))}}
    out["left_out_share"] = 1.0 - len(rows) / planned if planned else float("nan")
    # T1 and T2 for judge A
    s1 = slopes(rows, rl, cl, ["x", "z"], [("x", "z")], boot=boot)
    s2 = slopes(rows, rl, cl, ["xp", "xn", "x0", "zp", "zn", "z0"], [("xp", "zp"), ("xn", "zn")], boot=boot)
    out["A"] = {"T1": {"verdict": t1(s1), "slopes": s1, "without_placebo": slopes(rows, rl, cl, ["x"], boot=boot)},
                "T2": {"passes": t2(s2), "slopes": s2}}
    # judge B: its sum over the departures A calls clear, beside A's small differences and the action nobody played
    with_b = [i for i, r in enumerate(rows) if r["n_b"] == r["n_clear"]]
    if len(with_b) >= 30:
        rb, lb, cb = [rows[i] for i in with_b], [rl[i] for i in with_b], [cl[i] for i in with_b]
        sb = slopes(rb, lb, cb, ["xb", "x0", "z"], boot=boot)
        sj = slopes(rb, lb, cb, ["xb", "xp", "xn", "x0", "z"], boot=boot)
        out["B"] = {"T1": {"verdict": t1(sb, "xb", None), "slopes": sb}, "joint_with_A": sj, "seat_games": len(rb)}
    # T3: by deal, the stronger player's judged total minus the weaker one's
    pairs: Dict[str, Dict[str, Dict[str, float]]] = {}
    for row, role, c in zip(rows, rl, cl):
        if role in ("strong", "weak"):
            pairs.setdefault(c, {})[role] = row
    both = [p for p in pairs.values() if len(p) == 2]
    if both:
        d = {k: mean_ci([p["strong"][k] - p["weak"][k] for p in both], boot=boot)
             for k in ("x", "z", "n_dep", "y", "xb")}
        out["T3"] = {"verdict": t3(d["x"]), "total": d["x"], "placebo_total": d["z"], "departures": d["n_dep"],
                     "result": d["y"], "playout_total": d["xb"], "deals": len(both)}
    if out["left_out_share"] > 0.25:               # too many seat-games left out to rule selection out (§3.2, 4)
        out["downgraded"] = True
        for j in ("A", "B"):
            if j in out and out[j]["T1"]["verdict"] in ("PASS", "CALIBRATED"):
                out[j]["T1"]["verdict"] = "INCONCLUSIVE"
        out["A"]["T2"]["passes"] = {"choice": False, "pick": False}
        if "T3" in out and out["T3"]["verdict"] == "PASS":
            out["T3"]["verdict"] = "INCONCLUSIVE"
    out["descriptive"] = {
        "departures_per_seat_game": float(np.mean([r["n_dep"] for r in rows])),
        "clear_share": float(sum(r["n_clear"] for r in rows) / max(1.0, sum(r["n_dep"] for r in rows))),
        "clear_for_choice_share": float(sum(r["n_pos"] for r in rows) / max(1.0, sum(r["n_clear"] for r in rows))),
        "sd": {k: float(np.std([r[k] for r in rows])) for k in ("x", "z", "xp", "xn", "x0", "xb", "y", "luck")},
        "by_role_mean_total": {r: float(np.mean([row["x"] for row, q in zip(rows, rl) if q == r]))
                               for r in sorted(set(rl))},
    }
    return out


def agreement(lines: Sequence[Dict[str, Any]], roles: Dict[str, Dict[str, str]], boot: int = BOOT,
              seed: int = SEED) -> Dict[str, Any]:
    """Judge B against judge A over the departures that carry both (registration §3.6): the slope of B's difference
    on A's (bootstrap over clusters), and the share of sign disagreements where both are clear."""
    a, b, c, both_clear, disagree = [], [], [], 0, 0
    close_a = close_b = n_dep = 0
    for rec in lines:
        info = roles.get(rec["path"])
        if info is None or rec["side"] not in info or not rec.get("ok"):
            continue
        for d in rec["decisions"]:
            if not d.get("usable") or d.get("agreed"):
                continue
            n_dep += 1
            close_a += 0 if clear(d["a_delta"], d.get("a_se")) else 1
            if d.get("b_delta") is None:
                continue
            a.append(d["a_delta"])
            b.append(d["b_delta"])
            c.append(info["cluster"])
            bc = clear(d["b_delta"], d.get("b_se"))
            close_b += 0 if bc else 1
            if bc:
                both_clear += 1
                disagree += 1 if (d["a_delta"] > 0) != (d["b_delta"] > 0) else 0
    if len(a) < 30:
        return {"departures_with_both": len(a)}
    A, B = np.array(a), np.array(b)
    ids = sorted(set(c))
    members = {q: [i for i, v in enumerate(c) if v == q] for q in ids}
    rng = np.random.default_rng(seed)

    def slope(idx: Sequence[int]) -> float:
        return float(np.polyfit(A[idx], B[idx], 1)[0])

    D = []
    for _ in range(boot):
        pick = rng.integers(0, len(ids), len(ids))
        D.append(slope([i for j in pick for i in members[ids[j]]]))
    lo, hi = np.quantile(D, [0.025, 0.975])
    return {"departures": n_dep, "departures_with_both": len(a), "too_close_share_A": close_a / max(1, n_dep),
            "too_close_share_B_of_A_clear": close_b / len(a),
            "slope_B_on_A": {"slope": slope(list(range(len(a)))), "low": float(lo), "high": float(hi)},
            "both_clear": both_clear, "sign_disagreements": disagree,
            "same_sign_share_all": float(((A > 0) == (B > 0)).mean())}


def read_luck(paths: Sequence[str]) -> Dict[Tuple[str, str], float]:
    """``(path, side) -> luck total`` off ``main.luck.validate run --mode truth`` lines (complete, played games)."""
    out = {}
    for p in paths:
        for ln in open(p):
            r = json.loads(ln)
            if r.get("ok") and r.get("mode") == "truth" and r["res"]["ledger"].get("complete") \
                    and r["res"].get("ended_by") == "played":
                out[(r["path"], r["side"])] = float(r["res"]["luck"]["total"])
    return out


def main(argv: Optional[Sequence[str]] = None) -> int:
    ap = argparse.ArgumentParser(prog="python -m main.luck.judge_stats")
    ap.add_argument("--lines", nargs="+", required=True)
    ap.add_argument("--luck", nargs="+", required=True)
    ap.add_argument("--roles", required=True)
    ap.add_argument("--out", required=True)
    ap.add_argument("--boot", type=int, default=BOOT)
    args = ap.parse_args(argv)
    lines = [json.loads(ln) for p in args.lines for ln in open(p)]
    roles = json.load(open(args.roles))
    res = analyse(lines, read_luck(args.luck), roles, boot=args.boot)
    res["agreement"] = agreement(lines, roles, boot=args.boot)
    with open(args.out, "w") as f:
        json.dump(res, f, indent=1)
    print(json.dumps(res, indent=1))
    return 0


if __name__ == "__main__":
    sys.exit(main())
