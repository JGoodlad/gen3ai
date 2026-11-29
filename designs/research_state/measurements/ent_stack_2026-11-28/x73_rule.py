"""X73 (ENT-STACK), the swap on Segment B's three plateau candidates: THE DECIDING RULE and THE ENTROPY FLOOR
(PREREG §6, §7).

A frozen record of one registration, never a tool. It reads no game and no run: ``decide`` takes the three paired
cells a cross reader hands it, ``floor`` takes entropies a diagnostics reader hands it.

THE PAIRED CROSS (PREREG §5). For each parent p (p = 1, 2, 3: ``rb_b1c_s5101``, ``rb_b1c_s5102``, ``rb_b1c_s5110``,
in that order) the swap fork of p plays the unchanged fork of p, ONE cell of 16,000 mirrored pairs, both sides
greedy. ``d[p]`` = the swap fork's score in that cell, in pp, minus 50. Only the three same-parent cells are played:
a cross-parent cell carries the two parents' difference, which cancels in the mean of a full 3 x 3 cross but adds
nothing to the estimate of the fork spread (both designs hold 2 degrees of freedom for it).

THE STATISTIC treats the three parents as a SAMPLE of lineages (the claim is about the lever, not about six files):

    D      = mean(d)                                      the swap's lead over the unchanged recipe, pp
    s2     = the sample variance of the three d (ddof 1)  fork luck, lever-by-parent spread and game noise
    V_FLOOR= 2 x 0.5^2 + 2500 / (2 x 16,000) = 0.578125 pp^2 (a fork's luck at SD 0.5 pp on each side, the top of the
             banked plateau-fork range, X70 PREREG §6.1; plus one cell's binomial bound at 50 %)
    SE     = sqrt(max(s2, V_FLOOR) / 3)
    90 % interval = D +- z(0.95) SE                      half-width at least 0.7221 pp

    STACKS         iff the lower end > 0   (the swap lifts these lineages at +20M)
    COSTS          iff the upper end < 0
    NOT-SEPARATED  otherwise
    INCONCLUSIVE   a cell missing, not OK, or not exactly 16,000 completed pairs: nothing is computed
    Rule 8: an end within 1e-9 pp of 0 fires nothing (NOT-SEPARATED) and is recorded in ``near_boundary``.

LABELS, beside the class and never changing it:
    SAMPLE-WIDER   s2 > V_FLOOR: the forks spread more than the floor assumed, so the interval ran on a 2-df sample
                   variance with a normal multiplier (it under-covers there; PREREG §6.3 prices it)
    SIGN-SPLIT     some d[p]'s own 90 % game-noise interval lies wholly above 0 and another's wholly below 0

REPORTED, never deciding: the exact 2-df Student-t interval D +- t(0.95, 2) sqrt(s2 / 3); the fixed-files interval
D +- z sqrt(cell_var / 3) (game noise only); each d[p] with its game-noise interval.

THE ENTROPY FLOOR (PREREG §7): X72's, unchanged, 0.24188438802957535 nats (0.5 x the lowest banked CE-3d swap end
entropy 0.4837687760591507, X70's ENT-COLLAPSED bar); ``self-check`` re-derives it from CE-3d's banked record when
that file is present. It FIRES iff a swap fork's statistic is below it by more than 1e-9 nats.

    python x73_rule.py self-check            # hand cases, rule 8, the floor's provenance
    python x73_rule.py simulate              # operating characteristics (PREREG §6.3)
    python x73_rule.py decide <d.json>       # d.json = {"score_pp": [s1, s2, s3], "pairs": [16000] x 3,
                                             #           "ok": [true, true, true]} -> one JSON verdict
    python x73_rule.py floor <e1> [<e2> <e3>]

Deterministic: numpy's default_rng on SeedSequence([20261128, scenario index]). CPU only; needs numpy and scipy.
"""
from __future__ import annotations

import json
import math
import sys
from pathlib import Path
from typing import Any, Dict, List, Sequence

PAIRS = 16000
PARENTS = ("rb_b1c_s5101", "rb_b1c_s5102", "rb_b1c_s5110")
SIG_FLOOR_PP = 0.5
Z90 = 1.6448536269514722          # z(0.95)
T90_2DF = 2.919985580355516       # t(0.95, 2)
EPS_PP = 1e-9
FLOOR_NATS = 0.24188438802957535  # X72 PREREG §7 (0.5 x 0.4837687760591507)
FLOOR_EPS = 1e-9
CE3D_DIAG = Path(__file__).resolve().parent.parent / "ce3d_magnet_screen_2026-11-11" / "record" / "diag9_ce3d.json"
SEED = 20261128


def cell_var(pairs: int) -> float:
    """The binomial bound on a cell mean's variance at 50 %, pp^2 (a mirrored pair is two games)."""
    return 2500.0 / (2.0 * pairs)


def v_floor(pairs: int = PAIRS, sig: float = SIG_FLOOR_PP) -> float:
    return 2.0 * sig * sig + cell_var(pairs)


def _mean(xs: Sequence[float]) -> float:
    return math.fsum(xs) / len(xs)


def _var(xs: Sequence[float]) -> float:
    m = _mean(xs)
    return math.fsum((x - m) ** 2 for x in xs) / (len(xs) - 1)


def _cls(lo: float, hi: float) -> Dict[str, Any]:
    near = [name for name, v in (("lo", lo), ("hi", hi)) if abs(v) <= EPS_PP]
    if lo > EPS_PP:
        c = "STACKS"
    elif hi < -EPS_PP:
        c = "COSTS"
    else:
        c = "NOT-SEPARATED"
    return {"class": c, "near_boundary": near}


def decide(score_pp: Sequence[float], pairs: Sequence[int] = (PAIRS,) * 3,
           ok: Sequence[bool] = (True,) * 3) -> Dict[str, Any]:
    reasons: List[str] = []
    if len(score_pp) != 3 or len(pairs) != 3 or len(ok) != 3:
        reasons.append("exactly three paired cells are required (one a parent)")
    else:
        for p, (s, n, k) in enumerate(zip(score_pp, pairs, ok)):
            if not k:
                reasons.append(f"cell {PARENTS[p]} is not OK")
            if n != PAIRS:
                reasons.append(f"cell {PARENTS[p]} holds {n} completed pairs, not {PAIRS}")
            if not (isinstance(s, (int, float)) and math.isfinite(s) and 0.0 <= s <= 100.0):
                reasons.append(f"cell {PARENTS[p]} has no valid score")
    if reasons:
        return {"class": "INCONCLUSIVE", "reasons": reasons}
    d = [s - 50.0 for s in score_pp]
    D, s2, cv, vf = _mean(d), _var(d), cell_var(PAIRS), v_floor()
    se = math.sqrt(max(s2, vf) / 3.0)
    lo, hi = D - Z90 * se, D + Z90 * se
    out = {"D_pp": D, "lo_pp": lo, "hi_pp": hi, "half_pp": Z90 * se, "s2_pp2": s2, "v_floor_pp2": vf,
           "d_pp": d, **_cls(lo, hi)}
    g = Z90 * math.sqrt(cv)
    per = [{"parent": PARENTS[p], "d_pp": x, "lo_pp": x - g, "hi_pp": x + g} for p, x in enumerate(d)]
    labels = []
    if s2 > vf:
        labels.append("SAMPLE-WIDER")
    if any(c["lo_pp"] > EPS_PP for c in per) and any(c["hi_pp"] < -EPS_PP for c in per):
        labels.append("SIGN-SPLIT")
    t_half = T90_2DF * math.sqrt(s2 / 3.0)
    f_half = Z90 * math.sqrt(cv / 3.0)
    out.update({"labels": labels, "per_parent": per,
                "reported": {"t2df": {"lo_pp": D - t_half, "hi_pp": D + t_half, "half_pp": t_half},
                             "fixed_files": {"lo_pp": D - f_half, "hi_pp": D + f_half, "half_pp": f_half}}})
    return out


def floor(stats: Sequence[float]) -> Dict[str, Any]:
    fired = [i for i, e in enumerate(stats) if e < FLOOR_NATS - FLOOR_EPS]
    near = [i for i, e in enumerate(stats) if abs(e - FLOOR_NATS) <= FLOOR_EPS]
    return {"floor_nats": FLOOR_NATS, "stats": list(stats), "fired": bool(fired), "fired_index": fired,
            "near_boundary": near}


def self_check() -> Dict[str, Any]:
    checks = []

    def ok(name: str, cond: bool) -> None:
        checks.append({"check": name, "ok": bool(cond)})

    vf = v_floor()
    ok("V_FLOOR = 0.578125 pp^2", abs(vf - 0.578125) < 1e-12)
    ok("floor half-width = 0.7221 pp", abs(Z90 * math.sqrt(vf / 3) - 0.72207) < 1e-4)
    try:
        from scipy.stats import norm, t
        ok("z(0.95) matches scipy", abs(norm.ppf(0.95) - Z90) < 1e-12)
        ok("t(0.95, 2) matches scipy", abs(t.ppf(0.95, 2) - T90_2DF) < 1e-9)
    except ImportError:
        ok("scipy present", False)
    r = decide([51.5, 51.0, 51.2])
    ok("+1.23 pp, tight spread -> STACKS on the floor", r["class"] == "STACKS" and r["labels"] == [])
    r = decide([50.3, 49.9, 50.1])
    ok("+0.1 pp -> NOT-SEPARATED", r["class"] == "NOT-SEPARATED")
    r = decide([48.6, 49.0, 48.8])
    ok("-1.2 pp -> COSTS", r["class"] == "COSTS")
    r = decide([53.0, 49.0, 51.0])
    ok("+1 pp, spread 2 pp -> SAMPLE-WIDER, SIGN-SPLIT, NOT-SEPARATED",
       r["class"] == "NOT-SEPARATED" and r["labels"] == ["SAMPLE-WIDER", "SIGN-SPLIT"])
    edge = 50.0 + Z90 * math.sqrt(vf / 3.0)
    r = decide([edge, edge, edge])
    ok("rule 8: lower end at 0 -> NOT-SEPARATED, recorded", r["class"] == "NOT-SEPARATED" and "lo" in r["near_boundary"])
    ok("a short cell -> INCONCLUSIVE", decide([51, 51, 51], pairs=(16000, 15999, 16000))["class"] == "INCONCLUSIVE")
    ok("a failed cell -> INCONCLUSIVE", decide([51, 51, 51], ok=(True, False, True))["class"] == "INCONCLUSIVE")
    ok("floor fires below", floor([0.30, 0.24, 0.5])["fired_index"] == [1])
    ok("floor at the bar fires nothing", floor([FLOOR_NATS])["fired"] is False)
    if CE3D_DIAG.exists():
        doc = json.loads(CE3D_DIAG.read_text())
        ends = _swap_ends(doc)
        ok(f"floor = 0.5 x min CE-3d swap end entropy ({len(ends)} read)",
           bool(ends) and abs(0.5 * min(ends) - FLOOR_NATS) < 1e-15)
    else:
        ok("CE-3d record absent: floor provenance not re-derived", True)
    return {"ok": all(c["ok"] for c in checks), "checks": checks}


def _swap_ends(doc: Any) -> List[float]:
    """CE-3d's recorded swap end entropies: ``summary.swap_end_entropy`` of ``record/diag9_ce3d.json``."""
    return [float(v) for v in doc["summary"]["swap_end_entropy"].values()]


def simulate(reps: int = 50000) -> Dict[str, Any]:
    import numpy as np

    sig_f = (0.0, 0.3, 0.4, 0.5, 0.7, 1.0)
    sig_tau = (0.0, 0.5, 1.0)
    effects = (0.0, 0.5, 1.0, 1.5, 2.0)
    rows = []
    idx = 0
    for pairs in (4000, 8000, 16000):
        cv, vf = cell_var(pairs), v_floor(pairs)
        for st in sig_tau:
            for sf in sig_f:
                if pairs != PAIRS and st != 0.0:
                    continue
                for eff in effects:
                    rng = np.random.default_rng(np.random.SeedSequence([SEED, idx]))
                    idx += 1
                    d = (eff + st * rng.standard_normal((reps, 3)) + sf * rng.standard_normal((reps, 3))
                         - sf * rng.standard_normal((reps, 3)) + math.sqrt(cv) * rng.standard_normal((reps, 3)))
                    m, s2 = d.mean(1), d.var(1, ddof=1)
                    half = Z90 * np.sqrt(np.maximum(s2, vf) / 3)
                    th = T90_2DF * np.sqrt(s2 / 3)
                    rows.append({"pairs": pairs, "sig_tau": st, "sig_f": sf, "effect": eff,
                                 "stacks": float(np.mean(m - half > EPS_PP)), "costs": float(np.mean(m + half < -EPS_PP)),
                                 "cover": float(np.mean((m - half <= eff) & (eff <= m + half))),
                                 "half_med": float(np.median(half)),
                                 "t2df_stacks": float(np.mean(m - th > EPS_PP)), "t2df_half_med": float(np.median(th)),
                                 "sample_wider": float(np.mean(s2 > vf))})
    return {"reps": reps, "seed": SEED, "rows": rows}


def _print_sim(res: Dict[str, Any]) -> None:
    print(f"x73_rule simulate: {res['reps']} experiments a row, seed {res['seed']}; d_p = effect + tau_p + e_p - f_p "
          f"+ game noise; sig_f = a fork's luck SD (each side), sig_tau = the lever-by-parent SD, pp")
    print("registered rule: D +- z(0.95) sqrt(max(s2, V_FLOOR) / 3); beside it the exact 2-df t interval (reported)")
    print(f"{'pairs':>6} {'tau':>4} {'sig_f':>5} | {'half(med)':>9} {'false STACKS':>12} {'cover@0':>7} | "
          f"P(STACKS) +0.5 +1.0 +1.5 +2.0 | t2df: half(med)  P(+1)  P(+1.5) | P(SAMPLE-WIDER @0)")
    rows = res["rows"]
    keys = sorted({(r["pairs"], r["sig_tau"], r["sig_f"]) for r in rows}, key=lambda k: (k[0] != PAIRS, k))
    for k in keys:
        rs = {r["effect"]: r for r in rows if (r["pairs"], r["sig_tau"], r["sig_f"]) == k}
        z = rs[0.0]
        print(f"{k[0]:>6} {k[1]:>4.1f} {k[2]:>5.1f} | {z['half_med']:>9.3f} {z['stacks']:>12.4f} {z['cover']:>7.3f} | "
              f"          {rs[0.5]['stacks']:.2f} {rs[1.0]['stacks']:.2f} {rs[1.5]['stacks']:.2f} {rs[2.0]['stacks']:.2f} | "
              f"      {z['t2df_half_med']:.3f}   {rs[1.0]['t2df_stacks']:.2f}   {rs[1.5]['t2df_stacks']:.2f} | "
              f"{z['sample_wider']:.3f}")


def main(argv: Sequence[str]) -> int:
    if not argv:
        print(__doc__)
        return 2
    cmd = argv[0]
    if cmd == "self-check":
        r = self_check()
        print(json.dumps(r, indent=1))
        return 0 if r["ok"] else 1
    if cmd == "simulate":
        _print_sim(simulate())
        return 0
    if cmd == "decide" and len(argv) == 2:
        doc = json.loads(Path(argv[1]).read_text())
        print(json.dumps(decide(doc["score_pp"], doc.get("pairs", (PAIRS,) * 3), doc.get("ok", (True,) * 3)),
                         indent=1))
        return 0
    if cmd == "floor" and len(argv) >= 2:
        r = floor([float(x) for x in argv[1:]])
        print(json.dumps(r))
        return 10 if r["fired"] else 0
    print(__doc__)
    return 2


if __name__ == "__main__":
    sys.exit(main(sys.argv[1:]))
