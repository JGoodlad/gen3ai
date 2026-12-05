"""Power of X74's Kakuna read (PREREG §8), computed BEFORE any game of it, THROUGH THE RULE'S OWN CODE
(`main.b1.kakuna_rule.contrast` / `classify`) and this registration's own label (`x74_rule.kakuna_verdict`). A
simulation: no game is played and none is read.

The design, as registered (`read_spec_kakuna.json`): six arms of three finals each, one per dose index x: `d0` (the
banked CE-3d swap finals, x = 0), `d1`..`d4` (X72's round-1..4 finals, x = 1..4) and `end` (the finals of X74's read
round K, x = 4 + K); panels F (forum72), H (heldout72_hpfix) and P (p72); unit seeds 60-119 = 600 deals x 2 games =
1,200 games a final a panel. The generative model and the deal design are X72's `kakuna_power.py` (BOUNDARY-1's
ASSUMED team model, and the same with no team-by-arm interaction), with two changes the design needs:

* the three LINEAGES persist: lineage i's six finals share an offset a_i ~ N(0, sig_L^2), and each final adds its own
  u ~ N(0, sig_F^2). The rule pools the within-arm variance of the run scores, which holds both; the shared part
  cancels in any contrast, so a persistent offset makes the interval conservative;
* the effect is a DOSE-RESPONSE, a level for each dose index. `linear`: r / 4 pp a dose index (r = pp per 80M of
  dose, the unit of X72's `dose_U`). `x72-then-flat`: r / 4 pp a dose index up to x = 4 and NOTHING after, which is
  the case the trend cannot tell from a dose that still pays (its least-squares slope is > 0 though X74's own rounds
  add nothing): PREREG §8.6 limit 1.

Targets:
    trend_K<K>   the linear dose trend over the six arms    THE DECIDING contrast, reported here in pp per 80M
    step_U       end - d4                                   reported (it gates the nomination: must not be NEGATIVE)
    dose_U       end - d0                                   reported (X72's `dose_U` at twice the dose when K = 4)
Per cell: P(POSITIVE), the false rates at r = 0, coverage of the true least-squares slope, the median half-width, and
the label's rates (P(DOSE-BELOW-BAR), P(nomination SUPERSEDE) with the probe passing). Part 7 is a comparison and not
the registered design: the same six arms at TWICE the deals, to show what more games do to `dose_U`'s interval.

Deterministic: `SeedSequence([20261204, part, scenario index, rate index, chunk])`. CPU only, from the repo root with
PYTHONPATH=src (the optional argument is the worker count; the output does not depend on it):
    python designs/research_state/measurements/x74_swap_dose_2026-12-04/kakuna_power.py 5 > kakuna_power.log
"""
import importlib.util
import math
import random
import sys
from multiprocessing import Pool
from pathlib import Path

import numpy as np

from main.b1.kakuna_rule import NEGATIVE, POSITIVE, classify, contrast

_spec = importlib.util.spec_from_file_location("x74_rule", Path(__file__).resolve().parent / "x74_rule.py")
x74_rule = importlib.util.module_from_spec(_spec)
_spec.loader.exec_module(x74_rule)

SEED = 20261204
LEVEL = 0.90
TEAMS, UNIT_SEEDS, DEALS = 72, range(60, 120), 10
BASE = 0.51
ARM_ORDER = x74_rule.ARM_ORDER
ARMS = {a: [f"{a}_{i}" for i in (1, 2, 3)] for a in ARM_ORDER}
PANELS = ("F", "H", "P")
THIRD = 1.0 / 3.0
U = {"F": THIRD, "H": THIRD, "P": THIRD}
MODEL_B1 = {"sd_our": 10.0, "sd_their": 9.0, "tau": 5.0}
MODEL_NO_TAU = {"sd_our": 10.0, "sd_their": 9.0, "tau": 0.0}
#: (sig_L, sig_F) in pp. X72's read saw run scores on U spreading with an SD of 0.17 pp (plat) and 0.78 pp (s0) at
#: 3,600 games a final, whose game noise alone is 0.83 pp: no real spread is visible, so 0 / 0.5 is the central case.
SCENARIOS = ((0.0, 0.0), (0.0, 0.5), (0.5, 0.5), (0.0, 1.0), (0.0, 1.5))
RATES = (0.0, 0.5, 0.8, 1.0, 1.5, 2.0)      # r, pp per 80M of dose; 0.8 = X72's dose_U point estimate
REPS, CHUNK = 600, 100
DOUBLE_PART = 6                             # the part that plays twice the deals (a comparison, not the design)


def design(unit_seeds=UNIT_SEEDS):
    def draws(s):
        r = random.Random(s)
        return [r.choice(range(TEAMS)) for _ in range(DEALS)]

    a = np.array([t for s in unit_seeds for t in draws(s)])
    b = np.array([t for s in unit_seeds for t in draws(s + 1)])
    return a, b


A, B = design()
TWO = np.full(len(A), 2.0)
#: part 7 only (NOT the registered design): twice the deals, unit seeds 60-179
A2, B2 = design(range(60, 180))
TWO2 = np.full(len(A2), 2.0)


def levels(shape, rate, k):
    """The six arms' true levels (pp above d0) for a dose-response ``shape`` at ``rate`` pp per 80M."""
    xs = x74_rule.TREND[k]["x"]
    if shape == "linear":
        return [rate / 4.0 * x for x in xs]
    if shape == "x72-then-flat":
        return [rate / 4.0 * min(x, 4) for x in xs]
    raise ValueError(shape)


def experiment(rng, sig_l, sig_f, lev, m, deals=None):
    a_, b_, two_ = deals if deals is not None else (A, B, TWO)
    lin = sig_l / 100 * rng.standard_normal(3)
    data = {r: {} for labs in ARMS.values() for r in labs}
    seed = {r: lin[i] + sig_f / 100 * rng.standard_normal() for labs in ARMS.values() for i, r in enumerate(labs)}
    for p in PANELS:
        our = m["sd_our"] / 100 * rng.standard_normal(TEAMS)
        their = m["sd_their"] / 100 * rng.standard_normal(TEAMS)
        for arm, shift in zip(ARM_ORDER, lev):
            inter = m["tau"] / 100 * rng.standard_normal(TEAMS)
            for r in ARMS[arm]:
                prob = BASE + shift / 100 + seed[r] + our[a_] + their[b_] + inter[a_]
                data[r][p] = (a_, b_, two_, rng.binomial(2, np.clip(prob, 0.02, 0.98)).astype(float))
    return data


def chunk(task):
    part_i, si, ri, ci, sig_l, sig_f, shape, rate, model, n, k = task
    deals = (A2, B2, TWO2) if part_i == DOUBLE_PART else None
    rng = np.random.default_rng(np.random.SeedSequence([SEED, part_i, si, ri, ci]))
    lev = levels(shape, rate, k)
    trend = {a: float(c) for a, c in x74_rule.TREND[k]["arms"].items()}
    truth = {"trend": x74_rule.per_80m(x74_rule.trend_psi(lev, k), k), "step_U": lev[5] - lev[4], "dose_U": lev[5] - lev[0]}
    rows = []
    for _ in range(n):
        data = experiment(rng, sig_l, sig_f, lev, model, deals)
        st = contrast(data, ARMS, trend, U, LEVEL)
        lo, hi = 100 * st["lo"], 100 * st["hi"]
        cls = classify(lo, hi)["class"]
        out = {"trend": (cls, x74_rule.per_80m(lo, k), x74_rule.per_80m(hi, k))}
        for name, coef in (("step_U", {"end": 1.0, "d4": -1.0}), ("dose_U", {"end": 1.0, "d0": -1.0})):
            s2 = contrast(data, ARMS, coef, U, LEVEL)
            out[name] = (classify(100 * s2["lo"], 100 * s2["hi"])["class"], 100 * s2["lo"], 100 * s2["hi"])
        v = x74_rule.kakuna_verdict(k, cls, lo, hi, out["step_U"][0], "NOT-MORE-BY-BAR")
        for name, (c, a, b) in out.items():
            rows.append((name, c == POSITIVE, c == NEGATIVE, a <= truth[name] <= b, (b - a) / 2,
                         v["label"] == x74_rule.DOSE_BELOW_BAR, v["nomination"] == x74_rule.SUPERSEDE))
    return (part_i, si, ri), rows, truth


def part(pool, part_i, title, model, k, scenarios, shape="linear", rates=RATES):
    todo = [(part_i, si, ri, ci, sl, sf, shape, rate, model, min(CHUNK, REPS - ci * CHUNK), k)
            for si, (sl, sf) in enumerate(scenarios) for ri, rate in enumerate(rates)
            for ci in range(math.ceil(REPS / CHUNK))]
    out, truths = {}, {}
    for key, rows, truth in pool.imap_unordered(chunk, todo):
        out.setdefault(key, []).extend(rows)
        truths[key] = truth
    print(f"\n{title}: our-team SD {model['sd_our']:g} pp, their-team SD {model['sd_their']:g} pp, team-by-arm "
          f"interaction SD {model['tau']:g} pp; read round K = {k} (the end arm at dose index {4 + k}, {20 * (4 + k)}M "
          f"past d0); shape {shape}; {2 * len(A2 if part_i == DOUBLE_PART else A)} games a final a panel, level {LEVEL}; "
          f"{REPS} experiments a cell (a "
          f"rate's Monte-Carlo SE at most {0.5 / math.sqrt(REPS):.3f})")
    for name in ("trend", "step_U", "dose_U"):
        for si, (sl, sf) in enumerate(scenarios):
            cs = []
            for ri in range(len(rates)):
                r = [x for x in out[(part_i, si, ri)] if x[0] == name]
                cs.append({"pos": np.mean([x[1] for x in r]), "neg": np.mean([x[2] for x in r]),
                           "cover": np.mean([x[3] for x in r]), "half": float(np.median([x[4] for x in r])),
                           "below": np.mean([x[5] for x in r]), "sup": np.mean([x[6] for x in r]),
                           "truth": truths[(part_i, si, ri)][name]})
            z = cs[0]
            unit = "pp per 80M" if name == "trend" else "pp"
            line = (f"  {name:<6} lineage SD {sl:.1f} final SD {sf:.1f} pp | median half-width {z['half']:.2f} {unit} | "
                    f"coverage {min(c['cover'] for c in cs):.3f}-{max(c['cover'] for c in cs):.3f} | P(POSITIVE) at r "
                    + " ".join(f"{e:g}: {c['pos']:.2f}" for e, c in zip(rates, cs))
                    + " | P(NEGATIVE) at r " + " ".join(f"{e:g}: {c['neg']:.3f}" for e, c in zip(rates[:2], cs[:2])))
            if name == "trend":
                line += (" | true slope (pp per 80M) at r " + " ".join(f"{e:g}: {c['truth']:.2f}" for e, c in zip(rates, cs))
                         + " | P(DOSE-BELOW-BAR) at r " + " ".join(f"{e:g}: {c['below']:.2f}" for e, c in zip(rates, cs))
                         + " | P(nomination SUPERSEDE, the probe passing) at r "
                         + " ".join(f"{e:g}: {c['sup']:.2f}" for e, c in zip(rates, cs)))
            print(line)


def main():
    a_use = np.bincount(A, minlength=TEAMS)
    print(f"design: unit seeds {UNIT_SEEDS.start}-{UNIT_SEEDS.stop - 1}, {len(A)} deals x 2 games = {2 * len(A)} games a "
          f"final a panel, panels {', '.join(PANELS)}; teams piloted {int((a_use > 0).sum())} of {TEAMS} (uses "
          f"{int(a_use[a_use > 0].min())}-{int(a_use.max())}); arms " + ", ".join(f"{k} x{len(v)}" for k, v in ARMS.items())
          + f"; seed {SEED}; r = the true dose rate in pp per 80M (X72's dose_U unit); bar {x74_rule.BAR_PP_PER_80M} pp per 80M")
    with Pool(int(sys.argv[1]) if len(sys.argv) > 1 else 5) as pool:
        part(pool, 0, "1. BOUNDARY-1's ASSUMED team model", MODEL_B1, 4, SCENARIOS)
        part(pool, 1, "2. no team-by-arm interaction", MODEL_NO_TAU, 4, (SCENARIOS[1], SCENARIOS[3]))
        for k in (1, 2, 3):
            part(pool, 1 + k, f"{2 + k}. BOUNDARY-1's ASSUMED team model, a chain whose read round is {k}", MODEL_B1, k,
                 (SCENARIOS[1],))
        part(pool, 5, "6. BOUNDARY-1's ASSUMED team model, X72's rounds gain and X74's add NOTHING", MODEL_B1, 4,
             (SCENARIOS[1],), shape="x72-then-flat", rates=(0.0, 0.8, 1.6, 2.4))
        part(pool, DOUBLE_PART, "7. COMPARISON, NOT REGISTERED: twice the deals (unit seeds 60-179), BOUNDARY-1's ASSUMED "
             "team model; read dose_U here for what more games do to a contrast of three finals against three",
             MODEL_B1, 4, (SCENARIOS[1],), rates=(0.0, 1.0, 2.0))


if __name__ == "__main__":
    main()
