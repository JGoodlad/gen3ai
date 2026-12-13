"""Power of X76's Kakuna read (PREREG §8), computed BEFORE any game of it, THROUGH THE RULE'S OWN CODE
(`main.b1.kakuna_rule.contrast` / `classify`) and this registration's own label (`x76_rule.kakuna_verdict`). A
simulation: no game is played and none is read.

The design, as registered (`read_spec_kakuna.json`): four arms of three finals each: `lo1`, `lo2` (X74's round-3 and
round-4 finals: dose index -1 and 0, in rounds of 20M past 460M) and `hi1`, `hi2` (X76's round K - 1 and round K, K
the read round: dose index K - 1 and K); panels F (forum72), H (heldout72_hpfix) and P (p72); unit seeds 180-239 =
600 deals x 2 games = 1,200 games a final a panel. The generative model and the deal design are X74's
`kakuna_power.py` (BOUNDARY-1's ASSUMED team model; the three LINEAGES persist: lineage i's four finals share an
offset a_i ~ N(0, sig_L^2), and each final adds its own u ~ N(0, sig_F^2)). The dose-response shapes:

* `linear`: r / 4 pp a round (r = pp per 80M of dose), from 440M on;
* `x74-then-flat`: X74's round 4 gained r / 4 pp and X76's dose adds NOTHING (lo1 = -r / 4, the other three arms
  level): the case in which late_U is not zero although the new dose is worthless (PREREG §8.6 limit 1).

Targets:
    late_U    (hi1 + hi2) - (lo1 + lo2)    THE DECIDING contrast, reported here in pp per 80M (psi x 2 / K)
    step_U    hi2 - lo2                    reported (it gates the nomination: must not be NEGATIVE)
Per cell: P(POSITIVE), the false rates at r = 0, coverage of the true value, the median half-width, and the label's
rates (P(DOSE-BELOW-BAR), P(nomination SUPERSEDE) with the probe passing).

Deterministic: `SeedSequence([20261212, part, scenario index, rate index, chunk])`. CPU only, from the repo root with
PYTHONPATH=src (the optional argument is the worker count; the output does not depend on it):
    python designs/research_state/measurements/x76_swap_dose_2026-12-12/kakuna_power.py 5 > kakuna_power.log
"""
import importlib.util
import math
import random
import sys
from multiprocessing import Pool
from pathlib import Path

import numpy as np

from main.b1.kakuna_rule import NEGATIVE, POSITIVE, classify, contrast

_spec = importlib.util.spec_from_file_location("x76_rule", Path(__file__).resolve().parent / "x76_rule.py")
x76_rule = importlib.util.module_from_spec(_spec)
_spec.loader.exec_module(x76_rule)

SEED = 20261212
LEVEL = 0.90
TEAMS, UNIT_SEEDS, DEALS = 72, range(180, 240), 10
BASE = 0.53
ARM_ORDER = x76_rule.ARM_ORDER
ARMS = {a: [f"{a}_{i}" for i in (1, 2, 3)] for a in ARM_ORDER}
PANELS = ("F", "H", "P")
THIRD = 1.0 / 3.0
U = {"F": THIRD, "H": THIRD, "P": THIRD}
MODEL_B1 = {"sd_our": 10.0, "sd_their": 9.0, "tau": 5.0}
MODEL_NO_TAU = {"sd_our": 10.0, "sd_their": 9.0, "tau": 0.0}
#: (sig_L, sig_F) in pp, X74's scenarios (its read saw no spread of its finals on U beyond game noise, so 0 / 0.5
#: is the central case)
SCENARIOS = ((0.0, 0.0), (0.0, 0.5), (0.5, 0.5), (0.0, 1.0), (0.0, 1.5))
RATES = (0.0, 0.5, 1.0, 1.25, 1.57, 2.0)    # r, pp per 80M of dose; 1.57 = X74's trend, 1.25 = this read's bar
REPS, CHUNK = 600, 100
LATE = {a: float(c) for a, c in x76_rule.LATE.items()}
STEP = {a: float(c) for a, c in x76_rule.STEP.items()}


def design(unit_seeds=UNIT_SEEDS):
    def draws(s):
        r = random.Random(s)
        return [r.choice(range(TEAMS)) for _ in range(DEALS)]

    a = np.array([t for s in unit_seeds for t in draws(s)])
    b = np.array([t for s in unit_seeds for t in draws(s + 1)])
    return a, b


A, B = design()
TWO = np.full(len(A), 2.0)


def levels(shape, rate, k):
    """The four arms' true levels (pp above lo2, the 460M finals) for a dose-response ``shape`` at ``rate``."""
    if shape == "linear":
        return [rate / 4.0 * x for x in (-1, 0, k - 1, k)]
    if shape == "x74-then-flat":
        return [-rate / 4.0, 0.0, 0.0, 0.0]
    raise ValueError(shape)


def experiment(rng, sig_l, sig_f, lev, m):
    lin = sig_l / 100 * rng.standard_normal(3)
    data = {r: {} for labs in ARMS.values() for r in labs}
    seed = {r: lin[i] + sig_f / 100 * rng.standard_normal() for labs in ARMS.values() for i, r in enumerate(labs)}
    for p in PANELS:
        our = m["sd_our"] / 100 * rng.standard_normal(TEAMS)
        their = m["sd_their"] / 100 * rng.standard_normal(TEAMS)
        for arm, shift in zip(ARM_ORDER, lev):
            inter = m["tau"] / 100 * rng.standard_normal(TEAMS)
            for r in ARMS[arm]:
                prob = BASE + shift / 100 + seed[r] + our[A] + their[B] + inter[A]
                data[r][p] = (A, B, TWO, rng.binomial(2, np.clip(prob, 0.02, 0.98)).astype(float))
    return data


def chunk(task):
    part_i, si, ri, ci, sig_l, sig_f, shape, rate, model, n, k = task
    rng = np.random.default_rng(np.random.SeedSequence([SEED, part_i, si, ri, ci]))
    lev = levels(shape, rate, k)
    truth = {"late": x76_rule.per_80m(x76_rule.late_psi(lev), k), "step_U": lev[3] - lev[1]}
    rows = []
    for _ in range(n):
        data = experiment(rng, sig_l, sig_f, lev, model)
        st = contrast(data, ARMS, LATE, U, LEVEL)
        lo, hi = 100 * st["lo"], 100 * st["hi"]
        cls = classify(lo, hi)["class"]
        s2 = contrast(data, ARMS, STEP, U, LEVEL)
        step = (classify(100 * s2["lo"], 100 * s2["hi"])["class"], 100 * s2["lo"], 100 * s2["hi"])
        out = {"late": (cls, x76_rule.per_80m(lo, k), x76_rule.per_80m(hi, k)), "step_U": step}
        v = x76_rule.kakuna_verdict(k, cls, lo, hi, step[0], "NOT-MORE-BY-BAR")
        for name, (c, a, b) in out.items():
            rows.append((name, c == POSITIVE, c == NEGATIVE, a <= truth[name] <= b, (b - a) / 2,
                         v["label"] == x76_rule.DOSE_BELOW_BAR, v["nomination"] == x76_rule.SUPERSEDE))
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
          f"interaction SD {model['tau']:g} pp; read round K = {k} (hi2 at {460 + 20 * k}M, the blocks {20 * k}M apart); "
          f"shape {shape}; {2 * len(A)} games a final a panel, level {LEVEL}; {REPS} experiments a cell (a rate's "
          f"Monte-Carlo SE at most {0.5 / math.sqrt(REPS):.3f})", flush=True)
    for name in ("late", "step_U"):
        for si, (sl, sf) in enumerate(scenarios):
            cs = []
            for ri in range(len(rates)):
                r = [x for x in out[(part_i, si, ri)] if x[0] == name]
                cs.append({"pos": np.mean([x[1] for x in r]), "neg": np.mean([x[2] for x in r]),
                           "cover": np.mean([x[3] for x in r]), "half": float(np.median([x[4] for x in r])),
                           "below": np.mean([x[5] for x in r]), "sup": np.mean([x[6] for x in r]),
                           "truth": truths[(part_i, si, ri)][name]})
            z = cs[0]
            unit = "pp per 80M" if name == "late" else "pp"
            line = (f"  {name:<6} lineage SD {sl:.1f} final SD {sf:.1f} pp | median half-width {z['half']:.2f} {unit} | "
                    f"coverage {min(c['cover'] for c in cs):.3f}-{max(c['cover'] for c in cs):.3f} | P(POSITIVE) at r "
                    + " ".join(f"{e:g}: {c['pos']:.2f}" for e, c in zip(rates, cs))
                    + " | P(NEGATIVE) at r " + " ".join(f"{e:g}: {c['neg']:.3f}" for e, c in zip(rates[:2], cs[:2])))
            if name == "late":
                line += (" | true late_U (pp per 80M) at r " + " ".join(f"{e:g}: {c['truth']:.2f}" for e, c in zip(rates, cs))
                         + " | P(DOSE-BELOW-BAR) at r " + " ".join(f"{e:g}: {c['below']:.2f}" for e, c in zip(rates, cs))
                         + " | P(nomination SUPERSEDE, the probe passing) at r "
                         + " ".join(f"{e:g}: {c['sup']:.2f}" for e, c in zip(rates, cs)))
            print(line, flush=True)


def main():
    a_use = np.bincount(A, minlength=TEAMS)
    print(f"design: unit seeds {UNIT_SEEDS.start}-{UNIT_SEEDS.stop - 1}, {len(A)} deals x 2 games = {2 * len(A)} games a "
          f"final a panel, panels {', '.join(PANELS)}; teams piloted {int((a_use > 0).sum())} of {TEAMS} (uses "
          f"{int(a_use[a_use > 0].min())}-{int(a_use.max())}); arms " + ", ".join(f"{k} x{len(v)}" for k, v in ARMS.items())
          + f"; seed {SEED}; r = the true dose rate in pp per 80M; bar {x76_rule.BAR_PP_PER_80M} pp per 80M", flush=True)
    with Pool(int(sys.argv[1]) if len(sys.argv) > 1 else 5) as pool:
        part(pool, 0, "1. BOUNDARY-1's ASSUMED team model, the chain at its cap", MODEL_B1, 8, SCENARIOS)
        part(pool, 1, "2. no team-by-arm interaction, the chain at its cap", MODEL_NO_TAU, 8, (SCENARIOS[1], SCENARIOS[3]))
        for i, k in enumerate((6, 4), start=2):
            part(pool, i, f"{i + 1}. BOUNDARY-1's ASSUMED team model, a chain whose read round is {k}", MODEL_B1, k,
                 (SCENARIOS[1], SCENARIOS[3]))
        for i, k in enumerate((8, 4), start=4):
            part(pool, i, f"{i + 1}. BOUNDARY-1's ASSUMED team model, X74's round 4 gained r / 4 pp and X76 adds NOTHING, "
                 f"read round {k}", MODEL_B1, k, (SCENARIOS[1],), shape="x74-then-flat", rates=(0.0, 1.57, 3.0))


if __name__ == "__main__":
    main()
