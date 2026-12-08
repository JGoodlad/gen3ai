"""Power of X75's Kakuna read (PREREG §8), computed BEFORE any game of it, THROUGH THE RULE'S OWN CODE
(`main.b1.kakuna_rule.contrast` / `classify`) and this registration's own label (`x75_rule.kakuna_verdict`). A
simulation: no game is played and none is read. X74's `kakuna_power.py`, with X75's arms and trend.

The design, as registered (`read_spec_kakuna_L<L>.json`): dose arms of three files each at 200M, 250M, 300M (banked) and
350M, 400M (the leg-end finals of X75's FORKS), one file per from-scratch lineage, plus `nom` (three files of ANOTHER
lineage family, the nominated swap finals); panels F, H, P; unit seeds 120-179 = 600 deals x 2 games = 1,200 games a file a panel.
BOUNDARY-1's ASSUMED team model (our-team SD 10 pp, their-team SD 9 pp, team-by-arm interaction 5 pp) and the same
with no interaction. The three RUNS persist across the dose arms: run i's files share an offset a_i ~ N(0, sig_L^2)
and each file adds u ~ N(0, sig_F^2); `nom`'s three files draw their own offsets and file terms.

Shapes: `linear`, r / 2 pp a dose index (r = pp per 100M); `banked-then-flat`, r / 2 pp a dose index up to 300M and
NOTHING after (the case the trend cannot tell from a dose that still pays: PREREG §8.6 limit 1).

Targets: trend_L<L> (DECIDING, in pp per 100M); step (the end arm - d300) and lead (the end arm - nom), reported.
Part 6 is a comparison and NOT the registered design: half the deals (unit seeds 120-149).

Parts 7 and 8 are the two ways the three lineages can differ that do NOT cancel in the trend (PREREG §8.6 limits 3
and 4); "coverage" there is of the MEAN slope r, which is what a sentence about the recipe would need:
* part 7, a RUN-SPECIFIC DOSE SLOPE: lineage i's files carry b_i * (dose - 300M) with b_i ~ N(0, sig_b^2) pp per 100M
  (the reviewer's `random_slope.py`, 2026-12-07, folded in);
* part 8, a FORK OFFSET: lineage i's two post-fork files (d350, d400) share k_i ~ N(0, sig_k^2) pp, the luck of the
  one fork X75 cuts at 300M (X73 measured forks of these parents spreading with an SD of 1.54 pp in-house).

Deterministic: `SeedSequence([20261207, part, scenario index, rate index, chunk])`. CPU only, from the repo root with
PYTHONPATH=src (the optional argument is the worker count; the output does not depend on it):
    python designs/research_state/measurements/x75_b1_dose_2026-12-07/kakuna_power.py 5 > kakuna_power.log
"""
import importlib.util
import math
import random
import sys
from multiprocessing import Pool
from pathlib import Path

import numpy as np

from main.b1.kakuna_rule import NEGATIVE, POSITIVE, classify, contrast

_spec = importlib.util.spec_from_file_location("x75_rule", Path(__file__).resolve().parent / "x75_rule.py")
x75_rule = importlib.util.module_from_spec(_spec)
_spec.loader.exec_module(x75_rule)

SEED = 20261207
LEVEL = 0.90
TEAMS, UNIT_SEEDS, DEALS = 72, range(120, 180), 10
BASE = 0.50
DOSE_ARMS = x75_rule.ARM_ORDER
ARM_ORDER = DOSE_ARMS + ("nom",)
ARMS = {a: [f"{a}_{i}" for i in (1, 2, 3)] for a in ARM_ORDER}
PANELS = ("F", "H", "P")
THIRD = 1.0 / 3.0
U = {"F": THIRD, "H": THIRD, "P": THIRD}
MODEL_B1 = {"sd_our": 10.0, "sd_their": 9.0, "tau": 5.0}
MODEL_NO_TAU = {"sd_our": 10.0, "sd_their": 9.0, "tau": 0.0}
#: (sig_L, sig_F) in pp. BOUNDARY-1's candidate read saw the three runs' scores on U spread with an SD of 1.08 pp at
#: 2,160 games a file, whose game noise alone is 1.08 pp: no real spread is visible. Independent from-scratch runs
#: may still differ persistently, so 1 / 0.5 is the central case and 2 / 1 the wide one.
SCENARIOS = ((0.0, 0.0), (1.0, 0.5), (1.0, 1.0), (2.0, 1.0), (1.0, 1.5))
RATES = (0.0, 0.6, 1.2, 2.0, 3.0)           # r, pp per 100M of dose; 1.2 = the bar
REPS, CHUNK = 600, 100
HALF_PART = 5                               # the part that plays half the deals (a comparison, not the design)


def design(unit_seeds=UNIT_SEEDS):
    def draws(s):
        r = random.Random(s)
        return [r.choice(range(TEAMS)) for _ in range(DEALS)]

    a = np.array([t for s in unit_seeds for t in draws(s)])
    b = np.array([t for s in unit_seeds for t in draws(s + 1)])
    return a, b


A, B = design()
TWO = np.full(len(A), 2.0)
AH, BH = design(range(120, 150))
TWOH = np.full(len(AH), 2.0)


def levels(shape, rate):
    """The five dose arms' true levels (pp above d200) at ``rate`` pp per 100M, then nom's (level with d300)."""
    xs = (0, 1, 2, 3, 4)
    if shape == "linear":
        lev = [rate / 2.0 * x for x in xs]
    elif shape == "banked-then-flat":
        lev = [rate / 2.0 * min(x, 2) for x in xs]
    else:
        raise ValueError(shape)
    return lev + [lev[2]]


def experiment(rng, sig_l, sig_f, lev, m, deals=None, sig_b=0.0, sig_k=0.0):
    a_, b_, two_ = deals if deals is not None else (A, B, TWO)
    lin = sig_l / 100 * rng.standard_normal(3)
    lin_nom = sig_l / 100 * rng.standard_normal(3)
    slope = sig_b / 100 * rng.standard_normal(3)          # pp per 100M = per 2 dose indices, centred on 300M
    fork = sig_k / 100 * rng.standard_normal(3)           # the fork's own offset, on the two post-fork arms
    xs = {a: i for i, a in enumerate(DOSE_ARMS)}
    data = {r: {} for labs in ARMS.values() for r in labs}
    seed = {r: (lin_nom if arm == "nom" else lin)[i] + sig_f / 100 * rng.standard_normal()
               + (0.0 if arm == "nom" else slope[i] * (xs[arm] - 2) / 2.0 + (fork[i] if xs[arm] >= 3 else 0.0))
            for arm, labs in ARMS.items() for i, r in enumerate(labs)}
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
    part_i, si, ri, ci, sig_l, sig_f, shape, rate, model, n, L, sig_b, sig_k = task
    deals = (AH, BH, TWOH) if part_i == HALF_PART else None
    rng = np.random.default_rng(np.random.SeedSequence([SEED, part_i, si, ri, ci]))
    lev = levels(shape, rate)
    t = x75_rule.TREND[L]
    used = DOSE_ARMS[:len(t["x"])]
    arms = {a: ARMS[a] for a in used + ("nom",)}
    trend = {a: float(c) for a, c in t["arms"].items()}
    end = used[-1]
    ei = DOSE_ARMS.index(end)
    truth = {"trend": x75_rule.per_100m(x75_rule.trend_psi(lev[:5], L), L), "step": lev[ei] - lev[2],
             "lead": lev[ei] - lev[5]}
    rows = []
    for _ in range(n):
        data = experiment(rng, sig_l, sig_f, lev, model, deals, sig_b, sig_k)
        st = contrast(data, arms, trend, U, LEVEL)
        lo, hi = 100 * st["lo"], 100 * st["hi"]
        cls = classify(lo, hi)["class"]
        out = {"trend": (cls, x75_rule.per_100m(lo, L), x75_rule.per_100m(hi, L))}
        pairs = [("lead", {end: 1.0, "nom": -1.0})] + ([("step", {end: 1.0, "d300": -1.0})] if end != "d300" else [])
        for name, coef in pairs:
            s2 = contrast(data, arms, coef, U, LEVEL)
            out[name] = (classify(100 * s2["lo"], 100 * s2["hi"])["class"], 100 * s2["lo"], 100 * s2["hi"])
        v = x75_rule.kakuna_verdict(L, cls, lo, hi)
        for name, (c, a, b) in out.items():
            rows.append((name, c == POSITIVE, c == NEGATIVE, a <= truth[name] <= b, (b - a) / 2,
                         v["label"] == x75_rule.DOSE_BELOW_BAR))
    return (part_i, si, ri), rows, truth


def part(pool, part_i, title, model, L, scenarios, shape="linear", rates=RATES):
    scenarios = [tuple(sc) + (0.0,) * (4 - len(sc)) for sc in scenarios]      # (run SD, file SD, run-slope SD, fork SD)
    todo = [(part_i, si, ri, ci, sl, sf, shape, rate, model, min(CHUNK, REPS - ci * CHUNK), L, sb, sk)
            for si, (sl, sf, sb, sk) in enumerate(scenarios) for ri, rate in enumerate(rates)
            for ci in range(math.ceil(REPS / CHUNK))]
    out, truths = {}, {}
    for key, rows, truth in pool.imap_unordered(chunk, todo):
        out.setdefault(key, []).extend(rows)
        truths[key] = truth
    games = 2 * len(AH if part_i == HALF_PART else A)
    print(f"\n{title}: our-team SD {model['sd_our']:g} pp, their-team SD {model['sd_their']:g} pp, team-by-arm "
          f"interaction SD {model['tau']:g} pp; read round L = {L} (dose arms 200M..{300 + 50 * L}M); shape {shape}; "
          f"{games} games a file a panel, level {LEVEL}; {REPS} experiments a cell (a rate's Monte-Carlo SE at most "
          f"{0.5 / math.sqrt(REPS):.3f})")
    names = ("trend", "step", "lead") if L > 0 else ("trend", "lead")
    for name in names:
        for si, (sl, sf, sb, sk) in enumerate(scenarios):
            cs = []
            for ri in range(len(rates)):
                r = [x for x in out[(part_i, si, ri)] if x[0] == name]
                cs.append({"pos": np.mean([x[1] for x in r]), "neg": np.mean([x[2] for x in r]),
                           "cover": np.mean([x[3] for x in r]), "half": float(np.median([x[4] for x in r])),
                           "below": np.mean([x[5] for x in r]), "truth": truths[(part_i, si, ri)][name]})
            z = cs[0]
            unit = "pp per 100M" if name == "trend" else "pp"
            extra = (f" run-SLOPE SD {sb:.1f} pp per 100M" if sb else "") + (f" FORK SD {sk:.1f} pp" if sk else "")
            line = (f"  {name:<5} run SD {sl:.1f} file SD {sf:.1f} pp{extra} | median half-width {z['half']:.2f} {unit} | "
                    f"coverage {min(c['cover'] for c in cs):.3f}-{max(c['cover'] for c in cs):.3f} | P(POSITIVE) at r "
                    + " ".join(f"{e:g}: {c['pos']:.2f}" for e, c in zip(rates, cs))
                    + " | P(NEGATIVE) at r " + " ".join(f"{e:g}: {c['neg']:.3f}" for e, c in zip(rates[:2], cs[:2]))
                    + " | truth at r " + " ".join(f"{e:g}: {c['truth']:.2f}" for e, c in zip(rates, cs)))
            if name == "trend":
                line += " | P(DOSE-BELOW-BAR) at r " + " ".join(f"{e:g}: {c['below']:.2f}" for e, c in zip(rates, cs))
            print(line)


def main():
    a_use = np.bincount(A, minlength=TEAMS)
    print(f"design: unit seeds {UNIT_SEEDS.start}-{UNIT_SEEDS.stop - 1}, {len(A)} deals x 2 games = {2 * len(A)} games a "
          f"file a panel, panels {', '.join(PANELS)}; teams piloted {int((a_use > 0).sum())} of {TEAMS} (uses "
          f"{int(a_use[a_use > 0].min())}-{int(a_use.max())}); arms " + ", ".join(f"{k} x{len(v)}" for k, v in ARMS.items())
          + f"; seed {SEED}; r = the true dose rate in pp per 100M; bar {x75_rule.BAR_PP_PER_100M} pp per 100M")
    with Pool(int(sys.argv[1]) if len(sys.argv) > 1 else 5) as pool:
        part(pool, 0, "1. BOUNDARY-1's ASSUMED team model", MODEL_B1, 2, SCENARIOS)
        part(pool, 1, "2. no team-by-arm interaction", MODEL_NO_TAU, 2, (SCENARIOS[1], SCENARIOS[3]))
        part(pool, 2, "3. BOUNDARY-1's ASSUMED team model, a chain whose read round is 1", MODEL_B1, 1, (SCENARIOS[1],))
        part(pool, 3, "4. BOUNDARY-1's ASSUMED team model, read round 0 (the banked nodes alone)", MODEL_B1, 0,
             (SCENARIOS[1],))
        part(pool, 4, "5. BOUNDARY-1's ASSUMED team model, the banked dose gains and X75's legs add NOTHING", MODEL_B1, 2,
             (SCENARIOS[1],), shape="banked-then-flat", rates=(0.0, 1.2, 2.4, 4.0))
        part(pool, HALF_PART, "6. COMPARISON, NOT REGISTERED: half the deals (unit seeds 120-149), BOUNDARY-1's ASSUMED "
             "team model", MODEL_B1, 2, (SCENARIOS[1],), rates=(0.0, 1.2, 2.0, 3.0))
        part(pool, 6, "7. BOUNDARY-1's ASSUMED team model, each lineage with its OWN dose slope (coverage is of the "
             "MEAN slope r)", MODEL_B1, 2, ((1.0, 0.5, 0.5), (1.0, 0.5, 1.0), (1.0, 0.5, 1.5)), rates=(0.0, 1.2, 2.0))
        part(pool, 7, "8. BOUNDARY-1's ASSUMED team model, each lineage's FORK with its own offset on d350 and d400 "
             "(coverage is of the MEAN slope r)", MODEL_B1, 2, ((1.0, 0.5, 0.0, 0.5), (1.0, 0.5, 0.0, 1.0),
                                                               (1.0, 0.5, 0.0, 1.5)), rates=(0.0, 1.2, 2.0))


if __name__ == "__main__":
    if len(sys.argv) > 2 and sys.argv[2] == "smoke":
        REPS, CHUNK = 20, 10
    main()
