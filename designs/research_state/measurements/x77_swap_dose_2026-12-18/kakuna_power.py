"""Power of X77's Kakuna read (PREREG §8), computed BEFORE any game of it, THROUGH THE RULE'S OWN CODE
(`main.b1.kakuna_rule.contrast` / `classify`) and this registration's own label (`x77_rule.kakuna_verdict`). A
simulation: no game is played and none is read. X76's `kakuna_power.py` with X77's arms, deals and seed, and three
COMPARISON parts that back the registered choices and are not themselves registered.

The design, as registered (`read_spec_kakuna.json`): four arms of three finals each: `lo1`, `lo2` (X76's round-7 and
round-8 finals: dose index -1 and 0, in rounds of 20M past 620M) and `hi1`, `hi2` (X77's round K - 1 and round K, K
the read round: dose index K - 1 and K); panels F (forum72), H (heldout72_hpfix) and P (p72); unit seeds 240-299 =
600 deals x 2 games = 1,200 games a final a panel. The generative model and the deal design are X74's and X76's
(BOUNDARY-1's ASSUMED team model; the three LINEAGES persist: lineage i's four finals share an offset
a_i ~ N(0, sig_L^2), and each final adds its own u ~ N(0, sig_F^2)). The dose-response shapes:

* `linear`: r / 4 pp a round (r = pp per 80M of dose), from 600M on;
* `x76-then-flat`: X76's round 8 gained r / 4 pp and X77's dose adds NOTHING (lo1 = -r / 4, the other three arms
  level): the case in which late_U is not zero although the new dose is worthless (PREREG §8.6 limit 1).

Targets:
    late_U    (hi1 + hi2) - (lo1 + lo2)    THE DECIDING contrast, reported here in pp per 80M (psi x 2 / K)
    step_U    hi2 - lo2                    reported (it gates the nomination: must not be NEGATIVE)
Per cell: P(POSITIVE), the false rates at r = 0, coverage of the true value, the median half-width, and the label's
rates (P(DOSE-BELOW-BAR), P(nomination SUPERSEDE) with the probe passing).

The COMPARISON parts (PREREG §3.1, §8.4), each through the same code:
* a cap of 10 or 12 rounds (K = 10, 12): `x77_rule.MAX_ROUNDS` is raised IN THE WORKER for that part only, so the
  unit conversion and the label are the registered functions at a read round the registration does not have;
* twice the games (unit seeds 240-359, 2,400 games a final a panel) at K = 8 and K = 6.

Deterministic: `SeedSequence([20261218, part, scenario index, rate index, chunk])`. CPU only, from the repo root with
PYTHONPATH=src. The first optional argument is the worker count and the second a comma-separated list of parts
(0..9; default all): the output of a part depends on neither, so the log may be produced in pieces that each fit
the box's short lane (rule 5b) and concatenated in part order, which is how `kakuna_power.log` was written:
    python designs/research_state/measurements/x77_swap_dose_2026-12-18/kakuna_power.py 3 > kakuna_power.log
"""
import importlib.util
import math
import random
import sys
from multiprocessing import Pool
from pathlib import Path

import numpy as np

from main.b1.kakuna_rule import NEGATIVE, POSITIVE, classify, contrast

_spec = importlib.util.spec_from_file_location("x77_rule", Path(__file__).resolve().parent / "x77_rule.py")
x77_rule = importlib.util.module_from_spec(_spec)
_spec.loader.exec_module(x77_rule)

SEED = 20261218
LEVEL = 0.90
TEAMS, DEALS = 72, 10
REGISTERED_SEEDS, DOUBLE_SEEDS = (240, 300), (240, 360)
REGISTERED_CAP = x77_rule.MAX_ROUNDS
BASE = 0.53
ARM_ORDER = x77_rule.ARM_ORDER
ARMS = {a: [f"{a}_{i}" for i in (1, 2, 3)] for a in ARM_ORDER}
PANELS = ("F", "H", "P")
THIRD = 1.0 / 3.0
U = {"F": THIRD, "H": THIRD, "P": THIRD}
MODEL_B1 = {"sd_our": 10.0, "sd_their": 9.0, "tau": 5.0}
MODEL_NO_TAU = {"sd_our": 10.0, "sd_their": 9.0, "tau": 0.0}
#: (sig_L, sig_F) in pp, X74's and X76's scenarios. In X74's read the three finals of an arm spread on U with an SD of
#: 0.62 to 0.96 pp in five arms and 1.42 pp in its 460M arm, where game noise alone is 0.83 pp: PREREG §8.4.
SCENARIOS = ((0.0, 0.0), (0.0, 0.5), (0.5, 0.5), (0.0, 1.0), (0.0, 1.5))
RATES = (0.0, 0.5, 0.75, 1.0, 1.25, 1.57, 2.0)    # r, pp per 80M of dose; 1.57 = X74's trend, 1.25 = this read's bar
REPS, CHUNK = 600, 100
LATE = {a: float(c) for a, c in x77_rule.LATE.items()}
STEP = {a: float(c) for a, c in x77_rule.STEP.items()}
_DESIGNS = {}


def design(seeds):
    """The deals of a unit-seed range: (our team, their team, the weight 2) per deal, as X74's and X76's scripts."""
    if seeds not in _DESIGNS:
        def draws(s):
            r = random.Random(s)
            return [r.choice(range(TEAMS)) for _ in range(DEALS)]

        a = np.array([t for s in range(*seeds) for t in draws(s)])
        b = np.array([t for s in range(*seeds) for t in draws(s + 1)])
        _DESIGNS[seeds] = (a, b, np.full(len(a), 2.0))
    return _DESIGNS[seeds]


def levels(shape, rate, k):
    """The four arms' true levels (pp above lo2, the 620M finals) for a dose-response ``shape`` at ``rate``."""
    if shape == "linear":
        return [rate / 4.0 * x for x in (-1, 0, k - 1, k)]
    if shape == "x76-then-flat":
        return [-rate / 4.0, 0.0, 0.0, 0.0]
    raise ValueError(shape)


def experiment(rng, sig_l, sig_f, lev, m, seeds):
    a, b, two = design(seeds)
    lin = sig_l / 100 * rng.standard_normal(3)
    data = {r: {} for labs in ARMS.values() for r in labs}
    seed = {r: lin[i] + sig_f / 100 * rng.standard_normal() for labs in ARMS.values() for i, r in enumerate(labs)}
    for p in PANELS:
        our = m["sd_our"] / 100 * rng.standard_normal(TEAMS)
        their = m["sd_their"] / 100 * rng.standard_normal(TEAMS)
        for arm, shift in zip(ARM_ORDER, lev):
            inter = m["tau"] / 100 * rng.standard_normal(TEAMS)
            for r in ARMS[arm]:
                prob = BASE + shift / 100 + seed[r] + our[a] + their[b] + inter[a]
                data[r][p] = (a, b, two, rng.binomial(2, np.clip(prob, 0.02, 0.98)).astype(float))
    return data


def chunk(task):
    part_i, si, ri, ci, sig_l, sig_f, shape, rate, model, n, k, cap, seeds = task
    x77_rule.MAX_ROUNDS = cap                     # the registered cap, or a COMPARISON part's (this worker, this chunk)
    rng = np.random.default_rng(np.random.SeedSequence([SEED, part_i, si, ri, ci]))
    lev = levels(shape, rate, k)
    truth = {"late": x77_rule.per_80m(x77_rule.late_psi(lev), k), "step_U": lev[3] - lev[1]}
    rows = []
    for _ in range(n):
        data = experiment(rng, sig_l, sig_f, lev, model, seeds)
        st = contrast(data, ARMS, LATE, U, LEVEL)
        lo, hi = 100 * st["lo"], 100 * st["hi"]
        cls = classify(lo, hi)["class"]
        s2 = contrast(data, ARMS, STEP, U, LEVEL)
        step = (classify(100 * s2["lo"], 100 * s2["hi"])["class"], 100 * s2["lo"], 100 * s2["hi"])
        out = {"late": (cls, x77_rule.per_80m(lo, k), x77_rule.per_80m(hi, k)), "step_U": step}
        v = x77_rule.kakuna_verdict(k, cls, lo, hi, step[0], "NOT-MORE-BY-BAR")
        for name, (c, a, b) in out.items():
            rows.append((name, c == POSITIVE, c == NEGATIVE, a <= truth[name] <= b, (b - a) / 2,
                         v["label"] == x77_rule.DOSE_BELOW_BAR, v["nomination"] == x77_rule.SUPERSEDE))
    x77_rule.MAX_ROUNDS = REGISTERED_CAP
    return (part_i, si, ri), rows, truth


def part(pool, part_i, title, model, k, scenarios, shape="linear", rates=RATES, cap=REGISTERED_CAP,
         seeds=REGISTERED_SEEDS):
    todo = [(part_i, si, ri, ci, sl, sf, shape, rate, model, min(CHUNK, REPS - ci * CHUNK), k, cap, seeds)
            for si, (sl, sf) in enumerate(scenarios) for ri, rate in enumerate(rates)
            for ci in range(math.ceil(REPS / CHUNK))]
    out, truths = {}, {}
    for key, rows, truth in pool.imap_unordered(chunk, todo):
        out.setdefault(key, []).extend(rows)
        truths[key] = truth
    games = 2 * len(design(seeds)[0])
    note = "" if (cap, seeds) == (REGISTERED_CAP, REGISTERED_SEEDS) else " [COMPARISON, NOT REGISTERED]"
    print(f"\n{title}{note}: our-team SD {model['sd_our']:g} pp, their-team SD {model['sd_their']:g} pp, team-by-arm "
          f"interaction SD {model['tau']:g} pp; read round K = {k} (hi2 at {620 + 20 * k}M, the blocks {20 * k}M apart); "
          f"shape {shape}; {games} games a final a panel, level {LEVEL}; {REPS} experiments a cell (a rate's "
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
    two = (SCENARIOS[1], SCENARIOS[3])
    parts = {0: dict(title="1. BOUNDARY-1's ASSUMED team model, the chain at its cap", model=MODEL_B1, k=8,
                     scenarios=SCENARIOS),
             1: dict(title="2. no team-by-arm interaction, the chain at its cap", model=MODEL_NO_TAU, k=8, scenarios=two)}
    for i, k in enumerate((6, 4), start=2):
        parts[i] = dict(title=f"{i + 1}. BOUNDARY-1's ASSUMED team model, a chain whose read round is {k}",
                        model=MODEL_B1, k=k, scenarios=two)
    for i, k in enumerate((8, 4), start=4):
        parts[i] = dict(title=f"{i + 1}. BOUNDARY-1's ASSUMED team model, X76's round 8 gained r / 4 pp and X77 adds "
                              f"NOTHING, read round {k}", model=MODEL_B1, k=k, scenarios=(SCENARIOS[1],),
                        shape="x76-then-flat", rates=(0.0, 1.57, 3.0))
    for i, k in enumerate((10, 12), start=6):
        parts[i] = dict(title=f"{i + 1}. BOUNDARY-1's ASSUMED team model, a cap of {k} rounds, read at its cap",
                        model=MODEL_B1, k=k, scenarios=two, cap=k)
    for i, k in enumerate((8, 6), start=8):
        parts[i] = dict(title=f"{i + 1}. BOUNDARY-1's ASSUMED team model, TWICE the games, read round {k}",
                        model=MODEL_B1, k=k, scenarios=two, seeds=DOUBLE_SEEDS)
    chosen = sorted(int(x) for x in sys.argv[2].split(",")) if len(sys.argv) > 2 else sorted(parts)
    if 0 in chosen:
        a = design(REGISTERED_SEEDS)[0]
        a_use = np.bincount(a, minlength=TEAMS)
        print(f"design: unit seeds {REGISTERED_SEEDS[0]}-{REGISTERED_SEEDS[1] - 1}, {len(a)} deals x 2 games = "
              f"{2 * len(a)} games a final a panel, panels {', '.join(PANELS)}; teams piloted {int((a_use > 0).sum())} of "
              f"{TEAMS} (uses {int(a_use[a_use > 0].min())}-{int(a_use.max())}); arms "
              + ", ".join(f"{k} x{len(v)}" for k, v in ARMS.items())
              + f"; seed {SEED}; r = the true dose rate in pp per 80M; bar {x77_rule.BAR_PP_PER_80M} pp per 80M; the "
              f"registered cap is {REGISTERED_CAP} rounds", flush=True)
    with Pool(int(sys.argv[1]) if len(sys.argv) > 1 else 3) as pool:
        for i in chosen:
            kw = dict(parts[i])
            part(pool, i, kw.pop("title"), kw.pop("model"), kw.pop("k"), kw.pop("scenarios"), **kw)


if __name__ == "__main__":
    main()
