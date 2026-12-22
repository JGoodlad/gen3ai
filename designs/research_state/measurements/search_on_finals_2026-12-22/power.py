"""The power, staged-design and cost tables of reviews/search_on_finals_2026-12-22.md (normal approximation; frozen record).

Inputs, all banked: S'-HONEST's realised bootstrap SE 0.80 pp at 5,097 pairs and its discordance d = 0.350 (its README);
6.64 whole-unit CPU-min a searched game and 0.60 a raw one-game unit, 25.8 CPU-h for the 600-decision identity re-score
(its README and PREREG section 11); 13 CPU-h a wall hour for the whole box at K = 14 and 5 on the agent cores at K = 6
(the searched-cost draft, section 6). `f` scales the searched game for the finals' longer games (a GUESS, 1.0 to 1.25).
"""
import random
from math import erf, sqrt

Phi = lambda x: 0.5 * (1 + erf(x / sqrt(2)))  # noqa: E731
SE0, N0, D = 0.80, 5097, 0.350
GAINS = (0.5, 1.0, 1.5, 2.0, 2.5)

print("deals | seeds a file | SE realised / conservative | MDE 95 % / 90 % (conservative) | P(GO) at +0.5 +1.0 +1.5 +2.0 +2.5 "
      "(conservative; realised) | P(NULL at the +2.0 margin | 0) | GO iff the point >=, NULL iff <=")
for n in (2700, 5400, 7200, 9000, 10800):
    sr, sc = SE0 * sqrt(N0 / n), 100 * sqrt(D / n)
    print(n, n // 180, "%.2f / %.2f" % (sr, sc), "%.2f / %.2f" % (2.80 * sc, 2.49 * sc),
          " ".join("%.2f" % Phi(g / sc - 1.96) for g in GAINS), ";", " ".join("%.2f" % Phi(g / sr - 1.96) for g in GAINS),
          "| %.2f" % Phi((2.0 - 1.96 * sc) / sc), "| %.2f %.2f" % (1.96 * sc, 2.0 - 1.96 * sc))


def staged(gain, n1, n2, bar, reps=200_000, seed=20261222):
    """Stage 1 of n1 deals; STOP-FUTILE iff its point < bar; else play on to n2 and decide GO iff LB95 > 0 on all n2."""
    rng = random.Random(seed)
    s1, s2, sc = 100 * sqrt(D / n1), 100 * sqrt(D / (n2 - n1)), 100 * sqrt(D / n2)
    go = stop = deals = 0
    for _ in range(reps):
        g1 = rng.gauss(gain, s1)
        if g1 < bar:
            stop += 1
            deals += n1
            continue
        g = (n1 * g1 + (n2 - n1) * rng.gauss(gain, s2)) / n2
        go += g - 1.96 * sc > 0
        deals += n2
    return go / reps, stop / reps, deals / reps


for n1, n2, bar in ((2700, 9000, 0.5), (2700, 9000, 0.0), (2700, 7200, 0.5), (2700, 5400, 0.5)):
    print("staged: stage 1 %d deals, total %d, futility bar %+.1f pp:" % (n1, n2, bar),
          " ".join("true %+.1f: P(GO) %.2f, P(stop at stage 1) %.2f, mean deals %.0f;" % ((g,) + staged(g, n1, n2, bar))
                   for g in (0.0, 0.5, 1.0, 1.5, 2.0)))

for n in (2700, 5400, 7200, 9000, 10800):
    for f in (1.0, 1.10, 1.25):
        cpu = n * (6.64 * f + 0.60) / 60 + 25.8
        print("cost:", n, "deals, f = %.2f:" % f, "%.0f CPU-h;" % cpu, "whole box %.0f h (%.1f d);" % (cpu / 13, cpu / 13 / 24),
              "agent cores %.0f h (%.1f d)" % (cpu / 5, cpu / 5 / 24))


def under_guess(mean=1.0, sd=1.0, n1=2700, n2=9000, bar=0.5, reps=400_000, seed=20261223):
    """The staged design's outcomes averaged over the review's GUESS for the gain (+1.0 pp, 80 % range -0.3 to +2.3,
    read as a normal with sd 1.0): P(stop at stage 1), P(GO), P(NULL at +2.0), P(STOP at n2)."""
    rng = random.Random(seed)
    s1, s2, sc = 100 * sqrt(D / n1), 100 * sqrt(D / (n2 - n1)), 100 * sqrt(D / n2)
    stop = go = null = 0
    for _ in range(reps):
        g = rng.gauss(mean, sd)
        g1 = rng.gauss(g, s1)
        if g1 < bar:
            stop += 1
            continue
        est = (n1 * g1 + (n2 - n1) * rng.gauss(g, s2)) / n2
        go += est - 1.96 * sc > 0
        null += (not est - 1.96 * sc > 0) and est + 1.96 * sc < 2.0
    return stop / reps, go / reps, null / reps, 1 - (stop + go + null) / reps


print("under the GUESS (gain ~ normal(+1.0, 1.0)), stage 1 2700 / total 9000 / bar +0.5: P(stop at stage 1) %.2f, P(GO) %.2f, "
      "P(NULL) %.2f, P(STOP at 9000) %.2f" % under_guess())
