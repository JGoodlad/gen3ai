"""GROW-1 (DRAFT §5.4): what the two gates see. A record; numpy only: ``python power.py > power.log``.

Both gates read three paired leads d_N (a student minus its own teacher, or minus its own lineage's control), each the
mean over seven references and three panels of 500 mirrored pairs (COOL's cross).
Gate A: the POINT of D = mean(d_N) at or above -1.0 pp, looked at after 20M and, if it failed, once more after 40M.
Gate B: COOL's rule (``../cool_2026-12-22/cool_rule.py``): D - 1.645 sqrt(max(s^2 / 3, floor)) > 0.
The spread of d_N is a parameter: no student has been distilled here, so none of these spreads is a student's."""
import json
import math
from pathlib import Path

import numpy as np

M = Path(__file__).resolve().parent.parent
Z, SG = 1.6448536269514722, 0.315                 # one file's game noise on the cross (pp), COOL's gate.json
FLOOR = 2 * 0.25 / 3 + 6 * SG ** 2 / 9
N = 400_000
rng = np.random.default_rng(20261228)
fork = [np.std(list(json.loads((M / f / "record/gate.json").read_text())["d_pp"].values()), ddof=1)
        for f in ("g3_sixes_2026-12-20", "h1_opp_t_2026-12-21", "cool_2026-12-22")]
pooled = math.sqrt(np.mean(np.square(fork)))
SPREADS = ((pooled, "the three fork reads of this line, pooled (6 df)"), (math.sqrt(3 * FLOOR), "the floor COOL's rule assumes"),
           (1.5, "X73's three pairs read 1.54; a student less like its control: a guess"),
           (2.1, "two fresh seeds a pair, 1.5 pp each: a pessimistic guess"))


def ahead(x):
    return x.mean(1) - Z * np.sqrt(np.maximum(x.var(1, ddof=1) / 3, FLOOR)) > 0.005


print(f"game noise a file {SG} pp; floor {FLOOR:.4f} pp^2, half-width at the floor {Z * math.sqrt(FLOOR):.2f} pp; {N} draws a cell, seed 20261228")
print("\nGATE A, P(pass) by the student's TRUE lead over its teacher. 'one look' = at 20M; 'two' = failed at 20M, looked again at 40M,")
print("the true lead unchanged and the pairs' own spread shared by the two looks but for game noise (the false-pass worst case)")
eff_a = (0.0, -0.5, -1.0, -1.5, -2.0, -3.0)
print("  SD of a pair's lead | " + " | ".join(f"{e:+.1f} one / two" for e in eff_a))
for s, name in SPREADS:
    own = math.sqrt(max(s * s - 2 * SG * SG, 0.0))
    t = rng.normal(0, own, (N, 3))
    g = [rng.normal(0, math.sqrt(2) * SG, (N, 3)) for _ in range(2)]
    a, b = ((t + x).mean(1) for x in g)
    print(f"  {s:.2f} ({name}) | " + " | ".join(f"{(a + e >= -1).mean():.3f} / {((a + e >= -1) | (b + e >= -1)).mean():.3f}" for e in eff_a))
print("\nGATE B, P(AHEAD) by the student's TRUE lead over X76's file at equal GPU hours; 'false' = no lead at all")
eff_b = (0.0, 0.5, 1.0, 1.5, 2.0, 3.0)
print("  SD of a pair's lead | median half-width | false | " + " | ".join(f"{e:+.1f}" for e in eff_b[1:]))
for s, name in SPREADS:
    x = rng.normal(0, s, (N, 3))
    hw = np.median(Z * np.sqrt(np.maximum(x.var(1, ddof=1) / 3, FLOOR)))
    p = [ahead(x + e).mean() for e in eff_b]
    print(f"  {s:.2f} ({name}) | {hw:.2f} | {p[0]:.3f} | " + " | ".join(f"{q:.2f}" for q in p[1:]))
print("\nThe upper end of a NOT-AHEAD: what lead a null leaves standing, median and 90th percentile, when the truth is no lead")
for s, name in SPREADS:
    x = rng.normal(0, s, (N, 3))
    x = x[~ahead(x)]
    up = x.mean(1) + Z * np.sqrt(np.maximum(x.var(1, ddof=1) / 3, FLOOR))
    print(f"  {s:.2f} | {np.median(up):+.2f} | {np.quantile(up, 0.9):+.2f}")
print("\nTHE FIRST-LINEAGE LOOKS, which can only STOP: P(stop) when lineage 1's lead reads at or under the bar, by the true lead")
eff_f = (0.0, -1.0, -2.0, -3.0, -5.0, -8.0)
print("  SD of a pair's lead | bar | " + " | ".join(f"{e:+.0f}" for e in eff_f))
for s, _ in SPREADS:
    x = rng.normal(0, s, N)
    for stage, bar in (("A", -4.0), ("B", -3.0)):
        print(f"  {s:.2f} | {stage}: {bar:+.0f} | " + " | ".join(f"{(x + e <= bar).mean():.3f}" for e in eff_f))
print("\nThe control's own slope on the cross (X76, 460M to 620M, G1's rows): +0.41 pp for 160M steps, so a control file 10M off moves D by about 0.03 pp")
