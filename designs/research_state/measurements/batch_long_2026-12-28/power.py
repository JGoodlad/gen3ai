"""BATCH-LONG (DRAFT §5): the gate's chance of seeing a true lead, at the pair spreads this line has banked. A record;
numpy only. The statistic is COOL's (``../cool_2026-12-22/cool_rule.py``): D = the mean of three paired leads,
interval D -/+ 1.645 sqrt(max(s^2 / 3, floor)), floor = 2 x 0.5^2 / 3 + 6 x 0.315^2 / 9; AHEAD = lower end above 0."""
import json
import math
from pathlib import Path

import numpy as np

M = Path(__file__).resolve().parent.parent
Z, SG = 1.6448536269514722, 0.315
FLOOR = 2 * 0.25 / 3 + 6 * SG ** 2 / 9
g1 = json.loads((M / "g1_refcal_2026-12-19/record/verdict.json").read_text())["h_pp"]
rows = lambda d: [v for k, v in sorted(g1.items()) if k.startswith(f"s{d}_")]
print(f"floor {FLOOR:.4f} pp^2, half-width {Z * math.sqrt(FLOOR):.2f} pp")
print("\nThe control line on G1's cross (seed 0): " + "; ".join(f"{d}M {np.mean(rows(d)):.2f}" for d in (440, 460, 600, 620)))
sd = {}
for name, a, b in (("X76 460M to 600M", 460, 600), ("X76 460M to 620M", 460, 620)):
    d = np.subtract(rows(b), rows(a))
    sd[name] = float(d.std(ddof=1))
    print(f"  {name}: paired changes {np.round(d, 2).tolist()}, mean {d.mean():+.2f}, SD {d.std(ddof=1):.2f}")
print("\nPaired leads of the four six-file reads on these lineages (game noise in them):")
for name, f in (("G3 SIXES", "g3_sixes_2026-12-20"), ("H1 OPP-T", "h1_opp_t_2026-12-21"), ("COOL", "cool_2026-12-22")):
    d = list(json.loads((M / f / "record/gate.json").read_text())["d_pp"].values())
    sd[name] = float(np.std(d, ddof=1))
    print(f"  {name}: {np.round(d, 2).tolist()}, SD {sd[name]:.2f}")
d = [0.54, 1.36, -0.33]                                   # AVG's three pairs, as its ledger entry prints them
sd["AVG"] = float(np.std(d, ddof=1))
print(f"  AVG: {d}, SD {sd['AVG']:.2f} (no training on either side)")
forks = [sd["G3 SIXES"], sd["H1 OPP-T"], sd["COOL"]]
pooled = math.sqrt(np.mean(np.square(forks)))
print(f"  the three fork reads pooled: SD {pooled:.2f} a pair (6 df); the floor stands for {math.sqrt(3 * FLOOR):.2f}")
rng = np.random.default_rng(20261228)
N = 200_000
print(f"\nP(AHEAD), {N} draws a cell, seed 20261228:\n  SD of a pair's lead | false AHEAD at 0 | +0.5 | +0.8 | +1.0 | +1.5 | +2.0 pp")
for name, s in (("COOL's own", sd["COOL"]), ("the fork reads pooled", pooled), ("the floor", math.sqrt(3 * FLOOR)),
                ("40M forks spread 1.4 x the floor (a guess)", 1.4 * math.sqrt(3 * FLOOR))):
    x = rng.normal(0, s, (N, 3))
    out = []
    for e in (0, 0.5, 0.8, 1.0, 1.5, 2.0):
        y = x + e
        out.append(float((y.mean(1) - Z * np.sqrt(np.maximum(y.var(1, ddof=1) / 3, FLOOR)) > 0).mean()))
    print(f"  {s:.2f} ({name}) | {out[0]:.3f} | " + " | ".join(f"{p:.2f}" for p in out[1:]))
