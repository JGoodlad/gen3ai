"""WIDE-1's reach on its primary: three forks minus three controls against Kakuna on wide72, 3,600 games a file.

DRAFT material: it registers nothing. No game is played; it reads the unit rows of three RECORDED reads (WIDE-A's leg ii,
stage 1; X74's and X76's), never leg ii-b's or any blind state. The estimators are WIDE-A's own (`wide_rule.py`): the files-fixed variance of a
contrast on common deals, clustered on teams, the wider of the two schemes.

    PYTHONPATH=src python designs/research_state/measurements/wide1_2026-12-29/power.py > .../power.log
"""
from __future__ import annotations

import importlib.util
import math
from pathlib import Path
from statistics import NormalDist

import numpy as np

HERE = Path(__file__).resolve().parent
_spec = importlib.util.spec_from_file_location("wide_rule", HERE.parent / "wide_reads_2026-12-25" / "wide_rule.py")
assert _spec is not None and _spec.loader is not None
wr = importlib.util.module_from_spec(_spec)
_spec.loader.exec_module(wr)

SEED, SPLITS, Z90, TRUTHS = 20261229, 120, 1.645, (0, 1, 2, 3, 4)
LEG_II = wr.ARCHIVE / "wide_reads_2026-12-25" / "lever" / "state" / "cells.json"
TARGETS = (1200, 1800, 2400, 3600)


def three_v_three(deals, labels, panel, seeds, rng):
    """Mean files-fixed variance (pp^2) of three files against three, over seeded splits, by window size."""
    out = {}
    for games in (300, 600, 1200):
        if games > 20 * len(seeds):
            continue
        got = []
        for win in wr.windows(seeds, games):
            data = wr.window_data(deals, labels, [panel], win)
            for _ in range(SPLITS):
                pick = rng.permutation(len(labels))[:6]
                w = {**{labels[i]: 1 / 3 for i in pick[:3]}, **{labels[i]: -1 / 3 for i in pick[3:]}}
                ff = wr.fixed(data, w, {panel: 1.0})
                got.append(1e4 * ff["schemes"][ff["deciding"]]["v_t"])
        out[games] = sum(got) / len(got)
    return out


def fit(v):
    """V = A + B / games through the two largest windows; A is what the 72 teams carry and games do not buy."""
    n1, n2 = sorted(v)[-2:]
    b = (v[n1] - v[n2]) / (1 / n1 - 1 / n2)
    return max(v[n2] - b / n2, 0.0), b


def p_positive(true, se):
    """P(the 90 % interval's lower end is above 0), a normal estimate with a known standard error."""
    return 1 - NormalDist().cdf(Z90 - true / se)


def main():
    rng = np.random.default_rng(SEED)
    wr.STATES["leg_ii"] = (LEG_II, None, None)
    curves = {}
    print("(1) files-fixed variance (pp^2) of a 3 v 3 contrast on ONE panel of 72 teams, common deals")
    for which, panels in (("leg_ii", ("wide72",)), ("x74", wr.U), ("x76", wr.U)):
        deals, sha, seeds = wr.state_deals(which)
        labels = sorted(deals)
        if which == "leg_ii":                                  # the P* forks: siblings of one parent, as here
            labels = [x for x in labels if x.startswith(("proc_", "c0_"))]
        for p in panels:
            v = three_v_three(deals, labels, p, seeds, rng)
            a, b = fit(v)
            curves[which, p] = (a, b)
            print(f"  {which:6s} {p:16s} {len(labels):2d} files (cells.json {sha[:12]}): "
                  + ", ".join(f"{n}: {x:.2f}" for n, x in sorted(v.items())) + f" -> A {a:.2f} + {b:.0f} / games")
    central = {n: sum(a + b / n for a, b in curves.values()) / len(curves) for n in TARGETS}
    worst = {n: max(a + b / n for a, b in curves.values()) for n in TARGETS}
    print("\n(2) a pair shares its parent, so its lineage's level cancels; what is left between files is fork luck, SD s a "
          "file, adding 2 s^2 / 3.\n    s: 0 (leg ii shows none beyond sampling), 1.0 (WIDE-A PREREG section 9, 0.70 and 1.42 pp^2 "
          "for proc and c0), 1.7 (its upper reading)")
    print(f"    {'variance':9s} {'games a file':>12s} {'s':>4s} {'SE':>5s} {'90 % half':>9s}   P(interval above 0) at a true "
          + "  ".join(f"{t:+d}" for t in TRUTHS))
    for name, var in (("central", central), ("worst", worst)):
        for n in TARGETS:
            for s in (0.0, 1.0, 1.7):
                se = math.sqrt(var[n] + 2 * s * s / 3)
                print(f"    {name:9s} {n:12,d} {s:4.1f} {se:5.2f} {Z90 * se:9.2f}   " + " " * 31
                      + "  ".join(f"{p_positive(t, se):.2f}" for t in TRUTHS))
    proposed_rule(rng, central)
    guard()


#: The proposed rule's planning figure for fork luck (SD, pp, a file), and the guard's: G3's floor on the cross.
LUCK, GUARD_LUCK, GUARD_GAME_VAR_3_PANELS = 1.0, 0.5, 0.0665
REPS = 200_000


def proposed_rule(rng, central):
    """P(interval above 0) of the DRAFT's rule: V = max(sample variance of the pairs / 3, V_T + 2 LUCK^2 / 3), 90 %."""
    print(f"\n(3) the DRAFT's rule: V = max(s_d^2 / 3, V_T + 2 x {LUCK}^2 / 3), {REPS:,} draws a row; the last column is a true "
          "effect drawn from my GUESS, normal with mean +2 and SD 1.5")
    print(f"    {'games a file':>12s} {'true luck':>9s} {'median half':>11s}   " + "  ".join(f"{t:+4d}" for t in TRUTHS) + "   GUESS")
    for n in (2400, 3600):
        floor = central[n] + 2 * LUCK ** 2 / 3
        for s in (0.0, 1.0, 1.7):
            sd = math.sqrt(3 * central[n] + 2 * s * s)
            z = rng.normal(0.0, sd, (REPS, 3))
            half = Z90 * np.sqrt(np.maximum(z.var(axis=1, ddof=1) / 3, floor))
            mean = z.mean(axis=1)
            row = [float(np.mean(mean + t > half)) for t in TRUTHS]
            guess = float(np.mean(mean + rng.normal(2.0, 1.5, REPS) > half))
            print(f"    {n:12,d} {s:9.1f} {float(np.median(half)):11.2f}   " + "  ".join(f"{x:4.2f}" for x in row) + f"   {guess:.2f}")


def guard():
    """The in-house guard on F and H at its floor: how often each form lets the forks through to the Kakuna read."""
    se = math.sqrt(2 * GUARD_LUCK ** 2 / 3 + GUARD_GAME_VAR_3_PANELS * 3 / 2)
    print(f"\n(4) the guard: forks minus control on F and H, SE {se:.2f} in-house pp (G3's floor, two panels for three). "
          "P(the guard passes) at a true price of")
    print("    " + " " * 44 + "  ".join(f"{t:+.1f}" for t in (0.0, -0.5, -1.0, -1.5, -2.0)))
    for name, bar in (("the plan's: the 90 % lower end above -1.5", Z90 * se), ("a point rule: the point above -1.5", 0.0)):
        print(f"    {name:44s}" + "  ".join(f"{NormalDist().cdf((t + 1.5 - bar) / se):4.2f}" for t in (0.0, -0.5, -1.0, -1.5, -2.0)))


if __name__ == "__main__":
    main()
