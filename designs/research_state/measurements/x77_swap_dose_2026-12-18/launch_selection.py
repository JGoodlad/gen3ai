"""What the LAUNCH CONDITION does to X77's Kakuna read (PREREG §0, §8.6 limit 10). A simulation THROUGH THE RULE'S OWN
CODE (`main.b1.kakuna_rule.contrast` / `classify`, `x77_rule.kakuna_verdict`): no game is played and none is read.

X77 trains only if X76's Kakuna read says DOSE-PAYS, and X76's two `hi` arms (its round-7 and round-8 finals) ARE
X77's two `lo` arms. So X77 exists only in the worlds where those six files read high in X76, and they enter X77's
`late_U` with the opposite sign. The games are new (X76 played unit seeds 180-239, X77 plays 240-299), so game luck
does not carry over. What carries over is whatever is a property of THE FILES: a final's own offset (its "luck"
against Kakuna, sig_F) and its team-by-arm interaction on the 216 teams. Conditional on a launch those average above
zero, and X77's `late_U` is biased DOWN by them. This script measures how much, and what it does to the label.

Each experiment draws ONE world and plays BOTH reads in it, at K = 8 for both (X76's read round is 8; X77's at its
cap):

    six blocks of three finals: X74's rounds 3 and 4, X76's rounds 7 and 8, X77's rounds 7 and 8 (440M ... 780M);
    a final's offset u ~ N(0, sig_F^2), drawn once and used in every read that plays the file (FRESH luck), or
        accumulated along its lineage (WALK luck, the other model of X76's `selection_bias.py`), each round adding
        N(0, (sig_F / 2)^2), so that two files EIGHT rounds apart differ by the same SD as two FRESH files do;
    the team-by-arm interaction of a block, drawn once per panel and used in every read that plays the block;
    team main effects drawn per read (they cancel inside a contrast); BOUNDARY-1's ASSUMED team model throughout;
    X76's read: arms (X74 r3, X74 r4, X76 r7, X76 r8) on the deals of unit seeds 180-239, true rate r76 pp per 80M;
    X77's read: arms (X76 r7, X76 r8, X77 r7, X77 r8) on the deals of unit seeds 240-299, true rate r77 pp per 80M.

Per cell: P(X76 reads DOSE-PAYS) = P(launch); X77's mean `late_U` and label rates over ALL worlds and over the
LAUNCHED worlds only; the difference of the two means is the selection.

Deterministic: `SeedSequence([20261218, 77, luck, scenario, case, chunk])`. CPU only, from the repo root with
PYTHONPATH=src. The first optional argument is the worker count and the second a comma-separated list of groups
(0..5 = luck model x final SD; default all): a group's output depends on neither, so the log may be produced in pieces
that each fit the box's short lane (rule 5b) and concatenated in group order, which is how `launch_selection.log`
was written:
    python designs/research_state/measurements/x77_swap_dose_2026-12-18/launch_selection.py 3 > launch_selection.log
"""
import importlib.util
import math
import sys
from multiprocessing import Pool
from pathlib import Path

import numpy as np

from main.b1.kakuna_rule import classify, contrast

_spec = importlib.util.spec_from_file_location("kakuna_power", Path(__file__).resolve().parent / "kakuna_power.py")
KP = importlib.util.module_from_spec(_spec)
_spec.loader.exec_module(KP)
R = KP.x77_rule

SEED = 20261218
K = 8
X76_DEALS, X77_DEALS = (180, 240), (240, 300)
BLOCKS = ("x74r3", "x74r4", "x76r7", "x76r8", "x77r7", "x77r8")
#: a block's dose in rounds of 20M past 460M (X76's round 0): X74 r3 = -1, r4 = 0, X76 r7, r8 = 7, 8, X77 r7, r8 = 15, 16
ROUND_OF = {"x74r3": -1, "x74r4": 0, "x76r7": 7, "x76r8": 8, "x77r7": 15, "x77r8": 16}
READ_76 = ("x74r3", "x74r4", "x76r7", "x76r8")           # lo1, lo2, hi1, hi2
READ_77 = ("x76r7", "x76r8", "x77r7", "x77r8")
SIG_F = (0.5, 1.0, 1.5)
#: (r76, r77) in pp per 80M: the dose rate before 620M (what X76's read sees) and after it (what X77's sees)
CASES = ((0.75, 0.75), (1.0, 1.0), (1.25, 1.25), (1.57, 1.57), (2.0, 2.0),
         (1.0, 0.0), (1.57, 0.0), (2.0, 0.0), (0.0, 0.0), (1.57, 0.75))
REPS, CHUNK = 1000, 100
MODEL = KP.MODEL_B1


def read(rng, blocks, levels, luck, inter, deals):
    """One read of four blocks (in arm order) on a deal set: late_U's class, psi and interval, in pp per 80M."""
    a, b, two = KP.design(deals)
    data = {r: {} for labs in KP.ARMS.values() for r in labs}
    for p in KP.PANELS:
        our = MODEL["sd_our"] / 100 * rng.standard_normal(KP.TEAMS)
        their = MODEL["sd_their"] / 100 * rng.standard_normal(KP.TEAMS)
        for arm, blk, shift in zip(KP.ARM_ORDER, blocks, levels):
            for i, r in enumerate(KP.ARMS[arm]):
                prob = KP.BASE + shift / 100 + luck[blk][i] / 100 + our[a] + their[b] + inter[blk][p][a]
                data[r][p] = (a, b, two, rng.binomial(2, np.clip(prob, 0.02, 0.98)).astype(float))
    st = contrast(data, KP.ARMS, KP.LATE, KP.U, KP.LEVEL)
    lo, hi = 100 * st["lo"], 100 * st["hi"]
    cls = classify(lo, hi)["class"]
    s2 = contrast(data, KP.ARMS, KP.STEP, KP.U, KP.LEVEL)
    step = classify(100 * s2["lo"], 100 * s2["hi"])["class"]
    label = R.kakuna_verdict(K, cls, lo, hi, step, "NOT-MORE-BY-BAR")["label"]
    return label, R.per_80m(100 * st["psi"], K)


def chunk(task):
    li, si, ci, hi, walk, sig_f, r76, r77, n = task
    rng = np.random.default_rng(np.random.SeedSequence([SEED, 77, li, si, ci, hi]))
    rows = []
    for _ in range(n):
        if walk:                                  # luck accumulates along a lineage from X74's round 3 on
            inc = sig_f / 2.0 * rng.standard_normal((ROUND_OF["x77r8"] + 2, 3))
            inc[0] = 0.0
            path = np.cumsum(inc, axis=0)          # path[j] = luck at round j - 1
            luck = {blk: path[ROUND_OF[blk] + 1] for blk in BLOCKS}
        else:
            luck = {blk: sig_f * rng.standard_normal(3) for blk in BLOCKS}
        inter = {blk: {p: MODEL["tau"] / 100 * rng.standard_normal(KP.TEAMS) for p in KP.PANELS} for blk in BLOCKS}
        lev76 = [r76 / 4.0 * x for x in (-1, 0, K - 1, K)]
        lev77 = [r77 / 4.0 * x for x in (-1, 0, K - 1, K)]
        lab76, _ = read(rng, READ_76, lev76, luck, inter, X76_DEALS)
        lab77, est77 = read(rng, READ_77, lev77, luck, inter, X77_DEALS)
        rows.append((lab76 == R.DOSE_PAYS, lab77, est77))
    return (li, si, ci), rows


def main():
    groups = [(li, walk, si, sig_f) for li, walk in enumerate((False, True)) for si, sig_f in enumerate(SIG_F)]
    chosen = sorted(int(x) for x in sys.argv[2].split(",")) if len(sys.argv) > 2 else list(range(len(groups)))
    todo = []
    for g in chosen:
        li, walk, si, sig_f = groups[g]
        for ci, (r76, r77) in enumerate(CASES):
            todo += [(li, si, ci, h, walk, sig_f, r76, r77, min(CHUNK, REPS - h * CHUNK))
                     for h in range(math.ceil(REPS / CHUNK))]
    out = {}
    with Pool(int(sys.argv[1]) if len(sys.argv) > 1 else 3) as pool:
        for key, rows in pool.imap_unordered(chunk, todo):
            out.setdefault(key, []).extend(rows)
    if 0 in chosen:
        print(f"X77's read under its LAUNCH CONDITION: both reads played in one world, through the rule's own code, "
              f"K = {K} for both; BOUNDARY-1's ASSUMED team model (tau {MODEL['tau']:g} pp, shared by a block across the "
              f"two reads); {REPS} worlds a cell (a rate's Monte-Carlo SE at most {0.5 / math.sqrt(REPS):.3f}; a "
              f"conditional rate's is larger where launches are rare), seed {SEED}; r76 / r77 = the true dose rate "
              f"before / after 620M, pp per 80M")
    titles = {False: "FRESH luck (each final draws its own offset, N(0, sig_F^2))",
              True: "WALK luck (a final inherits its lineage's luck; each round adds N(0, (sig_F / 2)^2))"}
    for g in chosen:
        li, walk, si, sig_f = groups[g]
        if si == 0:
            print("\n" + titles[walk])
        for ci, (r76, r77) in enumerate(CASES):
            rows = out[(li, si, ci)]
            launched = [x for x in rows if x[0]]
            print(f"  final SD {sig_f:.1f} | r76 {r76:g}, r77 {r77:g} | P(launch) {len(launched) / len(rows):.2f} | X77 in "
                  f"ALL worlds: {rates(rows)} | X77 in LAUNCHED worlds: {rates(launched)} | selection "
                  f"{selection(rows, launched)} pp per 80M", flush=True)


def rates(sel):
    """X77's mean late_U and its label rates over a set of worlds."""
    if len(sel) < 50:
        return "too few to average"
    est = float(np.mean([x[2] for x in sel]))
    lab = {name: float(np.mean([x[1] == name for x in sel]))
           for name in (R.DOSE_PAYS, R.DOSE_BELOW_BAR, R.DOSE_UNRESOLVED, R.DOSE_HURTS)}
    return (f"mean late_U {est:+.2f} pp per 80M; PAYS {lab[R.DOSE_PAYS]:.2f} BELOW-BAR {lab[R.DOSE_BELOW_BAR]:.2f} "
            f"UNRESOLVED {lab[R.DOSE_UNRESOLVED]:.2f} HURTS {lab[R.DOSE_HURTS]:.2f}")


def selection(rows, launched):
    """The launched worlds' mean late_U minus all worlds' mean."""
    if len(launched) < 50:
        return "n/a"
    return f"{float(np.mean([x[2] for x in launched])) - float(np.mean([x[2] for x in rows])):+.2f}"


if __name__ == "__main__":
    main()
