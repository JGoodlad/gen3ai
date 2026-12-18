"""How much the in-house looks SELECT the files of X77's Kakuna read (PREREG §8.6 limit 9). X76's `selection_bias.py`
under X77's rule and gain paths; a simulation in IN-HOUSE units: no game is played and none is read.

The read round K is chosen by the looks: every Kakuna read needs a GAIN at look 1, whose columns are the `lo2`
files; a FLAT at round K keeps the flat round as `hi2`; a LOSS at round K + 2 keeps the files that then looked
strong. So, conditional on a read at K, the fork luck of the files in `late_U` does not average zero. This prints
that average, as `late_U` would see it if in-house luck showed against Kakuna one for one (how much of it does is
NOT measured). At the gains X76 measured (about +0.9 pp a round against a deciding half-width of 0.31 pp per look)
the chain reaches its cap almost always and nothing is selected; the selection matters on the paths where the gain
ends.

Two luck models, both at the chain model's look noise (`x77_rule.simulate`): FRESH (a file's luck is drawn anew
each round, sigma_F, the registered chain model) and WALK (luck accumulates: each round adds N(0, sigma_F^2), so
two files two rounds apart differ by the same SD as under FRESH). `lo1` (X76's round 7) is one unselected step
before `lo2`.

    python designs/research_state/measurements/x77_swap_dose_2026-12-18/selection_bias.py > selection_bias.log
"""
import importlib.util
import math
from pathlib import Path

import numpy as np

_spec = importlib.util.spec_from_file_location("x77_rule", Path(__file__).resolve().parent / "x77_rule.py")
R = importlib.util.module_from_spec(_spec)
_spec.loader.exec_module(R)

REPS, SEED = 400_000, 20261218
PATHS = {"no gain": (0.0,) * 8, "0.9, 0.9, then nothing": (0.9, 0.9, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0),
         "0.25 every round": (0.25,) * 8, "0.9 every round (X76's last look, held)": (0.9,) * 8}
SIG_F = (0.3, 0.5, 1.0)


def run(rng, sig_f, gains, walk):
    sig_cell = math.sqrt(R.SIG_E_1000 ** 2 * 1000.0 / R.PAIRS)
    n = R.MAX_ROUNDS + 1
    if walk:
        inc = rng.normal(0, sig_f, (REPS, n, R.N))
        lo1 = -inc[:, 0, :]                      # X76's round 7: one unselected step before round 0
        inc[:, 0, :] = 0.0
        u = np.cumsum(inc, axis=1)               # luck relative to the round-0 (lo2) file
    else:
        u = rng.normal(0, sig_f, (REPS, n, R.N))
        lo1 = rng.normal(0, sig_f, (REPS, R.N))
    g = np.concatenate([[0.0], np.cumsum(gains)])
    alive = np.ones(REPS, dtype=bool)
    read = np.full(REPS, -1)
    for k in range(R.LOOK_ROUNDS, R.MAX_ROUNDS + 1, R.LOOK_ROUNDS):
        cur, prev = u[:, k, :] + g[k], u[:, k - R.LOOK_ROUNDS, :] + g[k - R.LOOK_ROUNDS]
        m = (cur[:, :, None] - prev[:, None, :] + rng.normal(0, sig_cell, (REPS, R.N, R.N))).mean(axis=(1, 2))
        gain, loss = m - R.HALF_FIXED > 0, m + R.HALF_FIXED < 0
        ends = alive & (~gain | (k == R.MAX_ROUNDS))
        read[ends] = np.where(loss[ends], k - R.LOOK_ROUNDS, k)
        alive &= gain & (k < R.MAX_ROUNDS)
    ub, lo1b = u.mean(axis=2), lo1.mean(axis=1)
    rows = []
    for k in (4, 6, 8):
        sel = read == k
        if sel.sum() < 400:
            rows.append(f"K = {k}: read {sel.mean():.3f} of the time (too rare to average)")
            continue
        psi = ub[sel, k].mean() + ub[sel, k - 1].mean() - ub[sel, 0].mean() - lo1b[sel].mean()
        true = g[k] + g[k - 1]                   # the two lo arms taken level (X76's round 8 is outside the model)
        rows.append(f"K = {k}: read {sel.mean():.3f} of the time; mean luck in late_U {psi:+.2f} pp = "
                    f"{R.per_80m(psi, k):+.2f} pp per 80M (in-house units), beside a true in-house late_U of "
                    f"{R.per_80m(true, k):+.2f} pp per 80M")
    return rows


def main():
    rng = np.random.default_rng(SEED)
    print(f"selection of X77's read round by its in-house looks: {REPS:,} chains a row, seed {SEED}; a look after "
          f"every {R.LOOK_ROUNDS} rounds, deciding half-width {R.HALF_FIXED:.4f} pp; IN-HOUSE units throughout")
    for name, gains in PATHS.items():
        for sig_f in SIG_F:
            for walk in (False, True):
                print(f"\ntrue gain a round: {name} | sigma_F {sig_f} pp | luck {'WALK (accumulates)' if walk else 'FRESH (the chain model)'}")
                for row in run(rng, sig_f, gains, walk):
                    print("   " + row)


if __name__ == "__main__":
    main()
