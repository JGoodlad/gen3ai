"""How often does X77's label say DOSE-PAYS while its own interval rules the bar OUT? (PREREG §0, §8.4.) A
simulation through the rule's own code (`kakuna_power.py`'s model, `main.b1.kakuna_rule.contrast` / `classify`,
`x77_rule.kakuna_verdict`'s `interval90_pp_per_80M`): no game is played.

X76's label, which X77 keeps, reads DOSE-PAYS whenever `late_U`'s interval lies above zero, "wherever its upper end
lies". The bar (+1.25 pp per 80M) is used only to CLOSE a line whose interval holds zero. So a read whose interval
is narrower than half the bar can say DOSE-PAYS about a rate it has just shown to be below the bar. This counts how
often that happens at a true rate under the bar (+0.5 and +0.75 pp per 80M), at the registered cap (K = 8) and at
the two longer caps §3.1 does not take (K = 10, 12: `x77_rule.MAX_ROUNDS` is raised in memory for those rows,
COMPARISON ONLY). A disclosure of how the label behaves, under BOUNDARY-1's ASSUMED team model and fresh luck; it
is not the reason for the cap.

P(DOSE-PAYS) here and in `kakuna_power.log` are independent draws of the same cells (a different stream): they
agree to within their Monte-Carlo errors and not closer.

Deterministic: `default_rng([20261218, 78, scenario, K, rate index])`; one process, CPU only, PYTHONPATH=src. The
optional argument is a comma-separated list of scenarios (0, 1; default both): a scenario's rows do not depend on
it, so the log may be produced in two pieces that each fit the box's short lane (rule 5b) and concatenated, which
is how `bar_coherence.log` was written:
    python designs/research_state/measurements/x77_swap_dose_2026-12-18/bar_coherence.py > bar_coherence.log
"""
import importlib.util
import sys
from pathlib import Path

import numpy as np

from main.b1.kakuna_rule import POSITIVE, classify, contrast

_spec = importlib.util.spec_from_file_location("kakuna_power", Path(__file__).resolve().parent / "kakuna_power.py")
KP = importlib.util.module_from_spec(_spec)
_spec.loader.exec_module(KP)
R = KP.x77_rule

REPS = 1500
RATES = (0.5, 0.75)
SCENARIOS = ((0.0, 0.5), (0.0, 1.0))
HALF_BAR = R.BAR_PP_PER_80M / 2.0


def main():
    chosen = sorted(int(x) for x in sys.argv[1].split(",")) if len(sys.argv) > 1 else list(range(len(SCENARIOS)))
    if 0 in chosen:
        print(f"DOSE-PAYS with the bar ruled out: {REPS} simulated reads a row (a rate's Monte-Carlo SE at most "
              f"{0.5 / REPS ** 0.5:.3f}), BOUNDARY-1's ASSUMED team model, fresh luck, the registered deals; the bar is "
              f"{R.BAR_PP_PER_80M} pp per 80M, half of it {HALF_BAR}; an interval above zero lies wholly below the bar "
              f"only if its half-width is below {HALF_BAR}")
    for si in chosen:
        sl, sf = SCENARIOS[si]
        for k in (8, 10, 12):
            R.MAX_ROUNDS = max(k, KP.REGISTERED_CAP)
            for ri, rate in enumerate(RATES):
                rng = np.random.default_rng([20261218, 78, si, k, ri])
                lev = KP.levels("linear", rate, k)
                half, pays, ruled_out = [], 0, 0
                for _ in range(REPS):
                    st = contrast(KP.experiment(rng, sl, sf, lev, KP.MODEL_B1, KP.REGISTERED_SEEDS), KP.ARMS, KP.LATE,
                                  KP.U, KP.LEVEL)
                    lo, hi = 100 * st["lo"], 100 * st["hi"]
                    half.append(R.per_80m(hi - lo, k) / 2)
                    if classify(lo, hi)["class"] == POSITIVE:
                        pays += 1
                        ruled_out += R.per_80m(hi, k) < R.BAR_PP_PER_80M - R.KAKUNA_EPS_PP
                half = np.array(half)
                tag = "registered cap" if k == KP.REGISTERED_CAP else "COMPARISON, NOT REGISTERED"
                print(f"  final SD {sf:.1f} | K = {k:>2} ({tag}) | true rate +{rate:g} | half-width median "
                      f"{np.median(half):.2f}, 5th percentile {np.quantile(half, 0.05):.2f}, smallest {half.min():.2f} pp "
                      f"per 80M | P(half-width < {HALF_BAR}) {np.mean(half < HALF_BAR):.3f} | P(DOSE-PAYS) "
                      f"{pays / REPS:.2f} | P(DOSE-PAYS AND the interval's upper end below the bar) {ruled_out / REPS:.3f}",
                      flush=True)
    R.MAX_ROUNDS = KP.REGISTERED_CAP


if __name__ == "__main__":
    main()
