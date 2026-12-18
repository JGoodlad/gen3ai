"""Power of X77's end exploitability probe (PREREG §10): X71's design with EIGHT targets in the read (X71's four
banked targets, X72's banked fifth, X74's banked sixth, X76's banked seventh and the one new one), and with SEVEN
(the fallback §10 registers when X76's probe leaves no verdict whose cells can be pooled), computed THROUGH X71's OWN
`simulate` (`../x71_exploitability_probe_2026-11-16/x71_rule.py`), which takes the number of targets as an argument.
Nothing of X71's is changed and no game is read.

    python designs/research_state/measurements/x77_swap_dose_2026-12-18/probe_power.py > probe_power.log
"""
import importlib.util
from pathlib import Path

HERE = Path(__file__).resolve().parent
X71 = HERE.parent / "x71_exploitability_probe_2026-11-16"
spec = importlib.util.spec_from_file_location("x71_rule", X71 / "x71_rule.py")
R = importlib.util.module_from_spec(spec)
spec.loader.exec_module(R)

a = R.r0_anchor(str((X71 / R.R0_CURVE).resolve()))
for n, banked in ((8, "c0, x67, swap, x70, X72's plat, X74's end and X76's end2 banked; one new"),
                  (7, "the FALLBACK: X76's end2 not pooled; c0, x67, swap, x70, X72's plat and X74's end banked; one new")):
    print(f"X77's probe: X71's design, {n} targets in the read ({banked}), MULT = t(0.975, {n}) = {R.mult(n):.3f}; "
          f"G = {R.G:,}, G0 = {R.G0:,}; seed 7100, 20,000 simulated reads a row; the anchor is R0's banked curve "
          f"(gap(0) {100 * a['g0']:+.2f} pp, learned at 5M {100 * a['learned5']:+.2f} pp)")
    print(R._table(R.simulate(a, n_targets=n)))
    print()
