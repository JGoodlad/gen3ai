"""X77's tables, and :func:`x77_spec`, the parameter set X72's tools run under for X77.

Every value is the registration's, pinned by ``spec_test.py`` to the PREREG's text, the recorded round-1 argvs and
the frozen ``x77_rule.py``; none is guessed. STDLIB ONLY.
"""
from __future__ import annotations

from typing import Dict, Tuple

from main.x72.lineage_spec import LineageSpec
from main.x76 import spec as X76S

PREREG = "designs/research_state/measurements/x77_swap_dose_2026-12-18/PREREG.md"
RULE_FILE = "designs/research_state/measurements/x77_swap_dose_2026-12-18/x77_rule.py"
#: the three lineages' seeds, in lineage order [PREREG §3]
SEEDS = (7391, 7392, 7393)
RUN_FMT = "rb_x77_swapdose_s{seed}"
#: lineage seed -> (the X76 run whose round-8 final is the lineage's round 0, the REGISTERED sha256 of that
#: final_model.zip [PREREG §2]). Round 1 FORKS that file, so every round's lineage.fork_parent names it.
PARENTS: Dict[int, Tuple[str, str]] = {
    7391: ("rb_x76_swapdose_s7381", "4b4d724b3468d7e6c0b5f38a68edab7f3be5163579c9d93841918a6d247026e2"),
    7392: ("rb_x76_swapdose_s7382", "606011f5af386b60251e1c98ce3243456885ecedc3ef6aafcebfa6ee871aef61"),
    7393: ("rb_x76_swapdose_s7383", "8b27c5ba2a9aa46539e48d526d389263e4694ed686196612bbc95c48eba57261"),
}
#: round 0 = X76's round 8: its ARCHIVE COPIES, read through X76's own finals.json and record [PREREG §5, §15]
ROUND0_FROM_ROUND = 8
#: round 0's target = X76's round-8 target; round k's is this + 20M k [x77_rule.ROUND0_TARGET]
ROUND0_TARGET = 620_000_170
#: at most eight rounds: round 8's target is 780,000,170 [x77_rule.MAX_ROUNDS]
MAX_ROUNDS = 8
#: the archive copies: <gen3ai archive>/x77_swap_dose/finals/r<k>/rb_x77_swapdose_s739N/ [PREREG §3]
ARCHIVE_SUBDIR = "x77_swap_dose"
#: the round cross's label; its family and request are x77_round_h2h / x77_r<k> (LineageSpec) [PREREG §5]
LABEL = "x77_swap_dose"
#: a look every second round: the round cross is round k's finals x round (k-2)'s, for k = 2, 4, 6, 8
#: [x77_rule.LOOK_ROUNDS]
CROSS_BACK = 2
#: every X77 launch TYPES ``--trunk-precision fp32``; a round's own record must show it [PREREG §3, §11 (a)]
TRUNK_PRECISION = "fp32"
#: the end cross ``x76`` is §9's CUMULATIVE cross: every archived even round from 4 to the read round K, and K itself
#: when K is odd, x X77's round 0; its family's rule text says so [PREREG §9, §15's wording item]
CUMULATIVE_END = True


def x77_spec() -> LineageSpec:
    """X77's parameter set, built from this module's tables at each call (a test's stand-in table is seen)."""
    return LineageSpec(name="X77", tag="x77", prereg=PREREG, rule_file=RULE_FILE, seeds=SEEDS, run_fmt=RUN_FMT,
                       parents=PARENTS, round0_target=ROUND0_TARGET, archive_subdir=ARCHIVE_SUBDIR, label=LABEL,
                       round0_from=(X76S.x76_spec, ROUND0_FROM_ROUND), end_crosses=True, c0_beside=False,
                       max_rounds=MAX_ROUNDS, cross_back=CROSS_BACK,
                       trunk_precision=TRUNK_PRECISION, cumulative_end=CUMULATIVE_END)
