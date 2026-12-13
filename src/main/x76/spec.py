"""X76's tables, and :func:`x76_spec`, the parameter set X72's tools run under for X76.

Every value is the registration's, pinned by ``spec_test.py`` to the PREREG's text, the recorded round-1 argvs and
the frozen ``x76_rule.py``; none is guessed. STDLIB ONLY.
"""
from __future__ import annotations

from typing import Dict, Tuple

from main.x72.lineage_spec import LineageSpec
from main.x74 import spec as X74S

PREREG = "designs/research_state/measurements/x76_swap_dose_2026-12-12/PREREG.md"
RULE_FILE = "designs/research_state/measurements/x76_swap_dose_2026-12-12/x76_rule.py"
#: the three lineages' seeds, in lineage order
SEEDS = (7381, 7382, 7383)
RUN_FMT = "rb_x76_swapdose_s{seed}"
#: lineage seed -> (the X74 run whose round-4 final is the lineage's round 0, the REGISTERED sha256 of that
#: final_model.zip). Round 1 FORKS that file, so every round's lineage.fork_parent names it.
PARENTS: Dict[int, Tuple[str, str]] = {
    7381: ("rb_x74_swapdose_s7371", "8638213219123338c61b6ad488a6e23200c2a32bf66ea548a90b1e16b0a77b18"),
    7382: ("rb_x74_swapdose_s7372", "f9ca2dd0cb37d55b70d23c4c361dff36106e30b813794d76d64a126d13742a9c"),
    7383: ("rb_x74_swapdose_s7373", "e1f7ba5c61a133ea235966d97266abeb8a6b624ef867f48158a7d3c78e77735c"),
}
#: round 0 = X74's round 4: its ARCHIVE COPIES, read through X74's own finals.json and record
ROUND0_FROM_ROUND = 4
#: round 0's target = X74's round-4 target; round k's is this + 20M k [x76_rule.ROUND0_TARGET]
ROUND0_TARGET = 460_000_170
#: at most eight rounds: round 8's target is 620,000,170 [x76_rule.MAX_ROUNDS]
MAX_ROUNDS = 8
#: the archive copies: <gen3ai archive>/x76_swap_dose/finals/r<k>/rb_x76_swapdose_s738N/
ARCHIVE_SUBDIR = "x76_swap_dose"
#: the round cross's label; its family and request are x76_round_h2h / x76_r<k> (LineageSpec)
LABEL = "x76_swap_dose"
#: a look every second round: the round cross is round k's finals x round (k-2)'s, for k = 2, 4, 6, 8
#: [x76_rule.LOOK_ROUNDS]
CROSS_BACK = 2
#: every X76 launch TYPES ``--trunk-precision fp32``; a round's own record must show it
TRUNK_PRECISION = "fp32"


def x76_spec() -> LineageSpec:
    """X76's parameter set, built from this module's tables at each call (a test's stand-in table is seen)."""
    return LineageSpec(name="X76", tag="x76", prereg=PREREG, rule_file=RULE_FILE, seeds=SEEDS, run_fmt=RUN_FMT,
                       parents=PARENTS, round0_target=ROUND0_TARGET, archive_subdir=ARCHIVE_SUBDIR, label=LABEL,
                       round0_from=(X74S.x74_spec, ROUND0_FROM_ROUND), end_crosses=True, c0_beside=False,
                       max_rounds=MAX_ROUNDS, cross_back=CROSS_BACK,
                       trunk_precision=TRUNK_PRECISION)
