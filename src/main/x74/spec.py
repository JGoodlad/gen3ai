"""X74's tables (PREREG §2, §3, §5, §9), and :func:`x74_spec`, the parameter set X72's tools run under for X74.

Every value is the registration's, pinned by ``spec_test.py`` to the PREREG's text and to the frozen
``x74_rule.py``; none is guessed. STDLIB ONLY.
"""
from __future__ import annotations

from typing import Dict, Tuple

from main.x72 import finals as X72F
from main.x72.lineage_spec import LineageSpec

PREREG = "designs/research_state/measurements/x74_swap_dose_2026-12-04/PREREG.md"
RULE_FILE = "designs/research_state/measurements/x74_swap_dose_2026-12-04/x74_rule.py"
#: the three lineages' seeds, in lineage order [PREREG §3]
SEEDS = (7371, 7372, 7373)
RUN_FMT = "rb_x74_swapdose_s{seed}"
#: lineage seed -> (the X72 run whose round-4 final is the lineage's round 0, the REGISTERED sha256 of that
#: final_model.zip) [PREREG §2's table]. Round 1 FORKS that file, so every round's lineage.fork_parent names it.
PARENTS: Dict[int, Tuple[str, str]] = {
    7371: ("rb_x72_swapplat_s7341", "8512d06afed234f62f8fd5817fcbb67c4a3ce1743e607d38b5b2a20563e9ce8f"),
    7372: ("rb_x72_swapplat_s7342", "27ab1eeaf830359061d4875a791fe8bb4f1a0653fce6446600afcfc96ac7bff0"),
    7373: ("rb_x72_swapplat_s7343", "2cee2edb8a7d21a4b13fcfd74442c060646fc12b5ef0504070a4155c809feaf4"),
}
#: round 0 = X72's round 4: its ARCHIVE COPIES, read through X72's own finals.json and record [PREREG §2, §5]
ROUND0_FROM_ROUND = 4
#: round 0's target = X72's round-4 target; round k's is this + 20M k [PREREG §3; x74_rule.ROUND0_TARGET]
ROUND0_TARGET = 380_000_170
#: the archive copies: <gen3ai archive>/x74_swap_dose/finals/r<k>/rb_x74_swapdose_s737N/ [PREREG §3]
ARCHIVE_SUBDIR = "x74_swap_dose"
#: the round cross's label; its family and request are x74_round_h2h / x74_r<k> (LineageSpec) [PREREG §5]
LABEL = "x74_swap_dose"


def x74_spec() -> LineageSpec:
    """X74's parameter set, built from this module's tables at each call (a test's stand-in table is seen)."""
    return LineageSpec(name="X74", tag="x74", prereg=PREREG, rule_file=RULE_FILE, seeds=SEEDS, run_fmt=RUN_FMT,
                       parents=PARENTS, round0_target=ROUND0_TARGET, archive_subdir=ARCHIVE_SUBDIR, label=LABEL,
                       round0_from=(X72F.x72_spec, ROUND0_FROM_ROUND), end_crosses=True, c0_beside=False)
