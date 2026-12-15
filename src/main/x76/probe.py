"""X76's EXPLOITABILITY PROBE at a SEVENTH target (PREREG §10): :mod:`main.x72.probe` under X76's probe spec.

    python -m main.x76.probe card --round K [--dry-run]      # the two responders' launch lines (and their dry runs)
    python -m main.x76.probe record-check --seed 7111        # X71's G6 on a responder's record (also 7112)
    python -m main.x76.probe plan --round K                  # the read's files, judged; nothing played
    python -m main.x76.probe drive --round K --play-dir <checkout at X71's play commit> --work-dir W

K is the READ round the stop decision names (PREREG §6.3: ``x76_rule.py decide-round`` / ``floor-stop``'s
``next.read_round``), which this tool cannot see: the CALLER passes it, and checks the verdict's ``round`` and
``plan.target_sha256`` against the amendment's ``slots_K<K>.json`` (``read_round``, ``end_s7381``) before its class
is used. **K is 4..8**: a read round below 4 plays no probe under X76 (PREREG §10, §16 step 7;
``x76_rule.MIN_READ_ROUND``), and ``argv``, ``card``, ``plan`` and ``drive`` refuse one. The new target is tag
``end2``: the round-K ARCHIVE COPY of lineage 1 (seed 7381, the lowest, chosen at registration); its responders
are ``rb_x35_x71_end2_s7111`` / ``s7112``, X71's argv at pin ``9e97cad5``. The read plays three cells (the target
against itself 8,000 games, each responder's final against it 4,000) in X71's reader regime at X71's play commit, and
pools them with X71's twelve banked cells, X72's three (the ``plat`` target) and X74's three (the ``end`` target, from
X74's verdict of record at :data:`X74_VERDICT_SHA256`, itself accepted only when it pooled the cells this checkout
verifies), none of them re-played: SEVEN targets, multiplier t(0.975, 7) = 2.365, ``D = L(end2) - L(c0)``, X71's
classes with rule 8 at 0.05 pp, and ``L(end2) - L(end)`` reported without a class. The verdict is
``W/x76_probe_verdict.json``, written once; its class is the second argument of ``x76_rule.py verdict``.

The detail of record (every refusal, exit code and file) is :mod:`main.x72.probe`'s docstring. Nothing here changes
a number, a class, a rule, a seed, a count or a pin of the registration; ``probe_test.py`` pins each to the PREREG
and to the frozen ``x76_rule.py``.
"""
from __future__ import annotations

import sys
from typing import Optional, Sequence

from main.x72 import probe as _shared
from main.x74 import probe as _x74
from main.x76.spec import PREREG, x76_spec

#: the seventh target's tag [PREREG §10: "tag `end2`"; runs ``rb_x35_x71_end2_s7111`` / ``s7112``]
TAG = "end2"
#: the banked target the no-class difference is reported against [PREREG §10: "L(`end2`) − L(`end`)"]
REPORTED = "end"
#: the lowest read round that has a probe [PREREG §10: "when the read round K is ≥ 4"; x76_rule.MIN_READ_ROUND]
MIN_READ_ROUND = 4
#: X74's probe verdict of record, whose ``end`` cells are "X74's three" [PREREG §10], and its sha256 (committed
#: 2026-12-07 with X74's read, 1ffba4e11; the file is a frozen record)
X74_VERDICT = "designs/research_state/measurements/x74_swap_dose_2026-12-04/record/probe_verdict.json"
X74_VERDICT_SHA256 = "6afcd4f206441fa7d09059055a0634e6b7aae05d2aad67f2fe39444a458709d4"


def x76_probe_spec() -> _shared.ProbeSpec:
    """X76's probe, built from this module's tables at each call (a test's stand-in table is seen)."""
    return _shared.ProbeSpec(name="X76", tag="x76", prereg=PREREG, target_tag=TAG, lineage=x76_spec,
                             reported=REPORTED, upstream=_x74.x74_probe_spec,
                             upstream_verdict=(X74_VERDICT, X74_VERDICT_SHA256), min_round=MIN_READ_ROUND)


def main(argv: Optional[Sequence[str]] = None) -> int:
    return _shared.main(argv, spec=x76_probe_spec())


if __name__ == "__main__":
    sys.exit(main())
