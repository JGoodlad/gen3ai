"""X74's EXPLOITABILITY PROBE at a SIXTH target (PREREG §10): :mod:`main.x72.probe` under X74's probe spec.

    python -m main.x74.probe card --round K [--dry-run]      # the two responders' launch lines (and their dry runs)
    python -m main.x74.probe record-check --seed 7111        # X71's G6 on a responder's record (also 7112)
    python -m main.x74.probe plan --round K                  # the read's files, judged; nothing played
    python -m main.x74.probe drive --round K --play-dir <checkout at X71's play commit> --work-dir W

K is the READ round the stop decision names (PREREG §6.3: ``x74_rule.py decide-round``'s ``next.read_round``; an
``ENT-FLOOR`` stop in round k reads k - 1), which this tool cannot see: the CALLER passes it. The new target is tag
``end``: the round-K ARCHIVE COPY of lineage 1 (seed 7371, the lowest, chosen at registration); its responders are
``rb_x35_x71_end_s7111`` / ``s7112``, X71's argv at pin ``9e97cad5``. The read plays three cells (the target against
itself 8,000 games, each responder's final against it 4,000) in X71's reader regime at X71's play commit, and pools
them with X71's twelve banked cells and X72's three (the ``plat`` target, from X72's verdict of record at
:data:`X72_VERDICT_SHA256`), none of them re-played: SIX targets, multiplier t(0.975, 6) = 2.447,
``D = L(end) - L(c0)``, X71's classes with rule 8 at 0.05 pp, and ``L(end) - L(plat)`` reported without a class. The
verdict is ``W/x74_probe_verdict.json``, written once.

The detail of record (every refusal, exit code and file) is :mod:`main.x72.probe`'s docstring. Nothing here changes
a number, a class, a rule, a seed, a count or a pin of the registration; ``probe_test.py`` pins each to the PREREG.
"""
from __future__ import annotations

import sys
from typing import Optional, Sequence

from main.x72 import probe as _shared
from main.x74.spec import PREREG, x74_spec

#: the sixth target's tag [PREREG §10: "tagged `end`"; runs ``rb_x35_x71_end_s7111`` / ``s7112``]
TAG = "end"
#: the banked target the no-class difference is reported against [PREREG §10: "L(`end`) − L(`plat`)"]
REPORTED = "plat"
#: X72's probe verdict of record, whose ``plat`` cells are "X72's three" [PREREG §10], and its sha256 (committed
#: 2026-12-03 with X72's read; the file is a frozen record)
X72_VERDICT = "designs/research_state/measurements/x72_swap_plateau_2026-11-25/record/probe_verdict.json"
X72_VERDICT_SHA256 = "78a344f951c62c28ac92fe796d8b1cb3705a3369dfa5f1503308a0c27e37fffd"


def x74_probe_spec() -> _shared.ProbeSpec:
    """X74's probe, built from this module's tables at each call (a test's stand-in table is seen)."""
    return _shared.ProbeSpec(name="X74", tag="x74", prereg=PREREG, target_tag=TAG, lineage=x74_spec,
                             reported=REPORTED, upstream=_shared.x72_probe_spec,
                             upstream_verdict=(X72_VERDICT, X72_VERDICT_SHA256))


def main(argv: Optional[Sequence[str]] = None) -> int:
    return _shared.main(argv, spec=x74_probe_spec())


if __name__ == "__main__":
    sys.exit(main())
