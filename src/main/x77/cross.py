"""X77's cross tool: :mod:`main.x72.cross` under X77's parameter set (:func:`main.x77.spec.x77_spec`).

    python -m main.x77.cross --help

The detail of record is :mod:`main.x72.cross`'s docstring; X77's names and files are :mod:`main.x77.spec`'s.
The round cross exists only for ``--round`` 2, 4, 6 and 8 (round K's finals x round K-2's); an odd round is refused.
``--end x76 | swap | c0`` is the REPORTED end crosses (PREREG §9): ``x76`` is the CUMULATIVE cross, a round's finals
against X77's round 0 (X76's round-8 finals), played at every archived even round from 4 to the read round and at
the read round itself when it is odd (``--round 2`` IS the first look's cross and plays nothing); ``swap`` and
``c0`` are the read finals against the three banked swap finals and the eight C0 finals (``--round K``, the read
round). An end cross's ``report.json`` names the round of its ROWS as ``rows_round`` (and, with the same value, as
``read_round``, which for a cumulative cross below the read round is not the stop rule's read round).
"""
from __future__ import annotations

import sys
from typing import Optional, Sequence

from main.x72 import cross as _shared
from main.x77.spec import x77_spec


def main(argv: Optional[Sequence[str]] = None) -> int:
    return _shared.main(argv, spec=x77_spec())


if __name__ == "__main__":
    sys.exit(main())
