"""X76's cross tool: :mod:`main.x72.cross` under X76's parameter set (:func:`main.x76.spec.x76_spec`).

    python -m main.x76.cross --help

The detail of record is :mod:`main.x72.cross`'s docstring; X76's names and files are :mod:`main.x76.spec`'s.
The round cross exists only for ``--round`` 2, 4, 6 and 8 (round K's finals x round K-2's); an odd round is refused.
``--end x74 | swap | c0`` is the three REPORTED end crosses at the read round (``--round K``): the read finals
against X74's round-4 finals, the three banked swap finals and the eight C0 finals.
"""
from __future__ import annotations

import sys
from typing import Optional, Sequence

from main.x72 import cross as _shared
from main.x76.spec import x76_spec


def main(argv: Optional[Sequence[str]] = None) -> int:
    return _shared.main(argv, spec=x76_spec())


if __name__ == "__main__":
    sys.exit(main())
