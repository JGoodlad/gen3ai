"""X74's cross tool: :mod:`main.x72.cross` under X74's parameter set (:func:`main.x74.spec.x74_spec`).

    python -m main.x74.cross --help

The detail of record is :mod:`main.x72.cross`'s docstring; X74's names and files are :mod:`main.x74.spec`'s.
``--end x72 | swap | c0`` is PREREG §9's three REPORTED end crosses at the read round (``--round K``): the read
finals against X72's round-4 finals, the three banked swap finals and the eight C0 finals.
"""
from __future__ import annotations

import sys
from typing import Optional, Sequence

from main.x72 import cross as _shared
from main.x74.spec import x74_spec


def main(argv: Optional[Sequence[str]] = None) -> int:
    return _shared.main(argv, spec=x74_spec())


if __name__ == "__main__":
    sys.exit(main())
