"""X77's floor tool: :mod:`main.x72.floor` under X77's parameter set (:func:`main.x77.spec.x77_spec`).

    python -m main.x77.floor --help

The detail of record is :mod:`main.x72.floor`'s docstring; X77's names and files are :mod:`main.x77.spec`'s.
"""
from __future__ import annotations

import sys
from typing import Optional, Sequence

from main.x72 import floor as _shared
from main.x77.spec import x77_spec


def main(argv: Optional[Sequence[str]] = None) -> int:
    return _shared.main(argv, spec=x77_spec())


if __name__ == "__main__":
    sys.exit(main())
