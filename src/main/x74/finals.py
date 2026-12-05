"""X74's finals tool: :mod:`main.x72.finals` under X74's parameter set (:func:`main.x74.spec.x74_spec`).

    python -m main.x74.finals --help

The detail of record is :mod:`main.x72.finals`'s docstring; X74's names and files are :mod:`main.x74.spec`'s.
"""
from __future__ import annotations

import sys
from typing import Optional, Sequence

from main.x72 import finals as _shared
from main.x74.spec import x74_spec


def main(argv: Optional[Sequence[str]] = None) -> int:
    return _shared.main(argv, spec=x74_spec())


if __name__ == "__main__":
    sys.exit(main())
