"""X76's finals tool: :mod:`main.x72.finals` under X76's parameter set (:func:`main.x76.spec.x76_spec`).

    python -m main.x76.finals --help

The detail of record is :mod:`main.x72.finals`'s docstring; X76's names and files are :mod:`main.x76.spec`'s.
"""
from __future__ import annotations

import sys
from typing import Optional, Sequence

from main.x72 import finals as _shared
from main.x76.spec import x76_spec


def main(argv: Optional[Sequence[str]] = None) -> int:
    return _shared.main(argv, spec=x76_spec())


if __name__ == "__main__":
    sys.exit(main())
