"""X77's slots step: :mod:`main.x76.slots` under X77's parameter set (:func:`main.x77.spec.x77_spec`).

    python -m main.x77.slots fill --decision <the chain's STOP record> [--dry-run]
    python -m main.x77.slots mark --decision <the same record> --amendment <that commit> [--dry-run]

The detail of record is :mod:`main.x76.slots`'s docstring; X77's names and files are :mod:`main.x77.spec`'s: the six
slots ``prev_s739N`` / ``end_s739N`` under ``<gen3ai archive>/x77_swap_dose/kakuna_slots/``, the marker line
``X77 KAKUNA SLOTS VERIFIED round=<K> amendment=<full sha>``, ``slots_K<K>.json`` beside X77's PREREG. The stop record
is X77's chain's (``decide_r<k>.json`` / ``floor_stop_r<k>.json`` in ``~/.claude/jobs/x35/x77/``, ``x77_rule.py``'s
output): X76's rule prints the same record, so passing X77's journal's file is the caller's rule.
"""
from __future__ import annotations

import sys
from typing import Optional, Sequence

from main.x76 import slots as _shared
from main.x77.spec import x77_spec


def main(argv: Optional[Sequence[str]] = None) -> int:
    return _shared.main(argv, spec=x77_spec())


if __name__ == "__main__":
    sys.exit(main())
