"""COUNTS AND KEYS ONLY of a leg's rows against its plan (never a score): rows, cells, pairs a cell, duplicates, regimes, venues.
    rows_check.py <leg> <ledger root> [rehearsal pairs]"""
import collections, sys
from pathlib import Path
from main.refcal import cross as C
from main.x73 import cross as X73
leg, root = sys.argv[1], Path(sys.argv[2])
reh = int(sys.argv[3]) if len(sys.argv) > 3 else None
cells, shas = C.plan(leg, rehearsal_pairs=reh, registration="h2_xcal")
rows = C.request_rows(root, shas["family"], shas["request"])
plan = {(r, c) for r in shas["rows"] for c in shas["cols"]}
got = X73.pairs_on_record(rows)
per_cell = collections.Counter((r["player"]["sha256"], r["opponent"]["sha256"]) for r in rows)
print(f"plan {len(plan)} cells x {shas['pairs']} pairs; rows {len(rows)}; cells with a row {len(got)}; "
      f"planned cells with no row {len(plan - set(got))}; cells outside the plan {len(set(got) - plan)}; "
      f"cells with more than one row {sum(1 for n in per_cell.values() if n > 1)}; "
      f"pairs a recorded cell {sorted(set(got.values()))}; voided cells {len(X73.voids_on_record(rows))}; "
      f"regimes {len(C.regime_ids(rows)) if rows else 0}; venues {sorted(X73.venues(rows))}; "
      f"row problems {X73.row_problems(rows, C.schedule_seed_of(shas)) if rows else []}")
