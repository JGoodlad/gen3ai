"""BATCH-LONG (DRAFT §4): which recorded keys the proposed command moves, by the pin's own parser and recipe
inheritance: COOL's guard's argv mode (``../cool_2026-12-22/config_diff.py``, imported, unchanged) on X76's round-1
command and on each proposed one. A record; the registration writes the guard with this list as its expected set.
Run at a clean checkout of 9e97cad5 with ITS src on PYTHONPATH."""
import importlib.util
from pathlib import Path

HERE = Path(__file__).resolve().parent
spec = importlib.util.spec_from_file_location("cool_config_diff", HERE.parent / "cool_2026-12-22/config_diff.py")
C = importlib.util.module_from_spec(spec)
spec.loader.exec_module(C)
seen = {}
for arm, s in [(arm, s) for arm in ("batchlong", "batchlong2x") for s in (7381, 7382, 7383)]:
    a = C._parsed_at_pin(C._tokens(HERE.parent / f"x76_swap_dose_2026-12-12/argv_x76_r1_s{s}.txt"))
    b = C._parsed_at_pin(C._tokens(HERE / f"argv_{arm}_s{s}.txt"))
    d = C._diff(a, b)
    print(f"{arm} s{s}: {len(set(a) | set(b))} keys, {len(d)} differ")
    for k, (x, y) in d.items():
        if isinstance(x, list) and isinstance(y, list):
            print(f"   {k}: the fork alone {[e for e in y if e not in x]}; the control alone {[e for e in x if e not in y]}")
        else:
            print(f"   {k}: {x!r} -> {y!r}")
    seen.setdefault(arm, set()).add(tuple(sorted(d)))
print("the same keys in all three lineages, by arm:", {k: len(v) == 1 for k, v in seen.items()})
