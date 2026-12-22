"""Which block of 40 unit seeds does the registered rule give the COOL Kakuna read (PREREG §8.1)? A frozen record
(H1 OPP-T's script, which was G3 SIXES' and Z1 / Z2's), run from the repo root:
    python designs/research_state/measurements/cool_2026-12-22/unit_seeds_check.py 940 > unit_seeds_check.log

THE RULE (PREREG §8.1): the 40 consecutive unit seeds starting at 940, provided no committed read spec names a seed
from 940 to 979 and no cell directory under the archive carries one; otherwise the lowest block of 40 above it that
is free by the same check. Here: the lowest START >= the argument whose 40 seeds are named by no committed spec and
carried by no archived cell directory. Exit 0 and the last line names the block; exit 1 if START is not the argument
(the block moved: the amendment says so).

Part 1 reads every committed `gen3_read_spec_v1` file under designs/research_state/measurements/ (this folder's own
spec, once it exists, left out; H1 OPP-T's 900-939 is in the scan). Part 2 lists cell DIRECTORY NAMES under
~/gen3ai_archive (no file is opened; the abandoned x75_kakuna_L2 state is pruned)."""
import json
import os
import re
import sys
from pathlib import Path

FIRST, WIDTH = int(sys.argv[1]), 40
ROOT = Path("designs/research_state/measurements")
ME = Path(__file__).resolve().parent.name


def seeds(text):
    out = set()
    for part in str(text).split(","):
        a, _, b = part.strip().partition("-")
        out |= set(range(int(a), int(b or a) + 1))
    return out


rows, named = [], set()
for f in sorted(ROOT.rglob("*.json")):
    if ME in f.parts:
        continue
    try:
        d = json.loads(f.read_text())
    except (ValueError, OSError):
        continue
    if not (isinstance(d, dict) and d.get("schema") == "gen3_read_spec_v1"):
        continue
    for g, a in (d.get("anchor") or {}).items():
        rows.append((str(f.relative_to(ROOT)), g, str(d.get("pin"))[:9], ",".join(a.get("teamsets", [])), str(a.get("unit_seeds"))))
        named |= seeds(a.get("unit_seeds"))
print(f"1. anchor groups of every committed read spec ({len(rows)} groups; this folder's own spec left out):")
for r in rows:
    print("   " + " | ".join(r))
pat = re.compile(r".*__(forum72|heldout72_hpfix|p72|home72|rc72|rc72b)__(\d+)(__g\d+)?$")
arch, n, played = Path.home() / "gen3ai_archive", 0, {}
for top, dirs, _files in os.walk(arch):
    dirs[:] = [x for x in dirs if x != "x75_kakuna_L2_2026-12-07" and x not in ("capture", "ckpts")]
    if os.path.basename(top) == "cells":
        for x in dirs:
            m = pat.match(x)
            if m:
                n += 1
                played.setdefault(int(m.group(2)), os.path.join(top, x))
        dirs[:] = []
print(f"2. cell directories under {arch} (x75_kakuna_L2_2026-12-07 pruned): {n} named <label>__<panel>__<seed>")
start = FIRST
while True:
    block = set(range(start, start + WIDTH))
    hit_named, hit_played = sorted(block & named), sorted(block & set(played))
    print(f"3. block {start}-{start + WIDTH - 1}: seeds named by a committed spec: {len(hit_named)}"
          + (f" ({hit_named[0]}..{hit_named[-1]})" if hit_named else "")
          + f"; seeds carried by an archived cell directory: {len(hit_played)}"
          + (f" (e.g. {played[hit_played[0]]})" if hit_played else ""))
    if not hit_named and not hit_played:
        break
    start += 1
print(f"THE BLOCK BY THE REGISTERED RULE: {start}-{start + WIDTH - 1}"
      + ("" if start == FIRST else f" (NOT {FIRST}-{FIRST + WIDTH - 1}: it is not free)"))
sys.exit(0 if start == FIRST else 1)
