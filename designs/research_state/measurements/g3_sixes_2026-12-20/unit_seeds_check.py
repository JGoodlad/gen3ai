"""Which unit seeds has any registered read spec named, and has any archived Kakuna unit played a seed in
[lo, hi]? A frozen record of the G3 SIXES registration (PREREG §8; Z1 / Z2's script, the folder name changed), run from the repo root:
    python designs/research_state/measurements/g3_sixes_2026-12-20/unit_seeds_check.py 800 899 > unit_seeds_check.log
Part 1 reads every committed `gen3_read_spec_v1` file under designs/research_state/measurements/. Part 2 lists
cell DIRECTORY NAMES under ~/gen3ai_archive (no file is opened; the abandoned x75_kakuna_L2 state is pruned)."""
import json
import os
import re
import sys
from pathlib import Path

LO, HI = int(sys.argv[1]), int(sys.argv[2])
ROOT = Path("designs/research_state/measurements")
ME = Path(__file__).resolve().parent.name


def seeds(text):
    out = set()
    for part in str(text).split(","):
        a, _, b = part.strip().partition("-")
        out |= set(range(int(a), int(b or a) + 1))
    return out


rows, hit = [], []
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
        if seeds(a.get("unit_seeds")) & set(range(LO, HI + 1)):
            hit.append(rows[-1])
print(f"1. anchor groups of every committed read spec ({len(rows)} groups; this folder's own spec left out):")
for r in rows:
    print("   " + " | ".join(r))
print(f"   groups naming a unit seed in {LO}-{HI}: {len(hit)}")
for r in hit:
    print("   HIT " + " | ".join(r))
pat = re.compile(r".*__(forum72|heldout72_hpfix|p72|home72|rc72|rc72b)__(\d+)(__g\d+)?$")
arch, n, played = Path.home() / "gen3ai_archive", 0, []
for top, dirs, _files in os.walk(arch):
    dirs[:] = [x for x in dirs if x != "x75_kakuna_L2_2026-12-07" and x not in ("capture", "ckpts")]
    if os.path.basename(top) == "cells":
        for x in dirs:
            m = pat.match(x)
            if m:
                n += 1
                if LO <= int(m.group(2)) <= HI:
                    played.append(os.path.join(top, x))
        dirs[:] = []
print(f"2. cell directories under {arch} (x75_kakuna_L2_2026-12-07 pruned): {n} named <label>__<panel>__<seed>; "
      f"with a seed in {LO}-{HI}: {len(played)}")
for x in played[:20]:
    print("   PLAYED " + x)
sys.exit(1 if hit or played else 0)
