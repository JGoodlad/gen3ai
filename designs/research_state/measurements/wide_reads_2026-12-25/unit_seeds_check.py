"""Are the wide reads' unit seeds free? A frozen record of the registration (PREREG §2), run from the repo root:
    python designs/research_state/measurements/wide_reads_2026-12-25/unit_seeds_check.py > .../unit_seeds_check.log
Part 1 is `main.deals`' own answer (the committed tree: every read spec's anchor deals, this folder's included).
Part 2 is what `main.deals` cannot see: cell DIRECTORY NAMES under ~/gen3ai_archive that carry one of the seeds, on
any panel. No file is opened. The states of the experiments that are blind today (`cool`, `foulplay_r1`, `plain1`,
`x78`, `x78_notes`) are not walked: their seeds are in their committed specs, which part 1 reads. The abandoned
`x75_kakuna_L2_2026-12-07` is pruned as Z1's check pruned it."""
import os
import re
import sys
from pathlib import Path

from main import deals

HERE = Path(__file__).resolve().parent
BLOCKS = {"read_spec_gap.json": (840, 899), "read_spec_lever.json": (1200, 1229),
          "read_spec_lever_nonwide.json": (1200, 1229)}
PRUNE = ("x75_kakuna_L2_2026-12-07", "cool", "foulplay_r1", "plain1", "x78", "x78_notes", "capture", "ckpts")

bad = 0
s = deals.survey()
print("1. main.deals on the committed tree:")
print(f"   problems of any claim: {len(s.problems)}")
for name, (lo, hi) in BLOCKS.items():
    path = HERE / name
    if not path.is_file():
        print(f"   {name}: not registered (struck)")
        continue
    st = s.standing(str(path.relative_to(deals.root_of(path))))
    print(f"   {name}: unit seeds {lo}-{hi}; deals {st.get('deals')}; fresh {st.get('fresh')}; shares a deal with "
          f"{st.get('shared')}; problems {st.get('problems')}")
    bad += 0 if st.get("fresh") and not st.get("problems") else 1
bad += len(s.problems)
want = sorted({x for lo, hi in BLOCKS.values() for x in range(lo, hi + 1)})
pat = re.compile(r".*__([A-Za-z0-9_]+?)__(\d+)(__g\d+)?$")
arch, n, played = Path.home() / "gen3ai_archive", 0, []
for top, dirs, _files in os.walk(arch):
    dirs[:] = [x for x in dirs if x not in PRUNE]
    if os.path.basename(top) == "cells":
        for x in dirs:
            m = pat.match(x)
            if m:
                n += 1
                if int(m.group(2)) in want:
                    played.append(os.path.join(top, x))
        dirs[:] = []
print(f"2. cell directories under {arch} (pruned: {', '.join(PRUNE[:6])}): {n} named <label>__<panel>__<seed>; with a "
      f"seed in 840-899 or 1200-1229: {len(played)}")
for x in played[:20]:
    print("   PLAYED " + x)
sys.exit(1 if bad or played else 0)
