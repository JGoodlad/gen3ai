"""PLAIN-1: `plain1_look.py decide` and `recheck` on REAL ledger rows, before any PLAIN-1 game exists: Q5-N's played 50M look (public,
read 2026-11-25) stands in for every cross of a look. The ledger is read, never written. The equal-steps numbers must come out as
Q5-N's committed verdict has them on every view, and a flat curve must give slope 0.

    python decide_rehearsal.py <scratch dir> > decide_rehearsal.log
"""
import json
import shutil
import sys
from pathlib import Path

import plain1_look as PL
import plain1_rule as RULE

S = Path(sys.argv[1]) / "decide"
Q = Path(__file__).resolve().parent.parent / "q5n_epochs_fresh_2026-11-20" / "record" / "look_50M"
shutil.rmtree(S, ignore_errors=True)
doc = json.loads((Q / "look.json").read_text())
CROSSES = [("steps", tuple(PL.X.PANELS))] + [(f"steps_{m}M", PL.U_PANELS) for m in (12, 18, 25, 35, 42)] + [(f"gpu_{m}M", PL.U_PANELS) for m in (35, 42, 50)]
for name, panels in CROSSES + [("wide", PL.U_PANELS), ("yard", PL.U_PANELS)]:
    PL.write(S / name, dict(doc), panels)
(S / "plan.json").write_text(json.dumps({"look": "50M", "rho_profile": 0.668, "rho_runs": 0.67, "games": {}}))
assert PL.main(["decide", "--work", str(S)]) == 0
assert PL.main(["recheck", "--work", str(S)]) == 0
assert PL.main(["decide", "--work", str(S)]) == 3, "a look was decided twice"
got, want = json.loads((S / "result/verdict.json").read_text()), json.loads((Q / "result/verdict.json").read_text())
for v, st in want["views"].items():
    g = got["REPORTED"]["steps_by_view"][v]
    assert abs(g["est"] - st["estimate_pp"]) < 1e-9 and abs(g["lo"] - st["interval_pp"][0]) < 1e-9 and abs(g["hi"] - st["interval_pp"][1]) < 1e-9, v
    print(f"{v:16s} {g['est']:+.2f} [{g['lo']:+.2f}, {g['hi']:+.2f}]  == Q5-N's committed verdict")
assert abs(got["slope_pp_per_doubling"]["est"]) < 1e-9
u = want["views"]["U"]
assert abs(got["D"]["gpu"]["est"] - u["estimate_pp"]) < 1e-9 and abs(got["D"]["gpu"]["lo"] - u["interval_pp"][0]) < 1e-9
print("three copies of one cross average to that cross; slope of a flat curve", round(got["slope_pp_per_doubling"]["est"], 9), "| outcome", got["outcome"], "|", got["per_game"])
# a cell taken away is INCONCLUSIVE, never a class
short = json.loads((S / "result/inputs.json").read_text())
short["reasons"] = ["steps: forum72: missing cell"]
assert PL.decision(short)["outcome"] == "INCONCLUSIVE"
print("DECIDE-REHEARSAL OK")
