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
for name, panels in [("steps", tuple(PL.X.PANELS)), ("gpu", PL.U_PANELS), ("wide", PL.U_PANELS)] + [(f"curve_{m}M", PL.U_PANELS) for m in RULE.POINTS["50M"][:-1]]:
    PL.write(S / name, dict(doc), panels)
(S / "plan.json").write_text(json.dumps({"look": "50M", "rho": 1.0, "gpu_control_step": 51_000_000, "games": {}}))
assert PL.main(["decide", "--work", str(S)]) == 0
assert PL.main(["recheck", "--work", str(S)]) == 0
assert PL.main(["decide", "--work", str(S)]) == 3, "a look was decided twice"
got, want = json.loads((S / "result/verdict.json").read_text()), json.loads((Q / "result/verdict.json").read_text())
for v, st in want["views"].items():
    g = got["REPORTED"]["steps_by_view"][v]
    assert abs(g["est"] - st["estimate_pp"]) < 1e-9 and abs(g["lo"] - st["interval_pp"][0]) < 1e-9 and abs(g["hi"] - st["interval_pp"][1]) < 1e-9, v
    print(f"{v:16s} {g['est']:+.2f} [{g['lo']:+.2f}, {g['hi']:+.2f}]  == Q5-N's committed verdict")
assert abs(got["slope_pp_per_doubling"]["est"]) < 1e-9
print("slope of a flat curve:", got["slope_pp_per_doubling"]["est"], "| outcome", got["outcome"])
# a cell taken away is INCONCLUSIVE, never a class
short = json.loads((S / "result/inputs.json").read_text())
short["reasons"] = ["steps: forum72: missing cell"]
assert PL.decision(short)["outcome"] == "INCONCLUSIVE"
print("DECIDE-REHEARSAL OK")
