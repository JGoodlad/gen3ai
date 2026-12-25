"""X78's look tool rehearsed on BANKED runs, before any X78 run exists: python look_rehearsal.py <scratch dir> > look_rehearsal.log

1. `plan` whole: Q5-N's three runs (five passes, half the control's update cost; its look is played and public) stand in for the
   filtered arm. Replaced, because a stand-in cannot pass them: the arm's names, lever tokens and pin, and the lever guard. Real: every guard of the
   control, rho, the documents, the yard, the reported meters.
2. `decide` and `recheck` on REAL ledger rows: Q5-N's played 50M cells stand in for every cross. Its equal-steps numbers must come out as its
   committed verdict has them on every view. The ledger is read, never written. The critic guard is real, on Q5-N's own sidecars.
"""
import dataclasses
import json
import shutil
import sys
from pathlib import Path

import x78_guard as G
import x78_look as LK
import x78_rule as RULE
from main.b1 import fresh as F

S = Path(sys.argv[1])
Q = LK.HERE.parent / "q5n_epochs_fresh_2026-11-20"
q5n = F.load_arm(Q / "fresh_arm_q5n.json")
real_guard = LK.guard
LK.load = lambda path=None: q5n
LK.ARM_TREE = LK.PLAY_TREE
G.lever = lambda run_dir, **kw: []
shutil.rmtree(S / "plan", ignore_errors=True)
assert LK.main(["plan", "--arm-tree", str(LK.PLAY_TREE), "--out", str(S / "plan")]) == 0
rec = json.loads((S / "plan/plan.json").read_text())
assert abs(rec["rho_runs"] - 0.6946) < 5e-4, rec["rho_runs"]          # Q5-N's registered rho_run
for d in LK.crosses(S / "plan"):
    doc = json.loads((d / "look.json").read_text())
    f, b = doc["runs"]["fresh"], doc["runs"]["banked"]
    print(f"{d.name:10s} {len(doc['cells'])} cells on {','.join(doc['x78_panels'])}: rows {[r['steps'] for r in f]} columns {[r['steps'] for r in b]}")
print("reported meters of one run:", {k: round(v, 4) for k, v in rec["reported"]["rb_q5n_s5201"].items() if v is not None})

look = json.loads((Q / "record/look_50M/look.json").read_text())
W = S / "decide"
shutil.rmtree(W, ignore_errors=True)
for name in [f"{k}_{m}M" for m in RULE.POINTS for k in ("steps", "gpu")] + ["yard"]:
    doc = json.loads(json.dumps(look))
    doc["x78_panels"] = list(LK.X.PANELS if name == "steps_50M" else LK.U_PANELS)
    (W / name).mkdir(parents=True)
    (W / name / "look.json").write_text(json.dumps(doc))
(W / "plan.json").write_text(json.dumps(dict(rec, reported={})))
assert LK.main(["decide", "--work", str(W)]) == 0 and LK.main(["recheck", "--work", str(W)]) == 0
assert LK.main(["decide", "--work", str(W)]) == 3, "the look was decided twice"
got, want = json.loads((W / "result/verdict.json").read_text()), json.loads((Q / "record/look_50M/result/verdict.json").read_text())
for v, st in want["views"].items():
    g = got["REPORTED"]["steps_50M_by_view"][v]
    assert abs(g["est"] - st["estimate_pp"]) < 1e-9 and abs(g["lo"] - st["interval_pp"][0]) < 1e-9 and abs(g["hi"] - st["interval_pp"][1]) < 1e-9, v
    print(f"{v:16s} {g['est']:+.2f} [{g['lo']:+.2f}, {g['hi']:+.2f}]  == Q5-N's committed verdict")
assert got["outcome"] == "NOT-SEPARATED" and abs(got["D_steps"]["est"] - want["views"]["U"]["estimate_pp"]) < 1e-9
short = json.loads((W / "result/inputs.json").read_text())
assert LK.decision(dict(short, reasons=["gpu_40M: forum72: missing cell"]))["outcome"] == "INCONCLUSIVE"
worse = dict(short, critic=[dict(r, raw_ece=0.2) for r in short["critic"]])
assert LK.decision(worse)["outcome"] == "CRITIC-FAILED"
print("critic guard on the stand-in's runs:", [(r["run"], round(r["raw_ece"], 4), round(r["recal_skill"], 4)) for r in got["REPORTED"]["critic_runs"]])
print("LOOK-REHEARSAL OK")
