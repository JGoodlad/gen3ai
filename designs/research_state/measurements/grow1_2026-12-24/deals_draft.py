"""GROW-1 (DRAFT §5.2): are the PROPOSED deals fresh? ``PYTHONPATH=<this checkout>/src python deals_draft.py``.

BATCH-LONG's check (``../batch_long_2026-12-28/deals_draft.py``) for five crosses and one Kakuna read. Nothing is registered: the
committed claims are copied to a temporary tree, the draft's six are put beside them there, and ``main.deals.survey`` judges the
whole. The students do not exist, so their rows carry a made-up sha256: a cell needs both files' hashes to be a deal."""
import hashlib
import json
import shutil
import sys
import tempfile
from dataclasses import replace
from pathlib import Path

from main import deals
from main.refcal.spec import REGISTRATIONS
from utils.paths import repo_path

HERE = Path(__file__).resolve().parent
SEEDS = {"grow1_a": 4, "grow1_a2": 5, "grow1_b": 6, "grow1_a_first": 7, "grow1_b_first": 8}      # 3 is BATCH-LONG's draft claim
FIRST = 1270                                              # Kakuna unit seeds 1270-1309; 1230-1269 are BATCH-LONG's draft claim
root, me = repo_path(), HERE.relative_to(repo_path()).as_posix()
banked = json.loads((HERE / "files_draft.json").read_text())["files"]
cool = json.loads((HERE.parent / "cool_2026-12-22/files.json").read_text())


def rows(role, fam):
    return [{"id": f"{fam}_l{f['lineage']}", "family": fam, "seed": f["lineage"], "step": f["step"], "sha256": f["sha256"],
             "path": f["path"], "finals_json": f.get("finals_json")} for f in banked if f["role"] == role]


def students(fam):
    return [{"id": f"{fam}_l{n}", "family": fam, "seed": n, "step": 20_000_000, "sha256": hashlib.sha256(f"no file: {fam} {n}".encode()).hexdigest(),
             "path": "/nowhere/final_model.zip", "finals_json": None} for n in (1, 2, 3)]


cal = {"grow1_a": rows("teacher", "tea") + students("stu"), "grow1_a2": rows("teacher", "tea") + students("stu2"),
       "grow1_b": rows("control_520M", "ctl") + rows("teacher", "tea") + rows("cool", "cool") + students("grown"),
       "grow1_a_first": rows("teacher", "tea")[:1] + students("stu")[:1], "grow1_b_first": rows("control_520M", "ctl")[:1] + students("grown")[:1]}
spec = json.loads((HERE.parent / "cool_2026-12-22/read_spec_kakuna.json").read_text())
spec["read"] = "grow1_kakuna_DRAFT"
for g in spec["anchor"].values():
    g["unit_seeds"] = f"{FIRST}-{FIRST + 39}"
regs = {}
for name, c in cal.items():
    fams = tuple(dict.fromkeys(e["family"] for e in c))
    regs[name] = replace(REGISTRATIONS["cool"], name=name, prereg=f"{me}/DRAFT.md", manifest=f"{me}/{name}.json", schema=f"{name}_v1",
                         n_rows=len(c), families=fams, rehearsal_rows=(c[0]["id"],), schedule_seed=SEEDS[name],
                         leg_rows=tuple((leg, len(c)) for leg in ("forum72", "heldout72_hpfix", "p72")))
with tempfile.TemporaryDirectory() as tmp:
    t = Path(tmp)
    s0 = deals.survey(root)
    for rel in [*s0.claims, deals.LEGACY, *(p.relative_to(root).as_posix() for p in (root / deals.MEASUREMENTS).rglob(deals.SIDECAR))]:
        (t / rel).parent.mkdir(parents=True, exist_ok=True)
        shutil.copyfile(root / rel, t / rel)
    (t / me).mkdir(parents=True, exist_ok=True)
    three = ("forum72", "heldout72_hpfix", "p72")
    for name, c in cal.items():
        doc = {**cool, "schema": f"{name}_v1", "calibrated": [dict(e, legs=list(three)) for e in c]}
        (t / me / f"{name}.json").write_text(json.dumps(doc))
    (t / me / "read_spec_kakuna.json").write_text(json.dumps(spec))
    s = deals.survey(t, registrations={**REGISTRATIONS, **regs})
    print(f"committed: {len(s0.claims)} claims, {len(s0.problems)} problems; with the draft's six: {len(s.claims)} claims, {len(s.problems)} problems")
    ok = not s.problems and len(s.claims) == len(s0.claims) + 6
    for f in (*(f"{n}.json" for n in cal), "read_spec_kakuna.json"):
        st = s.standing(f"{me}/{f}")
        print(f"  {f}: {st['family']}, schedule seed {SEEDS.get(f[:-5], '-')}, {st['deals']} deals, fresh {st['fresh']}, problems {st['problems']}")
        ok &= bool(st["fresh"]) and st["deals"] > 0
    # the check can refuse: the teachers met these references on seed 0 (AVG, G1), so stage A's cross there would replay them
    n = len(deals.survey(t, registrations={**REGISTRATIONS, **regs, "grow1_a": replace(regs["grow1_a"], schedule_seed=0)}).problems)
    print(f"  stage A's cross on schedule seed 0, where the teachers were played: {n} problem(s), so the check bites")
    ok &= n > 0
print("DRAFT DEALS " + ("FRESH" if ok else "NOT FRESH"))
sys.exit(0 if ok else 1)
