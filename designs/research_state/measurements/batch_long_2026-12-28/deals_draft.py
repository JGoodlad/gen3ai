"""BATCH-LONG (DRAFT §5): are the PROPOSED deals fresh? ``PYTHONPATH=<this checkout>/src python deals_draft.py``.

Nothing is registered: the committed claims are copied to a temporary tree, the draft's two claims are put beside them
there (the gate's manifest on schedule seed 3, as a registration that exists in this process only; a Kakuna spec shaped
as COOL's on the proposed unit seeds), and ``main.deals.survey`` judges the whole. The forks' files do not exist, so
their rows carry a made-up sha256: a cell needs both files' hashes to be a deal. The committed tree is unchanged."""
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
FIRST, SEED = 1230, 3                 # the proposed Kakuna unit seeds 1230-1269; the proposed schedule seed
root, me = repo_path(), HERE.relative_to(repo_path()).as_posix()
man = json.loads((HERE / "control_files.json").read_text())
cool = json.loads((HERE.parent / "cool_2026-12-22/files.json").read_text())
rows = [dict(e) for e in man["controls"] if e["family"] in ("ctl40", "ctl10")]
for s in (7381, 7382, 7383):
    rows.append({"id": f"batch40_s{s}", "family": "batch40", "seed": s, "step": 500000170,
                 "sha256": hashlib.sha256(f"not a file: batch40_s{s}".encode()).hexdigest(),
                 "path": "/nowhere/final_model.zip", "finals_json": None})
doc = {**cool, "schema": "batch_long_files_v1", "calibrated": rows}
spec = json.loads((HERE.parent / "cool_2026-12-22/read_spec_kakuna.json").read_text())
spec["read"] = "batch_long_kakuna_DRAFT"
for g in spec["anchor"].values():
    g["unit_seeds"] = f"{FIRST}-{FIRST + 39}"
reg = replace(REGISTRATIONS["cool"], name="batch_long", prereg=f"{me}/DRAFT.md", manifest=f"{me}/files.json",
              schema="batch_long_files_v1", n_rows=9, families=("ctl40", "ctl10", "batch40"), rehearsal_rows=("ctl40_s7381",), schedule_seed=SEED,
              leg_rows=(("forum72", 9), ("heldout72_hpfix", 9), ("p72", 9)))
with tempfile.TemporaryDirectory() as tmp:
    t = Path(tmp)
    s0 = deals.survey(root)
    for rel in [*s0.claims, deals.LEGACY, *(p.relative_to(root).as_posix() for p in (root / deals.MEASUREMENTS).rglob(deals.SIDECAR))]:
        (t / rel).parent.mkdir(parents=True, exist_ok=True)
        shutil.copyfile(root / rel, t / rel)
    (t / me).mkdir(parents=True, exist_ok=True)
    (t / me / "files.json").write_text(json.dumps(doc))
    (t / me / "read_spec_kakuna.json").write_text(json.dumps(spec))
    s = deals.survey(t, registrations={**REGISTRATIONS, "batch_long": reg})
    print(f"committed: {len(s0.claims)} claims, {len(s0.problems)} problems; with the draft's two: {len(s.claims)} claims, {len(s.problems)} problems")
    ok = not s.problems and len(s.claims) == len(s0.claims) + 2
    for f in ("files.json", "read_spec_kakuna.json"):
        st = s.standing(f"{me}/{f}")
        print(f"  {f}: {st['family']}, {st['deals']} deals, fresh {st['fresh']}, problems {st['problems']}")
        ok &= bool(st["fresh"]) and st["deals"] > 0
    # the check can refuse: the same manifest on COOL's seed 2 with COOL's control rows shares COOL's cells
    bad = dict(doc, calibrated=[dict(e, family="ctl40" if e["family"] == "ctl" else "batch40") for e in cool["calibrated"]] + rows[3:6])
    (t / me / "files.json").write_text(json.dumps(bad))
    n = len(deals.survey(t, registrations={**REGISTRATIONS, "batch_long": replace(reg, schedule_seed=2)}).problems)
    print(f"  the same on COOL's schedule seed with COOL's files: {n} problem(s), so the check bites")
    ok &= n > 0
print("DRAFT DEALS " + ("FRESH" if ok else "NOT FRESH"))
sys.exit(0 if ok else 1)
