"""H2 XCAL: build ``files.json`` (schema ``h2_xcal_files_v1``, read by ``python -m main.refcal.cross --registration
h2_xcal`` and by ``xcal_rule.py``) from COMMITTED records only, and re-hash every file on disk.

    python make_files.py            # writes files.json beside this script; exit 1 on any mismatch
    python make_files.py --check    # re-derives it and compares it with the committed files.json (no write)

A frozen record of how the registration's file list was made (PREREG §3); it is not a tool. Inputs:

* Z3's two committed read specs (``z3_b1_factors_kakuna_2026-12-19/read_spec_*.json``): the eighteen BOUNDARY-1
  files at the sha256 Z3 plays them, their arms, and the two deciding contrasts' arm coefficients and panels.
  **Z3's records are not inputs and are not opened** (the registration is blind to them);
* the four committed look-2 Kakuna records of the breadth levers on P* (``x35_breakers_stage_2026-10-17/reads/
  {d1,d3,n1p,x60t}_look2.json``; D1's file list is its assembled input's): each fork's and each C0 file's sha256,
  and which C0 seeds the banked contrast used. No Kakuna rate is copied here: the rule file reads the records;
* G1's manifest for the seven references, entry for entry, and for C0's eight rows' sha256 (cross-checked).

Each row carries ``legs``: the panels it is played on, which are the panels of the banked Kakuna contrast(s) it
serves. STDLIB ONLY.
"""
from __future__ import annotations

import hashlib
import json
import re
import sys
from pathlib import Path
from typing import Any, Dict, List, Tuple

HERE = Path(__file__).resolve().parent
MEAS = HERE.parent
REL = "designs/research_state/measurements/"
MODELS = Path("/home/goodlad/dev/gen3ai/models")
G1_FILES = "g1_refcal_2026-12-19/files.json"
G1_VERDICT = "g1_refcal_2026-12-19/record/verdict.json"
Z3 = "z3_b1_factors_kakuna_2026-12-19/"
READS = "x35_breakers_stage_2026-10-17/reads/"
D1_INPUT = "x35_breakers_stage_2026-10-17/d1_read/read_look2_input.json"
D3_INPUT = "x41_d3_setmut_2026-10-25/read/look2_inputs.json"
F, H, P = "forum72", "heldout72_hpfix", "p72"
U = [F, H, P]
#: Z3's two reads: (tag, spec file, the registered sha256 of the spec [z3_rule.READS], the read's name, the deciding
#: contrast, the dose in M, the legs its files are played on)
Z3_READS = (
    ("z3a", "read_spec_breadth_50m.json", "4953196f02f6590e0f7ab4455a80ea878ddc4ae1a21a3e589ecebd3ffd336832",
     "z3a_b1_breadth_50m_2026-12-19", "breadth_F", 50, [F]),
    ("z3b", "read_spec_width_100m.json", "67b09ed30a61eb8beeb193e7e9b1079917d6b879a9294dcb5aa94b6b2ac4f714",
     "z3b_b1_width_100m_2026-12-19", "width_U", 100, U),
)
#: the four breadth levers on P*: (family, run-dir stem, record, its 95 % interval's panels, C0 seeds it used)
LEVERS = (
    ("d1", "rb_x35_d1wide", "d1_look2.json", U, (3501, 3502, 3503, 3504, 3505)),
    ("d3", "rb_x35_d3mut", "d3_look2.json", U, (3501, 3502, 3503, 3504, 3505)),
    ("n1p", "rb_x35_n1p", "n1p_look2.json", [F], (3501, 3502, 3503, 3504, 3505)),
    ("x60t", "rb_x60t", "x60t_look2.json", [F], (3501, 3502, 3503, 3504, 3505, 3506, 3507, 3508)),
)
C0_SEEDS = (3501, 3502, 3503, 3504, 3505, 3506, 3507, 3508)
#: the families, in manifest order; the rehearsal's rows are the first of ``b100c``, ``b100w`` and ``c0``
FAMILIES = ("b50c", "b50w", "b50br", "b50wb", "b100c", "b100w", "d1", "d3", "n1p", "x60t", "c0")


def sha256(path: Path) -> str:
    h = hashlib.sha256()
    with open(path, "rb") as fh:
        for block in iter(lambda: fh.read(1 << 20), b""):
            h.update(block)
    return h.hexdigest()


def load(rel: str) -> Any:
    return json.loads((MEAS / rel).read_text())


def lever_shas(family: str, record: str, seeds: Tuple[int, ...], problems: List[str]) -> Dict[str, str]:
    """``{label: full sha256}`` of a lever's forks and of the C0 files its banked contrast used, from its record."""
    rec = load(READS + record)
    want = [f"{family}_s{s}" for s in (3501, 3502, 3503, 3504, 3505, 3506, 3507, 3508)[:len(seeds)]]
    want += [f"c0_s{s}" for s in seeds]
    if family == "d1":                       # the record keeps 12-digit prefixes; the assembled input the digests
        full = {k: v["final"] for k, v in load(D1_INPUT)["p"]["per_final"].items()}
        pre = rec["inputs"]["finals_sha256_prefix"]
        if sorted(pre) != sorted(want) or any(not full.get(k, "").startswith(v) for k, v in pre.items()):
            problems.append(f"{record}: its finals are {sorted(pre)}, or a prefix is not {D1_INPUT}'s digest")
        return {k: full[k] for k in want if k in full}
    models = rec["models"]
    got = {k: models[k]["sha256"] for k in want if k in models}
    if family == "d3":                       # D3's look 2 imported C0's Kakuna cells from D1's look-2 input
        imp = load(D3_INPUT)["import_off"]
        if not str(imp.get("path", "")).endswith(D1_INPUT) or sorted(imp["labels"].values()) != sorted(
                k for k in want if k.startswith("c0_")):
            problems.append(f"{D3_INPUT}: C0's cells are not imported from {D1_INPUT} for the five C0 seeds")
        full = {k: v["final"] for k, v in load(D1_INPUT)["p"]["per_final"].items()}
        got.update({k: full[k] for k in want if k.startswith("c0_") and k in full})
    if sorted(got) != sorted(want):
        problems.append(f"{record}: files {sorted(got)}, wanted {sorted(want)}")
    return got


def on_disk(path: Path, digest: str, problems: List[str]) -> int:
    """The file's recorded step (its run's ``metadata.json`` for a final; the file name for a checkpoint), after
    checking it exists at ``path`` with the registered sha256."""
    if not path.is_file() or sha256(path) != digest:
        problems.append(f"{path}: gone, or its sha256 is not the registered {digest[:12]}")
        return -1
    m = re.fullmatch(r"checkpoint_(\d+)_steps\.zip", path.name)
    if m:
        return int(m.group(1))
    return int(json.loads((path.parent / "metadata.json").read_text())["num_timesteps"])


def build() -> Tuple[Dict[str, Any], List[str]]:
    problems: List[str] = []
    g1 = load(G1_FILES)
    rows: List[Dict[str, Any]] = []
    contrasts: Dict[str, Any] = {}
    kakuna_records: Dict[str, Any] = {}
    # ---- Z3's eighteen files: the spec's own sha256, arm and deciding contrast
    for tag, spec_file, spec_sha, read, contrast, dose, legs in Z3_READS:
        if sha256(MEAS / Z3 / spec_file) != spec_sha:
            problems.append(f"{Z3}{spec_file}: not the registered sha256 {spec_sha[:12]}")
        spec = load(Z3 + spec_file)
        con = spec["decision"]["params"]["contrasts"][contrast]
        if spec["read"] != read or spec["pin"] != g1["play_pin"] or con["panels"] != legs:
            problems.append(f"{Z3}{spec_file}: read, pin or the panels of {contrast} are not as registered")
        files: Dict[str, List[str]] = {arm: [] for arm in con["arms"]}
        for key, m in spec["models"].items():
            arm = m["arm"]
            fid = f"b{dose}{arm.lower()}_s{m['seed']}"
            path = MODELS.parent / m["ref"]["path"]
            step = on_disk(path, m["ref"]["sha256"], problems)
            rows.append({"id": fid, "family": f"b{dose}{arm.lower()}", "seed": m["seed"], "step": step,
                         "sha256": m["ref"]["sha256"], "path": str(path), "finals_json": None, "legs": legs,
                         "kakuna": {tag: {"key": key, "arm": arm}}})
            files[arm].append(fid)
        contrasts[contrast] = {"kind": "z3", "read": tag, "panels": legs, "arms": con["arms"], "files": files}
        kakuna_records[tag] = {"read": read, "spec": REL + Z3 + spec_file, "spec_sha256": spec_sha,
                               "record": "NOT COMMITTED at this registration: given to xcal_rule.py decide"}
    # ---- the four breadth levers on P*, and C0
    c0_sha = {c["seed"]: c["sha256"] for c in g1["calibrated"] if c["family"] == "c0"}
    c0_legs: Dict[int, set] = {s: set() for s in C0_SEEDS}
    for family, stem, record, panels, seeds in LEVERS:
        shas = lever_shas(family, record, seeds, problems)
        on: List[str] = []
        for s in (3501, 3502, 3503, 3504, 3505, 3506, 3507, 3508)[:len(seeds)]:
            fid = f"{family}_s{s}"
            path = MODELS / f"{stem}_s{s}" / "final_model.zip"
            step = on_disk(path, shas.get(fid, ""), problems)
            rows.append({"id": fid, "family": family, "seed": s, "step": step, "sha256": shas.get(fid, ""),
                         "path": str(path), "finals_json": None, "legs": panels,
                         "kakuna": {family: {"key": fid, "arm": "on"}}})
            on.append(fid)
        for s in seeds:
            if shas.get(f"c0_s{s}") != c0_sha.get(s):
                problems.append(f"{record}: c0_s{s} is not G1's calibrated C0 file")
            c0_legs[s].update(panels)
        name = f"{family}_{'U' if panels == U else 'F'}"
        contrasts[name] = {"kind": "banked", "read": family, "panels": panels, "arms": {"on": 1, "off": -1},
                           "files": {"on": on, "off": [f"c0_s{s}" for s in seeds]}}
        kakuna_records[family] = {"record": REL + READS + record}
    for c in g1["calibrated"]:
        if c["family"] != "c0":
            continue
        step = on_disk(Path(c["path"]), c["sha256"], problems)
        if step != c["step"]:
            problems.append(f"{c['id']}: its run records step {step}, G1's manifest {c['step']}")
        # every C0 file is played on the three panels (PREREG §3: one control set, 24 row-legs on H and on P72)
        rows.append({"id": c["id"], "family": "c0", "seed": c["seed"], "step": c["step"], "sha256": c["sha256"],
                     "path": c["path"], "finals_json": None, "legs": U,
                     "kakuna": {"c0_of": sorted(n for n, k in contrasts.items()
                                                if c["id"] in k["files"].get("off", []))}})
        if not c0_legs[c["seed"]] <= set(U):
            problems.append(f"{c['id']}: a contrast wants it on a panel outside U")
    rows.sort(key=lambda r: (FAMILIES.index(r["family"]), r["seed"]))
    for r in g1["references"]:
        on_disk(Path(r["path"]), r["sha256"], problems)
    ids = [r["id"] for r in rows] + [r["id"] for r in g1["references"]]
    digests = [r["sha256"] for r in rows] + [r["sha256"] for r in g1["references"]]
    if len(set(ids)) != len(ids) or len(set(digests)) != len(digests):
        problems.append("an id or a sha256 is named twice")
    by_leg = {leg: sum(1 for r in rows if leg in r["legs"]) for leg in U}
    doc = {"schema": "h2_xcal_files_v1", "play_pin": g1["play_pin"], "panels": g1["panels"], "pairs": g1["pairs"],
           "references_from": REL + G1_FILES,
           "slope_from": {"verdict": REL + G1_VERDICT, "quantity": "b_S", "legs": [
               REL + f"g1_refcal_2026-12-19/record/report_{leg}.json" for leg in U]},
           "rows_by_leg": by_leg, "kakuna_records": kakuna_records, "contrasts": contrasts,
           "calibrated": rows, "references": g1["references"]}
    return doc, problems


def main(argv: List[str]) -> int:
    doc, problems = build()
    for p in problems:
        print("PROBLEM:", p, file=sys.stderr)
    out = HERE / "files.json"
    text = json.dumps(doc, indent=1) + "\n"
    if "--check" in argv:
        same = out.is_file() and out.read_text() == text
        print(f"files.json {'matches' if same else 'DIFFERS FROM'} the committed records and the files on disk")
        return 0 if same and not problems else 1
    if problems:
        return 1
    out.write_text(text)
    fams = {k: sum(1 for c in doc["calibrated"] if c["family"] == k) for k in FAMILIES}
    print(f"wrote {out}: {len(doc['calibrated'])} rows {fams}, {len(doc['references'])} references; rows by leg "
          f"{doc['rows_by_leg']} ({sum(doc['rows_by_leg'].values())} row-legs); contrasts {sorted(doc['contrasts'])}; "
          f"sha256 {sha256(out)}")
    return 0


if __name__ == "__main__":
    sys.exit(main(sys.argv[1:]))
