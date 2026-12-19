"""Build ``files.json``, G1 REF-CAL's file manifest, from COMMITTED records only, and re-hash every file on disk.

    python make_files.py            # writes files.json beside this script; exit 1 on any mismatch
    python make_files.py --check    # re-derives it and compares it with the committed files.json (no write)

A frozen record of how the registration's file list was made (PREREG §3); it is not a tool. Inputs:

* the four banked Kakuna reads' records (``<read folder>/record/kakuna_read.json``): each calibrated file's sha256,
  step, seed, arm and source path, as the read itself hashed and played it;
* the archive copy's own ``finals.json`` beside each archived final (its sha256 must be the record's);
* X67's and X70's committed cross plans for the seven reference files' sha256.

No read state is opened, and no Kakuna rate is copied here: the rule file reads the rates from the records.
STDLIB ONLY.
"""
from __future__ import annotations

import hashlib
import json
import sys
from pathlib import Path
from typing import Any, Dict, List, Tuple

HERE = Path(__file__).resolve().parent
MEAS = HERE.parent
MODELS = Path("/home/goodlad/dev/gen3ai/models")
ARCHIVE = Path("/home/goodlad/gen3ai_archive")
PLAY_PIN = "15136b61634b667bb9da5ccc6647ff9265238829"
PANELS = ("forum72", "heldout72_hpfix", "p72")
PAIRS = 500
#: read tag -> its committed record
READS: Dict[str, str] = {
    "x72": "x72_swap_plateau_2026-11-25/record/kakuna_read.json",
    "x74": "x74_swap_dose_2026-12-04/record/kakuna_read.json",
    "x75": "x75_b1_dose_2026-12-07/record/kakuna_read.json",
    "x76": "x76_swap_dose_2026-12-12/record/kakuna_read.json",
}
#: the three swap lineages: every fork's seed -> its lineage (the chains of main.x72.finals / main.x74.spec /
#: main.x76.spec PARENTS: 732N -> 734N -> 737N -> 738N)
SWAP_LINEAGE = {s: f"swap{s % 10}" for s in (7321, 7322, 7323, 7341, 7342, 7343, 7371, 7372, 7373, 7381, 7382, 7383)}
#: an archived final's (registration dir, round dir) by (seed block, 10M bucket of its step)
ARCHIVED: Dict[Tuple[int, int], Tuple[str, str, str]] = {
    (734, 32): ("x72_swap_plateau", "r1", "rb_x72_swapplat_s{seed}"),
    (734, 34): ("x72_swap_plateau", "r2", "rb_x72_swapplat_s{seed}"),
    (734, 36): ("x72_swap_plateau", "r3", "rb_x72_swapplat_s{seed}"),
    (734, 38): ("x72_swap_plateau", "r4", "rb_x72_swapplat_s{seed}"),
    (737, 44): ("x74_swap_dose", "r3", "rb_x74_swapdose_s{seed}"),
    (737, 46): ("x74_swap_dose", "r4", "rb_x74_swapdose_s{seed}"),
    (738, 60): ("x76_swap_dose", "r7", "rb_x76_swapdose_s{seed}"),
    (738, 62): ("x76_swap_dose", "r8", "rb_x76_swapdose_s{seed}"),
    (510, 35): ("x75_b1_dose", "L350", "rb_x75_b1c_s{seed}"),
    (511, 35): ("x75_b1_dose", "L350", "rb_x75_b1c_s{seed}"),
}
#: the seven reference files: (id, run, the committed record that carries its sha256, the key and index in it)
REFERENCES = (
    ("x67_s6701", "rb_x35_x67ent_s6701", "x67_entropy_screen_2026-11-09/record/shas.json", "rows", 0),
    ("x67_s6702", "rb_x35_x67ent_s6702", "x67_entropy_screen_2026-11-09/record/shas.json", "rows", 1),
    ("x67_s6703", "rb_x35_x67ent_s6703", "x67_entropy_screen_2026-11-09/record/shas.json", "rows", 2),
    ("x70_s7331", "rb_x35_x70ent0_s7331", "x70_ent0_control_2026-11-13/record/c0/shas.json", "rows", 0),
    ("x70_s7332", "rb_x35_x70ent0_s7332", "x70_ent0_control_2026-11-13/record/c0/shas.json", "rows", 1),
    ("x70_s7333", "rb_x35_x70ent0_s7333", "x70_ent0_control_2026-11-13/record/c0/shas.json", "rows", 2),
    ("x70_s7334", "rb_x35_x70ent0_s7334", "x70_ent0_control_2026-11-13/record/c0/shas.json", "rows", 3),
)


def sha256(path: Path) -> str:
    h = hashlib.sha256()
    with open(path, "rb") as fh:
        for block in iter(lambda: fh.read(1 << 20), b""):
            h.update(block)
    return h.hexdigest()


def family_of(seed: int) -> str:
    if 3501 <= seed <= 3508:
        return "c0"
    if seed in SWAP_LINEAGE:
        return "swap"
    if seed in (5101, 5102, 5110):
        return "b1"
    raise SystemExit(f"seed {seed} is in no calibrated family")


def file_id(family: str, seed: int, step: int) -> str:
    """c0_s3501, s300_s7321, b200_s5101: the family letter, the dose in M (C0 has one dose), the seed."""
    dose = round(step / 1e7) * 10
    return f"c0_s{seed}" if family == "c0" else f"{'s' if family == 'swap' else 'b'}{dose}_s{seed}"


def play_path(seed: int, step: int, sources: List[str], problems: List[str]) -> Tuple[str, str]:
    """``(the path the cross plays, the record that path's sha256 is checked against besides the Kakuna read)``:
    an archived final at its ``finals/`` copy beside its ``finals.json``; a banked file where the read took it."""
    key = (seed // 10, round(step / 1e7))
    if key in ARCHIVED:
        reg, rnd, run = ARCHIVED[key]
        d = ARCHIVE / reg / "finals" / rnd / run.format(seed=seed)
        rec = d / "finals.json"
        doc = json.loads(rec.read_text())
        if doc["step"] != step or doc["seed"] != seed:
            problems.append(f"{rec}: step/seed {doc['step']}/{doc['seed']} != the Kakuna record's {step}/{seed}")
        return str(d / "final_model.zip"), str(rec)
    under_models = [s for s in sources if s.startswith(str(MODELS) + "/")]
    if len(under_models) != 1:
        problems.append(f"seed {seed} step {step}: no archive rule and sources {sources}")
        return (sources[0], "")
    return under_models[0], ""


def build() -> Tuple[Dict[str, Any], List[str]]:
    problems: List[str] = []
    files: Dict[str, Dict[str, Any]] = {}
    for tag, rel in READS.items():
        rec = json.loads((MEAS / rel).read_text())
        if rec["code"]["pin"] != PLAY_PIN or rec["completeness"]["class"] != "COMPLETE" or rec["void"] is not None:
            problems.append(f"{rel}: not a COMPLETE read at the pin {PLAY_PIN[:8]}")
        for key, m in rec["models"].items():
            f = files.setdefault(m["sha256"], {"sha256": m["sha256"], "step": m["step"], "seed": m["seed"],
                                               "sources": [], "kakuna": {}})
            if (f["step"], f["seed"]) != (m["step"], m["seed"]):
                problems.append(f"{rel}: {key} disagrees with another read on step/seed of {m['sha256'][:12]}")
            if m["source"] not in f["sources"]:
                f["sources"].append(m["source"])
            f["kakuna"][tag] = {"key": key, "arm": m["arm"]}
    calibrated: List[Dict[str, Any]] = []
    for f in sorted(files.values(), key=lambda x: (family_of(x["seed"]), round(x["step"] / 1e7), x["seed"])):
        fam = family_of(f["seed"])
        path, rec = play_path(f["seed"], f["step"], f["sources"], problems)
        if rec and json.loads(Path(rec).read_text())["files"]["final_model.zip"]["sha256"] != f["sha256"]:
            problems.append(f"{rec}: its final_model.zip sha256 is not the Kakuna record's {f['sha256'][:12]}")
        if not Path(path).is_file() or sha256(Path(path)) != f["sha256"]:
            problems.append(f"{path}: gone, or its sha256 is not the registered {f['sha256'][:12]}")
        calibrated.append({
            "id": file_id(fam, f["seed"], f["step"]), "family": fam,
            "lineage": SWAP_LINEAGE[f["seed"]] if fam == "swap" else f"{fam}_s{f['seed']}",
            "seed": f["seed"], "step": f["step"], "sha256": f["sha256"], "path": path,
            "finals_json": rec or None, "kakuna": f["kakuna"]})
    references: List[Dict[str, Any]] = []
    for rid, run, rel, key, idx in REFERENCES:
        want = json.loads((MEAS / rel).read_text())[key][idx]
        path = MODELS / run / "final_model.zip"
        if not path.is_file() or sha256(path) != want:
            problems.append(f"{path}: gone, or its sha256 is not {rel}'s {want[:12]}")
        if want in files:
            problems.append(f"reference {rid} is a calibrated file")
        references.append({"id": rid, "run": run, "sha256": want, "path": str(path),
                           "sha_record": f"designs/research_state/measurements/{rel} [{key}][{idx}]"})
    ids = [c["id"] for c in calibrated] + [r["id"] for r in references]
    if len(set(ids)) != len(ids) or len(calibrated) != 47 or len(references) != 7:
        problems.append(f"{len(calibrated)} calibrated / {len(references)} reference files, ids unique: "
                        f"{len(set(ids)) == len(ids)} (registered: 47 and 7)")
    doc = {"schema": "g1_refcal_files_v1", "play_pin": PLAY_PIN, "panels": list(PANELS), "pairs": PAIRS,
           "kakuna_records": {t: f"designs/research_state/measurements/{r}" for t, r in READS.items()},
           "calibrated": calibrated, "references": references}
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
    fams = {k: sum(1 for c in doc["calibrated"] if c["family"] == k) for k in ("c0", "swap", "b1")}
    print(f"wrote {out}: {len(doc['calibrated'])} calibrated files {fams}, {len(doc['references'])} references")
    return 0


if __name__ == "__main__":
    sys.exit(main(sys.argv[1:]))
