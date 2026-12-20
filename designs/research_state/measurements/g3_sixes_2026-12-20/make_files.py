"""G3 SIXES: the file manifest of the gate cross (`files.json`, schema `g3_sixes_files_v1`, read by
`python -m main.refcal.cross --registration g3_sixes`) and the archive step of the three forks. A frozen record.

    python make_files.py register     # at the registration: the three CONTROL rows and G1's seven references
    python make_files.py archive      # after the last fork ended: copy each run's final files to the archive, hash
    python make_files.py arm          # Amendment 1: add the three fork rows from the archive's finals.json
    python make_files.py slots        # Amendment 1: fill the Kakuna read's three slots from the archive, hash
    python make_files.py check        # re-hash every file the manifest names (exit 1 on any difference)

`register` writes a manifest of THREE rows: the cross tool refuses it (6 rows are registered) until `arm` has added
the forks, so no gate game can be planned before Amendment 1. The control rows are X76's round-1 archive copies at
the sha256 their own `finals.json` records; the references are copied from G1's manifest, entry for entry. `archive`
copies `final_model.zip`, `final_model.magnet.pt`, `model_config.json` and `metadata.json` of
`models/rb_g3_sixes_s738N` to `<archive>/g3_sixes/finals/rb_g3_sixes_s738N/` and writes `finals.json` (X72's
schema) beside them; it refuses a run whose recorded step is below the target, a file that changes while it is
copied, and an archive copy that already holds other bytes. The run dirs are never written.
"""
import hashlib
import json
import shutil
import sys
import time
from pathlib import Path

HERE = Path(__file__).resolve().parent
G1_FILES = HERE.parent / "g1_refcal_2026-12-19" / "files.json"
OUT = HERE / "files.json"
ARCHIVE = Path("/home/goodlad/gen3ai_archive")
MODELS = Path("/home/goodlad/dev/gen3ai/models")
SEEDS = (7381, 7382, 7383)
TARGET = 480000170
COPIED = ("final_model.zip", "final_model.magnet.pt", "model_config.json", "metadata.json")
SLOTTED = ("final_model.zip", "metadata.json", "model_config.json")
MARKER_TEXT = "G3 SIXES KAKUNA SLOTS VERIFIED"


def sha(path):
    h = hashlib.sha256()
    with open(path, "rb") as f:
        for block in iter(lambda: f.read(1 << 20), b""):
            h.update(block)
    return h.hexdigest()


def ctl_dir(s):
    return ARCHIVE / "x76_swap_dose" / "finals" / "r1" / f"rb_x76_swapdose_s{s}"


def six_dir(s):
    return ARCHIVE / "g3_sixes" / "finals" / f"rb_g3_sixes_s{s}"


def row(family, s, d):
    rec = json.loads((d / "finals.json").read_text())
    digest = rec["files"]["final_model.zip"]["sha256"]
    got = sha(d / "final_model.zip")
    if got != digest:
        raise SystemExit(f"{d}/final_model.zip hashes to {got}, its finals.json records {digest}")
    if int(rec["seed"]) != s or int(rec["step"]) < TARGET:
        raise SystemExit(f"{d}/finals.json: seed {rec['seed']} step {rec['step']}, not seed {s} at >= {TARGET}")
    return {"id": f"{family}_s{s}", "family": family, "parent": f"rb_x74_swapdose_s{s - 10}", "seed": s,
            "step": int(rec["step"]), "sha256": digest, "path": str(d / "final_model.zip"),
            "finals_json": str(d / "finals.json")}


def register():
    g1 = json.loads(G1_FILES.read_text())
    doc = {"schema": "g3_sixes_files_v1", "play_pin": g1["play_pin"], "panels": g1["panels"], "pairs": g1["pairs"],
           "references_from": "designs/research_state/measurements/g1_refcal_2026-12-19/files.json",
           "calibrated": [row("ctl", s, ctl_dir(s)) for s in SEEDS], "references": g1["references"]}
    OUT.write_text(json.dumps(doc, indent=1) + "\n")
    print(f"{OUT}: {len(doc['calibrated'])} control rows, {len(doc['references'])} references; sha256 {sha(OUT)}")


def archive():
    for s in SEEDS:
        src, dst = MODELS / f"rb_g3_sixes_s{s}", six_dir(s)
        md = json.loads((src / "metadata.json").read_text())
        step = int(md["num_timesteps"])
        if step < TARGET:
            raise SystemExit(f"{src}: recorded step {step} is below the target {TARGET}: the fork has not ended")
        before = {f: sha(src / f) for f in COPIED}
        dst.mkdir(parents=True, exist_ok=True)
        for f in COPIED:
            if (dst / f).exists() and sha(dst / f) != before[f]:
                raise SystemExit(f"{dst / f} already holds other bytes than {src / f}")
            if not (dst / f).exists():
                shutil.copy2(src / f, dst / f)
        after = {f: sha(src / f) for f in COPIED}
        copies = {f: sha(dst / f) for f in COPIED}
        if not before == after == copies:
            raise SystemExit(f"{src}: a file changed while it was copied, or a copy differs")
        rec = {"schema": "x72_finals_v1", "round": 1, "seed": s, "run": src.name, "step": step, "source_dir": str(src),
               "archived_at": time.strftime("%Y-%m-%dT%H:%M:%S+00:00", time.gmtime()),
               "files": {f: {"sha256": copies[f], "bytes": (dst / f).stat().st_size} for f in COPIED}}
        (dst / "finals.json").write_text(json.dumps(rec, indent=1) + "\n")
        print(f"{dst}: step {step}, final_model.zip {copies['final_model.zip']}")


def arm():
    doc = json.loads(OUT.read_text())
    ids = [e["id"] for e in doc["calibrated"]]
    if ids != [f"ctl_s{s}" for s in SEEDS]:
        raise SystemExit(f"{OUT} holds rows {ids}: `arm` runs once, on the registration's manifest")
    doc["calibrated"] += [row("six", s, six_dir(s)) for s in SEEDS]
    shas = [e["sha256"] for e in doc["calibrated"] + doc["references"]]
    if len(set(shas)) != len(shas):
        raise SystemExit("a sha256 is named twice among the 13 files")
    OUT.write_text(json.dumps(doc, indent=1) + "\n")
    print(f"{OUT}: {len(doc['calibrated'])} rows, {len(doc['references'])} references; sha256 {sha(OUT)}")


def slots():
    root = ARCHIVE / "g3_sixes" / "kakuna_slots"
    doc = json.loads(OUT.read_text())
    want = {e["seed"]: e for e in doc["calibrated"] if e["family"] == "six"}
    if sorted(want) != list(SEEDS):
        raise SystemExit(f"{OUT} holds no three fork rows yet: run `arm` first")
    lines = []
    for s in SEEDS:
        src, dst = six_dir(s), root / f"six_s{s}"
        dst.mkdir(parents=True, exist_ok=True)
        for f in SLOTTED:
            if (dst / f).exists() and sha(dst / f) != sha(src / f):
                raise SystemExit(f"{dst / f} already holds other bytes")
            if not (dst / f).exists():
                shutil.copy2(src / f, dst / f)
        got = sha(dst / "final_model.zip")
        if got != want[s]["sha256"]:
            raise SystemExit(f"{dst}/final_model.zip hashes to {got}, the manifest registers {want[s]['sha256']}")
        lines.append(f"six_s{s} {got} step {want[s]['step']}")
    (root / "SLOTS_VERIFIED").write_text(MARKER_TEXT + "\n" + "\n".join(lines) + "\n")
    print(f"{root}: three slots filled and verified\n" + "\n".join(lines))


def check():
    doc = json.loads(OUT.read_text())
    bad = [f"{e['id']}: {e['path']} is gone" if not Path(e["path"]).is_file() else f"{e['id']}: sha256 differs"
           for e in doc["calibrated"] + doc["references"]
           if not Path(e["path"]).is_file() or sha(e["path"]) != e["sha256"]]
    print(f"{len(doc['calibrated'])} rows and {len(doc['references'])} references re-hashed: "
          + ("all equal the manifest" if not bad else "; ".join(bad)))
    return 1 if bad else 0


if __name__ == "__main__":
    cmd = sys.argv[1] if len(sys.argv) > 1 else ""
    if cmd not in ("register", "archive", "arm", "slots", "check"):
        print(__doc__)
        sys.exit(2)
    sys.exit({"register": register, "archive": archive, "arm": arm, "slots": slots, "check": check}[cmd]() or 0)
