"""COOL: the file manifest of the fixed-reference cross, and the archive and slot steps of the three forks. A frozen
record (H1 OPP-T's ``make_files.py`` with the lever arm renamed ``opt`` -> ``cool`` and the half-dose modes removed:
COOL registers no half-dose leg).

`files.json` (schema `cool_files_v1`, read by `python -m main.refcal.cross --registration cool` and by
`cool_rule.py gate`): the GATE cross's six finals (PREREG §6).

    python make_files.py register       # the registration: files.json = the three CONTROL rows + G1's seven references
    python make_files.py archive        # files amendment: copy each fork's finals to the archive, hash, finals.json
    python make_files.py arm            # files amendment: add the three fork rows to files.json from the archive
    python make_files.py slots          # files amendment: fill the Kakuna read's three slots from the archive, hash
    python make_files.py check          # re-hash every file the manifest names (exit 1 on any difference)

`register` writes a manifest of THREE rows: the cross tool refuses it (6 rows are registered) until `arm` has added
the forks, so no game of the cross can be planned before the files amendment.

The control rows of `files.json` are X76's round-1 archive copies at the sha256 of PREREG §3 (:data:`CTL_SHA`; the
three control files of H1 OPP-T and of G3 SIXES), which their own `finals.json` must also record; the references are
copied from G1's manifest, entry for entry, and re-hashed. `archive` copies `final_model.zip`,
`final_model.magnet.pt`, `model_config.json` and `metadata.json` of `models/rb_cool_s738N` to
`<archive>/cool/finals/rb_cool_s738N/` and writes `finals.json` (X72's schema) beside them; it refuses, before
copying anything, a run that lacks one of the four files or whose recorded step is below the target, and it refuses
a file that changes while it is copied and an archive copy that already holds other bytes. The run dirs are never
written.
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
#: PREREG §3: the control's `final_model.zip` sha256, by lineage seed
CTL_SHA = {7381: "57373ac7f74553e7eba15bf43a2ba64c2eeb28fab14f29e2b0b7fde3ecd05fca",
           7382: "121acf2b4d041768468ab95e77eb6e2f793528d3c136681488b16bba079fd098",
           7383: "b8c2e696af86bc404eefbc3f365c466e08b5a275ce8249931447156fc2571a74"}
COPIED = ("final_model.zip", "final_model.magnet.pt", "model_config.json", "metadata.json")
SLOTTED = ("final_model.zip", "metadata.json", "model_config.json")
MARKER_TEXT = "COOL KAKUNA SLOTS VERIFIED"


def sha(path):
    h = hashlib.sha256()
    with open(path, "rb") as f:
        for block in iter(lambda: f.read(1 << 20), b""):
            h.update(block)
    return h.hexdigest()


def ctl_dir(s):
    return ARCHIVE / "x76_swap_dose" / "finals" / "r1" / f"rb_x76_swapdose_s{s}"


def cool_dir(s):
    return ARCHIVE / "cool" / "finals" / f"rb_cool_s{s}"


def cool_run(s):
    return MODELS / f"rb_cool_s{s}"


def row(family, s, d):
    if not (d / "finals.json").is_file():
        raise SystemExit(f"{d}/finals.json is missing: the archive step has not written this file's record")
    rec = json.loads((d / "finals.json").read_text())
    digest = rec["files"]["final_model.zip"]["sha256"]
    got = sha(d / "final_model.zip")
    if got != digest:
        raise SystemExit(f"{d}/final_model.zip hashes to {got}, its finals.json records {digest}")
    if family == "ctl" and digest != CTL_SHA[s]:
        raise SystemExit(f"{d}/final_model.zip hashes to {digest}, PREREG §3 registers {CTL_SHA[s]}")
    if int(rec["seed"]) != s or int(rec["step"]) < TARGET:
        raise SystemExit(f"{d}/finals.json: seed {rec['seed']} step {rec['step']}, not seed {s} at >= {TARGET}")
    return {"id": f"{family}_s{s}", "family": family, "parent": f"rb_x74_swapdose_s{s - 10}", "seed": s,
            "step": int(rec["step"]), "sha256": digest, "path": str(d / "final_model.zip"),
            "finals_json": str(d / "finals.json")}


def references():
    """G1's seven references, entry for entry, each re-hashed at its path."""
    g1 = json.loads(G1_FILES.read_text())
    for e in g1["references"]:
        got = sha(e["path"])
        if got != e["sha256"]:
            raise SystemExit(f"reference {e['id']}: {e['path']} hashes to {got}, G1's manifest registers {e['sha256']}")
    return g1


def _write(out, doc):
    shas = [e["sha256"] for e in doc["calibrated"] + doc["references"]]
    if len(set(shas)) != len(shas):
        raise SystemExit(f"a sha256 is named twice among the {len(shas)} files")
    out.write_text(json.dumps(doc, indent=1) + "\n")
    print(f"{out}: {len(doc['calibrated'])} rows, {len(doc['references'])} references; sha256 {sha(out)}")


def _head(schema, g1):
    return {"schema": schema, "play_pin": g1["play_pin"], "panels": g1["panels"], "pairs": g1["pairs"],
            "references_from": "designs/research_state/measurements/g1_refcal_2026-12-19/files.json"}


def register():
    g1 = references()
    _write(OUT, {**_head("cool_files_v1", g1),
                 "calibrated": [row("ctl", s, ctl_dir(s)) for s in SEEDS], "references": g1["references"]})


def archive():
    steps = {}
    for s in SEEDS:                                    # all three forks are checked before any file is copied
        src = cool_run(s)
        gone = [f for f in COPIED if not (src / f).is_file()]
        if gone:
            raise SystemExit(f"{src}: {gone} missing: the fork has not ended (nothing was copied)")
        steps[s] = int(json.loads((src / "metadata.json").read_text())["num_timesteps"])
        if steps[s] < TARGET:
            raise SystemExit(f"{src}: recorded step {steps[s]} is below the target {TARGET}: the fork has not "
                             f"ended (nothing was copied)")
    for s in SEEDS:
        src, dst, step = cool_run(s), cool_dir(s), steps[s]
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


def _armed_once(out, family):
    doc = json.loads(out.read_text())
    ids = [e["id"] for e in doc["calibrated"]]
    if ids != [f"{family}_s{s}" for s in SEEDS]:
        raise SystemExit(f"{out} holds rows {ids}: this step runs once, on the registration's manifest")
    return doc


def arm():
    doc = _armed_once(OUT, "ctl")
    doc["calibrated"] += [row("cool", s, cool_dir(s)) for s in SEEDS]
    _write(OUT, doc)


def slots():
    root = ARCHIVE / "cool" / "kakuna_slots"
    doc = json.loads(OUT.read_text())
    want = {e["seed"]: e for e in doc["calibrated"] if e["family"] == "cool"}
    if sorted(want) != list(SEEDS):
        raise SystemExit(f"{OUT} holds no three fork rows yet: run `arm` first")
    lines = []
    for s in SEEDS:
        src, dst = cool_dir(s), root / f"cool_s{s}"
        dst.mkdir(parents=True, exist_ok=True)
        for f in SLOTTED:
            if (dst / f).exists() and sha(dst / f) != sha(src / f):
                raise SystemExit(f"{dst / f} already holds other bytes")
            if not (dst / f).exists():
                shutil.copy2(src / f, dst / f)
        got = sha(dst / "final_model.zip")
        if got != want[s]["sha256"]:
            raise SystemExit(f"{dst}/final_model.zip hashes to {got}, the manifest registers {want[s]['sha256']}")
        lines.append(f"cool_s{s} {got} step {want[s]['step']}")
    (root / "SLOTS_VERIFIED").write_text(MARKER_TEXT + "\n" + "\n".join(lines) + "\n")
    print(f"{root}: three slots filled and verified\n" + "\n".join(lines))


def check():
    if not OUT.is_file():
        print(f"{OUT.name}: not written yet")
        return 0
    doc = json.loads(OUT.read_text())
    bad = [f"{e['id']}: {e['path']} is gone" if not Path(e["path"]).is_file() else f"{e['id']}: sha256 differs"
           for e in doc["calibrated"] + doc["references"]
           if not Path(e["path"]).is_file() or sha(e["path"]) != e["sha256"]]
    print(f"{OUT.name}: {len(doc['calibrated'])} rows and {len(doc['references'])} references re-hashed: "
          + ("all equal the manifest" if not bad else "; ".join(bad)))
    return 1 if bad else 0


MODES = {"register": register, "archive": archive, "arm": arm, "slots": slots, "check": check}

if __name__ == "__main__":
    cmd = sys.argv[1] if len(sys.argv) > 1 else ""
    if cmd not in MODES:
        print(__doc__)
        sys.exit(2)
    sys.exit(MODES[cmd]() or 0)
