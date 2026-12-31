"""SAMPLE-TUNE: the crosses' file manifests, and the archive and slot steps of the three forks. A frozen record (COOL's
``make_files.py`` with the control moved to COOL's finals, the parents added and a second manifest).

``files.json`` (``--registration samp_tune``) and ``files_s2.json`` (``--registration samp_tune_s2``) name the same nine rows
once armed: ``ctl_s738N`` = COOL's finals (the control), ``samp_s738N`` = our forks, ``par_s738N`` = X74's 460M finals, the
parents of both (they play the ``smogon32`` leg alone, REPORTED), against G1's seven references.

    python make_files.py register        # the registration: the control's and the parents' rows + the references (6 rows)
    python make_files.py check-parents   # before a launch: the parents in models/ and the control in the archive, re-hashed
    python make_files.py archive         # after the last fork: copy each fork's four files to the archive, hash, finals.json
    python make_files.py arm             # add the three fork rows to both manifests
    python make_files.py slots           # fill the Kakuna read's three slots from the archive
    python make_files.py check           # re-hash every file both manifests name

Until ``arm`` the cross tool refuses either manifest (6 rows, 9 registered), so no game can be planned. Nothing here writes
under ``models/``.
"""
import hashlib
import json
import shutil
import sys
import time
from pathlib import Path

HERE = Path(__file__).resolve().parent
G1_FILES = HERE.parent / "g1_refcal_2026-12-19" / "files.json"
OUT = {"samp_tune": HERE / "files.json", "samp_tune_s2": HERE / "files_s2.json"}
ALL_LEGS = ["forum72", "heldout72_hpfix", "p72", "pool", "smogon32"]
LEGS = {"samp_tune": {"ctl": ALL_LEGS, "samp": ALL_LEGS, "par": ["smogon32"]},
        "samp_tune_s2": {"ctl": ["smogon32"], "samp": ["smogon32"], "par": ["smogon32"]}}
READ_PIN = "19a9090497adcf76fa3e9cb00687eeacfe24333e"
ARCHIVE = Path("/home/goodlad/gen3ai_archive")
MODELS = Path("/home/goodlad/dev/gen3ai/models")
SEEDS = (7381, 7382, 7383)
TARGET = 480000170
#: COOL's Amendment 3
CTL_SHA = {7381: "f5dc1bc3cdeb59d4955c788658f5d7361efe819c85b56e1753b3774e787d9776",
           7382: "e5b30d0e439557ced529b075fd7e2ef9f366a4eee7646400cb575ec149b67055",
           7383: "08bc48559ba8e6c3a66f9d70c8c489b9472a0b17ed0d962fca6b052dc28bbed8"}
#: X74's round-4 finals (COOL's Amendment 1 names the same three): the parents, by the FORK's seed
PAR_SHA = {7381: "8638213219123338c61b6ad488a6e23200c2a32bf66ea548a90b1e16b0a77b18",
           7382: "f9ca2dd0cb37d55b70d23c4c361dff36106e30b813794d76d64a126d13742a9c",
           7383: "e1f7ba5c61a133ea235966d97266abeb8a6b624ef867f48158a7d3c78e77735c"}
COPIED = ("final_model.zip", "final_model.magnet.pt", "model_config.json", "metadata.json")
SLOTTED = ("final_model.zip", "metadata.json", "model_config.json")
MARKER_TEXT = "SAMPLE-TUNE KAKUNA SLOTS VERIFIED"


def sha(path):
    h = hashlib.sha256()
    with open(path, "rb") as f:
        for block in iter(lambda: f.read(1 << 20), b""):
            h.update(block)
    return h.hexdigest()


def dir_of(family, s):
    return {"ctl": ARCHIVE / "cool" / "finals" / f"rb_cool_s{s}",
            "samp": ARCHIVE / "sample_tune" / "finals" / f"rb_samp_s{s}",
            "par": ARCHIVE / "x74_swap_dose" / "finals" / "r4" / f"rb_x74_swapdose_s{s - 10}"}[family]


def row(family, s, legs):
    d = dir_of(family, s)
    rec = json.loads((d / "finals.json").read_text())
    digest, got = rec["files"]["final_model.zip"]["sha256"], sha(d / "final_model.zip")
    want = {"ctl": CTL_SHA, "par": PAR_SHA}.get(family, {}).get(s, digest)
    if not got == digest == want:
        raise SystemExit(f"{d}/final_model.zip hashes to {got}; its finals.json records {digest}; registered {want}")
    seed, floor = (s - 10, 460000000) if family == "par" else (s, TARGET)
    if int(rec["seed"]) != seed or int(rec["step"]) < floor:
        raise SystemExit(f"{d}/finals.json: seed {rec['seed']} step {rec['step']}, not seed {seed} at >= {floor}")
    return {"id": f"{family}_s{s}", "family": family, "parent": f"rb_x74_swapdose_s{s - 10}", "seed": seed,
            "step": int(rec["step"]), "sha256": digest, "path": str(d / "final_model.zip"),
            "finals_json": str(d / "finals.json"), "legs": legs}


def references():
    g1 = json.loads(G1_FILES.read_text())
    for e in g1["references"]:
        if sha(e["path"]) != e["sha256"]:
            raise SystemExit(f"reference {e['id']}: {e['path']} does not hash to G1's {e['sha256']}")
    return g1


def _write(name, rows, g1):
    doc = {"schema": f"{name}_files_v1", "play_pin": READ_PIN, "panels": g1["panels"], "pairs": g1["pairs"],
           "references_from": "designs/research_state/measurements/g1_refcal_2026-12-19/files.json",
           "calibrated": rows, "references": g1["references"]}
    shas = [e["sha256"] for e in rows + g1["references"]]
    if len(set(shas)) != len(shas):
        raise SystemExit("a sha256 is named twice")
    OUT[name].write_text(json.dumps(doc, indent=1) + "\n")
    print(f"{OUT[name].name}: {len(rows)} rows, {len(g1['references'])} references; sha256 {sha(OUT[name])}")


def _fill(families):
    g1 = references()
    for name in OUT:
        _write(name, [row(f, s, LEGS[name][f]) for f in families for s in SEEDS], g1)


def register():
    _fill(("ctl", "par"))


def arm():
    _fill(("ctl", "samp", "par"))


def check_parents():
    bad = 0
    for s in SEEDS:
        for who, p, want in (("parent", MODELS / f"rb_x74_swapdose_s{s - 10}" / "final_model.zip", PAR_SHA[s]),
                             ("control", dir_of("ctl", s) / "final_model.zip", CTL_SHA[s])):
            ok = p.is_file() and sha(p) == want
            bad += not ok
            print(f"{who} s{s}: {p} {'OK' if ok else 'IS NOT THE REGISTERED FILE'}")
    print(f"check-parents: 6 files, {bad} bad")
    return 1 if bad else 0


def archive():
    for s in SEEDS:                                    # all three are checked before any file is copied
        src = MODELS / f"rb_samp_s{s}"
        gone = [f for f in COPIED if not (src / f).is_file()]
        if gone or int(json.loads((src / "metadata.json").read_text())["num_timesteps"]) < TARGET:
            raise SystemExit(f"{src}: {gone or 'below the target'}: the fork has not ended (nothing was copied)")
    for s in SEEDS:
        src, dst = MODELS / f"rb_samp_s{s}", dir_of("samp", s)
        step = int(json.loads((src / "metadata.json").read_text())["num_timesteps"])
        before = {f: sha(src / f) for f in COPIED}
        dst.mkdir(parents=True, exist_ok=True)
        for f in COPIED:
            if (dst / f).exists() and sha(dst / f) != before[f]:
                raise SystemExit(f"{dst / f} already holds other bytes than {src / f}")
            if not (dst / f).exists():
                shutil.copy2(src / f, dst / f)
        if not before == {f: sha(src / f) for f in COPIED} == {f: sha(dst / f) for f in COPIED}:
            raise SystemExit(f"{src}: a file changed while it was copied, or a copy differs")
        rec = {"schema": "x72_finals_v1", "round": 1, "seed": s, "run": src.name, "step": step, "source_dir": str(src),
               "archived_at": time.strftime("%Y-%m-%dT%H:%M:%S+00:00", time.gmtime()),
               "files": {f: {"sha256": before[f], "bytes": (dst / f).stat().st_size} for f in COPIED}}
        (dst / "finals.json").write_text(json.dumps(rec, indent=1) + "\n")
        print(f"{dst}: step {step}, final_model.zip {before['final_model.zip']}")


def slots():
    root = ARCHIVE / "sample_tune" / "kakuna_slots"
    want = {e["seed"]: e for e in json.loads(OUT["samp_tune"].read_text())["calibrated"] if e["family"] == "samp"}
    if sorted(want) != list(SEEDS):
        raise SystemExit("no three fork rows yet: run `arm` first")
    lines = []
    for s in SEEDS:
        src, dst = dir_of("samp", s), root / f"samp_s{s}"
        dst.mkdir(parents=True, exist_ok=True)
        for f in SLOTTED:
            if (dst / f).exists() and sha(dst / f) != sha(src / f):
                raise SystemExit(f"{dst / f} already holds other bytes")
            if not (dst / f).exists():
                shutil.copy2(src / f, dst / f)
        if sha(dst / "final_model.zip") != want[s]["sha256"]:
            raise SystemExit(f"{dst}/final_model.zip is not the manifest's {want[s]['sha256']}")
        lines.append(f"samp_s{s} {want[s]['sha256']} step {want[s]['step']}")
    (root / "SLOTS_VERIFIED").write_text(MARKER_TEXT + "\n" + "\n".join(lines) + "\n")
    print("\n".join(lines))


def check():
    bad = []
    for p in OUT.values():
        doc = json.loads(p.read_text())
        rows = doc["calibrated"] + doc["references"]
        bad += [e["id"] for e in rows if not Path(e["path"]).is_file() or sha(e["path"]) != e["sha256"]]
        print(f"{p.name}: {len(rows)} files re-hashed; {len(bad)} bad {bad}")
    return 1 if bad else 0


MODES = {"register": register, "check-parents": check_parents, "archive": archive, "arm": arm, "slots": slots, "check": check}
if __name__ == "__main__":
    if len(sys.argv) != 2 or sys.argv[1] not in MODES:
        print(__doc__)
        sys.exit(2)
    sys.exit(MODES[sys.argv[1]]() or 0)
