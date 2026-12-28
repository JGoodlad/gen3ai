"""GROW-1 (§5.2): the five crosses' manifests, the archive of the students' files, the control at equal GPU hours.

    python grow1_files.py register                                        # files_{a1,a,a2,b1,b}.json with the BANKED rows only
    python grow1_files.py bank <run dir> <tag> [--file <zip in the run>]  # copy a student's file to the archive, hash, finals.json
    python grow1_files.py arm <cross> <students dir> [--hours H]          # add the students' rows (b1, b: the control of H hours)
    python grow1_files.py check                                           # re-hash every file the five manifests name
    python grow1_files.py mark <hours>                                    # the control's mark for a student that cost <hours>

``register`` leaves every manifest SHORT of its registered row count, so ``main.refcal.cross`` refuses it until ``arm``: no game can be
planned before the students exist. ``arm`` writes to the manifests beside THIS file: launch_driver.sh runs it in its read worktree,
never in main, and the armed manifests are committed with the record. $GROW1_STUDENTS replaces the archive in a rehearsal."""
import argparse
import json
import os
import shutil
import sys
import time
from pathlib import Path

from grow1_rule import CROSSES, G1, PLAY_PIN, U, row_ids
from make_argv import FILES, sha

HERE = Path(__file__).resolve().parent
STUDENTS = Path(os.environ.get("GROW1_STUDENTS") or "/home/goodlad/gen3ai_archive/grow1_2026-12-24/students")
BANKED = Path("/home/goodlad/gen3ai_archive/grow1_2026-12-24/banked_files")
#: X76's marks: launcher hours from 460M, starts included, the slowest lineage (its launches and logs; §5.2)
MARKS = ((510, 13.4), (520, 16.0), (530, 18.6), (540, 21.1))
EXPECTED_MARK = 530                    # at the priced hours (§8); `arm` recomputes it from the hours really spent
#: the cross's student rows: family -> the tag its files are banked under
TAGS = {"stu": "a20M", "stu40": "a40M", "grown": "b40M"}


def mark(hours):
    """The first mark at or after ``hours``; an input within 0.05 h of a mark (its rounding) takes the later one."""
    for m, h in MARKS:
        if hours <= h - 0.05:
            return m
    raise SystemExit(f"{hours} h is past the last mark {MARKS[-1]}: the control's file is the orchestrator's, by a dated amendment")


def banked_row(fam, role, n):
    (e,) = [e for e in json.loads(FILES.read_text())["files"] if e["role"] == role and e["lineage"] == n]
    path, fj = e["path"], e.get("finals_json")
    if role in ("control_510M", "control_530M"):
        d = BANKED / role / f"rb_x76_swapdose_s738{n}"
        path, fj = str(d / "final_model.zip"), str(d / "finals.json")
    if role == "teacher":
        d = Path(f"/home/goodlad/gen3ai_archive/x74_swap_dose/finals/r4/rb_x74_swapdose_s737{n}")
        path, fj = str(d / "final_model.zip"), str(d / "finals.json")
    return {"id": f"{fam}_l{n}", "family": fam, "seed": n, "step": e["step"], "sha256": e["sha256"], "path": path, "finals_json": fj, "legs": list(U)}


def banked_rows(cross, m=EXPECTED_MARK):
    _seed, ctl, _stu, reported, lin = CROSSES[cross]
    role = {"tea": "teacher", "ctl": f"control_{m}M", "cool": "cool"}
    return [banked_row(f, role[f], n) for f in (ctl, *reported) for n in lin]


def write(cross, rows):
    g1 = json.loads(G1.read_text())
    (HERE / f"files_{cross}.json").write_text(json.dumps({
        "schema": f"grow1_{cross}_files_v1", "play_pin": PLAY_PIN, "panels": list(U), "pairs": g1["pairs"],
        "references_from": "designs/research_state/measurements/g1_refcal_2026-12-19/files.json", "calibrated": rows, "references": g1["references"]}, indent=1) + "\n")


def register():
    for cross in CROSSES:
        write(cross, banked_rows(cross))
    return check()


def check():
    n = 0
    for cross in CROSSES:
        doc = json.loads((HERE / f"files_{cross}.json").read_text())
        for e in doc["calibrated"] + doc["references"]:
            n += 1
            if sha(e["path"]) != e["sha256"]:
                sys.exit(f"files_{cross}.json {e['id']}: {e['path']} is not the registered file")
            if e.get("finals_json") and json.loads(Path(e["finals_json"]).read_text())["files"]["final_model.zip"]["sha256"] != e["sha256"]:
                sys.exit(f"files_{cross}.json {e['id']}: its finals.json names other bytes")
    print(f"{len(CROSSES)} manifests, {n} entries: every file hashes as registered")
    return 0


def bank(run_dir, tag, file=None):
    run = Path(run_dir).resolve()
    src = Path(file).resolve() if file else run / "final_model.zip"
    if run not in src.parents:
        sys.exit(f"{src} is not a file of {run}")
    dst = STUDENTS / f"{run.name}_{tag}"
    side = src.with_suffix(".json")
    todo = [(src, "final_model.zip"), (side, "final_model.json"), (run / "model_config.json", "model_config.json"), (run / "metadata.json", "metadata.json")]
    if src.with_suffix(".magnet.pt").exists():
        todo.append((src.with_suffix(".magnet.pt"), "final_model.magnet.pt"))
    if dst.exists():
        sys.exit(f"{dst} exists: a student is banked once")
    before = {name: sha(s) for s, name in todo}
    part = dst.with_name(dst.name + ".part")
    shutil.rmtree(part, ignore_errors=True)
    part.mkdir(parents=True)
    for s, name in todo:
        shutil.copy2(s, part / name)
    if not before == {name: sha(s) for s, name in todo} == {name: sha(part / name) for _s, name in todo}:
        sys.exit(f"{run}: a file changed while it was copied, or a copy differs")
    meta = json.loads(side.read_text())
    (part / "finals.json").write_text(json.dumps({
        "schema": "x72_finals_v1", "run": run.name, "tag": tag, "seed": int(json.loads((run / "metadata.json").read_text())["cli_args"]["seed"]),
        "step": int(meta["num_timesteps"]), "source_dir": str(run), "source_file": str(src), "archived_at": time.strftime("%Y-%m-%dT%H:%M:%S+00:00", time.gmtime()),
        "files": {name: {"sha256": d, "bytes": (part / name).stat().st_size} for name, d in before.items()}}, indent=1) + "\n")
    os.replace(part, dst)
    print(before["final_model.zip"])
    return 0


def arm(cross, students, hours=None):
    _seed, ctl, stu, _rep, lin = CROSSES[cross]
    if (ctl == "ctl") != (hours is not None):
        sys.exit("--hours belongs to b1 and b, and only to them")
    rows = banked_rows(cross) if hours is None else banked_rows(cross, mark(hours))
    for n in lin:
        run = f"rb_grow1{'c' if stu == 'grown' else 'a'}_s550{n}"
        d = Path(students) / f"{run}_{TAGS[stu]}"
        rec = json.loads((d / "finals.json").read_text())
        digest = sha(d / "final_model.zip")
        if digest != rec["files"]["final_model.zip"]["sha256"] or rec["run"] != run or rec["seed"] != 5500 + n:
            sys.exit(f"{d}: not the banked student {run}")
        rows.append({"id": f"{stu}_l{n}", "family": stu, "seed": n, "step": rec["step"], "sha256": digest, "path": str(d / "final_model.zip"),
                     "finals_json": str(d / "finals.json"), "legs": list(U)})
    if [r["id"] for r in rows] != row_ids(cross):
        sys.exit(f"{cross}: rows {[r['id'] for r in rows]}")
    write(cross, rows)
    print(f"files_{cross}.json armed: {len(rows)} rows" + (f", control at {mark(hours)}M for {hours:.2f} h" if hours is not None else ""))
    return 0


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    sub = ap.add_subparsers(dest="cmd", required=True)
    sub.add_parser("register")
    sub.add_parser("check")
    p = sub.add_parser("bank")
    p.add_argument("run_dir")
    p.add_argument("tag", choices=[*TAGS.values(), "b10M"])
    p.add_argument("--file")
    p = sub.add_parser("arm")
    p.add_argument("cross", choices=sorted(CROSSES))
    p.add_argument("students")
    p.add_argument("--hours", type=float)
    sub.add_parser("mark").add_argument("hours", type=float)
    kw = vars(ap.parse_args())
    fn = kw.pop("cmd")
    if fn == "mark":
        print(mark(kw["hours"]))
        sys.exit(0)
    sys.exit({"register": register, "check": check, "bank": bank, "arm": arm}[fn](**kw))
