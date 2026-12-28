"""GROW-1 (PREREG §5.2, §10.3): archive copies of the files that live only in ``models/``: X76's 510M and 530M checkpoints (the
control at equal GPU hours) and the fifteen pool snapshots the students play. COPY ONLY: nothing under models/ is written.

    python archive_copies.py copy      # refuses if the disk would end under 40 GB free; an existing equal copy is kept
    python archive_copies.py check     # re-hashes every copy against files_draft.json; exit 1 on any difference

A copied file must equal the sha256 of files_draft.json, before AND after the copy, at the source and at the copy. A control
checkpoint is archived as ``final_model.zip`` with X72's ``finals.json`` beside it, the form main.refcal.spec reads."""
import json
import os
import shutil
import sys
import time
from pathlib import Path

from make_argv import FILES, sha

ROOT = Path("/home/goodlad/gen3ai_archive/grow1_2026-12-24/banked_files")
FLOOR_BYTES = 40 * 10 ** 9


def plan():
    """[(entry, source, copy, [(side source, side copy)])]"""
    out = []
    for e in json.loads(FILES.read_text())["files"]:
        src = Path(e["path"])
        if e["role"] == "opponent":
            d = ROOT / "opponents" / src.parent.parent.name
            out.append((e, src, d / src.name, [(src.parent / "model_config.json", d / "model_config.json")]))
        elif e["role"] in ("control_510M", "control_530M"):
            d, run = ROOT / e["role"] / src.parent.parent.name, src.parent.parent
            out.append((e, src, d / "final_model.zip", [
                (src.with_suffix(".json"), d / "final_model.json"), (src.with_suffix(".magnet.pt"), d / "final_model.magnet.pt"),
                (run / "model_config.json", d / "model_config.json"), (run / "metadata.json", d / "run_metadata_at_620M.json")]))
    if len(out) != 21:
        sys.exit(f"{FILES}: {len(out)} files to archive, not 21")
    return out


def put(src, dst, want=None):
    before = sha(src)
    if want and before != want:
        sys.exit(f"{src} hashes to {before}, files_draft.json says {want}: nothing more was copied")
    if not dst.exists():
        dst.parent.mkdir(parents=True, exist_ok=True)
        part = dst.with_name(dst.name + ".part")
        shutil.copy2(src, part)
        os.replace(part, dst)
    if not before == sha(src) == sha(dst):
        sys.exit(f"{dst} is not the bytes of {src}")
    return before


def copy():
    todo = plan()
    need = sum(s.stat().st_size for _e, src, dst, side in todo for s, d in [(src, dst), *side] if not d.exists())
    ROOT.mkdir(parents=True, exist_ok=True)
    free = shutil.disk_usage(ROOT).free
    print(f"to copy {need / 1e9:.2f} GB; free {free / 1e9:.1f} GB; after {(free - need) / 1e9:.1f} GB")
    if free - need < FLOOR_BYTES:
        sys.exit("the disk would end under 40 GB free: nothing was copied")
    rows = []
    for e, src, dst, side in todo:
        digest = put(src, dst, e["sha256"])
        files = {dst.name: {"sha256": digest, "bytes": dst.stat().st_size}}
        for s, d in side:
            files[d.name] = {"sha256": put(s, d), "bytes": d.stat().st_size}
        if e["role"].startswith("control"):
            rec = {"schema": "x72_finals_v1", "run": src.parent.parent.name, "seed": 7380 + e["lineage"], "step": e["step"], "source_dir": str(src),
                   "note": "a PERIODIC checkpoint, archived under a final's name: the run went on to 620M; its magnet and sidecar are beside it",
                   "archived_at": time.strftime("%Y-%m-%dT%H:%M:%S+00:00", time.gmtime()), "files": files}
            if not (dst.parent / "finals.json").exists():
                (dst.parent / "finals.json").write_text(json.dumps(rec, indent=1) + "\n")
        rows.append({"role": e["role"], "lineage": e["lineage"], "step": e["step"], "source": str(src), "copy": str(dst), "sha256": digest})
    (ROOT / "archive.json").write_text(json.dumps({"schema": "grow1_banked_files_v1", "files": rows}, indent=1) + "\n")
    return check()


def check():
    bad = [str(dst) for e, _src, dst, _side in plan() if not dst.is_file() or sha(dst) != e["sha256"]]
    print(f"{21 - len(bad)} of 21 archive copies hash as registered" + (": BAD " + ", ".join(bad) if bad else ""))
    return 1 if bad else 0


if __name__ == "__main__":
    sys.exit({"copy": copy, "check": check}[sys.argv[1]]())
