"""Q5-G's one look: X78's look tool (../x78_adv_filter_2026-12-25/x78_look.py, its rule x78_rule.py and its critic guard, all
imported UNCHANGED) with Q5-N's three banked five-pass runs in the arm's place. No training.

    python q5g_look.py plan    --out <W>                  # CPU: the kit's guards on every file, rho, one folder a cross; exit 3 = REFUSED
    python q5g_look.py fresh   --work <W>                 # CPU: no planned cell has a row in the eval ledger (prints counts only)
    python q5g_look.py load    --work <W>                 # CPU, from the PLAY pin: every file builds and loads; no game
    python q5g_look.py play    --work <W> --device cuda [--only <cross>]    # the card, inside the lease; resumable
    python q5g_look.py decide  --work <W>                 # ONCE
    python q5g_look.py recheck --work <W>

WHAT DIFFERS FROM X78, and nothing else does:
  the arm        Q5-N's committed arm file; it trained at the control's own pin, so the kit's cross-run guard runs whole (no waiver)
                 and there is no filter guard (the lever `--n-epochs 5 --lr 6e-4` is held by the kit's lever check and check-run)
  the names      requests and ledger families of their own (card `q5g`)
  steps_50M      ALREADY PLAYED: Q5-N's 50M look. Its committed look.json is read from the ledger, never replayed (the same files and
                 schedule seed would be the same games); `plan` first shows that its six files are this plan's, by sha256
  rho            must put the control at 21, 28 and 35M, the registered files; any other answer refuses
"""
import dataclasses
import gzip
import json
import subprocess
import sys
from pathlib import Path

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE.parent / "x78_adv_filter_2026-12-25"))
import x78_look as LK  # noqa: E402

F, FR, X, RULE = LK.F, LK.FR, LK.X, LK.RULE
Q5N = HERE.parent / "q5n_epochs_fresh_2026-11-20"
CONTROL_AT = {"30": 21_000_000, "40": 28_000_000, "50": 35_000_000}
RULE_TEXT = ("q5n_equal_gpu_2027-01-01/PREREG.md: Q5-N's five-pass runs against BOUNDARY-1's control on panel {p}, {n} mirrored pairs "
             "a cell; decided by x78_rule.py on U, never by b1_fresh_cell")


def write(out, doc, panels, tag):
    """x78_look.write under this read's own request names."""
    for p in X.PANELS:
        doc["names"][p]["request"], doc["names"][p]["rule"] = f"b1fresh_q5g_{tag}_{p}", RULE_TEXT.format(p=p, n=X.PAIRS[p])
    doc["x78_cross"], doc["x78_panels"] = tag, list(panels)
    out.mkdir(parents=True, exist_ok=True)
    (out / "cells_plan.json").write_text(json.dumps(doc["cells"], indent=1))
    (out / "look.json").write_text(json.dumps(doc, indent=1, default=str))


LK.ARM_TREE = LK.PLAY_TREE
LK.load = lambda path=None: dataclasses.replace(F.load_arm(Q5N / "fresh_arm_q5n.json"), card="q5g")
LK.write = write
LK.waived_cross = lambda spec, facts, where: F.cross_problems(spec, facts)
LK.waiver_record = lambda spec: {"none": "the arm trained at the control's pin"}
LK.G.lever = lambda run_dir: []


def files(doc):
    return {s: [(f["run"], f["steps"], f["sha256"]) for f in doc["runs"][s]] for s in FR.SIDES}


def after_plan(out):
    """The registered control files, and Q5-N's played look in steps_50M's place."""
    got = json.loads((out / "plan.json").read_text())["control_steps"]
    if got != CONTROL_AT:
        raise LK.Refused(f"rho puts the control at {got}, not the registered {CONTROL_AT}")
    d = out / "steps_50M"
    mine, banked = json.loads((d / "look.json").read_text()), json.loads((Q5N / "record/look_50M/look.json").read_text())
    if files(mine) != files(banked) or mine["cells"] != banked["cells"]:
        raise LK.Refused("Q5-N's 50M look did not read this plan's files")
    banked["x78_cross"], banked["x78_panels"] = "steps_50m (Q5-N's own look)", list(X.PANELS)
    (d / "look.json").write_text(json.dumps(banked, indent=1))
    (d / "played").write_text("2026-11-25, Q5-N\n")
    for c in LK.crosses(out):
        f = files(json.loads((c / "look.json").read_text()))
        print(f"{c.name:10s} arm {[s for _, s, _ in f[FR.FRESH]]} control {[s for _, s, _ in f[FR.BANKED]]}" + (" already played" if (c / "played").exists() else ""))


def fresh(work):
    """Count the ledger rows that hold a planned, unplayed pair of files. Identities only: no score is read or printed."""
    want = {}
    for c in LK.crosses(work):
        if not (c / "played").exists():
            f = files(json.loads((c / "look.json").read_text()))
            want.update({frozenset((a[2], b[2])): c.name for a in f[FR.FRESH] for b in f[FR.BANKED]})
    shas, n, hits = {s for k in want for s in k}, 0, []
    for p in sorted((F._models() / "_ledger" / "rows").rglob("*.jsonl*")):
        for ln in (gzip.open(p, "rt") if p.suffix == ".gz" else p.open()):
            n += 1
            got = {s for s in shas if s in ln}
            hits += [want[k] for k in want if k <= got]
    print(f"{len(want)} planned pairs of files; {n} ledger rows scanned; {len(hits)} hold one" + (f": {sorted(set(hits))}" if hits else ""))
    return 3 if hits or not n else 0


LOADER = """
import json, sys
from main.h2h import many as M
cells = json.load(open(sys.argv[1]))
M.preflight(M.resolve_cells(cells), print)
print("LOADS", len({z for c in cells for z in c}), "files,", len(cells), "cells")
"""


def main(argv=None):
    argv = list(sys.argv[1:] if argv is None else argv)
    if argv[:1] in (["fresh"], ["load"]) and len(argv) == 3 and argv[1] == "--work":
        work = Path(argv[2]).resolve()
        if argv[0] == "fresh":
            return fresh(work)
        for c in LK.crosses(work):
            r = subprocess.run([sys.executable, "-c", LOADER, str(c / "cells_plan.json")], cwd=LK.PLAY_TREE, capture_output=True, text=True,
                               env=dict(LK.os.environ, PYTHONPATH=str(LK.PLAY_TREE / "src"), CUDA_VISIBLE_DEVICES=""), check=False)
            print(c.name, r.stdout.strip().splitlines()[-1] if r.returncode == 0 else "FAILED\n" + r.stderr[-1500:])
            if r.returncode:
                return 3
        return 0
    rc = LK.main(argv)
    if rc == 0 and argv[0] == "plan":
        try:
            after_plan(Path(argv[argv.index("--out") + 1]))
        except LK.Refused as e:
            print(f"REFUSED: {e}", file=sys.stderr)
            return 3
    return rc


if __name__ == "__main__":
    sys.exit(main())
