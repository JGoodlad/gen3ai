"""Which H2 cells were played before, anywhere: by key (row file, reference, team source, schedule seed) over every ledger
root on the box, and by ROW equality (the pentanomial pair counts and the game-outcome digest when the row carries one).
    replay_check.py <out.json>"""
import collections, glob, gzip, json, sys
from pathlib import Path
from main.refcal import spec as SP

doc = SP.manifest("h2_xcal")
ROWS = {e["sha256"]: e["id"] for e in doc["calibrated"]}
REFS = {e["sha256"]: e["id"] for e in doc["references"]}
H2_ROOT = "/home/goodlad/gen3ai_archive/h2_xcal/_ledger"
roots = sorted(set(glob.glob("/home/goodlad/gen3ai_archive/*/_ledger") + glob.glob("/home/goodlad/gen3ai_archive/*/*/_ledger")
                   + ["/home/goodlad/dev/gen3ai/models/_ledger"]))


def rows_of(root):
    for f in sorted(glob.glob(root + "/rows/**/*.jsonl*", recursive=True)):
        if f.endswith(".tmp"):
            continue
        with (gzip.open(f, "rt") if f.endswith(".gz") else open(f)) as fh:
            for line in fh:
                if '"sha256"' not in line:
                    continue
                try:
                    r = json.loads(line)
                except ValueError:
                    continue
                p, o = (r.get("player") or {}).get("sha256"), (r.get("opponent") or {}).get("sha256")
                if p in ROWS and o in REFS:
                    yield r


def key(r):
    return (r["player"]["sha256"], r["opponent"]["sha256"], str((r.get("regime") or {}).get("team_source")),
            (r.get("seed") or {}).get("schedule_seed"), (r.get("seed") or {}).get("batch", r.get("batch")))


def body(r):
    pr = r.get("pairs") or {}
    dig = next((r[k] for k in ("outcome_digest", "games_digest", "digest") if k in r), None)
    return {"n_pairs": pr.get("n_pairs"), "counts": pr.get("counts") or pr.get("pair_counts") or pr.get("pentanomial"),
            "cycle_seed": (r.get("seed") or {}).get("cycle_seed"), "digest": dig, "wld": r.get("counts")}


mine = {key(r): body(r) for r in rows_of(H2_ROOT)}
out = {"h2_rows": len(mine), "row_fields": None, "roots": {}}
out["row_fields"] = sorted(next(rows_of(H2_ROOT)).keys())
for root in roots:
    if root == H2_ROOT or "h2_xcal" in root:
        continue
    same_key = same_body = other_seed_or_panel = 0
    ids, diff = collections.Counter(), []
    for r in rows_of(root):
        k = key(r)
        if k in mine:
            same_key += 1
            ids[ROWS[k[0]].split("_")[0]] += 1
            if body(r) == mine[k]:
                same_body += 1
            else:
                diff.append([ROWS[k[0]], REFS[k[1]], k[2]])
        else:
            other_seed_or_panel += 1
    if same_key or other_seed_or_panel:
        out["roots"][root] = {"rows_with_an_h2_cell_key": same_key, "of_which_equal_rows": same_body,
                              "by_family": dict(ids), "differing_cells": diff,
                              "rows_of_h2_files_under_another_seed_or_team_source": other_seed_or_panel}
out["roots_scanned"] = roots
json.dump(out, open(sys.argv[1], "w"), indent=1)
print(json.dumps({k: v for k, v in out.items() if k != "roots_scanned"}, indent=1)[:3500])
