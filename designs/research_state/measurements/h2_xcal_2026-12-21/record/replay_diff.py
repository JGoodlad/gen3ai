"""For the cells replay_check.py found under an H2 key in another root: pairs, and how far the two rows' scores are apart."""
import importlib.util, json, sys, collections
spec = importlib.util.spec_from_file_location("rc", "/home/goodlad/gen3ai_archive/h2_xcal/replay_check.py")
sys.argv = ["x", "/dev/null"]
import io, contextlib
rc = importlib.util.module_from_spec(spec)
with contextlib.redirect_stdout(io.StringIO()):
    spec.loader.exec_module(rc)
def score(r):
    c = r.get("counts") or {}
    g = c.get("w", 0) + c.get("l", 0) + c.get("d", 0)
    return 100.0 * (c.get("w", 0) + 0.5 * c.get("d", 0)) / g if g else None
mine = {rc.key(r): r for r in rc.rows_of(rc.H2_ROOT)}
print("count fields:", sorted((next(iter(mine.values())).get("counts") or {}).keys()), "| pairs fields:", sorted((next(iter(mine.values())).get("pairs") or {}).keys()))
for root in ("/home/goodlad/gen3ai_archive/g1_refcal/_ledger", "/home/goodlad/dev/gen3ai/models/_ledger"):
    n = eq = 0; diffs = []; pairs = collections.Counter(); labels = collections.Counter(); panels = collections.Counter()
    for r in rc.rows_of(root):
        k = rc.key(r)
        if k not in mine: continue
        n += 1; pairs[(r.get("pairs") or {}).get("n_pairs")] += 1; labels[(r.get("request") or {}).get("id")] += 1; panels[k[2][:30]] += 1
        a, b = score(r), score(mine[k])
        if (r.get("pairs") or {}).get("n_pairs") == (mine[k].get("pairs") or {}).get("n_pairs"):
            if rc.body(r) == rc.body(mine[k]): eq += 1
            else: diffs.append(round(abs(a - b), 2))
    print(f"{root}: rows under an H2 key {n}; pairs a row {dict(pairs)}; requests {dict(labels)}; equal rows {eq}; "
          f"same-pairs rows that differ {len(diffs)}, |score difference| pp {sorted(diffs)}")
