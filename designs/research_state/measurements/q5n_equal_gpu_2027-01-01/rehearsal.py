"""The look tool's play and decide paths without a game: python rehearsal.py <a planned W> > rehearsal.log

1. every command `play` would run on the card, in order, with the runner replaced by a recorder (no process starts);
2. steps_50M read back from the eval ledger through this tool: Q5-N's committed U verdict, to 1e-9;
3. `decide` and `recheck` whole on that one public cross standing in for all seven (as X78's look_rehearsal.py did): Q5-N's numbers, the
   second `decide` refused, a missing cell INCONCLUSIVE.
"""
import json
import shutil
import sys
import tempfile
from pathlib import Path
from types import SimpleNamespace

import q5g_look as Q

LK, W = Q.LK, Path(sys.argv[1]).resolve()
with tempfile.TemporaryDirectory() as t:
    P = Path(t) / "play"
    shutil.copytree(W, P)
    seen = []
    LK.subprocess = SimpleNamespace(run=lambda argv, **kw: seen.append((argv, kw)) or SimpleNamespace(returncode=0), STDOUT=-2)
    LK.F.tree_problems = lambda *a: []
    assert LK.main(["play", "--work", str(P), "--device", "cuda"]) == 0
    games = [(a, k) for a, k in seen if "play-many" in a]
    assert len(games) == 18 and len(seen) == 36, (len(games), len(seen))
    reqs = [a[a.index("--request") + 1] for a, _ in games]
    assert len(set(reqs)) == 18 and all(r.startswith("b1fresh_q5g_") for r in reqs), reqs
    assert all(a[0].endswith("gpu_lock.sh") and a[a.index("--seed") + 1] == "0" and a[a.index("--pairs") + 1] == "500" for a, _ in games)
    assert all(k["cwd"] == str(LK.PLAY_TREE) and k["env"]["PYTHONPATH"] == str(LK.PLAY_TREE / "src") for _, k in games)
    print("play: 18 panel runs of 9 cells x 500 pairs =", 18 * 9 * 1000, "games, in order:", " ".join(r[len("b1fresh_q5g_"):] for r in reqs))
    print("one command:", " ".join(Path(x).name if x.startswith("/") else x for x in games[0][0]))

    look = json.loads((W / "steps_50M/look.json").read_text())
    D = Path(t) / "decide"
    for name in [f"{k}_{m}M" for m in Q.RULE.POINTS for k in ("gpu", "steps")] + ["yard"]:
        (D / name).mkdir(parents=True)
        (D / name / "look.json").write_text(json.dumps(dict(look, x78_panels=list(Q.X.PANELS if name == "steps_50M" else LK.U_PANELS))))
    shutil.copy(W / "plan.json", D / "plan.json")
    assert LK.main(["decide", "--work", str(D)]) == 0 and LK.main(["recheck", "--work", str(D)]) == 0 and LK.main(["decide", "--work", str(D)]) == 3
    got = json.loads((D / "result/verdict.json").read_text())
    want = json.loads((Q.Q5N / "record/look_50M/result/verdict.json").read_text())["views"]["U"]
    assert abs(got["D_steps"]["est"] - want["estimate_pp"]) < 1e-9 and abs(got["D_steps"]["lo"] - want["interval_pp"][0]) < 1e-9
    print(f"decide: steps_50M from the ledger gives U {got['D_steps']['est']:+.2f} [{got['D_steps']['lo']:+.2f}, {got['D_steps']['hi']:+.2f}], Q5-N's committed verdict")
    print("critic guard:", [(r["run"], round(r["raw_ece"], 4), round(r["recal_skill"], 4)) for r in got["REPORTED"]["critic_runs"]])
    inp = json.loads((D / "result/inputs.json").read_text())
    assert LK.decision(dict(inp, reasons=["gpu_40M: forum72: missing cell"]))["outcome"] == "INCONCLUSIVE"
print("REHEARSAL OK: no game was played")
