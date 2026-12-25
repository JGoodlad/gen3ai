"""X78's CPU smoke, read from its records (PREREG §10): python smoke_check.py [<smoke dir>] > smoke.log ; exit 0 iff all hold.
No win or evaluation figure is read, and no score of the play step."""
import io
import json
import sys
import zipfile
from pathlib import Path

import x78_guard as G
import x78_look as LK

W = Path(sys.argv[1] if len(sys.argv) > 1 else Path.home() / ".cache/gen3ai/x78_smoke")
RUN = W / "models/rb_x78smoke"
bad = []


def hold(ok, what):
    print(("ok      " if ok else "PROBLEM ") + what)
    if not ok:
        bad.append(what)


def tensors(path):
    import torch
    out = {}
    for member in ("policy.pth", "policy.optimizer.pth"):
        def walk(o, name):
            if torch.is_tensor(o):
                out[name] = o
            elif isinstance(o, dict):
                for k, v in o.items():
                    walk(v, f"{name}/{k}")
            elif isinstance(o, (list, tuple)):
                for i, v in enumerate(o):
                    walk(v, f"{name}/{i}")
        walk(torch.load(io.BytesIO(zipfile.ZipFile(path).read(member)), map_location="cpu", weights_only=False), member)
    return out


md = json.loads((RUN / "metadata.json").read_text())
hold(md["num_timesteps"] >= 16384, f"the filtered run reached step {md['num_timesteps']:,} over a kill and a restart")
hold(md["lineage"]["role"] == "fresh" and md["lineage"].get("fork_parent") is None, "its lineage is still FRESH")
hold([p["git_hash"] for p in md["pin_history"]] == [LK.load().pin], "one pin entry, the arm's pin")
got = G.lever(RUN, kept_rows=1024)
hold(not got, f"the lever guard over the kill and the restart (8 of 32 micro-batches of 128): {got or 'every update filtered'}")
child = (W / "logs/restart.childargv.txt").read_text().split()
hold((G.value(child, "--adv-filter-fraction"), G.value(child, "--grad-accum-steps")) == ("0.25", "8"),
     "main's launcher code hands the restart both of the lever's flags")
off = {who: W / f"models/rb_x78off_{who}" for who in ("pin", "arm")}
recs = {who: json.loads((p / "metadata.json").read_text()) for who, p in off.items()}
hold(recs["pin"]["pin_history"][0]["git_hash"] != recs["arm"]["pin_history"][0]["git_hash"], "the two unfiltered runs trained at two commits")
hold(recs["arm"]["cli_args"].get("adv_filter_fraction") == 1.0 and "adv_filter_fraction" not in recs["pin"]["cli_args"],
     "the arm's pin recorded the filter OFF (1.0); BOUNDARY-1's pin has no such flag")
a, b = (tensors(off[who] / "final_model.zip") for who in ("pin", "arm"))
same = sorted(a) == sorted(b) and all(a[k].dtype == b[k].dtype and a[k].shape == b[k].shape for k in a)
import torch  # noqa: E402
diff = [k for k in a if not torch.equal(a[k], b[k])] if same else ["the two finals hold different tensors"]
steps = [r["num_timesteps"] for r in recs.values()]
hold(not diff and steps[0] == steps[1], f"with the filter OFF the two commits train the same network: {len(a)} weight and optimizer tensors after "
     f"{steps[0]:,} steps, {len(diff)} differ" + (f" ({diff[:3]})" if diff else ", bit for bit"))
c = tensors(RUN / "final_model.zip")
hold(any(not torch.equal(a[k], c[k]) for k in a if k in c), "(and the comparison can fail: the filtered run's tensors differ)")
bad_run = G.lever(off["arm"], kept_rows=1024)
hold(bool(bad_run), "the lever guard REFUSES an unfiltered run")
status = (W / "smoke.status").read_text()
hold("play: exit 0" in status, "one engine at BOUNDARY-1's pin plays the filtered final against a banked 50M control file")
rows = sum(1 for _ in open(RUN / "value_sidecar/rows.jsonl"))
hold(rows > 1, f"the value sidecar the critic guard reads is written by a filtered run ({rows} lines)")
print("SMOKE-CHECK:", "OK" if not bad else f"{len(bad)} PROBLEM(S)")
sys.exit(0 if not bad else 3)
