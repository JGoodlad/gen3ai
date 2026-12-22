"""AVG: what the averaged files compute, at the read pin, on stored positions. No game. A frozen record.

    cd <clean checkout at 15136b61> && PYTHONPATH=$PWD/src CUDA_VISIBLE_DEVICES="" python <this file>

Every file is loaded by the play tool's own strict loader (``main.h2h.arch._load_host``) on the CPU. Positions: the
32-row scan block of 60 numerics-check files, 20 a lineage (the first 20 by name in its X74 run dir): 1,920 positions of
training games. Win-target fields in those files are never used.

(a) the average of three copies of one file: identical logits, probabilities and values, bit for bit, and the same move.
(b) each average: every averaged tensor within one float32 rounding of an independent numpy mean; finite outputs; its
    move is legal at every position; it does not depend on ``ridealong.*`` (zeroed: identical outputs).
REPORTED: how often two files pick the same move, and the entropy.
"""
import copy
import glob
import json
import sys
from pathlib import Path

import numpy as np
import torch

from main.h2h.arch import _load_host
from main.h2h.play import check_core_flags, check_team_source, resolve_player

HERE = Path(__file__).resolve().parent
rec = json.loads((HERE / "averages.json").read_text())["averages"]
SELF = "/home/goodlad/gen3ai_archive/avg_2026-12-22/selftest/three_copies_s7371/three_copies_460M.zip"
torch.set_num_threads(3)


def load(p):
    r = resolve_player(p)
    check_core_flags(r)
    check_team_source(r)
    return _load_host(r).policy


parts = []
for a in rec:
    fs = sorted(glob.glob(str(Path(a["sources"][0]["path"]).parents[1] / "behaviour_violation_*_rows.npz")))[:20]
    for f in fs:
        with np.load(f) as z:
            parts.append({k[len("scan_obs__"):]: z[k] for k in z.files if k.startswith("scan_obs__")})
obs = {k: np.concatenate([p[k] for p in parts]) for k in parts[0]}
N = len(obs["action_mask"])
mask = obs["action_mask"].astype(bool)
print(f"{N} positions from {len(parts)} files; {int((mask.sum(1) > 1).sum())} with a choice")


def out(pol):
    lg, vs = [], []
    with torch.no_grad():
        for i in range(0, N, 256):
            t = {k: torch.as_tensor(v[i:i + 256]) for k, v in obs.items()}
            d = pol.get_distribution(t, action_masks=mask[i:i + 256])
            lg.append(d.distribution.logits.clone())
            vs.append(pol.predict_values(t).clone())
    return torch.cat(lg), torch.cat(vs)


ok = True


def check(name, cond):
    global ok
    ok &= bool(cond)
    print(("PASS  " if cond else "FAIL  ") + name)


ent = lambda lg: float(-(lg.exp() * lg.masked_fill(~torch.as_tensor(mask), 0)).sum(1).mean())
src = load(rec[0]["sources"][-1]["path"])
one, three = out(src), out(load(SELF))
check("(a) three copies of one file: logits bit-equal", torch.equal(one[0], three[0]))
check("(a) three copies of one file: values bit-equal", torch.equal(one[1], three[1]))
choice = torch.as_tensor(mask.sum(1) > 1)
for a in rec:
    pols = [load(s["path"]) for s in a["sources"]]
    avg = load(a["path"])
    sa, ss = avg.state_dict(), [p.state_dict() for p in pols]
    worst = 0.0
    for k, v in sa.items():
        if k.startswith("ridealong.") or not v.is_floating_point():
            continue
        m = np.mean([s[k].numpy().astype(np.float64) for s in ss], axis=0)
        worst = max(worst, float(np.max(np.abs(v.numpy() - m) / np.spacing(np.abs(m).astype(np.float32)))))
    check(f"(b) {a['id']}: every averaged tensor within one float32 rounding of numpy's mean (worst {worst:.2f} ulp)", worst <= 1.0)
    lg, val = out(avg)
    pr = lg.exp()
    check(f"(b) {a['id']}: finite probabilities and values", bool(torch.isfinite(pr).all() and torch.isfinite(val).all()))
    act = lg.argmax(1)
    check(f"(b) {a['id']}: its move is legal at every position", bool(mask[np.arange(N), act.numpy()].all()))
    z = copy.deepcopy(avg)
    with torch.no_grad():
        for k, v in z.state_dict().items():
            if k.startswith("ridealong."):
                v.zero_()
    lz, vz = out(z)
    check(f"(b) {a['id']}: zeroing ridealong.* changes no output", torch.equal(lz, lg) and torch.equal(vz, val))
    outs = [out(p)[0] for p in pols]
    vote = torch.stack([o.exp() for o in outs]).mean(0).argmax(1)
    agree = lambda x, y: 100 * float((x == y)[choice].float().mean())
    print(f"      {a['id']} REPORTED, {int(choice.sum())} positions with a choice: average = joint vote {agree(act, vote):.1f} %; "
          + "each checkpoint = joint vote " + " / ".join(f"{agree(o.argmax(1), vote):.1f}" for o in outs) + " %; 440M = 460M "
          + f"{agree(outs[0].argmax(1), outs[2].argmax(1)):.1f} %; entropy average {ent(lg):.3f}, checkpoints "
          + " / ".join(f"{ent(o):.3f}" for o in outs))
print("OUTPUT PROBE " + ("PASS" if ok else "FAIL"))
sys.exit(0 if ok else 1)
