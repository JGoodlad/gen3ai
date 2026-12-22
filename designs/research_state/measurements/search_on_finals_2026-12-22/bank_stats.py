"""Outcome-blind read of S'-HONEST's banked searched records (P*): the anchor's bite. Opens search_decisions.jsonl only."""
import json, sys, glob, os
import numpy as np
cells = os.path.expanduser("~/gen3ai_archive/sprime_honest_play_2026-11-06/anchor/u/pstar_s/cells")
LAM = 0.015
rows = []
seen = set()
for d in sorted(glob.glob(cells + "/*")):
    if ".partial." in d: continue
    f = d + "/search_decisions.jsonl"
    if not os.path.isfile(f): continue
    panel = os.path.basename(d).split("__")[1]
    for l in open(f):
        try: r = json.loads(l)
        except Exception: continue
        if not r.get("searched"): continue
        if r["key"] in seen: continue
        seen.add(r["key"])
        acts = sorted(r["q"], key=int)
        q = np.array([r["q"][a] for a in acts]); lp = np.array([r["log_pi"][a] for a in acts])
        top = acts.index(str(r["pi_argmax"])); pick = acts.index(str(r["played"]))
        rows.append((panel, r["turn"], len(acts), q, lp, top, pick, r["cpu_s"], r.get("playout_cpu_s", 0.0), r.get("world_cpu_s", 0.0), r["spent"]))
print("searched records", len(rows))
dev = np.array([t != p for (_, _, _, _, _, t, p, *_r) in rows])
print("departure rate", dev.mean())
ent = np.array([-(np.exp(lp) * lp).sum() for (_, _, _, _, lp, *_r) in rows])
topp = np.array([np.exp(lp[t]) for (_, _, _, _, lp, t, *_r) in rows])
def gap(lp):
    s = np.sort(lp); return s[-1] - s[-2]
lg = np.array([gap(lp) for (_, _, _, _, lp, *_r) in rows])
qs = lambda x: [round(float(v), 4) for v in np.quantile(x, [.1, .25, .5, .75, .9])]
print("P* at searched decisions: entropy mean", ent.mean().round(4), "q", qs(ent))
print("  top prob mean", topp.mean().round(4), "q", qs(topp), "share top>=0.99", (topp >= .99).mean().round(4))
print("  loggap(top-second) mean", lg.mean().round(4), "q", qs(lg))
# departure rate by top-prob bin
for lo, hi in ((0, .5), (.5, .8), (.8, .95), (.95, .99), (.99, .999), (.999, 1.01)):
    m = (topp >= lo) & (topp < hi)
    print(f"  top prob [{lo},{hi}): share {m.mean():.4f} departure {dev[m].mean() if m.any() else float('nan'):.4f}")
# Q margin: best-Q action's lead over the policy top, and the anchor it must beat
qm = np.array([q.max() - q[t] for (_, _, _, q, lp, t, p, *_r) in rows])
print("Qhat lead of the best-Q action over pi's top: mean", qm.mean().round(4), "q", qs(qm), "share>0", (qm > 0).mean().round(4))
qsd = np.array([q.std() for (_, _, _, q, *_r) in rows])
print("Qhat spread over legal actions (sd): mean", qsd.mean().round(4), "q", qs(qsd))
dq = np.array([q[p] - q[t] for (_, _, _, q, lp, t, p, *_r) in rows])[dev]
dl = np.array([LAM * (lp[t] - lp[p]) for (_, _, _, q, lp, t, p, *_r) in rows])[dev]
print("at departures: Q margin q", qs(dq), " anchor cost lam*dlogpi q", qs(dl), " prob of the picked action q", qs(np.array([np.exp(lp[p]) for (_, _, _, q, lp, t, p, *_r) in rows])[dev]))
# counterfactual pick with P*'s own Qhat: lambda scaled, and the policy sharpened (logits x s)
def rate(lam, s):
    n = 0
    for (_, _, _, q, lp, t, p, *_r) in rows:
        l2 = s * lp; l2 = l2 - np.log(np.exp(l2 - l2.max()).sum()) - l2.max()
        sc = q + lam * l2
        n += int(sc.argmax() != t)
    return n / len(rows)
for lam in (0.0, 0.0075, 0.015, 0.03, 0.06, 0.12):
    print(f"  counterfactual departure rate, P*'s Qhat, lambda {lam}: {rate(lam, 1.0):.4f}")
for s in (1.0, 1.5, 2.0, 3.0, 5.0):
    print(f"  counterfactual departure rate, P*'s Qhat, lambda 0.015, logits x {s}: {rate(LAM, s):.4f}")
cpu = np.array([r[7] for r in rows]); po = np.array([r[8] for r in rows]); wc = np.array([r[9] for r in rows]); sp = np.array([r[10] for r in rows])
print("cpu_s per searched decision mean", cpu.mean().round(3), "median", np.median(cpu).round(3), "playout_cpu mean", po.mean().round(3), "world_cpu mean", wc.mean().round(3), "spent mean", sp.mean().round(2), "playout cpu per playout", (po.sum() / sp.sum()).round(4))
by = {}
for r in rows: by.setdefault(r[0], []).append(r[5] != r[6])
print({k: round(float(np.mean(v)), 4) for k, v in by.items()})
