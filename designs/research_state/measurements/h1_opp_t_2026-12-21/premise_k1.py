"""H1 OPP-T premise (K1): how far does T = 0.5 move a nominated final's sampled play from T = 1?

Input: the banked in-loop eval traces of X74's three round-4 lineages (the trainee's own logits and
legal mask at each of its decisions; policy at the named eval step). No game is played, no model is
loaded. For a state with legal-action distribution p (T = 1), the T = 0.5 distribution is p^2 / sum p^2.
Reported per state set: the own-argmax rate E[p_max] at each T, the mean entropy at each T, the share
of decisions with one legal action, and the share of decisions whose sampled action differs from the
argmax (1 - own-argmax rate). Traces are LOSS-ENRICHED by the trainer's quota; the outcome-weighted
rows re-weight each trace by battles_of_its_outcome / traces_of_its_outcome per opponent.
"""
import glob, json, os, sys
import numpy as np

MODELS = "/home/goodlad/dev/gen3ai/models"
RUNS = ["rb_x74_swapdose_s7371", "rb_x74_swapdose_s7372", "rb_x74_swapdose_s7373"]
STEPS = sys.argv[1:] or ["LAST"]

def dists(logits, mask):
    x = np.where(mask, logits.astype(np.float64), -np.inf)
    x = x - x.max(axis=1, keepdims=True)
    p = np.exp(x); p /= p.sum(axis=1, keepdims=True)
    q = p ** 2; q /= q.sum(axis=1, keepdims=True)
    return p, q

def ent(p):
    with np.errstate(divide="ignore", invalid="ignore"):
        return -np.where(p > 0, p * np.log(p), 0.0).sum(axis=1)

def collect(run, step_dir, kinds):
    rows = []  # (p, q, weight, nlegal, acted_is_argmax)
    man = json.load(open(os.path.join(step_dir, "eval_manifest.json")))
    sel = man["selection"]["opponents"]
    for opp in sorted(os.listdir(step_dir)):
        d = os.path.join(step_dir, opp)
        if not os.path.isdir(d) or not any(opp.startswith(k) for k in kinds):
            continue
        s = sel.get(opp, {})
        n_w, n_d = s.get("battles_won", 0), s.get("battles_drawn", 0) or 0
        n_l = s.get("battles_played", 0) - n_w - n_d
        files = sorted(glob.glob(os.path.join(d, "*_states.npz")))
        cnt = {"win": 0, "loss": 0, "draw": 0}
        for f in files:
            cnt[os.path.basename(f).split("_")[0]] += 1
        tot = {"win": n_w, "loss": n_l, "draw": n_d}
        for f in files:
            o = os.path.basename(f).split("_")[0]
            z = np.load(f)
            hs = z["has_state"].astype(bool)
            if not hs.any():
                continue
            lg, mk, ac = z["logits"][hs], z["action_mask"][hs], z["actions"][hs]
            ok = mk.any(axis=1)
            lg, mk, ac = lg[ok], mk[ok], ac[ok]
            p, q = dists(lg, mk)
            w = (tot[o] / cnt[o]) if cnt[o] else 0.0
            rows.append((p, q, np.full(len(p), w), mk.sum(axis=1), ac == p.argmax(axis=1)))
    if not rows:
        return None
    return [np.concatenate([r[i] for r in rows]) for i in range(5)]

def report(name, P, Q, W, NL, GREEDY):
    out = {}
    for label, w in (("unweighted", np.ones(len(P))), ("outcome-weighted", W)):
        w = w / w.sum()
        pm, qm = P.max(axis=1), Q.max(axis=1)
        multi = NL > 1
        wm = w[multi] / w[multi].sum()
        out[label] = dict(
            n=int(len(P)), forced_share=float(w[~multi].sum()),
            argmax_T1=float((w * pm).sum()), argmax_T05=float((w * qm).sum()),
            argmax_T1_unforced=float((wm * pm[multi]).sum()), argmax_T05_unforced=float((wm * qm[multi]).sum()),
            H_T1=float((w * ent(P)).sum()), H_T05=float((w * ent(Q)).sum()),
            share_pmax_ge_095=float((w * (pm >= 0.95)).sum()), share_pmax_lt_060=float((w * (pm < 0.60)).sum()),
            trainee_played_argmax=float((w * GREEDY).sum()))
    print(name)
    for label, d in out.items():
        print(f"  {label:17s} n={d['n']:6d} forced={d['forced_share']:.3f} | own-argmax T=1 {d['argmax_T1']:.4f} -> T=0.5 {d['argmax_T05']:.4f}"
              f" | unforced {d['argmax_T1_unforced']:.4f} -> {d['argmax_T05_unforced']:.4f} | H {d['H_T1']:.3f} -> {d['H_T05']:.3f} nats"
              f" | p_max>=0.95: {d['share_pmax_ge_095']:.3f}  p_max<0.60: {d['share_pmax_lt_060']:.3f} | eval trainee played argmax {d['trainee_played_argmax']:.3f}")
    return out

allres = {}
for kinds, kname in ((("sentinel",), "sentinel games (pool snapshots)"), (("",), "all eval opponents")):
    pooled = []
    for run in RUNS:
        steps = sorted(os.listdir(os.path.join(MODELS, run, "eval_traces")))
        use = steps[-int(os.environ.get("K1_CYCLES", "3")):] if STEPS == ["LAST"] else STEPS
        acc = [collect(run, os.path.join(MODELS, run, "eval_traces", s), kinds) for s in use]
        acc = [a for a in acc if a is not None]
        cat = [np.concatenate([a[i] for a in acc]) for i in range(5)]
        allres[f"{kname} | {run}"] = report(f"{kname} | {run} | cycles {use[0]}..{use[-1]}", *cat)
        pooled.append(cat)
    cat = [np.concatenate([a[i] for a in pooled]) for i in range(5)]
    allres[f"{kname} | pooled"] = report(f"{kname} | three lineages pooled", *cat)
json.dump(allres, open(os.environ.get("K1_OUT", "premise_k1.json"), "w"), indent=1)
