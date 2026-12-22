import json, glob, sys, os
import numpy as np
S = sys.argv[1]
def load(f):
    return [json.loads(l) for l in open(f)] if os.path.isfile(f) else []
out = {}
for f in sorted(glob.glob(S + "/search/*.jsonl")):
    rows = load(f); name = os.path.basename(f)[:-6]
    err = [r for r in rows if "error" in r]
    ok = [r for r in rows if "search" in r]
    se = [r for r in ok if r["search"]["searched"]]
    ex = [r for r in ok if r["search"].get("why") == "excluded"]
    dev = [r for r in se if r["search"]["deviation"]]
    live_s = [r for r in ok if r["live_searched"]]
    d = {"n": len(rows), "errors": len(err), "searched": len(se), "excluded": len(ex),
         "departures": len(dev), "departure_rate": round(len(dev) / max(1, len(se)), 4),
         "cpu_s_mean_searched": round(float(np.mean([r["search"]["cpu_s"] for r in se])), 3) if se else None,
         "cpu_s_median_searched": round(float(np.median([r["search"]["cpu_s"] for r in se])), 3) if se else None,
         "playout_cpu_mean": round(float(np.mean([r["search"]["playout_cpu_s"] for r in se])), 3) if se else None,
         "world_cpu_mean": round(float(np.mean([r["search"]["world_cpu_s"] for r in se])), 3) if se else None,
         "cpu_s_mean_excluded": round(float(np.mean([r["search"]["cpu_s"] for r in ex])), 3) if ex else None,
         "argmax_equals_live_pstar": sum(int(r["pi_argmax"] == r["live_pi_argmax"]) for r in ok)}
    if any("mismatch_fields" in r for r in rows):
        d["identity_states"] = sum(1 for r in rows if "mismatch_fields" in r)
        d["identity_mismatching_states"] = sum(1 for r in rows if r.get("mismatch_fields"))
        from collections import Counter
        d["mismatch_fields"] = dict(Counter(x for r in rows for x in (r.get("mismatch_fields") or [])))
    # anchor cost at the search's own pick vs pi's top, and the Q lead
    if se:
        lam = 0.015
        gaps = []
        for r in se:
            lp = r["search"]["log_pi"]; v = sorted(lp.values())
            gaps.append(v[-1] - v[-2])
        d["loggap_median"] = round(float(np.median(gaps)), 3)
        qlead = []
        for r in se:
            q = r["search"]["q"]; top = str(r["pi_argmax"])
            qlead.append(max(q.values()) - q[top])
        d["qhat_lead_best_over_top_mean"] = round(float(np.mean(qlead)), 4)
        d["qhat_lead_q50_75_90"] = [round(float(x), 4) for x in np.quantile(qlead, [.5, .75, .9])]
        d["qhat_sd_over_actions_mean"] = round(float(np.mean([np.std(list(r["search"]["q"].values())) for r in se])), 4)
        d["argmaxQ_departure_rate"] = round(float(np.mean([max(r["search"]["q"], key=lambda a: r["search"]["q"][a]) != str(r["pi_argmax"]) for r in se])), 4)
        d["root_v_mean"] = round(float(np.mean([r["search"]["root_v"] for r in se])), 4)
    out[name] = d
    print(name, json.dumps(d))
# paired cpu ratio finals vs pstar at 151 on common searched keys
ps = {r["key"]: r for r in load(S + "/search/p151_pstar.jsonl") if r.get("search", {}).get("searched")}
for lab in ("nom_s7371", "nom_s7372", "nom_s7373"):
    fs = {r["key"]: r for r in load(S + f"/search/p151_{lab}.jsonl") if r.get("search", {}).get("searched")}
    common = sorted(set(ps) & set(fs))
    if common:
        a = np.array([fs[k]["search"]["cpu_s"] for k in common]); b = np.array([ps[k]["search"]["cpu_s"] for k in common])
        pa = np.array([fs[k]["search"]["playout_cpu_s"] for k in common]); pb = np.array([ps[k]["search"]["playout_cpu_s"] for k in common])
        print(lab, "common searched states", len(common), "cpu ratio of sums %.3f" % (a.sum() / b.sum()), "playout cpu ratio %.3f" % (pa.sum() / pb.sum()),
              "departure: final %.3f pstar@151 %.3f" % (np.mean([fs[k]["search"]["deviation"] for k in common]), np.mean([ps[k]["search"]["deviation"] for k in common])))
json.dump(out, open(S + "/search_stats.json", "w"), indent=1)
