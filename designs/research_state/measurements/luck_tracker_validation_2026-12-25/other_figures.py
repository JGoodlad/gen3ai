"""The figures of designs/tools/luck_tracker.md that `main.luck.validate stats` does not print, read off the stored
records only: the two-factor correction on the held-out set, how the stated range covers the hidden-sets distance, the
expected estimate's timing and noise, and the free version. A frozen record.

    python other_figures.py ~/.cache/gen3ai/luck_tracker > other_figures.json
"""
import json
import sys
from pathlib import Path

import numpy as np

D = Path(sys.argv[1]).expanduser()


def rows(*names):
    return [json.loads(ln) for n in names for ln in (D / n).read_text().splitlines()]


def boot(groups, fn, n=2000, seed=20261225):
    rng = np.random.default_rng(seed)
    ug = np.unique(groups)
    at = {g: np.flatnonzero(groups == g) for g in ug}
    v = [fn(np.concatenate([at[g] for g in rng.choice(ug, size=len(ug), replace=True)])) for _ in range(n)]
    return [round(float(np.percentile(v, q)), 4) for q in (2.5, 97.5)]


out = {}
# 1. the withdrawn correction (0.5 for turns 1 to 5, 0.85 after) on the held-out games
held = [r for r in rows("truth_heldout_0.jsonl", "truth_heldout_1.jsonl") if r.get("ok")]
x = np.array([sum(s["luck"] * (0.5 if s["turn"] <= 5 else 0.85) for s in r["res"]["steps"]) for r in held])
y = np.array([r["res"]["result"] - r["res"]["ledger"]["start"] for r in held])
g = np.array([r["path"] for r in held])


def slope(i):
    return float(np.cov(x[i], y[i])[0, 1] / np.var(x[i], ddof=1))


out["heldout_slope_on_two_factor_luck"] = [round(slope(np.arange(len(x))), 4), *boot(g, slope)]

# 2. does the stated range (spread across the sampled teams, plus the dice) cover the distance to the known-teams answer?
hid = {(r["path"], r["side"]): r["res"] for r in rows("hidden_0.jsonl", "hidden_1.jsonl") if r.get("ok")}
tru = {(r["path"], r["side"]): r["res"] for r in rows("truth_0.jsonl", "truth_1.jsonl") if r.get("ok")}
z = []
for k, h in hid.items():
    t = tru.get(k)
    if t is None or not (h["ledger"]["complete"] and t["ledger"]["complete"]):
        continue
    names = sorted({w for s in h["steps"] for w in s["by_world"]})
    tot = {w: sum(s["by_world"].get(w, float(np.mean(list(s["by_world"].values())))) for s in h["steps"] if s["by_world"]) for w in names}
    sd = float(np.sqrt(np.var(list(tot.values()), ddof=1) + h["luck"]["se_dice"] ** 2 + t["luck"]["se_dice"] ** 2))
    z.append((h["luck"]["total"] - t["luck"]["total"]) / sd)
za = np.array(z)
out["hidden_distance_over_stated_sd"] = {"pairs": len(za), "variance": round(float(za.var(ddof=1)), 4),
                                         "share_inside_1.64": round(float((np.abs(za) <= 1.64).mean()), 4)}
share = [r["steps_covered"] / r["steps_total"] for r in hid.values()]
out["hidden_coverage"] = {"seat_games": len(share), "full": sum(s == 1 for s in share),
                          "partly_lowest_highest": [round(min(s for s in share if s < 1), 3), round(max(s for s in share if s < 1), 3)]}

# 3. the expected next estimate: time and noise per decision, the four parts
ex = rows("expect_timing.jsonl")
ok = [r for r in ex if r["usable"]]


def q(key, scale=1.0, sel=ok):
    v = np.array([r[key] for r in sel]) * scale
    return {"median": round(float(np.median(v)), 3), "p90": round(float(np.percentile(v, 90)), 3), "max": round(float(v.max()), 3)}


J = np.array([max(1, r["worlds"]) for r in ok])
se_e = 100 * np.sqrt(np.array([r["e_pick_sd_states"] for r in ok]) ** 2 / J)
se_d = 100 * np.sqrt(np.array([r["diff_sd_states"] for r in ok]) ** 2 / J)
dep = [r for r in ok if not r["agreed"]]
out["expected_estimate"] = {
    "games": len({r["path"] for r in ex}), "decisions": len(ex), "usable": len(ok), "build_s": q("build_s"), "play_s": q("play_s"),
    "se_of_E_points": [round(float(np.percentile(se_e, p)), 2) for p in (50, 90)],
    "se_of_a_difference_points": [round(float(np.percentile(se_d, p)), 2) for p in (50, 90)],
    "sd_points": {k: round(100 * float(np.std([r[k] for r in ok if r.get(k) is not None])), 1) for k in ("drift", "theirs", "dice")},
    "choice_sd_points_on_departures": round(100 * float(np.std([r["choice"] for r in dep])), 1),
    "departures": len(dep), "departures_where_the_choice_was_favoured": sum(r["choice"] > 0 for r in dep)}

# 4. the free version: the next estimate minus today's, by whether the pick was played
fr = rows("free_version.jsonl")
a = np.array([[i, *r] for i, d in enumerate(fr) for r in d["rows"]])
gi = np.array([d["path"] for d in fr])[a[:, 0].astype(int)]
out["free_version"] = {"seat_games": len(fr), "games": len(set(gi)), "decisions": len(a)}
for name, m in (("pick_played", a[:, 4] == 1), ("departed", a[:, 4] == 0)):
    d = 100 * (a[m, 3] - a[m, 2])
    out["free_version"][name] = {"n": int(m.sum()), "mean_points": round(float(d.mean()), 2), "ci95": boot(gi[m], lambda i: d[i].mean(), n=1000),
                                 "sd_points": round(float(d.std()), 1)}
print(json.dumps(out, indent=1))
