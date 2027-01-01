"""Q5-G, before any game: the GPU-time match, what the bought steps are worth on U, the read's operating characteristics, and what the
banked numbers already predict for it. Reads committed records only; opens no run and no five-pass result but Q5-N's public 50M look.

    python predict.py > predict.log
"""
import json
import math
import re
import sys
from pathlib import Path

import numpy as np

M = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(M / "x78_adv_filter_2026-12-25"))
import x78_rule as RULE  # noqa: E402

ARM, CTL = ("rb_q5n_s5201", "rb_q5n_s5202", "rb_q5n_s5203"), ("rb_b1c_s5101", "rb_b1c_s5102", "rb_b1c_s5110")
U = ("forum72", "heldout72_hpfix", "p72")
AHEAD = ("FASTER", "FASTER-AT-THIS-LENGTH")

print("1. THE MATCH, a second way: wall seconds from 1M steps, checkpoint file times (Q5-N's record/look_50M/cost_and_pace.txt;\n   of the control it lists rb_b1c_s5101 only, the slowest of the three by 1.6 %)")
txt = (M / "q5n_epochs_fresh_2026-11-20/record/look_50M/cost_and_pace.txt").read_text()
sec = {r: {int(a): int(b) for a, b in re.findall(r"(\d+):(\d+)", re.search(rf"^{r}: (2:.*)$", txt, re.M).group(1))} for r in ARM + CTL[:1]}
cum = {side: np.cumsum([np.mean([sec[r][k] for r in runs]) for k in range(2, 51)]) for side, runs in (("arm", ARM), ("ctl", CTL[:1]))}
for m, reg in ((30, 21), (40, 28), (50, 35)):
    t = cum["arm"][m - 2]
    at = float(np.interp(t, cum["ctl"], np.arange(2, 51)))
    print(f"   arm at {m}M: {t / 3600:.2f} h; control reaches that time at {at:.1f}M; registered {reg}M")


def mean_u(c):
    return float(np.mean([c[p] for p in U])) - 50


print("\n2. WHAT THE BOUGHT STEPS ARE WORTH TO THE CONTROL ON U, from banked crosses (pp; x = the step ratio; per doubling)")
x78 = json.loads((M / "x78_adv_filter_2026-12-25/record/inputs.json").read_text())["crosses"]
p50 = json.loads((M / "plain1_2026-12-24/record/look_50M/inputs.json").read_text())["crosses"]
last = next(k for k in p50 if k == "steps" or k == "steps_50M")
rows = [("through X78's runs, 18 -> 30M", mean_u(x78["gpu_30M"]) - mean_u(x78["steps_30M"]), 30 / 18), ("through PLAIN-1's, 24 -> 35M", mean_u(p50["gpu_35M"]) - mean_u(p50["steps_35M"]), 35 / 24),
        ("through X78's runs, 24 -> 40M", mean_u(x78["gpu_40M"]) - mean_u(x78["steps_40M"]), 40 / 24), ("through PLAIN-1's, 29 -> 42M", mean_u(p50["gpu_42M"]) - mean_u(p50["steps_42M"]), 42 / 29),
        ("through X78's runs, 30 -> 50M", mean_u(x78["gpu_50M"]) - mean_u(x78["steps_50M"]), 50 / 30), ("through PLAIN-1's, 34 -> 50M", mean_u(p50["gpu_50M"]) - mean_u(p50[last]), 50 / 34),
        ("head to head, 30 -> 50M", mean_u(x78["yard"]), 50 / 30)]
bought = math.log2(50 / 35)
per = [g / math.log2(x) * bought for _, g, x in rows]
for (what, g, x), q in zip(rows, per):
    print(f"   {what:32s} {g:+.2f}  x{x:.2f}  {g / math.log2(x):+.2f} a doubling -> {q:+.2f} for x1.43")
g30, g40, g50 = np.mean(per[:2]), np.mean(per[2:4]), np.mean(per[4:])
g = float(np.mean([g30, g40, g50]))
print(f"   taken: {g30:+.2f} / {g40:+.2f} / {g50:+.2f} at 30 / 40 / 50M, mean g = {g:+.2f} (X78's drafting took +10.9 for x1.85 from pool teams; +6.02 was read on U)")

rng = np.random.default_rng(20270101)
RUN, CK, GAME, N = 1.27, 1.0, 0.86, 4000       # X78's spread: 1.76 a run in all


def sim(d, run, n=N):
    """True equal-steps gap d: outcomes, D_gpu, half-width and the 50M equal-steps mean that Q5-N would have shown."""
    out, est, half, seen = [], [], [], []
    for _ in range(n):
        ra, rc, st, gp = rng.normal(0, run, 3), rng.normal(0, run, 3), {}, {}
        for m in RULE.POINTS:
            a = ra + rng.normal(0, CK, 3)
            st[m] = 50 + d + a[:, None] - (rc + rng.normal(0, CK, 3))[None, :] + rng.normal(0, GAME, (3, 3))
            gp[m] = 50 + g + d + a[:, None] - (rc + rng.normal(0, CK, 3))[None, :] + rng.normal(0, GAME, (3, 3))
        r = RULE.decide(gp, st, RULE.GOOD)
        out.append((r["outcome"], r["per_game"]))
        est.append(r["D_gpu"]["est"])
        half.append(r["D_gpu"]["half"])
        seen.append(st[50].mean() - 50)
    return out, np.array(est), np.array(half), np.array(seen)


print("\n3. OPERATING CHARACTERISTICS of x78_rule.decide as imported (true lead L at equal GPU time; equal-steps gap L - g)")
for run, lab in ((RUN, "the frame's spread, 1.76 pp a run"), (2.3, "a wide spread, 2.5 pp")):
    print(f"   {lab}\n   {'L':>5} {'ahead':>6} {'(FASTER)':>9} {'not sep.':>9} {'behind':>7} {'half':>5}")
    for L in (-4, -2, 0, 1, 2, 3, 4, 5, 6):
        out, _, half, _ = sim(L - g, run)
        k = [o for o, _ in out]
        print(f"   {L:>+5} {sum(o in AHEAD for o in k) / N:>6.2f} {k.count('FASTER') / N:>9.2f} {k.count('NOT-SEPARATED') / N:>9.2f} {k.count('SLOWER') / N:>7.2f} {np.median(half):>5.2f}")

q = json.loads((M / "q5n_epochs_fresh_2026-11-20/record/look_50M/result/inputs.json").read_text())["scores"]
known = float(np.mean([v for p in U for _, _, v in q[p]])) - 50
print(f"\n4. WHAT IS ALREADY KNOWN ABOUT THESE SIX RUNS: equal steps at 50M on U {known:+.2f}. One in three of D_steps' cells is that look; the\n"
      "   runs' own luck is in it and in this read alike. Given it (every prior value of the gap alike, the frame's spread, g uncertain by 1 pp):")
rng = np.random.default_rng(20270102)
keep = []
for _ in range(60):
    d = float(rng.uniform(-8, 7))
    gg = g
    g = gg + float(rng.normal(0, 1.0))
    out, est, half, seen = sim(d, RUN, 1000)
    hit = np.abs(seen - known) < 0.5
    keep += [(d + g, out[i][0], out[i][1], est[i]) for i in np.flatnonzero(hit)]
    g = gg
k = np.array([x[0] for x in keep])
ah = np.array([x[1] in AHEAD for x in keep])
e = np.array([x[3] for x in keep])
print(f"   {len(keep)} draws: D_gpu expected {e.mean():+.1f} (SD {e.std():.1f}); ahead {ah.mean():.2f}, not separated {np.mean([x[1] == 'NOT-SEPARATED' for x in keep]):.2f}, behind {np.mean([x[1] == 'SLOWER' for x in keep]):.2f}")
print(f"   beside 'ahead': PER-GAME-NOT-SEPARATED {np.mean([x[2] == 'PER-GAME-NOT-SEPARATED' for x in keep if x[1] in AHEAD]):.2f}, FASTER {np.mean([x[1] == 'FASTER' for x in keep if x[1] in AHEAD]):.2f}")
print(f"   the true lead: now {k.mean():+.1f} (SD {k.std():.1f}); after 'ahead' {k[ah].mean():+.1f} (SD {k[ah].std():.1f}); after 'not separated' {k[~ah].mean():+.1f} (SD {k[~ah].std():.1f})")
