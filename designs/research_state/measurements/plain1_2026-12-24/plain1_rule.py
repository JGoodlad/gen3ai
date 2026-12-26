"""PLAIN-1's rule (PREREG §5 as amended by Amendment 1, 2026-12-25, before any training step): the plain arm against BOUNDARY-1's
control C, three runs a side, on view U.

    python plain1_rule.py power      # the operating characteristics (seed 20261225) -> power.log
    python plain1_rule.py selfcheck  # hand-worked cases and the identity with main.b1.cross -> selfcheck.log

PURE: `decide(look, steps, gpu, gpu_run=None, games=None)`. Every argument maps millions of the ARM's steps to a 3 x 3 array: row = a
plain run, column = a control run, the plain run's score in % on U. `plain1_look.py decide` feeds it from the ledger.

THE NUMBERS
  D_gpu    the arm at the look's three LEVEL points against the control at the SAME GPU TIME (CONTROL_AT: 0.668 x the arm's step, the
           profile's cost ratio), the three arrays averaged cell by cell, minus 50. IT DECIDES. X78's level (`../x78_adv_filter_2026-12-25/
           x78_rule.py`), BOUNDARY-1's interval (`main.b1.cross.simple_effect`: each side's variance of run means floored at 1.76 pp
           squared, 4 df, two-sided 90 %); averaging three checkpoints does not lower the floor.
           If the runs' own step times give a ratio more than 0.05 from 0.668, `gpu_run` holds the same crosses at that ratio and
           a class needs both.
  D_steps  the same three points against the control at the SAME STEPS: the lead or deficit PER GAME. It never decides who is ahead per GPU
           hour; it labels what the lead is made of. (Read at equal games instead, `games`, if the arms' games per decision differ
           by more than 5 %.)
  b, P300  the equal-steps gap's slope per doubling over the look's five CURVE points, and the same line at 300M steps (a straight line
           in log2(steps) flatters the plain arm). P300_gpu = P300 + (D_gpu - D_steps): what the saving buys now, granted for ever.
THE OUTCOME (the first that holds)
  AHEAD               D_gpu and D_steps both have their lower end above 0
  AHEAD-BY-SPEED      D_gpu's lower end is above 0, D_steps' is not
  BEHIND-NOT-CLOSING  D_gpu's upper end is below 0, and so is P300_gpu's
  BEHIND-CLOSING      D_gpu's upper end is below 0, b's lower end is above 0
  BEHIND-TREND-OPEN   D_gpu's upper end is below 0, neither of the two
  NOT-SEPARATED       anything else
THE PER-GAME LABEL, beside every outcome: AHEAD-PER-GAME, PER-GAME-NOT-SEPARATED, or BEHIND-PER-GAME with -NOT-CLOSING (P300's upper end
below 0), -CLOSING (b's lower end above 0) or -TREND-OPEN.
At 50M the rule may only STOP (BEHIND-NOT-CLOSING); anything else is CONTINUE, which is no class.
A bound within 0.005 pp of 0 fails its comparison and is named (root rule 8, `main.b1.cross._clears`).
"""
import functools
import math
import sys

import numpy as np
from scipy import stats

from main.b1 import cross as X

POINTS = {"50M": (12, 18, 25, 35, 50), "100M": (25, 35, 50, 70, 100)}   # millions of steps, half-octaves
LEVELS = {"50M": (35, 42, 50), "100M": (70, 85, 100)}                  # the three points a level averages
RHO = 0.668                                                            # the profile of 2026-12-25 (Amendment 1)
CONTROL_AT = {35: 24, 42: 29, 50: 34, 70: 47, 85: 57, 100: 67}         # the first 1M mark at or after RHO x the arm's step
FINAL = 300.0                 # the control's banked bound: where the projection is read
TAU = 1.22                    # one checkpoint's own wobble, pp (banked_spread.log: RMS change 1.73 / sqrt 2, game noise in)
FLOOR, LEVEL, EPS = X.FLOOR_PP, X.LEVEL, X.EPS_PP
VIEW = "U"


@functools.lru_cache(None)
def tcrit(df):
    return float(stats.t.ppf(0.5 + LEVEL / 2, df))


def interval(a, floor):
    """(estimate, lo, hi, half-width, SD of rows, SD of columns) of a 3 x 3 array of effects around 0."""
    a = np.asarray(a, float)
    n = a.shape[0]
    r, c = a.mean(1), a.mean(0)
    sr, sc = r.std(ddof=1), c.std(ddof=1)
    se = math.sqrt((max(sr, floor) ** 2 + max(sc, floor) ** 2) / n)
    h = tcrit(2 * (n - 1)) * se
    e = float(a.mean())
    return {"est": e, "lo": e - h, "hi": e + h, "half": h, "sd_rows": float(sr), "sd_cols": float(sc)}


def weights(look):
    """(slope weights, projection weights, slope floor, projection floor) over the look's five points."""
    x = np.log2(np.array(POINTS[look], float))
    d = x - x.mean()
    sxx = float((d ** 2).sum())
    b = d / sxx
    p = 1.0 / len(x) + (math.log2(FINAL) - x.mean()) * b
    seed2 = FLOOR ** 2 - TAU ** 2            # what stays with a run across its checkpoints
    return b, p, TAU * math.sqrt(float((b ** 2).sum())), math.sqrt(seed2 + TAU ** 2 * float((p ** 2).sum()))


def below(v):
    return X._clears(v, 0.0, above=False)


def above(v):
    return X._clears(v, 0.0, above=True)


def level(look, name, pts):
    if sorted(pts) != sorted(LEVELS[look]):
        raise ValueError(f"{look}: {name} needs exactly the points {LEVELS[look]}, got {sorted(pts)}")
    return interval(np.mean([np.asarray(pts[m], float) for m in LEVELS[look]], 0) - 50.0, FLOOR)


def decide(look, steps, gpu, gpu_run=None, games=None):
    need = sorted(set(POINTS[look]) | set(LEVELS[look]))
    if sorted(steps) != need:
        raise ValueError(f"{look}: the equal-steps crosses are exactly {need}, got {sorted(steps)}")
    lv = {"gpu": level(look, "gpu", gpu), "steps": level(look, "steps", {m: steps[m] for m in LEVELS[look]})}
    if gpu_run is not None:
        lv["gpu_run"] = level(look, "gpu_run", gpu_run)
    if games is not None:
        lv["games"] = level(look, "games", games)
    b, p, fb, fp = weights(look)
    a = [np.asarray(steps[m], float) - 50.0 for m in POINTS[look]]
    slope, proj = interval(sum(w * y for w, y in zip(b, a)), fb), interval(sum(w * y for w, y in zip(p, a)), fp)
    timed = ["gpu"] + (["gpu_run"] if gpu_run is not None else [])
    per = lv["games" if games is not None else "steps"]
    p300 = {k: {q: (v + lv[k]["est"] - lv["steps"]["est"] if q in ("est", "lo", "hi") else v) for q, v in proj.items()} for k in timed}
    near = []

    def test(name, fn, v):
        ok, nb = fn(v)
        if nb:
            near.append(f"{name}: {v!r} within {EPS} pp of 0")
        return ok

    ahead = all([test(f"D_{k} lower", above, lv[k]["lo"]) for k in timed])
    behind = all([test(f"D_{k} upper", below, lv[k]["hi"]) for k in timed])
    never = behind and all([test(f"P300_{k} upper", below, p300[k]["hi"]) for k in timed])
    per_ahead, per_behind = test("per game lower", above, per["lo"]), test("per game upper", below, per["hi"])
    closing = test("slope lower", above, slope["lo"])
    if per_behind:
        label = "BEHIND-PER-GAME" + ("-NOT-CLOSING" if test("P300 upper", below, proj["hi"]) else "-CLOSING" if closing else "-TREND-OPEN")
    else:
        label = "AHEAD-PER-GAME" if per_ahead else "PER-GAME-NOT-SEPARATED"
    if look == "50M":
        out = "STOP: BEHIND-NOT-CLOSING" if never else "CONTINUE"
    elif ahead:
        out = "AHEAD" if per_ahead else "AHEAD-BY-SPEED"
    elif behind:
        out = "BEHIND-NOT-CLOSING" if never else "BEHIND-CLOSING" if closing else "BEHIND-TREND-OPEN"
    else:
        out = "NOT-SEPARATED"
    return {"look": look, "view": VIEW, "outcome": out, "per_game": label, "at_boundary": near, "D": lv, "slope_pp_per_doubling": slope,
            "P300_steps": proj, "P300": p300,
            "curve": {str(k): float(np.mean(steps[k])) - 50.0 for k in need}, "gpu_by_point": {str(k): float(np.mean(gpu[k])) - 50.0 for k in LEVELS[look]}}


# ------------------------------------------------------------------------------------------------ power
def simulate(rng, gap, gain, sigma, tau, cell_sd=0.86, n=3):
    """(equal steps, equal GPU time): gap(m) the true gap per game at m million steps, gain what the bought steps are worth; each run keeps
    an offset (SD sigma), each checkpoint wobbles (SD tau), each cell carries game noise. One arm checkpoint meets both control files."""
    pts = sorted({m for k in POINTS for m in (*POINTS[k], *LEVELS[k])})
    ra, rc = rng.normal(0, sigma, n), rng.normal(0, sigma, n)
    st, gp = {}, {}
    for m in pts:
        a = ra + rng.normal(0, tau, n)
        st[m] = 50.0 + gap(m) + a[:, None] - (rc + rng.normal(0, tau, n))[None, :] + rng.normal(0, cell_sd, (n, n))
        if m in CONTROL_AT:
            gp[m] = 50.0 + gap(m) + gain + a[:, None] - (rc + rng.normal(0, tau, n))[None, :] + rng.normal(0, cell_sd, (n, n))
    return st, gp


def pick(look, st, gp):
    return {m: st[m] for m in {*POINTS[look], *LEVELS[look]}}, {m: gp[m] for m in LEVELS[look]}


def power():
    rng = np.random.default_rng(20261225)
    reps = 4000
    for look in POINTS:
        _b, _p, fb, fp = weights(look)
        t = tcrit(4) * math.sqrt(2 / 3)
        print(f"{look}: narrowest half-widths: level {t * FLOOR:.2f} pp, slope {t * fb:.2f} pp a doubling, projection to 300M {t * fp:.2f} pp")
    print("\nd = the true gap PER GAME at 100M (plain minus production), s = its slope (pp a doubling), g = what the bought steps are worth to the\n"
          "control (control_gain.log: +8.9 pp on pool teams at 70, 85 and 100M; its size on U is not measured). True D_gpu at 100M = d + g.\n"
          "P(stopped at 50M), then the 100M outcomes, then the per-game label at 100M, over ALL runs of the experiment.")
    names = ["AHEAD", "AHEAD-BY-SPEED", "NOT-SEPARATED", "BEHIND-CLOSING", "BEHIND-NOT-CLOSING", "BEHIND-TREND-OPEN"]
    short = ["AHEAD", "BY-SPEED", "NOT-SEP", "B-CLOSING", "B-NOT-CL", "B-OPEN"]
    labs = ["AHEAD-PER-GAME", "PER-GAME-NOT-SEPARATED", "BEHIND-PER-GAME-CLOSING", "BEHIND-PER-GAME-NOT-CLOSING", "BEHIND-PER-GAME-TREND-OPEN"]
    for sigma, tau, lab in ((1.27, 1.0, "the assumed spread (1.76 in all)"), (2.3, 1.0, "a wide spread (2.5 in all)")):
        for g in (8.9, 6.0, 3.0):
            print(f"\n== {lab}, g = +{g}")
            print(f"{'d':>4} {'s':>3} | {'stop50':>6} | " + " ".join(f"{n:>9}" for n in short) + " | per game: ahead  not-sep  closing  not-cl   open")
            for d, sl in ((4, 0), (0, 0), (0, 2), (-3, 0), (-3, 2), (-6, 0), (-6, 2), (-9, 0), (-9, 2), (-9, 4), (-12, 0), (-12, 2), (-16, 0)):
                c, q, stop = dict.fromkeys(names, 0), dict.fromkeys(labs, 0), 0
                for _ in range(reps):
                    st, gp = simulate(rng, lambda m, d=d, sl=sl: d + sl * math.log2(m / 100.0), g, sigma, tau)
                    if decide("50M", *pick("50M", st, gp))["outcome"] != "CONTINUE":
                        stop += 1
                        continue
                    r = decide("100M", *pick("100M", st, gp))
                    c[r["outcome"]] += 1
                    q[r["per_game"]] += 1
                print(f"{d:>+4} {sl:>+3} | {stop / reps:>6.2f} | " + " ".join(f"{c[n] / reps:>9.2f}" for n in names) + " |          "
                      + "    ".join(f"{q[n] / reps:>5.2f}" for n in labs))


def selfcheck():
    from main.b1 import fresh_rule as FR
    rng = np.random.default_rng(1)
    d = FR.design_of({"fresh": ["f1", "f2", "f3"], "banked": ["c1", "c2", "c3"]})
    for _ in range(500):
        a = 50 + rng.normal(0, 3, (3, 3))
        sc = {(f"f{i + 1}", f"c{j + 1}"): float(a[i, j]) for i in range(3) for j in range(3)}
        st, mine = FR.stat(d, sc, "U"), interval(a - 50, FLOOR)
        assert abs(st.estimate - mine["est"]) < 1e-9 and abs(st.lo - mine["lo"]) < 1e-9 and abs(st.hi - mine["hi"]) < 1e-9
    print("level interval == main.b1.cross.simple_effect on 500 random 3 x 3 arrays")
    assert CONTROL_AT == {m: math.ceil(RHO * m) for m in CONTROL_AT}
    print("control files at equal GPU time:", CONTROL_AT)

    def flat(look, f, g):
        return ({m: np.full((3, 3), 50.0 + f(m)) for m in {*POINTS[look], *LEVELS[look]}}, {m: np.full((3, 3), 50.0 + f(m) + g) for m in LEVELS[look]})
    hw = interval(np.zeros((3, 3)), FLOOR)["half"]
    cases = [("100M", lambda m: 5.0, 9, "AHEAD", "AHEAD-PER-GAME"), ("100M", lambda m: -5.0, 9, "AHEAD-BY-SPEED", "BEHIND-PER-GAME-NOT-CLOSING"),
             ("100M", lambda m: -4.0 + 3 * math.log2(m / 100), 9, "AHEAD-BY-SPEED", "BEHIND-PER-GAME-CLOSING"),
             ("100M", lambda m: 0.0, 9, "AHEAD-BY-SPEED", "PER-GAME-NOT-SEPARATED"), ("100M", lambda m: -8.0, 9, "NOT-SEPARATED", "BEHIND-PER-GAME-NOT-CLOSING"),
             ("100M", lambda m: -16.0, 9, "BEHIND-NOT-CLOSING", "BEHIND-PER-GAME-NOT-CLOSING"),
             ("100M", lambda m: -13.0 + 3 * math.log2(m / 100), 9, "BEHIND-CLOSING", "BEHIND-PER-GAME-NOT-CLOSING"),
             ("100M", lambda m: -12.3 + 0.5 * math.log2(m / 100), 9, "BEHIND-TREND-OPEN", "BEHIND-PER-GAME-NOT-CLOSING"),
             ("50M", lambda m: -18.0, 9, "STOP: BEHIND-NOT-CLOSING", None), ("50M", lambda m: -12.0, 9, "CONTINUE", None), ("50M", lambda m: 9.0, 9, "CONTINUE", None),
             ("100M", lambda m: hw + 0.004 - 9, 9, "NOT-SEPARATED", None)]
    for look, f, g, want, per in cases:
        got = decide(look, *flat(look, f, g))
        assert got["outcome"] == want and per in (None, got["per_game"]), (look, want, per, got["outcome"], got["per_game"])
        print(f"{look:>4} per game {f(100 if look == '100M' else 50):+.2f}, at equal GPU time {f(100 if look == '100M' else 50) + g:+.2f} -> {got['outcome']}; {got['per_game']}"
              + (f"  (AT-BOUNDARY {got['at_boundary']})" if got["at_boundary"] else ""))
    st, gp = flat("100M", lambda m: -5.0 + 2 * math.log2(m / 100), 9)
    r = decide("100M", st, gp)
    assert abs(r["slope_pp_per_doubling"]["est"] - 2) < 1e-9 and abs(r["P300_steps"]["est"] - (-5 + 2 * math.log2(3))) < 1e-9 and abs(r["P300"]["gpu"]["est"] - r["P300_steps"]["est"] - 9) < 1e-9
    print("a line of slope +2 through -5 at 100M: slope 2, P300 per game", round(r["P300_steps"]["est"], 3), "and at equal GPU time", round(r["P300"]["gpu"]["est"], 3))
    other = {m: np.full((3, 3), 50.0) for m in LEVELS["100M"]}
    assert decide("100M", *flat("100M", lambda m: -5.0, 9), gpu_run=other)["outcome"] == "NOT-SEPARATED"
    assert decide("100M", *flat("100M", lambda m: 5.0, 9), games=other)["outcome"] == "AHEAD-BY-SPEED"
    print("a second cost ratio that does not agree -> NOT-SEPARATED; a per-game lead that is gone at equal games -> AHEAD-BY-SPEED")
    for bad in ({k: v for k, v in st.items() if k != 85}, {**st, 12: st[25]}):
        try:
            decide("100M", bad, gp)
        except ValueError as e:
            print("refused:", e)
        else:
            raise AssertionError("a wrong set of points was accepted")
    print("SELFCHECK OK")


if __name__ == "__main__":
    {"power": power, "selfcheck": selfcheck}[sys.argv[1]]()
