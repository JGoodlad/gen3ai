"""PLAIN-1's registered rule (PREREG §5): the plain arm against BOUNDARY-1's control C, three runs a side, on view U.

    python plain1_rule.py power      # the operating characteristics (seed 20261224) -> power.log
    python plain1_rule.py selfcheck  # hand-worked cases and the identities with main.b1.cross -> selfcheck.log

The rule is PURE: `decide(look, points, others)` takes 3 x 3 score arrays (row = a plain run, column = a control run, the
plain run's score in % on U) and returns the outcome and its numbers. `plain1_look.py decide` feeds it from the ledger.

TWO NUMBERS
1. THE LEVEL, D: the mean of the nine cells minus 50, with BOUNDARY-1's own interval (`main.b1.cross.simple_effect`: the two
   within-side variances of the run means, each floored at 1.76 pp squared; Student's t on 4 df; two-sided 90 %). At a
   deciding look it is read against the control's files at the SAME STEPS (D_steps), at the SAME GPU TIME (D_gpu), and, only
   if the two arms' games per decision differ by more than 5 %, at the SAME GAMES (D_games; within 5 % the equal-steps
   files are the equal-games files, PREREG §5.1).
2. THE SLOPE, b: percentage points of the equal-steps gap per DOUBLING of steps, a least-squares line of each run's mean score
   on log2(steps) over the look's five fixed points; b is the mean of the three plain runs' slopes (which equals the
   mean over the control runs'), its variance the two sides' within-side slope variances over 3, each floored at
   (TAU / sqrt(Sxx)) squared; 4 df; two-sided 90 %.
   THE PROJECTION, P300: the same line's value at 300M steps, minus 50: a linear combination of the five points, floored the
   same way. P300_gpu = P300 + (D_gpu - D_steps), the interval moved with it (P300_games likewise). A straight line in log2(steps) flatters
   the plain arm: the one gap we have measured closed ever more slowly (the toy: 25.5 pp behind at 5M, 14.1 at 15M, still 7 to
   10 pp behind against Kakuna at the plateaus).

THE OUTCOME (the first that holds; every comparison played must agree, so a cost mismatch can only make the rule more careful)
  AHEAD               every D has its lower end above 0.                            Only at 100M.
  BEHIND-NOT-CLOSING  every D has its upper end below 0, and so has every P300.
  BEHIND-CLOSING      every D has its upper end below 0, and b its lower end above 0. Only at 100M.
  BEHIND-TREND-OPEN   every D has its upper end below 0, and neither of the two above. Only at 100M.
  NOT-SEPARATED       anything else.                                                Only at 100M.
At 50M the only outcomes are STOP (BEHIND-NOT-CLOSING) and CONTINUE, which is no class.
A bound within 0.005 pp of 0 fails its comparison and is named (root rule 8, `main.b1.cross._clears`).
"""
import functools
import math
import sys

import numpy as np
from scipy import stats

from main.b1 import cross as X

POINTS = {"50M": (12, 18, 25, 35, 50), "100M": (25, 35, 50, 70, 100)}   # millions of steps, half-octaves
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


def decide(look, points, others):
    """`points`: {millions of steps: 3 x 3 scores in %} at equal steps, exactly the look's five. `others`: the other
    comparisons at the look's step, `{"gpu": 3 x 3}` always (the equal-steps array itself when the files are the same) and
    `{"games": 3 x 3}` when the games per decision differ by more than 5 %."""
    if sorted(points) != sorted(POINTS[look]):
        raise ValueError(f"{look}: the curve needs exactly the points {POINTS[look]}, got {sorted(points)}")
    if "gpu" not in others or set(others) - {"gpu", "games"}:
        raise ValueError(f"{look}: the other comparisons are gpu, and games when played; got {sorted(others)}")
    a = [np.asarray(points[p], float) - 50.0 for p in POINTS[look]]
    b, p, fb, fp = weights(look)
    level = {"steps": interval(a[-1], FLOOR)}
    level.update({k: interval(np.asarray(v, float) - 50.0, FLOOR) for k, v in sorted(others.items())})
    slope = interval(sum(w * y for w, y in zip(b, a)), fb)
    base = interval(sum(w * y for w, y in zip(p, a)), fp)
    proj = {k: {q: (v + d["est"] - level["steps"]["est"] if q in ("est", "lo", "hi") else v) for q, v in base.items()}
            for k, d in level.items()}
    near = []

    def test(name, fn, v):
        ok, nb = fn(v)
        if nb:
            near.append(f"{name}: {v!r} within {EPS} pp of 0")
        return ok

    behind = all([test(f"D_{k} upper", below, d["hi"]) for k, d in level.items()])
    ahead = all([test(f"D_{k} lower", above, d["lo"]) for k, d in level.items()])
    never = behind and all([test(f"P300_{k} upper", below, d["hi"]) for k, d in proj.items()])
    closing = behind and test("slope lower", above, slope["lo"])
    if look == "50M":
        out = "STOP: BEHIND-NOT-CLOSING" if never else "CONTINUE"
    elif ahead:
        out = "AHEAD"
    elif never:
        out = "BEHIND-NOT-CLOSING"
    elif closing:
        out = "BEHIND-CLOSING"
    elif behind:
        out = "BEHIND-TREND-OPEN"
    else:
        out = "NOT-SEPARATED"
    return {"look": look, "view": VIEW, "outcome": out, "at_boundary": near, "D": level, "slope_pp_per_doubling": slope,
            "P300": proj, "curve": {str(k): float(np.mean(points[k])) - 50.0 for k in POINTS[look]}}


# ------------------------------------------------------------------------------------------------ power
def simulate(rng, gap, sigma, tau, cell_sd=0.86, n=3):
    """{point: 3 x 3 scores}: gap(m) the true gap at m million steps; each run keeps an offset (SD sigma) and wobbles by
    checkpoint (SD tau, game noise apart), each cell carries game noise."""
    pts = sorted(set(POINTS["50M"]) | set(POINTS["100M"]))
    ra, rc = rng.normal(0, sigma, n), rng.normal(0, sigma, n)
    out = {}
    for m in pts:
        a = ra + rng.normal(0, tau, n)
        c = rc + rng.normal(0, tau, n)
        out[m] = 50.0 + gap(m) + a[:, None] - c[None, :] + rng.normal(0, cell_sd, (n, n))
    return out


def power():
    rng = np.random.default_rng(20261224)
    reps = 4000
    for look in POINTS:
        b, p, fb, fp = weights(look)
        t = tcrit(4) * math.sqrt(2 / 3)
        print(f"{look}: points {POINTS[look]}M; narrowest half-widths: level {t * FLOOR:.2f} pp, slope {t * fb:.2f} pp a doubling, "
              f"projection to 300M {t * fp:.2f} pp")
    print("\nTrue gap at 100M (pp, plain minus production) and its slope (pp a doubling, constant from 12M on); "
          "equal cost (D_gpu = D_steps, no games comparison).\nP(stopped at 50M), then the 100M outcomes over ALL runs of the experiment.")
    names = ["AHEAD", "BEHIND-CLOSING", "BEHIND-NOT-CLOSING", "BEHIND-TREND-OPEN", "NOT-SEPARATED"]
    for sigma, tau, lab in ((1.27, 1.0, "the assumed spread (a run 1.27, a checkpoint 1.0 plus game noise: 1.76 in all)"),
                            (2.3, 1.0, "a wide spread (2.5 in all)")):
        print(f"\n== {lab}")
        print(f"{'gap':>5} {'slope':>6} | {'stop50':>7} | " + " ".join(f"{n:>19}" for n in names) + " | median half-width")
        for g, s in ((8, 0), (6, 0), (4, 0), (4, 2), (2, 0), (0, 0), (0, 2), (-2, 0), (-2, 2), (-4, 0), (-4, 2), (-6, 0), (-6, 2),
                     (-6, 4), (-8, 0), (-8, 2), (-8, 4), (-12, 0), (-12, 2), (-12, 4)):
            c = dict.fromkeys(names, 0)
            stop, half = 0, []
            for _ in range(reps):
                y = simulate(rng, lambda m: g + s * math.log2(m / 100.0), sigma, tau)
                d50 = decide("50M", {m: y[m] for m in POINTS["50M"]}, {"gpu": y[50]})
                if d50["outcome"] != "CONTINUE":
                    stop += 1
                    continue
                d = decide("100M", {m: y[m] for m in POINTS["100M"]}, {"gpu": y[100]})
                c[d["outcome"]] += 1
                half.append(d["D"]["steps"]["half"])
            print(f"{g:>+5} {s:>+6} | {stop / reps:>7.3f} | " + " ".join(f"{c[n] / reps:>19.3f}" for n in names)
                  + f" | {np.median(half) if half else float('nan'):.2f}")


def selfcheck():
    from main.b1 import fresh_rule as FR
    rng = np.random.default_rng(1)
    d = FR.design_of({"fresh": ["f1", "f2", "f3"], "banked": ["c1", "c2", "c3"]})
    for _ in range(500):
        a = 50 + rng.normal(0, 3, (3, 3))
        sc = {(f"f{i + 1}", f"c{j + 1}"): float(a[i, j]) for i in range(3) for j in range(3)}
        st = FR.stat(d, sc, "U")
        mine = interval(a - 50, FLOOR)
        assert abs(st.estimate - mine["est"]) < 1e-9 and abs(st.lo - mine["lo"]) < 1e-9 and abs(st.hi - mine["hi"]) < 1e-9
    print("level interval == main.b1.cross.simple_effect on 500 random 3 x 3 arrays")

    def flat(look, f):
        return {m: np.full((3, 3), 50.0 + f(m)) for m in POINTS[look]}
    cases = [
        ("100M", lambda m: 6.0, None, "AHEAD"), ("100M", lambda m: 0.0, None, "NOT-SEPARATED"),
        ("100M", lambda m: -8.0, None, "BEHIND-NOT-CLOSING"),
        ("100M", lambda m: -4.0 + 3 * math.log2(m / 100), None, "BEHIND-CLOSING"),
        ("100M", lambda m: -3.5 + 0.5 * math.log2(m / 100), None, "BEHIND-TREND-OPEN"),
        ("100M", lambda m: 6.0, 1.0, "NOT-SEPARATED"),           # ahead at equal steps, not at equal GPU time
        ("100M", lambda m: -8.0, 1.0, "NOT-SEPARATED"),
        ("50M", lambda m: 9.0, None, "CONTINUE"), ("50M", lambda m: -12.0, None, "STOP: BEHIND-NOT-CLOSING"),
        ("50M", lambda m: -12.0 + 5 * math.log2(m / 50), None, "CONTINUE"),
        ("100M", lambda m: interval(np.zeros((3, 3)), FLOOR)["half"] + 0.004, None, "NOT-SEPARATED")]
    for look, f, g, want in cases:
        pts = flat(look, f)
        got = decide(look, pts, {"gpu": pts[POINTS[look][-1]] if g is None else np.full((3, 3), 50.0 + g)})
        assert got["outcome"] == want, (look, want, got)
        print(f"{look:>4} at the look {f(POINTS[look][-1]):+.2f} pp -> {got['outcome']}"
              + (f"  (AT-BOUNDARY {got['at_boundary']})" if got["at_boundary"] else ""))
    pts = flat("100M", lambda m: -5.0 + 2 * math.log2(m / 100))
    d = decide("100M", pts, {"gpu": pts[100]})
    assert abs(d["slope_pp_per_doubling"]["est"] - 2.0) < 1e-9 and abs(d["P300"]["steps"]["est"] - (-5 + 2 * math.log2(3))) < 1e-9
    print("a straight line of slope +2 through -5 at 100M: slope 2, projection", round(d["P300"]["steps"]["est"], 4))
    try:
        decide("100M", {k: v for k, v in pts.items() if k != 35}, {"gpu": pts[100]})
    except ValueError as e:
        print("a missing point is refused:", e)
    else:
        raise AssertionError("a missing point was accepted")
    print("SELFCHECK OK")


if __name__ == "__main__":
    {"power": power, "selfcheck": selfcheck}[sys.argv[1]]()
