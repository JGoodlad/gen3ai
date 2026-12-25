"""X78's registered rule (PREREG §5, §6): the filtered arm against BOUNDARY-1's control C, three runs a side, on view U.

    python x78_rule.py power      # the operating characteristics (seed 20261225) -> power.log
    python x78_rule.py selfcheck  # hand-worked cases and the identity with main.b1.cross -> selfcheck.log

PURE: `decide(gpu, steps, critic)`. `gpu` and `steps` map {30, 40, 50} (the arm's millions of steps) to a 3 x 3 array: row = a
filtered run, column = a control run, the filtered run's score in % on U. `critic` is the list of the three runs' guard records.

THE TWO NUMBERS, each a level: the three points' arrays are averaged cell by cell, then BOUNDARY-1's interval is read on the
average, its floor unchanged (`main.b1.cross.simple_effect`: each side's variance of run means floored at 1.76 pp squared, Student's
t on 4 df, two-sided 90 %). Averaging three checkpoints lowers the noise; the floor is NOT lowered for it, so the interval is wide
for what it holds, never narrow.
  D_gpu    the arm at 30, 40, 50M against the control at the SAME GPU TIME (rho x the arm's step). DECIDES.
  D_steps  both at 30, 40, 50M: the same number of decisions. Bounds what a longer run may lose.
THE CRITIC GUARD: a run fails on ANY of raw ECE >= 0.10, recalibrated ECE >= 0.02, recalibrated skill <= 0.265 (critic_problems);
the arm fails when at least two of its three runs do. It is read before the scores and outranks them.

THE OUTCOME (the first that holds)
  INCONCLUSIVE          a cell, a run or a guard could not be read (decided by the caller's reasons)
  CRITIC-FAILED         the guard failed, whatever the score
  SLOWER                D_gpu's upper end is below 0
  FASTER                D_gpu's lower end is above 0 AND D_steps' lower end is above -5
  FASTER-AT-THIS-LENGTH D_gpu's lower end is above 0, D_steps' is not above -5
  NOT-SEPARATED         anything else
A bound within 0.005 pp of its threshold fails its comparison and is named (root rule 8, `main.b1.cross._clears`).
"""
import math
import sys

import numpy as np
from scipy import stats

from main.b1 import cross as X

POINTS = (30, 40, 50)
FLOOR, LEVEL, EPS = X.FLOOR_PP, X.LEVEL, X.EPS_PP
MARGIN = 5.0            # pp: about half of what the control gains over the extra steps the saving buys (control_gain.log)
RAW_ECE, RECAL_ECE, SKILL = 0.10, 0.02, 0.265
OWED_ECE = 0.05         # a mean raw ECE at or above it: a recalibration is owed before anything reads the critic's number


def interval(a, floor=FLOOR):
    """(estimate, lo, hi, half-width, SD of rows, SD of columns) of a 3 x 3 array of effects around 0."""
    a = np.asarray(a, float)
    n = a.shape[0]
    sr, sc = a.mean(1).std(ddof=1), a.mean(0).std(ddof=1)
    h = float(stats.t.ppf(0.5 + LEVEL / 2, 2 * (n - 1))) * math.sqrt((max(sr, floor) ** 2 + max(sc, floor) ** 2) / n)
    e = float(a.mean())
    return {"est": e, "lo": e - h, "hi": e + h, "half": h, "sd_rows": float(sr), "sd_cols": float(sc)}


def critic_problems(rec):
    """One run's guard record -> what fails. A value within 1e-6 of a bar fails."""
    out = []
    if rec["raw_ece"] >= RAW_ECE - 1e-6:
        out.append(f"raw ECE {rec['raw_ece']:.4f} >= {RAW_ECE}")
    if rec["recal_ece"] >= RECAL_ECE - 1e-6:
        out.append(f"recalibrated ECE {rec['recal_ece']:.4f} >= {RECAL_ECE}")
    if rec["recal_skill"] <= SKILL + 1e-6:
        out.append(f"recalibrated skill {rec['recal_skill']:.4f} <= {SKILL}")
    return out


def decide(gpu, steps, critic):
    for name, pts in (("gpu", gpu), ("steps", steps)):
        if sorted(pts) != sorted(POINTS):
            raise ValueError(f"{name}: exactly the points {POINTS}, got {sorted(pts)}")
    if len(critic) != 3:
        raise ValueError(f"three critic records, got {len(critic)}")
    dg = interval(np.mean([np.asarray(gpu[m], float) for m in POINTS], 0) - 50.0)
    ds = interval(np.mean([np.asarray(steps[m], float) for m in POINTS], 0) - 50.0)
    near = []

    def test(name, value, bar, above):
        ok, nb = X._clears(value, bar, above=above)
        if nb:
            near.append(f"{name}: {value!r} within {EPS} pp of {bar}")
        return ok

    ahead = test("D_gpu lower", dg["lo"], 0.0, True)
    slower = test("D_gpu upper", dg["hi"], 0.0, False)
    holds = test("D_steps lower", ds["lo"], -MARGIN, True)
    fails = {r["run"]: critic_problems(r) for r in critic}
    bad = sum(bool(v) for v in fails.values()) >= 2
    out = ("CRITIC-FAILED" if bad else "SLOWER" if slower else "NOT-SEPARATED" if not ahead
           else "FASTER" if holds else "FASTER-AT-THIS-LENGTH")
    per_game = ("LEARNS-LESS-PER-GAME" if ds["hi"] < -EPS else "LEARNS-MORE-PER-GAME" if ds["lo"] > EPS else "PER-GAME-NOT-SEPARATED")
    raw = float(np.mean([r["raw_ece"] for r in critic]))
    return {"outcome": out, "per_game": per_game, "at_boundary": near, "D_gpu": dg, "D_steps": ds,
            "critic": {"failed_runs": {k: v for k, v in fails.items() if v}, "mean_raw_ece": raw,
                       "recalibration_owed": raw >= OWED_ECE},
            "by_point": {str(m): {"gpu": float(np.mean(gpu[m])) - 50.0, "steps": float(np.mean(steps[m])) - 50.0} for m in POINTS}}


# ------------------------------------------------------------------------------------------------ power
GOOD = [{"run": f"r{i}", "raw_ece": 0.02, "recal_ece": 0.004, "recal_skill": 0.295} for i in range(3)]


def power():
    rng = np.random.default_rng(20261225)
    reps = 4000
    print("The banked gain of the control over the extra steps an equal GPU hour buys at rho 0.54 is g = +10.9 pp on pool teams (control_gain.log);\n"
          "its size on U is not known. True D_gpu = g + d and true D_steps = d, where d is what the filter costs (-) a decision.")
    names = ["FASTER", "FASTER-AT-THIS-LENGTH", "NOT-SEPARATED", "SLOWER"]
    for sigma, tau, lab in ((1.27, 1.0, "the assumed spread (a run 1.27, a checkpoint 1.0 plus game noise: 1.76 in all)"),
                            (2.3, 1.0, "a wide spread (2.5 in all)")):
        print(f"\n== {lab}\n{'g':>5} {'d':>5} | " + " ".join(f"{n:>22}" for n in names) + " | LEARNS-LESS   half-width")
        for g in (10.9, 7.0, 4.0):
            for d in (2, 0, -1, -2, -3, -4, -6, -8, -11, -15):
                c, less, half = dict.fromkeys(names, 0), 0, []
                for _ in range(reps):
                    ra, rc = rng.normal(0, sigma, 3), rng.normal(0, sigma, 3)
                    st, gp = {}, {}
                    for m in POINTS:
                        a = ra + rng.normal(0, tau, 3)          # one arm checkpoint meets both control files
                        st[m] = 50 + d + a[:, None] - (rc + rng.normal(0, tau, 3))[None, :] + rng.normal(0, 0.86, (3, 3))
                        gp[m] = 50 + g + d + a[:, None] - (rc + rng.normal(0, tau, 3))[None, :] + rng.normal(0, 0.86, (3, 3))
                    r = decide(gp, st, GOOD)
                    c[r["outcome"]] += 1
                    less += r["per_game"] == "LEARNS-LESS-PER-GAME"
                    half.append(r["D_gpu"]["half"])
                print(f"{g:>+5.1f} {d:>+5} | " + " ".join(f"{c[n] / reps:>22.3f}" for n in names)
                      + f" | {less / reps:>11.3f} {np.median(half):>12.2f}")


def selfcheck():
    from main.b1 import fresh_rule as FR
    rng = np.random.default_rng(1)
    d = FR.design_of({"fresh": ["f1", "f2", "f3"], "banked": ["c1", "c2", "c3"]})
    for _ in range(500):
        a = 50 + rng.normal(0, 3, (3, 3))
        st = FR.stat(d, {(f"f{i + 1}", f"c{j + 1}"): float(a[i, j]) for i in range(3) for j in range(3)}, "U")
        mine = interval(a - 50)
        assert abs(st.estimate - mine["est"]) < 1e-9 and abs(st.lo - mine["lo"]) < 1e-9 and abs(st.hi - mine["hi"]) < 1e-9
    print("interval == main.b1.cross.simple_effect on 500 random 3 x 3 arrays")

    def flat(v):
        return {m: np.full((3, 3), 50.0 + v) for m in POINTS}
    hw = interval(np.zeros((3, 3)))["half"]
    bad = [dict(GOOD[0], raw_ece=0.11), dict(GOOD[1], recal_skill=0.25), GOOD[2]]
    cases = [(8.0, 0.0, GOOD, "FASTER"), (8.0, -1.5, GOOD, "FASTER"), (8.0, -4.0, GOOD, "FASTER-AT-THIS-LENGTH"),
             (1.0, -4.0, GOOD, "NOT-SEPARATED"), (-6.0, -10.0, GOOD, "SLOWER"), (12.0, 3.0, bad, "CRITIC-FAILED"),
             (12.0, 3.0, [bad[0], GOOD[1], GOOD[2]], "FASTER"), (hw + 0.004, 0.0, GOOD, "NOT-SEPARATED"),
             (hw + 0.006, 0.0, GOOD, "FASTER"), (8.0, hw - 5.0 + 0.004, GOOD, "FASTER-AT-THIS-LENGTH")]
    for g, s, crit, want in cases:
        got = decide(flat(g), flat(s), crit)
        assert got["outcome"] == want, (g, s, want, got)
        print(f"D_gpu {g:+.3f}, D_steps {s:+.3f}, critic fails {len(got['critic']['failed_runs'])} -> {got['outcome']}, {got['per_game']}"
              + (f"  (AT-BOUNDARY {got['at_boundary']})" if got["at_boundary"] else ""))
    for rec, n in ((dict(GOOD[0], raw_ece=0.10), 1), (dict(GOOD[0], raw_ece=0.0999), 0), (dict(GOOD[0], recal_ece=0.02), 1),
                   (dict(GOOD[0], recal_skill=0.265), 1), (dict(GOOD[0], recal_skill=0.2651), 0)):
        assert len(critic_problems(rec)) == n, rec
    try:
        decide({30: 1, 40: 1}, flat(0.0), GOOD)
    except ValueError as e:
        print("a missing point is refused:", e)
    else:
        raise AssertionError("a missing point was accepted")
    print("SELFCHECK OK")


if __name__ == "__main__":
    {"power": power, "selfcheck": selfcheck}[sys.argv[1]]()
