"""SAMPLE-TUNE: the frozen rules of the registration (PREREG.md §6, §8, §9). A record, never a tool: nothing imports it.

    python tune_rule.py selfcheck
    python tune_rule.py power [--reps N]              # both gates' operating characteristics
    python tune_rule.py kakuna-power                  # the Kakuna read's reach, on COOL's committed record
    python tune_rule.py gate --s S9.json S10.json --u F.json H.json P.json [--pool POOL.json] --out gate.json
    python tune_rule.py verdict --gate gate.json [--record record.json] --out verdict.json

THE TWO QUESTIONS, both read on the same statistic, COOL's (``../cool_2026-12-22/cool_rule.py`` ``gate_stat``: H1's, G3's):
H[f] = the unweighted mean of file f's cells in pp (a cell = wins + half the draws over its 1,000 games, from the row's
side); d_N = H[samp_s738N] - H[ctl_s738N], a pair sharing its parent, seed, dose and learning-rate schedule; D = their mean;

    V = max(s2 / 3, 2 * SIGMA_F**2 / 3 + V_GAME)      interval = D -+ 1.645 * sqrt(V)   (90 %)

s2 the sample variance of the three d_N, SIGMA_F = 0.5 pp of fork luck a fork, V_GAME the six files' own game noise / 9.

  S (the 32 teams): both ``smogon32`` legs, schedule seeds 10 and 11, 14 cells a file.
      AHEAD iff lo > 0;  BEHIND iff hi < 0;  else NOT-SEPARATED
  U (unfamiliar teams): forum72, heldout72_hpfix, p72, schedule seed 10, 21 cells a file.
      HOLDS iff lo > -MARGIN (1.5 pp);  COSTS iff hi < -MARGIN;  else NOT-SHOWN
  An end within EPS (0.005 pp) of its bar is AT-BOUNDARY and yields the middle class (root rule 8).

  label:  S AHEAD and U HOLDS -> TUNED (the Kakuna read is played);  S AHEAD, U not HOLDS -> TUNED-AT-A-PRICE;
          S NOT-SEPARATED -> NOT-BETTER;  S BEHIND -> WORSE;  a leg missing or off its registration -> INCONCLUSIVE
Two questions that must BOTH pass need no correction for asking twice (each at one-sided 95 %).

REPORTED, never deciding: the parents on the 32 (what plain continuation gave: ctl - par; the lever and continuation
together: samp - par), D_S - D_U, each schedule seed's D_S, D by panel, the pool leg's D, the Student-t interval.

THE KAKUNA READ (only on TUNED): win rate against Kakuna, both sides on ``smogon32``, the same deals for all six files, a tie
a non-win. d_N on a lineage's 1,600 deals; its game noise v_N is the sandwich variance of the paired differences clustered on
the unordered pair of teams; the same V and interval; POSITIVE / SPANS-ZERO / NEGATIVE against 0. The 32 teams are the WHOLE
list, not a sample of teams, so no team-sampling term enters; ``b1_kakuna``'s interval, which has one, is REPORTED.
"""
import argparse
import hashlib
import json
import math
import sys
from pathlib import Path
from statistics import NormalDist

import numpy as np

HERE = Path(__file__).resolve().parent
COOL_DIR = HERE.parent / "cool_2026-12-22"
SEEDS = (7381, 7382, 7383)
CTL, SAMP, PAR = (tuple(f"{f}_s{s}" for s in SEEDS) for f in ("ctl", "samp", "par"))
SIX, NINE = CTL + SAMP, CTL + SAMP + PAR
U_LEGS, S_LEG = ("forum72", "heldout72_hpfix", "p72"), "smogon32"
READ_PIN = "19a9090497adcf76fa3e9cb00687eeacfe24333e"
PAIRS = 500
S_SCHEDULE = {"samp_tune": 10, "samp_tune_s2": 11}
LEVELS = (0.0, 0.25, 0.5, 0.75, 1.0)
SIGMA_F, MARGIN, EPS = 0.5, 1.5, 0.005
Z90, T90_2DF = NormalDist().inv_cdf(0.95), 2.919985580355516
READ_NAME = "sample_tune_kakuna_2026-12-31"
KAKUNA_GAMES = 1600


# ------------------------------------------------------------------------------------------------- the arithmetic
def cell_mean_var(counts):
    n = sum(counts)
    m = math.fsum(lv * c for lv, c in zip(LEVELS, counts)) / n
    return m, math.fsum(c * (lv - m) ** 2 for lv, c in zip(LEVELS, counts)) / (n - 1) / n


def file_stats(cells):
    """``[cells][5 counts]`` of one file -> (H in pp, its game-noise variance in pp^2)."""
    mv = [cell_mean_var(c) for c in cells]
    return 100 * math.fsum(m for m, _ in mv) / len(mv), 1e4 * math.fsum(v for _, v in mv) / len(mv) ** 2


def paired(h, vg, a, b):
    """The registered statistic of arm ``a`` minus arm ``b`` (tuples of three row ids, paired by position)."""
    d = [h[x] - h[y] for x, y in zip(a, b)]
    big = math.fsum(d) / 3
    s2 = math.fsum((x - big) ** 2 for x in d) / 2
    vgame = math.fsum(vg[r] for r in a + b) / 9
    return interval(d, big, s2, vgame)


def interval(d, big, s2, vgame):
    floor = 2 * SIGMA_F ** 2 / 3 + vgame
    half, t_half = Z90 * math.sqrt(max(s2 / 3, floor)), T90_2DF * math.sqrt(s2 / 3)
    return {"d_pp": dict(zip((f"s{s}" for s in SEEDS), d)), "D_pp": big, "lo_pp": big - half, "hi_pp": big + half,
            "half_width_pp": half, "s2_pp2": s2, "v_game_pp2": vgame, "v_floor_pp2": floor,
            "labels": ["SAMPLE-WIDER"] if s2 / 3 > floor else [],
            "student_t_2df": {"lo_pp": big - t_half, "hi_pp": big + t_half}}


def against(lo, hi, bar, up, mid, down):
    """``(class, at boundary)`` of an interval against ``bar``: ``up`` wholly above, ``down`` wholly below."""
    near = abs(lo - bar) < EPS or abs(hi - bar) < EPS
    return (mid if near else up if lo > bar else down if hi < bar else mid), near


def label_of(s, u):
    if "INCONCLUSIVE" in (s, u):
        return "INCONCLUSIVE"
    if s == "AHEAD":
        return "TUNED" if u == "HOLDS" else "TUNED-AT-A-PRICE"
    return "WORSE" if s == "BEHIND" else "NOT-BETTER"


# ---------------------------------------------------------------------------------------------------- the gate
def registered():
    out = {}
    for reg, name in (("samp_tune", "files.json"), ("samp_tune_s2", "files_s2.json")):
        doc = json.loads((HERE / name).read_text())
        rows = {e["id"]: e["sha256"] for e in doc["calibrated"]}
        if tuple(rows) != NINE:
            raise SystemExit(f"{name}: rows {list(rows)} are not the registered nine (make_files.py arm adds the forks)")
        out[reg] = (rows, [(e["id"], e["sha256"]) for e in doc["references"]])
    return out


def leg_problems(rep, reg, leg, reg_rows, refs):
    ids = list(NINE if leg == S_LEG else SIX)
    want = {"schema": f"{reg}_leg_v1", "leg": leg, "panel": None if leg == "pool" else leg, "read": True, "rehearsal": False,
            "pairs": PAIRS, "play_pin": READ_PIN, "schedule_seed": S_SCHEDULE[reg], "row_ids": ids,
            "row_sha256": [reg_rows[r] for r in ids], "col_ids": [i for i, _ in refs], "col_sha256": [s for _, s in refs]}
    probs = [f"{reg}/{leg}: {k} is {rep.get(k)!r}, not {v!r}" for k, v in want.items() if rep.get(k) != v]
    if rep.get("inconclusive") or len(rep.get("regime_ids") or []) != 1:
        probs.append(f"{reg}/{leg}: inconclusive reasons, or not one regime")
    pc = rep.get("pair_counts")
    if not (isinstance(pc, list) and len(pc) == len(ids) and all(len(r) == 7 and all(sum(c) == PAIRS for c in r) for r in pc)):
        probs.append(f"{reg}/{leg}: pair_counts is not {len(ids)} x 7 cells of exactly {PAIRS} pairs")
    return probs


def stats_of(reps):
    """``(H, V)`` by row over the pooled cells of ``reps`` (each a report holding the row)."""
    h, v = {}, {}
    for r in reps[0]["row_ids"]:
        cells = [c for rep in reps for c in rep["pair_counts"][rep["row_ids"].index(r)]]
        h[r], v[r] = file_stats(cells)
    return h, v


def gate(s_paths, u_paths, pool_path=None):
    reg = registered()
    load = lambda p: json.loads(Path(p).read_text())
    s, u = [load(p) for p in s_paths], [load(p) for p in u_paths]
    probs = []
    for rep, name in zip(s, ("samp_tune", "samp_tune_s2")):
        probs += leg_problems(rep, name, S_LEG, *reg[name])
    for rep, leg in zip(u, U_LEGS):
        probs += leg_problems(rep, "samp_tune", leg, *reg["samp_tune"])
    venues = sorted({(v.get("device"), v.get("backend")) for r in s + u for v in (r.get("played_on") or [])})
    if len(venues) != 1:
        probs.append(f"the legs were played on {venues}, not one venue")
    if len({x for r in u for x in r.get("regime_ids") or []}) != 3 or \
            {x for r in s for x in r.get("regime_ids") or []} & {x for r in u for x in r.get("regime_ids") or []}:
        probs.append("the legs' regimes are not one a panel")
    out = {"schema": "sample_tune_gate_v1", "inconclusive": probs}
    if probs:
        return dict(out, S_class="INCONCLUSIVE", U_class="INCONCLUSIVE", label="INCONCLUSIVE", next="NO-KAKUNA-GAME")
    hs, vs = stats_of(s)
    hu, vu = stats_of(u)
    ds, du = paired(hs, vs, SAMP, CTL), paired(hu, vu, SAMP, CTL)
    sc, sn = against(ds["lo_pp"], ds["hi_pp"], 0.0, "AHEAD", "NOT-SEPARATED", "BEHIND")
    uc, un = against(du["lo_pp"], du["hi_pp"], -MARGIN, "HOLDS", "NOT-SHOWN", "COSTS")
    lab = label_of(sc, uc)
    rep = {"note": "REPORTED, never deciding",
           "on_the_32": {"H_pp": hs, "continuation_ctl_minus_par": paired(hs, vs, CTL, PAR),
                         "lever_and_continuation_samp_minus_par": paired(hs, vs, SAMP, PAR),
                         "D_by_schedule_seed": [paired(*stats_of([x]), SAMP, CTL)["D_pp"] for x in s]},
           "on_U": {"H_pp": hu, "D_by_panel": {leg: paired(*stats_of([x]), SAMP, CTL)["D_pp"] for leg, x in zip(U_LEGS, u)}},
           "D_S_minus_D_U_pp": ds["D_pp"] - du["D_pp"]}
    if pool_path:
        p = load(pool_path)
        pp = leg_problems(p, "samp_tune", "pool", *reg["samp_tune"])
        rep["pool"] = {"not_read": pp} if pp else paired(*stats_of([p]), SAMP, CTL)
    return dict(out, S=ds, S_class=sc, S_at_boundary=sn, U=du, U_class=uc, U_at_boundary=un, U_margin_pp=MARGIN, label=lab,
                next="PLAY-KAKUNA" if lab == "TUNED" else "NO-KAKUNA-GAME", reported=rep)


# ------------------------------------------------------------------------------------------------ the Kakuna read
def kakuna_pair(fork, ctl):
    """One lineage: ``(d in pp, its game-noise variance in pp^2, games)`` from two files' ``rows`` of (our team, their
    team, games, wins, ...) on the same deals."""
    a, b = ({(r[0], r[1]): (r[2], r[3]) for r in x} for x in (fork, ctl))
    if {k: v[0] for k, v in a.items()} != {k: v[0] for k, v in b.items()}:
        raise SystemExit("the two files of a pair did not play the same deals")
    n = sum(v[0] for v in a.values())
    d = sum(a[k][1] - b[k][1] for k in a) / n
    sums = {}
    for (o, t), (g, w) in a.items():
        k = (min(o, t), max(o, t))
        sums[k] = sums.get(k, 0.0) + (w - b[(o, t)][1]) - d * g
    g = len(sums)
    return 100 * d, 1e4 * math.fsum(x * x for x in sums.values()) / n ** 2 * g / (g - 1), n


def kakuna_stat(cells):
    """``cells``: {label: rows}. The registered Kakuna statistic."""
    got = [kakuna_pair(cells[a], cells[c]) for a, c in zip(SAMP, CTL)]
    d = [x[0] for x in got]
    big = math.fsum(d) / 3
    out = interval(d, big, math.fsum((x - big) ** 2 for x in d) / 2, math.fsum(x[1] for x in got) / 9)
    cls, near = against(out["lo_pp"], out["hi_pp"], 0.0, "POSITIVE", "SPANS-ZERO", "NEGATIVE")
    return dict(out, **{"class": cls, "at_boundary": near, "games_a_file": [x[2] for x in got]})


def void_reasons(rec):
    why = []
    spec = HERE / "read_spec_kakuna.json"
    if rec.get("read") != READ_NAME or rec.get("rule") != "b1_kakuna":
        why.append(f"read {rec.get('read')!r}, rule {rec.get('rule')!r}")
    if rec.get("spec_sha256") != hashlib.sha256(spec.read_bytes()).hexdigest():
        why.append("the record's spec is not the registered one")
    if (rec.get("completeness") or {}).get("class") != "COMPLETE" or rec.get("void") or rec.get("cells_inconclusive"):
        why.append("the record is void, inconclusive or not COMPLETE")
    want = {e["id"]: e["sha256"] for e in json.loads((HERE / "files.json").read_text())["calibrated"] if e["id"] in SIX}
    if {k: (v or {}).get("sha256") for k, v in (rec.get("models") or {}).items()} != want:
        why.append("the record's files are not the registered six")
    return why


def verdict(g, rec=None):
    out = {"schema": "sample_tune_verdict_v1", "gate_label": g["label"], "S_class": g["S_class"], "U_class": g["U_class"]}
    if g["label"] != "TUNED":
        if rec is not None:
            raise SystemExit("a Kakuna record was handed in but the gate is not TUNED: none is registered")
        return dict(out, label=g["label"], kakuna="NOT-PLAYED")
    if rec is None:
        return dict(out, label="TUNED, KAKUNA NOT YET READ", kakuna="PENDING")
    why = void_reasons(rec)
    if why:
        return dict(out, label="VOID", kakuna="VOID", void=why)
    k = kakuna_stat({lab: rec["inputs"]["cells"][lab][S_LEG]["rows"] for lab in SIX})
    if any(n < 0.95 * KAKUNA_GAMES for n in k["games_a_file"]):
        return dict(out, label="VOID", kakuna="VOID", void=[f"games a file {k['games_a_file']}"])
    lab = {"POSITIVE": "TUNED, AND SEEN AGAINST KAKUNA", "SPANS-ZERO": "TUNED IN-HOUSE, NOT RESOLVED AGAINST KAKUNA",
           "NEGATIVE": "TUNED IN-HOUSE, WORSE AGAINST KAKUNA"}[k["class"]]
    b1 = ((rec.get("decision") or {}).get("decision") or {}).get("contrasts", {}).get("samp_S")
    return dict(out, label=lab, kakuna=k, reported_b1_kakuna=b1)


# --------------------------------------------------------------------------------------------------------- power
def _simulate(rng, reps, eff, st, sf, sg, floor_game):
    d = eff + rng.normal(0, 1, (reps, 3)) * math.sqrt(st ** 2 + 2 * sf ** 2 + 2 * sg ** 2)
    big, s2 = d.mean(axis=1), d.var(axis=1, ddof=1)
    half = Z90 * np.sqrt(np.maximum(s2 / 3, 2 * SIGMA_F ** 2 / 3 + floor_game))
    return big, half


def power(reps):
    rng = np.random.default_rng(20261231)
    cell = []
    for leg in ("pool", "forum72", "heldout72_hpfix", "p72"):
        rep = json.loads((COOL_DIR / "record" / f"report_{leg}.json").read_text())
        cell += [1e4 * cell_mean_var(c)[1] for r in rep["pair_counts"] for c in r]
    v_cell = sum(cell) / len(cell)
    print(f"a cell's game noise (COOL's four legs, 168 cells): SD {math.sqrt(v_cell):.2f} pp; {reps} draws a row, seed 20261231")
    spreads = ((0, 0.3), (0, 0.5), (0.5, 0.5), (1.0, 0.5), (1.5, 0.5))
    sg = math.sqrt(v_cell / 14)
    print(f"\nS, the 32 teams (14 cells a file, its game noise SD {sg:.2f} pp): sigma_tau (how much the gain differs by parent) / "
          "sigma_F (fork luck) | half-width | false AHEAD at 0 | P(AHEAD) at +1.0 / +1.5 / +2.0 / +3.0 / +4.0")
    for st, sf in spreads:
        r = [_simulate(rng, reps, e, st, sf, sg, 6 * sg ** 2 / 9) for e in (0, 1.0, 1.5, 2.0, 3.0, 4.0)]
        p = [float((b - h > 0).mean()) for b, h in r]
        print(f"  {st} / {sf}: {float(np.median(r[0][1])):.2f} | {p[0]:.3f} | " + " / ".join(f"{x:.2f}" for x in p[1:]))
    sg = math.sqrt(v_cell / 21)
    print(f"\nU, unfamiliar teams (21 cells a file, SD {sg:.2f} pp), bar: lower end above -{MARGIN} pp | half-width | P(HOLDS) at a true "
          "0 / -0.5 / -1.0 / -1.5 / -2.0 / -3.0")
    for st, sf in spreads:
        r = [_simulate(rng, reps, e, st, sf, sg, 6 * sg ** 2 / 9) for e in (0, -0.5, -1.0, -1.5, -2.0, -3.0)]
        print(f"  {st} / {sf}: {float(np.median(r[0][1])):.2f} | " + " / ".join(f"{float((b - h > -MARGIN).mean()):.2f}" for b, h in r))


def kakuna_power():
    """COOL's committed record on home72 (three files against three on the same deals), the games where WE pilot one of the
    32: the paired per-game noise of the registered statistic, scaled to 1,600 games a file."""
    rec = json.loads((COOL_DIR / "record" / "kakuna_read.json").read_text())["inputs"]
    from utils.paths import repo_path
    idx = json.loads(repo_path("data", "teams", "sample", "teams.json").read_text())[:32]
    ids = {t["id"] for t in idx} | {hashlib.sha1(repo_path("data", *t["file"].split("/")).read_text().strip().encode()).hexdigest()[:10]
                                    for t in idx}
    teams = rec["teams"]["home72"]
    ours = {i for i, t in enumerate(teams) if t in ids}
    per_game, d = [], []
    for s in SEEDS:
        a, b = ([r for r in rec["cells"][f"{arm}_s{s}"]["home72"]["rows"] if r[0] in ours] for arm in ("cool", "ctl"))
        x, v, n = kakuna_pair(a, b)
        per_game.append(v * n)
        d.append(x)
    pg = sum(per_game) / 3
    vgame = 3 * (pg / KAKUNA_GAMES) / 9
    se = math.sqrt(2 * SIGMA_F ** 2 / 3 + vgame)
    print(f"COOL on home72, our team one of the 32 ({len(ours)} team ids, {n} games a file): COOL minus its control by lineage "
          + ", ".join(f"{x:+.1f}" for x in d) + f" pp (post hoc, never a read); the paired difference has a per-game SD of {math.sqrt(pg):.0f} pp "
          "(two independent games would give about 67)")
    print(f"at {KAKUNA_GAMES} games a file: SE {se:.2f} pp with the 0.5 pp of fork luck, 90 % half-width {Z90 * se:.2f} pp")
    nd = NormalDist()
    print("  true gain (pp): " + "  ".join(f"{t:5.1f}" for t in (0, 1, 2, 3, 4, 5)))
    print("  P(POSITIVE)   : " + "  ".join(f"{1 - nd.cdf((Z90 * se - t) / se):5.2f}" for t in (0, 1, 2, 3, 4, 5)))


# ----------------------------------------------------------------------------------------------------- selfcheck
def selfcheck():
    ok = True

    def check(name, cond):
        nonlocal ok
        ok &= bool(cond)
        print(f"  {'PASS' if cond else 'FAIL'}  {name}")

    m, v = cell_mean_var([100, 0, 300, 0, 100])
    check("a cell's score and its variance", abs(m - .5) < 1e-12 and abs(v - 200 * .25 / 499 / 500) < 1e-15)
    vg = {r: 0.0992 for r in SIX}
    st = lambda d: paired({**{r: 50.0 for r in CTL}, **{r: 50 + x for r, x in zip(SAMP, d)}}, vg, SAMP, CTL)
    spec = __import__("importlib.util", fromlist=["x"])
    s_ = spec.spec_from_file_location("cool_rule", COOL_DIR / "cool_rule.py")
    cr = spec.module_from_spec(s_)
    s_.loader.exec_module(cr)
    for d in ((1.5, 1.5, 1.5), (4.0, 0.0, -1.0), (-0.4, 0.2, 0.9)):
        a = st(d)
        b = cr.gate_stat({**{r: 50.0 for r in cr.ROWS[:3]}, **{r: 50 + x for r, x in zip(cr.ROWS[3:], d)}}, {r: 0.0992 for r in cr.ROWS})
        check(f"the statistic is COOL's on {d}", all(abs(a[k] - b[k]) < 1e-12 for k in ("D_pp", "lo_pp", "hi_pp", "s2_pp2")))
    u = lambda lo, hi: against(lo, hi, -MARGIN, "HOLDS", "NOT-SHOWN", "COSTS")[0]
    check("U holds at a lower end of -1.49 and not at -1.50 or -1.51", (u(-1.49, .1), u(-1.50, .1), u(-1.51, .1)) == ("HOLDS", "NOT-SHOWN", "NOT-SHOWN"))
    check("U costs only when the whole interval is under -1.5", u(-3, -1.6) == "COSTS" and u(-3, -1.4) == "NOT-SHOWN")
    check("a U gain holds", u(.2, 1.8) == "HOLDS")
    s = lambda lo, hi: against(lo, hi, 0.0, "AHEAD", "NOT-SEPARATED", "BEHIND")[0]
    check("S against 0, the boundary included", [s(.01, 2), s(.004, 2), s(-1, 1), s(-2, -.01)] == ["AHEAD", "NOT-SEPARATED", "NOT-SEPARATED", "BEHIND"])
    check("the labels", [label_of(*x) for x in (("AHEAD", "HOLDS"), ("AHEAD", "NOT-SHOWN"), ("AHEAD", "COSTS"), ("NOT-SEPARATED", "HOLDS"),
                         ("BEHIND", "HOLDS"), ("INCONCLUSIVE", "HOLDS"))] ==
          ["TUNED", "TUNED-AT-A-PRICE", "TUNED-AT-A-PRICE", "NOT-BETTER", "WORSE", "INCONCLUSIVE"])
    base = [[i, j, 2, (i + j) % 3 % 2 * 2] for i in range(20) for j in range(20)]
    up = [[a_, b_, n_, min(n_, w_ + ((a_ * 7 + b_) % 5 == 0))] for a_, b_, n_, w_ in base]
    d, var, n = kakuna_pair(up, base)
    check("the Kakuna pair is the paired difference of win rates", n == 800 and abs(d - 100 * (sum(r[3] for r in up) - sum(r[3] for r in base)) / 800) < 1e-9 and var > 0)
    k0 = kakuna_stat({**{r: base for r in CTL}, **{r: base for r in SAMP}})
    check("equal files read SPANS-ZERO at the fork-luck floor", k0["class"] == "SPANS-ZERO" and abs(k0["half_width_pp"] - Z90 * math.sqrt(.5 / 3)) < 1e-9)
    try:
        kakuna_pair(base[:-1], base)
        check("two files on other deals are refused", False)
    except SystemExit:
        check("two files on other deals are refused", True)
    check("no Kakuna game unless TUNED", verdict({"label": "NOT-BETTER", "S_class": "NOT-SEPARATED", "U_class": "HOLDS"})["kakuna"] == "NOT-PLAYED")
    print("SELFCHECK " + ("PASS" if ok else "FAIL"))
    return 0 if ok else 1


def main(argv):
    ap = argparse.ArgumentParser(prog="tune_rule.py")
    sub = ap.add_subparsers(dest="cmd", required=True)
    sub.add_parser("selfcheck")
    sub.add_parser("kakuna-power")
    sub.add_parser("power").add_argument("--reps", type=int, default=100000)
    g = sub.add_parser("gate")
    g.add_argument("--s", nargs=2, required=True)
    g.add_argument("--u", nargs=3, required=True)
    g.add_argument("--pool")
    v = sub.add_parser("verdict")
    v.add_argument("--gate", required=True)
    v.add_argument("--record")
    for p in (g, v):
        p.add_argument("--out", required=True)
    a = ap.parse_args(argv)
    if a.cmd == "selfcheck":
        return selfcheck()
    if a.cmd == "power":
        return power(a.reps) or 0
    if a.cmd == "kakuna-power":
        return kakuna_power() or 0
    if a.cmd == "gate":
        out = gate(a.s, a.u, a.pool)
        rc = 6 if out["label"] == "INCONCLUSIVE" else 0
    else:
        out = verdict(json.loads(Path(a.gate).read_text()), json.loads(Path(a.record).read_text()) if a.record else None)
        rc = 3 if out["label"] == "VOID" else 0
    Path(a.out).write_text(json.dumps(out, indent=1) + "\n")
    print(f"SAMPLE-TUNE {a.cmd}: {out['label']}" + "".join(f"\n  - {x}" for x in out.get("inconclusive", []) + out.get("void", [])))
    return rc


if __name__ == "__main__":
    sys.exit(main(sys.argv[1:]))
