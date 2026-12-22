"""AVG: the frozen rule of the registration (PREREG §5, §6). A record, never a tool: nothing imports it.

    python avg_rule.py selfcheck                                          # hand-built cases; exit 0 = all pass
    python avg_rule.py power [--reps N]                                   # the rule's operating characteristics
    python avg_rule.py decide --legs F.json H.json P.json --out decide.json

stdlib + numpy. H[f] = the unweighted mean of file f's 21 cells (7 references x 3 unfamiliar panels), in in-house pp
(a cell = wins plus half the draws over its 1,000 games). d_N = H[avg_s737N] - H[fin_s737N]; D = the mean of the three.

    V_GAME   = the six files' own game-noise variance of H, from each cell's five-way pair counts, summed / 9
    V        = max(s2 / 3, V_GAME)          s2 = the sample variance of the three d_N (2 df)
    interval = D -+ z(0.95) sqrt(V)         (90 %)

    AHEAD iff lo > 0; BEHIND iff hi < 0; NOT-SEPARATED otherwise; INCONCLUSIVE when a leg is not the registered one.
    COOL-LICENSED iff AHEAD or D >= +0.3; else COOL-NOT-LICENSED (INCONCLUSIVE: NO-READING, nothing is licensed).

An end within EPS (0.005 pp) of 0 is AT-BOUNDARY and yields NOT-SEPARATED; a D within EPS of +0.3 does not pass the
point bar (root rule 8). The training-luck floor of G3's and H1's gates is NOT in V: nothing is trained here (the
orchestrator's ruling, PREREG §5.2). H1's wider interval is REPORTED beside and decides nothing; the label
WIDER-RULE-DISAGREES is printed when its class word is another one.
"""
import argparse
import json
import math
import sys
from pathlib import Path
from statistics import NormalDist

import numpy as np

HERE = Path(__file__).resolve().parent
FILES = HERE / "files.json"
G1_FILES = HERE.parent / "g1_refcal_2026-12-19" / "files.json"
U = ("forum72", "heldout72_hpfix", "p72")
SEEDS = (7371, 7372, 7373)
ROWS = tuple(f"fin_s{s}" for s in SEEDS) + tuple(f"avg_s{s}" for s in SEEDS)
REPORT_SCHEMA = "avg3_leg_v1"
PLAY_PIN = "15136b61634b667bb9da5ccc6647ff9265238829"
PAIRS = 500
LEVELS = (0.0, 0.25, 0.5, 0.75, 1.0)          # a mirrored pair's score, ascending, from the row's side
Z90 = NormalDist().inv_cdf(0.95)
T90_2DF = 2.919985580355516
EPS = 0.005
COOL_BAR = 0.3                                 # in-house pp
SIGMA_F = 0.5                                  # H1's floor, for the REPORTED wider interval only
B_S = {"point": 0.545345210008485, "lo": 0.2933540171386449, "hi": 0.7242984357982483}   # G1's slope
AHEAD, BEHIND, NOT_SEP, INCONCLUSIVE = "AHEAD", "BEHIND", "NOT-SEPARATED", "INCONCLUSIVE"
YES, NO, NONE = "COOL-LICENSED", "COOL-NOT-LICENSED", "NO-READING"


def file_stats(counts_by_leg):
    """``[leg][cell][5 counts]`` of one row -> (H in pp, the game-noise variance of H in pp^2)."""
    ms, vs = [], []
    for leg in counts_by_leg:
        for c in leg:
            n = sum(c)
            m = math.fsum(lv * k for lv, k in zip(LEVELS, c)) / n
            ms.append(100 * m)
            vs.append(1e4 * math.fsum(k * (lv - m) ** 2 for lv, k in zip(LEVELS, c)) / (n - 1) / n)
    return math.fsum(ms) / len(ms), math.fsum(vs) / len(vs) ** 2


def classify(d, half):
    lo, hi = d - half, d + half
    near = abs(lo) < EPS or abs(hi) < EPS
    return (AHEAD if lo > 0 and not near else BEHIND if hi < 0 and not near else NOT_SEP), near


def stat(h, vg):
    d = [h[f"avg_s{s}"] - h[f"fin_s{s}"] for s in SEEDS]
    big = math.fsum(d) / 3
    s2 = math.fsum((x - big) ** 2 for x in d) / 2
    v_game = math.fsum(vg[r] for r in ROWS) / 9
    half = Z90 * math.sqrt(max(s2 / 3, v_game))
    cls, near = classify(big, half)
    w_half = Z90 * math.sqrt(max(s2 / 3, 2 * SIGMA_F ** 2 / 3 + v_game))
    w_cls, _ = classify(big, w_half)
    t_half = T90_2DF * math.sqrt(s2 / 3)
    bar = big > COOL_BAR and abs(big - COOL_BAR) >= EPS
    return {"d_pp": {f"s{s}": x for s, x in zip(SEEDS, d)}, "D_pp": big, "lo_pp": big - half, "hi_pp": big + half,
            "half_width_pp": half, "level": 0.9, "s2_pp2": s2, "v_game_pp2": v_game, "class": cls, "at_boundary": near,
            "point_at_cool_bar": abs(big - COOL_BAR) < EPS, "cool": YES if cls == AHEAD or bar else NO,
            "labels": (["SAMPLE-WIDER"] if s2 / 3 > v_game else []) + (["WIDER-RULE-DISAGREES"] if w_cls != cls else []),
            "reported": {"h1_rule_interval": {"lo_pp": big - w_half, "hi_pp": big + w_half, "class_word": w_cls,
                                              "note": "H1's gate rule, with its floor for training luck; decides nothing"},
                         "student_t_2df": {"lo_pp": big - t_half, "hi_pp": big + t_half},
                         "converted_by_b_S_kakuna_pp": B_S["point"] * big}}


def leg_problems(rep, leg, rows, refs):
    want = {"schema": REPORT_SCHEMA, "leg": leg, "panel": leg, "read": True, "rehearsal": False, "pairs": PAIRS,
            "play_pin": PLAY_PIN, "row_ids": list(ROWS), "row_sha256": [rows[r] for r in ROWS],
            "col_ids": [i for i, _ in refs], "col_sha256": [s for _, s in refs], "inconclusive": []}
    probs = [f"{leg}: {k} is not the registered one" for k, v in want.items() if rep.get(k) != v]
    if len(rep.get("regime_ids") or []) != 1:
        probs.append(f"{leg}: not one regime")
    pc = rep.get("pair_counts")
    if not (isinstance(pc, list) and len(pc) == 6 and all(len(r) == 7 and all(sum(c) == PAIRS for c in r) for r in pc)):
        probs.append(f"{leg}: pair_counts is not 6 x 7 cells of {PAIRS} pairs")
    return probs


def decide(paths):
    doc = json.loads(FILES.read_text())
    rows = {e["id"]: e["sha256"] for e in doc["calibrated"]}
    refs = [(e["id"], e["sha256"]) for e in doc["references"]]
    if tuple(rows) != ROWS or refs != [(e["id"], e["sha256"]) for e in json.loads(G1_FILES.read_text())["references"]]:
        raise SystemExit(f"{FILES} is not the registered manifest")
    reps = {}
    for p in paths:
        r = json.loads(Path(p).read_text())
        reps[r.get("leg")] = r
    out = {"schema": "avg3_decide_v1", "prereg": "designs/research_state/measurements/avg_2026-12-22/PREREG.md"}
    if len(paths) != 3 or set(reps) != set(U):
        return dict(out, **{"class": INCONCLUSIVE, "cool": NONE, "inconclusive": [f"legs {sorted(map(str, reps))}"]})
    probs = [x for leg in U for x in leg_problems(reps[leg], leg, rows, refs)]
    if len({x for leg in U for x in reps[leg].get("regime_ids") or []}) != 3:
        probs.append("the three legs are not three regimes")
    venues = sorted({(v.get("device"), v.get("backend")) for leg in U for v in reps[leg].get("played_on") or []})
    if len(venues) != 1:
        probs.append(f"the legs were played on {venues}, not one venue")
    if probs:
        return dict(out, **{"class": INCONCLUSIVE, "cool": NONE, "inconclusive": probs})
    h, vg, per = {}, {}, {}
    for i, r in enumerate(ROWS):
        h[r], vg[r] = file_stats([reps[leg]["pair_counts"][i] for leg in U])
    for leg in U:
        hp = {r: file_stats([reps[leg]["pair_counts"][i]])[0] for i, r in enumerate(ROWS)}
        per[leg] = math.fsum(hp[f"avg_s{s}"] - hp[f"fin_s{s}"] for s in SEEDS) / 3
    st = stat(h, vg)
    st["reported"]["per_panel_D_pp"] = per
    return dict(out, inconclusive=[], venue=list(venues[0]), H_pp=h, game_noise_var_pp2=vg, **st,
                next="a Kakuna read, a separate unit" if st["class"] == AHEAD else "no Kakuna read")


def power(reps):
    rng, sg = np.random.default_rng(20261222), 0.315        # a file's game-noise SD of H, G1's median
    vgame = 6 * sg ** 2 / 9
    print(f"{reps} reps a row, seed 20261222; d_N = effect + spread_N + game noise ({sg} pp a file); SE of D from game "
          f"noise alone {math.sqrt(vgame):.3f}, half-width {Z90 * math.sqrt(vgame):.2f} pp")
    print("spread SD of the true lead across lineages | true D (pp): P(AHEAD) / P(COOL-LICENSED) / P(AHEAD by H1's rule)")
    for sd in (0.0, 0.3, 0.6):
        cells = []
        for eff in (-0.5, 0.0, 0.3, 0.5, 0.65, 1.0, 1.5):
            d = eff + rng.normal(0, math.sqrt(sd ** 2 + 2 * sg ** 2), (reps, 3))
            m, s2 = d.mean(1), d.var(1, ddof=1)
            a = m - Z90 * np.sqrt(np.maximum(s2 / 3, vgame)) > EPS
            w = m - Z90 * np.sqrt(np.maximum(s2 / 3, vgame + 2 * SIGMA_F ** 2 / 3)) > EPS
            cells.append(f"{eff:+.2f}: {a.mean():.2f} / {(a | (m >= COOL_BAR + EPS)).mean():.2f} / {w.mean():.2f}")
        print(f"  {sd}: " + "; ".join(cells))


def selfcheck():
    ok = True

    def check(name, cond):
        nonlocal ok
        ok &= bool(cond)
        print(f"  {'PASS' if cond else 'FAIL'}  {name}")

    vg = {r: 0.0992 for r in ROWS}
    hh = lambda d: {**{f"fin_s{s}": 50.0 for s in SEEDS}, **{f"avg_s{s}": 50.0 + x for s, x in zip(SEEDS, d)}}
    m, v = file_stats([[[100, 0, 300, 0, 100]] * 7] * 3)
    check("a file's H and its variance", abs(m - 50) < 1e-9 and abs(v - 1e4 * (200 * .25 / 499) / 500 / 21) < 1e-9)
    half = Z90 * math.sqrt(6 * 0.0992 / 9)
    s = stat(hh([0.6] * 3), vg)
    check("equal pairs: game noise alone runs, half-width 0.42", s["labels"][:1] != ["SAMPLE-WIDER"] and abs(s["half_width_pp"] - half) < 1e-9 and 0.41 < half < 0.43)
    check("D = +0.6: AHEAD, COOL-LICENSED, H1's rule disagrees and is labelled", (s["class"], s["cool"], s["labels"]) == (AHEAD, YES, ["WIDER-RULE-DISAGREES"]))
    s = stat(hh([1.5] * 3), vg)
    check("D = +1.5: AHEAD under both rules, no label", s["class"] == AHEAD and s["labels"] == [])
    s = stat(hh([0.35] * 3), vg)
    check("D = +0.35: NOT-SEPARATED, COOL-LICENSED on the point", (s["class"], s["cool"]) == (NOT_SEP, YES))
    s = stat(hh([0.2] * 3), vg)
    check("D = +0.2: NOT-SEPARATED, COOL-NOT-LICENSED", (s["class"], s["cool"]) == (NOT_SEP, NO))
    check("D = +0.302: at the bar's boundary, NOT licensed", stat(hh([0.302] * 3), vg)["cool"] == NO)
    s = stat(hh([-0.6] * 3), vg)
    check("D = -0.6: BEHIND, COOL-NOT-LICENSED", (s["class"], s["cool"]) == (BEHIND, NO))
    s = stat(hh([3.0, 0.0, -0.6]), vg)
    check("spread pairs: the sample variance runs, NOT-SEPARATED at D = +0.8", s["class"] == NOT_SEP and "SAMPLE-WIDER" in s["labels"] and abs(s["D_pp"] - 0.8) < 1e-9)
    check("an end within 0.005 pp of 0 is AT-BOUNDARY and NOT-SEPARATED", stat(hh([half + 0.004] * 3), vg)["class"] == NOT_SEP and stat(hh([half + 0.006] * 3), vg)["class"] == AHEAD)
    print("SELFCHECK " + ("PASS" if ok else "FAIL"))
    return 0 if ok else 1


def main(argv=None):
    ap = argparse.ArgumentParser(prog="avg_rule.py")
    sub = ap.add_subparsers(dest="cmd", required=True)
    sub.add_parser("selfcheck")
    sub.add_parser("power").add_argument("--reps", type=int, default=50000)
    d = sub.add_parser("decide")
    d.add_argument("--legs", nargs=3, required=True)
    d.add_argument("--out", required=True)
    a = ap.parse_args(argv)
    if a.cmd == "selfcheck":
        return selfcheck()
    if a.cmd == "power":
        return power(a.reps)
    if Path(a.out).exists():
        raise SystemExit(f"REFUSED: {a.out} exists (one decision)")
    rec = decide(a.legs)
    Path(a.out).write_text(json.dumps(rec, indent=1) + "\n")
    print(json.dumps(rec, indent=1))
    return 0 if rec["class"] != INCONCLUSIVE else 6


if __name__ == "__main__":
    sys.exit(main())
