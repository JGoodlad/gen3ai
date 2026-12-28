"""GROW-1: the frozen rules (§5.3): gate A's point rule, gate B's statistic, the two lineage-1 looks. A record, never a tool.

    python grow1_rule.py selfcheck                                    # hand-built cases; exit 0 = all pass
    python grow1_rule.py decide --cross <a1|a|a2|b1|b> --legs F.json H.json P.json [--handover 1=0 2=0 3=0] --out out.json

``--legs``: the three panel legs' ``report.json`` of ``main.refcal.cross --registration grow1_<cross>``. ``--handover``: the exit code of
``main.online_teacher handover`` for each student (0 PASS, 11 HOLD); gates ``a`` and ``a2`` need all three. H[f] = the mean of file f's
21 cells (7 references x 3 panels), in pp; d_N = H[student N] - H[its pair]; D = the mean of the three.

    a, a2   CONTINUE iff D >= -1.0 and every hand-over check passes; else SECOND-20M (a), STOP-ROUTE (a2). A POINT rule: it says
            "close enough to go on", never "equal to the teacher"
    b       COOL's: V = max(s2 / 3, 2 SIGMA_F^2 / 3 + the six files' game noise / 9); D -+ 1.645 sqrt(V). AHEAD iff the lower end is
            above 0, else NOT-AHEAD, with BEHIND beside it iff the upper end is under 0
    a1, b1  STOP iff d_1 <= -4.0 (a1), <= -3.0 (b1); else GO-ON, which says nothing and quotes no number

A tie never helps the student: a point within 0.005 pp of its bar FAILS it (gates and looks), an end within 0.005 pp of 0 is
not above it. A leg that is missing, short, of another file, pin or schedule seed: INCONCLUSIVE, exit 4. Stdlib only."""
import argparse
import json
import math
import sys
from pathlib import Path
from statistics import NormalDist

HERE = Path(__file__).resolve().parent
G1 = HERE.parent / "g1_refcal_2026-12-19" / "files.json"
U = ("forum72", "heldout72_hpfix", "p72")
PLAY_PIN, PAIRS = "15136b61634b667bb9da5ccc6647ff9265238829", 500
LEVELS = (0.0, 0.25, 0.5, 0.75, 1.0)           # a mirrored pair's score, from the row's side
SIGMA_F, Z90, EPS = 0.5, NormalDist().inv_cdf(0.95), 0.005
GATE_A_PP, STOP_A_PP, STOP_B_PP = -1.0, -4.0, -3.0
#: cross -> (schedule seed, the control family, the student family, the REPORTED families, lineages)
CROSSES = {"a1": (7, "tea", "stu", (), (1,)), "a": (4, "tea", "stu", (), (1, 2, 3)), "a2": (5, "tea", "stu40", (), (1, 2, 3)),
           "b1": (8, "ctl", "grown", (), (1,)), "b": (6, "ctl", "grown", ("tea", "cool"), (1, 2, 3))}


def row_ids(cross):
    _seed, ctl, stu, reported, lin = CROSSES[cross]
    return [f"{fam}_l{n}" for fam in (ctl, *reported, stu) for n in lin]


def file_stats(legs):
    """``[leg][7 cells][5 counts]`` of one row -> (H, the game-noise variance of H), pp and pp^2."""
    ms, vs = [], []
    for counts in (c for leg in legs for c in leg):
        n = sum(counts)
        m = math.fsum(lv * c for lv, c in zip(LEVELS, counts)) / n
        ms.append(100 * m)
        vs.append(1e4 * math.fsum(c * (lv - m) ** 2 for lv, c in zip(LEVELS, counts)) / (n - 1) / n)
    return math.fsum(ms) / len(ms), math.fsum(vs) / len(ms) ** 2


def gate_a(d, handover, second):
    """The point rule. ``handover``: {lineage: exit code}."""
    big = math.fsum(d) / 3
    near = abs(big - GATE_A_PP) < EPS
    ok = big >= GATE_A_PP and not near and sorted(handover) == [1, 2, 3] and all(c == 0 for c in handover.values())
    return {"class": "CONTINUE" if ok else ("STOP-ROUTE" if second else "SECOND-20M"), "D_pp": big, "at_boundary": near,
            "handover": {str(k): "PASS" if v == 0 else "HOLD" for k, v in sorted(handover.items())}}


def gate_b(d, v_game):
    """COOL's statistic. ``v_game``: the six paired files' game-noise variances, summed over 9."""
    big = math.fsum(d) / 3
    s2 = math.fsum((x - big) ** 2 for x in d) / 2
    v_floor = 2 * SIGMA_F ** 2 / 3 + v_game
    v = max(s2 / 3, v_floor)
    lo, hi = big - Z90 * math.sqrt(v), big + Z90 * math.sqrt(v)
    return {"class": "AHEAD" if lo > 0 and not abs(lo) < EPS else "NOT-AHEAD", "labels": (["BEHIND"] if hi < 0 and not abs(hi) < EPS else [])
            + (["SAMPLE-WIDER"] if s2 / 3 > v_floor else []), "D_pp": big, "lo_pp": lo, "hi_pp": hi, "level": 0.9, "s2_pp2": s2,
            "v_floor_pp2": v_floor, "at_boundary": abs(lo) < EPS or abs(hi) < EPS}


def look(d1, bar):
    """STOP only; a point at the bar, or within EPS above it, stops."""
    return {"class": "STOP" if d1 <= bar + EPS else "GO-ON", "d_pp": d1, "bar_pp": bar}


def leg_problems(rep, leg, cross, rows, refs):
    want = {"schema": f"grow1_{cross}_leg_v1", "leg": leg, "panel": leg, "read": True, "rehearsal": False, "pairs": PAIRS, "play_pin": PLAY_PIN,
            "schedule_seed": CROSSES[cross][0], "row_ids": [i for i, _ in rows], "row_sha256": [s for _, s in rows],
            "col_ids": [i for i, _ in refs], "col_sha256": [s for _, s in refs]}
    probs = [f"{leg}: {k} is not the registered value" for k, v in want.items() if rep.get(k) != v or type(rep.get(k)) is not type(v)]
    if rep.get("inconclusive") or len(rep.get("regime_ids") or []) != 1:
        probs.append(f"{leg}: it lists inconclusive reasons, or more than one regime")
    pc = rep.get("pair_counts")
    if not (isinstance(pc, list) and len(pc) == len(rows) and all(len(r) == 7 and all(sum(c) == PAIRS for c in r) for r in pc)):
        probs.append(f"{leg}: pair_counts is not {len(rows)} x 7 cells of exactly {PAIRS} pairs")
    return probs


def registered(cross):
    doc = json.loads((HERE / f"files_{cross}.json").read_text())
    rows = [(e["id"], e["sha256"]) for e in doc["calibrated"]]
    refs = [(e["id"], e["sha256"]) for e in json.loads(G1.read_text())["references"]]
    probs = [] if [i for i, _ in rows] == row_ids(cross) else [f"files_{cross}.json holds rows {[i for i, _ in rows]}: the students are not armed"]
    if [(e["id"], e["sha256"]) for e in doc["references"]] != refs:
        probs.append(f"files_{cross}.json's references are not G1's seven")
    return rows, refs, probs


def decide(cross, reports, handover=None, known=None):
    seed, ctl, stu, reported, lin = CROSSES[cross]
    rows, refs, probs = known or registered(cross)
    out = {"schema": "grow1_decision_v1", "cross": cross, "schedule_seed": seed}
    if sorted(str(r.get("leg")) for r in reports) != sorted(U):
        probs = probs + ["the legs are not one each of the three panels"]
    else:
        reports = sorted(reports, key=lambda r: U.index(r["leg"]))
        probs = probs + [p for r in reports for p in leg_problems(r, r["leg"], cross, rows, refs)]
        if len({json.dumps(sorted({(v.get("device"), v.get("backend")) for v in r.get("played_on") or []})) for r in reports}) != 1:
            probs.append("the legs were not played on one venue")
    if cross in ("a", "a2") and sorted(handover or {}) != [1, 2, 3]:
        probs.append("a hand-over check is missing")
    if probs:
        return dict(out, **{"class": "INCONCLUSIVE", "problems": probs})
    st = {i: file_stats([r["pair_counts"][k] for r in reports]) for k, (i, _) in enumerate(rows)}
    d = [st[f"{stu}_l{n}"][0] - st[f"{ctl}_l{n}"][0] for n in lin]
    if len(lin) == 1:
        return dict(out, **look(d[0], STOP_A_PP if cross == "a1" else STOP_B_PP))
    res = gate_a(d, handover, cross == "a2") if ctl == "tea" else gate_b(d, math.fsum(st[f"{f}_l{n}"][1] for f in (ctl, stu) for n in lin) / 9)
    rep = {f"students_minus_{f}_pp": [st[f"{stu}_l{n}"][0] - st[f"{f}_l{n}"][0] for n in lin] for f in reported}
    per = {leg: [file_stats([r["pair_counts"][[i for i, _ in rows].index(f"{stu}_l{n}")]])[0] - file_stats([r["pair_counts"][[i for i, _ in rows].index(f"{ctl}_l{n}")]])[0]
                 for n in lin] for leg, r in zip(U, reports)}
    return dict(out, **res, d_pp=d, H_pp={i: x[0] for i, x in st.items()}, reported={**rep, "per_panel_d_pp": per})


def fake(cross, leads, refs, rows, pairs_won=250):
    """Three reports whose students lead their pair by ``leads`` pp on every cell."""
    _s, ctl, stu, _r, lin = CROSSES[cross]
    def cell(pp):
        k = round((pp + 100 * pairs_won / PAIRS) * PAIRS / 100)
        return [PAIRS - k, 0, 0, 0, k]
    lead = {f"{stu}_l{n}": x for n, x in zip(lin, leads)}
    return [{"schema": f"grow1_{cross}_leg_v1", "leg": leg, "panel": leg, "read": True, "rehearsal": False, "pairs": PAIRS, "play_pin": PLAY_PIN,
             "schedule_seed": CROSSES[cross][0], "row_ids": [i for i, _ in rows], "row_sha256": [s for _, s in rows], "col_ids": [i for i, _ in refs],
             "col_sha256": [s for _, s in refs], "inconclusive": [], "regime_ids": [leg], "played_on": [{"device": "cuda", "backend": "graph"}],
             "pair_counts": [[cell(lead.get(i, 0.0))] * 7 for i, _ in rows]} for leg in U]


def selfcheck():
    ok = True

    def check(name, cond):
        nonlocal ok
        ok &= bool(cond)
        print(f"  {'PASS' if cond else 'FAIL'}  {name}")
    P = {1: 0, 2: 0, 3: 0}
    check("gate A: D = -0.9 with three PASSes is CONTINUE", gate_a([-0.9] * 3, P, False)["class"] == "CONTINUE")
    check("gate A: D = -1.2 is a second 20M, and STOP-ROUTE the second time", gate_a([-1.2] * 3, P, False)["class"] == "SECOND-20M" and gate_a([-1.2] * 3, P, True)["class"] == "STOP-ROUTE")
    check("gate A: a D 0.004 pp above its bar is a tie and fails", gate_a([-0.996] * 3, P, False)["class"] == "SECOND-20M")
    check("gate A: a D 0.006 pp above its bar passes", gate_a([-0.994] * 3, P, False)["class"] == "CONTINUE")
    check("gate A: one HOLD of the hand-over fails a D of +2", gate_a([2.0] * 3, {1: 0, 2: 11, 3: 0}, True)["class"] == "STOP-ROUTE")
    check("gate A reads the mean, not the worst pair", gate_a([1.0, 1.0, -4.5], P, False)["class"] == "CONTINUE")
    vg = 6 * 0.315 ** 2 / 9
    half = Z90 * math.sqrt(2 * 0.25 / 3 + vg)
    check("gate B: the floor's half-width is COOL's, 0.79 pp", 0.78 < half < 0.80)
    check("gate B: +1.5 is AHEAD, +0.5 NOT-AHEAD", gate_b([1.5] * 3, vg)["class"] == "AHEAD" and gate_b([0.5] * 3, vg)["class"] == "NOT-AHEAD")
    check("gate B: -1.5 is NOT-AHEAD with BEHIND beside it; -0.5 without", gate_b([-1.5] * 3, vg)["labels"] == ["BEHIND"] and gate_b([-0.5] * 3, vg)["labels"] == [])
    check("gate B: a lower end within 0.005 pp of 0 is NOT-AHEAD", gate_b([half + 0.004] * 3, vg)["class"] == "NOT-AHEAD" and gate_b([half + 0.006] * 3, vg)["class"] == "AHEAD")
    st = gate_b([4.0, 0.0, -1.0], vg)
    check("gate B: spread pairs use the sample's variance (s2 = 7)", st["labels"] == ["SAMPLE-WIDER"] and abs(st["s2_pp2"] - 7) < 1e-9 and st["class"] == "NOT-AHEAD")
    check("the looks stop at -4.0 (A) and -3.0 (B), a tie included", look(-3.996, STOP_A_PP)["class"] == "STOP" and look(-3.99, STOP_A_PP)["class"] == "GO-ON"
          and look(-3.0, STOP_B_PP)["class"] == "STOP" and look(-2.9, STOP_B_PP)["class"] == "GO-ON")
    refs = [(f"r{k}", f"{k}" * 64) for k in range(7)]
    for cross, leads, want in (("a1", [-6], "STOP"), ("a", [0, -1, -1], "CONTINUE"), ("a2", [-3, -3, -3], "STOP-ROUTE"), ("b1", [1], "GO-ON"), ("b", [3, 2, 3], "AHEAD")):
        rows = [(i, f"sha of {i}") for i in row_ids(cross)]
        rep, known = fake(cross, leads, refs, rows), (rows, refs, [])
        got = decide(cross, rep, P, known)
        check(f"{cross}: end to end on reports with leads {leads}: {want}", got["class"] == want)
        for what, change in (("another schedule seed", {"schedule_seed": 0}), ("a rehearsal", {"rehearsal": True}), ("another file", {"row_sha256": ["x"] * len(rows)}),
                             ("a short cell", {"pair_counts": [[[1, 0, 0, 0, 1]] * 7] * len(rows)})):
            bad = [dict(rep[0], **change), *rep[1:]]
            check(f"{cross}: {what} is INCONCLUSIVE", decide(cross, bad, P, known)["class"] == "INCONCLUSIVE")
        check(f"{cross}: two legs are INCONCLUSIVE", decide(cross, rep[:2], P, known)["class"] == "INCONCLUSIVE")
    print("GROW1-RULE selfcheck: " + ("OK" if ok else "FAIL"))
    return 0 if ok else 1


def main():
    ap = argparse.ArgumentParser()
    sub = ap.add_subparsers(dest="cmd", required=True)
    sub.add_parser("selfcheck")
    p = sub.add_parser("decide")
    p.add_argument("--cross", choices=sorted(CROSSES), required=True)
    p.add_argument("--legs", nargs=3, required=True)
    p.add_argument("--handover", nargs="*", default=[])
    p.add_argument("--out", required=True)
    a = ap.parse_args()
    if a.cmd == "selfcheck":
        return selfcheck()
    if Path(a.out).exists():
        sys.exit(f"{a.out} exists: a cross is decided once")
    out = decide(a.cross, [json.loads(Path(x).read_text()) for x in a.legs], {int(k): int(v) for k, v in (x.split("=") for x in a.handover)})
    Path(a.out).write_text(json.dumps(out, indent=1) + "\n")
    print(f"GROW1 {a.cross}: {out['class']}")                 # the class alone: the numbers are in the file
    return 4 if out["class"] == "INCONCLUSIVE" else 0


if __name__ == "__main__":
    sys.exit(main())
