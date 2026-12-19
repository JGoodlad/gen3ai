"""Z3's registered labels (PREREG §4), read from the two `main.reads` RECORDS of rule `b1_kakuna`, and its power.

A frozen record of this registration, never a tool. The rule classifies each read's deciding contrast (two-way
analytic interval at 0.90, the wider of `our_team` / `dyadic`): POSITIVE / NEGATIVE / SPANS-ZERO. This file maps
that class and the point estimate to the factor's label, by exact fractions (`rules_search_headroom.cmp`, an estimate
within EPS_PP of 0 counting as not above it: root rule 8):

    AHEAD                POSITIVE
    LEVEL-POINT-UP       SPANS-ZERO and psi > 0
    LEVEL-POINT-DOWN     SPANS-ZERO and psi <= 0
    BEHIND               NEGATIVE

and to G4's gate for that factor: ELIGIBLE iff AHEAD or LEVEL-POINT-UP, else NOT-ELIGIBLE.

    python z3_rule.py verdict <z3a record.json> <z3b record.json> [--out verdict.json]    exit 0, or 3 if either is VOID
    python z3_rule.py selfcheck
    python z3_rule.py power       the two contrasts' reach at team terms MEASURED on X75's committed record

Run from the repo root with PYTHONPATH=src (the env's interpreter). No game is played and no state is opened.
"""
import hashlib
import json
import math
import sys
from pathlib import Path

import numpy as np

from main.b1 import kakuna_rule as kr
from main.reads.rules_search_headroom import cmp

HERE = Path(__file__).resolve().parent
MEAS = HERE.parent
EPS_PP = kr.EPS_PP
#: factor -> (the spec file, its registered sha256, the read's name, the deciding contrast)
READS = {"breadth": ("read_spec_breadth_50m.json", "4953196f02f6590e0f7ab4455a80ea878ddc4ae1a21a3e589ecebd3ffd336832",
                     "z3a_b1_breadth_50m_2026-12-19", "breadth_F"),
         "width": ("read_spec_width_100m.json", "67b09ed30a61eb8beeb193e7e9b1079917d6b879a9294dcb5aa94b6b2ac4f714",
                   "z3b_b1_width_100m_2026-12-19", "width_U")}
AHEAD, UP, DOWN, BEHIND, VOID = "AHEAD", "LEVEL-POINT-UP", "LEVEL-POINT-DOWN", "BEHIND", "VOID"
ELIGIBLE, NOT_ELIGIBLE = "ELIGIBLE", "NOT-ELIGIBLE"
X75_RECORD = MEAS / "x75_b1_dose_2026-12-07" / "record" / "kakuna_read.json"
LEVEL = 0.90


def label(cls, psi_pp):
    """The factor's label from the rule's class of the deciding contrast and its point estimate."""
    if cls == kr.POSITIVE:
        return AHEAD
    if cls == kr.NEGATIVE:
        return BEHIND
    if cls != kr.SPANS:
        raise ValueError(f"not a class of the rule: {cls!r}")
    up, _near = cmp(psi_pp, 0, EPS_PP, above=True)
    return UP if up else DOWN


def gate(lab):
    return ELIGIBLE if lab in (AHEAD, UP) else NOT_ELIGIBLE


def void_reasons(record, factor):
    _file, sha, read, name = READS[factor]
    why = []
    if record.get("rule") != "b1_kakuna":
        why.append(f"the record's rule is {record.get('rule')!r}, not b1_kakuna")
    if record.get("read") != read or record.get("spec_sha256") != sha:
        why.append(f"the record is {record.get('read')!r} at spec {record.get('spec_sha256')!r}, not {read} at {sha}")
    if (record.get("completeness") or {}).get("class") != "COMPLETE":
        why.append(f"the record's completeness is {(record.get('completeness') or {}).get('class')!r}, not COMPLETE")
    if record.get("cells_inconclusive"):
        why.append(f"cells_inconclusive: {record['cells_inconclusive']}")
    dec = (record.get("decision") or {}).get("decision") or {}
    if dec.get("class") != kr.CLASSIFIED:
        why.append(f"the rule's decision is {dec.get('class')!r}: {dec.get('reasons')}")
    elif name not in (dec.get("contrasts") or {}):
        why.append(f"the rule's verdict line carries no deciding contrast {name}")
    return why


def factor_verdict(record, factor):
    name = READS[factor][3]
    why = void_reasons(record, factor)
    base = {"factor": factor, "read": record.get("read"), "spec_sha256": record.get("spec_sha256"), "contrast": name,
            "rule_verdict_line": record.get("verdict")}
    if why:
        return dict(base, label=VOID, g4=VOID, void=why)
    c = record["decision"]["contrasts"][name]
    lab = label(c["class"], c["psi_pp"])
    reported = {k: {"psi_pp": v["psi_pp"], "lo_pp": v["lo_pp"], "hi_pp": v["hi_pp"], "class": v["class"]}
                for k, v in record["decision"]["contrasts"].items() if k != name}
    return dict(base, label=lab, g4=gate(lab), rule_class=c["class"], at_boundary=c["at_boundary"],
                psi_pp=c["psi_pp"], lo_pp=c["lo_pp"], hi_pp=c["hi_pp"], level=record["decision"]["level"],
                deciding_scheme=c["deciding_scheme"], s2_pp2=c["s2_pp2"], df_s=c["df_s"],
                df=c["schemes"][c["deciding_scheme"]]["df"], reported=reported, void=[])


def verdict(rec_a, rec_b):
    out = {"schema": "z3_verdict_v1", "breadth": factor_verdict(rec_a, "breadth"),
           "width": factor_verdict(rec_b, "width")}
    out["line"] = "; ".join(f"{f} {out[f]['label']} ({out[f]['g4']})" for f in ("breadth", "width"))
    return out


def show(v):
    print(f"Z3: {v['line']}")
    for f in ("breadth", "width"):
        x = v[f]
        if x["void"]:
            print(f"  {f}: VOID: " + "; ".join(x["void"]))
            continue
        print(f"  {f}: {x['contrast']} {x['psi_pp']:+.2f} pp, {int(round(100 * x['level']))} % [{x['lo_pp']:+.2f}, "
              f"{x['hi_pp']:+.2f}] ({x['deciding_scheme']}, {x['df']:.1f} df, seed variance {x['s2_pp2']:.2f} pp^2 on "
              f"{x['df_s']} df) {x['rule_class']}" + (" AT-BOUNDARY" if x["at_boundary"] else "")
              + f" => {x['label']}, G4 {x['g4']}")
        for k, r in x["reported"].items():
            print(f"      reported {k}: {r['psi_pp']:+.2f} pp [{r['lo_pp']:+.2f}, {r['hi_pp']:+.2f}] {r['class']}")


# ------------------------------------------------------------------------------------------------ power
def team_terms(data, arms, coef, pw):
    """(sum of w_r^2, V_T, V_TS, df_T) in pp^2 of one contrast shape on banked cells: the wider scheme by V_TS."""
    w_run = kr.run_weights({a: list(arms[a]) for a in coef}, coef)
    terms = kr.linear_terms(data, w_run, pw)
    best = None
    for s in kr.SCHEMES:
        tv = kr.team_variance(terms, data, s)
        row = (1e4 * tv["v_t"], 1e4 * tv["v_ts"], tv["df_t"], s)
        if best is None or max(row[0], row[1]) > max(best[0], best[1]):
            best = row
    return (math.fsum(w * w for w in w_run.values()),) + best


def reach(sw2, v_t, v_ts, df_t, df_s, sigma, deltas, rng, n=200_000):
    """P(label) at each true effect: psi_hat ~ N(delta, sigma^2 sum w^2 + V_T), the seed variance estimate
    sigma^2 chi2(df_S) / df_S, the rule's composition and Satterthwaite df, level 0.90."""
    from scipy.stats import t as student_t

    s2 = sigma * sigma * rng.chisquare(df_s, n) / df_s
    a = np.maximum(s2 * sw2, v_ts)
    b = max(0.0, v_t - v_ts)
    v = a + b
    df = np.clip(v * v / (a * a / df_s + (b * b / df_t if b > 0 else 0.0)), df_s, df_s + df_t)
    half = student_t.ppf(0.5 + LEVEL / 2, df) * np.sqrt(v)
    z = rng.standard_normal(n) * math.sqrt(sigma * sigma * sw2 + v_t)
    rows = []
    for d in deltas:
        psi = d + z
        pos, neg = psi - half > 0, psi + half < 0
        rows.append((d, float(pos.mean()), float(neg.mean()), float((pos | (~neg & (psi > 0))).mean())))
    return float(np.median(half)), rows


def power():
    rec = json.loads(X75_RECORD.read_text())
    doc = rec["inputs"]
    data, arms = kr._data(doc), doc["arms"]
    rng = np.random.default_rng(20261219)
    print("Z3's reach, BEFORE any game. The team terms (V_T, V_TS, df_T) are MEASURED on cells of the same shape in "
          "X75's committed record (BOUNDARY-1's control lineages at 200M to 350M, 1,200 games a file a panel, this "
          "pin); the seed SD of 50M and 100M files against Kakuna is NOT measured, so each row assumes one. "
          "psi_hat ~ N(true, seed + V_T); the interval is the rule's composition with a chi-square seed variance; "
          "200,000 draws a row, seed 20261219. ELIGIBLE = AHEAD or LEVEL-POINT-UP.")
    shapes = (("breadth_F (Z3a): 6 files v 6 on forum72, 8 seed df",
               {"d300": 0.5, "d350": 0.5, "d200": -0.5, "d250": -0.5}, {"forum72": 1.0}, 8),
              ("width_U (Z3b): 3 files v 3 on F, H and P, 4 seed df",
               {"d300": 1.0, "d200": -1.0}, {p: 1.0 / 3 for p in ("forum72", "heldout72_hpfix", "p72")}, 4))
    for title, coef, pw, df_s in shapes:
        sw2, v_t, v_ts, df_t, scheme = team_terms(data, arms, coef, pw)
        tw = kr.contrast(data, arms, coef, pw, LEVEL)
        print(f"\n{title}: measured V_T {v_t:.2f}, V_TS {v_ts:.2f} pp^2 ({scheme}, df_T {df_t}); on X75's files the "
              f"seed variance was {1e4 * tw['s2']:.2f} pp^2 (SD {100 * math.sqrt(tw['s2']):.2f} pp) and the half-width "
              f"{100 * (tw['hi'] - tw['lo']) / 2:.2f} pp")
        for sigma in (1.0, 1.5, 2.0, 3.0):
            half, rows = reach(sw2, v_t, v_ts, df_t, df_s, sigma, (-4, -3, -2, 0, 2, 3, 4, 5), rng)
            print(f"  seed SD {sigma:.1f} pp | median half-width {half:.2f} pp | true effect (pp): P(AHEAD) / P(BEHIND) "
                  f"/ P(ELIGIBLE): " + "  ".join(f"{d:+d}: {p:.2f} / {q:.2f} / {e:.2f}" for d, p, q, e in rows))


def selfcheck():
    assert [label(kr.POSITIVE, 3.0), label(kr.NEGATIVE, -3.0), label(kr.SPANS, 0.3), label(kr.SPANS, -0.3),
            label(kr.SPANS, 0.004), label(kr.SPANS, 0.0)] == [AHEAD, BEHIND, UP, DOWN, DOWN, DOWN]
    assert [gate(x) for x in (AHEAD, UP, DOWN, BEHIND)] == [ELIGIBLE, ELIGIBLE, NOT_ELIGIBLE, NOT_ELIGIBLE]
    print("selfcheck 1: the four labels and G4's gate, a point estimate within EPS_PP of 0 counting as not above it")
    for f, (name, sha, read, con) in READS.items():
        spec = json.loads((HERE / name).read_text())
        assert hashlib.sha256((HERE / name).read_bytes()).hexdigest() == sha, name
        assert spec["read"] == read and con in spec["decision"]["params"]["contrasts"]
        assert con not in spec["decision"]["params"]["reported_contrasts"]
    print("selfcheck 2: both spec files hash to the registered sha256 and carry their deciding contrast unreported")
    v = verdict({"rule": "x"}, {"rule": "b1_kakuna", "read": READS["width"][2], "spec_sha256": READS["width"][1]})
    assert v["breadth"]["label"] == VOID and v["width"]["label"] == VOID
    print("selfcheck 3: a record of another rule, read, spec or completeness is VOID")
    # a real committed record of the same rule goes through factor_verdict's arithmetic unchanged
    rec = json.loads(X75_RECORD.read_text())
    c = rec["decision"]["contrasts"]["trend_L1"]
    assert label(c["class"], c["psi_pp"]) == UP and gate(UP) == ELIGIBLE
    print(f"selfcheck 4: X75's committed trend_L1 ({c['psi_pp']:+.2f} pp, {c['class']}) reads {UP}")


def main(argv):
    if len(argv) >= 3 and argv[0] == "verdict":
        v = verdict(json.loads(Path(argv[1]).expanduser().read_text()), json.loads(Path(argv[2]).expanduser().read_text()))
        show(v)
        if "--out" in argv:
            Path(argv[argv.index("--out") + 1]).write_text(json.dumps(v, indent=1) + "\n")
        return 3 if v["breadth"]["void"] or v["width"]["void"] else 0
    if argv == ["selfcheck"]:
        selfcheck()
        return 0
    if argv == ["power"]:
        power()
        return 0
    print(__doc__)
    return 2


if __name__ == "__main__":
    sys.exit(main(sys.argv[1:]))
