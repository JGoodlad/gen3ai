"""The registered statistics of Z1 and Z2 (PREREG §4, §5), computed from a `main.reads` RECORD of rule `b1_kakuna`.

A frozen record of this registration, never a tool. Rule `b1_kakuna` classifies contrasts of arms and knows no level,
so the read is PLAYED, guarded and assembled by `main.reads` under that rule and this file computes the registered
numbers from the record's `inputs` (the per-deal rows `main.b1.kakuna_rule.inputs` wrote), through the rule's OWN
functions: `run_scores`, `linear_terms`, `team_variance`, `contrast`, `t_quantile`, and the exact-fraction `cmp`.

THE DECIDING INTERVAL IS FILES-FIXED AND TEAM-CLUSTERED. A statistic is psi = sum_r w_r sum_p pw_p R_{r,p} over the
files r and panels p it names (R = wins / games, a tie a non-win). Its variance is the rule's V_T: the cluster-robust
sandwich of the per-game linear terms with clusters taken ACROSS files, a panel a stratum with G / (G - 1); once with
the team we pilot as the cluster (`our_team`), once with a team one cluster in either role (`dyadic`). The interval
is psi -+ t(level, df_T) sqrt(V_T), df_T = sum over panels of (clusters - 1), and the WIDER scheme decides. It reads
"these files, on other teams and deals like these": the files are not a sample. Beside it, REPORTED, the rule's
two-way interval (`contrast`: the pooled within-arm seed variance added, 2 df here), which reads "a lineage like
these" and is defined only where an arm holds two files.

    python z12_rule.py verdict <record.json> [--out verdict.json]     the registered classes; exit 0, or 3 if VOID
    python z12_rule.py selfcheck      this file's two-way path against X76's committed record, its files-fixed path
                                      against that record's v_t_pp2 and BOUNDARY-1's committed files_fixed.json
    python z12_rule.py banked         DESCRIPTIVE: the nominated finals' U level in X74's and X76's banked cells
    python z12_rule.py power          the read's reach at the banked cells' standard errors (normal approximation)
    python z12_rule.py pooled <record.json> <this read's cells.json> <X74's cells.json> <X76's cells.json>
                                      REPORTED: the U level over X74's, X76's and this read's deals, only when the
                                      three states' cells.json carry the same regime id on each U panel

Run from the repo root with PYTHONPATH=src (the env's interpreter). No game is played; only `pooled` opens a state
file, and only for its per-panel regime ids, after the read is recorded.
"""
import hashlib
import json
import math
import sys
from pathlib import Path
from statistics import NormalDist

import numpy as np

from main.b1 import kakuna_rule as kr
from main.reads.rules_search_headroom import cmp

HERE = Path(__file__).resolve().parent
MEAS = HERE.parent
#: the registered spec (PREREG §3); `verdict` refuses a record of any other
SPEC_SHA256 = "f878e5d4f4a1429607618ec532de3b131093bdec8be32df18c4e4b9ae0ff8ff8"
READ = "z12_kakuna_2026-12-19"
U = ("forum72", "heldout72_hpfix", "p72")
HOME = "home72"
NOM, PSTAR = "nom", "pstar"
LEVEL = 0.95
HALF_PP = "50"
EPS_PP = kr.EPS_PP
THIRD = 1.0 / 3.0
PW_U = {p: THIRD for p in U}
PW_HOME = {HOME: 1.0}
PW_PREMIUM = {HOME: 1.0, **{p: -THIRD for p in U}}
PW_NET = {HOME: 1.0, **PW_U}
ABOVE, BELOW, SPANS_HALF = "ABOVE-HALF", "BELOW-HALF", "SPANS-HALF"
MET, NOT_ESTABLISHED, BELOW_ON_U = "GOAL-B-MET-IN-REGIME", "GOAL-B-NOT-ESTABLISHED", "BELOW-KAKUNA-ON-U"
VOID = "VOID"
X74_RECORD = MEAS / "x74_swap_dose_2026-12-04" / "record" / "kakuna_read.json"
X76_RECORD = MEAS / "x76_swap_dose_2026-12-12" / "record" / "kakuna_read.json"
B1_FILES_FIXED = MEAS / "boundary1_scratch_2026-11-09" / "record" / "plateau_pstar"
#: lineage seed -> the nominated final's label in each banked record (X74's read arm `end`, X76's `lo2`)
BANKED_ARM = {"x74": (X74_RECORD, "end"), "x76": (X76_RECORD, "lo2")}
NOM_SHA256 = {7371: "8638213219123338c61b6ad488a6e23200c2a32bf66ea548a90b1e16b0a77b18",
              7372: "f9ca2dd0cb37d55b70d23c4c361dff36106e30b813794d76d64a126d13742a9c",
              7373: "e1f7ba5c61a133ea235966d97266abeb8a6b624ef867f48158a7d3c78e77735c"}


# ------------------------------------------------------------------------------------------------ the two intervals
def fixed(data, w_run, pw, level=LEVEL):
    """The files-fixed, team-clustered interval of psi = sum_r w_r sum_p pw_p R_{r,p} (proportions)."""
    scores = kr.run_scores(data, list(w_run), pw)
    psi = math.fsum(w_run[r] * scores[r] for r in w_run)
    terms = kr.linear_terms(data, w_run, pw)
    schemes = {}
    for s in kr.SCHEMES:
        tv = kr.team_variance(terms, data, s)
        half = kr.t_quantile(level, tv["df_t"]) * math.sqrt(tv["v_t"])
        schemes[s] = {"v_t": tv["v_t"], "df_t": tv["df_t"], "clusters": tv["clusters"], "half": half,
                      "lo": psi - half, "hi": psi + half}
    wide = kr.wider(schemes)
    return {"psi": psi, "schemes": schemes, "deciding": wide, "lo": schemes[wide]["lo"], "hi": schemes[wide]["hi"]}


def block(data, arms, coef, pw, level=LEVEL):
    """One registered statistic in pp: the files-fixed interval (deciding) and, where an arm of `coef` holds two
    files, the rule's two-way interval (reported)."""
    w_run = kr.run_weights({a: list(arms[a]) for a in coef}, coef)
    ff = fixed(data, w_run, pw, level)
    out = {"psi_pp": 100 * ff["psi"], "lo_pp": 100 * ff["lo"], "hi_pp": 100 * ff["hi"], "level": level,
           "deciding_scheme": ff["deciding"], "coef": dict(coef), "panel_weights": dict(pw),
           "files_fixed": {s: {"se_pp": 100 * math.sqrt(x["v_t"]), "df_t": x["df_t"], "lo_pp": 100 * x["lo"],
                               "hi_pp": 100 * x["hi"]} for s, x in ff["schemes"].items()}}
    if sum(len(arms[a]) - 1 for a in coef) >= 1:
        tw = kr.contrast(data, arms, coef, pw, level)
        x = tw["schemes"][tw["deciding"]]
        out["two_way"] = {"lo_pp": 100 * tw["lo"], "hi_pp": 100 * tw["hi"], "deciding_scheme": tw["deciding"],
                          "se_pp": 100 * math.sqrt(x["v"]), "df": x["df"], "s2_pp2": 1e4 * tw["s2"], "df_s": tw["df_s"]}
    else:
        out["two_way"] = None
    return out


def sign_class(blk, bar_pp="0"):
    """POSITIVE / NEGATIVE / SPANS-ZERO of a deciding interval against `bar_pp`, by exact fractions; an end within
    EPS_PP of the bar crosses nothing (root rule 8)."""
    pos, near_lo = cmp(blk["lo_pp"], bar_pp, EPS_PP, above=True)
    neg, near_hi = cmp(blk["hi_pp"], bar_pp, EPS_PP, above=False)
    return {"class": kr.POSITIVE if pos else kr.NEGATIVE if neg else kr.SPANS, "at_boundary": bool(near_lo or near_hi)}


def half_class(blk):
    c = sign_class(blk, HALF_PP)
    return {"class": {kr.POSITIVE: ABOVE, kr.NEGATIVE: BELOW, kr.SPANS: SPANS_HALF}[c["class"]],
            "at_boundary": c["at_boundary"]}


# ------------------------------------------------------------------------------------------------ the verdict
def void_reasons(record, any_spec=False):
    why = []
    if record.get("rule") != "b1_kakuna":
        why.append(f"the record's rule is {record.get('rule')!r}, not b1_kakuna")
    if not any_spec and record.get("spec_sha256") != SPEC_SHA256:
        why.append(f"the record's spec_sha256 {record.get('spec_sha256')!r} is not the registered {SPEC_SHA256}")
    if (record.get("completeness") or {}).get("class") != "COMPLETE":
        why.append(f"the record's completeness is {(record.get('completeness') or {}).get('class')!r}, not COMPLETE")
    if record.get("cells_inconclusive"):
        why.append(f"cells_inconclusive: {record['cells_inconclusive']}")
    dec = (record.get("decision") or {}).get("decision") or {}
    if dec.get("class") != kr.CLASSIFIED:
        why.append(f"the rule's decision is {dec.get('class')!r}: {dec.get('reasons')}")
    doc = record.get("inputs") or {}
    arms = doc.get("arms") or {}
    if not any_spec:
        if sorted(arms) != [NOM, PSTAR] or len(arms.get(NOM, ())) != 3 or len(arms.get(PSTAR, ())) != 1:
            why.append(f"the arms are {arms}, not three `nom` files and one `pstar` file")
        got = {int(m.get("seed", -1)): m.get("sha256") for lab, m in (record.get("models") or {}).items()
               if lab in arms.get(NOM, ())} if isinstance(record.get("models"), dict) else {}
        if got and got != NOM_SHA256:
            why.append(f"the nominated files' sha256 are {got}, not Amendment 2's")
    for p in (*U, HOME):
        if p not in (doc.get("teamsets") or ()):
            why.append(f"team set {p} is not in the record")
    return why


def verdict(record, any_spec=False):
    why = void_reasons(record, any_spec)
    base = {"schema": "z12_verdict_v1", "read": record.get("read"), "spec_sha256": record.get("spec_sha256"),
            "level": LEVEL, "eps_pp": EPS_PP, "rule_verdict_line_reported": record.get("verdict"),
            "regime": (record.get("regimes") or {}).get("anchor"), "engine": (record.get("inputs") or {}).get("engine")}
    if why:
        return dict(base, z1={"class": VOID, "label": VOID}, z2={"class": VOID}, void=why)
    doc = record["inputs"]
    data, arms = kr._data(doc), doc["arms"]
    nom, cand = {NOM: 1.0}, {NOM: 1.0, PSTAR: -1.0}
    st = {"L_U": block(data, arms, nom, PW_U), "L_home": block(data, arms, nom, PW_HOME),
          "premium_nom": block(data, arms, nom, PW_PREMIUM),
          "pstar_U": block(data, arms, {PSTAR: 1.0}, PW_U), "pstar_home": block(data, arms, {PSTAR: 1.0}, PW_HOME),
          "premium_pstar": block(data, arms, {PSTAR: 1.0}, PW_PREMIUM),
          "cand_U": block(data, arms, cand, PW_U), "cand_home": block(data, arms, cand, PW_HOME),
          "premium_diff": block(data, arms, cand, PW_PREMIUM), "cand_net": block(data, arms, cand, PW_NET)}
    for p in U:
        st[f"L_{p}"] = block(data, arms, nom, {p: 1.0})
        st[f"cand_{p}"] = block(data, arms, cand, {p: 1.0})
    per_file = {}
    for lab in arms[NOM]:
        one = {"one": [lab]}
        per_file[lab] = {"U": block(data, one, {"one": 1.0}, PW_U), "home72": block(data, one, {"one": 1.0}, PW_HOME)}
        for k in per_file[lab]:
            per_file[lab][k].update(half_class(per_file[lab][k]))
    for k in ("L_U", "L_home", "pstar_U", "pstar_home", *(f"L_{p}" for p in U)):
        st[k].update(half_class(st[k]))
    for k in ("premium_nom", "premium_pstar", "cand_U", "cand_home", "premium_diff", "cand_net",
              *(f"cand_{p}" for p in U)):
        st[k].update(sign_class(st[k]))
    z1c = st["L_U"]["class"]
    z1 = {"statistic": "L_U", "class": z1c, "at_boundary": st["L_U"]["at_boundary"],
          "label": {ABOVE: MET, SPANS_HALF: NOT_ESTABLISHED, BELOW: BELOW_ON_U}[z1c],
          "psi_pp": st["L_U"]["psi_pp"], "lo_pp": st["L_U"]["lo_pp"], "hi_pp": st["L_U"]["hi_pp"],
          "margin_of_the_lower_end_over_half_pp": st["L_U"]["lo_pp"] - 50.0,
          "two_way_lower_end_clears_half": (cmp(st["L_U"]["two_way"]["lo_pp"], HALF_PP, EPS_PP, above=True)[0]
                                            if st["L_U"]["two_way"] else None)}
    pd = st["premium_diff"]["class"]
    z2 = {"home_level": st["L_home"]["class"], "premium_nom": st["premium_nom"]["class"],
          "premium_against_pstar": {kr.NEGATIVE: "PREMIUM-SMALLER-THAN-PSTAR", kr.POSITIVE: "PREMIUM-LARGER-THAN-PSTAR",
                                    kr.SPANS: "PREMIUM-NOT-SEPARATED"}[pd],
          "cand_U": st["cand_U"]["class"], "cand_home": st["cand_home"]["class"], "cand_net": st["cand_net"]["class"],
          "class": "; ".join(f"{k} {st[k]['class']}" for k in ("L_home", "premium_nom", "premium_diff", "cand_U",
                                                               "cand_home", "cand_net"))}
    cells = {lab: {ts: {k: c[k] for k in ("n", "wins", "ties", "caps")} for ts, c in by.items()}
             for lab, by in doc["cells"].items()}
    return dict(base, z1=z1, z2=z2, statistics=st, per_file=per_file, cells=cells, void=[])


def line(name, b):
    tw = b.get("two_way")
    two = f" | two-way [{tw['lo_pp']:.2f}, {tw['hi_pp']:.2f}] ({tw['df']:.1f} df)" if tw else ""
    cls = f" {b['class']}" + (" AT-BOUNDARY" if b.get("at_boundary") else "") if "class" in b else ""
    return (f"  {name:<24} {b['psi_pp']:+7.2f} pp  files-fixed {int(round(100 * b['level']))} % "
            f"[{b['lo_pp']:+.2f}, {b['hi_pp']:+.2f}] ({b['deciding_scheme']}){cls}{two}")


def show(v):
    print(f"{v['read']}: spec {v['spec_sha256']}; regime {v['regime']}; engine {v['engine']}")
    print(f"the rule's own verdict line (REPORTED, two-way, 0.90): {v['rule_verdict_line_reported']}")
    if v["void"]:
        print("VOID:")
        for w in v["void"]:
            print(f"  {w}")
        return
    print(f"Z1 (DECIDING): {v['z1']['label']} ({v['z1']['class']}"
          + (", AT-BOUNDARY" if v["z1"]["at_boundary"] else "") + f"): L_U {v['z1']['psi_pp']:.2f} % "
          f"[{v['z1']['lo_pp']:.2f}, {v['z1']['hi_pp']:.2f}]; the lower end minus 50: "
          f"{v['z1']['margin_of_the_lower_end_over_half_pp']:+.2f} pp; the two-way lower end clears 50: "
          f"{v['z1']['two_way_lower_end_clears_half']}")
    print(f"Z2: {v['z2']['class']}; premium against P*: {v['z2']['premium_against_pstar']}")
    for k, b in v["statistics"].items():
        print(line(k, b))
    for lab, by in v["per_file"].items():
        for k, b in by.items():
            print(line(f"{lab} on {k}", b))


# ------------------------------------------------------------------------------------------------ banked, pooled
def _banked(which):
    path, arm = BANKED_ARM[which]
    rec = json.loads(path.read_text())
    doc = rec["inputs"]
    labs = {int(doc["seeds"][lab]): lab for lab in doc["arms"][arm]}
    if sorted(labs) != sorted(NOM_SHA256):
        raise SystemExit(f"{path}: arm {arm} holds seeds {sorted(labs)}")
    for s, lab in labs.items():
        sha = (rec.get("models") or {}).get(lab, {}).get("sha256")
        if sha != NOM_SHA256[s]:
            raise SystemExit(f"{path}: {lab} was played on {sha}, not the nominated final of seed {s}")
    return rec, doc, labs


def _named_rows(doc, lab, panel):
    """One file's deal rows on one panel with TEAM NAMES: [(our, their, games, wins), ...]."""
    names = doc["teams"][panel]
    return [(names[r[0]], names[r[1]], r[2], r[3]) for r in doc["cells"][lab][panel]["rows"]]


def pool(sources):
    """`sources` = [(doc, {seed: label}), ...] -> (data[seed][panel], {"nom": [seeds]}) over the U panels, the team
    ids re-indexed by name across the sources."""
    data = {str(s): {} for s in NOM_SHA256}
    for p in U:
        rows = {s: [x for doc, labs in sources for x in _named_rows(doc, labs[s], p)] for s in NOM_SHA256}
        ids = {n: i for i, n in enumerate(sorted({t for rs in rows.values() for r in rs for t in r[:2]}))}
        for s, rs in rows.items():
            data[str(s)][p] = (np.array([ids[r[0]] for r in rs]), np.array([ids[r[1]] for r in rs]),
                               np.array([float(r[2]) for r in rs]), np.array([float(r[3]) for r in rs]))
    return data, {NOM: [str(s) for s in NOM_SHA256]}


def banked():
    print("DESCRIPTIVE, NOT BLIND: the three nominated finals on U in the two banked reads (other deals, the same pin "
          "and regime). Written before this read's first game; these games' rates were known when the rule was written.")
    srcs = []
    for which in ("x74", "x76"):
        rec, doc, labs = _banked(which)
        srcs.append((doc, labs))
        data, arms = pool([(doc, labs)])
        b = block(data, arms, {NOM: 1.0}, PW_U)
        b.update(half_class(b))
        n = sum(int(data[r][p][2].sum()) for r in data for p in U)
        print(f" {which}: {rec['read']}, regime {rec['regimes']['anchor']}, {n} games")
        print(line("L_U", b))
        b90 = block(data, arms, {NOM: 1.0}, PW_U, 0.90)
        print(line("L_U at 0.90", b90))
    data, arms = pool(srcs)
    b = block(data, arms, {NOM: 1.0}, PW_U)
    b.update(half_class(b))
    print(f" both banked reads pooled: {sum(int(data[r][p][2].sum()) for r in data for p in U)} games")
    print(line("L_U", b))


def pooled(record, cells_paths):
    why = void_reasons(record)
    if why:
        raise SystemExit("VOID: " + "; ".join(why))
    doc = record["inputs"]
    mine = {int(doc["seeds"][lab]): lab for lab in doc["arms"][NOM]}
    srcs = [(doc, mine)]
    for which in ("x74", "x76"):
        _rec, d, labs = _banked(which)
        srcs.append((d, labs))
    ids = []
    for path in cells_paths:
        grp = json.loads(Path(path).expanduser().read_text())["anchor"]["kakuna"]
        ids.append({"cells": str(path), "engine": grp.get("engine"),
                    "regime_ids": {p: (grp.get("regime_ids") or {}).get(p) for p in U}})
    print("REPORTED, never deciding: the nominated finals' U level over three deal sets (one blind read, two not).")
    for x in ids:
        print(f"  {x['cells']}: engine {x['engine']}; U regime ids {x['regime_ids']}")
    same = (len(ids) == 3 and all(None not in x["regime_ids"].values() for x in ids)
            and len({json.dumps(x["regime_ids"], sort_keys=True) for x in ids}) == 1
            and len({x["engine"] for x in ids}) == 1 and ids[0]["engine"] == doc.get("engine"))
    if not same:
        print("  NOT POOLED: the three states do not share one engine and one regime id on each U panel")
        return
    data, arms = pool(srcs)
    b = block(data, arms, {NOM: 1.0}, PW_U)
    b.update(half_class(b))
    print(f"  {sum(int(data[r][p][2].sum()) for r in data for p in U)} games")
    print(line("L_U pooled", b))


# ------------------------------------------------------------------------------------------------ power, selfcheck
def power():
    nd = NormalDist()
    print("The read's reach, BEFORE any game: each statistic's files-fixed standard error measured on banked cells of "
          "the same shape (X76's committed record: 1,200 games a file a panel, the same pin, other deals), then "
          "P(class) under a normal approximation at that standard error. home72 has no banked cell of these files: a "
          "single U panel stands in for it, each of the three in turn (a PROXY).")
    rec = json.loads(X76_RECORD.read_text())
    doc = rec["inputs"]
    data, arms = kr._data(doc), doc["arms"]
    three, one = arms["lo2"], arms["hi2"][0]
    a = {"three": list(three), "one": [one]}

    def se_half(coef, pw):
        b = block(data, a, coef, pw)
        x = b["files_fixed"][b["deciding_scheme"]]
        return x["se_pp"], (b["hi_pp"] - b["lo_pp"]) / 2

    se, half = se_half({"three": 1.0}, PW_U)
    print(f"\nZ1, L_U (three files, three panels): SE {se:.2f} pp, 95 % half-width {half:.2f} pp")
    print("  true L_U (%)       : " + "  ".join(f"{t:5.1f}" for t in (50, 51, 52, 52.5, 53, 53.5, 54, 55)))
    print("  P(ABOVE-HALF)      : " + "  ".join(f"{1 - nd.cdf((50 + half - t) / se):5.2f}"
                                                 for t in (50, 51, 52, 52.5, 53, 53.5, 54, 55)))
    print("  P(BELOW-HALF)      : " + "  ".join(f"{nd.cdf((50 - half - t) / se):5.2f}"
                                                 for t in (50, 51, 52, 52.5, 53, 53.5, 54, 55)))
    for name, coef, grid in (("L_home (three files, one panel)", {"three": 1.0}, (50, 52, 54, 56, 58, 60)),
                             ("cand on one panel, as cand_home (three files minus one file)", {"three": 1.0, "one": -1.0},
                              (0, 2, 4, 6, 8)),):
        for p in U:
            se, half = se_half(coef, {p: 1.0})
            bar = 50 if name.startswith("L_home") else 0
            print(f"\nZ2, {name}; proxy panel {p}: SE {se:.2f} pp, 95 % half-width {half:.2f} pp")
            print("  true value         : " + "  ".join(f"{t:5.1f}" for t in grid))
            print("  P(above the bar)   : " + "  ".join(f"{1 - nd.cdf((bar + half - t) / se):5.2f}" for t in grid))
    se, half = se_half({"three": 1.0, "one": -1.0}, PW_U)
    print(f"\ncand_U (three files minus one file, three panels, the same deals): SE {se:.2f} pp, 95 % half-width "
          f"{half:.2f} pp")
    print("  true value (pp)    : " + "  ".join(f"{t:5.1f}" for t in (0, 1, 2, 3, 4, 5)))
    print("  P(POSITIVE)        : " + "  ".join(f"{1 - nd.cdf((half - t) / se):5.2f}" for t in (0, 1, 2, 3, 4, 5)))
    tw = kr.contrast(data, a, {"three": 1.0, "one": -1.0}, PW_U, 0.90)
    print(f"  the rule's own two-way interval of that contrast at 0.90 (the record's verdict line): half-width "
          f"{100 * (tw['hi'] - tw['lo']) / 2:.2f} pp on {tw['schemes'][tw['deciding']]['df']:.1f} df: WEAK")
    for tag, home in (("forum72", ("heldout72_hpfix", "p72")), ("p72", ("forum72", "heldout72_hpfix"))):
        pw = {tag: 1.0, **{p: -0.5 for p in home}}
        se, half = se_half({"three": 1.0}, pw)
        se2, half2 = se_half({"three": 1.0, "one": -1.0}, pw)
        print(f"\npremium, PROXY ({tag} as home72 against the other two panels): premium_nom SE {se:.2f} pp, 95 % "
              f"half-width {half:.2f}; premium_diff SE {se2:.2f} pp, half-width {half2:.2f}")


def selfcheck():
    rec = json.loads(X76_RECORD.read_text())
    doc = rec["inputs"]
    data, arms = kr._data(doc), doc["arms"]
    n = 0
    for name, c in rec["decision"]["contrasts"].items():
        pw = {p: 1.0 / len(c["panels"]) for p in c["panels"]}
        b = block(data, arms, c["arms"], pw, float(rec["decision"]["level"]))
        tw = b["two_way"]
        for got, want in ((b["psi_pp"], c["psi_pp"]), (tw["lo_pp"], c["lo_pp"]), (tw["hi_pp"], c["hi_pp"])):
            assert abs(got - want) < 1e-9, (name, got, want)
        for s in kr.SCHEMES:
            assert abs(b["files_fixed"][s]["se_pp"] ** 2 - c["schemes"][s]["v_t_pp2"]) < 1e-9, (name, s)
        n += 1
    print(f"selfcheck 1: {n} contrasts of X76's committed record reproduced (psi, the two-way interval, and the "
          f"files-fixed variance = the record's v_t_pp2, both schemes) to 1e-9")
    ff = json.loads((B1_FILES_FIXED / "files_fixed.json").read_text())
    rec = json.loads((B1_FILES_FIXED / "record.json").read_text())
    doc = rec["inputs"]
    data, arms = kr._data(doc), doc["arms"]
    for name, want in ff["contrasts"].items():
        c = rec["decision"]["contrasts"][name]
        b = block(data, arms, c["arms"], {p: 1.0 / len(c["panels"]) for p in c["panels"]})
        for s in kr.SCHEMES:
            assert abs(b["files_fixed"][s]["se_pp"] - want["files_fixed_se_pp"][s]) < 1e-9, (name, s)
        assert b["deciding_scheme"] == want["wider_scheme"], name
    print(f"selfcheck 2: BOUNDARY-1's committed files_fixed.json reproduced ({len(ff['contrasts'])} contrasts, a "
          f"three-file arm against the ONE file P*, both schemes' standard errors, the wider scheme) to 1e-9")
    # a level through `block` equals the plain mean of rates, and a single file has no two-way interval
    lab = arms["cand"][0]
    b = block(data, {"one": [lab]}, {"one": 1.0}, {"forum72": 1.0})
    c = doc["cells"][lab]["forum72"]
    assert abs(b["psi_pp"] - 100.0 * c["wins"] / c["n"]) < 1e-9 and b["two_way"] is None
    assert half_class({"lo_pp": 50.004, "hi_pp": 53.0}) == {"class": SPANS_HALF, "at_boundary": True}
    assert half_class({"lo_pp": 50.006, "hi_pp": 53.0}) == {"class": ABOVE, "at_boundary": False}
    assert half_class({"lo_pp": 46.0, "hi_pp": 49.99}) == {"class": BELOW, "at_boundary": False}
    assert sign_class({"lo_pp": -1.0, "hi_pp": 0.004}) == {"class": kr.SPANS, "at_boundary": True}
    print("selfcheck 3: a single file's level is its wins / games with no two-way interval; the classes at, inside "
          "and outside EPS_PP of a bar")
    v = verdict({"rule": "x"})
    assert v["z1"]["label"] == VOID and len(v["void"]) >= 4
    print("selfcheck 4: a record of another rule, spec or completeness is VOID")
    here = hashlib.sha256((HERE / "read_spec_kakuna.json").read_bytes()).hexdigest()
    assert here == SPEC_SHA256, here
    print(f"selfcheck 5: read_spec_kakuna.json hashes to the registered {SPEC_SHA256}")


def main(argv):
    if len(argv) >= 2 and argv[0] == "verdict":
        rec = json.loads(Path(argv[1]).expanduser().read_text())
        v = verdict(rec, any_spec="--any-spec" in argv)
        show(v)
        if "--out" in argv:
            Path(argv[argv.index("--out") + 1]).write_text(json.dumps(v, indent=1) + "\n")
        return 3 if v["void"] else 0
    if argv == ["selfcheck"]:
        selfcheck()
        return 0
    if argv == ["banked"]:
        banked()
        return 0
    if argv == ["power"]:
        power()
        return 0
    if len(argv) == 5 and argv[0] == "pooled":
        pooled(json.loads(Path(argv[1]).expanduser().read_text()), argv[2:])
        return 0
    print(__doc__)
    return 2


if __name__ == "__main__":
    sys.exit(main(sys.argv[1:]))
