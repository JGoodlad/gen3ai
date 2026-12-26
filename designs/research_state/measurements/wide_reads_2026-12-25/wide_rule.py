"""The registered statistics of the WIDE READS (PREREG §4 to §7), computed from `main.reads` RECORDS of rule `b1_kakuna`.

A frozen record of this registration, never a tool. Three reads are PLAYED, guarded and assembled by `main.reads`
under rule `b1_kakuna` (one spec each, `make_spec.py`); that rule classifies contrasts of arms on equally weighted
panels and knows neither a difference BETWEEN panels nor a threshold, so this file computes the registered numbers
from each record's `inputs` (the per-deal rows `main.b1.kakuna_rule.inputs` wrote) through the rule's OWN functions:
`run_weights`, `run_scores`, `linear_terms`, `team_variance`, `contrast`, `q_our_team`, `q_dyadic`, `t_quantile`.

THE STATISTICS (pp of win rate; a tie is a non-win):
  G         = mean over the three `nom` files of [rate on nonwide72] - mean over them of [rate on wide72]      (leg i)
  D_fork    = mean(`proc` files) - mean(`c0` files) on wide72;  D_scratch = mean(`br`) - mean(`c50`) on wide72 (leg ii)
  the same two contrasts on nonwide72, and each one's wide72-minus-nonwide72 difference                      (leg ii-b)
THE GO RULE reads POINT ESTIMATES, by exact fractions of the counted games: GO iff G >= 3 pp and D_fork >= +1.0 pp;
a value within 0.005 pp of its threshold is AT-BOUNDARY and that leg does not pass (root rule 8).

TWO STAGES, each read once (PREREG §6, §10). STAGE 1 reads legs i and ii: G, D_fork, D_scratch, the GO line, and
whether leg ii-b is to be played. The GO line is FINAL at stage 1. LEG ii-b IS CONDITIONAL: it is played iff leg
ii's D_fork passes its threshold by the GO rule's own comparison. STAGE 2, only after a stage 1 that says play,
reads leg ii-b's REPORTED numbers: it recomputes stage 1 from the same two records, REFUSES unless that equals the
stage-1 verdict on file, and copies the GO line from it. Nothing of leg ii-b enters `stage1`, so nothing of it can
move the GO line.

EVERY INTERVAL IS REPORTED, never deciding. Files fixed, clustered on teams: the rule's V_T (the cluster sandwich of
the per-game linear terms, clusters ACROSS files, a panel a stratum with G / (G - 1)), once with the team we pilot as
the cluster (`our_team`), once with a team one cluster in either role (`dyadic`); the WIDER is quoted, at 90 %.
Where an arm holds several files the rule's two-way (seeds x teams) interval is quoted beside it.

    python wide_rule.py verdict --gap <record> --lever <record> --out <stage1.json>
                                      STAGE 1: the registered numbers, the GO / NO-GO line, and whether leg ii-b is
                                      played; exit 0, or 3 if the GO line is VOID
    python wide_rule.py verdict --gap <record> --lever <record> --lever-nonwide <record> --stage1 <stage1.json>
                                --out <stage2.json>
                                      STAGE 2: stage 1 reproduced exactly, plus leg ii-b's REPORTED numbers
                                      exit 2 is a REFUSAL, named: an --out file that exists (a stage is read once), a
                                      stage 2 after a stage 1 that said "not played", a stage 2 whose two records do
                                      not reproduce the stage-1 verdict on file, leg ii-b's record given to stage 1
    python wide_rule.py selfcheck     this file's estimators against Z1's committed verdict and X76's and Z3a's
                                      committed records, the masked estimator against the unmasked one, the GO rule's
                                      boundaries, VOID on a record that is not this read's, the spec hashes, and the
                                      two stages' invariants (no leg ii-b record moves the GO line)
    python wide_rule.py banked        DESCRIPTIVE, NOT BLIND: the same files' banked games on the unfamiliar panels,
                                      split by `main.wide_teams` into deals where neither team is wide and where both are
    python wide_rule.py rehearse      the whole verdict path on SYNTHETIC records with a planted gap and lever effect,
                                      built through the rule's own `decide` (no game, no state): what `verdict` prints
    python wide_rule.py power         the reads' reach: variances MEASURED on banked states at 600, 800 and 1,200 games
                                      a file a panel, their team and deal parts, P(pass) and P(GO); reads the archive

Run from the repo root with PYTHONPATH=src (the env's interpreter). No game is played. `verdict`, `selfcheck` and
`banked` read committed files only; `power` also reads the unit rows of four RECORDED reads' states under
~/gen3ai_archive (Z1, X74's, X76's, Z3a), never a blind experiment's.
"""
import hashlib
import json
import math
import sys
from fractions import Fraction
from pathlib import Path
from statistics import NormalDist

import numpy as np

from main.b1 import kakuna_rule as kr
from main.reads.rules_search_headroom import cmp

HERE = Path(__file__).resolve().parent
MEAS = HERE.parent
WIDE, NONWIDE = "wide72", "nonwide72"
#: leg -> (its spec file, the spec's registered sha256). All three are registered; leg ii-b (`lever_nonwide`) is
#: PLAYED only when stage 1 says so (PREREG §6).
SPECS = {"gap": ("read_spec_gap.json", "3ac1cd3f09d8f4e8f651a6b4ac47fe4df816b5cb0c6410e75186569b14444284"),
         "lever": ("read_spec_lever.json", "39d2c3c124cc07af7ed00d7cbe339ed99f4d1b0c8cf0405ba1a60e4f55d3ea55"),
         "lever_nonwide": ("read_spec_lever_nonwide.json",
                           "2bfba5333e0533d98b27d3aa18fdaf8002b51c12ecc89186451d9c8f35cfe950")}
LEG_PANELS = {"gap": (NONWIDE, WIDE), "lever": (WIDE,), "lever_nonwide": (NONWIDE,)}
LEG_ARMS = {"gap": {"nom": 3, "pstar": 1}, "lever": {"proc": 5, "c0": 8, "br": 3, "c50": 3},
            "lever_nonwide": {"proc": 5, "c0": 8, "br": 3, "c50": 3}}
LEVEL = 0.90
G_BAR_PP, D_BAR_PP = "3", "1"
EPS_PP = kr.EPS_PP
PW_GAP = {NONWIDE: 1.0, WIDE: -1.0}
FORK, SCRATCH = {"proc": 1.0, "c0": -1.0}, {"br": 1.0, "c50": -1.0}
GO, NO_GO, VOID = "GO", "NO-GO", "VOID"
STAGE1_LEGS = ("gap", "lever")
PLAY_WORDS = ("leg ii-b IS PLAYED: the lever leg passed (D_fork is above +1.0 pp by more than 0.005 pp), so there is a "
              "gain to explain")
NOT_PLAYED_WORDS = "leg ii-b not played: the lever leg did not pass, so there is nothing to explain"


class Refusal(Exception):
    """A typed refusal of `verdict` (exit 2): the registered order of the two stages was not kept."""
NO_GO_WORDS = "team width is not what limits us against Kakuna"
U = ("forum72", "heldout72_hpfix", "p72")
Z1_RECORD = MEAS / "z12_nominated_level_2026-12-19" / "record" / "record.json"
Z1_VERDICT = MEAS / "z12_nominated_level_2026-12-19" / "record" / "verdict.json"
X74_RECORD = MEAS / "x74_swap_dose_2026-12-04" / "record" / "kakuna_read.json"
X76_RECORD = MEAS / "x76_swap_dose_2026-12-12" / "record" / "kakuna_read.json"
Z3A_RECORD = MEAS / "z3_b1_factors_kakuna_2026-12-19" / "record" / "z3a_record.json"
N1P_RECORD = MEAS / "x35_breakers_stage_2026-10-17" / "reads" / "n1p_look2.json"
X60T_RECORD = MEAS / "x35_breakers_stage_2026-10-17" / "reads" / "x60t_look2.json"
WIDE_MANIFEST = MEAS / "wide_panel_2026-12-25" / "wide72_manifest.json"
#: the nominated finals: lineage seed -> sha256 (Z1's spec), and their label's arm in each banked record
NOM_SHA256 = {7371: "8638213219123338c61b6ad488a6e23200c2a32bf66ea548a90b1e16b0a77b18",
              7372: "f9ca2dd0cb37d55b70d23c4c361dff36106e30b813794d76d64a126d13742a9c",
              7373: "e1f7ba5c61a133ea235966d97266abeb8a6b624ef867f48158a7d3c78e77735c"}
#: the recorded reads whose archived unit rows `power` measures on: (state's cells.json, committed record, nom arm)
ARCHIVE = Path.home() / "gen3ai_archive"
STATES = {"z1": (ARCHIVE / "z12_kakuna_2026-12-19" / "state" / "cells.json", Z1_RECORD, "nom"),
          "x76": (ARCHIVE / "x76_kakuna_2026-12-12" / "state" / "cells.json", X76_RECORD, "lo2"),
          "x74": (ARCHIVE / "x74_kakuna_2026-12-04" / "state" / "cells.json", X74_RECORD, "end"),
          "z3a": (ARCHIVE / "z3a_b1_breadth_50m_2026-12-19" / "state" / "cells.json", Z3A_RECORD, None)}
GAMES = (600, 800, 1200)
POWER_SEED = 20261225


# ------------------------------------------------------------------------------------------------ the intervals
def fixed(data, w_run, pw, level=LEVEL):
    """The files-fixed, team-clustered interval of psi = sum_r w_r sum_p pw_p R_{r,p} (proportions), through the
    rule's `linear_terms` and `team_variance`."""
    scores = kr.run_scores(data, list(w_run), pw)
    psi = math.fsum(w_run[r] * scores[r] for r in w_run)
    terms = kr.linear_terms(data, w_run, pw)
    schemes = {}
    for s in kr.SCHEMES:
        tv = kr.team_variance(terms, data, s)
        v = max(tv["v_t"], 0.0)        # the dyadic estimate of a contrast on common deals can fall below 0: taken as 0
        half = kr.t_quantile(level, tv["df_t"]) * math.sqrt(v)
        schemes[s] = {"v_t": v, "df_t": tv["df_t"], "half": half, "lo": psi - half, "hi": psi + half}
    wide = kr.wider(schemes)
    return {"psi": psi, "schemes": schemes, "deciding": wide, "lo": schemes[wide]["lo"], "hi": schemes[wide]["hi"]}


def _pp(ff, level, extra=None):
    out = {"psi_pp": 100 * ff["psi"], "lo_pp": 100 * ff["lo"], "hi_pp": 100 * ff["hi"], "level": level,
           "deciding_scheme": ff["deciding"],
           "files_fixed": {s: {"se_pp": 100 * math.sqrt(x["v_t"]), "df_t": x["df_t"], "lo_pp": 100 * x["lo"],
                               "hi_pp": 100 * x["hi"]} for s, x in ff["schemes"].items()}}
    out["se_pp"] = out["files_fixed"][ff["deciding"]]["se_pp"]
    out.update(extra or {})
    return out


def block(data, arms, coef, pw, level=LEVEL):
    """One statistic in pp: arm coefficients `coef` (an arm's files at equal weight), panel weights `pw`. The
    files-fixed interval and, where an arm of `coef` holds two files, the rule's two-way interval."""
    w_run = kr.run_weights({a: list(arms[a]) for a in coef}, coef)
    out = _pp(fixed(data, w_run, pw, level), level, {"coef": dict(coef), "panel_weights": dict(pw)})
    if sum(len(arms[a]) - 1 for a in coef) >= 1:
        tw = kr.contrast(data, arms, coef, pw, level)
        x = tw["schemes"][tw["deciding"]]
        out["two_way"] = {"lo_pp": 100 * tw["lo"], "hi_pp": 100 * tw["hi"], "deciding_scheme": tw["deciding"],
                          "se_pp": 100 * math.sqrt(x["v"]), "df": x["df"], "s2_pp2": 1e4 * tw["s2"], "df_s": tw["df_s"]}
    else:
        out["two_way"] = None
    return out


def general(data, terms, level=LEVEL):
    """A statistic the rule's `linear_terms` cannot write: psi = sum over `terms` of coef x the mean over the term's
    files of [wins / games over the rows of the term's panels that its mask keeps]. A term is (coef, files, panels,
    mask); mask(panel, our, their) -> a boolean array over that panel's rows, or None for every row. Files fixed,
    clustered on teams exactly as `fixed`: the per-row linear terms of every term are ADDED row by row, then each panel
    is one stratum of the rule's `q_our_team` / `q_dyadic`. With no mask and one panel a term it equals `fixed`
    (`selfcheck` holds that)."""
    psi = 0.0
    lin = {}                                                     # panel -> file -> the summed linear term per row
    for coef, files, panels, mask in terms:
        for r in files:
            keep = {p: (np.ones(len(data[r][p][2]), bool) if mask is None else mask(p, data[r][p][0], data[r][p][1]))
                    for p in panels}
            n = math.fsum(float(data[r][p][2][keep[p]].sum()) for p in panels)
            if n <= 0:
                raise SystemExit(f"a term of the statistic keeps no game of {r} on {panels}")
            rate = math.fsum(float(data[r][p][3][keep[p]].sum()) for p in panels) / n
            psi += coef * rate / len(files)
            for p in panels:
                _a, _b, games, wins = data[r][p]
                t = np.where(keep[p], (coef / len(files)) * (wins - rate * games) / n, 0.0)
                by = lin.setdefault(p, {})
                by[r] = by[r] + t if r in by else t
    schemes = {}
    for s in kr.SCHEMES:
        v, df = 0.0, 0
        for p, by in lin.items():
            runs = list(by)
            a = np.concatenate([data[r][p][0] for r in runs])
            b = np.concatenate([data[r][p][1] for r in runs])
            q, g = kr._Q[s](np.concatenate([by[r] for r in runs]), a, b)
            v += q
            df += g - 1
        v = max(v, 0.0)
        half = kr.t_quantile(level, df) * math.sqrt(v)
        schemes[s] = {"v_t": v, "df_t": df, "half": half, "lo": psi - half, "hi": psi + half}
    wide = kr.wider(schemes)
    return _pp({"psi": psi, "schemes": schemes, "deciding": wide, "lo": schemes[wide]["lo"],
                "hi": schemes[wide]["hi"]}, level)


# ------------------------------------------------------------------------------------------------ the GO rule
def exact_pp(cells, plus, minus):
    """100 x [mean over `plus` of wins / games - mean over `minus` of wins / games] as an exact Fraction;
    `plus` and `minus` are lists of (label, panel)."""
    def mean(cs):
        return sum(Fraction(int(cells[lab][p]["wins"]), int(cells[lab][p]["n"])) for lab, p in cs) / len(cs)
    return 100 * (mean(plus) - mean(minus))


def leg_pass(value_pp, bar_pp):
    """A leg of the GO rule: (passes, at_boundary). `value >= bar`, a value within EPS_PP of the bar not passing."""
    ok, near = cmp(value_pp, bar_pp, EPS_PP, above=True)
    return bool(ok), bool(near)


def go_rule(g_pp, d_fork_pp):
    g_ok, g_near = leg_pass(g_pp, G_BAR_PP)
    d_ok, d_near = leg_pass(d_fork_pp, D_BAR_PP)
    return {"class": GO if g_ok and d_ok else NO_GO,
            "leg_i": {"statistic": "G", "value_pp": float(g_pp), "bar_pp": G_BAR_PP, "passes": g_ok,
                      "at_boundary": g_near},
            "leg_ii": {"statistic": "D_fork", "value_pp": float(d_fork_pp), "bar_pp": D_BAR_PP, "passes": d_ok,
                       "at_boundary": d_near},
            "words": ("GO: the wide gap G is 3 pp or more and the procedural forks minus their controls on wide72 is "
                      "+1.0 pp or more (point estimates)" if g_ok and d_ok else
                      f"NO-GO: {NO_GO_WORDS}"),
            "notes": ["the owner may also say GO for the ladder's sake alone",
                      "Stage B is NOT approved by this read: its outcome goes to the owner"]}


# ------------------------------------------------------------------------------------------------ the records
def spec_of(leg):
    path = HERE / SPECS[leg][0]
    raw = path.read_bytes()
    if hashlib.sha256(raw).hexdigest() != SPECS[leg][1]:
        raise SystemExit(f"{path}: sha256 {hashlib.sha256(raw).hexdigest()} is not the registered {SPECS[leg][1]}")
    return json.loads(raw)


def void_reasons(record, leg):
    why = []
    if record.get("rule") != "b1_kakuna":
        why.append(f"the record's rule is {record.get('rule')!r}, not b1_kakuna")
    if record.get("spec_sha256") != SPECS[leg][1]:
        why.append(f"the record's spec_sha256 {record.get('spec_sha256')!r} is not the registered {SPECS[leg][1]}")
    if (record.get("completeness") or {}).get("class") != "COMPLETE":
        why.append(f"the record's completeness is {(record.get('completeness') or {}).get('class')!r}, not COMPLETE")
    if record.get("cells_inconclusive"):
        why.append(f"cells_inconclusive: {record['cells_inconclusive']}")
    dec = (record.get("decision") or {}).get("decision") or {}
    if dec.get("class") != kr.CLASSIFIED:
        why.append(f"the rule's decision is {dec.get('class')!r}: {dec.get('reasons')}")
    doc = record.get("inputs") or {}
    arms = doc.get("arms") or {}
    if {a: len(v) for a, v in arms.items()} != LEG_ARMS[leg]:
        why.append(f"the arms are {({a: len(v) for a, v in arms.items()})}, not {LEG_ARMS[leg]}")
    for p in LEG_PANELS[leg]:
        if p not in (doc.get("teamsets") or ()):
            why.append(f"team set {p} is not in the record")
    if not why:
        want = {lab: m["ref"]["sha256"] for lab, m in spec_of(leg)["models"].items()}
        got = {lab: (m or {}).get("sha256") for lab, m in (record.get("models") or {}).items()}
        if got != want:
            diff = sorted(lab for lab in set(want) | set(got) if want.get(lab) != got.get(lab))
            why.append(f"the files played are not the registered bytes: {diff}")
    return [f"{leg}: {w}" for w in why]


def _check_rule_line(record, name, blk):
    """The rule's own decision holds this contrast: its psi and two-way interval must be this file's."""
    c = record["decision"]["contrasts"][name]
    tw = blk["two_way"]
    for got, want in ((blk["psi_pp"], c["psi_pp"]), (tw["lo_pp"], c["lo_pp"]), (tw["hi_pp"], c["hi_pp"])):
        if abs(got - want) > 1e-9:
            raise SystemExit(f"{name}: this file computes {got}, the record's decision holds {want}")


def kinds_of_wide72():
    m = json.loads(WIDE_MANIFEST.read_text())
    return {t: row["kind"] for t, row in m["teams"].items()}


def by_kind(doc, data, files):
    """G by kind of wide team: G_k = L(nonwide72) - [R(we pilot kind k) + R(Kakuna pilots kind k) - L(wide72)], every
    rate on wide72 or nonwide72 and the mean of the three `nom` files. The two shifts inside the bracket are the
    piloting shift and the facing shift of kind k; a team that is merely weak moves them in opposite directions, so
    their sum is what is left of our own handling (first order)."""
    kind = kinds_of_wide72()
    names = doc["teams"][WIDE]
    k_of = np.array([kind[t] for t in names])

    def mask(k, role):
        return lambda _p, our, their: k_of[our if role == "our" else their] == k
    out = {}
    for k in ("a", "b", "c"):
        whole = (1.0, files, (WIDE,), None)
        out[k] = {
            "teams": int((k_of == k).sum()),
            "piloting_shift": general(data, [(1.0, files, (WIDE,), mask(k, "our")), (-1.0, files, (WIDE,), None)]),
            "facing_shift": general(data, [(1.0, files, (WIDE,), mask(k, "their")), (-1.0, files, (WIDE,), None)]),
            "G_k": general(data, [(1.0, files, (NONWIDE,), None), (-1.0, files, (WIDE,), mask(k, "our")),
                                  (-1.0, files, (WIDE,), mask(k, "their")), whole])}
    return out


def merged(doc_a, doc_b):
    """`data[label][panel]` over two records that play the SAME labels on different panels (leg ii and leg ii-b)."""
    a, b = kr._data(doc_a), kr._data(doc_b)
    if set(a) != set(b):
        raise SystemExit("the two lever records do not hold the same labels")
    return {lab: {**a[lab], **b[lab]} for lab in a}


def _cells(record):
    return {lab: {ts: {k: c[k] for k in ("n", "wins", "ties", "caps")} for ts, c in by.items()}
            for lab, by in record["inputs"]["cells"].items()}


def stage1(gap, lever):
    """STAGE 1, from the records of legs i and ii ALONE: every registered and reported number of the two legs, the
    GO line, and whether leg ii-b is played. A leg that is VOID reports nothing; the GO line needs both legs on one
    engine; leg ii-b is played iff leg ii is not VOID and its D_fork passes."""
    records = {"gap": gap, "lever": lever}
    void = {leg: void_reasons(records[leg], leg) for leg in STAGE1_LEGS}
    engines = {leg: (records[leg].get("inputs") or {}).get("engine") for leg in STAGE1_LEGS}
    line_void = [w for leg in STAGE1_LEGS for w in void[leg]]
    if not line_void and len(set(engines.values())) != 1:
        line_void = [f"the two records are not on ONE engine: {engines}"]
    out = {"schema": "wide_reads_verdict_v2", "stage": 1, "level": LEVEL, "eps_pp": EPS_PP,
           "spec_sha256": {leg: SPECS[leg][1] for leg in STAGE1_LEGS}, "engine": engines,
           "regime": {leg: (records[leg].get("regimes") or {}).get("anchor") for leg in STAGE1_LEGS},
           "rule_verdict_lines_reported": {leg: records[leg].get("verdict") for leg in STAGE1_LEGS}, "void": line_void}
    st, exact, cells = {}, {}, {}
    per_file, kinds = {}, {}
    if not void["gap"]:
        doc = gap["inputs"]
        data, arms = kr._data(doc), doc["arms"]
        st.update(G=block(data, arms, {"nom": 1.0}, PW_GAP), G_pstar=block(data, arms, {"pstar": 1.0}, PW_GAP),
                  G_nom_minus_pstar=block(data, arms, {"nom": 1.0, "pstar": -1.0}, PW_GAP))
        for p in (NONWIDE, WIDE):
            st[f"L_nom_{p}"] = block(data, arms, {"nom": 1.0}, {p: 1.0})
            st[f"L_pstar_{p}"] = block(data, arms, {"pstar": 1.0}, {p: 1.0})
            st[f"cand_{p}"] = block(data, arms, {"nom": 1.0, "pstar": -1.0}, {p: 1.0})
            _check_rule_line(gap, f"cand_{p}", st[f"cand_{p}"])
        per_file = {lab: block(data, {"one": [lab]}, {"one": 1.0}, PW_GAP) for lab in arms["nom"]}
        g_exact = exact_pp(doc["cells"], [(lab, NONWIDE) for lab in arms["nom"]], [(lab, WIDE) for lab in arms["nom"]])
        assert abs(float(g_exact) - st["G"]["psi_pp"]) < 1e-9
        exact["G_pp"] = str(g_exact)
        kinds = by_kind(doc, data, arms["nom"])
        cells["gap"] = _cells(gap)
    if not void["lever"]:
        ldoc = lever["inputs"]
        ldata, larms = kr._data(ldoc), ldoc["arms"]
        st["D_fork"] = block(ldata, larms, FORK, {WIDE: 1.0})
        st["D_scratch"] = block(ldata, larms, SCRATCH, {WIDE: 1.0})
        _check_rule_line(lever, "D_fork", st["D_fork"])
        _check_rule_line(lever, "D_scratch", st["D_scratch"])
        for a in LEG_ARMS["lever"]:
            st[f"L_{a}_{WIDE}"] = block(ldata, larms, {a: 1.0}, {WIDE: 1.0})
        d_exact = exact_pp(ldoc["cells"], [(lab, WIDE) for lab in larms["proc"]], [(lab, WIDE) for lab in larms["c0"]])
        assert abs(float(d_exact) - st["D_fork"]["psi_pp"]) < 1e-9
        exact["D_fork_pp"] = str(d_exact)
        cells["lever"] = _cells(lever)
        d_ok, d_near = leg_pass(d_exact, D_BAR_PP)
        iib = {"play": d_ok, "statistic": "D_fork", "value_pp": float(d_exact), "bar_pp": D_BAR_PP, "passes": d_ok,
               "at_boundary": d_near, "words": PLAY_WORDS if d_ok else NOT_PLAYED_WORDS}
    else:
        iib = {"play": False, "statistic": "D_fork", "value_pp": None, "bar_pp": D_BAR_PP, "passes": False,
               "at_boundary": False, "words": NOT_PLAYED_WORDS + " (leg ii is VOID)"}
    go = {"class": VOID} if line_void else go_rule(Fraction(exact["G_pp"]), Fraction(exact["D_fork_pp"]))
    return dict(out, go_rule=go, leg_iib=iib, exact=exact, statistics=st, per_file_G=per_file, G_by_kind=kinds,
                cells=cells)


def _plain(doc):
    """A verdict as its JSON file holds it (floats survive the round trip exactly)."""
    return json.loads(json.dumps(doc))


def stage2(gap, lever, nonwide, stage1_on_file):
    """STAGE 2: leg ii-b's REPORTED numbers, after a stage 1 that said play. Stage 1 is recomputed from the same two
    records and must EQUAL the stage-1 verdict on file; the GO line is copied from it and nothing here can move it."""
    if not ((stage1_on_file or {}).get("stage") == 1 and isinstance(stage1_on_file.get("leg_iib"), dict)):
        raise Refusal("stage 2 refused: the --stage1 file is not a stage-1 verdict of this read")
    if stage1_on_file["leg_iib"].get("play") is not True:
        raise Refusal(f"stage 2 refused: stage 1 said \"{stage1_on_file['leg_iib'].get('words')}\"; leg ii-b's unit "
                      "seeds stay reserved and are never played")
    s1 = _plain(stage1(gap, lever))
    if s1 != stage1_on_file:
        differ = sorted(k for k in set(s1) | set(stage1_on_file) if s1.get(k) != stage1_on_file.get(k))
        raise Refusal(f"stage 2 refused: the records given for legs i and ii do not reproduce the stage-1 verdict on "
                      f"file (they differ in {differ}); the GO line was final at stage 1")
    void = void_reasons(nonwide, "lever_nonwide")
    engine = (nonwide.get("inputs") or {}).get("engine")
    if not void and engine != s1["engine"]["lever"]:
        void = [f"lever_nonwide: its engine {engine!r} is not leg ii's {s1['engine']['lever']!r}"]
    st = {}
    if not void:
        ldoc, ndoc = lever["inputs"], nonwide["inputs"]
        larms = ldoc["arms"]
        if ndoc["arms"] != larms:
            raise SystemExit("leg ii-b's arms are not leg ii's")
        both = merged(ldoc, ndoc)
        st["D_fork_nonwide"] = block(both, larms, FORK, {NONWIDE: 1.0})
        st["D_scratch_nonwide"] = block(both, larms, SCRATCH, {NONWIDE: 1.0})
        _check_rule_line(nonwide, "D_fork_nonwide", st["D_fork_nonwide"])
        _check_rule_line(nonwide, "D_scratch_nonwide", st["D_scratch_nonwide"])
        st["D_fork_wide_minus_nonwide"] = block(both, larms, FORK, {WIDE: 1.0, NONWIDE: -1.0})
        st["D_scratch_wide_minus_nonwide"] = block(both, larms, SCRATCH, {WIDE: 1.0, NONWIDE: -1.0})
        for a in LEG_ARMS["lever"]:
            st[f"L_{a}_{NONWIDE}"] = block(both, larms, {a: 1.0}, {NONWIDE: 1.0})
            st[f"G_{a}"] = block(both, larms, {a: 1.0}, PW_GAP)
    return {"schema": "wide_reads_verdict_v2", "stage": 2, "stage1": s1,
            "stage1_sha256": hashlib.sha256(json.dumps(s1, sort_keys=True).encode()).hexdigest(),
            "go_rule": s1["go_rule"],
            "leg_iib": {"spec_sha256": SPECS["lever_nonwide"][1], "engine": engine, "void": void,
                        "regime": (nonwide.get("regimes") or {}).get("anchor"),
                        "rule_verdict_line_reported": nonwide.get("verdict"), "statistics": st,
                        "cells": {} if void else _cells(nonwide)}}


def line(name, b):
    tw = b.get("two_way")
    two = f" | two-way [{tw['lo_pp']:+.2f}, {tw['hi_pp']:+.2f}] ({tw['df']:.1f} df)" if tw else ""
    return (f"  {name:<30} {b['psi_pp']:+7.2f} pp  files-fixed {round(100 * b['level'])} % "
            f"[{b['lo_pp']:+.2f}, {b['hi_pp']:+.2f}] ({b['deciding_scheme']}){two}")


def show(v):
    if v["stage"] == 2:
        show(v["stage1"])
        b = v["leg_iib"]
        print("STAGE 2: stage 1 reproduced exactly from the same two records; the GO line above is stage 1's, unchanged")
        print(f"  the rule's own verdict line of lever_nonwide (REPORTED, two-way, 0.90): {b['rule_verdict_line_reported']}")
        for w in b["void"]:
            print(f"  leg ii-b VOID (its reported numbers only): {w}")
        for k, blk in b["statistics"].items():
            print(line(k, blk))
        return
    print(f"wide reads, STAGE 1 (legs i and ii): engine {v['engine']}")
    for leg, ln in v["rule_verdict_lines_reported"].items():
        print(f"  the rule's own verdict line of {leg} (REPORTED, two-way, 0.90): {ln}")
    g = v["go_rule"]
    if g["class"] == VOID:
        print("VOID: no GO line is read")
        for w in v["void"]:
            print(f"  {w}")
    else:
        for k in ("leg_i", "leg_ii"):
            x = g[k]
            print(f"GO RULE {k}: {x['statistic']} = {x['value_pp']:+.3f} pp against {x['bar_pp']} pp: "
                  f"{'PASSES' if x['passes'] else 'DOES NOT PASS'}" + (" (AT-BOUNDARY)" if x["at_boundary"] else ""))
        print(f"GO RULE (FINAL at stage 1): {g['class']}. {g['words']}")
        for n in g["notes"]:
            print(f"  note: {n}")
    print(f"LEG ii-b: {v['leg_iib']['words']}")
    for k, b in v["statistics"].items():
        print(line(k, b))
    for lab, b in v["per_file_G"].items():
        print(line(f"G of {lab}", b))
    for k, by in v["G_by_kind"].items():
        for name in ("piloting_shift", "facing_shift", "G_k"):
            print(line(f"kind {k} ({by['teams']} teams) {name}", by[name]))


# ------------------------------------------------------------------------------------------------ banked (the prior)
def wide_teams_of(panels):
    """{panel: {team stem: is wide}} by the registered module, against this checkout's pool."""
    from main import heldout_panels as HP
    from main import wide_teams as WT

    pool = WT.pool_sets()
    out = {p: {Path(lab).stem: WT.classify(text, pool).is_wide for lab, text in HP.panel_team_texts(p)} for p in panels}
    return out, pool.ident()


def _nom_labels(rec, arm):
    doc = rec["inputs"]
    labs = {int(doc["seeds"][lab]): lab for lab in doc["arms"][arm]}
    for s, lab in labs.items():
        if (rec.get("models") or {}).get(lab, {}).get("sha256") != NOM_SHA256.get(s):
            raise SystemExit(f"{rec.get('read')}: {lab} is not the nominated final of seed {s}")
    return [labs[s] for s in sorted(labs)]


def split_terms(files, panels, wide_of, doc):
    """[neither wide] - [both wide], each a rate pooled over `panels`, the mean of `files`."""
    flags = {p: np.array([wide_of[p][t] for t in doc["teams"][p]]) for p in panels}

    def both(p, our, their):
        return flags[p][our] & flags[p][their]

    def neither(p, our, their):
        return ~flags[p][our] & ~flags[p][their]
    return [(1.0, files, tuple(panels), neither), (-1.0, files, tuple(panels), both)], both, neither


def team_bootstrap(data, files, panels, both, neither, draws, seed):
    """The plan's interval of the split: teams resampled within each panel, a game weighted by the product of its
    two teams' draw counts; the percentile interval at 90 %."""
    rng = np.random.default_rng(seed)
    out = []
    n_teams = {p: int(max(data[files[0]][p][0].max(), data[files[0]][p][1].max())) + 1 for p in panels}
    for _ in range(draws):
        w = {p: np.bincount(rng.integers(0, n_teams[p], n_teams[p]), minlength=n_teams[p]).astype(float)
             for p in panels}
        gaps = []
        for r in files:
            num = {"b": 0.0, "n": 0.0}
            den = {"b": 0.0, "n": 0.0}
            for p in panels:
                a, b, games, wins = data[r][p]
                ww = w[p][a] * w[p][b]
                for key, m in (("b", both(p, a, b)), ("n", neither(p, a, b))):
                    num[key] += float((ww * wins)[m].sum())
                    den[key] += float((ww * games)[m].sum())
            if den["b"] > 0 and den["n"] > 0:
                gaps.append(num["n"] / den["n"] - num["b"] / den["b"])
        if len(gaps) == len(files):
            out.append(sum(gaps) / len(gaps))
    out.sort()
    return 100 * out[int(0.05 * len(out))], 100 * out[int(0.95 * len(out)) - 1], len(out)


def banked():
    print("DESCRIPTIVE, NOT BLIND. The same files' banked games against Kakuna on the unfamiliar panels (the read pin "
          "15136b61, other deals), split by `main.wide_teams` (gen3_wide_team_v1) into deals where NEITHER team is "
          "wide and deals where BOTH are. Both sides draw from one panel, so team strength is balanced in each rate. "
          "These rates were known before this page was written; they are a description and never the verdict.")
    wide_of, ident = wide_teams_of(U)
    print(f"the pool the module read: {ident}")
    print("wide teams by panel: " + ", ".join(f"{p} {sum(wide_of[p].values())} of {len(wide_of[p])}" for p in U)
          + f"; U {sum(sum(wide_of[p].values()) for p in U)} of {sum(len(wide_of[p]) for p in U)}")
    jobs = [("Z1's deals (unit seeds 400-459), the nominated finals", Z1_RECORD, "nom", True),
            ("Z1's deals, P*", Z1_RECORD, "pstar", False),
            ("X76's read's deals (unit seeds 180-239), the nominated finals", X76_RECORD, "lo2", True)]
    for title, path, arm, nominated in jobs:
        rec = json.loads(path.read_text())
        doc = rec["inputs"]
        data = kr._data(doc)
        files = _nom_labels(rec, arm) if nominated else list(doc["arms"][arm])
        print(f"\n{title}: {rec['read']}, regime {rec['regimes']['anchor']}, files {files}")
        for panels in (U, ("forum72", "heldout72_hpfix"), ("forum72",), ("heldout72_hpfix",), ("p72",)):
            terms, both, neither = split_terms(files, panels, wide_of, doc)
            g = general(data, terms)
            nb = sum(int(data[files[0]][p][2][both(p, data[files[0]][p][0], data[files[0]][p][1])].sum()) for p in panels)
            nn = sum(int(data[files[0]][p][2][neither(p, data[files[0]][p][0], data[files[0]][p][1])].sum())
                     for p in panels)
            lo, hi, used = team_bootstrap(data, files, panels, both, neither, 2000, POWER_SEED)
            r_n = general(data, [terms[0]])["psi_pp"]
            r_b = -general(data, [terms[1]])["psi_pp"]
            print(f"  {'+'.join(panels):<34} neither wide {r_n:6.2f} % ({nn} games a file) | both wide {r_b:6.2f} % "
                  f"({nb}) | gap {g['psi_pp']:+6.2f} pp | teams resampled 90 % [{lo:+.2f}, {hi:+.2f}] ({used} draws) | "
                  f"cluster sandwich 90 % [{g['lo_pp']:+.2f}, {g['hi_pp']:+.2f}] ({g['deciding_scheme']})")
        # the pooled rows mix panels (most both-wide deals are p72's, most neither-wide deals forum72's and
        # heldout72_hpfix's), so a level difference BETWEEN panels enters them; the within-panel mean does not
        for panels in (U, ("forum72", "heldout72_hpfix")):
            terms = []
            for p in panels:
                t2, _b, _n = split_terms(files, (p,), wide_of, doc)
                terms += [(c / len(panels), f, ps, m) for c, f, ps, m in t2]
            g = general(data, terms)
            print(f"  WITHIN-PANEL mean, {'+'.join(panels):<25} the mean of each panel's own gap, panels at equal weight"
                  f": gap {g['psi_pp']:+6.2f} pp | cluster sandwich 90 % [{g['lo_pp']:+.2f}, {g['hi_pp']:+.2f}] "
                  f"({g['deciding_scheme']})")


    # the from-scratch lever's own files on forum72 (Z3a): the breadth cell minus the control cell at 50M, by width
    rec = json.loads(Z3A_RECORD.read_text())
    doc = rec["inputs"]
    data, arms = kr._data(doc), doc["arms"]
    flag = np.array([wide_of["forum72"][t] for t in doc["teams"]["forum72"]])
    cuts = (("every deal (Z3a's `breadth_narrow_F`)", None),
            ("we pilot a wide team (the plan's cut)", lambda _p, our, _t: flag[our]),
            ("Kakuna pilots a wide team", lambda _p, _o, their: flag[their]),
            ("both teams wide", lambda _p, our, their: flag[our] & flag[their]),
            ("neither team wide", lambda _p, our, their: ~flag[our] & ~flag[their]))
    print(f"\nZ3a's deals (unit seeds 460-519), forum72: mean(br) - mean(c50), D_scratch's six files; {rec['read']}, "
          f"regime {rec['regimes']['anchor']}")
    for title, mask in cuts:
        g = general(data, [(1.0, arms["Br"], ("forum72",), mask), (-1.0, arms["C"], ("forum72",), mask)])
        a, b = data[arms["Br"][0]]["forum72"][0], data[arms["Br"][0]]["forum72"][1]
        n = int(data[arms["Br"][0]]["forum72"][2][np.ones(len(a), bool) if mask is None else mask("forum72", a, b)].sum())
        print(f"  {title:<40} {n:>5} games a file | {g['psi_pp']:+6.2f} pp | cluster sandwich 90 % "
              f"[{g['lo_pp']:+.2f}, {g['hi_pp']:+.2f}] ({g['deciding_scheme']})")


# ------------------------------------------------------------------------------------------------ power
def state_deals(which):
    """{label: {panel: [(unit seed, our team, their team, win), ...]}} of a RECORDED read's counted units."""
    path = STATES[which][0]
    raw = path.read_bytes()
    g = json.loads(raw)["anchor"]["kakuna"]
    out = {}
    for u in g["units"]:
        if not u.get("counted"):
            continue
        rows = out.setdefault(u["label"], {}).setdefault(u["panel"], [])
        for _half, _i, our, their, win, _tie, _cap in kr.unit_deals(u, {}):
            rows.append((int(u["unit_seed"]), our, their, int(win)))
    return out, hashlib.sha256(raw).hexdigest(), sorted({int(u["unit_seed"]) for u in g["units"]})


def window_data(deals, labels, panels, seeds):
    """`data[label][panel]` of the rule's shape, one row a game, over the units whose seed is in `seeds`."""
    keep = set(seeds)
    data = {lab: {} for lab in labels}
    for p in panels:
        rows = {lab: [r for r in deals[lab][p] if r[0] in keep] for lab in labels}
        ids = {t: i for i, t in enumerate(sorted({t for rs in rows.values() for r in rs for t in r[1:3]}))}
        for lab, rs in rows.items():
            data[lab][p] = (np.array([ids[r[1]] for r in rs]), np.array([ids[r[2]] for r in rs]),
                            np.ones(len(rs)), np.array([float(r[3]) for r in rs]))
    return data


def windows(seeds, games):
    """The contiguous blocks of games / 20 unit seeds: the first and the last (one block when they coincide)."""
    k = games // 20
    out = [seeds[:k]]
    if seeds[-k:] != seeds[:k]:
        out.append(seeds[-k:])
    return out


def deal_variance(data, w_run, pw):
    """The same sandwich with the DEAL (the ordered pair of teams, across files) as the cluster: binomial noise and
    the luck of the pairing, which more games buy. V_T minus this is what the teams carry."""
    terms = kr.linear_terms(data, w_run, pw)
    v = 0.0
    for p, by in terms.items():
        runs = list(by)
        a = np.concatenate([data[r][p][0] for r in runs])
        b = np.concatenate([data[r][p][1] for r in runs])
        v += kr.q_our_team(np.concatenate([by[r] for r in runs]), a * 100000 + b)[0]
    return v


def measure(deals, labels_w, pw, seeds):
    """(V_T of the wider scheme, V_deal, psi) in pp^2, pp^2, pp of one statistic on one window."""
    labels = list(labels_w)
    data = window_data(deals, labels, list(pw), seeds)
    ff = fixed(data, labels_w, pw)
    return 1e4 * ff["schemes"][ff["deciding"]]["v_t"], 1e4 * deal_variance(data, labels_w, pw), 100 * ff["psi"]


def _avg(xs):
    return sum(xs) / len(xs)


def p_at_least(bar, true, se):
    """P(estimate >= bar + EPS_PP) for a normal estimate."""
    return 1 - NormalDist().cdf((bar + float(EPS_PP) - true) / se)


def simulate_g(rng, units, gap_pp, par):
    """One simulated leg i: two panels of 72 fresh teams, three files, the lane's deal (unit u pairs ten draws of
    stream u, ours, with ten of stream u + 1, Kakuna's; each pair is played twice; both panels on the same streams).
    P(win) = 0.5 (+ gap on nonwide72) + strength[ours] - strength[theirs] + pilot[ours] + face[theirs]
    + file-by-team[file, ours], clipped to [0.02, 0.98]; the three files' outcomes of one game share a latent draw
    (correlation rho: sibling networks play one deal alike). Returns `data` for `fixed`."""
    from scipy.special import ndtri

    streams = rng.integers(0, 72, (units + 1, 10))
    our = np.repeat(streams[:-1].reshape(-1), 2)
    their = np.repeat(streams[1:].reshape(-1), 2)
    files = ("f1", "f2", "f3")
    data = {f: {} for f in files}
    for panel, shift in ((NONWIDE, gap_pp / 100.0), (WIDE, 0.0)):
        strength, pilot, face = (rng.normal(0, par[k] / 100.0, 72) for k in ("strength", "pilot", "face"))
        base = 0.5 + shift + strength[our] - strength[their] + pilot[our] + face[their]
        common = rng.normal(0, 1, len(our))
        for f in files:
            inter = rng.normal(0, par["file_team"] / 100.0, 72)
            p = np.clip(base + inter[our], 0.02, 0.98)
            z = math.sqrt(par["rho"]) * common + math.sqrt(1 - par["rho"]) * rng.normal(0, 1, len(our))
            data[f][panel] = (our, their, np.ones(len(our)), (z < ndtri(p)).astype(float))
    return data


def calibrate(target_se):
    """Is the registered sandwich the right size for a difference of two panel levels, and is the plan's team
    bootstrap? A simulation with KNOWN truth through the lane's deal and this file's `fixed`."""
    par = {"strength": 6.0, "pilot": 8.0, "face": 6.0, "file_team": 3.0, "rho": 0.55}
    w = {f: 1 / 3 for f in ("f1", "f2", "f3")}
    print(f"  CALIBRATION by simulation (known truth; team SDs in pp: strength {par['strength']}, piloting "
          f"{par['pilot']}, facing {par['face']}, file-by-team {par['file_team']}; the three files' outcomes of one "
          f"game correlated {par['rho']}): 1,000 simulated reads a row, fresh teams each")
    print(f"    {'games':>6} {'true gap':>9} {'SD of G':>8} {'mean sandwich SE':>17} {'deal%':>6} {'P(G >= 3)':>10} "
          f"{'normal approx':>14} {'90% interval covers':>20}")
    rng = np.random.default_rng(POWER_SEED + 7)
    for n in (600, 1200):
        for gap in (0.0, 5.0):
            est, ses, deal, cover = [], [], [], 0
            for _ in range(1000):
                data = simulate_g(rng, n // 20, gap, par)
                ff = fixed(data, w, PW_GAP)
                est.append(100 * ff["psi"])
                ses.append(1e4 * ff["schemes"][ff["deciding"]]["v_t"])
                deal.append(1e4 * deal_variance(data, w, PW_GAP))
                cover += ff["lo"] <= gap / 100.0 <= ff["hi"]
            sd = float(np.std(est, ddof=1))
            print(f"    {n:>6} {gap:>9.1f} {sd:8.2f} {math.sqrt(_avg(ses)):17.2f} {100 * _avg(deal) / _avg(ses):6.0f} "
                  f"{float(np.mean(np.array(est) >= 3 + float(EPS_PP))):10.3f} {p_at_least(3, gap, sd):14.3f} "
                  f"{cover / 1000:20.3f}")
    # the plan's interval: teams resampled, a game weighted by the product of its two teams' draw counts
    sds, truth = [], []
    for _ in range(40):
        data = simulate_g(rng, 60, 0.0, par)
        boot = []
        for _b in range(300):
            val = 0.0
            for p, sign in ((NONWIDE, 1.0), (WIDE, -1.0)):
                cnt = np.bincount(rng.integers(0, 72, 72), minlength=72).astype(float)
                for f in w:
                    a, b, games, wins = data[f][p]
                    ww = cnt[a] * cnt[b]
                    val += sign * float((ww * wins).sum() / (ww * games).sum()) / 3
            boot.append(100 * val)
        sds.append(float(np.var(boot, ddof=1)))
        truth.append(100 * fixed(data, w, PW_GAP)["psi"])
    print(f"    the plan's team bootstrap on 40 of those reads at 1,200 games (teams resampled in either role, a game "
          f"weighted by the product of its teams' counts): its SD {math.sqrt(_avg(sds)):.2f} pp, where the true SD is "
          f"{float(np.std(truth, ddof=1)):.2f}: it multiplies the deal-level noise as well as the team-level, so its "
          f"intervals are too wide")
    print(f"    (the banked central case of (2) has SE {target_se:.2f} pp at 1,200 games)")


def power():
    print("THE READS' REACH, before any game. Every variance below is MEASURED with the registered estimator (the "
          "rule's cluster sandwich, the wider of its two team schemes) on the archived unit rows of RECORDED reads at "
          "the read pin, restricted to the first and to the last contiguous block of games / 20 unit seeds (averaged). "
          "V_deal is the same sandwich clustered on the deal (binomial noise and the luck of the pairing: more games "
          "buy it); V_T - V_deal is what the teams carry (more games do not). P(pass) is a normal approximation.")
    loaded = {}
    for which in STATES:
        deals, sha, seeds = state_deals(which)
        rec = json.loads(STATES[which][1].read_text())
        loaded[which] = (deals, seeds, rec)
        print(f"  {which}: {STATES[which][0]} sha256 {sha}; unit seeds {seeds[0]}-{seeds[-1]}; {len(deals)} files")
    wide_of, _ident = wide_teams_of(U)

    # ---------------------------------------------------------------- (1) a level on ONE panel: the three nom files
    print("\n(1) THE LEVEL OF THE THREE NOMINATED FINALS ON ONE PANEL (G is the difference of two such levels on two "
          "different sets of 72 teams, so its variance is their SUM). SE in pp; the share of V_T that is deal-level.")
    print(f"  {'read':<5} {'panel':<16} " + " ".join(f"{'SE@' + str(n):>8} {'deal%':>6}" for n in GAMES))
    lev = {n: {} for n in GAMES}                                  # games -> (read, panel) -> (V_T, V_deal)
    for which in ("z1", "x76", "x74"):
        deals, seeds, rec = loaded[which]
        labs = _nom_labels(rec, STATES[which][2])
        w = {lab: 1 / 3 for lab in labs}
        for p in U:
            cells = []
            for n in GAMES:
                ms = [measure(deals, w, {p: 1.0}, s) for s in windows(seeds, n)]
                lev[n][(which, p)] = (_avg([m[0] for m in ms]), _avg([m[1] for m in ms]))
                vt, vd = lev[n][(which, p)]
                cells.append(f"{math.sqrt(vt):8.2f} {100 * vd / vt:6.0f}")
            print(f"  {which:<5} {p:<16} " + " ".join(cells))
    # the team part by a second route: V(n) = A + B / n fitted on 600 and 1,200
    print("  V_T(n) = A + B / n through 600 and 1,200 games (A is the part no number of games removes):")
    summary = {}
    for name, pick in (("all nine cells", lambda k: True), ("heldout72_hpfix (the new panels' source)",
                                                           lambda k: k[1] == "heldout72_hpfix"),
                       ("forum72", lambda k: k[1] == "forum72"), ("p72", lambda k: k[1] == "p72")):
        v = {n: _avg([x[0] for k, x in lev[n].items() if pick(k)]) for n in GAMES}
        d = {n: _avg([x[1] for k, x in lev[n].items() if pick(k)]) for n in GAMES}
        a = 2 * v[1200] - v[600]
        summary[name] = v
        print(f"    {name:<42} mean V_T {v[600]:.2f} / {v[800]:.2f} / {v[1200]:.2f} pp2; deal part {d[600]:.2f} / "
              f"{d[800]:.2f} / {d[1200]:.2f}; A = {a:.2f} pp2 ({100 * a / v[1200]:.0f} % of V_T at 1,200, "
              f"{100 * a / v[600]:.0f} % at 600)")
    # are wide teams more varied than the others? the squared dyadic team sums of the level, by the team's class
    print("  do WIDE teams carry more team variance than the others? mean squared team sum of the level's linear "
          "terms (dyadic clusters), wide teams / other teams, at 1,200 games:")
    ratios = []
    for which in ("z1", "x76", "x74"):
        deals, seeds, rec = loaded[which]
        labs = _nom_labels(rec, STATES[which][2])
        for p in U:
            data = window_data(deals, labs, [p], seeds)
            terms = kr.linear_terms(data, {lab: 1 / 3 for lab in labs}, {p: 1.0})[p]
            names = sorted({t for lab in labs for r in deals[lab][p] for t in r[1:3]})
            t_sum = np.zeros(len(names))
            for lab in labs:
                a, b, _n, _w = data[lab][p]
                t_sum += np.bincount(a, weights=terms[lab], minlength=len(names))
                t_sum += np.bincount(b, weights=np.where(a == b, 0.0, terms[lab]), minlength=len(names))
            flag = np.array([wide_of[p][t] for t in names])
            ratios.append(float((t_sum[flag] ** 2).mean() / (t_sum[~flag] ** 2).mean()))
            print(f"    {which:<5} {p:<16} {int(flag.sum()):>2} wide teams: ratio {ratios[-1]:.2f}")
    geo = math.exp(_avg([math.log(r) for r in ratios]))
    print(f"    geometric mean of the nine ratios: {geo:.2f}")

    # ---------------------------------------------------------------- (2) G
    print("\n(2) G = level(nonwide72) - level(wide72), three files: SE = sqrt(V_T(panel 1) + V_T(panel 2)).")
    cases = {"central: two panels like the mean of the nine banked cells": lambda n: 2 * summary["all nine cells"][n],
             "like heldout72_hpfix twice (the same source as both new panels)":
                 lambda n: 2 * summary["heldout72_hpfix (the new panels' source)"][n],
             "wide72 like p72 (the widest, most varied banked panel), nonwide72 like heldout72_hpfix":
                 lambda n: summary["p72"][n] + summary["heldout72_hpfix (the new panels' source)"][n]}
    truths = (0, 2, 3, 4, 5, 6, 8)
    g_se = {}
    for name, var in cases.items():
        print(f"  {name}")
        print(f"    {'games':>6} {'SE':>6} {'90% half':>9}   P(G >= 3 pp) at a true gap of " + "  ".join(f"{t:>5}" for t in truths))
        for n in GAMES:
            se = math.sqrt(var(n))
            g_se[(name, n)] = se
            print(f"    {n:>6} {se:6.2f} {kr.t_quantile(LEVEL, 142) * se:9.2f}" + " " * 32
                  + "  ".join(f"{p_at_least(3, t, se):5.2f}" for t in truths))
    # the deal part, checked by replication: one panel's level on three reads' deals shares its teams, so the
    # variance of the three levels is the deal part alone
    reps = []
    for p in U:
        levels = []
        for which in ("z1", "x76", "x74"):
            deals, seeds, rec = loaded[which]
            labs = _nom_labels(rec, STATES[which][2])
            levels.append(measure(deals, {lab: 1 / 3 for lab in labs}, {p: 1.0}, seeds)[2])
        reps.append(float(np.var(levels, ddof=1)))
        print(f"  {p}: the three files' level on Z1's, X76's and X74's deals: " + ", ".join(f"{x:.2f}" for x in levels)
              + f" %; variance {reps[-1]:.2f} pp2")
    print(f"  check of the DEAL part by replication (the same 72 teams, other deals): mean variance of a panel's level "
          f"across the three reads {_avg(reps):.2f} pp2 (6 df), against the measured deal part at 1,200 games "
          f"{_avg([x[1] for x in lev[1200].values()]):.2f} pp2")
    calibrate(g_se[("central: two panels like the mean of the nine banked cells", 1200)])

    # ---------------------------------------------------------------- (3) D_scratch: Z3a's own files on forum72
    print("\n(3) D_scratch = mean(br, 3 files) - mean(c50, 3 files) on common deals. Measured on Z3a's rows: THE SAME "
          "SIX FILES on forum72 (unit seeds 460-519).")
    deals, seeds, rec = loaded["z3a"]
    arms = rec["inputs"]["arms"]
    w = {**{lab: 1 / 3 for lab in arms["Br"]}, **{lab: -1 / 3 for lab in arms["C"]}}
    s2 = rec["decision"]["contrasts"]["breadth_narrow_F"]["s2_pp2"]
    d_scr = {}
    pair_var = {}
    for n in GAMES:
        ms = [measure(deals, w, {"forum72": 1.0}, s) for s in windows(seeds, n)]
        vt, vd = _avg([m[0] for m in ms]), _avg([m[1] for m in ms])
        # the sampling variance of a file's deviation from its arm's mean = half the variance of a 1 v 1 difference
        pv = []
        for arm in ("Br", "C"):
            labs = arms[arm]
            for i in range(len(labs)):
                for j in range(i + 1, len(labs)):
                    pv += [measure(deals, {labs[i]: 1.0, labs[j]: -1.0}, {"forum72": 1.0}, s)[0] / 2
                           for s in windows(seeds, n)]
        pair_var[n] = _avg(pv)
        d_scr[n] = (vt, vd)
    sig2_scr = max(0.0, s2 - pair_var[1200])
    print(f"  the rule's pooled within-arm variance of the six file scores at 1,200 games: s2 = {s2:.2f} pp2; of it "
          f"{pair_var[1200]:.2f} pp2 is sampling (half the files-fixed variance of a 1 v 1 difference on common deals), "
          f"so the between-file (seed) variance is {sig2_scr:.2f} pp2 (SD {math.sqrt(sig2_scr):.2f} pp)")
    lever_truths = (0, 1, 2, 3, 5)
    print(f"    {'games':>6} {'SE files-fixed':>15} {'deal%':>6} {'SE with seeds':>14}   P(D >= +1.0 pp) at a true "
          + "  ".join(f"{t:>+5}" for t in lever_truths) + "   (files fixed | a lever like this, seeds resampled)")
    for n in GAMES:
        vt, vd = d_scr[n]
        se_f, se_l = math.sqrt(vt), math.sqrt(vt + sig2_scr * (1 / 3 + 1 / 3))
        print(f"    {n:>6} {se_f:15.2f} {100 * vd / vt:6.0f} {se_l:14.2f}" + " " * 30
              + "  ".join(f"{p_at_least(1, t, se_f):5.2f}" for t in lever_truths) + "  |  "
              + "  ".join(f"{p_at_least(1, t, se_l):5.2f}" for t in lever_truths))

    # ---------------------------------------------------------------- (4) D_fork: five files against eight
    print("\n(4) D_fork = mean(proc, 5 files) - mean(c0, 8 files) on common deals. Its own files have no archived unit "
          "rows at this pin, so the files-fixed variance is measured on X74's 18 sibling files of one parent (forks of "
          "one lineage, as proc and c0 are of P*): 200 seeded splits into 5 against 8, each U panel, averaged.")
    deals, seeds, rec = loaded["x74"]
    labels = sorted(deals)
    rng = np.random.default_rng(POWER_SEED + 1)
    splits = [rng.permutation(len(labels))[:13] for _ in range(200)]
    d_fork = {}
    for n in GAMES:
        vts, vds = [], []
        for p in U:
            for s in windows(seeds, n):
                data = window_data(deals, labels, [p], s)
                for sp in splits:
                    w = {**{labels[i]: 1 / 5 for i in sp[:5]}, **{labels[i]: -1 / 8 for i in sp[5:]}}
                    ff = fixed(data, w, {p: 1.0})
                    vts.append(1e4 * ff["schemes"][ff["deciding"]]["v_t"])
                    vds.append(1e4 * deal_variance(data, w, {p: 1.0}))
        d_fork[n] = (_avg(vts), _avg(vds), min(vts), max(vts))
    # 1 v 1 sampling variance among X74's siblings at 1,200 games (for the seed variance of the real files below)
    pv = []
    rng = np.random.default_rng(POWER_SEED + 2)
    for p in U:
        data = window_data(deals, labels, [p], seeds)
        for _ in range(60):
            i, j = rng.choice(len(labels), 2, replace=False)
            ff = fixed(data, {labels[i]: 1.0, labels[j]: -1.0}, {p: 1.0})
            pv.append(1e4 * ff["schemes"][ff["deciding"]]["v_t"] / 2)
    samp = _avg(pv)
    # the real files' between-file variance: their committed per-file rates on forum72 (1,200 games each, another pin)
    n1p = json.loads(N1P_RECORD.read_text())["inputs"]["h"]
    x60 = json.loads(X60T_RECORD.read_text())["inputs"]["primary"]["counts"]

    proc = [100.0 * n1p["on"][s]["forum72"][0] / n1p["on"][s]["forum72"][1] for s in sorted(n1p["on"])]
    c0 = [100.0 * x60[k]["forum72"]["wins"] / x60[k]["forum72"]["n"] for k in sorted(x60) if k.startswith("c0_")]
    if len(proc) != 5 or len(c0) != 8:
        raise SystemExit(f"the committed records hold {len(proc)} proc and {len(c0)} c0 rates")
    s2_proc, s2_c0 = float(np.var(proc, ddof=1)), float(np.var(c0, ddof=1))
    sig2_proc, sig2_c0 = max(0.0, s2_proc - samp), max(0.0, s2_c0 - samp)
    print(f"  the real files on forum72 (committed records, 1,200 games a file): proc {', '.join(f'{x:.2f}' for x in proc)} "
          f"(s2 {s2_proc:.2f} pp2); c0 {', '.join(f'{x:.2f}' for x in c0)} (s2 {s2_c0:.2f} pp2)")
    print(f"  the sampling variance of one file's deviation from its arm's mean at 1,200 games: {samp:.2f} pp2 (X74's "
          f"siblings, 1 v 1 on common deals); so the between-file (seed) variance is proc {sig2_proc:.2f}, c0 "
          f"{sig2_c0:.2f} pp2; as measured WITHOUT that subtraction (an upper reading): {s2_proc:.2f}, {s2_c0:.2f}")
    print(f"    {'games':>6} {'SE files-fixed':>15} {'(min-max)':>12} {'deal%':>6} {'SE with seeds':>14} {'upper':>6}   "
          f"P(D >= +1.0 pp) at a true " + "  ".join(f"{t:>+5}" for t in lever_truths)
          + "   (files fixed | seeds resampled | seeds, upper reading)")
    d_se = {}
    for n in GAMES:
        vt, vd, lo, hi = d_fork[n]
        se_f = math.sqrt(vt)
        se_l = math.sqrt(vt + sig2_proc / 5 + sig2_c0 / 8)
        se_u = math.sqrt(vt + s2_proc / 5 + s2_c0 / 8)
        d_se[n] = (se_f, se_l, se_u)
        print(f"    {n:>6} {se_f:15.2f} {f'({math.sqrt(lo):.2f}-{math.sqrt(hi):.2f})':>12} {100 * vd / vt:6.0f} "
              f"{se_l:14.2f} {se_u:6.2f}" + " " * 28
              + "  ".join(f"{p_at_least(1, t, se_f):5.2f}" for t in lever_truths) + "  |  "
              + "  ".join(f"{p_at_least(1, t, se_l):5.2f}" for t in lever_truths) + "  |  "
              + "  ".join(f"{p_at_least(1, t, se_u):5.2f}" for t in lever_truths))

    # ---------------------------------------------------------------- (5) the choice, and P(GO)
    central = "central: two panels like the mean of the nine banked cells"
    print("\n(5) THE CHOICE of games a file a panel, by the brief's rule: the smallest of 600 / 800 / 1,200 with "
          "P(G >= 3 | true 5) >= 0.80 and P(G >= 3 | true 0) <= 0.10 (leg i, the central case), and with "
          "P(D_fork >= 1 | true +3) >= 0.90 (leg ii, seeds resampled).")
    pick_i = pick_ii = None
    for n in GAMES:
        se = g_se[(central, n)]
        a, b = p_at_least(3, 5, se), p_at_least(3, 0, se)
        ok = a >= 0.80 and b <= 0.10
        pick_i = pick_i or (n if ok else None)
        print(f"  leg i  at {n:>5}: P(G >= 3 | 5) = {a:.3f}, P(G >= 3 | 0) = {b:.3f}: {'MEETS' if ok else 'does not meet'}")
    for n in GAMES:
        c = p_at_least(1, 3, d_se[n][1])
        ok = c >= 0.90
        pick_ii = pick_ii or (n if ok else None)
        print(f"  leg ii at {n:>5}: P(D_fork >= 1 | +3) = {c:.3f} (upper reading {p_at_least(1, 3, d_se[n][2]):.3f}): "
              f"{'MEETS' if ok else 'does not meet'}")
    n_i, n_ii = pick_i or 1200, pick_ii or 1200
    print(f"  CHOSEN: leg i {n_i} games a file a panel" + ("" if pick_i else " (no size meets the rule: the largest)")
          + f"; leg ii {n_ii}" + ("" if pick_ii else " (no size meets the rule: the largest)"))
    print(f"\n  P(GO) = P(G >= 3) x P(D_fork >= 1), the two legs on different files and different unit seeds; leg i at "
          f"{n_i} (central case), leg ii at {n_ii} (seeds resampled). Rows: the true G; columns: the true D_fork.")
    cols = (0, 1, 2, 3, 5)
    print("    true G \\ true D_fork " + "  ".join(f"{t:>+5}" for t in cols))
    for g in (0, 2, 3, 4, 5, 6, 8):
        print(f"    {g:>20} " + "  ".join(
            f"{p_at_least(3, g, g_se[(central, n_i)]) * p_at_least(1, t, d_se[n_ii][1]):5.2f}" for t in cols))
    print(f"\n  LEG ii-b IS CONDITIONAL: it is played iff D_fork passes, so P(leg ii-b is played) is leg ii's own pass "
          f"probability at {n_ii} games a file. The certain games are legs i and ii's, "
          f"{4 * 2 * n_i + 19 * n_ii:,}; leg ii-b adds {19 * n_ii:,} when it is played.")
    print("    true D_fork (pp)                     " + "  ".join(f"{t:>+6}" for t in cols))
    for name, k in (("seeds resampled", 1), ("these thirteen files fixed", 0), ("seeds, upper reading", 2)):
        print(f"    P(played), {name:<26} " + "  ".join(f"{p_at_least(1, t, d_se[n_ii][k]):6.2f}" for t in cols))
    print("    expected games in all (seeds resampled) " + "  ".join(
        f"{4 * 2 * n_i + 19 * n_ii + 19 * n_ii * p_at_least(1, t, d_se[n_ii][1]):6,.0f}" for t in cols))
    # what the condition does to leg ii-b's numbers: D_fork on wide72 is seen there only after it passed
    nd, se = NormalDist(), d_se[n_ii][1]

    def excess(t):
        a = (1 + float(EPS_PP) - t) / se
        return se * nd.pdf(a) / (1 - nd.cdf(a))
    print("    THE SELECTION the condition makes: when leg ii-b is played, D_fork on wide72 has passed, so its expected "
          "value there exceeds the truth, and so does the expected wide72-minus-nonwide72 difference when the lever's "
          "true effect is the same on both panels. D_fork on nonwide72 itself is not selected.")
    print("    E[D_fork on wide72 | played] - truth (pp)" + "  ".join(f"{excess(t):+6.2f}" for t in cols))


# ------------------------------------------------------------------------------------------------ rehearse
def synthetic_record(leg, rng, level_pp, arm_pp):
    """A record of `leg`'s shape with PLANTED truths, decided by the rule's own `decide` on the leg's registered
    params: `level_pp[panel]` shifts every file's rate on a panel, `arm_pp[arm][panel]` an arm's. The deal is the
    lane's (stream u against stream u + 1, each pair twice, the same streams on every panel)."""
    from main import heldout_panels as HP

    spec = spec_of(leg)
    par = dict(spec["decision"]["params"], bootstrap={"draws": 200, "seed": 1})
    grp = spec["anchor"]["kakuna"]
    lo, _, hi = grp["unit_seeds"].partition("-")
    units = int(hi) - int(lo) + 1
    arms = {}
    for lab in grp["models"]:
        arms.setdefault(spec["models"][lab]["arm"], []).append(lab)
    streams = rng.integers(0, 72, (units + 1, 10))
    our, their = np.repeat(streams[:-1].reshape(-1), 2), np.repeat(streams[1:].reshape(-1), 2)
    teams, cells = {}, {lab: {} for lab in grp["models"]}
    for panel in grp["teamsets"]:
        teams[panel] = sorted(Path(lab).stem for lab, _t in HP.panel_team_texts(panel))
        pilot, face = rng.normal(0, 0.08, 72), rng.normal(0, 0.06, 72)
        for arm, labs in arms.items():
            for lab in labs:
                p = np.clip(0.5 + (level_pp.get(panel, 0.0) + arm_pp.get(arm, {}).get(panel, 0.0)) / 100.0
                            + pilot[our] + face[their], 0.02, 0.98)
                wins = (rng.random(len(our)) < p).astype(int)
                agg = {}
                for o, t, w in zip(our.tolist(), their.tolist(), wins.tolist()):
                    c = agg.setdefault((o, t), [0, 0])
                    c[0] += 1
                    c[1] += w
                rows = sorted([o, t, c[0], c[1], 0, 0] for (o, t), c in agg.items())
                cells[lab][panel] = {"n": len(our), "wins": int(wins.sum()), "ties": 0, "caps": 0, "units": units,
                                     "planned": units, "skipped": 0, "rows": rows}
    doc = {"schema": kr.SCHEMA, "group": "kakuna", "arms": arms, "missing": False, "inconclusive": [], "unplayed": 0,
           "seeds": {lab: spec["models"][lab]["seed"] for lab in grp["models"]}, "engine": "SYNTHETIC",
           "regime_id": "synthetic", "teamsets": list(grp["teamsets"]), "teams": teams, "cells": cells, "design": {}}
    dec = kr.decide(doc, par)
    return {"rule": "b1_kakuna", "read": spec["read"], "spec_sha256": SPECS[leg][1], "inputs": doc, "decision": dec,
            "completeness": {"class": "COMPLETE"}, "cells_inconclusive": [], "verdict": dec["decision"]["verdict"],
            "regimes": {"anchor": {"kakuna": "synthetic"}},
            "models": {lab: {"sha256": spec["models"][lab]["ref"]["sha256"]} for lab in grp["models"]}}


def stage_invariants(say=None):
    """The two stages' registered order, on synthetic records: nothing of leg ii-b moves the GO line; stage 2
    reproduces stage 1 or refuses; stage 2 refuses after a stage 1 that said "not played". Returns the play case
    (records and stage 1) and the not-played case."""
    say = say or (lambda *_a: None)

    def recs(seed, gap, lever):
        rng = np.random.default_rng(seed)
        return (synthetic_record("gap", rng, {WIDE: -gap}, {}),
                synthetic_record("lever", rng, {WIDE: -gap}, {"proc": {WIDE: lever}}))

    def refused(*a):
        try:
            stage2(*a)
        except Refusal as exc:
            return str(exc)
        raise AssertionError("stage 2 did not refuse")
    gap, lever = recs(POWER_SEED + 11, 5.0, 3.0)
    s1 = stage1(gap, lever)
    on_file = _plain(s1)
    assert s1["leg_iib"]["play"] is True and s1["go_rule"]["class"] in (GO, NO_GO)
    # (a) leg ii-b records of ANY content: planted otherwise, VOID, on other bytes, on another engine
    rng = np.random.default_rng(POWER_SEED + 12)
    variants = {"a lever effect of +3 pp on nonwide72 too": synthetic_record("lever_nonwide", rng, {}, {"proc": {NONWIDE: 3.0}}),
                "a lever effect of -20 pp on nonwide72": synthetic_record("lever_nonwide", rng, {}, {"proc": {NONWIDE: -20.0}}),
                "every file 30 pp up on nonwide72": synthetic_record("lever_nonwide", rng, {NONWIDE: 30.0}, {})}
    variants["a record with cells_inconclusive"] = dict(variants["a lever effect of +3 pp on nonwide72 too"],
                                                        cells_inconclusive=["x"])
    variants["a record of another rule"] = {"rule": "x"}
    other = json.loads(json.dumps(variants["a lever effect of +3 pp on nonwide72 too"]))
    other["inputs"]["engine"] = "ANOTHER"
    variants["a record on another engine"] = other
    for what, rec in variants.items():
        v2 = stage2(gap, lever, rec, on_file)
        assert v2["go_rule"] == on_file["go_rule"] and v2["stage1"] == on_file, what
        assert bool(v2["leg_iib"]["void"]) == (not v2["leg_iib"]["statistics"]), what
        say(f"  leg ii-b = {what}: the GO line is stage 1's ({v2['go_rule']['class']}); leg ii-b "
            + ("VOID, no number of it reported" if v2["leg_iib"]["void"] else
               f"D_fork_nonwide {v2['leg_iib']['statistics']['D_fork_nonwide']['psi_pp']:+.2f} pp"))
    good = variants["a lever effect of +3 pp on nonwide72 too"]
    # (b) stage 2 refuses changed stage-1 inputs: other records, or an edited stage-1 file
    gap2, lever2 = recs(POWER_SEED + 13, 5.0, 3.0)
    say("  " + refused(gap2, lever, good, on_file))
    say("  " + refused(gap, lever2, good, on_file))
    edited = json.loads(json.dumps(on_file))
    edited["go_rule"]["class"] = GO if on_file["go_rule"]["class"] == NO_GO else NO_GO
    say("  " + refused(gap, lever, good, edited))
    say("  " + refused(gap, lever, good, {"stage": 2}))
    # (c) stage 2 refuses after a stage 1 that said "not played": D_fork below the bar, at the bar, or leg ii VOID
    gap0, lever0 = recs(POWER_SEED + 11, 0.0, 0.0)
    s0 = stage1(gap0, lever0)
    assert s0["leg_iib"]["play"] is False and s0["leg_iib"]["words"] == NOT_PLAYED_WORDS
    say("  " + refused(gap0, lever0, good, _plain(s0)))
    sv = stage1(gap, dict(lever, cells_inconclusive=["x"]))
    assert sv["go_rule"]["class"] == VOID and sv["leg_iib"]["play"] is False and "D_fork" not in sv["statistics"]
    say("  " + refused(gap, dict(lever, cells_inconclusive=["x"]), good, _plain(sv)))
    # a VOID leg i leaves leg ii's own numbers and the leg ii-b decision standing; the GO line is VOID
    sg = stage1(dict(gap, cells_inconclusive=["x"]), lever)
    assert sg["go_rule"]["class"] == VOID and sg["leg_iib"] == s1["leg_iib"] and "G" not in sg["statistics"]
    assert sg["statistics"]["D_fork"] == s1["statistics"]["D_fork"]
    # the condition is the GO rule's own comparison: at the bar, or within 0.005 pp of it, leg ii-b is not played
    assert leg_pass(Fraction("1.005"), D_BAR_PP) == (False, True) and leg_pass(Fraction("1.0051"), D_BAR_PP) == (True, False)
    return gap, lever, good, s1, gap0, lever0, s0


def rehearse():
    print("REHEARSAL ON SYNTHETIC RECORDS: no game, no state, no file of the read. Each record is built with planted "
          "truths and decided by the rule's own `decide` on the leg's registered params (its REPORTED bootstrap cut to "
          "200 draws), then given to the two stages as real records would be.")
    print("\nThe two stages' order (each line an assertion that held):")
    gap, lever, nonwide, s1, gap0, lever0, s0 = stage_invariants(print)
    print("\n=== planted: the finals lose 5 pp on wide72; proc +3 pp over c0 on both panels: STAGE 1, then STAGE 2 ===")
    show(stage2(gap, lever, nonwide, _plain(s1)))
    g, d = s1["statistics"]["G"], s1["statistics"]["D_fork"]
    assert abs(g["psi_pp"] - 5.0) < 4 * g["se_pp"] and abs(d["psi_pp"] - 3.0) < 4 * d["se_pp"]
    print("\n=== planted: no wide gap and no lever effect: STAGE 1 (leg ii-b is not played; there is no stage 2) ===")
    show(s0)
    g, d = s0["statistics"]["G"], s0["statistics"]["D_fork"]
    assert abs(g["psi_pp"]) < 4 * g["se_pp"] and abs(d["psi_pp"]) < 4 * d["se_pp"]
    # a tampered record is VOID: other bytes, a missing unit, the wrong spec
    for what, edit in (("one file played on other bytes", lambda r: r["models"].update(pstar={"sha256": "0" * 64})),
                       ("not COMPLETE", lambda r: r.update(completeness={"class": "INCOMPLETE_BY_STOP"})),
                       ("another spec", lambda r: r.update(spec_sha256="0" * 64))):
        bad = json.loads(json.dumps(gap))
        edit(bad)
        v = stage1(bad, lever)
        assert v["go_rule"]["class"] == VOID, what
        print(f"\nVOID as registered ({what}): {v['void'][0]}")
    # the command line, on files: a stage is written once; stage 2 needs stage 1's file; the exit codes
    import contextlib
    import io
    import tempfile

    def cli(*argv):
        with contextlib.redirect_stdout(io.StringIO()), contextlib.redirect_stderr(io.StringIO()) as err:
            return main(["verdict", *argv]), err.getvalue().strip()
    with tempfile.TemporaryDirectory(prefix="wide_rehearse_") as d:
        f = {k: str(Path(d) / f"{k}.json") for k in ("gap", "lever", "nonwide", "s1", "s2", "gap0", "lever0", "s0")}
        for k, rec in (("gap", gap), ("lever", lever), ("nonwide", nonwide), ("gap0", gap0), ("lever0", lever0)):
            Path(f[k]).write_text(json.dumps(rec))
        assert cli("--gap", f["gap"], "--lever", f["lever"], "--lever-nonwide", f["nonwide"], "--out", f["s1"])[0] == 2
        assert cli("--gap", f["gap"], "--lever", f["lever"])[0] == 2
        assert cli("--gap", f["gap"], "--lever", f["lever"], "--out", f["s1"]) == (0, "")
        assert json.loads(Path(f["s1"]).read_text()) == _plain(s1)
        code, why = cli("--gap", f["gap"], "--lever", f["lever"], "--out", f["s1"])
        assert code == 2 and "read once" in why
        a2 = ("--gap", f["gap"], "--lever", f["lever"], "--lever-nonwide", f["nonwide"], "--stage1", f["s1"])
        assert cli(*a2, "--out", f["s2"]) == (0, "")
        assert json.loads(Path(f["s2"]).read_text())["go_rule"] == _plain(s1)["go_rule"]
        assert cli(*a2, "--out", f["s2"])[0] == 2
        assert cli("--gap", f["gap0"], "--lever", f["lever0"], "--out", f["s0"])[0] == 0
        assert json.loads(Path(f["s0"]).read_text()) == _plain(s0)
        code, why = cli("--gap", f["gap0"], "--lever", f["lever0"], "--lever-nonwide", f["nonwide"], "--stage1",
                        f["s0"], "--out", f["s2"] + ".x")
        assert code == 2 and NOT_PLAYED_WORDS in why and not Path(f["s2"] + ".x").exists()
    print("\nthe command line, on files in a temporary directory: stage 1 writes its verdict once (exit 0) and refuses "
          "to write it again (exit 2); leg ii-b's record without the stage-1 file is refused (exit 2); stage 2 "
          "reproduces stage 1 and writes once (exit 0); stage 2 after a stage 1 that said not-played is refused "
          "(exit 2) and writes nothing")


# ------------------------------------------------------------------------------------------------ selfcheck
def selfcheck():
    # 1. Z1's committed verdict from Z1's committed record: a statistic with panel weights of both signs (G's shape)
    rec = json.loads(Z1_RECORD.read_text())
    ver = json.loads(Z1_VERDICT.read_text())["statistics"]
    doc = rec["inputs"]
    data, arms = kr._data(doc), doc["arms"]
    n = 0
    for name, want in ver.items():
        b = block(data, arms, want["coef"], want["panel_weights"], want["level"])
        for k in ("psi_pp", "lo_pp", "hi_pp"):
            assert abs(b[k] - want[k]) < 1e-9, (name, k, b[k], want[k])
        if want["two_way"]:
            for k in ("lo_pp", "hi_pp"):
                assert abs(b["two_way"][k] - want["two_way"][k]) < 1e-9, (name, k)
        n += 1
    print(f"selfcheck 1: {n} statistics of Z1's committed verdict.json reproduced from Z1's committed record (the "
          f"point, the files-fixed interval and the two-way interval; `premium_nom` has G's shape) to 1e-9")
    # 2. the rule's own decision of two committed records: psi and the two-way interval of every contrast
    m = 0
    for path in (X76_RECORD, Z3A_RECORD):
        r = json.loads(path.read_text())
        d, a = kr._data(r["inputs"]), r["inputs"]["arms"]
        for name, c in r["decision"]["contrasts"].items():
            b = block(d, a, c["arms"], {p: 1.0 / len(c["panels"]) for p in c["panels"]}, float(r["decision"]["level"]))
            for got, want in ((b["psi_pp"], c["psi_pp"]), (b["two_way"]["lo_pp"], c["lo_pp"]),
                              (b["two_way"]["hi_pp"], c["hi_pp"])):
                assert abs(got - want) < 1e-9, (path.name, name, got, want)
            for s in kr.SCHEMES:
                assert abs(b["files_fixed"][s]["se_pp"] ** 2 - c["schemes"][s]["v_t_pp2"]) < 1e-9, (name, s)
            m += 1
    print(f"selfcheck 2: {m} contrasts of X76's and Z3a's committed records reproduced (psi, the two-way interval, the "
          f"files-fixed variance = the record's v_t_pp2 in both schemes) to 1e-9; Z3a's `breadth_narrow_F` is "
          f"D_scratch's six files on forum72")
    # 3. the masked estimator equals the rule's on an unmasked statistic, and a mask that keeps everything changes nothing
    files = arms["nom"]
    for pw in ({"forum72": 1.0, "heldout72_hpfix": -1.0}, {"p72": 1.0}):
        ff = block(data, arms, {"nom": 1.0}, pw)
        gg = general(data, [(w, files, (p,), None) for p, w in pw.items()])
        hh = general(data, [(w, files, (p,), lambda _p, our, _their: our >= 0) for p, w in pw.items()])
        for x in (gg, hh):
            for k in ("psi_pp", "lo_pp", "hi_pp"):
                assert abs(ff[k] - x[k]) < 1e-9, (pw, k, ff[k], x[k])
    names = doc["teams"]["forum72"]
    first = np.arange(len(names)) < len(names) // 2
    part = general(data, [(1.0, files, ("forum72",), lambda _p, our, _t: first[our])])
    rows = [data[lab]["forum72"] for lab in files]
    by_hand = 100 * sum(float(r[3][first[r[0]]].sum() / r[2][first[r[0]]].sum()) for r in rows) / 3
    assert abs(part["psi_pp"] - by_hand) < 1e-9 and part["lo_pp"] < by_hand < part["hi_pp"]
    print("selfcheck 3: the masked estimator (`general`) equals the rule's files-fixed interval where no mask is "
          "needed, and a masked rate is the plain wins / games of the kept rows")
    # 4. the GO rule at, inside and outside EPS_PP of both thresholds, by exact fractions
    assert leg_pass(Fraction(3), "3") == (False, True) and leg_pass(Fraction("3.005"), "3") == (False, True)
    assert leg_pass(Fraction("3.0051"), "3") == (True, False) and leg_pass(Fraction("2.9949"), "3") == (False, False)
    assert go_rule(Fraction("3.0051"), Fraction("1.0051"))["class"] == GO
    assert go_rule(Fraction("3.0051"), Fraction("1.005"))["class"] == NO_GO
    assert go_rule(Fraction("3.005"), Fraction(9))["class"] == NO_GO and go_rule(Fraction(9), Fraction("0.99"))["class"] == NO_GO
    assert go_rule(Fraction(2), Fraction(0))["words"].endswith(NO_GO_WORDS)
    cells = {"a": {"x": {"wins": 60, "n": 100}, "y": {"wins": 50, "n": 100}}}
    assert exact_pp(cells, [("a", "x")], [("a", "y")]) == Fraction(10)
    print("selfcheck 4: the GO rule passes a leg only above its threshold by more than 0.005 pp (3.0051 and 1.0051 "
          "pass; 3.005, 3 and 2.9949 do not), and the NO-GO line carries the registered words")
    # 5. a record that is not this read's is VOID, for every leg; the spec files hash to the registered
    for leg in SPECS:
        assert hashlib.sha256((HERE / SPECS[leg][0]).read_bytes()).hexdigest() == SPECS[leg][1], leg
        assert len(void_reasons(rec, leg)) >= 2 and void_reasons({"rule": "x"}, leg), leg
    for a, b in ((rec, rec), ({"rule": "x"}, {"rule": "x"})):
        v = stage1(a, b)
        assert v["go_rule"]["class"] == VOID and len(v["void"]) >= 4 and v["leg_iib"]["play"] is False, v["void"]
        assert not v["statistics"]
    print("selfcheck 5: each of the three spec files hashes to its registered sha256; Z1's record and a record of "
          "another rule are VOID for every leg (no GO line, no number, leg ii-b not played)")
    # 6. the registered kind of every wide72 team is what the module says today
    from main import heldout_panels as HP
    from main import wide_teams as WT

    kind = kinds_of_wide72()
    got = {Path(lab).stem: WT.classify(text).kind for lab, text in HP.panel_team_texts(WIDE)}
    assert got == kind and sorted(kind.values()).count("a") == 24 == sorted(kind.values()).count("b")
    assert all(not WT.classify(text).is_wide for _lab, text in HP.panel_team_texts(NONWIDE))
    print("selfcheck 6: wide72's 72 teams classify today as its manifest registers them (24 of each kind) and no "
          "nonwide72 team is wide")
    # 7. the two stages (synthetic records through the rule's own `decide`)
    stage_invariants()
    print("selfcheck 7: no leg ii-b record (planted otherwise, VOID, of another rule, on another engine) moves the GO "
          "line or any stage-1 number; stage 2 refuses records that do not reproduce the stage-1 verdict on file, an "
          "edited stage-1 file, and any stage 1 that said leg ii-b is not played (D_fork not passing, or leg ii VOID); "
          "a VOID leg i leaves leg ii's numbers and the leg ii-b decision standing")


def run_verdict(argv):
    """`verdict`: stage 1 (legs i and ii) or, with --lever-nonwide and --stage1, stage 2. A stage is read once."""
    def arg(flag):
        return Path(argv[argv.index(flag) + 1]).expanduser() if flag in argv else None
    paths = {k: arg(k) for k in ("--gap", "--lever", "--lever-nonwide", "--stage1", "--out")}
    if not (paths["--gap"] and paths["--lever"] and paths["--out"]):
        raise Refusal("verdict needs --gap, --lever and --out (the stage's verdict is written once and kept)")
    if (paths["--lever-nonwide"] is None) != (paths["--stage1"] is None):
        raise Refusal("leg ii-b's record is read only at STAGE 2, with the stage-1 verdict on file: give both "
                      "--lever-nonwide and --stage1, or neither")
    if paths["--out"].exists():
        raise Refusal(f"{paths['--out']} exists: a stage is read once, and its verdict is never recomputed over")
    gap, lever = (json.loads(paths[k].read_text()) for k in ("--gap", "--lever"))
    if paths["--stage1"] is None:
        v = stage1(gap, lever)
    else:
        v = stage2(gap, lever, json.loads(paths["--lever-nonwide"].read_text()),
                   json.loads(paths["--stage1"].read_text()))
    show(v)
    paths["--out"].write_text(json.dumps(v, indent=1) + "\n")
    return 3 if v["go_rule"]["class"] == VOID else 0


def main(argv):
    if argv and argv[0] == "verdict":
        try:
            return run_verdict(argv[1:])
        except Refusal as exc:
            print(f"REFUSED: {exc}", file=sys.stderr)
            return 2
    if argv == ["selfcheck"]:
        selfcheck()
        return 0
    if argv == ["banked"]:
        banked()
        return 0
    if argv == ["power"]:
        power()
        return 0
    if argv == ["rehearse"]:
        rehearse()
        return 0
    print(__doc__)
    return 2


if __name__ == "__main__":
    sys.exit(main(sys.argv[1:]))
