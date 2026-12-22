"""COOL: the frozen rules of the registration (PREREG §6, §7, §9). A record, never a tool: nothing imports it.

The rule is H1 OPP-T's (``../h1_opp_t_2026-12-21/h1_rule.py``, itself G3 SIXES') with the lever arm renamed ``opt`` ->
``cool`` and no change to any statistic, bar or class, plus ONE check: every leg report handed to ``gate`` (the pool
report too) names the registered schedule seed 2 (:data:`SCHEDULE_SEED`). The lever is the learning-rate cool-down:
the three ``cool`` forks train X74's nominated finals (460M) + 20M with the learning rate decayed to 1e-6; the
control is X76's banked round-1 finals (the same parents + 20M).

    python cool_rule.py selfcheck                       # the arithmetic on hand-built cases; exit 0 = all pass
    python cool_rule.py noise                           # what G1's banked U cross measures (game noise, fork spread)
    python cool_rule.py power [--reps N]                # the gate's operating characteristics
    python cool_rule.py kakuna-power                    # the Kakuna read's reach, on X76's committed record (thinned)
    python cool_rule.py gate --legs F.json H.json P.json [--pool POOL.json] --out gate.json
    python cool_rule.py verdict --gate gate.json [--record record.json] --out verdict.json

Run from a checkout with ``PYTHONPATH=<checkout>/src`` (``kakuna-power`` and nothing else imports the read rule's own
``main.b1.kakuna_rule``); ``selfcheck``, ``noise``, ``power``, ``gate`` and ``verdict`` are stdlib + numpy.

THE GATE (PREREG §6). The three unfamiliar-panel legs of G1's fixed-reference cross, played for six rows (three
control files ``ctl_s738N`` = X76's round-1 finals, three lever forks ``cool_s738N``) against G1's seven references.
H[f] = the unweighted mean of file f's 21 cells (7 references x 3 panels), in pp (a cell = wins + half the draws over
its 1,000 games, from the row's side). d_N = H[cool_s738N] - H[ctl_s738N] (the pair shares its parent and its training
seed); D = the mean of the three d_N.

    V      = max(s2 / 3, V_FLOOR)        s2 = the sample variance of the three d_N (2 df)
    V_FLOOR = 2 * SIGMA_F**2 / 3 + V_GAME   SIGMA_F = 0.5 pp of fork luck a fork (X73's planning figure, above every
                                         banked spread: `noise`); V_GAME = the six files' own game-noise variance of H,
                                         from each cell's five-way pair counts, summed / 9
    interval = D -+ z(0.95) * sqrt(V)    (90 %, the normal multiplier on the floored variance: X73's interval)

    AHEAD          iff  lo > 0     -> the Kakuna read is played
    BEHIND         iff  hi < 0     -> no Kakuna game
    NOT-SEPARATED  otherwise       -> no Kakuna game
    INCONCLUSIVE   a leg missing, not read, not the registered leg / rows / references / pin, not played on the
                   registered schedule seed 2, or two legs under one regime: no statistic, no class, no Kakuna game
An end within EPS (0.005 pp) of 0 is AT-BOUNDARY and yields NOT-SEPARATED (root rule 8). The label SAMPLE-WIDER
(s2 / 3 > V_FLOOR) says which variance ran. REPORTED, never deciding: the Student-t interval on 2 df, the
pair-redraw bootstrap (files fixed), D on each panel, the pool leg's D, and D converted by G1's slope.

THE VERDICT (PREREG §9) reads the gate's class and, only on AHEAD, the ``main.reads`` record of rule ``b1_kakuna``
(its contrasts ``cool_U``, ``cool_home`` and its net ``cool_net`` = cool_home + cool_U, the owner's r = 1).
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
MEAS = HERE.parent
G1 = MEAS / "g1_refcal_2026-12-19"
X76_RECORD = MEAS / "x76_swap_dose_2026-12-12" / "record" / "kakuna_read.json"
SPEC = HERE / "read_spec_kakuna.json"
FILES = HERE / "files.json"

U = ("forum72", "heldout72_hpfix", "p72")
SEEDS = (7381, 7382, 7383)
ROWS = tuple(f"ctl_s{s}" for s in SEEDS) + tuple(f"cool_s{s}" for s in SEEDS)
REPORT_SCHEMA = "cool_leg_v1"
PLAY_PIN = "15136b61634b667bb9da5ccc6647ff9265238829"
PAIRS = 500
#: the cross's schedule seed, both arms (``main.refcal.spec``'s ``cool`` entry): the control files met these
#: references on seed 0 (G3) and are registered on seed 1 (H1 OPP-T), so a leg on either would replay those games
SCHEDULE_SEED = 2
LEVELS = (0.0, 0.25, 0.5, 0.75, 1.0)          # a mirrored pair's score, ascending, from the row's side
SIGMA_F = 0.5                                  # pp of fork luck a fork (the floor's planning figure)
Z90 = NormalDist().inv_cdf(0.95)
T90_2DF = 2.919985580355516                    # Student-t, 0.95 quantile, 2 df
EPS = 0.005                                    # pp: an end this close to 0 is AT-BOUNDARY
BOOT = {"draws": 10000, "seed": 20261222}
#: G1's slope, Kakuna pp per in-house pp on U, with its 90 % interval (g1_refcal_2026-12-19/record/verdict.json)
B_S = {"point": 0.545345210008485, "lo": 0.2933540171386449, "hi": 0.7242984357982483}
AHEAD, BEHIND, NOT_SEP, INCONCLUSIVE = "AHEAD", "BEHIND", "NOT-SEPARATED", "INCONCLUSIVE"
READ_NAME = "cool_kakuna_2026-12-22"


# ------------------------------------------------------------------------------------------------- the arithmetic
def cell_mean_var(counts):
    """A cell's score (proportion) and the variance of that score, from its five-way pair counts."""
    n = sum(counts)
    m = math.fsum(lv * c for lv, c in zip(LEVELS, counts)) / n
    v = math.fsum(c * (lv - m) ** 2 for lv, c in zip(LEVELS, counts)) / (n - 1) / n
    return m, v


def file_stats(pair_counts_by_leg):
    """``[leg][7 cells][5 counts]`` of ONE row -> (H in pp, the game-noise variance of H in pp^2)."""
    ms, vs = [], []
    for leg in pair_counts_by_leg:
        for counts in leg:
            m, v = cell_mean_var(counts)
            ms.append(100.0 * m)
            vs.append(1e4 * v)
    return math.fsum(ms) / len(ms), math.fsum(vs) / len(ms) ** 2


def classify(lo, hi):
    near = abs(lo) < EPS or abs(hi) < EPS
    if not near and lo > 0:
        return AHEAD, near
    if not near and hi < 0:
        return BEHIND, near
    return NOT_SEP, near


def gate_stat(h, vg):
    """``h`` / ``vg``: {row id: H in pp} / {row id: game-noise variance of H}. The registered statistic."""
    d = [h[f"cool_s{s}"] - h[f"ctl_s{s}"] for s in SEEDS]
    big_d = math.fsum(d) / 3
    s2 = math.fsum((x - big_d) ** 2 for x in d) / 2
    v_game = math.fsum(vg[r] for r in ROWS) / 9
    v_floor = 2 * SIGMA_F ** 2 / 3 + v_game
    v = max(s2 / 3, v_floor)
    half = Z90 * math.sqrt(v)
    cls, near = classify(big_d - half, big_d + half)
    t_half = T90_2DF * math.sqrt(s2 / 3)
    return {"d_pp": dict(zip((f"s{s}" for s in SEEDS), d)), "D_pp": big_d, "s2_pp2": s2, "v_game_pp2": v_game,
            "v_floor_pp2": v_floor, "v_pp2": v, "se_pp": math.sqrt(v), "lo_pp": big_d - half, "hi_pp": big_d + half,
            "half_width_pp": half, "level": 0.9, "class": cls, "at_boundary": near,
            "labels": ["SAMPLE-WIDER"] if s2 / 3 > v_floor else [],
            "reported": {"student_t_2df": {"lo_pp": big_d - t_half, "hi_pp": big_d + t_half},
                         "game_noise_only_half_width_pp": Z90 * math.sqrt(v_game)}}


def boot_interval(counts_by_row, draws, seed):
    """REPORTED: the files-fixed 90 % percentile interval of D, each cell's 500 pairs redrawn from its own counts."""
    rng = np.random.default_rng(seed)
    lv = np.array(LEVELS)
    hs = {}
    for r in ROWS:
        cells = np.array([c for leg in counts_by_row[r] for c in leg], dtype=float)       # 21 x 5
        n = cells.sum(axis=1).astype(int)
        sims = np.stack([rng.multinomial(n[i], cells[i] / n[i], size=draws) @ lv / n[i] for i in range(len(n))])
        hs[r] = 100.0 * sims.mean(axis=0)
    dd = sum(hs[f"cool_s{s}"] - hs[f"ctl_s{s}"] for s in SEEDS) / 3
    return {"lo_pp": float(np.quantile(dd, 0.05)), "hi_pp": float(np.quantile(dd, 0.95)), "draws": draws, "seed": seed}


# ---------------------------------------------------------------------------------------------------- the gate
def _registered():
    """(row sha256 by id, reference ids, reference sha256) from the committed manifests; refuses an incomplete one."""
    doc = json.loads(FILES.read_text())
    rows = {e["id"]: e["sha256"] for e in doc["calibrated"]}
    if tuple(rows) != ROWS:
        raise SystemExit(f"{FILES}: rows {list(rows)} are not the registered six {list(ROWS)} (the files amendment adds the "
                         f"three forks before any game)")
    g1 = json.loads((G1 / "files.json").read_text())
    refs = [(e["id"], e["sha256"]) for e in g1["references"]]
    if [(e["id"], e["sha256"]) for e in doc["references"]] != refs:
        raise SystemExit(f"{FILES}: its references are not G1's seven, in order")
    return rows, [i for i, _ in refs], [s for _, s in refs]


def leg_problems(rep, leg, rows, ref_ids, ref_shas, pool=False):
    want = {"schema": REPORT_SCHEMA, "leg": leg, "panel": None if pool else leg, "read": True, "rehearsal": False,
            "pairs": PAIRS, "play_pin": PLAY_PIN, "row_ids": list(ROWS), "row_sha256": [rows[r] for r in ROWS],
            "col_ids": ref_ids, "col_sha256": ref_shas}
    probs = [f"{leg}: {k} is {rep.get(k)!r}, not {v!r}" for k, v in want.items() if rep.get(k) != v]
    seed = rep.get("schedule_seed")
    if type(seed) is not int or seed != SCHEDULE_SEED:
        probs.append(f"{leg}: the leg was not played on the registered schedule seed {SCHEDULE_SEED} (its report "
                     f"names {seed!r})")
    if rep.get("inconclusive"):
        probs.append(f"{leg}: the leg lists inconclusive reasons")
    if len(rep.get("regime_ids") or []) != 1:
        probs.append(f"{leg}: {len(rep.get('regime_ids') or [])} regimes, not one")
    pc = rep.get("pair_counts")
    if not (isinstance(pc, list) and len(pc) == 6 and all(len(r) == 7 and all(sum(c) == PAIRS for c in r) for r in pc)):
        probs.append(f"{leg}: pair_counts is not 6 x 7 cells of exactly {PAIRS} pairs")
    return probs


def gate(leg_paths, pool_path=None):
    rows, ref_ids, ref_shas = _registered()
    reps = [json.loads(Path(p).read_text()) for p in leg_paths]
    probs = []
    if sorted(str(r.get("leg")) for r in reps) != sorted(U):
        probs.append(f"the legs are {[r.get('leg') for r in reps]}, not one each of {list(U)}")
    else:
        reps.sort(key=lambda r: U.index(r["leg"]))
        for r in reps:
            probs += leg_problems(r, r["leg"], rows, ref_ids, ref_shas)
        regs = [x for r in reps for x in (r.get("regime_ids") or [])]
        if len(set(regs)) != len(regs):
            probs.append(f"two legs share a regime id: {regs}")
        venues = sorted({(v.get("device"), v.get("backend")) for r in reps for v in (r.get("played_on") or [])})
        if len(venues) != 1:
            probs.append(f"the legs were played on {venues}, not one venue")
    out = {"schema": "cool_gate_v1", "prereg": "designs/research_state/measurements/cool_2026-12-22/PREREG.md",
           "rows": list(ROWS), "references": ref_ids, "legs": list(U), "inconclusive": probs}
    if probs:
        return dict(out, **{"class": INCONCLUSIVE, "next": "NO-KAKUNA-GAME"})
    counts = {r: [rep["pair_counts"][i] for rep in reps] for i, r in enumerate(ROWS)}
    h, vg = {}, {}
    for r in ROWS:
        h[r], vg[r] = file_stats(counts[r])
    st = gate_stat(h, vg)
    st["reported"]["pair_redraw_bootstrap"] = boot_interval(counts, BOOT["draws"], BOOT["seed"])
    st["reported"]["per_panel_D_pp"] = {}
    for k, leg in enumerate(U):
        hp = {r: file_stats([counts[r][k]])[0] for r in ROWS}
        st["reported"]["per_panel_D_pp"][leg] = math.fsum(hp[f"cool_s{s}"] - hp[f"ctl_s{s}"] for s in SEEDS) / 3
    st["reported"]["converted_by_b_S_kakuna_pp"] = {
        "point": B_S["point"] * st["D_pp"],
        "range_of_interval_products": sorted(b * d for b in (B_S["lo"], B_S["hi"]) for d in (st["lo_pp"], st["hi_pp"]))[::3],
        "note": "D times G1's slope b_S: a description of what the gate predicts for cool_U, never a class"}
    if pool_path:
        prep = json.loads(Path(pool_path).read_text())
        pp = leg_problems(prep, "pool", rows, ref_ids, ref_shas, pool=True)
        if pp:
            st["reported"]["pool"] = {"not_read": pp}
        else:
            hp, vp = {}, {}
            for i, r in enumerate(ROWS):
                hp[r], vp[r] = file_stats([prep["pair_counts"][i]])
            ps = gate_stat(hp, vp)
            st["reported"]["pool"] = {k: ps[k] for k in ("d_pp", "D_pp", "lo_pp", "hi_pp", "s2_pp2", "labels")}
            st["reported"]["pool"]["note"] = ("the same statistic on pool teams (7 cells a file): the in-house price "
                                              "on familiar teams; REPORTED, with the gate's class words unused")
    return dict(out, H_pp=h, game_noise_var_pp2=vg, **st,
                next="PLAY-KAKUNA" if st["class"] == AHEAD else "NO-KAKUNA-GAME")


# -------------------------------------------------------------------------------------------------- the verdict
def void_reasons(rec):
    why = []
    if rec.get("rule") != "b1_kakuna":
        why.append(f"rule {rec.get('rule')!r}, not b1_kakuna")
    if rec.get("read") != READ_NAME:
        why.append(f"read {rec.get('read')!r}, not {READ_NAME}")
    sha = hashlib.sha256(SPEC.read_bytes()).hexdigest()
    if rec.get("spec_sha256") != sha:
        why.append(f"spec sha256 {rec.get('spec_sha256')}, not the registered {sha}")
    if (rec.get("completeness") or {}).get("class") != "COMPLETE":
        why.append(f"completeness {rec.get('completeness')!r}, not COMPLETE")
    if rec.get("void"):
        why.append(f"the record is void: {rec.get('void')}")
    if rec.get("cells_inconclusive"):
        why.append("cells_inconclusive is not empty")
    dec = (rec.get("decision") or {}).get("decision") or {}
    if dec.get("class") != "CLASSIFIED":
        why.append(f"the rule's decision is {dec.get('class')!r}, not CLASSIFIED: {dec.get('reasons')}")
    want = {e["id"]: e["sha256"] for e in json.loads(FILES.read_text())["calibrated"]}
    got = {k: (v or {}).get("sha256") for k, v in (rec.get("models") or {}).items()}
    if got != want:
        why.append(f"the record's files {got} are not the registered six {want}")
    return why


def verdict(gate_doc, rec=None):
    g = gate_doc["class"]
    out = {"schema": "cool_verdict_v1", "gate_class": g, "gate_D_pp": gate_doc.get("D_pp"),
           "gate_interval_pp": [gate_doc.get("lo_pp"), gate_doc.get("hi_pp")]}
    if g != AHEAD:
        label = {BEHIND: "NOT-AHEAD (BEHIND)", NOT_SEP: "NOT-AHEAD (NOT-SEPARATED)"}.get(g, "GATE-INCONCLUSIVE")
        if rec is not None:
            raise SystemExit("a Kakuna record was handed in but the gate is not AHEAD: no Kakuna game is registered")
        return dict(out, label=label, candidate=False, kakuna="NOT-PLAYED")
    if rec is None:
        return dict(out, label="AHEAD, KAKUNA NOT YET READ", candidate=None, kakuna="PENDING")
    why = void_reasons(rec)
    if why:
        return dict(out, label="VOID", candidate=None, kakuna="VOID", void=why)
    dec = rec["decision"]
    con, net = dec["contrasts"], dec["nets"]["cool_net"]
    pick = lambda c: {k: c[k] for k in ("psi_pp", "lo_pp", "hi_pp", "class", "at_boundary")}
    u, home = pick(con["cool_U"]), pick(con["cool_home"])
    ri = net["reported_interval"]
    ge = net["sign"] == ">= 0"
    if u["class"] == "NEGATIVE":
        label, cand = "NOT-A-CANDIDATE (U NEGATIVE)", False
    elif not ge:
        label, cand = "PRICE-TOO-HIGH", False
    else:
        label, cand = ("CANDIDATE (U POSITIVE)" if u["class"] == "POSITIVE" else "CANDIDATE (U NOT RESOLVED)"), True
    pred = sorted(b * d for b in (B_S["lo"], B_S["hi"]) for d in (gate_doc["lo_pp"], gate_doc["hi_pp"]))
    overlap = not (u["hi_pp"] < pred[0] or u["lo_pp"] > pred[-1])
    return dict(out, label=label, candidate=cand, kakuna="READ", cool_U=u, cool_home=home,
                cool_net={"sum_pp": net["sum_pp"], "sign": net["sign"], "at_boundary": net["at_boundary"],
                         "reported_interval_pp": [ri["lo_pp"], ri["hi_pp"]]},
                reported={k: pick(con[k]) for k in ("cool_F", "cool_H", "cool_P")},
                proxy_out_of_sample={"predicted_cool_U_pp": [pred[0], pred[-1]],
                                     "kakuna_cool_U_interval_pp": [u["lo_pp"], u["hi_pp"]],
                                     "label": "PROXY-NOT-CONTRADICTED" if overlap else "PROXY-CONTRADICTED",
                                     "note": "REPORTED; one-sided by construction (only an AHEAD gate is tested)"})


# ----------------------------------------------------------------------------- what G1's banked cross measures
def noise():
    legs = [json.loads((G1 / "record" / f"report_{leg}.json").read_text()) for leg in U]
    ids = legs[0]["row_ids"]
    h, vg = {}, {}
    for i, f in enumerate(ids):
        h[f], vg[f] = file_stats([rep["pair_counts"][i] for rep in legs])
    sd = sorted(math.sqrt(v) for v in vg.values())
    print(f"G1's banked U cross (47 files x 21 cells x 500 pairs): a file's game-noise SD of H is {sd[0]:.3f} to "
          f"{sd[-1]:.3f} pp (median {sd[len(sd) // 2]:.3f})")
    print(f"=> six files' V_GAME = 6 x {sd[len(sd) // 2] ** 2:.4f} / 9 = {6 * sd[len(sd) // 2] ** 2 / 9:.4f} pp^2; "
          f"game noise alone gives D a 90 % half-width of {Z90 * math.sqrt(6 * sd[len(sd) // 2] ** 2 / 9):.2f} pp")
    v_floor = 2 * SIGMA_F ** 2 / 3 + 6 * sd[len(sd) // 2] ** 2 / 9
    print(f"=> with the floor (SIGMA_F {SIGMA_F} pp a fork): V_FLOOR {v_floor:.4f} pp^2, SE {math.sqrt(v_floor):.3f}, "
          f"90 % half-width {Z90 * math.sqrt(v_floor):.2f} pp")
    print("\nfiles of one recipe and dose: the spread of H beyond game noise (sample variance minus the mean "
          "game-noise variance; negative = no spread seen)")
    for pref, what in (("c0_", "C0, eight forks of ONE parent at one recipe (the case of a COOL pair's two forks)"),
                       ("s300", "the swap's three lineages at 300M (forks of one parent, P*)"),
                       ("s440", "three LINEAGES at 440M"), ("s460", "three LINEAGES at 460M (the COOL parents)"),
                       ("s600", "three LINEAGES at 600M"), ("s620", "three LINEAGES at 620M")):
        g = [f for f in ids if f.startswith(pref)]
        hs = [h[f] for f in g]
        m = math.fsum(hs) / len(hs)
        s2 = math.fsum((x - m) ** 2 for x in hs) / (len(hs) - 1)
        ex = s2 - math.fsum(vg[f] for f in g) / len(g)
        print(f"  {what}: n {len(g)}, mean {m:.2f}, SD {math.sqrt(s2):.3f}, excess variance {ex:+.3f} pp^2 "
              f"(excess SD {math.sqrt(max(ex, 0)):.2f})")
    print(f"\nthe floor's {SIGMA_F} pp a fork (variance {SIGMA_F ** 2:.2f}) is at or above every figure above; a pair "
          f"shares its parent, so a lineage's own level cancels in d_N")


def power(reps):
    rng = np.random.default_rng(20261222)
    sg = 0.315                                    # a file's game-noise SD of H (`noise`)
    v_game = 6 * sg ** 2 / 9
    v_floor = 2 * SIGMA_F ** 2 / 3 + v_game
    effects = (0.0, 0.5, 1.0, 1.5, 2.0, 3.0)
    print(f"the gate's operating characteristics ({reps} reps a row, seed 20261222): d_N = effect + tau_N + e_N - f_N "
          f"+ game noise; sigma_tau = the lever-by-parent SD, sigma_F = a fork's luck SD (each side); game noise "
          f"{sg} pp a file; V_FLOOR {v_floor:.4f}")
    print("sigma_tau / sigma_F | median half-width | false AHEAD at 0 | coverage at 0 | P(AHEAD) at "
          + " / ".join(f"+{e}" for e in effects[1:]) + " | SAMPLE-WIDER at 0")
    for st, sf in ((0, 0), (0, 0.3), (0, 0.5), (0, 0.7), (0, 1.0), (0.5, 0.3), (0.5, 0.5), (1.0, 0.5)):
        row = []
        for eff in effects:
            d = (eff + rng.normal(0, st, (reps, 3)) if st else np.full((reps, 3), float(eff)))
            d = d + rng.normal(0, math.sqrt(2 * sf ** 2 + 2 * sg ** 2), (reps, 3))
            big_d = d.mean(axis=1)
            s2 = d.var(axis=1, ddof=1)
            half = Z90 * np.sqrt(np.maximum(s2 / 3, v_floor))
            row.append((float(np.median(half)), float((big_d - half > 0).mean()),
                        float(((big_d - half <= eff) & (eff <= big_d + half)).mean()), float((s2 / 3 > v_floor).mean())))
        print(f"  {st} / {sf}: {row[0][0]:.2f} | {row[0][1]:.3f} | {row[0][2]:.2f} | "
              + " / ".join(f"{r[1]:.2f}" for r in row[1:]) + f" | {row[0][3]:.2f}")
    print(f"\nin Kakuna pp at G1's slope b_S {B_S['point']:.3f} [{B_S['lo']:.3f}, {B_S['hi']:.3f}]: an in-house effect "
          f"of +1.0 / +1.5 / +2.0 pp is a Kakuna effect of about "
          + " / ".join(f"+{B_S['point'] * e:.2f}" for e in (1.0, 1.5, 2.0)) + " pp; a Kakuna effect on U of "
          f"+1.0 pp is an in-house effect of about +{1.0 / B_S['point']:.1f} pp "
          f"[+{1.0 / B_S['hi']:.1f}, +{1.0 / B_S['lo']:.1f}]")


def kakuna_power(thins=40):
    """The Kakuna read's reach before any game: X76's committed record (arms hi2 and lo2: three files against three
    files on the same deals, 1,200 games a file a panel, this pin) THINNED to 800 games a file a panel: per panel,
    each (our team, their team) row keeps a random 2/3 of its games, the same games for every file (they share
    deals), and each file's wins among the kept games are a hypergeometric draw. The rule's own two-way `contrast`
    at 0.90 on each thinning; the mean over `thins` thinnings."""
    from main.b1 import kakuna_rule as kr

    nd = NormalDist()
    rec = json.loads(X76_RECORD.read_text())
    doc = rec["inputs"]
    arms = {"cool": list(doc["arms"]["hi2"]), "ctl": list(doc["arms"]["lo2"])}
    labs = arms["cool"] + arms["ctl"]
    full = kr._data(doc)
    rng = np.random.default_rng(20261220)
    coef = {"cool": 1.0, "ctl": -1.0}
    shapes = {"cool_U (three unfamiliar panels)": {p: 1 / 3 for p in U},
              **{f"one panel as home72's PROXY ({p})": {p: 1.0} for p in U},
              **{f"the net's PROXY ({p} as home72 + the other two as U)": {p: 1.0, **{q: 0.5 for q in U if q != p}}
                 for p in U}}
    acc = {k: [] for k in shapes}
    full_stats = {k: kr.contrast(full, arms, coef, pw, 0.90) for k, pw in shapes.items()}
    for _ in range(thins):
        data = {lab: {} for lab in labs}
        for p in U:
            base = full[labs[0]][p]
            n = base[2].astype(int)
            for lab in labs:                       # the files share deals: the same (our, their) rows, the same games
                if not (np.array_equal(full[lab][p][0], base[0]) and np.array_equal(full[lab][p][2], base[2])):
                    raise SystemExit(f"{lab} / {p}: its deal rows are not the first file's")
            keep = rng.binomial(n, 2 / 3)
            for lab in labs:
                w = full[lab][p][3].astype(int)
                kept_w = rng.hypergeometric(w, n - w, keep)
                ok = keep > 0
                data[lab][p] = (full[lab][p][0][ok], full[lab][p][1][ok], keep[ok].astype(float), kept_w[ok].astype(float))
        for k, pw in shapes.items():
            st = kr.contrast(data, arms, coef, pw, 0.90)
            x = st["schemes"][st["deciding"]]
            acc[k].append((100 * math.sqrt(x["v"]), 100 * (st["hi"] - st["lo"]) / 2))
    print(f"the Kakuna read's reach BEFORE any game: X76's record (hi2 against lo2, the same deals), thinned to about "
          f"800 games a file a panel, {thins} thinnings at seed 20261220; the rule's own two-way interval at 0.90")
    for k in shapes:
        se = math.fsum(a for a, _ in acc[k]) / thins
        half = math.fsum(b for _, b in acc[k]) / thins
        f = full_stats[k]
        print(f"\n{k}: SE {se:.2f} pp, 90 % half-width {half:.2f} pp (at the record's full 1,200 games: "
              f"{100 * (f['hi'] - f['lo']) / 2:.2f} pp)")
        grid = (0, 1, 2, 3, 4, 5)
        print("  true value (pp)        : " + "  ".join(f"{t:5.1f}" for t in grid))
        print("  P(POSITIVE)            : " + "  ".join(f"{1 - nd.cdf((half - t) / se):5.2f}" for t in grid))
        if k.startswith("the net"):
            grid = (-4, -3, -2, -1, 0, 1, 2, 3, 4)
            print("  true net (pp)          : " + "  ".join(f"{t:5.1f}" for t in grid))
            print("  P(net sign >= 0)       : " + "  ".join(f"{1 - nd.cdf((0 - t) / se):5.2f}" for t in grid))


# ---------------------------------------------------------------------------------------------------- selfcheck
def selfcheck():
    ok = True

    def check(name, cond):
        nonlocal ok
        ok &= bool(cond)
        print(f"  {'PASS' if cond else 'FAIL'}  {name}")

    m, v = cell_mean_var([100, 0, 300, 0, 100])
    check("a cell's mean is wins plus half the draws over the games", abs(m - 0.5) < 1e-12)
    check("a cell's variance is its pair scores' sample variance over n", abs(v - (200 * 0.25 / 499) / 500) < 1e-15)
    vg = {r: 0.0992 for r in ROWS}

    def hh(d):
        return {**{f"ctl_s{s}": 50.0 for s in SEEDS}, **{f"cool_s{s}": 50.0 + x for s, x in zip(SEEDS, d)}}

    st = gate_stat(hh([1.5, 1.5, 1.5]), vg)
    floor = 2 * 0.25 / 3 + 6 * 0.0992 / 9
    check("V_FLOOR = 2 SIGMA_F^2 / 3 + the six files' game variance / 9", abs(st["v_floor_pp2"] - floor) < 1e-12)
    check("equal pairs: s2 = 0, the floor runs, no SAMPLE-WIDER", st["s2_pp2"] < 1e-20 and st["labels"] == [])
    check("D = +1.5 pp at the floor is AHEAD (half-width about 0.79)", st["class"] == AHEAD and 0.78 < st["half_width_pp"] < 0.80)
    check("D = +0.5 pp at the floor is NOT-SEPARATED", gate_stat(hh([0.5, 0.5, 0.5]), vg)["class"] == NOT_SEP)
    check("D = -1.5 pp at the floor is BEHIND", gate_stat(hh([-1.5, -1.5, -1.5]), vg)["class"] == BEHIND)
    st = gate_stat(hh([4.0, 0.0, -1.0]), vg)
    check("spread pairs: the sample variance runs and is labelled", st["labels"] == ["SAMPLE-WIDER"]
          and abs(st["v_pp2"] - st["s2_pp2"] / 3) < 1e-12 and abs(st["s2_pp2"] - 7.0) < 1e-12)
    check("D = +1.0 with pairs (4, 0, -1) is NOT-SEPARATED", st["class"] == NOT_SEP and abs(st["D_pp"] - 1.0) < 1e-12)
    half = Z90 * math.sqrt(floor)
    check("an end within 0.005 pp of 0 is AT-BOUNDARY and NOT-SEPARATED",
          gate_stat(hh([half + 0.004] * 3), vg)["class"] == NOT_SEP and gate_stat(hh([half + 0.004] * 3), vg)["at_boundary"])
    check("an end 0.006 pp above 0 is AHEAD", gate_stat(hh([half + 0.006] * 3), vg)["class"] == AHEAD)
    counts = {r: [[[100, 0, 300, 0, 100]] * 7] * 3 for r in ROWS}
    b = boot_interval(counts, 2000, 1)
    check("the pair-redraw bootstrap of identical files is centred on 0", b["lo_pp"] < 0 < b["hi_pp"]
          and 0.5 < (b["hi_pp"] - b["lo_pp"]) / 2 / (Z90 * math.sqrt(6 * file_stats(counts[ROWS[0]])[1] / 9)) < 1.5)
    g_ahead = {"class": AHEAD, "D_pp": 1.5, "lo_pp": 0.7, "hi_pp": 2.3}
    check("a gate that is not AHEAD plays no Kakuna game and is no candidate",
          verdict({"class": NOT_SEP})["kakuna"] == "NOT-PLAYED" and verdict({"class": BEHIND})["candidate"] is False
          and verdict({"class": INCONCLUSIVE})["label"] == "GATE-INCONCLUSIVE")
    check("AHEAD with no record is pending", verdict(g_ahead)["kakuna"] == "PENDING")

    def rec(u, home, u_cls, sign):
        c = lambda psi, cls: {"psi_pp": psi, "lo_pp": psi - 2, "hi_pp": psi + 2, "class": cls, "at_boundary": False}
        return {"decision": {"contrasts": {"cool_U": c(u, u_cls), "cool_home": c(home, "SPANS-ZERO"),
                                           **{k: c(0.0, "SPANS-ZERO") for k in ("cool_F", "cool_H", "cool_P")}},
                             "nets": {"cool_net": {"sum_pp": u + home, "sign": sign, "at_boundary": False,
                                                  "reported_interval": {"lo_pp": u + home - 3, "hi_pp": u + home + 3}}}}}

    global void_reasons
    keep, void_reasons = void_reasons, lambda r: []
    try:
        check("net >= 0 and U POSITIVE: CANDIDATE (U POSITIVE)",
              verdict(g_ahead, rec(2.5, -1.0, "POSITIVE", ">= 0"))["label"] == "CANDIDATE (U POSITIVE)")
        check("net >= 0 and U SPANS-ZERO: CANDIDATE (U NOT RESOLVED)",
              verdict(g_ahead, rec(1.0, -0.5, "SPANS-ZERO", ">= 0"))["label"] == "CANDIDATE (U NOT RESOLVED)")
        check("net < 0: PRICE-TOO-HIGH, no candidate",
              verdict(g_ahead, rec(1.0, -2.0, "SPANS-ZERO", "< 0"))["candidate"] is False
              and verdict(g_ahead, rec(1.0, -2.0, "SPANS-ZERO", "< 0"))["label"] == "PRICE-TOO-HIGH")
        check("U NEGATIVE is never a candidate, whatever the net",
              verdict(g_ahead, rec(-2.5, 4.0, "NEGATIVE", ">= 0"))["label"] == "NOT-A-CANDIDATE (U NEGATIVE)")
        v = verdict(g_ahead, rec(1.0, 0.0, "SPANS-ZERO", ">= 0"))["proxy_out_of_sample"]
        check("the proxy's prediction is [lo(b_S) lo(D), hi(b_S) hi(D)] and overlap is NOT-CONTRADICTED",
              abs(v["predicted_cool_U_pp"][0] - B_S["lo"] * 0.7) < 1e-12 and abs(v["predicted_cool_U_pp"][1] - B_S["hi"] * 2.3) < 1e-12
              and v["label"] == "PROXY-NOT-CONTRADICTED")
        check("a Kakuna interval wholly below the prediction is PROXY-CONTRADICTED",
              verdict(g_ahead, rec(-2.5, 4.0, "NEGATIVE", ">= 0"))["proxy_out_of_sample"]["label"] == "PROXY-CONTRADICTED")
    finally:
        void_reasons = keep
    print("SELFCHECK " + ("PASS" if ok else "FAIL"))
    return 0 if ok else 1


def main(argv):
    ap = argparse.ArgumentParser(prog="cool_rule.py")
    sub = ap.add_subparsers(dest="cmd", required=True)
    sub.add_parser("selfcheck")
    sub.add_parser("noise")
    sub.add_parser("power").add_argument("--reps", type=int, default=50000)
    sub.add_parser("kakuna-power")
    g = sub.add_parser("gate")
    g.add_argument("--legs", nargs=3, required=True)
    g.add_argument("--pool", default=None)
    g.add_argument("--out", required=True)
    v = sub.add_parser("verdict")
    v.add_argument("--gate", required=True)
    v.add_argument("--record", default=None)
    v.add_argument("--out", required=True)
    a = ap.parse_args(argv)
    if a.cmd == "selfcheck":
        return selfcheck()
    if a.cmd == "noise":
        noise()
        return 0
    if a.cmd == "power":
        power(a.reps)
        return 0
    if a.cmd == "kakuna-power":
        kakuna_power()
        return 0
    if a.cmd == "gate":
        out = gate(a.legs, a.pool)
        Path(a.out).write_text(json.dumps(out, indent=1) + "\n")
        print(f"COOL gate: {out['class']} -> {out['next']}"
              + (f"; D = {out['D_pp']:+.2f} pp [{out['lo_pp']:+.2f}, {out['hi_pp']:+.2f}] (90 %)" if "D_pp" in out else "")
              + "".join(f"\n  - {p}" for p in out["inconclusive"]))
        return 6 if out["class"] == INCONCLUSIVE else 0
    out = verdict(json.loads(Path(a.gate).read_text()), json.loads(Path(a.record).read_text()) if a.record else None)
    Path(a.out).write_text(json.dumps(out, indent=1) + "\n")
    print(f"COOL verdict: {out['label']}" + "".join(f"\n  - {w}" for w in out.get("void", [])))
    return 3 if out["label"] == "VOID" else 0


if __name__ == "__main__":
    sys.exit(main(sys.argv[1:]))
