"""SET-BELIEF, stage 3: the scores. Reads the index and the three finals' forwards; writes ``result.json`` (every
reported number with its n and interval) and ``tables.md`` (the same numbers as tables) into the out directory.

    set_belief_score.py <bank dir> <out dir>

What each number is, and every choice behind it, is ``VERDICT_RULE.md`` with its amendments. NET is the network's
share, PRIOR its Smogon prior, COUNT the set-counting model on the training pool with the scored Pokemon's team
left out. Intervals are 95 %, resampling games.
"""

if __name__ == "__main__":      # a script, run by path at a pin; importing it does nothing
    import os
    import runpy
    import sys

    runpy.run_path(os.path.join(sys.argv[1], "pin_boot.py"))["as_package"](sys.argv[1])
    import collections  # noqa: E402
    import glob  # noqa: E402
    import json  # noqa: E402
    import time  # noqa: E402

    import numpy as np  # noqa: E402

    from main.insights.bank import bank_model as BM  # noqa: E402
    from main.insights.bank import bank_pure as P  # noqa: E402

    OUT = sys.argv[2]
    IDX = f"{OUT}/index"
    SEEDS = (7371, 7372, 7373)
    A_PSEUDO = 2.0
    t0 = time.time()
    for s in SEEDS:
        if not os.path.exists(f"{OUT}/fwd/{s}/DONE"):
            sys.exit(f"the forwards of final {s} are not finished")
    nm = BM.names()
    MN, SN = nm["move_name"], nm["species_name"]
    Mo = dict(np.load(f"{IDX}/moments.npz"))
    G = json.load(open(f"{IDX}/games.json"))
    fixed = json.load(open(f"{OUT}/fixed.json"))
    census = json.load(open(f"{IDX}/census.json"))
    tab = dict(np.load(f"{IDX}/prior_table.npz"))
    pool = [[(sp, tuple(mv)) for sp, mv in t] for t in json.load(open(f"{IDX}/pool.json"))["teams_as_nums"]]
    n, M = len(Mo["game"]), tab["probs"].shape[1]
    counter = P.SetCounter(pool, M)
    HPF = tab["hp_family"]
    game = Mo["game"]
    ar = np.arange(n)
    if (Mo["ok"] != 0).any():
        print("moments excluded by the truth check:", int((Mo["ok"] != 0).sum()))
    OK = Mo["ok"] == 0
    S25 = np.isin(Mo["species"], [d["num"] for d in fixed["species25"]])


    def load(seed, kind, width=None):
        """Chunks of one kind -> an array aligned to the moments (NaN where a moment has none)."""
        out = np.full((n, M), np.nan, dtype=np.float32)
        n_ev = np.full(n, -1, dtype=np.int64)
        for f in sorted(glob.glob(f"{OUT}/fwd/{seed}/{kind}_*.npz")):
            if f.endswith(".tmp.npz"):
                continue
            z = np.load(f)
            out[z["mom"]] = z["logits"]
            if "n_ev" in z.files:
                n_ev[z["mom"]] = z["n_ev"]
        return out, n_ev


    # ---------------------------------------------------------------------------------------------- units
    P0 = tab["probs"][Mo["species"]]                                 # [n, M] the prior share
    SH = np.zeros((n, M), dtype=bool)
    for c in range(Mo["shown"].shape[1]):
        v = Mo["shown"][:, c] > 0
        SH[ar[v], Mo["shown"][v, c]] = True
    TR = np.zeros((n, M), dtype=bool)
    for c in range(Mo["truth"].shape[1]):
        v = Mo["truth"][:, c] > 0
        TR[ar[v], Mo["truth"][v, c]] = True
    LEGAL = tab["legal"][Mo["species"]]
    CAND = LEGAL & ~HPF[None] & ~SH
    truth_illegal = int((TR & ~LEGAL & ~HPF[None] & OK[:, None]).sum())
    Y = TR & CAND
    PC = np.zeros((n, M))
    PCA = np.zeros((n, M))
    NS = np.zeros(n, dtype=np.int64)
    for i in range(n):
        sp, s = int(Mo["species"][i]), [int(x) for x in Mo["shown"][i] if x > 0]
        PC[i] = counter.prob(sp, s, P0[i], A_PSEUDO, int(Mo["pool_team"][i]))
        PCA[i] = counter.prob(sp, s, P0[i], A_PSEUDO, -1)
        NS[i] = counter.counts(sp, s, int(Mo["pool_team"][i]))[0]
    UNITS = CAND.sum(1)


    def msum(a):
        with np.errstate(divide="ignore", invalid="ignore"):
            return np.where(CAND, a, 0.0).sum(1)


    with np.errstate(divide="ignore", invalid="ignore"):
        LL = {"PRIOR": msum(P.bernoulli_ll(P0, Y)), "COUNT": msum(P.bernoulli_ll(PC, Y)), "COUNT_NO_LEAVE_OUT": msum(P.bernoulli_ll(PCA, Y))}
    X, XS, XC, NEV = {}, {}, {}, {}
    for s in SEEDS:
        X[s], _ = load(s, "base")
        if np.isnan(X[s]).any():
            sys.exit(f"final {s}: a moment has no base forward")
        XS[s], NEV[s] = load(s, "swap")
        XC[s], _ = load(s, "ctrl")
        LL[s] = msum(P.bernoulli_ll_logits(X[s], Y))
    print(f"loaded {time.time() - t0:.0f}s", flush=True)


    def mean_ci(v, sel, **extra):
        return P.num(P.boot_mean(v[sel], game[sel]), moments=int(sel.sum()), games=len(np.unique(game[sel])), **extra)


    def per_unit(v, sel):
        _g, s = P.group_sums(np.stack([v[sel], UNITS[sel].astype(float)], 1), game[sel])
        return P.num(P.boot(s, P.stat_ratio), units=int(UNITS[sel].sum()), moments=int(sel.sum()), games=len(np.unique(game[sel])))


    R = {"schema": "set_belief_stage_a_v1", "written": time.strftime("%Y-%m-%d %H:%M:%S %Z"),
         "rule": f"{OUT}/VERDICT_RULE.md", "finals": {str(s): BM.FINALS[s] for s in SEEDS},
         "bank": {"games": len(G), "min_step": fixed["min_step"], "moments": n, "pseudo_sets": A_PSEUDO,
                  "intervals": "95 %, 2,000 seeded resamples of games"},
         "joins": {"census": census["counts"], "pool": census["pool"], "truth_illegal_moves": truth_illegal,
                   "prior_check": {str(s): json.load(open(f"{OUT}/fwd/{s}/check.json")) for s in SEEDS}},
         "species25": fixed["species25"]}

    # ---------------------------------------------------------------------------------------------- V1
    K1 = OK & (Mo["k"] == 1) & S25
    RES = np.array([g["result"] for g in G])[game]
    OPP = np.array(["past self" if g["opp"].startswith("sentinel") else "bot" for g in G])[game]
    v1 = {}
    for s in SEEDS:
        d = {"D": mean_ci(LL[s] - LL["COUNT"], K1), "net_minus_prior": mean_ci(LL[s] - LL["PRIOR"], K1),
             "count_minus_prior": mean_ci(LL["COUNT"] - LL["PRIOR"], K1),
             "ll_per_moment": {"NET": mean_ci(LL[s], K1), "PRIOR": mean_ci(LL["PRIOR"], K1), "COUNT": mean_ci(LL["COUNT"], K1)},
             "ll_per_unit": {"NET": per_unit(LL[s], K1), "PRIOR": per_unit(LL["PRIOR"], K1), "COUNT": per_unit(LL["COUNT"], K1)},
             "D_per_unit": per_unit(LL[s] - LL["COUNT"], K1),
             "descriptive": {
                 "D_count_without_leave_out": mean_ci(LL[s] - LL["COUNT_NO_LEAVE_OUT"], K1),
                 "D_all_species": mean_ci(LL[s] - LL["COUNT"], OK & (Mo["k"] == 1)),
                 "D_by_k": {str(k): mean_ci(LL[s] - LL["COUNT"], OK & (Mo["k"] == k) & S25) for k in (1, 2, 3)},
                 "net_minus_prior_by_k": {str(k): mean_ci(LL[s] - LL["PRIOR"], OK & (Mo["k"] == k) & S25) for k in (1, 2, 3)},
                 "D_by_result": {r: mean_ci(LL[s] - LL["COUNT"], K1 & (RES == r)) for r in sorted(set(RES.tolist())) if (K1 & (RES == r)).sum() > 0},
                 "D_by_opponent": {o: mean_ci(LL[s] - LL["COUNT"], K1 & (OPP == o)) for o in ("past self", "bot")},
                 "D_by_species": {SN[d_["num"]]: mean_ci(LL[s] - LL["COUNT"], K1 & (Mo["species"] == d_["num"])) for d_ in fixed["species25"]},
             }}
        v1[str(s)] = d
    R["V1"] = {"finals": v1, "units_per_moment": float(UNITS[K1].mean()),
               "verdict": P.verdict_level([(v1[str(s)]["D"]["lo"], v1[str(s)]["D"]["hi"]) for s in SEEDS])}

    # calibration on the V1 units
    cal = {}
    u = CAND[K1]
    yk = Y[K1][u]
    for name, share in [("PRIOR", P0[K1][u]), ("COUNT", PC[K1][u])] + [(f"NET {s}", P.sigmoid(X[s][K1][u])) for s in SEEDS]:
        t = P.calibration(share, yk)
        cal[name] = {"bins": t, "gap": P.calibration_gap(t), "units": int(u.sum()), "true_units": int(yk.sum())}
    R["calibration"] = cal

    # ---------------------------------------------------------------------------------------------- V2
    SW = K1 & (Mo["sw_new"] > 0)
    BOTH = SW & (Mo["ct_slot"] >= 0)
    PC2 = np.zeros((n, M))
    for i in np.nonzero(SW)[0]:
        PC2[i] = counter.prob(int(Mo["species"][i]), (int(Mo["sw_new"][i]),), P0[i], A_PSEUDO, int(Mo["pool_team"][i]))
    U2 = CAND.copy()
    U2[ar[SW], Mo["sw_new"][SW]] = False
    U2 &= SW[:, None]
    CARRIED = np.stack([counter.carried(int(sp)) for sp in Mo["species"]])
    with np.errstate(divide="ignore", invalid="ignore"):
        DC = np.where(U2, P.logit(PC) - P.logit(PC2), 0.0)


    def slope(dn, dc, units, sel):
        x = np.where(units, dc, 0.0)[sel]
        y = np.where(units, dn, 0.0)[sel]
        _g, s = P.group_sums(np.stack([(x * y).sum(1), (x * x).sum(1)], 1), game[sel])
        return P.num(P.boot(s, P.stat_ratio), units=int(units[sel].sum()), moments=int(sel.sum()), games=len(np.unique(game[sel])))


    def corr(dn, dc, units, sel):
        x = np.where(units, dc, 0.0)[sel]
        y = np.where(units, dn, 0.0)[sel]
        cols = [units[sel].sum(1).astype(float), x.sum(1), y.sum(1), (x * x).sum(1), (y * y).sum(1), (x * y).sum(1)]
        _g, s = P.group_sums(np.stack(cols, 1), game[sel])
        return P.num(P.boot(s, P.stat_corr), units=int(units[sel].sum()), moments=int(sel.sum()))


    def rms(d, units, sel):
        return float(np.sqrt((np.where(units, d, 0.0)[sel] ** 2).sum() / units[sel].sum()))


    v2 = {}
    for s in SEEDS:
        with np.errstate(invalid="ignore"):
            dn = np.where(U2, X[s] - XS[s], 0.0)
            dctl = np.where(U2 & BOTH[:, None], X[s] - XC[s], 0.0)
        if np.isnan(dn).any() or np.isnan(dctl).any():
            sys.exit(f"final {s}: a planned swap has no forward")
        a2 = np.where(U2, dctl, 0.0)[BOTH] ** 2
        b2 = np.where(U2, dn, 0.0)[BOTH] ** 2
        _g, sm = P.group_sums(np.stack([a2.sum(1), b2.sum(1)], 1), game[BOTH])
        sup = U2 & CARRIED
        v2[str(s)] = {
            "beta": slope(dn, DC, U2, SW),
            "artefact_ratio": P.num(P.boot(sm, P.stat_rms_ratio), units=int(U2[BOTH].sum()), moments=int(BOTH.sum()), games=len(np.unique(game[BOTH]))),
            "rms": {"d_net": rms(dn, U2, SW), "d_count": rms(DC, U2, SW), "d_net_on_control_moments": rms(dn, U2, BOTH), "d_ctrl": rms(dctl, U2, BOTH)},
            "beside_the_verdict": {
                "beta_on_candidates_a_pool_set_carries": slope(dn, DC, sup, SW),
                "correlation_all_candidates": corr(dn, DC, U2, SW),
                "correlation_on_candidates_a_pool_set_carries": corr(dn, DC, sup, SW),
                "rms_supported": {"d_net": rms(dn, sup, SW), "d_count": rms(DC, sup, SW)},
                "rms_unsupported": {"d_net": rms(dn, U2 & ~CARRIED, SW), "d_count": rms(DC, U2 & ~CARRIED, SW)},
            },
            "swap_events_renamed": {"share_of_swaps_with_an_event": float((NEV[s][SW] > 0).mean()), "mean": float(NEV[s][SW].mean())},
        }
    R["V2"] = {"finals": v2, "units_per_moment": float(U2[SW].sum(1).mean()),
               "supported_units_per_moment": float((U2 & CARRIED)[SW].sum(1).mean()),
               "verdict": P.verdict_response([(v2[str(s)]["beta"]["lo"], v2[str(s)]["beta"]["hi"]) for s in SEEDS],
                                             [v2[str(s)]["artefact_ratio"]["value"] for s in SEEDS])}
    # Amendment 3 (after the numbers were seen, descriptive): what the swap changes in the scored Pokemon's own cells, and
    # the largest change of ANY of its 400 logits under the control swap
    census_ix = dict(census["obs_ix"])
    census_ix["move_slots"] = tuple(census_ix["move_slots"])
    ix = P.ObsIx(**census_ix)
    OBS = np.load(f"{IDX}/rows.npz")["obs"]
    Tm = np.load(f"{IDX}/templates.npz")
    tk = {(int(a), int(b)): i for i, (a, b) in enumerate(zip(Tm["species"], Tm["move"]))}
    cells = np.zeros(ix.move_slot_dim, dtype=np.int64)
    same = la_named = 0
    k1_all = np.nonzero(OK & (Mo["k"] == 1))[0]
    for i in k1_all:
        row = OBS[Mo["rowidx"][i]]
        b0 = ix.opp_start + int(Mo["slot"][i]) * ix.slot_dim
        a = int(Mo["shown"][i, 0])
        kk = [int(round(float(row[b0 + o + ix.move_id]))) for o in ix.move_slots].index(a)
        d = np.abs(row[b0 + ix.move_slots[kk]: b0 + ix.move_slots[kk] + ix.move_slot_dim] - Tm["vec"][tk[(int(Mo["species"][i]), a)]]) > 1e-6
        cells += d
        same += int(not d.any())
        la_named += int(int(round(float(row[b0 + ix.last_action]))) == a)
    del OBS
    R["V2"]["swap_edit"] = {
        "k1_moments": int(len(k1_all)), "slot_vector_equals_the_template_of_the_same_move": int(same),
        "moments_differing_by_slot_cell": cells.tolist(), "last_move_cell_names_the_shown_move": int(la_named),
        "control_max_abs_change_of_any_logit": {str(s): float(np.nanmax(np.abs(X[s][Mo["ct_slot"] >= 0] - XC[s][Mo["ct_slot"] >= 0]))) for s in SEEDS},
        "control_moments": int((Mo["ct_slot"] >= 0).sum()),
    }
    print(f"V1 V2 {time.time() - t0:.0f}s", flush=True)

    # ---------------------------------------------------------------------------------------------- named pairs
    pairs = []
    for d in fixed["named_pairs"]:
        sel = OK & (Mo["k"] == 1) & (Mo["species"] == d["species_num"]) & (Mo["shown"][:, 0] == d["a_num"])
        b = d["b_num"]
        row = {"species": d["species"], "a": d["a"], "b": d["b"], "lift": d["lift"], "pool_sets_a": d["pool_sets_a"],
               "pool_sets_a_and_b": d["pool_sets_a_and_b"], "pool_sets_b": d["pool_sets_b"], "pool_sets_species": d["pool_sets_species"],
               "PRIOR": float(tab["probs"][d["species_num"], b]), "COUNT": mean_ci(PC[:, b], sel),
               "observed": mean_ci(TR[:, b].astype(float), sel), "NET": {str(s): mean_ci(P.sigmoid(X[s][:, b]), sel) for s in SEEDS}}
        row["net_mean_of_finals"] = float(np.mean([row["NET"][str(s)]["value"] for s in SEEDS]))
        row["gap_net_minus_count"] = row["net_mean_of_finals"] - row["COUNT"]["value"]
        pairs.append(row)
    R["named_pairs"] = pairs
    R["named_pairs_largest_gap"] = [f"{r['species']}: {r['a']} -> {r['b']}" for r in sorted(pairs, key=lambda r: -abs(r["gap_net_minus_count"]))[:5]]

    sal = fixed["salamence"]
    fb, ft, bb = sal["fire"][0][1], sal["fire"][1][1], sal["a_num"]
    is_sal = OK & (Mo["species"] == sal["species_num"])
    prior_any = float(1 - (1 - tab["probs"][sal["species_num"], fb]) * (1 - tab["probs"][sal["species_num"], ft]))
    CANY = np.zeros(n)
    for i in np.nonzero(is_sal)[0]:
        CANY[i] = counter.prob_any(sal["species_num"], [int(x) for x in Mo["shown"][i] if x > 0], (fb, ft), prior_any, A_PSEUDO, int(Mo["pool_team"][i]))


    def sal_block(sel):
        out = {}
        for name, b in (("fireblast", fb), ("flamethrower", ft)):
            out[name] = {"PRIOR": float(tab["probs"][sal["species_num"], b]), "COUNT": mean_ci(PC[:, b], sel),
                         "observed": mean_ci(TR[:, b].astype(float), sel), "NET": {str(s): mean_ci(P.sigmoid(X[s][:, b]), sel) for s in SEEDS}}
        out["either"] = {"PRIOR": prior_any, "COUNT": mean_ci(CANY, sel), "observed": mean_ci((TR[:, fb] | TR[:, ft]).astype(float), sel),
                         "NET": {str(s): mean_ci(1 - (1 - P.sigmoid(X[s][:, fb])) * (1 - P.sigmoid(X[s][:, ft])), sel) for s in SEEDS}}
        return out


    no_fire = ~SH[:, fb] & ~SH[:, ft]
    R["salamence"] = {
        "pool": {"sets": sal["pool_sets"], "sets_with_brickbreak": sal["pool_sets_brickbreak"],
                 "with_brickbreak_and_a_fire_move": int((counter.sets[sal["species_num"]][:, bb] & (counter.sets[sal["species_num"]][:, fb] | counter.sets[sal["species_num"]][:, ft])).sum()),
                 "with_a_fire_move": int((counter.sets[sal["species_num"]][:, fb] | counter.sets[sal["species_num"]][:, ft]).sum())},
        "k1_brickbreak_shown": sal_block(is_sal & (Mo["k"] == 1) & (Mo["shown"][:, 0] == bb)),
        "any_k_brickbreak_shown_no_fire_shown": sal_block(is_sal & SH[:, bb] & no_fire),
        "k1_another_move_shown": sal_block(is_sal & (Mo["k"] == 1) & ~SH[:, bb] & no_fire),
        # Amendment 3 (after the numbers were seen, descriptive): the same two rows by opponent
        "k1_brickbreak_shown_past_selves": sal_block(is_sal & (Mo["k"] == 1) & (Mo["shown"][:, 0] == bb) & (OPP == "past self")),
        "k1_brickbreak_shown_bots": sal_block(is_sal & (Mo["k"] == 1) & (Mo["shown"][:, 0] == bb) & (OPP == "bot")),
        "k1_another_move_shown_past_selves": sal_block(is_sal & (Mo["k"] == 1) & ~SH[:, bb] & no_fire & (OPP == "past self")),
        "k1_another_move_shown_bots": sal_block(is_sal & (Mo["k"] == 1) & ~SH[:, bb] & no_fire & (OPP == "bot")),
    }

    # ---------------------------------------------------------------------------------------------- COUNT-WITH-CANT
    HC = OK & (Mo["cant_extra"] > 0).any(1)
    cw = {"moments_where_the_shown_sets_differ": int(HC.sum()), "of_them_k1_in_the_25_species": int((HC & K1).sum()),
          "games_with_a_cant_named_move": census["counts"].get("games_with_a_cant_named_move"),
          "games_without_a_protocol_join": census["counts"].get("games_requests_differ_from_rows")}
    if HC.any():
        idx = np.nonzero(HC)[0]
        EX = np.zeros((n, M), dtype=bool)
        PCC = np.zeros((n, M))
        for i in idx:
            ex = [int(x) for x in Mo["cant_extra"][i] if x > 0]
            EX[i, ex] = True
            PCC[i] = counter.prob(int(Mo["species"][i]), [int(x) for x in Mo["shown"][i] if x > 0] + ex, P0[i], A_PSEUDO, int(Mo["pool_team"][i]))
        ua = CAND & ~EX
        pinned = np.where(EX, P.sigmoid(P.REVEAL_LOGIT), PCC)
        with np.errstate(divide="ignore", invalid="ignore"):
            la = lambda a: np.where(ua, a, 0.0).sum(1)       # noqa: E731
            cw["a_units_without_the_cant_named_moves"] = {
                "COUNT_WITH_CANT": mean_ci(la(P.bernoulli_ll(PCC, Y)), HC), "COUNT": mean_ci(la(P.bernoulli_ll(PC, Y)), HC),
                **{f"NET {s}": mean_ci(la(P.bernoulli_ll_logits(X[s], Y)), HC) for s in SEEDS}}
            cw["b_all_units_cant_named_move_pinned"] = {
                "COUNT_WITH_CANT": mean_ci(msum(P.bernoulli_ll(pinned, Y)), HC), "COUNT": mean_ci(LL["COUNT"], HC),
                **{f"NET {s}": mean_ci(LL[s], HC) for s in SEEDS}}
        cw["cant_named_moves"] = dict(collections.Counter(f"{SN[int(Mo['species'][i])]}: {MN[int(x)]}" for i in idx for x in Mo["cant_extra"][i] if x > 0).most_common())
        cw["cant_named_truly_on_the_set"] = census["counts"].get("cant_named_moves_truly_on_the_set")
        cw["cant_named_not_on_the_set"] = census["counts"].get("cant_named_moves_not_on_the_set")
    R["count_with_cant"] = cw

    # ---------------------------------------------------------------------------------------------- the forecast table
    Bm = dict(np.load(f"{IDX}/boom.npz"))
    nb = len(Bm["game"])
    pct = Bm["hp"] * 100.0
    near = np.abs(pct - np.rint(pct)) < 1e-3
    pct = np.where(near, np.rint(pct), pct)
    band = np.where(pct > 67, "above 67 %", np.where(pct >= 34, "34-67 %", "below 34 %"))
    fore = {}
    for s in SEEDS:
        bel = np.full(nb, np.nan)
        intent = None
        for f in sorted(glob.glob(f"{OUT}/fwd/{s}/boom_*.npz")):
            if f.endswith(".tmp.npz"):
                continue
            z = np.load(f)
            if intent is None:
                k = int(z["k"])
                intent = np.full((nb, z["intent"].shape[1]), np.nan)
                seat_nums = np.zeros((nb, k), dtype=np.int64)
                seat_on = np.zeros((nb, k), dtype=bool)
            bel[z["idx"]] = z["bel"]
            intent[z["idx"]] = z["intent"]
            seat_nums[z["idx"]] = z["seat_nums"]
            seat_on[z["idx"]] = z["seat_on"]
        if np.isnan(bel).any():
            sys.exit(f"final {s}: a forecast row has no forward")
        hit = seat_on & (seat_nums == Bm["move"][:, None])
        seat = hit.any(1)
        share = np.where(hit, intent[:, :k], 0.0).sum(1)
        used = Bm["used"]
        tabs = {}
        for lab, sel in [("all", used >= 0)] + [(b_, (used >= 0) & (band == b_)) for b_ in ("above 67 %", "34-67 %", "below 34 %")] + \
                        [(MN[int(m)], (used >= 0) & (Bm["move"] == m)) for m in sorted(set(Bm["move"].tolist()))]:
            if not sel.any():
                continue
            gg = Bm["game"][sel]
            c = lambda v: P.num(P.boot_mean(v[sel], gg))       # noqa: E731
            tabs[lab] = {"rows": int(sel.sum()), "games": len(np.unique(gg)), "belief": c(P.sigmoid(bel)),
                         "forecast": c(share), "used": c((used == 1).astype(float)), "holds_a_seat": float(seat[sel].mean()),
                         "forecast_when_seated": float(share[sel & seat].mean()) if (sel & seat).any() else None,
                         "other_move_share": float(intent[sel, k].mean()),
                         "forecast_on_turns_it_was_used": float(share[sel & (used == 1)].mean()) if (sel & (used == 1)).any() else None,
                         "forecast_on_turns_it_was_not": float(share[sel & (used == 0)].mean()) if (sel & (used == 0)).any() else None,
                         "belief_on_turns_it_was_used": float(P.sigmoid(bel[sel & (used == 1)]).mean()) if (sel & (used == 1)).any() else None,
                         "forecast_quantiles_50_90_99_max": [float(x) for x in np.quantile(share[sel], [0.5, 0.9, 0.99, 1.0])],
                         "rows_with_forecast_above_0.01": int((share[sel] > 0.01).sum()),
                         "mean_largest_seat_share": float(intent[sel, :k].max(1).mean())}
        fore[str(s)] = tabs
    R["forecast_against_belief"] = {"finals": fore, "rows": nb, "already_shown_rows": int(Bm["shown"].sum()),
                                    "rows_without_a_joined_command": int((Bm["used"] < 0).sum()),
                                    "games_left_out_commands_not_joined": census["counts"].get("boom_games_commands_not_joined", 0)}

    R["seconds"] = round(time.time() - t0, 1)
    P.write_json_atomic(f"{OUT}/result.json", R)

    # ---------------------------------------------------------------------------------------------- tables.md
    def f3(d, k=3):
        return f"{d['value']:+.{k}f}" + (f" [{d['lo']:+.{k}f}, {d['hi']:+.{k}f}]" if d["lo"] is not None else " [one game]")


    def p3(d):
        return f"{d['value']:.3f}" + (f" [{d['lo']:.3f}, {d['hi']:.3f}]" if d["lo"] is not None else " [one game]")


    L = ["# SET-BELIEF, Stage A (own games): tables", "", f"Generated by `set_belief_score.py` at {R['written']}. Every number is in `result.json`.",
         "NET = the network's share; PRIOR = its Smogon prior; COUNT = whole sets counted on the 719 training teams with the scored "
         "Pokemon's team left out, 2 pseudo-sets. Intervals: 95 %, resampling games. LL = Bernoulli log-likelihood, nats a moment.", ""]
    L += [f"## V1, level: {R['V1']['verdict']}", "",
          f"k = 1 moments of the 25 species: {int(K1.sum())} moments in {len(np.unique(game[K1]))} games, {R['V1']['units_per_moment']:.1f} candidates a moment.", "",
          "| final | D = LL(NET) - LL(COUNT) | LL(NET) - LL(PRIOR) | LL(COUNT) - LL(PRIOR) | LL NET | LL PRIOR | LL COUNT | D with nothing left out (descriptive) |", "|---|---|---|---|---|---|---|---|"]
    for s in SEEDS:
        d = v1[str(s)]
        L.append(f"| {s} | {f3(d['D'])} | {f3(d['net_minus_prior'])} | {f3(d['count_minus_prior'])} | {d['ll_per_moment']['NET']['value']:.3f} | "
                 f"{d['ll_per_moment']['PRIOR']['value']:.3f} | {d['ll_per_moment']['COUNT']['value']:.3f} | {f3(d['descriptive']['D_count_without_leave_out'])} |")
    L += ["", "By the number of shown moves (D; descriptive beyond k = 1):", "", "| final | k = 1 | k = 2 | k = 3 | k = 1, every species |", "|---|---|---|---|---|"]
    for s in SEEDS:
        dd = v1[str(s)]["descriptive"]
        L.append(f"| {s} | " + " | ".join(f"{f3(dd['D_by_k'][str(k)])} (n = {dd['D_by_k'][str(k)]['moments']})" for k in (1, 2, 3)) + f" | {f3(dd['D_all_species'])} (n = {dd['D_all_species']['moments']}) |")
    L += ["", "LL(NET) - LL(PRIOR) by the number of shown moves:", "", "| final | k = 1 | k = 2 | k = 3 |", "|---|---|---|---|"]
    for s in SEEDS:
        dd = v1[str(s)]["descriptive"]
        L.append(f"| {s} | " + " | ".join(f3(dd["net_minus_prior_by_k"][str(k)]) for k in (1, 2, 3)) + " |")
    L += ["", "D by game result and by opponent (descriptive; the traces are loss-enriched):", "", "| final | " + " | ".join(sorted(set(RES[K1].tolist()))) + " | past selves | bots |", "|---|" + "---|" * (len(set(RES[K1].tolist())) + 2)]
    for s in SEEDS:
        dd = v1[str(s)]["descriptive"]
        L.append(f"| {s} | " + " | ".join(f3(dd["D_by_result"][r]) for r in sorted(dd["D_by_result"])) + f" | {f3(dd['D_by_opponent']['past self'])} | {f3(dd['D_by_opponent']['bot'])} |")
    L += ["", "D by species (final 7371 / 7372 / 7373):", "", "| species | k = 1 moments | D |", "|---|---|---|"]
    for d_ in fixed["species25"]:
        spn = d_["species"]
        L.append(f"| {spn} | {v1['7371']['descriptive']['D_by_species'][spn]['moments']} | " + " / ".join(f3(v1[str(s)]["descriptive"]["D_by_species"][spn], 2) for s in SEEDS) + " |")
    L += ["", "## Calibration on the V1 units (share against the observed rate, ten equal-width bins)", "",
          "| bin | " + " | ".join(f"{k_} n / share / observed" for k_ in cal) + " |", "|---|" + "---|" * len(cal)]
    for b_ in range(10):
        L.append(f"| {b_ / 10:.1f}-{(b_ + 1) / 10:.1f} | " + " | ".join(
            (f"{cal[k_]['bins'][b_]['n']} / {cal[k_]['bins'][b_]['mean_share']:.3f} / {cal[k_]['bins'][b_]['observed']:.3f}" if cal[k_]["bins"][b_]["n"] else "0") for k_ in cal) + " |")
    L.append("| mean gap | " + " | ".join(f"{cal[k_]['gap']:.4f}" for k_ in cal) + " |")
    L += ["", f"## V2, response: {R['V2']['verdict']}", "",
          f"k = 1 moments of the 25 species with a swap: {int(SW.sum())} ({int(BOTH.sum())} with the control), {R['V2']['units_per_moment']:.1f} candidates a moment, "
          f"{R['V2']['supported_units_per_moment']:.1f} of them carried by at least one pool set of the species.", "",
          "| final | beta (the verdict: every candidate) | artefact: RMS(d_ctrl) / RMS(d_net) | RMS d_net | RMS d_count | RMS d_ctrl | beta, candidates a pool set carries (beside) | correlation, all | correlation, carried |",
          "|---|---|---|---|---|---|---|---|---|"]
    for s in SEEDS:
        d = v2[str(s)]
        bs = d["beside_the_verdict"]
        L.append(f"| {s} | {p3(d['beta'])} | {p3(d['artefact_ratio'])} | {d['rms']['d_net']:.3f} | {d['rms']['d_count']:.3f} | {d['rms']['d_ctrl']:.3f} | "
                 f"{p3(bs['beta_on_candidates_a_pool_set_carries'])} | {p3(bs['correlation_all_candidates'])} | {p3(bs['correlation_on_candidates_a_pool_set_carries'])} |")
    L += ["", "RMS by kind of candidate (d_net / d_count): " + "; ".join(
        f"{s}: carried {v2[str(s)]['beside_the_verdict']['rms_supported']['d_net']:.3f} / {v2[str(s)]['beside_the_verdict']['rms_supported']['d_count']:.3f}, "
        f"not carried {v2[str(s)]['beside_the_verdict']['rms_unsupported']['d_net']:.3f} / {v2[str(s)]['beside_the_verdict']['rms_unsupported']['d_count']:.3f}" for s in SEEDS), ""]


    def pair_rows(rows):
        out = ["| species | shown A | B | pool: sets with A / with A and B | PRIOR | COUNT | NET 7371 / 7372 / 7373 | observed | k = 1 moments (games) |", "|---|---|---|---|---|---|---|---|---|"]
        for r in rows:
            out.append(f"| {r['species']} | {r['a']} | {r['b']} | {r['pool_sets_a']} / {r['pool_sets_a_and_b']} | {r['PRIOR']:.3f} | {r['COUNT']['value']:.3f} | "
                       + " / ".join(f"{r['NET'][str(s)]['value']:.3f}" for s in SEEDS) + f" | {p3(r['observed'])} | {r['observed']['moments']} ({r['observed']['games']}) |")
        return out


    se = R["V2"]["swap_edit"]
    L += [f"What the swap edits in the scored Pokemon's own cells (added after the numbers were seen): of {se['k1_moments']} k = 1 moments the real move slot equals the "
          f"template of the same move in {se['slot_vector_equals_the_template_of_the_same_move']}; the cells that ever differ, by count "
          f"(id, power, secondary, recoil, type, category, known, current_pp, max_pp, accuracy, never_miss): {se['moments_differing_by_slot_cell']}; the last-move cell names the "
          f"shown move in {se['last_move_cell_names_the_shown_move']}. Under the CONTROL swap the largest change of any of the scored Pokemon's 400 logits is "
          + ", ".join(f"{v:.1e} ({k_})" for k_, v in se["control_max_abs_change_of_any_logit"].items()) + f" over {se['control_moments']} moments.", ""]
    L += ["## The twenty named pairs (fixed from the index before any forward)", ""] + pair_rows(pairs)
    L += ["", "The five with the largest gap between NET (mean of the finals) and COUNT: " + "; ".join(
        f"{r['species']} {r['a']} -> {r['b']} ({r['gap_net_minus_count']:+.3f})" for r in sorted(pairs, key=lambda r: -abs(r["gap_net_minus_count"]))[:5]), ""]
    L += ["## The Salamence pair", "", f"Pool: {R['salamence']['pool']['sets']} Salamence sets, {R['salamence']['pool']['sets_with_brickbreak']} with Brick Break, "
          f"{R['salamence']['pool']['with_brickbreak_and_a_fire_move']} of those with a Fire move; {R['salamence']['pool']['with_a_fire_move']} sets with a Fire move in all.", "",
          "| moments | move | PRIOR | COUNT | NET 7371 / 7372 / 7373 | observed | n (games) |", "|---|---|---|---|---|---|---|"]
    for lab, key in (("k = 1, Brick Break shown", "k1_brickbreak_shown"), ("k = 1 to 3, Brick Break shown, no Fire move shown", "any_k_brickbreak_shown_no_fire_shown"),
                     ("k = 1, another move shown (for contrast)", "k1_another_move_shown"),
                     ("k = 1, Brick Break shown, past selves (added after)", "k1_brickbreak_shown_past_selves"), ("k = 1, Brick Break shown, bots (added after)", "k1_brickbreak_shown_bots"),
                     ("k = 1, another move shown, past selves (added after)", "k1_another_move_shown_past_selves"), ("k = 1, another move shown, bots (added after)", "k1_another_move_shown_bots")):
        for mv in ("fireblast", "flamethrower", "either"):
            r = R["salamence"][key][mv]
            L.append(f"| {lab} | {mv} | {r['PRIOR']:.3f} | {p3(r['COUNT'])} | " + " / ".join(p3(r["NET"][str(s)]) for s in SEEDS) + f" | {p3(r['observed'])} | {r['observed']['moments']} ({r['observed']['games']}) |")
    L += ["", "## COUNT-WITH-CANT (beside the verdict; Amendment 2)", "",
          f"The observation's shown set and the shown set with cant-named moves differ on {cw['moments_where_the_shown_sets_differ']} moments "
          f"({cw['of_them_k1_in_the_25_species']} of them in the verdict's k = 1 rows); {cw['games_with_a_cant_named_move']} games hold a cant line that names a move; "
          f"{cw['games_without_a_protocol_join']} games have no protocol join. Cant-named moves truly on the set: {cw.get('cant_named_truly_on_the_set')}; not on it: {cw.get('cant_named_not_on_the_set')}.", ""]
    if HC.any():
        L += [f"Which: {cw['cant_named_moves']}", "", "| LL on those moments (nats a moment) | COUNT-WITH-CANT | COUNT | NET 7371 | NET 7372 | NET 7373 |", "|---|---|---|---|---|---|"]
        for lab, key in (("(a) units without the cant-named moves", "a_units_without_the_cant_named_moves"), ("(b) all units, the cant-named move pinned for COUNT-WITH-CANT", "b_all_units_cant_named_move_pinned")):
            L.append(f"| {lab} | " + " | ".join(f3(cw[key][c_], 2) for c_ in ("COUNT_WITH_CANT", "COUNT", "NET 7371", "NET 7372", "NET 7373")) + " |")
        L.append("")
    L += ["## The forecast against the belief (past-self games; their active truly carries Explosion or Self-Destruct)", "",
          f"{nb} decision rows; the move was already shown on {R['forecast_against_belief']['already_shown_rows']} of them.", "",
          "| final | rows | n (games) | belief it is on the set | forecast share this turn | used this turn | holds a seat | forecast on the turns it was used / was not | belief on the turns it was used | forecast share: median / 90th / 99th / max | rows with a forecast above 0.01 | mean largest seat share |", "|---|---|---|---|---|---|---|---|---|---|---|---|"]
    for s in SEEDS:
        for lab, r in fore[str(s)].items():
            L.append(f"| {s} | {lab} | {r['rows']} ({r['games']}) | {p3(r['belief'])} | {r['forecast']['value']:.5f} [{r['forecast']['lo']:.5f}, {r['forecast']['hi']:.5f}] | {p3(r['used'])} | {r['holds_a_seat']:.3f} | "
                     f"{r['forecast_on_turns_it_was_used']:.5f} / {r['forecast_on_turns_it_was_not']:.5f} | {r['belief_on_turns_it_was_used']:.3f} | "
                     + " / ".join(f"{q:.5f}" for q in r["forecast_quantiles_50_90_99_max"]) + f" | {r['rows_with_forecast_above_0.01']} | {r['mean_largest_seat_share']:.3f} |")
    open(f"{OUT}/tables.md", "w").write("\n".join(L) + "\n")
    print("V1", R["V1"]["verdict"], "V2", R["V2"]["verdict"], f"{time.time() - t0:.0f}s", flush=True)
    print("DONE", flush=True)
