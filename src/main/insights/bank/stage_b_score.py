"""SET-BELIEF Stage B, step 4: the scores. Reads Stage A's index and forwards, the ladder set table, the public
chunks and the self-spectator chunks; writes ``<stage B>/result_stage_b.json`` (every reported number with its n and
interval) and prints the headline rows.

    stage_b_score.py <bank dir> <stage A out dir> <stage B out dir>

NET = the network's share; PRIOR = its Smogon prior; TABLE = the ladder set table (Amendments 4 and 5); HYBRID =
logit TABLE + (logit NET - logit PRIOR); COUNT = Stage A's whole-set count on the training pool with the scored
Pokemon's team left out. LL = Bernoulli log-likelihood summed over a moment's candidates (nats a moment). Intervals:
95 %, 2,000 seeded resamples of GAMES.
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
    from main.insights.bank import ladder_pure as L  # noqa: E402

    A_OUT, OUT = sys.argv[2], sys.argv[3]
    SEEDS = (7371, 7372, 7373)
    A_PSEUDO = 2.0
    t0 = time.time()
    for d in ("public", "selfspec"):
        if not os.path.exists(f"{OUT}/{d}/DONE"):
            sys.exit(f"{d} is not finished")
    nm = BM.names()
    MN, SN = nm["move_name"], nm["species_name"]
    tab = dict(np.load(f"{A_OUT}/index/prior_table.npz"))
    M = tab["probs"].shape[1]
    HPF = tab["hp_family"]
    fixed = json.load(open(f"{A_OUT}/fixed.json"))
    S25N = [d["num"] for d in fixed["species25"]]
    table = L.LadderTable.load(f"{OUT}/ladder_table.npz")
    tinfo = json.load(open(f"{OUT}/ladder_table.json"))
    sal = fixed["salamence"]
    FB, FT, BB, SAL = sal["fire"][0][1], sal["fire"][1][1], sal["a_num"], sal["species_num"]


    def units(species, shown_rows, truth_rows):
        """Candidates [n,M], truth [n,M], prior [n,M] for moments of ``species`` with ``shown_rows`` / ``truth_rows``
    (move nums, 0 = empty)."""
        n = len(species)
        ar = np.arange(n)
        sh = np.zeros((n, M), dtype=bool)
        for c in range(shown_rows.shape[1]):
            v = shown_rows[:, c] > 0
            sh[ar[v], shown_rows[v, c]] = True
        tr = np.zeros((n, M), dtype=bool)
        for c in range(truth_rows.shape[1]):
            v = truth_rows[:, c] > 0
            tr[ar[v], truth_rows[v, c]] = True
        legal = tab["legal"][species]
        cand = legal & ~HPF[None] & ~sh
        return cand, tr, tab["probs"][species], sh, legal


    def table_probs(species, shown_rows, p0):
        out = np.zeros((len(species), M))
        cond = np.zeros(len(species), dtype=bool)
        for i in range(len(species)):
            s = [int(x) for x in shown_rows[i] if x > 0]
            out[i] = table.prob(int(species[i]), s, p0[i])
            cond[i] = table.conditions(int(species[i]), s)
        return out, cond


    def hybrid_logits(pt, net_logit, p0):
        return P.logit(pt) + net_logit - P.logit(p0)


    def ll_sum(cand, y, share=None, logits=None):
        with np.errstate(divide="ignore", invalid="ignore"):
            v = P.bernoulli_ll(share, y) if logits is None else P.bernoulli_ll_logits(logits, y)
            return np.where(cand, v, 0.0).sum(1)


    class Scorer:
        """Means with game-resampled intervals on one set of moments."""

        def __init__(self, game, n_units):
            self.game = np.asarray(game)
            self.units = np.asarray(n_units, dtype=float)

        def mean(self, v, sel, **extra):
            if not sel.any():
                return {"value": None, "lo": None, "hi": None, "moments": 0, "games": 0}
            return P.num(P.boot_mean(v[sel], self.game[sel]), moments=int(sel.sum()), games=len(np.unique(self.game[sel])), **extra)

        def per_unit(self, v, sel):
            if not sel.any():
                return {"value": None, "lo": None, "hi": None, "units": 0}
            _g, s = P.group_sums(np.stack([v[sel], self.units[sel]], 1), self.game[sel])
            return P.num(P.boot(s, P.stat_ratio), units=int(self.units[sel].sum()), moments=int(sel.sum()), games=len(np.unique(self.game[sel])))


    def block(sc, LLd, sel, net_keys):
        """The standard rows on one selection: per final D = LL(NET) - LL(TABLE) and the companions."""
        out = {}
        for s in net_keys:
            out[str(s)] = {
                "D_net_minus_table": sc.mean(LLd[s] - LLd["TABLE"], sel),
                "net_minus_prior": sc.mean(LLd[s] - LLd["PRIOR"], sel),
                "hybrid_minus_net": sc.mean(LLd[f"HYBRID {s}"] - LLd[s], sel),
                "hybrid_minus_table": sc.mean(LLd[f"HYBRID {s}"] - LLd["TABLE"], sel),
                "ll_per_moment": {"NET": sc.mean(LLd[s], sel), "HYBRID": sc.mean(LLd[f"HYBRID {s}"], sel)},
                "ll_per_unit": {"NET": sc.per_unit(LLd[s], sel), "HYBRID": sc.per_unit(LLd[f"HYBRID {s}"], sel)},
                "D_per_unit": sc.per_unit(LLd[s] - LLd["TABLE"], sel)}
        out["table_minus_prior"] = sc.mean(LLd["TABLE"] - LLd["PRIOR"], sel)
        out["ll_per_moment"] = {"PRIOR": sc.mean(LLd["PRIOR"], sel), "TABLE": sc.mean(LLd["TABLE"], sel)}
        out["ll_per_unit"] = {"PRIOR": sc.per_unit(LLd["PRIOR"], sel), "TABLE": sc.per_unit(LLd["TABLE"], sel)}
        return out


    def calib(cand, y, sel, shares):
        u = cand[sel]
        yk = y[sel][u]
        out = {}
        for name, sh in shares.items():
            t = P.calibration(sh[sel][u], yk)
            out[name] = {"bins": t, "gap": P.calibration_gap(t), "units": int(u.sum()), "true_units": int(yk.sum())}
        return out


    def sal_rows(sc, sel, nets, pt, p0, tr, hyb, shown_rows, species):
        prior_any = float(1 - (1 - tab["probs"][SAL, FB]) * (1 - tab["probs"][SAL, FT]))
        tany = np.array([table.prob_any(SAL, [int(x) for x in shown_rows[i] if x > 0], (FB, FT), prior_any) if sel[i] else 0.0
                         for i in range(len(species))])
        out = {}
        for name, b in (("fireblast", FB), ("flamethrower", FT)):
            out[name] = {"PRIOR": float(tab["probs"][SAL, b]), "TABLE": sc.mean(pt[:, b], sel), "observed": sc.mean(tr[:, b].astype(float), sel),
                         "NET": {str(s): sc.mean(P.sigmoid(nets[s][:, b]), sel) for s in SEEDS},
                         "HYBRID": {str(s): sc.mean(P.sigmoid(hyb[s][:, b]), sel) for s in SEEDS}}
        ind = lambda x: 1 - (1 - P.sigmoid(x[:, FB])) * (1 - P.sigmoid(x[:, FT]))    # noqa: E731
        out["either"] = {"PRIOR": prior_any, "TABLE": sc.mean(tany, sel), "observed": sc.mean((tr[:, FB] | tr[:, FT]).astype(float), sel),
                         "NET": {str(s): sc.mean(ind(nets[s]), sel) for s in SEEDS},
                         "HYBRID": {str(s): sc.mean(ind(hyb[s]), sel) for s in SEEDS}}
        return out


    R = {"schema": "set_belief_stage_b_v1", "written": time.strftime("%Y-%m-%d %H:%M:%S %Z"),
         "rule": f"{A_OUT}/VERDICT_RULE.md (Amendments 4, 5, 6)", "finals": {str(s): BM.FINALS[s] for s in SEEDS},
         "intervals": "95 %, 2,000 seeded resamples of games",
         "table": {"file": f"{OUT}/ladder_table.npz", "json": f"{OUT}/ladder_table.json", "rule": tinfo["rule"],
                   "counts": tinfo["counts"], "shown_sets_passing_the_minimum": tinfo["shown_sets_passing_the_minimum"],
                   "min_species": tinfo["min_species"], "min_shown": tinfo["min_shown"], "a": tinfo["a"],
                   "cut_off": tinfo["cut_off"], "days": tinfo["days"], "logs": tinfo["logs"],
                   "species25_with_a_table": {SN[s]: {"sets": table.n_sets(s), "has_table": table.has_table(s)} for s in S25N}}}

    # ================================================================================================ (i) public games
    seats, Mp = [], collections.defaultdict(list)
    pub_counts = collections.Counter()
    for f in sorted(glob.glob(f"{OUT}/public/chunk_*.json")):
        j = json.load(open(f))
        pub_counts.update(j["counts"])
        z = np.load(f[:-5] + ".npz")
        base = len(seats)
        seats.extend(j["seats"])
        if "m_row" not in z.files:
            continue
        Mp["seat"].append(z["m_seat"] + base)
        for k in ("m_species", "m_k", "m_shown", "m_final", "m_code", "m_slot", "m_row"):
            Mp[k].append(z[k])
        for s in SEEDS:
            Mp[f"x{s}"].append(z[f"m_logits_{s}"].astype(np.float64))
    Mp = {k: np.concatenate(v) for k, v in Mp.items()}
    seat = Mp["seat"]
    path_of = np.array([s["path"] for s in seats])
    gid = np.unique(path_of, return_inverse=True)[1][seat]
    r_lab = np.array([-1 if s["r_lab"] is None else s["r_lab"] for s in seats])[seat]
    r_view = np.array([-1 if s["r_view"] is None else s["r_view"] for s in seats])[seat]
    sp, kk, code = Mp["m_species"], Mp["m_k"], Mp["m_code"]
    cand, tr, p0, sh, legal = units(sp, Mp["m_shown"], Mp["m_final"])
    is4 = code == 0
    y = tr & cand & is4[:, None]
    pt, cond = table_probs(sp, Mp["m_shown"], p0)
    nets = {s: Mp[f"x{s}"] for s in SEEDS}
    hyb = {s: hybrid_logits(pt, nets[s], p0) for s in SEEDS}
    LLp = {"PRIOR": ll_sum(cand, y, p0), "TABLE": ll_sum(cand, y, pt)}
    for s in SEEDS:
        LLp[s] = ll_sum(cand, y, logits=nets[s])
        LLp[f"HYBRID {s}"] = ll_sum(cand, y, logits=hyb[s])
    units_p = cand.sum(1)
    scp = Scorer(gid, units_p)
    S25p = np.isin(sp, S25N)
    DEC = r_lab >= 1500
    BOTH = DEC & (r_view >= 1500)
    ALL = np.ones(len(sp), dtype=bool)
    band = np.where(r_lab < 0, "no rating", np.where(r_lab < 1300, "below 1300", np.where(r_lab < 1500, "1300-1499", "1500+")))
    K1p = is4 & (kk == 1) & S25p
    truth_illegal_p = int((tr & ~legal & ~HPF[None] & is4[:, None]).sum())
    dec = {str(s): None for s in SEEDS}
    pub = {"seats_read": len(seats), "games_read": int(len(np.unique(path_of))), "counts": dict(pub_counts),
           "seats_by_scored_player_band": dict(collections.Counter(
               ("no rating" if s["r_lab"] is None else "below 1300" if s["r_lab"] < 1300 else "1300-1499" if s["r_lab"] < 1500 else "1500+") for s in seats)),
           "moments": int(len(sp)), "moments_by_code": {str(c): int((code == c).sum()) for c in range(6)},
           "moment_codes": "0 = four moves, shown a subset (truth); 1 = shown not a subset (excluded); 2 = fewer than four (no truth); "
                           "3 = more than four (no truth); 4 = no protocol Pokemon of the species or a side with a species twice; 5 = a move name unknown",
           "truth_illegal_moves": truth_illegal_p,
           "table_conditions_share_on_the_verdict_row": float(cond[K1p & DEC].mean()) if (K1p & DEC).any() else None}
    verdict_row = block(scp, LLp, K1p & DEC, SEEDS)
    pub["decision_row"] = {"selection": "k = 1, the 25 species, four-move truth, scored player rated 1500+", **verdict_row}
    ivs = [(verdict_row[str(s)]["D_net_minus_table"]["lo"], verdict_row[str(s)]["D_net_minus_table"]["hi"]) for s in SEEDS]
    pub["decision"] = ("TABLE-BEATS-NETWORK-ON-PUBLIC" if all(hi is not None and hi < 0 for _lo, hi in ivs)
                       else "NOT MET (the rule names no other class: the interval of LL(NET) - LL(TABLE) is not below 0 on all three finals)")
    pub["beside"] = {
        "both_players_1500+": block(scp, LLp, K1p & BOTH, SEEDS),
        "ALL_RATED": block(scp, LLp, K1p & ALL, SEEDS),
        "by_band": {b: block(scp, LLp, K1p & (band == b), SEEDS) for b in ("below 1300", "1300-1499", "1500+", "no rating")},
        "every_species_k1_1500+": block(scp, LLp, is4 & (kk == 1) & DEC, SEEDS),
        "by_k_1500+": {str(k): block(scp, LLp, is4 & (kk == k) & S25p & DEC, SEEDS) for k in (1, 2, 3)},
        "by_k_all_rated": {str(k): block(scp, LLp, is4 & (kk == k) & S25p, SEEDS) for k in (1, 2, 3)},
        "verdict_row_where_the_table_conditions": block(scp, LLp, K1p & DEC & cond, SEEDS),
        "verdict_row_where_the_table_answers_prior": block(scp, LLp, K1p & DEC & ~cond, SEEDS),
    }
    pub["by_species_1500+"] = {SN[n]: {"moments": int((K1p & DEC & (sp == n)).sum()),
                                      **{str(s): scp.mean(LLp[s] - LLp["TABLE"], K1p & DEC & (sp == n)) for s in SEEDS},
                                      "table_minus_prior": scp.mean(LLp["TABLE"] - LLp["PRIOR"], K1p & DEC & (sp == n))} for n in S25N}
    pub["by_species_all_rated"] = {SN[n]: {"moments": int((K1p & (sp == n)).sum()),
                                          **{str(s): scp.mean(LLp[s] - LLp["TABLE"], K1p & (sp == n)) for s in SEEDS},
                                          "table_minus_prior": scp.mean(LLp["TABLE"] - LLp["PRIOR"], K1p & (sp == n))} for n in S25N}
    shares = {"PRIOR": p0, "TABLE": pt, **{f"NET {s}": P.sigmoid(nets[s]) for s in SEEDS}, **{f"HYBRID {s}": P.sigmoid(hyb[s]) for s in SEEDS}}
    pub["calibration_1500+"] = calib(cand, y, K1p & DEC, shares)
    pub["calibration_all_rated"] = calib(cand, y, K1p, shares)
    is_sal = is4 & (sp == SAL)
    nofire = ~sh[:, FB] & ~sh[:, FT]
    pub["salamence"] = {
        "k1_brickbreak_shown_1500+": sal_rows(scp, is_sal & (kk == 1) & sh[:, BB] & DEC, nets, pt, p0, tr, hyb, Mp["m_shown"], sp),
        "k1_brickbreak_shown_all_rated": sal_rows(scp, is_sal & (kk == 1) & sh[:, BB], nets, pt, p0, tr, hyb, Mp["m_shown"], sp),
        "any_k_brickbreak_no_fire_shown_all_rated": sal_rows(scp, is_sal & sh[:, BB] & nofire, nets, pt, p0, tr, hyb, Mp["m_shown"], sp),
        "k1_another_move_shown_all_rated": sal_rows(scp, is_sal & (kk == 1) & ~sh[:, BB] & nofire, nets, pt, p0, tr, hyb, Mp["m_shown"], sp),
        "table_counts": {"salamence_sets": table.n_sets(SAL), "with_brickbreak": table.counts(SAL, [BB])[0],
                         "with_brickbreak_and_fireblast": int(table.counts(SAL, [BB])[1][FB]),
                         "with_brickbreak_and_flamethrower": int(table.counts(SAL, [BB])[1][FT])}}

    # ---- the guard (Amendment 4.6 / 5.8): every moment whose Pokemon showed a candidate move later
    later = np.zeros_like(cand)
    fin = np.zeros_like(cand)
    for c in range(Mp["m_final"].shape[1]):
        v = Mp["m_final"][:, c] > 0
        fin[np.arange(len(sp))[v], Mp["m_final"][v, c]] = True
    okg = np.isin(code, (0, 2))
    later = fin & cand & okg[:, None]
    has_later = later.any(1)


    def later_mean(share=None, logits=None):
        with np.errstate(divide="ignore", invalid="ignore"):
            lg = np.log(share) if logits is None else -np.logaddexp(0.0, -logits)
        s = np.where(later, lg, 0.0).sum(1)
        return np.where(has_later, s / np.maximum(later.sum(1), 1), 0.0)


    G_ = {"PRIOR": later_mean(p0), "TABLE": later_mean(pt), **{s: later_mean(logits=nets[s]) for s in SEEDS},
          **{f"HYBRID {s}": later_mean(logits=hyb[s]) for s in SEEDS}}


    def guard_block(sel):
        return {"moments": int(sel.sum()), "games": int(len(np.unique(gid[sel]))),
                "mean_log_share": {k: scp.mean(v, sel) for k, v in G_.items()},
                "net_minus_table": {str(s): scp.mean(G_[s] - G_["TABLE"], sel) for s in SEEDS},
                "hybrid_minus_table": {str(s): scp.mean(G_[f"HYBRID {s}"] - G_["TABLE"], sel) for s in SEEDS}}


    pub["guard"] = {"definition": "Amendment 5.8: moments k = 1-3, every species, truth code 0 or 2, with >= 1 candidate move shown later; "
                                  "per moment the mean log share of those moves",
                    "1500+": guard_block(has_later & DEC), "all_rated": guard_block(has_later),
                    "k1_25_species_1500+": guard_block(has_later & DEC & (kk == 1) & S25p),
                    "k1_25_species_all_rated": guard_block(has_later & (kk == 1) & S25p),
                    "only_pokemon_that_did_not_reach_four_all_rated": guard_block(has_later & (code == 2))}

    # ---- the selection in public games: by species, the share of Pokemon with a move shown that reach four
    reach_pub = collections.defaultdict(lambda: [0, 0])
    reach_pub_dec = collections.defaultdict(lambda: [0, 0])
    for s_ in seats:
        for spn, n_ in s_["reach"].items():
            if n_ >= 1:
                reach_pub[spn][0] += 1
                reach_pub[spn][1] += int(n_ == 4)
                if s_["r_lab"] is not None and s_["r_lab"] >= 1500:
                    reach_pub_dec[spn][0] += 1
                    reach_pub_dec[spn][1] += int(n_ == 4)
    tre = tinfo["reach_four_by_species"]
    sel_bias = {"public_by_species_25": {SN[n]: {"december_all_rated": {"with_a_move": reach_pub[SN[n]][0], "share_four": (reach_pub[SN[n]][1] / reach_pub[SN[n]][0]) if reach_pub[SN[n]][0] else None},
                                                 "december_1500+": {"with_a_move": reach_pub_dec[SN[n]][0], "share_four": (reach_pub_dec[SN[n]][1] / reach_pub_dec[SN[n]][0]) if reach_pub_dec[SN[n]][0] else None},
                                                 "table_games": tre.get(SN[n])} for n in S25N},
                "public_all_species": {"december_all_rated": sum(v[1] for v in reach_pub.values()) / max(1, sum(v[0] for v in reach_pub.values())),
                                       "table_games": sum(v["four_shown"] for v in tre.values()) / max(1, sum(v["with_a_move_shown"] for v in tre.values()))}}
    R["public"] = pub
    print(f"public {time.time() - t0:.0f}s; decision {pub['decision']}", flush=True)

    # ================================================================================================ (ii) own games
    Mo = dict(np.load(f"{A_OUT}/index/moments.npz"))
    G = json.load(open(f"{A_OUT}/index/games.json"))
    pool = [[(a, tuple(b)) for a, b in t] for t in json.load(open(f"{A_OUT}/index/pool.json"))["teams_as_nums"]]
    counter = P.SetCounter(pool, M)
    n = len(Mo["game"])
    cand_o, tr_o, p0_o, sh_o, legal_o = units(Mo["species"], Mo["shown"], Mo["truth"])
    OK = Mo["ok"] == 0
    y_o = tr_o & cand_o
    pt_o, cond_o = table_probs(Mo["species"], Mo["shown"], p0_o)
    pc_o = np.zeros((n, M))
    for i in range(n):
        pc_o[i] = counter.prob(int(Mo["species"][i]), [int(x) for x in Mo["shown"][i] if x > 0], p0_o[i], A_PSEUDO, int(Mo["pool_team"][i]))


    def load_base(seed):
        out = np.full((n, M), np.nan)
        for f in sorted(glob.glob(f"{A_OUT}/fwd/{seed}/base_*.npz")):
            if f.endswith(".tmp.npz"):
                continue
            z = np.load(f)
            out[z["mom"]] = z["logits"]
        if np.isnan(out).any():
            sys.exit(f"final {seed}: a Stage A moment has no stored forward")
        return out


    nets_o = {s: load_base(s) for s in SEEDS}
    hyb_o = {s: hybrid_logits(pt_o, nets_o[s], p0_o) for s in SEEDS}
    LLo = {"PRIOR": ll_sum(cand_o, y_o, p0_o), "TABLE": ll_sum(cand_o, y_o, pt_o), "COUNT": ll_sum(cand_o, y_o, pc_o)}
    for s in SEEDS:
        LLo[s] = ll_sum(cand_o, y_o, logits=nets_o[s])
        LLo[f"HYBRID {s}"] = ll_sum(cand_o, y_o, logits=hyb_o[s])
    sco = Scorer(Mo["game"], cand_o.sum(1))
    S25o = np.isin(Mo["species"], S25N)
    K1o = OK & (Mo["k"] == 1) & S25o
    OPP = np.array(["past self" if g["opp"].startswith("sentinel") else "bot" for g in G])[Mo["game"]]


    def own_block(sel):
        b = block(sco, LLo, sel, SEEDS)
        for s in SEEDS:
            b[str(s)]["net_minus_count"] = sco.mean(LLo[s] - LLo["COUNT"], sel)
            b[str(s)]["hybrid_minus_count"] = sco.mean(LLo[f"HYBRID {s}"] - LLo["COUNT"], sel)
        b["table_minus_count"] = sco.mean(LLo["TABLE"] - LLo["COUNT"], sel)
        b["ll_per_moment"]["COUNT"] = sco.mean(LLo["COUNT"], sel)
        b["table_conditions_share"] = float(cond_o[sel].mean()) if sel.any() else None
        return b


    # reach (Amendment 5.11) from the self-spectator step's per-game protocol counts
    reach_o = {}
    X = collections.defaultdict(list)
    ss_counts = collections.Counter()
    for f in sorted(glob.glob(f"{OUT}/selfspec/chunk_*.json")):
        j = json.load(open(f))
        ss_counts.update(j["counts"])
        for gi, d in j["reach"].items():
            for spn, c in d.items():
                reach_o[(int(gi), int(spn))] = int(c)
        z = np.load(f[:-5] + ".npz")
        if "x_mom" in z.files and len(z["x_mom"]):
            X["mom"].append(z["x_mom"])
            for s in SEEDS:
                X[s].append(z[f"x_logits_{s}"].astype(np.float64))
    r4 = np.array([reach_o.get((int(g), int(s_)), -1) for g, s_ in zip(Mo["game"], Mo["species"])])
    own = {"verdict_row": {"selection": "Stage A's: k = 1, the 25 species, truth check passed", **own_block(K1o)},
           "by_k": {str(k): own_block(OK & (Mo["k"] == k) & S25o) for k in (1, 2, 3)},
           "every_species_k1": own_block(OK & (Mo["k"] == 1)),
           "by_opponent": {o: own_block(K1o & (OPP == o)) for o in ("past self", "bot")},
           "by_species": {SN[n_]: {"moments": int((K1o & (Mo["species"] == n_)).sum()),
                                   **{str(s): sco.mean(LLo[s] - LLo["TABLE"], K1o & (Mo["species"] == n_)) for s in SEEDS},
                                   "table_minus_count": sco.mean(LLo["TABLE"] - LLo["COUNT"], K1o & (Mo["species"] == n_))} for n_ in S25N},
           "calibration": calib(cand_o, y_o, K1o, {"PRIOR": p0_o, "TABLE": pt_o, "COUNT": pc_o, **{f"NET {s}": P.sigmoid(nets_o[s]) for s in SEEDS},
                                                    **{f"HYBRID {s}": P.sigmoid(hyb_o[s]) for s in SEEDS}}),
           "selection_split": {"definition": "Amendment 5.11: the moment's Pokemon showed all four moves by the end of its game (protocol)",
                               "moments_without_a_reach_count": int((K1o & (r4 < 0)).sum()),
                               "reached_four": own_block(K1o & (r4 == 4)), "did_not": own_block(K1o & (r4 >= 0) & (r4 < 4)),
                               "share_of_verdict_moments_reaching_four": float((r4[K1o] == 4).mean())},
           "salamence": {}}
    is_sal_o = OK & (Mo["species"] == SAL)
    nofire_o = ~sh_o[:, FB] & ~sh_o[:, FT]
    own["salamence"] = {"k1_brickbreak_shown": sal_rows(sco, is_sal_o & (Mo["k"] == 1) & sh_o[:, BB], nets_o, pt_o, p0_o, tr_o, hyb_o, Mo["shown"], Mo["species"]),
                        "any_k_brickbreak_no_fire_shown": sal_rows(sco, is_sal_o & sh_o[:, BB] & nofire_o, nets_o, pt_o, p0_o, tr_o, hyb_o, Mo["shown"], Mo["species"])}
    # the selection in own games, by species: the share of opposing Pokemon with a move shown that reach four
    ro = collections.defaultdict(lambda: [0, 0])
    for (g_, s_), c in reach_o.items():
        if c >= 1:
            ro[s_][0] += 1
            ro[s_][1] += int(c == 4)
    sel_bias["own_games_by_species_25"] = {SN[n_]: {"with_a_move": ro[n_][0], "share_four": ro[n_][1] / ro[n_][0] if ro[n_][0] else None} for n_ in S25N}
    sel_bias["own_games_all_species"] = sum(v[1] for v in ro.values()) / max(1, sum(v[0] for v in ro.values()))
    R["own_games"] = own
    R["selection"] = sel_bias
    print(f"own {time.time() - t0:.0f}s", flush=True)

    # ================================================================================================ the pipeline penalty
    xm = np.concatenate(X["mom"]) if X["mom"] else np.zeros(0, np.int64)
    if len(np.unique(xm)) != len(xm):
        sys.exit("a Stage A moment was matched twice")
    past = OK & (OPP == "past self")
    read_games = set()
    for f in sorted(glob.glob(f"{OUT}/selfspec/chunk_*.npz")):
        z = np.load(f)
        if "g" in z.files:
            read_games.update(np.unique(z["g"]).tolist())
    in_read = past & np.isin(Mo["game"], sorted(read_games))
    pen = {"counts": dict(ss_counts), "stage_a_past_self_moments": int(past.sum()),
           "stage_a_moments_of_games_read": int(in_read.sum()), "matched": int(len(xm)),
           "matched_k1_25_species": int(K1o[xm].sum()) if len(xm) else 0}
    if len(xm):
        xs = {s: np.concatenate(X[s]) for s in SEEDS}
        c_, y_ = cand_o[xm], y_o[xm]
        g_ = Mo["game"][xm]
        sc_x = Scorer(g_, c_.sum(1))
        k1x = K1o[xm]
        rows = {}
        for s in SEEDS:
            spec_ll = ll_sum(c_, y_, logits=xs[s])
            real_ll = LLo[s][xm]
            hyb_spec = ll_sum(c_, y_, logits=hybrid_logits(pt_o[xm], xs[s], p0_o[xm]))
            rows[str(s)] = {"penalty_k1_25": sc_x.mean(spec_ll - real_ll, k1x), "penalty_all_matched": sc_x.mean(spec_ll - real_ll, np.ones(len(xm), bool)),
                            "D_real_rows_k1_25": sc_x.mean(real_ll - LLo["TABLE"][xm], k1x),
                            "D_spectator_rows_k1_25": sc_x.mean(spec_ll - LLo["TABLE"][xm], k1x),
                            "net_minus_prior_real_k1_25": sc_x.mean(real_ll - LLo["PRIOR"][xm], k1x),
                            "net_minus_prior_spectator_k1_25": sc_x.mean(spec_ll - LLo["PRIOR"][xm], k1x),
                            "hybrid_minus_table_spectator_k1_25": sc_x.mean(hyb_spec - LLo["TABLE"][xm], k1x),
                            "max_abs_logit_change_on_candidates": float(np.abs(np.where(c_, xs[s] - nets_o[s][xm], 0.0)).max())}
        pen["finals"] = rows
    R["pipeline_penalty"] = pen
    R["V2_public"] = "NOT RUN: the swap plans of Amendment 1.7 (A' drawn from the index's own first-shown moves, a template slot vector of A') would need a new planning path on public rows (Amendment 5.12)"
    R["seconds"] = round(time.time() - t0, 1)
    P.write_json_atomic(f"{OUT}/result_stage_b.json", R)
    print("decision:", pub["decision"])
    for s in SEEDS:
        d = verdict_row[str(s)]["D_net_minus_table"]
        print(s, "public D", d, "own D", own["verdict_row"][str(s)]["D_net_minus_table"]["value"])
    print("DONE", f"{time.time() - t0:.0f}s", flush=True)
