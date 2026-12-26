"""SET-BELIEF Stage B, the addenda of the rule's Amendment 8 (no forward): NET against PRIOR paired on the guard and on
the four-move rows by k for every species; and k = 0, where only TABLE (S empty) against PRIOR can be scored.

    stage_b_addenda.py <bank dir> <stage A out dir> <stage B out dir>

Writes ``<stage B>/result_stage_b_addenda.json``.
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

    from main.insights.bank import bank_pure as P  # noqa: E402
    from main.insights.bank import ladder_pure as L  # noqa: E402

    A_OUT, OUT = sys.argv[2], sys.argv[3]
    SEEDS = (7371, 7372, 7373)
    t0 = time.time()
    tab = dict(np.load(f"{A_OUT}/index/prior_table.npz"))
    M = tab["probs"].shape[1]
    HPF = tab["hp_family"]
    table = L.LadderTable.load(f"{OUT}/ladder_table.npz")

    seats, Mp, Rw = [], collections.defaultdict(list), collections.defaultdict(list)
    for f in sorted(glob.glob(f"{OUT}/public/chunk_*.json")):
        j = json.load(open(f))
        z = np.load(f[:-5] + ".npz")
        base = len(seats)
        seats.extend(j["seats"])
        if "m_row" not in z.files:
            continue
        Mp["seat"].append(z["m_seat"] + base)
        for k in ("m_species", "m_k", "m_shown", "m_final", "m_code"):
            Mp[k].append(z[k])
        for s in SEEDS:
            Mp[f"x{s}"].append(z[f"m_logits_{s}"].astype(np.float64))
        Rw["seat"].append(z["r_seat"] + base)
        Rw["species"].append(z["species"])
        Rw["shown"].append(z["shown"])
    Mp = {k: np.concatenate(v) for k, v in Mp.items()}
    Rw = {k: np.concatenate(v) for k, v in Rw.items()}
    path_of = np.array([s["path"] for s in seats])
    gidx = np.unique(path_of, return_inverse=True)[1]
    rlab_seat = np.array([-1 if s["r_lab"] is None else s["r_lab"] for s in seats])


    def arrays(species, shown_rows, final_rows):
        n = len(species)
        ar = np.arange(n)
        sh = np.zeros((n, M), dtype=bool)
        for c in range(shown_rows.shape[1]):
            v = shown_rows[:, c] > 0
            sh[ar[v], shown_rows[v, c]] = True
        fin = np.zeros((n, M), dtype=bool)
        for c in range(final_rows.shape[1]):
            v = final_rows[:, c] > 0
            fin[ar[v], final_rows[v, c]] = True
        cand = tab["legal"][species] & ~HPF[None] & ~sh
        return cand, fin, tab["probs"][species]


    def mean(v, sel, game):
        if not sel.any():
            return {"value": None, "lo": None, "hi": None, "moments": 0, "games": 0}
        return P.num(P.boot_mean(v[sel], game[sel]), moments=int(sel.sum()), games=len(np.unique(game[sel])))


    def later_mean(later, has, share=None, logits=None):
        with np.errstate(divide="ignore", invalid="ignore"):
            lg = np.log(share) if logits is None else -np.logaddexp(0.0, -logits)
        s = np.where(later, lg, 0.0).sum(1)
        return np.where(has, s / np.maximum(later.sum(1), 1), 0.0)


    def ll_sum(cand, y, share=None, logits=None):
        with np.errstate(divide="ignore", invalid="ignore"):
            v = P.bernoulli_ll(share, y) if logits is None else P.bernoulli_ll_logits(logits, y)
            return np.where(cand, v, 0.0).sum(1)


    # ---------------------------------------------------------------------------------------------- 1. NET - PRIOR
    sp, kk, code, seat = Mp["m_species"], Mp["m_k"], Mp["m_code"], Mp["seat"]
    game = gidx[seat]
    dec = rlab_seat[seat] >= 1500
    cand, fin, p0 = arrays(sp, Mp["m_shown"], Mp["m_final"])
    later = fin & cand & np.isin(code, (0, 2))[:, None]
    has = later.any(1)
    G = {"PRIOR": later_mean(later, has, p0), **{s: later_mean(later, has, logits=Mp[f"x{s}"]) for s in SEEDS}}
    y4 = fin & cand & (code == 0)[:, None]
    LL = {"PRIOR": ll_sum(cand, y4, p0), **{s: ll_sum(cand, y4, logits=Mp[f"x{s}"]) for s in SEEDS}}
    out1 = {"guard_net_minus_prior": {}, "four_move_rows_net_minus_prior_every_species": {}}
    for pop, psel in (("1500+", dec), ("all_rated", np.ones(len(sp), bool))):
        for who, wsel in (("every_pokemon", np.isin(code, (0, 2))), ("did_not_reach_four", code == 2)):
            d = {}
            for kname, ksel in (("pooled", np.ones(len(sp), bool)), ("k1", kk == 1), ("k2", kk == 2), ("k3", kk == 3)):
                sel = has & psel & wsel & ksel
                d[kname] = {"moments": int(sel.sum()), **{str(s): mean(G[s] - G["PRIOR"], sel, game) for s in SEEDS},
                            "PRIOR_mean_log_share": mean(G["PRIOR"], sel, game)}
            out1["guard_net_minus_prior"][f"{pop} / {who}"] = d
        d = {}
        for kname, ksel in (("k1", kk == 1), ("k2", kk == 2), ("k3", kk == 3)):
            sel = (code == 0) & psel & ksel
            d[kname] = {str(s): mean(LL[s] - LL["PRIOR"], sel, game) for s in SEEDS}
        out1["four_move_rows_net_minus_prior_every_species"][pop] = d
    print(f"1 done {time.time() - t0:.0f}s", flush=True)

    # ---------------------------------------------------------------------------------------------- 2. k = 0
    final_of = {}                                   # (seat, species) -> (final nums, code) from the seat's moments
    for i in range(len(sp)):
        key = (int(seat[i]), int(sp[i]))
        if key not in final_of or code[i] == 0:
            final_of[key] = (Mp["m_final"][i], int(code[i]))
    k0 = []
    seen = set()
    rsp, rsh, rseat = Rw["species"], Rw["shown"], Rw["seat"]
    for r in range(len(rsp)):
        for j in range(rsp.shape[1]):
            s_ = int(rsp[r, j])
            if s_ <= 0 or (rsh[r, j] > 0).any():
                continue
            key = (int(rseat[r]), s_)
            if key in seen:
                continue
            seen.add(key)
            k0.append(key)
    cen = collections.Counter(k0_first_rows=len(k0))
    rows = [(st, s_) + final_of[(st, s_)] for st, s_ in k0 if (st, s_) in final_of]
    cen["with_a_later_moment"] = len(rows)
    if rows:
        st0 = np.array([r[0] for r in rows])
        sp0 = np.array([r[1] for r in rows])
        fin0 = np.stack([r[2] for r in rows])
        code0 = np.array([r[3] for r in rows])
        c0, f0, pp0 = arrays(sp0, np.zeros((len(rows), 1), np.int64), fin0)
        pt0 = np.stack([table.prob(int(s_), [], pp0[i]) for i, s_ in enumerate(sp0)])
        cond0 = np.array([table.has_table(int(s_)) for s_ in sp0])
        g0 = gidx[st0]
        d0 = rlab_seat[st0] >= 1500
        y0 = f0 & c0 & (code0 == 0)[:, None]
        lat0 = f0 & c0 & np.isin(code0, (0, 2))[:, None]
        has0 = lat0.any(1)
        LT, LP = ll_sum(c0, y0, pt0), ll_sum(c0, y0, pp0)
        GT, GP = later_mean(lat0, has0, pt0), later_mean(lat0, has0, pp0)
        out2 = {"NET": "NOT SCORED: the k = 0 rows' observations and full beliefs were not kept (Amendment 8.2); no new forward",
                "counts": dict(cen), "four_move_truth_units": int((code0 == 0).sum()), "table_has_a_table_share": float(cond0.mean())}
        for pop, psel in (("1500+", d0), ("all_rated", np.ones(len(rows), bool))):
            s4 = psel & (code0 == 0)
            sg = psel & has0
            out2[pop] = {"four_move_truth": {"table_minus_prior": mean(LT - LP, s4, g0), "LL_TABLE": mean(LT, s4, g0), "LL_PRIOR": mean(LP, s4, g0)},
                         "later_shown": {"table_minus_prior": mean(GT - GP, sg, g0), "TABLE": mean(GT, sg, g0), "PRIOR": mean(GP, sg, g0)}}
    else:
        out2 = {"counts": dict(cen)}
    P.write_json_atomic(f"{OUT}/result_stage_b_addenda.json", {"schema": "set_belief_stage_b_addenda_v1", "rule": "VERDICT_RULE.md Amendment 8",
                                                                 "written": time.strftime("%Y-%m-%d %H:%M:%S %Z"),
                                                                 "net_minus_prior": out1, "k0": out2, "seconds": round(time.time() - t0, 1)})
    print("DONE", f"{time.time() - t0:.0f}s", flush=True)
