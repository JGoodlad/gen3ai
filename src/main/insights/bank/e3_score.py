"""E3 of the EXPLOSION test: the forecast against people, a table (no class), read from the rows SET-BELIEF Stage B
forwarded (no new forward), with past selves pushed through the same spectator view beside it.

    e3_score.py <bank dir> <set-belief out dir> <explosion out dir>

Writes ``<explosion out>/result_e3.json``. Amendment 3 (item 7) of the Explosion rule defines every choice.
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
    from main.insights.bank import boom_pure as B  # noqa: E402

    A_OUT, OUT = sys.argv[2], sys.argv[3]
    SB = f"{A_OUT}/stage_b"
    SEEDS = (7371, 7372, 7373)
    t0 = time.time()
    nm = BM.names()
    SNUM, SN, MNUM = nm["species_num"], nm["species_name"], nm["move_num"]
    BOOMN = [MNUM["explosion"], MNUM["selfdestruct"]]
    SH = json.load(open(f"{OUT}/e1/shares.json"))
    SMOG = {int(k): v for k, v in SH["smogon"].items()}
    HPL = ("above 67 %", "34-67 %", "below 34 %")


    def read_rows(paths):
        parts = [dict(np.load(p)) for p in paths]
        parts = [q for q in parts if "pos" in q]
        return {k: np.concatenate([q[k] for q in parts]) for k in parts[0] if not k.startswith(("m_", "x_"))}


    def per_row(d):
        """F (the forecast share of the seats holding the move), the belief at the active slot, its species and HP band."""
        n = len(d["turn"])
        act = d["active"].astype(np.int64)
        ar = np.arange(n)
        out = {"sp": d["species"][ar, act].astype(np.int64),
               "hpb": np.array([B.hp_band(float(x)) for x in d["hp"][ar, act]])}
        for s in SEEDS:
            sn, so = d[f"seat_nums_{s}"].astype(np.int64), d[f"seat_on_{s}"].astype(bool)
            k = sn.shape[1]
            it = d[f"intent_{s}"].astype(np.float64)
            out[f"F{s}"] = (it[:, :k] * (so & np.isin(sn, BOOMN))).sum(1)
            b = d[f"boom_{s}"][ar, act].astype(np.float64)
            out[f"bel{s}"] = 1 - (1 - P.sigmoid(b[:, 0])) * (1 - P.sigmoid(b[:, 1]))
        return out


    def stats(v, sel, game):
        return P.num(P.boot_mean(v[sel], game[sel]), rows=int(sel.sum()), games=int(len(np.unique(game[sel])))) if sel.any() else None


    def table(X, sel, game, used):
        out = {"rows": int(sel.sum()), "games": int(len(np.unique(game[sel]))) if sel.any() else 0}
        if not sel.any():
            return out
        out["U"] = stats(used.astype(float), sel, game)
        for s in SEEDS:
            F = X[f"F{s}"]
            out[str(s)] = {"F": stats(F, sel, game), "belief": stats(X[f"bel{s}"], sel, game),
                           "F_quantiles_50_90_99_max": [float(q) for q in np.quantile(F[sel], [0.5, 0.9, 0.99, 1.0])],
                           "share_F_at_least_0.05": float((F[sel] >= 0.05).mean()),
                           "F_on_turns_used": float(F[sel & used].mean()) if (sel & used).any() else None,
                           "F_on_turns_not_used": float(F[sel & ~used].mean()) if (sel & ~used).any() else None,
                           "belief_on_turns_used": float(X[f"bel{s}"][sel & used].mean()) if (sel & used).any() else None}
        return out


    R = {"schema": "explosion_e3_v1", "written": time.strftime("%Y-%m-%d %H:%M:%S %Z"), "rule": f"{OUT}/VERDICT_RULE.md (Amendment 3.7)",
         "source_rows": SB, "intervals": "95 %, 2,000 seeded resamples of games"}

    # ---------------------------------------------------------------------------------------------- people (December, Stage B rows)
    seats, parts = [], []
    for f in sorted(glob.glob(f"{SB}/public/chunk_*.json")):
        q = dict(np.load(f[:-5] + ".npz"))
        if "pos" in q:
            q["r_seat"] = q["r_seat"] + len(seats)                   # a chunk's seat index is local to the chunk
            parts.append({k: v for k, v in q.items() if not k.startswith("m_")})
        seats.extend(json.load(open(f))["seats"])
    d = {k: np.concatenate([q[k] for q in parts]) for k in parts[0]}
    if int(d["r_seat"].max()) + 1 != len(seats):
        sys.exit("the rows and the seats do not line up")
    X = per_row(d)
    n = len(d["turn"])
    used = np.zeros(n, dtype=bool)
    joined = np.zeros(n, dtype=bool)
    cen = collections.Counter()
    by_seat = collections.defaultdict(list)
    for i, s in enumerate(d["r_seat"]):
        by_seat[int(s)].append(i)
    cache = {}
    for si, rows in by_seat.items():
        st = seats[si]
        other = "p2" if st["seat"] == "p1" else "p1"
        if st["path"] not in cache:
            cache.clear()
            with open(st["path"], encoding="utf-8", errors="replace") as fh:
                cache[st["path"]] = B.walk_turns(fh.read().split("\n"))
        rec = {r.turn: r for r in cache[st["path"]] if r.side == other}
        for i in rows:
            if d["forced"][i]:
                continue
            r = rec.get(int(d["turn"][i]))
            if r is None:
                cen["turn_rows_without_a_turn_record"] += 1
                continue
            if SNUM.get(r.species, -2) != int(X["sp"][i]):
                cen["turn_rows_active_species_differs"] += 1
                continue
            joined[i] = True
            used[i] = r.used
    cen["turn_rows_joined"] = int(joined.sum())
    game = np.unique(np.array([s["path"] for s in seats]), return_inverse=True)[1][d["r_seat"]]
    rl = np.array([-1 if s["r_lab"] is None else s["r_lab"] for s in seats])[d["r_seat"]]
    c20 = np.array([SMOG.get(int(x), 0.0) >= 0.20 for x in X["sp"]])
    ppl = {"counts": dict(cen)}
    for pop, ps in (("1500+", rl >= 1500), ("all_rated", np.ones(n, bool))):
        base = joined & ps
        ppl[pop] = {"i_turns_it_was_then_used": table(X, base & used, game, used),
                    "ii_every_turn_of_a_species_with_share_0.2": table(X, base & c20, game, used),
                    "ii_by_hp_band": {HPL[b]: table(X, base & c20 & (X["hpb"] == b), game, used) for b in range(3)},
                    "ii_named_species": {sp: table(X, base & (X["sp"] == SNUM[sp]), game, used)
                                         for sp in ("snorlax", "metagross", "forretress", "gengar", "claydol", "cloyster", "weezing", "regirock", "steelix", "exeggutor")}}
    R["people"] = ppl
    print(f"people {time.time() - t0:.0f}s", flush=True)

    # ---------------------------------------------------------------------------------------------- past selves, spectator view
    G = json.load(open(f"{A_OUT}/index/games.json"))
    fixed = json.load(open(f"{A_OUT}/fixed.json"))
    games = BM.trace_games(fixed["min_step"])[::fixed["every_nth_game"]]
    e = read_rows(sorted(glob.glob(f"{SB}/selfspec/chunk_*.npz")))
    Y = per_row(e)
    m = len(e["turn"])
    used2 = np.zeros(m, dtype=bool)
    carrier = np.zeros(m, dtype=bool)
    joined2 = np.zeros(m, dtype=bool)
    cen2 = collections.Counter()
    gl = collections.defaultdict(list)
    for i, g in enumerate(e["g"]):
        gl[int(g)].append(i)
    for gi, rows in gl.items():
        g = BM.read_game(games[gi])
        me = g["me"]
        foe = "p2" if me == "p1" else "p1"
        carriers = {SNUM.get(sp, -1) for sp, mv in g["teams"].get(foe, []) if {"explosion", "selfdestruct"} & {P.fold_hp(x) for x in mv}}
        rec = {r.turn: r for r in B.walk_turns(BM.record_lines(g["records"][me])) if r.side == foe}
        for i in rows:
            if e["forced"][i]:
                continue
            r = rec.get(int(e["turn"][i]))
            if r is None or SNUM.get(r.species, -2) != int(Y["sp"][i]):
                cen2["turn_rows_not_joined"] += 1
                continue
            joined2[i] = True
            used2[i] = r.used
            carrier[i] = int(Y["sp"][i]) in carriers
    cen2["turn_rows_joined"] = int(joined2.sum())
    g2 = e["g"].astype(np.int64)
    base2 = joined2 & carrier
    R["past_selves_spectator"] = {"counts": dict(cen2), "games": int(len(gl)),
                                  "iii_true_carrier_turns": table(Y, base2, g2, used2),
                                  "iii_by_hp_band": {HPL[b]: table(Y, base2 & (Y["hpb"] == b), g2, used2) for b in range(3)},
                                  "iii_turns_it_was_then_used": table(Y, base2 & used2, g2, used2),
                                  "ii_like_people_every_turn_of_a_species_with_share_0.2": table(
                                      Y, joined2 & np.array([SMOG.get(int(x), 0.0) >= 0.20 for x in Y["sp"]]), g2, used2)}
    R["seconds"] = round(time.time() - t0, 1)
    P.write_json_atomic(f"{OUT}/result_e3.json", R)
    print("DONE", f"{time.time() - t0:.0f}s", flush=True)
