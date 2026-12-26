"""SET-BELIEF Stage B, step 3: Stage A's own games, (a) how far each opposing Pokemon's shown set got by the end of
its game (every game: the selection a four-move truth makes, Amendment 5.11), and (b) a seeded quarter of the PAST-SELF games
(Amendment 7) pushed through the spectator view and read by the audit's pipeline at the pin, the three finals forwarded once
(Amendment 5.10: the pipeline's own penalty; the EXPLOSION test's E3 reads the same rows' forecast).
Incremental and resumable (a chunk that exists is skipped).

    stage_b_selfspec.py <bank dir> <stage A out dir> <stage B out dir>

Writes ``<stage B>/selfspec/chunk_<i>.npz`` / ``.json``: per game the protocol's final shown count of each opposing
species (``reach``); per spectator row of a past-self game the same per-row arrays as ``stage_b_public.py``
(``g`` = the Stage A game index); per spectator moment matched to a Stage A moment by (game, species, shown set):
``x_mom`` (the Stage A moment), ``x_row``, ``x_slot`` and per final ``x_logits_<seed>`` [M].
"""

if __name__ == "__main__":      # a script, run by path at a pin; importing it does nothing
    import os
    import runpy
    import sys

    runpy.run_path(os.path.join(sys.argv[1], "pin_boot.py"))["as_package"](sys.argv[1])
    import collections  # noqa: E402
    import json  # noqa: E402
    import time  # noqa: E402

    import numpy as np  # noqa: E402

    from main.insights.bank import bank_model as BM  # noqa: E402
    from main.insights.bank import bank_pure as P  # noqa: E402
    from main.insights.bank import ladder_pure as L  # noqa: E402
    from main.insights.bank import spec_model as SM  # noqa: E402

    A_OUT, OUT = sys.argv[2], sys.argv[3]
    GPC = 60
    SEEDS = (7371, 7372, 7373)
    D = f"{OUT}/selfspec"
    os.makedirs(D, exist_ok=True)
    t0 = time.time()
    G = json.load(open(f"{A_OUT}/index/games.json"))
    fixed = json.load(open(f"{A_OUT}/fixed.json"))
    games = BM.trace_games(fixed["min_step"])[::fixed["every_nth_game"]]
    if [(g["run"], g["step"], g["opp"], g["name"]) for g in games] != [(g["run"], g["step"], g["opp"], g["name"]) for g in G]:
        sys.exit("the banked games are not Stage A's games in Stage A's order")
    past = [i for i, g in enumerate(G) if g["opp"].startswith("sentinel")]
    SAMPLE = set(np.random.default_rng(20261225).permutation(past)[: len(past) // 4].tolist())    # Amendment 7
    Mo = np.load(f"{A_OUT}/index/moments.npz")
    by_game = collections.defaultdict(dict)
    for i in range(len(Mo["game"])):
        by_game[int(Mo["game"][i])][(int(Mo["species"][i]), tuple(int(x) for x in Mo["shown"][i] if x > 0))] = i
    n_chunks = (len(G) + GPC - 1) // GPC
    PART, PARTS = (int(x) for x in os.environ.get("STAGE_B_PART", "0/1").split("/"))
    todo = [ci for ci in range(n_chunks) if ci % PARTS == PART and not os.path.exists(f"{D}/chunk_{ci:04d}.json")]
    if os.environ.get("STAGE_B_ONLY"):                                   # a smoke: only these chunks
        todo = [ci for ci in todo if ci in {int(x) for x in os.environ["STAGE_B_ONLY"].split(",")}]
    if not todo:
        if all(os.path.exists(f"{D}/chunk_{i:04d}.json") for i in range(n_chunks)):
            open(f"{D}/DONE", "w").write(time.strftime("%Y-%m-%d %H:%M:%S\n"))
        print("nothing to do")
        sys.exit(0)

    models = {s: BM.load_final(s) for s in SEEDS}
    fe = BM.extractor(models[SEEDS[0]])
    ix = BM.obs_ix(fe)
    nm = BM.names()
    SNUM = nm["species_num"]
    BOOM = [nm["move_num"]["explosion"], nm["move_num"]["selfdestruct"]]
    ERRS = SM.refusal_types()
    from main.live.reader import LiveReader  # noqa: E402

    reader = LiveReader()
    print(f"{len(G)} games, {n_chunks} chunks, {len(todo)} to do, loaded {time.time() - t0:.0f}s", flush=True)
    for ci in todo:
        cen = collections.Counter()
        reach, R, X = {}, collections.defaultdict(list), collections.defaultdict(list)
        for gi in range(ci * GPC, min(len(G), (ci + 1) * GPC)):
            gm = games[gi]
            g = BM.read_game(gm)
            me = g["me"]
            foe = "p2" if me == "p1" else "p1"
            own = BM.record_lines(g["records"][me])
            pg = L.parse_public(own)
            reach[gi] = {str(SNUM.get(m.species, -1)): len(m.moves) for m in pg.mons[foe].values()}
            cen["games"] += 1
            if not gm["opp"].startswith("sentinel"):
                continue
            cen["past_self_games"] += 1
            if gi not in SAMPLE:
                continue
            cen["past_self_games_sampled"] += 1
            try:
                lines = SM.trace_spectator_lines(g["records"])
                rd = SM.read_seat(reader, lines, me, SM.player_name(lines, me), gm["name"])
            except ERRS as exc:
                cen[f"refused:{type(exc).__name__}"] += 1
                reader.close()
                reader = LiveReader()
                continue
            n = len(rd["obs"])
            if n == 0:
                cen["games_without_rows"] += 1
                continue
            cen["past_self_games_read"] += 1
            cen["spectator_rows"] += n
            cen["real_rows"] += len(g["obs"])
            o = P.read_opp(rd["obs"], ix)
            mom = P.first_shown_moments(o["species"], o["shown"])
            want = by_game.get(gi, {})
            hit = [(r, j, want[(sp, sh)]) for r, j, sp, sh in mom if (sp, sh) in want]
            cen["spectator_moments"] += len(mom)
            cen["stage_a_moments_of_these_games"] += len(want)
            cen["matched"] += len(hit)
            fw = SM.forward_keep(models, rd["obs"], rd["mask"], np.array([h[0] for h in hit], np.int64),
                                 np.array([h[1] for h in hit], np.int64), BOOM)
            R["g"].append(np.full(n, gi, np.int32))
            for k in ("pos", "turn", "forced", "placeholder"):
                R[k].append(rd[k])
            R["species"].append(o["species"].astype(np.int16))
            R["shown"].append(o["shown"].astype(np.int16))
            R["hp"].append(o["hp"].astype(np.float32))
            R["active"].append(o["active"].astype(np.int8))
            for s in SEEDS:
                R[f"intent_{s}"].append(fw[s]["intent"].astype(np.float16))
                R[f"seat_nums_{s}"].append(fw[s]["seat_nums"].astype(np.int16))
                R[f"seat_on_{s}"].append(fw[s]["seat_on"])
                R[f"boom_{s}"].append(fw[s]["boom"].astype(np.float32))
            base = sum(len(v) for v in R["pos"][:-1])
            for t, (r, j, mi) in enumerate(hit):
                X["x_mom"].append(mi)
                X["x_row"].append(base + r)
                X["x_slot"].append(j)
                for s in SEEDS:
                    X[f"x_logits_{s}"].append(fw[s]["keep"][t])
        arrays = {k: np.concatenate(v) for k, v in R.items()}
        arrays.update({k: np.array(v) for k, v in X.items()})
        np.savez_compressed(f"{D}/chunk_{ci:04d}.tmp.npz", **arrays)
        os.replace(f"{D}/chunk_{ci:04d}.tmp.npz", f"{D}/chunk_{ci:04d}.npz")
        P.write_json_atomic(f"{D}/chunk_{ci:04d}.json", {"chunk": ci, "reach": reach, "counts": dict(sorted(cen.items())),
                                                         "seconds": round(time.time() - t0, 1)})
        print(f"chunk {ci}", dict(cen), f"{time.time() - t0:.0f}s", flush=True)

    if all(os.path.exists(f"{D}/chunk_{i:04d}.json") for i in range(n_chunks)):
        open(f"{D}/DONE", "w").write(time.strftime("%Y-%m-%d %H:%M:%S\n"))
    print("DONE", f"{time.time() - t0:.0f}s", flush=True)
