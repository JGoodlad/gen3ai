"""SET-BELIEF Stage B, step 2: public games dated on or after the cut-off, read through the audit's spectator
pipeline at the pin, the three finals forwarded ONCE. Incremental and resumable (a chunk that exists is skipped).

    stage_b_public.py <bank dir> <stage A out dir> <stage B out dir> [cut-off day, default 2026-12-01]

Every seat of every rated log dated on or after the cut-off, whatever the ratings (Amendment 6: the score selects
the decision's seats, those whose OPPOSING player, whose sets are scored, is rated 1500+). Writes ``<stage B>/public/chunk_<i>.npz`` and
``chunk_<i>.json``:

* per row of a read seat: ``r_seat`` (index into the chunk's seats), ``pos``, ``turn``, ``forced``, the opposing
  slots' ``species`` / ``shown`` / ``hp`` / ``active`` as the observation holds them, and per final the flat-intent
  shares (``intent_<seed>``, ``seat_nums_<seed>``, ``seat_on_<seed>``) and the belief logits of Explosion and
  Self-Destruct for every opposing slot (``boom_<seed>``): what the EXPLOSION test's E3 reads, so nothing is
  forwarded twice;
* per moment (the first row a (Pokemon, shown set of 1-3 moves) is in a seat's rows): ``m_row``, ``m_slot``,
  ``m_species``, ``m_k``, ``m_shown`` [3], the protocol's final shown moves ``m_final`` [8] and the truth code
  ``m_code`` (``spec_model.moment_truth``), and per final the belief logits ``m_logits_<seed>`` [M];
* the observation of every moment row (``m_obs``), for a later swap.
"""

if __name__ == "__main__":      # a script, run by path at a pin; importing it does nothing
    import os
    import runpy
    import sys

    runpy.run_path(os.path.join(sys.argv[1], "pin_boot.py"))["as_package"](sys.argv[1])
    import collections  # noqa: E402
    import glob  # noqa: E402
    import time  # noqa: E402

    import numpy as np  # noqa: E402

    from main.insights.bank import bank_model as BM  # noqa: E402
    from main.insights.bank import bank_pure as P  # noqa: E402
    from main.insights.bank import ladder_pure as L  # noqa: E402
    from main.insights.bank import spec_model as SM  # noqa: E402

    A_OUT, OUT = sys.argv[2], sys.argv[3]
    CUT = sys.argv[4] if len(sys.argv) > 4 else "2026-12-01"
    if len(CUT) != 10 or not CUT.startswith("20"):
        sys.exit(f"the cut-off must be a day (YYYY-MM-DD), not {CUT!r}")
    LPC = 60                                                       # logs a chunk
    SEEDS = (7371, 7372, 7373)
    BANK = os.path.join(os.path.dirname(BM.models_dir()), "replays", "showdown", "gen3ou")
    PD = f"{OUT}/public"
    os.makedirs(PD, exist_ok=True)
    t0 = time.time()
    logs = []
    for d in sorted(x for x in os.listdir(BANK) if os.path.isdir(os.path.join(BANK, x)) and x >= CUT):
        logs.extend(sorted(glob.glob(os.path.join(BANK, d, "*.log"))))
    P.write_json_atomic(f"{PD}/plan.json", {"cut_off": CUT, "logs": len(logs), "logs_a_chunk": LPC, "min_rating": None,
                                            "first": logs[0] if logs else None, "last": logs[-1] if logs else None})
    n_chunks = (len(logs) + LPC - 1) // LPC
    if all(os.path.exists(f"{PD}/chunk_{i:04d}.json") for i in range(n_chunks)):
        print("every chunk exists")
        open(f"{PD}/DONE", "w").write(time.strftime("%Y-%m-%d %H:%M:%S\n"))
        sys.exit(0)

    models = {s: BM.load_final(s) for s in SEEDS}
    fe = BM.extractor(models[SEEDS[0]])
    ix = BM.obs_ix(fe)
    nm = BM.names()
    tab = BM.prior_tables(fe)
    ref = np.load(f"{A_OUT}/index/prior_table.npz")
    if not (np.array_equal(ref["logits"], tab["logits"]) and np.array_equal(ref["legal"], tab["legal"])):
        sys.exit("the prior table differs from Stage A's")
    SN, MNUM, HP = nm["species_name"], nm["move_num"], int(tab["hp_num"])
    BOOM = [MNUM["explosion"], MNUM["selfdestruct"]]
    ERRS = SM.refusal_types()
    print(f"{len(logs)} logs, {n_chunks} chunks, models loaded {time.time() - t0:.0f}s", flush=True)

    from main.live.reader import LiveReader  # noqa: E402

    reader = LiveReader()
    MAX_CHUNKS = int(os.environ.get("STAGE_B_MAX_CHUNKS", n_chunks))       # a smoke reads only the first chunks
    PART, PARTS = (int(x) for x in os.environ.get("STAGE_B_PART", "0/1").split("/"))   # two processes: 0/2 and 1/2
    for ci in range(min(n_chunks, MAX_CHUNKS)):
        if ci % PARTS != PART:
            continue
        name = f"chunk_{ci:04d}"
        if os.path.exists(f"{PD}/{name}.json"):
            continue
        cen = collections.Counter()
        seats, R, Mm = [], collections.defaultdict(list), collections.defaultdict(list)
        for path in logs[ci * LPC:(ci + 1) * LPC]:
            cen["logs"] += 1
            with open(path, encoding="utf-8", errors="replace") as fh:
                lines = SM.public_lines(fh.read())
            g = L.parse_public(lines)
            if not g.rated:
                cen["logs_unrated"] += 1
                continue
            for seat in ("p1", "p2"):
                other = "p2" if seat == "p1" else "p1"
                r_lab = g.players.get(other, {}).get("rating")
                r_view = g.players.get(seat, {}).get("rating")
                try:
                    rd = SM.read_seat(reader, lines, seat, SM.player_name(lines, seat), path)
                except ERRS as exc:
                    cen[f"refused:{type(exc).__name__}"] += 1
                    reader.close()
                    reader = LiveReader()
                    continue
                n = len(rd["obs"])
                if n == 0:
                    cen["seats_without_rows"] += 1
                    continue
                if rd["obs"].shape[1] != ix.total_dim:
                    sys.exit("a spectator row has the wrong width")
                cen["seats_read"] += 1
                si = len(seats)
                final = None if g.species_twice(other) else g.final_shown(other)
                cen["seats_scored_side_species_twice"] += int(final is None)
                seats.append({"path": path, "seat": seat, "r_lab": r_lab, "r_view": r_view, "rows": n, "turns": g.turns,
                              "species_twice": final is None,
                              "reach": {sp: len(mv) for sp, mv in (final or {}).items()}})
                o = P.read_opp(rd["obs"], ix)
                mom = P.first_shown_moments(o["species"], o["shown"])
                mr = np.array([m[0] for m in mom], np.int64)
                ms = np.array([m[1] for m in mom], np.int64)
                fw = SM.forward_keep(models, rd["obs"], rd["mask"], mr, ms, BOOM)
                R["r_seat"].append(np.full(n, si, np.int32))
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
                for t, (r, j, sp, sh) in enumerate(mom):
                    fin = None if final is None else final.get(SN.get(sp))
                    nums, code = SM.moment_truth(sp, fin, sh, MNUM, HP)
                    cen[f"moments_code_{code}"] += 1
                    Mm["m_seat"].append(si)
                    Mm["m_row"].append(r)
                    Mm["m_slot"].append(j)
                    Mm["m_species"].append(sp)
                    Mm["m_k"].append(len(sh))
                    Mm["m_shown"].append(list(sh) + [0] * (3 - len(sh)))
                    Mm["m_final"].append((nums + [0] * 8)[:8])
                    Mm["m_code"].append(code)
                    Mm["m_obs"].append(rd["obs"][r])
                    for s in SEEDS:
                        Mm[f"m_logits_{s}"].append(fw[s]["keep"][t])
            if cen["logs"] % 20 == 0:
                print(name, dict(cen), f"{time.time() - t0:.0f}s", flush=True)
        arrays = {k: np.concatenate(v) for k, v in R.items()}
        arrays.update({k: np.array(v) for k, v in Mm.items()})
        if "m_obs" in arrays:
            arrays["m_obs"] = arrays["m_obs"].astype(np.float32)
        np.savez_compressed(f"{PD}/{name}.tmp.npz", **arrays)
        os.replace(f"{PD}/{name}.tmp.npz", f"{PD}/{name}.npz")
        P.write_json_atomic(f"{PD}/{name}.json", {"chunk": ci, "seats": seats, "counts": dict(sorted(cen.items())),
                                                  "rows": int(len(arrays.get("pos", []))), "moments": int(len(arrays.get("m_row", []))),
                                                  "seconds": round(time.time() - t0, 1)})
        print(name, "rows", len(arrays.get("pos", [])), "moments", len(arrays.get("m_row", [])), dict(cen), f"{time.time() - t0:.0f}s", flush=True)

    if all(os.path.exists(f"{PD}/chunk_{i:04d}.json") for i in range(n_chunks)):
        open(f"{PD}/DONE", "w").write(time.strftime("%Y-%m-%d %H:%M:%S\n"))
    print("DONE", f"{time.time() - t0:.0f}s", flush=True)
