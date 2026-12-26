"""The SWITCH test, step 1: every decision row of the public games and of the control, built through the spectator
pipeline at the pin and forwarded once by the three finals (the rule's Amendment 1, items 1, 5 and 6).

    switch_rows.py <bank dir> <set-belief out dir> <switch out dir> public|selfspec

Incremental and resumable: a chunk that exists is skipped; ``$MAX_MIN`` minutes after its start the step ends
between two chunks (exit 0, no ``DONE`` file). ``$ONLY`` = a comma list of chunks (a smoke).

``<switch out dir>/<source>/chunk_<i>.npz`` + ``.json``; the chunks and their games are SET-BELIEF Stage B's:

* per row: ``r_seat`` (index into the chunk's ``seats``), ``pos``, ``turn``, ``forced``, ``placeholder``, ``mask``, the
  whole observation ``obs``, the reader's opponent label ``label`` (kind, num, slot, species), and per final the masked
  action shares ``act_<seed>`` [11], the win chance ``win_<seed>`` and the flat-intent shares ``intent_<seed>`` [14];
* the control alone, for the trainee's seat: the REAL rows (``f_seat``, ``f_turn``, ``f_forced``) with ``f_act_<seed>`` and
  ``f_win_<seed>``; and ``lines/<game>.txt.gz``, the merged public log the seats were read from.

Guard: Stage B stored the forecast of the same rows; a row whose forecast differs by more than float16 rounding stops
the run.
"""

if __name__ == "__main__":      # a script, run by path at a pin; importing it does nothing
    import os
    import runpy
    import sys

    runpy.run_path(os.path.join(sys.argv[1], "pin_boot.py"))["as_package"](sys.argv[1])
    import collections  # noqa: E402
    import gzip  # noqa: E402
    import json  # noqa: E402
    import time  # noqa: E402

    import numpy as np  # noqa: E402
    import torch  # noqa: E402

    from main.insights.bank import bank_model as BM  # noqa: E402
    from main.insights.bank import bank_pure as P  # noqa: E402
    from main.insights.bank import ladder_pure as L  # noqa: E402
    from main.insights.bank import spec_model as SM  # noqa: E402

    A_OUT, OUT, MODE = sys.argv[2], sys.argv[3], sys.argv[4]
    if MODE not in ("public", "selfspec"):
        sys.exit("the source must be public or selfspec")
    SEEDS = (7371, 7372, 7373)
    SB, D = f"{A_OUT}/stage_b/{MODE}", f"{OUT}/{MODE}"
    os.makedirs(f"{D}/lines" if MODE == "selfspec" else D, exist_ok=True)
    t0 = time.time()
    MAX_S = 60.0 * float(os.environ.get("MAX_MIN", "40"))
    if not os.path.exists(f"{SB}/DONE"):
        sys.exit("Stage B's rows are not complete")
    chunks = sorted(f[6:10] for f in os.listdir(SB) if f.startswith("chunk_") and f.endswith(".json"))
    only = os.environ.get("ONLY")
    todo = [c for c in chunks if not os.path.exists(f"{D}/chunk_{c}.json") and (not only or c in only.split(","))]


    def finish() -> None:
        if all(os.path.exists(f"{D}/chunk_{c}.json") for c in chunks):
            with open(f"{D}/DONE", "w") as fh:
                fh.write(time.strftime("%Y-%m-%d %H:%M:%S\n"))
            print("every chunk exists", flush=True)


    if not todo:
        finish()
        sys.exit(0)
    models = {s: BM.load_final(s) for s in SEEDS}
    ERRS = SM.refusal_types()

    from agents.model.flat_intent import flat_width  # noqa: E402
    from main.live.reader import LiveReader  # noqa: E402
    from main.x50_r1 import extract as E  # noqa: E402
    from main.x50_r1.points import decision_points  # noqa: E402


    def choices(obs, mask, batch=256):
        """Each final over the rows: masked action shares, win chance, flat-intent shares."""
        out = {}
        for s, pm in models.items():
            pol = pm._policy
            fe = pol.features_extractor
            a, w, it = [], [], []
            for lo in range(0, len(obs), batch):
                mt = torch.as_tensor(mask[lo: lo + batch])
                with torch.no_grad():
                    lg = pol.get_distribution(pm._pin(torch.as_tensor(obs[lo: lo + batch]), mt)).distribution.logits.float()
                    a.append(torch.softmax(torch.where(mt, lg, torch.full_like(lg, -1e8)), 1).numpy().copy())
                    w.append(torch.sigmoid(fe.last_win_prob_logits[:, 0].float()).numpy().copy())
                    it.append(torch.softmax(fe.last_flat_intent_logits.float(), -1).numpy().copy())
                    if int(fe.last_flat_intent.k) != 6 or it[-1].shape[1] != flat_width(6):
                        sys.exit("the flat forecast is not 6 seats wide")
            out[s] = {"act": np.concatenate(a), "win": np.concatenate(w), "intent": np.concatenate(it)}
        return out


    def read_seat(lines, seat, key):
        """``spec_model.read_seat`` with the reader's opponent labels kept."""
        pts = decision_points(list(lines), seat)
        name = SM.player_name(lines, seat)
        rd = E.read_spectator(reader, lines, seat, name, points=pts)
        n = len(rd.rows)
        if n:
            k = E.guard_index(key, seat, n)
            E.prefix_guard(reader, lines, seat, name, pts, k, rd.rows[k])
        return rd


    def add_seat(R, rd, si, stored):
        obs, mask = np.stack(rd.rows).astype(np.float32), np.stack(rd.masks).astype(bool)
        n = len(obs)
        fw = choices(obs, mask)
        if stored is not None:
            if len(stored["turn"]) != n or not np.array_equal(stored["turn"], np.array(rd.turn)):
                sys.exit(f"seat {si}: {n} rows, Stage B stored {len(stored['turn'])}")
            for s in SEEDS:
                cen["max_forecast_difference_1e6"] = max(cen["max_forecast_difference_1e6"], int(1e6 * float(
                    np.abs(stored[f"intent_{s}"].astype(np.float64) - fw[s]["intent"].astype(np.float16).astype(np.float64)).max())))
            if cen["max_forecast_difference_1e6"] > 1000:
                sys.exit("the forecast is not Stage B's")
        R["r_seat"].append(np.full(n, si, np.int32))
        R["pos"].append(np.array(rd.pos, np.int32))
        R["turn"].append(np.array(rd.turn, np.int32))
        R["forced"].append(np.array(rd.forced, bool))
        R["placeholder"].append(np.array(rd.placeholder, bool))
        R["mask"].append(mask)
        R["obs"].append(obs)
        R["label"].append(rd.labels()[0].astype(np.int16))
        for s in SEEDS:
            for k in ("act", "win", "intent"):
                R[f"{k}_{s}"].append(fw[s][k].astype(np.float32))
        return n


    reader = LiveReader()
    G = json.load(open(f"{A_OUT}/index/games.json")) if MODE == "selfspec" else None
    fixed = json.load(open(f"{A_OUT}/fixed.json"))
    games = BM.trace_games(fixed["min_step"])[::fixed["every_nth_game"]] if MODE == "selfspec" else None
    if MODE == "selfspec" and [(g["run"], g["step"], g["opp"], g["name"]) for g in games] != [(g["run"], g["step"], g["opp"], g["name"]) for g in G]:
        sys.exit("the banked games are not Stage A's games in Stage A's order")
    print(f"{MODE}: {len(chunks)} chunks, {len(todo)} to do, loaded {time.time() - t0:.0f}s", flush=True)
    for c in todo:
        if time.time() - t0 > MAX_S:
            print(f"time: stopped before chunk {c}", flush=True)
            break
        cen = collections.Counter()
        cen["max_forecast_difference_1e6"] = 0
        meta = json.load(open(f"{SB}/chunk_{c}.json"))
        old = dict(np.load(f"{SB}/chunk_{c}.npz"))
        seats, R = [], collections.defaultdict(list)
        if MODE == "public":
            texts = {}
            for oi, st in enumerate(meta["seats"]):
                if st["path"] not in texts:
                    texts.clear()
                    with open(st["path"], encoding="utf-8", errors="replace") as fh:
                        texts[st["path"]] = SM.public_lines(fh.read())
                lines = texts[st["path"]]
                rd = read_seat(lines, st["seat"], st["path"])           # Stage B refused no seat: an error here is news
                k = old["r_seat"] == oi
                n = add_seat(R, rd, len(seats), {x: old[x][k] for x in ("turn", *(f"intent_{s}" for s in SEEDS))})
                pl = L.parse_public(lines).players
                seats.append({"path": st["path"], "seat": st["seat"], "r_view": st["r_view"], "r_foe": st["r_lab"], "rows": n,
                              "name": pl.get(st["seat"], {}).get("name")})
                cen["seats"] += 1
        else:
            for gi in sorted({int(x) for x in old.get("g", [])}):
                gm = games[gi]
                g = BM.read_game(gm)
                me = g["me"]
                foe = "p2" if me == "p1" else "p1"
                lines = SM.trace_spectator_lines(g["records"])
                with gzip.open(f"{D}/lines/{gi:05d}.txt.gz", "wt", encoding="utf-8") as fh:
                    fh.write("\n".join(lines))
                cen["games"] += 1
                for seat in (me, foe):
                    try:
                        rd = read_seat(lines, seat, gm["name"])
                    except ERRS as exc:
                        if seat == me:
                            raise                                        # Stage B read this one
                        cen[f"past_self_seat_refused:{type(exc).__name__}"] += 1
                        reader.close()
                        reader = LiveReader()
                        continue
                    k = old["g"] == gi
                    n = add_seat(R, rd, len(seats), {x: old[x][k] for x in ("turn", *(f"intent_{s}" for s in SEEDS))} if seat == me else None)
                    seats.append({"g": gi, "seat": seat, "who": "trainee" if seat == me else "past_self", "run": gm["run"],
                                  "step": gm["step"], "opp": gm["opp"], "rows": n})
                    cen["seats"] += 1
                    if seat != me:
                        continue
                    rq = P.walk_record(BM.record_lines(g["records"][me]), me)
                    if len(rq) != len(g["obs"]):
                        cen["real_rows_not_joined_games"] += 1
                        continue
                    fw = choices(g["obs"].astype(np.float32), g["mask"].astype(bool))
                    R["f_seat"].append(np.full(len(rq), len(seats) - 1, np.int32))
                    R["f_turn"].append(np.array([q.turn for q in rq], np.int32))
                    R["f_forced"].append(np.array([q.force for q in rq], bool))
                    for s in SEEDS:
                        R[f"f_act_{s}"].append(fw[s]["act"])
                        R[f"f_win_{s}"].append(fw[s]["win"])
                    cen["real_rows"] += len(rq)
        arrays = {k: np.concatenate(v) for k, v in R.items()}
        np.savez_compressed(f"{D}/chunk_{c}.tmp.npz", **arrays)
        os.replace(f"{D}/chunk_{c}.tmp.npz", f"{D}/chunk_{c}.npz")
        P.write_json_atomic(f"{D}/chunk_{c}.json", {"chunk": c, "seats": seats, "counts": dict(sorted(cen.items())),
                                                    "rows": int(len(arrays.get("pos", []))), "seconds": round(time.time() - t0, 1)})
        print(f"chunk {c}", len(arrays.get("pos", [])), dict(cen), f"{time.time() - t0:.0f}s", flush=True)
    finish()
    print("END", f"{time.time() - t0:.0f}s", flush=True)
