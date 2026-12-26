"""E1 of the EXPLOSION test, stage 1: carrier-turns and species-turns counted from protocol lines (no model).
Incremental and resumable (one chunk a public day, one for our own games). Run with the pin's code (the data facade's
Smogon priors and names) and Stage A's index (its games and the training pool).

    e1_count.py <bank dir> <stage A out dir> <explosion out dir>

Writes ``<out>/e1/own.npz`` and ``<out>/e1/day_<day>.npz`` (+ ``.json`` counts), one row per (side, turn) record kept:
``g`` (a game id), ``kind`` (0 = past self, 1 = trainee, 2 = a person), ``sp`` (species num), ``hpb``, ``tb``, ``turn``,
``used``, ``hind`` (reading (b)), ``carrier`` (own games: the set holds the move; people: -1), ``rating`` (people).
Amendment 3 of the Explosion rule defines every choice; ``<out>/e1/shares.json`` holds both carrier shares.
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
    from main.insights.bank import ladder_pure as L  # noqa: E402

    A_OUT, OUT = sys.argv[2], sys.argv[3]
    D = f"{OUT}/e1"
    os.makedirs(D, exist_ok=True)
    BANK = os.path.join(os.path.dirname(BM.models_dir()), "replays", "showdown", "gen3ou")
    t0 = time.time()
    nm = BM.names()
    SNUM, MNUM = nm["species_num"], nm["move_num"]
    BOOMN = {MNUM["explosion"], MNUM["selfdestruct"]}

    # ---- the two carrier shares
    if not os.path.exists(f"{D}/shares.json"):
        from agents.gen3_data import priors

        smogon = {}
        for sid, num in SNUM.items():
            try:
                mv = priors.moves(sid)
            except Exception:                                  # a species with no usage record has no share
                continue
            smogon[num] = min(1.0, float(mv.get("explosion", 0.0)) + float(mv.get("selfdestruct", 0.0)))
        pool = json.load(open(f"{A_OUT}/index/pool.json"))["teams_as_nums"]
        n_sets, n_carry = collections.Counter(), collections.Counter()
        for team in pool:
            for sp, mv in team:
                n_sets[sp] += 1
                n_carry[sp] += int(bool(BOOMN & set(mv)))
        P.write_json_atomic(f"{D}/shares.json", {"smogon": {str(k): v for k, v in smogon.items()},
                                                 "pool": {str(k): n_carry[k] / n_sets[k] for k in n_sets},
                                                 "pool_sets": {str(k): n_sets[k] for k in n_sets},
                                                 "source_smogon": "agents.gen3_data.priors.moves at pin 9e97cad5 (explosion + selfdestruct, capped at 1)",
                                                 "source_pool": f"{A_OUT}/index/pool.json"})
    SH = json.load(open(f"{D}/shares.json"))
    SMOG = {int(k): v for k, v in SH["smogon"].items()}
    KEEP = {k for k, v in SMOG.items() if v >= 0.20}


    def rows_of(recs, hind, gid, kind, carriers=None, rating=-1, keep_all=False):
        out = []
        for r, h in zip(recs, hind):
            sp = SNUM.get(r.species, -1)
            car = -1 if carriers is None else int(r.species in carriers)
            if not (keep_all or sp in KEEP or h or car == 1):
                continue
            out.append((gid, kind, sp, B.hp_band(r.hp), B.turn_band(r.turn), r.turn, int(r.used), int(h), car, rating))
        return out


    COLS = ("g", "kind", "sp", "hpb", "tb", "turn", "used", "hind", "carrier", "rating")


    def save(path, rows, counts):
        a = np.array(rows, dtype=np.int64).reshape(-1, len(COLS))
        np.savez_compressed(path + ".tmp.npz", **{c: a[:, i] for i, c in enumerate(COLS)})
        os.replace(path + ".tmp.npz", path + ".npz")
        P.write_json_atomic(path + ".json", counts)


    # ---- our own games (Stage A's index)
    if not os.path.exists(f"{D}/own.json"):
        G = json.load(open(f"{A_OUT}/index/games.json"))
        fixed = json.load(open(f"{A_OUT}/fixed.json"))
        games = BM.trace_games(fixed["min_step"])[::fixed["every_nth_game"]]
        if [(g["run"], g["step"], g["opp"], g["name"]) for g in games] != [(g["run"], g["step"], g["opp"], g["name"]) for g in G]:
            sys.exit("the banked games are not Stage A's")
        rows, cen = [], collections.Counter()
        for gi, gm in enumerate(games):
            g = BM.read_game(gm)
            me = g["me"]
            foe = "p2" if me == "p1" else "p1"
            recs = B.walk_turns(BM.record_lines(g["records"][me]))
            hind = B.hindsight(recs)
            cen["games"] += 1
            for side, kind in ((foe, 0), (me, 1)):
                if kind == 0 and not gm["opp"].startswith("sentinel"):
                    continue
                if side not in g["teams"]:
                    cen["sides_without_a_team"] += 1
                    continue
                carriers = {sp for sp, mv in g["teams"][side] if BOOMN & {MNUM.get(P.fold_hp(m), -1) for m in mv}}
                sel = [(r, h) for r, h in zip(recs, hind) if r.side == side]
                rows += rows_of([r for r, _ in sel], [h for _, h in sel], gi, kind, carriers)
                cen[f"sides_kind_{kind}"] += 1
        save(f"{D}/own", rows, dict(cen))
        print("own", dict(cen), len(rows), f"{time.time() - t0:.0f}s", flush=True)

    # ---- public games, one chunk a day
    days = sorted(d for d in os.listdir(BANK) if os.path.isdir(os.path.join(BANK, d)))
    for di, day in enumerate(days):
        path = f"{D}/day_{day}"
        if os.path.exists(path + ".json"):
            continue
        rows, cen = [], collections.Counter()
        for fi, f in enumerate(sorted(glob.glob(os.path.join(BANK, day, "*.log")))):
            cen["logs"] += 1
            with open(f, encoding="utf-8", errors="replace") as fh:
                lines = fh.read().split("\n")
            g = L.parse_public(lines)
            if not g.rated:
                cen["logs_unrated"] += 1
                continue
            cen["logs_rated"] += 1
            recs = B.walk_turns(lines)
            hind = B.hindsight(recs)
            for side in ("p1", "p2"):
                rating = g.players.get(side, {}).get("rating")
                sel = [(r, h) for r, h in zip(recs, hind) if r.side == side]
                rows += rows_of([r for r, _ in sel], [h for _, h in sel], di * 1_000_000 + fi, 2,
                                rating=-1 if rating is None else int(rating))
        save(path, rows, {"day": day, "counts": dict(cen)})
        print("day", day, dict(cen), len(rows), f"{time.time() - t0:.0f}s", flush=True)
    open(f"{D}/DONE", "w").write(time.strftime("%Y-%m-%d %H:%M:%S\n"))
    print("DONE", f"{time.time() - t0:.0f}s", flush=True)
