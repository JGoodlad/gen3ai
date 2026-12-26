"""SET-BELIEF Stage B, step 1: THE LADDER SET TABLE, built once from rated public games dated before the cut-off.
Incremental and resumable (one chunk file a day; a chunk that exists is skipped). Run with the pin's code (the
names come from its data facade) and the Stage A index (its prior table, the network's own).

    stage_b_table.py <bank dir> <stage A out dir> <stage B out dir> [cut-off day, default 2026-12-01]

Writes ``<stage B>/table/day_<day>.json`` (that day's sides and their four-move sets, protocol only) and, once
every day exists, ``<stage B>/ladder_table.npz`` + ``ladder_table.json`` (the rule, the counts, every species' sets).
The rule is the SET-BELIEF rule's Amendments 4 and 5 (``ladder_pure.build_ladder_table``).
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
    CUT = sys.argv[4] if len(sys.argv) > 4 else "2026-12-01"
    if len(CUT) != 10 or not CUT.startswith("20"):
        sys.exit(f"the cut-off must be a day (YYYY-MM-DD), not {CUT!r}")
    BANK = os.path.join(os.path.dirname(BM.models_dir()), "replays", "showdown", "gen3ou")      # the main checkout's
    TD = f"{OUT}/table"
    os.makedirs(TD, exist_ok=True)
    t0 = time.time()


    def read_day(day):
        """One day's logs -> its rated sides (species twice?, four-move sets) and the reach counts, per species."""
        cen = collections.Counter()
        sides, reach = [], collections.defaultdict(lambda: [0, 0])
        for f in sorted(glob.glob(os.path.join(BANK, day, "*.log"))):
            cen["logs"] += 1
            with open(f, encoding="utf-8", errors="replace") as fh:
                g = L.parse_public(fh.read().split("\n"))
            if not g.rated:
                cen["logs_unrated"] += 1
                continue
            cen["logs_rated"] += 1
            for side in ("p1", "p2"):
                sets, c = L.four_move_sets(g, side)
                cen.update(c)
                twice = g.species_twice(side)
                if not twice:
                    for m in g.mons[side].values():
                        if m.moves:
                            reach[m.species][0] += 1
                            reach[m.species][1] += int(len(m.moves) == 4)
                sides.append([bool(twice), [[sp, list(mv)] for sp, mv in four_move_sets_ignoring_clause(g, side)]])
        return {"day": day, "counts": dict(cen), "sides": sides, "reach": dict(reach)}


    def four_move_sets_ignoring_clause(g, side):
        """A side's four-move sets whether or not it held a species twice (the builder applies the clause and counts
    what it leaves out)."""
        return [(m.species, tuple(sorted(m.moves))) for m in g.mons[side].values() if len(m.moves) == 4]


    days = sorted(d for d in os.listdir(BANK) if os.path.isdir(os.path.join(BANK, d)) and d < CUT)
    for day in days:
        path = f"{TD}/day_{day}.json"
        if os.path.exists(path):
            continue
        P.write_json_atomic(path, read_day(day))
        print("day", day, f"{time.time() - t0:.0f}s", flush=True)

    # ---- the table
    nm = BM.names()
    tab = dict(np.load(f"{A_OUT}/index/prior_table.npz"))
    cen = collections.Counter()
    reach = collections.defaultdict(lambda: [0, 0])
    all_sides = []
    for day in days:
        d = json.load(open(f"{TD}/day_{day}.json"))
        cen.update(d["counts"])
        for sp, (a, b) in d["reach"].items():
            reach[sp][0] += a
            reach[sp][1] += b
        all_sides.extend((bool(tw), [(sp, tuple(mv)) for sp, mv in sets]) for tw, sets in d["sides"])
    t = L.build_ladder_table(all_sides, nm["move_num"], nm["species_num"], tab["legal"], tab["hp_family"], int(tab["hp_num"]),
                             min_species=50, min_shown=5, a=2.0)
    t.info.update({"cut_off": CUT, "days": [days[0], days[-1]], "n_days": len(days), "bank": os.path.realpath(BANK),
                   "logs": dict(cen), "prior_table": f"{A_OUT}/index/prior_table.npz",
                   "shown_sets_passing_the_minimum": L.shown_sets_passing(t),
                   "reach_four_by_species": {sp: {"with_a_move_shown": a, "four_shown": b, "share": b / a if a else None}
                                             for sp, (a, b) in sorted(reach.items(), key=lambda x: -x[1][0])},
                   "written": time.strftime("%Y-%m-%d %H:%M:%S %Z"), "builder": "ladder_pure.build_ladder_table"})
    t.save(f"{OUT}/ladder_table.npz", f"{OUT}/ladder_table.json", nm)
    print("table", json.dumps(t.info["counts"]), json.dumps(t.info["shown_sets_passing_the_minimum"]), f"{time.time() - t0:.0f}s", flush=True)
    print("DONE", flush=True)
