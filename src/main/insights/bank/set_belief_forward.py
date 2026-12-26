"""SET-BELIEF, stage 2: the forwards of ONE final over the index. Incremental and resumable.

    set_belief_forward.py <bank dir> <out dir> <seed: 7371 | 7372 | 7373>

Reads ``<out>/index/`` and writes chunk files under ``<out>/fwd/<seed>/`` (a chunk that exists is skipped):

* ``check.json``: the prior table of this final against the index's, and against a forward with the move head
  zeroed (``bank_model.prior_check``), on the first rows;
* ``base_<lo>.npz``: the belief logits [M] of each moment's Pokemon on its row, as recorded;
* ``swap_<lo>.npz``: the same on the row with the shown move A swapped for A' (V2);
* ``ctrl_<lo>.npz``: the same on the row with a shown move of ANOTHER opposing Pokemon swapped (the artefact control);
* ``boom_<lo>.npz``: the forecast table's rows: the belief logit of the move and the flat-intent shares.
"""

if __name__ == "__main__":      # a script, run by path at a pin; importing it does nothing
    import os
    import runpy
    import sys

    runpy.run_path(os.path.join(sys.argv[1], "pin_boot.py"))["as_package"](sys.argv[1])
    import json  # noqa: E402
    import time  # noqa: E402

    import numpy as np  # noqa: E402

    from main.insights.bank import bank_model as BM  # noqa: E402
    from main.insights.bank import bank_pure as P  # noqa: E402

    OUT, SEED = sys.argv[2], int(sys.argv[3])
    IDX = f"{OUT}/index"
    FW = f"{OUT}/fwd/{SEED}"
    CH = 1024
    os.makedirs(FW, exist_ok=True)
    if not os.path.exists(f"{IDX}/DONE"):
        sys.exit("no index: run the index stage first")
    if not os.path.exists(f"{OUT}/fixed.json"):
        sys.exit("fixed.json is missing: the species and the named pairs are fixed before any forward")
    if os.path.exists(f"{FW}/DONE"):
        print("forwards exist: nothing to do")
        sys.exit(0)

    t0 = time.time()
    pm = BM.load_final(SEED)
    fe = BM.extractor(pm)
    ix = BM.obs_ix(fe)
    MN = BM.names()["move_name"]
    tab = BM.prior_tables(fe)
    Mo = np.load(f"{IDX}/moments.npz")
    Rw = np.load(f"{IDX}/rows.npz")
    OBS, MASK = Rw["obs"], Rw["mask"]
    T = np.load(f"{IDX}/templates.npz")
    print(f"final {SEED}: {len(OBS)} rows, {len(Mo['game'])} moments, loaded in {time.time() - t0:.0f}s", flush=True)


    def save(path, **arrays):
        np.savez_compressed(path + ".tmp.npz", **arrays)
        os.replace(path + ".tmp.npz", path)


    # ---- the prior check
    if not os.path.exists(f"{FW}/check.json"):
        ref = np.load(f"{IDX}/prior_table.npz")
        chk = BM.prior_check(pm, OBS[:512], MASK[:512], ix)
        chk["prior_table_equals_the_index_table"] = bool(np.array_equal(ref["logits"], tab["logits"]) and np.array_equal(ref["legal"], tab["legal"]))
        chk["final"] = BM.FINALS[SEED]
        P.write_json_atomic(f"{FW}/check.json", chk)
        print("prior check", json.dumps(chk), flush=True)

    # ---- base: every moment's Pokemon on its own row
    order = np.argsort(Mo["rowidx"], kind="stable")
    rsorted = Mo["rowidx"][order]
    for lo in range(0, len(OBS), CH):
        path = f"{FW}/base_{lo:07d}.npz"
        if os.path.exists(path):
            continue
        f = BM.forward(pm, OBS[lo: lo + CH], MASK[lo: lo + CH])
        m = order[np.searchsorted(rsorted, lo): np.searchsorted(rsorted, lo + CH)]
        save(path, mom=m, logits=f["move_logits"][Mo["rowidx"][m] - lo, Mo["slot"][m]])
        print("base", lo, f"{time.time() - t0:.0f}s", flush=True)


    # ---- the swaps of the k = 1 moments
    def swapped(kind, who):
        """(rows with one shown move swapped, the number of events renamed) for the moments ``who``."""
        rows, n_ev = [], []
        for i in who:
            if kind == "swap":
                slot, old, new, tv = int(Mo["slot"][i]), int(Mo["shown"][i, 0]), int(Mo["sw_new"][i]), T["vec"][Mo["sw_tmpl"][i]]
            else:
                slot, old, new, tv = int(Mo["ct_slot"][i]), int(Mo["ct_old"][i]), int(Mo["ct_new"][i]), T["vec"][Mo["ct_tmpl"][i]]
            r, n = P.swap_shown_move(OBS[Mo["rowidx"][i]], ix, slot, old, new, tv, MN)
            rows.append(r)
            n_ev.append(n)
        rows = np.stack(rows)
        o = P.read_opp(rows, ix)
        j = Mo["slot"][who]                                    # the SCORED Pokemon: its species must not have moved
        if not np.array_equal(o["species"][np.arange(len(who)), j], Mo["species"][who]):
            raise RuntimeError("a swap moved the scored Pokemon")
        return rows, np.array(n_ev)


    for kind, sel in (("swap", np.nonzero(Mo["sw_new"] > 0)[0]), ("ctrl", np.nonzero(Mo["ct_slot"] >= 0)[0])):
        for lo in range(0, len(sel), CH):
            path = f"{FW}/{kind}_{lo:07d}.npz"
            if os.path.exists(path):
                continue
            who = sel[lo: lo + CH]
            rows, n_ev = swapped(kind, who)
            f = BM.forward(pm, rows, MASK[Mo["rowidx"][who]])
            save(path, mom=who, logits=f["move_logits"][np.arange(len(who)), Mo["slot"][who]], n_ev=n_ev)
            print(kind, lo, f"{time.time() - t0:.0f}s", flush=True)

    # ---- the forecast table's rows
    if os.path.exists(f"{IDX}/boom.npz"):
        Bm = np.load(f"{IDX}/boom.npz")
        for lo in range(0, len(Bm["game"]), CH):
            path = f"{FW}/boom_{lo:07d}.npz"
            if os.path.exists(path):
                continue
            sl = slice(lo, lo + CH)
            f = BM.forward(pm, Bm["obs"][sl], Bm["mask"][sl])
            n = len(f["move_logits"])
            save(path, idx=np.arange(lo, lo + n), bel=f["move_logits"][np.arange(n), Bm["slot"][sl], Bm["move"][sl]],
                 intent=f["intent"], seat_nums=f["seat_nums"], seat_on=f["seat_on"], k=np.array(f["k"]))
            print("boom", lo, f"{time.time() - t0:.0f}s", flush=True)

    open(f"{FW}/DONE", "w").write(time.strftime("%Y-%m-%d %H:%M:%S\n"))
    print("DONE", f"{time.time() - t0:.0f}s", flush=True)
