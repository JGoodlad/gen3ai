"""E4 of the EXPLOSION test, stage 1: classify and forward ONE model over a set of banked past-self games.
Incremental and resumable (a chunk file that exists is skipped). Run with the code of the MODEL'S training pin.

    e4_forward.py <bank dir> <out dir> <tag> <checkpoint zip> <runs, comma-separated> <min step>

Writes ``<out>/<tag>/chunk_<i>.npz`` (one row per non-forced decision row of our seat in a joined game) and
``<out>/<tag>/games_<i>.json`` / ``census_<i>.json``; ``DONE`` at the end. The classes are Amendment 2 of the
Explosion rule (``e4_pure.classify``); the forecast is the flat-intent head's softmax (``bank_model.forward``).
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
    from main.insights.bank import e4_pure as E  # noqa: E402

    OUT, TAG, CKPT, RUNS, MIN_STEP = sys.argv[2], sys.argv[3], sys.argv[4], sys.argv[5].split(","), int(sys.argv[6])
    D = f"{OUT}/{TAG}"
    GPC = 60                                           # games a chunk
    os.makedirs(D, exist_ok=True)
    if os.path.exists(f"{D}/DONE"):
        print("done already")
        sys.exit(0)


    def games_of(runs, min_step):
        out = []
        for run in runs:
            for d in sorted(glob.glob(f"{BM.models_dir()}/{run}/eval_traces/step_*"), key=lambda x: int(x.rsplit("_", 1)[1])):
                step = int(d.rsplit("_", 1)[1])
                if step < min_step:
                    continue
                for f in sorted(glob.glob(d + "/sentinel_*/*_states.npz")):
                    out.append({"run": run, "step": step, "opp": f.split("/")[-2],
                                "name": os.path.basename(f)[: -len("_states.npz")], "states": f})
        return out


    t0 = time.time()
    pm = BM.load_probe(CKPT)
    fe = BM.extractor(pm)
    ix = BM.obs_ix(fe)
    nm = BM.names()
    MNUM, SN = nm["move_num"], nm["species_name"]
    HPN = MNUM[P.HIDDEN_POWER]
    BOOM = [MNUM["explosion"], MNUM["selfdestruct"]]
    games = games_of(RUNS, MIN_STEP)
    P.write_json_atomic(f"{D}/plan.json", {"checkpoint": CKPT, "runs": RUNS, "min_step": MIN_STEP, "games": len(games),
                                           "games_per_chunk": GPC, "pythonpath": os.environ.get("PYTHONPATH"),
                                           "obs_total_dim": ix.total_dim})
    print(f"{TAG}: {len(games)} past-self games, model loaded in {time.time() - t0:.0f}s", flush=True)

    FIELDS = ("game", "row", "turn", "cls", "chosen", "species", "hp", "executed", "chosen_executed", "closed",
              "species_agrees", "F", "seat", "top1", "maxshare", "boom_move", "boom_bel", "boom_F", "boom_seat",
              "boom_used", "shown_boom")

    for ci, lo in enumerate(range(0, len(games), GPC)):
        path = f"{D}/chunk_{ci:04d}.npz"
        if os.path.exists(path):
            continue
        cen = collections.Counter()
        rec = collections.defaultdict(list)
        obs_l, mask_l, glist = [], [], []
        for gi in range(lo, min(lo + GPC, len(games))):
            gm = games[gi]
            g = BM.read_game(gm)
            obs, mask, me = g["obs"], g["mask"], g["me"]
            foe = "p2" if me == "p1" else "p1"
            R = len(obs)
            info = dict(gi=gi, run=gm["run"], step=gm["step"], opp=gm["opp"], name=gm["name"], rows=R, used=0)
            glist.append(info)
            cen["games"] += 1
            if obs.shape[1] != ix.total_dim:
                cen["skip_obs_width"] += 1
                continue
            if g["me_by_name"] != me or foe not in g["teams"]:
                cen["skip_seat_unclear"] += 1
                continue
            lines = BM.record_lines(g["records"][me])
            reqs = P.walk_record(lines, me)
            win = E.windows(lines, me)
            if not (len(reqs) == len(win) == R) or any(a.force != b.force or a.turn != b.turn for a, b in zip(reqs, win)):
                cen["skip_requests_differ_from_rows"] += 1
                continue
            foe_reqs = P.walk_record(BM.record_lines(g["records"][foe]), foe)
            by_turn = P.commands_by_turn(foe_reqs, [c for side, c in g["commands"] if side == foe])
            if by_turn is None:
                cen["skip_commands_not_joined"] += 1
                continue
            try:
                truth = BM.game_team(g["teams"][foe], nm)
            except KeyError:
                truth = None
                cen["games_team_name_unknown"] += 1
            info["used"] = 1
            cen["games_used"] += 1
            o = P.read_opp(obs, ix)
            for r in range(R):
                w = win[r]
                if w.force:
                    continue
                cen["rows"] += 1
                cmd = by_turn.get(w.turn)
                mid = E.chosen_move(cmd)
                if cmd is None:
                    cen["rows_no_command"] += 1
                elif mid is None and cmd.startswith("move"):
                    cen["rows_numeric_move_command"] += 1
                cls = E.classify(w, mid)
                num = -1 if mid is None else (HPN if mid == P.HIDDEN_POWER else MNUM.get(mid, -2))
                if num == -2:
                    cen["rows_move_name_unknown"] += 1
                a = int(o["active"][r])
                sp = int(o["species"][r, a])
                bm = 0
                if truth is not None:
                    for m in BOOM:
                        if m in truth.get(sp, ()):
                            bm = m
                            break
                if mid is None:
                    used = 0 if (cmd or "").startswith("switch ") else -1
                else:
                    used = int(bm > 0 and num == bm)
                for k_, v in (("game", gi), ("row", r), ("turn", w.turn), ("cls", cls), ("chosen", num), ("species", sp),
                              ("hp", float(o["hp"][r, a])), ("executed", int(len(w.mover_moves) > 0)),
                              ("chosen_executed", int(mid is not None and mid in w.mover_moves)), ("closed", int(w.closed)),
                              ("species_agrees", int(w.mover_species == SN.get(sp))), ("boom_move", bm), ("boom_used", used),
                              ("shown_boom", int(bm > 0 and bm in o["shown"][r, a]))):
                    rec[k_].append(v)
                obs_l.append(obs[r])
                mask_l.append(mask[r])
        n = len(obs_l)
        if n:
            F = np.zeros(n)
            seat = np.zeros(n, dtype=bool)
            top1 = np.zeros(n, dtype=bool)
            mx = np.zeros(n)
            bF = np.zeros(n)
            bseat = np.zeros(n, dtype=bool)
            bbel = np.full(n, np.nan)
            chosen = np.array(rec["chosen"])
            bmv = np.array(rec["boom_move"])
            OBS, MASK = np.stack(obs_l), np.stack(mask_l)
            ACT = P.read_opp(OBS, ix)["active"]
            for b in range(0, n, 1024):
                q = slice(b, min(b + 1024, n))
                f = BM.forward(pm, OBS[q], MASK[q])
                k = f["k"]
                it, sn, so = f["intent"], f["seat_nums"], f["seat_on"]
                hit = so & (sn == chosen[q, None]) & (chosen[q, None] > 0)
                F[q] = np.where(hit, it[:, :k], 0.0).sum(1)
                seat[q] = hit.any(1)
                am = it.argmax(1)
                top1[q] = (am < k) & hit[np.arange(len(am)), np.minimum(am, k - 1)]
                mx[q] = it.max(1)
                bh = so & (sn == bmv[q, None]) & (bmv[q, None] > 0)
                bF[q] = np.where(bh, it[:, :k], 0.0).sum(1)
                bseat[q] = bh.any(1)
                act = ACT[q]
                bb = f["move_logits"][np.arange(len(act)), act, np.maximum(bmv[q], 0)]
                bbel[q] = np.where(bmv[q] > 0, bb, np.nan)
            arrays = {k_: np.array(v) for k_, v in rec.items()}
            arrays.update(F=F, seat=seat, top1=top1, maxshare=mx, boom_F=bF, boom_seat=bseat, boom_bel=bbel)
        else:
            arrays = {k_: np.zeros(0) for k_ in FIELDS}
        np.savez_compressed(path + ".tmp.npz", **arrays)
        P.write_json_atomic(f"{D}/games_{ci:04d}.json", glist)
        P.write_json_atomic(f"{D}/census_{ci:04d}.json", dict(cen))
        os.replace(path + ".tmp.npz", path)
        print(f"chunk {ci} games {lo}-{lo + len(glist)} rows {n} {time.time() - t0:.0f}s", flush=True)

    open(f"{D}/DONE", "w").write(time.strftime("%Y-%m-%d %H:%M:%S\n"))
    print("DONE", f"{time.time() - t0:.0f}s", flush=True)
