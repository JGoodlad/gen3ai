"""The SWITCH test, step 2: checks first, then S1, S2 and the tables (the rule and its Amendment 1). No forward.

    switch_score.py <bank dir> <set-belief out dir> <switch out dir>

Writes ``<switch out dir>/checks.json`` (the walker against the control's real commands and requests, and against the
Rust reader's opponent labels) and stops if they fail; then ``result_switch.json`` and ``tables.md``.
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

    from main.insights.bank import bank_model as BM  # noqa: E402
    from main.insights.bank import bank_pure as P  # noqa: E402
    from main.insights.bank import spec_model as SM  # noqa: E402
    from main.insights.bank import switch_pure as S  # noqa: E402

    A_OUT, OUT = sys.argv[2], sys.argv[3]
    SEEDS = (7371, 7372, 7373)
    MAX_DISAGREE = 0.005                              # the walker against the real commands
    DID = ("attacked", "other_move", "could_not_act", "fainted_first", "dragged_first", "cut_off", "switched", "unseen")
    CODE = {k: i for i, k in enumerate(DID)}
    t0 = time.time()
    from agents import gen3_data  # noqa: E402
    from agents.observation.state_encoder import Gen3ObservationEncoder, load_mappings  # noqa: E402

    LAY = Gen3ObservationEncoder(load_mappings()).get_layout()
    CTX = LAY["parts"]["context"]
    CS, CD = int(CTX["start"]), int(CTX["reshape"][1])
    import agents.observation.constants as OC  # noqa: E402

    BOOSTS = int(OC.BOOSTS_DIM)
    SP = LAY["pokemon"]["species"]
    SPECIES_AT = int(SP["offset"] + SP["layout"]["species_id"]["offset"])
    TEAM = {k: (int(LAY["parts"][k]["start"]), *(int(x) for x in LAY["parts"][k]["reshape"])) for k in ("our_team", "opp_team")}


    def types(sp):
        return gen3_data.species.get(sp).types


    _dmg = {}


    def damaging(mid):
        if mid not in _dmg:
            m = gen3_data.moves.get(P.fold_hp(mid))
            if m is None:
                raise KeyError(f"a move the data facade lacks: {mid}")
            _dmg[mid] = bool(m.is_damaging)
        return _dmg[mid]


    def active_species(obs, team):
        a, n, d = TEAM[team]
        b = obs[:, a: a + n * d].reshape(len(obs), n, d)
        j = b[:, :, int(OC.POKEMON_ACTIVE_OFFSET)].argmax(1)
        return np.rint(b[np.arange(len(obs)), j, SPECIES_AT]).astype(np.int64)


    def load(mode):
        """Every non-forced row of a source with what both sides did, as flat arrays; and the join's counts."""
        A, cen, seat_meta = collections.defaultdict(list), collections.Counter(), []
        d = f"{OUT}/{mode}"
        snum = BM.names()["species_num"]
        cache = {}
        for f in sorted(x for x in os.listdir(d) if x.endswith(".json") and x.startswith("chunk_")):
            meta = json.load(open(f"{d}/{f}"))
            z = np.load(f"{d}/{f[:-5]}.npz")
            if "pos" not in z.files:
                continue
            q = {k: z[k] for k in z.files if k != "obs"}
            obs = z["obs"]
            own_sp, foe_sp = active_species(obs, "our_team"), active_species(obs, "opp_team")
            bo = obs[:, CS: CS + 2 * CD].reshape(len(obs), 2, CD)[:, :, :BOOSTS: 2].max(2) > 1e-6
            for k, v in meta["counts"].items():
                cen[k] = max(cen[k], v) if k.startswith("max_") else cen[k] + v
            for si, st in enumerate(meta["seats"]):
                rows = np.flatnonzero(q["r_seat"] == si)
                rows = rows[~q["forced"][rows]]
                key = st["path"] if mode == "public" else f"{d}/lines/{st['g']:05d}.txt.gz"
                if key not in cache:
                    cache.clear()
                    if mode == "public":
                        with open(key, encoding="utf-8", errors="replace") as fh:
                            cache[key] = S.walk_choices(SM.public_lines(fh.read()))
                    else:
                        with gzip.open(key, "rt", encoding="utf-8") as fh:
                            cache[key] = S.walk_choices(fh.read().split("\n"))
                g = cache[key]
                me, foe = st["seat"], ("p2" if st["seat"] == "p1" else "p1")
                res = g.result[me]
                gid = len(seat_meta)
                seat_meta.append({**st, "result": res})
                cen["seats_without_a_result"] += int(res is None)
                real = {}
                if mode == "selfspec" and "f_seat" in q:
                    for i in np.flatnonzero((q["f_seat"] == si) & ~q["f_forced"]):
                        real[int(q["f_turn"][i])] = i
                for n, i in enumerate(rows):
                    t = int(q["turn"][i])
                    a, b = g.turns.get((me, t)), g.turns.get((foe, t))
                    cen["turn_rows"] += 1
                    if a is None or b is None:
                        cen["turn_rows_without_a_record"] += 1
                        continue
                    if snum.get(a.species) != int(own_sp[i]) or snum.get(b.species) != int(foe_sp[i]):
                        cen["turn_rows_species_differ"] += 1
                        continue
                    nxt = rows[n + 1] if n + 1 < len(rows) else None
                    A["seat"].append(gid)
                    A["turn"].append(t)
                    A["left"].append(min(a.left, a.foe_left))
                    A["n_moves"].append(int(q["mask"][i][6:10].sum()))
                    A["label"].append(int(q["label"][i][0]))
                    for nm, r, sgn in (("own", a, 1), ("foe", b, 1)):
                        A[f"{nm}_did"].append(CODE[S.did(r, damaging)])
                        A[f"{nm}_no_choice"].append(r.no_choice)
                        A[f"{nm}_trapped"].append(r.held or S.trapped_by_species(r.species, r.foe_species, types))
                        A[f"{nm}_hp"].append(np.nan if r.hp is None else r.hp)
                    A["own_boost"].append(bool(bo[i, 0]))
                    A["foe_boost"].append(bool(bo[i, 1]))
                    A["own_fainted"].append(float(a.fainted))
                    A["dM1"].append(np.nan if a.material_1 is None else a.material_1 - a.material)
                    A["dM3"].append(np.nan if a.material_3 is None else a.material_3 - a.material)
                    A["result"].append(np.nan if res is None else res)
                    j = real.get(t)
                    for s in SEEDS:
                        act = q[f"act_{s}"][i]
                        w = float(q[f"win_{s}"][i])
                        A[f"sw_{s}"].append(float(act[:6].sum()))
                        A[f"first_{s}"].append(int(act.argmax()) < 6)
                        A[f"fc_{s}"].append(float(q[f"intent_{s}"][i][7:].sum()))
                        A[f"win_{s}"].append(w)
                        A[f"dV_{s}"].append((float(q[f"win_{s}"][nxt]) if nxt is not None else (np.nan if res is None else res)) - w)
                        A[f"real_{s}"].append(np.nan if j is None else float(q[f"f_act_{s}"][j][:6].sum()))
            del obs
        return {k: np.array(v) for k, v in A.items()}, dict(cen), seat_meta


    def requests_of(path):
        """turn -> whether the turn's own request said trapped or maybeTrapped."""
        out, turn = {}, 0
        for ln in BM.record_lines(path):
            if ln.startswith("|turn|"):
                turn = int(ln.split("|")[2])
            elif ln.startswith("|request|{"):
                rq = json.loads(ln[len("|request|"):])
                if rq.get("wait") or rq.get("forceSwitch"):
                    continue
                ac = (rq.get("active") or [{}])[0]
                out[turn] = bool(ac.get("trapped") or ac.get("maybeTrapped"))
        return out


    def check_control(X, meta):
        """The walker against the control's real commands and requests, both seats; and the labels, both sources."""
        fixed = json.load(open(f"{A_OUT}/fixed.json"))
        games = BM.trace_games(fixed["min_step"])[::fixed["every_nth_game"]]
        cen, bad = collections.Counter(), []
        by = collections.defaultdict(list)
        for i, s in enumerate(X["seat"]):
            by[int(s)].append(i)
        for si, rows in by.items():
            st = meta[si]
            g = BM.read_game(games[st["g"]])
            rec = g["records"][st["seat"]]
            rq = P.walk_record(BM.record_lines(rec), st["seat"])
            cmds = P.commands_by_turn(rq, [c for s, c in g["commands"] if s == st["seat"]])
            trap = requests_of(rec)
            cen["seats_without_a_command_join"] += int(cmds is None)
            for i in rows:
                t = int(X["turn"][i])
                if t in trap:
                    cen[f"trapped: request {trap[t]}, walker {bool(X['own_trapped'][i])}"] += 1
                if cmds is None or t not in cmds:
                    continue
                k = DID[X["own_did"][i]]
                if k == "unseen":
                    cen["unseen_turns"] += 1
                    continue
                chose = cmds[t].split(" ")[0] == "switch"
                cen["turns_with_a_command"] += 1
                if chose != (k == "switched"):
                    cen["turns_that_disagree"] += 1
                    bad.append([st["g"], st["seat"], t, k, cmds[t].split(" ")[0]])
        return dict(sorted(cen.items())), bad[:40]


    def check_labels(X):
        k = np.array(DID)[X["foe_did"]]
        known = np.isin(X["label"], (0, 1)) & (k != "unseen")
        seen = known & np.isin(k, ("attacked", "other_move", "switched"))
        return {"rows_with_a_known_label": int(known.sum()), "of_them_a_move_or_switch_by_the_walker": int(seen.sum()),
                "switch_or_not_disagrees": int((seen & ((X["label"] == 1) != (k == "switched"))).sum())}


    # ------------------------------------------------------------------------------------------------ load and check
    print("loading", flush=True)
    C, c_cen, c_meta = load("selfspec")
    print(f"control {len(C['turn'])} rows {time.time() - t0:.0f}s", flush=True)
    H, h_cen, h_meta = load("public")
    print(f"people {len(H['turn'])} rows {time.time() - t0:.0f}s", flush=True)
    cc, bad = check_control(C, c_meta)
    checks = {"written": time.strftime("%Y-%m-%d %H:%M:%S %Z"), "control_against_commands": cc, "examples_of_disagreement": bad,
              "labels_people": check_labels(H), "labels_control": check_labels(C), "join_people": h_cen, "join_control": c_cen}
    P.write_json_atomic(f"{OUT}/checks.json", checks)
    rate = cc.get("turns_that_disagree", 0) / max(1, cc.get("turns_with_a_command", 0))
    print(f"walker against real commands: {cc.get('turns_that_disagree', 0)} of {cc.get('turns_with_a_command', 0)} disagree", flush=True)
    if rate > MAX_DISAGREE or not cc.get("turns_with_a_command"):
        sys.exit("the walker does not read what was chosen: no table is made (see checks.json)")

    for X, meta, src in ((H, h_meta, "people"), (C, c_meta, "control")):
        s = X["seat"]
        X["lb"] = S.left_band(X["left"])
        X["ones"] = np.ones(len(s), bool)
        if src == "people":
            X["game"] = np.unique([m["path"] for m in meta], return_inverse=True)[1][s]
            for k in ("view", "foe"):
                X[f"r_{k}"] = np.array([-1 if m[f"r_{k}"] is None else m[f"r_{k}"] for m in meta])[s]
            name = {(m["path"], m["seat"]): str(m["name"]) for m in meta}
            own = [str(m["name"]) for m in meta]
            foe = [name.get((m["path"], "p2" if m["seat"] == "p1" else "p1"), "?") for m in meta]
            u = {n: i for i, n in enumerate(sorted(set(own + foe)))}
            X["player_view"], X["player_foe"] = np.array([u[n] for n in own])[s], np.array([u[n] for n in foe])[s]
        else:
            X["game"] = np.array([m["g"] for m in meta])[s]
            X["past_self"] = np.array([m["who"] == "past_self" for m in meta])[s]
        for w in ("own", "foe"):
            X[f"{w}_open"] = ~X[f"{w}_no_choice"] & ~X[f"{w}_trapped"] & (X[f"{w}_did"] != CODE["unseen"])
            X[f"{w}_sw"] = (X[f"{w}_did"] == CODE["switched"]).astype(float)

    BANDS = {"1500+": lambda r: r >= 1500, "1300-1499": lambda r: (r >= 1300) & (r < 1500),
             "below 1300": lambda r: (r >= 0) & (r < 1300), "no rating": lambda r: r < 0, "all rated games": lambda r: r > -9}
    CUT1, CUT2 = (0.5, 0.7, 0.9), (0.2, 0.5, 0.7, 0.9)
    NAME1, NAME2 = ("0.50-0.70", "0.70-0.90", "0.90+"), ("0.20-0.50", "0.50-0.70", "0.70-0.90", "0.90+")
    STAY = np.array([CODE[k] for k in ("attacked", "other_move", "could_not_act", "fainted_first", "dragged_first", "cut_off")])


    def did_table(d):
        return {**{k: float((d == CODE[k]).mean()) for k in DID if k != "unseen"}, "rows": int(len(d))} if len(d) else {"rows": 0}


    def pair(hs, cs, yh, yc, Sh, Sc, m, group_h=None):
        r = S.matched(yh[hs], Sh[hs], (H["game"] if group_h is None else group_h)[hs], yc[cs], Sc[cs], C["game"][cs])
        if r is None:
            return {"rows": int(hs.sum()), "control_rows": int(cs.sum())}
        r["M"] = float(m[hs].mean())
        return r


    def outcomes(X, sel, strat, s):
        """Item 7: how it went for those who attacked, stayed in any way, and switched."""
        d = X["own_did"]
        who = {"attacked": sel & (d == CODE["attacked"]), "stayed": sel & np.isin(d, STAY), "switched": sel & (d == CODE["switched"])}
        v = {"G": X["result"] - X[f"win_{s}"], "dV": X[f"dV_{s}"], "dM1": X["dM1"], "dM3": X["dM3"], "fainted": X["own_fainted"],
             "result": X["result"], "win_chance": X[f"win_{s}"]}
        out = {"means": {w: {"rows": int(k.sum()), **{n: (float(np.nanmean(a[k])) if k.any() else None) for n, a in v.items()}}
                         for w, k in who.items()}}
        for one in ("attacked", "stayed"):
            out[f"{one}_minus_switched"] = {n: S.contrast(v[n], who[one], who["switched"], strat, X["game"])
                                            for n in ("G", "dV", "dM1", "dM3", "fainted")}
        return out


    R = {"schema": "switch_v1", "written": time.strftime("%Y-%m-%d %H:%M:%S %Z"), "rule": f"{OUT}/VERDICT_RULE.md",
         "models": {str(s): BM.FINALS[s] for s in SEEDS}, "intervals": "95 %, 2,000 seeded resamples of games",
         "checks": f"{OUT}/checks.json", "S1": {}, "S2": {}, "left_out": {}}
    R["left_out"] = {src: {f"{w}_{k}": int((X[f"{w}_{k}"]).sum()) for w in ("own", "foe") for k in ("no_choice", "trapped")}
                     | {"own_unseen": int((X["own_did"] == CODE["unseen"]).sum()), "own_no_legal_move": int((X["n_moves"] == 0).sum())}
                     for src, X in (("people", H), ("control", C))}
    for s in SEEDS:
        r1, r2 = {}, {}
        b1h, b1c = S.share_band(H[f"sw_{s}"], CUT1), S.share_band(C[f"sw_{s}"], CUT1)
        b2h, b2c = S.share_band(H[f"fc_{s}"], CUT2), S.share_band(C[f"fc_{s}"], CUT2)
        st1h, st1c = H["lb"] * 100 + b1h * 10 + H["n_moves"], C["lb"] * 100 + b1c * 10 + C["n_moves"]
        st1h2, st1c2 = H["lb"] * 100 + b1h * 10, C["lb"] * 100 + b1c * 10
        st2h, st2c = H["lb"] * 100 + b2h * 10, C["lb"] * 100 + b2c * 10
        p1h, p1c = H["own_open"] & H[f"first_{s}"], C["own_open"] & C[f"first_{s}"]
        m1h, m1c = p1h & (H["n_moves"] > 0), p1c & (C["n_moves"] > 0)
        ps = C["past_self"]
        real = np.isfinite(C[f"real_{s}"]) & ~ps
        ys, yc = H["own_sw"], C["own_sw"]
        M1, M2 = H[f"sw_{s}"], H[f"fc_{s}"]
        R["left_out"][str(s)] = {"share_on_a_cut": {"S1": int((b1h == -2).sum() + (b1c == -2).sum()), "S2": int((b2h == -2).sum() + (b2c == -2).sum())}}
        for band, f in BANDS.items():
            v = f(H["r_view"])
            hs, cs = m1h & v & (b1h >= 1), m1c & ps & (b1c >= 1)
            q = {"main": pair(hs, cs, ys, yc, st1h, st1c, M1),
                 "players_resampled": pair(hs, cs, ys, yc, st1h, st1c, M1, H["player_view"]),
                 "players": int(len(np.unique(H["player_view"][hs]))),
                 "two_axis_strata_as_first_written": pair(p1h & v & (b1h >= 1), p1c & ps & (b1c >= 1), ys, yc, st1h2, st1c2, M1),
                 "control_both_seats": pair(hs, m1c & (b1c >= 1), ys, yc, st1h, st1c, M1),
                 "control_full_information_share": pair(hs, m1c & real & (b1c >= 1), ys, C[f"real_{s}"], st1h, st1c, M1),
                 "by_share": {nm: pair(m1h & v & (b1h == k), m1c & ps & (b1c == k), ys, yc, st1h, st1c, M1) for k, nm in enumerate(NAME1)},
                 "by_legal_moves": {str(n): pair(hs & (H["n_moves"] == n), cs & (C["n_moves"] == n), ys, yc, st1h, st1c, M1) for n in (1, 2, 3, 4)}}
            cut = {"own_hp_above_two_thirds": (H["own_hp"] > 2 / 3, C["own_hp"] > 2 / 3),
                   "own_hp_two_thirds_or_less": (H["own_hp"] <= 2 / 3, C["own_hp"] <= 2 / 3),
                   "own_active_boosted": (H["own_boost"], C["own_boost"]), "own_active_not_boosted": (~H["own_boost"], ~C["own_boost"]),
                   "foe_active_boosted": (H["foe_boost"], C["foe_boost"]), "foe_active_not_boosted": (~H["foe_boost"], ~C["foe_boost"])}
            q["splits"] = {}
            for nm, (a, b) in {"all": (H["ones"], C["ones"]), **cut}.items():
                both = m1c & (b1c >= 1) & b
                q["splits"][nm] = {"rate": pair(hs & a, cs & b, ys, yc, st1h, st1c, M1), "did_people": did_table(H["own_did"][hs & a]),
                                   "did_past_selves": did_table(C["own_did"][cs & b]), "how_it_went_people": outcomes(H, hs & a, st1h, s)}
                if band == "1500+":
                    q["splits"][nm]["how_it_went_control_both_seats"] = outcomes(C, both, st1c, s)
            r1[band] = q
            v = f(H["r_foe"])
            base_h, base_c = H["foe_open"], C["foe_open"] & ~ps                      # the trainee looks at a past self
            fh, fc = H["foe_sw"], C["foe_sw"]
            hs, cs = base_h & v & (b2h >= 2), base_c & (b2c >= 2)
            q = {"main": pair(hs, cs, fh, fc, st2h, st2c, M2), "players_resampled": pair(hs, cs, fh, fc, st2h, st2c, M2, H["player_foe"]),
                 "players": int(len(np.unique(H["player_foe"][hs]))),
                 "control_both_seats": pair(hs, C["foe_open"] & (b2c >= 2), fh, fc, st2h, st2c, M2),
                 "by_share": {nm: pair(base_h & v & (b2h == k), base_c & (b2c == k), fh, fc, st2h, st2c, M2) for k, nm in enumerate(NAME2)},
                 "did_people": did_table(H["foe_did"][hs]), "did_past_selves": did_table(C["foe_did"][cs])}
            for nm, a, b in (("their_active_boosted", H["foe_boost"], C["foe_boost"]), ("their_active_not_boosted", ~H["foe_boost"], ~C["foe_boost"])):
                q[nm] = {"0.70 and above": pair(hs & a, cs & b, fh, fc, st2h, st2c, M2),
                         "0.20 and above": pair(base_h & v & (b2h >= 0) & a, base_c & (b2c >= 0) & b, fh, fc, st2h, st2c, M2),
                         **{x: pair(base_h & v & (b2h == k) & a, base_c & (b2c == k) & b, fh, fc, st2h, st2c, M2) for k, x in enumerate(NAME2)},
                         "did_people_0.20_and_above": did_table(H["foe_did"][base_h & v & (b2h >= 0) & a])}
            r2[band] = q
        R["S1"][str(s)], R["S2"][str(s)] = r1, r2
        print(f"final {s} {time.time() - t0:.0f}s", flush=True)
    R["verdict"] = {"S1": S.verdict_switch([R["S1"][str(s)]["1500+"]["main"].get("D") for s in SEEDS], "MODEL-SWITCHES-MORE"),
                    "S2": S.verdict_switch([R["S2"][str(s)]["1500+"]["main"].get("D") for s in SEEDS], "EXPECTS-SWITCHES-TOO-OFTEN")}
    P.write_json_atomic(f"{OUT}/result_switch.json", R)


    # ------------------------------------------------------------------------------------------------ tables.md
    def iv(x, k=None):
        x = x.get(k) if isinstance(x, dict) and k else x
        if x is None:
            return "-"
        v, lo, hi = (x["value"], x["lo"], x["hi"]) if isinstance(x, dict) else x
        return f"{v:+.3f} [{lo:+.3f}, {hi:+.3f}]"


    def pc(d, k):
        return f"{d[k][0]:.3f}" if k in d else "-"


    def rate_rows(get, label):
        """One line a final: rows, the model's share, people, control, the difference."""
        out = []
        for s in SEEDS:
            d = get(str(s))
            out.append(f"| {label} | {s} | {d.get('rows', 0)} | {d.get('control_rows', 0)} | {d['M']:.3f} | {pc(d, 'P')} | {pc(d, 'C')} | {iv(d, 'D')} |"
                       if "M" in d else f"| {label} | {s} | {d.get('rows', 0)} | {d.get('control_rows', 0)} | - | - | - | - |")
        return out


    HEAD = ["| rows | final | n people | n control | M (model) | P (people switched) | C (control switched) | P - C |", "|---|---|---|---|---|---|---|---|"]
    T = ["# SWITCH: tables", "", f"Generated by `switch_score.py` at {R['written']}. Every number is in `result_switch.json`; the rule is `VERDICT_RULE.md`.", "",
         f"**S1: {R['verdict']['S1']}. S2: {R['verdict']['S2']}.**", ""]
    for key, title in (("S1", "S1: the seat's pick is a switch at 0.70 or more"), ("S2", "S2: the forecast gives the opponent's switches 0.70 or more")):
        T += [f"## {title}", "", *HEAD]
        for b in BANDS:
            T += rate_rows(lambda s, b=b: R[key][s][b]["main"], b)
        T += ["", "At 1500+, beside it:", "", *HEAD]
        for k in ("players_resampled", "two_axis_strata_as_first_written", "control_both_seats", "control_full_information_share"):
            if k in R[key]["7371"]["1500+"]:
                T += rate_rows(lambda s, k=k: R[key][s]["1500+"][k], k.replace("_", " "))
        for grp in ("by_share", "by_legal_moves"):
            for b in ("1500+", "all rated games"):
                for k in R[key]["7371"][b].get(grp, {}):
                    T += rate_rows(lambda s, b=b, k=k, grp=grp: R[key][s][b][grp][k], f"{b}, {grp.replace('_', ' ')} {k}")
        T.append("")
    T += ["## S2, their active boosted or not", "", *HEAD]
    for b in ("1500+", "all rated games"):
        for nm in ("their_active_boosted", "their_active_not_boosted"):
            for k in ("0.70 and above", "0.20 and above", *NAME2):
                T += rate_rows(lambda s, b=b, nm=nm, k=k: R["S2"][s][b][nm][k], f"{b}, {nm.replace('_', ' ')}, {k}")
    SPL = list(R["S1"]["7371"]["1500+"]["splits"])
    T += ["", "## S1, by the state of the two actives", "", *HEAD]
    for b in BANDS:
        for nm in SPL:
            T += rate_rows(lambda s, b=b, nm=nm: R["S1"][s][b]["splits"][nm]["rate"], f"{b}, {nm.replace('_', ' ')}")
    T += ["", "## S1, what they did", "", "| who | rows | final | n | " + " | ".join(DID[:7]) + " |", "|---|---|---|---|" + "---|" * 7]
    for b in BANDS:
        for nm in SPL:
            for s in SEEDS:
                q = R["S1"][str(s)][b]["splits"][nm]
                for who, d in ((f"people {b}", q["did_people"]), *((("past selves", q["did_past_selves"]),) if b == "1500+" else ())):
                    T.append(f"| {who} | {nm} | {s} | {d['rows']} | " + " | ".join(f"{d[k]:.3f}" if d["rows"] else "-" for k in DID[:7]) + " |")
    T += ["", "## S1, how it went: attacked (or stayed in any way) minus switched, within strata", "",
          "G = result minus the final's win chance at the row; dV = the change of that win chance to the next turn; dM1, dM3 = the change of (own team's HP - the foe's), in Pokemon, over one and three turns; fainted = the active that was in fainted this turn.", "",
          "| who | rows | final | who stayed | n / n switched | G | dV | dM1 | dM3 | fainted |", "|---|---|---|---|---|---|---|---|---|---|"]
    for b in BANDS:
        for nm in SPL:
            for s in SEEDS:
                q = R["S1"][str(s)][b]["splits"][nm]
                for who, o in ((f"people {b}", q["how_it_went_people"]), *((("control, both seats", q["how_it_went_control_both_seats"]),) if b == "1500+" else ())):
                    for one in ("attacked", "stayed"):
                        d = o[f"{one}_minus_switched"]
                        T.append(f"| {who} | {nm} | {s} | {one} | {o['means'][one]['rows']} / {o['means']['switched']['rows']} | "
                                 + " | ".join(iv(d[k]) for k in ("G", "dV", "dM1", "dM3", "fainted")) + " |")
    with open(f"{OUT}/tables.md.tmp", "w") as fh:
        fh.write("\n".join(T) + "\n")
    os.replace(f"{OUT}/tables.md.tmp", f"{OUT}/tables.md")
    print("DONE", f"{time.time() - t0:.0f}s", flush=True)
