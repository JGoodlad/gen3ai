"""SET-BELIEF, stage 1: the index. NO model forward (one final is loaded for its layout and its prior table only).

    set_belief_index.py <bank dir> <out dir> [every_nth_game]

Walks the banked eval games of the three X74 runs (step >= 438M) and writes under ``<out>/index/``:

* ``moments.npz``: every first time a (opposing Pokemon, shown set of 1 to 3 moves) is in a game's rows, with the
  Pokemon's true set from the input log, the join checks, the swap plan of the k = 1 moments (V2 and its control);
* ``rows.npz``: the rows those moments sit on (observation and action mask), once each;
* ``boom.npz``: our non-forced decisions in past-self games against an active that truly carries Explosion or
  Self-Destruct, with the opponent's logged command for that turn;
* ``templates.npz``, ``prior_table.npz``, ``pool.json``, ``games.json``, ``census.json``;

and ``<out>/fixed.json``: the 25 species, the twenty named pairs and the Salamence pair, fixed before any forward.
The verdict rule and its amendments (``VERDICT_RULE.md``) define every choice made here. A rerun with ``DONE``
present does nothing.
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

    OUT = sys.argv[2]
    NTH = int(sys.argv[3]) if len(sys.argv) > 3 else 1
    MIN_STEP = 438_000_000
    SEED = 20261225
    IDX = f"{OUT}/index"
    os.makedirs(IDX, exist_ok=True)
    if os.path.exists(f"{IDX}/DONE"):
        print("index exists: nothing to do")
        sys.exit(0)

    t0 = time.time()
    pm = BM.load_final(7371)
    fe = BM.extractor(pm)
    ix = BM.obs_ix(fe)
    nm = BM.names()
    tab = BM.prior_tables(fe)
    MN, SN = nm["move_name"], nm["species_name"]
    HP = int(tab["hp_num"])
    M = tab["probs"].shape[1]
    np.savez_compressed(f"{IDX}/prior_table.npz", **tab)
    pool, pool_info = BM.pool_teams(nm)
    counter = P.SetCounter(pool, M)
    P.write_json_atomic(f"{IDX}/pool.json", {**pool_info, "teams_as_nums": [[[sp, list(mv)] for sp, mv in t] for t in pool]})
    print("pool", {k: v for k, v in pool_info.items()}, flush=True)
    BOOM = [nm["move_num"]["explosion"], nm["move_num"]["selfdestruct"]]
    num_of = lambda mid: HP if mid == P.HIDDEN_POWER else nm["move_num"].get(mid)  # noqa: E731

    games = BM.trace_games(MIN_STEP)[::NTH]
    cen = collections.Counter()
    G = []
    mom = collections.defaultdict(list)
    row_of, rows_obs, rows_mask, rows_meta = {}, [], [], []
    tmpl = {}
    tmpl_n = collections.Counter()
    boom = collections.defaultdict(list)
    boom_obs, boom_mask = [], []
    viol_examples, viol_by = [], collections.Counter()
    order_checked = {}
    for gi, gm in enumerate(games):
        g = BM.read_game(gm)
        obs, mask = g["obs"], g["mask"]
        R = len(obs)
        me = g["me"]
        foe = "p2" if me == "p1" else "p1"
        rec = dict(run=gm["run"], step=gm["step"], opp=gm["opp"], name=gm["name"], result=g["result"], rows=R,
                   used=0, aligned=0, pool_team=-1, pool_matches=0)
        G.append(rec)
        cen["games"] += 1
        cen["rows"] += R
        if obs.shape[1] != ix.total_dim:
            cen["skipped_obs_width"] += 1
            continue
        if g["me_by_name"] != me or foe not in g["teams"]:
            cen["skipped_seat_unclear"] += 1
            continue
        try:
            truth = BM.game_team(g["teams"][foe], nm)
        except KeyError:
            cen["skipped_team_name_unknown"] += 1
            continue
        match = counter.match_team(list(truth.items()))
        rec.update(used=1, pool_team=match[0] if match else -1, pool_matches=len(match))
        cen[f"games_pool_matches_{min(len(match), 2)}{'+' if len(match) >= 2 else ''}"] += 1
        o = P.read_opp(obs, ix)
        for key in {tuple(x) for x in o["shown"].reshape(-1, o["shown"].shape[-1]).tolist()}:
            if key not in order_checked:
                order_checked[key] = P.slots_sorted(key, MN)
                cen["slot_orders_seen"] += 1
                cen["slot_orders_not_sorted"] += int(not order_checked[key])
        reqs = P.walk_record(BM.record_lines(g["records"][me]), me)
        aligned = len(reqs) == R
        rec["aligned"] = int(aligned)
        cen["games_requests_equal_rows" if aligned else "games_requests_differ_from_rows"] += 1
        if aligned and any(rq.cant for rq in reqs):
            cen["games_with_a_cant_named_move"] += 1
        for (r, j, sp, s) in P.first_shown_moments(o["species"], o["shown"]):
            t = truth.get(sp)
            ok = 2 if t is None else (0 if set(s) <= set(t) else 1)
            extra, proto = [], 3
            if aligned:
                name = SN.get(sp)
                cn = {num_of(x) for x in reqs[r].cant.get(name, ())} - {None}
                extra = sorted(cn - set(s))
                ps = {num_of(x) for x in reqs[r].shown.get(name, ())} - {None}
                proto = 0 if ps == set(s) else (1 if set(s) < ps else 2)
            if ok == 1:
                for x in set(s) - set(t):
                    viol_by[f"{SN.get(sp)}:{MN.get(x)}"] += 1
                if len(viol_examples) < 300:
                    viol_examples.append(dict(game=f"{gm['run']}/{gm['step']}/{gm['opp']}/{gm['name']}", row=r, species=SN.get(sp),
                                              shown=[MN.get(x) for x in s], truth=[MN.get(x) for x in t]))
            key = (gi, r)
            if key not in row_of:
                row_of[key] = len(rows_obs)
                rows_obs.append(obs[r])
                rows_mask.append(mask[r])
                rows_meta.append(key)
            if len(s) == 1 and ok == 0:
                kk = int(np.nonzero(o["shown"][r, j] == s[0])[0][0])
                tmpl_n[(sp, s[0])] += 1
                tmpl.setdefault((sp, s[0]), P.slot_vector(obs[r], ix, j, kk))
            for k_, v in (("game", gi), ("row", r), ("slot", j), ("species", sp), ("k", len(s)), ("ok", ok),
                          ("shown", list(s) + [0] * (3 - len(s))), ("truth", (list(t) + [0] * 4)[:4] if t else [0] * 4),
                          ("pool_team", rec["pool_team"]), ("rowidx", row_of[key]), ("proto", proto),
                          ("cant_extra", (extra + [0] * 4)[:4])):
                mom[k_].append(v)
        # the forecast table's rows: past selves, our non-forced decisions, their active truly carries the move
        if gm["opp"].startswith("sentinel") and aligned and any(m in t for t in truth.values() for m in BOOM):
            foe_reqs = P.walk_record(BM.record_lines(g["records"][foe]), foe)
            by_turn = P.commands_by_turn(foe_reqs, [c for side, c in g["commands"] if side == foe])
            if by_turn is None:
                cen["boom_games_commands_not_joined"] += 1
            else:
                cen["boom_games"] += 1
                for r in range(R):
                    if reqs[r].force:
                        continue
                    a = int(o["active"][r])
                    sp = int(o["species"][r, a])
                    for mv in BOOM:
                        if mv in truth.get(sp, ()):
                            cmd = by_turn.get(reqs[r].turn)
                            if cmd is None:
                                used = -1
                            elif cmd.startswith("move ") and not cmd[5:].strip().isdigit():
                                used = int(P.fold_hp(P.to_id(cmd[5:])) == MN[mv])
                            elif cmd.startswith("switch "):
                                used = 0
                            else:
                                used = -1
                            cen[f"boom_rows_used_{used}"] += 1
                            for k_, v in (("game", gi), ("row", r), ("slot", a), ("species", sp), ("move", mv),
                                          ("hp", float(o["hp"][r, a])), ("shown", int(mv in o["shown"][r, a])), ("used", used),
                                          ("turn", reqs[r].turn)):
                                boom[k_].append(v)
                            boom_obs.append(obs[r])
                            boom_mask.append(mask[r])
        if gi % 500 == 0:
            print(f"game {gi}/{len(games)} moments {len(mom['game'])} rows {len(rows_obs)} boom {len(boom_obs)} {time.time() - t0:.0f}s", flush=True)

    Mo = {k: np.array(v, dtype=np.int64) for k, v in mom.items()}
    n = len(Mo["game"])
    ROWS = np.stack(rows_obs)
    k1 = (Mo["k"] == 1) & (Mo["ok"] == 0)
    cen["moments"] = n
    for k_ in (1, 2, 3):
        cen[f"moments_k{k_}"] = int((Mo["k"] == k_).sum())
        cen[f"moments_k{k_}_ok"] = int(((Mo["k"] == k_) & (Mo["ok"] == 0)).sum())
    cen["moments_shown_not_subset_of_truth"] = int((Mo["ok"] == 1).sum())
    cen["moments_species_not_on_logged_team"] = int((Mo["ok"] == 2).sum())
    for c, lab in ((0, "equal"), (1, "observation_lacks_a_protocol_move"), (2, "observation_has_a_move_the_protocol_walker_lacks"), (3, "no_join")):
        cen[f"moments_protocol_shown_{lab}"] = int((Mo["proto"] == c).sum())
    has_cant = (Mo["cant_extra"] > 0).any(1)
    cen["moments_with_a_cant_named_move_absent_from_the_observation"] = int(has_cant.sum())
    ct_true = ct_false = 0
    for i in np.nonzero(has_cant)[0]:
        tr = set(Mo["truth"][i].tolist())
        for x in Mo["cant_extra"][i]:
            if x > 0:
                ct_true += int(x in tr)
                ct_false += int(x not in tr)
    cen["cant_named_moves_truly_on_the_set"] = ct_true
    cen["cant_named_moves_not_on_the_set"] = ct_false
    cen["moments_ok_with_cant_named_true_move_absent"] = int(sum(
        1 for i in np.nonzero(has_cant & (Mo["ok"] == 0))[0] if any(x > 0 and x in set(Mo["truth"][i].tolist()) for x in Mo["cant_extra"][i])))

    # ---- the 25 species (rule section 1; amendment 1.4)
    sp_n = collections.Counter(Mo["species"][k1].tolist())
    species25 = [sp for sp, _c in sorted(sp_n.items(), key=lambda kv: (-kv[1], kv[0]))[:25]]

    # ---- the swap plan of the k = 1 moments (amendment 1.7, 1.8), seeded, in index order
    T_keys = sorted(tmpl)
    T_idx = {k_: i for i, k_ in enumerate(T_keys)}
    alts = collections.defaultdict(list)
    for (sp, mv) in T_keys:
        alts[sp].append((mv, tmpl_n[(sp, mv)]))
    rng = np.random.default_rng(SEED)


    def draw(sp, barred):
        c = [(mv, w) for mv, w in alts.get(sp, ()) if mv not in barred]
        if not c:
            return 0
        w = np.array([x[1] for x in c], dtype=np.float64)
        return int(c[int(rng.choice(len(c), p=w / w.sum()))][0])


    plan = {k_: np.zeros(n, dtype=np.int64) for k_ in ("sw_new", "ct_old", "ct_new")}
    plan["sw_tmpl"] = np.full(n, -1, dtype=np.int64)
    plan["ct_tmpl"] = np.full(n, -1, dtype=np.int64)
    plan["ct_slot"] = np.full(n, -1, dtype=np.int64)
    for i in np.nonzero(k1)[0]:
        sp, a, j = int(Mo["species"][i]), int(Mo["shown"][i, 0]), int(Mo["slot"][i])
        new = draw(sp, {a})
        if new:
            plan["sw_new"][i] = new
            plan["sw_tmpl"][i] = T_idx[(sp, new)]
        else:
            cen["k1_moments_without_a_swap"] += 1
        o = P.read_opp(ROWS[Mo["rowidx"][i]][None], ix)
        others = [(jj, int(x)) for jj in range(ix.n_slots) if jj != j and o["species"][0, jj] > 0 for x in o["shown"][0, jj] if x > 0]
        for q in rng.permutation(len(others)):
            jj, c_old = others[int(q)]
            c_new = draw(int(o["species"][0, jj]), {int(x) for x in o["shown"][0, jj] if x > 0})
            if c_new:
                plan["ct_slot"][i], plan["ct_old"][i], plan["ct_new"][i] = jj, c_old, c_new
                plan["ct_tmpl"][i] = T_idx[(int(o["species"][0, jj]), c_new)]
                break
        else:
            cen["k1_moments_without_a_control"] += 1
    cen["k1_moments_with_swap"] = int((plan["sw_new"] > 0).sum())
    cen["k1_moments_with_control"] = int((plan["ct_slot"] >= 0).sum())
    cen["k1_moments_with_both"] = int(((plan["sw_new"] > 0) & (plan["ct_slot"] >= 0)).sum())

    # ---- the twenty named pairs (rule section 4; amendment 1.10): the whole pool, nothing left out
    c1 = collections.Counter(zip(Mo["species"][k1].tolist(), Mo["shown"][k1, 0].tolist()))
    cands = []
    for sp in species25:
        ns, c0 = counter.counts(sp, ())
        prior = tab["probs"][sp]
        ok_b = tab["legal"][sp] & ~tab["hp_family"] & counter.carried(sp)
        for a in np.nonzero(c0 >= 30)[0]:
            a = int(a)
            if c1.get((sp, a), 0) < 1:
                continue
            na, ca = counter.counts(sp, (a,))
            pba = (ca + 2.0 * prior) / (na + 2.0)
            pb = (c0 + 2.0 * prior) / (ns + 2.0)
            for b in np.nonzero(ok_b)[0]:
                b = int(b)
                if b == a:
                    continue
                cands.append(dict(species=SN[sp], species_num=sp, a=MN[a], a_num=a, b=MN[b], b_num=b, pool_sets_species=ns,
                                  pool_sets_a=na, pool_sets_a_and_b=int(ca[b]), pool_sets_b=int(c0[b]), prior_b=float(prior[b]),
                                  count_b_given_a=float(pba[b]), count_b=float(pb[b]), lift=float(np.log(pba[b]) - np.log(pb[b])),
                                  k1_moments_with_a=int(c1[(sp, a)])))
    cands.sort(key=lambda d: (-abs(d["lift"]), d["species_num"], d["a_num"], d["b_num"]))
    sal = nm["species_num"]["salamence"]
    fixed = {
        "written": time.strftime("%Y-%m-%d %H:%M:%S %Z"), "before_any_forward": True, "min_step": MIN_STEP, "every_nth_game": NTH,
        "species25": [dict(species=SN[sp], num=sp, k1_moments=sp_n[sp], pool_sets=counter.n_sets(sp)) for sp in species25],
        "named_pairs": cands[:20], "named_pairs_candidates": len(cands),
        "salamence": dict(species_num=sal, a="brickbreak", a_num=nm["move_num"]["brickbreak"],
                          fire=[["fireblast", nm["move_num"]["fireblast"]], ["flamethrower", nm["move_num"]["flamethrower"]]],
                          pool_sets=counter.n_sets(sal), pool_sets_brickbreak=counter.counts(sal, (nm["move_num"]["brickbreak"],))[0],
                          k1_moments_with_brickbreak=int(c1.get((sal, nm["move_num"]["brickbreak"]), 0))),
        "seed": SEED,
    }
    P.write_json_atomic(f"{OUT}/fixed.json", fixed)

    np.savez_compressed(f"{IDX}/moments.npz", **Mo, **plan)
    np.savez_compressed(f"{IDX}/templates.npz", species=np.array([k_[0] for k_ in T_keys]), move=np.array([k_[1] for k_ in T_keys]),
                        count=np.array([tmpl_n[k_] for k_ in T_keys]), vec=np.stack([tmpl[k_] for k_ in T_keys]))
    np.savez_compressed(f"{IDX}/rows.npz", obs=ROWS, mask=np.stack(rows_mask), meta=np.array(rows_meta))
    if boom_obs:
        np.savez_compressed(f"{IDX}/boom.npz", obs=np.stack(boom_obs), mask=np.stack(boom_mask),
                            **{k_: np.array(v) for k_, v in boom.items()})
    P.write_json_atomic(f"{IDX}/games.json", G)
    P.write_json_atomic(f"{IDX}/census.json", {
        "counts": dict(sorted(cen.items())), "pool": pool_info,
        "violations_by_species_move": dict(viol_by.most_common()), "violation_examples": viol_examples,
        "obs_ix": {f.name: getattr(ix, f.name) for f in ix.__dataclass_fields__.values()},
        "seconds": round(time.time() - t0, 1)})
    open(f"{IDX}/DONE", "w").write(time.strftime("%Y-%m-%d %H:%M:%S\n"))
    print(json.dumps(dict(sorted(cen.items())), indent=1))
    print("species25", [(d["species"], d["k1_moments"]) for d in fixed["species25"]])
    print("DONE", round(time.time() - t0, 1), "s", flush=True)
