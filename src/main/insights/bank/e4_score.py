"""E4 of the EXPLOSION test, stage 2: the table, the intervals and the rule's class. Pure numpy (any pin).

    e4_score.py <bank dir> <out dir>

Reads every ``<out>/<tag>/`` with ``DONE`` (tags ``x74_<seed>`` and ``b1_<seed>``) and writes
``<out>/../result_e4.json`` and prints the tables. Amendment 2 of the Explosion rule defines every choice.
"""

if __name__ == "__main__":      # a script, run by path at a pin; importing it does nothing
    import os
    import runpy
    import sys

    runpy.run_path(os.path.join(sys.argv[1], "pin_boot.py"))["as_package"](sys.argv[1])
    import glob  # noqa: E402
    import json  # noqa: E402
    import time  # noqa: E402

    import numpy as np  # noqa: E402

    from main.insights.bank import bank_pure as P  # noqa: E402
    from main.insights.bank import e4_pure as E  # noqa: E402

    OUT = sys.argv[2]
    RESULT = os.path.join(os.path.dirname(OUT.rstrip("/")), "result_e4.json")
    REPS = 2000
    t0 = time.time()


    def load(tag):
        D = f"{OUT}/{tag}"
        z = [np.load(f) for f in sorted(glob.glob(f"{D}/chunk_*.npz")) if not f.endswith(".tmp.npz")]
        d = {k: np.concatenate([x[k] for x in z if len(x["cls"])]) for k in z[0].files}
        games = sum((json.load(open(f)) for f in sorted(glob.glob(f"{D}/games_*.json"))), [])
        cen = {}
        for f in sorted(glob.glob(f"{D}/census_*.json")):
            for k, v in json.load(open(f)).items():
                cen[k] = cen.get(k, 0) + v
        run_of = {g["gi"]: g["run"] for g in games}
        d["run"] = np.array([run_of[int(g)] for g in d["game"]])
        return d, games, cen, json.load(open(f"{D}/plan.json"))


    def resample(sums, reps=REPS, seed=20261225):
        """The resampled column sums [reps, K]: the same seeded draws of games as ``bank_pure.boot`` (so a plain mean
    gets the same interval), turned into per-game weights and multiplied, so wide sums never build a 3-D array."""
        g = len(sums)
        rng = np.random.default_rng(seed)
        step = max(1, min(reps, 4_000_000 // max(g, 1)))
        out = []
        for a in range(0, reps, step):
            idx = rng.integers(0, g, (min(step, reps - a), g))
            W = np.zeros((len(idx), g))
            np.add.at(W, (np.repeat(np.arange(len(idx)), g), idx.ravel()), 1.0)
            out.append(W @ sums)
        return np.concatenate(out)


    def cols_for(d, sel_rows):
        """Per-game sums: [F, top1, 1] for classes 1, 2, 3, 4, 5, then the matched blocks."""
        g = d["game"]
        blocks = []
        for c in (E.BOOM, E.BATON, E.FAINT_REPLACED, E.CONTROL, E.OURS_FORCED):
            m = (d["cls"] == c) & sel_rows
            blocks += [np.where(m, d["F"], 0.0), np.where(m, d["top1"], 0.0), m.astype(float)]
        return np.stack(blocks, 1), g


    def analyse(d, sel_rows):
        tgt3 = (d["cls"] == E.FAINT_REPLACED) & sel_rows
        tgt1 = (d["cls"] == E.BOOM) & sel_rows
        ctl = (d["cls"] == E.CONTROL) & sel_rows
        lit = ((d["cls"] == E.CONTROL) | (d["cls"] == E.OURS_FORCED)) & sel_rows
        base, g = cols_for(d, sel_rows)
        mats = [base]
        spans = {}
        pos = base.shape[1]
        for name, tgt, c, v in (("F_iv_matched_iii", tgt3, ctl, "F"), ("top1_iv_matched_iii", tgt3, ctl, "top1"),
                                ("F_literal_matched_iii", tgt3, lit, "F"), ("top1_literal_matched_iii", tgt3, lit, "top1"),
                                ("F_iv_matched_i", tgt1, ctl, "F"), ("top1_iv_matched_i", tgt1, ctl, "top1")):
            sp = np.unique(d["species"][tgt | c])
            S = len(sp)
            j = np.searchsorted(sp, d["species"])
            M = np.zeros((len(g), 3 * S))
            r = np.arange(len(g))
            M[r[tgt], j[tgt]] = 1.0
            M[r[c], S + j[c]] = d[v][c].astype(float)
            M[r[c], 2 * S + j[c]] = 1.0
            mats.append(M)
            spans[name] = (pos, pos + 3 * S)
            pos += 3 * S
        X = np.concatenate(mats, 1)
        _ug, sums = P.group_sums(X, g)
        RS = resample(sums)
        tot = sums.sum(0)

        def bt(stat):
            with np.errstate(divide="ignore", invalid="ignore"):
                pt = float(stat(tot))
                lo, hi = np.nanquantile(stat(RS), [0.025, 0.975])
            return pt, float(lo), float(hi)

        def blk(c, what):                     # class index 0..4, what 0 F / 1 top1 / 2 count
            return 3 * c + what

        def mean_of(c, what):
            return lambda s: s[..., blk(c, what)] / s[..., blk(c, 2)]

        def matched(name):
            a, b = spans[name]
            return lambda s: E.stat_matched(s[..., a:b])

        out = {"classes": {}, "control": {}, "ratios": {}}
        names = {0: "i", 1: "ii", 2: "iii", 3: "iv", 4: "v"}
        for c, nmc in names.items():
            code = (E.BOOM, E.BATON, E.FAINT_REPLACED, E.CONTROL, E.OURS_FORCED)[c]
            m = (d["cls"] == code) & sel_rows
            n = int(m.sum())
            row = {"n_turns": n, "n_games": int(len(np.unique(d["game"][m])))}
            if n:
                row["F"] = P.num(bt(mean_of(c, 0)))
                row["first_guess_share"] = P.num(bt(mean_of(c, 1)))
                row["holds_a_seat"] = float(d["seat"][m].mean())
                row["executed_share"] = float(d["executed"][m].mean())
                row["chosen_move_executed_share"] = float(d["chosen_executed"][m].mean())
                if code in (E.BOOM, E.FAINT_REPLACED):
                    for lab, e in (("executed", 1), ("not_executed", 0)):
                        mm = m & (d["executed"] == e)
                        if mm.any():
                            row[f"F_{lab}"] = P.num(P.boot_mean(d["F"][mm], d["game"][mm], reps=REPS), n=int(mm.sum()))
                if code == E.BATON:
                    pass
            out["classes"][nmc] = row
        tc = (d["cls"] == E.FAINT_REPLACED) & sel_rows
        ctl_sp = set(np.unique(d["species"][ctl]).tolist())
        out["control"]["iii_turns_whose_species_has_no_control"] = float(np.mean([s not in ctl_sp for s in d["species"][tc]])) if tc.any() else None
        for name in spans:
            out["control"][name] = P.num(bt(matched(name)))
        ratios = {}
        for c, nmc in ((0, "i"), (1, "ii"), (2, "iii")):
            if out["classes"][nmc]["n_turns"]:
                f = mean_of(c, 0)
                mf = matched("F_iv_matched_iii")
                ratios[f"F_{nmc}_over_F_iv"] = P.num(bt(lambda s, f=f, mf=mf: f(s) / mf(s)))
                t = mean_of(c, 1)
                mt = matched("top1_iv_matched_iii")
                ratios[f"first_guess_{nmc}_over_iv"] = P.num(bt(lambda s, t=t, mt=mt: t(s) / mt(s)))
        out["ratios"] = ratios
        return out


    def e4_class(per_final):
        """Amendment 2.7 on the point values; a ratio within 1 % (relative) of its bar is undecided."""
        def below(x, bar):
            if abs(x - bar) <= 0.01 * bar:
                return None
            return x < bar

        def atleast(x, bar):
            if abs(x - bar) <= 0.01 * bar:
                return None
            return x >= bar

        ex, dn = [], []
        for r in per_final:
            q = [r["ratios"].get(f"F_{c}_over_F_iv", {}).get("value") for c in ("i", "ii", "iii")]
            if any(v is None for v in q):
                return "UNCLEAR (a class has no turns)", []
            ex.append([below(v, 0.25) for v in q])
            dn.append([atleast(q[1], 0.5), atleast(q[2], 0.5)])
        if all(all(x is True for x in e) for e in ex):
            return "LABEL-EXPLAINS", ex
        if all(any(x is True for x in e) for e in dn):
            return "LABEL-DOES-NOT-EXPLAIN", ex
        return "UNCLEAR", ex


    def boom_table(d, sel_rows):
        """Stage A's forecast table (SET-BELIEF Amendment 1.12) on these rows: the opposing active truly carries the move."""
        pct = d["hp"] * 100.0
        near = np.abs(pct - np.rint(pct)) < 1e-3
        pct = np.where(near, np.rint(pct), pct)
        band = np.where(pct > 67, "above 67 %", np.where(pct >= 34, "34-67 %", "below 34 %"))
        base = sel_rows & (d["boom_move"] > 0) & (d["boom_used"] >= 0)
        used = d["boom_used"]
        bel = P.sigmoid(np.nan_to_num(d["boom_bel"]))
        tabs = {}
        for lab, sel in [("all", base)] + [(b, base & (band == b)) for b in ("above 67 %", "34-67 %", "below 34 %")]:
            if not sel.any():
                continue
            gg = d["game"][sel]
            c = lambda v: P.num(P.boot_mean(v[sel], gg, reps=REPS))     # noqa: E731
            tabs[lab] = {"rows": int(sel.sum()), "games": int(len(np.unique(gg))), "belief": c(bel), "forecast": c(d["boom_F"]),
                         "used": c((used == 1).astype(float)), "holds_a_seat": float(d["boom_seat"][sel].mean()),
                         "forecast_on_turns_it_was_used": float(d["boom_F"][sel & (used == 1)].mean()) if (sel & (used == 1)).any() else None,
                         "forecast_on_turns_it_was_not": float(d["boom_F"][sel & (used == 0)].mean()) if (sel & (used == 0)).any() else None,
                         "belief_on_turns_it_was_used": float(bel[sel & (used == 1)].mean()) if (sel & (used == 1)).any() else None,
                         "already_shown_rows": int(d["shown_boom"][sel].sum()),
                         "forecast_quantiles_50_90_99_max": [float(x) for x in np.quantile(d["boom_F"][sel], [0.5, 0.9, 0.99, 1.0])]}
        return tabs


    R = {"schema": "explosion_e4_v1", "written": time.strftime("%Y-%m-%d %H:%M:%S %Z"),
         "rule": "~/.cache/gen3ai/handoffs/explosion_2026-12-25/VERDICT_RULE.md (Amendment 1.2, Amendment 2)", "lines": {}}
    for tag in sorted(os.path.basename(p) for p in glob.glob(f"{OUT}/*") if os.path.exists(f"{p}/DONE")):
        d, games, cen, plan = load(tag)
        allr = np.ones(len(d["cls"]), dtype=bool)
        cls_counts = {E.CLASS_NAMES.get(c, "not a named move"): int((d["cls"] == c).sum()) for c in range(7)}
        rec = {"plan": plan, "census": cen, "class_counts": cls_counts, "rows": int(len(d["cls"])),
               "games_used": int(len(np.unique(d["game"]))), "mover_species_agrees_with_obs": float(d["species_agrees"].mean()),
               "all_games": analyse(d, allr), "boom_table": boom_table(d, allr)}
        if tag.startswith("x74_"):
            own = d["run"] == f"rb_x74_swapdose_s{tag[4:]}"
            rec["own_run_games_only"] = analyse(d, own)
        R["lines"][tag] = rec
        print(tag, "rows", rec["rows"], cls_counts, f"{time.time() - t0:.0f}s", flush=True)

    x74 = [R["lines"][t]["all_games"] for t in ("x74_7371", "x74_7372", "x74_7373") if t in R["lines"]]
    if len(x74) == 3:
        cl, detail = e4_class(x74)
        R["e4_class_x74"] = {"class": cl, "below_a_quarter_per_final_i_ii_iii": detail}
    b1 = [R["lines"][t]["all_games"] for t in ("b1_s5101", "b1_s5102", "b1_s5110") if t in R["lines"]]
    if len(b1) == 3:
        cl, detail = e4_class(b1)
        R["e4_rule_applied_to_b1_descriptive"] = {"class": cl, "below_a_quarter_per_final_i_ii_iii": detail,
                                                  "note": "no class is attached to BOUNDARY-1 by the rule; shown for reading only"}
    R["seconds"] = round(time.time() - t0, 1)
    P.write_json_atomic(RESULT, R)


    def f5(x):
        return f"{x['value']:.4f} [{x['lo']:.4f}, {x['hi']:.4f}]" if x and x.get("value") is not None else "-"


    for tag, rec in R["lines"].items():
        a = rec["all_games"]
        print(f"\n== {tag}: rows {rec['rows']}, games {rec['games_used']}")
        for c in ("i", "ii", "iii", "iv", "v"):
            r = a["classes"][c]
            print(f"  ({c}) n={r['n_turns']} games={r['n_games']} F={f5(r.get('F'))} first={f5(r.get('first_guess_share'))} seat={r.get('holds_a_seat', 0):.3f} exec={r.get('executed_share', 0):.3f}")
        print("  control:", {k: (f5(v) if isinstance(v, dict) else v) for k, v in a["control"].items()})
        print("  ratios:", {k: f5(v) for k, v in a["ratios"].items()})
        print("  boom table:", {k: (v["rows"], f5(v["belief"]), f5(v["forecast"]), f5(v["used"])) for k, v in rec["boom_table"].items()})
    print("\nX74 class:", R.get("e4_class_x74"))
    print("B1 (descriptive):", R.get("e4_rule_applied_to_b1_descriptive"))
    print("written", RESULT)
