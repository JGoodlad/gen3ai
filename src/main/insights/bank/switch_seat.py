"""The SWITCH test, an addition after the score (the rule's Amendment 2; it decides nothing): how far the spectator seat
is from the model's real one, on the control's trainee seats, where the same decision exists as both rows.

    switch_seat.py <bank dir> <set-belief out dir> <switch out dir>

Forwards the REAL rows of Stage B's past-self games once more (the forecast was not kept); reads the spectator rows
from ``switch_rows.py``'s files. Writes ``<switch out dir>/seat.npz`` and ``result_switch_seat.json``.
"""

if __name__ == "__main__":      # a script, run by path at a pin; importing it does nothing
    import os
    import runpy
    import sys

    runpy.run_path(os.path.join(sys.argv[1], "pin_boot.py"))["as_package"](sys.argv[1])
    import gzip  # noqa: E402
    import json  # noqa: E402
    import time  # noqa: E402

    import numpy as np  # noqa: E402
    import torch  # noqa: E402

    from agents import gen3_data  # noqa: E402
    from main.insights.bank import bank_model as BM  # noqa: E402
    from main.insights.bank import bank_pure as P  # noqa: E402
    from main.insights.bank import switch_pure as S  # noqa: E402

    A_OUT, OUT = sys.argv[2], sys.argv[3]
    SEEDS = (7371, 7372, 7373)
    D = f"{OUT}/selfspec"
    t0 = time.time()
    fixed = json.load(open(f"{A_OUT}/fixed.json"))
    games = BM.trace_games(fixed["min_step"])[::fixed["every_nth_game"]]

    if not os.path.exists(f"{OUT}/seat.npz"):
        models = {s: BM.load_final(s) for s in SEEDS}
        A, obs, mask = {k: [] for k in ("game", "turn", "n_moves", "result", "foe_switched", "foe_open")}, [], []
        spec = {f"{k}_{s}": [] for k in ("act", "win", "fc") for s in SEEDS}
        for f in sorted(x for x in os.listdir(D) if x.startswith("chunk_") and x.endswith(".json")):
            z = np.load(f"{D}/{f[:-5]}.npz")
            if "pos" not in z.files:
                continue
            q = {k: z[k] for k in z.files if k not in ("obs", "label")}
            for si, st in enumerate(json.load(open(f"{D}/{f}"))["seats"]):
                if st["who"] != "trainee":
                    continue
                g = BM.read_game(games[st["g"]])
                me, foe = st["seat"], ("p2" if st["seat"] == "p1" else "p1")
                rq = P.walk_record(BM.record_lines(g["records"][me]), me)
                if len(rq) != len(g["obs"]):
                    continue
                real = {r.turn: i for i, r in enumerate(rq) if not r.force}
                with gzip.open(f"{D}/lines/{st['g']:05d}.txt.gz", "rt", encoding="utf-8") as fh:
                    ch = S.walk_choices(fh.read().split("\n"))
                for i in np.flatnonzero((q["r_seat"] == si) & ~q["forced"]):
                    t = int(q["turn"][i])
                    b = ch.turns.get((foe, t))
                    if t not in real or b is None:
                        continue
                    A["game"].append(st["g"])
                    A["turn"].append(t)
                    A["n_moves"].append(int(q["mask"][i][6:10].sum()))
                    A["result"].append(ch.result[me])
                    A["foe_switched"].append(b.kind == S.SWITCH)
                    A["foe_open"].append(b.kind != S.UNSEEN and not b.no_choice and not b.held
                                         and not S.trapped_by_species(b.species, b.foe_species, lambda x: gen3_data.species.get(x).types))
                    obs.append(g["obs"][real[t]].astype(np.float32))
                    mask.append(g["mask"][real[t]].astype(bool))
                    for s in SEEDS:
                        spec[f"act_{s}"].append(float(q[f"act_{s}"][i][:6].sum()) if int(q[f"act_{s}"][i].argmax()) < 6 else 0.0)
                        spec[f"win_{s}"].append(float(q[f"win_{s}"][i]))
                        spec[f"fc_{s}"].append(float(q[f"intent_{s}"][i][7:].sum()))
        O, M = np.stack(obs), np.stack(mask)
        print(f"{len(O)} decisions {time.time() - t0:.0f}s", flush=True)
        out = {**{k: np.array(v) for k, v in A.items()}, **{f"spec_{k}": np.array(v) for k, v in spec.items()}}
        for s, pm in models.items():
            pol, r = pm._policy, {"act": [], "win": [], "fc": []}
            for lo in range(0, len(O), 256):
                mt = torch.as_tensor(M[lo: lo + 256])
                with torch.no_grad():
                    lg = pol.get_distribution(pm._pin(torch.as_tensor(O[lo: lo + 256]), mt)).distribution.logits.float()
                    fe = pol.features_extractor
                    p = torch.softmax(torch.where(mt, lg, torch.full_like(lg, -1e8)), 1)
                    r["act"].append(torch.where(p.argmax(1) < 6, p[:, :6].sum(1), torch.zeros(len(p))).numpy().copy())
                    r["win"].append(torch.sigmoid(fe.last_win_prob_logits[:, 0].float()).numpy().copy())
                    r["fc"].append(torch.softmax(fe.last_flat_intent_logits.float(), -1)[:, 7:].sum(1).numpy().copy())
            out.update({f"real_{k}_{s}": np.concatenate(v) for k, v in r.items()})
            print(s, f"{time.time() - t0:.0f}s", flush=True)
        np.savez_compressed(f"{OUT}/seat.tmp.npz", **out)
        os.replace(f"{OUT}/seat.tmp.npz", f"{OUT}/seat.npz")

    z = dict(np.load(f"{OUT}/seat.npz"))
    g = z["game"]
    R = {"schema": "switch_seat_v1", "written": time.strftime("%Y-%m-%d %H:%M:%S %Z"), "rule": f"{OUT}/VERDICT_RULE.md (Amendment 2: added after the score)",
         "note": "act = the share of all switches when a switch is the first choice, else 0", "decisions": int(len(g)), "games": int(len(np.unique(g))), "finals": {}}


    def mean(v, sel):
        return P.num(P.boot_mean(np.asarray(v, float)[sel], g[sel]), rows=int(sel.sum())) if sel.any() else None


    for s in SEEDS:
        sa, ra, o = z[f"spec_act_{s}"], z[f"real_act_{s}"], {}
        for nm, m in {"every row with a legal move": z["n_moves"] > 0, **{f"{n} legal moves": z["n_moves"] == n for n in (1, 2, 3, 4)}}.items():
            k = m & (sa >= 0.70)
            o[nm] = {"rows": int(m.sum()), "spectator_pick_is_such_a_switch": mean(sa >= 0.70, m), "real_pick_is_such_a_switch": mean(ra >= 0.70, m),
                     "of_the_spectators_switch_rows": {"the_real_pick_is_one_too": mean(ra >= 0.70, k), "the_real_pick_is_a_move": mean(ra == 0.0, k),
                                                       "spectator_win_chance": mean(z[f"spec_win_{s}"], k), "real_win_chance": mean(z[f"real_win_{s}"], k),
                                                       "result": mean(z["result"], k)}}
        fc = {}
        for src in ("spec", "real"):
            x = z[f"{src}_fc_{s}"]
            b = S.share_band(x, (0.0, 0.2, 0.5, 0.7, 0.9))
            fc[src] = {nm: {"forecast": mean(x, z["foe_open"] & (b == j)), "switched": mean(z["foe_switched"], z["foe_open"] & (b == j))}
                       for j, nm in enumerate(("below 0.20", "0.20-0.50", "0.50-0.70", "0.70-0.90", "0.90+"))}
            fc[src]["all"] = {"forecast": mean(x, z["foe_open"]), "switched": mean(z["foe_switched"], z["foe_open"])}
        R["finals"][str(s)] = {"picks": o, "forecast_of_past_selves": fc}
    P.write_json_atomic(f"{OUT}/result_switch_seat.json", R)
    print("DONE", f"{time.time() - t0:.0f}s", flush=True)
