"""E1 of the EXPLOSION test, stage 2: the rates, R and its class (no model). Pure numpy over ``e1_count.py``'s chunks.

    e1_score.py <bank dir> <set-belief out dir> <explosion out dir>

Writes ``<explosion out>/result_e1.json``. Amendment 3 of the Explosion rule defines every choice.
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

    from main.insights.bank import bank_model as BM  # noqa: E402
    from main.insights.bank import bank_pure as P  # noqa: E402

    A_OUT, OUT = sys.argv[2], sys.argv[3]
    D = f"{OUT}/e1"
    REPS, SEED = 2000, 20261225
    t0 = time.time()
    if not os.path.exists(f"{D}/DONE"):
        sys.exit("the count is not finished")
    nm = BM.names()
    SNUM, SN = nm["species_num"], nm["species_name"]
    SH = json.load(open(f"{D}/shares.json"))
    SMOG = {int(k): v for k, v in SH["smogon"].items()}
    POOL = {int(k): v for k, v in SH["pool"].items()}
    NAMED = ["snorlax", "metagross", "forretress", "gengar", "claydol", "cloyster", "weezing", "regirock", "steelix", "exeggutor"]
    NAMED_N = [SNUM[s] for s in NAMED]
    OTHERS = sorted(k for k, v in SMOG.items() if v >= 0.20 and k not in NAMED_N)


    def load(paths):
        parts = [dict(np.load(p)) for p in paths]
        return {k: np.concatenate([q[k] for q in parts]) for k in parts[0]}


    own = load([f"{D}/own.npz"])
    pub = load(sorted(glob.glob(f"{D}/day_*.npz")))
    counts = {"own": json.load(open(f"{D}/own.json")),
              "public_logs": sum(json.load(open(f))["counts"].get("logs", 0) for f in glob.glob(f"{D}/day_*.json")),
              "public_rated_logs": sum(json.load(open(f))["counts"].get("logs_rated", 0) for f in glob.glob(f"{D}/day_*.json"))}


    def wshare(d, table):
        return np.array([table.get(int(s), 0.0) for s in d["sp"]])


    own["w"] = wshare(own, POOL)
    pub["w"] = wshare(pub, SMOG)


    def sums(d, sel, num, den):
        """Per-game sums of ``num`` and ``den`` on ``sel`` -> [G, 2]."""
        _g, s = P.group_sums(np.stack([num[sel], den[sel]], 1), d["g"][sel])
        return s


    def boot_ratio_of_ratios(sa, sb):
        """(R, lo, hi): R = (sum a0 / sum a1) / (sum b0 / sum b1), the two sides resampled independently by game."""
        point = (sa[:, 0].sum() / sa[:, 1].sum()) / (sb[:, 0].sum() / sb[:, 1].sum())
        rng = np.random.default_rng(SEED)
        out = []
        for _ in range(REPS):
            ia = rng.integers(0, len(sa), len(sa))
            ib = rng.integers(0, len(sb), len(sb))
            a, b = sa[ia].sum(0), sb[ib].sum(0)
            out.append((a[0] / a[1]) / (b[0] / b[1]))
        lo, hi = np.nanquantile(out, [0.025, 0.975])
        return float(point), float(lo), float(hi)


    def rate(d, sel, den):
        s = sums(d, sel, d["used"].astype(float), den)
        if len(s) == 0 or s[:, 1].sum() == 0:
            return {"value": None, "lo": None, "hi": None, "uses": 0, "denominator": 0.0, "games": 0}
        v = P.boot(s, P.stat_ratio, reps=REPS, seed=SEED)
        return P.num(v, uses=int(s[:, 0].sum()), denominator=float(s[:, 1].sum()), games=int(len(s)))


    def klass(r):
        p, lo, hi = r
        if hi < 1 and p < 0.5:
            return "SELF-PLAY-EXPLODES-LESS"
        if lo >= 0.67 and hi <= 1.5:
            return "ABOUT-AS-OFTEN"
        return "UNCLEAR"


    OWN_K = np.isin(own["kind"], (0, 1))
    PEOPLE = pub["rating"] >= 1500
    BAND = {"1500+": pub["rating"] >= 1500, "1300-1499": (pub["rating"] >= 1300) & (pub["rating"] < 1500),
            "below 1300": (pub["rating"] >= 0) & (pub["rating"] < 1300)}
    left_out = [SN[n] for n in NAMED_N if POOL.get(n, 0.0) == 0.0]
    use_named = [n for n in NAMED_N if POOL.get(n, 0.0) > 0.0]
    on = np.isin(own["sp"], use_named)
    pn = np.isin(pub["sp"], use_named)
    R = {"schema": "explosion_e1_v1", "written": time.strftime("%Y-%m-%d %H:%M:%S %Z"), "rule": f"{OUT}/VERDICT_RULE.md (Amendment 3)",
         "counts": counts, "intervals": "95 %, 2,000 seeded resamples of games (own and public resampled independently for R)",
         "named_species": NAMED, "named_left_out_pool_share_0": left_out,
         "shares": {SN[n]: {"smogon": SMOG.get(n), "pool": POOL.get(n), "pool_sets": SH["pool_sets"].get(str(n))} for n in NAMED_N},
         "others_with_smogon_share_0.2": [SN[n] for n in OTHERS]}

    # ---- reading (a) and R, pooled over the named species
    so = sums(own, OWN_K & on, own["used"].astype(float), own["w"])
    sp_ = sums(pub, PEOPLE & pn, pub["used"].astype(float), pub["w"])
    r_pooled = boot_ratio_of_ratios(so, sp_)
    R["E1"] = {"R_named_pooled": P.num(r_pooled), "class": klass(r_pooled),
               "own_reading_a": rate(own, OWN_K & on, own["w"]), "people_1500_reading_a": rate(pub, PEOPLE & pn, pub["w"])}
    # per species (own >= 200 true carrier-turns, people >= 200 effective carrier-turns)
    per = {}
    for n in use_named:
        oc = int((OWN_K & (own["sp"] == n) & (own["carrier"] == 1)).sum())
        pe = float(pub["w"][PEOPLE & (pub["sp"] == n)].sum())
        row = {"own_true_carrier_turns": oc, "people_effective_carrier_turns": pe,
               "own_reading_a": rate(own, OWN_K & (own["sp"] == n), own["w"]),
               "own_direct": rate(own, OWN_K & (own["sp"] == n) & (own["carrier"] == 1), np.ones(len(own["sp"]))),
               "people_1500_reading_a": rate(pub, PEOPLE & (pub["sp"] == n), pub["w"])}
        if oc >= 200 and pe >= 200:
            r = boot_ratio_of_ratios(sums(own, OWN_K & (own["sp"] == n), own["used"].astype(float), own["w"]),
                                     sums(pub, PEOPLE & (pub["sp"] == n), pub["used"].astype(float), pub["w"]))
            row["R"] = P.num(r)
            row["class"] = klass(r)
        per[SN[n]] = row
    R["E1"]["per_species"] = per
    oth = np.isin(pub["sp"], OTHERS)
    R["E1"]["people_1500_reading_a_all_others"] = rate(pub, PEOPLE & oth, pub["w"])

    # ---- beside: the direct own rate, by seat, by band, the side columns of people, reading (b)
    ones_o, ones_p = np.ones(len(own["sp"])), np.ones(len(pub["sp"]))
    car = OWN_K & (own["carrier"] == 1)
    bes = {"own_direct_all_carriers": rate(own, car, ones_o),
           "own_direct_named": rate(own, car & on, ones_o),
           "own_reading_a_past_selves": rate(own, (own["kind"] == 0) & on, own["w"]),
           "own_reading_a_trainee": rate(own, (own["kind"] == 1) & on, own["w"]),
           "own_direct_past_selves": rate(own, car & (own["kind"] == 0), ones_o),
           "own_direct_trainee": rate(own, car & (own["kind"] == 1), ones_o),
           "people_reading_a_by_band": {b: rate(pub, s & pn, pub["w"]) for b, s in BAND.items()},
           "R_by_band": {b: P.num(boot_ratio_of_ratios(so, sums(pub, s & pn, pub["used"].astype(float), pub["w"]))) for b, s in BAND.items()},
           "by_hp_band": {}, "by_turn_band": {},
           "reading_b_hindsight": {"own": rate(own, OWN_K & (own["hind"] == 1), ones_o),
                                   "own_named": rate(own, OWN_K & (own["hind"] == 1) & on, ones_o),
                                   "people_1500": rate(pub, PEOPLE & (pub["hind"] == 1), ones_p),
                                   "people_1500_named": rate(pub, PEOPLE & (pub["hind"] == 1) & pn, ones_p),
                                   **{f"people_{b}": rate(pub, s & (pub["hind"] == 1), ones_p) for b, s in BAND.items()}},
           "stage_a_choice_based_rate_past_selves": "0.090 [0.085, 0.094] (SET-BELIEF Stage A forecast table: the logged choice, not the executed move)"}
    for name, key, labels in (("by_hp_band", "hpb", ("above 67 %", "34-67 %", "below 34 %")), ("by_turn_band", "tb", ("turns 1-5", "6-15", "16+"))):
        for i, lab in enumerate(labels):
            so_b = sums(own, OWN_K & on & (own[key] == i), own["used"].astype(float), own["w"])
            sp_b = sums(pub, PEOPLE & pn & (pub[key] == i), pub["used"].astype(float), pub["w"])
            bes[name][lab] = {"own_reading_a": rate(own, OWN_K & on & (own[key] == i), own["w"]),
                              "own_direct": rate(own, car & on & (own[key] == i), ones_o),
                              "people_1500_reading_a": rate(pub, PEOPLE & pn & (pub[key] == i), pub["w"]),
                              "R": P.num(boot_ratio_of_ratios(so_b, sp_b)) if len(so_b) and len(sp_b) and sp_b[:, 0].sum() > 0 else None}
    R["beside"] = bes
    R["seconds"] = round(time.time() - t0, 1)
    P.write_json_atomic(f"{OUT}/result_e1.json", R)
    print("E1", R["E1"]["class"], R["E1"]["R_named_pooled"], f"{time.time() - t0:.0f}s", flush=True)
    print("DONE", flush=True)
