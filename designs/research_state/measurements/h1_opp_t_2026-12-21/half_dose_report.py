"""H1 OPP-T: D10, the REPORTED half-dose figure (PREREG §6.1). A record of the registration; it decides nothing.

    python half_dose_report.py --legs F.json H.json P.json --out half_dose.json

D10 is the gate's statistic (PREREG §6.2) on the half-dose files: each fork's 470M node (`opt10_s738N`) against the
control's banked 470M node (`ctl10_s738N`), on the same three unfamiliar-panel legs, against G1's seven references.
The inputs are the three `report.json` of `python -m main.refcal.cross --registration h1_opp_t_half` (schema
`h1_opp_t_half_leg_v1`); the six files are `files_half.json`'s (`make_files.py register-half`, then `arm-half`).

THE ARITHMETIC IS THE FROZEN RULE'S OWN: `file_stats` and `gate_stat` are imported from `h1_rule.py` beside this file
(read-only, by path; nothing of it is changed or restated), with each half-dose row handed over under its lineage's
gate row name (`ctl10_s7381` as `ctl_s7381`, `opt10_s7381` as `opt_s7381`). So D10, its floored variance and its
90 % interval are computed exactly as D is.

WHAT IS NOT TAKEN FROM THE RULE: its class. `gate_stat` also returns one of the gate's class words; this script
drops it and prints none. D10 is REPORTED with its interval: it is never `AHEAD`, `NOT-SEPARATED` or `BEHIND`, it
never licenses or forbids a Kakuna game, and `h1_rule.py gate` and `verdict` never read it. It says whether a later
arm could be read at half the dose (the review's §1.4).

Exit 0: D10 reported. Exit 6: NOT REPORTED (a leg missing, not read, not the registered leg / rows / references /
pin, two legs under one regime, two venues): no figure is printed. Exit 1: `files_half.json` is not the six
registered rows yet.
"""
import argparse
import importlib.util
import json
import math
import sys
from pathlib import Path

HERE = Path(__file__).resolve().parent
FILES = HERE / "files_half.json"
G1_FILES = HERE.parent / "g1_refcal_2026-12-19" / "files.json"
RULE = HERE / "h1_rule.py"
REPORT_SCHEMA = "h1_opp_t_half_leg_v1"
SEEDS = (7381, 7382, 7383)
ROWS = tuple(f"ctl10_s{s}" for s in SEEDS) + tuple(f"opt10_s{s}" for s in SEEDS)


def frozen_rule():
    """`h1_rule.py`, loaded by path under a name of its own (it is a record: nothing else imports it)."""
    spec = importlib.util.spec_from_file_location("h1_rule_frozen_record", RULE)
    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)
    return mod


def gate_row(half_row):
    """The gate row name of a half-dose row's lineage: `ctl10_s7381` -> `ctl_s7381`, `opt10_s7381` -> `opt_s7381`."""
    arm, seed = half_row.split("_s")
    return f"{arm[:-2]}_s{seed}"


def registered():
    """(row sha256 by id, row step by id, reference ids, reference sha256) from the committed manifests."""
    doc = json.loads(FILES.read_text())
    rows = {e["id"]: e for e in doc["calibrated"]}
    if tuple(rows) != ROWS:
        raise SystemExit(f"{FILES}: rows {list(rows)} are not the registered six {list(ROWS)} (Amendment 1 adds the "
                         f"three forks' 470M nodes before any game)")
    g1 = json.loads(G1_FILES.read_text())
    refs = [(e["id"], e["sha256"]) for e in g1["references"]]
    if [(e["id"], e["sha256"]) for e in doc["references"]] != refs:
        raise SystemExit(f"{FILES}: its references are not G1's seven, in order")
    return ({k: e["sha256"] for k, e in rows.items()}, {k: e["step"] for k, e in rows.items()},
            [i for i, _ in refs], [s for _, s in refs])


def leg_problems(rep, leg, rows, ref_ids, ref_shas, pairs, pin):
    """`h1_rule.py`'s `leg_problems`, for this leg's schema and rows."""
    want = {"schema": REPORT_SCHEMA, "leg": leg, "panel": leg, "read": True, "rehearsal": False, "pairs": pairs,
            "play_pin": pin, "row_ids": list(ROWS), "row_sha256": [rows[r] for r in ROWS], "col_ids": ref_ids,
            "col_sha256": ref_shas}
    probs = [f"{leg}: {k} is {rep.get(k)!r}, not {v!r}" for k, v in want.items() if rep.get(k) != v]
    if rep.get("inconclusive"):
        probs.append(f"{leg}: the leg lists inconclusive reasons")
    if len(rep.get("regime_ids") or []) != 1:
        probs.append(f"{leg}: {len(rep.get('regime_ids') or [])} regimes, not one")
    pc = rep.get("pair_counts")
    if not (isinstance(pc, list) and len(pc) == 6 and all(len(r) == 7 and all(sum(c) == pairs for c in r) for r in pc)):
        probs.append(f"{leg}: pair_counts is not 6 x 7 cells of exactly {pairs} pairs")
    return probs


def report(leg_paths):
    rule = frozen_rule()
    legs = list(rule.U)
    rows, steps, ref_ids, ref_shas = registered()
    reps = [json.loads(Path(p).read_text()) for p in leg_paths]
    probs = []
    if sorted(str(r.get("leg")) for r in reps) != sorted(legs):
        probs.append(f"the legs are {[r.get('leg') for r in reps]}, not one each of {legs}")
    else:
        reps.sort(key=lambda r: legs.index(r["leg"]))
        for r in reps:
            probs += leg_problems(r, r["leg"], rows, ref_ids, ref_shas, rule.PAIRS, rule.PLAY_PIN)
        regs = [x for r in reps for x in (r.get("regime_ids") or [])]
        if len(set(regs)) != len(regs):
            probs.append(f"two legs share a regime id: {regs}")
        venues = sorted({(v.get("device"), v.get("backend")) for r in reps for v in (r.get("played_on") or [])})
        if len(venues) != 1:
            probs.append(f"the legs were played on {venues}, not one venue")
    out = {"schema": "h1_opp_t_half_dose_v1", "status": "REPORTED", "decides": "nothing",
           "prereg": "designs/research_state/measurements/h1_opp_t_2026-12-21/PREREG.md §6.1", "rows": list(ROWS),
           "row_steps": steps, "references": ref_ids, "legs": legs, "not_reported": probs}
    if probs:
        return out
    counts = {r: [rep["pair_counts"][i] for rep in reps] for i, r in enumerate(ROWS)}
    h, vg = {}, {}
    for r in ROWS:
        h[gate_row(r)], vg[gate_row(r)] = rule.file_stats(counts[r])
    st = rule.gate_stat(h, vg)
    per_panel = {}
    for k, leg in enumerate(legs):
        hp = {gate_row(r): rule.file_stats([counts[r][k]])[0] for r in ROWS}
        per_panel[leg] = math.fsum(hp[f"opt_s{s}"] - hp[f"ctl_s{s}"] for s in SEEDS) / 3
    return dict(out, H_pp={r: h[gate_row(r)] for r in ROWS}, d10_pp=st["d_pp"], D10_pp=st["D_pp"], lo_pp=st["lo_pp"],
                hi_pp=st["hi_pp"], level=st["level"], half_width_pp=st["half_width_pp"], se_pp=st["se_pp"],
                s2_pp2=st["s2_pp2"], v_game_pp2=st["v_game_pp2"], v_floor_pp2=st["v_floor_pp2"], v_pp2=st["v_pp2"],
                variance_that_ran="the sample variance of the three pairs" if st["labels"] else "the floor",
                student_t_2df=st["reported"]["student_t_2df"], per_panel_D10_pp=per_panel,
                note=("the gate's statistic (h1_rule.py file_stats and gate_stat) on the 470M nodes; REPORTED, with "
                      "none of the gate's class words; it licenses and forbids nothing"))


def main(argv):
    ap = argparse.ArgumentParser(prog="half_dose_report.py")
    ap.add_argument("--legs", nargs=3, required=True, help="the three panel legs' report.json of h1_opp_t_half")
    ap.add_argument("--out", required=True)
    a = ap.parse_args(argv)
    out = report(a.legs)
    Path(a.out).write_text(json.dumps(out, indent=1) + "\n")
    if out["not_reported"]:
        print("H1 OPP-T half-dose leg: D10 NOT REPORTED (it decides nothing either way)"
              + "".join(f"\n  - {p}" for p in out["not_reported"]))
        return 6
    d = out["d10_pp"]
    print(f"H1 OPP-T half-dose leg, REPORTED (decides nothing; no class): D10 = {out['D10_pp']:+.2f} pp "
          f"[{out['lo_pp']:+.2f}, {out['hi_pp']:+.2f}] (90 %; {out['variance_that_ran']} ran); pairs "
          + ", ".join(f"{k} {v:+.2f}" for k, v in d.items())
          + "; Student-t on 2 df [{lo_pp:+.2f}, {hi_pp:+.2f}]".format(**out["student_t_2df"]))
    return 0


if __name__ == "__main__":
    sys.exit(main(sys.argv[1:]))
