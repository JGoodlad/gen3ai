"""Writes X76's ONE read spec (PREREG §8.1) from this file's tables. A frozen record:
    python make_spec.py            (from this folder; prints the spec's sha256)

Four arms of three finals each. `lo1` / `lo2` are X74's round-3 and round-4 ARCHIVE COPIES (440M and 460M; `lo2`
is the candidate nominated to the owner), pinned at the sha256 of their `finals.json`. `hi1` / `hi2` are the
finals of X76's round K - 1 and round K, K the READ ROUND the stop rule names (4..8), as `final` refs on six read
SLOTS that stay empty until the arm has stopped (§8.2): one spec serves every read round, because the arms are
named by their place relative to the read round and not by a step. `allow_partial_at_stop` is FALSE: X76 registers
no stop and never records a partial read."""
import hashlib
import json
from pathlib import Path

HERE = Path(__file__).resolve().parent
PIN = "15136b61634b667bb9da5ccc6647ff9265238829"
ARCHIVE = "/home/goodlad/gen3ai_archive"
#: X74 lineage seed -> (round-3 final_model.zip sha256, round-4 final_model.zip sha256), from each archive copy's
#: finals.json (x72_finals_v1), re-hashed at the registration
X74 = {7371: ("d28c5eb7ed068e9257bc9c4e3079a2de2cbc02fe7794014f05cf764369fced7e",
              "8638213219123338c61b6ad488a6e23200c2a32bf66ea548a90b1e16b0a77b18"),
       7372: ("62f4a72f7d53ccf6d4fe9a04d52f19f8c2e557c49c885fa55f0d55dd33a7941e",
              "f9ca2dd0cb37d55b70d23c4c361dff36106e30b813794d76d64a126d13742a9c"),
       7373: ("cfb32dc088ae16c1bb8e6bfd1c47b0c4bd9d69231307a558ede5aba29e02d123",
              "e1f7ba5c61a133ea235966d97266abeb8a6b624ef867f48158a7d3c78e77735c")}
X76_SEEDS = (7381, 7382, 7383)
SLOTS = f"{ARCHIVE}/x76_swap_dose/kakuna_slots"
MARKER = [f"{SLOTS}/SLOTS_VERIFIED", "X76 KAKUNA SLOTS VERIFIED"]
PANELS = ["forum72", "heldout72_hpfix", "p72"]
UNIT_SEEDS = "180-239"
GAMES_PER_PANEL = 1200
#: the lowest step a slot file can carry: round 3's target for `prev` (K - 1 >= 3), round 4's for `end` (K >= 4)
MIN_STEP = {"prev": 520_000_170, "end": 540_000_170}
LATE = {"lo1": -1, "lo2": -1, "hi1": 1, "hi2": 1}


def con(arms, panels=None):
    return {"arms": arms, "panels": panels or PANELS}


def spec():
    models = {}
    for s, (r3, r4) in X74.items():
        for arm, rnd, sha in (("lo1", 3, r3), ("lo2", 4, r4)):
            models[f"{arm}_s{s}"] = {"arm": arm, "seed": s, "ref": {
                "kind": "pinned", "sha256": sha,
                "path": f"{ARCHIVE}/x74_swap_dose/finals/r{rnd}/rb_x74_swapdose_s{s}/final_model.zip"}}
    for arm, slot in (("hi1", "prev"), ("hi2", "end")):
        for s in X76_SEEDS:
            models[f"{slot}_s{s}"] = {"arm": arm, "seed": s, "ref": {
                "kind": "final", "run": f"{SLOTS}/{slot}_s{s}", "min_step": MIN_STEP[slot], "quiet_s": 300,
                "done_marker": MARKER}}
    contrasts = {"late_U": con(LATE), "step_U": con({"hi2": 1, "lo2": -1}), "hi_U": con({"hi2": 1, "hi1": -1}),
                 "lo_U": con({"lo2": 1, "lo1": -1})}
    for tag, panel in (("F", "forum72"), ("H", "heldout72_hpfix"), ("P", "p72")):
        contrasts[f"late_{tag}"] = con(LATE, [panel])
    reported = [c for c in contrasts if c != "late_U"]
    return {
        "schema": "gen3_read_spec_v1", "read": "x76_kakuna_2026-12-12",
        "prereg": "designs/research_state/measurements/x76_swap_dose_2026-12-12/PREREG.md", "pin": PIN,
        "note": ("X76's Kakuna read (PREREG section 8): does swap dose PAST 460M, under an fp32 trunk, raise the "
                 "Kakuna win rate on unfamiliar teams? Four arms of three finals each: lo1 / lo2 = X74's round-3 and "
                 "round-4 archive copies (440M, 460M; lo2 = the networks nominated to the owner), pinned; hi1 / hi2 = "
                 "the finals of X76's round K - 1 and round K, K the read round the stop rule names (4..8), as `final` "
                 "refs on six read SLOTS (prev_*, end_*) that stay empty until the arm has stopped. Panels forum72, "
                 "heldout72_hpfix, p72; unit seeds 180-239 (FRESH deals: X72's read played 0-59, X74's 60-119, X75's "
                 "120-179), 1,200 games a final a panel, 43,200 games, one state, one pin (15136b61, the read pin of "
                 "X72, X74 and X75), engine E6. DECIDING contrast: late_U = (hi1 + hi2) - (lo1 + lo2): twice the mean "
                 "difference between two blocks of finals whose dose centroids are 20M x K apart, so pp per 80M = "
                 "psi x 2 / K (x76_rule.per_80m). REPORTED: step_U (hi2 - lo2; it gates the nomination), hi_U (hi2 - "
                 "hi1, X76's last round alone), lo_U (lo2 - lo1, X74's round 4 alone on fresh deals), late_F, late_H, "
                 "late_P. A read round below 4 plays no Kakuna game."),
        "models": models,
        "anchor": {"kakuna": {"opponent": "metamon:Kakuna", "teamsets": PANELS, "unit_seeds": UNIT_SEEDS,
                              "models": list(models)}},
        "decision": {"rule": "b1_kakuna", "allow_partial_at_stop": False, "params": {
            "group": "kakuna", "contrasts": contrasts, "reported_contrasts": reported, "nets": {}, "level": 0.9,
            "games_per_panel": GAMES_PER_PANEL, "min_games_frac": 0.95, "bootstrap": {"draws": 10000, "seed": 20261212}}},
    }


if __name__ == "__main__":
    out = HERE / "read_spec_kakuna.json"
    out.write_text(json.dumps(spec(), indent=1) + "\n")
    print(out.name, hashlib.sha256(out.read_bytes()).hexdigest())
