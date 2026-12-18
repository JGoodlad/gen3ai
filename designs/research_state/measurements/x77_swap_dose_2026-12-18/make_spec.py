"""Writes X77's ONE read spec (PREREG §8.1) from this file's tables. A frozen record:
    python make_spec.py            (from this folder; prints the spec's sha256)

Four arms of three finals each, X76's read one registration later. `lo1` / `lo2` are X76's round-7 and round-8
ARCHIVE COPIES (600M and 620M; X76's read finals), pinned at the sha256 X76's Amendment 1 committed as
`../x76_swap_dose_2026-12-12/slots_K8.json` (READ from that file here, never retyped). `hi1` / `hi2` are the finals
of X77's round K - 1 and round K, K the READ ROUND the stop rule names (4..8), as `final` refs on six read SLOTS that
stay empty until the arm has stopped (§8.2): one spec serves every read round, because the arms are named by their
place relative to the read round and not by a step. `allow_partial_at_stop` is FALSE: X77 registers no stop and
never records a partial read."""
import hashlib
import json
from pathlib import Path

HERE = Path(__file__).resolve().parent
PIN = "15136b61634b667bb9da5ccc6647ff9265238829"
ARCHIVE = "/home/goodlad/gen3ai_archive"
#: X76's committed slots file (its Amendment 1): {"read_round": 8, "slots": {"prev_s738N": sha256 of the round-7
#: final_model.zip, "end_s738N": sha256 of the round-8 one}}; its own sha256 is pinned so a changed file is refused
X76_SLOTS = HERE.parent / "x76_swap_dose_2026-12-12" / "slots_K8.json"
X76_SLOTS_SHA256 = "d5a9958e010fee07bace16f0f49e582509d048da6051f3b2213cd167660be0d7"
X76_SEEDS = (7381, 7382, 7383)
X77_SEEDS = (7391, 7392, 7393)
SLOTS = f"{ARCHIVE}/x77_swap_dose/kakuna_slots"
MARKER = [f"{SLOTS}/SLOTS_VERIFIED", "X77 KAKUNA SLOTS VERIFIED"]
PANELS = ["forum72", "heldout72_hpfix", "p72"]
UNIT_SEEDS = "240-299"
GAMES_PER_PANEL = 1200
#: the lowest step a slot file can carry: round 3's target for `prev` (K - 1 >= 3), round 4's for `end` (K >= 4)
MIN_STEP = {"prev": 680_000_170, "end": 700_000_170}
LATE = {"lo1": -1, "lo2": -1, "hi1": 1, "hi2": 1}


def con(arms, panels=None):
    return {"arms": arms, "panels": panels or PANELS}


def x76_slots():
    if hashlib.sha256(X76_SLOTS.read_bytes()).hexdigest() != X76_SLOTS_SHA256:
        raise SystemExit(f"{X76_SLOTS} is not the file X76's Amendment 1 committed")
    doc = json.loads(X76_SLOTS.read_text())
    if doc["read_round"] != 8:
        raise SystemExit("X76's read round is not 8")
    return doc["slots"]


def spec():
    banked = x76_slots()
    models = {}
    for s in X76_SEEDS:
        for arm, rnd, slot in (("lo1", 7, "prev"), ("lo2", 8, "end")):
            models[f"{arm}_s{s}"] = {"arm": arm, "seed": s, "ref": {
                "kind": "pinned", "sha256": banked[f"{slot}_s{s}"],
                "path": f"{ARCHIVE}/x76_swap_dose/finals/r{rnd}/rb_x76_swapdose_s{s}/final_model.zip"}}
    for arm, slot in (("hi1", "prev"), ("hi2", "end")):
        for s in X77_SEEDS:
            models[f"{slot}_s{s}"] = {"arm": arm, "seed": s, "ref": {
                "kind": "final", "run": f"{SLOTS}/{slot}_s{s}", "min_step": MIN_STEP[slot], "quiet_s": 300,
                "done_marker": MARKER}}
    contrasts = {"late_U": con(LATE), "step_U": con({"hi2": 1, "lo2": -1}), "hi_U": con({"hi2": 1, "hi1": -1}),
                 "lo_U": con({"lo2": 1, "lo1": -1})}
    for tag, panel in (("F", "forum72"), ("H", "heldout72_hpfix"), ("P", "p72")):
        contrasts[f"late_{tag}"] = con(LATE, [panel])
    reported = [c for c in contrasts if c != "late_U"]
    return {
        "schema": "gen3_read_spec_v1", "read": "x77_kakuna_2026-12-18",
        "prereg": "designs/research_state/measurements/x77_swap_dose_2026-12-18/PREREG.md", "pin": PIN,
        "note": ("X77's Kakuna read (PREREG section 8): does swap dose PAST 620M, under an fp32 trunk, raise the "
                 "Kakuna win rate on unfamiliar teams? X76's read, one registration later. Four arms of three finals "
                 "each: lo1 / lo2 = X76's round-7 and round-8 archive copies (600M, 620M; X76's read finals), pinned at "
                 "the sha256 of X76's slots_K8.json; hi1 / hi2 = the finals of X77's round K - 1 and round K, K the "
                 "read round the stop rule names (4..8), as `final` refs on six read SLOTS (prev_*, end_*) that stay "
                 "empty until the arm has stopped. Panels forum72, heldout72_hpfix, p72; unit seeds 240-299 (FRESH "
                 "deals at this pin on these panels: 0-59 X67 and X72, 60-119 X74, 120-179 X75, 180-239 X76, on "
                 "which the six lo files were read), 1,200 games a final a panel, 43,200 games, one state, one pin "
                 "(15136b61, the read pin of X72, X74, X75 and X76), engine E6. DECIDING contrast: late_U = (hi1 + "
                 "hi2) - (lo1 + lo2): twice the mean difference between two blocks of finals whose dose centroids "
                 "are 20M x K apart, so pp per 80M = psi x 2 / K (x77_rule.per_80m). REPORTED: step_U (hi2 - lo2; it "
                 "gates the nomination), hi_U (hi2 - hi1, X77's last round alone), lo_U (lo2 - lo1, X76's round 8 "
                 "alone on fresh deals), late_F, late_H, late_P. A read round below 4 plays no Kakuna game. X77 is "
                 "launched only if X76's own Kakuna label is DOSE-PAYS (PREREG section 0)."),
        "models": models,
        "anchor": {"kakuna": {"opponent": "metamon:Kakuna", "teamsets": PANELS, "unit_seeds": UNIT_SEEDS,
                              "models": list(models)}},
        "decision": {"rule": "b1_kakuna", "allow_partial_at_stop": False, "params": {
            "group": "kakuna", "contrasts": contrasts, "reported_contrasts": reported, "nets": {}, "level": 0.9,
            "games_per_panel": GAMES_PER_PANEL, "min_games_frac": 0.95, "bootstrap": {"draws": 10000, "seed": 20261218}}},
    }


if __name__ == "__main__":
    out = HERE / "read_spec_kakuna.json"
    out.write_text(json.dumps(spec(), indent=1) + "\n")
    print(out.name, hashlib.sha256(out.read_bytes()).hexdigest())
