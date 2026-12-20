"""Writes the ONE Kakuna read spec of the G3 SIXES registration (PREREG §8) from this file's tables. A frozen record:
    python make_spec.py            (from this folder; prints the spec's sha256)

Two arms of three files each, paired by parent lineage. `ctl` = X76's three round-1 finals at 480M (the nominated
finals carried +20M at the unchanged recipe), the ARCHIVE COPIES, pinned at the sha256 their `finals.json` records
(re-hashed at this registration). `six` = G3's three forks of the same parents (+20M with half of both sides' teams
from `x62_recomb_v1`), as `final` refs on three read SLOTS that stay empty until the forks have ended and Amendment 1
has recorded their sha256. Four team sets: the three unfamiliar panels and home72, at unit seeds no registered read
has named. The read is played ONLY if the gate cross reads AHEAD (PREREG §7)."""
import hashlib
import json
from pathlib import Path

HERE = Path(__file__).resolve().parent
PIN = "15136b61634b667bb9da5ccc6647ff9265238829"
ARCHIVE = "/home/goodlad/gen3ai_archive"
#: X76 lineage seed -> its round-1 final_model.zip sha256 (the archive step's finals.json; re-hashed 2026-12-20)
CTL = {7381: "57373ac7f74553e7eba15bf43a2ba64c2eeb28fab14f29e2b0b7fde3ecd05fca",
       7382: "121acf2b4d041768468ab95e77eb6e2f793528d3c136681488b16bba079fd098",
       7383: "b8c2e696af86bc404eefbc3f365c466e08b5a275ce8249931447156fc2571a74"}
SLOTS = f"{ARCHIVE}/g3_sixes/kakuna_slots"
MARKER = [f"{SLOTS}/SLOTS_VERIFIED", "G3 SIXES KAKUNA SLOTS VERIFIED"]
TARGET_STEP = 480000170
U = ["forum72", "heldout72_hpfix", "p72"]
HOME = ["home72"]
UNIT_SEEDS = "800-839"
GAMES_PER_PANEL = 800
LEVER = {"six": 1, "ctl": -1}


def con(panels):
    return {"arms": dict(LEVER), "panels": list(panels)}


def spec():
    models = {}
    for s, sha in CTL.items():
        models[f"ctl_s{s}"] = {"arm": "ctl", "seed": s, "ref": {
            "kind": "pinned", "sha256": sha,
            "path": f"{ARCHIVE}/x76_swap_dose/finals/r1/rb_x76_swapdose_s{s}/final_model.zip"}}
    for s in CTL:
        models[f"six_s{s}"] = {"arm": "six", "seed": s, "ref": {
            "kind": "final", "run": f"{SLOTS}/six_s{s}", "min_step": TARGET_STEP, "quiet_s": 300,
            "done_marker": list(MARKER)}}
    contrasts = {"six_U": con(U), "six_home": con(HOME), "six_F": con(["forum72"]),
                 "six_H": con(["heldout72_hpfix"]), "six_P": con(["p72"])}
    return {
        "schema": "gen3_read_spec_v1", "read": "g3_sixes_kakuna_2026-12-20",
        "prereg": "designs/research_state/measurements/g3_sixes_2026-12-20/PREREG.md", "pin": PIN,
        "note": ("G3 SIXES of the next-card review (reviews/next_card_2026-12-19.md): does +20M with half of both "
                 "sides' teams from the recombined-sixes corpus x62_recomb_v1 lift the nominated finals against "
                 "Kakuna on unfamiliar teams, at what price on home72? Arm six = the three G3 forks at 480M (read "
                 "slots, empty until Amendment 1 records their sha256); arm ctl = X76's three round-1 finals at 480M "
                 "(the same parents carried +20M at the unchanged recipe; archive copies, pinned). Panels forum72, "
                 "heldout72_hpfix, p72 and home72; unit seeds 800-839 (named by no registered read), 800 games a file "
                 "a panel, 19,200 games, one state, one pin (15136b61, the read pin of X72, X74, X75, X76 and Z1/Z2). "
                 "PLAYED ONLY IF the gate cross (g3_rule.py gate) reads AHEAD. Contrasts: six_U and six_home (six "
                 "minus ctl on the three unfamiliar panels and on home72); the net six_net = six_home + six_U is the "
                 "owner's exchange rate r = 1 (STATUS section 6 item 4); six_F / six_H / six_P are REPORTED."),
        "models": models,
        "anchor": {"kakuna": {"opponent": "metamon:Kakuna", "teamsets": U + HOME, "unit_seeds": UNIT_SEEDS,
                              "models": list(models)}},
        "decision": {"rule": "b1_kakuna", "allow_partial_at_stop": False, "params": {
            "group": "kakuna", "contrasts": contrasts, "reported_contrasts": ["six_F", "six_H", "six_P"],
            "nets": {"six_net": ["six_home", "six_U"]}, "level": 0.9, "games_per_panel": GAMES_PER_PANEL,
            "min_games_frac": 0.95, "bootstrap": {"draws": 10000, "seed": 20261220}}},
    }


if __name__ == "__main__":
    text = json.dumps(spec(), indent=1) + "\n"
    (HERE / "read_spec_kakuna.json").write_text(text)
    print(hashlib.sha256(text.encode()).hexdigest())
