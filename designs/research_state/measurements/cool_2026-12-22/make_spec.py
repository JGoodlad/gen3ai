"""Writes the ONE Kakuna read spec of the COOL registration (PREREG §8.1; Amendment 0) from this file's tables. A frozen
record:
    python make_spec.py            (from this folder; prints the spec's sha256)

H1 OPP-T's spec (``../h1_opp_t_2026-12-21/make_spec.py``, itself G3 SIXES') with the rows renamed. Two arms of three
files each, paired by parent lineage. `ctl` = X76's three round-1 finals at 480M (the nominated finals carried +20M
under the KL controller), the ARCHIVE COPIES, pinned at the sha256 of PREREG §3 (re-hashed by ``make_files.py
register``). `cool` = COOL's three forks of the same parents (+20M with the learning rate decayed by a cosine from
6.98e-5 to 1e-6), as `final` refs on three read SLOTS that stay empty until the forks have ended and the files
amendment has recorded their sha256. Four team sets: the three unfamiliar panels and home72, at the unit seeds PREREG
§8.1 fixes (``unit_seeds_check.py``: 940-979). The read is played ONLY if the gate cross reads AHEAD (PREREG §7)."""
import hashlib
import json
from pathlib import Path

HERE = Path(__file__).resolve().parent
PIN = "15136b61634b667bb9da5ccc6647ff9265238829"
ARCHIVE = "/home/goodlad/gen3ai_archive"
#: X76 lineage seed -> its round-1 final_model.zip sha256 (PREREG §3; the archive step's finals.json)
CTL = {7381: "57373ac7f74553e7eba15bf43a2ba64c2eeb28fab14f29e2b0b7fde3ecd05fca",
       7382: "121acf2b4d041768468ab95e77eb6e2f793528d3c136681488b16bba079fd098",
       7383: "b8c2e696af86bc404eefbc3f365c466e08b5a275ce8249931447156fc2571a74"}
SLOTS = f"{ARCHIVE}/cool/kakuna_slots"
MARKER = [f"{SLOTS}/SLOTS_VERIFIED", "COOL KAKUNA SLOTS VERIFIED"]
TARGET_STEP = 480000170
U = ["forum72", "heldout72_hpfix", "p72"]
HOME = ["home72"]
UNIT_SEEDS = "940-979"
GAMES_PER_PANEL = 800
LEVER = {"cool": 1, "ctl": -1}


def con(panels):
    return {"arms": dict(LEVER), "panels": list(panels)}


def spec():
    models = {}
    for s, sha in CTL.items():
        models[f"ctl_s{s}"] = {"arm": "ctl", "seed": s, "ref": {
            "kind": "pinned", "sha256": sha,
            "path": f"{ARCHIVE}/x76_swap_dose/finals/r1/rb_x76_swapdose_s{s}/final_model.zip"}}
    for s in CTL:
        models[f"cool_s{s}"] = {"arm": "cool", "seed": s, "ref": {
            "kind": "final", "run": f"{SLOTS}/cool_s{s}", "min_step": TARGET_STEP, "quiet_s": 300,
            "done_marker": list(MARKER)}}
    contrasts = {"cool_U": con(U), "cool_home": con(HOME), "cool_F": con(["forum72"]),
                 "cool_H": con(["heldout72_hpfix"]), "cool_P": con(["p72"])}
    return {
        "schema": "gen3_read_spec_v1", "read": "cool_kakuna_2026-12-22",
        "prereg": "designs/research_state/measurements/cool_2026-12-22/PREREG.md", "pin": PIN,
        "note": ("COOL of the next-card review (reviews/next_card_2026-12-22.md, candidate 2): does +20M with the learning "
                 "rate decayed by a cosine from 6.98e-5 to 1e-6 lift the nominated finals against Kakuna on unfamiliar "
                 "teams, at what price on home72? Arm cool = the three COOL forks at 480M (read slots, empty until the "
                 "files amendment records their sha256); arm ctl = X76's three round-1 finals at 480M (the same parents "
                 "carried +20M under the KL controller; archive copies, pinned). Panels forum72, heldout72_hpfix, p72 "
                 "and home72; unit seeds 940-979 (PREREG section 8.1: named by no committed read spec, carried by no "
                 "archived cell directory), 800 games a file a panel, 19,200 games, one state, one pin (15136b61, the "
                 "read pin of X72, X74, X75, X76, Z1/Z2 and Z3). PLAYED ONLY IF the gate cross (cool_rule.py gate) reads "
                 "AHEAD. Contrasts: cool_U and cool_home (cool minus ctl on the three unfamiliar panels and on home72); "
                 "the net cool_net = cool_home + cool_U is the owner's exchange rate of 1 (STATUS section 6 item 4); "
                 "cool_F / cool_H / cool_P are REPORTED."),
        "models": models,
        "anchor": {"kakuna": {"opponent": "metamon:Kakuna", "teamsets": U + HOME, "unit_seeds": UNIT_SEEDS,
                              "models": list(models)}},
        "decision": {"rule": "b1_kakuna", "allow_partial_at_stop": False, "params": {
            "group": "kakuna", "contrasts": contrasts, "reported_contrasts": ["cool_F", "cool_H", "cool_P"],
            "nets": {"cool_net": ["cool_home", "cool_U"]}, "level": 0.9, "games_per_panel": GAMES_PER_PANEL,
            "min_games_frac": 0.95, "bootstrap": {"draws": 10000, "seed": 20261222}}},
    }


if __name__ == "__main__":
    text = json.dumps(spec(), indent=1) + "\n"
    (HERE / "read_spec_kakuna.json").write_text(text)
    print(hashlib.sha256(text.encode()).hexdigest())
