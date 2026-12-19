"""Writes the ONE read spec of the Z1 / Z2 registration (PREREG §3) from this file's tables. A frozen record:
    python make_spec.py            (from this folder; prints the spec's sha256)

Two arms. `nom` = X74's three round-4 finals at 460M, the ARCHIVE COPIES nominated to the owner (STATUS §6 item 9),
pinned at the sha256 X74's Amendment 2 and X76's spec carry (X76's `lo2` arm). `pstar` = P* (the named baseline
`pstar_plateau`, X26 at 280M), ONE file, the same-deal control. Four team sets: the three unfamiliar panels (Z1) and
home72 (Z2), at unit seeds no registered read has played."""
import hashlib
import json
from pathlib import Path

HERE = Path(__file__).resolve().parent
PIN = "15136b61634b667bb9da5ccc6647ff9265238829"
ARCHIVE = "/home/goodlad/gen3ai_archive"
#: X74 lineage seed -> its round-4 final_model.zip sha256 (X74 PREREG Amendment 2; X76's spec, arm lo2; re-hashed at
#: this registration)
NOM = {7371: "8638213219123338c61b6ad488a6e23200c2a32bf66ea548a90b1e16b0a77b18",
       7372: "f9ca2dd0cb37d55b70d23c4c361dff36106e30b813794d76d64a126d13742a9c",
       7373: "e1f7ba5c61a133ea235966d97266abeb8a6b624ef867f48158a7d3c78e77735c"}
PSTAR = {"path": "models/rb_x26_s2601/checkpoints/checkpoint_280000170_steps.zip",
         "sha256": "814823c514fb791e3c6e671ba126f7d0fd90733098b0539bb85babe7c5ab91ed"}
U = ["forum72", "heldout72_hpfix", "p72"]
HOME = ["home72"]
UNIT_SEEDS = "400-459"
GAMES_PER_PANEL = 1200
CAND = {"nom": 1, "pstar": -1}


def con(panels):
    return {"arms": dict(CAND), "panels": list(panels)}


def spec():
    models = {f"nom_s{s}": {"arm": "nom", "seed": s, "ref": {
        "kind": "pinned", "sha256": sha,
        "path": f"{ARCHIVE}/x74_swap_dose/finals/r4/rb_x74_swapdose_s{s}/final_model.zip"}} for s, sha in NOM.items()}
    models["pstar"] = {"arm": "pstar", "seed": 2601, "ref": dict(PSTAR, kind="pinned")}
    contrasts = {"cand_U": con(U), "cand_home": con(HOME), "cand_F": con(["forum72"]),
                 "cand_H": con(["heldout72_hpfix"]), "cand_P": con(["p72"])}
    return {
        "schema": "gen3_read_spec_v1", "read": "z12_kakuna_2026-12-19",
        "prereg": "designs/research_state/measurements/z12_nominated_level_2026-12-19/PREREG.md", "pin": PIN,
        "note": ("Z1 and Z2 of the next-card review (reviews/next_card_2026-12-19.md): the LEVEL of X74's three "
                 "nominated round-4 finals (460M) against Kakuna, on the three unfamiliar panels (Z1: forum72, "
                 "heldout72_hpfix, p72) and on home72 (Z2), at FRESH deals: unit seeds 400-459, played by no "
                 "registered read. P* (one file) plays the same deals as the same-deal control. 1,200 games a file "
                 "a panel, 19,200 games, one state, one pin (15136b61, the read pin of X72, X74, X75 and X76). THE "
                 "DECIDING STATISTICS ARE NOT THIS RULE'S: rule b1_kakuna classifies contrasts of arms and knows no "
                 "level, so it plays, guards and assembles the read, and its verdict line (cand_U, cand_home, the net "
                 "cand_net = cand_home + cand_U; two-way intervals on 2 df, registered WEAK) is REPORTED. Z1's level "
                 "against 0.50 and Z2's cells are computed from the record's `inputs` by this folder's z12_rule.py "
                 "through the rule's own `contrast` (PREREG sections 4 and 5)."),
        "models": models,
        "anchor": {"kakuna": {"opponent": "metamon:Kakuna", "teamsets": U + HOME, "unit_seeds": UNIT_SEEDS,
                              "models": list(models)}},
        "decision": {"rule": "b1_kakuna", "allow_partial_at_stop": False, "params": {
            "group": "kakuna", "contrasts": contrasts, "reported_contrasts": ["cand_F", "cand_H", "cand_P"],
            "nets": {"cand_net": ["cand_home", "cand_U"]}, "level": 0.9, "games_per_panel": GAMES_PER_PANEL,
            "min_games_frac": 0.95, "bootstrap": {"draws": 10000, "seed": 20261219}}},
    }


if __name__ == "__main__":
    text = json.dumps(spec(), indent=1) + "\n"
    (HERE / "read_spec_kakuna.json").write_text(text)
    print(hashlib.sha256(text.encode()).hexdigest())
