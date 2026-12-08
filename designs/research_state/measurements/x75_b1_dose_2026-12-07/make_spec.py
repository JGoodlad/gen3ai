"""Writes X75's three read specs (PREREG §8.1), one per read round L, from this file's tables. A frozen record:
    python make_spec.py            (from this folder; prints each spec's sha256)
`allow_partial_at_stop` is FALSE in all three: X75 registers no stop and never records a partial read.
`read_spec_kakuna_L2.json` is the spec the read STARTS on. `…_L1.json` and `…_L0.json` hold only the models and
the trend of their own read round; one of them replays in a FRESH state only if the arm stops with L < 2 (§8.2).
The nine banked dose files are the plateau tool's NODES in BOUNDARY-1's run dirs (read-only; the first periodic
checkpoint at or above the mark, below it + 500,000 steps), hashed at the draft; `d350` / `d400` are the leg-end
finals of X75's fork runs, as `final` refs on read slots; `nom` is X72's three round-4 archive copies."""
import hashlib
import json
from pathlib import Path

HERE = Path(__file__).resolve().parent
PIN = "15136b61634b667bb9da5ccc6647ff9265238829"
SEEDS = (5101, 5102, 5110)
NODES = {
    (5101, 200): ("checkpoint_200000105_steps.zip", "cb59b5311e9ddc2d8d0ce53975354bb8a3698cd019b81126b5dcf47f0e75dd65"),
    (5101, 250): ("checkpoint_250000144_steps.zip", "7be4f926e11efbfbae67f7b1ca5f925465da83c25c6f25bd260887ea8cdcf626"),
    (5101, 300): ("checkpoint_300000050_steps.zip", "506002871bf86263ee666e7811d515d5cdeaf09189cd7826b7bb4710a0616167"),
    (5102, 200): ("checkpoint_200000041_steps.zip", "654f68566e77f69cb3976be375ac522c6e3b813fa2783f5b62107a540b10c8df"),
    (5102, 250): ("checkpoint_250000029_steps.zip", "da803e155ec0e8b24175c802c8df621acdce042c150f716a80674727d722904a"),
    (5102, 300): ("checkpoint_300000143_steps.zip", "4ca42918d430cd86b32eda93711b1b15b78cec6b27f2a090494c6bdcc119acf7"),
    (5110, 200): ("checkpoint_200000204_steps.zip", "b778c5fab9cfa4e92ca9d3eeb365f5732d52f3f4c0d4fc9a3096ff4f1f45c8eb"),
    (5110, 250): ("checkpoint_250000178_steps.zip", "a7c4811e366d3be1224fcee878d4bad8dfc9fba039156ced1426e4491626c9c2"),
    (5110, 300): ("checkpoint_300000162_steps.zip", "33ce95dfc70dabe7d759beeccd3b5ade768004f9faf38a9c86d3aaf35df27a0d"),
}
NOM = {7341: "8512d06afed234f62f8fd5817fcbb67c4a3ce1743e607d38b5b2a20563e9ce8f",
       7342: "27ab1eeaf830359061d4875a791fe8bb4f1a0653fce6446600afcfc96ac7bff0",
       7343: "2cee2edb8a7d21a4b13fcfd74442c060646fc12b5ef0504070a4155c809feaf4"}
SLOTS = "/home/goodlad/gen3ai_archive/x75_b1_dose/kakuna_slots"
PANELS = ["forum72", "heldout72_hpfix", "p72"]
UNIT_SEEDS = "120-179"
GAMES_PER_PANEL = 1200
MARKS = {0: (200, 250, 300), 1: (200, 250, 300, 350), 2: (200, 250, 300, 350, 400)}
TREND = {0: {"d200": -1, "d300": 1},
         1: {"d200": -3, "d250": -1, "d300": 1, "d350": 3},
         2: {"d200": -2, "d250": -1, "d350": 1, "d400": 2}}


def model(mark, s):
    if mark <= 300:
        name, sha = NODES[(s, mark)]
        ref = {"kind": "pinned", "path": f"models/rb_b1c_s{s}/checkpoints/{name}", "sha256": sha}
    else:
        ref = {"kind": "final", "run": f"{SLOTS}/d{mark}_s{s}", "min_step": mark * 1_000_000, "quiet_s": 300,
               "done_marker": [f"{SLOTS}/SLOTS_VERIFIED_d{mark}", f"X75 KAKUNA SLOTS VERIFIED d{mark}"]}
    return {"arm": f"d{mark}", "seed": s, "ref": ref}


def con(arms):
    return {"arms": arms, "panels": PANELS}


def spec(L):
    models = {f"d{m}_s{s}": model(m, s) for m in MARKS[L] for s in SEEDS}
    for s, sha in NOM.items():
        models[f"nom_s{s}"] = {"arm": "nom", "seed": s, "ref": {
            "kind": "pinned",
            "path": f"/home/goodlad/gen3ai_archive/x72_swap_plateau/finals/r4/rb_x72_swapplat_s{s}/final_model.zip",
            "sha256": sha}}
    contrasts = {f"trend_L{L}": con(TREND[L]), "lead300_U": con({"d300": 1, "nom": -1})}
    reported = ["lead300_U"]
    if L >= 1:
        contrasts.update({"banked_U": con({"d300": 1, "d200": -1}), "step350_U": con({"d350": 1, "d300": -1}),
                          "lead350_U": con({"d350": 1, "nom": -1})})
        reported += ["banked_U", "step350_U", "lead350_U"]
    if L >= 2:
        contrasts.update({"step400_U": con({"d400": 1, "d300": -1}), "lead400_U": con({"d400": 1, "nom": -1})})
        reported += ["step400_U", "lead400_U"]
    n = len(models)
    return {
        "schema": "gen3_read_spec_v1",
        "read": f"x75_kakuna_L{L}_2026-12-07",
        "prereg": "designs/research_state/measurements/x75_b1_dose_2026-12-07/PREREG.md",
        "pin": PIN,
        "note": (f"X75's Kakuna read for read round L = {L} (PREREG section 8): the DOSE read of BOUNDARY-1's three "
                 f"from-scratch candidates over the marks {', '.join(str(m) + 'M' for m in MARKS[L])}. d200, d250, "
                 "d300 = the plateau tool's banked nodes of rb_b1c_s5101 / s5102 / s5110 (pinned periodic "
                 "checkpoints, read-only in BOUNDARY-1's run dirs); d350, d400 = the leg-end finals of X75's fork "
                 "runs rb_x75_b1c_s5101 / s5102 / s5110, as `final` refs on read SLOTS that stay empty until a dated "
                 "amendment pins their sha256; nom = X72's three round-4 finals (the networks nominated to the "
                 "owner). Panels forum72, heldout72_hpfix, p72; unit seeds 120-179 (FRESH deals: X72's read played "
                 "0-59, X74's 60-119, BOUNDARY-1's candidate read 0-35), 1,200 games a file a panel, "
                 f"{n * 3 * GAMES_PER_PANEL:,} games, one state, one pin (15136b61). DECIDING contrast: trend_L{L}, "
                 "the linear dose trend (x75_rule.TREND). The L2 spec is the one the read starts on; the L1 and L0 "
                 "specs replay in a fresh state only when the arm stops with L < 2, the L2 state abandoned unread."),
        "models": models,
        "anchor": {"kakuna": {"opponent": "metamon:Kakuna", "teamsets": PANELS, "unit_seeds": UNIT_SEEDS,
                              "models": list(models)}},
        "decision": {"rule": "b1_kakuna", "allow_partial_at_stop": False, "params": {
            "group": "kakuna", "contrasts": contrasts, "reported_contrasts": reported,
            "nets": {}, "level": 0.9, "games_per_panel": GAMES_PER_PANEL, "min_games_frac": 0.95,
            "bootstrap": {"draws": 10000, "seed": 20261207}}},
    }


if __name__ == "__main__":
    for L in (0, 1, 2):
        out = HERE / f"read_spec_kakuna_L{L}.json"
        out.write_text(json.dumps(spec(L), indent=1) + "\n")
        print(f"L{L} {hashlib.sha256(out.read_bytes()).hexdigest()}  {out.name}")
