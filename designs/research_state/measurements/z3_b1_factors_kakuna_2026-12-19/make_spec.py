"""Writes the TWO read specs of the Z3 registration (PREREG §2, §3) from this file's tables. A frozen record:
    python make_spec.py            (from this folder; prints each spec's sha256)

BOUNDARY-1's banked from-scratch files against Kakuna. Every file is the periodic checkpoint BOUNDARY-1's own look
played, pinned at the sha256 that look's committed `verdict.json` records
(`../boundary1_scratch_2026-11-09/record/look_50M/` and `look_100M/`), re-hashed in the run dirs at this registration.
The run dirs are BOUNDARY-1's protected ones: read, never written.

* `read_spec_breadth_50m.json` (Z3a): the twelve 50M files of the width x breadth 2 x 2 on forum72, the one panel
  unfamiliar to both breadth arms. DECIDING: `breadth_F`, BOUNDARY-1's own registered confirming contrast (its
  PREREG §6), at the dose where breadth was stopped.
* `read_spec_width_100m.json` (Z3b): the control and the wide cell's 100M files on the three unfamiliar panels.
  DECIDING: `width_U`, BOUNDARY-1's other registered confirming contrast, on the two cells that reached 100M."""
import hashlib
import json
from pathlib import Path

HERE = Path(__file__).resolve().parent
PIN = "15136b61634b667bb9da5ccc6647ff9265238829"
PREREG = "designs/research_state/measurements/z3_b1_factors_kakuna_2026-12-19/PREREG.md"
U = ["forum72", "heldout72_hpfix", "p72"]
#: arm -> {seed: (run, 50M step, 50M sha256, 100M step, 100M sha256)}; the 100M pair is None for the cells stopped at 50M
FILES = {
    "C": {5101: ("rb_b1c_s5101", 50000412, "f706243d811a3767ff7cc107eb09ced8d71e2e646c8a0c8902fee7fd4fdbbf8f",
                 100000127, "d833aab47f49a726753b60a35bb7d085fb70909e855b2bf9b46cef54c26db098"),
          5102: ("rb_b1c_s5102", 50000041, "c46ddab83c0b6473ea2e0a040bc321717cd89177271fd47977a7f771bfcacb45",
                 100000172, "32e1a8d0587f2463600a41107a1b431990de53b085c320312ae28e2642a43148"),
          5110: ("rb_b1c_s5110", 50000220, "cbcccec7e4822a034f36586e11b47d2154b26b8d2fc046e0845753efb9bc171f",
                 100000025, "21868790990e0ded79e710a2d747fa2f303a9047b8d3c41a1557a14848fa159b")},
    "W": {5103: ("rb_b1w_s5103", 50000086, "84227794ad05919476d90ec9d65068ac10fb57a9d09b0d4b9fe1425d66aefa84",
                 100000162, "c3cbd21c90a962af8b2ae18c3846118086e4f242e5e44a7eca0774ea227c0911"),
          5104: ("rb_b1w_s5104", 50000080, "e4f5d19199f11b8064877891d1cba4b442da3f329a5c91e65a64c9480abd6356",
                 100000089, "eb7f4c0d9897a4a8b07f4701ccd2de56b9c17e2beb7042c9f86ce64a9344d71c"),
          5111: ("rb_b1w_s5111", 50000117, "5d11bcb7a42285069d9141e077c220eea89214e911fa359f13f343a3fc56016c",
                 100000185, "6ed315c72db1f9145efa8956c70f126801a4fbd7ea34fa04ea8a52716c03469c")},
    "Br": {5105: ("rb_b1br_s5105", 50000082, "09774228297dde6c4038c0ad980d797d7364cebb6077e38a95de4746d052b513", None, None),
           5106: ("rb_b1br_s5106", 50000139, "756bddc0ce398c980fb78960b3aa12e5206a750aebc26ac746c895bc04909fc5", None, None),
           5112: ("rb_b1br_s5112", 50000126, "426e44334e00d3826097a99838dd36978f327c7a003cc4046f8b5b167510a340", None, None)},
    "WB": {5107: ("rb_b1wb_s5107", 50000127, "af79a96b281b8a26f585d293997c71e46aec84e155965fa5c869b687e2787e34", None, None),
           5108: ("rb_b1wb_s5108", 50000005, "4d8685165595fd1a0ed7c5e83de6fc934278f760fc119f79deab041119d66412", None, None),
           5113: ("rb_b1wb_s5113", 50000201, "d459e408dcede04afb78fcd5bcc9bca9ead7e8eb74e98d1a09dbe853b0b253da", None, None)},
}
BREADTH = {"Br": 0.5, "WB": 0.5, "C": -0.5, "W": -0.5}
WIDTH4 = {"W": 0.5, "WB": 0.5, "C": -0.5, "Br": -0.5}
WIDTH2 = {"W": 1, "C": -1}


def models(arms, at):
    out = {}
    for arm in arms:
        for seed, (run, s50, h50, s100, h100) in FILES[arm].items():
            step, sha = (s50, h50) if at == 50 else (s100, h100)
            out[f"{run[3:]}"] = {"arm": arm, "seed": seed, "ref": {
                "kind": "pinned", "sha256": sha, "path": f"models/{run}/checkpoints/checkpoint_{step}_steps.zip"}}
    return out


def read(name, note, mods, panels, seeds, contrasts, reported, boot_seed):
    return {"schema": "gen3_read_spec_v1", "read": name, "prereg": PREREG, "pin": PIN, "note": note, "models": mods,
            "anchor": {"kakuna": {"opponent": "metamon:Kakuna", "teamsets": panels, "unit_seeds": seeds,
                                  "models": list(mods)}},
            "decision": {"rule": "b1_kakuna", "allow_partial_at_stop": False, "params": {
                "group": "kakuna", "contrasts": contrasts, "reported_contrasts": reported, "nets": {}, "level": 0.9,
                "games_per_panel": 1200, "min_games_frac": 0.95, "bootstrap": {"draws": 10000, "seed": boot_seed}}}}


def specs():
    f = ["forum72"]
    a = read("z3a_b1_breadth_50m_2026-12-19",
             "Z3a of the next-card review: BOUNDARY-1's twelve from-scratch runs at 50M (the files its 50M look played, "
             "periodic checkpoints pinned by sha256) against Kakuna on forum72, the one panel unfamiliar to both "
             "breadth arms; unit seeds 460-519 (played by no registered read), 1,200 games a file, 14,400 games. "
             "DECIDING: breadth_F, the breadth main effect (Br + WB minus C + W, halved), BOUNDARY-1's own registered "
             "confirming contrast, never played because the breadth cells were stopped in-house at 50M. REPORTED: "
             "width_F, interaction_F and the two simple effects of breadth (narrow: Br - C; wide: WB - W).",
             models(("C", "W", "Br", "WB"), 50), f, "460-519",
             {"breadth_F": {"arms": BREADTH, "panels": f}, "width_F": {"arms": WIDTH4, "panels": f},
              "interaction_F": {"arms": {"WB": 1, "W": -1, "Br": -1, "C": 1}, "panels": f},
              "breadth_narrow_F": {"arms": {"Br": 1, "C": -1}, "panels": f},
              "breadth_wide_F": {"arms": {"WB": 1, "W": -1}, "panels": f}},
             ["width_F", "interaction_F", "breadth_narrow_F", "breadth_wide_F"], 20261220)
    b = read("z3b_b1_width_100m_2026-12-19",
             "Z3b of the next-card review: BOUNDARY-1's control cell (width 128) and wide cell (width 256) at 100M (the "
             "files its 100M survivor look played, periodic checkpoints pinned by sha256) against Kakuna on forum72, "
             "heldout72_hpfix and p72; unit seeds 520-579 (played by no registered read), 1,200 games a file a panel, "
             "21,600 games. DECIDING: width_U (W minus C on the three panels), BOUNDARY-1's own registered confirming "
             "contrast on the two cells that reached 100M. REPORTED: width_F, width_H, width_P.",
             models(("C", "W"), 100), U, "520-579",
             {"width_U": {"arms": WIDTH2, "panels": U}, "width_F": {"arms": WIDTH2, "panels": ["forum72"]},
              "width_H": {"arms": WIDTH2, "panels": ["heldout72_hpfix"]}, "width_P": {"arms": WIDTH2, "panels": ["p72"]}},
             ["width_F", "width_H", "width_P"], 20261221)
    return {"read_spec_breadth_50m.json": a, "read_spec_width_100m.json": b}


if __name__ == "__main__":
    for name, spec in specs().items():
        text = json.dumps(spec, indent=1) + "\n"
        (HERE / name).write_text(text)
        print(name, hashlib.sha256(text.encode()).hexdigest())
