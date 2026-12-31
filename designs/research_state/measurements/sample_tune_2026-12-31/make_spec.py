"""SAMPLE-TUNE: writes ``read_spec_kakuna.json`` (PREREG.md §8). Run once, from a checkout with its ``src`` on PYTHONPATH."""
import json
from pathlib import Path

HERE = Path(__file__).resolve().parent
SLOTS = "/home/goodlad/gen3ai_archive/sample_tune/kakuna_slots"
SEEDS = "1230-1309"                       # `python -m main.deals free --width 80`, 2026-12-31


def spec():
    files = {e["id"]: e for e in json.loads((HERE / "files.json").read_text())["calibrated"]}
    models = {f"ctl_s{s}": {"arm": "ctl", "seed": s, "ref": {"kind": "pinned", "sha256": files[f"ctl_s{s}"]["sha256"],
                                                          "path": files[f"ctl_s{s}"]["path"]}} for s in (7381, 7382, 7383)}
    models.update({f"samp_s{s}": {"arm": "samp", "seed": s, "ref": {
        "kind": "final", "run": f"{SLOTS}/samp_s{s}", "min_step": 480000170, "quiet_s": 300,
        "done_marker": [f"{SLOTS}/SLOTS_VERIFIED", "SAMPLE-TUNE KAKUNA SLOTS VERIFIED"]}} for s in (7381, 7382, 7383)})
    return {
        "schema": "gen3_read_spec_v1", "read": "sample_tune_kakuna_2026-12-31",
        "prereg": "designs/research_state/measurements/sample_tune_2026-12-31/PREREG.md",
        "pin": "19a9090497adcf76fa3e9cb00687eeacfe24333e",
        "note": "SAMPLE-TUNE: does +20M steps with 45 % of our own side's games on Smogon's 32 sample teams beat COOL's finals (the "
                "same parents, seeds, steps and learning-rate schedule, 8.7 %) against Kakuna when both sides pilot one of the 32? "
                "PLAYED ONLY IF tune_rule.py gate reads TUNED. The class is tune_rule.py verdict's paired statistic on the 32 as the "
                "whole list; this rule's own contrast samp_S clusters on teams as if they were a sample of teams and is REPORTED.",
        "models": models,
        "anchor": {"kakuna": {"opponent": "metamon:Kakuna", "teamsets": ["smogon32"], "unit_seeds": SEEDS, "models": list(models)}},
        "decision": {"rule": "b1_kakuna", "allow_partial_at_stop": False, "params": {
            "group": "kakuna", "contrasts": {"samp_S": {"arms": {"samp": 1, "ctl": -1}, "panels": ["smogon32"]}},
            "nets": {}, "level": 0.9, "games_per_panel": 1600, "min_games_frac": 0.95, "bootstrap": {"draws": 10000, "seed": 20261231}}}}


if __name__ == "__main__":
    (HERE / "read_spec_kakuna.json").write_text(json.dumps(spec(), indent=1) + "\n")
