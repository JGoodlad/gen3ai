"""Writes the THREE read specs of the wide reads' registration (PREREG §2, §3) from this file's tables. A frozen record:
    python make_spec.py            (from this folder; prints each spec's sha256)
    python make_spec.py --smoke DIR    the OPERATOR's pipeline smoke (PREREG §12): two specs written to DIR, a
                                       directory OUTSIDE the repo, at unit seed 9991, which no read names

Rule `b1_kakuna` takes ONE anchor group in which every file plays every panel at one seed range, so a leg with its own
files, panels or game count is a spec of its own:

* `read_spec_gap.json` (leg i, the wide gap): the three nominated finals and P* on `wide72` and on `nonwide72`, the
  SAME unit seeds on both panels, 1,200 games a file a panel.
* `read_spec_lever.json` (leg ii, the lever on banked files): the five procedural forks against their eight controls
  and BOUNDARY-1's breadth cell against its control cell at 50M, on `wide72`, 600 games a file.
* `read_spec_lever_nonwide.json` (leg ii-b, REPORTED and strikeable): leg ii's nineteen files on `nonwide72`, on leg
  ii's unit seeds (another panel, so other deals). Struck by deleting this spec and its PREREG section before the page
  lands: `python make_spec.py --strike-iib` writes the other two only and removes the file.

Every path, step and sha256 is taken from a committed record that already played the file, and each file was re-hashed
at this registration (PREREG §2): `nom` and `pstar` from Z1's spec (`../z12_nominated_level_2026-12-19/`), `proc` and
`c0` from H2's `files.json` (`../h2_xcal_2026-12-21/`: each run's `final_model.zip`), `br` and `c50` from Z3's
`make_spec.py` (`../z3_b1_factors_kakuna_2026-12-19/`: the 50M periodic checkpoints BOUNDARY-1's look played).

THE PIN is the reads' SIDE PIN: `15136b616` (the read pin of X72, X74, X75, X76, Z1 and Z3) plus the one commit that
registers the two panels and their Kakuna cells (PREREG §3)."""
import hashlib
import json
import sys
from pathlib import Path

HERE = Path(__file__).resolve().parent
PIN = "f1e7aa16fbc8f6f399e484516c69e1a325a0c009"
PREREG = "designs/research_state/measurements/wide_reads_2026-12-25/PREREG.md"
ARCHIVE = "/home/goodlad/gen3ai_archive"
WIDE, NONWIDE = "wide72", "nonwide72"
#: leg -> (unit seeds, games a file a panel); `python -m main.deals free` named both blocks free (PREREG §2)
SEEDS = {"gap": ("840-899", 1200), "lever": ("1200-1229", 600), "lever_nonwide": ("1200-1229", 600)}
#: arm -> {lineage seed: (path, step, sha256)}
NOM = {7371: ("x74_swap_dose/finals/r4/rb_x74_swapdose_s7371/final_model.zip", 460088622,
              "8638213219123338c61b6ad488a6e23200c2a32bf66ea548a90b1e16b0a77b18"),
       7372: ("x74_swap_dose/finals/r4/rb_x74_swapdose_s7372/final_model.zip", 460062308,
              "f9ca2dd0cb37d55b70d23c4c361dff36106e30b813794d76d64a126d13742a9c"),
       7373: ("x74_swap_dose/finals/r4/rb_x74_swapdose_s7373/final_model.zip", 460062946,
              "e1f7ba5c61a133ea235966d97266abeb8a6b624ef867f48158a7d3c78e77735c")}
PSTAR = ("models/rb_x26_s2601/checkpoints/checkpoint_280000170_steps.zip", 280000170,
         "814823c514fb791e3c6e671ba126f7d0fd90733098b0539bb85babe7c5ab91ed")
PROC = {3501: (300061625, "312612745844914259f2383de8965c6f913fbea3fac005f267d428c1ecd6079e"),
        3502: (300061852, "4d0f4bdb63094ba7008a9292096149e0765fd1fed86edcba6bb69dd673d833d1"),
        3503: (300061085, "b96d4eae6e92a154cda7076aeb41739fd812426c7101c8086b1ba2f9c2ab79d4"),
        3504: (300061235, "a4a8f9aa0f23baba74cd30079f276548b8811604fcb29606cf20a15d24e4d015"),
        3505: (300062207, "712756dad974aaf3a8cf009c612acb8e19bc3c55be49c67c8c5e5bf16932a8af")}
C0 = {3501: (300061940, "09a6a2df48509a59fd9aefe6d20d9722aad6717f1730c6dfd75274446b283303"),
      3502: (300061805, "7e9a9890e2b397de6d8b87588c597d7f53e39b84efd3d1080305f77dbf22feec"),
      3503: (300061491, "99096be8eccfc1cef4268ab4d6de15063a386cda475e72340212fdbf3a1b7e26"),
      3504: (300062191, "26835480f06840020880b3dd0e4de0558d9677ff1529360b99994dcf1dfa5fae"),
      3505: (300062098, "bb10cd96b4c5f7e79fcc8256884685053c2ac3c142f6a14c996f809e0b2626a0"),
      3506: (300061133, "21409eee22839b3c6040c43b7b58d7886c49569d6dd288353beb36ec7976b560"),
      3507: (300061396, "455f73c8d2bd570bf3eca176e3e3953a9b9ac5c059ec35a9a40169a4da1687af"),
      3508: (300061502, "8db0a96e55b751fdfac18bc7fe2cbabf5dd5ce7eddd7560f04bea3fa41fb262e")}
BR = {5105: ("rb_b1br_s5105", 50000082, "09774228297dde6c4038c0ad980d797d7364cebb6077e38a95de4746d052b513"),
      5106: ("rb_b1br_s5106", 50000139, "756bddc0ce398c980fb78960b3aa12e5206a750aebc26ac746c895bc04909fc5"),
      5112: ("rb_b1br_s5112", 50000126, "426e44334e00d3826097a99838dd36978f327c7a003cc4046f8b5b167510a340")}
C50 = {5101: ("rb_b1c_s5101", 50000412, "f706243d811a3767ff7cc107eb09ced8d71e2e646c8a0c8902fee7fd4fdbbf8f"),
       5102: ("rb_b1c_s5102", 50000041, "c46ddab83c0b6473ea2e0a040bc321717cd89177271fd47977a7f771bfcacb45"),
       5110: ("rb_b1c_s5110", 50000220, "cbcccec7e4822a034f36586e11b47d2154b26b8d2fc046e0845753efb9bc171f")}
def model(arm, seed, path, sha, _step, _label):
    """One spec row. The file's step is not a spec field: the PREREG's table and the record's `models` carry it."""
    return {"arm": arm, "seed": seed, "ref": {"kind": "pinned", "sha256": sha, "path": path}}


def gap_models():
    out = {f"nom_s{s}": model("nom", s, f"{ARCHIVE}/{p}", sha, step, f"nom_s{s}") for s, (p, step, sha) in NOM.items()}
    out["pstar"] = model("pstar", 2601, PSTAR[0], PSTAR[2], PSTAR[1], "pstar")
    return out


def lever_models():
    out = {}
    for s, (step, sha) in PROC.items():
        out[f"proc_s{s}"] = model("proc", s, f"models/rb_x35_n1p_s{s}/final_model.zip", sha, step, f"proc_s{s}")
    for s, (step, sha) in C0.items():
        out[f"c0_s{s}"] = model("c0", s, f"models/rb_x35_c0_s{s}/final_model.zip", sha, step, f"c0_s{s}")
    for arm, table in (("br", BR), ("c50", C50)):
        for s, (run, step, sha) in table.items():
            out[f"{arm}_s{s}"] = model(arm, s, f"models/{run}/checkpoints/checkpoint_{step}_steps.zip", sha, step,
                                       f"{arm}_s{s}")
    return out


def read(name, note, leg, mods, panels, contrasts, reported, boot_seed):
    seeds, games = SEEDS[leg]
    return {"schema": "gen3_read_spec_v1", "read": name, "prereg": PREREG, "pin": PIN, "note": note, "models": mods,
            "anchor": {"kakuna": {"opponent": "metamon:Kakuna", "teamsets": panels, "unit_seeds": seeds,
                                  "models": list(mods)}},
            "decision": {"rule": "b1_kakuna", "allow_partial_at_stop": False, "params": {
                "group": "kakuna", "contrasts": contrasts, "reported_contrasts": reported, "nets": {}, "level": 0.9,
                "games_per_panel": games, "min_games_frac": 0.95, "bootstrap": {"draws": 10000, "seed": boot_seed}}}}


def specs(strike_iib=False):
    cand = {"nom": 1, "pstar": -1}
    fork, scratch = {"proc": 1, "c0": -1}, {"br": 1, "c50": -1}
    not_rule = ("THE REGISTERED STATISTICS ARE NOT THIS RULE'S: rule b1_kakuna classifies contrasts of arms on equally "
                "weighted panels and knows neither a difference between panels nor a threshold, so it plays, guards "
                "and assembles the read and its verdict line is REPORTED; the registered numbers are computed from "
                "the record's `inputs` by this folder's wide_rule.py (PREREG sections 4 to 7).")
    out = {"read_spec_gap.json": read(
        "wide_gap_kakuna_2026-12-25",
        "Leg i of the wide reads (Stage A of the wider-game plan): X74's three nominated round-4 finals (460M) and "
        "P* against Kakuna on wide72 and on its matched control nonwide72, both sides drawing from the panel, the "
        "same unit seeds 840-899 on both panels (played by no registered read), 1,200 games a file a panel, 9,600 "
        "games; the side pin f1e7aa16 = 15136b61 (the read pin of X72, X74, X75, X76, Z1 and Z3) plus the one commit "
        "registering the two panels and their Kakuna cells. The wide gap G = the finals' mean rate on nonwide72 "
        "minus on wide72. " + not_rule,
        "gap", gap_models(), [NONWIDE, WIDE],
        {"cand_nonwide72": {"arms": cand, "panels": [NONWIDE]}, "cand_wide72": {"arms": cand, "panels": [WIDE]}},
        ["cand_wide72"], 20261225),
        "read_spec_lever.json": read(
        "wide_lever_kakuna_2026-12-25",
        "Leg ii of the wide reads: files we already trained on wider teams against their controls, against Kakuna on "
        "wide72, both sides drawing from it, the same deals for every file: the five P* + 20M forks trained with "
        "half procedural teams (proc) minus the eight P* + 20M forks on the pool alone (c0), D_fork; BOUNDARY-1's "
        "breadth cell at 50M (br) minus its control cell at 50M (c50), D_scratch. Unit seeds 1200-1229 (played by no "
        "registered read), 600 games a file, 11,400 games; the side pin f1e7aa16. " + not_rule,
        "lever", lever_models(), [WIDE],
        {"D_fork": {"arms": fork, "panels": [WIDE]}, "D_scratch": {"arms": scratch, "panels": [WIDE]}},
        ["D_scratch"], 20261226)}
    if not strike_iib:
        out["read_spec_lever_nonwide.json"] = read(
            "wide_lever_nonwide_kakuna_2026-12-25",
            "Leg ii-b of the wide reads, REPORTED and never in the GO rule: leg ii's nineteen files on nonwide72, the "
            "matched control panel, on leg ii's unit seeds 1200-1229 (another panel, so other deals), 600 games a "
            "file, 11,400 games; the side pin f1e7aa16. It answers whether a gain of the lever on wide72 is a gain "
            "on WIDE teams or on any unfamiliar ladder team: each contrast here, and its wide72-minus-nonwide72 "
            "difference. " + not_rule,
            "lever_nonwide", lever_models(), [NONWIDE],
            {"D_fork_nonwide": {"arms": fork, "panels": [NONWIDE]},
             "D_scratch_nonwide": {"arms": scratch, "panels": [NONWIDE]}},
            ["D_scratch_nonwide"], 20261227)
    return out


def smoke_specs():
    """The pipeline smoke: 18 units, 360 games, at unit seed 9991. Two files of an arm where the rule needs a seed
    degree of freedom; every family of file and both panels in ONE group, so the smoke also shows in real units that
    the forks and BOUNDARY-1's files share a group's regime id."""
    g, lv = gap_models(), lever_models()
    cand = {"nom": 1, "pstar": -1}
    fork, scratch = {"proc": 1, "c0": -1}, {"br": 1, "c50": -1}
    gap = read("wide_smoke_gap_2026-12-25", "SMOKE, in no read: two nominated finals and P* on both panels, one unit "
               "seed.", "gap", {k: g[k] for k in ("nom_s7371", "nom_s7372", "pstar")}, [NONWIDE, WIDE],
               {"cand_nonwide72": {"arms": cand, "panels": [NONWIDE]}, "cand_wide72": {"arms": cand, "panels": [WIDE]}},
               ["cand_wide72"], 1)
    lever = read("wide_smoke_lever_2026-12-25", "SMOKE, in no read: two procedural forks, one control, two breadth "
                 "files and one control-cell file on both panels, one unit seed.", "lever",
                 {k: lv[k] for k in ("proc_s3501", "proc_s3502", "c0_s3501", "br_s5105", "br_s5106", "c50_s5101")},
                 [WIDE, NONWIDE],
                 {"D_fork": {"arms": fork, "panels": [WIDE]}, "D_scratch": {"arms": scratch, "panels": [WIDE]},
                  "D_fork_nonwide": {"arms": fork, "panels": [NONWIDE]},
                  "D_scratch_nonwide": {"arms": scratch, "panels": [NONWIDE]}},
                 ["D_scratch", "D_fork_nonwide", "D_scratch_nonwide"], 1)
    for spec in (gap, lever):
        spec["anchor"]["kakuna"]["unit_seeds"] = "9991"
        spec["decision"]["params"]["games_per_panel"] = 20
        spec["decision"]["params"]["bootstrap"]["draws"] = 100
    return {"smoke_gap.json": gap, "smoke_lever.json": lever}


if __name__ == "__main__":
    if len(sys.argv) == 3 and sys.argv[1] == "--smoke":
        out = Path(sys.argv[2]).expanduser().resolve()
        if HERE.parents[3] in out.parents or out == HERE.parents[3]:
            sys.exit("the smoke specs are written OUTSIDE the repo: a spec under the measurements tree claims deals")
        out.mkdir(parents=True, exist_ok=True)
        for name, spec in smoke_specs().items():
            (out / name).write_text(json.dumps(spec, indent=1) + "\n")
            print(out / name)
        sys.exit(0)
    strike = sys.argv[1:] == ["--strike-iib"]
    if sys.argv[1:] and not strike:
        sys.exit(__doc__)
    for name, spec in specs(strike).items():
        text = json.dumps(spec, indent=1) + "\n"
        (HERE / name).write_text(text)
        print(name, hashlib.sha256(text.encode()).hexdigest())
    if strike:
        (HERE / "read_spec_lever_nonwide.json").unlink(missing_ok=True)
        print("read_spec_lever_nonwide.json STRUCK (leg ii-b is not registered)")
