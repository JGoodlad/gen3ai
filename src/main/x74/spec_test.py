"""X74's tables (``main.x74.spec``) and every value the shared tools restate for X74, pinned to the frozen PREREG's
text, its recorded launch argvs and dry runs, and the frozen ``x74_rule.py`` (RUN, never imported by a tool)."""
from __future__ import annotations

import json
import runpy
import subprocess
import sys

import pytest

from main.x72 import cross as X
from main.x72 import finals as F
from main.x72 import floor as FL
from main.x74 import spec as S
from utils.paths import repo_path

DIR = repo_path("designs/research_state/measurements/x74_swap_dose_2026-12-04")


@pytest.fixture(scope="module")
def rule():
    return runpy.run_path(str(DIR / "x74_rule.py"))


@pytest.fixture(scope="module")
def text():
    return " ".join((DIR / "PREREG.md").read_text().split())


def test_the_registration_and_rule_paths_are_the_frozen_files():
    assert repo_path(S.PREREG) == DIR / "PREREG.md" and repo_path(S.RULE_FILE) == DIR / "x74_rule.py"
    assert repo_path(S.PREREG).is_file() and repo_path(S.RULE_FILE).is_file()


def test_the_lineages_and_round_zero_are_section_2s_table(text):
    assert S.SEEDS == (7371, 7372, 7373) and "**Seeds 7371 / 7372 / 7373**" in text
    for n, seed in enumerate(S.SEEDS, start=1):
        prun, psha = S.PARENTS[seed]
        assert prun == F.run_name(F.SEEDS[n - 1])                  # lineage N grows from X72's lineage N
        row = f"| {n} | `{prun}/final_model.zip` | "
        assert row in text and f"| `{psha}` | `{S.RUN_FMT.format(seed=seed)}` |" in text
        assert len(psha) == 64 and int(psha, 16) >= 0
    assert len({sha for _r, sha in S.PARENTS.values()}) == 3
    assert ("These are the files X72's Amendment 3 records and nominates. At the registration each run dir's "
            "`final_model.zip` hashed equal to its archive copy under ") in text
    assert "gen3ai_archive/x72_swap_plateau/finals/r4/` (executed)." in text
    # round 0 is X72's round-4 ARCHIVE COPIES, whose dir is X72's spec's
    x = S.x74_spec()
    up, k = x.round0_from
    assert (up().archive_subdir, k, S.ROUND0_FROM_ROUND) == ("x72_swap_plateau", 4, 4)
    assert "(round 0 = X72's round-4 archive copies at §2's sha256)" in text


def test_the_targets_are_section_3s_and_the_rules(rule, text):
    x = S.x74_spec()
    assert S.ROUND0_TARGET == rule["ROUND0_TARGET"] == 380_000_170
    assert (F.ROUND_STEPS, F.MAX_ROUNDS) == (rule["ROUND_STEPS"], rule["MAX_ROUNDS"]) == (20_000_000, 4)
    assert [F.target(k, spec=x) for k in range(5)] == [rule["target"](k) for k in range(5)]
    for k, form in ((1, "FORK into a new run dir"), (2, "RESTART of the same run"), (3, "RESTART"), (4, "RESTART")):
        assert f"| {k} | {form} | " in text and f" | {F.target(k, spec=x):,} | " in text
    assert len(S.SEEDS) == rule["N"] and X.PAIRS == rule["PAIRS"]


def test_the_recorded_round_one_argvs_and_dry_runs_name_these_runs():
    x = S.x74_spec()
    for seed in S.SEEDS:
        prun, _sha = S.PARENTS[seed]
        argv = (DIR / f"argv_x74_r1_s{seed}.txt").read_text().split()
        assert argv[argv.index("--model") + 1].endswith(f"/models/{prun}/final_model.zip")
        assert argv[argv.index("--steps") + 1] == str(F.target(1, spec=x))
        assert argv[argv.index("--seed") + 1] == str(seed)
        assert argv[argv.index("--run-name") + 1] == x.run_name(seed)
        dry = (DIR / f"dryrun_x74_r1_s{seed}.txt").read_text()
        role = [ln for ln in dry.splitlines() if ln.strip().startswith("role ")]
        assert len(role) == 1 and "FORK of " in role[0] and role[0].endswith(f"/models/{prun}")
        assert f"/models/{x.run_name(seed)}   [would be created]" in dry


def test_the_pin_the_lever_and_the_archive_are_the_registrations(text):
    assert f"**Pin `{F.TRAIN_PIN}`**" in text
    assert ("`final_model.zip`, `final_model.magnet.pt`, `model_config.json` and `metadata.json` are COPIED to "
            "`") in text
    assert ("gen3ai_archive/x74_swap_dose/finals/r<k>/rb_x74_swapdose_s737N/` and their sha256 recorded "
            "(`finals.json` beside them, X72's schema)") in text
    assert S.ARCHIVE_SUBDIR == "x74_swap_dose" and F.SCHEMA == "x72_finals_v1"
    assert set(F.FILES) == {"final_model.zip", "final_model.magnet.pt", "model_config.json", "metadata.json"}
    assert ("`ent_coef` 0.0 in `metadata.json` and its `cli_args`; `magnet_kl_coef` 0.05 with `magnet_refresh_steps` "
            "2,000,000 in `model_config.json`") in text
    assert (F.ENT_COEF, F.MAGNET_KL_COEF, F.MAGNET_REFRESH_STEPS) == (0.0, 0.05, 2_000_000)


def test_the_round_cross_is_section_5s(text):
    x = S.x74_spec()
    assert ("label `x74_swap_dose`, family `x74_round_h2h`, request `x74_r<k>`") in text
    assert (x.label, x.family, x.request(1)) == ("x74_swap_dose", "x74_round_h2h", "x74_r1")
    assert f"**Play pin `{X.PLAY_PIN}`**, X72's" in text
    assert "**9 cells × 4,000 mirrored pairs = 72,000 games**" in text and X.PAIRS == 4000
    assert ("each file's network, both sides greedy, batches of 500 pairs, schedule seed 0, the players' eval team "
            "builder (no panel), `--oracle-reveal-mode off`, purpose `ab`") in text
    assert (X.BATCH_PAIRS, X.SCHEDULE_SEED) == (500, 0)
    assert X.family_rule_of(x) == (f"{S.PREREG} §5-§6: round-k finals x round-(k-1) finals, 9 cells x 4,000 "
                                   f"mirrored pairs, one look a round; x74_rule.py decide-round")
    assert "`x74_rule.py decide-round <k> h.json`" in text


def test_the_floor_is_section_7s_and_the_rules(rule, text):
    x = S.x74_spec()
    assert "**The floor: 0.5 × the lowest banked CE-3d swap end entropy = 0.24188438802957535 nats**" in text
    assert FL.floor_nats() == rule["floor_nats"]() == 0.24188438802957535
    assert (FL.FLOOR_FRACTION, FL.ENT_EPS_NATS) == (rule["FLOOR_FRACTION"], rule["ENT_EPS_NATS"])
    assert ("**The marks:** for each lineage in each round, round start + 5M, + 10M, + 15M (round start = the "
            "previous target; 380,000,170 in round 1) and the round's end") in text
    assert [FL.mark_step(1, m, spec=x) for m in FL.MARKS] == [385_000_170, 390_000_170, 395_000_170, None]
    assert [FL.mark_step(k, "5M", spec=x) for k in (2, 3, 4)] == [405_000_170, 425_000_170, 445_000_170]
    assert ("the mean of a run's last 20 points of −`train/entropy_loss` at or before a MARK; at a launch's last "
            "step, where two update rows share a step, the LATER-written row is kept. Fewer than 20 points is "
            "NOT-READY") in text and FL.POINTS == 20
    assert "(`x74_rule.py floor <e1> [<e2> <e3>]`)" in text


def test_section_15s_row_names_exactly_these_values(text):
    row = text[text.index("| **the archive step, the round cross, the floor's reader** |"):]
    row = row[:row.index("| **the three end crosses** |")]
    x = S.x74_spec()
    for want in ("seeds 7371–7373", f"`{S.RUN_FMT}`", "`ROUND0_TARGET` 380,000,170", "`…/x74_swap_dose/finals`",
                 f"`{x.request(1)[:-1]}<k>` / `{x.family}`", "`x74_rule.py` in place of `x72_rule.py`"):
        assert want in row, want
    # the rows the registration lists as NOT built at its writing; the end crosses and the probe are built since
    # (cross_end_test.py, probe_test.py), the frozen text is not edited
    assert "**the three end crosses** | **NOT built for X74.**" in text and x.end_crosses and not x.c0_beside
    assert "| **the probe at a sixth target** | **NOT built.**" in text


def test_the_rules_decide_round_reads_only_h_pp(rule, tmp_path):
    """The reader's ``h.json`` carries more than ``h_pp``; the frozen CLI reads that key alone, so the extra keys
    (X74's runs, X72's round-0 runs as columns) cannot change a class."""
    h = [[51.0] * 3 for _ in range(3)]
    p = tmp_path / "h.json"
    p.write_text(json.dumps({"h_pp": h, "rows": ["a"], "cols": ["rb_x72_swapplat_s7341"], "round": 1}))
    out = subprocess.run([sys.executable, str(DIR / "x74_rule.py"), "decide-round", "1", str(p)], capture_output=True,
                         text=True, check=True)
    got = json.loads(out.stdout)
    assert got["outcome"] == rule["decide_round"](h)["outcome"] == "GAIN" and got["target_step"] == 400_000_170
    assert got["next"] == {"action": "CONTINUE", "arm_label": None, "read_round": None, "next_round": 2}
