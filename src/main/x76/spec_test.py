"""X76's tables (``main.x76.spec``) and every value the shared tools restate for X76, pinned to the registration's
table values, its recorded round-1 argvs and dry runs, the frozen ``x76_rule.py`` (RUN, never imported by a tool) and
the PREREG's literal strings."""
from __future__ import annotations

import json
import runpy
import subprocess
import sys

import pytest

from main.x72 import cross as X
from main.x72 import finals as F
from main.x72 import floor as FL
from main.x74 import spec as S74
from main.x76 import spec as S
from utils.paths import repo_path

DIR = repo_path("designs/research_state/measurements/x76_swap_dose_2026-12-12")
TARGETS = [460_000_170, 480_000_170, 500_000_170, 520_000_170, 540_000_170, 560_000_170, 580_000_170, 600_000_170,
           620_000_170]


@pytest.fixture(scope="module")
def rule():
    return runpy.run_path(str(DIR / "x76_rule.py"))


@pytest.fixture(scope="module")
def text():
    return " ".join((DIR / "PREREG.md").read_text().split())


def test_the_registration_and_rule_paths_are_the_frozen_files():
    assert repo_path(S.PREREG) == DIR / "PREREG.md" and repo_path(S.RULE_FILE) == DIR / "x76_rule.py"
    assert repo_path(S.PREREG).is_file() and repo_path(S.RULE_FILE).is_file()


def test_the_tables_are_the_registrations():
    assert S.SEEDS == (7381, 7382, 7383) and S.RUN_FMT == "rb_x76_swapdose_s{seed}"
    assert S.PARENTS == {
        7381: ("rb_x74_swapdose_s7371", "8638213219123338c61b6ad488a6e23200c2a32bf66ea548a90b1e16b0a77b18"),
        7382: ("rb_x74_swapdose_s7372", "f9ca2dd0cb37d55b70d23c4c361dff36106e30b813794d76d64a126d13742a9c"),
        7383: ("rb_x74_swapdose_s7373", "e1f7ba5c61a133ea235966d97266abeb8a6b624ef867f48158a7d3c78e77735c")}
    assert (S.ROUND0_TARGET, S.MAX_ROUNDS, S.ROUND0_FROM_ROUND) == (460_000_170, 8, 4)
    assert (S.ARCHIVE_SUBDIR, S.LABEL, S.TRUNK_PRECISION) == ("x76_swap_dose", "x76_swap_dose", "fp32")
    assert S.PREREG == "designs/research_state/measurements/x76_swap_dose_2026-12-12/PREREG.md"
    assert S.RULE_FILE == "designs/research_state/measurements/x76_swap_dose_2026-12-12/x76_rule.py"
    x = S.x76_spec()
    assert (x.name, x.tag, x.prereg, x.rule_file, x.rule_name()) == ("X76", "x76", S.PREREG, S.RULE_FILE, "x76_rule.py")
    assert (x.seeds, x.parents, x.round0_target, x.max_rounds) == (S.SEEDS, S.PARENTS, 460_000_170, 8)
    assert [x.run_name(s) for s in x.seeds] == ["rb_x76_swapdose_s7381", "rb_x76_swapdose_s7382",
                                                "rb_x76_swapdose_s7383"]
    assert (x.archive_subdir, x.label, x.family, x.rehearsal_family) == ("x76_swap_dose", "x76_swap_dose",
                                                                        "x76_round_h2h", "x76_rehearsal_h2h")
    assert [x.request(k) for k in (1, 8)] == ["x76_r1", "x76_r8"]
    assert (x.end_crosses, x.c0_beside, x.trunk_precision, x.cross_back, S.CROSS_BACK) == (True, False, "fp32", 2, 2)
    assert [x.module(t) for t in ("finals", "cross", "floor")] == ["main.x76.finals", "main.x76.cross",
                                                                   "main.x76.floor"]


def test_round_zero_is_x74s_round_four_archive_copies_and_lineage_n_grows_from_x74s_lineage_n():
    x = S.x76_spec()
    up, k = x.round0_from
    assert (up().name, up().archive_subdir, k) == ("X74", "x74_swap_dose", 4) and up().max_rounds == 4
    assert F.target(k, spec=up()) == S.ROUND0_TARGET                 # X74's round-4 target IS X76's round-0 target
    assert x.root().name == "X72" and x.root().round0_from is None
    for n, seed in enumerate(S.SEEDS):
        prun, psha = S.PARENTS[seed]
        assert prun == S74.x74_spec().run_name(S74.SEEDS[n]) and len(psha) == 64 and int(psha, 16) >= 0
    assert len({sha for _r, sha in S.PARENTS.values()}) == 3


def test_the_shared_constants_are_unchanged_from_x72_and_x74():
    assert F.TRAIN_PIN == "9e97cad5709da21a1f9d4d8846096c87eb17b1d0" and X.PLAY_PIN.startswith("333a73dd")
    assert (F.ENT_COEF, F.MAGNET_KL_COEF, F.MAGNET_REFRESH_STEPS) == (0.0, 0.05, 2_000_000)
    assert set(F.FILES) == {"final_model.zip", "final_model.magnet.pt", "model_config.json", "metadata.json"}
    assert F.SCHEMA == "x72_finals_v1" and F.ROUND_STEPS == 20_000_000
    assert (X.PAIRS, X.BATCH_PAIRS, X.SCHEDULE_SEED, X.C0_PAIRS) == (4000, 500, 0, 1000)
    assert X.family_rule_of(S.x76_spec()) == (f"{S.PREREG} §5-§6: round-k finals x round-(k-2) finals, 9 cells x "
                                              f"4,000 mirrored pairs, one look every 2 rounds; x76_rule.py "
                                              f"decide-round")
    assert {k: v[:2] for k, v in X.ends(S.x76_spec()).items()} == {
        "x74": (4000, "x76_end_x74_h2h"), "swap": (4000, "x76_end_swap_h2h"), "c0": (1000, "x76_end_c0_h2h")}


def test_the_targets_and_the_rounds_are_the_frozen_rules(rule):
    x = S.x76_spec()
    assert S.ROUND0_TARGET == rule["ROUND0_TARGET"] == 460_000_170
    assert (F.ROUND_STEPS, x.max_rounds, S.MAX_ROUNDS) == (rule["ROUND_STEPS"], rule["MAX_ROUNDS"], 8)
    assert [F.target(k, spec=x) for k in range(9)] == [rule["target"](k) for k in range(9)] == TARGETS
    assert len(S.SEEDS) == rule["N"] and X.PAIRS == rule["PAIRS"]
    # a look every second round: the tool's cross rounds are the rule's
    assert x.cross_back == S.CROSS_BACK == rule["LOOK_ROUNDS"] == 2
    assert [k for k in range(1, 9) if X.no_look(k, x) is None] == [2, 4, 6, 8]
    assert [k for k in range(1, 9) if k % rule["LOOK_ROUNDS"] == 0] == [2, 4, 6, 8]


def test_the_floor_is_the_frozen_rules(rule):
    assert (FL.FLOOR_FRACTION, FL.ENT_EPS_NATS) == (rule["FLOOR_FRACTION"], rule["ENT_EPS_NATS"])
    assert FL.floor_nats() == rule["floor_nats"]() == 0.24188438802957535


def test_the_targets_and_the_rounds_are_the_table_values_without_the_rule_file():
    x = S.x76_spec()
    assert [F.target(k, spec=x) for k in range(9)] == TARGETS
    assert [FL.mark_step(1, m, spec=x) for m in FL.MARKS] == [465_000_170, 470_000_170, 475_000_170, None]
    assert [FL.mark_step(8, m, spec=x) for m in FL.MARKS] == [605_000_170, 610_000_170, 615_000_170, None]
    for k in (9, 10, -1):
        with pytest.raises(F.FinalsError, match=rf"round {k} is not one of 0\.\.8"):
            F.target(k, spec=x)
    # X74's and X72's rounds are still four: the bound is each registration's own
    for sp, tag in ((S74.x74_spec(), "x74"), (F.x72_spec(), "x72"), (None, "x72")):
        assert F.target(4, spec=sp) == {"x74": 460_000_170, "x72": 380_000_170}[tag]
        with pytest.raises(F.FinalsError, match=r"round 5 is not one of 0\.\.4"):
            F.target(5, spec=sp)
    assert (F.x72_spec().max_rounds, S74.x74_spec().max_rounds, F.MAX_ROUNDS) == (4, 4, 4)
    assert F.x72_spec().trunk_precision is None and S74.x74_spec().trunk_precision is None


def test_the_recorded_round_one_argvs_and_dry_runs_name_these_runs():
    x = S.x76_spec()
    for seed in S.SEEDS:
        prun, _sha = S.PARENTS[seed]
        argv = (DIR / f"argv_x76_r1_s{seed}.txt").read_text().split()
        assert argv[argv.index("--model") + 1].endswith(f"/models/{prun}/final_model.zip")
        assert argv[argv.index("--steps") + 1] == str(F.target(1, spec=x)) == "480000170"
        assert argv[argv.index("--trunk-precision") + 1] == x.trunk_precision == "fp32"
        assert argv[argv.index("--pin-commit") + 1] == F.TRAIN_PIN
        assert argv[argv.index("--seed") + 1] == str(seed)
        assert argv[argv.index("--run-name") + 1] == x.run_name(seed)
        dry = (DIR / f"dryrun_x76_r1_s{seed}.txt").read_text()
        role = [ln for ln in dry.splitlines() if ln.strip().startswith("role ")]
        assert len(role) == 1 and "FORK of " in role[0] and role[0].endswith(f"/models/{prun}")
        assert f"/models/{x.run_name(seed)}   [would be created]" in dry
        assert f"pin         : {F.TRAIN_PIN}  (source: pin_commit)" in dry
        assert "trunk_precision          'fp32'     (TYPED)" in dry


def test_the_prereg_names_these_values(text):
    x = S.x76_spec()
    for seed in S.SEEDS:
        assert str(seed) in text and x.run_name(seed) in text and S.PARENTS[seed][1] in text
    for want in ("460,000,170", "620,000,170", "x76_round_h2h", "x76_swap_dose", "round-(k-2)", "x76_r<k>"):
        assert want in text, want
    assert f"{F.target(0, spec=x):,}" == "460,000,170" and f"{F.target(8, spec=x):,}" == "620,000,170"
    assert (x.family, x.label, x.archive_subdir) == ("x76_round_h2h", "x76_swap_dose", "x76_swap_dose")
    assert "round-(k-2)" in X.family_rule_of(x) and x.request(2)[:-1] + "<k>" == "x76_r<k>"


def test_the_rules_decide_round_reads_only_h_pp_and_takes_the_look_rounds_alone(tmp_path):
    """The reader's ``h.json`` carries more than ``h_pp``; the frozen CLI reads that key alone, so the extra keys
    (X76's runs, X74's round-4 runs as columns) cannot change a class. The CLI decides the rounds the tool plays a
    cross after (2, 4, 6, 8) and refuses the ones it refuses."""
    h = [[51.0] * 3 for _ in range(3)]
    p = tmp_path / "h.json"
    p.write_text(json.dumps({"h_pp": h, "rows": ["a"], "cols": ["rb_x74_swapdose_s7371"], "round": 2}))
    x = S.x76_spec()
    for k in range(1, 9):
        out = subprocess.run([sys.executable, str(DIR / "x76_rule.py"), "decide-round", str(k), str(p)],
                             capture_output=True, text=True)
        if X.no_look(k, x) is not None:
            assert out.returncode != 0, k
            continue
        got = json.loads(out.stdout)
        assert out.returncode == 0 and got["outcome"] == "GAIN" and got["target_step"] == TARGETS[k] and "next" in got
