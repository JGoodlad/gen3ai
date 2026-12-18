"""X77's tables (``main.x77.spec``) and every value the shared tools restate for X77, pinned to the registration's
table values, its recorded round-1 argvs and dry runs, the frozen ``x77_rule.py`` (RUN, never imported by a tool) and
the PREREG's literal strings."""
from __future__ import annotations

import ast
import json
import runpy
import subprocess
import sys

import pytest

from main.x72 import cross as X
from main.x72 import finals as F
from main.x72 import floor as FL
from main.x74 import spec as S74
from main.x76 import spec as S76
from main.x77 import spec as S
from utils.paths import repo_path, src_path

DIR = repo_path("designs/research_state/measurements/x77_swap_dose_2026-12-18")
TARGETS = [620_000_170, 640_000_170, 660_000_170, 680_000_170, 700_000_170, 720_000_170, 740_000_170, 760_000_170,
           780_000_170]
#: PREREG §2's table: lineage seed -> (the X76 run, the step of its round-8 final, the sha256 of that final)
SECTION_2 = {
    7391: ("rb_x76_swapdose_s7381", 620_089_588, "4b4d724b3468d7e6c0b5f38a68edab7f3be5163579c9d93841918a6d247026e2"),
    7392: ("rb_x76_swapdose_s7382", 620_061_733, "606011f5af386b60251e1c98ce3243456885ecedc3ef6aafcebfa6ee871aef61"),
    7393: ("rb_x76_swapdose_s7383", 620_062_342, "8b27c5ba2a9aa46539e48d526d389263e4694ed686196612bbc95c48eba57261"),
}


@pytest.fixture(scope="module")
def rule():
    return runpy.run_path(str(DIR / "x77_rule.py"))


@pytest.fixture(scope="module")
def text():
    """The PREREG on one line, its typographic minus written as the ASCII one the tools' strings use."""
    return " ".join((DIR / "PREREG.md").read_text().split()).replace("−", "-")


def test_the_registration_and_rule_paths_are_the_frozen_files():
    assert repo_path(S.PREREG) == DIR / "PREREG.md" and repo_path(S.RULE_FILE) == DIR / "x77_rule.py"
    assert repo_path(S.PREREG).is_file() and repo_path(S.RULE_FILE).is_file()


def test_the_tables_are_the_registrations():
    assert S.SEEDS == (7391, 7392, 7393) and S.RUN_FMT == "rb_x77_swapdose_s{seed}"
    assert S.PARENTS == {seed: (run, sha) for seed, (run, _step, sha) in SECTION_2.items()}
    assert (S.ROUND0_TARGET, S.MAX_ROUNDS, S.ROUND0_FROM_ROUND) == (620_000_170, 8, 8)
    assert (S.ARCHIVE_SUBDIR, S.LABEL, S.TRUNK_PRECISION) == ("x77_swap_dose", "x77_swap_dose", "fp32")
    assert S.PREREG == "designs/research_state/measurements/x77_swap_dose_2026-12-18/PREREG.md"
    assert S.RULE_FILE == "designs/research_state/measurements/x77_swap_dose_2026-12-18/x77_rule.py"
    x = S.x77_spec()
    assert (x.name, x.tag, x.prereg, x.rule_file, x.rule_name()) == ("X77", "x77", S.PREREG, S.RULE_FILE, "x77_rule.py")
    assert (x.seeds, x.parents, x.round0_target, x.max_rounds) == (S.SEEDS, S.PARENTS, 620_000_170, 8)
    assert [x.run_name(s) for s in x.seeds] == ["rb_x77_swapdose_s7391", "rb_x77_swapdose_s7392",
                                                "rb_x77_swapdose_s7393"]
    assert (x.archive_subdir, x.label, x.family, x.rehearsal_family) == ("x77_swap_dose", "x77_swap_dose",
                                                                        "x77_round_h2h", "x77_rehearsal_h2h")
    assert [x.request(k) for k in (1, 8)] == ["x77_r1", "x77_r8"]
    assert (x.end_crosses, x.c0_beside, x.trunk_precision, x.cross_back, S.CROSS_BACK) == (True, False, "fp32", 2, 2)
    assert [x.module(t) for t in ("finals", "cross", "floor")] == ["main.x77.finals", "main.x77.cross",
                                                                   "main.x77.floor"]


def test_a_stand_in_table_is_seen_by_the_next_spec(monkeypatch):
    monkeypatch.setitem(S.PARENTS, 7391, ("rb_x76_swapdose_s7381", "0" * 64))
    assert S.x77_spec().parents[7391][1] == "0" * 64


def test_round_zero_is_x76s_round_eight_archive_copies_and_lineage_n_grows_from_x76s_lineage_n():
    x = S.x77_spec()
    up, k = x.round0_from
    assert (up().name, up().archive_subdir, k) == ("X76", "x76_swap_dose", 8) and up().max_rounds == 8
    assert up == S76.x76_spec and k == S.ROUND0_FROM_ROUND == S76.MAX_ROUNDS
    assert F.target(k, spec=up()) == S.ROUND0_TARGET                 # X76's round-8 target IS X77's round-0 target
    # the chain of round 0s: X77 -> X76's round 8 -> X74's round 4 -> X72's round 4 -> the banked swap finals
    chain, cur = [], x
    while cur.round0_from is not None:
        chain.append((cur.name, cur.round0_from[1]))
        cur = cur.round0_from[0]()
    assert chain == [("X77", 8), ("X76", 4), ("X74", 4)] and cur.name == "X72"
    assert x.root().name == "X72" and x.root().round0_from is None and x.root().parents == F.SWAP
    for n, seed in enumerate(S.SEEDS):
        prun, psha = S.PARENTS[seed]
        assert prun == S76.x76_spec().run_name(S76.SEEDS[n]) and len(psha) == 64 and int(psha, 16) >= 0
    assert len({sha for _r, sha in S.PARENTS.values()}) == 3
    # no file of X77's round 0 is a file of X76's (X76's parents are X74's round-4 finals)
    assert {sha for _r, sha in S.PARENTS.values()}.isdisjoint(sha for _r, sha in S76.PARENTS.values())


def test_the_shared_constants_are_unchanged_from_x72_x74_and_x76():
    assert F.TRAIN_PIN == "9e97cad5709da21a1f9d4d8846096c87eb17b1d0"
    assert X.PLAY_PIN == "333a73ddda7829b9ccdf9e17ef04624eb40edeba"
    assert (F.ENT_COEF, F.MAGNET_KL_COEF, F.MAGNET_REFRESH_STEPS) == (0.0, 0.05, 2_000_000)
    assert set(F.FILES) == {"final_model.zip", "final_model.magnet.pt", "model_config.json", "metadata.json"}
    assert F.SCHEMA == "x72_finals_v1" and F.ROUND_STEPS == 20_000_000 and F.MANIFEST == "finals.json"
    assert (X.PAIRS, X.BATCH_PAIRS, X.SCHEDULE_SEED, X.C0_PAIRS) == (4000, 500, 0, 1000)
    assert X.family_rule_of(S.x77_spec()) == (f"{S.PREREG} §5-§6: round-k finals x round-(k-2) finals, 9 cells x "
                                              f"4,000 mirrored pairs, one look every 2 rounds; x77_rule.py "
                                              f"decide-round")
    assert {k: v[:2] for k, v in X.ends(S.x77_spec()).items()} == {
        "x76": (4000, "x77_end_x76_h2h"), "swap": (4000, "x77_end_swap_h2h"), "c0": (1000, "x77_end_c0_h2h")}
    # X76's own names are what they were
    assert {k: v[:2] for k, v in X.ends(S76.x76_spec()).items()} == {
        "x74": (4000, "x76_end_x74_h2h"), "swap": (4000, "x76_end_swap_h2h"), "c0": (1000, "x76_end_c0_h2h")}


def test_the_targets_and_the_rounds_are_the_frozen_rules(rule):
    x = S.x77_spec()
    assert S.ROUND0_TARGET == rule["ROUND0_TARGET"] == 620_000_170
    assert (F.ROUND_STEPS, x.max_rounds, S.MAX_ROUNDS) == (rule["ROUND_STEPS"], rule["MAX_ROUNDS"], 8)
    assert [F.target(k, spec=x) for k in range(9)] == [rule["target"](k) for k in range(9)] == TARGETS
    assert len(S.SEEDS) == rule["N"] and X.PAIRS == rule["PAIRS"]
    assert S.SEEDS == rule["SEEDS"] and S76.SEEDS == rule["X76_SEEDS"] and S.PREREG == rule["PREREG"]
    # a look every second round: the tool's cross rounds are the rule's
    assert x.cross_back == S.CROSS_BACK == rule["LOOK_ROUNDS"] == 2
    assert [k for k in range(1, 9) if X.no_look(k, x) is None] == [2, 4, 6, 8]
    assert [k for k in range(1, 9) if rule["has_look"](k)] == [2, 4, 6, 8]
    # the round whose finals a DOSE-HARM stop reads is the look's COLUMNS: the tool's cross_back is the rule's step
    assert rule["next_action"](4, "LOSS", False)["read_round"] == 4 - x.cross_back


def test_the_floor_is_the_frozen_rules(rule):
    assert (FL.FLOOR_FRACTION, FL.ENT_EPS_NATS) == (rule["FLOOR_FRACTION"], rule["ENT_EPS_NATS"]) == (0.5, 1e-9)
    assert FL.floor_nats() == rule["floor_nats"]() == 0.24188438802957535
    assert (FL.POINTS, FL.MARKS) == (20, ("5M", "10M", "15M", "end"))


def test_the_targets_and_the_rounds_are_the_table_values_without_the_rule_file():
    x = S.x77_spec()
    assert [F.target(k, spec=x) for k in range(9)] == TARGETS
    assert [FL.mark_step(1, m, spec=x) for m in FL.MARKS] == [625_000_170, 630_000_170, 635_000_170, None]
    assert [FL.mark_step(8, m, spec=x) for m in FL.MARKS] == [765_000_170, 770_000_170, 775_000_170, None]
    for k in (9, 10, -1):
        with pytest.raises(F.FinalsError, match=rf"round {k} is not one of 0\.\.8"):
            F.target(k, spec=x)
    # X76's rounds are still eight from 460M, X74's and X72's still four: the bound is each registration's own
    assert [F.target(k, spec=S76.x76_spec()) for k in (0, 8)] == [460_000_170, 620_000_170]
    with pytest.raises(F.FinalsError, match=r"round 9 is not one of 0\.\.8"):
        F.target(9, spec=S76.x76_spec())
    for sp, tag in ((S74.x74_spec(), "x74"), (F.x72_spec(), "x72"), (None, "x72")):
        assert F.target(4, spec=sp) == {"x74": 460_000_170, "x72": 380_000_170}[tag]
        with pytest.raises(F.FinalsError, match=r"round 5 is not one of 0\.\.4"):
            F.target(5, spec=sp)
    assert (F.x72_spec().max_rounds, S74.x74_spec().max_rounds, S76.x76_spec().max_rounds, F.MAX_ROUNDS) == (4, 4, 8, 4)
    assert (F.x72_spec().cross_back, S74.x74_spec().cross_back, S76.x76_spec().cross_back) == (1, 1, 2)
    assert F.x72_spec().trunk_precision is None and S74.x74_spec().trunk_precision is None
    assert S76.x76_spec().trunk_precision == "fp32"


def test_the_recorded_round_one_argvs_and_dry_runs_name_these_runs():
    x = S.x77_spec()
    for seed in S.SEEDS:
        prun, _sha = S.PARENTS[seed]
        step = SECTION_2[seed][1]
        argv = (DIR / f"argv_x77_r1_s{seed}.txt").read_text().split()
        assert argv[argv.index("--model") + 1].endswith(f"/models/{prun}/final_model.zip")
        assert argv[argv.index("--steps") + 1] == str(F.target(1, spec=x)) == "640000170"
        assert argv[argv.index("--trunk-precision") + 1] == x.trunk_precision == "fp32"
        assert argv[argv.index("--pin-commit") + 1] == F.TRAIN_PIN
        assert argv[argv.index("--seed") + 1] == str(seed)
        assert argv[argv.index("--run-name") + 1] == x.run_name(seed)
        dry = (DIR / f"dryrun_x77_r1_s{seed}.txt").read_text()
        role = [ln for ln in dry.splitlines() if ln.strip().startswith("role ")]
        assert len(role) == 1 and "FORK of " in role[0] and role[0].endswith(f"/models/{prun}")
        assert f"/models/{x.run_name(seed)}   [would be created]" in dry
        assert f"pin         : {F.TRAIN_PIN}  (source: pin_commit)" in dry
        assert "trunk_precision          'fp32'     (TYPED)" in dry
        # the fork source the dry run resolved is at §2's step, inside round 0's window
        assert f"--steps 640,000,170 vs checkpoint at {step:,} " in dry
        assert F.target(0, spec=x) <= step < F.target(1, spec=x)


def test_the_prereg_names_these_values(text):
    x = S.x77_spec()
    for seed in S.SEEDS:
        run, step, sha = SECTION_2[seed]
        assert f"| `{run}/final_model.zip` | {step:,} | `{sha}` | `{x.run_name(seed)}` |" in text
        assert S.PARENTS[seed] == (run, sha) and str(seed) in text
    for want in ("**620,000,170 + 20,000,000 × k** for round k", "780,000,170", "x77_round_h2h", "x77_swap_dose",
                 "round-(k-2)", "x77_r<k>", "`cross --end x76 --round <r>`", "`--trunk-precision fp32` on every launch",
                 "gen3ai_archive/x77_swap_dose/finals/r<k>/rb_x77_swapdose_s739N/",
                 "label `x77_swap_dose`, family `x77_round_h2h`, request `x77_r<k>`",
                 "After round k (k = 2, 4, 6, 8)", "9 cells × 4,000 mirrored pairs = 72,000 games",
                 f"Play pin `{X.PLAY_PIN}`", f"Pin `{F.TRAIN_PIN}`", "0.24188438802957535 nats",
                 "round start + 5M, + 10M, + 15M", "24 cells × 1,000 pairs",
                 "seeds 7391–7393, `rb_x77_swapdose_s{seed}`", "through `main.x76.spec.x76_spec`",
                 "round-0 target 620,000,170, eight rounds, `cross_back` 2, trunk fp32, archive dir and label "
                 "`x77_swap_dose`"):
        assert want in text, want
    assert f"{F.target(0, spec=x):,}" == "620,000,170" and f"{F.target(8, spec=x):,}" == "780,000,170"
    assert (x.family, x.label, x.archive_subdir) == ("x77_round_h2h", "x77_swap_dose", "x77_swap_dose")
    assert "round-(k-2)" in X.family_rule_of(x) and x.request(2)[:-1] + "<k>" == "x77_r<k>"
    assert f"{FL.floor_nats()!r} nats" in text
    assert f"{x.archive_subdir}/finals/r<k>/{x.run_fmt.format(seed='739N')}/" in text


def test_the_rule_file_is_run_and_never_imported_by_a_round_tool():
    """The five modules import only the shared code, each other and the standard library: nothing that could load
    the frozen rule file (it is RUN by these tests and by the chain, as a command)."""
    for name in ("__init__", "spec", "finals", "cross", "floor"):
        tree = ast.parse(src_path("main", "x77", f"{name}.py").read_text())
        mods = set()
        for node in ast.walk(tree):
            if isinstance(node, ast.Import):
                mods.update(a.name for a in node.names)
            elif isinstance(node, ast.ImportFrom):
                mods.add(node.module or "")
        assert mods <= {"__future__", "sys", "typing", "main.x72", "main.x72.lineage_spec", "main.x76",
                        "main.x77.spec"}, (name, mods)
        assert not any(isinstance(n, ast.Call) and getattr(n.func, "id", "") in ("exec", "eval", "__import__")
                       for n in ast.walk(tree)), name


def test_the_rules_decide_round_reads_only_h_pp_and_takes_the_look_rounds_alone(tmp_path):
    """The reader's ``h.json`` carries more than ``h_pp``; the frozen CLI reads that key alone, so the extra keys
    (X77's runs, X76's round-8 runs as columns) cannot change a class. The CLI decides the rounds the tool plays a
    cross after (2, 4, 6, 8) and refuses the ones it refuses."""
    h = [[51.0] * 3 for _ in range(3)]
    p = tmp_path / "h.json"
    p.write_text(json.dumps({"h_pp": h, "rows": ["a"], "cols": ["rb_x76_swapdose_s7381"], "round": 2}))
    x = S.x77_spec()
    for k in range(1, 9):
        out = subprocess.run([sys.executable, str(DIR / "x77_rule.py"), "decide-round", str(k), str(p)],
                             capture_output=True, text=True)
        if X.no_look(k, x) is not None:
            assert out.returncode != 0, k
            continue
        got = json.loads(out.stdout)
        assert out.returncode == 0 and got["outcome"] == "GAIN" and got["target_step"] == TARGETS[k] and "next" in got
        want = ("STOP", 8) if k == 8 else ("CONTINUE", None)
        assert (got["next"]["action"], got["next"]["read_round"]) == want, k
