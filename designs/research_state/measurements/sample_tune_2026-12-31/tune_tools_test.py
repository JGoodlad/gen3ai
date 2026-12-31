"""SAMPLE-TUNE's guards, rule, driver and files, on real banked records and planted defects (CPU; no game, no model)."""
import copy
import importlib.util
import json
import subprocess
from pathlib import Path

import pytest

HERE = Path(__file__).resolve().parent
ARCHIVE = Path("/home/goodlad/gen3ai_archive")
COOL_META = ARCHIVE / "cool/finals/rb_cool_s7381/metadata.json"
G3_META = ARCHIVE / "g3_sixes/finals/rb_g3_sixes_s7381/metadata.json"
needs_archive = pytest.mark.skipif(not (COOL_META.is_file() and G3_META.is_file()), reason="the box's run archive is absent")


def _load(name):
    spec = importlib.util.spec_from_file_location(f"tune_{name}", HERE / f"{name}.py")
    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)
    return mod


CD, LG, TR, MF = (_load(n) for n in ("config_diff", "lever_guard", "tune_rule", "make_files"))


def fork_record():
    """COOL's REAL record with exactly what our launch changes."""
    ctl = json.loads(COOL_META.read_text())
    f = copy.deepcopy(ctl)
    f["git_hash"] = CD.TUNE_PIN
    c = f["cli_args"]
    c.update(run_name="rb_samp_s7381", run_dir=str(c["run_dir"]).replace("rb_cool_", "rb_samp_"), team_mix=CD.LEVER["team_mix"][1],
             team_mix_sides="trainee")
    names = CD._as_set(c["_explicit_flags"]) + ["team_mix", "team_mix_sides"]
    c["_explicit_flags"] = f"frozenset({set(names)!r})"
    c["_matchup_spec"]["trainee_teams"]["mix"] = dict(CD.MIX_BLOCK)
    c["_matchup_spec_hash"] = CD.pin_spec_hash(c["_matchup_spec"])
    f["original_command"] += " --team-mix smogon32_v1@ALL:0.4 --team-mix-sides trainee"
    f["team_win_rates"]["n_games"] = round(0.6 * ctl["team_win_rates"]["n_games"])
    return ctl, f


# ------------------------------------------------------------------------------------------- the config guard
@needs_archive
def test_the_config_guard_passes_the_registered_difference_alone():
    ctl, f = fork_record()
    assert CD.judge_metadata(ctl, f) == 0
    assert CD.judge_metadata(ctl, ctl) == 1


@needs_archive
@pytest.mark.parametrize("defect", ["share", "both_sides", "opponent_mix", "extra_key", "control_pin", "stale_hash", "corpus"])
def test_the_config_guard_fails_on_every_planted_defect(defect):
    ctl, f = fork_record()
    c = f["cli_args"]
    if defect == "share":
        c["_matchup_spec"]["trainee_teams"]["mix"]["share"] = 0.5
        c["_matchup_spec_hash"] = CD.pin_spec_hash(c["_matchup_spec"])
    elif defect == "both_sides":
        c["team_mix_sides"] = "both"
    elif defect == "opponent_mix":
        c["_matchup_spec"]["opponent_teams"]["mix"] = dict(CD.MIX_BLOCK)
        c["_matchup_spec_hash"] = CD.pin_spec_hash(c["_matchup_spec"])
    elif defect == "extra_key":
        c["n_epochs"] = 5
    elif defect == "control_pin":
        f["git_hash"] = CD.CONTROL_PIN
    elif defect == "stale_hash":
        c["_matchup_spec_hash"] = ctl["cli_args"]["_matchup_spec_hash"]
    else:
        c["_matchup_spec"]["trainee_teams"]["mix"]["data_sha256"] = "0" * 64
        c["_matchup_spec_hash"] = CD.pin_spec_hash(c["_matchup_spec"])
    assert CD.judge_metadata(ctl, f) == 1


def test_the_registered_mix_block_is_the_corpus_this_checkout_holds():
    from utils.team_corpora import load_corpus

    c = load_corpus("smogon32_v1").ident()
    assert {k: CD.MIX_BLOCK[k] for k in ("corpus", "tier", "n", "tier_sha256", "data_sha256", "manifest_sha256")} == \
        {k: c[k] for k in ("corpus", "tier", "n", "tier_sha256", "data_sha256", "manifest_sha256")}


# -------------------------------------------------------------------------------------- the effective-lever guard
@needs_archive
def test_the_games_by_team_show_the_lever_and_g3s_real_fork_reads_its_own_share():
    ctl, f = fork_record()
    assert LG.judge_teams(ctl, f)[0] == []
    probs, r = LG.judge_teams(ctl, ctl)
    assert r == 1.0 and "no lever" in probs[0]
    probs, r = LG.judge_teams(ctl, json.loads(G3_META.read_text()))      # a REAL fork at share 0.5 on this pin family
    assert 0.49 < r < 0.52 and probs


@needs_archive
def test_the_record_guard_wants_the_mix_on_the_fork_alone_and_the_schedule_on_both():
    ctl, f = fork_record()
    fine = lambda cli, step: {"anchors_missing": [], "mode": "cosine", "callback": "TwoPhaseLRCallback", "phase_at_start": 2,
                              "frozen": False, "kl_ignored": True, "monotone_down": True,
                              "floors": {"max_lr_below_every_rate": True, "min_lr_above_every_rate": True},
                              "handoff_lr": LG.COOL.HANDOFF, "max_rel_err": 0.0, "lr_at_target": 1e-6, "n_updates": 203,
                              "lr_annealing_recorded": 203, "restart": {"from_a_sidecar_with_handoff": {
                                  "equals_uninterrupted": True, "handoff_read": LG.COOL.HANDOFF}}}
    assert LG.judge_record(ctl, f, fine) == []
    assert any("types --team-mix " in p for p in LG.judge_record(f, f, fine))
    f["original_command"] = ctl["original_command"]
    assert any("--team-mix" in p for p in LG.judge_record(ctl, f, fine))


def test_a_start_without_the_mix_or_from_a_crash_save_is_void(tmp_path):
    parent = LG.COOL.PARENTS[0]
    sched = "--anneal-lr-start-steps 460000000 --anneal-min-lr 1e-6"
    mix = "--team-mix smogon32_v1@ALL:0.4 --team-mix-sides trainee"
    log = "x Child PID 11 started\n"
    rec = lambda argv, pid=11: f"2027-01-01 12:00:00 child {pid}: {argv}\n"
    good = rec(f"t.py --model {parent} {sched} {mix}")
    judge = lambda l, c: LG.judge_starts(l, c, tmp_path, parents=LG.COOL.PARENTS, sidecar=lambda z: LG.COOL.HANDOFF)[0]
    assert judge(log, good) == []
    assert any("--team-mix " in p for p in judge(log, rec(f"t.py --model {parent} {sched}")))
    assert any("trainee" in p for p in judge(log, rec(f"t.py --model {parent} {sched} {mix.replace('trainee', 'both')}")))
    two = log + "x Child PID 12 started\n"
    assert judge(two, good + rec(f"t.py --model {tmp_path}/checkpoints/c.zip {sched} {mix}", 12)) == []
    assert any("crash save" in p for p in judge(two, good + rec(f"t.py --model {tmp_path}/final_model_exception.zip {sched} {mix}", 12)))


# ------------------------------------------------------------------------------------------------- argvs, driver
def test_the_three_argvs_are_cools_with_the_name_the_pin_and_the_two_mix_flags():
    for n in (1, 2, 3):
        ours = (HERE / f"argv_samp_s738{n}.txt").read_text().split()
        cool = (HERE.parent / "cool_2026-12-22" / f"argv_cool_s738{n}.txt").read_text().split()
        assert ours[-4:] == ["--team-mix", "smogon32_v1@ALL:0.4", "--team-mix-sides", "trainee"]
        assert [x.replace("rb_samp_", "rb_cool_").replace(CD.TUNE_PIN, CD.CONTROL_PIN) for x in ours[:-4]] == cool


def test_the_training_pin_is_cools_plus_the_corpus_and_nothing_else():
    git = lambda *a: subprocess.run(["git", "-C", str(HERE), *a], capture_output=True, text=True)
    if git("cat-file", "-e", CD.TUNE_PIN).returncode != 0:
        pytest.skip("the side pin is not in this clone")
    got = git("diff", "--name-only", CD.CONTROL_PIN, CD.TUNE_PIN).stdout.split()
    assert got == [f"src/utils/team_corpora/{x}" for x in ("__init__.py", "smogon32_v1/manifest.json", "smogon32_v1/teams.jsonl.gz")]
    for f in ("manifest.json", "teams.jsonl.gz"):
        blob = git("rev-parse", f"{CD.TUNE_PIN}:src/utils/team_corpora/smogon32_v1/{f}").stdout.strip()
        here = HERE.parents[3] / "src/utils/team_corpora/smogon32_v1" / f
        assert git("hash-object", str(here)).stdout.strip() == blob


def test_a_checkout_other_than_mains_launches_nothing(tmp_path):
    """From this checkout the driver HOLDs before any launch: it is not main's committed registration."""
    tok = tmp_path / "tok"
    tok.write_text("x")
    env = {"PATH": "/usr/bin:/bin", "HOME": str(tmp_path)}
    got = subprocess.run(["bash", "-c", f'export SAMP_W={tmp_path}; source "{HERE}/launch_driver.sh"; unset SAMP_W; main run {tok} nobody'], env=env,
                         capture_output=True, text=True, cwd=tmp_path)
    status = (tmp_path / "driver.status").read_text()
    assert got.returncode == 1 and "HOLD" in status and "START" not in status


def test_the_page_is_registered_and_names_the_go():
    first = (HERE / "PREREG.md").read_text().splitlines()[0]
    assert first.startswith("ORCHESTRATOR-GO: ") and "I would love it if it piloted the sample teams better than the rest" in first
    assert not (HERE / "DRAFT.md").exists()


def test_the_driver_sees_grow1s_stage_b_and_not_a_shell_that_quotes_it(tmp_path):
    """A stand-in process table: the real driver, a run's launcher and its trainer are each seen; a watcher, an agent's shell
    quoting the command, our own driver and another run are not."""
    G = "designs/research_state/measurements/grow1_2026-12-24/launch_driver.sh"
    seen = {"11": ["bash", G, "stage-b", "tok", "Training Oct", "go"], "12": ["/usr/bin/bash", "/x/" + G, "resume"],
            "13": ["/env/bin/python3", "-m", "main.launcher", "--model", "x.zip", "--run-name", "rb_grow1b_s5502"],
            "14": ["python3", "t.py", "--model", "x.zip", "--run-dir", "/m/rb_grow1c_s5503"]}
    not_seen = {"21": ["/bin/bash", "-c", f"grep -c x '{G}' stage-b"], "22": ["bash", "/x/watch_grow1.sh", "3300"],
                "23": ["bash", "designs/research_state/measurements/sample_tune_2026-12-31/launch_driver.sh", "run"],
                "24": ["python3", "-m", "main.launcher", "--model", "/m/rb_grow1a_s5501/x.zip", "--run-name", "rb_samp_s7381"], "25": []}
    for pid, argv in {**seen, **not_seen}.items():
        (tmp_path / "proc" / pid).mkdir(parents=True)
        (tmp_path / "proc" / pid / "cmdline").write_bytes(b"".join(a.encode() + b"\0" for a in argv))
    got = subprocess.run(["bash", "-c", f'export SAMP_W={tmp_path}; source "{HERE}/launch_driver.sh"; grow1_alive {tmp_path}/proc'],
                         capture_output=True, text=True).stdout.splitlines()
    assert len(got) == 4 and all(any(f"pid {p} " in ln for ln in got) for p in seen), got
    text = (HERE / "launch_driver.sh").read_text()
    assert text.index("G1B=$(grow1_alive") < text.index('say "ARMED:')                     # checked before any launch


def test_the_drivers_counts_want_the_team_mix_line_once_a_start(tmp_path):
    run = tmp_path / "models/rb_samp_s7381"
    run.mkdir(parents=True)
    (run / "launcher_child.full.log").write_text("[TwoPhaseLR] Phase 2 (cosine)\nNo persisted handoff_lr on resume\n")
    good = ("Child PID 5 started\nbeside the entropy bonus (ent_coef 0; x\n[EVAL REGIME] eval sentinels GREEDY + symmetric teams\n"
            "🧬 [TEAM-MIX] smogon32_v1@ALL (32 teams, tier sha 2ab929331228) share 0.40 on the trainee side only; eval stays on the pool\n")

    def count(text):
        (tmp_path / "launch_s7381.launcher.log").write_text(text)
        return subprocess.run(["bash", "-c", f'export SAMP_MODELS={tmp_path}/models SAMP_W={tmp_path}; source "{HERE}/launch_driver.sh"; '
                               "count_problems 1"], capture_output=True, text=True).stdout
    assert count(good) == ""
    assert "0 team-mix line(s)" in count(good.replace("share 0.40", "share 0.50"))
    assert "0 team-mix line(s)" in count(good.replace("trainee side only", "both sides"))


# ------------------------------------------------------------------------------------------------- the rule
def _report(reg, leg, rows, score):
    ids = list(TR.NINE if leg == "smogon32" else TR.SIX)
    refs = [(e["id"], e["sha256"]) for e in json.loads((HERE / "files.json").read_text())["references"]]

    def cell(pp):                                   # 500 pairs whose score is about pp
        w = round(500 * (pp - 50) / 100 * 2)
        return [100 - max(-w, 0) * 0, 0, 300 - abs(w), 0, 100 + abs(w)] if w >= 0 else [100 + abs(w), 0, 300 - abs(w), 0, 100]
    return {"schema": f"{reg}_leg_v1", "leg": leg, "panel": None if leg == "pool" else leg, "read": True, "rehearsal": False,
            "pairs": 500, "play_pin": TR.READ_PIN, "schedule_seed": TR.S_SCHEDULE[reg], "row_ids": ids,
            "row_sha256": [rows[i] for i in ids], "col_ids": [i for i, _ in refs], "col_sha256": [s for _, s in refs],
            "inconclusive": [], "regime_ids": [f"r_{leg}"], "played_on": [{"device": "cuda", "backend": "graph"}],
            "pair_counts": [[cell(score(i, leg))] * 7 for i in ids]}


@pytest.mark.parametrize("gain, u, want", [(3.0, 0.0, "TUNED"), (3.0, -2.5, "TUNED-AT-A-PRICE"), (0.2, 0.0, "NOT-BETTER"), (-3.0, 0.0, "WORSE")])
def test_the_gate_on_stand_in_reports(tmp_path, monkeypatch, gain, u, want):
    refs = [(e["id"], e["sha256"]) for e in json.loads((HERE / "files.json").read_text())["references"]]
    rows = {i: f"{n:064x}" for n, i in enumerate(TR.NINE)}
    monkeypatch.setattr(TR, "registered", lambda: {k: (rows, refs) for k in TR.S_SCHEDULE})

    def score(i, leg):
        return 53.0 + ((gain if leg == "smogon32" else u) if i.startswith("samp") else -2.0 if i.startswith("par") else 0.0)

    def dump(reg, leg):
        p = tmp_path / f"{reg}_{leg}.json"
        p.write_text(json.dumps(_report(reg, leg, rows, score)))
        return p
    s, us = [dump(r, "smogon32") for r in TR.S_SCHEDULE], [dump("samp_tune", x) for x in TR.U_LEGS]
    g = TR.gate(s, us)
    assert (g["label"], g["next"]) == (want, "PLAY-KAKUNA" if want == "TUNED" else "NO-KAKUNA-GAME"), g["inconclusive"]
    assert abs(g["S"]["D_pp"] - gain) < 0.2 and abs(g["reported"]["on_the_32"]["continuation_ctl_minus_par"]["D_pp"] - 2.0) < 0.2
    bad = json.loads(s[1].read_text())
    bad["schedule_seed"] = 10
    s[1].write_text(json.dumps(bad))
    assert TR.gate(s, us)["label"] == "INCONCLUSIVE"


def test_the_rules_selfcheck_and_the_registered_manifests():
    assert TR.selfcheck() == 0
    for name, p in MF.OUT.items():
        doc = json.loads(p.read_text())
        assert doc["play_pin"] == MF.READ_PIN == TR.READ_PIN and [e["id"] for e in doc["calibrated"]][:3] == list(TR.CTL)
        assert {e["id"]: e["legs"] for e in doc["calibrated"]} == {f"{f}_s{s}": MF.LEGS[name][f] for f in ("ctl", "samp", "par")
                                                                 for s in MF.SEEDS if any(e["id"] == f"{f}_s{s}" for e in doc["calibrated"])}


def test_the_kakuna_spec_is_its_writers_and_the_panel_is_the_corpus():
    from main import heldout_panels as HP
    from utils.team_corpora import load_corpus

    assert json.loads((HERE / "read_spec_kakuna.json").read_text()) == _load("make_spec").spec()
    assert {k[:-4]: v.strip() for k, v in HP.panel_team_texts("smogon32")} == {i: t.strip() for i, t in zip(*(lambda c: (c.ids, c.texts))(load_corpus("smogon32_v1")))}


def test_the_panel_installer_refuses_a_directory_that_holds_something_else(tmp_path):
    ip = _load("install_panel")
    ip.install(((tmp_path / "a", ".txt"), (tmp_path / "b", ".gen3ou_team")))
    ip.install(((tmp_path / "a", ".txt"),))                                         # idempotent
    assert len(list((tmp_path / "b").iterdir())) == 32
    (tmp_path / "a" / "stray.txt").write_text("x")
    with pytest.raises(SystemExit, match="other files"):
        ip.install(((tmp_path / "a", ".txt"),))
