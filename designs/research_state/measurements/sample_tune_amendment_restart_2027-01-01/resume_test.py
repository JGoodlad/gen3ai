"""SAMPLE-TUNE Amendment 1's tools: on real banked records, planted defects, and a whole resume with a stand-in launcher
(CPU; no game, no model, no real run dir written)."""
import copy
import importlib.util
import json
import os
import shutil
import subprocess
import sys
import zipfile
from pathlib import Path

import pytest

HERE = Path(__file__).resolve().parent
ARCHIVE = Path("/home/goodlad/gen3ai_archive")
COOL_META = ARCHIVE / "cool/finals/rb_cool_s7381/metadata.json"
H1_BEFORE, H1_AFTER = ARCHIVE / "h1_opp_t/pre_resume_s7383/metadata.json", ARCHIVE / "h1_opp_t/finals/rb_h1_oppt_s7383/metadata.json"
needs_archive = pytest.mark.skipif(not (COOL_META.is_file() and H1_AFTER.is_file()), reason="the box's run archive is absent")


def _load(path, name):
    spec = importlib.util.spec_from_file_location(name, path)
    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)
    return mod


RT = _load(HERE / "resume_tools.py", "samp_resume_tools")
COOL, PIN = RT.COOL, RT.CD.TUNE_PIN
Z0 = 466_682_236


def make_save(run, name="final_model_interrupted", step=Z0, **over):
    z = Path(run) / f"{name}.zip"
    z.parent.mkdir(parents=True, exist_ok=True)
    for path, parts in ((z, RT.ZIP_PARTS), (z.with_suffix(".magnet.pt"), {"x/data.pkl"})):
        with zipfile.ZipFile(path, "w") as f:
            for p in sorted(parts):
                f.writestr(p, p * 400)
    z.with_suffix(".json").write_text(json.dumps({"num_timesteps": step, "lr": COOL.cosine(step), "handoff_lr": COOL.HANDOFF, "git_hash": PIN, **over}))
    return z


def fork_record(final=True):
    """COOL's real record with what the launch changes, as the registration's own test builds it."""
    return _load(RT.REG / "tune_tools_test.py", "samp_tune_tools_test").fork_record()


def restarted(ctl, fork, zip_path):
    f = copy.deepcopy(fork)
    c = f["cli_args"]
    c["model"], c["_recipe_record_role"] = str(zip_path), "restart"
    c["_recipe_record_inherited"] = [[k, v, s.replace("parent ", "")] for k, v, s in ctl["cli_args"]["_recipe_record_inherited"]]
    return f


# ------------------------------------------------------------------------------------------------ the save
def test_the_interrupted_save_and_a_checkpoint_are_sound_and_the_newest_wins(tmp_path):
    make_save(tmp_path)
    make_save(tmp_path, "checkpoints/checkpoint_466000006_steps", 466_000_006)
    best, refused = RT.pick(tmp_path)
    assert best["step"] == Z0 and best["zip"].endswith("final_model_interrupted.zip") and refused == {}
    assert RT.pick(tmp_path, 466_000_006)[0]["zip"].endswith("checkpoint_466000006_steps.zip")
    make_save(tmp_path, "checkpoints/checkpoint_467000001_steps", 467_000_001)      # an older interrupted save never wins
    assert RT.pick(tmp_path)[0]["step"] == 467_000_001


@pytest.mark.parametrize("defect", ["torn_zip", "no_magnet", "torn_magnet", "no_sidecar", "no_handoff", "decayed_handoff", "off_schedule", "other_pin", "parent_step"])
def test_a_save_that_is_not_sound_is_refused_and_the_checkpoint_before_it_is_used(tmp_path, defect):
    make_save(tmp_path, "checkpoints/checkpoint_466000006_steps", 466_000_006)
    over = {"no_handoff": {"handoff_lr": None}, "decayed_handoff": {"handoff_lr": COOL.cosine(Z0)}, "off_schedule": {"lr": COOL.cosine(Z0) / 2},
            "other_pin": {"git_hash": "0" * 40}, "parent_step": {"num_timesteps": 460_000_000}}.get(defect, {})
    z = make_save(tmp_path, **over)
    if defect == "torn_zip":
        z.write_bytes(z.read_bytes()[:300])
    elif defect in ("no_magnet", "no_sidecar"):
        z.with_suffix(".magnet.pt" if defect == "no_magnet" else ".json").unlink()
    elif defect == "torn_magnet":
        z.with_suffix(".magnet.pt").write_bytes(b"\0" * 500)
    best, refused = RT.pick(tmp_path)
    assert best["step"] == 466_000_006 and list(refused) == ["final_model_interrupted.zip"]


def test_a_crash_save_is_never_offered(tmp_path):
    make_save(tmp_path, "final_model_exception")
    assert RT.pick(tmp_path) == (None, {}) and RT.save_problems(tmp_path / "final_model_exception.zip")[0]


def test_the_command_differs_from_the_registered_one_in_the_model_alone():
    for n in "123":
        reg = (RT.REG / f"argv_samp_s738{n}.txt").read_text()
        a, b = reg.split(), RT.resume_argv(reg, "/x/y.zip").split()
        i = a.index("--model") + 1
        assert b[i] == "/x/y.zip" and a[:i] + a[i + 1:] == b[:i] + b[i + 1:]


# ------------------------------------------------------------------------------------- the guards across a restart
@needs_archive
def test_the_three_traces_are_what_the_one_real_resume_on_these_lineages_left():
    a, b = (RT.CD._normalised(json.loads(p.read_text())["cli_args"]) for p in (H1_BEFORE, H1_AFTER))
    assert set(RT.CD._diff(a, b)) == {"_recipe_record_role", "_recipe_record_inherited", "model"}
    fake = {"cli_args": a}, {"cli_args": b}
    probs, plain = RT.undo_restart(*fake)
    assert probs == [] and plain["cli_args"] == a


@needs_archive
def test_the_config_guard_fails_as_registered_and_passes_as_amended(tmp_path):
    ctl, fork = fork_record()
    f = restarted(ctl, fork, Path(fork["cli_args"]["run_dir"]) / "final_model_interrupted.zip")
    assert RT.CD.judge_metadata(ctl, f) == 1
    probs, plain = RT.undo_restart(ctl, f)
    assert probs == [] and RT.CD.judge_metadata(ctl, plain) == 0
    for k, v in (("model", fork["cli_args"]["run_dir"] + "/final_model_exception.zip"), ("model", "/elsewhere/checkpoints/a.zip"),
                 ("_recipe_record_role", "fork"), ("_recipe_record_inherited", [["vf_coef", 0.7, "model_config.json"]])):
        g = copy.deepcopy(f)
        g["cli_args"][k] = v
        assert RT.undo_restart(ctl, g)[0], k
    g = copy.deepcopy(f)
    g["cli_args"]["n_epochs"] = 5                                   # anything else that moved still fails
    assert RT.CD.judge_metadata(ctl, RT.undo_restart(ctl, g)[1]) == 1


def test_the_games_by_team_are_counted_per_step_played():
    ctl = {"lineage": {"fork_step": 460_000_000}, "team_win_rates": {"step": 480_000_000, "n_games": 400_000}}
    fork = lambda games: {"lineage": {"fork_step": 460_000_000}, "team_win_rates": {"step": 480_000_000, "n_games": games}}  # noqa: E731
    # five restarts that each play 900,000 steps twice: 24.5M steps played into the table, at the lever's rate
    recs = [{"team_table_step": 465_900_000, "step": 465_000_000}] * 5
    games = round(0.6 * 20_000 * 24.5)
    assert RT.teams_problems(ctl, fork(games), recs)[0] == [] and RT.teams_problems(ctl, fork(games), [])[0]
    assert RT.teams_problems(ctl, fork(round(20_000 * 24.5)), recs)[0]              # no lever still reads 1.0
    ahead = [{"team_table_step": 466_584_570, "step": Z0}]                          # an interrupted save: 97,666 steps never counted
    assert abs(RT.teams_problems(ctl, fork(round(0.6 * 20_000 * 19.902334)), ahead)[1] - 0.6) < 1e-4


def sessions(w, second_model, second_pid=4242, flags=True):
    argv = (RT.REG / "argv_samp_s7381.txt").read_text().strip()
    for k, pid, a in ((1, 4242, argv), (2, second_pid, RT.resume_argv(argv, second_model))):
        a = a if flags or k == 1 else a.replace("--team-mix-sides trainee", "")
        (w / f"launch_s7381.session{k}.launcher.log").write_text(f"[launcher] Child PID {pid} started\n")
        (w / f"launch_s7381.session{k}.childargv.txt").write_text(f"2027-01-01 0{k}:00:00 child {pid}: python x {a}\n")


def test_starts_reads_two_boots_that_handed_out_one_process_number(tmp_path):
    run, w = tmp_path / "rb_samp_s7381", tmp_path / "w"
    w.mkdir()
    z = make_save(run)
    sessions(w, z)
    probs, lines = RT.starts_problems(w, 1, run)
    assert probs == [] and "2 child start(s), 1 restart(s)" in lines[-1]
    assert RT.main(["combine", str(w), "1"]) == 0 and "Child PID 200004242 started" in (w / "launch_s7381.launcher.log").read_text()


@pytest.mark.parametrize("defect", ["crash_save", "parent_again", "no_mix", "no_handoff"])
def test_starts_fails_on_a_resume_that_is_not_valid(tmp_path, defect):
    run, w = tmp_path / "rb_samp_s7381", tmp_path / "w"
    w.mkdir()
    z = make_save(run, **({"handoff_lr": None} if defect == "no_handoff" else {}))
    sessions(w, {"crash_save": run / "final_model_exception.zip", "parent_again": COOL.PARENTS[0]}.get(defect, z), flags=defect != "no_mix")
    assert RT.starts_problems(w, 1, run)[0]


def test_the_launcher_hours_sum_every_launch_and_a_power_cut_is_read_from_the_last_write(tmp_path):
    (tmp_path / "driver.status").write_text(
        "2027-01-01 09:18:45 SAMPW: START s7381: python -m main.launcher x\n"
        "2027-01-01 11:18:30 SAMPW: END s7381: launcher exit 0 after 7185 s (cumulative 7185 s); recorded step 466682236\n"
        "2027-01-01 11:18:30 SAMPW: HOLD: s7381: no final at the target\n"
        "2027-01-01 13:00:00 SAMPW: RESUME s7381: python -m main.launcher y\n")
    ls = RT.launches(tmp_path)
    assert [(x["seconds"], x["exit"]) for x in ls] == [(7185, 0), (None, None)]
    run = tmp_path / "run"
    run.mkdir()
    (run / "a").write_text("")
    import time
    os.utime(run / "a", (time.mktime(time.strptime("2027-01-01 13:30:00", "%Y-%m-%d %H:%M:%S")),) * 2)
    os.utime(run, (0, 0))
    assert RT.last_sign(tmp_path, 1, run) - time.mktime(time.strptime(ls[1]["began"], "%Y-%m-%d %H:%M:%S")) == 1800
    with open(tmp_path / "driver.status", "a") as f:
        f.write("2027-01-02 09:00:00 SAMPW: CLOSED s7381: its last launch left no END line (a power cut): it lived to its last write, after 1800 s\n")
    assert sum(x["seconds"] for x in RT.launches(tmp_path)) == 8985


# --------------------------------------------------------------------- the whole resume, with a stand-in launcher
STANDIN = r'''#!{py}
"""`-m main.launcher <argv>`: a stand-in that starts one child, prints the real launcher's counted lines and leaves a final."""
import json, os, shutil, subprocess, sys, time
if sys.argv[1:3] != ["-m", "main.launcher"]:
    os.execv("{py}", ["{py}", *sys.argv[1:]])
a = sys.argv[3:]
run = os.path.dirname(a[a.index("--model") + 1])
child = subprocess.Popen(["{py}", "-c", "import time; time.sleep(8)", *a])
print(f"Child PID {{child.pid}} started", flush=True)
for s in ("beside the entropy bonus (ent_coef 0; x", "[TEAM-MIX] smogon32_v1@ALL (32 teams, tier sha 2ab929331228) share 0.40 on the trainee side only",
          "[EVAL REGIME] eval sentinels GREEDY + symmetric teams"):
    print(s, flush=True)
with open(run + "/launcher_child.full.log", "a") as f:
    f.write("[TwoPhaseLR] Phase 2 (cosine) at step\n{extra}")
child.wait()
if "{dies}" == "no":
    shutil.copytree("{after}", run, dirs_exist_ok=True)
'''


def rehearse(tmp_path, how="exit 0", extra="", dies="no", verb="resume 1"):
    """A half-finished fork as the real one stands (real COOL record + the lever), resumed by ``resume.sh`` itself."""
    from torch.utils.tensorboard import SummaryWriter
    models, w, run, after = tmp_path / "models", tmp_path / "w", tmp_path / "models/rb_samp_s7381", tmp_path / "after"
    w.mkdir()
    ctl, fork = fork_record()
    fork["cli_args"]["run_dir"] = str(run)
    step0, upd = COOL.fork_step_of(fork), COOL.UPDATE

    def rows(d, steps, prev):
        sw = SummaryWriter(str(d / "tb"))
        for s in steps:
            sw.add_scalar("train/learning_rate", COOL.cosine(prev), s)
            sw.add_scalar("train/lr_annealing", COOL.cosine(s), s)
            sw.add_scalar("train/approx_kl", 0.006, s)
            prev = s
        sw.close()
    z = make_save(run)
    rows(run, range(step0 + upd, Z0, upd), step0)
    (run / "launcher_child.full.log").write_text("No persisted handoff_lr on resume\n[TwoPhaseLR] Phase 2 (cosine) at step\n")
    table = {"step": 466_584_570, "n_games": round(fork["team_win_rates"]["n_games"] * (466_584_570 - step0) / (fork["team_win_rates"]["step"] - step0))}
    (run / "metadata.json").write_text(json.dumps({**fork, "num_timesteps": Z0, "team_win_rates": table}))
    last = 480_088_940
    rows(after, [*range(Z0 + upd, last, upd), last], Z0)
    for k in ("final_model.zip", "final_model.magnet.pt", "model_config.json"):
        (after / k).write_text(k)
    make_save(after, "checkpoints/checkpoint_480000050_steps", 480_000_050)
    (after / "metadata.json").write_text(json.dumps({**restarted(ctl, fork, z), "num_timesteps": last}))
    began = "2027-01-01 09:18:45 SAMPW: START s7381: python -m main.launcher x\n"
    (w / "driver.status").write_text(began + (f"2027-01-01 11:18:30 SAMPW: END s7381: launcher {how} after 7185 s (cumulative 7185 s); recorded step {Z0}\n" if how != "cut" else ""))
    (w / "launch_s7381.launcher.log").write_text("Child PID 77 started\nbeside the entropy bonus (ent_coef 0; x\n[EVAL REGIME] eval sentinels GREEDY + symmetric teams\n"
                                                 "[TEAM-MIX] smogon32_v1@ALL (32 teams, tier sha 2ab929331228) share 0.40 on the trainee side only\n")
    (w / "launch_s7381.childargv.txt").write_text("2027-01-01 09:18:51 child 77: python x " + (RT.REG / "argv_samp_s7381.txt").read_text())
    fake = tmp_path / "python3"
    fake.write_text(STANDIN.format(py=sys.executable, extra=extra, dies=dies, after=after))
    fake.chmod(0o755)
    script = tmp_path / "go.sh"
    script.write_text(f"""set -u
source {HERE}/resume.sh
MAIN={HERE.parents[3]}; PY={fake}; TOKF=/dev/null; OWNER=test
TC=$(taskset -cp $$ | sed 's/.*: //')
preflight() {{ :; }}; dry() {{ :; }}; boundary() {{ say "BOUNDARY-CALLED $1"; }}
main() {{ say "MAIN-CALLED $* with $HARD_STOP_S"; }}
case "{verb}" in go) resume_main go /dev/null test;; *) {verb};; esac
""")
    env = {**os.environ, "SAMP_MODELS": str(models), "SAMP_W": str(w), "CUDA_VISIBLE_DEVICES": "", "OMP_NUM_THREADS": "1"}
    r = subprocess.run(["bash", str(script)], env=env, capture_output=True, text=True, timeout=600)
    return r, (w / "driver.status").read_text(), w, run


@needs_archive
def test_go_resumes_guards_and_hands_the_rest_to_the_drivers_run(tmp_path):
    r, status, w, _run = rehearse(tmp_path, verb="go")
    assert r.returncode == 0, status + r.stderr
    assert "RESUME-FROM s7381: from final_model_interrupted.zip at step 466,682,236" in status
    assert "START-CHECK s7381" in status and "GUARDS s7381 (final): CONFIG-DIFF OK" in status and "BOUNDARY-CALLED 1" in status
    spent = 68_400 - sum(x["seconds"] for x in RT.launches(w))
    assert f"MAIN-CALLED run /dev/null test with {spent}" in status and spent < 68_400 - 7_185
    assert (w / "launch_s7381.session1.launcher.log").read_text().startswith("Child PID 77 started")
    assert "2 launches" in status and "HOLD" not in status


@needs_archive
def test_a_resume_whose_child_reseeded_the_cosine_is_held(tmp_path):
    r, status, _w, _run = rehearse(tmp_path, extra="No persisted handoff_lr on resume\\n")
    assert r.returncode == 1 and "a restart re-seeded the cosine" in status and "BOUNDARY-CALLED" not in status


@needs_archive
def test_a_resumed_fork_stopped_again_holds_without_a_final_and_can_be_resumed_again(tmp_path):
    r, status, w, run = rehearse(tmp_path, dies="yes")
    assert r.returncode == 1 and "HOLD: s7381: no final at the target" in status
    assert len(RT.session_files(w, 1)) == 2 and RT.pick(run)[0]["step"] == Z0
    assert RT.main(["ended", str(w), "1", str(run)]) == 0 and [x["exit"] for x in RT.launches(w)] == [0, 0]


@needs_archive
def test_a_power_cut_is_closed_and_resumed(tmp_path):
    r, status, w, _run = rehearse(tmp_path, how="cut")
    assert r.returncode == 0, status + r.stderr
    assert "CLOSED s7381" in status and "GUARDS s7381 (final): CONFIG-DIFF OK" in status


@needs_archive
@pytest.mark.parametrize("how,why", [("exit 10", "ended 'exit 10'"), ("exit 1", "ended 'exit 1'")])
def test_a_fault_or_a_crash_is_not_covered(tmp_path, how, why):
    r, status, _w, _run = rehearse(tmp_path, how=how)
    assert r.returncode == 1 and why in status and "RESUME s7381" not in status


@needs_archive
def test_set_aside_moves_a_fork_with_no_sound_save_and_refuses_one_that_has_one(tmp_path):
    r, status, w, run = rehearse(tmp_path, verb="set_aside 1")
    assert r.returncode == 1 and "it has a sound save" in status and run.is_dir()
    shutil.rmtree(tmp_path)
    tmp_path.mkdir()
    r, status, w, run = rehearse(tmp_path, verb="rm $(run_of 1)/final_model_interrupted.json; set_aside 1")
    assert r.returncode == 0 and "SET-ASIDE s7381" in status and not run.exists()
    kept = next((w / "set_aside").iterdir())
    assert (kept / "rb_samp_s7381/launcher_child.full.log").is_file() and (kept / "launch_s7381.launcher.log").is_file()


def test_the_driver_functions_this_script_replaces_are_the_ones_it_names():
    """A change to the driver that renames or drops a function this script re-reads fails here, not at a resume."""
    out = subprocess.run(["bash", "-c", f"source {HERE}/resume.sh; declare -F guards_registered starts_check_registered watch_starts count_problems boundary ended grow1_alive lane"],
                         capture_output=True, text=True, env={**os.environ, "SAMP_W": "/tmp", "SAMP_MODELS": "/tmp"})
    assert len(out.stdout.split()) == 8, out.stderr


def test_what_is_alive_is_seen_and_this_script_is_not_its_own_rival(tmp_path):
    d = tmp_path / "sample_tune_amendment_restart_2027-01-01"
    d.mkdir()
    (d / "resume.sh").write_text(f"source {HERE}/resume.sh\n[ \"$1\" = go ] && {{ x=$(samp_alive | grep -e \"$2\" -e \"pid $$\" | head -1); echo \"seen: $x\"; }}\n")
    env = {**os.environ, "SAMP_W": str(tmp_path), "SAMP_MODELS": str(tmp_path)}
    ask = ["bash", str(d / "resume.sh"), "go", "rb_samp_s7389"]
    assert subprocess.run(ask, capture_output=True, text=True, env=env).stdout.strip() == "seen:"
    other = subprocess.Popen([sys.executable, "-c", "import time; time.sleep(60)", "--run-name", "rb_samp_s7389"])
    try:
        assert f"pid {other.pid}: a process of rb_samp_s7389" in subprocess.run(ask, capture_output=True, text=True, env=env).stdout
    finally:
        other.kill()
        other.wait()
