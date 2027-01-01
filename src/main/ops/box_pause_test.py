"""The stop-for-Windows tool on stand-in processes this file starts (never a real launcher: its process table is handed in)."""
import json
import os
import re
import signal
import subprocess
import sys
import time
import zipfile

import pytest

from main.ops import box_pause as B

SHA = "a" * 40

# A stand-in run: on SIGTERM it does what MODE says and exits. `child` also starts a second process that lives a moment longer.
STANDIN = r'''
import os, shutil, signal, subprocess, sys, time
mode, run, ready = sys.argv[1:4]
def bye(*_):
    if mode in ("save", "damaged"):
        for ext in (".zip", ".json"):
            shutil.copy(run + "/../prepared" + ext, run + "/final_model_interrupted" + ext)
        if mode == "damaged":
            b = open(run + "/final_model_interrupted.zip", "rb").read()
            open(run + "/final_model_interrupted.zip", "wb").write(b[: len(b) // 2])
        open(run + "/latest.txt", "w").write("final_model_interrupted.zip\n")
    if mode != "stuck":
        os._exit(0)
signal.signal(signal.SIGTERM, bye)
open(ready, "w").write("x")
while True:
    time.sleep(0.05)
'''


def write_save(stem, step, side=None, magnet=False):
    os.makedirs(os.path.dirname(stem), exist_ok=True)
    with zipfile.ZipFile(f"{stem}.zip", "w") as z:
        z.writestr("data", json.dumps({"num_timesteps": step}))
        z.writestr("policy.pth", os.urandom(4000))
        z.writestr("policy.optimizer.pth", os.urandom(4000))
    if side is not False:
        with open(f"{stem}.json", "w") as f:
            json.dump({"num_timesteps": step, "lr": 1e-4, "grad_accum_steps": 32, **(side or {})}, f)
    if magnet:
        with zipfile.ZipFile(f"{stem}.magnet.pt", "w") as z:
            z.writestr("x/data.pkl", "x")
    return f"{stem}.zip"


class Rig:
    """An archive of stand-in runs, a table that holds only the processes started here, and what the tool printed."""

    def __init__(self, root):
        self.models, self.lines, self.procs, self.fake = root / "models", [], [], {}
        self.models.mkdir()
        self.script = root / "standin.py"
        self.script.write_text(STANDIN)
        self.box = B.Box(self.models, root / "state/box_pause.json", self.table, self.lines.append, stop_s=20.0, settle_s=0.1, down=lambda: None)

    def table(self):
        return {p.pid: self.fake[p.pid] for p in self.procs if p.poll() is None}

    def run(self, name, ckpt=1_000_000, steps=9_000_000, command=None, **cli):
        d = self.models / name
        d.mkdir()
        (d / "metadata.json").write_text(json.dumps({"git_hash": SHA, "cli_args": {"steps": steps, **cli}, "launcher_command":
                                         command or f"/x/src/main/launcher/__main__.py --arch production --run-name {name} --steps {steps} --seed 7"}))
        (d / "launcher_child.log").write_text("x")
        if ckpt:
            write_save(str(d / f"checkpoints/checkpoint_{ckpt}_steps"), ckpt, magnet=True)
            (d / "latest.txt").write_text(f"checkpoints/checkpoint_{ckpt}_steps.zip\n")
            old = time.time() - 600
            os.utime(d / f"checkpoints/checkpoint_{ckpt}_steps.zip", (old, old))
        write_save(str(self.models / "prepared"), ckpt + 500_000)
        return d

    def start(self, mode, run, argv=None, trainer_of=None):
        ready = self.models.parent / f"ready{len(self.procs)}"
        p = subprocess.Popen([sys.executable, str(self.script), mode, str(run), str(ready)])
        self.procs.append(p)
        self.fake[p.pid] = argv or ["/env/bin/python3", "-m", "main.launcher", "--run-name", os.path.basename(run)]
        for _ in range(600):
            if ready.exists():
                return p
            time.sleep(0.02)
        raise AssertionError("the stand-in did not start")

    @property
    def text(self):
        return "\n".join(self.lines)

    def marker(self):
        return json.loads(self.box.marker.read_text())


@pytest.fixture
def rig(tmp_path):
    r = Rig(tmp_path)
    yield r
    for p in r.procs:
        if p.poll() is None:
            p.kill()
        p.wait()


# --------------------------------------------------------------------------------------------------- stop
def test_a_good_save_is_safe_and_the_marker_names_it(rig):
    d = rig.run("rb_a")
    rig.start("save", d)
    assert B.stop(rig.box) is True and "SAFE TO REBOOT." in rig.text
    m = rig.marker()
    assert m["safe"] and m["finished"] and m["runs"][0]["zip"].endswith("final_model_interrupted.zip")
    assert m["runs"][0]["step"] == 1_500_000 and m["runs"][0]["saved_on_stop"] and m["runs"][0]["stopped"]


def test_a_damaged_save_falls_back_to_the_checkpoint_before_it_and_says_what_is_lost(rig):
    d = rig.run("rb_a")
    rig.start("damaged", d)
    assert B.stop(rig.box) is True
    row = rig.marker()["runs"][0]
    assert row["step"] == 1_000_000 and not row["saved_on_stop"]
    assert "final_model_interrupted.zip cannot be used: final_model_interrupted.zip is damaged" in rig.text and "trained again" in rig.text


def test_when_no_save_can_be_used_it_is_not_safe(rig):
    d = rig.run("rb_a")
    z = d / "checkpoints/checkpoint_1000000_steps.zip"
    z.write_bytes(z.read_bytes()[:900])
    rig.start("damaged", d)
    assert B.stop(rig.box) is False and "NOT SAFE YET" in rig.text and not rig.marker()["safe"]


def test_a_stop_without_a_new_save_uses_the_last_checkpoint(rig):
    d = rig.run("rb_a")
    rig.start("none", d)
    assert B.stop(rig.box) is True and rig.marker()["runs"][0]["saved_on_stop"] is False


def test_a_run_with_no_save_yet_has_nothing_to_lose_and_is_no_problem(rig):
    d = rig.run("rb_a", ckpt=0)
    rig.start("none", d)
    assert B.check(rig.box) is True and "no save yet" in rig.text
    assert B.stop(rig.box) is True and "had no save yet" in rig.text and "PROBLEM" not in rig.text


def test_a_stuck_trainer_is_not_waited_on_for_ever_and_is_left_alive(rig):
    d = rig.run("rb_a")
    p = rig.start("stuck", d)
    rig.box.stop_s = 1.0
    assert B.stop(rig.box) is True and "It has not stopped yet" in rig.text
    assert p.poll() is None and rig.marker()["runs"][0]["stopped"] is False


def test_several_launchers_are_asked_together(rig):
    procs = [rig.start("save", rig.run(f"rb_{k}")) for k in "abc"]
    t0 = time.time()
    assert B.stop(rig.box) is True and time.time() - t0 < 15
    assert all(p.poll() is not None for p in procs) and len(rig.marker()["runs"]) == 3


def test_a_trainer_that_outlives_its_launcher_is_waited_on_and_one_without_a_launcher_is_asked_itself(rig):
    d = rig.run("rb_a")
    orphan = rig.start("save", d, argv=["/env/bin/python3", "/pin/src/main/train_rl_agent.py", "--run-dir", str(d)])
    live = B.live_runs(rig.table(), rig.models)
    assert [(r.ask, r.run) for r in live] == [(orphan.pid, str(d))]
    assert B.stop(rig.box) is True and orphan.poll() is not None and rig.marker()["runs"][0]["step"] == 1_500_000


def test_a_run_started_by_a_program_after_the_stop_is_stopped_too(rig):
    a, b = rig.run("rb_a"), rig.run("rb_b")
    rig.start("save", a)
    real, late = rig.table, []

    def table():
        if rig.procs[0].poll() is not None and not late:
            late.append(rig.start("save", b))
        return real()
    rig.box.table = table
    assert B.stop(rig.box) is True and "stopping that one too" in rig.text
    assert late[0].poll() is not None and [os.path.basename(r["run"]) for r in rig.marker()["runs"]] == ["rb_a", "rb_b"]


def test_no_training_at_all(rig):
    assert B.check(rig.box) is True and B.stop(rig.box) is True
    assert rig.lines.count("No training is running.") == 2 and rig.marker()["runs"] == [] and "SAFE TO REBOOT." in rig.text


def test_a_marker_exists_before_the_first_run_has_stopped(rig, monkeypatch):
    d = rig.run("rb_a")
    rig.start("save", d)
    seen = []
    monkeypatch.setattr(B, "_ask", lambda box, runs, real=B._ask: (seen.append(rig.marker()), real(box, runs))[1])
    B.stop(rig.box)
    assert seen[0]["finished"] is False and seen[0]["runs"] == [{"run": str(d), "asked": True}]


def test_a_dry_run_a_watcher_and_a_worker_are_not_training(rig):
    t = {1: ["/env/bin/python3", "-m", "main.launcher", "--dry-run", "--run-name", "x"], 2: ["/bin/bash", "-c", "python -m main.launcher x"],
         3: ["/usr/bin/grep", "train_rl_agent.py"]}
    assert not any(B.is_launcher(a) or B.is_trainer(a) for a in t.values())


def test_the_test_scheduler_is_asked_to_start_no_further_one(rig):
    d = rig.run("rb_a", ckpt=0)
    p = rig.start("none", d, argv=["/env/bin/python3", "/c/foulplay_r1/window.py", "run"])
    assert B.stop(rig.box) is True and "No further Foul Play test will start." in rig.text
    p.wait(10)
    assert rig.marker()["foulplay_window"]["pid"] == p.pid


# ------------------------------------------------------------------------------------------ which save is sound
@pytest.mark.parametrize("cli,side,ok", [
    ({}, {}, True),
    ({"anneal_lr_start_steps": 900_000}, {"handoff_lr": 1e-4}, True),
    ({"anneal_lr_start_steps": 900_000}, {}, False),
    ({"anneal_lr_start_steps": 2_000_000}, {}, True),                        # before the schedule starts there is none to lose
    ({"adaptive_batch": "on"}, {"grad_accum_steps": None}, False),
    ({}, {"num_timesteps": 999}, False),                                     # a power cut between the two renames of a fixed name
    ({}, False, False),
    ({"magnet_kl_coef": 0.05}, {}, False),
])
def test_the_rule_for_a_sound_save(tmp_path, cli, side, ok):
    z = write_save(str(tmp_path / "x"), 1_000_000, side)
    assert (B.judge_save(z, cli).problems == []) is ok
    if "magnet_kl_coef" in cli:
        write_save(str(tmp_path / "x"), 1_000_000, side, magnet=True)
        assert B.judge_save(z, cli).problems == []


def test_a_crash_save_is_used_only_when_latest_names_it(rig):
    d = rig.run("rb_a")
    write_save(str(d / "final_model_exception"), 1_200_000)
    assert B.best_save(str(d))[0].step == 1_000_000
    (d / "latest.txt").write_text("final_model_exception.zip\n")
    assert B.best_save(str(d))[0].step == 1_200_000


# --------------------------------------------------------------------------------------------- after the boot
def test_after_an_announced_stop_it_prints_the_restart_command_and_starts_nothing(rig):
    d = rig.run("rb_a")
    rig.start("save", d)
    B.stop(rig.box)
    rig.lines.clear()
    assert B.after(rig.box, boot=time.time() + 5) is True
    line = next(ln for ln in rig.lines if "main.launcher" in ln)
    assert line.strip() == (f"python -m main.launcher --run-name rb_a --steps 9000000 --seed 7 --model {d}/final_model_interrupted.zip "
                            f"--pin-commit {SHA}")
    assert "training lost: a minute or two at most" in rig.text and rig.table() == {}


def test_after_a_power_cut_the_cut_runs_are_found_without_a_marker(rig):
    d = rig.run("rb_cut")
    done = rig.run("rb_done", steps=1_000_000)
    write_save(str(done / "final_model"), 1_000_000)
    old = rig.run("rb_old")
    for p in old.glob("*.*"):
        os.utime(p, (time.time() - 30 * 86400,) * 2)
    z = d / "checkpoints/checkpoint_1000000_steps.zip"
    write_save(str(d / "checkpoints/checkpoint_2000000_steps"), 2_000_000)
    torn = d / "checkpoints/checkpoint_2000000_steps.zip"
    torn.write_bytes(torn.read_bytes()[:800])
    assert B.after(rig.box, boot=time.time() + 5) is True
    assert "No stop was recorded" in rig.text and "rb_cut" in rig.text and "rb_done" not in rig.text and "rb_old" not in rig.text
    assert f"not usable: {torn}" in rig.text and f"--model {z}" in rig.text and "about 10 minutes, trained again" in rig.text


def test_a_run_stopped_on_purpose_hours_before_the_machine_went_down_is_not_offered(rig):
    early, cut = rig.run("rb_early"), rig.run("rb_cut")
    for p in early.glob("*.*"):
        os.utime(p, (time.time() - 7200,) * 2)
    rig.box.down = time.time
    B.after(rig.box, boot=time.time() + 90_000)          # a day in Windows lies between
    assert "rb_cut" in rig.text and "rb_early" not in rig.text
    rig.lines.clear()
    B.after(rig.box, boot=time.time() - 8 * 3600)         # the clock Windows left, before it syncs
    assert "rb_cut" in rig.text and "rb_early" not in rig.text and cut.exists()
    rig.box.down = lambda: None
    B.after(rig.box, boot=time.time() + 5)
    assert "rb_early" in rig.text


def test_a_marker_cut_off_in_the_middle_of_a_stop_still_names_the_run(rig):
    d = rig.run("rb_a")
    rig.box.marker.parent.mkdir()
    rig.box.marker.write_text(json.dumps({"schema": B.SCHEMA, "at": "x", "finished": False, "runs": [{"run": str(d), "asked": True}]}))
    assert B.after(rig.box) is True and "cut off before it finished" in rig.text and "rb_a: stopped before its end" in rig.text


def test_a_run_that_is_back_or_finished_or_gone_gets_no_command(rig):
    a, b = rig.run("rb_a"), rig.run("rb_b", steps=1_000_000)
    write_save(str(b / "final_model"), 1_000_000)
    rig.start("none", a)
    rig.box.marker.parent.mkdir()
    rig.box.marker.write_text(json.dumps({"at": "x", "runs": [{"run": str(x)} for x in (a, b, rig.models / "rb_gone")]}))
    B.after(rig.box)
    assert "rb_a: running again." in rig.text and "rb_b: finished." in rig.text and "rb_gone: its folder is gone" in rig.text
    assert "main.launcher" not in rig.text


@pytest.mark.parametrize("command", ["--sync-to-main --run-name r --steps 5", "--no-pin --run-name r --steps 5", "--pin-to-hash abc --run-name r --steps 5",
                                     f"--pin-commit {SHA} --run-name r --steps 5 --model /parent/final_model.zip"])
def test_a_resume_never_moves_the_pin(rig, command):
    d = rig.run("r", command="/x/src/main/launcher/__main__.py " + command)
    args, warn = B.resume_command(str(d), "/s.zip")
    assert warn == [] and args.count("--pin-commit") == 1 and args[args.index("--pin-commit") + 1] == SHA
    assert args.count("--model") == 1 and args[args.index("--model") + 1] == "/s.zip"
    assert not {"--sync-to-main", "--no-pin", "--pin-to-hash"} & set(args)


def test_a_registered_run_is_sent_to_its_own_driver(tmp_path):
    for d, name, text in (("x_2027", "argv_s1.txt", "--run-name rb_x_s1 --steps 5"), ("x_amendment", "resume.sh", "source ../x_2027/launch_driver.sh"),
                          ("other", "argv_s1.txt", "--run-name rb_x_s11")):
        (tmp_path / d).mkdir()
        (tmp_path / d / name).write_text(text)
    assert B.registrations("rb_x_s1", tmp_path) == [str(tmp_path / "x_2027"), str(tmp_path / "x_amendment/resume.sh")]


def test_the_words_the_owner_reads_hold_no_jargon(rig):
    d = rig.run("rb_a")
    rig.start("save", d)
    B.check(rig.box)
    B.stop(rig.box)
    assert not re.search(r"SIGTERM|checkpoint|sidecar|pid|handoff|exit code", rig.text.replace("rb_a", ""), re.I)


def test_the_stop_signal_is_a_request_never_a_kill():
    src = open(B.__file__, encoding="utf-8").read()
    assert set(re.findall(r"os\.kill\([^,]+, ([\w.]+)\)", src)) == {"signal.SIGTERM"} and signal.SIGTERM == 15
