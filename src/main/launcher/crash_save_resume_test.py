"""A crash's exception save is FORENSIC: the launcher never resumes it (orchestrator ruling, 2026-11-28).

On 2026-11-28 a 28-minute read off a dead GPU produced NaN-free garbage weights; the crash handler committed them as
`final_model_exception.zip` and the restart resumed them. Now the trainer writes that file without moving
`latest.txt` (`main.train.run_io.save_exception_checkpoint`; only an exit-6 leak stop commits it), and the launcher's
glob fallback (`checkpoint.find_latest_checkpoint`, used when `latest.txt` is missing or stale) never picks it:

* a crash restart after a forensic save resumes the last PERIODIC checkpoint, end to end through `_supervise`;
* a run whose only zip is the forensic file refuses to restart with a line naming it, and propagates the child's code;
* a FRESH run stopped by the leak guard (exit 6) before its first periodic checkpoint is restarted from the save the
  trainer's one crash handler committed (`main.train.model_build.learn_crash_handler`, fresh and resume alike).

Each test fails on a revert of the part it names.
"""
import io
import os
import queue
import time
import zipfile
from contextlib import ExitStack
from unittest.mock import MagicMock, patch

from main.exit_codes import EXCEPTION_SAVE_ZIP, TrainExitCode
from main.launcher.checkpoint import find_latest_checkpoint, no_checkpoint_reason
from main.launcher.run import _SessionCtx, _supervise
from main.launcher.state import LauncherState


def _zip(path, marker: str) -> None:
    os.makedirs(os.path.dirname(path), exist_ok=True)
    with zipfile.ZipFile(path, "w") as z:
        z.writestr("data", marker)


class _Model:
    """A learner stub whose `save(path)` writes a real zip (SB3 appends `.zip` to a suffix-less name, nothing else)."""

    num_timesteps = 200

    def save(self, path: str) -> None:
        _zip(path if os.path.splitext(path)[1] else path + ".zip", "crash weights")


def _proc(rc: int) -> MagicMock:
    p = MagicMock()
    p.pid = 4343
    p.returncode = rc
    p.stdout = io.BytesIO(b"")
    p.wait.return_value = None
    return p


def _drive(run_dir, rcs, *, session_start: float, child_args=None):
    """`_supervise` over child exits ``rcs`` with the REAL checkpoint resolution; returns (code, Popen mock, events).
    ``child_args`` defaults to a session that resumed the periodic checkpoint."""
    ctx = _SessionCtx(child_args=child_args or ["--model", str(run_dir / "checkpoints" / "checkpoint_100_steps.zip"),
                                                "--run-dir", str(run_dir)],
                      child_env={}, train_script="train.py", src_dir="/src", run_dir=str(run_dir),
                      run_dir_box=[str(run_dir)], session_start=session_start, interval_seconds=3 * 3600,
                      grace_seconds=1200.0, pin=False)
    with ExitStack() as st:
        popen = st.enter_context(patch("main.launcher.child.subprocess.Popen",
                                       side_effect=[_proc(rc) for rc in rcs]))
        st.enter_context(patch("main.launcher.child.threading.Thread"))
        st.enter_context(patch("main.launcher.child.os.pipe", return_value=(3, 4)))
        st.enter_context(patch("main.launcher.child.os.close"))
        st.enter_context(patch("main.launcher.run._git_hash", return_value="abc1234"))
        st.enter_context(patch("main.launcher.run._save_crash_log", return_value=None))
        st.enter_context(patch("main.launcher.run.time.sleep"))
        st.enter_context(patch("main.launcher.run.atexit.register"))
        state = LauncherState(interval_hours=3.0)
        code = _supervise(state, queue.Queue(), ctx, interval_hours=3.0, grace_minutes=20.0, max_crash_restarts=3)
    return code, popen, state.snapshot().events


def _model_arg(popen_call) -> str:
    argv = popen_call.args[0]
    return argv[argv.index("--model") + 1]


def test_a_crash_restart_after_a_forensic_save_resumes_the_last_periodic_checkpoint(tmp_path):
    """The trainer's REAL crash save, then the launcher's REAL restart resolution. Fails on a revert of the trainer
    half: `latest.txt` would name the forensic zip and the restart's `--model` would be it."""
    from main.train.run_io import save_exception_checkpoint

    run_dir = tmp_path / "models" / "crashy_run"
    periodic = run_dir / "checkpoints" / "checkpoint_100_steps.zip"
    session_start = time.time() - 60
    _zip(str(periodic), "periodic")
    (run_dir / "latest.txt").write_text("checkpoints/checkpoint_100_steps.zip\n")
    assert save_exception_checkpoint(_Model(), str(run_dir), RuntimeError("CUDA error: unspecified launch failure"),
                                     sidecars=lambda _zip: None)
    assert (run_dir / EXCEPTION_SAVE_ZIP).is_file(), "the forensic file is written"

    code, popen, events = _drive(run_dir, [int(TrainExitCode.CRASH), int(TrainExitCode.COMPLETE)],
                                 session_start=session_start)
    assert code == 0 and popen.call_count == 2, (code, popen.call_count, events)
    assert _model_arg(popen.call_args_list[1]) == str(periodic), events
    assert any("Auto-restart" in e and "checkpoint_100_steps.zip" in e for e in events), events


def test_the_glob_fallback_never_picks_the_forensic_save(tmp_path):
    """`latest.txt` missing: the fallback picks the periodic checkpoint even though the forensic zip is newer, and
    with no periodic checkpoint it finds NOTHING. Fails on a revert of the launcher half (the glob's step key ties
    the forensic zip with a final-model singleton and breaks the tie by mtime)."""
    run_dir = tmp_path / "run"
    _zip(str(run_dir / EXCEPTION_SAVE_ZIP), "crash weights")
    assert find_latest_checkpoint(run_dir=str(run_dir)) is None
    assert find_latest_checkpoint(models_root=str(tmp_path)) is None, "the un-scoped search skips it too"
    interrupted = run_dir / "final_model_interrupted.zip"
    _zip(str(interrupted), "interrupted")
    os.utime(interrupted, (1_000_000_000, 1_000_000_000))       # older than the forensic zip
    assert find_latest_checkpoint(run_dir=str(run_dir)) == str(interrupted)


def test_a_run_with_only_the_forensic_save_refuses_to_restart_and_says_why(tmp_path):
    """A crash before the first periodic checkpoint: nothing resumable, so the launcher refuses with a line naming the
    forensic file and propagates the child's code. Fails on a revert of the launcher half (it would restart from
    the forensic zip: a second spawn)."""
    run_dir = tmp_path / "models" / "fresh_crash"
    session_start = time.time() - 60
    _zip(str(run_dir / EXCEPTION_SAVE_ZIP), "crash weights")
    code, popen, events = _drive(run_dir, [int(TrainExitCode.CRASH), int(TrainExitCode.COMPLETE)],
                                 session_start=session_start)
    assert code == int(TrainExitCode.CRASH) and popen.call_count == 1, (code, popen.call_count, events)
    assert any("FORENSIC" in e and EXCEPTION_SAVE_ZIP in e and "cannot restart" in e for e in events), events
    assert "FORENSIC" not in no_checkpoint_reason(str(tmp_path / "empty"))


def test_a_fresh_runs_leak_stop_before_its_first_checkpoint_is_restarted_from_its_committed_save(tmp_path):
    """The trainer's REAL crash handler on a FRESH run dir (no checkpoint, no `latest.txt`), then the launcher's REAL
    restart of a session that started fresh (no `--model` in its argv). Fails if the handler does not save (the fresh
    path before the fix: the launcher finds nothing, refuses to restart and returns 6 after ONE spawn)."""
    from agents.training.learner_lifecycle import CudaMemoryLeakError
    from main.train.model_build import learn_crash_handler

    run_dir = tmp_path / "models" / "fresh_leak"
    run_dir.mkdir(parents=True)
    session_start = time.time() - 60
    abort = MagicMock()
    abort.stand_down.return_value = True
    leak = CudaMemoryLeakError("[LearnerLifecycle] STOP — CUDA MEMORY LEAK: projected OOM in 12 updates")
    try:
        with learn_crash_handler(_Model(), str(run_dir), abort, sidecars=lambda _zip: None):
            raise leak
    except CudaMemoryLeakError as raised:
        assert raised is leak
    assert (run_dir / "latest.txt").read_text() == EXCEPTION_SAVE_ZIP + "\n"

    code, popen, events = _drive(run_dir, [int(TrainExitCode.FATAL_CUDA_LEAK), int(TrainExitCode.COMPLETE)],
                                 session_start=session_start,
                                 child_args=["--steps", "1000", "--run-dir", str(run_dir)])
    assert code == 0 and popen.call_count == 2, (code, popen.call_count, events)
    assert _model_arg(popen.call_args_list[1]) == str(run_dir / EXCEPTION_SAVE_ZIP), events
    assert any("CUDA memory leak STOP #1" in e and "RESTARTING" in e for e in events), events


def test_latest_txt_naming_a_committed_leak_save_still_resumes_it(tmp_path):
    """The exit-6 stop commits `final_model_exception.zip` and `latest.txt` names it: the launcher resumes it (the
    exclusion is the GLOB's only)."""
    run_dir = tmp_path / "run"
    _zip(str(run_dir / "checkpoints" / "checkpoint_100_steps.zip"), "periodic")
    _zip(str(run_dir / EXCEPTION_SAVE_ZIP), "leak-stop weights")
    (run_dir / "latest.txt").write_text(EXCEPTION_SAVE_ZIP + "\n")
    assert find_latest_checkpoint(run_dir=str(run_dir)) == str(run_dir / EXCEPTION_SAVE_ZIP)
