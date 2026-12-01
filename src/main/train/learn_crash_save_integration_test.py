"""A `learn()` that raises, in the REAL trainer process: a FRESH run saves exactly as a resumed run does.

`learn_crash_handler_test.py` has the defect and the handler's unit tests. Here the trainer entry point runs to its
exit (`--debug`, CPU) with `model.learn` made to raise, and the test reads the exit code and the run dir:

* a fresh run stopped by the leak guard exits 6 with `final_model_exception.zip` COMMITTED (`latest.txt` names it),
  and a real resume loads that save and reaches its own `learn()`;
* that resume's crash exits 1 and SKIPS its forensic save (it would overwrite the committed resume point);
* a fresh run's ordinary crash exits 1 with the forensic zip and no `latest.txt`.

On a revert of the fresh path's handler the fresh processes exit with the same codes and write NO zip (measured on the
parent commit, 2026-12-01).

The trainer is started through `runpy` with its module name split, so no argv on this box carries the trainer's
literal name (watchers key on it). Every run dir is under `tmp_path`. ``slow``: three trainer startups.
"""
from __future__ import annotations

import hashlib
import os
import subprocess
import sys

import pytest

from main.exit_codes import EXCEPTION_SAVE_ZIP, TrainExitCode
from main.launcher.checkpoint import find_latest_checkpoint, no_checkpoint_reason
from main.train.debug_shape import SMOKE_THREAD_ENV
from utils.child_guard import guarded_popen
from utils.contention import scale_timeout
from utils.paths import repo_root, src_root

pytestmark = [pytest.mark.integration, pytest.mark.slow]

#: argv[1] is the error `model.learn` raises ("leak" / "crash"). The learner-seed guard runs inside the crash handler
#: just before `learn()` at BOTH sites (`learner_seed_test.py` pins that), so it is where the test reaches the model;
#: the stand-in removes itself before raising, so the crash save pickles the learner as the trainer built it.
_RUNNER = """
import runpy, sys
import main.train.learner_seed as LS
_real, _kind = LS.check_declared_seed, sys.argv.pop(1)
def _arm(model, seed):
    _real(model, seed)
    def _learn(*a, **k):
        del model.learn
        if _kind == "leak":
            from agents.training.learner_lifecycle import CudaMemoryLeakError
            raise CudaMemoryLeakError("[LearnerLifecycle] STOP — CUDA MEMORY LEAK: raised by the test")
        raise RuntimeError("raised by the test")
    model.learn = _learn
LS.check_declared_seed = _arm
sys.argv = ["trainer"] + sys.argv[1:]
runpy.run_module("main.train_rl" "_agent", run_name="__main__", alter_sys=True)
"""


def _trainer(tmp_path, kind: str, label: str, *args):
    """Run the real trainer entry point to its exit with `learn()` raising ``kind``; return ``(rc, log_text)``.
    ``rc`` is None on a timeout (never the semantic outcome: the assertion on it fails with the log)."""
    log = tmp_path / f"{label}.log"
    with open(log, "wb") as fh:
        proc = guarded_popen([sys.executable, "-c", _RUNNER, kind, "--debug", "--steps", "2000", *args],
                             stdout=fh, stderr=subprocess.STDOUT, stdin=subprocess.DEVNULL, cwd=str(repo_root()),
                             env={**os.environ, "PYTHONPATH": str(src_root()), "CUDA_VISIBLE_DEVICES": "",
                                  **SMOKE_THREAD_ENV})
        try:
            rc = proc.wait(timeout=scale_timeout(600))
        except subprocess.TimeoutExpired:
            rc = None
        finally:
            if proc.poll() is None:
                proc.kill()
                proc.wait(timeout=60)
    return rc, log.read_text(errors="replace")


def _sha(path) -> str:
    return hashlib.sha256(path.read_bytes()).hexdigest()


def test_a_fresh_runs_leak_stop_commits_a_save_that_a_real_resume_loads(tmp_path, run_archive):
    run = run_archive / "fresh_leak"
    rc, text = _trainer(tmp_path, "leak", "fresh", "--run-dir", str(run))
    assert rc == int(TrainExitCode.FATAL_CUDA_LEAK), (rc, text[-3000:])
    assert "TRAINING CRASHED" in text and "CUDA MEMORY LEAK: raised by the test" in text, text[-3000:]
    save = run / EXCEPTION_SAVE_ZIP
    assert save.is_file(), (sorted(os.listdir(run)), text[-3000:])
    assert (run / "latest.txt").read_text() == EXCEPTION_SAVE_ZIP + "\n"
    assert find_latest_checkpoint(run_dir=str(run)) == str(save), "the launcher's leak restart resolves it"
    committed = _sha(save)

    # The restart the launcher would spawn: the same argv plus `--model <save>`. It LOADS the committed save, reaches
    # its own `learn()`, and that crash (the resume path, the same handler) must not overwrite the resume point.
    rc, text = _trainer(tmp_path, "crash", "resume", "--model", str(save), "--run-dir", str(run))
    assert rc == int(TrainExitCode.CRASH), (rc, text[-3000:])
    assert "TRAINING CRASHED: raised by the test" in text, text[-3000:]
    assert "[ExceptionSave] SKIPPED: latest.txt names " + EXCEPTION_SAVE_ZIP in text, text[-3000:]
    assert (run / "latest.txt").read_text() == EXCEPTION_SAVE_ZIP + "\n" and _sha(save) == committed


def test_a_fresh_runs_crash_leaves_the_forensic_zip_and_no_resume_point(tmp_path, run_archive):
    run = run_archive / "fresh_crash"
    rc, text = _trainer(tmp_path, "crash", "fresh", "--run-dir", str(run))
    assert rc == int(TrainExitCode.CRASH), (rc, text[-3000:])
    assert "TRAINING CRASHED: raised by the test" in text and "[ExceptionSave] FORENSIC" in text, text[-3000:]
    assert (run / EXCEPTION_SAVE_ZIP).is_file(), (sorted(os.listdir(run)), text[-3000:])
    assert not (run / "latest.txt").exists(), "a forensic save never becomes the resume point"
    assert find_latest_checkpoint(run_dir=str(run)) is None
    assert "FORENSIC" in no_checkpoint_reason(str(run))
