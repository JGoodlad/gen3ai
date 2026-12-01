"""A `learn()` that raises, in the REAL trainer process: a FRESH run saves exactly as a resumed run does.

`learn_crash_handler_test.py` has the defect and the handler's unit tests. Here the trainer entry point runs to its
exit (`--debug`, CPU) with `model.learn` made to raise, and the test reads the exit code and the run dir:

* a fresh run stopped by the leak guard exits 6 with `final_model_exception.zip` COMMITTED (`latest.txt` names it),
  and a real resume loads that save and reaches its own `learn()`;
* that resume's crash exits 1 and SKIPS its forensic save (it would overwrite the committed resume point);
* a fresh run's ordinary crash exits 1 with the forensic zip and no `latest.txt`;
* a leak stop in the COSINE phase of a two-phase-LR, adaptive-batch run commits its save WITH the periodic
  checkpoint's sidecar, and the restart from it continues the same cosine and the controller's K;
* a run that RESTARTED and then reached its target commits `final_model.zip` with that sidecar too, and a `--steps`
  extension from the final continues the cosine from the run's handoff LR at the controller's K.

On a revert of the fresh path's handler the fresh processes exit with the same codes and write NO zip (measured on the
parent commit, 2026-12-01). On a revert of the sidecar the last test's restart prints "No persisted handoff_lr on
resume; using optimizer LR ... as cosine start" and "ON (total): K=2" (measured on `807538d73`, 2026-12-01). On a
revert of the resume path's final save the last test's final has no `.json` and its extension prints the same two
lines, the cosine start then 1.00e-06 (measured on `475799a5a`, 2026-12-01; `final_model_sidecar_test.py`).

The trainer is started through `runpy` with its module name split, so no argv on this box carries the trainer's
literal name (watchers key on it). Every run dir is under `tmp_path`. ``slow``: eight trainer startups.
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

#: argv[1] is the error and where it is raised. "leak" / "crash": `model.learn` itself raises. "leak_after_update":
#: the REAL `learn()` runs one rollout and one update, the test moves K to 4 (the adaptive-batch controller's own
#: write, `model.grad_accum_steps`; the controller has no reading that early), and the leak guard's stop is raised
#: where the guard raises it, at the update's end. "crash_at_rollout": the real `learn()` starts (its callbacks'
#: training-start lines print) and the first rollout raises. "run": nothing raises, the trainer runs to its target.
#: The learner-seed guard runs inside the crash handler
#: just before `learn()` at BOTH sites (`learner_seed_test.py` pins that), so it is where the test reaches the model;
#: every stand-in removes itself before raising, so the crash save pickles the learner as the trainer built it.
_RUNNER = """
import runpy, sys
import main.train.learner_seed as LS
_real, _kind = LS.check_declared_seed, sys.argv.pop(1)
def _leak():
    from agents.training.learner_lifecycle import CudaMemoryLeakError
    return CudaMemoryLeakError("[LearnerLifecycle] STOP — CUDA MEMORY LEAK: raised by the test")
def _arm(model, seed):
    _real(model, seed)
    def _learn(*a, **k):
        del model.learn
        raise _leak() if _kind == "leak" else RuntimeError("raised by the test")
    _train = model.train
    def _train_then_leak(*a, **k):
        _train(*a, **k)
        del model.train
        model.grad_accum_steps = 4
        raise _leak()
    def _rollout(*a, **k):
        del model.collect_rollouts
        raise RuntimeError("raised by the test")
    if _kind == "leak_after_update":
        model.train = _train_then_leak
    elif _kind == "crash_at_rollout":
        model.collect_rollouts = _rollout
    elif _kind != "run":
        model.learn = _learn
LS.check_declared_seed = _arm
sys.argv = ["trainer"] + sys.argv[1:]
runpy.run_module("main.train_rl" "_agent", run_name="__main__", alter_sys=True)
"""


def _trainer(tmp_path, kind: str, label: str, *args):
    """Run the real trainer entry point to its exit with `learn()` raising ``kind``; return ``(rc, log_text)``.
    ``rc`` is None on a timeout (never the semantic outcome: the assertion on it fails with the log)."""
    log = tmp_path / f"{label}.log"
    steps = [] if "--steps" in args else ["--steps", "2000"]
    with open(log, "wb") as fh:
        proc = guarded_popen([sys.executable, "-c", _RUNNER, kind, "--debug", *steps, *args],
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


#: A two-phase-LR, adaptive-batch run whose cosine starts at step 1: the first rollout's end (step >= 2,048) is the
#: Phase 1 -> 2 crossing, with the handoff the Phase-1 LR EMA, which no Phase-1 rollout has moved off ``--lr``. By
#: the leak stop the cosine is half-way down (about 1.4e-04 of 3.00e-04), so the two cosine starts print apart.
_COSINE_RUN = ("--steps", "4000", "--lr", "3e-4", "--anneal-lr-start-steps", "1", "--anneal-min-lr", "1e-6",
               "--adaptive-batch", "total", "--grad-accum-steps", "2")


def test_a_leak_stop_in_the_cosine_phase_restarts_on_the_same_cosine_and_the_controllers_K(tmp_path, run_archive):
    """The two consequences of a committed exit-6 save with no sidecar, in the real trainer. FAILS ON REVERT: the
    save has no `.json`, and the restart takes the optimizer's decayed LR as the cosine start and K from the argv."""
    from agents.model.snapshot import read_checkpoint_metadata

    run = run_archive / "cosine_leak"
    rc, text = _trainer(tmp_path, "leak_after_update", "fresh", *_COSINE_RUN, "--run-dir", str(run))
    assert rc == int(TrainExitCode.FATAL_CUDA_LEAK), (rc, text[-3000:])
    assert "handoff_lr = 3.00e-04 (lr_ema)" in text, text[-3000:]
    save = run / EXCEPTION_SAVE_ZIP
    assert (run / "latest.txt").read_text() == EXCEPTION_SAVE_ZIP + "\n", text[-3000:]
    meta = read_checkpoint_metadata(str(save))
    assert meta, "the committed exit-6 save has no sidecar"
    assert (meta["handoff_lr"], meta["grad_accum_steps"]) == (3e-4, 4), meta
    assert meta["num_timesteps"] >= 2048 and meta["lr"] < 2.0e-4, (meta["num_timesteps"], meta["lr"])

    # The launcher's restart: the same argv plus `--model <save>`. It stops at its first rollout.
    rc, text = _trainer(tmp_path, "crash_at_rollout", "resume", *_COSINE_RUN, "--model", str(save),
                        "--run-dir", str(run))
    assert rc == int(TrainExitCode.CRASH), (rc, text[-3000:])
    assert "No persisted handoff_lr on resume" not in text, text[-3000:]
    assert "(Phase 2 cosine, handoff=3.00e-04" in text, text[-3000:]
    assert "[AdaptiveBatch] Resumed K=4 from the checkpoint sidecar" in text, text[-3000:]


#: The same lever set with the cosine starting INSIDE the resumed process: a fresh process's first rollout ends at
#: step 2,048 (Phase 1), the resume's first at 4,096 (the Phase 1 -> 2 crossing, handoff 3.00e-04), and the run ends
#: at the first rollout end past 6,000, where the cosine is at its floor.
_LATE_COSINE = ("--lr", "3e-4", "--anneal-lr-start-steps", "3000", "--anneal-min-lr", "1e-6",
                "--adaptive-batch", "total", "--grad-accum-steps", "2")


def test_a_restarted_runs_final_model_carries_the_sidecar_and_its_extension_keeps_the_cosine_and_K(tmp_path,
                                                                                                    run_archive):
    """The final save of the RESUME path, in the real trainer: the state every long run ends in (the launcher restarts
    the child every six hours). FAILS ON REVERT (the resume path's final committed with the run-level snapshot only):
    `final_model.zip` has no `.json`, and the extension takes the optimizer's LR (the finished cosine's floor) as the
    cosine start and K from the argv."""
    import json

    from agents.model.snapshot import read_checkpoint_metadata

    run = run_archive / "restarted"
    rc, text = _trainer(tmp_path, "leak_after_update", "fresh", "--steps", "6000", *_LATE_COSINE,
                        "--run-dir", str(run))
    assert rc == int(TrainExitCode.FATAL_CUDA_LEAK), (rc, text[-3000:])
    save = run / EXCEPTION_SAVE_ZIP
    assert "handoff_lr" not in read_checkpoint_metadata(str(save)), "the fresh process stopped in Phase 1"

    # The launcher's restart, run to the target: the process that writes `final_model.zip` is a RESUMED one.
    rc, text = _trainer(tmp_path, "run", "resume", "--steps", "6000", *_LATE_COSINE, "--model", str(save),
                        "--run-dir", str(run))
    assert rc == int(TrainExitCode.COMPLETE), (rc, text[-3000:])
    assert "handoff_lr = 3.00e-04 (lr_ema)" in text and "Training complete." in text, text[-3000:]
    final = run / "final_model.zip"
    assert (run / "latest.txt").read_text() == "final_model.zip\n", text[-3000:]
    meta = read_checkpoint_metadata(str(final))
    assert meta, "the resumed run's final_model.zip has no sidecar"
    assert (meta["handoff_lr"], meta["grad_accum_steps"]) == (3e-4, 4), meta
    assert meta["num_timesteps"] >= 6000 and meta["lr"] < 1.0e-4, (meta["num_timesteps"], meta["lr"])
    history = json.loads((run / "metadata.json").read_text())["snapshot_history"]
    assert history["final_model.zip"] == meta

    # A `--steps` extension from the final (a fork reads the same file the same way). It stops at its first rollout.
    rc, text = _trainer(tmp_path, "crash_at_rollout", "extend", "--steps", "10000", *_LATE_COSINE,
                        "--model", str(final), "--run-dir", str(run))
    assert rc == int(TrainExitCode.CRASH), (rc, text[-3000:])
    assert "No persisted handoff_lr on resume" not in text, text[-3000:]
    assert "(Phase 2 cosine, handoff=3.00e-04" in text, text[-3000:]
    assert "[AdaptiveBatch] Resumed K=4 from the checkpoint sidecar" in text, text[-3000:]
