"""`model_build.learn_crash_handler`: ONE crash handler for `model.learn`, on a fresh run and on a resume.

The defect (found after `abb35095b`): `build_and_train` had two handlers. The resume path's saved through
`run_io.save_exception_checkpoint` and re-raised; the FRESH path's printed and exited with no save. So a fresh run
stopped by the leak guard (exit 6, the one stop in `exit_codes.RESUMABLE_CONTROLLED_STOPS`) before its first periodic
checkpoint left nothing for the launcher's leak restart, and a fresh run's crash left no forensic file. Measured on
the parent commit with the real trainer (`--debug`, CPU, `learn()` made to raise `CudaMemoryLeakError`): fresh, exit 6
and no zip, no `latest.txt`; resumed, exit 6 with `final_model_exception.zip` committed.

Each test fails on a revert of the part it names; `learn_crash_save_integration_test.py` drives the real process.
"""
from __future__ import annotations

import ast
import os
import types
import zipfile
from typing import List

import pytest

from main.exit_codes import EXCEPTION_SAVE_ZIP, TrainExitCode, exit_code_for
from main.launcher.checkpoint import find_latest_checkpoint, no_checkpoint_reason
from main.train import model_build
from main.train.model_build import learn_crash_handler
from utils.paths import src_path


class _Model:
    """A learner stub whose `save(path)` writes a real zip (SB3 appends `.zip` to a suffix-less name, nothing else)."""

    num_timesteps = 200

    def __init__(self, events: List[str]):
        self.events = events

    def save(self, path: str) -> None:
        self.events.append("save")
        with zipfile.ZipFile(path if os.path.splitext(path)[1] else path + ".zip", "w") as z:
            z.writestr("data", "crash weights")


class _Abort:
    """`DeferredAbort.stand_down`: True = this caller claimed the exit; False = the fallback already had."""

    def __init__(self, events: List[str], claims: bool = True):
        self.events, self.claims = events, claims

    def stand_down(self, who: str = "training complete") -> bool:
        self.events.append(f"stand_down:{who}")
        return self.claims


def _leak() -> BaseException:
    from agents.training.learner_lifecycle import CudaMemoryLeakError

    return CudaMemoryLeakError("[LearnerLifecycle] STOP — CUDA MEMORY LEAK: projected OOM in 12 updates")


def _fresh_run(tmp_path) -> str:
    """A FRESH run before its first periodic checkpoint: the run dir the trainer made at startup, nothing in it."""
    run = tmp_path / "models" / "fresh_run"
    run.mkdir(parents=True)
    return str(run)


def _sidecars(events: List[str]):
    """The handler's ``sidecars`` argument (in the trainer: `model_build.learner_sidecars`), recorded."""
    return lambda _zip_path: events.append("sidecars")


def _crash(run_dir: str, exc: BaseException, *, claims: bool = True) -> List[str]:
    events: List[str] = []
    with pytest.raises(type(exc)) as caught:
        with learn_crash_handler(_Model(events), run_dir, _Abort(events, claims), sidecars=_sidecars(events)):
            raise exc
    assert caught.value is exc, "the handler re-raises the SAME exception (the entry point maps its exit code)"
    return events


def test_a_fresh_runs_leak_stop_commits_its_save_and_the_launcher_resolves_it(tmp_path):
    """Exit 6 on a run with no checkpoint yet: the save is COMMITTED (`latest.txt` names it) and the launcher's
    restart resolution finds it. Fails if the handler stops saving (the pre-fix fresh path: nothing on disk)."""
    run_dir = _fresh_run(tmp_path)
    exc = _leak()
    assert exit_code_for(exc) == int(TrainExitCode.FATAL_CUDA_LEAK)
    assert _crash(run_dir, exc) == ["stand_down:exception", "save", "sidecars"], (
        "claim the exit FIRST, then the zip, then its sidecar (the periodic checkpoint's `.json`)")
    assert open(os.path.join(run_dir, "latest.txt")).read() == EXCEPTION_SAVE_ZIP + "\n"
    assert find_latest_checkpoint(run_dir=run_dir) == os.path.join(run_dir, EXCEPTION_SAVE_ZIP)


def test_a_fresh_runs_crash_writes_the_forensic_file_and_nothing_resumable(tmp_path):
    """Any other crash: the forensic zip is written, `latest.txt` is not, and the launcher refuses to restart with
    the line that names the file. Fails if the handler stops saving (no forensic file, no FORENSIC line)."""
    run_dir = _fresh_run(tmp_path)
    assert _crash(run_dir, RuntimeError("CUDA error: unspecified launch failure")) == [
        "stand_down:exception", "save", "sidecars"]
    assert zipfile.is_zipfile(os.path.join(run_dir, EXCEPTION_SAVE_ZIP))
    assert not os.path.exists(os.path.join(run_dir, "latest.txt")), "a forensic save never becomes the resume point"
    assert find_latest_checkpoint(run_dir=run_dir) is None
    assert "FORENSIC" in no_checkpoint_reason(run_dir)


def test_a_crash_on_an_untrusted_device_saves_nothing_and_still_re_raises(tmp_path):
    from agents.inference.service import OutputIntegrityError

    run_dir = _fresh_run(tmp_path)
    assert _crash(run_dir, OutputIntegrityError("T2 flush 7, slot 0: 3 of 256 rows are NOT a decision")) == [
        "stand_down:exception"]
    assert os.listdir(run_dir) == []


def test_a_handler_that_lost_the_exit_to_the_fallback_parks_and_never_saves(tmp_path, monkeypatch):
    """`stand_down` False: the deferred abort's fallback claimed the exit and is ending the process, so a save now
    could be the torn checkpoint. The handler parks (here: the park raises, so the test returns)."""

    class _Parked(BaseException):
        pass

    class _Event:
        def wait(self) -> None:
            raise _Parked()

    monkeypatch.setattr(model_build, "threading", types.SimpleNamespace(Event=_Event))
    events: List[str] = []
    run_dir = _fresh_run(tmp_path)
    with pytest.raises(_Parked):
        with learn_crash_handler(_Model(events), run_dir, _Abort(events, claims=False), sidecars=_sidecars(events)):
            raise RuntimeError("crash while the fallback is exiting")
    assert events == ["stand_down:exception"] and os.listdir(run_dir) == []


def test_a_learn_that_returns_touches_nothing(tmp_path):
    events: List[str] = []
    run_dir = _fresh_run(tmp_path)
    with learn_crash_handler(_Model(events), run_dir, _Abort(events), sidecars=_sidecars(events)):
        pass
    assert events == [] and os.listdir(run_dir) == []


# ------------------------------------------------------------------------------ the wiring, both paths

def _learn_calls_with_their_guard() -> List[str]:
    """For every `model.learn(...)` call in `build_and_train`: its NEAREST enclosing `try` / `with`, unparsed."""
    tree = ast.parse(src_path("main", "train", "model_build.py").read_text())
    fn = next(n for n in ast.walk(tree) if isinstance(n, ast.AsyncFunctionDef) and n.name == "build_and_train")
    guards: List[str] = []

    def visit(node: ast.AST, guard: str) -> None:
        for child in ast.iter_child_nodes(node):
            g = guard
            if isinstance(child, ast.Try):
                g = "try"
            elif isinstance(child, ast.With):
                g = "with " + ", ".join(ast.unparse(i.context_expr) for i in child.items)
            if (isinstance(child, ast.Call) and isinstance(child.func, ast.Attribute) and child.func.attr == "learn"
                    and ast.unparse(child.func.value) == "model"):
                guards.append(guard)
            visit(child, g)

    visit(fn, "none")
    return guards


def test_both_learn_calls_run_under_the_one_crash_handler():
    """FAILS ON REVERT of either site: the fresh path's own `try` / `except` (print, then exit with no save) reads
    `try` here. A `try` nested inside the handler would read `try` too: nothing may catch between the two."""
    assert _learn_calls_with_their_guard() == [
        "with learn_crash_handler(model, model_dir, _abort_fn, sidecars=_sidecars)"] * 2
    # ...and `_sidecars` is the live learner's writer at both sites (`final_model_sidecar_test.py` pins its binding)


class _Learner:
    """What `learner_sidecars` reads off the live learner: the optimizer's LR and ``n_epochs``."""

    num_timesteps, n_epochs, grad_accum_steps = 6146, 3, 4

    def __init__(self, lr: float):
        self.policy = types.SimpleNamespace(optimizer=types.SimpleNamespace(param_groups=[{"lr": lr}]))


def _two_phase(handoff_lr):
    from agents.training.adaptive_lr_callback import TwoPhaseLRCallback

    return TwoPhaseLRCallback(initial_lr=3e-4, total_steps=20_000, anneal_start_steps=2_048, anneal_min_lr=1e-6,
                              handoff_lr=handoff_lr, verbose=0)


def test_the_crash_saves_sidecar_reads_the_live_learner_and_the_two_phase_handoff(tmp_path, monkeypatch):
    """The wiring's sources, written through the real writer and read back with the reader a restart uses
    (`main.train.callbacks`: `read_checkpoint_metadata`). The handoff is read when the save RUNS: the Phase 1 -> 2
    crossing happens inside `learn()`, after the handler was entered. Fails if the handoff is not passed, or is
    captured when the writer is built."""
    from agents.model.snapshot import read_checkpoint_metadata
    from agents.training.adaptive_lr_callback import AdaptivePPOCallback
    from main.train import run_io

    monkeypatch.setattr(run_io, "_model_hparams", lambda m: {"grad_accum_steps": int(m.grad_accum_steps),
                                                             "num_timesteps": int(m.num_timesteps)})
    run_dir = _fresh_run(tmp_path)
    zip_path = os.path.join(run_dir, EXCEPTION_SAVE_ZIP)
    learner, lr_callback = _Learner(3.0e-4), _two_phase(None)
    write = model_build.learner_sidecars(learner, run_dir, lr_callback)        # built in Phase 1, before learn()
    lr_callback._handoff_lr = 3.0e-4                                              # the crossing, inside learn()
    learner.policy.optimizer.param_groups[0]["lr"] = 2.63e-4                      # the cosine has decayed since
    write(zip_path)
    meta = read_checkpoint_metadata(zip_path)
    assert (meta["handoff_lr"], meta["lr"], meta["n_epochs"], meta["grad_accum_steps"], meta["num_timesteps"]) == (
        3.0e-4, 2.63e-4, 3, 4, 6146)

    model_build.learner_sidecars(learner, run_dir, _two_phase(None))(zip_path)
    assert "handoff_lr" not in read_checkpoint_metadata(zip_path), "Phase 1: no handoff yet, so no key"
    model_build.learner_sidecars(learner, run_dir, AdaptivePPOCallback(initial_lr=3e-4))(zip_path)
    assert "handoff_lr" not in read_checkpoint_metadata(zip_path), "a pure-adaptive run has no handoff"


def test_model_build_exits_no_crash_itself():
    """The crash's exit code is the entry point's to map (`exit_codes.exit_code_for` in its fail-fast handlers): an
    exit from inside `model_build` for an arbitrary exception is the old fresh-path handler, which skipped the save."""
    text = src_path("main", "train", "model_build.py").read_text()
    assert "exit_code_for(e)" not in text
    assert text.count("save_exception_checkpoint(model, model_dir, e, sidecars=sidecars)") == 1, (
        "the one handler's one save")
