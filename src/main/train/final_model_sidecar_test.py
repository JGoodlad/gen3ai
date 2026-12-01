"""Every zip `latest.txt` may name has its sidecar, from ONE writer (`run_io.checkpoint_sidecars`).

The defect (found after `475799a5a`): `build_and_train` had two final saves. The fresh path's committed
`final_model.zip` with `record_checkpoint`'s `.json`; the RESUME path's committed it with the run-level snapshot only.
A run that had restarted at least once (every long run: the launcher restarts the child every six hours) therefore
ended on a `latest.txt` target with NO `final_model.json`, and a finished run that was extended kept the fresh
process's stale one. `main.train.callbacks` reads `handoff_lr` and `grad_accum_steps` from the sidecar of the
checkpoint it resumes, so a fork or a `--steps` extension from that final read neither.

Measured on `475799a5a` with the real trainer (`--debug`, CPU; `--anneal-lr-start-steps 3000`, `--adaptive-batch
total`, `--grad-accum-steps 2`; a fresh process stopped after its first update, its resume run to `--steps 6000` with
K moved to 4): `final_model.zip` and no `final_model.json`. The extension to `--steps 10000` from that final printed
"No persisted handoff_lr on resume; using optimizer LR 1.00e-06 as cosine start", so it trained at 1.00e-06 flat (the
finished cosine's floor), and "ON (total): K=2"; the extension from the periodic checkpoint beside it (step 6,144)
printed "handoff=3.00e-04", LR 1.74e-04 and "Resumed K=4 from the checkpoint sidecar".

The best model is the same writer's too (found after `413ca1249`): `best_model/best_model.json` came from a reduced
writer in `eval_collect` (the LR, the epochs and the eval block), so a fork from the best model read no handoff LR and
no K. Measured on `413ca1249` with the real trainer (the same levers, the cosine from step 1, the best model frozen at
step 4,000): the fork printed "No persisted handoff_lr on resume; using optimizer LR 2.63e-04 as cosine start" and
"ON (total): K=2", where the fork from the periodic checkpoint beside it (step 4,096) printed "handoff=3.00e-04" and
"Resumed K=4 from the checkpoint sidecar".

Each test fails on a revert of the part it names; `learn_crash_save_integration_test.py` and
`fork_sidecar_integration_test.py` drive the real process.
"""
from __future__ import annotations

import ast
import json
import os
import threading
import types
import zipfile
from collections import Counter
from typing import Dict, List, Tuple
from unittest.mock import MagicMock

import pytest

from agents.model.snapshot import read_checkpoint_metadata
from main.train import lifecycle, model_build, run_io
from main.train.run_io import _TrackingCheckpointCallback
from utils.paths import src_root

#: The learner every site below saves: in its cosine phase (handoff 3.00e-04, the optimizer decayed to 2.63e-04),
#: the adaptive-batch controller's K at 4 where the argv says 2.
HANDOFF, LR, EPOCHS, K, STEP = 3.0e-4, 2.63e-4, 3, 4, 900
WANT = {"handoff_lr": HANDOFF, "lr": LR, "n_epochs": EPOCHS, "grad_accum_steps": K, "num_timesteps": STEP}


class _Learner:
    """A learner stub: `save(path)` writes a real zip (SB3 appends `.zip` to a suffix-less name, nothing else), and
    it carries what the writer's sources read (the optimizer's LR, `n_epochs`, K, the step)."""

    def __init__(self, marker: str = "weights"):
        self.marker = marker
        self.num_timesteps, self.n_epochs, self.grad_accum_steps = STEP, EPOCHS, K
        self.policy = types.SimpleNamespace(optimizer=types.SimpleNamespace(param_groups=[{"lr": LR}]))

    def dump_logs(self) -> None:
        pass

    def save(self, path: str) -> None:
        with zipfile.ZipFile(path if os.path.splitext(path)[1] else path + ".zip", "w") as z:
            z.writestr("data", self.marker)


def _two_phase(handoff_lr):
    from agents.training.adaptive_lr_callback import TwoPhaseLRCallback

    return TwoPhaseLRCallback(initial_lr=3e-4, total_steps=20_000, anneal_start_steps=2_048, anneal_min_lr=1e-6,
                              handoff_lr=handoff_lr, verbose=0)


@pytest.fixture
def stubbed(monkeypatch) -> List[str]:
    """The stub learner's hparam block (the keys read here, off the model like the real `_model_hparams`) and the
    run-level snapshot recorded instead of written (it needs a real `ModelVersion`). `record_checkpoint` is REAL."""
    snapshots: List[str] = []
    live = lambda m: {"grad_accum_steps": int(m.grad_accum_steps), "num_timesteps": int(m.num_timesteps)}  # noqa: E731
    for module in (run_io, lifecycle, model_build):
        monkeypatch.setattr(module, "_model_hparams", live)
    for module in (lifecycle, model_build):
        monkeypatch.setattr(module, "save_model_snapshot", lambda directory, *a, **k: snapshots.append(directory))
    return snapshots


def _run_dir(tmp_path) -> str:
    run = tmp_path / "models" / "rb_run"
    run.mkdir(parents=True)
    return str(run)


def _final(model, run_dir: str, lr_callback=None) -> str:
    return model_build.commit_final_model(
        model, run_dir, None, sidecars=model_build.learner_sidecars(model, run_dir, lr_callback or _two_phase(HANDOFF)),
        cli_args={}, reward_composition=None, lineage=None)


def _picked(meta: dict) -> dict:
    return {k: meta.get(k) for k in WANT}


# ------------------------------------------------------------------------------ the final save, both paths' one

def test_the_final_save_commits_final_model_with_the_sidecar_an_extension_reads(tmp_path, stubbed):
    """FAILS ON REVERT of the resume path's old save (the zip with the run-level snapshot only): the read a fork or
    an extension does (`main.train.callbacks`: `read_checkpoint_metadata(--model)`) returns {}."""
    run_dir = _run_dir(tmp_path)
    final = _final(_Learner(), run_dir)
    assert final == os.path.join(run_dir, "final_model.zip") and zipfile.is_zipfile(final)
    assert open(os.path.join(run_dir, "latest.txt")).read() == "final_model.zip\n"
    meta = read_checkpoint_metadata(final)
    assert meta, "final_model.zip has no sidecar: an extension reads no handoff_lr and no grad_accum_steps"
    assert _picked(meta) == WANT
    history = json.load(open(os.path.join(run_dir, "metadata.json")))["snapshot_history"]
    assert history["final_model.zip"] == meta, "the run-level entry is the sidecar's twin, as a periodic's"
    assert stubbed == [run_dir], "the run-level snapshot, once (no best_model/ in this run)"


def test_an_extended_runs_final_replaces_the_earlier_finals_sidecar(tmp_path, stubbed):
    """A finished run extended with `--steps`: the fresh process's `final_model.json` (step 100, Phase 1, K=2) sits
    beside the name the RESUMED process's final save overwrites. FAILS ON REVERT: the `.json` still describes the
    first final, so the next extension reads K=2 and no handoff for weights saved at K=4 in the cosine."""
    run_dir = _run_dir(tmp_path)
    first = _Learner("first final")
    first.num_timesteps, first.grad_accum_steps = 100, 2
    final = _final(first, run_dir, _two_phase(None))
    assert "handoff_lr" not in read_checkpoint_metadata(final) and read_checkpoint_metadata(final)["num_timesteps"] == 100
    assert _final(_Learner("extended final"), run_dir) == final
    with zipfile.ZipFile(final) as z:
        assert z.read("data") == b"extended final"
    assert _picked(read_checkpoint_metadata(final)) == WANT


def test_the_final_save_runs_zip_then_run_snapshot_then_sidecar_then_pointer_and_snapshots_best_model(tmp_path,
                                                                                                      monkeypatch):
    order: List[str] = []
    run_dir = _run_dir(tmp_path)
    os.mkdir(os.path.join(run_dir, "best_model"))
    final_zip = os.path.join(run_dir, "final_model.zip")
    monkeypatch.setattr(model_build, "_model_hparams", lambda m: {})
    carried: List[tuple] = []

    def snapshot(directory, version, **k):
        order.append(f"snapshot:{os.path.relpath(directory, run_dir)}:{zipfile.is_zipfile(final_zip)}")
        carried.append((version, k["cli_args"], k["reward_composition"], k["lineage"]))

    monkeypatch.setattr(model_build, "save_model_snapshot", snapshot)
    real_pointer = run_io._write_latest_txt
    monkeypatch.setattr(run_io, "_write_latest_txt", lambda d, n: (order.append(f"pointer:{n}"), real_pointer(d, n)))
    model_build.commit_final_model(_Learner(), run_dir, "version", sidecars=lambda z: order.append("sidecars"),
                                   cli_args={"steps": 6000}, reward_composition={"win": 1},
                                   lineage={"role": "fresh"})
    assert order == ["snapshot:.:True", "sidecars", "pointer:final_model.zip", "snapshot:best_model:True"]
    # both snapshots carry the run's provenance (the lineage block is written once and must reach every save)
    assert carried == [("version", {"steps": 6000}, {"win": 1}, {"role": "fresh"})] * 2

    order.clear()
    second = _run_dir(tmp_path / "second")
    with pytest.raises(RuntimeError, match="sidecar failed"):
        model_build.commit_final_model(_Learner(), second, None, cli_args={}, reward_composition=None, lineage=None,
                                       sidecars=MagicMock(side_effect=RuntimeError("sidecar failed")))
    assert not os.path.exists(os.path.join(second, "latest.txt")), "the pointer moved to a final with no sidecar"


def _build_and_train() -> ast.AsyncFunctionDef:
    tree = ast.parse((src_root() / "main" / "train" / "model_build.py").read_text())
    return next(n for n in ast.walk(tree) if isinstance(n, ast.AsyncFunctionDef) and n.name == "build_and_train")


def test_both_paths_end_in_the_one_final_save_with_the_live_learners_writer():
    """FAILS ON REVERT of either site: a path that commits `final_model` itself reads as a `commit_checkpoint` call
    in `build_and_train`; a path that builds its own sidecar step reads as a different `sidecars=`."""
    calls = [n for n in ast.walk(_build_and_train()) if isinstance(n, ast.Call)]
    named = Counter(ast.unparse(c.func) for c in calls)
    assert named["commit_final_model"] == 2, "the resume path's and the fresh path's"
    assert named["commit_checkpoint"] == 0 and named["record_checkpoint"] == 0, "a final save outside the one function"
    finals = [c for c in calls if ast.unparse(c.func) == "commit_final_model"]
    assert [ast.unparse(k.value) for c in finals for k in c.keywords if k.arg == "sidecars"] == ["_sidecars"] * 2
    bound = [ast.unparse(n.value) for n in ast.walk(_build_and_train())
             if isinstance(n, ast.Assign) and [ast.unparse(t) for t in n.targets] == ["_sidecars"]]
    assert bound == ["learner_sidecars(model, model_dir, lr_callback)"] * 2, "one binding per path, the crash save's too"


# ------------------------------------------------------------------------------ every latest.txt target, one writer

def _save_periodic(model, run_dir: str) -> None:
    cb = _TrackingCheckpointCallback(interval_env_steps=100, save_path=os.path.join(run_dir, "checkpoints"))
    step, model.num_timesteps = model.num_timesteps, 0
    cb.model = model
    cb._init_callback()
    cb._on_training_start()
    # the wiring of `main.train.callbacks`
    cb._current_lr_fn = lambda: cb.model.policy.optimizer.param_groups[0]["lr"]
    cb._current_epochs_fn = lambda: cb.model.n_epochs
    cb._handoff_lr_fn = lambda: HANDOFF
    model.num_timesteps = step
    cb._on_step()


def _handlers(model, run_dir: str):
    # the wiring of `model_build.build_and_train`
    return lifecycle._setup_signal_handlers(
        model, run_dir, threading.Event(), None, lambda: model.policy.optimizer.param_groups[0]["lr"],
        lambda: model.n_epochs, handoff_lr_fn=lambda: HANDOFF, exit_fn=lambda code: None, start_watchdog=False)


def _save_forced(model, run_dir: str) -> None:
    ab = _handlers(model, run_dir)
    try:
        ab.request_checkpoint("SIGUSR1 received")
        ab.safe_point("test")
    finally:
        ab.close()


def _save_interrupted(model, run_dir: str) -> None:
    ab = _handlers(model, run_dir)
    try:
        ab.abort("SIGTERM received")
    finally:
        ab.close()


def _save_leak_stop(model, run_dir: str) -> None:
    from agents.training.learner_lifecycle import CudaMemoryLeakError

    run_io.save_exception_checkpoint(model, run_dir, CudaMemoryLeakError("CUDA MEMORY LEAK: raised by the test"),
                                     sidecars=model_build.learner_sidecars(model, run_dir, _two_phase(HANDOFF)))


def _save_final(model, run_dir: str) -> None:
    _final(model, run_dir)


#: Every save that moves `latest.txt`: ``(module, function)`` of its `commit_checkpoint` call -> how the test runs it
#: and the target it names. `test_this_is_every_commit_site_and_each_passes_a_sidecar_step` holds the list to the
#: source.
_SITES: Dict[Tuple[str, str], Tuple] = {
    ("main/train/run_io.py", "_TrackingCheckpointCallback._on_step"): (
        _save_periodic, "checkpoints/checkpoint_900_steps.zip"),
    ("main/train/lifecycle.py", "_setup_signal_handlers._forced_checkpoint"): (
        _save_forced, "checkpoints/checkpoint_forced_0000000900_"),
    ("main/train/lifecycle.py", "_setup_signal_handlers._commit_abort"): (
        _save_interrupted, "final_model_interrupted.zip"),
    ("main/train/run_io.py", "save_exception_checkpoint"): (_save_leak_stop, "final_model_exception.zip"),
    ("main/train/model_build.py", "commit_final_model"): (_save_final, "final_model.zip"),
}


@pytest.mark.parametrize("site", sorted(_SITES), ids=lambda s: s[1])
def test_every_zip_latest_txt_names_has_the_sidecar_a_restart_reads(tmp_path, stubbed, site):
    """Each save site, through its own entry point with the REAL `record_checkpoint`, then the restart's read of what
    `latest.txt` names. FAILS ON REVERT of any site's sidecar step (no `.json`), and if a site reads another source
    than the live learner's (a different LR, K, step or handoff)."""
    save, target = _SITES[site]
    run_dir = _run_dir(tmp_path)
    save(_Learner(), run_dir)
    name = open(os.path.join(run_dir, "latest.txt")).read().strip()
    assert name.startswith(target), name
    path = os.path.join(run_dir, name)
    assert zipfile.is_zipfile(path)
    meta = read_checkpoint_metadata(path)
    assert meta, f"latest.txt names {name}, which has no sidecar"
    assert _picked(meta) == WANT
    history = json.load(open(os.path.join(run_dir, "metadata.json")))["snapshot_history"]
    assert history[os.path.basename(name)] == meta


def _uses(name: str) -> List[Tuple[str, str, ast.AST]]:
    """Every CALL of ``name`` and every other read of it as a value (``pointer=name``), in the non-test source under
    ``src/``: ``(file, enclosing class / function path, node)``. A file is parsed only when it holds the name."""
    found: List[Tuple[str, str, ast.AST]] = []

    def visit(node: ast.AST, rel: str, scope: str) -> None:
        for child in ast.iter_child_nodes(node):
            inner = scope
            if isinstance(child, (ast.FunctionDef, ast.AsyncFunctionDef, ast.ClassDef)):
                inner = f"{scope}.{child.name}" if scope else child.name
            called = isinstance(child, ast.Call) and ast.unparse(child.func).split(".")[-1] == name
            read = (isinstance(child, ast.Name) and child.id == name
                    and not (isinstance(node, ast.Call) and node.func is child))
            if called or read:
                found.append((rel, scope, child))
            visit(child, rel, inner)

    for path in sorted(src_root().rglob("*.py")):
        if path.name.endswith("_test.py") or path.name == "conftest.py":
            continue
        text = path.read_text(encoding="utf-8", errors="replace")
        if name in text:
            visit(ast.parse(text), path.relative_to(src_root()).as_posix(), "")
    return found


def _census(name: str) -> Dict[Tuple[str, str], int]:
    return dict(Counter((rel, scope) for rel, scope, _node in _uses(name)))


def test_this_is_every_commit_site_and_each_passes_a_sidecar_step():
    """`_SITES` is the whole list: a new `commit_checkpoint` call anywhere under ``src/`` fails here until the
    parametrized test above runs it. (`save_exception_checkpoint` calls it twice: the committed and the forensic.)
    And `latest.txt` moves nowhere else: its writer is read only by the protocol and as the protocol's ``pointer``."""
    assert _census("commit_checkpoint") == {**{site: 1 for site in _SITES},
                                            ("main/train/run_io.py", "save_exception_checkpoint"): 2}
    calls = [node for _rel, _scope, node in _uses("commit_checkpoint")]
    assert all(isinstance(c, ast.Call) and "sidecars" in [k.arg for k in c.keywords] for c in calls)
    assert _census("_write_latest_txt") == {
        ("main/train/run_io.py", "commit_checkpoint"): 1,
        ("main/train/lifecycle.py", "_setup_signal_handlers._forced_checkpoint"): 1,
        ("main/train/lifecycle.py", "_setup_signal_handlers._commit_abort"): 1}


# ------------------------------------------------------------------------------ the best model: the same writer

def _best_model_writer(model, run_dir: str):
    """`main.train.callbacks`' wiring: the eval callback's ``best_model_sidecars`` is the CHECKPOINTER's own method,
    on the sources the periodic checkpoint reads."""
    cb = _TrackingCheckpointCallback(interval_env_steps=100, save_path=os.path.join(run_dir, "checkpoints"))
    cb.model = model
    cb._current_lr_fn = lambda: cb.model.policy.optimizer.param_groups[0]["lr"]
    cb._current_epochs_fn = lambda: cb.model.n_epochs
    cb._handoff_lr_fn = lambda: HANDOFF
    return cb.record_best_model_sidecar


def _eval_callback(kind: str, run_dir: str, sidecars):
    from agents.training.eval_callback import PerOpponentEvalCallback
    from agents.training.selfplay_callback import SelfPlayCallback

    best = os.path.join(run_dir, "best_model")
    if kind == "bots":
        return PerOpponentEvalCallback(model_dir=run_dir, best_model_save_path=best, best_model_sidecars=sidecars)
    return SelfPlayCallback(pool=MagicMock(), model_dir=run_dir, best_model_save_path=best,
                            best_model_sidecars=sidecars)


@pytest.mark.parametrize("kind", ["bots", "selfplay"])
def test_the_best_models_sidecar_is_the_checkpoint_writers_and_keeps_its_eval_block(tmp_path, stubbed, kind):
    """Both eval callbacks' best-model save, with the REAL `record_checkpoint`, read back with the fork's reader.
    FAILS ON REVERT to the reduced writer: `best_model.json` holds no handoff LR, no K and no step, so the fork's
    read of K refuses (before the reader refused: it fell back to the typed K and the optimizer's decayed LR)."""
    from agents.model.snapshot import record_eval_results
    from main.train.resume_sidecar import read_resume_sidecar

    run_dir = _run_dir(tmp_path)
    record_eval_results(run_dir, step=STEP, metrics={"elo": 1888.0, "win_rate_vs_bots": 0.8})
    model = _Learner("the eval step's frozen weights")
    snapshot = os.path.join(run_dir, ".eval_runs", f"step_{STEP}", "snapshot.zip")
    os.makedirs(os.path.dirname(snapshot))
    model.save(snapshot)
    cb = _eval_callback(kind, run_dir, _best_model_writer(model, run_dir))
    cb.model = model
    cb._maybe_save_best(STEP, {"snapshot": snapshot}, {"heuristic": 0.9} if kind == "bots" else 0.9)

    best = os.path.join(run_dir, "best_model", "best_model.zip")
    with zipfile.ZipFile(best) as z:
        assert z.read("data") == b"the eval step's frozen weights"
    sidecar = read_resume_sidecar(best)
    assert sidecar.fields is not None and _picked(sidecar.fields) == WANT
    assert (sidecar.handoff_lr(), sidecar.grad_accum_steps()) == (HANDOFF, K)
    assert sidecar.fields["latest_eval"]["elo"] == 1888.0, "the eval block a stable-opponent consumer reads"
    # a second name for an eval step's weights, not a node of the run's dose record (`main.dose`, `rules_n4_screen`)
    assert "best_model.zip" not in json.load(open(os.path.join(run_dir, "metadata.json"))).get("snapshot_history", {})


def test_the_trainer_hands_both_eval_callbacks_the_checkpointers_writer():
    """FAILS ON REVERT of the wiring: an eval callback built without it stores the best model with no sidecar."""
    tree = ast.parse((src_root() / "main" / "train" / "callbacks.py").read_text())
    built = {ast.unparse(c.func): {k.arg: ast.unparse(k.value) for k in c.keywords}
             for c in ast.walk(tree) if isinstance(c, ast.Call)
             and ast.unparse(c.func) in ("SelfPlayCallback", "PerOpponentEvalCallback")}
    assert sorted(built) == ["PerOpponentEvalCallback", "SelfPlayCallback"]
    for name, keywords in built.items():
        assert keywords.get("best_model_sidecars") == "checkpoint_callback.record_best_model_sidecar", name


def test_no_site_but_record_checkpoint_writes_a_checkpoint_sidecar():
    """FAILS ON REVERT of the reduced best-model writer (`eval_collect.write_best_model_sidecar` called
    `write_checkpoint_metadata` itself, with no hparam block and no handoff LR)."""
    assert _census("write_checkpoint_metadata") == {("agents/model/snapshot.py", "record_checkpoint"): 1}
    assert _census("save_best_model") == {
        ("agents/training/eval_callback.py", "PerOpponentEvalCallback._maybe_save_best"): 1,
        ("agents/training/selfplay_callback.py", "SelfPlayCallback._maybe_save_best"): 1}


def test_no_site_but_the_one_writer_calls_record_checkpoint():
    """FAILS ON REVERT of the fold: the interrupted save, the forced checkpoint and the fresh final each built their
    own `record_checkpoint(...)` call (three more rows here), and the resume path's final had none to forget."""
    assert _census("record_checkpoint") == {("main/train/run_io.py", "checkpoint_sidecars._write"): 1}
