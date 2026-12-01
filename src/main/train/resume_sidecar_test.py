"""A `--model` launch reads the sidecar beside the zip it LOADS, and refuses when that sidecar cannot supply a field.

Two defects, both measured on `413ca1249` with the real trainer (`--debug`, CPU; `--lr 3e-4 --anneal-lr-start-steps 1
--anneal-min-lr 1e-6 --adaptive-batch total --grad-accum-steps 2`, K moved to 4 after the first update; a 9,000-step
parent with one eval at step 4,000 and a checkpoint every 2,048 steps):

* **The read used `--model` as typed.** `--model <run dir>` loads the run's `final_model.zip`, but the read looked
  for `<run dir>.json`: the fork printed "No persisted handoff_lr on resume; using optimizer LR 1.00e-06 as cosine
  start" (the finished cosine's floor, so it trained flat at 1.00e-06) and "ON (total): K=2". The same fork named by
  the zip printed "handoff=3.00e-04" (LR 5.05e-05) and "Resumed K=4 from the checkpoint sidecar".
* **A zip with no sidecar fell back silently.** The fork from a pool snapshot (`snapshots/snapshot_4000.zip`) and the
  fork from `best_model/best_model.zip` (a reduced sidecar) printed "using optimizer LR 2.63e-04 as cosine start"
  (LR 1.98e-04) and K=2, where the fork from the periodic checkpoint at step 4,096 kept 3.00e-04 (LR 2.22e-04) and
  K=4.

`fork_sidecar_integration_test.py` drives the real process; `final_model_sidecar_test.py` holds the best model's
writer. Each test here fails on a revert of the part it names.
"""
from __future__ import annotations

import ast
import json
import os
import zipfile

import pytest

from main.exit_codes import TrainExitCode, exit_code_for
from main.train import resume_sidecar as RS
from main.train.checkpoint_state import CheckpointNotFoundError
from main.train.final_model_sidecar_test import _census
from utils.paths import src_root

#: The checkpoint writer's sidecar of a save in the cosine phase, the keys read here.
FULL = {"lr": 2.63e-4, "n_epochs": 5, "handoff_lr": 3.0e-4, "grad_accum_steps": 4, "num_timesteps": 4096}
#: `best_model.json` as the reduced writer wrote it until 2026-12-01 (on disk under every run's `best_model/`).
REDUCED = {"lr": 2.63e-4, "current_lr": 2.63e-4, "n_epochs": 5, "current_epochs": 5, "git_hash": "0" * 40,
           "latest_eval": {"elo": 1500.0}, "pin_history": []}


def _zip(path, step: int = 4096) -> str:
    os.makedirs(os.path.dirname(path), exist_ok=True)
    with zipfile.ZipFile(path, "w") as z:
        z.writestr("data", json.dumps({"num_timesteps": step}))
    return str(path)


def _sidecar(zip_path: str, fields: dict) -> None:
    with open(zip_path[:-4] + ".json", "w") as fh:
        json.dump(fields, fh)


# ------------------------------------------------------------------------------ the read: beside the loaded zip

def test_a_run_directory_reads_the_sidecar_of_the_zip_the_loader_loads(tmp_path):
    """FAILS ON REVERT (`read_checkpoint_metadata(args.model)`): the read of `<run dir>.json` returns {}, so K falls
    back to the argv's and the cosine restarts from the optimizer's LR."""
    run = tmp_path / "rb_run"
    final = _zip(run / "final_model.zip")
    _sidecar(final, FULL)
    for typed in (str(run), str(run) + os.sep, str(run / "final_model"), final):
        got = RS.read_resume_sidecar(typed)
        assert got.zip_path == final and got.json_path == str(run / "final_model.json"), typed
        assert (got.handoff_lr(), got.grad_accum_steps()) == (3.0e-4, 4), typed


def test_a_directory_with_no_final_reads_its_best_models_sidecar(tmp_path):
    """The loader's own candidate order (`snapshot._resolve_paths`): `final_model.zip`, then `best_model.zip`."""
    best = _zip(tmp_path / "best_model" / "best_model.zip")
    _sidecar(best, FULL)
    assert RS.read_resume_sidecar(str(tmp_path / "best_model")).zip_path == best


def test_a_model_that_names_no_checkpoint_raises_file_not_found(tmp_path):
    with pytest.raises(CheckpointNotFoundError):
        RS.read_resume_sidecar(str(tmp_path / "nowhere"))


def test_the_trainer_has_one_sidecar_reader_and_loads_through_its_resolver():
    """FAILS ON REVERT of either site in `main.train.callbacks`, and if the loader resolves `--model` another way
    than the reader does."""
    assert _census("read_checkpoint_metadata") == {("main/train/resume_sidecar.py", "read_resume_sidecar"): 1}
    readers = _census("read_resume_sidecar")
    assert readers == {("main/train/callbacks.py", "build_callbacks"): 2,
                       ("main/train/model_build.py", "build_and_train"): 1,
                       ("main/train/resume_sidecar.py", "enforce_for_launch"): 1}
    build = (src_root() / "main" / "train" / "model_build.py").read_text()
    assert "model_path = require_checkpoint(args.model)" in build
    assert "require_checkpoint(model)" in (src_root() / "main" / "train" / "resume_sidecar.py").read_text()
    tree = ast.parse((src_root() / "main" / "train" / "callbacks.py").read_text())
    read = sorted(ast.unparse(c) for c in ast.walk(tree)
                  if isinstance(c, ast.Call) and ast.unparse(c.func) == "read_resume_sidecar")
    assert read == ["read_resume_sidecar(args.model)"] * 2, "the read takes --model, resolved inside"


# ------------------------------------------------------------------------------ the refusal

@pytest.mark.parametrize("fields, why", [(None, "does not exist"), (REDUCED, "holds no hparam block")],
                         ids=["no sidecar (a pool or eval snapshot)", "a reduced best_model.json"])
def test_a_zip_whose_sidecar_cannot_supply_K_or_the_handoff_refuses_by_name(tmp_path, fields, why):
    """FAILS ON REVERT of the refusal: the fork ran on at the argv's K and the optimizer's decayed LR."""
    snap = _zip(tmp_path / "snapshots" / "snapshot_4000.zip", step=4000)
    if fields is not None:
        _sidecar(snap, fields)
    got = RS.read_resume_sidecar(snap)
    assert not got.from_checkpoint_writer and got.handoff_lr() is None
    with pytest.raises(RS.ResumeSidecarError) as k:
        got.grad_accum_steps()
    with pytest.raises(RS.ResumeSidecarError) as h:
        got.require_handoff_source()
    for exc, lever, field in ((k.value, "--adaptive-batch", "grad_accum_steps"),
                              (h.value, "--anneal-lr-start-steps", "handoff_lr")):
        text = str(exc)
        assert text.startswith("[ResumeSidecar] FATAL: ") and lever in text and field in text
        assert snap in text and why in text and "checkpoints/checkpoint_<N>_steps.zip" in text
        assert exit_code_for(exc) == int(TrainExitCode.FATAL_CONFIG), "a restart reads the same file"


def test_the_checkpoint_writers_sidecar_with_no_handoff_is_a_save_made_before_any(tmp_path):
    """A parent with no cosine, or a save between the crossing step and its rollout's end: the writer's sidecar
    carries the hparam block and no ``handoff_lr``, and the optimizer's LR IS the cosine's start. Not refused."""
    ckpt = _zip(tmp_path / "checkpoints" / "checkpoint_4096_steps.zip")
    _sidecar(ckpt, {k: v for k, v in FULL.items() if k != "handoff_lr"})
    got = RS.read_resume_sidecar(ckpt)
    assert got.from_checkpoint_writer and got.handoff_lr() is None and got.grad_accum_steps() == 4
    got.require_handoff_source()
    RS.check_supplies(got, cosine_start=1, adaptive_batch=True)


def test_a_cosine_needs_nothing_from_a_checkpoint_still_in_phase_one(tmp_path):
    """The phase rule is `TwoPhaseLRCallback.phase`: Phase 2 from the step that reaches the cosine's start."""
    snap = _zip(tmp_path / "snapshots" / "snapshot_4000.zip", step=4000)
    got = RS.read_resume_sidecar(snap)
    RS.check_supplies(got, cosine_start=4001, adaptive_batch=False)
    RS.check_supplies(got, cosine_start=None, adaptive_batch=False)
    for start in (4000, 1):
        with pytest.raises(RS.ResumeSidecarError, match="handoff_lr"):
            RS.check_supplies(got, cosine_start=start, adaptive_batch=False)
    with pytest.raises(RS.ResumeSidecarError, match="grad_accum_steps"):
        RS.check_supplies(got, cosine_start=4001, adaptive_batch=True)
    from agents.training.adaptive_lr_callback import TwoPhaseLRCallback
    cb = TwoPhaseLRCallback(initial_lr=3e-4, total_steps=20_000, anneal_start_steps=4000, anneal_min_lr=1e-6,
                            verbose=0)
    assert (cb.phase(3999), cb.phase(4000)) == (1, 2)


@pytest.mark.parametrize("key, value", [("grad_accum_steps", 0), ("grad_accum_steps", 2.5), ("grad_accum_steps", True),
                                        ("handoff_lr", "3e-4"), ("handoff_lr", 0.0), ("handoff_lr", True)])
def test_a_value_that_is_not_one_is_refused_never_skipped(tmp_path, key, value):
    """FAILS ON REVERT: the old read kept a value only `if isinstance(...)`, so a bad one read as "none"."""
    ckpt = _zip(tmp_path / "checkpoints" / "checkpoint_4096_steps.zip")
    _sidecar(ckpt, {**FULL, key: value})
    got = RS.read_resume_sidecar(ckpt)
    with pytest.raises(RS.ResumeSidecarError, match=key):
        got.grad_accum_steps() if key == "grad_accum_steps" else got.handoff_lr()


def test_a_sidecar_that_is_not_json_raises(tmp_path):
    """FAILS ON REVERT: the old read printed a WARNING and went on with no handoff LR and the argv's K."""
    ckpt = _zip(tmp_path / "checkpoints" / "checkpoint_4096_steps.zip")
    with open(ckpt[:-4] + ".json", "w") as fh:
        fh.write('{"handoff_lr": 3e-')
    with pytest.raises(ValueError):
        RS.read_resume_sidecar(ckpt)


# ------------------------------------------------------------------------------ the launch-path check

def _args(model, **levers):
    import types
    return types.SimpleNamespace(model=model, **{"anneal_lr_start_steps": None, "adaptive_batch": "off", **levers})


def test_the_launch_check_exits_fatal_config_with_the_line_and_reads_nothing_it_does_not_need(tmp_path, capsys):
    snap = _zip(tmp_path / "snapshots" / "snapshot_4000.zip", step=4000)
    for levers in ({"adaptive_batch": "total"}, {"anneal_lr_start_steps": 1}):
        with pytest.raises(SystemExit) as stop:
            RS.enforce_for_launch(_args(snap, **levers))
        assert stop.value.code == int(TrainExitCode.FATAL_CONFIG)
        assert "[ResumeSidecar] FATAL: " in capsys.readouterr().err
    # no lever that reads the sidecar: a fork from a snapshot is an ordinary fork, and nothing is read
    RS.enforce_for_launch(_args(snap))
    RS.enforce_for_launch(_args(str(tmp_path / "nowhere")))
    RS.enforce_for_launch(_args(None, adaptive_batch="total", anneal_lr_start_steps=1))
    full = _zip(tmp_path / "checkpoints" / "checkpoint_4096_steps.zip")
    _sidecar(full, FULL)
    RS.enforce_for_launch(_args(full, adaptive_batch="total", anneal_lr_start_steps=1))


def test_the_trainer_checks_before_it_creates_the_run_dir():
    """FAILS ON REVERT of the call: a refused fork would leave its run dir (a `command.txt` and a compile cache,
    measured) behind, refused only at the callback assembly."""
    main = (src_root() / "main" / "train_rl_agent.py").read_text()
    assert 0 < main.index("_enforce_resume_sidecar(args)") < main.index("_create_run_root(args, model_dir)")
