"""A fork's handoff LR and K, in the REAL trainer process: from the best model, from a run directory, and the refusal
of a zip with no sidecar.

`resume_sidecar_test.py` and `final_model_sidecar_test.py` have the defects and the unit tests. Here one parent runs to
its target (`--debug`, CPU; a two-phase LR whose cosine starts at step 1, `--adaptive-batch total` at K=2, one bot eval
at step 4,000 that saves the best model, a checkpoint every 2,048 steps), and four forks start from it, each stopped
at its first rollout. Every fork types ``--grad-accum-steps 8``, so the K it prints says where K came from.

Measured on `413ca1249` (2026-12-01, the same parent with K moved to 4 by a stand-in for the controller's write):

* the fork from ``best_model/best_model.zip`` printed "No persisted handoff_lr on resume; using optimizer LR 2.63e-04
  as cosine start" and "ON (total): K=2" (the argv's), where the fork from the checkpoint beside it printed
  "handoff=3.00e-04" and "Resumed K=4 from the checkpoint sidecar";
* the fork from the run DIRECTORY (the loader takes its ``final_model.zip``) printed "using optimizer LR 1.00e-06 as
  cosine start" and the argv's K, where the fork from ``final_model.zip`` by name kept 3.00e-04 and K=4;
* the fork from a pool snapshot printed the best model's two lines and trained on.

The pool snapshot here is the eval cycle's own ``snapshot.zip`` copied to ``snapshots/snapshot_<step>.zip``, which is
what a promotion does (`SnapshotPool.add_from_path`: a link or a copy of that file, and no ``.json``); a `--debug`
smoke's learner never clears the promotion gate itself.

The trainer is started through `learn_crash_save_integration_test._trainer` (`runpy`, the module name split). Every
run dir is under `tmp_path`. ``slow``: five trainer startups, one of them a 6,000-step run with an eval cycle.
"""
from __future__ import annotations

import glob
import os
import shutil

import pytest

from main.exit_codes import TrainExitCode
from main.train.learn_crash_save_integration_test import _trainer
from main.train.resume_sidecar import read_resume_sidecar

pytestmark = [pytest.mark.integration, pytest.mark.slow]

_COSINE = ("--lr", "3e-4", "--anneal-lr-start-steps", "1", "--anneal-min-lr", "1e-6")
_PARENT = ("--steps", "4500", *_COSINE, "--adaptive-batch", "total", "--grad-accum-steps", "2",
           "--debug-eval", "--eval-freq", "4000", "--eval-games", "2", "--checkpoint-every-steps", "2048")
#: A fork that inherits everything else from the parent's record. K=8 is typed to be IGNORED: a fork's K is the
#: sidecar's, and a fork that prints K=8 read no sidecar.
_FORK = ("--steps", "12000", *_COSINE, "--grad-accum-steps", "8")
_ADAPTIVE = ("--adaptive-batch", "total")


def _kept_cosine_and_k(text: str, k: int) -> None:
    assert "No persisted handoff_lr on resume" not in text, text[-3000:]
    assert "(Phase 2 cosine, handoff=3.00e-04" in text, text[-3000:]
    assert f"[AdaptiveBatch] Resumed K={k} from the checkpoint sidecar" in text, text[-3000:]
    assert "ON (total): K=8" not in text, text[-3000:]


def test_forks_read_the_loaded_zips_sidecar_and_a_zip_with_none_is_refused(tmp_path, run_archive):
    run = run_archive / "parent"
    rc, text = _trainer(tmp_path, "run", "parent", *_PARENT, "--run-dir", str(run))
    assert rc == int(TrainExitCode.COMPLETE), (rc, text[-3000:])
    assert "handoff_lr = 3.00e-04 (lr_ema)" in text and "[EVAL] new best" in text, text[-3000:]

    # THE BEST MODEL: the checkpoint writer's sidecar, frozen at the eval step, with the eval block it always had.
    best = run / "best_model" / "best_model.zip"
    sidecar = read_resume_sidecar(str(best))
    assert sidecar.fields is not None, "best_model.zip has no sidecar"
    k = sidecar.grad_accum_steps()                       # FAILS ON REVERT: the reduced sidecar holds no K
    assert sidecar.handoff_lr() == 3e-4 and k >= 2, sidecar.fields
    assert sidecar.fields["num_timesteps"] == 4000 and 1e-6 < sidecar.fields["lr"] < 3e-4, sidecar.fields
    assert "win_rate_vs_bots" in sidecar.fields["latest_eval"], sorted(sidecar.fields["latest_eval"])

    rc, text = _trainer(tmp_path, "crash_at_rollout", "fork_best", *_FORK, *_ADAPTIVE, "--model", str(best),
                        "--run-dir", str(run_archive / "fork_best"))
    assert rc == int(TrainExitCode.CRASH), (rc, text[-3000:])
    _kept_cosine_and_k(text, k)

    # A RUN DIRECTORY: the loader takes its final_model.zip, and the read takes the sidecar beside THAT file.
    final = read_resume_sidecar(str(run))
    assert final.zip_path == str(run / "final_model.zip") and final.handoff_lr() == 3e-4, final
    rc, text = _trainer(tmp_path, "crash_at_rollout", "fork_dir", *_FORK, *_ADAPTIVE, "--model", str(run),
                        "--run-dir", str(run_archive / "fork_dir"))
    assert rc == int(TrainExitCode.CRASH), (rc, text[-3000:])
    _kept_cosine_and_k(text, final.grad_accum_steps())

    # A POOL SNAPSHOT: a zip with no sidecar. Refused by name before its run dir exists, for either lever.
    (snapshot,) = glob.glob(str(run / "eval_traces" / "step_*" / "snapshot.zip"))
    os.mkdir(run / "snapshots")
    pooled = shutil.copy(snapshot, run / "snapshots" / "snapshot_4000.zip")
    for label, levers, lever, field in (
            ("fork_pool_k", _ADAPTIVE, "--adaptive-batch", "grad_accum_steps"),
            ("fork_pool_cosine", ("--adaptive-batch", "off"), "--anneal-lr-start-steps", "handoff_lr")):
        fork = run_archive / label
        rc, text = _trainer(tmp_path, "crash_at_rollout", label, *_FORK, *levers, "--model", str(pooled),
                            "--run-dir", str(fork))
        assert rc == int(TrainExitCode.FATAL_CONFIG), (rc, text[-3000:])
        assert f"[ResumeSidecar] FATAL: {lever}" in text and field in text, text[-3000:]
        assert str(pooled) in text and "does not exist" in text, text[-3000:]
        assert "Continuing Training" not in text, text[-3000:]
        assert not fork.exists(), "the refused fork left its run dir behind"
