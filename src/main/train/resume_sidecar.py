"""What a `--model` launch reads from the `<ckpt>.json` beside the zip it LOADS: the cosine's handoff LR and K.

The zip does not restore two things a resume or a fork needs (`designs/training/checkpoint_writes.md`): the
TwoPhaseLR cosine's start (``handoff_lr``) and the adaptive-batch controller's K (``grad_accum_steps``). The checkpoint
writer (`main.train.run_io.checkpoint_sidecars`) records both beside every zip it commits and beside the best model.

Two rules, each closing a silent fallback measured with the real trainer on 2026-12-01 (`--debug`, CPU; a cosine from
3.00e-04, K moved 2 -> 4):

* **The sidecar read is the one beside the zip the loader loads** (`checkpoint_state.require_checkpoint`, the one
  resolver, which `model_build` loads through too). The read used `--model` as typed, so a run DIRECTORY (the loader
  takes its ``final_model.zip``) looked for ``<dir>.json`` and found nothing: the fork took the optimizer's 1.00e-06
  (the finished cosine's floor) as the cosine start and K=2, where the same fork named by the zip kept 3.00e-04 and
  K=4.
* **A field that is needed and that the zip's sidecar cannot supply is a REFUSAL** (`ResumeSidecarError`,
  FATAL_CONFIG), never the optimizer's decayed LR or the typed ``--grad-accum-steps``. A pool snapshot
  (``snapshots/snapshot_<N>.zip``), an eval snapshot (``eval_traces/step_<N>/snapshot.zip``) and a final or best
  model written by an older pin have no sidecar from the checkpoint writer: the fork from a pool snapshot took
  2.63e-04 as the cosine start and K=2. The pool and eval snapshots are deliberately NOT given one: their zips are
  evicted, pruned, hard-linked, copied into a fork's pool and grown by code that moves one file, so a sidecar there is
  a second file every one of those paths must carry or leave stale, and the refusal is needed for every other zip
  with none anyway.

The refusal is made BEFORE the run dir exists (`enforce_for_launch`, called by the trainer beside its other
pre-creation guards, the checkpoint's step read from the zip's own ``data`` member), so a refused fork leaves nothing
behind; the two readers (`main.train.callbacks` for K, `model_build` for a Phase-2 resume's handoff) make the same
calls and so cannot disagree with it.

A sidecar is the checkpoint writer's when it holds the hparam block; ``grad_accum_steps`` is the witness (the reduced
``best_model.json`` of an older pin holds the LR, the epochs and the eval block only). The writer's sidecar with no
``handoff_lr`` says the save was made before any handoff existed (Phase 1, or a run with no cosine), so the
optimizer's LR IS the cosine's start; a missing or reduced sidecar cannot say that.
"""
from __future__ import annotations

import dataclasses
import os
import sys
from typing import Any, Dict, Optional

from main.exit_codes import FatalConfigError

#: The key that says the checkpoint writer wrote this sidecar (its hparam block, `run_io._model_hparams`).
WRITER_WITNESS = "grad_accum_steps"


class ResumeSidecarError(FatalConfigError):
    """The checkpoint `--model` loads has no sidecar that can supply a field this launch needs. FATAL_CONFIG (by
    `FatalConfigError`): a restart reads the same file."""


@dataclasses.dataclass(frozen=True)
class ResumeSidecar:
    """The sidecar of the checkpoint a `--model` launch loads. ``fields`` is ``None`` when the file does not exist."""

    zip_path: str
    json_path: str
    fields: Optional[Dict[str, Any]]

    @property
    def from_checkpoint_writer(self) -> bool:
        return self.fields is not None and WRITER_WITNESS in self.fields

    def _refuse(self, lever: str, field: str) -> ResumeSidecarError:
        why = (f"{self.json_path} does not exist" if self.fields is None else
               f"{self.json_path} holds no hparam block (no {WRITER_WITNESS!r}): it is not the checkpoint writer's "
               "(a best_model.json written before 2026-12-01 holds the LR, the epochs and the eval block only)")
        return ResumeSidecarError(
            f"[ResumeSidecar] FATAL: {lever} needs {field} from the sidecar of the checkpoint --model loads, "
            f"{self.zip_path}, and {why}. A pool snapshot, an eval snapshot, and a final or best model saved by an "
            "older pin carry none, and the zip alone does not hold it. Fork or resume from a periodic checkpoint of "
            "the run (checkpoints/checkpoint_<N>_steps.zip) or from a final_model.zip that has its "
            "final_model.json.")

    def handoff_lr(self) -> Optional[float]:
        """The TwoPhaseLR cosine's start, or ``None`` when the sidecar records none (also when there is no sidecar:
        :meth:`require_handoff_source` is the check a Phase-2 resume makes before it falls back)."""
        value = (self.fields or {}).get("handoff_lr")
        if value is None:
            return None
        if isinstance(value, bool) or not isinstance(value, (int, float)) or not value > 0:
            raise ResumeSidecarError(f"[ResumeSidecar] FATAL: {self.json_path} holds handoff_lr={value!r}, which is "
                                     "not a positive number.")
        return float(value)

    def require_handoff_source(self) -> None:
        """A resume past the cosine's start with no recorded handoff: the optimizer's LR is the cosine's start only
        when the checkpoint writer's sidecar says the save had no handoff yet. Refuses otherwise."""
        if not self.from_checkpoint_writer:
            raise self._refuse("--anneal-lr-start-steps (this resume is past the cosine's start)",
                               "the cosine's handoff LR (handoff_lr)")

    def grad_accum_steps(self) -> int:
        """The adaptive-batch controller's K at the save. Refuses when the sidecar cannot supply it."""
        if not self.from_checkpoint_writer:
            raise self._refuse("--adaptive-batch", "the controller's K (grad_accum_steps)")
        value = self.fields[WRITER_WITNESS]
        if isinstance(value, bool) or not isinstance(value, int) or value < 1:
            raise ResumeSidecarError(f"[ResumeSidecar] FATAL: {self.json_path} holds {WRITER_WITNESS}={value!r}, "
                                     "which is not an integer >= 1.")
        return value


def read_resume_sidecar(model: str) -> ResumeSidecar:
    """The sidecar beside the zip `--model` LOADS: ``model`` as typed (a zip, a path without ``.zip``, a run
    directory) goes through the loader's own resolver first. Raises `CheckpointNotFoundError` when it names no
    checkpoint, and whatever a sidecar that is not JSON raises (a corrupt one is never read as "none")."""
    from agents.model.snapshot import checkpoint_metadata_path, read_checkpoint_metadata
    from main.train.checkpoint_state import require_checkpoint

    zip_path = require_checkpoint(model)
    json_path = checkpoint_metadata_path(zip_path)
    return ResumeSidecar(zip_path=zip_path, json_path=json_path,
                         fields=read_checkpoint_metadata(zip_path) if os.path.isfile(json_path) else None)


def check_supplies(sidecar: ResumeSidecar, *, cosine_start: Optional[int], adaptive_batch: bool) -> None:
    """Refuse (`ResumeSidecarError`) when ``sidecar`` cannot supply what this launch's levers read from it:
    ``adaptive_batch`` needs K; a cosine (``cosine_start``, `--anneal-lr-start-steps`) needs the handoff LR, or the
    checkpoint writer's word that there was none, once the checkpoint's step has reached the cosine's start (the
    rule of `TwoPhaseLRCallback.phase`). A checkpoint still in Phase 1 needs nothing for the cosine."""
    if adaptive_batch:
        sidecar.grad_accum_steps()
    if cosine_start is not None and sidecar.handoff_lr() is None:
        from agents.training.lineage import checkpoint_num_timesteps

        step = checkpoint_num_timesteps(sidecar.zip_path)
        if step is None or step >= int(cosine_start):
            sidecar.require_handoff_source()


def enforce_for_launch(args: Any) -> None:
    """The LAUNCH-path check, on the resolved namespace and before the run dir is created: print the refusal and
    exit FATAL_CONFIG. Reads nothing when the launch has no `--model`, or neither a cosine nor `--adaptive-batch`."""
    model = getattr(args, "model", None)
    cosine_start = getattr(args, "anneal_lr_start_steps", None)
    adaptive_batch = getattr(args, "adaptive_batch", "off") != "off"
    if not model or (cosine_start is None and not adaptive_batch):
        return
    try:
        check_supplies(read_resume_sidecar(model), cosine_start=cosine_start, adaptive_batch=adaptive_batch)
    except ResumeSidecarError as exc:
        from main.exit_codes import TrainExitCode
        from main.launcher.ipc import emit

        print(f"\n{exc}", file=sys.stderr, flush=True)
        emit(str(exc))
        sys.exit(int(TrainExitCode.FATAL_CONFIG))
