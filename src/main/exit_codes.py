import signal
from enum import IntEnum
from typing import Iterator, Optional


class TrainExitCode(IntEnum):
    COMPLETE     = 0              # all steps done — launcher should stop restarting
    INTERRUPTED  = signal.SIGTERM # == 15, caught SIGTERM: checkpoint saved, please restart
    CRASH        = 1              # unhandled exception — launcher auto-restarts from last checkpoint
                                 # (`latest.txt`: the last COMMITTED one; the crash save is forensic only)
    FATAL_CONFIG = 3             # non-recoverable config/arch error (e.g. checkpoint arch-family or
                                 # vf_coef/reward-config mismatch) — restarting would hit the SAME
                                 # error every time, so the launcher must NOT restart; it gives up
                                 # immediately and surfaces the reason instead of looping.
    FATAL_NONFINITE = 4          # the LEARNER went non-finite (a NaN / Inf loss or gradient —
                                 # `NonFiniteLearnerError`, Lane K's K9 fail-closed guard). Same
                                 # class as FATAL_CONFIG: a restart resumes the checkpoint that
                                 # produced it and replays the same update, so a persistent NaN
                                 # would crash-loop until the budget runs out. The launcher STOPS.
    FATAL_SUPPLY = 5             # a LIVE lever's SUPPLY is dead or starved in flight
                                 # (`SupplyStarvedError` — e.g. `--self-play` with a pool that never
                                 # seeds, or `--pfsp-scale` with no sentinel win-rate measured for N
                                 # cycles). A restart would train the same run on the same missing
                                 # supply, so the launcher STOPS and names the supplier.
    FATAL_CUDA_LEAK = 6          # the learner's CUDA memory TREND stopped the run (`CudaMemoryLeakError`,
                                 # K6's memory half): a SUSTAINED growth of live CUDA memory projected
                                 # an OOM inside the declared horizon, and the trainer checkpointed
                                 # (`final_model_exception.zip`) before exiting. A fresh process clears
                                 # a leak by definition, so the launcher RESTARTS from that checkpoint —
                                 # at most `CUDA_LEAK_RESTART_CAP` times per launcher session, each one
                                 # logged loudly; the next one STOPS for good (a reproducible leak that
                                 # wants a human).
    FATAL_LIVE_PARSE = 7         # a LIVE websocket session (``main.play``, ``main.anchors``) met input it
                                 # could not read — an unparseable / unclassified protocol line, an encoder
                                 # raise, or a choice it could not send (T28, owner 2026-10-07,
                                 # ``main.live.halt.LiveParseHalt``). It wrote the durable HALT marker
                                 # every live entry point refuses to start past; NOTHING restarts it —
                                 # only a root-cause commit + ``python -m main.live.halt clear`` does.
    FATAL_DISK = 8               # THE DISK GUARD stopped the run (``utils.disk_guard``, 2026-10-09): at a
                                 # checkpoint save the free space on the run archive's filesystem fell below
                                 # ONE more checkpoint, or a save failed with ENOSPC. The checkpoint just
                                 # written stands; the process exits cleanly. A restart would meet the same
                                 # full disk (and the trainer's own preflight refusal), so the launcher
                                 # STOPS — free space, then resume with ``--model``.


#: How many CUDA-leak stops the launcher restarts per session before it gives up (orchestrator,
#: 2026-10-01: "a small cap per run").
CUDA_LEAK_RESTART_CAP = 2

#: THE LAUNCHER'S OWN exit code (never a child's, and never a `TrainExitCode` value): an UNSAVED STOP. The
#: launcher stopped the child for a quit (the `q` key, a SIGTERM / SIGHUP to the launcher, a quit during a GPU
#: window's HOLD, an app teardown) and the child did NOT end INTERRUPTED: it exited some other code or logged a
#: FATAL, so no save is confirmed for the stop and the run stands at whatever `latest.txt` names. Until
#: 2026-11-12 the launcher logged "Quit complete" and exited 0 for it (rb_b1c_s5101: the child died FATAL on
#: the launcher's SIGTERM, saved nothing, and the launcher exited 0). The run is resumable from `latest.txt`;
#: the code says only that this stop saved nothing new.
LAUNCHER_UNSAVED_STOP = 9

#: THE LAUNCHER'S OWN exit code: a GPU FAULT (`utils.gpu_health` said FAULT: a reset-class Xid, a GSP heartbeat timeout,
#: a recovery action other than None). The launcher wrote the durable marker, SIGKILLed the child, and will not
#: restart onto the card; its preflight refuses every CUDA launch with this code while the marker stands. The run's
#: newest save may be untrusted (2026-11-28: the child wrote an exception save off a dead card). Never a child's code.
LAUNCHER_GPU_FAULT = 10

#: THE LAUNCHER'S OWN exit code: the child was still alive `gpu_fault_gate.UNREAPABLE_AFTER_S` after its SIGKILL
#: (stuck in the kernel, e.g. a GPU driver teardown) and the probe did NOT say FAULT. The launcher stopped waiting and
#: left the PID behind (2026-11-28: the launcher blocked in wait() on such a child until a reboot).
LAUNCHER_CHILD_UNREAPABLE = 11


class NonFiniteLearnerError(FloatingPointError):
    """A non-finite loss or gradient in the learner — fail CLOSED (Lane K, K9).

    Raised by the learner's guard; the trainer's fail-fast handlers map it to
    ``TrainExitCode.FATAL_NONFINITE`` (:func:`exit_code_for`) and the launcher gives up on that code
    instead of restarting into the same update. A guard that defines its own class must SUBCLASS
    this one (the name is also matched along the MRO, so a same-named class maps too)."""


class FatalConfigError(RuntimeError):
    """A deterministic CONFIGURATION defect found after argument parsing — fail CLOSED.

    Maps to ``TrainExitCode.FATAL_CONFIG`` through :func:`exit_code_for`, so it can be RAISED from
    anywhere on the startup path (or from a callback that discovers a mis-wired lever at its first
    use) and the trainer's fail-fast handlers still exit 3, which the launcher does not restart. The
    class it closes (`gen3_supply_guard_v2`, 2026-09-30): `--bot-weights` typos and consensus
    warm-start failures exited 1 (CRASH), so the launcher restarted them into the identical error —
    bounded by the rapid-crash breaker for a fast failure, and UNBOUNDED for a warm-start that ran
    longer than the breaker's 10-minute window before failing."""


class SupplyStarvedError(RuntimeError):
    """A live lever's SUPPLY delivered nothing — fail CLOSED (`gen3_supply_guard_v1`).

    The class this closes: `ai_v12_12_ladder_cflabels` trained 10M steps at a live cf coefficient
    and received ZERO labels, because the producer was a separate program nobody started and every
    counter that could have said so was a scalar nobody thresholded (the cf lever itself was deleted in
    deletion pass L4; the guard stands for the levers that remain). The in-flight guard raises this
    (or a subclass); the trainer's handlers map it to ``TrainExitCode.FATAL_SUPPLY`` and the
    launcher gives up instead of restarting into the same starvation."""


#: Exception class NAMES mapped to a fatal exit code — matched along each exception's MRO and its
#: ``__cause__`` / ``__context__`` chain, so the mapping holds however the error was wrapped. Matched
#: by NAME so this module imports nothing from ``agents``.
#:
#: * ``NonFiniteLearnerError`` — K9's learner guard (a restart replays the update).
#: * ``CudaMemoryLeakError`` — K6's memory trend STOP (`agents.training.learner_lifecycle`): NOT a
#:   configuration error, and RESTARTED (capped) by the launcher — see ``FATAL_CUDA_LEAK``.
#: * ``NonFiniteWeights`` — the T2 inference service refused a NaN / Inf weight set (the trainee after
#:   an update, a snapshot, a checkpoint template). A restart resumes the same weights.
#: * ``ParityFailure`` (and its ``VacuousParity``) — the T2 inference service's parity gate refused a
#:   slot. The verdict is a deterministic function of (code, weights, the committed fixture), and a
#:   restart resumes the SAME weights (the committed checkpoint; the next startup gates it as the slot
#:   template), so it replays at every restart. Observed 2026-09-30:
#:   ``~/gen3ai_archive/cutover_prep/fresh3`` crash-looped three times on one `VacuousParity`
#:   before the circuit breaker stopped it.
_FATAL_BY_NAME = {"NonFiniteLearnerError": TrainExitCode.FATAL_NONFINITE,
                  "UpdateWontFit": TrainExitCode.FATAL_CONFIG,
                  "CudaMemoryLeakError": TrainExitCode.FATAL_CUDA_LEAK,
                  "NonFiniteWeights": TrainExitCode.FATAL_NONFINITE,
                  "SupplyStarvedError": TrainExitCode.FATAL_SUPPLY,
                  "FatalConfigError": TrainExitCode.FATAL_CONFIG,
                  # `utils.paths.RunArchiveError`: a run dir the archive cannot hold (no archive, or
                  # inside a linked worktree's own models/) — a restart meets the same refusal.
                  "RunArchiveError": TrainExitCode.FATAL_CONFIG,
                  # `utils.run_dir.RunDirGoneError`: a run-dir writer found its run dir deleted or moved aside under
                  # the live run and refused to re-create it — a restart into a dir that is not there replays it.
                  "RunDirGoneError": TrainExitCode.FATAL_CONFIG,
                  "ParityFailure": TrainExitCode.FATAL_CONFIG,
                  # `agents.training.train_logger.MetricKeyCollisionError` (gen3_metric_key_collision_v1): two
                  # metric keys collide in an output format — the key set is the code's, a restart replays it.
                  "MetricKeyCollisionError": TrainExitCode.FATAL_CONFIG,
                  # T28: a live session's parse panic (`main.live.halt.LiveParseHalt`) — never retried.
                  "LiveParseHalt": TrainExitCode.FATAL_LIVE_PARSE}


def _chain(exc: Optional[BaseException]) -> Iterator[BaseException]:
    """``exc`` and everything in its ``__cause__`` / ``__context__`` chain, each once."""
    seen = set()
    while exc is not None and id(exc) not in seen:
        seen.add(id(exc))
        yield exc
        exc = exc.__cause__ or exc.__context__


def fatal_exit_code_for(exc: Optional[BaseException]) -> Optional[int]:
    """The dedicated FATAL exit code for ``exc`` (or anything in its cause chain), else ``None``."""
    for e in _chain(exc):
        for cls in type(e).__mro__:
            code = _FATAL_BY_NAME.get(cls.__name__)
            if code is not None:
                return int(code)
    return None


#: THE ENV CORE'S LEGALITY REFUSAL, verbatim from ``src/rust_env/src/core/pool.rs`` (`Env::feed`: a fed action
#: whose mask bit is 0; ``main/train/checkpoint_commit_test.py`` pins this text to that source). The core writes
#: the mask and the host picks from it, so the refusal means a served decision was not one for that mask.
CORE_ILLEGAL_ACTION_TEXT = "is not legal here (the mask forbids it)"


def device_untrusted(exc: Optional[BaseException]) -> bool:
    """True when ``exc`` (or anything in its chain) is evidence that the DEVICE holding the weights did not
    compute the function of its inputs (`gen3_t2_output_integrity_v1`). Two signatures, both matched by NAME:

    * ``OutputIntegrityError``: the T2 inference service's host-side check refused a flush;
    * a ``CallerError`` carrying `CORE_ILLEGAL_ACTION_TEXT`: the env core refused an action the mask forbids,
      which is what stopped rb_b1c_s5110 on 2026-11-28, before the service had its own check.

    The trainer's crash handler then saves NOTHING (``run_io.save_exception_checkpoint``): that run's
    ``final_model_exception.zip`` was read back from a GPU whose firmware had hung, held weights uncorrelated
    with the run's (no NaN, so no gate refuses them) and became ``latest.txt``. The exit code is unchanged
    (``CRASH``): the launcher probes the card after the child's exit (`LAUNCHER_GPU_FAULT`) and refuses to restart
    onto a FAULTed one; a restart on a card that reads healthy resumes the last periodic checkpoint."""
    for e in _chain(exc):
        names = {cls.__name__ for cls in type(e).__mro__}
        if "OutputIntegrityError" in names or ("CallerError" in names and CORE_ILLEGAL_ACTION_TEXT in str(e)):
            return True
    return False


def exit_code_for(exc: Optional[BaseException]) -> int:
    """The trainer's exit code for an UNCAUGHT exception: a mapped FATAL code, else ``CRASH`` (1)."""
    code = fatal_exit_code_for(exc)
    return int(TrainExitCode.CRASH) if code is None else code


#: The crash handler's save (`main.train.run_io.save_exception_checkpoint`), at the run root. A FORENSIC file: it
#: never becomes the resume point, and the launcher's fallback resolution never picks it
#: (`main.launcher.checkpoint.find_latest_checkpoint`), EXCEPT for a stop in `RESUMABLE_CONTROLLED_STOPS`.
EXCEPTION_SAVE_ZIP = "final_model_exception.zip"

#: The controlled stops DESIGNED to restart from their own exception save, so the crash handler COMMITS it
#: (`latest.txt` names it). Every other uncaught exception's save is forensic only (orchestrator ruling
#: 2026-11-28: a 28-minute read off a dead GPU produced NaN-free garbage that became the resume point, and
#: `device_untrusted` matches only two fault signatures). Each entry carries its reason:
#:
#: * ``FATAL_CUDA_LEAK`` (6): K6's memory trend stopped a HEALTHY learner before a projected OOM; the weights are
#:   good and a fresh process clears the leak, so the launcher restarts from this save (capped,
#:   `CUDA_LEAK_RESTART_CAP`).
#:
#: Not here, each for its reason: ``INTERRUPTED`` (15) and ``FATAL_DISK`` (8) never reach the crash handler (their
#: saves, or none, are the deferred abort's); 3 / 4 / 5 / 7 are never restarted, and a non-finite learner's (4)
#: weights are the suspect; ``CRASH`` (1) is the case the ruling is about.
RESUMABLE_CONTROLLED_STOPS = frozenset({TrainExitCode.FATAL_CUDA_LEAK})


def crash_save_is_resume_point(exc: Optional[BaseException]) -> bool:
    """True iff the crash handler's save for ``exc`` is COMMITTED as the resume point (`RESUMABLE_CONTROLLED_STOPS`);
    else it is written as a forensic file and ``latest.txt`` stays where it is."""
    return exit_code_for(exc) in RESUMABLE_CONTROLLED_STOPS
