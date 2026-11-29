"""Launcher driver + child supervisor (Textual).

The launcher's run loop: ``run()`` sets up the session (worktree pin, run dir, at-exit
handlers), then drives a ``LauncherApp`` (``app.py``) whose ``@work(thread=True)`` worker
runs ``_supervise`` — the restart/child-supervision loop that drives ``LauncherState`` and
returns an exit code (the app renders from ``state.snapshot()`` on its own timer and never
blocks). On exit, ``_reap`` makes sure the child is stopped (no orphan).

Framework-agnostic pieces are reused from sibling modules: ``child.py`` (spawn + reader
threads), ``checkpoint.py``/``worktree.py`` helpers, ``input.py``'s ``_PollFlags`` +
``_dispatch_command``. The pure crash/log/exit helpers live here.
"""

import atexit
import os
import queue
import secrets
import signal
import subprocess
import sys
import threading
import time
from dataclasses import dataclass

from main.exit_codes import (CUDA_LEAK_RESTART_CAP, LAUNCHER_CHILD_UNREAPABLE, LAUNCHER_GPU_FAULT,
                              LAUNCHER_UNSAVED_STOP, TrainExitCode, exit_code_for)
from main.launcher.checkpoint import (
    saved_by_stop,
    find_latest_checkpoint,
    no_checkpoint_reason,
    run_dir_for_checkpoint,
    archive_anchored_args,
    _find_model_arg,
    _insert_or_replace_model_arg,
    _insert_or_replace_run_dir_arg,
    resolve_launch_run_dir,
    resolve_fork_resume_model,
    resume_child_args,
    _strip_launcher_args,
)
from main.launcher.child import (
    PYTHON_ENV_VAR,
    _build_child_env,
    _launch_child,
    child_full_log_path,
    child_log_path,
    _TRAIN_SCRIPT,
    _SRC_DIR,
)
from main.launcher.input import _PollFlags, _dispatch_command
from main.launcher.pinned_argv import (
    differs_from_head,
    fatal_findings,
    pinned_parser_check,
    refuses,
    report_lines,
)
from main.launcher.state import LauncherState
from main.train.fork_lr import is_same_run_checkpoint
from utils.run_dir import RunDirGoneError, create_run_root, ensure_subdir
from main.train import arch_surface
from main.launcher.worktree import (
    _git_hash,
    _prune_stale_launcher_worktrees,
    _create_run_worktree,
    PinRefused,
    resolve_pin,
    get_repo_root,
)


# A self-crash sooner than this after (re)launch counts toward the consecutive
# circuit-breaker (a deterministic startup crash can't spin forever); a crash after
# sustained progress resets the counter. 10 minutes — comfortably past the startup a launch
# spends before its first rollout (model build, the inference service and the Rust env-core
# workers coming up, the first compile).
_FAST_CRASH_SECONDS = 600.0

#: How long a SIGTERMed child gets before the launcher SIGKILLs it — the supervisor's escalation AND
#: `_reap`'s (an abnormal app exit). The child's deferred abort (`main.train.deferred_abort`) waits for
#: a safe point for `SAFE_POINT_DEADLINE_SEC` (120 s, ~2x the worst measured stretch without one),
#: then may spend `SAVE_BUDGET_SEC` (15 s) saving; 15 s more is slack for the exit itself.
#: `deferred_abort_test` pins DEADLINE + BUDGET <= this. Its only cost: a genuinely WEDGED child is
#: SIGKILLed 150 s after the SIGTERM rather than 90 s.
KILL_GRACE_SECONDS = 150.0


# Substrings in the child's output that mark a deterministic, non-recoverable startup
# failure — restarting would hit the exact same error every time. The dedicated
# FATAL_CONFIG exit code is the primary signal; matching one of these ALSO surfaces the
# specific reason line(s) in the Events panel (vs the generic exit-code-only fallback).
_FATAL_CONFIG_SIGNATURES = ("[ModelVersion] FATAL", "[StableOpponent] FATAL", "[CompileTrainer] FATAL",
                            "[CompileSentinel] FATAL", "[RunDir] FATAL")


#: The FATAL exit codes that name a defect of their own (non-finite, supply, live parse, disk): a stop the launcher
#: started keeps the child's code for them. Anything else `_fatal_config_reason` stops on is the FATAL_CONFIG class.
_OWN_FATAL_CODES = frozenset(int(c) for c in (TrainExitCode.FATAL_NONFINITE, TrainExitCode.FATAL_SUPPLY,
                                              TrainExitCode.FATAL_LIVE_PARSE, TrainExitCode.FATAL_DISK))


def _fatal_config_reason(rc: int, log_lines: "list | None") -> "list | None":
    """If this exit is a non-recoverable config/architecture error, return a short list of
    human-readable reason lines (so the launcher gives up instead of auto-restarting into
    the identical failure); otherwise return None.

    Two signals, either sufficient: the dedicated ``FATAL_CONFIG`` exit code the child
    raises for a ``ModelVersionError`` (arch-family / vf_coef / reward-config mismatch), or
    a known FATAL signature in the captured output (defensive — catches a FATAL that came
    out as a generic exit 1)."""
    lines = list(log_lines or [])
    if rc == int(TrainExitCode.FATAL_NONFINITE):
        # K9's fail-closed learner guard (`NonFiniteLearnerError`), or T2 refusing NaN / Inf
        # weights (`NonFiniteWeights`): the restart would resume the checkpoint that produced them
        # and replay the same failure — STOP, never loop.
        found = [s for s in (l.strip() for l in lines)
                 if "NonFiniteLearnerError" in s or "NonFiniteWeights" in s][-3:]
        return (["non-finite learner or weights (NaN / Inf loss, gradient or parameter) — a restart "
                 "would replay it; see the crash log"] + found)
    if rc == int(TrainExitCode.FATAL_LIVE_PARSE):
        # T28: a live session's parse panic. The launcher never runs live play, but the code is in ONE
        # table, and a child that exits with it must never be restarted into another game.
        found = [s for s in (l.strip() for l in lines) if "FATAL_LIVE_PARSE" in s or "LiveParseHalt" in s][-3:]
        return (["a live session could not read its input (T28 parse panic) — all live play is HALTED "
                 "until root-caused: python -m main.live.halt status"] + found)
    if rc == int(TrainExitCode.FATAL_DISK):
        # utils.disk_guard: the trainer stopped cleanly because the archive's disk could not take
        # another checkpoint (or a save failed with ENOSPC). A restart meets the same full disk.
        found = [s for s in (l.strip() for l in lines) if "[DiskGuard]" in s or "[DISK]" in s][-3:]
        return (["the run's disk is (nearly) full (disk guard) — the last checkpoint stands; free space "
                 "(`df -h /`, `du -sh models/* | sort -h`), then resume with --model"] + found)
    if rc == int(TrainExitCode.FATAL_SUPPLY):
        # gen3_supply_guard_v1: a LIVE coefficient's external supply (the cf label producer) died
        # or starved in flight. A restart would train on the same missing supply — STOP.
        found = [s for s in (l.strip() for l in lines)
                 if "SupplyStarvedError" in s or "[SUPPLY]" in s][-4:]
        return (["a live coefficient's external supply delivered nothing (supply guard) — a "
                 "restart would train on the same missing supply; see the crash log"] + found)
    for i, line in enumerate(lines):
        if any(sig in line for sig in _FATAL_CONFIG_SIGNATURES):
            # The FATAL line + a couple of following explanatory lines (the
            # ModelVersionError message spans 2-3 lines: what mismatched + the fix).
            return [s for s in (l.strip() for l in lines[i : i + 3]) if s]
    if rc == int(TrainExitCode.FATAL_CONFIG):
        # The T2 inference service's parity refusal (`ParityFailure` / `VacuousParity`,
        # `exit_codes._FATAL_BY_NAME`) prints no FATAL signature: surface its exception line.
        parity = [s for s in (l.strip() for l in lines)
                  if s.startswith("agents.inference.service.spec.") and "Parity" in s][-1:]
        return ["non-recoverable configuration error (see crash log)"] + [s[:300] for s in parity]
    return None


def _unsaved_reason(rc: int, log_lines: "list | None", run_dir: "str | None" = None,
                    sigterm_epoch: float = 0.0) -> "str | None":
    """Why a child the launcher STOPPED (a quit, or a restart it SIGTERMed for) did not make the stop's save, or
    None when it did. The one saved stop is `INTERRUPTED` (15: the deferred abort's checkpoint, then exit) with
    no FATAL signature in the child's output AND, when the SIGTERM's wall time is known, a checkpoint no older
    than it (`checkpoint.saved_by_stop`, the GPU window's rule): a child past its 120 s safe-point deadline, or
    whose save failed, also exits 15 and saved nothing. Called only after `COMPLETE` (0) has been handled."""
    interrupted = int(TrainExitCode.INTERRUPTED)
    if rc != interrupted:
        return f"the child exited {rc}, not INTERRUPTED ({interrupted})"
    if any(sig in line for line in (log_lines or []) for sig in _FATAL_CONFIG_SIGNATURES):
        return f"the child exited INTERRUPTED ({interrupted}) but logged a FATAL"
    if sigterm_epoch:
        saved, ckpt = saved_by_stop(run_dir, sigterm_epoch)
        if not saved:
            newest = os.path.basename(ckpt) if ckpt else "none"
            return (f"the child exited INTERRUPTED ({interrupted}) but wrote no checkpoint after the SIGTERM "
                    f"(the newest is {newest}: the safe-point deadline passed, or the save failed)")
    return None


def _stop_was_unsaved(rc: int, log_lines: "list | None", run_dir: "str | None" = None,
                      sigterm_epoch: float = 0.0) -> bool:
    """True when a child the launcher stopped did not make the stop's save (`_unsaved_reason`)."""
    return _unsaved_reason(rc, log_lines, run_dir, sigterm_epoch) is not None


def _resume_point(run_dir: "str | None") -> str:
    """Where the run stands, for the unsaved-stop line: the checkpoint `latest.txt` names, or what is on
    disk when it names none."""
    if not run_dir:
        return "no run dir, so no checkpoint"
    try:
        with open(os.path.join(run_dir, "latest.txt")) as f:
            name = f.read().strip()
    except OSError:
        name = ""
    if name and os.path.exists(os.path.join(run_dir, name)):
        return f"latest.txt → {name}"
    found = find_latest_checkpoint(run_dir=run_dir)
    if found:
        return f"latest.txt names no file; the newest checkpoint on disk is {os.path.relpath(found, run_dir)}"
    return "NO checkpoint in the run dir"


def _unsaved_stop(run_dir: "str | None", state: LauncherState, rc: int, how: str, why: "str | None" = None) -> int:
    """Report a quit whose child did not stop cleanly as what it is, and return the launcher's exit code
    for it (`LAUNCHER_UNSAVED_STOP`), never "Quit complete" / 0 (rb_b1c_s5101, 2026-11-12: the child died
    FATAL on the launcher's SIGTERM with no save and the launcher exited 0). The event names the child's
    exit code and the checkpoint the run stands at; the child's FATAL lines follow it; its output is saved
    as a crash log and dumped after the screen closes."""
    lines = state.snapshot().log_lines
    err_path = _save_crash_log(run_dir, state, rc)
    saved = f" — saved {os.path.join('crashes', os.path.basename(err_path))}" if err_path else ""
    why = why or _unsaved_reason(rc, lines) or f"the child exited {rc}"
    state.add_event(f"🛑 UNSAVED stop ({how}) — {why}: no save is confirmed for this stop. The run stands "
                    f"at {_resume_point(run_dir)}{saved} — launcher exit {LAUNCHER_UNSAVED_STOP}")
    for line in (_fatal_config_reason(rc, lines) or [])[:4]:
        state.add_event(f"   {line[:300]}")
    atexit.register(_print_crash_log, lines)
    return LAUNCHER_UNSAVED_STOP


def _print_crash_log(log_lines: "list | None") -> None:
    """Dump captured child output to stderr after the screen has closed."""
    if not log_lines:
        return
    print("\n── Child output (last 100 lines) ─────────────────────────────", file=sys.stderr)
    for line in log_lines[-100:]:
        print(line, file=sys.stderr)
    print("──────────────────────────────────────────────────────────────", file=sys.stderr)


def _save_crash_log(run_dir: "str | None", state: LauncherState, rc: int) -> "str | None":
    """Snapshot the crashed child's recent output to a unique
    ``<run_dir>/crashes/restart_err_<token>.txt`` (timestamp + random hex so back-to-back
    crashes never collide; never overwritten, unlike the reused ``launcher_child.log``).
    Best-effort: returns the path, or None if there's no run_dir or the write fails."""
    if not run_dir:
        return None
    snap = state.snapshot()
    token = time.strftime("%Y%m%d_%H%M%S") + "_" + secrets.token_hex(3)
    try:
        crashes_dir = ensure_subdir(run_dir, "crashes")      # never re-creates a gone run dir (`utils.run_dir`)
    except RunDirGoneError:
        state.add_event(f"🛑 [RunDir] the run dir {run_dir} is gone: the crash log is NOT saved (nothing re-creates "
                        "the dir)")
        return None
    path = os.path.join(crashes_dir, f"restart_err_{token}.txt")
    try:
        with open(path, "w", errors="replace") as f:
            f.write("# Gen3AI launcher crash log\n")
            f.write(f"# time     : {time.strftime('%Y-%m-%d %H:%M:%S')}\n")
            f.write(f"# exit code: {rc}\n")
            f.write(f"# pid      : {snap.pid}\n")
            f.write(f"# git      : {snap.initial_git_hash}\n")
            f.write(f"# run_dir  : {run_dir}\n")
            f.write(f"# last step: {snap.metrics_step:,}\n")
            f.write(f"# crash #  : {snap.crash_count}\n")
            f.write("# " + "-" * 62 + "\n")
            f.write("\n".join(snap.log_lines) + "\n")
        return path
    except Exception:
        return None


def _dump_logs_on_exit(run_dir: "str | None", state: LauncherState) -> None:
    """Finalize the persisted child log in the model dir and point the user to it. The
    child stdout is streamed to ``<run_dir>/launcher_child.log`` live (child.py), so the
    file is already complete — here we just append a session-end footer and print the path
    (flushing the in-memory scrollback as a fallback if streaming never wrote anything)."""
    path = child_log_path(run_dir)
    if not path:
        return
    if not os.path.isdir(run_dir):           # gone under the session: never re-created for a footer
        print(f"\n📄 [RunDir] the run dir {run_dir} is gone: no child log to finalize", file=sys.stderr)
        return
    try:
        snap = state.snapshot()
        had_stream = os.path.exists(path) and os.path.getsize(path) > 0
        with open(path, "a", errors="replace") as f:
            if not had_stream and snap.log_lines:
                f.write("\n".join(snap.log_lines) + "\n")
            f.write(f"===== session ended {time.strftime('%Y-%m-%d %H:%M:%S')} =====\n")
        print(f"\n📄 Full child log: {path}", file=sys.stderr)
        # The ring buffer above is the RECENT TAIL. Name the rotating copy too — an operator who
        # needs a count from before the ring wrapped has no way to learn it exists otherwise, and
        # that is exactly the read that went unrecoverable on 2026-09-06.
        full = child_full_log_path(run_dir)
        if full and os.path.exists(full):
            gens = 1 + sum(1 for n in range(1, 32) if os.path.exists(f"{full}.{n}"))
            print(f"📚 Untrimmed copy (rotating, {gens} file(s)): {full}"
                  + (f" + .1…{gens - 1}" if gens > 1 else ""), file=sys.stderr)
    except Exception:
        pass


def _print_exit_summary(run_dir: "str | None", state: LauncherState) -> None:
    snap = state.snapshot()
    lines = ["", "── Training session ended ──────────────────────────────────────"]
    if run_dir:
        lines.append(f"  Run folder : {run_dir}")
    lines.append(f"  Restarts   : {snap.restart_count}")
    if snap.crash_count:
        lines.append(f"  Crashes    : {snap.crash_count} (auto-restarted from checkpoint)")
    if snap.metrics_step:
        lines.append(f"  Last step  : {snap.metrics_step:,}")
    if "rollout/ep_rew_mean" in snap.metrics:
        lines.append(f"  Last reward: {snap.metrics['rollout/ep_rew_mean']:.2f}")
    if "time/fps" in snap.metrics:
        lines.append(f"  FPS        : {int(snap.metrics['time/fps']):,}")
    ckpt = find_latest_checkpoint(run_dir=run_dir)
    if ckpt:
        lines.append(f"  Last model : {ckpt}")
    print("\n".join(lines), file=sys.stderr)


@dataclass
class _SessionCtx:
    """Resolved, frontend-agnostic session config produced by :func:`_prepare_session`.

    Mirrors the locals the Rich ``run()`` computes before its ``with Live(...)`` block."""

    child_args: list
    child_env: dict
    train_script: str
    src_dir: str
    run_dir: str
    run_dir_box: list      # 1-element [run_dir]; updated as restarts re-derive run_dir
    session_start: float   # time.time() — floor for checkpoint discovery (min_mtime)
    interval_seconds: float
    grace_seconds: float
    pin: bool
    gpu_watch: object = None   # a `gpu_fault_gate.GpuWatch` for a CUDA launch, else None (no GPU-fault watch)


def _prepare_session(
    state: LauncherState,
    child_args: list,
    *,
    interval_hours: float,
    pin: bool,
    sync_to_main: bool,
    pin_commit: "str | None",
    grace_minutes: float,
    max_crash_restarts: int,
    allow_torch_switch: bool = False,
) -> _SessionCtx:
    """Worktree pin + run-dir resolution + initial events + at-exit handlers.

    Runs on the main thread *before* the Textual screen opens, so a pin failure can
    ``sys.exit`` with a clean error message instead of being swallowed by the TUI or
    raised uselessly inside a worker thread."""
    interval_seconds = interval_hours * 3600
    grace_seconds = max(0.0, grace_minutes * 60)
    child_env = _build_child_env()
    # Record the launcher's own invocation so the child can persist it into metadata.json
    # (launcher-managed runs write no command.txt). Carried across restarts via ctx.child_env.
    child_env["LAUNCHER_COMMAND"] = " ".join(sys.argv)
    if interval_hours > 0:
        child_env["LAUNCHER_RESTART_INTERVAL_SEC"] = str(interval_seconds)

    # Run dir FIRST: the pin decision needs it. Whether a `--model` resume is a same-run RESTART
    # (pin must not move) or a genuine FORK (--pin-commit wins) is decided by WHERE the resumed
    # checkpoint lives relative to the dir this launch writes into — so the dir has to be known
    # before the worktree is checked out. Resolution is filesystem-only; nothing here depends on
    # the worktree existing.
    #
    # Run dir: fresh → minted/named; a --run-name (or --exploiter) resume → FORK into a new dir
    # (init from --model, write here, never clobber the checkpoint's source dir); plain resume →
    # continue the checkpoint's own dir. (resolve_launch_run_dir documents all three.)
    try:
        # A `--model models/<run>/…` the cwd (a worktree) does not hold is the ARCHIVE's — anchored
        # first so the run dir derived from it, and everything downstream, sees the real path.
        child_args = archive_anchored_args(child_args)
        run_dir = resolve_launch_run_dir(child_args, time.strftime("%Y%m%d_%H%M%S"))
    except ValueError as e:
        # A FRESH launch into a dir that already holds a run is FATAL_CONFIG (3), and so is a run
        # dir the archive cannot hold (`RunArchiveError`: no archive, or inside a linked worktree's
        # own models/); the other run-dir refusals (a fork onto an existing run) keep exit 1.
        print(f"[launcher] ERROR: {e}", file=sys.stderr)
        sys.exit(getattr(e, "exit_code", 1))

    # Idempotent fork: if this fork dir ALREADY holds its own progress (a prior launch of this same
    # fork checkpointed), resume from THAT checkpoint rather than re-copying the source --model — so
    # a launcher-process restart / reboot / re-run of the launch command CONTINUES the fork in place
    # instead of discarding its progress. No-op on a first fork (keeps the source --model) and on a
    # plain resume (the restart loop owns that). See checkpoint.resolve_fork_resume_model.
    _fork_resume = resolve_fork_resume_model(child_args, run_dir)
    if _fork_resume is not None:
        child_args = _insert_or_replace_model_arg(child_args, _fork_resume)
        state.add_event(
            f"♻️  Fork {os.path.basename(run_dir)} already has progress — resuming in place from "
            f"{os.path.basename(_fork_resume)} (idempotent)")

    # INTERPRETER ↔ RUN SAFETY (owner 2026-09-30: torch 2.8 default, 2.5.1 legacy): a resume or
    # fork runs under the torch its run RECORDED — selected, or refused FATAL_CONFIG — decided ONCE
    # here, after the fork swap (the model is final) and before anything exists on disk, and held
    # for every restart of this session through child_env. `torch_runtime` has the rule.
    from main.launcher.torch_runtime import resolve_for_launch
    _torch = resolve_for_launch(_find_model_arg(child_args), allow_switch=allow_torch_switch)
    if _torch.refusal:
        print(f"[launcher] ERROR: {_torch.refusal}", file=sys.stderr)
        sys.exit(int(TrainExitCode.FATAL_CONFIG))
    child_env[PYTHON_ENV_VAR] = _torch.python

    # THE CUDA-VISIBILITY PREFLIGHT (`cuda_visibility_gate`): a `--device cuda` launch whose child env hides every GPU
    # (`CUDA_VISIBLE_DEVICES=""`, inherited from a CPU-only chain) dies at the child's start. Read from the env the child
    # will get (`child_env`, final here), no CUDA touched; FATAL_CONFIG before the pin, worktree and run dir exist.
    from main.launcher.checkpoint import _peek_arg as _peek
    from main.launcher.cuda_visibility_gate import verdict_for_launch as _cuda_verdict_for_launch
    _cuda = _cuda_verdict_for_launch(_peek(child_args, "--device"), child_env)
    if _cuda.refused:
        print(f"[launcher] ERROR: {_cuda.reason}", file=sys.stderr)
        sys.exit(int(TrainExitCode.FATAL_CONFIG))

    # THE GPU-FAULT PREFLIGHT (`gpu_fault_gate`, 2026-11-28): a CUDA launch onto a card `utils.gpu_health` calls faulted,
    # or while the durable GPU-fault marker stands, is refused with the launcher's own LAUNCHER_GPU_FAULT (10), not
    # FATAL_CONFIG: a chain must tell a sick card from a bad argv. The same launch gets the supervisor's GpuWatch.
    from main.launcher import gpu_fault_gate
    _gpu = gpu_fault_gate.verdict_for_launch(_peek(child_args, "--device"), debug="--debug" in child_args)
    for _l in _gpu.lines():
        state.add_event(_l)
    if _gpu.refused:
        for _l in _gpu.lines():
            print(f"[launcher] ERROR: {_l}", file=sys.stderr)
        sys.exit(LAUNCHER_GPU_FAULT)
    gpu_watch = gpu_fault_gate.GpuWatch() if _gpu.applies else None

    # THE DISK-SPACE PREFLIGHT (`utils.disk_guard`): the same verdict the trainer reaches at its own
    # startup and `--dry-run` prints, asked HERE — before the pin, the worktree, the run dir — so it also
    # guards a PINNED child whose trainer predates the guard. FATAL_CONFIG, nothing left behind.
    from main.launcher.disk_gate import verdict_for_launch as _disk_verdict_for_launch
    _disk = _disk_verdict_for_launch(child_args, run_dir)
    state.add_event(_disk.lines()[0])        # the verdict line; the arithmetic prints on a refusal / --dry-run
    if _disk.refused:
        print("[launcher] ERROR: not enough free disk for this run (utils.disk_guard):", file=sys.stderr)
        for _l in _disk.lines():
            print(f"[launcher]   {_l}", file=sys.stderr)
        sys.exit(int(TrainExitCode.FATAL_CONFIG))

    # THE SUBMODULE PREFLIGHT (`utils.showdown_deps`, `submodule_gate`): the child's team validation `require`s
    # `deps/pokemon-showdown`, which the pinned worktree gets as a LINK to THIS checkout's submodule - so a launch from
    # a checkout whose submodule is not initialised / built dies minutes in ("Cannot find module"). Asked HERE, before
    # the pin, the worktree and the run dir exist, for the same reason as the disk question above: FATAL_CONFIG, the
    # fix named, nothing left behind. Never advisory - a pinned child's trainer cannot make this check itself.
    from main.launcher.submodule_gate import verdict_for_launch as _deps_verdict_for_launch
    _deps = _deps_verdict_for_launch(pin=pin, repo_root=get_repo_root() if pin else None)
    if _deps.refused:
        print("[launcher] ERROR: the child cannot validate teams from this checkout's deps/pokemon-showdown "
              "(utils.showdown_deps):", file=sys.stderr)
        for _l in _deps.lines():
            print(f"[launcher]   {_l}", file=sys.stderr)
        sys.exit(int(TrainExitCode.FATAL_CONFIG))
    state.add_event(_deps.lines()[0])        # the verdict line (✓ ...)

    # THE RECORDED RECIPE (2026-10-14 fork-recipe fix): every UNTYPED recipe knob of a `--model` launch (a fork, a
    # restart, a fork's resume) is restored from the record of the run that WROTE the checkpoint and passed to the
    # child TYPED — after the fork swap (the model is final) and the three preflights, before the pin and its parser check (which then
    # validate the argv the child really receives). A child pinned to a commit from before the fix would otherwise
    # train the PARSER's recipe (`--n-envs` 32, `--self-play` False, …). A knob with no record REFUSES by name.
    from main.train.recipe_surface import RecipeRecordError, materialize_recorded_recipe
    try:
        child_args, _materialized = materialize_recorded_recipe(child_args, run_dir)
    except RecipeRecordError as e:
        print(f"[launcher] ERROR: {e}", file=sys.stderr)
        sys.exit(int(TrainExitCode.FATAL_CONFIG))
    if _materialized:
        state.add_event(f"♻️  recipe: {len(_materialized)} untyped knob(s) restored from the record and passed "
                        "TYPED: " + "  ".join(f"{d}={v!r}" for d, v, _s in _materialized))

    #: Set below once the pin is resolved: True when the child will run a commit that is NOT this
    #: tree's HEAD, which makes the arch-surface comparison informational (see the gate's docstring).
    pinned_differs = False

    def _recipe_surface_gate() -> None:
        """K10(a) THE RECIPE SURFACE — the ARCH gate's twin, at the same last stop (it runs first
        inside `_arch_surface_gate`), from the same `main.checkargs.check`. A FRESH argv whose
        recipe differs from the mirror on a knob it did not TYPE is refused before anything exists.
        """
        from main.train import recipe_surface
        rep = recipe_surface.report_for_child_argv(child_args, advisory=pinned_differs)
        if rep is None:
            return
        if rep.fresh or rep.diffs:
            for line in recipe_surface.report_lines(rep):
                state.add_event(line)
        if not rep.refuses:
            return
        print("[launcher] ERROR: this FRESH run's TRAINING RECIPE differs from "
              "designs/production_config.json on untyped knob(s): "
              f"{', '.join(d.flag for d in rep.silent)}. Pass --arch production, type the value "
              f"you mean, or {recipe_surface.ALLOW_FLAG}.", file=sys.stderr)
        for line in recipe_surface.report_lines(rep):
            print(f"[launcher]   {line}", file=sys.stderr)
        sys.exit(int(TrainExitCode.FATAL_CONFIG))

    def _arch_surface_gate() -> None:
        """THE ARCH SURFACE (gen3_arch_surface_guard_v1, 2026-09-06) — "is this the architecture
        you meant?", asked at launch instead of at the next `pytest` run.

        Called at the LAST point before anything is created — immediately before
        `_create_run_worktree` on the pinned path, and before the `makedirs` on `--no-pin` — so a
        refusal leaves no worktree, no run dir and no child. It is deliberately AFTER the pin
        decision and the pinned-parser check: those say the command cannot launch at all, which a
        reader must see before a question about the command's INTENT.

        ONE function serves this, `--dry-run` and `python -m main.checkargs`
        (`arch_surface.report`); three copies of a guard is three things to keep in step.
        """
        _recipe_surface_gate()
        rep = arch_surface.report_for_child_argv(child_args, advisory=pinned_differs)
        if rep is None:
            return                       # an argv that does not parse — reported by its own path
        if rep.fresh or rep.diffs:
            for line in arch_surface.report_lines(rep):
                state.add_event(line)
        if not rep.refuses:
            return
        print("[launcher] ERROR: this FRESH run's architecture differs from "
              f"designs/production_config.json on {len(rep.diffs)} key(s). Pass "
              f"--arch production to apply the production surface, or {arch_surface.ALLOW_FLAG} "
              "to assert the drift is deliberate.", file=sys.stderr)
        for line in arch_surface.report_lines(rep):
            print(f"[launcher]   {line}", file=sys.stderr)
        sys.exit(int(TrainExitCode.FATAL_CONFIG))

    # …and the fork swap happens BEFORE the pin decision, deliberately: once a fork has its own
    # progress the re-launch IS a restart of that fork, so `--pin-commit` must be checked against
    # the fork's own checkpoint rather than against the source it was originally forged from.
    pin_decision = None
    if pin:
        repo_root = get_repo_root()
        # Prunes only worktrees whose OWNER PROCESS IS DEAD; a live run's tree is kept and
        # the skip is announced (2026-09-05: an unconditional prune deleted a live run's
        # worktree). Events, not stdout — the screen is not up yet but the sink echoes.
        _prune_stale_launcher_worktrees(repo_root, report=state.add_event)
        model_path = _find_model_arg(child_args)
        try:
            pin_decision = resolve_pin(
                model_path=model_path,
                run_dir=run_dir,
                pin_commit=pin_commit,
                sync_to_main=sync_to_main,
                repo_root=repo_root,
            )
        except PinRefused as e:
            print(f"[launcher] ERROR: {e}", file=sys.stderr)
            sys.exit(e.exit_code)
        pin_hash = pin_decision.sha

        # AN ARGV IS VALIDATED BY THE PARSER OF THE TREE THAT WILL RUN IT. The child parses with
        # the PINNED commit's parser, so when the pin is not HEAD that is the only parser whose
        # verdict means anything — a flag whose ARITY changed is invisible to any presence check
        # against the current tree (2026-09-05: `--hp-type-belief` took a value at b13b30b2 and is
        # deleted today, so argparse abbreviation-matched it onto `--hp-type-belief-coef`).
        # Checked BEFORE the worktree is created: a refusal here costs nothing, while the same
        # refusal from the child costs ~40 s and leaves a run dir behind.
        pinned_differs = differs_from_head(pin_hash, repo_root)
        if pinned_differs:
            # Validate the argv the CHILD receives, `--run-dir` and all — the launcher injects it
            # a few lines below, and an argv checked without it is not the argv that runs.
            checked_argv = _insert_or_replace_run_dir_arg(child_args, run_dir)
            report = pinned_parser_check(pin_hash, checked_argv, repo_root)
            # `--allow-low-disk` is the LAUNCHER's to honour when the pinned trainer has no such flag
            # (its disk preflight ran above): drop it from what the pinned child receives.
            from main.launcher.disk_gate import consume_if_absent_at_pin
            from main.launcher.disk_gate import strip_opt_out as strip_disk_opt_out
            checked_argv, _consumed = consume_if_absent_at_pin(checked_argv, report)
            if _consumed:
                child_args = strip_disk_opt_out(child_args)
                state.add_event("ℹ️  --allow-low-disk consumed by the launcher (the pinned trainer "
                                f"@{pin_hash[:8]} predates the disk guard; the launcher's preflight above "
                                "is its guard)")
                report = pinned_parser_check(pin_hash, checked_argv, repo_root)
            for line in report_lines(report, checked_argv):
                state.add_event(line)
            if refuses(report, checked_argv):
                print(f"[launcher] ERROR: the argv does not parse against the PINNED commit "
                      f"{pin_hash[:8]} — the child would crash at startup.", file=sys.stderr)
                for line in fatal_findings(report, checked_argv):
                    print(f"[launcher]   {line}", file=sys.stderr)
                sys.exit(int(TrainExitCode.FATAL_CONFIG))

        _arch_surface_gate()           # last stop before anything exists on disk

        try:
            train_script, src_dir, worktree_cleanup = _create_run_worktree(pin_hash, run_dir)
        except RuntimeError as e:
            sys.exit(f"[launcher] ERROR: {e}")
        atexit.register(worktree_cleanup)
        state.initial_git_hash = pin_hash[:8]
        child_env["LAUNCHER_GIT_HASH"] = pin_hash
        # Provenance: WHICH of the four sources chose this pin, so a run's metadata says whether
        # its commit was named on the command line or inherited from a checkpoint / HEAD.
        child_env["LAUNCHER_PIN_SOURCE"] = pin_decision.source
    else:
        train_script, src_dir = _TRAIN_SCRIPT, _SRC_DIR
        state.initial_git_hash = _git_hash()
        _arch_surface_gate()           # the --no-pin path's own last stop, before the makedirs
    # The run root's one creation (`utils.run_dir.create_run_root`); a same-run resume requires it instead.
    try:
        create_run_root(run_dir, resume=is_same_run_checkpoint(_find_model_arg(child_args) or "", run_dir))
    except RunDirGoneError as e:
        print(f"[launcher] ERROR: [RunDir] {e}", file=sys.stderr)
        sys.exit(exit_code_for(e))            # FATAL_CONFIG (3), mapped by name
    child_args = _insert_or_replace_run_dir_arg(child_args, run_dir)

    state.run_dir = run_dir

    if interval_hours > 0:
        state.add_event(f"🚀 Starting — restart every {interval_hours:.1f}h")
    else:
        state.add_event("🚀 Starting — single run (no restart)")

    # Which interpreter the child will run under, and WHY (`torch_runtime`). Announced because
    # the default follows the launcher's own process (sys.executable): if the launcher was started
    # from the wrong environment, every child inherits that, and this line is where it shows.
    state.add_event(f"🐍 Interpreter: {_torch.python} (torch {_torch.torch}) — {_torch.how}")
    if _torch.required is not None:
        state.add_event(f"   ↳ run torch {_torch.required} ({_torch.required_source})")

    # In-process BattleStream transport for training AND eval — no Showdown server (deletion pass P11
    # removed the websocket branch and `--showdown-port`: nothing HEAD's trainer accepts connects to one).
    state.add_event("🌉 Transport: in-process bridge [rust] (no Showdown server)")

    if pin:
        if pin_decision is not None and pin_decision.source == "pin_commit":
            state.add_event(f"📌 --pin-commit {pin_commit} → {pin_decision.sha}")
            if pin_decision.subject:
                state.add_event(f"   ↳ {pin_decision.subject}")
        elif sync_to_main and _find_model_arg(child_args):
            state.add_event(
                f"🔄 --sync-to-main: pinned to current HEAD {state.initial_git_hash} "
                f"(ignoring checkpoint's original hash)"
            )
        else:
            state.add_event(f"📌 Pinned to {state.initial_git_hash} (isolated worktree)")
    else:
        state.add_event(f"--no-pin: running from current tree ({state.initial_git_hash})")

    run_dir_box: list = [run_dir]
    atexit.register(lambda: _print_exit_summary(run_dir_box[0], state))
    # atexit runs LIFO, so this fires before the exit-summary print above.
    atexit.register(lambda: _dump_logs_on_exit(run_dir_box[0], state))

    return _SessionCtx(
        child_args=child_args,
        child_env=child_env,
        train_script=train_script,
        src_dir=src_dir,
        run_dir=run_dir,
        run_dir_box=run_dir_box,
        session_start=time.time(),
        interval_seconds=interval_seconds,
        grace_seconds=grace_seconds,
        pin=pin,
        gpu_watch=gpu_watch,
    )


def _supervise(
    state: LauncherState,
    cmd_q: queue.Queue,
    ctx: _SessionCtx,
    *,
    interval_hours: float,
    grace_minutes: float,
    max_crash_restarts: int,
    on_tick=None,
    shutdown: "threading.Event | None" = None,
    proc_box: "list | None" = None,
    window=None,
) -> int:
    """The restart/child-supervision loop — mirror of ``run.py`` lines 244-419.

    Returns the process exit code instead of calling ``sys.exit`` (it runs in a worker
    thread). ``on_tick(snapshot)`` marks where Rich would repaint (Textual passes ``None``
    and renders on its own timer). ``shutdown``/``proc_box`` support frontend-driven
    teardown so an abnormal app exit never orphans the child. ``window`` (a
    ``gpu_window.controller.WindowController``, only with ``--gpu-window``) pauses the run for a
    GPU window: see ``designs/launcher/gpu_window.md``."""
    child_args = ctx.child_args
    child_env = ctx.child_env
    train_script = ctx.train_script
    src_dir = ctx.src_dir
    run_dir = ctx.run_dir
    run_dir_box = ctx.run_dir_box
    session_start = ctx.session_start
    interval_seconds = ctx.interval_seconds
    grace_seconds = ctx.grace_seconds

    def _tick() -> None:
        if on_tick is not None:
            on_tick(state.snapshot())

    consecutive_fast_crashes = 0
    cuda_leak_stops = 0   # FATAL_CUDA_LEAK exits this session (restarted up to CUDA_LEAK_RESTART_CAP)

    while True:
        if shutdown is not None and shutdown.is_set():
            return 0  # don't launch a fresh child while tearing down

        if state.restart_count > 0:
            current_hash = _git_hash()
            if current_hash != state.initial_git_hash:
                if ctx.pin:
                    state.add_event(
                        f"ℹ️  main diverged to {current_hash} — pinned worktree unaffected"
                    )
                else:
                    state.add_event(
                        f"ℹ️  main diverged to {current_hash} — next restart uses new code"
                    )

        proc = _launch_child(child_args, child_env, state, train_script, src_dir)
        if proc_box is not None:
            proc_box[:] = [proc]
        state.add_event(f"✅ Child PID {proc.pid} started")

        deadline = state.run_start + interval_seconds if interval_hours > 0 else float("inf")
        state.deadline = deadline

        flags = _PollFlags()
        deadline_announced = False
        window_req = None            # the GPU window this child is being paused for (T46)
        window_sigterm_epoch = 0.0

        while True:
            _tick()

            now = time.monotonic()
            remaining = deadline - now

            # Frontend-requested teardown (abnormal app exit / ctrl-c): treat as a quit.
            if shutdown is not None and shutdown.is_set() and not flags.quit_requested:
                flags.quit_requested = True
                state.add_event("👋 Shutting down — waiting for child to save…")
                if not flags.sigterm_sent:
                    try:
                        os.kill(proc.pid, signal.SIGTERM)
                    except ProcessLookupError:
                        pass
                    flags.mark_sigterm()

            # The child stops itself at the next rollout boundary once the interval
            # elapses; the launcher only hard-kills as a fallback after a grace overrun.
            if interval_hours > 0 and not deadline_announced and remaining <= 0:
                state.add_event(
                    f"⏳ {interval_hours:.1f}h elapsed — waiting for child to reach rollout boundary…"
                )
                deadline_announced = True

            if not flags.sigterm_sent and remaining <= -grace_seconds and interval_hours > 0:
                state.add_event(
                    f"⏰ Child overran by {grace_minutes:.0f}m past deadline — forcing restart"
                )
                try:
                    os.kill(proc.pid, signal.SIGTERM)
                except ProcessLookupError:
                    pass
                flags.mark_sigterm()
                flags.forced_restart = True

            if (flags.sigterm_sent and not flags.sigkill_sent
                    and now - flags.sigterm_at >= KILL_GRACE_SECONDS):
                state.add_event(
                    f"💀 Child ignored SIGTERM for {KILL_GRACE_SECONDS:.0f}s — SIGKILL"
                )
                try:
                    os.kill(proc.pid, signal.SIGKILL)
                except ProcessLookupError:
                    pass
                flags.mark_sigkill()

            # THE GPU-FAULT WATCH (`gpu_fault_gate`): the probe every few minutes. A FAULT SIGKILLs the child (a SIGTERM
            # would ask it for one more save off the faulted card) and the launcher exits 10 once it is reaped.
            if ctx.gpu_watch is not None and flags.gpu_fault is None and ctx.gpu_watch.due():
                _gpu_fault_check(ctx, state, flags, proc, run_dir, "periodic check while the child runs")

            # THE REAP BOUND: a child still alive this long after its SIGKILL is stuck in the kernel (a GPU driver
            # teardown, 2026-11-28): stop waiting on it, leave the PID behind, and say so.
            if flags.sigkill_sent and now - flags.sigkill_at >= _gpu_unreapable_after():
                if window_req is not None:
                    window.abandon(window_req, "the child cannot be reaped")
                return _unreapable_child(ctx, state, flags, proc, proc_box, run_dir)

            # T46: a GPU window whose trigger epoch has come pauses the run exactly as a quit stops it
            # (SIGTERM → the child saves at its next safe point and exits INTERRUPTED); the launcher stays.
            # Not before the child's first rollout report: until then its stop handlers may not be
            # installed, and a SIGTERM kills it unsaved (rc -15 → a needless HOLD).
            if (window is not None and window_req is None and not flags.sigterm_sent
                    and state.child_has_reported()):
                window_req = window.due()
                if window_req is not None:
                    try:
                        os.kill(proc.pid, signal.SIGTERM)
                    except ProcessLookupError:
                        pass
                    flags.mark_sigterm()
                    window_sigterm_epoch = flags.sigterm_epoch

            poll_timeout = 0.5
            try:
                proc.wait(timeout=poll_timeout)
                break
            except subprocess.TimeoutExpired:
                pass

            # The Textual app handles view navigation + the confirm overlays itself (instant,
            # event-loop); it only sends us child-control chars (r/c/p/s/f via _dispatch_command,
            # `f` arriving only after its own confirm) and the "__quit__" sentinel once the user
            # has confirmed quit.
            while not cmd_q.empty():
                ch = cmd_q.get_nowait()
                if ch == "__quit__":
                    flags.quit_requested = True
                    state.add_event("👋 Quit requested — waiting for child to save…")
                    if not flags.sigterm_sent:
                        try:
                            os.kill(proc.pid, signal.SIGTERM)
                        except ProcessLookupError:
                            pass
                        flags.mark_sigterm()
                else:
                    _dispatch_command(ch, proc, state, flags, deadline, interval_hours)

        proc.wait()
        _tick()

        rc = proc.returncode

        # Every child exit (a crash, an interval restart, a window pause, a quit, the end) asks the GPU-fault probe
        # first: no restart is ever spawned onto a card it calls faulted.
        if ctx.gpu_watch is not None and flags.gpu_fault is None:
            _gpu_fault_check(ctx, state, flags, None, run_dir, f"after the child exited {rc}")
        if flags.gpu_fault is not None:
            if window_req is not None:
                window.abandon(window_req, "a GPU fault")
            return _gpu_fault_stop(state, flags, run_dir, rc)

        if window_req is not None and (rc == TrainExitCode.COMPLETE or flags.quit_requested):
            window.abandon(window_req, "the run completed before the pause" if rc == TrainExitCode.COMPLETE
                           else "the launcher is quitting")
            window_req = None

        if rc == TrainExitCode.COMPLETE:
            state.add_event("✅ Training complete — all steps done")
            _tick()
            time.sleep(1)
            return 0

        if flags.quit_requested:
            # A quit is "complete" only when the child made the stop's save (INTERRUPTED); anything else is
            # an UNSAVED stop with its own exit code, never 0.
            why = _unsaved_reason(rc, state.snapshot().log_lines, run_dir, flags.sigterm_epoch)
            if why:
                code = _unsaved_stop(run_dir, state, rc, "quit", why)
            else:
                state.add_event("👋 Quit complete.")
                code = 0
            _tick()
            time.sleep(1)
            return code

        # T46: the child stopped for a GPU window — run it (GO, the guest, DONE; or a HOLD) with the
        # launcher alive, then fall through to the ordinary same-run RESTART below (same pin, same command,
        # the RESUME role). A child that did not stop cleanly HOLDS inside `run_window`.
        window_resumed = False
        if window_req is not None:
            outcome = window.run_window(window_req, rc, window_sigterm_epoch,
                                        should_quit=lambda: _window_should_quit(cmd_q, shutdown, state))
            if outcome == "quit":
                # A window that HELD because the paused child did not stop cleanly ends, on a quit, as the
                # unsaved stop it was.
                why = _unsaved_reason(rc, state.snapshot().log_lines, run_dir, flags.sigterm_epoch)
                if why:
                    code = _unsaved_stop(run_dir, state, rc, "quit during a GPU window", why)
                else:
                    state.add_event("👋 Quit complete (during a GPU window).")
                    code = 0
                _tick()
                return code
            window_resumed = True
            if ctx.gpu_watch is not None:      # the guest had the card: ask again before the restart lands on it
                _gpu_fault_check(ctx, state, flags, None, run_dir, "after the GPU window's guest")
                if flags.gpu_fault is not None:
                    return _gpu_fault_stop(state, flags, run_dir, rc)

        # K6's CUDA memory trend STOPPED the child (`CudaMemoryLeakError`): it checkpointed
        # (`final_model_exception.zip`) before exiting, and a fresh process clears a leak, so RESTART
        # from that checkpoint — loudly, at most CUDA_LEAK_RESTART_CAP times this session; the next
        # one is a reproducible leak that wants a human, and the launcher stops for good.
        leak_restart = False
        if rc == int(TrainExitCode.FATAL_CUDA_LEAK):
            cuda_leak_stops += 1
            state.crash_count += 1
            err_path = _save_crash_log(run_dir, state, rc)
            saved = (f" — saved {os.path.join('crashes', os.path.basename(err_path))}"
                     if err_path else "")
            found = [s for s in (l.strip() for l in state.snapshot().log_lines)
                     if "CUDA MEMORY LEAK" in s][-1:]
            if cuda_leak_stops > CUDA_LEAK_RESTART_CAP:
                state.add_event(f"🛑 CUDA memory leak STOP #{cuda_leak_stops} — over the cap of "
                                f"{CUDA_LEAK_RESTART_CAP} restarts this session: a reproducible leak, "
                                f"will NOT restart{saved}")
                for line in found:
                    state.add_event(f"   {line[:300]}")
                _tick()
                time.sleep(2)
                atexit.register(_print_crash_log, state.snapshot().log_lines)
                return rc
            state.add_event(f"⚠️  CUDA memory leak STOP #{cuda_leak_stops} of "
                            f"{CUDA_LEAK_RESTART_CAP} restartable — RESTARTING from the checkpoint "
                            f"the trainer saved{saved}")
            for line in found:
                state.add_event(f"   {line[:300]}")
            leak_restart = True

        # A non-recoverable config/architecture error (checkpoint arch-family mismatch,
        # vf_coef / reward-config drift): restarting would deterministically hit the SAME
        # error, so give up immediately with the reason on-screen rather than burning the
        # crash circuit-breaker and forcing the user to open the logs to find out why.
        fatal_reason = None if leak_restart else _fatal_config_reason(rc, state.snapshot().log_lines)
        # A stop the LAUNCHER started to restart the child (an overrun's fallback SIGTERM, the `r` key) whose child
        # then ended in the FATAL_CONFIG class (exit 3, or a FATAL signature at any code) is an UNSAVED stop (9),
        # as a quit's is (6183d2249): the launcher cannot tell a real config defect from a FATAL its own SIGTERM
        # caused (rb_b1c_s5101, 207aa0ae3), so it does not restart either way, and does not report the run as a
        # config error a restart would replay: the run stands at `latest.txt`. The other FATAL codes (4, 5, 7, 8)
        # name a defect of their own and keep their code.
        restart_stop = flags.forced_restart or flags.restart_requested
        if (fatal_reason and restart_stop and rc not in _OWN_FATAL_CODES):
            how = "overrun restart" if flags.forced_restart else "restart"
            state.crash_count += 1
            code = _unsaved_stop(run_dir, state, rc, how, _unsaved_reason(rc, state.snapshot().log_lines))
            # the give-up phrase the watchers key on (`scripts/ops/watch_run.sh` GIVEUP_RE): a quit is the
            # operator's stop and carries none, this one is the launcher giving up
            state.add_event("   will NOT restart: a FATAL after the launcher's own SIGTERM may be a config defect "
                            "or the stop's doing; resume from the checkpoint above by hand once read")
            _tick()
            time.sleep(2)
            return code
        if fatal_reason:
            state.crash_count += 1
            err_path = _save_crash_log(run_dir, state, rc)
            saved = (
                f" — saved {os.path.join('crashes', os.path.basename(err_path))}" if err_path
                else ""
            )
            kind = ("Non-finite learner" if rc == int(TrainExitCode.FATAL_NONFINITE)
                    else "Starved supply" if rc == int(TrainExitCode.FATAL_SUPPLY)
                    else "Live parse panic" if rc == int(TrainExitCode.FATAL_LIVE_PARSE)
                    else "Disk full (guard)" if rc == int(TrainExitCode.FATAL_DISK)
                    else "Fatal config error")
            state.add_event(f"🛑 {kind} — will NOT restart{saved}")
            for line in fatal_reason:
                state.add_event(f"   {line}")
            _tick()
            time.sleep(2)
            atexit.register(_print_crash_log, state.snapshot().log_lines)
            return rc

        # An INTENDED restart (user 'r' or launcher force-kill) recovers regardless of the
        # exit code; a self-crash (unintended non-INTERRUPTED exit) auto-restarts from the
        # last checkpoint, guarded by the consecutive-rapid-crash circuit-breaker.
        intended_restart = flags.forced_restart or flags.restart_requested or leak_restart or window_resumed
        crashed = not intended_restart and rc != TrainExitCode.INTERRUPTED

        if crashed:
            state.crash_count += 1
            err_path = _save_crash_log(run_dir, state, rc)
            ran_for = time.monotonic() - state.run_start
            if ran_for < _FAST_CRASH_SECONDS:
                consecutive_fast_crashes += 1
            else:
                consecutive_fast_crashes = 0  # made progress → treat as transient
            saved = (
                f" — saved {os.path.join('crashes', os.path.basename(err_path))}" if err_path
                else " — crash-log capture failed"
            )
            state.add_event(f"🛑 Child crashed (exit {rc}){saved} · crash #{state.crash_count}")
            if max_crash_restarts > 0 and consecutive_fast_crashes >= max_crash_restarts:
                state.add_event(
                    f"🛑 {consecutive_fast_crashes} rapid crashes in a row "
                    f"(< {int(_FAST_CRASH_SECONDS / 60)}m each) — giving up"
                )
                _tick()
                time.sleep(2)
                atexit.register(_print_crash_log, state.snapshot().log_lines)
                return rc
        else:
            consecutive_fast_crashes = 0

        if interval_hours <= 0 and not intended_restart and not crashed:
            return 0

        if not os.path.isdir(run_dir):
            # Deleted or moved aside under the session: a restart would resume nothing and re-create the dir (the
            # child makes its run dir at startup). The launcher stops with FATAL_CONFIG (3), the code a child's own
            # `RunDirGoneError` maps to.
            state.add_event(f"🛑 [RunDir] FATAL: the run dir {run_dir} is gone — will NOT restart into it")
            _tick()
            time.sleep(2)
            return int(TrainExitCode.FATAL_CONFIG)
        checkpoint = find_latest_checkpoint(run_dir=run_dir, min_mtime=session_start)
        if checkpoint is None:
            state.add_event(f"🛑 {no_checkpoint_reason(run_dir)}")
            _tick()
            time.sleep(2)
            # A crash with nothing to resume from is genuinely fatal — propagate the
            # child's exit code and dump its output, rather than masking it as exit 1.
            if crashed:
                atexit.register(_print_crash_log, state.snapshot().log_lines)
                return rc
            return 1

        # checkpoint may be <run>/checkpoints/checkpoint_*.zip → strip checkpoints/ so
        # run_dir is the run root (not the subdir) for the TUI badge + child --run-dir.
        run_dir = run_dir_for_checkpoint(checkpoint)
        run_dir_box[0] = run_dir
        state.run_dir = run_dir
        if crashed:
            state.add_event(
                f"♻️  Auto-restart #{state.restart_count + 1} after crash "
                f"from {os.path.basename(checkpoint)}"
            )
        else:
            state.add_event(f"✅ Restarting from {os.path.basename(checkpoint)}")
        # Built from the RESUME role: every FRESH-only flag the trainer refuses beside --model
        # (`--arch production`) is stripped, or the restart dies on it (2026-09-26).
        child_args, stripped = resume_child_args(child_args, checkpoint, run_dir)
        if window_resumed:
            window.mark_resumed(window_req, checkpoint)
        if stripped:
            state.add_event(
                f"✂️  Resume argv: dropped FRESH-only {', '.join(sorted(set(stripped)))} "
                f"(inherited from the run's model_config.json)")
        state.restart_count += 1
        state.view_mode = "dashboard"


def _gpu_unreapable_after() -> float:
    from main.launcher.gpu_fault_gate import UNREAPABLE_AFTER_S
    return UNREAPABLE_AFTER_S


def _gpu_fault_check(ctx: _SessionCtx, state: LauncherState, flags: _PollFlags, proc, run_dir: str,
                     cause: str) -> None:
    """Ask the probe; on a FAULT write the marker, show the banner, and SIGKILL a live ``proc``."""
    from main.launcher.gpu_fault_gate import record_fault
    report = ctx.gpu_watch.check()
    if not report.fault:
        return
    flags.gpu_fault = record_fault(report, cause=cause, run_dir=run_dir,
                                   child_pid=None if proc is None else proc.pid)
    for line in flags.gpu_fault:
        state.add_event(line)
    if proc is not None and not flags.sigkill_sent:
        state.add_event(f"💀 GPU fault — SIGKILL child PID {proc.pid} (no save off a faulted card)")
        try:
            os.kill(proc.pid, signal.SIGKILL)
        except ProcessLookupError:
            pass
        flags.mark_sigkill()


def _print_banner(lines: list) -> None:
    print("\n" + "\n".join(lines), file=sys.stderr, flush=True)


def _gpu_fault_stop(state: LauncherState, flags: _PollFlags, run_dir: str, rc: int) -> int:
    state.crash_count += 1
    err_path = _save_crash_log(run_dir, state, rc)
    saved = f" — saved {os.path.join('crashes', os.path.basename(err_path))}" if err_path else ""
    state.add_event(f"🛑 GPU FAULT — the child exited {rc}; will NOT restart{saved} — launcher exit "
                    f"{LAUNCHER_GPU_FAULT}")
    atexit.register(_print_crash_log, state.snapshot().log_lines)
    atexit.register(_print_banner, list(flags.gpu_fault))   # LIFO: the banner prints first
    time.sleep(2)
    return LAUNCHER_GPU_FAULT


def _unreapable_child(ctx: _SessionCtx, state: LauncherState, flags: _PollFlags, proc, proc_box: "list | None",
                      run_dir: str) -> int:
    """The child survived its SIGKILL past the reap bound: exit without it (10 on a GPU fault, else 11)."""
    if ctx.gpu_watch is not None and flags.gpu_fault is None:
        _gpu_fault_check(ctx, state, flags, None, run_dir, "the child did not die after SIGKILL")
    code = LAUNCHER_GPU_FAULT if flags.gpu_fault is not None else LAUNCHER_CHILD_UNREAPABLE
    lines = [f"🛑 Child PID {proc.pid} is still alive {_gpu_unreapable_after():.0f}s after SIGKILL — stuck in the "
             "kernel (a GPU driver teardown, most likely). The launcher will NOT wait on it and will NOT restart; "
             f"the PID is left behind (a GPU reset or a reboot reaps it) — launcher exit {code}"]
    for line in lines:
        state.add_event(line)
    if proc_box is not None:
        proc_box[:] = []      # `_reap` must not wait on it again
    atexit.register(_print_banner, lines + list(flags.gpu_fault or ()))
    time.sleep(2)
    return code


def _window_should_quit(cmd_q: queue.Queue, shutdown: "threading.Event | None",
                        state: LauncherState) -> bool:
    """While a GPU window holds the run paused: True once the operator quits (``q``→``y``, ctrl-c, a
    signal). Other child-control keys have no child to act on and are reported, not queued."""
    if shutdown is not None and shutdown.is_set():
        return True
    while not cmd_q.empty():
        ch = cmd_q.get_nowait()
        if ch == "__quit__":
            return True
        if ch in ("r", "c", "f"):
            state.add_event(f"⏸ key {ch!r} ignored: the run is paused for a GPU window (no child)")
    return False


def _reap(proc_box: "list | None", grace: float = KILL_GRACE_SECONDS) -> None:
    """Teardown safety net: ensure the child is dead before the process exits.

    Normal quit (q→y) already SIGTERMs + reaps inside ``_supervise``; this covers an
    abnormal app exit (ctrl-c handled by Textual, terminal closed) where the supervisor
    worker may still be blocked in ``proc.wait``. SIGTERM (give the child time to save its
    checkpoint), then SIGKILL. Reaping the child also unblocks the worker's ``proc.wait``
    so the interpreter can shut its non-daemon worker thread down cleanly.

    The grace is the supervisor's own ``KILL_GRACE_SECONDS`` (P10-A2; it was 10 s): the child saves only
    at its next SAFE POINT (`main.train.deferred_abort`), up to an update away, so a shorter grace
    here SIGKILLed a child mid-update and lost everything since its last periodic checkpoint."""
    if not proc_box:
        return
    proc = proc_box[0]
    try:
        if proc.poll() is not None:
            return   # already exited (clean q→y path reaped it) — nothing to wait on
        # The screen is down by now, so narrate the wait on stderr — otherwise it looks
        # like a silent freeze while the child saves its checkpoint.
        print("\n⏳ Stopping — waiting for the training child to save its checkpoint…",
              file=sys.stderr, flush=True)
        try:
            os.kill(proc.pid, signal.SIGTERM)
        except ProcessLookupError:
            return
        start = time.monotonic()
        last_note = start
        while time.monotonic() - start < grace:
            try:
                proc.wait(timeout=1)
                print(f"✅ Child stopped ({time.monotonic() - start:.0f}s).",
                      file=sys.stderr, flush=True)
                return
            except subprocess.TimeoutExpired:
                now = time.monotonic()
                if now - last_note >= 10.0:     # narrate every ~10 s, not every second
                    last_note = now
                    print(f"   …waiting for its next safe point / save ({now - start:.0f}s of {grace:.0f}s)",
                          file=sys.stderr, flush=True)
        print(f"⚠ Child didn't stop within {grace:.0f}s — forcing kill (no checkpoint from this stop).",
              file=sys.stderr, flush=True)
        try:
            os.kill(proc.pid, signal.SIGKILL)
        except ProcessLookupError:
            return
        try:
            proc.wait(timeout=5)
        except subprocess.TimeoutExpired:
            pass
    except Exception:
        pass


#: How long `run()` waits, after an ABNORMAL app exit, for the supervisor's verdict on the child `_reap` just
#: stopped: the child's own stop bound plus slack for the classification.
_VERDICT_WAIT_SECONDS = KILL_GRACE_SECONDS + 30.0


def _session_exit_code(app, proc_box: "list | None", supervisor_done: threading.Event,
                       wait_s: float = _VERDICT_WAIT_SECONDS) -> int:
    """The launcher's exit code: the SUPERVISOR's verdict. On the normal path the supervisor has recorded it
    before the app exits. After an abnormal app exit (a Textual fault) it is still classifying the child
    `_reap` stopped, and reading `app.exit_code` at once returned the app's initial 0: "clean", whatever the
    child did. So wait for the verdict (bounded); a supervisor that gives none in time is exit 1, never 0.
    With no child ever launched there is no verdict to wait for."""
    if proc_box and not supervisor_done.wait(wait_s):
        print(f"⚠ launcher: no supervisor verdict within {wait_s:.0f}s of the app's exit — exit 1 "
              "(the child's stop is unclassified; read the child log)", file=sys.stderr, flush=True)
        return 1
    return int(getattr(app, "exit_code", 0))


def headless_mode(stream=None) -> bool:
    """True when there is no keyboard attached and the TUI must not drive a terminal.

    Detached launches (`nohup … < /dev/null &`, systemd, cron, an agent's background
    shell) leave stdin on /dev/null. Textual's input thread then busy-loops a whole core
    forever: an fd at EOF is *permanently* readable, so `selector.select(0.1)` returns
    instantly, `os.read` yields b"", and the `if not unicode_data: break` inside
    `run_input_thread` breaks only the inner `for` — the outer `while` spins at full
    speed. Measured 2026-08-14 on a live 15 h run: 96% of a core (83% user), 13 h 34 m of
    CPU burned by one thread, plus a 982 MB launcher log of full-screen ANSI repaints
    growing at 17 KB/s, because the "screen" was a redirected file.

    Headless drops the input thread (`HeadlessDriver` starts none) and writes nothing —
    measured 98% of a core → 0%, and 0 bytes of stdout. Nothing is lost: with stdin on
    /dev/null there is no keyboard to serve, and the repaints were going to a log file no
    one could read as a screen. Everything else (supervisor worker, restarts, events,
    metrics, checkpointing) is driver-independent and unaffected.

    A TTY on stdin keeps the full interactive TUI, which is the normal foreground case.
    """
    stream = sys.stdin if stream is None else stream
    try:
        return not stream.isatty()
    except Exception:
        # A closed/absent stdin can raise — that is the detached case too.
        return True


# Default scheduling niceness for the launcher and everything it spawns. Non-zero by
# design: an unattended multi-day run should yield to interactive work by default rather
# than needing a flag to remember. Only matters under contention.
DEFAULT_NICE = 10

# The periodic full-process restart (``--restart-interval-hours``), in hours. Owner rule 2026-10-04: 6 h
# on every launch (the code default was 3.0 until 2026-10-10; backlog T24 will set it from data on the
# Rust env core). ONE definition: the parser default below and the test that pins it both read this.
DEFAULT_RESTART_INTERVAL_HOURS = 6.0


def _apply_nice(target: int) -> "int | None":
    """Raise this process's scheduling niceness to ``target``; return the level, or None.

    The launcher and every training subprocess must never compete on equal terms with
    interactive work on the same box: a run (measured 2026-08-13, on the since-deleted Python
    env core's ~940 processes) held load 20+ on 16 cores, and at nice 0 an interactive client
    sharing the box measured 2.1 s of run-queue wait per 1 s of CPU. Children inherit niceness
    across fork/exec, so setting it once here covers the training child, its Rust env-core
    workers (`rust_env_proc`) and every eval worker — including the ones spawned by later
    periodic/crash restarts.

    Only ever RAISES (lowers priority): a negative nice needs CAP_SYS_NICE, which an
    unprivileged launcher does not have, so a lower target is a no-op rather than an error.
    """
    if target <= 0:
        return None
    try:
        current = os.nice(0)
        if current >= target:
            return current
        return os.nice(target - current)
    except (AttributeError, OSError):
        # No os.nice (non-POSIX) or the kernel refused — never fatal, training is fine
        # at whatever priority it already has.
        return None


def run(
    child_args: list,
    interval_hours: float,
    pin: bool = True,
    sync_to_main: bool = False,
    pin_commit: "str | None" = None,
    grace_minutes: float = 20.0,
    max_crash_restarts: int = 3,
    allow_torch_switch: bool = False,
    gpu_window: bool = False,
) -> None:
    """Set up the session, run the app, reap, exit.

    The supervisor runs in a Textual worker thread (started by ``LauncherApp.on_mount``);
    when it returns, it records the exit code and asks the app to exit. After the screen
    closes we set ``shutdown`` + reap any survivor, then propagate the exit code."""
    from main.launcher.app import LauncherApp  # local import: keep textual off the import path until launch

    state = LauncherState(interval_hours=interval_hours)

    # Decide and wire this BEFORE _prepare_session, so the setup events (worktree pin,
    # run dir, transport) reach a detached run's log too — they are the ones that explain
    # a launch that fails immediately.
    headless = headless_mode()
    if headless:
        # Bind the real stdout NOW: Textual replaces sys.stdout for the duration of
        # app.run(), so a plain print() from the supervisor thread would be swallowed by
        # its capture and the log would go silent exactly when it matters.
        out = sys.stdout

        def _echo(line: str) -> None:
            # Defensive: this is the unattended path, so a broken/closed redirect target
            # must degrade to "no echo", never take down a training run at startup.
            try:
                out.write(line + "\n")
                out.flush()
            except Exception:
                pass

        state.event_sink = _echo
        _echo(
            "🖥  No TTY on stdin — launcher running HEADLESS (TUI disabled, events echoed "
            "below). Start it from a terminal for the interactive dashboard."
        )

    ctx = _prepare_session(
        state,
        child_args,
        interval_hours=interval_hours,
        pin=pin,
        sync_to_main=sync_to_main,
        pin_commit=pin_commit,
        grace_minutes=grace_minutes,
        max_crash_restarts=max_crash_restarts,
        allow_torch_switch=allow_torch_switch,
    )

    cmd_q: queue.Queue = queue.Queue()
    shutdown = threading.Event()
    proc_box: list = []

    # T46 — OFF unless asked for: only a `--gpu-window` launch reads window requests.
    window = None
    if gpu_window:
        from main.launcher.gpu_window.controller import WindowController
        window = WindowController(lambda: ctx.run_dir_box[0], add_event=state.add_event,
                                  set_status=state.set_window_status)
        window.announce()

    app = LauncherApp(state, cmd_q)
    supervisor_done = threading.Event()

    def _supervisor() -> None:
        try:
            code = _supervise(
                state,
                cmd_q,
                ctx,
                interval_hours=interval_hours,
                grace_minutes=grace_minutes,
                max_crash_restarts=max_crash_restarts,
                on_tick=None,
                shutdown=shutdown,
                proc_box=proc_box,
                window=window,
            )
        except Exception as e:  # noqa: BLE001 — never let a supervisor fault hang the app
            state.add_event(f"❌ launcher supervisor error: {e}")
            code = 1
        app.exit_code = code
        supervisor_done.set()
        try:
            app.call_from_thread(app.exit)
        except Exception:
            pass

    app.supervisor = _supervisor
    try:
        app.run(headless=headless)
    finally:
        # Teardown safety net — never orphan the child, even if the app errors out
        # (a Textual startup/runtime fault after the supervisor worker spawned a child).
        shutdown.set()
        _reap(proc_box)
    sys.exit(_session_exit_code(app, proc_box, supervisor_done))


def build_launcher_parser():
    """The launcher's OWN flags — everything else is forwarded verbatim to `train_rl_agent.py`.

    Extracted from `main()` so a test can interrogate the real parser rather than a hand-copied
    twin. What that buys: this parser once abbreviation-matched unknown tokens against its known
    options (it is `allow_abbrev=False` now), so a NEW trainer flag could be silently swallowed here and
    never reach the child (the failure would be a flag that appears to do nothing).
    `compile_flag_forwarding_test.py` pins that the compile flags survive this parser AND
    `_strip_launcher_args`.
    """
    import argparse

    parser = argparse.ArgumentParser(
        prog="python -m main.launcher",
        description="Launcher: wraps train_rl_agent.py with periodic full-process restart (Textual UI).",
        add_help=False,
        # Exact spellings only (deletion pass P11): `_strip_launcher_args` strips exact spellings, so an
        # abbreviation this parser accepted (`--nic 5`) was ALSO forwarded to the child, which now refuses it.
        allow_abbrev=False,
    )
    parser.add_argument(
        "--restart-interval-hours",
        type=float,
        default=DEFAULT_RESTART_INTERVAL_HOURS,
        help="Restart the training process every N hours (0 = run once)",
    )
    parser.add_argument(
        "--restart-grace-minutes",
        type=float,
        default=20.0,
        help=(
            "Fallback window after a scheduled restart's deadline. The child normally "
            "stops itself at the next rollout boundary; the launcher only force-kills if "
            "the child overruns the deadline by this many minutes (hung / very long rollout)."
        ),
    )
    parser.add_argument(
        "--max-crash-restarts",
        type=int,
        default=3,
        help=(
            "Auto-restart from the last checkpoint when the child self-crashes, up to "
            "this many consecutive rapid crashes (each < 10 min of launch) before giving "
            "up. 0 = unlimited. A crash after sustained progress resets the counter."
        ),
    )
    parser.add_argument(
        "--nice",
        type=int,
        default=DEFAULT_NICE,
        help=(
            "Run the launcher and every training subprocess at this scheduling niceness so a "
            "long run never competes on equal terms with interactive work on the same box. "
            "Children inherit it, including across periodic/crash restarts. On an idle box "
            "this changes nothing — niceness only arbitrates under contention. 0 disables."
        ),
    )
    parser.add_argument(
        "--no-pin",
        action="store_true",
        default=False,
        help="Skip worktree pinning — child runs from the current working tree (old behaviour)",
    )
    parser.add_argument(
        "--dry-run",
        action="store_true",
        default=False,
        help=(
            "Resolve this launch and PRINT it — role (fresh/fork/restart), run dir, pin, "
            "+steps, the effective config a --model inherits, the pool — then exit without "
            "creating a run dir, a worktree, or a child. Safe on a same-run RESTART, which a "
            "'dry launch' of the real command is NOT (it writes final_model_interrupted.zip and "
            "repoints latest.txt). The executing complement to `python -m main.checkargs`."
        ),
    )
    pin_group = parser.add_mutually_exclusive_group()
    pin_group.add_argument(
        "--sync-to-main",
        action="store_true",
        default=False,
        help=(
            "When resuming from a checkpoint, pin the isolated worktree to the current HEAD "
            "instead of the checkpoint's original git hash. Useful for picking up UI or tooling "
            "fixes without discarding the checkpoint."
        ),
    )
    pin_group.add_argument(
        "--pin-commit",
        "--pin-to-hash",
        metavar="COMMIT",
        dest="pin_commit",
        default=None,
        help=(
            "Pin the isolated worktree to THIS commit (full sha or unambiguous prefix) instead "
            "of the checkpoint's recorded hash or current HEAD. Refused with --sync-to-main "
            "(two sources of truth), and refused on a same-run RESTART whose checkpoint records "
            "a different hash. Pass it on every arm of a batch so the batch cannot split across "
            "two commits when one lands mid-batch. (--pin-to-hash is the legacy spelling.)"
        ),
    )
    parser.add_argument(
        "--allow-torch-switch",
        action="store_true",
        default=False,
        help=(
            "Consent to resuming/forking a run under a torch OTHER than the one its run recorded "
            "(metadata.json torch_version; unrecorded = the legacy 2.5.1). Without it the launcher "
            "selects the env that carries the recorded torch, or refuses FATAL_CONFIG. "
            "See main/launcher/torch_runtime.py."
        ),
    )
    parser.add_argument(
        "--gpu-window",
        action="store_true",
        default=False,
        help=(
            "Honour GPU-WINDOW requests for this run (T46): `python -m main.launcher.gpu_window arm <run_dir> "
            "--precheck …` pauses the run at its next safe point at an absolute epoch, a guest job takes "
            "the GPU by file handoff, and the run re-launches (same pin, same command) on DONE; any "
            "mid-window failure HOLDS. Off by default. See designs/launcher/gpu_window.md."
        ),
    )
    parser.add_argument("-h", "--help", action="store_true")
    return parser


def main() -> None:
    """Launcher entry point (``python -m main.launcher`` / ``-m main.launcher.tui``).

    Parses launcher-owned flags, strips them, defaults the Showdown port, and forwards the
    rest to ``train_rl_agent.py``."""
    parser = build_launcher_parser()

    known, _ = parser.parse_known_args()

    if known.help:
        parser.print_help()
        print("\nAll other arguments are forwarded to train_rl_agent.py.")
        sys.exit(0)

    if known.pin_commit and known.no_pin:
        parser.error("--pin-commit and --no-pin are mutually exclusive")

    child_args = _strip_launcher_args(sys.argv[1:])

    # --dry-run returns BEFORE anything with an effect: before the niceness change, before
    # `_prepare_session`'s makedirs / worktree / prune, before any child. That ordering is the
    # guarantee (see launcher/dry_run.py's incident note), not a convention.
    if known.dry_run:
        from main.launcher.dry_run import dry_run
        sys.exit(dry_run(
            child_args,
            interval_hours=known.restart_interval_hours,
            pin=not known.no_pin,
            sync_to_main=known.sync_to_main,
            pin_commit=known.pin_commit,
            grace_minutes=known.restart_grace_minutes,
            max_crash_restarts=known.max_crash_restarts,
            nice=known.nice,
            allow_torch_switch=known.allow_torch_switch,
            gpu_window=known.gpu_window,
        ))

    # THE INHERITED-NICE PREFLIGHT (`nice_gate`): a real GPU training launch from a nice > 10 shell would train at
    # that nice (a process cannot lower its own). Before `_apply_nice` and before anything exists; FATAL_CONFIG.
    from main.launcher.checkpoint import _peek_arg as _peek
    from main.launcher.nice_gate import verdict_for_launch as _nice_verdict_for_launch
    _nice = _nice_verdict_for_launch(_peek(child_args, "--device"), debug="--debug" in child_args,
                                     nice_arg=known.nice)
    if _nice.refused:
        print(f"[launcher] ERROR: {_nice.reason}", file=sys.stderr)
        sys.exit(int(TrainExitCode.FATAL_CONFIG))

    # Deprioritise the whole run before anything is spawned, so the training child and
    # every worker it forks inherits it (see _apply_nice).
    _apply_nice(known.nice)

    try:
        run(
            child_args,
            interval_hours=known.restart_interval_hours,
            pin=not known.no_pin,
            sync_to_main=known.sync_to_main,
            pin_commit=known.pin_commit,
            grace_minutes=known.restart_grace_minutes,
            max_crash_restarts=known.max_crash_restarts,
            allow_torch_switch=known.allow_torch_switch,
            gpu_window=known.gpu_window,
        )
    except KeyboardInterrupt:
        sys.exit(0)
