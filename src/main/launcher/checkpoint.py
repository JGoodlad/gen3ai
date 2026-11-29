"""Checkpoint discovery and CLI argument manipulation for the launcher."""

import argparse
import glob
import os
import re

from main.exit_codes import EXCEPTION_SAVE_ZIP, TrainExitCode


# The subdir resumable training checkpoints live in (current layout): <run>/checkpoints/.
# Legacy runs kept them directly in <run>/; both are discovered.
CHECKPOINTS_DIRNAME = "checkpoints"


# Directories that hold *.zip files which are NOT resumable training checkpoints:
#   <run>/snapshots/snapshot_*.zip        self-play pool (a FRESH run writes its first one only
#                                         when an eval PROMOTES — above --promote-threshold; a
#                                         fork is seeded from its parent's pool at startup)
#   <run>/best_model/best_model.zip       best-by-eval export
#   <run>/eval_traces/step_*/snapshot.zip retained eval snapshots
# Resumable checkpoints live in <run>/checkpoints/ (current) or <run>/ (legacy) — note
# that ``checkpoints`` is deliberately NOT in this set, so those zips ARE resumable; the
# caller derives run_dir via ``run_dir_for_checkpoint`` (which strips a trailing
# checkpoints/). Returning one of the nested ARTIFACT dirs would mis-derive run_dir — a
# naive dirname(checkpoint) would become e.g. <run>/snapshots, and the relaunched child
# would then nest its own snapshots/ and write checkpoints into the pool. It would also
# let a crash *before* the first real checkpoint silently "resume" from the step-0 seed
# instead of surfacing as the fatal no-checkpoint case it is.
_ARTIFACT_DIRS = {"snapshots", "best_model", "eval_traces"}


def _is_resumable_checkpoint(path: str, models_root: str) -> bool:
    """True unless ``path`` lives under one of the non-checkpoint artifact dirs, or is a crash's FORENSIC save
    (`main.exit_codes.EXCEPTION_SAVE_ZIP`): the glob fallback never resumes a crash's weights, even in a run with no
    periodic checkpoint (orchestrator ruling 2026-11-28). The one committed exception save (an exit-6 stop,
    `exit_codes.RESUMABLE_CONTROLLED_STOPS`) is reached through ``latest.txt``, which names it."""
    if os.path.basename(path) == EXCEPTION_SAVE_ZIP:
        return False
    rel = os.path.relpath(path, models_root)
    dir_parts = rel.split(os.sep)[:-1]  # directories between models_root and the file
    return _ARTIFACT_DIRS.isdisjoint(dir_parts)


def no_checkpoint_reason(run_dir: "str | None") -> str:
    """Why `find_latest_checkpoint` found nothing to resume in ``run_dir``, for the launcher's refusal line."""
    if run_dir and os.path.isfile(os.path.join(run_dir, EXCEPTION_SAVE_ZIP)):
        return (f"No resumable checkpoint under the run dir: only the crash's FORENSIC {EXCEPTION_SAVE_ZIP}, which "
                "is never a resume point (latest.txt does not name it) — cannot restart")
    return "No checkpoint found under the run dir — cannot restart"


def run_dir_for_checkpoint(checkpoint_path: str) -> str:
    """Return the RUN dir that owns a checkpoint .zip.

    A checkpoint lives at ``<run>/checkpoints/<name>.zip`` (current layout) or
    ``<run>/<name>.zip`` (legacy / the final-model singletons). The run dir is the
    checkpoint's parent — UNLESS that parent is the ``checkpoints/`` subdir, in which
    case the run dir is one level up. Use this everywhere run_dir is derived from a
    checkpoint path, so the TUI 🗂 badge / run-dir arg / metadata.json lookup stay at
    the run root instead of pointing inside ``checkpoints/``.
    """
    d = os.path.dirname(os.path.abspath(checkpoint_path))
    if os.path.basename(d) == CHECKPOINTS_DIRNAME:
        d = os.path.dirname(d)
    return d


#: A checkpoint at most this much OLDER than a stop's SIGTERM still counts as that stop's save (the trainer writes
#: its interrupted save after the SIGTERM; the slack covers filesystem mtime rounding). ONE rule for the GPU window's
#: pause (`gpu_window.controller`) and the launcher's quit (`run._unsaved_reason`).
STOP_SAVE_SLACK_S = 2.0


def saved_by_stop(run_dir: "str | None", sigterm_epoch: float) -> "tuple[bool, str | None]":
    """``(saved, checkpoint)``: did the child save a resumable checkpoint for the stop the launcher SIGTERMed it
    for at wall time ``sigterm_epoch``? ``checkpoint`` is what `find_latest_checkpoint` resolves for the run (or
    None); it is the stop's save iff its mtime is no older than the SIGTERM less `STOP_SAVE_SLACK_S`."""
    ckpt = find_latest_checkpoint(run_dir=run_dir) if run_dir else None
    if ckpt is None:
        return False, None
    try:
        return os.path.getmtime(ckpt) >= sigterm_epoch - STOP_SAVE_SLACK_S, ckpt
    except OSError:
        return False, ckpt


def find_latest_checkpoint(
    models_root: "str | None" = None,
    run_dir: "str | None" = None,
    min_mtime: float = 0.0,
) -> "str | None":
    """Latest resumable checkpoint. STRICTLY RUN-SCOPED when ``run_dir`` is given: latest.txt →
    a glob under ``run_dir`` only → ``None``. It must NEVER fall back to a global ``models/``
    search for a scoped caller — a fresh run that crashes before its first checkpoint has nothing
    to resume (a fatal condition to surface), and the global step-number max used to resolve to
    whatever ancient run had the biggest step anywhere (observed: a crashed fresh run's exit
    summary pointing at a ``models/_goldens/ai_v3_*`` zip at 469M steps). ``run_dir=None`` keeps
    the global search (the legacy un-scoped callers) over ``models_root`` — and when that is
    ``None`` too, over ``utils.paths.run_archive_dir()``, never a cwd-relative ``models/``. A
    run-scoped caller passes ``run_dir`` alone: ``models_root`` is not read for it. The glob never
    returns a crash's forensic ``final_model_exception.zip`` (`_is_resumable_checkpoint`)."""
    if run_dir:
        latest_txt = os.path.join(run_dir, "latest.txt")
        if os.path.exists(latest_txt):
            with open(latest_txt) as f:
                name = f.read().strip()
            # ``name`` is run-relative: a current-layout checkpoint is
            # "checkpoints/checkpoint_<N>_steps.zip", a legacy one or a final-model
            # singleton is a bare basename. os.path.join handles both.
            candidate = os.path.join(run_dir, name)
            if os.path.exists(candidate):
                return candidate
        # No latest.txt (or stale) → search THIS run only. The artifact-dir filter still
        # applies (snapshots/best_model/eval_traces zips are not resumable checkpoints).
        search_root = run_dir
    else:
        if models_root is None:
            from utils.paths import run_archive_dir
            models_root = str(run_archive_dir())
        search_root = models_root

    zips = glob.glob(os.path.join(search_root, "**", "*.zip"), recursive=True)
    zips = [p for p in zips if _is_resumable_checkpoint(p, search_root)]
    if min_mtime:
        zips = [p for p in zips if os.path.getmtime(p) >= min_mtime]
    if not zips:
        return None

    def _step_key(path: str) -> int:
        n = os.path.basename(path)
        m = re.search(r"(\d+)_steps\.zip$", n)
        if m:
            return int(m.group(1))
        m = re.search(r"forced_(\d+)_", n)
        if m:
            return int(m.group(1))
        return 0

    return max(zips, key=lambda p: (_step_key(p), os.path.getmtime(p)))


class _SilentParser(argparse.ArgumentParser):
    """ArgumentParser that raises instead of printing to stderr / sys.exit."""

    def error(self, message):  # noqa: D102
        raise ValueError(message)

    def exit(self, status=0, message=None):  # noqa: D102
        raise ValueError(message or "")


def _peek_arg(args: list, name: str, type_=str):
    """Read a single optional arg's value, accepting both '--x v' and '--x=v'.

    Returns None when the arg is absent or its value fails type conversion.
    Uses argparse so the launcher's view of a flag matches the child's.
    """
    parser = _SilentParser(add_help=False, allow_abbrev=False)
    parser.add_argument(name, dest="value", type=type_, default=None)
    try:
        known, _ = parser.parse_known_args(args)
    except ValueError:
        return None
    return known.value


def _set_arg(args: list, name: str, value: str) -> list:
    """Replace name's value in place; append '--name value' if absent.

    Handles both the '--name value' and '--name=value' spellings so a flag is
    never duplicated when the user passed the combined form.
    """
    out = []
    i = 0
    replaced = False
    while i < len(args):
        a = args[i]
        if a == name:
            out.extend([name, value])
            replaced = True
            i += 2
        elif a.startswith(name + "="):
            out.extend([name, value])
            replaced = True
            i += 1
        else:
            out.append(a)
            i += 1
    if not replaced:
        out.extend([name, value])
    return out


def _find_model_arg(args: list) -> "str | None":
    return _peek_arg(args, "--model")


def _insert_or_replace_model_arg(args: list, checkpoint: str) -> list:
    return _set_arg(args, "--model", checkpoint)


def _insert_or_replace_run_dir_arg(args: list, run_dir: str) -> list:
    return _set_arg(args, "--run-dir", run_dir)


def _strip_value_flags(args: list, flags) -> "tuple[list, list]":
    """Remove every ``--flag value`` / ``--flag=value`` occurrence of each of ``flags``.

    Returns ``(new_args, removed)`` where ``removed`` names each flag actually dropped, so the
    caller can announce it. Each flag is assumed to take exactly ONE value — the contract
    ``combination_checks.CombinationCheck.fresh_only`` declares and its test pins."""
    flags = tuple(flags)
    out: list = []
    removed: list = []
    i = 0
    while i < len(args):
        tok = args[i]
        if tok in flags:
            removed.append(tok)
            i += 2
            continue
        eq = next((f for f in flags if tok.startswith(f + "=")), None)
        if eq is not None:
            removed.append(eq)
            i += 1
            continue
        out.append(tok)
        i += 1
    return out, removed


def resume_child_args(args: list, checkpoint: str, run_dir: str) -> "tuple[list, list]":
    """The child argv for a same-run RESTART (interval, crash, forced) — built from the RESUME role.

    The launcher re-launches the argv it was started with. For a run that started FRESH that argv
    may carry a FRESH-run-only flag (``--arch production``) that the trainer REFUSES beside
    ``--model`` — 2026-09-26, ``ai_v14_01_base``: its first 3 h restart exited 2 three times and
    the circuit-breaker gave up (~40 GPU-min). So every flag the trainer refuses on a resume
    (``main.train.combination_checks.fresh_only_flags()`` — the trainer's own list, not a copy) is
    stripped, ``--model`` points at ``checkpoint`` and ``--run-dir`` at ``run_dir``. Nothing is
    lost: what ``--arch production`` expanded to is in the run's saved ``model_config.json``,
    which a resume inherits.

    Returns ``(child_args, stripped_flags)``."""
    from main.train.combination_checks import fresh_only_flags

    out, removed = _strip_value_flags(args, fresh_only_flags())
    out = _insert_or_replace_model_arg(out, checkpoint)
    out = _insert_or_replace_run_dir_arg(out, run_dir)
    return out, removed


class FreshRunDirHasProgress(ValueError):
    """A FRESH launch (no ``--model``) whose run dir already holds a run's progress.

    A fresh child starts from step 0 and writes INTO that dir — overwriting ``latest.txt``,
    ``model_config.json`` and ``metadata.json`` and interleaving step-0 checkpoints with the old
    run's (2026-09-26: the ``ai_v14_01_base`` argv with ``--arch`` dropped and no ``--model``
    resolved exactly that way). Refused with ``FATAL_CONFIG``: re-running cannot change it."""

    exit_code = int(TrainExitCode.FATAL_CONFIG)


def run_dir_progress(run_dir: str) -> "list[str]":
    """What in ``run_dir`` marks it as an existing run's progress (empty when none).

    A resumable checkpoint (the launcher's own ``find_latest_checkpoint``, run-scoped — the
    step-0 self-play seed in ``snapshots/`` is not one) or a ``model_config.json`` (written at
    every save)."""
    found: list = []
    if not os.path.isdir(run_dir):
        return found
    ckpt = find_latest_checkpoint(run_dir=run_dir)
    if ckpt is not None:
        found.append(f"checkpoint {os.path.relpath(ckpt, run_dir)}")
    if os.path.exists(os.path.join(run_dir, "model_config.json")):
        found.append("model_config.json")
    return found


def _resolve_fresh_run_dir(args: list, timestamp: str) -> str:
    """Run dir for a fresh (no --model) launcher run — ALWAYS an absolute path, ALWAYS checked.

    Honour a user-supplied ``--run-dir`` (made absolute) — the folder the run should write into;
    only mint ``<archive>/<era>_run_<timestamp>`` (``utils.era``) when none was given, where ``<archive>`` is
    ``utils.paths.run_archive_dir()`` (``$GEN3AI_MODELS_DIR`` or the MAIN checkout's ``models/``) —
    never a cwd-relative ``models/``, which from a worktree is deleted silently with it
    (2026-09-23, eight runs). Without the ``--run-dir`` branch the launcher always overwrote the
    user's folder with a fresh timestamp, so the TUI 🗂 badge and every checkpoint landed in the
    wrong place. Every branch ends in ``checked_run_dir``: an explicit dir inside a linked
    worktree's own ``models/`` is a typed ``RunArchiveError`` (FATAL_CONFIG), and no archive is the
    same refusal (naming ``$GEN3AI_MODELS_DIR``)."""
    from utils.era import prefixed
    from utils.paths import checked_run_dir, new_run_dir
    user_run_dir = _peek_arg(args, "--run-dir")
    if user_run_dir:
        return checked_run_dir(user_run_dir)
    run_name = _peek_arg(args, "--run-name") or _peek_arg(args, "--run_name")
    if run_name:
        # A memorable name → <archive>/<name>/ (basename-sanitized so it can't path-escape the archive).
        leaf = os.path.basename(run_name.rstrip("/"))
        # accepted AS TYPED — this resolver is pure and called more than once per launch, so the
        # no-prefix warning (utils.era.run_name_warning) is the TRAINER's, printed once at start.
        return new_run_dir(leaf or prefixed(f"run_{timestamp}"))
    return new_run_dir(prefixed(f"run_{timestamp}"))


def resolve_launch_run_dir(args: list, timestamp: str) -> str:
    """The run dir for a launch, covering all three cases:

    - **fresh** (no ``--model``) → ``_resolve_fresh_run_dir`` (honours ``--run-dir``/``--run-name``).
      REFUSES (``FreshRunDirHasProgress``, exit ``FATAL_CONFIG``) when that dir already holds a
      run's progress (``run_dir_progress``) — a fresh child would restart it from step 0 in place.
    - **fork** (a ``--model`` resume WITH an explicit ``--run-name``, or ``--exploiter``) → a fresh
      dir: the ``--model`` is only the INIT (an exploiter trained vs a frozen target, or a named
      experiment forked off a still-running run), so its OWN checkpoints must land in a NEW dir, not
      the checkpoint's source dir (which may be a live run / the exploiter's target). Refuses to fork
      onto an EXISTING run (one with a metadata.json) → ``ValueError``.
    - **plain resume** (a ``--model`` with no fork signal) → the checkpoint's own dir (continue it).

    Pure (no makedirs / no process exit) → unit-tested; the caller does the makedirs + arg injection."""
    existing_model = _find_model_arg(args)
    is_fork = bool(_peek_arg(args, "--run-name") or _peek_arg(args, "--run_name")
                   or "--exploiter" in args)
    if not existing_model:
        run_dir = _resolve_fresh_run_dir(args, timestamp)
        progress = run_dir_progress(run_dir)
        if progress:
            latest = find_latest_checkpoint(run_dir=run_dir)
            resume = (f"--model {latest}" if latest else "--model <checkpoint>")
            raise FreshRunDirHasProgress(
                f"this is a FRESH launch (no --model) but its run dir {run_dir!r} already holds a "
                f"run ({', '.join(progress)}) — a fresh child would start from step 0 and write "
                f"INTO it. To CONTINUE that run pass {resume}; to start a new one use a new "
                f"--run-name / --run-dir.")
        return run_dir
    if is_fork:
        run_dir = _resolve_fresh_run_dir(args, timestamp)
        # IDEMPOTENT FORK ("copy once from the source, resume in place after"): a fork COPIES the
        # source --model into a NEW named dir on its FIRST launch, but a *re-launch* of that same
        # fork (launcher-process restart / machine reboot / re-running the launch command) must
        # CONTINUE it, not re-copy the source (which would silently discard all the fork's
        # progress). So a fork target that ALREADY holds its own resumable checkpoint is a resume,
        # not a clobber — `resolve_fork_resume_model` swaps --model to that checkpoint in the
        # caller. The clobber guard now fires ONLY when the target exists WITHOUT any resumable
        # checkpoint (a genuine run-name collision, or a fork that crashed before its first save).
        if run_dir != run_dir_for_checkpoint(existing_model) \
                and find_latest_checkpoint(run_dir=run_dir) is None \
                and os.path.exists(os.path.join(run_dir, "metadata.json")):
            raise ValueError(f"fork target {run_dir!r} is already a run (has a metadata.json but no "
                             f"resumable checkpoint) — refusing to clobber it; pick a different "
                             f"--run-name")
        return run_dir
    # PLAIN RESUME: the checkpoint's own dir — checked, because a checkpoint that lives inside a
    # linked worktree's own models/ would keep writing there (and die with the worktree).
    from utils.paths import checked_run_dir
    return checked_run_dir(run_dir_for_checkpoint(existing_model))


def archive_anchored_args(args: list) -> list:
    """``--model models/<run>/…`` typed where the cwd has no ``models/`` (a worktree) → the same
    path in the run archive, as an absolute path — so the run dir derived from it is the ARCHIVE's.

    A fallback, never an override (``utils.paths.resolve_archive_ref``): a path the cwd holds, an
    absolute one and one the archive does not have are untouched, so a main-checkout launch is
    byte-identical and a genuinely missing checkpoint still fails with the path the user typed.
    Called by the launch path and ``--dry-run`` BEFORE they resolve the run dir."""
    from utils.paths import resolve_archive_ref
    model = _find_model_arg(args)
    if not model:
        return args
    anchored = resolve_archive_ref(model)
    return args if anchored == model else _insert_or_replace_model_arg(args, anchored)


def resolve_fork_resume_model(args: list, run_dir: str) -> "str | None":
    """The idempotent-fork resume target, or ``None``.

    When ``run_dir`` is a FORK dir (distinct from the source ``--model``'s own dir) that ALREADY
    holds its own resumable checkpoint — i.e. a prior launch of this same fork made progress — this
    returns that checkpoint so the launch RESUMES the fork IN PLACE instead of re-initialising from
    the source ``--model`` (which would discard the fork's progress on a launcher restart / reboot).
    Returns ``None`` on a fork's FIRST launch (no checkpoint yet → keep the source ``--model`` so it
    copies the source once) and on a plain resume (``run_dir`` IS the model's own dir → the restart
    loop already handles it). This is the one swap that makes a fork "copy once, resume after"."""
    model = _find_model_arg(args)
    if not model or run_dir == run_dir_for_checkpoint(model):
        return None
    return find_latest_checkpoint(run_dir=run_dir)


def _strip_launcher_args(argv: list) -> list:
    """Strip launcher-only flags so they are not forwarded to train_rl_agent.py."""
    out = []
    i = 0
    while i < len(argv):
        if argv[i] == "--restart-interval-hours":
            i += 2
        elif argv[i].startswith("--restart-interval-hours="):
            i += 1
        elif argv[i] == "--restart-grace-minutes":
            i += 2
        elif argv[i].startswith("--restart-grace-minutes="):
            i += 1
        elif argv[i] == "--max-crash-restarts":
            i += 2
        elif argv[i].startswith("--max-crash-restarts="):
            i += 1
        elif argv[i] == "--nice":
            i += 2
        elif argv[i].startswith("--nice="):
            i += 1
        elif argv[i] == "--no-pin":
            i += 1
        elif argv[i] == "--dry-run":
            i += 1
        elif argv[i] in ("--sync-to-main", "--allow-torch-switch", "--gpu-window"):
            i += 1
        elif argv[i] in ("--pin-commit", "--pin-to-hash"):
            i += 2
        elif argv[i].startswith(("--pin-commit=", "--pin-to-hash=")):
            i += 1
        else:
            out.append(argv[i])
            i += 1
    return out
