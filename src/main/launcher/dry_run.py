"""``--dry-run`` — resolve a launch completely, print it, and touch NOTHING.

WHY IT EXISTS (2026-09-05 incident). To check that a same-run RESTART with a larger ``--steps``
would still launch, a session "dry launched" the real command and killed it a few seconds later,
after the startup lines. A FORK dry-launched that way is harmless — it writes a NEW directory —
but a RESTART operates on the REAL run directory, and those few seconds were enough to write
``final_model_interrupted.zip``/``.json``, repoint ``latest.txt`` at that phantom artifact,
overwrite ``metadata.json`` (whose ``steps`` became a target that never ran) and
``model_config.json``, and leave ``.compile_quorum`` files behind. **"Dry" was a property of forks,
never of the launcher.** So it is a property of the launcher now.

WHAT IT DOES. Everything the launcher resolves *before* a child exists — argv parse,
fork-vs-restart classification, the run dir the argv would write into, the pin decision, the
effective config a ``--model`` inherits, and the combination checks — then prints one
startup-shaped block and exits. Every refusal the real path makes, it makes.

WHAT IT MUST NEVER DO, and how that is enforced. No run dir is created or modified, no worktree is
created, the startup prune does not run, no child is spawned, nothing is written to
``metadata.json`` / ``latest.txt`` / ``model_config.json``, and no environment is exported. This is
enforced BY CONSTRUCTION — this module calls only pure resolvers (``resolve_launch_run_dir``,
``resolve_fork_resume_model``, ``resolve_pin``) and never reaches ``_create_run_worktree``,
``_prune_stale_launcher_worktrees`` or ``_launch_child`` — and it is PROVEN by
``dry_run_test.py``, which sha256s every file in a fake run dir before and after a same-run
restart dry-run and asserts byte-identity, plus an unchanged ``git worktree list``.

WHAT IT CANNOT KNOW. A line the child could only print after importing torch and building a model
(the round-trip smoke, the resolved compile flags, the pool seeding, the obs
dim) is printed as ``(child-only: …)`` rather than guessed at. A dry run that invented those would
be worse than one that admits the gap.

It is the EXECUTING complement to ``python -m main.checkargs``: that one answers "do these flags
still parse and cohere?" from an argv; this one answers "what would this exact command do, on this
box, right now?" — and reuses ``checkargs`` for the flag half rather than re-implementing it.
"""

from __future__ import annotations

import os
import time
from typing import Callable, List, Optional

from main.exit_codes import TrainExitCode
from main.launcher.checkpoint import (
    archive_anchored_args,
    _find_model_arg,
    _insert_or_replace_model_arg,
    _insert_or_replace_run_dir_arg,
    _peek_arg,
    resolve_launch_run_dir,
    resolve_fork_resume_model,
    resume_child_args,
    run_dir_for_checkpoint,
)
from main.launcher.pinned_argv import (
    ParseReport,
    differs_from_head,
    pinned_parser_check,
    refuses,
    report_lines,
)
from main.launcher.worktree import (
    PinRefused,
    _commit_subject,
    _git_hash,
    _read_checkpoint_field,
    get_repo_root,
    resolve_pin,
)
from main.train.fork_lr import is_same_run_checkpoint


#: The flags whose INHERITED value the dry-run block names explicitly (the step-size pins), rather
#: than leaving the reader to diff two JSON files. It used to carry the distillation flags too (C1:
#: an inherited action-form target beside ``--distill-coef 0`` killed a launch); that family is
#: deleted.
REPORTED_DESTS = (
    "grad_accum_steps",
    "fork_lr",
    "fork_lr_freeze",
    # The run flags that decide when the run SAVES, EVALUATES and is told apart from its siblings
    # (`main.train.launch_flags`; the K9(b) mode has its own `K9(b) check :` line). Each prints its SOURCE:
    # TYPED, RESTORED from the record, INHERITED, or default (2026-10-24: an untyped `--checkpoint-every-steps`
    # of a 1M-cadence run planned 2.4M saves, and nothing printed that it was not inherited).
    "checkpoint_every_steps",
    "eval_freq",
    "eval_games",
    "seed",
)

#: Lines the dry run structurally cannot compute: each needs torch, a built model, or a spawned
#: child. Printed as gaps rather than guessed at.
CHILD_ONLY = (
    "a declared growth's fork-time gate (--grow: the grown network's logits + values bit-identical to the parent's on "
    "real rows) and the seeded pool's growth",
    "the ModelVersion round-trip smoke test",
    "the resolved --compile-trainer / --compile-opponents decisions (they read the device)",
    "self-play pool SEEDING from a fork parent (agents.training.pool_seed runs in the child)",
    "the observation dimension and arch signature",
)


def _fmt_int(n: Optional[int]) -> str:
    return f"{n:,}" if isinstance(n, int) else "unknown"


def _checkpoint_steps(model_path: str) -> "tuple[Optional[int], str]":
    """``(num_timesteps, where it came from)`` for a checkpoint — sidecar first, then the zip.

    The sidecar (``checkpoint_N.json`` beside the zip, then ``snapshot_history``, then the
    run-level value) is the launcher's own reader, so the dry run agrees with what the resume
    contract reads. A checkpoint whose sidecar was groomed away still names its step inside the
    SB3 zip's plain-JSON ``data`` member, read WITHOUT importing torch."""
    try:
        val = _read_checkpoint_field(model_path, key="num_timesteps", toplevel_key="num_timesteps")
    except Exception:                              # noqa: BLE001 — a dry run never crashes on IO
        val = None
    if isinstance(val, (int, float)):
        return int(val), "sidecar"
    try:
        from agents.training.lineage import checkpoint_num_timesteps
        val = checkpoint_num_timesteps(model_path)
    except Exception:                              # noqa: BLE001
        val = None
    return (int(val), "checkpoint zip") if isinstance(val, (int, float)) else (None, "not recorded")


def _pool_line(run_dir: str, child_args: List[str]) -> Optional[str]:
    """``N snapshots … win_rate_vs_bots …`` for the pool this launch would use, or None.

    Pool drift is invisible until a run is already training against the wrong opponents (an empty
    pool does not disable ``--self-play`` — it silently falls back to the BOT pool), so it is worth
    a line BEFORE launching. Read-only: a glob and two file reads."""
    from agents.training import pool_seed

    pool_dir = pool_seed.pool_dir_for(run_dir)
    if not os.path.isdir(pool_dir):
        return None
    zips = pool_seed.snapshot_zips(pool_dir)
    wr = pool_seed._read_win_rate(pool_dir)
    wr_txt = f"{wr:.3f}" if isinstance(wr, float) else "NO metadata (reads as self_play_fraction=0%)"
    return f"{len(zips)} snapshot(s) in {pool_dir}, win_rate_vs_bots {wr_txt}"


def _value_source(ns, dest: str, inherited: dict, materialized: "dict | None" = None) -> str:
    """Where the value the child WILL use comes from. A same-run restart of an `--arch production`
    run restores its untyped recipe rows (`recipe_surface.inherit_recorded_recipe`) from the record of the
    run that wrote the checkpoint, which `inherited` (the model_config.json sweep) does not list - labelling
    those "from the argv" read as if the launch would train at the parser default."""
    if materialized and dest in materialized:
        return (f"RESTORED from {materialized[dest]} - passed to the child TYPED by the launcher; "
                "the argv leaves it unset")
    for d, _v, source in getattr(ns, "_recipe_record_inherited", ()) or ():
        if d == dest:
            return f"RESTORED from {source} - the argv leaves it unset"
    if dest in inherited:
        return "INHERITED"
    from main.train.recipe_surface import value_source
    return ("TYPED - from the argv" if value_source(ns, dest)[0] == "typed"
            else "default - neither typed nor inherited")


def _effective_namespace(child_args: List[str]) -> dict:
    """The effective config a launch would build, via ``main.checkargs`` — never re-implemented.

    ``checkargs.check`` parses the argv with the REAL trainer parser, overlays the parent
    checkpoint's recorded ``model_config.json`` through ``config.inherit_saved_flag`` (the launch
    path's own function), and runs both combination-check families on the result. Reusing it is the
    point: two implementations of "what does this argv actually resolve to" is exactly the drift
    that cost C1 a launch."""
    from main.checkargs import check
    res = check(child_args)
    if res.get("resolution") is None or res["resolution"].get("ns") is None:
        # No `--model` (nothing to inherit) or an argv that does not parse. Parse it here so the
        # flag report still has values to show; an unparseable argv yields ns=None and the caller
        # reports the parse failure instead.
        try:
            import contextlib
            import io

            from main.train_rl_agent import build_parser
            # argparse dumps the WHOLE usage block on a parse failure; swallow it — the refusal is
            # reported below, and 200 lines of flag table in the middle of a dry run is noise.
            with contextlib.redirect_stderr(io.StringIO()), contextlib.redirect_stdout(io.StringIO()):
                ns, _rest = build_parser().parse_known_args(child_args)
        except SystemExit:
            ns = None
        res["resolution"] = {"ns": ns, "inherited": {}, "config_path": None,
                             "tried": [], "same_run": False, "model": None}
    return res


def dry_run(
    child_args: List[str],
    *,
    interval_hours: float,
    pin: bool,
    sync_to_main: bool,
    pin_commit: Optional[str],
    grace_minutes: float,
    max_crash_restarts: int,
    nice: int,
    out: Callable[[str], None] = print,
    allow_torch_switch: bool = False,
    gpu_window: bool = False,
) -> int:
    """Resolve this launch, print the block, return the exit code the launch would leave with.

    ``0`` = it would launch. ``FATAL_CONFIG`` (3) = a refusal the real path also makes (an
    unresolvable ``--pin-commit``, a restart that would move the pin, a refused flag combination, a
    flag the parser no longer knows, a FRESH launch into a run dir that already holds a run).
    ``1`` = a fork onto an existing run without a checkpoint, matching ``_prepare_session``.

    Creates nothing, modifies nothing, spawns nothing — see the module docstring.
    """
    fatal = int(TrainExitCode.FATAL_CONFIG)
    out("")
    out("── launcher --dry-run — resolving only, nothing will be created ────────────")

    # 1. Run dir — the same pure resolver the launch path calls, WITHOUT the makedirs that follows
    #    it there. Fresh / fork / plain resume, all three.
    try:
        # The same anchoring the real launch does first: `--model models/<run>/…` the cwd (a
        # worktree) does not hold is the run ARCHIVE's, so the dry run resolves what the launch will.
        child_args = archive_anchored_args(child_args)
        run_dir = resolve_launch_run_dir(child_args, time.strftime("%Y%m%d_%H%M%S"))
    except ValueError as e:
        # Same exit code the real path leaves with: FATAL_CONFIG for a FRESH launch into a dir
        # that already holds a run (`FreshRunDirHasProgress`) and for a run dir the archive cannot
        # hold (`RunArchiveError`), 1 for the historical fork refusal.
        out(f"  ✗ REFUSED (run dir): {e}")
        out("  ✗ DRY RUN — this command would NOT launch. Nothing was created or modified.")
        return getattr(e, "exit_code", 1)

    # 2. The idempotent-fork swap, exactly as `_prepare_session` does it and for the same reason:
    #    once a fork has its own progress, the relaunch is a RESTART of the fork, and the pin guard
    #    below must be checked against the fork's own checkpoint.
    fork_resume = resolve_fork_resume_model(child_args, run_dir)
    if fork_resume is not None:
        child_args = _insert_or_replace_model_arg(child_args, fork_resume)

    # The child sees the run dir as an argument; the effective-config resolution below reads it to
    # tell a same-run RESTART checkpoint from a FORK PARENT, so inject it here too.
    child_args = _insert_or_replace_run_dir_arg(child_args, run_dir)

    model_path = _find_model_arg(child_args)
    if not model_path:
        role = "FRESH"
    elif is_same_run_checkpoint(model_path, run_dir):
        role = f"RESTART of {run_dir}"
    else:
        role = f"FORK of {run_dir_for_checkpoint(model_path)}"

    out(f"  role        : {role}")
    # 2a. THE RECORDED RECIPE (2026-10-14 fork-recipe fix), exactly as `_prepare_session` does it: every untyped
    #     recipe knob of a `--model` launch is restored from the record of the run that wrote the checkpoint and
    #     passed to the child TYPED, so a child pinned to a pre-fix commit trains it too. Before the pin check, which
    #     validates the argv the child will actually receive.
    from main.train.recipe_surface import RecipeRecordError, materialize_recorded_recipe
    try:
        child_args, _materialized = materialize_recorded_recipe(child_args, run_dir)
    except RecipeRecordError as e:
        out(f"  ✗ REFUSED (recipe record): {e}")
        out("  ✗ DRY RUN — this command would NOT launch. Nothing was created or modified.")
        return int(TrainExitCode.FATAL_CONFIG)
    if _materialized:
        out(f"  recipe      : {len(_materialized)} untyped recipe knob(s) / run flag(s) restored from the "
            f"{'run' if role.startswith('RESTART') else 'PARENT'}'s record and passed to the child TYPED:")
        out("                " + "  ".join(f"{d}={v!r}" for d, v, _s in _materialized))
    if fork_resume is not None:
        out(f"                ♻️  this fork already has progress — --model swapped to "
            f"{os.path.basename(fork_resume)} (idempotent)")
    exists = os.path.isdir(run_dir)
    out(f"  run dir     : {run_dir}"
        f"   [{'EXISTS — a real launch WRITES INTO IT' if exists else 'would be created'}]")
    if model_path:
        out(f"  --model     : {model_path}")

    # 2b. What a same-run RESTART (interval / crash / forced) would re-launch. The supervisor builds
    #     that argv from the RESUME role (`resume_child_args`): every FRESH-only flag the trainer
    #     refuses beside --model is dropped, --model → the run's latest checkpoint. Shown because
    #     the 2026-09-26 crash loop lived exactly here, three hours after a clean launch.
    if interval_hours > 0 or not model_path:
        _restart_argv, stripped = resume_child_args(child_args, "<latest checkpoint>", run_dir)
        dropped = (f"drops FRESH-only {', '.join(sorted(set(stripped)))} (inherited from "
                   "model_config.json); " if stripped else "")
        out(f"  on restart  : RESUME role — {dropped}--model → the run's latest checkpoint")

    from utils.disk_guard import OPT_OUT_FLAG as _DISK_OPT_OUT
    _disk_allow = _DISK_OPT_OUT in child_args       # read BEFORE a pinned launch may consume it (3b)

    # 3. The pin decision — the real `resolve_pin`, so every refusal it makes, this makes.
    pinned: Optional[ParseReport] = None
    if pin:
        try:
            decision = resolve_pin(
                model_path=model_path,
                run_dir=run_dir,
                pin_commit=pin_commit,
                sync_to_main=sync_to_main,
                repo_root=get_repo_root(),
            )
        except PinRefused as e:
            out(f"  ✗ REFUSED (pin): {e}")
            return e.exit_code
        # `resolve_pin` fills `subject` only for a commit it resolved itself (--pin-commit);
        # look it up for the other three sources too, because "which commit" is only useful
        # to a human alongside "which change".
        subject = decision.subject or _commit_subject(decision.sha, repo_root=get_repo_root())
        out(f"  pin         : {decision.sha}  (source: {decision.source})")
        if subject:
            out(f"                ↳ {subject}")
        out("                (a real launch would create an isolated worktree at this commit — "
            "the dry run does not)")
        # 3b. AN ARGV IS VALIDATED BY THE PARSER OF THE TREE THAT WILL RUN IT. When the pin is
        #     not HEAD, the flag checks below read a parser the child will never use — which is
        #     how `--pin-commit b13b30b2` came to be refused for a flag that b13b30b2 accepts.
        if differs_from_head(decision.sha, get_repo_root()):
            pinned = pinned_parser_check(decision.sha, child_args, get_repo_root())
            # `--allow-low-disk` is the launcher's to honour when the pinned trainer lacks the flag.
            from main.launcher.disk_gate import consume_if_absent_at_pin
            from main.launcher.disk_gate import strip_opt_out as _strip_disk_opt_out
            _argv2, _consumed = consume_if_absent_at_pin(child_args, pinned)
            if _consumed:
                out("  ℹ️  --allow-low-disk is consumed by the launcher (the pinned trainer predates "
                    "the disk guard; the launcher's preflight below is its guard)")
                child_args = _strip_disk_opt_out(child_args)
                pinned = pinned_parser_check(decision.sha, child_args, get_repo_root())
            for line in report_lines(pinned, child_args):
                out(f"  {line}")
    else:
        out(f"  pin         : --no-pin — would run from the current tree ({_git_hash()})")

    # 4. Steps: the total the argv asks for, beside where the checkpoint actually is, so "+X steps"
    #    is visible rather than inferred. This is the exact question the 2026-09-05 dry launch was
    #    asked to answer.
    steps = _peek_arg(child_args, "--steps", type_=int)
    if model_path:
        ckpt_steps, src = _checkpoint_steps(model_path)
        delta = (f" → +{_fmt_int(steps - ckpt_steps)} steps"
                 if isinstance(steps, int) and isinstance(ckpt_steps, int) else "")
        out(f"  steps       : --steps {_fmt_int(steps)} vs checkpoint at "
            f"{_fmt_int(ckpt_steps)} ({src}){delta}")
    else:
        out(f"  steps       : --steps {_fmt_int(steps)} (fresh run, from 0)")

    # 5. The operational lines the launcher itself announces at startup.
    #    The interpreter AND its torch — the real launch's own `torch_runtime.resolve_for_launch`,
    #    so a resume/fork whose recorded torch no interpreter carries is refused here exactly as
    #    there (FATAL_CONFIG), and a selected legacy env is visible before anything runs.
    from main.launcher.torch_runtime import resolve_for_launch
    torch_res = resolve_for_launch(model_path, allow_switch=allow_torch_switch)
    for line in torch_res.lines():
        out(f"  {line}")
    out("  transport   : in-process bridge [rust] (no Showdown server)")
    sched = (f"every {interval_hours:.1f}h" if interval_hours > 0 else "single run (no restart)")
    out(f"  restarts    : {sched}, grace {grace_minutes:.1f} min, "
        f"max {max_crash_restarts} crash restart(s), nice {nice}")
    out("  gpu window  : " + (f"ENABLED — requests read from {run_dir}/gpu_window/ (python -m main.launcher.gpu_window)"
                              if gpu_window else "off (--gpu-window enables; designs/launcher/gpu_window.md)"))

    # 6. The effective config — argv OVERLAID on the parent's recorded model_config.json. An argv
    #    is not a config, and the flags below are where that bites.
    res = _effective_namespace(child_args)
    resolution = res["resolution"]
    ns, inherited = resolution.get("ns"), resolution.get("inherited", {})
    if resolution.get("config_path"):
        out(f"  effective   : argv overlaid on {resolution['config_path']} "
            f"({len(inherited)} unset flag(s) INHERITED)")
    elif model_path:
        out("  ⚠️  effective : could NOT read the parent's model_config.json — falling back to "
            "ARGV-ONLY, which cannot see an inherited value")
        for path in resolution.get("tried", []):
            out(f"                  tried: {path}")
    else:
        out("  effective   : the argv IS the config (no --model, nothing to inherit)")
    if resolution.get("read_error"):
        out(f"  ⚠️  effective : the parent's model_config.json could NOT be read under THIS tree "
            f"({resolution['read_error'].splitlines()[0][:110]}...) — the INHERITED count above is "
            f"0 by construction; the child (pinned to the run's own commit) reads it itself. A "
            f"same-run restart's RECIPE values are still restored below from metadata.json.")
    if ns is not None:
        for dest in REPORTED_DESTS:
            if not hasattr(ns, dest):
                continue
            out(f"      --{dest.replace('_', '-'):<20} {getattr(ns, dest)!r:<12} "
                f"({_value_source(ns, dest, inherited, {d: s for d, _v, s in _materialized})})")

    # 6b. The ENV CORE: the Rust core is the only one (no `--env-core` flag since deletion pass P11b); what a
    # `--model` launch can add is a CORE SWITCH — a python-era checkpoint moving onto it, keyed on the record.
    if ns is not None:
        from main.train.rust_env_setup import env_core_switch_line, recorded_env_core
        rec = recorded_env_core(model_path) if model_path else None
        out("  env core    : rust  [the only core]"
            + (f"  (the checkpoint was produced on {rec})" if rec else ""))
        switch = env_core_switch_line(ns)
        if switch:
            out(f"  {switch}")
        # T60: an unset --behaviour-check runs FATAL; say so, so a `warn`/`off` argv is not byte-identical to a default one.
        from main.train.rust_env_setup import behaviour_check_line
        out(f"  K9(b) check : {behaviour_check_line(ns, {d: s for d, _v, s in _materialized})}")

    # 6b'. THE HUMAN-DATA SWITCH — `main.train.human_data_setup.decide`, the trainer's own call (the resume / fork
    #      refusal, the NOT-BUILT levers, the corpus against its stub, the `[HUMAN-DATA]` stamp it would print).
    human_refusal = None
    if ns is not None:
        from main.train.human_data_setup import report_lines as _human_lines
        _hd_lines, human_refusal = _human_lines(ns)
        for line in _hd_lines:
            out(f"  {line}")

    # 6c. B-GROW, THE DECLARED GROWTH — `main.train.grow_fork`, the trainer's own namespace step (already applied by
    #     `resolve_against_parent`) and its own `decide`, over the resolved namespace and run dir.
    grow_refusal = None
    if ns is not None and getattr(ns, "grow", None):
        from main.train import grow_fork as GF
        grow_refusal = resolution.get("grow_refusal")
        grown = getattr(ns, "_grow_declared", None) or {}
        stamp = None
        if grow_refusal is None:
            try:
                stamp = GF.decide(grown=grown, model_path=model_path, model_dir=run_dir)
            except GF.GrowForkRefused as e:
                grow_refusal = str(e)
        if grow_refusal is not None:
            out(f"  ✗ REFUSED (--grow): {grow_refusal}")
        elif stamp is None:
            out("  grow        : a RESTART of a grown fork (its lineage records the growth) — no-op")
        else:
            out(f"  grow        : DECLARED {GF.describe_declared(grown)} (parent from its model_config.json) — the "
                "parent loads strictly, identity-init parameters are appended, its AdamW state carries, new "
                "parameters start fresh")
            for line in GF.pool_lines(stamp, self_play=bool(getattr(ns, "self_play", False))):
                out(f"                {line}")

    # 7. Pool drift, when there is a directory to look in.
    if exists:
        pool = _pool_line(run_dir, child_args)
        out(f"  pool        : {pool}" if pool else "  pool        : no snapshots/ directory yet")

    for line in CHILD_ONLY:
        out(f"  (child-only: {line})")

    # 7b. THE ARCH SURFACE (gen3_arch_surface_guard_v1, 2026-09-06). The same
    #     `arch_surface.report` `main.checkargs` and the launcher's own `_prepare_session` call, on
    #     the namespace resolved above — so the dry run cannot say "would launch" about a command
    #     the launcher will refuse a second later. On a FRESH argv a diff REFUSES; on a FORK or a
    #     RESTART it is INFO, because the surface is INHERITED from the parent's recorded config.
    arch = None
    if ns is not None:
        from main.train import arch_surface
        arch = arch_surface.report(
            ns,
            fresh=not bool(model_path),
            allowed=bool(getattr(ns, "allow_nonproduction_arch", False)),
            umbrella=getattr(ns, "arch", None),
            # The mirror is THIS tree's. When the child runs another commit, that commit's registry
            # and its own production_config.json are the authority — the same reason the flag
            # findings below are demoted there, and `--arch` may not even exist at the pin.
            advisory=pinned is not None,
        )
        if arch.umbrella:
            # The umbrella has ALREADY run on this namespace (`resolve_against_parent` calls
            # `desugar_umbrella_flags`), so re-applying it here would report 0. State the surface
            # it covers instead, and let the per-key block below show what it did NOT close.
            out(f"  arch        : --arch {arch.umbrella} — "
                f"{len(arch_surface.production_surface_keys())} ARCH-surface key(s) applied from "
                f"designs/production_config.json for every flag this argv leaves unset")
        for line in arch_surface.report_lines(arch):
            out(f"  {line}")

    # 7c. K10(a) THE RECIPE SURFACE — the same report `main.checkargs` and the launcher's gate
    #     read, on the same namespace; a FRESH argv's untyped drift refuses here as it does there.
    recipe = None
    if ns is not None:
        from main.train import recipe_surface
        recipe = recipe_surface.report(
            ns, fresh=not bool(model_path),
            restart=bool(resolution.get("same_run")),
            allowed=bool(getattr(ns, "allow_nonproduction_recipe", False)),
            umbrella=getattr(ns, "arch", None), advisory=pinned is not None,
            inherited=frozenset(inherited))
        for line in recipe_surface.report_lines(recipe):
            out(f"  {line}")
    if res.get("checkpoint_refusal"):
        out(f"  ✗ REFUSED (checkpoint): {res['checkpoint_refusal']}")
    if res.get("recipe_refusal"):
        out(f"  ✗ REFUSED (recipe record): {res['recipe_refusal']}")
    # Deletion pass D4: a shaped-critic checkpoint. A PINNED child runs its own commit's resolve_config
    # (which still has the shaped path) — the way out the refusal names — so there it is advisory.
    _d4_advisory = pinned is not None and pinned.available
    if res.get("env_core_refusal"):
        out(("  ℹ️  advisory (CURRENT tree, NOT the pinned one): " if _d4_advisory else "  ✗ REFUSED: ")
            + res["env_core_refusal"])

    # 7d. T23 THE DESKTOP-GPU REFUSAL — `utils.desktop_gpu.check_for_run`, the very function the
    #     trainer calls at its startup, on the resolved device / debug / opt-out. NVML is read, no CUDA
    #     context is made. ADVISORY when the child runs a pinned OTHER commit: that commit's trainer
    #     carries this check only if it is newer than T23 (and its parser may not know the flag).
    from utils.desktop_gpu import check_for_run as _desktop_check
    _dev = getattr(ns, "device", None) if ns is not None else None
    if _dev is None:
        _dev = _peek_arg(child_args, "--device") or "auto"
    _dbg = bool(getattr(ns, "debug", False)) if ns is not None else ("--debug" in child_args)
    _allow = (bool(getattr(ns, "allow_desktop_gpu", False)) if ns is not None
              else "--allow-desktop-gpu" in child_args)
    desktop = _desktop_check(_dev, debug=_dbg, allow=_allow)
    _dg_advisory = pinned is not None and pinned.available
    for i, line in enumerate(desktop.lines()):
        if desktop.refused and _dg_advisory and i == 0:
            line = line.replace("✗ REFUSED", "ℹ️  advisory (CURRENT tree, NOT the pinned one)", 1)
        out(f"  {line}")

    # 7e. THE DISK-SPACE PREFLIGHT — `utils.disk_guard`, the verdict the launcher's `_prepare_session`
    #     and the trainer's startup reach. The arithmetic is printed. Never advisory: the LAUNCHER
    #     enforces it even for a pinned child (whose trainer may predate the guard).
    from main.launcher.disk_gate import verdict_for_launch as _disk_for_launch
    disk = _disk_for_launch(child_args, run_dir, ns=ns, allow=_disk_allow)
    for line in disk.lines():
        out(f"  {line}")

    # 7f. THE SUBMODULE PREFLIGHT - `utils.showdown_deps`, the verdict the launcher's `_prepare_session` enforces: the
    #     child's team validation reads `deps/pokemon-showdown` through the link the pinned worktree gets to THIS
    #     checkout's submodule (`worktree.showdown_link_source`), or this tree's own under --no-pin. Never advisory.
    from main.launcher.submodule_gate import verdict_for_launch as _deps_for_launch
    deps = _deps_for_launch(pin=pin, repo_root=get_repo_root() if pin else None)
    for line in deps.lines():
        out(f"  {line}")

    # 7g. THE CUDA-VISIBILITY PREFLIGHT - `cuda_visibility_gate`, the verdict `_prepare_session` enforces: a cuda launch
    #     whose child env (`_build_child_env`, the launcher's own env) hides every GPU dies at the child's start.
    #     Never advisory: the launcher is the only party that can see the env the child inherits.
    from main.launcher.child import _build_child_env
    from main.launcher.cuda_visibility_gate import verdict_for_launch as _cuda_for_launch
    cuda_vis = _cuda_for_launch(_dev, _build_child_env())
    for line in cuda_vis.lines():
        out(f"  {line}")

    # 7g'. THE GPU-FAULT PREFLIGHT - `gpu_fault_gate`, the verdict `_prepare_session` enforces (exit 10): a CUDA launch
    #     onto a card `utils.gpu_health` calls faulted, or while the GPU-fault marker stands. Read-only (nvidia-smi -q,
    #     the kernel log, the marker file); never advisory.
    from main.launcher.gpu_fault_gate import verdict_for_launch as _gpu_fault_for_launch
    gpu_fault = _gpu_fault_for_launch(_dev, debug=_dbg)
    for line in gpu_fault.lines():
        out(f"  {line}")

    # 7h. THE INHERITED-NICE PREFLIGHT - `nice_gate`, the verdict `run.main()` enforces before `_apply_nice`: a real GPU
    #     launch from a nice > 10 shell would train at that nice. Read-only (`getpriority`); never advisory.
    from main.launcher.nice_gate import verdict_for_launch as _nice_for_launch
    nice_v = _nice_for_launch(_dev, debug=_dbg, nice_arg=nice)
    for line in nice_v.lines():
        out(f"  {line}")

    # 8. The refusals. Same three families `main.checkargs` reports, on the same resolved namespace
    #    — but read against the CURRENT tree. When the pin names another commit AND we managed to
    #    ask that commit's parser (3b), these are ADVISORY: they describe rules the child will not
    #    run under, and treating them as refusals is exactly what made `--pin-commit` unusable.
    advisory = pinned is not None and pinned.available
    mark = "ℹ️  advisory (CURRENT tree, NOT the pinned one)" if advisory else "✗ REFUSED"
    failed = False
    if res["unknown"]:
        failed = failed or not advisory
        out(f"  {mark}: flags the CURRENT trainer parser does not know —")
        for flag, vals in res["unknown"]:
            out(f"      {flag}{' ' + ' '.join(vals) if vals else ''}")
    for flag, dep, token in res["unsatisfiable"]:
        failed = failed or not advisory
        out(f"  {mark} (extractor): {flag} requires {dep}, but the config says `{token}`")
    for combo, provenance in res["combinations"]:
        failed = failed or not advisory
        out(f"  {mark} (resolve_config): {combo.text(ns)}")
        for line in provenance:
            out(f"      · {line}")
    # Only the PARSER half is pinned. The extractor's `requires` graph and the value-conditional
    # refusals still come from the current tree, so say so rather than imply a full pinned check.
    if advisory and (res["unknown"] or res["unsatisfiable"] or res["combinations"]):
        out("      (only the PARSER is read from the pinned commit; the extractor + "
            "resolve_config rules above are this tree's)")
    # The pinned parser IS the child's parser, so its refusal is the launch's refusal — whether
    # it could not parse the argv, or the argv names a flag that exists only in THIS tree.
    if pinned is not None and refuses(pinned, child_args):
        failed = True
    # A fresh, un-pinned drift refuses here exactly as it refuses in `_prepare_session`; a PINNED
    # one is advisory (see the `advisory=` argument above) and `refuses` is already False.
    if arch is not None and arch.refuses:
        failed = True
    if (recipe is not None and recipe.refuses) or res.get("recipe_refusal") or res.get("checkpoint_refusal"):
        failed = True
    if res.get("env_core_refusal") and not _d4_advisory:
        failed = True
    # F-BI-2: the --model ARCHITECTURE verdict `checkargs.check` computed (`main.train.fork_arch`: the
    # trainer's own version build + `check_compatible`). ADVISORY when the child runs another commit.
    fork_arch = res.get("fork_arch")
    if fork_arch is not None:
        for line in fork_arch.lines(advisory=advisory):
            out(f"  {line}")
        if fork_arch.refused and not advisory:
            failed = True
    if torch_res.refusal:                 # printed with the interpreter line above
        failed = True
    if desktop.refused and not _dg_advisory:      # printed at 7d
        failed = True
    if disk.refused:                              # printed at 7e
        failed = True
    if grow_refusal is not None and not (pinned is not None and pinned.available):   # printed at 6c
        failed = True
    if human_refusal is not None and not (pinned is not None and pinned.available):  # printed at 6b'
        failed = True
    if deps.refused:                              # printed at 7f
        failed = True
    if cuda_vis.refused:                          # printed at 7g
        failed = True
    if nice_v.refused:                            # printed at 7h
        failed = True
    if gpu_fault.refused:                         # printed at 7g'
        failed = True

    if failed:
        out("  ✗ DRY RUN — this command would NOT launch. Nothing was created or modified.")
        return fatal
    out("  ✓ DRY RUN — this command would launch. Nothing was created or modified.")
    return 0
