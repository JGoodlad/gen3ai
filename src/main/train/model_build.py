"""Phase 5 — THE MODEL, and the `learn()` call itself.

Two paths, and they are deliberately parallel rather than merged: a RESUME (`--model`) loads a
checkpoint through `load_model_snapshot`'s version gate and re-applies every training-only
coefficient on top, while a FRESH run constructs `InstrumentedMaskablePPO` and derives its
`ModelVersion` from the same `build_extractor_arch_kwargs` table. Both then compile, round-trip,
save a snapshot, wire the signal handlers, seed the pool, start the watchdog and train.
"""
import contextlib
import os
import sys
import threading
import traceback

import torch

from agents.model.extractor_arch import build_extractor_arch_kwargs
from agents.model.features_extractor import Gen3FeaturesExtractor
from agents.model.model_version import ModelVersion, ModelVersionError
from agents.model.policy import Gen3DualHeadMaskablePolicy, POLICY_ACTIVATION_FN
from agents.model.resume_reapply import reapply_resume_immutable, resolved_run_level
from agents.model.snapshot import load_model_snapshot, save_model_snapshot
import agents.training.cuda_ledger as _cuda_ledger
import agents.training.update_fit as _update_fit
from agents.training.instrumented_ppo.device_batches import DEFAULT_MODE as _devb_default_mode
from agents.observation.state_encoder import Gen3ObservationEncoder
from agents.training.adaptive_lr_callback import TwoPhaseLRCallback
from agents.training.dose import kl_controller_snapshot
from agents.training.instrumented_ppo import InstrumentedMaskablePPO
from main.exit_codes import TrainExitCode
from main.launcher.ipc import emit, send_event
from main.train.checkpoint_state import _validate_or_reset_optimizer_state, require_checkpoint
from main.train.compile_surface import fresh_batch_size
from main.train.fork_arch import resume_version_build
from main.train.fork_lr import apply_fork_lr_pin, read_recorded_pin, resolve_fork_lr
from main.train.resume_sidecar import read_resume_sidecar
from main.train.lifecycle import (
    _apply_grad_checkpointing, _arm_compile_sentinel, _arm_learner_lifecycle, _maybe_compile_trainer,
    _run_roundtrip_test,
    _setup_signal_handlers,
)
from main.train.run_io import (
    _attach_run_tb_logger, _model_hparams, _run_lineage, checkpoint_sidecars, commit_checkpoint,
    require_reveal_provenance, save_exception_checkpoint,
)
from utils.logging.levels import LogLevel
from utils.torch_state_guard import INIT_NUM_THREADS_ATTR, single_thread_build


# ── The training-hparam passthroughs: ONE declared table, applied on BOTH build paths ──
#
# These sixty-odd `model.<x> = args.<x>` lines existed VERBATIM TWICE — once on the resume path
# and once on the fresh path — differing only in their trailing comments. Two copies of a list
# whose whole job is to be COMPLETE is the failure mode worth designing against here: a new
# coefficient added to one branch and not the other produces a run that silently trains with the
# class default on resume (or on fresh) and nothing anywhere reports it, because every one of
# these is a plain attribute with a plausible default. One table, applied by one function, makes
# that class unrepresentable rather than merely unlikely.
#
# Everything here is TRAINING-ONLY and resume-MUTABLE: not version-locked, never consulted by
# `check_compatible`. The resume-IMMUTABLE one (`vf_coef`) is enforced separately, before this runs.

_PLAIN = None          # model.<x> = args.<x>
_F0 = "f0"             # model.<x> = float(args.<x> or 0.0)  — None/"" coerce to 0.0
_F0_OPT = "f0?"        # ...and tolerate a namespace that has no such dest at all
_PLAIN_OPT = "plain?"  # model.<x> = args.<x> when the namespace has the dest and it is not None (else the class default)

_TRAINING_HPARAMS: "tuple[tuple[str, str | None], ...]" = (
    ("grad_accum_steps",              _PLAIN),   # 1 = off; effective batch = batch_size·K
    ("opp_belief_aux_coef",           _PLAIN),   # hidden-opp belief aux loss (0.0 = off)
    ("opp_belief_moves_weight",       _PLAIN),   # species_CE + w·moves_BCE
    ("move_belief_coef",              _PLAIN),   # move-belief reinjection loss (0.0 = off)
    ("move_belief_latent_coef",       _PLAIN),   # move-latent grading loss (0.0 = off)
    ("spread_belief_coef",            _PLAIN),   # spread-belief speed supervision (0.0 = off)
    ("hp_type_belief_coef",           _PLAIN),   # HP-type CE (0.0 = no direct CE)
    ("item_belief_coef",              _PLAIN),   # item CE (0.0 = no direct CE)
    ("policy_grad_coef",                       _PLAIN),   # policy-gradient term weight (1.0 = upstream)
    ("intent_label_bot_weight",       _PLAIN),   # gen3_intent_label_bot_weight_v1 (1.0 = off)
    # gen3_fork_v1 — the FORK ARM. All six _PLAIN: the Rust collector's fork pass reads them once per
    # collect and they never enter a forward pass or a weight shape.
    ("fork_fraction",                 _PLAIN),   # 0.0 = OFF and bit-identical
    ("fork_branches",                 _PLAIN),   # 3 = top-2 + one uniformly random legal action
    ("fork_contested_gap",            _PLAIN),   # the top-2 logit-gap QUANTILE (inert at 0.0)
    ("fork_contested_absv",           _PLAIN),   # the |V-0.5| band; 0.0 = off (see the flag)
    ("fork_max_per_battle",           _PLAIN),   # forks per episode slice (inert at 0.0)
    ("fork_crn",                      _PLAIN),   # dice | dice_and_draws (inert at 0.0)
    # gen3_magnet_kl_v1 — the trailing magnet (`agents.training.magnet`): β and the refresh cadence.
    ("magnet_kl_coef",                _F0_OPT),  # 0.0 = OFF and bit-identical
    ("magnet_refresh_steps",          _PLAIN_OPT),   # inert at 0.0
    ("magnet_anneal_steps",           _PLAIN_OPT),   # gen3_magnet_anneal_v1: 0 = no anneal (the class default)
    ("opp_intent_coef",               _F0_OPT),
    # gen3_adv_filter_v1 — the advantage filter (`instrumented_ppo.adv_filter`): the fraction of each rollout's rows
    # an update trains on. A namespace without the dest (a hand-built one) keeps the class default 1.0 = OFF.
    ("adv_filter_fraction",           _PLAIN_OPT),
    # gen3_capacity_telemetry_v1 — the live saturation early-warnings. Folds NO loss term and
    # writes no `.grad`, so an ON run's parameter updates are bit-identical to an OFF one; these
    # four only decide whether the `capacity/*` scalars exist and at what cadence.
    ("capacity_telemetry",            _PLAIN),
    ("canary_reset_steps",            _PLAIN),
    ("capacity_cosine_every",         _PLAIN),
    ("capacity_velocity_every",       _PLAIN),
)


def apply_training_hparams(model, args, *, mappings) -> None:
    """Apply every training-only hparam to `model`. Called from BOTH build paths, identically.

    The table above covers the passthroughs. The things that follow it are NOT
    passthroughs and so are deliberately not table rows: two DERIVED booleans (a different arg
    name, and a predicate over a coefficient), one DERIVED float (a diagnostic denominator read
    off a different flag). Keeping the derived ones in code rather than inventing a table dialect to hold
    them is the point — the table stays a list of names, which is the thing that has to be
    reviewable at a glance for completeness.
    """
    for name, how in _TRAINING_HPARAMS:
        if how is _F0_OPT:
            setattr(model, name, float(getattr(args, name, 0.0) or 0.0))
        elif how is _F0:
            setattr(model, name, float(getattr(args, name) or 0.0))
        elif how is _PLAIN_OPT:
            if getattr(args, name, None) is not None:
                setattr(model, name, getattr(args, name))
        else:
            setattr(model, name, getattr(args, name))

    # gen3_capacity_telemetry_v1: SAY SO at launch. Two of this instrument's properties are
    # counter-intuitive enough that a silent ON is a misreading waiting to happen — the canary's
    # state does not survive a resume, and every scalar is a TREND rather than a level.
    from agents.training.instrumented_ppo.capacity_terms import capacity_startup_banner
    _cap_line = capacity_startup_banner(model)
    if _cap_line:
        emit(_cap_line)

    # gen3_fork_lr_pin_v1 — DOSE PROVENANCE. On a resume the optimizer's saved LR wins over `--lr`
    # (which then sets only the KL ceiling), so a reader of `metadata.json` has to be able to see BOTH what the flag said and what
    # the optimizer is doing. `agents.training.dose.dose_block` reads this off the model; argparse is
    # the only place it exists, and this function is the one place both build paths meet.
    if getattr(args, "lr", None) is not None:
        model._dose_lr_flag = float(args.lr)

    # gen3_diagnostics_cadence_v1: `--diagnostics-every` (resolved: a fresh run's default, or the
    # parent's recorded value on a flagless resume), plus the two LOAD-BEARING exemptions DERIVED
    # from the consumers' own flags — each predicate is the one that registers that consumer
    # (`main.train.callbacks`), so a registered consumer can never read a thinned series.
    # (A namespace without the dest — a hand-built test namespace — keeps the class default 1.)
    model.diagnostics_every = int(getattr(args, "diagnostics_every", None) or 1)
    # gen3_trunk_precision_flag_v1: the learner's trunk rounds at the run's precision — set HERE, on both build
    # paths, before grad checkpointing and the R1 compile (which trace the classes they see). A namespace
    # without the dest (the learner golden, a test) is fp32.
    from agents.model.trunk_precision import apply_run_precision
    apply_run_precision(model, getattr(args, "trunk_precision", None))
    # gen3_edge_bias_assembly_v1 (`--edge-bias-assembly`): how the learner's `EdgeBias` delivers its families —
    # set HERE for the same reason as the precision (the R1 compile traces the path it sees). Bit-identical in
    # eager mode; a namespace without the dest keeps today's slice writes.
    from agents.model.edge_bias_assembly import apply_run_assembly
    apply_run_assembly(model, getattr(args, "edge_bias_assembly", None))
    # gen3_canary_shift_max_v1 (T37): the compile gate's / canary's CHECK-ONLY margin input — the RESOLVED flag (typed, else
    # the parent's recorded value, else None = the code's constant). Read only by `compile_regions.clip_margin_of`;
    # never by a loss, an optimizer or a bar, and never pickled (`_excluded_save_params`). A namespace without the dest is None.
    model._canary_shift_max = getattr(args, "canary_shift_max", None)
    # M5 Lane G — K9(b) behaviour-policy consistency (`--behaviour-check`): resolved per env core
    # (`rust_env_setup.resolve_env_core_args`: fatal by default — M5 Lane K9). A namespace
    # without the dest keeps it off.
    model.behaviour_check = str(getattr(args, "behaviour_check", None) or "off")
    # gen3_device_batch_mode_v1 (`--device-batch`): how train()'s micro-batches reach the device —
    # bit-identical in every mode; a namespace without the dest keeps the module default.
    model.device_batch_mode = str(getattr(args, "device_batch", None) or _devb_default_mode)
    model.rank_probe_every_update = getattr(args, "rank_tripwire", "warn") != "off"
    model.noise_terms_every_update = getattr(args, "adaptive_batch", "off") not in ("off", "total")


def _attach_magnet(model, args, model_dir, *, model_path) -> None:
    """CE-3d (`--magnet-kl-coef`): build the trailing magnet at STARTUP (`agents.training.magnet.attach`) — from the
    checkpoint's ``.magnet.pt`` sidecar on a resume, else the weights just built or loaded. It runs before the Rust
    env's startup because the collector declares T2's magnet slot iff the learner holds a magnet. OFF: a no-op."""
    from agents.training import magnet as _magnet
    from main.train.fork_lr import is_same_run_checkpoint

    _magnet.attach(model, model_path=model_path,
                   same_run=bool(model_path) and is_same_run_checkpoint(model_path, model_dir),
                   saved_coef=float(getattr(args, "_magnet_saved_coef", 0.0) or 0.0), say=emit)


def _attach_teacher(model, args, model_dir, *, model_path, current_version) -> None:
    """GROW-1 stage A (`--online-teacher`): load the frozen teacher at STARTUP (`agents.training.online_teacher
    .attach`), after the magnet and before the Rust env's startup (the collector declares T2's teacher slot iff the
    learner holds a teacher). A same-run restart must meet the teacher the run recorded
    (`online_teacher.check_recorded`). OFF: a no-op."""
    from agents.training import online_teacher as _teacher
    from main.train.fork_lr import is_same_run_checkpoint

    same_run = bool(model_path) and is_same_run_checkpoint(model_path, model_dir)
    _teacher.attach(model, args, current_version=current_version, model_path=model_path, same_run=same_run, say=emit)
    if same_run:
        _teacher.check_recorded(model, model_dir)


def _start_rust_env(env, model) -> None:
    """M5 Lane G (the Rust env core): the Rust env's STARTUP (core, T2, arena) from the model's own
    policy and hyperparameters. It must run BEFORE `--compile-trainer`: T2 deep-copies the policy as its
    slot templates, and a copy taken after the compile would carry the patched `forward` bound to the
    LEARNER's extractor."""
    startup = getattr(env, "startup", None)
    if callable(startup):
        startup(model)


def construct_fresh_learner(args, env, policy_kwargs):
    """THE FRESH learner's construction — the one site where a production run's starting weights are
    created and initialised, built at ONE torch thread (`single_thread_build`,
    `gen3_single_thread_init_v1`).

    SB3's `_build` re-initialises every Linear with `orthogonal_`, a LAPACK QR whose reduction order
    follows the thread count, so the same `--seed` built at a different core count / `OMP_NUM_THREADS`
    gave byte-different starting weights (F-X5-4). The caller's thread count is restored on return, so
    the first rollout and update run at the training thread count. A resume / fork never reaches this:
    `load_model_snapshot` is STRICT on every key, so the loaded weights overwrite the init.

    The fresh weights' per-parameter fingerprints are recorded here, before anything trains
    (`compile_regions.record_param_init`, `gen3_r1_unmoved_init_v1`): the compile gate and canary judge
    a parameter still bit-identical to its init at the FRESH bar. The record rides in every checkpoint,
    so a resume / fork / restart reads the lineage's own fresh build, never a re-derived one."""
    from agents.model.compile_regions import record_param_init
    with single_thread_build() as build_threads:
        model = InstrumentedMaskablePPO(
            Gen3DualHeadMaskablePolicy,
            env,
            verbose=1,
            learning_rate=args.lr,
            n_steps=args.n_steps,
            batch_size=args.batch_size,
            n_epochs=args.n_epochs,
            gamma=args.gamma,
            gae_lambda=float(args.policy_gae_lambda),   # gen3_policy_gae_lambda_v1 (default 0.80)
            clip_range=args.clip_range,
            clip_range_vf=args.clip_range_vf,
            ent_coef=args.ent_coef,
            vf_coef=args.vf_coef,
            device=args.device,
            seed=args.seed,
            policy_kwargs=policy_kwargs
        )
    record_param_init(model)
    # `metadata.json` `init_num_threads` (X5 A/B §7.4 precondition): the torch thread count the build RAN AT,
    # as `single_thread_build` reported it from inside the block — never the process default. A plain int on
    # the model, so SB3's `save` writes it into every checkpoint (like the init record above) and a resume /
    # fork carries it with the weights; `run_io._model_hparams` hands it to the metadata writer, whose
    # existing value always wins (`save_model_snapshot`).
    setattr(model, INIT_NUM_THREADS_ATTR, int(build_threads))
    return model


def learner_sidecars(model, model_dir: str, lr_callback):
    """`build_and_train`'s per-checkpoint sidecar writer, for the crash save and the final: the periodic checkpoint's
    writer (`run_io.checkpoint_sidecars`) on the LIVE learner's sources, the ones `main.train.callbacks` wires into
    the checkpointer: the optimizer's LR, ``n_epochs`` and the TwoPhaseLR handoff LR. Bound to ``model`` itself, so
    it is valid before ``learn()`` binds a callback, and read when a save runs."""
    return checkpoint_sidecars(
        model, model_dir,
        lr_fn=lambda: model.policy.optimizer.param_groups[0]["lr"],
        epochs_fn=lambda: model.n_epochs,
        handoff_lr_fn=(lambda: lr_callback.handoff_lr) if isinstance(lr_callback, TwoPhaseLRCallback) else None)


def commit_final_model(model, model_dir: str, version, *, sidecars, cli_args, reward_composition, lineage) -> str:
    """THE end-of-training save, ``final_model.zip``: ONE for a fresh run and a resume (`build_and_train` calls it
    after both ``learn()`` returns). `run_io.commit_checkpoint`: the zip, the run-level snapshot, the zip's own
    ``.json`` (``sidecars``: :func:`learner_sidecars`), then ``latest.txt``, which names this zip from here on.

    A completed run is forked and extended (``--steps``) from this file, and both read its ``.json`` for the
    cosine's handoff LR and the adaptive-batch K. Until 2026-12-01 only the fresh path wrote it, so a run that
    had restarted at least once ended on a final with NO sidecar (or with a stale one, the fresh process's, when
    a finished run was extended). Measured with the real trainer (`--debug`, CPU; a cosine from 3.00e-04, K moved
    2 -> 4): the extension from that final printed "No persisted handoff_lr on resume; using optimizer LR 1.00e-06
    as cosine start" (the finished cosine's floor, so the extension trained at 1.00e-06) and "ON (total): K=2",
    where the extension from the last periodic checkpoint printed "handoff=3.00e-04" and "Resumed K=4".

    Then the ``best_model/`` copy of the run-level snapshot, when the run has one. Returns the zip written."""
    def _snapshot(directory: str) -> None:
        save_model_snapshot(directory, version, hparams=_model_hparams(model), cli_args=cli_args,
                            reward_composition=reward_composition, lineage=lineage)

    final_path = os.path.join(model_dir, "final_model")
    final = commit_checkpoint(model, model_dir, final_path, sidecars=sidecars,
                              run_snapshot=lambda: _snapshot(model_dir))
    print(f"Training complete. Model saved to {final_path}")
    best_model_dir = os.path.join(model_dir, "best_model")
    if os.path.isdir(best_model_dir):
        _snapshot(best_model_dir)
    return final


@contextlib.contextmanager
def learn_crash_handler(model, model_dir: str, abort_fn, *, sidecars):
    """THE crash handler of ``model.learn``: ONE for a fresh run and a resume (`build_and_train` wraps both calls).

    For a genuine training error (never the graceful restart: that path exits 15 itself and does not reach here):

    1. CLAIM THE EXIT (P10-A2): a stop request pending when ``learn()`` raised must not let the deferred abort's
       fallback exit 15 into this save, nor turn the crash into a clean restart. If the fallback claimed it first,
       park: it is ending the process.
    2. Print the FULL traceback, so the crash is diagnosable.
    3. The crash save (`run_io.save_exception_checkpoint`): a FORENSIC zip (`exit_codes.EXCEPTION_SAVE_ZIP`) that
       ``latest.txt`` does not name, so a restart resumes the last committed checkpoint; COMMITTED only for a stop
       designed to resume from it (`exit_codes.RESUMABLE_CONTROLLED_STOPS`, the exit-6 leak stop); nothing when the
       crash says the device is untrusted. Either zip gets ``sidecars`` (:func:`learner_sidecars`): the periodic
       checkpoint's ``.json``, which the restart from a committed save reads its handoff LR and its K from.
    4. RE-RAISE: the entry point's fail-fast handler exits `exit_codes.exit_code_for(exc)` (CRASH, or the FATAL
       code of an error a restart would replay), so the launcher sees the crash. Swallowing it here once fell
       through to the normal save and "Training complete", masking a fatal crash as exit 0.

    The fresh path used to exit straight from its own handler with no save (found after `abb35095b`): a fresh run
    stopped by the leak guard before its first periodic checkpoint left nothing to restart from."""
    try:
        yield
    except Exception as e:
        if not abort_fn.stand_down("exception"):
            threading.Event().wait()   # the fallback claimed the exit first and is ending the process
        print("\n" + "🛑" * 30)
        print(f"🛑 TRAINING CRASHED: {e}")
        print("🛑" * 30, flush=True)       # the exit that follows the re-raise skips buffer flushing
        traceback.print_exc()
        # forensic; nothing when the device is untrusted
        save_exception_checkpoint(model, model_dir, e, sidecars=sidecars)
        raise


async def build_and_train(*, args, env, mappings, model_dir, cli_args, log_level, n_envs,
                          reward_config, reward_composition, annealing_mode,
                          _shutdown_event, _effective_max_lr,
                          callbacks, eval_callback, lr_callback, adaptive_ppo_callback,
                          graceful_restart_callback,
                          _maybe_seed_pool) -> None:
    """Load or construct the model, then run (and finish) the training job."""
    # THE FORK PARENT, captured here: `args.model` is the checkpoint this run forks (or resumes). See
    # `run_io._run_lineage` / `agents.training.lineage`.
    _fork_source_model = args.model

    if args.model:
        # THE zip this launch loads, from the one resolver (`--model` may be a zip, a path without `.zip` or a run
        # directory): the loader below, the optimizer realignment and the sidecar reads (`resume_sidecar`) all
        # take this file.
        model_path = require_checkpoint(args.model)

        # The current-code version for the compatibility check — the ONE construction, shared with
        # `main.checkargs` / `launcher --dry-run` (`main.train.fork_arch`, F-BI-2), so a fork they pass
        # is a fork this load accepts.
        current_version, _load_layout, _load_policy_kwargs = resume_version_build(
            args, mappings=mappings, reward_config=reward_config)
        _grow_stamp = getattr(args, "_grow_fork", None)   # B-GROW: the declared growth (`main.train.grow_fork`)

        print(f"Loading existing model from {model_path}")
        try:
            model = load_model_snapshot(
                model_path,
                env=env,
                current_version=current_version,
                device=args.device,
                enforce_vf_coef=args.vf_coef,  # FATAL if the run was started with a different vf_coef
                enforce_reward_config=reward_config,  # FATAL if victory_value/terminal_indicator/draw_penalty drift
                enforce_belief_grad_mode=args.belief_grad_mode,  # FATAL if the belief-trunk-grad mode drifts (v41)
                allow_belief_grad_mode_change=args.allow_belief_grad_mode_change,  # intentional migration
                enforce_oracle_reveal=args.oracle_reveal,  # FATAL if the observation mode drifts (v137)
                # ... unless a DIAGNOSTIC-FORK consent decided this fork's change (`main.train.diagnostic_fork`)
                oracle_reveal_fork=getattr(args, "_diagnostic_fork", None),
                # ... and a declared GROWTH lets exactly its fields differ (`check_compatible_grown`)
                grow=_grow_stamp["fields"] if _grow_stamp else None,
            )
            # gen3_belief_grad_mode_v1 MIGRATION FIX: SB3 reconstructs the extractor from the ZIP's
            # saved policy_kwargs, so the requested mode must be APPLIED to the live extractor
            # post-load (else --allow-belief-grad-mode-change is a silent no-op — the 2026-07-21
            # incident, visible as grad/*_norm_shared == 0 under 'shaping'). No-op when unchanged.
            # gen3_reveal_provenance_v1: the SAME call re-applies EVERY resume-immutable run-level attribute
            # (`agents.model.resume_reapply.SETTERS`), `oracle_reveal` included — a fork's extractor was rebuilt from
            # the PARENT's zip and read the parent's mode, which `metadata.json` then copied.
            reapply_resume_immutable(model.policy.features_extractor, resolved_run_level(args))
        except ModelVersionError as e:
            print(f"\n[ModelVersion] FATAL: {e}")
            sys.stdout.flush()  # os._exit() skips buffer flushing — make sure the reason reaches the log
            # Non-recoverable: an arch-family / vf_coef / reward-config mismatch fails the
            # SAME way on every retry. Exit with FATAL_CONFIG so the launcher gives up
            # immediately instead of auto-restarting into the identical error.
            os._exit(int(TrainExitCode.FATAL_CONFIG))
        # Guard: if a param-reorder refactor since this checkpoint desynced the position-keyed Adam
        # state, REMAP the momentum to the current params BY NAME (reading the saved order from the
        # checkpoint zip), so a reorder — same-shape (silent) or different-shape (the
        # gen3_nature_ev_belief_v1 SpreadBelief crash) — is corrected instead of scrambled. Before any
        # LR read. model_path is the resolved checkpoint zip used for the load just above.
        _validate_or_reset_optimizer_state(model, model_path)
        if _grow_stamp:
            # B-GROW (`agents.model.growth.apply_growth`): AFTER the by-name optimizer realignment, so the parent's
            # state is first aligned exactly as on any fork, then carried; the new parameters start with none. The
            # gate refuses unless the grown network is the parent's function BIT FOR BIT on real rows (CPU fp32).
            import dataclasses as _dc
            from agents.model.growth import apply_growth
            try:
                _grow_stamp.update(apply_growth(model, _grow_stamp["fields"]))
            except ModelVersionError as e:
                print(f"\n[ModelVersion] FATAL: {e}")
                sys.stdout.flush()
                os._exit(int(TrainExitCode.FATAL_CONFIG))
            current_version = _dc.replace(current_version, growth=dict(_grow_stamp))
            _fc, _os_ = _grow_stamp["function_check"], _grow_stamp["optimizer_state"]
            print(f"🌱 [GrowFork] grown: {_grow_stamp['new_parameters']['tensors']} new tensors "
                  f"({_grow_stamp['new_parameters']['elements']:,} parameters); optimizer state carried for "
                  f"{_os_['carried']}, fresh for {_os_['fresh']}"
                  + (f", COPIED for {_os_['copied']}" if "copied" in _os_ else "")
                  + f"; the parent's function BIT FOR BIT on "
                  f"{_fc['rows']} real rows (fp32 eager CPU, max |d logits| {_fc['max_abs_d_logits']:g}, "
                  f"max |d value| {_fc['max_abs_d_value']:g})", flush=True)
        model.ent_coef = args.ent_coef          # resume-only: the fresh path passes it to the ctor
        # Every training-only hparam, from the one table shared with the fresh path below.
        apply_training_hparams(model, args, mappings=mappings)
        # gen3_learner_segment_seed_v1: the load seeded the global streams from the CHECKPOINT's saved seed (a
        # fork's PARENT's); record THIS run's --seed and seed this segment's streams (`main.train.learner_seed`).
        from main.train.learner_seed import seed_loaded_learner
        _seg_seed = seed_loaded_learner(model, args.seed)
        print(f"[LearnerSeed] --seed {args.seed}: the learner's global streams seeded {_seg_seed} for the segment "
              f"at step {model.num_timesteps:,} (gen3_learner_segment_seed_v1)")
        # K9(b): where a behaviour violation's row dump is appended (`consistency.VIOLATION_DUMP`).
        model.behaviour_dump_dir = model_dir
        model.vf_coef = args.vf_coef  # == the saved value (enforced above); set explicitly for parity
        # gen3_policy_gae_lambda_v1: `--policy-gae-lambda`, resolved by `_resolve` (a flagless resume
        # INHERITS the parent's recorded value; a pre-v123 parent migrates to the old hardcoded 0.80).
        model.gae_lambda = float(args.policy_gae_lambda)
        # Resume-path LR setup. Phase determines whether we read from the
        # optimizer (Phase 1, KL-driven) or compute the cosine (Phase 2).
        saved_lr: float | None = None  # only set in branches that read it
        if annealing_mode:
            t = model.num_timesteps
            if lr_callback.phase(t) == 1:
                # Phase 1: KL-driven adaptation continues from the optimizer's saved
                # LR. --lr is a fresh run's SEED; on resume it is not the rate, so the
                # controller can keep whatever rate Phase 1 had settled on. The
                # saved LR is still clamped into [min_lr, max_lr], whose top is
                # 2 x this launch's --lr when --max-lr is unset.
                saved_lr = model.policy.optimizer.param_groups[0]["lr"]
                resume_lr = saved_lr
                resume_lr_clamped = max(args.min_lr, min(resume_lr, _effective_max_lr))
                if resume_lr_clamped != resume_lr:
                    print(
                        f"[TwoPhaseLR] Clamping resume LR {resume_lr:.2e} → {resume_lr_clamped:.2e} "
                        f"to fit [{args.min_lr:.2e}, {_effective_max_lr:.2e}] (saved={saved_lr:.2e})."
                    )
                resume_lr = resume_lr_clamped
                model.lr_schedule = lambda _: resume_lr
                lr_callback._current_lr = resume_lr
                lr_detail = f"Phase 1 adaptive, saved={saved_lr:.2e} (arg --lr={args.lr:.2e} is not the rate on a resume; KL ceiling {_effective_max_lr:.2e})"
                send_event(
                    f"▶️ Resuming TwoPhaseLR Phase 1 at LR {resume_lr:.2e}, step {t:,} "
                    f"(anneal_start={args.anneal_lr_start_steps:,})"
                )
            else:
                # Phase 2: cosine decay. handoff_lr was passed to the constructor from the sidecar. With none
                # recorded, the optimizer's LR is the cosine's start ONLY when the checkpoint writer's sidecar
                # says the save had no handoff yet (a parent with no cosine, or a save between the crossing step
                # and its rollout's end). A zip with no such sidecar REFUSES (`ResumeSidecarError`, FATAL_CONFIG):
                # its optimizer LR may already carry the cosine's decay.
                if lr_callback.handoff_lr is None:
                    read_resume_sidecar(model_path).require_handoff_source()
                    lr_callback._handoff_lr = model.policy.optimizer.param_groups[0]["lr"]
                    print(
                        f"[TwoPhaseLR] No persisted handoff_lr on resume; "
                        f"using optimizer LR {lr_callback._handoff_lr:.2e} as cosine start."
                    )
                resume_lr = lr_callback._cosine_lr_at(t)
                model.lr_schedule = lambda _: resume_lr
                lr_callback._current_lr = resume_lr
                lr_detail = (
                    f"Phase 2 cosine, handoff={lr_callback.handoff_lr:.2e} → "
                    f"min={args.anneal_min_lr:.2e}"
                )
                send_event(
                    f"▶️ Resuming TwoPhaseLR Phase 2 (cosine) at LR {resume_lr:.2e}, step {t:,} "
                    f"(handoff={lr_callback.handoff_lr:.2e}, target={args.anneal_min_lr:.2e} at {args.steps:,})"
                )
        else:
            # Pure adaptive: resume LR from optimizer state. --lr is a fresh run's
            # SEED; on resume the controller keeps whatever rate it had
            # settled on. The saved LR is still clamped into [min_lr, max_lr],
            # whose top is 2 x this launch's --lr when --max-lr is unset.
            saved_lr = model.policy.optimizer.param_groups[0]["lr"]
            resume_lr = saved_lr
            resume_lr_clamped = max(args.min_lr, min(resume_lr, _effective_max_lr))
            if resume_lr_clamped != resume_lr:
                print(
                    f"[AdaptiveLR] Clamping resume LR {resume_lr:.2e} → {resume_lr_clamped:.2e} "
                    f"to fit [{args.min_lr:.2e}, {_effective_max_lr:.2e}] (saved={saved_lr:.2e})."
                )
            resume_lr = resume_lr_clamped
            model.lr_schedule = lambda _: resume_lr
            adaptive_ppo_callback._current_lr = resume_lr
            lr_detail = f"saved={saved_lr:.2e} (arg --lr={args.lr:.2e} is not the rate on a resume; KL ceiling {_effective_max_lr:.2e})"
            send_event(f"▶️ Resuming at LR {resume_lr:.2e}, epochs {args.n_epochs} (checkpoint LR={saved_lr:.2e})")
        # gen3_fork_lr_pin_v1 — `--fork-lr`. LAST WORD on the LR, deliberately after both branches
        # above: under `--fork-lr-freeze` a Phase-2 resume would otherwise have just installed a
        # cosine value into the controller's `_current_lr`, and the freeze holds whatever is there.
        # The fork-vs-restart discrimination (and the reason a periodic restart must NOT re-pin) is
        # in `main.train.fork_lr`.
        _fork_decision = resolve_fork_lr(
            fork_lr=getattr(args, "fork_lr", None),
            fork_lr_freeze=bool(getattr(args, "fork_lr_freeze", False)),
            model_path=model_path, model_dir=model_dir)
        if _fork_decision.apply or getattr(args, "fork_lr", None) is not None:
            emit(f"🎚️ [ForkLR] {_fork_decision.reason}")
        if _fork_decision.apply:
            model._fork_lr_pin = apply_fork_lr_pin(
                model, _fork_decision, lr_callback=lr_callback,
                min_lr=args.min_lr, max_lr=_effective_max_lr, source_model=model_path)
            resume_lr = model.policy.optimizer.param_groups[0]["lr"]
            lr_detail = (f"PINNED by --fork-lr to {resume_lr:.2e}"
                         + (" and FROZEN" if _fork_decision.frozen else ""))
        else:
            # Carry any recorded pin forward so a restart's metadata still states what this run's
            # step size was set to and by what — a provenance block that evaporates on restart is
            # worse than none, because the run reads as if it had never been pinned.
            model._fork_lr_pin = read_recorded_pin(model_dir)
        # PLAIN DATA, taken AFTER the pin so a `--fork-lr-freeze` is captured. Never the callback
        # itself — it back-references the model and SB3's Logger, which cloudpickle cannot save.
        model._dose_kl = kl_controller_snapshot(lr_callback)
        model.n_epochs = args.n_epochs   # resume-only: the fresh path passes it to the ctor
        # (`grad_accum_steps` was set here too, and again on the fresh path — it is now one row
        #  in `_TRAINING_HPARAMS`, applied on both. Nothing between there and here reads it.)
        model.clip_range = lambda _: args.clip_range
        # None must stay a bare None (disabled), not `lambda _: None` — SB3 / the
        # instrumented update branch on `clip_range_vf is None`, and a callable is not None.
        model.clip_range_vf = None if args.clip_range_vf is None else (lambda _: args.clip_range_vf)

        remaining_steps = args.steps - model.num_timesteps
        if remaining_steps <= 0:
            print(f"Training already complete ({model.num_timesteps:,} / {args.steps:,} steps)")
            sys.exit(TrainExitCode.COMPLETE)
        print(f"Continuing Training (Steps: {remaining_steps:,} remaining of {args.steps:,}, LR: {resume_lr:.2e} ({lr_detail}))")
        # The discount is the namespace's constant (1.0, deletion pass P11b deleted `--gamma`), but SB3
        # restores the CHECKPOINT's own gamma on a resume (like `--lr`), so what is in force is the
        # checkpoint's. STATE a difference rather than let a resumed run silently discount differently from
        # what the code says, and RE-POINT the reward config's copy at the value actually in force (it is
        # recorded, and hashed into `reward_config_digest`).
        if abs(float(reward_config.gamma) - float(model.gamma)) > 1e-12:
            print(f"[Resume] gamma: using the checkpoint's {float(model.gamma):g} "
                  f"(the trainer's constant {float(reward_config.gamma):g} is not applied on a resume, like --lr); "
                  f"the reward config's copy follows it.")
            reward_config.gamma = float(model.gamma)
        _ledger = _cuda_ledger.start(model.device)   # gen3_cuda_ledger_v1: where the card goes
        _attach_magnet(model, args, model_dir, model_path=model_path)   # CE-3d: BEFORE the collector declares its slots
        _attach_teacher(model, args, model_dir, model_path=model_path, current_version=current_version)   # GROW-1 A
        _start_rust_env(env, model)   # M5 Lane G: BEFORE the trainer's compile step
        _ledger.mark("rust env core (T2 slots, staging, arena)")
        _maybe_compile_trainer(model, args)
        _run_roundtrip_test(model, _load_layout, _load_policy_kwargs, debug=args.debug)
        _apply_grad_checkpointing(model, args.grad_checkpointing)
        _arm_compile_sentinel(model, args)   # gen3_compile_sentinel_v1: reset, prewarm, lock
        _ledger.mark("compiled regions: gate + prewarm + lock")
        _arm_learner_lifecycle(model, args)  # K6 gen3_learner_freeze_v1: declare, then freeze guard
        _ledger.mark("optimizer state declared (Adam m, v) + lifecycle")
        _ledger.report(model_dir)
        # gen3_update_fit_v1: RUN one dry update (restored exactly) and refuse a first update that
        # would not fit with the declared headroom — at startup, never an OOM at update 1.
        _fit = _update_fit.check_update_fits(model, model_dir)
        if _fit:
            print(_fit, flush=True)
        # gen3_run_lineage_v1 — written ONCE at fork creation and preserved by every later save.
        # `None` on a same-run restart, which is what keeps the recorded parent immutable.
        _lineage = _run_lineage(args, model_dir, model_path=_fork_source_model,
                                fork_step=int(getattr(model, "num_timesteps", 0) or 0))
        require_reveal_provenance(model, current_version)   # gen3_reveal_provenance_v1: FATAL_CONFIG on a wrong record
        save_model_snapshot(model_dir, current_version, hparams=_model_hparams(model), cli_args=cli_args,
                            reward_composition=reward_composition, lineage=_lineage)
        # gen3_tb_inherit_v1 — a FORK inherits its parent's scalar curves (steps <= fork_step),
        # so its TensorBoard reads from step 0 instead of starting mid-air. Driven off the very
        # block just recorded above: `_lineage` is non-None ONLY on a fork (build_lineage returns
        # None on a same-run restart via `fork_lr.is_same_run_checkpoint`), and the parent +
        # fork_step are read out of it — so the curve a fork inherits and the parent it claims
        # cannot disagree. Runs BEFORE _attach_run_tb_logger so the prefix is in place before the
        # run's own writer opens. Never raises: it returns a reason instead (see the module).
        from agents.training.tb_inherit import inherit_from_lineage as _inherit_tb
        print(_inherit_tb(model_dir, _lineage,
                          enabled=bool(getattr(args, "tb_inherit", True))).describe())

        _abort_fn = _setup_signal_handlers(
            model, model_dir, _shutdown_event, current_version,
            lambda: model.policy.optimizer.param_groups[0]["lr"],
            lambda: model.n_epochs,
            handoff_lr_fn=(
                (lambda: lr_callback.handoff_lr)
                if isinstance(lr_callback, TwoPhaseLRCallback) else None
            ),
        )
        if eval_callback is not None:
            # P10-A2: the in-process Rust eval cycle's own safe points (every host step).
            eval_callback.safe_point_fn = _abort_fn.safe_point
        graceful_restart_callback.abort_fn = _abort_fn
        # gen3_deferred_abort_v1: a stop signal only records the request; it runs at these safe points.
        graceful_restart_callback.safe_point_fn = _abort_fn.safe_point
        graceful_restart_callback.disk_stop_fn = _abort_fn.disk_stop     # utils.disk_guard's clean stop

        # Seed the pool from these weights iff self-play is active and the pool is empty
        # (no env rebuild — workers re-scan the dir on demand). No-op when below threshold
        # or the pool already has snapshots.
        _maybe_seed_pool(model)

        _attach_run_tb_logger(model, model_dir)  # TB → <model_dir>/tb/ (resumes append to it)
        _sidecars = learner_sidecars(model, model_dir, lr_callback)   # the crash save's and the final's
        with learn_crash_handler(model, model_dir, _abort_fn, sidecars=_sidecars):
            # `remaining_steps`, NOT `args.steps`. SB3's `_setup_learn` does
            # `total_timesteps += self.num_timesteps` whenever `reset_num_timesteps=False`, so
            # passing the ABSOLUTE target here re-adds the steps already trained and silently
            # doubles the budget: a resume at 24.08M with --steps 25M retargeted to ~49M. The run
            # printed "915,520 remaining of 25,000,000" and kept going 1M steps past the target —
            # the message was computed correctly and then not used. gen-9 hit this too (it was at
            # 26M against a 25M budget and had to be killed by hand); gen-10 reached 26.05M.
            from main.train.learner_seed import check_declared_seed
            check_declared_seed(model, args.seed)      # gen3_learner_segment_seed_v1: FATAL_CONFIG on a mismatch
            model.learn(total_timesteps=remaining_steps, callback=callbacks,
                        reset_num_timesteps=False)

        # Training is over: claim the exit (the deferred abort's fallback can no longer fire into the
        # final save; gen3_deferred_abort_v1), then say so (every waiter on the event reads it).
        if not _abort_fn.stand_down():
            threading.Event().wait()   # the fallback claimed the exit first and is ending the process
        _shutdown_event.set()
        commit_final_model(model, model_dir, current_version, sidecars=_sidecars, cli_args=cli_args,
                           reward_composition=reward_composition, lineage=_lineage)
    else:
        print(f"Starting NEW Training (Parallel x{n_envs}, Batch: {args.batch_size}, Epochs: {args.n_epochs})")
        # model_dir and unique_id are now pre-defined earlier in main()
        
        # Initialize a dummy encoder to get the handoff kwargs
        # Initialize a dummy encoder to get the layout handoff kwargs, then layer every
        # version-checked arch toggle on top via the SHARED table (agents.model.extractor_arch)
        # that the resume path above also uses.
        temp_encoder = Gen3ObservationEncoder(mappings)
        extractor_kwargs = build_extractor_arch_kwargs(
            args, base=temp_encoder.get_features_extractor_kwargs())

        policy_kwargs = {
            "features_extractor_class": Gen3FeaturesExtractor,
            "features_extractor_kwargs": extractor_kwargs,
            "net_arch": [512, 512],
            # gen3_policy_activation_pin_v1: pin the tower's nonlinearity instead of inheriting
            # sb3-contrib's signature default. Same value the default gives today (nn.Tanh), so
            # this is behaviour-neutral — see agents.model.policy.POLICY_ACTIVATION_FN for why an
            # unpinned activation is invisible to check_compatible.
            "activation_fn": POLICY_ACTIVATION_FN,
            "optimizer_class": torch.optim.AdamW,
            "optimizer_kwargs": {"weight_decay": args.weight_decay, "eps": 1e-5},
            # gen3_winprob_critic_mode_v1: 'shaped' (the default) is byte-identical to every
            # generation to date; 'winprob' routes _critic_value to sigmoid(win_head logit).
            "critic": args.critic,
        }
        
        # --- Model Initialization ---
        # ONE rule with the shared compile cache's key (`compile_surface.effective_compile_args`).
        _capped = fresh_batch_size(batch_size=args.batch_size, n_steps=args.n_steps, n_envs=n_envs)
        if _capped != args.batch_size:
            print(f"Note: Capping batch_size from {args.batch_size} to {_capped} to match rollout capacity.")
            args.batch_size = _capped

        model = construct_fresh_learner(args, env, policy_kwargs)

        # Every training-only hparam, from the one table shared with the resume path above.
        apply_training_hparams(model, args, mappings=mappings)
        model.behaviour_dump_dir = model_dir   # K9(b) row dumps (as on the resume path above)
        model._dose_kl = kl_controller_snapshot(lr_callback)   # plain data, never the callback
        model._fork_lr_pin = None          # a FRESH run cannot be pinned — `--fork-lr` is refused there
        version = ModelVersion.from_layout_and_policy_kwargs(
            extractor_kwargs["layout"], policy_kwargs, vf_coef=args.vf_coef,
            reward_config=reward_config,
            opp_belief_aux_coef=args.opp_belief_aux_coef,
            move_belief_coef=args.move_belief_coef,
            move_belief_latent_coef=args.move_belief_latent_coef,
            spread_belief_coef=args.spread_belief_coef,
            hp_type_belief_coef=args.hp_type_belief_coef,
            item_belief_coef=args.item_belief_coef,
            arch_source=getattr(args, "arch_source", None),
            policy_grad_coef=args.policy_grad_coef,
            intent_label_bot_weight=args.intent_label_bot_weight,
            policy_gae_lambda=args.policy_gae_lambda,
            diagnostics_every=args.diagnostics_every,
            opp_intent_coef=float(args.opp_intent_coef or 0.0),
            fork_fraction=args.fork_fraction,
            fork_branches=args.fork_branches,
            fork_contested_gap=args.fork_contested_gap,
            fork_contested_absv=args.fork_contested_absv,
            fork_max_per_battle=args.fork_max_per_battle,
            fork_crn=args.fork_crn,
            # gen3_eval_sentinel_greedy_default_v1 (v112): the EVAL REGIME + the gate it
            # derives, so a flagless resume reads its own regime back instead of crossing
            # an opponent-regime boundary. Both are RESOLVED by `resolve_config`.
            eval_sentinel_greedy=args.eval_sentinel_greedy,
            promote_threshold=args.promote_threshold,
            eval_mirrored_pairs=args.eval_mirrored_pairs,
            promotion_sprt=args.promotion_sprt,
            trunk_precision=args.trunk_precision,
            canary_shift_max=args.canary_shift_max,
            magnet_kl_coef=args.magnet_kl_coef,
            magnet_refresh_steps=args.magnet_refresh_steps,
            capacity_telemetry=args.capacity_telemetry,
            canary_reset_steps=args.canary_reset_steps,
            capacity_cosine_every=args.capacity_cosine_every,
            capacity_velocity_every=args.capacity_velocity_every,
            rank_tripwire=args.rank_tripwire,
            rank_tripwire_drop=args.rank_tripwire_drop,
        )
        # (A `PBRS_GAMMA == model.gamma` assert lived here while the reward folded hand potentials;
        # it went with them in the shaped-reward deletion, 2026-09-26.)
        # `--human-data init:<model>@1`: the registered clone's trained tensors, into the FRESH learner, before the
        # env core copies the weights and before anything compiles (`human_data_setup.apply_init`; FATAL_CONFIG).
        from main.train.human_data_setup import apply_init as _apply_human_init
        _apply_human_init(model, args, version, emit=emit)
        _ledger = _cuda_ledger.start(model.device)   # gen3_cuda_ledger_v1: where the card goes
        _attach_magnet(model, args, model_dir, model_path=None)   # CE-3d: BEFORE the collector declares its slots
        _attach_teacher(model, args, model_dir, model_path=None, current_version=version)   # GROW-1 stage A
        _start_rust_env(env, model)   # M5 Lane G: BEFORE the trainer's compile step
        _ledger.mark("rust env core (T2 slots, staging, arena)")
        _maybe_compile_trainer(model, args)
        _run_roundtrip_test(model, extractor_kwargs["layout"], policy_kwargs, debug=args.debug)
        _apply_grad_checkpointing(model, args.grad_checkpointing)
        _arm_compile_sentinel(model, args)   # gen3_compile_sentinel_v1: reset, prewarm, lock
        _ledger.mark("compiled regions: gate + prewarm + lock")
        _arm_learner_lifecycle(model, args)  # K6 gen3_learner_freeze_v1: declare, then freeze guard
        _ledger.mark("optimizer state declared (Adam m, v) + lifecycle")
        _ledger.report(model_dir)
        # gen3_update_fit_v1: RUN one dry update (restored exactly) and refuse a first update that
        # would not fit with the declared headroom — at startup, never an OOM at update 1.
        _fit = _update_fit.check_update_fits(model, model_dir)
        if _fit:
            print(_fit, flush=True)
        # gen3_run_lineage_v1 — a FRESH run states the explicit null form (`fork_parent: null,
        # role: "fresh"`), because "no block" and "no parent" are different facts.
        _lineage = _run_lineage(args, model_dir, model_path=None,
                                fork_step=int(getattr(model, "num_timesteps", 0) or 0))
        require_reveal_provenance(model, version)   # gen3_reveal_provenance_v1: FATAL_CONFIG on a wrong record
        save_model_snapshot(model_dir, version, hparams=_model_hparams(model), cli_args=cli_args,
                                reward_composition=reward_composition, lineage=_lineage)

        _abort_fn = _setup_signal_handlers(
            model, model_dir, _shutdown_event, version,
            lambda: model.policy.optimizer.param_groups[0]["lr"],
            lambda: model.n_epochs,
            handoff_lr_fn=(
                (lambda: lr_callback.handoff_lr)
                if isinstance(lr_callback, TwoPhaseLRCallback) else None
            ),
        )
        if eval_callback is not None:
            # P10-A2: the in-process Rust eval cycle's own safe points (every host step).
            eval_callback.safe_point_fn = _abort_fn.safe_point
        graceful_restart_callback.abort_fn = _abort_fn
        # gen3_deferred_abort_v1: a stop signal only records the request; it runs at these safe points.
        graceful_restart_callback.safe_point_fn = _abort_fn.safe_point
        graceful_restart_callback.disk_stop_fn = _abort_fn.disk_stop     # utils.disk_guard's clean stop

        # Seed the pool from these weights iff self-play is active and the pool is empty
        # (no env rebuild — workers re-scan the dir on demand).
        _maybe_seed_pool(model)

        _attach_run_tb_logger(model, model_dir)  # TB → <model_dir>/tb/
        _sidecars = learner_sidecars(model, model_dir, lr_callback)   # the crash save's and the final's
        with learn_crash_handler(model, model_dir, _abort_fn, sidecars=_sidecars):   # the resume path's handler
            if log_level >= LogLevel.DETAILED:
                from sb3_contrib.common.maskable.utils import is_masking_supported
                print(f"✅ [DEBUG] Masking supported for env: {is_masking_supported(env)}")
            # FRESH run: `num_timesteps` is 0, so SB3's `total_timesteps += num_timesteps` is a
            # no-op and the absolute target is correct here. The RESUME site must pass the REMAINING
            # budget instead — see the note there.
            from main.train.learner_seed import check_declared_seed
            check_declared_seed(model, args.seed)      # gen3_learner_segment_seed_v1: FATAL_CONFIG on a mismatch
            model.learn(total_timesteps=args.steps, callback=callbacks, reset_num_timesteps=False)

        # Training is over (see the resume path's note).
        if not _abort_fn.stand_down():
            threading.Event().wait()
        _shutdown_event.set()
        commit_final_model(model, model_dir, version, sidecars=_sidecars, cli_args=cli_args,   # the SAME final save
                           reward_composition=reward_composition, lineage=_lineage)
