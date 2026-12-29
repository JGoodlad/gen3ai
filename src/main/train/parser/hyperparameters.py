"""The `# --- Hyperparameter Flags (Optimized for GPU) ---` section: the PPO/optimizer
knobs and the vec-env shape.

Lifted VERBATIM out of the old single-file `parser.py` (lines 179-259); the flags
keep their original relative order, which is the order `--help` renders.
"""
import argparse


def _adv_filter_fraction(text: str) -> float:
    """`--adv-filter-fraction`: a float in (0, 1]; 1.0 is OFF."""
    try:
        value = float(text)
    except ValueError:
        raise argparse.ArgumentTypeError(f"--adv-filter-fraction takes a number in (0, 1], got {text!r}")
    if not 0.0 < value <= 1.0:
        raise argparse.ArgumentTypeError(f"--adv-filter-fraction must be in (0, 1] (1.0 = off), got {text!r}")
    return value


def add_hyperparameter_flags(parser: argparse.ArgumentParser) -> None:
    """Add this family's flags to `parser`, in their original order."""
    # --- Hyperparameter Flags (Optimized for GPU) ---
    parser.add_argument("--batch-size", type=int, default=4096, help="PPO mini-batch size")
    parser.add_argument("--grad-accum-steps", "--grad_accum_steps", dest="grad_accum_steps",
                        type=int, default=1,
                        help="Gradient accumulation: sum the gradients of K --batch-size MICRO-batches "
                             "and step the optimizer ONCE per group of K, giving the EXACT gradient of a "
                             "(batch_size·K) batch at the GPU-memory cost of batch_size (only one "
                             "micro-batch's activations are ever held). 1 = OFF (one step per minibatch, "
                             "byte-identical to stock). Use it to keep a large effective batch when the "
                             "full minibatch OOMs: e.g. --batch-size 4096 --grad-accum-steps 4 ≈ "
                             "--batch-size 16384 at ¼ the activation peak. A train-loop knob (not "
                             "version-locked); pass it on every resume like --batch-size. With "
                             "--adaptive-batch this value is the STARTING K only — the controller "
                             "owns it afterwards and persists it in the checkpoint sidecar.")
    parser.add_argument("--adaptive-batch", "--adaptive_batch", dest="adaptive_batch",
                        choices=["off", "total", "policy"], default="off",
                        help="FEEDBACK LOOP ON THE EFFECTIVE BATCH (gen3_adaptive_batch_v1): hold a "
                             "gradient-noise-scale ratio near --adaptive-batch-target by moving "
                             "--grad-accum-steps K (doubling/halving), never --batch-size — so every "
                             "forward shape is unchanged (--compile-trainer sees nothing), the "
                             "activation peak is unchanged, and the new effective batch is EXACT "
                             "rather than approximated. off (default) = no controller, no callback, "
                             "byte-identical. 'policy' steers by train/noise_scale_ratio_policy (the "
                             "clipped surrogate's OWN noise scale) and is the one to use: on this tree "
                             "the total gradient is ~100%% the value term plus a dozen dense "
                             "supervised aux heads, so the total reads 'over-batched' (0.001-0.06 "
                             "measured) on runs whose policy term reads 'noise-limited' (2.7-6.2 on "
                             "the same calls) — sizing on the total there shrinks the batch the "
                             "policy gradient needed. It REQUIRES the per-term probe "
                             "($GEN3AI_NOISE_SCALE_PER_TERM, on by default). 'total' steers by the "
                             "legacy scalar train/noise_scale_ratio. TRAINING-only (not "
                             "version-locked); the loop's K survives a launcher restart via the "
                             "checkpoint sidecar.")
    parser.add_argument("--adaptive-batch-target", "--adaptive_batch_target",
                        dest="adaptive_batch_target", type=float, default=1.0,
                        help="The noise-scale ratio --adaptive-batch holds. 1.0 (default) = keep the "
                             "critical batch equal to the effective batch, McCandlish's sweet spot. "
                             ">1 deliberately runs noise-limited (more, cheaper update steps); <1 "
                             "deliberately over-batches.")
    parser.add_argument("--adaptive-batch-band", "--adaptive_batch_band",
                        dest="adaptive_batch_band", type=float, default=2.0,
                        help="MULTIPLICATIVE no-op band around the target: the loop acts only when the "
                             "smoothed ratio leaves [target/band, target*band]. Default 2.0, mirroring "
                             "the KL lr controller's kl_factor. A K move changes the ratio by exactly "
                             "2x, so a correction can only overshoot to the OTHER side of the band "
                             "when band^2 < 2 — at any band >= sqrt(2) (~1.414) one move can never "
                             "cross the band and the loop settles. Measured: 1.41 chatters, 1.50 does "
                             "not. Use a narrower band only to force movement in a short smoke.")
    parser.add_argument("--adaptive-batch-min-accum", "--adaptive_batch_min_accum",
                        dest="adaptive_batch_min_accum", type=int, default=1,
                        help="Lower clamp on K. NOTE the loop raises an effective floor of 2 and says "
                             "so: the noise-scale estimator needs gradient norms at TWO batch sizes "
                             "and gets the second from the accumulation group, so at K=1 it emits "
                             "nothing and the controller would be permanently blind.")
    parser.add_argument("--adaptive-batch-max-accum", "--adaptive_batch_max_accum",
                        dest="adaptive_batch_max_accum", type=int, default=32,
                        help="Upper clamp on K. At --batch-size 2048 the default 32 tops out at an "
                             "effective batch of 65536. The clamp is reported once when the ratio "
                             "wants past it.")
    parser.add_argument("--adaptive-batch-every", "--adaptive_batch_every",
                        dest="adaptive_batch_every", type=int, default=4,
                        help="Minimum rollouts between K moves (default 4). The batch loop must be the "
                             "SLOWER of the two controllers so it and the KL lr loop do not fight, and "
                             "the separation is really in the SIGNALS: the lr loop reads a KL EMA with "
                             "alpha=0.20 (half-life ~3 rollouts) while this reads the noise-scale EMA "
                             "at decay 0.99 (a several-hundred-call window), i.e. ~30-100x "
                             "slower-moving. This cadence is the second-order guard on top of that.")
    parser.add_argument("--checkpoint-every-steps", "--checkpoint_every_steps",
                        dest="checkpoint_every_steps", type=int, default=None,
                        help="TOTAL-ENV-STEP interval between periodic checkpoints (summed over every env, "
                             "so independent of --n-envs). Default None = 2,400,000 env steps "
                             "(DEFAULT_CHECKPOINT_EVERY_ENV_STEPS; the old hardcoded 50000 VEC-ENV "
                             "CALLS at --n-envs 48, which at N=2048 had become ~102M). A save lands "
                             "at the first callback call whose num_timesteps reaches the next "
                             "multiple of this, under every collector (sync, rust, --async-rollout "
                             "waves); the multiples are global, so a resumed run saves next at the "
                             "first multiple above its resume step. Lower it "
                             "when an out-of-process consumer reloads the newest checkpoint. "
                             "A train-loop knob (not version-locked); pass it on every "
                             "resume like --batch-size.")
    parser.add_argument("--n-epochs", type=int, default=5, help="PPO optimization epochs")
    parser.add_argument("--adv-filter-fraction", "--adv_filter_fraction", dest="adv_filter_fraction",
                        type=_adv_filter_fraction, default=1.0, metavar="K",
                        help="THE ADVANTAGE FILTER (gen3_adv_filter_v1; agents/training/instrumented_ppo/"
                             "adv_filter.py; default 1.0 = OFF, today's update). Train each update on the fraction K "
                             "of the rollout's rows with the largest ABSOLUTE advantage, normalised over the whole "
                             "rollout, and never forward the rest (Ataraxos and the Generals.io agent use 0.25). "
                             "EVERY loss term (policy, value, entropy, beliefs) is computed on the kept rows only; "
                             "the micro-batch size is unchanged, so a pass costs K of today's and takes K of its "
                             "optimizer steps. The kept count is round(K x rows / batch-size) whole micro-batches "
                             "and must hold one full accumulation group: type the --grad-accum-steps the arm means. "
                             "A RECIPE lever: train/approx_kl, clip_fraction, value and belief losses are read on "
                             "the kept rows (designs/training/ppo_step.md \"The advantage filter\"). Refused with "
                             "--overlap-collect, --fork-fraction > 0 and --adaptive-batch. Recorded in "
                             "metadata.json's cli_args and INHERITED by a flagless fork or resume.")
    parser.add_argument("--lr", type=float, default=3e-4, help="Initial learning rate (AdaptiveLRCallback adjusts from here). On a resume the "
                             "checkpoint's rate trains instead, and this sets only the KL controller's ceiling "
                             "(2 x it, unless --max-lr is set)")
    from main.train.grow_fork import grow_spec as _grow_spec
    parser.add_argument("--grow", dest="grow", type=_grow_spec, action="append", default=None,
                        metavar="FIELD=VALUE",
                        help="FORK-ONLY (B-GROW, gen3_grow_fork_v1): DECLARE a function-preserving growth of the "
                             "parent's network — VALUE is the child's, the parent's is read from the --model "
                             "checkpoint's model_config.json. Built today: trunk_layers (e.g. --grow trunk_layers=4 "
                             "appends identity-init trunk rounds) and trunk_ffn_by_kind (--grow trunk_ffn_by_kind=on "
                             "splits every round's FFN into per-token-kind experts, each a copy of the shared FFN); "
                             "the child is the parent's function bit for bit at the fork, proven on real rows before "
                             "training. The parent's weights load strictly, its optimizer state carries, new identity "
                             "rounds start with fresh Adam moments and copied experts with their source's; the "
                             "seeded self-play pool grows the same way. Recorded in the lineage block (grow) and "
                             "model_config.json (growth). Refused on a fresh run, a same-run resume, a shrink, or "
                             "beside the field's own flag. trunk_ffn_by_kind / opp_intent_grad_mode are declared "
                             "but not built (B-KFFN / B-INT). See agents.model.growth.")
    parser.add_argument("--fork-lr", "--fork_lr", dest="fork_lr", type=float, default=None,
                        help="RESUME-ONLY: pin the step size of a FORK. On a resume the optimizer's "
                             "saved LR wins over --lr, so a fork silently "
                             "inherits whatever rate the parent's KL controller had annealed to "
                             "(measured: 5.8e-5 / 2.8e-5 / 1.0e-4 across three folds that were all "
                             "launched with the same --lr). This sets the optimizer LR *and* "
                             "model.lr_schedule at load, and seeds the KL controller from it, so the "
                             "fold's DOSE (lr x n_epochs / (batch_size*grad_accum_steps)) is a chosen "
                             "quantity rather than an inherited one. Applied ONLY on a genuine fork — "
                             "a checkpoint from OUTSIDE the target run dir; a launcher PERIODIC "
                             "RESTART (same run, same argv, its own checkpoint) never re-applies it, "
                             "so the controller keeps adapting from where it was. Refused on a fresh "
                             "run (use --lr there). Recorded in metadata.json's `dose` block.")
    parser.add_argument("--fork-lr-freeze", "--fork_lr_freeze", dest="fork_lr_freeze",
                        action="store_true",
                        help="With --fork-lr: also DISABLE the KL-driven LR controller for this run, "
                             "so the LR stays at --fork-lr exactly (the [--min-lr, --max-lr] bounds "
                             "still apply to the pinned value, and the two-phase cosine is held too). "
                             "A fold experiment wants a CONSTANT, recordable step size — an adapting "
                             "LR makes the dose a per-rollout variable nothing records. Unlike the pin "
                             "itself the freeze is a property of the RUN and DOES survive every "
                             "periodic restart.")
    parser.add_argument("--allow-inherited-fork-lr", dest="allow_inherited_fork_lr",
                        action="store_true",
                        help="RESEARCH override: allow this FORK to inherit a parent whose LR was "
                             "PINNED and FROZEN (--fork-lr-freeze) without naming a --fork-lr of "
                             "its own. OFF by default, and that combination is a startup FATAL "
                             "(gen3_fork_lr_inherit_guard_v1): a fork inherits the parent's "
                             "optimizer LR but NOT its freeze, so the KL controller starts live at "
                             "a rate that was chosen precisely because it should not move, and the "
                             "run's dose is neither the parent's nor one anybody selected. The "
                             "three era-2 exploiters (2026-09-20) did exactly this — 2.80e-05 -> "
                             "8.36e-05, median 5.5e-05, 0.39x the v8 reference against era-1's "
                             "1.78x. Pass this ONLY when the inheritance is intended AND the "
                             "realized dose will be stated wherever the number is reported. "
                             "Training-only, not version-locked.")
    parser.add_argument("--min-lr", type=float, default=1e-5, help="Hard lower bound on adaptive LR")
    parser.add_argument("--max-lr", type=float, default=None, help="Hard upper bound on adaptive LR (default: 2× --lr)")
    parser.add_argument("--anneal-lr-start-steps", type=int, default=None,
                        help="Absolute global step at which cosine LR decay begins. "
                             "Duration = --steps minus this value. Pass the same value on every resume.")
    parser.add_argument("--anneal-min-lr", type=float, default=None,
                        help="LR floor for annealing (required with --anneal-lr-start-steps). "
                             "Separate from --min-lr used by AdaptivePPO.")
    parser.add_argument("--ent-coef", type=float, default=0.02, help="Entropy coefficient (exploration bonus)")
    parser.add_argument("--policy-gae-lambda", "--policy_gae_lambda", dest="policy_gae_lambda",
                        type=float, default=None,
                        help="The PPO POLICY's GAE lambda (gen3_policy_gae_lambda_v1): the bias/variance "
                             "knob of the ADVANTAGES the clipped surrogate is trained on, and of the "
                             "`returns` the scalar value loss regresses toward. UNSET resolves to 0.80, "
                             "the value every run to date trained with (it was hardcoded), so the default "
                             "is byte-identical. Must be in [0, 1]. TRAINING-only: "
                             "recorded in model_config.json and INHERITED on a flagless resume "
                             "(name it to change it on a resume/fork). Logged as hparams/gae_lambda.")
    # --- gen3_magnet_kl_v1 (CE-3d, T56): THE TRAILING MAGNET -- a reverse-KL regulariser toward a frozen copy of the
    #     policy (Magnetic Mirror Descent's deep form; R-NaD's regularisation policy). `agents.training.magnet`,
    #     designs/training/magnet_kl.md ---
    parser.add_argument("--magnet-kl-coef", "--magnet_kl_coef", dest="magnet_kl_coef",
                        type=float, default=None, metavar="BETA",
                        help="The trailing MAGNET's coefficient (gen3_magnet_kl_v1, config v170): loss += BETA * "
                             "KL(pi || pi_mag) over each row's LEGAL actions, where pi_mag (the magnet) is a frozen "
                             "copy of the policy, replaced by the current weights every --magnet-refresh-steps env "
                             "steps. It sits BESIDE the entropy bonus (--ent-coef is unchanged); the KL's own entropy "
                             "part adds BETA to that bonus's weight. UNSET resolves to 0.0 = OFF and bit-identical "
                             "(no term, no magnet, no T2 slot, no sidecar). On, T2 serves the magnet from one extra "
                             "slot at each fill (one extra pass over the buffer per rollout, no second forward in the "
                             "update) and every checkpoint carries a <checkpoint>.magnet.pt sidecar. Must be >= 0. "
                             "TRAINING-only: recorded in model_config.json and INHERITED on a flagless resume or fork "
                             "(a fork seeds a NEW magnet at its loaded weights unless the checkpoint carries a "
                             "sidecar). REFUSED with --overlap-collect and with --fork-fraction > 0. Logged as "
                             "train/magnet_kl.")
    parser.add_argument("--magnet-refresh-steps", "--magnet_refresh_steps", dest="magnet_refresh_steps",
                        type=int, default=None, metavar="N",
                        help="The magnet's refresh cadence in total ENV STEPS (gen3_magnet_kl_v1): the magnet becomes "
                             "the current weights at the first update boundary at or after N steps since it was last "
                             "set. UNSET resolves to 2,000,000. Must be > 0; inert while --magnet-kl-coef is 0. "
                             "Recorded and INHERITED like --magnet-kl-coef. Logged as magnet/age_steps.")
    parser.add_argument("--magnet-anneal-steps", "--magnet_anneal_steps", dest="magnet_anneal_steps",
                        type=int, default=0, metavar="N",
                        help="ANNEAL the magnet into a static ANCHOR (gen3_magnet_anneal_v1; GROW-1's hand-over from "
                             "a distilled checkpoint to PPO): the term's weight is BETA * max(0, 1 - age / N), age = "
                             "env steps since the magnet was set, and the magnet is never refreshed "
                             "(--magnet-refresh-steps is unused). On a FORK the magnet is seeded at the loaded "
                             "checkpoint, so PPO starts anchored to it at weight BETA (--magnet-kl-coef) and is plain "
                             "PPO from age N on: the process that crosses N folds the term at weight 0, the next "
                             "process start declares no slot, column or term. 0 = OFF (the trailing magnet, "
                             "unchanged). Needs --magnet-kl-coef > 0. A RECORDED run flag: a restart and a fork "
                             "restore it from the source run unless typed. Logged as train/magnet_coef.")
    # --- gen3_online_teacher_v1 (GROW-1 stage A): ONLINE DISTILLATION of a frozen teacher of another architecture
    #     into this run's (fresh) learner, on the learner's own games. `agents.training.online_teacher`,
    #     designs/training/online_teacher.md. All five are RESTART-ONLY run flags: a same-run restart restores them
    #     from the run's record, a fork never inherits them ---
    parser.add_argument("--online-teacher", "--online_teacher", dest="online_teacher", type=str, default=None,
                        metavar="ZIP",
                        help="DISTIL this frozen checkpoint into the learner (gen3_online_teacher_v1; unset = OFF): "
                             "the learner plays its own games and the loss is POLICY_COEF * KL(teacher || student) "
                             "over each row's legal actions + VALUE_COEF * BCE(student win probability, teacher win "
                             "probability) + the auxiliary terms; PPO's policy-gradient, entropy and outcome terms "
                             "are scored, not trained. The teacher may have another trunk width, depth or token set; "
                             "it must share the observation vector, the action count, the oracle-reveal mode and "
                             "the win-prob critic. Name the .zip itself and give its --online-teacher-sha256. A "
                             "FRESH run only (a fork is refused: hand a distilled checkpoint over to PPO by forking "
                             "it WITHOUT this flag, with --magnet-kl-coef 1 --magnet-anneal-steps N). REFUSED with "
                             "--magnet-kl-coef > 0, --fork-fraction > 0, --overlap-collect and "
                             "--adv-filter-fraction < 1. One extra T2 slot "
                             "serves the teacher once per rollout. Logged as teacher/*.")
    parser.add_argument("--online-teacher-sha256", "--online_teacher_sha256", dest="online_teacher_sha256",
                        type=str, default=None, metavar="HEX",
                        help="The sha256 of the --online-teacher file (64 lowercase hex digits). REQUIRED with it: "
                             "the file is re-hashed at every process start and a mismatch is FATAL_CONFIG, so a "
                             "restart can never distil from another file.")
    parser.add_argument("--online-teacher-policy-coef", "--online_teacher_policy_coef",
                        dest="online_teacher_policy_coef", type=float, default=None, metavar="C",
                        help="Weight of the policy term, KL(teacher || student). UNSET resolves to 1.0. Must be >= 0.")
    parser.add_argument("--online-teacher-value-coef", "--online_teacher_value_coef",
                        dest="online_teacher_value_coef", type=float, default=None, metavar="C",
                        help="Weight of the value term, BCE(student win probability, teacher win probability). UNSET "
                             "resolves to the run's --vf-coef. Must be >= 0.")
    parser.add_argument("--online-teacher-obs-gap", "--online_teacher_obs_gap", dest="online_teacher_obs_gap",
                        choices=["refuse", "accept"], default=None,
                        help="What a teacher trained under OLDER observation semantics (OBS_SEMANTICS_HISTORY) does "
                             "at load. UNSET = refuse: under this code such a file is not the function that was "
                             "trained. 'accept' distils the function this code reads and records the gap (the "
                             "trained marker, today's, every marker between) in the run's lineage.")
    parser.add_argument("--diagnostics-every", "--diagnostics_every", dest="diagnostics_every",
                        type=int, default=None,
                        help="Run the OPTIONAL learner telemetry on every Nth PPO update only "
                             "(gen3_diagnostics_cadence_v1): the per-term noise-scale probe "
                             "(train/noise_scale_{ratio_,share_,}<group>, train/noise_per_term_ms), "
                             "the grad-balance probe (grad/*), rank/* and edge/* + cell/*. A skipped "
                             "update writes NONE of those tags (a gap, never a stale value); the "
                             "first update of every process always runs them. Loss terms, KL, clip "
                             "fractions, train/noise_scale (total) and train_ms stay every update. "
                             "Learning is bit-identical at any N. UNSET resolves to 10 on a fresh "
                             "run; recorded in model_config.json and INHERITED on a flagless resume "
                             "(a pre-v124 run inherits 1). --rank-tripwire keeps rank/* every "
                             "update and --adaptive-batch policy keeps the per-term probe every "
                             "update (their readers need every reading).")
    parser.add_argument("--trunk-precision", "--trunk_precision", dest="trunk_precision",
                        choices=("fp32", "bf16"), default=None,
                        help="The LEARNER's trunk-round compute precision (T25 perf lever A, "
                             "gen3_trunk_precision_flag_v1): bf16 runs the trunk rounds under bf16 autocast "
                             "inside the training micro-step R1 (fp32 out; the damage op, every head, the "
                             "pointer head's log-softmax, the value, the losses and the optimizer state stay "
                             "fp32). T2, eval, snapshots and the K9(b) behaviour probe stay fp32. The compiled "
                             "learner is gated by the bf16 parity rule (designs/training/compile_flags.md). "
                             "MEASURED on the end state: ~-22%% per update (train_ms 54.3 s fp32 -> 42.1 s bf16). "
                             "ADOPTED into the production recipe (recipe.fresh, 2026-10-14: the strength A/B "
                             "PASSED, 8x8 at 15M, delta +1.06 pp, 90%% CI [-1.19, +3.31]): --arch production "
                             "applies bf16, and a fresh argv that leaves it UNSET resolves to fp32, which the "
                             "recipe surface REFUSES unless typed (--trunk-precision fp32 is the explicit "
                             "opt-out). Recorded in model_config.json and INHERITED on a flagless fork or "
                             "resume (a fork of an fp32 parent stays fp32 unless it types bf16).")
    # gen3_tau_fp32_alt_v1 (config v160): the τ solve (FP32_ALT). The choices are the MODEL solves only.
    from agents.model.hypothesis_set import TAU_SOLVES
    parser.add_argument("--tau-solve", "--tau_solve", dest="tau_solve", choices=TAU_SOLVES, default=None,
                        help="The arithmetic of X5's fixed-size presence shift tau in EVERY forward the run builds "
                             "(the learner, T2, eval, snapshots; gen3_tau_fp32_alt_v1, config v160; "
                             "designs/endstate/design_x5_belief_tokens.md 3.2). 'fp32_alt' (DEFAULT): the split "
                             "residual in fp32 -- exact to ~2 fp32 ulp of tau whatever the constraint's slope, no "
                             "float64 op. 'fp64': T62's float64 naive sum (gen3_tau_fp64_solve_v1; the same function, "
                             "but float64 runs at ~1/64 rate on consumer GPUs: +82-127%% of a training cycle on the "
                             "2026-10-19/20 GPU battery). NUMERICS, not architecture: never compared at load. Recorded "
                             "in model_config.json and INHERITED on a flagless fork or resume (a pre-v160 parent "
                             "inherits fp32_alt).")
    parser.add_argument("--device-batch", "--device_batch", dest="device_batch",
                        choices=("resident", "staged", "host"), default=None,
                        help="How the update's micro-batches reach the learner's CUDA device "
                             "(gen3_device_batch_mode_v1; agents/training/instrumented_ppo/device_batches.py). "
                             "'staged' (DEFAULT): a prefetch thread gathers each micro-batch on the host into "
                             "pinned memory and it is copied on a side stream (~2 micro-batches on the card). "
                             "'resident': one device copy of the whole flattened rollout per update (K8.6; "
                             "+~1.1 GiB of update peak at 98k rows). 'host': sb3's own gather + blocking copy. "
                             "Every mode serves BIT-IDENTICAL micro-batches from the same permutation draw, so "
                             "learning is identical; only memory and time differ. Runtime-only: not recorded, "
                             "not inherited.")
    parser.add_argument("--edge-bias-assembly", "--edge_bias_assembly", dest="edge_bias_assembly",
                        choices=("slices", "blocks"), default=None,
                        help="How the LEARNER builds the dense edge bias [B, 4, n, n] from its families' cells "
                             "(gen3_edge_bias_assembly_v1; agents/model/edge_bias_assembly.py). 'slices' (DEFAULT): "
                             "one in-place slice write per family and direction; each write's backward clones the "
                             "whole bias gradient. 'blocks': the same sums in the same order, joined once with "
                             "torch.cat, so the backward copies nothing full-size. Eager forward and gradients are "
                             "BIT-IDENTICAL (the K9 learner golden passes under either); a compiled R1 may "
                             "reassociate and is judged by its own gate. The learner only: T2, eval and snapshots "
                             "build from a state dict and keep 'slices'. Runtime-only: not recorded, not inherited. "
                             "CPU-measured; its GPU gain is UNMEASURED (designs/training/compile_flags.md).")
    parser.add_argument("--vf-coef", "--vf_coef", dest="vf_coef", type=float, default=0.5,
                        help="PPO value-loss coefficient (default 0.5, the SB3 default). Fixed for a "
                             "run's lifetime: it is recorded in model_config.json and resuming with a "
                             "different value is a FATAL error (it silently rescales the value head's "
                             "gradient on the shared trunk — tune it on a fresh run). Watch "
                             "grad/value_policy_logratio (the aux-independent value-vs-policy balance).")
