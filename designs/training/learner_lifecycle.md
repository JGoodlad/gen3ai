# The learner's DECLARED LIFECYCLE (K6) — the freeze guard, startup declaration, the static gate

M5 Lane K item K6 (`designs/endstate/program_rust_core.md`, the Lane K row, the "M5 DESIGN PRINCIPLE —
a DECLARED LIFECYCLE" paragraph and the Decision record). The principle (owner, 2026-09-28): a
training process is a long-lived server — STARTUP declares and acquires every resource the steady
state will use, then FREEZES; the STEADY STATE acquires nothing, and anything that would appear
lazily is a counted, typed failure at the point it happens. Until K6 the principle was unenforced in
the learner: the K8 inventory found the ride-along heads' Adam built lazily on the first update — by
luck, not by any check.

Code: `src/agents/training/learner_lifecycle.py` (the freeze guard, `declare_optimizer_state`,
`declare_learner_startup`, `attach`), `src/agents/training/lifecycle_decl.py` (`@startup_builder`),
wired by `main/train/lifecycle._arm_learner_lifecycle` (both the fresh and the resume path of
`model_build`, right after the compile sentinel is armed). Tests: `learner_lifecycle_test.py`.

## Two classes of check — DETERMINISTIC (single-shot FATAL) and STOCHASTIC (a leak detector)

| class | what | verdict |
|---|---|---|
| deterministic | a new optimizer, `nn.Parameter`, module, buffer or optimizer-STATE entry in the learner after the freeze; an undeclared compile signature (K6's compile half) | a typed, single-shot FATAL — a healthy run never trips it, so there is no tolerance and no warn tier |
| stochastic | CUDA memory | a LEAK DETECTOR (`CudaMemoryWatch`, "The memory half" below), warn by default; stops (checkpoint, then a typed FATAL) only when a sustained trend projects an OOM inside a declared horizon (orchestrator, 2026-09-30: the caching allocator legitimately steps up from fragmentation, larger shapes and eval cycles, so a one-off crossing would eventually kill a healthy multi-day run) |

## The freeze guard (`gen3_learner_freeze_v1`)

**When.** `learner_lifecycle.attach(model)` registers the `learner_freeze` owner on the loop's DECLARED
HOOK TABLE (`agents/training/loop_hooks.py`, `gen3_declared_loop_hooks_v1`): around-hooks on the
`learn`, `collect` and `update` points that `OwnedLoop.learn` opens. It is OUTERMOST by the table's
`HOOK_OWNERS` order, over the compile sentinel's, whatever order the two attached in. The FIRST
`collect` entry FREEZES — startup is then over: the trainer compile and its parity gate, the prewarm,
`declare_learner_startup` and `learn()`'s own `_setup_learn` / every callback's `_on_training_start`
have run. Every `collect` and `update` exit CHECKS. `learn()`'s exit RELEASES (the in-process final
evaluation after training is not the steady state).

The table itself FREEZES at `learn()`'s training start: a hook registered later is `LoopHookError`
(FATAL_CONFIG), and so are an undeclared owner and a duplicate. `_learner_freeze` and the table
(`_loop_hooks`) are in `_excluded_save_params`, so no checkpoint carries them. A duck-typed model with
no table (a test stub, a tool driving `collect_rollouts` / `train` itself) gets the SAME hook bodies as
instance-attribute wrappers (`loop_hooks.install`). (`loop_hooks_test.py`; the `sb3_reference` seam the
table also served was deleted with PPO stage 3, deletion pass U4.)

**What is frozen — the learner's object graph** (`learner_objects`): `model.policy`'s whole module
tree (extractor, pointer head, aux heads, the ride-along heads) plus every `nn.Module` / `Optimizer`
the model, the policy or a policy submodule holds directly, one container deep (a list / dict of
optimizers) or one attribute deep into a repo-owned helper object (e.g. the capacity telemetry's canary
head and its Adam). Per object:

| kind | identity | a change after the freeze |
|---|---|---|
| module | object id | `NEW MODULE <path> = <class>` |
| parameter | object id (names kept for the message) | `NEW PARAMETER <name>`; the same name with a new object is `REPLACED PARAMETER` (the optimizer still holds the old one — the dead-param class `policy._build` documents) |
| buffer | qualified NAME (a buffer re-assigned in place under its own name is not an acquisition) | `NEW BUFFER <name>` |
| optimizer | object id + its param groups' parameter ids | `NEW OPTIMIZER <path>`; `PARAM GROUPS CHANGED` |
| optimizer state | which parameters carry state | `OPTIMIZER STATE created after the freeze` (state is declared at startup — next section) |

**The verdict.** `LazyAcquisitionError` (a `main.exit_codes.FatalConfigError` → exit `FATAL_CONFIG`
(3), the launcher does NOT restart), message tag `[LearnerLifecycle] FATAL`, naming every acquisition
with its attribute path, class / shape and CONSTRUCTION SITE. Raised from the wrapped `train()` /
`collect_rollouts()`, it reaches `model_build`'s handler, which exits `exit_code_for(e)`.

**How the site is known.** While frozen, three recorders run; each only RECORDS, so an object built
for something other than the learner (an in-process opponent under `--debug`) is recorded and ignored
unless it joins the learner's graph (pinned by a test):
- torch's GLOBAL module / parameter / buffer REGISTRATION hooks (`torch.nn.modules.module.register_module_*_registration_hook`) record the stack of every registration;
- `torch.optim.Optimizer.__init__` is wrapped (restored at release) to record every optimizer built;
- a GLOBAL optimizer STEP pre-hook (`register_optimizer_step_pre_hook`) RAISES the moment an optimizer outside the frozen set steps — before it can move a weight — and records the violation STICKY, so a caller's `except Exception` cannot hide it from the next check.

A site is the innermost repo frames (torch / site-packages frames dropped), read off the frame chain
without a source-line lookup, so a recorder firing on every registration of an in-process model load
stays cheap.

**Cost.** One identity walk of the learner graph per update and per rollout (93 modules / 120
parameters / 180 buffers at `--debug`; 196 / 254 / 240 at the production surface, the K9 golden's
learner) — negligible against a ~50 s update.

**Scope limits.** The guard judges the LEARNER's graph; a resource held somewhere it cannot reach
(a module on a callback, a tensor allocated without a module) is out of its reach — a stepping
optimizer is still caught by the step hook, and memory by the leak detector. Tensors are not tracked.

## Declared at startup (`declare_learner_startup`)

`_arm_learner_lifecycle` runs it right before `attach`:

- **Every Adam / AdamW optimizer's STATE** (`declare_optimizer_state`): torch creates Adam's moments
  and step counter lazily, at the first `step()`. The helper creates them NOW with torch's OWN init —
  one `step()` over ZERO gradients for exactly the stateless trainable parameters (every other
  parameter's `.grad` is None for the call, so torch skips it), then the parameters are copied back
  BIT-EXACTLY (AdamW's decoupled weight decay moves a weight even on a zero gradient) and every state
  tensor is zeroed and the step reset to 0: the exact state the first real step would have created at
  its entry. Any other optimizer class REFUSES (typed): SGD's momentum buffer, for one, is initialised
  from the first gradient, so zeros would be wrong. Pinned bit-identical on AdamW-with-decay, Adam and
  amsgrad Adam (parameters AND every moment after three steps), and on the PRODUCTION SURFACE: the K9
  learner golden's production-surface learner, declared and frozen, runs one real update whose
  fingerprint equals the recorded golden (`test_a_production_surface_update_acquires_nothing_and_leaves_the_golden_unchanged`).
  Cost: the production optimizer's 280 state entries (2 × 2,609,183 floats ≈ 21 MB; the AdamW over the policy's 280
  tensors, counted on CPU 2026-10-27 at `6cd72a09`) exist from startup
  instead of from the first step.
- **The capacity telemetry's canary** (`--capacity-telemetry`, off in production): its head + Adam
  were built on the first minibatch; `CapacityTerms._capacity_declare` builds them at startup
  (`CapacityTelemetry.declare`, `d_model`-wide input: the run's own trunk width). A direct caller that never declared (a unit
  test) still gets the old build on first use — after a freeze that build is the FATAL.

A startup builder is marked `@lifecycle_decl.startup_builder`; the static gate reads the decorator by
name, the freeze guard proves at runtime that it ran before the freeze.

## The compile half — declared signatures, the lock BEFORE the first iteration, the canary

**The declared table.** The region table (`compile_regions.REGIONS`, prewarmed through
`compile_regions.prewarm_calls`) IS the declaration: every compiled-learner signature (region × batch ×
train/eval × grad) the steady state may reach, prewarmed at startup (`arm_compile_sentinel`) — today ONE,
R1's (train / grad / `batch_size`); the compiled rollout region R0 and its batch-1 eager route were
deleted (P10-E, `compile_flags.md`). The compile sentinel then LOCKS right after the prewarm —
before the first real iteration (was: after the first `train()`, `8fc297a2`'s interim, which absorbed
whatever iteration 1 compiled). A signature outside the table is a typed FATAL (`[CompileSentinel]
FATAL`, exit FATAL_CONFIG) that NAMES the failing guard(s): the `fail_on_recompile` stance's rejection
says nothing, so the sentinel replays the call once under `error_on_recompile` to read them (`compile_control._diagnose_rejection`).

**The iteration-1 signature `8fc297a2` absorbed — FOUND (2026-09-30).** The real trainer at the
production surface (`--debug --arch production`, CPU, dynamo `eager` backend — guards are
backend-independent; `~/gen3ai_archive/k6_k8/sigprobe/`) with the lock moved before iteration 1 was
rejected four times at the first update, on `torch_dynamo_resume_in_forward_at_281` (2.5.1's frame after
the `forward_guard` break) with guard failure `len(L['self']._modules['team_transformer']._forward_hooks)
!= 0`: the RANK PROBE (`rank_metrics.rank_probe`, first micro-batch of every update) captured the trunk
and the value CLS with forward hooks, and a hook on a compiled module is a guard. The probe is now
hook-free (`gen3_rank_probe_stash_v1`: the extractor stashes `trunk_tokens` and `value_cls` — references,
no copy), so its forward is exactly the declared `rank-probe train/no-grad` signature. ⚠️ On torch 2.8
the hooked probe did NOT recompile — dynamo skips (neither guards nor runs) a hook registered on a
submodule of an already-compiled frame — so `rank/trunk_*` and `rank/value_cls_*` were silently
MISSING on every compiled 2.8 run. `rank_metrics_test` fails on a revert to hooks on both torches.

**The in-run parity canary (`gen3_compile_canary_v1`, `agents/model/compile_canary.py`).** The startup
gate proves the compiled graph at t = 0; the canary proves it at t = N. It runs first at update
`CANARY_FIRST` (10), then every `CANARY_EVERY` (100) updates, between updates (owner, 2026-10-01: "up
it to 100"; the first run at 10 so no run of any length goes unchecked — sizing arm A's 82 updates
never reached 100), on R1's gate rows — ALWAYS the K9 golden's labelled buffer, a key it lacks at its
declared placeholder (`compile_regions.r1_batch`; P10-C: before it, a fork-shaped run's canary judged
zero-label rows, with ~48 critic / intent / belief parameters unjudged) — and through the DECLARED
signature only. Every run compares compiled against eager on R1's loss and every policy gradient, with
the per-parameter bar chosen by `compile_regions.weights_regime`, through the startup gate's own rungs
(`compile_regions.r1_rungs`): an UNMOVED parameter (bit-identical to its value at the run's fresh build,
or exactly 0.0; e.g. the oracle arm's belief head, whose labels are all PAD) is judged at the FRESH bar on
the live weights and again, with only those parameters moved off their init, at the TRAINED bar
(`gen3_r1_unmoved_param_v1`, `gen3_r1_unmoved_init_v1`; `designs/training/compile_flags.md`). The init
record it reads is a DECLARED STARTUP acquisition: `compile_regions.record_param_init` (`@startup_builder`)
runs in the trainer's fresh construction, before the first update, and the record (per-parameter sha256,
CPU strings, about 87 KB) rides in every checkpoint, so a resume reads it and never derives it lazily. (Until P10-E a canary ALSO compared the
decision readout of the compiled rollout region R0 at the rollout signature — a graph the learner process
never ran, so its verdict checked nothing the run used; the arm, its `compile/canary_max_abs_<q>`
scalars and the decision-only canary — the gradient ran every `GRAD_EVERY`-th canary — are deleted. EVERY
canary checks the gradient: a canary without one would pass anything.)

The check costs 0.65–0.71 s at the production shape: arm C's weights, CUDA, `n_envs` 48, B = 2048, R1 through the compiled region and eager (the decision readout it used to add was 0.06–0.09 s). Against a 36 s update every 100 updates that is under 0.02% (`~/gen3ai_archive/k6_k8/r1bar/canary_cost.log`, 2026-10-01).

The bars are the startup gate's, at fp32 `highest` (the only matmul precision; TF32 was retired, deletion
pass K2). Live weights are trained, so vacuity is not a refusal here.

**Persistence, not a single shot** (owner, 2026-10-01: "implement the consecutive check"). A real
miscompile is deterministic and disagrees every time. A healthy graph's rare exceedance belongs to one
batch on one weight state. Waiting for the next scheduled canary would mean ~1 h of training on a bad
graph, so a disagreement is confirmed IN THE SAME UPDATE:
- **Warn and dump** to `<run_dir>/canary_disagreements.jsonl`.
- **Re-run the whole comparison**, compiled AND eager recomputed, on the two DISJOINT HALVES of the golden
  rows (`compile_trainer.FIXTURE_HALVES`: slice 2 = rows 0–31, slice 1 = rows 32–63, each tiled to the same
  declared shape; T36, `gen3_r1_clip_margin_v1`, 2026-10-15). **Independence by construction:** the halves share
  no row, so no single row can carry a confirmation. Until T36 the confirmation was the same rows again (the same
  deterministic arithmetic) plus slice 1, a SUBSET of the scheduled check's 64 rows — a disagreement carried by
  one row of rows 32–63 "confirmed" itself, exactly what the `rb_toy_ent_s4001` FATAL did (a PPO clip-boundary
  row, [`compile_flags.md`](compile_flags.md) "The bf16 canary FATAL on trained weights"). The scheduled check
  keeps ALL 64 rows: a half can leave a parameter below the per-parameter floor (the moves head on slice 1 since
  the 2026-10-12 golden rebuild), so a miscompile only one half judges is FATAL by the consecutive rule below.
- **Every check runs on the fixture moved off the PPO clip boundary** (`compile_regions.relocate_clip_boundary`,
  the startup gate's rows exactly; standing rule 8): a row within `R1_CLIP_MARGIN` of the clip bound that switches
  its gradient is moved 2 × the margin inside its active side, and a COMPILED arm that moves a fixture row's log-prob
  past THAT ROW's bar (min(6 × max(its dither null, 0.02), 0.72), `gen3_canary_row_bar_v1`; the cap 0.72 when the null
  cannot bind) is refused by name (`compile_flags.md` "The per-row clip margin, STAGE 1"). **A YARDSTICK arm past
  the margin is not a disagreement** (`gen3_r1_yardstick_margin_v1`, 2026-10-19; the X34 u1700 UNCONFIRMED, where
  EAGER bf16 read 0.856 > 0.72 and compiled 0.52): eager and the fp32 reference are what the compiled arm is measured
  against, so their tail is a recorded `yardstick_out_of_margin` event, never counted toward confirm / FATAL; the rung
  re-runs ONCE at M′ = max(M, 1.25 × the largest yardstick shift) and is judged there. The compiled arm's shift never
  sets M′ (a miscompile cannot widen its own bar); a yardstick still past M′ did not reproduce its own forward and is
  refused as a `YardstickRefusal`, as is the bf16 DRIFT rule (eager bf16 vs fp32); both still count on the ladder, but
  the log never words them "compiled DISAGREES with eager" (`compile_flags.md` "The yardstick is not the compiled
  arm"). The bf16 rule's LOSS comparisons (drift and envelope) read each
  arm's loss on the golden's OWN rows instead (`compile_regions.golden_row_loss`, `gen3_r1_loss_on_golden_rows_v1`): the
  loss is continuous in the ratio, and the relocation multiplied a moved row's weight in it ≈ 4×, which the bars were
  never derived on (`compile_flags.md` "bf16 drift on a sharpening policy").
- **Confirmed** (it disagrees on BOTH halves): checkpoint to `<run_dir>/final_model_canary_fatal.zip`
  (forensics only; `latest.txt` is not moved), then `CompileCanaryError` (FATAL_CONFIG, not restarted).
- **Not confirmed:** `compile/canary_unconfirmed_disagreements` counts it and training continues.
- **Two consecutive scheduled canaries that disagree are FATAL**, even when neither confirmed.

Every verdict (update, step, pass / unconfirmed / fatal) is appended to
`<run_dir>/canary_verdicts.jsonl`; the run dir is `model.behaviour_dump_dir`, which K9(b) also uses.
**Every record carries the WATCH-LIST** (`compile_canary.WATCH_PREFIXES` = `pointer_head.*`,
`compile_regions.GradWatch`, `gen3_canary_watch_v1`, 2026-10-15): `watch.scheduled` (and on a disagreement
`confirm_slice2` / `confirm_slice1`, the two halves) holds, per watched parameter, the bf16 rule's `ratio`, the `compiled`
distance from the fp32 reference, eager bf16's `eager` yardstick and the `floor` (under the fp32 rule:
`compiled_vs_eager` and its `bar`; an unjudged parameter `{"judged": false}`), the check's `worst` parameter
and its `global` drift / envelope numbers (the judged loss values on the golden's own rows, with
`drift_loss_relocated` / `envelope_loss_relocated` reported beside them), plus `clip_margin` (rows relocated, the margin, the nearest unmoved
row's distance, the `shift_max` / `shift_max_source` the margin was built from and every arm's largest |Δ log π| from
the fp32 reference — the margin's provisional input, read at every canary; `worst_row` per arm, and
`worst_fixture_row`, the committed fixture row it tiles; `same_precision`, the max |log π_compiled − log π_eager| and
its row, RECORDED with no bar until a CUDA census) — filled before any check can refuse — and, only when one occurred,
`yardstick_out_of_margin` (each event: the arms past M with their shift, row and fixture row, M, M′, and the first
read's shifts per arm, compiled included). An UNCONFIRMED or FATAL record carries `policy_pt`: the policy `state_dict`
written beside it (`canary_u<update>_s<steps>_<verdict>_policy.pt`, ~40 MB), at most `compile_canary.DUMP_WEIGHTS_MAX` =
3 per process (like K9(b)'s cap, T61), `"cap"` after that. Every canary dump is named by the GLOBAL step as well as the
update (which restarts at 0 in every process) and is NEVER written over an existing file
(`gen3_canary_dump_no_clobber_v1`, `compile_canary._save_new`: temp file, then `os.link`; a taken name, e.g. a resume
from the same checkpoint reaching the same update and step, gets `_r2`, `_r3` …). **A PASS near its bar dumps them too**
(`gen3_canary_near_margin_dump_v1`, 2026-10-25; the X26c u1000 PASS at compiled 0.712 against M 0.72, whose weights were
lost): every record carries `bar_fractions`, each judged quantity of the scheduled check as a fraction of the bar it was
judged at (`compile_canary.bar_fractions`: `clip_margin` against M or M′, naming the arm; under the bf16 rule
`drift_loss`, `drift_grad`, `envelope_loss`, `envelope_grad` and `param_ratio`, naming the parameter). A PASS with any
at >= `NEAR_MARGIN_FRACTION` 0.9 lists them in `near_margin`, logs a `📐 [CompileCanary]` line and writes
`policy_pt` = `canary_u<update>_s<steps>_near_policy.pt` (the same no-clobber write). Only the newest `NEAR_MARGIN_KEEP` = 3
of those survive in the run dir, by write time, so the cap spans restarts; an UNCONFIRMED / FATAL dump is never
rotated. It is a diagnostic, never a verdict. The fp32 rule contributes only `clip_margin`, and only the first route's
live rung is read (the rung that fills the watch). On X26c's 11 canaries it would have fired once, at u1000. Pinned by
`canary_near_margin_test` (fails on revert). Every
record also carries the top-level `canary_shift_max` {value, source, margin} (`--canary-shift-max`, T37: the code's
`R1_LOGPROB_SHIFT_MAX` 0.18 with source `default`, or a RAISED value a same-run resume typed), whatever its verdict
(`designs/training/compile_flags.md` "The check-only margin override"). The `rb_toy_ent_s4001` FATAL
logged only each check's worst parameter, so the pointer head's ratio at its six passing canaries is
unrecoverable; the next run's growth curve is in its JSONL. No extra compute: the rule computes these numbers
anyway. Pinned by `compile_canary_test` (a pass and a FATAL record carry it; a global refusal still fills it;
the fp32 rule's form).
The FATAL names the SAFE ROLLBACK POINT: the newest `checkpoints/*_<N>_steps.zip` at or before the last
PASSING canary's step (`rollback_point`; the file is the run's, so it spans restarts).

**The per-row null** (`gen3_canary_row_null_shadow_v1`, 2026-10-25, a recorded-only shadow; BINDING since
`gen3_canary_row_bar_v1`, 2026-10-28; `canary_row_null`; the design:
`../research_state/measurements/canary_row_null_design_2026-10-25/`). Every canary, BEFORE its check and
outside its timer and memory card, computes each golden row's fp32 dither null on the live weights: the fp32 reference
forward (`evaluate_actions_functional` under `fp32_scope`, no grad, train mode, matmul precision 'highest') on the 64
UNIQUE fixture rows, then `ROW_NULL_SEEDS` = 16 dithers of relative 2^-9, name-keyed with FIXED seeds 0..15
(`diag_bf16_canary.dithered`'s formula, one generator on the parameters' device; the same weights give the same null),
each parameter rewritten from a saved copy and restored bit-exactly. `null_i` = max over the seeds of |Δ log π_i|.
The reference runs twice (`ref_repeat_max_abs`: the fp32 forward's own run-to-run difference on the
device; the warm second call is the one timed). Every record carries `row_null`: `null_per_row`, the per-seed matrix (`per_seed`, so a K-sensitivity is recoverable),
each seed's worst row, the null's p50 / p90 / max, and per arm of the scheduled check's judged read
(`GradWatch.row_dlogp`: the max over a row's tiles at the canary's B) `dlogp_per_row` and `ratio_per_row` =
shift / max(null, `ROW_NULL_FLOOR` 0.02), with their p50 / p90 / max and row. **It sets the compiled arm's per-row
clip-margin bars** (`canary_row_bar`: min(6 x max(null, 0.02), 0.72) per fixture row, for the scheduled check and both
halves; `"judged": true` then); a null that cannot bind (off, skipped, truncated, in error, or short of 16 seeds) puts
every row at the cap 0.72, the global rule, and the record's `canary_rule.row_bars_source` names why
(`designs/training/compile_flags.md` "The per-row clip margin, STAGE 1"; `canary_row_bar_test`). Every record carries
`canary_rule_version` (`per_row_stage1`; none = a record from a pin before it, judged at the global M). Budget: `ROW_NULL_CAP_S` 5 s
(`$GEN3AI_CANARY_ROW_NULL_CAP_S`; 0 = off; a malformed value refuses at construction): when (K + 1) × the timed reference
forward would pass it the seeds are SKIPPED with the reason recorded, and a mid-run overrun records the seeds done
(`truncated`); an error is recorded, never raised. Cost: CPU, the K9 golden learner (2.6M parameters, bf16 trunk), 0.17-0.20 s
per B = 64 forward, 3.3-3.5 s per canary at K 16 on 3 agent cores beside a live run; GPU UNVERIFIED (the design
estimates 0.5-1.6 s). Its transient is not in `update_fit`'s dry canary (`measure` runs the check only). Every
production canary's record is thereby also one more row of the CUDA census behind stage 2 of the per-row margin.

**The per-parameter dither null** (`gen3_canary_param_null_v1`, `agents/model/canary_param_null.py`; records name
`canary_rule_version` `per_row_stage1_param_null`). Inside a check, when the bf16 per-parameter envelope would refuse
on eager bf16's error alone, the check runs the fp32 reference arm 16 more times on its own rows at
`diag_bf16_canary.dithered` weights (CPU-drawn, name-keyed; every parameter restored bit-exactly, the stashes
released, no global seed) and judges every parameter at 12 x max(eager, its null, floor). It allocates no module,
optimizer, buffer or stream (K6), only one copy of the parameters and one flat gradient at a time; it runs inside the
check's `fork_rng` and memory card, never in `update_fit`'s dry canary unless that check would refuse. Cap
`PARAM_NULL_CAP_S` 180 s (`$GEN3AI_CANARY_PARAM_NULL_CAP_S`; 0 = off; malformed refuses at construction); off,
truncated, in error or short of 16 seeds = the eager bar, named in the refusal. Cost on CPU (K9 learner, B = 16):
3.6 s; on CUDA UNVERIFIED (about 7-10 s at B = 2,048, inferred). Detail: `compile_flags.md` "Slice-2-only refusals".

The canary runs under `fork_rng`, restores the training mode and leaves every `.grad` None, so training
is untouched (pinned). TB scalars, written on canary updates only:
- `compile/canary_ok` (1 pass, 0 unconfirmed);
- `compile/canary_unconfirmed_disagreements`;
- `compile/canary_yardstick_events` (cumulative yardstick-out-of-margin events: recorded, never counted);
- `compile/canary_seconds` (the check alone);
- `compile/canary_row_null_seconds` (the per-row null's wall time; absent when it is off);
- `compile/canary_row_bars_live` (1 when the per-row bars came from the null, 0 when they fell back to the cap);
- `compile/canary_grad_cosine`;
- `compile/canary_unmoved_params` (how many judged parameters are still exactly 0.0, `gen3_r1_unmoved_param_v1`).

`compile_canary_test` fails on each of these: a BACKWARD-only drift, caught on the FIRST scheduled canary
(R1's loss and gradient cosine cannot see it; the per-parameter rule does); a planted persistent R1 fault
(FATAL in the same update, with the checkpoint and the rollback point); a
one-shot blip that FATALs instead of counting; two consecutive unconfirmed disagreements that do not
FATAL; a wrong rollback-point choice; confirmation halves that overlap; and a disagreement carried by ONE
second-half row that confirms itself (it must stay unconfirmed, then FATAL at the next canary).
`canary_yardstick_test` (fast, planted arms) and `compile_canary_test`'s u1700 read (slow, the real learner) fail
on revert of `gen3_r1_yardstick_margin_v1`: the u1700 shape must PASS with a recorded event; a compiled breach still
confirms and is FATAL; a compiled shift never widens M′; the rows and the weight dump are recorded; a yardstick
refusal is never worded as a compiled one.
## The memory half — the CUDA memory TREND, wired (`gen3_cuda_memory_trend_v1`)

The detector itself (what it reads, the floor / demand / ceiling, SUSTAINED / STOP / WARN, the
calibration and the false-trip estimate) is [`learner_gates.md`](learner_gates.md) "K6 — the CUDA
memory TREND". Its call site is `learner_lifecycle.CudaMemoryWatch`, attached by `attach` with the
freeze guard (so every launch that arms the lifecycle has it; inert off CUDA):

- one `MemoryTrend` per process, STARTED at the freeze (the first rollout of `learn()`);
- a sample at the two quiescent points of every update — after `collect_rollouts` (`post_rollout`,
  the updates completed so far) and after `train()` (`post_update`);
- at every window close (2 updates) the projection is LOGGED to the run's log (stdout) as one
  `[CudaMemTrend] <level> @ update N: floor …, slope …/update, demand …, ceiling …[, projected OOM in
  K updates (horizon 25)]` line and recorded to TB (`lifecycle/cuda_*` — level, floor, demand,
  ceiling, slope, updates to the ceiling, reserved, device free, segments, streams, retries, OOMs,
  the after-freeze counters); a WARN that changes between closes is printed when it happens, and a
  changed WARN or the STOP also goes to the launcher's event channel;
- at EVERY sample, whatever the window state, one stable tag set: `lifecycle/cuda_reserved_mib`,
  `lifecycle/cuda_device_free_mib`, `lifecycle/cuda_reserved_after_freeze_mib` and
  `lifecycle/cuda_streams_after_freeze` (`gen3_reserved_after_freeze_v1`; a 3-update probe has them —
  the window-close tags need 4 updates). The section "The staged batch's stream" below says what the two
  after-freeze counters catch;
- a STOP raises `CudaMemoryLeakError` (`[LearnerLifecycle] STOP — CUDA MEMORY LEAK: …`; NOT a
  configuration error) at the update's end; the trainer's exception handler (one for a fresh run and a resume,
  `model_build.learn_crash_handler`) saves `final_model_exception.zip` (the checkpoint) and the process exits
  `FATAL_CUDA_LEAK` (6). A fresh
  process clears a leak, so the launcher RESTARTS from that checkpoint, loudly, at most
  `exit_codes.CUDA_LEAK_RESTART_CAP` (2) times per session, and stops for good on the next one
  (orchestrator, 2026-10-01; `src/main/launcher/cuda_leak_exit_test.py`).

`learner_lifecycle_test` drives it with a synthetic sampler: a 40 MiB/update leak against 1 GiB of
headroom STOPS with the typed FATAL after logging the projection at every window; a flat floor and a
single +200 MiB step never stop; `attach` samples in the order rollout → update. Each fails on a
revert of the wiring.

## The CUDA memory LEDGER and declared slot loads (`gen3_cuda_ledger_v1`, `gen3_declared_slot_load_v1`)

**The ledger.** Every run logs where the learner process's card goes, by startup step:
weights → the rust env core (T2 slots, staging, arena) → the extractor-only gate (2.5.1) → the
compiled regions' gate + prewarm + lock → optimizer state. Each step records allocated, reserved, its
delta, and the peak during it, in `[CudaLedger]` lines and `<run_dir>/cuda_ledger.json`
(`agents/training/cuda_ledger.py`). Every update also records these TB scalars:
- `lifecycle/cuda_update_peak_{alloc,reserved}_mib`
- `lifecycle/cuda_rollout_peak_{alloc,reserved}_mib`
- `lifecycle/cuda_{update,rollout}_end_alloc_mib` (the quiescent floor)
- `lifecycle/device_batch_mib`

MEASURED: production shape, N = 48, torch 2.8, fp32, `--env-core rust`, 3 updates; arm A's own argv
(`designs/research_state/measurements/k6_k8/memory_audit/`).

The startup steps:

| startup step | allocated (Δ) | reserved (Δ) | peak during |
|---|---|---|---|
| weights | 15 MiB | 34 MiB | 15 MiB |
| T2 | +712 MiB | +1,680 MiB | 1,111 MiB |
| the compiled regions | +185 MiB | **+4,120 MiB** | 5,034 MiB |
| optimizer state | +23 MiB | — | — |

The regions row's reserved jump is the R1 gate's eager and compiled forward + backward at B = 2048,
cached by the allocator.

Per update (the same shape, BEFORE the 2026-10-01 fit levers below): an update PEAKED at 8.75 GiB
allocated / 9.49 GiB reserved, 1.14 GiB of it the then-resident device batch; the quiescent floor is
851–855 MiB. What the update peaks at NOW is the next section's table.

**Declared slot loads.** A rust-core pool refresh is a DECLARED LOAD into its T2 slot.
- The pool loads snapshots on the CPU. On the card, each promotion's snapshot stayed in the pool's
  LRU (cap 3) beside the slot T2 had copied it into: +~33 MiB of quiescent floor per promotion on
  sizing arm A.
- A weight source found on the card is a typed `LazyAcquisitionError` — the pool's, and (since P10
  follow-up F1, 2026-10-03) every stable / exploiter opponent's too (`OpponentSources.policy_for`
  -> `_require_cpu`). `rust_env_setup` loads the stable and exploiter opponents on the CPU, as the
  pool is: T2 copies them into their declared slots (a group template, then `svc.load`) and nothing
  reads the policy again, yet they were loaded onto the card and kept there for the run, a duplicate
  of their slot. MEASURED (2026-10-03, RTX 3080 Ti, `ai_v14_08_g0p_k3`'s checkpoint through
  `load_foreign_opponent`, under `gpu_lock`): a CUDA load left +15.46 MiB allocated and +58.0 MiB
  reserved (11.7 MiB of parameters; the rest buffers and the load's staging, cached) per source;
  the CPU load leaves 0 / 0. The Lane H parity harness loads its fixed opponents on the CPU the same
  way.
- Every route's slot load goes through `rust_rollout.build.checked_slot_load`, which refuses a load
  that leaves more than 1 MiB newly allocated (`declared_slot_load_test`). It reads ALLOCATED, not
  reserved, memory — **and that is DECIDED, not an oversight** (P10 follow-up F1): allocated is the
  one quantity a load either leaves behind or does not (a persisting tensor); reserved moves with the
  allocator's cache state (a transient peak that finds no free block opens a segment, one that
  finds a block does not — the trainee's first load grows reserved 2 MiB once without expandable
  segments, 0 with them), so a reserved bar would pass or fail on cache history, not on what the
  load did (standing rule 8). A cache that GROWS is what the K6 counters see: `reserved_after_freeze`
  (below) counts reserved grown since the freeze whatever grew it. Measured 2026-10-03 (P10 F7,
  buckets 8 / 64 / 256): an opponent load (CPU
  source) grows neither; its transient peak (~27 MiB: the eager reference forward and the served
  clones) comes from the cache. **A replica keeps NO eager reference state** (`gen3_reference_state_released_v1`,
  2026-10-05, F-XC-3): `policy_reference` runs under `decision.forward_state_released`, which empties every
  per-forward attribute the forward replaced (the extractor's and the op's stashes, `last_move_tokens`,
  `EntitySeats.last_cand`). Before it, each replica kept its LAST eager forward's stash, sized by that
  gate's row count, so a load whose last gate ran at more rows than the startup gate's read as a NEW
  allocation — under fixed_mass ≈ 0.38 MB per row, enough to refuse a pool load at 1 MiB — and every
  T2 replica held one for the run: MEASURED at N = 256 with 31 T2 slots, the T2 stage's allocated memory fell
  1,264 → 749 MiB and the `UpdateFit` headroom rose 1,192 → 1,790 MiB under fixed_mass
  (`research_state/measurements/x5_launchable_2026-10-05/`). `reference_state_test` pins it.
- `SnapshotPool`'s default device is the CPU, and `snapshot_pool_device_test` pins EVERY construction
  in `src/` and `tools/` (tests included) to it with one AST scan. The sizing harness's own pool was
  missed by the first fix and died on the runtime refusal (fixed in `95af710e`). The one declared
  exception was the python env core's worker pool, which inferred on the snapshot itself on the device
  `--self-play-use-cpu` chose (both deleted: the core in U3, the flag in P11).

## The update fit check (`gen3_update_fit_v2`) and fitting N = 256

**v2 (2026-10-15): the DEMAND is what TRAINING will need, not what startup left in the cache.** v1 read the peak
reserved during the dry update from whatever cache startup had left — on `rb_xs_s2701` (X26's argv at `71351ff5`) the
region gate's 8.2 GiB peak was still cached (9,790 MiB reserved), so a run whose update peaked at 6,579 MiB allocated
was refused (headroom 978 < 1,024). v2, in `update_fit.dry_update`:

1. hands the allocator's cached blocks back first (`release_cached_blocks`: `gc.collect` + `empty_cache`; the gate
   already releases its own, `compile_flags.md` "The gate releases its memory"), so the reading starts from the steady
   state's floor;
2. runs the dry update, then the MID-RUN CANARY's check once on the restored learner (`CompileCanary.measure`: the
   gate's rungs on the golden rows, with training state resident — the run's own order at update 10 and every 100
   updates after; its disagreement text, if any, is a NOTE on the line, never a verdict here);
3. DEMAND = the PEAK RESERVED over both segments (`fit_demand`, pure, pinned by `update_fit_test`). Reserved, not
   allocated: the gap is the allocator's fragmentation over the sequence, MEASURED (`fragmentation_mib` in
   `update_fit.json`, beside `update_demand_mib`, `canary_demand_mib`, `canary_peak_alloc_mib`, `canary_note`).

The bar is unchanged (1,024 MiB). The line names both parts: `demand (peak reserved) D MiB (the update U; the canary's
check C reserved / A allocated), peak allocated …, fragmentation …`.

**The fill's inputs (`gen3_update_fit_fill_inputs_v1`, 2026-11-11).** A real rollout reaches `train()` through the
collector's fill (`RustCollector._fill`), which writes more than the buffer's arrays. No fill made the fixture, so
`dry_update` provides each such input itself, from one table (`update_fit.FILL_INPUTS`, `provide_fill_inputs`):

| the fill writes | read under | the dry update hands `train()` |
|---|---|---|
| `rollout_buffer.magnet_logp` | `--magnet-kl-coef` > 0 | the fill's OWN pass: T2's magnet slot serves the fixture's rows (`magnet.fill_column`). The update trains with the term; the pass is the demand's `fill_inputs` segment. Never skipped or zeroed |
| `rollout_buffer.teacher_logp`, `rollout_buffer.teacher_value` | `--online-teacher` | the fill's OWN pass: T2's teacher slot serves the fixture's rows (`online_teacher.fill_columns`, one pass for both columns). The update trains with the two teacher terms. Never skipped or zeroed |
| `_overlap_prox` | `--overlap-collect` | a stand-in: the fixture's own log-probs, an identity rewrite (w = 1) |

- A lever that is on and whose input cannot be provided is `FillInputMissing` (FATAL_CONFIG) before `train()`, naming
  the lever. A typed refusal raised inside the dry `train()` keeps its type and carries a note that it came from the
  fixture rollout.
- The fill's other writes on the learner are listed with their reason in `FILL_WRITES_TRAIN_DOES_NOT_REQUIRE`.
  `update_fit_test` holds `RustCollector._fill`'s source to the two tables (its writes on the learner, and every
  callee it hands the learner to), so a new write fails the gate until it is declared.
- T2 is a function of its rows: the magnet's pass moves no learner bit and no played bit. It does advance T2's own
  serving counters (`flushes`, `rows_served`, `batches`) by the fixture's rows.
- Cause: CE-3d's first fork (`rb_x35_ce3dswap_s7321`) died at step 0 in this check with `MagnetError` (no column).
  The check runs on CUDA only and no CPU test ran the dry update with the lever on; `update_fit_test` and
  `rust_rollout/magnet_integration_test.py` now do, the second on the real T2 in the launch's order.
- **UNVERIFIED on the GPU** (built without a lease): the `fill_inputs` segment's size, and that the magnet slot's
  flush before the first rollout, from an emptied cache, grows T2's reservation by nothing it warns about.

**PREDICTIVE, read on the GPU** (RTX 3080 Ti, the X26 argv, `GEN3AI_CANARY_FIRST=2`):

| code | gate + prewarm (ledger: reserved Δ / peak alloc) | dry update reserved | dry canary reserved / alloc | demand → headroom | the run: reserved at updates 1–4 / canary at update 2 |
|---|---|---|---|---|---|
| `71351ff5` (v1, the refusal) | +7,188 / 8,244 | 9,790 (from the gate's cache) | — | 9,790 → **978 FATAL** | — |
| `e092a02b` (v2 demand, the relocation graph still retained) | +534 / 8,244 | 8,426 | 9,624 / 8,264 | 9,624 → 1,170 PASS | 9,624 at every update (= the prediction) / 8,223 allocated (state 984 + transient 7,239) |
| `20c07e0b` (v2 + the relocation keeps nothing: THE FIX) | +492 / **5,480** | 8,324 | 8,324 / 5,500 | 8,324 → **2,444 PASS** | **8,324 at every update (= the prediction)** / **5,458** allocated (state 984 + transient 4,474), PASS; 4 updates, no OOM |

The update now sets the demand (its `batch` segment); the fixed canary fits inside the cache the update leaves (its
peak reserved adds nothing). Logs: `/tmp/x26memfix/models/rb_memfix_{old,new,v3}/launcher_child.log` (scratch; the
numbers are copied here).

### The diagnostics and the canary are memory-bounded (`gen3_probe_own_graph_v1`, `gen3_reference_offload_v1`, 2026-11-11)

**Why.** With the levers below in place, what a run needed at startup was set by its own first-update DIAGNOSTICS and by
the canary's yardstick, not by training. The production recipe at two widths (98,304 rows, 8 T2 lanes, bf16 trunk; MiB
ALLOCATED per `train()` segment, from each run's `update_fit.json`):

| segment | d_model 128 (`rb_x35_x67ent_s6701`) | d_model 256 (`--d-model 256 --trunk-ffn-dim 512`, B1's wide pilot `rb_b1pilot_w_s9103`) |
|---|---|---|
| training's forward / backward | 4,801 / 4,608 | 7,139 / 6,881 |
| grad-balance probe (`probes`) | 6,516 | 9,053 |
| per-term noise probe (`noise_probe`) | 6,579 | 9,106, and it ran out of memory there |
| the canary's check | 5,458 | 8,703 |
| demand (peak reserved) → headroom | 8,314 → 2,492 PASS | 10,768 → **2.5, `UpdateWontFit`** |

About 1,660 MiB of the reserved peak is not reclaimable at either width (`fragmentation_mib`; 1,188 of it T2's private
CUDA-graph pools), so the wide arm passes only if nothing allocates past ~8,080 MiB. Both probes read one gradient per
loss term off the micro-batch's LIVE graph (`retain_graph=True`, before the real `backward()`): a whole backward's
transient on top of the retained graph. The noise probe's sampler caught its own OOM and retired itself per `train()`
call, so `train/noise_scale_<group>` existed at 128 and silently did not at 256.

**Two changes; neither moves a number training produces.**

1. **Each probe gradient comes from the probe's OWN forward** (`instrumented_ppo/probe_forward.py`). After the
   micro-batch's `backward()` (its graph is gone) and before the optimizer step (the parameters are the ones the real
   forward read), the probe re-runs R1 on the same rows through the same installed region and takes the gradient with
   `retain_graph=False`. A probe's peak is then a training forward's plus one gradient. Values: the same function of
   the same inputs — bit-equal to the retained-graph reading on one CPU thread (`probe_own_graph_test.py`).
2. **The fp32 reference arm keeps at most 2,048 MiB of saved activations on the card**
   (`agents/model/saved_offload.py`; `compile_regions._r1_reference`, the startup gate's and the canary's yardstick).
   Later saved tensors wait in host memory and return when their backward node runs. A host round trip is a byte copy,
   so the arm's loss, log-probs and gradient are bit-identical (`saved_offload_test.py`, on the CPU with the offload
   forced) and every bar and envelope calibrated against it keeps its basis. On the card the plain arm's own gradient
   is not run-to-run bit-stable (2026-11-11: two plain arms agreed on the loss and the log-probs and differed in the
   gradient), so the CUDA cell runs its compared arms under `torch.use_deterministic_algorithms` and judges the
   bounded arm against the measured spread of four plain arms: zero spread demands bit identity, otherwise a
   relative-L2 distance within 4× of it passes, 16× or more fails, and between the two the cell is INCONCLUSIVE. One rule in bytes at every width; an arm that saves less is untouched.
   **The ledger counts handles** (one host copy each; `saved_offload.LAST`), because autograd neither unpacks every
   saved tensor nor unpacks it once: `offloaded == returned + never_unpacked + host_live`, with `unpacks ≥ returned`
   the copies back (`saved_offload.unsettled`). A node the loss never reaches (read only through a `.detach()`) never
   unpacks its copy; a tensor saved by several nodes is copied out once and back by each (the card at 2,048 rows,
   2026-11-11: 451 out / 407 back with nothing kept, 99 out / 108 back at the default budget; both reproduced on the
   CPU). The graph alone owns a host copy, so it is freed with its node. `host_live` at scope exit is what the
   extractor's own graph-carrying stashes (`damage_op.stash`, `value_entity_pool.last_att`) still hold until the next
   forward replaces them: 4 handles, 0.03 MiB at 64 rows forced on the CPU, never added to across canary calls or the
   null's arms. A strided view the copy would re-lay out is refused and stays on the card OUTSIDE the budget
   (`refused_mib`: 583 MiB at the default budget on the card, so the arm holds 2,048 + 583 MiB of saved tensors).

**A probe can no longer vanish.** Nothing in the probe path is caught: an OOM inside the dry update is `UpdateWontFit`
at startup, and a probe failure mid-run stops the run. A re-run that registers different terms from the real forward is
a `ProbeGraphError`.

**The update's numbers are unchanged** — `autograd.grad` writes no `.grad`, the re-runs sit under `fork_rng`, and the
probes still run on the same micro-batches. Pinned on the learner golden (`probe_own_graph_test.py`): the update with
every probe on and the update with all of them skipped both reproduce the COMMITTED golden (recorded before this
change), with identical optimizer state and torch / numpy / python RNG streams; `diagnostics_cadence_test.py` and
`update_fit_test.py` hold the same on their own learners.

**What it costs.** One R1 forward per probe gradient: `2 + n_aux` for grad-balance and `groups × accum` for the noise
probe on a diagnostic update (production: 10 + 4 × 32). Estimated +8–12 % on a diagnostic update and about 1 % of
learner wall at `--diagnostics-every 10` — NOT re-measured: the learner benchmark's noise probe was 128 backwards in
11.5 % of a 58.5 s update, 52 ms each, and a forward costs no more (`train/noise_per_term_ms` meters it live); `lifecycle/compiled_region_calls` is higher on a diagnostic update by the same count. The reference arm pays two
transfers of what it offloads (`saved_offload.LAST["seconds"]`), once per canary and per gate rung, and a host-memory
transient of that size.

**The demand model is unchanged and still covers it**: `dry_update` runs the real first update (every probe on, now
on their own forwards) and then the canary's check, and reads the peak reserved over both. The segments the hook books
are in `phase_hook.py` (a micro-batch's marks: `forward`, `ridealong`, `loss`, `kl`, `backward`, `probes`,
`noise_probe`, `optim`).

**UNVERIFIED on the GPU** (built without a lease). Expected at d_model 256, from the table: the probes peak near the
forward (7,139) plus the sampler's accumulators and one gradient, ~7,300–7,550 MiB allocated; the canary's binding arm
becomes eager bf16 (~7,230). Demand ~8,900–9,200 MiB → headroom ~1,500–1,900 MiB against the 1,024 bar. The validation
that turns this into a reading: the CUDA cells of `probe_own_graph_test.py`, `saved_offload_test.py` and
`compiled_first_update_test.py`, then one startup at each width — `update_fit.json` must show headroom ≥ 1,024 MiB with
`probes` and `noise_probe` within ~500 MiB of `forward`, the first update must log every `grad/*` family and
`train/noise_per_term_ms`, and the first canary must pass.

v1's text below is kept for the parts v2 did not change (the dry update itself, the restore, the levers).

**The check — MEASURED, not a lower bound** (`agents/training/update_fit.py`; it replaced
`cuda_ledger.check_device_batch_fits`, whose sum of startup rows passed N = 256 with the X26 heads and
then OOMed in update 1). At the end of startup, on both paths, after the ledger — with T2, the compiled
regions and the declared optimizer state all on the card — `dry_update` runs ONE REAL `train()` (one
epoch: the production code path unchanged, R1's compiled micro-step at the production micro size, the
eager tail, backward, accumulation, clip and optimizer steps, the micro-batch staging, the first-update
diagnostics, and K9(b)'s behaviour PROBE under the Rust core) over a FIXTURE rollout of the buffer's full
declared shape (the K9 learner golden's real labelled rows, tiled; the fixture's stored log-probs are the
policy's own, so the probe judges it correctly, warn-only, its dump in a temp dir), then restores the
learner EXACTLY — modules and optimizer state in place, the python / numpy / torch / CUDA RNG streams,
every instance attribute of the model and its modules, the logger. The run after it is bit-identical to
one without it (`update_fit_test`, on the golden: weights and logged losses). Verdict, deterministic:

    headroom = (reserved_now + device_free_now) - demand (v2: the peak reserved over the dry update + the dry canary,
                                                         from an emptied cache) >= 1,024 MiB

1,024 = K6's 512 MiB ceiling margin + the sizing study's D-6 rule (ceiling − demand ≥ 512), so a pass is
D-6 at the first update. Below it, or an OOM inside the dry update, is `UpdateWontFit` (FATAL_CONFIG),
naming the levers; `<run_dir>/update_fit.json` keeps the reading and each `train()` segment's peak
(`phase_peaks`, booked by a `phase_hook`). Cost: one epoch, 13–17 s at startup (measured 12.7–17.4 s,
N = 48 and 256). `GEN3AI_UPDATE_FIT_SNAPSHOT=<path>` dumps the allocator's history of the dry update.
🚨 The dry update calls `model.train()` — the SAME method a benchmark worker replaces. A tool that swaps `train`
process-wide (`learner_benchmark`, `main.compile_inventory`) would take this startup call as its measurement, so
both install `learner_benchmark.learn_loop_only`: the tool is live only from the learn loop's first collection
(`designs/ops/testing.md`).

**PREDICTIVE — measured against the real first update in the same process** (RTX 3080 Ti 12 GiB, torch
2.8, fp32, rust core, `--arch production`, the X26 heads incl. `--ridealong-rnd-variants all`):

| run | dry: peak alloc / reserved | real first update: peak alloc / reserved |
|---|---|---|
| N = 48, resident batch | 7,424 / 8,566 MiB | 7,230 / 8,570 MiB |
| N = 256, all levers | 6,426 / 7,844 MiB | 6,230 / 7,910 MiB |
| N = 256, heads OFF, all levers | 6,386 / 7,814 MiB | 6,190 / 7,880 MiB |

Those reserved gaps (+66 MiB on the real update) were the staged batch's per-update SIDE STREAM, not
eval cycles: each update's new stream stranded its micro-batch cache (next section). With the copy on the
compute stream the dry update's demand IS the steady state's — 7,768 MiB predicted, 7,768 MiB at every one
of 40 real updates (N = 256, heads OFF; below). Allocated ~+195 MiB conservative. Before the probe was in the dry update it
UNDER-predicted by 1.37 GiB: the probe WAS the peak (below).

**The old N = 256 shape is refused at startup.** N = 256 + the X26 heads, resident batch, T2 uncapped:
demand 10,650 MiB against a 10,702 MiB card → headroom 51 MiB → `UpdateWontFit` (exit 3), where the
2026-10-01 launch had OOMed in update 1.

**The levers that fit N = 256 — all numerically identical** (no learning or recipe change; the trainee's
T2 rows replay at the same bucket as before, so its log-probs are bitwise unchanged):

| lever | what | measured saving |
|---|---|---|
| K9(b) probe keeps NOTHING for backward (`gen3_probe_releases_graph_v1`) | `consistency.behaviour_probe`'s eager grad-mode forward of one micro-batch (2,048 rows) ran BEFORE the epoch loop and its saved activations were the update's PEAK; it now runs under `saved_tensors_hooks` that drop them (grad mode, kernels and values unchanged — bitwise, `update_fit_test`), and the stashes that held its graph are released | N = 48 real first update 8,790 → 7,230 MiB allocated, 9,550 → 8,570 reserved |
| `--device-batch staged` (DEFAULT, `gen3_device_batch_mode_v1`) | each micro-batch gathered on the host by a prefetch thread, copied non-blocking on the COMPUTE stream (`gen3_staged_compute_stream_v1`; it was a per-update side stream, below); the resident K8.6 copy of the whole rollout is gone | −1,088 MiB of update peak (1,135 → 47 MiB on the card) |
| T2 per-slot bucket caps (`gen3_slot_bucket_caps_v1`, `--t2-opponent-bucket-cap 64`) | each lane's CUDA-graph pool is sized by its largest capture: uncapped at N = 256, 8 lanes × 232 MiB; capped, only the trainee's lane captures 256 (others ≤ 64, a 60 MiB pool) | T2 startup row +1,399 / +3,924 → +850 / +2,112 MiB (alloc / reserved) |
| T2 slots hold no ride-along heads (`gen3_opponent_inference_load_v1` + `served_replica`) | 18.2 MiB per slot at the X26 surface, never copied | T2 row +1,653 → +1,399 MiB allocated (heads then without RND variants) |

**The caps keep T2 bit-faithful — on-GPU parity at N = 256** (deferred descriptor, 2026-10-02, `~/gen3ai_archive/memfit/t2_caps_n256.json`, 31 slots, 8 lanes, the X26 heads):

| buckets | slot × bucket checks | max \|Δlog π\| | max \|ΔV\| | failures | T2 reserved | trainee lane pool | an opponent lane pool |
|---|---|---|---|---|---|---|---|
| capped (8, 64, 256), opponents ≤ 64 | 376 | 1.31e-6 | 7.2e-7 | 0 | 2,168 MiB | 1,516 MiB | 64–180 MiB |
| uncapped (8, 256) | 372 | 1.67e-6 | 7.2e-7 | 0 | 3,834 MiB | 2,336 MiB | ~210 MiB |

The staged batch's CUDA tests pass on the GPU on the compute-stream code (2 passed, `~/gen3ai_archive/staged_stream/cudatests_new.log`). The sizing study's arms B / C (N = 256, `7ef99979`) started clean through every startup gate and showed the climb the next section fixes.

**Deferred descriptors (memfit chain, 2026-10-02 01:43–02:46, `~/gen3ai_archive/memfit/status`; CPU-CONTENDED — the sizing study's meter queue ran until 02:33, so none is a clean timing):**

- **Staged vs resident update time.** At N = 48 with the X26 heads, 4 updates each. The first update and the one straddling an eval are dropped, so n = 2 for each.
  - `--device-batch staged`: 41.2 / 42.8 s.
  - `resident`: 44.1 / 46.7 s.
  - So staged is NOT slower. With n = 2 under contention, that is a direction, not a measurement.
- **Uncapped T2 at N = 256 + heads (`--t2-opponent-bucket-cap 0`):** REFUSED at startup by `UpdateWontFit` (exit 3), as designed. No throughput A/B was possible on that shape.
- **The uncontended rerun of N = 256 + heads + promotions (`ship_n256h_b`):** hit its 1,200 s hold after 2 updates (exit 124), because it was contended. It is NOT a read. The fix's own acceptance run (next section) supersedes it.

Where the peak lived until 2026-11-11 (dry update, per segment, N = 48 resident): the per-term noise-scale probe
7,424 MiB and the once-per-call grad-balance / rank probes 7,382 — first-update DIAGNOSTICS, ~1.4 GiB
above the micro-step's backward (5,997) and forward (5,476); a plain update peaked ~1.5 GiB lower. The probes
now run on their own forwards (the section above), so a diagnostic update's peak is a plain update's plus one gradient.

**The micro-step's activation footprint is the model's real size** (allocator snapshot of a micro-step,
2,048 rows): ~2.5 GiB of forward activations saved for backward (the entity trunk's 61-token × 128-wide
tensors, 61 MiB each at 2,048 rows, ~40 of them; SDPA ~0.66 GiB; the damage op's pairwise status /
paths tensors ~0.34 GiB) and ~1.9 GiB of backward working set (fused reductions, the embedding-backward
buffers). Nothing found duplicated or held past its use inside R1. Recomputation (activation
checkpointing) would trade memory for a different compiled program — not a fit lever.

**N = 256 + the X26 heads, fitted** (all levers, `--self-play-start-wr 0 --promote-threshold 0`, an eval
every rollout, 5 updates, `~/gen3ai_archive/memfit/`): startup headroom 2,683 MiB; 5 evals, 4 promotions
each loaded into its T2 slot, exit 0; first update 6,230 / 7,910 MiB, the plain ones 4,73x MiB allocated;
K6's trend `OK @ update 4: demand 7.85 GiB, ceiling 8.80 GiB`; D-6 at update 4: ceiling 9,010 − demand
8,040 = 970 MiB ≥ 512 — with ~1.3 GiB of the card held by four detached ladder updaters at the time
(below). gnome-shell's 491 MiB was NOT freed for any of this.

**FINDING — the promotion's ladder updater was on the GPU** (`gen3_ladder_off_gpu_v1`). Each promotion
spawns `agents.training.snapshot_ladder` detached; it plays on the CPU but its imports opened a CUDA
context, 330 MiB of the training card each, and each outlived its promotion by 15+ min (four alive at
once at a promotion per rollout). It now runs with `CUDA_VISIBLE_DEVICES=""` in a CPU LANE (`utils.cpu_lane`: the kernel refuses it the
driver, which the variable alone does not; the trainer itself is untouched). On a box that cannot make a lane the
update is SKIPPED with one `🛑 [LADDER] … SKIPPED` line and training goes on. The startup fit
check cannot see a process spawned later; K6's trend is what watches that.

## The staged batch's stream — the after-startup climb, and the counters that see it (`gen3_staged_compute_stream_v1`, `gen3_reserved_after_freeze_v1`)

**The finding (sizing arm B, 2026-10-01: N = 256, 10 epochs, heads OFF, pin `7ef99979`).** RESERVED
climbed +66 MiB per update from the startup fit's 7,814 MiB to 9,674 MiB over updates 1–31, then stayed
flat for the remaining 51 updates; device free fell 2,515 → 854 MiB and D-6 failed at steady state
(`[CudaMemTrend] WARN` from update 30, headroom 341.5 MiB). The allocated peak (4,724 MiB) and the
quiescent floor (~980 MiB) never moved, `cuda_ooms` = `alloc_retries` = 0, and `segments_after_freeze`
read 0 the whole run. Arm C (5 epochs) climbed the same +66 MiB per update to the same 9.45 GiB demand at
update 32, so the growth was per `train()` call, not per epoch; evals (every ~20 updates), promotions
(first at ~6.0M steps) and the rank probe (every 10th update) do not line up with it.

**The cause.** `device_batches._StagedGather.__init__` built a NEW `torch.cuda.Stream` for the side-stream
copy at every `train()` call. torch hands streams out round-robin from a pool of 32 per priority. The
launcher runs every child under `PYTORCH_CUDA_ALLOC_CONF=expandable_segments:True`
(`main/launcher/child.py`), where the caching allocator keeps a segment PER STREAM and a cached block
serves only its own stream, so each new stream stranded its in-flight micro-batch blocks (+46–66 MiB)
until the pool wrapped: 31 real updates + the startup dry update = 32. Every segment counter read 0
because `memory_stats` does not count expandable segments.

**The fix: no side stream.** The copy runs non-blocking on the COMPUTE stream. The side stream bought no
overlap: it waited on the compute stream before every copy, and the compute stream waited on it after.
The micro-batches are bit-identical (a gather is exact; `instrumented_ppo_device_batches_test`). The class
fix is the static gate's `cuda_resource` kind (`src/learner_lifecycle_gate_test.py`): a `torch.cuda`
stream, CUDA graph, capture, graph pool or `MemPool` built in a training-step path — the learner, the T2
service, the rust collector / eval core / env — FAILS outside `@startup_builder` / `_setup_model` /
`_build`. A bare `__init__` does NOT exempt it, because the leak sat in a per-update helper's `__init__`
(T2's `Engine.__init__` and `_build_graphs` are declared `@startup_builder`).

**Measured, A/B** (RTX 3080 Ti, torch 2.8, fp32, rust core, `--arch production`, N = 256, n_steps 48,
10 epochs, no evals, 40 updates; run dirs `~/gen3ai_archive/staged_stream/runs/ss_ab_{old,new}_*`):

| arm | startup fit demand | update peak reserved, updates 1 → 40 | device free | streams |
|---|---|---|---|---|
| OLD (`0aad283f`, per-update side stream) | 7,814 MiB | 7,880 → 9,674 (+66/update to update 31, then flat) — B's series to the MiB | 2,515 → 854 | not counted |
| NEW (compute stream) | 7,768 MiB | **7,768 at every update** | 2,760 flat | 9 flat |

The fit check's prediction equals the steady state exactly. D-6 at steady state (heads OFF): ceiling
10,016 − demand 7,768 = 2,248 MiB, against B's 341.5.

**Acceptance — N = 256 with the X26 heads ON** (`--ridealong-ensemble 5 --ridealong-rnd --ridealong-adv 5
--ridealong-opp 5 --ridealong-rnd-variants all`), production shape (n_steps 384 = 98,304 rows, 10 epochs,
the production eval cadence: evals at 2.0M and 4.0M steps, one promotion loaded into its T2 slot),
44 updates, one process (`~/gen3ai_archive/staged_stream/runs/ss_accept_n256h_1790927726`): the fit
check predicted 7,798 MiB; the update and rollout peak reserved read **7,798 MiB at every update**
(1 → 43 dumped; the 44th is the undumped last update, TECH-DEBT §2(b)), device free 2,730 flat,
`reserved_after_freeze` 0, `streams_after_freeze` 0, 9 streams, no retries or OOMs. **D-6 at steady
state: 10,016 − 7,798 = 2,218 MiB** (≥ 512). **PROJECTED, not run:** before the fix the same climb
(+1,860 MiB, measured with the heads OFF) on this fit ends at ~9,660 MiB, ~360 MiB of D-6 headroom — a FAIL. gnome-shell was NOT freed. A pure-torch check (no repo code) shows the
mechanism alone: one new stream per update adds a segment and a stream to `memory_snapshot()` every update
while `memory_stats`' segment count reads 0; on the compute stream it holds one stream and 62 MiB.

**The counters (`cuda_memory_trend`, `gen3_reserved_after_freeze_v1`).** Every sample takes a SEGMENT
CENSUS from `torch.cuda.memory_snapshot()` (`segment_census`: segments, and DISTINCT streams owning one),
which fills the segment count when `memory_stats` reads none. Measured from the FREEZE sample (the warm-up
updates included — they are after the freeze too; `segments_after_freeze` used to start at the first
windowed sample):

- `reserved_after_freeze` — reserved grown since the freeze. Above `RESERVED_AFTER_FREEZE_WARN_BYTES`
  (128 MiB) while it is still RISING, a WARN: demand the startup fit never measured. The tolerance's
  cause: the dry update is one epoch and a real update ten; the measured excess after the fix is 0.
- `streams_after_freeze` — streams holding cache that the freeze did not have. Any rise is a WARN
  (tolerance 0: every stream is a declared startup acquisition).

Both WARN, never STOP (a bounded growth that stops is not a leak); B's series WARNs at the FIRST window
(update 4) and on every window until the climb ends (`cuda_memory_trend_test`), where it used to be
silent until headroom ran out at update 30. Both are written at every sample (the memory half, above).

**What is still not covered.** T2's own `InferenceService._frozen_guard` counts `segment.all.allocated`,
which is blind under `expandable_segments:True` the same way; it POISONS on a hit, and a snapshot per
flush is too slow, so its fix is a TECH-DEBT row, not this unit (`designs/ops/TECH_DEBT_BACKLOG.md` §2(b)).

## An opponent never trains, so an opponent load acquires nothing (`gen3_opponent_inference_load_v1`)

**The failure it closes (2026-10-01).** An X26 launch at N = 256 with the ride-along heads ON and
`--self-play-start-wr 0` died at its first pool seeding. `set_self_play_target` loaded the snapshot
through `load_model_snapshot` → `InstrumentedMaskablePPO.load` → `_setup_model` →
`_ridealong_acquire`, which built an Adam over the snapshot's 111 ride-along tensors and pre-stepped
it. The step pre-hook raised "an optimizer outside the frozen set STEPPED after the freeze", and the
sticky violation FATALed the rollout end (`~/gen3ai_archive/k6_k8/memaudit/launch_n256p.log`). The
eval sentinels (`rust_eval/launch.load_sentinels`, `eval_worker`) went through the same loader.

**The structural fix: opponents are a different CLASS.** `InferenceMaskablePPO`
(`agents/training/instrumented_ppo/inference.py`) builds the POLICY and nothing a learner needs:
- no policy optimizer at all: the policy is constructed with an optimizer class that builds
  nothing, and the checkpoint's saved Adam moments are dropped, never loaded;
- no ride-along optimizer: the heads' WEIGHTS still load, so an offline reader reads them, but a
  ride-along step raises `RideAlongLifecycleViolation`;
- no rollout buffer, no loop hooks.

It refuses `learn` / `train` / `collect_rollouts` / `save` (`InferenceOnlyModelError`). The rest is
`MaskablePPO._setup_model` in its own order, except `set_random_seed(self.seed)`: an opponent load does
not seed, and it builds the policy inside `global_rng_guard.isolated_global_rng()`, so every global RNG
stream is bit-identical before and after the load ("No global reseed after the freeze" below).

**The routes:**
- **`snapshot.load_opponent_snapshot`** — the self-play pool (`SnapshotPool.load_model`, and through it
  every T2 pool refresh) and the eval sentinels (`rust_eval/launch.load_sentinels`; the Python eval worker until
  it was deleted in poke-env retirement P6 slice 6c).
- **`snapshot.load_foreign_opponent`** — inference-only by default. That covers stable opponents,
  exploiter targets, `main.anchors`, `baselines.load` and
  the offline readers. `inference_only=False` is for an offline tool that FITS the loaded model: the
  consensus warm-start's student is the one caller.
- **Not this class, and not affected:** the prober, `play.py`, the search workers and
  the offline tools load through `snapshot.load_checkpoint_strict` — a `StrictMaskablePPO`, a plain
  `MaskablePPO` plus the strict `set_parameters` (below), which has no ride-along acquisition. None of
  them runs inside a frozen learner.

**A CPU load never unpickles training state and never creates a CUDA context (`gen3_cpu_load_no_cuda_v1`,
2026-10-06).** Every checkpoint from the ride-along heads (v126) to this fix pickled `_ridealong_opt`,
`_ridealong_opt_owner`, `_ridealong_vopts`, `_ridealong_vopts_owner` and `_ridealong_variant_disabled` into its sb3
`data` (~100 MB of the ~170 MB `data` of an X5 A/B checkpoint). sb3's `json_to_data` cloudpickle-loads every
serialized attribute onto the device it was SAVED from, whatever `device` the load asks for, so every read-only CPU
load (the prober, `main.h2h`, `main.belief_roles`, `main.policy_spectrum`, the meters) created a CUDA context on a
GPU-visible box (330 MiB measured by the CRN refit job). With the GPU hidden the same objects failed to unpickle
behind 8 warnings. The fix has three parts, all in `instrumented_ppo/strict_load.py`:
- **Save.** `NEVER_UNPICKLED` is in `_excluded_save_params`, so a save no longer writes these attributes.
- **Load.** `StrictCheckpointLoad.load` passes `never_unpickled(custom_objects)` to sb3, which substitutes None for
  each attribute INSTEAD of unpickling it. This covers the learner, the opponents and the readers, since every load
  class carries the mixin. The two `load_from_zip_file` peeks (`snapshot._patch_historical_floor`, the prober's
  `_real_policy_kwargs`) pass the same `custom_objects`.
- **Guard.** A load asked for the CPU that initialised CUDA anyway raises `CudaContextOnCpuLoad`, so any future
  pickled CUDA object is a typed error at its first CPU read.

**The semantics are unchanged, decided from the code.** sb3's `load` runs `__dict__.update(data)` and THEN
`_setup_model`, and `RideAlongTerms._setup_model` re-acquires every ride-along optimizer (an inference load sets them
to None). So the pickled Adam state was overwritten on every load, and a restart never restored it. The X26
PREREGISTRATION already states it ("the heads' Adam state resets at every launcher restart"). Nothing a resume reads
moved; the trainee's resume still comes out of `_setup_model` holding fresh optimizers bound to its own heads.
Read-only check on a real `rb_x5ab_fm_s1006b` checkpoint (CUDA hidden): before, 8 deserialize warnings; after, 0,
and `torch.cuda.is_initialized()` False. Pinned by `agents/training/cpu_load_no_cuda_test.py`, whose three tests
each fail on revert. The tests use a tripwire object, not a GPU.

**Every load is STRICT (`gen3_strict_checkpoint_load_v1`, P10 F4, 2026-10-03; readers: P10 follow-up F1).**
sb3's `load` retries with `exact_match=False` whenever the strict error mentions `pi_features_extractor`
(its "SB3 < 1.7.0" patch), and our extractor is registered under three aliases, so ANY missing extractor
key named it: a checkpoint with `alpha_head`'s keys deleted loaded as the trainee AND as an opponent with
the head at fresh init, behind one warning. `StrictCheckpointLoad.set_parameters`
(`instrumented_ppo/strict_load.py`) always loads strictly — a MISSING and an UNEXPECTED key both raise —
and answers a non-strict request with `StrictLoadError` naming the strict error FIRST (a reader that
truncates the message, the prober's drift diagnosis, still sees which keys differ). It is a MIXIN:
`OwnedLoop` inherits it (so `InstrumentedMaskablePPO` and `InferenceMaskablePPO` carry it), and
`StrictMaskablePPO` is a plain `MaskablePPO` plus it. P10-B closed the learner and the opponents; the
READERS — `play.py`'s ladder session, the prober (`ProbeModel.load` and the counterfactual rollout
players), the eval worker, `eval_trace_gen`, `cf_producer_snapshot`, `search_dividend` (the last two deleted in P6 slice 6d-1), the Rust eval
parity / benchmark harnesses and `winprob_finetune` — still called sb3's `MaskablePPO.load` and kept the
retry. They load through ONE function, `snapshot.load_checkpoint_strict(path, device=, custom_objects=)`.
It is deliberately a `StrictMaskablePPO` and not an `InferenceMaskablePPO`: an inference class also
drops the optimizer and the global reseed, and a caller that FITS and saves (`winprob_finetune`'s graft)
or that compares against an older measurement (the eval worker's seeding) must keep a plain
`MaskablePPO`'s behaviour. `src/strict_checkpoint_load_gate_test.py` keeps the class closed (a bare
`MaskablePPO.load` / `PPO.load`, an `exact_match=False`, or an sb3-algorithm subclass without the
mixin FAILS; EMPTY allowlist). Surveyed read-only over 36 random real checkpoints (`models/`,
2026-10-03): every load that succeeded still succeeds (2 current-architecture runs, prober and ladder
path alike), every one that failed still fails — as a `StrictLoadError` where the bare load raised a
shape `RuntimeError` (16 prober, 7 ladder), the prober's `ArchDriftError` diagnosis intact on all of
them; none of the 36 had been silently half-loaded by the retry. No declared non-strict
exception exists (the deleted-kwarg sanitizers pop only kwargs that build no parameters and refuse
the rest); a future one is declared in `strict_load.py`, with its reason.

**The pool's arch record is WRITE-ONCE (`gen3_pool_arch_record_v1`, P10 follow-up F1).** The opponent
load's version gate (`check_opponent_snapshot_compatible`) compares the live version against
`<pool>/model_config.json`, found beside the zips — and a snapshot zip carries no `ModelVersion` of its
own, so that file is the only witness of what the pool was written under. `SnapshotPool` REWROTE it with
its own live version on every add: after the first promotion of a session every load compared the run
with its own copy — vacuous for exactly the snapshots that can be stale, the ones already in the
directory (a resume's, a fork's seeded parent pool). The record is now written when absent, the live
version is checked against it BEFORE every add (a `ModelVersionError` naming the pool; nothing written),
and it is never rewritten. The choice of "against the record" over "against the current code": the
current code's version IS the live version, so comparing against it is the tautology; the record is the
independent side. A directory that holds snapshots but no record (a pre-record run) is announced and
recorded, unverifiable.

**F-MEM: an opponent may differ from the trainee in the ride-along keys alone.** The gate is
`ModelVersion.check_opponent_snapshot_compatible`: `check_compatible` with the declared key set
(`ridealong_heads.RIDEALONG_FLAGS`, the one source of truth) ignored, in either direction. Every other
mismatch is still a `ModelVersionError`. The T2 slot identity ignores the same set:
`slots.served_state_dict` skips every `ridealong.*` tensor, `forward_fingerprint` skips the
`ridealong_*` extractor kwargs, and a served replica drops the heads, so no slot stores, copies or
compiles them.

**The trainee stays strict.** Its resume or fork (`load_model_snapshot` with its env) is the full
`InstrumentedMaskablePPO`. It acquires every ride-along optimizer in `_setup_model`, before the
freeze, and it is checked on every key: a resume that dropped a head would silently delete a trained
baseline.

**Proof on the real path (2026-10-01, RTX 3080 Ti, torch 2.8, rust core, production, the X26 heads +
`--ridealong-rnd-variants all`, `--self-play-start-wr 0 --promote-threshold 0`, an eval every rollout;
run dirs + logs in `~/gen3ai_archive/k6_k8/oppload/`):**
- At N = 48, n_steps 2,048, 3 rollouts: three promotions, each followed by a logged
  `🧠 [SELFPLAY] pool snapshot loaded INFERENCE-ONLY`, and the pool snapshots also played as eval
  sentinels. `[LEARNER FREEZE] released — 6 checks passed`, `Training complete`, exit 0. The update
  peak was 8.79 GiB allocated / 9.53 GiB reserved (`train/cuda_update_peak_*`).
- At N = 256, n_steps 384, the run passed the pool seeding and its `set_self_play_target` load, the
  step that FATALed before the fix, with no lifecycle FATAL. It then ran OUT OF MEMORY in update 1's
  R1 micro-step (10.21 GiB allocated), which is the known N = 256 OOM above and a separate unit. With the
  heads out of the T2 slots, the ledger's rust-env-core row read 1,455 MiB allocated, against 1,685 MiB
  before the fix without the RND variants.

**Tests:** `opponent_inference_load_test`. Each test fails on revert: a pool / sentinel / foreign load
under a FROZEN trainee builds no optimizer; both F-MEM directions load; a non-ride-along mismatch is
refused; the trainee resume is strict and acquires at setup; the T2 identity ignores the heads.

## No global reseed after the freeze (`gen3_no_global_reseed_v1`)

**The failure it closes (2026-10-02, the deletion-pass manifest's P1).** sb3's `_setup_model` calls
`set_random_seed(self.seed)`. So every model load re-seeded Python `random`, NumPy and torch to the
LOADED checkpoint's saved seed. A snapshot carries its run's `--seed`, so a pool refresh, an eval
sentinel or an exploiter rung rewound the loading process's global streams to their startup state.
It was measured with a probe that wrapped every global seed / draw function and hashed the three
states at every rollout and update boundary (CPU `--debug --arch production`, forced promotions, one
run per env core):

- **The Rust core (production).** The trainee process's one steady-state global-RNG consumer is the
  PPO minibatch permutation (`np.random.permutation` in `RolloutBuffer.get`, one per epoch). Python
  `random` and torch's CPU stream are never read: their hashes are constant for the whole run, and
  teams come from per-env seeded builders (`rust_rollout/teams.py`). After each pool load
  (`rust_rollout/build.py`) and each sentinel load (`rust_eval/launch.load_sentinels`), the NumPy state
  at update entry EQUALED update 1's. Updates 8–15 replayed updates 1–8's permutations, and 16–23 did
  again. Which rows train, and how often, is unchanged, so the expected effect on learning is nil. The
  M5 sizing arms (A / A2 / A′ / B / C) had it from their first pool seed on.
- **The Python core** (every pre-M5 self-play run; DELETED in U3 — recorded as history). Each `SubprocVecEnv` worker loaded its pool
  snapshot once per generation (`MaskableAgentWrapper._ensure_pool_model`). Its teambuilders and the
  heuristic bots draw from that worker's global `random`. After the load the worker's team draws
  replayed the run's first draws exactly (25, 281, 142, 104, 558, 89, 32, 30, …), and every worker
  replayed the same stream. On the real runs, per-team trainee game counts (`metadata.json`
  `team_win_rates`) are over-dispersed: variance / mean 20–1,264 on the python core against 1.7–2.0 on
  the Rust sizing arms. N0 (`ai_v14_01_base`) spans 166–5,676 games per team where uniform draws give
  2,030 ± 45. Which teams are heavy is fixed by the snapshot seed: independent seed-1001 python runs
  correlate with N0 at Spearman 0.89–0.997, while seed-42 / seed-1002 runs and the Rust arms read
  about 0. The finding and the claims it may touch are in `designs/research_state/ledger.md`
  (2026-10-02).

**The fix: a load never touches a global stream.** `InferenceMaskablePPO._setup_model` does not seed.
It builds the policy inside `global_rng_guard.isolated_global_rng()`. That scope restores torch's CPU
generator, which a module's construction draws its init from (the loaded weights then overwrite it).
It also restores any stream SEEDED inside it, CUDA's included when initialized, so the ride-along
heads' constructor `torch.manual_seed` calls stay local. A stream only drawn from inside the scope is
left advanced, because restoring it would rewind another thread's draws.

**The guard: a global SEED after the freeze is FATAL.** `LearnerFreeze.freeze()` arms
`global_rng_guard`, and `release()` disarms it. The guard wraps the seeding functions on their modules:
`random.seed`, `numpy.random.seed`, `torch.manual_seed` / `torch.random.manual_seed` / `torch.seed`,
and `torch.cuda.manual_seed[_all]` / `torch.cuda.seed[_all]`. While armed, a call from the armed
process on a thread outside an isolated scope raises `GlobalReseedError`. That error is a
`FatalConfigError`, so the run exits FATAL_CONFIG and is not restarted. The error names the call site,
and the violation is appended to the freeze's sticky list, so a swallowed raise still fails the next
`check()`. There is no allowlist: a stream that must be reproducible owns its generator (`keyed_draw`,
a `random.Random`, a `torch.Generator`). The learner golden's harness pins its update seed BEFORE its
test freezes (`learner_golden.compute(before_train=...)`), and the K9 golden is unchanged.

**A resume or a fork seeds from ITS run's `--seed`** (`gen3_learner_segment_seed_v1`, `main.train.learner_seed`).
The trainee's own load still seeds the global streams from the checkpoint's saved seed — a fork's PARENT's:
every X35 replicate (`--seed 3501`–`3505`, forked from `rb_x26_s2601`) saved `seed 2601`, so all of them, and
every restart segment, shuffled their (independent) buffers in one shared permutation order
(`gigo_audit_datapath_2026-10-26`). After the load the trainer records `--seed` and seeds the streams from
`learner_segment_seed(--seed, num_timesteps)`, before the freeze; `check_declared_seed` (FATAL_CONFIG) guards
both `learn()` calls.

Its limits are deterministic and stated:
- A state RESTORE (`setstate` / `set_state` / `set_rng_state`) is not a seed and is not guarded.
- A name bound before arming bypasses the wrappers, so the static twin
  `src/global_rng_seed_gate_test.py` (routine, EMPTY allowlist) refuses `from random import seed` and
  every other seeding function bound by name or taken as a value in non-test `src/`.
- A forked child inherits the wrappers but not the arming (the PID is checked).

**Tests** (`global_rng_guard_test`, each failing on revert):
- every seeding spelling refused while armed, with its site, sticky;
- a seed inside an isolated scope is local, and an unseeded draw stays advanced;
- the freeze arms the guard;
- a pool / sentinel / foreign load leaves all three streams bit-identical (heads on and off);
- the post-load permutation is not the startup permutation;
- a heads-on pool load under a frozen learner raises nothing;
- the loaded weights are the saved ones.

## Smoke

`python src/main/train_rl_agent.py --debug --steps 3000` (2026-09-30, CPU): `🧊 [LEARNER STARTUP]
declared optimizer state: policy.optimizer +120` → `🧊 [LEARNER FREEZE] the first rollout of learn(): 93
modules, 120 parameters, 180 buffers, 1 optimizer(s) [policy.optimizer] with 120 state entries` →
`released — learn() returned; 4 checks passed` → `Training complete`.

## The static twin — `src/learner_lifecycle_gate_test.py` (routine tier, EMPTY allowlist)

An AST gate that fails any optimizer / `nn.Parameter` / `nn.Module` construction (torch or a repo
`nn.Module` subclass, resolved by name; every import spelling, `self.optimizer_class(...)`) inside a
TRAINING-STEP code path, unless the enclosing function is a `@startup_builder` or a class's
`__init__` / `_build` / `_setup_model`. The scope is DECLARED, not a call-graph walk: every function
in `agents/training/instrumented_ppo/`, the loss-term / probe modules the fold imports
(`STEP_MODULES`, each with its reason; a test fails when the fold starts importing an `agents`
module in neither `STEP_MODULES` nor `NOT_STEP_MODULES`, so the scope grows with the fold), and the
PER-STEP hooks of every SB3 callback under `agents/training` and `main/train` (`_on_training_start` /
`_init_callback` are startup). Blind spots, stated in the test: a helper outside the lists, a
`@startup_builder` called from a step path, a dynamically built class — the runtime freeze guard
covers each. Teeth: 24 violating snippets fail, 8 exemptions pass, and each scanner rule's removal
fails a teeth test. Landed with the ride-along builders marked `@startup_builder` (`_mlp`,
`build_rnd_variants`, `build_ridealong`, `_adam` — every caller is startup since `8812c565`).

**The `cuda_resource` kind** (`gen3_staged_compute_stream_v1`, 2026-10-01): a `torch.cuda` `Stream` /
`ExternalStream` / `CUDAGraph` / `graph(...)` capture / `graph_pool_handle` / `MemPool`, however spelled,
fails in the same scope PLUS `CUDA_SCOPE` (the T2 inference service, the rust rollout collector, the rust
eval core, the rust env's Python side — scanned for this kind only). Its exemptions are `@startup_builder`,
`_setup_model` and `_build` — NOT a bare `__init__`, because the per-update side stream that stranded
1.86 GiB sat in a per-update helper's `__init__`. `torch.cuda.Event` is not in the class (an event owns no
allocator state; T2 creates one per flush). Teeth: 9 violating snippets (the original leak among them),
4 exemptions, the CUDA-only scope.

## The ride-along heads under the guard

The ride-along heads (`--ridealong-*`) used to build their Adam LAZILY on the first update — the
case that made the owner ask for this guard. Since `8812c565` every head's optimizer (each RND
variant's included) is acquired at startup with its state pre-allocated, the late-build path is
deleted, and a missing optimizer is `RideAlongLifecycleViolation`. MEASURED under the guard
(2026-09-30, `--debug --arch production --ridealong-ensemble 3 --ridealong-rnd --ridealong-adv 4
--ridealong-opp 4 --ridealong-rnd-variants all`, CPU, torch 2.5.1): frozen at 366 modules, 362
parameters, 356 buffers, 6 optimizers (`model._ridealong_opt` + the five variants'
`model._ridealong_vopts[...]`, plus the policy's) — `released — learn() returned; 6 checks passed`,
`Training complete` (`~/gen3ai_archive/k6_k8/ridealong_smoke/run_stable.log`).

## From the training leaf (moved 2026-10-10)

> These sections headed `src/agents/training/CLAUDE.md` until its 2026-10-10 cleanup; moved here as they
> stood (minus statements verified FALSE). Where an earlier section of this doc says the same in more
> detail, both are current; fix both in the same pass.

### Process liveness guards (`watchdog.py`)

A daemon-thread watchdog keeps an abandoned smoke from lingering (the SubprocVecEnv worker watchdog that sat beside it
went with the Python env core's workers — it was a no-op on the Rust env, deletion pass U4):

- **`start_orphan_watchdog`** — for the `--debug` smoke path. A
  smoke run is a child of the launching shell/agent; if that parent dies the run is orphaned
  (PPID changes) and a hung smoke would otherwise sit as a
  multi-GB zombie indefinitely. This thread captures the launching PPID up front and `os._exit`s
  when `os.getppid()` *changes* (by-change, not `== 1`, so PID-namespace subreapers count).
  Started early in `main()` inside the `if args.debug:` block — before team/env/server setup —
  so a startup hang is covered too. **Real launcher-managed runs keep a live parent and never
  arm it.** Regression test: `watchdog_test.py` (subprocess-driven orphan + no-false-fire).
