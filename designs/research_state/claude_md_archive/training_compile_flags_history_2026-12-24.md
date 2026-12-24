# `designs/training/compile_flags.md` — the second history lift (2026-12-24)

Lifted out of `designs/training/compile_flags.md` on 2026-12-24 by the docs-health sweep that brought it from 119,991 bytes
(9 bytes under the freshness gate's 120 KB cap) to well under it, **verbatim**. This file is HISTORY and not a claim about the
present: it keeps the incident narratives, the measurement blow-by-blows, the superseded explanations and the passages whose
one home is now `designs/training/learner_lifecycle.md` or the code. Figures, run names and "now" / "currently" statements
inside it are preserved on purpose; where a sentence here disagrees with the live doc, the live doc wins. Each block sits
under its original heading; where a heading holds several blocks they are in their original order, and the live doc keeps
the rule as it binds today for that heading with a "History:" line (a few blocks are the long form of a rule the live doc now
states in fewer words; the live doc binds). The first lift (2026-10-25, the sections that had
already left by then) is `training_compile_flags_history.md`.

Append-only (`designs/research_state/claude_md_archive/` rule): add a new file for new history, never edit this one.

---

## Compiled CPU opponents — the trainer-side path was DELETED (deletion pass U3); the offline compile and its gates remain

The contract (pinned by `compile_extractor_test.py`, `extractor_compiles_test.py`, `opponent_parity_test.py`):

- **It patches the BOUND `fe.forward`, never the module** (`torch.compile(module)` prefixes every `state_dict` key with
  `_orig_mod.`). Parameters are graph inputs, so a different checkpoint does not recompile.
- **`hide_cuda` is the caller's explicit declaration**: compiling even a CPU model in a CUDA-visible process takes a CUDA
  context (~252 MiB of card), so a worker passes `hide_cuda=True` (it sets `CUDA_VISIBLE_DEVICES=""`), and a `hide_cuda=True`
  caller in a process that already holds a context is REFUSED, not compiled.
- **Speed floor `_MIN_COMPILE_SPEEDUP = 1.05`**: timed against eager at load and REVERTED below the floor. The measurement is
  the fix, never the floor (lowering it widens a broken instrument; the 2026-08 launches died on one noisy timing pair, the
  same checkpoint reading 0.78x and 6.3x minutes apart): both arms are warmed identically (`_warm_arm`) before either is
  timed, then timed ALTERNATED sample by sample with the round order flipping, and the verdict is the median of
  `_TIMING_SAMPLES` = 5 samples, each a min over `_TIMING_REPS` = 4 forwards. A timing ratio cannot tell a fragmented graph from
  a busy box, so the message prints both series, both medians and the floor and asserts no cause.
- **The warm-up observation carries `observation` AND a float32 `action_mask`** (plus `zero_extra_obs`): dynamo guards on a
  dict's key set and dtype as hard as on shape.
- **Failures are loud, never fatal to the caller**: `DISABLED`, `REVERTED` and a mid-run `FELL BACK to eager` (a ~6x slower
  forward) go through `_compile_warn` (stderr and the launcher event stream). `_eager_fallback_on_error` scopes the fallback to
  the one model and routes every grad-ENABLED call to eager (the prober backprops through this extractor for saliency). There is
  no strict variant.
- **Validation is paid once per process** (`_COMPILE_VALIDATED`): torch keys on the code object, so a second model in the process
  cannot get a different answer; the reuse path still logs `ON (reused this process's validated compile)`.
- **A decision-level parity check runs before the compile is installed** (`opponent_parity.check_opponent_parity`, once per
  DISTINCT WEIGHTS per process, cached under `weights_fingerprint`; a failure is never cached). It compares eager with the
  compiled callable on features, MASKED legal log-probs and V at the learner gate's bars (`compile_trainer._FP32_TOL` via
  `decision_verdicts`) on 16 rows of the committed real-obs fixture at B = 1 with the float `action_mask` and every declared
  extra key (the warm-up's key set, so no recompile), and on fresh weights also on the seeded perturbation ladder. **A miss
  RAISES the learner gate's typed error** (`CompileTrainerError` / `VacuousCompileParityError`) after uninstalling the compile,
  whatever else is set: a timing miss costs throughput, a parity miss is a WRONG opponent. Any other exception from the check
  takes the warn / fall-back path; a policy without the Gen3 heads is refused.
- **Its cache is hermetic** (`ensure_hermetic_cache`, below). **BLAS threads are pinned** for any process that runs CPU forwards
  beside others: `train_rl_agent.py` sets `OMP_NUM_THREADS` / `MKL_NUM_THREADS` / `OPENBLAS_NUM_THREADS` to 1 at import
  (`setdefault`, before torch loads) and `launcher/child.py` exports them; unpinned, N workers spawn N x cores threads (a ~38x
  cliff). `src/main/thread_pinning_test.py` pins it.

## The HERMETIC per-run compile cache (K3, `gen3_hermetic_compile_cache_v1`, 2026-09-30)

- **Cost**: a cold learner start (gate + prewarm) is minutes and T2 about three; a warm restart is ~0.3x of that (a 2.8 run's
  cache is ~2 GB). A fresh per-run launch is always cold by design; the shared entry below removes that for a clean checkout.

### The SHARED compile cache, by KEY (`gen3_shared_compile_cache_v1`, T25, 2026-10-10)

- Untracked files OUTSIDE `src/` do not matter: every process imports from `src/` alone, and whatever data reaches the
  model reaches it as tensor values or shapes, which Inductor's own key covers.
- No IGNORED or untracked IMPORTABLE file under `src/` (`untracked_importables`: every `.py` / `.pyc` / `.pyo` / `.pyd` /
  `.so` / `.pth` / `.pyx` / `.pxd` git does not track), because `git status` never reports an IGNORED file. Two directory
  names are skipped, each for a stated reason: `__pycache__` (CPython validates each `.pyc` against its tracked source;
  a sourceless `.pyc` outside it IS counted) and a Cargo `target/` (built from tracked crate sources; it feeds
  observations, never code, to a compile).
- The `deps/pokemon-showdown` submodule is EXCLUDED: no torch compile reads it, and the launcher's pinned worktree
  replaces it with a symlink, which makes a plain `git status` there exit 128.

- **Live use is a LEASE**: every process that compiles into an entry holds a SHARED `flock` on its `.inuse.lock`; the kernel
  releases it at death. **Pruning** runs at every shared start, least-recently-used first (`.last_used`) until the root is under
  its cap (`GEN3AI_COMPILE_SHARED_CAP_GB`, default 20 GiB); an entry is removed only under an EXCLUSIVE non-blocking `flock`
  and by renaming it to `.trash-*` first, one pruner at a time (`.prune.lock`); an over-cap entry in use stays, reported.

## Compiled GPU trainer (`--compile-trainer`, DEFAULT ON for cuda)

**At a non-default trunk width** (`--d-model`, `gen3_d_model_width_v1`, config v169) every compiled program is the same
code at other shapes. MEASURED on CPU at `d_model` 256 (2026-11-09, fp32, perturbed weights): the extractor's Inductor
C++ forward matches eager to max |Δ| 8.6e-6 at B = 8 and 16 (bar 1e-5) as ONE graph with no break; R1 traces through
dynamo (eager backend), its startup gate PASSES (every term 0.0) and the lock holds over two real updates (0 compiles
after the lock). **UNVERIFIED until a GPU window:** the CUDA Inductor / Triton build of R1 at that width, its bf16 parity
bar and canary, CUDA-graph capture of T2's buckets, and the memory either needs.

**Speed (provenance).** The extractor-only compile measured 155.1 -> 88.5 ms for forward + backward at batch 4096 (**1.75x**;
v76, RTX 3080 Ti, 3 interleaved pairs). The "~+62 % end-to-end FPS" inherits an EXTRAPOLATED ~89 % train share (measured 61 % at
`n_envs=8, n_steps=128, 2 epochs`): **UNVERIFIED** at production shape. R1's own update times are in the K8 section.

### The single-graph CUDA miscompile, and the trunk split (`gen3_inductor_trunk_split_v1`, 2026-09-28) — HISTORY

This is why torch 2.5.1 must never run HEAD code. On torch 2.5.1+cu121 the whole extractor as ONE CUDA Inductor graph
disagreed with eager on REAL rows (argmax agreement 70.9 %, extractor-gradient cosine 0.778, features off by up to 7.65)
while an all-zero observation agreed to 4.8e-7, because zeros exercise no masking, no top-K seat selection and no edge
family. Every default-cuda run from `28eaef29` (2026-08-17) to 2026-09-28 therefore rolled out, took its PPO ratio and
its gradients on the diverged function, while eval and opponents used the correct one. A deliberate graph break
(the trunk split) fixed it; it was DELETED on 2026-10-02 (deletion pass K1) with HEAD's 2.5.1 support, and torch 2.8 does
not show the fault. **UNVERIFIED:** the root-cause op was never named. 

### Lane K1 — torch 2.8 (`gen3ai_torch28`), THE DEFAULT; the split OFF there (2026-09-28; default 2026-09-30)

- 2.8 with the split off was measured parity-clean on real rows (features 2.4e-5, legal log-prob 9.5e-6, gradient cosine
  1.000000) and 1-2 % FASTER than 2.5.1 with the split (`designs/research_state/measurements/m5_k1/`).

- **torch 2.8.0+cu128** (a Blackwell card, sm_120, needs the CUDA 12.8 build; the +cu126 arch list stops at sm_90): the
  sentinel keys on the EXACT version string, so `compile_control` / `compile_config` carry a +cu128 row that COPIES the
  +cu126 one (all hashed internals were equal on the rented box). The shared env stays +cu126; a remote installs +cu128
  (`tools/cloud/vast/requirements.py`; runbook `designs/ops/cloud_gpu_benchmark.md`).

### Lane K1b — two backwards through one compiled graph (`gen3_donated_buffer_off_v1`, 2026-09-29)

Until `gen3_probe_own_graph_v1` (2026-11-11) the first real update put TWO backwards through one compiled graph (the
grad-balance and per-term noise probes called `autograd.grad(retain_graph=True)` before `loss.backward()`); the probes now
re-run R1 and walk each graph once (`learner_lifecycle.md` "The diagnostics and the canary are memory-bounded"), and the
pin below stays as a cache-key fact and for the retained-graph reference the probe tests compare against. On torch 2.8
two backwards failed twice:
`torch._functorch.config.donated_buffer` defaults True from torch 2.6, so a donating backward reuses the forward's saved
activations in place (legal only for single-use backwards); and the Inductor FX-graph cache key is blind to donation, so a
donation-OFF compile was served a donating backward cached by another process.

### The startup parity gate (`gen3_compile_parity_real_obs_v1`)

The forward selects (`selection_sites.py`); a fixture row whose eager forward sits within a rounding error of a cut can
  resolve it the other way under any other arithmetic, and which way a compiled graph goes follows its autotuned launch
  configs, not its code. X60-T s3501 died `FATAL_CONFIG` at 281M steps (2026-11-06) this way: fixture rows 11 / 12, an
  opponent's Hidden Power Grass vs Ice at the K = 6 move-seat cut 1.6e-6 apart (relative), |dlogp| 0.14 on the b256 graph
  only; eager with that pair flipped (`TieFlip`) equals the served rows to 1.2e-5, and the b256 module was byte-identical
  in a passing process (154 kernels' `.best_config` differed). So

Capped, with seeds instead of larger
  scales, because the bars are absolute and the perturbed network's compiled-vs-eager noise grows steeply (|Δ log π| 4.5e-6
  at 0.1, up to 1.7e-3 at 0.2, 0.66 at 0.5): a critic saturated beyond what 0.1 moves is refused. 

### The compile sentinel (`gen3_compile_sentinel_v1`, 2026-09-28)

**A signal under the lock.** While a compiled call is in flight, the stance rejects every Python frame that is neither
cached nor skipped by dynamo's rules (torch's own), and a signal handler runs as such a frame: its body never ran and
the sentinel exited FATAL with no save (`rb_b1c_s5101`, 2026-11-12, a SIGTERM mid-update). Every

The 2.8 differences that matter: `config.cache_size_limit` is an alias of `config.recompile_limit` (the warning reads
`hit config.recompile_limit (8)`), the stance's rejection is a plain `RuntimeError` (`_STANCE_REJECT_TEXT`,
`find_recompile_error`), and `config.fail_on_recompile_limit_hit` (a HARD cache-limit failure) is not used.

**Tests** (`compile_control_test.py`, CPU with dynamo's `eager` backend, since the cache, guards, limit and recompile path are
dynamo's): >8 signatures trip the detector; after the lock a new shape raises the typed FATAL at the call site; a SWALLOWED
`RecompileError` and a late FIRST compile are caught; the healthy two-shape alternation locks clean; **the sentinel changes no
numerics** (bit-identical on vs off); the version refusal and the hash tripwire; a handler inside a locked call is rejected
unless `lock_immune`.

`CompileControl.wrap_compiled` installs the compiled region and records any lock rejection (sticky,
`rejected_after_lock`) before it propagates, because 2.8's callback runs AFTER the recompile check and a caller's
`except Exception` could otherwise hide it.

`rank_probe` reads R1's own stashes (`last_trunk_tokens`
/ `last_value_cls`) and is HOOK-FREE: a forward hook on a compiled module is a guard, and on 2.8 the hook was silently skipped
inside the compiled frame. 

### FUNCTIONAL MASKING — the K8 prerequisite (`gen3_functional_masking_v1`, 2026-09-30)

object mutation dynamo cannot trace (17-19 graph breaks per update in the K8 inventory), and every `torch.distributions`
object validates its logits and samples with host reads. `agents/model/masked_categorical.py` is the same arithmetic as plain
tensor ops, op for op (the unmasked path's double normalisation, masking from the single-normalised `_original_logits`, the
`-1e8` floor, the masked entropy's `where`, the same `multinomial` call), and the policy's two hot paths use it: `forward` and
`evaluate_actions` (the ride-along readers get a `MaskedPi` answering `.distribution.logits` / `.probs`).
`get_distribution` keeps sb3's object for `predict`. Pinned BIT-IDENTICAL to sb3 (`masked_categorical_test`); the K9
learner golden is unchanged.

### K8 — DECLARED COMPILE REGIONS (`gen3_declared_regions_v1`, torch 2.8, 2026-10-01)

Its 2026-10-02 read (fp32, the
pinned 98,304 rows) was 40.17 s per update, n = 5, compiled share 0.892: a read, not a baseline.

Why: under `--oracle-reveal` the species belief labels are all PAD, so the zero-init
  `belief_head.species_head` gets no gradient while the golden rows still supervise it, and CPU eager fp32 errs 1.5e-2 on it
  against float64 (compiled 4.4e-7): fp32 noise that FATAL'd a run at update 10. 

`amax`'s backward is `grad * (x == amax) / sum(x == amax)`, and when the partitioner recomputes `x` in
  the backward kernel Triton's FMA contraction can differ from the forward's, so on some rows NO element equals the saved max
  (tie count 0, gradient 0/0 = NaN: a 41-parameter NaN compiled backward under fixed_mass, eager finite). `max_by_index`
  selects BY INDEX (value bit-identical, backward a scatter at the saved index; the eager tie rule gives the whole gradient to
  the first maximal element).

**R0, the compiled rollout region, was DELETED** (P10-E, 2026-10-03, owner-approved): the Rust collector serves every rollout
forward through T2 (`agents/inference/service`, gated on every served bucket at load), so the learner process never called R0,
yet every launch compiled, gated, prewarmed and canaried it (a vacuous check, standing rule 8). `Gen3DualHeadMaskablePolicy.forward`
and `rollout_core` stay, EAGER, for the toy-collector test kit, `masked_categorical_test`, the compile inventory's
`fullgraph_check` and `compile_regions.weights_regime`. A resume onto a checkpoint with a saturated win-prob head is therefore
judged by R1's loss and gradients (`test_a_COLLAPSED_critic_is_judged_by_R1_like_any_other_weights`).

The old zero-label fallback
  blanked the critic / intent / belief losses and left ~43 parameters unjudged on every fork run.

- **The lock refuses the three switches** that make dynamo run eager without an error (`CompileControl.violation`):
  `torch._dynamo.config.disable`, `suppress_errors`, and a stance other than `fail_on_recompile`.
- **The run asserts its compiled inventory** after the prewarm (`assert_inventory`: one cache entry on R1's code object); a
  learner without the micro-step is refused (`CompileTrainerError`) instead of compiling less silently.
- **Every update records** `lifecycle/compiled_region_calls`, `lifecycle/eager_fallback_calls`, `lifecycle/eager_share` and
  `lifecycle/update_wall_s`; the `TrainMsWatch` drift warning (above) is never fatal.
- A ragged micro-batch, `torch.compiler.disable` or a graph break inside a region, a cache-size-limit fallback and a guard
  failure after the lock are all refused at startup or typed FATALs.

 (`compiled_perf_guard_test` was retired the day K2 retired TF32, its only
baseline)

The extractor gate's fresh bar (1e-3) failed every healthy R1 start, because fp32 CUDA EAGER is itself the
inaccurate side against a float64 reference on some parameters (matched-noise control:
`designs/research_state/measurements/k6_k8/r1_noise/`).

  - **The INIT RECORD**: `compile_regions.record_param_init` (a `@startup_builder` in the trainer's fresh construction,
    `model_build.construct_fresh_learner`) stores `{parameter name: sha256(dtype, shape, bytes)}` as the model attribute
    `param_init_sha256`, plain JSON that SB3 writes into every checkpoint (~46 KB). A restart, resume or fork reads the
    lineage's own record from its checkpoint and nothing recomputes it after a load; a checkpoint with NO record (the K9
    golden, `main.fresh_checkpoint`) gets the zero rule alone. **Limits**: the rule is per PARAMETER, so a parameter only
    PART of which never moves is judged at the model's regime, and a record-less resume does not see a dead non-zero-init
    parameter. Neither has tripped.

- `compile_regions_trained_cuda_test` (GPU tier) runs real TRAINED weights through the real gate: the `production` baseline,
  read by name through `agents.training.baselines`, at fp32 and under the bf16 rule, with a CPU test that loads it STRICT into
  the learner golden so a stale fixture is caught without a GPU. An fp64-REFERENCED gate is deferred to
  `designs/ops/TASK_BACKLOG.md` T16 (the model is an fp32 program with ~300 `.float()` casts, and CUDA eager alone is no
  envelope: CPU and CUDA eager differ 100x on a correct implementation).

Every routine gate runs the deterministic tests of what makes the update fast: inventory == declaration, 0
compiles after the lock, the no-silent-eager FATALs, **every micro-batch of a real update on R1's compiled route (route
counts)**, **a pinned host-scalar-read count per update**, **attention on the fused SDPA kernel, not MATH**, the micro-batch
never re-copied whole per micro-step, no CUDA stream or optimizer built after startup (`designs/ops/testing.md`
"Performance-shape tests"; `src/agents/model/update_performance_shape_test.py`).

The lever inventory of `r1_declared_levers_test`
is the production argv plus the fork mask (`--fork-fraction > 0`: the obs key `fork_pg_m`, present in the env's obs space at
startup). The test (routine, CPU) builds the learner per inventory row, runs the real startup lifecycle and two real updates (0
compiles after the lock), and holds an undeclared lever or key after the lock to the sentinel's UNDECLARED SIGNATURE FATAL.

## T25 perf levers on R1 (2026-10-10)

;
  8 seeds x 15M per arm, delta +1.06 pp, 90 % interval [-1.19, +3.31]; `train_ms` 54.3 s -> 42.1 s, -22.5 %)

= 4 x 2.283, the healthy maximum
    over 159 production canary checks (window D held no production state, and its 5.4 refused the healthy C0 s3501 final's
    slice 1), re-derived from

On window D's GPU reads (B = 2,048) the MEDIAN parameter is refused above 0.22-1.29 relative
    error and the worst above 1.27-10.2 (on FRESH weights the live rung's floor makes it 1.20, so the seeded-perturbation rung
    judges). 

**At a canary on a pin carrying the per-parameter null**
    a parameter the eager bar would refuse is judged at 12 x max(eager, its dither null, floor) instead, which is no
    sharper: on the five refusing GPU states the median judged parameter's null maximum is 0.54 (p10 0.05, p90 1.02),
    so there the per-parameter rule refuses only errors several times a parameter's own gradient, and the global
    gradient envelope carries a miscompile.

Under autocast Inductor's fused kernels keep fp32 intermediates where eager rounds every op to bf16, so the two bf16 arms
    also differ by bf16 rounding and the derived K is 11.8, the envelope's 12: the same teeth for a second bar

(`_r1_reference`: R1's eager body under
    `saved_offload.fp32_reference_scope` — `fp32_scope` with the arm's saved activations past 2,048 MiB waiting on the host,
    bit-identical numbers — proved eager by the region counters)

The resolution is COMPUTED exactly from the gate's arms and confirmed by plants at 0.5 m* (passes) and 2 m* (refused):
    `compile_regions_resolution_test.py` (`test_a_10pc_…` pins the limit, so a sharper gate fails it and must update this
    bullet); the CUDA numbers come from `scripts/ops/verify_compile_gate_cuda.sh` (`summary.json`, "resolution"; PASS 4/4 at
    `87e493c3`). 

### 🚨 The bf16 canary FATAL on trained weights (`rb_toy_ent_s4001`, 2026-10-15) — diagnosed on CPU; the FIXTURE FIXED (T36), CONFIRMED on CUDA at `87e493c3`

The toy control
`rb_toy_ent_s4001` (bf16 trunk, `--compile-trainer`) ended FATAL at 72.66M steps on three pointer-head parameters this way
(compiled 4.03e-01 vs eager 2.82e-02 from the fp32 reference; the six canaries before it passed).

- It is a per-STATE lottery, not "trained weights" as such: eager bf16's error on the pointer head is BIMODAL (median 0.020
  where no row's clip branch differs from fp32's, 0.294 where one does), and two HEALTHY eager arms read a canary ratio above K
  = 12 in 18-21 % of dithered pairs. The pointer head is the exposed one (only the policy and entropy terms reach it and a few
  rows carry its gradient).

- **Diagnosis**: (iv) the FIXTURE was CONFIRMED by the GPU read; "the yardstick is unusually small" is the same bimodality; bf16
  numerics in the compiled graph is unlikely by construction (the heads, the masked log-softmax and the losses run outside the
  bf16 region); a real Inductor miscompile would be deterministic and read in the no-flip mode too. Rejected: recalibrating the bar
  (a bimodal statistic has no bar with teeth) and the stopgaps (an fp32 trunk, `train_ms` +29 %; an eager learner).

**Proof.** On the raw rows 212 of 992 healthy dithered eager pairs read the canary ratio above 12 (max 41.5x); on the RELOCATED
rows 0 of 992 (max 3.65x), and a planted 10 % backward error on `pointer_head.move_proj.weight` is still refused at the fp32 rule
(`compile_regions_clip_margin_fatal_test`, on the FATAL's rows committed as
`src/agents/model/testdata/k9_golden_buffer_rb_toy_ent_s4001_pin.npz`; `compile_regions_clip_margin_test`). **CUDA confirmation
(2026-10-15, `87e493c3`):** `verify_compile_gate_cuda.sh` PASS 4/4; the diagnostic's 8 checkpoints met every criterion (the
canary's replay passes at the FATAL's weights, relocated `branch_flips` 0 for every arm, the relocated null P(ratio > K) = 0,
`fp32_rule.over_bar` empty, C32 within 4e-6 of E32, Cbf's shift peaking at 0.110 <= 0.18). The compiled shift GROWS with training (0.050 at 15M, 0.110 at the FATAL) and eager bf16 grows alike, so
the growth is the weights', not the compiler's (`designs/research_state/measurements/x26_exit_check_2026-10-15/canary_shift_87e493c3.json`).

- **The diagnostic**: `scripts/ops/diag_bf16_canary.sh <run>`, run by the lease holder (`--plan` prints the command; module
  `src/main/ops/diag_bf16_canary.py`; CPU reads: `python -m main.ops.diag_bf16_canary cpu --run <run> --ckpts … --out D`). It
  reads the run's own checkpoints on the canary's own rows through the arms E32 / Ebf / Cbf / C32 / Cbf_emul / Cbf_aot /
  Cbf_pheager, tells a backward that disagrees with its own forward from a forward whose logits moved, and writes
  `gpu_<label>.json` per checkpoint plus `VERDICT.md` under `~/.cache/gen3ai/diag_bf16_canary/<sha>/`. `--watch PREFIX`
  (repeatable; default `pointer_head.`) picks what its per-parameter reads cover.

 (eager bf16 vs eager fp32 reads 0.161 over the toy's 62 checkpoints and
   0.055 over 10 production states; the compiled bf16 arm on CUDA peaks at 0.110).

### The check-only margin override (`--canary-shift-max`, `gen3_canary_shift_max_v1`, config v158, T37, 2026-10-15)

**Proven**:
  `main/train/canary_shift_max_test.py::test_one_update_is_BIT_IDENTICAL_with_the_flag_at_two_values` runs the K9 golden's
  update with the flag at None, 0.72 and 25.0 and compares every parameter's bytes and pinned loss scalar.

- **Printed.** The launch prints `🐤 [CANARY SHIFT MAX] V …`; every R1 rule line names the effective margin and its source
  (`[--canary-shift-max]` or `[default]`); every canary record carries `canary_shift_max` {value, source, margin}.

**Why.** The bf16 HEADROOM WATCH (`design_x26_readiness.md` §4.2) raises `R1_LOGPROB_SHIFT_MAX` (0.18) when the compiled bf16
arm's taken-action shift passes it. A code constant reaches a live run only through its pin, and **the launcher REFUSES to move
a live run's pin at a restart** (`worktree.resolve_pin`), while `--sync-to-main` would walk the run onto all of HEAD. So the
delivery is a flag a same-run RESUME may change.

**The headroom watch's RED action uses it**: when the compiled bf16 shift passes 0.18 but stays under the margin, **stop the
run at its next planned restart and resume the SAME run** (`--model <its latest checkpoint>`, the SAME pin verified with
`--dry-run`, never `--sync-to-main`) with `--canary-shift-max <v>`, v the largest `compiled` value read rounded UP to 2
significant digits with >= 1.25x headroom. The flag must exist in the run's pinned tree (any pin at or after the T37 commit;
a pinned parser that lacks it refuses the argv: `pinned_argv.pinned_parser_check`, `✗ NOT IN PINNED TREE`). The raise survives
the launcher's later restarts through the recorded field. It does not replace `scripts/ops/diag_bf16_canary.sh <run>`, which
says whether the shift is shared by eager bf16 and C32 is still ~0.

### The yardstick is not the compiled arm (`gen3_r1_yardstick_margin_v1`, 2026-10-19)

`_clip_margin_rule` used to refuse ANY arm past the margin and the canary logged it as "compiled DISAGREES with eager". At X34
update 1700 (`../research_state/measurements/x34_canary_u1700_2026-10-19/README.md`) the arm that broke M = 0.72 was EAGER
bf16 at 0.856, the canary's own yardstick, while compiled read 0.52 with 0 clip switches: a bf16 CONDITIONING tail, not a
compile bug (compiled vs eager at the SAME precision reads 0.017-0.028 on CPU Inductor, 4-6x tighter than either arm's
distance from fp32).

**The rule** (`compile_regions.YARDSTICK_ARMS` = eager, fp32 reference; every other arm, "compiled" or "graphed", is the
judged one):

1. **A yardstick out of margin is an EVENT, not a refusal.** It is recorded (`watch.*.yardstick_out_of_margin`: the arms past
   M with shift, batch row and fixture row; M; M'; each arm's first-read shift; a `📏 [CompileCanary]` log line) and never
   counts toward confirm / FATAL (`compile/canary_yardstick_events`).
2. **The rung re-runs ONCE at M' = max(M, `YARDSTICK_HEADROOM` 1.25 x the largest YARDSTICK shift)** and is judged there (a
   new relocation, new arms, the full verdict; the first read's verdict is discarded). **The compiled arm's shift never sets
   M'**, so a miscompile cannot widen its own bar. The startup gate's rungs (`r1_rungs`, the graphed accumulation rung) take
   the same path.
3. **Deterministic** (rule 8): the arms' forwards do not read the old log-probs, so the re-run reads the same shifts (CUDA arms
   are run-to-run bit-identical, window D). A yardstick STILL past M' did not reproduce its own forward: `YardstickRefusal`,
   which refuses and counts on the ladder.
4. **The log names the failing arm**: "compiled DISAGREES with eager" only when the compiled arm failed; a `YardstickRefusal`
   (and the bf16 DRIFT rule, eager bf16 vs fp32) is worded "the canary's YARDSTICK refused (eager / the fp32 reference, NOT the
   compiled arm)".
5. **Every record names each arm's worst row** (`clip_margin.worst_row`, `worst_fixture_row`) and carries `same_precision`
   (max |log pi_compiled - log pi_eager| and its row), RECORDED with no bar until a CUDA census reads it. An UNCONFIRMED or
   FATAL verdict writes the policy `state_dict` beside its record (`canary_u<update>_s<steps>_<verdict>_policy.pt`, never over
   an existing file: `gen3_canary_dump_no_clobber_v1`), at most `compile_canary.DUMP_WEIGHTS_MAX` = 3 per process.

### A PASS near its bar keeps its weights (`gen3_canary_near_margin_dump_v1`, 2026-10-25)

The X26 continuation's u1000 canary PASSED with the compiled arm 0.712 from the fp32 reference against M 0.72, but a PASS
dumped nothing, so the 478.31M weights were lost and the CUDA read cannot be replayed
(`../research_state/measurements/x26c_canary_margin_2026-10-25/` F1). Now any judged

k is 4 x the healthy maximum (1.479) of the canary's
two bf16 arms at B = 2,048 over the W0 CUDA census (20 X26-lineage checkpoints); the census refuses 0 of 20 (in sample,
leave-one-out, cross-lineage). **A replicate census of the same 20 checkpoints re-derives k = 6.0 (2026-11-05)**: 14
read under NVIDIA driver 595.91.07 and 6 under 595.99.02. Every eager and fp32 quantity is bit-identical to W0's at
both drivers. The compiled arm is NOT bit-reproducible across processes: two fresh compiles of one checkpoint differ
by up to 0.14 log-prob on a row, at the same driver. Its maximum ratio, 1.16, stays under eager's binding 1.479. The
evidence is `../research_state/measurements/canary_row_null_design_2026-10-25/` ("The census and its replicate"). The
rules around it:

- **Every record names its rule**: `canary_rule_version` (`per_row_stage1`, or `per_row_stage1_param_null` from
  `gen3_canary_param_null_v1`; a record without the field was judged at the global M, `global_m`) and `canary_rule` (k, floor, seeds, cap, the bars' source, the per-row bars, the loss
  envelope's K); the rung's watch carries `clip_margin.row_bar` (the judged arm's worst row against its bar), and
  `bar_fractions.clip_margin` reads that row against its own bar.

**Replaying a canary on the GPU (`python -m main.ops.canary_dump_replay`).** `--dump <x>_policy.pt --run-dir <run>` runs a
dumped `state_dict` through the canary's own `_check` and through the arms E32 / Ebf / Cbf, using the canary's rows (the K9
golden buffer, tiled to the run's B). Its validity is the dump's own record. `--anchor <zip> --run-dir <run>` (the X-CHECK)
puts a different run's checkpoint through the same rows, B, compile (the default R1 route) and rule. That separates a
weight-specific event from a graph-wide one (X48's kffn u200 event against the production graph: C0 / X26c). Its
validity is the anchor's own eager-bf16 numbers, which must be self-consistent across repeats and between the canary and
direct arms, because no record exists for that state. Its module docstring holds the pre-declared rule (REPRODUCES / DOES
NOT / MIXED / INVALID-REPLAY).

- **The fallback is the cap.** A null that is off, skipped by its 5 s cap, truncated, in error or short of 16 seeds puts
  every row at C, which is the global rule at M = 0.72; TB `compile/canary_row_bars_live` reads 0 then, and the record
  names the reason. The cap is wall-time-based, so which branch a canary takes can depend on the clock (on CUDA the K 16
  null measured 2.35 s, an upper bound, against 5 s).

**The X-CHECK's finding (2026-10-28, 5 repeats each, CUDA, all VALID; `~/.claude/jobs/x35/w0_2026-10-28/xcheck/`).** The
edge_bias event belongs to the **X48 s3502 u200 STATE, not to a graph class**:
- the dump REPRODUCES (c2_map 26.6 x eager);
- X48 s3502's own final checkpoint (kffn graph, about 4 updates later) DOES NOT (worst edge_bias 8.0);
- neither does X26c @480M (2.4) on the production graph;
- C0 s3501 final reads edge_bias-clean (worst 8.67 < K 12), but is MIXED: slice 1 refuses the bf16 LOSS rule in 5 of 5
  repeats (compiled 1.09e-2 > 5.4 x max(eager, floor) = 1.05e-2, about 4 % over), which a scheduled canary (slice 0)
  would not see.

That marginal loss-rule refusal is answered by the recalibration from W0's census (RULED 2026-10-28, stage 1 built:
`canary_recalibration_2026-10-28.md`): the loss envelope's K 5.4 -> 9.2 (the slice reads 0.61 of it), the per-row
margin above, the per-parameter 12 kept with no edge_bias exemption, the family bars kept for global-M runs only.

### Slice-2-only refusals: the per-parameter rule on single-row-carried parameters (2026-10-29)

- **The basis** (`src/agents/model/testdata/canary_param_null_basis.json`, from the replay by the measurement's
  `extract_param_null_basis.py`; `canary_param_null_test`): the 14 refusing reads at the five states' own weights read
  at most 1.60 under it (the eager bar refused them at 12.2-52.4); over the replay's 62,880 dithered reads the eager bar
  exceeds K on 42 and the new bar on none (maximum 9.18, a floor-dominated value-path read the fix does not move).

- **Records and replay.** `canary_rule_version` `per_row_stage1_param_null`; `canary_rule.param_null` carries the
  constants. `canary_dump_replay` / `canary_slice_read` judge a dump by its record's rule: a `per_row_stage1` or older
  record over eager alone, a new record with the null recomputed on the replay's arms.

Six of the seven production-lineage disagreements at M = 0.72 (6 of 166 checks) reproduced on slice 2 and none on
slice 1. They span the per-parameter rule (`edge_bias.s1/c2_map`, `flat_intent_head.hidden`, `hp_type_belief_head`),
the clip margin and eager's own drift. Stage 2's X26c @482M refusal (`nature_head`, at 1.2) belongs to the same
pattern. The CPU read is `../research_state/measurements/canary_slice2_2026-10-29/README.md`:

- **The carrier rows.** Each refusing parameter's judged gradient on slices 0 and 2 is carried by one to three golden
  rows in 0-31 (9, 18, 22, 24).
  - Slice 0 therefore re-reads slice 2's row, and "[2] of [2, 1]" is the expected signature.
  - For `edge_bias.s1/c2_map`, slice 1 carries no gradient at all, so only the consecutive rule can FATAL them.
- **The denominator is the outlier.** The fp32 function's own half-ulp dither moves those gradients by about the
  compiled distance (median 0.1-1.0), while eager bf16 sits 5-50x below that null.
- **Relocation amplifies at 1.2.** Row 9 (A -3.2) relocated to rho 9.37 carries 100 % of `nature_head`'s gradient.
  So a `--canary-shift-max 0.3` resume raises a lineage's exposure to this pattern; it is not a remedy for a
  per-parameter refusal.
- **CUDA's compiled bf16 sits inside that null: hypothesis (i), a real numerics difference, is RULED OUT at these 5
  states (CONDITIONING).** The GPU replay of 2026-10-30 (`python -m main.ops.canary_slice_read --dither 16`, the
  `slice2-replay` window; `~/gen3ai_archive/slice2_replay_2026-10-30/slice2_replay/`) read each refusing parameter's
  compiled median over 16 dithered seeds at 0.09-0.55 of the fp32 null's maximum: X48 `edge_bias` 0.32, N1-P s3505
  `flat_intent_head` 0.46-0.55, N1-P s3501 `hp_type_belief_head` 0.20, X26c @482M `nature_head` 0.09, A1-arch
  `edge_bias` 0.25. At the dumps' own weights A1-arch reads 1.4 x the maximum and 0.27 at the dithered weights around
  them: the dump is the selected extreme, which is why the rule judged the median.

- **Exactly lazy.** The bar is never below the old one, so the null (16 fp32 forward + backward passes at the canary's
  B) runs only when the eager bar alone would refuse (4 of the 7 production-lineage disagreements in 166 checks at
  0.72), and the verdict equals
  running it always. A PASS record's per-parameter ratio is therefore the eager statistic (an upper bound) unless the
  null ran; `watch.*.param_null` holds the null's parameters, sources and times when it did.
- **The fallback is the eager bar.** A null off (`$GEN3AI_CANARY_PARAM_NULL_CAP_S` 0), truncated by its 180 s cap, in
  error or short of 16 seeds leaves the old bar (strictly tighter), and the refusal says why.
- **Where.** The scheduled canary and both halves, on the live rung. The startup gate, the perturbed and accumulation
  rungs and the fp32 rule keep the eager bar.

### The canary-FATAL resume rule and its family bars (`python -m main.ops.canary_decide <run>`, 2026-10-26)

Source: Training Oct's X35 job log (`~/.claude/jobs/x35/FINDINGS.md`, outside the repo) and the orchestrator's rulings
there. 

The 2.64 was measured on the TOY C0 and
KEPT for global-M runs by the 2026-10-28 ruling on production provenance (`canary_recalibration_2026-10-28.md` §6): 3 of
91 healthy X35 passes read above it (maximum 5.0, D3 s3504 u200), so it errs to HOLD, and 1.25 x 5.0 would resume most
real disagreements.

### bf16 drift on a sharpening policy: the loss is read on the golden's own rows (`gen3_r1_loss_on_golden_rows_v1`, 2026-10-17)

**Why.** The loss is CONTINUOUS in the ratio (the clip switches the gradient, not the value), so it needs no relocation, but
T36's move multiplies a relocated A < 0 row's loss weight by ~4.2 (ratio 0.85 -> 3.59, and by e^(2 dM) more under a raised
`--canary-shift-max`), while `BF16_DRIFT_BARS` were derived on the golden's own rows BEFORE the relocation existed. On a
sharpening policy ONE heavy row (X26's golden row 9, |A| = 3.23) then carried 88-100 % of the drift: its fp32 log-prob moves
0.04-0.11 under a half-ulp weight dither, so bf16's shift on it is the fp32 function's own conditioning, not a near-tie. X26's
startup gate read 6.68e-3 (48 % of 0.014) at one restart; a per-state lottery with ~1-2 % per-restart odds above the bar
(UNVERIFIED on CUDA). Rejected: normalising the policy part by its sensitivity (a new unmeasured bar), a raise-only override of
the loss bars (loosens the teeth with no basis), fp32 for one trunk round (a training change).

**Proof** (`compile_regions_loss_rows_test`, each test fails on revert): the reconstruction EQUALS a forward on the golden's
rows (K9 learner, bf16 and fp32 trunk, within 1e-5 relative, one micro-batch and the accumulation rung's two); a relocation-
amplified healthy one-row shift passes on the golden's rows and is refused on the relocated ones; THE TEETH still refuse a
broad 0.2 log-prob shift (DRIFT), a non-policy loss fault in the eager arm (DRIFT) and a compiled-only loss fault (ENVELOPE).
**Not covered by a revert test:** the graphed accumulation rung's wiring (CUDA with `--learner-cudagraphs on` only; its
reconstruction function is the tested one).

**A pin BEFORE this change** (X26's `9c033489`) keeps the relocated statistic and cannot take new code. If its startup gate
refuses ONLY on the bf16 loss (the `DRIFTED … loss` or `COMPILED … loss:` lines, never a gradient, per-parameter or margin
refusal), resume the SAME run at the SAME pin from the newest periodic checkpoint whose CPU pre-flight reads at most half the
bar (`designs/research_state/measurements/x26_bf16_drift_2026-10-17/scripts/newrule.py <ckpts> 64`; its "relocated-row drift"
column is what the pinned gate judges; ~10 s per checkpoint on the agent cores; adjacent checkpoints differ by up to 10x, so
this costs <= 1-2M steps). Weigh a staged T37 raise against its cost: it moves the per-restart refusal odds from ~1-2 % to ~4 %.

### The gate releases its memory (`gen3_gate_releases_memory_v1`, `gen3_gate_memory_v1`, `gen3_canary_memory_v1`, 2026-10-15)

T36's relocation forward (one
fp32 grad-mode forward of R1's eager body at B = 2,048) STASHED its outputs on the policy and through them its whole autograd
graph (4,486 MiB of saved fp32 activations), which stayed alive under the COMPILED arm until the arm's forward replaced the
stashes; the allocator then kept the 8.2 GiB peak CACHED and the update-fit check read that cache as the update's demand
(`rb_xs_s2701`: demand 9,790 MiB, headroom 978 < 1,024, `UpdateWontFit`, with the dry update itself at 6,579 MiB). Three parts,
none changes a number:

- **The fp32 reference arm is bounded** (`gen3_reference_offload_v1`, 2026-11-11, `agents/model/saved_offload.py`): it saves
  every activation at twice the trained function's bytes and was the canary's peak (d_model 256: 8,703 MiB allocated, 403 MiB
  of fit headroom). Under `saved_tensors_hooks` its first 2,048 MiB of saved storage stay on the card; the rest are copied to
  the host and back when their backward node runs. Loss, log-probs and gradient are bit-identical (`saved_offload_test.py`,
  CPU with the offload forced; the CUDA cell judges the bounded arm against the measured spread of four plain arms, since
  the card's own gradient is not run-to-run bit-stable), so the drift bars, the envelopes and `canary_param_null`'s null keep their
  basis. Lost inside the scope: autograd's version check on a hooked saved tensor (the eager bf16 arm runs the same body
  unhooked). **UNVERIFIED on the GPU**: the bounded peak and the transfer seconds (the null's 16 lazy reference arms run
  under `PARAM_NULL_CAP_S`; a truncated null falls back to the old, stricter bars).

**The record.** Every gate prints a `🧮 [CompileRegions] gate memory` line (MiB allocated after / high-water per step); every
canary record carries `memory` {start_alloc_mib, transient_mib, peak_alloc_mib, reserved_mib}; TB gets
`compile/canary_peak_alloc_mib` and `compile/canary_reserved_mib` on a canary update. A smoke moves the FIRST canary with
`GEN3AI_CANARY_FIRST=<n>` (a test hook; unset in production). With the fix, the X26 argv's gate peaked at 5,480 MiB allocated
(was 8,244) and the update-fit headroom was 2,444 MiB (was 978); the K9 learner golden is identical. Full table:
`learner_lifecycle.md`; `designs/endstate/design_x26_readiness.md` I31.

### Lever C: R1's GRAPHED route (`--learner-cudagraphs {off,on}`, `gen3_r1_graphed_route_v1`, 2026-10-10)

**Why a second route.** R1 under Inductor's cudagraph trees passed the startup gate bit-equal, then died on the first update in
the grad-balance probe's `autograd.grad(retain_graph=True)` (F-PB-2): cudagraph trees record ONE backward per forward. The two
gradient probes (`noise_scale_terms.PerTermNoiseSampler.flush_micro`, `grad_balance.grad_balance_metrics_fresh`; diagnostic
updates only) no longer re-enter the step's graph — each re-runs R1 (`probe_forward.py`) — but a re-run on the graphed route
would overwrite the sampled step's pool outputs before its deferred host reads, so the sampled step and the re-runs keep the
un-graphed route.

### 🚨 The CPU Inductor tile2d codegen bug (`gen3_cpu_inductor_scalar_v1`, 2026-10-15) — torch 2.8.0; every CPU compile carries `cpp.simdlen = 1` (`inductor_compile.compile_on`)

- **Cause.** Inductor's CPU backend picks a 2-D TILED kernel (`TilingSelect._select_tiling_indices`) when a fusion has a
  gather at a per-row index (`x[arange, idx]`) beside a reduction over strided columns, and `CppTile2DKernel.load` then emits
  a TRANSPOSED tile load for any index whose outer stride is 1 (`need_vec_transpose`, `torch/_inductor/codegen/cpp.py`). That
  check reads only the strides of the two tile variables and does not exclude an index containing an INDIRECT variable
  (`tmp8`, defined later in the inner loop), so the hoisted load names `tmp8` before it exists. It surfaced when the end state
  became production (derived move resolution: ~178 lines of `agents/model` use the `x[ar, ...]` idiom).

- **The smallest repro** (`cpu_inductor_tile2d_test.py::_repro`, no model; B = 16, K = 18):

  ```python
  def repro(x, idx, q):               # x [B,6,K] · idx [B] long · q [B,K,6]
      g = x[torch.arange(B), idx]     # a row gathered at each batch row's own slot   (arange INSIDE the graph)
      return (g * q[..., 5]).sum(-1), g   # a [B] reduction over K of a strided column; the gather stored
  torch.compile(repro, backend="inductor", fullgraph=True)(x, idx, q)   # CPU, torch 2.8.0 -> CppCompileError
  ```

  Each ingredient is needed (`designs/research_state/measurements/cpu_inductor_tile2d_2026-10-15/`). **Shape threshold** (AVX-512,
  16 fp32 lanes): fails for B >= 16 AND K >= 16; compiles for B 8 / 15 or K 8. **UNVERIFIED:** the threshold on an AVX2 box
  (expected 8). The K9 learner golden's micro-batch is 16, which is why the CPU cell hit it.

The typed wrapper (`compile_regions._fatal_compile_errors`) used to report it as
  "a DECLARED REGION does not compile as one graph"; it now says the BACKEND's code generation failed and points here.

#### Every CPU compile site goes through ONE seam (`gen3_cpu_compile_sites_v1`, 2026-10-19)

**The inventory** (every compile call in `src/`, 2026-10-19). Routes through `compile_on(device=…)`: R1 and its graphed twin
(`compile_regions.install`; the CPU test seams reach C++ at B = 16, production is CUDA only), `maybe_compile_extractor` (warmed
at B = 1, but a reader's larger batch compiles a NEW dynamic graph at call time, and `_eager_fallback_on_error` turned that g++
failure into a silent ~6x eager fallback), `main/ops/diag_bf16_canary` on `--device cpu`, `main/compile_inventory`
(`fullgraph_check.run`; the capture backend calls `compile_fx(config_patches=inductor_options(device_of_inputs(…)))` itself),
T2's `inference/service/engine._build_graphs` (CUDA graphs; `ServiceSpec` refuses backend `graph` / `aot` off CUDA, so the
backlog row "T2 `decide` on CPU" is not reachable), `inference/service/aot.build_package` (`inductor_options(static_obs.device)`
merged into its `inductor_config.patch`) and the CPU compile tests.

**The proof on the failing shapes** (B = 16 / 32 / 64; all `slow`): `inductor_compile_test` compiles the 4-line repro at each B
through `compile_on` and through the capture's own `compile_fx`; `cpu_compile_sites_slow_test` compiles the PRODUCTION
extractor through `compile_on` at a static B on the committed real parity rows and drives `maybe_compile_extractor` to install
at B = 1 and then serve B = 16 / 32 / 64 COMPILED (it fails on the fallback warning, not only on an exception). Without the
option the production extractor's CPU compile FAILS in g++ at B = 16 and B = 64 no-grad and at B = 16 with grad, so
`maybe_compile_extractor`'s first B >= 16 call had been FALLING BACK to eager since the end state became production.

### Triton RemoveLayoutConversions at XBLOCK 16 (triton 3.4.0): the CUDA compiles at B = 2

The chain read OUR IV / EV as ``ctx.pokemon_part[:, :TEAM_SIZE, …]`` on a
hypothesis context, whose block is ``cat([ours, where(hidden, dex_row, theirs)])``: Inductor lowers the cat pointwise, so each
read was three masked loads and a select chain, and with those two `XBLOCK = 16` configs fail. 

At the fix Inductor forms the same fused kernel at each of B = 2 to 6 and it
compiles at all nine `XBLOCK` 16 / 32 / 64 configs. The pin's cut-down kernel shows why that is empirical: with the pre-fix
kernel's stored partial kept, it still fails at 32 and 64 with the direct read; with the store dropped it compiles in both
spellings. The failing shape is a stored prologue value whose chain feeds the loop, not a block size. 

Both causes were found on the CPU (Inductor's Triton codegen driven
with fake device properties, every kernel compiled for sm_86 by `triton.compile`, which needs no GPU)

| failing (CPU screen) | B = 2: 2 of 656 kernels, every `XBLOCK = 16` config | B = 2: 1 of 1,059, configs (XBLOCK, R0_BLOCK, warps) (16, 8, 2) and (16, 64, 8). B = 4: the same kernel, (32, 8, 2) and (32, 64, 16). B = 6: 0 (the prologue is not fused there); B = 8: 0 |
| since | the discrete speed mixture (config v156) | `7a0153b46` (`gen3_stat_ev_points_v1`: the EV floor joined the chain); `96f661e90` has 0 |
