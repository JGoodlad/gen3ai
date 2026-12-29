# Training — step size, batch size and the dose

Moved verbatim out of `src/agents/training/CLAUDE.md` on **2026-09-08**, in the second pass of the
topic split (that leaf was 3,183 lines / 264 KB, loaded in full for any session touching the
training package). Each section below is unchanged, including its dated measurements.

`src/agents/training/CLAUDE.md` keeps the heading and a short summary of each, and points here.
**This file is the owner of the detail.**

---

## Gradient accumulation (`--grad-accum-steps`)

A **GPU-memory lever** for keeping a large effective batch when the full minibatch OOMs. Stock
`MaskablePPO.train()` does one `forward → backward → optimizer.step()` **per minibatch**, so
`batch_size` couples the effective-batch size to the activation-memory peak — there is no
`accumulation_steps` knob upstream. `InstrumentedMaskablePPO.train()` adds one: with
`--grad-accum-steps K` it runs K `batch_size`-sized **micro-batches**, summing their gradients, and
calls `optimizer.step()` only **once per group of K**. Because gradients are additive and each
micro-loss is scaled by `1/K`, the accumulated gradient is the **exact** gradient of one
`(batch_size·K)` batch — but the backward graph only ever holds **one micro-batch's** activations.
So `--batch-size 4096 --grad-accum-steps 4` trains with the dynamics of `--batch-size 16384` at ~¼
the activation peak (the `DamageOperator`'s `[B,6,~416]` tensors + the grad-balance probe's retained
graph scale with the micro-batch, not the effective batch). `K=1` (default) is **byte-identical to
upstream** (one step per minibatch).

- **The step is gated on a full group** (`micro_in_group == accum`); a **trailing partial group**
  (#minibatches not divisible by accum) is flushed at epoch end with its accumulated grad rescaled
  `accum/micro_in_group` so the short group's step has the right magnitude. Grad-norm clipping
  (`max_grad_norm`) is applied **once per optimizer step** (per group) — i.e. to the full
  effective-batch gradient, exactly as the big batch would clip it.
- **Bit-exact when the rollout divides cleanly.** The accumulation math reproduces a literal
  `batch_size·K` batch to the float32 noise floor (~3e-8, empirically) **when `batch_size` divides the
  rollout (`n_steps·n_envs`) AND `K` divides the minibatch count** — then every group is `K` equal-size
  micro-batches. Production power-of-2 configs satisfy this (e.g. rollout 131072, `--batch-size 4096
  --grad-accum-steps 4` → 32 micro-batches, 8 groups, exact).
  ⚠️ **Correction (2026-09-29): the live lineage's shape does NOT.** `--n-envs 48 --n-steps 2048
  --batch-size 2048 --grad-accum-steps 32` gives 48 micro-batches per epoch, i.e. one full group of 32
  and a trailing group of 16 that is rescaled and stepped at full LR — two optimizer steps per epoch,
  the second on 32,768 rows. `dose.py` counts 1.5 steps per epoch there, so the recorded dose
  undercounts real steps by 4/3 (a common factor for arms at one shape; an error across shapes).
  See [`../endstate/design_learner_recipe.md`](../endstate/design_learner_recipe.md) §3.3.
- **Every micro-batch is FULL — a short one is REFUSED** (`gen3_learner_full_micro_v1`, 2026-10-19,
  TECH_DEBT F-LG-12 part 2). An update whose rows do not divide by `--batch-size` raises
  `learner_gates.RaggedMicroBatchError` (a `FatalConfigError` → `FATAL_CONFIG`) at the top of `train()`,
  before any forward or optimizer step (`check_full_micro_batches`). Before it, the eager learner trained
  such a rollout and weighted the short remainder as if it held `batch_size` rows (`loss / accum`) — a
  per-row over-weighting of that remainder in the last group of each epoch. No live run could reach it: the
  Rust collector never emits a ragged update (`RustCollector._ensure_buffer`, the trigger's quantum
  lcm(`batch_size`, `n_envs`)) and the compiled R1 refuses a second row count; the refusal makes the learner
  hold that contract itself rather than trust its caller. The trailing SHORT GROUP (fewer than K full
  micro-batches) is unaffected and exact.
- **A SUBSET-normalised aux / belief term is a mean of per-micro means inside a group**. See
  "Subset-normalised terms under accumulation" below (F-LG-12 part 1: measured, immaterial at the live
  shape).
- **KL early-stop** (`target_kl`, `None` by default so this path is dormant) discards the partial
  group (`zero_grad`, no step) on a trip — a true `(batch_size·K)` batch checks KL over the whole
  effective batch and would discard it as one unit.
- **The other (always-present) non-identity is per-micro-batch advantage normalization**
  (`normalize_advantage`, default on): stock SB3 already normalizes advantages *per-minibatch*, so
  here the normalization sample is the micro-batch (e.g. 4096) rather than the effective batch
  (16384). The difference is the normalization sample size — statistically negligible for batches of
  thousands (and it is this term, not the accumulation math, that the bit-exact check above isolates
  by running with `normalize_advantage=False`). (The grad-balance probe also samples on the first
  **micro**-batch instead of the first minibatch — a smaller, cheaper, still-representative sample; its
  memory is one micro-batch forward plus one gradient.)
- **Not version-locked / not in `model_config.json`.** It is a pure train-loop knob (no forward
  change, no weight-shape effect, no `ARCH_SIGNATURE`/`MODEL_CONFIG_VERSION` bump) — like `batch_size`
  / `n_epochs`, **forwarded as a CLI flag on every launcher resume** (set on the model in both the
  fresh-build and resume paths of `train_rl_agent.py`; surfaced in `_model_hparams` for the sidecar).
  Change it freely on resume; only the *effective* batch (`batch_size·K`) matters for dynamics, so
  `--batch-size 16384` (K=1) and `--batch-size 4096 --grad-accum-steps 4` continue a run identically.
- **The upstream-drift hash check is unaffected** (it hashes only `sb3_contrib.MaskablePPO.train`).

Tests: `instrumented_ppo_test.py` — `test_grad_accum_matches_full_batch` runs the REAL `train()` on a
minimal `MaskablePPO` and asserts `K=accum` over `batch/K` micro-batches reproduces the parameter
update of `K=1` over the full batch to `rtol=1e-4` (parametrized over divisible groups **and** trailing
short groups — (8, 3, 24) and (4, 3, 12) on 32 rows — that exercise the partial-group rescale; the
unaccumulated reference's own short last minibatch is built with the refusal bypassed on purpose), plus
`test_a_short_micro_batch_is_refused_before_any_forward` (the refusal: typed, `FATAL_CONFIG`, no
parameter or optimizer state moved) and default-is-1 + source-marker guards.

### Subset-normalised terms under accumulation (F-LG-12 part 1 — measured 2026-10-20: IMMATERIAL at the live shape, closed)

Every term in region R1 (`instrumented_ppo/micro_step.py`) is a mean over its micro-batch, and the step averages
the group's micro-batch losses (`loss / accum`, the trailing group rescaled). A term whose mean runs over ALL the
micro-batch's rows is then the exact group mean, because every micro-batch is full (above). A term normalised by
a per-micro SUBSET count (the rows or slots carrying a label) is a MEAN OF PER-MICRO MEANS: a labelled element in
micro-batch m weighs `1 / (k · n_m)` in the step instead of `1 / Σ n`. The effect has two parts: the per-element
weight spreads by `n̄ / n_m` (the CV of the per-micro count), and the effective coefficient shifts by
E[mean of means] / [ratio of sums] − 1. An empty micro-batch contributes 0, through R1's `present` gate.

There is ONE learner, `InstrumentedMaskablePPO.train()`. The eager and the compiled R1 are the same function, and
it is fed only by the Rust collector (the Python collect is deleted). So the inventory below covers both of the
row's "paths". The production surface, as R1's `MicroStatic` resolves it (`--arch production`):

| term (coef) | normaliser | mean of means? | count depends on |
|---|---|---|---|
| clipped surrogate (1.0) · entropy (`ent_coef` 0.05) | all rows of the micro-batch | no: full micro-batches | — |
| win-prob BCE, THE critic (`vf_coef` 0.5) | rows with `win_mask` | only if `win_mask` < 1 | the obs label. A complete-game buffer labels every row (the 64-row golden buffer: 64 / 64) |
| `hidden_team_set` (0.05): presence set BCE, BeliefHead set BCE | scored rows (`live & consistent`, the same rows for both) | yes | the obs + the candidate set built in the forward |
| `hidden_team_set`: hypothesis moves BCE (× `moves_weight`) | supervised hypothesis seats | yes | the MODEL (which species it seats) |
| `move_belief` (0.05) | revealed slots with a known move + supervised hypothesis seats | yes | obs + the MODEL |
| `move_latent` (0.05) | slots with a known move (cosine), plus a VICReg floor on the micro-batch's latent std | yes (cosine). The VICReg term is a batch STATISTIC, not a count | the obs |
| `spread` (0.05) | `belief_spread_mask` slots × 5 | yes | the obs |
| `nature_ev` (`spread_belief_coef` 0.05) | nature CE: nature-mask slots; EV: ev-mask slots × 5 (gated on nature) | yes, both | the obs |
| `hp_type` (0.05) · `item` (0.05) | their mask's slots | yes | the obs |
| `opp_intent` flat CE (0.05) | supervised row COUNT (bot rows weighted 0.25 inside it) | yes | obs + the forward's live candidates |

The rows not on the production path: the scalar value MSE (dropped under the win-prob critic), the fork arm's
policy mask (a subset normaliser, `--fork-fraction` OFF), and the ride-along heads (0 in production, with their
own optimizer). **The toy** (`rb_toy_ent_s4002*`, X34 / X35's toy arms) turns every belief and intent coefficient
off. Its only subset-normalised term is the win-prob critic, whose `win_mask` covers every row of a complete-game
buffer.

**Measurement (2026-10-20, `../research_state/measurements/aux_norm_2026-10-19/`: `measure.py`, `run.log`,
`simulate.json`, README).** One real Rust-collector rollout at the production surface (8,192 rows, a FRESH seeded
network against a random opponent), cut into 512 atoms of 16 rows; the REAL R1 split every term into its numerator
and count (the split reproduces R1's loss on every atom, max relative error 0); 4,000 accumulation groups per
shape compared the per-micro mean of means (today) with the whole-update mean. At the live shape (micro 2048,
K 32, 98,304 rows):

| term | labelled / row | CV of the per-micro count | measured bias (mean of means vs whole-update mean) |
|---|---|---|---|
| critic win-prob BCE | 1.000 | 0 | 0 |
| hypothesis set BCE (presence · BeliefHead) | 0.284 | 0.034 | -4.7e-06 · -3.5e-07 |
| hypothesis moves BCE | 0.294 | 0.051 | -1.8e-06 |
| move_belief | 5.648 | 0.003 | +4.7e-06 |
| move_latent (cosine) | 5.354 | 0.005 | +7.2e-06 |
| spread | 5.354 | 0.005 | +2.1e-06 |
| nature CE · EV | 5.354 | 0.005 | +2.1e-06 · +3.4e-06 |
| hp_type | 2.019 | 0.011 | -5.8e-06 |
| item | 5.354 | 0.005 | +2.5e-06 |
| opp_intent | 0.718 | 0.014 | +3.7e-06 |

Largest |bias| 7.2e-06, largest group-to-group sd 1.2e-04 (the set terms), no empty micro-batch. The shift of a
term's effective coefficient is about 1e-5, two orders under the 1e-3 materiality bar; the per-row weight
dispersion is at most 5 %. At the K9(a) golden's 16-row micro-batches the same method reads |bias| up to 2.3e-02
and 2 % empty micros (the mean of means matters only at that scale), and the `--debug` smoke (micro 256, K 9)
reads |bias| <= 5.3e-05. **Decision: F-LG-12 part 1 is closed; the exact fix is NOT built.** Caveats: a fresh
network against a random opponent, not a trained self-play agent (a trained agent's longer games label more rows,
which only lowers the dispersion); the move-latent VICReg floor is a batch statistic and is not measured; the
atoms are resampled with replacement from one seeded rollout. Re-open if the micro-batch falls toward the golden's
scale or a new subset-normalised term lands. The costed fix, were it ever needed:

- (a) For the obs-determined counts (spread, nature / EV, hp-type, item, the move-latent cosine and the critic),
  compute each accumulation group's count on the host from the buffer's label columns and the permutation. Pass
  them into R1 as 0-d tensors, and have each term divide its numerator by `N_group / k`. This touches R1's
  signature and its compile declaration, the static belief bank and its legacy-equivalence tests, both learner
  golden entries and a recorded recipe field (`ModelVersion`, pre-version → per-micro). About 1.5–2 agent-days
  at opus-high, plus a GPU compile check.
- (b) For the model-dependent counts (the hypothesis seats, the intent candidates, the set's candidate rows), an
  exact group count needs a no-grad forward pre-pass per group, about +25–35 % learner time. A lagged count is
  approximate.

### Gradient noise scale (`train/noise_scale`) — "is the batch big enough?"

A **free byproduct of accumulation** (only emitted under `--grad-accum-steps >= 2`) that answers *how
big a batch is enough* with a number instead of intuition: the McCandlish et al. 2018 **simple
gradient noise scale** `B_simple = tr(Σ)/|G|²` — the critical batch size where gradient noise stops
dominating. Below it, a bigger batch buys ~linear per-step progress; above it, diminishing returns
(you're averaging out noise that was already small, and could shrink the batch for more update steps).

The estimator needs the squared gradient norm at **two batch sizes** — and accumulation produces
exactly that for free each `train()`: ‖g‖² of one micro-batch (`B=batch_size`, read from `.grad`
right after the first micro-batch's backward, un-scaled by `accum²`) and of the accumulated first
group (`B=batch_size·accum`, the pre-clip norm `clip_grad_norm_` already returns). From the model
`E‖Ĝ_B‖² = |G|² + tr(Σ)/B`, two `(B, ‖Ĝ_B‖²)` points pin both `|G|²` and `tr(Σ)` (`_noise_scale_estimate`,
pure/unit-tested). Both single-call estimates are noisy (either can go negative), so the **numerator and
denominator are EMA'd separately** (`_NOISE_SCALE_EMA_DECAY`=0.99 ≈ a few-hundred-call window) and only
then divided — and the scalar is emitted only once both EMAs are positive (so a warmup transient never
logs a garbage value). Cost: one extra global grad-norm read per `train()` (the group norm is reused
from clipping); no extra backward. EMA state is **process-local** (resets on a launcher restart →
re-converges in a few hundred calls; not saved).

Two scalars ride the standard logger → TensorBoard + launcher TUI (`format.py` labels `noise scale` /
`noise/batch`, in the train column by `train/grad_norm`):
- **`train/noise_scale`** = `B_simple` (compare directly to your effective batch `batch_size·accum`).
- **`train/noise_scale_ratio`** = `B_simple / (batch_size·accum)` — the actionable read: **≫1 ⇒
  noise-limited** (enlarge the effective batch), **≪1 ⇒ diminishing returns** (you have more than
  enough; could shrink for more/cheaper update steps), **~1 ⇒ the sweet spot**.
- **The NSR advisor (`_noise_scale_advice` / `_emit_noise_scale_warnings`)** — when the SMOOTHED
  ratio leaves the band, a `⚠️ [NOISE]` warning goes to the launcher **Events panel** (via
  `main.launcher.ipc.emit`; plain print standalone) naming the concrete fix: ratio > 2 → "raise
  `--grad-accum-steps` ~ratio× (free — no VRAM/FPS cost, same rollout)"; < 0.5 → "over-batched,
  lower it for more steps per sample". **Rate-limited to one warning per key per 30 min** and
  suppressed for the first ~20 EMA folds (warm-up false-alarm guard). Pure decision logic
  unit-tested (`instrumented_ppo_test.test_noise_scale_advice_bands_and_fixes`). A FiLM-group half
  (`film/noise_scale*`, `--film-grad-accum-steps` and `_GroupGradAccumulator`) measured the same
  thing for the conditioning params until v78 and was deleted with the zarch family.

Tests: `instrumented_ppo_test.py` — `test_noise_scale_estimate_recovers_known_values` (the two-point
math recovers a planted `|G|²`/`tr(Σ)` exactly), `_smaller_batch_is_noisier_sign`, `_global_grad_sq`
matches a manual sum, and `_logged_only_when_accumulating` (real `train()`: skipped at accum=1, EMA
updated + scalar emitted at accum=2).

### 🚨 The total is NOT the policy gradient — the PER-TERM noise scale (`noise_scale_terms.py`)

**`train/noise_scale` is measured on the TOTAL gradient, and on this tree the total gradient is
mostly not PPO.** The loss is the clipped surrogate + the value term + the entropy bonus + a dozen
DENSE supervised auxiliaries (belief heads, win-prob, spread/nature/HP-type,
the counterfactual family). A supervised head's per-example gradients
**agree** — its target is a label, not an advantage — so its `tr(Σ)` is small and its `|G|²` is not.
Mixing it into the total therefore **DEFLATES** `B_simple = tr(Σ)/|G|²`, and the run reads
"over-batched" while the term you are actually trying to train may be starved. Acting on the total
in that state shrinks the batch the policy gradient needed.

That confound is not hypothetical here: the live runs read `train/noise_scale_ratio` **0.001 early
and 0.05 late** on the generalists and **1.1** on the v8 fold, i.e. "over-batched 16-1000x" — a
conclusion no batch-size decision should rest on until the policy term has been read on its own.

**Four groups, the SAME estimator.** `PerTermNoiseSampler` accumulates each group's gradient over
the same two batch sizes the total already uses for free (one micro-batch, and the accumulated
first group of epoch 0) and feeds them through the SAME `_noise_scale_estimate` two-point solve and
the SAME separately-EMA'd numerator/denominator. The math is not forked — the whole point of the
comparison is that a disagreement can only be the *gradient*, never the estimator.

| group | is |
|---|---|
| `policy` | the clipped surrogate AS FOLDED (`_policy_grad_term`; at the 1.0 default that is `policy_loss` itself) |
| `value` | `vf_coef · value_loss` (0.0 and therefore absent under the win-prob critic (the only critic), where the win-prob BCE carries the `value` tag instead) |
| `entropy` | `ent_coef · ent_loss_used` — **degenerate at `--ent-coef 0`** (a 0.0-scaled tensor still folds, so the group is present but its norms are 0 and both EMAs stay non-positive ⇒ nothing is emitted, which is the right answer, not a gap) |
| `aux` | every belief / win-prob / counterfactual term, as ONE bucket (`grad/<term>_share` already breaks the heads out individually) |

Three scalars per group, beside the existing pair:
- **`train/noise_scale_<g>`** — that group's own `B_simple`.
- **`train/noise_scale_ratio_<g>`** — over the effective batch. **`_ratio_policy` is the headline.**
- **`train/noise_scale_share_<g>`** — `|G_g|² / |G_total|²`, i.e. who owns the true gradient's
  squared length. ⚠️ **The shares do NOT sum to 1 and must not be read as a partition**:
  `|G_total|² = ‖Σ_g G_g‖²` carries the cross terms, so groups pulling together sum above 1 and
  groups fighting sum below it.

**The advisor now reads BOTH.** `_noise_scale_advice` takes the policy-term ratio, quotes it inside
the OVER-BATCHED / NOISE-LIMITED bands, and — when the two land in different bands **or** differ by
≥3x inside one — emits its own `total_vs_policy_disagree` warning naming the aux deflation and
pointing at `train/noise_scale_share_*`. **That disagreement is the finding this exists for**, so it
is a warning of its own rather than a footnote on the total's. The policy ratio is read from the EMA
state (`_per_term_ratio`), not from the last fold, so a call the cadence did not sample still quotes
it.

**It cannot change training, structurally.** The tagger only NAMES the terms R1 registered
(`tag_terms`; `add` returns its argument unchanged), so the loss expression is tensor-for-tensor the
one that was there. Each group's gradient comes from the probe's OWN re-run of the micro-step, after
its `backward()` and before the optimizer step (`probe_forward.py`, `gen3_probe_own_graph_v1`), by
`torch.autograd.grad`, which never writes `.grad`; the re-run goes through the installed compiled
region at the signature the update already compiled and sits under `fork_rng`. Pinned on the learner
golden (`probe_own_graph_test.py`). **A probe failure is LOUD** — nothing is caught, so a probe that
does not fit fails the startup fit check instead of dropping its scalars for one arm (it used to retire
itself per call with one printed line; `learner_lifecycle.md` "The diagnostics and the canary are
memory-bounded").

**COST — measured, and the default follows the measurement.** The probe costs `n_groups` extra
backward traversals (and, since 2026-11-11, as many R1 forwards) on `accum` micro-batches of a sampled `train()`, against
`n_epochs × n_minibatches` fwd+bwd for the call — so **the overhead is governed by minibatches per
`train()`, not by batch size**. It self-reports (`train/noise_per_term_ms`) against a new
`train/train_ms` (the whole call's wall clock, recorded as `train()`'s last line — the honest
denominator for this and every future probe's cost claim):

| shape (epochs × minibatches per `train()`, accum 2) | `noise_per_term_ms / train_ms` |
|---|---|
| `--debug --n-steps 1024 --batch-size 512` (5 × 2 = 10 units, 4 live groups) | **24.3%** (5 calls) |
| `--debug --n-steps 1024 --batch-size 128` (5 × 8 = 40 units, 4 live groups) | **7.9% / 8.0%** (two runs, 11 calls each) |
| production `--n-steps 2048 --n-envs 64 --batch-size 16384 --n-epochs 10` (10 × 8 = 80 units, 5 groups) | **≈5.0% — EXTRAPOLATED** (2× the units, 1.25× the groups), not measured on GPU |

*(Both measured rows are CPU `--debug` runs on a box carrying a live fleet. That does not
invalidate them: the numerator and denominator are wall clocks from the SAME `train()` call, so
contention stretches both and the RATIO is what survives — which is exactly why `train/train_ms`
was added rather than an external stopwatch.)*

**Default ON** (`PpoHyperparameters.noise_scale_per_term`), because the production shape is well
under the 10% bar (the rows above predate the probe's own forwards and were not re-measured). Peak
extra memory is one gradient accumulator per live group (`n_groups × Σ|params|` ≈ 5 × ~16 MB), freed at
the end of the call, on top of one micro-batch forward.

**⚠️ WARM-UP: `_policy` is the LAST tag to appear, and that is the signal, not a gap.** A group is
emitted only once both its EMAs are positive. For a strongly noise-limited term `|G|²` is genuinely
near zero at these batch sizes — with `accum=2` the estimate is `2·g_big − g_small ≈ 0` — so its
single-sample estimate SIGN-FLIPS and only the average resolves it. So EVERY reading here —
per-group AND the total — folds through the ONE `noise_scale.debiased_ema`: effective decay
`min(decay, 1 − 1/(n+1))`, i.e. a plain running MEAN until the `1/(1−decay)` window fills and the
exponential decay takes over, which is Adam's `ema / (1 − beta^t)` spelled as a decay. One negative
first sample therefore cannot suppress a tag for hundreds of calls. Measured effect on a 12k-step
debug smoke: without the debiasing `_policy` never emitted in 11 calls; with it, it emits by call
~10.

🚨 **THE TOTAL USED TO BE THE EXCEPTION, AND IS NOT ANY MORE (`gen3_noise_scale_warmup_v1`,
2026-09-03).** `train/noise_scale`'s EMA anchored on its FIRST sample at a fixed decay 0.99, so
after two samples it read `0.99·x₁ + 0.01·x₂` — the first sample, essentially, for its first few
hundred calls. That is why the first production reading on R5F15 had to be published as
"provisional, n=2", and it is the mechanism behind the smoke below in which the total never emitted
at all across 11 calls while every per-term tag did. Both halves now warm up identically, so a
young run's `train/noise_scale` and `train/noise_scale_ratio_policy` are comparable to each other
from the first reading. ⚠️ **A run's `train/noise_scale` series is NOT comparable across this
change** during its first ~100 folds — the fix moves early values by construction; the steady state
past the warm-up window is unchanged. ⚠️ And an EMA is now `(value, COUNT)`: priming
`_noise_ema_s`/`_noise_ema_g2` by hand without also setting `_noise_ema_n` leaves the fold on
sample 1, which takes the next sample whole (the one live edge, pinned in the test file).

**FIRST READING (2026-09-01, two `--debug --steps 12000 --n-steps 1024 --batch-size 128
--grad-accum-steps 2` runs, CPU, default flags so `aux` is small).** It
reproduces the confound in miniature. Run A: `train/noise_scale_share_value` = **1.00001** and
`train/noise_scale` == `train/noise_scale_value` to five figures — **the "total" IS the value
term**, contributing ~100% of |G|² — with `noise_scale_ratio` = **0.081** ("over-batched 12×").
Run B (post-debiasing) put the policy tag on the board: `noise_scale_ratio_policy` = **6.2 then
2.7** ("noise-limited") on a run whose total ratio read **0.074–0.090**. Same run, same call, ~30–80×
apart, in the direction the total hides. Do NOT read those numbers as the production runs' answer
(different device, batch, flag set, and eleven calls) — read them as the instrument working: the
term PPO actually optimizes says *noise-limited* where the total says *over-batched*.

**One thing that smoke exposed, and that is now FIXED (2026-09-03).** The TOTAL's own EMA had the
same anchor-on-first-sample fragility the per-term half was debiased for — in run B the total's
`tr(Σ)` EMA started negative and `train/noise_scale{,_ratio}` therefore never emitted at all across
11 calls, while every per-term tag did. It was deferred at the time because the byte-identity of
the total series was a requirement of that work; it has since cost a reading (R5F15's
"provisional, n=2"), so the deferral was paid off with the shared `debiased_ema` above. The
revert-catcher is
`instrumented_ppo_noise_scale_terms_test.py::test_a_negative_first_sample_no_longer_suppresses_the_total_for_hundreds_of_calls`,
which reproduces exactly this failure. ⚠️ **A CONSTANT synthetic stream cannot detect this class**
— an anchored fold reads a constant correctly too — so the constant-stream test is the analytic
anchor and the outlier test is the guard.

Two levers:
- **`$GEN3AI_NOISE_SCALE_PER_TERM=0`** turns it off for a process (wins over the class default).
- **`--diagnostics-every N`** (`gen3_diagnostics_cadence_v1`, config v124; fresh default 10, a
  pre-v124 run inherits 1) samples one update in N — together with the grad-balance, rank and
  liveness probes ([`ppo_step.md`](ppo_step.md)). It replaced the `_NOISE_PER_TERM_EVERY` constant
  (which stood at 1) after the learner benchmark measured this probe at 11.5% of a production
  update. It slows the per-group EMA's convergence in wall-clock, never its value — the EMA is per
  SAMPLE — and `--adaptive-batch policy`, which steers by that EMA, keeps the probe every update.

Tests: `instrumented_ppo_noise_scale_terms_test.py` — the per-group fold recovers a planted
`B_simple` per group (with `aux` planted 4000x below `policy`, the confound itself); `share` is
pinned as NOT a partition; the sampler's `small_sq`/`big_sq` are checked against independently
computed gradients; a partial group and a group that first appears on a later micro-batch both yield
nothing; `.grad` is never written; `add` returns the identical object; a raising probe self-disables;
**the byte-identity gate** runs two identically-seeded fresh models (a `train()` on the toy is *not*
reproducible from a restored `state_dict` — three consecutive restores drift ~5e-4 with the probe
absent — so the arms are fresh, and a third OFF arm is the control); and the advisor's disagreement
family. A source scan asserts the tags in `train()` and `NOISE_TERM_GROUPS` are the same set.

## 🚨 REGIME BOUNDARY — the KL→LR controller reads EVERY update since `gen3_eval_dump_isolation_v1` (2026-10-01)

**Before the boundary,** every eval cycle silently dropped one controller reading. The cause: the eval
callbacks publish with `logger.dump(step)` in the middle of a rollout, and sb3's `dump` CLEARS the
logger. That took away the previous update's `train/*` before `AdaptivePPOCallback` /
`TwoPhaseLRCallback` read `train/approx_kl` at `on_rollout_end`. The size of it: 1 reading in 20 on
every run with a live controller (N0: 37 of 739 updates). RankTripwire lost the same readings. Each lost update's `train/*` points were also written at
the eval SNAPSHOT step, which lies behind the current step.

**The fix** is `agents/training/logger_scope.isolated_dump` on both eval callbacks' `_collect_pending`:
- the cycle dumps only its own scalars;
- the update's scalars reach their own dump and every reader;
- the `eval/*` series is unchanged.

**What the boundary means.** A run with a LIVE controller (not `--fork-lr-freeze`) trained from this
commit onward is not comparable, on its LR / dose trajectory, with one trained before it. Frozen-LR
forks are unaffected on that axis; only their tripwire readings change. Arms on the same
side of the boundary that share an eval cadence stay comparable. Evidence and scope: ledger
2026-10-01 *THE EVAL DUMP DROPPED A KL READING*,
[`design_own_ppo_loop.md`](../endstate/design_own_ppo_loop.md) §2.1.

## THE DOSE, and pinning a fork's step size (`--fork-lr` / `--fork-lr-freeze`, `dose.py`)

**On a resume `--lr` is the controller's CEILING, not the rate.** `main/train/model_build.py`'s resume path restores
the checkpoint's optimizer LR — correct for a launcher RESTART (the KL controller should keep the rate it settled on)
and wrong for a FORK, which then inherits whatever the PARENT had annealed to. `--batch-size` and `--n-steps` are
inherited the same way and are inert; `--lr` is not: `main/train/callbacks.py` takes the controller's upper bound as
2 × `args.lr` when `--max-lr` is unset, and the restored rate and a `--fork-lr` pin are clamped to it. The run's
recorded `lr` is NOT restored, so a resume that does not type `--lr` bounds at 2 × the parser's 3e-4 (a run launched at
`--lr 6e-4` drops from a 1.2e-3 ceiling to 6e-4); a launcher restart re-types its own argv and keeps it.

**The quantity that predicts a fork's collateral is the DOSE, not the LR** (ledger M7, read on the now-deleted distillation fold):

```
updates_per_env_step = n_epochs * optimizer_steps_per_epoch / rollout_rows
optimizer_steps_per_epoch = ceil(ceil(rollout_rows / batch_size) / grad_accum_steps)
dose_rate            = lr * updates_per_env_step
```

When the rollout divides by `batch_size * grad_accum_steps` this is `n_epochs / (batch_size *
grad_accum_steps)`. When it does not, the learner flushes the short last group as one more
FULL-weight step (rescaled to its own micro count, i.e. normalised by its real rows), so the old
formula UNDER-counted it: 98,304 rows at 2,048 × 32 take 2 steps an epoch, not 1.5 — 4/3 of the
old dose (K10(c), fixed 2026-09-30 in `agents/training/dose.py`; every save records `rollout_rows`
and `optimizer_steps_per_epoch` in its `dose` block, and `main.dose` reads the rollout from that
block, else from `n_steps` × the `--n-envs` of `original_command`, and flags a row with neither).
The table below was computed with the old formula: it is exact only for rows whose rollout divides
evenly — re-read a row with `python -m main.dose` before quoting it across shapes.

`grad_accum_steps` is in the DENOMINATOR because K micro-batches are summed into ONE optimizer step
(see *Gradient accumulation* above), so two runs at the same `--lr` differ 8× in dose when one
accumulates 16 micro-batches and the other 2. Measured over the archive's own sidecars:

| run | eff. batch | epochs | lr median | dose_rate | vs v8 |
|---|---:|---:|---|---|---|
| `ai_v8_14_distill3_0725` | 32,768 | 7 | 1.004e-4 | **2.145e-8** | 1.00× |
| `ai_v9_59_R2ACTION_0827` (rev-2) | 4,096 | 10 | 5.814e-5 | 1.419e-7 | **6.62×** |
| `ai_v9_70_R3ACTION_0828` (rev-3) | 4,096 | 10 | 2.804e-5 | 6.845e-8 | 3.19× |
| `ai_v9_92_R5F00_0831` | 16,384 | 10 | 6.977e-5 | 4.258e-8 | 1.99× |

Three folds launched with the same `--lr` ran at three different rates, and nothing in any of them
said so — the controller's inherited state was a hidden confound in every fold comparison. Two
flags and one recorded block close that.

### `--fork-lr FLOAT` (resume-only) — and the fork-vs-restart rule

Sets the resumed model's **optimizer LR**, its **`model.lr_schedule`** and the **KL controller's
`_current_lr`** at load. All three, because each is a separate no-op risk: SB3 re-installs the
schedule's value at the top of every `train()` (so the optimizer alone would be overwritten on the
first update), and the controller's multiplicative ladder starts from wherever it thinks it is (so
seeding it from the checkpoint would walk straight back there). The pin is still clamped into
`[--min-lr, --max-lr]` — a bound the user set is a bound.

🚨 **It applies ONLY on a genuine FORK.** The launcher re-invokes the same argv every
`--restart-interval-hours` into the same run dir, so a flag that fires "on resume" fires every few
hours forever and would reset the adapted rate each time. `main/train/fork_lr.py` keys on WHERE the
resumed checkpoint lives — outside the run dir ⇒ FORK; `<run>/checkpoints/*.zip` or `<run>/*.zip`
(the legacy root layout) ⇒ RESTART. That is the predicate `run_io._resolve_fresh_model_dir` already
uses for its clobber guard and `launcher/checkpoint.resolve_fork_resume_model` uses to decide
whether a restart re-inits from the source; the launcher SWAPS `--model` to the fork's own
checkpoint once the fork has progress, so restart #2 of a fork reads RESTART for the same reason a
plain resume does. A nested run dir that is not `checkpoints/` is deliberately a FORK (`<run>/warmstart/…`
was the case: the consensus warm-start, deleted in P11, was an INIT built from foreign teachers, not this run's own progress). A fresh run is REFUSED (use `--lr`).

### `--fork-lr-freeze` — a constant, recordable step size

Disables the KL adaptation **and** the two-phase cosine (`frozen` on both callbacks, plus
`freeze_at`), so the LR stays at `--fork-lr` exactly. A fold experiment wants a constant dose; an
adapting LR makes it a per-rollout variable nothing records. Unlike the pin it is a **property of
the RUN** and DOES persist across every periodic restart — re-read from the pin recorded in
`metadata.json`, or from the argv a launcher restart reproduces verbatim.

### 🚨 `--allow-inherited-fork-lr` — A FORK INHERITS THE NUMBER, NOT THE FREEZE (`gen3_fork_lr_inherit_guard_v1`)

**A fork of a FROZEN run that names neither `--fork-lr` nor `--fork-lr-freeze` is a startup
`[ForkLR] FATAL` (`FATAL_CONFIG`, exit 3), refused BEFORE the run directory is created.**

Why it has to be a refusal rather than a warning. `--fork-lr-freeze` holds the KL controller at one
rate for a whole run precisely because that rate must not move. Fork that run and name nothing and
SB3 restores the parent's optimizer state: the frozen NUMBER arrives, the freeze does not, and a
live controller starts annealing away from it. The run's dose is then neither the parent's nor one
anybody chose, and — the part that actually breaks a measurement — it is **not stationary within
the run**, so `main.dose` can only report a median over a moving quantity.

That is the era-2 exploiter defect, verbatim (`7afa2b34`, 2026-09-20). `ai_v13_13/14/15` forked the
plateau parent's frozen **2.80e-05**, named no `--fork-lr`, and their controllers annealed to
**8.36e-05** — median **5.5e-05**, a dose of **8.392e-9 = 0.39×** the v8 reference against the
era-1 exploiters' **1.78×**. A **4.5× gap in the campaign's own step size**, discovered after the
GPU time was spent, on argvs `checkargs` and `--dry-run` had both passed. Across the archive
**3 of 162 recorded forks** fire this guard, and they are exactly those three.

**Where the evidence comes from, and why it cannot come from anywhere else.** 🚨 The optimisation
block is **NOT in `model_config.json`** — its 144 keys carry no `fork_lr`, `learning_rate`,
`batch_size`, `n_epochs` or `grad_accum_steps`, because that file is the weight-SHAPE record. So
the obvious shape of this guard (overlay the argv on the parent's recorded config and read the
resolved value) is impossible, and it is also why the rule is **not** a `combination_checks` entry:
that module is pure predicates over the namespace, and this one must read a file.
`main.train.fork_lr.frozen_parent_pin` reads the parent run's `metadata.json` in two recorded
places, in preference order, and the message says WHICH answered:

1. the **immutable `original_command`** — `--fork-lr-freeze` present ⇒ frozen, value from its
   `--fork-lr`. Operator intent, written once and preserved verbatim, and the only source that
   works on a run predating the `dose` block;
2. the **`dose` block**'s `lr_frozen` / `fork_lr` — what the run actually ran at. Used only to
   catch a freeze re-applied from a recorded pin on a restart, and **only when `lineage` also calls
   the run a FORK** — a fresh run cannot have inherited a pin, and without that clause the guard
   would refuse ordinary forks of ordinary runs.

**What it deliberately does NOT do.** It never fires on a same-run RESTART (`is_same_run_checkpoint`,
the one imported predicate — a guard that fired there would kill every restart of every
legitimately-inheriting run), never on a fresh run, and never on a parent that is not on this box:
an unreadable parent is reported as **UNKNOWN**, not treated as frozen. A guard that cannot see the
evidence must not pretend it did.

**Both surfaces read ONE function.** `main.checkargs` prints the verdict on every argv — `✓ this
fork names its own dose (…)`, `✓ the fork parent … did not run at a frozen LR`, or the full FATAL
text with `✗ WOULD FAIL AT LAUNCH`. Its closing `✓ this command still launches` is about the
PARSER and is explicitly de-conflicted in the block, the same separation the ARCH-SURFACE block
keeps: *it parses* and *it is the dose you meant* are independent checks.

**The override.** `--allow-inherited-fork-lr` states deliberately that this run inherits an
unfrozen rate; it prints a warning naming the value and telling you to read the realized dose with
`python -m main.dose` and state it wherever the number is reported. Pinned by
`src/main/train/fork_lr_inherit_guard_test.py` (19 tests; each of the five edited files fails at
least one on revert, and the call site's position before `os.makedirs` is read out of
`train_rl_agent.main`'s own AST so a reorder cannot leave orphan run dirs behind).

### The recorded `dose` block, and `python -m main.dose`

Every metadata write (and every checkpoint sidecar, through the one `_model_hparams` dict) carries
`dose`: `lr_now` · `lr_flag` (what `--lr` said, so a resume that did not train at it is VISIBLE) · `fork_lr` ·
`lr_frozen` · `batch_size` · `grad_accum_steps` · `effective_batch` · `n_epochs` ·
`updates_per_env_step` · `dose_rate_now` · `kl_controller` {target_kl, kl_factor, lr_factor,
min_lr, max_lr, phase} · `fork_lr_pin` when one was applied. **metadata.json ONLY** — never
`model_config.json`, which is the weight-shape record `check_compatible` reads (root CLAUDE.md's
provenance rule). Live: `train/dose_rate` + `train/effective_batch` every rollout, because a groomed
run keeps no sidecars and the rate alone is ambiguous (a falling `dose_rate` is the KL controller
annealing OR an operator having raised `--grad-accum-steps`, and only the second moves the batch).

**Under the advantage filter** (`--adv-filter-fraction` < 1, [`ppo_step.md`](ppo_step.md) "The advantage filter") a pass
steps on the KEPT rows only: `optimizer_steps_per_epoch` is counted on them, `updates_per_env_step` is
`n_epochs × steps / rollout rows`, and the block adds `adv_filter_fraction` and `trained_rows_per_update`.
`python -m main.dose` reads the fraction from the record and refuses to derive a filtered run's dose without its
rollout size (the unfiltered formula would overstate it by about 1 / fraction).

⚠️ **The `kl_controller` field is a PLAIN-DATA SNAPSHOT, never the callback.** `model.save()`
cloudpickles the model's `__dict__`, and an LR callback back-references the model and SB3's
`Logger`, which carries a `_contextvars.Context` and cannot be pickled — stashing the live object
breaks EVERY save in the run at the pre-train round-trip smoke (observed while building this, the
`_correction_buffer` hazard again). The snapshot is taken AFTER the pin so a freeze is captured.

`python -m main.dose <run>…` answers the same question for runs already on disk, from what they
already wrote down: median LR over the **checkpoint sidecars** (`source: sidecars`, preferred); with
the sidecars gone, the run's own **TensorBoard LR curve** (`source: tb` — `tb/` `train/learning_rate`,
one point per update, a fork's inherited parent prefix skipped; the median over every update, a
DIFFERENT statistic from the sidecar median — on the era-2 exploiters 5.81e-05 against the banked
5.50e-05); then `snapshot_history` (CAPPED at ~15 rows, 3 on the era-2 exploiters, so a median over a
smaller run than the one asked about); then the run-level `current_lr` as a single point. The shape
(batch, accumulation, epochs, rollout) comes from the checkpoint rows or, failing them, `metadata.json`
(`shape_source`), and a ratio against a `--reference` run (default `ai_v8_14_distill3_0725`) is
printed. A run whose shape MOVED mid-flight is flagged rather than averaged. A run whose LR CHANGED within it
(the production controller steps it down / 1.2 at run-specific steps) is flagged `LR ADAPTED: <changes>,
<levels>`, the `lr_last` column shows where it ended, and a note under the table says `lr_median` is not matched
across such runs: at 200M `rb_b1c_s5101` reads a median of 1.206e-4 and `rb_b1c_s5102` 1.447e-4 (last 1.005e-4),
two seeds of one recipe (2026-11-28, `--upto 200000000`). Compare `lr_last` or cut both with `--upto`; `dose_rate`
keeps its definition. Any reading that is not
the sidecar median says where its LR came from (`lr from tb (79 pts)`). Torch-free and model-free, so it
reads a run whose architecture drifted past current code.

🚨 **The pre-Rustboro SKELETON cleanup (2026-10-09, owner-approved) deleted every intermediate checkpoint
of every pre-`rb_` run, sidecars with them.** Their doses are now read from the TB curve; a figure
quoted from before then (ledger 2026-09-21: 8.392e-09 at lr_median 5.5e-05) was a sidecar-median reading
and is not reproducible — re-read with `python -m main.dose <run>` and say which `source`. A comparison
of two doses is only sound on ONE source: `main.best_response_gap` refuses a pair read from different
records, or from a capped / one-point one (`designs/training/exploiter_and_distillation.md`).

**Flag class: training-runtime.** Neither flag reaches the extractor, scales a loss or changes a
weight shape ⇒ no `ARCH_SIGNATURE` bump, not in `model_config.json`/`ModelVersion`, not in
`check_compatible`, and deliberately **not** in `agents/model/flag_registry.py` (whose scope is
extractor architecture toggles). They land in `metadata.json`'s `cli_args` like every train-loop
knob, and the launcher forwards them verbatim.

Tests: `src/main/fork_lr_test.py` (the discrimination rule incl. the warm-start case, the four
decisions, the freeze surviving a restart from the record AND from the argv, the three-site pin, the
clamp, the freeze holding across a KL excursion a control arm demonstrably moves on, and the three
config refusals), `src/agents/training/dose_test.py` (the arithmetic against v8's own recorded row,
the block, the pickle-safety of the snapshot), `src/main/dose_test.py` (source precedence — sidecars, then the TB curve, then the capped history —
step ordering, the shape-moved flag, the CLI, the TB reader's inherited-prefix and duplicate-step rules,
and that importing it pulls in no torch).

### `--adaptive-batch` — CLOSING the loop on the noise scale (`gen3_adaptive_batch_v1`)

Everything above is a **reading**. The NSR advisor printed *"raise `--grad-accum-steps` ~N×"* into
the Events panel and a human typed it on the next relaunch. `--adaptive-batch {off,total,policy}`
turns that into a controller — the second one this trainer runs, beside the KL-driven lr loop.
**OFF by default; an `off` run registers no callback at all and is byte-identical** (pinned by
`test_the_callback_cannot_change_the_ppo_update` + `test_the_flag_defaults_to_off_and_registers_no_callback`).

**THE RULE, in one paragraph.** Every rollout the controller reads the smoothed noise-scale ratio
of the chosen term and the number of EMA folds behind it. It does nothing until the EMA is warm
(20 folds — the NSR advisor's own warm-up, because a single-sample `B_simple` can SIGN-FLIP) and at
least `--adaptive-batch-every` rollouts (default 4) have passed since the last move. Then, if the
ratio has left `[target/band, target·band]` (defaults 1.0 / 2.0), K is **DOUBLED** when it is ABOVE
(noise-limited: each update is mostly sideways) and **HALVED** when BELOW (over-batched: buy update
steps instead of averaging), clamped into `[max(2, --adaptive-batch-min-accum), --adaptive-batch-max-accum]`.
An unreadable ratio, a cold EMA, a within-band reading or a clamp is a **named no-op**, reported
ONCE (a silently idle loop is indistinguishable from a broken one; a loop that says so every
rollout is noise).

**Why K and never `--batch-size`** — three independent reasons and all three matter: (1) SHAPE —
`--compile-trainer` keys graphs on shape against a `cache_size_limit` of 8, so a moving batch size
is the unbounded shape set `check_shape_stability` exists to refuse (R1 has ONE declared micro-batch row count), and dropping to eager is
invisible (~1.75×); moving K leaves every forward shape byte-identical. (2) MEMORY — the activation
peak is one micro-batch, so K is the one batch lever with no VRAM cost. (3) EXACTNESS — K
micro-batches summed **is** the gradient of a `batch_size·K` batch. `check_shape_stability` takes
the update size (`update_rows`) and `batch_size` and *not* K, which is the proof rather than the
claim (`test_shape_stability_does_not_depend_on_k`), and a source scan fails any assignment to
`batch_size` in the controller module.

**🚨 THE FLOOR IS 2, NOT `--adaptive-batch-min-accum`.** The noise-scale estimator needs gradient
norms at TWO batch sizes and gets the second from the accumulation group, so at K=1 it emits
nothing — a loop allowed to reach K=1 would blind the signal it steers by and could never climb
back out. The requested floor is raised to 2 and the raise is ANNOUNCED at startup.

**`policy` is the mode to use.** It steers by `train/noise_scale_ratio_policy`; `total` steers by
the legacy scalar. The section above is the whole argument: the total is ~100% the value term plus
a dozen dense supervised aux heads and reads "over-batched" on runs whose policy term reads
"noise-limited", so sizing on the total shrinks the batch the policy gradient needed. `policy`
REQUIRES the per-term probe, and `$GEN3AI_NOISE_SCALE_PER_TERM=0` alongside it is a
`parser.error` rather than a loop that silently never reads anything.

**⚠️ WHY THE STEP IS 2× AND THE BAND MUST BE ≥ √2 — measured, and it corrected the design.** K is
the ratio's denominator, so a move changes the reading INSTANTLY and exactly: doubling K halves the
ratio. A correction therefore crosses to the *other* side of the band only when `target·band < ratio`
and `ratio/2 < target/band` can both hold, i.e. iff **`band² < 2`**. The first draft of this
documented the boundary as 2.0; running the test found `band=1.5` settling cleanly and the algebra
put the real boundary at **√2 ≈ 1.4142** — pinned by a parametrized test straddling it (1.30 and
1.41 chatter forever; 1.50 and 2.0 settle). The overshoot window `(target·band, 2·target/band)` is
only 0.6% wide at 1.41, so the test starts *just* outside the band on purpose: a start further out
takes several one-directional moves and lands in band, which is progress, not chatter, and would
have passed for the wrong reason. Default 2.0 sits comfortably above; a narrower band is for a
smoke that WANTS movement in a handful of rollouts.

**THE TWO-CONTROLLER INTERACTION — read this before tuning either.** The KL lr controller and this
one are COUPLED through the update: at a fixed `target_kl`, a larger K means each optimizer step
consumes more data, so per-step KL falls, so the lr controller RAISES lr. **That is intended** —
the batch loop fixes an update's signal-to-NOISE, the lr loop fixes its STEP SIZE — but it means
the effective **dose is a product of two controllers**, and the scalar to watch is `train/dose_rate`,
never either loop's own series. Two controllers chasing each other on one timescale is the classic
oscillation, and they are separated by their SIGNALS rather than merely their cadences: the lr loop
reads a KL EMA at `α=0.20` (half-life ~3 rollouts) and this one reads the noise-scale EMA at decay
`0.99` (a several-hundred-call window) — ~30–100× slower-moving by construction. `--adaptive-batch-every`
(4) is the second-order guard on top of that, and the lr loop's own 7-rollout post-move cooldown
means the fast loop has re-settled before the slow one looks again.

**PERSISTENCE is free and deliberately so.** `_model_hparams` already writes `grad_accum_steps`
into every checkpoint sidecar, straight off the model attribute the callback owns — so a moved K is
persisted by the EXISTING checkpointer with **no new key and no edit to the checkpoint path** (every other
save `latest.txt` may name, `final_model.zip` included, runs the same writer, `run_io.checkpoint_sidecars`;
`checkpoint_writes.md`).
`build_callbacks` reads it back through `main.train.resume_sidecar` (the sidecar beside the zip `--model`
loads, the same one `handoff_lr` rides in; a zip whose sidecar cannot supply K REFUSES, `FATAL_CONFIG`, never the
typed K) and hands it to the callback as `resume_accum`, which installs it in
`_on_training_start` — i.e. AFTER `model_build` applied the CLI `--grad-accum-steps`, so the
controller's own history wins over the launch argv. A restart that TIGHTENS `--adaptive-batch-max-accum`
re-clamps rather than reinstating the old K. **The noise-scale EMA itself is process-local and does
NOT persist**, so after a restart the loop re-warms (20 folds) before it may move again — the right
behaviour, not a gap: a cold EMA is not a reading.

**The three series to read**: `train/grad_accum_steps` (K in force for the `train()` that follows),
`train/effective_batch` (`batch_size·K`), `train/adaptive_batch_ratio_used` (the exact number each
decision was made on). Every move also emits one Events line naming the ratio, the direction, the
old and new effective batch, and that the dose moved. 🚨 **`train/effective_batch` (and `train/dose_rate`) are the DOSE
LOG's, not this callback's** (`gen3_metric_producer_guard_v1`): `build_callbacks` registers `DoseLogCallback` AFTER
`AdaptiveBatchCallback`, so the one record of both keys reads the K this rollout's decision left for the `train()` that
follows. (Before 2026-10-15 both callbacks recorded `train/effective_batch` and the dose log, registered first, computed
`train/dose_rate` from the OLD K — a run with `--adaptive-batch` read a dose rate one decision stale.)

**⚠️ Like the two `--compile-*` flags, it is NOT inherited on a flagless resume** — a bare
`--model … --steps …` gets `off`. The launcher forwards its own recorded argv verbatim, so a
launcher-managed run keeps it across every periodic and crash restart; a hand-typed resume must
re-type it.

**SMOKE (2026-09-01, CPU `--debug --steps 34000 --n-steps 1024 --batch-size 128 --grad-accum-steps 2
--adaptive-batch policy --adaptive-batch-every 1 --adaptive-batch-band 1.5`).** Read back from
`tb/`: `train/grad_accum_steps` held at **2 for the first 20 rollouts** (the warm-up refusing to
act — and `noise_scale_ratio_policy` read 0.09–0.99 through that window, so the guard is what kept
a cold EMA from driving K DOWN), then **2 → 4 → 8 → 16 → 32** on readings of **432 → 24.1 → 6.76 →
3.38**, every one above the band's 1.5, before parking at the `max_accum` clamp with the
report-once line. Do not read those magnitudes as a production answer — a 128-row micro-batch on a
toy is not the production shape — read them as the loop tracking the series it is supposed to.

Tests: `adaptive_batch_callback_test.py` — the pure controller (planted ratio sequences → K
trajectory, the walked-feedback hysteresis, the √2 boundary, cadence, both clamps, the floor,
every unreadable-ratio form, constructor validation); the read seam returning exactly the recorded
value under the same emit gate; the callback mutating `grad_accum_steps` and nothing else
(behavioural + source scan + the `check_shape_stability` signature); report-once; the sidecar
round-trip through real `record_checkpoint`/`read_checkpoint_metadata`; and the byte-identity gate
(two identically-seeded fresh models, one with the callback attached and not moving K).

## From the training leaf (moved 2026-10-10)

> These sections headed `src/agents/training/CLAUDE.md` until its 2026-10-10 cleanup; moved here as they
> stood (minus statements verified FALSE). Where an earlier section of this doc says the same in more
> detail, both are current; fix both in the same pass.

### The recipe surface — `--arch production`'s TRAINING-RECIPE half (`main.train.recipe_surface`, K10(a))

The production TRAINING RECIPE is mirrored in `designs/production_config.json`'s `recipe` block:
- **`recipe.fresh`** is N0's MEASURED fresh recipe (`models/ai_v14_01_base`): every training knob it
  launched with — the rollout/update shape, `n_epochs` 10, `lr` 3e-4 with the KL controller as it ran
  (`max_lr` unset, no cosine, and `kl_controller`'s `target_kl` / `kl_factor` / `lr_factor`, which
  are constructor constants pinned against the callbacks), clip, entropy, self-play, `vf_coef` and every supervision dose. A key that is also a
  recorded top-level mirror field must EQUAL it.
- 🧮 **`recipe.fresh.trunk_precision` = `bf16`** (ADOPTED 2026-10-14; the bf16 strength A/B PASSED): the one fresh row that is
  not N0's. A tri-state flag (`--trunk-precision`, default `None`), so an UNTYPED value resolves to `fp32` and a fresh argv
  without `--arch production` must TYPE it (or be refused as untyped drift); `--trunk-precision fp32` is the explicit
  opt-out. `recipe.fork` has NO row for it: a fork (and a same-run restart) INHERITS the parent's recorded precision, and
  the fork report shows `trunk_precision 'fp32' (inherited)  production: 'bf16'` as INFO. The report prints the resolved
  value on a `trunk` line on every surface.
- **`recipe.fork`** is what a generalist fork changes: E5 (`n_epochs` 5 at a FROZEN `fork_lr`
  5.6e-5). Never applied by `--arch` (`--fork-lr` is refused on a fresh run); a fork's argv is
  compared with it as INFO. 🚨 5 epochs at a FRESH LR was never measured — never pair them.
- `baselines.production_config()` STRIPS the block (every arch consumer sees config fields only);
  `baselines.production_recipe_block()` reads it; `compare_production` exempts it; `--sync-config`
  carries it over.
- **`--arch production`** writes every `recipe.fresh` knob the argv did not TYPE, as if typed (after
  the ARCH surface, before `resolve_critic_mode`, which now implies only `--win-prob-mode shaping`). "Typed" is recorded by the parser
  (`_recipe_typed`). `recipe_source` lands in `metadata.json`'s `cli_args`.
- 🚨 **`gamma` is not a recipe row or a flag** — `--gamma` is DELETED (P11b batch (c)); the discount is `WINPROB_GAMMA` = 1.0, a constant of the namespace (`critic_mode.critic_gamma` is deleted), and `recipe.fresh` holds no gamma.
- **Refusal.** `checkargs`, `--dry-run` and the launcher REFUSE a FRESH argv that differs on an
  UNTYPED knob; a TYPED difference is the arm's lever (INFO); `--allow-nonproduction-recipe`
  consents.
- 🧪 **`--debug` is safe by construction** (`src/main/train/debug_shape.py`, 2026-10-07): a FRESH
  `--debug` run (ONE CPU env) whose untyped update is above 4,096 rows — `--arch production`'s
  98,304 — takes `--rollout-target-samples` 2,304 (rounded up to lcm(batch, n_envs)), `--batch-size`
  384 and `--n-epochs` 1, each only if UNTYPED, printed as `[DEBUG SHAPE]`; the recipe surface
  reports them as source `debug`, never as silent drift. A resume is untouched.
- 🚨 **EVERY `--model` LAUNCH inherits its RECIPE from the record** (a same-run restart — which strips `--arch` —, a
  FORK, a fork's own resume; until 2026-10-14 only a same-run restart of an `--arch production` run, so a fork and
  a manual resume of one trained the PARSER's recipe: `--n-envs` 32, `--self-play` False, `--grad-accum-steps` 1,
  `--ent-coef` 0.02, `--clip-range-vf` 0.5 — the fork-recipe GIGO, audit
  `designs/research_state/measurements/fork_recipe_audit_2026-10-14/`). `inherit_recorded_recipe` resolves each
  untyped knob by exactly one route (`restart_route`) from the run that WROTE the checkpoint (the run itself, or the
  fork's PARENT), announced as `[Recipe] … from <source>`, and the launcher passes the `cli_args` rows to the child
  TYPED (`materialize_recorded_recipe`) so a child pinned to a pre-fix commit trains the same recipe:
  - `--lr` / `--batch-size` / `--n-steps` are never re-applied (SB3 restores them, and a checkpoint's own gamma);
    `--lr` still sets the KL controller's ceiling (*THE DOSE* above);
  - a recorded tri-state field (critic, doses incl. `opp_intent_coef`, `policy_gae_lambda`) is `_resolve`'s to inherit;
  - a recorded value-checked field (`vf_coef`; the reward fields `terminal_indicator` / `victory_value` / `draw_penalty` are no recipe rows now) comes from the checkpoint's `model_config.json`;
  - a knob recorded nowhere else comes from the source run's `metadata.json:cli_args` (T2's serving sizes —
    `trainee_slots` / `t2_buckets` / `t2_lanes` — are derived at startup when unrecorded).

  A value MISSING from its route REFUSES by name (`RecipeRecordError` → `FATAL_CONFIG`, after the combination
  sweep; `checkargs` and `--dry-run` report it) — never a parser or registry default. A `model_config.json` miss names
  the FILE and the KEY it looked for, and the recorded value when the file has one (`recipe_surface.model_config_miss`).
  A `--model` that names NO checkpoint is refused before any of this as "checkpoint file not found"
  (`checkpoint_state.require_checkpoint`, `FATAL_CONFIG`; 2026-10-25: a zip removed by retention used to read as a
  missing `--vf-coef`), and the config is read through ONE resolver (`shaped_reward.saved_config_path`). `recipe.fork` (E5) is never
  applied: a fork's recipe is its argv plus its parent's record, compared with `recipe.fork` as INFO. The restart also KEEPS the
  provenance tags the stripped `--arch` would have stamped — `recipe_source` from `cli_args`, and (any
  same-run restart, `arch_surface.inherit_arch_source_on_restart`) `arch_source` from the
  checkpoint's `model_config.json` — which the first restart used to null. It sits ON TOP of the general
  rule (`68850f27`: a restart inherits the surface from `model_config.json`, `opp_intent_coef`
  recorded from config v125, a pre-v125 dose migrated from `cli_args` or refused) and covers only
  what that cannot supply.
- **The "production" argv IS a launch:** `main.train.production_args.production_args()` (re-homed from the deleted cutover harness)
  runs `resolve_config` on a fresh `--arch production` argv (the trainer's own resolver), so the
  recipe arrives with the arch; `production_args_test.py` holds it to a real fresh launch on every
  mirror key, the recipe included (it used to `hasattr`-copy the top-level keys and skip `recipe`).
- Values, sources, what was left out: `designs/endstate/design_learner_recipe.md` §3.22;
  `src/recipe_doc_gate_test.py` holds the doc and the block together.

### Step size, batch size and THE DOSE (`--grad-accum-steps` · `--fork-lr` · `--adaptive-batch`)

**`--grad-accum-steps K`** runs K `batch_size` micro-batches per optimizer step, so the accumulated
gradient is the **exact** gradient of a `batch_size·K` batch at one micro-batch's activation peak;
`K=1` is byte-identical to upstream. It is also what makes the McCandlish **gradient noise scale**
free (`train/noise_scale_ratio` ≫1 ⇒ noise-limited, ≪1 ⇒ over-batched).

🚨 **`train/noise_scale` is measured on the TOTAL gradient, and on this tree the total gradient is
mostly not PPO.** A dozen dense supervised auxiliaries have agreeing per-example gradients, which
DEFLATES `B_simple` — the live runs read the total at 0.001–0.05 ("over-batched 16–1000×") on runs
whose **`train/noise_scale_ratio_policy`** read noise-limited. **Read the policy term; never size a
batch on the total.** `--adaptive-batch policy` closes that loop, moving K only — never
`--batch-size`, which would be the unbounded shape set `--compile-trainer` refuses.

🚨 **On a resume the checkpoint's LR, `--batch-size` and `--n-steps` train, not the argv's** (`--lr` sets only the KL
controller's ceiling, *THE DOSE* above), so a FORK inherits whatever the parent's KL controller had annealed to. **`--fork-lr`
pins it** and fires ONLY on a genuine fork (a checkpoint outside the run dir); `--fork-lr-freeze`
makes it constant and persists across every restart. 🚨 **The quantity that predicts a fold's
collateral is the DOSE**, `lr × n_epochs × optimizer steps per epoch / rollout rows` (=
`lr × n_epochs / (batch_size × grad_accum_steps)` when the rollout divides evenly; the learner's short
last accumulation group is a FULL-weight step, so 98,304 rows at 2,048 × 32 take 2 steps an epoch, not
1.5 — K10(c), `agents/training/dose.py`) — three folds launched
at the same `--lr` ran at 1.00× / 6.62× / 3.19× v8's rate and nothing in any of them said so. Read
it with `python -m main.dose <run>` or the live `train/dose_rate`. 🚨 **A dose reading names its LR RECORD** (`source`):
the median over the checkpoint sidecars, else over the run's own TB `train/learning_rate` curve (every pre-`rb_` run, since
the 2026-10-09 skeleton cleanup deleted their sidecars — a different statistic, ~6 % apart on the era-2 exploiters), else a
capped `snapshot_history`; `main.best_response_gap` refuses to compare doses read from different records.
🚨 **A FORK INHERITS THE PARENT'S LR BUT NOT ITS FREEZE**, so forking a `--fork-lr-freeze` run
without naming a `--fork-lr` of your own is a startup `[ForkLR] FATAL`
(`gen3_fork_lr_inherit_guard_v1`; `--allow-inherited-fork-lr` is the deliberate opt-in). The three
era-2 exploiters did exactly that — the parent's frozen 2.80e-05 annealed to 8.36e-05, median
5.5e-05, **0.39× v8 against era-1's 1.78×**. The evidence is the PARENT's `metadata.json` (its
`original_command`, else its `dose` block): the optimisation block is **not in
`model_config.json`**, which is why this is not a `combination_checks` rule. ⚠️ **The dose is a product of TWO
controllers** (KL-lr and adaptive-batch), so watch `train/dose_rate`, never either loop's own series.
**Full detail — in [`designs/training/step_size_and_batch.md`](step_size_and_batch.md).**
