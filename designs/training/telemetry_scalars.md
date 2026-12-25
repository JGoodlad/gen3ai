# Training — telemetry scalars

Moved verbatim out of `src/agents/training/CLAUDE.md` on **2026-09-07**, when that leaf was
split by topic (it was 8,219 lines / 676 KB, loaded in full for any session touching the
training package). Each section below is unchanged, including its dated measurements.

**This file is the owner of the detail**; the training leaf keeps one-line rules and points here. The census detail, the gradient-balance
probe and the per-edge/per-cell liveness families were added in the **2026-09-08** second pass.

---

> **Note:** the census's *currency table*, its `gen3_tb_relevance_v1` headline and the 28-tag
> WIN-PROB dashboard live in this file (the training leaf held them until the 2026-10-19 sweep);
> `tb_relevance_test.py::test_the_census_table_carries_an_era_column` pins both anchors HERE. The
> file also holds the site/tag counts, the group table, the NOISE/REDUNDANT/CONDITIONAL
> classification, the five per-group tag tables, the capacity telemetry, the gradient-balance
> probe, the `signal/` group and the scaffolding gauge.

## Live capacity telemetry (`--capacity-telemetry`, `capacity_telemetry.py`)

**Three continuous saturation early-warnings that ride the train loop.** They exist because every
previous answer to *"is the network out of capacity?"* here has been an expensive one-shot probe —
a rank sweep, an ablation, an offline battery — each returning a NUMBER at a MOMENT. Saturation is
not a moment; it is a trend, and a trend measured twice is a line through two points. Everything
here is cheap enough to run on every `train()`, so the reading that matters (the SHAPE of the curve
over tens of millions of steps) exists at all.

**Read every one of these as a TREND. None has a meaningful absolute value.**

| scalar | what it answers | alarm shape |
|---|---|---|
| `capacity/canary_loss` | how well a small detached head fits K=4 synthetic obs targets (EMA) | rising |
| `capacity/canary_recovery` | post-reset ÷ pre-reset loss of the target that was last re-seeded | **degrading from reset to reset, at a MATCHED `canary_age`** |
| `capacity/canary_age` | env steps since the last reset | — (the x-axis `recovery` must be read against) |
| `capacity/canary_loss_reset` · `canary_resets` · `canary_steps` | the reset target's own EMA · reset count · updates this `train()` | `canary_steps` = **0** with the flag ON ⇒ the probe is measuring nothing |
| `capacity/halfbatch_cosine` | do two halves of one minibatch agree on the shared trunk? | falling to 0 / **negative** |
| `capacity/halfbatch_grad_norm_ratio` | are the two halves' gradients comparable in size? | ≪1 ⇒ one half dominates; read it before believing a low cosine |
| `capacity/feature_velocity` · `_cos` · `_rel` | how far a FROZEN 256-row probe batch's `value_pooled` moved since the last measurement | falling **while `train/grad_norm` holds** ⇒ weights move, functions do not |

### 1. The plasticity canary — the centerpiece, and the only SUPPLY-side probe

A small head (`LayerNorm → Linear → ReLU → Linear`, K outputs) regresses the trunk's **detached**
`value_pooled` onto K=4 synthetic targets that are pure functions of the observation. Every
`--canary-reset-steps` env steps (default 1,000,000) **ONE target is re-seeded, round-robin** — and
that reset is the whole instrument. Re-fitting a *brand-new* random function of the obs, from the
same representation, with the **same head weights** (they are deliberately NOT re-initialised),
measures how much usable structure the representation still SUPPLIES. A trunk that has collapsed
onto the policy's current answers re-fits slower and plateaus higher.

**THE TARGET FAMILY — quoted here because a deferred OFFLINE probe must use the SAME one or the two
instruments do not cross-validate.** `capacity_telemetry_test.py` pins the arithmetic literally:

```
seed(k, e) = 20260823 + k + 1_000_000 * e         # k = target index, e = its reseed count
P[:, k]    = torch.randn(obs_dim, generator=torch.Generator("cpu").manual_seed(seed(k, e)))
target_k   = tanh( obs @ P[:, k] / sqrt(obs_dim) )
```

The generator is **CPU-seeded always**, so the same `(k, e)` gives the same column on any device and
in any process. `tanh` bounds the target into (-1, 1) so `canary_recovery` is a ratio of two
comparable scales; an unbounded target would make the two sides of that ratio incomparable.

⚠️ **It measures the REPRESENTATION's richness, not the policy's headroom, and those are different
claims.** A rising `canary_loss` says the trunk carries less recoverable obs structure than it did.
It does not say the policy would be stronger if it carried more. Treat it as a signal that
something is narrowing, then go find out what — the same discipline `dV`-ablation results get here.

**The gradient CANNOT reach the trunk, and that is structural rather than careful.** The head is
owned by the **PPO object**, not the extractor — no `state_dict` key, no policy-optimizer position
(the ai_v6_13 "128 vs 5" class is unreachable) — it trains through its own Adam over its own
parameters, and `PlasticityCanary.step` detaches its input unconditionally. Three assertions on a
real `MaskablePPO` measure that on the actual parameter update and on `.grad`, with a LIVE graph
handed to it on purpose.

### 2. Half-batch trunk-gradient cosine — INTERFERENCE

Every `--capacity-cosine-every` minibatches (default 50), the current minibatch is split in half,
each half's gradient on the **shared trunk** is taken, and the cosine between them is logged. Two
halves of one on-policy batch are i.i.d. draws from the same distribution, so a healthy batch has
them broadly agreeing; a cosine trending to zero or negative means the batch is increasingly
fighting itself — capacity going into trading one part of the state space against another instead
of improving on both.

* **TRUNK is `grad_balance.shared_trunk_parameters`** — the existing allow-list (`embeddings`,
  `pokemon_encoder`, `team_transformer`, `assembler`), reused rather than re-defined so this cosine
  and the `grad/*_share` family are talking about the same weights.
* **The surrogate is the PLAIN PPO objective** (clipped policy loss + `vf_coef`·MSE), not the run's
  full fold. The question is whether the two halves agree about the RL objective; folding in a dozen
  auxiliaries would make the answer a statement about the auxiliaries instead. (PopArt and
  tail-weighting, skipped here for being monotone rescalings, are deleted.)
* **Advantages are sliced from the caller's already-normalized tensor.** Re-normalizing each half
  against its own mean/std would inject a difference the batch does not have and bias the cosine down.
* **Orientation, not a threshold**: on a fresh `--debug` run at ~6k steps the cosine reads **0.99**
  with `halfbatch_grad_norm_ratio` 0.86 (measured 2026-08-23) — an untrained policy's two halves
  agree almost perfectly, which is what "healthy" looks like at the start. There is no calibrated
  alarm LEVEL and this is not one; what a saturating run is expected to show is that number
  *descending* over tens of millions of steps.
* **It corrupts nothing**: `th.autograd.grad`, never `backward()`, so `.grad` is never written and
  an in-flight grad-accumulation group survives bit-for-bit. That is a test, not a comment — the
  gate populates a real accumulated gradient and real Adam state first, because an all-`None`
  `.grad` would hide exactly the failure worth catching.

### 3. Feature velocity — do the functions still move?

One **fixed** probe batch of 256 obs rows, captured from the first rollout after launch and never
changed, is forwarded every `--capacity-velocity-every` `train()` calls (default 50) under
`no_grad`; the mean L2 displacement of `value_pooled` since the previous measurement is logged.
Read it **beside `train/grad_norm`**: weights moving while functions do not is the fingerprint of a
network burning gradient on a representation that has stopped changing. `feature_velocity_rel`
divides by the representation's own norm, because a falling raw velocity can also mean the features
merely shrank. The forward is the EAGER `type(fe).forward` with an observation-key-only dict, for
the same reason any off-path forward uses it (the compile flags patch the BOUND `fe.forward`, and a
second obs shape through the compiled entry point would add a graph for a diagnostic).

### Where it sits in `train()`, and the flag's class

**It is NOT a fold step.** All three probes run at the END of the minibatch body — after the loss
fold, after `loss.backward()`, after the optimizer step — so nothing they do can reach `loss` or
`.grad`, and the placement is the proof. The one thing taken from inside the fold is a SNAPSHOT of
this minibatch's `value_pooled`, grabbed right after `evaluate_actions` for the same reason steps
2-4 of the fold sit where they do: a fold step that runs its own forward would
REPLACE the stash. A stale or missing snapshot is a **skip** (row-count checked), counted in
`capacity/canary_steps` rather than silently mis-pairing features with observations.

The flag is the **`training_coef` class** (a TRAINING-only recorded field): an argparse entry
defaulting to `None`, a `_resolve` line, and a recorded `ModelVersion` field (config **v101**,
`gen3_capacity_telemetry_v1`) — never in `check_compatible`. It is NOT `structural` (no module in
the policy tree, no `state_dict` key, forward bit-identical), NOT `resume_immutable` (changing it
mid-run changes nothing about training, so there is nothing to protect), and NOT `runtime` — a
runtime knob's value is unrecoverable after the fact, and a DIAGNOSTIC whose provenance is
unrecoverable is a number nobody can interpret later. It is not a `flag_registry` row either: that
registry declares **extractor** toggles, and nothing here reaches the extractor.

**OFF is byte- AND cost-identical**: no head, no optimizer, no projection matrix, no probe batch,
no extra forward or backward — one boolean per minibatch. Gated both ways (an OFF run's update
equals a no-telemetry run's; an ON run's update equals the OFF run's, exactly).

**Overhead, measured** (2026-08-23, CPU, real 2,047,958-param policy over the live 2501-dim obs, 80
minibatches per `train()` = the production ratio, 10 reps/arm INTERLEAVED, `OMP_NUM_THREADS=4`, quiet
box). Two independent clean runs:

| run | OFF median | ON median | overhead (median / minima) |
|---|---|---|---|
| 1 | 5797.2 ms | 5943.4 ms | **+2.52% / +2.42%** |
| 2 | 5800.6 ms | 5938.6 ms | **+2.38% / +2.32%** |

Inside the <3% budget, with the two arms' 10-sample ranges **disjoint** in both runs. That figure is
a CONSERVATIVE bound for production: it runs the BASELINE extractor chain (no damage op, no belief
heads), whose forward is far cheaper than the production one, and a cheaper denominator makes the
probes' share LARGER — smaller again on CUDA under `--compile-trainer`, where the canary's tiny eager
MLP is noise against a compiled forward+backward. Reproduce:
`src/agents/training/capacity_overhead_benchmark.py`.

⚠️ **A third run, taken while the 4-worker test suite shared the box, read +4.28%** — and its OFF
arm alone spread 5840→6618 ms (13%) where a clean arm spreads 1.7%. `warn_if_contended` did NOT
fire (the one-minute load average lags a job that just started). The interleaving saves the SIGN of
the effect under contention but not its size, so: read the within-arm spread before believing the
delta, and take the number on a quiet box.

🚨 **THE CANARY'S STATE IS NOT CHECKPOINTED, and this is the honest limitation.** `_capacity_state`
is in `_excluded_save_params`, so the head, its Adam state, the projection matrix and the frozen
probe batch are all re-created on every resume — and the launcher restarts every 3 hours. The
canary's loss therefore JUMPS at each restart and `canary_recovery` restarts its curve. The trade
was taken deliberately (persisting a diagnostic's optimizer into every checkpoint is worse), and the
usable reading is **compare recoveries WITHIN a restart window**: at production throughput a 3-hour
window is ~16M env steps, so a 1M-step reset interval still fires ~16 times inside one. The startup
banner says so out loud, because a silent ON here is a misreading waiting to happen.
## The `signal/` group — advantage density × outcome entropy (`gen3_signal_rate_metrics_v1`)

**How much action-attributable learning signal is PPO actually receiving?** Two always-on, flagless
scalar families answer it live. Pure observability: no gradient path, no extra battle, no env call —
a handful of numpy means per rollout.

**THE PAIR IS THE INSTRUMENT. Neither number is readable alone.**

| scalar | recorded by | is |
|---|---|---|
| `signal/adv_raw_std` | `instrumented_ppo/ppo.py::train()` | population std of the rollout's RAW GAE advantages |
| `signal/adv_raw_abs_mean` | same | `E|Â|` — the outlier-robust companion to std |
| `signal/adv_kurtosis` | same | EXCESS kurtosis (Fisher; normal = 0), **scale-free** |
| `signal/outcome_entropy` | `signal_callback.py::SignalMetricsCallback` | `p(1−p)` over a rolling 200-episode window, POOLED |
| `signal/outcome_entropy_{bots,pool,stable,target}` | same | the same, split by `agents.training.opponent_classes.OPP_CLASS_*` |
| `signal/outcome_win_rate`, `signal/outcome_n[_<kind>]` | same | the window's `p` and its depth — so a thin split is visible as thin |

### Why the pair — the MIRROR PARADOX

Outcome entropy is **maximal (0.25) against a near-twin**, which is exactly the regime where a
single action's effect on the outcome is *smallest* and the games are closest to coin flips. So a
high `outcome_entropy` is **not** "lots of signal" — it is "lots of outcome VARIANCE", which only
becomes signal to the extent the critic localizes it onto actions. That localization is what
`adv_raw_std` / `adv_kurtosis` measure. Read the 2×2:

| outcome entropy | advantage density | reading |
|---|---|---|
| high | high | decisive moments exist and the critic finds them — healthy |
| high | **LOW** | coin-flip games nothing can be attributed to — the mirror paradox, or a stale critic |
| **LOW** | high | a lopsided matchup, but its few live decisions are sharp — a curriculum problem |
| low | low | the opponent is a wall or a pushover — no gradient to be had |

`adv_kurtosis` is the third axis and it is the one that distinguishes *shape* from *scale*: exploit
signal is sparse — a few decisive turns inside a long stretch of forced or irrelevant ones — so a
healthy rollout is HEAVY-TAILED (positive). Near 0 or negative means the advantage mass is smeared
evenly across decisions, i.e. nothing is being localized even though the std may look fine.

### ⚠️ UNITS — within a run freely, across runs only cautiously

The advantages ride the run's own returns (raw `[0,1]` probability returns under the win-prob critic (the only critic);
PopArt, which once normalized them, is deleted). `adv_raw_std` / `adv_raw_abs_mean` are therefore in *this run's
own return units*, not a fixed scale: their TREND is meaningful, their absolute level is not
portable. Across two runs with different reward composition, critic or `gamma`/`gae_lambda`,
only **`adv_kurtosis`** — scale-free by construction — compares directly.

### ⚠️ This is a TRIPWIRE, not the attributable-share measurement

`signal/` tells you *when* to go and measure; it does not do the measurement. The gold standard for
how much of an outcome was actually action-reducible remains the **offline counterfactual
decomposition** — `python -m main.prober.query falsify-scan` (the luck / unattributed /
proven-`policy_reducible` crater bracket) and, until P6 slice 6d-1 deleted it, `cf_audit.py`. Those re-roll the real dice and sweep
alternative actions; `signal/` only reports the critic's own opinion of its rollout.

### Where each half is measured, and why there

**Advantage density is read ONCE per `train()`, off `self.rollout_buffer.advantages`, BEFORE the
epoch loop** — because that is the last point at which the raw GAE advantages still exist. The
minibatch loop applies `normalize_advantage`, which forces std→1 per minibatch and so *destroys the
quantity being measured*. Under X14's `--overlap-collect` the buffer advantage stays RAW too: the decoupled update's
importance weight is stored beside it and applied per micro-batch (`designs/training/rust_collector.md` "Overlap (X14)"). Composes with `--grad-accum-steps` for free (the read is per-rollout, not
per-optimizer-step) and is untouched by `--compile-trainer` (it is numpy over the buffer, outside
any traced graph). Degenerate rollouts are NaN-safe: an empty buffer publishes nothing, a constant
rollout reports a real std/abs-mean with `adv_kurtosis` **NaN** — TensorBoard drops NaN, so the
curve gaps rather than reporting a fabricated 0.0 that would read as "evenly smeared".

**Outcome entropy rides the info dicts the loop already sees.** The Rust collector (`rust_rollout/collector.py`) publishes, per finished episode,
`info["win_outcome"]` (which the win-prob head already used) and `info["opponent_class"]`
— the keys the deleted Python `MaskableAgentWrapper.step` used to publish. `SignalMetricsCallback` pushes each `done`
into rolling per-kind deques in `_on_step` and records in `_on_rollout_end`.

The callback reads `infos`/`dones` from the callback locals (the deleted async collector's `wave_infos`/`wave_dones` form went with it, U3). Outcome entropy is a per-episode aggregate with no buffer-row alignment. The advantage half reads the buffer the collector filled. Works under `--debug` — the callback is in
`build_callbacks`' unconditional base list.

**Which opponent splits are REAL.** The wrapper's four `OPP_CLASS_*` values are the whole of what
survives the env-worker boundary — only the integer crosses the pipe. So `bots` / `pool` / `stable`
/ `target` are real, and finer identity is **not**: which *heuristic* bot (the class collapses
random and every heuristic into one), and which *pool snapshot* (its provenance — the step it was
frozen at — is held by `SnapshotPool` in the parent and never reaches the wrapper). `_rung` is the
one finer split that exists, and it exists only because the ladder callback keeps its own per-rung
window in the parent process.

State is process-local and NOT checkpointed — a launcher restart re-warms the windows in a few
hundred episodes, the same contract the noise-scale EMAs take.

Tests: `signal_metrics_test.py` — hand-computed moments, an independently-written closed form, the
sparse-vs-spread kurtosis discrimination at MATCHED std, scale-freeness, every degenerate input,
the rolling-window eviction, the kind routing, the rollout locals, the
`OPP_CLASS_SUFFIX` ↔ opp-class-constant pin, and the byte-identity of `train()` with the read
monkeypatched out.
## The SCAFFOLDING GAUGE — OFFLINE ONLY (`python -m main.scaffolding_gauge`); the in-training `train/scaffolding_{gauge,rho,n}` was RETIRED (P11d)

🚨 **THE IN-TRAINING SCALAR IS GONE, AND THE OFFLINE CLI READS OLD SHAPED RUNS.** The gauge measured the
divergence between TWO readouts — the shaped critic V and the win-prob head. Under the win-prob critic (the only
critic) there is one: V IS `sigmoid(win_prob_logit)`, so the gauge compared a head with itself and its rank
correlation is 1 by construction. `gen3_tb_relevance_v1` gated that tautology on a rank-vector identity test
(`scaffolding._same_ordering`), but the test compared float32 ranks of V — which the sigmoid saturates into TIES
while the logits stay distinct — so it failed to fire and the three tags were published once per smoke (rho 1.0,
gauge 0.0, n 2,048). The flag census (P11d, the orchestrator's call after P10-F2 finding 2) retired the scalar
rather than patching the guard: `scaffolding.live_gauge_metrics` and `_same_ordering`, `ppo.py`'s paired
`scaffold_v` / `scaffold_z` epoch-0 reads, `metrics_export`'s publish and `FoldFlags.scaffolding_on` (the
calibration read and the episode-start read now key on `win_prob_on`, the same predicate) are deleted. `tb_relevance_test`'s
`NOISE_TAGS` still names the three tags and the slow smoke fails if anything publishes them again. **KEPT:**
`scaffolding.py`'s `rank_gauge` / `affine_gauge` / `gauge_slice` / `constancy_row` / `reliability_table` /
`spearman_rho` / `cluster_bootstrap_ci` (offline readers: `main.scaffolding_gauge`, `main/ops/*`,
`stats.py`; `reliability_table` is also the win-prob calibration read's statistic) and the CLI, which still reads
the eval traces of old shaped runs (the only runs whose V and P(win) are different readouts). Do not read it as a
scaffolding measurement of a terminal-only run, which has no scaffolding to measure.

**How far apart are the two value readouts, and is the gap closing?** (a shaped-era question.) Under `shaped`, the
critic estimated the **shaped** return (reward units, `gamma`-discounted) while the win-prob head estimates
the **game** (outcome units, no discount distortion). Neither is a repair of the
other — the two-head structure is the automatic consequence of choosing shaped rewards. What their DIVERGENCE
measures is the reward scaffolding still doing work, and its trajectory was the registered signal
for when shaping coefficients could begin annealing toward the pure game.

Pure math in **`agents/training/scaffolding.py`** (numpy only, no torch, no filesystem), shared by
the offline CLI and the offline readers built on it.

### ⚠️ UNITS — the rank form is the ONLY unit-free one

Under the (no longer trainable) shaped critic `V` is a SHAPED return and there is no general unit
conversion to a probability. (Under the win-prob critic (the only critic) the question dissolves: `V` IS the
probability, which is the same fact that makes this gauge degenerate there.) The
rank gauge (the form the retired live scalar took) is therefore **rank-based and claims ORDERING only** — nothing about magnitude or
calibration. It also goes **AMBIGUOUS at the PBRS constancy endpoint**: under a good frozen
potential, all evaluative content migrates into the reward stream and `V_shaped` is driven toward a
CONSTANT (ledger db9bb5c), at which point ρ degenerates into noise and a falling curve cannot be
told from V running out of variance to rank with. Read it beside the value-scale meters, and beside
the offline constancy row.

The magnitude question is answered OFFLINE, by `python -m main.scaffolding_gauge <run>`, which
walks the run's own `eval_traces` (model-FREE — recorded `values` + `win_probs`, so it works on a
run whose checkpoints no longer load) and ships **both** gauges per checkpoint step:

* **rank gauge** — the same statistic as the live scalar, unit-free.
* **calibrated-affine gauge** — fit `q = clip(a·V+b, 0, 1)` against the REALIZED per-battle
  outcomes on that slice, then report `rms|q − P(win)|` in probability units. The map is a
  **per-checkpoint FIT, not a conversion**, and it does not transport. Part of every residual is
  the affine family being a worse outcome predictor rather than the heads disagreeing, and that
  part ships as `readout_penalty` = Brier(readout) − Brier(head): a large `rms` with a large
  penalty is a readout finding, not a divergence finding.
* **the constancy sanity row** — `v_std` / `v_iqr` / `dispersion` plus the within-vs-between-battle
  split, i.e. the db9bb5c prediction as a one-line check a frozen-φ arm's battery can quote
  (`--constancy` prints only this block). Low `v_std` with `within_frac ≈ 0` is the look-alike
  FAILURE: V has become a per-battle matchup lookup, not a flattened potential.

Every offline CI is a **CLUSTER bootstrap over BATTLES**, because outcome labels are per-battle and
broadcast to every state; an i.i.d. interval over states would be fabricated tightness of roughly
`sqrt(states-per-battle)`. And the step-to-step curve is **not** a controlled comparison — each
point carries whatever the eval quota sampled at that checkpoint, so a verdict needs arm-vs-control
at matched step.

```bash
python -m main.scaffolding_gauge models/<run>               # table + <run>/scaffolding_gauge.json
python -m main.scaffolding_gauge models/<run> --plot        # + a 3-panel PNG
python -m main.scaffolding_gauge models/<run> --constancy   # only the db9bb5c row
python -m main.scaffolding_gauge models/<run> --reliability --reliability-reweight   # section (4)
```

### The RELIABILITY block (`--reliability`) — the head against the TRUTH, not against V

Both gauges above compare the two READOUTS to each other. `--reliability` adds the third question,
which is the one a calibration gate needs: **how far is the win-prob head from the realized
outcome?** Opt-in, so the default JSON and render are byte-stable (pinned by a test). It emits per
checkpoint, stratified `all` / `bot` / `pool` / per-opponent, with cluster-bootstrap CIs over
battles: `brier`, the Brier **`skill`** score against the slice's own base rate, `ece` / `mce`, the
Murphy **`reliability` − `resolution` + `uncertainty`** split with its binning residual reported,
and the per-bin reliability curve. Math: `scaffolding.reliability_table`.

**Read `resolution`, not `reliability`, as the meter.** A base-rate forecaster scores a perfect 0
reliability and a useless 0 resolution — `designs/learning/win_prob_decomposition.md` axis 2 is the
statement that the blur, not the level, is this project's critic disease, and the 2026-09-06
baseline measured exactly that shape on `ai_v9_59_R2ACTION_0827` (reliability 0.0013–0.0020 against
a resolution of 0.062 / 0.045 out of an available 0.182 / 0.165).

**Read `bot` and `pool` separately; a pooled row describes neither.** Axis 3's ecology split
measured the head's mean bias FLIPPING SIGN between the two populations, so the split is the
default rendering and `opponent_class` is where the `sentinel_*` ⇒ pool rule is declared.

🚨 **`--reliability-reweight` is not optional on this tree's traces.** The eval recorder's quota is
loss-enriched — measured on `ai_v9_59_R2ACTION_0827`, the captured outcome rate is **0.46** against
the same cycles' recorded **0.901 vs bots / 0.702 vs pool** — so an unweighted table scores the head
against a population it was never deployed against. The flag importance-weights each opponent's rows
back to the win/loss mix the cycle itself recorded (weights constant within a
battle, so the clustering survives), and reports Kish `ess` beside `n` so the cost is visible. It
**REFUSES** when the true rates cannot be resolved rather than falling back — an unweighted table
looks identical and answers a different question. The size of the correction is the finding: raw, the
same traces read ECE 0.237 / 0.281 and skill +0.071 / **−0.080**; reweighted, ECE 0.025 / 0.035 and
skill **+0.336 / +0.265**. Reading raw-first inverts the verdict.

**TWO SOURCES for the true rates, in preference order** (`gen3_trace_selection_manifest_v1`). Each
cycle's own **`eval_manifest.json` selection block** wins where it exists — the recorder writes the
per-opponent played/won counts into the same directory as the traces, so there is no cross-file
join and, in particular, no positional sentinel inference. Everything it does not cover falls back
to **`eval_results.jsonl`** with the existing behaviour, unchanged; a run with neither still
REFUSES. On a legacy tree the manifest half is empty, so the numbers this tool prints there do not
move (pinned as a byte-identity test on a synthetic tree). `--reliability` additionally emits a
`trace_selection` block and prints, per step, the capture rates and **which source** the
reweighting used — a step that records no selection is labelled **SELECTION UNKNOWN**, never read
as uniform.

Record: `designs/research_state/measurements/winprob_critic_baseline_2026-09-06/`. The design that
consumes it as a gate: `designs/ai_v12/design_winprob_only_critic.md`.

A run whose `win_probs` column is all NaN (`--win-prob-mode none`) **REFUSES** with that diagnosis
rather than curving zeros — "the two readouts agree perfectly" and "there is no second readout"
must not render the same.

Tests: `scaffolding_test.py` — the three known regimes (monotone ⇒ exactly 0, inverted ⇒ exactly 1,
independent ⇒ ~0.5), affine-rescale invariance, the constant-axis NaN, the affine gauge's
`readout_penalty` convicting the FAMILY on a constructed step function while a linear control
collapses it, and the cluster bootstrap beating an i.i.d. one by ~`sqrt(50)` (the live scalar's
byte-identity + NaN-safety + epoch-0-only pins went with it, P11d). For the reliability block: a calibrated forecaster
reading REL→0 with RES>0, a base-rate one reading exactly 0 skill (the meter's whole point), the
Murphy identity holding to its own reported residual, `p == 1.0` landing in the last bin rather than
a phantom one, and uniform weights reproducing the unweighted table bit-for-bit.
`main/scaffolding_gauge_test.py` folds a constructed three-regime trace tree end to end, plus a
two-opponent-CLASS fixture where the pooled row INVERTS the bot verdict (the ecology confound as a
test) and a loss-enriched-quota fixture where the reweighting moves the base rate onto the cycle's
and takes reliability from 0.32 to 0.

## Metric keys stay DISTINCT in every output (`gen3_metric_key_collision_v1`, 2026-10-15)

The learner's logger (`agents/training/train_logger.py`) writes every pending key to two outputs: the stdout table
(the child log the launcher shows) and TensorBoard. **TensorBoard tags are the keys VERBATIM**, however long (dashboards
and `main.ops.*` read them by name; a text value is written under `<key>/text_summary`). The stdout table groups keys
under their `<tag>/` and shows each as three spaces + the rest, in a 48-character column (sb3's was 36).

- 🚨 **The incident class.** sb3's table cut a longer row to 33 characters + `...` and RAISED `ValueError` when two rows
  cut alike — mid-run, at the first dump holding both. It happened twice: F-XC-5 (`opp_intent/flat_switch_target_recall_top1_{bot,pool}`,
  every fixed_mass self-play run) and 2026-10-15 (`cell/move_resolution_restored_move_{weight,grad}_norm`, and the
  `restored_switch` / `status_switch` pairs: **every production run at a commit ≥ `65b71f6a` died at its first post-update dump**,
  step ~202k on the GPU, with no checkpoint to restart from). Both times the tests had checked the metric DICT, never
  the formatter.
- **The formatter is collision-proof.** The column is 48, so every row the production network writes today prints IN
  FULL (the longest, `cell/move_resolution_restored_switch_weight_norm`, is 46). A longer row (e.g. a stable opponent's
  `eval/*_vs_ext_<run label>`) renders as `truncate_label`'s `<head 13>~<6-hex blake2s digest of the whole row>~<tail 27>`
  (stable across processes and dumps; the tail gets the room because our keys end in their distinguishing part).
  Should two rows still meet (a digest clash, or sb3's tag quirk for a key with no `/`), the later row prints its FULL
  key. **A display never stops a run.** A table whose rows all fit 36 is sb3's, byte for byte (`train_logger_test.py`).
- **The STARTUP check** (`agents/training/metric_keys.py`, called by `update_fit.check_update_fits` on both startup
  paths) refuses, with `MetricKeyCollisionError` (a `ValueError`; FATAL_CONFIG, exit 3, never restarted), a key set
  that collides in ANY output: one key with two producers (one TB series silently overwritten), one stdout row for
  two keys, one TB tag for two keys. Its input is the network-derived families (`grad_balance.cell_family_keys` /
  `edge_family_keys`, both halves of every pair, one entry per producer) and, on CUDA, every key the dry first update
  recorded (a diagnostic update, so every gated probe's tags). Off CUDA there is no dry update; the CPU production
  smoke (`main/train/debug_shape_smoke_integration_test.py`, slow) asserts ≥ 2 dumps and the formerly crashing pair
  rendered as two rows.
- **Naming a new key:** no length limit is needed. Do not rely on the table to tell two long keys apart at a glance;
  put the distinguishing part at the END. A key a test checks must go through the REAL logger
  (`diagnostics_cadence_test.py::test_the_production_networks_full_metric_set_dumps_through_stdout_and_tensorboard`
  is the pattern), not just appear in a dict.

## ONE producer per key, per dump interval (`gen3_metric_producer_guard_v1`, 2026-10-15)

`Logger.record` REPLACES a pending key, so two code sites writing one key between two dumps lose the earlier
site's value SILENTLY — no crash, a plausible number, the wrong one. The metric-key collision fix found three by
reading the code; all three are fixed, and the class is now guarded in the logger's record path.

- **The three found by reading the code, fixed** (each pinned by `agents/training/metric_producers_test.py`, which raises on a revert):
  * `fork/*` — `rust_rollout/fork.py` (`RustForkPass.record`, at collection) AND `train()` recorded the stash.
    The collection pass is THE producer now (the family is a fact about the COLLECTION, stamped at its step; a NaN
    — an empty slice — is omitted); `train()` records none. Effective change: the NaN keys the later collection
    write used to log are gone.
  * `train/effective_batch` — `DoseLogCallback` AND `AdaptiveBatchCallback`; with `--adaptive-batch` the dose log
    (registered first) also computed `train/dose_rate` from the OLD K. The dose log is the only producer of both keys
    now and `build_callbacks` registers it AFTER the controller, so both read the K the next `train()` runs.
  * `lifecycle/cuda_streams_after_freeze` (and `cuda_reserved_mib`, `cuda_device_free_mib`,
    `cuda_reserved_after_freeze_mib`) — `MemoryTrend.sample_scalars` (every sample) AND `tb_scalars` (a window
    close, from the CLOSED window: the sample BEFORE the closing one, and for the streams the running HIGH-WATER
    mark — a different quantity). The per-sample dict owns those four tags; the windowed dict no longer repeats
    them, and the high-water mark is its own tag, `lifecycle/cuda_streams_after_freeze_max`.
- **The fourth, found by the guard itself:** `rank/tripwire_fired` (`rank_tripwire.py`) was written from THREE lines
  of one rollout hook (the latch's no-reading branch, its reading branch, the trip itself). They are mutually
  exclusive within one rollout, so a production dump interval (one rollout) never held two — but a test that skips
  the dump between two rollouts did, and the logger sees three SITES. They now go through one method
  (`RankTripwireCallback._record_fired`). **The convention this makes:** a key is written from ONE line (a helper),
  never from several branches — the guard's unit of identity is the call site, and that is also what makes the
  `lifecycle` pair visible (two loops in one function).
- **The guard** (`train_logger.Logger._claim`, called by `record` / `record_mean`): the logger remembers the CALLER
  (file and line) that wrote each pending key (`name_to_site`, cleared at a dump, carried by `logger_scope.hold` /
  `restore` and `update_fit`'s snapshot beside the values). A DIFFERENT site writing a still-pending key is a
  duplicate producer. The same site writing it again (a loop, a per-minibatch record) is ONE producer, and
  `record_mean` from many sites is the running mean by contract (mixing `record` with `record_mean` IS a duplicate).
  * **STRICT** — pytest (via `PYTEST_CURRENT_TEST`), a `--debug` run (the trainer sets
    `GEN3AI_STRICT_METRIC_PRODUCERS=1`) or the env var itself: a duplicate raises `DuplicateProducerError` (a
    `MetricKeyCollisionError`, FATAL_CONFIG) naming the key and BOTH call sites, at the second write.
  * **LENIENT** (every other process: a production run) — the later write wins as it always did, the key is COUNTED
    (`Logger.duplicate_producers`), REPORTED once per key per process on stdout (`[metric-producers] WARNING …`,
    capped at 20 keys) and the dumps that carried one add the scalar `telemetry/duplicate_producer_keys` (ABSENT on a
    clean interval, so a clean run's tag set is unchanged). **Why not raise in production:** a duplicate costs one
    wrong number, a raise costs the run (and the unattended night the GPU is queued for); the strict tiers catch the
    class where a stop is free.
  * **What it cannot see:** two producers merged into ONE call site (a loop over a dict that two probes both
    filled), and a wrapper that records on its callers' behalf — those are the startup `identity` check's job
    (`metric_keys`, over the derived families). A test of a new probe runs the real `train()` on the real logger
    (`diagnostics_cadence_test.py`, `metric_producers_test.py`), which is where the guard is armed.
- **The other half of the class — a registered metric that is never produced.** `grad/species_belief_*` was absent
  from the X5 version break to 2026-10-15: the belief bank registered the hidden-team term as `species_belief_set`
  while the grad-balance probe looked up `species_belief`. The bank's row name is now `species_belief`, the probe's
  lookup list (`_R1_PROBE_TERMS`) is DERIVED from `belief_bank.ROWS` (a registered row is looked up by construction),
  and `metric_producers_test.py::test_a_real_update_produces_the_grad_family_of_every_registered_probe_term` runs a
  real update on the learner golden's buffer (every X5 case present) and asserts each registered term's
  `grad/<term>_{share,norm_shared,policy_cosine}` exists, plus the three tags the launcher's panel reads for it. The
  term key also names the K9 golden's fp64 reference (`learner_golden.json` `terms_*`; values unchanged).
- **Known dead panel rows (display only, not fixed here):** `launcher/format.py` still lists `grad/latent_*`
  (the term is `move_latent` now) and `grad/win_prob_*` (de-duplicated into `grad/value_*` under the win-prob critic by
  design, `grad_balance_metrics`); no run produces either.

## A launch's LAST step carries TWO update rows (`gen3_final_update_dump_v1`)

The loop dumps BEFORE each update (`instrumented_ppo/loop.py`, `LOOP_PHASES`; [`ppo_step.md`](ppo_step.md)), so
what `train()` records for update k is written at the step after rollout k+1. A process's last update has no later
rollout, so `learn()`'s `final_dump` writes it at the step the last dump already used. On a normal end (the step
budget reached) the final step therefore holds two rows of every tag an update records (`train/*`, `behaviour/*`,
`belief/*`, `win_prob/*`, `staleness/*`, ...): update k-1's, then update k's, one update's wall time apart in the
event file. A tag the collection or the dump records (`rollout/*`, `time/fps`, `rust_env/*`, `reward/*`) has one.

- **The two rows are two updates, each on its own rollout.** Nothing is logged twice and no update is extra: the
  raw `train/approx_kl` rows of a run's event files number `final_model.zip`'s `_n_updates / n_epochs`, and each
  process logs one update a completed rollout. Measured 2026-11-25 by an `EventFileLoader` walk of each `tb/` and
  the zip's `data`: `rb_q5n_s5201` 471 + 37 = 508 rows = 2,540 / 5; `rb_b1c_s5101` (to 100M) 334 + 174 + 285 + 222
  = 1,015 = 10,150 / 10; the root smoke 5 rows on 4 steps for 5 rollouts, its stdout table's `n_updates` 20 then 25
  at step 10,288. (A resume from a checkpoint EARLIER than the stop would leave the discarded updates' rows in the
  older file; neither run has one.)
- **So `final_model.zip` holds one update per completed rollout, the last included**: the weights an uninterrupted
  run would collect its next rollout with. A checkpoint a callback saves inside rollout j holds j-1 updates
  (`rb_q5n_s5201`, read the same day: `checkpoint_50000311_steps.zip` `_n_updates` 2,535, saved inside rollout
  508; `final_model.zip` 2,540 at step 50,052,231).
- **A graceful restart or an abort stops inside a collection**: its `dump_logs()` writes the pending update at
  the step the collection had reached, so that step has ONE row of each tag, and that event file has one more
  `time/fps` row than update rows.
- **A reader that keys rows by step keeps one of the two, and must say which.** Keeping BOTH is right (two
  updates, not one logged twice); keeping one drops update k-1. **A RE-TRAINED RANGE is the other case:** a leg
  abandoned (after a fault) and redone from an earlier final leaves its rows in the older event file at steps the
  redo need not hit exactly (`rb_b1c_s5110`, 2026-11-28: 14 `train/approx_kl` rows at 200.2M-201.5M under a redo
  from 200.0M), so keep-last PER STEP still counts both branches; only "a later-written file supersedes the earlier
  rows at or after its own first step" reads the redo alone. `EventAccumulator` on a directory keeps both branches
  (measured: no purge at a lower step across files). The step-keyed readers in `src/`, 2026-11-28:

  | Reader | Final-step pair (one file) | Re-trained range (two files) |
  |---|---|---|
  | `main.b1.lr_report.load_tags` | keep-last, COUNTED (`duplicate_step_rows`; `rb_b1c_s5101` 10, figures unchanged) | later file supersedes (`superseded_rows`) |
  | `main.ops.run_ref.scalar_events`, so `main.ops.tb_read`, `killbar`, `vf_framings`, `stall_exhibit`, `restart_startup` | both (`killbar` / `vf_framings` dedupe `(step, value)`) | later file supersedes (FIXED 2026-11-28; it concatenated both); `supersede=False` reads every row |
  | `main.x72.floor.clean` (`scalar_events(..., supersede=False)`) | keep-last, counted in `superseded` | later-written supersedes (its registered rule) |
  | `main.b1.look.k9b_read` (over `main.x35.tbrows`) | both (K9(b) counts rows, takes maxima) | later segment supersedes (FIXED 2026-11-28, `tbrows.superseded`; `superseded_rows` when non-zero) |
  | `main.dose._tb_lr_points` | keep-last | later file supersedes (FIXED 2026-11-28; it kept both branches' distinct steps) |
  | `main.x35.batch` K9(b), `main.x35.x47`, `main.x35.batch2_void` (X35's registered reads, over `tbrows`) | both; X47 sums both; `batch2_void` keep-last | K9(b): both branches; X47: restart-aware `surviving_path`; `batch2_void`: keep-last per step, so both branches (NOT changed: registered) |
  | `main.b1.resume_check.tb_scalars` | both; its checks read distinct steps | both (a smoke's own runs, which have no redo) |
  | `agents.training.elo` (`eval/*` TB and `eval_results.jsonl`) | keep-last per step | both branches' eval steps survive (latent: `rb_b1c_s5110` has no eval in its range) |
  | `utils.plot_tb`, `agents.training.tb_inherit` | both plotted; both copied | both (a parent's redone range is copied into its fork's prefix) |

The pair has been misread as a double log or an extra update twice (X35's arm-end reader, 2026-10-21; the Q5-N
read's FINDING Q5N-G1, 2026-11-24). `owned_loop_test.py` pins the order and the final dump.

## TensorBoard export census — the counts, the group table and the ERA-RELEVANCE classification

> The census's currency table and its `gen3_tb_relevance_v1` headline are in "From the training leaf"
> below, and the 28-tag WIN-PROB dashboard is the section "What to watch on a WIN-PROB run" (both
> pinned in this file by `tb_relevance_test.py::test_the_census_table_carries_an_era_column`). What
> follows is the detail underneath them.

**Counts, measured 2026-09-06** — 153 static `logger.record(` sites across `src/agents/training`,
`src/main/train`, `src/main/eval_worker.py` and `src/main/elo.py`; 185 distinct tags observed
across three CPU smokes (a plain run, a `--win-prob-mode read_only` run, and a `--use-popart` run — PopArt has since been deleted).
The two do not match and should not: one site can emit a whole dict (`f"reward/{k}"`), and many
sites are flag-gated off in any one run. **Recount before quoting** — `tmp_census.py`'s recipe is
`grep -rn "logger.record(" src/agents/training src/main/train` (`src/main/eval_worker.py`, counted in 2026-09-06's
census, was deleted in poke-env retirement P6 slice 6c) for the
sites and an `EventAccumulator` walk of a run's `tb/` for the tags.

| group | sites | tags seen | cadence | currency | **era** (the win-prob critic (the only critic)) | computed in |
|---|---:|---:|---|---|---|---|
| `reward/` | 1 | 46 | **per rollout** | RAW REWARD | 14 emitted, of which **6 NOISE (gated)** + 5 REDUNDANT — a 1-term composition has nothing to apportion | `reward_term_callback` ← `reward_term_stats` |
| `train/` | 53 | 23 | per rollout (`train()`) | MIXED — see per-tag below | LIVE, but `return_*` / `value_loss` / `explained_variance` **change currency to P(win)**; `scaffolding_*` **RETIRED (P11d; the three tags are no longer emitted)** | `instrumented_ppo/ppo.py`, `grad_balance`, `run_io` |
| `win_prob/` | 5 | 42 (+10 under the win-prob critic (the only critic)) | per rollout | PROBABILITY | **the era's core group.** The `critic_*` ten are LIVE and primary; the 19 `contested`/`material` tags are **NOISE** on a spread-free margin and are ALL gated (see below) | `ppo.py` ← `value_terms`, `calibration`, `scaffolding.reliability_table` |
| `eval/` | 35 | — | **per EVAL CYCLE** | win rate / ELO / reward | LIVE — except **13 `mean_reward_*` REDUNDANT** (byte-identical to their `win_rate_*` twin under the indicator) | `eval_callback`, `selfplay_callback` |
| `eval_final/` | 0 | — | — | — | **DELETED (P6, 2026-10-02)** — emitted only by the post-training final eval; runs before that date carry the tags | — |
| `signal/` | 4 | 12 | per rollout | NORMALIZED (adv) / probability (outcome) / rate (draw) | LIVE — `draw_rate` is **promoted to a PRIMARY endpoint** (the G7 kill condition) | `signal_metrics`, `signal_callback` |
| `grad/` | (dynamic) | 16 | **every `--diagnostics-every` update** (fresh default 10; a skipped update is a GAP) | unitless shares | LIVE — `win_prob_*` **NOISE (gated)**: it IS the value term, and counting it twice deflated every share | `grad_balance` |
| `rank/` | 6 | 18 | per rollout under `--rank-tripwire` (production), else every `--diagnostics-every` update | unitless | CONDITIONAL (needs the rank probe); `tripwire_no_reading` correctly reports its own blindness | `rank_tripwire`, `rank_metrics` |
| `belief/` | 1 | 8 | per rollout | accuracy / CE | LIVE (unchanged by the critic mode) | `belief_bank` |
| `magnet/` (+ `train/magnet_kl`, `train/magnet_coef`) | 5 | — | per rollout (`train/magnet_kl`, `train/magnet_coef` per update) | nats (`train/magnet_kl`, before β); a coefficient; env steps; count; ms | CONDITIONAL — emitted only with `--magnet-kl-coef` > 0 (OFF by default). `train/magnet_kl` is the term's mean KL, `magnet/age_steps` the magnet's age at the fill, `magnet/refreshes` the refreshes this process made, `magnet/forward_ms` the magnet's pass over the buffer. `train/magnet_coef` exists only with `--magnet-anneal-steps`: the weight in force for the update, β · w | `ppo.train` (`train/magnet_kl`, `train/magnet_coef`), `magnet.fill` (the other three); `magnet_kl.md` §8, §10 |
| `teacher/` | 9 | — | per update (`teacher/forward_ms` per rollout) | nats (`policy_kl`, `value_kl`, `heldout_kl`); a rate in [0, 1] (`heldout_agree`); rows; probability units (`heldout_value_abs_err`, the two Brier scores); ms | CONDITIONAL — emitted only with `--online-teacher` (OFF by default; never run on the GPU). `policy_kl` / `value_kl` are the two trained terms' means over every micro-batch, before their coefficients. The `heldout_*` family and the two Brier scores are the FIRST pass only, when each row has not been trained on: `heldout_agree` over the decided rows (`heldout_rows`: two or more legal actions, teacher top-2 gap at least 1e-4), `student_brier_outcome` / `teacher_brier_outcome` against the real outcomes of the student's games on the same rows. A sum with no row behind it records nothing | `ppo.train` through `online_teacher.Meters.record`; `online_teacher.fill` (`forward_ms`); `online_teacher.md` §7 |
| `adv_filter/` | 8 | — | per update | fraction; rows; the rollout-normalised \|advantage\|; probability (the two `*_kept_minus_all`) | CONDITIONAL — emitted only with `--adv-filter-fraction` < 1 (OFF by default; no run has emitted them). `kept_fraction` / `kept_rows` / `abs_adv_threshold` / `kept_abs_adv_mean` / `all_abs_adv_mean` / `kept_positive_frac` describe the selection; `return_mean_kept_minus_all` and `win_label_kept_minus_all` are how far the kept rows' value targets sit from the rollout's (the critic's selection effect). 🚨 On such a run `train/approx_kl`, `train/clip_fraction`, `train/value_loss`, `win_prob/*` and `belief/*` are over the KEPT rows and do not compare with an unfiltered run's; `train/explained_variance` and `signal/*` stay over the whole rollout (`ppo_step.md` "The advantage filter") | `adv_filter.prepare` (`instrumented_ppo/adv_filter.py`) |
| `hparams/` · `capacity/` | 19† | — | per rollout | see each section | CONDITIONAL — all silent (flag-off); `popart/` and `value_dist/` were deleted with PopArt / the dist head | their own callbacks |

† The 19 sites were counted 2026-09-06 and also covered the `team_pfsp/`, `cf/` and `q_winprob/` families, which deletion pass L4 (2026-10-02) removed together with their callbacks; recount before quoting.

**The diagnostics cadence (`gen3_diagnostics_cadence_v1`, config v124):** `grad/*`, `edge/*`, `cell/*`, the per-term
`train/noise_scale_{,ratio_,share_,g2_,trsigma_}<g>`, `train/noise_per_term_groups` and `train/noise_per_term_ms`
are written only on an update `--diagnostics-every` runs (fresh default 10; a pre-v124 run stays at 1), and `rank/*` too unless
`--rank-tripwire` is on. A skipped update is a GAP, never a repeat. The rule, the exemptions and the
bit-identity guarantee: [`ppo_step.md`](ppo_step.md).

### The per-term noise key set (`gen3_noise_term_keys_v1`, 2026-11-12)

On an update that samples the per-term probe (`instrumented_ppo/noise_scale_terms.py`; `<g>` is a group of
`NOISE_TERM_GROUPS` = policy, value, entropy, aux), the keys are a function of two things and nothing else:

| key | written |
|---|---|
| `train/noise_per_term_ms` · `train/noise_per_term_groups` | ALWAYS. The second is the number of groups folded; 0 means the first accumulation group never closed (a KL early stop), so no group has its second batch-size point |
| `train/noise_scale_g2_<g>` · `train/noise_scale_trsigma_<g>` (`state_tags`) | ALWAYS, for every folded group: the smoothed `\|G_g\|²` and `tr(Σ_g)`, the estimator's whole state. Either can be zero or negative |
| `train/noise_scale_<g>` · `train/noise_scale_ratio_<g>` (`derived_tags`) | only while `g2 > 1e-12` and `trsigma > 0` (a ratio of a non-positive estimate is not a critical batch) |
| `train/noise_scale_share_<g>` | only while `g2 > 0` and the total's smoothed `\|G\|²` is above 1e-12 |

A group is folded when the configuration scores at least one of its terms on the first micro-batch (no aux heads ⇒ no
`aux` group), so the folded set is fixed by the recipe; which derived keys sit beside the state keys is fixed by the
state keys' values. A derived key that is absent is therefore explained by a value in the same dump.

**Why it exists.** Fresh production runs (d_model 256, pins `aee363bc9` and `e112cbcbf`, `--ent-coef` 0.05) recorded
`train/noise_scale_share_entropy` and neither `train/noise_scale_entropy` nor its ratio in `update_fit.json`'s
`metric_keys`, while X67's forks (`rb_x35_x67ent_s6701`, pin `f4b25238`) recorded all three. Not a regression and not
the width: the value gate. A fresh policy is uniform over the legal actions, where the entropy bonus is at its maximum
and its gradient vanishes: `rb_b1val_w_s9103`'s first update logged `train/noise_scale_share_entropy` = 7.3e-21, a
`\|G\|²` far under the 1e-12 floor. The same holds for the first update of X67's own fresh ancestor (share 6.6e-19,
no `train/noise_scale_entropy` until the second sample); a fork's dry update runs on a trained policy, whose entropy
gradient is real. The gate and its code are unchanged since `f4b25238`; what was missing was any trace of it, so a
gated key and a dead probe looked alike.

**The total has the same pair (`gen3_noise_total_keys_v1`).** `train/noise_scale` / `train/noise_scale_ratio` carry
the same gate (both smoothed estimates positive; X67 wrote them on 2,847 of 2,852 updates). Every update that folds a
total sample (`--grad-accum-steps` ≥ 2 and both norms captured, not cadence-gated) also writes
`train/noise_scale_g2` and `train/noise_scale_trsigma` (`noise_scale_terms.TOTAL_STATE_TAGS`), whatever their values,
so a withheld total is explained by the same dump.

Tests: `instrumented_ppo_noise_scale_terms_test.py`
(`test_every_folded_group_writes_its_state_tags_and_the_key_set_is_a_function_of_them`, every gate state incl. the
fresh policy's `\|G\|²` = 1e-20) and `diagnostics_cadence_test.py`
(`test_an_UNWARMED_production_learner_writes_every_folded_groups_state`, the production surface with no primed
estimates); the total's pair: `test_a_negative_first_sample_no_longer_suppresses_the_total_for_hundreds_of_calls`.

### ERA RELEVANCE — a tag whose SOURCE is absent is not emitted (`gen3_tb_relevance_v1`)

**Measured 2026-09-06 over `models/ai_v12_01_winprob_critic`'s first hours: 216 tags emitted.** The
The win-prob critic (the only critic) era changes no tag NAME but removes the SOURCE behind several, and the recorders
kept publishing — as flat constants and byte-identical duplicates that a reader cannot tell from a
measurement. Every classification below is from that arm's own tfevents, not from reading code.

| class | on the arm | means |
|---|---:|---|
| **LIVE** | 166 | meaningful as published |
| **NOISE** | **31** | emitted, content-free *here* — a constant, a tautology, or a copy created by the era. All 31 are now GATED |
| **REDUNDANT** | 19 | an exact duplicate of another tag by identical formula or affine invariance |
| **CONDITIONAL** | (48 more observed on other configs, + ~14 whole families) | correctly SILENT — their flag is off, or the mode refuses them |
| **DEAD** | **0** | nothing in the recorder set is unreachable; the v75 latent-belief and v88 `V_pub` purges left no orphans |

> **Counts are as MEASURED then.** The `distill/*`, `teacher/*` and `opd/*` families and `grad/distill_share`, `grad/distill_anchor_share`, `grad/searchteacher_share`, `grad/opd_share` were DELETED with their levers (deletion pass L3, 2026-10-02); the CONDITIONAL counts were not re-measured. **UNVERIFIED:** the new CONDITIONAL total.

**The NOISE tags are GATED** — the gate is on the SOURCE, never on the value, so a shaped run is
byte-identical (verified: 172 tags, empty before/after diff):

| gated | why it was content-free | gate lives in |
|---|---|---|
| `train/scaffolding_{gauge,rho,n}` | `V = sigmoid(win_prob_logit)`, so ρ ≡ 1.0 and the gauge ≡ 5.5e-13. A rank gauge between a quantity and **itself** | **RETIRED (P11d): no emitter exists.** (`scaffolding._same_ordering` gated it on identical rank vectors, which fp32 saturation defeated: the tags were published once per smoke.) The slow smoke asserts them ABSENT |
| `grad/win_prob_{share,norm_shared,policy_cosine}` | the critic loss IS the win-prob BCE — the SAME tensor object, passed as `value_term` *and* as `aux_terms["win_prob"]` | `grad_balance_metrics` skips an aux term that `is value_term` |
| `win_prob/{brier,acc}_contested` · `contested_{frac,label_mean}` · `brier_material` · `skill_vs_material` | **NO LONGER NOISE — the SOURCE was repaired 2026-09-06.** `win_margin` was identically 0.0 on the whole win-prob era (a MATERIAL-potential by-product whose compute the composition gated away), so `contested_frac` ≡ 1.0, every `*_contested` ≡ its pooled twin, `brier_material` ≡ 0.25 and `skill_vs_material` collapsed to `1 − 4·brier`. `gen3_obs_margin_unconditional_v1` computes Φ_mat unconditionally, so the margin now spreads and the six tags are LIVE — see *WHAT THE SHORT CIRCUIT MUST NEVER SKIP* below. ⚠️ A run started before that commit carries the degenerate series | `value_terms._win_prob_loss` treats a **spread-free** margin as absent — kept, as the consumer-side guard against any future flat margin |
| `reward/{bias_refund,class_refund}_{mean,abs_mean,abs_share}` | the refund is the BIAS class's accumulate-and-refund MECHANISM; with no bias term it is structurally 0.0 | `reward_term_stats._has_bias` |

Plus `eval/{win_rate,mean_reward,mean_ep_len}_vs_pool` and `eval/sentinel_monotonicity`, which fell
back to a confident **0.0** / a perfect **1.0** when no sentinel had been measured yet — the first
two cycles of the live arm published exactly that beside a `pool_snapshot_count` of 1.
`selfplay_callback` now leaves a GAP until a sentinel actually reports (the in-process values keep
their 0.0 default, because `_check_promotion` and the ELO fit consume them; only the EXPORT is gated).

🚨 **The `grad/` one was not merely cosmetic — it was a GIGO defect.** The duplicated norm sat in the
shared denominator too, so on that arm **every `grad/*_share` was deflated by the critic's own pull**:
the published norms are policy 0.4555, value 0.1380, win_prob 0.1380 (the same number), hp_type
0.0723, move_latent 0.0039, and the published `policy_share` 0.5639 is `0.4555 / 0.8077` — a
denominator carrying 0.1380 twice. Over a de-duplicated denominator the true shares are **policy
0.680 · value 0.206 · aux 0.114**. The shares summed to 1.0 throughout, which is why nothing caught it.

**The last 13 are GATED too** — `win_prob/contested_{ece,mce,rel_gap_b0…b9,rel_n}`, which come
through `calibration.contested_mask`. It used to return `None` only when the margin **key** was
missing, not when the margin had no **spread**, so a flat column made `|const| < tau` all-ones and
the family emitted as byte-identical copies of its pooled twins. It now returns `None` on a
spread-free (or empty) margin, MIRRORING `value_terms._win_prob_loss`'s own `max − min > 0`
predicate — the two consumers stratify on the same column, so a run in which one publishes the
split and the other does not would be worse than either answer alone (a source-read test pins that
the two predicates cannot drift apart). `_CalibrationAccumulator.metrics()` already returned `{}`
for an unobserved accumulator, so the whole family now disappears rather than duplicating.

🚨 **`eval/pair_score_vs_{bots,pool}` · `eval/pair_score_ci_vs_*` · `eval/pairs_vs_*` exist ONLY under
`--eval-mirrored-pairs`** (T17, `gen3_mirrored_pairs_v1`, config v128, DEFAULT OFF): the mean per-game
SCORE over mirrored pairs (a draw = ½; Random excluded from `bots`), its 95% half-width from the
PENTANOMIAL over PAIRS (never per-game), and the pair count. Absent on an unmirrored run — a gap, not a
zero. `win_rate_vs_*` keep their meaning, but across the regime boundary they are a different
population ([`eval_and_rating.md`](eval_and_rating.md) → *Mirrored team pairs*).

🚨 **`eval/sprt_llr` · `eval/sprt_pairs` · `eval/sprt_promoted` exist ONLY under `--promotion-sprt`**
(T6, config v129, DEFAULT OFF), recorded at the CANDIDATE's step when its test decides: the final LLR,
the mirrored pairs the test played, and 1 / 0 for promoted / not. The verdict's full record (trail,
config, the SELECTED test score) is `<run>/sprt_promotion.jsonl` ([`eval_and_rating.md`](eval_and_rating.md)
→ *SPRT promotion*).

🚨 **`eval/duration_sec` is SUMMED UNIT TIME, not wall time; the wall is `eval/wall_sec`**
(`gen3_eval_wall_sec_v1`, 2026-10-01).
- **`duration_sec`** adds up every shard's own duration. On the Rust eval core the units play
  CONCURRENTLY, so it read ~350–390 s for a cycle whose wall was ~14 s; read as wall clock, it put eval
  at ~27 % of training time when the truth was ~1.5–2 %.
- **`eval/wall_sec`** is the cycle's real wall clock: from the top of `_launch_eval` (the snapshot save
  included) to the end of its collection (records, best-model save, trace manifest, snapshot persist,
  pruning). Both eval callbacks record it at the eval step, in its own dump, and the `[EVAL]` /
  `[SELFPLAY EVAL]` collection line prints both numbers.
- **Which cost it is.** On the RUST core the cycle is blocking and in-process, so `wall_sec` is its
  cost to training. On the PYTHON core the workers play beside training, so it is the cycle's LATENCY,
  not its cost.
- **Readers.** The launcher's "took" shows `wall_sec`, falling back to `duration_sec / n_workers`
  (marked `~`) on a run that predates it. `duration_sec` stays for any other reader, as summed unit
  time.

**REDUNDANT (19) — kept, deliberately, and named so nobody measures them twice:**

* **`eval/mean_reward_*` ≡ `eval/win_rate_*`, all 13 of them.** Under the win-indicator terminal (indicator, victory 1.0, draw 0.0 — constants of the namespace) the episode reward IS the win indicator, so the two families
  are byte-identical on every opponent (verified to the last bit on the live arm). They are NOT
  redundant on a `shaped` run and the TUI reads both, so neither is dropped — but quoting both as
  "two agreeing signals" would be quoting one number twice.
* `reward/class_terminal_*` ≡ `reward/win_loss_*` and `reward/total_{mean,abs_mean}` ≡ the same —
  a class rollup over ONE term, and a total over one term. `*_abs_share` is then a constant 1.0: a
  share partition of a single term.
* `train/nonbot_fraction` ≡ `train/selfplay_fraction` whenever `--stable-opponents` is unused
  (`nonbot = pool + stable`). Kept because it separates the moment a stable opponent is added, and a
  curve that appears mid-run is worse than a duplicate.

**Three tags are the same quantity in three WINDOWS and are not duplicates**: `train/return_mean`
(this rollout's returns), `rollout/ep_rew_mean` (SB3's 100-episode deque) and
`signal/outcome_win_rate` (a 200-episode window). Under the indicator all three read a win rate;
disagreement between them is a window effect, never a defect.


### The five groups the diagnostic contract names

#### `reward/` — WHAT THE REWARD IS MADE OF (`gen3_reward_term_export_v1`, 2026-09-06)

Per-rollout, RAW REWARD units, one triple per ACTIVE term of this run's composition plus four class
rollups and four totals. Full rationale — including why the share is `|·|`-weighted and why the
residual is a GIGO guard rather than a rounding term — is in
`agents/training/reward_term_stats.py`'s module docstring.

| tag | is |
|---|---|
| `reward/<term>_mean` | Σterm ÷ decisions. **A PBRS term should read ≈0** over an episode-complete window — that is the telescoping, visible |
| `reward/<term>_abs_share` | `Σ\|term\| / Σ_terms Σ\|term\|` — this term's share of the reward stream's MOVEMENT. **The shares partition to 1** |
| `reward/<term>_abs_mean` | `Σ\|term\|` ÷ decisions, the un-normalized magnitude |
| `reward/class_{terminal,pbrs,bias,refund}_{mean,abs_mean,abs_share}` | the same, rolled up by `RewardClass` |
| `reward/total_{mean,abs_mean}` · `reward/n_decisions` | the stream itself and the window size |
| `reward/untracked_abs_mean` | **THE GIGO GUARD** — `mean\|bd.total − Σ tracked\|`. Reads exactly 0.0 when the startup composition census and the folds agree; anything else means they do not |

The tracked set is derived from `reward_class_composition(config)`, so the exported terms cannot
disagree with the startup line. Since the shaped reward path was deleted (2026-09-26) every
composition is ONE terminal term (`win_loss`), so the group is `reward/win_loss_*`, `reward/total_*`,
`reward/class_terminal_*` and the guard below. Bounded by the REGISTRY, never per-team.

**Transport: an `env_method` PULL, not an info-dict thread.** The reward is computed in the env core, and the callback's step locals cannot recover which buffer row a step landed on — the same reason `TeamWinRateCallback` uses this seam (`RustVecEnv.SURFACE`'s `drain_reward_terms`). `RewardTermAccumulator.drain()` zeroes the window so a double pull cannot double-count. ALWAYS ON,
no flag: the accumulator folds the ACTIVE terms — the one terminal term. Read `metadata.json`'s `reward_composition`, never a remembered count.

#### `win_prob/` — the head's PREDICTION, its CALIBRATION, and the paired episode-start read

Per rollout, PROBABILITY units, epoch 0 only (by epoch 3 the policy that produced a pair is not the
policy it is attributed to).

| tag | is | added |
|---|---|---|
| `loss` · `acc` · `brier` · `pred_mean` · `label_mean` · `coverage` | the pre-existing fit meters | |
| `brier_contested` · `acc_contested` · `contested_frac` · `contested_label_mean` · `brier_material` · `skill_vs_material` | the information-value half, restricted to material-EVEN decisions | |
| **`ece`** | 10-bin count-weighted Expected Calibration Error. **Brier is a PROPER score and decomposes as reliability − resolution + uncertainty, so it can stay flat while calibration drifts**; this isolates the reliability term | ✅ 2026-09-06 |
| **`mce`** | the WORST readable bin's gap — ECE is an average, so a head badly wrong only on the confident tail holds a small ECE | ✅ |
| **`rel_gap_b0` … `rel_gap_b9`** | the reliability HISTOGRAM, one scalar per bin, so the SHAPE of the miscalibration is readable. **A bin under 100 samples publishes NaN**, which TensorBoard renders as a hole — a 3-sample bin's "error" is sampling noise | ✅ |
| **`rel_n`** | rows the diagram was built from | ✅ |
| **`contested_*`** | every one of the above, restricted to `\|win_margin\| < 0.25` — a blowout's P(win) is trivially recoverable from material, so the pooled ECE is flattered by exactly the states nobody needs the head for | ✅ |
| **`start_pred_mean` · `start_realized_mean` · `start_gap` · `start_n`** | **THE PAIRED EPISODE-START READ** — what the head says at the LEAST-informed state against what those very episodes went on to do | ✅ |
| **`start_*_{bots,pool,stable,target}`** | the same, split by opponent class — **`start_*_pool` IS "the self-play win probability at episode start vs the realized self-play win rate"** | ✅ |

🚨 **THE EPISODE-START READ IS PAIRED, AND THAT IS THE WHOLE POINT.** `win_target` is back-filled by
the collector (`store.fill_complete`) from the episode's own outcome to every step of that episode, so at an
episode-START row it IS the realized outcome of the game that starts there. Prediction and
realization therefore come from ONE set of episodes and `start_gap` is a paired difference — not
the difference of two independently-windowed averages, which would carry the two windows'
disagreement as well as the head's error. **POSITIVE = optimistic at the opening board.** Cost: one
EAGER forward over the episode-start rows (capped at `_WINPROB_START_MAX_ROWS` = 1024, a
deterministic prefix, never sampled) once per `train()` — eager `type(fe).forward` for the
capacity-probe's reason (both compile flags patch the BOUND attribute, and a second obs shape
through the compiled entry point would add a dynamo graph for a diagnostic).

⚠️ **The per-class split is OPPORTUNISTIC**: it needs the `opp_class` obs key, which the env emits
only alongside the opponent-intent labels (`--opp-intent-coef > 0`). Without it the POOLED read
still ships, and `signal/outcome_win_rate_<kind>` carries the realized per-class rate
unconditionally — so the self-play realized rate is never missing, only its paired partner is.

**`win_prob/vs_critic_divergence` never existed under that name; the scalar was
`train/scaffolding_gauge`** — `(1 − Spearman ρ(V, P(win)))/2` over epoch 0's paired reads, with
`train/scaffolding_rho` and `train/scaffolding_n` beside it. It was RETIRED in P11d (a tautology under the win-prob
critic); the offline CLI (`python -m main.scaffolding_gauge`) remains. See *The SCAFFOLDING GAUGE* below.

#### `signal/` — advantage density and the REALIZED per-class win rate

| tag | is | currency |
|---|---|---|
| **`adv_raw_mean`** | mean RAW GAE advantage — the NO-HARM watch. A mean far from 0 relative to `adv_raw_std` is a systematically MIS-CENTRED critic, and `normalize_advantage` erases it per minibatch so nothing else can report it. **Read as the ratio to `adv_raw_std`** | NORMALIZED ✅ 2026-09-06 |
| `adv_raw_std` · `adv_raw_abs_mean` · `adv_kurtosis` | the density and its shape | NORMALIZED (kurtosis scale-free) |
| `outcome_entropy[_<kind>]` · `outcome_n[_<kind>]` | `p(1−p)` over a rolling 200-episode window | probability |
| **`outcome_win_rate_<kind>`** | **the REALIZED per-class win rate.** `p(1−p)` is SYMMETRIC about 0.5, so `outcome_entropy_pool = 0.16` means p = 0.2 **or** 0.8 and nothing in the export said which — for two generations only the entropy shipped per kind. Free: the same deque, one more mean | probability ✅ 2026-09-06 |

#### `train/` — value-function health, and the EXPLAINED-VARIANCE currency question

| tag | is | currency |
|---|---|---|
| `explained_variance` | `1 − Var(returns − values)/Var(returns)`, over the whole rollout pooled | **see the note below** |
| `return_mean` · `return_std` · `return_abs_max` | the value TARGETS' scale. **`return_std` IS the value-target std** | RAW SHAPED RETURN |
| `value_pred_std` | the critic's own output spread | RAW SHAPED RETURN |
| `value_loss` | the fitted loss | raw |
| `policy_gradient_loss` · `entropy_loss` · `loss` · `approx_kl` · `clip_fraction` · `clip_range[_vf]` · `grad_norm` · `n_updates` | the stock PPO step | unitless / loss units |
| `approx_kl_epoch_<k>` · `clip_fraction_epoch_<k>` | one pair per epoch the update ran, `k = 0…n_epochs−1` (fewer after a `target_kl` stop) — each epoch's mean of the SAME per-minibatch numbers the stock pair folds (`gen3_ppo_per_epoch_diag_v1`). ⚠️ stock `approx_kl` is the LAST epoch's mean; stock `clip_fraction` pools every epoch. Detail: [`ppo_step.md`](ppo_step.md) | unitless |
| `scaffolding_gauge` · `scaffolding_rho` · `scaffolding_n` | **RETIRED (P11d)** — the shaped critic vs the win-prob head, a tautology under the win-prob critic (the only critic); no run publishes them. The offline `main.scaffolding_gauge` remains | unitless (rank) |
| `noise_scale[_ratio][_<term>]` · `dose_rate` · `effective_batch` · `grad_accum_steps` · `train_ms` | the step-size controllers | see their sections |

🚨 **`train/explained_variance` is computed on the RAW return arrays** (`rollout_buffer.values` and `returns`).
(Under the deleted PopArt the normalized EV was numerically identical to it — a shared affine map cancels —
so there was never a second "normalized" curve to publish.)

⚠️ **`train/value_target_std` does not exist and is not needed: it is `train/return_std`.** The
value targets ARE `rollout_buffer.returns`. Not renamed — `return_std` is accurate, sits beside its
own `return_mean`/`return_abs_max` family, and dashboards read it.
Likewise **`train/advantage_mean` / `train/advantage_std` are `signal/adv_raw_mean` /
`signal/adv_raw_std`** — the `signal/` group is where the raw pre-normalization advantages are read
(the ONE place they still exist), and duplicating them under `train/` would give two names to one
number.

### What is NOT exported, deliberately

* **A per-team reward or win-rate SERIES.** Owner rule (design_flywheel_tick_tock.md §6b): per-team
  curves are noisy spam. The per-team win-rate table rides `metadata.json`'s `team_win_rates` block
  instead, and `TeamWinRateCallback` has a test that FAILS if anything is emitted to TensorBoard.
* **A reliability histogram bin's COUNT.** `rel_gap_b<k>` publishes NaN below 100 samples, so an
  under-populated bin renders as a hole; adding 10 count tags to say the same thing would double the
  group for no reading.
* **The opponent's identity beyond its CLASS.** Only the `OPP_CLASS_*` integer crosses the env-worker
  pipe, so `_bots` / `_pool` / `_stable` / `_target` are real and finer identity (which heuristic,
  which pool snapshot) is not. (`signal/outcome_entropy_rung`, the one finer split, was deleted with the exploiter ladder, deletion pass L4.)


## Gradient-balance + value-scale diagnostics (`grad_balance.py`)

The dual-head extractor shares ONE transformer trunk between the policy and value heads
(`src/agents/model/CLAUDE.md`); both losses' gradients compete there. When the value loss
dominates (large / unclipped, big-return scale) it **swamps the trunk** and the policy barely
updates — visible before only *indirectly* as suppressed `train/approx_kl` + `train/clip_fraction`
while `train/explained_variance` races ahead. `InstrumentedMaskablePPO.train()` now measures it
**directly** via the pure helpers in `grad_balance.py` (no SB3 / logging coupling → unit-tested in
`grad_balance_test.py`), recorded once per `train()` call through the standard logger → TensorBoard
**and** the launcher TUI (the new scalars ride the generic `MetricsExporterCallback` →
`ipc.send_metrics` path with zero extra wiring; ordering/labels live in `launcher/format.py`).

- **Gradient balance — every head's *pull* on the shared trunk, on ONE common denominator.** Sampled
  on the first eligible micro-batch of a diagnostic update by **read-only** `autograd.grad` probes, each on
  its OWN re-run of the micro-step after the real `loss.backward()` (`probe_forward.py`), against the shared-trunk params. "Shared" =
  `SHARED_TRUNK_PHASES = {embeddings, pokemon_encoder, team_transformer, assembler}` (the allow-list
  is the single source of truth), which **excludes** `cls_pool` (head-private `our_cls`/`their_cls`/
  `value_cls` queries) and both projection heads — only *truly contested* params count. With the
  belief / move / latent / move-latent / win-prob auxiliaries there are now **many**
  competitors, not just value-vs-policy, so **every `grad/*_share` is on the SAME total**
  `T = ‖g_pi‖ + ‖g_vf‖ + Σ‖g_aux‖` — the shares are mutually comparable, **sum to ~1**, and any one
  term crowding out the rest is read off directly. (L1-of-norms — an upper-bound proxy, not a variance
  decomposition, since `‖a+b‖ ≠ ‖a‖+‖b‖` — but the same convention for every term.)
  - `grad/policy_share` + `grad/value_share` — the two RL heads' slices of the **whole** pie (ALWAYS
    present). Each is weighted by the live `ent_coef` / `vf_coef`, so `value_share` is a `vf_coef`
    tuning read — but it now *moves with the aux count* (it is value's slice of the full pie), so prefer
    the aux-independent `value_policy_logratio` below for the pure value/policy balance.
  - `grad/aux_share` (only when ≥1 aux is on) — Σ of all the aux shares, the **total non-RL draw** on
    the trunk: one curve for "are the scaffolds collectively crowding out policy/value".
  - `grad/value_policy_logratio` = `log10(‖g_value‖/‖g_policy‖)` — the **AUX-INDEPENDENT** value-vs-policy
    imbalance (a pure ratio of the two RL norms, unchanged by how many auxiliaries are on), *linear &
    non-saturating* (0 = balanced, >0 = value dominates, <0 = policy dominates, e.g. ≈+1.8 at a 66:1
    swamp). The legible gauge for **watching a `vf_coef` fix land** — it moves linearly toward 0
    where `value_share` would crawl. `vf_coef` is **fixed per run** (recorded in `model_config.json`,
    FATAL to change on resume — it rescales this very gradient; tune on a fresh run; see
    `designs/model/versioning.md` → resume-immutable training hparams).
  - `grad/policy_value_cosine` — scale-invariant (hence `vf_coef`-independent) structural-conflict
    signal: <0 ⟹ the two RL heads pull the trunk in opposing directions.
  - `grad/policy_norm_shared` / `grad/value_norm_shared` — the weighted norms, for absolute context.
  - **Per-aux breakout** (each present only when ITS head is active this minibatch — passed as the
    `aux_terms` dict): `grad/{species_belief, move_belief, move_latent, win_prob}_*`,
    each with `_share` (on the common `T`), `_norm_shared`, and `_policy_cosine` (<0 = that aux fights
    the policy). So the species CE, move BCE, SimSiam latent, move-latent grading and win-prob
    pulls are **attributable individually** (the old combined `belief_share` lump is gone) — watch each
    sit small (~a few %); a spike with a degrading policy → lower THAT term's coef. `win_prob`
    is ≈0 under `read_only` (stop-grad), real under `shaping`.
- **Per-edge-family LIVENESS — `edge/<fam>_weight_norm` + `edge/<fam>_grad_norm`**
  (`edge_family_metrics`, sampled once per `train()` right after the backward so `.grad` is still
  populated; parameters only, so the forward — and therefore the CPU opponent path — pays nothing).
  Every family enters as a ZERO-INIT `Linear(cell → 2·n_heads)`, which means **a family that never
  learns anything is bit-identical in the logs to one that works**: both write zero into the
  attention bias and neither says a word. The v79 `h` (pair-history) family shipped into a
  production run with exactly that blindness, and the only recourse would have been a post-hoc
  ablation at run end.
  - `weight_norm` — how far the map moved off its zero init. **Has it learned anything?**
  - `grad_norm` — how hard the loss is pushing it right now. **Does anything want it to?**
  - Read as a PAIR: both ~0 = genuinely dead (the cell carries nothing the loss can use); weight ~0
    with grad > 0 = still climbing off init (the expected early reading); weight > 0 with grad ~0 =
    converged and contributing. Weight norm alone cannot separate the first two.
  - ⚠️ **Neither is an EFFECT SIZE.** Both scale with the cell's input magnitude, so a family with
    larger-magnitude inputs shows a bigger gradient regardless of usefulness — measured at init on
    the gen-12 config, `h` reads the largest `grad_norm` of all 16 families (0.0100 vs d3's 0.0032),
    which says it is alive and being pushed, **not** that it is the most useful. The per-family
    ABLATION audit remains the only thing that measures importance, and these must never be quoted
    in its place.
- **Per-CELL LIVENESS — `cell/<name>_weight_norm` + `cell/<name>_grad_norm`**
  (`cell_family_metrics`, same window, same backward, same parameters-only cost). The identical gap
  one layer over: the pointer's per-action α cells enter through **ZERO-INIT projections** — deliberately, so that
  ON-at-init is byte-identical to OFF and any measured effect is something the run LEARNED — which means a cell that
  never learns contributes exactly zero to every action logit and looks exactly like one that works ("the behaviour
  did not change" and "the cell never came off zero" must not be the same observation; gen-16's bait-loop run,
  `designs/research_state/bait_loop_hunt.md` §6, is where this became a launch-window check). The cells now are
  `MoveResolutionCell`'s projections, reported as `cell/move_resolution_{move,switch}_*` plus
  `cell/move_resolution_{restored,status}_{move,switch}_*` (the restored facts and the exact status facts, built
  whenever move resolution is since legacy deletion U3 / U1). The four older rows — `switch_branch`,
  `pair_outcome_move`, `pair_outcome_switch`, `conditional_threat` (`SwitchBranchMoveCell`, `PairOutcomeMoveCell`,
  `PairOutcomeSwitchCell`, `ConditionalThreatCell`) — left `CELL_FAMILIES` with their modules in legacy deletion U3
  (config v157); their tags appear only in pre-U3 runs. Read the pair exactly as the edge families' — and under the
  same ⚠️: a parameter magnitude is not an effect size. `CELL_FAMILIES` declares `(metric, extractor attribute,
  projection attribute)` — DECLARED, not duck-typed, so a renamed cell breaks the test rather than going quietly
  unmonitored. Nothing is emitted for a cell that is not built — it is absent from the extractor, and a zero would
  read as "enabled but dead", a different claim. Before 2026-10-14 `CELL_FAMILIES` named no move-resolution row, so
  **an end-state run (every `rb_es_*` run and its forks) logged NO `cell/*` tag at all** — read that gap as "not
  monitored", never as "no cell".
- **Value scale.** From the full rollout buffer: `train/return_mean` / `train/return_std`
  / `train/return_abs_max` (the return `(μ, σ)` + tail) and `train/value_pred_std` (the value head's actual output spread). Watch these to SEE
  the non-stationary value-scale drift (reward annealing / policy improvement) that a static `vf_coef`
  cannot follow. Plus `train/grad_norm` (pre-clip total grad norm, mean over minibatches → grad-clip
  activity).

Cost: **2 partial backward passes on ONE minibatch per `train()` call**, plus **one more per ACTIVE
auxiliary** (species/move/latent/move-latent belief + win-prob → up to ~7 total when every
head is on; each is the `aux_terms` dict's per-term `autograd.grad`) — all on the single sampled
minibatch, negligible vs the `n_epochs × n_minibatches` the loop already runs + trivial NumPy stats. The
probe is a **no-op**
(records nothing) when `shared_trunk_parameters` finds no matching modules (a non-Gen3 policy). **Why
it exists:** to prepare for **reducing `vf_coef`** (and the since-deleted return normalization) — both
target the value→trunk pressure, which can now be tuned to a number instead of inferred. (The
`+INSTRUMENTATION` markers in `instrumented_ppo.py` flag the added lines; the upstream-drift hash check
is unaffected since it hashes only `sb3_contrib.MaskablePPO.train`.)


## What to watch on a WIN-PROB run — the 28-tag dashboard, annotated

> This heading is pinned here by `tb_relevance_test.py`. The training leaf carried a
> one-line-per-tag form until 2026-10-19; the annotated version below is the one home.

PROBABILITY units, which is the era's whole point: the critic, the returns and the head finally share
one scale. Read the run's `🎯 [CRITIC]` startup line first — a `shaped` run's `train/*` value tags are
not comparable with these.

Grouped by the question each answers, **with its currency**. Everything in the first two blocks is in

**Is it getting stronger?** *(win rate / ELO)*
1. `eval/elo` **+ `eval/elo_ci`** — anchored Bradley-Terry, the only cross-run number. Quote the run-END `snapshot_ladder/ladder.json`, never a mid-run node (the newest BT node is systematically inflated).
2. `eval/win_rate_vs_bots` — saturates, so read it as an ALARM: a fall is a regression.
3. `eval/win_rate_vs_pool` — the promotion gate pins it near 0.50; leaving 0.50 is the news.
4. `signal/outcome_win_rate_bots` · `_pool` — the same, REALIZED, per rollout instead of per cycle.
5. `rollout/ep_rew_mean` — under the indicator this IS the training win rate (see the window note above).

**Is the critic HONEST?** *(probability — the era's central claim, and the §4.3 gate's inputs)*
6. **`win_prob/critic_resolution`** — Murphy RES, **HIGHER is better**. The G1 PRIMARY meter of the (retired 2026-10-25) critic gate, whose bar came from the committed baseline artifact.
7. `win_prob/critic_reliability` — Murphy REL, LOWER is better. Miscalibration only.
8. `win_prob/critic_brier` · `critic_skill` — the DEPLOYED value's proper score, and its skill over the base rate.
9. `win_prob/critic_uncertainty` · `critic_base_rate` — the decomposition's context; a skill score without them is unreadable.
10. `win_prob/critic_decomp_residual` — must sit at ≈0, or REL−RES+UNC is not a decomposition of that Brier.
11. `win_prob/ece` · `win_prob/mce` — the HEAD's own calibration: the count-weighted average, and the worst READABLE bin.
12. `win_prob/rel_gap_b0`…`b9` — the SHAPE of the miscalibration. A NaN renders as a hole and means an under-populated bin, never a zero error.
13. `win_prob/start_gap` — the PAIRED episode-start read. **Positive = optimistic at the opening board.**
14. `train/explained_variance` — now EV in P(win) units (the same number in either currency — see below).
15. `win_prob/coverage` — the fraction of rows carrying a label. A fall here invalidates every line above it.

**Is the OPTIMIZATION healthy?** *(unitless)*
16. `train/approx_kl` — the KL controller's input (the LAST epoch's mean; `train/approx_kl_epoch_<k>` is the per-epoch curve).
17. `train/learning_rate` · **`train/dose_rate`** — the step size, and the quantity that predicts collateral.
18. `train/clip_fraction` — how much of the surrogate is at the clip bound.
19. `train/grad_norm`.
20. **`grad/value_policy_logratio`** — value-vs-policy pull on the shared trunk, aux-independent. Now that the BCE IS the critic, this is the `--vf-coef` gauge.
21. `grad/policy_share` · `value_share` · `aux_share` — the trunk partition (corrected this pass; see the GIGO note).
22. `train/noise_scale_ratio_policy` — read BESIDE `train/noise_scale_ratio`, never alone.
23. `signal/adv_raw_mean` **as a ratio to** `signal/adv_raw_std` — a systematically mis-centred critic; the no-harm watch.

**The G7 KILL condition, and the GIGO guards** *(the two that must read an exact number)*
24. **`rollout/ep_len_mean`** — a PRIMARY endpoint, not a monitored one. A `[0,1]` critic cannot represent "a timeout is worse than a loss", so stalling is this era's registered failure mode.
25. **`signal/draw_rate`** — the same failure as a rate.
26. **`reward/untracked_abs_mean` must read exactly 0.0.** Anything else means the startup composition census and the reward folds disagree.
27. **`train/return_abs_max` must read exactly 1.0.** A departure means the reward stream is not the win indicator the mode's `V = P(win)` identity rests on.
28. `time/fps` — the run is still moving.

**What to read when the contested split is ABSENT:** on a run whose margin has no spread the whole
`contested_*` family is now gated off rather than duplicated, so the contested-vs-blowout question
is answered offline by `python -m main.scaffolding_gauge --reliability --reliability-reweight`
(which stratifies bot vs pool sentinel, where the head's bias FLIPS SIGN). ⚠️ A run started before `gen3_obs_margin_unconditional_v1` carries the
degenerate margin AND, if it also predates the gate, the duplicate tags — read them as absent.

## From the training leaf (moved 2026-10-10)

> These sections headed `src/agents/training/CLAUDE.md` until its 2026-10-10 cleanup; moved here as they
> stood (minus statements verified FALSE). Where an earlier section of this doc says the same in more
> detail, both are current; fix both in the same pass.

### TensorBoard export census — every scalar, and its CURRENCY

> 🔒 **Two anchors in this file are PINNED** by
> `tb_relevance_test.py::test_the_census_table_carries_an_era_column`: the string
> `gen3_tb_relevance_v1` and the heading *What to watch on a WIN-PROB run*. Keep both.

**THE FIRST QUESTION ABOUT ANY SCALAR HERE IS WHAT UNIT IT IS IN**, because this trainer runs
value quantities in **three different currencies at once** (a fourth, PopArt-normalized, left with PopArt) and two of them look like floats:

| currency | is | who is in it |
|---|---|---|
| **RAW REWARD** | the units the terminal's victory value (a constant, 1.0) is in, undiscounted | every `reward/*` term |
| **RAW SHAPED RETURN** | `Σγᵏr` in raw-reward units | `train/return_*`, `rollout_buffer.{values,returns}`, `train/explained_variance` |
| **PROBABILITY** | `[0, 1]`, outcome units, undiscounted | every `win_prob/*`, `eval/win_rate_*` |
| ⚠️ **PROBABILITY, under the win-prob critic (the only critic)** | the same `[0,1]`, but it is now ALSO what `rollout_buffer.values` / `returns` / `train/explained_variance` are in | the row above **plus** `train/return_*`, `train/explained_variance`, `train/value_loss` (raw) |

⚠️ **A number is only comparable to another number in the SAME currency.** PopArt (and with it the
`popart/*` tags and the normalized-return currency) was DELETED (deletion pass L1, config v131), so
`train/value_loss` is raw in every run; `designs/learning/popart_value_scale_and_currencies.md` is the
historical background for old traces.

🚨 **The win-prob critic (the only critic) COLLAPSES the currencies into one, which changes what several tags
MEAN without changing their names** (`gen3_winprob_critic_mode_v1`). The reward is the terminal WIN
INDICATOR and `V(s) = sigmoid(win_head logit)` — so `train/return_mean` reads a
win RATE, `train/value_loss` is an MSE in probability units (a diagnostic; its term is
dropped from the loss) and `train/explained_variance` is EV in the P(win) currency. **A `winprob`
run's `train/*` value tags are not comparable with a `shaped` run's**, and nothing in the tag names
says so — read the run's `🎯 [CRITIC]` startup line first. The one tag that IS comparable across
the two is the `win_prob/` family, which was in probability units all along.

**ERA RELEVANCE — a tag whose SOURCE is absent is not emitted (`gen3_tb_relevance_v1`).** The
The win-prob critic (the only critic) era changes no tag NAME but removes the SOURCE behind several of them, and the
recorders kept publishing — flat constants and byte-identical duplicates a reader cannot tell from
a measurement. Classified from the live arm's own tfevents (216 tags): **166 LIVE · 31 NOISE, all
now GATED · 19 REDUNDANT · 0 DEAD**, plus ~48 correctly-silent CONDITIONAL ones. 🚨 **The gate is
on the SOURCE, never on the value**, so a shaped run's tag set stays byte-identical and a dead
source leaves a GAP rather than a confident number. ⚠️ **A run pinned before
`gen3_obs_margin_unconditional_v1` carries a degenerate `win_margin`** — read its whole
`win_prob/*contested*` family as absent.

#### What to watch on a WIN-PROB run — the 28-tag dashboard

The first two blocks are in PROBABILITY units, which is the era's whole point. Read the run's
`🎯 [CRITIC]` startup line first — a `shaped` run's `train/*` value tags are not comparable with
these. Each tag's currency and reading rule: the topic doc.

**Is it getting stronger?** `eval/elo` + `eval/elo_ci` (the only cross-run number) · `eval/win_rate_vs_bots` (saturates — read a FALL as an alarm) · `eval/win_rate_vs_pool` (pinned near 0.50 by the gate; leaving it is the news) · `signal/outcome_win_rate_bots` · `_pool` · `rollout/ep_rew_mean`.

**Is the critic HONEST?** **`win_prob/critic_resolution`** (the G1 PRIMARY meter, HIGHER is better) · `critic_reliability` · `critic_brier` · `critic_skill` · `critic_uncertainty` · `critic_base_rate` · `critic_decomp_residual` (must sit at ≈0) · `win_prob/ece` · `mce` · `rel_gap_b0…b9` (a NaN bin is a HOLE, never a zero error) · **`win_prob/start_gap`** (the PAIRED episode-start read; **positive = optimistic at the opening board**) · `train/explained_variance` · `win_prob/coverage` (a fall here invalidates every line above it).

**Is the OPTIMIZATION healthy?** `train/approx_kl` · `train/learning_rate` + **`train/dose_rate`** · `clip_fraction` · `grad_norm` · **`grad/value_policy_logratio`** · `grad/{policy,value,aux}_share` · `train/noise_scale_ratio_policy` (read BESIDE `train/noise_scale_ratio`, never alone) · `signal/adv_raw_mean` **as a ratio to** `adv_raw_std`.

**The G7 KILL condition and the two GIGO guards.** **`rollout/ep_len_mean`** and **`signal/draw_rate`** are PRIMARY endpoints, not monitored ones — a `[0,1]` critic cannot represent "a timeout is worse than a loss", so stalling is this era's registered failure mode. **`reward/untracked_abs_mean` must read exactly 0.0** (the startup composition census and the reward folds agree) and **`train/return_abs_max` must read exactly 1.0** (the reward stream IS the win indicator the `V = P(win)` identity rests on). Plus `time/fps`.

**What to read when the contested split is ABSENT:** the family is gated off rather than duplicated
on a spread-free margin, so the contested-vs-blowout question is answered offline by
`python -m main.scaffolding_gauge --reliability --reliability-reweight`.

### Gradient-balance + value-scale diagnostics (`grad_balance.py`)

The dual-head extractor shares ONE transformer trunk between policy, value and a dozen auxiliaries,
and all of their gradients compete there. A read-only `autograd.grad` probe on ONE micro-batch per
diagnostic `train()` (one own forward per term, `grad_balance_metrics_fresh`) measures each head's pull **on one common denominator**, so every
`grad/*_share` sums to ~1 and any term crowding out the rest is read directly. "Shared" is the
DECLARED `SHARED_TRUNK_PHASES` allow-list — it excludes `cls_pool` and both projection heads, so
only truly contested params count.

**`grad/value_policy_logratio` is the gauge to read** (`log10(‖g_value‖/‖g_policy‖)`, 0 = balanced)
— it is AUX-INDEPENDENT, where `grad/value_share` moves with how many auxiliaries are on. It is
also what `--vf-coef`'s startup announcement quotes rather than recomputing.
⚠️ **`edge/<fam>_*` and `cell/<name>_*` liveness are NOT effect sizes** — every family and cell
enters ZERO-INIT, so a dead one is bit-identical in the logs to a working one; read `weight_norm`
and `grad_norm` as a PAIR, and only an ablation measures importance.
**Full detail — in [`designs/training/telemetry_scalars.md`](telemetry_scalars.md).**

### The SCAFFOLDING GAUGE — OFFLINE ONLY: `python -m main.scaffolding_gauge` (the in-training `train/scaffolding_*` was RETIRED, P11d)

🚨 **THE IN-TRAINING SCALAR IS GONE; THE OFFLINE CLI READS OLD SHAPED RUNS.** The gauge measured the divergence between
TWO readouts — the shaped critic V and the win-prob head. Under the win-prob critic (the only critic) there is one: V is
`sigmoid(win_prob_logit)`, so a rank gauge between them is a tautology (rho 1, gauge 0) and it published exactly that on
every run. `scaffolding.live_gauge_metrics`, `_same_ordering`, `ppo.py`'s paired epoch-0 reads and `metrics_export`'s publish
are deleted; the offline math (`rank_gauge`, `affine_gauge`, `gauge_slice`, `constancy_row`, `reliability_table`,
`spearman_rho`, `cluster_bootstrap_ci`) and the CLI stay for what reads them (`main/ops/*`, `stats.py`, the
win-prob calibration read). Read the CLI on an archived shaped run; do not read it as a scaffolding measurement of a
terminal-only run, which has no scaffolding to measure.

**Full detail — every flag, gate, measurement and hazard — is in [`designs/training/telemetry_scalars.md`](telemetry_scalars.md).**
