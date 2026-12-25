# Throughput levers, 2026-12-24: the ranked plan, what was built on the CPU, and the GPU cells that confirm it

The goal is self-play training several times faster on the one RTX 3080 Ti, as the precondition for a much larger
run. This folder is the record of one CPU-only unit (COOL held the card): the plan, the levers built behind
flags, their CPU evidence, and the exact GPU cells for the gap after COOL. Nothing here was run on a GPU, and
**no CPU figure below is a GPU figure**.

## 1. Where a cycle goes (MEASURED, `rb_x26_s2601`, the review of 2026-12-24 §2.3)

A 72.1 s cycle of 98,304 decisions: update 42.1 s (1.1 s fixed + ten passes of 4.1 s), collection 26.7 s (GPU wait
16.2 s, Rust core 6.4 s, Python glue 2.8 s), everything else 3.3 s. 1,364 decisions a second.

## 2. The ranked plan

Every cycle figure is ARITHMETIC on those measured parts, not a measured cycle. RESULTS-NEUTRAL means the same
data and the same maths within the stated tolerance; RECIPE CHANGE means it needs its own read before any run
adopts it.

| # | lever | class | expected on a cycle | evidence | risk | state |
|---|---|---|---|---|---|---|
| 1 | **advantage filter**, top quarter (`--adv-filter-fraction 0.25`) | RECIPE CHANGE | update 42.1 → about 11.4 s at ten passes: ×1.74; with two passes ×2.2 | Ataraxos (2.5 times cheaper iteration; its ablation costs strength) and the Generals.io agent (150 to 250 Elo ahead at equal wall clock, level per frame). Both rank by absolute advantage over the whole batch, keep a quarter, compute every loss term on the kept rows and do not reweight | the critic trains only on rows that surprised it; KL and clip fraction are read on the kept rows, so the rate the KL controller settles at may move | **built, default off** (§3b) |
| 2 | **fewer passes** (`--n-epochs 2`) | RECIPE CHANGE | ×1.83 | the per-pass split is MEASURED; Q5-N (five passes at matched steps, 50M) was not ahead and stopped; X44 (matched GPU wall) is registered and unread | sample efficiency | flag exists |
| 3 | **more battles per batch** (`--n-envs 1024 --n-steps 96`) | RECIPE CHANGE (rows are staler) | collection 26.7 → 19.1 s; with 1 and 2 about ×2.8 | the 2026-10-19 cell `c_n1024`: 5,220 env steps/s against 3,507, GPU wait 16.2 → 6.4 s a rollout | the update's fit on 12 GB is unverified; X46 unread | flags exist |
| 4 | **T2 buckets `8,16,64,256`** | near-neutral (served log-probs move by a median 7e-6) | ×1.095, READ on an fp32 cycle | `t2_buckets_x77_2026-12-18` | K9(b) over a full run and the bf16 read are open | flag exists |
| 5 | **cheaper bias-map writes** (`--edge-bias-assembly blocks`) | RESULTS-NEUTRAL (bit-identical eager) | GPU UNMEASURED: nothing to about a tenth of the update | §3 | the compiled R1 gate on the card has not judged it | **built, default off** (§3) |
| 6 | **overlap collection** (`--overlap-collect`) | RECIPE CHANGE | ×1.116 READ at ten passes; it hides collection behind the update, so it shrinks as 1 and 2 shorten the update | `tput_2026-12-18`, X14-P PROMOTE on a light screen | stale rows, decoupled PPO | flag exists |
| 7 | **bf16 inference** | RECIPE CHANGE: it changes the behaviour policy's numbers, and K9(b) compares fp32 with fp32 today | ×1.02 to ×1.04 (ESTIMATE): the 64-row opponent calls are launch-bound, not arithmetic-bound | the update's bf16 gain was 22.5 %, on 2,048-row batches | K9(b)'s bars need re-deriving; X19 registered and unread | not built |
| 8 | **one stacked forward for the pool** (`--t2-grouped-opponents`) | results-neutral at fp32 reassociation | READ: 11 % slower at production's buckets, 4 to 5 % ahead at finer ones; at most about ×1.06 over lever 4, less at 1,024 battles | `tput_2026-12-18` §2 | +1.0 GiB, a longer cold start | built 2026-10-19, not adopted |

**The honest total.** ×2.2 from levers 1 and 2, about ×2.8 with 3, a little over ×3 with 4 to 7. The floor on
this network is under ×5 (the review's §2.5). Every large factor is a recipe change.

## 3. Lever 5, built: the edge bias assembled by blocks

`EdgeBias.forward` adds 17 families into the dense attention bias `[B, 4, 64, 64]` with one in-place slice write
per family and direction. In eager autograd each write's backward is a `CopySlices` node that clones the whole
bias gradient (134 MB at 2,048 rows). `--edge-bias-assembly blocks` queues the same writes in the same order and
builds the bias once with `torch.cat` (`team_transformer.assemble_blocks`). The learner only; default `slices`.

**Equality.** Bit-identical in eager mode: values and every gradient on random blocks and on `EdgeBias` with every
family on; the K9 learner golden's whole production update and its fp32 opt-out reproduce their recorded bytes
under `blocks` (`src/agents/model/edge_bias_assembly_test.py`).

**CPU benchmark** (`python -m agents.model.edge_bias_assembly_benchmark`; eager, fp32, one torch thread, nice 19
on the agent cores, interleaved arms; load average 15 to 18 on 6 threads, so the thread's CPU time is the figure
and the wall clock is beside it). Raw: [`result/`](result/).

| read | `slices` | `blocks` | ratio |
|---|---:|---:|---:|
| one micro-step at 2,048 rows, forward + backward, CPU time (4 repeats) | 31.4 s | 22.7 s | **0.72** |
| its backward | 18.1 s | 9.1 s | 0.51 |
| its forward | 13.3 s | 13.4 s | 1.00 |
| the same micro-step, wall clock | 64.0 s | 39.2 s | 0.61 |
| `EdgeBias` alone at 2,048 rows, CPU time | 9.01 s | 0.32 s | 0.035 |
| one micro-step at 256 rows, CPU time (9 repeats) | 2.09 s | 1.98 s | 0.95 |

**What the compiler already does** (CPU Inductor, torch 2.8, `EdgeBias` alone, B = 2, counted in the generated
code): under `slices` the compiled graphs keep 13 full-size `[B, 4, 64, 64]` buffers (2 forward, 11 backward) of
the 48 the eager graph copies; under `blocks` they keep 1. `blocks` also compiles in 11 s against 43 s. So the
compiler removes about three quarters of the copies by itself, and `blocks` removes the rest. Whether Inductor
makes the same choices for CUDA is UNVERIFIED. If it does, 12 fewer buffers of 134 MB a micro-step is about 3 GB
of memory traffic, an ESTIMATE of 5 to 12 ms of an 86 ms micro-step.

## 3b. Lever 1, built: the advantage filter (`--adv-filter-fraction K`, default 1.0 = off)

Built as the two sources publish it (Ataraxos §S3.4 and Table S7; the Generals.io agent §V-E, both read in full):
the advantages are normalised over the whole rollout, rows are ranked by absolute value, the top fraction is kept
in whole micro-batches, every loss term is computed on the kept rows only, the micro-batch size is unchanged and
nothing is reweighted. Ataraxos also drops rows under |advantage| 0.01; that floor is not built (one lever).
Mechanics and the rules for reading a filtered run: `designs/training/ppo_step.md` "The advantage filter".

**What the tests pin** (`src/agents/training/instrumented_ppo_adv_filter_test.py`, CPU):

| what must hold | how it is pinned |
|---|---|
| the selection | the kept rows are the top fraction by rollout-normalised \|advantage\|, either sign; whole micro-batches; ties keep the earliest rows; the advantages are never written |
| value targets | every served row carries its own stored return, value, behaviour log-prob, action, mask and observation, in all three device-batch modes; after a real update the buffer's arrays are byte-identical |
| KL and clip fraction | the logged values equal the means over the micro-batches trained (16 kept rows each on the golden), per pass and pooled; nothing is divided by dropped rows |
| the learning-rate controller | it folds that same `train/approx_kl` into its EMA unchanged |
| whole-rollout statistics | `train/explained_variance` and `signal/*` are still over every row |
| the minibatch shape | optimizer steps taken equal the dose block's count; a shape with no full accumulation group is refused with the fix named |
| compile | a filtered run's R1 static (own normalisation off) with the gate's pre-normalised fixture rows is the unfiltered R1 on the same rows: loss within 1e-5, gradient within 1e-4 |
| off is today | at 1.0 the K9 golden update reproduces its recorded bytes and the selection code never runs |

**The same R1 static has already run on the card**: X14's decoupled update also turns R1's own normalisation off,
and its two ON arms ran compiled on 2026-12-18 with K9(b) PASS at arm end (`tput_2026-12-18` §3). The filter adds
no new compiled path; `u_filter25` still has to show its own gate verdict.

**What a CPU probe could and could not size** ([`adv_filter_cpu_probe.py`](adv_filter_cpu_probe.py), the K9
golden's 64 rows, an untrained network, K = 0.5; [`result/adv_filter_cpu_probe.json`](result/adv_filter_cpu_probe.json)):

- the policy's own movement on the taken action after one update was 0.0031 on kept rows against 0.0036 on
  dropped rows (unfiltered control: 0.0049 against 0.0059), so this sample does NOT show kept rows moving more;
- the kept rows' mean return sat 0.031 below the rollout's (0.361 against 0.392) and their mean |advantage| was
  1.6 times the rollout's;
- the critic's selection effect on win labels cannot be measured on these rows: all 64 are losses.

**The filter through the real trainer** (the CPU smoke, `train_rl_agent.py --debug --steps 10000
--adv-filter-fraction 0.25 --batch-size 256`: a fresh network, five updates of 2,048 real Rust-core rows, 512 kept;
[`result/adv_filter_smoke.json`](result/adv_filter_smoke.json)). It ran to completion with the filter's tags on
every update. A sizing read of the mechanism, not an effect size:

| update | kept rows' mean \|z\| against the rollout's | kept minus rollout, mean return | win-label mean, kept against rollout |
|---|---|---:|---|
| 1 | 1.60 against 0.67 | −0.121 | 0.070 against 0.036 |
| 2 | 1.38 against 0.49 | +0.076 | 0 against 0 |
| 3 | 0.46 against 0.18 | +0.015 | 0.084 against 0.050 |
| 4 | 1.40 against 0.57 | −0.021 | 0.055 against 0.030 |
| 5 | 1.31 against 0.44 | +0.061 | 0.180 against 0.067 |

So the selection is doing what it says (the kept quarter carries 2.4 to 3.0 times the rollout's mean |z|), and **the
critic's selection effect is visible on real rows**: this network loses most games, a win is the surprise, and the
kept quarter's win-label mean is 1.7 to 2.7 times the rollout's in the four updates that had a win. The value
loss of a filtered run is trained on that shifted sample.

**A shape the smoke caught.** Its first run kept EVERY row: `--debug`'s 2,048-row update is one 2,048-row
micro-batch and the kept count is at least one micro-batch, so the run trained unfiltered while logging
`adv_filter/kept_fraction` 1. That shape is now refused at launch and at the first update (`adv_filter.check_shape`,
exit 3); the second smoke above types `--batch-size 256`.

**The critic's selection effect, by argument** (INFERRED, not measured). Take a calibrated critic and an
advantage close to outcome minus prediction. A state the critic calls 0.9 produces an advantage of +0.1 when won
and −0.9 when lost, so a magnitude cut keeps its losses and drops its wins: on kept rows the loss-minimising
prediction for that state is below 0.9. A calibrated critic is therefore not a fixed point of the filtered value
loss; the pull is toward 0.5 on confident states. Our advantage uses λ = 0.8, which weakens the link to the final
outcome and does not remove it. Neither paper corrects for it and both report gains; whether it costs us
calibration (which search and the eval meters read) is what X78's held-out calibration guard is for.

## 4. The GPU cells (the gap after COOL; at most 30 minutes in all)

[`gpu_cells.sh`](gpu_cells.sh) runs the suite's update phase with one thing added to the argv. One lease, the
trainer cores, nice 0. Checked on the CPU: each cell's argv resolves like a launch and builds the suite's learner
with the flag applied, and one whole cell with both flags (`QUICK=1 ... u_filter25_blocks`) ran to `status: ok`
at the suite's tiny shapes (finding 5).

| cell | adds | reads | minutes |
|---|---|---|---:|
| `u_base` | nothing: production, bf16 | the reference (the review's cell 1 at the same commit serves instead) | 6 |
| `u_blocks` | `--edge-bias-assembly blocks` | `train.marginal_epoch_s` against `u_base`, `gate.verdict`, peak memory | 6 |
| `u_filter25` | `--adv-filter-fraction 0.25 --grad-accum-steps 12` | seconds per pass on 12 of 48 micro-batches (expected about a quarter of `u_base`'s 4.1 s plus the selection), `gate.verdict` of R1 with its normalisation off, peak memory | 6 |
| `u_filter25_blocks` | both | whether the two savings stack | 6 |

```bash
# under the GPU lease, in a worktree at the commit to read:
designs/research_state/measurements/tput_2026-12-24/gpu_cells.sh ~/gen3ai_archive/tput_2026-12-24 \
    u_base u_blocks u_filter25 u_filter25_blocks
```

24 minutes for the four; 18 if the review's cell 1 serves as `u_base`. Not in this list because they need no new
build and are sized already: collection at 1,024 battles (`c_n1024`, 2026-10-19) and the bucket set
(`t2_buckets_x77_2026-12-18`). bf16 inference has no cell: nothing to run until a server flag exists (finding 3).

**What `u_filter25` decides.** Only the cost: it turns §2's arithmetic for lever 1 into a measurement and shows
the R1 gate passing on the card. Strength is X78's read (`EXPERIMENT_BACKLOG.md` TP-4), which is not registered.

**The rule for lever 5.** Adopt `blocks` for the next fresh run if `u_blocks` passes the R1 gate and its
`marginal_epoch_s` is at least 2 % under `u_base`'s (the 2026-10-19 cells repeat to 0.6 %). If the gate refuses
it or the saving is under 2 %, delete the flag and `assemble_blocks`.

## 5. FINDINGS

1. **The box was busy for every CPU timing**: load average 15 to 21 on 16 threads, three physical agent cores
   shared with a Foul Play read and other agents. Wall-clock ratios moved by tens of percent between repeats; the
   benchmark therefore records the thread's CPU time beside the wall clock, and the table quotes the CPU time.
2. **The GPU share of the bias writes is still UNMEASURED.** §3's compiler count is structure on the CPU
   back end, not a GPU timing.
3. **bf16 inference is not results-neutral** and was not built: T2 serves fp32 and K9(b) judges fp32 against
   fp32, so a bf16 server needs its bars re-derived and X19's paired read.
4. **The stacked pool forward was not rebuilt.** The existing one already compiles its `vmap` away; its loss at
   production's buckets is padding (24 declared slots at the fullest slot's bucket), which a batched-matmul
   rewrite would not change.
5. **A `QUICK=1` cell needs the long lane.** The suite's CPU code path at tiny shapes takes about 13 minutes at
   nice 19 on the shared agent cores (its first `train()` alone took 6); a first attempt in the ten-minute short
   lane was stopped by the lane's limit (exit 88). `u_filter25_blocks` then ran to completion under a run bound
   (784 s, exit 0). `u_base`, `u_blocks` and `u_filter25` were not run whole: their argv was resolved and built
   into the suite's learner instead. A CPU cell's timings mean nothing and none is quoted.
6. **The filter's effect on the KL the controller reads is UNMEASURED.** The golden's stored behaviour log-probs
   are not this learner's, so its logged KL carries a fixed mismatch and cannot size it; §3b's probe measured the
   policy's own movement instead and found no excess on kept rows in 64 rows of an untrained network.
7. **The critic's selection effect is measured only on a fresh network's smoke** (§3b: the kept quarter's
   win-label mean 1.7 to 2.7 times the rollout's). Its size on a trained policy, and whether it costs
   calibration, are unmeasured. The filter reports it every update (`adv_filter/return_mean_kept_minus_all`,
   `adv_filter/win_label_kept_minus_all`).
8. **Belief, intent and ride-along heads also train on the kept rows only**, as the published form implies. The
   belief targets do not depend on the advantage, but the states they are trained on become the decisive ones.
   Ataraxos trains its belief network separately on unfiltered rows.
9. **A filtered arm must type its accumulation.** Production's `--grad-accum-steps 32` exceeds the 12 kept
   micro-batches and is refused at launch; 12 gives one optimizer step a pass on 24,576 rows, 6 gives two.
   Either differs from production's two steps a pass on 65,536 and 32,768 rows, so the dose of a filtered arm is
   its own (`python -m main.dose` counts it on the kept rows).
10. **`src/agents/model/compile_regions.py` is at 1,998 lines** against the 2,000-line bound (it was 1,997). The
    filter's branch in the gate's advantage builder was cut to one import and one call to stay under it; the next
    change to that file has to decompose it.
