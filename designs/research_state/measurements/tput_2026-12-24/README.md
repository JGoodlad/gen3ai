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
| 1 | **advantage filter**, top quarter (`--adv-filter-fraction 0.25`) | RECIPE CHANGE | update 42.1 → about 11.4 s at ten passes: ×1.74; with two passes ×2.2 | Ataraxos (2.5 times cheaper iteration; its ablation costs strength) and the Generals.io agent (150 to 250 Elo ahead at equal wall clock, level per frame). Both rank by absolute advantage over the whole batch, keep a quarter, compute every loss term on the kept rows and do not reweight | the critic trains only on rows that surprised it; KL and clip fraction are read on the kept rows, so the KL controller settles at a lower rate | being built: this unit's next commit |
| 2 | **fewer passes** (`--n-epochs 2`) | RECIPE CHANGE | ×1.83 | the per-pass split is MEASURED; Q5-N (five passes at matched steps, 50M) was not ahead and stopped; X44 (matched GPU wall) is registered and unread | sample efficiency | flag exists |
| 3 | **more battles per batch** (`--n-envs 1024 --n-steps 96`) | RECIPE CHANGE (rows are staler) | collection 26.7 → 19.1 s; with 1 and 2 about ×2.8 | the 2026-10-19 cell `c_n1024`: 5,220 env steps/s against 3,507, GPU wait 16.2 → 6.4 s a rollout | the update's fit on 12 GB is unverified; X46 unread | flags exist |
| 4 | **T2 buckets `8,16,64,256`** | near-neutral (served log-probs move by a median 7e-6) | ×1.095, READ on an fp32 cycle | `t2_buckets_x77_2026-12-18` | K9(b) over a full run and the bf16 read are open | flag exists |
| 5 | **cheaper bias-map writes** (`--edge-bias-assembly blocks`) | RESULTS-NEUTRAL (bit-identical eager) | GPU UNMEASURED: nothing to about a tenth of the update | §3 | the compiled R1 gate on the card has not judged it | **built, this commit** |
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

## 4. The GPU cells (the gap after COOL; at most 30 minutes in all)

[`gpu_cells.sh`](gpu_cells.sh) runs the suite's update phase with one thing added to the argv. One lease, the
trainer cores, nice 0. Checked on the CPU: each cell's argv resolves like a launch and builds the suite's learner
with the flag applied. A whole `QUICK=1` cell did not finish on the busy box (finding 5).

| cell | adds | reads | minutes |
|---|---|---|---:|
| `u_base` | nothing: production, bf16 | the reference (the review's cell 1 at the same commit serves instead) | 6 |
| `u_blocks` | `--edge-bias-assembly blocks` | `train.marginal_epoch_s` against `u_base`, `gate.verdict`, peak memory | 6 |

```bash
# under the GPU lease, in a worktree at the commit to read:
designs/research_state/measurements/tput_2026-12-24/gpu_cells.sh ~/gen3ai_archive/tput_2026-12-24 u_base u_blocks
```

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
5. **A `QUICK=1` run of a cell was not completed.** The suite's CPU code path at tiny shapes was still inside its
   first `train()` after ten minutes at nice 19 on the shared agent cores and was stopped by the short lane's
   limit (exit 88). What was checked instead is the part this unit changed: the cell's argv resolves and reaches
   the suite's learner (`blocks` set on its `EdgeBias`). The rest of a cell is the frozen suite, unchanged.
