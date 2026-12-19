# X14 — overlap collection with the update: the build's measurements and the GPU A/B command (2026-10-19)

**What was built:** `--overlap-collect` (default OFF, `gen3_overlap_collect_v1`). The design and every hazard are in
[`../../../training/rust_collector.md`](../../../training/rust_collector.md) "Overlap (X14)". This folder holds what
could be measured WITHOUT the GPU (no lease when it was built; X34 held the card) and the A/B command for a GPU
window. **The throughput A/B of §3.1 has since RUN: ×1.116 wall fps on 2026-12-18
([`../tput_2026-12-18/README.md`](../tput_2026-12-18/README.md) §3; ×1.127 in the 2026-10-21 battery, unpinned). The
learning read of §3.2 has had its two-seed PILOT (2026-12-19, a light screen: PROMOTE); its eight-seed stage is NOT RUN.** Nothing in THIS folder was run on the GPU, nothing was written under `models/`
or `data/`. CPU work ran under rule 5b
(`nice -n 19 taskset -c 5-7,13-15 scripts/ops/mem_cap.sh`, `CUDA_VISIBLE_DEVICES=""`).

## 1. The evidence the design rests on (read-only TensorBoard reads, `python -m main.ops.tb_read`)

| quantity | X26 (`rb_x26_s2601`, last 30 updates at ~380M) | X34 toy (`rb_toy_ent_s4002_deep`, last 20–30 at ~139M) |
|---|---|---|
| `train/train_ms` (update) | 42,159 | 9,229 |
| `rollout/collect_ms` | 28,812 | 10,501 |
| max hideable share of the cycle, min(update, collect) / (update + collect) | ≤ 41 % | ≤ 47 % |
| `staleness/probe_age_1_approx_kl` (one-version-old rows vs μ, at an update's start) | 0.0163 | — |
| `staleness/probe_age_1_clip_frac` (outside the 0.15 band before any step) | 0.225 | — |
| `staleness/rows_age_1_share` today (serial) | 0.076 | — |
| `train/approx_kl` (last epoch) / KL controller target | 0.0183 / 0.01 (factor 2) | — |
| `behaviour/probe_forward_ms` (the learner's eager fp32 forward, 2,048 rows) | 338 | 16.8 |
| `lifecycle/cuda_update_peak_reserved_mib` | 8,304 | 1,880 |
| policy state dict (from a checkpoint's `policy.pth`) | 11,670,103 values = 44.5 MiB (with the ride-along heads) | 3,121,590 = 11.9 MiB |

What follows from it:

- **Plain PPO on overlapped rows would be confounded.** One-version-old rows already start an update at KL 0.016 vs
  μ (above the controller's 0.01 target) with 22.5 % outside the clip band. With EVERY row that old, the KL→LR
  controller, which reads `train/approx_kl` against μ, would cut the rate for a lag it cannot remove. So the update
  under overlap is DECOUPLED PPO: the clip and the KL are centred on π_prox, the update's starting policy, and a
  truncated importance weight min(π_prox/μ, 2) multiplies the advantage.
- **π_prox comes from T2, not the learner.** The learner's eager forward costs 338 ms per 2,048 rows on X26, i.e.
  ≈ 16 s per 98,304-row update. T2's trainee slot holds exactly the learner's weights at each fill, and it is the
  function μ was served by. Its cost on the card is UNMEASURED (ESTIMATE 2–5 s per update; §2.1).
- **Memory.** Three policy copies (two snapshot slots + a swap scratch): 134 MiB at X26's policy and 36 MiB for the
  toy, against update peaks of 8,304 / 1,880 MiB on the 12 GB card. There is no second row buffer: the buffer under
  training and the arena under collection both exist in a serial run. **It fits.**

## 2. CPU mechanics (`cpu_mechanics.py` → `result/cpu_mechanics.json`)

The production policy (perturbed fresh) on the real env core, T2 eager on the CPU, 8 envs, 256-row updates,
micro-batch 128, 4 epochs, 6 rollouts; one arm per subprocess; arms alternated ABBA. **This measures the
MECHANICS (threads, the replay, the GIL), not the GPU gain**: on the CPU the worker's T2 forwards and the learner
share the same three agent cores, so the overlap mostly trades one CPU job for another.

### 2.1 Results (`read_cpu_mechanics.py` → `result/cpu_mechanics_summary.txt`; load average 17–19 on 16 threads, so CPU-STARVED)

Medians over the updates after the first two:

| arm | decisions / s | update (`train/train_ms`) | exposed collection (`rollout/collect_ms`) | worker play | join wait | π_prox pass (T2, eager CPU) | peak RSS |
|---|---|---|---|---|---|---|---|
| OFF rep 0 / rep 1 | 10.2 / 10.7 | 28.2 / 22.4 s | 14.3 / 15.9 s | — | — | — | 1,485 / 1,478 MiB |
| ON rep 0 / rep 1 | 7.9 / 9.0 | 24.2 / 22.8 s | 11.0 / 8.4 s | 14.2 / 10.6 s | 0.009 ms | 9.6 / 7.5 s | 1,572 / 1,587 MiB |

The ON arm's mechanics:
- importance weights mean 0.9997, normalised ESS 0.977;
- KL(μ → π_prox) 0.0112 per update of lag;
- `train/approx_kl`, now centred on π_prox, 0.0134;
- the snapshot judge's max |Δ log π| on judged rows 6.0e-7;
- the two ON reps are BIT-IDENTICAL in every learning read (deterministic).

What it says:
- **The mechanics work.** The worker finished inside every update (join wait ≈ 0), so the whole play was hidden. The
  replay, the fill and K9(b) under the snapshot were exact.
- **On the CPU, overlap is SLOWER per decision (−15 %).** Two reasons: the "GPU" work (T2's forwards, the update)
  runs on the same three CPU cores, so nothing is really freed; and the π_prox pass is one more trainee forward over
  the whole buffer, which on an eager CPU T2 costs about as much as the rollout's own trainee inference. **This is
  NOT a proxy for the card.**
- **The π_prox pass is the overlap's own exposed cost.** It is one T2 forward over the 98,304 rows, in the exposed
  half of the cycle. On the GPU it is UNMEASURED: ESTIMATE 2–5 s per update (the trainee's share of X26's 16.7 s of
  per-rollout inference wait), against ≤ 29 s hidden. The A/B reads it as `overlap/prox_forward_ms`.
- **Memory.** +90–110 MiB of peak RSS on the CPU (76 MiB of it the three policy copies at this fixture's policy).
  No second row buffer.

## 3. The GPU A/B

### 3.1 The throughput read — RUN 2026-12-18 (×1.116; [`../tput_2026-12-18/`](../tput_2026-12-18/README.md) §3)

The command below is the recipe as written. Run it with `--behaviour-check warn` (finding 13) and with the launcher
under `taskset -c "$(python -m utils.core_split trainer-cpus)"`: the launcher does not pin itself, and an arm
launched as written runs on all 16 CPUs.

Two forks of X26's 380M checkpoint at the X14 commit, 15 updates each (≈ 10 min startup + ≈ 18 / 14 min of
updates), eval and ladder games off, K9(b) `fatal`.
The training session (or the agent holding the lease) runs them one after the other, after X34 releases the card.
The runs land in a scratch archive, not `models/`.

```bash
cd /home/goodlad/dev/gen3ai && export PYTHONPATH=$PYTHONPATH:src
export GEN3AI_MODELS_DIR=$HOME/gen3ai_archive/x14_ab_runs              # scratch: not main's models/
X14=<the X14 commit on main>
CKPT=/home/goodlad/dev/gen3ai/models/rb_x26_s2601/checkpoints/checkpoint_380000195_steps.zip
STEPS=$((380000195 + 15 * 98304))                                     # ABSOLUTE target: 15 updates past the parent
for ARM in off on; do
  ARGV="--model $CKPT --steps $STEPS --device cuda --run-name rb_x14ab_${ARM}_s2601 --pin-commit $X14 \
        --restart-interval-hours 24 --eval-freq 1000000000 --snapshot-ladder-games 0 --behaviour-check fatal \
        $([ $ARM = on ] && echo --overlap-collect)"
  python -m main.checkargs --argv "$ARGV" && python -m main.launcher $ARGV    # (the launcher takes the GPU lock)
done
```

Read per arm (`python -m main.ops.tb_read <run> --tag …`), on the updates after the 3rd (the ON arm's first
update in the process runs alone by design):

- `time/fps` and the cycle (`train/train_ms` + `rollout/collect_ms`): the gain is fps(on) / fps(off). Bar for
  "worth a learning A/B": ≥ ×1.10.
- On the ON arm: `overlap/play_ms` (did the worker finish inside the update?), `overlap/join_wait_ms` (the exposed
  collection), `overlap/prox_forward_ms` (T2's π_prox pass), `train/train_ms` vs the OFF arm's (how much the
  concurrent inference slowed the update), `overlap/is_ess`, `overlap/is_weight_truncated_frac`,
  `behaviour_snapshot/max_abs_dlogp_judged` (must stay < 1e-4) and `behaviour_snapshot/excluded_frac`.
- Both: `lifecycle/cuda_update_peak_reserved_mib` (the fit), and the child log for `[T2] WARN … grew the CUDA
  reservation` (the learner's allocations seen inside a worker flush — counted, not fatal).

### 3.2 The learning read (the X14 row's registered read; 3.1 CLEARED its bar; the PILOT ran, the eight-seed stage has NOT)

**The two-seed pilot RAN as a light screen on 2026-12-19 and read PROMOTE (not a clear loss):**
[`../x14_pilot_2026-12-19/SCREEN.md`](../x14_pilot_2026-12-19/SCREEN.md) §9 (the frozen reference, the matched-wall rule, the seeds and what
"a clear loss" means), detail and findings in its [`RESULT.md`](../x14_pilot_2026-12-19/RESULT.md). A screen's number is never a
verdict. The eight-seed stage is NOT registered and NOT run; it needs its own full PREREG on new seeds.

Fresh `--arch production` with and without `--overlap-collect`, read at MATCHED GPU WALL, like X44 (OFF to 15M ≈
2.6 h; ON gets the same wall), 2 seeds per arm as a pilot (≈ 10 GPU-h), then 8 per arm if it is not a clear loss.
Readout: strength per GPU-hour against a frozen reference; `overlap/is_ess` and the `staleness/*` lag histogram as
the mechanism reads. The X14 row's own condition still holds: put the measured idle budget (§3.1's
`overlap/join_wait_ms` and the OFF arm's collect / update split) beside the filler-eval alternative before
adopting.

## 4. FINDINGS

1. **The brief's premise held only for the GRADIENT.** PPO's ratio π/μ keeps the policy gradient unbiased for any
   behaviour policy, but production's clip AND its KL→LR controller are centred on μ. At X26's measured one-version
   lag, plain overlap would have cut the learning rate. Decoupled PPO was built for that reason.
2. **~~`normalize_advantage` normalises w·A per micro-batch, not A~~ — FIXED 2026-10-20 (§5).** This was written
   as "a small rescale plus a baseline shift". It was a BIAS (core review 2026-10-20 A2): a steady push along
   μ → π_prox, (∓0.096) a logit on the CPU repro. The decoupled update now normalises the raw advantage first and
   weights it after.
3. **No V-trace.** The GAE advantages of an overlapped rollout use μ's trajectories and T2's version-k value. That is
   one version of lag, the same as today's 7.6 % age-1 rows, but now it applies to ~100 % of rows. Unmeasured.
4. **CUDA concurrency is UNVERIFIED.** The worker runs T2 on its own stream, and T2's frozen guard reads
   process-wide allocator counters. The first update of each process runs alone, and the launcher sets
   `expandable_segments`. A run WITHOUT `expandable_segments` that grows a segment during a worker flush would
   POISON T2.
5. **The GIL is shared.** The update's Python (R1 calls, the eager tail, the deferred reads) and the host loop
   contend for it. On the card the update mostly waits on the GPU with the GIL released. Unmeasured.
6. **Callback side effects land one rollout later under overlap** (a pool push, an opponent refresh, a team pull).
   The callbacks themselves fire at the same `num_timesteps` with the same learner weights.
7. **`rollout/collect_ms` means the EXPOSED collection on an ON run.** A tool that reads it as the whole collection
   (the cloud bench's `LIVE_CYCLE` calibration, killbar, the iteration split) misreads an ON run.
8. **~~A fork does not inherit the flag.~~ — FIXED 2026-10-20:** `--overlap-collect` is a recorded `recipe.fresh` row
   (false). A resume or fork of an ON arm inherits it from `cli_args`, and `checkargs` shows it (core review C-2).
9. **Tiny-fixture K9(b) trips.** On 8 envs × 32 rows, one tie-heavy game made 40 % of a probe's rows ties, under the
   snapshot AND under the learner's weights on the same rows (`excluded_frac` 0.402 vs the 0.15 ceiling). This is a
   fixture property, not the overlap's; production's probe samples 2,048 of 98,304 rows.
10. **The X14 row's precondition was not met by a measurement.** The row asks for the idle-phase budget to be weighed
    against filler eval before either is built. The build went ahead on the orchestrator's brief. §3.1 measures that
    budget.
11. **~~The GPU-window battery's X14 slot stays EMPTY.~~ — FILLED 2026-10-20.** `gpu_window_battery_2026-10-19/`
    cell 12 expects an `x14_cell.sh` hook (30 min ETA, 60 min cap), which the two-fork read does not fit (≈ 1 h with
    two cold startups). The re-run is instead the two last cells of
    [`../gpu_window_battery_2026-10-20/`](../gpu_window_battery_2026-10-20/README.md), `x14_off` and `x14_on`: one
    launcher run per cell (its own process tree, `mem_cap` scope and wall cap), ETA 45 + 25 min.
12. **Arming T2's reserved-growth poison would make overlap FATAL.** T2's frozen guard reads process-wide allocator
    counters. A learner reservation growth that lands inside a worker flush is booked as T2's own: today it is
    counted and warned (`cuda_reserved_growths_after_freeze`, 847efe34); once `reserved_growth.RESERVED_GROWTH_POISONS`
    is armed (battery cell 2 is its arming test), it is a `LifecycleViolation`. Before arming it, attribute the growth
    per stream or per thread, or keep `--overlap-collect` off.
13. **The first §3.1 GPU attempt (2026-10-20, pin `397cce81`) is DEFERRED, not read.** The pin carried T62's
    fp64 τ solve, which the GPU-window battery measured at 96–98 s per learner update against 41–42 s at fp32
    (`gpu_window_battery_2026-10-19`; T62 ruled FP32_ALT). An overlap read where the update is ≈ 2.3× its adopted
    length is not representative, so the orchestrator stopped the ON arm at startup and deferred §3.1 to the
    FP32_ALT pin.
    - **The OFF arm crashed twice on K9(b) under §3.1's `--behaviour-check fatal`.** `BehaviourMismatch` max
      |d log π| was 1.15e-4 and 1.03e-4 against the 1e-4 bar. These are the same single-row tails X26 ran under
      `warn` with ceilings (its Amendments 3 / 6), here seen at fp64 τ. Each crash auto-restarted the child, so the
      OFF arm's 15 updates span three processes.
    - **The re-run** therefore types `--behaviour-check warn` (X26's mode), with a §7-style ceiling read afterwards
      (judged max ≥ 1e-3, p99 ≥ 1e-4 or non-finite ⇒ HOLD).
    - **Both arms' run dirs and crash files** are archived at `~/gen3ai_archive/x14_ab_runs/rb_x14ab_{off,on}_s2601/`
      (local, not committed).
    - **The re-run is staged (2026-10-20)** as the battery's `x14_off` / `x14_on` cells
      ([`../gpu_window_battery_2026-10-20/`](../gpu_window_battery_2026-10-20/README.md) "The X14 cells"): the §3.1
      recipe at the battery's pin (main HEAD when the window opens; it must contain `d4af9f1e` and `02cac1a9`) with
      `--behaviour-check warn` and the §7-style ceiling read built in, scratch archive
      `~/gen3ai_archive/x14_ab_runs_2026-10-21`. It reads the wall fps of each cycle after the 3rd dump of each
      process, not `time/fps`: SB3 logs that as a cumulative average since the process's `learn()` began (this
      attempt's OFF arm: 1820, 923, 803 … 675 over 11 dumps).
    - **Startup is the long part.** This attempt's first process took 23 min from launch to its first rollout on a cold
      compile cache (a restart with a warm cache: 5.8 min), so §3.1's "≈ 10 min startup" holds only for a warm one.

## 5. The advantage-normalisation bias, before and after the fix (`adv_norm_bias.py` → `result/adv_norm_bias_{before,after}.json`)

**What was wrong (core review 2026-10-20 A2 + C-3).** The decoupled rewrite folded the importance weight into the
buffer (`A := w·A`), and the micro-step then normalised w·A per micro-batch. Take an advantage that carries no
information about the action. Its expected logit gradient should be 0. The old order gave (E[A]/S)·(π_prox − μ),
S = std(w·A): a steady push along μ → π_prox. The `signal/*` tags and the ride-along `adv` head's target also read
w·A. **The fix** (`gen3_overlap_norm_then_weight_v1`; `designs/training/rust_collector.md` "Overlap (X14)"):
w is stored beside the raw advantage. Each micro-batch's raw advantage is normalised first and multiplied by w
after, and R1's own normalisation is off under overlap. R1's code is unchanged, and the serial path is
byte-identical.

**The repro.** The harness is `overlap_test._decoupled_logit_push`: a real toy-learner `train()` under a decoupled
update, reading what R1 is handed. The same harness ran against the parent commit's tree ("before") and the fix's
tree ("after"). The fixture: μ = (0.6, 0.4) → π_prox = (0.5, 0.5), so TV = 0.1 and w = (0.833, 1.25), below the cap.
The advantage is independent of the action, with mean 1 and std 1. CPU only, rule 5b.

| cell | before: push on the logits | closed form of the old order | after: push |
|---|---|---|---|
| stratified (exact proportions, 1 micro-batch of 200) | (−0.0958, +0.0958) | (−0.0958, +0.0958) | (−1.2e-9, +1.2e-9) |
| sampled, seed 1 (20,000 rows, 10 micro-batches of ≤ 2,048) | (−0.0946, +0.0946) | (−0.0966, +0.0966) | (+0.0011, −0.0011) |
| sampled, seed 2 | (−0.0886, +0.0886) | (−0.0960, +0.0960) | (+0.0076, −0.0076) |
| sampled, seed 3 | (−0.0933, +0.0933) | (−0.0963, +0.0963) | (+0.0035, −0.0035) |

**Before**, the push matched the closed form, about 0.096 of a logit per unit of E[A]/S, always toward π_prox.
**After**, the stratified cell is 0 to rounding. The sampled cells sit at sampling noise (|push| ≤ 0.008, against
≈ 1/√20,000 ≈ 0.007), with no consistent sign. On real buffers the bias would scale with E[A]/S and with
TV(μ, π_prox): one version of lag on X26 reads KL(μ → π_prox) ≈ 0.011 (§2.1). That size on real buffers is NOT
measured; it is moot now that the order is fixed.

