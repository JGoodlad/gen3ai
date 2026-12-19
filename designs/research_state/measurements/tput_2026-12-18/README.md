# Two throughput levers read on the GPU (2026-12-18): X45 (b) `--t2-grouped-opponents` and X14 `--overlap-collect`

Both levers were built on 2026-10-19 behind flags that default OFF. This folder is the GPU read of each at main
`fb4650f0f`, on the local RTX 3080 Ti (torch 2.8.0+cu126), under one GPU lease (owner `tput`, 09:31:53 to 17:09:59
PST, **7.6 GPU-h**: about 5.7 on X45 and the bucket cells, 1.9 on X14). Outputs: `~/gen3ai_archive/tput_2026-12-18/` (logs, cell JSONs, the four X14 run dirs without
their seeded pool copies); the numbers quoted here are in [`result/`](result/).

**In short.**

| lever | what was read | result | adopt for the next fresh run? |
|---|---|---|---|
| X45 (b), the grouped opponent forward | parity on CUDA; T2 step time; env steps/s in the real collector | parity HOLDS; at production's buckets it is **11 % slower** (3,099–3,118 against 3,493–3,514 env steps/s at pool 20) | **no** |
| X14, overlap collection with the update | wall fps of four forks of X26 at 380M, OFF / ON / ON / OFF | **×1.116** (1,569 against 1,406 fps), over the ×1.10 bar | **not on this read alone**: it clears the bar for the registered learning read |
| (found on the way) finer T2 buckets `8,16,32,64,256` | env steps/s in the real collector, per-slot path | **+26 %** collection (4,407–4,437 against 3,493–3,514) | a new candidate; needs its own full-cycle read |

## 1. How it was run

- **Shape.** Every measured process ran at nice 0 on the trainer cores (`python -m utils.core_split trainer-cpus`,
  `0-4,8-12`), as a training launch does; affinity was checked on the live processes. Every GPU command went through
  `scripts/ops/gpu_lock.sh` and `scripts/ops/mem_cap.sh`. The X14 arms are real launcher runs (the launcher puts
  itself at nice 10).
- **What else ran.** No training run. X76's Kakuna lane (three capped units on the agent cores `5-7,13-15`) ran
  throughout. Load average on 16 threads: 7–10 during the first three benchmark cells (09:50–11:40), 5–6 during the
  fourth, 2.6–4.1 during every collect cell and X14 arm. One benchmark cell printed the busy-box warning (pool 20,
  default buckets: load 9.8).
- **Order** (`master.sh`): the CUDA test, the four benchmark cells, the collect cells at the default buckets, the X14
  arms, the finer-bucket collect cells.
- **Scripts** (frozen records of what ran): `x45_queue.sh`, `x45_collect.sh`, `x14_queue.sh`, `master.sh`,
  `chain_after.sh`; readers `read_collect.py`, `read_x14.py`.

## 2. X45 (b): the grouped opponent forward

### 2.1 Parity (the adoption gate) HOLDS

- `grouped_cuda_test.py`: 1 passed in 986 s (peak RSS 12.4 GB).
- The benchmark's first-step comparison of the grouped service against the per-slot one, in all four cells:
  max |Δ log π| on legal actions 1.2e-6 to 1.7e-6, max |ΔV| 3.6e-7 to 6.6e-7, 0 greedy rows differing, the illegal
  pattern identical; 0 compiles, captures or CUDA segments after freeze.
- In the collector, the OFF and ON cells of one pool size played the same games, rollout by rollout: 701,650 env
  steps over the 7 rollouts in all eight pool-20 cells (both bucket sets), 701,244 in both pool-5 cells, with equal
  per-rollout step and game counts.

### 2.2 The T2 step (`grouped_benchmark.py`, 12 interleaved blocks × 50 host steps, both services in one process)

| pool | buckets | per-slot (OFF) ms / step | grouped (ON) ms / step | ON / OFF, block range | median | startup OFF / ON (cold, private cache) |
|---|---|---|---|---|---|---|
| 20 | 8, 64, 256 | 43.2 | 54.6 | 1.256–1.275 | 1.264 | 966 / 727 s |
| 5 | 8, 64, 256 | 20.3 | 25.6 | 1.260–1.270 | 1.264 | 835 / 645 s |
| 20 | 8, 16, 32, 64, 256 | 27.7 | 35.1 | 1.260–1.277 | 1.268 | 1,765 / 1,474 s |
| 5 | 8, 16, 32, 64, 256 | 20.3 | 25.8 | 1.265–1.275 | 1.269 | 1,470 / 1,400 s |

Every block of every cell is above 1, so the adoption rule written with the build ("pool 20's ON / OFF ratio below 1
in every block") FAILS at both bucket sets.

### 2.3 Env steps/s in the real collector (`gpu_bench_suite _phase collect`, 256 envs, 1 warm + 6 timed rollouts, one process per cell)

| cell | env steps/s, median [min, max] | GPU wait per host step | peak reserved | T2 startup | 2026-10-19 baseline |
|---|---|---|---|---|---|
| pool 20, OFF, r1 / r2 | 3,493 [3,443, 3,526] / 3,514 [3,414, 3,555] | 43.2 / 43.2 ms | 2,740 MiB | 889 s cold / 171 s warm | 3,507; 41.4 ms |
| pool 20, ON, r1 / r2 | 3,099 [3,072, 3,116] / 3,118 [3,094, 3,132] | 52.9 / 52.9 ms | 3,742 MiB | 1,285 s cold / 211 s warm | — |
| pool 5, OFF | 5,612 [5,357, 5,776] | 19.1 ms | 2,738 MiB | 156 s warm | 5,453; 18.1 ms |
| pool 5, ON | 3,141 [3,124, 3,167] | 52.7 ms | 3,746 MiB | 209 s warm | — |
| pool 20, finer buckets, OFF, r1 / r2 | 4,407 [4,186, 4,461] / 4,437 [4,246, 4,500] | 25.5 / 25.5 ms | 2,818 MiB | 1,608 s cold / 335 s warm | — |
| pool 20, finer buckets, ON, r1 / r2 | 4,596 [4,498, 4,677] / 4,643 [4,455, 4,674] | 24.2 / 24.2 ms | 3,838 MiB | 2,420 s cold / 424 s warm | — |

Run order: pool 20 OFF, ON, ON, OFF; pool 5 OFF, ON; then, after X14, finer OFF, ON, OFF, ON.

- **At production's buckets the grouped forward costs 11 % of collection at pool 20 and 44 % at pool 5.** The
  backlog's question was whether it buys the pool-5 rate at pool 20. It does not.
- **Pool 5 ON equals pool 20 ON** (52.7 against 52.9 ms): the trainer groups the whole DECLARED pool window (24
  slots), so a round computes 24 × 64 rows whatever the live pool is. The benchmark groups only the slots it is told
  to (9 at pool 5), which is why it read 25.6 ms there.
- **With the finer buckets the grouped forward is 4–5 % ahead of the per-slot path in the collector, and 27 % behind
  it in the benchmark.** The arithmetic fits one cause: a grouped round runs at the bucket of its FULLEST slot. At
  about 0.025 ms per grouped row plus about 15 ms for the trainee, 24 × 16 rows gives 24.5 ms (the collector's 24.2)
  and 24 × 32 rows gives 34 ms (the benchmark's 35.1). So the fixture pool's slots stayed at 16 rows or fewer, and
  the benchmark's multinomial split did not. **UNVERIFIED:** the per-slot row counts were not logged. The 2026-10-02
  sizing study read a p95 of 18 rows per slot on a real pool, which is the benchmark's case, not the fixture's.

### 2.4 FINDING: the bucket set is the lever

The finer buckets alone raise collection from 3,493–3,514 to 4,407–4,437 env steps/s at pool 20 (+26 %; GPU wait
43.2 → 25.5 ms per host step), with the per-slot path and no change to which rows any model sees. At about 11.6
opponent rows per slot, a slot's rows pad to 16 instead of 64. At pool 5 (about 46 rows per slot) the benchmark's
step is unchanged (20.3 ms); the collector was not run there with the finer buckets.

- **Startup cost.** T2 came up in 1,608 s on a cold shared compile cache against 889 s at the default buckets
  (+12 min), and in 335 s against 171 s on a warm one (+2.7 min).
- **Per run or per restart?** The compile is paid ONCE PER CACHE KEY: the shared compile cache
  (`agents/model/compile_cache_shared.py`) is keyed by the commit and the T2 buckets, so a fresh run at a new commit
  pays the cold figure once, and its restarts and any later run at the same key read warm. The warm figure is paid
  at EVERY process start (the CUDA-graph captures and the parity gates of each slot × bucket are per process).
- **Memory.** +78 MiB of peak reserved in the collect cell (no learner in it). The trainer's startup fit check at
  production's shape was not run with these buckets.
- **Read on, the same day:** the full cycle, the fit check and the behaviour question at X77's pin are in
  [`../t2_buckets_x77_2026-12-18/README.md`](../t2_buckets_x77_2026-12-18/README.md) (×1.073 wall fps; fit headroom 42 to 76 MiB
  over the floor; a bucket set changes the served numerics of every row, so it is not only padding).
- **Not measured here:** the full training cycle. An ESTIMATE from X14's OFF arms (cycle 70 s, of which about 17 s is GPU
  wait): about 7 s less per cycle, roughly +10 % fps. `(8, 16, 64, 256)` might do as well with fewer captures.
- The 2026-10-02 sizing study's registered rule already read `(8, 16, 32, 256)`; production declared
  `(8, 64, 256)` with the opponent cap for the memory of one capture per lane per bucket
  (`designs/endstate/program_rust_core.md`, Decision record 2026-10-02 "T2 buckets at N = 256").

### 2.5 Recommendation

Do NOT turn `--t2-grouped-opponents` on for the next fresh run. It passes its parity gate and fails its speed rule:
a loss at production's buckets, a 4–5 % gain at the finer buckets only while no slot exceeds 16 rows, +1.0 GiB of
reserved memory and +13.5 min of cold startup. The measured gain is in the bucket set.

## 3. X14: overlap collection with the update

The X14 README's §3.1 recipe with its finding 13's `--behaviour-check warn`: forks of `rb_x26_s2601` at
380,000,195, 15 updates each, eval and ladder games off, pin `fb4650f0f`, through the real launcher, run dirs under
the scratch archive. The read is the 2026-10-20 battery reader's: the first 3 dumps of each process dropped, fps =
the cycle's wall fps.

| arm (run order) | wall fps median [25 %, 75 %] | cycle | update | exposed collect | arm wall |
|---|---|---|---|---|---|
| OFF r1 (cold compile cache) | 1,404 [1,373, 1,412] | 70.0 s | 43.6 s | 26.2 s | 40 min |
| ON r1 | 1,569 [1,538, 1,579] | 62.6 s | 55.3 s | 7.0 s | 24 min |
| ON r2 | 1,569 [1,556, 1,578] | 62.8 s | 55.4 s | 6.9 s | 22 min |
| OFF r2 | 1,409 [1,394, 1,416] | 69.7 s | 43.3 s | 26.4 s | 23 min |

- **Ratio: ×1.116 pooled** (24 cycles per arm: 1,569 against 1,406); per pair 1.118 and 1.114. Resampling the
  cycles gives 95 % [1.104, 1.125], with 1 % of resamples under the bar. **It CLEARS ×1.10**, the README's bar for
  "worth a learning A/B".
- **Where the time goes under overlap.** The worker's play takes 57.7 s against a serial collect of 26.3 s: its GPU
  wait per host step is 101 ms against 41 ms, because it shares the card with the update. The update grows 27 %
  (43.6 → 55.3 s). The play ends about 2 s after the update (`overlap/join_wait_ms` 2.1–2.3 s), and the π_prox pass
  costs 3.6 s (the build's estimate was 2–5 s).
- **The mechanism reads.** Importance-weight ESS 0.972, truncated share 0.32 %, KL(μ → π_prox) 0.016 per update of
  lag, snapshot-probe excluded share 4.9–6.0 %.
- **K9(b) arm-end read** (`main.x35.batch.k9b_read`, AM-6's ceilings): PASS on all four. Judged max 1.39e-4 and
  1.09e-4 (OFF), snapshot judged max 1.44e-4 and 1.29e-4 (ON), against 1e-3; p99 at most 3.7e-5 against 1e-4.
- **The card.** Update peak reserved 7,362 / 7,364 MiB OFF and 7,270 MiB ON; 0 `[T2] … grew the CUDA reservation`
  warnings in any arm. The worker's own CUDA stream ran beside the update for 28 updates without a fault.

**Recommendation.** Do not adopt overlap for the next fresh run on this read. It buys 11.6 % of wall and changes the
update for every row (decoupled PPO on rows one version stale, no V-trace). The registered learning read (X14
README §3.2: fresh production with and without the flag at matched GPU wall) is what decides it, and this read
licenses it.

## 4. Earlier GPU reads of both levers that never reached a doc

- **X45, 2026-10-19 battery** (`~/gen3ai_archive/gpu_battery_2026-10-19/cells/x45_p20_b3.json`, commit `df6d2fa6f`,
  load 17 on 16 threads): pool 20 at the default buckets, per-slot 107.0 ms against grouped 147.3 ms a step, ratio
  1.376. Its CUDA test passed (830.7 s); the finer-bucket cell hit its 30-minute wall cap.
- **X14, 2026-10-21 battery** (`~/gen3ai_archive/gpu_battery_2026-10-20/cells/x14_{off,on}.json`, pin `f4b0a74f`):
  OFF 1,368 and ON 1,542 wall fps, ×1.127. Neither arm was pinned to the trainer cores (no `taskset` in
  `x14_cell.py`), so its level does not compare with §3's.

## 5. FINDINGS

1. **Both levers had a GPU read on record in the archive while the backlog and three design docs said UNMEASURED**
   (§4). Fixed in the same change as this folder.
2. **The X14 README's §3.1 command does not pin the launcher to the trainer cores.** The launcher does not pin
   itself; the launch kit wraps it in `taskset -c "$(python -m utils.core_split trainer-cpus)"`. The first OFF arm
   here started unpinned (affinity 0–15), was stopped by its process group after about a minute, set aside as
   `runs/ABORTED_unpinned_off_r1`, and relaunched pinned.
3. **`grouped_benchmark.py` disagrees with the collector at the finer buckets** (§2.3). Its multinomial row split
   and its "group only the active slots" layout are not the trainer's. The collect cell is the instrument to decide
   a T2 lever on.
4. **These reads evicted four entries of the shared compile cache** (`~/.cache/gen3ai/compile_shared`, 20 GiB cap,
   17.4 GiB in use at the start): three last used before 2026-12-17 21:15 and one not identified. Each cell with a
   new T2 shape wrote a 2.0–6.5 GiB entry. The two entries at `9e97cad57` (last used 12-17 21:15 and 12-18 05:36)
   are intact. All five entries these reads wrote were removed afterwards (no holder), leaving 6.2 GiB.
5. **`mem_cap.sh 24` is too tight for the five-bucket benchmark cells**: they peaked at 23.76 and 24.00 GB of the
   24 GB cap (not OOM-killed). The finer-bucket grouped collect cell peaked at 30.1 GB of 40.
6. **The benchmark's finer-bucket cells take 48–55 min**, most of it startup on a private cold cache; the
   2026-10-19 battery's 30-minute cap could not have passed.
7. **Not verified:** the startup fit check at production's shape with the finer buckets or with the grouped forward;
   the finer buckets' effect on a full training cycle; either lever on a pool with PFSP-weighted draws.

## 6. Reproduce

```bash
# in a worktree at the commit to read; a GPU lease (root CLAUDE.md rule 5); OUT a new dir under ~/gen3ai_archive/
D=designs/research_state/measurements/tput_2026-12-18
$D/x45_queue.sh cuda_test pool20_b8-64-256 pool5_b8-64-256 pool20_b8-16-32-64-256 pool5_b8-16-32-64-256
$D/x45_collect.sh p20_off_r1 p20_on_r1 p20_on_r2 p20_off_r2 p5_off_r1 p5_on_r1 p20f_off_r1 p20f_on_r1 p20f_off_r2 p20f_on_r2
$D/x14_queue.sh off_r1 on_r1 on_r2 off_r2
python3 $D/read_collect.py $OUT/x45/collect
PYTHONPATH=src python3 $D/read_x14.py $OUT/x14/runs
```

The scripts carry this read's paths (`WT`, `OUT`); edit both before a re-run.
