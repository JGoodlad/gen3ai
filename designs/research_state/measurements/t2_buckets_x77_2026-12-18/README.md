# Finer T2 buckets at X77's pin and recipe: the full-cycle read and the behaviour check (2026-12-18)

The throughput read of the same day ([`../tput_2026-12-18/README.md`](../tput_2026-12-18/README.md) §2.4) found that
`--t2-buckets 8,16,32,64,256` raises COLLECTION by 26 % at pool 20 on main `fb4650f0f`, and left the training cycle,
the startup fit check and the behaviour question unmeasured. This folder measures all three where the answer was
needed first: at X77's training pin `9e97cad5`, under fp32, with X77's round-1 argv
([`../x77_swap_dose_2026-12-18/PREREG.md`](../x77_swap_dose_2026-12-18/PREREG.md) §4.1). The question was whether to
add the flag to X77's launches as an operational amendment. A third bucket set, `8,16,64,256`, was added during the
read at the orchestrator's word, for future fresh runs.

One GPU lease (owner `buckets`, 17:23:51 to 22:05:55 PST, **4.7 GPU-h**), the local RTX 3080 Ti, torch 2.8.0+cu126.
Outputs: `~/gen3ai_archive/buckets_2026-12-18/` (logs, the six run dirs trimmed to their records, the neutrality
cells' decision dumps; 183 MiB); the numbers quoted here are in [`result/`](result/).

**In short.**

| question | answer |
|---|---|
| Is it a full-cycle speed-up at X77's pin and recipe? | **Yes, ×1.073 wall fps** (1,178 against 1,098; resampled 95 % [1.057, 1.088]; pairs 1.050 and 1.092). Collection falls 31.6 → 25.6 s a cycle; the update is unchanged |
| Does the startup fit check pass at X77's shape? | **Yes, by 42 MiB cold and 76 MiB warm**: headroom 1,066 / 1,100 MiB against the declared 1,024 (default buckets: 1,832). The gate is a hard refusal |
| Are decisions unchanged? | **Not bit for bit.** The same bucket set twice is bit-identical; a different set changes the served log-probs of 98 % of rows, the trainee's included, by a median 7e-6 and at most 5.2e-4 on actions of probability ≥ 1e-3. One opponent action in 194,238 flipped, no trainee action in 204,997 |
| K9(b)? | PASS at arm end in all six arms. The finer sets sit closer to its ceilings: judged max up to 4.2e-4 against 1.8e-4 (ceiling 1e-3), 15 of 32 updates over 1e-4 against 7 of 32 |
| Adopt for X77? | Recommended: **no** (§6); the decision is the orchestrator's |
| For a future fresh run? | `8,16,64,256` is the candidate: the same gain (×1.095, [1.065, 1.105]) for half the card memory, fit headroom 1,462 / 1,492 MiB. It carries the same numeric caveat, and a full-length K9(b) read of it does not exist |

## 1. How it was run

- **The arms** are real launcher runs from the main checkout (`0b7a272d5`) with `--pin-commit 9e97cad5…`, X77's
  form: forks of X76's round-8 final of lineage 7382 (`models/rb_x76_swapdose_s7382/final_model.zip`, sha256
  `606011f5…`, at step 620,061,733) with X77's round-1 argv, a scratch run name, seed 9182 and `--steps` = the fork
  step + 16 × 98,304. Each arm ran 16 updates; the first 3 dumps are dropped, so 13 cycles are kept. Nothing typed
  beyond X77's argv except `--t2-buckets` on the ON and B3 arms, so eval, the ladder games, the magnet slot and the
  checkpoint cadence are X77's (no eval cycle fell inside an arm; every arm crossed 621M once, at its 10th dump).
- **Order**: OFF r1, ON r1 (cold), ON r2, OFF r2, then B3 r1 (cold), B3 r2, then the five neutrality cells.
  ON = `8,16,32,64,256`, B3 = `8,16,64,256`, OFF = the default `(8, 64, 256)`.
- **Shape**: every process on the trainer cores (`python -m utils.core_split trainer-cpus`, `0-4,8-12`), checked on
  the live processes ([`result/logs/`](result/logs/) `affinity_*.log`); the wrappers at nice 0, the launcher and its
  child at the launcher's own nice 10. Every GPU command through `scripts/ops/gpu_lock.sh` and
  `scripts/ops/mem_cap.sh`. Run dirs under the scratch archive through `GEN3AI_MODELS_DIR`.
- **What else ran**: no training run. X76's Kakuna lane (three capped units on the agent cores) was admitted beside every
  arm's kept cycles (finding 4); load average on 16 threads 4.2 at the first launch, 5.3 to 6.0 after.
- **The compile cache**: the OFF arms hit X77's own shared entry (`bd385bef…`, warm), which shows that the arms' key
  derivation is X76's. Each finer set wrote one new entry (`920421b7…` 4.3 GiB, `4c882272…` 3.7 GiB); both were
  removed afterwards under their own locks. `bd385bef…` is unchanged (3,137 MiB, the same file counts).
- **Scripts** (frozen records of what ran): `arms_queue.sh`, `arms_queue_v2.sh`, `arms_queue_v3.sh`, `chain_v2.sh`,
  `chain_b3.sh`, `chain_neutrality2.sh`, `neutrality_queue.sh`, `neutrality_rollout.py`; readers `read_arms.py`,
  `neutrality_compare.py`, `neutrality_stats.py`.

## 2. Throughput

The reader is the 2026-10-20 battery's (`../tput_2026-12-18/read_x14.py`): fps is each cycle's wall fps from the
event wall times.

| arm (run order) | wall fps median [25 %, 75 %] | cycle | update | collect | GPU wait per host step | arm wall |
|---|---|---|---|---|---|---|
| OFF r1 | 1,114 [1,105, 1,130] | 88.2 s | 56.1 s | 31.6 s | 40.2 ms | 29 min |
| ON r1 (cold) | 1,169 [1,159, 1,176] | 84.0 s | 57.9 s | 25.7 s | 25.3 ms | 60 min |
| ON r2 | 1,196 [1,184, 1,222] | 82.1 s | 56.2 s | 25.6 s | 24.9 ms | 31 min |
| OFF r2 | 1,095 [1,075, 1,097] | 90.0 s | 58.4 s | 31.6 s | 40.4 ms | 30 min |
| B3 r1 (cold) | 1,184 [1,157, 1,209] | 82.8 s | 56.1 s | 26.1 s | 25.8 ms | 53 min |
| B3 r2 | 1,214 [1,175, 1,219] | 81.0 s | 55.4 s | 25.2 s | 25.8 ms | 29 min |

- **ON / OFF: ×1.073 pooled** (26 cycles an arm: 1,178 against 1,098), resampled 95 % [1.057, 1.088]; per pair
  1.050 and 1.092.
- **B3 / OFF: ×1.095 pooled** (1,202 against 1,098), [1.065, 1.105]. The B3 arms ran after the four registered
  arms and are compared with the same pooled OFF cycles, so the pairing is by time of evening, not interleaved.
- **The gain is all in collection, and it is tight**: 31.57 and 31.59 s OFF, 25.69 and 25.57 s ON, 26.13 and
  25.25 s B3. That is 5.9 s a cycle for either finer set, and the GPU wait per host step accounts for it
  (40.3 → 25.1 ms over about 416 host steps = 6.3 s).
- **The update does not move with the bucket set, and its arm-to-arm spread is half the gain**: 55.4 to 58.4 s
  across the six arms. That spread is why the pairs read 1.050 and 1.092, and why ON's ×1.073 and B3's ×1.095 are
  not told apart by this read. The collect saving alone, on the OFF arms' mean cycle of 89.1 s, is ×1.072.
- Against the first read's ESTIMATE (about 7 s of X26's 70 s, +10 %): the saving is 5.9 s and X77's fp32 cycle is
  89 s, so the same lever buys 7 % here.

## 3. Startup, memory and the fit check

| | OFF (r1 / r2) | ON (cold / warm) | B3 (cold / warm) |
|---|---|---|---|
| T2 up | 127.5 / 144.0 s (warm) | 1,830.5 / 313.5 s | 1,396.6 / 217.6 s |
| launch → first dump | 368 / 409 s | 2,289 / 588 s | 1,853 / 480 s |
| host memory peak (the arm's cgroup) | 13.6 / 13.7 GiB | 24.0 / 15.2 GiB | 21.1 / 15.2 GiB |
| card, `nvidia-smi` max during the arm (of 12,288 MiB) | 10,078 MiB | 10,844 / 10,810 MiB | 10,448 / 10,418 MiB |
| update peak reserved | 8,940 MiB | 8,992 / 8,994 MiB | 8,942 MiB |
| card free after T2 is up (`cuda_ledger.json`) | 8,102 MiB | 7,342 / 7,376 MiB | 7,734 / 7,764 MiB |
| **fit check headroom** (declared floor 1,024 MiB) | **1,832 MiB** | **1,066 / 1,100 MiB** | **1,462 / 1,492 MiB** |
| `[T2] … grew the CUDA reservation` warnings | 0 | 0 | 0 |

- **The fit check passes with the five-bucket set by 42 MiB cold and 76 MiB warm.** `update_fit.verdict` raises
  `UpdateWontFit` below 1,024 MiB, at every process start. The two extra buckets take about 740 MiB of the card
  OUTSIDE torch's reserved pool (free after T2 falls by 726 to 760 MiB while T2's reserved rises 48 MiB): the
  CUDA-graph captures, per lane. The reading moved 34 MiB between the cold start and the warm one; X76's own
  record and both OFF arms read 1,830.5 and 1,832.5.
- **One extra bucket costs half of that**: 338 to 368 MiB, headroom 1,462 / 1,492 MiB.
- **Startup, per process start (warm)**: + about 200 s for ON, + about 90 s for B3, most of it T2's captures and
  per-slot, per-bucket gates. **Once per compile-cache key (cold)**: T2 up in 30.5 min for ON and 23.3 min for
  B3, against about 2.3 min warm at the default set; the cold arm's first dump came 32 and 24 min later than a
  warm OFF arm's.
- **A restart inherits the set** from the run's own record without retyping it
  ([`result/logs/dryrun_restart_form_on_r2.txt`](result/logs/dryrun_restart_form_on_r2.txt):
  `t2_buckets='8,16,32,64,256'` among the restored knobs).

## 4. K9(b)

`main.x35.batch.k9b_read` (AM-6's ceilings, 1e-3 judged max and 1e-4 p99): **PASS on all six arms.**

| arm | judged max | p99 (max over updates) | p99 (median over updates) | updates with a judged max ≥ 1e-4, of 16 |
|---|---|---|---|---|
| OFF r1 / r2 | 1.83e-4 / 1.31e-4 | 3.68e-5 / 3.70e-5 | 3.05e-5 / 2.85e-5 | 3 / 4 |
| ON r1 / r2 | 4.18e-4 / 1.47e-4 | 4.17e-5 / 4.40e-5 | 3.44e-5 / 3.42e-5 | 9 / 6 |
| B3 r1 / r2 | 1.51e-4 / 2.92e-4 | 3.90e-5 / 4.54e-5 | 3.52e-5 / 3.33e-5 | 9 / 6 |

The in-run check warns at 1e-4 (the lineages run `--behaviour-check warn`, so a warning is a log line and a rows
file, not a stop). Both finer sets sit farther from the learner's own forward than the default set: the per-update
p99 is about 15 % higher in all four finer arms, and the count of updates over 1e-4 is 30 of 64 against 7 of 32
(several of the counted values lie within a few percent of 1e-4, so the p99 column is the steadier comparison).
§5 gives the mechanism's size. What this read cannot give is the tail over a full launch: X77's VOID guard is this
same read over a round's roughly 200 updates, and the largest judged max seen here in 16 is 4.2e-4 of its 1e-3.

## 5. Behaviour: the same seeded rollouts under each bucket set

**The instrument** (`neutrality_rollout.py`, in a checkout at the pin): the real trainer in process, with the argv
the launcher handed an arm's child, records every opponent decision and every trainee decision of the first two
rollouts (the update stubbed, so the weights are the fork point's throughout): the keyed draw's key (env, episode,
decision number), a hash of the observation row, the full log-prob row T2 returned, the action. Two cells are
compared key by key; a pair on a bit-identical observation is a same-state pair. Five cells: OFF twice, ON twice,
B3 once.

| compared | opponent decisions (same-state / flips) | trainee decisions (same-state / flips) | log-prob rows with a different bit | result |
|---|---|---|---|---|
| OFF vs OFF | 194,248 / 0 | 205,009 / 0 | 0 | **bit-identical**, all 32 buffer arrays too |
| ON vs ON | 194,248 / 0 | 205,009 / 0 | 0 | **bit-identical** |
| OFF vs ON | 194,238 / **1** | 204,997 / 0 | 98 % of both | not bit-identical |
| OFF vs B3 | 194,238 / **1** (the same decision) | 204,997 / 0 | 98 % of both | not bit-identical |
| ON vs B3 | 194,248 / 0 | 205,009 / 0 | 97 % and 98 % | not bit-identical |

- **The instrument is deterministic**, so every difference between two sets is the set's.
- **A bucket set is not only padding.** Under a different set, T2 returns different bits for nearly every row,
  INCLUDING the trainee's rows, which are served at the 256-row bucket under every set. Each set compiles its own
  T2 artifacts (the shared compile-cache key carries `t2_buckets`), and the artifacts differ numerically.
  **UNVERIFIED:** where in the compile the difference enters; nothing here isolates it.
- **How far apart** (`neutrality_stats.py`, OFF vs ON, same-state pairs; OFF vs B3 reads the same to two digits):

  | | opponents | trainee |
  |---|---|---|
  | largest \|Δ log-prob\| on actions of probability ≥ 1e-3: median / p99 / max | 6.7e-6 / 6.7e-5 / 3.8e-4 | 6.4e-6 / 7.7e-5 / 5.2e-4 |
  | total-variation distance of the action distribution: p99 / max | 9.7e-6 / 7.1e-5 | 1.1e-5 / 1.1e-4 |
  | \|Δ value\|: p99 / max | — | 5.7e-7 / 4.4e-6 |

  For scale: T2's own parity gate bars a slot's graph against its eager reference at 1e-3 (legal log-prob) and
  1e-4 (value), and K9(b)'s ceilings are 1e-3 and 1e-4 (p99). The sets differ from each other inside those bars
  and well outside the 1e-6 class of a reassociation within one artifact (the first read's grouped-against-per-slot
  parity, max 1.7e-6). Over every legal entry the largest \|Δ log-prob\| is 1.1e-2, on actions of negligible
  probability.
- **Decisions**: one keyed draw in 399,235 same-state decisions landed between the two sets' boundaries (an
  opponent's, at a log-prob difference of 3.3e-5); that game then ran differently to its end (6 opponent and 8 trainee decisions matched
  by key on different states, 4 more of each unmatched). At that rate a 20M-step launch plays on the order of a hundred games differently from the
  flip onward. Nothing in the size or the mechanism points one way: the same uniform is compared with a boundary
  that moved by about 1e-5.
- **In the arms themselves** the same thing shows as an integer: the first rollout (before any update) has 99,948
  opponent decisions in both OFF arms and both B3 arms and 99,950 in both ON arms, with 105,804 env steps and
  2,380 games in all six. After the first update no two arms play the same games, same set or not: the update is
  not bit-reproducible across processes.
- The harness's first rollout (105,684 env steps) is not the arms' (105,804): it skips the startup fit check, whose
  dry update the arms run before their first rollout. Both cells of every comparison skip it alike.

## 6. Recommendation

**Do not add `--t2-buckets 8,16,32,64,256` to X77.**

1. **The gain is real and small**: ×1.073 on the cycle. Over X77's 24 launches of about 202 cycles each, 5.9 s a
   cycle is about 20 min a launch, less about 3.3 min of extra startup at each and one 32-minute cold compile:
   roughly 6 GPU-h of about 123 (5 %).
2. **The startup gate would hold by 42 to 76 MiB at every one of at least 24 process starts**, and a refusal is a
   HOLD of the chain. The margin moved 34 MiB between two starts of this read.
3. **K9(b) is X77's VOID guard**, and the finer sets read closer to its ceiling (§4). A VOID costs a 5-hour launch
   and the lineage's round.
4. **It is a second lever on the lineages.** Their whole record is at the default set, and a different set changes
   what every row is served (§5). The size is at the system's own parity tolerance and nothing suggests it would
   bend a 160M-step dose read, but X77's registration rejects a second pin for the same reason.

**For the next FRESH run, `--t2-buckets 8,16,64,256` is the candidate**, at the orchestrator's decision: the same
collection saving (5.9 s a cycle; ×1.095 here, not told apart from the five-bucket set's ×1.073), + about 350 MiB of
card for a fit headroom of 1,462 to 1,492 MiB, a 23-minute cold compile once per key and about 90 s more per start.
Open before adopting it: K9(b)'s tail over a full-length run at that set (§4), and the same read under bf16, which
this folder does not contain.

## 7. FINDINGS

1. **The fit check's margin with the five-bucket set is 42 MiB** (§3). The first read's "+78 MiB peak reserved"
   was torch's reserved pool in a collect cell; the cost that matters is outside that pool and ten times larger.
2. **A T2 bucket set changes the served numerics of every row, the trainee's included** (§5). The first read's
   "no change to which rows any model sees" is true and is not the whole of it: design docs that call bucketing
   pure padding are corrected in the same change as this folder.
3. **The archive copy of a round's final has no pool beside it** (`~/gen3ai_archive/x76_swap_dose/finals/r8/…`),
   so a `--self-play` fork from it is refused or poolless. The arms forked from the run dir's byte-identical file
   (X77's own argv path); the parent's dir was not written (no file newer than the first launch).
4. **A GPU arm's declared memory cap starves a CPU lane.** The heavy slots admit by declared memory, and a GPU job
   bypasses them but still counts: at the habitual 40 GiB cap, two of the Kakuna lane's three 12 GiB units queued
   for the first five minutes of OFF r1. The running scope was lowered to 24 GiB (`systemctl --user set-property`,
   this read's own job) and the later arms declared 24 GiB (36 GiB for a cold compile, lowered to 25 GiB at its
   first dump): warm arms peak at 13.6 to 15.2 GiB, cold ones at 21 to 24 GiB.
5. **Two false starts of the neutrality cells, neither on the card for more than seconds**: the pin has no
   `utils.core_split` (the CPU list was read with the pin's `PYTHONPATH` and came back empty), and a fresh checkout
   at the pin needs `scripts/bootstrap.sh` for the Showdown link before the trainer can validate a team.
6. **Not verified**: the finer sets under bf16 or at main; K9(b) over a full launch at either finer set; whether
   the 42 MiB margin holds on a card with any other process on it; the mechanism of finding 2.

## 8. Reproduce

```bash
# a GPU lease (root CLAUDE.md rule 5); OUT a new dir under ~/gen3ai_archive/; edit the scripts' OUT and WT first
D=designs/research_state/measurements/t2_buckets_x77_2026-12-18
$D/arms_queue_v3.sh off_r1 on_r1 on_r2 off_r2 b3_r1 b3_r2          # COLD="on_r1 b3_r1" declares the cold cells' cap
$D/neutrality_queue.sh off_a on_a off_b on_b b3_a                  # needs a bootstrapped checkout at the pin
PYTHONPATH=src python3 $D/read_arms.py $OUT/runs $OUT/logs --json $D/result/arms_read.json
python3 $D/neutrality_compare.py $OUT/neutrality/off_a $OUT/neutrality/on_a
python3 $D/neutrality_stats.py $OUT/neutrality/off_a $OUT/neutrality/on_a
```
