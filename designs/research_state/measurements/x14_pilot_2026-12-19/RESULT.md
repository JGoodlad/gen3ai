# X14-P — the result's detail (2026-12-19)

The screen's verdict is in [`SCREEN.md`](SCREEN.md) §9: **PROMOTE (not a clear loss)**, D = +3.35 pp, 90 %
[−3.37, +10.07]. This page holds what §6 lists as reported only, the condition X14's README §3.2 carries, the cost of
the next stage and the findings. **Nothing here is a verdict or a claim**: two seeds a side, one reference, one panel.
Numbers: [`record/points.json`](record/points.json) (walls, guards, per-run rows),
[`record/cells.json`](record/cells.json) (the ten cells), [`record/decision.json`](record/decision.json).

## 1. The runs

Pin `136f01e7136dd23ef1b671898f1c8c6bc4f294a2`; one GPU lease, owner `x14-pilot`, 01:16:18 to 12:30:35 PST,
**11.2 GPU-h**; order OFF, ON, ON, OFF. Every run: one process, 0 restarts, launcher exit 0, launcher at nice 10 on
CPUs `0-4,8-12`, child environment `expandable_segments:True` ([`record/live_checks.log`](record/live_checks.log)).

| run | steps | launch to end | training wall (first rollout row to final) | wall fps, median cycle | K9(b) |
|---|---|---|---|---|---|
| `rb_x14p_off_s1401` | 15,047,965 | 172 min (20 min cold compile) | 9,125 s (2.53 h) | 1,679 | PASS, judged max 2.4e-5 |
| `rb_x14p_on_s1401` | 18,096,047 | 174 min | 10,064 s (2.80 h) | 1,856 | PASS, snapshot judged max 4.1e-5 |
| `rb_x14p_on_s1402` | 18,094,647 | 171 min | 10,047 s (2.79 h) | 1,856 | PASS, snapshot judged max 3.7e-5 |
| `rb_x14p_off_s1402` | 15,047,737 | 154 min | 8,990 s (2.50 h) | 1,684 | PASS, judged max 7.2e-5 |

## 2. The cells (CPU eager, `home72`, regime `d4de0fd7c16a2658`; score in pp, a draw ½; SE pair-clustered)

| cell | pairs | score | SE |
|---|---|---|---|
| OFF s1401 final vs R | 1,000 | 51.35 | 1.06 |
| OFF s1402 final vs R | 1,000 | 47.48 | 1.04 |
| ON s1401 at 16.0M vs R (the read checkpoint) | 1,000 | 53.63 | 1.09 |
| ON s1402 at 16.0M vs R (the read checkpoint) | 1,000 | 51.90 | 1.07 |
| ON s1401 at 15.0M vs R (matched samples, reported) | 1,000 | 53.73 | 1.04 |
| ON s1402 at 15.0M vs R (matched samples, reported) | 1,000 | 51.45 | 1.02 |
| ON s1401 vs OFF s1401 / OFF s1402 (direct, reported) | 500 each | 51.75 / 53.35 | 1.56 / 1.52 |
| ON s1402 vs OFF s1401 / OFF s1402 (direct, reported) | 500 each | 48.30 / 53.15 | 1.47 / 1.53 |

- Registered: D = 52.76 − 49.41 = **+3.35 pp**, SE 2.30 pp (s_ON 1.22 floored at 1.76; s_OFF 2.74), 90 %
  [−3.37, +10.07].
- Reported: matched samples +3.18 pp; the direct cross's mean, ON − 50, +1.64 pp. All three have the same sign and
  none is separated from 0. The two OFF seeds differ by 3.9 pp against R, more than the arms do.

## 3. The mechanism rows (medians over the cycles after each process's third)

| quantity | OFF s1401 / s1402 | ON s1401 / s1402 |
|---|---|---|
| cycle | 58.7 / 58.4 s | 52.9 / 53.0 s |
| update (`train/train_ms`) | 42.07 / 41.93 s | 47.68 / 48.02 s (+14 %) |
| collection, exposed (`rollout/collect_ms`) | 16.0 / 15.9 s | 4.74 / 4.70 s |
| the worker's play (`overlap/play_ms`) | — | 40.4 / 40.4 s |
| `overlap/join_wait_ms` | — | 0.033 / 0.033 ms |
| the π_prox pass (`overlap/prox_forward_ms`) | — | 3.58 / 3.56 s |
| GPU wait per host step | 20.0 / 19.1 ms | 65.5 / 65.1 ms |
| `overlap/is_ess` (minimum over the run) | — | 0.969 / 0.970 (0.953 / 0.949) |
| `overlap/is_weight_truncated_frac` | — | 0.27 % / 0.24 % |
| `overlap/behaviour_kl` (μ → π_prox) | — | 0.0171 / 0.0159 |
| rows by age: current / one version / two | 93.2 % / 6.8 % / — and 93.5 % / 6.5 % / — | — / 93.4 % / 6.6 % and — / 93.7 % / 6.4 % |
| `staleness/probe_age_1_approx_kl`, clip share | 0.0137, 24.8 % / 0.0139, 24.9 % | 0.0157, 24.8 % / 0.0149, 24.1 % |
| `staleness/probe_age_2_approx_kl`, clip share | — | 0.0290, 37.2 % / 0.0282, 36.1 % |
| `train/approx_kl` (ON: centred on π_prox) | 0.0144 / 0.0146 | 0.0165 / 0.0158 |
| `train/clip_fraction` | 0.191 / 0.194 | 0.198 / 0.193 |
| learning rate, median (last 20 cycles) | 3.96e-4 (3.6e-4) / 4.32e-4 (4.32e-4) | 4.32e-4 (4.32e-4) / 4.32e-4 (3.6e-4) |
| update peak reserved | 7,060 / 7,064 MiB | 7,276 / 7,276 MiB |
| `[T2] … grew the CUDA reservation` | 0 / 0 | 0 / 0 |

- **Throughput in a fresh run: ×1.10** (cycle 52.9–53.0 s against 58.4–58.7 s; ×1.096 by steps over wall to the read
  point). The forks of X26 at 380M read ×1.116 (`tput_2026-12-18` §3).
- **The update is the long leg here.** The worker's play (40.4 s) ends inside the update (47.7–48.0 s), so nothing of
  the collection is exposed but the π_prox pass and about 1.1 s; the env core idles about 7.5 s a cycle under overlap.
  On the 380M forks it was the other way round (play 57.7 s, update 55.3 s).
- **The KL→LR controller did not cut the rate under overlap**: both arms sit at 3.6e-4 to 4.3e-4.
- **6.5 % of an overlapped rollout's rows are two versions old** (games that straddle two updates), at KL 0.029 and
  37 % outside the clip band against μ.

## 4. X14 README §3.2's condition: the idle budget beside the filler-eval alternative

Per cycle of a fresh production run, serial: the update is 42.0 s (the env core and its CPUs idle, the GPU busy)
and the collection 16.0 s (the learner idle, the GPU serving the rollout's forwards for about 8 s of it). Overlap
plays 40.4 s of the next rollout inside the update at a cost of 5.8 s more update, and removes 11.3 s of exposed
collection: a net 5.6 s a cycle, the ×1.10. What a filler could use of the same windows:

- **The blocking in-loop eval costs 1.9 % of an OFF run's wall** (the seven cycles that cross a 2M boundary run
  173 s over their neighbours in each OFF run; 2.2–2.3 % of an ON run's). ESTIMATE by attribution: the excess of
  those cycles over the median of their eight neighbours. That is the most a filler that moved the in-loop eval
  into the idle windows could give back to training.
- **A filler in the update window shares the GPU as the overlap worker does** (the worker's GPU wait per host step
  is 65 ms against 20 ms serial, and the update grows 14 %). Its yield in games is UNMEASURED: no filler is built.
- So on wall alone overlap is the larger use of the update window (about 10 % against at most about 2 %). What a
  filler buys that overlap does not (eval games, labels, re-bakes at no training cost) is not on that scale, and
  this screen does not measure it. The choice stays open until the learning read is decided.

## 5. What the eight-per-arm stage would cost (not started; the orchestrator's call)

- **GPU: about 44 GPU-h.** 16 fresh runs on seeds this screen did not use (a screen is never upgraded in place):
  8 OFF at 15M × 2.57 h (launch to end, warm compile cache) + 8 ON × 2.87 h at an 18M target. A 17M target for ON
  (the match fell between 16.0M and 16.5M) saves about 10 minutes a run: about 42.5 GPU-h.
- **CPU: about 32,000 games for the primary cells** (16 × 1,000 pairs): 5 h on two engines at this read's rate
  beside three Kakuna units (0.6–0.8 games/s an engine; 1.46 alone), about 30 lane-h. An 8 × 8 direct cross at 500
  pairs is 64,000 more games; on the GPU either is much shorter (rate not measured here).
- **What it would resolve:** at this screen's seed SDs (1.2 and 2.7 pp; floor 1.76), eight a side gives an SE near
  1.1 pp, a 90 % half-width near 2 pp.
- **Two changes it should make:** a finer checkpoint grid or a wall-triggered save for ON (the 500,000-step grid
  cost ON 3 % of its wall here), and a hold on every CPU job for the whole card, or a design that does not match on
  wall across runs (see findings 1 and 2).

## 6. FINDINGS

1. **Other agents played CPU read games during `rb_x14p_off_s1401`** (01:40–02:22), against SCREEN §3:
   [`contention_off_s1401.txt`](contention_off_s1401.txt). The Rust core's CPU time per host step rose 13–31 %; the
   run's wall grew by an estimated 30–46 s (0.3–0.5 %), which favours ON through W\*. The picks do not move when W\*
   is shortened by 23 s or 46 s ([`PICKS.md`](PICKS.md)). Not a registered VOID condition; the run was kept.
2. **The prober web service** (`gen3ai-prober-web.service`, PID 487947, not this unit's) ran from 02:39 at about
   20–25 % of one CPU with affinity 0–15: a background on the tail of OFF s1401, both ON runs and all of OFF s1402.
3. **The two OFF walls differ by 135 s (1.5 %)**, of which the contention explains at most a third; the rest is
   not attributed. With a 500,000-step grid (about 280 s of ON wall) the pick is that coarse anyway.
4. **ON was read with 3 % less wall than the OFF mean** (the grid), and still read ahead.
5. **`main.reads` has no rule for this shape** (read checkpoints unknown before the runs; a two-seed contrast
   against one reference), so the read is `main.h2h play-many` cells and [`read_pilot.py`](read_pilot.py), a frozen
   record. `main.x35.batch.k9b_read` judges nothing on a fresh run (no fork step); the reader calls `judge_k9b`
   with fork step 0.
6. **The tier.** The registration table's "for" row lists a fresh-run comparison under FULL; this pilot was
   registered light because it meets all four eligibility checks. The eight-seed stage needs its own full PREREG.
7. **The frozen reference is another architecture and recipe** (the 2026-10-12 end-state build): a score against it
   is a common yardstick, not a strength on the current pool.
8. **`record/points.json` was rewritten after the picks commit** (`5450f5ab7`) to drop the file paths of the
   checkpoints that are not read: with them, the archive thinning's named-checkpoint scan protected every periodic
   checkpoint of the four runs. The picks, walls and sha256s are unchanged.
9. **No V-trace, the GIL, the CUDA concurrency** (README findings 3, 4, 5): four overlapped hours on the card with no
   fault and no T2 reserved-growth warning; that is use, not a proof. `RESERVED_GROWTH_POISONS` is off at the pin.
10. **Not verified:** the read on the GPU's graph backend; any panel other than `home72`; anything past 16M steps.
