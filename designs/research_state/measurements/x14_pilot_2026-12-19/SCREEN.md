# X14-P — overlap collection, the learning read's two-seed pilot: LIGHT SCREEN (2026-12-19)

**Tier: LIGHT SCREEN. Status: REGISTERED by this file's landing commit, before the first step, game or look.** No
amendments: a change to anything below is a NEW screen in a new folder that names this one.
**This screen can only PROMOTE its candidate to a full registration or DROP it. Its result is never a verdict and
is never quoted as a claim.** It fills in what [`../x14_overlap_2026-10-19/README.md`](../x14_overlap_2026-10-19/README.md)
§3.2 left open (the reference, the wall rule, the seeds, "a clear loss").

## 1. Question

At equal GPU wall, is a fresh production run with `--overlap-collect` (×1.116 wall fps on forks, `tput_2026-12-18`
§3; every row one version stale, decoupled PPO, no V-trace) clearly WEAKER than one without it? If not, the
eight-seed stage of §3.2 deserves a full registration.

## 2. Eligibility

| check | value |
|---|---|
| GPU ≤ ~15 GPU-h | ≈ 13: OFF 15M ≈ 2.6 h (the X44 row's measured figure), ON 18M ≈ 2.8 h at ×1.116, ×2 each, + ≈ 1 h of startups (23 min cold, 6 min warm: X14 README finding 13), + margin |
| CPU ≤ ~50 lane-h | ≈ 20: 16,000 games at 1.46 games/s on the six agent CPUs (measured today, CPU eager, the reference against itself) |
| adopts nothing | yes |
| no goal claim, no doc quotes its number as a finding | yes |

## 3. Arms and pin

Pin `136f01e7136dd23ef1b671898f1c8c6bc4f294a2`, `--pin-commit` on every launch. Common argv:
`--arch production --behaviour-check warn --checkpoint-every-steps 500000 --restart-interval-hours 6 --device cuda
--log-level periodic --pin-commit <pin> --seed <s> --run-name <name>`.

| arm | ONE lever | runs | start |
|---|---|---|---|
| OFF (control, trained here) | — | `rb_x14p_off_s1401`, `_s1402`; `--steps 15000000` | fresh |
| ON | `--overlap-collect` | `rb_x14p_on_s1401`, `_s1402`; `--steps 18000000` | fresh |

ON's larger target only lets it run past OFF's wall: the target reaches the loop's stop condition and nothing else
(`main.b1.resume_check`'s inventory; the cosine is off, the clip range constant). Order OFF, ON, ON, OFF by seed
1401, 1401, 1402, 1402; one at a time; each launcher under `taskset -c "$(python -m utils.core_split trainer-cpus)"`
from a nice-0 shell, the lease held, nothing else on the card, no read game while a run is live.
Launch proof: [`launch_proof/`](launch_proof/) holds each argv with its full `main.checkargs` and
`main.launcher --dry-run` output. All four: `✓ this command still launches` and `✓ DRY RUN — this command would
launch`; ON's only recipe difference is `overlap_collect True (TYPED) production: False`.

## 4. Seeds

1401, 1402, the SAME pair in both arms on purpose (same initial network). Disjoint from every sibling: no `rb_*`
run dir carries `s14xx` (`ls models`), and `grep -rn "1401\|1402"` over the measurements' specs, PREREGs and
SCREENs finds no seed.

## 5. Meter

S(run) = the score (pp, a draw ½) of the run's READ CHECKPOINT against the frozen reference R, the named baseline
`production` (`rb_es_end2_s2005/final_model.zip`, sha256 `4047f438…c367c0b`, a fresh 15.05M run): 1,000 mirrored
pairs on the registered panel `home72`, `python -m main.h2h play-many --panel home72 --device cpu --purpose ab`,
after the last run. `main.h2h`'s guards run unchanged (strict loads, the regime id on every row and no pooling across
regimes, slot verification after every cycle, the panel's content digest); each read checkpoint is recorded by sha256.

- **Wall.** t0 = the wall time of the run's first `rollout/collect_ms` TensorBoard row; W(file) = mtime − t0, less,
  per process restart, the gap from the old process's last row to the new one's first.
- **Read checkpoints.** OFF: `final_model.zip`. ON: the periodic checkpoint of greatest step with
  W ≤ W\* = the mean of the two OFF finals' W (so ON never gets more wall; its final if it ends inside W\*, a FINDING).

## 6. Decision rule (ONE look, when every cell is complete)

D = mean S(ON) − mean S(OFF); SE = √((max(s_ON, 1.76)² + max(s_OFF, 1.76)²) / 2), s the arm's SD over its two runs,
1.76 pp the seed-SD floor at 15M (`main.b1.cross.FLOOR_PP`); U = D + 2.920·SE (two-sided 90 %, t on 2 df).
**DROP (a clear loss) iff U < 0. PROMOTE iff U > 0.** |U| ≤ 1e-9, or an arm left with fewer than two valid runs:
INCONCLUSIVE, reported, nothing starts.

**VOID, per run** (one re-run on the same seed under a new name; a second VOID of a seed is INCONCLUSIVE): a recorded
git hash other than the pin; launcher or child affinity not the trainer list; more than one crash restart; K9(b)
judged max ≥ 1e-3, p99 ≥ 1e-4 or non-finite (AM-6's ceilings, `behaviour_snapshot/*` on ON); an ON run with no
`overlap/play_ms` rows from each process's second update on, or an OFF run with any `overlap/*` row (recorded ≠
effective); an ON child whose environment lacks `expandable_segments:True`, or `RESERVED_GROWTH_POISONS` armed at
the pin (X14 README findings 4, 12); a CUDA fault. A cell short of 1,000 pairs is not read.

**Reported only:** the 2 × 2 direct cross ON × OFF at the read checkpoints (500 pairs a cell); S of each ON run's
first checkpoint ≥ 15M (matched samples, 1,000 pairs); wall fps and the cycle split; `overlap/is_ess`,
`is_weight_truncated_frac`, `behaviour_kl`, `join_wait_ms`, `prox_forward_ms`; `staleness/*`; the LR the controller
settles at; `[T2] … grew the CUDA reservation` counts; box load before and after each run. Findings 3 and 5 (no
V-trace; the GIL) are what is being measured, not guards. §3.2's condition (the idle budget beside filler eval) is
reported with the result.

## 7. What each outcome does

- **PROMOTE:** the orchestrator decides whether §3.2's eight-per-arm stage gets a full PREREG, on seeds this screen
  did not use. This screen starts nothing.
- **DROP:** the backlog's X14 row closes as screened out; a V-trace build or another correction for the stale
  value target would reopen it.

## 8. Cost and stop

≈ 13 GPU-h, ≈ 20 lane-h. Hard stop: 17 GPU-h of lease, whatever it shows.

## 9. Result

**PROMOTE (not a clear loss): D = +3.35 pp, 90 % [−3.37, +10.07] (t on 2 df); U = +10.07 > 0.** One look,
2026-12-19 14:55, every cell complete on one regime (`d4de0fd7c16a2658`, CPU eager, `home72`). Ledger:
2026-12-19 · SCREEN · *X14-P reads PROMOTE*.

| run | read checkpoint (fixed in [`PICKS.md`](PICKS.md) before any game) | its wall | S against R (1,000 pairs) |
|---|---|---|---|
| `rb_x14p_off_s1401` | final, 15,047,965 | 9,125 s | 51.35 |
| `rb_x14p_off_s1402` | final, 15,047,737 | 8,990 s | 47.48 |
| `rb_x14p_on_s1401` | 16,000,085 | 8,795 s | 53.63 |
| `rb_x14p_on_s1402` | 16,000,185 | 8,782 s | 51.90 |

W\* = 9,057.6 s; s_ON 1.22 pp (floored at 1.76), s_OFF 2.74 pp, SE 2.30 pp. No run VOID. Reported only: the direct
cross's mean, ON − 50 = +1.64 pp (51.75, 53.35, 48.30, 53.15 at 500 pairs); matched samples (ON at 15.0M) minus OFF
+3.18 pp; wall fps ×1.10 by median cycle, ×1.096 by steps over wall to the read point. The mechanism rows, the idle budget, the cost
of the eight-seed stage and the findings: [`RESULT.md`](RESULT.md); the numbers: [`record/`](record/).
This screen starts nothing: whether §3.2's eight-per-arm stage is registered is the orchestrator's call.
