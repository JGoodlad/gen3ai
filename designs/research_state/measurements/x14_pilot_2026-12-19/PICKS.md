# X14-P — the read checkpoints, fixed before any game (2026-12-19 12:33)

Computed by `read_pilot.py points` from the four run dirs (file times and TensorBoard rows only) after the last run
ended at 12:29:57 and before any read game. Full output: [`record/points.json`](record/points.json). SCREEN §5's rule
is the only input: W\* = the mean of the two OFF finals' walls; each ON run is read at its last periodic checkpoint
with wall ≤ W\*.

| run | steps at the end | wall at the end | read checkpoint | its wall | sha256 |
|---|---|---|---|---|---|
| `rb_x14p_off_s1401` | 15,047,965 | 9,125.3 s | `final_model.zip` | 9,125.3 s | `662fc35b37806d58…` |
| `rb_x14p_off_s1402` | 15,047,737 | 8,990.0 s | `final_model.zip` | 8,990.0 s | `2ed2b11f6129b11e…` |
| `rb_x14p_on_s1401` | 18,096,047 | 10,063.9 s | `checkpoint_16000085_steps.zip` | 8,794.6 s | `7a17c442d45e2c72…` |
| `rb_x14p_on_s1402` | 18,094,647 | 10,047.1 s | `checkpoint_16000185_steps.zip` | 8,782.2 s | `d2d9859dbb29e782…` |

**W\* = 9,057.6 s.** The ON runs' next checkpoints (16.5M) sit at 9,095.0 s and 9,080.0 s, 37 s and 22 s outside W\*,
so both ON runs are read with 263 s and 275 s (3 %) LESS wall than the OFF mean: the 500,000-step grid costs ON
here. Reported only (matched samples): each ON run's first checkpoint ≥ 15M, `checkpoint_15000232_steps.zip`
(`1107e8c487291217…`) and `checkpoint_15000229_steps.zip` (`a634ca7ecca344e2…`).

**Guards read from the run dirs:** one process per run, 0 crash restarts, every recorded git hash the pin, K9(b)
PASS on all four (judged max 2.4e-5 / 7.2e-5 OFF; snapshot judged max 4.1e-5 / 3.7e-5 ON; ceilings 1e-3), overlap rows
on every ON dump from a process's third on, none on OFF, 0 T2 reserved-growth warnings. Affinity, nice and the
allocator setting of each launcher and child: [`record/live_checks.log`](record/live_checks.log). No run is VOID.

**Covariates on the wall, both FINDINGS.**

1. Other agents' CPU read games on the agent cores during `rb_x14p_off_s1401` (01:40–02:22, against SCREEN §3):
   [`contention_off_s1401.txt`](contention_off_s1401.txt). It added an estimated 30 to 46 s to that run's wall, so
   15 to 23 s to W\*, which favours ON. **The picks do not move when W\* is shortened by 23 s or by 46 s** (both stay
   at 16.0M), so the orchestrator's conditional extra cells (the 16.0M checkpoints, had a shortened budget moved a
   pick down from 16.5M) are not triggered. `rb_x14p_off_s1401`'s wall is 135 s above `rb_x14p_off_s1402`'s; the
   contention accounts for at most a third of that.
2. The prober web service (`gen3ai-prober-web.service`, PID 487947, not this unit's) ran from 02:39 at about 20 to
   25 % of one CPU with affinity 0–15, so not confined to the agent cores: a background on the tail of
   `rb_x14p_off_s1401`, on both ON runs and on all of `rb_x14p_off_s1402`.
