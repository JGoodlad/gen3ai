# GROW-1, stage B: gate B reads `NOT-AHEAD`, with `BEHIND` beside it; this route, with the larger network, is worse in-house than simply training our finals on (2027-01-01)

The result of stage B of [`../grow1_2026-12-24/PREREG.md`](../grow1_2026-12-24/PREREG.md) (full tier), named as its [Amendment 2](../grow1_amendment_gate_b_2026-12-30/AMENDMENT.md)
fixed before any strength number of it existed. Stage A: [`../grow1_stage_a_2026-12-30/RESULT.md`](../grow1_stage_a_2026-12-30/RESULT.md).

**Words.** *The finals*, or teachers: our three nominated networks at 460M steps (2.6M parameters). *Students*: three networks of our design, 2.4 times that size (6.26M), each distilled from
one final for 13M steps (stage A), then trained for 40M steps of PPO: 10M under a fading anchor to the distilled file, 30M on X76's recipe. *X76*, the control: the finals trained on by the
usual recipe. *COOL*: the finals + 20M with the learning rate decayed to near zero. *U*: three panels of 72 unfamiliar teams each. *The cross*: each file plays seven frozen networks of ours
on U. *pp*: percentage points of win rate.

## The gate

`D` = the students' mean score on the cross minus X76's at equal GPU hours, paired by lineage. `AHEAD` needed the lower end of the 90 % interval above 0.

| | student (+40M) | X76 at 510M | lead |
|---|---:|---:|---:|
| lineage 1 | 52.10 % | 53.81 % | −1.71 |
| lineage 2 | 51.99 % | 53.81 % | −1.83 |
| lineage 3 | 51.40 % | 53.93 % | −2.53 |
| **`D`** | | | **−2.02 [−2.82, −1.22]** |

**`NOT-AHEAD`, `BEHIND`.** 252,000 games on the card, schedule seed 6, read pin `15136b61`, one look, decided at 09:17:52 PST. The registered floor on the spread set the interval; the three leads spread
less than it (standard deviation 0.44 pp). The deficit is on each panel: forum teams −3.16, held-out teams −1.55, procedural teams −1.35 pp.

**The registered reported rows**, on the same deals. They move no class:

| the students minus | lineages 1, 2, 3 | mean | post hoc, the gate's statistic (90 %) |
|---|---|---:|---|
| their teachers, the 460M finals | −0.96, −1.96, −2.66 | −1.86 | [−2.67, −1.05] |
| COOL's finals | −2.48, −2.64, −3.79 | −2.97 | [−3.76, −2.17] |

POST HOC, not registered ([`post_hoc.py`](post_hoc.py), [`post_hoc.json`](post_hoc.json)): the intervals above; `D` from the three leads alone (Student's t, 2 degrees of freedom), [−2.77, −1.27]; the students are
behind X76 against each of the seven references (−1.23 to −3.03) and ahead in 9 of 63 cells.

## What it says

- **This route, with this larger network, is worse in-house than training our finals on, at +40M steps and equal GPU hours.** The route is stage A's distillation and stage B's anchored fork together.
- **After 40M steps of PPO the students also stand below the teachers they were copied from**, on one set of deals. Stage A read its copies ahead of the same teachers. The two are different crosses, and no
  stage-A student was played in this one, so how far the students fell, and when, is not measured. Gate A's +1.66 and this `D` are not subtracted.
- Any true in-house lead at +40M for this size by this route is ruled out at this level: the interval's upper end is −1.22.

## What it does not say

- **That size does not pay.** The arms differ in size and in the route. Nor is a reason for the loss known.
- **That the distillation was bad.** Gate A read that, and it passed.
- **Anything against Kakuna or Foul Play.** In-house games against seven networks of our own line. No Kakuna game was played and none follows: PREREG §1 buys one only on `AHEAD`.
- **That the students would not catch up later.** One dose was read.

**Three hypotheses, none tested here,** each with its cheapest test. None is registered.

| hypothesis | cheapest test |
|---|---|
| the stage-A lead came from the cut learning rate, and went when PPO restarted at 6.98e-5 | no training: one cross of files we hold (the teachers, the students at the end of stage A, at +10M and at +40M) shows whether the fall is in the anchored 10M or after it |
| the larger network moves more slowly, or backwards, per GPU hour under the same controller | the same cross, with the 30M steps of X76's recipe read at two points: is the students' slope above or below 0? |
| breadth was lost: stage A trained half on forum teams, stage B on our pool alone, and the forum panel shows the largest deficit | no training: the same files on the pool's own teams. Level there and behind on U would fit it |

## The control's file, and the look after student 1

- **X76's 510M files follow from the registered rule** (PREREG §5.2): X76's first 10M mark at or after the students' mean launcher hours. The three students cost 13.49, 13.21 and 13.29 h, both stages' launches
  counted; the mean is 13.33 h. The 510M mark is at 13.4 h and takes any mean up to 13.35. **It was close: 75 seconds more a student would have given the 520M files.** Amendment 2 expected 520M, and 510M
  if stage B ran about 1.3 h a student under its price; it ran 1.36 h under. The choice matters little: X76 moved +0.41 pp in 160M steps on this meter, and the students are about as far behind the 460M finals.
- **The look after student 1 read `GO-ON`** at its bar of −3.0 (2026-12-31, 42,000 games, schedule seed 8). Student 1's own 13.49 h gave it the 520M file. It could only stop the stage; by PREREG §5.3 nothing else of it
  is quoted. Its decision is in `record/`, as §10.1 asks.

## Cost

| | GPU-h | priced |
|---|---:|---:|
| three students × 40M steps (12.03, 11.71, 11.78) | 35.52 | 39.6 |
| the look after student 1 | 1.33 | 1.4 |
| gate B | 2.36 | 2.4 to 3.6 |
| **stage B** | **39.20** | ≈ 44 |
| stage A | 7.68 | ≈ 12 |
| the memory cell | 1.87 | |
| **the whole** | **48.75** | ≈ 57, **cap 80** |

## Environment note: the NVIDIA libraries changed under the running system

At 06:18 PST on 2027-01-01 Ubuntu's unattended upgrade replaced the NVIDIA user libraries (595.112.07 to 595.112.13) while the kernel kept the 595.112.07 module.

- **Student 3's last 38 minutes of training** (to 06:56) had the old libraries already loaded. Its guards passed and it ended at its target step.
- **The whole of gate B's cross** (06:56 to 09:17) started after the upgrade: newer libraries on the older module. Every cell completed. Both sides of every comparison ran in the same processes, so a fault of the
  mix would have to favour one network over another (the two arms do differ in size).
- **The kernel log, 06:18 to 09:18:** no Xid line and no GSP line. It holds 1,422 "API mismatch" messages, 06:21 to 08:49: 1,380 from `nvidia-smi` and 42 from `python3`, fourteen as each of the three legs started. CUDA
  went on serving; `nvidia-smi` does not work until the module and the libraries agree.
- No cell was replayed on a matched driver, so the absence of an effect is argued, not measured. Without lineage 3 the two other leads are −1.71 and −1.83.

## Deviations

None from the registered rules, files or seeds. Each of the six launches ran to its target in one start, every guard read `OK` and no HOLD was raised. Still not run: the agreement on unfamiliar teams (PREREG §5.1, a reported CPU read).

## What follows

- GROW-1 is complete. Nothing of it is adopted, nominated or sent to a Kakuna read. X74's three finals stay the nominated candidate.
- **The same-size control (GROW-1S) is SHELVED, not closed** (the orchestrator, 2027-01-01). It is a draft on the branch `grow1-same-size-2026-12-30`, never landed and never launched. It can only split stage A's gain into size and the rest,
  and the route it would explain lost to plain continuation; its 8 to 12 GPU-h are better spent elsewhere. It may come back if a distilled student is ever wanted again.

## The record

[`record/`](record/): gate B's decision (sha256 `4b14038f…8097`), its armed manifest, the three legs' reports and reads, the look's decision and manifest, the students' end records and guard lines, the owner's go file, stage B's part of the
driver's log and the spend. Copied byte for byte, but the log is cut to start at stage B. The frozen rule, run again on these copies, gives the same bytes.
