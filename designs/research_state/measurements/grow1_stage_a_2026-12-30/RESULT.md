# GROW-1, stage A: gate A reads `CONTINUE`; the larger copies play no worse than their teachers in-house, and read ahead of them (2026-12-29)

The result of stage A of [`../grow1_2026-12-24/PREREG.md`](../grow1_2026-12-24/PREREG.md) (full tier) under its
[Amendment 1](../grow1_amendment1_2026-12-29/AMENDMENT.md). Written on 2026-12-30, before any strength number of stage B exists.

**Words.** *Teachers*: our three nominated finals (2.6M parameters). *Students*: three fresh networks of our design at 256 wide (6.26M), each trained
to copy one teacher on its own games. *U*: three panels of 72 unfamiliar teams each. *The cross*: each file plays seven frozen networks of ours on U. *pp*: percentage points of win rate.

## The gate

`D` = the students' mean score on the cross minus their teachers'. The bar was −1.0 pp, on the point, with every hand-over check passing.

| | student | teacher | lead |
|---|---:|---:|---:|
| lineage 1 | 54.70 % | 52.98 % | +1.72 |
| lineage 2 | 56.15 % | 53.92 % | +2.23 |
| lineage 3 | 54.99 % | 53.96 % | +1.03 |
| **`D`** | | | **+1.66** |

**`CONTINUE`.** 126,000 games on the card, schedule seed 4, read pin `15136b61`, one look. The hand-over checks: the students' critics are 0.0026, 0.0027 and 0.0028 worse than the
teachers' (Brier score on the same games; bar 0.005), `PASS` three times. Lineage 1's stop-only look read `GO-ON`; by PREREG §5.3 nothing else of it is quoted.

**All three stopped on the plateau rule at 13.0M steps**, of 20M: agreement with the teacher gained 0.003 to 0.004 over the last 2M steps, at 0.776. By then the controller had cut the
learning rate from 3e-4 to 2.8e-5, 2.3e-5 and 2.3e-5, eleven to thirteen times down.

## What it supports

- **The route works, by the registered rule.** The copies are close enough to go on. That is all the gate says: it is a point rule and never a registered claim of a lead.
- **Distilling online into a larger network lost no strength that this meter can see.** Our two earlier distillations, offline and of a search's choices, did not deliver theirs (X65, X66).
- **The students read ahead of their teachers, and nobody predicted that.** The registration called the start "not a reason to expect a lead".
  POST HOC, not registered ([`post_hoc.py`](post_hoc.py), [`post_hoc.json`](post_hoc.json)): COOL's statistic gives **+1.66 pp [+0.87, +2.45]** (90 %). Its floor on the spread was set for forks of
  one parent, and these are new networks; from the three leads alone (Student's t, 2 degrees of freedom) it is [+0.64, +2.68]. The lead shows on each panel (+1.44, +1.90, +1.65) and against
  each of the seven references (+0.93 to +2.32).

## What it cannot support

**1. "Size gave the lead."** Stage A has no student of the teacher's own size, so these explanations stay together:

| candidate | why it is live |
|---|---|
| size | 2.4 times the parameters |
| the cool-down | the rate fell about tenfold while the student trained. COOL gained +1.53 pp [+0.73, +2.32] over X76's 480M files by a decayed rate alone, at the old size |
| averaging | a student fitted to a teacher over many states may lose the teacher's noise. Not tested here; averaging three checkpoints of each teacher's lineage (AVG) read +0.52 [−0.28, +1.33] |
| the teams | half of the students' teams were human-built forum teams; the teachers trained on our pool. The lead is not larger on the forum panel |

**2. A stronger model.** These are in-house games on U, against seven networks of our own line. No Kakuna game was played, and no game or cross against COOL's finals. +1.66 (over the teachers) and COOL's +1.53
(over X76's 480M files) have different controls and different deals: they do not rank the two. X76's 620M finals led in-house by +4.06 pp and were not shown stronger against Kakuna.

**3. Agreement as a measure of strength.** The students choose the teacher's top move 78 times in 100 and lost nothing here. Earlier copies agreed 92 times in 100 and lost a lot (ledger `L04499`, `L21195`). So a low agreement
does not show a bad copy, as a high one does not show a good one. The meter can say when a distillation has stopped moving, and no more. Which of the 22 differ in a way that matters was not looked at.

## What stage B can and cannot separate

Stage B trains each student on for 40M steps with PPO and compares it with X76, the teacher's own continuation, at equal GPU hours. **It does not separate size from the other explanations either.** Its two arms
differ in size AND in having been distilled at all: a fresh start, whatever averaging does, the forum teams, a stretch at a cut rate, then ten million anchored steps.

- **`AHEAD`** will mean: this route, with this larger network, beats simply training on. It will not mean "size pays".
- **`NOT-AHEAD`** will mean: this route did not beat it at +40M. It will not mean "size does not pay".
- **It does weaken the cool-down reading.** The forks restart at 6.98e-5, the teachers' own saved rate, under the usual controller, and train 40M steps. Whether a cool-down's gain survives that has never been measured.
- **COOL's three finals are reported rows of gate B.** That will be the first cross to hold a student beside a cooled teacher on the same deals.

PREREG §1 says the experiment "can say whether size pays at our plateau". Read against its own arms, that is too strong. **The control that would separate them is a student of the teacher's own size, distilled by the same recipe
from the same teachers.** It is not registered. Its stage A should cost no more than this one's launches and gate, 6.3 GPU-h, if it also stops at 13M steps; explaining a stage-B lead would need its 40M of PPO too.

## Cost, and stage B's price

| | GPU-h | priced |
|---|---:|---:|
| three distillations (1.46, 1.50, 1.51) | 4.47 | 10.0 |
| lineage 1's look | 1.41 | 0.4 |
| gate A | 1.79 | 1.2 |
| **stage A** | **7.68** | ≈ 12, cap 26 |

The training was cheap because it stopped at 13M steps and a rollout against networks took 21 s, not the 39 s priced. **The crosses cost more because each leg compiles from an empty cache.** Two sources agree: 42,000 and
126,000 games in three legs each give 1,470 s of fixed cost a leg and 16 s per 1,000 games; the files' own times in gate A put the last compile 23 to 24 minutes into each leg.

| stage B | GPU-h | was |
|---|---:|---:|
| three students × 40M steps (13.2 each) | 39.6 (40.4 with two cold compiles) | the same |
| lineage 1's look, the same shape as stage A's | 1.4 | 0.4 |
| gate B: 252,000 games, 12 files, three legs | 2.4 (3.6 if it scales as a whole with gate A) | 2.5 |
| **stage B** | **≈ 44** (43.4 to 45.4) | ≈ 43 |

With the memory cell (1.9) and stage A the experiment comes to about 53 to 55 GPU-h, cap 80. The training line keeps the 39 s rollout. At stage A's 21 s it would be about 6 h less, but stage B plays half of its self-play games against its own
growing pool, so nothing is priced on that.

**The control file moves.** The students cost 1.5 h each, not 3.3, so at the price above they stand at 14.7 h when gate B is played. The registered rule then picks X76's **520M** files, not the 530M ones PREREG §5.2
names "as priced" (510M if stage B is more than 1.3 h a student faster). The driver computes it. The three 520M files were re-hashed on 2026-12-30 and are the registered ones.

## The record, and what was not done

- [`record/`](record/): gate A's decision (sha256 `cfcb5457…2ca4f`), the armed manifest, the three legs' reports, the hand-over and plateau logs, the students' end records, stage A's part of the driver's log and its spend. Copied byte for byte, but the driver's log
  is cut at stage A's last line. The frozen rule, run again on these copies, gives the same bytes.
- **Why here and not in the registration's folder**, where PREREG §10.1 puts it: stage B's driver is live, and nothing is committed to that folder under it.
- **Lineage 1's look:** its class only, as the driver's log prints it. Its manifest and decision are not copied and were not opened.
- **Not run: the agreement on unfamiliar teams** (PREREG §5.1, a reported CPU read). So 0.776 is the agreement on the students' own training games, and how much of the copy holds only on teams it trained on is not known.
- An Amendment 2 (a rate schedule for a second 20M) was drafted on the branch `grow1-lr`; it was never registered and is not needed.
- **Stage B:** the owner said yes on 2026-12-30, in the words the driver's log quotes, and it started at 18:04 PST that day. Nothing of it is on this page.
