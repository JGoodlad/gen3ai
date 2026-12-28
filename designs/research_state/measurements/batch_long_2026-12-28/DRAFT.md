# BATCH-LONG — does four times the data per update let the nominated finals climb again. DRAFT (2026-12-28)

**Status: DRAFT, awaiting the owner's yes. THE OWNER HAS NOT APPROVED THIS RUN. This file registers nothing, and
nothing is launched or queued.** No training step has run on the card. It becomes a registration only as a `PREREG.md`
landed before any training step, with every `<…>` below filled, after the owner has said yes to its cost. Until then no
`rb_batchlong*` run exists. Tier when registered: FULL ([`../../README.md`](../../README.md) § Registration tiers).

**Where it comes from.** Candidate 3 of [`reviews/next_card_2026-12-22.md`](../../reviews/next_card_2026-12-22.md) §2.
COOL's label `CANDIDATE (U NOT RESOLVED)` ([its PREREG](../cool_2026-12-22/PREREG.md) §9, §16) licenses this run OR a
larger read. That label is a lead in-house; it is not a Kakuna gain.

| word | meaning |
|---|---|
| the finals | X74's three nominated files at 460M steps (`rb_x74_swapdose_s7371`, `s7372`, `s7373`): the PARENTS |
| the control line | X76: the same parents trained on by the usual recipe, 98,304 rows an update; banked every 10M steps |
| `ctl10` / `ctl20` / `ctl40` / `ctl80` | the control line 10M, 20M, 40M and 80M steps after the parent |
| COOL | the finals + 20M with the learning rate decayed to near zero: +1.53 in-house pp over `ctl20` |
| rate | the learning rate; the finals' saved rate is 6.977e-5 |
| the controller | the trainer's rule that cuts the rate when the policy changes too much in an update and raises it when too little |
| KL | how much the policy changed in one update |
| noise ratio | the batch the policy gradient needs over the batch it gets; above 1, a step is mostly noise |
| the cross, U, in-house pp | G1's seven-reference meter on three panels of unfamiliar teams; one in-house point is worth about 0.55 Kakuna points |

## 0. One screen

| | |
|---|---|
| question | At equal games, does an update on four times the data make the finals stronger on unfamiliar teams? |
| the lever | `--rollout-target-samples 393216 --grad-accum-steps 128` (the control: 98,304 and 32) |
| the arm | `<arm A or arm B; proposed B>`. **A**, the review's: the rate is left to the controller. **B**: the rate doubled and held (`--fork-lr 1.3954082361682674e-04 --fork-lr-freeze`). §1.3 says why the choice decides what the run can say |
| the control, free | X76's banked files: `ctl40` (equal games) and `ctl10` (equal updates) for the first gate; `ctl80` and `ctl20` for the second |
| the first gate | the cross on U after +40M: `D_games` = the arm − `ctl40` (decides), `D_updates` = the arm − `ctl10` (says what a null means) |
| its reach | half-width 0.79 pp. A true +1.0 is seen 58 to 83 times in 100, a true +1.5 87 to 100 times (§5.3) |
| the second leg | +40M more, only on `AHEAD` |
| price | **32.4 to 34.3 GPU-h to the first gate, 64.5 to 66.9 in all**, from X76's and COOL's measured hours (§8) |
| fits? | host memory: measured at full size on the CPU, fits (§6.1). The card: it should not change, by the code read; not measured |
| the drafter's advice | **do not buy arm A; GROW-1 first; a cheaper test of the same question exists (§10)** |

## 1. The proposal, challenged

### 1.1 What else moves when the update grows by four

| | control | BATCH-LONG | source |
|---|---:|---:|---|
| updates in +40M | 406 | 102 | the logs; 40M / 393,216 |
| optimizer steps an update / in +40M | 20 / 8,120 | 20 / 2,040 | 10 passes × 2 (one full group of accumulated batches, one half group: 98,304 = 1.5 × 65,536 and 393,216 = 1.5 × 262,144) |
| anchor refresh: every 2M steps, at an update boundary | 21 updates, 2.06M steps | 6 updates, 2.36M steps | `Magnet.due` at the pin |
| the controller's first possible move, and its spacing | 8 updates, 0.8M steps | 8 updates, 3.1M steps | seven updates of cooldown in `AdaptivePPOCallback` |
| rows played by weights one update old | 7.8 % | about 2 % | 7,500 rows in progress at each trigger |
| noise ratio (median, 460M to 500M) | 13 / 35 / 22 by lineage | about 3 / 9 / 6 | the logs; divided by four |
| team win-rate pulls, noise and probe samples | per update | a quarter as many a step | the runbook's cadence table |

Self-play pool additions, evaluations and checkpoints count steps, so they do not move.

**The noise reading is only partly tested.** At four times the batch a step is still mostly noise on every lineage. A
batch that matched the gauge would be 13 to 35 times larger.

### 1.2 To first order, arm A is a smaller learning rate

Adam divides each step by a running size of the gradient. When most of the gradient is noise, four times the batch
roughly halves that size, so per step the drift nearly doubles and the wander stays. There are a quarter as many steps. Per game
played, **drift and wander both fall by about half**: what the old batch would do at about half the rate
([`step_size.py`](step_size.py), [`step_size.log`](step_size.log); a two-line MODEL, not a measurement).

- **A slow start on top.** The running size remembers 1,000 optimizer steps: 4.9M training steps at the old update
  size, 19.7M at the new one. A fork carries the parent's memory, so its first steps are about 0.55 of their settled size, 0.74 at +20M
  and 0.88 at +40M. Most of the first leg runs before the arm has settled.
- **The controller will probably not correct it.** COOL's forks measured KL against rate on this line: about
  rate^0.68, and under the controller's lower edge (0.005) only below 0.16 of the starting rate. The model's smallest
  step is about half. UNVERIFIED: no run of this line has trained at this update size.
- **COOL already tested smaller steps, more strongly and at half the price.** Its forks trained at 0.51 to 0.60 of
  the control's rate on average and ended near zero.

So arm A ahead would most likely mean "smaller steps help", which COOL already showed in-house. It would not show that
the line climbs again.

### 1.3 Could a null be told apart from "too few updates"?

**As proposed, no.** `NOT-SEPARATED` at +40M would fit two opposite facts: more data per update is worth nothing, or it
is worth something and the arm had a quarter of the updates to collect it. Two changes separate them.

| change | what it separates | cost |
|---|---|---|
| **read `ctl10` beside `ctl40`** | `ctl10` had the arm's number of updates on a quarter of the data. `D_updates` = `D_games` + (`ctl40` − `ctl10`): what the 304 missing updates were worth to the control is READ, not argued. The banked line says little: +0.68 and +0.41 pp for 140M and 160M steps | three more rows on the cross, **≈ 0.6 GPU-h, no training** |
| **arm B: double the rate and hold it** | under §1.2's model drift and wander per game then settle at the control's. The slow start leaves the first leg's average at about 0.7 of it (arm A: about a third), and the second leg's near 1. So `AHEAD` is hard to explain by smaller steps, and a null by too little movement: hard, not impossible, on the first leg | **nothing**: one more flag pair. The price is a second difference (no controller) and a KL no run of this line has trained at |

**Proposed: both.** What stays open even then: that remaining 0.7, and a benefit that needs more than 102 updates to appear. COOL's lever
showed itself in 203 updates and the second leg has 204, so a null at +40M is a bound for +40M, never "more data per
update does nothing".

Not proposed: a second trained arm at the old batch and half the rate. It is the clean control for arm A and costs
another 30 to 32 GPU-h.

## 2. What it can and cannot say

- **It can say** whether three siblings of one ancestor, trained +40M (+80M) at this update size and this rate rule,
  score higher on U than the same parents trained on by the usual recipe with equal games and equal GPU hours.
- **It cannot say** that the noise reading is right, that another batch size, rate or length would do the same, or
  anything about a line that is not at its plateau. It ranks no forks.
- **Every outcome is in-house.** No outcome before the Kakuna read is a claim against Kakuna. That read resolves about
  3 pp or more; a lead of +1.5 in-house pp is about +0.8 against Kakuna.
- **It adopts nothing.** `designs/baselines.json` does not move.

## 3. The arm and the banked control

| lineage | parent, step | the fork (arm B; arm A drops the `2x`) | `ctl40`, step | `ctl10`, step |
|---|---|---|---|---|
| 1 | `rb_x74_swapdose_s7371`, 460,088,622 | `rb_batchlong2x_s7381` | X76 round 2, 500,015,710 | 470,000,143 |
| 2 | `rb_x74_swapdose_s7372`, 460,062,308 | `rb_batchlong2x_s7382` | X76 round 2, 500,087,100 | 470,000,238 |
| 3 | `rb_x74_swapdose_s7373`, 460,062,946 | `rb_batchlong2x_s7383` | X76 round 2, 500,087,278 | 470,000,200 |

[`control_files.json`](control_files.json) names every banked file with its path and sha256; all fifteen (`ctl10`,
`ctl20`, `ctl40`, `ctl80`, and COOL's finals `cool20`) were re-hashed on 2026-12-28 and match their records.

- **Why the dose matches.** Same parent bytes, same typed seed, same pin, same fp32 trunk, and a target of 500,000,170
  steps. A fork ends at its first update past the target: about 500.20M, 0.2M (0.5 %) past the control.
- **What the arms do not share.** The control's +40M was two launches with a restart between them; a fork is one. The
  control trained in mid December. `ctl10` is a periodic checkpoint in X76's run dirs, not an archived final: **it must be
  copied to the archive at registration.**
- **Seeds.** Training seeds 7381 to 7383, the control's own, because a pair shares its seed.

## 4. The pin, the commands, and what was executed

**Pin `9e97cad5709da21a1f9d4d8846096c87eb17b1d0`**, the control's and COOL's. All four flags exist there.

```bash
# arm B, lineage N (1..3), one at a time, from main at nice 0 on the trainer cores, the GPU lease held. Arm A: drop the
# last line and the 2x in the name. (NOT TO BE RUN: a draft.)
python -m main.launcher --restart-interval-hours 24 --pin-commit 9e97cad5709da21a1f9d4d8846096c87eb17b1d0 \
  --model /home/goodlad/dev/gen3ai/models/rb_x74_swapdose_s737N/final_model.zip \
  --steps 500000170 --device cuda --trunk-precision fp32 --seed 738N --run-name rb_batchlong2x_s738N \
  --rollout-target-samples 393216 --grad-accum-steps 128 \
  --fork-lr 1.3954082361682674e-04 --fork-lr-freeze
```

| check (2026-12-28, CPU, nothing created) | result |
|---|---|
| `main.checkargs --argv … --pin …`, six argvs (three of each arm) | exit 0, 0 unrecognised, "still launches" (`checkargs_*.txt`) |
| `main.launcher --dry-run …`, the six | exit 3 at two refusals, both this shell's (the hidden card, nice 19); FORK role, the two flags TYPED, 39 knobs restored, architecture compatible, card healthy, disk 48.7 GiB free of 14.47 required (`dryrun_*.txt`). **A dry run that exits 0 from the launch shell is a GO condition** |
| the resolved config against X76's round-1 command, by the pin's own code | 194 keys, the same seven differ in every lineage: the two lever keys, `steps`, `run_name`, and the three derived keys that name them; arm B: nine, the two rate keys added ([`config_diff_argv.log`](config_diff_argv.log)) |
| the lever on a real process: [`smoke.sh`](smoke.sh), one small CPU fork at the pin with both flags × 4 and the anchor on | PASS: three updates of 8,192 rows where the parent's shape gives twelve of 2,048; logged effective batch 8,192 at each; the anchor's term trained on the larger buffer ([`smoke_check.log`](smoke_check.log)) |

**Guards to build before a launch** (COOL's driver and guards, renamed): the config guard with the keys above as its exact
expected set; an effective-lever guard on the LOG (`train/effective_batch` 262,144 at every update, 98 to 104 updates in
+40M, two optimizer steps a pass, `update_fit.json` rows 393,216; arm B: every logged rate 1.3954e-4); COOL's start,
count and K9(b) checks. **Not built.**

**Failures.** A HOLD on a fault, a failed launch or a guard FAIL, and a dated amendment before any resume. A restart
from a periodic checkpoint is sound here (no schedule to re-seed), never from `final_model_exception.zip`. It costs more
than the control's: the smoke's checkpoint at 16,000 steps still held the PARENT's weights, because games played since
the last update are counted in the step number and are lost with the process. That is up to 393,216 steps a restart.

## 5. The gate

### 5.1 What is played

The cross through a new `main.refcal.spec` entry `batch_long`: nine rows (`ctl40`, `ctl10`, the three forks) × seven
references × `forum72`, `heldout72_hpfix`, `p72` × 500 mirrored pairs, 189,000 games on the card at pin `15136b61`,
**schedule seed `<3>`**, one look. Seeds 0, 1 and 2 hold G1's and G3's, H1's, and COOL's games.
`<REPORTED extra: COOL's three finals as rows, +63,000 games, +0.6 GPU-h. Proposed yes: the run must be worth more than the 15 GPU-h file we have.>`

The Kakuna read, if it comes: unit seeds `<1230–1269>`. [`deals_draft.log`](deals_draft.log): `main.deals` finds both
proposed claims fresh against all 65 committed ones, and refuses the same manifest on COOL's seed. The archive's cell
directories were not scanned (some are blind); the registration does that.

### 5.2 The rule

COOL's statistic, unchanged, on each contrast: the mean of three paired leads, 90 % interval, variance the larger of the
sample's and the floor. `AHEAD` = the lower end above 0; `BEHIND` = the upper end below 0; else `NOT-SEPARATED`; an end
within 0.005 pp of 0 is `NOT-SEPARATED`; a missing leg or cell is `INCONCLUSIVE`. `D_games` decides the class. `D_updates`
only chooses between two sentences of §9.

### 5.3 Power ([`power.py`](power.py), [`power.log`](power.log))

| spread of a pair's lead (SD, pp) | false `AHEAD` | +0.5 | +0.8 (the review's GUESS) | **+1.0** | **+1.5** |
|---|---:|---:|---:|---:|---:|
| 0.37, COOL's own | 0.000 | 0.08 | 0.51 | 0.83 | 1.00 |
| **0.60, the three fork reads pooled (G3, H1, COOL)** | 0.010 | 0.18 | 0.48 | **0.70** | **0.97** |
| 0.84, the floor the rule assumes | 0.038 | 0.22 | 0.43 | 0.58 | 0.87 |
| 1.17, if +40M forks spread 1.4 times the floor (a guess) | 0.075 | 0.22 | 0.36 | 0.46 | 0.71 |

Those three reads were +20M forks. How far +40M forks spread is unmeasured; the control's own paired changes over 140M
and 160M have an SD of 0.40 and 0.54.

### 5.4 Blinding

COOL's §7. No read game while a fork trains. No cell, row mean or trainer evaluation line is read before the third U leg
is in; cell counts and status files only; the class is computed once, from the three reports.

## 6. The two checks the review left UNVERIFIED

### 6.1 Host memory: measured, it fits

The pin's own arena, game log, fill and buffer at full size, on the CPU, no network
([`host_memory.py`](host_memory.py), [`host_memory.log`](host_memory.log)); 12,379 bytes of observation a row:

| rows an update | arena declared (rows) | held between updates | peak, once an update |
|---:|---:|---:|---:|
| 98,304 | 4.2 GiB (362,496) | 2.5 GiB | 3.5 GiB |
| **393,216** | 7.7 GiB (657,408) | 9.4 GiB | **13.6 GiB** |

- **+10.1 GiB at the peak.** The peak is the buffer's flatten and its refill, a few seconds an update.
- A real trainer's process was measured at 9.5 to 11.4 GB on this recipe's shape (ledger, 2026-10-16), its process tree at 14.5
  GiB median and 18.4 GiB worst over 21 runs (`designs/ops/testing.md`). So **about 25 GiB, 28.5 at worst, on an 89.7 GiB box.**
- **The agents' memory rule reserves 28 GiB for the trainer and everything else, 9.5 of it not the trainer's.** With this
  run it must be raised: `GEN3AI_HEAVY_RESERVE_GB=39` (in every agent shell) for as long as it trains.

### 6.2 The update-fit check: by the code, unchanged; not measured

The startup check runs one real update over a fixture of the full declared size and refuses under 1,024 MiB of headroom.
X76's record at 98,304 rows: demand 8,942 MiB, headroom 1,830. At the pin nothing on the card grows with the update:
micro-batches are gathered on the host and at most two are on the card, accumulation adds into the same gradient, the
anchor's pass runs in bounded flushes, and the per-update probes read one micro-batch. So 128 groups instead of 32
should cost time and no memory. **Unmeasured without the card:** the demand itself, the allocator's fragmentation over
four times the micro-batches, the compiled learner at this accumulation, and the real speed.

## 7. The cells to measure on the card before any launch ([`gpu_cells.sh`](gpu_cells.sh); NOT RUN)

It needs the GPU lease AND a named approval, and refuses without either, because it trains throwaway updates.

| cell | what it reads | minutes |
|---|---|---:|
| `batch4x2` (arm B; `batch4` for arm A) | the launcher's child command for lineage 1, two real updates in a scratch folder: the fit check's demand and headroom, `train_ms`, `collect_ms`, KL at each update, the process tree's host peak | ≈ 20 (5 of startup, 12 of updates); up to ≈ 37 if the compile cache misses (a resumed child once took 21 minutes to start) |
| `ctl1` (optional) | four updates at the control's shape: today's speed | ≈ 12 |

[`gpu_cells_read.py`](gpu_cells_read.py) prints PASS only if the update holds 393,216 rows at an effective batch of 262,144,
two optimizer steps a pass, headroom ≥ 1,024 MiB, ≥ 1,000 steps/s, host peak ≤ 30 GB, KL ≤ `<0.04>`. Else HOLD.

## 8. Cost and hard stops

| item | GPU-h | from |
|---|---:|---|
| cells | 0.35 (0.6 on a cache miss) | §7 |
| three forks, +40M | **30.2 to 32.1** | X76 rounds 1 and 2: 115,685 s for the same +40M (32.13 h). COOL: 54,343 s for +20M, twice that is 30.19 h |
| the first gate, 189,000 games | 1.85 | COOL's three legs: 126,000 games in 4,437 s |
| **to the first gate** | **32.4 to 34.3** | COOL's three rows as REPORTED: + 0.6 |
| three forks, +40M to +80M | 30.2 to 30.7 | X76 rounds 3 and 4: 110,468 s |
| the second gate | 1.85 | |
| **in all** | **64.5 to 66.9** | the review said ≈ 32.2 and ≈ 64.4, without the cells and `ctl10`'s rows |
| Kakuna, only after a second `AHEAD` | 0 | COOL's: 17.8 h of three CPU lanes |

An update costs the same per row in both shapes as far as the code says; §7 checks it. **Hard stops:** no fork starts past
`<37>` GPU-h of launcher wall in a leg; one launch past `<13.0>` h is stopped by its process group (HOLD); `<75>` GPU-h in
all. **Disk:** 48.7 GiB free (95 % used); a fork's guard asks 14.47 GiB, and COOL's thinning step runs between forks.

## 9. Outcomes, their exact sentences, and what follows

| after +40M | sentence | what follows |
|---|---|---|
| `D_games` `AHEAD` (arm B) | "Trained +40M on four times the data per update at twice the learning rate, the nominated finals are ahead of the usual recipe at equal games by D pp [lo, hi], in-house on unfamiliar teams." | the second leg, then its gate against `ctl80` and `ctl20` |
| `D_games` `AHEAD` (arm A) | the same with "at the usual learning-rate rule", and: "smaller steps would explain it as well as more data." | the second leg `<or arm B first: proposed>` |
| `NOT-SEPARATED`, `D_updates` `AHEAD` | "At equal games it is not separated from the usual recipe. At equal updates it is ahead: an update on more data is worth more, and there were too few of them." | the orchestrator's choice; the second leg is NOT automatic |
| `NOT-SEPARATED`, `D_updates` not `AHEAD` | "Four times the data per update bought no lead we can see in +40M, at equal games or at equal updates." With both intervals | the batch closes in fork form on this line; the next model question is a new network |
| `BEHIND` | "Four times the data per update cost in-house play at equal games." | the same |
| `INCONCLUSIVE`, VOID | none | a dated amendment, or nothing |
| after +80M: `AHEAD` | "… after +80M …", and whether the lead grew, as a description | the Kakuna read (COOL's spec, fresh seeds), then **an X71-style exploitability probe, a veto before any nomination** |
| after +80M: not `AHEAD` | "The lead at +40M did not hold at +80M." | no Kakuna game; not a candidate |

**Never licensed:** adoption; "the noise reading is right"; "more data per update does nothing"; a claim about another
batch, rate or length; anything from the trainer's own evaluation lines; the in-house lead quoted as a Kakuna gain.

## 10. The drafter's opinion (a judgement, for the owner and the orchestrator)

1. **Arm A is not worth its hours.** Its likeliest success repeats COOL at twice the price, and its null closes little.
2. **Arm B asks a real question with a lower chance of a lead.** The model says it should equal the control. GUESS:
   P(`AHEAD`) about 0.15 to 0.2 for B and 0.35 for A.
3. **GROW-1 first** ([`../grow1_2026-12-24/DRAFT.md`](../grow1_2026-12-24/DRAFT.md); its own estimate ≈ 46 to 53 GPU-h, 75
   with a second distillation leg). It asks whether size is the limit at our level, which no read has answered, and a
   negative answer would redirect the programme. Its risk is higher: its sizing cells are still being
   run (one is being diagnosed), so its cost and fit are estimates.
4. **A cheaper test of "is there hidden progress?" exists and is not drafted:** COOL's 20M cool-down from X76's three
   620M finals, read against COOL's three finals. If 140M steps of noisy training stored strength that a cool-down
   brings out, the later cool-down is ahead. About 15.1 GPU-h of training and 1.2 of cross; every other file is banked.
5. **The other half of COOL's licence costs no GPU:** a larger Kakuna read of files we already have.

## 11. Open choices, UNVERIFIED, hazards

**Open:** arm A or B; whether to buy it at all; COOL's rows in the gate; the anchor's refresh (kept at 2M steps here; 8M
would keep 21 updates a refresh and adds a third difference); schedule seed 3 and unit seeds 1230–1269; the hard stops;
the KL ceiling.

**UNVERIFIED:** everything on the card (§6.2, §7); §1.2's model; arm B's KL and stability at twice the rate (the one read of
a higher rate, LR-F at P\*, 1.7 times, came out at −1.13 pp [−2.45, +0.18]); that a restart or the second leg re-applies arm
B's held rate at this pin; the spread of +40M forks.

**Hazards.** (1) The agents' memory reserve (§6.1). (2) A restart loses up to 0.39M steps (§4). (3) A checkpoint's weights can be 0.39M
steps older than its name. (4) Disk at 95 %. (5) `ctl10` lives only in `models/` and must be held from thinning. (6) At this
pin a crash inside training makes the launcher resume the crash's own save: COOL's rule voids it, and so must this one.

## 12. What is beside this file

`argv_*`, `checkargs_*`, `dryrun_*` (`batchlong` = arm A, `batchlong2x` = arm B); `control_files.json`; `host_memory.py` with its
log and two records; `smoke.sh`, `smoke_check.py` and its log; `step_size.py`, `power.py`, `config_diff_argv.py`,
`deals_draft.py` with their logs; `gpu_cells.sh` and `gpu_cells_read.py`, never run on the card. Written by a
worker agent on the orchestrator's dispatch. No game was played for it and no win figure of a run was read.
