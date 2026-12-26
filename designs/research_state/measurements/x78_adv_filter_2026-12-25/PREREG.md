# X78 — does training each update on the quarter of its rows with the largest advantage learn as well a game, at half the GPU time: PRE-REGISTRATION (2026-12-25)

**Tier: FULL. Status: REGISTERED by this file's landing commit, BLIND: before any training step of a filtered run and any game.** No
`rb_x78_*` run exists. **This file launches nothing: the GO is the orchestrator's.** After the first training step it changes only by a
dated amendment written before the step or the game it governs. FULL because its result decides the learner of every later long run
(`../../README.md` § Registration tiers).

**Proposed by** [`reviews/sota_review_2026-12-24.md`](../../reviews/sota_review_2026-12-24.md) §6.3 rank 1; the lever is built and tested
([`../tput_2026-12-24/README.md`](../tput_2026-12-24/README.md) §3b). **The template** is PLAIN-1's registration and kit
([`../plain1_2026-12-24/PREREG.md`](../plain1_2026-12-24/PREREG.md)), itself the fresh-cell frame's
([`FRAME.md`](../fresh_cell_frame_2026-11-17/FRAME.md)); §3.2 says where this leaves the frame.

**Words.** *The filter*: `--adv-filter-fraction 0.25`; an update ranks its rollout's decisions by how far each came out from what the
critic expected (the absolute advantage), trains on the top quarter and never forwards the rest. *Step*: one decision collected. *C*: the
control, BOUNDARY-1's three production runs (`rb_b1c_s5101`, `s5102`, `s5110`). *U*: the three panels of teams we never trained on
(`forum72`, `heldout72_hpfix`, `p72`). *pp*: percentage points of win rate. *rho*: the arm's GPU time a step over C's. *Critic*: the part
of the network that predicts the chance of winning. *ECE*: the average distance between that prediction and how often such positions
were won. *GPU-h*: hours of our RTX 3080 Ti. Intervals are two-sided 90 %.

## 0. One screen

| | |
|---|---|
| question | At the same GPU hours, does a filtered run beat an unfiltered one? At the same number of games, how much does it give up? Does its critic stay usable? |
| the arm | three fresh runs `rb_x78_s5401`–`s5403` (spare 5409) to 50M steps: C's command plus `--adv-filter-fraction 0.25 --grad-accum-steps 8` |
| the control | C, banked, **not retrained**. The arm's pin is C's pin plus one commit, the filter, which when off trains the same network bit for bit (§3.2) |
| decides | **equal GPU time**: the arm at 30, 40, 50M against C at rho × those (about 17, 22, 27M), 3 × 3 runs, head to head on U |
| beside it | **equal steps**: both at 30, 40, 50M. It bounds what a longer run may lose |
| the critic guard | read before any score, on positions held out by construction; fails the arm whatever its score (§6) |
| outcomes | `FASTER`, `FASTER-AT-THIS-LENGTH`, `NOT-SEPARATED`, `SLOWER`, `CRITIC-FAILED` (§8 has the exact words) |
| one look | at the end. The only early stops: no saving at 2M steps; two runs failing the critic guard |
| it can see | a level of 3.1 pp at best. If the filter costs nothing a game the expected lead at equal GPU time is about +10 pp (§5.3) |
| price | **≈ 17.5 GPU-h** (16 training, 1.5 look); **hard cap 22** |

## 1. What it can and cannot say

- **It can say** whether, from scratch and for the first five GPU hours of a run, the hours saved buy more than the dropped rows cost, and
  put a number on what is given up a game.
- **It is a bundle as published:** every loss term (policy, value, entropy, beliefs, opponent's action) sees the kept rows only, and
  the learning-rate controller reads the policy's change on kept rows. No outcome says which of these mattered.
- **It reads the first 50M steps, not a plateau.** A run is far from done there, which is what makes extra games worth something.
  C's banked ladder says a 1.85 times longer run was worth 10 to 13 pp in-house at every length to 300M (§5.3), so the trade is not
  known to change with length, but only its first part is measured here.
- **It is in-house.** On this very line the in-house gain kept coming from 60M to 300M while Kakuna stood still (X75). "Faster" means
  faster on this meter, never "closer to Kakuna".
- **A null (`NOT-SEPARATED`) cannot say** that the filter is free, that it costs nothing, or that it fails at another fraction, another
  number of passes or on a trained network.

## 2. The form: fresh runs, and why not forks of the finals

| | forks of the nominated finals (the swap line) | fresh runs (REGISTERED) | fresh runs with their own control |
|---|---|---|---|
| control | X76's round-1 finals, banked, at pin `9e97cad5` | C, banked, a checkpoint every 1M steps to 300M | three new runs |
| cost | ≈ 8.5 GPU-h of training + 1.2 | **≈ 16 + 1.5** | ≈ 45 + 1.5 |
| what extra games are worth there | +0.7 to +1.5 pp for a whole +20M round (X74's four crosses), so about half of that for the hours saved, against a gate that resolves ±0.8 | **≈ +10 pp** (§5.3) | the same |
| so it can show | damage only. "Level" would be the reading for a filter that learns and for one that does nothing | a gain, a cost, or neither | the same |

A plateau cannot tell a learner that uses its games well from one that wastes them; that is the question. **The magnet** (the swap's pull toward
a trailing copy) combines with the filter without a refusal and is then also computed on the kept rows only: the swap has no other
regulariser, so three quarters of its states would carry none. The pair has never been read, and this file does not read it: a filtered run on
the swap's recipe is a separate question that `FASTER` does not answer.

## 3. The arm and the control

### 3.1 The dose: ten passes, accumulation 8

| | C | the arm | |
|---|---:|---:|---|
| decisions collected an update | 98,304 | 98,304 | same |
| micro-batches of 2,048 trained, a pass | 48 | 12 | a quarter |
| `--grad-accum-steps` | 32 | 8 | a quarter |
| the two optimizer steps of a pass | 65,536 + 32,768 rows | 16,384 + 8,192 rows | each exactly a quarter |
| passes, optimizer steps an update | 10, 20 | 10, 20 | same |
| learning-rate controller, target, bounds; entropy 0.0125; clip; bf16 trunk; opponents; teams | | | same |

**Every optimizer step C takes, the arm takes on a quarter of its rows: the only difference is which rows are there.** Accumulation 32 is
refused (12 kept micro-batches hold no group of 32). 12 would halve the optimizer steps, 6 would make them equal-sized: each a second lever.
Fewer passes stay off: they are another lever (Q5-N read them: −1.54 pp [−4.99, +1.91], no class).

The resolved configs differ in exactly `adv_filter_fraction` and `grad_accum_steps` beside the seed and the name, at both step targets
([`lever_check_x78.json`](lever_check_x78.json), by the arm pin's own parser). `main.checkargs`: 0 unrecognised, it launches
([`checkargs_x78.txt`](checkargs_x78.txt)). The dry run stops at the two refusals an agent's shell owes, no visible card and nice 19
([`dryrun_x78.txt`](dryrun_x78.txt)).

### 3.2 Can the banked control serve? Yes, on evidence, and it is the orchestrator's to accept (§11 D1)

The filter exists only on today's main, and C trained at `15136b61`. **The arm's pin is `57f25b6f` (tag `x78-pin-57f25b6f`): C's pin plus ONE
commit, main's filter carried back** (18 files under `src/`, two of them new, and one row of the production recipe). G3 SIXES read an
arm at such a side pin against a control at the parent pin, and names D3, N1-P and X63-U as earlier cases.

- **Off, it is C's trainer, bit for bit.** The same command and seed, without the lever, at both commits, 8,205 steps through the real
  trainer on the CPU: all 1,649 weight and optimizer tensors equal ([`smoke.log`](smoke.log)). The learner's golden update reproduces its
  recorded bytes at the side pin, and the filter's own tests pass there (291 passed, [`pin_tests.log`](pin_tests.log)).
- **The frame's §7 says such an arm buys its own control** ("a re-pin that reads against the old cell would be
  the registrar's judgment, which this frame does not allow"). It was written with no side pin shown equal by execution in hand. This registration departs from it on that evidence. The price of not departing is +28.6 GPU-h.
- **What a banked control cannot remove:** C trained in November (driver not recorded, other jobs on the box); and three lucky seeds in C
  would pull this verdict, Q5-N's, Q6-N's and PLAIN-1's the same way. C's files pass the kit's guards at all six steps the look needs at rho 0.54, 17M to 50M ([`control_guards.log`](control_guards.log)).
- **Not covered by the bit-for-bit run:** the compiled learner on the card. The filter turns the compiled step's own advantage normalisation
  off; X14's runs have trained with that same switch on the card, and every launch runs the parity gate before its first update.

## 4. What every run must show

- **First start:** the child carries the registered tokens in order. **Any later start** resumes a file of its own run that is not a crash save
  and still carries both flags ([`x78_guard.py`](x78_guard.py) `starts`).
- **At 1M steps:** the kit's guards at the arm's pin; every update kept 24,576 of 98,304 rows by the filter's own logged counts, and the record's dose block
  says so (`lever`); the line counts, read from the run's `launcher_child.full.log` and never from the launcher's log (COOL's Amendment 2): no
  cosine line, no model-version FATAL; a missing child log is a failure, never a zero.
- **At 2M steps, the saving:** a step must cost at most 0.60 of what C's cost over the same window, which is an update cut to half. About 0.40 is
  expected there (early collection is fast, so the update weighs more than it does later). Above 0.60 the run is stopped: there is too little to test. This replaces a separate GPU cell.
- **At 50M:** the same guards again, the final's sha256, K9(b) PASS, and the critic guard.

## 5. The meter and the rule ([`x78_rule.py`](x78_rule.py), [`x78_look.py`](x78_look.py))

### 5.1 What is played

BOUNDARY-1's head-to-head cells: greedy both sides, mirrored pairs, 500 a cell and panel, `--seed 0`, one engine at C's pin, one device, each run's first
checkpoint at or after the named step.

| cross (3 × 3) | the arm at | C at | panels | role |
|---|---|---|---|---|
| equal GPU time | 30, 40, 50M | the first 1M mark at or after rho × that | U | **decides** |
| equal steps | 30, 40, 50M | the same | U (50M: home72 too, REPORTED) | **bounds the loss a game** |
| the yardstick | C at 50M | C at its equal-GPU-time step | U | REPORTED: what an arm that learns as well a game would have scored |

207,000 games, about 1.5 GPU-h. **The deals are fresh:** a cell's seed hashes both files' bytes, and the arm's do not exist. The yardstick
pairs C's own files and decides nothing; whether any earlier game used one of its cells was not searched. `python -m main.deals check` passes; head-to-head cells are outside its record, so the
freshness of these rests on the hash.

**rho** is the larger of two readings over 10M to 50M: the two arms' own seconds a step (the frame's registered meter), and the same with
collection charged to both at C's measured time. The filter does not touch collection, so a quieter box today is not credited to it.
Arithmetic from C's measured parts (42.1 s of update, 24.5 s of collection a cycle) gives 0.54.

### 5.2 The two numbers

`D_gpu` and `D_steps`: the three points' 3 × 3 tables averaged cell by cell, minus 50, with BOUNDARY-1's interval (each side's run-to-run
variance floored at 1.76² pp², 4 degrees of freedom). Averaging lowers the noise; the floor is not lowered for it, so the half-width stays at 3.06 pp or more.

- **At equal GPU time the arm must be ahead:** `D_gpu`'s lower end above 0.
- **At equal steps it may not be far behind:** `D_steps`' lower end above **−5 pp**. Why 5: C gained 9 to 17 pp (about 11) over each stretch of 1.85 times the
  steps, from 17M to 300M. If the loss a game stays what it is here, 5 pp is about half of what the saving buys at any length we have run.

A bound within 0.005 pp of its threshold fails its comparison.

### 5.3 Power ([`power.log`](power.log), seed 20261225; the spread is the frame's, 1.76 pp a run)

`g`, what C gained over the bought steps: **+10.9 pp** (the mean over the three points; +10.5 at 50M over 27M), from the 4,197 snapshot batches C's own training ladders banked,
each run against its earlier selves on pool teams ([`control_gain.py`](control_gain.py), [`control_gain.log`](control_gain.log)). Its size on U and between runs is unmeasured; the table carries smaller ones.

| true cost a game | g = +10.9: `FASTER` / `-AT-THIS-LENGTH` / `NOT-SEP.` / `SLOWER` | g = +7 | g = +4 |
|---:|---|---|---|
| 0 | **0.92** / 0.08 / 0 / 0 | **0.93** / 0.07 / 0 / 0 | **0.74** / 0 / 0.26 / 0 |
| −2 | 0.42 / **0.58** / 0 / 0 | 0.43 / **0.50** / 0.07 / 0 | 0.14 / 0 / **0.86** / 0 |
| −4 | 0.03 / **0.97** / 0 / 0 | 0.03 / 0.39 / **0.58** / 0 | 0 / 0 / **0.99** / 0 |
| −8 | 0 / 0.39 / **0.61** / 0 | 0 / 0 / **0.97** / 0.03 | 0 / 0 / 0.28 / **0.73** |
| −15 | 0 / 0 / 0.25 / **0.76** | 0 / 0 / 0 / **1.00** | 0 / 0 / 0 / **1.00** |

**In words:** a filter that costs nothing a game is called `FASTER` nine times in ten. One that costs 2 pp is called ahead almost always, and
half the time its long-run case stays open. This is why three seeds and 50M steps are enough here and were not for Q5-N: the effect that decides is large.

## 6. The critic guard

### 6.1 What is expected, computed before any run

The critic learns from the game's outcome, and the filter shows it a position only when the outcome surprised it. A position it rates 0.95 that is won teaches
nothing and is dropped; the one time in twenty it is lost is kept. So a calibrated critic is not where the filtered loss settles.
**Sized on C's own recorded games** ([`critic_pull.py`](critic_pull.py), [`critic_pull.log`](critic_pull.log); a table instead of a network, so a rough figure): keeping a quarter,
positions won 96 % of the time settle at 0.88, those won 1 % of the time at 0.20, and the average error is **6.7 points against C's 1.9**.
The order of positions hardly changes: it is a squeeze toward 0.5, and two numbers undo most of it.

**So a raw-calibration bar set at today's level would condemn the arm before it ran, for a fault that is cheap to repair.** The bars below fail what
cannot be repaired, and the raw number carries a debt of its own.

### 6.2 The meter

The value sidecar, on by default at this pin: every rollout, a 1/64 sample of ALL its rows (not the kept ones) with the value the critic gave when the
position was played and how the game ended. A row is written before any update could train on it: held out by construction. Rows against the run's own
snapshots, finished games; two numbers (a shift and a scale) fitted on 25 to 35M, scored on 35 to 50M, about 219,000 rows a run.

| measured on nine banked runs ([`critic_banked.log`](critic_banked.log)) | C | all nine | **a run FAILS at** |
|---|---|---|---|
| raw ECE | 0.019 to 0.021 | 0.010 to 0.021 | **≥ 0.10** (beyond the squeeze of 6.1: something else is wrong) |
| ECE after the two-number map | 0.003 to 0.004 | 0.002 to 0.004 | **≥ 0.02** (the damage is not a squeeze) |
| skill after the map (share of the outcome's variance the critic explains) | 0.287 to 0.302 | 0.287 to 0.312 | **≤ 0.265** (a tenth of what C's critic knows is gone; four times the spread of C's runs) |

**The arm fails when two of its three runs fail any bar:** `CRITIC-FAILED`, whatever its score. It is read at each run's end; a second failure stops the
experiment without a game. **`recalibration owed`:** a mean raw ECE at or above **0.05** is attached to any outcome. Then no search, evaluation meter or page may
read that network's win probability before the map is applied, and an adoption must say how.

**What the guard does not see:** calibration against unfamiliar teams or other opponents; the arms score their own games, whose closeness may differ.

## 7. The launch

### 7.1 One command ([`launch_driver.sh`](launch_driver.sh); the operator's note is `~/.cache/gen3ai/handoffs/x78_2026-12-25.md`)

```bash
# one lease (--max-hours 30: its default of 12 ends mid-experiment), nice 0, detached, the card visible, from main
setsid nohup designs/research_state/measurements/x78_adv_filter_2026-12-25/launch_driver.sh run <lease token file> <lease owner> > /dev/null 2>&1 &
```

It runs seeds 5401, 5402, 5403 one after another from `argv_x78_s<seed>.txt`, then plans, plays and decides the look. A finished step is skipped when the
same command is given again. Any failed guard is a HOLD: nothing further launches. A run is about 5.3 h, inside the 6 h restart interval.

### 7.2 GO conditions

The orchestrator's GO and the ruling on D1; the card free and healthy, no fault marker, the desktop off; both checkouts clean (the driver checks them:
`~/dev/gen3ai-worktrees/x78_pin`, `b1_look_pin`); a dry run that exits 0 from the launch shell (the driver runs it); free disk (24.6 GiB asked, 141 free).

### 7.3 Failures

PLAIN-1's PREREG §6.3 holds by reference with `rb_x78_*` for its run names (the pin's known faults are the same). A stopped run continues only on the orchestrator's ruling, from
its newest periodic checkpoint before the event, never from a crash save (`launch_driver.sh resume <seed> <step> …`). A run lost to its lever (divergence, memory, a
K9(b) VOID) is not replaced: the outcome is then `INCONCLUSIVE` and says so. Files lost or a wrong command: replaced once, from step 0, by seed 5409, by amendment.

### 7.4 Blinding

Training logs show in-loop win rates. Until the look is decided no one opens the runs' evaluation rows, `latest_eval`, ladder files or log text, or the look's ledger rows. The driver
prints exit codes, steps, seconds, guard verdicts and the critic's three numbers. The look is planned, played whole and decided once.

## 8. Outcomes: the exact words, and what each does

**x [a, b]** is `D_gpu`, **y [c, d]** is `D_steps`, both on U.

| outcome | the sentence, and nothing stronger | what follows |
|---|---|---|
| `FASTER` | "From scratch, for the first five GPU hours, a run that trains on the top quarter of its rows is ahead of today's learner by x pp [a, b] at equal GPU time, in-house on unfamiliar teams. At equal games it is y pp [c, d]: a loss of 5 pp or more is ruled out." | The filter is a CANDIDATE for the next fresh run of its kind, typed by the orchestrator with its own comparison. The default stays off until such a run confirms it. The filter with fewer passes is the next throughput read |
| `FASTER-AT-THIS-LENGTH` | "Ahead by x pp [a, b] at equal GPU time over the first five GPU hours; at equal games y pp [c, d], so a loss of 5 pp at equal games is not ruled out. Whether the lead lasts on a long run was not read." | No long run uses it on this evidence. Short runs and screens may. The orchestrator may extend the three runs to 100M (about 16 GPU-h, C is banked there) by an amendment |
| `NOT-SEPARATED` | "Neither learner is shown ahead at equal GPU time: x pp [a, b]. A lead beyond b or a deficit beyond a is ruled out, nothing between." | Not adopted: a throughput lever that does not show a lead buys nothing. With `LEARNS-LESS-PER-GAME` the sentence adds "and at equal games it is behind by y pp [c, d]" |
| `SLOWER` | "At equal GPU time the filtered learner is behind by x pp [a, b]: the dropped rows cost more than the hours they save, for this fraction, dose and length." | Dropped as built. The flag is deleted unless the orchestrator names a reason |
| `CRITIC-FAILED` | "Two of three filtered runs lost a critic we can use (the numbers). The score, if played, is reported and decides nothing." | Not used as built. The repair to test is a value loss on an unfiltered sample of rows, a build of its own |
| `INCONCLUSIVE` | "No read." | The orchestrator's; no replay without an amendment |

Always beside the outcome: `LEARNS-LESS-PER-GAME`, `LEARNS-MORE-PER-GAME` or `PER-GAME-NOT-SEPARATED` (from y), the yardstick, the critic's numbers and whether a
recalibration is owed. **No outcome** moves a baseline or the production config, is a claim against Kakuna, or speaks for forks, for the swap's recipe or for another network.

## 9. Cost and hard stops

| item | GPU-h | hard stop |
|---|---:|---|
| three runs to 50M at rho 0.54 (C took 9.55 h a run, of which about 4.3 h is the update's saved part) | ≈ 16 | **19.5 h of launcher wall**: no run starts unless the longest so far still fits |
| the look | ≈ 1.5 | 2.5 |
| **total** | **≈ 17.5** | **22** |

If no saving appears it ends within the first hour; if two critics fail, after about 11 GPU-h.

**The order on the card: X78 before PLAIN-1 (recommended, for a different reason than "it multiplies what follows").** PLAIN-1 as registered does not get cheaper: its
control is unfiltered, so its arm must be. X78 first because it is a quarter of the length, because GROW-1 and any long run after it are designed on its answer, and because on `FASTER` its three runs are a
ready control at C's pin for a filtered PLAIN-1: its 50M phase would then cost about 18 GPU-h instead of 34. That is a new registration and a different question, the orchestrator's to weigh. Against it: PLAIN-1 waits about 18 hours.

## 10. The registration's record

| check | result | file |
|---|---|---|
| the side pin's tests; the golden update with the filter off | 291 passed, 2 skipped | [`pin_tests.log`](pin_tests.log) |
| the CPU smoke at the side pin: the registered lever trained, SIGKILLed, restarted by main's launcher code with both flags; the two unfiltered runs equal bit for bit; the filtered final played against a C file at C's pin | every check holds | [`smoke_driver.sh`](smoke_driver.sh), [`smoke_check.py`](smoke_check.py), [`smoke.log`](smoke.log) |
| the resolved config; checkargs; the dry run | exit 0; exit 0; the two owed refusals | §3.1 |
| seeds and names 5401 to 5403, 5409 | no hit | [`seed_scan_x78.txt`](seed_scan_x78.txt) |
| the rule | hand-worked cases; equals `main.b1.cross` on 500 random tables | [`selfcheck.log`](selfcheck.log) |
| the look's plan on banked runs (Q5-N in the arm's place), decide and recheck on Q5-N's real rows | rho 0.695 as Q5-N registered; its committed verdict comes back on every view | [`look_rehearsal.py`](look_rehearsal.py), [`look_rehearsal.log`](look_rehearsal.log) |
| the driver: order, skips, caps, the critic stop, with heavy steps faked; its watcher on stand-in children | as designed: three bad starts stopped, two good ones left alone | [`driver_flow_rehearsal.sh`](driver_flow_rehearsal.sh), [`driver_flow_rehearsal.log`](driver_flow_rehearsal.log) |
| the driver's launch around the REAL launcher at the arm's pin, on the CPU at a debug shape: the start check on a real child, the lever guard and the line counts at a real first save, a clean end | `DRIVER-REHEARSAL OK`. Its first try failed on its own shape: a first save before any update has no filter scalar yet. In production the first save comes after about nine | [`driver_rehearsal.sh`](driver_rehearsal.sh), [`driver_rehearsal.log`](driver_rehearsal.log) |
| retention | `rb_x78_` is held from thinning by the same commit (`main.ops.archive_grooming.tiers`) | |

**Read before this landed:** C's, Q5-N's and Q6-N's public looks, step times and value sidecars; C's training ladders; X74's and X75's crosses. Not opened: any log or record of
COOL, Foul Play R1 or PLAIN-1.

**UNVERIFIED:** rho and memory on the card (§4 reads the pace at 2M; the update needs no more memory than C's, the micro-batch is unchanged); `g` on U; the filter's effect on the
rate the controller settles at (REPORTED); the pace guard and the kit's check-run on a real filtered run (first at run 1); the critic's squeeze in a trained network (6.1 is a table's).

## 11. Choices that change the question: the orchestrator's, before the GO

- **D1. The banked control at a side pin** (§3.2), against the frame's §7. Recommended: accept, on the bit-for-bit evidence. Refusing costs +28.6 GPU-h and breaks the 22 GPU-h cap.
- **D2. The critic's bars** (§6.2). Recommended: as registered. A stricter rule, "raw ECE at or above 0.05 fails", is defensible if an uncorrected win probability is what matters; by 6.1 it would most likely fail the arm whatever
  it plays, and then the honest order is to build the repaired value loss first and not to buy this run.
- **D3. The 5 pp margin at equal games** (§5.2).
- **D4. The order against PLAIN-1** (§9).

## 12. Amendments

### Amendment 1 (2026-12-26): a waiver of two provenance stamps in the kit's cross-run guard, found at the plan

**What happened.** The three runs trained to 50M with every guard OK (16.45 GPU-h). At 09:18:47 the look's `plan` refused, before
any game was played: "rb_x78_s540N: its last process differs from rb_b1c_s5101's in ['arch_source', 'recipe_source'] (beyond its
own keys and the declared lever)", for all three runs. Those two keys are provenance stamps, `production_config@<blob>`: the git blob
of `designs/production_config.json` at the run's own pin, `d22145ff7843` at the arm's pin `57f25b6f` and `8a9be0753ba9` at the
control's `15136b61`. The two files differ in exactly one line, `"adv_filter_fraction": 1.0` in `recipe.fresh`: the filter's own
default (off), added with the flag. The launch dry runs had already shown every architecture key equal to the production mirror and
every differing recipe knob typed.

**Why the rehearsal missed it.** The kit's guard (`main.b1.fresh.cross_problems`) assumes the arm trained at the control's pin. X78
is the first fresh arm at a different training pin. The look rehearsal (§10) put Q5-N in the arm's place, and Q5-N shares the
control's pin, so its stamps matched.

**The change, by the orchestrator's ruling (option d), in [`x78_look.py`](x78_look.py) only.** `src/main/b1` stays frozen until this
look is read. `pair_doc` passes `waived_cross` as `check_sides`' own `cross=` hook. Dropping the strings after `check_sides` returns
was ruled out because `check_sides` returns before the checkpoints' sha256 and the duplicate-checkpoint guard when any problem is
reported. `waived_cross`:
1. waives nothing when any run's fact is missing or has no recorded process: the kit's strings then stand, with the original reason;
2. requires both stamps to read `production_config@d22145ff7843` on all three arm runs and `production_config@8a9be0753ba9` on all
   three control runs, from the runs' own recorded last processes;
3. requires, from git, that those blobs are the two pins' files and that the parsed files differ in exactly
   `recipe.fresh.adv_filter_fraction` (absent, then 1.0);
4. calls the kit's unchanged `cross_problems` and drops only its exact string for each of the three registered arm runs with drift
   `['arch_source', 'recipe_source']`. Exactly three must be dropped, otherwise it refuses. One more drifting key makes another string,
   which refuses.
Anything else refuses as before. The waiver (keys, both values, the pins, the one-key difference and the strings dropped in each cross)
is written into `plan.json` as `provenance_waiver`.

**Checked.** [`waiver_check.py`](waiver_check.py), [`waiver_check.log`](waiver_check.log): 12 of 12 cases on the kit's own functions.
- Refused: a third drifting key, a wrong stamp on the arm or the control runs, a second difference between the two files, a blob that
  is not the stamp's, and a kit that yields two of the three strings.
- A run fact without its process waives nothing.
- Through `check_sides` with the waiver: every run's fact carries a sha256, and two equal checkpoints still refuse.

A real `plan` on the CPU from the amendment's worktree, written to a scratch folder, passed every other guard: the lever check, the
6 + 1 crosses, BOUNDARY-1's 50M bytes, and the lever's 508 of 508 filtered updates a run. Every cross carries six distinct sha256.
The waiver dropped exactly three strings in each of the six crosses.

**Unchanged.** No decision rule, panel, step, seed, pair count, rho formula or other guard has changed. No game had been played.
No score, win figure or eval row was opened.

**After this look.** A separate unit: `main.b1.fresh` compares provenance stamps by their content, with a rehearsal whose arm has a
different pin.

### Amendment 2 (2026-12-26, written after the outcome, as the orchestrator ruled while the chain was live): the look's play restarted with one declared compile cache; what the orchestrator saw before the outcome

**Operational: no rule, panel, seed, pair count, step, guard, code or registered file changed.** `x78_look.py` `play` sets
`GEN3AI_SHARED_COMPILE_CACHE=0` and declares no cache, so every panel process compiled into a private temp cache deleted at its exit
(`agents.model.compile_cache.ensure_hermetic_cache` at pin `15136b61`): about 11 of each panel's 14 minutes, against 13 to 16 s of play
a cell. As it ran, the look's 22 panels would have ended about 14:45 at about 5 GPU-h, past §9's 2.5. On the orchestrator's ruling
(10:30, from timings alone) the operator stopped the driver and the play's scope at 10:31:50, while `steps_30M` `forum72` was still
compiling (no cell of it played), and relaunched the same `launch_driver.sh run` line at 10:32:30 with
`GEN3AI_COMPILE_CACHE_DIR`, `TORCHINDUCTOR_CACHE_DIR` and `TRITON_CACHE_DIR` naming one new folder. Checked from the code first: a cross
marked played is skipped, a re-run of `play-many` with the same request resumes its recorded cells and builds no engine
(`main.h2h`'s `test_a_rerun_of_the_look_resumes_and_builds_no_engine`), and a second `family-register` on the same terms is accepted.
`heldout72_hpfix` of `steps_30M` resumed in 2 s; `forum72` paid the one compile; from the next panel on a first cell started 43 s
after its panel, with every load-time parity check passed and no private cache made. The look's play took about 2.2 GPU-h in all.

**Blinding.** While timing this, the orchestrator printed the tail of `steps_30M`'s `run.log` and saw one cell's win/loss line (one
cell of 66 by its count; the look played 198). It did not say which or what. Its ruling rested on timings alone, and it made no ruling on
the decision rule before the outcome. The operator saw no result line before the driver wrote `LOOK: NOT-SEPARATED`.

## 13. The read (2026-12-26): `NOT-SEPARATED`, `LEARNS-LESS-PER-GAME`

Decided once by `x78_look.py decide` at 11:44:20 PST and reproduced by `recheck`
([`record/verdict.json`](record/verdict.json), [`record/inputs.json`](record/inputs.json); the driver's lines
[`record/driver.status.txt`](record/driver.status.txt)). 198 cells, about 207,000 games on the card at pin `15136b61`, every cell whole,
no reason on any cross.

**§8's sentence:** "Neither learner is shown ahead at equal GPU time: −0.98 pp [−4.05, +2.08]. A lead beyond +2.08 or a deficit beyond
−4.05 is ruled out, nothing between, and at equal games it is behind by 6.77 pp [3.70, 9.83]" (`D_steps` = −6.77 [−9.83, −3.70]).
**Not adopted.**

| | 30M | 40M | 50M | averaged |
|---|---:|---:|---:|---:|
| equal GPU time (C at 18, 24, 30M: the runs' own rho 0.583) | −0.01 | −0.92 | −2.02 | **−0.98 [−4.05, +2.08]** |
| equal steps | −7.30 | −7.05 | −5.96 | **−6.77 [−9.83, −3.70]** |

- **The yardstick** (REPORTED): C at 50M against C at 30M on U, **+6.02 pp [2.96, 9.08]**: what the bought steps were worth to the control.
  The filter's loss per game at equal steps is about the size of what its cheaper steps buy.
- **The critic** (§6): no run failed the guard. Raw ECE 0.070, 0.066, 0.075 against C's about 0.02; the recalibration slope is about 1.56
  in each (the predicted squeeze toward 0.5). Recalibrated, its skill is 0.300, 0.297, 0.302 against C's 0.296 and 0.287. A recalibration
  is owed before any use of these critics.
- **Equal steps by view at 50M** (REPORTED): N −7.54, U −5.96, home72 −9.12, HF −7.80.
- **Cost:** training 59,213 s of launcher wall (16.45 GPU-h; the runs' pace 0.40 to 0.44 of C's pilot at 2M), the look about 2.2 GPU-h:
  about 18.7 GPU-h against a priced 17.5 and a cap of 22. One start a run; every first save, pace, end guard and critic line OK; no fault.
