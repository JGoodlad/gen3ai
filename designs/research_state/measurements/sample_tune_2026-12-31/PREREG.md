ORCHESTRATOR-GO: the orchestrator, 2026-12-31, on the owner's words of the same day "I would love it if it piloted the sample teams better than the rest. Yeah, let's go with that." and of 12-30 "In general run without asking me"

# SAMPLE-TUNE — does a short fork that practises Smogon's 32 sample teams pilot them better, and does it still hold on unfamiliar teams? PRE-REGISTRATION (2026-12-31)

**Status: REGISTERED by this file's landing commit, before any training step of a fork and any game of either meter.** No `rb_samp_*` run exists. **Registered while GROW-1's
gate B was unread, and it launches only once GROW-1's stage B has ended and released the card.** Nothing below changes after the first training step except by a dated amendment written before the
step or the game it governs. **Tier FULL.** The question is the owner's, 2026-12-31: "it's fine for it to pilot all teams generically, but I would love it if it
piloted the sample teams better than the rest", by "a little fine tuning on top". The orchestrator's rulings are quoted in §1.3.

**Words.** *The 32*: the teams on Smogon's ADV OU sample-teams thread, read 2026-12-31. *The finals*: X74's three nominated
networks at 460M steps, the parents. *COOL*: the finals trained 20M steps more while the learning rate fell to near zero, 2026-12-25;
**the control here.** *X76*: the finals + 20M at the usual rate. *U*: the three panels of teams no network trained on (`forum72`,
`heldout72_hpfix`, `p72`). *The cross*: the in-house meter, a file against seven frozen networks, 500 mirrored pairs a cell, both sides
greedy. *pp*: percentage points of win rate. *Kakuna*: Metamon's strongest public model.

## 0. One screen

| | |
|---|---|
| lever, one | 40 % of our own side's team draws come from the 32: `--team-mix smogon32_v1@ALL:0.4 --team-mix-sides trainee`. Counted at the training pin: the 32 go from **8.7 % to 45.1 %** of our side's games, about 1,230 to 6,360 games a team a fork. The opponents' teams do not change. No distillation, no teacher |
| arm | three forks, one a lineage: `rb_samp_s7381`–`s7383`, 460M → 480,000,170 steps |
| control, already trained | COOL's three finals: the same parents, seeds, steps and learning-rate schedule. **The resolved configs differ in the lever and the run's name, nothing else** (194 keys, by the pin's own code; §4) |
| question 1 | `S`: fork minus control on the 32 (both sides pilot them). AHEAD if the 90 % interval is above 0 |
| question 2 | `U`: fork minus control on unfamiliar teams. HOLDS if the interval is above **−1.5 pp** |
| both pass | `TUNED`: then Kakuna, both sides on the 32, 9,600 games on the CPU |
| can see | question 1: a true +1.5 pp 77 to 93 times in 100, +1.0 about half the time. Question 2 passes a true zero 80 to 97 times and a true −1.5 about 1 to 6. Kakuna: +3 pp nine times in ten, +2 two in three, +1 one in four |
| price | **about 18 GPU-h** (15.1 training, 2.9 crosses) and 9 h of three CPU lanes if Kakuna plays |
| expected | **about even odds that question 1 passes** (§2): most of any gain on the 32 is probably what training on gives anyway |

## 1. The parents and the control

### 1.1 The rule

**Parents: X74's finals, whichever way GROW-1's gate B reads.** Gate B `AHEAD` adds a second step and does not replace the first:

| gate B | step 1 | step 2 |
|---|---|---|
| `NOT-AHEAD`, `INCONCLUSIVE`, stopped or not read | this registration, ≈ 18 GPU-h | none |
| `AHEAD` | this registration, ≈ 18 GPU-h | only if this reads `TUNED`: the same lever on GROW-1's three stage-B finals, **its own registration** |

Why not GROW-1's finals first. They have no equal-dose continuation, so three control forks must be trained beside the three tuned ones: at
the 13.2 GPU-h per 40M steps its PREREG §8 prices, 6 × 6.6 = **39.6 GPU-h, about 43 with the crosses**, against 18 here. A tuned fork against its
frozen parent alone would not answer (ledger `L11772`: plain continuation gained +2.09 pp [+0.47, +3.79] on the taught teams and
nothing on the untaught). If gate B reads `AHEAD`, cooling those finals is worth doing on its own evidence, and those cooled finals would be step 2's
control, so its extra price is about 20. **UNVERIFIED:** that the lever does on the larger network what it does here.

### 1.2 Why COOL is the control, and not X76's round-1 finals

The dispatch named X76's round 1, which verifies too (same parents, seeds, steps; `alt_x76_control/`: the config differs in the lever alone; kept as a record
and not registered). COOL was chosen, ruling 2 of §1.3, for these reasons:

- **The product.** COOL's finals beat X76's by **+1.53 pp [+0.73, +2.32]** in-house on U (its PREREG §15). A tuned fork at X76's rate would
  start about that far behind the network we would otherwise hand the owner, and would need another 15 GPU-h of cooling and another read to be usable.
  A tuned fork on COOL's schedule comes out finished.
- **The question is as clean:** one lever, a free control, the same steps.
- **The cost of the choice:** the schedule halves the average learning rate, so the extra practice moves the network less than at the usual
  rate. If the lever only works at a high rate, this design misses it.

### 1.3 The orchestrator's rulings (2026-12-31, quoted)

G3 SIXES' and H1's outcomes both say no further team-mix or recipe fork is registered on these lineages (their PREREGs' §15; COOL was the one named exception), so this registration needed a ruling.

1. "G3's and H1's closures are set aside for this one registration. Those reads closed team-mix and recipe forks as levers for strength on UNFAMILIAR teams. This asks a different question, whether named teams can be
   practised, and the owner asked for it by name. Nothing else those verdicts closed is reopened."
2. "COOL's finals are the control, for your §1.2 reasons."
3. "Parents: X74's finals whichever way gate B reads, as §1.1 says. A step 2 on GROW-1's finals needs its own registration."
4. "Bars, power, share 0.4, seeds, the reported rows and the cost caps stand as drafted. Keep the parents' rows: they answer how much plain continuation gave."
5. "The 7-hour limit on one launch: Training Oct stops it by hand from its own watch."

## 2. The evidence, for and against

| read | what it did | result | what it says here |
|---|---|---|---|
| X60-T (ledger 2026-11-11) | half of both sides' teams from 2,295 human teams, P\* + 20M, 8 seeds | in-house, 72 of the corpus's own teams **+1.69 pp [+1.08, +2.30]**; home72 **−2.12 [−2.99, −1.25]**; forum teams −0.34 [−1.14, +0.46] | practising named teams works, is worth about 2 pp, is paid on the other pool teams, and does not reach unfamiliar ones either way |
| X52 (2026-10-23) | P\* + 5M piloting only 36 forum teams | Kakuna: practised +3.2 pp [−0.2, +6.8] | a few pp a team at most |
| A3′ (2026-12-05) | 36 % of games against five teams | the forks' score on those five +10.0 pp | concentrated exposure to very few teams moves a lot; ours is 32 teams, not 5 |
| C1, `L09351` | 40 % of our draws on taught teams, no distillation loss | untaught teams +0.00 pp [−3.25, +3.44] at +2M | no measurable harm at this share, at a tenth of our dose and on 8 teams |
| `L11772` | plain continuation | +2.09 pp on taught teams | the control must be an equal-dose continuation |
| G3 SIXES (2026-12-21) | half of both sides' teams from new sixes, these parents | U +0.14 pp [−0.65, +0.94]; pool −0.64 [−1.64, +0.36] | diluting the pool cost these lineages nothing measurable on U |

**Against it: the 32 are not new to the network.** At today's share the finals have already played each of them something like 28,000 times; a tuned
fork adds 6,360 where the control adds 1,230. X60-T's teams had never been practised. So I expect +1 pp (0 to +2.5, a GUESS), and about even odds of
AHEAD.

**Where we stand (post hoc, a finished read, [`pin_checks/post_hoc_split_z12.log`](pin_checks/post_hoc_split_z12.log), re-derived today):** in Z1/Z2 the finals won
65.1 % [61.1, 68.7] of 1,692 games against Kakuna when we piloted one of the 32 (P\* 57.3 % [51.6, 62.5]) and 62.6 % on the 40 promoted sample teams;
the difference, +2.5 pp [−3.0, +8.1], is not separated from zero. On unfamiliar teams they win 52.4 %. **So the network already does what
the owner asked against unfamiliar teams; what is open is whether it can do it by more.** A team's own rate mixes its strength with our piloting,
so none of these says how well we pilot a team.

**Why 0.4.** It is the largest share of our own draws measured without harm off the taught teams (`L09351`). At 0.2 each team gets 3.1 times the control's practice, at
0.4 5.2 times, at 0.6 7.3 times. X60-T's 0.5 (both sides) cost 2 pp on the other pool teams; at 0.4 on one side the rest of the pool keeps 49 % of our draws.
A smaller share would mostly miss question 1's bar.

## 3. The teams

`src/utils/team_corpora/smogon32_v1/` ([`build_smogon32.py`](../../../../src/utils/team_corpora/build_smogon32.py)): 31 of the 32 are our own `data/teams/sample` files byte for
byte. **Curse RestLax ForreDol is the live paste, not ours.** The thread dropped Dugtrio's `IVs: 30 SpD / 30 Spe`; its Hidden Power stays Bug at 70, but after our
IV fix its Speed is 372 where ours is 371 and its Attack and Defense one point lower. So it is a different team, by three points, and the corpus takes the live one.
`data/` is not touched. **The held-out rule reads 0 hits** (the most sets shared with one held-out team: 3, on `forum72` and `forum216b`; refused at 4), at
main and at the training pin. This is the one corpus that is in the pool on purpose; the pool-widening builders' rule that a corpus excludes `home72` is a builder's
rule, not the guard's, and nothing was loosened.

## 4. One lever, shown

- **The training pin** `aa8e613f4585573448a9f58b4539531e8825312f` (tag `sample-tune-pin-aa8e613f`) = COOL's `9e97cad5` + one commit: the corpus's two files and one
  registry line (G3's pattern). `checkargs` exit 0 and the launcher's dry run on all three argvs: `checkargs_samp_*`, `dryrun_samp_*`. **The dry runs exit 3 at two
  refusals, both this shell's** (the card hidden, nice 19).
- **The resolved config against COOL's, by the pin's own code** ([`config_diff_argv.log`](config_diff_argv.log)): four differing keys of 194 a lineage: the run name, the two
  flags, and the set that lists typed flags.
- **What is really drawn** ([`pin_checks/draw_shares.log`](pin_checks/draw_shares.log), 200,000 draws a side at the pin): ours 45.13 %, the opponents' 4.78 % and the evaluator's 8.73 %
  unchanged.
- **The trainer's own startup phase** ([`pin_checks/startup_team_phase.txt`](pin_checks/startup_team_phase.txt)): share 0.40 on the trainee side only, 0 held-out hits, 31 teams pack as a pool
  team (the 32nd is the live paste). The 32 pack identically at the training pin, the read pin and main; none carries Frustration, the pin family's packing defect.
- **Every label path** ([`pin_checks/soak_at_training_pin.json`](pin_checks/soak_at_training_pin.json)): 640 games on the pin's environment, 0 errors.

### 4.3 The guards of a running fork

COOL's, which ran clean on its three forks, plus three for the team mix: the flags in every start's child argv, the trainer's own team-mix line once a start, and
**the run's count of games by team** (counts only, no win figure): the lever takes a known bite out of it, 0.6 of the control's; G3's three real forks read 0.50 at their share of
0.5. All are tested on real banked records with planted defects ([`tune_tools_test.py`](tune_tools_test.py)).

## 5. The launch

`launch_driver.sh run <lease token file> <lease owner>`, detached, from a nice-0 shell in the main checkout. `ready` in place of `run` makes every check and the three dry runs and launches
nothing. **It refuses while any GROW-1 driver or run is alive, and unless the GPU lease is held under the caller's name.** It is COOL's driver; with the real launcher it has not run under this registration. The lease must outlast the
launches: 24 hours covers the three forks and the reads.

### 5.2 Before the launch

1. This file is on main with its GO line, and **GROW-1's stage B has ended and released the card** (the driver checks the process table and the lease).
2. **The corpus is on main:** main's launcher parses `--team-mix` itself and refuses an unknown corpus (executed: exit 2).
3. The GPU lease is held; the card is healthy; `ready` prints `READY`; free disk is above the dry run's figure (11.2 GiB asked, 59.4 free today; a fork writes about 6).
4. The three parents and three controls hash as registered (`make_files.py check-parents`, run today: 6 files, 0 bad).
5. **Not needed for the launch, needed for the reads:** `refcal_smogon32.patch` on main (§6), which must wait until GROW-1's stage B has ended.

### 5.3 VOID, HOLD, restarts

COOL's §5.3 and §5.4 hold by reference, with this pin, this control and the guards of §4.3. A fork is VOID if any guard fails at its end. A VOID, a failed launch or a fault is a
HOLD: nothing further starts, and a resume is a dated amendment and the orchestrator's ruling. **At this pin a crash inside training makes the launcher resume a save that restarts the
schedule wrongly**; the driver stops such a start within seconds. Hard stops: 19.0 GPU-h over the three launches; **a single launch past 7.0 h is stopped by hand by Training Oct from its own watch** (the launcher's process group, by its id), because the driver has no stop of its own for that; that fork is VOID.
A fork's evaluation lines are not a meter here and are not read.

## 6. The in-house read

`read_legs.sh <lease token file>` plays and reads it. All legs at the read pin `19a9090497adcf76fa3e9cb00687eeacfe24333e` (tag `sample-tune-read-pin-19a90904`): COOL's read pin
`15136b61` + the panel `smogon32`, its registry entry and its Kakuna cell, and nothing that plays.

| cross | rows | games | schedule seed |
|---|---|---:|---:|
| the 32, twice (`samp_tune`, `samp_tune_s2`) | control 3, tuned 3, **parents 3 (REPORTED)** | 2 × 63,000 | 10, 11 |
| U, three panels (`samp_tune`) | control 3, tuned 3 | 126,000 | 10 |
| pool teams (REPORTED, after the gate) | control 3, tuned 3 | 42,000 | 10 |

The seeds are free by `python -m main.deals check` (0 undeclared); 9 is the draft of GROW-1's same-size control. The control is played fresh beside the forks. **`refcal_smogon32.patch`** teaches the cross tool the panel leg and
the side pin; it is not applied on main, because the live GROW-1 driver compares those files with its own copy; until it is, `main.deals` does not hold seeds 10 and 11 for this cross. With it applied: 342 tests of the cross pass, and a 28-game CPU rehearsal of the `smogon32` leg ran end to
end ([`pin_checks/rehearsal_smogon32_cpu.log`](pin_checks/rehearsal_smogon32_cpu.log)).

**The rule** ([`tune_rule.py`](tune_rule.py), [`selfcheck.log`](selfcheck.log)) is COOL's statistic: d = tuned minus control, a lineage at a time; D their mean; the 90 % interval's variance is the larger of
the sample's and a floor of 0.5 pp of luck a fork plus the games' own noise.

| | class |
|---|---|
| **S**, the 32 (14 cells a file) | `AHEAD` lower end > 0; `BEHIND` upper end < 0; else `NOT-SEPARATED` |
| **U**, unfamiliar (21 cells a file) | `HOLDS` lower end > −1.5; `COSTS` upper end < −1.5; else `NOT-SHOWN` |

An end within 0.005 pp of its bar takes the middle class. Both questions must pass, each at one-sided 95 %, so asking two needs no correction. **Why −1.5:** it is what COOL's cool-down bought on U (+1.53). A tuned network
that lost more would be no better on unfamiliar teams than the uncooled ones; by G1's slope 1.5 in-house is about 0.8 pp against Kakuna. A tighter bar of −1.0 would fail a truly harmless lever three to four times in ten.

### 6.3 Power ([`power.log`](power.log); 100,000 draws a cell, the game noise from COOL's own legs)

| how much the gain differs by lineage / fork luck (SD, pp) | false AHEAD | S sees +1.0 | +1.5 | +2.0 | +3.0 | U passes a true 0 | −0.5 | −1.0 | −1.5 |
|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| 0 / 0.3 | 0.02 | 0.61 | 0.93 | 0.99 | 1.00 | 0.97 | 0.69 | 0.19 | 0.01 |
| 0 / 0.5 | 0.04 | 0.53 | 0.83 | 0.96 | 1.00 | 0.87 | 0.58 | 0.22 | 0.04 |
| 0.5 / 0.5 | 0.05 | 0.49 | 0.77 | 0.92 | 1.00 | 0.80 | 0.53 | 0.22 | 0.06 |
| 1.0 / 0.5 | 0.08 | 0.41 | 0.62 | 0.80 | 0.97 | 0.65 | 0.42 | 0.22 | 0.08 |

COOL's, H1's and G3's pairs on these lineages spread like the first three rows. **Read plainly:** a gain under about +1 pp will usually be missed, and a real loss of half a point on unfamiliar teams fails question 2 four times in ten.

## 7. Order and blinding

Nothing is played while a fork trains. After the last fork: `make_files.py archive`, `arm`, `slots` and a files amendment on main, then `read_legs.sh`. No leg's output is opened before `gate.json` exists. One look a leg.

## 8. Kakuna, only on `TUNED`

[`read_spec_kakuna.json`](read_spec_kakuna.json): the six files, both sides on `smogon32`, greedy, unit seeds 1230–1309 (free by `main.deals`; no archived cell carries one), 1,600 games a file, 9,600 in all; `check-spec` at the read pin exits 0 with no play-path
difference. `install_panel.py` first copies the 32 files into our archive and Metamon's team cache (not run). **The class** is `tune_rule.py verdict`'s: tuned minus control on the same deals, `POSITIVE` / `SPANS-ZERO` / `NEGATIVE`. The 32 are the whole list and not a
sample of teams, so the interval carries no team-sampling term; the project's team-clustered interval is printed beside it. Half-width **1.6 pp** ([`kakuna_power.log`](kakuna_power.log), from COOL's record): P(POSITIVE) at +1 / +2 / +3 / +4 pp = 0.27 / 0.65 / 0.92 / 0.99.

**No Kakuna game on unfamiliar teams is registered.** Question 2 rests on the in-house cross, and the two meters have disagreed on these lineages (X76). A Kakuna read on U costs about 13 more lane-hours at ±2.2 pp and is owed before a tuned network replaces the general one.

## 9. What each outcome means for using the network

| label | when | for use |
|---|---|---|
| **`TUNED`** | S AHEAD, U HOLDS | The three tuned finals are the candidate for playing the 32 and no worse than 1.5 pp in-house elsewhere. Kakuna then says whether an outside opponent sees it: *seen*, *not resolved*, or *worse* (then not a candidate) |
| `TUNED-AT-A-PRICE` | S AHEAD, U not shown to hold | A specialist: use it only when we pilot one of the 32; the general network stays for the rest. No Kakuna without a ruling |
| **`NOT-BETTER`** (as likely as `TUNED`) | S spans zero | **Use COOL's finals for everything.** The gate prints how much the 32 gained from 460M by training on alone (control minus parents) and how much with the practice: if the first is most of it, more ordinary training is the way to better sample-team play. With its interval; never "practice does nothing" |
| `WORSE` | S BEHIND | the same, and no larger share is tried on these lineages |
| `INCONCLUSIVE`, `VOID` | | nothing |

**Never licensed:** adopting any network (the owner's); "it pilots the sample teams better than the rest" from a team's win rate (strength and piloting are mixed; the printed S − U difference is the nearest thing); a ranking of the three forks; a claim about another share, side, dose or team list; another round.

## 10. Cost

| | GPU-h | from | hard stop |
|---|---:|---|---|
| three forks | 15.1 | COOL's three launches: 18,325 + 18,309 + 17,709 s | 19.0 |
| two `smogon32` legs, 63,000 games each | 1.2 | 28 games/s, COOL's legs | 1.0 a leg |
| three U legs | 1.2 | COOL: 4,437 s | 1.0 a leg |
| the pool leg | 0.5 | COOL: 1,628 s | 1.0 |
| **total** | **≈ 18** | | 24 |
| Kakuna, if `TUNED` | 0 (≈ 9 h of three CPU lanes, 27 lane-hours) | COOL: 19,200 games in 64,061 s at three units at once | |

The parents' rows are 0.4 of the 1.2; they are what §9's `NOT-BETTER` row reads.

## 11. Not verified

1. The driver with the real launcher under this registration, and the first real record of a fork (G3's Amendment T2 and COOL's Amendment 2 were both false alarms at that moment).
2. That fork luck on a 32-team panel is the 0.5 pp assumed; if larger, the sample's own spread widens the interval.
3. The `smogon32` leg on the card (rehearsed on the CPU only), and any Kakuna game on the panel.
4. That the schedule's falling rate leaves enough learning for the lever (§1.2).
5. The figure of 28,000 past games a team is today's rate carried back over 460M steps.
6. The thread's list is of 2026-12-31. If it changes, this answers for the list as read.
