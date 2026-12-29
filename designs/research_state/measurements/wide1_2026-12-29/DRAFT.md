**DRAFT, ON HOLD BY THE COORDINATOR (2026-12-29): not proposed for purchase, and no approval is asked. THIS PAGE REGISTERS NOTHING; nothing is
approved, launched or queued, and no `rb_wide1*` run exists.** Why: WIDE-A's leg ii-b has been read
([stage 2](../wide_reads_stage2_2026-12-29/RESULT.md)), and the evidence does not show that an all-wide corpus is the right one (§9). The design below is
as drafted before that read; it has not been redesigned.

# WIDE-1 — do our strongest networks get better at wide teams when a quarter of their training teams are wide, and what does it cost elsewhere (2026-12-29)

**Where it comes from.** Stage B of the wider-game plan of 2026-12-25. WIDE-A's stage 1 read `GO`
([RESULT](../wide_reads_stage1_2026-12-29/RESULT.md)), which allows this proposal and nothing more. Tier when registered: FULL
([`../../README.md`](../../README.md) § Registration tiers), as a `PREREG.md` on main before any training step.

| word | meaning |
|---|---|
| the finals | X74's three nominated files at 460M steps (`rb_x74_swapdose_s7371`, `s7372`, `s7373`): the PARENTS |
| the control | X76's three banked round-1 finals: the same parents + 20M steps on our team pool alone. Not retrained |
| the forks | the same parents + 20M steps with the wide quarter: what this would train |
| a wide team | one with a species or a move our 719 pool teams lack, or one of 18 rare-state moves (`main.wide_teams`) |
| `wide72`, `nonwide72` | 72 wide teams and 72 matched teams that are not wide, from public ladder replays, never trained on |
| N1-P's forks | five P\* + 20M forks with HALF their teams from the Smogon-usage corpus `n1_proc_v1`: the lever WIDE-A read on `wide72`, +3.00 pp |
| the cross | the in-house meter: a file against seven frozen references |
| pp, GPU-h | percentage points of win rate; hours of our one card, a launcher's whole wall |

## 0. One screen

| | |
|---|---|
| the one lever | `--team-mix wide_v1@ALL:0.25 --team-mix-sides both`: a quarter of both sides' teams from a corpus in which every team is wide |
| the primary | forks minus control against Kakuna on `wide72`, both sides drawing from it, the same deals, 3,600 games a file, paired by parent |
| what it can see | a true +1 pp 2 times in 10, +2 pp 5 in 10, +3 pp 8 in 10 (§5) |
| the price elsewhere | the cross on two ordinary unfamiliar panels (the guard); pool teams and a Kakuna read on `nonwide72`, reported |
| cost | **about 18 GPU-h, hard cap 23**; then about 25 hours of one CPU lane |
| ready? | **No, and on hold.** The parents, the control, the flags and nearly every tool exist. The corpus is specified and a candidate is built, not registered; the pin and the registration are not made (§7) |
| **two things the owner should know first** | **(1)** it puts no more wide teams in front of the network than N1-P's forks already had (§2.2). It is that lever at half the foreign teams, on stronger networks, not a stronger lever. **(2)** a registered verdict (G3) closed this family of fork on these very networks; buying this overrules it (§7, blocker 2) |
| the drafter's judgement | before leg ii-b was read: a fair purchase, not an obvious one, and **after GROW-1's stage A**. Since then: on hold (§9) |

## 1. Why, and why not

**For.**
- The finals score 7.44 pp lower on `wide72` than on `nonwide72` against Kakuna, two-way 90 % [+3.05, +11.84].
- N1-P's forks beat their controls on `wide72` by +3.00 pp [+0.29, +5.72]. It is one of few levers here with a positive read against Kakuna, and
  the only one aimed at this hole.
- The control is banked, so half of the experiment is free.

**Against.**
- **Leg ii-b does not show that N1-P's gain is about width.** On `nonwide72` the same forks lead by +1.92 pp, files fixed [+0.21, +3.63], two-way
  [−0.67, +4.51]; `wide72` minus `nonwide72` is +1.08 pp [−2.67, +4.84], no more than selection alone gives.
- WIDE-A's rule reads two points: an idle lever passes its second leg 1 time in 5, and a lever seen only after passing is
  expected to look better than it is.
- The same forks read NULL on forum teams against Kakuna (+0.55 pp [−1.26, +2.36], 95 %), and cost **3.28 pp [2.43, 4.14]** on our own
  pool and **1.02 pp [0.43, 1.61]** on forum teams in-house.
- Every team lever tried on forks missed its own registered bar (D1, D3, N1-P, X63, X60-T, G3).
- N1-P's forks started from P\*. The finals play a different recipe with no entropy bonus: they may pick up new moves less readily. No
  run of this kind exists.
- 7.44 pp is relative to Kakuna, which learned from replays like these. It is not what width costs us against people, which nobody has measured.

## 2. The corpus `wide_v1`

### 2.1 State: specified, and a candidate is built. Not registered

- **It did not exist before today.** Its source does: `n1_proc_v1`, 12,000 whole teams drawn from Smogon usage alone
  (`src/utils/team_corpora/build_n1_proc.py`), validated, and trained on by N1-P's five forks.
- **The cut** ([`build_wide_candidate.py`](build_wide_candidate.py), deterministic, `--check` reproduces it; seconds on one core): keep the source's wide
  teams; drop those that carry Frustration (the training pin plays it at base power 1) and any within 3 shared sets of a held-out panel team;
  take 2,400 so that each of the 18 rare-state moves is on 5 % of teams where the source holds enough; fill the rest in seeded
  order. Rows are copied byte for byte.
- **Provenance: Smogon only.** Our pool answers one question, "is this team wide". No pool team, set or count enters a row, and
  nothing reads the corpus as a prior. No read's result is an input: the floors are the plan's of 2026-12-25, written before WIDE-A. **WIDE-A's
  split by kind must not tilt them.**
- **The candidate is outside everything a trainer reads**: it lies in [`corpus_candidate/`](corpus_candidate/), `data/` is untouched, and
  `utils.team_corpora.CORPORA` does not name it, so no `--team-mix` can load it.

| | |
|---|---|
| wide teams in the source / eligible / chosen | 6,341 of 12,000 / 6,306 / 2,400 |
| by kind (new species / new move / rare-state move) | 613 / 875 / 912 |
| checked against | all seven held-out panels, `wide72` and `nonwide72` among them, and N1-P's own; nearest shares 2 sets |
| below the 5 % floor, because the source runs out | Mirror Coat 113 teams, Yawn 58, Trick 55, Safeguard 39, Block 20, Torment 12 (every one it holds) |
| read by the training pin's own code | loads (2,400 teams, the same digests); 0 teams its packer refuses, 0 it plays differently from Showdown ([`pin_checks.log`](pin_checks.log)) |

### 2.2 FINDING: it is not a bigger dose of width than the lever already read

N1-P mixed in half, and 53 % of that corpus is wide. WIDE-1 mixes in a quarter, all of it wide. The two come to the same thing
([`exposure.log`](exposure.log), share of sides that carry it):

| | pool alone (the control) | N1-P: half | WIDE-1: a quarter | WIDE-1 over N1-P |
|---|---:|---:|---:|---:|
| any wide team | 11.1 % | 32.0 % | 33.3 % | 1.04 |
| a species the pool lacks | 0 | 6.9 % | 6.4 % | 0.93 |
| Reflect | 0 | 1.14 % | 1.25 % | 1.09 |
| Encore | 0.70 % | 1.15 % | 1.77 % | 1.54 |
| Rain Dance | 4.6 % | 10.1 % | 9.9 % | 0.98 |
| Yawn, Torment, Trick, Mirror Coat | 0 | 0.05 to 0.47 % | 0.12 to 1.18 % | 2.5 |

- **So the honest expectation is N1-P's effect, not more:** WIDE-1 asks whether that gain also appears on our strongest networks, at a lower price
  elsewhere, because half as many of their teams are foreign. The plan's GUESS of +3 pp was made before this count.
- **If a stronger dose is wanted**, that is a choice to make before registering: 10 % floors, or a larger share. Both cost more on usual
  teams. This draft keeps the design WIDE-A's registration described.

## 3. The runs

Three forks, one a parent, one at a time: X76's round-1 command plus the two team-mix flags. For lineage N of 1 to 3:

```bash
python -m main.launcher --restart-interval-hours 24 --pin-commit <SIDE PIN> \
  --model /home/goodlad/dev/gen3ai/models/rb_x74_swapdose_s737N/final_model.zip \
  --steps 480000170 --device cuda --trunk-precision fp32 --seed 738N --run-name rb_wide1_s738N \
  --team-mix wide_v1@ALL:0.25 --team-mix-sides both
```

- **The flags exist at the pin.** With G3's side pin and its corpus as a stand-in for `wide_v1`, `main.checkargs` accepts this command (exit 0), and the
  launcher's dry run stops only at this shell's two refusals, the hidden card and nice 19 ([`pin_checks.log`](pin_checks.log)). 46.3 GiB free against 11.0 asked. The real
  command cannot be checked until the side pin exists.
- **The pin:** the control's own, `9e97cad57`, plus ONE commit that adds only the corpus, as G3 did (`3b5f47b7`). Everything else is inherited from the parent.
- **It reads its own `data/`.** That pin carries the pinned-data guard (`src/main/launcher/pinned_data_test.py`), and so does GROW-1's
  `2120cd672`. Nothing here touches `data/` in any case.
- **The parents and the control are on disk**, re-hashed today: all six equal the digests in G3's registration (its §3).

## 4. The meters, and the decision table

1. **Delivery** (weights and move counts, no score): in each fork the Reflect-clock input weights have left exact zero; and in 500 CPU self-play games on corpus teams,
   carriers of the rare-state moves choose them in at least a tenth of their games.
2. **The guard, usual teams, in-house:** the cross, six files × seven references. `forum72` and `heldout72_hpfix` decide. `p72` is reported (its
   teams come from the same Smogon tables as the corpus), and so is the pool. 126,000 + 42,000 games on the card.
3. **The primary:** `D` = the mean of the three pairs' leads against Kakuna on `wide72`. Its 90 % interval uses the larger of the pairs' own
   variance over 3 and a floor fixed beforehand (game noise clustered on teams, plus 1 pp of fork luck a file). One look, when every game is counted.
4. **Reported, never deciding:** the same six files against Kakuna on `nonwide72`, 1,200 games a file. It says whether the gain is
   about wide teams, and what they cost where the teams are ordinary, on the outside yardstick.

Read top to bottom; the first row that holds is the label.

| label | when | what it licenses | never |
|---|---|---|---|
| `NOT-DELIVERED` | meter 1 fails | a starting-position design, as a registration of its own | any word on the lever |
| `TOO-COSTLY` | the guard fails | team width closes at this share, in fork form | "width does nothing" |
| `BEHIND` | the primary's interval lies below 0 | the same | |
| `NOT-SEPARATED` | it holds 0 | "a targeted quarter moves wide-team play against Kakuna by less than <the upper end>"; width closes in fork form | "no effect" |
| `WIDER` | it lies above 0, and on pool teams the forks are not more than 1.5 pp behind (point) | the forks nominated to the owner as the add-on's advice model; the wide quarter as an arm of the next long fresh run | "stronger", an adoption, a baseline |
| `WIDER-AT-A-PRICE` | it lies above 0, and they are | the owner's choice of an exchange rate | adoption |

**An open choice, and it matters: the guard's form.** The plan lets the Kakuna games start only if the cross's 90 % LOWER end is above −1.5 pp.
N1-P's forks lost 1.02 pp in-house on forum teams at twice this share. If the price here is half of that, the plan's form stops the experiment
**about 4 times in 10** with the GPU hours already spent; with no price at all, 1 in 10. A rule on the POINT (above −1.5) stops it 3 times in 100 at that price
and still fails half the time at a true −1.5. **I recommend the point rule:** the games it would save cost no GPU. It changes the
accepted plan, so it is the orchestrator's to settle before registering.

## 5. Power ([`power.log`](power.log): `python power.py`)

The variance is measured, not assumed: 3-against-3 contrasts on one panel of 72 teams from three recorded reads, by WIDE-A's own
estimator. On common deals the teams cancel and more games help: about 1,500 pp² over the games a file. The remainder is
**fork luck**, how far two forks of one parent land apart. WIDE-A's leg ii shows none beyond sampling; earlier files put it near 1 pp, at most 1.7.

| P(the interval lies above 0) at a true | 0 | +1 | +2 | +3 | +4 | half-width |
|---|---:|---:|---:|---:|---:|---:|
| 3,600 games a file, luck 0 | 0.00 | 0.13 | 0.65 | 0.97 | 1.00 | 1.7 |
| **3,600, luck 1 pp (planning case)** | **0.04** | **0.20** | **0.52** | **0.82** | 0.96 | 1.7 |
| 3,600, luck 1.7 pp | 0.08 | 0.21 | 0.41 | 0.63 | 0.81 | 2.1 |
| 2,400, luck 1 pp | 0.04 | 0.18 | 0.46 | 0.76 | 0.93 | 1.9 |

- **It is a read for +3 pp, not for +1.** 2,400 games a file lose little and save about 6 lane-hours.
- **My GUESS of the true effect: +2 pp, give or take 1.5** (N1-P's +3.00 pulled down for having been selected). With it the
  chance of an interval above 0 is **about one in two**, before the guard takes its share.
- UNVERIFIED: that a real effect is spread over the teams as evenly as these contrasts. One that lives on a few teams widens the interval.
- The interval speaks for these 72 teams, three sibling networks and this Kakuna. The teams are the ones WIDE-A read; the deals would be new (unit seeds 1230 to 1409 are free today).

## 6. Cost, and what stops it early

| part | GPU-h | basis |
|---|---:|---|
| three forks of 20M steps | 15.1 to 16.0 | the three experiments of this exact shape: G3 16.04, H1 16.00, COOL 15.10 |
| the cross, 126,000 + 42,000 games | 1.7 to 1.9 | the same three: 1.86, 1.81, 1.68 |
| **total** | **16.8 to 17.9: about 18** | **hard cap 23; launches stop at 19** |

CPU: 21,600 games on `wide72`, 17 to 20 hours of one lane at three units at once, and 7,200 on `nonwide72`, 6 to 7 more (WIDE-A's
legs ran 1,090 to 1,250 games an hour). About 9 GiB of states.

**What stops it.**
- **Before any launch: the hold** (§9).
- **At 2M steps of fork 1 (half a GPU-hour):** the Reflect-clock weights still exactly zero → `NOT-DELIVERED`, the other two are not launched. All fifteen
  banked forks on wider teams passed this (the plan's §5), so it guards a broken launch more than a weak lever.
- **A launch past 7 h, a start without the team-mix line, a VOID fork, a numerics refusal** → HOLD, as in G3 and COOL. At this pin a crash inside
  an update leaves a save the launcher would resume; COOL's driver refuses that start, and this one must too.
- **The guard** → no Kakuna game. **Past 19 GPU-h of launches** → no further fork.

## 7. What exists, and every blocker

| piece | state |
|---|---|
| parents, control, the seven references | on disk, hashes checked |
| `--team-mix`, `--team-mix-sides` at the control's pin | exist; used by G3 at that pin |
| corpus | candidate built; not in `src/utils/team_corpora/`, no test, no `CORPORA` line |
| launch driver, config guard, file manifest, rule, Kakuna spec | G3's and COOL's fit almost line for line: the same parents, control, pin, target and meters. **They are nearer than GROW-1's**, whose driver is for another pin and two other stages; what to take from GROW-1 is its go file (a driver that refuses to start without the owner's words) and its five-minute check |
| the cross's entry | `main.refcal.spec` needs a `wide1` entry on a fresh schedule seed (0 to 8 are held or drafted) |
| the Kakuna cells | `wide72` and `nonwide72` play at WIDE-A's side pin `f1e7aa16`; its legs are all read |
| the delivery check | the plan's two scripts, outside the repository; to be brought in and tested |

**Blockers, in order.**
1. **The hold lifted by the coordinator, then the owner's yes**, for about 18 GPU-h, cap 23. Neither is being asked for.
2. **An explicit ruling over G3's verdict.** G3 closed "team breadth in fork form" on the swap line: "no further +20M team-mix fork is registered on
   these lineages" ([its PREREG](../g3_sixes_2026-12-20/PREREG.md) §9, §15). WIDE-1 is one. The case for overruling: G3's corpus held no new species or move, and it
   was read in-house only, on panels of which a third is wide; it played no Kakuna game. It must be said in the registration, not passed over.
3. **The corpus registered**: a builder in `src/`, its test, the `CORPORA` line, then the routine ship gate.
4. **The side pin** made and tagged, then `checkargs`, the dry run and the key-by-key config check on the real commands.
5. **The registration** with its rule in code and self-checked, the guard's form settled (§4), the cross's entry, the Kakuna spec, `main.deals check`.
6. **Disk.** 62 GiB free now that leg ii-b is done (46 when this was drafted). The forks write about 6 GiB each and the reads about 9 more, after GROW-1's stage A (about 14.5): tight,
   so a cleanup is needed between. It is the owner's or the orchestrator's.
7. The card's lease, a clean GPU-health read and the desktop off, as for every launch.

None needs the GPU, and 3 to 5 can go on while the card trains something else.

## 8. Not tested here

No game was played and no training step taken. The candidate was not soaked in the engine: its rows are N1-P's, which trained five 20M forks on another pin
whose engine G3 found byte-identical to this one's. The pin's startup team check does not know `wide72` or `nonwide72` (it knows the older panels only), so
the builder's own exclusion is the check that counts. The trainer's team draws are treated as uniform over the pool in §2.2.

## 9. The drafter's judgement

**Leg ii-b is read, and WIDE-1 is on hold.** The rule this section set before the read: a gain as large on `nonwide72` means the lever is unfamiliar
teams in general, an all-wide corpus is the wrong one, and the draft is redone; a gain near zero there makes the case stronger; a negative one shows the
price already.
- **The read establishes none of the three.** `D_fork` on `nonwide72` is +1.92 pp, two-way [−0.67, +4.51], against +3.00 on `wide72`: about two thirds. The
  interval holds zero, and it holds +3.
- **The point lies nearer the first case than the second**, and selection pulls it nearer still: the +3.00 was seen only after it passed. From scratch the
  lever's point is larger on `nonwide72` (+4.83 against +2.61). So the read does not make the case for WIDE-1 stronger, and the price it warned of does not show.
- **What follows:** the choice of an all-wide corpus is unsupported, not refuted. The coordinator holds the purchase; no redesign is started here.

**The judgement below was written before that read** and is kept for whoever lifts the hold.

**Is it a good purchase? Fair, and only just.** It is cheap for a training experiment, its control is free, and it follows up one of
the few positive Kakuna reads we have. But it is about an even bet to separate from zero, it repeats a dose already tried, and its best outcome
is a network for the add-on and an arm for the next long run, not a new strongest baseline. I would buy it while the card is idle. I would not hold a stronger idea for it.

**Before or after GROW-1's stage A? After.**
- GROW-1's stage A (about 12 GPU-h) is built and could start on the owner's yes. WIDE-1 is not ready; putting it first idles the card.
- Neither depends on the other. Running WIDE-1 first could also push GROW-1's warm compiled code out of the shared cache, which is over its cap now.
- **WIDE-1 should come before GROW-1's stage B** (about 43 GPU-h). GROW-1's own page lists five capacity reads with none ahead, so stage A may well end that road, and
  WIDE-1 is then next.

**If the owner buys only one**, the evidence for a gain leans to WIDE-1: its lever has a positive read against Kakuna and GROW-1's does not. Stage A alone cannot show a
gain; it only opens a larger purchase.

## Files

[`build_wide_candidate.py`](build_wide_candidate.py) and its log, [`corpus_candidate/`](corpus_candidate/), [`exposure.py`](exposure.py) and its log,
[`power.py`](power.py) and its log, [`pin_checks.log`](pin_checks.log). The plan is `~/.cache/gen3ai/handoffs/wider_game_plan_2026-12-25.md` (local).
