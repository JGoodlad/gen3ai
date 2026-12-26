# The two judges of a departure (`main.luck.judge`), and the test that decides whether they may be shown

Always-current. It owns `src/main/luck/judge.py` and `judge_stats.py`. A DEPARTURE is a decision where a player's
choice is not the network's pick. A judge compares the two on that turn, with what was visible at that turn. The
engine, the states and the expected next estimate are [`luck_tracker.md`](luck_tracker.md) §3 and §12.

```bash
python -m main.luck.judge run --list <captures.txt> --out <lines.jsonl> --model <zip> --playouts 8   # banked games
python -m main.luck.judge_stats --lines <lines.jsonl ...> --luck <validate lines ...> --roles <roles.json> --out <json>
```

**No verdict of a judge is shown unless its test (§3) passed. It did not: neither judge's verdict may be shown (§5).**

The record is [`luck_judges_2026-12-26/`](../research_state/measurements/luck_judges_2026-12-26/README.md).

## 1. The judges

- **A, one step** (`judge.OneStep`; `judge.one_step` is the reference it reproduces to 1e-6): `E(choice) - E(pick)`,
  where `E(a)` is the player's next win estimate after action `a`, averaged over 6 full states that agree with what
  was visible at that turn, the opponent's choice by the network's odds for it (the ranks that carry 90 % of them, at
  most 4) and 8 dice seeds a state, the same for both actions. Its standard error is that of the paired per-state
  differences; each state has its own seeds, so states that are alike still show the dice.
- **B, playouts** (`judge.Playouts`): from the same states, both actions are played to the END, 8 dice seeds a
  state (48 paired playouts). The opponent's choice in the judged update is drawn from the same odds (one draw per
  state and seed, shared by both actions); every later decision of both sides is the network's greedy pick. `win
  rate(choice) - win rate(pick)`. A playout still running 150 turns later counts half a win and is reported.
- **Clear / too close.** A difference is CLEAR when it is at least 5 points AND at least twice its standard error
  (`judge_stats.clear`); anything else is "too close to call". This threshold is registered, not searched.
- **The action nobody played** (`judge.placebo_action`): the network's best-ranked legal action that is neither its
  pick nor the choice played. Judge A scores it too. It is the test's negative control and is never shown.

## 2. What judge B removes, and what it does not

It removes the estimate's valuation of the position ONE step later (a status or a boost that pays off
turns on): only results count. It does not remove the network: **both sides play on as our model**, so a choice that
bets on the opponent's mistake, or that only pays with the player's own later plan, is judged as if the model had
played on; the opponent's reply and the hidden sets come from the same network and the same priors as judge A's; and
greedy play is deterministic, so a line the model would never enter is never tested. It adds noise: at 48 paired
playouts one standard error is about 7 to 12 points, so most single verdicts of B are "too close".

## 3. THE TEST (registered 2026-12-25 19:59, before any judged game of the test set was run or read)

This section is the registered text. The registering commit sits on a branch that is not published, so the record's
README holds the registered file's hash. Two things differ: §3.9's last sentence named a list of decisions from a
person's own games and is a neutral description here, and §3.1 gives a script's full path.

### 3.1 Data (banked, complete, unblinded reads; nothing of X78, Foul Play R1, PLAIN-1 or COOL)

Judge model: the add-on's `best` (`x74_swap_dose` r4 s7371). It is neither player in any test game.

| games | players | seat-games | role |
|---|---|---|---|
| S'-HONEST raw arm, lines 9 to 48 of the luck validation's list (lines 1 to 8 are the timing games, whose judge output was seen: excluded) | P\* (X26, 280M) against Kakuna (checkpoint 34), three panels | 80, both seats | `pstar`, `kakuna` |
| Z3a, forum72, 60 deals (units 460 to 519, game 1 or 11 by the unit's parity) | the from-scratch 50M files `b1br_s5105` (0.418 against Kakuna over 1,200 games) and `b1wb_s5108` (0.304), each against Kakuna on the SAME deal | 120, the file's seat | `strong`, `weak` |

The lists are `~/.cache/gen3ai/judges/test/` (made by `~/.cache/gen3ai/judges/scripts/make_lists.py`). The known-teams luck is the banked validation's
for P\* (39 of the 40 games have it) and is run with the same command for Z3a. One game outside these lists (Z3a,
`b1c_s5101`, unit 460 game 2) was run end to end as the smoke and looked at.

### 3.2 What the first draft got wrong, and the fix

The draft regressed `result - start - sum(dice)` on the sum of the judge's differences, per seat-game.

1. **The outcome contained the regressor.** By the identity of `luck_tracker.md` §12 that outcome IS drift + choice +
   their choice, computed on the same sampled states and dice as the differences, so a judge of pure sampling noise
   scores a slope near 1. Fix: the outcome is the REAL RESULT; the start estimate and the luck enter as covariates
   with free coefficients; the luck is the known-teams luck (true states, other dice), which shares no sample with
   the judge.
2. **Departures are not assigned at random.** A player departs more often, and at other stakes, in some positions
   (bad ones, long games), so a sum of differences can predict the result as a MARKER of the position with no effect
   of the choice. Fix: the negative control. At every departure the judge also scores the action nobody played
   (§1); it shares the decision, the position, the count and the pick's own value, and cannot have caused anything.
   A judge passes only if its differences for the action PLAYED predict the result beyond the control's.
3. **A result that is the estimate.** A forfeit, a forced end or an unfinished game has no result on the board, and
   the ledger's stand-in is the judge's own estimate. Fix: only seat-games that ended `played` enter; the others are
   counted by reason.
4. **Partly judged games.** A seat-game enters only when every departure was judged; else its sum is short. If more
   than a quarter of the planned seat-games are left out (points 3, 4, an unread game), every PASS reads INCONCLUSIVE.
5. **The direction test must be on what would be shown**: the clear differences, each direction against its own
   control.
6. **Strength, per departure** conditioned on departing (a stronger player departs less, not at lower stakes) and
   confused strength with likeness to the judge. Fix: totals per game, paired by deal, between two files that are
   both from scratch and neither of the judge's line.
7. **Judge B's noise** attenuates any slope. It is run on the departures judge A calls clear (the ones a verdict
   would be shown for) and tested on its own sum.

What no fix removes: two bots and one opponent, not people; a marker specific to the action played (a player who
picks X also plays the following turns worse) is not shared by the control. Only replaying the pick with the SAME
players would remove it; Kakuna cannot be replayed (§6).

### 3.3 T1, sign and size (judge A)

Over seat-games, least squares of the result (1, 0.5, 0) on `x` (the sum of A's differences at the seat's
departures) and `z` (the same sum for the action nobody played), with the start estimate, the known-teams luck and
one indicator per role. Intervals: 95 % percentile bootstrap, 4,000 resamples of clusters (a game's two seats; a
deal's two files), seed 20261225. **PASS:** the interval of `x`'s slope is above 0 AND the interval of (slope of `x`
- slope of `z`) is above 0. **CALIBRATED:** PASS and `x`'s interval holds 1. **MARKER:** `x` clears 0, the contrast
does not. **FAIL:** `x`'s interval holds 0 with a point estimate below 0.5. Else INCONCLUSIVE.

### 3.4 T2, both directions, and the check that the judge rules against the model

The same regression with `x` split in three sums: the clear differences for the choice, the clear ones for the pick,
the rest; and `z` split the same way. **A direction passes** when its slope is above 0 (one-sided bootstrap p, Holm
over the two directions at 0.05) AND it exceeds its control's slope (one-sided p < 0.05). "For the choice" is the
judge ruling AGAINST the model; with §4 (it can) this is the check that it does, rightly. A direction that does not
pass is shown as "no difference".

### 3.5 T3, player strength

By deal: (the `strong` file's `x`) - (the `weak` file's `x`); the mean over deals with its 95 % bootstrap interval.
**PASS:** above 0. **FAIL:** below 0. Else INCONCLUSIVE. Reported beside it: the same contrast for `z`, for the
count of departures and for the result. P\* (stronger than both, of the judge's own line, other deals) is reported
only.

### 3.6 Judge B

Over the same seat-games, the result on `xb` (the sum of B's differences at the departures A calls clear), A's
unclear sum and `z`, with the same covariates. **PASS:** the interval of `xb`'s slope is above 0 (CALIBRATED if it
holds 1). B has no control of its own: it may be shown only in a direction judge A passed. Reported: the slope of
B's difference on A's over departures; the share of sign disagreements where both are clear; how often each judge
says "too close".

### 3.7 Power, from measured sizes (8 seen seat-games and the luck validation; approximate)

A seat-game's `x` has SD about 0.20 for P\* (the from-scratch files depart about twice as often, so theirs is
larger and the figures below are on the careful side); the result's unexplained part about 0.40; 30 % of departures
are clear; 200 seat-games.

| test | standard error | power at a true slope of 1 | at 0.5 |
|---|---|---|---|
| T1 slope | 0.14 | above 0.99 | 0.95 |
| T1 contrast with the control | about 0.28 | 0.95 | about 0.45 |
| T2, each direction | about 0.25 | 0.98 | about 0.5 |
| T2, each direction against its control | 0.4 to 0.5 | 0.65 to 0.8 | below 0.35 |
| T3 (expected +0.11 a deal if the files' whole gap is in judged choices) | about 0.05 | about 0.6 | about 0.2 |
| B's slope (reliability of its sum about 0.35) | about 0.3 of a full-size slope | about 0.9 | about 0.4 |

An INCONCLUSIVE is therefore likely for the controls' contrasts and T3 unless the judge is close to full size.

### 3.8 Cost, stop, one look

About 27 CPU-hours (measured: states about 190 s a seat-game, A 1 s a departure, B 30 s a clear departure), two
processes at nice 19 on the agent cores. Hard stop: 40 CPU-hours; then the analysis runs on the clusters that are
complete. The analysis
(`judge_stats`, fixed and unit-tested on planted data before the run) is run ONCE, after the crawl.

**Dated line, 2026-12-25 21:15, nothing of the test set read (coordinator's leave, same day):** the cost stop is 50
CPU-hours, not 40. Measured on the first 9 seat-games: 8 CPU-minutes each (about 27 CPU-hours for the 200), but one
chunk's bound fell inside a long seat-game and its work was lost. From this line on the crawl keeps a checkpoint
after every decision: a seat-game cut by a chunk's end, or standing aside for a ship gate, resumes at its last
finished decision (checked: a seat-game killed at its tenth decision and resumed gives the uninterrupted run's
numbers exactly), and a record whose walk did not visit every answered decision is refused. No judged number, list
or rule changes.

### 3.9 What each outcome does

| outcome | what may be shown for an override |
|---|---|
| T1 PASS or CALIBRATED, T3 not FAIL | judge A's verdict where the difference is clear, in each direction T2 passed; "no difference" in a direction it did not; "too close to call" otherwise. If `x`'s interval excludes 1 the figure shown is multiplied by the slope |
| T1 MARKER, FAIL or INCONCLUSIVE, or T3 FAIL | nothing: `test_passed` false |
| B PASS, and A passed | B's figure beside A's, in the directions A passed, when B's own difference is clear |

A few single decisions from a person's own games are judged only after §5 is written. They are no part of the test,
and their figures stay outside the repository.

## 4. The judges can rule against the pick (planted)

`planted.clean_win` with `planted.wrong_forward` (its pick is always Flash; every position 0.5): the second
Thunderbolt wins on the spot, the pick loses. Run 2026-12-25 before the registration: A +0.83 (E(Flash) 0.17: Flash
makes one Surf in four miss, and the game is then still open), B +1.00 (Flash wins no playout of 32).
`judge_integration_test.py` (`sim`) holds it.

## 5. Result (read once, 2026-12-26)

**No verdict of either judge is shown.** Judge A carries some signal, but at about a quarter of the size it claims,
and neither direction passed on its own (T2); judge B failed. The record holds every figure (`result.json`).

200 seat-games planned, 171 entered (97 clusters), 29 left out (14.5 %, under the 25 % bar): 27 with a departure no
state could be built for (weak 9, strong 8, kakuna 6, pstar 4), 1 not read (it ended by a forced loss), 1 without the
known-teams luck. Spend about 17 CPU-hours.

| test | figure | 95 % interval | verdict |
|---|---|---|---|
| A, T1: slope of the result on A's sum (1 = the claimed size) | 0.26 | 0.07 to 0.46 | **PASS**, not calibrated: 1 is far outside |
| A, T1: that slope minus the unplayed action's | 0.41 | 0.11 to 0.77 | (part of T1) |
| A, T2, for the choice: slope; minus its control | 0.28; 0.41 | -0.03 to 0.74; -0.16 to 1.51 | **does not pass** (p 0.037, Holm needs 0.025; control p 0.077) |
| A, T2, for the pick: slope; minus its control | 0.36; 0.53 | -0.04 to 0.73; -0.18 to 1.11 | **does not pass** (p 0.034, Holm needs 0.025; control p 0.059) |
| A, T3: the stronger file's total minus the weaker's, 44 deals | +0.25 a game | 0.08 to 0.41 | **PASS** |
| B, T1: slope of the result on B's sum | 0.06 | -0.10 to 0.26 | **FAIL** |

- **By §3.9:** T1 PASS with T3 not FAIL allows A only in a direction T2 passed. None did, so every clear difference
  would read "no difference" and nothing informative is left to show. B failed on its own slope. `test_passed` is
  false for both; no judgement file is written.
- **Reported only.** Without the unplayed action A's slope is 0.18 (0.01 to 0.32). T3's other contrasts: the unplayed
  action +0.12 (-0.06 to 0.28), departures -4.0 (-9.6 to 1.3), result +0.20 (0.00 to 0.41).
- **B against A:** B's difference on A's has slope 0.60 (0.49 to 0.73) over the 1,020 departures with both; where both
  are clear (248) they disagree in sign 54 times (22 %).
- **Too close to call** (all 199 seat-games read, the left-out ones too): A 76 % of 4,242 departures; B 76 % of the 1,020 A calls clear. Of A's clear differences 39 %
  are for the choice. B's median standard error is 8 points; 1.4 % of its playouts were cut at 150 turns.
- **Read with care:** the T2 failures are near misses at the size found (0.3), where §3.7 gave less than even odds:
  they do not show that a direction is wrong, and they do not license showing it. The players are bots.

## 6. What would test this better

Our own files against each other (both players' policies run in the core): at a departure, play the pick instead
from the TRUE state with the SAME two players and fresh dice. That is the choice's real effect, with no marker
possible, and it gives each single verdict its own truth, so the threshold could be measured instead of fixed.
