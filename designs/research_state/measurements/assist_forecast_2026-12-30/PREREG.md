# The add-on's opponent forecast: a second test of the refitted head, for s7371 alone (registered 2026-12-30)

**Written and committed before any row of the two test sets was read with either head.** Full tier.

## 1. Why there is a second test

The panel's "What they will do this turn" is the opponent-forecast head of X74 s7371, the add-on's model. It was trained on a label that was empty
whenever a switch-in followed the move, so it never expects Explosion or Baton Pass. A refit of that one head on 8,447 own games was tested on
2026-12-30 and **FAILED**: its bars had to hold on three finals, and s7373 missed one (Explosion forecast over use 0.698 [0.664, 0.734], lower end
required 0.67). s7371 passed all five. That result stands and is not waived here. This is a new question, asked of the one head the add-on would
show, on games neither the fit nor the first test used: **does the panel become more right for a person playing people?**

**Frozen:** `x74_r4_s7371_refit_2026-12-30.npz`, sha256 `3bd67f1b69d8934eea1513e1efb09cd7333be7911bdbb0de8a13f0d2534c2bc6`. No refit, no rescaling,
no second head. Old and new are read in one forward of the same model.

**What I knew when I set the bars** (all from s7371): the first test (own games: log loss -0.117, turns with a switch to a named Pokemon +0.128, all
switches forecast 26.1 % old and 22.4 % new against 20.5 % chosen, Explosion on its label 0.92); its December read against people (log loss -0.045,
Explosion forecast over use 0.88 over all turns); and the OLD head on September's public games (switches forecast on about 20 % of turns against about 21 %
that came). So against our own past selves the old head expects too many switches, and against people it does NOT seem to: a lower forecast is
then not a correction. That is what bars B are for. How the new head does on people's switches has not been looked at by anyone.

## 2. The two test sets

- **People:** every rated public gen 3 OU game on disk dated 2026-10-01 to 2026-12-29 that is not among the 2,928 games of the first test's list, and every
  seat of it whose OPPONENT (the player forecast) is rated 1500 or more: 4,313 candidate logs. Read from the public lines, so the viewer's own hidden
  sets are missing, which the panel's user has. A TEST only: no human row was or will be in a fit.
- **Own:** the past-self games in the eval traces of the three COOL runs (X74's finals trained 20M steps further, 2026-12-25; 3,059 games). None was in the
  fit or the first test (both X74's own traces). Full information, the row the panel really gets.

Every decision that is not a forced replacement counts once. **Interval:** 95 %, 2,000 resamples of whole games; a bar is judged on the END of its interval.
**Hidden Power:** its type is never shown in gen 3, so when it comes, every Hidden Power row of the forecast counts as right (probabilities summed); both heads
alike, both sets alike. The trainer's own label would drop or misplace such turns in public games.

## 3. The bars. ALL must pass, on both sets where both are named; else the head does not land

| bar | set | statistic | passes if |
|---|---|---|---|
| **A** | people, own | log loss over every choice that was seen, moves and switches together, new - old | upper end < 0 |
| **B1** | people, own | "do they switch this turn or not": log loss over every turn but a game's last, new - old | upper end < +0.002 |
| **B2** | people, own | total switch forecast / share of those turns on which they switched, new head | inside [0.80, 1.25] |
| **B3** | people | which Pokemon, given that they switched to a named one: log loss, new - old | upper end < +0.02 |
| **B4** | people | loss on turns with a switch to a named Pokemon, new - old | upper end < +0.10 |
| **C** | people, own | Explosion and Self-Destruct together, and Baton Pass: summed forecast / number EXECUTED, over turns whose choice was seen | inside [0.67, 1.5] |
| **C bands** | people, own | the same by the user's HP (above 67 %, 34-67 %, below 34 %) | inside [0.5, 2.0]; under 100 executed uses: shown, not judged |
| **D1** | people, own | every other executed move: log loss, new - old | upper end < 0 |
| **D2** | people; own on E4's control class | mean forecast of the move that came, new / old | lower end >= 0.97 |
| **E** | people | first guess right, new - old | lower end > -0.5 points |

**The acceptable loss on switch turns, and why.** +0.10 nats means that a switch which really comes was given about a tenth less than today (20 % becomes 18 %).
Against people the old head's total is already about right, so a larger drop cannot be a correction. +0.002 in B1 is what a perfect forecast of a 20 %
event pays for being about 12 % too low everywhere. The first test's +0.128 was on own games, where the old total was a quarter too high: it is no bar here on own
games and is reported.

**Which it is, fixed now.** On each set the change on switches is a CORRECTION if B1's interval is wholly below 0 and the old total / came is wholly above 1; a REAL
LOSS if B1's interval is wholly above 0, or the new total / came is wholly below 0.90 and further from 1 than the old; else NEITHER CLEARLY.

Reported beside, deciding nothing: the reliability of the switch forecast by band, the same intervals resampled by player instead of by game, C over all turns,
very sure calls, and whether teams or players of the fit, the first test and this test repeat.

**If every bar passes:** the head ships for the panel alone (the policy keeps its own). **If any fails:** it does not, and nothing is refitted here.

## 4. The panel's note on very sure calls (job 2; lands whatever section 3 says)

The panel says of a named move at 95 % or more: "against people, calls this sure came true about 9 in 10" (88.5 % of 61, public games of 2026-09-21 to 23, read with
the training pin's code). I first reproduce that number from its stored rows, then count again with the code the add-on runs, on September's games, the first test's December games
and this test's games, for the head that ships. The note takes the pooled figure in the plainest fraction near it. If the 95 % band is not at least 5 points above the 90 to 95 %
band, or their intervals overlap, the two become one band. The figure for a named switch at 90 % or more (22 of 31) is recounted and replaced in the same way.

## 5. Record

Scripts beside the head, `~/.cache/gen3ai/assist_heads/how2/` (sha256, first 16): `common.py` `31485c635e739034`, `people.py` `aca4e615cfd843e8`, `own.py` `9cb726b9b4dc6a63`, `lists.py` `7088cff4ded8410e`, `score.py` `2c0bea44d640f9e0`. Lists: `new` `40e4417c3827c2a7`, `first_test` `10d9b8a28cbe4df6`, `september` `246b1b4e4393dee7`. Read with this branch's code (main `aed65041f` plus the unlanded panel change).
