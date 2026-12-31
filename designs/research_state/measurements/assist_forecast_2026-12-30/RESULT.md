# The refitted forecast head, second test: FAIL. The panel keeps its old forecast (2026-12-30)

Registration: [`PREREG.md`](PREREG.md) (committed before either set was read). Figures: [`result_test2.json`](result_test2.json), [`calls.json`](calls.json),
[`overlap.json`](overlap.json), [`extra.json`](extra.json) (post hoc). 95 % intervals over games. X74 s7371 alone, head sha256 `3bd67f1b69d8…`, unchanged since its fit.

**Both tests failed.** The first (2026-12-30, unlanded) needed three finals and s7373 missed one bar; s7371 passed all five there. This test asked a new question of s7371 alone, whether
the panel becomes more right about PEOPLE, on unused games: 4,311 public games of 2026-10-01 to 12-29 with a forecast player at 1500+ (6,111 seats, 199,768 scored choices) and 3,016 own games of the
COOL runs (110,571).

## 1. The bars

| bar | people | own games |
|---|---|---|
| A: log loss, all choices, new - old < 0 | -0.021 [-0.026, -0.015] pass | -0.119 [-0.126, -0.111] pass |
| **B1: switch or not, loss < +0.002** | **+0.018 [+0.016, +0.020] FAIL** | -0.028 [-0.030, -0.027] pass |
| **B2: switches forecast / came, in [0.80, 1.25]** | **0.766 [0.752, 0.779] FAIL** (old 0.973) | 1.125 [1.109, 1.140] pass (old 1.320) |
| **B3: which Pokemon, given a switch, < +0.02** | **+0.022 [+0.018, +0.026] FAIL** | not a bar: +0.004 [-0.001, +0.008] |
| **B4: turns with a switch to a named Pokemon, < +0.10** | **+0.347 [+0.334, +0.359] FAIL** (2.62 to 2.96) | not a bar: +0.148 [+0.138, +0.157] |
| C: Explosion forecast / executed, in [0.67, 1.5] | 1.03 [0.98, 1.09] pass | 1.01 [0.96, 1.07] pass |
| ... above 67 % / 34-67 % / below 34 % HP, in [0.5, 2.0] | 1.29 / 0.81 / 0.85 pass | 1.17 / 0.87 / 0.99 pass |
| **C: Baton Pass, the same** | **0.634 [0.584, 0.688] FAIL** (1,482 uses) | 1.15 [1.04, 1.28] pass |
| ... by HP | 0.63 / 0.64 / 0.64 pass | 1.07 pass; the other two under 100 uses, not judged |
| D1: ordinary moves, loss < 0 | -0.035 [-0.039, -0.031] pass | -0.057 [-0.061, -0.053] pass |
| D2: ordinary moves, forecast new / old >= 0.97 | 1.085 [1.083, 1.089] pass | 1.042 [1.039, 1.046] pass |
| E: first guess right, > -0.5 points | +0.7 [+0.5, +0.9] pass (35.5 to 36.2 %) | not a bar: +1.0 |

Old forecast / executed against people: Explosion 0.02, Baton Pass 0.36.

## 2. The switches: a correction against ourselves, a real loss against people

By the rule fixed beforehand: own games `CORRECTION`, people `REAL LOSS`. People switched on 21.1 % of turns; the old head forecast 20.6 %, the new one 16.2 %. Our past selves switched on
20.4 %; old 26.9 %, new 23.0 %. The old head's excess on own games hid that people switch where it does not look for it: on turns it gave under 10 % they switched 9.2 % of the time
(forecast 3.8 %), with the new head 11.1 % (3.1 %). At the sure end both heads are far too sure and the new one is a little better: at 90 % and more, 59.6 % came with the old head and 66.7 % with the new.
So the refit repaired the forecast of our past selves, which is what it was fitted on.

## 3. The note on very sure calls: "about 9 in 10" was wrong for moves

It came from 54 of 61 calls (three September days, the training pin's code; reproduced exactly from the stored rows). Counted with the code the add-on runs, turns whose choice was seen:

| old head, against people at 1500+ | September | first test's December | this test | pooled |
|---|---|---|---|---|
| a named move at 95 % or more | 51 of 66 | 30 of 46 | 261 of 332 | **342 of 444: 77 % [73, 81]** |
| ... at 90 to 95 % | 183 of 250 | 84 of 126 | 769 of 1,032 | 1,036 of 1,408: 74 % [70, 77] |
| ... at 90 % or more | 234 of 316 | 114 of 172 | 1,030 of 1,364 | **1,378 of 1,852: 74 % [71, 77]** |
| a named switch at 90 % or more | 18 of 31 | 25 of 32 | 142 of 198 | **185 of 261: 71 % [65, 77]** |

Both earlier readings (89 % of 61, 65 % of 46) were small samples, one on each side of it. September's own games give 51 of 63 (81 %) with today's code by the old count's rule: part of the 54 of 61 was the older
code. By the registered rule the two bands of moves become one: "about 3 in 4". The switch note stays "about 7 in 10". Counting also the turns that show no choice (they were knocked out first, say) as
wrong: 69 % and 54 %. The new head's calls would be no better: moves 73 % of 3,586, switches 70 % of 259. On own games the same calls held 92 % of 1,856 and 89 % of 407.

## 4. Do games repeat?

- **Own teams do, all of them:** every opponent team of the own set was in the fit's games (717 teams there, 704 here; 112 games had the same two teams). The own set tests new games of known teams, not new teams.
- **People:** 635 players. 186 of them, with 1,665 of the 6,111 seats, are in the first test's games; no game is. Of 4,397 teams seen whole, 2,018 have the six species of a team in the first test and 2,124 those of a
  training-pool team (species, not sets). One player holds 17 % of the seats: without them the loss on named switches is +0.345 [+0.330, +0.359] and the switch total 0.742; resampled by player every reading above that was recomputed stands.

## 5. Not verified, and limits

- Public games are read without the viewer's hidden sets, which the panel's user has. How the forecast does with them against people is not measurable from public logs.
- The October games are most of the public set, and saved public games are not all games.
- Baton Pass and the switches fail for people only; why (habits, teams, or the missing half of the row) was not looked into.
- 43 of 3,059 own games and one public seat could not be read back and were left out.

Post-hoc scripts, in the same folder as the registered ones (sha256, first 16): `overlap.py` `a1fdd932449725fa`, `calls.py` `d2d1b812ca538d07`, `extra.py` `4fad067ce8751561`, `sept_repro.py` `4866d0016a0c75d8`.
