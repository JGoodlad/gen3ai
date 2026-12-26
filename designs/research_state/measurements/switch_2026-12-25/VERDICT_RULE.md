# SWITCH test: the verdict rule, written before any row is built or counted (2026-12-25, the insights worker)

**The question** [left out here: a remark on the project owner's own games] (one
question from two sides): does the model switch out, and expect its opponent to switch out, more than strong players
do in the same positions?

A change to this file is an AMENDMENT below, dated, with its reason, made before the numbers it affects are seen.

## 1. Rows

- **People:** rated public games dated 2026-12-01 or later, read from one player's seat through the audit's spectator
  pipeline at pin 9e97cad5 (as SET-BELIEF Stage B read them), the three X74 round-4 finals. In such a row the model
  sits in a person's seat knowing only what that person had shown; that is a handicap of the row, the same for both
  sources below.
- **The control (matched):** past-self games of the three X74 runs (step >= 438M) pushed through the SAME spectator
  view, so the model sits in a past self's seat with the same handicap. Every comparison is people against this
  control, never against the model's real rows.
- **Bands of the player concerned:** 1500+ (the verdict), 1300-1499 and below 1300 (side columns).
- **Decisions:** not forced ones. "Switched" = that side's action in the turn is a switch (a switch always shows in
  the log); everything else, a Pokemon that fainted before it could act included, is "stayed" (a chosen switch would
  have been carried out first). A turn where that side had no choice at all (recharge, a locked move, asleep with
  one option) is left out where the request or the log shows it, and counted.
- **Strata, for the matching:** the Pokemon left on the side with fewer (6-5, 4-3, 2-1) x the band of the model's
  share (below). People's and the control's rates are compared within a stratum and averaged with PEOPLE's stratum
  weights. Intervals: 95 %, resampling games (people's and the control's independently).

## 2. S1, our pick: "the model switches more than strong players do"

Rows where the model, in that seat, has a switch as its first choice AND gives all switches together 0.70 or more.
P = how often the person in that seat switched; C = how often the past self in that seat did, on the control rows of
the same strata; M = the model's own mean share for switching on those rows (given beside, it decides nothing).
- `MODEL-SWITCHES-MORE` if P - C has its interval below 0 and its point at or below -0.10, for all three finals;
- `ABOUT-THE-SAME` if the interval of P - C lies inside [-0.05, +0.05] for all three;
- else `UNCLEAR`.
Bands of the share given beside it: 0.50-0.70, 0.70-0.90, 0.90 and above.

## 3. S2, the forecast: "the model expects switches more than strong players switch"

Rows where the model's forecast gives the OPPONENT's switches together 0.70 or more (its flat-intent head; a named
switch and "another unseen one" both count). P = how often the opponent (a person, by the opponent's band) switched;
C = how often a past self did on the control rows of the same strata; M = the mean forecast share.
- `EXPECTS-SWITCHES-TOO-OFTEN` if P - C has its interval below 0 and its point at or below -0.10, for all three;
- `ABOUT-THE-SAME` if the interval lies inside [-0.05, +0.05] for all three;
- else `UNCLEAR`.
Bands beside it: 0.20-0.50, 0.50-0.70, 0.70-0.90, 0.90 and above (calibration: P and C against M in each).

## 4. Named in advance, tables without a class

- **The boosted sub-case** (the coordinator's ruling): S2's rows split by whether the opponent's active Pokemon holds
  a positive boost; and for a boosted active, the band of forecast share 0.20 and above on its own: P, C and M.
- **S1 split** by whether OUR active (the seat's) is at more than two thirds HP [left out here: a remark on the project owner's own games].
- **What they did instead:** on S1's rows where the person stayed, the share that attacked, used a status or other
  move, or fainted first.

## 5. What each outcome would mean (named before the run)

- S1 `MODEL-SWITCHES-MORE`: where the model wants out, strong players stay more than its own kind does: [left out here: a remark on the project owner's own games]
  staying in is how people play these positions, and the model's switching is a habit of self-play.
- S2 `EXPECTS-SWITCHES-TOO-OFTEN`: the forecast expects its own kind; against people it over-reads switches, which
  feeds every choice that is a bet on a switch.
- Both `ABOUT-THE-SAME`: [left out here: a remark on the project owner's own games]: what prompted the test is selection.
- A class of one sign for S1 and the other for S2 is possible and is reported as it is.

## 6. Limits stated before the run

A spectator row hides the seat's unshown moves and Pokemon from the model, which shifts its shares toward what has
been shown; the control carries the same shift, the model's real rows do not. People's and past selves' games differ
in teams and length beyond the strata. A person's choice is seen only through what was carried out. Our own games are
on the training teams.

## Amendments

### Amendment 1 (2026-12-25 23:31 PST, the second insights worker; written before any row is built, any share is forwarded or any switch is counted)

Read before this: the rule, the bank code, the LAYOUT of Stage B's stored rows (array names and shapes, row counts;
no forecast value and no share read), the spectator reader's sources at the pin, some raw log lines (the shape of
Pursuit, `|cant|`, `trapped`), one eval manifest. The bars and the two class rules (sections 2 and 3) are unchanged.

1. **Stage B's stored rows are not enough, so the rows are built again.** They hold the forecast (enough for S2) but
   NOT the seat's own action shares, NOT the observation of most rows, and not what S1's splits need (own active's
   shown moves, boosts). Same logs (every rated log of 2026-12-01 to 12-25), same past-self games (Stage B's seeded
   quarter), same reader binary, same pin, same finals. CHECK: the forecast of every rebuilt row must equal the stored
   one within float16 rounding, else the run stops. This time the observations are kept.
2. **Rows where the model had no move to pick are left out of S1.** The spectator mask allows only moves the seat's
   active has SHOWN; with none shown, only switches are legal and the switch share is 1.0 by construction, which is
   not a pick. Such rows are counted. For the same reason S1's strata gain a third axis, the number of legal moves (1, 2,
   3, 4), so that people and the control are compared at the same handicap. This is the deciding row. Beside it,
   deciding nothing: the rule's two-axis strata, and each number of legal moves on its own (4 = no handicap on the moves).
3. **Trapped turns are left out of S1 and S2 and counted:** a switch was not open to that side. Read from the log:
   the foe's active is Dugtrio / Diglett / Trapinch and the side's active is neither Flying nor a Levitate species;
   Magneton / Magnemite and a Steel type; Wobbuffet / Wynaut; or `|-activate|<side>|trapped` or a partial trap
   since both were last sent in. (Arena Trap is assumed on Dugtrio; nearly all carry it.) Checked against the control's
   requests (`trapped` / `maybeTrapped`).
4. **What the side did in turn N**, from the log lines between `|turn|N` and the next turn: its FIRST event decides.
   A `|switch|`, or `|-activate|<side>|move: Pursuit` (Pursuit caught it leaving, so section 1's "would have been
   carried out first" has this one exception): switched. Its `|move|` line: stayed (a `|cant|...|slp` followed by its own
   Sleep Talk or Snore line is that move). `|cant|`: stayed, could not act. `|faint|` or `|drag|` first: stayed. No event and
   the turn went on: stayed, cut off (the foe fainted first). No event and the game ended there: left out, counted.
   A move with `[from]lockedmove`, or `|cant|...|recharge`: no choice, left out, counted. "Attacked" = the move is a damaging
   one in the data facade. Checked against the control's real commands (both seats), and in people's games against the
   Rust reader's opponent label; disagreements are counted and reported.
5. **The control's seats.** S1: the past self's seat. S2: the trainee's seat looking at the past self (Stage B's rows).
   The banked games are loss-enriched for the trainee (10 losses and 5 wins kept per opponent), so past selves win more
   than half of them. Beside the verdict, deciding nothing: the control read from BOTH seats, where every game brings its winner and
   its loser once.
6. **A greedy control.** Past selves and trainees play their first choice in these games, while a share of 0.70 in
   sampled play would switch 70 % of the time: this pushes C up, so part of any P - C below 0 can be greed, not self-play's habit.
   Beside the verdict: C_full = the final's own switch share on the trainee's REAL row (full information, forwarded) at the
   same decisions: what a sampling self would do. P - C_full is given with the same strata; it decides nothing, but
   if P - C passes the bar and P - C_full does not, the report says the class rests on greed.
7. **How it goes** (the coordinator's question; no class). On S1's rows, for the side in the seat: (a) G = the game's
   result (1 / 0.5 / 0) minus the final's win chance at the row, which takes out how good the position looked;
   (b) dV = the final's win chance at the seat's next turn row minus at this one (the result if the game ended first);
   (c) dM = the change over the turn, and over three turns, of (own team's HP - the foe's), in Pokemon (unseen Pokemon
   count 1.0); (d) whether the active that was in fainted in the turn. Each for those who attacked, stayed in any way, and
   switched; the differences attacked - switched and stayed - switched are averaged over the deciding strata with the
   stayers' weights. "Better" or "worse" is said only if the interval of G's difference excludes 0 for all three
   finals. It is not a causal number: who stays and who switches are not the same people in the same positions, and the final's win
   chance was trained on self-play and sees a handicapped seat.
8. **Boosts in S1.** S1's rows are also split by whether the SEAT's own active holds a positive boost, and by whether the
   FOE's active does (from the observation's active block); P, C, M, what they did, and item 7, in each. No class.
9. **Bands.** Rating of the side concerned from its `|player|` line: below 1300, 1300-1499, 1500+; no rating is a fourth
   side column. Every table is given for each band and for all rated. A shares' boundary (0.20, 0.50, 0.70, 0.90) with a
   share within 1e-5 of it: the row is left out and counted.
10. **Averaging.** A stratum with fewer than 10 control rows is left out of both sides and counted. Intervals: 2,000
    seeded resamples of games, people's and the control's drawn independently, strata weights recomputed per
    resample. Beside the 1500+ row: the same with people's PLAYERS resampled in place of games (strong players repeat).
11. **Not run:** the owner's own games are not read; nothing of them enters this test.

### Amendment 2 (2026-12-26 01:05 PST, the second insights worker; written AFTER the score was read: it decides nothing)

The classes were computed once, as the rule and Amendment 1 fix them: S1 `UNCLEAR`, S2 `UNCLEAR`. They are not recomputed.
The tables show something the limits only named: on S1's rows the seated final gives switches 0.97, while the past self
that really played the seat switched on 0.52 to 0.55, and the final's win chance there averages 0.20 against a result of
0.49. So the spectator seat may change the model far more than "a handicap". Added, described as added after, on the
control's TRAINEE seat, where the same decision exists as a real row (new forward of the real rows only,
`switch_seat.py`, `result_switch_seat.json`):

1. on the rows where the spectator view gives a switch pick at 0.70 or more: how often the real row's pick is such a
   pick too, the two switch shares, and the two win chances against the result; the same by the number of legal moves;
2. the forecast's "any switch" on the same decisions from the spectator row and from the real row, by band, against what
   the past self did. The real row's calibration is the one that says whether the forecast over-reads switches among its
   own kind when it is seated properly.

Note on the run (2026-12-26): the score step (217 s, one core, nice 19) was started while the ship gate held its lock (held
since 00:47:36); the rows and seat steps started with the lock free. Nothing of the result depends on it.
