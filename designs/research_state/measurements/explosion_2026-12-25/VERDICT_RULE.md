# EXPLOSION test: the verdict rule, written before any count or forward (2026-12-25, the insights worker)

**The questions** [left out here: a remark on the project owner's own games].

1. **Does our own model almost never explode**, so that self-play never teaches the forecast? (first, and model-free)
2. How often do people rated 1500+ use Explosion or Self-Destruct when they carry it, by species, HP and turn?
3. Against that: the model's FORECAST share for the move on such turns, and its BELIEF that the move is on the set.

A change to this file is an AMENDMENT below, dated, with its reason, made before the numbers it affects are seen.

## 1. Units

- **A carrier-turn:** a turn on which a Pokemon whose set holds Explosion or Self-Destruct is active at the start of
  the turn and its side chooses a move or a switch (not a forced replacement).
- **Own games:** the banked eval games of the three X74 runs at step >= 438M; both sets are in the input log, so
  carriers are known. Two seats are counted apart: the past selves' (the `sentinel_*` opponents) and the trainee's own.
- **Public games:** rated games with the player concerned at 1500+ (and 1300-1499 and below 1300 as side columns),
  protocol lines only. Carriers are NOT known unless the move is used. Two readings, both reported:
  (a) **by species share (the main one):** uses per species-turn, divided by the share of that species' sets that
      carry the move (Smogon's move usage in `data/pokemon/gen3_move_priors.json`), for species with a share of 20 %
      or more; our own games are also computed this way (with the pool's share) so that the two are like for like;
  (b) **by hindsight (descriptive only):** turns of Pokemon that did use the move at some point, up to and including
      that use. It is conditioned on the outcome and overstates the rate.
- **Bands:** HP above 67 %, 34-67 %, below 34 %; turns 1-5, 6-15, 16 and later; the species named in advance:
  Snorlax, Metagross, Forretress, Gengar, Claydol, Cloyster, Weezing, Regirock, Steelix, Exeggutor, and "all others".
- Intervals: 95 %, resampling games.

## 2. The verdicts

**E1, the suspicion.** R = (uses per carrier-turn, past selves and the trainee pooled, own games) / (uses per
carrier-turn, people 1500+, reading (a)), over the named species pooled, and per species where each side has at
least 200 carrier-turns.
- `SELF-PLAY-EXPLODES-LESS` if R's interval lies below 1 and its point is below 0.5;
- `ABOUT-AS-OFTEN` if the interval lies inside [0.67, 1.5];
- else `UNCLEAR`.

**E2, the forecast in our own games** (truth known). On carrier-turns of the past selves' seat, as our seat's
decision rows see them: F = mean forecast share for the move; U = how often it was used.
- `FORECAST-UNDER` if F / U has its interval below 1 and its point below 0.5, for all three finals;
- `FORECAST-CALIBRATED` if the interval lies inside [0.67, 1.5] for all three;
- else `UNCLEAR`.
Reported by HP band and by the BELIEF band (the belief that the move is on the set: below 0.5, 0.5-0.9, 0.9 and
above). A move that faints its user has not been shown before the turn it is used, so there is no "shown" split.

**E3, the forecast against people** (secondary; spectator rows at the pin, so it carries the pipeline's penalty): the
same F against people's U on turns where the move was then used (how much the forecast gave the explosion that came),
and on all turns of species with a carrier share of 20 % or more. No class; a table, with the same rows of past-self
games pushed through the spectator view beside it.

## 3. What follows from each outcome (named before the run)

- E1 `SELF-PLAY-EXPLODES-LESS` and E2 `FORECAST-CALIBRATED`: the forecast is right about its own kind and wrong about
  people because self-play does not explode: an exposure / opponent-population matter (teams, opponents), not a head bug.
- E2 `FORECAST-UNDER`: the forecast under-reads the move even where its own data shows it: a learning or
  representation matter in the intent head (for example the gap between the set belief and the forecast).
- E1 `ABOUT-AS-OFTEN` and E2 `FORECAST-CALIBRATED`: [left out here: a remark on the project owner's own games]
  what prompted the test is the tail of a calibrated forecast seen through selection; say so and count how often an explosion at a forecast under 5 % is expected by chance.

## 4. Limits stated before the run

Reading (a) assumes Smogon's carrier share holds in every rating band and that carriers and non-carriers of a species
are in play equally long. Our own games are on the training teams. E3 is on the spectator pipeline.

## Amendments

(none)

### Amendment 1 (2026-12-25, the insights worker; written before any count for this test, after the SET-BELIEF Stage A table was read)

1. **E2 is already answered** by the forecast-against-belief table of the SET-BELIEF test's Stage A
   (`~/.cache/gen3ai/handoffs/set_belief_2026-12-25/result.json`), whose definition is E2's and whose numbers were
   produced after this rule was written and before this amendment: on 20,590 carrier-decisions of past selves in
   2,567 own games the forecast share is 0.00033 / 0.00020 / 0.00012 (finals 7371 / 7372 / 7373) and the move was
   chosen on 0.090 [0.085, 0.094] of them. F / U is under 0.004 on all three: **`FORECAST-UNDER`**. It is not run again.
   The same table answers the first half of E1 for our own games: the past selves choose the move on about one
   carrier-turn in eleven (0.045 above 67 % HP, 0.149 at 34-67 %, 0.249 below 34 %). E1's ratio against people is still to run.
2. **E4, added: the label finding.** At the X74 pin the forecast's training label is UNKNOWN whenever the opponent's
   move is followed by a switch-in before our next decision (`IntentLabel::build`, pin 9e97cad5; main keeps the move
   since d8d674b99). If that is the cause, the same near-zero must show for every move of that kind and not for others.
   In own games (past selves' seat, as our rows see it), for each class: F = the mean forecast share for the move that
   was then chosen, on the turns it was chosen; and the share of those turns on which the forecast's first guess was
   that move. Classes: (i) Explosion / Self-Destruct; (ii) Baton Pass; (iii) any other move chosen on a turn where the
   mover fainted before our next decision and a replacement came in; (iv) the control: any other move, not followed
   by a switch-in, matched to (iii) by the mover's species.
   - `LABEL-EXPLAINS` if F in each of (i), (ii), (iii) is under a quarter of F in (iv), on all three finals;
   - `LABEL-DOES-NOT-EXPLAIN` if F in (ii) or (iii) is at least half of F in (iv) on all three;
   - else `UNCLEAR`.
   Not a proof of cause: the same finals trained after the fix are the direct test, and none is read here.

### Amendment 2 (2026-12-25, the E4 worker; written before any E4 row was classified, counted or forwarded)

E4 as written leaves open the window, the opponent's choice, what the control excludes, and how it is matched.
Fixed here; nothing above is changed. What had been read when this was written: the code (`IntentLabel::build` at
9e97cad5 and at 15136b61, the diff of d8d674b99), one game's protocol record, the eval-trace folders, the runs'
metadata, and Stage A's forecast table (E2). No E4 class has been counted.

1. **Rows.** Our seat's non-forced decision rows in games against past selves (`sentinel_*`), in games whose
   request walk equals the rows and whose opponent commands join by order (Stage A's joins). X74: the three runs'
   games at step >= 438M, each final forwarded on ALL of them (as Stage A, so class (i) must reproduce Stage A's
   "forecast on the turns it was used": a check); each final on its own run's games is a side row.
   **Beside it (the coordinator's addition, no class):** BOUNDARY-1's three production runs (pin 15136b61, which
   holds d8d674b99), each run's LAST checkpoint on its OWN games at step >= 278M (the same twelve eval steps, 22M
   before the end, as X74's window), with the code of that pin.
2. **The window W of a row:** the lines of our own seat's protocol record from that row's request to our next
   NON-forced request (so a forced replacement of ours, and theirs, falls inside it). A row after which no
   non-forced request of ours comes (the game ended) has an OPEN window.
3. **The choice:** the opponent's logged command for that turn; only `move <name>` counts (a switch, a numeric or a
   missing command is left out and counted). Typed Hidden Powers fold to Hidden Power.
4. **Classes, exclusive, in this order.** The mover = the opposing Pokemon active at the row.
   (i) Explosion / Self-Destruct chosen. (ii) Baton Pass chosen. (iii) another move chosen, the mover faints in W
   and an opposing switch-in follows that faint within W. (iv) **the control:** another move chosen, W closed, no
   opposing switch-in (switch, drag or replace) in W, the mover does not faint in W, and NO forced request of ours
   in W. The last condition is added because at the pin the window that closes on OUR forced switch is UNKNOWN too
   (`phase_is_forced_switch`, the same function's first line), so a move that knocked ours out was never a target
   either; the rule's "not followed by a switch-in" would let those turns into the control.
   (v) **described, deciding nothing:** another move chosen, no opposing switch-in, the mover does not faint, and a
   forced request of ours in W (our Pokemon fainted, or our own Baton Pass): masked at 9e97cad5, labelled at
   15136b61. The control under the literal reading, (iv) and (v) together, is a side row. Everything else (e.g. a
   move then our Roar) is counted as "other".
5. **F and the first guess.** F = the forecast (flat-intent) share of the seat whose move is the chosen move (0 when
   no live seat holds it; the share of turns with a seat is given). The first guess is the argmax over ALL forecast
   columns (move seats, the other-move column, switches); a turn counts when that argmax is the chosen move's seat.
6. **Matching (iv) to (iii) by the mover's species:** F(iv) = sum over species s of w_s * F(iv | s), w_s = the
   share of (iii) turns whose mover is s, over the species present in both; the share of (iii) turns whose species
   has no control turn is reported. The same for the first-guess share. In a resample of games, the weights and the
   means are both recomputed. The unmatched control is given beside it.
7. **The class** is read on the point values of the ratios F(class) / F(iv) (the rule names no interval), on each
   final; a ratio within 1 % (relative) of its bar (0.25, 0.5) is reported as at the bar and makes that comparison
   undecided (UNCLEAR). The ratios' 95 % intervals (2,000 seeded resamples of games, Stage A's method) are given.
8. **Described:** for (i) and (iii), whether the mover's own move line (not called by another move) came in W
   before its faint (executed) or not; for (i) on BOUNDARY-1, Stage A's forecast table (Amendment 1.12 of the
   SET-BELIEF rule: belief, forecast, used, by HP band) on that line's own rows.

### Note after E4's numbers (2026-12-25, the insights worker; nothing above is changed and the class stands)

E4's class by the rule is **`LABEL-DOES-NOT-EXPLAIN`**, and it comes from arm (iii) alone: F(iii) / F(iv) = 0.62, 0.63,
0.64 on the three X74 finals, at or above the bar of one half. Arms (i) and (ii) are at 0.0005 to 0.0016 and 0.028 to
0.037 of the control. The rule's prediction for (iii), which I wrote, was ill-posed: a move of class (iii) is an
ordinary move that is labelled on every other turn it is used, so a mask on the turns its user then faints can only
thin its training signal, never remove it; only moves that are ALWAYS followed by a switch-in (Explosion,
Self-Destruct, Baton Pass) can be driven to zero. That is seen now, not predicted, so it changes no class: it is the
reason the class and the main signal disagree, and the reader should weigh (i) and (ii), and the BOUNDARY-1 finals
trained with the fixed label (0.19 to 0.39 on the same arms), for themselves. A sharper rule for a later test: arms
(i) and (ii) alone against the control, on finals of ONE line trained with and without the fix.

### Amendment 3 (2026-12-26, the Stage B worker; written before any E1 count or E3 row is computed)

E1 and E3 leave these open; fixed here. Read before this: the code, the SET-BELIEF Stage B rows' layout (no forecast
read), Stage A's E2 table.

1. **The move:** Explosion and Self-Destruct are one move class ("the move"). A species' carrier share is the sum of
   the two shares, capped at 1: Smogon's from `data/pokemon/gen3_move_priors.json` (read through the data facade at
   pin 9e97cad5 if the facade exposes it, else the file at that pin) for people; the share of the pin's training-pool
   sets of the species that carry either (Stage A's `pool.json`) for our own games.
2. **A carrier-turn / species-turn, both sources alike, from protocol lines only:** each `|turn|N` line opens turn N;
   the Pokemon active on a side at that line is "in play" for turn N (a forced replacement happens mid-turn and is
   never at a turn line). A **use** = that Pokemon's own `|move|` line of the move in turn N (before `|turn|N+1` or
   the end; a `[from]` tag naming another move is not a use). Executed uses, not choices, on both sides (people's
   choices are not logged); the E2 table's choice-based rate is beside it. Turns at which the side has no choice
   (recharge, a locked move) are not removed (not visible in a log line before the turn; stated as a limit).
   HP band: the Pokemon's last HP fraction at the turn line. Turn band: N.
3. **Own games:** the 7,763 games of the SET-BELIEF Stage A index (X74, step >= 438M), read from the trainee seat's
   protocol record. Seats: the past selves' (the opponent side of `sentinel_*` games) and the trainee's (every game).
   Carriers are known from the input log; the direct rate (uses per true carrier-turn) is given beside reading (a).
4. **Public games:** every RATED log in the bank (2026-05-18 to 2026-12-25), the player concerned rated 1500+ (pre-battle
   `|player|` rating; side columns 1300-1499 and below 1300).
5. **Reading (a):** for the named species with a Smogon carrier share of at least 0.20 (the same species on both
   sides; one whose pool share is 0 is left out of both and counted): rate = sum of uses / sum over species of
   (species-turns x share), pooled and per species. **Reading (b), hindsight:** turns of a Pokemon that used the move
   in that game, up to and including its first use; uses / turns.
6. **R** = own (a) / people 1500+ (a), past selves and trainee pooled. Interval: 2,000 seeded resamples of games, each
   side resampled independently, R recomputed per resample. Per species where the own side has at least 200 true
   carrier-turns and the people side at least 200 effective carrier-turns (species-turns x share).
7. **E3** reads the forecast stored by SET-BELIEF Stage B (no new forward): the public December rows and the
   past-self spectator rows, turn decisions only (not forced). F = the flat-intent share of the seats holding
   Explosion or Self-Destruct (0 when no live seat holds it); the belief = 1 - (1 - b_E)(1 - b_SD) at the active
   opposing slot. "The move was then used" = the opposing active's own move line of it in that row's turn (joined by
   the row's turn number). Tables per final: (i) people (scored player 1500+; and all rated) on turns where it was
   then used: F, its quantiles, the share of those turns with F >= 0.05; (ii) people, every turn of a species with a
   Smogon share >= 0.20: F, U, belief, by HP band; (iii) past selves through the spectator view: true carrier-turns
   (carriers from the input log): F, U, by HP band, and on turns it was used.
