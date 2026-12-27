# The luck tracker (`main.luck`): how lucky was one side over one game

Always-current. It owns `src/main/luck/`: what the tracker computes, the engine it shares with any later review of
choices, what it reads, how it was validated, and what it does not do. It is a tool for a person's own games (the
Chrome add-on's saved games, `src/main/assist/README.md`) and for banked bot games. It trains nothing, feeds nothing
to the network, and reads the opponent's true team only in the validation.

```bash
python -m main.luck <saved game .jsonl>            # a game the add-on saved: the report, and <game>.luck.json beside it
python -m main.luck <capture .json> --side p1      # a banked ws_frontend capture, read as its viewer saw it
python -m main.luck <capture .json> --side p1 --truth   # the same with both true teams (the validation's reading)
python -m main.luck <replay .log> --side p2        # a public replay log: the event list, NOT a luck figure (§8)
python -m main.luck.validate run --list <captures.txt> --out <lines.jsonl> --model <zip> --mode truth
python -m main.luck.validate stats <lines.jsonl> ...
```

CPU only, one thread. The estimate is the add-on catalogue's `best` model unless `--model` names another.

## 1. What it computes

**Luck of one step = the win estimate after what happened, minus the mean win estimate over what the dice could have
done, with both players' choices held fixed.** Summed over the game.

- **The estimate** is the network's win probability from the VIEWER's seat at its next decision (the add-on's "We
  win"), or the result when the step ends the game. It is one function, used for the realised line and for every
  re-rolled one. So the sum has mean zero whatever the estimate's errors, provided the states and the dice are right:
  an estimate that swings too much mis-SCALES luck, it does not bias it. §6 measures the scale.
- **Why one seat only.** The realised term is then the same in every sampled state, so a guessed opponent team enters
  only through the mean. An estimate from the opponent's seat would be conditioned on the guess itself. The price: the
  two seats' totals are not exact opposites (§6 measures by how much).
- **A step is one server update the viewer chose in**, not a turn: from its decision to its next decision (a forced
  switch after a faint is a decision). An update in which only the opponent chose (its replacement while the viewer
  waits) belongs to the step it follows.

**The ledger is exact:** `start + luck + follow_up + remainder = end`.

| term | what it is |
|---|---|
| `start` | the estimate at the first decision (the matchup and the teams, as the network reads them) |
| `luck` | the dice |
| `follow_up` | where the realised step holds an update only the opponent chose in, every line (the realised one too) is scored with the network's first pick there; the opponent's actual choice against that pick is a CHOICE and is booked here |
| `remainder` | every other choice of both players, and the estimate correcting itself. Never split further |
| `end` | the result; for a forfeit or an unfinished game, the estimate where the lines stop |

**No hindsight.** Only the choices that were played are re-rolled. Nothing in the record or the report says another
choice would have won; being outguessed, a bad matchup and wrong advice all sit in `start` and `remainder`.

## 2. A game, as one side saw it (`game.py`)

A `Game` is the viewer's information set through the last write (`main.value_search.info_set.InfoSet`: its lines,
requests included, split after each `|request|` into the writes the server shipped; its own commands), the
observation row at each decision, and the result (`played`, `forfeit`, or `open`).

A banked game (`game.from_capture`, `game.from_log`) also carries the truth: the core input log, its commands
regrouped by update with the opponent's first (the order the fresh-dice matcher feeds them; the reordered log is
replayed and must ship the viewer the same lines). A choice the simulator REFUSED (`[Unavailable choice]`: a switch
out of a trap the request could not rule out) changes nothing: the opponent's is dropped, the viewer's own is a step
of its own that re-rolls to nothing.

## 3. The shared piece (`engine.py`, `worlds.py`): states, and the re-roll of one update under ANY pair of choices

Nothing here is a new engine. A STATE is a core input log cut at the viewer's decision. The re-roll is the env core's
playout (`utils.rust_env.successors`, the search's leaf engine): each line reseeds at the viewer's choice, plays the
update, and stops at the viewer's next decision, whose row the network scores. `main.prober.falsifier`'s re-roll
(`utils.bridge.reconstruction.reroll_turn`) needs the true seed and both true teams, so it cannot serve a game seen
from one side; its definition of luck (both actions fixed, the turn re-rolled) is the one used here.

`Reroller.reroll(states, side, action, seeds, root_rank=...)` takes the viewer's action as an index or a token and
the opponent's choice as the state holds it (`State.with_opponent(token)` replaces it; `State.opened()` leaves it to
the network, `root_rank` choosing which of its picks; `Reroller.opponent_odds` gives the odds of those picks). The
seeds are the caller's, so two choices can be compared on the same states and the same dice. The luck tracker calls
it with the choices played.

### 3.1 States with the truth (`engine.TruthStates`)

The true log itself.

### 3.2 States with the opponent's sets hidden (`worlds.HiddenStates`)

Built ONCE per game, from everything the viewer had seen by the end, with S'-HONEST's leak-honest builder
(`main.value_search.honest_worlds.HonestSampler`; `designs/endstate/design_sprime_honest.md`): Smogon-prior sets that
Showdown's validator accepts, each kept only when a replay on fresh dice reproduces every line the viewer was
shipped (`pokesim::fresh_dice`, byte for byte). Each world carries the trajectory that reproduced the game. A step's
states are the worlds cut at its decision (the matcher's carried `prefix`: the trajectory replayed exactly).

What this does to the answer: luck that is entangled with the hidden stats (a damage roll, a Speed tie) is partly
read as the opponent's set, because a world that makes the seen number ordinary is likelier to be kept; crits,
misses, side effects and paralysis are not affected. The spread of the total across the worlds is reported
(`luck.sd_worlds`) and enters the headline's interval, with the distance §6 measures.

**When no world is found for the whole game** (a set the prior does not hold or holds rarely, dice too rare for the
builder's budget, or a line the simulator cannot print: the public site runs newer rules), the worlds are built write
by write (`worlds.incremental`) and reach the last decision before the write that stopped them. Every later step is
LEFT OUT with the reason (`HiddenStates.stop`): the first line that differs (the simulator's against the game's), or
that the search ran out of its TIME, which says nothing about the game. Nothing is guessed, and no step after the stop
is scored, because no state after it can be trusted.

**The time** is half of `--budget` (180 s of the default 360), as wall time, the failed whole-game try included, so
how far a slow game gets depends on the box's load. It is checked between two writes: one long search can overrun it
and still be cut off right after it succeeded. A report that says the time ran out is worth a second run with a larger
`--budget`; the draws are the same, so it passes through the same states and goes on. What makes a write slow is a
rare set that several lines pin together (an opponent's maximum HP by the percent a fixed heal shows, its Attack by
two hits).

### 3.3 Dice the simulator rolled earlier and still holds (`engine.held_dice`)

A sleep or confusion counter, an Encore, a Disable, a partial trap, an Outrage-family lock and Uproar are rolled once,
at their onset. A re-roll of the wake-up turn from the realised state never varies, so an early wake would score
nothing. When the update reads such a die (a sleeper that is ACTIVE; a volatile of the active Pokemon), the state's
last updates are re-matched on fresh dice from the onset (the truth: `from_segment` with the true seed before it;
a hidden-sets world: its `prefix` cut at the onset), so the counter is drawn from what the viewer had seen by then.
A redraw that fails inside its work bound keeps the simulator's own draw and the step is counted
(`held_not_redrawn_steps`: its counter's luck is not in the total). A sleeper on the bench rolls nothing. A pending
Future Sight is left out (its damage was rolled at the cast; that roll's luck is not scored).

### 3.4 Choices nobody made

- **A re-rolled line can need a choice the game never had** (the opponent's replacement after a faint that did not
  happen). The network's first pick answers it, in every line. `invented` in the record says how often, and how much
  of the absolute luck sits on steps with such lines; `--mode truth2` of the validation re-reads games with the
  SECOND pick (§6).
- **The viewer may never have seen the opponent's choice** (it was asleep, flinched, fully paralysed, or knocked out
  first). With the truth the choice is known. Without it the matcher's stand-in (the first choice the sampled set
  offers that reproduces the lines) is arbitrary, so the tracker replaces it per world with the network's best pick,
  from the opponent's seat, that still reproduces the game's lines (`stand_in_steps`).

## 4. Which die did it (`events.py`)

No table of odds is written. The re-rolled lines are the alternatives and their shares are the odds, so every figure
is the simulator's. A line's SHAPE is its protocol lines with the HP numbers taken out. Walking the realised shape in
the order the dice were thrown, each position where some re-rolled lines leave it is ONE EVENT:

- its odds are the share of the lines still on the realised path that stay on it;
- its credit is the change in the mean estimate from knowing it went that way;
- what is left when the whole shape is known is the numbers: "the damage rolls".

The credits add up to the step's luck exactly (a telescoping sum), so a crit that changed nothing is credited about
nothing whatever its odds, and a thing that did NOT happen (a 30 % paralysis that failed) is an event too. When fewer
than 4 lines stay on the realised path, more lines are drawn (doubling, to 512 per state) if the piece is worth 2
points or more; if still too few, the rest of the step is one merged event, flagged. The step's luck is always the
first, fixed-size sample's; the extra lines only split it.

## 5. The second opinion (`material.py`)

`(our Pokemon standing - theirs) + (our team's health - theirs)`, read off the viewer's own lines
(`main.prober.falsifier.material_margin`'s score), with no network in it. The same re-rolled lines scored with it
give `second_opinion.material_luck` in Pokemon. It shares no error with the estimate.

## 6. Validation

Run `python -m main.luck.validate` (commands at the top). Estimator: the add-on catalogue's `x74_r4_s7371`. Games:
banked P* against Kakuna games of the S'-HONEST read's raw arm
(`designs/research_state/measurements/sprime_honest_play_2026-11-06/`), both true teams and the seed known, neither
player the estimator. Intervals are 95 %, a bootstrap over GAMES (a game's two seats drawn together). **Two bots, not
people: every figure below is a property of this estimator on these games.** The figures are the files of
`designs/research_state/measurements/luck_tracker_validation_2026-12-25/` (its README names the raw records).

### 6.1 Known teams (2026-12-25; 297 of 300 games read, 593 seat-games, 29,553 steps)

Four games were refused by name (a forced loss; a command order that would not replay).

| the design promises | measured |
|---|---|
| total luck averages zero | +0.2 points [-0.9, +1.3]; P*'s seat -1.5 [-3.9, +1.3], Kakuna's seat +1.9 [-0.6, +4.5] |
| how large one game's luck is | SD 29 points; median size 16, one game in five above 35, one in twenty above 61 |
| the winner's luck is positive | +13.6 points [+11.3, +15.9]; the loser's -13.1; positive for 71 % of winners |
| the two seats are near opposites | correlation of one seat with minus the other 0.81; their sum has SD 18 points (median size 8) against 29 for one seat: the price of the one-seat estimate (§1) |
| the realised line replays to the game's next position | every step, on the current code (one step of an early run did not; its game was redone, and eight early games rerun give their stored totals exactly) |
| the swings are the right size | a little too large: slope of (result - start) on total luck 0.80 [0.67, 0.94] (below) |

**The size of a swing, and a phase cut that did not hold.** The slope, over steps, of result minus the step's
expected estimate on the step's luck (1 = right size), on the 297 games above (the FIT set) and on 99 games not
among them (the HELD-OUT set, 198 seat-games, run after the fit):

| | fit set | held-out set | both (396 games, 791 seat-games) |
|---|---|---|---|
| mean total luck, points | +0.2 [-0.9, +1.3] | +0.2 [-1.7, +2.1] | +0.2 [-0.7, +1.2] |
| the winner's luck, points | +13.6 [+11.3, +15.9] | +14.9 [+11.4, +18.3] | +13.9 [+12.0, +15.8] |
| slope of (result - start) on total luck | 0.80 [0.67, 0.94] | 0.97 [0.76, 1.21] | **0.84 [0.72, 0.96]** |
| step slope, turns 1 to 5 | 0.48 [0.03, 0.93] | 1.23 [0.57, 1.83] | 0.70 [0.31, 1.08] |
| step slope, turns 6 to 15 | 1.08 [0.82, 1.38] | 0.64 [0.18, 1.11] | 0.99 [0.73, 1.23] |
| step slope, turns 16 to 30 | 0.62 [0.40, 0.86] | 1.06 [0.72, 1.41] | 0.74 [0.54, 0.93] |
| step slope, turns 31 on | 0.87 [0.71, 1.02] | 0.89 [0.61, 1.19] | 0.87 [0.74, 1.02] |
| early steps of 10+ points: n, mean size, mean result change in their direction | 92, 16.5, -0.9 | 43, 16.5, +24.7 | 135, 16.5, +7.3 |

On the fit set the first five turns looked over-stated (0.48), and a two-factor correction (0.5 for turns 1 to 5,
0.85 after) was ruled and built. **The held-out set did not confirm it** (1.23; its large early swings were followed
by more than their size), and with the two factors the corrected luck UNDER-states there (slope of result on
corrected luck 1.18 [0.90, 1.50]). The cut by phase had been made after looking at the data, on a phase with few
large steps. **Ruling (2026-12-25, replacing the first): ONE factor, 0.85, for every turn** (`report.CAL`), from the
pooled slope 0.84 [0.72, 0.96]; every event's credit is shown corrected the same way. Mean zero and the winner's
luck hold on both sets.

Single events on the fit set, per seat-game: 0.15 events over 10 points in turns 1 to 5, 0.40 in turns 6 to 15, 0.45
in turns 16 to 30, 0.55 from turn 31; over 20 points 0.03 / 0.08 / 0.10 / 0.17. A crit's median credit falls from
3.4 points early to 1.4 late; its 90th percentile is 14 to 17 points throughout.

Other readings:

- **The choice nobody made** (§3.4): 9 % of re-rolled lines needed one; 16 % of steps had such a line; weighted by
  the size of each step's luck, 13 % of the luck rests on those steps. In 8 % of steps the realised line held an
  opponent replacement; the booked `follow_up` averages 5.4 points a game in size, +0.6 in sign.
  **With the model's SECOND pick instead** (40 of the games, 79 seat-games): a game's luck total moves by -0.4 points on
  average, SD 6.7, median size 2.4, 90th percentile 9.1; the two totals correlate at 0.98 and no game with luck above
  10 points changes sign. The rule moves a typical game by 2 to 3 points.
- **The second opinion** (§5): correlation with the estimate's luck 0.44; the same sign in 64 % of seat-games (71 %
  when the luck exceeds 10 points); the same largest step in 33 %. Much of the estimate's luck is on events with no
  immediate material change (a freeze, a paralysis, a sleep turn). It supports direction more than it supports which
  event; the report names an event as the one that mattered most only with a clear lead (§9).
- **The estimate itself** is too sure at the ends (positions it rates 96 % were won 93 %; 4 %, 7 %), and each seat
  starts 5 points optimistic (the two starts sum to 111).
- **Dice held by the simulator** (§3.3) were drawn again in 1.6 % of steps.
- **Cost**, one thread: mean 12.8 CPU-s a game, median 10.6, 90th percentile 21, worst 55.

### 6.2 The opponent's sets hidden

61 seat-games of the fit set read as their viewer saw them (six sampled teams each; `--mode hidden`), 2026-12-25.

- **Coverage:** 51 fully covered (84 %); 10 partly, between 38 % and 98 % of their decisions; 92 % of all decisions.
  14 needed the write-by-write build (§3.2), 6 of them ending fully covered. The ten that stopped: three lack only
  the final update, one ran out of its 480 s of wall time, six met a line no sampled team reproduced in time (one of
  OUR exact HP numbers after their hit, a Hidden Power's type).
- **Against the known-teams answer** (50 seat-games covered both ways): the luck total differs by +0.5 points on
  average, SD 10.1, median size 4.6, 80th percentile 10.6, 95th percentile 21.3; correlation 0.96; the same sign in
  97 % of the games whose luck exceeds 10 points; the largest event on the same step in 69 %.
- **The stated range covers it:** each difference divided by its game's own stated SD (the sampled teams and the
  dice) has variance 0.87, and 94 % lie inside the 90 % range. No extra term is added (`report.CAL["hidden_sd"]`).
  Recomputed from the stored records after the spread began to count a team that misses a step (§9): the same
  0.87 and 94 %; two of the 50 games had counted fewer than six teams (their spreads 12.1 to 11.5 and 25.7 to 17.0
  points).
- Mean +1.8 points [-1.9, +5.2]; the winner's luck +18.8 [+9.3, +27.5]; the two seats correlate at 0.95.
- **Cost** per seat-game, CPU with the matcher: median 50 s, mean 125, 90th percentile 419, worst 525.

### 6.3 Planted cases (`planted.py`, with a forward that answers 0.5 everywhere)

| case | what the tracker says |
|---|---|
| a crit that lost the game | the crit -46 points of a step worth -48 |
| a crit on a hit that knocked out anyway | 0, at odds about 1 in 8 |
| a miss that did not matter | +2 (it removed the chance of a crit) |
| an early wake from sleep | -44 on "woke up"; 0 with the redraw of §3.3 switched off |


## 7. Reading a game the add-on saved (`saved.py`, `team.py`)

The add-on's `gen3ai-owner-game` v1, read by the add-on's own reader (`main.assist.games`: hashes and chain checked, a
damaged file refused). A game marked inconclusive, in the game or by `ignore_result` in `game_notes.json` beside it, has
no result here.

- **Lines**: every `in` event's kept lines, in order, except the whole log a rejoin re-sends, reduced to the form the
  pinned simulator prints: the room's lines dropped, `|t:|` normalised, the `player` lines' avatar and rating emptied,
  each request's `rqid` stripped, everything before `|teamsize|` replaced by the simulator's own header. Nothing else
  is rewritten. The bare `|` divider must be in the saved lines: the simulator prints it and every line is compared.
- **Choices**: per request that asked for one, the last `/choose` sent while it was open (an `/undo` clears it),
  turned into the simulator's token with that request.
- **Our team**: `head.team.packed`, else rebuilt from the first request (`team.team_from_request`): exact stats, item,
  ability, moves, level and gender; a nature, EVs and IVs that give those stats. Lost: happiness (the maximum is
  assumed; 0 with Frustration), a Hidden Power's power when never shown active (70), and the split of a stat into
  nature / EVs / IVs, which the simulator does not need but the network's row encodes, so the estimate can differ
  slightly from the panel's.
- **The opponent's nicknames arrive as the species and its name as `Opponent`.** The sampled teams take their
  nicknames from the same lines, so the simulator prints the same idents.
- **The panel's figure**: each `advice` event's `win` is kept beside the tracker's own estimate, and the record says
  by how much they differ (`panel`). Luck is always computed with ONE estimate for the realised line and the
  re-rolled ones (§1); the tracker loads the model the saved advice names when the catalogue holds it, so the two
  agree.
- **The rows** are read off a rebuilt state's replay (`HiddenStates.rows`): a row is a function of the viewer's lines.

## 8. Replay logs

**A public replay** (`replay_log.py`) shows both sides' HP in percent and carries no request, so no state can be
rebuilt and nothing re-rolled. It gets the list of the chance events its lines show, by turn, with who each went
for, marked `is_luck_figure: false`. A count of them is not luck. Not listed, because a log cannot show them: damage
rolls, Speed ties, Quick Claw.

### 8.1 A player's own replay, with the requests rebuilt (`replay_view.py`, `picks.py`)

A replay downloaded by a player shows that player's HP exactly, and its `|t:|` lines mark where each server message
began; only the requests are missing. With the player's team, `replay_view.rebuild` makes them again with the
simulator itself, one write at a time: a full state that reproduces every line so far is advanced over the write's
battle lines by the fresh-dice matcher, and when all of them are reproduced the line the simulator prints next is
that write's request (`LearningMatcher`). The player's choice for an update is read off the write's own lines; a
choice that never executed (knocked out or unable to move first) is unseen, and the first of the Pokemon's moves
that reproduces the lines stands in, marked. The rebuild stops at the first write no state reproduces, names the
line, and yields nothing after it.

Everything it yields is REBUILT and labelled so. A request is the simulator's, from the player's true team and the
same visible history: it equals the server's wherever the pinned simulator and the server agree and the request does
not depend on something hidden (`trapped` under an unrevealed trapping ability).

`picks.Panel` reads a row the way the add-on's panel does (`main.assist.readout`'s arrays, the decoder's rules):
our pick with every legal action's odds, the win estimate, what the opponent is expected to do, its active
Pokemon's believed moves, nature and Speed. `picks.decision_table` lists them for every decision of a game (a saved
game's own frames through `picks.saved_frames`, or a rebuilt replay's through `replay_view.frames`) beside the
player's choice and what the opponent was seen to do. It states the network's numbers; it carries no verdict.

### 8.2 The public server's spellings (`drift.py`)

The public site runs Showdown master and the simulator is the pin. A line master only SPELLS differently is put back
in the pin's form before any replay (`drift.to_pin`), and the report's notes name each rewrite: the hint the pin
prints after Knock Off, the recoil line's `[of]`, the called-move tag (`[from] move: Sleep Talk` against `[from] Sleep
Talk`), the Sleep Clause hint's "Pokémon", the Pursuit hint that master prints after the faint line and the pin before
it. A change of RULES is not there and cannot be: the pinned simulator plays the other rule, the replay stops at that
line, and the game is scored up to it. A wrong entry cannot produce a wrong answer, only an earlier stop.

Two entries need a Speed order, which the lines do not show. Both compare every Speed the hidden-sets builder can draw
(a Speed IV of 30 or 31, any EVs, any nature; the viewer's own Pokemon by their exact Speeds from the first request)
and rewrite only when one Pokemon is faster for all of them. In between, and on a possible tie, nothing is rewritten, a
note says so, and the game stops at that line if no state reproduces it: a guess would quietly bend the sampled sets.

- **The leads' abilities before turn 1** (`lead_ability_order`). Master announces them by ability (a weather ability,
  then Intimidate, then Trace: `onSwitchInPriority` in its generation 3 abilities, read at master 54ec6f0 of
  2026-12-24); the pin goes by Speed. A weather ability and an Intimidate do not touch each other, so the order is
  spelling: the Intimidate lines are moved before the weather line when the Intimidator is surely faster.
- **Two fainted Pokemon replaced at once** (`double_replacement_order`; upstream 437926906 of 2026-10-17). Master lets
  the first entrant take its Spikes and set its weather before the second switch line, then announces Pressure,
  Intimidate and Trace by ability; the pin prints both switch lines, then all of the faster entrant's lines, then the
  slower's. When only one entrant has lines no Speed is needed. The range counts a paralysis the switch line shows and
  a Speed-doubling ability in rain or sun; a Quick Claw's early entry is left to the replay's dice. Left alone, with a
  note that says why: an entrant that dies on Spikes and two entrants that can both set the weather (the RULES differ:
  `double_replacement_rules`), an uncertain order and a line the entry does not know between or right after the
  entries (`double_replacement_order_unknown`). On 710 constructed battles (invented teams, both seats, 2026-12-26)
  played by the pin and by master 54ec6f0, every one of the 426 rewritten streams equalled the pin's, and none in the
  pin's own form was changed; 477 stayed as they were for an uncertain order, 86 for the rules. One
  weakness: where nothing is printed between the two switches, master's order can also be one the pin prints for the
  other Speed order, so an uncertain block may be reproduced there by the sampled sets that fit it.

Not mapped: a lead Trace or Pressure beside either, and the other message-order changes (Destiny Bond and Grudge before
the faint line, a Future Sight knock-out's faint after `|upkeep|`, the Attract-end line, Hyper Cutter's `-fail`). The
hidden-team SEARCH (`main.anchors.search_side`, on the same builder and matcher) needs none of this: it reads its lines
off a replay of the battle's own input log by our simulator, so they are always in the pin's form.

## 9. The report (`report.py`)

A word first ("somewhat unlucky"), then the corrected total rounded to 5 points with its range, the ledger, the
events, what was left out and why, and the notes (what was assumed). Every step's luck and every event's credit is
multiplied by the one factor of §6.1 (`report.CAL`) before it is summed or shown. The range (about 90 %) adds in
quadrature the dice sampling error, the spread across the sampled teams and the factor's own uncertainty (§6.2: the
spread already covers the hidden-sets distance). The word follows the range: "lucky" or "unlucky" is said outright
only when the range clears zero by 5 points, else "probably somewhat lucky" with the sentence that no luck at all is
possible. When one event is more than two thirds of the total the first lines say so; an event on a step where the
count of Pokemon and health barely moves (under 0.05 of a Pokemon) carries the remark that its size is the network's
reading alone. An event is named "the one that mattered
most" only when its size less two of its standard errors exceeds the runner-up's plus two of its own; otherwise the
largest three are listed in turn order, unranked.

**The record** (`<game>.luck.json`, schema `gen3_luck_v1`) is read by other tools as a file, never by importing this
package. `steps[]`, `top_events[]` and `left_out[]` carry `k` (the decision's index), `turn` and, for a saved game,
`rqid` (the request's number: the key to join on). Credits in `top_events[]` are as the estimate booked them;
`headline_events[]` holds the events the report lists, already multiplied by the factor, so a reader never applies
it. `headline` is absent when no step could be scored. A sampled team that misses a step (most often the last
update) takes that step's mean over the others, so it still counts towards the spread.

## 10. What it does not do, and what is unverified

- **Bots, not people.** The validation's games are between two bots. The size of a swing, the factor and the
  hidden-sets distance are all measured there.
- **One game is a small sample.** Luck has an SD of about 29 points a game; the headline is rounded to 5 points and
  given with its range.
- **No verdict on choices.** `picks.decision_table` lists the network's picks beside the player's. Two judges of an
  override were built and tested, and neither may be shown: [`luck_judges.md`](luck_judges.md).
- **A rule the public server changed** (Encore's length, White Herb's timing, a knocked-off Pokemon taking a new
  item, the e-Reader berries) stops the replay at its line; the game is scored up to it.
- **A line of ours that depends on the opponent's exact hidden HP or stats** (Mirror Coat, Counter, a drain, recoil,
  Pain Split, Endeavor, Leech Seed) is reproduced only by re-matching the hits on that opponent on other dice
  (`fit.hidden_hp_search`, in the write-by-write build of both the hidden-sets builder and the replay rebuild); when
  its budget runs out the game stops at that line, named.
- **A refused choice of the viewer's** re-rolls to nothing and is scored as zero luck; a reconnect that lost an
  update's request stops the analysis at that turn.
- **A pending Future Sight's damage roll** and **Baton Pass by the opponent** inside a step are not treated
  specially: the first is unscored, the second is answered by the network's pick like a replacement.
- **No coverage rate for real saved games.** The hidden-sets builder has run end to end on a few; the only measured
  rate is the banked one, 84 % of seat-games (§6.2).

## 11. Tests

`src/main/luck/*_test.py` are unit tests: the event walk, the steps, the team rebuild, the saved-game reader, the
public server's spellings, the report's wording, the event list, the material score, the replay log's reading
(`replay_view_test.py`), the choice table's reading of lines (`picks_test.py`) and the expected estimate's
arithmetic with a stand-in re-roller (`expect_test.py`). One test of `drift_test.py` holds master's lines of a
constructed double replacement, put back, to the bytes the simulator prints. Three files carry the `sim` marker and run the real
simulator on the planted games of `planted.py`, with a forward that answers 0.5 everywhere:

- `planted_integration_test.py`, the whole tracker: a crit that lost the game takes the game's luck, a crit that
  changed nothing and a miss that did not matter are credited nothing, an early wake is luck only because the sleep
  counter is drawn again (the same game with the redraw off scores zero), the ledger closes, the realised line
  replays to the game's own next row, the record is a function of its inputs, and a game written in the saved format
  reads back to the same lines.
- `replay_view_integration_test.py`: a planted game written as a player's own replay gets every request back byte
  for byte (a last choice that never executed is a marked stand-in), a line the simulator does not print stops the
  rebuild at its turn and is named, and the choice table has one row a decision and no verdict.
- `expect_integration_test.py`, on the planted game where a choice is worth the game: Thunderbolt 1.0, Agility
  0.25 (lost to Surf, level against Recover, at even odds), and the four parts of §12 as exact figures.

## 12. The expected next estimate of a choice (`expect.py`): built and timed, not a product

The same re-roll asked another question: what was a choice worth BEFORE the opponent's choice and the dice were
known. `expect.expected` gives `E(a)`: the viewer's next estimate after its action `a`, averaged over full states
that agree with what was visible AT THAT TURN (`fit.fit`, carried from write to write; not the end of the game), the
opponent's choice by the network's own odds for it in each state (`Reroller.opponent_odds`), and dice seeds that are
the same for every action, so a difference of two actions is paired. A turn's change then splits exactly
(`expect.decompose`), `a` the action played and `a*` the network's pick:

| part | is |
|---|---|
| `E(a*) - now` | the estimate's own drift |
| `E(a) - E(a*)` | what the choice cost or gained |
| `E(a given their choice) - E(a)` | their actual choice against the network's odds for it |
| `next - E(a given their choice)` | the dice |

**Measured** (`other_figures.json` beside §6's; 8 banked games from one seat, 334 decisions, one thread, 6 states, 8 seeds; 2026-12-25): states 0.04 s
at the median and 1.4 s at the 90th percentile, but up to 377 s when a write forces a refit; playing out 3.9 s and
6.7 s; no decision without usable states on these games. One standard error of `E` 0.2 points at the median and 2.4
at the 90th percentile, of a difference 0.2 and 2.0; the noise is the states' disagreement, not the dice, so it falls
with the square root of the number of states. The four parts add up at every decision. Per step their SDs are: drift
7.4 points, their choice 6.2, dice 3.8, the choice 5.6 on departures. On 135 departures of a banked player from the
network's pick the difference favoured the pick in half and the departure in half.

**The free version** (148 banked games, 13,703 decisions): when the player's choice is the network's pick the next
estimate is today's plus 0.5 points [+0.4, +0.6] on average, SD 9.0; when it is not, minus 1.0 [-1.2, -0.8], SD 8.6.
Today's estimate is a nearly unbiased forecast when the pick is played and cannot price a departure.

**It is not a verdict.** The judge is the estimate that made the pick. Its test on results was run
([`luck_judges.md`](luck_judges.md) §5): the differences point the right way overall, at about a quarter of their
stated size, and neither direction passed alone, so nothing built on this may call a choice right or wrong.
