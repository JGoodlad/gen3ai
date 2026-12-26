# SET-BELIEF test: the verdict rule, written before any model forward (2026-12-25, the insights worker)

**The question.** When an opposing Pokemon has shown a move, does our network's belief about the REST of its set
respond to that move as well as simply counting whole sets does? [left out here: a remark on the project owner's own games]
The network's move belief is a per-species Smogon usage prior plus a learned correction, one independent share a move,
with shown moves pinned; it has no move-with-move prior. This file fixes what is measured and how it is read. A change
to it is an AMENDMENT below, dated, with its reason, made before the numbers it affects are seen.

## 1. Units

- **The model:** the three X74 round-4 finals (seeds 7371, 7372, 7373), on CPU, with the code of their training pin
  `9e97cad5` (the blind-spots audit's finding F1: main does not replay them as trained). Every verdict must hold on
  all three.
- **A moment:** a decision row of our seat at which an opposing Pokemon has k shown moves, k in {1, 2, 3}, and this
  (Pokemon, shown set) is in the row for the first time in that game: the first decision after a move was first
  shown. k = 1 is the primary case.
- **A unit:** (moment, candidate move B), B a move the network holds as a candidate for that species and that is not
  shown (the candidate rule is the network's own; Hidden Power types are scored as one move "Hidden Power" or left
  out, whichever the belief tensor allows without invention: say which).
- **Species:** the 25 with the most k = 1 moments in the own-games index, fixed from the index before any forward.
- **Truth:** own games: the Pokemon's real set (the game's input log). Public games: the moves it had shown by the end
  of the game, used ONLY for Pokemon that showed four moves (a selected sample: long games, Pokemon that stayed in,
  sets whose four moves all get used; say what that biases).

## 2. What is compared, on the same units

- **NET**: the network's share for B (sigmoid of its posterior logit).
- **PRIOR**: the Smogon per-move usage the network starts from (the belief with its learned correction zeroed).
- **COUNT**: a counting model of whole sets: P(B | species, shown set S) = (n(S and B) + a * PRIOR(B)) / (n(S) + a),
  with a = 2 pseudo-sets. For own games it counts our training teams' sets, leaving out the team the scored Pokemon
  belongs to (COUNT-POOL: the same population the network trained on, so a ceiling it could have reached). For public
  games it counts four-move sets shown in public games dated before the cut-off 2026-12-01, and is scored only on
  games from that date on (COUNT-PUBLIC). No Smogon sample sets are on disk: that baseline is NOT run, and is named
  as missing.
- **Score:** the Bernoulli log-likelihood of the truth, summed over a moment's candidates (nats a moment; higher is
  better), and its mean per unit; calibration (ten equal-width bins of the share against the observed rate) per
  source. Intervals: 95 %, resampling GAMES.

## 3. The two verdicts

**V1, level.** D = mean over k = 1 moments of [LL(NET) - LL(COUNT)], per final.
- `COUNTING-BEATS-NETWORK` if the interval of D lies below 0 for all three finals;
- `NETWORK-AT-LEAST-AS-GOOD` if it lies above -0.05 nats a moment for all three (a margin, so that "no worse" is a
  claim with an interval inside a bar, not a failure to find a difference);
- else `UNCLEAR`.
Read for own games (primary) and for public games (secondary: it carries the spectator pipeline's own penalty, which
the same rows of past-self games pushed through the spectator view measure). Also report LL(NET) - LL(PRIOR): whether
the learned correction helps at all.

**V2, response (the matched control).** For each k = 1 moment with shown move A, the same row with A swapped for
another move A' of that species (its move slot, its move events in the history window and the last-move cell, as the
audit's cure swap did it), all else equal. For every candidate B: d_net = logit NET(B | A) - logit NET(B | A'), and
d_count the same for COUNT. beta = the slope of d_net on d_count through the origin, interval by resampling games.
- `RESPONDS` if beta's interval lies above 0.5 for all three finals;
- `DOES-NOT-RESPOND` if it lies below 0.5 for all three;
- else `UNCLEAR`.
The edit's own artefact is measured by the same swap applied to a shown move of ANOTHER opposing Pokemon: d_net of
this Pokemon's candidates should then be near 0; if its spread is more than a quarter of the real swap's, V2 is
`VOID` (the edit, not the move, moves the belief).

## 4. Named in advance

- **A pair named in advance** [left out here: a remark on the project owner's own games]: Salamence, Brick Break shown -> a Fire move (Fire Blast or Flamethrower) on
  the set: NET, PRIOR, COUNT and the observed rate, own games and public games.
- **The twenty (species, A, B) pairs with the largest absolute lift** in COUNT-POOL (|log P(B | A) - log P(B)|, at
  least 30 sets with A), chosen from the index before any forward: the same four numbers each.
- **The forecast against the belief** [left out here: a remark on the project owner's own games]: on decision rows where the opposing active
  Pokemon really carries Explosion or Self-Destruct, the network's belief that the move is on the set, its forecast
  share for that move this turn, and how often it was used on that turn; by the Pokemon's HP band (above 67 %, 34-67 %,
  below 34 %), for past selves and, where rows exist, for people. No verdict is attached; it is a table.

## 5. If counting wins

Report by how much (nats a moment and, for the named pairs, shares), and list the fixes by class without choosing:
a set-level prior in place of independent moves (an input / architecture change; Smogon or ladder replays are allowed
sources); more training weight on the belief (a recipe change); an add-on-side correction of the panel that needs no
training. Nothing trains without the owner.

## 6. Limits stated before the run

Own games are on the training teams: they say what the network learned where it had every chance to. Public games
say what it does on sets it never trained on, through a pipeline that is itself off-distribution. Four-move truth is
a selected sample. COUNT-POOL has seen the population the scored sets come from; the network has too.

## Amendments

### Amendment 1 (2026-12-25, the Stage A worker; written before the index was built and before any model forward)

Nothing above is changed. These are the choices the rule left open, fixed here so that no number can pick them.
What had been looked at when this was written: the observation layout, the prior table of one final, one game's
rows (to learn how a shown move appears), the pool's size, and the timing of one forward. No belief was scored.

1. **Shown.** A Pokemon's shown set is the move ids above 0 in its four move-slot cells of the opposing team block,
   read through the extractor's own layout: the same cells the network pins. The observation shows every Hidden
   Power as the one untyped move (num 237).
2. **Candidates, and Hidden Power.** B is a candidate when the network's own prior table calls it learnable for the
   species (`move_prior_probs > 2 * _ILLEGAL_PROB`, the rule main's `offpool_belief` meter uses), it is not shown,
   and it is not in the Hidden Power family (237 and the sixteen typed nums). **Hidden Power is LEFT OUT as a
   candidate**: the belief tensor holds it as a typed composition and the observation as the untyped move, so one
   "Hidden Power" share cannot be read off without inventing a rule. A shown Hidden Power stays in the shown set,
   and for COUNT a pool set with any typed Hidden Power carries "Hidden Power".
3. **Truth and exclusions (each counted in the result).** Truth is the Pokemon's four moves in the game's input
   log, typed Hidden Powers folded to 237. A moment is EXCLUDED when its shown set is not a subset of the truth
   (a called or copied move), or when its species is not on the logged team. A true move the prior table calls
   unlearnable is counted (`truth_illegal`) and is not a unit; the moment stays.
4. **The 25 species** are ranked on the k = 1 moments that pass 3.
5. **PRIOR** is `sigmoid(move_prior_logits[species])` read from the network's buffer, and is verified per final
   against a forward with the move head's weight and bias set to zero.
6. **COUNT-POOL.** The pool is what `utils.team_loader.TeamLoader` loads at the pin (the pin's `data/teams`). The
   team left out is ONE pool team whose six (species, four-move set) pairs equal the scored Pokemon's team; a game
   whose team matches none is counted and scored with nothing left out. Descriptive only, beside it: the same count
   with nothing left out.
7. **V2, the other move A'.** For a k = 1 moment of species s with A shown, A' is drawn (seeded, in index order)
   from the other moves s shows as its FIRST move elsewhere in the index, in proportion to how often, so the swapped
   row is a state that occurs. A's move slot is replaced by a slot vector of A' taken from such a moment (so its PP
   is that of a move used once), its move events in the window and its last-move cell are renamed, and the slots
   are re-sorted, as the audit's swap did. A moment whose species has no other first-shown move has no swap
   (counted). **Units:** the candidates of the moment other than A'. The verdict's beta uses every such unit.
8. **V2, the artefact control, and "spread".** In the same row, one shown move C of ANOTHER revealed opposing
   Pokemon (drawn seeded among all of them) is swapped the same way for a C' drawn as in 7. d_ctrl is the scored
   Pokemon's logit change over the same units. Spread = the root mean square over units; the comparison is
   RMS(d_ctrl) / RMS(d_net) on the moments that have both swaps, per final; above 0.25 on any final voids V2.
   The point estimate decides; its interval is reported.
9. **V2, read beside the verdict and deciding nothing** (declared now because of a property of COUNT seen in its
   formula, not in data: a candidate no pool set of the species carries has COUNT = 2 * PRIOR / (n(S) + 2), so its
   d_count is log((n(A') + 2) / (n(A) + 2)), which is the pseudo-count and not a set fact; some seventy such
   candidates a moment enter the slope's denominator and pull beta toward 0 whatever the network does): (a) beta on
   the candidates that at least one pool set of the species carries; (b) the correlation of d_net with d_count.
   If (a) and the verdict disagree, the report says so and the verdict stays the rule's.
10. **Named pairs.** Ranked over the 25 species on the whole pool (nothing left out), A any move with at least 30
    pool sets of the species AND at least one k = 1 moment in the index, B a candidate that at least one pool set
    of the species carries (otherwise the "lift" is the pseudo-count of 9). Their four numbers are read on the k = 1
    moments with A shown. **The Salamence pair** is read per Fire move and as "either": NET and PRIOR as
    1 - (1 - p_FireBlast)(1 - p_Flamethrower) (the network's moves are independent shares), COUNT by counting sets
    with either; on the k = 1 moments with Brick Break shown, and beside it on every moment (k = 1 to 3) with Brick
    Break shown and neither Fire move shown.
11. **Intervals.** 2,000 seeded resamples of games (a game = one trace file); a mean is the resampled sum over the
    resampled count. Loss-enriched traces are NOT re-weighted (the rule's D is a mean over moments); D by game
    result is given as a description.
12. **The forecast table (section 4).** Rows: our non-forced move decisions in past-self games where the opposing
    active truly carries Explosion or Self-Destruct. Belief: the share of that move (given apart for rows where it
    is already shown, where it is pinned). Forecast: the flat-intent share of the seat holding that move (0 when it
    holds no seat; the share of rows with a seat and the OTHER-move share are given). Used: the opponent's logged
    command for that turn names the move (its choice, which is what the forecast is trained on; a choice made and
    never executed still counts). The command is joined through the opponent's own request lines; a game where the
    count of its requests and of its commands differ is left out and counted.

### Amendment 2 (2026-12-25, added by the coordinator's message, recorded before the index was built)

A known reader gap: a move named by a `|cant|` line (stopped by Taunt, a Focus Punch that lost its focus, no PP)
is not recorded as shown in the observation (`src/rust_sim/src/present/board_reading.rs`, the `"cant"` arm reads
the Pokemon only), so the network cannot know it. The rule's moments and units stay as they are: shown means shown
IN THE OBSERVATION, for NET, PRIOR and COUNT alike. Added beside the verdict row, deciding nothing:
**COUNT-WITH-CANT**, the counting model given the observation's shown set plus every move a `|cant|` line had
named for that Pokemon before the moment. Reported: on how many moments the two shown sets differ; on those moments
the log-likelihood of COUNT-WITH-CANT against COUNT and NET, (a) over the units left when the cant-named moves are
taken out for all three, and (b) over all the rule's units with COUNT-WITH-CANT's share of a cant-named move pinned
as the network pins a shown move (sigmoid(10)); and, in the truth check, the number of moments where a cant-named
move was truly on the set and absent from the observation. The protocol lines are joined to rows by the count of
our seat's non-wait requests equalling the game's rows; a game where they differ gets no cant join and is counted.

### Amendment 3 (2026-12-25, the Stage A worker; written AFTER the first full score was read: it decides nothing)

The verdicts were computed once, as the rule and Amendments 1 and 2 fix them, and are not recomputed differently.
Three things were added to the result afterwards, each a description, each marked "added after" where it is shown:

1. **The artefact control came out at exactly zero, for a structural reason.** The network computes a Pokemon's
   move belief from that Pokemon's own token BEFORE any attention (`extractor_forward._apply_move_belief`, "T0
   resolve"), so a swap in another Pokemon's cells or in the history window cannot move it: the largest change of
   any of the 400 logits under the control swap is 0. The control as written therefore passes without testing the
   edit of the scored Pokemon's own cells. Added: what the swap changes in those cells (how its move slot differs
   from a real slot of the same move, and how often the last-move cell names the shown move). NOT measured: the
   effect of the old move's outcome flags staying in the last-move cell under the new move's id.
2. **The Salamence pair by opponent** (past selves, bots), because the bank mixes both and training met only the
   first kind.
3. **The forecast table** gains the forecast share's quantiles, the count of rows above 0.01 and the mean largest
   seat share (for scale).

Also disclosed: the score script was run once on a 1-in-60 sample of the games (130 games) to test the code before
the full score; its output was not used to choose anything (every choice above predates it).

### Amendment 4 (2026-12-25, the insights worker, on the coordinator's ruling; written before any Stage B row exists)

Stage B's counting model is **THE LADDER SET TABLE**, built once, and it is also the table a fix would ship; so it
is specified here, not left to the run.

1. **The table.** From rated public games dated BEFORE 2026-12-01: every Pokemon that showed four moves by the end
   of its game is one set (species, four moves; a move called by another move does not count as shown; typed Hidden
   Powers fold into "Hidden Power", as in Amendment 1). A set enters only if every move is learnable by the species
   by the network's own prior table (format-legal) and the side it was on held no species twice (species clause).
   **Minimum counts:** a species has a table when it has at least 50 such sets; a shown set S is conditioned on only
   when at least 5 sets of the species hold it. Otherwise the answer is PRIOR.
2. **TABLE(B | species, S)** = (n(S and B) + a * PRIOR(B)) / (n(S) + a), a = 2: the usage prior is the floor.
3. **Scored on both sources, with NET and PRIOR on the same units:** (i) public games dated 2026-12-01 or later
   (never a game the table was built from), truth = four-move sets; (ii) the Stage A moments of our own games,
   truth = the real sets (here the table has never seen the population: the network has).
4. **HYBRID** = the table with the network's EXISTING learned correction on top: logit HYBRID(B) = logit TABLE(B) +
   [logit NET(B) - logit PRIOR(B)], on both sources. It says whether a fork could keep the correction.
5. **The decision the coordinator attached** (for the add-on unit, fix B): **`TABLE-BEATS-NETWORK-ON-PUBLIC`** if
   LL(NET) - LL(TABLE) on (i), at k = 1, has its interval below 0 for all three finals. The own-games score (ii) and
   HYBRID are reported and decide nothing here.
6. **Against the selection in (i)'s truth** (four-move sets are what the table is made of, which favours it): beside
   the verdict row, on EVERY Pokemon of the scored public games with at least one move shown later than the moment,
   the mean log share each model gave the moves that were shown later (it cannot charge a move wrongly raised, so it
   decides nothing). If TABLE wins the verdict row and loses this one, say so plainly.
7. Smogon's named sets are not fetched; the training pool is not a source.

### Amendment 5 (2026-12-25 22:20 PST, the Stage B worker; written before any Stage B row, set or count exists)

Nothing above is changed. Amendment 4 leaves these open; they are fixed here so that no number can pick them. What
had been looked at: the code, the audit's spectator scripts, one public log's header, the number of public logs per
day (6,339 dated 2026-12-01 to 12-25; 15,411 in October and November; 406,590 in all, every file name distinct).

1. **Whose rating.** The sets scored in (i) belong to the player OPPOSITE the reading seat (the seat whose rows are
   built). The coordinator's "the reading seat rated 1500+" is read as the audit's `humans` mode reads it: the
   player whose behaviour (here: sets) is scored has a pre-battle rating of 1500 or more on its `|player|` line. A
   game must carry `|rated|`. Beside the verdict, deciding nothing: the same numbers on the games where BOTH
   players are 1500+ (the literal reading).
2. **Which logs.** EVERY log dated (by its folder) 2026-12-01 or later; no sampling. If that yields fewer than 3,000
   scored k = 1 moments, the report says so; no earlier log is added (those built the table). Each qualifying seat
   of a game is read (both seats can be, scoring two players); intervals resample GAMES (log files).
3. **Rows.** The audit's spectator pipeline at pin 9e97cad5 (`main.x50_r1` decision points, `LiveReader` with no
   team, its one prefix guard a seat), every decision point (forced ones too, as Stage A's rows), with a
   `live_reader` built from the pin's own Rust sources (`git archive` of the pin, `cargo build --release`), run
   with `POKESIM_ALLOW_STALE_BUILD=1` because the stamp counts the `Cargo.lock` that cargo writes and the pin
   lacks (the sources are otherwise identical: checked by a recursive diff), and with `POKESIM_DATA_DIR` = the pin's
   `data/pokemon`.
4. **Moments, shown, candidates:** Amendment 1, items 1 and 2, on the spectator rows. The verdict row is k = 1 in
   the 25 species; every species is given beside it.
5. **Truth (i).** From the log alone: a Pokemon's moves are its own `|move|` lines, with a move carrying a
   `[from]` tag that names another move left out (called or bounced; `[from]lockedmove` and a tag naming the move
   itself count, as `bank_pure.walk_record`), Struggle left out, typed Hidden Power folded. Truth exists only for a
   Pokemon with EXACTLY four such moves; one with more than four (Transform, Mimic) has none and is counted. The
   Pokemon is joined to the observation's slot by species; a side holding a species twice gives no truth (counted).
   A moment whose shown set is not a subset of the truth is excluded and counted. A true move the prior table calls
   unlearnable is counted (`truth_illegal`) and is not a unit.
6. **The table** is built exactly as Amendment 4.1 says, with: legality of a folded Hidden Power = the species'
   legal row allows num 237 or any typed Hidden Power num; a move name the data facade lacks excludes the set
   (counted); every qualifying (game, side, Pokemon) is one set, so a team played many times is counted many times
   (the table is usage-weighted, like the prior). Rated games of every rating, both sides.
7. **HYBRID** as Amendment 4.4. Where the table answers PRIOR (no table, or n(S) < 5) HYBRID equals NET.
8. **The guard (Amendment 4.6)** on every moment (k = 1 to 3, every species) of a scored player's Pokemon in the
   scored games that showed at least one more candidate move later in the game (the protocol's final shown set
   minus the moment's shown set, candidates only): per moment the mean log share of those moves, then the mean over
   moments, per model, with game-resampled intervals for NET - TABLE; the k = 1 / 25-species subset beside it.
9. **(ii)** is scored on Stage A's stored forwards (`fwd/<seed>/base_*`), nothing forwarded again; its verdict row
   is Stage A's (k = 1, 25 species, truth check passed).
10. **The pipeline penalty.** Every past-self game of Stage A's index (opponent `sentinel_*`) is pushed through the
    spectator view (both seats' records merged by `main.x50_r1.spectate.spectator_view`, our trainee's seat read).
    A spectator moment is matched to a Stage A moment by (game, species, shown set). Penalty = LL(NET, spectator
    row) - LL(NET, real row) on the matched moments, the same units and truth (the real set); the matched and
    unmatched counts are given.
11. **The selection, measured where truth is complete:** on own games (Stage A's moments) the Pokemon whose shown
    set reached four moves by the end of its game (the protocol walker's last request, `cant` excluded) is the
    subset a four-move truth would keep; D = LL(NET) - LL(TABLE) and LL(HYBRID) - LL(NET) are given on that subset
    and on its complement. In public games: by species, the share of Pokemon with a move shown that reach four.
12. **V2 on public rows** is run only if the swap plans can be drawn as Amendment 1.7 does with no new code path
    beyond the existing swap; otherwise it is named as not run.

### Amendment 6 (2026-12-25 22:45 PST, the Stage B worker; after a one-chunk smoke of the pipeline and a header count, before any Stage B score)

Seen since Amendment 5: a smoke of the public step on the first 60 December logs (its rows and truth codes, no
score), and the `|rated|` and `|player|` header lines of the public logs. Of the 6,339 December logs, 3,411 carry no
`|rated|` line; the 2,928 rated ones hold 817 seats whose opposing player is rated 1500+ (1,861 at 1300-1499, 2,990
below 1300, 188 with no rating). At the smoke's yield that is far fewer than the 3,000 k = 1 moments the coordinator
aimed for (an estimate of the order of 700 in the 25 species).

1. **The decision row is not changed:** Amendment 5.1's population (scored player 1500+, rated games).
2. **Added beside it, deciding nothing: ALL-RATED**, the same statistics on every seat of a rated December game
   whatever the opposing player's rating (and by band: below 1300, 1300-1499, 1500+, no rating). It gives the
   sample size the coordinator aimed for, at the cost of a population the decision was not written for.
3. So the public step reads every seat of every rated December log; the score selects by the opposing player's
   rating. Unrated logs stay out (Amendment 4: rated games).

Correction to Amendment 6 (22:55 PST): its "smoke of the public step on the first 60 December logs" was in fact on
the first 60 logs of 2026-05-18 (the run script passed the reader's path where the cut-off day goes, so every log
qualified). Its output was deleted unscored. The header counts in Amendment 6 are unaffected (they were read
separately, by folder). The step now refuses a cut-off that is not a day.

### Amendment 7 (2026-12-25 23:20 PST, the Stage B worker; after a one-chunk smoke of the self-spectator step, before any score)

The smoke (56 past-self games, every Stage A moment of them matched, 624 of 624; nothing scored) took 5.8 s a game
(the merge of the two seat streams and the prefix guard), so all 3,679 past-self games would take some six CPU-hours.
**Amendment 5.10 is narrowed to a seeded sample:** a quarter of Stage A's past-self games, drawn without replacement
by `numpy.random.default_rng(20261225)` over their Stage A game indices in index order (`rng.permutation`, the first
quarter, rounded down). The reach counts of Amendment 5.11 are still read on every game. The smoke's output is not
used.

### Amendment 8 (2026-12-26, the Stage B worker, on the coordinator's request after Stage B was accepted; written before either number is computed; both decide nothing)

Written to `stage_b/result_stage_b_addenda.json`; no new forward.

1. **NET against PRIOR, paired.** (a) On the guard of Amendment 5.8: NET - PRIOR in the mean log share of the moves
   shown later, per final, 95 % game-resampled intervals, for 1500+ and all rated, by k (1, 2, 3) and pooled, on
   every Pokemon (truth codes 0 and 2) and on the Pokemon that did not reach four moves (code 2). (b) On the
   four-move rows (code 0): LL(NET) - LL(PRIOR) by k, every species, 1500+ and all rated.
2. **k = 0.** The public step stored the full belief only at moments with k >= 1 (and, for every row, only the
   Explosion / Self-Destruct logits); the observations of k = 0 rows were not kept. So NET at k = 0 CANNOT be scored
   without a new forward, and is not. TABLE (S empty) against PRIOR is model-free and is scored beside it: a k = 0
   unit is the first decision row of a seat at which a revealed opposing Pokemon has no move shown; its truth is
   the protocol's final shown set, joined through that seat's moments of the same species (k >= 1, which carry it):
   four-move truth where the code is 0, and the guard's later-shown version (codes 0 and 2); a Pokemon that never
   showed a move has no truth. Candidates as Amendment 1.2. 1500+ and all rated.
