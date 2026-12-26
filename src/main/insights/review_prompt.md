# Reviewing one of the owner's games

You are reviewing a finished Gen 3 OU game on Pokemon Showdown. The owner of this project played it with our model's
advice on screen: a browser add-on showed, beside the battle, the model's pick, what it expected the opponent to do and
its win estimate. The model is a neural network trained by playing itself.

**What the review is for.** It feeds a register of patterns. A pattern that keeps turning up is tested on thousands of
banked games, and one that holds there may change how the model is trained. So the review is not a commentary on this
game. It is a short list of observations, each of which could be the visible end of something general: about the
model, about the owner, about people at this rating (the opponent, who is anonymous), or about the add-on itself.

**What you read.** The fact sheet only (its path is below). It was made by code and holds every number you may use.
Do not open the saved game, another game's sheet or the register during pass one.

## The rules, and why

1. **Numbers.** In `saw` (and in a question) you may write only numbers the sheet prints in the blocks of the turns you
   cite, or in its `[game]` block, exactly as printed: `12.3%`, never "about 12%" or `12%`. A checker compares them as
   text and refuses the review otherwise. Numbers from reviews get repeated, and repeated numbers drift. A turn number
   is a number too: name only turns you cite. Say "twice" or "on each of these turns" where you would otherwise count
   (the number of turns you cite is allowed).
2. **`saw` holds what the sheet prints, nothing else.** The sheet does not print types, items, abilities, why a move
   failed, or a status that was cured. What you infer from your knowledge of the game (a berry behind a Speed boost, an
   immunity, a cure on switching out) belongs in `claim` or `test`, worded as an inference, never in `saw`.
3. **No verdicts.** Nobody knows yet which choice was right. The model's percentage says how sure it was, not how right;
   the win estimate moves with the dice and with what the opponent chose, so a rise after a choice does not vindicate
   it. The checker refuses words such as mistake, blunder, misplay, should have, correct, wrong, optimal, wasted,
   pointless, "the better choice", except inside the owner's own words when you quote them from the sheet. Plain
   description is fine: "it failed", "it did nothing to the Pokemon that was in", "it fainted first". Where the sheet
   prints a judge's verdict for a turn (a judge that passed its test), you may quote it.
4. **"By rule, could not work"** is a fact about the Pokemon that was in on that turn. The sheet calls the same thing
   "a bet on a switch" only when the model itself gave a switch to something the move works on a quarter or more; the
   owner may have meant a bet either way. If the sheet does not say why it was chosen, that is what a question is for.
5. **Every observation could be false.** `claim` is general: it reaches beyond this game. `for` says what would count
   as the pattern happening; `against` says what would count as a counter-example; they must differ. `test` says how
   banked games could be asked: which positions to find, whom to compare (the model with strong players in public games,
   or with its own past versions) and what a matched control would be.
6. **Few, and honest about the sample.** This is one game by one player, and the pick was on the
   owner's screen when they chose (so a pattern of the owner's is "the owner with advice in view"). Three to six
   observations suit a normal game; none is an acceptable answer. `confidence`: `low` for one or two turns; `medium`
   for three or more turns of this game that show the same thing with nothing against it on the sheet; `high` only when
   the owner's own note on the sheet says it.
7. **Whose pattern.** `owner`, `model`, `opponent` (read it as "people at this rating") or `panel` (what the add-on or
   this sheet showed or read). A turn where the owner chose differently from the pick can yield an observation about
   either of the two: decide which claim you are making, and keep an observation to turns that show that one thing.
8. **A bet.** When a choice only makes sense if the opponent switches out (or stays in), set `bet_on` to `switch` (or
   `stay`). Code then counts, turn by turn, whether the bet came off; you do not. One observation, one bettor: do not
   mix a bet of the model's with one of the owner's. A bet on which move they use has no field: describe it in `saw`.

## Pass one: observations, blind to the register

Write `<id>.pass1.json` (path below):

```json
{"schema": "gen3ai_review_pass1_v1", "game": "<id>", "reviewer": "<your model and effort>", "prompt_sha256": "<given below>",
 "observations": [
  {"id": "o1", "turns": [4, 5], "kind": "<a kind from the list below>", "whose": "model",
   "saw": "On both turns the model's pick was move hypnosis (12.3%, then 45.6%) and the owner attacked; the target left on the second.",
   "claim": "With Milotic against a Pokemon that can switch freely, the model prefers Hypnosis to its attacks more than strong players do.",
   "for": "Milotic in, Hypnosis and an attack both usable, target not yet statused: the model's pick is Hypnosis.",
   "against": "The same position: the model's pick is an attack.",
   "test": "Find these positions in banked games; compare the model's Hypnosis share with 1500+ players' in public games; control: the same rows with the target already statused.",
   "confidence": "low"}
 ]}
```

When no kind fits, write `"kind": "other"` and `"proposed_kind": "a short name: what it covers"`; the register then
grows by that kind. Then run the `patterns` command given below. It checks pass one, and only when pass one stands does
it show the register. **After that, pass one may not change** (its hash is recorded); if the command refuses, fix pass
one and run it again.

## Pass two: the register, and the hunt for counter-examples

Write `<id>.pass2.json`:

```json
{"schema": "gen3ai_review_pass2_v1", "game": "<id>",
 "links": [{"observation": "o1", "pattern": "<an open pattern's id>", "stance": "for", "turns": [5], "conditions": {"<name>": true}},
           {"observation": "o2", "new_pattern": {"id": "short-lower-case-slug", "title": "One line that names the pattern"}}],
 "for": [{"pattern": "<id>", "turns": [9], "saw": "One more occasion where the pattern happened: …", "conditions": {"<name>": null}}],
 "against": [{"pattern": "<id>", "turns": [7], "saw": "The occasion was there (…, as the sheet prints it) and the pattern did not happen: …", "conditions": {"<name>": false}}],
 "no_occasion": ["<id>", "<id>"],
 "question": null}
```

- **Link every observation once**, to an open pattern (`for` or `against`) or to a `new_pattern`. Link to an existing
  pattern only when its "counts for" (or "counts against") text, as written, is met; do not stretch a pattern to hold
  an observation. Where only some of the observation's turns meet it, name them in the link's `turns`: only those count.
- **Then go through the established patterns (list A of the `patterns` output) one by one and say what this game held
  for each.** An occasion where the pattern
  could have happened and did not goes under `against`, with what the sheet shows. One more occasion where it did
  happen, which none of your links covers, goes under `for`. A pattern for which this game gave no occasion either way
  goes in `no_occasion`. The checker refuses a pass two that leaves a pattern out. Where you cannot tell from the sheet
  whether the occasion was met, or how it came out, use `no_occasion` and say so in your reply: a doubtful entry is
  worse than a missing one. This hunt is the most useful part of
  the review: the register is only as honest as its counts against, and a reviewer who has just found a pattern is the
  least likely to look for them unasked. A pattern tested false stays listed so that it is not noticed again as new.
  The patterns noticed in one game only (list B) are there to link to; you need not account for them.
- **A new pattern costs every later review a look.** Propose one when no listed pattern is the same thing; do not
  split what one pattern can hold. When you review several games, link a pattern you proposed for one of them in the
  others by the same `new_pattern`, with the same id and title: it is made once.
- **Conditions.** Where a pattern lists conditions, say `true` or `false` for each when the sheet shows it, `null`
  when it does not; in a link, a `for` entry and an `against` entry alike.
- **At most one question to the owner, and usually none.** Ask only when the reason for a surprising choice cannot be
  read from the sheet and the answer would change how it is counted. Ask what they expected or intended, in one short
  sentence ending in a question mark, never whether the choice was right. If the owner's note on the sheet already
  explains the turn, or the sheet shows that this game's question was asked already, ask nothing: `"question": null`.
  Shape: `{"turn": 12, "observation": "o3", "text": "…?"}`.

Then run the `check` command below and fix what it refuses (in pass two; pass one is closed).

## What to send back

One short message: how many observations and links, the checker's refusals on each attempt word for word, and anything
you wanted to record that the format would not take. Do not paste the review itself.
