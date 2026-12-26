# `main.insights` — from the owner's own games to tested insights

Always-current. Owns `src/main/insights/`. The operator's page is [`insights_runbook.md`](insights_runbook.md). The
owner plays Gen 3 OU with the add-on's advice beside the battle (`src/main/assist/README.md`); every game is saved
whole. This module turns a finished game into **facts** (by code), a **review** (by an agent, checked by code) and
entries in a **register** of patterns, from which a pattern can be **tested** on banked games and, if it is the
model's and holds, **proposed** for training. It trains nothing and feeds nothing to the network.

**Privacy.** The owner's games, fact sheets, reviews, register and summaries live under
`~/.cache/gen3ai/chrome_addon/insights/` (folder 700, files 600) and nowhere else: never in the repo, a test, a commit
or an outside service. The tests write synthetic games through the add-on's own saver.

## 1. The stages

| stage | by | reads | writes |
|---|---|---|---|
| facts | code (`facts.py`) | the saved game through `main.assist.games`; beside it, when present, the luck tracker's `<id>.luck.json`, `<id>.expect.json`, `<id>.judge.json`; `game_notes.json`; the register's question and answer | `facts/<id>.facts.json` and `.facts.txt` |
| review | an agent, by the fixed prompt `src/main/insights/review_prompt.md` | the text sheet only (pass one); then the open patterns (pass two) | `reviews/<id>.pass1.json`, `.pass2.json` |
| check | code (`review.py`) | the two passes, the sheet, the register | `reviews/<id>.check.json` |
| register | code (`register.py`) | checked reviews, the operator's events | `register.jsonl`, append-only |
| test | an agent with a brief, on banked games, with `src/main/insights/bank/` (§5) | a pattern's claim | a result file the `tested` state cites |
| training | a proposal page for the owner (§5; not built) | a pattern tested true | nothing trains without the owner's word |

Three rules carry it:

1. **Nobody types a count.** The register is a log of events; counts, games, first and last seen and state are derived
   (`register.view`). A wrong attachment, merge or promotion is undone by one `retract` event.
2. **Counts are by occasion where code can say so.** A pattern may carry a `filter` over fact-sheet rows (`occasion`,
   `hit`); the register then counts both over every sheet on disk, also the games reviewed before the pattern existed.
   Counts attached by reviewers are shown beside it, never mixed in.
3. **Numbers match exactly.** The text sheet prints each number in one form; a review's `saw` may hold only numbers the
   sheet prints for the turns it cites, compared as text (`facts.allowed`).

## 2. The fact sheet (`gen3ai_game_facts_v1`)

One block for the game and one a turn. Per decision: the position, the legal options with the model's share (those
of 0.1 % or more), the pick, the owner's choice and the share the model gave it, whether and how long the pick was on
screen, the owner's mark and note, what the rules say could not work (`main.assist.choice_rules`), what the model
expected of the opponent (its three first guesses and the total for a switch), what they did **and the share the model
had given that**, who fainted before the next decision, the win estimate before and after, and, where it is new
(another Pokemon in, or one more move shown), the model's belief about their active Pokemon's other moves as the
panel held it. Per game: the result by the add-on's reading rule, both teams as
seen, counts, differences by kind (`you status, the model attack`), phases by the Pokemon left on the smaller side
(6-5 early, 4-3 middle, 2-1 late), swings of 10 points or more, the luck report's headline, ledger and largest dice,
the owner's note, the question asked and its answer. A decision where the owner chose as the model did and nothing
else happened is one line.

- **The files beside the game are the luck tracker's**, read as files and never imported; the contract was agreed
  with its owner on 2026-12-25. `gen3_luck_v1`: `headline` (absent when no step was scored), `ledger`, the largest
  dice from `headline_events` when the record has it, else from `top_events` labelled as raw. `gen3_expect_v1`: per
  `rqid` the split `next - now = drift + choice + their_choice + dice` (or `their_choice_and_dice`). `gen3_judge_v1`:
  per `rqid` a verdict (`choice`, `pick`, `no difference`); it reaches the sheet only for a judge whose `test_passed`
  is true. What is missing is said on the sheet with the reason.
- `sources` holds the hash of everything the sheet was made from and `MADE_BY`; a sheet whose sources differ is out of
  date and `pending` says so.
- `worth_a_review` is false when nothing differed, nothing failed by rule, nothing swung and there is no note: such a
  game is skipped.

## 3. The review, and what the checker refuses

Two files (their shapes: `review.py`'s docstring; the prompt gives an example of each).

- **Pass one is blind to the register.** Observations: `turns`, `kind` (the register's list, which grows by `kind`
  events), `whose` (`owner`, `model`, `opponent` read as "people at this rating", `panel`), `saw` (this game, numbers
  from the sheet), `claim` (general, stated so that it could be false), `for`, `against`, `test`, `confidence`, and
  `bet_on` (`switch` / `stay`) for a choice that only works if the opponent does that.
- **`patterns <id>` closes pass one** (its hash and the patterns shown are written down) and only then shows the open
  patterns, in two lists: the ESTABLISHED ones in full (`register.established`: past `noticed`, counted in two games
  or more, or suggested for testing) and the ones noticed in one game only, by title. **Pass two** links every
  observation once, to a pattern (for or against; `turns` names those of the observation's turns that count; with the
  pattern's conditions) or to a new one, and then **accounts for every established pattern**: an occasion where it
  could have happened and did not (`against`), one more where it did (`for`), or none either way (`no_occasion`). It
  may hold ONE question to the owner.
- **One reviewer, several games:** a pattern it proposed for one game is linked in the others by the same
  `new_pattern` (the same id and title); the first merge makes the pattern, the later ones attach to it.
- **An observation of kind `other` proposes a kind** (`"a short name: what it covers"`); a new pattern made from it
  adds that kind to the register, by a `kind` event that names the review.
- **The checker refuses:** a number in `saw`, in a `for` or `against` entry or in the question that the sheet does not
  print for those turns or the game; a turn the game lacks; an unknown kind, whose or pattern; `against` equal to
  `for`; a pass one that changed after the register was shown; an observation linked twice or not at all; a shown
  pattern left unaccounted for, or counted and also listed as `no_occasion`; a question that is not about a surprising
  turn (a different choice, a rule failure, a swing), is not one short question, repeats a game's question, or asks
  whether a choice was right; and **words that call a choice right or wrong** (`review.VERDICT`) outside the owner's
  own quoted words, unless every turn cited carries a verdict of a judge that passed its test.
- **A review the register has taken** is checked again against the register as it was before its own merge (its new pattern
  may since have been merged away, reworded or dropped), and is never merged twice. If its sheet was made again since,
  what no longer matches is a warning, not a refusal; on the same sheet a refusal is real.
- **It warns, and takes the review,** when pass one followed an older prompt, when an observation of one side is linked
  to a pattern of another (the turns count there all the same), and above ten observations.
- The word list is a net for the lazy case, not a proof; it is tuned from real reviews (§6).

**A bet.** For an observation with `bet_on`, `merge` reads from the sheet whether the opponent did that on each turn
and stores it (`came_off`); the register shows "the bet came off k of n times", split by the pattern's conditions.
**A question.** `merge` records it and writes `<id>.ask.json` beside the game (`{id, rqid, text}`, the saved-games
format's section 7) for the add-on's look-back; the answer comes back as a `note` event in the saved game, which the
next `facts` takes into the register, or from the operator (`answer`). Either way the sheet then prints both. An
answer may carry the KIND of reason in a few recurring words (`--reason "a bet on a switch"`, `"took a risk because
behind"`) and then also the win estimate at that turn, so that reasons of one kind can be split by how the game stood
(`weekly` lists them).

**The text about one game** (`one_game.py`, `summaries/<id>.txt`) is what the add-on's look-back shows beside that game
(`/v1/game`, plain text, at most 6,000 characters), so it is about that game alone and for the player: the result, where
the choices differed, the luck, what could not work, the largest moves of the estimate, each note by its pattern's title
with its turns (and "did NOT happen" where the turns count against), the question and its answer. No pattern id, no state
or count, no verdict. The register decides which turns count, so a retracted note goes. A note about the record
(`panel`), or whose title holds an internal name or a verdict, is only counted; too long, whole notes go. Made by code;
rewritten by `facts`, `merge`, `answer` and `summary --write-missing` whenever it differs from what the files say now.
The screen `summary ID ...` prints for several games is the operator's message and is not kept.

## 4. The register

`register.jsonl`: one event a line with its number, time and author (`register.py`'s docstring lists them:
`kind`, `pattern`, `attach`, `filter`, `reword`, `state`, `merge`, `retract`, `question`, `answer`, `merged`,
`skipped`, `sent`). The file is locked while an event is added: the operator and a worker both write it, and an
event's number is its line.

- **A pattern's text can be said better** (`reword`: title, claim, for, against, test) once the first reviews have shown
  how it is read; what was attached stays and the old text stays in the log. A pattern with anything attached cannot be
  unmade by `retract`: drop it or merge it.
- **States:** noticed → worth testing → tested (true / false / unclear, with the measured numbers and the file that
  holds them) → proposed → done; dropped from anywhere. A pattern tested false stays listed, so that it is linked and
  not noticed again as new. `proposed` needs a pattern tested true.
- **What counts:** an `attach` with a game and turns, once a (game, turn), for the event that named it first.
  Evidence from elsewhere (a measurement, a remark) is listed with its source and not counted.
- **Splits:** by the model's hash (a new model starts at zero, so "did the change fix it" is readable) and by a
  pattern's own yes/no `conditions`.
- **A filter** asks flat facts of a sheet row (`register.FIELDS`, `LISTS`, `SIZES`): species, status, pick, choice,
  their classes, phase, legal options, field, HP and share thresholds. A fact that is not known never matches.
  Anything richer is a test on banked games, not a filter.

## 5. Test (the trace bank) and training (not built)

**A test** asks, with `src/main/insights/bank/`, whether a pattern holds on games already on disk: the runs' banked
evaluation games and the public ladder logs. Nothing is played, nothing is trained, and the judge is what happened in
those games, never the model's own estimate. How to run one: the runbook, "Testing a pattern". Its rules:

1. **The verdict rule is a file written before any number** (rows, bars, classes, what each outcome would mean, limits).
   A change is a dated amendment in that file, written before the numbers it affects.
2. **The model runs with the code of its training pin**, not of this checkout: another version reads the same weights as
   another network. `pin_boot.py` makes the folder importable there; the library uses only what the pin has.
3. **"True" holds on all three finals** of the line. Intervals resample games.
4. **People are compared with a matched control, never with the model's real rows.** A public log hides what the
   player held back, so a model put in that seat is handicapped; past-self games pushed through the same spectator view
   carry the same handicap. A row where the view leaves the model nothing to choose is not a choice (with no move of the
   active Pokemon shown, only switches are legal). And the handicap is large: of the
   spectator seat's switch picks at 0.70 or more, 46 to 49 % are such a pick in the model's real seat on the same
   decision, and its win chance there averages 0.18 to 0.19 where the real seat says 0.49. The control makes two sources
   comparable; it does not make a spectator row the model's advice.
5. **What was read is checked against what is known**: a rebuilt row's forecast against the stored one, the log reader
   against the control's real commands, a table against a second route to it. A failed check stops the run.

| file | what it is |
|---|---|
| `bank_pure.py`, `ladder_pure.py`, `boom_pure.py`, `e4_pure.py`, `switch_pure.py` | numpy only, tested: set counting, scores, intervals, the readers of protocol lines, the ladder set table, the matched rate |
| `bank_model.py`, `spec_model.py`, `pin_boot.py` | the model at its pin, the trace index, the layout, the spectator rows |
| `set_belief_*.py`, `stage_b_*.py` | does the belief know which moves go together? own games, then public ones |
| `e1_*.py`, `e3_score.py`, `e4_*.py` | is Explosion forecast, and used, as often as it happens? |
| `switch_rows.py`, `switch_score.py`, `switch_seat.py` | do people switch where the model would, and where it expects them to? |
| `run_*.sh` | one step of a test at the pin: CPU, low priority, agent cores, a memory cap, resumable |

The `run_*.sh` and the scripts record what ran on 2026-12-25 (their finals and pin are named in them); a new test is a new
pair of scripts on the same library. The three tests' rules, results and tables are in `designs/research_state/measurements/`
(`set_belief_2026-12-25`, `explosion_2026-12-25`, `switch_2026-12-25`); rows and forwards are in `~/gen3ai_archive/`.

- **Training.** A confirmed pattern of the model's gets a proposal page: the routes (more exposure through teams,
  practice from such starting positions, a missing input, a permanent exam), expected size, cost, risk. The exam comes
  first: a frozen class of banked positions scored as a rate against a reference on every new final. Its items are
  references to banked games re-encoded by each model's own reader, because stored rows do not survive an observation
  change. The owner's games seed patterns; they are never exam items or training rows. Practice from positions taken
  from public human games is human data in training and sits behind the switch of
  `designs/endstate/human_data_architecture.md`.

## 6. Limits

- **The sample.** One player, one model, few games. A pattern noticed here is a
  lead, and its counts in the owner's games never become "tested".
- **The advice is on screen** while the owner chooses. An owner's pattern is "the owner with the pick in
  view"; only guess-first games give a clean sample, and the sheet marks them.
- **Every review adds leads.** Most new patterns rest on one game. They stay
  `noticed`, later reviews are shown them by title only, and none is suggested for testing before a second game shows
  it; prune them (`state … dropped`) when they are not seen again.
- **The reviewer may tell stories.** The defences are structural: blind pass one, the hunt for counter-examples in
  pass two, counts by filter, exact numbers, no verdicts, and a register in which being wrong costs one event.
  They do not make a single review reliable.
- **The checker reads words, not meaning.** It cannot tell a true description from a false one built of true numbers.
- **Many patterns, one bank.** With a dozen patterns tested, expect a false positive; the three finals share their
  parents, their teams and the games they are read on, so agreeing on all three is weaker than three replications.
- **A public log shows what was carried out, not what was chosen**, and only what a player showed.

## 7. Cost, tests, what is not built

- Facts: under 1 s a game on one core, no model. Review: one sub-agent, 73 to 92 thousand tokens and 2.5 to 4.7
  minutes a game (the runbook's last section).
- **What the sheet does not hold**: types, items and abilities; why a move failed;
  a status cured on switching out; whether a Pokemon that fainted first had chosen a priority move. A reviewer may not
  state these as seen.
- Tests: `src/main/insights/insights_test.py`, on synthetic games: the sheet's content and that its numbers index is
  exactly what its text prints; every refusal of the checker; the closed pass one; the register's derived counts,
  retraction, merge, states and filter; the whole pipeline step by step through `pending`; the question file and an
  answer typed in the look-back; the text about one game; everything written private and nothing but the question file into the games' folder.
  The bank's pure files each have a `*_test.py` beside them; its scripts are checked by the checks they carry (§5).
- Not built, on purpose: a service, a database, a dashboard, automatic dispatch, a judge of its own, automatic merging
  or promotion, a query language over the bank, opponent profiles, tolerance on numbers, review of live games, a
  second reviewer voting on the same sheet, any path from the register to the trainer.
