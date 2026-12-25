# The Chrome add-on

A panel beside a gen 3 OU battle on Pokemon Showdown, for a person playing their own game: what each move does (damage,
the chance of a knock-out, who moves first), beside what our network expects the opponent to do, who is on their team,
what sets they run, and what it would play. It informs; you play every move. The laptop needs only Chrome: the network
runs on the box (this machine) or inside the add-on itself, and the damage numbers are always worked out in the add-on.

Everything the panel knows about the battle comes from the messages your own Showdown page received. The box only answers
questions: it never connects to Showdown.

## Install

**On the box:**

```bash
~/dev/gen3ai/scripts/assist.sh zip          # writes ~/.cache/gen3ai/chrome_addon/gen3ai-addon.zip
~/dev/gen3ai/scripts/assist.sh token        # prints the token: copy it
~/dev/gen3ai/scripts/assist.sh --lan        # leave this running; it prints the address
```

**On the Mac:**

1. Copy the zip over and open it: `scp goodlad@192.168.0.80:.cache/gen3ai/chrome_addon/gen3ai-addon.zip ~/Downloads/`,
   then double-click it. Keep the `gen3ai-addon` folder somewhere it will stay; Chrome loads it from there every time.
2. In Chrome open `chrome://extensions`, switch on **Developer mode** (top right), press **Load unpacked** and choose the
   `gen3ai-addon` folder.
3. The settings page opens. Enter the address the box printed (for example `http://192.168.0.80:9371`) and the token,
   then **Save and connect**. It says "Connected." If Chrome or macOS asks whether to allow devices on the local network, allow it.
4. Reload any Showdown tab that was already open, log in as usual, and start a gen 3 OU battle. The panel appears with it.

The box does the work. Under **Where the network runs** you can choose this browser instead: it downloads the model (17 MB)
once, and then battles work with the box switched off. Both give the same numbers.

To update: copy the new zip over the same folder and press the reload arrow on the add-on's card in `chrome://extensions`.

**Always on.** `scripts/workstation/gen3ai-assist.service` is a systemd user unit for the same service: it starts with the
machine, restarts after a crash, listens on 127.0.0.1 and the box's home-network address only, and needs the token as
before. Its header has the install steps. To turn it off, now and across reboots:
`systemctl --user disable --now gen3ai-assist.service` (back on: `systemctl --user enable --now gen3ai-assist.service`).
Nothing restarts it when the code changes; after an update wait for no open battle, then restart it:
`cd ~/dev/gen3ai && while scripts/assist.sh status; [ $? -eq 3 ]; do sleep 30; done; systemctl --user restart gen3ai-assist.service`
(`scripts/assist.sh status` prints `open battles: N`). Stop it before a demo: the demo uses the same port.

**The safer way to connect** keeps the service off the network: start it without `--lan`, run
`ssh -N -L 9371:127.0.0.1:9371 goodlad@192.168.0.80` on the Mac, and use the address `http://127.0.0.1:9371`. With `--lan` the
traffic, token included, crosses the home network unencrypted. Never forward the port to the internet.

## The demo

`scripts/assist_demo.sh` starts a private Showdown server, a page with three buttons, the add-on's service and the computer
opponents, plays a test game, and prints one address to open from the laptop (by the box's network address, or by its
name: `http://<hostname>.local:9722/`). **Watch**: the network plays a whole game (press Autoplay in the panel; the Watch
scene is the only place that button exists). **Play it**: a person plays our network with a ready-made team. **Guess**: guess-first mode
against an older network, with the score. No account and no team building. Ctrl-C stops everything it started. Stop
`scripts/assist.sh` (or the always-on service, below) first: the demo starts the same service.

The page is for people on the home network; do not forward its ports. Its pictures and scripts are the public Showdown
client's, kept on the box after the first time ([`demo.py`](demo.py)), so a game sends nothing to the public server.

**Simple view** (a switch at the bottom of the panel, on in the demo) shows three things in plain words: what we think
they'll do, what we'd do, and who's winning.

## What the panel says, and how far to trust it

Two kinds of number sit side by side. **Damage, knock-outs and speed are arithmetic**: exact for the sets they are worked
out for. **Everything else is the network's own output**: a belief, not a fact. White is what the opponent has shown;
purple is a guess or an assumption; green is what you set by hand. The figures below about the network come from close
relatives of this network, never from this exact file.

| Item | What it is | How good it is |
|---|---|---|
| **Damage** | Under each of your moves (in "Our pick"): the damage to their active Pokemon, as a share of its full HP, lowest to highest roll. Under each move they may use (in "What they will do this turn"): the damage to yours. The folded table below that is their moves into each Pokemon you could switch in, after Spikes. Open one of their other Pokemon in "Their sets" for your moves into it | The simulator's own damage code, held equal to Showdown's `getDamage` on every one of the 16 rolls (`e2e/calc_fuzz.mjs`) and to a whole hit played in its simulator (`e2e/hit_fuzz.mjs`): seeded random cases, no difference allowed. It is exact **for the set it is worked out for**. A move it cannot state exactly says "not calculated" and why (Counter, Mirror Coat, Bide, Magnitude, Present, Triple Kick, Beat Up) |
| **over N likely sets** | When a figure leans on what they have not shown (their spread, an item such as Choice Band, an ability) and Smogon's likely sets disagree, the line LEADS with the range over all of them (up to 12 spreads, the likely items and abilities), and "likeliest set" follows with the one default | So that one assumed set is never read as fact. Sets come from Smogon only, never from our own teams. On our own bots' games (163 recorded, their teams known) the hit was inside this range 98.5 % of the time for our moves (1,209 of 1,228 that could be placed) and 93.1 % for theirs (1,396 of 1,500); inside the single default set's range only 69 % and 65 %. Those are our pool's teams, not the ladder's |
| **Their Hidden Power** | Its type is never shown in gen 3. The line names the type that does the MOST to the target ("Grass 4×: 48–88%"), then the type the network finds likeliest, then the range over every type it gives 3 % or more (all sixteen when it says nothing) | In 1.2.0 a Hidden Power answered for the one believed type was shown as 6-7 % and took 76 % |
| **A move that can KO** | Any move of theirs that can knock out what you have in (on some likely set or type), and any Explosion or Self-Destruct Smogon lists for the species, is answered for and shown in the part that never scrolls, marked "can KO", even when the network does not expect it | |
| **KO, 2HKO** | The chance that one use, or two in a row, takes the HP the target has now. "KO" with no percent means every roll does | Counted over the rolls, **given that every use hits and none is a crit**, with nothing healed or chipped in between. A crit and the chance to hit are stated on their own lines, never folded in. For their Pokemon only a percent bar is shown: the chance is worked out for the highest HP that bar allows and says "at least" |
| **A Substitute** | A move aimed at a Pokemon behind a Substitute hits the Substitute: the line says whether it breaks ("breaks its Substitute", with a chance when that depends on the roll), how much of it is left, and what the move would do without it, labelled so. No KO or 2HKO is given as if it were not there: only "a second use then KOs", or the later hits of a multi-hit move. A status move is "stopped by its Substitute" | The reader says whether a Substitute is up. How much is left is worked out from each hit it took (the server never shows it), so after a hit it is a range |
| **Other states** | One line under the speed says what else stands in the way or stops a Pokemon moving this turn: a recharge turn, Destiny Bond, confusion, infatuation, sleep, freeze, paralysis, a two-turn move, Lock-On, Bide | `reader_wasm/src/states.rs` lists every temporary state the simulator holds and what the numbers do about it (in the numbers, said beside them, over before a choice is made, or nothing to do with a hit); a test fails when the simulator names one it does not |
| **Numbers** (in "Their sets") | The one set the "likeliest set" figures use: nature, EVs, item, ability, each marked shown / assumed / set by you | The default spread is the usual one that best fits what the network believes about that Pokemon (Smogon's usage, times the network's probability for the nature, times the fit to its five believed stats; the network says nothing about HP). IVs are taken as 31; Return and Frustration at full power; a Hidden Power at power 70 |
| **Who moves first** | Your Speed against theirs, with stat stages and paralysis counted | A plain answer only when every likely spread agrees; otherwise the share of the usual spreads that outspeed you. Quick Claw and priority moves are named beside it, never folded in |
| **Last turn** | Two lines above "Our pick": what they did against what the network expected, and what you chose against our pick | It states what happened. It does not say which choice was better. A choice the add-on did not see sent (the timer's) is read from the battle and says so; when the battle does not show it either, "your choice was not seen" |
| **What they will do this turn** | One probability for each move and switch it can name, summing to 100 %, before either side moves. It predicts their choice, so a move that then fails (asleep, flinched) still counts. Nothing is shown when you are replacing a fainted Pokemon: they have no choice then | Against people rated 1500+, the first choice was right 34 % of the time (39 % against copies of itself). It is weakest on switches. Treat it as "worth considering", not "will happen" |
| **Their team** | The Pokemon seen, and the network's guess at the unseen ones as a ranking in two words ("likely": it gives them half or more; "possible": 15 % or more), never as a percentage | Good when their team resembles our training teams (hits 0.71 to 0.76). On other teams it is no better than usage statistics (0.15 to 0.37) **and far too sure of itself**: it said 99 % and was wrong often enough that the number is no longer printed. No calibration measured on unfamiliar teams exists to correct it with |
| **Moves** | For each Pokemon seen, the chance each unseen move is in its set | 0.63 to 0.70 of the guesses right on familiar teams, 0.43 to 0.55 on others |
| **Item, nature, Speed** | The item and nature it finds likely, and the Speed stat it assumes, beside the lowest and highest possible | Items lean on what the species usually holds. The Speed figure is one number for a spread it cannot see |
| **Our pick** | Its probability for each of your legal actions | It won 52 % against Metamon's strongest public bot on unfamiliar teams (three sister files together). A 99 % pick means "I always do this", not "this is 99 % likely to win" |
| **We win** | Its estimate of the chance of winning from here | Ranks positions fairly well (AUC about 0.66 on level positions). It is trained on games against itself, not on people, and rates an unfamiliar team of yours about as highly as a familiar one while winning less with it |

**Our pick and what they will do this turn stay on screen**, with the current matchup's damage, KO chance and speed, whatever
is open or scrolled below them: that part of the panel does not scroll and sizes itself to the window (fewer rows and one
line each on a short window or at 125 % or 150 % zoom; "show more" opens the rest). Their team and their sets scroll below.

The damage numbers need the add-on's full zip (`python -m main.assist.build_browser` before `scripts/assist.sh zip`); they
work the same whether the network runs on the box or in the browser. If the calculation ever fails on a battle, the
numbers stop for that battle and say why; the network's advice goes on.

**You versus the model.** Tick **Guess first** and the prediction and the pick stay hidden until you say what you expect. The
buttons are their shown moves, the species' usual moves (Smogon usage, not the network), and the Pokemon seen. Both of you
are scored on the same buttons against what they then chose; turns where they had no choice are not counted. The record
stays in your browser; the settings page exports it as JSON.

**"No advice in this battle"** appears when the add-on cannot be sure it read the battle as a live player would: it was not
running when the battle started, it never saw your team being sent, or more than one turn passed during a reload. A
reload on your own turn is fine. If the reader ever meets a line it does not know, all advice stops until the cause is
fixed (`python -m main.live.halt status` on the box; in the browser, until the add-on is updated): better silent than wrong.

## Models

The settings page lists what the box publishes, and what this browser holds: **Download** and **Delete** are beside each.
A download is kept only if its hash is the one the box announced, and is checked again when it is used. **Best available** follows the `best` entry of
[`catalogue.json`](catalogue.json), which is set by hand; the add-on checks for a change at start, every 10 minutes and on the button. No
training run ever adds itself. Today "best" is X74's round-4 final, the *nominated* candidate: it is not an adopted baseline.

## Saved games

Every battle you play yourself is saved to your box, turn by turn, so that a game can be studied afterwards: the battle's
messages exactly as the page received them, each request, every choice your client sent (also the ones you took back,
changed, or had refused), what the network answered at each decision (its input row and every output array, the model's
id and sha256), what the panel was drawn from, and whether our pick was on screen and for how long before you chose.

| | |
|---|---|
| **Where** | On the box only: `~/.cache/gen3ai/chrome_addon/owner_games/<game id>.jsonl` while the battle runs, `.jsonl.gz` once it is over. Folder 700, files 600; outside this repo, outside `models/`, outside everything the prober serves (a test holds all three) |
| **Never written** | The other player's name (it becomes `Opponent`), the nicknames they typed (each becomes its species), their avatar, chat, joins and leaves, timer talk, room HTML, private messages, and the room's id. The browser replaces them before it stores anything; the box checks again and refuses a piece that still holds one, writing nothing of it. Kept lines are an allowlist (`saved_games.KEEP`): a line of a kind nobody classified is dropped with a marker, never kept by default |
| **Which battles** | Only ones you hold a seat in, on the public site or the demo (`head.where` says which). A battle you watch is never saved, nor the demo's Watch scene (those choices are not yours) |
| **The switch** | Settings, "Save my games to my box": on by default, and active only when a box address and token are set. The panel's foot says quietly "saving". Off stops recording at once |
| **Browser first** | Each event is stored in the add-on's own store the moment it happens; at every turn the piece is closed, hashed and sent. A piece leaves the browser only when the box answers with the same sha256. With the box away, pieces wait (64 MB at most; then recording pauses and the panel says so; nothing held is dropped) |
| **A save that fails** | Never delays or stops advice: the battle does not wait for it, and no error of it reaches the battle |
| **Delete** | One game: delete its file. All: empty the folder. The pieces still waiting in a browser: the settings page's button. Nothing else holds a copy |
| **Find a game** | `python -m main.assist game battle-gen3ou-12345` prints its file (the room id is never stored: the file's name starts with a hash of it keyed by the box's token). `--turn 12` prints that turn in words (`saved_games.describe_turn`), `--turn -1` every turn |

**On the box.** The service saves at `/v1/save`. A second, tiny process does nothing else, so games are kept while the main
service is down or being updated: `python -m main.assist save --port 9372 --lan` (no model, no reader; the same token; 127.0.0.1
and the home address only; every other route answers 404). The add-on tries port 9372 on the box's host first, then the box's own
address. `--save-cap-gb` bounds the folder (default 5); a full folder refuses and the panel says so.

**The format** (`gen3ai-owner-game`, version 1; `saved_games.read_game` verifies and reads it). JSON Lines. A line is a piece
header (`piece`, `turn`, `events`, `bytes`, `sha256`, `prev`: the hash of the piece before) followed by that piece's events, one
a line, numbered by `seq` from 0 over the whole game:

| `k` | What |
|---|---|
| `head` | our seat and name, where, rated, the packed team as the client sent it (or `null`: never a guess), the model (id, sha256), the versions (add-on, format, reader and calculation build, sets, the box's reader), the settings. Again after a reload (`rejoin`) |
| `in` | one server message: `lines` (the kept lines in order, the bare divider line included), `n` (how many it had), `dropped` (`{at, kind}` for each line not kept, so the grouping can be rebuilt), `t`, `conn` |
| `out` | one thing the client sent: `text` exactly (`/choose move 2\|38`, `/undo`), `rqid` |
| `advice` | the add-on's answer for a request: `frame` (the reader's row as its exact little-endian bytes in base64, mask, `tokens`), `out` (every array the network returned: `{dtype, n, b64}`), `probs`, `win`, `pick`, the model; or why there is none |
| `shown` | what the panel was drawn from (picks, expected moves, damage lines with the sets they assume, warnings), each time it changed |
| `screen` | whether our pick could be seen (panel open, tab in front, guess-first not hiding it); `outline` is reserved for marks on the client's own buttons |
| `decision` | a summary, derivable from the events before it: `choices` (each `stood`, `changed`, `cancelled` or `refused`), `seen` (a choice of the client's stood), `final` (its token), `pick`, `agreed`, how long the pick had been visible. `final` and every `token` are the reader's own tokens, the strings of `advice.frame.tokens` (`move thunderbolt`, `switch Flygon`). When no choice was seen (the timer chose, the page was not listening) `final` is `null` and `agreed` is `null`, never agreement; what the battle's own lines then show our side doing is `inferred`, marked as that |
| `end`, `gap` | the result; a stretch that was not recorded and why |
| `mark`, `note` | reserved: your own tap on a decision, your own typed reason. They may follow `end` |

## The add-on never plays for you

In a battle of your own there is no Autoplay: no button, no setting, and no way for the add-on to send a move. The page
hook that could write to the socket (`extension/hook.js`) does so only on the demo's own page while that page is in its
**Watch** scene, and only a choice in a battle room; on every other page it refuses whatever it is told
(`js_tests/hook.test.mjs` plays each case). It never starts, searches for or accepts a game and never chats, anywhere.

On the demo's Watch scene the network plays a whole game against a computer opponent on this box's private server: it
lets the picture catch up, waits a moment (the settings page sets how long; 0 plays at full speed) and plays its first
pick until you press **Stop autoplay**.

## Showdown's rules

From [Initial policy on bots](https://www.smogon.com/forums/threads/initial-policy-on-bots.3789528/), a Smogon announcement of
2026-10-09 with staff updates to 2026-10-20, re-read with both rules pages on 2026-12-25: the thread is closed with the same
four posts, registration is still mandatory, and none of the pages mentions a bot ladder or private games. The panel shows
the parts about advice once, the first time it opens on the public site; the decision is yours.

- **Bots:** "we're creating a registry for people to register their bots, and this is mandatory. Running a bot without this
  is a bannable offense". The add-on is not one: it never sends a move on the public server. Registration, from the update
  of 2026-10-13: "typing `/ht` in chat on PS and selecting `Something else > I want to register my bot`". From the update of
  2026-10-20: "I added a toggle to opt in to playing bots" and "battles against bots will not affect the ratings of humans".
- **Advice in a tournament:** "using AI tools to assist during tournaments is ghosting, and would result in an immediate
  ban".
- **Advice on the ladder** is not named. The post says "We don't think bot assisted play being the default online is a good
  outcome", and names "suspect reqs, usage stats, general laddering" as "the parts of the PS / Smogon ecosystem which by
  definition have to be human based". We read that as unwelcome; no rule we found forbids it by name.
- Showdown's own [rules page](https://pokemonshowdown.com/rules) says "No cheating" and does not mention bots or outside help.
- **What the server's code does** (Showdown master `54ec6f08`, 2026-12-24; the public site's deployed commit is not visible).
  There is no separate bot ladder: a registered bot searches the format's own ladder and is paired only with players who
  opted in. `server/ladders.ts:412-414` refuses a match that holds a bot and a non-bot player who has not opted in; `:99`
  bars a bot from a suspect test's queue; `/allowbots` and `/blockbots` are the toggle (`server/chat-commands/core.ts:587-601`,
  off by default, `server/users.ts:479`); an account is a bot when the login server says so (`server/users.ts:843-847`).
  PR #12398, an opt-OUT setting, was closed unmerged on 2026-10-18; the opt-in landed on 2026-10-20 (`de1cf598c`).

## For developers

One battle's logic lives once, in the extension (`session.js`: the framing of `src/main/live/client.py`, plus reloads). It talks
to a backend that supplies a reader (`openReader`) and a network (`infer`). `decode.js` turns the arrays of [`readout.py`](readout.py) into words with
`tables.json`, which `python -m main.assist.tables --write` generates. `core.js` runs in one offscreen page that outlives every tab.
The service's rules (token, origin, no path from a request) are the docstring of [`service.py`](service.py).

**The in-browser backend** is the same Rust reader compiled to WebAssembly (`reader_wasm/`, `reader.js`) and the same readout
exported to ONNX (`export_onnx.py`, `network.js`). Chrome forbids an add-on to download code, so the code travels in the zip and
only networks are downloaded. To build it, once per change of the reader, the calculation or the data:

```bash
rustup target add wasm32-wasip1                       # once
python -m main.assist.build_browser                   # reader + calculation, data, Smogon's sets, onnxruntime-web -> ~/.cache/gen3ai/chrome_addon/vendor
scripts/assist.sh zip                                 # the zip now holds them
```

`$GEN3AI_ASSIST_CACHE` moves both outputs (a build beside a running demo, a test's own copy); `--ort-from DIR` takes
onnxruntime-web from an earlier build's `vendor/ort` instead of npm.

**The damage numbers** (`reader_wasm/src/`): `calc.rs` decides what goes into the simulator's own `pokesim::damage::calc_damage`
(which item, ability, weather, screen and base power apply), following the simulator's `run_move` rule for rule, and holds the
KO arithmetic; `states.rs` classifies every temporary state the simulator holds; `board.rs` reads the position from the reader's
own `BoardReading` (no second tracker; the one thing it adds is how much of a Substitute is left) and answers for the sets
`extension/calc.js` assumes (`vendor/sets.json`, from `tables.build_sets`: Smogon's usage through the data facade);
`extension/numbers.js` words them and `panel.js` draws them. The calculation reads the battle in a reader instance of its own,
so a failure there cannot stop or halt the advice. Its proofs, all run by `extension_test.py` (the slow ones need the wasm target):

- `e2e/calc_fuzz.mjs`: the exported calculation against `deps/pokemon-showdown`'s `getDamage`, exactly: 16 rolls with the crit off
  and on, fixed amounts, "no damage" verdicts, the chance to hit, the speed. Its header says how to run it by hand.
- `e2e/hit_fuzz.mjs`: what `getDamage` cannot see. The move is USED in Showdown's simulator with every die named (the roll, the
  crit, the hit count), and the calculation must say where the target ends, its HP and what is left of its Substitute, to the
  point; a status move, whether a Substitute stops it. (`e2e/fuzz_cases.mjs` holds what the two share.)
- `js_tests/hits.mjs`: a recorded battle read line by line; with the opponent's true set entered, every hit that followed must be
  one of the rolls shown (`testdata/battle_opponent.txt` is that battle's other team). `e2e/scorecard.mjs` does the same over a
  folder of recorded battles, and counts how often a hit is inside, above or below the default set's range and the range over sets.
- `js_tests/save.mjs`, `js_tests/save.test.mjs`, `saved_games_test.py`: the saved games. One battle played in the simulator
  under three namings of the other player (a species' name that is part of our own, a move's name, regex characters, marked
  strings) must store the same bytes whoever they were, hold no marked string or room id in the browser's store or on the box,
  and read to the same frames as the lines it came from; the box refuses each kind of line that names them; a failed save
  never reaches a battle; the update helper (`background.js`: one outside sender, one question, two values) is told nothing else.
- `js_tests/session.test.mjs` holds every way a client words a choice (the newer client takes one back with `/undo |<request id>`),
  a choice sent before its request's frame is here (it is kept and named when the frame comes), and a choice read from the battle.
- `js_tests/cases.mjs` over `testdata/cases/`: every defect a real game showed, as a short battle recorded from the simulator
  (`e2e/make_case.mjs` from the scripts in `e2e/cases/`) with what the panel must say where it went wrong. A new defect gets a new case.
- `js_tests/numbers.test.mjs`, `js_tests/panel.test.mjs`, `js_tests/hook.test.mjs`: the words, the assumed sets, what the part of the
  panel that never scrolls holds, and that no page but the Watch scene can send.

A new catalogue model needs an export, which publishes only when its gate passes (the module's docstring has the bars):
`python -m main.assist.export_onnx --model ID --rows DIR`, `DIR` holding the rows of real decisions. The export tools
are not in the shared environment; put them in a directory of their own:
`pip install --target ~/.cache/gen3ai/chrome_addon/pylib --no-deps onnxruntime==1.23.2 onnxscript==0.5.6 onnx-ir==0.1.12 flatbuffers onnx==1.21.0`.
`e2e/wasm_parity.mjs` compares the WebAssembly reader with recorded live battles.

The browser runs need Playwright in a directory of its own (never the repo or the shared environment) and a local
Showdown server. `e2e/bench.mjs` loads the add-on as packed (the unzipped zip) and plays whole battles by hand, as a person
would, against our own scripted opponent, counting every choice on the socket against its own, and checks at every decision
that our pick and their expected action are on screen without scrolling (late in a game also on a short window and at the
sizes a 125 % and a 150 % zoom give the page). It leaves screenshots; look at them. `e2e/demo.mjs` plays the
demo page's three scenes (Autoplay must be there in Watch and nowhere else); `e2e/proof.mjs` holds the hand-clicked scenarios
(a reload mid-battle, guess-first, the halt, a new best model); `e2e/live_parity.py` and `e2e/parity.mjs` compare rows with
`main.live.client`'s.
