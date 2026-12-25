# The Chrome add-on

A panel beside a gen 3 OU battle on Pokemon Showdown: what our network expects the opponent to do this turn, who is on
their team, what sets they run, and what it would play. The laptop needs only Chrome: the network runs on the box (this
machine) or inside the add-on itself.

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

**The safer way to connect** keeps the service off the network: start it without `--lan`, run
`ssh -N -L 9371:127.0.0.1:9371 goodlad@192.168.0.80` on the Mac, and use the address `http://127.0.0.1:9371`. With `--lan` the
traffic, token included, crosses the home network unencrypted. Never forward the port to the internet.

## The demo

`scripts/assist_demo.sh` starts a private Showdown server, a page with three buttons, the add-on's service and the computer
opponents, plays a test game, and prints one address to open from the laptop. **Watch**: the network plays a whole game
(press Autoplay in the panel). **Play it**: a person plays our network with a ready-made team. **Guess**: guess-first mode
against an older network, with the score. No account and no team building. Ctrl-C stops everything it started. Stop
`scripts/assist.sh` first: the demo starts the same service.

The page is for people on the home network; do not forward its ports. Its pictures and scripts are the public Showdown
client's, kept on the box after the first time ([`demo.py`](demo.py)), so a game sends nothing to the public server.

**Simple view** (a switch at the bottom of the panel, on in the demo) shows three things in plain words: what we think
they'll do, what we'd do, and who's winning.

## What the panel says, and how far to trust it

Every number is the network's own output: a belief, not a fact. White is what the opponent has shown; purple is a guess. The figures below come
from close relatives of this network, never from this exact file.

| Item | What it is | How good it is |
|---|---|---|
| **What they will do this turn** | One probability for each move and switch it can name, summing to 100 %, before either side moves. It predicts their choice, so a move that then fails (asleep, flinched) still counts. Nothing is shown when you are replacing a fainted Pokemon: they have no choice then | Against people rated 1500+, the first choice was right 34 % of the time (39 % against copies of itself). It is weakest on switches. Treat it as "worth considering", not "will happen" |
| **Their team** | For each species, the chance it is one of the Pokemon not yet seen. The chances add up to the number unseen | Good when their team resembles our training teams (hits 0.71 to 0.76). On other teams it is no better than usage statistics (0.15 to 0.37) **and far too sure of itself**: a 90 % here can be wrong |
| **Moves** | For each Pokemon seen, the chance each unseen move is in its set | 0.63 to 0.70 of the guesses right on familiar teams, 0.43 to 0.55 on others |
| **Item, nature, Speed** | The item and nature it finds likely, and the Speed stat it assumes, beside the lowest and highest possible | Items lean on what the species usually holds. The Speed figure is one number for a spread it cannot see |
| **Our pick** | Its probability for each of your legal actions. Autoplay plays the first | It won 52 % against Metamon's strongest public bot on unfamiliar teams (three sister files together). A 99 % pick means "I always do this", not "this is 99 % likely to win" |
| **We win** | Its estimate of the chance of winning from here | Ranks positions fairly well (AUC about 0.66 on level positions). It is trained on games against itself, not on people, and rates an unfamiliar team of yours about as highly as a familiar one while winning less with it |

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

## Autoplay

Off on every page load. It lets the picture catch up, waits a moment (the settings page sets how long; 0 plays at full
speed) and plays the first pick until you press **Stop autoplay**, and stops by itself when it cannot
advise. It never starts, searches for or accepts a game and never chats. On a local server, or the demo's, it plays any game. On the public
server it is refused for every game, rated or not, unless `main.ladder_guard` passes (a drift scan from the last two days, no
halt, one battle at a time) and the owner's approval file names the account as a registered bot
([`autoplay.py`](autoplay.py)).

## Showdown's rules

From [Initial policy on bots](https://www.smogon.com/forums/threads/initial-policy-on-bots.3789528/), a Smogon announcement of
2026-10-09 with staff updates to 2026-10-20, re-read with both rules pages on 2026-12-25: the thread is closed with the same
four posts, registration is still mandatory, and none of the pages mentions a bot ladder or private games. The panel shows
the parts about advice once, the first time it opens on the public site; the decision is yours.

- **Bots:** "we're creating a registry for people to register their bots, and this is mandatory. Running a bot without this
  is a bannable offense". Autoplay makes the account a bot. Registration, from the update of 2026-10-13: "typing `/ht` in chat
  on PS and selecting `Something else > I want to register my bot`". From the update of 2026-10-20: "I added a toggle to
  opt in to playing bots" and "battles against bots will not affect the ratings of humans".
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
only networks are downloaded. To build it, once per change of the reader or the data:

```bash
rustup target add wasm32-wasip1                       # once
python -m main.assist.build_browser                   # reader, data, onnxruntime-web -> ~/.cache/gen3ai/chrome_addon/vendor
scripts/assist.sh zip                                 # the zip now holds them
```

A new catalogue model needs an export, which publishes only when its gate passes (the module's docstring has the bars):
`python -m main.assist.export_onnx --model ID --rows DIR`, `DIR` holding the rows of real decisions. The export tools
are not in the shared environment; put them in a directory of their own:
`pip install --target ~/.cache/gen3ai/chrome_addon/pylib --no-deps onnxruntime==1.23.2 onnxscript==0.5.6 onnx-ir==0.1.12 flatbuffers onnx==1.21.0`.
`e2e/wasm_parity.mjs` compares the WebAssembly reader with recorded live battles.

The browser proof needs Playwright in a directory of its own (never the repo or the shared environment) and a local
Showdown server: `e2e/proof.mjs` plays, `e2e/live_parity.py` and `e2e/parity.mjs` compare rows with `main.live.client`'s.
