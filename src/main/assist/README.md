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

**On the Mac** (`192.168.1.50` stands for the box's address, which `scripts/assist.sh --lan` prints):

1. Copy the zip over and open it: `scp goodlad@192.168.1.50:.cache/gen3ai/chrome_addon/gen3ai-addon.zip ~/Downloads/`,
   then double-click it. Keep the `gen3ai-addon` folder somewhere it will stay; Chrome loads it from there every time.
2. In Chrome open `chrome://extensions`, switch on **Developer mode** (top right), press **Load unpacked** and choose the
   `gen3ai-addon` folder.
3. The settings page opens. Enter the address the box printed (for example `http://192.168.1.50:9371`) and the token,
   then **Save and connect**. It says "Connected." If Chrome or macOS asks whether to allow devices on the local network, allow it.
4. Reload any Showdown tab that was already open. A small panel at the top right of Showdown's home screen says "Ready"
   (or what is wrong and what to do). Log in as usual and start a gen 3 OU battle: the panel becomes the battle's.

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
`ssh -N -L 9371:127.0.0.1:9371 goodlad@192.168.1.50` on the Mac, and use the address `http://127.0.0.1:9371`. With `--lan` the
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
| **Damage** | Under each of your moves (in "Our pick"): the damage to their active Pokemon, as a share of its full HP, lowest to highest roll. Under each move they may use (in "What they will do this turn"): the damage to yours. The table at the top of the reference is their moves into each Pokemon you could switch in, after Spikes (folded in one column). Open one of their other Pokemon in "Their sets" for your moves into it | The simulator's own damage code, held equal to Showdown's `getDamage` on every one of the 16 rolls (`e2e/calc_fuzz.mjs`) and to a whole hit played in its simulator (`e2e/hit_fuzz.mjs`): seeded random cases, no difference allowed. It is exact **for the set it is worked out for**. A move it cannot state exactly says "not calculated" and why (Counter, Mirror Coat, Bide, Magnitude, Present, Triple Kick, Beat Up) |
| **over N likely sets** | When a figure leans on what they have not shown (their spread, an item such as Choice Band, an ability) and Smogon's likely sets disagree, the line LEADS with the range over all of them (up to 12 spreads, the likely items and abilities), and "likeliest" follows with the one default | So that one assumed set is never read as fact. Sets come from Smogon only, never from our own teams. On our own bots' games (163 recorded, their teams known) the hit was inside this range 98.5 % of the time for our moves (1,209 of 1,228 that could be placed) and 93.1 % for theirs (1,396 of 1,500); inside the single default set's range only 69 % and 65 %. Those are our pool's teams, not the ladder's |
| **Their Hidden Power** | Its type is never shown in gen 3. The line names the type that does the MOST to the target ("Grass 4×: 48–88%"), then the type the network finds likeliest, then the range over every type it gives 3 % or more (all sixteen when it says nothing) | In 1.2.0 a Hidden Power answered for the one believed type was shown as 6-7 % and took 76 % |
| **A move that can KO** | Any move of theirs that can knock out what you have in (on some likely set or type), and any Explosion or Self-Destruct Smogon lists for the species, is answered for and shown in the part that never scrolls, marked "can KO", even when the network does not expect it | |
| **KO, 2HKO** | The chance that one use, or two in a row, takes the HP the target has now. "KO" with no percent means every roll does | Counted over the rolls, **given that every use hits and none is a crit**, with nothing healed or chipped in between. A crit (in the tooltip) and the chance to hit are stated on their own, never folded in. For their Pokemon only a percent bar is shown: the chance is worked out for the highest HP that bar allows and says "at least" |
| **A Substitute** | A move aimed at a Pokemon behind a Substitute hits the Substitute: the line says whether it breaks ("breaks its Substitute", with a chance when that depends on the roll), how much of it is left, and what the move would do without it, labelled so. No KO or 2HKO is given as if it were not there: only "a second use then KOs", or the later hits of a multi-hit move. A status move is "stopped by its Substitute" | The reader says whether a Substitute is up. How much is left is worked out from each hit it took (the server never shows it), so after a hit it is a range |
| **Other states** | One line under the speed says what else stands in the way or stops a Pokemon moving this turn: a recharge turn, Destiny Bond, confusion, infatuation, sleep, freeze, paralysis, a two-turn move, Lock-On, Bide | `reader_wasm/src/states.rs` lists every temporary state the simulator holds and what the numbers do about it (in the numbers, said beside them, over before a choice is made, or nothing to do with a hit); a test fails when the simulator names one it does not |
| **A switch that may be refused** | When their active Pokemon's ability may hold yours in (Magnet Pull: a Steel type, flying or not; Arena Trap: anything on the ground, a Ghost included; Shadow Tag: everything), each switch among our picks is marked "likely trapped: Magnet Pull (>99% of Magneton)" and listed below the options that can happen. Once it is certain (their ability was shown, a switch was refused, or a move holds you in) the switches are taken out and one line says what share the network gave them. The same for their switches when yours holds them in | Who is held in is the simulator's rule, checked against its own `is_trapped` for every kind of Pokemon. The share is Smogon's usage of the ability, taken as it is: a gen 3 Magneton can have Sturdy, so an unseen Magnet Pull is never "certain". **The network's percentages are never changed or rescaled**: a marked row shows the figure the network gave it |
| **Protect, Detect, Endure** | The chance it works this turn, on both sides, whenever that is not certain: each success in a row halves it (1, 1/2, 1/4, never under 1/8), the three moves share the count, and any turn without a success starts it again. A KO figure against a Pokemon that has shown Endure, or probably has it (the network gives it a half or more), says that Endure would leave it at 1 HP, with those odds | The simulator's own rule (`run_protect`). The count is the reader's; a Protect that fails by moving last is not predicted |
| **A pick that does nothing** | A pick that cannot work on their active Pokemon says so and why: "fails on Machamp (already badly poisoned); burns Nidoking if they switch to it (93%)". Covered: a status already there, a type or an ability that stops it, Safeguard, Mist, a Substitute, Sleep Clause (a Pokemon asleep by its own Rest does not count, nor one whose Natural Cure wakes it as it leaves), and a damaging move the target is immune to. The 93% is the network's chance of that switch. When the network expects a switch at all (a half or more), every pick says what it does to the Pokemon expected in | For the moves that give a status, confusion, Leech Seed, Attract, Yawn, a stat drop, Roar and Whirlwind, Taunt and Torment, each verdict is held equal to the move USED in Showdown's simulator (`e2e/hit_fuzz.mjs`). Other moves that do no damage get no verdict. When the reason rests on an ability that is only assumed, it says on how many of the likely sets it fails. A damaging move's chance to freeze under Freeze Clause is a note beside it |
| **A status they can cure** | Under a move of yours that gives a status (Toxic, Will-O-Wisp, Thunder Wave, a sleep move), when their active Pokemon can lift it again: "they have shown Refresh and can cure it", "they have shown Rest and can sleep it off", "Natural Cure: cured when it switches out" (the ability was shown, or is the only one its species can have). When it has not shown the move or the ability but may have it (20 % or more), "may have Refresh (23%)" is the network's own belief in the move, and "may have Natural Cure (61% of Blissey)" is Smogon's share of the ability, named as that; neither figure is changed. One line, what is certain before what is likely. Nothing is said under a move that fails on them anyway, nor of a sleep move against Rest | Which status each lifts is the simulator's rule, held equal to a turn played in it for every status: Refresh lifts paralysis, a burn and both poisonings, never sleep or a freeze; Rest replaces the same four by its own sleep (not for a holder of Insomnia or Vital Spirit); Natural Cure lifts all six as the Pokemon leaves. Not covered: Heal Bell and Aromatherapy, Shed Skin, a berry, their Pokemon on the bench |
| **A move that cannot be chosen** | A move a Taunt stops (two turns in gen 3: every move that does no damage), the move a Disable is on, every move but the one an Encore holds, the move used last under Torment, a move the other side's Imprison shares, every move but the one a Choice Band locked: marked "cannot be used: Taunt" on their expected moves (below the ones they can use, with the network's own figure) and on yours, with one line saying which state it is and, for Taunt, that it ends after this turn. A Choice Band they have NOT shown is an "if", never a fact: "locked out if it holds a Choice Band (96% do)", by Smogon's share of the item, and such a move stays where the network ranked it. Nothing of theirs is moved on a guess: only what is certain stands below the rest | The simulator's `move_usable`. Yours come from the request itself; theirs from what the battle showed (the reading does not keep which move a Disable or an Encore is on: that is followed line by line) |
| **Numbers** (in "Their sets") | The one set the "likeliest set" figures use: nature, EVs, item, ability, each marked shown / assumed / set by you | The default spread is the usual one that best fits what the network believes about that Pokemon (Smogon's usage, times the network's probability for the nature, times the fit to its five believed stats; the network says nothing about HP). IVs are taken as 31; Return and Frustration at full power; a Hidden Power at power 70 |
| **Who moves first** | Your Speed against theirs, with stat stages and paralysis counted | A plain answer only when every likely spread agrees; otherwise the share of the usual spreads that outspeed you. Quick Claw and priority moves are named beside it, never folded in |
| **Last turn** | Two lines above "Our pick": what they did against what the network expected, and what you chose against our pick. Each percentage stands beside the action it is the chance of: "They used Surf (31%) · expected Protect (44%)" | It states what happened. It does not say which choice was better. A choice the add-on did not see sent (the timer's) is read from the battle and says so; when the battle does not show it either, "your choice was not seen"; one the server turned down reads "The server refused switch to X" |
| **What they will do this turn** | One probability for each move and switch it can name, summing to 100 %, before either side moves. It predicts their choice, so a move that then fails (asleep, flinched) still counts. Nothing is shown when you are replacing a fainted Pokemon: they have no choice then | Against people rated 1500+, the first choice was right 34 % of the time (39 % against copies of itself). It is weakest on switches. Treat it as "worth considering", not "will happen". **Against people it is surer than it is right:** when it gave one named switch 90 % or more, the person made it 22 times of 31; a named move at 90 to 95 %, 77 % of 218; against its own past versions the same calls held 9 in 10 or better. So in a game on the public site a call that sure carries a plain note ("against people, calls this sure came true about 7 in 10"), and so does a pick that rests on one; the percentage itself is never rescaled |
| **Their team** | The Pokemon seen, and the network's guess at the unseen ones as a ranking in two words ("likely": it gives them half or more; "possible": 15 % or more), never as a percentage | Good when their team resembles our training teams (hits 0.71 to 0.76). On other teams it is no better than usage statistics (0.15 to 0.37) **and far too sure of itself**: it said 99 % and was wrong often enough that the number is no longer printed. No calibration measured on unfamiliar teams exists to correct it with |
| **Moves** | For each Pokemon seen, the chance each unseen move is in its set | 0.63 to 0.70 of the guesses right on familiar teams, 0.43 to 0.55 on others |
| **Item, nature, Speed** | The item and nature it finds likely, and the Speed stat it assumes, beside the lowest and highest possible | Items lean on what the species usually holds. The Speed figure is one number for a spread it cannot see |
| **Our pick** | Its probability for each of your legal actions | It won 52 % against Metamon's strongest public bot on unfamiliar teams (three sister files together). A 99 % pick means "I always do this", not "this is 99 % likely to win" |
| **We win** | Its estimate of the chance of winning from here | Ranks positions fairly well (AUC about 0.66 on level positions). It is trained on games against itself, not on people, and rates an unfamiliar team of yours about as highly as a familiar one while winning less with it |

**Everything at once, beside the battle.** The panel stands right of the battle and never on it or on its move and switch
buttons (it measures both on the page); it may cover the battle log. Where 700 px are free there it has **two columns**: at
the left this turn's decision (the last-turn lines, our pick with damage and speed, what they will do), at the right the
reference (their moves into your switch-ins, their team, their sets, you versus the model), each scrolling by itself. In a
narrower window it is one column, the decision above the reference, down to 280 px wide; with less room than that it starts
as its title bar alone, and a click opens it (it then covers part of the battle: your choice). Beside Showdex's open panel
it keeps 8 px away from that too, in the wider free stretch. With a side room open beside the battle (the Lobby), the
panel starts at the battle log's right edge, over the side room, and leaves the log free: in two columns when they fit
there, else in one column there (widen it by hand if you like); it stands over the log only when not even a narrow column
fits over the side room. (Showdown's own way to give the battle the whole window is its Layout option "Single
panel", or closing the Lobby's tab; the add-on does not change Showdown's own columns.)

**Your own place and size.** Drag the title bar to move the panel, and its sides, its bottom or a lower corner to resize
it (never narrower than 330 px; one column under 640 px, two from there; the decision is always complete, and wins over a
height it does not fit). Dragged near the battle log's column, the column lights up: let go and the panel takes it. Let go
over the battle's move or switch buttons, the panel moves to the nearest place that leaves them free, narrowed to fit
(onto the log's column, when you let go over the battle's room); the same happens when the page changes under a place
you chose. Put it over the buttons a second time in a row and it stays: that is your choice. Place and size are kept for
the next game and the next page load; a double click on the title bar puts both back. A place you chose is limited by
the width the panel is really drawn with, so a one-column panel (a finished game, the simple view, the bar) can stand at
the window's right edge. While you drag, nothing under the
pointer can be clicked.

**Our pick and what they will do this turn stay on screen**, with the current matchup's damage, KO chance and speed, whatever
is open or scrolled in the reference: the decision does not scroll and sizes itself to the window (fewer rows and one
line each on a short window or at 125 % or 150 % zoom; "show more" opens the rest; in the shortest window of all, our first pick
and their first expected action with one line each, cut at the edge, the whole of it a hover away). The grey words after
a figure are short (the likeliest set's figure, the chance to hit); a crit, that set's own KO chance and the notes are in
the line's tooltip, which holds every figure.

The damage numbers need the add-on's full zip (`python -m main.assist.build_browser` before `scripts/assist.sh zip`); they
work the same whether the network runs on the box or in the browser. If the calculation ever fails on a battle, the
numbers stop for that battle and say why; the network's advice goes on.

**Our pick on Showdown's own buttons.** The button of our first pick has a ring round it, and the top three picks, moves
and switches together, carry a small rank above their button: "1 (88%)". The percentage is how often the network would
play that, a preference, not a chance of winning; nothing under 1 % gets a rank. They are the rows of "Our pick" in the
panel, not a second calculation. Ring and rank are **dashed** when the pick may well not work: it does nothing to their
active Pokemon and is for a switch, it will probably fail, or the switch is probably trapped; the panel says which.
Nothing is on the buttons while a turn is being read, before your guess in Guess first, once you have chosen, after a
choice the server refused (until there is new advice), or when there is no advice. They take no click and cover no text
of Showdown's. So that the ring has air, the same setting puts a little room between Showdown's buttons: 10 px between
the move buttons, 8 px between the switch buttons (each a few pixels narrower: every button keeps its place, order and
row) and, in a window at least 700 px high, room above each row for the ranks. That is the one thing of Showdown's page
that is changed, looks only. It is there from the page's load and goes in or out only between turns, never while you
choose; on a page whose buttons are not exactly the sizes it was made for it is never used, and the ring is then drawn
inside the button's edge. One setting turns all of it off (the add-on's settings page).

**You versus the model.** Tick **Guess first** and the prediction and the pick stay hidden until you say what you expect. The
buttons are their shown moves, the species' usual moves (Smogon usage, not the network), and the Pokemon seen. Both of you
are scored on the same buttons against what they then chose; turns where they had no choice are not counted. The record
stays in your browser; the settings page exports it as JSON. It holds the public server's turns only: a demo game, or one
on a server of your own, keeps its own count while it runs and is never added to it.

**"No advice in this battle"** appears when the add-on cannot be sure it read the battle as a live player would: it was not
running when the battle started, it never saw your team being sent, or more than one turn passed during a reload. A
reload on your own turn is fine. A page reloaded on a battle that has finished says "This battle is over." and who won. When a reload leaves a battle unreadable, hovering the message shows the line that did not fit. If the reader ever meets a line it does not know, all advice stops until the cause is
fixed (`python -m main.live.halt status` on the box; in the browser, until the add-on is updated): better silent than wrong.

**On Showdown's home screen** (no battle on screen, and none being played in another tab of the client) the panel is small
and says ONE line: **Ready** in green, or what is wrong and what to do. A click on the line opens what was checked, each
with a tick and its age, or the reason:

| | Checked how | When it is not a tick |
|---|---|---|
| The add-on and this page | the version the core runs against the one this page was loaded with | "The add-on was updated: reload this page." A page whose add-on was reloaded under it says this by itself, without the core |
| The box | a fresh hello with the token. With the network in this browser instead: the chosen model is stored here | "The box at ADDRESS does not answer: check that it is on and its service is running." · "The box at ADDRESS refused the token: copy the token again into the add-on's settings." · "NAME is not stored in this browser: download it in the add-on's settings." |
| The model | the name of the one that gives the advice | |
| Saving | a real request to the save route that WRITES NOTHING: a body that cannot be a piece, which the box refuses by its shape before it opens a file (`extension/checks.js` `SAVE_PROBE`; a wrong token is a different answer). Asked of the places a piece is sent to, in that order. Then how many turns wait in this browser | Amber, never red: "Advice works; saving does not answer: 3 saved turns wait in this browser." Saving switched off in the settings is said plainly and is no fault |
| The halt | whether all advice is stopped | "Advice is stopped: REASON. It comes back when that is fixed on the box." |

The checks are made when the panel opens, when the tab comes back to the front, about once a minute while the tab is in
front, and at once when the settings are saved; never while the tab is hidden, and never beside a battle. **Only a check
that passed and is at most two and a half minutes old is green**: an older one reads "Checking…", and one the add-on does
not answer within ten seconds "The add-on does not answer: reload this page." "Ready" needs the first two rows and no
halt. Nothing is sent to Showdown, and nothing about the page goes to the box: the question is the hello and that one
refused request.

Under the line, for ten minutes after a game of yours ended (later: among the details), is **the last game**: "Last game:
lost, you forfeited", whether it is on the box, and the mark "inconclusive" where it is offered (below). It is the last game
played ON THAT PLACE (the real site, the demo page, a server of your own): a game from another place never stands for it,
and a game that ended under 1.3.1 or 1.3.2, whose record does not say where it was played, is shown nowhere. It is read
from this browser's store, so it is there after a reload of the page and after a restart of the add-on.

The home panel becomes the battle panel by itself when a battle starts, and comes back after it. It stands at the top
right; where it would meet Showdown's **Battle!** button, the format picker or the team picker (measured on the page, in
both clients; the older client's "Join lobby chat" button counts as one of them) it stands at the bottom right, and where it would meet them there too it is its title bar alone at the
first spot that meets none (it then still says "Ready" or not); it never covers them, and lies below Showdown's own
popups. The "–" on its title bar shrinks it to that bar (kept), and it can be dragged (kept; a spot on one of the three is
not). The demo's page has a start screen of its own, over which the panel is hidden; with that away it gets the
home panel as every page does.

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
| `head` | our seat and name, where, rated, the packed team as the client sent it (or `null`: never a guess), the model (id, sha256), the versions (add-on, format, reader and calculation build, sets, the box's reader), the settings as they were when the game STARTED (`settings`: the view at a decision is `screen.panel` / `decision.panel`). Again after a reload (`rejoin`) |
| `in` | one server message: `lines` (the kept lines in order, the bare divider line included), `n` (how many it had), `dropped` (`{at, kind}` for each line not kept, so the grouping can be rebuilt), `t`, `conn` |
| `out` | one thing the client sent: `text` exactly (`/choose move 2\|38`, `/undo`; the real site sends the request id as its number, a dot and sixteen hex digits, `/choose switch 2\|2.fedcba9876543210`), `rqid` (the request's number: the part before the dot), `rqid_from` (`text`; `open`: the message named no request, so the open one; `unread`: its request id could not be read, so the open one). A click for a request that is no longer open is kept here and is no choice of the open decision |
| `advice` | the add-on's answer for a request: `frame` (the reader's row as its exact little-endian bytes in base64, mask, `tokens`), `out` (every array the network returned: `{dtype, n, b64}`), `probs` (the network's own figure for every legal action), `win`, `pick` (the first option SHOWN: the network's first choice among those that can happen), `net_pick` (its own first choice, only when a trap took that out or moved it down), the model; or why there is none |
| `shown` | what the panel was drawn from (picks, expected moves, damage lines with the sets they assume, warnings), each time it changed |
| `screen` | whether our pick could be seen (panel open, tab in front, guess-first not hiding it), and why not: `panel` (`full`, `simple`, `minimised`), `tab` (`visible`, `hidden`, or `null` when the page did not say); `outline`: what was drawn on Showdown's own buttons (`false`: nothing; `{pick, dashed, ranks: [[token, rank, dashed]]}`: the ring's token, or `null` when no button was ringed, and each rank shown; `null`: a page that does not say, before 1.3.0) |
| `decision` | a summary, derivable from the events before it: `choices` (each `stood`, `changed`, `cancelled` or `refused`), `seen` (a choice of the client's stood), `final` (its token), `pick`, `agreed`, how long the pick had been visible, and `panel` / `tab` / `outline` as the last `screen` event had them at the choice that stood (`null`: no choice stood, or nothing was written about the screen). `final` and every `token` are the reader's own tokens, the strings of `advice.frame.tokens` (`move thunderbolt`, `switch Flygon`). When no choice was seen (the timer chose, the page was not listening) `final` is `null` and `agreed` is `null`, never agreement; what the battle's own lines then show our side doing is `inferred`, marked as that |
| `end`, `gap` | the result (`result`: `win`, `loss` or `tie`; `turns`; `decisions`), `how` it came (`normal`, `forfeit`, `inactivity`: the timer or a disconnect) and `by` whom (`us`, `them`, `null`), all as the server said it. One exception, marked `said: false`: you forfeited and the room was closed before the server's result came back (the client's "Close after forfeiting"; a room that was left is sent nothing more), so the end is written from the forfeit your page sent: `loss`, `forfeit`, `us`. `gap`: a stretch that was not recorded and why |
| `mark` | your own taps. Every one has `on`, and may follow `end` (each mark after an end is a piece of its own). `on: "leave"` and `on: "game"` are written; `on: "decision"` is reserved for the marks under Showdown's buttons. `on: "decision"`: `rqid`, `turn`, `mark` (`sure`, `unsure`, `testing`), `token` (the action the tap played). An untouched decision has no event and is never `sure`; the last one of a request counts, and `decision.mark` repeats it for the choice that stood (`null`: not marked). `on: "leave"`: the one button the add-on adds to Showdown's own forfeit popup, "Forfeit, mark inconclusive". `state: "intent"` with `turn`, `rqid` and `win` (the network's win estimate at that moment, `null` when there was none) is written, and stored, before that popup's own Forfeit button is pressed; `state: "void"` follows if the game then did not end by your forfeit and you played on. `on: "game"`: `mark: "inconclusive"`, `set` (`true` or `false`), `by` (`leave`: the game ended by your forfeit after an intent that was not void; `panel`: set or removed by hand after the game, in the battle panel or on the home panel's last game), `offered` (why the mark could be offered: `forfeit`, your own; `inactivity`, your own timer or disconnect; `null` only on a mark from before 1.3.1, which offered it after any game), `turn`, `win` (the estimate when you left: the intent's, else the last advice's). Written after `end`; the last one counts (`saved_games.inconclusive` is that rule) |
| `note` | reserved: your own typed reason. It may follow `end` |

**After a game ends** this browser keeps one small record of it for 30 days (`done:<game id>` in the add-on's store): the
number of the next piece, the last piece's sha256, the number of the next event, the turn, how it ended, the win estimate
it was left at and whether it is marked. No line of the battle and no name is in it. A mark after the end is written from
that record (`extension/save.js` `markEnded`), so it does not need the game in memory. 1.3.1 adds no field to the saved format.

**Inconclusive games.** A game whose last `mark` with `on: "game"` says `set: true` was left for an outside reason. The
mark is OFFERED only after a game that ended by your own forfeit, or by your own timer or disconnect (`end.how` is
`forfeit` or `inactivity` and `end.by` is `us`): never after a win however it came, a loss played to the end or a tie,
nor when how it ended or by whom is not known (`extension/health.js` `offers`, the one rule for the battle panel after a
game, the home panel's last game and the core). A mark that is on can always be removed. For
everything that reads games it is neither a win nor a loss (the record, luck, verdicts, checks against results, learning):
`end.result` still says what the server said, and every turn stays fully usable. So that the mark cannot hide lost games,
whatever shows a record shows the number of inconclusive games beside it, each with its `win`.

## The add-on never plays for you

In a battle of your own there is no Autoplay: no button, no setting, and no way for the add-on to send a move. The page
hook that could write to the socket (`extension/hook.js`) does so only on the demo's own page while that page is in its
**Watch** scene, and only a choice in a battle room; on every other page it refuses whatever it is told
(`js_tests/hook.test.mjs` plays each case). It never starts, searches for or accepts a game and never chats, anywhere.

On the demo's Watch scene the network plays a whole game against a computer opponent on this box's private server: it
lets the picture catch up, waits a moment (the settings page sets how long; 0 plays at full speed) and plays its first
pick until you press **Stop autoplay**.

**The one control of Showdown's that the add-on presses.** When Showdown's own forfeit popup opens for a battle you are
playing (the X on the battle's tab), the add-on adds one more button below Showdown's own row: **Forfeit, mark
inconclusive**. On your own click it first stores the mark (the turn and the win estimate), waits until that is stored,
and then presses that popup's own Forfeit, once; what happens next is exactly what Showdown does for its own button. If the
mark cannot be stored it says so and presses nothing. Showdown's own buttons are untouched: its Forfeit is a plain
forfeit, and closing the popup saves nothing. A click made by a script does nothing, a double click presses once, and a
popup that is not recognised with certainty, or whose battle cannot be told with certainty, gets no button at all. All
of this is one small file, `extension/press.js`; no other file can press anything (`extension_test.py` holds that), and
the socket stays closed as before. An inconclusive game counts as neither a win nor a loss for anything that reads your
saved games; after a game that ended by your own forfeit, timer or disconnect the panel offers the same mark quietly, and
takes it off again (the rule is under "Saved games").

## Showdown's rules

From [Initial policy on bots](https://www.smogon.com/forums/threads/initial-policy-on-bots.3789528/), a Smogon announcement of
2026-10-09 with staff updates to 2026-10-20, re-read with both rules pages on 2026-12-25: the thread is closed with the same
four posts, registration is still mandatory, and none of the pages mentions a bot ladder or private games. The panel shows
the parts about advice once, the first time it opens on the public site; the decision is yours. Once you press "I have
read this" the panel says nothing more about the rules. The settings page shows the same text again, with when you accepted
it, and the panel asks again by itself only when the text changes: the text and its number live in `extension/rules.js`,
and what is stored is the number you accepted (an update of the add-on alone never asks again).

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
`rules.rs` holds what decides whether an action can happen at all (who is held in, Protect's odds, what a move that does no
damage does to its target and why not, what of the target's own lifts a status again, which moves cannot be chosen), each named after the simulator's function it follows;
`extension/advice.js` puts those answers on the network's rows ONCE, in the core, and the panel, the saved game and the marks
read that one object; `extension/numbers.js` words them and `panel.js` draws them. The calculation reads the battle in a reader instance of its own,
so a failure there cannot stop or halt the advice. Its proofs, all run by `extension_test.py` (the slow ones need the wasm target):

- `e2e/calc_fuzz.mjs`: the exported calculation against `deps/pokemon-showdown`'s `getDamage`, exactly: 16 rolls with the crit off
  and on, fixed amounts, "no damage" verdicts, the chance to hit, the speed. Its header says how to run it by hand.
- `e2e/hit_fuzz.mjs`: what `getDamage` cannot see. The move is USED in Showdown's simulator with every die named (the roll, the
  crit, the hit count), and the calculation must say where the target ends, its HP and what is left of its Substitute, to the
  point; a status move, whether a Substitute stops it, and for the moves `rules.rs` answers for, whether it does what it is
  for: "it works" must be exactly "the target's status, temporary states or stat stages changed". (`e2e/fuzz_cases.mjs` holds
  what the two share.)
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
- `js_tests/choice.test.mjs`: what a sent choice looks like on the wire (`extension/choice.js`, the one place that knows: the
  session, the saver and the page hook read it there). The real site sends the request id as its number, a dot and sixteen hex
  digits; only the number is the id. 1.2.2 compared the whole text and so dropped every choice of a real game.
- `js_tests/buttons.test.mjs`, `e2e/buttons.mjs`: `buttons.js`, which draws our pick on Showdown's own buttons in a layer of
  the add-on's own (no element of the client's gets an attribute, a class or a child). A button is matched by the request:
  its own slot number and its own tooltip key must be the request's, for every button of the menu, or nothing is drawn; and
  what is drawn belongs to the request whose number the page saw last. The second file runs it in a real Chromium over the
  controls exactly as each public client writes them (ring on the right button, ranks, dashed, every case where nothing may
  be drawn, redraws, a click reaching the button, the layer below the client's popups).
- `js_tests/press.test.mjs`: `press.js` on a stand-in for the page built from both public clients' own popup markup: a script's
  click does nothing, a double click presses once, nothing is pressed unless the mark was stored, the mark is saved for the
  battle the popup is about or no button is added, and nothing that differs from the client's forfeit popup gets one.
- `js_tests/advice.test.mjs`: the network's percentages are never changed; what cannot happen is taken out with its share
  stated; what probably cannot is marked and stands below what can.
- `js_tests/cases.mjs` over `testdata/cases/`: every defect a real game showed, as a short battle recorded from the simulator
  (`e2e/make_case.mjs` from the scripts in `e2e/cases/`) with what the panel must say where it went wrong. A new defect gets a new case;
  the suite re-makes every record from its script and holds the two equal.
- `js_tests/numbers.test.mjs`, `js_tests/panel.test.mjs`, `js_tests/hook.test.mjs`: the words, the assumed sets, what the decision
  (the part of the panel that never scrolls) and the reference each hold, where the panel goes, and that no page but the
  Watch scene can send.
- `js_tests/checks.test.mjs`: the home panel. The checks are `extension/checks.js`, a module the core calls with what it
  needs (the settings, a fresh hello, a function that POSTs to an address, the stored models, the saver's count, the halt, a
  clock) and that answers plain data; the words are `extension/health.js`, a plain script the pages load: data and the
  clock in, the line and its items out. The test holds a line of its own for every failure, that an old check is never
  green, and that a second answer turns the same page green again. `saved_games_test.py` reads the probe's body out of
  `checks.js` and holds, against the save-only service and the main one, that it writes nothing and is told apart from a
  wrong token. `js_tests/save.test.mjs` and `js_tests/lastmark.mjs` (run by `saved_games_test.py`, which gives its pieces
  to the box's saver) hold the last game: its mark written from the stored record after a restart, chained on the last piece.
  `js_tests/panel.test.mjs` holds which panel is drawn, the home panel's place (`Gen3Panel.placeHome`, swept) and one test
  for each way a game can end: offered or not.
- `js_tests/pages.test.mjs`: `content.js` and `options.js` on a stand-in for their page and for `chrome`: when the home panel's
  checks are asked (it opens, the tab comes to the front, once a minute; never hidden, never beside a battle), the panel's title bar
  gets the version from the manifest, the settings page shows the notice about Showdown's rules, and a page that connects before
  the core listens reads Chrome's error and tries again (an unread one is the "Errors" button on `chrome://extensions`). `js_tests/rules.test.mjs`
  pins a hash of that notice's text under its number, so the text cannot change without the number.

A new catalogue model needs an export, which publishes only when its gate passes (the module's docstring has the bars):
`python -m main.assist.export_onnx --model ID --rows DIR`, `DIR` holding the rows of real decisions. The export tools
are not in the shared environment; put them in a directory of their own:
`pip install --target ~/.cache/gen3ai/chrome_addon/pylib --no-deps onnxruntime==1.23.2 onnxscript==0.5.6 onnx-ir==0.1.12 flatbuffers onnx==1.21.0`.
`e2e/wasm_parity.mjs` compares the WebAssembly reader with recorded live battles.

**The browser run of one build is one command:** `src/main/assist/e2e/run_all.sh WORK` (a scratch folder of your own;
a second argument names single scenes). It builds the zip from the committed tree (it refuses a dirty one), starts its own
Showdown server and service on 127.0.0.1 and the forwarder that lets the test browser reach the service as 127.0.0.3, plays
THAT zip in every scene below, and stops what it started by PID. Verdicts land in `WORK/logs`, screenshots in
`WORK/shots/<version>/<scene>`: look at them before a build is published. Its teams are `e2e/fixtures/`.

The browser runs need Playwright in a directory of its own (never the repo or the shared environment) and a local
Showdown server. `e2e/bench.mjs` loads the add-on as packed (the unzipped zip) and plays whole battles by hand, as a person
would, against our own scripted opponent, counting every choice on the socket against its own, and checks at every decision
that our pick and their expected action are on screen without scrolling, and that the panel's box meets neither the battle
picture nor its controls (`.battle` and `.battle-controls` of the battle's room, measured in the page; nor another add-on's
panel) and has the columns the free width calls for (late in a game also on a tall and a short window and at the sizes a
125 % and a 150 % zoom give the page). It leaves screenshots; look at them. `ASSIST_BESIDE` loads another add-on beside
ours (`e2e/lib.mjs`). The page sends the request id of every
choice as the real site does (a dot and random text after the number, taken off again before our server): `e2e/lib.mjs`.
The bench can drive the Preact client (`/preactalpha`) instead of the site's own page; its forfeit scene plays "Forfeit, mark
inconclusive" with real mouse clicks on either (one battle, a plain forfeit and the after-game mark, two battles at once) and
reads the saved games back; its views scene, what a saved game says was on screen; its home scene, on either client, the
home panel: "Ready" from real checks against the run's own service, the Battle button and the two pickers never met at
three window sizes (and the panel moved where the top right is taken), a wrong token's line and "Ready" again with no
reload, the battle panel taking over and giving way, the last game's mark set and removed (at once, after the add-on's
core restarted, after a reload), and "reload this page" once the add-on was reloaded under the page (the options are in
the header of `e2e/bench.mjs`). The helpers refuse a box address on
whose host the owner's save port listens. At every decision the bench and the proof also read what is on the client's own buttons from outside the add-on: the ring
is on the button of the panel's first pick, the ranks are the panel's first picks, and both are gone once the choice is made.
`e2e/fit.mjs` needs no server: the panel's own code in a real Chromium, on a stand-in page with a battle and controls of the
real sizes, drawn from the fullest decision the add-on can produce: at every one of those sizes the decision must fit
without scrolling, the panel must meet neither the battle nor a stand-in for Showdex's panel, and have two columns exactly
where the rule says; then a window with no room, a drag and the double click that undoes it, and the owner's window: 2560 x 1392 with the
Lobby open (the place over the Lobby, resizing by a side and a corner, a drop over the buttons moved onto the log's column,
a second one left alone and remembered, the snap to the column, the least size, the page changing under a chosen place,
and no click reaching the page beneath a drag). The rule itself is
`Gen3Panel.place` in `extension/panel.js` (arithmetic on boxes; `js_tests/panel.test.mjs` sweeps it). `e2e/demo.mjs` plays the
demo page's three scenes (Autoplay must be there in Watch and nowhere else); `e2e/proof.mjs` holds the hand-clicked scenarios
(a reload mid-battle, guess-first, the halt, a new best model); `e2e/live_parity.py` and `e2e/parity.mjs` compare rows with
`main.live.client`'s.
