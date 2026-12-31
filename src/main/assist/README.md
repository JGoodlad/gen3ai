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
Fetching one of those files is the only thing the demo asks another host for, and it says so each time: a line at
start with how many of the page's files are already on the box, then one `cache miss:` line naming each file it
fetches from `play.pokemonshowdown.com`.
The private Showdown server is started through the guarded starter (`utils.showdown_server`): by itself it would
call the public site (the login server, the season ladder, the Tor exit list); each such connection is refused inside
the server and listed in `refused_connections.jsonl`, and the count is printed when the demo stops.

The demo's own directory is `~/.cache/gen3ai/assist_demo` (`--dir` names another): the server's config, logs and pid
file are in its `showdown/`. One demo holds a directory at a time, so a second one (a test beside the living-room
demo) is refused before it touches the first one's files, and needs its own `--dir`. A demo started before
2026-12-27 kept those files in `~/.cache/gen3ai/chrome_addon`; nothing is started there any more.

**Simple view** (a switch at the bottom of the panel, on in the demo) shows three things in plain words: what we think
they'll do, what we'd do, and who's winning.

## What the panel says, and how far to trust it

Two kinds of number sit side by side. **Damage, knock-outs and speed are arithmetic**: exact for the sets they are worked
out for. **Everything else is the network's own output**, a belief and not a fact, except the guesses at their unshown
moves in a game on Showdown, which are counted from ladder games ("Their sets: counted from ladder games", below). White is what the opponent has shown;
purple is a guess or an assumption; green is what you set by hand. The figures below about the network come from close
relatives of this network, never from this exact file.

| Item | What it is | How good it is |
|---|---|---|
| **Damage** | Under each of your moves (in "Our pick"): the damage to their active Pokemon, as a share of its full HP, lowest to highest roll. Under each move they may use (in "What they will do this turn"): the damage to yours. The table at the top of the reference is their moves into each Pokemon you could switch in, after Spikes (folded in one column). Open one of their other Pokemon in "Their sets" for your moves into it | The simulator's own damage code, held equal to Showdown's `getDamage` on every one of the 16 rolls (`e2e/calc_fuzz.mjs`) and to a whole hit played in its simulator (`e2e/hit_fuzz.mjs`): seeded random cases, no difference allowed. It is exact **for the set it is worked out for**. A move it cannot state exactly says "not calculated" and why (Counter, Mirror Coat, Bide, Magnitude, Present, Triple Kick, Beat Up) |
| **over N likely sets** | When a figure leans on what they have not shown (their spread, an item such as Choice Band, an ability) and Smogon's likely sets disagree, the line LEADS with the range over all of them (up to 12 spreads, the likely items and abilities), and "likeliest" follows with the one default | So that one assumed set is never read as fact. Sets come from Smogon only, never from our own teams. On our own bots' games (163 recorded, their teams known) the hit was inside this range 98.5 % of the time for our moves (1,209 of 1,228 that could be placed) and 93.1 % for theirs (1,396 of 1,500); inside the single default set's range only 69 % and 65 %. Those are our pool's teams, not the ladder's |
| **Their Hidden Power** | Its type is never shown in gen 3. The line names the type that does the MOST to the target ("Grass 4×: 48–88%"), then the type the network finds likeliest, then the range over every type it gives 3 % or more (all sixteen when it says nothing) | In 1.2.0 a Hidden Power answered for the one believed type was shown as 6-7 % and took 76 % |
| **A move that can KO** | Any move of theirs that can knock out what you have in (on some likely set or type), and any Explosion or Self-Destruct Smogon lists for the species, is answered for and shown in the part that never scrolls, marked "can KO", even when the network does not expect it. Under their Explosion or Self-Destruct, once: "usual rate: strong players who carry it use it on about 12 in 100 turns below 34% HP; our forecast hardly ever expects it" (few words in a short window, none in the shortest or in the look-back) | The rate is counted from rated public games, players at 1500+, 2026-05-18 to 12-25, by the HP it has: 7 in 100 above 67 % (16,647 uses), 11 at 34 to 67 % (8,646), 12 below 34 % (4,693), for the ten commonest carriers; 8 in 100 at any HP for 21 rarer ones (4,480); no line for any other species. The turns it was carried are estimated by Smogon's share of its sets. It is an average over many games, not the chance this turn, and changes nothing: the forecast (which gave the move about a fiftieth of the uses that came), its sum, the pick and the win estimate are the network's own. Counts and source: `extension/advice.js` `EXPLODES`. Baton Pass has no such line: nobody has counted the turns it was carried |
| **KO, 2HKO** | The chance that one use, or two in a row, takes the HP the target has now. "KO" with no percent means every roll does | Counted over the rolls, **given that every use hits and none is a crit**, with nothing healed or chipped in between. A crit (in the tooltip) and the chance to hit are stated on their own, never folded in. For their Pokemon only a percent bar is shown: the chance is worked out for the highest HP that bar allows and says "at least" |
| **A Substitute** | A move aimed at a Pokemon behind a Substitute hits the Substitute: the line says whether it breaks ("breaks its Substitute", with a chance when that depends on the roll), how much of it is left, and what the move would do without it, labelled so. No KO or 2HKO is given as if it were not there: only "a second use then KOs", or the later hits of a multi-hit move. A status move is "stopped by its Substitute" | The reader says whether a Substitute is up. How much is left is worked out from each hit it took (the server never shows it), so after a hit it is a range |
| **Other states** | One line under the speed says what else stands in the way or stops a Pokemon moving this turn: a recharge turn, Destiny Bond, confusion, infatuation, sleep, freeze, paralysis, a two-turn move, Lock-On, Bide | `reader_wasm/src/states.rs` lists every temporary state the simulator holds and what the numbers do about it (in the numbers, said beside them, over before a choice is made, or nothing to do with a hit); a test fails when the simulator names one it does not |
| **A switch that may be refused** | When their active Pokemon's ability may hold yours in (Magnet Pull: a Steel type, flying or not; Arena Trap: anything on the ground, a Ghost included; Shadow Tag: everything), each switch among our picks is marked "likely trapped: Magnet Pull (>99% of Magneton)" and listed below the options that can happen; the tag is never cut off, it takes lines of its own beside a long name. Once it is certain (their ability was shown, a switch was refused, or a move holds you in) the switches are taken out and one line says what share the network gave them. The same for their switches when yours holds them in | Who is held in is the simulator's rule, checked against its own `is_trapped` for every kind of Pokemon. The share is Smogon's usage of the ability, taken as it is: a gen 3 Magneton can have Sturdy, so an unseen Magnet Pull is never "certain". **The network's percentages are never changed or rescaled**: a marked row shows the figure the network gave it |
| **Protect, Detect, Endure** | The chance it works this turn, on both sides, whenever that is not certain: each success in a row halves it (1, 1/2, 1/4, never under 1/8), the three moves share the count, and any turn without a success starts it again. A KO figure against a Pokemon that has shown Endure, or probably has it ("Their sets" gives it a half or more), says that Endure would leave it at 1 HP, with those odds | The simulator's own rule (`run_protect`). The count is the reader's; a Protect that fails by moving last is not predicted |
| **A pick that does nothing** | A pick that cannot work on their active Pokemon says so and why: "fails on Machamp (already badly poisoned); burns Nidoking if they switch to it (93%)". Covered: a status already there, a type or an ability that stops it, Safeguard, Mist, a Substitute, Sleep Clause (a Pokemon asleep by its own Rest does not count, nor one whose Natural Cure wakes it as it leaves), and a damaging move the target is immune to. The 93% is the network's chance of that switch. When the network expects a switch at all (a half or more), every pick says what it does to the Pokemon expected in | For the moves that give a status, confusion, Leech Seed, Attract, Yawn, a stat drop, Roar and Whirlwind, Taunt and Torment, each verdict is held equal to the move USED in Showdown's simulator (`e2e/hit_fuzz.mjs`). Other moves that do no damage get no verdict. When the reason rests on an ability that is only assumed, it says on how many of the likely sets it fails. A damaging move's chance to freeze under Freeze Clause is a note beside it |
| **A status they can cure** | Under a move of yours that gives a status (Toxic, Will-O-Wisp, Thunder Wave, a sleep move), when their active Pokemon can lift it again: "they have shown Refresh and can cure it", "they have shown Rest and can sleep it off", "Natural Cure: cured when it switches out" (the ability was shown, or is the only one its species can have). When it has not shown the move or the ability but may have it (20 % or more), "may have Refresh (23%)" is the figure "Their sets" gives the move, and "may have Natural Cure (61% of Blissey)" is Smogon's share of the ability, named as that; neither figure is changed. One line, what is certain before what is likely. Nothing is said under a move that fails on them anyway, nor of a sleep move against Rest | Which status each lifts is the simulator's rule, held equal to a turn played in it for every status: Refresh lifts paralysis, a burn and both poisonings, never sleep or a freeze; Rest replaces the same four by its own sleep (not for a holder of Insomnia or Vital Spirit); Natural Cure lifts all six as the Pokemon leaves. Not covered: Heal Bell and Aromatherapy, Shed Skin, a berry, their Pokemon on the bench |
| **A hit they can turn back** | Under a damaging move of yours, when their active Pokemon has shown Counter or Mirror Coat, whichever returns THAT move, or may have it: "they have shown Counter", "may have Mirror Coat (12%)" (the figure "Their sets" gives a move it has not shown, said from 10 % up). Which of the two returns a move is the simulator's rule (`reader_wasm/src/rules.rs` `returned_by`, held to the simulator itself by a test): Counter for a move gen 3 makes Physical by its type (Seismic Toss, Night Shade and Super Fang among them) and for Hidden Power of ANY type; Mirror Coat for a Special move that is not Hidden Power. No line where nothing can come back: your Ghost is not hit by Counter, your Dark type not by Mirror Coat; a hit their Substitute takes, a move they are immune to, a KO whatever set they have, Future Sight, Doom Desire, Self-Destruct and Explosion. Not answered for: Beat Up, Magnitude, Present and Triple Kick (the panel calculates no damage for them), and a several-hit move that breaks a Substitute and goes on. The line states a possibility, never what they will do: "What they will do" is where the network says how likely the move is this turn |
| **A move that cannot be chosen** | A move a Taunt stops (two turns in gen 3: every move that does no damage), the move a Disable is on, every move but the one an Encore holds, the move used last under Torment, a move the other side's Imprison shares, every move but the one a Choice Band locked: marked "cannot be used: Taunt" on their expected moves (below the ones they can use, with the network's own figure) and on yours, with one line saying which state it is and, for Taunt, that it ends after this turn. A Choice Band they have NOT shown is an "if", never a fact: "locked out if Choice Band (96%)" (the whole sentence, "locked out if it holds a Choice Band (96% do)", is a hover away), by Smogon's share of the item. The tag is never cut off: it takes a second line of its row when it needs one. Such a move stays where the network ranked it. Once their Pokemon has chosen two different moves since it came in, the Band is ruled out and the "if" is gone (this is the panel's own view of the position; the network's input is not made from it). Nothing of theirs is moved on a guess: only what is certain stands below the rest | The simulator's `move_usable`. Yours come from the request itself; theirs from what the battle showed (the reading does not keep which move a Disable or an Encore is on: that is followed line by line) |
| **Numbers** (in "Their sets") | The one set the "likeliest set" figures use: nature, EVs, item, ability, each marked shown / assumed / set by you | The default spread is the usual one that best fits what the network believes about that Pokemon (Smogon's usage, times the network's probability for the nature, times the fit to its five believed stats; the network says nothing about HP). IVs are taken as 31; Return and Frustration at full power; a Hidden Power at power 70 |
| **Who moves first** | Your Speed against theirs, with stat stages and paralysis counted | A plain answer only when every likely spread agrees; otherwise the share of the usual spreads that outspeed you. Quick Claw and priority moves are named beside it, never folded in |
| **Last turn** | Two lines above "Our pick": what they did against what the network expected, and what you chose against our pick. Each percentage stands beside the action it is the chance of: "They used Surf (31%) · expected Protect (44%)" | It states what happened. It does not say which choice was better. A choice the add-on did not see sent (the timer's) is read from the battle and says so; when the battle does not show it either, "your choice was not seen"; one the server turned down reads "The server refused switch to X" |
| **What they will do this turn** | One probability for each move and switch it can name, summing to 100 %, before either side moves. It predicts their choice, so a move that then fails (asleep, flinched) still counts. Nothing is shown when you are replacing a fainted Pokemon: they have no choice then | Against people rated 1500+, the first choice was right 34 % of the time (39 % against copies of itself). It is weakest on switches. Treat it as "worth considering", not "will happen". **Against people it is surer than it is right:** when it gave one named switch 90 % or more, the person made it 185 times of 261 (71 %); a named move at 90 % or more, 1,378 times of 1,852 (74 %), and at 95 % or more hardly oftener (77 % of 444); against its own past versions the same calls held about 9 in 10. So in a game on the public site a call that sure carries a plain note ("against people, calls this sure came true about 7 in 10", for a move "about 3 in 4"), and so does a pick that rests on one; the percentage itself is never rescaled. A move they have not shown to which the ladder table gives under 5 % on the set shown keeps its row, its place and its figure and is marked "rare on this set (3%)" |
| **Their team** | The Pokemon seen, and the network's guess at the unseen ones as a ranking in two words ("likely": it gives them half or more; "possible": 15 % or more), never as a percentage | Good when their team resembles our training teams (hits 0.71 to 0.76). On other teams it is no better than usage statistics (0.15 to 0.37) **and far too sure of itself**: it said 99 % and was wrong often enough that the number is no longer printed. No calibration measured on unfamiliar teams exists to correct it with |
| **Moves** | For each Pokemon seen, the chance each unseen move is in its set, with a small label saying where it comes from: "counted from ladder games", "from usage statistics" or "the model's guess" (below) | Counted from ladder games, on public games at 1500+: 2.15 to 2.28 nats a moment better than the network's belief (414 moments, 272 games). The network's belief: 0.63 to 0.70 of the guesses right on familiar teams, 0.43 to 0.55 on others |
| **Item, nature, Speed** | The item and nature it finds likely, and the Speed stat it assumes, beside the lowest and highest possible | Items lean on what the species usually holds. The Speed figure is one number for a spread it cannot see |
| **Our pick** | Its probability for each of your legal actions | It won 52 % against Metamon's strongest public bot on unfamiliar teams (three sister files together). A 99 % pick means "I always do this", not "this is 99 % likely to win" |
| **We win** | Its estimate of the chance of winning from here | Ranks positions fairly well (AUC about 0.66 on level positions). It is trained on games against itself, not on people, and rates an unfamiliar team of yours about as highly as a familiar one while winning less with it |

**Their sets: counted from ladder games.** In a game on Showdown (the page and the game connection both on Showdown's own
hosts, as under "Saved games"), and with a box whose service has the table, the guesses at an opposing Pokemon's unshown
moves come from whole sets of four moves counted in rated public games (319,980 sets of 135 species, 2026-05-18 to
2026-11-30), given the moves it has shown, instead of from the network's belief. For a move B it can learn and has not
shown, with S its shown moves: (the sets that hold S and B + 2 × Smogon's share of B) / (the sets that hold S + 2). A
typed Hidden Power counts as Hidden Power; the table says nothing of the type, and the Hidden Power type lines stay the
network's own. Each Pokemon in "Their sets" says where its guesses come from, in small grey words under its moves:

| Label | When |
|---|---|
| counted from ladder games | the table answered: a move is shown and at least 5 counted sets hold the moves shown (the tooltip says how many) |
| from usage statistics | nothing shown yet, a species with too few counted sets (under 50), or fewer than 5 sets hold the moves shown: Smogon's usage of each move for the species (the usage prior the network itself starts from) |
| the model's guess | the network's belief, as before: a game that is not on Showdown (the demo, a server of ours), no box, a box whose service has no table, or while the box's answer is on its way |

Every line about a move they have not shown takes the same figure: the Counter / Mirror Coat line, the cure line's
Refresh and Rest, Endure against a KO figure (their thresholds as they were), and which unshown moves get numbers (the
columns of "their moves into your switch-ins" among them). "What they will do this turn" stays the network's forecast.
The damage ranges ("over N likely sets") are untouched: they range over Smogon's spreads, items and abilities, which the
table does not hold. The network's rows, its percentages, its pick, its win estimate and what a saved game records of
it are byte for byte what they were (a test holds that). Against our own bots the network's belief is the better one (it
beats the table by 0.2 nats a moment on our training teams), which is why the table is used on Showdown only.

Limits: the table is made of Pokemon that showed all four moves, 3 to 31 % of those that showed any, by species, so long
games and sets whose four moves all get used weigh more, and Choice Band sets and sweepers that use one move weigh less.
Scored on every Pokemon by the moves it showed later (no four-move filter), the table is far above the network (-0.71
against -1.03 at 1500+) and about level with plain usage statistics (-0.76); for Pokemon that never show four moves it is
level with them (-0.827 against -0.821): the gain over usage statistics is real on full sets and small elsewhere, the
gain over the network's belief large everywhere. With nothing shown, the table is a shade behind usage statistics on
the moves shown later (-0.052 [-0.061, -0.042]), so usage statistics answer until a move is shown. The counts stop at
2026-11-30; the table is rebuilt monthly by the same builder (the SET-BELIEF test's `ladder_pure.build_ladder_table`).
A move known only from a "could not use" line (stopped by Taunt, a lost Focus Punch) does not count as shown: the
add-on's reading does not keep it.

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

**Your own size for the battle.** Between Showdown's battle and its battle log lies a thin line of the add-on's own, shown
when the pointer is on it; its tooltip says "gen3ai: drag to make the battle bigger or smaller beside its log.
Double-click: Showdown's own size." Drag it: the battle side (the picture and the move and switch buttons together) grows
or shrinks, and the log takes the rest of the battle's room. Showdown's own columns (the battle's room beside the Lobby)
stay as Showdown makes them. While you drag, nothing under the pointer can be clicked; a double click on the line puts
Showdown's own size back. From 0.8 times Showdown's size up to the largest that leaves the log 300 px wide (what the
panel's narrowest column needs when it must stand over the log, as beside Showdex) and the buttons inside the window:
in a 2560 x 1392 window with the Lobby open 1.37 on the site's own page (2.25 on the newer client at `/preactalpha`),
in 1500 x 900 1.20 (1.02). Your size is kept for the next games and page loads, one for each
window size class (under 1280 px wide, 1280 to 1919, 1920 and over). A window or a side room that leaves less room gets
the largest that fits, never less than Showdown's own size, and your size comes back when there is room again. It is in
place from the page's load and changes only while you drag, when the window changes, or, when a side room opens or
closes, once no choice is open. Looks only: one stylesheet of the add-on's gives the battle side a zoom and moves the
log's left edge; the buttons are Showdown's own and a click lands on the one under the pointer. It is offered on both
clients, only in Showdown's usual layout (the log beside the battle) at Showdown's own scale: in another layout (a narrow
window), or on a page that is not exactly what it was made for, nothing is changed and there is no line. The panel, the
ring and the ranks follow the battle at your size. One setting turns it off (the settings page, "Let me resize the battle
beside its log").

Known limits, each Showdown's own positioning measuring the enlarged battle at its own size (left as Showdown draws it):
on the site's own page the Timer button's popup overlaps the button's lower edge by 4 px at 1.23, 7 px at 1.3 and 8 px at
1.4 (at 0.8 it opens 4 px below it; on the newer client it touches the button up to 1.3); the field tooltip under the
"Turn N" badge overlaps the badge's lower edge by 3 px at 1.3, 6 px at 1.4 and 30 px at 2.28; the tooltip of a Pokemon in
the picture opens higher or lower as the size changes, always inside the window and never over the Pokemon. The pictures
are bitmaps: a large battle looks coarse.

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
row) and, in a window at least 700 px high, room above each row for the ranks; all of it times your own size for the
battle (above). That, the gap for the marks (below) and your size for the battle are the only things of Showdown's page that are changed, looks only.
It is there from the page's load and goes in or out only between turns, never while you choose; on a page whose buttons
are not exactly the sizes it was made for (Showdown's own, times your size for the battle) it is never used, and the ring
is then drawn inside the button's edge. One setting turns all of it off (the add-on's settings page).

**"sure", "unsure", "testing" under Showdown's buttons.** Under each of Showdown's move and switch buttons that can be
pressed stand three small buttons. One click on one plays the button above it, as a click on that button does, and saves
with the game what you said of the choice: that you were sure of it, that you were not, or that you were trying something
out. A choice made with Showdown's own button is saved with no mark (never as "sure"); the look-back says the mark. They
are there only while a choice is open, in a battle of your own whose game is being saved. So that nothing moves while you
aim, a gap of 26 px (times your size for the battle) is always there under both rows, from the page's load, by the rules
of the room for the ring; Showdown's trapped warning comes below it. Where that gap is not there yet (the first turn on a
page this browser has not seen, the setting just switched on) the marks stand in one strip below Showdown's controls, each
button's three in its own column under its name; in a window less than 642 px high there are none. They have a setting of their own.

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
| This page | whether the page's own host is Showdown's (`play.pokemonshowdown.com`, "Saved games" below). No row on Showdown's page | On the demo's page, green: "Ready. Demo games are not saved." (it is known for what it is). On any other host, amber: "Advice works; games on this page are not saved: HOST is not one of Showdown's own." (so a Showdown that moved its host is seen at once). With "save other games too" on, a grey row instead, never a fault: "Games on this page are saved as test games, apart from yours (HOST is not one of Showdown's own): the box takes them, into its folder for test games", or how many test turns wait in this browser and why |
| Test games | only with "save other games too" on: the same probe of the test games' route, and how many test turns wait in this browser, counted apart from yours | Grey, never amber or red: "Test games are saved apart from yours: 3 test turns wait in this browser: no such route" |
| The halt | whether all advice is stopped | "Advice is stopped: REASON. It comes back when that is fixed on the box." |

The checks are made when the panel opens, when the page first connects to a server, when the tab comes back to the
front, about once a minute while the tab is in front, and at once when the settings are saved; never while the tab is hidden, and never beside a battle. **Only a check
that passed and is at most two and a half minutes old is green**: an older one reads "Checking…", and one the add-on does
not answer within ten seconds "The add-on does not answer: reload this page." "Ready" needs the first two rows and no
halt. Nothing is sent to Showdown, and nothing about the page goes to the box: the question is the hello and that one
refused request.

Under the line, for ten minutes after a game of yours ended (later: among the details), is **the last game**: "Last game:
lost, you forfeited", whether it is on the box, the mark "inconclusive" where it is offered (below), and **Look back
at it** (the next part). It is the last game played ON THAT PLACE (the real site, the demo page, a server of your own,
another server):
a game from another place never stands for it, and a game that ended under 1.3.1 or 1.3.2, whose record does not say
where it was played, is shown nowhere. It is read from this browser's store, so it is there after a reload of the page
and after a restart of the add-on.

**Looking back after a game.** "Look back at it" on the last game, and "Look back at this game" in the battle panel
once a game of yours is over, turn the panel into the look-back: the same panel, in the same place and size, under a
coloured band that says "Looking back: your last game", so that it is never taken for live advice. Nothing of it is
drawn on Showdown's buttons. It closes by its **Close** button, and by itself when a battle of yours starts.

- **One step is one choice, not one turn**: a replacement after a faint is a choice of its own. The label says both:
  "Turn 9 (choice 12 of 31)". **Back** and **Forward** step through them; so do the left and right arrow keys while
  the panel has the focus (Home: the first page; End: the last choice). No key pressed in the panel reaches Showdown.
- **A step shows the panel as it was**: drawn by the same code from the data saved when the panel was last drawn for
  that choice. Nothing is calculated again and no newer model is asked, so it is what you saw, with that model's
  figures. Two lines of the live panel are left out: "last turn", which is about the choice before and stands on the
  step before, and the usual rate under their Explosion, which helps only with an open choice.
  A choice that had no advice says so, with the reason that was saved. In two columns the decision stands at the left with the lines below under it, and the reference at the right; in one column the decision is the part that
  never scrolls, as beside a live battle. The look-back's own head takes 110 to 210 px the live panel has, by the
  window: the win estimate's line is 132 px tall in a tall one and goes down by steps to 36, whatever leaves the
  decision as complete as it would be beside the lowest line; in a short window it gives way altogether (the first page
  keeps it), and in the shortest of all (under about 450 px) the decision scrolls.
- **Under the decision, three plain lines from the saved game.** "You chose Ice Beam · our pick was Surf (50%)", or
  "our pick too"; a choice the add-on did not see sent but the battle shows says "read from the battle, not a click"
  and counts as neither agreement nor disagreement. "They used Drill Peck (30%) · expected Spikes (60%)": what they
  did beside what the network expected, each percentage beside its action. "What followed": the battle's own lines up
  to the next choice, in plain words, folded when long. They state what happened, never which choice was better.
- **Next disagreement** goes to the next choice that was seen and was not our pick.
- **The win estimate** over the game is a line with a point for each choice, always from 0 to 100 % with a faint line at
  50, and it is a **slider**: drag the dot along it and the panel steps from choice to choice, its text with it, like the
  slider of a video. The whole height of the line is the grab area; a click goes to the nearest choice, and a choice with no
  estimate has an upright line and no dot. Showdown's own picture follows only once the dot has rested a quarter of a
  second, or is let go. The drag goes on when the pointer leaves the line or the window; Escape puts the dot back where
  it began; a battle of yours that starts meanwhile closes the look-back as ever. It never moves the panel. Mouse, touchpad
  and finger do the same (pointer events, captured by the panel's box); for a screen reader and the Tab key it is a slider
  whose value is "Turn 9 (choice 12 of 31): we win 71%".
- **The first page** (before choice 1) is the summary: the result and how it ended, the turns, the mark "inconclusive"
  (set and removed by the rule under "Saved games"), "N of M choices were our pick" with how many were not seen, and
  the three largest moves of the win estimate from one choice to the next, each a link to its choice. Beside it, every
  choice in a line.
- **Why? (optional).** At a choice that was seen and was not our pick there is one line for your reason. It is saved as
  typed with the game (Enter, or Save); typing again replaces it, and an empty line takes it back. When the box has
  ONE question about the game, the first page says that it is waiting, and its choice shows it with one line for the
  answer. Neither is ever required.
- **Showdown's own picture follows.** While the finished battle is still open on the page, each step also puts
  Showdown's picture of it at the START of that choice's turn, paused, and the panel says in one line where the
  picture then is, read back from the client: "Showdown's picture shows the start of turn 9." A choice inside a turn
  says so: "…; this choice came after Skarmory fainted." If the picture is elsewhere or could not be moved, the line
  says that instead ("Showdown's picture is at turn 7."); the panel never shows one turn beside another without
  saying so. Use Showdown's own replay buttons and the panel follows, to the first choice of the turn they show.
  After a reload, or once the battle's tab is closed, the look-back works alone and says so in one line.
- **Where the game comes from.** This browser keeps a compact copy of its last five finished games OF EACH PLACE (the
  real site, the demo page, a server of your own: a demo game never pushes out one of your own), and of one place no
  more than fit 12 MB together (a copy is about 40 KB a choice); so the look-back works after a reload and with the box
  off. The copies are apart from the room kept for games the box has not taken yet. The copy is made from what is
  saved, so a game that is NOT saved (a game that is not on Showdown, while "save other games too" is off) has no
  look-back and is not offered one; a test game has one from this browser's copy, never from the box. For an older game it asks the box; a box whose service is older than
  this add-on says "This game is on the box; looking back at it is available after the box's service is updated."
- **Places for the box's reports.** The first page has a place for a report on the whole game (`luck`) and each step
  one for a report on that choice (`turns`). A place is drawn only when the game's data from the box carries it. When the
  box has written a review of the game, the first page has a button that opens it, as plain text.

The home panel becomes the battle panel by itself when a battle starts, and comes back after it. It stands at the top
right; where it would meet Showdown's **Battle!** button, the format picker or the team picker (measured on the page, in
both clients; the older client's "Join lobby chat" button counts as one of them) it stands at the bottom right, and where it would meet them there too it is its title bar alone at the
first spot that meets none (it then still says "Ready" or not); it never covers them, nor, in the teambuilder, the part
one edits in (the first 676 px of its room: the panel stands beside it, or shrinks to its bar by itself), and lies below Showdown's own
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
| **Which battles** | Only ones you hold a seat in, ON SHOWDOWN: the page's host and the game connection's host both on Showdown's own list, `saved_games.SHOWDOWN_HOSTS` (`play.pokemonshowdown.com` for the page, `sim3.psim.us` for the game, from Showdown's published client `config/config.js`, read 2026-12-25; `tables.json` carries the same list to the add-on, and a test holds them equal). A game anywhere else (a third-party server, a server of your own, the demo, or a Showdown that moved a host) is not saved: the panel's foot says, in grey, "not saved: not a game on Showdown", and "Ready" on such a page is amber. A battle you watch is never saved, nor the demo's Watch scene (those choices are not yours) |
| **The switch** | Settings, "Save my games to my box": on by default, and active only when a box address and token are set. The panel's foot says quietly "saving". Off stops recording at once |
| **Test games** | Settings, "Save other games too, as test games": OFF by default; for the bench and tests on the Mac. Games that are not on Showdown are then saved APART from yours in every way: their own keys in the browser's store, their own allowance there (4 MB; when it is full further test games are not recorded at all, and the foot says "not saved: test games fill their room in this browser"), their own trip to the box on `/v1/save/other` (yours go first and never wait for them), their own counts in every status (grey, never a fault of yours), and on the box their own folder, `GEN3AI_ASSIST_OTHER_GAMES_DIR` (default `~/.cache/gen3ai/chrome_addon/bench_games`). A box whose service is older (1.2.2: one route) answers that route 404, so test games then wait in the browser and can never reach your folder |
| **Browser first** | Each event is stored in the add-on's own store the moment it happens; at every turn the piece is closed, hashed and sent. A piece leaves the browser only when the box answers with the same sha256. With the box away, pieces wait (64 MB at most; then recording pauses and the panel says so; nothing held is dropped) |
| **A save that fails** | Never delays or stops advice: the battle does not wait for it, and no error of it reaches the battle |
| **Delete** | One game: delete its file (and its `.ask.json`, if there is one). All: empty the folder. In a browser: the settings page's button deletes the pieces still waiting there and the look-back copies of its last five games. Nothing else holds a copy |
| **Find a game** | `python -m main.assist game battle-gen3ou-12345` prints its file (the room id is never stored: the file's name starts with a hash of it keyed by the box's token). `--turn 12` prints that turn in words (`saved_games.describe_turn`), `--turn -1` every turn |
| **Ask about games** | `python -m main.assist.games` lists them; `show last` (or `live`, or an id) gives each decision in words: the position, our pick, yours, what we expected of them and what they did, the win estimate before and after; `--overrides`, `--swings 15`, `--unseen` and `--failed` narrow it. `check last` names the choices that could not work, yours and ours alike, by the rules of [`choice_rules.py`](choice_rules.py); a move that fails on the Pokemon that was in but fits a likely switch is listed apart, as a bet. It only reads, and works while the game runs (a turn behind). Games on our own servers need `--include-demo` (those saved since 1.4.1 are in the test games' folder: `--dir`); ids in `not_the_owners.txt` beside the games are left out, and `game_notes.json` there holds our notes on a game (`{"<id>": {"note": "…", "ignore_result": true}}`). A game you forfeited ends in "forfeit", never in a loss; one marked inconclusive (its last game mark, or `ignore_result` where it has none) is neither, and is counted beside the record with the win estimate when you left |

**On the box.** The service saves your games at `/v1/save` and test games at `/v1/save/other`, each into its own folder. A
second, tiny process does nothing else, so games are kept while the main service is down or being updated:
`python -m main.assist save --port 9372 --lan` (the same two routes; no model, no reader; the same token; 127.0.0.1 and the home
address only; every other route answers 404). The add-on tries port 9372 on the box's host first, then the box's own address,
each route remembering where it last worked. `--save-cap-gb` bounds your folder (default 5; the test games' folder 1); a full
folder refuses and the panel says so. **The box checks a NEW game itself** (its first piece, before anything is written): your
folder takes it only when its head says Showdown, both listed hosts in `settings.hosts`, or, from an add-on before 1.4.1 (no
hosts), `where: "public"`; hosts that are there but not both listed are refused even when it says public (`not_showdown`). The
test games' folder takes only a game that is NOT Showdown's (`showdown`). A game the folder already holds goes on as before,
and nothing changes for later pieces.

**The ladder set table** (`ladder_sets.py`, the data `data/ladder_sets_v1.json`, beside the service and never in the
add-on): the main service loads it at start and checks its sha256, refusing a file that differs (it then starts without
it, says why at start and in its hello, and the panel keeps the network's belief). `/v1/hello` says `sets` (its version,
sha256, days and whether the bench's flag is on) or `null`; the add-on asks only a box that says it. `/v1/sets` takes
`{"where": place, "mons": [{"species", "shown": [move ids]}]}` and answers one entry each, the moves the species can learn
and has not shown with their figures, or `null` for a game that is not on Showdown. The save-only service has no such
route, and an older box answers it 404, which the add-on takes quietly as "no table". `--set-table-for-test-servers`
(THE BENCH ONLY, off by default, printed at start) makes it answer for any game, and every such answer, and the saved
view, says test flag; the owner's unit file and scripts never carry it (a test holds that).

**Reading a game back** (the look-back): the main service, and only it, answers `/v1/game` with `{"game": "<game id>"}`.
The token as on every route; the id must be exactly a game's id (20 hex digits), so the request can name nothing but
that game's own file in the games folder, which is read through `saved_games.read_game` (every hash verified). It
writes nothing. The answer is `{"game", "lookback", "ask", "review"}`: the game's look-back copy (below), and the box's ONE
question about the game when a file `<game id>.ask.json` beside the game's file holds exactly
`{"id": "<at most 40 of a-z, 0-9, ->", "rqid": <the request it is about>, "text": "<at most 300 characters>"}`; a file
that is missing, unreadable or shaped otherwise is no question (`null`), and never an error. `review` is the box's written
review of the game, `insights/summaries/<game id>.txt` beside the games folder, as plain text of at most 6,000 characters
(a longer one is cut at the end of a line and says so), or `null`.

**The format** (`gen3ai-owner-game`, version 1; `saved_games.read_game` verifies and reads it). JSON Lines. A line is a piece
header (`piece`, `turn`, `events`, `bytes`, `sha256`, `prev`: the hash of the piece before) followed by that piece's events, one
a line, numbered by `seq` from 0 over the whole game:

| `k` | What |
|---|---|
| `head` | our seat and name, `where` (`public`: Showdown, both hosts listed; `demo`: the demo's page; `local`: a server of ours; `other`: anything else), rated, the packed team as the client sent it (or `null`: never a guess), the model (id, sha256), the versions (add-on, format, reader and calculation build, sets, the box's reader), the settings as they were when the game STARTED (`settings`: the view at a decision is `screen.panel` / `decision.panel`), and in them, from 1.4.1, `settings.hosts`: `{page, server}`, the page's host and the game connection's host, host names only (never a port, a path or the room; `null` when not known). They sit inside `settings` because the 1.2.2 box refuses a head key it does not know. Again after a reload (`rejoin`) |
| `in` | one server message: `lines` (the kept lines in order, the bare divider line included), `n` (how many it had), `dropped` (`{at, kind}` for each line not kept, so the grouping can be rebuilt), `t`, `conn` |
| `out` | one thing the client sent: `text` exactly (`/choose move 2\|38`, `/undo`; the real site sends the request id as its number, a dot and sixteen hex digits, `/choose switch 2\|2.fedcba9876543210`), `rqid` (the request's number: the part before the dot), `rqid_from` (`text`; `open`: the message named no request, so the open one; `unread`: its request id could not be read, so the open one). A click for a request that is no longer open is kept here and is no choice of the open decision |
| `advice` | the add-on's answer for a request: `frame` (the reader's row as its exact little-endian bytes in base64, mask, `tokens`), `out` (every array the network returned: `{dtype, n, b64}`), `probs` (the network's own figure for every legal action), `win`, `pick` (the first option SHOWN: the network's first choice among those that can happen), `net_pick` (its own first choice, only when a trap took that out or moved it down), the model; or why there is none |
| `shown` | what the panel was drawn from (picks, expected moves, damage lines with the sets they assume, warnings), each time it changed. Each opposing Pokemon's card says which source drew its set line, `setSource`: `{source: "ladder" \| "usage", why, n, guesses, days}` (the ladder table's answer; `test: true` when the box answered only because of its bench flag) or `{source: "network"}`; a game saved by 1.4.3 or before has none, and its look-back draws as it did then |
| `screen` | whether our pick could be seen (panel open, tab in front, guess-first not hiding it), and why not: `panel` (`full`, `simple`, `minimised`), `tab` (`visible`, `hidden`, or `null` when the page did not say); `outline`: what was drawn on Showdown's own buttons (`false`: nothing; `{pick, dashed, ranks: [[token, rank, dashed]]}`: the ring's token, or `null` when no button was ringed, and each rank shown; `null`: a page that does not say, before 1.3.0) |
| `decision` | a summary, derivable from the events before it: `choices` (each `stood`, `changed`, `cancelled` or `refused`), `seen` (a choice of the client's stood), `final` (its token), `pick`, `agreed`, how long the pick had been visible, and `panel` / `tab` / `outline` as the last `screen` event had them at the choice that stood (`null`: no choice stood, or nothing was written about the screen). `final` and every `token` are the reader's own tokens, the strings of `advice.frame.tokens` (`move thunderbolt`, `switch Flygon`). When no choice was seen (the timer chose, the page was not listening) `final` is `null` and `agreed` is `null`, never agreement; what the battle's own lines then show our side doing is `inferred`, marked as that |
| `end`, `gap` | the result (`result`: `win`, `loss` or `tie`; `turns`; `decisions`), `how` it came (`normal`, `forfeit`, `inactivity`: the timer or a disconnect) and `by` whom (`us`, `them`, `null`), all as the server said it. One exception, marked `said: false`: you forfeited and the room was closed before the server's result came back (the client's "Close after forfeiting"; a room that was left is sent nothing more), so the end is written from the forfeit your page sent: `loss`, `forfeit`, `us`. `gap`: a stretch that was not recorded and why |
| `mark` | your own taps. Every one has `on`, and may follow `end` (each mark after an end is a piece of its own). `on: "decision"` (a mark under one of Showdown's buttons, written from 1.4.5): `rqid`, `turn`, `mark` (`sure`, `unsure`, `testing`), `token` (the action the tap played). An untouched decision has no event and is never `sure`; the last one of a request counts, and `decision.mark` repeats it for the choice that stood (`null`: not marked). `on: "leave"`: the one button the add-on adds to Showdown's own forfeit popup, "Forfeit, mark inconclusive". `state: "intent"` with `turn`, `rqid` and `win` (the network's win estimate at that moment, `null` when there was none) is written, and stored, before that popup's own Forfeit button is pressed; `state: "void"` follows if the game then did not end by your forfeit and you played on. `on: "game"`: `mark: "inconclusive"`, `set` (`true` or `false`), `by` (`leave`: the game ended by your forfeit after an intent that was not void; `panel`: set or removed by hand after the game, in the battle panel, on the home panel's last game or on the look-back's first page), `offered` (why the mark could be offered: `forfeit`, your own; `inactivity`, your own timer or disconnect; `null` only on a mark from before 1.3.1, which offered it after any game), `turn`, `win` (the estimate when you left: the intent's, else the last advice's). Written after `end`; the last one counts (`saved_games.inconclusive` is that rule) |
| `note` | your own words about one choice, typed in the look-back. Always after `end`, each in a piece of its own chained on the game's last piece (as a mark after the end). `on: "decision"`, `rqid` and `turn` (the request the choice answered, and its turn), `text` (exactly as typed, at most 500 characters; it may hold a name you typed), `why`: `reason` (typed at a choice of yours that was not our pick) or `answer` (to the box's question, with `asked: {id, text}`: the question as it was shown). The LAST note of a request counts, for each `why` (an answer: for each question's id), and an empty `text` takes it back (`saved_games.notes` is that rule for the reasons) |

**After a game ends** this browser keeps one small record of it for 30 days (`done:<game id>` in the add-on's store): the
number of the next piece, the last piece's sha256, the number of the next event, the turn, how it ended, the win estimate
it was left at, whether it is marked, where it was played, and `kind: "other"` for a test game (whose mark or note then
goes the test games' way). No line of the battle and no name is in it. A mark after the end is written from that record
(`extension/save.js` `markEnded`, and `noteEnded` for a note), so it does not need the game in memory.

**The look-back copy.** For its last five finished games this browser also keeps a compact copy (`look:<game id>` in
the same store), made from the very events of each piece as it is closed, so with the other player's name already
replaced. `saved_games.lookback` makes the same from a game's file, and `/v1/game` answers it:
`{"v": 1, "game", "head": {where, side, rated, addon, model}, "end": the end event or null, "marks": the game and leave
marks, "steps": [...]}`, one step for each CHOICE (each `decision` event): `{"rqid", "turn", "shown": the view of the
last shown event of that request or null, "advice": {status, why, win, pick, net_pick, probs} or null, "decision": the
decision event, "marks", "notes", "lines": the battle's kept lines after that request up to the next choice's}`. It
holds nothing the saved game does not: no row of the reader, no array of the network, no request, nothing the page
sent. The two makers are held equal on one recorded game (`testdata/lookback_fixture.json`).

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

**The controls of Showdown's that the add-on presses: two, each on your own click.** First, a mark ("sure", "unsure",
"testing") presses Showdown's own button above it, once, and then has the mark saved. It presses only the button that
stands for that mark's move or switch in the request that is open at the moment of the click (the page hook writes that
request's number on the page as `data-gen3ai-rq` before Showdown itself has the message): a click as the turn changes plays
nothing for the new turn and says so. A script's click does nothing, and a double click plays once.

Second, the forfeit. When Showdown's own forfeit popup opens for a battle you are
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

**The one thing of Showdown's that the add-on moves.** In the look-back, a step also puts Showdown's own picture of that
battle at the start of the step's turn. That is one small file, `extension/picture.js`, beside `press.js` the only other
one that acts on the client at all, and it acts only on a battle that is OVER: the battle's own lines must hold its
result, and the client itself must say that nothing is asked of you any more (the newer client holds no request; the
older client's room says the battle ended), looked at again before and after every step. On such a battle it calls
the client's own pause and its own "go to turn", waits, and reads back where the picture is; the panel says that, never
what it hoped for. It presses nothing, sends and receives nothing, creates nothing, never reaches a moment inside a
turn, and cannot touch a battle that is running: there it answers "not finished" and calls nothing. It runs in the
page's own world, as it must to reach the client's battle, and talks to the add-on over a channel of its own on which
it can be told four things: where is the picture, go to the start of a turn, watch it, stop watching
(`extension_test.py` holds that no other file names those functions, and that this one names no others;
`js_tests/picture.test.mjs` plays each case). Nothing here saves the picture anywhere, and the add-on shows no viewer
of saved games inside Showdown's page: Showdown's own "Upload and share replay" button stays the only way a game of
yours is ever published, and only by your own click.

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
`extension/advice.js` puts those answers on the network's rows ONCE, in the core (`extension/present.js`: one decision from the
network's answer to what is drawn and the saved `advice` event), and the panel, the saved game and the marks read that one object; `extension/numbers.js` words them and `panel.js` draws them. The calculation reads the battle in a reader instance of its own,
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
- The marks: `js_tests/press.test.mjs` (`ChoiceMarks`: a script's click, a double click, a click as the turn changes, a button
  that is gone), `js_tests/hook.test.mjs` (the open request's number), `marksOf` in `e2e/buttons.mjs` (both clients' markup at
  1 and 1.3: nothing shifts, every distance, every word fits, the strip, the setting, low windows) and the bench's marks scene.
- `js_tests/split.test.mjs`, the second half of `e2e/buttons.mjs` and the bench's split scene: your own size for the battle
  (`split.js`). The rule is plain arithmetic (`Gen3Split.largest`, `scaleFor`, `classOf`, `fits`, `decide`: the limits,
  the size classes, what is remembered, when nothing is applied); `e2e/buttons.mjs` puts the stylesheet over both clients'
  own markup of a battle room at 0.8, 1.3 and the largest (the battle side and the log's edge, the room between the buttons
  at the client's sizes times the scale, the ring round the right button, a real click at every button's centre and
  corners reaching it, the line dragged and double-clicked, pages it must leave alone).
- `js_tests/press.test.mjs`: `press.js` on a stand-in for the page built from both public clients' own popup markup: a script's
  click does nothing, a double click presses once, nothing is pressed unless the mark was stored, the mark is saved for the
  battle the popup is about or no button is added, and nothing that differs from the client's forfeit popup gets one.
- THE LADDER SET TABLE: `ladder_sets_test.py` (the hand-over's golden figures, the usage prior equal to the network's own
  `move_prior_probs` for every species of the table, the hash, public only and the bench's flag, off by default and in no
  unit file of the owner's); `extension/setsource.js` asks the box and puts its answer on the decoder's card as `setSource`
  beside the network's `guesses`, and `numbers.js` `believed` is THE ONE PLACE that decides which of the two the panel,
  `advice.js` and `calc.js` read; `js_tests/sets.test.mjs` (the labels in each situation, the thresholds on the new
  figure, the rare mark, an old box, no box, a slow answer, public only); `js_tests/sets_identity.mjs`, run by
  `extension_test.py` over the recorded decisions of `testdata/readout.npz` with the table on and off: the network's part
  and the saved `advice` events byte for byte equal. The bench's `sets` scene (below) shows it in a real client.
- `js_tests/advice.test.mjs`: the network's percentages are never changed; what cannot happen is taken out with its share
  stated; what probably cannot is marked and stands below what can.
- `js_tests/cases.mjs` over `testdata/cases/`: every defect a real game showed, as a short battle recorded from the simulator
  (`e2e/make_case.mjs` from the scripts in `e2e/cases/`) with what the panel must say where it went wrong. A new defect gets a new case;
  the suite re-makes every record from its script and holds the two equal.
- `js_tests/numbers.test.mjs`, `js_tests/panel.test.mjs`, `js_tests/hook.test.mjs`: the words, the assumed sets, what the decision
  (the part of the panel that never scrolls) and the reference each hold, where the panel goes, and that no page but the
  Watch scene can send.
- `js_tests/lookback.test.mjs`: the look-back. `extension/lookback.js` holds the copy's maker and every sentence (a plain
  script the pages load, imported by the core through `save.js`: events in, plain data out; it reads no page and asks
  nothing), `panel.js` draws it, `content.js` holds the picture's channel, and the core answers the game (`look`) and
  saves a note (`note`). `js_tests/lookback_game.mjs` records one small game with the add-on's own saver, with every
  kind of choice, into `testdata/lookback_fixture.json`; the test holds the saver's kept copy, the maker and the file
  equal, and `saved_games_test.py` holds the box's maker and its `/v1/game` route to the same file (a wrong token, an id
  that is not one, a path, a game that is not there, the question passed on or ignored, nothing written). On a stand-in
  page where every means of a calculation, a decoder or a call to the box is a trap, the test steps through the game:
  a step is drawn from the last shown data of its request and from nothing else; "You chose" in every case; the
  first page's counts; a report's place only with its key; a note's shape, chained after the end from the stored
  record; the picture's line for every answer; following Showdown's own controls; closing by itself.
- `js_tests/picture.test.mjs`: `picture.js` on stand-ins for both clients' battle rooms: a battle that is not finished is
  never touched, a finished one is paused before it is moved, a seek is waited for, and the answer is "ok" only when the
  picture is paused at exactly that turn's first line.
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
Showdown server (the guarded starter's, as the demo's: its state in `WORK/showdown`) and service on 127.0.0.1 and the forwarder that lets the test browser reach the service as 127.0.0.3, plays
THAT zip in every scene below, and stops what it started by PID. Verdicts land in `WORK/logs`, screenshots in
`WORK/shots/<version>/<scene>`: look at them before a build is published. Its teams are `e2e/fixtures/`.
**Every bench game is a test game** (our own server is not Showdown): `configure` in `e2e/lib.mjs` switches "save other
games too" on, the run's service keeps the games in `WORK/other_games` (`GEN3AI_ASSIST_OTHER_GAMES_DIR`), and the scenes
read them back from there. A standing check: `WORK/owner_games`, where the run's service would put the owner's games, must
be empty at the start (else the run refuses) and at the end (else it fails). The `notsaved` scene, on both clients, plays
with the setting off as the add-on comes: the foot says "not saved: not a game on Showdown" in grey, "Ready" on the home
screen is amber with its line, and nothing of the game is in either folder or in the browser's store. The real site cannot
be played: that a game there is saved to `/v1/save` exactly as before, its head with the two hosts, is proven by unit
tests with Showdown's host names (`js_tests/hosts.test.mjs`).

The browser runs need Playwright in a directory of its own (never the repo or the shared environment) and a local
Showdown server. `e2e/bench.mjs` loads the add-on as packed (the unzipped zip) and plays whole battles by hand, as a person
would, against our own scripted opponent, counting every choice on the socket against its own, and checks at every decision
that our pick and their expected action are on screen without scrolling, and that the panel's box meets neither the battle
picture nor its controls (`.battle` and `.battle-controls` of the battle's room, measured in the page; nor another add-on's
panel) and has the columns the free width calls for (late in a game also on a tall and a short window and at the sizes a
125 % and a 150 % zoom give the page). It leaves screenshots; look at them. `ASSIST_BESIDE` loads another add-on beside
ours (`e2e/lib.mjs`). The page sends the request id of every
choice as the real site does (a dot and random text after the number, taken off again before our server): `e2e/lib.mjs`.
A scene that does not come to what it is named for FAILS and says NOT REACHED; it never passes: the words or the case it
needs (its `need` and `reach` options), the seat and the place of the network as the saved game has them, both trapping abilities, the
other add-on on the page beside ours, the steps that need the battle still going, a list of scenes none of which exists. A
saved game is read only when it began in that very scene: our own server numbers its rooms from 1 at each start, so a
folder kept from an earlier run holds other games of the same room ids.
The bench can drive the Preact client (`/preactalpha`) instead of the site's own page; its forfeit scene plays "Forfeit, mark
inconclusive" with real mouse clicks on either (one battle, a plain forfeit and the after-game mark, two battles at once) and
reads the saved games back; its split scene, on either client in the owner's window (2560 x 1392, the Lobby open),
drags the line with the mouse to 1.3, to the largest and to 0.8 and at each clicks every move and switch button at its
centre and corners (each choice held back from the server and taken back with the client's own Cancel, then a turn
played with a real click), with the ring, the ranks and the panel off the battle checked at each of those decisions, the
client's tooltip and forfeit popup in place, the double click, the ratio again after a reload and the setting; its marks
scene, on either client in the same window, plays one decision each by a mark in the strip, under a button, by a double
click, at 1.5 times the size, on a switch, with the client's own button instead and with the setting off, and reads each
decision's mark, or none, back from the saved game; its views scene, what a saved game says was on screen (and its head's two hosts, as Chrome
gave them); its sets scene, on either client, against a service of its own started WITH `--set-table-for-test-servers`
(`run_all.sh` starts and stops it by PID; the run's shared service never has the flag): "counted from ladder games (test
flag)" under an opposing Pokemon once it has shown a move, its guesses with the figures the service itself gives for the
same species and shown moves, and the saved view saying the source and the test flag (NOT REACHED when that never
appears); its home scene, on either client, the
home panel: "Ready" from real checks against the run's own service, the Battle button and the two pickers never met at
three window sizes (and the panel moved where the top right is taken), nothing of the teambuilder under it (its list, a
new team, the search for a Pokemon, at three widths with the side room closed or gone), a wrong token's line and "Ready" again with no
reload, the battle panel taking over and giving way, the last game's mark set and removed (at once, after the add-on's
core restarted, after a reload), and "reload this page" once the add-on was reloaded under the page (the options are in
the header of `e2e/bench.mjs`). The helpers refuse a box address on
whose host the owner's save port listens. At every decision the bench and the proof also read what is on the client's own buttons from outside the add-on: the ring
is on the button of the panel's first pick, the ranks are the panel's first picks, and both are gone once the choice is made.
Its look-back scene, on either client, plays a game with real faints to its end by the panel's LAST pick (our Pokemon
faint and are replaced), opens the look-back from the after-game panel, steps through every choice with the buttons and
back with the arrow keys, and at every step reads the client's OWN "Turn N" badge: it shows the step's turn, or the
panel says in words that the choice came inside that turn; "Next disagreement" and a click on the win line land on the
right choice; the dot on that line is dragged over every choice with the mouse and again with a finger (the text of each on
the way, the client's own badge moving only at a rest and at the letting go, timed; the panel standing still, nothing
selected, a click, Escape and the keys after it; NOT REACHED when it did not get there); the client's own replay button is pressed once and the panel follows; a reason is typed (nothing of it
reaches Showdown's chat box) and read back from the saved game on the box; the battle's room is closed and the panel
carries on alone; the page is loaded again and the look-back opens from the Ready panel's last game; a new battle
starts while the dot is being dragged and it closes by itself. The frames the page sent are counted in each stretch of looking back: none.
`e2e/fit.mjs` needs no server: the panel's own code in a real Chromium, on a stand-in page with a battle and controls of the
real sizes, drawn from the fullest decision the add-on can produce: at every one of those sizes the decision must fit
without scrolling, the panel must meet neither the battle nor a stand-in for Showdex's panel, and have two columns exactly
where the rule says; then a window with no room, a drag and the double click that undoes it, and the owner's window: 2560 x 1392 with the
Lobby open (the place over the Lobby, resizing by a side and a corner, a drop over the buttons moved onto the log's column,
a second one left alone and remembered, the snap to the column, the least size, the page changing under a chosen place,
and no click reaching the page beneath a drag); then the look-back at the same sizes (the line's height, the decision
complete, the dot dragged by mouse and by finger, also in a panel the person put elsewhere). The rule itself is
`Gen3Panel.place` in `extension/panel.js` (arithmetic on boxes; `js_tests/panel.test.mjs` sweeps it). `e2e/finished.mjs` leaves a finished battle open in its tab (the client's own forfeit, the room kept) and holds
that Home then shows "Ready" with the last game and the battle's tab the finished game again, on both clients.
`e2e/demo.mjs` plays the
demo page's three scenes (Autoplay must be there in Watch and nowhere else); `e2e/proof.mjs` holds the hand-clicked scenarios
(a reload mid-battle, guess-first, the halt, a new best model); `e2e/live_parity.py` and `e2e/parity.mjs` compare rows with
`main.live.client`'s.
