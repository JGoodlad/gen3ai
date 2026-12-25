# Ladder readiness — what it takes to put OUR model on the public gen3ou ladder

**Audited 2026-08-23.** The owner's permanent constraint is "we must be able to play online
on the ladder in the future". Nobody had ever laddered this project's model, so nothing in
that path had ever been exercised. This is the honest gap list: what WORKS, what was FIXED
in this pass, and what is SIZED because it is a day or more.

The external milestone is Metamon's published gen3ou result — **~Elo 1511 / GXE 64 / 83rd
percentile** (the GXE→Elo conversion and its caveats are in
[`metamon_replay_feasibility.md`](metamon_replay_feasibility.md) § *GXE 64 in ladder-Elo
terms*; the 1511 is a median over a 1490–1560 band, so treat it as a target region). This
document is about the PLUMBING to get a rated game at all; it says nothing about whether we
would win it.

---

## 2026-12-25 — the public server's gen 3 against the pin: what changed, what the reader reads, what it cannot

The public server runs Showdown master; everything of ours (simulator, model, training rows) is the pin
`e0551883` (2026-05-09). This section is the record of master `54ec6f08` (2026-12-24) against the pin for a gen 3 OU
singles battle. The regular check that keeps it current is `designs/ops/ladder_drift_regular.md`.

**How it was measured.** (1) The scan on the 200 newest public replays. (2) A source review of the 574 upstream
commits, each claim checked by running the same scripted battle on both simulators, plus 5,300 differential fuzz
battles (same teams and policy on both). (3) `main.live.sim_scan`: each simulator plays random legal teams and the
live reader reads every game from both seats as a client would, its reading compared with the simulator's state at
every decision. (4) The source census (`main.live.source_census`): every keyword, tag, text and handler gen 3
executes, pin against master. Frequencies below are the share of the 406,590 banked public gen3ou replays (to
2026-12-22) in which the trigger appears at all.

### What the reader was taught (five fixes, none a training-input change)

| what master does | what the reader did | fix |
|---|---|---|
| names a calling move in full: `[from] move: Sleep Talk` (2026-11-10) | REFUSED Mirror Move and Assist, and a move called by a called move | `1f748aaea` |
| charges the CALLER one more PP when the called move is aimed at a Pressure Pokemon (2026-10-01) | read the opponent's caller PP one too high per such call | `0b0b83c28` |
| lets a knocked-off Pokemon take a new item and strips it at every switch-in, with only a hint (2026-10-09) | kept the item for the rest of the battle | `897682bed` |
| allows six e-Reader berries (2026-12-22) | the ENCODER refused every decision once a Pokemon held one | `d0c83d6d4` (encoded as an item of unknown identity; the view keeps the name) |
| still writes Magic Coat, Snatch and Pursuit bare | would have refused their full-name spelling | `a57f3d702` (hardening) |

### The rules that differ (the simulator, the damage view and the model are still the pin's)

| rule | the pin | master | games with the trigger | the damage view | the model's advice |
|---|---|---|---|---|---|
| Pressure and a called move (`9b5c760fc`) | Sleep Talk, Metronome etc. pay no extra PP | the caller pays one more PP per call aimed at a Pressure Pokemon | called moves: 3.75 %; it bites when the target is Zapdos, Suicune, Raikou, Aerodactyl, Dusclops or Moltres | none | expects Sleep Talk to last twice as long against Pressure: PP-stall lines are misjudged |
| Knock Off (`41898849e`) | a knocked-off Pokemon can never hold an item again; Trick into it fails | it can take one (Trick, Thief, Covet) and loses it at each switch-in; no hint on the Knock Off itself | Knock Off: 4.30 %; the new-item case: 16 games (0.004 %) | wrong only through the item that now exists (a tricked Choice Band) | expects the Pokemon to stay item-less and Trick into it to fail |
| Encore (`477b52cd0`) | lasts one turn longer when its user moved after the target | no extra turn | Encore: 0.78 % | none | expects one more locked turn (setting up on an encored foe) |
| White Herb (`437926906`) | restores after the holder's move when a switch-in Intimidate lowered it | restores at once, before the move | White Herb used: 0.44 % (the Intimidate case is a part of it) | that turn's physical hit is at +0, the view says -1 | minor |
| two replacements after a double KO (`437926906`) | both switch lines, then Spikes and abilities in Speed order | each switch-in takes Spikes and fires its weather ability at once; Intimidate and Trace after both | Explosion or Self-Destruct: 45.3 %; a double KO is a part of it; the STATE differs only when a replacement dies to Spikes | only through that Intimidate | negligible |
| Pursuit KO into Destiny Bond, pursuer the last Pokemon (`437926906`) | the game ends at once | the target's replacement enters first (Spikes can make it a tie) | Pursuit on a switch: 3.51 %; this case: not seen | none | none in practice |
| e-Reader berries (`7a11af514`) | not items | six legal held items: cure poison / burn / freeze / confusion / attraction, restore lowered stats | 0 games named one (the corpus ends on the day it landed) | a cured burn or a restored Attack is not modelled | never saw them; told "item unknown" |
| Quick Claw (`80a26ec25`) | legal | banned in gen 3 OU | — | none | opponents no longer carry it (`format_spec` already says so) |
| the random-number stream (`437926906`, `477b52cd0`) | — | tie-break draws happen at other moments | — | none | none; it matters only for seed-for-seed parity of a future port |

Message-only changes, all read: the recoil line lost `[of]` (8.67 % of games); lead abilities announce by ability
priority at turn 0; Destiny Bond and Grudge announce before the faint line; a Future Sight or Doom Desire KO faints
after `|upkeep|`; the Pursuit hint moved after the faint line; the silent Attract-end line moved; Hyper Cutter's
`-fail` names the stat by id; one new `|rule|` line (Version Camouflage Clause Mod); "Pokémon" became "Pokemon" in two
rule lines and the Sleep Clause hint; a default forfeit reads "was made to forfeit". Checked and unchanged: the request
JSON (fields, order, force-switch sequencing), Truant, sleep turns, every recoil and Struggle number, Future Sight
against Protect and Endure, what the Sleep and Freeze clauses block.

### Where the reading is wrong on BOTH engines (found by the truth comparison; not drift, not changed)

Fixing one changes what the network is fed. Each is excluded from `sim_scan`'s comparison by an exact rule
(`KNOWN_GAPS`). None is worth a change to the inputs on its frequency (ruling, 2026-12-25); **Transform under
Pressure and Stockpile are the candidates for the next time the inputs change.**

| gap | games with the trigger |
|---|---|
| Skill Swap / Role Play: the swap with an unseen ability is not applied, and an announced swapped ability is kept after a switch | 0.050 % / 0.002 % |
| Transform: the copy's ability is never named, so a copied Pressure is not charged | Transform: 0.32 % (a Pressure target is a part of it) |
| Snatch stealing from a Pressure Pokemon costs one more PP | a move snatched: 0.043 % |
| Grudge empties the move that knocked its user out; the reading keeps the PP | 0.014 % |
| Stockpile is never ended by Spit Up or Swallow | 0.003 % |
| Sketch's permanent replacement is not read | Sketch used: 0.004 % |
| an item used inside the Thief or Covet that announces it (a stolen White Herb) is read as held | 1 game |
| Destiny Bond or Rage outlives a turn its holder lost to sleep, paralysis or a flinch | Destiny Bond: 3.37 %, Rage: 0.007 % (the lost turn is a part of it; 4 of about 390,000 decisions in random play) |

### What was compared and found equal (reader against simulator, both seats)

Pin: 5,000 games, 742,490 decisions. Master `54ec6f08`: 5,000 games, 741,076 decisions (1,500 of them with teams built
from master's own item list). No refusal; every non-wait request opened exactly one decision at the simulator's
turn, the "[Unavailable choice]" refusal and its corrected request included (Arena Trap, Imprison); the reader's
choices were the request's; and the reading equalled the simulator's state in: our HP, status, item, active, the
active's PP and stat stages; their active's species, shown HP, status, stat stages, shown moves' PP, a revealed item
or ability; their bench's shown HP, status and revealed item; each compared volatile up or not on both sides
(Substitute among them: no disagreement; in the 7,000 games counted for it, it was up at 62,664 of 2,046,259
comparisons), the Perish and Stockpile counts; weather,
hazards, screens and each screen's turns left. The reader holds no Substitute HP and no hidden-length clock, so
those are yes-or-no comparisons.

### The acceptance run: the add-on on a local server running master `54ec6f08`

The owner's test ("host it locally that is sufficient"). Nothing connected to the public site: the page was the
client copy cached on the box (fetched 2026-12-24), Chromium resolved nothing but loopback, and the server's own
outbound attempts were refused (below).

- **Browser** (headless Chromium, the packaged add-on 1.1.0, one game at a time): 21 games, all finished; advice
  was never withheld, no halt, no page error but the client's audio, no outside request. Box mode (the fixed Rust
  reader): 11 watch games on Autoplay, one played by clicks with a mid-game reload, one guess game. In-browser mode
  (the zip's OLD WebAssembly reader): 6 watch, one play, one guess; none of these games printed Mirror Move, Assist,
  Metronome or Nature Power, so they do not show the old reader safe.
- **Without a browser** (`main.live.master_series` and a timer / forfeit driver): 260 battles, 12,870 of our decisions
  in the two series, 179,034 lines fed to the reader, 0 refusals, 0 halts; 719 of 719 pool teams valid under
  master's validator. Seen: Explosion 230, Self-Destruct 20, Baton Pass 41, forfeits 6, `|inactive|` 158, a loss to
  inactivity, one tie, the trapped-switch refusal 17 times. Not seen: a sleep or freeze clause message (the
  generated games and the replays cover them), a one-hit-KO move (banned), a rated game, chat, spectators, a reconnect.
- **FINDING: a local server phones out.** See `designs/rust_sim/live_reader.md` "Limits": 62 attempts over 6 server
  starts, all refused by the run's own preload. The pinned server carries the same code.

**The limit of all of it:** this is what master's CODE prints. The commit the public site runs is not visible; the
newest change that public replays can confirm is the called-move tag of 2026-11-10 (the e-Reader berries of
2026-12-22 have not appeared in a banked or scanned replay).

## 2026-10-09 — `--mode ladder` allowed for users, at concurrency 1, never for our agents without the owner

Owner: "Yes, allow mode ladder, just never for our agents without my explicit approval, and we would only ever do it
at concurrency 1." The 2026-10-07 section's "`--mode ladder` is REFUSED" is superseded; everything else there stands.
The policy lives in `src/main/ladder_guard.py`; `LiveClient.ladder` (`main.live.client`) is the only code that sends
`/search`, and it re-runs the guards before EVERY search.

- **Concurrency 1, fixed.** A constant, not a flag: `--concurrency` is refused with the reason; the next `/search` is
  queued only after the previous battle ended; a second live battle room (the account also playing elsewhere) stops the
  session.
- **The T28 halt** refuses to start, as for every live entry point.
- **The drift gate is enforced, not advised.** `ladder_drift_scan` writes `~/.local/state/gen3ai/ladder_drift_green.json`
  (`$GEN3AI_LADDER_DRIFT_FILE`); the ladder needs the LATEST record to be a green for the session's format from the last
  2 days. Only a FULL scan records a green (fresh download, freshly pulled Showdown master, all four checks, >= 60
  replays; not `--offline` / `--showdown` / `--no-effects` / `--no-format-spec`); any scan that finds drift records it.
- **Agents need the owner's token.** Claude Code's `CLAUDECODE` / `CLAUDE_CODE_ENTRYPOINT` / `CLAUDE_CODE_SESSION_ID`,
  in the process's environment or any ancestor's (`/proc/<pid>/environ`, so `env -u CLAUDECODE` does not escape), make a
  session an agent's; it then refuses unless `~/.local/state/gen3ai/ladder_owner_approval.json`
  (`$GEN3AI_LADDER_APPROVAL_FILE`) holds a `purpose`, an `expires` at most 24 h ahead and the Showdown BOT-REGISTRY
  registration (`"bot_registered": true` plus the registered `"account"`, which must be the session's account; Smogon
  policy 2026-10-09, T63), written BY THE OWNER. Agents never create it.
- **Honest limits.** The agent guard is a tripwire, not a security boundary (a process on a box without `/proc` that
  clears its markers, or an agent that writes the token itself, is not stopped). The `/search` path (`/utm`, `/search
  <format>`, `|updatesearch|`, the match's `|init|battle`, `/cancelsearch` on a timeout, a popup read as the server's
  refusal) was built and tested against FAKE sockets only: it has not run against a Showdown server, local or public,
  and the ladder-only room lines (`|rated|`, `|askreg|`, the six-field `|player|`) are classified in the Rust schema but
  have never been read from a live ladder room. A first validation (a local master-built Node server, two of our own
  clients searching, owner-approved) is the next step before anyone relies on it. Official login through `--proxy` is
  still unbuilt (`LiveClient._official_assertion`).

---

## 2026-10-07 — live play moved onto the Rust stack (poke-env retirement P4) and the T28 halt

**Read this before the 2026-08-23 audit below: it changes what "the client" is.** `main.play` now plays through
`main.live` (`--client rust`, the default): a thin websocket client over the `live_reader` session, which reads the
server's stream through the SAME parse chain training's rows come from (`pokesim::side_reader`;
[`designs/rust_sim/live_reader.md`](../rust_sim/live_reader.md)). poke-env's parse, its state tracker and the Python
encoder are no longer on our live path (`--client poke-env` keeps the legacy `RLPlayer` for `main.anchors` until P3).

- **The gates** ([`designs/research_state/measurements/pokeenv_p4_live_2026-10-07/`](measurements/pokeenv_p4_live_2026-10-07/)): (a) live rows == training rows on 2,224 battles /
  318,465 decisions, 0 differences; (b) the 376,410-replay corpus reads from both seats through the Rust reader with
  0 unclassified refusals and 0 encoder failures (1 spectator-only refusal, root-caused: a seat renamed mid-battle);
  (c) 315 games against a LOCAL Node Showdown built from MASTER (`51ad80fa`) — scripted bots, Metamon `SmallRL`,
  self-vs-self, the shadow peer — with 0 T28 halts; (d) 16,523 shadow decisions against the poke-env client, 0
  differences. (a), (c) and (d) ran on both sides of the X5 version break (2761- and 2845-dim rows).
- **T28 (owner 2026-10-07): a parse panic HALTS ALL PLAY.** Exit `FATAL_LIVE_PARSE` (7), a durable marker
  (`python -m main.live.halt status`), every live entry point refuses to start past it, cleared only by
  `python -m main.live.halt clear --fixed-by <commit>` (an ancestor of HEAD that touches a test file).
- **Respect, in code:** `--mode ladder` is REFUSED (the campaign is deferred; *superseded 2026-10-09, above*); `--server official` is refused unless
  `--public-acceptance` names two accounts in `$PS_OWN_ACCOUNTS` and `--proxy` is set; the client's outgoing traffic
  is a declared command set with no chat, no PM and no `/search`; accept mode IGNORES (never rejects) a challenge
  from anyone but the named opponent.
- **What this changes below:** the drift risk is now the RUST reader's (`main.live.replay_scan` is its drift scan; an
  unknown keyword or an unclassified effect is a T28 halt, never a lost game on the timer). The no-reconnect gap is
  now deliberate inside a battle: a rejoined room replays its log without our own choice notes, so its tracker rows
  could not be the training rows — the client ends the run instead. The public login (`action.php` assertion) is
  built but NEVER run, and a proxy-capable login client is not built (the gated acceptance needs it).

---

## Verdict

**~2–3 days of work from a first rated game, and none of it is architectural.** The model
plays a real websocket ladder game today. The three genuine gaps are an account, a
reconnect loop, and a session runner. There is no protocol wall and no latency wall — both
were measured, not assumed.

The single biggest gap is **no reconnect** (poke-env has none, at any layer), and the
ladder's disconnection timer is 60 s. Everything else is smaller than it looked going in.

---

## The measurements

Two things this audit set out to find turned out to be non-problems, and both had been
argued about from first principles before anyone measured them.

### Protocol drift: ZERO, measured over a real ladder corpus

`agents.battle.battle_event.classify` raises `UnknownMessageType` on any keyword it does not
know — a deliberate tripwire (`src/agents/battle/battle_event.py:616`). That is correct for
a closed local sim and *potentially fatal* on the open public server: the raise kills the
parse task, no choice is ever sent, and the battle is lost on the timer. Our
`deps/pokemon-showdown` is pinned at a 2026-05-09 commit; the public server runs master.

So it was measured. `src/main/ladder_drift_scan.py` (new, this pass) pulls real gen3ou games
from the public replay archive — read-only HTTP, no account, no websocket — and runs each one
through a real `Gen3Battle`, both as a keyword census and as a full structural parse.

| | result |
|---|---|
| replays scanned | **59** (one day's public gen3ou uploads) |
| protocol lines | **20 589** |
| distinct keywords | **53** |
| unclassified (would raise `UnknownMessageType`) | **0** |
| non-gen3 mechanics (would raise `UnsupportedMessageType`) | **0** |
| structurally clean through `Gen3Battle.parse_message` | **59 / 59** |

The census includes every line a rated game adds and a local sim does not: `inactive` (379 —
the ladder timer is *busy*), `rated` (42), `raw` (80 — the rating-change block), `c` (193 —
chat), `j`/`l`/`n` (spectators). All classified, all CONTROL/COSMETIC, none reaching the obs.

⚠️ **This is a reading of one day's ladder, not a proof about every future one.** Re-run the
scan before going live; that is what it is for.

### The keyword gate was blind to the ENCODER (closed 2026-09-24)

A known keyword can still carry an effect the observation encoder has never classified.
`|-activate|<mon>|move: Heal Bell` is one: `-activate` is classified, but poke-env records Heal Bell
in `mon.effects`, and `gen3_effects.encode_volatiles` RAISED on `healbell`. The belief-calibration
read found this on Metamon teams, and it would have lost a live game on the timer. It is not rare.
**14,565 of the 376,410 human gen3ou logs (3.9%) contain a Heal Bell `-activate`.**

What changed:

- **The class is derived from source.** `src/agents/observation/gen3_effect_sources.py` scans every
  `-start` / `-activate` / `-singleturn` / `-singlemove` the gen3 format executes, and runs each one
  on a real `Gen3Battle`. Every effect id the result can put in front of the encoder is classified,
  with the reason (`observation/CLAUDE.md` has the table).
- **`ladder_drift_scan` gained two ENCODER checks:**
  - It re-runs that derivation against a sparse clone of Showdown **master**.
  - It pushes every replayed effect and `|cant|` reason through the encoder.

**Measured 2026-09-24:**

| Check | Result |
|---|---|
| Master `a5df8274`, encoder (source) | 67 derived ids, all classified |
| 200 public replays | 83,051 lines, 57 keywords, 200/200 structurally clean |
| Encoder (replayed), same 200 replays | 3,484 encodes, 0 failures |

A seeded sample of 20,000 human logs raised **6** encoder failures, and they were the one known
case. **Mud Sport and Water Sport are still OPEN, pending the owner.** They're persistent volatiles
with no obs slot, and poke-env has no `Effect` member for them. The only correct fix changes the
layout. They appear in 48 of 376,410 human logs (0.013%), and **such a game would still crash**.

Other live-crash classes the same runs found. These are not encoder classes. They're reported in
the backlog, not fixed:

| Crash | Where | Rate |
|---|---|---|
| poke-env `Unhandled move message format` on a Metronome-called move (`|move|…|[from] Metronome` with a self target) — **FIXED by class, see below** | Metamon node smoke | 2 of 710 battles |
| (same) | human sample | 4 of 20,000 logs |
| `KeyError: SideCondition.SPIKES` in `side_end` | human sample | 4 of 20,000 |
| an unclassified `|N|` keyword | human sample | 3 |
| a spectator-side `p2's team already has 6 pokemons` | human sample | 3 |

### Called moves: the Metronome crash, fixed by class (2026-09-24)

gen3 announces a move that another move called as `|move|<user>|<called>|<target>|[from] <Caller>`,
with the caller's BARE name, and may append `[still]`, `[miss]` (once or twice) or `[notarget]`.
poke-env knew only the modern `[from]move: Metronome` spelling. So every Metronome, Assist and Nature
Power call crashed the parse, and a live game would have been lost on the timer. The whole class was
enumerated by PLAYING the real gen3 sim (`src/rust_sim/harness/probe_called_move_shapes.js`: 1,500
battles, 25,419 sourced `|move|` lines, 31 distinct shapes across nine sources). Each shape is pinned,
and the pins fail on the old parser. poke-env and the Rust core's reading now handle all of them
(`gen3_called_move_reading_v1`, `designs/rust_sim/present.md` §3).

The reading was checked against the sim, not against poke-env:

- The called move is not the caller's own, so it is not revealed.
- It costs no PP. gen3 charges no Pressure for a sourced move; measured, Metronome's PP is the same
  against a Pressure foe.

A node-bridge battle that uses Metronome, Assist and Nature Power, with the full observation encoded
at every decision, is the end-to-end pin.

### The ladder-usage corpus and the full Metamon smoke (2026-09-24)

The fuzz and parity gates now play a third team source: the Metamon `hl_05_26` public-ladder teams,
filtered to what the Rust engine can play (22,813 of 22,862; `designs/ops/testing.md` → THREE TEAM
SOURCES). On first contact it found two engine bugs that no pool team can reach: lock-in
continuations lacked `[from] lockedmove`, and Rollout kept its lock across a miss. Both are fixed.
The full smoke plays every one of the 22,862 teams once on the node bridge, both players encoding
every decision (`python -m main.ladder_usage_smoke`). **Measured 2026-09-24: 11,431 of 11,431
battles finished with 0 failures, 2,030,753 decisions encoded.** The seven battles in which
Metronome called a move all crash on the pre-fix tree. Record:
`designs/research_state/measurements/ladder_usage_smoke_2026-09-24/`.

### Latency: ~3 500× of margin

The ladder timer (`deps/pokemon-showdown/server/room-battle.ts:41–52`): **150 s starting bank
+ 60 s grace, +10 s per turn, capped at 150 s per turn**. (A *challenge* gets 300/300 — the
ladder is the tighter one, which is the one measured against.)

Measured on our own end-to-end websocket path, with a live training run on the box (load
~16–22 on 16 cores — i.e. the pessimistic reading):

| | ms |
|---|---|
| mean per decision | **18.2** |
| median | 18.2 |
| p95 | 23.7 |
| max | 43.5 |
| first decision (includes torch warm-up) | 25.2 |

Checkpoint load is **1.3 s** and happens before the socket opens, so it is not on any clock.

Two reasons to read these as an **upper bound**: the box was carrying a training run, and the
measurement predates gap #12 — the checkpoint's `ObservationDebugger` was still printing a
full 12-mon board on every forward while these were taken. The real ladder number is lower.
Either way there is no path where we time out on THINKING; the only timer exposure is a
network stall, which is the reconnect gap below.

### Game length vs our 250-turn self-forfeit

`RLPlayer._handle_stall` forfeits at `StallConfig.threshold = MAX_TURNS = 250`
(`src/agents/training/stall.py:16`), which on the ladder would be a real loss. Measured over
the same 59-replay corpus: **median 24 turns, p90 44, max 109, and 0/59 over 250.** Not a
practical risk. Left alone — and deliberately so, since `MAX_TURNS` is also the obs clock's
normaliser (`gen3_deadline_clock_v1`), so moving it for the ladder would put the critic's
deadline scalars out of distribution. Revisit only if a stall-vs-stall matchup is ever
observed running long.

**The limit is now NAMED rather than implied.** `play.py --forfeit-turn-limit` defaults to
`StallConfig().threshold` — read from the trainer, not restated — and is printed at startup, so
every websocket session states the turn at which it will forfeit. It exists because a head-to-head
against an OUTSIDE agent only measures the agent we train if a stalled game ends where a training
episode's would; lowering it is for a deliberately shorter series, raising it measures something
else. Pinned by `src/main/play_forfeit_limit_test.py` (default == `StallConfig().threshold` ==
`MAX_TURNS`, and the flag REACHES the player's `stall_config`). Second corpus, 2026-09-14: over 180
gen3ou games against Metamon's `SmallRL` and `SyntheticRLV2` pretrained policies, **mean 36-38
turns, max 178, and 0/180 reached 250** — consistent with the replay corpus above. Third corpus,
same day: 80 gen3ou games against **Foul Play** (MCTS, 1000 ms/decision), **mean 34.2 turns,
median 28, max 110, 0/80 reached 250**
([`measurements/foul_play_derisk_2026-09-14/`](measurements/foul_play_derisk_2026-09-14/README.md)).

### Two more third-party-client hazards, measured against Foul Play (2026-09-14)

🚨 **Our team pastes are only complete under OUR teambuilder.** `data/teams/**/*.txt` omits the
`IVs:` line for Hidden Power users; `Gen3Teambuilder` injects it from `utils.gen3_utils.GEN3_HP_IVS`
at pack time. Any client that packs the paste verbatim — Foul Play's
`fp/teams/team_converter.py` does — turns `Hidden Power [Grass]` into 31/31/31/31/31/31, i.e.
Hidden Power **Dark**, and the team either fails validation or plays a different move. Hand a
third party an EXPANDED paste, and validate its packed output against the pinned Showdown
`TeamValidator` before trusting a single game.

🚨 **A username of 19+ characters is refused by `action.php` — which even a `--no-security` LOCAL
server consults — and the refusal is a `;`-prefixed string, not an error.** A client that does not
parse the assertion (Foul Play's guest path does not) `/trn`s the refusal, reports success, and
hangs forever. Our own client is immune (`_parse_login_assertion` + `LoginError`, gap #10 above),
but any head-to-head harness must preflight BOTH names. Detail:
[`measurements/foul_play_derisk_2026-09-14/`](measurements/foul_play_derisk_2026-09-14/README.md)
hazards H1-H2.

### A third-party poke-env will not read our nicknamed team files

🚨 Measured 2026-09-14 against Metamon (upstream poke-env 0.8.3.3 vs our vendored fork). On a team
line with a nickname and NO item — `Airmure (Skarmory)` — upstream packs an **empty species field**
and the whole string as the nickname; Showdown rejects the team (`The Pokemon "airmureskarmory" does
not exist`) and **the challenge STALLS rather than erroring**. Our fork parses the same line
correctly, and `validate_teams_locally` passes the file, so nothing on our side flags it. Any team
file handed to a poke-env we do not control must be **nickname-free**; the exporter in
`designs/research_state/measurements/metamon_derisk_2026-09-14/export_pool_teams.py` strips them
(3,270 lines across our 719-team pool).

---

## Gap list

### WORKS (verified this pass, no change needed)

| # | Item | Evidence |
|---|---|---|
| 1 | **The vendored fork has the whole ladder machinery.** `Player.ladder(n)` → `PSClient.search_ladder_game` → `/utm <packed>` + `/search <format>` (`src/poke_env/player/player.py:545`, `src/poke_env/ps_client/ps_client.py`). `accept_challenges` / `send_challenges` / `battle_against` all present. | Ran a real 5-game `/search gen3ou` session against a local server: **5/5 matched, played and won.** |
| 2 | **Registered login is implemented.** `PSClient.log_in` POSTs `act=login` with name/pass/challstr to `action.php` and `/trn`s the assertion. Guest path (no password) also works. Avatar via `/avatar`. Proxy (SOCKS5) threaded through both the websocket and the auth POST. | `src/poke_env/ps_client/ps_client.py`; the proxy path is already used by `collect_replays.py` against the public server. |
| 3 | **`wss://` to the official server is configured.** `ShowdownServerConfiguration` = `wss://sim3.psim.us/showdown/websocket` + `https://play.pokemonshowdown.com/action.php?` — both current. | `src/poke_env/ps_client/server_configuration.py:28` |
| 4 | **Team submission is correct and every pool team is legal.** `Gen3Teambuilder` packs via poke-env's `join_team` and validates each team against the real Showdown validator in `deps/pokemon-showdown` before packing (`src/utils/teambuilder.py:36`, `src/utils/bridge/team_validator.py`). | **719/719 pool teams validate for `gen3ou` and pack.** |
| 5 | **Rated-ladder protocol parses.** A rated game adds `\|rated\|`, a 6-field `\|player\|p1\|name\|avatar\|RATING`, `\|raw\|` rating-change HTML and `\|askreg\|`. | Ran a real *rated* local-ladder game and read the frames back: `['', 'player', 'p1', 'RLPlayer 1', '266', '1080']`. poke-env's `player` branch has the 6-field arm (`abstract_battle.py:1343`). |
| 6 | **Observation parity with training.** The websocket path (`--use-bridge off`) is the identical poke-env → `Gen3Battle` → encoder stack the trainer uses; every ladder-specific line is CONTROL or COSMETIC and is dropped before the event log. `StrictBattleView` reads the same read-models. | Item 5 + the drift scan: no ladder-only keyword is `Policy.EVENT`. |

### FIXED HERE

| # | Item | What was wrong |
|---|---|---|
| 7 | **`play.py` is now a real ladder entry point.** `--mode {selfplay,ladder,accept,challenge}`, `--server {local,official}`, `--model`, `--username/--password` (env-defaulted), `--avatar`, `--team`/`--team-pool`, `--temperature`, `--proxy`, `--concurrency`. | It was two `RandomPlayer`s on hardcoded localhost with no model, no auth and no ladder mode — the entry point the whole constraint depends on could not do the thing. Design intent existed since `designs/ai_v7/impl_step3_ladder.md`; `play_ladder.py` was never built. |
| 8 | **Reserved-port refusal, in CODE.** `--port 8000/8001` exits with a message instead of connecting. | The root `CLAUDE.md` rule ("never touch :8001") was a docs warning only. A laddering process on :8001 drops every poke-env websocket on the live run at once. Now `main.play.RESERVED_PORTS`, gated by `src/main/play_test.py`. |
| 9 | **The guest-rename race that hung `battle_against`.** `PSClient` set `logged_in` on the server's opening `\|updateuser\| Guest N` greeting — which arrives BEFORE `\|challstr\|` — for any passwordless client. `send_challenges` waits on exactly that event, so the challenge went to a name that did not exist yet, the server replied `\|popup\|The user '…' was not found`, and **both sides hung forever.** | It is a RACE, and it lost almost every time: `play.py --mode selfplay` hung on 2/2 plain runs (one instrumented run won the race, which is exactly how a bug like this gets written off as a flake); 3/3 clean after. Training never saw it at all because every eval / self-play account carries a password. Now gated on `_trn_sent`. |
| 10 | **A refused login presented as a HANG, not an error.** `json.loads(text[1:])["assertion"]` raised `KeyError` on a wrong password, `JSONDecodeError` on a rate-limit HTML page, and *silently accepted* a `;`-prefixed soft refusal — all inside a fire-and-forget task, so `logged_in` was never set and every `await logged_in.wait()` blocked forever. | New `poke_env.exceptions.LoginError` + `_parse_login_assertion`; the client closes its own socket on refusal so `Gen3Player._await_connected` turns it into a named `ShowdownConnectionError` instead of a stall. This is the failure mode a first ladder attempt is MOST likely to hit. |
| 11 | **Room-layer keywords a live server can emit and a local sim cannot.** `c:` (timestamped chat), `noinit`, `popup`, `notify`, `tempnotify`, `tempnotifyoff`, `uhtmlchange` were in NEITHER `MESSAGE_POLICY` nor poke-env's `MESSAGES_TO_IGNORE` — each one a `UnknownMessageType` that wedges the battle. | Classified as COSMETIC in both places. **Honest note:** none of these was reproduced on a battle room. Battle rooms set `noLogTimes = true` (`server/rooms.ts:1928`), so ladder chat is the plain `\|c\|` we already ignored — measured, after the opposite was assumed. These are defensive; the drift scan is the evidence that nothing reachable is missing. |
| 12 | **The `ObservationDebugger` no longer spams a ladder run.** A checkpoint trained with `--log-level periodic` carries a live debugger that `print()`s a full 12-mon board on every forward. `play.py` silences it (as the prober already did); `--debug-obs` keeps it. | Observed in the smoke: megabytes of stdout per battle. |
| 13 | **A protocol-drift pre-flight gate exists.** `src/main/ladder_drift_scan.py`, exit 0/1, re-runnable, `--offline` for a cached corpus. | It is the only way to check drift against the LIVE server without an account, and it is the check to run before every ladder session. |
| 13b | **The drift gate checks the ENCODER too** (2026-09-24). An effect id that `gen3_effects` cannot classify crashed the encode with every keyword known (Heal Bell). `ladder_drift_scan` now derives every gen3 effect id from Showdown master's source and requires each one classified. It also encodes every replayed effect and `\|cant\|` reason. `--no-effects` skips the source half offline. | It was the gap that let Heal Bell through. Mud Sport and Water Sport stay open, pending the owner (see above). |
| 13c | **The drift gate checks the FORMAT too** (2026-10-07). gen3ou's rules are declared once in `agents.gen3_data.format_spec` (`designs/endstate/design_format_spec.md`); `ladder_drift_scan` compares master's gen3ou entry, gen-3 `Standard`, the Uber tier and the clause bodies against it, and `python -m main.format_drift check` does so offline against a committed master snapshot. Two pinned-vs-master differences exist and are declared: **Quick Claw is BANNED on master** (absent from the pin) and master's One Boost Passer Clause counts **Recycle**. `python -m main.team_legality` validates every pool under master's rules: **the 719-team training pool, the 32 Smogon sample teams and the 3 specialist teams are all legal; no pool team holds Quick Claw**. | Answers checklist item 2 (a banlist change since the pin) without a submodule bump, for the rules the spec covers; learnset / EV legality stays with Showdown's validator. |

### SIZED (≥ a day — not built)

| # | Item | Size | Why it matters |
|---|---|---|---|
| 14 | **Reconnect.** `PSClient` has *no* reconnect at any layer: an abnormal close sets `_disconnected` and every consumer raises (`ps_client.py:327–339`). The battle layer merely *tracks* `\|inactive\|disconnected` and never acts. The ladder's disconnection timer is **60 s** (`DISCONNECTION_TIME`, and the ladder uses the non-bank variant), so one dropped socket = one forfeited rated game. | **1–2 days** | THE biggest gap. Needs: reconnect, re-`/join` the battle room, re-issue `\|request\|` (the server re-sends on rejoin), and resume the decision loop without double-choosing. The spectator client already has a reconnect loop (`spectator_client.py:133–137`) — a shape to copy, not code to reuse. |
| 15 | **A ladder session runner.** `play.py --mode ladder N` plays N games and exits. A campaign wants: crash restart, a per-game JSONL result log, rating readback, a stop condition, and a "don't re-queue after a refusal" rule. | **1 day** | Without it, a 300-game ladder run is babysat by a human. Model it on `main.launcher` (restart loop + result log), not on a bash `while`. |
| 16 | **Rating readback.** No code can read our own gen3ou Elo/GXE. The websocket route is a dead end (`/cmd laddertop` returns `null` on the main server); the working route is plain HTTP — `pokemonshowdown.com/users/<id>.json` or `play.pokemonshowdown.com/api/ladderget?user=<id>` (strip the leading `]`, send a real User-Agent). See the bot-policy section. | **0.5 day** (mostly de-risked — it is one HTTP GET + JSON parse, not a protocol subscription) | Without it we cannot report the milestone number, which is the entire point. Report **GXE with W-L and rprd**, not Elo (Elo decays while idle; GXE does not). |
| 17 | **Non-blocking auth.** `requests.post` to `action.php` is a **synchronous** call on POKE_LOOP with a 10 s timeout — it blocks the whole event loop, including every other client's battle. | **0.5 day** | Harmless for a single ladder client (once, at startup). It becomes real the moment two accounts ladder in one process. Left alone deliberately; noted so nobody re-derives it as a mystery stall. |
| 18 | **Outbound message throttling.** `PSClient.send_message` writes straight to the socket; `_sending_lock` is declared (`ps_client.py:162`) and never used. Showdown throttles per connection server-side. | **0.5 day** | Only bites on `--concurrency > 1` or a reconnect storm. `--concurrency 1` (the default) is the mitigation. |

---

## Showdown's rules on bots

**Short answer: bots are permitted on the ladder, conditionally, and the condition is
behavioural rather than technical.** There is no written "bot policy"; there is an
administrator's statement of enforcement, and the rules that DO exist are about conduct.

**The rules page** ([pokemonshowdown.com/pages/rules](https://pokemonshowdown.com/pages/rules))
has five headings — *be nice to people · follow US laws · no sex · no cheating · moderators
have discretion* — and **says nothing about bots, scripts or automation at all.** Its
"no cheating" clause is about a different thing: *"Don't exploit bugs to gain an unfair
advantage. Don't game the system (by intentionally losing against yourself or a friend in a
ladder match, by tricking your opponent into forfeiting, etc)."* Playing a strong policy
honestly is not on that list. The username rules DO bind us: *"Names may not impersonate"* —
so the account must not read as a human player of that name.

**The actual enforcement standard** is a staff statement, conditional not prohibitive.
**Maia** (Battle Simulator Admin, speaking "on behalf of the PS Admin team", Aug 2022, in the
thread about a bot playing ~223 games/day on the NU ladder —
[Remove Bots from Ladder during Suspect Tests](https://www.smogon.com/forums/threads/remove-bots-from-ladder-during-suspect-tests.3706925/),
marked *Implemented*):

> "our official policy stance is as follows: **If a bot is negatively affecting human
> experience, then we will remove it from the ladder via a permaban.** While it is impossible
> to completely ban bots due to the difficulty tracking them across the sim, if people feel
> that a bot is negatively impacting the integrity of a suspect test, then we can and will do
> the same during the suspect."

Reaffirmed by **Hecate** (Battle Simulator Administrator, Dec 2025,
[Ladder Bots and Usage-Based Tiering](https://www.smogon.com/forums/threads/ladder-bots-and-usage-based-tiering.3774656/)):
*"Banning bots is ultimately not feasible in any capacity that would solve this problem."*
That thread closed (Apr 2026) with **rate limiters, not bans** — what the limiters are is
unverified, so do not assume the 2022 posture is permanent. The repo itself links an official
**Bot FAQ** ("making Pokemon Showdown bots — mainly chatbots and battle bots") from its
README, and `PROTOCOL.md` documents the public endpoint. The operative risk is not "will we
be caught", it is "are we a nuisance" — volume, timing, and whether we are sitting on a
ladder people are trying to qualify on. No ladder-vs-challenge distinction is written
anywhere; every recorded complaint concerns ladder VOLUME.

**Precedent — including peer-reviewed work on gen3ou specifically.** All laddered under
ordinary human-looking names; none banned for botting:

| project | laddered? | result |
|---|---|---|
| **Metamon** (UT Austin, RLC 2025) | yes — public ladders, ≥400 battles/gen over 4–8 days, accounts like `SmallSparks`, `TheDeadlyTriad` | two top-300 **gen3ou** appearances; accounts intact |
| **pmariglia/foul-play** | yes — `--bot-mode search_ladder` vs `wss://sim3.psim.us` is a documented flag | 1930+ gen9ou; reported #4 gen3ou |
| **Future Sight AI** | yes | top ~5% gen8ou; one *lock* ("all it does is battle and say 'gg'") — most probably the VPS auto-lock below, account intact today |

No documented ban *for botting* was found across policy threads 2022–2026. One practitioner
caveat cuts the other way (pmariglia): *"it is certainly exploitable if the opponent knows it
is playing a bot"* — a name that declares the bot trades a little strength for standing.

**🚨 The biggest practical constraint is not a rule — it is the datacenter-IP auto-lock.**
`server/punishments.ts:1760`: a host classified `'proxy'` ("datacenters, VPNs, proxy
services") auto-locks any non-trusted user (`#hostfilter`). The official Bot FAQ says exactly
this happens to popular VPS hosts and the remedy is asking a Rooms Operator to mark the bot
trusted. A lock blocks CHAT, not battling — but a laddering account that cannot speak (even
to say "gg") is a worse look than a home IP. **This inverts the earlier proxy advice: do NOT
route the ladder session through the GCP tunnel** — its egress is a datacenter IP. Ladder
from the residential connection, or pre-arrange trusted status first.

**Registration: NOT required for rated play — verified in source.** `prepBattle`
(`server/ladders.ts:311–327`) has no `user.registered` gate, and `room-battle.ts:877–881`
handles an *unregistered* winner of a *rated* game (it just sends the `|askreg|` nag we saw
in our own smoke). The one conditional gate is `Config.forceregisterelo`
(`server/chat-commands/core.ts:1466`) — refuse `/search` above a threshold — which defaults
to `false` and whose production value is private/unverified. Register anyway: a guest name
can be taken by anyone, and our login flow assumes a password. No minimum account age gates
laddering ("autoconfirmed" = registered ≥1 week + 1 rated win gates chat, not search).
⚠️ Our client only *logs* the forceregisterelo `|popup|` — it would silently stop laddering;
worth a handler when #15 is built.

**Rate limits — actual constants from server source** (defaults the main server is believed
to run; skipped under `--no-security` locally):

| limit | constant | where |
|---|---|---|
| battles + team validations | **12 per 3 min per IP** | `Monitor.countPrepBattle`, `server/monitor.ts:229` |
| concurrent battles | **5 per user** | `monitor.ts:242` |
| any client→server message (incl. `/choose`) | **600 ms** apart (25 ms with the staff-granted `*` bot rank); 6-deep queue, overflow DROPPED | `THROTTLE_DELAY`, `server/users.ts:33`, enforced `users.ts:1429` |
| connections | 500 per 30 min per IP → auto "cflood" ban | `monitor.ts:186` |
| challenges | 10 s apart | `ladders.ts:176` |

The binding ceiling at `--concurrency 1` is the 600 ms message throttle (~1.7 decisions/s —
still 30× our 18 ms think time, irrelevant in practice), and the 12-per-3-min prep cap bounds
any campaign at ≤240 games/hour. Matchmaking also never pairs two users on the same IP and
never re-matches the immediately previous opponent (`Ladder.matchmakingOK`,
`ladders.ts:332–371`) — so two of OUR accounts on one IP cannot farm each other even by
accident.

**Ratings, decay, and what to report.** Elo starts/floors at 1000. Decay (Elo only, daily
09:00 UTC, above 1400): >5 games → none; 1–5 → `(elo−1400)/100`; 0 → `1+(elo−1400)/50` — and
**non-current-gen formats like gen3ou subtract 2 from each day's decay**, so it only bites
meaningfully above ~1500–1600 (right at the milestone band; a parked 1511 bleeds slowly).
GXE is a pure function of Glicko (`gxe = 100/(1+10^((1500−rpr)/400/√(1+0.0000100724·(rprd²+130²))))`,
from the live login-server source, reproduced against all 500 live gen3ou top-500 rows) and
**barely moves while idle** — which is why **GXE (with W-L and rprd) is the headline number
for a fixed-budget run, not Elo**. Appearing on the ladder page needs `rprd ≤ 100` (~6 games
from a fresh start); a *converged* rating is much further out (≈40 games to RD 50, ≈180 to
the RD-25 floor — pyuk, loginserver contributor). Current gen3ou top-500 entry bar: Elo
≈1548. gen3ou has never been reset in ≥8 years (a 2018 row is still served), so a rating,
once earned, persists.

**Reading our rating programmatically** (this largely de-risks sized item #16): there is
**no websocket path** — `/cmd laddertop` returns `null` on the main server. Use HTTP:
`https://pokemonshowdown.com/users/<userid>.json` (official, documented in the client repo's
WEB-API.md; **send a real User-Agent** — default python-urllib gets a Cloudflare 403, which
our drift scan already learned the hard way) or
`https://play.pokemonshowdown.com/api/ladderget?user=<id>` (richest fields; strip the leading
`]` byte — same quirk as the login response). The post-game `|raw|<user>'s rating: 1099 →
<strong>1116</strong>` line is Elo-only and possibly stale — use it as a trigger, then re-read
`ladderget` for truth.

**Therefore, the etiquette we adopt** (none required by a written rule; all cheap insurance
against the discretionary standard above):

1. A name that cannot be mistaken for a human — declare the bot in the name itself.
2. Do not ladder during a gen3ou suspect test.
3. `--concurrency 1`, one game at a time.
4. Never forfeit-spam or requeue in a tight loop after a refusal.
5. Do not chat. (We cannot anyway — nothing in our client sends chat.)
6. Stop if asked.
7. Ladder from a residential IP, not the datacenter tunnel.

⚠️ **Not verified:** the main server's production `Config` values (`forceregisterelo`, any
custom throttles); what the April 2026 anti-bot "limiters" are; why GXE's reference RD is 130
(vs X-Act's published 350); whether any AI account has ever been actioned for anything other
than volume.

---

## What the smoke actually did, and what broke

Run against a throwaway local server on **:9017** (`npm run showdown -- 9017`), never 8000 or
8001, with `models/ai_v9_26_baitent_probe_0823/legB_final_model.zip` read-only (its
`arch_signature` is `gen3_critic_route_wave_v1`, i.e. current HEAD, so it loads).

| smoke | result |
|---|---|
| `RLPlayer` vs `Gen3HeuristicV2Player` over a real websocket, 1 and 3 battles | **PASS** — 3/3 finished, model won 3/3, 85 decisions at 18.2 ms mean |
| the real `/search gen3ou` ladder path, model vs a laddering `RandomPlayer`, 2 and 5 games | **PASS** — 5/5 matched and completed, won 5/5 |
| rated-frame capture on a local rated ladder game | **PASS** — `\|rated\|`, 6-field `\|player\|` with ratings 1080/1000, `\|raw\|`, `\|askreg\|` all parsed |
| `play.py --mode selfplay` (the default path) | **BROKE — 2/2 runs hung forever.** Root cause: gap #9, the guest-rename race. Fixed; 3/3 after. |
| chat injected into a live battle room | **Inconclusive by design** — the local server refused it ("You must be registered to chat in temporary rooms"). That refusal itself arrived as `\|html\|` in the battle room and parsed clean. The chat question was then settled from the server source + the 193 real `\|c\|` lines in the replay corpus. |
| 60 real public-ladder replays through `Gen3Battle` | **PASS** — 59/59 clean, 0 unknown keywords |

Nothing else broke. The websocket path is in better shape than the absence of any prior
ladder attempt would suggest — because it is the same stack `--use-bridge off` eval has
always used; only the *entry* to it was missing.

---

## Go-live checklist

Every step from here to the first rated game.

**Before writing any more code**

1. `python src/main/ladder_drift_scan.py --n 200` — must exit 0. Re-run on the day.
2. `git submodule update --remote deps/pokemon-showdown` in a scratch worktree, then
   re-run `validate_teams_locally("gen3ou", …)` over all 719 teams against the UPDATED
   validator. Our pin is 2026-05-09; a banlist change since then would fail team submission
   at `/utm` with an unhelpful error. (719/719 pass on the current pin.) **2026-10-07:** the
   format-level half of this is now automatic — `ladder_drift_scan`'s format-spec check (item
   13c) fails on any ban / clause change, and `python -m main.team_legality` validates the pools
   under MASTER's rules (719/719 legal; Quick Claw, master's one new ban, is on no pool team).
   The learnset / EV half still needs the updated validator.

**Account**

3. Register a Showdown account. Not strictly required for rated play (verified in source —
   see the bot-policy section), but a guest name can be taken by anyone, our login flow
   assumes a password, and `Config.forceregisterelo` may gate `/search` above a threshold —
   a refusal our client currently only logs.
4. Name it so it is obviously a bot, set an avatar, and put the project in the profile — see
   the bot-policy section.
5. Put the password in a file / env var (`$PS_PASSWORD`), never on the command line — this box
   shares a process list with a training run.

**Build (the SIZED items, in this order)**

6. Reconnect (#14). Do this first; without it every other number is measured on a lucky
   network.
7. Rating readback (#16) — nothing is reportable without it.
8. Session runner (#15).

**Dry runs**

9. `python src/main/play.py --mode challenge --server official --opponent <your own alt> …` —
   ONE unrated challenge game against yourself before ever touching `/search`. This exercises
   real auth, real `wss://`, real protocol, and rates nothing.
10. Re-read the frames from that game and diff the keyword census against the drift scan's.
11. `--mode ladder --n-battles 1` on the real ladder. Read the `|raw|` rating block.

**Campaign**

12. **Do NOT route through the GCP SOCKS5 tunnel.** Its egress is a datacenter IP, and
    Showdown auto-locks users on hosts classified `'proxy'` ("datacenters, VPNs, proxy
    services" — `server/punishments.ts:1760`); the official Bot FAQ names popular VPS hosts
    as exactly the ones this hits. Ladder from the residential connection, or pre-arrange
    trusted status via a Rooms Operator first. (This reverses the ai_v7 step-3 plan's proxy
    advice, which predates finding the host filter.)
13. `--concurrency 1`. One game at a time — the polite setting, and it keeps us far under
    the 600 ms message throttle and the 12-battles-per-3-min IP cap.
14. `--temperature 0` (greedy) is the measurement; consider `>0` only if a repeat opponent
    starts exploiting a deterministic line. (Matchmaking never re-pairs the immediately
    previous opponent, which blunts single-game exploitation.)
15. Play to a **converged** rating: ~6 games merely puts the account on the board
    (`rprd ≤ 100`); ≈40 games reaches RD 50 and ≈180 the RD-25 floor. Do not quote a rating
    from 20 games; report **GXE + W-L + rprd** as the headline, Elo alongside.
16. Report GXE alongside Elo — the Metamon comparison is stated in both.

**Never**

- `--port 8000` / `--port 8001` (refused in code, #8).
- `--device cuda` while a training run holds the GPU. `play.py` defaults to `cpu`; the model
  needs 18 ms a decision on CPU and the ladder gives it 150 000.

---

## Files touched in this pass

| file | change |
|---|---|
| `src/main/play.py` | rewritten as the ladder entry point (#7, #8, #12) |
| `src/main/ladder_drift_scan.py` | new — the protocol-drift pre-flight gate (#13) |
| `src/main/play_test.py` | new — port-refusal + guest-refusal guards |
| `src/poke_env/ps_client/ps_client.py` | guest-rename gate (#9), `_parse_login_assertion` + fail-loud refusal (#10) |
| `src/poke_env/ps_client/login_test.py` | new — both of the above, verified failing on revert |
| `src/poke_env/exceptions.py` | `LoginError` |
| `src/poke_env/battle/abstract_battle.py` | room-layer keywords in `MESSAGES_TO_IGNORE` (#11) |
| `src/agents/battle/battle_event.py` | the same keywords in `MESSAGE_POLICY` (#11) |
| `src/agents/battle/battle_event_test.py` | live-room chrome coverage, both registries |
| `src/agents/inference/player.py` | `_await_connected` names a refused login instead of blaming the network |

---

## Owner-registered requirements (ledger 87a3f91, 2026-08-23) — BINDING for go-live

1. **Concurrency capped by flag, DEFAULT 1** — one ladder game at a time unless explicitly raised
   (also the polite posture under the measured 12-battles/3-min/IP limit).
2. **Full forensics on EVERY ladder game**: battle-start state + per-decision states in the
   `eval_traces` convention (states.npz + summary.json — ladder games become prober-analyzable
   for free), the FULL raw Showdown protocol log verbatim as received from the official server
   (doubles as replay-reconstruction ground truth), and our team pinned by sha (the MatchupSpec
   convention).
3. **The search trace as a first-class artifact**: when the search player ladders, each decision
   records candidates considered, realized width/depth, per-candidate values, sampled worlds,
   fallbacks, and the chosen action — in the SAME schema as the search-dividend driver's
   per-decision rows (one format, two uses), rendered in the prober web viewer beside the board
   (/battle's per-turn view is the natural home).

These join the go-live checklist above; the session runner (sized 1 day) is where 1 and 2 land,
and requirement 3 rides the search-dividend driver's schema.

### Correction (owner field evidence, 2026-08-23): the datacenter-IP claim, narrowed

The audit's "Showdown auto-locks datacenter/VPS IPs ⇒ ladder from residential" overstated the
mechanism. **Connection from a datacenter IP works** — the project's own replay watcher uses the
GCP VM as its proxy and connects fine (owner-supplied proof by existence). A PS "lock" is a
MODERATION state, primarily a chat sanction: locked users can't talk outside staff channels;
connecting, browsing and SPECTATING are untouched. The narrow open question is only whether a
hostfilter-flagged account can initiate rated `/search` games unimpaired. **Go-live checklist
addition: the five-minute test** — one throwaway account, one rated search through the tunnel;
settles it empirically. Residential remains the DEFAULT because it deletes the question, not
because GCP cannot connect.
