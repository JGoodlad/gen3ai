# R1 -- our best networks against the Arena's Foul Play (full tier, registered 2026-12-24)

**Status: REGISTERED by this file's landing commit, before any counted game.** Unit R1 of
[`reviews/sota_review_2026-12-24.md`](../../reviews/sota_review_2026-12-24.md) §5. **Tier: full, and short.** A light
screen may not be quoted as a finding and may cost at most 50 lane-hours; this result is meant to be quoted, and costs
more. It adopts nothing and moves no baseline.

## 1. Question

Foul Play is the one agent that is both on our box and on the pkmn.ai Arena's Gen 3 OU ladder. How do X74's three 460M
finals (the nominated candidate) score against the Arena's Foul Play, on teams we never trained on and on our own? The
Arena's rows against it, read 2026-12-24 (win rate, W-T-L in two-game matches): MiracleGPT 1.0.1 67.9 % (6-7-1),
Aurora's Edge 0.0.2 71.4 % (7-6-1) and 0.0.1 62.7 % (28-28-11), Magpie 0.0.10 76.9 % (7-6-0), Loxias 63.6 % (4-6-1).
**The band is 62.7 to 76.9 %**; its own samples are 11 to 67 matches, so its ends are soft.

## 2. What the Arena runs, and how sure we are

| item | value | source |
|---|---|---|
| Foul Play | `pmariglia/foul-play` `8f541f80` (2026-10-03) plus the Arena's fork `scheibo/foul-play`, branch `pkmn.ai`, head `2006827f` (2026-11-25), 9 commits: a stdin runner, fixes for rare Gen 3 species, a search cap | the Arena's own repository, `pkmn/ai` `config/discord.yml` at `4cdc867d`; the project page (submitted 2026-11-26) |
| engine | `poke-engine`, feature `gen3`, with the fork's patch (cap by time AND visits, telemetry) | the same; the fork's `scripts/patch_poke_engine.py` |
| search | 20 sampled worlds a turn (10 on a forced switch), one thread each, 3,000 ms a world, at most 1.85 M visits a world, 10 at once on 10 cores | the same |
| realised | 28 to 34 M visits a turn, 1.4 to 1.7 M a world; 5.9 s a turn; 9.5 cores | the same; the project page |
| advice to others | "Match MCTS work rather than wall time": 30 to 35 M visits a turn, 1.5 to 2.0 M a world | the same |

**Assumptions, not confirmed.** (a) The bundle was built from the fork's head as published. (b) Its engine was
`poke-engine` `main` as it stood then, `f7b147f1` (2026-10-11, still the head today): the build script takes `main`.
(c) Its set data (fetched at build time) differ little from ours, fetched from the same four URLs on 2026-12-24; the
usage statistics file is refreshed monthly. (d) An x86 build searches as the Apple one does.

## 3. The opponent here: the same agent, budgeted by WORK, so a busy core cannot weaken it

The Arena's agent class runs unmodified behind [`arena_ws_run.py`](arena_ws_run.py), which stands a local socket where
the Arena's stdin was. [`setup_foulplay.sh`](setup_foulplay.sh) rebuilds it in its own checkout, engine build and
virtual environment under `~/gen3ai_archive/foulplay_r1`; the existing checkout and the shared environment are
untouched. Foul Play commit here: `d7fb5f5` (`2006827f` plus the runner).

- **Every world gets exactly 1,600,000 visits**, 20 worlds a turn (10 on a forced switch): 32 M a turn, inside the
  Arena's realised 28 to 34 M and its advice. The time limit is a guard at 600 s a world, about 100 times what a world
  takes. A contended core therefore makes a game SLOWER and never makes the opponent weaker, which is why no core is
  reserved for it: this replaces the brief's dedicated cores and is stricter than a floor on them.
- **THE FLOOR:** a unit with one world below 1,600,000 visits does not count (a position with one legal option is the
  engine's own quick exit and is exempt). The runner checks every world of every decision.
- **Where it is not the Arena's:** the Arena shortens its search when its clock runs low and after turn 100, and lifts it to
  1.85 M a world in endgames; ours does neither. The first makes ours stronger, the second slightly weaker late.

## 4. What is played

- **Files** (sha256 in [`r1.py`](r1.py), checked before play): X74's `s7371`, `s7372`, `s7373` round-4 finals, and P\*.
- **Panels:** `forum72` (72 Smogon forum teams, none in our pool; both sides draw from it) and `home72` (72 of our pool's
  teams). `forum72` is the unfamiliar panel because it is human-built, like the Arena's harvested teams;
  `heldout72_hpfix` is part reconstruction. All 72 files of each start and play as written (`frontend_pack`, 0 changed).
- **Games:** 180 for the finals on `forum72` (60 a file), 90 on `home72` (30 a file); P\* 60 and 30. 360 in all, 180 units
  of two games, one with each side challenging. Each finals unit has its own unit seed, so the three files share no deal and
  the team draws are as many as they can be; P\* replays the finals' first 30 and 15 seeds.
- **Deals:** unit seeds 5000 to 5089, a free block by `python -m main.deals free --from 5000`. That record cannot hold
  this read (it takes only specs `main.reads` can play, and those name Metamon opponents), so the block is claimed here.
- **Our side:** greedy, the core slot, CPU. `main.anchors` at this file's landing commit, Rust front end on port 956x,
  no outside server, no account. Not paired by swapped teams as the Arena's matches are: the expectation is the same.
- **Order:** the finals first (`forum72` and `home72` interleaved two to one), then P\*.
- **Rate, measured:** the rehearsal (one unit of an old 100M checkpoint on seed 990001, the whole path, beside another
  agent's browser test and a GPU gate) counted: 69 decisions, every searched world at exactly 1,600,000 visits, no fault, 1,418 s
  for two games on the six agent threads, 0.39 M visits a CPU second. That is about 5 games an hour, so 360 games are about
  70 hours when the agent cores are mostly its own, and longer beside other jobs. No result of it was read.

## 5. What counts

A unit counts when `main.anchors.results.unit_counts` passes it (two finished games, no forced end but our own turn-250
forfeit, a clean peer), the floor holds, the logs carry the registered budget, and Foul Play's agent never fell back from
a failed search or had a choice refused. A unit that does not count is replayed once on the same seed, then left out and
named. A cell is read when at least 90 % of its units count, else it is `NOT-READ`. **Blind:** until the look, only
`r1.py status` is read (counts, visits, pace); the consoles, summaries and game rows hold results and stay closed.
**Stop:** all units counted or exhausted, or **2026-12-31 18:00 PST**, whichever is first. The orchestrator may drop P\*'s
cells before the look, for cost; they are then `NOT-READ`.

## 6. The statistic

A cell's rate is wins over games; a tie and our turn-250 forfeit are non-wins (counted beside it). The 95 % interval holds
the files fixed and clusters the games on TEAMS: `main.b1.kakuna_rule`'s sandwich, once by the team we pilot and once with a
team one cluster in either role, the wider deciding. Simulated through this code with team effects: it covers 95 to
97 %, half-width 8 pp at 180 games and 11 pp at 90. If the finals' true rate on `forum72` is 50 %, the read puts them
below the band with probability 0.87; if it is 65 %, above even with probability 0.96 and below the band 0.4 % of the time.
At 55 to 60 % it often settles neither. That is the price of an opponent at full strength.

## 7. The labels and what each may say

Two labels a cell, one look. An interval end within rounding of a line does not cross it.

| finals on `forum72` | the sentence it licenses |
|---|---|
| `BELOW-THE-BAND` (upper end < 62.7) | "Against the Arena's Foul Play at the Arena's search work, on 72 forum teams, our finals score below every rate the Arena's five stronger entries show against it. They are probably ahead of us on unfamiliar teams." |
| `BAND-NOT-EXCLUDED` | "Our score is compatible with the lower part of that band; this read does not separate us from those entrants." Never "level with them" |
| `ABOVE-THE-BAND` (lower end > 76.9) | "Our score is above every rate those entries show." |
| `ABOVE-EVEN` / `BELOW-EVEN` / `SPANS-EVEN` (95 % interval against 50) | "Our finals beat / lose to / are not separated from this Foul Play on these teams" |

The same labels on `home72`, always with "teams we trained on". P\*'s two cells are reported with their intervals and
decide nothing; no difference between P\* and the finals, or between files, is claimed at this size.

**Never:** a rank, a place or a rating in the Arena; "beats" or "loses to" any entrant (none was played); a statement
about other budgets, humans or the ladder. Teams, pairing, hardware and the other side's opponents all differ. The regime
(1.6 M visits a world, 20 worlds, greedy, the panel) is quoted with every number.

## 8. After the look

One ledger entry (`READ`), a Result section here, STATUS and the anchors SOP's Foul Play table. If `BELOW-THE-BAND`, the
review's R2 and its five untried training choices are the standing follow-ups; nothing is launched by this file.

## Amendment 1 (2026-12-25, before the look; no outcome read): the stop moves to 2027-01-06 18:00 PST

**What changes.** §5's stop, 2026-12-31 18:00 PST, becomes **2027-01-06 18:00 PST**. All 360 games stay, P\*'s included.

**Why.** The first units average 84 decisions against the rehearsal's 69; the box is shared, so a unit takes about an hour, not
24 minutes; and the read yields to other work by the orchestrator's ruling of 2026-12-24. At that pace one lane needs
about 170 hours and the old stop left 160, less the pauses.

**What was known.** Counts, visits and pace, from `r1.py status` and its event log: 6 of 180 units counted, none refused.
Every console, summary and game row is unopened, so no outcome bears on the new date.

**What does not change.** One look, at the end, on every counted unit; the counting rule, the floor, the statistic, the labels
and their wording; the order of play. The orchestrator's option to drop P\*'s cells before the look stays, for the new stop.
No tool holds the date (`decide --at-stop` is given by hand), so `r1.py` is unchanged and the playing checkout stays at
`31ef3d6f9`; the units already counted stand.

## Amendment 2 (2026-12-31, before the look; no outcome read): what the units left out could have changed is reported beside each cell

**Why.** §5 leaves out and names a unit that fails twice. Two have: `nom_s7373_forum72_u5053` and `nom_s7372_forum72_u5055`.
In all four attempts one game finished and Foul Play dropped out of the other. Three were traced: its own process died, each
time in a long game (turns 129, 174 and 226). The fourth stopped after the same 308 decisions as the third. So units are not
lost at random, and a rate over the games that finished may lean either way.

**What is added.** [`missing_bound.py`](missing_bound.py), run once straight after `decide`, on every cell that is read. A LOST
unit is one that was attempted and never counted. Both its games are scored as our losses, then both as our wins; each end
keeps the cell's own half-widths. The report gives the two rates and their intervals beside the cell, and says for each of
the two labels whether it HOLDS at both ends. A label that does not hold is reported with the words "this could change with
the N games Foul Play did not finish". For scale: two lost units in a cell of 90 span 2.2 pp between the two ends.

**What was known.** Counts only, from the runner's event log: 110 of 180 units counted, all of them the finals'. How the lost
attempts ended was read from error lines with every result line excluded. No console, summary or game row is open.

**What does not change.** The registered rate, interval, labels and wording are the verdict; the bound sits beside them and never
replaces one. A unit not attempted by the stop is counted apart and is not bounded: the clock left it out, not its game.
The 90 % rule, the one look, the order of play and the stop stay. `r1.py` is unchanged.
