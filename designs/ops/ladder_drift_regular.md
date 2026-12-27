# The regular drift check: the live reader against the public Showdown server

**This file OWNS the regular check** (`scripts/ops/ladder_drift_regular.sh`, `src/main/ladder_drift_scan.py --regular`).
It is ALWAYS-CURRENT: state what is, never narrate a change.

## Why

The public server runs Showdown master; our simulator, our model and every training row come from the copy pinned in
`deps/pokemon-showdown`. The live reader refuses a line it does not know, and reads the rest by the pinned rules.
Upstream changed what a gen 3 battle prints or does seven times between 2026-10-01 and 2026-12-22, and each change was
on the public server within days (the called-move tag: committed 2026-11-10, in public replays on 2026-11-13). Three of
them made the reader wrong: one by a refusal (Mirror Move, Assist), two silently (the Pressure PP of a called move, the
item of a knocked-off Pokemon). The check exists so the next one is reported before a battle meets it.

## What it runs

`src/main/ladder_drift_scan.py --regular`: the scan's six checks (its docstring), sized to be short.

| check | what it answers | misses |
|---|---|---|
| read + encoder (replayed) | do the 60 newest public gen3ou replays read, from both seats, and encode at every turn? | a line no recent game printed; a line read WRONG |
| encoder (source) | does every effect line gen 3's source can announce read and encode? | anything but `-start` / `-activate` / `-singleturn` / `-singlemove` |
| source census (`main.live.source_census`) | does the source gen 3 executes print a message kind the reader does not know, or call a move in a tag form it refuses? Did ANY keyword, tag, text, caller or handler change since the reviewed baseline? | nothing it reports is by itself a bug: it is the list to read |
| format spec (`main.format_drift`) | did gen3ou's bans, rules or clause bodies change? | — |
| generated games (`main.live.sim_scan`) | on master's own simulator, 200 games from both seats: does every request open one decision, are the reader's choices the request's, and does the reading equal the simulator's state? | their bench's stages, the clocks of hidden-length volatiles, the declared known gaps (`sim_scan.KNOWN_GAPS`) |

**A changed rule is reported even when every replay still reads**: the census hashes every handler gen 3 executes
(7,333 spans at the baseline), so "Encore lasts a turn less" appears as `data/mods/gen4/moves.ts::encore.condition.onStart`
added, with no new line anywhere; the generated games then say whether the reading is still right.

**The generated games need no package install.** The sparse clone (`sim`, `data`, `config`, `lib`, `server`) is
transpiled by `src/main/live/sim_build.js` with the pinned copy's `esbuild`, and run with the pinned copy's
`node_modules` on `NODE_PATH`. Nothing is downloaded but the clone and the replays; no package script runs. The
check does execute master's simulator code in a `node` child, at the user's privileges, as every use of the pinned
copy does.

## What it writes

- `~/.local/state/gen3ai/ladder_drift_regular.json` (`--report FILE` moves it): the time, our commit, master's commit,
  each check's verdict (`0` clean, `1` findings, `null` skipped), the overall verdict and the scan's whole output; the
  same output as `.txt` beside it. Each run replaces the last.
- The ladder's drift record (`main.ladder_guard`): a run that finds drift records it, which REVOKES a green; a clean
  run never grants one (a green stays a deliberate full scan before a session).
- Its downloads: `$GEN3AI_DRIFT_CACHE`, default `~/.cache/gen3ai/ladder_drift` (replay logs, the master clone, the
  generated-game summary). Never the repo.

Exit: `0` clean, `1` drift, `2` no replays, `87` it gave up waiting for a heavy slot (the report says `DID NOT RUN`),
`88` it overran the short lane.

## Cost, and how it stays polite

About a minute of one agent core at nice 19 (`mem_cap.sh --no-wait --max-s 600 4`; measured 55 s), no GPU, about 1 GB
at peak. Outbound: one
`git fetch --depth 1` of the public GitHub repository, three archive search pages and at most 60 replay logs from the
public replay archive, 0.25 s apart, under the client name `gen3ai-ladder-drift-scan`. It never logs in, opens a battle
or connects a websocket, and nothing in a request names the owner.

## When it reports drift

1. Read the report's `[census]` lines: each names the keyword, tag, text or handler that changed. The upstream change
   is `https://github.com/smogon/pokemon-showdown/compare/<baseline>...<master>` restricted to the named files.
2. A refusal or a truth difference (`[drift] ✗`, `[sim] ✗`) is a reader defect: fix it with a regression test built
   from the line (`designs/rust_sim/present.md`), never by loosening what the reader refuses.
3. A changed RULE with no reader defect goes to the simulator's owner: `designs/research_state/ladder_readiness.md`
   holds the table of rules where the public server and the pin differ.
4. Re-baseline in the SAME commit as the fix or the note:
   `python -m main.live.source_census baseline --showdown <the clone> --commit <sha>`; refresh the format snapshot
   when the format check asked for it (`python -m main.format_drift snapshot --showdown <the clone>`).

## The timer: daily at 06:20

`scripts/ops/ladder_drift_regular.sh timer-install` writes two systemd USER units
(`gen3ai-ladder-drift.service`, `gen3ai-ladder-drift.timer`; `timer-print` shows them) and enables the timer:
every day at 06:20 (up to ten minutes later), caught up after a missed day, at nice 19 with idle I/O, its output
discarded: it reports to its file only. The unit runs the MAIN checkout's script, so it runs landed code.

**Turn it off:** `scripts/ops/ladder_drift_regular.sh timer-remove` (or `systemctl --user disable --now gen3ai-ladder-drift.timer`).

**It does not queue.** The run asks `mem_cap.sh` for a heavy slot with `--no-wait`, once a minute for 20 minutes; if
none comes free it writes a report whose verdict is `DID NOT RUN` with the reason, and exits 87. The next day's run
is the retry.

**Why daily and not weekly.** A run costs about a minute of one idle core and about sixty small requests, and
upstream's changes reached the public server within three days of the commit; a weekly run leaves a window of up to
a week in which the owner's game can meet a line the check would have named. Whatever the timer, the ladder's own
gate still demands a full scan from the last two days before a session of ours.

## Decision record

- 2026-12-25: built with the reader fixes for master `54ec6f08`; the baseline census is that commit's.
- 2026-12-25 (owner, through the orchestrator): a light regular check, DAILY at about 06:20 as a user timer, at the
  lowest priority, reporting to its file only, giving up after 20 minutes without a heavy slot. Installed with
  `timer-install` once the code is on main.
