# The insights pipeline: the operator's page

Always-current. For the session that is woken when one of the owner's games ends (the orchestrator). The design, the
file formats and the limits are in [`insights.md`](insights.md). **Nothing is kept in a conversation**: every step
reads and writes files under `~/.cache/gen3ai/chrome_addon/insights/` (mode 700), so a restarted or fresh session
starts with `pending` and goes on.

```bash
I() { (cd <the MAIN checkout> && PYTHONPATH=$PWD/src CUDA_VISIBLE_DEVICES="" nice -n 19 \
       taskset -c "$(python -m utils.core_split agent-cpus)" python -m main.insights "$@"); }   # `pending` prints this line in full
I pending          # where every finished game stands, grouped by its next step, with the command for each group
```

## After a game ends (several at once: every command takes several ids)

| step | command | what it does |
|---|---|---|
| 1 | `I facts` | writes the fact sheet of every game that has none or whose sources changed (under 1 s a game) |
| 2 | `I skip ID --why "nothing to review"` | for a game `pending` lists under **skip** (nothing differs, nothing failed by rule, no swing, no note) |
| 3 | dispatch ONE reviewer (`opus-high`) with the prompt: *"Run `I brief ID [ID ...]` (the full command) and do exactly what it prints; you are `<type>`; reply with your counts, every refusal word for word, and what the format would not take"* | the reviewer writes pass one blind, runs `I patterns ID` (which closes pass one and shows the register), writes pass two (every open pattern accounted for), and runs `I check ID` until it passes. A short game you may review yourself, by the same brief |
| 4 | `I check ID ...` | the checker, again, yourself: exit 0 and "the review is taken", or the refusals word for word (warnings are not refusals). A refused review goes back to the reviewer (`SendMessage`) with the refusals; never edit a review yourself. **Run `I facts` before dispatching, not between review and merge**: a refreshed sheet makes the check stale |
| 5 | `I merge ID ...` | the checked reviews into the register: new patterns, what counts for and against, the one question. Also writes each reviewed game's own text, `summaries/<id>.txt`, which the add-on's look-back shows |
| 6 | `I summary ID ...` | prints ONE screen for the owner about these games: send it; then `I sent ID ...`. `I summary --write-missing` (no ID) writes every reviewed game's own text that is missing or out of date, for example after a `reword` |
| 7 | `I answer ID "their words" [--reason "the kind of reason"]` | when the owner answers the game's question (asked in the summary, or typed in the add-on's look-back, which `I facts` picks up by itself) |

Then `I pending` again: it must say `nothing else is pending`, or name only games that wait for the owner's answer.

## The register

```bash
I register show [PATTERN]        # every pattern: state, counts for and against, by model, by condition, by its filter
I register add '{"ev": "state", "pattern": "<id>", "to": "worth testing", "reason": "..."}'
I register add '{"ev": "retract", "target": <event number>, "reason": "..."}'      # undo any earlier event
I register add '{"ev": "reword", "pattern": "<id>", "for": "...", "reason": "..."}'  # say a pattern's text better
I weekly                         # one page for the owner, once a week
```

- **Nobody types a count.** Counts come from `attach` events and from a pattern's `filter`; to change one, add or
  retract an event. The events and their fields: `src/main/insights/register.py`'s docstring.
- `pending` names the three strongest patterns **suggested** for testing (three counted turns for it over two games
  and more for than against, or an owner's remark) and counts the rest; it also counts the noticed patterns with more
  against than for, which are candidates to drop or reword.
  Promotion to `worth testing` is yours; `tested` needs `result: {verdict, numbers, where}` from a measurement on banked
  games; `proposed` (for training) needs a pattern tested true, and **nothing trains without the owner's word**.
- Merging two patterns: `{"ev": "merge", "pattern": "<the one that goes>", "into": "<the one that stays>", "reason": "..."}`.

## Testing a pattern on banked games

For a pattern at `worth testing`: one `opus-high` agent, one process, about half a day. What a test must do is
[`insights.md`](insights.md) §5; the library is `src/main/insights/bank/`.

1. **Rule first.** `VERDICT_RULE.md` in a new handoff folder (outside the repository): the question, the rows, the
   control, the bars, the classes, what each class would mean, the limits. Later changes are dated amendments in it.
2. **Rows.** Look at what earlier tests stored before forwarding again: `switch_rows.py` kept every spectator row's
   observation, action shares, win chance and forecast for the three finals (public December games, and a quarter of the
   past-self games). A test about another moment of the same games is then a score script and no forward.
3. **Run** a step through its `run_*.sh` (the script's header gives the arguments): it goes to the training pin, blinds the
   GPU, takes the agent cores at nice 19 under `scripts/ops/mem_cap.sh`, and skips what exists. The ship gate goes
   first: start when `scripts/ops/gate_lock.sh --status` says `FREE`. The spectator steps need a `live_reader` built from
   the PIN's Rust sources.
4. **Checks before tables**, in a file of their own; a failed one stops the run.
5. **Result** as one JSON beside the rule, then the register: `state ... "to": "tested"` with `result: {verdict, numbers,
   where}`. When the orchestrator wants a ledger entry, the rule, the result JSON and the tables go to
   `designs/research_state/measurements/<read>/` first (remarks on the owner's games taken out, the README saying so) and
   the rows to `~/gen3ai_archive/` with a sha256 manifest: the entry cites those, never `~/.cache`.

Cost, one core: the public December games (2,928 rated logs, 205,400 rows) about an hour of spectator reading and three
forwards; a past-self game about 2 s for both seats.

## Rules that do not bend

1. **No verdicts.** Until a judge has passed its own test (the luck tracker's `<id>.judge.json` with `test_passed`),
   nothing you send the owner says a choice was right or wrong. The summary is worded that way; keep it so.
2. **One question a game at most, none when nothing is surprising.** The reviewer proposes it; the checker allows it
   only about a turn that differed, failed by rule or swung.
3. **Privacy.** The games, sheets, reviews, register and summaries stay under `~/.cache/gen3ai/chrome_addon/`. Never
   paste them into the repo, a commit, a test or an outside service. A reviewer's prompt is the brief command, not the
   game; its working copies go only under `insights/work/` (the brief says so), never a temporary folder.
4. **A reviewer that stalls or returns nothing:** `I pending` shows the game at `review` or `pass two`; dispatch a fresh
   reviewer with the same prompt (pass one, if written and closed, stays; `I patterns ID --reopen` only if pass one must
   be redone, and the review then counts as not blind).

## What a game costs (measured 2026-12-25, one reviewer a game)

Facts: under 1 s of CPU, no tokens. A review: 73, 80, 81 and 92 thousand sub-agent tokens in all (its own start-up
included; the sheet is 3 to 8 thousand of them, the prompt 3 thousand) and 2.5 to 4.7 minutes of wall time, with 6 to 12
tool calls. Your own share is the
dispatch line, the reviewer's report (about a thousand tokens), `check`, `merge` and the summary: 2 to 3 thousand
tokens a game. One reviewer for several games shares the start-up; that was not measured.
