# `main.x77` — X77's tools: the round tools, the end crosses, the slots step, the probe; and where the window chain is

**X77 is RETIRED and was never launched (2026-12-19): everything on this page is built, tested and UNUSED.** X76's
Kakuna label is `DOSE-BELOW-BAR`, so X77's launch condition printed `NOT-LAUNCHED-RETIRE` (exit 4) on X76's record
of record (its PREREG §0 and §18's dated line; ledger 2026-12-19). No X77 run, archive, slot, GO marker or game
exists, and none may: a retired registration is not revived. The code stays because it is the shared code's fourth
parameter set and its tests pin that code; **do not run a command below against a real run, and do not arm the
window chain.** What the page says about a "real X77 run" is about a run that will not exist.

X77 (X76's three swap lineages carried up to EIGHT more rounds of +20M, 620M → 780M, as new fork runs, launched only
under its §0's launch condition) is registered in
[`../research_state/measurements/x77_swap_dose_2026-12-18/PREREG.md`](../research_state/measurements/x77_swap_dose_2026-12-18/PREREG.md).
This page maps §15's row "the archive step, the look's cross, the floor's reader, the end crosses" (GO condition G6;
**built 2026-12-18**) and, in its own section at the end, §15's row "the slots step" (§8.2; **built 2026-12-18**,
needed only after the STOP) and "the probe at an eighth target" (§10; **built 2026-12-18**, needed only after the
STOP). The window chain (§16) is not this package's and not in the repository; its section, the last, says where
it is and what its GO marker holds. NOT built: the post-STOP driver. The launch condition
has no tool: it is the frozen rule file's own command.

**One code, four registrations.** The tools are X72's (`src/main/x72/`, [`x72_tools.md`](x72_tools.md)) under a
fourth parameter set, `main.x72.lineage_spec.LineageSpec` built from `main.x77.spec`'s tables; X74's
([`x74_tools.md`](x74_tools.md)) is the second and X76's ([`x76_tools.md`](x76_tools.md)) the third, and X76's page
is the pattern this one follows: the modules, the commands, the exit codes and the caller's rules are X76's with
`x77` for `x76`, except what this page says. `main.x77.finals`, `main.x77.cross` and `main.x77.floor` are thin entry
points, so `python -m main.x77.<tool>` is ALWAYS X77's. X77 adds ONE field to the parameter set, `cumulative_end` (the
rule text its cumulative cross's family is registered with), and one key to every end cross's report, `rows_round`
(both below); nothing else of the shared code changes. **Nothing here changes a number, a
class or a rule of the registration**; the frozen `x77_rule.py` is never imported, and `src/main/x77/spec_test.py`
pins every restated value to the registration's tables, the recorded round-1 argvs and dry runs, the rule file (RUN)
and the PREREG's literal strings.

## What differs from X76

| | X76 | X77 |
|---|---|---|
| lineages | seeds 7381..7383, `rb_x76_swapdose_s{seed}` | seeds 7391..7393, `rb_x77_swapdose_s{seed}` |
| round 0 | X74's round-4 archive copies | **X76's round-8 archive copies**, read through X76's own `finals.json` and record check, at the three sha256 `main.x77.spec.PARENTS` names (PREREG §2; steps 620,089,588 / 620,061,733 / 620,062,342) |
| targets | 460,000,170 + 20M k | **620,000,170 + 20M k** (round 1: 640,000,170; round 8: 780,000,170) |
| rounds, the round cross, the record check | 1..8; a cross after every second round against the finals of two rounds before; `trunk_precision` `fp32` | the same: `max_rounds` 8, `cross_back` 2, `fp32` |
| names | `x76_swap_dose`, `x76_round_h2h`, `x76_r<k>` | archive dir and label `x77_swap_dose`, family `x77_round_h2h`, request `x77_r<k>` |
| the floor's marks | round start = 460,000,170 in round 1 | round start = **620,000,170** in round 1: 625,000,170 / 630,000,170 / 635,000,170 / the end; round 8: 765,000,170 / 770,000,170 / 775,000,170 / the end |
| end crosses (`--end`) | `x74`, `swap`, `c0`, each once at the read round | **`x76`**, `swap`, `c0`. `swap` and `c0` once at the read round K. **`x76` is the CUMULATIVE cross and is played at more rounds than K** (next row) |
| the cross against round 0 | the read finals × X74's round-4 finals, at K | a round's finals × X76's round-8 finals at **every archived even round from 4 to K, and at K itself when K is odd** (§9): at K = 8, rounds 4, 6 and 8. Each is request `x77_end_x76_r<round>` of the one family `x77_end_x76_h2h`; round 2's is the first look's own cross |
| the report's round | `read_round` | `rows_round` (new, written for every registration) beside `read_round` (kept, same value): see the rules below |

Unchanged, shared constants of `src/main/x72/`: the training pin `9e97cad5`, the play pin `333a73dd`, the lever
(`ent_coef` 0.0, `magnet_kl_coef` 0.05, `magnet_refresh_steps` 2,000,000), the four archived files, `finals.json`'s
schema, the cross's protocol (9 cells × 4,000 mirrored pairs, ONE look a work dir), the floor (0.2419 nats, read
from CE-3d's banked record) and its statistic. The `swap` end cross finds the three banked swap finals through the
chain of round 0s (X77 → X76 → X74 → X72, `LineageSpec.root()`), in the run archive at X72's registered sha256.

## What the window chain calls

`PYTHONPATH` = the checkout's `src`; `K` is the round (1..8); `L` is a LOOK round (2, 4, 6, 8).

```bash
python -m main.x77.finals verify --round 0          # X76's round-8 copies at the registered sha256
python -m main.x77.floor read --round K --mark 5M --out <J>/r<K>.floor_5M.json   # also 10M, 15M, end; --seed 739N
python -m main.x77.finals archive --round K         # after EVERY round's three launches pass, before the next launch
python -m main.x77.finals verify --round K
python -m main.x77.cross drive --round L --pin-dir <checkout at 333a73dd> --work-dir <W> --device cuda
python designs/research_state/measurements/x77_swap_dose_2026-12-18/x77_rule.py decide-round L <W>/h.json
```

After the STOP, K the READ round the stop record names (`next.read_round`); §9 plays these only when K ≥ 4, each
once, each in its own work dir, on the card:

```bash
# the cumulative crosses: one command a round R in {4, 6, ... up to K} plus K itself when K is odd
python -m main.x77.cross drive --end x76  --round R --pin-dir <checkout at 333a73dd> --work-dir <W_R> --device cuda
python -m main.x77.cross drive --end swap --round K --pin-dir <checkout at 333a73dd> --work-dir <W1> --device cuda
python -m main.x77.cross drive --end c0   --round K --pin-dir <checkout at 333a73dd> --work-dir <W2> --device cuda
```

At K = 8 that is five crosses (rounds 4, 6 and 8 against round 0, then `swap` and `c0`), ≈ 2.4 GPU-h by §9's
figure. **The tool checks neither K ≥ 4 nor which rounds §9 lists**: it plans an end cross at any archived round
1..8, so the caller chooses the rounds.

## Rules a caller must know

- **An end cross's `--round` is the round whose finals are the ROWS, and the tool cannot tell whether it is the read
  round.** `report.json` carries it as `rows_round` and, with the same value, as `read_round`, the key X72's, X74's
  and X76's banked reports carry. For `swap`, `c0` and the cumulative cross at K the two mean the same. **For X77's
  cumulative crosses at rounds below K, `read_round` is NOT the stop rule's read round**: read `rows_round`, and
  take K from the stop record. The same words in the tool's log lines ("at read round R") are the shared code's,
  written for a cross played at K only; at a round below K they name the ROWS' round. **The family
  `x77_end_x76_h2h` is registered with its own rule text** (`LineageSpec.cumulative_end`, X77's alone): "the
  CUMULATIVE cross, a round's finals x X76's three round-8 finals (the registration's round 0) … played once a round
  after the STOP (every archived even round from 4 to the read round, and the read round itself when it is odd; one
  request a round)"; X72's, X74's and X76's end crosses and X77's `swap` and `c0` keep "the read finals x …, once
  after the STOP" (§15's wording item, settled by this build).
- **`--end x76 --round 2` plays nothing**: it IS round 2's cross (X77's first look, whose columns are round 0), read
  from request `x77_r2`; if that request holds no row the answer is exit 7, never a replay. At every other round,
  odd ones too, `--end x76` is its own cross. Rounds 4, 6 and 8 therefore have TWO crosses with the same rows: the
  look (`drive --round L`, columns = round L − 2, family `x77_round_h2h`, decided by the rule) and the cumulative
  one (columns = round 0, REPORTED, no class).
- **The cumulative crosses are separate requests of one family.** A ledger that holds round 4's rows leaves round
  6's cross with nothing to read (exit 7) until it is played, and a work dir belongs to one of them: `drive` for
  another round in a used work dir is a HOLD (exit 5).
- **An odd round has no ROUND cross** (exit 3, `X77 plays no cross after round K: a look is every 2 rounds`), as in
  X76; the archive step and the floor reader run after EVERY round.
- **Round 0 is read from X76's archive, never from X76's run dirs**: a moved or thinned run dir does not change it,
  and a copy that no longer matches X76's `finals.json` or `main.x77.spec.PARENTS` is a refusal (exit 3). It honours
  `$GEN3AI_ARCHIVE_DIR` like X77's own copies; `--archive-root` moves only X77's.
- **Each registration's CLI refuses another's work dir**: X72's, X74's and X76's readers refuse an X77 plan and
  X77's refuses theirs, writing nothing. For a plan of a round the refusing registration has (X72 and X74: 1..4) the
  refusal is exit 3. **For an X77 or X76 `swap` / `c0` or round-cross plan of a round past 4, X72's and X74's
  `read` stops on the round check as an uncaught error (a traceback, exit 1) instead of exit 3**: still nothing
  read and nothing written, and no chain calls one registration's reader on another's work dir. Not changed here.
- **The trunk-precision check is X76's and X77's**; X72's and X74's record checks do not read it.

## Verified by execution, and not

- **Executed on CPU, on the box's real files (read-only, 2026-12-18, before any X77 launch):**
  `main.x77.finals verify --round 0` passes on X76's round-8 archive copies (the three registered sha256, steps
  620,089,588 / 620,061,733 / 620,062,342); `main.x77.floor read --round 1 --mark 5M` is NOT-READY (no run dir,
  exit 5; floor 0.24188438802957535 nats); `main.x77.cross plan --round 1` refuses (no cross after round 1),
  `--round 2` and `--end x76 --round 4` refuse (not archived), `main.x77.finals verify --round 9` refuses, all
  exit 3, nothing written. Under the shared code, `main.x76.finals verify --round 8` passes as before.
- **Tested on synthetic runs** (X76's synthetic world with X76's rounds 1..8 archived by X76's own step, X77's
  parents patched to the round-8 copies): the archive step for eight rounds (round 1 a fork of X76's final, rounds
  2..8 restarts) and every record guard alone; the round cross's plan for rounds 2, 4 and 8, its read, driver argv
  and the frozen rule's `decide-round` on its `h.json` for k = 1..8; the cumulative crosses at rounds 4, 6 and 8 and
  at odd rounds 5 and 7, round 2's reuse, `swap` and `c0` at read rounds 4, 5 and 8, their reports with
  `rows_round`; the floor's marks of rounds 1 and 8, round 1's fork replayed stage by stage in the launcher's real
  write order, the frozen rule's `floor` and `floor-stop` on the reader's numbers; round 9 refused everywhere;
  X72's, X74's and X76's suites unchanged and unedited.
- **UNVERIFIED:** anything on `cuda` (no lease was held); every guard on a REAL X77 run (none exists: a false
  refusal is a HOLD, never a wrong read); the floor on a live X77 fork; any cross of X77 played at all, the
  cumulative ones among them (X76 played its cross against round 0 once, at K = 8).

## The slots step

X77's PREREG §8.2 (the one planned amendment of the Kakuna read) as a tool, §15's row "the slots step" (**built
2026-12-18**, needed only after the STOP). It is X76's slots step with X77's names, **by parameterisation**: the
code is `src/main/x76/slots.py`, which takes a registration's parameter set (`main.x72.lineage_spec.LineageSpec`;
X76's is its default), and `src/main/x77/slots.py` is a thin entry point that passes `main.x77.spec.x77_spec()`.
The registration is bound by module name, never by a flag: `python -m main.x77.slots` is ALWAYS X77's and
`python -m main.x76.slots` keeps its behaviour and messages ([`x76_tools.md`](x76_tools.md);
`src/main/x76/slots_test.py` passes unedited). Nothing here changes a number, a class or a rule of the
registration; the frozen `x77_rule.py` is never imported, and `src/main/x77/slots_test.py` pins every restated
value to the PREREG's literal strings, the registered `read_spec_kakuna.json` and the rule file (RUN).

```bash
# §8.2, off the card, after the arm's STOP with a read round K >= 4.
# <stop record> = X77's journal's decide_r<k>.json, or floor_stop_r<k>.json after an ENT-FLOOR stop
python -m main.x77.slots fill --decision <stop record> [--dry-run]   # verify six archive copies, copy, hash, stage slots_K<K>.json
#   the orchestrator commits the dated amendment with slots_K<K>.json beside the PREREG, after the chain's end line
python -m main.x77.slots mark --decision <stop record> --amendment <that commit> [--dry-run]   # the marker line, once
python designs/research_state/measurements/x77_swap_dose_2026-12-18/x77_rule.py verdict <record.json> <probe verdict.json | NOT-READ> <the committed slots_K<K>.json>
```

What is X77's (from `main.x77.spec`, each pinned by test to the registration):

| | X76 | X77 |
|---|---|---|
| the six slots | `prev_s738N` (round K − 1, arm `hi1`), `end_s738N` (round K, arm `hi2`) | **`prev_s739N`**, **`end_s739N`** (N = 1, 2, 3) |
| the slots root | `<gen3ai archive>/x76_swap_dose/kakuna_slots/` | **`<gen3ai archive>/x77_swap_dose/kakuna_slots/`**, filled only from `<gen3ai archive>/x77_swap_dose/finals/` |
| the spec's `min_step` | 520,000,170 (`prev`) / 540,000,170 (`end`) | **680,000,170** (`prev`: round 3's target) / **700,000,170** (`end`: round 4's); `quiet_s` 300 |
| the marker line, in `kakuna_slots/SLOTS_VERIFIED` | `X76 KAKUNA SLOTS VERIFIED round=<K> amendment=<full sha>` | **`X77 KAKUNA SLOTS VERIFIED round=<K> amendment=<full sha>`** |
| the stop record | `x76_rule.py`'s, in `~/.claude/jobs/x35/x76/` | **`x77_rule.py decide-round` / `floor-stop`'s output**, in `~/.claude/jobs/x35/x77/` |
| the committed slots file | beside X76's PREREG | `designs/research_state/measurements/x77_swap_dose_2026-12-18/slots_K<K>.json` |
| the printed prefix | `[x76 slots]` | `[x77 slots]` |

Shared, equal in both registrations: read rounds 4..8; the three slot files (`final_model.zip`,
`model_config.json`, `metadata.json`); `slots_K<K>.json` =
`{"read_round": K, "slots": {"prev_s7391": "<sha256 of final_model.zip>", …, "end_s7393": "…"}}` in the same
serialisation (`json.dumps(doc, indent=1)` and a newline); `amendment_K<K>.md` (the amendment's FACTS); exit codes
0 done, 2 usage, 3 refused.

### Rules a caller must know

- **The slots step takes K from the chain's stop record, not from a typed K.** `slots fill` and `slots mark` read
  `--decision`: `x77_rule.py decide-round` / `floor-stop`'s output under the chain's own journal name
  (`decide_r<k>.json`, or `floor_stop_r<k>.json` for an `ENT-FLOOR` stop; another name is refused), and refuse
  anything that is not a STOP the rule can write (the arm label, the round and the read round must agree as
  `next_action` gives them: `PLATEAU-AT-REACH` reads k, `DOSE-HARM` k − 2, `NOT-AT-PLATEAU-AT-CAP` 8, `ENT-FLOOR`
  k − 1) or whose read round is below 4.
- **The tool cannot see where the file came from, nor which registration's chain wrote it.** X77's rule equals
  X76's on every input (§6.3) and both chains use the same file names, so a stop record of X76's journal is
  accepted by `main.x77.slots` as a record: passing the file of X77's JOURNAL (`~/.claude/jobs/x35/x77/`) is the
  caller's rule. What the tool does bind is the files: it reads only X77's archive copies
  (`rb_x77_swapdose_s739N`, each re-verified against its `finals.json` and the record check: X77's parents, steps
  and fp32) and writes only X77's slots root. A chain abandoned without a STOP record is outside the tool.
- **`fill`** re-verifies the archive copies of rounds K − 1 and K, copies the three files into each of the six
  slots (hashed in the copy and after; file times kept), and writes there `slots_K<K>.json`, byte for byte the file
  §8.2 has committed beside the PREREG, and `amendment_K<K>.md`; the amendment's prose is its author's.
- **`mark` writes the marker ONCE**, only when the staged slots file is the stop record's read round's, the commit
  is on `main`, is the commit that ADDS `slots_K<K>.json` under X77's registration dir (its parent carries none; a
  later commit is refused) equal (as JSON) to what the archive copies hash to now, X77's `PREREG.md` at that commit
  names all six sha256, `main` still carries that file, and every slot file still hashes equal to its archive
  copy. "On main" is the LOCAL `main` branch of the checkout the tool runs from: run it from main after the ship's
  push. **It cannot see whether a chain is still live**: committing the amendment only after the end line of every
  chain that checks the registration dir stays the committer's rule (§8.2, §16).
- **The slots step writes only under the slots root**: a root inside ANY git checkout (the registration dir with
  it), `models/` or the finals archive is refused, and the registered slots root takes its files only from the
  registered finals archive (`--archive-root` elsewhere is for a scratch `--slots-root`). It never overwrites a
  slot file with other bytes and refuses on ANY mismatch (exit 3, every problem named): an archive copy, a slot
  holding other bytes or another file, a slot dir or file that is a symbolic link, a slots file of another read
  round, a marker of another round or commit. Both commands may be re-run (the same bytes are left as they are;
  after a hard kill the refusal names the `.<file>.tmp-<pid>` to remove first); `--dry-run` runs every check and
  creates nothing. The check of the PLAYED slot files against the amendment stays `x77_rule.py verdict`'s own.

### Verified by execution, and not

- **Executed on the box's real files (read-only, `--dry-run` only, 2026-12-18, before any X77 launch):** a K = 4
  stop record (the frozen rule's own `floor-stop 5` output, in a scratch dir) is read as `ENT-FLOOR`, read round 4,
  and `fill --dry-run` refuses (exit 3) because none of the six X77 archive copies of rounds 3 and 4 exists;
  `mark --dry-run` refuses (exit 3) with no slots file. Nothing was written under the archive.
- **Tested on synthetic archives and a scratch git repository** (X77 round runs as the launcher leaves them: round
  1 a fork of X76's round-8 archive copy, rounds 2..8 restarts, fp32): the restated values against the PREREG, the
  registered read spec (the six slot dirs, `min_step`, `quiet_s`, the marker file and line) and the frozen rule
  (`SLOT_LABELS`, `slot_round`, `MIN_READ_ROUND`, `next_action` for every (round, outcome, floor), its CLI's
  output); the fill at K = 4, 5, 6 and 8, whose slots file and files the frozen rule's own `slot_problems` accepts
  (and refuses under another K); every mismatch above, each writing nothing; a file torn under the copy, at its
  source, or after it is in place; the marker against the read's own settled rule
  (`main.reads.models.settled_final`: WAITING before the line, settled after) and the read's copy step on a filled
  slot; a commit off main, before or after the amendment's, without the file, with another file, a PREREG that
  omits a sha256, a `main` that moved, a stop record of another read round; the module-name binding (X76's module
  on the same record sees none of X77's copies and writes nothing); X76's suite unchanged.
- **UNVERIFIED:** a fill on real X77 copies and a mark against a real amendment commit (neither exists before the
  STOP); X77's chain's real STOP record (the chain is not built); that the registered slots root is writable at
  the STOP (the directory `x77_swap_dose` does not exist before the first archive step).

## The probe at an eighth target, with the seven-target fallback

`python -m main.x77.probe` (`src/main/x77/probe.py`, **built 2026-12-18**) is the row "the probe at an eighth
target" of §15 of
[`../research_state/measurements/x77_swap_dose_2026-12-18/PREREG.md`](../research_state/measurements/x77_swap_dose_2026-12-18/PREREG.md),
needed only after the STOP and only when the read round K is 4..8 (§10, §16 step 7). It is X76's probe
([`x76_tools.md`](x76_tools.md): X71's design in `main.x72.probe`, its exit codes, launcher flags, the
`card --dry-run` behaviour from an agent's shell, the play commit `62c4fe05`) on ONE new target, tag **`end3`** =
the round-K ARCHIVE COPY of X77's lineage 1 (seed 7391), responders `rb_x35_x71_end3_s7111` / `s7112`,
`D = L(end3) − L(c0)`, verdict `x77_probe_verdict.json`. What is new is §10's pooling RULE. **Nothing here changes a
number, a class or a rule of the registration**; the frozen `x77_rule.py` is never imported, and
`src/main/x77/probe_test.py` pins every restated value to the PREREG's literal strings, to the rule file (RUN), to
the registration's `probe_power.log` and to X71's frozen rule asked about eight and about seven targets.

### The commands

`PYTHONPATH` = the checkout's `src`; `K` is the READ round the stop record names (`next.read_round`), typed by the
caller.

```bash
python -m main.x77.probe card --round K [--dry-run]     # the two responders' launch lines; --dry-run RUNS each dry run
python -m main.x77.probe record-check --seed 7111       # also 7112: X71's G6, once the responder wrote its record
python -m main.x77.probe pooling                        # §10's rule on the repository NOW: eight or seven, and why
python -m main.x77.probe plan --round K                 # the read's files, judged, and the pooling now; nothing played
python -m main.x77.probe drive --round K --play-dir <checkout at X71's play commit> --work-dir <W>
python designs/research_state/measurements/x77_swap_dose_2026-12-18/x77_rule.py verdict <record.json> <W>/x77_probe_verdict.json <the committed slots file>
```

`card`, `argv` and `record-check` never read the pooling rule (the target and the responders are the same under
both poolings). `pooling` and `plan` PREVIEW it and record nothing. Exit codes are `main.x72.probe`'s; `pooling`
exits 0 (eight or seven) or 3 (refused).

### The pooling rule as built (§10)

X76's probe was unread at the registration, so its verdict has no path or sha256 the code could pin as
`main.x76.probe` pins X74's. The tool FINDS it; nothing is typed.

| what the tool finds | result |
|---|---|
| no file committed on the LOCAL `main` under `designs/research_state/measurements/x76_swap_dose_2026-12-12/` is an X76 probe verdict (a `.json` whose top-level `schema` is `x76_probe_verdict_v1` and whose `plan.rehearsal` is false). A file only in the working tree, staged, or on another branch is not committed | **SEVEN** targets (X71's four, `plat`, `end`, `end3`), t(0.975, 7) = 2.365; reason `no X76 probe verdict is committed …` |
| more than one such file, with different bytes | **REFUSED**, exit 3: a HOLD for the orchestrator. The tool never picks. Copies with the same bytes are one verdict (the first path in sorted order is recorded, the rest under `also_at`) |
| one, whose working copy in this checkout is not byte-equal to the committed blob (changed or missing) | **REFUSED**, exit 3: a dirty record. Run from a checkout at `main` |
| one, clean, and all three checks hold | **EIGHT** targets (the seven and X76's `end2`), t(0.975, 8) = 2.306 |
| one, clean, and a check fails | **SEVEN**, every failed check named in the recorded reason (§10's "otherwise": a failure of X76's link is not a refusal) |

The three checks of the one candidate: **(i)** it is X76's probe of X76's read final: schema, X76's PREREG as its
`prereg`, `plan.tag` `end2`, not a rehearsal, `round` and `plan.round` 8, `plan.target_sha256` equal to
`end_s7381` of X76's committed `slots_K8.json` (read at the sha256 `x77_rule.py` pins; a slots file that moved is a
refusal). This is the identity `x77_rule.py`'s `X76_PROBE` check uses. **(ii)** its class of `end2` is one of X71's
four read classes: `INCONCLUSIVE` (or no class) is not pooled. **(iii)** it is the same game as the eighteen banked
cells this checkout verifies under X76's own probe spec: `main.x72.probe.upstream_cells`, the check `main.x76.probe`
runs on X74's verdict (X71's twelve cells, chunks and play commit; the earlier probes' cells and the verdict they
were read from; transport, regime, seed and counts; team files; the three `end2` cells and their by-team sums).

**Only X76's link is dropped.** Under SEVEN the banked chain ends at X74's link, the one X76's own spec names; a
failure of X74's, X72's or X71's link is a refusal (exit 3) under both poolings, when the rule is read and at every
later command.

**The choice is made once a work dir.** The first `drive` that gets as far as its plan writes the block `pooling`
into `<W>/plan.json`, and the verdict carries the same block (top level, and inside its `plan`):

```
"pooling": {"rule": "PREREG §10", "targets": 8 | 7, "x76_cells": "pooled" | "not pooled", "multiplier": …,
            "reason": "…", "x76_verdict": {"path", "sha256", "commit", "committed"} | null,
            "main": "<main's commit when the rule was read>", "evaluated_at": "<UTC>"}
```

`commit` / `committed` are the commit on `main` that last changed the file (the one that added a record written
once) and its committer date. `x76_verdict` is also filled when a committed verdict was judged and NOT pooled. A
later `drive` on the same work dir uses the recorded choice and does not read `main` again: a verdict committed
after the plan changes nothing there, and under an EIGHT plan the file must still hash to the recorded sha256 and
still pass check (iii), else exit 3 (never a read on seven). A finished work dir answers with its verdict. A
rehearsal records its own choice in `<W>/rehearsal_plan.json` and freezes nothing for the read.

**Reported, no class:** the verdict's `reported` is `L(end3) − L(end)` under both poolings (the shape every earlier
probe's `reported` has); `reported_also` is `{"end2": L(end3) − L(end2)}` when X76's cells are pooled and `{}` when
they are not. Both use the pooling's own multiplier and pooled responder variance.

**In the shared code** (`src/main/x72/probe.py`; X72's, X74's and X76's specs, plans, verdicts, messages and
refusals are unchanged and their test files pass unedited): `ProbeSpec.pooling` (the block; none for the earlier
probes), `ProbeSpec.also_reported` (the verdict's `reported_also`; none for the earlier probes),
`ProbeRefused.problems` (the names of an upstream verdict's failed checks, which the recorded reason quotes), a
`resolve` hook on the CLI (the entry point chooses the spec after the arguments are parsed) and "eight" among the
target counts a message spells.

### Rules a caller must know

- **The tool cannot see when X77's arm stopped.** §10 words the condition "committed … when X77's arm stops"; the
  tool evaluates it when the read is first planned, which is days later (the responders must have finished). The
  block's `x76_verdict.commit` and `committed` are there so the reader checks them against the STOP. Whether a
  verdict committed after the STOP and before the plan may be pooled is the orchestrator's ruling; a caller who
  wants the rule frozen at a known moment runs `drive` (or reads `pooling`) at that moment.
- **Run it from a checkout at `main`.** "Committed" is the LOCAL `main` branch of the repository the tool runs in
  (a worktree shares it); the bytes it then pools are the working copy's, which must equal the committed blob.
- **`plan` and `pooling` are previews.** Only `<W>/plan.json` binds a read. Two work dirs made on either side of
  X76's verdict landing differ in their pooling; the one whose verdict goes to `x77_rule.py verdict` is the read's.
- **`x77_rule.py verdict` takes the verdict FILE** and itself refuses one that is not X77's probe of the read
  final (schema, prereg, `plan.tag`, `plan.rehearsal`, `round`, `plan.round`, `plan.target_sha256` against the
  amendment's slots file's `end_s7391`), so the caller's manual check of X76's days is the rule's now. It reads no
  `pooling`: which pooling applied is quoted from the verdict by whoever writes the ledger entry.
- **Nothing binds `--round` to the stop record** (X74's design, unchanged): the caller types K. One work dir a read
  round.
- **A read round below 4 has no probe**: `card`, `argv`, `plan` and `drive` refuse rounds 0..3 and 9 (exit 3)
  before the repository is read, even when the round is archived. After an `ENT-FLOOR` stop K can be odd (5, 7).
- **Building a spec by hand does not skip the rule**: `main.x77.probe.x77_probe_spec()` with no pooling choice is
  the card's spec, and a plan or a verdict under it is refused.
- **The responders' precision is not checked** (§10 types none; a fork keeps its parent's `fp32`), as for X76.

### Verified by execution, and not

- **Executed on CPU on the box's real records (read-only, 2026-12-18, X77 not launched, `main` at `fd61b6040`):**
  the banked chain under X76's probe spec verifies (X71's twelve chunks against its `SHA256SUMS`, X72's and X74's
  verdicts at their pinned sha256: eighteen cells, six targets); `pooling` reads SEVEN (`no X76 probe verdict is
  committed under …/x76_swap_dose_2026-12-12/ on main (fd61b6040)`; the directory holds two `.json` files, neither
  a probe verdict), and X77's spec under it banks those same eighteen cells; `card --round 3` refuses (below 4),
  `card --round 4` and `plan --round 4` refuse (round 4 not archived), all exit 3; `record-check --seed 7111`
  exits 5 (no record yet).
- **Tested on synthetic runs, archives and a scratch git repository** (`src/main/x77/probe_test.py`; X76's own
  probe is read there by X76's tool at its round 8, pooled over the real eighteen cells, to make the verdict the
  rule looks for): the statistic against X71's frozen `classify` asked about eight and about seven targets (600
  seeded cell sets each, every class), rule 8, the pooled variance, both reported differences; every row of the
  table above, sixteen ways a committed verdict fails a check (each named in the reason, and the frozen
  `x77_rule.py`'s own identity check of X76's probe agreeing on which are X76's probe), five files that are not
  candidates; the choice frozen by the plan (a verdict committed after it; a changed file under an EIGHT plan; a
  finished work dir; a rehearsal; a work dir of another tool); X74's, X72's and X71's links broken under both
  poolings; the frozen rule's `probe_class` accepting a verdict written at eight and at seven targets for the read
  round and target, and refusing it for another; rounds 0..3 and 9; the card and the CLI. X72's, X74's and X76's
  probe suites pass unedited.
- **UNVERIFIED:** the rule on a REAL committed X76 probe verdict (none exists; its real path and layout under the
  measurement directory are unknown, which is why the tool searches the whole directory); `card --dry-run` on a
  real X77 target; the read on real `end3` responders; anything on `cuda`.

## The window chain (outside the repository)

§15's row "the window chain" and §16's build spec (**built 2026-12-18**, staged before §0 allows a launch; G6). It is
not this package's and is not committed, as X76's was not: three files in the box's archive dir, beside X76's banked
chain, `~/gen3ai_archive/x77_window_chain.sh` (the chain), `x77_window_helper.py` (its classifiers: every one reads
files and prints one verdict line) and `x77_window_fixtures.py` (the chain itself run end to end in sandboxes). It
is X76's chain as it ran (24 launches, eight archives, four crosses, no HOLD) under X77's names, plus §16 step 1.
Journal `~/.claude/jobs/x35/x77/`; lines `X77W: …` appended to `~/.claude/jobs/x35/status.txt`.

```bash
CUDA_VISIBLE_DEVICES="" bash ~/gen3ai_archive/x77_window_chain.sh --check   # CPU only, any time: PASS / FAIL / NOT-YET; writes only a scratch dir
bash ~/gen3ai_archive/x77_window_chain.sh arm                               # the ONE verb: the Training session, nice 0, the card visible, the lease held
```

- **The GO marker `GO_X77` has five required keys** (X76's had two), one `key=value` a line; `note=` is optional:
  `commit=<40 hex>`, `go_by=<who, YYYY-MM-DD>`, `x76_record=<repo path of X76's record of record>`,
  `x76_record_sha256=<64 hex>`, `x76_probe_verdict=<repo path of X76's committed probe verdict file | NOT-READ>`.
  Both paths are `.json` files under X76's measurement directory; a typed probe class, a path elsewhere, a short
  sha256 or X76's two-key form is refused and nothing is run.
- **G0 is the first thing every arm does** (`ARM 0`): the marker is read, the rule file is hashed equal to the
  registration commit's own file (from git objects), the record (and the probe verdict file, when one is named)
  must be a committed file of `main`'s HEAD unchanged in the working tree, and then
  `x77_rule.py launch-condition <x76_record> <x76_probe_verdict> <x76_record_sha256>` must exit 0 AND print
  `"launch": "LAUNCH-ALLOWED"`. Anything else is ONE `X77W: HOLD: launch condition <output>` line and exit 3, with no
  other check run and nothing launched: `RETIRE` for exit 4, `WAIT` for exit 5, `REFUSED` for exit 3, `NOT-ALLOWED`
  for an exit 0 whose output is not `LAUNCH-ALLOWED`, `UNREADABLE` for an output that is not one JSON object, `NOT
  RUN` when the marker is missing or unusable (a FIRST arm waits up to seven days for the marker; a re-arm does
  not). The line prints X76's label, its probe class and the standing candidate, never a number of X76's read. The
  rule's output is kept as `g0.c<chain pid>.json` in the journal.
- **§0's dated line is checked at ARM 2** (G0's second half, with G7): the PREREG at the GO's commit must be the
  registered text with text APPENDED to §18 that carries a date, the marker's record path VERBATIM (the full
  repo-relative path, not a relative link), its sha256 (all 64 lower-case hex digits) and X76's label `DOSE-PAYS`
  (free text otherwise: backticks, several lines); dated `### Amendment n (YYYY-MM-DD …)` headings may follow. The
  registered text unchanged, a changed body, a changed registered §18 text, a dated line of another record or
  sha256, or any appended line that begins `RETIRED <date>` (a retired registration is never launched) is a HOLD.
  So the order is: commit X76's record, run the launch condition by hand, append the dated line, land it, then
  write the marker naming that commit.
- **The launch condition is run once an arm, as registered, not before each launch**: one arm can run for days, so a
  marker or a record that changes mid-window is seen at the next arm. **A re-arm whose launch condition no longer
  holds launches nothing and signals nothing**: a launch or a cross driver of this chain that is still alive goes
  on unwatched (no banner check, no floor mark; the marks are read late, disclosed, at the next successful arm), and
  the HOLD line names it. Treat a launch-condition HOLD beside a live launch as urgent.
- Everything else is X76's chain: ARM 1 (X76's end line, nothing live, an empty card), ARM 3 to 8 (the frozen rule,
  the parents, the play checkout and pin tag, the tools, the lease, the core split), then per launch the argv gate,
  the dry run with the card, G4, the child starts and the banner, the load gates, the floor's marks, §11's VOID list,
  the archive after every round, the cross and `decide-round` after every second round, `BANKED KAKUNA CELLS MAY
  START` once, the end line at the stop decision. One change of X76's code beside G0: the check that a new launch's
  pid is its launcher reads the pid's argv once, where X76's read it twice and could call a launcher that had just
  exited "not this launch's launcher".

**Verified by execution, and not.** `--check` on `main` (2026-12-18, the files at sha256 `86b31c20857c8be0…` / `00a6eecd9da8ea91…` / `e2e2b72f277a5879…`): 209 PASS, 0 FAIL, 7 NOT-YET; the fixtures alone 323 PASS. An independent review of the three files against §16 found no path to a launch, a card dry run, a cross or a signal that does not pass a `LAUNCH-ALLOWED` of the same arm; its seven minor findings are folded in (fourteen mutations of the launch condition's handling each fail the fixtures). It covers the
static guards (one launch site, one signal site, G0 first, no write outside the journal), the helper's self-tests
under X77's, X76's and X74's names, every constant against the frozen rule and the PREREG's text, the real rule's
`launch-condition` command line on a record that does not exist (exit 3) and without a sha256 (exit 2), ARM 0's
file checks and ARM 2 on a scratch git repository with a stand-in record, the three round-1 dry runs from an agent
shell (exit 3 at the hidden card and nice 19 only), the gates on X76's and X74's real launch records, and the
fixtures (the launch condition at each of its outputs, a record whose sha256 is not the marker's, an exit 0 that is
not `LAUNCH-ALLOWED`, a missing marker, a re-arm beside a live launch or cross driver, a dry run with another role, the clean path to the cap, `FLAT` at rounds 4 and 2, `LOSS` at 6, the floor in
rounds 3 and 5, every VOID, G4, the pause marker, a gate FATAL, every crash point), on sandbox status files built
from the real interleaved lines of the earlier window chains. **UNVERIFIED:** the launch condition on X76's real
record and probe verdict file (they did not exist; `--check` never looks for them); ARM 0 and ARM 2 on a real GO
marker; anything on the card (the dry run from a nice-0 shell, a launch, the banner, the floor on live rows, a
cross); a real crash resume.
