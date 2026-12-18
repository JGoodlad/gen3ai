# `main.x77` — X77's tools: the round tools and the end crosses

X77 (X76's three swap lineages carried up to EIGHT more rounds of +20M, 620M → 780M, as new fork runs, launched only
under its §0's launch condition) is registered in
[`../research_state/measurements/x77_swap_dose_2026-12-18/PREREG.md`](../research_state/measurements/x77_swap_dose_2026-12-18/PREREG.md).
This page maps §15's row "the archive step, the look's cross, the floor's reader, the end crosses" (GO condition G6;
**built 2026-12-18**). NOT on this page, each a separate build unit of §15 with its own review: the slots step
(§8.2), the probe at an eighth target (§10), the window chain (§16) and the post-STOP driver. The launch condition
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
