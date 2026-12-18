# `main.x72` — the tools X72's registration owes

X72 (the swap forks carried toward their plateau) is registered in
[`../research_state/measurements/x72_swap_plateau_2026-11-25/PREREG.md`](../research_state/measurements/x72_swap_plateau_2026-11-25/PREREG.md);
its §15 lists tool paths as "NOT built". This page is the map of the ones that now exist, in `src/main/x72/`. Each
module's docstring is the detail of record (what it refuses, every file it writes). **None of them changes a number,
a class or a rule of the registration.** The frozen rule files (`x72_rule.py`, X71's `x71_rule.py` and `read_x71.py`)
are never imported and never edited: each tool restates the tables it needs and its tests pin every restated value
to the frozen files. The one exception is a statistic: the end crosses RUN X70's frozen `screen_rule.py` for its
`rect_stat` (§9 registers that function; no copy of it lives in `src/`).

**One code, a parameter set a registration (2026-12-04).** `main.x72.finals`, `cross` and `floor` take a parameter set,
`main.x72.lineage_spec.LineageSpec` (`spec=`; the default is X72's, built from `main.x72.finals`' tables at each
call). X74 runs the same three tools under its own (`python -m main.x74.<tool>`, [`x74_tools.md`](x74_tools.md));
since 2026-12-07 also the end crosses (X74's are three: `ends()`) and the probe (`main.x72.probe.ProbeSpec`; X74's
is the sixth target, with X72's `plat` cells banked beside X71's twelve and a `card` subcommand for the launch lines);
X72's names, files and outputs are unchanged (its round-1 cross re-read from the ledger re-derives
`record/decide_r1.json` exactly). The floor reader carries X73's two fixes of 2026-12-03: a run dir with no
`metadata.json` yet, or with an events file still a `*.tmp`, is NOT-READY until a row passes the mark (then REFUSED),
and a torn record is refused (it used to read as a fresh run with no fork boundary). Since 2026-12-12 the spec also
carries what X76 ([`x76_tools.md`](x76_tools.md)) changes: the rounds a registration has (`max_rounds`; 4 here and
for X74), how many rounds back the round cross's columns are (`cross_back`; 1 here and for X74: a cross after every
round) and an optional `trunk_precision` the record check reads (none here or for X74). Since 2026-12-15 the
probe's spec carries X76's seventh target: `ProbeSpec.upstream` is a CHAIN that `banked` walks (X76 reuses X74's
`end` cells beside the fifteen X74 pooled) and `min_round` is the lowest read round with a probe (1 here and for
X74; 4 for X76). Since 2026-12-18 X77 ([`x77_tools.md`](x77_tools.md)) is a fourth parameter set of `finals`,
`cross` and `floor`; it adds one field, `cumulative_end` (the rule text its cumulative cross's family is registered with),
and an end cross's `report.json` now carries `rows_round` beside `read_round` (the same value, the round whose finals are the rows: X77 plays its cross against round 0 at rounds
below the read round, where the older key's name is wrong). The probe's spec carries X77's eighth target since 2026-12-18 ([`x77_tools.md`](x77_tools.md)): X77's entry point
chooses the spec by its registration's pooling rule (the chain's last link is X76's committed verdict, or the chain
ends at X74's link and the read pools seven targets), and the spec carries that choice into the plan and the verdict
(`ProbeSpec.pooling`) and a second no-class difference (`ProbeSpec.also_reported`, the verdict's `reported_also`);
neither is set here, for X74 or for X76, whose plans and verdicts are unchanged.

| module | job (PREREG §) | what it hands on |
|---|---|---|
| `main.x72.finals` | the ARCHIVE COPIES of a round's three finals (§3): the copy step, and the sha256-and-record check every cross and read goes through | `~/gen3ai_archive/x72_swap_plateau/finals/r<k>/<run>/` with a `finals.json` |
| `main.x72.cross` | the round cross (§5): plan, driver, reader. Round-k finals × round-(k−1) finals, 9 cells × 4,000 mirrored pairs, X70's protocol at the play pin `333a73dd`, ONE look | `<work dir>/h.json`, the input of `x72_rule.py decide-round` |
| `main.x72.cross --end` | §9's two REPORTED end crosses, after the STOP, when the read round R ≥ 1: the round-R finals × the three banked swap finals (9 cells × 4,000 pairs) and × the eight banked C0 finals (24 cells × 1,000 pairs); same pin, protocol and cell rule | `<work dir>/report.json`: the matrix and X70's `rect_stat` interval, no class; never an `h.json` |
| `main.x72.floor` | the entropy floor's reader (§7): the mean of a lineage's last 20 entropy points at a mark, against 0.2419 nats | a JSON read and an exit code |
| `main.x72.probe` | the exploitability probe at a FIFTH target (§10): the two responders' argv, their record check, the read that pools X71's twelve banked cells with three new ones | `<work dir>/x72_probe_verdict.json` |

## What the window chain calls

Set `PYTHONPATH` to the checkout's `src` first; `K` is the round (1..4).

```bash
python -m main.x72.finals archive --round K          # after a round's three launches end; then `verify --round K`
python -m main.x72.cross drive --round K --pin-dir <checkout at the play pin> --work-dir <W> --device cuda
python designs/research_state/measurements/x72_swap_plateau_2026-11-25/x72_rule.py decide-round K <W>/h.json
python -m main.x72.floor read --round K --mark 5M    # also 10M, 15M, end; --seed (repeatable) narrows it; --out F
python -m main.x72.probe argv --round K --seed 7111  # also 7112: the responder's trainer argv (K = the READ round)
python -m main.x72.probe record-check --seed 7111    # X71's G6 on the responder's record, while it trains
python -m main.x72.probe drive --round K --play-dir <checkout at X71's play commit, Rust built> --work-dir <W2>
```

After the STOP (not in the chain; R = the READ round, which the caller takes from the stop decision), one work dir
each:

```bash
python -m main.x72.cross drive --end swap --round R --pin-dir <checkout at the play pin> --work-dir <W3> --device cuda
python -m main.x72.cross drive --end c0   --round R --pin-dir <checkout at the play pin> --work-dir <W4> --device cuda
```

| tool | exit codes |
|---|---|
| `finals` | 0 done; 3 refused (a file missing, a sha256 or a record that does not verify, an archive that already holds another file) |
| `cross drive` | X70's driver's: 0 read; 2 usage; 3 the plan or the family registration refused; 4 play failed (re-run resumes); 5 HOLD (the pin checkout does not verify, or the work dir already holds its ONE read); 6 `INCONCLUSIVE` (a cell missing or not exactly 4,000 pairs: `h.json` carries an empty matrix, which the frozen rule answers `INCONCLUSIVE` / HOLD); 7 the rows name another venue, pin or seed |
| `cross drive --end` | the same codes; 3 also when X70's rule file does not reproduce a banked interval; 6 = a cell missing or not exactly the cross's pairs (the report carries no statistic); 7 also when `--end swap --round 1` finds round 1's cross unplayed |
| `floor read` | 0 no lineage under the floor; **10 FIRED** (at least one statistic under it); 5 NOT-READY (the mark is not written yet; no run dir; no `metadata.json` yet; an events file still a `*.tmp`); 3 refused (fewer than 20 own points, an unreadable run or record, an unknown fork boundary, or no record / a `*.tmp` although rows already pass the mark); 2 usage |
| `probe drive` | X71's driver's: 0 a verdict; 2 usage; 3 refused (a file or record is not the registered one; the player refused); 4 a cell's play failed (re-run resumes); 5 HOLD (the play checkout, the work dir, the lock); 6 the verdict is `INCONCLUSIVE`; 8 a cell ran past its bound |

## Rules a caller must know

- **The cross needs the GPU lease** on `--device cuda` (it runs under `scripts/ops/gpu_lock.sh`); the plan and the
  read run on this checkout's code, the games on the play pin's.
- **The floor reader is read-only and safe on a live run.** A launch's last step carries two update rows
  (`designs/training/telemetry_scalars.md`): the reader keeps the LATER-written one, the registered `clean()`
  behaviour. The comparison is `x72_rule.py floor`'s: it fires only when a statistic is under the floor by more
  than 1e-9 nats; a value within that band fires nothing and is recorded. A mark that is not fully on disk yet is
  NOT-READY, never compared.
- **The probe's three cells are played at X71's play commit**, read from X71's record (`record/read/play_commit`),
  not at the cross's play pin: the two differ in game code, and the twelve banked cells and the three new ones must
  be one game. The driver HOLDs at any other commit. Its cells run on CPU (the Rust eval core), nice 19 on the agent
  cores, each under `scripts/ops/mem_cap.sh`; the work dir must be outside every checkout and `models/`.
- **The probe's player sleeps its idle forward threads** (`probe_play.py` sets `OMP_WAIT_POLICY=passive` before
  torch loads; T70, 2026-12-05). The meter plays on four OpenMP threads whatever `OMP_NUM_THREADS` says, and with
  libgomp's default spin a cell burned four CPUs alone and stalled beside any other (three at once: no 1,000-game
  cell in 1,800 s, against 736–766 s each now and 418 s alone). The chunks are byte-identical with and without it.
  Lane figures and the one-thread lever: [`a3p_tools.md`](a3p_tools.md), "Lanes". Every `main.*` process now gets
  the policy from `src/main/__init__.py` ([`../ops/core_split.md`](../ops/core_split.md) §10); the player keeps its own
  line because its play checkout may predate that owner and it overrides an inherited value.
- **`--end swap --round 1` plays nothing:** that cross IS round 1's (§9). The plan says so (`reuses`), nothing is
  registered, and the report is read from request `x72_r1`. Every other end cross is its own family
  (`x72_end_swap_h2h`, `x72_end_c0_h2h`) and request (`x72_end_<kind>_r<R>`), one look a work dir.
- **The C0 report carries `beside`:** CE-3d's banked deciding cross of the three swap finals against the same eight
  C0 files (+3.97 pp, 90 % interval [+3.31, +4.63], its `record/deciding/verdict.json`). That cross was played on
  CPU (eager); an end cross on the card is another venue, so the two are neighbours, not one measurement.
- **A rehearsal is never a result.** `cross drive --rehearsal-pairs N` writes its matrix where the rule does not
  read it (an end cross's statistic goes under `rehearsal_stat`); `probe drive --rehearsal-games N` writes counts and no verdict. Both exist to check the tool path on CPU.
- **Each verdict file is written once.** A second `drive` on a finished work dir plays nothing.

## Verified by execution, and not

- **Executed on CPU:** `main.h2h play-many` at the play pin loads an archive copy; the cross end to end at two
  pairs a cell on stand-in finals; the floor reader on the three banked swap runs (it reproduces CE-3d's recorded
  end entropies exactly) and on a live run; the probe's player at X71's play commit replays X71's banked
  `swap` / `r7111` cell game for game (80 of 80 rows identical), and the probe end to end at four games a team on
  stand-in responders. The end crosses' PLAN against the real banked swap and C0 files (all eleven at their
  registered sha256; 9 and 24 cells), with stand-in rows; their read on CE-3d's 24 banked cells reproduces the
  banked +3.97 pp and its interval.
- **UNVERIFIED:** any cross on `cuda` (no lease was held); an end cross played at all (its play line is the round
  cross's with other names and counts); every record guard on a REAL X72 run (none exists yet: a false refusal is a
  HOLD, never a wrong read); a launcher dry run of the responder argv with an archive copy as
  `--model` (the registration's §16.7 owns it).
- **Not built:** a chain step for the end crosses or the probe (the window chain ends at the stop decision); an
  import path for banked Kakuna cells in `b1_kakuna` (not registered: §8.5).
