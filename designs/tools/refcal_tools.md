# `main.refcal` — G1 REF-CAL's cross driver

G1 REF-CAL plays every file a banked Kakuna read calibrated against seven fixed references. It is registered in
[`../research_state/measurements/g1_refcal_2026-12-19/PREREG.md`](../research_state/measurements/g1_refcal_2026-12-19/PREREG.md)
(§3 the files, §5 the cross and its four legs). This page is the map of its one tool, `src/main/refcal/cross.py`
with its tables `src/main/refcal/spec.py`; each module's docstring is the detail of record. **The tool decides
nothing**: it computes no statistic, interval or class. The frozen rule file beside the PREREG (`refcal_rule.py`)
reads the three panel legs' `report.json`.

## The cross and its legs

ONE rectangular cross: the **47 calibrated files** (rows) against the **7 fixed references** (columns), every row
against every column, **329 cells × 500 mirrored pairs**, X70's protocol at pin `15136b61` (the files' training
pin and `main.x73.cross`'s play pin: both sides greedy, batches of 500 pairs, schedule seed 0,
`--oracle-reveal-mode off`, purpose `ab`, label `g1_refcal`). It is played once a LEG, each leg in its own work
dir, under its own family and request:

| `--leg` | teams | family / request |
|---|---|---|
| `forum72`, `heldout72_hpfix`, `p72` | both sides draw from that registered panel (`main.h2h play-many --panel <leg>`) | `refcal_<leg>_h2h` / `refcal_<leg>` |
| `pool` | the players' eval team builder, no panel; REPORTED beside the three, decides nothing | `refcal_pool_h2h` / `refcal_pool` |

**The 54 files** are not restated in code: `main.refcal.spec` reads the committed manifest `files.json` beside the
PREREG (schema `g1_refcal_files_v1`; `make_files.py` there is the frozen record of how it was made) and refuses
one that is not the registered shape (47 and 7, unique ids and sha256, the play pin, the three panels, 500 pairs).
Each file is read only at the absolute path the manifest names and only at its registered sha256: the plan
re-hashes all 54 and, for an archived final, checks the archive step's `finals.json` beside it. A file that is gone
or moved refuses the plan (exit 3); nothing is substituted.

```bash
python -m main.refcal.cross drive --leg <leg> --pin-dir <checkout at 15136b61> --work-dir W --device cuda
python -m main.refcal.cross load-check --pin-dir <checkout at 15136b61>
python -m main.refcal.cross plan --leg <leg> --work-dir W        # the two plan files only
python -m main.refcal.cross venue-check --work-dir W --device cuda
python -m main.refcal.cross read --work-dir W                    # re-derive the report from the ledger, no game
```

`drive` takes `--ledger-root` (default: the run archive's `_ledger`, the eval ledger of record),
`--rehearsal-pairs` and `--accept-incomplete`; `read` and `venue-check` take `--ledger-root` too. `drive` on `cuda`
needs the caller's GPU lease.

## What each subcommand does

| subcommand | does | writes |
|---|---|---|
| `plan` | validates the manifest, re-hashes the 54 files, lays out the cells rows outer | `cells_plan.json` (`play-many --cells`' list), `shas.json` (the leg's names, pairs, sha256, ids, paths, steps) |
| `load-check` | the load step alone: the pin checkout verifies, then the play tool's own loader at the pin loads all 54 files on the CPU (`main.x73.cross`'s step) | nothing; one `LOAD-OK` or `LOAD-HOLD` line and the files |
| `drive` | the device; ONE look (a `read.json` holds); the pin checkout; the plan; the load step on the leg's files; `main.eval_ledger family-register` and the play, both from the pin checkout on ITS code; the venue check; the read, once | the plan files, `run.log`, `inductor_cache/` (unless the caller set `TORCHINDUCTOR_CACHE_DIR`), the read's files; rows in the ledger |
| `venue-check` | exit 7 when the request already holds rows of another device, pin or schedule seed | nothing |
| `read` | re-derives the read from the ledger; no game | `report.json`, `cells.json`, `read.json`; or only `incomplete_hold.json` |

| exit | meaning |
|---|---|
| 0 | read (or a rehearsal read) |
| 2 | usage |
| 3 | the plan or the family registration refused: the manifest is off, a registered file is gone or moved, or the work dir's plan is not the registered leg |
| 4 | the play failed; re-run `drive` to resume (recorded batches are skipped) |
| 5 | HOLD: the pin checkout does not verify, a file does not load at the pin, the work dir is finished or another leg's, a planned batch has no row |
| 6 | INCONCLUSIVE |
| 7 | REFUSED rows: more than one device / backend, a commit other than the pin, a schedule seed other than 0, or no row |

## The read

`report.json`, schema `g1_refcal_leg_v1`, `"decides": "nothing"`: the leg, its panel (null for `pool`), family,
request, pin, `played_on`, `regime_ids`, `games`, the row and column ids and sha256, and, only when `"read"` is
true, `matrix_pp` (47 × 7, the ROW file's score in pp: wins plus half the draws over the games), `pair_counts`
(47 × 7 × 5, each cell's pentanomial, ascending pair score from the row's side) and `row_means_pp`. `cells.json`
is the ledger cells as read; `read.json` is the report plus the outcome (`READ`, `INCONCLUSIVE`, `REHEARSAL`), the
cell count, the time and `team_sources` (the rows' team-source labels, which name the panel). Never an `h.json` or a
`d.json`.

`"read"` is true only when every cell is present, `OK`, holds EXACTLY 500 completed pairs and no voided pair, the
request's rows carry ONE regime, and that regime's team source is the leg's. Otherwise the leg is `INCONCLUSIVE` (exit 6) with no matrix, and
`inconclusive` lists every reason: a missing cell, a non-`OK` cell, a duplicate, a cell outside the plan, fewer or
more than 500 pairs, a row with a voided pair or an aborted game (the play tool at the pin writes none, so such a
row is not read on its completed pairs: the conservative reading; §5 names no such row), rows under more than
one `regime_id`, or rows whose team source is not the leg's. A panel is part of the regime, so a leg's rows are
one regime; rows of two regimes are never pooled, and the read then pools no cell at all.

**The team source is checked** (`team_source_problem`; PREREG §10, recorded ≠ effective). `--panel` is a leg's one
lever, so a panel leg's rows must all name that registered panel as their team source (the label
`main.h2h.panel.panel_team_source` stamps), and the pool leg's rows must name none. A whole matrix under another
team source is `INCONCLUSIVE`, never the leg's read.

The rows are read a regime at a time (`eval_ledger.read_by_regime`), and the cells from the request's one regime
under the declared terms of `main.h2h.cross.look_cells` (pinned equal by test) through `matrix_from_cells`. A
planned batch with no row is a HOLD (exit 5, the look not spent) that a re-run of `drive` plays;
`--accept-incomplete` reads the leg as it stands only after such a hold. One look a work dir, and a work dir
belongs to one leg. The hold file, the venue / pin / seed refusal and the venue wrappers (the card through
`scripts/ops/gpu_lock.sh` and `mem_cap.sh 32` with no run bound; the CPU at nice 19 on the agent cores under
`mem_cap.sh 24`) are [`x73_tools.md`](x73_tools.md)'s.

**A rehearsal** (`--rehearsal-pairs N`, 0 < N < 500) plays the first calibrated file of each family against the 7
references (21 cells, 10 files) under family `refcal_rehearsal_h2h`, request `refcal_rehearsal_<leg>`, label
`refcal_rehearsal`. Its report has `"read": false` and puts the matrix under `rehearsal_matrix_pp`,
`rehearsal_pair_counts` and `rehearsal_row_means_pp`, so no rehearsal can be handed to the rule.

## Verified by execution, and not

- **Executed on the box's real files, on the CPU, no game (2026-12-19):** `plan --leg forum72` (the 54 files hash
  to the manifest, 329 cells, exit 0); `load-check` at the pin checkout (`LOAD-OK`, all 54 files load in the play
  tool at `15136b61`, the `b1` files' later config version beside the references', exit 0); `read` on a planned
  work dir with nothing played (exit 7, nothing written).
- **Tested on stand-in files and a real ledger** (`src/main/refcal/spec_test.py`, `cross_test.py`): the committed
  manifest against the registered shape, without hashing the box's files; each way a manifest or a file can be off;
  the play argv against X73's, with the panel on a panel leg and none on the pool; the plan at 47 × 7 and the
  rehearsal's subset; the report at 47 × 7; each `INCONCLUSIVE` reason, the second regime, the hold, each refusal;
  the driver's call order and exit codes with a recorded runner.
- **Executed on the box (2026-12-19):** the CPU rehearsal of `forum72` at 2 pairs (21 cells, 84 games, outcome
  `REHEARSAL`, one regime); `drive` on `forum72` with a scratch `--ledger-root` and its subprocess calls recorded
  (the pin's `family-register` ran into that root; `play-many --out`, the venue check and the read all name it).
- **A rehearsal and its leg must not share a ledger root.** A rehearsal cell derives the same seed blocks as the
  leg's cell (the request is not in a seed block's key) and a root refuses a seed block twice, so a leg played into
  the root its rehearsal wrote refuses at the first rehearsed cell (`DuplicateBatchError`, `drive` exit 4, no row).
  G1's legs therefore play into their own root (PREREG Amendment 1).
- **UNVERIFIED: no leg has been read.** `drive` has not yet run a leg to its read: two architectures in one
  engine with a panel on `cuda`, the resume and `--accept-incomplete` on real rows.
