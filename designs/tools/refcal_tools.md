# `main.refcal` — the fixed-reference cross driver

One tool plays a registered set of row files against seven fixed references: `src/main/refcal/cross.py` with its
tables `src/main/refcal/spec.py`; each module's docstring is the detail of record. It was built for G1 REF-CAL
([`../research_state/measurements/g1_refcal_2026-12-19/PREREG.md`](../research_state/measurements/g1_refcal_2026-12-19/PREREG.md),
§3 the files, §5 the cross and its four legs) and plays the SAME protocol for each registration in
`main.refcal.spec.REGISTRATIONS`, picked with `--registration` (default `g1`):

| `--registration` | rows × references | label (rehearsal) | family / request prefix | report schema | rule file |
|---|---|---|---|---|---|
| `g1` (G1 REF-CAL) | 47 calibrated files (families `c0`, `swap`, `b1`) × 7 = 329 cells | `g1_refcal` (`refcal_rehearsal`) | `refcal` | `g1_refcal_leg_v1` | `refcal_rule.py` |
| `g3_sixes` (G3 SIXES' gate cross, folder g3_sixes_2026-12-20) | 6 files (three control `ctl`, three lever forks `six`) × 7 = 42 cells | `g3_sixes` (`g3sixes_rehearsal`) | `g3sixes` | `g3_sixes_leg_v1` | its own, beside its PREREG |
| `h2_xcal` (H2 XCAL, folder h2_xcal_2026-12-21) | 49 banked files × 7, **each row only on the panels of its own banked Kakuna contrast**: 49 rows on `forum72`, 24 on `heldout72_hpfix`, 24 on `p72` (343 + 168 + 168 = 679 cells); no `pool` leg | `h2_xcal` (`h2xcal_rehearsal`) | `h2xcal` | `h2_xcal_leg_v1` | `xcal_rule.py`, beside its PREREG |
| `h1_opp_t` (H1 OPP-T's gate cross, folder h1_opp_t_2026-12-21, §6 and Amendment 2) | 6 files (three control `ctl`, three lever forks `opt`) × 7 = 42 cells, on the four legs: `g3_sixes`' shape under its own names, on **schedule seed 1** | `h1_opp_t` (`h1oppt_rehearsal`) | `h1oppt` | `h1_opp_t_leg_v1` | `h1_rule.py`, beside its PREREG |
| `h1_opp_t_half` (H1 OPP-T's REPORTED half-dose leg, the same folder, §6.1; manifest `files_half.json`) | 6 files (the 470M nodes of the same six lineages, `ctl10` / `opt10`) × 7 = 42 cells, on the three panels; no `pool` leg | `h1_opp_t_half` (`h1oppthalf_rehearsal`) | `h1oppthalf` | `h1_opp_t_half_leg_v1` | none: `half_dose_report.py` REPORTS one figure, never a class |
| `grow1_a1`, `grow1_a`, `grow1_a2`, `grow1_b1`, `grow1_b` (GROW-1's five crosses, `../research_state/measurements/grow1_2026-12-24/`, §5.2; manifests `files_a1.json` … `files_b.json`; registered 2026-12-29) | 2, 6, 6, 2 and 12 files × 7, on the three panels; no `pool` leg. The committed manifests hold the banked rows alone, so every plan is refused until the students are armed in a read worktree; **schedule seeds 7, 4, 5, 8, 6** | the registration's name (`grow1a_rehearsal` …) | `grow1a` … | `grow1_a_leg_v1` … | `grow1_rule.py` |
| `avg3` (AVG, folder avg_2026-12-22, §4) | 6 files (three finals at 460M `fin`, the three averages `avg` of each lineage's 440M, 450M and 460M checkpoints) × 7 = 42 cells, on the three panels; no `pool` leg | `avg3` (`avg3_rehearsal`) | `avg3` | `avg3_leg_v1` | `avg_rule.py`, beside its PREREG |
| `cool` (COOL's gate cross, folder cool_2026-12-22, §6) | 6 files (three control `ctl`, the same three files as `h1_opp_t`'s and `g3_sixes`'; three lever forks `cool`) × 7 = 42 cells, on the four legs: `h1_opp_t`'s shape under its own names, on **schedule seed 2** | `cool` (`cool_rehearsal`) | `cool` | `cool_leg_v1` | `cool_rule.py`, beside its PREREG |

A registration's manifest is `files.json` beside its PREREG (rows under `calibrated`, columns under `references`;
G1's schema is `g1_refcal_files_v1`, and `make_files.py` there is the frozen record of how it was made). **The tool
decides nothing**: it computes no statistic, interval or class. The registration's frozen rule file beside its
PREREG reads the three panel legs' `report.json`. A registration whose legs no rule classifies is a
`ReportedRegistration` (`h1_opp_t_half`): a script beside its PREREG reports a figure from the legs, and the rule
text its families are registered with ends "REPORTED by `<script>` over the three U legs, never a class" where
every other registration's ends "the class is `<rule file>`'s over the three U legs".

## The cross and its legs

ONE rectangular cross: the registration's rows against its references, every row against every column, **500
mirrored pairs a cell**, X70's protocol at pin `15136b61` (the files' training pin and `main.x73.cross`'s play
pin: both sides greedy, batches of 500 pairs, the registration's schedule seed, `--oracle-reveal-mode off`, purpose
`ab`, the registration's label). It is played once a LEG, each leg in its own work dir, under its own family and
request (`<prefix>` is the registration's):

| `--leg` | teams | family / request |
|---|---|---|
| `forum72`, `heldout72_hpfix`, `p72` | both sides draw from that registered panel (`main.h2h play-many --panel <leg>`) | `<prefix>_<leg>_h2h` / `<prefix>_<leg>` |
| `pool` | the players' eval team builder, no panel; REPORTED beside the three, decides nothing | `<prefix>_pool_h2h` / `<prefix>_pool` |

**Rows a leg.** A registration plays every row on each of the four legs unless it registers `leg_rows`
(`main.refcal.spec.Registration`): then each manifest row names its own `legs`, a leg plans only the rows that
name it, the manifest is refused unless the rows of each leg are the registered counts (`h2_xcal`: 49 / 24 / 24)
and its rehearsal rows are on every leg, and a leg the registration does not play (`h2_xcal`, `h1_opp_t_half`, `avg3`:
`pool`) refuses the plan (exit 3). `h1_opp_t_half` and `avg3` register 6 rows on each of the three panels. A row that names `legs` under a registration without `leg_rows` is refused too.

**The schedule seed is a field of the registration** (`Registration.schedule_seed`, default 0; every registration in
the table above plays on 0 but `h1_opp_t` (1), whose three control files G3 played on 0, and `cool` (2), whose control files are the same three). A game's seed follows from the two files' sha256, the batch, the panel and the schedule
seed, so two registrations on one seed that share a row file and a reference replay each other's cells game for game:
AVG's three finals repeated 60 of G1's 63 cells pair for pair, on the CPU against the card. A registration whose rows
were played before registers its own seed; a registration that has played a game never changes its seed. **The plan
checks it** (`main.refcal.spec.fresh_deals`, [`deals.md`](deals.md)): a cell (file pair, leg, schedule seed) that
another registration's committed manifest names too refuses the plan (exit 3) before a file is hashed, unless one of
the two declares the reuse in its `deal_reuse.json`; G1 with H2 (168 cells) and G1 with AVG (63) predate the check and
are on its legacy list. On a seed
other than 0 the family's rule text, `shas.json`, `report.json`, `read.json` and the drive's first log line name it;
on 0 none of them does, so every plan and report on disk reads as it did. The seed PLAYED and CHECKED is always the
registry's: a `shas.json` that names another seed, or names one where the registration is on 0, is not the registered
leg (exit 3). **Rows of another seed are refused three times over** (read in the pin's code and executed on it,
2026-12-22): a batch's claim names no seed (request, batch, the two files, the regime), so in a request that held
seed-0 rows the play tool would skip those batches as recorded; before that can happen the family's rule text differs
(`family-register` exits 1, `drive` exit 3), the request's spec pins its schedule seed (the pin's `open_request`
refuses), and the row check below refuses before the play and before any cell is pooled (exit 7). A rehearsal family's
rule names no seed, so there the row check and the request's spec are the two that hold.

**The files** are not restated in code: `main.refcal.spec` reads the registration's manifest, and **a manifest
that is not the registered shape refuses the plan (exit 3)**: the schema, the row and reference counts, the row
families, unique ids and sha256, the play pin, the three panels, 500 pairs, and the rehearsal's rows each the
first file of its family. Each file is read only at the absolute path the manifest names and only at its
registered sha256: the plan re-hashes every file (G1: 54) and, for an archived final, checks the archive step's
`finals.json` beside it. A file that is gone or moved refuses the plan (exit 3); nothing is substituted.

```bash
python -m main.refcal.cross drive --leg <leg> --pin-dir <checkout at 15136b61> --work-dir W --device cuda
python -m main.refcal.cross load-check --pin-dir <checkout at 15136b61>
python -m main.refcal.cross plan --leg <leg> --work-dir W        # the two plan files only
python -m main.refcal.cross venue-check --work-dir W --device cuda
python -m main.refcal.cross read --work-dir W                    # re-derive the report from the ledger, no game
python -m main.refcal.cross plan --registration g3_sixes --leg <leg> --work-dir W
```

Every subcommand takes `--registration` (`avg3`, `cool`, `g1`, `g3_sixes`, `grow1_a`, `grow1_a1`, `grow1_a2`, `grow1_b`, `grow1_b1`, `h1_opp_t`, `h1_opp_t_half`, `h2_xcal`, `samp_tune`, `samp_tune_s2`; default `g1`). A planned work dir's `shas.json` names
its registration (`"registration"`; a G1 work dir carries no such key and reads as G1), so `read` and
`venue-check` take it from the work dir: a typed `--registration` that disagrees is a usage error (exit 2).

`drive` takes `--ledger-root` (default: the run archive's `_ledger`, the eval ledger of record),
`--rehearsal-pairs` and `--accept-incomplete`; `read` and `venue-check` take `--ledger-root` too. `drive` on `cuda`
needs the caller's GPU lease.

**A side read pin and a fifth panel leg** (`SidePinRegistration`; SAMPLE-TUNE's `samp_tune` and `samp_tune_s2`). The leg
`smogon32` (Smogon's current 32 sample teams, both sides) needs a panel the play pin's registry does not hold, so those two
registrations are played, whole, at `19a90904`: `15136b61` plus that panel's files, registry entry and Kakuna cell, and nothing
that plays. The pin check, the row check, the family's commit and the report name the registration's own pin. No other
registration may name the leg.

## What each subcommand does

| subcommand | does | writes |
|---|---|---|
| `plan` | validates the manifest, refuses a cell another registration plays undeclared ([`deals.md`](deals.md)), re-hashes the registration's files, lays out the cells rows outer | `cells_plan.json` (`play-many --cells`' list), `shas.json` (the leg's names, pairs, sha256, ids, paths, steps; the registration when it is not `g1`) |
| `load-check` | the load step alone: the pin checkout verifies, then the play tool's own loader at the pin loads every file of the registration on the CPU (`main.x73.cross`'s step) | nothing; one `LOAD-OK` or `LOAD-HOLD` line and the files |
| `drive` | the device; ONE look (a `read.json` holds); the pin checkout; the plan; the load step on the leg's files; `main.eval_ledger family-register` and the play, both from the pin checkout on ITS code; the venue check; the read, once | the plan files, `run.log`, `inductor_cache/` (unless the caller set `TORCHINDUCTOR_CACHE_DIR`), the read's files; rows in the ledger |
| `venue-check` | exit 7 when the request already holds rows of another device or pin, or off the registration's schedule seed | nothing |
| `read` | re-derives the read from the ledger; no game | `report.json`, `cells.json`, `read.json`; or only `incomplete_hold.json` |

| exit | meaning |
|---|---|
| 0 | read (or a rehearsal read) |
| 2 | usage |
| 3 | the plan or the family registration refused: the manifest is not the registered shape, a cell is another registration's and neither declares it, a registered file is gone or moved, or the work dir's plan is not the registered leg |
| 4 | the play failed; re-run `drive` to resume (recorded batches are skipped) |
| 5 | HOLD: the pin checkout does not verify, a file does not load at the pin, the work dir is finished, another leg's or another registration's, a planned batch has no row |
| 6 | INCONCLUSIVE |
| 7 | REFUSED rows: more than one device / backend, a commit other than the pin, a schedule seed other than the registration's, or no row |

## The read

`report.json`, the registration's report schema, `"decides": "nothing"`: the leg, its panel (null for `pool`), family,
request, pin, `played_on`, `regime_ids`, `games`, the row and column ids and sha256, and, only when `"read"` is
true, `matrix_pp` (rows × references, G1's 47 × 7; the ROW file's score in pp: wins plus half the draws over the games), `pair_counts`
(× 5, each cell's pentanomial, ascending pair score from the row's side) and `row_means_pp`. `cells.json`
is the ledger cells as read; `read.json` is the report plus the outcome (`READ`, `INCONCLUSIVE`, `REHEARSAL`), the
cell count, the time and `team_sources` (the rows' team-source labels, which name the panel). Never an `h.json` or a
`d.json`.

`"read"` is true only when every cell is present, `OK`, holds EXACTLY 500 completed pairs and no voided pair, the
request's rows carry ONE regime, and that regime's team source is the leg's. Otherwise the leg is `INCONCLUSIVE` (exit 6) with no matrix, and
`inconclusive` lists every reason: a missing cell, a non-`OK` cell, a duplicate, a cell outside the plan, fewer or
more than 500 pairs, a row with a voided pair or an aborted game (the play tool at the pin writes none, so such a
row is not read on its completed pairs: the conservative reading; G1's §5 names no such row), rows under more than
one `regime_id`, or rows whose team source is not the leg's. A panel is part of the regime, so a leg's rows are
one regime; rows of two regimes are never pooled, and the read then pools no cell at all.

**The team source is checked** (`team_source_problem`; G1's PREREG §10, recorded ≠ effective). `--panel` is a leg's one
lever, so a panel leg's rows must all name that registered panel as their team source (the label
`main.h2h.panel.panel_team_source` stamps), and the pool leg's rows must name none. A whole matrix under another
team source is `INCONCLUSIVE`, never the leg's read.

The rows are read a regime at a time (`eval_ledger.read_by_regime`), and the cells from the request's one regime
under the declared terms of `main.h2h.cross.look_cells` (pinned equal by test) through `matrix_from_cells`. A
planned batch with no row is a HOLD (exit 5, the look not spent) that a re-run of `drive` plays;
`--accept-incomplete` reads the leg as it stands only after such a hold. One look a work dir, and a work dir
belongs to one leg of one registration. The hold file, the venue / pin / seed refusal and the venue wrappers (the card through
`scripts/ops/gpu_lock.sh` and `mem_cap.sh 32` with no run bound; the CPU at nice 19 on the agent cores under
`mem_cap.sh 24`) are [`x73_tools.md`](x73_tools.md)'s.

**A rehearsal** (`--rehearsal-pairs N`, 0 < N < 500) plays the registration's rehearsal rows against the 7
references under family `<prefix>_rehearsal_h2h`, request `<prefix>_rehearsal_<leg>` and the rehearsal label: for
`g1` the first calibrated file of each family (21 cells, 10 files), for `g3_sixes`, `h1_opp_t`,
`h1_opp_t_half`, `avg3` and `cool` the first control file alone (7 cells, 8 files; a rehearsal never plays a lever fork), for `h2_xcal` the first narrow and the first wide
BOUNDARY-1 file at 100M and the first C0 file (21 cells, 10 files; three architectures in one engine). Its report has `"read": false` and puts the matrix under `rehearsal_matrix_pp`,
`rehearsal_pair_counts` and `rehearsal_row_means_pp`, so no rehearsal can be handed to the rule.
**A rehearsal is played on the reserved schedule seed 990000** (`main.refcal.spec.REHEARSAL_SEED`), never on its
registration's: the plan (`shas.json`), `play-many --seed`, the row check and the report all name it, and a
registration that takes 990000 or a seed above it is refused at import. A game's seed is a function of the schedule
seed, the two files and the batch, so on the registration's own seed (the tool until 2026-12-24) a rehearsal played
the first N pairs of the first control file's COUNTED cells before the leg was read; on the reserved seed its cells
are no registration's (`cross_test.py::test_a_rehearsal_of_any_registration_shares_no_deal_with_any_committed_registration`,
on the committed manifests through `main.deals.cross_cells`). A rehearsal work dir planned before that is refused as
not the plan it names (exit 3), and a rehearsal request that already holds rows on another seed refuses at the row
check (exit 7): rehearse into a fresh `--ledger-root`.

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
- **The `g3_sixes` registration ran its four legs on the card (2026-12-20 to 12-21)**: `load-check` at the pin
  (13 files), then `forum72`, `heldout72_hpfix`, `p72` and `pool`, each 42 cells × 500 pairs, `drive` exit 0, every
  cell whole, one regime a leg (27 to 29 minutes a leg with its cold engine); no leg was resumed or held, so the
  resume and `--accept-incomplete` paths are still unexercised on real rows. Its tests run on stand-in manifests: its shape (6 × 7,
  a `ctl`-only manifest refused on its counts), its names, rule text, play argv, rehearsal row, the 6 × 7 report,
  the driver's call order, and that a work dir belongs to one registration. No test reads its committed manifest.
  **Executed (2026-12-20), no game:** the `g1` plan of `forum72` on this code is byte-identical to the one the code
  before the registry wrote (`shas.json`, `cells_plan.json`); the `g3_sixes` plan refused (exit 3) while its
  manifest held three of its six rows.
- **Executed on the box (2026-12-19):** the CPU rehearsal of `forum72` at 2 pairs (21 cells, 84 games, outcome
  `REHEARSAL`, one regime); `drive` on `forum72` with a scratch `--ledger-root` and its subprocess calls recorded
  (the pin's `family-register` ran into that root; `play-many --out`, the venue check and the read all name it).
- **A rehearsal and its leg do not share a ledger root.** Until 2026-12-24 a rehearsal cell derived the same seed
  blocks as the leg's cell and a root refuses a seed block twice, so a leg played into the root its rehearsal wrote
  refused at the first rehearsed cell (`DuplicateBatchError`, `drive` exit 4, no row; G1's legs therefore play into
  their own root, PREREG Amendment 1). A rehearsal on the reserved seed derives other seed blocks (the schedule seed
  is in the key: `eval_ledger/schema.py` `seed_key` at the pin), so that refusal is gone; **UNVERIFIED** by a play.
  Keep the two roots apart anyway: a rehearsal's rows have no place in the root a read is derived from.
- **A whole `h2_xcal` leg cannot be played by one `drive`: the pin's engine serves two architectures (`MAX_GROUPS = 2`, `main/h2h/arch.py` at `15136b61`) and every H2 leg holds three** (the references with the P\* forks; BOUNDARY-1 narrow; BOUNDARY-1 wide), so `play-many` refuses at its pre-flight (`CellArchMismatch`, `drive` exit 4, no row), on any venue. H2's Amendment 2 plays a leg as two plays into its one request: `play_wide.py` beside its PREREG (the wide rows x the references, through this tool's own plan, rule text, venue check and argv), then `drive`, whose play sorts only the cells with no row. **Rehearsed on the CPU (2026-12-22, 2 pairs, counts only):** both passes, a stop and a resume inside each, and a `drive` before pass 1 was whole (exit 4, rows unchanged); 21 rows for 21 cells, none twice. A second engine may play the far end of a pass on disjoint cells (`play_tail.py` there, H2's Amendment 3; rehearsed the same day: 21 rows for 21 cells from two engines, none twice). **The three counted legs were read on the CPU (2026-12-22 to 12-24)**: 343, 168 and 168 cells, every cell one row of exactly 500 pairs, two engines, no leg stopped or resumed; C0's 168 cells repeated G1's on seed 0 (159 rows identical, 9 one game in 1,000 apart). Tested on stand-in manifests and a written ledger: its shape
  (49 rows at 49 / 24 / 24 a leg, each way a row's `legs` can be off), its names and rule text, the plan of each
  leg from its own rows, the 24 × 7 report, the load step over every row whatever its legs, the driver's call
  order, the refusal of `pool`; and the COMMITTED manifest against the rule that every banked contrast's files
  are rows played on every panel of that contrast. **Executed (2026-12-21), CPU, no game:** `load-check` (all 56
  files load at `15136b61`), `plan` of the three legs (343, 168 and 168 cells), `plan --leg pool` (exit 3).
- **`h1_opp_t` was READ on the card (2026-12-24):** its four legs, 42 cells each, both arms on schedule seed 1, the first
  legs of any registration on a seed other than 0; no leg resumed (1,504 to 1,766 s a leg). `drive` started before the
  armed manifest had reached `main` refused at its plan (exit 3) and left no ledger root. **`h1_opp_t_half` was DROPPED:**
  its manifest holds three of six rows and is refused; `half_dose_report.py` has met stand-in reports only.
  `read_tools_test.py` beside H1's PREREG feeds this tool's reports through the frozen `h1_rule.py gate`.
- **`cool` was READ on the card (2026-12-25):** its four legs, 42 cells each, both arms on schedule seed 2, every cell whole, no leg
  resumed (1,436 to 1,628 s a leg); the manifest holds its six rows. Tested on stand-in manifests and a written ledger (`spec_test.py`,
  `cross_test.py`): its shape (`h1_opp_t`'s under COOL's names, on seed 2), its rule text, plan, argv and 6 × 7 report, and the COMMITTED
  manifest's three control rows against `h1_opp_t`'s, entry for entry. `cool_tools_test.py` beside COOL's PREREG
  feeds the reports this tool writes for `cool` through the frozen `cool_rule.py gate`, which refuses a leg whose
  report does not name schedule seed 2.
- **The `avg3` registration ran its three legs on the CPU (2026-12-21 to 12-22)**, 42 cells each, every cell whole, two engines at
  once on different legs in one ledger root; a rehearsal play killed mid-cell resumed at the lost cell.
- **A file played again on the cross under the same schedule seed replays its games** (AVG's finals against G1's cells,
  above): such a row is not a fresh read, and a control arm played that way is known before it is played. The seed is
  therefore the registration's, and the plan refuses a shared cell (`src/main/deals_test.py` holds AVG's case and
  H1's on the committed manifests). **Tested on stand-in files and a written ledger:** a registration on seed 7 plans,
  plays and reports on 7; rows of seed 0 or 1 in its request are refused in `read`, `venue-check` and `drive`; and a
  registration at 0 writes the plan, the argv, the rule text and the report it wrote before the field existed. On real files: H1's four legs on seed 1 (above).
- **Read on the card:** G1's four legs (2026-12-19 / 20, 329 cells each, two architectures in one engine with a
  panel) and G3's four (2026-12-20 / 21, 42 cells each). **UNVERIFIED:** `drive`'s own resume and `--accept-incomplete` on
  registered rows (rehearsal rows resumed, above).
