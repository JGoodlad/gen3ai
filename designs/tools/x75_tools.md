# `main.x75` — X75's tools: the VOID-guard reader and the three end crosses

X75 (B1-DOSE: BOUNDARY-1's three from-scratch candidates carried past 300M as forks, and their dose read against
Kakuna) is registered in
[`../research_state/measurements/x75_b1_dose_2026-12-07/PREREG.md`](../research_state/measurements/x75_b1_dose_2026-12-07/PREREG.md).
Its §15 lists the tools it owes as "NOT built". This page is the map of the two that now exist in the repo:
`src/main/x75/guards.py`, the guard reader of §16.11, which GO condition G6 waits on and §16.9 step 2 calls after
every leg; and `src/main/x75/cross.py` with its tables `src/main/x75/spec.py`, §9's three REPORTED end crosses,
owed once after the stop ([below](#the-three-end-crosses-9-reported)). Each module's docstring is the detail of
record. **Neither changes a number, class or rule of the registration**: `guards_test.py`, `spec_test.py` and
`cross_test.py` pin every restated value, line form and the CLI to the PREREG's text. Still NOT built as repo
tools: the archive step (§16.12) and the slots step (both were done under the chain and Amendment 1); the window
chain is the Training session's, outside the repo.

## What it is

One read of ONE finished leg of one lineage, read-only everywhere (the run dir, the archive parents, the job dir).
Leg 1 is the FORK of the archive copy of a parent's 300M final into `rb_x75_b1c_s<i>`, to 350,000,000; leg 2 is a
RESTART of that run from its own `final_model.zip`, to 400,000,000. One launch holds one or more STARTS of the
child: the launch itself, then one for each restart inside it. The reader writes one record a leg (schema
`x75_void_guards_v1`): every guard `PASS` or `VOID` with what was read, `void`, `void_guards`, and the sha256 of
the `final_model.zip` judged. **A VOID is a HOLD** (§11): the reader relaunches nothing. **A guard that cannot be
read is VOID, never a pass.**

```bash
python -m main.x75.guards leg --run rb_x75_b1c_s<i> --leg <1|2> --launcher-log L --rc N --dry-run D --starts S \
    [--out F] [--models-dir M] [--archive-parents A]
python -m main.x75.guards standin --run rb_x73_ctl_s<7361|7362|7363> --launcher-log L --rc N --dry-run D \
    --starts S [--out F] [--models-dir M]
```

`L` is the launcher's own log of THAT launch, `N` its exit code, `D` the transcript of the launcher's `--dry-run`
the chain took before the launch, `S` the chain's starts file. All four are the chain's records, which the reader
cannot find by itself: a missing one is a usage error. `--out` also writes the record (replaced atomically);
stdout is the record alone. `--models-dir` defaults to the run archive, `--archive-parents` to
`<archive>/x75_b1_dose/parents` (`$GEN3AI_ARCHIVE_DIR` moves the archive).

| exit | meaning |
|---|---|
| 0 | no guard is VOID |
| 3 | a VOID (a HOLD) |
| 2 | usage: a missing chain record, a run that is not this subcommand's, a leg other than 1 or 2, no run archive |

## The guards

Leg 1's record holds all ten; leg 2's the eight without `pool_seed` and `inherit` (§16.11 item 6 is leg 1's).

| guard | what it reads |
|---|---|
| `finished` | `--rc` is 0; the launcher log's `Last step` at or past the leg's target; `final_model.zip`; the newest periodic checkpoint within 98,304 steps of the last step and not past it |
| `k9b` | K9(b) PASS over the fork's OWN rows by the X35 kit's reader (`main.x35.batch.k9b_read`, which cuts at the fork step); the cut is the parent's step; the full child log exists and no rotation of it carries the non-finite FATAL line; the judged rows cover the fork's steps through the leg, in integers: rows × 98,304 × 10 ≥ 9 × (last step − fork step) |
| `pin` | the launcher log names pin `15136b61` and no other; `metadata.json`'s `pin_history` is ONE entry at it; torch `2.8.0+cu126` in `metadata.json` and in that entry |
| `parent` | leg 1: the dry run's one role line is `FORK of <the archive parent's dir>`; the lineage record (role `fork`, the parent's run name, §2.1's sha256 and step, the directory forked from); `main.sidecar_audit` (no pin split, no sidecar off the pin). Leg 2: the dry run's one role line is `RESTART of <the fork run's dir>` (the lineage record is reported in the guard's facts, not judged) |
| `starts` | every row of the starts file: below |
| `pool_seed` (leg 1) | `snapshots/pool_seed.json`: schema 2, 20 snapshots, none dropped, none later than the fork step, seeded from the parent and the archive parent's directory at the parent's step; the startup line `[step filter <= N: …]` agrees |
| `inherit` (leg 1) | `tb/INHERITED_FROM.json` names the parent, the archive parent's directory and the parent's step (`fork_step` and `truncated_at_step`) |
| `matchup` | the LAST entry of `metadata.json`'s `matchup_history` has hash `fb823b7177` |
| `lever` | `ent_coef` 0.0125 in `metadata.json` and its `cli_args`; `magnet_kl_coef` 0.0 or absent in `metadata.json`, `model_config.json` and `cli_args`; no `*.magnet.pt` in the run root or `checkpoints/`; `cli_args.seed` the lineage's; `fork_lr` None and `lr_frozen` false in `metadata.json`'s `dose` block |
| `dose` | `main.dose` reads 10 epochs and an effective batch of 65,536, shape stable |

REPORTED beside them, never a guard: the leg's first learning rate against the parent's (leg 2: leg 1's) last,
`lr_median`, `lr_last`, the entropy's last-20 mean, `time/fps`, `torch_version`, `init_num_threads`, and how the
two recorded commands differ from §4.1's argv. A REPORTED reader that refuses says `unread (…)` in the record.

## The starts file, and the `starts` guard

The chain writes `<leg>.starts.tsv` (§16.6): no header, one row a child start, in order, TAB-separated:

```
<epoch>	<child pid>	<launch|interval|crash>	<file>	<OFFSET>
```

A row is written at each launcher-log line `✅ Child PID <n> started`. `<file>` is the argv's `--model` at the
launch and the name the launcher's restart line names at a restart (a path is accepted: its basename is compared).
`<OFFSET>` is the byte size of the run's `launcher_child.full.log` when the chain saw the start: row 1's is the size
BEFORE the launch (0 when the file does not exist yet); a restart row's lies inside that pid's block.

The guard passes when ALL of these hold; any miss is a VOID:

1. **The rows are the launcher log's child starts, pid for pid**, and the child log holds one consecutive run of
   `===== child attached … (pid n) =====` blocks with exactly those pids (the LAST such run: the child log is
   appended across legs and rotates at 64 MiB, `.1` the newest rotation).
2. **Each row's kind is the one the launcher log shows.** Row 1 is `launch`. A later start with the line
   `♻️  Restart interval (360.0m) elapsed — restarting at rollout boundary` since the start before it is
   `interval`. Any other restart with a restart line is `crash`. A restart with no restart line, or a restart line
   before the first start, is a VOID.
3. **Each start loaded the file §11 allows for its kind**, by the row, the launcher's line and the child's one
   `Loading existing model from` line of that block together:

   | kind | the launcher log | the row's file | the child loaded |
   |---|---|---|---|
   | `launch` | no restart line before it | the argv's `--model` | the argv's `--model` (leg 1: the archive parent's final; leg 2: the fork run's own `final_model.zip`) |
   | `interval` | after the interval line, `✅ Restarting from final_model_interrupted.zip` and no other restart line | `final_model_interrupted.zip` | the run's own `final_model_interrupted.zip` |
   | `crash` | a line naming a file (the two forms below) | that name | that name inside the run's own dir: the run root or `checkpoints/` |

   A relative path is read from the checkout's root, as the launcher types it. An interval restart from the
   interrupted save is the registered case (§11 (b)): every leg holds one.
4. **§16.6 item 2 on each start's block:** the line `|    ent_coef   | 0.0125   |` is in it and no `ent_coef` row at
   another value; neither `[MAGNET] --magnet-kl-coef` nor `[ModelVersion] FATAL` is in any block of this launch or
   in its launcher log.
5. **Each row's OFFSET lies inside its pid's block** (from the newline before the marker line to the block's end in
   that file), which ties the chain's row to the bytes that were judged.
6. **Leg 1's first start** shows §16.6 item 3's line `[LearnerSeed] --seed <i>:` holding `for the segment at step
   <the parent's step with commas>`.

**A start's child output is its `child attached (pid n)` block, not the bytes after the OFFSET.** The launcher
writes the marker when it opens the child's log for that pid, ahead of that child's output, so the block holds the
load line (a fork's real child log: the marker on line 2, the load line on line 21); a window cut at an OFFSET the
chain took some seconds late would have lost it.

Two facts of the pin that the registration's text does not state, and how the reader handles them:

- **A crash restart's line is not `Restarting from <file>`.** At pin `15136b61` the launcher prints
  `♻️  Auto-restart #<n> after crash from <basename>` after a crash (`src/main/launcher/run.py` lines 855 to 857 at
  that commit) and `✅ Restarting from <basename>` only otherwise (line 859). §16.6 item 1 names the second form for
  a crash restart. The reader accepts BOTH for kind `crash`: either names the file, and the row and the child's
  load line must agree with it.
- **The `[MAGNET]` banner never reaches the child's full log.** It is an event line of the LAUNCHER's log (X74's
  real records: 2 lines in each round's launcher log, 0 in each run's `launcher_child.full.log`), where §16.6
  item 2 looks in the child log. The reader looks for both forbidden strings in the launcher log AND in this
  launch's child blocks.

The line forms are the pin's own prints, at `15136b61`: the start line `src/main/launcher/run.py` 611; the block
marker `src/main/launcher/child.py` 364; the interval line `src/agents/training/graceful_restart_callback.py` 88
(the child's, relayed into the launcher log); the load line `src/main/train/model_build.py` 257 and the
`[LearnerSeed]` line 323; the step-filter line `src/agents/training/pool_seed.py` 446 to 453; the dry run's role
and steps lines `src/main/launcher/dry_run.py` 253 and 341.

## A stand-in

`standin` reads the same guards, by the same code, on one of X73's three unchanged forks of the same parents at
the same pin, under X73's parameters: the leg-1 fork form made from the parent's RUN DIR, typed seed 7361..7363,
target 320,000,000, a 24-hour interval, no `--log-level`. Its record says `"standin": true`. `leg` refuses any run
that is not X75's, and `standin` any run that is not one of the three. It exists so the reader can be executed on
real records before an X75 run exists; a stand-in's record is never an X75 leg's.

## Where the reader differs from the registration's text

Each adds a VOID or narrows a pass; none removes a check of §16.11.

- `k9b`'s coverage bar (9/10 of the fork's steps), the cut-step check and the non-finite FATAL in every rotation
  are the reader's reading of "over the fork run's OWN rows through the leg's step" (§11); §16.11 item 2 names no
  figure.
- `parent` (leg 1) also judges the directory the fork was made from; `pool_seed` also the parent's name, "none
  later" and the startup line; `inherit` also `truncated_at_step`; `lever` also `model_config.json`, `cli_args`
  and any `*.magnet.pt`; `pin` also the torch in the `pin_history` entry.
- `starts` folds in §16.6 item 3's learner-seed line, and reads item 2 on a pid's block (above).
- **Not read here:** §16.6's 1,800 s window (the chain's, at the time); §11 (c)'s `latest.txt` (the file as it
  stood at the crash is gone: the reader ties the row, the launcher's line and the child's load line instead); the
  parents' run-dir finals re-hashed after every leg (§16.9 step 5, the chain's).
- **A rotation of the child log between two starts of one launch** would leave a row's OFFSET counted in the old
  file: a VOID (a HOLD), never a wrong pass. A leg writes about 10 MB (X73's forks: 3.9 MB for 20M steps), far
  under the 64 MiB cap.

## The three end crosses (§9, REPORTED)

They decide nothing and carry no class. Three 3 × 3 matrices, **9 cells × 4,000 mirrored pairs** each, X70's
protocol at X75's pin `15136b61` (both sides greedy, batches of 500 pairs, schedule seed 0, `--oracle-reveal-mode
off`, purpose `ab`, label `x75_b1_dose`), read with X70's `rect_stat` run from X70's frozen rule file:

| `--cross` | rows × columns | family (§15) / request (this tool's name) |
|---|---|---|
| `end_vs_l300` | the end files × the three archive parents' 300M finals | `x75_end_vs_l300_h2h` / `x75_end_vs_l300` |
| `end_vs_nom` | the end files × the three `nom` files | `x75_end_vs_nom_h2h` / `x75_end_vs_nom` |
| `l300_vs_nom` | the parents' 300M finals × the `nom` files | `x75_l300_vs_nom_h2h` / `x75_l300_vs_nom` |

```bash
python -m main.x75.cross drive --cross <kind> --pin-dir <checkout at 15136b61> --work-dir W --device cuda
python -m main.x75.cross load-check --pin-dir <checkout at 15136b61> [--cross <kind> ...]
python -m main.x75.cross plan --cross <kind> --work-dir W        # the two plan files only
python -m main.x75.cross read --work-dir W                       # re-derive the report from the ledger, no game
```

**The nine files** are constants of `main.x75.spec`, each read only at its registered path under the archive and
only at its registered sha256, with the record beside it re-checked (`finals.json`, or the parent copy's
`SHA256SUMS`). A file that is gone or moved refuses the crosses that name it (exit 3); nothing is substituted.

| group | files | pinned by |
|---|---|---|
| `end` | each fork's LAST archived leg-end final: `finals/L400` for lineages 5101 and 5110 (two legs), `finals/L350` for 5102 (`PRECISION-STOP` after one) | 350M: Amendment 1 item 3 and `slots_L1.json`. 400M: the chain's `finals.json`; Amendment 1 item 4 names the steps and the research ledger's entry of 2026-12-12 the first eight hex digits |
| `l300` | `x75_b1_dose/parents/<parent>/final_model.zip` | §2.1's table |
| `nom` | X72's round-4 archive copies | the read specs' `pinned` refs (§8.1) |

**The load step** runs before a family is registered: the play tool's own loader at the pin, on the CPU, on the
cross's six files (`main.x73.cross`'s step). A refusal is a HOLD (exit 5). §9's UNVERIFIED ("the play tool at this
pin loads the `nom` files for an in-house cross") is answered there: each cross loads only its own files, so a
`nom` refusal drops `end_vs_nom` and `l300_vs_nom` and `end_vs_l300` still plays.

**The read** writes `report.json` (`"decides": "nothing"`: the matrix, `delta_hat_pp` = the rows' mean lead over the
columns, `interval90_pp`, no class), `cells.json` and `read.json`; never an `h.json`. A cell that is missing, not
`OK`, off 4,000 completed pairs, or whose rows carry a voided pair or an aborted game makes the cross
`INCONCLUSIVE` (exit 6) with no statistic: the play tool at the pin writes no voided pair, so such a row is not
read on its completed pairs (the conservative reading; §9 names no such row). A planned batch with no row is a HOLD
(exit 5, the look not spent) that a re-run of `drive` plays; one look a work dir. The exit codes, the venue / pin /
seed refusal (exit 7), `--accept-incomplete` and `--rehearsal-pairs` are [`x73_tools.md`](x73_tools.md)'s.

The rows land in the eval ledger of record (the run archive's `_ledger`; `--ledger-root` moves it), as every
registered cross's do. `drive` on `cuda` needs the caller's GPU lease.

## Verified by execution, and not

The guard reader:

- **Executed on CPU, read-only, on the box's real files (2026-12-08):** `standin` on the three banked X73
  unchanged forks with their chain records (`~/.claude/jobs/x35/x73/<seed>.launcher.log` and `.dryrun.txt`) and a
  one-row starts file each: exit 0, no guard VOID.
- **Tested on synthetic runs** (`src/main/x75/guards_test.py`, the K9(b) judge the kit's real reader on real
  TensorBoard event files): a clean leg 1 and leg 2 with one interval restart in the launcher's real line order;
  each guard VOID alone; each allowed and forbidden file at a launch, an interval restart and a crash restart in
  both line forms; the rows, the kinds and the four OFFSET boundaries; the stand-in; the three exit codes; §16.9
  step 2's command line, token for token.
- **UNVERIFIED:** any guard on a REAL X75 leg (none exists: a false VOID is a HOLD, never a wrong read); a real
  interval or crash restart's rows as the chain writes them (the three stand-ins have no restart).

The end crosses:

- **Executed on the box's real files (2026-12-18):** `plan` and `load-check` on all three crosses at the pin
  checkout (the nine files hash to their pins and load, the `nom` files too: §9's UNVERIFIED is answered, no cross
  dropped); a 2-pairs-a-cell rehearsal of `end_vs_nom` on the card into a scratch ledger (two architectures in one
  cross, 36 games, exit 0); then the three registered crosses on the card, `drive` exit 0 each, 72 rows and 72,000
  games a cross, every cell at 4,000 completed pairs with no voided pair, under
  `<archive>/x75_b1_dose_end_crosses/<kind>/`. A cross took 40 to 46 minutes of card, about 16 of them the cold
  compile of the eval graphs with the CPU side at nice 19 on the agent cores.
- **Tested on a synthetic archive and ledger** (`spec_test.py`, `cross_test.py`): every table against the PREREG's
  text, `slots_L1.json`, the read specs and the research ledger; a file gone, moved or off its record; the three
  plans; the report against X70's own `rect_stat`; each `INCONCLUSIVE` reason, hold and refusal; the driver's call
  order and exit codes; a `nom` file the pin cannot load dropping the two `nom` crosses only.
- **UNVERIFIED:** the `cpu` venue and `--accept-incomplete` on real files (neither was needed).
