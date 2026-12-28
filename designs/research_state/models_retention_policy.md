# `models/` retention policy

*Written 2026-09-06. ⚠️ **SUPERSEDED IN PRACTICE 2026-10-09:** the owner approved, and the orchestrator applied, a coarser PRE-RUSTBORO SKELETON (§0 below states what each pre-`rb_` run keeps — moved here from the root `CLAUDE.md` on 2026-10-09; per-path plan `~/gen3ai_archive/models_cleanup_2026-10-09_plan.tsv`; ~386 GB freed with the finished `rb_` compile caches; a second, cache-only pass on 2026-10-19 freed ~177 GiB more, also in §0). The tiers below were NOT applied as written.* *(Original:) **Nothing has been applied.** Both policies below have been run as dry runs
and their reports are committed beside them; the `--apply` commands are in §7.*

## BOUNDARY-1's banked cells are PROTECTED (rule written 2026-11-17; in force until a written owner decision releases it)

**The runs:** all twelve of BOUNDARY-1's (B1) runs, `models/rb_b1c_s5101`, `_s5102`, `_s5110` (C); `rb_b1w_s5103`, `_s5104`, `_s5111` (W); `rb_b1br_s5105`, `_s5106`, `_s5112` (Br); `rb_b1wb_s5107`, `_s5108`, `_s5113` (WB). **What is protected:** each run dir whole, as the tool enforces it. The part later reads rest on, for C and W: the 50M and 100M look checkpoints (the first `checkpoint_<N>_steps.zip` at or after 50,000,000 and at or after 100,000,000 steps, below +1,000,000) each with its sidecar `.json`, `final_model.zip`, and the look files (the committed `looks/` folder of `measurements/boundary1_scratch_2026-11-09/` and the ledger rows it wrote). Br and WB are held whole because a registered card may name them (`measurements/fresh_cell_frame_2026-11-17/FRAME.md` § 2 items 6 and 7).

**Why:** they are the CONTROLS of every later fresh-cell arm (a fresh cell is read against a banked cell: its cost is one cell instead of two). B1 §4 forbids thinning only "before §9's reading is closed", so without this rule nothing keeps them past B1's close while the fresh cells' 100M looks come weeks later (FRAME finding F2). The weights are irreversible: a thinned control cannot be regenerated.

**Who enforces it:** `tiers.BANKED_B1_PREFIXES` (`src/main/ops/archive_grooming/tiers.py`) (`rb_b1c_`, `rb_b1w_`, `rb_b1br_`, `rb_b1wb_`), the one list, read by `--thin-run` (refused, `ThinRefused`), the standing policy (the run is REFERENCED, never CLOSED) and the tiered policy (a REVIEW HOLD: no plan at all). Tests that fail on revert: `thin_run_test.py::test_boundary1_banked_cells_are_refused`, `tiered_test.py::test_boundary1_banked_cells_get_no_plan_and_a_neighbour_does`, `dryrun_test.py::test_boundary1_banked_cells_are_never_closed_by_the_standing_policy` (all in `src/main/ops/archive_grooming/`), and at `--apply` the re-check of the next section.

**Release:** only a written owner decision, naming the runs, edited into this section and the tuple in the same commit. This rule deletes nothing and asks nothing of the owner; deleting run data is the owner's alone. No agent thins, moves or rewrites these runs by any other route either (a hand `rm`, `mv` or a re-save is the same act).

## A REGISTERED fresh cell's runs are PROTECTED until its read is recorded (rule written 2026-11-20)

**The runs:** every run whose name starts with a prefix in `tiers.OPEN_FRESH_CELLS` (`src/main/ops/archive_grooming/tiers.py`): **today ONE card is open: `rb_x78_`, X78's three filtered runs (`rb_x78_s5401`–`s5403`, named by [`fresh_arm_x78.json`](measurements/x78_adv_filter_2026-12-25/fresh_arm_x78.json)) and its spare `rb_x78_s5409` (registered 2026-12-25, [X78's PREREG](measurements/x78_adv_filter_2026-12-25/PREREG.md)). Its read is ledgered (2026-12-26) and the prefix stays held by a standing instruction never to thin those runs: only the orchestrator or the owner releases it. No read lineage is held.** `rb_plain1_`, PLAIN-1's three fresh runs (`rb_plain1_s5301`–`s5303`, spare `rb_plain1_s5309`), was RELEASED by its verdict (ledger 2026-12-28, `BEHIND-CLOSING`); under the ordinary rules every `final_model*.zip` stays, and so does each checkpoint its two looks played (at 12, 18, 25, 35, 42, 50, 70, 85 and 100M: rule 3 of "Named-checkpoint protection" below reads the looks' `inputs.json`), so a continuation from 100M stays possible. `rb_x75_b1c_`, X75's three forks of BOUNDARY-1's candidates (`rb_x75_b1c_s5101`, `_s5102`, `_s5110`; registered 2026-12-07, [X75's PREREG](measurements/x75_b1_dose_2026-12-07/PREREG.md) §3), was not a fresh cell and was held under this rule because the forks' periodic checkpoints were the plateau tool's nodes and their leg-end finals what X75's Kakuna read played; it was RELEASED when that read was recorded (2026-12-14, `DOSE-BELOW-BAR`; `tiers.RELEASED_FRESH_CELLS` carries the ledger heading). The forks' parents (`rb_b1c_*`) stay under the section above. Q6-N's `rb_q6n_` (`rb_q6n_s5211`–`s5213`, spare `rb_q6n_s5219`) and Q5-N's `rb_q5n_` (`rb_q5n_s5201`–`s5203`, spare `rb_q5n_s5209`) were each RELEASED by the card's STOPPED-AT-50M read (2026-11-24 and 2026-11-25; `tiers.RELEASED_FRESH_CELLS`; neither 100M leg is run). Each entry names the PREREG that keeps the runs. **What is protected:** each run dir whole, so every checkpoint the PREREG keeps (the 50M and 100M look checkpoints with their sidecars, the finals, the training curves the reported items read) is kept. The card-check pilots (`q6n_pilot_s5299`, `q5n_pilot_s5298`) are NOT held: no look reads them.

**Why:** a look reads a named checkpoint of each run, a lost one costs the card its one replacement (PREREG §4), and both PREREGs recorded that nothing in code refused a grooming plan for these names (Q6-N §10 F6, Q5-N §10 F5).

**Who enforces it:** `tiers.fresh_cell_hold`, and `tiers.retention_hold`, which is that rule or the banked B1 rule above. The three planners read it: `--thin-run` refuses (`ThinRefused`, exit 3), the standing policy never CLOSES the run (it is REFERENCED), the tiered policy gives it a REVIEW HOLD (no plan). Both `--apply` paths re-check it at execution (`dryrun._assert_not_held`, called by `apply_plan` and `apply_thin_run`): a plan that names a held run, by its name or its symlink's target, raises `UnsafeDeletion` before anything is deleted. `main.ops.arm_chain`'s arm end reaches the same refusal and HOLDs. Tests that fail on revert, all in `src/main/ops/archive_grooming/fresh_cell_hold_test.py`: `test_every_run_a_registered_fresh_arm_file_names_is_held_or_released` (it reads every committed `fresh_arm_*.json` that carries a `prereg`, so a card dropped from the dict, or a new card registered without a hold, fails), `test_thin_run_refuses_a_fresh_cell_run`, `test_the_standing_policy_never_closes_a_fresh_cell_run`, `test_the_tiered_policy_gives_a_fresh_cell_run_no_plan`, `test_apply_plan_refuses_a_plan_that_names_a_held_run`, `test_apply_thin_run_refuses_a_plan_for_a_held_run`. While no card is open, the tests that need a held run open a synthetic card (the `open_card` fixture, prefix `rb_q9n_`), so the planners' refusals stay tested; `test_a_released_cell_is_no_longer_held` covers Q6-N and Q5-N, `test_plain1s_finals_and_every_file_its_looks_played_stay_kept` what PLAIN-1's release must still keep, and `test_x75s_fork_runs_are_released_by_their_recorded_read` with its neighbours X75's release.

**Release:** the commit that RECORDS the card's closing read (its 100M class, or STOPPED-AT-50M) moves the prefix from `OPEN_FRESH_CELLS` to `tiers.RELEASED_FRESH_CELLS` with the ledger heading of that record. Release only returns the runs to the ordinary policies; deleting run data stays the owner's. A newly registered card adds its prefix in the commit that registers its arm file (the first test above fails until it does).

---

## 0. What was APPLIED — the pre-Rustboro skeleton (owner, 2026-10-09)

🚨 **The PRE-RUSTBORO SKELETON was APPLIED 2026-10-09 (owner):** every pre-`rb_` run keeps only `metadata.json`, `model_config.json`, TensorBoard, every jsonl (incl. `value_sidecar/`), small json/md/png, its `final_model*.zip` (or its newest checkpoint when it has none) and every file the baseline registry names — intermediate checkpoints, snapshot pools, eval traces, compile caches and `best_model/` are GONE (~322 GB) — ⚠️ WHOLE directories went when no kept file sat inside, so the per-checkpoint sidecar JSONs in `checkpoints/*.json` went too (`main.dose` now reads a skeleton run's LR from its TB curve, `6ed20cdd`); finished `rb_` runs lost only their `compile_cache/` (~64 GB; a resume recompiles). The per-path plan is `~/gen3ai_archive/models_cleanup_2026-10-09_plan.tsv`.

🚨 **The 2026-10-19 DISK RECLAIM was APPLIED (owner ask "reclaim unused disk"; the orchestrator ruled per category), ahead of X35 batch 1 (≈ 263 GiB asked): free space went from 286.8 GiB to 464.0 GiB.** No checkpoint, snapshot, eval trace, `tb/` or sidecar was deleted anywhere. Only regenerable caches and dead scratch went:
- **`compile_cache/` of the 42 FINISHED `rb_` runs that had one: 117.98 GiB.** A run's own cache is reused only by that run's own restart (`main.train.lifecycle._declare_compile_cache`: a fork starts empty, and readers get a private cache), so a resume recompiles. Live X34 `rb_toy_ent_s4002_deep` and `rb_x26_s2601` were excluded.
- **The 2026-10-07 static-token SPEED-benchmark scratch `~/.cache/gen3ai/st1/launch/models/*/{compile_cache,snapshots}`: 25.56 GiB**, plus its pin worktree `st1/wt`. Nothing ran from it, and no committed doc names the path except `scripts/ops/README.md`'s note on its crashed `s_read.py` copy. Its model zips, `tb/`, logs and per-cycle jsonl stay, so the speed read can be recomputed.
- **14 compile-cache dirs inside `~/gen3ai_archive` measurement scratch: 17.55 GiB.** The raw data beside them stays, because committed docs cite it.
- **`models/gen{8,9}_launcher.log` gzipped** (2.83 GB → 21 MB, lossless).
- **16 dead agent worktrees, ~9 GiB, every branch KEPT.** The 8 dirty ones (the 2026-10-10 `CLAUDE.md` cuts, whose files are all on main) were salvaged first to `~/gen3ai_archive/worktree_salvage_2026-10-19/` (a diff and an untracked-file tarball each, plus an `INDEX.txt`). 20 more were left alone because they carry a Claude Code lock naming a live session.
- The pip cache was purged.

NOT applied, by ruling: the STANDING policy's thinning (31.5 GiB in 42 CLOSED `rb_` runs, because weights are irreversible and the caches sufficed), a manual trim of `compile_shared` (its LRU pruner keeps it at its 20 GB cap), and the finished studies' pin worktrees under `~/.cache/gen3ai/`. The per-path allowlists, delete logs and the standing dry run are in `~/gen3ai_archive/disk_reclaim_2026-10-19/`.

🚨 **The 2026-12-20 DISK RECLAIM was APPLIED (owner ask, 2026-12-20: "clean up unneeded old runs, snapshots etc."; free space went from 22 GiB to 51.6 GiB).** The disk had reached 98 % after `/var/log/syslog` grew to 17 GB from the prober web server's accept-error loop. No whole run directory was deleted: every unprotected run is named in `designs/` or is a lineage ancestor. The per-path log is `~/gen3ai_archive/retention_thin/cleanup_2026-12-20.jsonl`, with the tool logs `thin_<run>_<stamp>.json` beside it.
- **Phase 1, `--thin-run --drop-snapshots` on 42 unprotected runs: 422 files, 10.77 GiB freed (allocation).** It kept the 10M nodes, the finals, every cited checkpoint and `latest.txt`; the kept-file sha256 hashes matched before and after (0 mismatches).
- **Phase 2, the `anchor/` game-trace dirs of 10 finished reads: 19.03 GiB freed**, each with its `record.json` byte-identical to the committed record: `x60t_read` look1 and look2, `x63_read/stageA`, `boundary1_plateau_pstar`, `n4_capacity_look1_2026-10-31`, `x35_x48_read/look1`, `x41_d3_read/look2`, `belief_prior_mix_2026-10-26/l100`, and `v_rank_2026-11-18/live` look1 and look2.
- **Earlier the same day** the orchestrator deleted `kakuna_entropy_2026-11-16/state/anchor` (X67, 11 GiB, its record byte-identical to the committed one), and the G3 SIXES launch driver removed its own two ended forks' snapshots (2.1 GiB) and thinned them (its Amendment T1).
- **Archive dirs that live reads depend on, to PROTECT in future passes:** `metamon_cache_2026-09-24`, `x72_swap_plateau`, `x74_swap_dose`, `x75_b1_dose`.

🚨 **The SECOND 2026-12-20 DISK RECLAIM was APPLIED (owner approval, about 19:25: reduce to finals the finished `rb_` runs over 30 days old that are cited only in ledger or measurement docs; free space went from 66.9 GiB to 186.0 GiB).** The 66.9 GiB start includes the owner's earlier truncation of the 17.3 GB syslog; the prober web service that caused the flood was fixed (`d05adf771`, `7dc9124a7`, `6299a5a36`). The per-path log is `~/gen3ai_archive/retention_thin/cleanup_2026-12-20b.jsonl` (phase `2b`: one row per run; `2b-tool`: the grooming tool's rows), with the tool logs `thin_<run>_<stamp>.json` beside it.
- **139 runs qualified: 129 were reduced and 10 were SKIPPED for having no `final_model.zip`.** They were not touched (a skip wrote no log row): `rb_es_end_s2001`, `rb_es_gpucheck_end`, `rb_x35_ce3dswap_s7321.FITCHECK_NO_MAGNET_COLUMN`, `rb_x35_d1wide_s3501.crashed-20261022`, `rb_x35t_n4ffn_s3642.gpufault-20261101`, `rb_x5ab_fm_s1006`, `rb_x5ab_oracle_full_s1001`, `rb_x5ab_oracle_sp_s1001`, `rb_x60t_s3501.aborted-20261106` and `rb_xs_s2701_void_updatefit` (crashed, aborted or voided runs; reducing them would leave no usable weights).
- **Kept in the 129 for every committed doc, spec, record, chain script or lineage that names it:** 315 checkpoint files across 101 runs and 157 snapshot files, with `rb_xs_s2701/snapshots` whole and `rb_x60t_s3502/eval_traces` whole.
- **Two mechanisms.** The grooming tool (`--thin-run --drop-snapshots`, final-only spacing) ran on 60 runs and freed 3.73 GiB; plain deletion of the rest of `checkpoints/`, `snapshots/` and `eval_traces/` freed 115.87 GiB (allocation).
- **Kept in EVERY run:** `final_model.zip` and its magnet sidecar, every top-level sidecar, `tb/`, `best_model/`, `value_sidecar/`, the logs, and the `checkpoints/*.json` sidecars (`main.dose` reads them).
- **Integrity:** the sha256 hashes of all 129 runs matched before and after (0 mismatches).
- **Consequence:** these 129 runs can no longer be resumed or forked midway, except at a kept checkpoint.

**FIXED 2026-10-19 (was TECH DEBT): the STANDING plan used to delete `checkpoints/*.json` SIDECARS together with their zips.** `dryrun.plan_checkpoints` (`src/main/ops/archive_grooming/dryrun.py`) (shared by the standing policy and tiers 1-3) now keeps EVERY `checkpoint_N_steps.json` (reason "checkpoint sidecar — the record, not the weights") and computes the ends, stride and pins over the ZIPS only, so a re-plan after a thinning is not thrown by orphan sidecars. Tier 4 keeps them by its own rule (§4). `main.dose` reads a run's LR from them. Tests that fail on revert: `archive_grooming_dryrun_test.py::test_every_checkpoint_sidecar_is_kept_even_when_its_zip_is_thinned` and `::test_a_sidecar_left_by_an_earlier_thinning_does_not_move_the_ends_of_a_replan`. Checked read-only against `models/` (`--policy standing`, output to /tmp): 240 zips planned for deletion, 0 sidecars. The standing policy is still NOT applied (see above).

### Per-run F22 thinning (`--thin-run`, added 2026-10-20)

X35 batch 1 thins each FINISHED arm to its 10M nodes + final as it ends (the launch sheet's F22; `--thinning` on a launch declares it). That is a per-run act, not a census, so it is a mode of the same script:

```bash
cd /home/goodlad/dev/gen3ai && export PYTHONPATH=$PWD/src && CUDA_VISIBLE_DEVICES="" \
  python -m main.ops.archive_grooming.dryrun --thin-run <run> [--drop-snapshots] [--apply]
```

- **Kept:** every `checkpoint_N_steps.zip` that is the first checkpoint at or past a multiple of 10M (`--node-step`; `--nodes-from absolute` is the default, `fork` counts from the fork step's 1M bucket; the fork start is the parent's node, never the run's), the newest checkpoint zip (the final), the `latest.txt` pin, every file a `reference_population_*.json` or `x35_pool_*.json` names, and every checkpoint a record NAMES (the next section); EVERY `checkpoint_*.json` sidecar, `final_model*.zip` (and its `final_model.magnet.pt`), TensorBoard, jsonl, eval traces and readout artifacts (only `checkpoints/*.zip` with their magnet sidecars, and with `--drop-snapshots` the `snapshots/` pool, are ever candidates). A node with no checkpoint within half a median spacing of it is printed as a FINDING, never guessed.
- **A magnet sidecar goes with its zip** (`checkpoints/checkpoint_N_steps.magnet.pt`, `gen3_magnet_kl_v1`; `per_run.plan_weight_sidecars`). It is a copy of the weights (about 25 MB), read only by a resume of that one zip (`agents.training.magnet.sidecar_path`), so unlike the `.json` record it is deleted exactly when its zip is: in the same pass, or as an ORPHAN on a later pass when the zip is already gone. It is never deleted while its zip exists, and the sidecar of the checkpoint `latest.txt` names always stays; `--apply` re-checks both against the disk (`per_run.weight_sidecar_refusal`). Before 2026-12-18 the plan kept these as "unrecognised name", which left 144 orphans (about 3.6 GiB) in each X76 run. The standing and tiered planners still keep them (the safe direction; neither has been applied to a magnet run).
- **`--drop-snapshots`** drops the run's `snapshots/` pool WHOLE under the tiered planner's rule (§5): it stays when a run forks this one, a script names the run (a committed script, or one under the scan's home roots: chain and job scripts), a record names the pool (`<run>/snapshots…`, or a `snapshot_N.zip` token tied to the run's family), or the baseline registry names a file in it. Code: `src/main/ops/archive_grooming/per_run.py`.
- **Bytes are counted by ALLOCATION**, hardlink-aware (`per_run.allocated_freed`): a checkpoint zip is often hardlinked to a snapshot or `final_model.zip`, so an inode frees its blocks only when every one of its names is deleted. The dry run prints both the by-name size and the freed allocation; the 2026-11-28 reclaim found the by-name figure overstated F22's yield by 33.5 GiB of 197.3 (its F1).
- **Refused (exit 3, nothing read further):** a run a launcher / trainer process names, a live pid in `~/.claude/jobs/*/<run>.pid` (or `--pid-file`), a process whose cwd or open fd is inside the run dir, `rb_x26_*` / `rb_x34*` / `rb_toy_ent_*`, any run `designs/baselines.json` mentions, a run with no `final_model*.zip` (`--allow-no-final`), an unreadable registry or reference file, and a named-checkpoint scan that cannot run (all fail closed).
- **Dry run by default.** It lists every protected checkpoint with the references that protected it. `--apply` re-checks each path with `_assert_safe` (no symlinks, zips only) and refuses a plan built without the named-checkpoint scan or deleting a named file (`_assert_named_kept`); a pool drop passes `tiers.assert_safe_tiered`. It sha256-hashes every kept file and `final_model*.zip` before and after, exits 4 on any mismatch, and writes the log (with the freed allocation and the named protections) to `--log-dir` (default `~/gen3ai_archive/retention_thin/`).
- Tests (they fail on revert): `thin_run_test.py` (each refusal, the `.json` sidecars, the magnet sidecars: with their zip, as orphans, under a kept zip and under the `latest.txt` pin; the node selection, the protected references, the apply) and `named_refs_test.py` (the protections, the refusals, the hardlink accounting, the pool rule).

### Named-checkpoint protection (every thinning path, added 2026-11-28)

**A checkpoint a record names is never thinned**, by `--thin-run`, `--policy standing` or `--policy tiered`. There is no switch to turn it off. On 2026-11-28 an owner-approved thinning of 81 finished runs used `--thin-run`, which then kept only the nodes, the final, the pin and the X35 references; the cited checkpoints survived only because the executor built `--protect` sets by hand. Code: `src/main/ops/archive_grooming/named_refs.py`.

- **Read, in full and in sorted order:** every committed text file (`git ls-files`: registrations, read specs, the WHOLE ledger, `designs/baselines.json`, `src/` fixtures, scripts; minus `tiers.is_bookkeeping`, the tool's own source, tests and census reports), `~/gen3ai_archive/*chain*.sh`, all of `~/.claude/jobs/` and `~/.cache/gen3ai/handoffs/` (`--refs-home` relocates the home), and every other run's `metadata.json` / `model_config.json`. About 40,000 files (826 MiB) in about 10 s, measured 2026-11-28.
- **A checkpoint `checkpoint_N_steps.zip` of run R is protected by** (1) a path naming it under R (`R/…checkpoint_N_steps…`, R a whole name); (2) the token `checkpoint_N_steps` tied to R's FAMILY (R minus its trailing seed digits): anywhere in a file of at most 100,000 characters that mentions the family, within 5 lines of a mention in a larger file, or in the same `#` section of a larger Markdown file. That catches brace ranges and seed tables, which a whole-name match misses; (3) a record row `"R": [N, "<sha256>"]`, how a read's `inputs.json` states the files it played (a step and a hash, no path; added 2026-12-28 with PLAIN-1's release); (4) another run's lineage or `original_command` resolving to it.
- **A trainer's report about its own pool or disk is not a reference**: `[SELFPLAY] Snapshot promoted` / `pool snapshot loaded` and the launcher's `disk space  :` probe lines are skipped. Read as references, those lines in the runs' own launcher logs would have kept nearly every checkpoint of every run with a log under `~/.claude/jobs/`.
- **A mention of `R/checkpoints/` as a directory or a glob protects no file.** The dry run lists it as a note.
- **Fail CLOSED.** Each of these refuses (exit 3) and nothing is planned: a missing or unreadable root, an unreadable file or directory, a failing `git ls-files`, an unparseable run sidecar, or a scan past its 1,800 s budget. A symlink is never followed and a file that vanishes mid-scan is skipped; the dry run counts both.
- **Checked against the 2026-11-28 thinning** (read-only, current state): over the 81 runs' pre-thin checkpoint names it protects 128 files, and none of them is gone. The executor's hand-built sets covered every one. The executor also kept 102 more that this protection would not keep: 101 in Q5-N / Q6-N and 1 in `rb_es_prod_s2002`, each named only by the trainer self-report lines above.

The run archive is the one thing in this project that is never reproducible. A checkpoint is a
weight file that no amount of compute re-derives, because the run that produced it consumed dice,
a pool, an opponent distribution and a commit that no longer all coexist. So the whole tool is
built to **REFUSE rather than to reclaim**: every rule below says what is KEPT and why, the
deletion set is what falls out, and a run the rules cannot classify gets *no plan at all*.

Two policies live in one module, `src/main/ops/archive_grooming/dryrun.py` (`python -m main.ops.archive_grooming.dryrun`; its census reports still land in `designs/research_state/measurements/`):

| policy | what it asks | frees |
|---|---|---|
| **`--policy standing`** (the DEFAULT) | *is this run CLOSED?* — one rule for all of them | 18.8 GB / 7.3% |
| **`--policy tiered`** | *which ERA, and is anything still reaching for it?* | **87.9 GB / 34.1%** |

The standing policy is unchanged and stays the default. The tiered policy is what this document
specifies.

---

## 1. Why a second policy, in three measurements

**(a) The standing policy cannot see 20.8 GB.** It only ever plans inside `checkpoints/` and
`eval_traces/`. But 13 pre-v8 runs use the LEGACY layout with their checkpoints at the run ROOT —
**1,440 files, 20.76 GB** — which is more than the standing policy frees across the entire archive.
No amount of tuning its stride reaches them; it is looking in the wrong directory.

**(b) `snapshots/` has 52.2 GB and no rule at all.** It is the archive's second-largest consumer
and the standing policy says nothing about it, deliberately (it measured it and proposed nothing).

**(c) Whole eras are no longer in play, and the owner said so.** Verbatim, 2026-09-06:

> "Yes, please work on a reasonable retention policy, especially pre ai_v8 eras, as we are unlikely
> to need anything from them as there wasn't a 'novel' outcome, more getting the pattern established
> and us able to make meaningful progress."

That is the licence for tier 4, and it is quoted in the code, in the report, and here — three
places, one sentence, so nobody has to reconstruct the reason from a GB figure.

---

## 2. The tiers

First match wins, and the ORDER is the safety order: a run that is LIVE-adjacent is never graded
on its era.

| tier | who | what happens to it |
|---:|---|---|
| **0 · LIVE** | a launcher/trainer process names it · its training output was written within `--recent-days` (7) · its run dir is a SYMLINK into a launcher worktree · **or it is a (transitive) model-graph ancestor of any of those** | **nothing** |
| **1 · REFERENCED** *(any era)* | the **BASELINE REGISTRY** names it (§3.3 — and its named FILES are kept at every tier) · a committed **script** names it · a committed **measurement artifact** names it · the ledger's last **1500** lines name it · **another run's model graph names it** · it carries a **REVIEW HOLD** (§5) | the standing policy + the snapshots rule (a HOLD suppresses the plan entirely) |
| **2 · v9+ CLOSED** | era ≥ ai_v9, nothing reaches for it | the standing policy + the snapshots rule |
| **3 · v8 CLOSED** | era = ai_v8, nothing reaches for it | first + last + `latest.txt` pin, **no every-10th stride** + the snapshots rule |
| **4 · PRE-v8** | ai_v5 / ai_v6 / ai_v7, and the un-prefixed `run_2026*` dirs dated before 07-17 | **AGGRESSIVE keep-list** (§4) |

**Recency is part of tier 0, not tier 1.** An arm launched between ledger updates has no other
signal, and the tiered policy retires the blanket "v8-era" protection the standing policy leans on
— so the recency window has to be the thing that catches a fresh family. On this archive that is
69 of the 100 tier-0 runs.

**An era the tool cannot read is graded as tier 2, the GENTLEST closed tier — never tier 4.** An
unreadable name must not be able to buy an aggressive plan. `era_of()` reads the generation from
the run name, then the lineage, then a date (`run_YYYYMMDD…` or a trailing `_MMDD`) against the
2026-07-17 cutoff (`ai_v8_01_zarch_film_0717` is the first ai_v8 run); anything else is `unknown`.

---

## 3. The two mechanisms that are NEW, not just re-graded

### 3.1 The reference graph reads `original_command`, not only `lineage`

The `lineage` block postdates most of the archive. **The live `v8rep_*` replication arms carry
`lineage: null`** — their fork parent (`ai_v8_04`) and their three teachers (`ai_v8_09` / `_06` /
`_13`) exist only inside `original_command`. And the ledger tail does not name those teachers
either (measured: the last 1500 lines name 12 runs; none of them is a teacher). Under the standing
policy the blanket "v8-era" rule saved them by accident. The tiered policy retires that blanket, so
it has to see the edges properly.

`build_model_graph` therefore unions `lineage_refs` with `argv_refs`, which scans each run's
`metadata.json` (`original_command`, `launcher_command`, `cli_args`) for any other run's name and
classifies the edge by the nearest preceding flag: `--model` ⇒ a FORK edge, `--stable-opponents` /
`--exploiter` / `--exploiter-ladder` / `--warmstart-consensus` ⇒ a POOL-SOURCE edge,
`--distill-teacher` / `--win-prob-pbrs-source` ⇒ a TEACHER edge, anything else ⇒ a bare mention.
That distinction is load-bearing for the snapshots rule: **a teacher is not a fork parent — it does
not seed a pool.**

### 3.2 An artifact that ENUMERATES the archive is not a reference to anything in it

**The first tiered run put all 118 non-tier-0 runs in tier 1 and graded nothing.** The cause is
self-referential: the committed census `archive_grooming_dryrun_2026-09-06.md` names every run in
`models/` by construction, and so does every lineage / sidecar sweep. A retention policy that reads
its own previous report as evidence can never close a run.

So `is_bookkeeping()` excludes a committed file by BASENAME prefix — `archive_grooming_`,
`fh_lineage`, `folding_history_`, `sidecar_audit`, `run_inventory` — from BOTH the artifact and the
script protection paths. Matching the basename means a future dated copy is covered without an edit.
The tool's own source and tests (`src/main/ops/archive_grooming/`, `tiers.BOOKKEEPING_DIR_PREFIXES`) are excluded the same way: they name runs as fixtures and protected prefixes, and would otherwise read as scripts that reach for them.

---

### 3.3 A registry-NAMED baseline survives every tier — file by file

**`designs/baselines.json` (`gen3_baselines_registry_v1`) is a third reference source, and the
FILE-level half of it is the load-bearing one.** A baseline is the thing a result is read against;
a NAME is only worth having if it still resolves a year from now, which is exactly what a retention
pass can quietly end. So `tiers.baseline_protected()` reads the registry and the
policy uses it twice:

* **RUN level** — a registry-named run is **tier 1 REFERENCED**, with the reason naming the file.
* **FILE level** — every file the registry NAMES is added to the keep-list inside
  `assert_safe_tiered()`, the ONE choke point every tiered plan passes through (the tier-4 plan, the
  pool plan, and `apply_plan` before execution). So the protection covers every tier by
  construction rather than by remembering, and it is a REFUSAL — a plan that names such a file
  raises `TieredRefusal` rather than being silently trimmed.

**MEASURED 2026-09-06, and the measurement is what says which half matters.** All five runs the
seeded registry names are ALREADY tier 1 by the committed-file scan (2–59 scripts and 15–228
measurement artifacts each), so the run-level protection buys nothing *today* and is belt-and-braces
— it stops a baseline's tier depending on incidental script mentions a later cleanup can remove.
The file-level keep-list is different: tier 1 applies the STANDING rule, which keeps first + last +
every 10th checkpoint + the `latest.txt` pin, and `untaught_meter_opponent` is
`snapshots/snapshot_000024000000.zip` — a POOL file that no checkpoint rule covers and that the
snapshots rule (§5) keeps only while some fork or committed script happens to name the run.

The registry is also not free-riding on the committed-file scan: that scan classifies an origin as a
SCRIPT (by extension) or a MEASUREMENT ARTIFACT (by the `measurements/` prefix), and
`designs/baselines.json` is neither.

**A broken registry degrades to NO protection rather than a crash** — a dry run must not be what an
unreadable registry takes down, and `python -m main.baselines check` is what reports it. That
degradation is safe only in the wrong direction (it makes a plan *more* aggressive), so the count is
reported rather than silent. Gates: `tiered_test.py` → *the BASELINE REGISTRY* (5
tests, including the refusal and the tier-4 keep-list entry).

---

## 4. Tier 4 — the aggressive keep-list

**The keep-list IS the policy**; everything not on it is deleted. Per run:

**KEEP**
- `metadata.json`, `model_config.json`, `latest.txt`, `eval_results.jsonl`;
- every other run-root file that is not a `.zip` and not a `.log` (`command.txt`,
  `team_winrates*.json`, `capacity_battery.json`, …) — kilobytes of bookkeeping;
- **every checkpoint `.json` SIDECAR**, at either layout — the per-checkpoint record (step count,
  git hash, `pin_history`, the eval at that step) is what makes the era's training record readable
  after its weights are gone. **Tier 4 deletes the WEIGHTS, not the LOG of them**;
- `tb/`, `tb_imgs/`, `snapshot_ladder/`, `elo/` — the era's training record, never thinned
  (all `tb/` in the whole archive is 0.27 GB);
- **ONE model file: whatever `resolve_model_ref` picks**, plus `latest.txt`'s target if that is a
  different file, plus any file another run's model graph resolved to.

**DELETE** — every other checkpoint (`checkpoints/` and the legacy run root alike), `best_model/`,
`snapshots/`, `eval_traces/`, `crashes/`, `stalls/`, `launcher_child.log`, and every other
subdirectory (`.eval_runs/`, `teacher_persist/`).

**The one kept model goes through the ONE choke point.** `resolve_model_ref` is CALLED, never
re-derived, so the surviving file is by construction the file a bare `--distill-teacher <run>` /
`--stable-opponents <run>` would load today (`gen3_last_snapshot_resolution_v1`: `latest.txt` →
highest-step checkpoint → `final_model*.zip` → `best_model/` LAST). The **rung** it fired on is
recorded per run in the report, because a bare run dir has meant different files at different
times. Measured on this archive: 34 tier-4 runs resolve on `latest_txt`, 1 on `highest_checkpoint`.

**A tier-4 run whose final model does not resolve gets NO plan.** One did — `warmstart_generic_0715`
(43 MB, a bare `warmstart_generic.zip` with no run layout) — and it is listed as REFUSED rather
than emptied on a guess.

### What tier 4 costs, stated plainly

**A tier-4 run becomes un-probeable except at its final checkpoint.** That costs less than it
sounds. Root `CLAUDE.md` records that on 2026-08-13 **79 of 79 archived runs could not be re-loaded**
at the then-current architecture, and the drift has only grown (the v96 signature bump added to
it) — so every model-loading prober view (`analyze` / `lookahead` / `better-line` /
`replay-counterfactual` / `probe`) already returns an `ArchDriftError` on these runs. What survives
tier 4 is exactly what still works on them: `tb/`, the ELO ladder, `eval_results.jsonl`, the
checkpoint sidecars, and every model-free prober view (`scan`, `triage`, `turns`, `falsify`,
`calibration`).

---

## 5. The snapshots rule (tiers 1–4; tier 0 is exempt)

A self-play pool is **kept only** when:

- **some run forks this run** — a fork auto-seeds its parent's pool, so the zips *and*
  `summary.json` / `win_rate_vs_bots.txt` / `model_config.json` are load-bearing (the zips alone
  read `self_play_fraction=0%`); a kept pool missing any of that metadata is FLAGGED in the report;
  **or**
- **a committed script names the run** (the conservative reading of "referenced as a
  `--stable-opponents` / `--exploiter` / pool source by a committed script").

A pool a record NAMES (the named-checkpoint protection, §0) is kept as well, at tier 4 too.
Otherwise `snapshots/` goes **whole**. Every run's decision, with its one-sentence reason, is in the
report's *Every pool decision, per run* table. For ONE run, `--thin-run <run> --drop-snapshots` (§0) applies
the same rule.

Measured: **26 pools KEPT (12.96 GB) · 50 FREED (19.09 GB)**; 35 runs have no pool; 107 are tier 0
and exempt.

**Thinning a KEPT pool is PROPOSED, never planned.** Every 4th snapshot + the newest would free a
further **8.70 GB**. It is reported so that number is a decision the owner can take rather than a
discovery someone makes later; no kept pool loses a byte under this policy.

---

## 6. The five review runs — verdicts

The 2026-09-06 standing dry run flagged five CLOSED runs the ledger names *outside* its tail window.
Each was read against `ledger.md` and the committed tree. Three are HELD, two are RELEASED.

**A HOLD suppresses the plan entirely** — it is not a softer tier. The reason a run is held is that
we are not certain which of its files its banked claim rests on, and grooming "only" its
`eval_traces` while that is unresolved is the same bet with a smaller stake. **A hold is released by
BANKING the artifact, not by re-reading the ledger.** The holds live in
`tiers.REVIEW_HOLDS`, each with its finding, so "we looked at it" is a fact in the
code rather than a claim in a report.

| run | tier | verdict | why |
|---|---:|---|---|
| `ai_v9_48_G1_action_0826` | 1 | **HELD** | The program's **first POSITIVE distill arm** (pooled +0.0398 [+0.016,+0.064] z=+3.29; G2−fdB +0.0762 z=+6.01, `ledger.md:4943`ff). **No committed artifact carries the per-arm numbers** — `fold_capacity_telemetry.md` has fdA/fdB/fdC/fdE rows and no G1/G2 row, and no `ai_v9_48_*_endofrun.json` exists. The claim rests on this run's `eval_results.jsonl` + `eval_traces`. *Bank an endofrun artifact and the hold can be released.* |
| `ai_v9_26_baitent_probe_0823` | 1 | **HELD (partial)** | The capacity baseline IS banked (`capacity_battery.md:153`ff), but the P2 bait-entropy per-leg result (boost_eff 3.0, flagged 5.9%, B1 0.056→0.229, leg-vs-leg z=−2.55, `ledger.md:3722`) is in no committed artifact, and the Baton-Pass GIGO reproducer decodes `loss_s0_003_states.npz` from this run's traces (`ledger.md:3595`). `ladder_readiness.md:269` also loads its `legB_final_model.zip`. |
| `ai_v9_45_fdF_p1_0826` | 1 | **HELD** | Not a data dependency — the numbers ARE banked (`designs/ai_v10/design_advantage_gated_distillation.md:459-467` carries the entropy 0.892→1.354 dissolution and the subtraction rule). Held because the ledger records an explicit **owner decision to preserve it as the entropy-dissolution SPECIMEN** (`ledger.md:4937`). |
| `ai_v5_11_tail2_53m_0611` | 4 | **RELEASED** | Its only ledger claim (`value_share` ~0.6, ELO ahead of `ai_v5_10`, `ledger.md:85`) lives in `tb/` and the checkpoint sidecars — **and tier 4 keeps both**, so the claim survives its own tier. The two downstream findings are already banked in `levers/attack_type_mismatch.md:15-31` and `designs/ai_v6/design_differentiable_damage_op.md:39-48`. Frees 2.97 GB. |
| `ai_v5_12_bias_05_N_0612` | 4 | **RELEASED** | `ledger.md:87` asserts **no number at all** ("LIVE (bias-redesign)"), and its one measured contribution is banked at `levers/attack_type_mismatch.md:33-34` (immune-pick V≥0 Δ=+0.0158, z=6.8). The cleanest release of the five. Frees 1.32 GB. |

The tiered run surfaces **10 further** runs in the same review bracket (a plan, plus a ledger
mention outside the tail). They are listed in the report and are the read-before-apply list.

---

## 7. The census, and the exact commands

Measured 2026-09-06 over 218 runs / **257.4 GB** (242.8 GB physically under `models/`, 14.6 GB in
8 symlinked launcher-worktree run dirs held out by default):

| tier | runs | GB now | GB freed |
|---:|---|---:|---:|---:|
| 0 · LIVE | 100 | 112.33 | 0.00 |
| 1 · REFERENCED | 69 | 97.58 | 45.59 |
| 2 · v9+ CLOSED | 1 | 2.04 | 1.63 |
| 3 · v8 CLOSED | 12 | 11.97 | 8.65 |
| **4 · PRE-v8** | **36** | **33.50** | **32.01** |
| **total** | **218** | **257.43** | **87.88 (34.1%)** |

Also: 2,685 planned entries · 3 runs vetoed because a committed file names an exact planned path
(`ai_v8_14_distill3_0725`, `ai_v9_31_tock1_k4_0824`, `ai_v9_44_tock2_v8shape_0825`) · 1 tier-4
refusal · 10 runs in the review bracket · **377 legacy root-level checkpoint zips** reached that the
standing policy structurally cannot see.

**Read `designs/research_state/measurements/archive_grooming_tiered_2026-09-06.md` before applying**
— in particular its *REVIEW BEFORE APPLYING* section.

```bash
# DRY RUN (what was done here — writes only the two report files)
cd /home/goodlad/dev/gen3ai && \
export PYTHONPATH=$PYTHONPATH:src && \
/home/goodlad/miniconda3/envs/gen3ai_stable/bin/python3 \
  -m main.ops.archive_grooming.dryrun --policy tiered

# APPLY the tiered policy — 87.9 GB
cd /home/goodlad/dev/gen3ai && \
export PYTHONPATH=$PYTHONPATH:src && \
/home/goodlad/miniconda3/envs/gen3ai_stable/bin/python3 \
  -m main.ops.archive_grooming.dryrun --policy tiered --apply

# APPLY the gentler STANDING policy instead — 18.8 GB, checkpoints/ + eval_traces/ only
cd /home/goodlad/dev/gen3ai && \
export PYTHONPATH=$PYTHONPATH:src && \
/home/goodlad/miniconda3/envs/gen3ai_stable/bin/python3 \
  -m main.ops.archive_grooming.dryrun --apply
```

**Run it from the MAIN checkout** — `models/` exists only there. The default `--out-prefix` is
named after the policy, so a tiered pass can never clobber the standing report or the other way
round. `--follow-symlinked-runs` opts the 8 worktree-symlinked runs in, after confirming their
targets are still the ones you mean.

---

## 8. What is guarded, and how

- **`_assert_safe`** (tiers 1–3) — every planned path is inside `checkpoints/` or `eval_traces/`,
  on the REALPATH of both sides, and never a protected subdir or run-root file.
- **`assert_safe_tiered`** (tier 4, and the pool deletions) — tier 4 deliberately reaches outside
  those two directories, so the guarantee is restated positively instead: nothing escapes the run
  dir, and nothing the keep-list names (or lives under a kept path) is in the deletion set.
- Both are re-checked **at execution time**, under the rules of the tier that produced the plan,
  never a weaker set.
- **The named-path VETO is shared by both policies** — a committed file or the ledger naming an
  exact path a plan would delete drops that run from the deletion set entirely. A file the named-checkpoint
  protection kept still counts for the veto, so the protection never narrows it.
- **The named-checkpoint protection** (§0) keeps every named checkpoint at every tier (tier 4 too), and a named
  pool. `apply_plan` refuses a census built without the scan, and refuses any deletion that is, or holds, a named
  file.
- **Symlinked run dirs are held out by default** in both policies; a deletion "in `models/`" would
  otherwise land physically under `.claude/worktrees/`.
- **Tests** (all in `src/main/ops/archive_grooming/`, so the routine gate runs them): `dryrun_test.py` (the standing policy) and
  `tiered_test.py`, plus `thin_run_test.py` for `--thin-run` (§0) — synthetic trees under `tmp_path`, which is also the only
  place `--apply` is ever exercised. Run them with:

```bash
python -m pytest src/main/ops/archive_grooming -q
```

---

## 9. Standing conventions this replaces

The 2026-08-09 convention (first + last + every 10th checkpoint, `prober.groom 3/1` on traces,
never thin `tb/`) is not retired — it **is** the standing policy, and it is the body of tiers 1–3.
What this document adds is the grading, the snapshots rule, and the pre-v8 keep-list. Disk is still
not the constraint (a ~1 TB volume with hundreds of GB free); this is housekeeping under an explicit
owner instruction, not need — say so before proposing any further deletions.

## The eval ledger is never deleted (owner, 2026-10-05)

`<archive>/_ledger/` (`design_evaluation.md` §0b) is EXEMPT from every tier: it is the append-only evidence base that later questions are answered from without new runs. If it ever becomes HUGE, the response is COMPRESSION (e.g. gzip the closed shards, or compact superseded rows into a digest-verified archive file), never deletion (owner: "shouldn't be deleted unless it is huge, and then we can have a more compressed approach"). At about 2.4 MB compressed per 10M training steps (the design's estimate), that is far off. The `.ledger_index/` SQLite cache is the one derived part: it is rebuildable from the streams and may be deleted freely.
