# The FLAG CENSUS — every surviving trainer / launcher flag names a LIVE user (deletion pass P11)

**The rule (owner-accepted, `TECH_DEBT_BACKLOG.md` §1):** a flag survives only if it names a LIVE user — a production default or `--arch production` / `recipe.*` row, a documented SOP / runbook operator knob, a registered experiment (`EXPERIMENT_BACKLOG.md`, `designs/endstate/*`), a meter, the launcher, a recorded-field reader, or a test seam a production check depends on. Everything else is deleted along with its code, its checks and its tests, and recorded in [`designs/deleted_flags.md`](../deleted_flags.md). `src/main/flag_census_test.py` fails when a parser flag has no row here (or a row names no parser flag), so a NEW flag arrives with its live user or not at all.

**Verdicts.** `KEEP` — has a live user (named). `DELETE` — no live user: deleted by this pass (a row stays here only while its batch is unshipped). `ONE-VALUED` — can only take its default after the Python core's deletion (U3) and the winprob critic: the flag is a constant with a recorded-field story; see §3. `NEEDS-OWNER` — ambiguous, or deleting it reaches shared kernels / Rust / recorded fields; one line of evidence, the owner decides.

**Evidence columns.** `typed` = recorded argvs (`models/*/metadata.json` `original_command`, else `launcher_command`; 275 runs, measured 2026-10-03) that type the flag, over ALL runs / the LAST 40 by `saved_at`. A recent run that types every flag copies a whole argv, so a high recent count of a default-valued flag is not a use.

**Generated from the parsers** (`build_parser()` + the launcher's `build_launcher_parser()`), so no flag is missed; the verdict table below is hand-judged. Counts exclude the generated `--no-<flag>` negations (`BoolFlag`) and the `--help` action.

## 0. Counts

| | trainer flags | launcher flags | total |
|---|---|---|---|
| STARTING (main `87d3a623`) | 202 | 9 | 211 |
| DELETED by P11 (the whole census: B1-B5, P11b, P11c, P11d) | 37 | 0 | 37 |
| NOW (**CENSUS CLOSED**, P11d; +1 trainer flag, `--allow-desktop-gpu`, T23 2026-10-05; +1, `--policy-readout`, audit F2 2026-10-06; +1, `--move-resolution`, audit F11 2026-10-06; −1, `--belief-tokens`, DELETED at the X5 version break 2026-10-07, `designs/deleted_flags.md`; −1, `--beta-setvalued-coef`, DELETED at the X5 version break's part 2 2026-10-07 — it scaled the deleted blob β's set-valued credit, `designs/deleted_flags.md`; +1, `--obs-facts`, the X5 version break's part 3 2026-10-07; +1, `--allow-low-disk`, the disk guard 2026-10-09; +1, `--t2-lead-trainee`, T25 perf lever 4 2026-10-10; −8, the op levers `--speed-physics` / `--op-reduction` / `--switch-hazard-cost` / `--eot-residual` / `--status-facts` / `--ko-ramp` / `--g-ledger` / `--effective-stats`, DELETED by the legacy deletion's U1 2026-10-15; RE-MEASURED from the parsers that day, which also counts the flags added since without a line here; −10, `--move-resolution` / `--move-resolution-facts` / `--value-threat-inject` and the seven per-action block flags, DELETED by the legacy deletion's U3 2026-10-15; +1, `--canary-shift-max`, T37 2026-10-15; +2, `--team-mix` / `--team-mix-sides`, B-D2 2026-10-19; +1, `--t2-grouped-opponents`, X45 2026-10-19; +1, `--overlap-collect`, X14 2026-10-19; +1, `--tau-solve`, FP32_ALT 2026-10-20; +2, `--magnet-kl-coef` / `--magnet-refresh-steps`, CE-3d / T56 2026-11-10; +1, `--edge-bias-assembly`, T42 2026-12-24; +1, `--adv-filter-fraction`, X78 2026-12-24; +1, `--magnet-anneal-steps`, GROW-1's hand-over 2026-12-24; +5, `--online-teacher` and its four knobs, GROW-1's distillation 2026-12-24) | 188 | 9 | 197 |
| verdicts NOW | KEEP 188 · DELETE 0 · ONE-VALUED 0 · NEEDS-OWNER 0 | KEEP 9 | |
| ENDING of this run (the P11 hand-off is the end of `deletion_pass_manifest.md`) | same as NOW | | |

## 1. The deletions this pass makes

**Shipped** (each also has a row in [`deleted_flags.md`](../deleted_flags.md); batches B1-B5, commits in the manifest's P11 row):

* `--eval-concurrency` (B1) — no reader since P6 deleted `final_eval`; an exact prefix of `--eval-concurrency-per-worker`, so its deletion needed `allow_abbrev=False`
* `--self-play-use-cpu` (B2) — read nothing on the Rust core (two startup `emit()` lines and an unused local)
* `--predict-unrevealed-mon-moves` (B2) — a clarity alias of `--opp-belief-moves-weight 0` + `--move-belief-mode revealed`
* `--snapshot-dir` (B2) — an unused override of the pool directory; no doc, no run typed it
* `--allow-nonsample-trainee` (B2) — a research override for the closed FiLM capacity studies; the vetted-sample gate is now unconditional
* `--warmstart-consensus` (B3) — consensus DISTILLATION of teacher exploiters into an init (`warmstart.py`); exploiters are opponents never teachers (L3); 0 of 275 recorded runs typed it
* `--warmstart-battles` (B3) — the warm start's battle count
* `--warmstart-bc-steps` (B3) — the warm start's BC steps
* `--showdown-port` (B4) — `--use-bridge rust` is the only transport: no server, the `server_config` was only stored; the launcher's default injection went with it
* `--eval-workers` (B4) — the Python eval-worker pool size; read only on the `env_core != "rust"` eval branch no production run reaches
* `--eval-device` (B4) — the same Python eval worker pool
* `--eval-concurrency-per-worker` (B4) — the same Python eval worker pool
* `--env-core` (P11b (a)) — the Rust env core is the only core (the Python one was deleted in U3); the flag was one-valued. The recorded `env_core` stamp and the D4 shaped-checkpoint refusal stay, keyed on the record
* `--use-bridge` (P11b (a)) — the trainer's transport is the in-process Rust core and nothing else; no reader but `production_args.py`
* `--critic` (P11b (b)) — the win-prob critic is the only trainable critic (shaped served the deleted Python core); a constant of the namespace now (`parser/objective.py`). `--win-prob-mode` is NOT deleted: it is not one-valued (see section 2)
* `--gamma` (P11b (c)) — the discount is 1.0 and nothing else trains the win-prob critic exactly; a constant of the namespace now. NOT a research lever: no registered experiment varies it (no `recipe.fork` / EXPERIMENT_BACKLOG row, `winprob_critic_needs_unit_gamma` refused every other value)
* `--victory-value` (P11b (c)) — the win indicator magnitude, 1.0 only; a namespace constant now
* `--draw-penalty` (P11b (c)) — the win indicator pays 0.0 on a tie and a timeout; a namespace constant now
* `--terminal-indicator` (P11b (c)) — the terminal is the win indicator, ON only; a namespace constant now (its generated `--no-terminal-indicator` negation went with it)
* `--exploiter-temp-start` (P11c batch 1) — the exploiter temperature curriculum: 23 recorded runs, none of the last 40; no backlog / era / end-state row names it (X29's pool-temperature anneal is a different mechanism)
* `--exploiter-temp-end` (P11c batch 1) — the exploiter temperature curriculum
* `--exploiter-temp-anneal-frac` (P11c batch 1) — the exploiter temperature curriculum
* `--exploiter-temp-mode` (P11c batch 1) — the exploiter temperature curriculum
* `--exploiter-temp-ratchet-wr` (P11c batch 1) — the exploiter temperature curriculum
* `--exploiter-temp-ratchet-factor` (P11c batch 1) — the exploiter temperature curriculum
* `--exploiter-temp-ratchet-games` (P11c batch 1) — the exploiter temperature curriculum
* `--rollout-target-band` (P11c batch 1) — an adaptive-target hook with no controller (`set_target` had no caller outside its test); 0 recorded runs; X28 is an epoch controller
* `--rollout-trigger` (P11c batch 1) — the window trigger was the python-parity schedule: only tests selected it and its oracle (the Python core's collect) is deleted; the complete-game trigger is a constant
* `--opponent-sampling` (P11c batch 1) — `generator` was the Python core's RLPlayer stream (deleted, T27 P6); production and the fork arm are `keyed` only; 0 recorded runs
* `--version-pinning` (P11c batch 1) — the first staleness remedy, OFF by owner decision 2026-09-29; no backlog row revisits it; 0 recorded runs
* `--pair-value-route` (P11c batch 2) — `ARCHITECTURE.md`'s 'available but OFF' structural critic route, 0 recorded runs, its C4 re-entry gate never met; no live row names it (config v135, STRUCTURAL row in `retired_levers`)
* `--td-aux-coef` (P11c batch 2) — ladder arm `ai_v12_13_ladder_tdaux` NOT DETECTED at matched 10M; 9 older recorded runs; OFF in `production_config.json`; no live row names it (config v135, training-only row)
* `--win-prob-strata-weight` (P11c batch 2) — ladder arm 7 NOT DETECTED and its replicate did not confirm it; 2 recorded runs; no workflow, backlog row, era step or end-state doc uses it (the runbook only documents it and the fork arm refused it) (config v135, training-only row; R1's declared-lever machinery went with it)

* `--bait-bot-share` (P11d) — BaitBot was reachable ONLY through this flag (no eval roster, anchor or sentinel names it: `bot_inventory.py` listed it at the one site `train_bait`); 3 older recorded runs, none of the last 40; the bait hunt is CLOSED. The Python class, the Rust bot (`Kind::BaitBot`, `Stream::Bait`, `logic::baitbot`), the `p_bait` route key, the third RNG stream, the inventory row and BaitBot's five banked corpus episodes went with it
* `--bait-bot-p` (P11d) — BaitBot's pivot probability; deleted with `--bait-bot-share`
* `--progress-decision-tense` (P11d) — the no-progress clock's F1 variant: OFF everywhere, 0 recorded runs, no live row; read by the Rust env declaration, so the deletion crossed into `rust_sim` / `rust_env` (`ClockConfig`, the `core_obs` key, `SearchSpec.clock`, the env spec keys, `DeltaProjection.decision_was_forced_switch`). The recorded `progress_decision_tense` field stays (value-checked; a recorded `True` is refused on a resume)
* `--progress-switch-freeze` (P11d) — the clock's F2b variant; same story, same sites, same recorded-field rule

**Deleted after the census closed, by the legacy + judgment deletion** ([`legacy_deletion_manifest_2026-10-12.md`](legacy_deletion_manifest_2026-10-12.md); each also has a row in [`deleted_flags.md`](../deleted_flags.md)):

* U1 (lane OP, config v156, 2026-10-15): `--speed-physics`, `--op-reduction`, `--switch-hazard-cost`, `--eot-residual`, `--status-facts`, `--ko-ramp`, `--g-ledger`, `--effective-stats` — each an end-state lever whose OFF value was legacy or a judgment; the adopted behaviour is built whenever the damage op is (D-LD2), and a checkpoint that built the op with an OFF value runs PINNED at `pre-legacy-deletion`
* U3 (lanes MR + VTI, config v157, 2026-10-15): `--move-resolution` (now DERIVED from its prerequisites), `--move-resolution-facts` (always `full` inside the family), `--value-threat-inject` (the critic's token-content threat projection, deleted), and the seven per-action blocks move resolution superseded — `--intent-move-cell`, `--intent-threshold`, `--intent-conditional`, `--pair-outcome-cell`, `--pair-outcome-switch`, `--switch-branch-cell`, `--conditional-threat-cell`; a checkpoint that recorded a non-adopted value beside move resolution's prerequisites runs PINNED at `pre-legacy-deletion`

**Planned, not yet shipped:** (none — the census is CLOSED: the DELETE column, the ONE-VALUED sweep and every NEEDS-OWNER row are done; a flag that arrives later arrives with a row naming its live user, `flag_census_test.py`)

## 2. NEEDS-OWNER

(none left — the owner decided all twenty on 2026-10-03 (the rule: keep a flag only if something LIVE names it): P11c batch 1 deleted eleven and batch 2 three (`--win-prob-strata-weight`, `--td-aux-coef`, `--pair-value-route`, with their recorded-field rows) and KEPT `--grad-checkpointing` and `--win-prob-mode` with their evidence in §4; P11d deleted the last four, the Rust crossings: `--bait-bot-share`, `--bait-bot-p`, `--progress-decision-tense`, `--progress-switch-freeze`. 11 + 3 + 2 + 4 = 20.)

## 3. ONE-VALUED

(none left — P11b deleted all eight the P11 hand-off listed, bar `--win-prob-mode`, which turned out NOT to be one-valued and is in §2: batch (a) `--env-core`, `--use-bridge`; batch (b) `--critic`; batch (c) `--gamma`, `--victory-value`, `--draw-penalty`, `--terminal-indicator`. A deleted flag's row leaves the census for `designs/deleted_flags.md`.)

## 4. The table — every flag, in `--help` order


### operational

| flag | default | typed (all / last 40) | live user | verdict |
|---|---|---|---|---|
| `--model` | — | 190 / 33 | the resume / fork entry point of every launch (launcher, `training_runbook.md`, `TRAINING_RUN_SOP.md`) | **KEEP** |
| `--run-dir` | — | 16 / 0 | the launcher passes it on every restart (`src/main/launcher/child.py`); a same-run restart needs it | **KEEP** |
| `--run-name` | — | 248 / 40 | names a fresh run's directory (runbook; 248 of 257 recorded argvs) | **KEEP** |
| `--steps` | 100000 | 273 / 40 | the run length, typed on every launch | **KEEP** |
| `--debug` | false | 5 / 1 | the 10k-step smoke of the root `CLAUDE.md` | **KEEP** |
| `--debug-eval` | false | 0 / 0 | the root `CLAUDE.md` smoke names it as the way to exercise the eval path; read by `callbacks._run_eval` | **KEEP** |
| `--n-envs` | 32 | 268 / 39 | `recipe.sizing.n_envs` (256) in `--arch production` | **KEEP** |
| `--device` | auto | 272 / 39 | every launch (`--device cuda`) | **KEEP** |
| `--tb-inherit` | true | 0 / 0 | a fork copies its parent's scalar TB events (`tb_inherit.py`, `main.tb_inherit`, the runbook's fork notes); `--no-tb-inherit` is the documented fleet opt-out | **KEEP** |
| `--seed` | 42 | 172 / 39 | every launch (`recipe`-adjacent reproducibility; the Rust core's `segment_seed`) | **KEEP** |
| `--log-level` | periodic | 192 / 39 | root `CLAUDE.md` / launcher (`--log-level periodic`) | **KEEP** |
| `--arch` | — | 6 / 6 | THE production surface (root `CLAUDE.md`, `checkargs`) | **KEEP** |
| `--allow-nonproduction-arch` | false | 0 / 0 | the consent for a deliberate ablation (`arch_surface`, `training_runbook.md`) | **KEEP** |
| `--allow-nonproduction-recipe` | false | 0 / 0 | the consent for an untyped non-production recipe knob (`recipe_surface`, `training_runbook.md`) | **KEEP** |
| `--allow-desktop-gpu` | false | 0 / 0 | the consent for a CUDA run while a display process holds the GPU (T23, `utils/desktop_gpu.py`; `TRAINING_RUN_SOP.md` §1; dev / short runs) | **KEEP** |
| `--allow-low-disk` | false | 0 / 0 | the consent for a run whose REQUIRED disk space exceeds the free space (`utils/disk_guard.py`, 2026-10-09; `TRAINING_RUN_SOP.md` §1 0c; dev / short runs) | **KEEP** |

### hyperparameters

| flag | default | typed (all / last 40) | live user | verdict |
|---|---|---|---|---|
| `--batch-size` | 4096 | 263 / 34 | `--arch production`: `recipe.fresh.batch_size` = `2048` | **KEEP** |
| `--grad-accum-steps` | 1 | 249 / 34 | `--arch production`: `recipe.fresh.grad_accum_steps` = `32` | **KEEP** |
| `--adaptive-batch` | off | 0 / 0 | registered experiment X7 (`EXPERIMENT_BACKLOG.md`: `--adaptive-batch policy`); the controller is built and tested | **KEEP** |
| `--adaptive-batch-target` | 1.0 | 0 / 0 | a knob of the `--adaptive-batch` controller (X7) | **KEEP** |
| `--adaptive-batch-band` | 2.0 | 0 / 0 | a knob of the `--adaptive-batch` controller (X7) | **KEEP** |
| `--adaptive-batch-min-accum` | 1 | 0 / 0 | a knob of the `--adaptive-batch` controller (X7) | **KEEP** |
| `--adaptive-batch-max-accum` | 32 | 0 / 0 | a knob of the `--adaptive-batch` controller (X7) | **KEEP** |
| `--adaptive-batch-every` | 4 | 0 / 0 | a knob of the `--adaptive-batch` controller (X7) | **KEEP** |
| `--checkpoint-every-steps` | — | 121 / 24 | the checkpoint cadence, an operator knob (`training_runbook.md`; typed by 121 recorded runs) | **KEEP** |
| `--n-epochs` | 5 | 265 / 35 | `--arch production`: `recipe.fresh,recipe.fork.n_epochs` = `10` | **KEEP** |
| `--adv-filter-fraction` | 1.0 | 0 / 0 | `--arch production`: `recipe.fresh.adv_filter_fraction` = `1.0` (OFF); `gen3_adv_filter_v1`, `designs/training/ppo_step.md` "The advantage filter": train each update on the top fraction of rows by absolute advantage. Adopted or deleted on its learning read, **X78**, which did NOT adopt it (ledger 2026-12-26: `NOT-SEPARATED`, `LEARNS-LESS-PER-GAME`; "a throughput lever that does not show a lead buys nothing"). **Deletion is due**, in its own unit: the flag, its `recipe.fresh` row, code, checks, tests, and a row in `designs/deleted_flags.md`; until then the flag still parses | **DELETE** |
| `--lr` | 0.0003 | 264 / 34 | `--arch production`: `recipe.fresh.lr` = `0.0003` | **KEEP** |
| `--fork-lr` | — | 46 / 30 | `--arch production`: `recipe.fork.fork_lr` = `5.6e-05` | **KEEP** |
| `--grow` | — | 0 / 0 | B-GROW (`main.train.grow_fork`, `agents.model.growth`; `designs/model/versioning.md` "Declared growth at a fork"): a FORK's declared, function-preserving growth (`--grow trunk_layers=4`, `--grow trunk_ffn_by_kind=on`, `--grow trunk_ffn_dim=1024`) — X47 / X47b / X48 in `design_bot_ideas_screen.md`, N4 in `design_n4_capacity_screen.md` | **KEEP** |
| `--fork-lr-freeze` | false | 46 / 30 | `--arch production`: `recipe.fork.fork_lr_freeze` = `true` | **KEEP** |
| `--allow-inherited-fork-lr` | false | 0 / 0 | the documented escape of the fork-LR guard (`training_runbook.md`, root `CLAUDE.md` `--fork-lr` hazard) | **KEEP** |
| `--min-lr` | 1e-05 | 260 / 34 | `--arch production`: `recipe.fresh.min_lr` = `1e-05` | **KEEP** |
| `--max-lr` | — | 76 / 0 | `--arch production`: `recipe.fresh.max_lr` = `null` (the production value is OFF / zero: an arch toggle held for ablations, see FINDINGS) | **KEEP** |
| `--anneal-lr-start-steps` | — | 50 / 0 | `--arch production`: `recipe.fresh.anneal_lr_start_steps` = `null` (the production value is OFF / zero: an arch toggle held for ablations, see FINDINGS) | **KEEP** |
| `--anneal-min-lr` | — | 50 / 0 | the cosine floor REQUIRED by `--anneal-lr-start-steps` (a `recipe.fresh` row, null = off; `TwoPhaseLRCallback`) | **KEEP** |
| `--ent-coef` | 0.02 | 264 / 34 | `--arch production`: `recipe.fresh.ent_coef` = `0.05` | **KEEP** |
| `--policy-gae-lambda` | — | 7 / 7 | `--arch production`: `recipe.fresh.policy_gae_lambda` = `0.8` | **KEEP** |
| `--magnet-kl-coef` | — | 0 / 0 | registered experiment CE-3d (`EXPERIMENT_BACKLOG.md` X35-A4, T56: `--magnet-kl-coef 0.05`): the trailing magnet's reverse-KL coefficient, OFF (0.0) by default (`designs/training/magnet_kl.md`, config v170) | **KEEP** |
| `--magnet-refresh-steps` | — | 0 / 0 | the magnet's refresh cadence in env steps (2,000,000 unset), a knob of `--magnet-kl-coef` (CE-3d) | **KEEP** |
| `--magnet-anneal-steps` | 0 | 0 / 0 | a registered build, **GROW-1** (`designs/research_state/reviews/scale_and_architecture_2026-12-24.md` §3.5 stage B; `gen3_magnet_anneal_v1`, `designs/training/magnet_kl.md` §10): the magnet as a static anchor whose weight falls linearly to 0 over N env steps, the hand-over from a distilled checkpoint to PPO; OFF (0) by default | **KEEP** |
| `--online-teacher` | — | 0 / 0 | a registered build, **GROW-1** (`designs/research_state/reviews/scale_and_architecture_2026-12-24.md` §3.5 stage A; `gen3_online_teacher_v1`, `designs/training/online_teacher.md`): the frozen teacher's checkpoint a fresh student is distilled from on its own games; OFF (unset) by default | **KEEP** |
| `--online-teacher-sha256` | — | 0 / 0 | the teacher file's sha256, required with `--online-teacher` and re-checked at every start (GROW-1) | **KEEP** |
| `--online-teacher-policy-coef` | — | 0 / 0 | weight of KL(teacher ‖ student) (1.0 unset), a knob of `--online-teacher` (GROW-1) | **KEEP** |
| `--online-teacher-value-coef` | — | 0 / 0 | weight of the value term against the teacher's win probability (the run's `--vf-coef` unset), a knob of `--online-teacher` (GROW-1) | **KEEP** |
| `--online-teacher-obs-gap` | — | 0 / 0 | the consent to a teacher trained under older observation semantics (`refuse` unset), a knob of `--online-teacher` (GROW-1: the nominated finals record config v161) | **KEEP** |
| `--diagnostics-every` | — | 0 / 0 | the documented telemetry cadence (`designs/training/`, `training_runbook.md`) | **KEEP** |
| `--trunk-precision` | — | — | `--arch production`: `recipe.fresh.trunk_precision` = `bf16` (ADOPTED 2026-10-14, the bf16 strength A/B PASSED; `designs/endstate/design_learner_recipe.md` §3.22); `--trunk-precision fp32` is the explicit opt-out; a fork inherits its parent's recorded value (`designs/training/compile_flags.md` "T25 perf levers on R1") | **KEEP** |
| `--tau-solve` | — | — | the production default: `fp32_alt`, X5's τ solved by the split residual in fp32 (`gen3_tau_fp32_alt_v1`, config v160, `design_x5_belief_tokens.md` §3.2), recorded + inherited; `fp64` keeps T62's float64 solve selectable for a run that records it (`designs/model/versioning.md` "The τ SOLVE recorded") | **KEEP** |
| `--device-batch` | — | 0 / 0 | the GPU-memory design's batch-delivery mode (`resident` / `staged` / `host`; `designs/endstate/`) | **KEEP** |
| `--edge-bias-assembly` | — | 0 / 0 | a registered build, **T42** (`designs/ops/TASK_BACKLOG.md` CE-2; `gen3_edge_bias_assembly_v1`, `designs/training/compile_flags.md` "Edge-bias block assembly"): default `slices`; `blocks` is bit-identical in eager mode and removes the slice writes' full-size backward copies. Kept on its GPU cell (2026-12-25: the update −12.6 %, the R1 gate PASS); the next fresh run types it | **KEEP** |
| `--vf-coef` | 0.5 | 262 / 34 | `--arch production`: `production_config.json` `vf_coef` = `0.5`; `--arch production`: `recipe.fresh.vf_coef` = `0.5` | **KEEP** |

### reward

| flag | default | typed (all / last 40) | live user | verdict |
|---|---|---|---|---|

### clean_world

| flag | default | typed (all / last 40) | live user | verdict |
|---|---|---|---|---|
| `--value-sidecar` | auto | 0 / 0 | the training-side value sidecar (`main.ops.value_sidecar_read`, `training_runbook.md`); `auto` = on under winprob | **KEEP** |
| `--value-sidecar-fraction` | 0.015625 | 1 / 0 | the sidecar's sampling share (`training_runbook.md`) | **KEEP** |
| `--value-sidecar-seed` | 0 | 0 / 0 | the sidecar's sampler seed (`training_runbook.md`) | **KEEP** |
| `--clip-range` | 0.15 | 261 / 34 | `--arch production`: `recipe.fresh.clip_range` = `0.15` | **KEEP** |
| `--clip-range-vf` | 0.5 | 263 / 34 | `--arch production`: `recipe.fresh.clip_range_vf` = `null` (the production value is OFF / zero: an arch toggle held for ablations, see FINDINGS) | **KEEP** |
| `--opp-belief-cls-k` | — | 186 / 34 | `--arch production`: `production_config.json` `opp_belief_cls_k` = `6` | **KEEP** |
| `--opp-belief-aux-coef` | — | 254 / 34 | `--arch production`: `production_config.json` `opp_belief_aux_coef` = `0.05`; `--arch production`: `recipe.fresh.opp_belief_aux_coef` = `0.05` | **KEEP** |
| `--opp-belief-moves-weight` | 1.0 | 191 / 34 | the moves-BCE vs species-CE weight inside the belief aux term (read by `train_setup`; default 1.0 is the production value) | **KEEP** |
| `--move-belief-mode` | — | 186 / 34 | `--arch production`: `production_config.json` `move_belief_mode` = `"both"` | **KEEP** |
| `--move-belief-coef` | — | 251 / 34 | `--arch production`: `production_config.json` `move_belief_coef` = `0.05`; `--arch production`: `recipe.fresh.move_belief_coef` = `0.05` | **KEEP** |
| `--damage-op` | — | 184 / 34 | `--arch production`: `production_config.json` `damage_op` = `true` | **KEEP** |
| `--unified-damage` | off | 185 / 34 | the parse-time macro the registry, `extractor_build` and `combination_checks` refusal texts name; `resolve_config` desugars it into the component toggles (`config.desugar_umbrella_flags`) | **KEEP** |
| `--damage-outgoing` | — | 184 / 34 | `--arch production`: `production_config.json` `damage_outgoing` = `true` | **KEEP** |
| `--move-candidate-floor` | — | 245 / 34 | `--arch production`: `production_config.json` `move_candidate_floor` = `0.02` | **KEEP** |
| `--move-prior-fusion` | — | 184 / 34 | `--arch production`: `production_config.json` `move_prior_fusion` = `true` | **KEEP** |
| `--t0-species-prior` | — | 183 / 34 | `--arch production`: `production_config.json` `t0_species_prior` = `true` | **KEEP** |
| `--species-prior-fusion` | — | 185 / 34 | `--arch production`: `production_config.json` `species_prior_fusion` = `true` | **KEEP** |
| `--compile-trainer` | — | 187 / 34 | ON by default (root `CLAUDE.md`); the learner's compiled regions | **KEEP** |
| `--learner-cudagraphs` | off | 0 / 0 | T25 perf lever C (`gen3_r1_graphed_route_v1`, 2026-10-10): R1's GRAPHED route; window E's paired benchmark (`designs/research_state/measurements/perf_phase_2026-10-10/PLAN.md` lever C) is its live user; a RUNTIME knob (never recorded) | **KEEP** |
| `--canary-shift-max` | — | 0 / 0 | T37 (`gen3_canary_shift_max_v1`, config v158, 2026-10-15): the X26 headroom watch's RED action (`designs/endstate/design_x26_readiness.md` §4.1 item 2, §4.2, F28) — a CHECK-ONLY RAISE (code ceiling `SHIFT_MAX_CEILING` 0.5, T52) of the compile gate's / canary's margin input `R1_LOGPROB_SHIFT_MAX`, typed on a same-run resume because a live run's pin cannot move; recorded in `model_config.json`, inherited by a restart / flagless resume / fork, never touches training | **KEEP** |
| `--consequence-topk` | — | 184 / 34 | `--arch production`: `production_config.json` `consequence_topk` = `6` | **KEEP** |
| `--entity-topk-seats` | — | 186 / 34 | `--arch production`: `production_config.json` `entity_topk_seats` = `6` | **KEEP** |
| `--entity-tail-seats` | — | 186 / 34 | `--arch production`: `production_config.json` `entity_tail_seats` = `true` | **KEEP** |
| `--edge-bias-families` | — | 186 / 34 | `--arch production`: `production_config.json` `edge_bias_families` = `"d1,d2,d3,d4,s1,s3,v,t,x,g,c4,c1,c3,c2,c5,h,r"` | **KEEP** |
| `--damage-candidate-k` | — | 184 / 34 | `--arch production`: `production_config.json` `damage_candidate_k` = `0` (the production value is OFF / zero: an arch toggle held for ablations, see FINDINGS) | **KEEP** |
| `--win-prob-mode` | — | 252 / 34 | NOT one-valued: winprob refuses only `none`, so `read_only` (the win-prob head on a stop-grad value pool) is a legal arm — `design_winprob_only_critic.md` §3 + open question 5 ("whether `--win-prob-mode read_only` is the interesting arm"), a `Family.CRITIC` registry row, a recorded `ModelVersion` field. **Owner delegation 2026-10-03: KEEP** — open question 5 is the live name | **KEEP** |
| `--ridealong-ensemble` | — | 0 / 0 | `--arch production`: `production_config.json` `ridealong_ensemble` = `0`; X26's ride-along baseline heads (`EXPERIMENT_BACKLOG.md`) | **KEEP** |
| `--ridealong-rnd` | — | 0 / 0 | `--arch production`: `production_config.json` `ridealong_rnd` = `false`; X26's RND novelty head | **KEEP** |
| `--ridealong-adv` | — | 0 / 0 | `--arch production`: `production_config.json` `ridealong_adv` = `0`; X26's per-action A heads | **KEEP** |
| `--ridealong-opp` | — | 0 / 0 | `--arch production`: `production_config.json` `ridealong_opp` = `0`; X26's opponent-effect B heads | **KEEP** |
| `--ridealong-rnd-variants` | — | 0 / 0 | `--arch production`: `production_config.json` `ridealong_rnd_variants` = `"off"`; X26's RND variant ensemble | **KEEP** |
| `--token-encoding` | — | 0 / 0 | `--arch production`: `production_config.json` `token_encoding` = `"legacy"`; the static-token arm `static` (`designs/endstate/design_static_tokens.md`; build stage 1, NOT screen-ready) | **KEEP** |
| `--diagnostic-fork-consent` | — | 0 / 0 | THE DIAGNOSTIC-FORK CONSENT (`main.train.diagnostic_fork`; `designs/endstate/design_information_levers.md` §6): a fork may change `--oracle-reveal` from its parent's recorded spec, with a recorded reason — the hidden-information study's knock-in forks (`design_hidden_info_binding.md` §8) | **KEEP** |
| `--oracle-reveal` | — | 0 / 0 | a DIAGNOSTIC observation mode (`oracle_reveal`, config v137; `off` = production; `species` / `full` = the X5 A/B's oracle-species / oracle-full arms, `designs/endstate/design_x5_belief_tokens.md` §7.6; any information-lever spec the observation honours, e.g. the hidden-info study's knock-in `ki_moves`, `designs/endstate/design_information_levers.md` §6) | **KEEP** |
| `--policy-readout` | — | 0 / 0 | `--arch production`: `production_config.json` `policy_readout` = `"tower"`; the architecture audit F2 screen's `trunk` arm (`designs/endstate/design_arch_audit.md` F2, config v138) | **KEEP** |
| `--mon-hazard-cost` | — | 0 / 0 | `--arch production`: `production_config.json` `mon_hazard_cost` = `"off"`; a narrow fact for `--token-encoding static` (every mon's own side's Spikes layers + its switch-in HP cost, the op's one entry rule; the static diagnostic's H2 / H3, `designs/endstate/design_static_tokens.md` §12, config v147) | **KEEP** |
| `--move-actor-state` | — | 0 / 0 | `--arch production`: `production_config.json` `move_actor_state` = `"off"`; a narrow fact for `--token-encoding static` (our active's HP + status onto its E3 move seats; `designs/endstate/design_static_tokens.md` §12, config v147) | **KEEP** |
| `--trunk-layers` | — | 0 / 0 | `--arch production`: `production_config.json` `trunk_layers` = `2`; the static-recovery arm's `3` (identity-init pre-LN extra trunk rounds; `designs/endstate/design_static_tokens.md` §13, config v150) | **KEEP** |
| `--trunk-ffn-by-kind` | — | 0 / 0 | B-KFFN (`agents.model.trunk_kffn`, config v161; `designs/endstate/design_growth_builds_kffn_int.md` §1): per-token-kind FFN experts in every trunk round; `off` in production (registry default, not in `production_config.json`); X48 reaches `on` only through `--grow trunk_ffn_by_kind=on` (a typed flag on a fork is refused) | **KEEP** |
| `--trunk-ffn-dim` | — | 0 / 0 | B-FFNW (`agents.model.trunk_ffn_width`, config v164; `designs/endstate/design_n4_capacity_screen.md` §2): the trunk FFN's hidden width (a zero-output branch above 256); `256` in production (`production_config.json`); N4 reaches 1024 only through `--grow trunk_ffn_dim=1024` (a typed flag on a fork is refused) | **KEEP** |
| `--d-model` | — | 0 / 0 | The per-run trunk width (`gen3_d_model_width_v1`, config v169; `agents.model.arch_constants`' width block): `128` in production (`production_config.json`); MF-5's scale bet (`research_state/EXPERIMENT_BACKLOG.md` §2.0) types `--d-model 256 --trunk-ffn-dim 512` for its 2× arm. Fresh-only (a fork inherits it; a mismatch is refused, no growth) | **KEEP** |
| `--drop-progress-clock` | — | 0 / 0 | `--arch production`: `production_config.json` `drop_progress_clock` = `"off"`; the end-state arm's `on` (the model reads `turns_since_progress` as 0; §5 rank 1, config v152) | **KEEP** |
| `--move-target-state` | — | 0 / 0 | `--arch production`: `production_config.json` `move_target_state` = `"off"`; the end-state arm's `on` (their active's HP + status on our E3 seats; §4 row 13, config v153) | **KEEP** |
| `--move-set-closure` | — | 0 / 0 | `--arch production`: `production_config.json` `move_set_closure` = `"off"`; the end-state arm's `on` (owner 2026-10-10, a pre-data amendment of the closing test; the four-move fact in the bench / hidden reinjection; `design_hand_computed_features.md` §4 rank 15, config v154) | **KEEP** |
| `--obs-facts` | — | 0 / 0 | `--arch production`: `production_config.json` `obs_facts` = `"off"`; the OBS-FACTS screen's `v1` arm (the entity-coverage audit's B5 / B7 / B8 / B9 lever, `designs/endstate/design_entity_coverage_audit.md` §8, config v144) | **KEEP** |
| `--fork-fraction` | — | 1 / 0 | the Rust fork arm (declared, OFF; `designs/training/forks.md` section 14 checklist gates enabling it; `designs/endstate/`) | **KEEP** |
| `--fork-branches` | — | 1 / 0 | the Rust fork arm's branch count | **KEEP** |
| `--fork-contested-gap` | — | 0 / 0 | the Rust fork arm's selector quantile | **KEEP** |
| `--fork-contested-absv` | — | 0 / 0 | the Rust fork arm's /V-0.5/ admit (OFF on purpose) | **KEEP** |
| `--fork-max-per-battle` | — | 0 / 0 | the Rust fork arm's per-episode cap | **KEEP** |
| `--fork-crn` | — | 1 / 0 | the Rust fork arm's common-random-numbers mode | **KEEP** |

### capacity

| flag | default | typed (all / last 40) | live user | verdict |
|---|---|---|---|---|
| `--capacity-telemetry` | — | 41 / 0 | `--arch production`: `production_config.json` `capacity_telemetry` = `false`; `capacity/*` early warnings (`main.capacity`, `src/agents/training/CLAUDE.md`; typed by 41 recorded runs) | **KEEP** |
| `--canary-reset-steps` | — | 0 / 0 | `--arch production`: `production_config.json` `canary_reset_steps` = `1000000`; a knob of the capacity telemetry | **KEEP** |
| `--capacity-cosine-every` | — | 0 / 0 | `--arch production`: `production_config.json` `capacity_cosine_every` = `50`; a knob of the capacity telemetry | **KEEP** |
| `--capacity-velocity-every` | — | 0 / 0 | `--arch production`: `production_config.json` `capacity_velocity_every` = `50`; a knob of the capacity telemetry | **KEEP** |

### distillation (arch + heads)

| flag | default | typed (all / last 40) | live user | verdict |
|---|---|---|---|---|
| `--rank-tripwire` | — | 36 / 5 | `--arch production`: `production_config.json` `rank_tripwire` = `"warn"`; the rank/policy_pr watchdog; default `warn` registers its callback in every run | **KEEP** |
| `--rank-tripwire-drop` | — | 0 / 0 | `--arch production`: `production_config.json` `rank_tripwire_drop` = `0.2`; the tripwire's threshold (the callback reads it) | **KEEP** |
| `--value-entity-pool-full` | — | 180 / 34 | `--arch production`: `production_config.json` `value_entity_pool_full` = `true` | **KEEP** |
| `--op-drop-renders` | — | 180 / 34 | `--arch production`: `production_config.json` `op_drop_renders` = `true` | **KEEP** |
| `--op-believed-lean` | — | 180 / 34 | `--arch production`: `production_config.json` `op_believed_lean` = `true` | **KEEP** |
| `--item-belief` | — | 180 / 34 | `--arch production`: `production_config.json` `item_belief` = `true` | **KEEP** |
| `--history-events` | — | 180 / 34 | `--arch production`: `production_config.json` `history_events` = `true` | **KEEP** |
| `--value-entity-pool` | — | 181 / 34 | `--arch production`: `production_config.json` `value_entity_pool` = `true` | **KEEP** |
| `--intent-label-bot-weight` | — | 171 / 34 | `--arch production`: `production_config.json` `intent_label_bot_weight` = `0.25`; `--arch production`: `recipe.fresh.intent_label_bot_weight` = `0.25` | **KEEP** |
| `--opp-intent-coef` | — | 185 / 34 | `--arch production`: `recipe.fresh.opp_intent_coef` = `0.05` | **KEEP** |
| `--policy-grad-coef` | — | 3 / 0 | `--arch production`: `production_config.json` `policy_grad_coef` = `1.0` | **KEEP** |
| `--move-latent` | — | 184 / 34 | `--arch production`: `production_config.json` `move_latent` = `true` | **KEEP** |
| `--move-belief-latent-coef` | — | 184 / 34 | `--arch production`: `production_config.json` `move_belief_latent_coef` = `0.05`; `--arch production`: `recipe.fresh.move_belief_latent_coef` = `0.05` | **KEEP** |
| `--unified-moves` | — | 250 / 34 | a flagless fresh argv resolves it to `both`, which turns `--damage-op` / `--move-latent` ON (`config.desugar_umbrella_flags`) — the BARE-argv default's route to the unified move system | **KEEP** |
| `--damage-topk` | — | 246 / 34 | `--arch production`: `production_config.json` `damage_topk_k` = `6` | **KEEP** |
| `--damage-matrices` | — | 244 / 34 | the ONLY CLI spelling of the two `production_config.json` toggles `damage_matrices_incoming` / `damage_matrices_outgoing` (registry rows `cli_name`, `checkargs`) | **KEEP** |
| `--spread-belief` | — | 250 / 34 | `--arch production`: `production_config.json` `spread_belief` = `true` | **KEEP** |
| `--spread-belief-coef` | — | 243 / 34 | `--arch production`: `production_config.json` `spread_belief_coef` = `0.05`; `--arch production`: `recipe.fresh.spread_belief_coef` = `0.05` | **KEEP** |
| `--spread-belief-nature` | — | 236 / 34 | `--arch production`: `production_config.json` `spread_belief_nature` = `true` | **KEEP** |
| `--hp-belief-mode` | — | 184 / 34 | `--arch production`: `production_config.json` `hp_belief_mode` = `"composed"` | **KEEP** |
| `--hp-type-belief-coef` | — | 241 / 34 | `--arch production`: `production_config.json` `hp_type_belief_coef` = `0.05`; `--arch production`: `recipe.fresh.hp_type_belief_coef` = `0.05` | **KEEP** |
| `--item-belief-coef` | — | 0 / 0 | `--arch production`: `production_config.json` `item_belief_coef` = `0.05`; `--arch production`: `recipe.fresh.item_belief_coef` = `0.05` | **KEEP** |
| `--allow-belief-grad-mode-change` | false | 0 / 0 | the documented escape of the v41 belief-grad-mode resume gate (`designs/training/belief_losses.md`) | **KEEP** |
| `--belief-grad-mode` | — | 237 / 34 | `--arch production`: `production_config.json` `belief_grad_mode` = `"shaping"` | **KEEP** |
| `--n-steps` | 2048 | 266 / 36 | `--arch production`: `recipe.sizing.n_steps` = `384`; `recipe.sizing.n_steps` (384) | **KEEP** |
| `--grad-checkpointing` | false | 67 / 0 | an exact memory lever (bit-exact, dropout 0 + non-reentrant: ~5 GB less activation VRAM for one extra transformer forward in the backward; X5's belief tokens may need the headroom), read by the compile sentinel (`lifecycle`); 67 older recorded runs. **Owner delegation 2026-10-03: KEEP**, documented as an operator knob in `training_runbook.md` so it names a live user | **KEEP** |
| `--weight-decay` | 1e-05 | 184 / 34 | `--arch production`: `recipe.fresh.weight_decay` = `1e-05`; `recipe.fresh.weight_decay` | **KEEP** |

### eval_subprocess

| flag | default | typed (all / last 40) | live user | verdict |
|---|---|---|---|---|
| `--eval-shard-games` | 25 | 184 / 34 | sizes the Rust eval core's shard units (`rust_eval`, `training_runbook.md`) | **KEEP** |
| `--eval-freq` | — | 5 / 0 | the eval cadence (every real run) | **KEEP** |
| `--eval-games` | — | 26 / 0 | games per opponent per eval cycle (`design_ladder_campaign.md` types `--eval-games 200`) | **KEEP** |
| `--snapshot-ladder-games` | 100 | 184 / 34 | the per-promotion ladder tax (`ladder.json` is the headline ELO) | **KEEP** |
| `--forensic-win-quota` | 5 | 11 / 0 | the eval trace quota the prober reads (root `CLAUDE.md`) | **KEEP** |
| `--forensic-loss-quota` | 10 | 11 / 0 | the eval trace quota the prober reads (root `CLAUDE.md`) | **KEEP** |
| `--forensic-draw-quota` | 5 | 11 / 0 | the eval trace quota the prober reads (root `CLAUDE.md`) | **KEEP** |
| `--keep-eval-snapshots` | 10 | 184 / 34 | artifact retention (`artifact_retention.py`, run-dir disk bound) | **KEEP** |
| `--keep-eval-trace-steps` | 0 | 184 / 34 | artifact retention | **KEEP** |
| `--keep-stalls` | 50 | 184 / 34 | artifact retention | **KEEP** |
| `--keep-crashes` | 10 | 184 / 34 | artifact retention | **KEEP** |
| `--self-play` | false | 167 / 22 | `--arch production`: `recipe.fresh.self_play` = `true`; the self-play pool (recipe.fresh `self_play`) | **KEEP** |
| `--fork-pool-seed` | true | 0 / 0 | a fork auto-seeds its parent's pool (root `CLAUDE.md` fork hazard) | **KEEP** |
| `--allow-empty-pool` | false | 0 / 0 | the consent for a fork with an empty pool (root `CLAUDE.md`, `supply_guards.md`) | **KEEP** |
| `--supply-starve-cycles` | — | 0 / 0 | the declared lever-supply floors (`designs/training/supply_guards.md`) | **KEEP** |
| `--promote-threshold` | — | 1 / 0 | the pool-promotion gate (`TASK_BACKLOG.md` T6, `training_runbook.md`) | **KEEP** |
| `--eval-sentinel-greedy` | — | 92 / 34 | the eval regime (root `CLAUDE.md` opponent-regime boundary; recorded and inherited) | **KEEP** |
| `--eval-mirrored-pairs` | — | 0 / 0 | T17, BUILT and default OFF, flipped at the X26 baseline (`TASK_BACKLOG.md`) | **KEEP** |
| `--promotion-sprt` | — | 0 / 0 | T6, BUILT and default OFF, flipped with T17 (`TASK_BACKLOG.md`) | **KEEP** |
| `--self-play-temp` | 1.0 | 114 / 20 | the pool opponents' sampling temperature (read by the self-play and eval callbacks) | **KEEP** |
| `--bot-weights` | — | 75 / 0 | biases the heuristic-opponent pick (`resolve_bot_weights`; `designs/training/`) | **KEEP** |
| `--heuristic-floor` | — | 75 / 0 | the self-play curriculum floor (`snapshot_pool.heuristic_fraction`) | **KEEP** |
| `--self-play-start-wr` | — | 0 / 0 | the first-promotion threshold (`TECH_DEBT_BACKLOG.md` P2 names it) | **KEEP** |
| `--self-play-full-wr` | — | 0 / 0 | the curriculum's saturation threshold (`snapshot_pool.heuristic_fraction`) | **KEEP** |
| `--pfsp-scale` | 0.0 | 44 / 0 | the ARM-C lever (`design_ladder_campaign.md`, era plan row 1) | **KEEP** |
| `--n-sentinels` | 5 | 157 / 34 | pool sentinels evaluated per cycle (`rust_eval.build`) | **KEEP** |
| `--pool-spread` | false | 30 / 0 | spread retention of the pool (`design_ladder_campaign.md`) | **KEEP** |
| `--team-block-episodes` | 1 | 196 / 34 | team-blocked trainee draws (`design_ladder_campaign.md`) | **KEEP** |
| `--team-wr-tracking` | true | 0 / 0 | the per-team win-rate callback (ON by default; `team_win_rates.json`) | **KEEP** |
| `--stable-opponents` | — | 46 / 10 | the cross-run opponent window of the population loop (era plan row 1) | **KEEP** |
| `--stable-opponent-temp` | 1.0 | 167 / 20 | the stable opponents' temperature | **KEEP** |
| `--stable-opponent-mastered-wr` | 0.8 | 167 / 20 | the mastery threshold of the stable window | **KEEP** |
| `--stable-opponent-selfplay-share` | 0.2 | 191 / 20 | the stable-window share (0.40 in the new lineage) | **KEEP** |
| `--stable-opponent-pfsp` | false | 17 / 5 | the PFSP selection inside the stable window | **KEEP** |
| `--exploiter` | — | 94 / 12 | the exploiter of the population loop (era plan row 1; `main.best_response_gap`) | **KEEP** |
| `--exploiter-keep-bots` | false | 40 / 12 | the exploiter's bot-mix floor (`best_response_gap`) | **KEEP** |
| `--exploiter-bot-fraction` | 0.5 | 114 / 34 | the exploiter's bot-mix fraction | **KEEP** |
| `--trainee-team` | — | 17 / 0 | SPECIALIST mode (`TECH_DEBT_BACKLOG.md` P1, `eval_trace_gen`, `promote_teams`) | **KEEP** |
| `--trainee-teams` | — | 83 / 14 | MULTI-SPECIALIST mode (`main.promote_teams`) | **KEEP** |
| `--team-mix` | — | 0 / 0 (new 2026-10-19) | X38 / D1's lever: widen the team draw with a pin-safe corpus (`design_diversity_teams_opponents.md` §4.2, §6.2 B-D2; `designs/training/team_curriculum.md` "The team mix") | **KEEP** |
| `--team-mix-sides` | both | 0 / 0 (new 2026-10-19) | which side `--team-mix` widens (D1 = both, D2 = opponent; same design doc §4.2) | **KEEP** |
| `--human-data` | — (off) | 0 / 0 (new 2026-11-06) | the human-data switch: X60-T's lever `teams:<rowset>@<share>`, and since 2026-11-10 `init:<model>@<dose>` / `opp:<model>@<share>` for a registered human-replay clone (`designs/endstate/human_data_architecture.md` §5.1, §6; `design_human_replay_lever.md` §6.4) | **KEEP** |
| `--allow-untaught-teacher` | false | 0 / 0 | the documented override of the untaught-slice guard (`matchup_setup`); the untaught meter is live | **KEEP** |

### env_core

| flag | default | typed (all / last 40) | live user | verdict |
|---|---|---|---|---|
| `--rollout-target-samples` | — | 0 / 0 | `--arch production`: `recipe.sizing.rollout_target_samples` = `98304`; `recipe.sizing.rollout_target_samples` (98,304) | **KEEP** |
| `--rust-env-front` | — | 0 / 0 | `proc` (production) vs `ffi` (`rust_collector.md`) | **KEEP** |
| `--rust-env-threads` | — | 0 / 0 | the Rust core's worker threads (`rust_collector.md`) | **KEEP** |
| `--rust-env-profile` | — | 0 / 0 | `selfcheck` is the build every test run uses (`rust_collector.md`) | **KEEP** |
| `--rust-env-refusal-budget` | — | 0 / 0 | a production FATAL budget (`rust_collector.md`) | **KEEP** |
| `--rust-env-respawn-budget` | — | 0 / 0 | a production FATAL budget (`rust_collector.md`) | **KEEP** |
| `--trainee-slots` | — | 0 / 0 | named by `recipe.sizing.trainee_slots` (`null` = 1) in `--arch production`. **FINDING (P11c batch 1):** its only non-default use was `--version-pinning per_game`, deleted there — above 1 it now reserves T2 trainee slots nothing plays. The list is closed (standing rule 9), so it stays KEEP; it is the next one-valued candidate for the owner | **KEEP** |
| `--t2-buckets` | — | 0 / 0 | `--arch production`: `recipe.sizing.t2_buckets` = `null`; `recipe.sizing.t2_buckets` | **KEEP** |
| `--t2-opponent-bucket-cap` | — | 0 / 0 | the T2 graph-pool memory cap (`gen3_slot_bucket_caps_v1`) | **KEEP** |
| `--t2-lanes` | — | 0 / 0 | `--arch production`: `recipe.sizing.t2_lanes` = `null`; `recipe.sizing.t2_lanes` | **KEEP** |
| `--t2-lead-trainee` | — | 0 / 0 | a registered T25 perf lever (`designs/research_state/measurements/perf_phase_2026-10-10/PLAN.md` §1 row 6, `gen3_t2_lead_lanes_v1`): default OFF, adopted or deleted on its paired GPU read | **KEEP** |
| `--t2-grouped-opponents` | — | 0 / 0 | a registered throughput lever (X45, `designs/research_state/EXPERIMENT_BACKLOG.md`; `gen3_t2_grouped_forward_v1`): default OFF; its paired GPU read (2026-12-18) holds parity and is 11 % SLOWER at production's buckets, so keep-or-delete is the orchestrator's next decision | **KEEP** |
| `--overlap-collect` | — | 0 / 0 | a registered experiment, **X14** (`EXPERIMENT_BACKLOG.md`; `gen3_overlap_collect_v1`, `rust_collector.md` "Overlap (X14)"): default OFF, adopted or deleted on its registered LEARNING read (the throughput A/B read ×1.116 on 2026-12-18) | **KEEP** |
| `--t2-backend` | — | 0 / 0 | `graph` / `eager` / `aot` inference backends (`inference/service`) | **KEEP** |
| `--rust-eval-envs` | — | 0 / 0 | the Rust eval core's env count (`rust_eval.build`) | **KEEP** |
| `--behaviour-check` | — | 0 / 0 | K9(b), default `fatal` (`rust_rollout/consistency.py`) | **KEEP** |

### launcher (`main/launcher/run.py` `build_launcher_parser`)

| flag | default | typed (all / last 40) | live user | verdict |
|---|---|---|---|---|
| `--restart-interval-hours` | 6.0 | — | the periodic full-process restart (`TRAINING_RUN_SOP.md`, root `CLAUDE.md`) | **KEEP** |
| `--restart-grace-minutes` | 20.0 | — | the scheduled restart's fallback window (`designs/launcher/flags.md`) | **KEEP** |
| `--max-crash-restarts` | 3 | — | the crash auto-restart breaker (`designs/launcher/flags.md`) | **KEEP** |
| `--nice` | 10 | — | every run is niced (root `CLAUDE.md`) | **KEEP** |
| `--no-pin` | False | — | documented: skip worktree pinning (`designs/launcher/flags.md`) | **KEEP** |
| `--dry-run` | False | — | THE offline resolve of a launch (root `CLAUDE.md`, `training_runbook.md`) | **KEEP** |
| `--sync-to-main` | False | — | documented: pin a resume to HEAD (`designs/launcher/flags.md`) | **KEEP** |
| `--pin-commit` | None | — | documented: pin a batch to one commit (`--pin-to-hash` is its legacy spelling) | **KEEP** |
| `--allow-torch-switch` | False | — | the consent for a resume under another torch (root `CLAUDE.md`) | **KEEP** |
| `--gpu-window` | False | — | the GPU window between a live run's safe points (T46, `designs/launcher/gpu_window.md`; X35's battery windows) | **KEEP** |
