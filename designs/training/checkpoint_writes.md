# Checkpoint and run-state writes: atomic, and ordered

Always-current (the training leaf `src/agents/training/CLAUDE.md` points here). The rule, the one helper, the commit
order, and the audit of every write a resume, a restart or a reader may load. Pinned by `main/train/checkpoint_commit_test.py`,
`agents/training/atomic_writers_test.py` and `utils/atomic_io_test.py`, each test failing on a revert.

## The rule

**A name a reader loads holds the previous complete file or the new complete one, never a partial one, and the pointer
(`latest.txt`) moves only after the zip AND its sidecars are in place.** Origin: the T46 adversarial review of the GPU
window (finding 8, `dccb920e`). The interrupted save wrote `model.save("final_model_interrupted")` straight to its
fixed name; a save that failed or was killed mid-write left a TORN zip, `latest.txt` still named it (it had named that
file after any earlier interrupt), and its fresh mtime passed the window's freshness check
(`gpu_window/controller.py`, `CHECKPOINT_SLACK_S`), so a resume loaded it. The same shape sat under the periodic
checkpoint at a re-reached step, the final model and every `json.dump` into `metadata.json` (a truncated one crashes
the NEXT save, which read-modify-writes it).

## The helper: `src/utils/atomic_io.py`

`atomic_write(path, write_fn)` hands `write_fn` a temp path in the SAME directory, then fsyncs it, `os.replace`s it
onto `path` and fsyncs the directory; a writer that raises (or produces no file) removes its temp and re-raises with the
previous file untouched. On top: `atomic_write_text`, `atomic_write_json` (the bytes `open` + `json.dump` always
wrote), `atomic_write_bytes`, and `atomic_save_model(model, path)`, which gives `model.save` the temp name (it carries a
`.tmp` suffix, so SB3 writes exactly there) and returns the `.zip` path SB3 would have written. File names and
formats are the callers' own, so no reader changed and old runs load as before.

- **The temp name** is `.<final name>.<pid>.<8 hex>.tmp`: hidden and ending `.tmp`, so no `*.zip` / `snapshot_*.zip`
  glob, `endswith(".zip")` test or step regex (`find_latest_checkpoint`, the pool's `_scan`) can take it for a file.
- **A stray temp** (a SIGKILL mid-save) is removed by the next atomic write into that directory when its owner pid is
  dead (`sweep_stale_temps`; a live owner's temp, in this or another process, is never touched; a doubt keeps the file).
  Until then it is inert.
- **An atomic replace gives the name a new inode**, so a save over a name that is hard-linked to a checkpoint (a
  best-model / pool / eval-snapshot name, `weights_link.link_or_copy`) never writes through the link, and a failed save
  leaves every name's bytes whole. This is why `weights_link.unshare` is gone.

## The commit order: `run_io.commit_checkpoint`

Every path that saves a resumable zip runs the same steps; an exception anywhere stops before the pointer moves:

1. the zip, `atomic_save_model`;
2. when the run holds a trailing magnet (`--magnet-kl-coef` > 0), the magnet's sidecar `<ckpt>.magnet.pt`, atomic
   (`designs/training/magnet_kl.md` §6: a resume of such a run refuses a checkpoint without one; an annealed anchor
   past its anneal is still written, §10);
3. what sits beside the zip, each write atomic: first `run_snapshot`, when the save also refreshes the run-level
   `model_config.json` and `metadata.json` (`save_model_snapshot`: the interrupted save and the final); then
   `sidecars`, the zip's own `<ckpt>.json` and `snapshot_history` entry. `sidecars` is a REQUIRED argument and every
   site passes the ONE writer, `run_io.checkpoint_sidecars`, which holds the only `record_checkpoint` call outside
   `agents.model.snapshot` (§ "What a restart or a fork reads from the `<ckpt>.json`");
4. `latest.txt`, run-relative, LAST.

Before step 1 the run dir must exist (§ "A run dir is never re-created"); `checkpoints/` under it is created on demand.

A failure after step 1 leaves a complete but unreferenced zip and the pointer on the previous target. For the
interrupted save that makes the GPU window HOLD on "no checkpoint saved by the pause" (it reads the pointer's target and
its mtime), which is the loud outcome; before, a torn file passed.

## What a restart or a fork reads from the `<ckpt>.json`

The zip does not restore two things a `--model` launch needs, so the trainer reads them from the sidecar of the
checkpoint it loads (`main.train.resume_sidecar`, the one reader: `main.train.callbacks` for K, `model_build` for a
Phase-2 resume's handoff):

- **`handoff_lr`**, the TwoPhaseLR cosine's start. Without it a Phase-2 resume would take the optimizer's current LR
  as the start, so the cosine factor is applied to an LR that already carries it, and every later sidecar records the
  wrong handoff.
- **`grad_accum_steps`**, the adaptive-batch controller's K. Without it the resume would run the typed
  `--grad-accum-steps`.

**The read is the sidecar beside the zip the loader LOADS.** `--model` may be a zip, a path without `.zip` or a run
directory (its `final_model.zip`, else its `best_model.zip`); `checkpoint_state.require_checkpoint` is the one
resolver, and the loader (`model_build`) and the reader both go through it. Until 2026-12-01 the read used `--model`
as typed, so a directory looked for `<dir>.json` and found nothing (measured: the fork from a finished run's
directory took 1.00e-06, the cosine's floor, as its start and K=2, where the fork from the same run's
`final_model.zip` by name kept 3.00e-04 and K=4).

**A field that is needed and that the sidecar cannot supply is a REFUSAL** (`ResumeSidecarError`, `FATAL_CONFIG`,
one line naming the lever, the zip and the fix), never a fallback:

- `--adaptive-batch` needs `grad_accum_steps`;
- a cosine (`--anneal-lr-start-steps`) needs `handoff_lr` once the checkpoint's step has reached the cosine's start
  (a checkpoint still in Phase 1 needs nothing). The checkpoint writer's sidecar with no `handoff_lr` says the save
  was made before any handoff existed (a parent with no cosine, or a save between the crossing step and its
  rollout's end), so the optimizer's LR is the cosine's start; a missing sidecar cannot say that.

The check runs before the run dir exists (`resume_sidecar.enforce_for_launch`, beside the trainer's other
pre-creation guards), so a refused fork leaves nothing behind. A sidecar is the checkpoint writer's when it holds the
hparam block (`grad_accum_steps` is the witness). A launch with neither lever reads no sidecar and is not affected.

So every save `latest.txt` may name carries the sidecar, from one writer (`run_io.checkpoint_sidecars`): the periodic
checkpoint, SIGUSR1's forced checkpoint, the interrupted save, the exit-6 leak stop's committed save and
`final_model.zip` (`model_build.commit_final_model`, the one final save of the fresh and the resume path). So does
**the best model**: `best_model/best_model.json` is the same writer's (`eval_collect.save_best_model`, handed the
checkpointer's own `record_best_model_sidecar` by `main.train.callbacks`), with the `latest_eval` block and ELO a
stable-opponent consumer reads, and with no `snapshot_history` entry (the best model is a second name for an eval
step's weights; `snapshot_history` is the dose record `main.dose` and `rules_n4_screen` average). The eval cycle
blocks inside the callback call that froze the snapshot, so the live learner's fields are the snapshot's.

**Zips with no sidecar, by design:** a pool snapshot (`snapshots/snapshot_<N>.zip`) and an eval snapshot
(`eval_traces/step_<N>/snapshot.zip`). Their files are evicted, pruned, hard-linked, copied into a fork's pool and
grown by code that moves ONE file, so a sidecar there is a second file every one of those paths must carry or leave
stale, and a stale sidecar is worse than none. The reader's refusal covers them and every other zip with none (an
older pin's final, a hand-copied zip), which a sidecar on two more writers would not. A fork from one of them with
neither lever is an ordinary fork. (An eval snapshot forked in place is refused earlier for another reason: its
directory holds no recipe record.)

Measured 2026-12-01 with the real trainer (`--debug`, CPU, a cosine from 3.00e-04, K moved 2 → 4), each before its
fix:

- **The exit-6 leak stop's committed save** (a stop at step 6,146 of a 20,000-step run): the restart from the
  sidecar-less save took 2.63e-04 as the cosine start (LR 2.31e-04 where the run's cosine gives 2.63e-04) and K=2;
  the restart from the periodic checkpoint beside it, and from the same save once it carried the sidecar, kept
  3.00e-04 and K=4.
- **The RESUME path's `final_model.zip`**: only the fresh path wrote the `.json`, so a run that had restarted at least
  once ended on a final with none (on disk: `rb_b1c_s5101`, `rb_b1c_s5102`, `rb_b1c_s5110`, `rb_x35_ce3dswap_s7321`,
  `rb_x72_swapplat_s7341`), and a finished run that was extended kept the fresh process's stale one. A `--steps`
  extension from such a final (a 6,000-step run extended to 10,000) took the optimizer's 1.00e-06, the finished
  cosine's floor, as the cosine start, so it trained at 1.00e-06 flat, with K=2; the extension from the periodic
  checkpoint beside it, and from the final once it carried the sidecar, kept 3.00e-04 (LR 1.73e-04) and K=4.
- **The best model and a pool snapshot** (a 9,000-step parent, its best model frozen at step 4,000): `best_model.json`
  came from a reduced writer (the LR, the epochs and the eval block). The forks from `best_model.zip` and from a pool
  snapshot both took 2.63e-04 as the cosine start (LR 1.98e-04) and K=2; the fork from the periodic checkpoint at
  step 4,096 kept 3.00e-04 (LR 2.22e-04) and K=4. Now the fork from the best model prints the control's lines
  (handoff 3.00e-04, LR 2.25e-04 at step 4,000, K=4) and the fork from the pool snapshot exits 3 with the
  `[ResumeSidecar] FATAL` line.

**A final or best model written at a pin before these fixes has no usable sidecar** (no `final_model.json` from a
resumed child before `commit_final_model`; a reduced `best_model.json` before `save_best_model`): under a cosine or
`--adaptive-batch` the launch is refused, so fork or extend such a run from its last periodic checkpoint.

Pinned by `resume_sidecar_test.py` (the read, the refusal, the launch check), `final_model_sidecar_test.py` (every
`latest.txt` target and the best model read back with the fork's reader; a census of every `commit_checkpoint`,
`record_checkpoint` and `write_checkpoint_metadata` call under `src/`), `checkpoint_commit_test.py`,
`learn_crash_handler_test.py` and, in the real trainer process, `learn_crash_save_integration_test.py` and
`fork_sidecar_integration_test.py`.

## A run dir is never re-created: `src/utils/run_dir.py`

A run dir is created ONCE, at its run's startup, by `create_run_root` (the launcher's session setup and the
trainer's directory setup); a writer that `mkdir -p`s its target would resurrect a run dir deleted
or moved aside under a live run at its old name, as a half-run (2026-11-14). So a run-dir writer goes through
`require_run_dir` (the root must exist), `ensure_subdir(run_dir, name)` (levels below an existing root, one `os.mkdir`
at a time, so a root that vanishes mid-call raises) or `atomic_write(..., root=run_dir)` (both, built in; without
`root` it still `makedirs` for a non-run file). A gone root raises `RunDirGoneError`, mapped by name to `FATAL_CONFIG`
(3): the launcher does not restart into a dir that is not there.

- **The choke points:** `commit_checkpoint` (step 0, and `root=` on the zip and `latest.txt`), the checkpointer's
  `checkpoints/`, `save_model_snapshot`, `record_eval_results`, `record_team_win_rates`, `record_snapshot_in_history`.
- **The eval writers:** both eval callbacks' `best_model/`, `.eval_runs/` and cycle dir, the cycle manifest and the
  persisted snapshot (`eval_traces/step_<N>`), the best model (`link_or_copy(root=)`), the SPRT dirs and
  `snapshot_ladder/`. A cycle dir is made once, by its launcher: `write_plan`, `write_shard_result` and
  `write_core_trace(root=)` create nothing above it.
- **The pool, TensorBoard, the value sidecar:** `SnapshotPool` makes its dir once, one level under the run dir, and
  roots every write there; `configure(root=)` and the sidecar header make their dirs with `ensure_subdir`. An OPEN
  `SummaryWriter` never re-creates its dir (measured: its flush raises `FileNotFoundError`), nor does the sidecar's
  append; `fatal_if_gone(where, run_dir)` types that failure as `RunDirGoneError`, so the run ends 3, not a restarted
  CRASH (1).
- **Startup:** the trainer's setup runs on every child start, a restart included: `create_run_root(resume=True)` (the
  `--model` is a checkpoint inside the run dir, `fork_lr.is_same_run_checkpoint`) REQUIRES the dir, so a child exits 3
  itself on a dir deleted between two children, beside the launcher's restart refusal. A fork's pool seed and its
  TensorBoard inheritance create only below the run dir (`ensure_subdir`); `write_core_trace` and a TB `configure`
  require their `root`.
- **How a run ends on it:** the periodic and forced saves, the team win-rate instrument, the eval callbacks, the TB
  flush and the sidecar (`fatal_if_gone`) print `[RunDir] FATAL` (a launcher FATAL signature) and raise; the
  interrupted save exits 3, never 15 (`DeferredAbort.abort` exits with a body's mapped FATAL code).
- Pinned by `utils/run_dir_test.py`, `main/train/run_dir_gone_test.py`, `agents/training/eval_run_dir_gone_test.py` and
  `agents/training/pool_tb_run_dir_gone_test.py` and `main/train/run_root_test.py`, each failing on a revert. The
  static gate `utils/run_dir_writer_gate_test.py` fails any `makedirs` / `mkdir` in a run-dir writer module.

## Audit: every write, before and after (2026-10-20, `dccb920e`)

| Write | Final name | Before | After |
|---|---|---|---|
| periodic checkpoint | `checkpoints/checkpoint_<N>_steps.zip` | `unshare` + in-place `model.save`; pointer BEFORE the sidecars | `commit_checkpoint` |
| forced checkpoint (SIGUSR1) | `checkpoints/checkpoint_forced_*.zip` | in place; pointer before the sidecar | `commit_checkpoint` |
| interrupted save | `final_model_interrupted.zip` (fixed name) | **in place: the defect**; pointer before the sidecars | `commit_checkpoint` |
| final model | `final_model.zip` (fresh and resume paths, one save: `model_build.commit_final_model`) | in place; pointer before the sidecars | `commit_checkpoint` |
| crash save | `final_model_exception.zip` (fresh and resume paths, one handler: `model_build.learn_crash_handler`) | in place | through `save_exception_checkpoint`: `commit_checkpoint` with the periodic checkpoint's sidecar writer (`model_build.learner_sidecars`); a FORENSIC pair, `latest.txt` not moved, except an exit-6 leak stop, whose pair is committed; NOTHING is written when the crash says the device is untrusted (`designs/launcher/crashes_and_exit_codes.md`, row 1) |
| the pointer | `latest.txt` | temp `latest.txt.tmp` + `os.replace`, no fsync, moved too early | helper; moved last |
| per-checkpoint sidecar | `<ckpt>.json` | plain `open("w")` | helper |
| run config and metadata | `model_config.json`, `metadata.json` (4 writers in `snapshot.py`) | plain `open("w")` | helper |
| pool snapshot | `snapshots/snapshot_<step>.zip` | `unshare` + in-place | `atomic_save_model` |
| pool records | `snapshots/model_config.json`, `summary.json`, `win_rate_vs_bots.txt` | plain `write_text` | helper |
| fork pool seeding | the copied `snapshot_*.zip`, metadata, `pool_seed.json` | plain `shutil.copy2` / `open` | helper |
| growth of a seeded pool | the grown `snapshot_*.zip`, `model_config.json` | temp + replace, no fsync; plain write | helper |
| eval scratch snapshot | `eval_traces/step_<N>/snapshot.zip` (both eval callbacks) | in place | `atomic_save_model` |
| best-model / pool / kept-snapshot weights | `link_or_copy` targets | temp + replace, no fsync | helper |
| best-model sidecar | `best_model/best_model.json` | a reduced writer's plain write (the LR, the epochs, the eval block) | the per-checkpoint writer, after the zip (`eval_collect.save_best_model`) |
| eval records | `eval_manifest.json` (+ its two rewrites in `eval_collect`), `plan.json`, shard results, `ladder.json` | plain `open`, or temp + replace with no fsync | helper |

**Left as they are, with the reason.** `eval_results.jsonl` and the TensorBoard event files are append-only (one
`write` per row; a torn last line is the reader's to skip). The eval ledger, `tb_inherit`, the compile cache and the
GPU-window protocol files are already temp + fsync + replace (or fsync'd appends). `command.txt`,
`cuda_ledger.json` and `update_fit.json` are written once, for a human, and no resume reads them. The forensic
`torch.save` dumps (`compile_canary`, `rust_rollout/consistency`) are never loaded by a run. Offline tools that write a
checkpoint into a fresh directory (`main/fresh_checkpoint.py`, `rust_eval/offline.py`, `winprob_finetune.py`) and the
separate `main/train_team_completion.py` trainer are outside the PPO training process and were not changed.

## Residual hazards (read before trusting a fixed-name pair)

- **The zip and its sidecar are not ONE atomic unit.** `final_model_interrupted.zip` and `final_model_interrupted.json`
  are two renames (`final_model_exception.zip` and `final_model.zip` and their `.json` likewise); a kill between them leaves the new zip beside
  the previous save's sidecar (a stale LR / epochs / handoff LR on resume). The pointer cannot make this worse (it has not moved), but when it already names the fixed name
  it names a mixed pair until the next save. The window is the time of one small JSON write.
- **`best_model.json` is removed before `best_model.zip` is replaced** (`eval_collect.save_best_model`), so that
  pair is never the new weights beside the previous best's fields: a save that stops in between leaves a best model
  with NO sidecar until the next best (a fork that needs one refuses; a stable-opponent consumer reads the run-level
  ELO from `metadata.json` instead of the best's).
- **The temp file lives in the same directory as the target**, so a run directory on a filesystem that cannot hold a
  second checkpoint fails the save (ENOSPC) instead of overwriting in place; the disk guard (`utils/disk_guard.py`) already
  budgets one extra checkpoint.
- **A pinned older run keeps its pin's writers** (the in-place save). The fix reaches a run at its next pin.
