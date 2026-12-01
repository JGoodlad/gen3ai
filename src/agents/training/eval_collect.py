"""The eval cycle's COLLECT side — split out of ``eval_callback.py`` (2026-10-01).

Shared by BOTH eval callbacks: pooling a cycle's shard results (``merge_eval_results``), stating the
trace SELECTION in the cycle's manifest (``record_eval_selection``), retaining / grooming the weight
snapshots and the trace dirs, the best-model copies, and the cycle's wall clock
(``record_cycle_wall``). ``eval_callback`` re-exports every public name here.
"""
import glob
import json
import os
import re
import shutil
import time
from typing import Any, Callable, Optional, Tuple

from agents.training.eval_launch import EVAL_MANIFEST_NAME, EVAL_SNAPSHOT_NAME
from agents.training.eval_quota import ForensicQuota, _rule_for
from agents.training.eval_sharding import PLAN_NAME, ShardedEvalPool
from agents.training.trace_selection import SELECTION_SCHEMA, build_selection
from agents.training.weights_link import link_or_copy, sha256_file as _sha256_file  # noqa: F401
from main.launcher.ipc import send_metrics
from utils.atomic_io import atomic_write_json
from utils.contention import describe_contention
from utils.run_dir import ensure_subdir


def merge_eval_results(run_dir: str, names: list[str]) -> tuple[dict, list]:
    """Pool the cycle's shard results into the per-opponent ``merged`` dict + the fully-missing names.

    Battle-level work-stealing writes one ``shard__<unit_id>.json`` per played shard (an opponent
    is split into chunks any idle worker can drain). This reads the cycle's ``plan.json`` — the
    launcher writes it before spawning workers, so it is the single source of truth for which
    shards each opponent expects — groups the shards by opponent and aggregates **exactly**
    (Σwon/Σfinished for win_rate; count-weighted reward/ep_len; raw δ pooled then ONE CVaR, since a
    CVaR can't be averaged). The returned ``merged`` is shape-compatible with every downstream
    consumer (record_per_opponent / build_bot_eval_block / record_elo / the pool & externals
    blocks) and additionally carries ``counts`` (exact W/L per opponent — the rating-fidelity
    record) and ``coverage``. ``missing`` = names with ZERO shards present (a whole opponent lost
    to a worker crash), logged by the caller exactly as a missing opponent always was. Shared by
    both eval callbacks. (Per-cycle ``run_dir`` is wiped at cleanup, so no shard/lock ever leaks
    across cycles.)
    """
    empty = {"win_rates": {}, "reward_means": {}, "ep_lens": {},
             "td_resid_tails": {}, "durations_sec": {}, "counts": {}, "coverage": {}, "pairs": {}}
    if not os.path.exists(os.path.join(run_dir, PLAN_NAME)):
        return empty, list(names)  # no plan written (shouldn't happen live) → nothing to merge
    merged_all, missing_all = ShardedEvalPool.from_plan(run_dir).collect(run_dir)
    wanted = set(names)
    merged = {block: {k: v for k, v in vals.items() if k in wanted}
              for block, vals in merged_all.items()}
    missing = [n for n in names if n in set(missing_all)]
    # Partial coverage (some-but-not-all shards of an opponent reported) → it was measured over
    # fewer games; surface it so a crashed shard doesn't silently degrade win-rate / ELO unnoticed.
    partial = {k: c for k, c in merged.get("coverage", {}).items() if c < 1.0}
    if partial:
        worst = ", ".join(f"{k} {c * 100:.0f}%" for k, c in sorted(partial.items(), key=lambda x: x[1]))
        # Do NOT assert a cause here: a worker crash and a cycle killed for overrunning produce
        # the identical shortfall, and naming only the crash sent readers hunting the wrong one
        # (the same misattribution that let the parity test blame the Rust port for the load
        # average). State the fact, then hand over the evidence that separates the two.
        print(f"⚠️ [EVAL] partial shard coverage — these win-rates/ELO are measured over FEWER "
              f"games (a worker crashed, or the cycle was killed for overrunning): {worst}. "
              f"{describe_contention()}")
    return merged, missing


def prune_eval_traces(model_dir: str | None, keep_n: int) -> None:
    """Keep only the N most-recent eval step dirs under ``<model_dir>/eval_traces``.

    0 = keep all. Older dirs are removed whole; the current cycle's dir is the newest so
    it is never touched. ``python -m main.prober.groom`` is the manual fallback.
    """
    if keep_n <= 0 or not model_dir:
        return
    base = os.path.join(model_dir, "eval_traces")
    if not os.path.isdir(base):
        return
    dirs = []
    for name in os.listdir(base):
        m = re.match(r"step_(\d+)$", name)
        full = os.path.join(base, name)
        if m and os.path.isdir(full):
            dirs.append((int(m.group(1)), full))
    for _step, path in sorted(dirs, reverse=True)[keep_n:]:
        shutil.rmtree(path, ignore_errors=True)


def prune_eval_snapshots(model_dir: str | None, keep_n: int) -> None:
    """Keep only the N most-recent persisted eval snapshots (``eval_traces/step_*/snapshot.zip``)."""
    if keep_n <= 0 or not model_dir:
        return
    snaps = glob.glob(os.path.join(model_dir, "eval_traces", "step_*", EVAL_SNAPSHOT_NAME))

    def _stepof(p: str) -> int:
        m = re.search(r"step_(\d+)", p)
        return int(m.group(1)) if m else 0

    for p in sorted(snaps, key=_stepof, reverse=True)[keep_n:]:
        try:
            os.remove(p)
        except OSError:
            pass


def record_eval_selection(model_dir: str | None, step: int, merged: dict,
                          quota: "ForensicQuota | dict | None" = None) -> dict | None:
    """Patch this cycle's manifest with the per-opponent TRACE SELECTION (`gen3_trace_selection_manifest_v1`).

    Called at COLLECT, because the counts do not exist at launch: `write_eval_manifest` runs before
    a single battle is played. Same patch-the-manifest shape as `persist_eval_snapshot`.

    ``merged`` is the pooled eval result. `counts` gives (n_won, n_finished) per opponent — what
    was PLAYED — `traces` gives (traces_won, traces_written[, traces_drawn]) — what the forensic
    quota KEPT — and `draws` gives the DRAWN battles played (tie or 250-turn timeout), which
    poke-env counts nowhere. Together they are the whole record; the derived capture rates are
    computed by `trace_selection.selection_entry` so the producer and every consumer share one
    arithmetic.

    🚨 The `traces` tuple GREW a third element on 2026-09-07. It is unpacked BY LENGTH, so a
    2-tuple (an older parent, or a caller written before the draw bucket) still records — with
    its draws left ABSENT rather than written as a zero nobody measured.

    Returns the block it wrote, or ``None`` when there was nothing to record or the manifest could
    not be updated. **A failure is a warning, never a raise** — this is provenance for an offline
    reader, and it must not be able to take down a training run at an eval boundary. The block then
    stays ``null``, which every consumer reads as SELECTION UNKNOWN.
    """
    if not model_dir:
        return None
    counts = merged.get("counts") or {}
    traces = merged.get("traces") or {}
    draws = merged.get("draws") or {}
    if not counts:
        return None
    per_opponent = {}
    for key, (n_won, n_finished) in counts.items():
        t = tuple(traces.get(key) or (0, 0))
        t_won, t_written = t[0], t[1]
        t_drawn = t[2] if len(t) > 2 else 0
        per_opponent[str(key)] = {
            "battles_played": n_finished, "battles_won": n_won,
            "battles_drawn": int(draws.get(key) or 0),
            "traces_written": t_written, "traces_won": t_won, "traces_drawn": t_drawn,
        }
    q = ForensicQuota.coerce(quota)
    block = build_selection(per_opponent, win_quota=q.win,
                            loss_quota=q.loss,
                            draw_quota=q.draw)
    mpath = os.path.join(model_dir, "eval_traces", f"step_{step}", EVAL_MANIFEST_NAME)
    try:
        with open(mpath) as f:
            m = json.load(f)
        m["selection_schema"] = SELECTION_SCHEMA
        m["selection_rule"] = _rule_for(q)
        m["selection"] = block
        atomic_write_json(mpath, m, root=model_dir, indent=2)
    except (OSError, ValueError) as e:
        print(f"⚠️ [EVAL] could not record trace selection for step {step:,}: {e}")
        return None
    return block


def checkpoint_at_step(model_dir: "str | None", step: int) -> Optional[str]:
    """``<model_dir>/checkpoints/checkpoint_<step>_steps.zip`` when it exists, else None.

    The periodic checkpointer (`main.train.run_io._TrackingCheckpointCallback`) and the eval callbacks fire on the
    SAME callback call whenever their cadences coincide, both naming the file by the model's ``num_timesteps`` -
    and the checkpointer is first in the callback list, so at an eval step that is also a checkpoint step the
    checkpoint is already on disk when the cycle's snapshot is persisted."""
    if not model_dir:
        return None
    path = os.path.join(model_dir, "checkpoints", f"checkpoint_{int(step)}_steps.zip")
    return path if os.path.isfile(path) else None


def store_eval_snapshot(snapshot_path: str, dst: str, checkpoint_path: Optional[str], *,
                        root: Optional[str] = None) -> Tuple[str, str, str]:
    """Put the cycle's weight snapshot at ``dst``; returns ``(mode, sha256, note)``.

    ``mode`` is ``"hardlink"`` when ``checkpoint_path`` (the periodic checkpoint saved at the same step) exists on
    the SAME filesystem as ``dst`` and is BYTE-IDENTICAL to ``snapshot_path`` (sha256 of both, size first) - ``dst`` is
    then a second name for the checkpoint's inode, not a 62 MB duplicate of it (a run's eval traces were 416 MB of 484
    MB of duplicated weights). Otherwise ``"copy"``, and ``note`` says why a link was not made. A hard link survives the
    checkpoint's deletion (retention frees the blocks only when the LAST name goes), and ``snapshot.zip`` is an
    ordinary file path to every reader.

    🚨 ``dst`` is replaced ATOMICALLY (build ``dst.tmp``, then ``os.replace``) and never opened for writing: an
    existing ``dst`` may already be a hard link to a checkpoint (a restart re-persisting the same step), and a plain
    ``shutil.copy2`` onto it would truncate the CHECKPOINT through the shared inode. ``root``: the run dir (a gone
    one refuses, ``utils.run_dir``).
    """
    return link_or_copy(snapshot_path, dst, checkpoint_path, root=root)


def store_best_model(model_dir: "str | None", step: int, snapshot_path: str, dst: str) -> str:
    """Put the cycle's frozen snapshot at ``dst`` (``best_model/best_model.zip``): a HARD LINK to the checkpoint
    saved at the same ``step`` when that exists on the same filesystem and is byte-identical (sha256), else a copy
    (:func:`agents.training.weights_link.link_or_copy`; the atomic replace is what keeps a re-save from writing
    through a link into the CHECKPOINT). Returns the clause the caller appends to its "new best" line - ``""`` for
    a plain copy. A copy made although a checkpoint exists at the step prints why, like
    :func:`persist_eval_snapshot`."""
    ckpt = checkpoint_at_step(model_dir, step)
    mode, _digest, note = link_or_copy(snapshot_path, dst, ckpt, root=model_dir)
    if mode == "hardlink":
        return f" [{note}; sha256 verified, the weights are stored once]"
    if ckpt is not None:
        print(f"⚠️ [EVAL] step {step:,}: best_model.zip COPIED although a checkpoint exists at this step: {note}")
    return ""


def persist_eval_snapshot(model_dir: str | None, step: int, snapshot_path: str, keep_n: int) -> None:
    """Persist a cycle's weight snapshot as ``eval_traces/step_<N>/snapshot.zip`` (next to
    its traces), patch that step's manifest to point at it, then prune to the N most-recent.

    The file is a HARD LINK to the periodic checkpoint saved at the same step when that exists on the same
    filesystem and is byte-identical (:func:`store_eval_snapshot`), else a copy; the manifest's ``snapshot_storage``
    says which. No-op when ``keep_n<=0`` (traces still carry the identity manifest). Lets the prober reload the
    bit-exact model that produced a cycle's traces. Shared by both eval callbacks.
    """
    if keep_n <= 0 or not model_dir:
        return
    dst_dir = ensure_subdir(model_dir, os.path.join("eval_traces", f"step_{step}"))
    ckpt = checkpoint_at_step(model_dir, step)
    try:
        mode, digest, note = store_eval_snapshot(snapshot_path, os.path.join(dst_dir, EVAL_SNAPSHOT_NAME), ckpt,
                                                 root=model_dir)
    except OSError as e:
        print(f"⚠️ [EVAL] could not persist snapshot for step {step:,}: {e}")
        return
    if mode == "hardlink":
        print(f"[EVAL] step {step:,}: snapshot.zip is a {note} (sha256 verified; the weights are stored once)")
    elif ckpt is not None:
        print(f"⚠️ [EVAL] step {step:,}: snapshot.zip COPIED although a checkpoint exists at this step: {note}")
    mpath = os.path.join(dst_dir, EVAL_MANIFEST_NAME)
    try:
        with open(mpath) as f:
            m = json.load(f)
        m["snapshot"] = EVAL_SNAPSHOT_NAME
        m["snapshot_storage"] = {"mode": mode, "note": note, "sha256": digest or None,
                                 "checkpoint": (os.path.join("checkpoints", os.path.basename(ckpt))
                                                if mode == "hardlink" and ckpt else None)}
        atomic_write_json(mpath, m, root=model_dir, indent=2)
    except (OSError, ValueError):
        pass
    prune_eval_snapshots(model_dir, keep_n)


def copy_run_config_to_best_model(model_dir: "str | None", best_model_dir: "str | None") -> None:
    """Copy the run-level ``model_config.json`` into ``best_model/`` whenever the best model is saved,
    so ``best_model/`` is a SELF-CONTAINED snapshot (weights + arch sidecar in one dir) — the unified
    place a stable-opponent consumer looks first for the arch gate. (The eval/ELO sidecar is the
    separate ``best_model.json``, :func:`save_best_model`.) Best-effort."""
    if not model_dir or not best_model_dir:
        return
    src = os.path.join(model_dir, "model_config.json")
    if not os.path.exists(src):
        return
    try:
        ensure_subdir(model_dir, best_model_dir)
        shutil.copy2(src, os.path.join(best_model_dir, "model_config.json"))
    except OSError as e:
        print(f"⚠️ [EVAL] could not copy model_config.json into best_model/: {e}")


def save_best_model(model_dir: "str | None", best_model_dir: str, step: int, snapshot_path: str,
                    sidecars: "Optional[Callable[[str], None]]") -> Tuple[str, str]:
    """THE best-model save, one for both eval callbacks: ``<best_model_dir>/best_model.zip`` (the cycle's frozen
    snapshot, :func:`store_best_model`), the run's ``model_config.json`` beside it
    (:func:`copy_run_config_to_best_model`), then ``best_model.json`` from ``sidecars``. Returns ``(zip, how)``,
    ``how`` being :func:`store_best_model`'s clause for the "new best" line.

    ``sidecars`` is THE per-checkpoint writer (`main.train.run_io.checkpoint_sidecars`, handed in by
    `main.train.callbacks` because this package imports nothing from the trainer): the periodic checkpoint's fields
    (the LR, ``n_epochs``, the TwoPhaseLR ``handoff_lr``, the hparam block with ``grad_accum_steps`` and the step)
    and the ``latest_eval`` block with the run's ELO, which a stable-opponent consumer reads from this file
    (`fixed_opponent_pool`). Until 2026-12-01 a reduced writer here wrote the LR, the epochs and the eval block only,
    so a fork from the best model read no handoff LR and no K (measured with the real trainer, a cosine from
    3.00e-04 with K moved 2 -> 4: the fork took 2.63e-04 as the cosine start and K=2; `resume_sidecar_test.py`).

    The previous ``best_model.json`` is removed BEFORE the zip is replaced, so the pair is never the new weights
    beside the old best's fields: a save that stops in between leaves a zip with no sidecar, which a fork that needs
    one refuses by name (`main.train.resume_sidecar`). ``sidecars=None`` (a caller with no learner sources: a test,
    a tool) stores the zip with no sidecar, for the same reason. A sidecar that fails raises, like a checkpoint's."""
    from agents.model.snapshot import checkpoint_metadata_path

    dst = os.path.join(ensure_subdir(model_dir or os.path.dirname(best_model_dir), best_model_dir), "best_model.zip")
    try:
        os.remove(checkpoint_metadata_path(dst))
    except FileNotFoundError:
        pass
    how = store_best_model(model_dir, step, snapshot_path, dst)
    copy_run_config_to_best_model(model_dir, best_model_dir)
    if sidecars is not None:
        sidecars(dst)
    return dst, how


def record_cycle_wall(cb: Any, pending: dict, merged: dict, *, tag: str) -> float:
    """`eval/wall_sec` (gen3_eval_wall_sec_v1): the eval cycle's WALL time — from the top of
    `_launch_eval` (the snapshot save included) to the end of its collection (records, best-model
    save, trace manifest, snapshot persist, pruning) — recorded at the eval step beside
    `eval/duration_sec`, which is the SUMMED UNIT TIME (every shard's own duration, added up: on the
    Rust eval core the units play CONCURRENTLY, so it read ~350-390 s for a ~14 s cycle).
    🚨 On the RUST core the cycle is blocking and in-process, so `wall_sec` IS its cost to training;
    on the PYTHON core the workers play beside training, so it is the cycle's LATENCY. Called from
    inside `_collect_pending`'s `isolated_dump` scope, so its own dump carries only these scalars."""
    t0 = pending.get("t_launch", pending.get("launched_at"))
    wall = max(0.0, time.monotonic() - float(t0)) if t0 is not None else float("nan")
    summed = float(sum(merged.get("durations_sec", {}).values()))
    step = int(pending["step"])
    cb.logger.record("eval/wall_sec", wall)
    cb.logger.dump(step)
    send_metrics({"eval/wall_sec": wall, "_step": step})
    print(f"[{tag}] step {step:,}: cycle wall {wall:.1f}s (launch -> collected) · "
          f"summed unit time {summed:.0f}s (eval/duration_sec)", flush=True)
    return wall
