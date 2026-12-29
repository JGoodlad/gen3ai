"""What DOSE did this run actually train at? — offline, model-free, no torch.

```bash
export PYTHONPATH=$PYTHONPATH:src
python -m main.dose models/<run> [models/<run2> ...]
python -m main.dose models/a models/b --reference models/<baseline> --md
python -m main.dose models/a --upto 50053315   # the run as it stood at that step (a look's covering row)
```
(in a linked worktree, first: export PYTHONPATH=$PYTHONPATH:src)

WHY. On a resume `--lr` is not the rate (it sets only the KL controller's ceiling): `main.train.model_build`'s
resume path restores the checkpoint's optimizer LR, so a distillation fold inherits whatever
rate the PARENT's KL controller had annealed to. Three folds launched with the same `--lr` therefore
ran at three different rates, and the quantity that predicts a fold's collateral is not the rate
alone but the DOSE:

    updates_per_env_step = n_epochs * optimizer_steps_per_epoch / rollout_rows
    dose_rate            = lr_median * updates_per_env_step

(`agents.training.dose` has the K10(c) step count; with the rollout unknown it falls back to
`n_epochs / (batch_size * grad_accum_steps)` and the row is flagged.)

`--fork-lr` makes that chosen and `metadata.json`'s `dose` block makes it recorded — for runs from
here on. This tool answers the same question for every run ALREADY on disk, from what those runs
already wrote down.

WHERE THE LR COMES FROM, in preference order, and why the first one wins:

  1. the per-checkpoint SIDECARS (`<run>/checkpoints/*.json`) — one `lr` per checkpoint, so the
     MEDIAN is over the run's own recorded trajectory rather than over its endpoints;
  2. the run's own TENSORBOARD LR curve (`tb/` -> `train/learning_rate`, one point per update, the
     inherited parent prefix of a fork EXCLUDED) — the finest durable record of the trajectory, and
     the only one the 2026-10-09 pre-Rustboro skeleton cleanup kept (it deleted every intermediate
     checkpoint, sidecars with them). It is a DIFFERENT statistic from (1) — the median over every
     update rather than over the checkpoint saves — so a reading from it says `source: tb` and a
     reader comparing two doses must see the same source on both (`best_response_gap` refuses
     otherwise); on the era-2 exploiters it reads 5.8e-5 where the sidecar median read 5.5e-5;
  3. `metadata.json`'s `snapshot_history` — the same rows as (1), but CAPPED (a long run keeps ~15
     while its sidecars keep every un-groomed checkpoint; the era-2 exploiters kept 3), so it is a
     median over a different, smaller run than the one asked about;
  4. `metadata.json`'s top-level `current_lr` — one point, reported as such.

Only the LR changes with the source: `batch_size`, `grad_accum_steps`, `n_epochs` and the rollout
come from the checkpoint rows (1)/(3) or, failing both, `metadata.json`, so the dose is computed from
one consistent shape record rather than from a shape read out of `cli_args` and an LR read out of
somewhere else. The row's `shape_source` says which.

The `steps` column is `metadata.json`'s top-level `num_timesteps` (else the last sidecar's) — how
far the run trained, which is the exposure the dose RATE was applied for. A run that predates the
key shows `—`: this tool never opens a checkpoint zip, so unknown stays unknown.

When the LR CHANGED within the run (the production recipe's controller steps it down / 1.2 at run-specific
steps), `lr_median` is a median over a moving quantity, so two seeds of one recipe read different medians at
the same step: the row says `LR ADAPTED` with its change count (`lr_changes`, consecutive points that differ)
and distinct levels (`lr_levels`), the `lr_last` column is the rate it ended at, and a note under the table
says the median is not matched across such runs. `dose_rate` keeps its definition.

When a run CHANGED shape mid-flight the table says so (`shape_stable: false`) and uses the LAST
row's shape — a run whose effective batch moved has no single dose, and averaging one is worse than
flagging it.

Torch is never imported and no checkpoint zip is opened, so this works on a run whose architecture
has drifted past the current code — which is most of `models/`.
"""
from __future__ import annotations

import argparse
import glob
import json
import os
import statistics
import sys
from typing import Any, Dict, List, Optional

from agents.training.dose import effective_batch, optimizer_steps_per_epoch, trained_rows, updates_per_env_step

#: The v8 fold whose dose every gen-era fold is compared against (ledger M7). Used only when it
#: exists under the resolved models dir; a missing reference is omitted, never faked.
DEFAULT_REFERENCE = "ai_v8_14_distill3_0725"

#: The scalar SB3 / the trainer logs the optimizer's LR under, once per update.
TB_LR_TAG = "train/learning_rate"

#: The LR sources a dose can be read from, finest first. The first two are FULL-RESOLUTION (the
#: run's own trajectory: every checkpoint save, or every update); the last two are a capped or a
#: one-point record — `best_response_gap` will not compare doses read from those.
LR_SOURCES = ("sidecars", "tb", "snapshot_history", "metadata")
FULL_RESOLUTION_SOURCES = ("sidecars", "tb")


def _read_json(path: str) -> Optional[Dict[str, Any]]:
    try:
        with open(path) as f:
            obj = json.load(f)
    except Exception:  # noqa: BLE001 — absent, truncated, or not ours
        return None
    return obj if isinstance(obj, dict) else None


def _row_step(row: Dict[str, Any], base: str) -> int:
    """The step a sidecar sits at: its RECORDED `num_timesteps`, else the filename's own number.

    The recorded key wins because it is what the save path wrote down
    (`agents.model.snapshot`), while the filename is an inference that only holds for the
    `checkpoint_<N>_steps` convention — `final_model.json` and `best_model.json` carry no number
    at all and sort first at -1, unchanged.
    """
    recorded = row.get("num_timesteps")
    if isinstance(recorded, (int, float)):
        return int(recorded)
    step = -1
    for part in base.replace(".json", "").split("_"):
        if part.isdigit():
            step = int(part)
    return step


def _within(step: int, upto: Optional[int]) -> bool:
    """A row at ``step`` is kept under ``upto``: always without one; with one, only a placed row (step >= 0) at or
    before it (a row that states no step cannot be placed before a cut, so it is not kept)."""
    return upto is None or 0 <= step <= upto


def _sidecar_rows(run_dir: str, upto: Optional[int] = None) -> List[Dict[str, Any]]:
    """Every per-checkpoint sidecar, oldest first by recorded step (``upto``: only those at or before it).

    Sorted by STEP rather than by name so `checkpoint_9_steps.json` cannot sort after
    `checkpoint_10_steps.json`; a row that states neither a `num_timesteps` nor a parseable name
    sorts last by name.
    """
    rows = []
    for path in glob.glob(os.path.join(run_dir, "checkpoints", "*.json")):
        row = _read_json(path)
        if row is None:
            continue
        base = os.path.basename(path)
        if _within(_row_step(row, base), upto):
            rows.append((_row_step(row, base), base, row))
    rows.sort(key=lambda r: (r[0], r[1]))
    return [r[2] for r in rows]


def _history_rows(run_dir: str, upto: Optional[int] = None) -> List[Dict[str, Any]]:
    meta = _read_json(os.path.join(run_dir, "metadata.json")) or {}
    hist = meta.get("snapshot_history") or {}
    if not isinstance(hist, dict):
        return []
    return [v for k, v in sorted(hist.items()) if isinstance(v, dict) and _within(_row_step(v, str(k)), upto)]


def _tb_lr_points(run_dir: str, upto: Optional[int] = None) -> List[float]:
    """The run's OWN `train/learning_rate` curve from `<run>/tb/`, oldest step first; `[]` if none.

    A fork's `tb/` also holds its PARENT's curve as one inherited prefix file
    (`tb_inherit.INHERITED_EVENTS_BASENAME`); that is the parent's trajectory, not this run's, so the
    file is skipped (and `event_files` never lists a `*.tmp` write in progress, e.g. that prefix mid-rename). A
    later event file SUPERSEDES every earlier point at or after its own first step: a
    restart re-logging its resume point, or a leg abandoned and re-trained from an earlier final (its
    abandoned points sit at steps the redo need not hit exactly), counts only the redo's points.
    Torch is not imported (`tensorboard` is the reader).
    """
    from agents.training.tb_inherit import INHERITED_EVENTS_BASENAME, event_files, tb_dir_of

    files = [f for f in event_files(tb_dir_of(run_dir))
             if os.path.basename(f) != INHERITED_EVENTS_BASENAME]
    if not files:
        return []
    from tensorboard.backend.event_processing.event_accumulator import EventAccumulator

    by_step: Dict[int, float] = {}
    for path in files:
        try:
            acc = EventAccumulator(path, size_guidance={"scalars": 0})
            acc.Reload()
            if TB_LR_TAG not in acc.Tags().get("scalars", []):
                continue
            own = {int(pt.step): float(pt.value) for pt in acc.Scalars(TB_LR_TAG) if _within(int(pt.step), upto)}
        except Exception:  # noqa: BLE001 — a truncated / foreign event file contributes nothing
            continue
        if own:
            first = min(own)
            by_step = {s: v for s, v in by_step.items() if s < first}
            by_step.update(own)
    return [v for _, v in sorted(by_step.items()) if v > 0]


def _shape(row: Dict[str, Any]) -> Optional[tuple]:
    """`(batch_size, grad_accum_steps, n_epochs)` if the row states all three, else None."""
    bs, ga, ne = row.get("batch_size"), row.get("grad_accum_steps", 1), row.get("n_epochs")
    if bs is None or ne is None:
        return None
    try:
        return (int(bs), max(1, int(ga or 1)), int(ne))
    except (TypeError, ValueError):
        return None


def read_run(run_dir: str, upto: Optional[int] = None) -> Dict[str, Any]:
    """Everything `main.dose` knows about one run. Pure over the filesystem; unit-tested directly.

    `error` is set (and every numeric field left None) when the run states no usable row — a run
    that recorded nothing must read as UNKNOWN, never as a dose of 0.

    `upto` (`--upto`) reads the run as it stood at that step: only the rows (sidecars, history, TB
    points) at or before it, `num_timesteps` the last kept row's, and no run-level record (the
    recorded dose and the `metadata` source are the run's END, so they are not read under a cut).
    """
    out: Dict[str, Any] = {
        "run": os.path.basename(os.path.normpath(run_dir)), "dir": run_dir,
        "source": None, "shape_source": None, "n_lr": 0, "lr_median": None, "lr_min": None, "lr_max": None,
        "lr_last": None, "lr_changes": None, "lr_levels": None,
        "batch_size": None, "grad_accum_steps": None, "effective_batch": None, "n_epochs": None,
        "updates_per_env_step": None, "dose_rate": None, "shape_stable": None,
        "rollout_rows": None, "rollout_source": None, "optimizer_steps_per_epoch": None,
        "recorded_dose": None, "fork_lr": None, "lr_frozen": None, "num_timesteps": None,
        "error": None,
    }
    if not os.path.isdir(run_dir):
        out["error"] = "no such run directory"
        return out

    out["upto"] = upto
    rows = _sidecar_rows(run_dir, upto)
    source = "sidecars"
    if not rows:
        rows, source = _history_rows(run_dir, upto), "snapshot_history"
    meta = _read_json(os.path.join(run_dir, "metadata.json")) or {}
    if upto is not None and not rows:
        out["error"] = f"no checkpoint row at or before step {upto:,} (a run-level record cannot be cut)"
        return out
    if not rows and meta:
        # Last resort: the run-level record is ONE point. Reported as such (`n_lr` = 1), because a
        # median over one sample and a median over forty are different claims about the same run.
        rows, source = [meta], "metadata"
    shape_source = source
    # The checkpoint rows are the finest LR record when they exist. With the sidecars gone (groomed,
    # or the 2026-10-09 pre-Rustboro cleanup) the run's own TensorBoard curve is finer than the
    # capped `snapshot_history`, so it takes the LR over — the SHAPE still comes from `rows`.
    tb_lrs = _tb_lr_points(run_dir, upto) if source != "sidecars" else []

    # The RECORDED dose block, when the run is new enough to have written one. Reported beside the
    # derived numbers rather than instead of them: a recorded value and a derived one that disagree
    # is a finding, and only showing one of them hides it.
    dose = meta.get("dose") if isinstance(meta.get("dose"), dict) and upto is None else None
    if dose:
        out["recorded_dose"] = dose.get("dose_rate_now")
        out["fork_lr"] = dose.get("fork_lr")
        out["lr_frozen"] = dose.get("lr_frozen")
    # HOW FAR THE RUN TRAINED — the run-level `num_timesteps`, else the LAST row's. A dose is a
    # rate, so the steps it was applied for is the other half of the exposure; a run that recorded
    # neither reads None => `—`, never 0.
    steps = meta.get("num_timesteps") if upto is None else None
    if not isinstance(steps, (int, float)) and rows:
        steps = rows[-1].get("num_timesteps")
    if isinstance(steps, (int, float)):
        out["num_timesteps"] = int(steps)

    if tb_lrs:
        lrs, source = tb_lrs, "tb"
    else:
        lrs = [float(r["lr"]) for r in rows
               if isinstance(r.get("lr"), (int, float)) and float(r["lr"]) > 0]
        if not lrs:
            lrs = [float(r["current_lr"]) for r in rows
                   if isinstance(r.get("current_lr"), (int, float)) and float(r["current_lr"]) > 0]
    shapes = [sh for sh in (_shape(r) for r in rows) if sh is not None]
    if not lrs or not shapes:
        out["error"] = f"no lr/shape rows recorded ({source})"
        out["source"] = source
        out["shape_source"] = shape_source
        return out

    bs, ga, ne = shapes[-1]        # the LAST row's shape — see the module docstring
    rollout, rollout_source = _rollout_rows(rows, meta)
    ups = updates_per_env_step(batch_size=bs, grad_accum_steps=ga, n_epochs=ne, rollout_rows=rollout)
    # THE ADVANTAGE FILTER (gen3_adv_filter_v1): a filtered run steps on its KEPT rows only, so its update rate is
    # n_epochs x steps(kept rows) / rollout rows. Without the rollout's size that cannot be derived: an error, never
    # the unfiltered rate (which would overstate the dose by about 1 / fraction).
    adv_fraction = _adv_filter_fraction(rows, meta)
    kept = None
    if adv_fraction < 1.0:
        if not rollout:
            out["error"] = (f"the run trained with --adv-filter-fraction {adv_fraction:g} and records no rollout "
                            "size: its dose cannot be derived")
            out["source"] = source
            out["shape_source"] = shape_source
            return out
        kept = trained_rows(rollout, bs, adv_fraction)
        ups = float(ne) * optimizer_steps_per_epoch(rollout_rows=kept, batch_size=bs, grad_accum_steps=ga) / float(rollout)
    med = statistics.median(lrs)
    out.update({
        "source": source, "shape_source": shape_source, "n_lr": len(lrs), "lr_median": med,
        "lr_min": min(lrs), "lr_max": max(lrs), "lr_last": lrs[-1],
        "lr_changes": sum(1 for a, b in zip(lrs, lrs[1:]) if a != b), "lr_levels": len(set(lrs)),
        "batch_size": bs, "grad_accum_steps": ga, "effective_batch": effective_batch(bs, ga),
        "n_epochs": ne, "updates_per_env_step": ups, "dose_rate": med * ups,
        "shape_stable": len(set(shapes)) == 1,
        "rollout_rows": rollout, "rollout_source": rollout_source,
        "optimizer_steps_per_epoch": (optimizer_steps_per_epoch(rollout_rows=kept or rollout, batch_size=bs,
                                                                grad_accum_steps=ga) if rollout else None),
    })
    if kept is not None:
        out.update({"adv_filter_fraction": adv_fraction, "trained_rows_per_update": kept})
    return out


def _adv_filter_fraction(rows: List[Dict[str, Any]], meta: Dict[str, Any]) -> float:
    """The run's recorded `--adv-filter-fraction`: the LAST row's ``dose`` block, else the run-level ``dose`` block,
    else ``cli_args``; 1.0 (off) when none records one, which is every run from before the flag."""
    last = rows[-1] if rows else {}
    blocks = [last.get("dose"), meta.get("dose"), meta.get("cli_args")]
    for b in blocks:
        v = b.get("adv_filter_fraction") if isinstance(b, dict) else None
        if isinstance(v, (int, float)) and not isinstance(v, bool) and 0.0 < float(v) <= 1.0:
            return float(v)
    return 1.0


def _rollout_rows(rows: List[Dict[str, Any]], meta: Dict[str, Any]) -> tuple:
    """``(rows per update, where it came from)`` — K10(c): a ragged last step is a FULL optimizer step,
    so the dose needs the rollout size. The LAST row's recorded ``dose.rollout_rows`` first (every
    save from 2026-09-30); else its ``n_steps`` x the ``--n-envs`` the run's ``original_command``
    names; else ``(None, None)`` — the old ``n_epochs / effective_batch``, exact only when the rollout
    divides by the effective batch, and the table flags it."""
    import re

    last = rows[-1] if rows else {}
    rec = (last.get("dose") or {}).get("rollout_rows") if isinstance(last.get("dose"), dict) else None
    if isinstance(rec, (int, float)) and rec > 0:
        return int(rec), "recorded"
    n_steps = last.get("n_steps")
    m = re.search(r"--n-envs[= ](\d+)", str(meta.get("original_command") or ""))
    if isinstance(n_steps, (int, float)) and n_steps > 0 and m:
        return int(n_steps) * int(m.group(1)), "n_steps x original_command --n-envs"
    return None, None


def _fmt(value: Any, spec: str = "") -> str:
    return "—" if value is None else (format(value, spec) if spec else str(value))


def render(rows: List[Dict[str, Any]], reference: Optional[Dict[str, Any]],
           markdown: bool = False) -> str:
    """The table. `reference` is a `read_run` result; its own row shows a ratio of 1.00x."""
    ref_dose = (reference or {}).get("dose_rate")
    header = ["run", "steps", "eff.batch", "epochs", "lr_median", "lr_last", "updates/step", "dose_rate",
              "vs ref"]
    body = []
    for r in rows:
        ratio = ("—" if (ref_dose in (None, 0) or r.get("dose_rate") is None)
                 else f"{r['dose_rate'] / ref_dose:.2f}x")
        flags = []
        if r.get("shape_stable") is False:
            flags.append("SHAPE MOVED")
        if r.get("lr_frozen"):
            flags.append("FROZEN")
        if r.get("dose_rate") is not None and not r.get("rollout_rows"):
            flags.append("ROWS UNKNOWN: assumes the rollout divides by the effective batch")
        src = r.get("source")
        if r.get("dose_rate") is not None and src and src != "sidecars":
            # Not the per-checkpoint sidecar median: say which record the LR median came from, so a
            # reader never takes a TB-curve or a capped-history reading for the sidecar statistic.
            capped = "" if src in FULL_RESOLUTION_SOURCES else ", CAPPED/ONE-POINT"
            flags.append(f"lr from {src} ({r.get('n_lr')} pts{capped})")
        if r.get("lr_changes"):
            flags.append(f"LR ADAPTED: {r['lr_changes']} changes, {r['lr_levels']} levels")
        if r.get("fork_lr") is not None:
            flags.append(f"pinned {r['fork_lr']:.2e}")
        if r.get("error"):
            flags.append(r["error"])
        name = r["run"] + (f"  [{'; '.join(flags)}]" if flags else "")
        body.append([
            name,
            _fmt(r.get("num_timesteps"), ","),
            _fmt(r.get("effective_batch"), ","),
            _fmt(r.get("n_epochs")),
            _fmt(r.get("lr_median"), ".4g"),
            _fmt(r.get("lr_last"), ".4g"),
            _fmt(r.get("updates_per_env_step"), ".4g"),
            _fmt(r.get("dose_rate"), ".4g"),
            ratio,
        ])
    if markdown:
        out = ["| " + " | ".join(header) + " |",
               "|" + "|".join("---" for _ in header) + "|"]
        out += ["| " + " | ".join(c) for c in ([*b, ""] for b in body)]
        return "\n".join(out + _adapted_note(rows, "\n"))
    widths = [max(len(header[i]), *(len(b[i]) for b in body)) if body else len(header[i])
              for i in range(len(header))]
    lines = ["  ".join(h.ljust(w) for h, w in zip(header, widths)),
             "  ".join("-" * w for w in widths)]
    lines += ["  ".join(c.ljust(w) for c, w in zip(b, widths)) for b in body]
    return "\n".join(lines + _adapted_note(rows, ""))


#: Printed under the table when any run's LR changed within the run (``lr_changes`` > 0).
ADAPTED_NOTE = ("note: lr_median (and so dose_rate) is a whole-run median of an LR that CHANGED within the run (LR "
                "ADAPTED): it is not matched across runs whose LR adapts, since two seeds of one recipe step down at "
                "different steps. Compare lr_last, or read both at one step with --upto.")


def _adapted_note(rows: List[Dict[str, Any]], lead: str) -> List[str]:
    return [lead + ADAPTED_NOTE] if any(r.get("lr_changes") for r in rows) else []


def _resolve(name: str) -> str:
    """A run dir, or a bare run NAME resolved against the main checkout's `models/`.

    `models/` is not committed and exists only in the MAIN checkout, so a worktree must reach across
    (`utils.paths.main_models_dir`). A name that resolves nowhere is returned unchanged and
    `read_run` reports it as missing — a resolver that guessed would be worse than one that says so.
    """
    if os.path.isdir(name):
        return name
    from utils.paths import main_models_dir
    root = main_models_dir()
    if root is not None and os.path.isdir(os.path.join(root, name)):
        return os.path.join(root, name)
    return name


def main(argv: Optional[List[str]] = None) -> int:
    ap = argparse.ArgumentParser(
        prog="python -m main.dose", description=__doc__,
        formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("runs", nargs="+", help="run dirs (or bare run names under models/)")
    ap.add_argument("--reference", default=None,
                    help=f"run to take the ratio against (default: {DEFAULT_REFERENCE} if present; "
                         f"'none' to omit the column)")
    ap.add_argument("--md", action="store_true", help="emit a markdown table")
    ap.add_argument("--json", action="store_true", help="emit the raw rows as JSON")
    ap.add_argument("--upto", type=int, default=None,
                    help="read each run as it stood at this step: only its rows at or before it")
    args = ap.parse_args(argv)

    rows = [read_run(_resolve(r), args.upto) for r in args.runs]

    reference = None
    if args.reference != "none":
        ref_name = args.reference or DEFAULT_REFERENCE
        ref_dir = _resolve(ref_name)
        if os.path.isdir(ref_dir):
            reference = read_run(ref_dir, args.upto)
        elif args.reference:
            print(f"[dose] reference {ref_name!r} not found — omitting the ratio column",
                  file=sys.stderr)

    if args.json:
        print(json.dumps({"runs": rows, "reference": reference}, indent=2))
        return 0
    if reference is not None:
        print(f"reference: {reference['run']}  dose_rate={_fmt(reference.get('dose_rate'), '.4g')}")
    print(render(rows, reference, markdown=args.md))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
