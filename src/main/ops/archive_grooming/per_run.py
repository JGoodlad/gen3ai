"""The per-run thin's pieces that are not the F22 checkpoint rule: the model graph it protects, the snapshot-pool drop
(``--thin-run RUN --drop-snapshots``), the hardlink-aware byte accounting, and the per-checkpoint magnet sidecars
(``checkpoint_N_steps.magnet.pt``: weights, so they go with their zip — :func:`plan_weight_sidecars`).

**The snapshot drop is the tiered planner's rule, per run** (``tiers.snapshots_verdict`` + ``tiers.plan_snapshots``,
``models_retention_policy.md`` §5): the pool goes WHOLE unless some run forks this one (a fork auto-seeds its parent's
pool) or a script names the run. "A script" here is a committed one (the tiered rule) or one under the named-checkpoint
scan's home roots (``named_refs.HOME_ROOTS``: chain scripts, job scripts). A pool a reference NAMES
(``named_refs.pool_protection``) and a pool holding a file the baseline registry names are kept as well.

**Freed bytes are counted by ALLOCATION** (2026-11-28 reclaim, FINDING F1): a checkpoint zip is often hardlinked to a
``snapshots/`` file or ``final_model.zip``, and deleting one name of an inode frees nothing while another name stays.
:func:`allocated_freed` counts an inode's blocks once, and only when every one of its names is in the deletion set.
"""

from __future__ import annotations

import json
import os
import re
from typing import Iterable

from main.ops.archive_grooming import named_refs, tiers


def model_graph(models_dir: str, lineage_refs) -> dict:
    """``tiers.build_model_graph`` over every run's ``metadata.json`` (lineage + ``original_command``). A run sidecar
    that exists but cannot be read or parsed FAILS (``named_refs.ScanFailed``): who forks from what cannot be known."""
    try:
        names = sorted(os.listdir(models_dir))
    except OSError as exc:
        raise named_refs.ScanFailed(f"cannot list {models_dir}: {exc}") from exc
    runs: dict = {}
    for n in names:
        run_dir = os.path.join(models_dir, n)
        if not os.path.isdir(run_dir):
            continue
        p = os.path.join(run_dir, "metadata.json")
        meta: dict = {}
        if os.path.isfile(p):
            try:
                with open(p) as fh:
                    meta = json.load(fh)
            except (OSError, ValueError) as exc:
                raise named_refs.ScanFailed(f"{p} is unreadable ({exc}): who forks from what cannot be read") from exc
            if not isinstance(meta, dict):
                raise named_refs.ScanFailed(f"{p} is not a JSON object: who forks from what cannot be read")
        runs[n] = {"run_dir": run_dir, "_metadata": meta, "lineage_refs": lineage_refs(meta.get("lineage") or {})}
    return tiers.build_model_graph(runs)


def plan_run_snapshots(run_dir: str, graph: dict, scan: dict) -> dict:
    """The pool decision for ONE run: ``tiers.plan_snapshots``' dict (``action`` keep / delete / absent, ``reason``),
    plus ``files`` (every path the drop would remove, for the byte accounting)."""
    name = os.path.basename(os.path.normpath(run_dir))
    keep, reason = tiers.snapshots_verdict(name, graph, {"by_run": {name: scan["scripts"].get(name, [])}})
    pool = os.path.join(run_dir, tiers.SNAPSHOT_DIR)
    entries = sorted(os.listdir(pool)) if os.path.isdir(pool) else []
    named = named_refs.pool_protection(scan, name, entries)
    if not keep and named:
        keep, reason = True, f"KEPT — {named}"
    based = [r for r in tiers.baseline_protected().get(name, []) if r.split("/")[0] == tiers.SNAPSHOT_DIR]
    if not keep and based:
        keep, reason = True, f"KEPT — the baseline registry names {', '.join(based[:3])}"
    out = tiers.plan_snapshots(run_dir, keep, reason)
    out["files"] = []
    if out["action"] == "delete":
        if os.path.islink(pool):
            out.update(action="keep", reason="KEPT — snapshots/ is a symlink (never followed or deleted)", delete=[])
        else:
            for d, _dirs, files in os.walk(pool):
                out["files"] += [os.path.join(d, f) for f in sorted(files)]
    return out


def allocated_freed(paths: Iterable[str]) -> dict:
    """``{apparent, freed, n_files, n_inodes_still_linked, bytes_still_linked}`` for deleting exactly ``paths``.

    ``apparent`` is the per-name size sum (what ``ls`` adds up); ``freed`` counts each inode's allocated blocks once,
    and only when all of its links are among ``paths``. An inode some other name keeps alive frees nothing; it is
    counted in ``bytes_still_linked``.
    """
    by_ino: dict = {}
    apparent = 0
    n = 0
    for p in sorted(set(paths)):
        st = os.lstat(p)
        n += 1
        apparent += st.st_size
        slot = by_ino.setdefault((st.st_dev, st.st_ino), [st, 0])
        slot[1] += 1
    freed = still = n_still = 0
    for st, k in by_ino.values():
        if k >= st.st_nlink:
            freed += st.st_blocks * 512
        else:
            n_still += 1
            still += st.st_blocks * 512
    return {"apparent": apparent, "freed": freed, "n_files": n, "n_inodes_still_linked": n_still,
            "bytes_still_linked": still}


# ------------------------------------------------- per-checkpoint weight sidecars ----

#: ``agents.training.magnet.SIDECAR_SUFFIX``, spelled here because importing it loads torch (a test holds them equal).
MAGNET_SIDECAR_SUFFIX = ".magnet.pt"
_WEIGHT_SIDECAR_RE = re.compile(r"^(checkpoint_\d+_steps)" + re.escape(MAGNET_SIDECAR_SUFFIX) + "$")
KEEP_WITH_ZIP = "magnet sidecar of a kept checkpoint"
KEEP_LATEST_SIDECAR = "magnet sidecar of the latest.txt pin"


def weight_sidecar_zip(name: str) -> "str | None":
    """The checkpoint zip a ``checkpoint_N_steps.magnet.pt`` belongs to (a resume of that zip, and nothing else, reads
    it: ``agents.training.magnet.sidecar_path``), or ``None`` for any other name."""
    m = _WEIGHT_SIDECAR_RE.match(name)
    return f"{m.group(1)}.zip" if m else None


def latest_pin_name(run_dir: str) -> "str | None":
    """The bare filename ``latest.txt`` names (``None`` when there is no ``latest.txt``)."""
    try:
        with open(os.path.join(run_dir, "latest.txt")) as fh:
            return os.path.basename(fh.read().strip()) or None
    except OSError:
        return None


def plan_weight_sidecars(names: Iterable[str], zip_delete: Iterable[str],
                         pin: "str | None") -> "tuple[dict[str, str], list[str]]":
    """``(keep: name -> reason, delete)`` for the magnet sidecars among ``names`` (the ``checkpoints/`` listing).

    A sidecar goes exactly when its zip goes: with a zip this plan deletes, or as an ORPHAN whose zip an earlier pass
    removed. It stays while its zip stays, and the sidecar of the checkpoint ``latest.txt`` names always stays."""
    present, doomed = set(names), set(zip_delete)
    keep: "dict[str, str]" = {}
    delete: "list[str]" = []
    for n in sorted(present):
        z = weight_sidecar_zip(n)
        if z is None:
            continue
        if z == pin:
            keep[n] = KEEP_LATEST_SIDECAR
        elif z in present and z not in doomed:
            keep[n] = KEEP_WITH_ZIP
        else:
            delete.append(n)
    return keep, delete


def weight_sidecar_refusal(run_dir: str, name: str, zip_delete: Iterable[str]) -> "str | None":
    """The EXECUTION-TIME re-check, on the disk as it is now: why ``checkpoints/<name>`` may not be deleted as a
    sidecar, or ``None``."""
    z = weight_sidecar_zip(name)
    if z is None:
        return f"{name} is not a per-checkpoint magnet sidecar"
    if z == latest_pin_name(run_dir):
        return f"{name} is the sidecar of the checkpoint latest.txt names"
    if z not in set(zip_delete) and os.path.lexists(os.path.join(run_dir, "checkpoints", z)):
        return f"{name}: its checkpoint {z} exists and is kept"
    return None
