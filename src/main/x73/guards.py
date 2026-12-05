"""X73's VOID guards (PREREG §9), read on ONE finished fork. Read-only on the run dir and the job dir.

    python -m main.x73.guards fork --seed 7351 --launcher-log L --rc N --dry-run D [--out G/<run>.guards.json]

``L`` is the launcher's own log of that fork's launch (what the chain captured), ``N`` the launcher's exit code and
``D`` the transcript of the launcher's ``--dry-run`` the chain ran before that launch (§13 step 2). All three are
the CHAIN's records: this reader cannot see them otherwise, so a missing one is a usage error, never a pass.

**One record a fork**: every guard of §9's list with ``PASS`` or ``VOID`` and what was read, ``void`` (any guard
VOID), and the sha256 of the ``final_model.zip`` that was judged (§13 step 5). The cross's plan
(:func:`main.x73.cross.guard_problems`) requires it at ``<guards dir>/<run>.guards.json`` (:func:`record_path`)
with ``void`` false and that same sha256. **A VOID is a HOLD** (§9): this reader relaunches nothing.

The guards, in §9's order (a guard that cannot be read is VOID, never a pass):

* ``finished``: the launcher's exit code 0; its ``Last step`` at or past the pair's target; ``final_model.zip``;
  the newest checkpoint within 98,304 steps (one rollout) of the last step and not past it.
* ``k9b``: K9(b) PASS over the fork's OWN rows. **The judge is the X35 kit's** (``main.x35.batch.k9b_read``, the
  function behind ``python -m main.x35.kit k9b --run-dir``): it cuts at the fork step. ``main.b1.look check-run``
  is NOT a fork's judge: it names a BOUNDARY-1 arm's run, wants a FRESH lineage and a pin entry from step 0, and
  answers ``ok: false`` (exit 3) on any fork (executed on a stand-in fork built from ``rb_b1c_s5101``'s real rows,
  2026-12-01: both readers judged the same 507 own rows PASS; only the kit's exit was 0). Beyond the kit's read,
  the full child log must exist, and its non-finite FATAL line is looked for in every rotation of it.
* ``pin``: the launcher log names the pin and no other; ``pin_history`` is ONE entry at it.
* ``parent``: the dry run's role line (``FORK of <the parent's run dir>``), the lineage record (in the record
  guard below) and ``main.sidecar_audit`` (no pin split, no sidecar off the run's pin).
* ``pool_seed``: the post-spawn pool-seed record: schema 2, seeded from the parent's run at the parent final's
  step, no later snapshot, and the startup line ``[step filter <= N: ...]`` agreeing.
* ``lever``: swap: §4.3's banner (the expected line, none of its VOID strings) and ``magnet/refreshes`` at least
  nine in total over the fork's own points (summed across process restarts: the counter restarts at 0); unchanged: NO ``[MAGNET]`` line and the hyperparameter table's ``ent_coef``
  row at 0.0125 and nowhere else. The lever's RECORD halves are in the record guard.
* ``record``: :func:`main.x73.forks.record_problems` (the final, the magnet sidecar or its absence, ``ent_coef``
  twice, the magnet's two config fields, the lineage's parent, sha256 and step, the pair's target as the typed
  ``--steps``, the seed and run name).
* ``dose``: ``main.dose`` reads 10 epochs and an effective batch of 65,536.

REPORTED beside them, never a guard: how ``original_command`` differs from §4.1's argv, the fork's ``lr_median``
and ``lr_last`` (§6.4's ``LR-SPLIT`` is the read's), ``torch_version`` and ``init_num_threads``.

Exit codes: 0 no guard is VOID · 3 VOID (a HOLD) · 2 usage (a missing input, an unknown seed).
"""
from __future__ import annotations

import argparse
import datetime as _dt
import json
import os
import re
import sys
from pathlib import Path
from typing import Any, Callable, Dict, List, Optional, Sequence, Tuple

from main.x73 import forks as F
from utils.hashing import sha256_file

SCHEMA = "x73_void_guards_v1"
PASS, VOID = "PASS", "VOID"
#: one rollout: the newest checkpoint is within it of the last step [PREREG §9]
ONE_ROLLOUT = 98_304
#: §4.3's banner: the line ``magnet.attach`` prints, and the strings that VOID a swap launch
BANNER_EXPECT = "beside the entropy bonus (ent_coef 0; the KL's own entropy part adds 0.05 to that weight)"
BANNER_VOID = ("ent_coef   | 0.05 ", "ent_coef   | 0.0125 ", "ent_coef   | 0.1 ", "[ModelVersion] FATAL")
MAGNET_LINE = "[MAGNET]"
#: the hyperparameter table's row an unchanged fork must show [PREREG §4.3], and any row of that table
CTL_ROW = "ent_coef   | 0.0125 "
ENT_ROW = re.compile(r"ent_coef   \| (\S+)")
REFRESH_TAG = "magnet/refreshes"
MIN_REFRESHES = 9               # [PREREG §9]
N_EPOCHS, EFFECTIVE_BATCH = 10, 65_536
POOL_SEED_SCHEMA = 2
FILTER_RE = re.compile(r"\[step filter <= (\d+): ")
GUARDS = ("finished", "k9b", "pin", "parent", "pool_seed", "lever", "record", "dose")
EXIT_OK, EXIT_USAGE, EXIT_VOID = 0, 2, 3

Check = Tuple[List[str], Dict[str, Any]]


def record_path(guards_dir: Path, run: str) -> Path:
    """Where the cross's plan looks for a fork's record."""
    return Path(guards_dir) / f"{run}.guards.json"


def _text(path: Path) -> str:
    return Path(path).read_text(encoding="utf-8", errors="replace")


def child_logs(run_dir: Path) -> List[Path]:
    """The child's full log and every rotation beside it (``.1`` ...)."""
    live = Path(run_dir) / "launcher_child.full.log"
    return [p for p in [live, *sorted(Path(run_dir).glob(live.name + ".*"))] if p.is_file()]


def _lines(paths: Sequence[Path]) -> List[str]:
    out: List[str] = []
    for p in paths:
        with open(p, encoding="utf-8", errors="replace") as f:
            out.extend(f)
    return out


# ------------------------------------------------------------------------------------------------------ the guards
def finished(run_dir: Path, parent: F.Parent, rc: int, launcher_log: Path) -> Check:
    from main.ops.arm_chain import armend

    summ = armend.parse_launcher_log(_text(launcher_log))
    ckpts = armend.checkpoint_steps(str(run_dir))
    newest = ckpts[-1] if ckpts else None
    last = summ.last_step
    probs: List[str] = []
    if rc != 0:
        probs.append(f"the launcher exited {rc}, not 0")
    if last is None or last < parent.target:
        probs.append(f"Last step {last if last is None else format(last, ',')} is short of the target "
                     f"{parent.target:,}")
    if not (Path(run_dir) / "final_model.zip").is_file():
        probs.append("final_model.zip ABSENT")
    if last is not None and (newest is None or not 0 <= last - newest <= ONE_ROLLOUT):
        probs.append(f"the newest checkpoint {newest} is not within {ONE_ROLLOUT:,} steps of the last step {last:,}")
    return probs, {"launcher_rc": rc, "last_step": last, "target": parent.target, "newest_checkpoint": newest,
                   "restarts": summ.restarts}


def k9b(run_dir: Path, reader: Optional[Callable[[str], Any]] = None) -> Check:
    """K9(b) over the fork's own rows: the X35 kit's read, the full child log present, no FATAL in any rotation."""
    from main.x35 import batch as B

    got = (reader or B.k9b_read)(str(run_dir)).as_dict()
    logs = child_logs(run_dir)
    live = (Path(run_dir) / "launcher_child.full.log").is_file()
    fatal = [p.name for p in logs if any(B.K9B_NONFINITE_LINE in ln for ln in _lines([p]))]
    probs: List[str] = []
    if got["verdict"] != B.PASS:
        probs.append(f"K9(b) is {got['verdict']}, not PASS: {'; '.join([*got['fires'], *got['reasons']])}")
    if not live:
        probs.append("no launcher_child.full.log: the child's non-finite FATAL cannot be excluded")
    if fatal:
        probs.append(f"the child log carries '{B.K9B_NONFINITE_LINE}' ({', '.join(fatal)})")
    return probs, {"judge": "main.x35.batch.k9b_read (python -m main.x35.kit k9b --run-dir)", "k9b": got,
                   "child_logs": [p.name for p in logs]}


def pin(run_dir: Path, launcher_log: Path) -> Check:
    from main.ops.arm_chain import armend

    named = armend.parse_launcher_log(_text(launcher_log)).pins
    md = F._json(Path(run_dir) / "metadata.json")
    hist = md.get("pin_history")
    pins = [e.get("git_hash") if isinstance(e, dict) else None for e in hist] if isinstance(hist, list) else []
    probs: List[str] = []
    if named != [F.PIN]:
        probs.append(f"the launcher log names pin(s) {[p[:8] for p in named] or 'none'}, not {F.PIN[:8]} only")
    if pins != [F.PIN]:
        probs.append(f"pin_history holds {[str(p)[:8] for p in pins] or 'nothing'}, not ONE entry at {F.PIN[:8]}")
    return probs, {"launcher_log_pins": named, "pin_history": pins}


def parent(run_dir: Path, par: F.Parent, dry_run: Path) -> Check:
    from main import sidecar_audit

    want = f"FORK of {Path(par.path).parent}"
    roles = [m.group(1) for m in (re.match(r"^\s*role\s*:\s*(.*?)\s*$", ln) for ln in _text(dry_run).splitlines())
             if m]
    audit = sidecar_audit.audit_run(str(run_dir))
    probs: List[str] = []
    if roles != [want]:
        probs.append(f"the dry run's role line(s) {roles or 'none'} is not {want!r}")
    if audit["pin_split"] or audit["n_mismatched"] or audit["git_hash"] != F.PIN:
        probs.append(f"main.sidecar_audit: run hash {str(audit['git_hash'])[:8]}, pin split {audit['pin_split']}, "
                     f"{audit['n_mismatched']} of {audit['n_sidecars']} sidecar(s) off the run's pin")
    return probs, {"dry_run_role": roles, "sidecars": audit["n_sidecars"], "sidecars_off_pin": audit["n_mismatched"]}


def pool_seed(run_dir: Path, par: F.Parent, launcher_log: Path) -> Check:
    from agents.training.pool_seed import SEED_RECORD_FILE, pool_dir_for, snapshot_step

    path = Path(pool_dir_for(str(run_dir))) / SEED_RECORD_FILE
    try:
        rec = F._json(path)
    except F.ForksError as exc:
        return [str(exc)], {}
    fs, names = rec.get("fork_step"), rec.get("snapshots") or []
    probs: List[str] = []
    if rec.get("schema") != POOL_SEED_SCHEMA:
        probs.append(f"pool_seed.json schema {rec.get('schema')!r} != {POOL_SEED_SCHEMA}")
    if rec.get("parent_run_name") != par.run:
        probs.append(f"seeded from {rec.get('parent_run_name')!r}, not {par.run}")
    if fs is None:
        probs.append("fork_step is NULL (seeded UNFILTERED)")
    else:
        if fs != par.step:
            probs.append(f"fork_step {fs} != the parent final's step {par.step}")
        late = [n for n in names if (st := snapshot_step(n)) is None or st > int(fs)]
        if late:
            probs.append(f"seeded snapshot(s) later than fork_step {fs} (or unnamed): {late[:4]}")
    text = _text(launcher_log) + "".join(_lines(child_logs(run_dir)))
    filters = [int(n) for n in FILTER_RE.findall(text)]
    if "step filter OFF" in text:
        probs.append("the startup line says the step filter is OFF")
    if not filters:
        probs.append("no startup '[step filter <= N: ...]' line in the launcher log or the child log")
    elif fs is not None and set(filters) != {int(fs)}:
        probs.append(f"the startup line's step filter {sorted(set(filters))} != the record's fork_step {fs}")
    return probs, {"fork_step": fs, "parent_run_name": rec.get("parent_run_name"), "n_snapshots": len(names),
                   "startup_filter": sorted(set(filters))}


def refreshes(run_dir: Path) -> Tuple[Optional[int], int]:
    """``(the fork's real refresh total, how many points)`` over its OWN points (the inherited prefix is cut at the
    lineage record's fork step); ``(None, 0)`` with no point (absence is not a zero). The counter restarts at 0
    with every process, so the total is :func:`agents.training.magnet.refresh_count` (the sum of each process's
    highest value), never the maximum; it raises ``ValueError`` on a series it cannot account for."""
    from agents.training.magnet import refresh_count
    from main.ops.run_ref import scalar_events

    try:
        ev = scalar_events(Path(run_dir), [REFRESH_TAG]).get(REFRESH_TAG, [])
    except SystemExit:                      # an unknown fork boundary: scalar_events refuses rather than guess
        return None, 0
    return (refresh_count([(int(e.step), float(e.value)) for e in ev]), len(ev)) if ev else (None, 0)


def lever(run_dir: Path, seed: int, launcher_log: Path) -> Check:
    lines = _text(launcher_log).splitlines() + _lines(child_logs(run_dir))
    magnet = [ln.strip()[:160] for ln in lines if MAGNET_LINE in ln]
    rows = sorted({m.group(1) for m in (ENT_ROW.search(ln) for ln in lines) if m})
    probs: List[str] = []
    facts: Dict[str, Any] = {"magnet_lines": len(magnet), "ent_coef_rows": rows}
    if F.arm_of(seed) == F.SWAP:
        hit = next(((v, ln.strip()[:160]) for ln in lines for v in BANNER_VOID if v in ln), None)
        if hit is not None:
            probs.append(f"a VOID string of §4.3: {hit[0]!r} in {hit[1]!r}")
        if not any(BANNER_EXPECT in ln for ln in lines):
            probs.append("no §4.3 banner line (the magnet beside ent_coef 0)")
        try:
            top, n = refreshes(run_dir)
        except ValueError as e:
            top, n = None, 0
            probs.append(str(e))
        else:
            if top is None or top < MIN_REFRESHES:
                probs.append(f"{REFRESH_TAG} totalled {top!r} over {n} own point(s); at least {MIN_REFRESHES} are owed")
        facts.update(magnet_refreshes=top, refresh_points=n)
    else:
        if magnet:
            probs.append(f"a {MAGNET_LINE} line on an unchanged fork: {magnet[0]!r}")
        if not any(CTL_ROW in ln for ln in lines) or rows != ["0.0125"]:
            probs.append(f"the hyperparameter table's ent_coef row(s) read {rows or 'none'}, not 0.0125 only")
    return probs, facts


def dose(run_dir: Path) -> Check:
    from main import dose as D

    got = D.read_run(str(run_dir))
    probs: List[str] = []
    if got.get("error"):
        probs.append(f"main.dose: {got['error']}")
    elif (got["n_epochs"], got["effective_batch"]) != (N_EPOCHS, EFFECTIVE_BATCH) or not got["shape_stable"]:
        probs.append(f"main.dose reads {got['n_epochs']} epochs, effective batch {got['effective_batch']} "
                     f"(stable: {got['shape_stable']}), not {N_EPOCHS} and {EFFECTIVE_BATCH:,}")
    return probs, {k: got.get(k) for k in ("n_epochs", "effective_batch", "lr_median", "lr_last", "source",
                                           "num_timesteps")}


# ------------------------------------------------------------------------------------------------------ the record
def judge(seed: int, launcher_log: Path, rc: int, dry_run: Path, *, models_dir: Optional[Path] = None,
          marker_dir: Optional[Path] = None, now: Optional[_dt.datetime] = None,
          k9b_reader: Optional[Callable[[str], Any]] = None) -> Dict[str, Any]:
    """§9's VOID list on the fork of ``seed``: the record (module docstring). A guard that raises is VOID with the
    error as its problem. :class:`main.x73.forks.ForksError` when the PARENT does not verify (a HOLD of its own)."""
    run = F.run_name(seed)
    par = F.load_parent(F.parent_index(seed), models_dir=models_dir, marker_dir=marker_dir)
    d = F._models(models_dir) / run
    checks: Dict[str, Callable[[], Check]] = {
        "finished": lambda: finished(d, par, rc, launcher_log), "k9b": lambda: k9b(d, k9b_reader),
        "pin": lambda: pin(d, launcher_log), "parent": lambda: parent(d, par, dry_run),
        "pool_seed": lambda: pool_seed(d, par, launcher_log), "lever": lambda: lever(d, seed, launcher_log),
        "record": lambda: (F.record_problems(d, seed, par), {}), "dose": lambda: dose(d)}
    guards: List[Dict[str, Any]] = []
    for name in GUARDS:
        try:
            probs, facts = checks[name]() if d.is_dir() else ([f"no run dir {d}"], {})
        except Exception as exc:  # noqa: BLE001  (a guard that cannot be read is VOID, never a pass)
            probs, facts = [f"the guard could not be read ({type(exc).__name__}: {str(exc)[:300]})"], {}
        guards.append({"guard": name, "status": VOID if probs else PASS, "problems": probs, **facts})
    final = d / "final_model.zip"
    md = F._dict(json.loads(_text(d / "metadata.json"))) if (d / "metadata.json").is_file() else {}
    stamp = (now or _dt.datetime.now(_dt.timezone.utc)).isoformat(timespec="seconds")
    return {"schema": SCHEMA, "registration": F.PREREG, "run": run, "seed": seed, "arm": F.arm_of(seed),
            "pin": F.PIN, "parent": {"run": par.run, "sha256": par.sha256, "step": par.step, "tag": par.tag},
            "target": par.target, "void": any(g["status"] == VOID for g in guards),
            "void_guards": [g["guard"] for g in guards if g["status"] == VOID],
            "final_sha256": sha256_file(final) if final.is_file() else None, "guards": guards,
            "reported": {"argv_differs": F.argv_differs(d, seed, par) if d.is_dir() else None,
                         "torch_version": md.get("torch_version"), "init_num_threads": md.get("init_num_threads")},
            "inputs": {"launcher_log": str(launcher_log), "launcher_rc": rc, "dry_run": str(dry_run),
                       "run_dir": str(d)},
            "read_at": stamp}


def main(argv: Optional[Sequence[str]] = None) -> int:
    ap = argparse.ArgumentParser(prog="python -m main.x73.guards", description=(__doc__ or "").split("\n\n")[0])
    sub = ap.add_subparsers(dest="cmd", required=True)
    p = sub.add_parser("fork", help="§9's VOID list on one finished fork; exit 3 = a VOID (a HOLD)")
    p.add_argument("--seed", type=int, required=True)
    p.add_argument("--launcher-log", required=True, help="the launcher's log of this fork's launch")
    p.add_argument("--rc", type=int, required=True, help="the launcher's exit code")
    p.add_argument("--dry-run", required=True, help="the launcher --dry-run transcript taken before this launch")
    p.add_argument("--models-dir", default=None, help="default: the run archive (models/)")
    p.add_argument("--marker-dir", default=None, help=f"default: {F.MARKERS}")
    p.add_argument("--out", default=None, help="also write the record here (replaced atomically); the cross's plan "
                                               "reads <guards dir>/<run>.guards.json")
    a = ap.parse_args(argv)
    try:
        F.arm_of(a.seed)
        for name in ("launcher_log", "dry_run"):
            if not Path(getattr(a, name)).is_file():
                raise F.ForksError(f"--{name.replace('_', '-')} {getattr(a, name)}: no such file")
    except F.ForksError as exc:
        print(f"USAGE: {exc}", file=sys.stderr)
        return EXIT_USAGE
    try:
        rec = judge(a.seed, Path(a.launcher_log), a.rc, Path(a.dry_run),
                    models_dir=Path(a.models_dir) if a.models_dir else None,
                    marker_dir=Path(a.marker_dir) if a.marker_dir else None)
    except F.ForksError as exc:
        print(f"HOLD (the parent does not verify; no guard was read): {exc}", file=sys.stderr)
        return EXIT_VOID
    text = json.dumps(rec, indent=1, default=str)
    if a.out:
        out = Path(a.out)
        out.parent.mkdir(parents=True, exist_ok=True)
        tmp = out.with_name(out.name + f".tmp{os.getpid()}")
        tmp.write_text(text + "\n", encoding="utf-8")
        os.replace(tmp, out)
    print(text)
    return EXIT_VOID if rec["void"] else EXIT_OK


if __name__ == "__main__":
    sys.exit(main())
