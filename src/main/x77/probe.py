"""X77's EXPLOITABILITY PROBE at an EIGHTH target, with the seven-target fallback (PREREG §10): :mod:`main.x72.probe`
under X77's probe spec, which §10's pooling RULE chooses.

    python -m main.x77.probe card --round K [--dry-run]      # the two responders' launch lines (and their dry runs)
    python -m main.x77.probe record-check --seed 7111        # X71's G6 on a responder's record (also 7112)
    python -m main.x77.probe pooling                         # §10's rule on the repository NOW; writes nothing
    python -m main.x77.probe plan --round K                  # the read's files, judged, and the pooling now
    python -m main.x77.probe drive --round K --play-dir <checkout at X71's play commit> --work-dir W

K is the READ round the stop decision names (PREREG §6.3: ``x77_rule.py decide-round`` / ``floor-stop``'s
``next.read_round``), which this tool cannot see: the CALLER passes it. **K is 4..8**: a read round below 4 plays
no probe (PREREG §10, §16 step 7; ``x77_rule.MIN_READ_ROUND``), and ``argv``, ``card``, ``plan`` and ``drive``
refuse one. The new target is tag ``end3``: the round-K ARCHIVE COPY of lineage 1 (seed 7391, the lowest, chosen at
registration); its responders are ``rb_x35_x71_end3_s7111`` / ``s7112``, X71's argv at pin ``9e97cad5``. The read
plays three cells (the target against itself 8,000 games, each responder's final against it 4,000) in X71's reader
regime at X71's play commit, ``D = L(end3) - L(c0)``, X71's classes with rule 8 at 0.05 pp. The verdict is
``W/x77_probe_verdict.json``, written once, in the shared code's shape: ``x77_rule.py verdict`` takes the FILE and
itself refuses one that is not X77's probe of the read final (schema, prereg, ``plan.tag``, ``plan.rehearsal``,
``round``, ``plan.round``, ``plan.target_sha256`` against the amendment's ``slots_K<K>.json``).

**How many targets are pooled is §10's RULE, never a flag** (:func:`pooling`). X76's probe was unread at the
registration, so its verdict has no path or sha256 this module could pin as :mod:`main.x76.probe` pins X74's; the
tool FINDS it:

* **Discovery.** The files committed on the LOCAL ``main`` branch under X76's measurement directory are listed
  (``git ls-tree`` / ``git show`` on ``refs/heads/main``, as ``main.x76.slots mark`` reads ``main``); the candidates
  are the ``.json`` files whose top-level ``schema`` is ``x76_probe_verdict_v1`` and whose ``plan.rehearsal`` is
  false. A file only in the working tree is not committed and is no candidate.
* **No candidate: SEVEN** targets (X71's four, X72's ``plat``, X74's ``end``, ``end3``), t(0.975, 7) = 2.365.
* **More than one candidate with different bytes: REFUSED** (exit 3, a HOLD), never a pick. Copies with the same
  bytes are one verdict (the first path in sorted order is recorded, the others under ``also_at``).
* **One candidate** must be byte-equal in this checkout's working tree to the committed blob, else REFUSED (a dirty
  record: run from a checkout at ``main``). It is then JUDGED, and every failed check is named in the recorded
  reason: (i) it is X76's probe of X76's read final (schema, prereg, target tag ``end2``, not a rehearsal, round 8,
  ``plan.target_sha256`` equal to ``end_s7381`` of X76's committed ``slots_K8.json`` at its pinned sha256: the
  identity ``x77_rule.py``'s ``X76_PROBE`` check uses); (ii) its class of ``end2`` is one of X71's four read
  classes, not ``INCONCLUSIVE``; (iii) it is the same game as the eighteen banked cells this checkout verifies under
  X76's own probe spec (:func:`main.x72.probe.upstream_cells`, as ``main.x76.probe`` checks X74's). All three hold:
  **EIGHT** targets (the seven and X76's ``end2``), t(0.975, 8) = 2.306. Any fails: **SEVEN** (§10's "otherwise"; a
  failure of X76's link is not a refusal).
* **Only X76's link is dropped.** X74's, X72's and X71's links are the banked chain's, under both poolings: one that
  no longer verifies is a refusal (exit 3), as under X76's probe, whenever the rule is read (the eighteen cells are
  verified first, a verdict committed or not) and at every later command.

**The choice is made ONCE a work dir, when ``drive`` first writes ``W/plan.json``**, and recorded there and then in
the verdict as the block ``pooling``: ``{rule, targets: 8 | 7, x76_cells: "pooled" | "not pooled", multiplier,
reason, x76_verdict: {path, sha256, commit, committed} | null, main, evaluated_at}`` (``commit`` / ``committed``:
the commit on ``main`` that last changed the file, the one that added a record written once, and its committer
date; ``main``: the branch's commit when the rule was read). A later ``drive`` on the same work dir uses the
recorded choice and never reads ``main`` again: a verdict committed after the plan does not change it, and under
EIGHT the file must still hash to the recorded sha256 and still be the same game (a changed file is a refusal). A
rehearsal records its own choice in ``W/rehearsal_plan.json`` and freezes nothing for the read. ``plan`` and
``pooling`` only PREVIEW the rule (they have no work dir and record nothing).

**The tool cannot see WHEN X77's arm stopped.** §10 words the condition "committed … when X77's arm stops"; the tool
evaluates it when the read is first planned, which is later, and records the X76 verdict's commit and committer date
so a reader checks them against the STOP. Whether a verdict committed after the STOP and before the plan may be
pooled is the orchestrator's ruling, not this tool's.

Also reported, no class: ``reported`` is ``L(end3) - L(end)`` under both poolings; ``reported_also`` holds
``L(end3) - L(end2)`` when X76's cells are pooled and is empty otherwise.

The detail of record (every other refusal, exit code and file) is :mod:`main.x72.probe`'s docstring. Nothing here
changes a number, a class, a rule, a seed, a count or a pin of the registration; ``probe_test.py`` pins each to the
PREREG and to the frozen ``x77_rule.py``.
"""
from __future__ import annotations

import argparse
import datetime
import hashlib
import json
import os
import re
import subprocess
import sys
from pathlib import Path, PurePosixPath
from typing import Any, Callable, Dict, List, Mapping, Optional, Sequence, Tuple

from main.x72 import probe as _shared
from main.x74 import probe as _x74
from main.x76 import probe as _x76
from main.x76 import spec as _x76s
from main.x77.spec import PREREG, ROUND0_FROM_ROUND, x77_spec
from utils.hashing import sha256_file
from utils.paths import repo_path

ProbeRefused = _shared.ProbeRefused

#: the eighth target's tag [PREREG §10: "tag `end3`"; runs ``rb_x35_x71_end3_s7111`` / ``s7112``]
TAG = "end3"
#: the banked target the no-class difference is ALWAYS reported against [PREREG §10: "and L(`end3`) − L(`end`)"];
#: X76's ``end2`` is reported against too when its cells are pooled [§10: "L(`end3`) − L(`end2`) when X76's cells
#: are pooled"]
REPORTED = "end"
#: the lowest read round that has a probe [PREREG §10: "when the read round K is ≥ 4"; x77_rule.MIN_READ_ROUND]
MIN_READ_ROUND = 4
#: the two poolings [PREREG §10: "EIGHT targets, multiplier t(0.975, 8) = 2.306" / "SEVEN targets, multiplier
#: t(0.975, 7) = 2.365"]
EIGHT, SEVEN = 8, 7
POOLED, NOT_POOLED = "pooled", "not pooled"
#: X76's measurement directory, where its probe verdict of record is committed if it is [PREREG §10;
#: x77_rule.X76_DIR], and what identifies X76's probe of its read final [x77_rule.X76_PROBE, X76_READ_ROUND]
X76_DIR = str(PurePosixPath(_x76s.PREREG).parent)
X76_READ_ROUND = ROUND0_FROM_ROUND
X76_SLOT = f"end_s{_x76s.SEEDS[0]}"
#: X76's committed slots file, whose ``end_s7381`` X76's probe's target must hash to, and its sha256
#: [x77_rule.X76_SLOTS, X76_SLOTS_SHA256: a frozen record]
X76_SLOTS = f"{X76_DIR}/slots_K{X76_READ_ROUND}.json"
X76_SLOTS_SHA256 = "d5a9958e010fee07bace16f0f49e582509d048da6051f3b2213cd167660be0d7"
#: the classes a POOLED verdict may carry: X71's, without ``INCONCLUSIVE`` [PREREG §10: "its class is not
#: `INCONCLUSIVE`"]
READ_CLASSES = ("MORE-EXPLOITABLE", "LESS-EXPLOITABLE", "NOT-MORE-BY-BAR", "UNRESOLVED")
RULE = "PREREG §10"


def _undecided() -> _shared.ProbeSpec:
    raise ProbeRefused(_shared.EXIT_REFUSED,
                       "X77's probe pools eight or seven targets by PREREG §10's rule: plan and drive it through "
                       "main.x77.probe (`plan` / `drive`), which read the rule; this spec is the launch card's")


def x77_probe_spec(pooling: Optional[Mapping[str, Any]] = None) -> _shared.ProbeSpec:
    """X77's probe under one pooling choice (a ``pooling`` block: :func:`pooling`, or the one a work dir recorded),
    built from this module's tables at each call. With no choice: the spec of ``card``, ``argv`` and
    ``record-check``, which need no banked cell; a plan or a verdict under it is REFUSED, so no read is ever made
    on a number of targets the rule did not choose."""
    def spec(**more: Any) -> _shared.ProbeSpec:
        return _shared.ProbeSpec(name="X77", tag="x77", prereg=PREREG, target_tag=TAG, lineage=x77_spec,
                                 reported=REPORTED, min_round=MIN_READ_ROUND, **more)

    if pooling is None:
        return spec(upstream=_undecided)
    x76 = pooling.get("x76_verdict")
    choice = (pooling.get("targets"), pooling.get("x76_cells"))
    if choice == (EIGHT, POOLED) and isinstance(x76, Mapping) and all(
            isinstance(x76.get(k), str) for k in ("path", "sha256")):
        return spec(upstream=_x76.x76_probe_spec, upstream_verdict=(x76["path"], x76["sha256"]),
                    also_reported=(_x76.TAG,), pooling=pooling)
    if choice == (SEVEN, NOT_POOLED):
        # the chain ENDS at X74's link, the very one X76's own spec names: X76's link, and only it, is dropped
        return spec(upstream=_x74.x74_probe_spec, upstream_verdict=_x76.x76_probe_spec().upstream_verdict,
                    also_reported=(), pooling=pooling)
    raise ProbeRefused(_shared.EXIT_HOLD, f"not a pooling choice this tool records: {dict(pooling)!r}")


# --------------------------------------------------------------------------------------------- §10's pooling rule
def _git(repo: Path, run: Callable[..., Any], *args: str) -> Tuple[int, bytes]:
    """One read-only git call in ``repo``, with no ``GIT_*`` variable of the caller's shell (a ``GIT_DIR`` there
    would answer for another repository). The output is BYTES: a blob is hashed as committed."""
    env = {k: v for k, v in os.environ.items() if not k.startswith("GIT_")}
    try:
        got = run(["git", "-C", str(repo), *args], capture_output=True, env=env)
    except OSError as exc:
        raise ProbeRefused(_shared.EXIT_REFUSED, f"git cannot be run ({exc}): §10's pooling rule cannot be "
                                                 f"read") from exc
    return got.returncode, got.stdout or b""


def committed_x76_verdicts(repo: Path, run: Callable[..., Any] = subprocess.run) -> Tuple[str, List[Tuple[str, bytes]]]:
    """``(main's commit, [(repo-relative path, the committed bytes)])``: the files committed on the LOCAL ``main``
    under X76's measurement directory that are X76 probe verdicts by their own words (a ``.json`` whose ``schema``
    is X76's probe verdict's and whose ``plan.rehearsal`` is false). Nothing is judged here."""
    rc, out = _git(repo, run, "rev-parse", "--verify", "--quiet", "refs/heads/main^{commit}")
    head = out.decode("ascii", "replace").strip()
    if rc != 0 or not re.fullmatch(r"[0-9a-f]{40,64}", head):
        raise ProbeRefused(_shared.EXIT_REFUSED, f"{repo} has no local main branch to read X76's committed record "
                                                 f"from: §10's pooling rule cannot be read")
    rc, out = _git(repo, run, "ls-tree", "-r", "-z", "--name-only", head, "--", f"{X76_DIR}/")
    if rc != 0:
        raise ProbeRefused(_shared.EXIT_REFUSED, f"cannot list {X76_DIR}/ on main ({head[:9]}) of {repo}")
    schema = _x76.x76_probe_spec().schema("verdict")
    found: List[Tuple[str, bytes]] = []
    for rel in sorted(n for n in out.decode("utf-8", "surrogateescape").split("\0") if n.endswith(".json")):
        rc, blob = _git(repo, run, "show", f"{head}:{rel}")
        if rc != 0:
            raise ProbeRefused(_shared.EXIT_REFUSED, f"cannot read {rel} on main ({head[:9]}) of {repo}")
        try:
            doc = json.loads(blob)
        except ValueError:
            continue
        plan_ = doc.get("plan") if isinstance(doc, dict) else None
        if isinstance(doc, dict) and doc.get("schema") == schema and isinstance(plan_, dict) \
                and plan_.get("rehearsal") is False:
            found.append((rel, blob))
    return head, found


def x76_read_final_sha256(repo: Path) -> str:
    """``end_s7381`` of X76's committed ``slots_K8.json``: the sha256 X76's probe's target must have. The slots file
    is a frozen record at a pinned sha256; one that moved is a refusal."""
    f = repo / X76_SLOTS
    if not f.is_file() or sha256_file(f) != X76_SLOTS_SHA256:
        raise ProbeRefused(_shared.EXIT_REFUSED, f"{f} is not X76's committed slots file (sha256 "
                                                 f"{X76_SLOTS_SHA256[:12]}): X76's frozen record changed")
    doc = json.loads(f.read_text())
    sha = (doc.get("slots") or {}).get(X76_SLOT)
    if doc.get("read_round") != X76_READ_ROUND or not isinstance(sha, str):
        raise ProbeRefused(_shared.EXIT_REFUSED, f"{f} does not name read round {X76_READ_ROUND} and {X76_SLOT}")
    return sha


def _short(x: Any) -> str:
    text = repr(x)
    return text if len(text) <= 80 else text[:77] + "..."


def judge(rel: str, blob: bytes, banked: Mapping[str, Any], *, repo: Optional[Path] = None) -> List[str]:
    """Why the ONE committed X76 probe verdict is NOT pooled (``[]``: it is): the three checks of the module
    docstring, every failed one named. ``banked`` is the eighteen cells this checkout verifies under X76's own
    probe spec (:func:`main.x72.probe.banked`: a failure of X74's, X72's or X71's link is ITS refusal, never judged
    here)."""
    repo = Path(repo) if repo is not None else repo_path()
    up = _x76.x76_probe_spec()
    doc = json.loads(blob)
    plan_ = doc.get("plan") if isinstance(doc.get("plan"), dict) else {}
    cls = doc["cls"].get(up.target_tag) if isinstance(doc.get("cls"), dict) else None
    checks = (("schema", doc.get("schema"), up.schema("verdict")), ("prereg", doc.get("prereg"), up.prereg),
              ("target tag", plan_.get("tag"), up.target_tag), ("rehearsal flag", plan_.get("rehearsal"), False),
              ("round", doc.get("round"), X76_READ_ROUND), ("planned round", plan_.get("round"), X76_READ_ROUND),
              ("target's sha256", plan_.get("target_sha256"), x76_read_final_sha256(repo)))
    failed = [f"it is not X76's probe of X76's round-{X76_READ_ROUND} final of lineage {up.lineage_seed}: its "
              f"{what} is {_short(got)}, not {_short(want)}" for what, got, want in checks
              if got != want or isinstance(got, bool) != isinstance(want, bool)]
    if cls not in READ_CLASSES:
        failed.append(f"its class of '{up.target_tag}' is {_short(cls)}, not one of {', '.join(READ_CLASSES)}")
    try:
        _shared.upstream_cells(x77_probe_spec(_block(EIGHT, "", {"path": rel, "sha256": _sha256(blob)}, "")),
                               banked, repo / rel)
    except ProbeRefused as exc:
        names = [n for n in exc.problems if n != _shared.UNCLASSED]
        if not exc.problems:
            names = [" ".join(str(exc).split())]
        failed += [f"it is not the same game as the eighteen banked cells: {n}" for n in names]
    except (AttributeError, KeyError, TypeError, ValueError) as exc:        # not the shape the shared code writes
        failed.append(f"it is not the same game as the eighteen banked cells: it is not a probe verdict's document "
                      f"({type(exc).__name__}: {_short(str(exc))})")
    return failed


def _sha256(blob: bytes) -> str:
    return hashlib.sha256(blob).hexdigest()


def _block(targets: int, reason: str, x76: Optional[Mapping[str, Any]], head: str,
           now: Optional[str] = None) -> Dict[str, Any]:
    return {"rule": RULE, "targets": targets, "x76_cells": POOLED if targets == EIGHT else NOT_POOLED,
            "multiplier": _shared.mult(targets), "reason": reason, "x76_verdict": None if x76 is None else dict(x76),
            "main": head, "evaluated_at": now}


def pooling(*, record: Optional[Path] = None, repo: Optional[Path] = None,
            run: Callable[..., Any] = subprocess.run, now: Optional[str] = None) -> Dict[str, Any]:
    """PREREG §10's pooling rule on the repository as it stands NOW (module docstring): the ``pooling`` block.
    Read-only. ``repo`` is the checkout whose local ``main`` and working tree hold X76's record (this one);
    ``record`` X71's record (``--x71-record``); ``now`` the block's ``evaluated_at`` (UTC, to the second)."""
    repo = Path(repo) if repo is not None else repo_path()
    now = now or datetime.datetime.now(datetime.timezone.utc).strftime("%Y-%m-%dT%H:%M:%SZ")
    head, found = committed_x76_verdicts(repo, run)
    # X74's, X72's and X71's links, whatever the rule then reads: one that no longer verifies is REFUSED (raised)
    banked = _shared.banked(record, spec=_x76.x76_probe_spec())
    if not found:
        return _block(SEVEN, f"no X76 probe verdict is committed under {X76_DIR}/ on main ({head[:9]})", None, head,
                      now)
    by_sha: Dict[str, List[str]] = {}
    for rel, blob in found:
        by_sha.setdefault(_sha256(blob), []).append(rel)
    if len(by_sha) > 1:
        raise ProbeRefused(_shared.EXIT_REFUSED,
                           f"{len(by_sha)} different X76 probe verdicts are committed under {X76_DIR}/ on main "
                           f"({head[:9]}): " + "; ".join(f"{', '.join(rels)} (sha256 {sha[:12]})"
                                                         for sha, rels in sorted(by_sha.items(), key=lambda kv: kv[1]))
                           + ". §10 pools X76's ONE verdict of record and this tool never picks: a HOLD for the "
                             "orchestrator")
    (sha, rels), blob = next(iter(by_sha.items())), found[0][1]
    dirty = [rel for rel in rels if not (repo / rel).is_file() or (repo / rel).read_bytes() != blob]
    if dirty:
        raise ProbeRefused(_shared.EXIT_REFUSED,
                           f"{', '.join(dirty)}: the working tree of {repo} does not hold the bytes committed on "
                           f"main ({head[:9]}, sha256 {sha[:12]}): a dirty record (run from a checkout at main)")
    rel = rels[0]
    rc, out = _git(repo, run, "log", "-1", "--format=%H%x09%cI", head, "--", rel)
    commit, _, committed = out.decode("ascii", "replace").strip().partition("\t")
    if rc != 0 or not re.fullmatch(r"[0-9a-f]{40,64}", commit) or not committed:
        raise ProbeRefused(_shared.EXIT_REFUSED, f"cannot name the commit of {rel} on main ({head[:9]}) of {repo}")
    x76: Dict[str, Any] = {"path": rel, "sha256": sha, "commit": commit, "committed": committed}
    if rels[1:]:
        x76["also_at"] = rels[1:]
    where = f"{rel} (sha256 {sha[:12]}, commit {commit[:9]} of {committed})"
    failed = judge(rel, blob, banked, repo=repo)
    if failed:
        return _block(SEVEN, f"X76's probe verdict {where} is committed and is not pooled: " + "; ".join(failed),
                      x76, head, now)
    return _block(EIGHT, f"X76's probe verdict of record is committed, {where}; its class is not INCONCLUSIVE; it "
                         f"verifies as the same game as the eighteen banked cells", x76, head, now)


# ------------------------------------------------------------------------------------- one choice a work dir
def recorded(work: Path, *, rehearsal: bool = False) -> Optional[Dict[str, Any]]:
    """The pooling choice ``work`` already holds, or ``None``: its verdict's, else its plan's. A rehearsal reads its
    own plan first and then the read's; the read never takes a rehearsal's."""
    work = Path(work)
    files = [work / x77_probe_spec().verdict_name, *([work / "rehearsal_plan.json"] if rehearsal else []),
             work / "plan.json"]
    for f in files:
        if not f.is_file():
            continue
        try:
            doc = json.loads(f.read_text())
        except ValueError as exc:
            raise ProbeRefused(_shared.EXIT_HOLD, f"{f} is unreadable ({exc}): not a work dir of this tool") from exc
        block = doc.get("pooling") if isinstance(doc, dict) else None
        if not isinstance(block, dict):
            raise ProbeRefused(_shared.EXIT_HOLD, f"{f} records no pooling choice: another plan (not a work dir of "
                                                  f"X77's probe)")
        return block
    return None


def spec_for(k: int, work: Optional[Path] = None, *, rehearsal: bool = False, record: Optional[Path] = None,
             repo: Optional[Path] = None, git: Callable[..., Any] = subprocess.run) -> _shared.ProbeSpec:
    """The spec ``plan`` / ``drive`` run under at read round ``k``: the choice ``work`` recorded, else §10's rule
    read now (:func:`pooling`). A round outside 4..8 is refused first, in the shared code's words, before the
    repository is read."""
    base = x77_probe_spec()
    if isinstance(k, bool) or not isinstance(k, int) or not base.min_round <= k <= base.lineage().max_rounds:
        _shared.target_final(k, spec=base)               # the shared refusal of the round; no file is read
        raise ProbeRefused(_shared.EXIT_REFUSED, f"round {k!r} is not a read round of X77's probe")
    block = recorded(work, rehearsal=rehearsal) if work is not None else None
    return x77_probe_spec(block if block is not None else pooling(record=record, repo=repo, run=git))


def plan(k: int, *, record: Optional[Path] = None, rehearsal_games: Optional[int] = None,
         repo: Optional[Path] = None, git: Callable[..., Any] = subprocess.run, **kw: Any) -> Dict[str, Any]:
    """:func:`main.x72.probe.plan` under the pooling §10's rule reads NOW (a preview: nothing is recorded)."""
    sp = spec_for(k, rehearsal=rehearsal_games is not None, record=record, repo=repo, git=git)
    return _shared.plan(k, record=record, rehearsal_games=rehearsal_games, spec=sp, **kw)


def drive(k: int, play_dir: Path, work: Path, *, record: Optional[Path] = None,
          rehearsal_games: Optional[int] = None, repo: Optional[Path] = None,
          git: Callable[..., Any] = subprocess.run, **kw: Any) -> int:
    """:func:`main.x72.probe.drive` under the pooling ``work`` recorded, else the one §10's rule reads now (which
    the plan then records). ``git`` runs the rule's read-only git calls; ``run`` (the shared driver's) the cells."""
    work = Path(work)
    try:
        sp = spec_for(k, work, rehearsal=rehearsal_games is not None, record=record, repo=repo, git=git)
    except ProbeRefused as exc:
        msg = f"[x77 probe] {'HOLD' if exc.code == _shared.EXIT_HOLD else 'REFUSED'} (exit {exc.code}): {exc}"
        print(msg, flush=True)
        if work.is_dir():
            with open(work / "run.log", "a", encoding="utf-8") as f:
                f.write(msg + "\n")
        return exc.code
    return _shared.drive(k, play_dir, work, record=record, rehearsal_games=rehearsal_games, spec=sp, **kw)


# ------------------------------------------------------------------------------------------------------- the CLI
def _resolve(a: argparse.Namespace, paths: Mapping[str, Optional[Path]]) -> _shared.ProbeSpec:
    if a.cmd not in ("plan", "drive"):
        return x77_probe_spec()
    return spec_for(a.round, paths.get("work_dir"), rehearsal=a.rehearsal_games is not None,
                    record=paths.get("x71_record"))


def _pooling_cmd(argv: Sequence[str]) -> int:
    ap = argparse.ArgumentParser(prog="python -m main.x77.probe pooling",
                                 description="PREREG §10's pooling rule on the repository as it stands NOW: eight "
                                             "or seven targets, and why. Read-only; a drive's plan records it.")
    ap.add_argument("--x71-record", type=Path, default=None, help="X71's record (default: this checkout's)")
    a = ap.parse_args(list(argv))
    try:
        block = pooling(record=None if a.x71_record is None else Path(os.path.abspath(a.x71_record)))
    except ProbeRefused as exc:
        print(f"[x77 probe] REFUSED: {exc}", file=sys.stderr)
        return exc.code
    print(f"[x77 probe] pooling NOW (recorded only by a drive's plan): {block['targets']} targets, "
          f"t(0.975, {block['targets']}) = {block['multiplier']:.3f}, X76's `{_x76.TAG}` cells {block['x76_cells']}: "
          f"{block['reason']}")
    print(json.dumps(block, indent=1, sort_keys=True))
    return _shared.EXIT_OK


def main(argv: Optional[Sequence[str]] = None) -> int:
    args = list(sys.argv[1:] if argv is None else argv)
    if args[:1] == ["pooling"]:
        return _pooling_cmd(args[1:])
    return _shared.main(args, spec=x77_probe_spec(), resolve=_resolve)


if __name__ == "__main__":
    sys.exit(main())
