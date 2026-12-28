"""Named-checkpoint protection: a checkpoint or pool some record NAMES is never thinned.

Every thinning path reads this, on by default and with no switch to turn it off: ``--thin-run`` (and its
``--drop-snapshots``), ``--policy standing`` and ``--policy tiered``. Found 2026-11-28: an owner-approved thinning of
81 finished runs used ``--thin-run``, which kept only the 10M nodes, the final, the pin and the X35 references; the
checkpoints that registrations, read specs, the ledger and handoffs NAME survived only because the executor built
``--protect`` sets by hand. This module is that executor's scan, made deterministic and fail-closed.

**What is read** (:func:`scan`), every file in full, in sorted order, with no size cap:

* every committed text file of the checkout (``git ls-files``: ``designs/`` registrations, read specs, the WHOLE ledger,
  ``designs/baselines.json``, ``src/`` fixtures that name real runs, scripts), minus the archive's own bookkeeping
  (``tiers.is_bookkeeping``: this tool's source and tests, its census reports);
* ``~/gen3ai_archive/*chain*.sh``, everything under ``~/.claude/jobs/`` and ``~/.cache/gen3ai/handoffs/``;
* every OTHER run's ``metadata.json`` / ``model_config.json`` (a fork, a teacher, a pool source names its parent's file).

**What protects a checkpoint ``checkpoint_<N>_steps.zip`` of run R** (:func:`protection_for`):

1. *named path*: ``R/…checkpoint_<N>_steps…`` in any source (R matched as a whole name, longest first);
2. *family co-occurrence*: the token ``checkpoint_<N>_steps`` in a file of at most :data:`SMALL_FILE_CHARS` that
   mentions R's FAMILY (R minus its trailing seed digits, e.g. ``rb_x5ab_fm_s``); in a larger file, within
   :data:`WINDOW_LINES` lines of such a mention or, in a Markdown file, in the same ``#`` section as one (a
   registration's resume table sits a screen below the run it names; a ledger entry is one section). It catches what a whole-name match cannot: ``rb_x5ab_fm_s100{1..8}`` brace ranges,
   seed globs and tables that name the family once (the run sidecars are matched by name only);
3. *a record row*: ``"R": [<N>, "<sha256>"]`` in any source, the shape a read's ``inputs.json`` states each played file
   in (the step and the bytes, never a path; PLAIN-1's looks);
4. *another run's model graph*: a ``lineage`` / ``original_command`` edge that resolved to the file
   (``tiers.build_model_graph``'s ``pinned_files``), read by the caller.

Rules 1 and 2 over ``snapshot_<N>.zip`` tokens, and any ``R/snapshots`` path, NAME the pool: a named pool is
never dropped. A mention of ``R/checkpoints/`` as a directory or a glob protects no file; it is listed in the dry run.

**Fail CLOSED.** A reference root that is missing or unreadable, an unreadable file or directory, ``git ls-files``
failing, an unparseable run sidecar, or the scan running past its time budget raises :class:`ScanFailed`, and every
caller then refuses to thin. Two things are skipped by rule and counted in the result: a symlink (never followed) and
a file that vanished between the listing and the read (it can no longer name anything).
"""

from __future__ import annotations

import glob
import json
import os
import re
import subprocess
import time
from typing import Iterable

from main.ops.archive_grooming import tiers

#: the reference roots under the home directory: (path, glob or None for a recursive walk)
HOME_ROOTS = (
    ("gen3ai_archive", "*chain*.sh"),
    (os.path.join(".claude", "jobs"), None),
    (os.path.join(".cache", "gen3ai", "handoffs"), None),
)
#: a file this small (in characters) is ONE context: a family mention anywhere in it ties every checkpoint token in it
SMALL_FILE_CHARS = 100_000
#: in a larger file, a checkpoint token is tied to a family mentioned within this many lines of it
WINDOW_LINES = 5
#: the whole scan's budget; past it the scan FAILS (closed), it never returns a partial answer
SCAN_TIMEOUT_S = 1800
#: at most this many references are kept per protected file (the count is kept in full)
MAX_REFS = 3
#: binary formats: cannot name a checkpoint in text
SKIP_EXT = frozenset({
    ".npz", ".npy", ".png", ".jpg", ".jpeg", ".gz", ".zip", ".pyc", ".pt", ".pth", ".bin", ".ico", ".woff",
    ".woff2", ".pdf", ".webp", ".so", ".tar", ".xz", ".zst", ".safetensors", ".pkl", ".sqlite", ".db", ".parquet",
})
#: committed trees that never name a run (game data, vendored code, test vectors)
SKIP_COMMITTED_PREFIX = ("data/", "deps/", "src/poke_env/", "src/rust_sim/tests/vectors/")
SCRIPT_EXT = frozenset({".py", ".sh", ".bash", ".ipynb"})
#: the keep-reason prefix every planner writes for a file kept by this protection alone
NAMED_REASON = "NAMED by"
NAMED_BY_PREFIX = NAMED_REASON + " "

#: a TRAINER's report about its own pool or disk is not a reference: "📦 [SELFPLAY] Snapshot promoted … [hard link to
#: checkpoints/checkpoint_N_steps.zip …]" and "pool snapshot loaded" (``agents/training/snapshot_pool.py``), and the
#: launcher's "disk space  : … checkpoint_N_steps.zip" size probe (``utils/disk_guard.py``). Measured 2026-11-28: those
#: lines, in the bf16 A/B's launcher logs under ``~/.claude/jobs/bf16_ab/``, were the ONLY thing that would have
#: protected 98 of the checkpoints that thinning removed; such a line is skipped by every rule.
SELF_REPORT_LINE = re.compile(r"\[SELFPLAY\] (?:Snapshot promoted|pool snapshot loaded)|disk space  :")
_CKPT_TOK = re.compile(r"checkpoint_(\d+)_steps")
_SNAP_TOK = re.compile(r"snapshot_(\d+)\.zip")
_REST = r"(/[A-Za-z0-9_.\-/*{}]*)?"
_LEFT = r"(?<![A-Za-z0-9_.\-])"


class ScanFailed(RuntimeError):
    """The reference scan could not run in full: nothing may be thinned."""


def family(run: str) -> str:
    """The run minus its trailing seed digits (``rb_x5ab_fm_s1006b`` -> ``rb_x5ab_fm_s``); the run itself when that
    would leave fewer than 6 characters (a family as short as ``rb_`` would tie every run to every token)."""
    fam = re.sub(r"\d+[a-z]?$", "", run)
    return fam if len(fam) >= 6 else run


def _trie_regex(words: Iterable[str]) -> str:
    """One regex alternation of ``words``, factored by common prefix (a flat 500-way alternation is slow), and
    longest-match first at every branch."""
    trie: dict = {}
    for w in sorted(set(words)):
        node = trie
        for ch in w:
            node = node.setdefault(ch, {})
        node[""] = {}

    def emit(node: dict) -> str:
        ends = "" in node
        alts = [re.escape(ch) + emit(sub) for ch, sub in sorted(node.items(), key=lambda kv: kv[0], reverse=True)
                if ch != ""]
        if not alts:
            return ""
        body = alts[0] if len(alts) == 1 else "(?:" + "|".join(alts) + ")"
        return f"(?:{body})?" if ends else body
    return emit(trie)


# ---------------------------------------------------------------- the sources ----


def _walk_error(exc: OSError) -> None:
    raise ScanFailed(f"cannot read {exc.filename}: {exc.strerror or exc}")


def _wanted(path: str) -> bool:
    return os.path.splitext(path)[1].lower() not in SKIP_EXT


def committed_sources(repo_root: str) -> "list[tuple[str, str]]":
    """``(absolute path, label)`` of every committed text file worth reading; FAILS if git cannot list them."""
    try:
        out = subprocess.run(["git", "-C", repo_root, "ls-files", "-z"], capture_output=True, timeout=300,
                             check=True).stdout.decode("utf-8", "surrogateescape")
    except (OSError, subprocess.SubprocessError) as exc:
        raise ScanFailed(f"git ls-files failed in {repo_root}: {exc}") from exc
    rels = sorted(r for r in out.split("\0") if r)
    if not rels:
        raise ScanFailed(f"git ls-files listed no file in {repo_root}")
    return [(os.path.join(repo_root, r), r) for r in rels
            if not r.startswith(SKIP_COMMITTED_PREFIX) and _wanted(r) and not tiers.is_bookkeeping(r)]


def home_sources(home: str, counts: dict) -> "list[tuple[str, str]]":
    """``(path, label)`` under the :data:`HOME_ROOTS`; a missing or unreadable root FAILS."""
    out: list[tuple[str, str]] = []
    for rel, pattern in HOME_ROOTS:
        root = os.path.join(home, rel)
        if not os.path.isdir(root) or not os.access(root, os.R_OK | os.X_OK):
            raise ScanFailed(f"reference root {root} is missing or unreadable")
        if pattern:
            for p in sorted(glob.glob(os.path.join(root, pattern))):
                if os.path.islink(p):
                    counts["symlinks_not_followed"] += 1
                elif os.path.isfile(p):
                    out.append((p, p))
            continue
        for d, dirs, files in os.walk(root, onerror=_walk_error):
            dirs.sort()
            for f in sorted(files):
                p = os.path.join(d, f)
                if os.path.islink(p):
                    counts["symlinks_not_followed"] += 1
                elif _wanted(p):
                    out.append((p, p))
            for sub in list(dirs):
                if os.path.islink(os.path.join(d, sub)):
                    counts["symlinks_not_followed"] += 1
    return out


def sidecar_sources(models_dir: str) -> "list[tuple[str, str, str]]":
    """``(path, label, owning run)`` of every run's ``metadata.json`` / ``model_config.json``."""
    try:
        names = sorted(os.listdir(models_dir))
    except OSError as exc:
        raise ScanFailed(f"cannot list {models_dir}: {exc}") from exc
    out = []
    for n in names:
        for f in ("metadata.json", "model_config.json"):
            p = os.path.join(models_dir, n, f)
            if os.path.isfile(p):
                out.append((p, f"models/{n}/{f}", n))
    return out


def _read(path: str, counts: dict) -> "str | None":
    try:
        with open(path, "rb") as fh:
            data = fh.read()
    except FileNotFoundError:
        counts["vanished"] += 1
        return None
    except OSError as exc:
        raise ScanFailed(f"cannot read {path}: {exc}") from exc
    counts["n_files"] += 1
    counts["n_bytes"] += len(data)
    return data.decode("utf-8", "ignore")


# ---------------------------------------------------------------- the scan ----


def _md_sections(lines: "list[str]", fam_lines: dict) -> "tuple[list[int], dict[int, set[str]]]":
    """``(section index of each line, {section: families mentioned in it})``; a section starts at each ``#`` heading
    line outside a fenced code block."""
    section_of: list[int] = []
    fams: dict[int, set[str]] = {}
    sec, fenced = 0, False
    for i, line in enumerate(lines):
        if line.lstrip().startswith("```"):
            fenced = not fenced
        elif not fenced and line.startswith("#"):
            sec += 1
        section_of.append(sec)
        if i in fam_lines:
            fams.setdefault(sec, set()).update(fam_lines[i])
    return section_of, fams


def _add(table: dict, run: str, key, ref: str) -> None:
    slot = table.setdefault(run, {}).setdefault(key, [0, []])
    slot[0] += 1
    if len(slot[1]) < MAX_REFS and ref not in slot[1]:
        slot[1].append(ref)


def scan(runs: Iterable[str], *, repo_root: str, models_dir: str, home: "str | None" = None,
         timeout_s: float = SCAN_TIMEOUT_S) -> dict:
    """Read every reference source once and return what it names for each of ``runs`` (see the module doc).

    The result is a plain dict (it rides in the census JSON): ``ckpt_steps`` / ``snap_steps`` map run -> step ->
    ``[count, first refs]``; ``pool_named`` run -> ``[count, refs]`` (an ``R/snapshots`` path); ``scripts`` run -> the
    script sources naming it; ``dir_level`` run -> the directory / glob mentions. Raises :class:`ScanFailed`.
    """
    runs = sorted(set(runs))
    home = home if home is not None else os.path.expanduser("~")
    t0 = time.monotonic()
    counts = {"n_files": 0, "n_bytes": 0, "symlinks_not_followed": 0, "vanished": 0}
    res: dict = {"ok": False, "runs": runs, "ckpt_steps": {}, "snap_steps": {}, "pool_named": {},
                 "scripts": {}, "dir_level": {}}
    if not runs:
        res.update(ok=True, **counts, seconds=0.0, roots=[])
        return res
    fam_runs: dict[str, list[str]] = {}
    for r in runs:
        fam_runs.setdefault(family(r), []).append(r)
    name_rx = re.compile(_LEFT + "(" + _trie_regex(runs) + r")(?![A-Za-z0-9_])" + _REST)
    record_rx = re.compile(r'"(' + _trie_regex(runs) + r')"\s*:\s*\[\s*(\d+)\s*,\s*"[0-9a-f]{64}"')
    fam_rx = re.compile(_LEFT + "(" + _trie_regex(fam_runs) + ")")
    sources = [(p, lab, "committed", None) for p, lab in committed_sources(repo_root)]
    sources += [(p, lab, "home", None) for p, lab in home_sources(home, counts)]
    sources += [(p, lab, "sidecar", owner) for p, lab, owner in sidecar_sources(models_dir)]

    for path, label, kind, owner in sources:
        if time.monotonic() - t0 > timeout_s:
            raise ScanFailed(f"the reference scan passed its {timeout_s:.0f} s budget at {label}")
        text = _read(path, counts)
        if not text:
            continue
        if kind != "sidecar":
            for m in record_rx.finditer(text):
                _add(res["ckpt_steps"], m.group(1), int(m.group(2)), f"{label} (a record's file: step {m.group(2)} of {m.group(1)})")
        is_script = kind != "sidecar" and os.path.splitext(path)[1].lower() in SCRIPT_EXT
        has_ck, has_snap = "checkpoint" in text, "snapshot" in text
        if not (has_ck or has_snap or is_script):
            continue
        if kind == "sidecar":
            try:
                json.loads(text)
            except ValueError as exc:
                raise ScanFailed(f"{label} does not parse ({exc}): who it forks from cannot be read") from exc
        lines = text.splitlines()
        if SELF_REPORT_LINE.search(text):
            lines = ["" if SELF_REPORT_LINE.search(ln) else ln for ln in lines]   # line numbers stay true
            text = "\n".join(lines)
        if is_script:
            for m in name_rx.finditer(text):
                lst = res["scripts"].setdefault(m.group(1), [])
                if label not in lst:
                    lst.append(label)
        # 1. named paths, on the lines that can carry one
        for i, line in enumerate(lines, 1):
            if "checkpoint" not in line and "snapshot" not in line:
                continue
            for m in name_rx.finditer(line):
                run, rest = m.group(1), (m.group(2) or "")
                if kind == "sidecar" and run == owner:
                    continue
                ref = f"{label}:{i} (names {run}{rest[:80]})"
                steps = [int(s) for s in _CKPT_TOK.findall(rest)]
                for s in steps:
                    _add(res["ckpt_steps"], run, s, ref)
                for s in _SNAP_TOK.findall(rest):
                    _add(res["snap_steps"], run, int(s), ref)
                if rest.startswith("/snapshots"):
                    slot = res["pool_named"].setdefault(run, [0, []])
                    slot[0] += 1
                    if len(slot[1]) < MAX_REFS:
                        slot[1].append(ref)
                elif rest.startswith("/checkpoints") and not steps:
                    lst = res["dir_level"].setdefault(run, [])
                    if len(lst) < MAX_REFS:
                        lst.append(ref)
        if kind == "sidecar":
            continue
        # 2. family co-occurrence
        if not (_CKPT_TOK.search(text) or _SNAP_TOK.search(text)):
            continue
        if len(text) <= SMALL_FILE_CHARS:
            fams = sorted({m.group(1) for m in fam_rx.finditer(text)})
            if not fams:
                continue
            for i, line in enumerate(lines, 1):
                for tok_rx, table in ((_CKPT_TOK, "ckpt_steps"), (_SNAP_TOK, "snap_steps")):
                    for s in tok_rx.findall(line):
                        for fam in fams:
                            for run in fam_runs[fam]:
                                _add(res[table], run, int(s), f"{label}:{i} (family {fam} in the same small file)")
            continue
        fam_lines = {}
        for i, line in enumerate(lines):
            found = {m.group(1) for m in fam_rx.finditer(line)}
            if found:
                fam_lines[i] = found
        if not fam_lines:
            continue
        section_of, section_fams = _md_sections(lines, fam_lines) if path.endswith(".md") else ([], {})
        for i, line in enumerate(lines):
            if "_steps" not in line and "snapshot_" not in line:
                continue
            near: set[str] = set()
            for j in range(i - WINDOW_LINES, i + WINDOW_LINES + 1):
                near |= fam_lines.get(j, set())
            in_section = section_fams.get(section_of[i], set()) - near if section_of else set()
            for tok_rx, table in ((_CKPT_TOK, "ckpt_steps"), (_SNAP_TOK, "snap_steps")):
                for s in tok_rx.findall(line):
                    for fam in sorted(near):
                        for run in fam_runs[fam]:
                            _add(res[table], run, int(s),
                                 f"{label}:{i + 1} (family {fam} within {WINDOW_LINES} lines)")
                    for fam in sorted(in_section):
                        for run in fam_runs[fam]:
                            _add(res[table], run, int(s), f"{label}:{i + 1} (family {fam} in the same # section)")
    res.update(ok=True, **counts, seconds=round(time.monotonic() - t0, 1),
               roots=[repo_root + " (committed files)"] + [os.path.join(home, r) + (f"/{g}" if g else "/")
                                                            for r, g in HOME_ROOTS]
               + [os.path.join(models_dir, "*", "{metadata,model_config}.json")])
    # json-safe: integer keys become strings in a census JSON, so keep them as strings from the start
    for table in ("ckpt_steps", "snap_steps"):
        res[table] = {r: {str(s): v for s, v in sorted(d.items())} for r, d in sorted(res[table].items())}
    return res


# ------------------------------------------------------------- the readers ----


def _ref_text(slot: list) -> str:
    n, refs = slot
    return "; ".join(refs) + (f" (+{n - len(refs)} more)" if n > len(refs) else "")


def checkpoint_protection(result: dict, run: str, names: Iterable[str],
                          pinned_files: Iterable[str] = ()) -> "dict[str, str]":
    """``{checkpoint zip name: reason}`` for the files of ``run`` this protection keeps. ``pinned_files`` are the bare
    names another run's model graph resolved to (rule 4). FAILS on a scan that did not complete."""
    if not result.get("ok"):
        raise ScanFailed("the named-checkpoint scan did not complete: nothing may be thinned")
    steps = result["ckpt_steps"].get(run, {})
    pinned = {os.path.basename(f) for f in pinned_files}
    out: dict[str, str] = {}
    for n in sorted(names):
        if not n.endswith(".zip"):
            continue
        m = _CKPT_TOK.search(n)
        if not m:
            continue
        why = []
        key = str(int(m.group(1)))
        if key in steps:
            why.append(_ref_text(steps[key]))
        if n in pinned:
            why.append("another run's model graph (lineage / original_command) resolved to it")
        if why:
            out[n] = f"{NAMED_BY_PREFIX}{' | '.join(why)}"
    return out



def pool_protection(result: dict, run: str, pool_names: Iterable[str]) -> "str | None":
    """Why ``run``'s ``snapshots/`` pool is NAMED (never dropped), or ``None``."""
    if not result.get("ok"):
        raise ScanFailed("the named-checkpoint scan did not complete: nothing may be thinned")
    if run in result["pool_named"]:
        return f"{NAMED_BY_PREFIX}{_ref_text(result['pool_named'][run])}"
    steps = result["snap_steps"].get(run, {})
    for n in sorted(pool_names):
        m = _SNAP_TOK.fullmatch(n)
        if m and str(int(m.group(1))) in steps:
            return f"{NAMED_BY_PREFIX}{_ref_text(steps[str(int(m.group(1)))])} (names {n})"
    return None


def describe(result: dict) -> str:
    """One line: what the scan read."""
    return (f"{result.get('n_files', 0)} files ({result.get('n_bytes', 0) / 2**20:.0f} MiB) in "
            f"{result.get('seconds', 0)} s; symlinks not followed {result.get('symlinks_not_followed', 0)}, "
            f"vanished mid-scan {result.get('vanished', 0)}")
