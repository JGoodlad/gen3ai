"""THE SLOTS STEP of a swap-lineage registration's Kakuna read (its PREREG §8.2, the one planned amendment): the six
read slots, their sha256 file, the marker. ONE code for X76 and X77, under each registration's parameter set
(:class:`main.x72.lineage_spec.LineageSpec`: ``main.x76.spec.x76_spec`` here, ``main.x77.spec.x77_spec`` through the
thin entry point :mod:`main.x77.slots`). The registration is bound by MODULE NAME, never by a flag:
``python -m main.x76.slots`` is always X76's and ``python -m main.x77.slots`` always X77's. Below, ``<tag>`` is the
registration's tag (``x76``, ``x77``), ``<NAME>`` its name (``X76``, ``X77``) and ``s<seed>`` one of its three
lineage seeds (X76: 7381..7383; X77: 7391..7393).

After the arm STOPs with a read round K >= 4, the Kakuna read's two new arms are the finals of rounds K - 1 (``hi1``,
slots ``prev_s<seed>``) and K (``hi2``, slots ``end_s<seed>``). The read's spec names them as ``final`` refs on six
slot dirs under ``<gen3ai archive>/<tag>_swap_dose/kakuna_slots/`` that stay WAITING until the marker file
``SLOTS_VERIFIED`` there holds the line ``<NAME> KAKUNA SLOTS VERIFIED``. §8.2's order, and who does what:

    python -m main.<tag>.slots fill --decision <the chain's STOP record> [--dry-run]
    #   ... the orchestrator writes the dated amendment, commits it with slots_K<K>.json beside the PREREG,
    #   AFTER the end line of every chain that checks the registration dir, and lands it on main ...
    python -m main.<tag>.slots mark --decision <the same record> --amendment <that commit> [--dry-run]

* Both commands take K and the arm label FROM THE CHAIN'S STOP RECORD (``decide_r<k>.json``, or
  ``floor_stop_r<k>.json`` after an ``ENT-FLOOR`` stop, in the chain's journal: ``<tag>_rule.py decide-round`` /
  ``floor-stop``'s output under the chain's own file name), not from a typed K, and refuse one that is not a STOP
  the rule can write or whose read round is below 4 (no Kakuna game is played then). The tool cannot see WHERE the
  file came from, nor WHICH registration's chain wrote it (the two rules print the same record): passing the
  journal's file of the SAME registration as the module is the caller's rule.
* ``fill`` re-verifies the six archive copies (rounds K - 1 and K: every file against its ``finals.json``, then the record
  check, :func:`main.x72.finals.load_final`), copies ``final_model.zip``, ``model_config.json`` and
  ``metadata.json`` of each into its slot (hashed before, in the copy and after; modification times kept), and
  writes beside the slots ``slots_K<K>.json`` (§8.2's file, byte for byte what is to be committed:
  ``{"read_round": K, "slots": {label: sha256 of final_model.zip}}``) and ``amendment_K<K>.md`` (the amendment's
  FACTS: the arm label, K, the six archive paths and sha256; its prose is its author's).
* ``mark`` writes the marker line ``<NAME> KAKUNA SLOTS VERIFIED round=<K> amendment=<the commit>`` ONCE, and only
  when the staged slots file is the stop record's read round's, the commit is on ``main`` (the LOCAL branch of the
  checkout the tool runs from: run it from main, after the push), is the commit that ADDS ``slots_K<K>.json`` (its
  parent carries none) equal to what the archive copies hash to now, its ``PREREG.md`` names every one of the six
  sha256, ``main`` still carries that file, and every slot file hashes equal to its archive copy.

**Nothing is written under a git checkout (the registration dir with it), ``models/`` or the finals archive**: both
commands write only under the slots root, the archive copies are only read, and the REGISTERED slots root is filled
only from the registered finals archive. **Every mismatch is a refusal** (exit 3) that names each problem: a hash, a
slot that holds other bytes or another file or is a symbolic link, a slots file of another read round, a marker of
another round or commit. A slot file is never overwritten with other bytes; the same bytes are left as they are, so
both commands may be re-run (after a hard kill, remove the ``.<file>.tmp-<pid>`` the refusal names first).
``--dry-run`` does every check and prints what would be written; it creates nothing.

The spec is not edited; the check of the PLAYED slot files against the amendment is ``<tag>_rule.py verdict``'s own
(it takes the committed ``slots_K<K>.json``). Nothing here changes a number, a class or a rule of a registration.
What both registrations fix to the same value (the slot offsets, the three slot files, the marker file, the least
read round, the STOP rows) is a module constant here; what differs comes from the parameter set (the seeds, the
archive dir, the registration dir, the rule file's name, the marker line's and the messages' name). Each
registration's ``slots_test.py`` pins every restated value to ITS PREREG, ``read_spec_kakuna.json`` and frozen rule.

Exit codes: 0 done (or the dry run passed), 2 usage, 3 REFUSED. STDLIB ONLY.
"""
from __future__ import annotations

import argparse
import json
import os
import re
import shutil
import subprocess
import sys
from pathlib import Path
from typing import Any, Callable, Dict, List, NamedTuple, Optional, Sequence, Tuple

from main.x72 import finals as F
from main.x72.lineage_spec import LineageSpec
from main.x76 import spec as S
from utils.hashing import sha256_file
from utils.paths import gen3ai_archive_dir, main_models_dir, repo_path

#: the slots live under ``<gen3ai archive>/<the spec's archive_subdir>/kakuna_slots/`` [PREREG §8.2;
#: read_spec_kakuna.json]
SLOTS_SUBDIR = "kakuna_slots"
#: slot name -> the round whose finals it holds, as an offset from the read round K [PREREG §8.1's table;
#: x7N_rule.slot_round]: ``prev_s<seed>`` = round K - 1 (arm ``hi1``), ``end_s<seed>`` = round K (arm ``hi2``)
SLOT_OFFSET = {"prev": -1, "end": 0}
#: the three files a slot receives from its archive copy [PREREG §8.2]
SLOT_FILES = ("final_model.zip", "model_config.json", "metadata.json")
#: the marker file under the slots root [PREREG §8.2]
MARKER = "SLOTS_VERIFIED"
#: the line the read's ``done_marker`` looks for is ``<the registration's name> KAKUNA SLOTS VERIFIED``
#: (:func:`marker_text`) [PREREG §8.2]; this is X76's, the default registration of this module
MARKER_LINE = "X76 KAKUNA SLOTS VERIFIED"
#: a read round below this plays no Kakuna game: no slot is filled [PREREG §8.2; x7N_rule.MIN_READ_ROUND]
MIN_READ_ROUND = 4
#: the STOP rows of the frozen rule's ``next_action``, restated: the arm label of a cross class after a LOOK round,
#: and the floor's [PREREG §6.3; x7N_rule.next_action, equal in X76's and X77's rule on every input]
STOP = "STOP"
ENT_FLOOR = "ENT-FLOOR"
LABEL_OF_OUTCOME = {"LOSS": "DOSE-HARM", "FLAT": "PLATEAU-AT-REACH", "GAIN": "NOT-AT-PLATEAU-AT-CAP"}

EXIT_OK, EXIT_USAGE, EXIT_REFUSED = 0, 2, 3


class SlotsError(ValueError):
    """A stop record, an archive copy, a slot, a slots file, a commit or a marker that is not what §8.2 says: a
    refusal that names every problem, never a guess."""


class Slot(NamedTuple):
    label: str        # prev_s<seed> ... end_s<seed>
    round: int        # the registration's round whose final it holds
    final: F.Final    # the VERIFIED archive copy
    manifest: Path    # that copy's finals.json
    files: Dict[str, str]   # slot file -> the sha256 finals.json records for it


def _sp(spec: Optional[LineageSpec]) -> LineageSpec:
    """The registration's parameter set: the caller's, or X76's (this module's own registration), built from
    ``main.x76.spec``'s tables at each call (a test's stand-in table is seen)."""
    return spec if spec is not None else S.x76_spec()


def reg_dir(spec: Optional[LineageSpec] = None) -> str:
    """The registration dir, repo-relative: where the amendment's ``slots_K<K>.json`` is committed."""
    return str(Path(_sp(spec).prereg).parent)


def slot_labels(spec: Optional[LineageSpec] = None) -> Tuple[str, ...]:
    """The six slot labels in the spec's order [x7N_rule.SLOT_LABELS]."""
    return tuple(f"{slot}_s{seed}" for slot in SLOT_OFFSET for seed in _sp(spec).seeds)


def slots_root(root: Optional[Path] = None, *, spec: Optional[LineageSpec] = None) -> Path:
    return Path(root) if root is not None else gen3ai_archive_dir() / _sp(spec).archive_subdir / SLOTS_SUBDIR


def marker_text(spec: Optional[LineageSpec] = None) -> str:
    """The line the read's ``done_marker`` looks for: ``X76 KAKUNA SLOTS VERIFIED`` / ``X77 KAKUNA SLOTS VERIFIED``."""
    return f"{_sp(spec).name} KAKUNA SLOTS VERIFIED"


def _tag(spec: Optional[LineageSpec]) -> str:
    """The prefix of every line this tool prints: ``[x76 slots]`` / ``[x77 slots]``."""
    return f"[{_sp(spec).tag} slots]"


def slots_name(k: int) -> str:
    return f"slots_K{k}.json"


def marker_line(k: int, commit: str, *, spec: Optional[LineageSpec] = None) -> str:
    return f"{marker_text(spec)} round={k} amendment={commit}"


def check_read_round(k: Any, *, spec: Optional[LineageSpec] = None) -> int:
    hi = _sp(spec).max_rounds
    if isinstance(k, bool) or not isinstance(k, int) or not MIN_READ_ROUND <= k <= hi:
        raise SlotsError(f"read round {k!r} is not one of {MIN_READ_ROUND}..{hi}: a read round below "
                         f"{MIN_READ_ROUND} plays no Kakuna game and no slot is filled (PREREG §8.2)")
    return k


def stop_of(doc: Any, *, spec: Optional[LineageSpec] = None) -> Tuple[int, str, int]:
    """``(the round the arm stopped in, the arm label, the read round K)`` of the chain's STOP record
    (the frozen rule's ``decide-round`` / ``floor-stop`` output), or :class:`SlotsError`. The record must be a STOP
    the frozen rule can write (:data:`LABEL_OF_OUTCOME`, restated and pinned by test to ``next_action``) with K >= 4."""
    sp = _sp(spec)
    nxt = doc.get("next") if isinstance(doc, dict) else None
    if not isinstance(nxt, dict):
        raise SlotsError(f"the stop record is not {sp.rule_name()}'s output: no `next` block")
    k, action, label, rr = doc.get("round"), nxt.get("action"), nxt.get("arm_label"), nxt.get("read_round")
    if isinstance(k, bool) or not isinstance(k, int) or not 1 <= k <= sp.max_rounds:
        raise SlotsError(f"the stop record's round is {k!r}, not one of 1..{sp.max_rounds}")
    if action != STOP:
        raise SlotsError(f"the record of round {k} is {action!r}, not a STOP: the slots are filled only after the arm "
                         f"has stopped (PREREG §8.2)")
    outcome = doc.get("outcome")
    lab = LABEL_OF_OUTCOME.get(outcome) if isinstance(outcome, str) else None
    want: Tuple[Optional[str], Optional[int]] = (None, None)
    if doc.get("floor_fired") is True:
        want = (ENT_FLOOR, k - 1)                             # the floor: the round before the one it fired in
    elif k % sp.cross_back != 0:
        pass                                                  # an odd round has no cross: it stops only at the floor
    elif outcome == "LOSS":
        want = (lab, k - sp.cross_back)                        # the finals of the look before
    elif outcome == "FLAT" or (outcome == "GAIN" and k == sp.max_rounds):
        want = (lab, k)                                       # a GAIN stops the arm only at the cap
    if want[0] is None or (label, rr) != want:
        raise SlotsError(f"the stop record of round {k} names arm label {label!r} and read round {rr!r}, which is not "
                         f"a STOP the rule writes for it (outcome {doc.get('outcome')!r}, floor_fired "
                         f"{doc.get('floor_fired')!r}; the rule gives {want[0]!r} / {want[1]!r})")
    return k, str(label), check_read_round(rr, spec=sp)


def read_stop(decision: Path, *, spec: Optional[LineageSpec] = None) -> Tuple[int, str, int]:
    """:func:`stop_of` the chain's stop record FILE, which must carry the chain's own name for it:
    ``decide_r<k>.json`` (a look's decision) or ``floor_stop_r<k>.json`` (the floor fired), k the record's round."""
    decision = Path(decision)
    try:
        doc = json.loads(decision.read_text(encoding="utf-8"))
    except (OSError, ValueError) as exc:
        raise SlotsError(f"the stop record {decision} is unreadable ({exc})") from exc
    k_stop, label, k = stop_of(doc, spec=spec)
    want = f"floor_stop_r{k_stop}.json" if label == ENT_FLOOR else f"decide_r{k_stop}.json"
    if decision.name != want:
        raise SlotsError(f"{decision}: the chain journals the {label} stop of round {k_stop} as {want}; this file "
                         f"is not named as the chain's record")
    return k_stop, label, k


def load_slots(k: int, *, archive_root: Optional[Path] = None, spec: Optional[LineageSpec] = None) -> List[Slot]:
    """The six slots of read round ``k`` with their VERIFIED archive copies, in the spec's order; every problem of
    every copy in ONE refusal."""
    sp = _sp(spec)
    check_read_round(k, spec=sp)
    out: List[Slot] = []
    probs: List[str] = []
    for slot, off in SLOT_OFFSET.items():
        for seed in sp.seeds:
            try:
                f = F.load_final(k + off, seed, root=archive_root, spec=sp)
                man = F.copy_dir(k + off, seed, archive_root, spec=sp) / F.MANIFEST
                files = F._dict(F._json(man).get("files"))
                out.append(Slot(f"{slot}_s{seed}", k + off, f, man, {n: files[n]["sha256"] for n in SLOT_FILES}))
            except F.FinalsError as exc:
                probs.append(str(exc))
    if probs:
        raise SlotsError("the archive copies do not verify:\n  " + "\n  ".join(probs))
    return out


def slots_doc(k: int, slots: Sequence[Slot]) -> Dict[str, Any]:
    """§8.2's file: ``{"read_round": K, "slots": {label: sha256 of final_model.zip}}``."""
    return {"read_round": k, "slots": {s.label: s.final.sha256 for s in slots}}


def slots_text(doc: Dict[str, Any]) -> str:
    return json.dumps(doc, indent=1) + "\n"


def _inside(path: Path, root: Path) -> bool:
    return (os.path.realpath(path) + os.sep).startswith(os.path.realpath(root) + os.sep)


def _checkout_of(path: Path) -> Optional[Path]:
    """The git checkout ``path`` is in or under (the nearest directory of its real path that holds ``.git``)."""
    p = Path(os.path.realpath(path))
    return next((d for d in (p, *p.parents) if (d / ".git").exists()), None)


def _venue_problems(root: Path, archive_root: Optional[Path], spec: Optional[LineageSpec] = None) -> List[str]:
    """Where the slots may NOT be: any git checkout (the registration dir with it), the run archive, the finals
    archive; and the REGISTERED slots root takes its files from the registered finals archive only."""
    registered = _sp(spec).archive_root()
    finals = registered if archive_root is None else Path(archive_root)
    bad = [(finals, "the finals archive")]
    models = main_models_dir()
    if models is not None:
        bad.append((Path(models), "models/"))
    probs = [f"the slots root {root} is inside {what}" for r, what in bad if _inside(root, r)]
    checkout = _checkout_of(root)
    if checkout is not None:
        probs.append(f"the slots root {root} is inside a git checkout ({checkout}): nothing is written under a "
                     f"checkout or the registration dir")
    if os.path.realpath(root) == os.path.realpath(slots_root(spec=spec)) and \
            os.path.realpath(finals) != os.path.realpath(registered):
        probs.append(f"the registered slots root {root} is filled only from the registered finals archive "
                     f"{registered}, not from {finals}")
    return probs


def _parse_marker(root: Path) -> Optional[str]:
    f = root / MARKER
    return f.read_text(encoding="utf-8") if f.is_file() else None


def state_problems(k: int, slots: Sequence[Slot], root: Path, *, filled: bool) -> List[str]:
    """Why the slots root is NOT (a prefix of) read round ``k``'s slots: another file in a slot, a slot file with
    other bytes, a slots file of another round or with other content. With ``filled`` every slot file must be there."""
    probs: List[str] = []
    for s in slots:
        d = root / s.label
        if d.is_symlink() or (d.exists() and not d.is_dir()):
            probs.append(f"{d}: not a directory of its own (a symbolic link, or a file)")
            continue
        extra = sorted(p.name for p in d.iterdir() if p.name not in SLOT_FILES) if d.is_dir() else []
        if extra:
            dead = [n for n in extra if n.startswith(".") and ".tmp-" in n]
            probs.append(f"{d}: holds {', '.join(extra)}, which no slot receives (a slot holds {', '.join(SLOT_FILES)})"
                         + (f"; {', '.join(dead)} is what an interrupted copy leaves: remove it and re-run"
                            if dead else ""))
        for name in SLOT_FILES:
            f = d / name
            if f.is_symlink():
                probs.append(f"{f}: a symbolic link (a slot holds its own copy)")
                continue
            if not f.is_file():
                if filled:
                    probs.append(f"{f}: missing (the slot is not filled)")
                continue
            got = sha256_file(f)
            if got != s.files[name]:
                probs.append(f"{f}: sha256 {got[:12]}, not the {s.files[name][:12]} that {s.manifest} records "
                             f"(a slot file is never overwritten)")
    want = slots_text(slots_doc(k, slots))
    for f in sorted(root.glob("slots_K*.json")) if root.is_dir() else []:
        if f.name != slots_name(k):
            probs.append(f"{f}: a slots file of another read round (this is read round {k})")
        elif f.read_text(encoding="utf-8") != want:
            probs.append(f"{f}: not what the archive copies of rounds {k - 1} and {k} hash to now")
    return probs


def _copy(src: Path, dst: Path, want: str) -> None:
    """Copy ``src`` to ``dst`` (bytes and times), hashed in the copy and again at the source."""
    tmp = dst.with_name(f".{dst.name}.tmp-{os.getpid()}")
    try:
        shutil.copy2(src, tmp)
        got = sha256_file(tmp)
        if got != want or sha256_file(src) != want:
            raise SlotsError(f"{src}: sha256 {got[:12]} in the copy, {want[:12]} in finals.json: nothing was written "
                             f"to {dst}")
        os.replace(tmp, dst)
    finally:
        if tmp.exists():
            tmp.unlink()


def amendment_text(k_stop: int, label: str, k: int, slots: Sequence[Slot], root: Path, decision: Path, *,
                   spec: Optional[LineageSpec] = None) -> str:
    """The amendment's FACTS (§8.2: "records the arm label, K, and the six (archive path, sha256) of rounds K - 1
    and K, from each archive copy's finals.json"), as a fragment its author pastes under a dated heading."""
    sp = _sp(spec)
    rows = "\n".join(
        f"| `{s.label}` | {s.round} | `{s.final.path}` | {s.final.step:,} | `{s.final.sha256}` | "
        f"`{sha256_file(s.manifest)}` |" for s in slots)
    return (
        f"<!-- written by `python -m {sp.module('slots')} fill`: FACTS only. The amendment's prose (its date, what "
        f"was known and what was not read, \"changes nothing else\") is its author's. -->\n\n"
        f"**Arm label `{label}`; read round K = {k}.** The chain's stop record `{decision}` (round {k_stop}): "
        f"`next.action` `STOP`, `next.arm_label` `{label}`, `next.read_round` {k}. The six archive copies of rounds "
        f"{k - 1} and {k} verify (every file against its `finals.json`, then the record check: what `python -m "
        f"{sp.module('finals')} verify --round {k - 1}` and `--round {k}` run). The `final_model.zip` column is "
        f"committed beside this file as [`{slots_name(k)}`]({slots_name(k)}):\n\n"
        f"| slot | round | archive copy | recorded step | `final_model.zip` sha256 | its `finals.json` sha256 |\n"
        f"|---|---|---|---|---|---|\n{rows}\n\n"
        f"**The slots.** Each `{root}/<slot>/` received `{'`, `'.join(SLOT_FILES)}` from its archive copy; every "
        f"one of the {len(slots) * len(SLOT_FILES)} files hashes equal to its entry in that copy's `finals.json`. "
        f"The marker line `{marker_text(sp)} round={k} amendment=<this commit>` is written to `{root / MARKER}` by "
        f"`python -m {sp.module('slots')} mark --decision {decision} --amendment <this commit>`, only after this commit "
        f"is on main.\n")


def fill(decision: Path, *, archive_root: Optional[Path] = None, root: Optional[Path] = None, dry_run: bool = False,
         say: Callable[[str], None] = print, spec: Optional[LineageSpec] = None) -> Dict[str, Any]:
    """§8.2 up to the commit: verify, copy, hash, stage ``slots_K<K>.json`` and the amendment's facts. Returns
    ``{read_round, arm_label, slots_file, amendment_file, doc}``. ``dry_run`` checks everything and writes nothing."""
    sp = _sp(spec)
    decision, root, tag = Path(decision), slots_root(root, spec=sp), _tag(sp)
    k_stop, label, k = read_stop(decision, spec=sp)
    slots = load_slots(k, archive_root=archive_root, spec=sp)
    probs = _venue_problems(root, archive_root, sp) + state_problems(k, slots, root, filled=False)
    marker = _parse_marker(root)
    if marker is not None and not marker.startswith(f"{marker_text(sp)} round={k} "):
        probs.append(f"{root / MARKER} already holds {marker.strip()!r}: not read round {k}'s marker")
    if probs:
        raise SlotsError(f"the slots root is not read round {k}'s:\n  " + "\n  ".join(probs))
    todo = [(s, n) for s in slots for n in SLOT_FILES if not (root / s.label / n).is_file()]
    text, sf, af = slots_text(slots_doc(k, slots)), root / slots_name(k), root / f"amendment_K{k}.md"
    out = {"read_round": k, "arm_label": label, "slots_file": str(sf), "amendment_file": str(af),
           "doc": slots_doc(k, slots)}
    if marker is not None:
        if todo or not sf.is_file():
            raise SlotsError(f"{root / MARKER} holds the marker line and {len(todo)} slot file(s) or {sf.name} are "
                             f"missing: marked slots are never written again")
        say(f"{tag} FILLED and MARKED before ({marker.strip()}): every slot file hashes equal to its archive "
            f"copy; nothing was written")
        return out
    say(f"{tag} arm label {label} (stopped in round {k_stop}); read round K = {k}; slots root {root}")
    for s in slots:
        new = [n for n in SLOT_FILES if (s, n) in todo]
        say(f"  {s.label} <- round {s.round} {Path(s.final.path).parent} (step {s.final.step:,}, final_model.zip "
            f"sha256 {s.final.sha256}): " + (f"copy {', '.join(new)}" if new else "already holds the same bytes"))
    if dry_run:
        say(f"{tag} DRY RUN: nothing was written. Would write {len(todo)} slot file(s), {sf} and {af}:\n"
            + text.rstrip("\n"))
        return out
    for s, n in todo:
        (root / s.label).mkdir(parents=True, exist_ok=True)
        _copy(Path(s.final.path).with_name(n), root / s.label / n, s.files[n])
    left = state_problems(k, slots, root, filled=False) + [
        f"{root / s.label / n}: missing after the copy" for s in slots for n in SLOT_FILES
        if not (root / s.label / n).is_file()]
    if left:
        raise SlotsError("the slots do not hash equal to their archive copies:\n  " + "\n  ".join(left))
    for f, body in ((sf, text), (af, amendment_text(k_stop, label, k, slots, root, decision, spec=sp))):
        if f.is_file() and f.read_text(encoding="utf-8") == body:
            continue                                          # a re-run: the same bytes are left as they are
        tmp = f.with_name(f".{f.name}.tmp-{os.getpid()}")
        tmp.write_text(body, encoding="utf-8")
        os.replace(tmp, f)
    say(f"{tag} FILLED: {len(slots) * len(SLOT_FILES)} slot files hash equal to their archive copies.\n"
        f"  next: commit {sf} as {reg_dir(sp)}/{slots_name(k)} WITH the dated amendment ({af} holds its facts), after "
        f"the end line of every chain that checks the registration dir; then\n"
        f"  python -m {sp.module('slots')} mark --decision {decision} --amendment <that commit>")
    return out


def _git(repo: Path, run: Callable[..., Any], *args: str) -> Tuple[int, str]:
    """One read-only git call in ``repo``, with no ``GIT_*`` variable of the caller's shell (a ``GIT_DIR`` there
    would answer for another repository)."""
    env = {k: v for k, v in os.environ.items() if not k.startswith("GIT_")}
    got = run(["git", "-C", str(repo), *args], capture_output=True, text=True, encoding="utf-8", errors="replace",
              env=env)
    return got.returncode, got.stdout or ""


def commit_problems(commit: str, k: int, slots: Sequence[Slot], *, repo: Path,
                    run: Callable[..., Any] = subprocess.run,
                    spec: Optional[LineageSpec] = None) -> Tuple[Optional[str], List[str]]:
    """``(the full sha, why it is NOT the amendment's commit)``: it must exist, be on ``main`` (the local branch),
    ADD ``slots_K<K>.json`` (its parent carries none) equal to the archive copies' sha256 now, name every one of the
    six in its ``PREREG.md``, and ``main`` must still carry that slots file."""
    sp = _sp(spec)
    if not re.fullmatch(r"[0-9a-f]{7,40}", str(commit)):
        return None, [f"{commit!r} is not a commit sha (7..40 hex digits)"]
    rc, out = _git(repo, run, "rev-parse", "--verify", "--quiet", f"{commit}^{{commit}}")
    sha = out.strip()
    if rc != 0 or not re.fullmatch(r"[0-9a-f]{40}", sha):
        return None, [f"{commit!r} is not a commit of {repo}"]
    probs: List[str] = []
    if _git(repo, run, "merge-base", "--is-ancestor", sha, "refs/heads/main")[0] != 0:
        probs.append(f"the commit {sha[:9]} is not on main (the marker is written only after the amendment is on "
                     f"main)")
    rel, want = f"{reg_dir(sp)}/{slots_name(k)}", slots_doc(k, slots)
    for ref, who in ((sha, f"the commit {sha[:9]}"), ("refs/heads/main", "main")):
        rc, text = _git(repo, run, "show", f"{ref}:{rel}")
        try:
            got = json.loads(text) if rc == 0 else None
        except ValueError:
            got = None
        if got != want:
            probs.append(f"{who} does not carry {rel} equal to the archive copies' sha256 "
                         + ("(no such file, or not JSON)" if got is None else f"(it names {got!r})"))
    if _git(repo, run, "cat-file", "-e", f"{sha}^:{rel}")[0] == 0:
        probs.append(f"the parent of the commit {sha[:9]} already carries {rel}: {sha[:9]} is not the amendment's "
                     f"commit (the one that adds it)")
    rc, prereg = _git(repo, run, "show", f"{sha}:{sp.prereg}")
    missing = [s.label for s in slots if rc != 0 or s.final.sha256 not in prereg]
    if missing:
        probs.append(f"{sp.prereg} at the commit {sha[:9]} does not name the sha256 of {', '.join(missing)}: the "
                     f"amendment records the six (PREREG §8.2)")
    return sha, probs


def mark(decision: Path, commit: str, *, archive_root: Optional[Path] = None, root: Optional[Path] = None,
         repo: Optional[Path] = None, dry_run: bool = False, run: Callable[..., Any] = subprocess.run,
         say: Callable[[str], None] = print, spec: Optional[LineageSpec] = None) -> str:
    """Write the marker line ONCE, after every check of the module docstring. Returns the line. ``dry_run`` checks
    everything and writes nothing."""
    sp = _sp(spec)
    root, repo, tag = slots_root(root, spec=sp), Path(repo) if repo is not None else repo_path(), _tag(sp)
    _k_stop, _label, k_read = read_stop(decision, spec=sp)
    staged = sorted(root.glob("slots_K*.json")) if root.is_dir() else []
    if len(staged) != 1:
        raise SlotsError(f"{root} holds {len(staged)} slots file(s) ({', '.join(f.name for f in staged) or 'none'}), "
                         f"not exactly one: run `fill` first")
    m = re.fullmatch(r"slots_K(\d+)\.json", staged[0].name)
    try:
        k = check_read_round(json.loads(staged[0].read_text(encoding="utf-8")).get("read_round"), spec=sp)
    except (ValueError, AttributeError) as exc:
        raise SlotsError(f"{staged[0]}: not a slots file ({exc})") from exc
    if m is None or int(m.group(1)) != k:
        raise SlotsError(f"{staged[0]}: named for another read round than the {k} it holds")
    if k != k_read:
        raise SlotsError(f"{staged[0]} is read round {k}'s and the stop record {decision} names read round {k_read}")
    slots = load_slots(k, archive_root=archive_root, spec=sp)
    probs = _venue_problems(root, archive_root, sp) + state_problems(k, slots, root, filled=True)
    sha, cprobs = commit_problems(commit, k, slots, repo=repo, run=run, spec=sp)
    probs += cprobs
    line = marker_line(k, sha or commit, spec=sp)
    marker = _parse_marker(root)
    if marker is not None and marker != line + "\n":
        probs.append(f"{root / MARKER} already holds {marker.strip()!r}, not {line!r} (the marker is written ONCE)")
    if probs:
        raise SlotsError(f"read round {k}'s marker is NOT written:\n  " + "\n  ".join(probs))
    if marker is not None:
        say(f"{tag} MARKED before: {root / MARKER} holds {line!r}; nothing was written")
    elif dry_run:
        say(f"{tag} DRY RUN: nothing was written. Would write to {root / MARKER}:\n{line}")
    else:
        try:
            with open(root / MARKER, "x", encoding="utf-8") as f:
                f.write(line + "\n")
        except FileExistsError as exc:
            raise SlotsError(f"{root / MARKER} appeared while this ran (another `mark`?): nothing was written "
                             f"over it") from exc
        say(f"{tag} MARKED: {root / MARKER} holds {line!r}; the six slot files are no longer WAITING "
            f"(`python -m main.reads status`)")
    return line


def main(argv: Optional[Sequence[str]] = None, *, spec: Optional[LineageSpec] = None) -> int:
    """The CLI of ONE registration: X76's, or ``spec``'s when a thin entry point (:mod:`main.x77.slots`) passes its
    own. No flag names the registration."""
    sp = _sp(spec)
    ap = argparse.ArgumentParser(
        prog=f"python -m {sp.module('slots')}",
        description=f"{sp.name}'s SLOTS STEP (PREREG §8.2, the one planned amendment): the six Kakuna read slots, "
                    f"their sha256 file, the marker.")
    sub = ap.add_subparsers(dest="cmd", required=True)
    for name, text in (("fill", "verify the six archive copies, fill the slots, stage slots_K<K>.json"),
                       ("mark", "write the marker line, once the amendment's commit is on main")):
        q = sub.add_parser(name, help=text)
        q.add_argument("--decision", type=Path, required=True,
                       help="the chain's STOP record (decide_r<k>.json or floor_stop_r<k>.json): K and the arm label "
                            "are read from it")
        if name == "mark":
            q.add_argument("--amendment", required=True, help="the commit that adds the amendment and "
                                                              "slots_K<K>.json, on main")
        q.add_argument("--archive-root", type=Path, default=None,
                       help=f"default: <gen3ai archive>/{sp.archive_subdir}/finals")
        q.add_argument("--slots-root", type=Path, default=None,
                       help=f"default: <gen3ai archive>/{sp.archive_subdir}/{SLOTS_SUBDIR} (the spec's)")
        q.add_argument("--dry-run", action="store_true", help="check everything, print the plan, write nothing")
    a = ap.parse_args(argv)
    paths = {k: (None if v is None else Path(os.path.abspath(v))) for k, v in vars(a).items()
             if k in ("archive_root", "slots_root", "decision")}
    assert paths["decision"] is not None
    try:
        if a.cmd == "fill":
            fill(paths["decision"], archive_root=paths["archive_root"], root=paths["slots_root"], dry_run=a.dry_run,
                 spec=sp)
        else:
            mark(paths["decision"], a.amendment, archive_root=paths["archive_root"], root=paths["slots_root"],
                 dry_run=a.dry_run, spec=sp)
    except (SlotsError, OSError) as exc:                      # a file that cannot be read or written is a refusal too
        print(f"{_tag(sp)} REFUSED: {exc}", file=sys.stderr)
        return EXIT_REFUSED
    return EXIT_OK


if __name__ == "__main__":
    sys.exit(main())
