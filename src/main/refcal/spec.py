"""G1 REF-CAL's tables: the committed file manifest, the four legs and the names each leg is played under.

The registration is :data:`PREREG` (§3 the files, §5 the cross and its four legs). The files are NOT restated
here: they are read from the committed manifest :data:`MANIFEST` (``files.json``, schema ``g1_refcal_files_v1``;
``make_files.py`` beside it is the frozen record of how it was made): **47 calibrated files** (rows: every file a
banked Kakuna read calibrated, in the three families ``c0`` / ``swap`` / ``b1``) and **7 fixed references**
(columns). :func:`manifest` loads it and refuses one that is not the registered shape.

A file is read ONLY at the absolute path the manifest names and ONLY at its registered sha256: :func:`load`
re-hashes it and, for an archived final, reads the archive step's record beside it (``finals_json``). A file that
is gone or moved is a :class:`SpecError` naming it; nothing is ever substituted.

The cross is played once a LEG (:data:`LEGS`): three registered team panels (``main.h2h play-many --panel <leg>``,
both sides draw from the panel) and ``pool`` (the players' eval team builder, no panel), which is REPORTED beside
the three and decides nothing. STDLIB and ``utils.paths`` only (it sits under the cross's plan, which must not open
a CUDA context).
"""
from __future__ import annotations

import hashlib
import json
from dataclasses import dataclass
from pathlib import Path
from typing import Any, Dict, List, Mapping, Optional, Sequence, Tuple

from utils.paths import repo_path

PREREG = "designs/research_state/measurements/g1_refcal_2026-12-19/PREREG.md"
#: the committed file manifest, repo-relative (read through ``utils.paths.repo_path``)
MANIFEST = "designs/research_state/measurements/g1_refcal_2026-12-19/files.json"
SCHEMA = "g1_refcal_files_v1"
#: the pin every file was trained at and the cross is played at: X73's play pin (``main.refcal.cross`` holds the
#: two equal), and the manifest's ``play_pin``
PLAY_PIN = "15136b61634b667bb9da5ccc6647ff9265238829"
#: the h2h ``--label``
LABEL = "g1_refcal"
#: the four legs [PREREG §5]: three registered panels, then the players' eval team builder (no ``--panel``)
LEGS = ("forum72", "heldout72_hpfix", "p72", "pool")
POOL = "pool"
#: mirrored pairs a cell [PREREG §5]; the manifest's ``pairs``
PAIRS = 500
N_CALIBRATED, N_REFERENCES = 47, 7
FAMILIES = ("c0", "swap", "b1")
#: a rehearsal's rows: the first calibrated file of each family, in manifest order
REHEARSAL_ROWS = ("b200_s5101", "c0_s3501", "s300_s7321")
REHEARSAL_FAMILY = "refcal_rehearsal_h2h"
REHEARSAL_RULE = "a rehearsal of main.refcal.cross's tool path: no registered read, no class"
#: the file a ``finals_json`` record must name at the registered sha256
FINAL = "final_model.zip"


class SpecError(Exception):
    """A manifest that is not the registered one, or a registered file that is gone, moved or off its record."""


@dataclass(frozen=True)
class File:
    """One registered file that verified: what the cross's plan names. ``step`` and ``seed`` are the calibrated
    files' (a reference carries neither in the manifest)."""
    id: str
    sha256: str
    path: str
    step: Optional[int] = None
    seed: Optional[int] = None


def sha256_of(path: Path) -> str:
    h = hashlib.sha256()
    with open(path, "rb") as f:
        for block in iter(lambda: f.read(1 << 20), b""):
            h.update(block)
    return h.hexdigest()


def _is_sha(x: Any) -> bool:
    return isinstance(x, str) and len(x) == 64 and all(ch in "0123456789abcdef" for ch in x)


def _entry_problems(kind: str, n: int, e: Any) -> List[str]:
    if not isinstance(e, dict):
        return [f"{kind}[{n}] is not an object"]
    probs = []
    if not isinstance(e.get("id"), str) or not e.get("id"):
        probs.append(f"{kind}[{n}] has no id")
    if not _is_sha(e.get("sha256")):
        probs.append(f"{kind}[{n}] ({e.get('id')}): sha256 is not 64 lower-case hex digits")
    path = e.get("path")
    if not isinstance(path, str) or not Path(path).is_absolute() or not path.endswith(".zip"):
        probs.append(f"{kind}[{n}] ({e.get('id')}): path {path!r} is not an absolute .zip")
    if kind == "calibrated":
        if e.get("family") not in FAMILIES:
            probs.append(f"calibrated[{n}] ({e.get('id')}): family {e.get('family')!r} is not one of {FAMILIES}")
        if not all(isinstance(e.get(k), int) and not isinstance(e.get(k), bool) for k in ("step", "seed")):
            probs.append(f"calibrated[{n}] ({e.get('id')}): step and seed are integers")
        fj = e.get("finals_json", 0)
        if fj is not None and not (isinstance(fj, str) and Path(fj).is_absolute()):
            probs.append(f"calibrated[{n}] ({e.get('id')}): finals_json {fj!r} is neither null nor an absolute path")
    return probs


def manifest() -> Dict[str, Any]:
    """The committed manifest, validated: the schema, the play pin, the three panels, the pairs, 47 calibrated
    files and 7 references with unique ids and sha256 (so no reference is among the calibrated), and
    :data:`REHEARSAL_ROWS` the first file of each family. :class:`SpecError` names every problem. No file is
    opened but the manifest: :func:`load` verifies the files."""
    path = repo_path(MANIFEST)
    try:
        doc = json.loads(path.read_text(encoding="utf-8"))
    except (OSError, ValueError) as exc:
        raise SpecError(f"{path}: unreadable ({exc})") from exc
    if not isinstance(doc, dict):
        raise SpecError(f"{path}: not an object")
    want = {"schema": SCHEMA, "play_pin": PLAY_PIN, "panels": list(LEGS[:3]), "pairs": PAIRS}
    off = {k: doc.get(k) for k, v in want.items() if doc.get(k) != v}
    probs = [f"names {off}, not {({k: want[k] for k in off})}"] if off else []
    cal, ref = doc.get("calibrated"), doc.get("references")
    if not isinstance(cal, list) or not isinstance(ref, list):
        raise SpecError(f"{path}: " + "; ".join([*probs, "calibrated and references are lists"]))
    if (len(cal), len(ref)) != (N_CALIBRATED, N_REFERENCES):
        probs.append(f"{len(cal)} calibrated files and {len(ref)} references, not {N_CALIBRATED} and {N_REFERENCES}")
    probs += [p for n, e in enumerate(cal) for p in _entry_problems("calibrated", n, e)]
    probs += [p for n, e in enumerate(ref) for p in _entry_problems("references", n, e)]
    if not probs:
        for key in ("id", "sha256"):
            seen = [e[key] for e in (*cal, *ref)]
            twice = sorted({x for x in seen if seen.count(x) > 1})
            if twice:
                probs.append(f"{key} named twice among the {len(seen)} files: {twice}")
        first: Dict[str, str] = {}
        for e in cal:
            first.setdefault(e["family"], e["id"])
        if tuple(first.values()) != REHEARSAL_ROWS:
            probs.append(f"the first calibrated file of each family is {tuple(first.values())}, not the rehearsal's "
                         f"rows {REHEARSAL_ROWS}")
    if probs:
        raise SpecError(f"{path}: " + "; ".join(probs))
    out: Dict[str, Any] = doc
    return out


def rehearsal_entries(doc: Mapping[str, Any]) -> List[Dict[str, Any]]:
    """The manifest's calibrated entries a rehearsal plays (:data:`REHEARSAL_ROWS`, in manifest order)."""
    return [e for e in doc["calibrated"] if e["id"] in REHEARSAL_ROWS]


def problems(e: Mapping[str, Any]) -> Sequence[str]:
    """Why the manifest entry ``e`` is NOT the registered file (``[]`` = it is): it exists at its registered path,
    hashes to its registered sha256 and, with a ``finals_json``, that record names it at the same sha256."""
    z = Path(e["path"])
    if not z.is_file():
        return [f"{e['id']}: {z} is GONE ({PREREG} names this file; nothing is substituted)"]
    got = sha256_of(z)
    if got != e["sha256"]:
        return [f"{e['id']}: {z} has sha256 {got[:12]}, not the registered {e['sha256'][:12]}: the file moved"]
    fj = e.get("finals_json")
    if fj is None:
        return []
    try:
        rec = json.loads(Path(fj).read_text(encoding="utf-8"))
    except (OSError, ValueError) as exc:
        return [f"{e['id']}: {fj}: unreadable ({exc})"]
    files = rec.get("files") if isinstance(rec, dict) else None
    ent = files.get(FINAL) if isinstance(files, dict) else None
    named = ent.get("sha256") if isinstance(ent, dict) else None
    if named != e["sha256"]:
        return [f"{e['id']}: {fj} records {FINAL} at sha256 {str(named)[:12]}, not the registered "
                f"{e['sha256'][:12]}"]
    return []


def load(entries: Sequence[Mapping[str, Any]], *, verify: bool = True) -> List[File]:
    """The manifest ``entries`` as :class:`File`, in order. With ``verify`` (the default; the plan's) each file is
    re-hashed at its registered path and checked against its record: :class:`SpecError` names every problem of
    every entry. ``verify=False`` opens no file (the names of a plan that was already verified)."""
    probs = [x for e in entries for x in problems(e)] if verify else []
    if probs:
        raise SpecError("; ".join(probs))
    return [File(id=e["id"], sha256=e["sha256"], path=e["path"], step=e.get("step"), seed=e.get("seed"))
            for e in entries]


def _leg(leg: str) -> str:
    if leg not in LEGS:
        raise SpecError(f"leg {leg!r} is not one of {list(LEGS)}")
    return leg


def panel_of(leg: str) -> Optional[str]:
    """The ``--panel`` of a leg: its own name, or None for ``pool`` (the players' eval team builder)."""
    return None if _leg(leg) == POOL else leg


def leg_names(leg: str, rehearsal: bool = False) -> Tuple[str, str]:
    """``(family, request)`` a leg is played under; a rehearsal has the one rehearsal family and its own request."""
    _leg(leg)
    return (REHEARSAL_FAMILY, f"refcal_rehearsal_{leg}") if rehearsal else (f"refcal_{leg}_h2h", f"refcal_{leg}")


def family_rule(leg: str) -> str:
    """The rule text a leg's family is registered with."""
    if panel_of(leg) is None:
        teams = "the players' eval team builder (no panel): REPORTED beside, decides nothing"
    else:
        teams = f"both sides draw from the registered panel {leg}"
    return (f"{PREREG} §5: REF-CAL leg {leg}: {N_CALIBRATED} calibrated files x {N_REFERENCES} fixed references, "
            f"{N_CALIBRATED * N_REFERENCES} cells x {PAIRS} mirrored pairs, {teams}; ONE look; the class is "
            f"refcal_rule.py's over the three U legs")
