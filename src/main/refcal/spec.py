"""The fixed-reference cross's tables: the registrations, each one's committed file manifest, the four legs and
the names each leg is played under.

A REGISTRATION (:class:`Registration`, :data:`REGISTRATIONS`) is one registered read that plays the cross: its
PREREG, its manifest, its registered shape (rows x references, the row families, a rehearsal's rows) and the names
its legs are played under. ``g1`` (the default) is G1 REF-CAL: **47 calibrated files** (every file a banked Kakuna
read calibrated, in the three families ``c0`` / ``swap`` / ``b1``) against **7 fixed references**. ``g3_sixes`` is
G3 SIXES' gate cross: **6 rows** (three control files ``ctl``, three lever forks ``six``) against the same count of
references. Every registration plays the SAME protocol: the play pin :data:`PLAY_PIN`, the four :data:`LEGS`,
:data:`PAIRS` mirrored pairs a cell.

The files are NOT restated here: they are read from the registration's committed manifest (``files.json`` beside
its PREREG; rows under ``calibrated``, columns under ``references``). :func:`manifest` loads it and refuses one
that is not the registered shape.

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

#: the pin every file was trained at and the cross is played at: X73's play pin (``main.refcal.cross`` holds the
#: two equal), and every manifest's ``play_pin``
PLAY_PIN = "15136b61634b667bb9da5ccc6647ff9265238829"
#: the four legs [G1's PREREG §5]: three registered panels, then the players' eval team builder (no ``--panel``)
LEGS = ("forum72", "heldout72_hpfix", "p72", "pool")
POOL = "pool"
#: mirrored pairs a cell [G1's PREREG §5]; every manifest's ``pairs``
PAIRS = 500
REHEARSAL_RULE = "a rehearsal of main.refcal.cross's tool path: no registered read, no class"
#: the file a ``finals_json`` record must name at the registered sha256
FINAL = "final_model.zip"


class SpecError(Exception):
    """A registration that is not known, a manifest that is not the registered one, or a registered file that is
    gone, moved or off its record."""


@dataclass(frozen=True)
class Registration:
    """One registered read that plays the cross. Every count, name and wording a leg carries derives from it."""
    name: str
    #: the PREREG and the committed file manifest, repo-relative (read through ``utils.paths.repo_path``)
    prereg: str
    manifest: str
    #: the manifest's ``schema``
    schema: str
    #: the registered shape: rows (the manifest's ``calibrated``) and columns (its ``references``)
    n_rows: int
    n_refs: int
    #: the row families, and a rehearsal's rows: each the FIRST row of its family, in manifest order
    families: Tuple[str, ...]
    rehearsal_rows: Tuple[str, ...]
    #: the h2h ``--label`` of a leg and of a rehearsal
    label: str
    rehearsal_label: str
    #: family ``<prefix>_<leg>_h2h``, request and cross ``<prefix>_<leg>``; a rehearsal: family
    #: ``<prefix>_rehearsal_h2h``, request ``<prefix>_rehearsal_<leg>``
    prefix: str
    #: ``report.json``'s ``schema``
    report_schema: str
    #: what a leg is a leg of, in the family rule's text
    what: str
    #: the frozen rule file beside the PREREG, which reads the three panel legs' ``report.json``
    rule_file: str
    #: the PREREG section that registers the cross ("" = the rule text names the PREREG alone)
    section: str = ""

    @property
    def n_cells(self) -> int:
        return self.n_rows * self.n_refs

    @property
    def rehearsal_family(self) -> str:
        return f"{self.prefix}_rehearsal_h2h"

    @property
    def cite(self) -> str:
        """The PREREG as the family rule cites it: its path, and the cross's section when one is registered."""
        return f"{self.prereg} {self.section}" if self.section else self.prereg


DEFAULT_REGISTRATION = "g1"
REGISTRATIONS: Dict[str, Registration] = {r.name: r for r in (
    Registration(
        name="g1", prereg="designs/research_state/measurements/g1_refcal_2026-12-19/PREREG.md",
        manifest="designs/research_state/measurements/g1_refcal_2026-12-19/files.json",
        schema="g1_refcal_files_v1", n_rows=47, n_refs=7, families=("c0", "swap", "b1"),
        rehearsal_rows=("b200_s5101", "c0_s3501", "s300_s7321"), label="g1_refcal",
        rehearsal_label="refcal_rehearsal", prefix="refcal", report_schema="g1_refcal_leg_v1", what="REF-CAL",
        rule_file="refcal_rule.py", section="§5"),
    Registration(
        name="g3_sixes", prereg="designs/research_state/measurements/g3_sixes_2026-12-20/PREREG.md",
        manifest="designs/research_state/measurements/g3_sixes_2026-12-20/files.json",
        schema="g3_sixes_files_v1", n_rows=6, n_refs=7, families=("ctl", "six"),
        rehearsal_rows=("ctl_s7381",), label="g3_sixes", rehearsal_label="g3sixes_rehearsal", prefix="g3sixes",
        report_schema="g3_sixes_leg_v1", what="G3 SIXES gate cross", rule_file="g3_rule.py", section="§6"),
)}


def registration(name: str = DEFAULT_REGISTRATION) -> Registration:
    """The registration ``name`` (:data:`REGISTRATIONS`); an unknown name is a :class:`SpecError`."""
    try:
        return REGISTRATIONS[name]
    except (KeyError, TypeError):
        raise SpecError(f"registration {name!r} is not one of {sorted(REGISTRATIONS)}") from None


#: G1's own constants (the default registration's), under the names they have always had
_G1 = REGISTRATIONS[DEFAULT_REGISTRATION]
PREREG, MANIFEST, SCHEMA, LABEL = _G1.prereg, _G1.manifest, _G1.schema, _G1.label
N_CALIBRATED, N_REFERENCES = _G1.n_rows, _G1.n_refs
FAMILIES, REHEARSAL_ROWS, REHEARSAL_FAMILY = _G1.families, _G1.rehearsal_rows, _G1.rehearsal_family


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


def _entry_problems(kind: str, n: int, e: Any, families: Tuple[str, ...]) -> List[str]:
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
        if e.get("family") not in families:
            probs.append(f"calibrated[{n}] ({e.get('id')}): family {e.get('family')!r} is not one of {families}")
        if not all(isinstance(e.get(k), int) and not isinstance(e.get(k), bool) for k in ("step", "seed")):
            probs.append(f"calibrated[{n}] ({e.get('id')}): step and seed are integers")
        fj = e.get("finals_json", 0)
        if fj is not None and not (isinstance(fj, str) and Path(fj).is_absolute()):
            probs.append(f"calibrated[{n}] ({e.get('id')}): finals_json {fj!r} is neither null nor an absolute path")
    return probs


def manifest(registration_name: str = DEFAULT_REGISTRATION) -> Dict[str, Any]:
    """The registration's committed manifest, validated: the schema, the play pin, the three panels, the pairs,
    the registered count of calibrated files and references (G1: 47 and 7) with unique ids and sha256 (so no
    reference is among the calibrated), and the rehearsal's rows each the first file of its family, in manifest
    order. :class:`SpecError` names every problem. No file is opened but the manifest: :func:`load` verifies the
    files."""
    reg = registration(registration_name)
    path = repo_path(reg.manifest)
    try:
        doc = json.loads(path.read_text(encoding="utf-8"))
    except (OSError, ValueError) as exc:
        raise SpecError(f"{path}: unreadable ({exc})") from exc
    if not isinstance(doc, dict):
        raise SpecError(f"{path}: not an object")
    want = {"schema": reg.schema, "play_pin": PLAY_PIN, "panels": list(LEGS[:3]), "pairs": PAIRS}
    off = {k: doc.get(k) for k, v in want.items() if doc.get(k) != v}
    probs = [f"names {off}, not {({k: want[k] for k in off})}"] if off else []
    cal, ref = doc.get("calibrated"), doc.get("references")
    if not isinstance(cal, list) or not isinstance(ref, list):
        raise SpecError(f"{path}: " + "; ".join([*probs, "calibrated and references are lists"]))
    if (len(cal), len(ref)) != (reg.n_rows, reg.n_refs):
        probs.append(f"{len(cal)} calibrated files and {len(ref)} references, not {reg.n_rows} and {reg.n_refs}")
    probs += [p for n, e in enumerate(cal) for p in _entry_problems("calibrated", n, e, reg.families)]
    probs += [p for n, e in enumerate(ref) for p in _entry_problems("references", n, e, reg.families)]
    if not probs:
        for key in ("id", "sha256"):
            seen = [e[key] for e in (*cal, *ref)]
            twice = sorted({x for x in seen if seen.count(x) > 1})
            if twice:
                probs.append(f"{key} named twice among the {len(seen)} files: {twice}")
        first: Dict[str, str] = {}
        for e in cal:
            first.setdefault(e["family"], e["id"])
        firsts = tuple(first.values())
        if len(reg.rehearsal_rows) == len(reg.families):         # a row a family: the firsts ARE the rehearsal
            if firsts != reg.rehearsal_rows:
                probs.append(f"the first calibrated file of each family is {firsts}, not the rehearsal's "
                             f"rows {reg.rehearsal_rows}")
        else:                                                    # a rehearsal of some families' first rows
            missing = tuple(f for f in reg.families if f not in first)
            if missing:
                probs.append(f"no calibrated file of the families {missing}")
            if tuple(x for x in firsts if x in reg.rehearsal_rows) != reg.rehearsal_rows:
                probs.append(f"the first calibrated file of each family is {firsts}, which does not hold the "
                             f"rehearsal's rows {reg.rehearsal_rows} in order")
    if probs:
        raise SpecError(f"{path}: " + "; ".join(probs))
    out: Dict[str, Any] = doc
    return out


def rehearsal_entries(doc: Mapping[str, Any], registration_name: str = DEFAULT_REGISTRATION) -> List[Dict[str, Any]]:
    """The manifest's calibrated entries a rehearsal plays (the registration's ``rehearsal_rows``, in manifest
    order)."""
    rows = registration(registration_name).rehearsal_rows
    return [e for e in doc["calibrated"] if e["id"] in rows]


def problems(e: Mapping[str, Any], registration_name: str = DEFAULT_REGISTRATION) -> Sequence[str]:
    """Why the manifest entry ``e`` is NOT the registered file (``[]`` = it is): it exists at its registered path,
    hashes to its registered sha256 and, with a ``finals_json``, that record names it at the same sha256."""
    z = Path(e["path"])
    if not z.is_file():
        prereg = registration(registration_name).prereg
        return [f"{e['id']}: {z} is GONE ({prereg} names this file; nothing is substituted)"]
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


def load(entries: Sequence[Mapping[str, Any]], *, verify: bool = True,
         registration_name: str = DEFAULT_REGISTRATION) -> List[File]:
    """The manifest ``entries`` as :class:`File`, in order. With ``verify`` (the default; the plan's) each file is
    re-hashed at its registered path and checked against its record: :class:`SpecError` names every problem of
    every entry. ``verify=False`` opens no file (the names of a plan that was already verified)."""
    probs = [x for e in entries for x in problems(e, registration_name)] if verify else []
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


def leg_names(leg: str, rehearsal: bool = False, registration_name: str = DEFAULT_REGISTRATION) -> Tuple[str, str]:
    """``(family, request)`` a leg is played under; a rehearsal has the registration's one rehearsal family and its
    own request."""
    _leg(leg)
    reg = registration(registration_name)
    if rehearsal:
        return reg.rehearsal_family, f"{reg.prefix}_rehearsal_{leg}"
    return f"{reg.prefix}_{leg}_h2h", f"{reg.prefix}_{leg}"


def cross_name(leg: str, registration_name: str = DEFAULT_REGISTRATION) -> str:
    """The name a leg's cross carries in its plan and its report."""
    return f"{registration(registration_name).prefix}_{_leg(leg)}"


def family_rule(leg: str, registration_name: str = DEFAULT_REGISTRATION) -> str:
    """The rule text a leg's family is registered with."""
    if panel_of(leg) is None:
        teams = "the players' eval team builder (no panel): REPORTED beside, decides nothing"
    else:
        teams = f"both sides draw from the registered panel {leg}"
    reg = registration(registration_name)
    return (f"{reg.cite}: {reg.what} leg {leg}: {reg.n_rows} calibrated files x {reg.n_refs} fixed references, "
            f"{reg.n_cells} cells x {PAIRS} mirrored pairs, {teams}; ONE look; the class is "
            f"{reg.rule_file}'s over the three U legs")
