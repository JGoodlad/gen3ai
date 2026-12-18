"""X75's tables for its three REPORTED end crosses (PREREG §9), and :func:`x75_crosses`, the parameter set
:mod:`main.x75.cross` runs under.

Every value is the registration's, pinned by ``spec_test.py`` to the PREREG's text (§2.1, §9, §15, Amendment 1),
``slots_L1.json``, the L1 read spec and the research ledger; none is guessed. Nine files in three groups:

* ``end``: each fork's LAST archived leg-end final (§9). Lineages 5101 and 5110 completed two legs, so theirs is
  the 400M final under ``finals/L400``; lineage 5102 stopped (``PRECISION-STOP``) after one, so its is the 350M
  final under ``finals/L350`` (Amendment 1 items 1, 3 and 4). The 350M sha256 is ``slots_L1.json``'s; the two 400M
  sha256 are the chain's archive records (``finals.json``, ``x72_finals_v1``), whose steps Amendment 1 item 4 names
  and whose first eight hex digits the research ledger's entry of 2026-12-12 names.
* ``l300``: the three archive parents' 300M finals (§2.1's table: step and sha256).
* ``nom``: X72's three round-4 archive copies, at the sha256 the registered read specs pin them at (§8.1).

A file is read ONLY at its registered path under the archive (``$GEN3AI_ARCHIVE_DIR`` moves the archive) and ONLY at
its registered sha256: :func:`load` re-hashes it and reads the record beside it. A file that is gone or moved is a
:class:`SpecError`; nothing is ever substituted. STDLIB ONLY (it sits under the cross's plan, which must not open a
CUDA context).
"""
from __future__ import annotations

import hashlib
import json
from dataclasses import dataclass
from pathlib import Path
from typing import Any, Dict, Mapping, Optional, Sequence, Tuple

from utils.paths import gen3ai_archive_dir

PREREG = "designs/research_state/measurements/x75_b1_dose_2026-12-07/PREREG.md"
#: the pin the crosses are played at [PREREG §9 "at this pin"; §3]: the lineages' training pin
PIN = "15136b61634b667bb9da5ccc6647ff9265238829"
#: the h2h ``--label`` [PREREG §9]
LABEL = "x75_b1_dose"
#: the three lineages' seeds, in lineage order [PREREG §2.1]
SEEDS = (5101, 5102, 5110)
#: mirrored pairs a cell, in every one of the three crosses [PREREG §9: "9 cells x 4,000 pairs"]
PAIRS = 4000
FINAL = "final_model.zip"
#: the schema of an archive step's record [PREREG §16.12: X72's shape]
FINALS_SCHEMA = "x72_finals_v1"


class SpecError(Exception):
    """A registered file that is gone, moved or off its record: the cross is refused, never played on another."""


@dataclass(frozen=True)
class Pinned:
    """One registered file: where it is (``rel``, under the archive), what it must hash to, and the record beside it
    that must agree (``finals.json``'s ``key`` = ``value``, or the parent copy's ``SHA256SUMS``)."""
    group: str
    seed: int
    run: str
    step: int
    rel: str
    sha256: str
    #: ``finals.json``'s field that names the leg mark or the round, and its registered value; None = the record is
    #: the archive parent's ``SHA256SUMS``
    record: Optional[Tuple[str, int]]

    def dir(self, archive: Optional[Path] = None) -> Path:
        """The file's directory under ``archive`` (default: the box's archive)."""
        return (Path(archive) if archive is not None else gen3ai_archive_dir()) / self.rel


@dataclass(frozen=True)
class Loaded:
    """A registered file that verified: what the cross's plan names."""
    group: str
    seed: int
    run: str
    step: int
    path: str
    sha256: str


#: each fork's last archived leg-end final [§9; Amendment 1 items 1, 3, 4]
END: Tuple[Pinned, ...] = (
    Pinned("end", 5101, "rb_x75_b1c_s5101", 400_043_737, "x75_b1_dose/finals/L400/rb_x75_b1c_s5101",
           "746858c811ecd9c91847230c5e8a90b592b074e188ee833cb3ca7b9c87f7a201", ("mark", 400_000_000)),
    Pinned("end", 5102, "rb_x75_b1c_s5102", 350_082_194, "x75_b1_dose/finals/L350/rb_x75_b1c_s5102",
           "31122e266e80baec96c13e9d1ff8e4f23f75f11f0bbdcc07f2aa708bd686706b", ("mark", 350_000_000)),
    Pinned("end", 5110, "rb_x75_b1c_s5110", 400_043_688, "x75_b1_dose/finals/L400/rb_x75_b1c_s5110",
           "bd2214971043daf944b349fca6d7ebf3b494b22fa3813058d9ada087688dd2a6", ("mark", 400_000_000)))
#: the three archive parents' 300M finals [§2.1]
L300: Tuple[Pinned, ...] = (
    Pinned("l300", 5101, "rb_b1c_s5101", 300_029_717, "x75_b1_dose/parents/rb_b1c_s5101",
           "cdcc7f76735dcff5f3c7f8fb4b95bf111fcd4992e4f8f287da35e22c91c06b74", None),
    Pinned("l300", 5102, "rb_b1c_s5102", 300_028_635, "x75_b1_dose/parents/rb_b1c_s5102",
           "9289ce5e5ec35cb4a0f65eae114b604b8d360ab0c8bd1eab547dac726198f807", None),
    Pinned("l300", 5110, "rb_b1c_s5110", 300_032_754, "x75_b1_dose/parents/rb_b1c_s5110",
           "586e4805961f190d176e7f2e98974c55ea75a9bdeb024df04b1b0d3463a89c0a", None))
#: the three ``nom`` files: X72's round-4 archive copies [§8.1; the read specs' ``pinned`` refs]
NOM: Tuple[Pinned, ...] = (
    Pinned("nom", 7341, "rb_x72_swapplat_s7341", 380_014_439, "x72_swap_plateau/finals/r4/rb_x72_swapplat_s7341",
           "8512d06afed234f62f8fd5817fcbb67c4a3ce1743e607d38b5b2a20563e9ce8f", ("round", 4)),
    Pinned("nom", 7342, "rb_x72_swapplat_s7342", 380_011_239, "x72_swap_plateau/finals/r4/rb_x72_swapplat_s7342",
           "27ab1eeaf830359061d4875a791fe8bb4f1a0653fce6446600afcfc96ac7bff0", ("round", 4)),
    Pinned("nom", 7343, "rb_x72_swapplat_s7343", 380_012_738, "x72_swap_plateau/finals/r4/rb_x72_swapplat_s7343",
           "2cee2edb8a7d21a4b13fcfd74442c060646fc12b5ef0504070a4155c809feaf4", ("round", 4)))
GROUPS: Dict[str, Tuple[Pinned, ...]] = {"end": END, "l300": L300, "nom": NOM}
#: what a group is, in a family's rule text and in messages
WHAT = {"end": "the three forks' last archived leg-end finals", "l300": "the three archive parents' 300M finals",
        "nom": "the three nom files (X72's round-4 finals)"}


@dataclass(frozen=True)
class CrossSpec:
    """One of §9's three end crosses: its rows and columns (group names), the family §15 registers and this tool's
    request name (the registration names the family only)."""
    kind: str
    rows: str
    cols: str

    @property
    def cross(self) -> str:
        return f"x75_{self.kind}"

    @property
    def family(self) -> str:
        return f"x75_{self.kind}_h2h"

    @property
    def request(self) -> str:
        return f"x75_{self.kind}"

    @property
    def rule(self) -> str:
        return (f"{PREREG} §9: REPORTED, decides nothing, no class: {WHAT[self.rows]} x {WHAT[self.cols]}, 9 cells x "
                f"{PAIRS:,} mirrored pairs, once after the stop; X70's rect_stat interval")

    @property
    def needs_nom(self) -> bool:
        return "nom" in (self.rows, self.cols)


#: §9's order: the end files x the parents' 300M finals; the end files x nom; the parents' finals x nom
KINDS = (("end_vs_l300", "end", "l300"), ("end_vs_nom", "end", "nom"), ("l300_vs_nom", "l300", "nom"))


def x75_crosses() -> Dict[str, CrossSpec]:
    """§9's three crosses by kind, built from this module's tables at each call."""
    return {k: CrossSpec(k, r, c) for k, r, c in KINDS}


def sha256_of(path: Path) -> str:
    h = hashlib.sha256()
    with open(path, "rb") as f:
        for block in iter(lambda: f.read(1 << 20), b""):
            h.update(block)
    return h.hexdigest()


def _finals_record(p: Pinned, d: Path) -> Sequence[str]:
    """Why the archive step's ``finals.json`` beside ``p`` does not name it (``[]`` = it does), with every file the
    record lists re-hashed (the play tool reads ``model_config.json`` beside the zip)."""
    path = d / "finals.json"
    try:
        rec: Mapping[str, Any] = json.loads(path.read_text(encoding="utf-8"))
    except (OSError, ValueError) as exc:
        return [f"{path}: unreadable ({exc})"]
    assert p.record is not None
    key, value = p.record
    want = {"schema": FINALS_SCHEMA, "run": p.run, "seed": p.seed, "step": p.step, key: value}
    off = {k: rec.get(k) for k, v in want.items() if rec.get(k) != v}
    probs = [f"{path}: names {off}, not {({k: want[k] for k in off})}"] if off else []
    files = rec.get("files") if isinstance(rec.get("files"), dict) else {}
    if (files.get(FINAL) or {}).get("sha256") != p.sha256:
        probs.append(f"{path}: records {FINAL} at sha256 {str((files.get(FINAL) or {}).get('sha256'))[:12]}, not the "
                     f"registered {p.sha256[:12]}")
    for name, ent in sorted(files.items()):
        f = d / name
        if not f.is_file():
            probs.append(f"{f}: listed in finals.json and gone")
        elif sha256_of(f) != (ent or {}).get("sha256"):
            probs.append(f"{f}: its sha256 is not finals.json's")
    return probs


def _sums_record(p: Pinned, d: Path) -> Sequence[str]:
    """Why the archive parent's ``SHA256SUMS`` does not name ``p`` (``[]`` = it does), with the three files a
    loader reads re-hashed against their lines."""
    path = d / "SHA256SUMS"
    try:
        lines = path.read_text(encoding="utf-8").splitlines()
    except OSError as exc:
        return [f"{path}: unreadable ({exc})"]
    sums = {ln.split(None, 1)[1].strip().lstrip("*").removeprefix("./"): ln.split(None, 1)[0]
            for ln in lines if len(ln.split(None, 1)) == 2}
    probs = []
    if sums.get(FINAL) != p.sha256:
        probs.append(f"{path}: records {FINAL} at sha256 {str(sums.get(FINAL))[:12]}, not the registered "
                     f"{p.sha256[:12]}")
    for name in ("model_config.json", "metadata.json"):
        f = d / name
        if name not in sums or not f.is_file():
            probs.append(f"{f}: gone, or not in SHA256SUMS")
        elif sha256_of(f) != sums[name]:
            probs.append(f"{f}: its sha256 is not SHA256SUMS's")
    return probs


def problems(p: Pinned, archive: Optional[Path] = None) -> Sequence[str]:
    """Why ``p`` is NOT the registered file (``[]`` = it is): it exists at its registered path, hashes to its
    registered sha256, and the record beside it agrees."""
    d = p.dir(archive)
    z = d / FINAL
    if not z.is_file():
        return [f"{p.run}: {z} is GONE (PREREG §9 names this file; nothing is substituted)"]
    got = sha256_of(z)
    if got != p.sha256:
        return [f"{p.run}: {z} has sha256 {got[:12]}, not the registered {p.sha256[:12]}: the archived file moved"]
    return [f"{p.run}: {x}" for x in (_finals_record(p, d) if p.record is not None else _sums_record(p, d))]


def load(group: str, archive: Optional[Path] = None) -> Tuple[Loaded, ...]:
    """The three verified files of ``group`` (``end``, ``l300``, ``nom``), in lineage order; :class:`SpecError`
    names every problem of every file of the group."""
    if group not in GROUPS:
        raise SpecError(f"group {group!r} is not one of {sorted(GROUPS)}")
    probs = [x for p in GROUPS[group] for x in problems(p, archive)]
    if probs:
        raise SpecError("; ".join(probs))
    return tuple(Loaded(p.group, p.seed, p.run, p.step, str(p.dir(archive) / FINAL), p.sha256)
                 for p in GROUPS[group])
