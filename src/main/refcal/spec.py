"""The fixed-reference cross's tables: the registrations, each one's committed file manifest, the four legs and
the names each leg is played under.

A REGISTRATION (:class:`Registration`, :data:`REGISTRATIONS`) is one registered read that plays the cross: its
PREREG, its manifest, its registered shape (rows x references, the row families, a rehearsal's rows) and the names
its legs are played under. ``g1`` (the default) is G1 REF-CAL: **47 calibrated files** (every file a banked Kakuna
read calibrated, in the three families ``c0`` / ``swap`` / ``b1``) against **7 fixed references**. ``g3_sixes`` is
G3 SIXES' gate cross: **6 rows** (three control files ``ctl``, three lever forks ``six``) against the same count of
references. ``h2_xcal`` is H2 XCAL: **49 banked files** whose Kakuna contrast lies outside G1's calibration
against the same count of references, each row played only on the panels of its own banked contrast (the
manifest's per-row ``legs``; :attr:`Registration.leg_rows` registers the count of rows a leg), and no ``pool`` leg.
``h1_opp_t`` is H1 OPP-T's gate cross: **6 rows** (three control files ``ctl``, three lever forks ``opt``) against
the same count of references, on the four legs, as G3's, on **schedule seed 1** (its Amendment 2; below). ``h1_opp_t_half`` is H1 OPP-T's REPORTED half-dose leg
(its PREREG §6.1): **6 rows** (the control's and the forks' 470M nodes, ``ctl10`` / ``opt10``) on the three panels
and no ``pool`` leg; it is a :class:`ReportedRegistration`: no rule file classifies its legs. ``avg3`` is AVG's
cross: **6 rows** (three finals ``fin``, the three averages ``avg`` of each lineage's last three checkpoints) on the
three panels and no ``pool`` leg. ``cool`` is COOL's gate cross: **6 rows** (H1's three control files ``ctl``, three
lever forks ``cool``) against the same count of references, on the four legs, on **schedule seed 2**. ``grow1_a1``,
``grow1_a``, ``grow1_a2``, ``grow1_b1`` and ``grow1_b`` are GROW-1's five crosses on the three panels (a larger
student against its teacher, then against X76's file at equal GPU hours; ``..1`` = lineage 1 alone, a look that can only
stop), on **schedule seeds 7, 4, 5, 8 and 6**; their manifests hold the banked rows only until a student exists, so
no plan of them passes before that, and none is registered to play before its PREREG lands.
Every registration plays the SAME protocol: the play pin :data:`PLAY_PIN`, its legs among the four :data:`LEGS`,
:data:`PAIRS` mirrored pairs a cell.

**The schedule seed is the registration's** (:attr:`Registration.schedule_seed`, default 0). A game's seed is a pure
function of the two files' sha256, the batch, the leg's panel and the schedule seed (``main.h2h.play.cycle_seed``
at the pin), so two registrations on ONE seed that share a row file and a reference REPLAY each other's cells game
for game: a control arm known before it is played, and one draw of game luck shared by every read that holds the
file (AVG's finals repeated 60 of G1's 63 cells pair for pair). A registration whose rows were played before
registers its own seed (``h1_opp_t``: 1; ``cool``, whose control rows are G3's and H1's: 2); every registration that had played a game when the field was added
stays at 0, as does ``h1_opp_t_half``, whose six files have met no reference on the cross. **It is checked, not
trusted** (:func:`fresh_deals`, ``main.deals``): a plan whose cell another committed manifest names on the same seed
is refused unless one of the two declares the reuse. **A rehearsal plays none of them:** it is played on
:data:`REHEARSAL_SEED`, which no registration may take (:func:`play_seed`), so the first pairs of a control's counted
cells are not seen before its leg is read.

The files are NOT restated here: they are read from the registration's committed manifest (``files.json`` beside
its PREREG; rows under ``calibrated``, columns under ``references``). :func:`manifest` loads it and refuses one
that is not the registered shape.

A file is read ONLY at the absolute path the manifest names and ONLY at its registered sha256: :func:`load`
re-hashes it and, for an archived final, reads the archive step's record beside it (``finals_json``). A file that
is gone or moved is a :class:`SpecError` naming it; nothing is ever substituted.

The cross is played once a LEG (:data:`LEGS`): three registered team panels (``main.h2h play-many --panel <leg>``,
both sides draw from the panel) and ``pool`` (the players' eval team builder, no panel), which is REPORTED beside
the three and decides nothing. STDLIB, ``utils.paths`` and (lazily, in :func:`fresh_deals`) ``main.deals`` only (it sits under the cross's plan, which must not open
a CUDA context).
"""
from __future__ import annotations

import hashlib
import json
from dataclasses import dataclass
from pathlib import Path
from typing import Any, ClassVar, Dict, List, Mapping, Optional, Sequence, Tuple

from utils.paths import repo_path

#: the pin every file was trained at and the cross is played at: X73's play pin (``main.refcal.cross`` holds the
#: two equal), and every manifest's ``play_pin``
PLAY_PIN = "15136b61634b667bb9da5ccc6647ff9265238829"
#: the four legs [G1's PREREG §5]: three registered panels, then the players' eval team builder (no ``--panel``)
LEGS = ("forum72", "heldout72_hpfix", "p72", "pool")
POOL = "pool"
#: panel legs outside :data:`LEGS`, played only by a registration that names them in its ``leg_rows``, at a play pin whose
#: registry holds the panel: ``smogon32`` is Smogon's current 32 sample teams (SAMPLE-TUNE, ``diagnostic_panels.json``)
EXTRA_LEGS = ("smogon32",)
#: mirrored pairs a cell [G1's PREREG §5]; every manifest's ``pairs``
PAIRS = 500
REHEARSAL_RULE = "a rehearsal of main.refcal.cross's tool path: no registered read, no class"
#: the ONE schedule seed every rehearsal is played on (``main.refcal.cross --rehearsal-pairs``). No registration may
#: take it or any seed above it (:class:`Registration` refuses), so a rehearsal's cells (file pair, leg, THIS seed)
#: are no registration's: a rehearsal on the registration's own seed played the first pairs of its rehearsal rows'
#: COUNTED cells, game for game, before the read (module docstring)
REHEARSAL_SEED = 990000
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
    #: ``()`` = every row is played on each of the four :data:`LEGS`. Otherwise ``((leg, rows), ...)``: the legs this
    #: registration plays, in :data:`LEGS` order, and the registered count of rows of each; every manifest row then
    #: names its own ``legs`` and is planned on those alone
    leg_rows: Tuple[Tuple[str, int], ...] = ()
    #: ``main.h2h play-many --seed`` of every leg of this registration, and the one schedule seed its rows may carry
    #: (module docstring). 0 = the seed every registration played on before the field existed. A REHEARSAL of it
    #: plays :data:`REHEARSAL_SEED` instead (:func:`play_seed`), which no registration may take
    schedule_seed: int = 0
    #: the commit the legs are played at, and what the rule file's class is read over (:class:`SidePinRegistration` alone
    #: registers others)
    play_pin: ClassVar[str] = PLAY_PIN
    read_over: ClassVar[str] = "the three U legs"

    def __post_init__(self) -> None:
        seed = self.schedule_seed
        if isinstance(seed, bool) or not isinstance(seed, int) or seed < 0:
            raise SpecError(f"registration {self.name}: schedule_seed {seed!r} is not a non-negative integer")
        if seed >= REHEARSAL_SEED:
            raise SpecError(f"registration {self.name}: schedule_seed {seed} is reserved: {REHEARSAL_SEED} is the "
                            f"seed every rehearsal plays, and no registration takes it or a seed above it")

    @property
    def n_cells(self) -> int:
        return self.n_rows * self.n_refs

    @property
    def seed_words(self) -> str:
        """The schedule seed as a rule text or a log line names it: ``""`` at 0 (the texts every banked family was
        registered with name none), else ``", schedule seed N"``."""
        return f", schedule seed {self.schedule_seed}" if self.schedule_seed else ""

    @property
    def legs(self) -> Tuple[str, ...]:
        """The legs this registration plays."""
        return tuple(leg for leg, _n in self.leg_rows) if self.leg_rows else LEGS

    def rows_on(self, leg: str) -> int:
        """The registered count of rows of ``leg``; a leg the registration does not play is a :class:`SpecError`."""
        if leg not in self.legs:
            raise SpecError(f"leg {leg!r} is not a leg of the registration {self.name}: it plays {list(self.legs)}")
        return dict(self.leg_rows)[leg] if self.leg_rows else self.n_rows

    @property
    def rehearsal_family(self) -> str:
        return f"{self.prefix}_rehearsal_h2h"

    @property
    def cite(self) -> str:
        """The PREREG as the family rule cites it: its path, and the cross's section when one is registered."""
        return f"{self.prereg} {self.section}" if self.section else self.prereg

    @property
    def reader(self) -> str:
        """Who reads the three panel legs, as the family rule's text ends: the rule file's class."""
        return f"the class is {self.rule_file}'s over {self.read_over}"


@dataclass(frozen=True)
class ReportedRegistration(Registration):
    """A registration whose legs decide nothing: ``rule_file`` is a script beside the PREREG that REPORTS a figure
    from the three panel legs, and no class of any registration is read from them. It adds no field."""

    @property
    def reader(self) -> str:
        return f"REPORTED by {self.rule_file} over the three U legs, never a class"


@dataclass(frozen=True)
class SidePinRegistration(Registration):
    """A registration whose legs are played at a SIDE read pin: :data:`PLAY_PIN` plus a panel's registry entry and files,
    and nothing that plays. It alone may name a leg of :data:`EXTRA_LEGS`."""
    play_pin: str = ""
    read_over: str = "the three U legs"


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
    Registration(
        name="h2_xcal", prereg="designs/research_state/measurements/h2_xcal_2026-12-21/PREREG.md",
        manifest="designs/research_state/measurements/h2_xcal_2026-12-21/files.json",
        schema="h2_xcal_files_v1", n_rows=49, n_refs=7,
        families=("b50c", "b50w", "b50br", "b50wb", "b100c", "b100w", "d1", "d3", "n1p", "x60t", "c0"),
        rehearsal_rows=("b100c_s5101", "b100w_s5103", "c0_s3501"), label="h2_xcal",
        rehearsal_label="h2xcal_rehearsal", prefix="h2xcal", report_schema="h2_xcal_leg_v1", what="H2 XCAL",
        rule_file="xcal_rule.py", section="§5",
        leg_rows=(("forum72", 49), ("heldout72_hpfix", 24), ("p72", 24))),
    Registration(
        name="h1_opp_t", prereg="designs/research_state/measurements/h1_opp_t_2026-12-21/PREREG.md",
        manifest="designs/research_state/measurements/h1_opp_t_2026-12-21/files.json",
        schema="h1_opp_t_files_v1", n_rows=6, n_refs=7, families=("ctl", "opt"),
        rehearsal_rows=("ctl_s7381",), label="h1_opp_t", rehearsal_label="h1oppt_rehearsal", prefix="h1oppt",
        report_schema="h1_opp_t_leg_v1", what="H1 OPP-T gate cross", rule_file="h1_rule.py", section="§6",
        schedule_seed=1),              # its PREREG's Amendment 2: its control rows are G3's, played there on seed 0
    ReportedRegistration(
        name="h1_opp_t_half", prereg="designs/research_state/measurements/h1_opp_t_2026-12-21/PREREG.md",
        manifest="designs/research_state/measurements/h1_opp_t_2026-12-21/files_half.json",
        schema="h1_opp_t_half_files_v1", n_rows=6, n_refs=7, families=("ctl10", "opt10"),
        rehearsal_rows=("ctl10_s7381",), label="h1_opp_t_half", rehearsal_label="h1oppthalf_rehearsal",
        prefix="h1oppthalf", report_schema="h1_opp_t_half_leg_v1", what="H1 OPP-T half-dose cross",
        rule_file="half_dose_report.py", section="§6.1",
        leg_rows=(("forum72", 6), ("heldout72_hpfix", 6), ("p72", 6))),
    Registration(
        name="avg3", prereg="designs/research_state/measurements/avg_2026-12-22/PREREG.md",
        manifest="designs/research_state/measurements/avg_2026-12-22/files.json",
        schema="avg3_files_v1", n_rows=6, n_refs=7, families=("fin", "avg"),
        rehearsal_rows=("fin_s7371",), label="avg3", rehearsal_label="avg3_rehearsal", prefix="avg3",
        report_schema="avg3_leg_v1", what="AVG cross", rule_file="avg_rule.py", section="§4",
        leg_rows=(("forum72", 6), ("heldout72_hpfix", 6), ("p72", 6))),
    Registration(
        name="cool", prereg="designs/research_state/measurements/cool_2026-12-22/PREREG.md",
        manifest="designs/research_state/measurements/cool_2026-12-22/files.json",
        schema="cool_files_v1", n_rows=6, n_refs=7, families=("ctl", "cool"),
        rehearsal_rows=("ctl_s7381",), label="cool", rehearsal_label="cool_rehearsal", prefix="cool",
        report_schema="cool_leg_v1", what="COOL gate cross", rule_file="cool_rule.py", section="§6",
        schedule_seed=2),              # its control rows are G3's (played on seed 0) and H1 OPP-T's (on seed 1)
    # GROW-1's five: the teachers met these references on seed 0 (G1, AVG); 3 is BATCH-LONG's draft claim
    *(Registration(
        name=f"grow1_{k}", prereg="designs/research_state/measurements/grow1_2026-12-24/PREREG.md",
        manifest=f"designs/research_state/measurements/grow1_2026-12-24/files_{k}.json",
        schema=f"grow1_{k}_files_v1", n_rows=n, n_refs=7, families=fams, rehearsal_rows=(f"{fams[0]}_l1",),
        label=f"grow1_{k}", rehearsal_label=f"grow1{k}_rehearsal", prefix=f"grow1{k}", report_schema=f"grow1_{k}_leg_v1",
        what=f"GROW-1 {what}", rule_file="grow1_rule.py", section="§5.2",
        leg_rows=(("forum72", n), ("heldout72_hpfix", n), ("p72", n)), schedule_seed=seed)
      for k, n, fams, seed, what in (
          ("a1", 2, ("tea", "stu"), 7, "stage A lineage-1 look (stop only)"),
          ("a", 6, ("tea", "stu"), 4, "stage A gate cross"),
          ("a2", 6, ("tea", "stu40"), 5, "stage A gate cross after the second 20M"),
          ("b1", 2, ("ctl", "grown"), 8, "stage B lineage-1 look (stop only)"),
          ("b", 12, ("ctl", "tea", "cool", "grown"), 6, "stage B gate cross"))),
    # SAMPLE-TUNE's two, at its side read pin (15136b61 + the smogon32 panel). The parents play the smogon32 leg alone
    *(SidePinRegistration(
        name=name, prereg="designs/research_state/measurements/sample_tune_2026-12-31/PREREG.md",
        manifest=f"designs/research_state/measurements/sample_tune_2026-12-31/{man}.json", schema=f"{name}_files_v1",
        n_rows=9, n_refs=7, families=("ctl", "samp", "par"), rehearsal_rows=("ctl_s7381",), label=name,
        rehearsal_label=f"{prefix}_rehearsal", prefix=prefix, report_schema=f"{name}_leg_v1", what=what,
        rule_file="tune_rule.py", section="§6", leg_rows=legs, schedule_seed=seed,
        play_pin="19a9090497adcf76fa3e9cb00687eeacfe24333e", read_over="the smogon32 legs and the three U legs")
      for name, man, prefix, what, legs, seed in (
          ("samp_tune", "files", "samptune", "SAMPLE-TUNE gate cross",
           (("forum72", 6), ("heldout72_hpfix", 6), ("p72", 6), ("pool", 6), ("smogon32", 9)), 10),
          ("samp_tune_s2", "files_s2", "samptune2", "SAMPLE-TUNE second smogon32 leg", (("smogon32", 9),), 11))),
)}


def play_seed(registration_name: str = DEFAULT_REGISTRATION, rehearsal: bool = False) -> int:
    """The schedule seed a leg of the registration is PLAYED and CHECKED on: its own
    (:attr:`Registration.schedule_seed`), or, for a rehearsal of it, :data:`REHEARSAL_SEED`."""
    reg = registration(registration_name)
    return REHEARSAL_SEED if rehearsal else reg.schedule_seed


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


def _entry_problems(kind: str, n: int, e: Any, families: Tuple[str, ...],
                    legs: Optional[Tuple[str, ...]] = None) -> List[str]:
    """``legs`` (calibrated entries only): the legs of a registration with :attr:`Registration.leg_rows`, of which
    the entry's own ``legs`` are a non-empty subset in order; ``None`` = the entry carries no ``legs``."""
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
        own = e.get("legs")
        if legs is None:
            if "legs" in e:
                probs.append(f"calibrated[{n}] ({e.get('id')}): names legs, and the registration plays every row "
                             f"on every leg")
        elif not (isinstance(own, list) and own and own == [x for x in legs if x in own]):
            probs.append(f"calibrated[{n}] ({e.get('id')}): legs {own!r} is not a non-empty subset of {list(legs)}, "
                         f"in that order")
    return probs


def manifest(registration_name: str = DEFAULT_REGISTRATION) -> Dict[str, Any]:
    """The registration's committed manifest, validated: the schema, the play pin, the three panels, the pairs,
    the registered count of calibrated files and references (G1: 47 and 7) with unique ids and sha256 (so no
    reference is among the calibrated), the rehearsal's rows each the first file of its family, in manifest
    order, and, for a registration with :attr:`Registration.leg_rows`, every row's own ``legs`` and the registered
    count of rows a leg. :class:`SpecError` names every problem. No file is opened but the manifest: :func:`load`
    verifies the files."""
    reg = registration(registration_name)
    path = repo_path(reg.manifest)
    try:
        doc = json.loads(path.read_text(encoding="utf-8"))
    except (OSError, ValueError) as exc:
        raise SpecError(f"{path}: unreadable ({exc})") from exc
    if not isinstance(doc, dict):
        raise SpecError(f"{path}: not an object")
    want = {"schema": reg.schema, "play_pin": reg.play_pin, "panels": list(LEGS[:3]), "pairs": PAIRS}
    off = {k: doc.get(k) for k, v in want.items() if doc.get(k) != v}
    probs = [f"names {off}, not {({k: want[k] for k in off})}"] if off else []
    cal, ref = doc.get("calibrated"), doc.get("references")
    if not isinstance(cal, list) or not isinstance(ref, list):
        raise SpecError(f"{path}: " + "; ".join([*probs, "calibrated and references are lists"]))
    if (len(cal), len(ref)) != (reg.n_rows, reg.n_refs):
        probs.append(f"{len(cal)} calibrated files and {len(ref)} references, not {reg.n_rows} and {reg.n_refs}")
    row_legs = reg.legs if reg.leg_rows else None
    probs += [p for n, e in enumerate(cal) for p in _entry_problems("calibrated", n, e, reg.families, row_legs)]
    probs += [p for n, e in enumerate(ref) for p in _entry_problems("references", n, e, reg.families)]
    if not probs and reg.leg_rows:
        got = tuple((leg, sum(1 for e in cal if leg in e["legs"])) for leg in reg.legs)
        if got != reg.leg_rows:
            probs.append(f"the rows of each leg are {dict(got)}, not the registered {dict(reg.leg_rows)}")
        partial = [e["id"] for e in cal if e["id"] in reg.rehearsal_rows and tuple(e["legs"]) != reg.legs]
        if partial:
            probs.append(f"the rehearsal's rows {partial} are not played on every leg {list(reg.legs)}")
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


def fresh_deals(registration_name: str = DEFAULT_REGISTRATION) -> Dict[str, Any]:
    """Where the registration's cells stand against every other committed claim (:func:`main.deals.refuse`, at the
    manifest's own checkout): a cell (file pair, leg, schedule seed) that another registration's manifest names too
    REPLAYS it game for game, and is a :class:`SpecError` unless one of the two declares the reuse in its
    ``deal_reuse.json`` (``designs/tools/deals.md``). The plan's check, before a file is hashed or a game played."""
    from main import deals

    reg = registration(registration_name)
    try:
        return deals.refuse(repo_path(reg.manifest))
    except deals.DealError as exc:
        raise SpecError(f"registration {reg.name}: {exc}") from None


def leg_entries(doc: Mapping[str, Any], leg: str,
                registration_name: str = DEFAULT_REGISTRATION) -> List[Dict[str, Any]]:
    """The manifest's calibrated entries played on ``leg``, in manifest order: every entry, or, for a registration
    with :attr:`Registration.leg_rows`, the entries whose own ``legs`` name it. A leg the registration does not
    play is a :class:`SpecError`."""
    reg = registration(registration_name)
    reg.rows_on(_leg(leg))
    return [e for e in doc["calibrated"] if not reg.leg_rows or leg in e["legs"]]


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
    if leg not in (*LEGS, *EXTRA_LEGS):
        raise SpecError(f"leg {leg!r} is not one of {[*LEGS, *EXTRA_LEGS]}")
    return leg


def panel_of(leg: str) -> Optional[str]:
    """The ``--panel`` of a leg: its own name, or None for ``pool`` (the players' eval team builder)."""
    return None if _leg(leg) == POOL else leg


def leg_names(leg: str, rehearsal: bool = False, registration_name: str = DEFAULT_REGISTRATION) -> Tuple[str, str]:
    """``(family, request)`` a leg is played under; a rehearsal has the registration's one rehearsal family and its
    own request."""
    reg = registration(registration_name)
    reg.rows_on(_leg(leg))
    if rehearsal:
        return reg.rehearsal_family, f"{reg.prefix}_rehearsal_{leg}"
    return f"{reg.prefix}_{leg}_h2h", f"{reg.prefix}_{leg}"


def cross_name(leg: str, registration_name: str = DEFAULT_REGISTRATION) -> str:
    """The name a leg's cross carries in its plan and its report."""
    reg = registration(registration_name)
    reg.rows_on(_leg(leg))
    return f"{reg.prefix}_{leg}"


def family_rule(leg: str, registration_name: str = DEFAULT_REGISTRATION) -> str:
    """The rule text a leg's family is registered with."""
    if panel_of(leg) is None:
        teams = "the players' eval team builder (no panel): REPORTED beside, decides nothing"
    else:
        teams = f"both sides draw from the registered panel {leg}"
    reg = registration(registration_name)
    rows = reg.rows_on(leg)
    return (f"{reg.cite}: {reg.what} leg {leg}: {rows} calibrated files x {reg.n_refs} fixed references, "
            f"{rows * reg.n_refs} cells x {PAIRS} mirrored pairs{reg.seed_words}, {teams}; ONE look; {reg.reader}")
