"""G1 REF-CAL's tables (``main.refcal.spec``): the committed manifest against the registered shape (never re-hashing
the box's files), each way a manifest can be off refused, the verification of a registered file on stand-in files
with each way a file can be gone, moved or off its record refused, and the four legs' names. Nothing touches
``models/`` or the box's archive."""
from __future__ import annotations

import collections
import copy
import dataclasses
import json
from pathlib import Path
from types import SimpleNamespace
from typing import Any, Dict, Optional, Sequence

import pytest

from main.refcal import spec as SP
from main.x73 import cross as X73
from utils.paths import repo_path

#: the committed manifest, read once (the stand-in worlds are built from its entries)
REAL: Dict[str, Any] = json.loads(repo_path(SP.MANIFEST).read_text())
TEXT = " ".join(repo_path(SP.PREREG).read_text().split())
#: a small world's rows: two ``b1`` files, the first ``c0`` and two ``swap`` files (two of the five carry a record)
SMALL_ROWS = ("b200_s5101", "b350_s5101", "c0_s3501", "s300_s7321", "s620_s7383")
SMALL_COLS = 2


# ------------------------------------------------------------------------------------------- the stand-in world
def make_world(tmp: Path, monkeypatch: pytest.MonkeyPatch, rows: Optional[Sequence[str]] = None,
               n_cols: Optional[int] = None, registration: str = "g1",
               doc: Optional[Dict[str, Any]] = None) -> SimpleNamespace:
    """A manifest at ``tmp/files.json`` naming small stand-in files under ``tmp/files`` (the committed manifest's
    entries, or ``doc``'s, their path and sha256 replaced; an archived final keeps a ``finals.json`` beside it),
    and the registration's manifest pointed at it (its entry in ``SP.REGISTRATIONS`` replaced for the test).
    ``rows`` / ``n_cols`` cut it down (the registered counts are replaced to match). Returns ``.tmp``, ``.path``,
    ``.doc``."""
    doc = copy.deepcopy(REAL if doc is None else doc)
    reg = SP.REGISTRATIONS[registration]
    if rows is not None:
        doc["calibrated"] = [e for e in doc["calibrated"] if e["id"] in rows]
        reg = dataclasses.replace(reg, n_rows=len(doc["calibrated"]))
    if n_cols is not None:
        doc["references"] = doc["references"][:n_cols]
        reg = dataclasses.replace(reg, n_refs=n_cols)
    for e in (*doc["calibrated"], *doc["references"]):
        d = tmp / "files" / e["id"]
        d.mkdir(parents=True)
        (d / SP.FINAL).write_bytes(f"refcal stand-in {e['id']}".encode())
        e["path"], e["sha256"] = str(d / SP.FINAL), SP.sha256_of(d / SP.FINAL)
        if e.get("finals_json") is not None:
            (d / "finals.json").write_text(json.dumps({"schema": "x72_finals_v1", "files": {
                SP.FINAL: {"sha256": e["sha256"], "bytes": 1}, "model_config.json": {"sha256": "0" * 64}}}))
            e["finals_json"] = str(d / "finals.json")
    path = tmp / "files.json"
    path.write_text(json.dumps(doc, indent=1))
    monkeypatch.setitem(SP.REGISTRATIONS, registration, dataclasses.replace(reg, manifest=str(path)))
    return SimpleNamespace(tmp=tmp, path=path, doc=doc)


#: G3 SIXES' rows: three control files, then three lever forks (the manifest's order)
G3_ROWS = ("ctl_s7381", "ctl_s7382", "ctl_s7383", "six_s7381", "six_s7382", "six_s7383")


def g3_doc(rows: Sequence[str] = G3_ROWS) -> Dict[str, Any]:
    """A stand-in for G3 SIXES' manifest (the committed one is never read by a test): ``rows`` under ``calibrated``
    (one of them carries an archive record) and G1's seven references."""
    cal = [{"id": i, "family": i.split("_")[0], "step": 620_000_000 + n, "seed": int(i[-4:]), "sha256": "0" * 64,
            "path": f"/stand-in/{i}/final_model.zip", "finals_json": "/stand-in/finals.json" if n == 1 else None}
           for n, i in enumerate(rows)]
    return {"schema": "g3_sixes_files_v1", "play_pin": SP.PLAY_PIN, "panels": list(SP.LEGS[:3]), "pairs": SP.PAIRS,
            "calibrated": cal, "references": copy.deepcopy(REAL["references"])}


#: H2 XCAL's rows: (family, seeds, the legs its rows are played on), in the manifest's order
_F, _U = ["forum72"], ["forum72", "heldout72_hpfix", "p72"]
H2_FAMILIES = (
    ("b50c", (5101, 5102, 5110), _F), ("b50w", (5103, 5104, 5111), _F), ("b50br", (5105, 5106, 5112), _F),
    ("b50wb", (5107, 5108, 5113), _F), ("b100c", (5101, 5102, 5110), _U), ("b100w", (5103, 5104, 5111), _U),
    ("d1", tuple(range(3501, 3506)), _U), ("d3", tuple(range(3501, 3506)), _U),
    ("n1p", tuple(range(3501, 3506)), _F), ("x60t", tuple(range(3501, 3509)), _F),
    ("c0", tuple(range(3501, 3509)), _U))
H2_ROWS = tuple(f"{fam}_s{seed}" for fam, seeds, _legs in H2_FAMILIES for seed in seeds)


def h2_ids(leg: str) -> list:
    """The ids of H2's rows played on ``leg``, in the manifest's order."""
    return [f"{fam}_s{seed}" for fam, seeds, legs in H2_FAMILIES for seed in seeds if leg in legs]


def h2_doc() -> Dict[str, Any]:
    """A stand-in for H2 XCAL's manifest: its 49 rows, each with its own ``legs``, and G1's seven references."""
    cal = [{"id": f"{fam}_s{seed}", "family": fam, "step": 300_000_000 + n, "seed": seed, "sha256": "0" * 64,
            "path": f"/stand-in/{fam}_s{seed}/final_model.zip", "finals_json": None, "legs": list(legs)}
           for n, (fam, seed, legs) in enumerate((f, s, g) for f, seeds, g in H2_FAMILIES for s in seeds)]
    return {"schema": "h2_xcal_files_v1", "play_pin": SP.PLAY_PIN, "panels": list(SP.LEGS[:3]), "pairs": SP.PAIRS,
            "calibrated": cal, "references": copy.deepcopy(REAL["references"])}


@pytest.fixture()
def h2_world(tmp_path, monkeypatch):
    """H2 XCAL's registered shape on stand-in files: 49 rows (49 / 24 / 24 a leg) x 7 columns."""
    return make_world(tmp_path, monkeypatch, registration="h2_xcal", doc=h2_doc())


@pytest.fixture()
def g3_world(tmp_path, monkeypatch):
    """G3 SIXES' registered shape on stand-in files: 6 rows x 7 columns."""
    return make_world(tmp_path, monkeypatch, registration="g3_sixes", doc=g3_doc())


#: H1 OPP-T's rows: the gate cross's (three control files, then three lever forks) and the half-dose leg's (the
#: same six lineages' 470M nodes)
H1_ROWS = ("ctl_s7381", "ctl_s7382", "ctl_s7383", "opt_s7381", "opt_s7382", "opt_s7383")
H1_HALF_ROWS = ("ctl10_s7381", "ctl10_s7382", "ctl10_s7383", "opt10_s7381", "opt10_s7382", "opt10_s7383")


def h1_doc(rows: Sequence[str] = H1_ROWS) -> Dict[str, Any]:
    """A stand-in for H1 OPP-T's gate manifest: ``rows`` under ``calibrated`` (every one an archived final with
    its record, as ``make_files.py`` writes them) and G1's seven references."""
    cal = [{"id": i, "family": i.split("_")[0], "parent": f"rb_x74_swapdose_s{int(i[-4:]) - 10}", "seed": int(i[-4:]),
            "step": 480_000_170 + n, "sha256": "0" * 64, "path": f"/stand-in/{i}/final_model.zip",
            "finals_json": f"/stand-in/{i}/finals.json"} for n, i in enumerate(rows)]
    return {"schema": "h1_opp_t_files_v1", "play_pin": SP.PLAY_PIN, "panels": list(SP.LEGS[:3]), "pairs": SP.PAIRS,
            "references_from": SP.MANIFEST, "calibrated": cal, "references": copy.deepcopy(REAL["references"])}


def h1_half_doc(rows: Sequence[str] = H1_HALF_ROWS) -> Dict[str, Any]:
    """A stand-in for H1 OPP-T's half-dose manifest: six checkpoint rows (no archive record), each on the three
    panels, and G1's seven references."""
    cal = [{"id": i, "family": i.split("_")[0], "parent": f"rb_x74_swapdose_s{int(i[-4:]) - 10}", "seed": int(i[-4:]),
            "step": 470_000_100 + n, "sha256": "0" * 64, "path": f"/stand-in/{i}/checkpoint_470000100_steps.zip",
            "finals_json": None, "legs": list(SP.LEGS[:3])} for n, i in enumerate(rows)]
    return {"schema": "h1_opp_t_half_files_v1", "play_pin": SP.PLAY_PIN, "panels": list(SP.LEGS[:3]),
            "pairs": SP.PAIRS, "references_from": SP.MANIFEST, "calibrated": cal,
            "references": copy.deepcopy(REAL["references"])}


@pytest.fixture()
def h1_world(tmp_path, monkeypatch):
    """H1 OPP-T's gate cross's registered shape on stand-in files: 6 rows x 7 columns."""
    return make_world(tmp_path, monkeypatch, registration="h1_opp_t", doc=h1_doc())


@pytest.fixture()
def h1_half_world(tmp_path, monkeypatch):
    """H1 OPP-T's half-dose leg's registered shape on stand-in files: 6 rows x 7 columns, three panel legs."""
    return make_world(tmp_path, monkeypatch, registration="h1_opp_t_half", doc=h1_half_doc())


#: COOL's rows: H1 OPP-T's three control files, then three lever forks
COOL_ROWS = ("ctl_s7381", "ctl_s7382", "ctl_s7383", "cool_s7381", "cool_s7382", "cool_s7383")


def cool_doc(rows: Sequence[str] = COOL_ROWS) -> Dict[str, Any]:
    """A stand-in for COOL's gate manifest: H1 OPP-T's stand-in (:func:`h1_doc`) with COOL's rows and schema."""
    return dict(h1_doc(rows), schema="cool_files_v1")


@pytest.fixture()
def cool_world(tmp_path, monkeypatch):
    """COOL's gate cross's registered shape on stand-in files: 6 rows x 7 columns."""
    return make_world(tmp_path, monkeypatch, registration="cool", doc=cool_doc())


@pytest.fixture()
def world(tmp_path, monkeypatch):
    """The registered shape on stand-in files: 47 rows x 7 columns."""
    return make_world(tmp_path, monkeypatch)


@pytest.fixture()
def small(tmp_path, monkeypatch):
    """A cut-down world for the ledger tests: 5 rows (:data:`SMALL_ROWS`) x 2 columns."""
    return make_world(tmp_path, monkeypatch, SMALL_ROWS, SMALL_COLS)


def rewrite(w: SimpleNamespace, edit) -> None:
    doc = copy.deepcopy(w.doc)
    edit(doc)
    w.path.write_text(json.dumps(doc))


# ------------------------------------------------------------------------------------- the restated registration
def test_section_5_registers_four_legs_of_329_cells_at_500_pairs_at_this_pin():
    assert "## 5. Step (b): the cross" in TEXT and "## 3. The files ([`files.json`](files.json)" in TEXT
    assert ("**Four legs, one cross each** (`python -m main.refcal.cross`): `forum72`, `heldout72_hpfix`, `p72`, and "
            "`pool`.") in TEXT
    assert ("every calibrated file (the row, the measured side) against every reference (the column): 47 × 7 = 329 "
            "cells a leg, 500 mirrored pairs a cell") in TEXT
    assert (SP.N_CALIBRATED, SP.N_REFERENCES, SP.PAIRS, SP.LEGS) == (47, 7, 500, (
        "forum72", "heldout72_hpfix", "p72", "pool"))
    assert ("X70's deciding cross, unchanged: `main.h2h play-many`, both sides greedy, batches of 500 pairs, schedule "
            "seed 0, `--oracle-reveal-mode off`, purpose `ab`, label `g1_refcal`; family `refcal_<leg>_h2h`, request "
            "`refcal_<leg>`. A cell's score is wins plus half the draws over the games, from the row's side.") in TEXT
    assert f"**The pin:** `{SP.PLAY_PIN}`" in TEXT and SP.LABEL == "g1_refcal"
    assert "on a U leg both sides draw from the leg's registered panel (`--panel`" in TEXT
    assert "On the pool leg, the players' evaluation team builder" in TEXT
    assert "**One look a leg.** A work dir that holds `read.json` is finished. No top-up, no replay." in TEXT
    assert "**The pool leg is REPORTED**" in TEXT
    assert "(`python -m main.refcal.cross`: plan, load-check, drive, read)" in TEXT
    assert "`designs/tools/refcal_tools.md`" in TEXT and repo_path("designs/tools/refcal_tools.md").is_file()
    assert "``decide`` takes the three U legs' ``report.json`` (``python -m main.refcal.cross``, schema" in " ".join(
        (repo_path(SP.PREREG).parent / "refcal_rule.py").read_text().split())


# ---------------------------------------------------------------------------------------- the committed manifest
def test_the_committed_manifest_is_the_registered_shape_and_no_file_is_hashed(monkeypatch):
    monkeypatch.setattr(SP, "sha256_of", lambda _p: pytest.fail("a unit test re-hashed a registered file"))
    doc = SP.manifest()
    assert doc == REAL and doc["schema"] == SP.SCHEMA == "g1_refcal_files_v1"
    assert (len(doc["calibrated"]), len(doc["references"])) == (47, 7) == (SP.N_CALIBRATED, SP.N_REFERENCES)
    assert collections.Counter(e["family"] for e in doc["calibrated"]) == {"c0": 8, "swap": 27, "b1": 12}
    assert doc["panels"] == ["forum72", "heldout72_hpfix", "p72"] == list(SP.LEGS[:3]) and SP.LEGS[3] == "pool"
    assert doc["play_pin"] == SP.PLAY_PIN == X73.PLAY_PIN and doc["pairs"] == SP.PAIRS == 500
    files = SP.load(doc["calibrated"], verify=False) + SP.load(doc["references"], verify=False)
    assert len({f.sha256 for f in files}) == len({f.id for f in files}) == 54
    assert [f.id for f in files[:47]] == [e["id"] for e in doc["calibrated"]]
    assert all(isinstance(f.step, int) and isinstance(f.seed, int) for f in files[:47])
    assert all(f.step is None and f.seed is None for f in files[47:])
    first: Dict[str, str] = {}
    for e in doc["calibrated"]:
        first.setdefault(e["family"], e["id"])
    assert tuple(first.values()) == SP.REHEARSAL_ROWS == ("b200_s5101", "c0_s3501", "s300_s7321")
    assert [e["id"] for e in SP.rehearsal_entries(doc)] == list(SP.REHEARSAL_ROWS)
    assert set(SMALL_ROWS) <= {e["id"] for e in doc["calibrated"]}
    assert repo_path(SP.PREREG).parent == repo_path(SP.MANIFEST).parent and repo_path(SP.PREREG).is_file()


def _drop_row(doc):
    del doc["calibrated"][-1]


def _drop_col(doc):
    del doc["references"][-1]


def _same_id(doc):
    doc["references"][0]["id"] = doc["calibrated"][3]["id"]


def _reference_among_the_calibrated(doc):
    doc["references"][2]["sha256"] = doc["calibrated"][5]["sha256"]


def _other_first(doc):
    doc["calibrated"][0]["id"] = "b200_s5199"


@pytest.mark.parametrize("edit, why", [
    (lambda d: d.update(schema="g1_refcal_files_v2"), "names {'schema': 'g1_refcal_files_v2'}"),
    (lambda d: d.update(play_pin="333a73ddda7829b9ccdf9e17ef04624eb40edeba"), "names {'play_pin': '333a73dd"),
    (lambda d: d.update(panels=["forum72", "heldout72", "p72"]), "names {'panels': "),
    (lambda d: d.update(pairs=4000), "names {'pairs': 4000}"),
    (_drop_row, "46 calibrated files and 7 references, not 47 and 7"),
    (_drop_col, "47 calibrated files and 6 references, not 47 and 7"),
    (_same_id, "id named twice among the 54 files: ['b250_s5101']"),
    (_reference_among_the_calibrated, "sha256 named twice among the 54 files"),
    (lambda d: d["calibrated"][0].update(family="c1"), "family 'c1' is not one of"),
    (lambda d: d["calibrated"][1].update(path="models/x/final_model.zip"), "is not an absolute .zip"),
    (lambda d: d["references"][1].update(path="/models/x/final_model.pt"), "is not an absolute .zip"),
    (lambda d: d["references"][0].update(sha256="ABC"), "sha256 is not 64 lower-case hex digits"),
    (lambda d: d["calibrated"][2].update(step="200000204"), "step and seed are integers"),
    (lambda d: d["calibrated"][9].update(finals_json="finals.json"), "is neither null nor an absolute path"),
    (lambda d: d["calibrated"][0].pop("finals_json"), "is neither null nor an absolute path"),
    (_other_first, "is ('b200_s5199', 'c0_s3501', 's300_s7321'), not the rehearsal's rows"),
    (lambda d: d.update(calibrated={}), "calibrated and references are lists"),
])
def test_a_manifest_that_is_not_the_registered_shape_is_refused(world, edit, why):
    SP.manifest()
    rewrite(world, edit)
    with pytest.raises(SP.SpecError) as exc:
        SP.manifest()
    assert why in str(exc.value) and str(world.path) in str(exc.value)


def test_a_manifest_that_is_gone_or_not_json_is_refused(world):
    world.path.write_text("{not json")
    with pytest.raises(SP.SpecError, match="unreadable"):
        SP.manifest()
    world.path.write_text("[]")
    with pytest.raises(SP.SpecError, match="not an object"):
        SP.manifest()
    world.path.unlink()
    with pytest.raises(SP.SpecError, match="unreadable"):
        SP.manifest()


# ------------------------------------------------------------------------------------------- a registered file
def test_load_returns_the_verified_files_in_manifest_order(world):
    doc = SP.manifest()
    rows, cols = SP.load(doc["calibrated"]), SP.load(doc["references"])
    assert [(f.id, f.sha256, f.path, f.step, f.seed) for f in rows] == [
        (e["id"], e["sha256"], e["path"], e["step"], e["seed"]) for e in world.doc["calibrated"]]
    assert [(f.id, f.sha256, f.path, f.step, f.seed) for f in cols] == [
        (e["id"], e["sha256"], e["path"], None, None) for e in world.doc["references"]]
    assert all(SP.sha256_of(Path(f.path)) == f.sha256 for f in (*rows, *cols))
    assert sum(e["finals_json"] is not None for e in doc["calibrated"]) == 27          # the archived finals
    assert SP.load([]) == []


def test_a_file_that_is_gone_is_refused_and_never_substituted(world):
    e = world.doc["calibrated"][4]
    Path(e["path"]).unlink()
    with pytest.raises(SP.SpecError, match=rf"{e['id']}: .*final_model.zip is GONE \(.*PREREG.md names this file; "
                                           rf"nothing is substituted\)"):
        SP.load(world.doc["calibrated"])
    SP.load(world.doc["references"])                                  # the columns do not read it
    assert [f.id for f in SP.load(world.doc["calibrated"], verify=False)][4] == e["id"]      # opens no file


def test_a_file_that_moved_or_is_off_its_record_is_refused(world):
    plain = world.doc["calibrated"][0]
    filed = next(e for e in world.doc["calibrated"] if e["finals_json"] is not None)
    assert plain["finals_json"] is None
    Path(plain["path"]).write_bytes(b"retrained")
    with pytest.raises(SP.SpecError, match=rf"{plain['id']}: .*has sha256 .*not the registered .*: the file moved"):
        SP.load([plain, filed])
    record = Path(filed["finals_json"])
    good = record.read_text()
    record.write_text(json.dumps({"files": {SP.FINAL: {"sha256": "0" * 64}}}))
    with pytest.raises(SP.SpecError, match=rf"{filed['id']}: .*finals.json records final_model.zip at sha256 "
                                           rf"000000000000, not the registered"):
        SP.load([filed])
    for bad in ("{not json", json.dumps([]), json.dumps({"files": {SP.FINAL: "x"}})):
        record.write_text(bad)
        with pytest.raises(SP.SpecError, match=rf"{filed['id']}: .*finals.json"):
            SP.load([filed])
    record.unlink()
    with pytest.raises(SP.SpecError, match=rf"{filed['id']}: .*finals.json: unreadable"):
        SP.load([filed])
    record.write_text(good)
    assert [f.id for f in SP.load([filed])] == [filed["id"]]
    # every problem of every entry is named in one refusal
    Path(filed["path"]).unlink()
    with pytest.raises(SP.SpecError) as exc:
        SP.load([plain, filed])
    assert "the file moved" in str(exc.value) and "is GONE" in str(exc.value)


# ---------------------------------------------------------------------------------------------------- the legs
def test_the_four_legs_and_their_names():
    assert SP.LEGS == ("forum72", "heldout72_hpfix", "p72", "pool") and SP.LABEL == "g1_refcal"
    for leg in SP.LEGS[:3]:
        assert SP.panel_of(leg) == leg
        assert f"both sides draw from the registered panel {leg}; ONE look" in SP.family_rule(leg)
        assert "decides nothing" not in SP.family_rule(leg)
    assert SP.panel_of("pool") is None
    assert "the players' eval team builder (no panel): REPORTED beside, decides nothing; ONE look" in SP.family_rule(
        "pool")
    for leg in SP.LEGS:
        assert SP.leg_names(leg) == SP.leg_names(leg, False) == (f"refcal_{leg}_h2h", f"refcal_{leg}")
        assert SP.leg_names(leg, True) == ("refcal_rehearsal_h2h", f"refcal_rehearsal_{leg}")
        rule = SP.family_rule(leg)
        assert rule.startswith(f"{SP.PREREG} §5: REF-CAL leg {leg}: 47 calibrated files x 7 fixed references, "
                               f"329 cells x 500 mirrored pairs, ")
        assert rule.endswith("; ONE look; the class is refcal_rule.py's over the three U legs") and "\n" not in rule
    names = [n for leg in SP.LEGS for reh in (False, True) for n in SP.leg_names(leg, reh)]
    assert len(set(names)) == 4 + 4 + 4 + 1                          # one rehearsal family, every other name its own
    for fn in (SP.panel_of, SP.leg_names, SP.family_rule):
        with pytest.raises(SP.SpecError, match="leg 'home72' is not one of"):
            fn("home72")


# ------------------------------------------------------------------------------------------ the registrations
def test_the_registrations_and_an_unknown_one():
    assert sorted(SP.REGISTRATIONS) == [
        "avg3", "cool", "g1", "g3_sixes", "grow1_a", "grow1_a1", "grow1_a2", "grow1_b", "grow1_b1", "h1_opp_t",
        "h1_opp_t_half", "h2_xcal", "samp_tune", "samp_tune_s2"]
    assert SP.DEFAULT_REGISTRATION == "g1"
    g1, g3, h2 = SP.registration("g1"), SP.registration("g3_sixes"), SP.registration("h2_xcal")
    assert SP.registration() is g1 and all(r.name == k for k, r in SP.REGISTRATIONS.items())
    assert dataclasses.asdict(g1) == {
        "name": "g1", "prereg": "designs/research_state/measurements/g1_refcal_2026-12-19/PREREG.md",
        "manifest": "designs/research_state/measurements/g1_refcal_2026-12-19/files.json",
        "schema": "g1_refcal_files_v1", "n_rows": 47, "n_refs": 7, "families": ("c0", "swap", "b1"),
        "rehearsal_rows": ("b200_s5101", "c0_s3501", "s300_s7321"), "label": "g1_refcal",
        "rehearsal_label": "refcal_rehearsal", "prefix": "refcal", "report_schema": "g1_refcal_leg_v1",
        "what": "REF-CAL", "rule_file": "refcal_rule.py", "section": "§5", "leg_rows": (), "schedule_seed": 0}
    assert (g1.prereg, g1.manifest, g1.schema, g1.label, g1.n_rows, g1.n_refs, g1.families, g1.rehearsal_rows,
            g1.rehearsal_family) == (SP.PREREG, SP.MANIFEST, SP.SCHEMA, SP.LABEL, SP.N_CALIBRATED, SP.N_REFERENCES,
                                     SP.FAMILIES, SP.REHEARSAL_ROWS, SP.REHEARSAL_FAMILY)
    assert dataclasses.asdict(g3) == {
        "name": "g3_sixes", "prereg": "designs/research_state/measurements/g3_sixes_2026-12-20/PREREG.md",
        "manifest": "designs/research_state/measurements/g3_sixes_2026-12-20/files.json",
        "schema": "g3_sixes_files_v1", "n_rows": 6, "n_refs": 7, "families": ("ctl", "six"),
        "rehearsal_rows": ("ctl_s7381",), "label": "g3_sixes", "rehearsal_label": "g3sixes_rehearsal",
        "prefix": "g3sixes", "report_schema": "g3_sixes_leg_v1", "what": "G3 SIXES gate cross",
        "rule_file": "g3_rule.py", "section": "§6", "leg_rows": (), "schedule_seed": 0}
    assert (g1.n_cells, g3.n_cells, g3.rehearsal_family) == (329, 42, "g3sixes_rehearsal_h2h")
    assert Path(g3.prereg).parent == Path(g3.manifest).parent
    assert dataclasses.asdict(h2) == {
        "name": "h2_xcal", "prereg": "designs/research_state/measurements/h2_xcal_2026-12-21/PREREG.md",
        "manifest": "designs/research_state/measurements/h2_xcal_2026-12-21/files.json",
        "schema": "h2_xcal_files_v1", "n_rows": 49, "n_refs": 7,
        "families": ("b50c", "b50w", "b50br", "b50wb", "b100c", "b100w", "d1", "d3", "n1p", "x60t", "c0"),
        "rehearsal_rows": ("b100c_s5101", "b100w_s5103", "c0_s3501"), "label": "h2_xcal",
        "rehearsal_label": "h2xcal_rehearsal", "prefix": "h2xcal", "report_schema": "h2_xcal_leg_v1",
        "what": "H2 XCAL", "rule_file": "xcal_rule.py", "section": "§5",
        "leg_rows": (("forum72", 49), ("heldout72_hpfix", 24), ("p72", 24)), "schedule_seed": 0}
    assert Path(h2.prereg).parent == Path(h2.manifest).parent
    # the legs a registration plays, and the rows of each: every row on the four legs, or H2's own
    assert g1.legs == g3.legs == SP.LEGS and h2.legs == SP.LEGS[:3]
    assert [g1.rows_on(leg) for leg in SP.LEGS] == [47] * 4 and [g3.rows_on(leg) for leg in SP.LEGS] == [6] * 4
    assert [h2.rows_on(leg) for leg in h2.legs] == [49, 24, 24] and sum(n for _leg, n in h2.leg_rows) == 97
    with pytest.raises(SP.SpecError, match="leg 'pool' is not a leg of the registration h2_xcal: it plays "
                                           r"\['forum72', 'heldout72_hpfix', 'p72'\]"):
        h2.rows_on("pool")
    for bad in ("g2", "G1", "", None):
        with pytest.raises(SP.SpecError, match="is not one of \\['avg3', 'cool', 'g1', 'g3_sixes', 'grow1_a', 'grow1_a1', "
                                             "'grow1_a2', 'grow1_b', 'grow1_b1', 'h1_opp_t', "
                                               "'h1_opp_t_half', 'h2_xcal', 'samp_tune', 'samp_tune_s2'\\]"):
            SP.registration(bad)
    with pytest.raises(SP.SpecError, match="registration 'g2'"):
        SP.manifest("g2")
    with pytest.raises(dataclasses.FrozenInstanceError):
        g3.n_rows = 47  # type: ignore[misc]


def test_a_g3_manifest_of_six_rows_validates_and_its_rehearsal_is_the_first_control_file(g3_world):
    doc = SP.manifest("g3_sixes")
    assert doc == g3_world.doc and [e["id"] for e in doc["calibrated"]] == list(G3_ROWS)
    assert [e["family"] for e in doc["calibrated"]] == ["ctl"] * 3 + ["six"] * 3 and len(doc["references"]) == 7
    assert [e["id"] for e in SP.rehearsal_entries(doc, "g3_sixes")] == ["ctl_s7381"]
    assert SP.rehearsal_entries(doc) == []                            # G1's rehearsal rows are not G3's
    rows = SP.load(doc["calibrated"], registration_name="g3_sixes")
    assert [f.id for f in rows] == list(G3_ROWS) and [f.seed for f in rows] == [7381, 7382, 7383] * 2
    Path(doc["calibrated"][3]["path"]).unlink()
    with pytest.raises(SP.SpecError, match=r"six_s7381: .* is GONE \(designs/research_state/measurements/"
                                           r"g3_sixes_2026-12-20/PREREG.md names this file"):
        SP.load(doc["calibrated"], registration_name="g3_sixes")


def _ctl_only(doc):
    del doc["calibrated"][3:]


def _six_first(doc):
    doc["calibrated"].reverse()


def _no_six(doc):
    for n, e in enumerate(doc["calibrated"][3:]):
        e.update(family="ctl", id=f"ctl_s739{n}")


@pytest.mark.parametrize("edit, why", [
    (_ctl_only, "3 calibrated files and 7 references, not 6 and 7"),
    (lambda d: d["references"].pop(), "6 calibrated files and 6 references, not 6 and 7"),
    (lambda d: d["calibrated"][4].update(family="swap"), "family 'swap' is not one of ('ctl', 'six')"),
    (lambda d: d.update(schema="g1_refcal_files_v1"), "not {'schema': 'g3_sixes_files_v1'}"),
    (lambda d: d["calibrated"][0].update(id="ctl_s7399"), "which does not hold the rehearsal's rows ('ctl_s7381',)"),
    (_six_first, "is ('six_s7383', 'ctl_s7383'), which does not hold the rehearsal's rows ('ctl_s7381',)"),
    (_no_six, "no calibrated file of the families ('six',)"),
    (lambda d: d["calibrated"][5].update(id="ctl_s7381"), "id named twice among the 13 files: ['ctl_s7381']"),
])
def test_a_g3_manifest_that_is_not_the_registered_shape_is_refused(g3_world, edit, why):
    SP.manifest("g3_sixes")
    rewrite(g3_world, edit)
    with pytest.raises(SP.SpecError) as exc:
        SP.manifest("g3_sixes")
    assert why in str(exc.value) and str(g3_world.path) in str(exc.value)
    assert "47" not in str(exc.value).replace(str(g3_world.path), "")


def test_g3s_legs_are_played_under_g3s_names_and_its_rule_names_nothing_of_g1s():
    g3 = SP.registration("g3_sixes")
    for leg in SP.LEGS:
        assert SP.leg_names(leg, False, "g3_sixes") == (f"g3sixes_{leg}_h2h", f"g3sixes_{leg}")
        assert SP.leg_names(leg, True, "g3_sixes") == ("g3sixes_rehearsal_h2h", f"g3sixes_rehearsal_{leg}")
        assert (SP.cross_name(leg, "g3_sixes"), SP.cross_name(leg)) == (f"g3sixes_{leg}", f"refcal_{leg}")
        rule = SP.family_rule(leg, "g3_sixes")
        assert rule.startswith(f"{g3.prereg} §6: G3 SIXES gate cross leg {leg}: 6 calibrated files x 7 fixed "
                               f"references, 42 cells x 500 mirrored pairs, ")
        assert rule.endswith("; ONE look; the class is g3_rule.py's over the three U legs") and "\n" not in rule
        assert not any(x in rule for x in ("47", "329", "refcal", "REF-CAL", "g1_", "§5"))
        assert ("decides nothing" in rule) == (leg == "pool") and (f"registered panel {leg}" in rule) == (leg != "pool")
    names = [n for reg in SP.REGISTRATIONS for leg in SP.registration(reg).legs for reh in (False, True)
             for n in SP.leg_names(leg, reh, reg)]
    assert len(set(names)) == 4 * (4 + 4 + 4 + 1) + 8 * (3 + 3 + 3 + 1) + (5 + 5 + 5 + 1) + (1 + 1 + 1 + 1)  # no name of one registration is another's
    with pytest.raises(SP.SpecError, match="leg 'home72' is not one of"):
        SP.cross_name("home72", "g3_sixes")
    with pytest.raises(SP.SpecError, match="registration 'g3'"):
        SP.family_rule("forum72", "g3")


# ------------------------------------------------------------------- H2 XCAL: each row on its own contrast's panels
H2 = "h2_xcal"


def test_the_committed_h2_manifest_is_the_registered_shape_and_its_contrasts_fit_its_rows_legs():
    """The committed manifest itself (no file is opened but it): 49 rows at 49 / 24 / 24 a leg, and every banked
    contrast's files are rows played on every panel of that contrast."""
    doc = SP.manifest(H2)
    h2 = SP.registration(H2)
    cal = {e["id"]: e for e in doc["calibrated"]}
    assert list(cal) == list(H2_ROWS) and len(doc["references"]) == 7
    assert doc["references"] == REAL["references"] and doc["references_from"] == SP.MANIFEST
    assert doc["rows_by_leg"] == dict(h2.leg_rows)
    for leg in h2.legs:
        assert [e["id"] for e in SP.leg_entries(doc, leg, H2)] == h2_ids(leg)
    assert [e["id"] for e in SP.rehearsal_entries(doc, H2)] == list(h2.rehearsal_rows)
    assert sorted(doc["contrasts"]) == ["breadth_F", "d1_U", "d3_U", "n1p_F", "width_U", "x60t_F"]
    used = set()
    for name, con in doc["contrasts"].items():
        assert con["panels"] == (_U if name.endswith("_U") else _F) and set(con["arms"]) == set(con["files"])
        assert abs(sum(con["arms"].values())) < 1e-12                 # a contrast: the coefficients sum to zero
        for arm, ids in con["files"].items():
            assert ids and len(set(ids)) == len(ids)
            for i in ids:
                assert set(con["panels"]) <= set(cal[i]["legs"]), (name, i)
            used.update(ids)
    assert used == set(cal)                                           # no row is played for no contrast
    assert doc["contrasts"]["x60t_F"]["files"]["off"] == [f"c0_s{s}" for s in range(3501, 3509)]
    for name in ("d1_U", "d3_U", "n1p_F"):
        assert doc["contrasts"][name]["files"]["off"] == [f"c0_s{s}" for s in range(3501, 3506)]
    assert doc["contrasts"]["breadth_F"]["arms"] == {"Br": 0.5, "WB": 0.5, "C": -0.5, "W": -0.5}
    assert doc["contrasts"]["width_U"]["arms"] == {"W": 1, "C": -1}


def test_h2s_rows_are_planned_on_their_own_legs_and_the_pool_is_no_leg_of_it(h2_world):
    doc = SP.manifest(H2)
    assert doc == h2_world.doc and [e["id"] for e in doc["calibrated"]] == list(H2_ROWS)
    counts = {leg: len(SP.leg_entries(doc, leg, H2)) for leg in SP.registration(H2).legs}
    assert counts == {"forum72": 49, "heldout72_hpfix": 24, "p72": 24}
    assert [e["id"] for e in SP.leg_entries(doc, "p72", H2)] == h2_ids("p72")
    assert not any(e["family"] in ("b50c", "b50w", "b50br", "b50wb", "n1p", "x60t")
                   for e in SP.leg_entries(doc, "heldout72_hpfix", H2))
    assert [e["id"] for e in SP.rehearsal_entries(doc, H2)] == ["b100c_s5101", "b100w_s5103", "c0_s3501"]
    for fn in (lambda: SP.leg_entries(doc, "pool", H2), lambda: SP.leg_names("pool", False, H2),
               lambda: SP.leg_names("pool", True, H2), lambda: SP.cross_name("pool", H2),
               lambda: SP.family_rule("pool", H2)):
        with pytest.raises(SP.SpecError, match="leg 'pool' is not a leg of the registration h2_xcal"):
            fn()
    with pytest.raises(SP.SpecError, match="leg 'home72' is not one of"):
        SP.leg_entries(doc, "home72", H2)
    # a registration without per-row legs plays every row on every leg
    g1 = json.loads(repo_path(SP.MANIFEST).read_text())
    assert all(SP.leg_entries(g1, leg) == g1["calibrated"] for leg in SP.LEGS)


@pytest.mark.parametrize("edit, why", [
    (lambda d: d["calibrated"][0].pop("legs"), "legs None is not a non-empty subset of"),
    (lambda d: d["calibrated"][0].update(legs=[]), "legs [] is not a non-empty subset of"),
    (lambda d: d["calibrated"][20].update(legs=["p72", "forum72"]), "legs ['p72', 'forum72'] is not a non-empty"),
    (lambda d: d["calibrated"][20].update(legs=["forum72", "pool"]), "legs ['forum72', 'pool'] is not a non-empty"),
    (lambda d: d["calibrated"][0].update(legs=list(_U)),
     "the rows of each leg are {'forum72': 49, 'heldout72_hpfix': 25, 'p72': 25}, not the registered"),
    (lambda d: d["calibrated"][-8].update(legs=list(_F)), "the rehearsal's rows ['c0_s3501'] are not played on every"),
    (lambda d: d["calibrated"].pop(), "48 calibrated files and 7 references, not 49 and 7"),
])
def test_an_h2_manifest_whose_legs_are_not_the_registered_ones_is_refused(h2_world, edit, why):
    SP.manifest(H2)
    rewrite(h2_world, edit)
    with pytest.raises(SP.SpecError) as exc:
        SP.manifest(H2)
    assert why in str(exc.value) and str(h2_world.path) in str(exc.value)


def test_a_row_that_names_legs_is_refused_where_every_row_plays_every_leg(g3_world):
    rewrite(g3_world, lambda d: d["calibrated"][2].update(legs=["forum72"]))
    with pytest.raises(SP.SpecError, match=r"calibrated\[2\] \(ctl_s7383\): names legs, and the registration plays "
                                           r"every row on every leg"):
        SP.manifest("g3_sixes")


def test_h2s_legs_are_played_under_h2s_names_and_its_rule_counts_the_legs_own_rows():
    h2 = SP.registration(H2)
    for leg, rows in h2.leg_rows:
        assert SP.leg_names(leg, False, H2) == (f"h2xcal_{leg}_h2h", f"h2xcal_{leg}")
        assert SP.leg_names(leg, True, H2) == ("h2xcal_rehearsal_h2h", f"h2xcal_rehearsal_{leg}")
        assert SP.cross_name(leg, H2) == f"h2xcal_{leg}"
        rule = SP.family_rule(leg, H2)
        assert rule.startswith(f"{h2.prereg} §5: H2 XCAL leg {leg}: {rows} calibrated files x 7 fixed references, "
                               f"{7 * rows} cells x 500 mirrored pairs, both sides draw from the registered panel "
                               f"{leg}")
        assert rule.endswith("; ONE look; the class is xcal_rule.py's over the three U legs") and "\n" not in rule
        assert not any(x in rule for x in ("47", "329", "refcal", "REF-CAL", "g1_", "g3", "decides nothing"))
    assert [7 * n for _leg, n in h2.leg_rows] == [343, 168, 168]


# ------------------------------------------- H1 OPP-T: the gate cross (G3's shape) and the REPORTED half-dose leg
H1, H1H = "h1_opp_t", "h1_opp_t_half"
H1_DIR = "designs/research_state/measurements/h1_opp_t_2026-12-21"


def test_h1s_gate_cross_is_g3s_registration_under_h1s_names_and_its_half_dose_leg_is_reported():
    g3, h1, half = SP.registration("g3_sixes"), SP.registration(H1), SP.registration(H1H)
    assert dataclasses.asdict(h1) == {
        "name": "h1_opp_t", "prereg": f"{H1_DIR}/PREREG.md", "manifest": f"{H1_DIR}/files.json",
        "schema": "h1_opp_t_files_v1", "n_rows": 6, "n_refs": 7, "families": ("ctl", "opt"),
        "rehearsal_rows": ("ctl_s7381",), "label": "h1_opp_t", "rehearsal_label": "h1oppt_rehearsal",
        "prefix": "h1oppt", "report_schema": "h1_opp_t_leg_v1", "what": "H1 OPP-T gate cross",
        "rule_file": "h1_rule.py", "section": "§6", "leg_rows": (), "schedule_seed": 1}
    # G3's entry with the names changed and, since H1's Amendment 2, the schedule seed (G3 played these control
    # files on seed 0): the same shape, legs, rehearsal row and section
    assert (g3.schedule_seed, h1.schedule_seed, half.schedule_seed) == (0, 1, 0)
    same = ("n_rows", "n_refs", "rehearsal_rows", "section", "leg_rows")
    assert {k: getattr(h1, k) for k in same} == {k: getattr(g3, k) for k in same}
    assert type(h1) is type(g3) is SP.Registration and h1.legs == SP.LEGS and h1.n_cells == 42
    assert [h1.rows_on(leg) for leg in SP.LEGS] == [6] * 4 and h1.rehearsal_family == "h1oppt_rehearsal_h2h"
    assert h1.reader == "the class is h1_rule.py's over the three U legs"
    assert repo_path(h1.prereg).is_file() and (repo_path(h1.prereg).parent / h1.rule_file).is_file()
    assert dataclasses.asdict(half) == {
        "name": "h1_opp_t_half", "prereg": f"{H1_DIR}/PREREG.md", "manifest": f"{H1_DIR}/files_half.json",
        "schema": "h1_opp_t_half_files_v1", "n_rows": 6, "n_refs": 7, "families": ("ctl10", "opt10"),
        "rehearsal_rows": ("ctl10_s7381",), "label": "h1_opp_t_half", "rehearsal_label": "h1oppthalf_rehearsal",
        "prefix": "h1oppthalf", "report_schema": "h1_opp_t_half_leg_v1", "what": "H1 OPP-T half-dose cross",
        "rule_file": "half_dose_report.py", "section": "§6.1",
        "leg_rows": (("forum72", 6), ("heldout72_hpfix", 6), ("p72", 6)), "schedule_seed": 0}
    # the half-dose leg adds no field: it differs in kind (REPORTED, no class) and plays no pool leg
    assert type(half) is SP.ReportedRegistration and isinstance(half, SP.Registration)
    assert [f.name for f in dataclasses.fields(half)] == [f.name for f in dataclasses.fields(g3)]
    assert half.legs == SP.LEGS[:3] and [half.rows_on(leg) for leg in half.legs] == [6] * 3 and half.n_cells == 42
    assert half.reader == "REPORTED by half_dose_report.py over the three U legs, never a class"
    assert (repo_path(half.prereg).parent / half.rule_file).is_file()
    with pytest.raises(SP.SpecError, match="leg 'pool' is not a leg of the registration h1_opp_t_half"):
        half.rows_on("pool")
    # every other registration is read by a rule file's class
    assert all(type(r) is SP.Registration and r.reader == f"the class is {r.rule_file}'s over the three U legs"
               for k, r in SP.REGISTRATIONS.items() if k != H1H and not k.startswith("samp_tune"))
    # a stand-in world (dataclasses.replace) keeps the kind
    assert type(dataclasses.replace(half, n_rows=3)) is SP.ReportedRegistration


def test_an_h1_manifest_of_six_rows_validates_and_its_rehearsal_is_the_first_control_file(h1_world):
    doc = SP.manifest(H1)
    assert doc == h1_world.doc and [e["id"] for e in doc["calibrated"]] == list(H1_ROWS)
    assert [e["family"] for e in doc["calibrated"]] == ["ctl"] * 3 + ["opt"] * 3 and len(doc["references"]) == 7
    assert [e["id"] for e in SP.rehearsal_entries(doc, H1)] == ["ctl_s7381"]
    assert all(SP.leg_entries(doc, leg, H1) == doc["calibrated"] for leg in SP.LEGS)
    rows = SP.load(doc["calibrated"], registration_name=H1)          # each final against its archive record
    assert [f.id for f in rows] == list(H1_ROWS) and [f.seed for f in rows] == [7381, 7382, 7383] * 2
    Path(doc["calibrated"][3]["path"]).unlink()
    with pytest.raises(SP.SpecError, match=r"opt_s7381: .* is GONE \(designs/research_state/measurements/"
                                           r"h1_opp_t_2026-12-21/PREREG.md names this file"):
        SP.load(doc["calibrated"], registration_name=H1)


def _h1_ctl_only(doc):
    del doc["calibrated"][3:]


@pytest.mark.parametrize("edit, why", [
    (_h1_ctl_only, "3 calibrated files and 7 references, not 6 and 7"),       # the manifest before `arm`
    (lambda d: d["references"].pop(), "6 calibrated files and 6 references, not 6 and 7"),
    (lambda d: d["calibrated"][4].update(family="six"), "family 'six' is not one of ('ctl', 'opt')"),
    (lambda d: d.update(schema="g3_sixes_files_v1"), "not {'schema': 'h1_opp_t_files_v1'}"),
    (lambda d: d["calibrated"][0].update(id="ctl_s7399"), "which does not hold the rehearsal's rows ('ctl_s7381',)"),
    (lambda d: d["calibrated"].reverse(), "which does not hold the rehearsal's rows ('ctl_s7381',)"),
    (lambda d: d["calibrated"][5].update(id="ctl_s7381"), "id named twice among the 13 files: ['ctl_s7381']"),
    (lambda d: d["calibrated"][2].update(legs=["forum72"]), "names legs, and the registration plays every row"),
])
def test_an_h1_manifest_that_is_not_the_registered_shape_is_refused(h1_world, edit, why):
    SP.manifest(H1)
    rewrite(h1_world, edit)
    with pytest.raises(SP.SpecError) as exc:
        SP.manifest(H1)
    assert why in str(exc.value) and str(h1_world.path) in str(exc.value)


def test_an_h1_half_dose_manifest_is_six_checkpoint_rows_on_the_three_panels(h1_half_world):
    doc = SP.manifest(H1H)
    assert doc == h1_half_world.doc and [e["id"] for e in doc["calibrated"]] == list(H1_HALF_ROWS)
    assert [e["family"] for e in doc["calibrated"]] == ["ctl10"] * 3 + ["opt10"] * 3
    assert all(e["finals_json"] is None and e["path"].endswith(".zip") for e in doc["calibrated"])
    for leg in SP.LEGS[:3]:
        assert SP.leg_entries(doc, leg, H1H) == doc["calibrated"]
    assert [e["id"] for e in SP.rehearsal_entries(doc, H1H)] == ["ctl10_s7381"]
    assert [f.id for f in SP.load(doc["calibrated"], registration_name=H1H)] == list(H1_HALF_ROWS)
    for fn in (lambda: SP.leg_entries(doc, "pool", H1H), lambda: SP.leg_names("pool", False, H1H),
               lambda: SP.cross_name("pool", H1H), lambda: SP.family_rule("pool", H1H)):
        with pytest.raises(SP.SpecError, match="leg 'pool' is not a leg of the registration h1_opp_t_half"):
            fn()


@pytest.mark.parametrize("edit, why", [
    (lambda d: d["calibrated"].__delitem__(slice(3, None)), "3 calibrated files and 7 references, not 6 and 7"),
    (lambda d: d["calibrated"][0].pop("legs"), "legs None is not a non-empty subset of"),
    (lambda d: d["calibrated"][4].update(legs=["forum72"]),
     "the rows of each leg are {'forum72': 6, 'heldout72_hpfix': 5, 'p72': 5}, not the registered"),
    (lambda d: d["calibrated"][1].update(legs=["forum72", "pool"]), "legs ['forum72', 'pool'] is not a non-empty"),
    (lambda d: d["calibrated"][3].update(family="opt"), "family 'opt' is not one of ('ctl10', 'opt10')"),
    (lambda d: d.update(schema="h1_opp_t_files_v1"), "not {'schema': 'h1_opp_t_half_files_v1'}"),
])
def test_an_h1_half_dose_manifest_that_is_not_the_registered_shape_is_refused(h1_half_world, edit, why):
    SP.manifest(H1H)
    rewrite(h1_half_world, edit)
    with pytest.raises(SP.SpecError) as exc:
        SP.manifest(H1H)
    assert why in str(exc.value) and str(h1_half_world.path) in str(exc.value)


def test_h1s_legs_are_played_under_h1s_names_and_the_half_dose_rule_text_names_no_class():
    h1, half = SP.registration(H1), SP.registration(H1H)
    for leg in SP.LEGS:
        assert SP.leg_names(leg, False, H1) == (f"h1oppt_{leg}_h2h", f"h1oppt_{leg}")
        assert SP.leg_names(leg, True, H1) == ("h1oppt_rehearsal_h2h", f"h1oppt_rehearsal_{leg}")
        assert SP.cross_name(leg, H1) == f"h1oppt_{leg}"
        rule = SP.family_rule(leg, H1)
        assert rule.startswith(f"{h1.prereg} §6: H1 OPP-T gate cross leg {leg}: 6 calibrated files x 7 fixed "
                               f"references, 42 cells x 500 mirrored pairs, schedule seed 1, ")
        assert rule.endswith("; ONE look; the class is h1_rule.py's over the three U legs") and "\n" not in rule
        assert not any(x in rule for x in ("47", "329", "refcal", "REF-CAL", "g1_", "g3", "SIXES", "half", "§5"))
        assert ("decides nothing" in rule) == (leg == "pool") and (f"registered panel {leg}" in rule) == (leg != "pool")
        # G3's rule text with G3's own words replaced and the seed named is H1's: the entry changes names and the
        # schedule seed (Amendment 2), and nothing else
        g3 = SP.registration("g3_sixes")
        assert SP.family_rule(leg, "g3_sixes").replace(g3.prereg, h1.prereg).replace(
            "G3 SIXES", "H1 OPP-T").replace("g3_rule.py", "h1_rule.py").replace(
            "mirrored pairs, ", "mirrored pairs, schedule seed 1, ") == rule
    for leg in SP.LEGS[:3]:
        assert SP.leg_names(leg, False, H1H) == (f"h1oppthalf_{leg}_h2h", f"h1oppthalf_{leg}")
        assert SP.leg_names(leg, True, H1H) == ("h1oppthalf_rehearsal_h2h", f"h1oppthalf_rehearsal_{leg}")
        assert SP.cross_name(leg, H1H) == f"h1oppthalf_{leg}"
        rule = SP.family_rule(leg, H1H)
        assert rule == (f"{half.prereg} §6.1: H1 OPP-T half-dose cross leg {leg}: 6 calibrated files x 7 fixed "
                        f"references, 42 cells x 500 mirrored pairs, both sides draw from the registered panel "
                        f"{leg}; ONE look; REPORTED by half_dose_report.py over the three U legs, never a class")
        assert "the class is" not in rule and "h1_rule.py" not in rule


# ---------------------------------------------- COOL: the gate cross (H1 OPP-T's shape) on its own schedule seed
COOL = "cool"
COOL_DIR = "designs/research_state/measurements/cool_2026-12-22"


def test_cools_gate_cross_is_h1s_registration_under_cools_names_on_schedule_seed_2():
    h1, cool = SP.registration(H1), SP.registration(COOL)
    assert dataclasses.asdict(cool) == {
        "name": "cool", "prereg": f"{COOL_DIR}/PREREG.md", "manifest": f"{COOL_DIR}/files.json",
        "schema": "cool_files_v1", "n_rows": 6, "n_refs": 7, "families": ("ctl", "cool"),
        "rehearsal_rows": ("ctl_s7381",), "label": "cool", "rehearsal_label": "cool_rehearsal",
        "prefix": "cool", "report_schema": "cool_leg_v1", "what": "COOL gate cross",
        "rule_file": "cool_rule.py", "section": "§6", "leg_rows": (), "schedule_seed": 2}
    # H1's entry with the names and the schedule seed changed: the same shape, legs, rehearsal row and section
    same = ("n_rows", "n_refs", "rehearsal_rows", "section", "leg_rows")
    assert {k: getattr(cool, k) for k in same} == {k: getattr(h1, k) for k in same}
    assert (h1.schedule_seed, cool.schedule_seed, cool.seed_words) == (1, 2, ", schedule seed 2")
    assert type(cool) is type(h1) is SP.Registration and cool.legs == SP.LEGS and cool.n_cells == 42
    assert [cool.rows_on(leg) for leg in SP.LEGS] == [6] * 4 and cool.rehearsal_family == "cool_rehearsal_h2h"
    assert cool.reader == "the class is cool_rule.py's over the three U legs"
    assert Path(cool.prereg).parent == Path(cool.manifest).parent
    assert (repo_path(cool.prereg).parent / cool.rule_file).is_file() and repo_path(cool.manifest).is_file()


def test_cools_legs_are_played_under_cools_names_and_its_rule_text_names_schedule_seed_2():
    h1, cool = SP.registration(H1), SP.registration(COOL)
    for leg in SP.LEGS:
        assert SP.leg_names(leg, False, COOL) == (f"cool_{leg}_h2h", f"cool_{leg}")
        assert SP.leg_names(leg, True, COOL) == ("cool_rehearsal_h2h", f"cool_rehearsal_{leg}")
        assert SP.cross_name(leg, COOL) == f"cool_{leg}"
        rule = SP.family_rule(leg, COOL)
        assert rule.startswith(f"{COOL_DIR}/PREREG.md §6: COOL gate cross leg {leg}: 6 calibrated files x 7 fixed "
                               f"references, 42 cells x 500 mirrored pairs, schedule seed 2, ")
        assert rule.endswith("; ONE look; the class is cool_rule.py's over the three U legs") and "\n" not in rule
        assert not any(x in rule for x in ("47", "329", "refcal", "REF-CAL", "g1_", "g3", "h1", "H1", "OPP-T", "§5"))
        assert ("decides nothing" in rule) == (leg == "pool") and (f"registered panel {leg}" in rule) == (leg != "pool")
        # H1's rule text with H1's own words and seed replaced is COOL's: the entry changes names and the schedule
        # seed, and nothing else
        assert SP.family_rule(leg, H1).replace(h1.prereg, cool.prereg).replace("H1 OPP-T", "COOL").replace(
            "h1_rule.py", "cool_rule.py").replace("schedule seed 1, ", "schedule seed 2, ") == rule


def test_a_cool_manifest_of_six_rows_validates_and_one_of_another_shape_is_refused(cool_world):
    doc = SP.manifest(COOL)
    assert doc == cool_world.doc and [e["id"] for e in doc["calibrated"]] == list(COOL_ROWS)
    assert [e["family"] for e in doc["calibrated"]] == ["ctl"] * 3 + ["cool"] * 3 and len(doc["references"]) == 7
    assert [e["id"] for e in SP.rehearsal_entries(doc, COOL)] == ["ctl_s7381"]
    assert all(SP.leg_entries(doc, leg, COOL) == doc["calibrated"] for leg in SP.LEGS)
    rows = SP.load(doc["calibrated"], registration_name=COOL)        # each final against its archive record
    assert [f.id for f in rows] == list(COOL_ROWS) and [f.seed for f in rows] == [7381, 7382, 7383] * 2
    for edit, why in (
            (lambda d: d["calibrated"].__delitem__(slice(3, None)), "3 calibrated files and 7 references, not 6 and 7"),
            (lambda d: d["calibrated"][4].update(family="opt"), "family 'opt' is not one of ('ctl', 'cool')"),
            (lambda d: d.update(schema="h1_opp_t_files_v1"), "not {'schema': 'cool_files_v1'}"),
            (lambda d: d["calibrated"][2].update(legs=["forum72"]), "names legs, and the registration plays every row")):
        rewrite(cool_world, edit)
        with pytest.raises(SP.SpecError) as exc:
            SP.manifest(COOL)
        assert why in str(exc.value) and str(cool_world.path) in str(exc.value)
    Path(doc["calibrated"][3]["path"]).unlink()
    with pytest.raises(SP.SpecError, match=r"cool_s7381: .* is GONE \(designs/research_state/measurements/"
                                           r"cool_2026-12-22/PREREG.md names this file"):
        SP.load(doc["calibrated"], registration_name=COOL)


def test_cools_committed_manifest_holds_h1s_three_control_rows_and_g1s_references(monkeypatch):
    """No box file is opened. The control rows are H1 OPP-T's committed ones entry for entry (X76's round-1 archive
    finals), the references G1's seven. Until COOL's files amendment (``make_files.py arm``) adds the three forks
    the manifest holds those three rows alone and is refused on its counts, so no leg can be planned; with the
    forks it is the registered six."""
    monkeypatch.setattr(SP, "sha256_of", lambda _p: pytest.fail("a unit test re-hashed a registered file"))
    doc = json.loads(repo_path(SP.registration(COOL).manifest).read_text())
    h1 = json.loads(repo_path(SP.registration(H1).manifest).read_text())
    ids = [e["id"] for e in doc["calibrated"]]
    assert ids in (list(COOL_ROWS[:3]), list(COOL_ROWS))
    assert doc["calibrated"][:3] == h1["calibrated"][:3] and len(h1["calibrated"]) >= 3
    for e, s in zip(doc["calibrated"][:3], (7381, 7382, 7383)):
        d = f"/x76_swap_dose/finals/r1/rb_x76_swapdose_s{s}"                    # X76's round-1 archive finals
        assert (e["id"], e["family"], e["seed"]) == (f"ctl_s{s}", "ctl", s) and SP._is_sha(e["sha256"])
        assert e["path"].endswith(f"{d}/final_model.zip") and e["finals_json"].endswith(f"{d}/finals.json")
        assert Path(e["path"]).parent == Path(e["finals_json"]).parent and e["step"] >= 480_000_170
    assert doc["references"] == h1["references"] == REAL["references"] and len(doc["references"]) == 7
    assert (doc["schema"], doc["play_pin"], doc["panels"], doc["pairs"]) == (
        "cool_files_v1", SP.PLAY_PIN, list(SP.LEGS[:3]), SP.PAIRS)
    if len(ids) == 3:                                    # the registration's state: the cross tool refuses it
        with pytest.raises(SP.SpecError, match="3 calibrated files and 7 references, not 6 and 7"):
            SP.manifest(COOL)
    else:
        assert SP.manifest(COOL) == doc and all("/gen3ai_archive/cool/finals/rb_cool_s" in e["path"]
                                                for e in doc["calibrated"][3:])


# --------------------------------------------------------------- AVG: three finals, three averages of checkpoints
AVG = "avg3"


def test_avg3s_entry_and_its_committed_manifest():
    """No box file is opened: the manifest is the registered shape, its references are G1's, its finals G1's 460M
    rows, and every average lies outside ``models/``."""
    reg, doc = SP.registration(AVG), SP.manifest(AVG)
    assert type(reg) is SP.Registration and (reg.n_rows, reg.n_refs, reg.families, reg.legs) == (
        6, 7, ("fin", "avg"), SP.LEGS[:3])
    assert [e["id"] for e in doc["calibrated"]] == [f"{a}_s{s}" for a in ("fin", "avg") for s in (7371, 7372, 7373)]
    assert doc["references"] == REAL["references"]
    g1 = {e["id"]: e for e in REAL["calibrated"]}
    for e in doc["calibrated"][:3]:
        assert all(e[k] == g1[f"s460_s{e['seed']}"][k] for k in ("sha256", "path", "finals_json", "step"))
    assert all("/gen3ai_archive/avg_2026-12-22/averages/" in e["path"] for e in doc["calibrated"][3:])
    assert [e["id"] for e in SP.rehearsal_entries(doc, AVG)] == ["fin_s7371"]
    for leg in reg.legs:
        assert SP.leg_names(leg, False, AVG) == (f"avg3_{leg}_h2h", f"avg3_{leg}")
        assert SP.family_rule(leg, AVG) == (
            f"{reg.prereg} §4: AVG cross leg {leg}: 6 calibrated files x 7 fixed references, 42 cells x 500 mirrored "
            f"pairs, both sides draw from the registered panel {leg}; ONE look; the class is avg_rule.py's over the "
            f"three U legs")
    with pytest.raises(SP.SpecError, match="leg 'pool' is not a leg of the registration avg3"):
        SP.family_rule("pool", AVG)


def test_grow1s_five_crosses_are_registered_and_none_can_be_planned_before_its_students_exist():
    """The committed manifests hold the BANKED rows alone, so a plan is refused by the row count: no game of GROW-1's
    crosses can be played before launch_driver.sh arms a manifest with real students in its read worktree."""
    want = {"grow1_a1": (2, 1, 7), "grow1_a": (6, 3, 4), "grow1_a2": (6, 3, 5), "grow1_b1": (2, 1, 8), "grow1_b": (12, 9, 6)}
    for name, (rows, banked, seed) in want.items():
        reg = SP.registration(name)
        assert (reg.n_rows, reg.schedule_seed, reg.legs) == (rows, seed, SP.LEGS[:3]) and type(reg) is SP.Registration
        assert Path(reg.prereg).parent == Path(reg.manifest).parent
        doc = json.loads(repo_path(reg.manifest).read_text())
        if len(doc["calibrated"]) == rows:                    # armed: committed with the leg's record, after its students
            assert len(SP.manifest(name)["calibrated"]) == rows
            continue
        assert len(doc["calibrated"]) == banked and not [e for e in doc["calibrated"] if e["family"] == reg.families[-1]]
        with pytest.raises(SP.SpecError, match=f"{banked} calibrated files and 7 references, not {rows} and 7"):
            SP.manifest(name)


# ------------------------------------------------------------------------- the schedule seed of a registration
#: every registration's schedule seed. A registration that had played a game when the field was added is at 0 and
#: stays there: its rows on record carry that seed, and another would refuse them
#: (G1, G3, AVG; H2 is calibrated on G1's cells, its PREREG §6). H1's gate cross is on 1 (its Amendment 2): its
#: control files are G3's, played there on 0. Its REPORTED half-dose leg stays on 0: no file of it has met a reference.
#: COOL's gate cross is on 2: its control files are the same three, played on 0 (G3) and registered on 1 (H1).
#: GROW-1's five are on 4 to 8: its teachers met these references on 0 (G1), and 3 is a draft's
SCHEDULE_SEEDS = {"avg3": 0, "cool": 2, "g1": 0, "g3_sixes": 0, "h1_opp_t": 1, "h1_opp_t_half": 0, "h2_xcal": 0,
                  "grow1_a1": 7, "grow1_a": 4, "grow1_a2": 5, "grow1_b1": 8, "grow1_b": 6, "samp_tune": 10, "samp_tune_s2": 11}


def test_every_registration_names_its_schedule_seed_and_one_at_0_says_nothing_of_it():
    assert {k: r.schedule_seed for k, r in SP.REGISTRATIONS.items()} == SCHEDULE_SEEDS
    assert dataclasses.fields(SP.Registration)[-1].name == "schedule_seed"
    assert dataclasses.fields(SP.Registration)[-1].default == 0 == X73.SCHEDULE_SEED
    for name, seed in SCHEDULE_SEEDS.items():
        reg = SP.registration(name)
        for leg in reg.legs:
            rule = SP.family_rule(leg, name)
            if seed == 0:                               # the text every banked family was registered with
                assert reg.seed_words == "" and "seed" not in rule
            else:
                assert reg.seed_words == f", schedule seed {seed}"
                assert f" cells x 500 mirrored pairs, schedule seed {seed}, " in rule and rule.count("seed") == 1


def test_a_registration_on_another_seed_names_it_in_its_rule_and_a_seed_that_is_no_seed_is_refused():
    g3 = SP.registration("g3_sixes")
    seeded = dataclasses.replace(g3, schedule_seed=7)
    assert (g3.schedule_seed, seeded.schedule_seed, seeded.seed_words) == (0, 7, ", schedule seed 7")
    assert dataclasses.replace(seeded, schedule_seed=0) == g3
    for bad in (-1, 1.0, "1", None, True):
        with pytest.raises(SP.SpecError, match="registration g3_sixes: schedule_seed .* is not a non-negative integer"):
            dataclasses.replace(g3, schedule_seed=bad)  # type: ignore[arg-type]


def test_the_rule_text_of_a_seeded_registration_differs_from_the_seed_0_text_only_in_the_seed(g3_world, monkeypatch):
    plain = {leg: SP.family_rule(leg, "g3_sixes") for leg in SP.LEGS}
    monkeypatch.setitem(SP.REGISTRATIONS, "g3_sixes",
                        dataclasses.replace(SP.REGISTRATIONS["g3_sixes"], schedule_seed=7))
    for leg in SP.LEGS:
        rule = SP.family_rule(leg, "g3_sixes")
        assert rule != plain[leg] and rule.replace(", schedule seed 7", "") == plain[leg]
        assert "42 cells x 500 mirrored pairs, schedule seed 7, " in rule
    assert SP.manifest("g3_sixes") == g3_world.doc         # the manifest carries no seed: the registry does
