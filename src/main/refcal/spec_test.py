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


@pytest.fixture()
def g3_world(tmp_path, monkeypatch):
    """G3 SIXES' registered shape on stand-in files: 6 rows x 7 columns."""
    return make_world(tmp_path, monkeypatch, registration="g3_sixes", doc=g3_doc())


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
def test_the_two_registrations_and_an_unknown_one():
    assert sorted(SP.REGISTRATIONS) == ["g1", "g3_sixes"] and SP.DEFAULT_REGISTRATION == "g1"
    g1, g3 = SP.registration("g1"), SP.registration("g3_sixes")
    assert SP.registration() is g1 and all(r.name == k for k, r in SP.REGISTRATIONS.items())
    assert dataclasses.asdict(g1) == {
        "name": "g1", "prereg": "designs/research_state/measurements/g1_refcal_2026-12-19/PREREG.md",
        "manifest": "designs/research_state/measurements/g1_refcal_2026-12-19/files.json",
        "schema": "g1_refcal_files_v1", "n_rows": 47, "n_refs": 7, "families": ("c0", "swap", "b1"),
        "rehearsal_rows": ("b200_s5101", "c0_s3501", "s300_s7321"), "label": "g1_refcal",
        "rehearsal_label": "refcal_rehearsal", "prefix": "refcal", "report_schema": "g1_refcal_leg_v1",
        "what": "REF-CAL", "rule_file": "refcal_rule.py", "section": "§5"}
    assert (g1.prereg, g1.manifest, g1.schema, g1.label, g1.n_rows, g1.n_refs, g1.families, g1.rehearsal_rows,
            g1.rehearsal_family) == (SP.PREREG, SP.MANIFEST, SP.SCHEMA, SP.LABEL, SP.N_CALIBRATED, SP.N_REFERENCES,
                                     SP.FAMILIES, SP.REHEARSAL_ROWS, SP.REHEARSAL_FAMILY)
    assert dataclasses.asdict(g3) == {
        "name": "g3_sixes", "prereg": "designs/research_state/measurements/g3_sixes_2026-12-20/PREREG.md",
        "manifest": "designs/research_state/measurements/g3_sixes_2026-12-20/files.json",
        "schema": "g3_sixes_files_v1", "n_rows": 6, "n_refs": 7, "families": ("ctl", "six"),
        "rehearsal_rows": ("ctl_s7381",), "label": "g3_sixes", "rehearsal_label": "g3sixes_rehearsal",
        "prefix": "g3sixes", "report_schema": "g3_sixes_leg_v1", "what": "G3 SIXES gate cross",
        "rule_file": "g3_rule.py", "section": "§6"}
    assert (g1.n_cells, g3.n_cells, g3.rehearsal_family) == (329, 42, "g3sixes_rehearsal_h2h")
    assert Path(g3.prereg).parent == Path(g3.manifest).parent
    for bad in ("g2", "G1", "", None):
        with pytest.raises(SP.SpecError, match="is not one of \\['g1', 'g3_sixes'\\]"):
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
    names = [n for reg in SP.REGISTRATIONS for leg in SP.LEGS for reh in (False, True)
             for n in SP.leg_names(leg, reh, reg)]
    assert len(set(names)) == 2 * (4 + 4 + 4 + 1)                    # no name of one registration is the other's
    with pytest.raises(SP.SpecError, match="leg 'home72' is not one of"):
        SP.cross_name("home72", "g3_sixes")
    with pytest.raises(SP.SpecError, match="registration 'g3'"):
        SP.family_rule("forum72", "g3")
