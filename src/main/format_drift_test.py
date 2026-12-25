"""The format-spec DRIFT check: the committed master snapshot matches the spec, the pinned engine differs by
exactly the declared gaps, and every PLANTED master difference (a new / removed ban, clause, Uber, clause-list
entry, or a changed board-state clause body) FAILS loudly; a clause body passes only as the pinned engine's or
as its REVIEWED sha256, and a reviewed entry the tree no longer needs fails as stale. Offline and deterministic."""
from __future__ import annotations

import shutil
from pathlib import Path

import pytest

from agents.gen3_data import format_spec as fs
from main import format_drift as fd


def test_the_committed_master_snapshot_matches_the_spec():
    assert fd.snapshot_commit() == fs.MASTER_SNAPSHOT_COMMIT
    assert fd.compare(fd.read_facts(fd.SNAPSHOT_DIR)) == []
    assert fd.check(fd.SNAPSHOT_DIR) == 0


def test_the_pinned_engine_differs_by_exactly_the_declared_gaps():
    diffs = fd.compare(fd.read_facts(fd.PINNED_ROOT))
    assert {(d.key, d.item) for d in diffs} == set(fs.PINNED_DIFFERENCES)
    assert ("standard", "Version Camouflage Clause Mod") in fs.PINNED_DIFFERENCES
    assert all(d.kind == "removed" for d in diffs)
    assert fd.pinned_gaps(diffs) == ([], [])
    assert fd.check(fd.PINNED_ROOT, pinned=True) == 0


@pytest.fixture
def tree(tmp_path: Path) -> Path:
    dst = tmp_path / "master"
    shutil.copytree(fd.SNAPSHOT_DIR, dst)
    return dst


def _edit(root: Path, rel: str, old: str, new: str) -> None:
    p = root / rel
    text = p.read_text()
    assert old in text, (rel, old)
    p.write_text(text.replace(old, new, 1))


PLANTS = [
    # a NEW ban on master's gen3ou banlist
    ("new ban", fd.FORMATS_TS, "'Quick Claw', ", "'Quick Claw', 'King\\'s Rock', ",
     ("format_banlist", "new", "King's Rock")),
    # a ban LIFTED on master
    ("removed ban", fd.FORMATS_TS, ", 'Swagger'", "", ("format_banlist", "removed", "Swagger")),
    # a NEW clause on the format
    ("new clause", fd.FORMATS_TS, "'Speed Pass Clause'", "'Speed Pass Clause', 'Sleep Moves Clause'",
     ("format_ruleset", "new", "Sleep Moves Clause")),
    # a clause dropped from gen 3's Standard
    ("standard", fd.GEN3_RULESETS, "'Sleep Clause Mod', 'Switch", "'Switch",
     ("standard", "removed", "Sleep Clause Mod")),
    # the master-only Standard rule is dropped again
    ("camouflage", fd.GEN3_RULESETS, "'Evasion Moves Clause', 'Version Camouflage Clause Mod',\n\t\t],\n\t},\n\tstandarddraft",
     "'Evasion Moves Clause',\n\t\t],\n\t},\n\tstandarddraft", ("standard", "removed", "Version Camouflage Clause Mod")),
    # Standard AG gains a rule
    ("standard ag", fd.GEN4_RULESETS, "'Endless Battle Clause',\n\t\t],", "'Endless Battle Clause', 'Team Preview',\n\t\t],",
     ("standard_ag", "new", "Team Preview")),
    # a species enters Uber
    ("uber", fd.GEN3_FORMATS_DATA, "salamence: {\n\t\ttier: \"OU\"", "salamence: {\n\t\ttier: \"Uber\"",
     ("ubers", "new", "salamence")),
    # the Evasion Items Clause list changes
    ("evasion items", fd.BASE_RULESETS, "banlist: ['Bright Powder', 'Lax Incense']",
     "banlist: ['Bright Powder', 'Lax Incense', 'Zoom Lens']", ("evasionitemsclause.banlist", "new", "Zoom Lens")),
    # One Boost Passer loses an effect
    ("obp", fd.BASE_RULESETS, "'recycle', ", "", ("oneboostpasserclause.boostingEffects", "removed", "recycle")),
    # Accuracy Trap gains a trapper
    ("trap", fd.BASE_RULESETS, "'spiderweb', ", "'spiderweb', 'ingrain', ",
     ("accuracytrapclause.trapping", "new", "ingrain")),
    # Sleep Clause Mod's mechanics change (counts a Rest sleeper): a TEXT drift
    ("sleep body", fd.BASE_RULESETS, "if (!pokemon.statusState.source?.isAlly(pokemon)) {", "if (true) {",
     ("sleepclausemod", "text", "")),
]


@pytest.mark.parametrize("name,rel,old,new,want", PLANTS, ids=[p[0] for p in PLANTS])
def test_a_planted_master_difference_fails(tree, name, rel, old, new, want):
    _edit(tree, rel, old, new)
    diffs = fd.compare(fd.read_facts(tree))
    assert [(d.key, d.kind, d.item) for d in diffs] == [want]
    assert fd.check(tree) == 1


def test_an_unparseable_tree_fails(tree):
    _edit(tree, fd.FORMATS_TS, 'name: "[Gen 3] OU"', 'name: "[Gen 3] OU (old)"')
    with pytest.raises(fd.FormatParseError):
        fd.read_facts(tree)
    assert fd.check(tree) == 1


def test_a_closed_pin_gap_must_be_deleted(tree):
    """The pinned check fails when a declared gap no longer shows (a pin bump that adds Quick Claw)."""
    pinned_like = tree
    _edit(pinned_like, fd.FORMATS_TS, "'Quick Claw', ", "")
    _edit(pinned_like, fd.BASE_RULESETS, "'recycle', ", "")
    _edit(pinned_like, fd.GEN3_RULESETS, ", 'Version Camouflage Clause Mod',\n\t\t],\n\t},\n\tstandarddraft",
          ",\n\t\t],\n\t},\n\tstandarddraft")
    assert fd.check(pinned_like, pinned=True) == 0                   # == the pin: exactly the declared gaps
    _edit(pinned_like, fd.FORMATS_TS, "'Soundproof', ", "'Soundproof', 'Quick Claw', ")
    assert fd.check(pinned_like, pinned=True) == 1                   # Quick Claw's gap closed → stale entry


# ------------------------------------------------------------------ the reviewed-text mechanism
def _snapshot_and_pin_text():
    return fd.read_facts(fd.SNAPSHOT_DIR), fd.read_facts(fd.PINNED_ROOT).clause_text


def test_a_clause_body_equal_to_the_pins_passes_without_a_review(monkeypatch):
    facts, _ = _snapshot_and_pin_text()
    monkeypatch.setattr(fs, "REVIEWED_CLAUSE_BODIES", {})
    assert fd.compare(facts, pinned_text=dict(facts.clause_text)) == []


def test_a_reviewed_clause_body_passes_and_fails_without_its_entry(monkeypatch):
    """Master's three bodies differ from the pin's as text and pass ONLY through their reviewed sha256."""
    facts, pin = _snapshot_and_pin_text()
    assert set(fs.REVIEWED_CLAUSE_BODIES) == set(fd.TEXT_CLAUSES)
    for key in fd.TEXT_CLAUSES:
        assert facts.clause_text[key] != pin[key]
        assert fd.clause_sha256(facts.clause_text[key]) == fs.REVIEWED_CLAUSE_BODIES[key].sha256
    assert fd.compare(facts, pinned_text=pin) == []
    for key in fd.TEXT_CLAUSES:
        monkeypatch.setattr(fs, "REVIEWED_CLAUSE_BODIES",
                            {k: v for k, v in fs.REVIEWED_CLAUSE_BODIES.items() if k != key})
        assert [(d.key, d.kind) for d in fd.compare(facts, pinned_text=pin)] == [(key, "text")]
        monkeypatch.undo()


def test_a_body_that_is_neither_the_pins_nor_the_reviewed_one_fails(tree, monkeypatch):
    """A reviewed entry whose sha256 no longer matches a body that still differs from the pin is the ordinary
    failure (the planted `sleep body` case is the same thing seen from the tree's side)."""
    import dataclasses
    facts, pin = _snapshot_and_pin_text()
    wrong = dataclasses.replace(fs.REVIEWED_CLAUSE_BODIES["ohkoclause"], sha256="0" * 64)
    monkeypatch.setattr(fs, "REVIEWED_CLAUSE_BODIES", {**fs.REVIEWED_CLAUSE_BODIES, "ohkoclause": wrong})
    assert [(d.key, d.kind) for d in fd.compare(facts, pinned_text=pin)] == [("ohkoclause", "text")]
    assert fd.stale_reviews(facts, pin) == []
    assert fd.check(tree) == 1


def test_a_stale_reviewed_entry_fails(tree, capsys):
    """Master's clause equals the pinned engine's again (a pin bump caught up): no text diff, but the reviewed
    entry must be deleted — `check` fails until it is. The pinned tree itself is never asked."""
    assert fd.stale_reviews(fd.read_facts(tree)) == [] and fd.check(tree) == 0
    base = (fd.PINNED_ROOT / fd.BASE_RULESETS).read_text(encoding="utf-8")
    pinned_block = fd.top_block(base, "freezeclausemod")
    assert pinned_block is not None
    _edit(tree, fd.BASE_RULESETS, fd.top_block((tree / fd.BASE_RULESETS).read_text(), "freezeclausemod"), pinned_block)
    facts = fd.read_facts(tree)
    assert fd.compare(facts) == []
    assert fd.stale_reviews(facts) == ["freezeclausemod"]
    capsys.readouterr()
    assert fd.check(tree) == 1
    out = capsys.readouterr().out
    assert "freezeclausemod" in out and "STALE" in out and "REVIEWED_CLAUSE_BODIES" in out
    assert fd.check(fd.PINNED_ROOT, pinned=True) == 0


def test_ladder_drift_scan_runs_the_format_check():
    import inspect

    from main import ladder_drift_scan
    assert "format_drift" in inspect.getsource(ladder_drift_scan._run)
