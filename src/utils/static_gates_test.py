"""The static-gate count in the prose, and every gate's row in the tables, equal the declared inventory.

The inventory is ``utils.static_gates.static_gate_files()`` (every ``*_test.py`` declaring
``pytest.mark.static``). Before this test the counts disagreed three ways (``docs/RUNNING.md``, ``CONTRIBUTING.md``, ``README.md`` and
the root ``CLAUDE.md`` each carried a different one) and
``tier_budget_guard_test._STATIC_GATES`` omitted two gates. The detailed count sentence and gate table moved
from ``CONTRIBUTING.md`` to ``docs/DEVELOPING.md`` on 2026-10-09 (``CONTRIBUTING.md`` is now the short human
page and states no count).
"""
from __future__ import annotations

import re

import pytest

from utils.paths import repo_path
from utils.static_gates import NUMBER_WORDS, declares_static, number_word, static_gate_files, stray_static_marks

# Deliberately NOT `pytest.mark.static`: it reads six small text files, and a static-tier mark would make it
# a member of the inventory it counts.


def _text(*parts: str) -> str:
    return repo_path(*parts).read_text()


def test_the_inventory_is_not_trivially_empty():
    assert len(static_gate_files()) >= 17


def test_the_scanner_has_teeth(tmp_path):
    """A file whose ``pytestmark`` holds the marker is a gate; one that merely MENTIONS it is not."""
    yes = tmp_path / "a_gate_test.py"
    yes.write_text("import pytest\npytestmark = pytest.mark.static\n")
    also = tmp_path / "b_gate_test.py"
    also.write_text("import pytest\npytestmark = [pytest.mark.slow, pytest.mark.static]\n")
    no = tmp_path / "c_test.py"
    no.write_text("import pytest\n# pytest.mark.static is a tier\nX = 'pytest.mark.static'\n")
    assert declares_static(yes) and declares_static(also) and not declares_static(no)


def test_the_no_parse_shortcut_keeps_the_parses_answer_on_constructed_files(tmp_path):
    """`declares_static` skips the parse for a file that spells no ``pytestmark`` or no ``static``. A declaration
    written with odd spacing (which only the parse can read) is still found, and the two skipped shapes are files
    the parse answers False for. Fails if the shortcut is tightened into a heuristic on the marker's spelling."""
    from utils import static_gates as G

    odd = tmp_path / "odd_gate_test.py"
    odd.write_text("import pytest\npytestmark = [pytest . mark\n              . static]\n")
    assert declares_static(odd) and G._declares_static_by_parse(odd.read_text())
    for text in ("import pytest\npytestmark = pytest.mark.slow\n",            # no `static` at all: not parsed
                 "import pytest\nX = pytest.mark.static\n"):                  # no `pytestmark` at all: not parsed
        p = tmp_path / "n_test.py"
        p.write_text(text)
        assert not declares_static(p) and not G._declares_static_by_parse(text)


@pytest.mark.slow          # parses every test file in the tree (~2 s of CPU): the cost the shortcut removed
def test_the_no_parse_shortcut_answers_exactly_what_the_parse_answers_over_the_whole_tree():
    from utils import static_gates as G
    from utils.paths import src_path

    files = sorted(src_path().rglob("*_test.py"))
    differ = [str(p) for p in files if declares_static(p) != G._declares_static_by_parse(p.read_text())]
    assert len(files) > 500 and not differ, differ


def test_tier_budget_guard_declares_exactly_the_inventory():
    """``tier_budget_guard_test._STATIC_GATES`` (declared by hand) names every static gate — and only them."""
    from tier_budget_guard_test import _STATIC_GATES

    assert sorted(_STATIC_GATES) == static_gate_files()


def _counted(doc: str, pattern: str) -> int:
    m = re.search(pattern, doc)
    assert m, f"the count sentence {pattern!r} is gone"
    return NUMBER_WORDS[m.group(1)]


def test_every_prose_count_equals_the_inventory():
    n = len(static_gate_files())
    word = number_word(n)
    # The root CLAUDE.md keeps only the count + a pointer (lean rewrite, 2026-10-09); the table is DEVELOPING.md's.
    assert _counted(_text("CLAUDE.md"), r"\*\*(\w[\w-]*) static gates\*\* run in every tier") == n, word
    assert _counted(_text("docs", "DEVELOPING.md"), r"\*\*(\w[\w-]*) static gates run inside the suite") == n, word
    assert _counted(_text("docs", "RUNNING.md"), r"(\w[\w-]*) static gates run inside the suite") == n, word


def test_every_gate_has_a_row_in_the_table():
    """``docs/DEVELOPING.md``'s table (the ONE table; the root ``CLAUDE.md`` points at it) opens a row per gate."""
    for doc in (("docs", "DEVELOPING.md"),):
        text = _text(*doc)
        rows = set(re.findall(r"^\| `(src/[\w/]+_test\.py)` \|", text, flags=re.M))
        missing = [g for g in static_gate_files() if g not in rows]
        assert not missing, f"{doc}'s static-gate table has no row for {missing}"


def test_readme_and_contributing_name_no_stale_count():
    """``README.md`` and ``CONTRIBUTING.md`` state no static-gate number at all (a hand count is what drifted)."""
    words = "|".join(w.lower() for w in NUMBER_WORDS) + "|one|two|three|four|five|six|seven|eight|nine|\\d+"
    for doc in ("README.md", "CONTRIBUTING.md"):
        assert not re.search(rf"\b(?:{words})\s+(?:always-on\s+)?static gates", _text(doc), flags=re.I), doc


def test_no_static_mark_outside_a_module_pytestmark(tmp_path, monkeypatch):
    """`pytest $(python -m utils.static_gates --paths)` runs exactly what `-m static` selects only while
    every static mark is a FILE's (module-level `pytestmark`); a decorator elsewhere would be run by one and
    not the other. The scan has teeth: a planted decorated test is found, a module mark is not."""
    assert stray_static_marks() == []
    import utils.static_gates as SG

    (tmp_path / "a_test.py").write_text("import pytest\npytestmark = [pytest.mark.static]\n")
    (tmp_path / "b_test.py").write_text("import pytest\n\n\n@pytest.mark.static\ndef test_x():\n    pass\n")
    monkeypatch.setattr(SG, "src_path", lambda: tmp_path)
    assert SG.stray_static_marks() == ["src/b_test.py:4"]
