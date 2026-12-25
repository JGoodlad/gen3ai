"""The drift scan's SOURCE CENSUS: what it reads off the Showdown source, what it would have caught, and its teeth.

* the census of the PINNED tree against the committed baseline (Showdown master, the commit the baseline names) lists
  exactly the changes the reader had to be taught on 2026-12-25: the called-move ``[from]`` template (how Mirror Move
  and Assist came to be refused) and the Knock Off hint, and names the Encore handler whose rule changed with no
  new line;
* every keyword the pinned source can print is one the reader knows, a made-up one is not;
* every gen 3 move caller reads in BOTH tag forms (``[from] <Name>`` and ``[from] move: <Name>``) — Mirror Move and
  Assist were refused in the second before the fix;
* a doctored census differs from the baseline in exactly what was doctored.
"""
import copy

import pytest

from main.live import source_census as C
from utils.paths import repo_path

pytestmark = pytest.mark.integration

PINNED = repo_path("deps", "pokemon-showdown")
#: The gen 3 entries that make a Pokemon use another move (`useMove(`): the `|move|…|[from] <Caller>` class.
CALLERS = ["assist", "magiccoat", "metronome", "mirrormove", "naturepower", "pursuit", "sleeptalk", "snatch"]


@pytest.fixture(scope="module")
def pinned():
    return C.census(PINNED)


def test_the_tag_reader_keeps_a_computed_from_and_folds_a_named_one():
    assert C._tag("'[from] ability: Levitate'") == "[from] ability:*"
    assert C._tag("'[from] psn'") == "[from] psn"
    assert C._tag("`[of] ${source}`") == "[of]*"
    assert C._tag("'[silent]'") == "[silent]"
    assert C._tag("`[from] ${sourceEffect.fullname}`") == "[from] ${sourceEffect.fullname}"
    assert C._tag("`[from] item: ${item.name}`") == "[from] item:*"
    assert C._tag("pokemon") is None and C._tag("'Substitute'") is None


def test_a_comment_cannot_open_a_string():
    src = "attrs += `|[from] ${x}`; // which isn't true for Pursuit\nconst y = 'a';"
    code = C._code(src)
    assert "isn't" not in code and len(code) == len(src) and code.count("\n") == 1
    assert C._strings(code) == ["|[from] ${x}", "a"]


def test_the_pinned_census_holds_the_protocol(pinned):
    for kw in ("move", "switch", "drag", "-damage", "-heal", "-status", "-start", "-end", "-activate", "-hint", "faint",
               "turn", "win", "tie", "cant", "-enditem", "-item", "-weather", "-sidestart"):
        assert kw in pinned["keywords"], kw
    assert sorted(pinned["callers"]) == CALLERS
    assert "inactive" in pinned["room_keywords"] and "-message" in pinned["room_keywords"]
    assert "move [still]" in pinned["tags"] and "-heal [from] drain" in pinned["tags"]
    assert len(pinned["code"]) > 7000


def test_the_census_names_what_changed_between_the_pin_and_the_baseline(pinned):
    base = C.load_baseline()
    assert base["schema"] == C.SCHEMA and len(base["commit"]) == 40
    d = C.diff(pinned, base["census"])      # from the pin TO the baseline's master
    # the called-move tag: gen3's `useMoveInner` template is what changed (Mirror Move and Assist refused)
    assert "(text) [from] ${this.dex.conditions.get(sourceEffect).name}" in d["tags"]["removed"]
    assert any("sourceEffect.fullname}" in t and "pursuit" in t for t in d["tags"]["added"]), d["tags"]["added"]
    # the Knock Off rule: a new hint text
    assert any("Knock Off makes a Pok" in t for t in d["texts"]["added"]), d["texts"]["added"]
    # a rule that changed with NO new line: Encore lost a turn (gen 4's layer gained its own onStart)
    assert "data/mods/gen4/moves.ts::encore.condition.onStart" in d["code"]["added"]
    # no message KIND was added or removed, and the callers are the same eight
    assert "keywords" not in d and "callers" not in d


def test_a_doctored_census_differs_in_exactly_what_was_doctored():
    base = C.load_baseline()["census"]
    assert C.diff(base, base) == {}
    new = copy.deepcopy(base)
    new["keywords"]["-brandnew"] = 1
    new["tags"]["move [from] ${somethingElse}"] = 1
    del new["texts"][next(iter(new["texts"]))]
    key = next(iter(new["code"]))
    new["code"][key] = "0" * 16
    new["keywords"]["move"] += 5                      # a second call site of a known line is NOT a difference
    d = C.diff(base, new)
    assert d["keywords"] == {"added": ["-brandnew"], "removed": [], "changed": []}
    assert d["tags"]["added"] == ["move [from] ${somethingElse}"]
    assert len(d["texts"]["removed"]) == 1 and d["code"]["changed"] == [key]
    assert sorted(d) == ["code", "keywords", "tags", "texts"]


def test_the_reader_knows_every_keyword_the_pinned_source_prints_and_not_a_made_up_one(pinned):
    kws = sorted(set(pinned["keywords"]) | set(pinned["room_keywords"]))
    assert C.unknown_keywords(kws + ["zzznotakeyword"]) == ["zzznotakeyword"]
    assert set(C.NOT_GEN3_KEYWORDS) <= set(pinned["keywords"]), "a declared exemption the source no longer prints"


def test_every_caller_reads_in_both_tag_forms():
    lines = C.caller_lines(CALLERS)
    assert len(lines) == 2 * len(CALLERS) and "mirrormove [from] move: Mirror Move" in lines
    assert C.refused_callers(CALLERS) == {}


def test_the_check_passes_on_the_baselines_own_tree_shape(pinned, capsys):
    """`check` against a baseline made of the tree itself is clean (the committed baseline is master's, and the pin
    differs from it by design — the test above)."""
    import json

    def run(tmp_census):
        import tempfile
        with tempfile.NamedTemporaryFile("w", suffix=".json", delete=False) as fh:
            json.dump({"schema": C.SCHEMA, "commit": "0" * 40, "census": tmp_census}, fh)
        rc, report = C.check(str(PINNED), baseline=fh.name)
        return rc, report

    rc, report = run(pinned)
    assert rc == 0 and report["diff"] == {} and report["unknown_keywords"] == [] and report["refused_callers"] == {}
    doctored = copy.deepcopy(pinned)
    del doctored["keywords"]["-hint"]
    rc, report = run(doctored)
    assert rc == 1 and report["diff"]["keywords"]["added"] == ["-hint"]
    assert "✗ keywords" in capsys.readouterr().out
