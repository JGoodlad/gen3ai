"""``smogon32_v1`` is Smogon's current 32 sample teams, verbatim from ``data/teams/sample`` in the thread's order, but for
the one paste the thread replaced; it is in the pool on purpose, and hits no HELD-OUT panel."""
import hashlib
import json

import pytest

from main import heldout_panels as HP
from utils import team_corpora as TC
from utils.paths import repo_path
from utils.team_corpora import build_smogon32 as B


@pytest.fixture(scope="module")
def corpus():
    return TC.load_corpus(B.NAME)


def test_the_corpus_is_the_threads_32_in_order_and_31_are_our_files_verbatim(corpus):
    assert corpus.tier == "ALL" and corpus.ids == B.TEAMS and len(corpus) == len(set(corpus.ids)) == 32
    first32 = [t["id"] for t in json.loads(repo_path("data", "teams", "sample", "teams.json").read_text())[:32]]
    assert [B.MOVED.get(i, (i, ""))[0] for i in corpus.ids] == first32
    differ = []
    for tid, text in zip(corpus.ids, corpus.texts):
        have = B.MOVED.get(tid, (tid, ""))[0]
        ours = repo_path("data", "teams", "sample", f"{have}.txt").read_text().strip()
        if text != ours:
            differ.append(tid)
            gone = [ln.strip() for ln in ours.splitlines() if ln not in text.splitlines()]
            assert gone == [B.MOVED[tid][1]] and len(ours.splitlines()) - len(text.splitlines()) == 1
    assert differ == list(B.MOVED) == ["04e417ef9822abe9"]


def test_the_moved_team_is_the_live_paste(corpus):
    """sha256 of https://pokepast.es/04e417ef9822abe9 as downloaded 2026-12-31, line ends and trailing blanks stripped."""
    text = dict(zip(corpus.ids, corpus.texts))["04e417ef9822abe9"]
    text = "\n".join(ln.rstrip() for ln in text.splitlines())
    assert hashlib.sha256(text.encode()).hexdigest() == "db1075042aa9a8c1c81dea7908b63d2b68965524ce22437cc0c327c7cfe4e080"


def test_the_moved_team_packs_another_dugtrio_and_the_same_hidden_power():
    """Why the live text is used and ours is not: the Hidden-Power IV fix gives another spread (Speed 31, not 30)."""
    from utils.gen3_utils import fix_gen3_hp_ivs
    from utils.team_packing import Teambuilder

    def packed(text):
        return Teambuilder.join_team(fix_gen3_hp_ivs(Teambuilder.parse_showdown_team(text))).split("]")

    by = {r["id"]: r for r in B.rows()}
    live = packed(by["04e417ef9822abe9"]["text"])
    ours = packed(repo_path("data", "teams", "sample", "0972146213a667c9.txt").read_text().strip())
    diff = [(a, b) for a, b in zip(live, ours) if a != b]
    assert len(live) == len(ours) == 6 and len(diff) == 1
    a, b = diff[0]
    assert a.startswith("Dugtrio|") and "hiddenpowerbug" in a and "hiddenpowerbug" in b
    assert a.endswith("|M|,30,30,,30,|||") and b.endswith("|M|,,,,30,30|||")


def test_no_team_is_a_copy_or_near_neighbour_of_a_held_out_panel(corpus):
    """The ``--team-mix`` startup guard's own rule; the in-pool home72 is NOT held out and holds every team."""
    assert HP.contamination(list(zip(corpus.ids, corpus.texts))) == []
    assert "home72" not in HP.panel_names(held_out_only=True)


def test_a_sample_file_that_moved_is_refused(monkeypatch):
    monkeypatch.setattr(B, "MOVED", {"04e417ef9822abe9": ("0972146213a667c9", "IVs: 29 SpD / 30 Spe")})
    with pytest.raises(B.SampleError, match="0 line"):
        B.rows()


@pytest.mark.slow  # Node (the pinned validator) + the engine's coverage oracle
@pytest.mark.integration
def test_the_committed_corpus_reproduces():
    assert B.main(["--check"]) == 0
