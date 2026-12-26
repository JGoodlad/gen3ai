"""``replay_view``'s reading of a log before any simulator is asked: which lines are the battle's, whose replay it
is, and where one server message ends and the next begins."""
from __future__ import annotations

import pytest

from main.luck import replay_view as RV
from main.luck.game import GameError


def test_the_markers_and_the_escaped_slash_are_undone(tmp_path):
    path = tmp_path / "replay.log"
    path.write_text("#removed join\n|switch|p1a: A|A, M|271\\/271\n\n#removed chat\n|turn|1\n")
    assert RV.read_log(str(path)) == ["|switch|p1a: A|A, M|271/271", "|turn|1"]


def test_the_viewer_is_the_seat_whose_hp_is_exact():
    ours = "|switch|p2a: A|A, M|271/271"
    theirs = "|switch|p1a: B|B, F|100/100"
    assert RV.viewer_side([theirs, ours]) == "p2"
    assert RV.viewer_side(["|switch|p1a: A|A|311/311", "|drag|p2a: B|B|64/100 par"]) == "p1"
    with pytest.raises(GameError, match="neither side's"):
        RV.viewer_side([theirs, "|switch|p2a: C|C|100/100"])
    with pytest.raises(GameError, match="both sides'"):
        RV.viewer_side([ours, "|switch|p1a: C|C|311/311"])


def test_a_write_starts_at_each_clock_line_after_the_start():
    lines = ["|player|p1|a", "|", "|t:|1", "|start", "|switch|p1a: A|A|271/271", "|turn|1",
             "|", "|t:|2", "|move|p1a: A|Tackle|p2a: B", "|", "|upkeep", "|turn|2",
             "|", "|t:|3", "|move|p1a: A|Tackle|p2a: B", "|win|a"]
    w = RV.writes(lines)
    assert [len(x) for x in w] == [6, 6, 4]
    assert w[1][0] == "|" and w[1][1] == "|t:|2", "the write begins with its own clock pair"
    assert w[1][3] == "|" and w[1][4] == "|upkeep", "a bare separator inside a turn does not split it"
    assert [ln for x in w for ln in x] == lines, "nothing is dropped or reordered"
    with pytest.raises(GameError, match="no .start line"):
        RV.writes(["|turn|1"])


def test_the_servers_answer_to_a_refused_choice_is_a_write_of_its_own():
    lines = ["|start", "|turn|1", "|", "|t:|2", "|move|p2a: B|Pursuit|p1a: A", "|turn|2",
             RV.REFUSED[0] + " Can't switch: The active Pokémon is trapped", "|", "|t:|3", "|turn|3"]
    w = RV.writes(lines)
    assert [len(x) for x in w] == [2, 4, 1, 3] and w[2][0].startswith("|error|")
