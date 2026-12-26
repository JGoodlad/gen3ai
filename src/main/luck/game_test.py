"""A game cut into steps (:mod:`main.luck.game`), on hand-written one-side streams."""
from __future__ import annotations

import json

import pytest

from main.luck import game as G
from main.value_search import info_set as IS

MOVE = '|request|{"active":[{"moves":[]}],"side":{"pokemon":[]}}'
FORCE = '|request|{"forceSwitch":[true],"side":{"pokemon":[]}}'
WAIT = '|request|{"wait":true,"side":{"pokemon":[]}}'


def _info(segs, cmds, side="p1"):
    lines = [ln for s in segs for ln in s]
    return IS.InfoSet(format_id="gen3ou", names=("Us", "Them"), side=side, team="", lines=tuple(lines),
                      cmds=tuple(cmds))


def test_a_request_asks_for_a_choice_unless_it_says_wait():
    assert G.is_decision(MOVE) and G.is_decision(FORCE) and not G.is_decision(WAIT) and not G.is_decision("|request|")


def test_a_step_runs_from_a_decision_to_the_next_and_takes_the_opponent_only_updates_with_it():
    segs = [["|start", "|turn|1", MOVE],                       # decision 0
            ["|move|p1a: A|X|p2a: B", "|faint|p2a: B", WAIT],  # the opponent must replace
            ["|switch|p2a: C|C|100/100", "|turn|2", MOVE],     # decision 1
            ["|move|p1a: A|X|p2a: C", "|win|Us"]]              # the end
    steps = G.build_steps(_info(segs, ["move x", "move x"]))
    assert [(s.k, s.turn, s.seg, s.writes, s.ends) for s in steps] == [(0, 1, 0, [1, 2], False), (1, 2, 2, [3], True)]


def test_an_unanswered_last_decision_resolves_nothing():
    segs = [["|start", "|turn|1", MOVE], ["|move|p1a: A|X|p2a: B", "|turn|2", MOVE]]
    steps = G.build_steps(_info(segs, ["move x"]))
    assert steps[1].cmd is None and steps[1].writes == [] and not steps[1].ends


def test_too_few_commands_are_refused():
    segs = [["|turn|1", MOVE], ["|turn|2", MOVE], ["|turn|3", MOVE]]
    with pytest.raises(G.GameError, match="answered"):
        G.build_steps(_info(segs, ["move x"]))


@pytest.mark.parametrize("lines,want", [
    (["|win|Us"], (1.0, "played")),
    (["|win|Them"], (0.0, "played")),
    (["|tie"], (0.5, "played")),
    (["|-message|Them forfeited.", "|win|Us"], (1.0, "forfeit")),
    (["|tier|[Gen 3] OU", "|turn|9"], (None, "open")),
])
def test_the_result_is_read_off_the_lines(lines, want):
    assert G.result_of(lines, ("Us", "Them"), "p1") == want


def _res(chunks):
    return {"chunks": chunks}


def test_commands_are_grouped_by_update_with_the_opponents_first():
    res = _res([[0, [MOVE]], [1, [MOVE]], [0, ["|x", WAIT]], [1, ["|x", FORCE]], [0, ["|y", MOVE]], [1, ["|y", MOVE]]])
    log = {"cmds": ["CHOOSE p1 move a", "CHOOSE p2 move b", "CHOOSE p2 switch c", "CHOOSE p1 move d",
                    "CHOOSE p2 move e"]}
    cmds, off = G.normalise(log, res, "p1")
    assert cmds == ["CHOOSE p2 move b", "CHOOSE p1 move a", "CHOOSE p2 switch c", "CHOOSE p2 move e",
                    "CHOOSE p1 move d"]
    assert off == [0, 0, 2, 3, 5]


def test_the_opponents_refused_choice_is_dropped_and_the_viewers_own_writes_a_segment():
    err = "|error|[Unavailable choice] Can't switch: The active Pokémon is trapped"
    res = _res([[0, [MOVE]], [1, [MOVE]], [1, [err]], [1, [MOVE]], [0, ["|y", MOVE]], [1, ["|y", MOVE]]])
    log = {"cmds": ["CHOOSE p1 move a", "CHOOSE p2 switch z", "CHOOSE p2 move b"]}
    cmds, off = G.normalise(log, res, "p1")
    assert cmds == ["CHOOSE p2 move b", "CHOOSE p1 move a"] and off == [0, 0, 2, 2]
    cmds2, off2 = G.normalise(log, res, "p2")
    assert cmds2 == ["CHOOSE p1 move a", "CHOOSE p2 switch z", "CHOOSE p2 move b"] and off2 == [0, 0, 2, 3, 3]


def test_a_steps_commands_are_the_opponents_then_the_viewers():
    st = G.Step(k=0, turn=1, seg=0, cmd="move a", writes=[1, 2])
    lo, partner, later = G.step_cmds([0, 0, 2, 3], ["CHOOSE p2 move b", "CHOOSE p1 move a", "CHOOSE p2 switch c"],
                                     st, "p1")
    assert (lo, partner, later) == (0, "CHOOSE p2 move b", ["CHOOSE p2 switch c"])
    with pytest.raises(G.GameError):
        G.step_cmds([0, 0, 2, 3], ["CHOOSE p2 move b", "CHOOSE p1 move OTHER", "CHOOSE p2 switch c"], st, "p1")


def test_a_capture_without_a_seed_or_a_start_is_refused():
    with pytest.raises(G.GameError):
        G.log_of_capture({"commands": ["CHOOSE p1 move a"]})
    start = "START " + json.dumps({"formatid": "gen3ou", "p1": {"name": "a", "team": "t"}, "p2": {"name": "b", "team": "u"}})
    with pytest.raises(G.GameError, match="unseeded"):
        G.log_of_capture({"commands": [start]})
    log = G.log_of_capture({"seed": [1, 2, 3, 4], "commands": [start, "CHOOSE p1 move a", "END"]})
    assert log["seed"] == "1,2,3,4" and log["cmds"] == ["CHOOSE p1 move a"] and log["names"] == ["a", "b"]
