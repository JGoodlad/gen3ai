"""``expect`` through the real re-roll, on a planted game where a CHOICE is worth the game (``planted``'s
``free_choice``): before Jolteon's second Thunderbolt, Thunderbolt wins at once, Agility loses to Surf and draws
level against Recover. The forward answers 0.5 everywhere and gives the opponent's two moves equal odds, so every
figure is arithmetic."""
from __future__ import annotations

import pytest

from main.luck import engine as E
from main.luck import expect as X
from main.luck import game as G
from main.luck import planted as P

pytestmark = [pytest.mark.sim]


@pytest.fixture(scope="module")
def position():
    rr = E.Reroller(P.flat_forward)
    g = G.from_log(P.build("free_choice"), "p1")
    prov = E.TruthStates(g, redraws=0)
    last = g.steps[-1]
    yield rr, g, prov.at(last), E.seeds_for("expect", 16)
    prov.close()
    rr.close()


def test_a_choice_that_throws_the_game_costs_what_the_game_was_worth(position):
    rr, g, states, seeds = position
    assert g.result == 1.0 and g.steps[-1].cmd == "move thunderbolt" and g.steps[-1].ends
    tbolt = X.expected(rr, states, "p1", "move thunderbolt", seeds)
    agility = X.expected(rr, states, "p1", "move agility", seeds)
    assert tbolt.value == 1.0, "the knock-out comes first whatever Milotic chose"
    assert [round(p, 6) for p, _v in agility.cells[0]] == [0.5, 0.5], "the forward gives Surf and Recover equal odds"
    assert agility.value == 0.25, "lost to Surf (0), still level against Recover (0.5)"
    d = X.difference(agility, tbolt)
    assert d["value"] == -0.75 and d["states"] == 1
    by_index = X.expected(rr, states, "p1", P.MOVE1 + 1, seeds)
    assert by_index.value == agility.value, "an action is named by token or by index"


def test_the_opponents_actual_choice_is_its_own_part_and_the_parts_close(position):
    rr, g, states, seeds = position
    tbolt = X.expected(rr, states, "p1", "move thunderbolt", seeds)
    agility = X.expected(rr, states, "p1", "move agility", seeds)
    surf = X.given(rr, states, "p1", "move agility", "move surf", seeds)
    recover = X.given(rr, states, "p1", "move agility", "move recover", seeds)
    assert surf is not None and recover is not None and surf.value == 0.0 and recover.value == 0.5
    assert X.given(rr, states, "p1", "move agility", "move icebeam", seeds) is None, "a move its set does not hold"
    # the game as played: the pick (Thunderbolt) was played and won; nothing was left to the opponent or the dice
    played = X.decompose(0.5, g.result, tbolt, tbolt, X.given(rr, states, "p1", "move thunderbolt", "move surf", seeds))
    assert (played["drift"], played["choice"], played["theirs"], played["dice"]) == (0.5, 0.0, 0.0, 0.0)
    # had Agility been played into Surf: the choice cost 0.75, Surf (against even odds) another 0.25, the dice nothing
    thrown = X.decompose(0.5, 0.0, tbolt, agility, surf)
    assert (thrown["choice"], thrown["theirs"], thrown["dice"]) == (-0.75, -0.25, 0.0)
    assert thrown["drift"] + thrown["choice"] + thrown["theirs"] + thrown["dice"] == pytest.approx(0.0 - 0.5, abs=1e-12)
