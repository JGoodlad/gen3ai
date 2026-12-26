"""The event walk (:mod:`main.luck.events`): shapes, the telescoping credits, the merge rule, the names."""
from __future__ import annotations

import pytest

from main.luck import events as EV

HIT = ["|move|p2a: Milotic|Surf|p1a: Jolteon", "|-damage|p1a: Jolteon|100/271"]
CRIT = ["|move|p2a: Milotic|Surf|p1a: Jolteon", "|-crit|p1a: Jolteon", "|-damage|p1a: Jolteon|0 fnt", "|faint|p1a: Jolteon"]
MISS = ["|move|p2a: Milotic|Surf|p1a: Jolteon|[miss]", "|-miss|p2a: Milotic|p1a: Jolteon"]


def test_a_shape_drops_the_numbers_and_keeps_a_faint_and_a_status():
    got = EV.shape(["|", "|t:|<NORMALIZED>", "|-damage|p1a: Jolteon|100/271", "|-damage|p2a: Milotic|38/100 par",
                    "|-damage|p1a: Jolteon|0 fnt", "|switch|p2a: Milotic|Milotic, F|88/100", "|upkeep", "|turn|4",
                    '|request|{"wait":true}'])
    assert got == ["|-damage|p1a: Jolteon|#", "|-damage|p2a: Milotic|# par", "|-damage|p1a: Jolteon|fnt",
                   "|switch|p2a: Milotic|Milotic, F|#"]


def test_two_damage_rolls_of_one_shape_are_one_line():
    assert EV.shape(["|-damage|p1a: Jolteon|100/271"]) == EV.shape(["|-damage|p1a: Jolteon|131/271"])


def test_the_credits_add_up_to_the_steps_luck_and_a_crit_that_decided_it_takes_it():
    lines = [CRIT] * 4 + [HIT] * 60
    values = [0.0] * 4 + [0.5] * 60
    evs, expected = EV.attribute(CRIT, 0.0, lines, values)
    assert expected == pytest.approx(60 * 0.5 / 64)
    assert sum(e.credit for e in evs) == pytest.approx(0.0 - expected)
    crit = evs[0]
    assert crit.line == "|-crit|p1a: Jolteon" and crit.odds == pytest.approx(4 / 64) and crit.kind == "event"
    assert crit.credit == pytest.approx(-expected)
    assert evs[-1].kind == "numbers" and evs[-1].credit == pytest.approx(0.0)


def test_a_crit_that_changed_nothing_is_credited_nothing_whatever_its_odds():
    lines = [CRIT] * 4 + [HIT] * 60
    evs, expected = EV.attribute(CRIT, 1.0, lines, [1.0] * 64)
    assert expected == 1.0 and all(e.credit == pytest.approx(0.0) for e in evs)
    assert evs[0].odds == pytest.approx(4 / 64)


def test_the_realised_non_event_is_an_event_too():
    lines = [MISS] * 16 + [HIT] * 48
    values = [0.9] * 16 + [0.5] * 48
    evs, expected = EV.attribute(HIT, 0.5, lines, values)
    assert evs[0].other.endswith("[miss]") and evs[0].odds == pytest.approx(0.75)
    assert evs[0].credit == pytest.approx(0.5 - expected)
    assert "hit (it can miss)" in EV.name_event(evs[0], EV.shape(HIT)[:1], "p1")


def test_a_tie_for_what_mostly_happened_otherwise_goes_to_the_first_line():
    """A set's order changes from one process to the next, and the event's name with it: the record must not."""
    left = [[HIT[0], f"|-status|p1a: Jolteon|x{i}"] for i in range(60)]
    evs, _ = EV.attribute(HIT, 0.5, left + [HIT] * 8, [0.4] * 60 + [0.5] * 8)
    assert evs[0].other == left[0][1] and evs[0].odds == pytest.approx(8 / 68)


def test_too_few_lines_on_the_realised_path_merge_the_rest_of_the_step():
    lines = [CRIT] * 2 + [HIT] * 62
    evs, expected = EV.attribute(CRIT, 0.0, lines, [0.0] * 2 + [0.5] * 62)
    assert len(evs) == 1 and evs[0].kind == "merged" and evs[0].n_match == 2
    assert evs[0].credit == pytest.approx(0.0 - expected), "a merged event still carries the whole step"


def test_the_damage_rolls_take_what_the_shape_does_not_explain():
    lines = [HIT] * 8
    values = [0.2, 0.4, 0.4, 0.4, 0.6, 0.6, 0.6, 0.8]
    evs, expected = EV.attribute(HIT, 0.8, lines, values)
    assert [e.kind for e in evs] == ["numbers"] and evs[0].credit == pytest.approx(0.8 - 0.5)


def test_weights_make_two_states_count_alike_whatever_their_line_counts():
    lines = [CRIT] * 4 + [HIT] * 4 + [HIT] * 64
    values = [0.0] * 4 + [0.5] * 68
    w = [1 / 16] * 8 + [1 / 128] * 64
    _evs, expected = EV.attribute(HIT, 0.5, lines, values, w)
    assert expected == pytest.approx(0.5 * (0.25 + 0.5))


@pytest.mark.parametrize("line,other,want", [
    ("|-crit|p1a: Jolteon", "|-damage|p1a: Jolteon|#", "their Milotic's Surf was a critical hit on your Jolteon"),
    ("|cant|p1a: Jolteon|par", "|move|p1a: Jolteon|Thunderbolt|p2a: Milotic", "your Jolteon was fully paralysed"),
    ("|move|p1a: Jolteon|Thunderbolt|p2a: Milotic", "|cant|p1a: Jolteon|slp", "your Jolteon woke up"),
    ("|-damage|p1a: Jolteon|fnt", "|-damage|p1a: Jolteon|#", "your Jolteon was knocked out by their Milotic's Surf"),
    ("|-status|p1a: Jolteon|par", "|-damage|p2a: Milotic|#", "your Jolteon was paralysed"),
])
def test_names_say_what_happened_and_to_whom(line, other, want):
    e = EV.Event(line=line, other=other, odds=0.1, credit=-0.1, n=64, n_match=6)
    assert want in EV.name_event(e, ["|move|p2a: Milotic|Surf|p1a: Jolteon", line], "p1")


def test_no_re_rolled_line_is_refused():
    with pytest.raises(ValueError):
        EV.attribute(HIT, 0.5, [], [])
