"""The second opinion's score (:mod:`main.luck.material`), read off one side's lines."""
from __future__ import annotations

import pytest

from main.luck import material as MT

START = ["|teamsize|p1|6", "|teamsize|p2|6", "|switch|p1a: Raikou|Raikou|320/320", "|switch|p2a: Registeel|Registeel|100/100"]


def test_a_fresh_game_is_level_and_a_knock_out_is_worth_a_pokemon_and_its_health():
    b = MT.advance({}, START)
    assert MT.margin(b, MT.sizes(START), "p1") == 0.0
    b2 = MT.advance(b, ["|-damage|p2a: Registeel|0 fnt", "|faint|p2a: Registeel"])
    assert MT.margin(b2, (6, 6), "p1") == pytest.approx(1.0 + 1.0 / 6)
    assert MT.margin(b2, (6, 6), "p2") == pytest.approx(-(1.0 + 1.0 / 6))


def test_exact_hp_and_percent_read_alike_and_a_status_suffix_is_ignored():
    b = MT.advance({}, START + ["|-damage|p1a: Raikou|160/320 par", "|-damage|p2a: Registeel|50/100"])
    assert MT.margin(b, (6, 6), "p1") == pytest.approx(0.0)


def test_an_unseen_pokemon_is_at_full_health_and_advance_copies():
    b = MT.advance({}, START)
    b3 = MT.advance(b, ["|switch|p2a: Gengar|Gengar, M|40/100"])
    assert "p2: Gengar" not in b and MT.margin(b3, (6, 6), "p1") == pytest.approx(0.6 / 6)
