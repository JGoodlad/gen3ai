"""``picks``'s reading of the viewer's lines for the choice table: who the opponent has out, how many Pokemon each
side has left and has shown, and when two spellings of a choice are the same choice."""
from __future__ import annotations

from main.luck import picks as PK

LINES = ["|teamsize|p1|6", "|teamsize|p2|5",
         "|switch|p1a: Forry|Forretress, M|291/291", "|switch|p2a: Regice|Regice|100/100",
         "|-damage|p2a: Regice|57/100", "|-heal|p2a: Regice|63/100|[from] item: Leftovers",
         "|-damage|p1a: Forry|17/291", "|drag|p2a: Lapras|Lapras, F|100/100",
         "|-damage|p1a: Forry|0 fnt", "|faint|p1a: Forry", "|switch|p1a: Jynx|Jynx, F|271/271"]


def test_the_opponents_active_pokemon_and_its_shown_hp():
    assert PK._their_active(LINES[:6], "p2") == {"species": "Regice", "hp": "63/100"}
    assert PK._their_active(LINES, "p2") == {"species": "Lapras", "hp": "100/100"}, "our own damage is not theirs"
    assert PK._their_active(LINES + ["|-damage|p2a: Lapras|0 fnt", "|faint|p2a: Lapras"], "p2")["hp"] == "0 fnt"
    assert PK._their_active([], "p2") == {"species": None, "hp": None}


def test_pokemon_left_and_seen_on_each_side():
    assert PK._left(LINES) == {"p1": {"left": 5, "seen": 2}, "p2": {"left": 5, "seen": 2}}
    assert PK._left(LINES[:4]) == {"p1": {"left": 6, "seen": 1}, "p2": {"left": 5, "seen": 1}}
    again = LINES + ["|switch|p2a: Regice|Regice|63/100"]
    assert PK._left(again)["p2"]["seen"] == 2, "a Pokemon that comes back is seen once"


def test_two_spellings_of_one_choice_are_the_same_choice():
    assert PK._same("move hiddenpower", "move hiddenpowerfire70"), "a log names Hidden Power bare; a request types it"
    assert PK._same("switch Lapras", "switch lapras") and PK._same("move Will-O-Wisp", "move willowisp")
    assert not PK._same("move thunderbolt", "switch thunderbolt") and not PK._same("move surf", "move icebeam")
    assert not PK._same(None, "move surf") and PK._same(None, None)
