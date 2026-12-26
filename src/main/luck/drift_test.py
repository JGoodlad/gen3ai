"""The public server's spellings put back in the pin's (:mod:`main.luck.drift`): message-only, and idempotent on a
stream that is already the pin's."""
from __future__ import annotations

from main.luck import drift as DR

MASTER = [
    "|switch|p1a: Hitmonlee|Hitmonlee, M|100/100",
    "|switch|p2a: Steelix|Steelix, F|354/354",
    "|move|p1a: Hitmonlee|Knock Off|p2a: Steelix",
    "|-enditem|p2a: Steelix|Quick Claw|[from] move: Knock Off|[of] p1a: Hitmonlee",
    "|move|p2a: Steelix|Double-Edge|p1a: Hitmonlee",
    "|-damage|p1a: Hitmonlee|55/100",
    "|-damage|p2a: Steelix|310/354|[from] Recoil",
    "|move|p1a: Hitmonlee|Facade|p2a: Steelix|[from] move: Sleep Talk",
    "|-status|p1a: Hitmonlee|slp|[from] move: Rest",
    "|-hint|Sleep Clause Mod prevents players from putting more than one of their opponent's Pokemon to sleep at a time",
]


def test_the_four_spellings_are_put_back():
    got, used = DR.to_pin(MASTER)
    assert got[4] == DR.KNOCK_OFF_HINT
    assert got[7] == "|-damage|p2a: Steelix|310/354|[from] Recoil|[of] p1a: Hitmonlee"
    assert got[8] == "|move|p1a: Hitmonlee|Facade|p2a: Steelix|[from] Sleep Talk"
    assert got[9] == "|-status|p1a: Hitmonlee|slp|[from] move: Rest", "only a move line's calling tag is respelled"
    assert got[10] == DR.SLEEP_CLAUSE_PIN and "Pokémon" in got[10]
    assert used == {"knock_off_hint": 1, "recoil_of": 1, "called_move_tag": 1, "sleep_clause_hint": 1}


def test_a_stream_already_in_the_pins_form_is_left_alone():
    pin, _ = DR.to_pin(MASTER)
    again, used = DR.to_pin(pin)
    assert again == pin and used == {}


def test_the_pursuit_hint_goes_back_before_the_faint_line():
    master = ["|move|p1a: Houndoom|Pursuit|p2a: Alakazam|[from]Pursuit", "|-damage|p2a: Alakazam|0 fnt", "|faint|p2a: Alakazam",
              DR.PURSUIT_HINT, "|switch|p2a: Regice|Regice|100/100"]
    got, used = DR.to_pin(master)
    assert got[2] == DR.PURSUIT_HINT and got[3] == "|faint|p2a: Alakazam" and used == {"pursuit_hint_order": 1}
    assert DR.to_pin(got) == (got, {})


LEADS = ["|start", "|switch|p1a: Arcanine|Arcanine, F|100/100", "|switch|p2a: Groudon|Groudon|341/341",
         "|-weather|SunnyDay|[from] ability: Drought|[of] p2a: Groudon",
         "|-ability|p1a: Arcanine|Intimidate|boost", "|-unboost|p2a: Groudon|atk|1", "|turn|1",
         "|move|p1a: Arcanine|Flamethrower|p2a: Groudon"]


def test_a_lead_intimidate_goes_before_the_weather_where_the_pin_surely_prints_it_first():
    # Arcanine is at least 202 (IV 30, no EVs, a hindering nature); Groudon at most 306: the lines alone cannot
    # tell, so nothing moves and the caller is told
    assert DR.speed_range("Arcanine, F") == (202, 317) and DR.speed_range("Groudon") == (193, 306)
    got, used = DR.to_pin(LEADS)
    assert got == LEADS and used == {"lead_ability_order_unknown": 1}
    # the viewer's own Groudon is 196: slower than any Arcanine the builder can draw, so the pin (speed order)
    # announces Intimidate first
    got, used = DR.to_pin(LEADS, own_lead=("p2", 196))
    assert used == {"lead_ability_order": 1}
    assert got[3:7] == ["|-ability|p1a: Arcanine|Intimidate|boost", "|-unboost|p2a: Groudon|atk|1",
                        "|-weather|SunnyDay|[from] ability: Drought|[of] p2a: Groudon", "|turn|1"]
    assert got[:3] == LEADS[:3] and got[7:] == LEADS[7:] and DR.to_pin(got, own_lead=("p2", 196)) == (got, {})
    # a Speed equal to the lowest the other can have is a possible tie (the pin draws the order): nothing moves
    assert DR.to_pin(LEADS, own_lead=("p2", 202))[1] == {"lead_ability_order_unknown": 1}
    assert DR.to_pin(LEADS, own_lead=("p2", 201))[1] == {"lead_ability_order": 1}


def test_a_weather_lead_that_is_surely_faster_keeps_masters_order():
    # a Granbull is at most 207; our own setter at 220 out-speeds every one of them
    slow = [ln.replace("Arcanine", "Granbull") for ln in LEADS]
    assert DR.speed_range("Granbull, F") == (112, 207)
    got, used = DR.to_pin(slow, own_lead=("p2", 220))
    assert got == slow and used == {}, "the setter out-speeds every Granbull: the pin prints the weather first too"
    assert DR.to_pin(slow, own_lead=("p2", 207))[1] == {"lead_ability_order_unknown": 1}, "a possible tie"


def test_only_the_two_leads_block_before_turn_one_is_touched():
    later = ["|start", "|switch|p1a: A|Forretress, F|100/100", "|switch|p2a: B|Miltank, F|394/394", "|turn|1",
             "|switch|p2a: Groudon|Groudon|341/341", "|-weather|SunnyDay|[from] ability: Drought|[of] p2a: Groudon",
             "|switch|p1a: Arcanine|Arcanine, F|100/100", "|-ability|p1a: Arcanine|Intimidate|boost", "|turn|2"]
    assert DR.to_pin(later, own_lead=("p2", 196)) == (later, {})
    third = LEADS[:6] + ["|-ability|p2a: Groudon|Pressure", "|turn|1"]
    assert DR.to_pin(third, own_lead=("p2", 196)) == (third, {}), "a line the pair does not print: left alone"
    half = LEADS[:4] + ["|-ability|p1a: Arcanine|Intimidate|boost", "|-unboost|p2a: Groudon|atk|1", "|turn|1"]
    assert DR.to_pin(half[:4] + half[6:])[1] == {}, "a weather lead alone needs nothing"
