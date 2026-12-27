"""The public server's spellings put back in the pin's (:mod:`main.luck.drift`): message-only, and idempotent on a
stream that is already the pin's."""
from __future__ import annotations

import pytest

from main.luck import drift as DR
from main.luck import saved as SV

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
    got, used = DR.to_pin(LEADS, own={"p2: Groudon": 196})
    assert used == {"lead_ability_order": 1}
    assert got[3:7] == ["|-ability|p1a: Arcanine|Intimidate|boost", "|-unboost|p2a: Groudon|atk|1",
                        "|-weather|SunnyDay|[from] ability: Drought|[of] p2a: Groudon", "|turn|1"]
    assert got[:3] == LEADS[:3] and got[7:] == LEADS[7:] and DR.to_pin(got, own={"p2: Groudon": 196}) == (got, {})
    # a Speed equal to the lowest the other can have is a possible tie (the pin draws the order): nothing moves
    assert DR.to_pin(LEADS, own={"p2: Groudon": 202})[1] == {"lead_ability_order_unknown": 1}
    assert DR.to_pin(LEADS, own={"p2: Groudon": 201})[1] == {"lead_ability_order": 1}


def test_a_weather_lead_that_is_surely_faster_keeps_masters_order():
    # a Granbull is at most 207; our own setter at 220 out-speeds every one of them
    slow = [ln.replace("Arcanine", "Granbull") for ln in LEADS]
    assert DR.speed_range("Granbull, F") == (112, 207)
    got, used = DR.to_pin(slow, own={"p2: Groudon": 220})
    assert got == slow and used == {}, "the setter out-speeds every Granbull: the pin prints the weather first too"
    assert DR.to_pin(slow, own={"p2: Groudon": 207})[1] == {"lead_ability_order_unknown": 1}, "a possible tie"


def test_only_the_two_leads_block_before_turn_one_is_touched():
    later = ["|start", "|switch|p1a: A|Forretress, F|100/100", "|switch|p2a: B|Miltank, F|394/394", "|turn|1",
             "|switch|p2a: Groudon|Groudon|341/341", "|-weather|SunnyDay|[from] ability: Drought|[of] p2a: Groudon",
             "|switch|p1a: Arcanine|Arcanine, F|100/100", "|-ability|p1a: Arcanine|Intimidate|boost", "|turn|2"]
    assert DR.to_pin(later, own={"p2: Groudon": 196}) == (later, {})
    third = LEADS[:6] + ["|-ability|p2a: Groudon|Pressure", "|turn|1"]
    assert DR.to_pin(third, own={"p2: Groudon": 196}) == (third, {}), "a line the pair does not print: left alone"
    half = LEADS[:4] + ["|-ability|p1a: Arcanine|Intimidate|boost", "|-unboost|p2a: Groudon|atk|1", "|turn|1"]
    assert DR.to_pin(half[:4] + half[6:])[1] == {}, "a weather lead alone needs nothing"


# ---- two fainted Pokemon replaced at once ------------------------------------------------------------------------
BOTH_DOWN = ["|move|p1a: Forretress|Explosion|p2a: Qwilfish", "|-damage|p2a: Qwilfish|0 fnt",
             "|faint|p1a: Forretress", "|faint|p2a: Qwilfish", "|", "|t:|1700000000"]
TTAR, JOLT = "|switch|p1a: Rocky|Tyranitar, M|341/341", "|switch|p2a: Jolteon|Jolteon, M|100/100"
TTAR_SPIKES, JOLT_SPIKES = "|-damage|p1a: Rocky|299/341|[from] Spikes", "|-damage|p2a: Jolteon|88/100|[from] Spikes"
SAND = "|-weather|Sandstorm|[from] ability: Sand Stream|[of] p1a: Rocky"
AFTER = ["|", "|-weather|Sandstorm|[upkeep]", "|-damage|p2a: Jolteon|82/100|[from] Sandstorm", "|upkeep", "|turn|3"]
OWN = {"p1: Rocky": 158}
DONE, UNKNOWN, RULES = ({k: 1} for k in ("double_replacement_order", "double_replacement_order_unknown",
                                         "double_replacement_rules"))


def _put_back(entries, own=None, before=BOTH_DOWN):
    """``to_pin`` on the entries between a double knock-out and the turn's end: the entries' lines and the counts."""
    got, used = DR.to_pin([*before, *entries, *AFTER], own)
    assert got[:len(before)] == before and got[-len(AFTER):] == AFTER, "only the entries move"
    if used != DONE:
        assert got == [*before, *entries, *AFTER], "left alone means untouched"
    return got[len(before):-len(AFTER)], used


@pytest.mark.parametrize("own_lines", [[TTAR_SPIKES], [SAND], [TTAR_SPIKES, SAND]])
def test_the_first_entrants_own_lines_go_after_the_second_switch(own_lines):
    # only one entrant has lines: no Speed is needed (none is given)
    pin = [TTAR, JOLT, *own_lines]
    assert _put_back([TTAR, *own_lines, JOLT]) == (pin, DONE)
    assert _put_back(pin) == (pin, {}), "the pin's own form"


def test_both_entrants_lines_go_in_speed_order_when_it_is_certain():
    # a Jolteon is at least 265: faster than our 158
    master = [TTAR, TTAR_SPIKES, SAND, JOLT, JOLT_SPIKES]
    pin = [TTAR, JOLT, JOLT_SPIKES, TTAR_SPIKES, SAND]
    assert _put_back(master, OWN) == (pin, DONE)
    assert _put_back(pin, OWN) == (pin, {}), "the pin's own form"
    # the first entrant the faster one
    assert _put_back([JOLT, JOLT_SPIKES, TTAR, TTAR_SPIKES, SAND], OWN) == ([JOLT, TTAR, *pin[2:]], DONE)


def test_both_entrants_lines_stay_when_the_speed_order_is_not_certain():
    lo, hi = DR.speed_range("Jolteon, M")
    master = [TTAR, TTAR_SPIKES, JOLT, JOLT_SPIKES]
    for spe in (lo, hi):                                    # a possible tie at either end: the pin draws the order
        assert _put_back(master, {"p1: Rocky": spe})[1] == UNKNOWN
    assert _put_back(master, {"p1: Rocky": lo - 1}) == ([TTAR, JOLT, JOLT_SPIKES, TTAR_SPIKES], DONE)
    assert _put_back(master, {"p1: Rocky": hi + 1}) == ([TTAR, JOLT, TTAR_SPIKES, JOLT_SPIKES], DONE)
    # what the lines show of Speed counts: a paralysed Jolteon is a quarter as fast; rain may double a Speed
    slow = [ln.replace("100/100", "100/100 par") for ln in master]
    assert _put_back(slow, {"p1: Rocky": lo - 1})[0] == [TTAR, slow[2], TTAR_SPIKES, JOLT_SPIKES]
    rain = ["|-weather|RainDance|[upkeep]", *BOTH_DOWN]
    assert _put_back(master, {"p1: Rocky": lo - 1}, rain)[1] == UNKNOWN
    assert DR.notes(UNKNOWN) and "Speed" in DR.notes(UNKNOWN)[0]


def test_an_entrant_that_dies_on_spikes_is_left_alone():
    # the first dies before the second is in: it is replaced at once, and the pin would have cancelled the rest
    dead = "|-damage|p1a: Rocky|0 fnt|[from] Spikes"
    third = "|switch|p1a: Snorlax|Snorlax, M|461/461"
    chip = "|-damage|p1a: Snorlax|404/461|[from] Spikes"
    assert _put_back([TTAR, dead, "|faint|p1a: Rocky", "|", third, chip, JOLT], OWN)[1] == RULES
    # the second dies after the first took its chip
    gone = ["|-damage|p2a: Jolteon|0 fnt|[from] Spikes", "|faint|p2a: Jolteon"]
    assert _put_back([TTAR, TTAR_SPIKES, JOLT, *gone], OWN)[1] == RULES
    assert "died on Spikes" in DR.notes(RULES)[0]


def test_two_weather_setters_are_left_alone():
    kyogre = "|switch|p2a: Kyogre|Kyogre|100/100"
    rain = "|-weather|RainDance|[from] ability: Drizzle|[of] p2a: Kyogre"
    assert _put_back([TTAR, SAND, kyogre, rain], OWN)[1] == RULES, "the pin leaves the slower one's weather"
    assert _put_back([TTAR, SAND, "|switch|p2a: Tyranitar|Tyranitar, M|100/100"], OWN)[1] == RULES


def test_abilities_master_announces_by_ability_go_in_speed_order():
    # our Suicune's Pressure line (its own side alone sees it), then a Tauros' Intimidate; master prints it first
    suicune, tauros = "|switch|p1a: Suicune|Suicune|341/341", "|switch|p2a: Tauros|Tauros, M|100/100"
    pressure = "|-ability|p1a: Suicune|Pressure|[silent]"
    intimidate = ["|-ability|p2a: Tauros|Intimidate|boost", "|-unboost|p1a: Suicune|atk|1"]
    pin = [suicune, tauros, *intimidate, pressure]
    assert _put_back([suicune, tauros, pressure, *intimidate], {"p1: Suicune": 200}) == (pin, DONE)
    assert _put_back(pin, {"p1: Suicune": 200}) == (pin, {})
    # a line this entry does not know (whose is it?) leaves the block alone
    herb = "|-enditem|p1a: Suicune|White Herb"
    assert _put_back([suicune, tauros, pressure, *intimidate, herb], {"p1: Suicune": 200})[1] == UNKNOWN
    assert _put_back([TTAR, TTAR_SPIKES, "|-enditem|p1a: Rocky|Salac Berry|[eat]", JOLT])[1] == UNKNOWN


def test_only_two_fainted_pokemon_replaced_at_once_are_touched():
    entries = [TTAR, TTAR_SPIKES, SAND, JOLT]
    assert _put_back(entries)[1] == DONE
    # a voluntary double switch: the pin too lets the first come in whole before the second leaves
    assert _put_back(entries, before=["|turn|2", "|", "|t:|1700000000"])[1] == {}
    # one fainted, its foe switching in later of its own will
    assert _put_back(entries, before=[ln for ln in BOTH_DOWN if ln != "|faint|p2a: Qwilfish"])[1] == {}


def test_a_report_names_what_was_rewritten_and_what_was_left():
    used = DR.to_pin([*MASTER, *BOTH_DOWN, TTAR, SAND, JOLT, *AFTER])[1]
    assert used["double_replacement_order"] == 1
    assert "double_replacement_order x1" in DR.notes(used)[-1] and "recoil_of x1" in DR.notes(used)[-1]
    left = {"lead_ability_order_unknown": 1, **UNKNOWN, **RULES}
    assert len(DR.notes(left)) == 3 and DR.notes({}) == [], "one note each, and no claim that they were put back"


def test_the_viewers_speeds_come_off_its_first_request():
    rq = ('|request|{"side":{"pokemon":[{"ident":"p1: Rocky","stats":{"spe":158}},{"ident":"p1: Twin","stats":'
          '{"spe":90}},{"ident":"p1: Twin","stats":{"spe":91}}]}}')
    own = SV._own_speeds(rq)
    assert own == OWN, "two of one name cannot be told apart"
    raw = ["|teamsize|p1|3", "|start", *BOTH_DOWN, TTAR, TTAR_SPIKES, JOLT, JOLT_SPIKES, *AFTER]
    used: dict = {}
    got = SV.canonical_lines(raw, [], used, own)
    assert used == DONE and got.index(JOLT_SPIKES) < got.index(TTAR_SPIKES)


@pytest.mark.sim
def test_masters_lines_put_back_are_what_our_simulator_prints():
    """One constructed battle (Spikes on both sides, then an Explosion that takes both): the entries as Showdown
    master prints them (54ec6f0 of 2026-12-24, this battle, both seats), put back, are the Rust port's bytes."""
    from agents.battle.core_replay import RecordedBattle, run_core

    teams = ["Forretress|||Sturdy|spikes,explosion,splash|Adamant|252,252,,,,|N||||]"
             "Tyranitar|||SandStream|splash|Serious|,,,,,|M||||",
             "Qwilfish|||PoisonPoint|spikes,splash|Serious|,,,,,|M|||30|]"
             "Jolteon|||VoltAbsorb|splash|Serious|,,,,,|M||||"]
    master = ["|switch|p1a: Tyranitar|Tyranitar, M|341/341", "|-damage|p1a: Tyranitar|299/341|[from] Spikes",
              "|-weather|Sandstorm|[from] ability: Sand Stream|[of] p1a: Tyranitar",
              "|switch|p2a: Jolteon|Jolteon, M|271/271", "|-damage|p2a: Jolteon|238/271|[from] Spikes"]
    cmds = [[s, c] for c in ("move 1", "move 2", "switch 2") for s in ("p1", "p2")]
    rec = RecordedBattle(label="double", format_id="gen3customgame", seed="11,22,33,44",
                         p1={"name": "P1", "team": teams[0]}, p2={"name": "P2", "team": teams[1]}, commands=cmds)
    res = run_core([rec])[0]
    for viewer, own in ((0, {"p1: Tyranitar": 158}), (1, {"p2: Jolteon": 296})):
        ours = [ln for v, lines in res["chunks"] if v == viewer for ln in lines]
        at = max(i for i, ln in enumerate(ours) if ln.startswith("|faint|"))
        first = next(i for i in range(at, len(ours)) if ours[i].startswith("|switch|"))
        pin = ours[first:first + len(master)]
        assert pin != master and sorted(pin) == sorted(master), "the same lines, in the pin's order"
        got, used = DR.to_pin([*ours[:first], *master, *ours[first + len(master):]], own)
        assert got == ours and used == {"double_replacement_order": 1}
