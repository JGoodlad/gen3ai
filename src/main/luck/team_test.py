"""Our team rebuilt from a request (:mod:`main.luck.team`): the spread solved for reproduces the stats."""
from __future__ import annotations

import json

import pytest

from agents.gen3_data import natures, species
from agents.gen3_data.hp_repair import gen3_stat
from main.luck import team as TM


def _request_mon(sp: str, nature: str, evs, ivs, moves, level=100, item="leftovers", ability="pressure", nick=None):
    base = species.get(sp.lower()).base_stats
    mult = natures.multipliers()[nature.lower()]
    st = {k: gen3_stat(k, base[k], ivs[i], evs[i], level, mult.get(k, 1.0)) for i, k in enumerate(TM.STATS)}
    det = sp + ("" if level == 100 else f", L{level}") + ", M"
    return {"ident": f"p1: {nick or sp}", "details": det, "condition": f"{st['hp']}/{st['hp']}", "active": False,
            "stats": {k: st[k] for k in TM.STATS[1:]}, "moves": moves, "baseAbility": ability, "item": item,
            "pokeball": "pokeball"}, st


def _stats_of(entry: str):
    f = entry.split("|")
    sp = (f[1] or f[0]).lower()
    base = species.get(sp).base_stats
    mult = natures.multipliers()[f[5].lower()]
    evs = [int(x) if x else 0 for x in f[6].split(",")]
    ivs = [int(x) if x else 31 for x in f[8].split(",")] if f[8] else [31] * 6
    level = int(f[10]) if f[10] else 100
    return {k: gen3_stat(k, base[k], ivs[i], evs[i], level, mult.get(k, 1.0)) for i, k in enumerate(TM.STATS)}, ivs


@pytest.mark.parametrize("sp,nature,evs,ivs,moves", [
    ("Jolteon", "Timid", [0, 0, 0, 252, 4, 252], [31] * 6, ["thunderbolt"]),
    ("Swampert", "Relaxed", [240, 0, 216, 52, 0, 0], [31] * 6, ["earthquake", "protect"]),
    ("Zapdos", "Modest", [0, 0, 0, 252, 116, 140], [31, 30, 30, 31, 31, 31], ["thunderbolt", "hiddenpowerice"]),
    ("Blissey", "Bold", [252, 0, 252, 0, 4, 0], [31, 0, 31, 31, 31, 31], ["softboiled"]),
])
def test_the_rebuilt_spread_gives_the_requests_stats(sp, nature, evs, ivs, moves):
    mon, want = _request_mon(sp, nature, evs, ivs, moves)
    entry, _notes = TM.mon_from_request(mon)
    got, got_ivs = _stats_of(entry)
    assert got == want
    assert entry.split("|")[4] == ",".join(moves) and entry.split("|")[7] == "M"
    if any(m.startswith("hiddenpower") for m in moves):
        from agents.gen3_data import hidden_power

        assert hidden_power.type_of(got_ivs) == "ice" and hidden_power.power_of(got_ivs) == 70


def test_a_level_and_a_nickname_survive_and_the_notes_say_what_was_assumed():
    from agents.gen3_data import hidden_power

    mon, want = _request_mon("Snorlax", "Adamant", [80, 252, 0, 0, 176, 0], hidden_power.ivs_packed("bug"),
                             ["return", "hiddenpowerbug"], level=88, nick="Big Guy")
    line = "|request|" + json.dumps({"side": {"name": "x", "id": "p1", "pokemon": [mon]}})
    team, notes = TM.team_from_request(line)
    f = team.split("|")
    assert f[0] == "Big Guy" and f[1] == "Snorlax" and f[10] == "88" and _stats_of(team)[0] == want
    assert any("Return" in n for n in notes) and any("Hidden Power Bug taken at power 70" in n for n in notes)
    assert any("rebuilt from the request" in n for n in notes)


def test_stats_no_spread_gives_are_an_error_never_a_guess():
    mon, _ = _request_mon("Jolteon", "Timid", [0, 0, 0, 252, 4, 252], [31] * 6, ["thunderbolt"])
    mon["stats"]["spe"] = 999
    with pytest.raises(TM.TeamError, match="reproduce"):
        TM.mon_from_request(mon)


def test_a_request_without_a_max_hp_is_refused():
    mon, _ = _request_mon("Jolteon", "Timid", [0, 0, 0, 252, 4, 252], [31] * 6, ["thunderbolt"])
    mon["condition"] = "0 fnt"
    with pytest.raises(TM.TeamError, match="max HP"):
        TM.mon_from_request(mon)


def test_hidden_power_powers_are_read_off_the_active_requests():
    rq = {"active": [{"moves": [{"move": "Hidden Power Ice 70", "id": "hiddenpower"}]}],
          "side": {"pokemon": [{"ident": "p1: Zapdos", "active": True}]}}
    assert TM.hp_powers(["|request|" + json.dumps(rq), "|turn|1"]) == {"Zapdos": 70}
