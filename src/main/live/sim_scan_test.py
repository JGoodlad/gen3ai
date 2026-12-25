"""The drift scan's GENERATED-GAME check: the pinned simulator's games read clean and equal to its truth, a planted
difference is reported under its own class, and the line-shape census names a new line.

The same check on a master checkout is what found, on 2026-12-25, that the reader kept an item a knocked-off Pokemon
loses at its switch-in, and that it under-charged a called move aimed at a Pressure Pokemon; neither can be shown
here without a master checkout, so the teeth are shown on the pin by planting the difference in the truth.
"""
import copy
import json

import pytest

from main.live import sim_scan as S
from main.live.reader import LiveReader
from utils.paths import repo_path

PINNED = repo_path("deps", "pokemon-showdown")


def test_a_line_shape_keeps_what_tells_two_lines_apart():
    assert S.shape("|move|p1a: Snorlax|Body Slam|p2a: Zapdos|[from] move: Sleep Talk") == "move|<mon>|_|<mon>|[from] move:*"
    assert S.shape("|move|p1a: Snorlax|Body Slam|p2a: Zapdos|[from] Sleep Talk") == "move|<mon>|_|<mon>|[from] Sleep Talk"
    assert S.shape("|move|p1a: Clefable|Bounce||[from] move: Metronome|[still]") == "move|<mon>|_||[from] move:*|[still]"
    assert S.shape("|-damage|p1a: Salamence|160/331|[from] Recoil|[of] p2a: Snorlax") == "-damage|<mon>|_|[from] Recoil|[of]*"
    assert S.shape("|-damage|p1a: Salamence|160/331|[from] Recoil") == "-damage|<mon>|_|[from] Recoil"
    assert S.shape("|-start|p2a: Gengar|Substitute") == "-start|<mon>|Substitute"
    assert S.shape("|-activate|p2a: Gengar|move: Destiny Bond") == "-activate|<mon>|move:*"
    assert S.shape("|-hint|Some new rule text.") == "-hint|Some new rule text."
    assert S.shape("|-message|Seat One forfeited.") == "-message|<player> forfeited."
    assert S.shape("|-enditem|p2a: Skarmory|Leftovers|[from] move: Knock Off|[of] p1a: Hariyama") == "-enditem|<mon>|*|[from] move:*|[of]*"
    assert S.shape('|request|{"active":[]}') == "request|{…}"


def test_a_requests_choices_and_the_readers_tokens_meet_on_one_key():
    req = {"active": [{"moves": [{"id": "hiddenpowerice", "disabled": False}, {"id": "surf", "disabled": True},
                                 {"id": "rest"}]}],
           "side": {"pokemon": [{"ident": "p1: Suicune", "active": True, "condition": "100/100"},
                                {"ident": "p1: Snorlax", "condition": "0 fnt"},
                                {"ident": "p1: Zapdos", "condition": "50/100 par"}]}}
    assert S.request_choices(req) == {("move", "hiddenpower"): "move 1", ("move", "rest"): "move 3",
                                      ("switch", "Zapdos"): "switch 3"}
    req["active"][0]["trapped"] = True
    assert ("switch", "Zapdos") not in S.request_choices(req)
    assert S.request_choices({**req, "forceSwitch": [True]}) == {("switch", "Zapdos"): "switch 3"}
    assert S.token_key("move hiddenpowerice") == ("move", "hiddenpower") and S.token_key("switch Zapdos") == ("switch", "Zapdos")
    assert S.token_key("move 1") == ("move", "recharge")


@pytest.fixture(scope="module")
def played(tmp_path_factory):
    """Six games on the pinned simulator, as the driver writes them."""
    out = tmp_path_factory.mktemp("sim")
    teams = S.build_teams(PINNED, 12, 3, out / "teams.json")
    return list(S.games(PINNED, teams, 6, 3, 200))




@pytest.mark.integration
@pytest.mark.sim
def test_the_pinned_simulators_games_read_clean_and_equal_to_its_truth(played):
    reader = LiveReader()
    try:
        decisions = 0
        for game in played:
            assert game["ended"] and not game["sim_error"], game["stop"]
            for seat in (0, 1):
                r = S.read_seat(reader, game, seat)
                assert r["refusal"] is None and r["findings"] == [], (game["game"], seat, r["refusal"], r["findings"][:3])
                decisions += r["decisions"]
                assert r["coverage"]["substitute ours: decisions compared"] > 0
    finally:
        reader.close()
    assert decisions > 200


@pytest.mark.integration
@pytest.mark.sim
@pytest.mark.parametrize("plant, cls", [
    (lambda m: m.update(item="leftovers" if m["item"] != "leftovers" else None), "item"),
    (lambda m: m.update(hp=m["hp"] + 1, shared="0/100" + m["shared"][m["shared"].find("/100") + 4:]), "hp"),
    (lambda m: m["volatiles"].__setitem__("substitute", {"hp": 10}) if "substitute" not in m["volatiles"]
     else m["volatiles"].pop("substitute"), "substitute"),
    (lambda m: m.update(status="par" if m["status"] != "par" else None,
                        shared=m["shared"].split(" ")[0] + ("" if m["status"] == "par" else " par")), "status"),
])
def test_a_planted_difference_is_reported_under_its_class(played, plant, cls):
    """The truth is doctored on the ACTIVE Pokemon of side 1 at every request: both seats must report it (the
    holder as `ours.*`, the other seat as `theirs.*`), and nothing else. Their ITEM is compared only once a line
    has revealed it, so the other seat may have nothing to report there."""
    game = copy.deepcopy(played[0])
    for t in game["truths"]:
        for m in t["sides"][0]["mons"]:
            if m["active"] and not m["fainted"]:
                plant(m)
    reader = LiveReader()
    try:
        for seat, rel in ((0, "ours"), (1, "theirs")):
            found = {c for c, _d, _t in S.read_seat(reader, game, seat)["findings"]}
            assert found <= {f"{rel}.{cls}"}, (seat, found)
            assert found or (rel, cls) == ("theirs", "item"), (seat, cls)
    finally:
        reader.close()


def test_a_screens_clock_counts_the_end_of_turn_step():
    view = {"turn": 12, "residual_done": False, "weather": {"weather": None},
            "ours": {"side_conditions": {"REFLECT": 10}, "active": None, "mons": []},
            "opp": {"side_conditions": {}, "active": None, "mons": []}}
    truth = {"turn": 12, "weather": None, "sides": [{"conditions": {"reflect": {"layers": 1, "duration": 3}}, "mons": []},
                                                    {"conditions": {}, "mons": []}]}
    assert S.check_truth(view, truth, 0, {}) == []
    truth["sides"][0]["conditions"]["reflect"]["duration"] = 2
    assert [c for c, _ in S.check_truth(view, truth, 0, {})] == ["ours.screen_clock"]
    view["residual_done"] = True                    # a replacement chosen after `|upkeep|`: one turn fewer is right
    assert S.check_truth(view, truth, 0, {}) == []


def test_compare_names_a_new_line_shape_and_a_new_finding_class():
    ctl = {"label": "pin", "shapes": {"move|<mon>|_|<mon>": 9, "-damage|<mon>|_|[from] Recoil|[of]*": 2},
           "findings": {}, "refusals": {}}
    sbj = {"label": "master", "shapes": {"move|<mon>|_|<mon>": 9, "-damage|<mon>|_|[from] Recoil": 2},
           "findings": {"theirs.item": 3}, "refusals": {}}
    d = S.compare(ctl, sbj)
    assert d["new_shapes"] == {"-damage|<mon>|_|[from] Recoil": 2}
    assert d["shapes_only_in_control"] == {"-damage|<mon>|_|[from] Recoil|[of]*": 2}
    assert d["new_finding_classes"] == {"theirs.item": 3} and d["verdict"] == "FAIL"
    assert S.compare(ctl, ctl)["verdict"] == "PASS"


def test_the_driver_child_finds_the_pinned_packages():
    assert str(repo_path("deps", "pokemon-showdown", "node_modules")) in S.node_env()["NODE_PATH"]
    assert json.loads(json.dumps(S.KNOWN_GAPS)) == S.KNOWN_GAPS and set(S.VOLATILES.values()) >= {"substitute", "leechseed"}
