"""The saved-game reader's line and choice handling (:mod:`main.luck.saved`); the whole file is read end to end by
``planted_integration_test.py``."""
from __future__ import annotations

import hashlib
import json

import pytest

from main.luck import saved as SV
from main.luck.game import GameError

RQ = {"active": [{"moves": [{"move": "Thunderbolt", "id": "thunderbolt"}, {"move": "Hidden Power Ice 70", "id": "hiddenpower"},
                            {"move": "Recharge", "id": "recharge"}]}],
      "side": {"name": "Me", "id": "p1", "pokemon": [
          {"ident": "p1: Zapdos", "active": True, "moves": ["thunderbolt", "hiddenpowerice"]},
          {"ident": "p1: Big Guy", "active": False, "moves": ["bodyslam"]}]}, "rqid": 7}
LINE = "|request|" + json.dumps(RQ, separators=(",", ":"))


@pytest.mark.parametrize("text,want", [
    ("/choose move 1|7", "move thunderbolt"),
    ("/choose move 2|7", "move hiddenpowerice"),
    ("/choose move thunderbolt", "move thunderbolt"),
    ("/choose move 3|7", "move 1"),
    ("/choose switch 2|7", "switch Big Guy"),
    ("/undo", None),
    ("/forfeit", None),
])
def test_a_clients_choice_becomes_the_simulators_token(text, want):
    assert SV._token(text, LINE) == want


def test_a_choice_the_request_does_not_offer_is_refused():
    with pytest.raises(GameError):
        SV._token("/choose move 9|7", LINE)


def test_lines_are_reduced_to_the_simulators_form_and_nothing_else_is_touched():
    header = ["|t:|<NORMALIZED>", "|gametype|singles", "|player|p1|Me||", "|player|p2|Opponent||", "|gen|3"]
    raw = ["|init|battle", "|title|Me vs. Opponent", "|j|☆Me", "|t:|1700000000", "|gametype|singles",
           "|player|p1|Me|lucas|1111", "|player|p2|Opponent|2|1222", "|gen|3", "|rated|", "|rule|something new",
           "|", "|t:|1700000000", "|teamsize|p1|6", "|teamsize|p2|6", "|start", "|switch|p1a: Zapdos|Zapdos|320/320",
           "|turn|1", LINE, "|inactive|Battle timer is ON", "|", "|t:|1700000011", "|sentchoice|move 1",
           "|move|p1a: Zapdos|Thunderbolt|p2a: Metagross", "|-message|Opponent forfeited.", "|win|Me"]
    got = SV.canonical_lines(raw, header)
    assert got[:5] == header and got[5] == "|teamsize|p1|6"
    assert '"rqid"' not in got[10] and got[10].startswith('|request|{"active"') and got[10].endswith("}}")
    assert got[11:] == ["|", "|t:|<NORMALIZED>", "|move|p1a: Zapdos|Thunderbolt|p2a: Metagross",
                        "|-message|Opponent forfeited.", "|win|Me"]


def test_a_game_not_saved_from_its_start_is_refused():
    with pytest.raises(GameError, match="start"):
        SV.canonical_lines(["|turn|5", "|move|p1a: A|X|p2a: B"], [])


def test_a_request_that_arrives_before_its_lines_is_put_after_them():
    early = ["|request|{\"a\":1}", "|start", "|turn|1", "|request|{\"a\":2}", "|move|x", "|turn|2"]
    assert SV.request_last(early) == ["|start", "|turn|1", "|request|{\"a\":1}", "|move|x", "|turn|2",
                                      "|request|{\"a\":2}"]
    late = ["|start", "|turn|1", "|request|{\"a\":1}", "|move|x", "|turn|2", "|request|{\"a\":2}"]
    assert SV.request_last(late) == late


def piece(events, **header) -> bytes:
    """A saved game's file of one piece holding ``events`` (the format of ``main.assist.saved_games``)."""
    body = "".join(json.dumps(e) + "\n" for e in events).encode()
    head = {"format": "gen3ai-owner-game", "v": 1, "game": "t", "piece": 0, "prev": None, "bytes": len(body),
            "sha256": hashlib.sha256(body).hexdigest(), "received": "2023-11-14T00:00:00Z", **header}
    return json.dumps(head).encode() + b"\n" + body


def test_an_unknown_version_a_damaged_file_and_a_file_without_a_head_are_refused(tmp_path):
    p = tmp_path / "g.jsonl"
    line = {"seq": 0, "k": "in", "lines": []}
    p.write_bytes(piece([line], v=2))
    with pytest.raises(GameError, match="version 2"):
        SV.load_game(str(p))
    p.write_bytes(piece([line], sha256="0" * 64))
    with pytest.raises(GameError, match="damaged"):
        SV.load_game(str(p))
    p.write_bytes(piece([line]))
    with pytest.raises(GameError, match="head"):
        SV.load_game(str(p))


def test_a_game_is_inconclusive_by_its_last_mark_or_by_our_own_note(tmp_path):
    game = "0123456789abcdef0123"
    head = {"seq": 0, "k": "head", "side": "p1", "name": "Me"}
    end = {"seq": 1, "k": "end", "result": "loss"}
    p = tmp_path / f"{game}.jsonl"

    def said(*events) -> bool:
        p.write_bytes(piece([head, end, *events], game=game))
        return SV.inconclusive(SV.load_game(str(p)))

    mark = {"seq": 2, "k": "mark", "on": "game", "mark": "inconclusive", "set": True}
    assert not said() and said(mark) and not said(mark, dict(mark, seq=3, set=False))
    (tmp_path / "game_notes.json").write_text(json.dumps({game: {"note": "a dropped connection", "ignore_result": True}}))
    assert said() and not said(dict(mark, set=False)), "the note counts only where the game carries no mark"
