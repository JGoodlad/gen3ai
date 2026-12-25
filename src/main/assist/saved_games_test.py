"""The box's half of the saved games: what it writes, what it refuses, and where it keeps it."""
import hashlib
import http.client
import json
import os
import re
import stat
import subprocess
import sys
import threading
from pathlib import Path
from typing import Any, Dict, List, Optional

import pytest

from main.assist import saved_games as G
from main.assist import service as S
from utils.paths import gen3ai_archive_dir, harvest_dir, main_models_dir, repo_path, repo_root, src_path

GAME = "0123456789abcdef0123"
HEAD = {"seq": 0, "k": "head", "t": 1, "where": "public", "side": "p1", "name": "Us Two", "rated": True, "format": "gen3ou", "team": None,
        "versions": {"addon": "t"}, "backend": "box", "joined_at_turn": 0, "settings": {}}
FIRST = ["|init|battle", "|title|Us Two vs. Opponent", "|player|p1|Us Two|102|1500", "|player|p2|Opponent|1|1480", "|", "|t:|1798000000",
         "|switch|p1a: Bob|Swampert, M|100/100", "|switch|p2a: Skarmory|Skarmory, F|100/100", "|turn|1"]


def piece(k: int, events: List[Dict[str, Any]], prev: Optional[str] = None, game: str = GAME) -> Dict[str, Any]:
    body = "".join(json.dumps(e, separators=(",", ":")) + "\n" for e in events)
    return {"v": 1, "game": game, "piece": k, "turn": k, "sha256": hashlib.sha256(body.encode()).hexdigest(), "prev": prev, "body": body}


def lines(seq: int, *ls: str) -> Dict[str, Any]:
    return {"seq": seq, "k": "in", "t": 2, "conn": 1, "lines": list(ls), "n": len(ls)}


def first() -> Dict[str, Any]:
    return piece(0, [HEAD, lines(1, *FIRST)])


def test_every_line_the_simulator_or_a_room_can_send_is_kept_or_dropped_by_name():
    """A new keyword must be classified here before a saved game can hold it (or silently lose it)."""
    schema = repo_path("src", "rust_sim", "src", "core_events", "schema.rs").read_text()
    known = set(re.findall(r'^\s+"([^"]*)" => Kw::', schema, re.M))
    assert len(known) >= 120
    from main.live.reader import ROOM_SKIP
    assert not G.KEEP & set(G.DROP)
    assert known <= G.KEEP | set(G.DROP), sorted(known - G.KEEP - set(G.DROP))
    assert ROOM_SKIP - {"init", "title"} <= set(G.DROP)
    assert "" in G.KEEP, "the bare '|' is the simulator's divider: a reader of the saved game needs it"
    assert G.KEEP - {""} <= known, "a kept keyword the simulator does not know"


def test_a_piece_is_written_once_however_often_it_is_said(tmp_path):
    sv = G.Saver(tmp_path / "games")
    a = sv.save(first())
    assert a == {"game": GAME, "piece": 0, "sha256": first()["sha256"], "next": 1}
    f = tmp_path / "games" / f"{GAME}.jsonl"
    was = f.read_bytes()
    assert sv.save(first()) == a and f.read_bytes() == was
    b = piece(1, [lines(2, "|move|p2a: Skarmory|Spikes|p1a: Bob", "|-sidestart|p1: Us Two|Spikes", "|turn|2")], prev=a["sha256"])
    assert sv.save(b)["next"] == 2
    got = G.read_game(f)
    assert [h["piece"] for h in got["pieces"]] == [0, 1] and [e["seq"] for e in got["events"]] == [0, 1, 2]
    assert got["pieces"][1]["prev"] == got["pieces"][0]["sha256"] and got["pieces"][0]["format"] == G.FORMAT and got["pieces"][0]["v"] == 1
    assert stat.S_IMODE(f.stat().st_mode) == 0o600 and stat.S_IMODE(f.parent.stat().st_mode) == 0o700


@pytest.mark.parametrize("change, code, status", [
    (lambda p: {**p, "piece": 2}, "order", 409),
    (lambda p: {**p, "prev": "0" * 64}, "chain", 409),
    (lambda p: {**p, "sha256": "0" * 64}, "hash", 400),
    (lambda p: {**p, "v": 2}, "version", 400),
    (lambda p: {**p, "game": "../x"}, "shape", 400),
])
def test_a_piece_out_of_place_is_refused_and_nothing_changes(tmp_path, change, code, status):
    sv = G.Saver(tmp_path)
    a = sv.save(first())
    was = (tmp_path / f"{GAME}.jsonl").read_bytes()
    b = piece(1, [lines(2, "|turn|2")], prev=a["sha256"])
    with pytest.raises(G.SaveError) as e:
        sv.save(change(b))
    assert (e.value.code, e.value.status) == (code, status) and (tmp_path / f"{GAME}.jsonl").read_bytes() == was
    assert sorted(p.name for p in tmp_path.iterdir()) == [f"{GAME}.jsonl"]


def test_a_different_piece_under_a_number_the_box_holds_is_refused_and_the_box_keeps_its_own(tmp_path):
    sv = G.Saver(tmp_path)
    sv.save(first())
    was = (tmp_path / f"{GAME}.jsonl").read_bytes()
    other = piece(0, [HEAD, lines(1, *FIRST, "|upkeep")])
    with pytest.raises(G.SaveError) as e:
        sv.save(other)
    assert e.value.code == "differs" and e.value.more == {"next": 1} and (tmp_path / f"{GAME}.jsonl").read_bytes() == was


@pytest.mark.parametrize("bad", [
    "|c|☆Someone|hello",                                  # chat
    "Someone is typing",                                  # a line that is not a protocol line
    "|j|☆Someone",                                        # a join
    "|inactive|Someone has 30 seconds left.",             # the timer
    "|raw|<b>Someone's rating</b>",                       # room furniture
    "|somethingnew|x",                                    # a keyword nobody classified
    "|player|p2|Someone|102|1480",                        # the other player, not replaced
    "|player|p2|Opponent|102|1480",                       # their avatar
    "|win|Someone",
    "|title|Us Two vs. Someone",
    "|-message|Someone forfeited.",
    "|-message|Opponent says hello",                      # a message that is not one of the server's own
    "|error|You are muted by Someone",
    "|rated|Tournament battle",
    "|switch|p2a: Nick|Skarmory, F|100/100",              # a typed nickname
    "|-sidestart|p2: Someone|Spikes",                     # the other SIDE under its name
    "|-curestatus|p2: Nick|tox|[msg]",                    # a benched Pokemon under its nickname
    "|-heal|p2a: Skarmory|90/100|[from] move: Wish|[wisher] Nick",
    "|-ability|p1a: Bob|Intimidate|[from] ability: Trace|[of] p2a: Nick",
    "|-message|see battle-gen3ou-1234567890",             # a room id, wherever it stands
])
def test_a_piece_that_still_names_the_other_player_is_refused_whole(tmp_path, bad):
    sv = G.Saver(tmp_path)
    with pytest.raises(G.SaveError) as e:
        sv.save(piece(0, [HEAD, lines(1, *FIRST, bad)]))
    assert (e.value.status, e.value.code) == (422, "names") and not list(tmp_path.iterdir()), "nothing of a refused piece is written"
    a = sv.save(first())
    with pytest.raises(G.SaveError) as e:
        sv.save(piece(1, [lines(2, bad)], prev=a["sha256"]))
    assert e.value.code == "names" and len(G.read_game(tmp_path / f"{GAME}.jsonl")["pieces"]) == 1


def test_what_a_replaced_game_holds_is_accepted(tmp_path):
    ok = ["|player|p2|", "|win|Opponent", "|win|Us Two", "|-message|Opponent forfeited.", "|-message|Us Two lost due to inactivity.", "|rated|", "|rated",
          "|error|[Invalid choice] Can't switch: The active Pokémon is trapped", "|error|[Unavailable choice] Can't switch: The active Pokémon is trapped",
          "|-sidestart|p2: Opponent|Spikes", "|-curestatus|p2: Skarmory|tox|[msg]", "|-heal|p2a: Skarmory|90/100|[from] move: Wish|[wisher] Skarmory",
          "|-heal|p1a: Bob|90/100|[from] move: Wish|[wisher] Bob's Aunt", "|move|p1a: p2a: Zed|Earthquake|p2a: Deoxys-Attack", "|drag|p2a: Mr. Mime|Mr. Mime, M|100/100",
          "|request|{\"rqid\":2,\"side\":{\"name\":\"Us Two\"}}", "|sentchoice|move 1", "|", "|-hint|anything the simulator says", "|faint|p2a: Skarmory"]
    sv = G.Saver(tmp_path)
    sv.save(piece(0, [HEAD, lines(1, *FIRST, *ok), {"seq": 2, "k": "out", "t": 3, "conn": 1, "text": "/choose move 1|2", "rqid": 2, "rqid_from": "text", "auto": False}]))
    assert len(G.read_game(tmp_path / f"{GAME}.jsonl")["events"]) == 3
    with pytest.raises(G.SaveError):
        sv.save(piece(1, [{"seq": 3, "k": "out", "t": 3, "text": "/msg Someone, hello"}], prev=first()["sha256"]))


def test_the_head_may_not_carry_the_room(tmp_path):
    with pytest.raises(G.SaveError) as e:
        G.Saver(tmp_path).save(piece(0, [{**HEAD, "room": "x"}, lines(1, *FIRST)]))
    assert e.value.code == "names" and "room" in e.value.message


def test_a_full_folder_refuses_and_says_so(tmp_path):
    sv = G.Saver(tmp_path, cap_gb=1e-6)                 # about a kilobyte
    with pytest.raises(G.SaveError) as e:
        sv.save(piece(0, [HEAD, lines(1, *FIRST, *["|upkeep"] * 300)]))
    assert (e.value.status, e.value.code) == (507, "full") and not list(tmp_path.iterdir())


def test_an_append_cut_short_by_a_crash_is_cut_off_and_a_damaged_file_is_never_touched(tmp_path):
    sv = G.Saver(tmp_path)
    a = sv.save(first())
    f = tmp_path / f"{GAME}.jsonl"
    whole = f.read_bytes()
    b = piece(1, [lines(2, "|turn|2")], prev=a["sha256"])
    sv.save(b)
    two = f.read_bytes()
    f.write_bytes(two[:len(whole) + 40])                 # the second piece half written
    with pytest.raises(ValueError, match="short"):
        G.read_game(f)
    assert sv.save(b)["next"] == 2 and f.read_bytes() == two
    f.write_bytes(two.replace(b"|turn|1", b"|turn|9"))   # a whole piece whose bytes are no longer the ones it names
    with pytest.raises(G.SaveError) as e:
        sv.save(piece(2, [lines(3, "|turn|3")], prev=b["sha256"]))
    assert e.value.code == "damaged" and f.read_bytes() == two.replace(b"|turn|1", b"|turn|9")


def test_a_room_id_finds_its_game_and_is_not_in_its_name(tmp_path):
    token, room = "k" * 40, "battle-gen3ou-1234567890"
    key = G.room_key(token, "public", room)
    assert re.fullmatch(r"[0-9a-f]{12}", key) and key != G.room_key("j" * 40, "public", room) != G.room_key(token, "192.168.0.80:9721", room)
    for name in (key + "00000001", key + "00000002", "f" * 20):
        (tmp_path / f"{name}.jsonl").write_text("")
    assert [p.stem for p in G.find(tmp_path, token, room)] == sorted([key + "00000001", key + "00000002"])
    assert G.find(tmp_path, token, "battle-gen3ou-1") == [] and "1234567890" not in key


def test_the_games_are_kept_outside_the_repo_the_models_and_everything_the_prober_serves(monkeypatch):
    monkeypatch.delenv("GEN3AI_ASSIST_GAMES_DIR", raising=False)
    d = G.games_dir().resolve()
    assert d == (Path.home() / ".cache" / "gen3ai" / "chrome_addon" / "owner_games").resolve()
    roots = [repo_root(), main_models_dir(), gen3ai_archive_dir(), harvest_dir()]
    for root in filter(None, roots):
        r = Path(root).resolve()
        assert r not in (d, *d.parents) and d not in r.parents, f"{d} and {r} overlap"
    for p in src_path("main", "prober").rglob("*.py"):
        text = p.read_text()
        assert "owner_games" not in text and "chrome_addon" not in text and "saved_games" not in text, f"{p}: the prober must not read the saved games"


# -- over HTTP ----------------------------------------------------------------------------------------------------------
TOKEN, ORIGIN = "s" * 40, "chrome-extension://x"


def _serve(svc: Any):
    srv = S.AssistServer(svc, host="127.0.0.1", port=0, token=TOKEN, origin=ORIGIN)
    threading.Thread(target=srv.serve_forever, daemon=True).start()

    def call(path: str, body: Any, token: Optional[str] = TOKEN) -> Any:
        c = http.client.HTTPConnection("127.0.0.1", srv.server_address[1], timeout=20)
        try:
            c.request("POST", path, json.dumps(body), {"Content-Type": "application/json", **({"Authorization": f"Bearer {token}"} if token else {})})
            r = c.getresponse()
            return r.status, json.loads(r.read())
        finally:
            c.close()
    return srv, call


def test_the_save_only_service_answers_the_one_route_and_nothing_else(tmp_path):
    srv, call = _serve(S.SaveOnly(G.Saver(tmp_path)))
    try:
        assert call("/v1/save", first()) == (200, {"game": GAME, "piece": 0, "sha256": first()["sha256"], "next": 1})
        assert call("/v1/save", first())[0] == 200 and len(G.read_game(tmp_path / f"{GAME}.jsonl")["pieces"]) == 1
        st, err = call("/v1/save", piece(2, [lines(2, "|turn|2")], prev=first()["sha256"]))
        assert st == 409 and err["error"]["code"] == "order" and err["error"]["next"] == 1
        assert call("/v1/save", first(), token=None)[0] == 401 and call("/v1/save", first(), token="x" * 40)[0] == 401
        for path in ("/v1/hello", "/v1/reader/open", "/v1/infer", "/v1/halt", "/v1/model/file", "/v1/reader/feed"):
            st, err = call(path, {})
            assert st == 404 and err["error"]["code"] == "route", path
    finally:
        srv.stop()


def test_the_record_option_refuses_outside_a_test_run():
    """``--record`` keeps the other player's name on disk: only a test run against our own bots may ask for it."""
    env = {k: v for k, v in os.environ.items() if k != "GEN3AI_ASSIST_RECORD_FOR_TEST"}
    r = subprocess.run([sys.executable, "-m", "main.assist", "--record", "/tmp/never-made-by-this-test", "--port", "9399"], capture_output=True, text=True,
                       timeout=120, env=env)
    assert r.returncode == 2 and "test runs" in r.stderr and not Path("/tmp/never-made-by-this-test").exists()
