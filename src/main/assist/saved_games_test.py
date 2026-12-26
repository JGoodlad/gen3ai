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


def test_the_owners_marks_follow_the_end_and_the_last_one_decides(tmp_path):
    """"Forfeit, mark inconclusive": the intent before the end, the end with how it came, the game mark after it in a piece
    of its own (the box takes pieces after an end), and a later mark that takes it back. The last game mark decides."""
    sv = G.Saver(tmp_path)
    a = sv.save(first())
    intent = {"seq": 2, "k": "mark", "t": 5, "turn": 1, "on": "leave", "state": "intent", "rqid": 2, "win": 0.31}
    end = {"seq": 3, "k": "end", "t": 6, "result": "loss", "turns": 1, "decisions": 1, "how": "forfeit", "by": "us"}
    b = sv.save(piece(1, [intent, end], prev=a["sha256"]))
    f = tmp_path / f"{GAME}.jsonl.gz"
    assert f.exists() and not G.inconclusive(G.read_game(f))
    on = {"seq": 4, "k": "mark", "t": 7, "on": "game", "mark": "inconclusive", "set": True, "by": "leave", "offered": "forfeit", "turn": 1, "win": 0.31}
    c = sv.save(piece(2, [on], prev=b["sha256"]))
    game = G.read_game(f)
    assert G.inconclusive(game) and [e["k"] for e in game["events"]][-3:] == ["mark", "end", "mark"]
    words = G.describe_turn(game, 1)
    for want in ('you pressed "Forfeit, mark inconclusive" on turn 1, win estimate 31% (stored before the forfeit was pressed)',
                 "the game ended: loss, 1 turns, 1 decisions (by a forfeit, ours)",
                 "the game is marked inconclusive by the forfeit popup's button: neither a win nor a loss (left on turn 1, win estimate 31%)"):
        assert want in words, words
    off = {**on, "seq": 5, "t": 8, "set": False, "by": "panel"}
    sv.save(piece(3, [off], prev=c["sha256"]))
    game = G.read_game(f)
    assert not G.inconclusive(game) and 'the mark "inconclusive" was removed in the after-game panel' in G.describe_turn(game, 1)
    assert G.mark_in_words({"on": "leave", "state": "void"}) == "the intent to leave is void: the game went on"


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
    assert re.fullmatch(r"[0-9a-f]{12}", key) and key != G.room_key("j" * 40, "public", room) != G.room_key(token, "192.168.1.50:9721", room)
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


def test_the_save_only_service_answers_the_save_routes_and_nothing_else(tmp_path):
    srv, call = _serve(S.SaveOnly(G.Saver(tmp_path), G.Saver(tmp_path / "tests", other=True)))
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


def _probe() -> Dict[str, Any]:
    """The body the add-on's home panel POSTs to the save route to learn whether the box takes games, and the codes it
    counts as "yes, it is there": read from the add-on's own file (``extension/checks.js``), the one place that states them."""
    js = src_path("main", "assist", "extension", "checks.js").read_text()
    body = json.loads(re.search(r"^export const SAVE_PROBE = (\{.*\});$", js, re.M).group(1))
    says = json.loads(re.search(r"^export const SAVE_PROBE_SAYS = (\[.*\]);$", js, re.M).group(1))
    return {"body": body, "says": says}


def _tree(root: Path) -> List[Any]:
    return sorted((str(p.relative_to(root)), p.stat().st_size, p.stat().st_mtime_ns) for p in root.rglob("*"))


@pytest.mark.parametrize("make", [lambda root: S.SaveOnly(G.Saver(root), G.Saver(root.parent / f"{root.name}_tests", other=True)),
                                  lambda root: S.Service("m", [], pool=S.ReaderPool(object), engine=object(), saver=G.Saver(root),
                                                         other=G.Saver(root.parent / f"{root.name}_tests", other=True))],
                         ids=["the save-only service", "the main service"])
def test_the_home_panels_save_probe_writes_nothing_and_is_told_apart_from_a_wrong_token(tmp_path, monkeypatch, make):
    """The home panel asks whether the box would take a game by POSTing a body that cannot be a piece. The route answers
    400 with a code the add-on knows, BEFORE anything is opened or written: on an empty folder nothing is created (not
    even the folder), and beside a game being saved not a byte of it changes. A wrong or missing token is another answer
    (401 ``token``), and writes nothing either. The service the owner runs is this very route, unchanged."""
    monkeypatch.setattr(S, "catalogue_key", lambda: ())
    probe = _probe()
    assert "game" not in probe["body"] and "body" not in probe["body"] and "sha256" not in probe["body"]
    empty, used = tmp_path / "never_made", tmp_path / "used"
    for root in (empty, used):
        srv, call = _serve(make(root))
        try:
            if root is used:
                assert call("/v1/save", first())[0] == 200
            before = _tree(tmp_path)
            for _ in range(3):
                st, err = call("/v1/save", probe["body"])
                assert st == 400 and err["error"]["code"] in probe["says"], err
            # told apart: the same body with a wrong token, and with none
            for token in ("x" * 40, None):
                st, err = call("/v1/save", probe["body"], token=token)
                assert (st, err["error"]["code"]) == (401, "token") and err["error"]["code"] not in probe["says"]
            assert _tree(tmp_path) == before, "the probe wrote something"
        finally:
            srv.stop()
    assert not empty.exists()
    assert [p.name for p in used.iterdir()] == [f"{GAME}.jsonl"] and len(G.read_game(used / f"{GAME}.jsonl")["pieces"]) == 1
    # and the saver itself, with no server around it: refused by its shape, before the lock, the folder or a file
    with pytest.raises(G.SaveError) as e:
        G.Saver(tmp_path / "direct").save(dict(probe["body"]))
    assert e.value.status == 400 and e.value.code in probe["says"] and not (tmp_path / "direct").exists()


def test_a_mark_written_from_the_browsers_stored_record_after_a_restart_reads_back_whole(tmp_path):
    """``js_tests/lastmark.mjs`` records one short game with the add-on's saver, "restarts" the add-on twice (a new saver
    over the same store, nothing in memory), and sets, then removes, the mark "inconclusive" from the small record the
    store keeps of an ended game (the home panel's last game). The pieces go to the box's own saver, which checks the
    chain as it writes; the file reads back whole, and the last mark decides at each stage."""
    r = subprocess.run(["node", str(src_path("main", "assist", "js_tests", "lastmark.mjs"))], capture_output=True, text=True, timeout=120)
    assert r.returncode == 0, r.stderr[-2000:]
    out = json.loads(r.stdout.splitlines()[-1])
    assert out["ok"] == [True, True] and out["held"] == [], "each mark was stored, and every piece left the browser"
    st = out["stages"]
    assert st["set"] == st["ended"] + 1 and st["removed"] == st["set"] + 1, "each mark after the end is one piece"
    sv = G.Saver(tmp_path)
    want = {st["ended"]: False, st["set"]: True, st["removed"]: False}
    for n, p in enumerate(out["pieces"], 1):
        assert sv.save(p) == {"game": p["game"], "piece": p["piece"], "sha256": p["sha256"], "next": n}
        if n in want:
            (f,) = tmp_path.iterdir()
            game = G.read_game(f)                      # (every hash and the chain verified)
            assert len(game["pieces"]) == n and G.inconclusive(game) is want[n]
    game = G.read_game(next(tmp_path.iterdir()))
    kinds = [e["k"] for e in game["events"]]
    assert kinds[-3:] == ["end", "mark", "mark"] and [e["seq"] for e in game["events"]] == list(range(len(kinds)))
    end, on, off = game["events"][-3:]
    assert (end["result"], end["how"], end["by"]) == ("loss", "forfeit", "us")
    assert {k: on[k] for k in ("on", "mark", "set", "by", "offered", "turn", "win")} == {"on": "game", "mark": "inconclusive", "set": True, "by": "panel", "offered": "forfeit", "turn": 1, "win": 0.25}
    assert off["set"] is False and "Them" not in G.read_bytes(next(tmp_path.iterdir())).decode()
    # what the browser said of the game at each stage (the home panel's line is worded from it)
    assert [x["mark"] for x in out["last"]] == [None, None, True, False] and len({x["game"] for x in out["last"]}) == 1


def test_the_record_option_refuses_outside_a_test_run():
    """``--record`` keeps the other player's name on disk: only a test run against our own bots may ask for it."""
    env = {k: v for k, v in os.environ.items() if k != "GEN3AI_ASSIST_RECORD_FOR_TEST"}
    r = subprocess.run([sys.executable, "-m", "main.assist", "--record", "/tmp/never-made-by-this-test", "--port", "9399"], capture_output=True, text=True,
                       timeout=120, env=env)
    assert r.returncode == 2 and "test runs" in r.stderr and not Path("/tmp/never-made-by-this-test").exists()


def test_a_finished_game_is_kept_gzipped_and_still_takes_what_follows_its_end(tmp_path):
    """The file stays JSON Lines with hashed pieces; once the battle is over it is gzipped whole (the standard library
    reads it), and what the owner adds later (a mark, a typed reason: reserved kinds) still appends."""
    sv = G.Saver(tmp_path)
    a = sv.save(first())
    end = piece(1, [lines(2, "|win|Us Two"), {"seq": 3, "k": "end", "t": 9, "result": "win", "turns": 1, "decisions": 0}], prev=a["sha256"])
    sv.save(end)
    assert [p.name for p in tmp_path.iterdir()] == [f"{GAME}.jsonl.gz"]
    f = tmp_path / f"{GAME}.jsonl.gz"
    import gzip
    plain = gzip.decompress(f.read_bytes())
    assert plain.count(b'"piece":') == 2 and G.read_game(f)["events"][-1]["k"] == "end" and stat.S_IMODE(f.stat().st_mode) == 0o600
    was = f.read_bytes()
    assert sv.save(end)["next"] == 2 and sv.save(first())["next"] == 2 and f.read_bytes() == was, "said again: nothing is written"
    later = piece(2, [{"seq": 4, "k": "mark", "t": 10, "rqid": 2, "value": "unsure"}, {"seq": 5, "k": "note", "t": 11, "rqid": 2, "text": "typed by the owner"}], prev=end["sha256"])
    assert sv.save(later)["next"] == 3 and [e["k"] for e in G.read_game(f)["events"]][-3:] == ["end", "mark", "note"]
    assert [p.name for p in tmp_path.iterdir()] == [f"{GAME}.jsonl.gz"]
    assert G.find(tmp_path, "k" * 40, "battle-gen3ou-1") == []


def test_a_saved_turn_reads_in_words():
    """``describe_turn`` (the base of ``python -m main.assist game ROOM --turn N`` and of later tools): what was asked, what
    the add-on answered, what the owner sent and what became of it, what happened. A choice that was not seen says so."""
    request = "|request|" + json.dumps({"rqid": 2, "active": [{"moves": [{"move": "Surf", "id": "surf"}, {"move": "Toxic", "id": "toxic", "disabled": True}]}],
                                        "side": {"name": "Us Two", "pokemon": [{"ident": "p1: Bob", "details": "Swampert, M", "condition": "300/404", "active": True},
                                                                              {"ident": "p1: Skarmory", "details": "Skarmory, F", "condition": "334/334", "active": False}]}})
    decision = {"k": "decision", "t": 7, "rqid": 2, "turn": 1, "request_seq": 2, "advice_seq": 3, "choices": [], "seen": False, "final": None, "final_text": None,
                "inferred": "move surf", "pick": "move surf", "agreed": None, "agreed_inferred": True, "pick_visible_at_choice": None, "pick_visible_ms_before_choice": None,
                "guess_first": "off"}
    seen = {**decision, "rqid": 4, "turn": 2, "choices": [{"seq": 9, "text": "/choose switch 2|4", "token": "switch Skarmory", "outcome": "stood"}], "seen": True,
            "final": "switch Skarmory", "final_text": "/choose switch 2|4", "inferred": None, "agreed": False, "agreed_inferred": None, "pick_visible_ms_before_choice": 3200,
            "panel": "minimised", "tab": "hidden"}
    events = [HEAD, lines(1, *FIRST), lines(2, request),
              {"k": "advice", "t": 5, "rqid": 2, "status": "ok", "why": None, "model": {"id": "m", "name": "X74", "sha256": "ab" * 32}, "probs": {"move surf": 0.87, "switch Skarmory": 0.11},
               "win": 0.48, "pick": "move surf"},
              lines(4, "|", "|move|p1a: Bob|Surf|p2a: Skarmory", "|-damage|p2a: Skarmory|61/100", "|move|p2a: Skarmory|Spikes|p1a: Bob", "|-sidestart|p1: Us Two|Spikes", "|upkeep", "|turn|2"),
              decision, lines(6, request.replace('"rqid": 2', '"rqid": 4')), {"k": "advice", "t": 8, "rqid": 4, "status": "unreachable", "why": "the box did not answer"},
              {"k": "screen", "t": 8, "rqid": 4, "pick_visible": False, "panel": "minimised", "tab": "hidden", "guess_first": "off", "outline": None},
              {"k": "out", "t": 9, "text": "/choose switch 2|4", "rqid": 4}, lines(9, "|", "|switch|p1a: Skarmory|Skarmory, F|334/334", "|turn|3"), seen]
    game = {"game": GAME, "pieces": [], "events": [{**e, "seq": i} for i, e in enumerate(events)]}
    assert G.turns(game) == [0, 1, 2]
    one = G.describe_turn(game, 1)
    for part in ("Turn 1", "request 2: Swampert at 300/404; moves: Surf, Toxic (disabled); bench: Skarmory 334/334",
                 "the add-on's pick: move surf 87%, switch Skarmory 11%; win estimate 48%; model X74 (sha256 abababababab)",
                 "our Bob used Surf", "their Skarmory went down to 61/100", "their Skarmory used Spikes", "-- turn 2 begins",
                 "your choice was not seen; the battle shows move surf (read from its lines, not a click)"):
        assert part in one, part
    assert "you chose" not in one, "a choice that was not seen is never said to have been made, or to agree"
    two = G.describe_turn(game, 2)
    for part in ("the add-on had no advice (unreachable): the box did not answer", "you sent: /choose switch 2|4", "choice /choose switch 2|4: stood = switch Skarmory",
                 "you chose switch Skarmory, not the add-on's pick (move surf); the pick had been on screen 3.2 s; when you chose, the tab was in the background and the panel was minimised",
                 "our pick cannot be seen (panel minimised, the tab in the background, guess first off)", "our Skarmory (Skarmory) came in at 334/334"):
        assert part in two, part
    # what was on Showdown's own buttons is said with the screen; a page that did not say (before 1.3.0) adds nothing
    assert G.outline_in_words(None) == ""
    assert G.outline_in_words(False) == "; nothing on Showdown's buttons"
    assert G.outline_in_words({"pick": "move surf", "dashed": True, "ranks": [["move surf", 1, True], ["switch Skarmory", 2, False]]}) == (
        "; on Showdown's buttons: the ring on move surf (dashed); ranks: 1 move surf (dashed), 2 switch Skarmory")
    assert G.outline_in_words({"pick": None, "dashed": False, "ranks": [["switch Skarmory", 2, False]]}) == "; on Showdown's buttons: no ring; ranks: 2 switch Skarmory"
    drawn = {**game, "events": [{**e, "outline": {"pick": "move surf", "dashed": False, "ranks": []}} if e["k"] == "screen" else e for e in game["events"]]}
    assert "guess first off); on Showdown's buttons: the ring on move surf" in G.describe_turn(drawn, 2)
    # the full panel in a tab in front is the ordinary case and is not remarked on; a game saved before these fields existed reads as before
    for more, said in (({"panel": "full", "tab": "visible"}, ""), ({"panel": None, "tab": None}, ""), ({"panel": "simple", "tab": "visible"}, "; when you chose, the panel was in its simple view"),
                       ({"panel": "full", "tab": "hidden"}, "; when you chose, the tab was in the background")):
        again = {**game, "events": [{**e, **more} if e["k"] == "decision" and e["rqid"] == 4 else e for e in game["events"]]}
        assert f"the pick had been on screen 3.2 s{said}\n" in G.describe_turn(again, 2) + "\n", more
    old = {**game, "events": [{k: v for k, v in e.items() if k not in ("panel", "tab")} if e["k"] == "decision" else e for e in game["events"] if e["k"] != "screen"]}
    assert "when you chose" not in G.describe_turn(old, 2)


# -- the look-back --------------------------------------------------------------------------------------------------------
FIXTURE = src_path("main", "assist", "testdata", "lookback_fixture.json")


def _fixture() -> Dict[str, Any]:
    return json.loads(FIXTURE.read_text())


def _fixture_on_the_box(root: Path) -> Dict[str, Any]:
    """The shared fixture's game written to ``root`` by the box's own saver, as the add-on sends it: the game up to its
    end in one piece, then each event that followed the end (the mark, the notes) in a piece of its own."""
    fx = _fixture()
    ev = fx["events"]
    end = next(i for i, e in enumerate(ev) if e["k"] == "end")
    sv, prev = G.Saver(root), None
    for k, part in enumerate([ev[:end + 1], *([e] for e in ev[end + 1:])]):
        p = piece(k, part, prev=prev, game=fx["game"])
        assert sv.save(p)["next"] == k + 1
        prev = p["sha256"]
    return fx


def test_the_boxs_look_back_copy_is_the_add_ons(tmp_path):
    """``testdata/lookback_fixture.json``: one small saved game's events and its compact look-back copy, recorded by the
    add-on's own saver (``js_tests/lookback_game.mjs``). ``js_tests/lookback.test.mjs`` holds the add-on's maker
    (``extension/lookback.js`` ``copy``) to it; this holds the box's (``saved_games.lookback``): from the events, and from
    the game read back off the disk with every hash verified."""
    fx = _fixture()
    assert G.lookback({"game": fx["game"], "events": fx["events"]}) == fx["lookback"]
    _fixture_on_the_box(tmp_path)
    (f,) = tmp_path.iterdir()
    game = G.read_game(f)
    assert game["events"] == fx["events"] and G.lookback(game) == fx["lookback"]
    copy = fx["lookback"]
    # by hand: a step is a CHOICE (the replacement inside turn 2 is one), each with the last data the panel was drawn from
    assert [(s["rqid"], s["turn"]) for s in copy["steps"]] == [(2, 1), (4, 2), (5, 2), (7, 3), (9, 4), (11, 5)]
    assert copy["steps"][0]["shown"]["pick"][0]["p"] == 0.5 and copy["steps"][3]["shown"] is None
    assert copy["steps"][3]["advice"] == {"status": "unreachable", "why": "the box at http://box.example:9371 did not answer (timeout)",
                                          "win": None, "pick": None, "net_pick": None, "probs": None}
    # never the network's raw arrays, the reader's row or a request; and a reload's lines are not there a second time
    text = json.dumps(copy)
    assert '"b64"' in json.dumps(fx["events"]) and '"b64"' not in text and "|request|" not in text and '"frame"' not in text
    assert sum(ln == "|init|battle" for s in copy["steps"] for ln in s["lines"]) == 0
    # the owner's typed notes: after the end, the last one of a request counts, an empty one withdraws
    assert [e["k"] for e in game["events"]][-6:] == ["end", "mark", "note", "note", "note", "note"]
    assert {rqid: e["text"] for rqid, e in G.notes(game).items()} == {4: "Ice Beam for the freeze: Surf does not KO either"}
    said = G.describe_turn(game, 2)
    assert "your reason for the choice of request 4 (turn 2): 'Ice Beam for the freeze: Surf does not KO either'" in said
    assert "you withdrew your answer on the choice of request 9 (turn 4) to the question 'Why did you stay in on turn 4?'" in G.describe_turn(game, 4)


def _main_service(root: Path) -> Any:
    return S.Service("m", [], pool=S.ReaderPool(object), engine=object(), saver=G.Saver(root))


def test_the_read_route_answers_one_of_the_owners_own_games_by_its_id_and_reaches_nothing_else(tmp_path, monkeypatch):
    """``/v1/game`` on the main service: the token as every route, the id exactly 20 hex digits, the file read through
    ``read_game`` from the games folder. A wrong token is 401; an id that is not one, or a path, is refused by its shape
    before a file is looked for; a game that is not there is 404; and the route writes nothing. The save-only service
    does not answer it."""
    monkeypatch.setattr(S, "catalogue_key", lambda: ())
    root = tmp_path / "games"
    fx = _fixture_on_the_box(root)
    gid = fx["game"]
    # (what a path trick would reach, were the id ever used as a path: a game's file one folder up, and a plain file)
    outside = tmp_path / f"{'a' * 20}.jsonl"
    outside.write_bytes((root / f"{gid}.jsonl.gz").read_bytes())
    (tmp_path / "x").write_text("not a game")
    srv, call = _serve(_main_service(root))
    try:
        before = _tree(tmp_path)
        assert call("/v1/game", {"game": gid}) == (200, {"game": gid, "lookback": fx["lookback"], "ask": None, "review": None})
        for token in ("x" * 40, None):
            st, err = call("/v1/game", {"game": gid}, token=token)
            assert (st, err["error"]["code"]) == (401, "token") and "lookback" not in err
        for bad in ("../x", f"../{'a' * 20}", f"{gid}/../{gid}", f"/{gid}", f"{gid}.jsonl.gz", gid.upper(), gid[:19], gid + "0", gid + "\n", " " + gid,
                    "g" * 20, "", None, 7, [gid], {"id": gid}, str(root / gid)):
            st, err = call("/v1/game", {"game": bad})
            assert (st, err["error"]["code"]) == (400, "bad_request"), bad
        assert call("/v1/game", {})[0] == 400
        st, err = call("/v1/game", {"game": "a" * 20})           # a well-formed id of a game this folder does not hold
        assert (st, err["error"]["code"]) == (404, "no_game")
        assert _tree(tmp_path) == before, "the read route wrote something"
        # a game still being played (not gzipped yet) is the owner's own too
        assert G.Saver(root).save(first())["next"] == 1
        st, body = call("/v1/game", {"game": GAME})
        assert st == 200 and body["lookback"]["steps"] == [] and body["lookback"]["end"] is None and body["ask"] is None
    finally:
        srv.stop()
    srv, call = _serve(S.SaveOnly(G.Saver(root)))
    try:
        st, err = call("/v1/game", {"game": gid})
        assert (st, err["error"]["code"]) == (404, "route"), "the save-only service has the one route"
    finally:
        srv.stop()


def test_the_boxs_one_question_is_passed_on_when_its_file_is_well_formed_and_ignored_when_not(tmp_path, monkeypatch):
    """``<game id>.ask.json`` beside the game's file: exactly ``{"id", "rqid", "text"}``. The route passes that object on
    and nothing else of the file; a file that is missing, unreadable, too large or shaped otherwise is no question, and
    never fails the route."""
    monkeypatch.setattr(S, "catalogue_key", lambda: ())
    fx = _fixture_on_the_box(tmp_path)
    gid = fx["game"]
    f = tmp_path / f"{gid}.ask.json"
    good = {"id": f"{gid}-t4", "rqid": 9, "text": "Why did you stay in on turn 4?"}
    srv, call = _serve(_main_service(tmp_path))
    try:
        ask = lambda: call("/v1/game", {"game": gid})                                   # noqa: E731
        f.write_text(json.dumps(good))
        assert ask() == (200, {"game": gid, "lookback": fx["lookback"], "ask": good, "review": None})
        # the box's written review comes with it, from beside the games folder (an invented one: a real one is in no test)
        summaries = tmp_path.parent / "insights" / "summaries"
        summaries.mkdir(parents=True)
        (summaries / f"{gid}.txt").write_text("An invented review.\nIts second line.\n")
        assert ask() == (200, {"game": gid, "lookback": fx["lookback"], "ask": good, "review": "An invented review.\nIts second line."})
        assert call("/v1/game", {"game": gid}, token="x" * 40)[0] == 401, "never without the token"
        (summaries / f"{gid}.txt").unlink()
        f.write_text(json.dumps(good, indent=2) + "\n")
        assert ask()[1]["ask"] == good
        for bad in (json.dumps({**good, "more": 1}), json.dumps({"id": good["id"], "rqid": 9}), json.dumps({**good, "id": "Not An Id"}), json.dumps({**good, "id": "x" * 41}),
                    json.dumps({**good, "rqid": "9"}), json.dumps({**good, "rqid": True}), json.dumps({**good, "text": ""}), json.dumps({**good, "text": "x" * 301}),
                    json.dumps([good]), json.dumps("a question"), "{not json", "", json.dumps({**good, "text": "x" * 200}) + " " * 5000):
            f.write_text(bad)
            st, body = ask()
            assert st == 200 and body["ask"] is None and body["lookback"] == fx["lookback"], bad[:60]
        f.unlink()
        f.mkdir()                                                                      # (not a file at all)
        assert ask()[1]["ask"] is None
        f.rmdir()
        assert ask()[1]["ask"] is None
        # another game's question is not this game's
        (tmp_path / f"{'b' * 20}.ask.json").write_text(json.dumps(good))
        assert ask()[1]["ask"] is None
    finally:
        srv.stop()
    assert G.read_ask(tmp_path, "../" + gid) is None and G.game_file(tmp_path, "../" + gid) is None


def test_the_look_back_is_given_the_box_s_review_of_the_game_when_there_is_one(tmp_path):
    """``insights/summaries/<game id>.txt`` beside the games folder: plain text, at most 6,000 characters, cut at the end of
    a line; nothing else is a review, and nothing about it is ever an error."""
    root = tmp_path / "owner_games"
    root.mkdir()
    gid = "0123456789abcdef0123"
    assert G.read_review(root, gid) is None                              # no folder at all
    folder = tmp_path / "insights" / "summaries"
    folder.mkdir(parents=True)
    f = folder / f"{gid}.txt"
    assert G.read_review(root, gid) is None
    f.write_text("The game turned on turn 9.\n\nNext time: Surf (≈ 12 points).\n", encoding="utf-8")
    assert G.read_review(root, gid) == "The game turned on turn 9.\n\nNext time: Surf (≈ 12 points)."
    for bad in (b"", b" \n ", b"\xff\xfe not text"):
        f.write_bytes(bad)
        assert G.read_review(root, gid) is None
    for line in ("a line of the review\n", "≈ une ligne très longue ≈\n"):
        for n in (1000, 5000):
            f.write_text(line * n, encoding="utf-8")
            got = G.read_review(root, gid)
            assert len(got) <= G.REVIEW_MAX and got.endswith("(cut here: the whole review is on the box)")
            assert set(got.split("\n")[:-1]) == {line.strip()}, "cut at the end of a line"
    f.write_text("x" * 6000)
    assert G.read_review(root, gid) == "x" * 6000
    f.write_text("x" * 6001)
    assert len(G.read_review(root, gid)) == 6000
    f.unlink()
    f.mkdir()
    assert G.read_review(root, gid) is None
    (folder / "x.txt").write_text("another file")
    assert G.read_review(root, "../summaries/x") is None and G.read_review(root, "x") is None


# -- where a game was played: the owner's folder and the test games' folder (add-on 1.4.1) ------------------------------
SHOWDOWN = {"page": "play.pokemonshowdown.com", "server": "sim3.psim.us"}
BENCH = {"page": "localhost--9745.psim.us", "server": "localhost"}
#: What the 1.2.2 box (fd8172ee8, the service the owner runs today) takes as a head's keys: it refuses any other.
HEAD_KEYS_122 = frozenset({"seq", "k", "t", "v", "model", "where", "side", "name", "rated", "format", "team", "versions", "backend",
                           "joined_at_turn", "settings", "rejoin"})


def headed(where: str = "public", hosts: Optional[Dict[str, Any]] = None, game: str = GAME) -> Dict[str, Any]:
    """A game's first piece, its head from an add-on before 1.4.1 (no hosts) or from 1.4.1 (``settings.hosts``)."""
    head = {**HEAD, "where": where, "settings": {"simple": False, **({"hosts": hosts} if hosts is not None else {})}}
    return piece(0, [head, lines(1, *FIRST)], game=game)


def test_showdowns_hosts_are_one_list_read_by_the_add_on_and_the_box_alike():
    """The list lives once (``saved_games.SHOWDOWN_HOSTS``, with its source and date); ``tables.json`` carries it to the add-on,
    which decides from it what is saved as the owner's. They must be the same list, or one side would save what the other refuses."""
    t = json.loads(src_path("main", "assist", "extension", "tables.json").read_text())
    assert t["save"]["hosts"] == {k: list(v) for k, v in G.SHOWDOWN_HOSTS.items()} == {"page": ["play.pokemonshowdown.com"], "server": ["sim3.psim.us"]}
    src = src_path("main", "assist", "saved_games.py").read_text()
    assert "https://play.pokemonshowdown.com/config/config.js" in src and "2026-12-25" in src
    # the new head fields sit inside `settings`: the box keeps no new head key, so the 1.2.2 box takes a 1.4.1 real game
    assert G.HEAD_KEYS == HEAD_KEYS_122
    js = src_path("main", "assist", "extension", "save.js").read_text()
    assert "settings: { ...(f.settings || {}), hosts }" in js


def test_the_owners_folder_takes_a_new_game_only_when_its_head_says_showdown(tmp_path):
    """A NEW game's first piece: an old-style head (no hosts) with ``where: "public"``, or a 1.4.1 head with both of Showdown's
    hosts. Anything else is refused, nothing written: unlisted hosts even when it says public, no hosts and not public,
    one host alone, hosts that are not host names."""
    assert G.Saver(tmp_path / "owner").save(headed("public", game="a" * 20))["next"] == 1, "an old-style public head"
    assert G.Saver(tmp_path / "owner").save(headed("public", SHOWDOWN, game="b" * 20))["next"] == 1, "a 1.4.1 head on Showdown"
    bad = [("unlisted hosts saying public", "public", BENCH, "not_showdown"), ("not public, no hosts", "demo", None, "not_showdown"),
           ("local, no hosts", "local", None, "not_showdown"), ("the page alone", "public", {"page": SHOWDOWN["page"], "server": "sim4.psim.us"}, "not_showdown"),
           ("the server alone", "public", {"page": "someserver.psim.us", "server": SHOWDOWN["server"]}, "not_showdown"),
           ("unknown page", "public", {"page": None, "server": SHOWDOWN["server"]}, "not_showdown"),
           ("a port", "public", {"page": "play.pokemonshowdown.com:443", "server": "sim3.psim.us"}, "hosts"),
           ("a path", "public", {"page": "play.pokemonshowdown.com/x", "server": "sim3.psim.us"}, "hosts"),
           ("more than two", "public", {**SHOWDOWN, "room": "x"}, "hosts"), ("not a dict", "public", "play.pokemonshowdown.com", "hosts")]
    for what, where, hosts, code in bad:
        before = sorted(p.name for p in (tmp_path / "owner").iterdir())
        with pytest.raises(G.SaveError) as e:
            G.Saver(tmp_path / "owner").save(headed(where, hosts, game="c" * 20))
        assert (e.value.status, e.value.code) == (422, code), what
        assert sorted(p.name for p in (tmp_path / "owner").iterdir()) == before, f"{what}: something was written"
    with pytest.raises(G.SaveError) as e:
        G.Saver(tmp_path / "never").save(headed("local", BENCH))
    assert e.value.code == "not_showdown" and "page localhost--9745.psim.us, server localhost" in e.value.message and not (tmp_path / "never").exists()


def test_nothing_changes_for_a_game_already_in_the_owners_folder(tmp_path):
    """Only a NEW game is asked where it was played: a game the folder holds goes on as before (an old one carries no hosts;
    a later head, after a reload, is a piece after the first)."""
    sv = G.Saver(tmp_path)
    a = sv.save(headed("public"))
    rejoin = {**HEAD, "seq": 2, "rejoin": True, "where": "local", "settings": {"hosts": BENCH}}
    b = piece(1, [rejoin, lines(3, "|turn|2")], prev=a["sha256"])
    assert sv.save(b)["next"] == 2 and len(G.read_game(tmp_path / f"{GAME}.jsonl")["pieces"]) == 2


def test_test_games_go_to_a_folder_of_their_own_and_never_a_game_on_showdown(tmp_path, monkeypatch):
    """``/v1/save/other``: its own folder (``GEN3AI_ASSIST_OTHER_GAMES_DIR``, by default ``bench_games`` beside the owner's),
    never the owner's; it refuses a game on Showdown, new style or old, so that a real game cannot end up with the tests."""
    monkeypatch.delenv("GEN3AI_ASSIST_OTHER_GAMES_DIR", raising=False)
    assert G.other_games_dir() == Path.home() / ".cache" / "gen3ai" / "chrome_addon" / "bench_games" != G.games_dir()
    monkeypatch.setenv("GEN3AI_ASSIST_OTHER_GAMES_DIR", str(tmp_path / "tests"))
    monkeypatch.setenv("GEN3AI_ASSIST_GAMES_DIR", str(tmp_path / "owner"))
    other = G.Saver(other=True)
    assert other.root == tmp_path / "tests" and G.Saver().root == tmp_path / "owner"
    for where, hosts, game in (("local", BENCH, "1" * 20), ("other", {"page": "someserver.psim.us", "server": "someserver.example"}, "2" * 20),
                               ("demo", None, "3" * 20), ("public", {"page": SHOWDOWN["page"], "server": "sim4.psim.us"}, "4" * 20)):
        assert other.save(headed(where, hosts, game=game))["next"] == 1
    assert sorted(p.stem for p in (tmp_path / "tests").iterdir()) == ["1" * 20, "2" * 20, "3" * 20, "4" * 20]
    for where, hosts in (("public", SHOWDOWN), ("public", None)):
        with pytest.raises(G.SaveError) as e:
            other.save(headed(where, hosts, game="5" * 20))
        assert (e.value.status, e.value.code) == (422, "showdown")
    assert not (tmp_path / "owner").exists(), "the test games' saver wrote into the owner's folder"
    with pytest.raises(ValueError):
        S.save_routes(G.Saver(tmp_path / "same"), G.Saver(tmp_path / "same", other=True))
    with pytest.raises(ValueError):
        S.save_routes(G.Saver(tmp_path / "a", other=True), G.Saver(tmp_path / "b", other=True))


@pytest.mark.parametrize("make", [lambda o, t: S.SaveOnly(G.Saver(o), G.Saver(t, other=True)),
                                  lambda o, t: S.Service("m", [], pool=S.ReaderPool(object), engine=object(), saver=G.Saver(o), other=G.Saver(t, other=True))],
                         ids=["the save-only service", "the main service"])
def test_both_services_have_the_two_save_routes_each_into_its_own_folder(tmp_path, monkeypatch, make):
    """The owner's separate save-only process gets the same two routes as the main service (a test game from the Mac then
    lands with the tests on whichever answers first, and a real game cannot be sent anywhere but the owner's folder)."""
    monkeypatch.setattr(S, "catalogue_key", lambda: ())
    owner, tests = tmp_path / "owner", tmp_path / "tests"
    srv, call = _serve(make(owner, tests))
    try:
        assert call("/v1/save/other", headed("local", BENCH, game="1" * 20))[0] == 200
        st, err = call("/v1/save", headed("local", BENCH, game="2" * 20))
        assert (st, err["error"]["code"]) == (422, "not_showdown")
        st, err = call("/v1/save/other", headed("public", SHOWDOWN, game="3" * 20))
        assert (st, err["error"]["code"]) == (422, "showdown")
        assert call("/v1/save", headed("public", SHOWDOWN, game="4" * 20))[0] == 200
        assert [p.stem for p in owner.iterdir()] == ["4" * 20] and [p.stem for p in tests.iterdir()] == ["1" * 20]
        # the home panel's probe of the test games' route: "there", and nothing written
        before = _tree(tmp_path)
        st, err = call("/v1/save/other", _probe()["body"])
        assert st == 400 and err["error"]["code"] in _probe()["says"] and _tree(tmp_path) == before
        st, err = call("/v1/save/others", {})
        assert (st, err["error"]["code"]) == (404, "route")
    finally:
        srv.stop()
