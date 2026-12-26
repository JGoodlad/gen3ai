"""``python -m main.assist.games``: what it says of games this file writes itself, in the add-on's format, through its saver."""
import base64
import inspect
import json
import re
import subprocess
from pathlib import Path
from typing import Any, Dict, List, Optional

import numpy as np
import pytest

from agents.gen3_data import abilities, items, species
from agents.observation import constants as C
from agents.observation.gen3_effects import VOLATILE_SLOTS
from agents.observation.types import TypeEncoder
from main.assist import choice_rules as R
from main.assist import games as V
from main.assist import saved_games as G
from utils.paths import repo_path, repo_root

GAME, OTHER = "0123456789abcdef0123", "aa23456789abcdef0123"
STATUS = ["", "BRN", "PAR", "SLP", "FRZ", "PSN", "TOX"]
MOVES = ["Thunderbolt", "Thunder Wave", "Toxic", "Leech Seed"]


NOW, OLD, GONE = "a" * 40, "b" * 40, "c" * 40


@pytest.fixture(autouse=True)
def readers(monkeypatch: Any) -> None:
    """Three commits a game may name: one with this checkout's layout, one whose temporary states stood in another order,
    and one this repo does not hold."""
    now = R._code(repo_path(*R.LAYOUT.split("/")).read_text())
    old = now.replace('"taunt", "torment"', '"torment", "taunt"')
    assert old != now
    monkeypatch.setattr(R, "_layout_at", {NOW: now, OLD: old}.get)


def mon(name: str, hp: int = 100, status: str = "", ability: str = "", states: Any = (), rested: bool = False, item: str = "") -> Dict[str, Any]:
    return {"name": name, "hp": hp, "status": status, "ability": ability, "states": states, "rested": rested, "item": item}


def row(ours: List[Dict[str, Any]], theirs: List[Dict[str, Any]], safeguard: bool = False) -> str:
    """The network's input row for a position (the first of each side is in), as far as the rules read it."""
    enc = R._encoder()
    v = np.zeros(enc.get_layout()["total_dim"], dtype="<f4")
    for start, team in ((C.OFFSET_OUR_TEAM, ours), (C.OFFSET_OPP_TEAM, theirs)):
        for i, m in enumerate(team):
            s = v[start + i * C.POKEMON_FULL_DIM:]
            d = species.get(m["name"].lower())
            s[C.POKEMON_SPECIES_OFFSET] = d.num
            s[C.POKEMON_TYPES_OFFSET:C.POKEMON_TYPES_OFFSET + len(d.types)] = [TypeEncoder.TYPE_TO_IDX[t] for t in d.types]
            if m["ability"]:
                s[C.POKEMON_ABILITIES_OFFSET] = abilities.get(m["ability"]).num
                s[C.POKEMON_ABILITIES_OFFSET + C.ABILITY_SLOT_DIM + C.ABILITY_DOMINANCE_DIM] = 1
            if m["item"]:
                s[C.POKEMON_ITEMS_OFFSET:C.POKEMON_ITEMS_OFFSET + 2] = [items.get(m["item"]).num, 1]
            s[C.POKEMON_CONDITION_OFFSET + STATUS.index(m["status"])] = 1
            s[C.POKEMON_HP_OFFSET] = m["hp"] / 100
            s[C.POKEMON_SLEEP_BELIEF_OFFSET] = m["rested"]
            s[C.POKEMON_ACTIVE_OFFSET] = i == 0
    for k, m in enumerate((ours[0], theirs[0])):
        for st in m["states"]:
            v[C.OFFSET_CONTEXT + k * C.ACTIVE_CONTEXT_DIM + C.BOOSTS_DIM + VOLATILE_SLOTS.index(st)] = 1
    if safeguard:
        at = enc.global_env_encoder.get_layout()["screens"]["offset"]
        v[C.OFFSET_GLOBAL + at + 5] = 1                      # reflect, light screen, safeguard, mist; ours then theirs
        assert enc.describe_vector(v)["world"]["opp_safeguard"]
    return base64.b64encode(v.tobytes()).decode()


def into(who: str, active: bool, **kinds: Any) -> Dict[str, Any]:
    """The calculation's answer for our moves into one of their Pokemon; a move not named does damage or is a status move."""
    ms = []
    for name in MOVES:
        mid = G.to_id(name)
        m = {"id": mid, "name": name, "kind": "damage" if mid == "thunderbolt" else "status", "range": {"pct": [20, 30] if mid == "thunderbolt" else [0, 0]}, "ko": {"one": 0}}
        ms.append({**m, **kinds.get(mid, {})})
    return {"to": who, "active": active, "moves": ms}


class Game:
    """Writes a game turn by turn, a piece at a time, as the add-on sends it."""

    def __init__(self, root: Path, game: str = GAME, where: str = "public", t: int = 1_798_000_000_000, backend: str = "box", box: str = NOW, own: str = NOW) -> None:
        self.saver, self.game, self.t, self.seq, self.piece, self.prev, self.rqid = G.Saver(root, other=where != "public"), game, t, 0, 0, None, 0
        self.ev: List[Dict[str, Any]] = []
        self.add("head", v=1, where=where, side="p1", name="Us Two", rated=True, format="gen3ou", team=None, model={"id": "m", "name": "M1", "sha256": "ab" * 32},
                 versions={"addon": "9.9", "box_reader_build": box, "commit": own}, backend=backend, joined_at_turn=0, settings={})
        self.lines("|t:|1798000000", "|switch|p1a: Zapdos|Zapdos|100/100", "|switch|p2a: Swampert|Swampert|100/100", "|turn|1")
        self.turn = 1

    def add(self, k: str, **f: Any) -> int:
        self.ev.append({"seq": self.seq, "k": k, "t": self.t + self.seq, **f})
        self.seq += 1
        return self.seq - 1

    def lines(self, *ls: str) -> int:
        return self.add("in", conn=1, lines=list(ls), n=len(ls))

    def ask(self, pick: str, win: float, theirs: Dict[str, Any], calc: Any = None, intent: Any = (), probs: Any = None, active: Any = None, bench: Any = (),
            safeguard: bool = False, us: Any = None, frame: Optional[str] = None, **advice: Any) -> None:
        us, self.rqid = us or mon("Zapdos"), self.rqid + 2
        ours = [us, mon("Skarmory")]
        request = {"rqid": self.rqid, "active": [{"moves": [{"move": m, "id": G.to_id(m), "pp": 9} for m in MOVES], **(active or {})}],
                   "side": {"id": "p1", "pokemon": [{"ident": f"p1: {m['name']}", "details": m["name"], "condition": f"{m['hp'] * 3}/300" + (f" {m['status'].lower()}" if m["status"] else ""),
                                                     "active": m is us} for m in ours]}}
        self.asked = self.lines("|request|" + json.dumps(request))
        self.pick = pick
        self.add("advice", rqid=self.rqid, status="ok", why=None, model={"id": "m", "name": "M1", "sha256": "ab" * 32}, probs=probs or {pick: 0.9}, win=win, pick=pick, ms=1, **advice,
                 frame={"b64": frame or row(ours, [theirs, *bench], safeguard), "mask": [], "tokens": {}, "turn": self.turn, "rqid": self.rqid, "n": 0})
        out = calc if isinstance(calc, list) else [into(G.to_id(theirs["name"]), True, **(calc or {}))]
        self.add("shown", rqid=self.rqid, view={"intent": [{"kind": k, "id": i, "label": lab, "p": p} for k, i, lab, p in intent], "calc": {
            "them": [{"id": G.to_id(theirs["name"]), "active": True, "hp_pct": theirs["hp"], "status": theirs["status"].lower() or None}], "out": out, "in": []}})

    def play(self, choice: Optional[str], *then: str, inferred: Optional[str] = None, refused: Any = None, visible: bool = True, **more: Any) -> None:
        choices = []
        if refused:
            choices.append({"seq": self.add("out", conn=1, text="/choose switch 2", rqid=self.rqid, auto=False), "text": "/choose switch 2", "token": refused[0], "outcome": "refused"})
            self.lines(f"|error|{refused[1]}")
        if choice:
            choices.append({"seq": self.add("out", conn=1, text="/choose move 1", rqid=self.rqid, auto=False), "text": "/choose move 1", "token": choice, "outcome": "stood"})
        self.lines("|", *then, "|upkeep", f"|turn|{self.turn + 1}")
        self.add("decision", rqid=self.rqid, turn=self.turn, request_seq=self.asked, advice_seq=self.asked + 1, choices=choices, seen=bool(choice), final=choice,
                 final_text=choice and "/choose move 1", inferred=inferred, pick=self.pick, agreed=(choice == self.pick) if choice else None, agreed_inferred=None,
                 pick_visible_at_choice=visible, pick_visible_ms_before_choice=1500 if visible else 0, guess_first="off", outline=None, **more)
        self.turn += 1
        self.send()

    def end(self, result: str = "win") -> None:
        self.add("end", result=result, turns=self.turn, decisions=1)
        self.send()

    def body(self) -> Dict[str, Any]:
        import hashlib
        body = "".join(json.dumps(e, separators=(",", ":")) + "\n" for e in self.ev)
        return {"v": 1, "game": self.game, "piece": self.piece, "turn": self.turn, "sha256": hashlib.sha256(body.encode()).hexdigest(), "prev": self.prev, "body": body}

    def send(self) -> None:
        b = self.body()
        self.saver.save(b)
        self.prev, self.piece, self.ev = b["sha256"], self.piece + 1, []


def ask(capsys: Any, *argv: Any) -> str:
    assert V.main([str(x) for x in argv]) == 0
    return capsys.readouterr().out


def checked(tmp_path: Path, capsys: Any) -> Dict[str, Any]:
    return json.loads(ask(capsys, "check", "last", "--dir", tmp_path, "--json"))[0]


def test_a_game_in_words_and_the_filters(tmp_path, capsys):
    g = Game(tmp_path)
    g.ask("move thunderbolt", 0.60, mon("Skarmory"), intent=[("switch", "swampert", "Switch to Swampert", 0.7), ("move", "spikes", "Spikes", 0.3)],
          probs={"move thunderbolt": 0.8, "move toxic": 0.2})
    g.play("move toxic", "|move|p2a: Skarmory|Protect|p2a: Skarmory", "|move|p1a: Zapdos|Toxic|p2a: Skarmory", "|-activate|p2a: Skarmory|Protect", visible=False)
    g.ask("move thunderbolt", 0.42, mon("Swampert", 55, "PAR"))
    g.play("move thunderbolt", "|move|p1a: Zapdos|Thunderbolt|p2a: Swampert", "|-miss|p1a: Zapdos", "|cant|p2a: Swampert|par")
    g.ask("move thunderbolt", 0.45, mon("Swampert", 55, "PAR"))
    g.play(None, "|switch|p2a: Skarmory|Skarmory|100/100", "|move|p1a: Zapdos|Thunderbolt|p2a: Skarmory", inferred="move thunderbolt")
    g.add("mark", on="decision", rqid=2, turn=1, mark="unsure", token="move toxic")
    g.add("mark", on="decision", rqid=2, turn=1, mark="testing", token="move toxic")
    g.add("mark", on="leave", state="void", rqid=2, turn=1, win=0.6)
    g.end()
    listed = ask(capsys, "--dir", tmp_path)
    assert GAME in listed and "finished" in listed and "win" in listed and "1 overrides of 3 (pick on screen for 0), 1 not seen" in listed and "M1 (abababab), add-on 9.9" in listed
    said = ask(capsys, "show", "last", "--dir", tmp_path)
    for part in ("Turn 1: our Zapdos 100% against their Skarmory 100%", "our pick: move thunderbolt 80%",
                 "you: move toxic (the model gave it 20%); our pick had been on screen 0.0 s (not on screen when you chose)", "your mark: testing",
                 "what became of it: it was stopped by Protect", "them: expected Switch to Swampert 70%; they used Protect", "win estimate 60%, then 42% (-18 points)",
                 "their Swampert 55% (par)", "you: move thunderbolt, the same; our pick had been on screen 1.5 s", "they could not move (par)",
                 "your choice was not seen; the battle shows move thunderbolt", "they switched to Skarmory", "the game ended: win"):
        assert part in said, part
    assert "unsure" not in said, "the last mark counts"

    def turns(*f: Any) -> List[int]:
        return [d["turn"] for d in json.loads(ask(capsys, "show", GAME[:6], "--json", "--dir", tmp_path, *f))["shown"]]
    assert turns() == [1, 2, 3] and turns("--overrides") == [1] and turns("--unseen") == [3] and turns("--failed") == [1], "a miss is luck, not a failure"
    assert turns("--swings", 18) == [1] and turns("--swings", 3) == [1, 2] and turns("--turn", 2) == [2] and turns("--turns", "2-3") == [2, 3] and turns("--overrides", "--unseen") == []
    assert "-- turn 2 begins" in ask(capsys, "show", "last", "--turn", 1, "--lines", "--dir", tmp_path)


def test_a_game_still_being_written_is_read_as_far_as_it_is_whole_and_nothing_is_touched(tmp_path, capsys):
    g = Game(tmp_path)
    g.ask("move thunderbolt", 0.6, mon("Skarmory"))
    g.play("move thunderbolt", "|move|p1a: Zapdos|Thunderbolt|p2a: Skarmory")
    g.ask("move toxic", 0.5, mon("Skarmory"))
    g.add("out", conn=1, text="/choose move 3", rqid=g.rqid, auto=False)
    f = tmp_path / f"{GAME}.jsonl"
    b = g.body()
    whole = f.read_bytes()
    g.send()
    two = f.read_bytes()
    for cut in (len(whole) + 5, len(two) - 40):              # the header half written, the events half written
        f.write_bytes(two[:cut])
        was = (f.read_bytes(), f.stat().st_mtime_ns, sorted(p.name for p in tmp_path.iterdir()))
        said = ask(capsys, "show", "live", "--dir", tmp_path)
        assert "live" in said and "Turn 1" in said and "Turn 2" not in said and "damaged" not in said.lower()
        assert was == (f.read_bytes(), f.stat().st_mtime_ns, sorted(p.name for p in tmp_path.iterdir()))
    f.write_bytes(two)
    assert "you: /choose move 3, sent; the turn has not been saved yet" in ask(capsys, "show", "live", "--dir", tmp_path) and b["piece"] == 1
    f.write_bytes(two.replace(b'"received":"20', b'"received":"19'))      # heard from long ago
    assert V.main(["show", "live", "--dir", str(tmp_path)]) == 1
    assert "unfinished" in ask(capsys, "--dir", tmp_path)
    f.write_bytes(two.replace(b"/choose move 3", b"/choose move 4"))      # whole, and not the bytes its hash names
    assert "DAMAGED" in ask(capsys, "--dir", tmp_path) and "Turn 1" in ask(capsys, "show", "last", "--dir", tmp_path)
    f.write_bytes(b'{"piece":0')
    assert "0 turns" in ask(capsys, "--dir", tmp_path)


def test_a_game_that_is_gzipped_between_the_listing_and_the_reading_is_found(tmp_path):
    g = Game(tmp_path)
    g.end()
    assert V.read(tmp_path / f"{GAME}.jsonl")["state"] == "finished"


def test_games_on_our_own_servers_and_listed_ones_are_left_out_unless_asked_for(tmp_path, capsys):
    # (a demo game in the owner's folder is one saved before 1.4.1; since then the box puts them in a folder of their own)
    for i, (gid, where) in enumerate(((GAME, "public"), (OTHER, "demo"), ("b" * 20, "local"), ("c" * 20, "public"))):
        Game(tmp_path, gid, where, t=1_798_000_000_000 + i * 60_000).end()
    (tmp_path / "battle-gen3ou-1.log").write_text("not ours")
    (tmp_path / V.NOT_THE_OWNERS).write_text(f"# made by a test\n{'c' * 20}  # partly at random\n")

    def ids(*f: str) -> List[str]:
        return [s["game"] for s in json.loads(ask(capsys, "list", "--json", "--dir", tmp_path, *f))["games"]]
    assert ids() == [GAME] and ids("--include-demo") == ["b" * 20, OTHER, GAME], "newest first"
    assert OTHER in ask(capsys, "show", OTHER, "--dir", tmp_path) and "c" * 20 in ask(capsys, "show", "cccc", "--dir", tmp_path), "a named game is always shown"
    assert V.main(["show", "ffff", "--dir", str(tmp_path)]) == 1


def test_a_forfeit_is_its_own_ending_and_a_note_about_a_game_is_read(tmp_path, capsys):
    for gid, said, won in ((GAME, "Us Two forfeited.", "Opponent"), (OTHER, "Opponent forfeited.", "Us Two"), ("b" * 20, "Us Two lost due to inactivity.", "Opponent")):
        g = Game(tmp_path, gid)
        g.ask("move toxic", 0.5, mon("Swampert"))
        if gid == GAME:
            g.add("out", conn=1, text="/forfeit", rqid=None, auto=False)
        g.lines(f"|-message|{said}", f"|win|{won}")
        g.play(None)
        g.end("win" if won == "Us Two" else "loss")
    rows = {s["game"]: s for s in json.loads(ask(capsys, "list", "--json", "--dir", tmp_path))["games"]}
    assert [(rows[g]["result"], rows[g]["early"], rows[g]["unseen"], rows[g]["server_result"]) for g in (GAME, OTHER, "b" * 20)] == [
        ("forfeit", "you forfeited", 0, "loss"), ("win", "they forfeited", 1, "win"), ("loss", "you lost due to inactivity", 1, "loss")]
    assert "record: 1 won, 1 lost, 1 forfeited by you; 0 inconclusive" in ask(capsys, "--dir", tmp_path)
    (tmp_path / V.NOTES).write_text(json.dumps({GAME: {"note": "had to stop"}}))
    said = ask(capsys, "show", GAME, "--dir", tmp_path)
    assert "note: had to stop" in said and "  you forfeited on this turn\n" in said and "the game ended: you forfeited" in said and "loss" not in said
    assert "no decision of this game fits" in ask(capsys, "show", GAME, "--unseen", "--dir", tmp_path)
    g = Game(tmp_path, "d" * 20)
    g.ask("move toxic", 0.5, mon("Swampert"))
    g.play("move toxic", "|-message|Us Two forfeited.", "|win|Opponent")
    g.end("loss")
    assert "you: move toxic, the same" in (said := ask(capsys, "show", "dddd", "--dir", tmp_path)) and "you forfeited on this turn, before it was played" in said
    assert "the game ended: win (they forfeited)" in ask(capsys, "show", OTHER, "--dir", tmp_path)
    for bad in ("{", json.dumps({GAME: {"notes": "x"}}), json.dumps(["x"]), json.dumps({"short": {"note": "x"}})):
        (tmp_path / V.NOTES).write_text(bad)
        with pytest.raises(SystemExit, match=V.NOTES):
            V.main(["--dir", str(tmp_path)])
    capsys.readouterr()


def test_an_inconclusive_game_is_neither_a_win_nor_a_loss(tmp_path, capsys):
    """The format's section 6: the last mark on the game counts; with none, our own note's ``ignore_result`` means the same."""
    def mark(on: bool, win: Any = 0.31) -> Dict[str, Any]:
        return {"on": "game", "mark": "inconclusive", "set": on, "by": "panel", "offered": None, "turn": 2, "win": win}
    want = {}
    for i, (marks, note, result) in enumerate((([mark(True)], None, "inconclusive"), ([mark(True), mark(False)], None, "forfeit"), ([mark(False), mark(True, None)], None, "inconclusive"),
                                               ([], True, "inconclusive"), ([], False, "forfeit"), ([mark(False)], True, "forfeit"),
                                               ([{"on": "leave", "state": "intent", "turn": 1, "rqid": 2, "win": 0.4}], None, "forfeit"))):
        g = Game(tmp_path, gid := f"{i}" * 20, t=1_798_000_000_000 - i * 60_000)
        g.ask("move toxic", 0.5, mon("Swampert"))
        g.play(None)
        g.add("end", result="loss", how="forfeit", by="us", turns=2, decisions=1)
        for m in marks:
            g.add("mark", **m)
        g.send()
        want[gid] = (result, note)
    (tmp_path / V.NOTES).write_text(json.dumps({k: {"ignore_result": n} for k, (_, n) in want.items() if n is not None}))
    got = json.loads(ask(capsys, "--json", "--dir", tmp_path))
    assert {s["game"]: s["result"] for s in got["games"]} == {k: r for k, (r, _) in want.items()} and {s["server_result"] for s in got["games"]} == {"loss"}
    assert got["record"] == {"win": 0, "loss": 0, "tie": 0, "forfeit": 4, "inconclusive": 3, "inconclusive_win_estimates": [0.31, None, 0.5]}
    assert "record: 0 won, 0 lost, 4 forfeited by you; 3 inconclusive (win estimate when left: 31%, ?, 50%)" in ask(capsys, "--dir", tmp_path)
    said = ask(capsys, "show", "0000", "--dir", tmp_path)
    assert "the game ended: inconclusive (you forfeited)" in said and "  you forfeited on this turn\n" in said and "Turn 1" in said and "loss" not in said


@pytest.mark.parametrize("how, by, result, early", [("normal", None, "loss", None), ("inactivity", "us", "loss", "you lost due to inactivity"),
                                                    ("inactivity", "them", "win", "they lost due to inactivity"), ("forfeit", "them", "win", "they forfeited"),
                                                    ("forfeit", "us", "forfeit", "you forfeited")])
def test_the_ending_is_read_from_the_end_when_it_says(tmp_path, capsys, how, by, result, early):
    g = Game(tmp_path)
    g.add("end", result="loss" if result == "forfeit" else result, how=how, by=by, turns=1, decisions=0)
    g.send()
    s = json.loads(ask(capsys, "--json", "--dir", tmp_path))["games"][0]
    assert (s["result"], s["early"], s["how"], s["by"]) == (result, early, how, by)


def test_not_seen_is_said_only_of_a_choice_that_was_not_seen(tmp_path, capsys):
    """A refused switch the server asked about again, and the turn the owner forfeited, were both read. What the timer chose was not."""
    g = Game(tmp_path)

    def summed(choices: Any) -> None:
        g.add("decision", rqid=g.rqid, turn=g.turn, request_seq=g.asked, advice_seq=g.asked + 1, choices=choices, seen=False, final=None, final_text=None, inferred=None, pick=g.pick,
              agreed=None, agreed_inferred=None, pick_visible_at_choice=None, pick_visible_ms_before_choice=None, guess_first="off", outline=None)

    def refused(why: str) -> Any:
        at = g.add("out", conn=1, text="/choose switch 2|2.0a", rqid=g.rqid, auto=False)
        g.lines(f"|error|{why}")
        return [{"seq": at, "text": "/choose switch 2|2.0a", "token": "switch Skarmory", "outcome": "refused"}]
    trapped = "[Unavailable choice] Can't switch: The active Pokémon is trapped"
    g.ask("move toxic", 0.5, mon("Dugtrio"), active={"maybeTrapped": True})
    summed(refused(trapped))                                  # turn 1: refused, and asked again under a new request
    g.ask("move toxic", 0.5, mon("Dugtrio"), active={"trapped": True})
    g.play("move toxic")
    g.ask("move toxic", 0.5, mon("Dugtrio"))
    c = refused("[Invalid choice] Can't do anything: a reason")     # turn 2: refused, and then the turn was played: by what?
    g.lines("|", "|upkeep", "|turn|3")
    summed(c)
    g.turn = 3
    g.ask("move toxic", 0.5, mon("Dugtrio"))
    g.play(None)                                              # turn 3: not seen at all
    g.ask("move toxic", 0.5, mon("Dugtrio"))                  # turn 4: forfeited, and the room was closed with it
    g.add("out", conn=1, text="/forfeit", rqid=None, auto=False)
    summed([])
    g.add("end", result="loss", how="forfeit", by="us", said=False, turns=4, decisions=5)
    g.send()
    tried, left, missed = "you tried switch Skarmory; the server refused it (trapped)", "  you forfeited on this turn\n", "your choice was not seen"
    game = G.read_game(tmp_path / f"{GAME}.jsonl.gz")
    for turn, has, not_ in ((1, tried, (missed,)), (2, missed, (tried, left)), (3, missed, (tried, left)), (4, left, (missed,))):
        for said in (ask(capsys, "show", "--turn", turn, "--dir", tmp_path), G.describe_turn(game, turn) + "\n"):
            assert has in said and not any(x in said for x in not_), (turn, said)
    assert "2 not seen" in ask(capsys, "--dir", tmp_path)
    assert [d["turn"] for d in json.loads(ask(capsys, "show", "--unseen", "--json", "--dir", tmp_path))["shown"]] == [2, 3]
    assert [(b["turn"], b["rule"]) for b in checked(tmp_path, capsys)["bad"]][:1] == [(1, "a refused switch")]


def test_an_ending_the_server_never_sent_says_so(tmp_path, capsys):
    """``end.said: false``: the room was closed with the forfeit, so the add-on wrote the end itself."""
    g = Game(tmp_path)
    g.ask("move toxic", 0.5, mon("Swampert"))
    g.play(None)
    g.add("end", result="loss", how="forfeit", by="us", said=False, turns=2, decisions=1)
    g.send()
    assert "you forfeited (the server's result was not received)" in ask(capsys, "--dir", tmp_path)
    assert "the game ended: you forfeited (the server's result was not received)" in ask(capsys, "show", "--dir", tmp_path)
    s = json.loads(ask(capsys, "--json", "--dir", tmp_path))["games"][0]
    assert (s["result"], s["server_result"], s["said"]) == ("forfeit", None, False)
    g.add("mark", on="game", mark="inconclusive", set=True, by="leave", offered="forfeit", turn=2, win=0.44)
    g.send()
    s = json.loads(ask(capsys, "--json", "--dir", tmp_path))["games"][0]
    assert (s["result"], s["server_result"], s["said"], s["win_when_left"]) == ("inconclusive", None, False, 0.44)


def test_a_forfeit_at_a_decision_nobody_summed_up_is_said(tmp_path, capsys):
    g = Game(tmp_path)
    g.ask("move toxic", 0.5, mon("Swampert"))
    g.add("out", conn=1, text="/forfeit", rqid=2, auto=False)
    g.lines("|-message|Us Two forfeited.", "|win|Opponent")
    g.end("loss")
    said = ask(capsys, "show", "--dir", tmp_path)
    assert "  you forfeited on this turn\n" in said and "not been saved" not in said


def test_a_first_choice_put_aside_for_a_trap_is_said_beside_our_pick(tmp_path, capsys):
    g = Game(tmp_path)
    g.ask("move toxic", 0.5, mon("Dugtrio"), net_pick="switch Skarmory", active={"maybeTrapped": True})
    g.play("move toxic")
    assert "our pick: move toxic 90% (the network's own first choice, switch Skarmory, was put aside: we were trapped or likely to be)" in ask(capsys, "show", "--dir", tmp_path)
    assert checked(tmp_path, capsys)["bad"] == [], "what was shown is what is judged"


def test_a_decisions_mark_is_the_one_of_the_choice_that_stood(tmp_path, capsys):
    g = Game(tmp_path)
    for tapped, stood in (("sure", "sure"), ("unsure", None), (None, None)):
        g.ask("move toxic", 0.5, mon("Swampert"))
        if tapped:
            g.add("mark", on="decision", rqid=g.rqid, turn=g.turn, mark=tapped, token="move toxic")
        g.play("move toxic", mark=stood, tab="hidden", visible=False)
    g.ask("move toxic", 0.5, mon("Swampert"))
    g.play("move toxic")                                     # an add-on without marks: nothing is said about one
    assert [d["mark"] for d in json.loads(ask(capsys, "show", "--json", "--dir", tmp_path))["shown"]] == ["sure", "not marked", "not marked", None]
    said = ask(capsys, "show", "--dir", tmp_path)
    assert said.count("your mark: sure") == 1 and said.count("your mark: not marked") == 2 and "not on screen when you chose: the tab was hidden" in said


SWITCH = [("switch", "skarmory", "Switch to Skarmory", 0.6), ("move", "surf", "Surf", 0.4)]


@pytest.mark.parametrize("move, them, more, why", [
    ("thunderwave", mon("Swampert"), {}, "Swampert is immune (its Ground type)"),
    ("toxic", mon("Metagross"), {}, "Metagross is immune (its Steel type)"),
    ("leechseed", mon("Celebi"), {}, "Celebi is immune (its Grass type)"),
    ("leechseed", mon("Zapdos", states=("leechseed",)), {}, "Zapdos was already affected by it (leechseed)"),
    ("toxic", mon("Swampert", 80, "PAR"), {}, "Swampert was already paralysed"),
    ("toxic", mon("Snorlax", ability="immunity"), {}, "Snorlax's ability (Immunity) stops it"),
    ("toxic", mon("Swampert"), {"safeguard": True}, "their Safeguard was up"),
    ("toxic", mon("Swampert", states=("substitute",)), {"calc": {"toxic": {"kind": "blocked", "why": "its Substitute"}}}, "stopped by its Substitute"),
    ("thunderbolt", mon("Swampert"), {"calc": {"thunderbolt": {"kind": "immune", "why": "its type", "range": {"pct": [0, 0]}}}}, "no effect (its type)"),
])
def test_a_move_that_cannot_work_is_named_for_the_owner_and_the_model_alike(tmp_path, capsys, move, them, more, why):
    g = Game(tmp_path)
    g.ask(f"move {move}", 0.5, them, **more)
    g.play("move thunderbolt" if move != "thunderbolt" else "move toxic", "|move|p2a: Swampert|Surf|p1a: Zapdos")
    g.ask("switch Skarmory", 0.5, them, **more)
    g.play(f"move {move}", "|move|p1a: Zapdos|Toxic|p2a: Swampert", "|-fail|p1a: Zapdos")
    c = checked(tmp_path, capsys)
    assert [(b["turn"], b["who"], b["choice"], b["why"], b["happened"]) for b in c["bad"] if b["choice"] == f"move {move}"] == \
        [(1, ["model"], f"move {move}", why, None), (2, ["owner"], f"move {move}", why, "it failed")]
    assert not c["bets_on_a_switch"] and not c["not_checked"]


@pytest.mark.parametrize("move, them, more", [
    ("toxic", mon("Snorlax"), {}),                                                     # an ability nobody has seen
    ("toxic", mon("Swampert", ability="torrent"), {}),
    ("thunderwave", mon("Skarmory"), {}),
    ("leechseed", mon("Swampert", 50, "PAR"), {"safeguard": True}),                   # neither a status nor Safeguard stops it
    # an ability the calculation only assumed: on another likely set it does damage
    ("thunderbolt", mon("Lanturn"), {"calc": {"thunderbolt": {"kind": "immune", "why": "Volt Absorb", "range": {"pct": [0, 40]}}}}),
])
def test_a_move_that_works_or_may_work_is_not_named(tmp_path, capsys, move, them, more):
    g = Game(tmp_path)
    g.ask(f"move {move}", 0.5, them, **more)
    g.play(f"move {move}")
    c = checked(tmp_path, capsys)
    assert c["bad"] == c["bets_on_a_switch"] == c["not_checked"] == []


def test_sleep_clause_counts_a_sleeper_that_did_not_rest(tmp_path):
    def board(rested: bool) -> R.Board:
        return R.read_row(row([mon("Zapdos")], [mon("Swampert"), mon("Snorlax", 60, "SLP", rested=rested)]))
    for move in ("spore", "yawn"):
        assert R.status_move_stopped(move, board(False).them, board(False)) == "Sleep Clause: one of their Pokemon was already asleep"
        assert R.status_move_stopped(move, board(True).them, board(True)) is None


def test_a_move_aimed_at_a_likely_switch_is_a_bet_and_not_an_error(tmp_path, capsys):
    g = Game(tmp_path)
    immune = {"thunderbolt": {"kind": "immune", "why": "its type", "range": {"pct": [0, 0]}}}
    calc = [into("swampert", True, **immune), into("skarmory", False)]
    g.ask("move thunderbolt", 0.5, mon("Swampert"), calc=calc, bench=[mon("Skarmory")], intent=SWITCH)
    g.play("move thunderbolt", "|switch|p2a: Skarmory|Skarmory|100/100", "|move|p1a: Zapdos|Thunderbolt|p2a: Skarmory")
    g.ask("move thunderbolt", 0.5, mon("Swampert"), calc=calc, bench=[mon("Skarmory")], intent=[("move", "surf", "Surf", 0.8), ("switch", "skarmory", "Switch to Skarmory", 0.2)])
    g.play("move toxic")
    g.ask("move toxic", 0.5, mon("Swampert", 90, "PAR"), bench=[mon("Skarmory")], intent=SWITCH)     # the switch is likely, and immune too
    g.play("move thunderbolt")
    c = checked(tmp_path, capsys)
    assert [(b["turn"], b["who"], b["they_switched"]) for b in c["bets_on_a_switch"]] == [(1, ["owner", "model"], True)]
    assert "60% to switch to one it works on (Skarmory)" in c["bets_on_a_switch"][0]["bet"]
    assert [(b["turn"], b["who"], b["choice"]) for b in c["bad"]] == [(2, ["model"], "move thunderbolt"), (3, ["model"], "move toxic")]
    said = ask(capsys, "check", "--dir", tmp_path)
    assert "a bet on a switch (it fails on the Pokemon that was in; not an error)" in said and "2 clearly bad" in said


def test_switches_that_were_refused_or_likely_trapped(tmp_path, capsys):
    g = Game(tmp_path)
    may = {"active": {"maybeTrapped": True}}
    g.ask("switch Skarmory", 0.5, mon("Dugtrio"), **may)
    g.play("move toxic", refused=("switch Skarmory", "[Unavailable choice] Can't switch: The active Pokémon is trapped"))
    g.ask("switch Skarmory", 0.5, mon("Dugtrio"), **may)
    g.play("move toxic")
    g.ask("switch Skarmory", 0.5, mon("Dugtrio"), **may)
    g.play("switch Skarmory")                                # it went through: nothing trapped us
    g.ask("switch Skarmory", 0.5, mon("Dugtrio", ability="sandveil"), **may)
    g.play("move toxic")
    c = checked(tmp_path, capsys)
    assert [(b["turn"], b["who"], b["rule"]) for b in c["bad"]] == [(1, ["owner", "model"], "a refused switch"), (2, ["model"], "trapped switch")]
    assert "trapped" in c["bad"][0]["why"] and "Dugtrio has a trapping ability" in c["bad"][1]["why"]
    assert [d["turn"] for d in json.loads(ask(capsys, "show", "--failed", "--json", "--dir", tmp_path))["shown"]] == [1]


@pytest.mark.parametrize("us, why", [(mon("Zapdos", states=("taunt",)), "Taunt"), (mon("Zapdos", states=("encore",)), "Encore"), (mon("Zapdos", states=("disable",)), "Disable"),
                                     (mon("Zapdos", item="choiceband"), "the Choice Band's lock"), (mon("Zapdos"), "the battle had it disabled")])
def test_a_move_that_could_not_be_used(tmp_path, capsys, us, why):
    g = Game(tmp_path)
    moves = [{"move": m, "id": G.to_id(m), "pp": 9, "disabled": m == "Toxic"} for m in MOVES]
    g.ask("move toxic", 0.5, mon("Swampert"), us=us, active={"moves": moves})
    g.play("move thunderbolt")
    assert [(b["who"], b["rule"], b["why"]) for b in checked(tmp_path, capsys)["bad"]] == [(["model"], "a move that could not be used", f"it could not be used: {why}")]


def test_a_ko_shown_through_a_substitute(tmp_path, capsys):
    g = Game(tmp_path)
    for more in ({}, {"sub": {"hp": [70, 70]}}):             # the calculation missed the Substitute; then it did not
        g.ask("move thunderbolt", 0.5, mon("Skarmory", 40, states=("substitute",)), calc={"thunderbolt": {"ko": {"one": 1}, **more}})
        g.play("move thunderbolt")
    assert [(b["turn"], b["who"], b["rule"]) for b in checked(tmp_path, capsys)["bad"]] == [(1, ["owner", "model"], "a KO shown through a Substitute")]


def test_a_ko_shown_through_our_own_substitute():
    board = R.read_row(row([mon("Zapdos", states=("substitute",))], [mon("Swampert")]))
    moves = [{"id": "surf", "name": "Surf", "ko": {"one": 1}}, {"id": "icebeam", "name": "Ice Beam", "ko": {"one": 1}, "sub": {"hp": [75, 75]}}, {"id": "curse", "name": "Curse"}]
    d = {"_calc": {"in": [{"active": True, "moves": moves}]}}
    assert R.shown_through_our_substitute(d, board) == ["Surf"]
    assert R.shown_through_our_substitute(d, R.read_row(row([mon("Zapdos")], [mon("Swampert")]))) == []


def test_a_row_that_is_not_this_position_is_never_judged_by(tmp_path, capsys):
    """The row's layout may have moved since a game was saved: a decision it does not fit is reported as not checked."""
    g = Game(tmp_path)
    g.ask("move thunderwave", 0.5, mon("Swampert"), frame=row([mon("Zapdos", 70), mon("Skarmory")], [mon("Swampert")]))
    g.play("move thunderwave")
    g.ask("move thunderwave", 0.5, mon("Swampert"), frame=row([mon("Zapdos"), mon("Skarmory")], [mon("Snorlax")]))
    g.play("move thunderwave")
    g.ask("move thunderwave", 0.5, mon("Swampert"), frame=base64.b64encode(np.zeros(9, dtype="<f4").tobytes()).decode())
    g.play("move thunderwave")
    c = checked(tmp_path, capsys)
    assert c["bad"] == [] and [x["turn"] for x in c["not_checked"]] == [1, 2, 3]
    assert "our team" in c["not_checked"][0]["why"] and "their Pokemon" in c["not_checked"][1]["why"] and "9 numbers" in c["not_checked"][2]["why"]
    assert "3 not checked" in ask(capsys, "check", "--dir", tmp_path)


@pytest.mark.parametrize("backend, box, own, why", [
    ("box", NOW, NOW, None), ("browser", GONE, NOW, None), ("box", NOW, GONE, None),
    ("box", OLD, NOW, "has changed"), ("browser", NOW, OLD, "has changed"), ("box", NOW, OLD, "has changed"),
    ("box", GONE, NOW, "is not known"), ("browser", NOW, GONE, "is not known"),
])
def test_a_game_whose_rows_were_laid_out_otherwise_is_not_checked(tmp_path, capsys, backend, box, own, why):
    """Two temporary states that changed places leave the row's width, teams and HP as they were: only the reader's commit tells."""
    g = Game(tmp_path, backend=backend, box=box, own=own)
    g.ask("move thunderwave", 0.5, mon("Swampert"))
    g.play("move thunderwave")
    c = checked(tmp_path, capsys)
    assert (len(c["bad"]), len(c["not_checked"])) == ((1, 0) if why is None else (0, 1)) and (why is None or why in c["not_checked"][0]["why"])


def test_the_states_that_stop_a_move_are_the_ones_the_model_applies():
    """``ALREADY`` and ``SAFEGUARDED`` name what ``move_resolution.move_facts`` applies, term by term; its own tests hold that to Showdown."""
    from agents.model import move_resolution
    src = re.sub(r"#.*", "", inspect.getsource(move_resolution.move_facts))
    terms = [(t.split('"', 1)[0], t) for t in src[src.index("l_inf ="):src.index("named_status =")].split('kd("')[1:]]
    states = {k: m.group(1) for k, t in terms if (m := re.search(r'ovl\("(\w+)"\)', t))}
    # (Roar fails on a rooted target and a Ghost's Curse on a cursed one: neither is a rule of `check`)
    assert {k: v for k, v in states.items() if k not in ("phaze", "curse")} == R.ALREADY
    assert {k for k, t in terms if "sg_opp" in t} == set(R.SAFEGUARDED)


def test_no_room_id_is_printed(tmp_path, capsys):
    g = Game(tmp_path)
    g.ask("move toxic", 0.5, mon("Swampert"))
    g.play("move toxic")
    f = tmp_path / f"{GAME}.jsonl"
    data = f.read_bytes()
    g2 = json.loads(data.splitlines()[0])
    body = data.split(b"\n", 1)[1].replace(b'"M1"', b'"battle-gen3ou-123"')      # a file that went wrong
    import hashlib
    g2.update(bytes=len(body), sha256=hashlib.sha256(body).hexdigest())
    f.write_bytes(json.dumps(g2).encode() + b"\n" + body)
    for argv in (["list"], ["show"], ["show", "--json"], ["check"]):
        assert "battle-gen3ou" not in ask(capsys, *argv, "--dir", tmp_path)


def test_a_layout_is_read_from_the_commit_a_game_names(monkeypatch):
    monkeypatch.undo()                                       # the real one
    head = subprocess.run(["git", "-C", str(repo_root()), "rev-parse", "HEAD"], capture_output=True, text=True, check=True).stdout.strip()
    said = R._layout_at(head)
    assert said is not None and "VOLATILE_SLOTS" in said and "//" not in said
    assert R._layout_at(head[:12]) is None and R._layout_at("0" * 40) is None and R._layout_at("--help") is None
