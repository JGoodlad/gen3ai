"""Proof 1 on the real page: the rows the add-on's reader gave == the rows ``main.live.client`` gives for the same battle.

    python -m main.assist.e2e.live_parity --frames FRAMES.json --record DIR

``FRAMES.json`` is what ``proof.mjs --frames=`` tapped from the page's own websocket, seen from outside the extension;
``DIR`` is the box's ``--record`` directory (a test run against our own bots: ``GEN3AI_ASSIST_RECORD_FOR_TEST=1``). Each battle's messages go through ``main.live.client.LiveBattle`` (its own
framing, its own reader, the packed team exactly as the page sent it), answering with the choices the page sent, and
every decision's frame is compared with the recorded one as text: row, mask, tokens, turn and rqid, byte for byte.
"""
from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path
from typing import Any, Dict, List

from main.live.client import Decision, LiveBattle
from main.live.reader import Frame, LiveReader, split_room_message


class Replay:
    """The choices the page sent, by request id."""

    def __init__(self, choices: Dict[int, str]) -> None:
        self.choices = choices

    def choose(self, frame: Frame) -> int:
        want = self.choices.get(int(frame.rqid or -1))
        for i, t in frame.tokens.items():
            if t == want:
                return i
        return next(iter(frame.tokens))        # a click by slot number: the row never reads our own choice


def check_battle(room: str, name: str, team: str, messages: List[List[str]], choices: Dict[int, str],
                 recorded: List[str]) -> Dict[str, Any]:
    got: List[str] = []

    def keep(d: Decision) -> None:
        got.append(d.frame.raw)
    with LiveReader() as reader:
        b = LiveBattle(room, our_name=name, packed_team=team, reader=reader, policy=Replay(choices), forfeit_turn_limit=10**6,
                       send=lambda _t: None, on_decision=keep)
        for lines in messages:
            b.on_lines(lines)
    diff = [i for i, (x, y) in enumerate(zip(got, recorded)) if x != y]
    return {"room": room, "decisions": len(got), "recorded": len(recorded), "differing": len(diff), "ended": b.ended,
            "ok": bool(got) and not diff and len(got) == len(recorded)}


def main() -> int:
    p = argparse.ArgumentParser()
    p.add_argument("--frames", required=True)
    p.add_argument("--record", required=True)
    a = p.parse_args()
    obj = json.loads(Path(a.frames).read_text())
    name, team = obj["name"], ""
    battles: Dict[str, Dict[str, Any]] = {}
    for f in obj["frames"]:
        text = f.get("in", f.get("out"))
        if "out" in f:
            if text.startswith("|/utm "):
                team = text[len("|/utm "):]
            elif "|/choose " in text:
                room, body = text.split("|", 1)
                tok, _, rqid = body[len("/choose "):].partition("|")
                battles[room]["choices"][int(rqid or -1)] = tok
            continue
        room, lines = split_room_message(text)
        if room and room.startswith("battle-"):
            battles.setdefault(room, {"team": team, "messages": [], "choices": {}})["messages"].append(lines)
    bad = n = 0
    for room, b in battles.items():
        recs = [json.loads(q.read_text()) for q in sorted(Path(a.record).glob(f"{room}.*.json"))]
        recorded = [r["frame"] for rec in recs[-1:] for r in rec if r.get("frame")]
        v = check_battle(room, name, b["team"], b["messages"], b["choices"], recorded)
        n += v["decisions"]
        bad += not v["ok"]
        print(json.dumps(v))
    print(json.dumps({"battles": len(battles), "decisions": n, "bad_battles": bad}))
    return 1 if bad or not n else 0


if __name__ == "__main__":
    sys.exit(main())
