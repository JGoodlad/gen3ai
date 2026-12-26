"""A PLAIN REPLAY LOG: the event list, which is NOT a luck figure (``designs/tools/luck_tracker.md`` §8).

A public replay shows both sides' HP as percentages and carries no request, so no full state can be rebuilt from it
and nothing can be re-rolled: what an event was WORTH is unknown. This module only lists the chance events the log
prints, by turn, with who they went for. A count of them is not luck (a crit that changed nothing is not bad luck),
and the output says so.

Listed: critical hits, misses, full paralysis, sleep and freeze turns and their ends, flinches, confusion self-hits,
a status or stat drop that came as a move's side effect, multi-hit counts. Not listed, because the log cannot show
them: damage rolls, Speed ties, Quick Claw.
"""
from __future__ import annotations

from typing import Any, Dict, List, Optional, Sequence

SCHEMA = "gen3_luck_event_list_v1"
NOT_LUCK = ("This is a list of the chance events the log shows, not a luck figure: a public replay holds no requests "
            "and no exact HP, so nothing could be re-rolled and no event has a value here.")


def _who(tok: str) -> str:
    return tok.split(": ", 1)[1] if ": " in tok else tok


def _is_status_move(move: str) -> bool:
    from agents.gen3_data import moves

    mid = "".join(c for c in move.lower() if c.isalnum())
    d = moves.get(mid)
    return bool(d is not None and not d.is_dex_damaging)


def events(lines: Sequence[str], side: Optional[str] = None) -> List[Dict[str, Any]]:
    """The log's chance events: ``{turn, text, for}`` (``for``: the seat it went for, ``p1`` / ``p2``; with ``side``
    also ``you``: True / False)."""
    out: List[Dict[str, Any]] = []
    turn = 0
    last_move: Optional[List[str]] = None

    def add(text: str, good_for: str) -> None:
        e: Dict[str, Any] = {"turn": turn, "text": text, "for": good_for}
        if side is not None:
            e["you"] = good_for == side
        out.append(e)

    def other(s: str) -> str:
        return "p2" if s == "p1" else "p1"

    for ln in lines:
        p = ln.split("|")
        if len(p) < 2 or ln.startswith("#"):
            continue
        kind = p[1]
        if kind == "turn":
            turn = int(p[2])
            last_move = None
        elif kind == "move" and len(p) > 3:
            last_move = p
            if "[miss]" in ln:
                add(f"{_who(p[2])}'s {p[3]} missed", other(p[2][:2]))
        elif kind == "-crit" and len(p) > 2:
            mv = f"{_who(last_move[2])}'s {last_move[3]}" if last_move else "a move"
            add(f"{mv} was a critical hit on {_who(p[2])}", other(p[2][:2]))
        elif kind == "cant" and len(p) > 3:
            why = {"par": "was fully paralysed", "slp": "stayed asleep", "frz": "stayed frozen",
                   "flinch": "flinched", "Attract": "was immobilised by love"}.get(p[3])
            if why:
                add(f"{_who(p[2])} {why}", other(p[2][:2]))
        elif kind == "-curestatus" and len(p) > 3 and p[3] in ("slp", "frz") and "[from]" not in ln:
            add(f"{_who(p[2])} " + ("woke up" if p[3] == "slp" else "thawed"), p[2][:2])
        elif kind == "-status" and len(p) > 3 and last_move is not None and last_move[2][:2] != p[2][:2] \
                and "[from]" not in ln.replace("[from] move", "") and not _is_status_move(last_move[3]):
            what = {"par": "paralysed", "brn": "burned", "frz": "frozen", "psn": "poisoned", "tox": "badly poisoned",
                    "slp": "put to sleep"}.get(p[3], p[3])
            add(f"{_who(p[2])} was {what} by {_who(last_move[2])}'s {last_move[3]} (a side effect)", other(p[2][:2]))
        elif kind == "-status" and len(p) > 3 and "[from] ability" in ln:
            add(f"{_who(p[2])} was afflicted ({p[3]}) by an ability", other(p[2][:2]))
        elif kind == "-unboost" and len(p) > 4 and last_move is not None and last_move[2][:2] != p[2][:2] \
                and not _is_status_move(last_move[3]):
            add(f"{_who(p[2])}'s {p[3]} fell from {_who(last_move[2])}'s {last_move[3]} (a side effect)",
                other(p[2][:2]))
        elif kind == "-start" and len(p) > 3 and p[3] == "confusion" and last_move is not None \
                and last_move[2][:2] != p[2][:2] and not _is_status_move(last_move[3]):
            add(f"{_who(p[2])} was confused by {_who(last_move[2])}'s {last_move[3]} (a side effect)", other(p[2][:2]))
        elif kind == "-damage" and "[from] confusion" in ln:
            add(f"{_who(p[2])} hit itself in confusion", other(p[2][:2]))
        elif kind == "-hitcount" and len(p) > 3:
            mv = f"{_who(last_move[2])}'s {last_move[3]}" if last_move else "a move"
            add(f"{mv} hit {p[3]} times", last_move[2][:2] if last_move else other(p[2][:2]))
    return out


def read(path: str, side: Optional[str] = None) -> Dict[str, Any]:
    """The event list of a plain replay log file (a Showdown log, or the ``#removed``-marked form of one)."""
    with open(path, encoding="utf-8", errors="replace") as f:
        lines = [ln.rstrip("\n") for ln in f]
    if not any(ln.startswith("|turn|") for ln in lines):
        raise ValueError("no |turn| line: not a battle log")
    names = {}
    winner = None
    for ln in lines:
        p = ln.split("|")
        if len(p) > 3 and p[1] == "player" and p[3]:
            names.setdefault(p[2], p[3])
        if len(p) > 2 and p[1] == "win":
            winner = p[2]
    ev = events(lines, side)
    turns = max((int(ln.split("|")[2]) for ln in lines if ln.startswith("|turn|")), default=0)
    out: Dict[str, Any] = {"schema": SCHEMA, "source": str(path), "is_luck_figure": False, "note": NOT_LUCK,
                           "names": names, "side": side, "winner": winner, "turns": turns, "events": ev,
                           "not_listed": ["damage rolls", "Speed ties", "Quick Claw"]}
    return out


def text(rec: Dict[str, Any]) -> str:
    out = [f"EVENT LIST (not a luck figure): {rec['names'].get('p1', 'p1')} against {rec['names'].get('p2', 'p2')}, "
           f"{rec['turns']} turns" + (f", won by {rec['winner']}" if rec.get("winner") else ""), "", rec["note"], ""]
    for e in rec["events"]:
        tag = ""
        if "you" in e:
            tag = "  [for you]" if e["you"] else "  [against you]"
        else:
            tag = f"  [for {rec['names'].get(e['for'], e['for'])}]"
        out.append(f"  turn {e['turn']:>3}: {e['text']}{tag}")
    out += ["", "Not shown by a log: " + ", ".join(rec["not_listed"]) + "."]
    return "\n".join(out)
