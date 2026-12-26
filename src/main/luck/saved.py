"""A GAME SAVED BY THE ADD-ON, as the tracker reads it (``designs/tools/luck_tracker.md`` §7; the format is the
add-on's ``gen3ai-owner-game`` v1: JSON lines, piece headers and events ``head`` / ``in`` / ``out`` / ``advice`` /
``decision`` / ``end``).

The file itself is read by the add-on's own reader (``main.assist.games``). What this module does with it:

* **Lines.** Every ``in`` event's kept lines, in order, except the whole log a rejoin re-sends. They are reduced to
  the form the pinned simulator prints (:func:`canonical_lines`), because the states are found by a replay that
  compares every line byte for byte: the room's own lines dropped, ``|t:|`` normalised, the ``player`` lines' avatar
  and rating emptied, each request's ``rqid`` stripped, and everything before ``|teamsize|`` replaced by the
  simulator's own header for these two names. Nothing else is touched: a line the simulator cannot print stops the
  match at its turn and is NAMED there (``worlds.HiddenStates``), never rewritten.
* **Choices.** One command per request that asked for one: the last ``/choose`` the client sent while it was open
  (an ``/undo`` clears it), turned into the simulator's token with the request it answers.
* **Our team.** ``head.team.packed`` when the page saw it sent; else rebuilt from the first request
  (:mod:`main.luck.team`).
* **The panel's figures.** Each ``advice`` event's ``win``, by request id: what the add-on showed, kept beside the
  tracker's own estimate.

The opponent's nicknames arrive replaced by the species and its name by ``Opponent``; the sampled teams take their
nicknames from the same lines, so the simulator prints the same idents.
"""
from __future__ import annotations

import json
import re
from pathlib import Path
from typing import Any, Dict, List, Optional, Sequence, Tuple

from main.luck.game import Game, GameError, build_steps, is_decision, result_of
from main.luck import team as TM
from main.value_search import info_set as IS

#: line keywords the simulator's own stream never holds (the room's, the server's echo of a choice)
ROOM = frozenset({"init", "title", "rated", "sentchoice", "j", "J", "l", "L", "n", "N", "c", "c:", "chat", "raw",
                  "html", "uhtml", "uhtmlchange", "inactive", "inactiveoff", "deinit", "bigerror", "join", "leave",
                  "name", "noinit", "expire", "notify", "hidelines", "unlink", "badge", "tempnotify",
                  "tempnotifyoff", "debug", "seed"})
_RQID = re.compile(r',"rqid":\d+')


def _kw(line: str) -> Optional[str]:
    if not line.startswith("|"):
        return None
    end = line.find("|", 1)
    return line[1:] if end < 0 else line[1:end]


def load_game(path: str) -> Dict[str, Any]:
    """The file through the add-on's own reader (``main.assist.games.read``: the pieces' hashes and chain checked, a
    last piece still being written left for the next look) with what we wrote about the game (``game_notes.json``
    beside it) under ``note``. A damaged file or an unknown format version is refused."""
    from main.assist import games as AG

    p = Path(path)
    try:
        game = AG.read(p)
    except ValueError as e:
        raise GameError(str(e)) from e
    if game["damaged"]:
        raise GameError(f"the file is damaged after piece {len(game['pieces']) - 1}")
    if not game["events"] or game["events"][0].get("k") != "head":
        raise GameError("a saved game must start with its head event")
    game["note"] = AG.notes(p.parent).get(game["game"], {})
    return game


def inconclusive(game: Dict[str, Any]) -> bool:
    """The add-on's own rule (``main.assist.games.ending``): marked so in the game, or by our note's
    ``ignore_result``. Such a game is neither a win nor a loss for anything that reads games; the tracker gives it no
    result."""
    from main.assist import games as AG

    return bool(AG.ending(game)["result"] == "inconclusive")


def sim_header(names: Sequence[str], our_team: str, side: str) -> List[str]:
    """The lines the pinned simulator prints before ``|teamsize|`` for a gen 3 OU battle of these two names."""
    from agents.battle.core_replay import RecordedBattle, run_core

    teams = [our_team, our_team]
    rec = RecordedBattle(label="header", format_id="gen3ou", seed="1,2,3,4",
                         p1={"name": names[0], "team": teams[0]}, p2={"name": names[1], "team": teams[1]},
                         commands=[])
    res = run_core([rec], trackers=False, obs=False)[0]
    v = 0 if side == "p1" else 1
    out = []
    for s, lines in res["chunks"]:
        if s != v:
            continue
        for ln in lines:
            if ln.startswith("|teamsize|"):
                return out
            out.append(ln)
    raise GameError("the simulator printed no |teamsize| line")


def _own_lead(request_line: str, side: str) -> Optional[Tuple[str, int]]:
    """The viewer's seat and the exact Speed of its lead, off the game's first request."""
    mons = (json.loads(request_line[len("|request|"):]).get("side") or {}).get("pokemon") or []
    lead = next((m for m in mons if m.get("active")), None)
    spe = ((lead or {}).get("stats") or {}).get("spe")
    return (side, int(spe)) if spe is not None else None


def canonical_lines(lines: Sequence[str], header: Sequence[str], rewrites: Optional[Dict[str, int]] = None,
                    own_lead: Optional[Tuple[str, int]] = None) -> List[str]:
    """The viewer's lines in the pinned simulator's form (module docstring). The public server's message-only
    spellings are put back in the pin's first (``main.luck.drift.to_pin``; ``rewrites`` collects how often;
    ``own_lead``: the viewer's seat and its lead's exact Speed, when known)."""
    from main.luck import drift as DR

    lines, used = DR.to_pin(lines, own_lead)
    if rewrites is not None:
        rewrites.update(used)
    out: List[str] = []
    started = False
    for ln in lines:
        kw = _kw(ln)
        if kw is None or kw in ROOM:
            continue
        if not started:
            if kw != "teamsize":
                continue                                # the header is the simulator's own
            started = True
            out.extend(header)
        if kw == "t:":
            ln = "|t:|<NORMALIZED>"
        elif kw == "request":
            ln = _RQID.sub("", ln)
        elif kw == "-message" and ("forfeited" in ln or "lost due to inactivity" in ln):
            out.append(ln)                              # kept for the result's reading; the game ends here
            continue
        out.append(ln)
    if not started:
        raise GameError("the saved lines hold no |teamsize| line: the game was not saved from its start")
    return out


def request_last(lines: Sequence[str]) -> List[str]:
    """The lines with each request AFTER the battle lines of its own write. The simulator ships a write's battle lines
    and then its request; a stream that carries a request BEFORE the lines of its write (seen when the first request
    precedes ``|start``) is put back in that order, each request moved to the end of the lines that follow it."""
    first_rq = next((i for i, ln in enumerate(lines) if ln.startswith("|request|")), None)
    start = next((i for i, ln in enumerate(lines) if ln == "|start"), None)
    if first_rq is None or start is None or first_rq > start:
        return list(lines)
    out: List[str] = []
    held: Optional[str] = None
    for ln in lines:
        if ln.startswith("|request|"):
            if held is not None:
                out.append(held)
            held = ln
        else:
            out.append(ln)
    if held is not None:
        out.append(held)
    return out


def _token(text: str, request_line: str) -> Optional[str]:
    """``/choose move 2|4`` as the simulator's token (``move thunderbolt``), read with the request it answers."""
    body = text.strip()
    if not body.startswith("/choose "):
        return None
    what = body[len("/choose "):].split("|")[0].strip()
    rq = json.loads(request_line[len("|request|"):])
    kind, _, arg = what.partition(" ")
    arg = arg.strip()
    mons = (rq.get("side") or {}).get("pokemon", [])
    if kind == "move":
        act = (rq.get("active") or [{}])[0]
        moves = act.get("moves", [])
        if arg.isdigit():
            i = int(arg) - 1
            if not 0 <= i < len(moves):
                raise GameError(f"the choice {text!r} names a move the request does not offer")
            mid = moves[i]["id"]
        else:
            mid = "".join(c for c in arg.lower() if c.isalnum())
        if mid == "hiddenpower":
            me = next((p for p in mons if p.get("active")), None)
            typed = [m for m in (me or {}).get("moves", []) if m.startswith("hiddenpower")]
            mid = typed[0] if typed else mid
        return "move 1" if mid == "recharge" else f"move {mid}"
    if kind == "switch":
        if arg.isdigit():
            i = int(arg) - 1
            if not 0 <= i < len(mons):
                raise GameError(f"the choice {text!r} names a Pokemon the request does not hold")
            return "switch " + mons[i]["ident"].split(": ", 1)[1]
        return "switch " + arg
    return None


def read(path: str) -> Tuple[Game, Dict[str, Any]]:
    """``(game, extras)``: the saved game as its owner saw it (no truth, rows filled later from a rebuilt state), and
    ``extras``: ``panel`` (the add-on's win figure per decision, None where it showed none), ``model`` (the saved
    advice's model), ``notes`` (what was assumed or left out)."""
    saved = load_game(path)
    events = saved["events"]
    head = events[0]
    side = head["side"]
    if side not in ("p1", "p2"):
        raise GameError(f"the head names the seat {side!r}")
    notes: List[str] = []
    if int(head.get("joined_at_turn") or 0) != 0:
        raise GameError(f"the game was joined at turn {head['joined_at_turn']}: its start was not saved")
    raw: List[str] = []
    writes: List[Tuple[int, List[str]]] = []
    for e in events:
        if e.get("k") == "in" and not e.get("rejoin"):
            writes.append((int(e["seq"]), list(e["lines"])))
            raw.extend(e["lines"])
        elif e.get("k") == "gap":
            notes.append(f"the add-on missed part of the game ({e.get('why')}): the steps after it may be left out")
    our_name = head["name"]
    names = (our_name, "Opponent") if side == "p1" else ("Opponent", our_name)
    first_rq = next((ln for ln in raw if ln.startswith("|request|") and '"side"' in ln), None)
    if first_rq is None:
        raise GameError("the saved game holds no request naming our team")
    packed = (head.get("team") or {}).get("packed")
    if packed:
        our_team = packed
    else:
        our_team, tn = TM.team_from_request(first_rq, TM.hp_powers(raw))
        notes += tn
    rewrites: Dict[str, int] = {}
    lines = canonical_lines(request_last(raw), sim_header(names, our_team, side), rewrites, _own_lead(first_rq, side))
    if rewrites.pop("lead_ability_order_unknown", 0):
        notes.append("the two leads' abilities are announced in an order the pinned simulator may not print (it goes "
                     "by Speed, and the opponent's is hidden): if no full state reproduces the first lines, that is why")
    if rewrites:
        notes.append("lines the public server spells otherwise than the pinned simulator were put back in its form: "
                     + ", ".join(f"{k} x{v}" for k, v in sorted(rewrites.items())))
    # the choices: per request that asked for one, the last /choose sent while it was open
    cmds: List[str] = []
    open_rq: Optional[str] = None
    pending: Optional[str] = None
    by_rqid: Dict[int, int] = {}                        # rqid -> decision index
    for e in events:
        k = e.get("k")
        if k == "in" and not e.get("rejoin"):
            for ln in e["lines"]:
                if ln.startswith("|request|") and ln[len("|request|"):].strip():
                    if open_rq is not None and pending is not None:
                        cmds.append(pending)
                    pending = None
                    open_rq = ln if is_decision(ln) else None
                    if open_rq is not None:
                        m = re.search(r'"rqid":(\d+)', ln)
                        if m:
                            by_rqid[int(m.group(1))] = len(cmds)
        elif k == "out" and open_rq is not None:
            text = str(e.get("text", ""))
            if text.startswith("/undo"):
                pending = None
            elif text.startswith("/choose"):
                tok = _token(text, open_rq)
                if tok is not None:
                    pending = tok
    if open_rq is not None and pending is not None:
        cmds.append(pending)
    info = IS.InfoSet(format_id="gen3ou", names=names, side=side, team=our_team, lines=tuple(lines), cmds=tuple(cmds))
    steps = build_steps(info)
    result, ended = result_of(lines, names, side)
    if inconclusive(saved) and ended != "open":
        ended = "inconclusive"
        notes.append("the game is marked inconclusive: its result is not counted")
    game = Game(info=info, steps=steps, rows=None, masks=None, result=result, ended_by=ended, source=str(path),
                notes=notes)
    panel: List[Optional[float]] = [None] * len(steps)
    model = head.get("model")
    for e in events:
        if e.get("k") == "advice" and e.get("status") == "ok" and e.get("win") is not None:
            i = by_rqid.get(int(e.get("rqid", -1)))
            if i is not None and i < len(panel):
                panel[i] = float(e["win"])
                model = e.get("model") or model
    rqids: List[Optional[int]] = [None] * len(steps)
    for rq, i in by_rqid.items():
        if i < len(rqids):
            rqids[i] = rq
    return game, {"panel": panel, "model": model, "notes": notes, "where": head.get("where"),
                  "rated": head.get("rated"), "rqids": rqids}
