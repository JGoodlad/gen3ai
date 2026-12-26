"""A PLAYER'S OWN REPLAY LOG, WITH THE REQUESTS REBUILT (``designs/tools/luck_tracker.md`` §8.1).

A replay downloaded by a player shows that player's own HP exactly and the opponent's in percent, and its ``|t:|``
lines mark where each server message began; it holds no request. With the player's own team, the requests can be
made again by the simulator itself, one write at a time:

1. the log is cut into the server's writes at its ``|t:|`` lines and reduced to the pinned simulator's form
   (``saved.canonical_lines``);
2. for each write in order, a full state that reproduces every line so far (the leak-honest builder's worlds,
   ``main.value_search.honest_worlds``) is advanced over the write's battle lines by the fresh-dice matcher; when all
   of them are reproduced, the line the SIMULATOR prints next is that write's request, and it is adopted
   (``fit.LearningMatcher``). The player's own choice for the update is read off the write's own lines; a choice
   that never executed (knocked out or fully paralysed first) is unseen, and the first of the Pokemon's moves that
   reproduces the lines stands in, marked;
3. the game then reads like a saved one (``game.Game``): the rows, the network's picks and the luck come from it.

EVERYTHING it yields is REBUILT, and is labelled so. A request is the simulator's, from the player's true team and
the same visible history, so it equals the one the server sent wherever the pinned simulator and the server agree
and the request does not depend on something hidden (``trapped`` under an unrevealed trapping ability). The rebuild
stops at the first write no state reproduces, names its line, and yields nothing after it.
"""
from __future__ import annotations

import json
from dataclasses import dataclass, field
from typing import Any, Dict, List, Optional, Sequence

from main.luck import saved as SV
from main.luck.game import Game, GameError, build_steps, is_decision, result_of
from main.value_search import info_set as IS
from main.value_search.world_draws import WorldError

from main.luck.fit import PLACEHOLDER, explain, fit

#: the server's answer to a choice it refuses (it then asks again)
REFUSED = ("|error|[Unavailable choice]", "|error|[Invalid choice]")

@dataclass
class Rebuilt:
    """What :func:`rebuild` yields: the game through the last write it reproduced, and what it had to assume."""

    game: Game
    #: the viewer's decisions whose choice never executed: a stand-in is in the commands
    unseen_own: List[int] = field(default_factory=list)
    #: None, or where the rebuild stopped: ``{"segment", "turn", "game_line", "simulator_line", "why"}``
    stop: Optional[dict] = None
    notes: List[str] = field(default_factory=list)
    segments_total: int = 0
    #: the core input logs of the worlds that reproduced the last write (``frames`` reads the rows off the first)
    logs: List[dict] = field(default_factory=list)


def frames(rb: "Rebuilt") -> List[dict]:
    """The viewer's decision frames of a rebuilt game, read off one world's replay (a row is a function of the
    viewer's lines, requests included): ``{"row", "mask", "tokens"}`` per decision, in order."""
    import base64

    import numpy as np

    from agents.battle.core_replay import run_core

    if not rb.logs:
        raise GameError("the rebuild reproduced no write")
    lg = rb.logs[0]
    rec, _ = IS._recorded(lg, len(lg["cmds"]), rb.game.side, label="rebuilt")
    res = run_core([rec], trackers=True, obs=True)[0]
    if not res["ok"]:
        raise GameError(f"a rebuilt world does not replay: {res.get('error')}")
    out = []
    for e in res["trackers"][rb.game.info.viewer]:
        if "obs" in e:
            out.append({"row": np.frombuffer(base64.b64decode(e["obs"]["b64"]), dtype="<f4").astype(np.float32),
                        "mask": np.array([int(x) for x in e["mask"]], dtype=np.uint8),
                        "tokens": {int(k): v for k, v in e["tokens"].items()} if isinstance(e["tokens"], dict)
                        else dict(enumerate(e["tokens"]))})
    return out


def read_log(path: str) -> List[str]:
    """The log's battle lines: ``#removed`` markers and the room's lines dropped, a JSON-escaped ``\\/`` undone."""
    out = []
    with open(path, encoding="utf-8", errors="replace") as f:
        for ln in f:
            ln = ln.rstrip("\n").replace("\\/", "/")
            if not ln or ln.startswith("#"):
                continue
            out.append(ln)
    return out


def viewer_side(lines: Sequence[str]) -> str:
    """The seat whose HP the log shows exactly (some ``N/M`` with M other than 100)."""
    exact = {"p1": False, "p2": False}
    for ln in lines:
        p = ln.split("|")
        if len(p) > 4 and p[1] in ("switch", "drag") and "/" in p[4]:
            if p[4].split(" ")[0].split("/")[1] != "100":
                exact[p[2][:2]] = True
    if exact["p1"] == exact["p2"]:
        raise GameError("the log shows " + ("both sides'" if exact["p1"] else "neither side's")
                        + " HP exactly: it is not one player's own replay (use the event list)")
    return "p1" if exact["p1"] else "p2"


def named_genders(team: str, lines: Sequence[str], side: str) -> str:
    """The team with every gender named: as the log's own switch details show it, else the species' fixed gender,
    else male (a gender never shown never mattered to a line)."""
    from agents.gen3_data import species

    seen: Dict[str, str] = {}
    for ln in lines:
        p = ln.split("|")
        if len(p) > 3 and p[1] in ("switch", "drag") and p[2].startswith(side):
            parts = [x.strip() for x in p[3].split(",")]
            seen[SV.TM._toid(p[2].split(": ", 1)[1])] = next((x for x in parts[1:] if x in ("M", "F")), "N")
    out = []
    for e in team.split("]"):
        f = e.split("|")
        f += [""] * max(0, 12 - len(f))
        if not f[7]:
            d = species.get(SV.TM._toid(f[1] or f[0]))
            fixed = d.gender if d is not None else None
            f[7] = seen.get(SV.TM._toid(f[0])) or (fixed if fixed in ("M", "F", "N") else "M")
        out.append("|".join(f))
    return "]".join(out)


def writes(lines: Sequence[str]) -> List[List[str]]:
    """The canonical lines cut into the server's writes: a new one starts at each ``|`` + ``|t:|`` pair after
    ``|start``."""
    start = next((i for i, ln in enumerate(lines) if ln == "|start"), None)
    if start is None:
        raise GameError("the log holds no |start line")
    out: List[List[str]] = [[]]
    for i, ln in enumerate(lines):
        if i > start and ln == "|" and i + 1 < len(lines) and lines[i + 1].startswith("|t:|"):
            out.append([])
        elif i > start and ln.startswith(REFUSED):
            out.append([])                          # the server's answer to a refused choice is a write of its own
        out[-1].append(ln)
    return out


def _own_switches(request_line: str) -> List[str]:
    """The switches a request offers, as tokens."""
    rq = json.loads(request_line[len("|request|"):])
    out = []
    for p in (rq.get("side") or {}).get("pokemon", []):
        if p.get("active") or str(p.get("condition", "")).startswith("0"):
            continue
        out.append("switch " + p["ident"].split(": ", 1)[1])
    return out


def _own_moves(request_line: str) -> List[str]:
    rq = json.loads(request_line[len("|request|"):])
    act = (rq.get("active") or [{}])[0]
    me = next((p for p in (rq.get("side") or {}).get("pokemon", []) if p.get("active")), {})
    out = []
    for m in act.get("moves", []):
        if m.get("disabled"):
            continue
        mid = m["id"]
        if mid == "hiddenpower":
            mid = next((x for x in me.get("moves", []) if x.startswith("hiddenpower")), mid)
        out.append("move 1" if mid == "recharge" else f"move {mid}")
    return out


def rebuild(path: str, team: str, side: Optional[str] = None, sampler: Any = None,
            log=lambda s: None, state_path: Optional[str] = None) -> Rebuilt:
    """The player's game with its requests rebuilt (module docstring). ``state_path``: a file the progress is
    written to after every write and read back from, so an interrupted rebuild goes on where it stopped."""
    raw = read_log(path)
    side = side or viewer_side(raw)
    names_by = {}
    for ln in raw:
        p = ln.split("|")
        if len(p) > 3 and p[1] == "player" and p[3]:
            names_by.setdefault(p[2], p[3])
    if set(names_by) != {"p1", "p2"}:
        raise GameError("the log names fewer than two players")
    names = (names_by["p1"], names_by["p2"])
    team = named_genders(team, raw, side)
    rewrites: Dict[str, int] = {}
    canon = SV.canonical_lines(raw, SV.sim_header(names, team, side), rewrites)
    segs = writes(canon)
    # a forfeit ends the log with a write the simulator never prints; the game is read up to it, and the forfeit is
    # not a result of the position
    cut_choice: Optional[str] = None
    forfeit = next((i for i, sg in enumerate(segs) if any(ln.startswith("|-message|") and (
        "forfeited" in ln or "lost due to inactivity" in ln) for ln in sg)), None)
    if forfeit is not None:
        sg = segs[forfeit]
        cut = next(k for k, ln in enumerate(sg) if ln.startswith("|-message|") and (
            "forfeited" in ln or "lost due to inactivity" in ln))
        head = sg[:cut]                             # the forfeit can ride on the last update's own message
        whole = any(ln.startswith("|turn|") for ln in head)
        segs = segs[:forfeit] + ([head] if whole else [])
        if not whole:                               # an update the forfeit cut short: our own choice may still show
            cut_choice = IS.intent([head], side)
    from main.value_search.honest_inc import HonestIncSampler

    smp = sampler or HonestIncSampler(playout_check=False)
    requests: List[Optional[str]] = []
    cmds: List[str] = []
    unseen: List[int] = []
    refused_at: List[int] = []
    worlds: List[dict] = []                         # ``_fit``'s worlds: team, report, coordinates
    stop: Optional[dict] = None
    notes: List[str] = []

    def info_of(s: int, tail: List[str], c: List[str]) -> IS.InfoSet:
        lines = [ln for i in range(s) for ln in segs[i] + [requests[i]]] + segs[s] + tail
        return IS.InfoSet(format_id="gen3ou", names=names, side=side, team=team, lines=tuple(lines), cmds=tuple(c))

    first = 0
    if state_path is not None:
        import os
        import pickle

        if os.path.exists(state_path):
            with open(state_path, "rb") as f:
                st0 = pickle.load(f)
            n0 = min(len(st0.get("requests", [])), len(segs))
            if st0.get("team") == team and st0.get("segs", [])[:n0] == segs[:n0]:
                requests, cmds, unseen, worlds = st0["requests"][:n0], st0["cmds"], st0["unseen"], st0["worlds"]
                first = len(requests)
                log(f"resumed after write {first}")
    for s in range(first, len(segs)):
        final = any(ln.startswith("|win|") or ln == "|tie" or ln.startswith("|tie|") for ln in segs[s])
        cands: List[Optional[str]] = [None]
        seen_choice = True
        refused = bool(segs[s]) and segs[s][0].startswith(REFUSED)
        if refused and s > 0 and requests[s - 1] is not None and is_decision(requests[s - 1]):
            # a refused switch (a trap the request could not rule out): the log does not say to whom, and any offered
            # switch draws the same refusal
            cands = list(_own_switches(requests[s - 1]))[:1] or [None]
            refused_at.append(len(cmds))
        elif s > 0 and requests[s - 1] is not None and is_decision(requests[s - 1]):
            tok = IS.intent(segs[s:], side)
            if tok:
                cands = [tok]
            else:
                cands = list(_own_moves(requests[s - 1])) or ["move struggle"]
                seen_choice = False
        got = None
        why: Dict[str, Any] = {}
        for cand in cands:
            c = cmds + ([cand] if cand else [])
            info = info_of(s, [] if final else [PLACEHOLDER], c)
            try:
                got = fit(smp, info, worlds, final)
            except WorldError as e:
                why = {"why": str(e)[:200], **explain(smp, info, getattr(e, "best", None))}
                got = None
                log(f"write {s + 1}/{len(segs)}: no world with our choice {cand!r}: {str(e)[-90:]}")
            if got is not None:
                if cand:
                    if not seen_choice:
                        unseen.append(len(cmds))
                    cmds = c
                break
        if got is None:
            turn = IS.turn_of([ln for i in range(s) for ln in segs[i]])   # the turn the write's lines happened in
            stop = {"segment": s, "turn": turn, **why}
            break
        worlds, rq = got
        requests.append(None if final else rq)
        if state_path is not None:
            with open(state_path + ".tmp", "wb") as f:
                pickle.dump({"segs": segs, "team": team, "requests": requests, "cmds": cmds, "unseen": unseen,
                             "worlds": worlds}, f)
            os.replace(state_path + ".tmp", state_path)
        log(f"write {s + 1}/{len(segs)}: {len(worlds)} worlds" + ("" if seen_choice else " (own choice unseen)"))
    if stop is None and cut_choice and requests and requests[-1] and is_decision(requests[-1]) \
            and len(cmds) == sum(1 for r in requests if r and is_decision(r)) - 1:
        cmds = cmds + [cut_choice]                   # read off the log: the update it began was cut by the forfeit
        notes.append(f"the last choice ({cut_choice}) is read from the log; the forfeit cut its update short")
    n = len(requests)
    lines = [ln for i in range(n) for ln in segs[i] + ([requests[i]] if requests[i] else [])]
    # commands answer decisions; a rebuild that stopped keeps only the commands whose update it reproduced
    info = IS.InfoSet(format_id="gen3ou", names=names, side=side, team=team, lines=tuple(lines), cmds=tuple(cmds))
    steps = build_steps(info)
    result, ended = result_of(lines, names, side) if stop is None else (None, "open")
    if forfeit is not None and stop is None:
        result, ended = result_of(raw, names, side)[0], "forfeit"
    notes.append("the requests, and so every row, pick and estimate, are REBUILT by the simulator from the replay and "
                 "the player's team")
    if rewrites:
        notes.append("lines the public server spells otherwise than the pinned simulator were put back in its form: "
                     + ", ".join(f"{k} x{v}" for k, v in sorted(rewrites.items())))
    if refused_at:
        notes.append(f"at {len(refused_at)} decisions the server refused a switch (trapped); the log does not name the "
                     "Pokemon asked for, and the first one offered stands in")
    if unseen:
        notes.append(f"at {len(unseen)} decisions the player's own choice never executed (knocked out or unable to "
                     "move first); a move that reproduces the lines stands in")
    game = Game(info=info, steps=steps, rows=None, masks=None, result=result, ended_by=ended, source=str(path),
                notes=notes)
    logs = []
    for w in worlds:
        tw, r = w["team"], w["rep"]
        lg = {"format_id": "gen3ou", "seed": r["seed"], "names": list(names),
              "teams": [team, tw] if side == "p1" else [tw, team], "cmds": list(r["cmds"]),
              "reseed": [list(x) for x in r["reseed"]]}
        if r.get("rolls"):
            lg["rolls"] = [list(x) for x in r["rolls"]]
        logs.append(lg)
    return Rebuilt(game=game, unseen_own=unseen, stop=stop, notes=notes, segments_total=len(segs), logs=logs)
