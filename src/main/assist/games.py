"""Questions about the owner's saved games, live and finished: what was played, what our pick was, what was clearly bad.

    python -m main.assist.games                          # the games, newest first
    python -m main.assist.games show last                # every decision of the newest game, in words
    python -m main.assist.games show live --turn 12      # the game being played now (the file is a turn behind the battle)
    python -m main.assist.games show ID --turns 5-9      # ID: a game's id, or its first digits
    python -m main.assist.games show last --overrides    # also --swings P, --unseen, --failed; given together, all must hold
    python -m main.assist.games check last               # the choices that could not work, by rule (check all: every game)

``--json`` prints the same as data. It only reads: no file is locked, written or moved, and a piece still being written is
left for the next look. Games on our own servers (``head.where`` is ``demo`` or ``local``) are left out unless
``--include-demo``; so are the ids in ``not_the_owners.txt`` beside the games (one a line, ``#`` for a remark), unless named.
``game_notes.json`` beside them holds what we wrote about a game: ``{"<id>": {"note": "...", "ignore_result": true}}``.
A game the owner forfeited ends in "forfeit", never in a loss; one marked inconclusive (in the game, or by "ignore_result")
is neither a win nor a loss. The rules of ``check`` are ``choice_rules.py``'s. No room id is in the files, and none is printed.
"""
from __future__ import annotations

import argparse
import calendar
import json
import re
import sys
import time
from pathlib import Path
from typing import Any, Dict, List, Optional, Set, Tuple

from main.assist import saved_games as G

#: A game with no end whose last piece came this recently is being played now.
LIVE_SECONDS = 15 * 60
NOT_THE_OWNERS = "not_the_owners.txt"
NOTES = "game_notes.json"
FILE = re.compile(r"^([0-9a-f]{20})\.jsonl(\.gz)?$")
#: Lines that open the next thing that happens in a turn: what follows a move belongs to it up to one of these.
MAJOR = ("move", "switch", "drag", "cant", "faint", "", "upkeep", "turn", "win", "tie")


# -- reading ---------------------------------------------------------------------------------------------------------------
def read(path: Path) -> Dict[str, Any]:
    """A game's file as far as it is whole: ``read_game``, but for a last piece that is still being written."""
    try:
        data = G.read_bytes(path)
    except FileNotFoundError:                                # it ended between the listing and now, and was gzipped
        path = path.with_name(path.name.removesuffix(".gz") + ("" if path.suffix == ".gz" else ".gz"))
        data = G.read_bytes(path)
    heads, end, bad = G._scan(data)
    events: List[Dict[str, Any]] = []
    pos = 0
    for h in heads:
        pos = data.index(b"\n", pos) + 1
        events += [json.loads(ln) for ln in data[pos:pos + h["bytes"]].decode().splitlines()]
        pos += h["bytes"]
    over = any(e["k"] == "end" for e in events)
    heard = calendar.timegm(time.strptime(heads[-1]["received"], "%Y-%m-%dT%H:%M:%SZ")) if heads else 0
    state = "finished" if over else "live" if time.time() - heard < LIVE_SECONDS else "unfinished"
    return {"game": path.name.split(".")[0], "pieces": heads, "events": events, "state": state, "damaged": bad == "damaged", "note": {}}


def files(root: Path) -> Dict[str, Path]:
    """Game id -> its file (the gzipped one when, for a moment, both are there)."""
    out: Dict[str, Path] = {}
    for p in sorted(root.iterdir()) if root.is_dir() else []:
        m = FILE.match(p.name)
        if m:
            out[m.group(1)] = p
    return out


def not_the_owners(root: Path) -> Set[str]:
    p = root / NOT_THE_OWNERS
    return {ln.split("#")[0].strip() for ln in p.read_text().splitlines()} - {""} if p.exists() else set()


def notes(root: Path) -> Dict[str, Dict[str, Any]]:
    """What we wrote about games, by id. A file that is not of that shape is refused: a note must not be lost unseen."""
    p = root / NOTES
    if not p.exists():
        return {}
    try:
        got: Dict[str, Dict[str, Any]] = json.loads(p.read_text())
        if not all(re.fullmatch(r"[0-9a-f]{20}", k) and set(v) <= {"note", "ignore_result"} and isinstance(v.get("note", ""), str)
                   and isinstance(v.get("ignore_result", False), bool) for k, v in got.items()):
            raise ValueError("an entry is not {id: {note, ignore_result}}")
    except (ValueError, AttributeError, TypeError) as exc:
        raise SystemExit(f"{p}: {exc}") from None
    return got


def ending(game: Dict[str, Any]) -> Dict[str, Any]:
    """How the game ended. ``result``: what counts (``win``, ``loss``, ``tie``; ``forfeit``: the owner gave up;
    ``inconclusive``: neither a win nor a loss), ``server_result``: what the server said, ``how`` / ``by`` (``us``, ``them``),
    ``early``: the same in words, ``said``: false when the server sent no result and the add-on wrote the end itself, from the
    forfeit it saw sent (``server_result`` is then ``None``), ``win_when_left``: of an inconclusive game, the win estimate when the owner left it.

    Inconclusive is ``saved_games.inconclusive``'s to say; where the game carries no mark, set or taken back, our own note's
    ``ignore_result`` means the same."""
    ev = game["events"]
    end: Dict[str, Any] = next((e for e in ev if e["k"] == "end"), {})
    how, by, said = end.get("how"), end.get("by"), {"forfeit": "forfeited", "inactivity": "lost due to inactivity"}.get(end.get("how", ""))
    if how is None or (said and by is None):                 # (an add-on before 1.2.4: the server's own message says it)
        name = next((e["name"] for e in ev if e["k"] == "head"), None)
        for ln in (ln for e in ev if e["k"] == "in" for ln in e["lines"] if G.keyword(ln) in ("-message", "message")):
            m = next((m for m in G.MESSAGES if ln.split("|", 2)[2] in (f"{name}{m}", f"{G.OPPONENT}{m}")), None)
            if m is not None:
                how = "forfeit" if "forfeited" in m else "inactivity" if "inactivity" in m else "name"
                by, said = "them" if ln.split("|", 2)[2] == f"{G.OPPONENT}{m}" else "us", m.strip(" .")
    mark = next((e for e in reversed(ev) if e["k"] == "mark" and e.get("on") == "game" and e.get("mark") == "inconclusive"), None)
    void = G.inconclusive(game) if mark is not None else bool(game["note"].get("ignore_result"))
    left = mark.get("win") if mark is not None else next((e["win"] for e in reversed(ev) if e["k"] == "advice" and e["status"] == "ok"), None)
    heard = end.get("said") is not False
    early = f"{'you' if by == 'us' else 'they'} {said}" if said and by else None
    return {"result": "inconclusive" if void else "forfeit" if (how, by) == ("forfeit", "us") else end.get("result"), "server_result": end.get("result") if heard else None, "said": heard if end else None,
            "how": how, "by": by, "early": early if heard else f"{early} (the server's result was not received)", "win_when_left": left if void else None}


def record(rows: List[Dict[str, Any]]) -> Dict[str, Any]:
    """The record of the games listed; the inconclusive ones beside it, each with the win estimate when it was left."""
    count = {k: sum(s["result"] == k for s in rows) for k in ("win", "loss", "tie", "forfeit", "inconclusive")}
    return {**count, "inconclusive_win_estimates": [s["win_when_left"] for s in rows if s["result"] == "inconclusive"]}


# -- one game's decisions --------------------------------------------------------------------------------------------------
def _side(ident: str) -> str:
    return ident[:2]


def _action(span: List[str], side: str) -> Tuple[Optional[str], Optional[str]]:
    """What a side did in these lines: (in words, "switch" | "move" | None). A Pokemon sent in for a fainted one is no choice."""
    for ln in span:
        f = ln.split("|")[1:]
        if len(f) < 2 or _side(f[1]) != side:
            continue
        # (a move that another move called is not what was chosen; the later turns of Outrage and its kind are)
        if f[0] == "move" and not any(x.startswith("[from]") and "lockedmove" not in x for x in f[3:]):
            return f"used {f[2]}", "move"
        if f[0] == "switch":
            return f"switched to {f[2].split(',')[0]}", "switch"
        if f[0] == "cant":
            return f"could not move ({f[2].removeprefix('move: ')})" + (f" with {f[3]}" if len(f) > 3 else ""), "move"
        if f[0] == "faint":
            return "fainted before it could act", None
    return None, None


def _failed(span: List[str], us: str) -> Optional[str]:
    """How our own action came to nothing, as the battle's lines say it, or None. (A miss is luck, and is not one.)"""
    them = "p2" if us == "p1" else "p1"
    ours = False
    for ln in span:
        f = ln.split("|")[1:]
        if not f:
            continue
        if f[0] in MAJOR:
            if ours:
                return None
            if f[0] == "cant" and _side(f[1]) == us:
                return f"it could not move ({f[2].removeprefix('move: ')})"
            ours = f[0] == "move" and _side(f[1]) == us
        elif ours and f[0] == "-fail":
            return "it failed"
        elif ours and f[0] == "-immune" and _side(f[1]) == them:
            return "it had no effect"
        elif ours and f[0] == "-notarget":
            return "it had no target"
        elif ours and f[0] == "-activate" and _side(f[1]) == them and f[2].removeprefix("move: ") in ("Protect", "Detect", "Safeguard"):
            return f"it was stopped by {f[2].removeprefix('move: ')}"
    return None


def _position(board: Any) -> Optional[Dict[str, Any]]:
    if board is None:
        return None
    w = board.world
    fields = [w["weather"].lower()] if w["weather"] != "NONE" else []
    for side, whose in (("our", "our"), ("opp", "their")):
        fields += [f"{whose} side has {w[f'{side}_spikes']} Spikes"] if w[f"{side}_spikes"] else []
        fields += [f"{whose} {n.replace('_', ' ').title()}" for n in ("reflect", "light_screen", "safeguard", "mist") if w[f"{side}_{n}"]]

    def one(m: Any) -> Optional[Dict[str, Any]]:
        return None if m is None else {"species": m.species.capitalize(), "hp": m.hp, "status": m.status.lower() or None, "states": sorted(m.states), "boosts": m.boosts}
    return {"us": one(board.us), "them": one(board.them), "field": fields}


def decisions(game: Dict[str, Any]) -> List[Dict[str, Any]]:
    """Every decision of a game, oldest first; the last may still be open. Keys that begin with ``_`` are for the rules."""
    from main.assist import choice_rules as R
    us = next((e["side"] for e in game["events"] if e["k"] == "head"), "p1")
    them = "p2" if us == "p1" else "p1"
    out: List[Dict[str, Any]] = []
    by_rqid: Dict[Any, Dict[str, Any]] = {}
    fin = ending(game)
    moved = R.layout_moved([e for e in game["events"] if e["k"] == "head"])
    turn = 0
    for e in game["events"]:
        k = e["k"]
        d = by_rqid.get(e.get("rqid"))
        if k == "in":
            for ln in e["lines"]:
                if ln.startswith("|turn|"):
                    turn = int(ln.split("|")[2])
                if not ln.startswith("|request|"):
                    if out and not e.get("rejoin"):
                        out[-1]["_span"].append((e["seq"], ln))
                    continue
                q = json.loads(ln[9:] or "null") or {}
                if q.get("wait") or not q.get("side"):
                    continue
                if q.get("rqid") in by_rqid:                  # the same one again: after a reload, or a refused switch (now marked trapped)
                    by_rqid[q["rqid"]]["_request_after"] = q
                    continue
                d = {"turn": turn, "rqid": q.get("rqid"), "forced": bool(q.get("forceSwitch")), "seen": None, "choice": None, "inferred": None,
                     "no_choice": None, "choice_p": None, "pick": None, "pick_p": None, "net_pick": None, "agreed": None, "pick_visible": None, "pick_visible_s": None, "tab": None, "mark": None, "note": None,
                     "refused": [], "win": None, "win_next": None, "win_change": None, "expected": None, "no_advice": None,
                     "_request": q, "_span": [], "_calc": None, "_intent": [], "_advice": None, "_outs": []}
                out.append(d)
                by_rqid[d["rqid"]] = d
        elif d is None:
            continue
        elif k == "advice":
            if e["status"] == "ok":
                d.update(_advice=e, pick=e["pick"], pick_p=e["probs"].get(e["pick"]), net_pick=e.get("net_pick"), win=e["win"], no_advice=None)
            elif d["_advice"] is None:
                d["no_advice"] = f"{e['status']}: {e.get('why')}"
        elif k == "shown":
            v = e["view"]
            if v.get("calc") and not v["calc"].get("error"):
                d["_calc"] = v["calc"]
            d["_intent"] = v.get("intent") or d["_intent"]
        elif k == "out":
            d["_outs"].append(e)
        elif k == "mark":
            if e.get("on") == "decision":                     # (the others are about the whole game)
                d["mark"] = e.get("mark")
        elif k == "note":
            d["note"] = e.get("text")
        elif k == "decision":
            ms = e.get("pick_visible_ms_before_choice")
            d.update(turn=e["turn"], seen=bool(e.get("seen")), choice=(e.get("final") or e.get("final_text")) if e.get("seen") else None, inferred=e.get("inferred"),
                     agreed=e.get("agreed"), pick_visible=e.get("pick_visible_at_choice"), pick_visible_s=None if ms is None else ms / 1000, tab=e.get("tab"))
            d["no_choice"] = G.no_choice_because(game, e)
            if d["no_choice"] is not None:
                d["seen"] = None                              # nothing was missed: what the owner did here is known
            if "mark" in e:                                  # the mark of the choice that stood; an earlier tap may have been taken back
                d["mark"] = e["mark"] or "not marked"
            for c in e["choices"]:
                if c["outcome"] == "refused":
                    said = next((ln for seq, ln in d["_span"] if seq > c["seq"] and ln.startswith("|error|") and "Can't undo" not in ln), "")
                    d["refused"].append({"choice": c["token"] or c["text"], "why": said.split("|", 2)[2] if said else None})
    for i, d in enumerate(out):
        a = d["_advice"]
        later = next((x["win"] for x in out[i + 1:] if x["win"] is not None), None)
        if d["win"] is not None and later is not None:
            d.update(win_next=later, win_change=later - d["win"])
        played = d["choice"] or d["inferred"]
        if a is not None and played is not None:
            d["choice_p"] = a["probs"].get(played)
        span = [ln for _, ln in d.pop("_span")]
        if d["seen"] is None and d["_outs"] and not d["_outs"][-1]["text"].startswith("/undo"):
            d["choice"] = d["_outs"][-1]["text"]               # sent, and the turn has not gone on yet
        if not d["forced"] and d["_intent"]:
            d["expected"] = {"action": d["_intent"][0]["label"], "p": d["_intent"][0]["p"]}
        d["actual"], d["_actual_kind"] = (None, None) if d["forced"] else _action(span, them)
        d["ours"] = _action(span, us)[0]
        d["failed"] = _failed(span, us) or ("it was refused" if d["refused"] else None)
        last = i == len(out) - 1
        d["result"], d["ended_early"] = (fin["result"], fin["early"]) if last else (None, None)
        d["forfeited"] = last and (fin["how"], fin["by"]) == ("forfeit", "us")
        if d["forfeited"] and d["seen"] is None:              # (also when the add-on wrote no summary of this decision)
            d.update(choice=None, no_choice="you forfeited on this turn")
        board = None
        why: Optional[str] = "there was no advice, so no position was saved"
        if a is not None and moved is not None:
            why = moved
        elif a is not None:
            try:
                board = R.read_row(a["frame"]["b64"])
                why = R.why_not_trusted(board, d["_request"], d["_calc"])
            except ValueError as exc:
                why = str(exc)
        d["_board"] = board if why is None else None
        d["position"], d["position_unread"] = _position(d["_board"]), why
    return out


# -- the questions ---------------------------------------------------------------------------------------------------------
def summary(game: Dict[str, Any]) -> Dict[str, Any]:
    ev = game["events"]
    head: Dict[str, Any] = next((e for e in ev if e["k"] == "head"), {})
    end: Dict[str, Any] = next((e for e in ev if e["k"] == "end"), {})
    ds = [e for e in ev if e["k"] == "decision"]
    over = [e for e in ds if e.get("agreed") is False]
    fin = ending(game)
    unseen = [e for e in ds if not e.get("seen") and G.no_choice_because(game, e) is None]
    return {"game": game["game"], "t": head.get("t"), "date": time.strftime("%Y-%m-%d %H:%M", time.localtime(head["t"] / 1000)) if head.get("t") else None,
            "state": game["state"], "damaged": game["damaged"], "where": head.get("where"), "turns": end.get("turns", max(G.turns(game), default=0)),
            **fin, "note": game["note"].get("note"), "decisions": len(ds), "overrides": len(over), "overrides_with_the_pick_on_screen": sum(e.get("pick_visible_at_choice") is True for e in over),
            "unseen": len(unseen), "model": (head.get("model") or {}).get("name"), "model_sha256": (head.get("model") or {}).get("sha256"),
            "addon": (head.get("versions") or {}).get("addon")}


def check(game: Dict[str, Any], ds: List[Dict[str, Any]]) -> Dict[str, Any]:
    """The clearly bad choices, the owner's and the model's alike; the bets on a switch; what could not be checked."""
    from main.assist import choice_rules as R
    bad: List[Dict[str, Any]] = []
    bets: List[Dict[str, Any]] = []
    unchecked: List[Dict[str, Any]] = []
    for d in ds:
        at = {"game": game["game"], "turn": d["turn"], "rqid": d["rqid"]}
        for r in d["refused"]:
            rule = "a refused switch" if "switch" in r["choice"] else "a move that could not be used"
            why = r["why"] or "the server refused it"
            token = r["choice"]
            if token.startswith("move "):
                why = R.not_usable(R.move_key(token[5:]), d.get("_request_after") or d["_request"], d["_board"]) or why
            who = ["owner"] + (["model"] if d["pick"] == token or (d["pick"] or "").startswith("switch ") and "trapped" in why else [])
            bad.append({**at, "who": who, "choice": token, "rule": rule, "why": why, "happened": "it was refused"})
        if not d["forced"] and (d["_board"] is None or d["_calc"] is None):
            unchecked.append({**at, "why": d["position_unread"] or "the panel showed no damage numbers"})
        said: Dict[str, List[str]] = {}
        for name, token in (("owner", d["choice"] or d["inferred"]), ("model", d["pick"])):
            if token and not any(name in b["who"] and b["rqid"] == d["rqid"] and (b["choice"] == token or name == "model") for b in bad):
                said.setdefault(token, []).append(name)
        for token, whose in said.items():
            j = R.judge(token, d, d["_board"])
            if j is None:
                continue
            item = {**at, "who": whose, "choice": token, "rule": j["rule"], "why": j["why"],
                    "happened": (d["failed"] or "the battle's lines show no failure") if "owner" in whose and d["ours"] else None}
            if j["bet"]:
                bets.append({**item, "bet": j["bet"], "they": d["actual"], "they_switched": d["_actual_kind"] == "switch"})
            else:
                bad.append({**item, "they": d["actual"]})
        for name in R.shown_through_our_substitute(d, d["_board"]):
            bad.append({**at, "who": ["panel"], "choice": f"their {name}", "rule": "a KO shown through a Substitute",
                        "why": "the panel gave it a KO on us, and our Substitute was up", "happened": None})
    return {"game": game["game"], "decisions": len(ds), "bad": bad, "bets_on_a_switch": bets, "not_checked": unchecked}


def public(d: Dict[str, Any]) -> Dict[str, Any]:
    return {k: v for k, v in d.items() if not k.startswith("_")}


# -- in words --------------------------------------------------------------------------------------------------------------
def _pct(p: Optional[float]) -> str:
    return "?" if p is None else ">99%" if 0.995 <= p < 1 else "<1%" if 0 < p < 0.005 else f"{p:.0%}"


def _ended(result: str, early: Optional[str]) -> str:
    return early if result == "forfeit" and early else f"{result} ({early})" if early else result


def _mon(m: Optional[Dict[str, Any]]) -> str:
    if m is None:
        return "nobody"
    more = [m["status"]] if m["status"] else []
    more += [s for s in m["states"]] + [f"{k} {v}" for k, v in m["boosts"].items()]
    return f"{m['species']} {m['hp']:.0f}%" + (f" ({', '.join(more)})" if more else "")


def decision_in_words(d: Dict[str, Any]) -> str:
    p = d["position"]
    out = [f"Turn {d['turn']}{' (a forced switch)' if d['forced'] else ''}: "
           + (f"our {_mon(p['us'])} against their {_mon(p['them'])}" + (f"; {', '.join(p['field'])}" if p["field"] else "") if p else f"position not read: {d['position_unread']}")]
    first = f" (the network's own first choice, {d['net_pick']}, was put aside: we were trapped or likely to be)" if d["net_pick"] else ""
    out.append(f"  our pick: {d['pick']} {_pct(d['pick_p'])}{first}" if d["pick"] else f"  our pick: none ({d['no_advice'] or 'no answer yet'})")
    if d["seen"]:
        seen = "" if d["pick_visible_s"] is None else f"; our pick had been on screen {d['pick_visible_s']:.1f} s" \
            + ("" if d["pick_visible"] else f" (not on screen when you chose{': the tab was hidden' if d['tab'] == 'hidden' else ''})")
        out.append(f"  you: {d['choice']}" + (", the same" if d["agreed"] else f" (the model gave it {_pct(d['choice_p'])})" if d["pick"] else "") + seen)
        if d["forfeited"]:
            out.append("  you forfeited on this turn" + ("" if d["ours"] else ", before it was played"))
    elif d["seen"] is False:
        out.append("  you: your choice was not seen" + (f"; the battle shows {d['inferred']} (the model gave it {_pct(d['choice_p'])})" if d["inferred"] else ""))
    elif d["no_choice"]:
        out.append(f"  {d['no_choice']}")
    else:
        out.append(f"  you: {d['choice']}, sent; the turn has not been saved yet" if d["choice"] else "  you: not chosen yet")
    out += [f"  refused: {r['choice']}" + (f" ({r['why']})" if r["why"] else "") for r in d["refused"] if not d["no_choice"]]
    out += [f"  your mark: {d['mark']}"] if d["mark"] else []
    out += [f"  your note: {d['note']}"] if d["note"] else []
    if d["failed"] and not d["no_choice"]:
        out.append(f"  what became of it: {d['failed']}")
    if not d["forced"] and not (d["no_choice"] and d["refused"]):       # (after a refusal the turn goes on in the next decision)
        e = d["expected"]
        out.append(f"  them: expected {e['action'] + ' ' + _pct(e['p']) if e else 'nothing (no prediction)'}; {'they ' + d['actual'] if d['actual'] else 'what they did is not in the file'}")
    if d["win"] is not None:
        out.append(f"  win estimate {_pct(d['win'])}" + (f", then {_pct(d['win_next'])} ({100 * d['win_change']:+.0f} points)" if d["win_change"] is not None else "")
                   + (f"; the game ended: {_ended(d['result'], d['ended_early'])}" if d["result"] else ""))
    return "\n".join(out)


def summary_in_words(s: Dict[str, Any]) -> str:
    return (f"{s['game']}  {s['date'] or '?':16}  {s['state'] + (' DAMAGED' if s['damaged'] else ''):10}  {s['turns']:3} turns  {s['result'] or '-':12}  "
            f"{s['overrides']} overrides of {s['decisions']} (pick on screen for {s['overrides_with_the_pick_on_screen']})"
            + (f", {s['unseen']} not seen" if s["unseen"] else "") + f"  {s['model'] or 'no model'} ({(s['model_sha256'] or '?')[:8]}), add-on {s['addon']}"
            + (f", {s['where']}" if s["where"] != "public" else "") + (f"; {s['early']}" if s["early"] and (s["result"], s["early"]) != ("forfeit", "you forfeited") else "")
            + (f"; win estimate when left {_pct(s['win_when_left'])}" if s["result"] == "inconclusive" else "")
            + (f"\n    note: {s['note']}" if s["note"] else ""))


def record_in_words(r: Dict[str, Any]) -> str:
    return f"record: {r['win']} won, {r['loss']} lost" + (f", {r['tie']} tied" if r["tie"] else "") + (f", {r['forfeit']} forfeited by you" if r["forfeit"] else "") \
        + f"; {r['inconclusive']} inconclusive" + (f" (win estimate when left: {', '.join(map(_pct, r['inconclusive_win_estimates']))})" if r["inconclusive"] else "")


def check_in_words(c: Dict[str, Any]) -> str:
    who = {("owner",): "you", ("model",): "our pick", ("owner", "model"): "you and our pick", ("panel",): "the panel"}

    def line(b: Dict[str, Any]) -> str:
        return f"  turn {b['turn']}, {who[tuple(b['who'])]}: {b['choice']}: {b['why']}" + (f" -> {b['happened']}" if b["happened"] else "")
    out = [f"{c['game']}: {c['decisions']} decisions checked, {len(c['bad'])} clearly bad"] + [f"{line(b)} [{b['rule']}]" for b in c["bad"]]
    if c["bets_on_a_switch"]:
        out.append(" a bet on a switch (it fails on the Pokemon that was in; not an error):")
        out += [f"{line(b)}; {b['bet']}; they {b['they'] or '?'}" for b in c["bets_on_a_switch"]]
    if c["not_checked"]:
        out.append(f" {len(c['not_checked'])} not checked: " + "; ".join(f"turn {x['turn']}, {x['why']}" for x in c["not_checked"]))
    return "\n".join(out)


# -- the command -----------------------------------------------------------------------------------------------------------
def _turns(text: str) -> Tuple[int, int]:
    m = re.fullmatch(r"(\d+)-(\d+)", text)
    if not m:
        raise argparse.ArgumentTypeError("a range of turns is written 5-9")
    return int(m.group(1)), int(m.group(2))


def main(argv: Optional[List[str]] = None) -> int:
    ap = argparse.ArgumentParser(prog="python -m main.assist.games", description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("cmd", nargs="?", choices=("list", "show", "check"), default="list")
    ap.add_argument("game", nargs="?", default="last", help="a game's id or its first digits, last, live, or (with check) all")
    ap.add_argument("--turn", type=int, help="this turn only")
    ap.add_argument("--turns", type=_turns, metavar="A-B", help="these turns only")
    ap.add_argument("--overrides", action="store_true", help="the owner chose something else than our pick")
    ap.add_argument("--swings", type=float, metavar="P", help="the win estimate moved by at least P points by the next decision")
    ap.add_argument("--unseen", action="store_true", help="the owner's choice was not seen")
    ap.add_argument("--failed", action="store_true", help="the owner's action came to nothing, or was refused (a miss is not counted)")
    ap.add_argument("--lines", action="store_true", help="with show: the battle's own lines of each turn too")
    ap.add_argument("--include-demo", action="store_true", help="also games on our own servers that were saved in this folder (before 1.4.1; later ones have a folder of their own: --dir)")
    ap.add_argument("--dir", type=Path, help="the folder (default: the owner's saved games)")
    ap.add_argument("--json", action="store_true")
    a = ap.parse_args(argv)
    root = a.dir if a.dir is not None else G.games_dir()

    def say(x: Any) -> None:
        text = x if isinstance(x, str) else json.dumps(x, indent=1)
        print(G.ROOM_ID.sub("(a room)", text))               # (none is ever saved; this holds even for a file that went wrong)

    paths, skip, noted = files(root), not_the_owners(root), notes(root)
    named = a.cmd != "list" and a.game not in ("last", "live", "all")
    if named:
        found = [g for g in paths if re.fullmatch(r"[0-9a-f]+", a.game) and g.startswith(a.game)]
        if len(found) != 1:
            print(f"{'no saved game' if not found else f'{len(found)} saved games'} with an id that begins with {a.game!r}", file=sys.stderr)
            return 1
        games = [read(paths[found[0]])]
    else:
        every = [read(p) for p in paths.values()]
        own = [g for g in every if g["game"] not in skip]
        games = [g for g in own if a.include_demo or next((e["where"] for e in g["events"] if e["k"] == "head"), "public") == "public"]
        games.sort(key=lambda g: (next((e["t"] for e in g["events"]), 0), g["game"]), reverse=True)
        left = [f"{n} {what}" for n, what in ((len(own) - len(games), "on our own servers (--include-demo)"), (len(every) - len(own), f"listed in {NOT_THE_OWNERS}")) if n]
        if left:
            print(f"not shown: {', '.join(left)}", file=sys.stderr)
    for g in games:
        g["note"] = noted.get(g["game"], {})
    if a.cmd == "list":
        rows = [summary(g) for g in games]
        say({"games": rows, "record": record(rows)} if a.json else "\n".join([*map(summary_in_words, rows), record_in_words(record(rows))]) if rows else "no saved games")
        return 0
    if a.game == "live":
        games = [g for g in games if g["state"] == "live"]
    if not games:
        print("no game is being played now" if a.game == "live" else "no saved games", file=sys.stderr)
        return 1
    lo, hi = a.turns if a.turns else (a.turn, a.turn) if a.turn is not None else (0, 10 ** 9)

    def wanted(d: Dict[str, Any]) -> bool:
        return (lo <= d["turn"] <= hi and (not a.overrides or d["agreed"] is False) and (not a.unseen or d["seen"] is False) and (not a.failed or d["failed"] is not None)
                and (a.swings is None or (d["win_change"] is not None and 100 * abs(d["win_change"]) >= a.swings)))
    checked = []
    for g in games if a.game == "all" else games[:1]:
        if not g["events"]:
            print(f"{g['game']}: nothing in it can be read yet", file=sys.stderr)
            continue
        if g["damaged"]:
            print(f"{g['game']}: the file is damaged after piece {len(g['pieces']) - 1}; what comes before it is shown", file=sys.stderr)
        ds = [d for d in decisions(g) if wanted(d)]
        if a.cmd == "check":
            checked.append(check(g, ds))
        elif a.json:
            say({**summary(g), "shown": [public(d) for d in ds]})
        else:
            say(summary_in_words(summary(g)))
            told: Set[int] = set()
            for d in ds:
                say(decision_in_words(d))
                if a.lines and d["turn"] not in told:
                    told.add(d["turn"])
                    say("  " + G.describe_turn(g, d["turn"]).replace("\n", "\n  "))
            if not ds:
                say("no decision of this game fits")
    if a.cmd == "check":
        say(checked if a.json else "\n".join(map(check_in_words, checked)))
    return 0


if __name__ == "__main__":
    sys.exit(main())
