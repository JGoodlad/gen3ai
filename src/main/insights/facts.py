"""A finished game as a FACT SHEET, by code alone: every decision, what differed, what could not work by rule, the large
swings, the luck report and the split when another tool has written them, the owner's marks and notes.

The sheet is written twice: ``<id>.facts.json`` (the data) and ``<id>.facts.txt`` (what a reviewer reads). The text is
cut into blocks, one for the game and one for each turn, and **each number is printed in one form only**
(a probability as ``12.3%``, a change as ``+4.5``, HP as ``67%``). ``numbers`` in the data holds, block by block, every
number the text shows: it is the whole of what a review may quote (``review.check``).

Nothing here is a verdict. A choice the rules say could not work is listed as that; a judge's verdict is shown only
when the judge's own test has passed (``<id>.judge.json``, written by the luck tracker, read as a file).
"""
from __future__ import annotations

import hashlib
import json
import re
from pathlib import Path
from typing import Any, Dict, List, Optional, Set, Tuple

from main.assist import games as V
from main.assist import saved_games as G
from main.insights import store

SCHEMA = "gen3ai_game_facts_v1"
#: Raised when the sheet's content changes for the same game: sheets made by an older number are out of date.
MADE_BY = 4
#: A change of the win estimate of at least this much, by the next decision, is a swing.
SWING = 0.10
#: Options and expectations below this share are counted, not listed.
SHOWN_P = 0.001
PHASES = (("early", 5), ("middle", 3), ("late", 1))           # by the Pokemon left on the side that has fewer
TEAM = 6
#: One number as a review may write it: digits, one decimal point, a sign, a percent sign. Never part of a word or an id.
#: Where it is unsure (the two ends of "40-45%", the parts of a date) it reads a number: a refusal too many is the safe side.
NUMBER = re.compile(r"(?<![A-Za-z0-9_.,:/])(?:(?<![A-Za-z0-9])[+\u2212-])?\d+(?:\.\d+)?%?(?![A-Za-z0-9_])")


# -- the one form of each number -------------------------------------------------------------------------------------------
def pct(p: Optional[float]) -> str:
    return "?" if p is None else f"{100 * p:.1f}%"


def points(x: Optional[float]) -> str:
    return "?" if x is None else f"{100 * x:+.1f}"


def numbers_in(text: str) -> List[str]:
    """The numbers of a text, each as written but for the minus sign's spelling."""
    return [m.group(0).replace("\u2212", "-") for m in NUMBER.finditer(text)]


# -- what a choice is, in one word ------------------------------------------------------------------------------------------
def action_class(token: Optional[str]) -> Optional[str]:
    """``switch``, or what kind of move: ``attack``, ``status``, ``setup``, ``protect``, ``phaze``, ``hazard``, ``recover``, ``other``."""
    if not token:
        return None
    kind, _, name = token.partition(" ")
    if kind == "switch":
        return "switch"
    if kind != "move":
        return "other"
    from agents.gen3_data import moves
    from main.assist.choice_rules import move_key
    try:
        m = moves.get(move_key(name))
    except (KeyError, ValueError):
        return "other"
    if m is None:
        return "other"
    for word, yes in (("protect", m.is_protect), ("phaze", m.is_phaze), ("hazard", m.is_hazard), ("recover", m.is_heal or m.id in ("rest", "wish")),
                      ("attack", m.is_damaging), ("setup", m.is_boost), ("status", bool(m.status_inflicted))):
        if yes:
            return word
    return "other"


# -- reading beside the game -----------------------------------------------------------------------------------------------
def _sidecar(path: Path, schema: str) -> Tuple[Optional[Dict[str, Any]], Optional[str]]:
    """(the file's data, None) or (None, why it is not used)."""
    if not path.exists():
        return None, f"no {path.name.split('.', 1)[1]} beside the game yet"
    try:
        data = json.loads(path.read_text())
    except ValueError as exc:
        return None, f"{path.name} is not JSON ({exc})"
    if not isinstance(data, dict) or data.get("schema") != schema:
        return None, f"{path.name} is not of schema {schema}"
    return data, None


def _counts(game: Dict[str, Any]) -> Tuple[Dict[Any, Dict[str, Any]], List[str], List[str]]:
    """Per request: how many of each side had fainted and how many of theirs had been seen when it was asked, and who fainted
    between it and the next request (``gone``: species, ours and theirs); our six; theirs seen in all."""
    us = next((e["side"] for e in game["events"] if e["k"] == "head"), "p1")
    fainted = {"p1": 0, "p2": 0}
    seen: List[str] = []
    ours: List[str] = []
    at: Dict[Any, Dict[str, Any]] = {}
    active: Dict[str, str] = {}
    now: Optional[Dict[str, Any]] = None
    for e in game["events"]:
        if e["k"] != "in" or e.get("rejoin"):
            continue
        for ln in e["lines"]:
            f = ln.split("|")[1:]
            if not f:
                continue
            if f[0] == "faint" and len(f) > 1:
                fainted[f[1][:2]] += 1
                if now is not None:
                    now["gone"]["ours" if f[1][:2] == us else "theirs"].append(active.get(f[1][:2], "?"))
            elif f[0] in ("switch", "drag") and len(f) > 2:
                name = active[f[1][:2]] = f[2].split(",")[0]
                seen += [name] if name not in seen and f[1][:2] != us else []
            elif f[0] == "request":
                q = json.loads(ln[9:] or "null") or {}
                if q.get("side") and not ours:
                    ours = [p["details"].split(",")[0] for p in q["side"]["pokemon"]]
                if q.get("side") and not q.get("wait") and q.get("rqid") not in at:
                    them = "p2" if us == "p1" else "p1"
                    now = at[q["rqid"]] = {"ours": TEAM - fainted[us], "theirs": TEAM - fainted[them], "theirs_seen": len(seen), "gone": {"ours": [], "theirs": []}}
    return at, ours, seen


def _dice(luck: Dict[str, Any]) -> Tuple[List[Dict[str, Any]], bool]:
    """The report's largest single dice, and whether their size is the corrected one (``headline_events``, the luck tracker's
    own rule) or the raw one (``top_events``: the report's factor is not applied to them)."""
    return (luck["headline_events"], True) if luck.get("headline_events") else (luck.get("top_events", []), False)


def phase_of(left: Optional[Dict[str, int]]) -> Optional[str]:
    if left is None:
        return None
    fewer = min(left["ours"], left["theirs"])
    return next((name for name, at_least in PHASES if fewer >= at_least), "late")


def sources(game: str, path: Path, note: Dict[str, Any], question: Optional[Dict[str, Any]]) -> Dict[str, Optional[str]]:
    """What a sheet was made from, by hash: the game's file, the files beside it, the owner's note and question. A sheet whose
    sources differ from these is out of date."""
    out = {p.name.removesuffix(".gz"): store.sha256(p) for p in (path, *(path.with_name(f"{game}.{x}.json") for x in ("luck", "expect", "judge"))) if p.exists()}
    out["note"] = hashlib.sha256(json.dumps([note, question], sort_keys=True).encode()).hexdigest()
    out["made_by"] = str(MADE_BY)
    return out


# -- the data --------------------------------------------------------------------------------------------------------------
def _their_set(view: Optional[Dict[str, Any]]) -> Optional[Dict[str, Any]]:
    """What the panel held about their active Pokemon's moves: those it had shown, and the model's belief about the rest."""
    mon = next((m for m in (view or {}).get("mons") or [] if m.get("active")), None)
    if mon is None:
        return None
    return {"species": mon.get("species"), "shown": [m["name"] for m in mon.get("seen") or []], "believed": [{"move": g["name"], "p": g["p"]} for g in mon.get("guesses") or []]}


def _decision(n: int, d: Dict[str, Any], at: Optional[Dict[str, Any]], raw: Dict[str, Any], rule: List[Dict[str, Any]], bets: List[Dict[str, Any]],
              split: Optional[Dict[str, Any]], verdict: Optional[Dict[str, Any]], view: Optional[Dict[str, Any]]) -> Dict[str, Any]:
    a = d["_advice"]
    left = {k: at[k] for k in ("ours", "theirs", "theirs_seen")} if at else None
    probs = sorted((a["probs"] if a else {}).items(), key=lambda kv: (-kv[1], kv[0]))
    intent = [i for i in d["_intent"] if not d["forced"]]
    played = d["choice"] if d["seen"] else d["inferred"]
    return {
        "n": n, "turn": d["turn"], "rqid": d["rqid"], "forced": d["forced"], "phase": phase_of(left), "left": left,
        "position": d["position"], "position_unread": d["position_unread"],
        "options": [{"action": t, "p": p} for t, p in probs if p >= SHOWN_P], "options_not_listed": sum(p < SHOWN_P for _, p in probs), "legal": [t for t, _ in probs],
        "pick": d["pick"], "pick_p": d["pick_p"], "net_pick": d["net_pick"], "no_advice": d["no_advice"],
        "choice": played, "choice_seen": bool(d["seen"]), "choice_p": d["choice_p"], "no_choice": d["no_choice"],
        "agreed": d["agreed"] if d["seen"] else (played == d["pick"] if played and d["pick"] else None),
        "pick_class": action_class(d["pick"]), "choice_class": action_class(played),
        "pick_visible": d["pick_visible"], "pick_visible_s": d["pick_visible_s"], "guess_first": raw.get("guess_first"),
        "mark": d["mark"], "note": d["note"], "refused": d["refused"], "failed": d["failed"],
        "by_rule": [{"who": b["who"], "choice": b["choice"], "rule": b["rule"], "why": b["why"]} for b in rule],
        "bet_on_a_switch": [{"who": b["who"], "choice": b["choice"], "why": b["why"], "bet": b["bet"], "they_switched": b["they_switched"]} for b in bets],
        "expected": [{"action": i["label"], "kind": i["kind"], "p": i["p"]} for i in intent[:3]],
        "expected_switch": sum(i["p"] for i in intent if i["kind"] in ("switch", "other_species")) if intent else None,
        "they_did": d["actual"], "they_kind": d["_actual_kind"], **_given(intent, d["actual"]),
        "win": d["win"], "win_next": d["win_next"], "win_change": d["win_change"],
        "fainted": at["gone"] if at else {"ours": [], "theirs": []}, "their_set": None if d["forced"] else _their_set(view),
        "split": split, "verdict": verdict,
    }


def _given(intent: List[Dict[str, Any]], actual: Optional[str]) -> Dict[str, Any]:
    """What the model had given the thing they then did: its share, and whether it had named it (else the share is the one
    of "any other move" / "another unseen one", which covers more than this action)."""
    none = {"they_did_p": None, "they_did_named": None}
    if not intent or not actual:
        return none
    kind, name = ("move", actual.removeprefix("used ")) if actual.startswith("used ") else ("switch", actual.removeprefix("switched to ")) if actual.startswith("switched to ") else (None, "")
    if kind is None:
        return none
    hit = next((i for i in intent if i["kind"] == kind and i["id"] == G.to_id(name)), None)
    rest = next((i for i in intent if i["kind"] == ("other_move" if kind == "move" else "other_species")), None)
    return {"they_did_p": hit["p"], "they_did_named": True} if hit else {"they_did_p": rest["p"], "they_did_named": False} if rest else none


def build(game: Dict[str, Any], path: Path, question: Optional[Dict[str, Any]] = None) -> Dict[str, Any]:
    """The fact sheet of one game (``games.read``'s record, its note attached)."""
    ds = V.decisions(game)
    checked = V.check(game, ds)
    s = V.summary(game)
    at, ours, seen = _counts(game)
    raw = {e["rqid"]: e for e in game["events"] if e["k"] == "decision"}
    stem = path.with_name(game["game"])
    luck, no_luck = _sidecar(stem.with_name(stem.name + ".luck.json"), "gen3_luck_v1")
    if luck is not None and not luck.get("headline"):         # (no step could be scored; the record's left_out says why)
        luck, no_luck = None, "the luck report scored no step" + "".join(f" ({x.get('why')})" for x in luck.get("left_out", [])[:1] if isinstance(x, dict))
    expect, no_split = _sidecar(stem.with_name(stem.name + ".expect.json"), "gen3_expect_v1")
    judged, no_judge = _sidecar(stem.with_name(stem.name + ".judge.json"), "gen3_judge_v1")
    passed = {name for name, j in ((judged or {}).get("judges") or {}).items() if j.get("test_passed") is True}
    if judged is not None and not passed:
        no_judge = "no judge has passed its test"
    splits = {x["rqid"]: {k: x.get(k) for k in ("now", "e_pick", "e_choice", "drift", "choice", "their_choice", "dice", "their_choice_and_dice", "next", "se_choice", "states")}
              for x in (expect or {}).get("decisions", []) if not x.get("skipped")}
    verdicts = {x["rqid"]: {k: x.get(k) for k in ("judge", "verdict", "delta", "low", "high")} for x in (judged or {}).get("decisions", []) if x.get("judge") in passed}
    views = {e["rqid"]: e["view"] for e in game["events"] if e["k"] == "shown"}            # (the last one of a request: what was on screen at the choice)
    rows = [_decision(i + 1, d, at.get(d["rqid"]), raw.get(d["rqid"], {}), [b for b in checked["bad"] if b["rqid"] == d["rqid"]],
                      [b for b in checked["bets_on_a_switch"] if b["rqid"] == d["rqid"]], splits.get(d["rqid"]), verdicts.get(d["rqid"]), views.get(d["rqid"])) for i, d in enumerate(ds)]
    known: Optional[Tuple[Any, ...]] = None
    for r in rows:                                            # the belief about their set is printed where it is new: another Pokemon in, or one more move shown
        ts = r["their_set"]
        r["their_set_is_news"] = ts is not None and (ts["species"], tuple(ts["shown"])) != known
        known = (ts["species"], tuple(ts["shown"])) if ts is not None else known
    own = [r for r in rows if r["choice"] and r["pick"]]
    diff = [r for r in own if r["agreed"] is False]
    phases = [{"phase": name, "decisions": sum(r["phase"] == name for r in own), "different": sum(r["phase"] == name for r in diff)} for name, _ in PHASES]
    pairs: Dict[str, List[int]] = {}
    for r in diff:
        pairs.setdefault(f"you {r['choice_class']}, the model {r['pick_class']}", []).append(r["turn"])
    dice, corrected = _dice(luck or {})
    events = {e["turn"]: e for e in reversed(dice)}
    swings = [{"turn": r["turn"], "n": r["n"], "win": r["win"], "win_next": r["win_next"], "change": r["win_change"],
               "largest_dice": ({"name": events[r["turn"]]["name"], "odds": events[r["turn"]]["odds"], "credit": events[r["turn"]]["credit"]} if r["turn"] in events else None)}
              for r in rows if r["win_change"] is not None and abs(r["win_change"]) >= SWING]
    head = {k: s[k] for k in ("date", "turns", "result", "server_result", "how", "by", "early", "win_when_left", "model", "model_sha256", "addon", "where", "state")}
    out: Dict[str, Any] = {
        "schema": SCHEMA, "game": game["game"], "sources": sources(game["game"], path, game["note"], question), "header": {**head, "our_team": ours, "their_seen": seen},
        "counts": {"decisions": len(rows), "with_your_choice": len(own), "same": len(own) - len(diff), "different": len(diff),
                   "different_with_the_pick_on_screen": sum(r["pick_visible"] is True for r in diff), "not_seen": s["unseen"],
                   "could_not_work_by_rule": len(checked["bad"]), "bets_on_a_switch": len(checked["bets_on_a_switch"]), "not_checked_by_rule": len(checked["not_checked"])},
        "phases": phases, "differences_by_kind": [{"kind": k, "turns": v} for k, v in sorted(pairs.items(), key=lambda kv: (-len(kv[1]), kv[0]))],
        "note": game["note"].get("note"), "ignore_result": bool(game["note"].get("ignore_result")), "question": question,
        "luck": None if luck is None else {"headline": {k: luck["headline"][k] for k in ("points", "low", "high", "word", "clear_of_zero")},
                                           "ledger": {k: luck["ledger"][k] for k in ("start", "luck", "follow_up", "remainder", "end", "end_is")},
                                           "ended_by": luck.get("ended_by"), "hidden_sets": luck.get("hidden_sets"), "steps_covered": luck.get("steps_covered"), "steps_total": luck.get("steps_total"),
                                           "dice_corrected": corrected, "largest_dice": [{k: e[k] for k in ("turn", "name", "odds", "credit")} for e in dice[:5]]},
        "judges_passed": sorted(passed), "missing": {k: v for k, v in (("luck", no_luck), ("split", no_split), ("judge", no_judge)) if v},
        "swings": swings, "decisions": rows,
    }
    out["worth_a_review"] = bool(diff or checked["bad"] or checked["bets_on_a_switch"] or swings or out["note"])
    blocks = text_blocks(out)
    out["numbers"] = {name: sorted(set(numbers_in(body))) for name, body in blocks.items()}
    return out


# -- the text --------------------------------------------------------------------------------------------------------------
def _mon(m: Optional[Dict[str, Any]]) -> str:
    if m is None:
        return "nobody"
    more = ([m["status"]] if m["status"] else []) + list(m["states"]) + [f"{k} {v}" for k, v in m["boosts"].items()]
    return f"{m['species']} {m['hp']:.0f}%" + (f" ({', '.join(more)})" if more else "")


def _where(r: Dict[str, Any]) -> str:
    p = r["position"]
    return f"our {_mon(p['us'])} against their {_mon(p['them'])}" + (f"; {', '.join(p['field'])}" if p["field"] else "") if p else f"position not read ({r['position_unread']})"


def _they(r: Dict[str, Any]) -> str:
    if r["forced"]:
        return ""
    exp = ", ".join(f"{e['action']} {pct(e['p'])}" for e in r["expected"]) or "nothing (no prediction)"
    share = "" if r["expected_switch"] is None else f" (any switch {pct(r['expected_switch'])})"
    given = "" if r["they_did_p"] is None else f" (the model had given that {pct(r['they_did_p'])})" if r["they_did_named"] else f" (not one of the model's named guesses; all its unnamed ones together had {pct(r['they_did_p'])})"
    return f"they: expected {exp}{share}; they {r['they_did'] or 'did something the file does not hold'}{given}"


def _win(r: Dict[str, Any]) -> str:
    if r["win"] is None:
        return "win estimate: none"
    return f"win estimate {pct(r['win'])}" + (f", then {pct(r['win_next'])} ({points(r['win_change'])})" if r["win_change"] is not None else "")


def _split(r: Dict[str, Any]) -> List[str]:
    out = []
    if r["their_set_is_news"]:
        s = r["their_set"]
        out.append(f"  their {s['species']}'s moves: shown {', '.join(s['shown']) or 'none yet'}; the model believed also " + (", ".join(f"{b['move']} {pct(b['p'])}" for b in s["believed"]) or "nothing named"))
    gone = [f"our {x}" for x in r["fainted"]["ours"]] + [f"their {x}" for x in r["fainted"]["theirs"]]
    if gone:
        out.append(f"  fainted after this choice, before the next: {', '.join(gone)}")
    if r["split"]:
        s = r["split"]
        theirs = (f"their choice and the dice together {points(s['their_choice_and_dice'])}" if s.get("their_choice_and_dice") is not None
                  else f"their choice {points(s['their_choice'])}, dice {points(s['dice'])}")
        out.append(f"  split of the change: your choice {points(s['choice'])}, {theirs}, the estimate's own drift {points(s['drift'])}")
    if r["verdict"]:
        v = r["verdict"]
        out.append(f"  judge {v['judge']} (its test passed): {v['verdict']}, {points(v['delta'])} (from {points(v['low'])} to {points(v['high'])})")
    return out


def _decision_text(r: Dict[str, Any]) -> str:
    what = "a forced switch" if r["forced"] else r["phase"] or "phase not known"
    left = f"; {r['left']['ours']} of ours left, {r['left']['theirs']} of theirs" if r["left"] else ""
    you = r["choice"]
    swung = r["win_change"] is not None and abs(r["win_change"]) >= SWING
    if r["agreed"] and not (swung or r["by_rule"] or r["bet_on_a_switch"] or r["mark"] or r["note"] or r["refused"]):
        seen = "" if r["choice_seen"] else " (your choice was not seen; the battle shows it)"
        return "\n".join([f"decision {r['n']} ({what}{left}): {_where(r)}\n  SAME: {you} {pct(r['pick_p'])}{seen}; {_they(r) or 'a replacement'}; {_win(r)}"] + _split(r))
    out = [f"decision {r['n']} ({what}{left}): {_where(r)}"]
    opts = ", ".join(f"{o['action']} {pct(o['p'])}" for o in r["options"][:6])
    rest = len(r["options"]) - 6 if len(r["options"]) > 6 else 0
    out.append(f"  options: {opts}" + (f"; {rest + r['options_not_listed']} more, each lower" if rest + r["options_not_listed"] else "") if r["options"] else f"  no advice ({r['no_advice']})")
    if r["pick"]:
        out.append(f"  the model's pick: {r['pick']} {pct(r['pick_p'])}" + (f" (the network's own first choice, {r['net_pick']}, was put aside: trapped or likely to be)" if r["net_pick"] else ""))
    screen = "" if r["pick_visible_s"] is None else f"; the pick had been on screen {r['pick_visible_s']:.1f} s" + ("" if r["pick_visible"] else " and was NOT on screen at the choice")
    guess = f"; guess-first was {r['guess_first']}" if r["guess_first"] not in (None, "off") else ""
    if you:
        same = "SAME" if r["agreed"] else "DIFFERENT" if r["agreed"] is False else "no pick to compare"
        out.append(f"  you: {you} ({'the model gave it ' + pct(r['choice_p']) if r['choice_p'] is not None else 'no share'}) {same}" + ("" if r["choice_seen"] else " (not seen; the battle shows it)") + screen + guess)
    else:
        out.append(f"  you: {r['no_choice'] or 'your choice was not seen'}")
    out += [f"  refused: {x['choice']}" + (f" ({x['why']})" if x["why"] else "") for x in r["refused"]]
    out += [f"  your mark: {r['mark']}"] if r["mark"] else []
    out += [f"  your note: \"{r['note']}\""] if r["note"] else []
    out += [f"  by rule, could not work ({' and '.join(b['who'])}: {b['choice']}): {b['why']} [{b['rule']}]" for b in r["by_rule"]]
    out += [f"  by rule, a bet on a switch ({' and '.join(b['who'])}: {b['choice']}): {b['why']}; {b['bet']}; they {'switched' if b['they_switched'] else 'did not switch'}" for b in r["bet_on_a_switch"]]
    out += [f"  what became of your action: {r['failed']}"] if r["failed"] else []
    out += [f"  {_they(r)}"] if _they(r) else []
    out.append(f"  {_win(r)}")
    return "\n".join(out + _split(r))


def _worth(f: Dict[str, Any]) -> str:
    return "worth" if f["luck"]["dice_corrected"] else "raw size, before the report's correction,"


def text_blocks(f: Dict[str, Any]) -> Dict[str, str]:
    """The sheet's text, block by block: ``game``, then one block a turn (its key is the turn's number)."""
    h, c = f["header"], f["counts"]
    ended = h["result"] or "not finished"
    g = [f"date {h['date']}; {h['turns']} turns; result: {ended}" + (f" ({h['early']})" if h["early"] else "")
         + (f"; win estimate when left {pct(h['win_when_left'])}" if h["result"] == "inconclusive" else ""),
         f"model {h['model']} ({(h['model_sha256'] or '?')[:8]}); add-on {h['addon']}",
         f"our team: {', '.join(h['our_team']) or '?'}", f"theirs seen: {', '.join(h['their_seen']) or 'none'}",
         f"decisions {c['decisions']}; with your choice and a pick to compare {c['with_your_choice']}; same {c['same']}; different {c['different']}"
         f" (the pick was on screen at {c['different_with_the_pick_on_screen']} of the different ones); your choice not seen {c['not_seen']}",
         f"by rule: {c['could_not_work_by_rule']} choices that could not work; {c['bets_on_a_switch']} bets on a switch; {c['not_checked_by_rule']} decisions the rules could not check",
         "by phase: " + "; ".join(f"{p['phase']} {p['different']} different of {p['decisions']}" for p in f["phases"])]
    g += ["differences by kind: " + "; ".join(f"{k['kind']} on turns {', '.join(map(str, k['turns']))}" for k in f["differences_by_kind"])] if f["differences_by_kind"] else []
    g += ["swings of the win estimate (by the next decision): " + "; ".join(
        f"turn {s['turn']} {points(s['change'])}" + (f" (largest dice: {s['largest_dice']['name']}, odds {pct(s['largest_dice']['odds'])}, {_worth(f)} {points(s['largest_dice']['credit'])})" if s["largest_dice"] else "")
        for s in f["swings"])] if f["swings"] else ["swings of the win estimate: none of 10.0 points or more"]
    if f["luck"]:
        k, led = f["luck"]["headline"], f["luck"]["ledger"]
        g.append(f"luck: {k['points']:+d} points (from {k['low']:+d} to {k['high']:+d}), \"{k['word']}\", {'clear of zero' if k['clear_of_zero'] else 'not clear of zero'}; "
                 f"ledger: start {pct(led['start'])}, dice {points(led['luck'])}, their replies {points(led['follow_up'])}, everything else {points(led['remainder'])}, end {pct(led['end'])} ({led['end_is']})")
        g += [f"  dice, turn {e['turn']}: {e['name']} (odds {pct(e['odds'])}, {_worth(f)} {points(e['credit'])})" for e in f["luck"]["largest_dice"]]
    g += [f"not on this sheet: {k} ({v})" for k, v in f["missing"].items()]
    g.append("judges: " + (", ".join(f["judges_passed"]) + " passed its test" if f["judges_passed"] else "none has passed its test, so NO choice on this sheet is known to be right or wrong"))
    g += [f"the owner's note on this game: {f['note']}"] if f["note"] else []
    g += ["the result is to be ignored (the owner's word)"] if f["ignore_result"] else []
    if f["question"]:
        q = f["question"]
        g.append(f"asked of the owner about turn {q['turn']}: \"{q['asked']}\"" + (f" The answer: \"{q['answer']}\"" if q.get("answer") else " (no answer yet)")
                 + (f" (the kind of reason: {q['reason']}" + (f"; the win estimate then: {pct(q['win'])}" if q.get("win") is not None else "") + ")" if q.get("reason") else ""))
    blocks = {"game": "\n".join(g)}
    for r in f["decisions"]:
        key = str(r["turn"])
        blocks[key] = (blocks[key] + "\n" if key in blocks else "") + _decision_text(r)
    return blocks


def text(f: Dict[str, Any]) -> str:
    blocks = text_blocks(f)
    head = (f"FACT SHEET of game {f['game']} (made by code; the model's numbers, not verdicts).\n"
            "A review may quote only the numbers printed here, exactly as printed.\n")
    return head + "\n".join(f"\n[{'game' if k == 'game' else 'turn ' + k}]\n{v}" for k, v in blocks.items()) + "\n"


# -- the files -------------------------------------------------------------------------------------------------------------
def paths(root: Path, game: str) -> Tuple[Path, Path]:
    return root / store.FACTS / f"{game}.facts.json", root / store.FACTS / f"{game}.facts.txt"


def write(root: Path, game: Dict[str, Any], path: Path, question: Optional[Dict[str, Any]] = None) -> Dict[str, Any]:
    f = build(game, path, question)
    as_json, as_text = paths(root, f["game"])
    store.write_json(as_json, f)
    store.write(as_text, text(f))
    return f


def read(root: Path, game: str) -> Optional[Dict[str, Any]]:
    p = paths(root, game)[0]
    return store.read_json(p) if p.exists() else None


def allowed(f: Dict[str, Any], turns: List[int]) -> Set[str]:
    """The numbers an observation about these turns may quote: the game's block, the turns' own blocks, the turns themselves, how many they are."""
    ok = set(f["numbers"]["game"]) | {str(t) for t in turns} | {str(len(turns))}
    for t in turns:
        ok |= set(f["numbers"].get(str(t), []))
    return ok
