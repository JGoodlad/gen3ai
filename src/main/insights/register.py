"""THE REGISTER: patterns noticed in the owner's games, each with what speaks for it and against it.

It is ONE append-only file, ``register.jsonl``: an event a line. **Nobody types a count.** Counts, the games, first and
last seen and a pattern's state are all derived here from the events, so a wrong attachment, merge or promotion is put
right by one more event (``retract``), and the file says who did what and when.

Events (``ev``), each with ``n`` (its line), ``at`` and ``by``:

* ``kind``     ``{kind, what}``: one more kind of observation (the list starts as ``KINDS``).
* ``pattern``  ``{id, title, kind, whose, claim, for, against, test, conditions?}``: a new pattern, in state ``noticed``.
               ``conditions``: ``{name: what it means}``, yes/no facts an occasion may carry so counts can be split.
* ``attach``   ``{pattern, stance, source, game?, turns?, date?, model_sha256?, conditions?, came_off?, note?}``:
               something for or against. With ``game`` and ``turns`` it COUNTS, once a (game, turn); without, it is
               evidence from elsewhere (a measurement, a remark) and is listed, not counted. ``came_off``: for a bet,
               whether it came off on each turn.
* ``filter``   ``{pattern, occasion, hit}``: the pattern as code over fact-sheet rows (``matches``); from then on the
               register also counts occasions and hits over every sheet on disk.
* ``reword``   ``{pattern, reason, title?, claim?, for?, against?, test?, conditions?}``: the pattern's text said better
               (what counts is often clearer after the first reviews have read it), or one more condition to split its
               counts by; what was attached stays, the old text stays in the log.
* ``state``    ``{pattern, to, reason, result?}``; ``tested`` needs ``result: {verdict, numbers, where}``.
* ``merge``    ``{pattern, into, reason}``: everything attached to ``pattern`` counts under ``into``.
* ``retract``  ``{target, reason}``: event ``target`` never happened.
* ``question`` ``{game, turn, asked, observation?}`` and ``answer`` ``{game, answer, reason?, win?}``: the one question a
               review may put to the owner, and what they said. ``reason``: the kind of reason, in a few words that
               recur ("a bet on a switch", "took a risk because behind"); ``win``: the win estimate at that turn, so
               that answers of one kind can be split by how the game stood. A later answer replaces an earlier one.
* ``merged`` / ``skipped`` / ``sent``  ``{game, ...}``: where a game stands in the pipeline (``pending``).
"""
from __future__ import annotations

import json
import os
import re
from pathlib import Path
from typing import Any, Dict, List, Optional, Tuple

from main.insights import store

WHOSE = ("owner", "model", "opponent", "panel")
STATES = ("noticed", "worth testing", "tested", "proposed", "done", "dropped")
VERDICTS = ("true", "false", "unclear")
STANCES = ("for", "against")
#: The kinds an observation may be of; ``kind`` events add to them.
KINDS = {
    "stay or switch": "staying in against leaving, and which Pokemon comes in",
    "setup timing": "when a boosting move is used instead of an attack",
    "status choice": "a status move against an attack, and status into something that stops or cures it",
    "hazards and phazing": "Spikes, Roar, Whirlwind, Rapid Spin",
    "protect and scouting": "Protect, Substitute and other ways to see a turn first",
    "clocks": "things that end on a known turn: screens, weather, sleep, Wish, poison",
    "trade or sacrifice": "Explosion, a Pokemon given up, a Pokemon kept back to be given up later",
    "bet on their action": "a choice that only works if the opponent does one thing",
    "attack choice": "one attack against another, neither of them a status move",
    "forecast of them": "what the model expected of the opponent against what they did",
    "win estimate": "the estimate moving in a way the turn does not explain",
    "panel or reader": "what the add-on showed or read, not what anyone chose",
    "other": "none of these (say which kind is missing)",
}
SLUG = re.compile(r"^[a-z0-9]+(-[a-z0-9]+)*$")
GAME = re.compile(r"^[0-9a-f]{20}$")
#: A noticed pattern is suggested for testing at this many counted turns for it, over at least this many games.
SUGGEST_TURNS, SUGGEST_GAMES = 3, 2
#: ... provided more counts for it than against. One with this many turns against, and no more for it, is suggested for
#: dropping or rewording instead.
DOUBT_TURNS = 5
NEEDS = {"kind": ("kind", "what"), "pattern": ("id", "title", "kind", "whose", "claim", "for", "against", "test"), "attach": ("pattern", "stance", "source"),
         "filter": ("pattern", "occasion", "hit"), "reword": ("pattern", "reason"), "state": ("pattern", "to", "reason"), "merge": ("pattern", "into", "reason"), "retract": ("target", "reason"),
         "question": ("game", "turn", "asked"), "answer": ("game", "answer"), "merged": ("game",), "skipped": ("game", "why"), "sent": ("game",)}
TEXTS = ("title", "claim", "for", "against", "test")
MAY = {"pattern": ("conditions",), "reword": (*TEXTS, "conditions"), "attach": ("game", "turns", "date", "model_sha256", "conditions", "came_off", "note"), "state": ("result",),
       "question": ("observation",), "answer": ("reason", "win"), "merged": ("pass1_sha256", "pass2_sha256", "facts_sha256", "attached"), "sent": ("summary",)}


class Refused(Exception):
    """An event the register does not take, with the reason."""


# -- the file --------------------------------------------------------------------------------------------------------------
def load(root: Path) -> List[Dict[str, Any]]:
    p = root / store.LOG
    return [json.loads(ln) for ln in p.read_text().splitlines() if ln.strip()] if p.exists() else []


def append(root: Path, events: List[Dict[str, Any]], by: str) -> List[Dict[str, Any]]:
    """Checks each event against everything before it, then adds them all, or none. The file is locked from the reading
    to the writing: two sessions may add at once, and an event's number is its line."""
    import fcntl
    fd = os.open(root / store.LOG, os.O_RDWR | os.O_CREAT | os.O_APPEND, 0o600)
    with os.fdopen(fd, "a+") as f:
        fcntl.flock(f, fcntl.LOCK_EX)
        f.seek(0)
        log = [json.loads(ln) for ln in f.read().splitlines() if ln.strip()]
        new: List[Dict[str, Any]] = []
        for e in events:
            e = {"n": len(log) + len(new), "at": e.get("at") or store.now(), "by": e.get("by") or by, **{k: v for k, v in e.items() if k not in ("n", "at", "by")}}
            why = why_not(e, view(log + new))
            if why:
                raise Refused(f"event {len(new)} ({e.get('ev')}): {why}")
            new.append(e)
        f.write("".join(json.dumps(e, ensure_ascii=False) + "\n" for e in new))
    return new


def why_not(e: Dict[str, Any], v: Dict[str, Any]) -> Optional[str]:
    """Why this event cannot follow the register as it stands (``v``, its view), or None."""
    ev = e.get("ev")
    if ev not in NEEDS:
        return f"not an event of the register ({', '.join(NEEDS)})"
    missing = [k for k in NEEDS[ev] if e.get(k) in (None, "", [], {})]
    extra = set(e) - {"n", "at", "by", "ev", *NEEDS[ev], *MAY.get(ev, ())}
    if missing or extra:
        return f"it needs {', '.join(missing)}" if missing else f"it holds what a {ev} event has no place for: {', '.join(sorted(extra))}"
    pats = v["patterns"]
    if ev == "kind":
        return "that kind is there already" if e["kind"] in v["kinds"] else None
    if ev == "pattern":
        if not SLUG.match(e["id"]) or e["id"] in pats:
            return "its id is taken" if e["id"] in pats else "an id is lower-case words joined by hyphens"
        if e["kind"] not in v["kinds"] or e["whose"] not in WHOSE:
            return f"kind is one of: {', '.join(v['kinds'])}; whose is one of: {', '.join(WHOSE)}"
        if e["for"].strip() == e["against"].strip():
            return "what counts against must differ from what counts for"
        bad = [k for k, what in (e.get("conditions") or {}).items() if not SLUG.match(k.replace("_", "-")) or not isinstance(what, str)]
        return f"a condition is a name and what it means ({bad[0]})" if bad else None
    if ev == "retract":
        t = e["target"]
        if not isinstance(t, int) or not 0 <= t < v["events"] or t in v["retracted"]:
            return "there is no such event, or it is retracted already"
        if v["evs"][t] == "pattern" and any(p["made_n"] == t and (p["attached"] or p["filter"] or len(p["history"]) > 1) for p in pats.values()):
            return "that pattern has things attached to it: drop it (state) or merge it, do not unmake it"
        return "a retraction cannot be retracted; add the event again" if v["evs"][t] == "retract" else None
    if ev in ("question", "answer", "merged", "skipped", "sent"):
        if not GAME.match(str(e["game"])):
            return "a game is named by its 20 hex digits"
        g = v["games"].get(e["game"], {})
        if ev == "question":
            return "this game has its one question already" if g.get("question") else None if isinstance(e["turn"], int) else "the question names one turn"
        if ev == "answer":
            return None if g.get("question") else "no question was asked about this game"
        return None
    if e["pattern"] not in pats:
        return f"there is no pattern {e['pattern']!r}"
    p = pats[e["pattern"]]
    if p["merged_into"] and ev != "retract":
        return f"it was merged into {p['merged_into']}: say that one"
    if ev == "attach":
        if e["stance"] not in STANCES:
            return "stance is for or against"
        if ("game" in e) != ("turns" in e) or ("game" in e and (not GAME.match(str(e["game"])) or not all(isinstance(t, int) for t in e["turns"]))):
            return "what counts names a game (20 hex digits) AND its turns; evidence from elsewhere names neither"
        unknown = set(e.get("conditions") or {}) - set(p["conditions"])
        if unknown or any(x not in (True, False, None) for x in (e.get("conditions") or {}).values()):
            return f"this pattern has no condition {sorted(unknown)[0]!r}" if unknown else "a condition is true, false or null (not known)"
        off = e.get("came_off")
        return "came_off holds true or false for each turn" if off is not None and (len(off) != len(e.get("turns", [])) or any(x not in (True, False) for x in off)) else None
    if ev == "filter":
        return next((why for why in (filter_why_not(e["occasion"]), filter_why_not(e["hit"])) if why), None)
    if ev == "reword":
        new = {k: e[k] for k in TEXTS if k in e}
        more = e.get("conditions")
        if more is not None and not (isinstance(more, dict) and more and all(SLUG.match(str(k).replace("_", "-")) and isinstance(x, str) and x.strip() for k, x in more.items())):
            return "conditions holds each new condition's name and what it means"
        if not (new or more) or not all(isinstance(x, str) and x.strip() for x in new.values()):
            return f"it says at least one of {', '.join(TEXTS)} anew, as text, or adds conditions"
        return "what counts against must differ from what counts for" if new.get("for", p["for"]).strip() == new.get("against", p["against"]).strip() else None
    if ev == "state":
        if e["to"] not in STATES:
            return f"a state is one of: {', '.join(STATES)}"
        r = e.get("result")
        if e["to"] == "tested" and not (isinstance(r, dict) and r.get("verdict") in VERDICTS and r.get("numbers") and r.get("where")):
            return "tested needs result: {verdict: true | false | unclear, numbers: the measured numbers, where: the file that holds them}"
        if e["to"] != "tested" and r is not None:
            return "only the state tested carries a result"
        if e["to"] == "proposed" and (p["result"] or {}).get("verdict") != "true":
            return "only a pattern tested true is proposed for training"
        return None
    if ev == "merge":
        return "into names another pattern that is not itself merged away" if e["into"] not in pats or e["into"] == e["pattern"] or pats[e["into"]]["merged_into"] else None
    return None


# -- the pattern as code ---------------------------------------------------------------------------------------------------
#: What a filter may ask of one decision of a fact sheet.
FIELDS = ("our", "their", "our_status", "their_status", "our_boosted", "their_boosted", "pick", "choice", "pick_class", "choice_class", "phase", "forced", "agreed", "they_kind")
LISTS = ("options", "field", "our_states", "their_states")
SIZES = ("our_hp", "their_hp", "pick_p", "choice_p", "win")


def row_of(d: Dict[str, Any]) -> Dict[str, Any]:
    """One decision of a fact sheet, flat, as a filter sees it. Species and statuses are lower-case (``par``, ``tox``; ``none``
    for a healthy Pokemon); ``our_boosted`` / ``their_boosted``: some stat is raised; where the position was not read,
    everything about it is unknown (None)."""
    p = d.get("position") or {}
    us, them = p.get("us") or {}, p.get("them") or {}
    return {**{k: d.get(k) for k in ("pick", "choice", "pick_class", "choice_class", "phase", "forced", "agreed", "they_kind", "pick_p", "choice_p", "win")},
            "our": (us.get("species") or "").lower() or None, "their": (them.get("species") or "").lower() or None, "our_hp": us.get("hp"), "their_hp": them.get("hp"),
            "our_status": (us.get("status") or "none") if us else None, "their_status": (them.get("status") or "none") if them else None,
            "our_boosted": any(str(x).startswith("+") for x in (us.get("boosts") or {}).values()) if us else None,
            "their_boosted": any(str(x).startswith("+") for x in (them.get("boosts") or {}).values()) if them else None, "our_states": us.get("states") or [], "their_states": them.get("states") or [],
            "options": d.get("legal") or [], "field": p.get("field") or []}


def filter_why_not(f: Any) -> Optional[str]:
    if not isinstance(f, dict):
        return "a filter is {field: value}"
    for k, want in f.items():
        if k in SIZES:
            if not (isinstance(want, dict) and want and set(want) <= {"below", "at_least"} and all(isinstance(x, (int, float)) for x in want.values())):
                return f"{k} takes {{below: x}} and / or {{at_least: x}}"
        elif k.removeprefix("not_") in FIELDS:
            if isinstance(want, dict):
                return f"{k} takes a value or a list of values"
        elif k.removesuffix("_has") in LISTS and k.endswith("_has"):
            if not isinstance(want, str):
                return f"{k} takes one text that an entry must contain"
        else:
            return f"a filter cannot ask about {k!r} (it can ask: {', '.join(FIELDS)}; not_<one of those>; {', '.join(x + '_has' for x in LISTS)}; {', '.join(SIZES)})"
    return None


def matches(f: Dict[str, Any], row: Dict[str, Any]) -> bool:
    """Whether a decision is one the filter names. A fact that is not known never matches."""
    for k, want in f.items():
        if k in SIZES:
            x = row[k]
            if x is None or ("below" in want and not x < want["below"]) or ("at_least" in want and not x >= want["at_least"]):
                return False
        elif k.endswith("_has"):
            if not any(want.lower() in str(x).lower() for x in row[k.removesuffix("_has")]):
                return False
        else:
            x, wanted = row[k.removeprefix("not_")], want if isinstance(want, list) else [want]
            if x is None or (x in wanted) == k.startswith("not_"):
                return False
    return True


def recount(flt: Dict[str, Any], sheets: List[Dict[str, Any]]) -> Dict[str, Any]:
    """The pattern's filter over every fact sheet: where it could have happened, and where it did."""
    occasions: List[Tuple[str, int, bool, Optional[str]]] = []
    for s in sheets:
        for d in s["decisions"]:
            r = row_of(d)
            if matches(flt["occasion"], r):
                occasions.append((s["game"], d["turn"], matches(flt["hit"], r), s["header"].get("model_sha256")))
    by_model: Dict[str, Dict[str, int]] = {}
    for _, _, hit, sha in occasions:
        m = by_model.setdefault((sha or "?")[:8], {"occasions": 0, "hits": 0})
        m["occasions"] += 1
        m["hits"] += hit
    return {"sheets": len(sheets), "occasions": len(occasions), "hits": sum(o[2] for o in occasions), "by_model": by_model,
            "where": [{"game": g, "turn": t, "hit": h} for g, t, h, _ in occasions]}


# -- the view --------------------------------------------------------------------------------------------------------------
def view(log: List[Dict[str, Any]], sheets: Optional[List[Dict[str, Any]]] = None) -> Dict[str, Any]:
    """Everything the register says, derived from its events (and, for patterns with a filter, from the fact sheets)."""
    retracted = {e["target"] for e in log if e["ev"] == "retract"}
    kinds = dict(KINDS)
    pats: Dict[str, Dict[str, Any]] = {}
    games: Dict[str, Dict[str, Any]] = {}
    for e in log:
        if e["n"] in retracted or e["ev"] == "retract":
            continue
        ev = e["ev"]
        if ev == "kind":
            kinds[e["kind"]] = e["what"]
        elif ev == "pattern":
            pats[e["id"]] = {**{k: e[k] for k in NEEDS["pattern"]}, "conditions": e.get("conditions") or {}, "state": "noticed", "result": None, "merged_into": None, "filter": None,
                             "history": [{"at": e["at"], "by": e["by"], "to": "noticed", "reason": "noticed"}], "attached": [], "made": e["at"], "made_n": e["n"], "reworded": []}
        elif ev in ("question", "answer", "merged", "skipped", "sent"):
            g = games.setdefault(e["game"], {})
            if ev == "question":
                g["question"] = {"turn": e["turn"], "asked": e["asked"], "asked_date": e["at"][:10], "observation": e.get("observation"), "answer": None, "answer_date": None,
                                 "reason": None, "win": None}
            elif ev == "answer":
                g["question"].update(answer=e["answer"], answer_date=e["at"][:10], reason=e.get("reason"), win=e.get("win"))
            else:
                g[ev] = {k: v for k, v in e.items() if k not in ("ev", "game")}
        elif ev == "attach":
            pats[e["pattern"]]["attached"].append(e)
        elif ev == "filter":
            pats[e["pattern"]]["filter"] = {"occasion": e["occasion"], "hit": e["hit"]}
        elif ev == "reword":
            p = pats[e["pattern"]]
            p["reworded"].append({"at": e["at"], "by": e["by"], "reason": e["reason"], "was": {k: p[k] for k in TEXTS if k in e}, "conditions": sorted(e.get("conditions") or {})})
            p.update({k: e[k] for k in TEXTS if k in e})
            p["conditions"] = {**p["conditions"], **(e.get("conditions") or {})}
        elif ev == "state":
            p = pats[e["pattern"]]
            p["state"], p["result"] = e["to"], e.get("result") if e["to"] == "tested" else p["result"]
            p["history"].append({"at": e["at"], "by": e["by"], "to": e["to"], "reason": e["reason"], **({"result": e["result"]} if e.get("result") else {})})
        elif ev == "merge":
            pats[e["pattern"]]["merged_into"] = e["into"]
    for pid, p in pats.items():                               # what was attached to a merged pattern counts under the one it went into
        if p["merged_into"]:
            pats[p["merged_into"]]["attached"] += [{**a, "from": pid} for a in p["attached"]]
            p["attached"] = []
    for p in pats.values():
        p.update(_counts(sorted(p["attached"], key=lambda a: a["n"])))
        p["by_filter"] = recount(p["filter"], sheets) if p["filter"] and sheets is not None else None
        owner_said = any(str(a["source"]).startswith("owner") for a in p["attached"])
        more_for = p["counts"]["for"] > p["counts"]["against"]
        p["suggest"] = None if p["state"] != "noticed" or p["merged_into"] else "worth testing" if (
            owner_said or (more_for and p["counts"]["for"] >= SUGGEST_TURNS and len({g for g, _ in p["counted"]["for"]}) >= SUGGEST_GAMES)) else \
            "dropping or rewording" if p["counts"]["against"] >= DOUBT_TURNS and not more_for else None
    return {"kinds": kinds, "patterns": pats, "games": games, "events": len(log), "retracted": retracted, "evs": [e["ev"] for e in log]}


def _counts(attached: List[Dict[str, Any]]) -> Dict[str, Any]:
    counted: Dict[str, List[Tuple[str, int]]] = {"for": [], "against": []}
    by_model: Dict[str, Dict[str, int]] = {}
    by_condition: Dict[str, Dict[str, Dict[str, int]]] = {}
    came_off = {"came off": 0, "did not": 0}
    evidence, dates = [], []
    for a in attached:
        if "game" not in a:
            evidence.append({k: a.get(k) for k in ("n", "at", "stance", "source", "note")})
            continue
        dates.append(a.get("date") or a["at"][:10])
        for i, t in enumerate(a["turns"]):
            if (a["game"], t) in counted["for"] + counted["against"]:
                continue                                      # (a turn counts once, for whoever said it first)
            counted[a["stance"]].append((a["game"], t))
            by_model.setdefault((a.get("model_sha256") or "?")[:8], {"for": 0, "against": 0})[a["stance"]] += 1
            for k, x in (a.get("conditions") or {}).items():
                by_condition.setdefault(k, {}).setdefault({True: "yes", False: "no", None: "not known"}[x], {"for": 0, "against": 0, "came off": 0, "did not": 0})[a["stance"]] += 1
            if a.get("came_off") is not None:
                word = "came off" if a["came_off"][i] else "did not"
                came_off[word] += 1
                for k, x in (a.get("conditions") or {}).items():
                    by_condition[k][{True: "yes", False: "no", None: "not known"}[x]][word] += 1
    games = sorted({g for g, _ in counted["for"] + counted["against"]})
    return {"counts": {"for": len(counted["for"]), "against": len(counted["against"])}, "counted": counted, "by_model": by_model, "by_condition": by_condition,
            "came_off": came_off if sum(came_off.values()) else None, "games": games, "first_seen": min(dates) if dates else None, "last_seen": max(dates) if dates else None,
            "evidence": evidence}


# -- in words --------------------------------------------------------------------------------------------------------------
def pattern_in_words(pid: str, p: Dict[str, Any], full: bool = True) -> str:
    c = p["counts"]
    head = f"{pid}  [{p['state']}" + (f": {p['result']['verdict']}" if p["state"] == "tested" and p["result"] else "") + f"]  {p['whose']}'s; {p['kind']}"
    out = [head, f"  {p['title']}",
           f"  counted in the owner's games: {c['for']} for, {c['against']} against, over {len(p['games'])} games"
           + (f" (first {p['first_seen']}, last {p['last_seen']})" if p["first_seen"] else "")
           + (f"; the bet came off {p['came_off']['came off']} of {sum(p['came_off'].values())} times" if p["came_off"] else "")]
    if p["by_filter"]:
        f = p["by_filter"]
        out.append(f"  by its filter over {f['sheets']} fact sheets: it happened on {f['hits']} of {f['occasions']} occasions")
    out += [f"  SUGGESTED: {p['suggest']}"] if p["suggest"] else []
    if not full:
        return "\n".join(out)
    out += [f"  claim: {p['claim']}", f"  counts for: {p['for']}", f"  counts against: {p['against']}", f"  test: {p['test']}"]
    out += [f"  by model {m}: {x['for']} for, {x['against']} against" for m, x in sorted(p["by_model"].items()) if len(p["by_model"]) > 1]
    for k, split in sorted(p["by_condition"].items()):
        out.append(f"  when {k} ({p['conditions'].get(k, '?')}): " + "; ".join(
            f"{word}: {x['for']} for, {x['against']} against" + (f", came off {x['came off']} of {x['came off'] + x['did not']}" if x["came off"] + x["did not"] else "") for word, x in sorted(split.items())))
    out += [f"  where: {g} turns {', '.join(str(t) for gg, t in sorted(p['counted'][s]) if gg == g)} ({s})" for s in STANCES for g in sorted({g for g, _ in p["counted"][s]})]
    out += [f"  evidence {e['stance']} from elsewhere: {e['source']}" + (f": {e['note']}" if e.get("note") else "") for e in p["evidence"]]
    out += [f"  note ({a['stance']}, {a.get('game', 'elsewhere')[:8]}): {a['note']}" for a in p["attached"] if a.get("note") and "game" in a]
    if p["result"]:
        out.append(f"  tested {p['result']['verdict']}: {p['result']['numbers']} [{p['result']['where']}]")
    out += [f"  {h['at'][:10]} {h['by']}: -> {h['to']} ({h['reason']})" for h in p["history"][1:]]
    out += [f"  {r['at'][:10]} {r['by']}: reworded {', '.join([*r['was'], *('condition ' + c for c in r['conditions'])])} ({r['reason']})" for r in p["reworded"]]
    return "\n".join(out)


def in_words(v: Dict[str, Any], only: Optional[str] = None, full: bool = True) -> str:
    pats = {k: p for k, p in v["patterns"].items() if not p["merged_into"] and (only is None or k == only)}
    order = sorted(pats, key=lambda k: (STATES.index(pats[k]["state"]), -pats[k]["counts"]["for"], k))
    merged = [f"{k} was merged into {p['merged_into']}" for k, p in v["patterns"].items() if p["merged_into"] and only in (None, k)]
    return "\n\n".join([pattern_in_words(k, pats[k], full) for k in order] + merged) or "the register holds no pattern"


def open_patterns(v: Dict[str, Any]) -> Dict[str, Dict[str, Any]]:
    """The patterns a second pass may link to: every one that is not merged away, done or dropped."""
    return {k: p for k, p in v["patterns"].items() if not p["merged_into"] and p["state"] not in ("done", "dropped")}


def established(v: Dict[str, Any]) -> List[str]:
    """The open patterns a second pass must ACCOUNT for: those past ``noticed``, those counted in two games or more, and
    those suggested for testing. A pattern noticed in one game is only listed, so that the many one-game leads do not cost
    every later review a hunt each."""
    return sorted(k for k, p in open_patterns(v).items() if p["state"] != "noticed" or len(p["games"]) >= 2 or p["suggest"])
