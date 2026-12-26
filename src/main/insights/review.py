"""A REVIEW of one game, as two files an agent writes, and the checker that decides whether the register takes them.

``<id>.pass1.json`` is written from the fact sheet ALONE, before the reviewer has seen the register:

    {"schema": "gen3ai_review_pass1_v1", "game": "<id>", "reviewer": "<who>", "prompt_sha256": "<as the brief printed it>",
     "observations": [{"id": "o1", "turns": [10, 12], "kind": "<one of the register's kinds>", "whose": "owner | model | opponent | panel",
                       "saw": "what the sheet shows on those turns; its numbers exactly as printed",
                       "claim": "the general pattern, said so that it could be false",
                       "for": "what would count as it happening", "against": "what would count against it",
                       "test": "how thousands of banked games could be asked", "confidence": "low | medium | high",
                       "bet_on": "switch | stay" (only for a bet on what they do),
                       "proposed_kind": "a short name: what it covers" (only with kind other; the register then grows by that kind)}]}

``<id>.pass2.json`` is written after ``python -m main.insights patterns <id>`` has shown the open patterns (that command
records pass one's hash: pass one may not change afterwards):

    {"schema": "gen3ai_review_pass2_v1", "game": "<id>",
     "links": [{"observation": "o1", "pattern": "<its id>", "stance": "for | against", "turns": [10] (optional: those of the
                observation's turns that count; default all), "conditions": {"<name>": true | false | null}}
               | {"observation": "o2", "new_pattern": {"id": "a-new-slug", "title": "..."}}],
     "for":     [{"pattern": "<id>", "turns": [9], "saw": "one more occasion where the pattern DID happen", "conditions": {...}}],
     "against": [{"pattern": "<id>", "turns": [7], "saw": "an occasion where the pattern did NOT happen", "conditions": {...}}],
     "no_occasion": ["<id>", ...]   (the open patterns this game gave no occasion for: looked, and nothing either way),
     "question": null | {"turn": 10, "observation": "o1", "text": "one short question to the owner?"}}

Every pattern that ``patterns`` showed IN FULL (``register.established``) must be accounted for: in a link, under ``for``
or ``against``, or in ``no_occasion``. The patterns noticed in one game only are listed by title, to link to.

``check`` refuses: a number in ``saw`` or in the question that the sheet does not print for the turns named (or for the
game); a turn the game does not have; a kind, whose or pattern the register does not know; a missing ``against``; words
that call a choice right or wrong where no judge has passed its test; a question about a turn that is not surprising.
"""
from __future__ import annotations

import re
from pathlib import Path
from typing import Any, Dict, List, Optional, Tuple

from main.insights import facts as F
from main.insights import register as R
from main.insights import store

PASS1, PASS2 = "gen3ai_review_pass1_v1", "gen3ai_review_pass2_v1"
CONFIDENCE = ("low", "medium", "high")
BETS = {"switch": "switch", "stay": "move"}                   # a bet on what they do -> the kind of action that makes it come off
TEXTS = ("saw", "claim", "for", "against", "test")
MAX_QUESTION = 240
#: Words that say a choice was right or wrong. Only a judge that passed its test may; a reviewer may not.
VERDICT = re.compile(r"\b(mistakes?|mistaken|blunder(?:s|ed)?|misplay(?:s|ed)?|should(?:\s+not|n't)?\s+have|ought\s+to\s+have|incorrect(?:ly)?|correct(?:ly)?|wrong(?:ly)?|"
                     r"(?:sub)?optimal(?:ly)?|threw|thrown|(?:right|wrong|better|best|bad|good|poor|strong|weak)\s+(?:call|choice|play|move|decision|idea)|"
                     r"(?:was|were|is)\s+(?:right|better|worse|best)|wasted|pointless|needless(?:ly)?)\b", re.IGNORECASE)
QUOTED = re.compile(r"\"([^\"]*)\"|\u201c([^\u201d]*)\u201d")


def paths(root: Path, game: str) -> Dict[str, Path]:
    d = root / store.REVIEWS
    return {k: d / f"{game}.{k}.json" for k in ("pass1", "pass2", "opened", "check")}


def prompt() -> str:
    return (Path(__file__).parent / "review_prompt.md").read_text()


def prompt_sha256() -> str:
    import hashlib
    return hashlib.sha256(prompt().encode()).hexdigest()


# -- the rules -------------------------------------------------------------------------------------------------------------
def _owner_words(f: Dict[str, Any]) -> str:
    said = [f.get("note") or "", (f.get("question") or {}).get("answer") or ""] + [d.get("note") or "" for d in f["decisions"]]
    return " ".join(said)


def verdict_words(text: str, f: Dict[str, Any]) -> List[str]:
    """The words of ``text`` that call a choice right or wrong, leaving out what it quotes of the owner's own words."""
    owner = _owner_words(f)

    def keep(m: "re.Match[str]") -> str:
        inner = m.group(1) if m.group(1) is not None else m.group(2)
        return "" if inner and inner.strip(" .") and inner.strip(" .") in owner else m.group(0)
    return [m.group(0) for m in VERDICT.finditer(QUOTED.sub(keep, text))]


def judged(f: Dict[str, Any], turns: List[int]) -> bool:
    """Whether every one of these turns holds a verdict of a judge that passed its test."""
    return bool(turns) and all(any(d["turn"] == t and d["verdict"] for d in f["decisions"]) for t in turns)


def surprising(f: Dict[str, Any]) -> List[int]:
    """The turns a question may be about: the owner chose otherwise than the pick, a choice could not work by rule or was a
    bet, or the win estimate swung."""
    swung = {s["turn"] for s in f["swings"]}
    return sorted({d["turn"] for d in f["decisions"] if d["agreed"] is False or d["by_rule"] or d["bet_on_a_switch"] or d["turn"] in swung})


def _numbers(text: str, f: Dict[str, Any], turns: List[int]) -> List[str]:
    ok = F.allowed(f, turns)
    return [x for x in F.numbers_in(text) if x not in ok and x.lstrip("+") not in ok]


def _turns(x: Any, f: Dict[str, Any]) -> Optional[str]:
    have = {d["turn"] for d in f["decisions"]}
    if not (isinstance(x, list) and x and all(isinstance(t, int) and not isinstance(t, bool) for t in x)):
        return "turns is a list of turn numbers, at least one"
    gone = [t for t in x if t not in have]
    return f"the game has no decision on turn {gone[0]}" if gone else None


def proposed_kind(o: Dict[str, Any]) -> Optional[Tuple[str, str]]:
    """The kind an observation of kind ``other`` proposes: (its name, what it covers), or None when it names none.
    Written ``"a short name: what it covers"`` or ``{"kind": ..., "what": ...}``."""
    p = o.get("proposed_kind")
    name, what = (p.get("kind"), p.get("what")) if isinstance(p, dict) else p.partition(":")[::2] if isinstance(p, str) else (None, None)
    name = " ".join(str(name or "").lower().split())
    ok = bool(re.fullmatch(r"[a-z][a-z ]{2,39}", name)) and name != "other"
    return (name, str(what or "").strip() or name) if ok else None


def kind_of(o: Dict[str, Any]) -> str:
    """The kind a pattern made from this observation gets: its own, or the one it proposes."""
    p = proposed_kind(o) if o.get("kind") == "other" else None
    return p[0] if p else o["kind"]


def check_pass1(one: Any, f: Dict[str, Any], kinds: Dict[str, str]) -> List[Dict[str, str]]:
    bad: List[Dict[str, str]] = []

    def no(where: str, why: str) -> None:
        bad.append({"where": where, "why": why})
    if not isinstance(one, dict) or one.get("schema") != PASS1 or one.get("game") != f["game"] or not isinstance(one.get("observations"), list):
        return [{"where": "pass one", "why": f"it is not {{schema: {PASS1}, game: {f['game']}, observations: [...]}}"}]
    if not one.get("reviewer"):
        no("pass one", "it does not say who reviewed (reviewer)")
    if not re.fullmatch(r"[0-9a-f]{64}", str(one.get("prompt_sha256"))):
        no("pass one", "prompt_sha256 is not a hash: copy the one the brief prints, so that the review says which prompt it followed")
    seen: List[str] = []
    for i, o in enumerate(one["observations"]):
        at = f"observation {o.get('id', i) if isinstance(o, dict) else i}"
        if not isinstance(o, dict) or not isinstance(o.get("id"), str) or o["id"] in seen:
            no(at, "an observation is an object with an id of its own")
            continue
        seen.append(o["id"])
        extra = set(o) - {"id", "turns", "kind", "whose", "confidence", "bet_on", "proposed_kind", *TEXTS}
        if extra:
            no(at, f"it holds what an observation has no place for: {', '.join(sorted(extra))}")
        why = _turns(o.get("turns"), f)
        if why:
            no(at, why)
            continue
        if o.get("kind") not in kinds:
            no(at, f"kind {o.get('kind')!r} is not one of the register's ({', '.join(kinds)})")
        if o.get("kind") == "other" and proposed_kind(o) is None:
            no(at, "kind other needs proposed_kind: \"a short name: what it covers\" (the name: a few plain words)")
        if o.get("whose") not in R.WHOSE:
            no(at, f"whose is one of: {', '.join(R.WHOSE)}")
        if o.get("confidence") not in CONFIDENCE:
            no(at, f"confidence is one of: {', '.join(CONFIDENCE)}")
        empty = [k for k in TEXTS if not (isinstance(o.get(k), str) and o[k].strip())]
        if empty:
            no(at, f"it does not say: {', '.join(empty)}")
            continue
        if o["for"].strip() == o["against"].strip():
            no(at, "what counts against is the same text as what counts for: the claim could not be false")
        if "bet_on" in o and (o["bet_on"] not in BETS or o["whose"] not in ("owner", "model")):
            no(at, "bet_on is switch or stay, for a choice of the owner's or the model's")
        for x in _numbers(o["saw"], f, o["turns"]):
            no(at, f"saw quotes {x}, which the sheet does not print for turns {', '.join(map(str, o['turns']))} or for the game")
        if not judged(f, o["turns"]):
            for w in verdict_words(o["saw"] + " \n " + o["claim"], f):
                no(at, f"\"{w}\" says a choice was right or wrong, and no judge has passed its test for these turns")
    return bad


def check_pass2(two: Any, one: Dict[str, Any], f: Dict[str, Any], v: Dict[str, Any], shown: Optional[List[str]] = None) -> List[Dict[str, str]]:
    """``shown``: the patterns ``patterns`` showed this reviewer in full (default: the established ones); each must be accounted for."""
    bad: List[Dict[str, str]] = []

    def no(where: str, why: str) -> None:
        bad.append({"where": where, "why": why})
    if not isinstance(two, dict) or two.get("schema") != PASS2 or two.get("game") != f["game"] or not isinstance(two.get("links"), list) \
            or not all(isinstance(two.get(k, []), list) for k in ("for", "against", "no_occasion")) or "question" not in two:
        return [{"where": "pass two", "why": f"it is not {{schema: {PASS2}, game: {f['game']}, links: [...], for: [...], against: [...], no_occasion: [...], question: null or {{...}}}}"}]
    pats = R.open_patterns(v)
    told: List[str] = []
    obs = {o["id"]: o for o in one.get("observations", []) if isinstance(o, dict) and isinstance(o.get("id"), str)}
    linked: List[str] = []
    new: List[str] = []

    def conditions(at: str, pid: str, c: Any) -> None:
        if c is None:
            return
        if not isinstance(c, dict) or set(c) - set(pats[pid]["conditions"]) or any(x not in (True, False, None) for x in c.values()):
            no(at, f"conditions holds true, false or null for the conditions of {pid}: {', '.join(pats[pid]['conditions']) or 'it has none'}")
    for i, ln in enumerate(two["links"]):
        at = f"link {i}"
        if not isinstance(ln, dict) or ln.get("observation") not in obs or ln["observation"] in linked:
            no(at, "a link names one observation of pass one, and each observation is linked once")
            continue
        linked.append(ln["observation"])
        at = f"link of {ln['observation']}"
        if ("pattern" in ln) == ("new_pattern" in ln):
            no(at, "it names a pattern of the register OR a new_pattern, one of the two")
        elif "pattern" in ln:
            if ln["pattern"] not in pats:
                no(at, f"the register has no open pattern {ln['pattern']!r}")
                continue
            if ln.get("stance") not in R.STANCES:
                no(at, "stance is for or against")
            if "turns" in ln and (_turns(ln["turns"], f) or not set(ln["turns"]) <= set(obs[ln["observation"]]["turns"])):
                no(at, "its turns are some of the observation's own turns: those that count for or against this pattern")
            conditions(at, ln["pattern"], ln.get("conditions"))
            told.append(ln["pattern"])
        else:
            n = ln["new_pattern"]
            if not (isinstance(n, dict) and isinstance(n.get("id"), str) and R.SLUG.match(n["id"]) and isinstance(n.get("title"), str) and n["title"].strip()):
                no(at, "new_pattern is {id: lower-case-words-with-hyphens, title: one line}")
            elif n["id"] in new or (n["id"] in v["patterns"] and (n["id"] not in pats or pats[n["id"]]["title"].strip() != n["title"].strip())):
                no(at, f"the id {n['id']} is taken" + (" by another pattern: link to it with \"pattern\"" if n["id"] in v["patterns"] else ""))
            elif n["id"] in pats:                             # (the same reviewer's own proposal from another game of its batch, merged since)
                told.append(n["id"])
            else:
                new.append(n["id"])
    for oid in obs:
        if oid not in linked:
            no(f"observation {oid}", "pass two does not link it to a pattern or a new one")
    for at, a in [(f"{stance} {i}", a) for stance in R.STANCES for i, a in enumerate(two.get(stance, []))]:
        if not isinstance(a, dict) or a.get("pattern") not in pats:
            no(at, "it names an open pattern of the register")
            continue
        told.append(a["pattern"])
        why = _turns(a.get("turns"), f)
        if why or not (isinstance(a.get("saw"), str) and a["saw"].strip()):
            no(at, why or "it does not say what was seen (saw)")
            continue
        conditions(at, a["pattern"], a.get("conditions"))
        for x in _numbers(a["saw"], f, a["turns"]):
            no(at, f"saw quotes {x}, which the sheet does not print for turns {', '.join(map(str, a['turns']))} or for the game")
        if not judged(f, a["turns"]):
            for w in verdict_words(a["saw"], f):
                no(at, f"\"{w}\" says a choice was right or wrong, and no judge has passed its test for these turns")
    nothing = two.get("no_occasion", [])
    for pid in nothing:
        if pid not in pats or pid in told:
            no("no_occasion", f"{pid!r} is not an open pattern" if pid not in pats else f"{pid} is counted above and also listed as having no occasion")
    silent = sorted((set(shown if shown is not None else R.established(v)) & set(pats)) - set(told) - set(nothing))
    if silent:
        no("pass two", f"it does not say what this game held for: {', '.join(silent)} (each open pattern goes in a link, under for or against, or in no_occasion)")
    q = two["question"]
    if q is not None:
        if not (isinstance(q, dict) and isinstance(q.get("turn"), int) and isinstance(q.get("text"), str) and q["text"].strip().endswith("?")):
            no("question", "a question is {turn, text ending in a question mark, observation (optional)}")
        elif f.get("question") and f["question"]["asked"] != q["text"].strip():
            no("question", "this game's one question was asked already")
        else:
            if q["turn"] not in surprising(f):
                no("question", f"turn {q['turn']} is not a surprising one (a different choice, a choice that could not work by rule, or a swing): ask nothing")
            if len(q["text"]) > MAX_QUESTION:
                no("question", f"it is longer than {MAX_QUESTION} characters: one short question")
            if q.get("observation") is not None and q["observation"] not in obs:
                no("question", "its observation is not one of pass one")
            for x in _numbers(q["text"], f, [q["turn"]]):
                no("question", f"it quotes {x}, which the sheet does not print for turn {q['turn']} or for the game")
            for w in verdict_words(q["text"], f):
                no("question", f"\"{w}\" says a choice was right or wrong: ask what they expected, not whether it was right")
    return bad


# -- the files -------------------------------------------------------------------------------------------------------------
def _load(p: Path) -> Tuple[Any, Optional[str]]:
    if not p.exists():
        return None, "it is not written yet"
    try:
        return store.read_json(p), None
    except ValueError as exc:
        return None, f"it is not JSON ({exc})"


def accepted(log: List[Dict[str, Any]], game: str, pass1: Optional[str], pass2: Optional[str]) -> Optional[Tuple[Dict[str, Any], List[Dict[str, Any]]]]:
    """The ``merged`` event that took THESE two files into the register, and the log as it stood before that merge wrote
    its first event; None when the review was never merged, or when a pass has changed since."""
    done = [e for e in log if e["ev"] == "merged" and e["game"] == game and e.get("pass1_sha256") == pass1 and e.get("pass2_sha256") == pass2]
    if not done or not pass1 or not pass2:
        return None
    first, left = done[0]["n"], done[0].get("attached", 0)
    while first:                                                   # (a merge adds its events in one go: [kind,] pattern, attach ..., question, merged)
        e, after = log[first - 1], log[first]
        own = (e["ev"] == "question" and after is done[0] and e["game"] == game) or (e["ev"] == "attach" and left > 0 and e.get("game") == game) \
            or (e["ev"] == "pattern" and after["ev"] == "attach" and after["pattern"] == e["id"]) or (e["ev"] == "kind" and after["ev"] == "pattern" and after["kind"] == e["kind"])
        if not own:
            break
        left -= e["ev"] == "attach"
        first -= 1
    return done[0], log[:first]


def check(root: Path, game: str, only_pass_one: bool = False) -> Dict[str, Any]:
    """Checks a game's review against its fact sheet and the register, and writes the result beside it.

    A review the register has taken already is judged against the register it was written for, not today's: its own new
    pattern may since have been merged away, dropped or reworded. A refusal then is real, unless the fact sheet has been
    made again since (``merged`` holds the hash of the sheet that was checked): the check says so and stands."""
    f = F.read(root, game)
    ps = paths(root, game)
    log = R.load(root)
    was = None if only_pass_one else accepted(log, game, store.sha256(ps["pass1"]), store.sha256(ps["pass2"]))
    v = R.view(was[1] if was else log)
    out: Dict[str, Any] = {"game": game, "at": store.now(), "ok": False, "refused": [], "warnings": [], "accepted": was and {"event": was[0]["n"], "at": was[0]["at"]},
                           "facts_sha256": store.sha256(F.paths(root, game)[0]),
                           "pass1_sha256": store.sha256(ps["pass1"]), "pass2_sha256": None if only_pass_one else store.sha256(ps["pass2"]), "passes": 1 if only_pass_one else 2}
    if f is None:
        out["refused"].append({"where": "fact sheet", "why": "there is none: python -m main.insights facts " + game})
        return out
    one, why = _load(ps["pass1"])
    if why:
        out["refused"].append({"where": "pass one", "why": why})
    else:
        out["refused"] += check_pass1(one, f, v["kinds"])
        if isinstance(one, dict) and one.get("prompt_sha256") != prompt_sha256():
            out["warnings"].append("pass one followed an older review prompt than this checkout's")
        if isinstance(one, dict) and len(one.get("observations") or []) > 10:
            out["warnings"].append(f"{len(one['observations'])} observations: more than ten is usually stories")
    if not only_pass_one and not out["refused"]:
        two, why = _load(ps["pass2"])
        opened, _ = _load(ps["opened"])
        if why:
            out["refused"].append({"where": "pass two", "why": why})
        elif not opened or opened.get("pass1_sha256") != out["pass1_sha256"]:
            out["refused"].append({"where": "pass one", "why": "it changed after the register was shown (or `patterns` was never run): pass one is written blind"})
        else:
            out["refused"] += check_pass2(two, one, f, v, opened.get("shown"))
            pats = R.open_patterns(v)
            byid = {o["id"]: o for o in one["observations"]}
            out["warnings"] += [f"{ln['observation']} is the {byid[ln['observation']]['whose']}'s and {ln['pattern']} is the {pats[ln['pattern']]['whose']}'s: its turns count there all the same"
                                for ln in (two.get("links", []) if isinstance(two, dict) else []) if isinstance(ln, dict) and ln.get("pattern") in pats
                                and ln.get("observation") in byid and byid[ln["observation"]]["whose"] != pats[ln["pattern"]]["whose"]]
    if was and out["refused"] and was[0].get("facts_sha256") not in (None, out["facts_sha256"]):
        out["warnings"] += [f"the fact sheet has been made again since the review was accepted; against today's sheet: {r['where']}: {r['why']}" for r in out["refused"]]
        out["refused"] = []
    out["ok"] = not out["refused"]
    if not only_pass_one:
        for p in (ps["pass1"], ps["pass2"]):
            if p.exists():
                p.chmod(0o600)
        store.write_json(ps["check"], out)
    return out


def check_in_words(c: Dict[str, Any]) -> str:
    head = f"{c['game']}: " + ("the review is taken" if c["ok"] else f"REFUSED, {len(c['refused'])} reasons")
    if c.get("accepted"):
        head += f" (accepted {c['accepted']['at'][:16]}, event {c['accepted']['event']}: judged against the register as it was then)"
    head += (" (pass one only)" if c["passes"] == 1 else "")
    return "\n".join([head] + [f"  {r['where']}: {r['why']}" for r in c["refused"]] + [f"  warning: {w}" for w in c["warnings"]])


def open_pass_two(root: Path, game: str, reopen: bool = False) -> Dict[str, Any]:
    """Pass one must stand before the register is shown; its hash is written down so that it cannot change afterwards.
    A pass one that differs from the one already shown the register is refused, unless the operator reopens the review
    (the marker then says so: that review was not blind)."""
    c = check(root, game, only_pass_one=True)
    was, _ = _load(paths(root, game)["opened"])
    if c["ok"] and was and was.get("pass1_sha256") != c["pass1_sha256"] and not reopen:
        c["ok"] = False
        c["refused"].append({"where": "pass one", "why": f"the register was shown for this game at {was.get('at')}, and pass one has changed since; it is written blind (the operator may --reopen)"})
    elif c["ok"]:
        store.write_json(paths(root, game)["opened"], {"game": game, "pass1_sha256": c["pass1_sha256"], "at": store.now(), "blind": not (was and reopen) and (was or {}).get("blind", True),
                                                       "shown": R.established(R.view(R.load(root)))})
    return c


# -- into the register -----------------------------------------------------------------------------------------------------
def _came_off(f: Dict[str, Any], turns: List[int], bet: Optional[str]) -> Optional[List[bool]]:
    if bet is None:
        return None
    did = {d["turn"]: d["they_kind"] for d in reversed(f["decisions"]) if not d["forced"]}
    return [did.get(t) == BETS[bet] for t in turns]


def events_of(root: Path, game: str) -> List[Dict[str, Any]]:
    """The register's events a checked review amounts to. Raises ``register.Refused`` when the check is not current."""
    ps = paths(root, game)
    done = accepted(R.load(root), game, store.sha256(ps["pass1"]), store.sha256(ps["pass2"]))
    if done:
        raise R.Refused(f"{game}: the register took this review already (event {done[0]['n']}, {done[0]['at'][:16]})")
    c, why = _load(ps["check"])
    current = c and c["ok"] and c["passes"] == 2 and all(c[f"{k}_sha256"] == store.sha256(p) for k, p in (("pass1", ps["pass1"]), ("pass2", ps["pass2"]), ("facts", F.paths(root, game)[0])))
    if not current:
        raise R.Refused(f"{game}: its review has no passing check of the files as they are now: python -m main.insights check {game}")
    f, one, two = F.read(root, game), store.read_json(ps["pass1"]), store.read_json(ps["pass2"])
    assert f is not None
    obs = {o["id"]: o for o in one["observations"]}
    common = {"game": game, "date": (f["header"]["date"] or "")[:10] or None, "model_sha256": f["header"]["model_sha256"]}
    out: List[Dict[str, Any]] = []
    was = R.view(R.load(root))
    kinds, made = set(was["kinds"]), set(was["patterns"])     # (a pattern another game's merge has made already is attached to, not made again)
    for ln in two["links"]:
        o = obs[ln["observation"]]
        pid = ln.get("pattern") or ln["new_pattern"]["id"]
        if "new_pattern" in ln and pid not in made:
            made.add(pid)
            if kind_of(o) not in kinds:                       # (the list of kinds grows by what a review proposes; the log says who added it)
                kinds.add(kind_of(o))
                out.append({"ev": "kind", "kind": kind_of(o), "what": (proposed_kind(o) or ("", ""))[1]})
            out.append({"ev": "pattern", "id": pid, "title": ln["new_pattern"]["title"], "kind": kind_of(o), **{k: o[k] for k in ("whose", "claim", "for", "against", "test")}})
        turns = ln.get("turns") or o["turns"]
        e = {"ev": "attach", "pattern": pid, "stance": ln.get("stance", "for"), "source": f"review of {game} by {one['reviewer']}, {o['id']}", "turns": turns, "note": o["saw"], **common}
        off = _came_off(f, turns, o.get("bet_on"))
        out.append({**e, **({"conditions": ln["conditions"]} if ln.get("conditions") else {}), **({"came_off": off} if off is not None else {})})
    for stance in R.STANCES:
        for i, a in enumerate(two.get(stance, [])):
            out.append({"ev": "attach", "pattern": a["pattern"], "stance": stance, "source": f"review of {game} by {one['reviewer']}, {stance} {i}", "turns": a["turns"], "note": a["saw"],
                        **common, **({"conditions": a["conditions"]} if a.get("conditions") else {})})
    q = two["question"]
    if q is not None:
        out.append({"ev": "question", "game": game, "turn": q["turn"], "asked": q["text"].strip(), **({"observation": q["observation"]} if q.get("observation") else {})})
    out.append({"ev": "merged", "game": game, "pass1_sha256": c["pass1_sha256"], "pass2_sha256": c["pass2_sha256"], "facts_sha256": c["facts_sha256"], "attached": sum(e["ev"] == "attach" for e in out)})
    return out
