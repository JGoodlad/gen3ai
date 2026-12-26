"""The text about ONE game, for the player who reads it beside that game (the add-on's look-back shows
``summaries/<id>.txt`` as plain text): sentences, no pattern id or other internal name, no word on who chose better, at
most ``LIMIT`` characters. It is made whole from the fact sheet, the review and the register each time, so a file that
differs from what they say now is written again (``write_missing``)."""
from __future__ import annotations

import re
from pathlib import Path
from typing import Any, Dict, List, Tuple

from main.assist.saved_games import REVIEW_MAX
from main.insights import facts as F
from main.insights import register as R
from main.insights import review as W
from main.insights import store

#: What the look-back shows of the file; the text is kept inside it by leaving out whole notes, never by a cut.
LIMIT = REVIEW_MAX
#: Signs of an internal name in a line written for the register: a run's or slug's name, a protocol tag, an identifier,
#: the pipeline's own words for its files, and praise or blame that the checker's word list does not hold.
INTERNAL = re.compile(r"\bX\d+\b|\||\[|\b\w+_\w+|\b[a-z0-9]+(?:-[a-z0-9]+){2,}\b|\bby-rule\b|\bsheet\b|\b(?:strength|weakness)\b")
SWINGS, RULES, QUOTE = 3, 6, 800


def path(root: Path, game: str) -> Path:
    return root / store.SUMMARIES / f"{game}.txt"


def _plain(text: str, f: Dict[str, Any]) -> bool:
    return not INTERNAL.search(text) and not W.verdict_words(text, f)


def _turns(turns: List[int]) -> str:
    ts = [str(t) for t in sorted(set(turns))]
    return f"turn {ts[0]}" if len(ts) == 1 else f"turns {', '.join(ts[:-1])} and {ts[-1]}"


def _short(text: str) -> str:
    text = " ".join(text.split())
    return text if len(text) <= QUOTE else text[:QUOTE].rsplit(" ", 1)[0] + " ..."


def _opening(h: Dict[str, Any]) -> str:
    end = f", {h['early']}" if h["early"] else ""
    word = {"win": "You won", "loss": "You lost", "tie": "It was a tie", "forfeit": "You forfeited"}.get(h["result"])
    said = f"{word} after {h['turns']} turns{'' if h['result'] == 'forfeit' else end}." if word else f"It lasted {h['turns']} turns{end}, and is not counted as a win or a loss."
    return f"Your game of {h['date']}. {said}"


def _points(n: int) -> str:
    return "0" if n == 0 else f"{abs(n)} {'in your favour' if n > 0 else 'against you'}"


def _by_code(f: Dict[str, Any]) -> List[str]:
    """What the fact sheet alone says."""
    c = f["counts"]
    out = [f"You chose as the model did on {c['same']} of {c['with_your_choice']} decisions."]
    other = [d["turn"] for d in f["decisions"] if d["agreed"] is False]
    if other:
        out[0] += f" You chose differently on {_turns(other)}."
    if f["luck"]:
        k = f["luck"]["headline"]
        out.append(f"Luck: {k['word']}. In points of win chance, about {_points(k['points'])} (the range: from {_points(k['low'])} to {_points(k['high'])}).")
    seen: Dict[Tuple[str, str], List[int]] = {}
    for d in f["decisions"]:
        for b in d["by_rule"]:
            if "owner" in b["who"]:
                seen.setdefault((re.sub(r"^\[[^\]]*\]\s*", "", b["why"]).rstrip("."), b["rule"]), []).append(d["turn"])
    for (why, rule), turns in list(seen.items())[:RULES]:
        out.append(f"On {_turns(turns)} your choice could not work as things stood: {why}."
                   + (" It can still have been meant for a Pokemon coming in." if rule == "no effect on the Pokemon that was in" else ""))
    swings: Dict[int, Dict[str, Any]] = {}
    for s in sorted(f["swings"], key=lambda s: -abs(s["win_next"] - s["win"])):
        swings.setdefault(s["turn"], s)
    top = sorted(list(swings.values())[:SWINGS], key=lambda s: s["turn"])
    if top:
        out.append("The model's estimate of your win chance moved most on " + "; ".join(f"turn {s['turn']} (from {s['win']:.0%} to {s['win_next']:.0%})" for s in top) + ".")
    return out


def _noticed(root: Path, game: str, v: Dict[str, Any], f: Dict[str, Any]) -> Tuple[List[str], int]:
    """A line for each thing the review noticed, the surest first, and how many notes are left out (about the record rather
    than the game, or in words that are not for this page). The register says on which turns a note counts and which way, so
    a note that was retracted there is gone here too."""
    ps, pats = W.paths(root, game), v["patterns"]
    if "merged" not in v["games"].get(game, {}) or not (ps["pass1"].exists() and ps["pass2"].exists()):
        return [], 0
    obs = {o["id"]: o for o in store.read_json(ps["pass1"])["observations"]}
    found: Dict[Tuple[str, str], List[int]] = {}
    links = [(obs[ln["observation"]], ln) for ln in store.read_json(ps["pass2"])["links"] if ln["observation"] in obs]
    for o, ln in sorted(links, key=lambda x: (-W.CONFIDENCE.index(x[0]["confidence"]), -len(x[0]["turns"]))):
        pid = ln.get("pattern") or ln["new_pattern"]["id"]
        while pid in pats and pats[pid]["merged_into"]:
            pid = pats[pid]["merged_into"]
        for stance in R.STANCES if pid in pats else ():
            turns = [t for t in ln.get("turns") or o["turns"] if (game, t) in pats[pid]["counted"][stance]]
            if turns:
                found.setdefault((pid, stance), []).extend(turns)
    lines, out = [], 0
    for (pid, stance), turns in found.items():
        p = pats[pid]
        if p["whose"] == "panel" or not _plain(p["title"], f):
            out += 1
            continue
        on = _turns(turns)
        lines.append(f"- {on[0].upper() + on[1:]}{'' if stance == 'for' else ', where this did NOT happen'}: {p['title'].rstrip('.')}{'' if p['title'].endswith('?') else '.'}")
    return lines, out


def text(root: Path, game: str, v: Dict[str, Any]) -> str:
    """The game's text. ``v`` is ``register.view``."""
    f = F.read(root, game)
    if f is None:
        raise R.Refused(f"{game} has no fact sheet")
    head = [_opening(f["header"]), *_by_code(f)]
    lines, out = _noticed(root, game, v, f)
    q, tail = v["games"].get(game, {}).get("question"), []
    asked = _short(re.sub(r"^\([^)]*\)\s*", "", q["asked"])) if q else ""       # (a remark of the pipeline's before the question)
    if q and _plain(asked, f):
        tail = ["", f"A question about turn {q['turn']}: {asked}"] + ([f"You answered: \"{_short(q['answer'])}\""] if q["answer"] else [])

    def whole() -> str:
        body = ["", "What the review noticed. Nobody knows yet which choices were right. \"The owner\" is you; \"the model\" is the program that gives the advice.", *lines] if lines else []
        more = [f"{out} more note{'s are' if out > 1 else ' is'} not shown here."] if out else []
        return "\n".join(head + body + more + tail) + "\n"
    while len(whole()) > LIMIT and lines:
        lines.pop()
        out += 1
    return whole()


def write(root: Path, game: str, v: Dict[str, Any]) -> bool:
    """Writes the game's file when it is missing or says something else than the text now; whether it did."""
    p, new = path(root, game), text(root, game, v)
    if p.exists() and p.read_text() == new:
        return False
    store.write(p, new)
    return True


def write_missing(root: Path) -> List[str]:
    """Every game the register has a review of gets its file, or its file brought up to date; the games written."""
    v = R.view(R.load(root))
    return [g for g, st in v["games"].items() if "merged" in st and F.read(root, g) is not None and write(root, g, v)]
