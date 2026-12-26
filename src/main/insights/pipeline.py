"""Where every game stands, read from the files alone (``pending``); the brief a reviewer is given; what the owner is
sent after a game and once a week. Nothing here keeps state of its own: a fresh operator runs ``pending`` and goes on."""
from __future__ import annotations

import time
from pathlib import Path
from typing import Any, Dict, List, Optional

from main.assist import games as V
from main.insights import facts as F
from main.insights import one_game
from main.insights import register as R
from main.insights import review as W
from main.insights import store

#: The steps of a game, in order, each with the command that does it for several games at once.
STEPS = {
    "facts": ("the fact sheet is missing or older than what it was made from", "facts"),
    "skip": ("nothing differs, nothing failed, nothing swung: no review is needed", "skip {ids} --why \"nothing to review\""),
    "review": ("no review yet: dispatch ONE reviewer with the brief (or do a short game yourself, by the same brief)", "brief {ids}"),
    "pass two": ("pass one is written, pass two is not: the reviewer did not finish", "brief {ids}"),
    "check": ("the review is written and not checked as it stands", "check {ids}"),
    "fix": ("the checker refused the review: send the refusals back to the reviewer", "check {ids}"),
    "merge": ("checked: into the register", "merge {ids}"),
    "summary": ("merged or skipped: the owner has not been sent their summary", "summary {ids}   # send it, then: sent {ids}"),
    "answer": ("a question to the owner is open: when they answer, record it", "answer <id> \"what they said\""),
}
DONE = "done"
#: ``pending`` names this many suggested promotions, the ones seen in the most games first, and counts the rest.
SUGGESTIONS = 3


def owner_games(games_dir: Path) -> List[Dict[str, Any]]:
    """The owner's finished public games, oldest first: ``{game, path, record}`` (the note attached)."""
    paths, skip, noted = V.files(games_dir), V.not_the_owners(games_dir), V.notes(games_dir)
    out = []
    for gid, p in paths.items():
        if gid in skip:
            continue
        g = V.read(p)
        head = next((e for e in g["events"] if e["k"] == "head"), None)
        if head is None or head.get("where") != "public" or g["state"] != "finished":
            continue
        g["note"] = noted.get(gid, {})
        out.append({"game": gid, "path": p, "record": g, "t": head.get("t") or 0})
    return sorted(out, key=lambda x: (x["t"], x["game"]))


# -- the one question, on its way to the owner and back ---------------------------------------------------------------------
def ask_path(games_dir: Path, game: str) -> Path:
    """The question as the add-on's look-back reads it (the saved-games format, section 7): one small file beside the game."""
    return games_dir / f"{game}.ask.json"


def ask_id(game: str, turn: int) -> str:
    return f"{game}-t{turn}"


def sync_asks(root: Path, games_dir: Path, by: str = "the owner, in the look-back") -> List[str]:
    """Brings the question files and the register into line: an open question has its file; an answer the owner typed in the
    look-back (a ``note`` event with ``why: "answer"`` whose ``asked.id`` is ours; the last one counts, an empty one is none)
    goes into the register; an answered question's file is removed. The games it recorded an answer for."""
    answered = []
    games = {g["game"]: g for g in owner_games(games_dir)}
    for gid, st in R.view(R.load(root))["games"].items():
        q, g = st.get("question"), games.get(gid)
        if not q or g is None:
            continue
        if not q["answer"]:
            typed = [e for e in g["record"]["events"] if e["k"] == "note" and e.get("why") == "answer" and (e.get("asked") or {}).get("id") == ask_id(gid, q["turn"])]
            if typed and typed[-1].get("text", "").strip():
                R.append(root, [{"ev": "answer", "game": gid, "answer": typed[-1]["text"].strip()}], by)
                answered.append(gid)
                q = {**q, "answer": typed[-1]["text"]}
        p = ask_path(games_dir, gid)
        if q["answer"]:
            p.unlink(missing_ok=True)
        elif not p.exists():
            f = F.read(root, gid)
            at = [d for d in (f or {}).get("decisions", []) if d["turn"] == q["turn"]]
            first = next((d for d in at if d["agreed"] is False or d["by_rule"]), next((d for d in at if not d["forced"]), None))
            if first is not None:
                store.write_json(p, {"id": ask_id(gid, q["turn"]), "rqid": first["rqid"], "text": q["asked"]})
    return answered


def make_facts(root: Path, games_dir: Path, ids: Optional[List[str]] = None) -> List[Dict[str, Any]]:
    """Writes the fact sheet of each named game (default: of every game whose sheet is missing or out of date), after taking
    in any answer the owner typed in the look-back; then brings the reviewed games' texts up to date."""
    sync_asks(root, games_dir)
    v = R.view(R.load(root))
    made = []
    for g in owner_games(games_dir):
        q = v["games"].get(g["game"], {}).get("question")
        old = F.read(root, g["game"])
        stale = old is None or old.get("schema") != F.SCHEMA or old["sources"] != F.sources(g["game"], g["path"], g["record"]["note"], q)
        if (ids is None and stale) or (ids is not None and g["game"] in ids):
            made.append(F.write(root, g["record"], g["path"], q))
    one_game.write_missing(root)
    return made


def status(root: Path, games_dir: Path) -> List[Dict[str, Any]]:
    """Each of the owner's finished games with the step it waits for (``done`` when nothing is left)."""
    v = R.view(R.load(root))
    out = []
    for g in owner_games(games_dir):
        gid, st = g["game"], v["games"].get(g["game"], {})
        f, ps = F.read(root, gid), W.paths(root, gid)
        stale = f is None or f.get("schema") != F.SCHEMA or f["sources"] != F.sources(gid, g["path"], g["record"]["note"], st.get("question"))
        closed = "merged" in st or "skipped" in st
        if closed:
            q = st.get("question")
            step = "summary" if "sent" not in st else "answer" if q and not q["answer"] else DONE
        elif stale:
            step = "facts"
        elif not ps["pass1"].exists():
            step = "review" if f["worth_a_review"] else "skip"
        elif not ps["pass2"].exists():
            step = "pass two"
        else:
            c = store.read_json(ps["check"]) if ps["check"].exists() else None
            fresh = c and c["passes"] == 2 and c["pass1_sha256"] == store.sha256(ps["pass1"]) and c["pass2_sha256"] == store.sha256(ps["pass2"]) and c["facts_sha256"] == store.sha256(F.paths(root, gid)[0])
            step = "check" if not fresh else "merge" if c["ok"] else "fix"
        s = V.summary(g["record"])
        out.append({"game": gid, "date": s["date"], "turns": s["turns"], "result": s["result"], "decisions": s["decisions"], "overrides": s["overrides"], "step": step,
                    "sheet_out_of_date": bool(closed and stale), "question": st.get("question")})
    return out


def pending_in_words(rows: List[Dict[str, Any]], v: Dict[str, Any], command: str) -> str:
    out: List[str] = []
    for step, (why, cmd) in STEPS.items():
        ids = [r["game"] for r in rows if r["step"] == step]
        if not ids:
            continue
        out.append(f"{len(ids)} game{'s' if len(ids) > 1 else ''}: {step}. {why[0].upper() + why[1:]}.")
        out += [f"    {r['game']}  {r['date']}  {r['turns']} turns, {r['result']}, {r['overrides']} different of {r['decisions']}"
                + (f"; asked about turn {r['question']['turn']}: {r['question']['asked']}" if step == "answer" else "") for r in rows if r["step"] == step]
        out.append(f"  I {cmd.format(ids=' '.join(ids))}")
    old = [r["game"] for r in rows if r["sheet_out_of_date"]]
    if old:
        out.append(f"{len(old)} closed game{'s have' if len(old) > 1 else ' has'} new files beside {'them' if len(old) > 1 else 'it'} (a luck report, a split, a note): refresh the sheet"
                   f" with\n  I facts {' '.join(old)}")
    hints = sorted(((k, p) for k, p in v["patterns"].items() if p["suggest"] == "worth testing"),
                   key=lambda kp: (-(kp[1]["counts"]["for"] - kp[1]["counts"]["against"]), -len(kp[1]["games"]), kp[0]))
    out += [f"suggested: {k} -> worth testing ({p['counts']['for']} for, {p['counts']['against']} against, {len(p['games'])} games): I register show {k}" for k, p in hints[:SUGGESTIONS]]
    out += [f"  and {len(hints) - SUGGESTIONS} more suggested for testing (I register show lists every pattern with SUGGESTED under it)"] if len(hints) > SUGGESTIONS else []
    doubt = sorted(((k, p) for k, p in v["patterns"].items() if p["suggest"] == "dropping or rewording"), key=lambda kp: (kp[1]["counts"]["for"] - kp[1]["counts"]["against"], kp[0]))
    out += [f"{len(doubt)} noticed pattern{'s have' if len(doubt) > 1 else ' has'} more counted against than for (drop or reword), the first: {doubt[0][0]} ({doubt[0][1]['counts']['for']} for, {doubt[0][1]['counts']['against']} against)"] if doubt else []
    out = [f"I() {{ ({command} \"$@\"); }}   # paste once; the lines below call it", *out] if out else out
    done = sum(r["step"] == DONE for r in rows)
    return "\n".join(out + [f"{done} of {len(rows)} games done; nothing else is pending" if not out else f"({done} of {len(rows)} games done)"])


# -- the brief -------------------------------------------------------------------------------------------------------------
def brief(root: Path, ids: List[str], command: str) -> str:
    v = R.view(R.load(root))
    kinds = "\n".join(f"- `{k}`: {what}" for k, what in v["kinds"].items())
    games = "\n".join(f"- `{g}`: sheet `{F.paths(root, g)[1]}`; pass one `{W.paths(root, g)['pass1']}`; pass two `{W.paths(root, g)['pass2']}`" for g in ids)
    more = ("\n\nSeveral games: do pass one for ALL of them before running `patterns` for any, so that no game is read with the register in mind."
            if len(ids) > 1 else "")
    return (f"{W.prompt()}\n## This review\n\n{games}\n\n`prompt_sha256`: `{W.prompt_sha256()}`\n\nThe kinds:\n{kinds}\n\nThe commands (run them as written; they are light and read only these files):\n\n"
            f"```bash\n{command} patterns <id>      # after pass one: checks it, then shows the open patterns\n{command} check <id>         # after pass two\n```{more}\n\n"
            f"These files are the owner's private games: write nothing about them anywhere but the two files named above, and send nothing of them to any outside service. "
            f"A working copy or a script of your own goes ONLY under `{root / store.WORK}` (never /tmp or any other temporary folder); delete it when the review is taken.\n")


def patterns_for_pass_two(root: Path, command: str) -> str:
    v = R.view(R.load(root))
    pats = R.open_patterns(v)
    if not pats:
        return "The register holds no open pattern: link each observation to a new_pattern, and `against` stays empty."
    full = R.established(v)
    out = [f"The register's {len(pats)} open patterns. Link each observation to one of them (for or against) or to a new_pattern.\n\n"
           f"A. THE {len(full)} ESTABLISHED PATTERNS. Say for EVERY one of these what this game held: an occasion where it did not happen (against), "
           "one more where it did (for), or none either way (no_occasion)."]
    for k in sorted(full, key=lambda k: (R.STATES.index(pats[k]["state"]), k)):
        p = pats[k]
        out.append(f"{k}  [{p['state']}" + (f": {p['result']['verdict']}" if p["state"] == "tested" and p["result"] else "") + f"]  {p['whose']}'s; {p['kind']}\n  {p['title']}\n"
                   f"  claim: {p['claim']}\n  counts for: {p['for']}\n  counts against: {p['against']}"
                   + "".join(f"\n  condition {c}: {what}" for c, what in p["conditions"].items()))
    rest = sorted(set(pats) - set(full))
    if rest:
        out.append(f"B. NOTICED IN ONE GAME ONLY ({len(rest)}). Link an observation to one of these when it is the same thing (its 'counts for' is given); "
                   "you need not account for them, and may add a for or against entry where you happen to see one.\n"
                   + "\n".join(f"{k}  ({pats[k]['whose']}'s) {pats[k]['title']}\n    counts for: {pats[k]['for']}"
                               + "".join(f"\n    condition {c}: {what}" for c, what in pats[k]["conditions"].items()) for k in rest))
    return "\n\n".join(out)


# -- what the owner is sent ------------------------------------------------------------------------------------------------
def _result(h: Dict[str, Any]) -> str:
    word = {"win": "won", "loss": "lost", "tie": "tied", "forfeit": "you forfeited", "inconclusive": "not counted"}.get(h["result"], h["result"] or "?")
    return word + (f" ({h['early']})" if h["early"] and h["result"] != "forfeit" else "")


def summary(root: Path, ids: List[str], most: int = 6) -> str:
    """One screen for the owner about these games: what happened, what was noticed (by the name of its pattern; no verdicts),
    which established patterns the games added to, at most one question a game. Each game's own file is not this text but the
    one about that game alone (``one_game``)."""
    v = R.view(R.load(root))
    pats = v["patterns"]
    out: List[str] = []
    for gid in ids:
        f = F.read(root, gid)
        if f is None:
            raise R.Refused(f"{gid} has no fact sheet")
        h, c = f["header"], f["counts"]
        luck = f" Luck: {f['luck']['headline']['word']} ({f['luck']['headline']['points']:+d} points, from {f['luck']['headline']['low']:+d} to {f['luck']['headline']['high']:+d})." if f["luck"] else ""
        out.append(f"Game {gid[:8]} ({h['date']}): {_result(h)}, {h['turns']} turns; you chose as the model did on {c['same']} of {c['with_your_choice']} decisions.{luck}")
        rule = [d for d in f["decisions"] if d["by_rule"]]
        if rule:
            out.append(f"  By rule, {len(rule)} choice{'s' if len(rule) > 1 else ''} could not work on the Pokemon that was in (turn{'s' if len(rule) > 1 else ''} {', '.join(str(d['turn']) for d in rule)}); a bet on a switch is not an error.")
        ps = W.paths(root, gid)
        if "merged" in v["games"].get(gid, {}) and ps["pass1"].exists() and ps["pass2"].exists():
            links = {ln["observation"]: ln for ln in store.read_json(ps["pass2"])["links"]}
            link = {k: ln.get("pattern") or ln["new_pattern"]["id"] for k, ln in links.items()}
            obs = [{**o, "turns": links[o["id"]].get("turns") or o["turns"]} for o in store.read_json(ps["pass1"])["observations"] if o["id"] in links]
            obs = sorted(obs, key=lambda o: (-W.CONFIDENCE.index(o["confidence"]), -len(o["turns"])))
            seen = [f"turn{'s' if len(o['turns']) > 1 else ''} {', '.join(map(str, o['turns']))}: {pats[pats[link[o['id']]]['merged_into'] or link[o['id']]]['title']}" for o in obs[:2] if link.get(o["id"]) in pats]
            out += ["  Noticed (nobody knows yet which choice was right): " + "; ".join(seen) + (f"; and {len(obs) - 2} more" if len(obs) > 2 else "")] if seen else []
        q = v["games"].get(gid, {}).get("question")
        if q and not q["answer"]:
            out.append(f"  One question (turn {q['turn']}): {q['asked']}")
    moved = {pid: {s: sum(g in ids for g, _ in p["counted"][s]) for s in R.STANCES} for pid, p in pats.items() if not p["merged_into"]}
    moved = {pid: m for pid, m in moved.items() if m["for"] + m["against"]}
    known = sorted((pid for pid in moved if pid in R.established(v)), key=lambda pid: -sum(moved[pid].values()))
    if known:
        out.append(f"Patterns {'these games' if len(ids) > 1 else 'this game'} added to:")
        for pid in known[:most]:
            p, m = pats[pid], moved[pid]
            out.append(f"  {p['title']} ({p['whose']}'s; {p['state']}): +{m['for']} for, +{m['against']} against; now {p['counts']['for']} for, {p['counts']['against']} against over {len(p['games'])} games"
                       + (f"; the bet came off {p['came_off']['came off']} of {sum(p['came_off'].values())} times" if p["came_off"] else ""))
    rest = len(moved) - len(known[:most])
    out += [f"  and {rest} more, most of them leads noticed in one game only"] if rest else []
    for gid in ids:
        one_game.write(root, gid, v)
    return "\n".join(out)


def weekly(root: Path, days: int = 7, now: Optional[float] = None) -> str:
    """One page: what the register did in the last ``days`` days."""
    log = R.load(root)
    v = R.view(log)
    since = time.strftime("%Y-%m-%dT%H:%M:%S", time.localtime((now or time.time()) - days * 86400))
    new = [e for e in log if e["at"][:19] >= since and e["n"] not in v["retracted"]]
    count = {k: sum(e["ev"] == k for e in new) for k in ("merged", "skipped", "pattern", "attach")}
    out = [f"The last {days} days: {count['merged']} games reviewed, {count['skipped']} skipped; {count['pattern']} new patterns; {count['attach']} things attached for or against."]
    out += [f"New kinds of observation: {', '.join(e['kind'] for e in new if e['ev'] == 'kind')}"] if any(e["ev"] == "kind" for e in new) else []
    states = [e for e in new if e["ev"] == "state"]
    out += ["State changes:"] + [f"  {v['patterns'][e['pattern']]['title']}: -> {e['to']}" + (f" ({e['result']['verdict']}: {e['result']['numbers']})" if e.get("result") else "") + f"; {e['reason']}"
                                 for e in states] if states else []
    pats = {k: p for k, p in v["patterns"].items() if not p["merged_into"]}
    out.append("The register now:")
    for state in R.STATES:
        rows = [p for p in pats.values() if p["state"] == state]
        out += [f"  {state} ({len(rows)}):"] + [f"    {p['title']} ({p['whose']}'s): {p['counts']['for']} for, {p['counts']['against']} against over {len(p['games'])} games"
                                               + (f"; tested {p['result']['verdict']}" if p["result"] else "") for p in sorted(rows, key=lambda p: -p["counts"]["for"])] if rows else []
    waiting = [f"  {pid}: {p['title']}" for pid, p in pats.items() if p["suggest"] or p["state"] == "proposed"]
    out += ["Needs a word (a promotion suggested, or a proposal for training that only the owner can approve):"] + waiting if waiting else []
    kinds: Dict[str, List[str]] = {}
    for st in v["games"].values():
        if (st.get("question") or {}).get("reason"):
            kinds.setdefault(st["question"]["reason"], []).append("?" if st["question"]["win"] is None else F.pct(st["question"]["win"]))
    out += ["The owner's reasons so far, by kind (the win estimate at that turn):"] + [f"  {k}: {len(ws)} ({', '.join(ws)})" for k, ws in sorted(kinds.items())] if kinds else []
    asked = [f"  {g[:8]} turn {st['question']['turn']}: {st['question']['asked']}" for g, st in v["games"].items() if st.get("question") and not st["question"]["answer"]]
    out += ["Questions still open:"] + asked if asked else []
    return "\n".join(out)
