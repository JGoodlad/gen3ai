"""The owner's games into insights: one command a step (``designs/tools/insights_runbook.md`` is the operator's page).

    python -m main.insights pending                 # where every game stands and the command for each next step
    python -m main.insights facts [ID ...]          # fact sheets (default: every game whose sheet is missing or old)
    python -m main.insights brief ID [ID ...]       # the brief for ONE reviewer of these games (the fixed prompt + paths)
    python -m main.insights patterns ID             # the reviewer's: checks pass one, then shows the open patterns
    python -m main.insights check ID [ID ...]       # the checker; exit 1 when a review is refused
    python -m main.insights merge ID [ID ...]       # checked reviews into the register
    python -m main.insights skip ID [ID ...] --why TEXT
    python -m main.insights summary ID [ID ...]     # one screen for the owner;  then:  sent ID [ID ...]
    python -m main.insights summary --write-missing # each reviewed game's own text, where it is missing or out of date
    python -m main.insights answer ID "TEXT" [--reason "KIND"]   # the owner's answer to the game's one question
    python -m main.insights weekly [--days 7]
    python -m main.insights register show [PATTERN] | register add 'JSON' | register apply FILE.json

An ID is a game's 20 hex digits or their first few. Everything is read from and written to the pipeline's folder
(``~/.cache/gen3ai/chrome_addon/insights``, mode 700; ``--root``); nothing is kept in memory between commands.
"""
from __future__ import annotations

import argparse
import json
import os
import sys
from pathlib import Path
from typing import Any, List, Optional

from main.assist import saved_games as G
from main.insights import facts as F
from main.insights import one_game
from main.insights import pipeline as P
from main.insights import register as R
from main.insights import review as W
from main.insights import store

VERBS = ("pending", "facts", "brief", "patterns", "check", "merge", "skip", "summary", "sent", "answer", "weekly", "register")


def _command() -> str:
    """How this checkout's tool is called, for the lines ``pending`` and the brief print."""
    from utils.paths import repo_root
    return (f"cd {repo_root()} && PYTHONPATH=$PWD/src CUDA_VISIBLE_DEVICES=\"\" nice -n 19 taskset -c \"$({sys.executable} -m utils.core_split agent-cpus)\" "
            f"{sys.executable} -m main.insights")


def main(argv: Optional[List[str]] = None) -> int:
    ap = argparse.ArgumentParser(prog="python -m main.insights", description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("verb", choices=VERBS)
    ap.add_argument("args", nargs="*")
    ap.add_argument("--root", type=Path, help="the pipeline's folder (default: beside the owner's saved games)")
    ap.add_argument("--games", type=Path, help="the saved games' folder (default: the owner's)")
    ap.add_argument("--by", default=os.environ.get("GEN3AI_INSIGHTS_BY", "operator"), help="who is doing this, for the register's log")
    ap.add_argument("--why", help="with skip: the reason")
    ap.add_argument("--reason", help="with answer: the kind of reason, in a few words that recur (\"a bet on a switch\", \"took a risk because behind\")")
    ap.add_argument("--days", type=int, default=7)
    ap.add_argument("--reopen", action="store_true", help="with patterns: show the register again although pass one changed (the review is then not blind)")
    ap.add_argument("--write-missing", action="store_true", help="with summary, without an ID: write every reviewed game's own text that is missing or out of date")
    ap.add_argument("--json", action="store_true")
    a = ap.parse_args(argv)
    root, games_dir = store.root(a.root), a.games if a.games is not None else G.games_dir()

    def say(x: Any) -> None:
        print(G.ROOM_ID.sub("(a room)", x if isinstance(x, str) else json.dumps(x, indent=1, ensure_ascii=False)))

    def ids(words: List[str], known: Optional[List[str]] = None) -> List[str]:
        have = known if known is not None else [g["game"] for g in P.owner_games(games_dir)]
        out = []
        for w in words:
            found = [g for g in have if g.startswith(w)]
            if len(found) != 1:
                raise R.Refused(f"{'no' if not found else len(found)} finished public game of the owner's has an id that begins with {w!r}")
            out.append(found[0])
        return out

    try:
        if a.verb == "pending":
            rows = P.status(root, games_dir)
            say({"games": rows} if a.json else P.pending_in_words(rows, R.view(R.load(root)), _command()))
        elif a.verb == "facts":
            made = P.make_facts(root, games_dir, ids(a.args) if a.args else None)
            say("\n".join(f"{f['game']}: {F.paths(root, f['game'])[1]} ({len(f['decisions'])} decisions, {f['counts']['different']} different"
                          + ("" if f["worth_a_review"] else "; nothing to review") + ")" for f in made) or "every fact sheet is up to date")
        elif a.verb == "brief":
            say(P.brief(root, ids(a.args), _command()))
        elif a.verb == "patterns":
            (gid,) = ids(a.args)
            c = W.open_pass_two(root, gid, a.reopen)
            say(P.patterns_for_pass_two(root, _command()) if c["ok"] else W.check_in_words(c))
            return 0 if c["ok"] else 1
        elif a.verb == "check":
            done = [W.check(root, g) for g in ids(a.args)]
            say(done if a.json else "\n".join(map(W.check_in_words, done)))
            return 0 if all(c["ok"] for c in done) else 1
        elif a.verb == "merge":
            for gid in ids(a.args):
                new = R.append(root, W.events_of(root, gid), a.by)
                say(f"{gid}: {sum(e['ev'] == 'attach' for e in new)} attached, {sum(e['ev'] == 'pattern' for e in new)} new patterns" + (", 1 question for the owner" if any(e["ev"] == "question" for e in new) else ""))
            P.make_facts(root, games_dir)
            P.sync_asks(root, games_dir)
        elif a.verb in ("skip", "sent"):
            if a.verb == "skip" and not a.why:
                raise R.Refused("skip needs --why")
            R.append(root, [{"ev": "skipped", "game": g, "why": a.why} if a.verb == "skip" else {"ev": "sent", "game": g} for g in ids(a.args)], a.by)
        elif a.verb == "summary":
            if bool(a.args) == a.write_missing:
                raise R.Refused("summary takes the games, or --write-missing alone")
            say(f"{len(one_game.write_missing(root))} texts written in {root / store.SUMMARIES}" if a.write_missing else P.summary(root, ids(a.args)))
        elif a.verb == "answer":
            (gid,) = ids(a.args[:1])
            if len(a.args) != 2:
                raise R.Refused("answer takes the game and the owner's words, in quotes")
            q = R.view(R.load(root))["games"].get(gid, {}).get("question") or {}
            at = [d for d in (F.read(root, gid) or {}).get("decisions", []) if d["turn"] == q.get("turn") and not d["forced"] and d["win"] is not None]
            R.append(root, [{"ev": "answer", "game": gid, "answer": a.args[1], **({"reason": a.reason, **({"win": at[0]["win"]} if at else {})} if a.reason else {})}], a.by)
            P.make_facts(root, games_dir)
            say(f"{gid}: the answer is on record and on the fact sheet. If it names a bet, say so on the pattern: register add '{{\"ev\": \"attach\", ...}}'")
        elif a.verb == "weekly":
            say(P.weekly(root, a.days))
        elif a.verb == "register":
            sub, rest = (a.args[0], a.args[1:]) if a.args else ("show", [])
            if sub == "show":
                sheets = [f for f in (F.read(root, g["game"]) for g in P.owner_games(games_dir)) if f is not None]
                v = R.view(R.load(root), sheets)
                say(v["patterns"] if a.json else R.in_words(v, rest[0] if rest else None))
            elif sub in ("add", "apply") and len(rest) == 1:
                events = json.loads(rest[0]) if sub == "add" else store.read_json(Path(rest[0]))
                new = R.append(root, events if isinstance(events, list) else [events], a.by)
                say(f"{len(new)} events added (numbers {new[0]['n']} to {new[-1]['n']})" if new else "nothing to add")
            else:
                raise R.Refused("register show [PATTERN] | register add 'JSON' | register apply FILE.json")
    except (R.Refused, ValueError) as exc:
        print(f"refused: {exc}", file=sys.stderr)
        return 2
    return 0


if __name__ == "__main__":
    sys.exit(main())
