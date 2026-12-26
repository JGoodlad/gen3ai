"""The EXPLOSION test's turn walker (E1, E3): numpy and the standard library only.

From protocol lines alone (a public log, or one seat's record), each side's ACTIVE Pokemon at every ``|turn|N`` line,
its HP fraction then, and whether that Pokemon used "the move" (Explosion or Self-Destruct, its own ``|move|`` line,
not called by another move) during turn N. The rule's Amendment 3 defines it.
"""
from __future__ import annotations

import dataclasses
import re
from typing import Dict, Iterable, List, Optional, Tuple

from main.insights.bank import bank_pure as P

BOOM = frozenset({"explosion", "selfdestruct"})
_HP = re.compile(r"^(\d+)(?:/(\d+))?")


def hp_fraction(tok: str) -> Optional[float]:
    """'250/341 par' -> 0.733; '0 fnt' -> 0.0; '100/100' -> 1.0."""
    m = _HP.match(tok.strip())
    if not m:
        return None
    if m.group(2) is None:
        return 0.0 if m.group(1) == "0" else None
    return int(m.group(1)) / max(1, int(m.group(2)))


@dataclasses.dataclass
class TurnRec:
    side: str
    turn: int
    ident: str            # the side's name of the Pokemon (nickname)
    species: str
    hp: Optional[float]
    used: bool = False    # the move came from it in this turn


def walk_turns(lines: Iterable[str]) -> List[TurnRec]:
    """One record per (side, turn) with an active Pokemon at the turn line; ``used`` is filled from that turn's lines."""
    species: Dict[Tuple[str, str], str] = {}
    hp: Dict[Tuple[str, str], Optional[float]] = {}
    active: Dict[str, Optional[str]] = {"p1": None, "p2": None}
    out: List[TurnRec] = []
    cur: Dict[str, TurnRec] = {}
    for t in lines:
        p = t.rstrip("\r\n").split("|")
        tag = p[1] if len(p) > 1 else ""
        if tag == "turn" and len(p) > 2 and p[2].strip().isdigit():
            n = int(p[2])
            cur = {}
            for side in ("p1", "p2"):
                a = active[side]
                if a is not None and (hp.get((side, a)) or 0) > 0:
                    r = TurnRec(side, n, a, species[(side, a)], hp.get((side, a)))
                    out.append(r)
                    cur[side] = r
            continue
        if len(p) < 3 or p[2][:2] not in ("p1", "p2"):
            continue
        side = p[2][:2]
        name = p[2].split(":", 1)[1].strip() if ":" in p[2] else p[2]
        if tag in ("switch", "drag", "replace") and len(p) > 3:
            species[(side, name)] = P.to_id(p[3].split(",")[0])
            active[side] = name
            if len(p) > 4:
                hp[(side, name)] = hp_fraction(p[4])
        elif tag in ("-damage", "-heal", "-sethp") and len(p) > 3:
            f = hp_fraction(p[3])
            if f is not None:
                hp[(side, name)] = f
        elif tag == "faint":
            hp[(side, name)] = 0.0
        elif tag == "move" and len(p) > 3:
            mid = P.to_id(p[3])
            src = [P.to_id(x[len("[from]"):]) for x in p[4:] if x.startswith("[from]")]
            r = cur.get(side)
            if mid in BOOM and r is not None and r.ident == name and all(x in (mid, "lockedmove") for x in src):
                r.used = True
    return out


def hindsight(recs: List[TurnRec]) -> List[bool]:
    """Reading (b): whether each record is a turn of a Pokemon that used the move in this game, up to and including
    its first use."""
    first: Dict[Tuple[str, str], int] = {}
    for r in recs:
        if r.used and (r.side, r.ident) not in first:
            first[(r.side, r.ident)] = r.turn
    return [(r.side, r.ident) in first and r.turn <= first[(r.side, r.ident)] for r in recs]


def hp_band(f: Optional[float]) -> int:
    """0 = above 67 %, 1 = 34-67 %, 2 = below 34 %, -1 unknown (the percentages rounded as Stage A rounds them)."""
    if f is None:
        return -1
    pct = f * 100.0
    if abs(pct - round(pct)) < 1e-3:
        pct = float(round(pct))
    return 0 if pct > 67 else (1 if pct >= 34 else 2)


def turn_band(n: int) -> int:
    return 0 if n <= 5 else (1 if n <= 15 else 2)
