"""THE SECOND OPINION: a material score read off the viewer's own lines, with no network in it
(``designs/tools/luck_tracker.md`` §5).

``(our Pokemon standing - theirs) + (our team's health - theirs)``: ``main.prober.falsifier.material_margin``'s score,
computed from what the viewer was shipped (its own HP exact, the opponent's as shown; a Pokemon never seen is at full
health). The same re-rolled lines scored with it give a luck figure in Pokemon, which shares no error with the win
estimate: where the two agree on sign and on the step that mattered most, the estimate's own errors are not what the
answer rests on.
"""
from __future__ import annotations

from typing import Dict, Iterable, Optional, Sequence, Tuple

Board = Dict[str, float]            # "p1: Nick" -> health fraction (0.0 fainted)


def _frac(hp: str) -> Optional[float]:
    head = hp.split(" ")[0]
    if hp.endswith("fnt") or head == "0":
        return 0.0
    if "/" not in head:
        return None
    a, b = head.split("/", 1)
    try:
        return float(a) / max(1.0, float(b))
    except ValueError:
        return None


def advance(board: Board, lines: Iterable[str]) -> Board:
    """``board`` after ``lines`` (a new dict)."""
    out = dict(board)
    for ln in lines:
        p = ln.split("|")
        if len(p) < 3:
            continue
        kind = p[1]
        if kind in ("switch", "drag", "replace") and len(p) > 4:
            who, hp = p[2], p[4]
        elif kind in ("-damage", "-heal", "-sethp") and len(p) > 3:
            who, hp = p[2], p[3]
        elif kind == "faint":
            who, hp = p[2], "0 fnt"
        else:
            continue
        side, _, nick = who.partition(": ")
        f = _frac(hp)
        if f is not None and nick:
            out[f"{side[:2]}: {nick}"] = f
    return out


def sizes(lines: Iterable[str]) -> Tuple[int, int]:
    n = {"p1": 6, "p2": 6}
    for ln in lines:
        p = ln.split("|")
        if len(p) >= 4 and p[1] == "teamsize" and p[2] in n:
            n[p[2]] = int(p[3])
    return n["p1"], n["p2"]


def margin(board: Board, size: Sequence[int], side: str) -> float:
    """The material margin from ``side``'s seat (module docstring)."""
    alive, health = {}, {}
    for i, s in enumerate(("p1", "p2")):
        seen = [v for k, v in board.items() if k.startswith(s + ": ")]
        unseen = max(0, size[i] - len(seen))
        alive[s] = unseen + sum(1 for v in seen if v > 0.0)
        health[s] = (unseen + sum(seen)) / max(1, size[i])
    me, opp = (side, "p2" if side == "p1" else "p1")
    return float(alive[me] - alive[opp]) + float(health[me] - health[opp])
