"""WHICH DIE DID IT: one step's luck credited to its chance events (``designs/tools/luck_tracker.md`` §4).

No table of odds is written here. The simulator's re-rolled lines are the alternatives and their shares are the odds.
A line's SHAPE is its protocol lines with the HP numbers taken out (a damage roll moves a number, not a line). Walking
the realised shape in the order the dice were thrown, every position where some re-rolled lines leave it is ONE EVENT:

* its ODDS are the share of the lines still on the realised path that stay on it;
* its CREDIT is the change in the mean win estimate from knowing it went this way.

What is left when the whole shape is known is the numbers: the damage rolls. The credits and that remainder add up to
the step's luck exactly (a telescoping sum), so an event that changed nothing is credited about nothing whatever its
odds. When too few re-rolled lines follow the realised path past an event to carry on (:data:`MIN_MATCH`), the rest
of the step is ONE merged event, flagged.
"""
from __future__ import annotations

import re
from dataclasses import dataclass, field
from typing import Dict, List, Optional, Sequence, Tuple

import numpy as np

#: fewer lines than this on the realised path: stop splitting, merge the rest of the step
MIN_MATCH = 4
END = "<end of the update>"

_HP = re.compile(r"^(\d+)(/\d+)?( [a-z]+)?$")
_DROP = ("|t:|", "|upkeep", "|turn|", "|request|", "|inactive", "|c|", "|j|", "|l|", "|raw|", "|html|", "|debug|")


def shape(lines: Sequence[str]) -> List[str]:
    """The lines with HP numbers folded (a status or ``fnt`` kept), and the lines no die writes dropped."""
    out = []
    for ln in lines:
        if ln in ("|", "") or ln.startswith(_DROP):
            continue
        p = ln.split("|")
        kind = p[1] if len(p) > 1 else ""
        if kind in ("-damage", "-heal", "-sethp", "switch", "drag", "replace"):
            for i in range(3, len(p)):
                m = _HP.match(p[i])
                if m:
                    tail = (m.group(3) or "").strip()
                    p[i] = "fnt" if tail == "fnt" else ("#" + (" " + tail if tail else ""))
        out.append("|".join(p))
    return out


@dataclass
class Event:
    """One chance event of a step (module docstring)."""

    #: the realised line at the point the lines part, and the commonest line the others took there
    line: str
    other: Optional[str]
    odds: float                     # the share that went the realised way
    credit: float                   # win-scale change from knowing it
    n: int                          # lines on the realised path before it
    n_match: int                    # ... and after it
    kind: str = "event"             # event | merged | numbers
    #: the event's position in the realised shape
    pos: int = -1
    #: the credit's sampling error (one standard error, from the spread of the re-rolled lines' values)
    se: float = 0.0
    #: the same credit within each group of lines (a sampled opponent team), where the group has lines on both sides
    by_group: Dict[int, float] = field(default_factory=dict)


def attribute(realised: Sequence[str], value: float, lines: Sequence[Sequence[str]],
              values: Sequence[float], weights: Optional[Sequence[float]] = None,
              groups: Optional[Sequence[int]] = None) -> Tuple[List[Event], float]:
    """``(events, expected)``: the step's events in the order the dice were thrown and the mean estimate over all
    re-rolled lines. ``value`` is the realised line's estimate; ``sum(e.credit) == value - expected``."""
    v = np.asarray(values, dtype=np.float64)
    w = np.ones(len(v)) if weights is None else np.asarray(weights, dtype=np.float64)
    if len(v) == 0:
        raise ValueError("no re-rolled line")
    shapes = [shape(x) + [END] for x in lines]
    real = shape(realised) + [END]
    on = np.ones(len(v), dtype=bool)

    def mean(mask: np.ndarray) -> float:
        return float(np.sum(v[mask] * w[mask]) / np.sum(w[mask]))

    def var_of_mean(mask: np.ndarray) -> float:
        n = int(mask.sum())
        return float(np.var(v[mask], ddof=1)) / n if n > 1 else 0.0

    grp = None if groups is None else np.asarray(groups)

    def per_group(stay_: np.ndarray, on_: np.ndarray) -> Dict[int, float]:
        if grp is None:
            return {}
        out_: Dict[int, float] = {}
        for g in np.unique(grp):
            a_, b_ = stay_ & (grp == g), on_ & (grp == g)
            if a_.any() and b_.any():
                out_[int(g)] = float(v[a_].mean() - v[b_].mean())
        return out_

    expected = mean(on)
    cur = expected
    events: List[Event] = []
    for i, ln in enumerate(real):
        stay = on.copy()
        for b in np.flatnonzero(on):
            if len(shapes[b]) <= i or shapes[b][i] != ln:
                stay[b] = False
        if stay.sum() == on.sum():
            continue
        left = [shapes[b][i] if len(shapes[b]) > i else END for b in np.flatnonzero(on & ~stay)]
        other = max(dict.fromkeys(left), key=left.count)        # a tie: the first line's (a set's order is the process's)
        n, n_match = int(on.sum()), int(stay.sum())
        odds = float(np.sum(w[stay]) / np.sum(w[on]))
        if n_match < MIN_MATCH:
            events.append(Event(line=ln, other=other, odds=odds, credit=value - cur, n=n, n_match=n_match,
                                kind="merged", pos=i, se=float(np.sqrt(var_of_mean(on)))))
            return events, expected
        nxt = mean(stay)
        events.append(Event(line=ln, other=other, odds=odds, credit=nxt - cur, n=n, n_match=n_match, pos=i,
                            se=float(np.sqrt(var_of_mean(stay) + var_of_mean(on))), by_group=per_group(stay, on)))
        cur, on = nxt, stay
    events.append(Event(line="", other=None, odds=1.0, credit=value - cur, n=int(on.sum()), n_match=int(on.sum()),
                        kind="numbers", se=float(np.sqrt(var_of_mean(on)))))
    return events, expected


# ------------------------------------------------------------------------------------------------ the words
def _who(tok: str) -> str:
    return tok.split(": ", 1)[1] if ": " in tok else tok


def _side(tok: str) -> str:
    return tok[:2]


def name_event(e: Event, context: Sequence[str], side: str) -> str:
    """A plain name for an event: what happened, and what mostly happened otherwise. ``context`` is the realised
    step's shape through the event's own line (the move a crit or a miss belongs to)."""
    if e.kind == "numbers":
        return "the damage rolls"
    p = e.line.split("|")
    o = (e.other or "").split("|")
    kind = p[1] if len(p) > 1 else ""
    okind = o[1] if len(o) > 1 else ""
    def whose(tok: str) -> str:
        return ("your " if _side(tok) == side else "their ") + _who(tok)

    last_move = next((c.split("|") for c in reversed(context) if c.startswith("|move|")), None)
    mv = f"{whose(last_move[2])}'s {last_move[3]}" if last_move else "the move"

    if e.line == END:
        text = "the update ended here (otherwise: " + _plain(e.other) + ")"
    elif kind == "-crit":
        text = f"{mv} was a critical hit on {whose(p[2])}"
    elif kind == "-miss" or (kind == "move" and "[miss]" in e.line):
        text = f"{whose(p[2])}'s {p[3] if kind == 'move' else 'move'} missed"
    elif okind == "-crit":
        text = f"{mv} was not a critical hit"
    elif okind == "-miss" or (okind == "move" and "[miss]" in (e.other or "")):
        text = f"{mv} hit (it can miss)"
    elif kind == "cant" and len(p) > 3:
        why = {"par": "was fully paralysed", "slp": "stayed asleep", "frz": "stayed frozen", "flinch": "flinched",
               "Attract": "was immobilised by love"}.get(p[3], f"could not move ({p[3]})")
        text = f"{whose(p[2])} {why}"
    elif okind == "cant" and len(o) > 3:
        why = {"par": "was not fully paralysed", "slp": "woke up", "frz": "thawed", "flinch": "did not flinch",
               "Attract": "was not immobilised by love"}.get(o[3], f"could move (not {o[3]})")
        text = f"{whose(o[2])} {why}"
    elif kind == "-curestatus" and len(p) > 3:
        text = f"{whose(p[2])} " + {"slp": "woke up", "frz": "thawed"}.get(p[3], f"was cured of {p[3]}")
    elif kind == "-status" and len(p) > 3:
        text = f"{whose(p[2])} was " + {"par": "paralysed", "brn": "burned", "frz": "frozen", "psn": "poisoned",
                                        "tox": "badly poisoned", "slp": "put to sleep"}.get(p[3], p[3])
    elif okind == "-status" and len(o) > 3:
        text = f"{whose(o[2])} was not " + {"par": "paralysed", "brn": "burned", "frz": "frozen", "psn": "poisoned",
                                            "tox": "badly poisoned", "slp": "put to sleep"}.get(o[3], o[3])
    elif kind == "-start" and len(p) > 3 and p[3] == "confusion":
        text = f"{whose(p[2])} became confused"
    elif kind == "-activate" and len(p) > 3 and p[3] == "confusion":
        text = f"{whose(p[2])} stayed confused"
    elif kind == "-end" and len(p) > 3 and p[3] == "confusion":
        text = f"{whose(p[2])} snapped out of confusion"
    elif kind in ("-unboost", "-boost") and len(p) > 4:
        text = f"{whose(p[2])}'s {p[3]} " + ("fell" if kind == "-unboost" else "rose")
    elif okind in ("-unboost", "-boost") and len(o) > 4:
        text = f"{whose(o[2])}'s {o[3]} did not " + ("fall" if okind == "-unboost" else "rise")
    elif kind == "-damage" and okind == "-damage" and len(p) > 3 and len(o) > 3 and (p[3] == "fnt") != (o[3] == "fnt"):
        text = (f"{whose(p[2])} was knocked out by {mv} (the damage roll was enough)" if p[3] == "fnt"
                else f"{whose(p[2])} survived {mv} (the damage roll was not enough)")
    elif kind == "faint":
        text = f"{whose(p[2])} fainted (the damage was enough)"
    elif okind == "faint":
        text = f"{whose(o[2])} survived (the damage was not enough)"
    elif kind == "move" and okind == "move" and _side(p[2]) != _side(o[2]):
        text = f"{whose(p[2])} moved before {whose(o[2])} (a Speed tie or Quick Claw)"
    elif kind == "drag" and okind == "drag":
        text = f"{whose(p[2])} was dragged in (it could have been {_who(o[2])})"
    elif kind == "move" and okind == "move" and p[2] == o[2] and len(p) > 3 and len(o) > 3 and p[3] == o[3] \
            and ("[still]" in e.line) != ("[still]" in (e.other or "")):
        text = (f"{whose(p[2])}'s {p[3]} failed (a repeated one can)" if "[still]" in e.line
                else f"{whose(p[2])}'s {p[3]} worked (a repeated one can fail)")
    elif kind == "-hitcount" and len(p) > 3:
        text = f"{mv} hit {p[3]} times"
    elif kind == "move" and len(p) > 3:
        text = f"{whose(p[2])} used {p[3]} (otherwise: {_plain(e.other)})"
    else:
        text = f"{_plain(e.line)} (otherwise: {_plain(e.other)})"
    return text + (" and what followed in the same update" if e.kind == "merged" else "")


def _plain(line: Optional[str]) -> str:
    if not line:
        return "nothing"
    if line == END:
        return "the update ended"
    p = [x for x in line.split("|") if x]
    return " ".join(p)
