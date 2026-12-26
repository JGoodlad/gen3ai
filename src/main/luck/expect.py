"""THE EXPECTED NEXT ESTIMATE of a choice, and the four parts a turn's change splits into
(``designs/tools/luck_tracker.md`` §12). It is the shared re-roll (``engine.Reroller``) asked a different question
from the luck tracker's: not "what did the dice do, the choices fixed", but "what was this choice worth BEFORE the
opponent's choice and the dice were known".

``E(a)``: the viewer's next win estimate after its action ``a``, averaged over

* full states that agree with what was visible AT THAT TURN (not the end of the game: the player chose without it),
* the opponent's choice, by the network's own odds for it from the opponent's seat in each state (the ranks that
  carry ``mass`` of the odds, at most ``max_ranks``, renormalised),
* the dice (the caller's seeds: the SAME for every action, so a difference of two actions is paired and far less
  noisy than either number).

A turn's change in the estimate then splits EXACTLY (:func:`decompose`), ``a`` the action played, ``a*`` the pick:

    next - now  =  [E(a*) - now]                the estimate's own drift (zero for a self-consistent estimate)
                 + [E(a) - E(a*)]               what the choice cost or gained
                 + [E(a | their choice) - E(a)] their actual choice against the network's odds for it
                 + [next - E(a | their choice)] the dice (the luck figure, on that turn's states)

This states the network's numbers. It is not a verdict: the judge is the same estimate that made the pick.
"""
from __future__ import annotations

from dataclasses import dataclass
from typing import Any, Dict, List, Optional, Sequence, Tuple, Union

import numpy as np

from main.luck.engine import Reroller, State
from main.luck.game import GameError


@dataclass
class Expected:
    """``E(a)`` over states, the opponent's odds and dice, with what its noise is made of."""

    value: float
    #: per state: its own E (the opponent's odds and dice averaged)
    by_state: List[float]
    #: per state, per opponent rank: ``(odds, values per seed)``
    cells: List[List[Tuple[float, np.ndarray]]]
    lines: int

    def se(self) -> float:
        """One standard error of ``value``: the spread across states, and the dice within each."""
        n = len(self.by_state)
        between = float(np.var(self.by_state, ddof=1)) / n if n > 1 else 0.0
        return float(np.sqrt(between))


def expected(rr: Reroller, states: Sequence[State], side: str, action: Union[int, str],
             seeds: Sequence[Optional[str]], mass: float = 0.9, max_ranks: int = 4) -> Expected:
    """``E(action)`` (module docstring). Each state must leave the opponent's choice for the update OPEN
    (``State.opened()``); a state whose opponent has no choice in the update is re-rolled as it is."""
    by_state: List[float] = []
    cells: List[List[Tuple[float, np.ndarray]]] = []
    lines = 0
    for st in states:
        st = st.opened()
        odds = rr.opponent_odds(st, side)
        ranks: List[Tuple[Optional[int], float]] = []
        acc = 0.0
        for r, p in enumerate(odds[:max_ranks]):
            ranks.append((r, p))
            acc += p
            if acc >= mass:
                break
        if not ranks:
            ranks = [(None, 1.0)]
        row: List[Tuple[float, np.ndarray]] = []
        for r, p in ranks:
            br = rr.reroll([st], side, action, [list(seeds)], root_rank=[r])
            row.append((p, np.array([b.value for b in br])))
            lines += len(br)
        tot = sum(p for p, _v in row)
        by_state.append(float(sum(p * v.mean() for p, v in row) / tot))
        cells.append([(p / tot, v) for p, v in row])
    if not by_state:
        raise GameError("no state to take an expectation over")
    return Expected(value=float(np.mean(by_state)), by_state=by_state, cells=cells, lines=lines)


def difference(a: Expected, b: Expected) -> Dict[str, float]:
    """``E(a) - E(b)`` on the same states, odds and seeds, with its standard error from the PAIRED per-state
    differences (the states' own disagreement is the noise that matters; the dice mostly cancel)."""
    d = np.array(a.by_state) - np.array(b.by_state)
    n = len(d)
    return {"value": float(d.mean()), "se": float(d.std(ddof=1) / np.sqrt(n)) if n > 1 else 0.0, "states": n}


def given(rr: Reroller, states: Sequence[State], side: str, action: Union[int, str], their_token: str,
          seeds: Sequence[Optional[str]]) -> Optional[Expected]:
    """``E(action | the opponent's actual choice)``: the states that offer that choice, re-rolled with it fed. None
    when no state offers it (a move no sampled set holds)."""
    opp = "p2" if side == "p1" else "p1"
    by_state: List[float] = []
    cells: List[List[Tuple[float, np.ndarray]]] = []
    lines = 0
    for st in states:
        try:
            br = rr.reroll([st.opened().with_opponent(their_token, opp)], side, action, [list(seeds)])
        except Exception:                            # this state's opponent cannot make that choice
            continue
        v = np.array([b.value for b in br])
        by_state.append(float(v.mean()))
        cells.append([(1.0, v)])
        lines += len(br)
    if not by_state:
        return None
    return Expected(value=float(np.mean(by_state)), by_state=by_state, cells=cells, lines=lines)


def decompose(now: float, nxt: float, e_pick: Expected, e_played: Expected,
              e_given: Optional[Expected]) -> Dict[str, Any]:
    """The four parts of ``nxt - now`` (module docstring); they add up exactly. Without ``e_given`` (the opponent's
    choice was never seen, or no state offers it) the last two are one part."""
    out: Dict[str, Any] = {"now": now, "next": nxt, "expected_pick": e_pick.value, "expected_played": e_played.value,
                           "drift": e_pick.value - now, "choice": e_played.value - e_pick.value,
                           "choice_se": difference(e_played, e_pick)["se"]}
    if e_given is not None:
        out.update(expected_given=e_given.value, theirs=e_given.value - e_played.value, dice=nxt - e_given.value)
    else:
        out.update(expected_given=None, theirs_and_dice=nxt - e_played.value)
    return out
