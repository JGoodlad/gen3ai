"""``expect``'s arithmetic with a stand-in re-roller (no simulator): which of the opponent's ranks an expectation
takes, how a difference of two actions is paired, and that a turn's four parts add up to its change exactly."""
from __future__ import annotations

from dataclasses import dataclass
from typing import Dict, List, Optional

import numpy as np
import pytest

from main.luck import expect as X
from main.luck.game import GameError


@dataclass
class _Branch:
    value: float


class _State:
    """A state named by a number; the opponent's choice ``tok`` is offered only where ``offers`` holds it."""

    def __init__(self, n: int, offers: Optional[List[str]] = None, their: Optional[str] = None):
        self.n, self.offers, self.their = n, offers or [], their

    def opened(self) -> "_State":
        return _State(self.n, self.offers)

    def with_opponent(self, token: str, opp: str) -> "_State":
        if token not in self.offers:
            raise ValueError(f"state {self.n} does not offer {token}")
        return _State(self.n, self.offers, their=token)


class _Reroller:
    """value = table[(state, action, rank or the fed token)], the same at every seed; every call is recorded."""

    def __init__(self, odds: Dict[int, List[float]], table: Dict[tuple, float]):
        self.odds, self.table, self.calls = odds, table, []

    def opponent_odds(self, st: _State, side: str) -> List[float]:
        return self.odds[st.n]

    def reroll(self, states, side, action, seeds, root_rank=None):
        st = states[0]
        key = st.their if st.their is not None else (root_rank or [None])[0]
        self.calls.append((st.n, action, key, tuple(seeds[0])))
        return [_Branch(self.table[(st.n, action, key)]) for _s in seeds[0]]


def test_an_expectation_takes_the_ranks_that_carry_the_mass_and_renormalises_them():
    rr = _Reroller({0: [0.6, 0.25, 0.1, 0.05]},
                   {(0, "a", 0): 1.0, (0, "a", 1): 0.0, (0, "a", 2): 0.5, (0, "a", 3): 0.9})
    e = X.expected(rr, [_State(0)], "p1", "a", ["s1", "s2"], mass=0.9)
    assert [c[2] for c in rr.calls] == [0, 1, 2], "0.6 + 0.25 is short of 0.9: the third rank is taken, the fourth not"
    assert e.value == pytest.approx((0.6 * 1.0 + 0.25 * 0.0 + 0.1 * 0.5) / 0.95)
    assert sum(p for p, _v in e.cells[0]) == pytest.approx(1.0) and e.lines == 6
    rr.calls.clear()
    X.expected(rr, [_State(0)], "p1", "a", ["s1"], mass=0.9, max_ranks=2)
    assert [c[2] for c in rr.calls] == [0, 1], "never more ranks than max_ranks"


def test_a_state_whose_opponent_has_no_choice_is_re_rolled_as_it_is():
    rr = _Reroller({0: []}, {(0, "a", None): 0.7})
    e = X.expected(rr, [_State(0)], "p1", "a", ["s1"])
    assert e.value == pytest.approx(0.7) and rr.calls[0][2] is None
    with pytest.raises(GameError, match="no state"):
        X.expected(rr, [], "p1", "a", ["s1"])


def test_a_difference_is_paired_by_state_so_what_the_states_share_cancels():
    # the two actions differ by 0.1 in EVERY state, while the states themselves disagree by 0.6
    table = {(n, act, 0): base + (0.1 if act == "a" else 0.0) for n, base in enumerate((0.2, 0.5, 0.8)) for act in "ab"}
    rr = _Reroller({n: [1.0] for n in range(3)}, table)
    states = [_State(n) for n in range(3)]
    a, b = (X.expected(rr, states, "p1", act, ["s1", "s2"]) for act in "ab")
    d = X.difference(a, b)
    assert d["value"] == pytest.approx(0.1) and d["se"] == pytest.approx(0.0, abs=1e-12) and d["states"] == 3
    assert a.se() == pytest.approx(np.std([0.3, 0.6, 0.9], ddof=1) / np.sqrt(3)), "either number alone is noisy"
    assert X.difference(X.expected(rr, states[:1], "p1", "a", ["s1"]),
                        X.expected(rr, states[:1], "p1", "b", ["s1"]))["se"] == 0.0, "one state: no spread to state"


def test_given_their_choice_keeps_only_the_states_that_offer_it():
    rr = _Reroller({}, {(0, "a", "move surf"): 0.2, (2, "a", "move surf"): 0.4})
    states = [_State(0, ["move surf"]), _State(1, ["move recover"]), _State(2, ["move surf"])]
    g = X.given(rr, states, "p1", "a", "move surf", ["s1"])
    assert g is not None and g.by_state == [0.2, 0.4] and g.value == pytest.approx(0.3)
    assert X.given(rr, states, "p1", "a", "move icebeam", ["s1"]) is None, "a move no sampled set holds"


def _exp(*by_state: float) -> X.Expected:
    return X.Expected(value=float(np.mean(by_state)), by_state=list(by_state), cells=[], lines=0)


def test_the_four_parts_add_up_to_the_turns_change_exactly():
    now, nxt = 0.62, 0.71
    d = X.decompose(now, nxt, _exp(0.60, 0.70), _exp(0.55, 0.61), _exp(0.66))
    assert d["drift"] + d["choice"] + d["theirs"] + d["dice"] == pytest.approx(nxt - now, abs=1e-12)
    assert d["drift"] == pytest.approx(0.65 - 0.62) and d["choice"] == pytest.approx(0.58 - 0.65)
    assert d["theirs"] == pytest.approx(0.66 - 0.58) and d["dice"] == pytest.approx(0.71 - 0.66)
    assert d["choice_se"] == pytest.approx(np.std([-0.05, -0.09], ddof=1) / np.sqrt(2))
    # their choice never seen, or no state offers it: the last two are one part, and the sum still closes
    d = X.decompose(now, nxt, _exp(0.60, 0.70), _exp(0.55, 0.61), None)
    assert "theirs" not in d and "dice" not in d and d["expected_given"] is None
    assert d["drift"] + d["choice"] + d["theirs_and_dice"] == pytest.approx(nxt - now, abs=1e-12)
    # the pick was played: the choice is worth exactly nothing
    same = _exp(0.60, 0.70)
    assert X.decompose(now, nxt, same, same, None)["choice"] == 0.0
