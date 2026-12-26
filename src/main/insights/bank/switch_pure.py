"""The SWITCH test's pure parts: numpy and the standard library only.

* :func:`walk_choices`: from public protocol lines alone, what each side DID in every turn (switched, attacked with
  which move, could not act, fainted first...), its state at the turn line (active Pokemon, HP, Pokemon left, whether
  it was trapped) and how the turn went. The rule's Amendment 1, items 3, 4 and 7, defines every case.
* :func:`matched`: people against the control, averaged over strata with people's weights, games of both sides
  resampled independently; :func:`contrast`: two choices of ONE source compared within strata.
* :func:`share_band`, :func:`verdict_switch`: the bands and the class rule.
"""
from __future__ import annotations

import collections
import dataclasses
import re
from typing import Any, Callable, Dict, Iterable, List, Mapping, Optional, Sequence, Tuple

import numpy as np

from main.insights.bank import bank_pure as P
from main.insights.bank import boom_pure as B

SIDES = ("p1", "p2")
#: Species whose only gen 3 ability is Levitate (Arena Trap does not hold them).
LEVITATE = frozenset("""gastly haunter gengar koffing weezing misdreavus unown vibrava flygon lunatone solrock baltoy
 claydol duskull chimecho latias latios""".split())
ARENA_TRAP = frozenset({"dugtrio", "diglett", "trapinch"})
MAGNET_PULL = frozenset({"magneton", "magnemite"})
SHADOW_TAG = frozenset({"wobbuffet", "wynaut"})
PARTIAL = frozenset({"wrap", "bind", "clamp", "firespin", "whirlpool", "sandtomb"})
#: ``kind`` of a turn record.
SWITCH, MOVE, CANT, FAINT, DRAG, CUT, UNSEEN = "switch", "move", "cant", "faint", "drag", "cut", "unseen"
#: A stratum with fewer control rows is left out of both sides.
MIN_CONTROL = 10


def _name(tok: str) -> str:
    return tok.split(":", 1)[1].strip() if ":" in tok else tok


def _effect(tok: str) -> str:
    """'[from] move: Sleep Talk' / '[from]lockedmove' / 'move: Pursuit' -> the effect's id."""
    t = re.sub(r"^\[from\]\s*", "", tok.strip())
    return P.to_id(t.split(":", 1)[1] if t.startswith("move:") else t)


@dataclasses.dataclass
class Choice:
    side: str
    turn: int
    species: str
    hp: Optional[float]
    left: int                       # its side's Pokemon not fainted, at the turn line
    foe_left: int
    foe_species: str
    held: bool                      # Mean Look / Spider Web / Block or a partial trap since both were sent in
    material: float                 # own team's HP - the foe's, in Pokemon (unseen Pokemon count 1.0)
    kind: str = UNSEEN
    move: str = ""                  # the move's id when kind is MOVE (or named by |cant|)
    why: str = ""                   # the reason of a |cant|
    no_choice: bool = False         # a locked move or a recharge turn
    fainted: bool = False           # the Pokemon that was in fainted in this turn
    material_1: Optional[float] = None     # the same number at the next turn line (or the end)
    material_3: Optional[float] = None     # after three turns (or at the end)


@dataclasses.dataclass
class GameChoices:
    turns: Dict[Tuple[str, int], Choice]
    result: Dict[str, Optional[float]]     # side -> 1 won, 0.5 tie, 0 lost, None no result line


def trapped_by_species(species: str, foe: str, types: Callable[[str], Sequence[str]]) -> bool:
    """Whether the foe's active keeps this Pokemon in by its ability (Arena Trap assumed on its carriers)."""
    t = {str(x).upper() for x in types(species)}
    if foe in ARENA_TRAP:
        return "FLYING" not in t and species not in LEVITATE
    if foe in MAGNET_PULL:
        return "STEEL" in t
    return foe in SHADOW_TAG


def walk_choices(lines: Iterable[str]) -> GameChoices:
    species: Dict[Tuple[str, str], str] = {}
    hp: Dict[Tuple[str, str], float] = {}
    size = {"p1": 6, "p2": 6}
    names: Dict[str, str] = {}
    active: Dict[str, Optional[str]] = {"p1": None, "p2": None}
    held = {"p1": False, "p2": False}
    out: Dict[Tuple[str, int], Choice] = {}
    cur: Dict[str, Tuple[str, Choice]] = {}       # side -> (the ident that was in, its record)
    result: Dict[str, Optional[float]] = {"p1": None, "p2": None}
    marks: List[Tuple[int, float]] = []            # (turn, p1's material at its line), and the end's
    turn = 0
    fainted_this_turn = set()

    def total(side: str) -> float:
        seen = [v for (s, _n), v in hp.items() if s == side]
        return sum(seen) + max(0, size[side] - len(seen))

    def left(side: str) -> int:
        return size[side] - sum(1 for (s, _n), v in hp.items() if s == side and v <= 0)

    def close(went_on: bool) -> None:
        """The turn is over: a side with no event was cut off when the turn went on or the foe fainted in it."""
        for side, (_ident, r) in cur.items():
            foe = "p2" if side == "p1" else "p1"
            if r.kind == UNSEEN and (went_on or foe in fainted_this_turn):
                r.kind = CUT
        cur.clear()
        fainted_this_turn.clear()

    for t in lines:
        p = t.rstrip("\r\n").split("|")
        tag = p[1] if len(p) > 1 else ""
        if tag == "player" and len(p) > 3 and p[2] in SIDES and p[3]:
            names.setdefault(p[2], p[3])
        elif tag == "teamsize" and len(p) > 3 and p[2] in SIDES and p[3].strip().isdigit():
            size[p[2]] = int(p[3])
        elif tag == "turn" and len(p) > 2 and p[2].strip().isdigit():
            close(True)
            turn = int(p[2])
            marks.append((turn, total("p1") - total("p2")))
            for side in SIDES:
                foe = "p2" if side == "p1" else "p1"
                a, b = active[side], active[foe]
                if a is None or b is None or hp.get((side, a), 0) <= 0:
                    continue
                r = Choice(side, turn, species[(side, a)], hp.get((side, a)), left(side), left(foe), species[(foe, b)],
                           held[side], total(side) - total(foe))
                out[(side, turn)] = r
                cur[side] = (a, r)
        elif tag in ("win", "tie"):
            close(False)
            if tag == "tie":
                result = {"p1": 0.5, "p2": 0.5}
            else:
                w = [s for s in SIDES if names.get(s) == p[2]]
                if len(w) == 1:
                    result = {s: float(s == w[0]) for s in SIDES}
            marks.append((turn + 1, total("p1") - total("p2")))
        if len(p) < 3 or p[2][:2] not in SIDES or tag in ("player", "teamsize"):
            continue
        side, ident = p[2][:2], _name(p[2])
        rec = cur.get(side)
        r = rec[1] if rec else None
        first = r is not None and r.kind == UNSEEN
        if tag in ("switch", "drag"):
            if first:
                r.kind = SWITCH if tag == "switch" else DRAG           # type: ignore[union-attr]
            species[(side, ident)] = P.to_id(p[3].split(",")[0])
            active[side] = ident
            held["p1"] = held["p2"] = False
            f = B.hp_fraction(p[4]) if len(p) > 4 else None
            if f is not None:
                hp[(side, ident)] = f
        elif tag in ("-damage", "-heal", "-sethp") and len(p) > 3:
            f = B.hp_fraction(p[3])
            if f is not None:
                hp[(side, ident)] = f
        elif tag == "faint":
            hp[(side, ident)] = 0.0
            fainted_this_turn.add(side)
            if first:
                r.kind = FAINT                                         # type: ignore[union-attr]
            if rec and rec[0] == ident:
                rec[1].fainted = True
        elif tag == "-activate" and len(p) > 3:
            e = _effect(p[3])
            if e == "pursuit" and first:
                r.kind = SWITCH                                        # type: ignore[union-attr]
            elif e == "trapped" or e in PARTIAL:
                held[side] = True
        elif tag == "-end" and len(p) > 3 and _effect(p[3]) in PARTIAL:
            held[side] = False
        elif tag == "cant" and len(p) > 3 and first:
            r.kind, r.why = CANT, _effect(p[3])                        # type: ignore[union-attr]
            r.move = _effect(p[4]) if len(p) > 4 and p[4].strip() else ""    # type: ignore[union-attr]
            r.no_choice = r.why == "recharge"                          # type: ignore[union-attr]
        elif tag == "move" and len(p) > 3 and r is not None and rec[0] == ident:   # type: ignore[index]
            mid = P.to_id(p[3])
            src = [_effect(x) for x in p[4:] if x.startswith("[from]")]
            asleep_move = r.kind == CANT and r.why == "slp" and mid in ("sleeptalk", "snore")
            if (first or asleep_move) and all(x in (mid, "lockedmove") for x in src):
                r.kind, r.move, r.why = MOVE, mid, ""
                r.no_choice = "lockedmove" in src
    at = dict(marks)                                  # turn (or last turn + 1 at the end) -> p1's material
    last = max(at) if at else 0
    for (side, n), r in out.items():
        sg = 1.0 if side == "p1" else -1.0
        if n + 1 in at:
            r.material_1 = sg * at[n + 1]
        if n + 1 in at:
            r.material_3 = sg * at[min(n + 3, last)] if min(n + 3, last) in at else None
    return GameChoices(out, result)


def did(r: Choice, damaging: Callable[[str], bool]) -> str:
    """The six things a side can have done, for the tables."""
    if r.kind == MOVE:
        return "attacked" if damaging(r.move) else "other_move"
    return {SWITCH: "switched", CANT: "could_not_act", FAINT: "fainted_first", DRAG: "dragged_first",
            CUT: "cut_off", UNSEEN: "unseen"}[r.kind]


# ------------------------------------------------------------------------------------------------ bands and strata
def left_band(n: np.ndarray) -> np.ndarray:
    """The Pokemon left on the side with fewer: 0 = 6-5, 1 = 4-3, 2 = 2-1."""
    n = np.asarray(n)
    return np.where(n >= 5, 0, np.where(n >= 3, 1, 2))


def share_band(x: np.ndarray, cuts: Sequence[float], eps: float = 1e-5) -> np.ndarray:
    """The index of the last cut at or below each share, -1 below the first, -2 within ``eps`` of a cut (left out)."""
    x = np.asarray(x, dtype=np.float64)
    c = np.asarray(cuts, dtype=np.float64)
    b = np.searchsorted(c, x, side="right") - 1
    return np.where((np.abs(x[:, None] - c[None]) <= eps).any(1), -2, b)


# ------------------------------------------------------------------------------------------------ the matched rate
def _cells(y: np.ndarray, stratum: np.ndarray, group: np.ndarray, n_s: int) -> np.ndarray:
    """[G, S, 2] sums of (y, 1) per group and stratum."""
    _u, g = np.unique(group, return_inverse=True)
    out = np.zeros((int(g.max()) + 1 if len(g) else 0, n_s, 2))
    np.add.at(out, (g, stratum, 0), y)
    np.add.at(out, (g, stratum, 1), 1.0)
    return out


def _resample(cells: np.ndarray, reps: int, rng: np.random.Generator) -> np.ndarray:
    """[reps, S, K] column sums over groups drawn with replacement."""
    g = len(cells)
    flat = cells.reshape(g, -1)
    out = np.zeros((reps, flat.shape[1]))
    for a in range(0, reps, 250):
        w = rng.multinomial(g, np.full(g, 1.0 / g), size=min(250, reps - a)).astype(np.float64)
        out[a: a + len(w)] = w @ flat
    return out.reshape(reps, *cells.shape[1:])


def _wmean(rate: np.ndarray, w: np.ndarray) -> np.ndarray:
    ok = np.isfinite(rate) & (w > 0)
    with np.errstate(divide="ignore", invalid="ignore"):              # a resample may hold no row of any stratum
        return np.where(ok, rate * w, 0.0).sum(-1) / np.where(ok, w, 0.0).sum(-1)


def matched(y_a: np.ndarray, s_a: np.ndarray, g_a: np.ndarray, y_c: np.ndarray, s_c: np.ndarray, g_c: np.ndarray,
            reps: int = 2000, seed: int = 20261225, min_control: int = MIN_CONTROL) -> Optional[Dict[str, Any]]:
    """People (a) against the control (c): each one's rate within a stratum, averaged with PEOPLE's stratum counts over
    the strata with at least ``min_control`` control rows. ``{"P", "C", "D"}`` = (value, lo, hi), ``D`` = P - C."""
    if not len(y_a) or not len(y_c):
        return None
    strata = np.unique(np.concatenate([s_a, s_c]))
    ia, ic = np.searchsorted(strata, s_a), np.searchsorted(strata, s_c)
    keep = np.bincount(ic, minlength=len(strata)) >= min_control
    ka, kc = keep[ia], keep[ic]
    if not ka.any():
        return None
    A = _cells(np.asarray(y_a, float)[ka], ia[ka], np.asarray(g_a)[ka], len(strata))
    C = _cells(np.asarray(y_c, float)[kc], ic[kc], np.asarray(g_c)[kc], len(strata))

    def stat(a: np.ndarray, c: np.ndarray) -> Tuple[np.ndarray, np.ndarray]:
        with np.errstate(divide="ignore", invalid="ignore"):
            ra, rc = a[..., 0] / a[..., 1], c[..., 0] / c[..., 1]
            w = np.where(np.isfinite(rc), a[..., 1], 0.0)          # the same strata for both rates
            return _wmean(ra, w), _wmean(rc, w)

    p0, c0 = stat(A.sum(0), C.sum(0))
    rng = np.random.default_rng(seed)
    pb, cb = stat(_resample(A, reps, rng), _resample(C, reps, rng))

    def iv(v: float, b: np.ndarray) -> Tuple[float, float, float]:
        lo, hi = np.nanquantile(b, [0.025, 0.975])
        return float(v), float(lo), float(hi)

    return {"P": iv(p0, pb), "C": iv(c0, cb), "D": iv(p0 - c0, pb - cb), "rows": int(ka.sum()), "games": len(A),
            "control_rows": int(kc.sum()), "control_games": len(C), "rows_left_out_thin_strata": int((~ka).sum())}


def contrast(v: np.ndarray, one: np.ndarray, two: np.ndarray, stratum: np.ndarray, group: np.ndarray, reps: int = 2000,
             seed: int = 20261225, min_rows: int = 5) -> Optional[Dict[str, Any]]:
    """mean(v | one) - mean(v | two) within strata, averaged with the counts of ``one`` over the strata that hold at
    least ``min_rows`` of each; whole games resampled (a game brings both of its choices)."""
    ok = np.isfinite(v) & (one | two)
    if not ok.any():
        return None
    v, one, two, stratum, group = v[ok], one[ok], two[ok], stratum[ok], group[ok]
    strata, s = np.unique(stratum, return_inverse=True)
    n1, n2 = np.bincount(s[one], minlength=len(strata)), np.bincount(s[two], minlength=len(strata))
    keep = ((n1 >= min_rows) & (n2 >= min_rows))[s]
    if not keep.any():
        return None
    v, one, two, s, group = v[keep], one[keep], two[keep], s[keep], group[keep]
    _u, g = np.unique(group, return_inverse=True)
    X = np.zeros((int(g.max()) + 1, len(strata), 4))
    for c, m in ((0, one), (2, two)):
        np.add.at(X, (g[m], s[m], c), v[m])
        np.add.at(X, (g[m], s[m], c + 1), 1.0)

    def stat(x: np.ndarray) -> np.ndarray:
        with np.errstate(divide="ignore", invalid="ignore"):
            d = x[..., 0] / x[..., 1] - x[..., 2] / x[..., 3]
        return _wmean(d, x[..., 1])

    b = stat(_resample(X, reps, np.random.default_rng(seed)))
    lo, hi = np.nanquantile(b, [0.025, 0.975])
    return {"value": float(stat(X.sum(0))), "lo": float(lo), "hi": float(hi), "rows_one": int(one.sum()),
            "rows_two": int(two.sum()), "games": len(X)}


def verdict_switch(d: Sequence[Optional[Tuple[float, float, float]]], more: str) -> str:
    """The class of S1 or S2 from (point, lo, hi) of P - C for each final; ``more`` names the first class."""
    if not d or any(x is None for x in d):
        return "UNCLEAR"
    if all(hi < 0 and pt <= -0.10 for pt, _lo, hi in d):           # type: ignore[misc]
        return more
    if all(lo >= -0.05 and hi <= 0.05 for _pt, lo, hi in d):       # type: ignore[misc]
        return "ABOUT-THE-SAME"
    return "UNCLEAR"


def census(xs: Iterable[str]) -> Dict[str, int]:
    return dict(sorted(collections.Counter(xs).items()))


def shares(did_: np.ndarray, names: Mapping[int, str]) -> Dict[str, float]:
    n = max(1, len(did_))
    return {nm: float((did_ == k).sum() / n) for k, nm in names.items()}
