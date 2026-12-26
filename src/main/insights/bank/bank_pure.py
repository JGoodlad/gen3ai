"""The PURE parts of a trace-bank test: numpy and the standard library only.

A "bank test" scores trained models on banked games (the runs' eval traces) without playing anything. The parts
that need the model live in ``bank_model.py`` and must run with the code of the model's TRAINING PIN on
``PYTHONPATH``; this file imports nothing of the repository, so it loads at any pin and under the test runner:

* names and teams: :func:`to_id`, :func:`fold_hp`, :func:`parse_packed_team`, :func:`team_signature`;
* the protocol record of a game: :func:`walk_record` (requests in order, the moves shown and the moves a ``|cant|``
  line named, per opposing Pokemon, at each request), :func:`commands_by_turn`;
* the observation, through an index built from the extractor's layout: :class:`ObsIx`, :func:`read_opp`,
  :func:`swap_shown_move`;
* the first time a (Pokemon, shown set) is in a game's rows: :func:`first_shown_moments`;
* the set-counting model: :class:`SetCounter`;
* scores: :func:`bernoulli_ll`, :func:`bernoulli_ll_logits`, :func:`calibration`, :func:`logit`;
* intervals that resample GAMES: :func:`group_sums`, :func:`boot`, and the statistics :func:`stat_ratio`,
  :func:`stat_rms_ratio`, :func:`stat_corr`;
* verdict rules as functions of intervals: :func:`verdict_level`, :func:`verdict_response`;
* the result file: :func:`num`, :func:`write_json_atomic`.

At a pin, a script makes this folder importable first (``pin_boot.as_package``; see ``__init__``).
"""
from __future__ import annotations

import collections
import dataclasses
import json
import os
import re
from typing import Any, Callable, Dict, Iterable, List, Mapping, Optional, Sequence, Tuple

import numpy as np

HIDDEN_POWER = "hiddenpower"
#: The logit the network pins a shown move at (``belief_heads._REVEAL_LOGIT``): sigmoid(10).
REVEAL_LOGIT = 10.0


# ------------------------------------------------------------------------------------------------ names and teams
def to_id(s: Optional[str]) -> str:
    return re.sub(r"[^a-z0-9]", "", (s or "").lower())


def fold_hp(move_id: str) -> str:
    """Every typed Hidden Power is the one move the observation shows."""
    return HIDDEN_POWER if move_id.startswith(HIDDEN_POWER) else move_id


def parse_packed_team(packed: str) -> List[Tuple[str, Tuple[str, ...]]]:
    """A Showdown packed team -> ``[(species id, (move ids, Hidden Power typed as logged))]``."""
    out = []
    for mon in packed.split("]"):
        f = mon.split("|")
        if len(f) < 5:
            continue
        out.append((to_id(f[1] or f[0]), tuple(to_id(m) for m in f[4].split(",") if m)))
    return out


def team_signature(team: Iterable[Tuple[Any, Iterable[Any]]]) -> frozenset:
    """What makes two teams the same for the leave-one-out: their (species, move set) pairs."""
    return frozenset((sp, frozenset(mv)) for sp, mv in team)


# ------------------------------------------------------------------------------------------------ protocol record
@dataclasses.dataclass
class Request:
    turn: int
    force: bool
    shown: Dict[str, frozenset]      # opposing species id -> moves it has used itself (called moves left out)
    cant: Dict[str, frozenset]       # opposing species id -> moves a |cant| line named for it


def walk_record(lines: Sequence[str], me: str) -> List[Request]:
    """One seat's protocol lines -> its non-wait requests in order, each with what the OPPOSING side had shown by
    then. ``me`` is ``"p1"`` or ``"p2"``. Moves are folded ids; a move with a ``[from]`` tag naming ANOTHER move
    (called by Sleep Talk, bounced by Magic Coat) is not counted as shown by this walker."""
    foe = "p2" if me == "p1" else "p1"
    species_of: Dict[str, str] = {}
    shown: Dict[str, set] = collections.defaultdict(set)
    cant: Dict[str, set] = collections.defaultdict(set)
    turn = 0
    out: List[Request] = []
    for t in lines:
        p = t.split("|")
        tag = p[1] if len(p) > 1 else ""
        if tag == "turn" and len(p) > 2:
            turn = int(p[2])
        elif tag == "request" and len(p) > 2 and p[2].startswith("{"):
            try:
                rq = json.loads("|".join(p[2:]))
            except ValueError:
                rq = {"wait": True}
            if not rq.get("wait"):
                out.append(Request(turn, bool(rq.get("forceSwitch")),
                                   {k: frozenset(v) for k, v in shown.items() if v},
                                   {k: frozenset(v) for k, v in cant.items() if v}))
        elif tag in ("switch", "drag", "replace") and len(p) > 3 and p[2][:2] == foe:
            species_of[p[2].split(":", 1)[1].strip()] = to_id(p[3].split(",")[0])
        elif tag == "move" and len(p) > 3 and p[2][:2] == foe:
            sp = species_of.get(p[2].split(":", 1)[1].strip())
            mid = to_id(p[3])
            src = [to_id(x[len("[from]"):]) for x in p[4:] if x.startswith("[from]")]
            if sp and all(x in (mid, "lockedmove") for x in src):      # Pursuit on a switch names itself
                shown[sp].add(fold_hp(mid))
        elif tag == "cant" and len(p) > 4 and p[2][:2] == foe and p[4].strip():
            sp = species_of.get(p[2].split(":", 1)[1].strip())
            mv = p[4].split(":", 1)[1] if p[4].startswith("move:") else p[4]
            if sp and to_id(mv):
                cant[sp].add(fold_hp(to_id(mv)))
    return out


def commands_by_turn(requests: Sequence[Request], commands: Sequence[str]) -> Optional[Dict[int, str]]:
    """A seat's commands joined to its requests by ORDER. ``None`` when the counts differ (no join is guessed).
    Returns turn -> the command given at that turn's non-forced request."""
    if len(requests) != len(commands):
        return None
    return {rq.turn: cmd for rq, cmd in zip(requests, commands) if not rq.force}


# ------------------------------------------------------------------------------------------------ the observation
@dataclasses.dataclass(frozen=True)
class ObsIx:
    """Where the opposing team's cells and the event window sit. Built from the extractor's layout
    (``bank_model.obs_ix``); a test builds a small synthetic one."""

    opp_start: int
    n_slots: int
    slot_dim: int
    species: int                    # offset inside a Pokemon's slot
    move_slots: Tuple[int, ...]     # offset of each of its move slots
    move_slot_dim: int
    move_id: int                    # offset inside a move slot
    hp: int
    active: int
    last_action: int
    ew_start: int
    ew_n: int
    ew_dim: int
    ev_type: int
    ev_actor_side: int
    ev_actor_species: int
    ev_move: int
    ev_t_move: int
    total_dim: int


def read_opp(obs: np.ndarray, ix: ObsIx) -> Dict[str, np.ndarray]:
    """``obs`` [R, D] -> species [R,6], shown move ids [R,6,4] (0 = empty), hp [R,6], active slot [R]."""
    opp = obs[:, ix.opp_start: ix.opp_start + ix.n_slots * ix.slot_dim].reshape(len(obs), ix.n_slots, ix.slot_dim)
    ids = np.stack([opp[:, :, o + ix.move_id] for o in ix.move_slots], -1)
    return {"species": np.rint(opp[:, :, ix.species]).astype(np.int64), "shown": np.rint(ids).astype(np.int64),
            "hp": opp[:, :, ix.hp].astype(np.float64), "active": opp[:, :, ix.active].argmax(1)}


def slot_vector(row: np.ndarray, ix: ObsIx, slot: int, k: int) -> np.ndarray:
    a = ix.opp_start + slot * ix.slot_dim + ix.move_slots[k]
    return row[a: a + ix.move_slot_dim].copy()


def swap_shown_move(row: np.ndarray, ix: ObsIx, slot: int, old: int, new: int, new_vec: np.ndarray,
                    name_of: Mapping[int, str]) -> Tuple[np.ndarray, int]:
    """One shown move of one opposing Pokemon replaced by another, as the blind-spots audit's cure swap did it
    (``model_blindspots_2026-12-25/sub/scan4.py``): the move slot takes ``new_vec`` (a slot vector of ``new``
    from a real row), the Pokemon's move events in the history window are renamed, its last-move cell is renamed
    when it holds ``old``, and its slots are re-sorted by move name with the empty ones last (the encoder's
    order). Returns (the new row, the number of events renamed). Raises when ``old`` is not shown or ``new`` is."""
    row = row.copy()
    b0 = ix.opp_start + slot * ix.slot_dim
    sp = int(round(float(row[b0 + ix.species])))
    slots = [row[b0 + o: b0 + o + ix.move_slot_dim].copy() for o in ix.move_slots]
    ids = [int(round(float(s[ix.move_id]))) for s in slots]
    if old not in ids or new in ids or old <= 0 or new <= 0:
        raise ValueError(f"swap {old} -> {new}: the slot shows {ids}")
    if int(round(float(new_vec[ix.move_id]))) != new:
        raise ValueError(f"the replacement slot vector holds move {new_vec[ix.move_id]}, not {new}")
    k = ids.index(old)
    slots[k] = np.asarray(new_vec, dtype=row.dtype).copy()
    ids[k] = new
    ew = row[ix.ew_start: ix.ew_start + ix.ew_n * ix.ew_dim].reshape(ix.ew_n, ix.ew_dim)      # a view
    hit = ((np.rint(ew[:, ix.ev_type]) == ix.ev_t_move) & (ew[:, ix.ev_actor_side] < 0)
           & (np.rint(ew[:, ix.ev_move]) == old) & (np.rint(ew[:, ix.ev_actor_species]) == sp))
    ew[hit, ix.ev_move] = new
    la = b0 + ix.last_action
    if int(round(float(row[la]))) == old:
        row[la] = new
    order = sorted(range(len(ids)), key=lambda j: (ids[j] <= 0, name_of.get(ids[j], "~")))
    for j, src in enumerate(order):
        row[b0 + ix.move_slots[j]: b0 + ix.move_slots[j] + ix.move_slot_dim] = slots[src]
    return row, int(hit.sum())


def slots_sorted(ids: Sequence[int], name_of: Mapping[int, str]) -> bool:
    """Whether a Pokemon's four move ids are in the order :func:`swap_shown_move` re-sorts to."""
    key = [(i <= 0, name_of.get(int(i), "~")) for i in ids]
    return key == sorted(key)


# ------------------------------------------------------------------------------------------------ moments
def first_shown_moments(species: np.ndarray, shown: np.ndarray,
                        ks: Sequence[int] = (1, 2, 3)) -> List[Tuple[int, int, int, Tuple[int, ...]]]:
    """The rows at which a (Pokemon, shown set) is in a game for the FIRST time, for shown sets of the sizes in
    ``ks``. ``species`` [R,6], ``shown`` [R,6,4] in row order. -> ``[(row, slot, species, sorted shown ids)]``."""
    seen = set()
    out = []
    for r in range(len(species)):
        for j in range(species.shape[1]):
            sp = int(species[r, j])
            if sp <= 0:
                continue
            s = tuple(sorted(int(x) for x in shown[r, j] if x > 0))
            if len(s) not in ks or (sp, s) in seen:
                continue
            seen.add((sp, s))
            out.append((r, j, sp, s))
    return out


# ------------------------------------------------------------------------------------------------ the counting model
class SetCounter:
    """COUNT: a model of whole sets that only counts.

        P(B | species, shown S) = (n(S and B) + a * prior(B)) / (n(S) + a)

    over the sets of ``teams`` (``teams[t]`` = ``[(species, move ids)]``), optionally leaving one team out.
    ``n(S)`` is the number of that species' sets holding every move of S."""

    def __init__(self, teams: Sequence[Sequence[Tuple[int, Iterable[int]]]], n_moves: int):
        rows: Dict[int, List[Tuple[int, List[int]]]] = collections.defaultdict(list)
        for t, team in enumerate(teams):
            for sp, mv in team:
                rows[int(sp)].append((t, sorted({int(m) for m in mv})))
        self.n_moves = int(n_moves)
        self.sets: Dict[int, np.ndarray] = {}
        self.team: Dict[int, np.ndarray] = {}
        for sp, lst in rows.items():
            m = np.zeros((len(lst), self.n_moves), dtype=bool)
            for i, (_t, mv) in enumerate(lst):
                m[i, mv] = True
            self.sets[sp] = m
            self.team[sp] = np.array([t for t, _ in lst], dtype=np.int64)
        self.signatures: Dict[frozenset, List[int]] = collections.defaultdict(list)
        for t, team in enumerate(teams):
            self.signatures[team_signature((int(sp), tuple(int(m) for m in mv)) for sp, mv in team)].append(t)
        self._cache: Dict[Tuple, Tuple[int, np.ndarray]] = {}

    def match_team(self, team: Iterable[Tuple[int, Iterable[int]]]) -> List[int]:
        """The pool teams equal to ``team`` (by :func:`team_signature`)."""
        return list(self.signatures.get(team_signature((int(sp), tuple(int(m) for m in mv)) for sp, mv in team), []))

    def n_sets(self, species: int) -> int:
        return int(len(self.sets.get(int(species), ())))

    def carried(self, species: int) -> np.ndarray:
        """[M] bool: at least one set of the species holds the move."""
        m = self.sets.get(int(species))
        return np.zeros(self.n_moves, dtype=bool) if m is None else m.any(0)

    def _mask(self, species: int, shown: Iterable[int], exclude_team: int) -> Optional[np.ndarray]:
        m = self.sets.get(int(species))
        if m is None:
            return None
        s = sorted({int(x) for x in shown})
        keep = m[:, s].all(1) if s else np.ones(len(m), dtype=bool)
        if exclude_team >= 0:
            keep = keep & (self.team[int(species)] != exclude_team)
        return keep

    def counts(self, species: int, shown: Iterable[int], exclude_team: int = -1) -> Tuple[int, np.ndarray]:
        """(n(S), [M] n(S and B))."""
        key = (int(species), tuple(sorted({int(x) for x in shown})), int(exclude_team))
        hit = self._cache.get(key)
        if hit is None:
            keep = self._mask(*key)
            if keep is None:
                hit = (0, np.zeros(self.n_moves, dtype=np.int64))
            else:
                hit = (int(keep.sum()), self.sets[key[0]][keep].sum(0).astype(np.int64))
            self._cache[key] = hit
        return hit

    def prob(self, species: int, shown: Iterable[int], prior: np.ndarray, a: float = 2.0,
             exclude_team: int = -1) -> np.ndarray:
        """[M] P(B | species, S); ``prior`` [M] is the per-move prior share of that species."""
        n, c = self.counts(species, shown, exclude_team)
        return (c + a * np.asarray(prior, dtype=np.float64)) / (n + a)

    def prob_any(self, species: int, shown: Iterable[int], moves: Iterable[int], prior_any: float, a: float = 2.0,
                 exclude_team: int = -1) -> float:
        """P(the set holds at least one of ``moves`` | species, S), counted on whole sets."""
        keep = self._mask(species, shown, exclude_team)
        if keep is None:
            return float(prior_any)
        mv = sorted({int(x) for x in moves})
        return float((int((self.sets[int(species)][keep][:, mv].any(1)).sum()) + a * prior_any) / (int(keep.sum()) + a))


# ------------------------------------------------------------------------------------------------ scores
def logit(p: np.ndarray) -> np.ndarray:
    p = np.asarray(p, dtype=np.float64)
    return np.log(p) - np.log1p(-p)


def sigmoid(x: np.ndarray) -> np.ndarray:
    x = np.asarray(x, dtype=np.float64)
    return np.exp(-np.logaddexp(0.0, -x))


def bernoulli_ll(p: np.ndarray, y: np.ndarray) -> np.ndarray:
    """log p where the truth holds the move, log(1 - p) where it does not. ``p`` strictly inside (0, 1)."""
    p = np.asarray(p, dtype=np.float64)
    return np.where(y, np.log(p), np.log1p(-p))


def bernoulli_ll_logits(x: np.ndarray, y: np.ndarray) -> np.ndarray:
    """The same score from a logit, stable at large |x|."""
    x = np.asarray(x, dtype=np.float64)
    return np.where(y, -np.logaddexp(0.0, -x), -np.logaddexp(0.0, x))


def calibration(p: np.ndarray, y: np.ndarray, bins: int = 10) -> List[Dict[str, float]]:
    """Equal-width bins of the share against the observed rate."""
    p = np.asarray(p, dtype=np.float64)
    y = np.asarray(y, dtype=bool)
    b = np.minimum((p * bins).astype(np.int64), bins - 1)
    out = []
    for i in range(bins):
        k = b == i
        n = int(k.sum())
        out.append({"lo": i / bins, "hi": (i + 1) / bins, "n": n,
                    "mean_share": float(p[k].mean()) if n else None, "observed": float(y[k].mean()) if n else None})
    return out


def calibration_gap(table: Sequence[Mapping[str, Any]]) -> Optional[float]:
    """The unit-weighted mean |share - observed| over the non-empty bins."""
    n = sum(r["n"] for r in table)
    if not n:
        return None
    return float(sum(r["n"] * abs(r["mean_share"] - r["observed"]) for r in table if r["n"]) / n)


# ------------------------------------------------------------------------------------------------ intervals
def group_sums(values: np.ndarray, groups: np.ndarray) -> Tuple[np.ndarray, np.ndarray]:
    """Per-group column sums. ``values`` [N] or [N,K], ``groups`` [N] -> (the groups, sums [G,K])."""
    v = np.asarray(values, dtype=np.float64)
    if v.ndim == 1:
        v = v[:, None]
    ug, inv = np.unique(np.asarray(groups), return_inverse=True)
    out = np.zeros((len(ug), v.shape[1]))
    np.add.at(out, inv, v)
    return ug, out


def stat_ratio(s: np.ndarray) -> np.ndarray:
    """column 0 over column 1: a mean (sum, count), or a slope through the origin (sum xy, sum xx)."""
    return s[..., 0] / s[..., 1]


def stat_rms_ratio(s: np.ndarray) -> np.ndarray:
    """sqrt(column 0 / column 1): the ratio of two root mean squares over the same units (sum a^2, sum b^2)."""
    return np.sqrt(s[..., 0] / s[..., 1])


def stat_corr(s: np.ndarray) -> np.ndarray:
    """Pearson's r from (n, sum x, sum y, sum xx, sum yy, sum xy)."""
    n, sx, sy, sxx, syy, sxy = (s[..., i] for i in range(6))
    return (n * sxy - sx * sy) / np.sqrt((n * sxx - sx * sx) * (n * syy - sy * sy))


def boot(sums: np.ndarray, stat: Callable[[np.ndarray], np.ndarray] = stat_ratio, reps: int = 2000,
         seed: int = 20261225, level: float = 0.95) -> Tuple[float, float, float]:
    """(the statistic on all groups, its percentile interval) resampling GROUPS with replacement. ``sums`` [G,K]
    are per-group sums; the statistic is a function of the resampled column sums. Seeded: two calls on the same
    groups draw the same resamples, so two statistics are paired."""
    sums = np.asarray(sums, dtype=np.float64)
    g = len(sums)
    point = float(stat(sums.sum(0)))
    if g < 2:
        return point, float("nan"), float("nan")
    rng = np.random.default_rng(seed)
    out = []
    step = max(1, min(reps, 4_000_000 // max(g, 1)))
    for a in range(0, reps, step):
        idx = rng.integers(0, g, (min(step, reps - a), g))
        out.append(stat(sums[idx].sum(1)))
    bs = np.concatenate(out)
    lo, hi = np.nanquantile(bs, [(1 - level) / 2, 1 - (1 - level) / 2])
    return point, float(lo), float(hi)


def boot_mean(values: np.ndarray, groups: np.ndarray, **kw: Any) -> Tuple[float, float, float]:
    """The mean of ``values`` with an interval that resamples groups (sum over the resampled count)."""
    v = np.asarray(values, dtype=np.float64)
    _ug, s = group_sums(np.stack([v, np.ones_like(v)], 1), groups)
    return boot(s, stat_ratio, **kw)


# ------------------------------------------------------------------------------------------------ verdicts
def verdict_level(intervals: Sequence[Tuple[float, float]], margin: float = 0.05) -> str:
    """V1 of the set-belief rule from the per-final intervals of D = LL(NET) - LL(COUNT), nats a moment."""
    if all(hi < 0 for _lo, hi in intervals):
        return "COUNTING-BEATS-NETWORK"
    if all(lo > -margin for lo, _hi in intervals):
        return "NETWORK-AT-LEAST-AS-GOOD"
    return "UNCLEAR"


def verdict_response(intervals: Sequence[Tuple[float, float]], artefact_ratios: Sequence[float],
                     bar: float = 0.5, void_above: float = 0.25) -> str:
    """V2 from the per-final intervals of beta and the artefact control's spread ratios."""
    if any(not (r <= void_above) for r in artefact_ratios):
        return "VOID"
    if all(lo > bar for lo, _hi in intervals):
        return "RESPONDS"
    if all(hi < bar for _lo, hi in intervals):
        return "DOES-NOT-RESPOND"
    return "UNCLEAR"


# ------------------------------------------------------------------------------------------------ the result file
def num(t: Tuple[float, float, float], **n: Any) -> Dict[str, Any]:
    """One reported number: its value, its interval and what it is a number of."""
    f = [None if (x is None or not np.isfinite(x)) else float(x) for x in t]
    return {"value": f[0], "lo": f[1], "hi": f[2], **{k: (int(v) if isinstance(v, (int, np.integer)) else v)
                                                      for k, v in n.items()}}


def write_json_atomic(path: str, doc: Any) -> None:
    tmp = f"{path}.tmp"
    with open(tmp, "w") as f:
        json.dump(doc, f, indent=1, sort_keys=False, default=_jsonable)
        f.write("\n")
    os.replace(tmp, path)


def _jsonable(o: Any) -> Any:
    if isinstance(o, (np.integer,)):
        return int(o)
    if isinstance(o, (np.floating,)):
        return float(o)
    if isinstance(o, np.ndarray):
        return o.tolist()
    if isinstance(o, (set, frozenset)):
        return sorted(o)
    raise TypeError(f"not JSON: {type(o).__name__}")
