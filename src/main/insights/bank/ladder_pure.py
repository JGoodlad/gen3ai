"""THE LADDER SET TABLE and the public-log reader it is built from: numpy and the standard library only.

The SET-BELIEF rule's Amendment 4 (with Amendment 5) specifies the table; it is also what a fix of the set belief
would ship, so it is built by ONE tested function, :func:`build_ladder_table`, from sets that :func:`parse_public`
and :func:`four_move_sets` read off public protocol lines:

* a set = a Pokemon that showed EXACTLY four moves by the end of its game (its own ``|move|`` lines; a move whose
  ``[from]`` tag names another move is called or bounced and does not count; Struggle does not count; typed Hidden
  Powers fold into the one move the observation shows);
* it enters the table only if every move is learnable by the species by the network's own prior table and its side
  held no species twice (species clause);
* a species has a table with at least ``min_species`` sets; a shown set S is conditioned on only when at least
  ``min_shown`` sets of the species hold it; otherwise the answer is the usage prior;
* TABLE(B | species, S) = (n(S and B) + a * PRIOR(B)) / (n(S) + a): the prior is the floor.
"""
from __future__ import annotations

import collections
import dataclasses
import json
from typing import Any, Dict, Iterable, List, Mapping, Optional, Sequence, Tuple

import numpy as np

from main.insights.bank import bank_pure as P

STRUGGLE = "struggle"
RULE = ("THE LADDER SET TABLE (SET-BELIEF rule, Amendments 4 and 5): one set = a Pokemon of a rated public game "
        "dated before the cut-off that showed exactly four moves by the end of its game (own |move| lines; a [from] "
        "tag naming another move = called, not shown; Struggle left out; typed Hidden Power folded); kept only if "
        "every move is learnable by the species in the network's prior table (a folded Hidden Power: num 237 or any "
        "typed Hidden Power num) and its side held no species twice. A species has a table with >= min_species sets; "
        "a shown set S is conditioned on when >= min_shown sets of the species hold it; otherwise PRIOR. "
        "TABLE(B | species, S) = (n(S and B) + a * PRIOR(B)) / (n(S) + a).")


# ------------------------------------------------------------------------------------------------ public logs
@dataclasses.dataclass
class Mon:
    species: str
    moves: List[str] = dataclasses.field(default_factory=list)     # folded ids in the order first shown


@dataclasses.dataclass
class PublicGame:
    players: Dict[str, Dict[str, Any]]           # side -> {"name", "rating" (int or None)}
    rated: bool
    mons: Dict[str, Dict[str, Mon]]              # side -> ident name -> Mon
    turns: int

    def species_twice(self, side: str) -> bool:
        sp = [m.species for m in self.mons.get(side, {}).values()]
        return len(sp) != len(set(sp))

    def final_shown(self, side: str) -> Dict[str, Tuple[str, ...]]:
        """species -> its shown moves at the end (only for a side with no species twice)."""
        return {m.species: tuple(m.moves) for m in self.mons.get(side, {}).values()}


def parse_public(lines: Iterable[str]) -> PublicGame:
    """A public game's protocol lines -> players, ratings, the rated flag and every Pokemon's shown moves."""
    players: Dict[str, Dict[str, Any]] = {}
    mons: Dict[str, Dict[str, Mon]] = {"p1": {}, "p2": {}}
    rated = False
    turns = 0
    for t in lines:
        p = t.rstrip("\r\n").split("|")
        tag = p[1] if len(p) > 1 else ""
        if tag == "player" and len(p) > 3 and p[2] in ("p1", "p2"):
            d = players.setdefault(p[2], {"name": None, "rating": None})
            if p[3] and d["name"] is None:
                d["name"] = p[3]
            if len(p) > 5 and p[5].strip().isdigit() and d["rating"] is None:
                d["rating"] = int(p[5].strip())
        elif tag == "rated":
            rated = True
        elif tag == "turn" and len(p) > 2 and p[2].strip().isdigit():
            turns = int(p[2])
        elif tag in ("switch", "drag", "replace") and len(p) > 3 and p[2][:2] in mons:
            name = p[2].split(":", 1)[1].strip() if ":" in p[2] else p[2]
            sp = P.to_id(p[3].split(",")[0])
            m = mons[p[2][:2]].get(name)
            if m is None:
                mons[p[2][:2]][name] = Mon(sp)
            elif tag != "replace":
                m.species = sp
        elif tag == "move" and len(p) > 3 and p[2][:2] in mons:
            name = p[2].split(":", 1)[1].strip() if ":" in p[2] else p[2]
            m = mons[p[2][:2]].get(name)
            mid = P.to_id(p[3])
            src = [P.to_id(x[len("[from]"):]) for x in p[4:] if x.startswith("[from]")]
            if m is None or mid == STRUGGLE or not mid or not all(x in (mid, "lockedmove") for x in src):
                continue
            mid = P.fold_hp(mid)
            if mid not in m.moves:
                m.moves.append(mid)
    return PublicGame(players, rated, mons, turns)


def four_move_sets(game: PublicGame, side: str) -> Tuple[List[Tuple[str, Tuple[str, ...]]], Dict[str, int]]:
    """A side's sets of exactly four shown moves, and what was left out (counted)."""
    cen: Dict[str, int] = collections.Counter()
    if game.species_twice(side):
        cen["sides_with_a_species_twice"] += 1
        return [], dict(cen)
    out = []
    for m in game.mons.get(side, {}).values():
        n = len(m.moves)
        if n >= 1:
            cen["mons_with_a_move_shown"] += 1
        if n == 4:
            out.append((m.species, tuple(sorted(m.moves))))
        elif n > 4:
            cen["mons_with_more_than_four_moves"] += 1
    cen["four_move_sets"] = len(out)
    return out, dict(cen)


# ------------------------------------------------------------------------------------------------ the table
def set_is_legal(species: int, moves: Sequence[int], legal: np.ndarray, hp_family: np.ndarray, hp_num: int) -> bool:
    """Every move learnable by the species by the prior table; a folded Hidden Power is learnable when num 237 or
    any typed Hidden Power num is."""
    row = legal[int(species)]
    for m in moves:
        ok = bool(row[hp_family].any()) if int(m) == int(hp_num) else bool(row[int(m)])
        if not ok:
            return False
    return True


@dataclasses.dataclass
class LadderTable:
    """Per species: the distinct four-move sets (move nums) and how often each was seen."""

    sets: Dict[int, np.ndarray]                  # species -> [D, M] bool, one row per distinct set
    weight: Dict[int, np.ndarray]                # species -> [D] int, how many times each set was seen
    n_moves: int
    min_species: int = 50
    min_shown: int = 5
    a: float = 2.0
    info: Dict[str, Any] = dataclasses.field(default_factory=dict)

    def n_sets(self, species: int) -> int:
        w = self.weight.get(int(species))
        return 0 if w is None else int(w.sum())

    def has_table(self, species: int) -> bool:
        return self.n_sets(species) >= self.min_species

    def counts(self, species: int, shown: Iterable[int]) -> Tuple[int, np.ndarray]:
        """(n(S), [M] n(S and B)) over the species' sets (weighted by how often each was seen). Cached."""
        key = (int(species), tuple(sorted({int(x) for x in shown})))
        cache = self.__dict__.setdefault("_cache", {})
        hit = cache.get(key)
        if hit is None:
            m = self.sets.get(key[0])
            if m is None:
                hit = (0, np.zeros(self.n_moves, dtype=np.int64))
            else:
                keep = m[:, list(key[1])].all(1) if key[1] else np.ones(len(m), dtype=bool)
                w = self.weight[key[0]] * keep
                hit = (int(w.sum()), (m * w[:, None]).sum(0).astype(np.int64))
            cache[key] = hit
        return hit[0], hit[1].copy()

    def conditions(self, species: int, shown: Iterable[int]) -> bool:
        """Whether the table answers (a table for the species and n(S) >= min_shown), rather than the prior."""
        return self.has_table(species) and self.counts(species, shown)[0] >= self.min_shown

    def prob(self, species: int, shown: Iterable[int], prior: np.ndarray) -> np.ndarray:
        """[M] TABLE(B | species, S); ``prior`` [M] is the species' usage prior (the floor, and the answer when the
        table does not condition)."""
        prior = np.asarray(prior, dtype=np.float64)
        if not self.has_table(species):
            return prior.copy()
        n, c = self.counts(species, shown)
        if n < self.min_shown:
            return prior.copy()
        return (c + self.a * prior) / (n + self.a)

    def prob_any(self, species: int, shown: Iterable[int], moves: Iterable[int], prior_any: float) -> float:
        """P(the set holds at least one of ``moves`` | species, S), counted on whole sets with the same floor and
        the same fall-back to ``prior_any`` as :meth:`prob`."""
        if not self.conditions(species, shown):
            return float(prior_any)
        m = self.sets[int(species)]
        s = sorted({int(x) for x in shown})
        keep = m[:, s].all(1) if s else np.ones(len(m), dtype=bool)
        w = self.weight[int(species)] * keep
        hit = m[:, sorted({int(x) for x in moves})].any(1)
        return float(((w * hit).sum() + self.a * prior_any) / (w.sum() + self.a))

    def save(self, path_npz: str, path_json: str, names: Optional[Mapping[str, Mapping[int, str]]] = None) -> None:
        """The table as a file: ``.npz`` (species, set rows as move nums, weights) and a ``.json`` with the rule,
        the counts and every species' sets by name."""
        sp_rows, mv_rows, w_rows = [], [], []
        for sp in sorted(self.sets):
            for row, w in zip(self.sets[sp], self.weight[sp]):
                sp_rows.append(sp)
                mv_rows.append(np.nonzero(row)[0][:4].tolist() + [0] * (4 - int(row.sum())))
                w_rows.append(int(w))
        np.savez_compressed(path_npz, species=np.array(sp_rows, dtype=np.int64), moves=np.array(mv_rows, dtype=np.int64).reshape(-1, 4),
                            weight=np.array(w_rows, dtype=np.int64), n_moves=np.array(self.n_moves),
                            min_species=np.array(self.min_species), min_shown=np.array(self.min_shown), a=np.array(self.a))
        mn = (names or {}).get("move_name", {})
        sn = (names or {}).get("species_name", {})
        doc = {"rule": RULE, "min_species": self.min_species, "min_shown": self.min_shown, "a": self.a, **self.info,
               "species": {sn.get(sp, str(sp)): {"num": sp, "sets": self.n_sets(sp), "distinct_sets": int(len(self.weight[sp])),
                                                "has_table": self.has_table(sp),
                                                "top_sets": [[[mn.get(int(m), str(int(m))) for m in np.nonzero(r)[0]], int(w)]
                                                             for r, w in sorted(zip(self.sets[sp], self.weight[sp]), key=lambda x: -x[1])[:25]]}
                           for sp in sorted(self.sets, key=lambda s: -self.n_sets(s))}}
        P.write_json_atomic(path_json, doc)

    @classmethod
    def load(cls, path_npz: str) -> "LadderTable":
        z = np.load(path_npz)
        M = int(z["n_moves"])
        by: Dict[int, List[Tuple[List[int], int]]] = collections.defaultdict(list)
        for sp, mv, w in zip(z["species"], z["moves"], z["weight"]):
            by[int(sp)].append(([int(x) for x in mv if x > 0], int(w)))
        sets, weight = {}, {}
        for sp, lst in by.items():
            m = np.zeros((len(lst), M), dtype=bool)
            for i, (mv, _w) in enumerate(lst):
                m[i, mv] = True
            sets[sp] = m
            weight[sp] = np.array([w for _, w in lst], dtype=np.int64)
        return cls(sets, weight, M, int(z["min_species"]), int(z["min_shown"]), float(z["a"]))


def build_ladder_table(sides: Iterable[Tuple[bool, Sequence[Tuple[str, Sequence[str]]]]],
                       move_num: Mapping[str, int], species_num: Mapping[str, int], legal: np.ndarray,
                       hp_family: np.ndarray, hp_num: int, *, min_species: int = 50, min_shown: int = 5,
                       a: float = 2.0) -> LadderTable:
    """THE LADDER SET TABLE from public sides.

    ``sides``: per (game, side) of a rated game before the cut-off, ``(held a species twice, its four-move sets as
    (species id, move ids))``. ``move_num`` / ``species_num`` map ids to the network's nums (a folded Hidden Power
    is ``hp_num``); ``legal`` [S, M] is the prior table's learnable-move table. Every set left out is counted in
    ``info``."""
    cen: Dict[str, int] = collections.Counter()
    by: Dict[int, collections.Counter] = collections.defaultdict(collections.Counter)
    M = int(legal.shape[1])
    for twice, sets in sides:
        cen["sides"] += 1
        if twice:
            cen["sides_left_out_species_twice"] += 1
            cen["sets_left_out_species_twice"] += len(sets)
            continue
        for sp_id, mv_ids in sets:
            cen["sets_seen"] += 1
            if len(set(mv_ids)) != 4:
                raise ValueError(f"a set must hold four distinct moves: {sp_id} {mv_ids}")
            sp = species_num.get(sp_id)
            nums = [int(hp_num) if P.fold_hp(m) == P.HIDDEN_POWER else move_num.get(m) for m in mv_ids]
            if sp is None or any(x is None for x in nums):
                cen["sets_left_out_unknown_name"] += 1
                continue
            if not set_is_legal(sp, nums, legal, hp_family, hp_num):
                cen["sets_left_out_illegal"] += 1
                continue
            by[int(sp)][tuple(sorted(nums))] += 1
            cen["sets_kept"] += 1
    sets, weight = {}, {}
    for sp, c in by.items():
        keys = sorted(c)
        m = np.zeros((len(keys), M), dtype=bool)
        for i, k in enumerate(keys):
            m[i, list(k)] = True
        sets[sp] = m
        weight[sp] = np.array([c[k] for k in keys], dtype=np.int64)
    t = LadderTable(sets, weight, M, min_species, min_shown, a)
    cen["species_with_a_set"] = len(sets)
    cen["species_with_a_table"] = sum(1 for sp in sets if t.has_table(sp))
    cen["sets_in_species_with_a_table"] = sum(t.n_sets(sp) for sp in sets if t.has_table(sp))
    t.info = {"counts": dict(cen)}
    return t


def shown_sets_passing(table: LadderTable) -> Dict[str, int]:
    """How many distinct shown sets of 1, 2 and 3 moves (subsets of a set seen) the table conditions on, over the
    species that have a table."""
    out: Dict[str, int] = collections.Counter()
    from itertools import combinations
    for sp in table.sets:
        if not table.has_table(sp):
            continue
        for k in (1, 2, 3):
            seen = set()
            for row in table.sets[sp]:
                seen.update(combinations(np.nonzero(row)[0].tolist(), k))
            out[f"k{k}_distinct"] += len(seen)
            out[f"k{k}_conditioned"] += sum(1 for s in seen if table.counts(sp, s)[0] >= table.min_shown)
    return dict(out)


def dumps(o: Any) -> str:
    return json.dumps(o, default=P._jsonable)
