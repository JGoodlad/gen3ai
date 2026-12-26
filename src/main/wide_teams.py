"""WIDE TEAMS (``gen3_wide_team_v1``): is a team outside what our training pool shows the model?

A team is WIDE, against the pool AS LOADED (``TeamLoader(data/teams).get_all_teams()``: an index row marked
``valid: false`` is not a pool team, so a count by file glob is wrong), iff it holds

* (a) a SPECIES no pool team holds, else
* (b) a MOVE no pool team carries (Hidden Power is ONE move whatever its type), else
* (c) one of the :data:`RARE_STATE_MOVES`: 18 moves whose state our self-play games almost never produce, although
  the pool may carry them.

The KIND of a wide team is the FIRST of (a), (b), (c) that applies (:func:`classify`); every feature that makes it
wide is reported whatever the kind. The list was fixed on 2026-12-25 from the blind-spot audit's tables BEFORE any win
rate was split by it (``wide_panel_2026-12-25/README.md``); Taunt is not on it (a sixth of the pool carries it).

Names are Showdown ids, matched as ``main.anchors.team_overlap`` (``gen3_team_overlap_v1``) matches them: a nickname
resolves to its species, a forme mechanically identical to its base is the base. The pool's two sets carry a sha256
fingerprint (:class:`PoolSets`), so a record states WHICH pool a team was wide against: the same team text can change
kind, or stop being wide, when the pool changes.

Users: the ``wide72`` held-out panel (``designs/research_state/measurements/wide_panel_2026-12-25``), its tests, and
any later corpus builder or read that splits by width. It reads team text only: no model, no game, no result.
"""
from __future__ import annotations

import functools
import hashlib
from dataclasses import dataclass
from typing import Dict, FrozenSet, Iterable, List, Optional, Sequence, Tuple

WIDE_VERSION = "gen3_wide_team_v1"
#: The 18 rare-state moves (Showdown ids), in the plan's order: Reflect, Light Screen, Safeguard, Encore, Yawn,
#: Torment, Mean Look, Block, Rain Dance, Sunny Day, Heal Bell, Trick, Haze, Pain Split, Mirror Coat, Destiny Bond,
#: Endure, Fake Out.
RARE_STATE_MOVES: Tuple[str, ...] = (
    "reflect", "lightscreen", "safeguard", "encore", "yawn", "torment", "meanlook", "block", "raindance", "sunnyday",
    "healbell", "trick", "haze", "painsplit", "mirrorcoat", "destinybond", "endure", "fakeout")
#: The kinds, in precedence order: a new species, a new move, a rare-state move.
KINDS: Tuple[str, ...] = ("a", "b", "c")
KIND_WORDS: Dict[str, str] = {"a": "a species the pool lacks", "b": "a move the pool lacks",
                              "c": "a rare-state move"}
#: Hidden Power's one id here (``team_overlap`` types it: ``hiddenpowerfire``).
HIDDEN_POWER = "hiddenpower"


def move_id(move: str) -> str:
    """A ``team_overlap`` move id with Hidden Power collapsed to ONE move."""
    return HIDDEN_POWER if move.startswith(HIDDEN_POWER) else move


def species_and_moves(text: str) -> Tuple[Tuple[str, ...], Tuple[str, ...]]:
    """The sorted distinct species ids and move ids (Hidden Power one move) of a Showdown team text."""
    from main.anchors.team_overlap import parse_team

    team = parse_team(text)
    return (tuple(sorted({m.species for m in team.mons})),
            tuple(sorted({move_id(mv) for m in team.mons for mv in m.moves})))


def fingerprint(ids: Iterable[str]) -> str:
    """sha256 over the sorted distinct ids, newline-joined."""
    return hashlib.sha256("\n".join(sorted(set(ids))).encode()).hexdigest()


@dataclass(frozen=True)
class PoolSets:
    """The species and the moves a pool holds, with the fingerprint of each."""

    n_teams: int
    species: FrozenSet[str]
    moves: FrozenSet[str]

    @property
    def species_sha256(self) -> str:
        return fingerprint(self.species)

    @property
    def moves_sha256(self) -> str:
        return fingerprint(self.moves)

    def ident(self) -> Dict[str, object]:
        """What a record states about the pool a team was classified against."""
        return {"version": WIDE_VERSION, "n_teams": self.n_teams, "n_species": len(self.species),
                "n_moves": len(self.moves), "species_sha256": self.species_sha256, "moves_sha256": self.moves_sha256}


def pool_sets_of(texts: Sequence[str]) -> PoolSets:
    """:class:`PoolSets` of the given pool team texts."""
    species, moves = set(), set()
    for t in texts:
        s, m = species_and_moves(t)
        species.update(s)
        moves.update(m)
    return PoolSets(n_teams=len(texts), species=frozenset(species), moves=frozenset(moves))


@functools.lru_cache(maxsize=1)
def pool_sets() -> PoolSets:
    """:class:`PoolSets` of THIS checkout's pool as the loader loads it."""
    from utils.paths import repo_path
    from utils.team_loader import TeamLoader

    return pool_sets_of(TeamLoader(str(repo_path("data", "teams"))).get_all_teams())


@dataclass(frozen=True)
class Wide:
    """One team's verdict: its kind (``None`` = not wide) and every feature that makes it wide."""

    kind: Optional[str]
    new_species: Tuple[str, ...]
    new_moves: Tuple[str, ...]
    rare_state_moves: Tuple[str, ...]

    @property
    def is_wide(self) -> bool:
        return self.kind is not None

    def features(self) -> Dict[str, List[str]]:
        return {"new_species": list(self.new_species), "new_moves": list(self.new_moves),
                "rare_state_moves": list(self.rare_state_moves)}


def classify(text: str, pool: Optional[PoolSets] = None) -> Wide:
    """The :class:`Wide` verdict of a team text against ``pool`` (default: this checkout's, :func:`pool_sets`)."""
    pool = pool_sets() if pool is None else pool
    species, moves = species_and_moves(text)
    new_species = tuple(s for s in species if s not in pool.species)
    new_moves = tuple(m for m in moves if m not in pool.moves)
    rare = tuple(m for m in RARE_STATE_MOVES if m in moves)
    kind = "a" if new_species else "b" if new_moves else "c" if rare else None
    return Wide(kind=kind, new_species=new_species, new_moves=new_moves, rare_state_moves=rare)
