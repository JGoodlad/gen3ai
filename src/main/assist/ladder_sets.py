"""THE LADDER SET TABLE, as the box's service answers it: an opposing Pokemon's species and the moves it has shown ->
the share of each move it has not shown, counted from whole sets seen in rated public games.

Pure: the standard library, numpy and the ``agents.gen3_data`` facade (no torch, no model). The file
(``data/ladder_sets_v1.json``) is the SET-BELIEF test's own table (Stage B, builder ``ladder_pure.build_ladder_table``
on the insights branch); it is checked against :data:`SHA256` when it is loaded, and a file that differs is refused.

The rule (``LadderTable.prob`` of the reference), for a move B the species can learn and has not shown, S its shown
moves (a typed Hidden Power is the one id ``hiddenpower``):

* n(S) = the summed counts of the species' sets that hold every move of S; n(S, B) = of those, the ones that hold B;
* the TABLE: P(B) = (n(S, B) + a * usage(B)) / (n(S) + a) when the species is in the file and n(S) >= ``min_shown``;
* otherwise the USAGE PRIOR: P(B) = usage(B), also for a species with no table;
* with fewer than :data:`TABLE_FROM_SHOWN` shown moves (nothing shown: the coordinator's ruling of 2026-12-25) the
  answer is the usage prior too; :meth:`LadderSets.table_prob` keeps the table's own arithmetic for that case.

usage(B) is the network's own move prior (``belief_tables.build_move_prior_logits`` -> ``MoveBelief.move_prior_probs``),
rebuilt here from the same facade reads without torch: Smogon's share of the move for the species (typed Hidden Powers
summed into ``hiddenpower``), the floor :data:`PRIOR_FLOOR` for a move it can learn with no recorded usage, and
:data:`ILLEGAL` (never answered) for one it cannot learn or the format bans. ``ladder_sets_test`` holds the two equal.
"""
from __future__ import annotations

import hashlib
import json
from pathlib import Path
from typing import Any, Dict, Iterable, List, Optional, Sequence, Tuple

import numpy as np

#: The one file this service answers from, and its sha256 (the hand-over of 2026-12-25). Any other bytes are refused.
DATA = Path(__file__).resolve().parent / "data" / "ladder_sets_v1.json"
SHA256 = "50fdbec2990cac21b7ee592b6437e2ce04e79115415f66ead7d1d24eeb93373c"
#: The least number of shown moves at which the table answers: with fewer, the usage prior (ruling of 2026-12-25).
TABLE_FROM_SHOWN = 1
#: The move prior's floor for a learnable move with no recorded usage, and its value for an impossible one: those of
#: ``belief_tables`` (``_PRIOR_FLOOR``, ``_ILLEGAL_PROB``; the production config's ``move_candidate_floor`` is 0.02).
PRIOR_FLOOR = 0.02
ILLEGAL = 1e-6
HIDDEN_POWER = "hiddenpower"
#: The words the add-on draws for each answer's source live in ``extension/numbers.js``; these are the source codes.
SOURCES = ("ladder", "usage")


class LadderSetsError(ValueError):
    """The table file is missing, is not the one this service was built for, or is shaped otherwise. The message names
    the file, never its path (``/v1/hello`` repeats it)."""


def fold(move_id: str) -> str:
    """A move id as the table keys it: every Hidden Power, typed or not, is ``hiddenpower``."""
    return HIDDEN_POWER if move_id.startswith(HIDDEN_POWER) else move_id


def _f32_round_trip(p: float) -> float:
    """``sigmoid(logit(p))`` through float32, as ``move_prior_probs`` is made (float32 logits, float32 sigmoid)."""
    x = np.float32(np.log(p / (1.0 - p)))
    return float(np.float32(1.0) / (np.float32(1.0) + np.exp(-x, dtype=np.float32)))


class UsagePrior:
    """The network's own move prior, per species: ``{move id: usage}`` over the moves the species can learn (Hidden
    Power once, as ``hiddenpower``). Built from ``agents.gen3_data`` on first use of a species and kept."""

    def __init__(self) -> None:
        from agents import gen3_data
        from agents.gen3_data import format_spec
        self._d = gen3_data
        spec = format_spec.active()
        self._banned = frozenset(fold(m) for m in spec.banned_moves)
        self._banned_for = {sid: frozenset(fold(m) for m in mids) for sid, mids in spec.species_move_bans().items()}
        self._base = {}
        for sid in gen3_data.species.base_form_ids():
            sd = gen3_data.species.get(sid)
            if sd is not None:
                self._base[int(sd.num)] = sid
        self._rows: Dict[str, Dict[str, float]] = {}

    def base_id(self, species: str) -> Optional[str]:
        """The base form's id of a species id (formes share their base's row), or None for an unknown species."""
        sd = self._d.species.get(species)
        return None if sd is None else self._base.get(int(sd.num))

    def row(self, species: str) -> Dict[str, float]:
        """``{move id: usage}`` for the species (empty for an unknown species or one with no learnset: the prior is then
        flat and says nothing the add-on could draw)."""
        sid = self.base_id(species)
        if sid is None:
            return {}
        if sid not in self._rows:
            self._rows[sid] = self._build(sid)
        return self._rows[sid]

    def _build(self, sid: str) -> Dict[str, float]:
        d = self._d
        legal = d.learnset.get_legal_moves(sid)
        if legal is None:
            return {}
        row: Dict[str, float] = {}
        for mid in legal:
            if d.moves.get(mid) is not None:
                row[fold(mid)] = PRIOR_FLOOR
        usage: Dict[str, float] = {}
        for mid, p in d.priors.moves(sid).items():
            if d.moves.get(mid) is not None:
                usage[fold(mid)] = usage.get(fold(mid), 0.0) + float(p)
        for key, u in usage.items():
            if u > row.get(key, ILLEGAL):
                row[key] = u
        for key in self._banned | self._banned_for.get(sid, frozenset()):
            row.pop(key, None)
        return {k: _f32_round_trip(min(max(v, ILLEGAL), 1.0 - ILLEGAL)) for k, v in row.items()}


class LadderSets:
    """The table file, loaded and hash-checked once, and the answer for one Pokemon."""

    def __init__(self, path: Path = DATA, *, expect_sha256: str = SHA256, prior: Optional[UsagePrior] = None) -> None:
        try:
            raw = Path(path).read_bytes()
        except OSError as exc:
            raise LadderSetsError(f"the ladder sets table {Path(path).name} cannot be read: {exc.strerror or exc}") from None
        got = hashlib.sha256(raw).hexdigest()
        if got != expect_sha256:
            raise LadderSetsError(f"the ladder sets table {Path(path).name} is not the one this service was built for: sha256 {got}, "
                                  f"expected {expect_sha256}")
        doc = json.loads(raw)
        try:
            self.v = int(doc["v"])
            self.a = float(doc["a"])
            self.min_shown = int(doc["min_shown"])
            self.cut_off = str(doc["cut_off"])
            self.days = [str(x) for x in doc["days"]]
            species = doc["species"]
            self._sets: Dict[str, List[Tuple[frozenset, int]]] = {
                sp: [(frozenset(mv), int(w)) for mv, w in rec["sets"]] for sp, rec in species.items()}
        except (KeyError, TypeError, ValueError) as exc:
            raise LadderSetsError(f"the ladder sets table {Path(path).name} is shaped otherwise: {exc}") from None
        self.sha256 = got
        self.prior = prior or UsagePrior()
        self._by_base = {}
        for sp in self._sets:
            base = self.prior.base_id(sp)
            self._by_base[base or sp] = sp

    def about(self) -> Dict[str, Any]:
        """What ``/v1/hello`` says of the table."""
        return {"v": self.v, "sha256": self.sha256, "cut_off": self.cut_off, "days": self.days, "species": len(self._sets),
                "min_shown": self.min_shown, "from_shown": TABLE_FROM_SHOWN}

    def _key(self, species: str) -> Optional[str]:
        return self._by_base.get(self.prior.base_id(species) or species)

    def counts(self, species: str, shown: Iterable[str]) -> Tuple[int, Dict[str, int]]:
        """(n(S), {B: n(S, B)}) over the species' sets; (0, {}) for a species with no table."""
        key = self._key(species)
        s = {fold(m) for m in shown}
        n, by = 0, {}
        for mv, w in self._sets.get(key, []) if key else []:
            if s <= mv:
                n += w
                for m in mv:
                    by[m] = by.get(m, 0) + w
        return n, by

    def table_prob(self, species: str, shown: Sequence[str]) -> Optional[Dict[str, float]]:
        """The table's own arithmetic for every learnable move not in S (``LadderTable.prob``), whatever the number of
        shown moves; None where the table does not condition (no table for the species, or n(S) < min_shown)."""
        n, by = self.counts(species, shown)
        if not self._key(species) or n < self.min_shown:
            return None
        s = {fold(m) for m in shown}
        return {b: (by.get(b, 0) + self.a * u) / (n + self.a) for b, u in self.prior.row(species).items() if b not in s}

    def answer(self, species: str, shown: Sequence[str]) -> Dict[str, Any]:
        """``{species, source, why, n, moves: [[id, p], ...]}`` for one Pokemon, the likeliest first. ``source``:
        ``ladder`` (the table answered) or ``usage`` (the prior: ``why`` is ``none_shown``, ``no_table`` or
        ``few_sets``). ``n``: n(S), the sets that hold the shown moves (null without a table)."""
        s = sorted({fold(m) for m in shown})
        key = self._key(species)
        n = self.counts(species, s)[0] if key else None
        got = self.table_prob(species, s) if len(s) >= TABLE_FROM_SHOWN else None
        if got is not None:
            source, why = "ladder", None
        else:
            got = {b: u for b, u in self.prior.row(species).items() if b not in set(s)}
            source = "usage"
            why = "none_shown" if len(s) < TABLE_FROM_SHOWN else "no_table" if not key else "few_sets"
        moves = sorted(([b, round(p, 6)] for b, p in got.items()), key=lambda x: (-x[1], x[0]))
        return {"species": species, "source": source, "why": why, "n": n, "moves": moves}


_ID = frozenset("abcdefghijklmnopqrstuvwxyz0123456789")
PLACES = ("public", "demo", "local", "other")


def sets_route(table: Optional[LadderSets], test_flag: bool, body: Dict[str, Any]) -> Dict[str, Any]:
    """``/v1/sets``: ``{"where": place, "mons": [{"species": id, "shown": [ids]}, ...]}`` -> ``{"sets": [answer|null]}``,
    one for each Pokemon asked, in order. The table answers only for a game on the public server (``where`` is
    ``public``: page and game connection both on Showdown's own hosts, as the add-on's ``placeOf`` decides), or for any
    game when the service was started with ``--set-table-for-test-servers`` (each such answer says ``test_flag: true``).
    Elsewhere every answer is null: the add-on keeps the network's belief there. Ids are checked (a-z, 0-9) and nothing
    in the request reaches a file."""
    from main.assist.service import ApiError
    if table is None:
        raise ApiError(503, "no_table", "this box has no ladder sets table")
    where, mons = body.get("where"), body.get("mons")
    if where not in PLACES or not isinstance(mons, list) or len(mons) > 6:
        raise ApiError(400, "bad_request", "'where' must be a place and 'mons' a list of at most six Pokemon")
    out: List[Optional[Dict[str, Any]]] = []
    for m in mons:
        sp, shown = (m.get("species"), m.get("shown")) if isinstance(m, dict) else (None, None)
        if (not isinstance(sp, str) or not 0 < len(sp) <= 40 or not set(sp) <= _ID or not isinstance(shown, list) or len(shown) > 4
                or not all(isinstance(x, str) and 0 < len(x) <= 40 and set(x) <= _ID for x in shown)):
            raise ApiError(400, "bad_request", "a Pokemon is {'species': id, 'shown': [at most four move ids]}")
        if where != "public" and not test_flag:
            out.append(None)
            continue
        a = table.answer(sp, shown)
        if where != "public":
            a["test_flag"] = True
        out.append(a)
    return {"sets": out}
