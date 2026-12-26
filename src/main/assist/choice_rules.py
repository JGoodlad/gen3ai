"""Clearly bad choices in a saved game, by rule: what could not work on the Pokemon that was in, as things stood.

No rule is written a second time here. Each comes from the code that already holds it:

* **the position**: the network's input row, which the simulator's own reader wrote and the game file keeps, read back by
  the observation's decoder (:class:`Board`). It is used only when the reader that wrote it had this checkout's layout
  (:func:`layout_moved`) and it agrees with the battle's own request and the add-on's calculation; else the decision is
  reported as not checked.
* **a damaging move** (immunity, an ability that is known, Dream Eater, Damp) and **a Substitute**: the add-on's calculation,
  ``reader_wasm/src/calc.rs`` (the simulator's rules), as the game file saved its answer (``shown.view.calc``).
* **a status move**: the damage operator's tables (``agents.model.damage_tables``: type and ability immunity, an existing
  status) and ``agents.model.move_resolution_rules`` (which move is of which kind), both held to Showdown by their tests;
  whether a clause is in force is ``agents.gen3_data.format_spec``'s to say.
* **what could be chosen**: the battle's own request and the server's own refusals.

"As things stood" is when the choice was made: a target that woke, was cured or switched before the move is not foreseen.
"""
from __future__ import annotations

import base64
import re
import subprocess
from dataclasses import dataclass, field
from functools import lru_cache
from typing import Any, Dict, List, Optional, Set, Tuple

import numpy as np

from main.assist.saved_games import to_id
from utils.paths import repo_path, repo_root

#: A move that fails on the Pokemon that is in is "a bet on a switch" when the network gave the switches it works on this much.
BET_SWITCH_P = 0.25
#: An ability nobody has seen is taken as the one Smogon lists only when it lists (all but) no other.
SURE = 0.995
#: A trapping ability at least this common on their Pokemon makes a "may be trapped" switch a likely trapped one.
LIKELY = 0.5
#: Kinds (``move_resolution_rules.KINDS``) that fail while the target is already in that state, and the state's name in the
#: reading. ``choice_rules_test.py`` holds each pair equal to the one ``move_resolution.move_facts`` applies.
ALREADY: Dict[str, str] = {"taunt": "taunt", "encore": "encore", "disable": "disable", "torment": "torment", "yawn": "yawn", "confuse": "confusion",
                           "trap": "trapped", "attract": "attract", "nightmare": "nightmare", "leechseed": "leechseed"}
#: Kinds Safeguard stops beside the major statuses (the same function).
SAFEGUARDED = ("yawn", "confuse")
#: Damaging moves the calculation leaves on the Pokemon itself although a Substitute is up: they land two turns later.
LATER = ("futuresight", "doomdesire")
STATUS_WORDS = {"BRN": "burned", "PAR": "paralysed", "SLP": "asleep", "FRZ": "frozen", "PSN": "poisoned", "TOX": "badly poisoned"}


def move_key(move: str) -> str:
    """A request's or a token's move as the dex knows it (``return102`` -> ``return``), as ``calc.rs`` ``move_key``."""
    k = to_id(move)
    return re.sub(r"[0-9]+$", "", k) if k.startswith(("hiddenpower", "return", "frustration")) else k


# -- the position ----------------------------------------------------------------------------------------------------------
@dataclass
class Mon:
    species: str
    hp: float                       # percent
    status: str                     # "" or BRN, PAR, SLP, FRZ, PSN, TOX
    types: List[str]
    ability: str                    # an id when it is known (or cannot be another), else ""
    item: str
    active: bool
    rested: bool = False            # asleep by its own Rest
    states: Set[str] = field(default_factory=set)
    boosts: Dict[str, str] = field(default_factory=dict)


@dataclass
class Board:
    ours: List[Mon]
    theirs: List[Mon]
    world: Dict[str, Any]

    @property
    def us(self) -> Optional[Mon]:
        return next((m for m in self.ours if m.active), None)

    @property
    def them(self) -> Optional[Mon]:
        return next((m for m in self.theirs if m.active), None)


@lru_cache(maxsize=1)
def _encoder() -> Any:
    from agents.observation.state_encoder import Gen3ObservationEncoder, load_mappings
    return Gen3ObservationEncoder(load_mappings())


def _ability(said: str) -> str:
    m = re.match(r"^\?\((\w+) p=([0-9.]+)", said)
    if m:
        return m.group(1).lower() if float(m.group(2)) >= SURE else ""
    return "" if said in ("NONE", "ABLY-UNKN") else said.lower()


def read_row(b64: str) -> Board:
    """The row as the reader wrote it, in words. Raises when it is not of this checkout's layout."""
    from agents.observation import constants as C
    enc = _encoder()
    row = np.frombuffer(base64.b64decode(b64), dtype="<f4")
    if row.shape != (enc.get_layout()["total_dim"],):
        raise ValueError(f"a row of {row.size} numbers; this checkout reads {enc.get_layout()['total_dim']}")
    d = enc.describe_vector(row)
    sides: List[List[Mon]] = []
    for team, start in (("our_team", C.OFFSET_OUR_TEAM), ("opp_team", C.OFFSET_OPP_TEAM)):
        slots = [row[start + i * C.POKEMON_FULL_DIM:][:C.POKEMON_VECTOR_DIM] for i in range(C.TEAM_SIZE)]
        slots = [s for s in slots if np.any(s)]                  # (the decoder leaves out the empty ones, in the same order)
        sides.append([Mon(species=m["species"], hp=float(m["hp"].rstrip("%")), status="" if m["status"] == "NONE" else m["status"],
                          types=[t for t in m["types"].split("/") if t != "UNKNOWN"], ability=_ability(m["ability"]),
                          item="" if m["item"] in ("NONE", "ITM-UNKN") or "CONSUMED" in m["item"] else m["item"].lower(), active=bool(m["active"]),
                          rested=bool(s[C.POKEMON_SLEEP_BELIEF_OFFSET] > 0.5)) for m, s in zip(d[team], slots)])
    board = Board(sides[0], sides[1], d["world"])
    for mon, ctx in ((board.us, d["our_active"]), (board.them, d["opp_active"])):
        if mon is not None:
            mon.states = {v.split("=")[0] for v in ctx["volatiles"]}
            mon.boosts = ctx["boosts"]
    return board


LAYOUT = "src/rust_sim/src/encoder/layout.rs"               # every column of the row the reader writes, by position


def _code(rust: str) -> str:
    return re.sub(r"\s+", " ", re.sub(r"//.*", "", rust))


@lru_cache(maxsize=None)
def _layout_at(commit: str) -> Optional[str]:
    """The row's layout as that commit has it (its comments left out), or None when this repo does not hold the commit."""
    if not re.fullmatch(r"[0-9a-f]{40}", commit):
        return None
    r = subprocess.run(["git", "-C", str(repo_root()), "show", f"{commit}:{LAYOUT}"], capture_output=True, text=True)
    return _code(r.stdout) if r.returncode == 0 else None


def layout_moved(heads: List[Dict[str, Any]]) -> Optional[str]:
    """Why this game's rows may not be read with this checkout's layout, or None. A game names the commit of the reader that
    wrote its rows (the box's, or the one packed in the add-on); a reorder of columns shows nowhere else."""
    now = _code(repo_path(*LAYOUT.split("/")).read_text())
    for h in heads:
        versions = h.get("versions") or {}
        box, own = versions.get("box_reader_build"), versions.get("commit")
        wrote, other = (own, box) if h.get("backend") == "browser" else (box, own)
        then = _layout_at(str(wrote))
        if then is None:
            return "the layout of its saved rows is not known (this repo does not hold the commit of the reader that wrote them)"
        if then != now or (_layout_at(str(other)) or now) != now:     # (the other one too: it may have stood in)
            return "the layout of the row has changed since this game was saved"
    return None


def _condition(c: str) -> Tuple[float, str]:
    hp, _, status = c.partition(" ")
    if status == "fnt" or hp == "0":
        return 0.0, ""
    now, _, full = hp.partition("/")
    return 100.0 * float(now) / float(full or 100), status.upper()


def why_not_trusted(board: Board, request: Dict[str, Any], calc: Optional[Dict[str, Any]]) -> Optional[str]:
    """Why the row is not this position, or None. What it says is held against the battle's own request and the add-on's calculation."""
    asked = sorted((to_id(m["details"].split(",")[0]), bool(m.get("active")), *_condition(m["condition"])) for m in request.get("side", {}).get("pokemon", []))
    read = sorted((to_id(m.species), m.active, m.hp, m.status) for m in board.ours)
    if len(asked) != len(read) or any(a[0] != b[0] or a[1] != b[1] or abs(a[2] - b[2]) > 0.2 or (b[2] > 0 and a[3] != b[3]) for a, b in zip(asked, read)):
        return "our team in the saved row is not the one in the battle's request"
    theirs = next((m for m in (calc or {}).get("them", []) if m.get("active")), None)
    foe = board.them
    if theirs is not None:
        if foe is None or to_id(foe.species) != to_id(theirs["id"]) or abs(foe.hp - theirs["hp_pct"]) > 0.2 \
                or (foe.hp > 0 and foe.status.lower() != (theirs.get("status") or "")):
            return "their Pokemon in the saved row is not the one the add-on's calculation read"
    return None


# -- the rules -------------------------------------------------------------------------------------------------------------
@lru_cache(maxsize=1)
def _tables() -> Dict[str, Any]:
    from agents.model.damage_tables import build_status_landing
    from agents.observation.constants import VOCAB_ABILITIES, VOCAB_MOVES, VOCAB_SPECIES
    return build_status_landing(VOCAB_MOVES, VOCAB_SPECIES, VOCAB_ABILITIES)


def _kinds(mid: str) -> Set[str]:
    from agents.model.move_resolution_rules import KINDS
    return {k for k, ids in KINDS.items() if mid in ids}


def _type_multiplier(attack: str, types: List[str]) -> float:
    from agents.enums import PokemonType
    from agents.gen3_mechanics import effective_multiplier_by_types
    t = [PokemonType[x] for x in types if x in PokemonType.__members__]
    return effective_multiplier_by_types(PokemonType[attack], t[0], t[1] if len(t) > 1 else None) if t else 1.0


def status_move_stopped(mid: str, target: Mon, board: Board) -> Optional[str]:
    """Why this status move does nothing to this Pokemon of theirs, or None (also for a move that is not aimed at them).
    The Substitute is not asked about here: the calculation answers it for the Pokemon that is in."""
    from agents.gen3_data import abilities, format_spec, moves
    from agents.model.move_resolution_rules import FOE_TARGETS, STATUS_TYPE_IMMUNITY
    from agents.observation.types import TypeEncoder
    md = moves.get(mid)
    if md is None or md.is_dex_damaging or md.target not in FOE_TARGETS:
        return None
    t, kinds, name = _tables(), _kinds(mid), target.species.capitalize()
    if bool(t["MOVE_INFLICTS_STATUS"][md.num]):
        for ty in target.types:
            if bool(t["MOVE_STATUS_TYPE_IMMUNE"][md.num, TypeEncoder.TYPE_TO_IDX[ty]]):
                return f"{name} is immune (its {ty.capitalize()} type)"
        if mid in STATUS_TYPE_IMMUNITY and _type_multiplier(md.type.name, target.types) == 0:
            return f"{name} is immune (its type)"
        if bool(t["MOVE_BLOCKED_IF_STATUSED"][md.num]) and target.status:
            return f"{name} was already {STATUS_WORDS[target.status]}"
        ab = abilities.get(target.ability) if target.ability else None
        if ab is not None and bool(t["ABILITY_STATUS_BLOCK"][ab.num, int(t["MOVE_STATUS_CAT"][md.num])]):
            return f"{name}'s ability ({ab.name}) stops it"
        if bool(t["MOVE_IS_SLEEP"][md.num]) and format_spec.sleep_clause_mod() \
                and any(m.status == "SLP" and m.hp > 0 and not m.rested for m in board.theirs):
            return "Sleep Clause: one of their Pokemon was already asleep"
    major = bool(t["MOVE_BLOCKED_IF_STATUSED"][md.num])
    if board.world["opp_safeguard"] and (major or kinds & set(SAFEGUARDED)):
        return "their Safeguard was up"
    for k in sorted(kinds & set(ALREADY)):
        if ALREADY[k] in target.states:
            return f"{name} was already affected by it ({ALREADY[k]})"
    if "nightmare" in kinds and target.status != "SLP":
        return f"{name} was not asleep"
    return None


def _answer(calc: Dict[str, Any], species: Optional[str], mid: str) -> Optional[Dict[str, Any]]:
    """The calculation's answer for our move into one of their Pokemon (None: the one that is in)."""
    out = next((o for o in calc.get("out") or [] if (o.get("active") if species is None else to_id(o["to"]) == species)), None)
    return next((m for m in out["moves"] if move_key(m["id"]) == mid), None) if out else None


def _does_nothing(m: Dict[str, Any]) -> Optional[str]:
    """Why the calculation says the move does nothing, when it says so on every likely set (it may assume an ability)."""
    if m["kind"] == "blocked":
        return f"stopped by {m['why']}"
    if (m.get("range") or {}).get("pct", [0, 0])[1] > 0:
        return None
    # (Endeavor's reason, that they have no more HP than we do, is one a hit before it can change)
    if m["kind"] == "immune" or (m["kind"] == "fails" and move_key(m["id"]) != "endeavor"):
        return f"no effect ({m['why']})" if m["kind"] == "immune" else f"it fails: {m['why']}"
    return None


def works_on_switch(mid: str, species: str, calc: Dict[str, Any], board: Board) -> bool:
    """Whether the move does something to that Pokemon of theirs once it is in."""
    from agents.gen3_data import moves
    from agents.gen3_data import species as dex
    md, sd = moves.get(mid), dex.get(species)
    mon = next((m for m in board.theirs if to_id(m.species) == species), None) or \
        (Mon(species, 100.0, "", list(sd.types), "", "", False) if sd is not None else None)
    if md is None or mon is None:
        return False
    if not md.is_dex_damaging:
        return status_move_stopped(mid, mon, board) is None
    m = _answer(calc, species, mid)
    return _does_nothing(m) is None if m is not None else _type_multiplier(md.type.name, mon.types) > 0


def not_usable(mid: str, request: Dict[str, Any], board: Optional[Board]) -> Optional[str]:
    """Why the request did not allow this move, or None."""
    mv = next((m for m in (request.get("active") or [{}])[0].get("moves", []) if move_key(m["id"]) == mid), None)
    if mv is None or not (mv.get("disabled") or mv.get("pp") == 0):
        return None
    if mv.get("pp") == 0:
        return "it could not be used: no PP left"
    from agents.gen3_data import moves
    us, md = board.us if board else None, moves.get(mid)
    why = []
    if us is not None:
        status = md is not None and not md.is_dex_damaging
        why = [w for s, w in (("taunt", "Taunt"), ("encore", "Encore"), ("disable", "Disable"), ("torment", "Torment"), ("imprison", "Imprison"))
               if s in us.states and (s != "taunt" or status)]
        if not why and us.item == "choiceband":
            why = ["the Choice Band's lock"]
    return f"it could not be used: {' and '.join(why) or 'the battle had it disabled'}"


def likely_trapped(request: Dict[str, Any], board: Optional[Board]) -> Optional[str]:
    """Why a switch would (likely) have been refused, or None. The simulator itself decides that a Pokemon MAY be trapped
    (``maybeTrapped``: our type and ability are in that); how likely it is depends on their ability, which nobody has seen."""
    act = (request.get("active") or [{}])[0]
    if act.get("trapped"):
        return "it was trapped: the battle allowed no switch"
    them = board.them if board else None
    if not act.get("maybeTrapped") or them is None:
        return None
    from agents.gen3_data import priors
    from agents.model.damage_tables import _TRAP_ABILITY_IDS
    p = float(them.ability in _TRAP_ABILITY_IDS) if them.ability else sum(float(q) for a, q in (priors.ability(to_id(them.species)) or {}).items() if a in _TRAP_ABILITY_IDS)
    return f"it was likely trapped ({them.species.capitalize()} has a trapping ability {p:.0%} of the time)" if p >= LIKELY else None


def judge(token: str, d: Dict[str, Any], board: Optional[Board]) -> Optional[Dict[str, Any]]:
    """What is wrong with one choice at one decision (``games.decisions``' record), or None: ``{"rule", "why", "bet"}``."""
    kind, _, name = token.partition(" ")
    request, calc = d["_request"], d["_calc"]
    if kind == "switch":
        # (a switch that went through shows that nothing trapped us, whatever was likely)
        gone = (d["seen"] and str(d["choice"]).startswith("switch ")) or str(d["inferred"]).startswith("switch ")
        why = None if d["forced"] or gone else likely_trapped(request, board)
        return {"rule": "trapped switch", "why": why, "bet": None} if why else None
    if kind != "move" or d["forced"]:
        return None
    mid = move_key(name)
    why = not_usable(mid, request, board)
    if why:
        return {"rule": "a move that could not be used", "why": why, "bet": None}
    if board is None or board.them is None or calc is None:
        return None
    m = _answer(calc, None, mid)
    if m is not None and "substitute" in board.them.states and not m.get("sub") and mid not in LATER and ((m.get("ko") or {}).get("one") or 0) > 0:
        return {"rule": "a KO shown through a Substitute", "why": "the panel gave it a KO, and their Substitute was up", "bet": None}
    why = (_does_nothing(m) if m is not None else None) or status_move_stopped(mid, board.them, board)
    if why is None:
        return None
    onto = [i for i in d["_intent"] if i["kind"] == "switch" and works_on_switch(mid, i["id"], calc, board)]
    p = sum(i["p"] for i in onto)
    bet = f"they were given {p:.0%} to switch to one it works on ({', '.join(i['label'].replace('Switch to ', '') for i in onto[:3])})" if p >= BET_SWITCH_P else None
    return {"rule": "no effect on the Pokemon that was in", "why": why, "bet": bet}


def shown_through_our_substitute(d: Dict[str, Any], board: Optional[Board]) -> List[str]:
    """Moves of theirs the panel gave a KO on us while our own Substitute was up."""
    if board is None or board.us is None or "substitute" not in board.us.states or d["_calc"] is None:
        return []
    into: Dict[str, Any] = next((o for o in d["_calc"].get("in") or [] if o.get("active")), {"moves": []})
    return [m["name"] for m in into["moves"] if not m.get("sub") and move_key(m["id"]) not in LATER and ((m.get("ko") or {}).get("one") or 0) > 0]
