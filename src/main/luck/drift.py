"""LINES THE PUBLIC SERVER WRITES OTHERWISE THAN THE PINNED SIMULATOR, PUT BACK IN THE PIN'S FORM
(``designs/tools/luck_tracker.md`` §8.2).

The public site runs Showdown master; our simulator is the pin. The states the tracker re-rolls from are found by a
replay that compares every line byte for byte, so a line master only SPELLS differently must be put back in the
pin's spelling first. This module holds those spellings and nothing else: each entry is a message-only change (the
battle is the same), found by the reader-drift review of master against the pin. A change of
RULES (Encore's length, White Herb's timing, a knocked-off Pokemon taking a new item) is not here and cannot be: the
pinned simulator plays the other rule, the replay stops at that line, and the tracker names it and leaves the rest
out.

A wrong entry cannot produce a wrong answer: the matcher would fail on the rewritten line, and the game would stop
there, named.

TWO ENTRIES NEED A FACT THE LINES DO NOT SHOW, a Speed order. The first is the order of the two leads' abilities
before turn 1. Master announces them by ability (a weather ability, then Intimidate, then Trace:
``onSwitchInPriority`` in its ``data/mods/gen3/abilities.ts``, read at 54ec6f0 of 2026-12-24); the pin gives none of
them a priority and announces them in SPEED order. A weather ability and an Intimidate do not touch each other, so the
order is spelling; but the pin's order needs the two Speeds, and the opponent's is hidden. The Intimidate lines are
moved before the weather line only when the Intimidator is faster for EVERY set the hidden-sets builder can draw (a
Speed IV of 30 or 31, any EVs, any nature, no item that changes Speed; the viewer's own lead by its exact Speed when
the caller knows it), and left where they are when it is slower for every such set (the pin prints master's order). In
between, and on a tie, nothing is rewritten and the game stops at that line, named: a guess would quietly bend the
sampled sets.

The second is TWO FAINTED POKEMON REPLACED AT ONCE (upstream 437926906, 2026-10-17). Master lets the first entrant
take its Spikes and set its weather BEFORE the second switch line, then announces Pressure (seen by its own side
alone), Intimidate and Trace in that order; the pin prints both switch lines first, then everything of the faster
entrant, then everything of the slower. Each entrant's lines touch only itself or the other's Attack, so where both
rules let all of them happen the order is spelling. :func:`_replaced_at_once` puts it back: with lines of one entrant
only, the order needs no Speed; with lines of both, it needs one of them faster for every set, as above (the condition
on the switch line and a possible Speed-doubling ability in rain or sun are counted in; a Quick Claw's early entry is
not, and the replay's dice draw it either way). It is NOT spelling, and nothing is touched, when an entrant dies on
Spikes (the pin cancels the other's pending Spikes and ability, master replaces the dead one before the other comes
in) or when both can set the weather (another weather can stay).
"""
from __future__ import annotations

import re
from typing import Dict, List, Optional, Sequence, Tuple

KNOCK_OFF_HINT = "|-hint|In Gens 3-4, Knock Off only makes the target's item unusable; it cannot obtain a new item."
PURSUIT_HINT = "|-hint|Previously chosen switches continue in Gen 2-4 after a Pursuit target faints."
SLEEP_CLAUSE_MASTER = ("|-hint|Sleep Clause Mod prevents players from putting more than one of their opponent's "
                       "Pokemon to sleep at a time")
SLEEP_CLAUSE_PIN = SLEEP_CLAUSE_MASTER.replace("Pokemon to sleep", "Pokémon to sleep")


#: the weather abilities master announces first among the leads
LEAD_WEATHER = ("Sand Stream", "Drizzle", "Drought")
#: the species that have one of them
WEATHER_SETTERS = frozenset({"tyranitar", "kyogre", "groudon"})
#: the abilities a Trace may copy and still print one line only
_TRACE_ACTS = frozenset(LEAD_WEATHER) | {"Intimidate", "Air Lock", "Cloud Nine", "Forecast", "Trace"}
#: the lines an Intimidate prints after its ``-ability`` line
_INTIMIDATE_AFTER = ("|-unboost|", "|-fail|", "|-immune|")
_LEVEL = re.compile(r", L(\d+)")


def _species_id(details: str) -> str:
    return "".join(c for c in details.split(",")[0].lower() if c.isalnum())


def speed_range(details: str) -> Tuple[int, int]:
    """``(lowest, highest)`` Speed of the Pokemon a switch line's details name, over what the hidden-sets builder can
    draw: a Speed IV of 30 or 31, EVs 0 to 252, any nature (module docstring)."""
    from agents.gen3_data import species

    name = details.split(",")[0]
    d = species.get(_species_id(details))
    if d is None or "spe" not in d.base_stats:
        raise KeyError(f"no base Speed for {name!r}")
    m = _LEVEL.search(details)
    level = int(m.group(1)) if m else 100
    base = d.base_stats["spe"]
    lo = ((2 * base + 30) * level // 100 + 5) * 9 // 10
    hi = ((2 * base + 31 + 63) * level // 100 + 5) * 11 // 10
    return lo, hi


def _speeds(switch_line: str, own: Dict[str, int], weather: str = "none") -> Tuple[int, int]:
    """:func:`speed_range` of the Pokemon a switch line brings in, exact for one in ``own``, with what the line and the
    weather add to it: a quarter when it is paralysed (either rounding), up to double in rain or sun."""
    p = switch_line.split("|")
    lo, hi = (own[k],) * 2 if (k := _ident(p[2])) in own else speed_range(p[3])
    if len(p) > 4 and p[4].endswith(" par"):
        lo, hi = lo // 4, hi // 4 + 1
    return lo, hi * 2 if weather in ("RainDance", "SunnyDay") else hi


def _ident(position: str) -> str:
    """``p1a: Nick`` as a request names it: ``p1: Nick``."""
    return position[:2] + position[3:]


def _lead_abilities(out: List[str], own: Dict[str, int]) -> Optional[str]:
    """Put a lead Intimidate before a lead weather ability where the pin surely does (module docstring), in place.
    Returns the rewrite's name, ``None`` when the block is not that pair or the pin prints master's order, and
    ``"lead_ability_order_unknown"`` when the pin's order cannot be told from the lines (nothing is rewritten)."""
    end = next((i for i, ln in enumerate(out) if ln.startswith("|turn|")), None)
    start = next((i for i, ln in enumerate(out) if ln == "|start"), None)
    if end is None or start is None or not out[end] == "|turn|1":
        return None
    leads: Dict[str, str] = {}
    w = None
    for i in range(start + 1, end):
        p = out[i].split("|")
        if p[1] == "switch" and len(p) > 3:
            leads[p[2][:2]] = out[i]
        elif p[1] == "-weather" and w is None and any(f"|[from] ability: {a}|" in out[i] for a in LEAD_WEATHER):
            w = i
    if w is None or len(leads) != 2 or w + 1 >= end:
        return None
    p = out[w + 1].split("|")
    if not (len(p) > 4 and p[1] == "-ability" and p[3] == "Intimidate"):
        return None
    if not all(ln.startswith(_INTIMIDATE_AFTER) for ln in out[w + 2:end]):
        return None
    setter = out[w].rsplit("|[of] ", 1)[1][:2]
    intimidator = p[2][:2]
    if setter == intimidator or setter not in leads or intimidator not in leads:
        return None

    (s_lo, s_hi), (i_lo, i_hi) = _speeds(leads[setter], own), _speeds(leads[intimidator], own)
    if i_hi < s_lo:
        return None                                  # the setter is faster for sure: the pin prints master's order
    if not i_lo > s_hi:
        return "lead_ability_order_unknown"
    out[w:end] = out[w + 1:end] + [out[w]]
    return "lead_ability_order"


def _entry_line(ln: str) -> Optional[Tuple[str, int]]:
    """``(side, master's phase)`` of a line an entrant prints on coming in: 0 Spikes and weather, 1 Pressure,
    2 Intimidate, 3 Trace. ``None`` for any other line."""
    p = ln.split("|")
    if len(p) < 4:
        return None
    if p[1] == "-damage" and p[-1] == "[from] Spikes":
        return p[2][:2], 0
    if p[1] == "-weather" and any(p[3] == f"[from] ability: {a}" for a in LEAD_WEATHER):
        return p[-1][len("[of] "):][:2], 0
    if p[1] == "-ability":
        if p[3:] == ["Intimidate", "boost"]:
            return p[2][:2], 2
        if "[from] ability: Trace" in p and p[3] not in _TRACE_ACTS:
            return p[2][:2], 3
        if p[-1] == "[silent]":
            return p[2][:2], 1
    return None


def _replaced_at_once(out: List[str], i: int, own: Dict[str, int], weather: str) -> Optional[str]:
    """Two fainted Pokemon replaced at once, the first of the two switch lines at ``i``: every line of the faster
    entrant, then every line of the slower, after both switch lines (module docstring), in place. Returns the
    rewrite's name, ``"double_replacement_order_unknown"`` / ``"double_replacement_rules"`` where it must leave the
    block alone, and ``None`` where the pin prints the same or there is nothing to tell."""
    a = out[i].split("|")[2][:2]
    j = i + 1
    while j < len(out) and _entry_line(out[j]) == (a, 0):
        j += 1
    early = j > i + 1                                       # only master prints anything between the two switches
    if j < len(out) and early and out[j].startswith("|faint|"):
        return "double_replacement_rules"                   # replaced again before the second came in
    if j >= len(out) or not out[j].startswith("|switch|") or out[j].split("|")[2][:2] == a:
        return "double_replacement_order_unknown" if early and j < len(out) else None
    blocks: Dict[str, List[str]] = {a: out[i + 1:j], out[j].split("|")[2][:2]: []}
    phases: List[int] = []
    side, k = a, j + 1
    while k < len(out):
        e = _entry_line(out[k])
        if e is not None:
            side = e[0]
            if e == (a, 0):
                return None                                 # the pin's form: master has it before the second switch
            phases.append(e[1])
        elif not (out[k].startswith(_INTIMIDATE_AFTER) and out[k - 1].endswith("|Intimidate|boost")):
            break
        blocks[side].append(out[k])
        k += 1
    if not early and (phases != sorted(phases) or len(set(phases)) < 2):
        return None                                         # the pin's form, or one both print the same
    lines = [ln for b in blocks.values() for ln in b]
    if any("|0 fnt|" in ln for ln in lines):
        return "double_replacement_rules" if early else None
    if early and any(ln.startswith("|-weather|") for ln in lines) and all(
            _species_id(out[x].split("|")[3]) in WEATHER_SETTERS for x in (i, j)):
        return "double_replacement_rules"
    first, second = blocks
    if all(blocks.values()):
        (a_lo, a_hi), (b_lo, b_hi) = _speeds(out[i], own, weather), _speeds(out[j], own, weather)
        if not (a_lo > b_hi or b_lo > a_hi):
            return "double_replacement_order_unknown"
        if b_lo > a_hi:
            first, second = second, first
    block = [out[j]] + blocks[first] + blocks[second]
    if block == out[i + 1:k]:
        return None
    if k < len(out) and not (out[k] in ("|", "|upkeep") or out[k].startswith(("|turn|", "|request|", "|t:|"))):
        return "double_replacement_order_unknown"           # a line this entry does not know belongs to one of them
    out[i + 1:k] = block
    return "double_replacement_order"


def _double_replacements(out: List[str], own: Dict[str, int]) -> List[str]:
    """:func:`_replaced_at_once` at every place both sides' Pokemon had fainted, up to the first the rules part at."""
    alive = {"p1": True, "p2": True}
    weather = "none"
    names: List[str] = []
    for i in range(len(out)):
        p = out[i].split("|")
        if len(p) < 3:
            continue
        if p[1] == "-weather":
            weather = p[2]
        elif p[1] == "faint":
            alive[p[2][:2]] = False
        elif p[1] in ("switch", "drag"):
            if p[1] == "switch" and not any(alive.values()):
                name = _replaced_at_once(out, i, own, weather)
                if name is not None:
                    names.append(name)
                if name == "double_replacement_rules":
                    break
            alive[p[2][:2]] = True
    return names


def notes(used: Dict[str, int]) -> List[str]:
    """What a report says of :func:`to_pin`'s counts: what was left alone, and why, then what was rewritten."""
    out = [text for k, text in LEFT_ALONE.items() if used.get(k)]
    done = [f"{k} x{v}" for k, v in sorted(used.items()) if k not in LEFT_ALONE]
    if done:
        out.append("lines the public server spells otherwise than the pinned simulator were put back in its form: "
                   + ", ".join(done))
    return out


#: the counts of blocks left as they were, and what a report says of each
LEFT_ALONE: Dict[str, str] = {
    "lead_ability_order_unknown":
        "the two leads' abilities are announced in an order the pinned simulator may not print (it goes by Speed, and "
        "the opponent's is hidden): if no full state reproduces the first lines, that is why",
    "double_replacement_order_unknown":
        "two fainted Pokemon were replaced at once and what happened to them on coming in is printed in an order the "
        "pinned simulator may not print (it goes by Speed, and the opponent's is hidden): if the analysis stops at "
        "that turn, that is why",
    "double_replacement_rules":
        "two fainted Pokemon were replaced at once, and one died on Spikes or both set the weather: the public "
        "server's newer rules play that otherwise than the pinned simulator, so the analysis stops at that turn",
}


def to_pin(lines: Sequence[str], own: Optional[Dict[str, int]] = None) -> Tuple[List[str], Dict[str, int]]:
    """``(lines in the pin's form, how many times each rewrite applied)``. ``own``: the exact Speed of each of the
    viewer's Pokemon by the name a request gives it (``p1: Nick``), when known (a saved game's first request).

    * ``knock_off_hint``: the pin prints a hint after a Knock Off removes an item; master does not.
    * ``recoil_of``: the pin's recoil line names the Pokemon that was hit (``[of]``); master's lost it.
    * ``called_move_tag``: master names a calling move in full (``[from] move: Sleep Talk``); the pin writes
      ``[from] Sleep Talk``.
    * ``sleep_clause_hint``: master spells "Pokemon" where the pin spells "Pokémon".
    * ``pursuit_hint_order``: master prints the Pursuit hint after the faint line; the pin prints it before.
    * ``lead_ability_order``: a lead's Intimidate goes before the other lead's weather ability where the pin surely
      announces it first (module docstring); ``lead_ability_order_unknown`` counts a block left as it was because
      the pin's order cannot be told.
    * ``double_replacement_order``: two fainted Pokemon replaced at once, both switch lines first, then the lines of
      the faster entrant, then the slower's (module docstring); ``double_replacement_order_unknown`` counts a block
      left as it was because that order cannot be told, ``double_replacement_rules`` one the pin plays otherwise.

    :func:`notes` puts the counts in a report's words.
    """
    own = own or {}
    out: List[str] = []
    used: Dict[str, int] = {}
    active: Dict[str, str] = {}

    def count(k: str) -> None:
        used[k] = used.get(k, 0) + 1

    n = len(lines)
    for i, ln in enumerate(lines):
        p = ln.split("|")
        kind = p[1] if len(p) > 1 else ""
        if kind in ("switch", "drag", "replace") and len(p) > 2:
            active[p[2][:2]] = p[2]
        if kind == "move" and "|[from] move: " in ln:
            ln = ln.replace("|[from] move: ", "|[from] ")
            count("called_move_tag")
        elif kind == "-damage" and ln.endswith("|[from] Recoil") and len(p) > 2:
            other = "p2" if p[2][:2] == "p1" else "p1"
            if other in active:
                ln = f"{ln}|[of] {active[other]}"
                count("recoil_of")
        elif ln == SLEEP_CLAUSE_MASTER:
            ln = SLEEP_CLAUSE_PIN
            count("sleep_clause_hint")
        out.append(ln)
        if kind == "-enditem" and "|[from] move: Knock Off" in ln and (i + 1 >= n or lines[i + 1] != KNOCK_OFF_HINT):
            out.append(KNOCK_OFF_HINT)
            count("knock_off_hint")
    # the Pursuit hint: master prints it AFTER the faint line of a Pokemon knocked out while switching, the pin before
    for i in range(len(out) - 1):
        if out[i].startswith("|faint|") and out[i + 1] == PURSUIT_HINT:
            out[i], out[i + 1] = out[i + 1], out[i]
            count("pursuit_hint_order")
    lead = _lead_abilities(out, own)
    for name in ([lead] if lead is not None else []) + _double_replacements(out, own):
        count(name)
    return out, used
