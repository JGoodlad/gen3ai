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

ONE ENTRY NEEDS A FACT THE LINES DO NOT SHOW: the order of the two leads' abilities before turn 1. Master announces
them by ability (a weather ability, then Intimidate, then Trace: ``onSwitchInPriority`` in its
``data/mods/gen3/abilities.ts``, read at 54ec6f0 of 2026-12-24); the pin gives none of them a priority and announces
them in SPEED order. A weather ability and an Intimidate do not touch each other, so the order is spelling; but the
pin's order needs the two Speeds, and the opponent's is hidden. The Intimidate lines are moved before the weather
line only when the Intimidator is faster for EVERY set the hidden-sets builder can draw (a Speed IV of 30 or 31, any
EVs, any nature, no item that changes Speed; the viewer's own lead by its exact Speed when the caller knows it), and
left where they are when it is slower for every such set (the pin prints master's order). In between, and on a tie,
nothing is rewritten and the game stops at that line, named: a guess would quietly bend the sampled sets.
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
#: the lines an Intimidate prints after its ``-ability`` line
_INTIMIDATE_AFTER = ("|-unboost|", "|-fail|", "|-immune|")
_LEVEL = re.compile(r", L(\d+)")


def speed_range(details: str) -> Tuple[int, int]:
    """``(lowest, highest)`` Speed of the Pokemon a switch line's details name, over what the hidden-sets builder can
    draw: a Speed IV of 30 or 31, EVs 0 to 252, any nature (module docstring)."""
    from agents.gen3_data import species

    name = details.split(",")[0]
    d = species.get("".join(c for c in name.lower() if c.isalnum()))
    if d is None or "spe" not in d.base_stats:
        raise KeyError(f"no base Speed for {name!r}")
    m = _LEVEL.search(details)
    level = int(m.group(1)) if m else 100
    base = d.base_stats["spe"]
    lo = ((2 * base + 30) * level // 100 + 5) * 9 // 10
    hi = ((2 * base + 31 + 63) * level // 100 + 5) * 11 // 10
    return lo, hi


def _lead_abilities(out: List[str], own_lead: Optional[Tuple[str, int]]) -> Optional[str]:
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
            leads[p[2][:2]] = p[3]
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

    def rng(side: str) -> Tuple[int, int]:
        if own_lead is not None and own_lead[0] == side:
            return own_lead[1], own_lead[1]
        return speed_range(leads[side])

    (s_lo, s_hi), (i_lo, i_hi) = rng(setter), rng(intimidator)
    if i_hi < s_lo:
        return None                                  # the setter is faster for sure: the pin prints master's order
    if not i_lo > s_hi:
        return "lead_ability_order_unknown"
    out[w:end] = out[w + 1:end] + [out[w]]
    return "lead_ability_order"


def to_pin(lines: Sequence[str], own_lead: Optional[Tuple[str, int]] = None) -> Tuple[List[str], Dict[str, int]]:
    """``(lines in the pin's form, how many times each rewrite applied)``. ``own_lead``: the viewer's seat and its
    lead's exact Speed, when known (a saved game's first request).

    * ``knock_off_hint``: the pin prints a hint after a Knock Off removes an item; master does not.
    * ``recoil_of``: the pin's recoil line names the Pokemon that was hit (``[of]``); master's lost it.
    * ``called_move_tag``: master names a calling move in full (``[from] move: Sleep Talk``); the pin writes
      ``[from] Sleep Talk``.
    * ``sleep_clause_hint``: master spells "Pokemon" where the pin spells "Pokémon".
    * ``pursuit_hint_order``: master prints the Pursuit hint after the faint line; the pin prints it before.
    * ``lead_ability_order``: a lead's Intimidate goes before the other lead's weather ability where the pin surely
      announces it first (module docstring); ``lead_ability_order_unknown`` counts a block left as it was because
      the pin's order cannot be told.
    """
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
    lead = _lead_abilities(out, own_lead)
    if lead is not None:
        count(lead)
    return out, used
