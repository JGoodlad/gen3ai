"""OUR TEAM FROM A REQUEST: the viewer's packed team rebuilt from what its own first request states
(``designs/tools/luck_tracker.md`` §7), for a saved game whose page never showed the team being sent.

A request gives each Pokemon's exact stats, max HP, level, gender, item, ability and moves. The simulator needs a
nature, EVs and IVs; any spread that gives the SAME stats plays the same battle, so one is solved for: per nature,
per stat, the highest IV (from 31, or from the 30/31 pattern of the set's Hidden Power type, keeping the two low
bits that fix its type and power) that some EV completes; the nature with the highest IVs whose EVs total at most
510. WHAT IS LOST, stated in the notes the function returns:

* happiness (the power of Return / Frustration): the maximum is assumed (0 with Frustration);
* a Hidden Power's power when the request never showed that Pokemon active: 70 is assumed (every 30/31 pattern);
* the split of a stat into nature, EVs and IVs: irrelevant to the simulator, but the network's row encodes the
  spread it is given, so its estimates can differ slightly from the ones a panel computed from the real team.

A Pokemon whose stats no spread reproduces is an error, never a guess.
"""
from __future__ import annotations

import json
from typing import Dict, List, Optional, Sequence, Tuple

STATS = ("hp", "atk", "def", "spa", "spd", "spe")


class TeamError(ValueError):
    """A request this module cannot turn into a team, named."""


def _toid(x: str) -> str:
    return "".join(c for c in x.lower() if c.isalnum())


def _solve(base: Dict[str, int], level: int, target: Dict[str, int], ivs: Sequence[int],
           keep_low_bits: bool) -> Optional[Tuple[str, List[int], List[int]]]:
    """``(nature, EVs, IVs)`` reproducing ``target``: per stat the HIGHEST IV, starting at ``ivs``' own, that some EV
    (a multiple of 4) completes; ``keep_low_bits``: only IVs equal to the pattern's modulo 4 (a Hidden Power's type
    and power live in those two bits). None when no nature fits within 510 EVs."""
    from agents.gen3_data import natures
    from agents.gen3_data.hp_repair import gen3_stat

    def fit(mult: Dict[str, float]) -> Optional[Tuple[List[int], List[int]]]:
        evs, got_ivs = [], []
        for i, st in enumerate(STATS):
            step = 4 if keep_low_bits else 1
            hit = None
            for iv in range(ivs[i], -1, -step):
                ev = next((e for e in range(0, 253, 4)
                           if gen3_stat(st, base[st], iv, e, level, mult.get(st, 1.0)) == target[st]), None)
                if ev is not None:
                    hit = (ev, iv)
                    break
            if hit is None:
                return None
            evs.append(hit[0])
            got_ivs.append(hit[1])
        return (evs, got_ivs) if sum(evs) <= 510 else None

    table = natures.multipliers()
    order = sorted(table, key=lambda n: (any(abs(v - 1.0) > 1e-9 for v in table[n].values()), n))  # neutral first
    best = None
    for name in order:
        got = fit(table[name])
        if got is not None and (best is None or sum(got[1]) > sum(best[2])):
            best = (name, got[0], got[1])
            if sum(got[1]) == sum(ivs):
                break
    return best


def mon_from_request(p: dict, hp_power: Optional[int] = None) -> Tuple[str, List[str]]:
    """One ``side.pokemon[]`` entry as a packed-team entry, with what was assumed."""
    from agents.gen3_data import hidden_power, species

    notes: List[str] = []
    nick = p["ident"].split(": ", 1)[1]
    parts = [x.strip() for x in p["details"].split(",")]
    sp = parts[0]
    level = next((int(x[1:]) for x in parts[1:] if x.startswith("L") and x[1:].isdigit()), 100)
    gender = next((x for x in parts[1:] if x in ("M", "F")), "N")
    d = species.get(_toid(sp))
    if d is None:
        raise TeamError(f"the request names a species the data does not hold: {sp!r}")
    cond = p["condition"].split(" ")[0]
    if "/" not in cond:
        raise TeamError(f"{nick}: the request shows no max HP ({p['condition']!r}); it must be the game's first")
    target = dict(p["stats"])
    target["hp"] = int(cond.split("/")[1])
    moves = list(p["moves"])
    hp_type = next((m[len("hiddenpower"):] for m in moves if m.startswith("hiddenpower") and m != "hiddenpower"), None)
    patterns = hidden_power.iv_patterns(hp_type) if hp_type else [[31] * 6]
    if hp_type and hp_power not in (None, 70):
        raise TeamError(f"{nick}: a Hidden Power of power {hp_power} needs IVs below 30, which this rebuild does not "
                        "search")
    if hp_type and hp_power is None:
        notes.append(f"{nick}: Hidden Power {hp_type.capitalize()} taken at power 70")
    got = None
    for pat in patterns:
        got = _solve(d.base_stats, level, target, pat, keep_low_bits=bool(hp_type))
        if got is not None:
            break
    if got is None:
        raise TeamError(f"{nick}: no nature, EVs and IVs reproduce the request's stats {target} at level {level}")
    nature, evs, ivs = got
    happy = ""
    if "frustration" in moves:
        happy = "0"
        notes.append(f"{nick}: Frustration taken at full power (happiness 0)")
    elif "return" in moves:
        notes.append(f"{nick}: Return taken at full power (happiness 255)")
    f = [nick, "" if _toid(sp) == _toid(nick) else sp, p.get("item", "") or "", p.get("baseAbility", "") or "",
         ",".join(moves), nature[:1].upper() + nature[1:], ",".join(str(e) if e else "" for e in evs), gender,
         "" if all(i == 31 for i in ivs) else ",".join(str(i) if i != 31 else "" for i in ivs), "",
         "" if level == 100 else str(level), happy]
    return "|".join(f), notes


def team_from_request(request_line: str, hp_powers: Optional[Dict[str, int]] = None) -> Tuple[str, List[str]]:
    """``(packed team, notes)`` from a ``|request|`` line (or its JSON) holding ``side.pokemon``. ``hp_powers``:
    ``{nickname: power}`` for the Hidden Powers a request showed as an active move (``Hidden Power Ice 70``)."""
    body = request_line[len("|request|"):] if request_line.startswith("|request|") else request_line
    rq = json.loads(body)
    mons = (rq.get("side") or {}).get("pokemon")
    if not mons:
        raise TeamError("the request holds no side.pokemon")
    out, notes = [], []
    for p in mons:
        nick = p["ident"].split(": ", 1)[1]
        e, n = mon_from_request(p, (hp_powers or {}).get(nick))
        out.append(e)
        notes += n
    notes.append("our team was rebuilt from the request: its stats are exact; the nature and EV split is one of the "
                 "spreads that gives them")
    return "]".join(out), notes


def hp_powers(lines: Sequence[str]) -> Dict[str, int]:
    """``{nickname: power}`` for every Hidden Power the viewer's requests showed as an active move."""
    out: Dict[str, int] = {}
    for ln in lines:
        if not ln.startswith("|request|") or '"active"' not in ln:
            continue
        rq = json.loads(ln[len("|request|"):])
        act = (rq.get("active") or [{}])[0]
        mon = next((p for p in (rq.get("side") or {}).get("pokemon", []) if p.get("active")), None)
        if mon is None:
            continue
        for m in act.get("moves", []):
            name = m.get("move", "")
            if name.startswith("Hidden Power ") and name.split(" ")[-1].isdigit():
                out[mon["ident"].split(": ", 1)[1]] = int(name.split(" ")[-1])
    return out
