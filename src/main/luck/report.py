"""THE REPORT: one modest result with its range, then the few events that mattered
(``designs/tools/luck_tracker.md`` §9). Words only; every number is the tracker's (``tracker.track``).

THE HEADLINE is the luck total in points of winning chance, CORRECTED BY ONE FACTOR (:data:`CAL`): on banked games
a swing the estimate books was followed by about 0.85 of it in results, so each step's luck and each event's credit
is multiplied by 0.85 before anything is summed or shown. (A separate factor for the first five turns was fitted
once and did not hold on games outside the fit: design doc §6.1.) It is rounded to 5 points and given in words first, because one game's luck has a standard
deviation of about 29 points and a single game cannot carry a precise figure. Its range adds, in quadrature: the
dice sampling error, the spread across the sampled opponent teams, the factor's own uncertainty, and (for a game
whose opponent sets were sampled) any measured distance between a hidden-sets answer and the known-teams one that
the spread does not already cover (none: §6.2).

THE WORD FOLLOWS THE RANGE, not only the number: "lucky" or "unlucky" is said outright only when the range stays
clear of zero by at least 5 points; a range that touches or crosses zero reads "probably somewhat lucky" and the
report says that no luck at all is possible.

An event is named "the one that mattered most" only when it stands out beyond its own sampling error and the
runner-up's; otherwise the largest three are listed in turn order, unranked. When one event is more than about two
thirds of the total, the first lines say so. Events under 5 points are not listed beside a named one. Each listed
event carries its range across the sampled opponent teams, and a remark when the network-free material score sees
nothing in its step (a burn, a paralysis: the figure is then the network's reading alone). Nothing here says
another choice would have won: choices sit in the remainder, unsplit.
"""
from __future__ import annotations

import math
from typing import Any, Dict, List, Optional

#: THE CALIBRATION (``python -m main.luck.validate stats``; provenance in the design doc §6). ``phases``: per turn
#: range, the factor a step's luck is multiplied by and that factor's standard error. ONE phase: the slope of
#: (result - start) on total luck over 396 banked P* against Kakuna games (two bots, not people), 0.84 [0.72, 0.96],
#: rounded to 0.85 (ruling, 2026-12-25, after a two-phase fit failed its held-out check).
#: ``hidden_sd``: an EXTRA standard deviation for a game whose opponent sets were sampled, beyond the spread across
#: its sampled teams. Measured: none is needed (the hidden-sets total differed from the known-teams one by SD 10.1
#: points; divided by each game's own stated SD the differences have variance 0.87, and 94 % lie within 1.64 of
#: it). All in win-probability units per (game, seat).
CAL: Dict[str, Any] = {
    "phases": [{"from": 1, "to": None, "factor": 0.85, "se": 0.06}],
    "hidden_sd": 0.0,
    "source": "396 banked P* against Kakuna games (known teams); on 50 seat-games read both ways the spread across the "
              "sampled teams plus the dice error already covers the hidden-sets distance (no extra term), 2026-12-25",
}
#: a range of this many standard deviations either side (about 90 %)
Z = 1.64
#: headline rounding, in points
ROUND = 5
#: the range must clear zero by this many points for the word to be said outright
CLEAR = 5
#: an event this share of the total (same sign) is "almost all of it"
DOMINANT = 2.0 / 3.0
#: also-rans below this many points are not listed beside a named event
ALSO_MIN = 5.0
#: a forfeit by the side the last estimate had below this counts as that side's loss in the result line
FORFEIT_LOST = 0.05
#: a step whose material luck is below this (in Pokemon) shows the material score nothing
MATERIAL_BLIND = 0.05


def factor(turn: int, cal: Optional[Dict[str, Any]] = None) -> Dict[str, float]:
    """The phase of ``turn``: ``{"factor", "se"}``."""
    for ph in (cal or CAL)["phases"]:
        if turn >= ph["from"] and (ph["to"] is None or turn <= ph["to"]):
            return {"factor": float(ph["factor"]), "se": float(ph["se"])}
    return {"factor": 1.0, "se": 0.0}


def _round5(x: float, mode: str = "near") -> int:
    q = x / ROUND
    if mode == "down":
        return int(math.floor(q)) * ROUND
    if mode == "up":
        return int(math.ceil(q)) * ROUND
    return int(round(q)) * ROUND


def word(points: float) -> str:
    a = abs(points)
    if a < 5:
        return "about even"
    side = "lucky" if points > 0 else "unlucky"
    if a < 15:
        return f"somewhat {side}"
    if a < 30:
        return side
    return f"very {side}"


def headline(rec: Dict[str, Any], hidden: bool, cal: Optional[Dict[str, Any]] = None) -> Dict[str, Any]:
    """The corrected total, its range and its word (module docstring); every figure in points."""
    cal = cal or CAL
    steps = rec["steps"]
    total = sum(s["luck"] * factor(s["turn"], cal)["factor"] for s in steps)
    var_dice = sum((s["se"] * factor(s["turn"], cal)["factor"]) ** 2 for s in steps)
    # the spread across the sampled teams, on the corrected totals of the worlds that cover every step
    # (a world that misses a step, most often the game's last update, takes that step's mean over the others)
    names = sorted({w for s in steps for w in (s.get("by_world") or {})})
    worlds: Dict[str, float] = {w: 0.0 for w in names}
    for s in steps:
        bw = s.get("by_world") or {}
        if not bw:
            continue
        mean_step = sum(bw.values()) / len(bw)
        for w in names:
            worlds[w] += bw.get(w, mean_step) * factor(s["turn"], cal)["factor"]
    full = list(worlds.values())
    sd_worlds = 0.0
    if len(full) > 1:
        m = sum(full) / len(full)
        sd_worlds = math.sqrt(sum((x - m) ** 2 for x in full) / (len(full) - 1))
    # the factor's own uncertainty: the raw luck times the factor's standard error
    raw_phase: Dict[int, float] = {}
    for s in steps:
        for i, ph in enumerate(cal["phases"]):
            if s["turn"] >= ph["from"] and (ph["to"] is None or s["turn"] <= ph["to"]):
                raw_phase[i] = raw_phase.get(i, 0.0) + s["luck"]
    var_factor = sum((raw_phase.get(i, 0.0) * float(ph["se"])) ** 2 for i, ph in enumerate(cal["phases"]))
    var_hidden = float(cal.get("hidden_sd", 0.0)) ** 2 if hidden else 0.0
    sd = math.sqrt(var_dice + sd_worlds ** 2 + var_factor + var_hidden)
    mid = 100.0 * total
    low, high = mid - 100.0 * Z * sd, mid + 100.0 * Z * sd
    lo5, hi5 = _round5(low, "down"), _round5(high, "up")
    clear = lo5 >= CLEAR or hi5 <= -CLEAR
    w = word(mid)
    if not clear and w != "about even":
        w = "probably somewhat " + ("lucky" if mid > 0 else "unlucky")
    return {"points": _round5(mid), "low": lo5, "high": hi5, "word": w, "clear_of_zero": clear,
            "exact_points": round(mid, 1), "raw_points": round(100.0 * sum(s["luck"] for s in steps), 1),
            "sd_points": round(100.0 * sd, 1),
            "sd_parts_points": {"dice": round(100 * math.sqrt(var_dice), 1), "sampled_teams": round(100 * sd_worlds, 1),
                                "factor": round(100 * math.sqrt(var_factor), 1),
                                "hidden_sets": round(100 * math.sqrt(var_hidden), 1)},
            "calibration": cal.get("source")}


def events(rec: Dict[str, Any], cal: Optional[Dict[str, Any]] = None) -> Dict[str, Any]:
    """The events worth showing, their credits corrected by phase: ``{"most": event or None, "top": [...]}``. ``most``
    is set only when the largest stands out: its size less two of its standard errors exceeds the runner-up's size
    plus two of its own."""
    rows = []
    for s in rec["steps"]:
        f = factor(s["turn"], cal)["factor"]
        for e in s["events"]:
            teams = [100.0 * v * f for v in (e.get("by_world") or {}).values()]
            rows.append({"turn": s["turn"], "k": s["k"], "name": e["name"], "kind": e["kind"], "odds": e["odds"],
                         "points": 100.0 * e["credit"] * f, "se_points": 100.0 * e.get("se", 0.0) * f,
                         "teams_low": min(teams) if len(teams) > 1 else None,
                         "teams_high": max(teams) if len(teams) > 1 else None,
                         "material_step": s.get("luck_material", 0.0),
                         "material_agrees": (s.get("luck_material", 0.0) > 0) == (s["luck"] > 0),
                         "material_blind": abs(s.get("luck_material", 0.0)) < MATERIAL_BLIND})
    rows.sort(key=lambda r: -abs(r["points"]))
    top = [r for r in rows[:3] if abs(r["points"]) >= 2.0]
    most = None
    if top:
        a = top[0]
        b = rows[1] if len(rows) > 1 else None
        if abs(a["points"]) >= 5.0 and (b is None or abs(a["points"]) - 2 * a["se_points"]
                                        > abs(b["points"]) + 2 * b["se_points"]):
            most = a
    if most is not None:
        top = [most] + [r for r in top if r is not most and abs(r["points"]) >= ALSO_MIN]
    return {"most": most, "top": sorted(top, key=lambda r: (r["turn"], r["k"]))}


def _odds(o: float) -> str:
    if o >= 0.995:
        return "certain"
    if o <= 0.005:
        return "under 1 in 100"
    if o < 0.2:
        return f"about 1 in {round(1.0 / o)}"
    return f"{100 * o:.0f} % of the time"


def _event_line(e: Dict[str, Any]) -> str:
    what = f"the damage rolls on turn {e['turn']}" if e["kind"] == "numbers" else f"turn {e['turn']}: {e['name']}"
    odds = "" if e["kind"] == "numbers" else f" ({_odds(e['odds'])})"
    out = f"{e['points']:+.0f}  {what}{odds}"
    if e.get("teams_low") is not None:
        out += f"; {e['teams_low']:+.0f} to {e['teams_high']:+.0f} across the sampled teams"
    if e.get("material_blind"):
        out += "\n       (the count of Pokemon and health barely moves here: the size is the network's reading alone)"
    return out


def text(rec: Dict[str, Any], hidden: bool = True, extras: Optional[Dict[str, Any]] = None,
         cal: Optional[Dict[str, Any]] = None) -> str:
    """The report as plain text."""
    extras = extras or {}
    names = rec.get("names") or ["p1", "p2"]
    me = names[0 if rec["side"] == "p1" else 1]
    opp = names[1 if rec["side"] == "p1" else 0]
    res = {1.0: "a win", 0.0: "a loss", 0.5: "a tie", None: "no result in the lines"}[rec.get("result")]
    if rec.get("ended_by") == "forfeit":
        # a forfeit is not evidence about the position; but a forfeit by the side the estimate had under about 5 %
        # is the result that was coming, and the result line may say so (ruling, 2026-12-25)
        last = (rec.get("estimates") or [None])[-1]
        if last is not None and rec.get("result") == 0.0 and round(100 * last) <= round(100 * FORFEIT_LOST):
            res = f"a loss (your own forfeit, at an estimate of {100 * last:.0f} %)"
        elif last is not None and rec.get("result") == 1.0 and round(100 * last) >= 100 - round(100 * FORFEIT_LOST):
            res = f"a win (their forfeit, at an estimate of {100 * last:.0f} %)"
        else:
            res = "ended by a forfeit (not counted as a result)"
    elif rec.get("ended_by") == "inconclusive":
        res = "marked inconclusive (not counted as a result)"
    out: List[str] = [f"LUCK REPORT: {me} against {opp}, {rec.get('turns', 0)} turns, {res}", ""]
    if not rec.get("steps"):
        out.append("No turn of this game could be scored.")
        for lo in (rec.get("left_out") or [])[:1]:
            out.append(f"  Why: {lo['why']}")
        return "\n".join(out)
    h = headline(rec, hidden, cal)
    def signed(x: int) -> str:
        return "0" if x == 0 else f"{x:+d}"

    rng = f"somewhere between {signed(h['low'])} and {signed(h['high'])}"
    ev = events(rec, cal)
    if h["word"] == "about even":
        out.append(f"Luck was about even over this game ({rng} points of winning chance).")
    else:
        verb = "gained" if h["points"] > 0 else "lost"
        out.append(f"You were {h['word']}: you {verb} about {abs(h['points'])} points of winning chance to the dice "
                   f"({rng}).")
        if not h["clear_of_zero"]:
            out.append("That range reaches zero: no luck at all is possible, and one game cannot say more.")
    most = ev["most"]
    if (most is not None and h["word"] != "about even" and abs(h["exact_points"]) >= ROUND
            and most["points"] / h["exact_points"] > DOMINANT):
        out.append(f"Almost all of it was one event: on turn {most['turn']}, {most['name']}.")
    covered, total = rec["steps_covered"], rec["steps_total"]
    if covered < total:
        out.append(f"This covers {covered} of your {total} decisions; the rest are listed under 'Left out'.")
    lg = rec["ledger"]
    rest = lg["end"] - lg["start"] - h["exact_points"] / 100.0
    out += ["", "Where the game went (points of winning chance, the network's estimate from your seat):",
            f"  at the start            {100 * lg['start']:5.0f}",
            f"  the dice                {h['exact_points']:+5.0f}   (as the estimate booked it: "
            f"{h['raw_points']:+.0f}; on bot games such swings were followed by 0.85 of their size)",
            f"  everything else         {100 * rest:+5.0f}   (both players' choices, and the estimate correcting itself)",
            f"  {lg['end_is']:<24}{100 * lg['end']:5.0f}" if len(lg["end_is"]) <= 22
            else f"  {lg['end_is']}: {100 * lg['end']:.0f}"]
    if ev["most"] is not None:
        out += ["", "The event that mattered most:", "  " + _event_line(ev["most"])]
        others = [e for e in ev["top"] if e is not ev["most"]]
        if others:
            out += ["Also:"] + ["  " + _event_line(e) for e in others]
    elif ev["top"]:
        out += ["", "The largest events, in turn order (none stands out beyond its own uncertainty):"]
        out += ["  " + _event_line(e) for e in ev["top"]]
    else:
        out += ["", "No single event was worth 2 points or more."]
    if ev["top"]:
        agree = sum(e["material_agrees"] for e in ev["top"])
        out.append(f"(A second, network-free score of Pokemon and health points the same way on {agree} of these "
                   f"{len(ev['top'])} turns.)")
    if rec.get("left_out"):
        out += ["", "Left out (not guessed):"]
        seen: Dict[str, List[int]] = {}
        for lo in rec["left_out"]:
            seen.setdefault(lo["why"], []).append(lo["turn"])
        for why, turns in seen.items():
            span = f"turn {turns[0]}" if len(set(turns)) == 1 else f"turns {min(turns)} to {max(turns)}"
            out.append(f"  {span}: {why}")
    notes = list(extras.get("notes") or [])
    inv = rec.get("invented") or {}
    if inv.get("steps_with_any"):
        notes.append(f"in {inv['steps_with_any']} steps some re-rolled lines needed a choice nobody made (a replacement "
                     f"after a faint that did not happen); the network's first pick stands in "
                     f"({100 * inv['abs_luck_weighted_share']:.0f} % of the luck rests on such steps)")
    if rec.get("stand_in_steps"):
        notes.append(f"in {rec['stand_in_steps']} steps the opponent's choice was never seen (asleep, flinched or "
                     "knocked out first); the network's best pick for the sampled set stands in")
    if rec.get("held_not_redrawn_steps"):
        notes.append(f"in {rec['held_not_redrawn_steps']} steps a sleep or confusion counter could not be drawn again; "
                     "its luck is not in the total")
    if hidden:
        notes.append(f"the opponent's sets were sampled ({rec['luck']['worlds']} full teams that reproduce every line "
                     "you saw); luck tied to their hidden stats (damage rolls, Speed ties) is partly read as their set")
    notes.append("the size of a swing is the network's; it was checked against results on bot games, not on people's")
    if notes:
        out += ["", "Notes:"] + [f"  - {n}" for n in notes]
    return "\n".join(out)
