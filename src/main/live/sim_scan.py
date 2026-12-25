"""The drift scan's GENERATED-GAME check: a Showdown checkout's own simulator plays gen3ou, and the live reader
reads every game from BOTH seats as a live client would, with the reading compared to the simulator's TRUTH.

Why. Public replays show what a day's games happened to do, hold no ``|request|`` and say nothing about whether a
line was read RIGHT; the source scans read text. This check executes the code the public server runs (a built master
checkout) or the pin (the control), on random legal teams that between them carry every move, item and ability gen3ou
allows (``sim_games.js``), and asks four things of the reader at every decision:

* **read** — no refusal (an unknown keyword, an argument shape, a ``[from]`` tag it cannot fold), and the encoder
  encodes the decision's row;
* **framing** — every non-wait ``|request|`` opens exactly one decision, at the simulator's turn;
* **legality** — the choice tokens the reader offers are the request's (each move not disabled, each switch unless
  trapped);
* **truth** — the reading equals the simulator's own state where the stream told the reader enough to know it: our
  side's HP, status, item, active, the active's PP and stat stages; their active's species, HP as the stream shows it,
  status and stat stages, the PP of every move it has shown, an item or ability a line revealed; their bench's
  shown HP, status and revealed item; on both sides whether each volatile is up (:data:`VOLATILES`: Substitute,
  confusion, Leech Seed, Taunt, a trap, …) with the Perish and Stockpile counts; the weather, each side's hazards
  and screens and each screen's turns left. What the stream cannot tell the reader is NOT compared, by a declared
  rule (:data:`LIMITS`), never by tolerance; where the reading holds only a yes or no (every volatile, Substitute
  included), the yes or no is what is compared.

It also takes the CENSUS of every line shape the games printed (:func:`shape`): keyword, argument count, every tag,
every ``[from]`` cause, the effect argument of the effect keywords and the text of ``-message`` / ``-hint``. The
census of a master run against the pin's names each new or changed message that play reached.

    python -m main.live.sim_scan run --showdown <built checkout> --games 200 --out <dir> [--teams teams.json]
    python -m main.live.sim_scan compare --control <dir of the pin's run> --subject <dir of master's run>

``run`` exits 0 = clean, 1 = findings (refusals, framing, legality or truth differences; each named with its first
examples in ``summary.json``). ``compare`` exits 0 when the subject printed no line shape the control did not and
shows no finding class the control lacks. The games are the simulator's, in process: no server, no network.
"""
from __future__ import annotations

import argparse
import collections
import json
import os
import re
import subprocess
import sys
import time
from pathlib import Path
from typing import Any, Dict, Iterator, List, Optional, Tuple

from main.live.reader import LiveReader, ReaderRefusal
from main.live.replay_scan import norm
from utils.paths import repo_path, src_path

DRIVER = src_path("main", "live", "sim_games.js")
BUILDER = src_path("main", "live", "sim_build.js")
PINNED = "deps/pokemon-showdown"

#: What the truth check does NOT compare, and why (each a property of the protocol, not of a simulator version).
LIMITS: Dict[str, str] = {
    "their bench's stages and moves": "a benched Pokemon has no stat stages, and its PP moves only while it is out; "
                                      "their bench is compared for species, shown HP, status and a revealed item",
    "our bench PP": "an un-announced Pressure charge on a benched Pokemon's last move is not in the stream; our "
                    "ACTIVE Pokemon's PP is the request's and is compared",
    "transform / mimic": "a Transformed or Mimic-holding Pokemon's moveset is an overlay; its PP is not compared",
    "volatile clocks": "the reading keeps how many turns ago a volatile started; the simulator keeps how many remain "
                       "of a length it rolled in secret (Encore, Disable, Uproar, the trapping moves), so for a volatile "
                       "only UP OR NOT is compared (Substitute too: the reading holds no Substitute HP), plus the count "
                       "the stream names (Perish Song, Stockpile). A screen's length is fixed, and its clock is compared",
    "the reading's own records": "the reading also files, as volatiles, announcements the simulator keeps no volatile "
                                 "for (an ability's activation, a move that failed, a pending Future Sight): no "
                                 "counterpart to compare",
    "the simulator's own records": "the simulator keeps volatiles no line announces (a Choice lock, a charging "
                                   "turn, the Protect streak, a recharge): no counterpart in the reading's volatiles",
    "one-turn volatiles": "Protect, Endure, Focus Punch's focus, Snatch and Magic Coat last until a point "
                          "INSIDE the next turn; at a decision the reading may still hold one the simulator has "
                          "dropped (9 of 17 Endure and 6 of 9 Protect observations agree on the pin). Not compared",
}

#: The reading's volatile name → the simulator's volatile id, for the volatiles BOTH keep and that the pin's control
#: run shows equal at every decision. A volatile in neither list is one of :data:`LIMITS`' three kinds.
VOLATILES: Dict[str, str] = {
    "substitute": "substitute", "attract": "attract", "bide": "bide", "charge": "charge", "confusion": "confusion",
    "curse": "curse", "disable": "disable", "encore": "encore",
    "flashfire": "flashfire", "focusenergy": "focusenergy", "foresight": "foresight", "imprison": "imprison",
    "ingrain": "ingrain", "leechseed": "leechseed", "minimize": "minimize", "nightmare": "nightmare",
    "taunt": "taunt", "torment": "torment", "trapped": "trapped", "uproar": "uproar", "yawn": "yawn",
    "mudsport": "mudsport", "watersport": "watersport", "lockon": "lockon", "mindreader": "lockon",
    "bind": "partiallytrapped", "clamp": "partiallytrapped", "firespin": "partiallytrapped",
    "sandtomb": "partiallytrapped", "whirlpool": "partiallytrapped", "wrap": "partiallytrapped",
    "perish1": "perishsong", "perish2": "perishsong", "perish3": "perishsong",
    "stockpile1": "stockpile", "stockpile2": "stockpile", "stockpile3": "stockpile",
}
_SIM_VOLATILES = frozenset(VOLATILES.values())
#: The side conditions with a fixed length (gen 3: five turns), whose clock is compared.
SCREENS = ("reflect", "lightscreen", "safeguard", "mist")
SCREEN_TURNS = 5

#: Places where the reading is known to be WRONG on the pin as well (found by this check's control run on the pinned
#: simulator, 2026-12-25). Each is excluded by an exact rule so that the control is clean and a NEW difference
#: stands out; fixing one changes what the network is fed, so it is a decision, not a drift fix.
KNOWN_GAPS: Dict[str, str] = {
    "sketch": "Sketch replaces itself for good; the reading keeps `sketch` and gives the sketched move its full PP. "
              "A Pokemon whose set holds Sketch has its moveset left out (Smeargle only)",
    "a swapped ability": "gen 3's Skill Swap line names no abilities, so a swap with an unseen ability is not "
                         "applied (Pressure's PP charge then follows the wrong holder), and an ability announced "
                         "after a Skill Swap or Role Play is kept as the Pokemon's own after it switches out. After "
                         "such a line neither an ability nor any PP is compared for the rest of that game. (Trace is "
                         "read right and is compared.)",
    "grudge": "Grudge empties the move that knocked its user out (`-activate|…|move: Grudge|<Move>`); the reading "
              "keeps the PP. After a Grudge activation no PP is compared for the rest of that game",
    "snatch": "a Snatch that steals a move from a Pressure Pokemon costs Snatch one more PP (gen 4's `snatch` "
              "condition, which gen 3 inherits); the reading charges nothing. After a Snatch activation no PP is "
              "compared for the rest of that game",
    "transform": "a Transformed Pokemon copies its target's ability, which the stream never names for the copy (a "
                 "copied Pressure then charges the foe's moves). After a `-transform` line no PP is compared for the "
                 "rest of that game",
    "a single-move volatile": "Destiny Bond, Rage and Grudge end when their holder next TRIES to move; the reading "
                              "ends them at the holder's next `|move|` line, so one outlives a turn its holder lost "
                              "to sleep, paralysis or a flinch (4 of about 390,000 decisions on either engine). "
                              "They are not in the volatile comparison",
    "stockpile is never ended": "Spit Up and Swallow end Stockpile (`-end|…|Stockpile`, also after a miss); the "
                                "reading keeps `stockpile1..3` until the Pokemon leaves the field. After such a "
                                "line Stockpile is not compared for the rest of that game",
    "an item used inside the theft that announces it": "Thief / Covet hands over an item that is used at once (a "
              "White Herb with a lowered stat): the simulator prints the use (`-enditem`) BEFORE the theft's "
              "`-item` line, and the reading ends up holding the item. That Pokemon's item is not compared for the "
              "rest of that game",
}

#: A line holding one of these stops the PP comparison for the rest of the game (:data:`KNOWN_GAPS`).
_ABILITY_UNSOUND = ("|Skill Swap|", "|move: Skill Swap|", "|Role Play|", "move: Role Play")
_PP_UNSOUND = _ABILITY_UNSOUND + ("|move: Grudge|", "|-activate|", "|-transform|")  # `-activate` only with Snatch
_THEFT = ("[from] move: Thief", "[from] move: Covet")

_MON = re.compile(r"^p[12][a-c]?: ")
#: Keywords whose argument at this index (after the keyword) is an EFFECT or reason kept verbatim in the shape.
_VERBATIM = {"-start": 1, "-end": 1, "-activate": 1, "-singleturn": 1, "-singlemove": 1, "-fail": 1, "cant": 1,
             "-sidestart": 1, "-sideend": 1, "-weather": 0, "-fieldstart": 0, "-fieldend": 0, "-fieldactivate": 0,
             "-message": 0, "-hint": 0, "message": 0, "bigerror": 0, "error": 0, "-status": 1, "-curestatus": 1,
             "-item": 1, "-enditem": 1, "-ability": 1, "-endability": 1, "-boost": 1, "-unboost": 1, "-setboost": 1,
             "rule": 0, "tier": 0, "gametype": 0, "gen": 0}
#: … except these, whose verbatim argument is an open class (an item or ability name): its presence is the shape.
_OPEN = {"-item", "-enditem", "-ability", "-endability", "-curestatus", "-status", "-boost", "-unboost", "-setboost"}
_NAMES = re.compile(r"Seat (One|Two)")


def shape(line: str) -> str:
    """One protocol line's SHAPE: its keyword, one token per argument and every tag. A Pokemon is ``<mon>``, a
    ``[from]`` cause keeps its kind (``item:*`` / ``ability:*`` / ``move:*``) or, bare, its text; the effect
    argument of an effect keyword, and a message's text, are kept verbatim."""
    p = line.split("|")
    kw = p[1] if len(p) > 1 else ""
    out = [kw]
    keep = _VERBATIM.get(kw)
    for i, a in enumerate(p[2:]):
        if kw == "request":
            out.append("{…}")
            break
        if a.startswith("["):
            tag, _, rest = a.partition("]")
            tag, rest = tag + "]", rest.strip()
            if tag == "[from]":
                kind = rest.split(":", 1)[0] if ":" in rest else None
                out.append(f"[from] {kind}:*" if kind in ("item", "ability", "move") else f"[from] {rest}")
            else:
                out.append(tag + ("*" if rest else ""))
        elif _MON.match(a):
            out.append("<mon>")
        elif keep == i:
            if kw in _OPEN:
                out.append("*")
            else:
                text = _NAMES.sub("<player>", a)
                kind = text.split(":", 1)[0] if ":" in text else None
                out.append(f"{kind}:*" if kind in ("item", "ability", "move") and kw != "-message" else text)
        else:
            out.append("_" if a else "")
    return "|".join(out)


# ------------------------------------------------------------------------------------------------ the truth
def _base(view_species: str, mons: List[dict]) -> Optional[dict]:
    """The simulator's Pokemon the reading calls ``view_species`` (its base species, or its current forme)."""
    return next((m for m in mons if view_species == m["base"]), None) or \
        next((m for m in mons if view_species == m["species"]), None)


def _same_move(view_move: dict, truth_id: str) -> bool:
    vid, mid = view_move["id"], view_move["move_id"]
    return truth_id in (vid, mid) or (truth_id.startswith("hiddenpower") and vid.startswith("hiddenpower")) \
        or (truth_id.startswith("return") and vid == "return") or (truth_id.startswith("frustration") and vid == "frustration")


def _conds(d: Dict[str, Any]) -> Dict[str, Any]:
    return {re.sub(r"[^a-z]", "", k.lower()): v for k, v in d.items()}


def _item(x: Optional[str]) -> Optional[str]:
    x = re.sub(r"[^a-z0-9]", "", (x or "").lower())
    return x or None


def check_truth(view: dict, truth: dict, seat: int, req: dict, *, pp: bool = True, ability: bool = True,
                no_item: frozenset = frozenset(), stockpile: bool = True) -> List[Tuple[str, str]]:
    """Every difference between one seat's reading and the simulator's state at the same decision, as
    ``(class, detail)``. Empty = the reading is right in everything compared. ``req`` is the decision's request:
    our active's PP is compared for the moves it STATES (a locked turn's request states none, and an un-announced
    Pressure charge is then not in the stream). ``pp=False`` / ``ability=False`` / ``stockpile=False`` leave every PP / their ability / Stockpile out, and
    ``no_item`` names the Pokemon whose item is left out (:data:`KNOWN_GAPS`)."""
    bad: List[Tuple[str, str]] = []
    stated = {m["id"] for a in req.get("active", [])[:1] for m in a["moves"] if "pp" in m}

    def diff(cls: str, got: Any, want: Any, who: str = "") -> None:
        if got != want:
            bad.append((cls, f"{who + ': ' if who else ''}reading {got!r} simulator {want!r}"))

    diff("turn", view["turn"], truth["turn"])
    diff("weather", view["weather"]["weather"], truth["weather"])
    for rel, side in (("ours", truth["sides"][seat]), ("theirs", truth["sides"][1 - seat])):
        vs = view["ours" if rel == "ours" else "opp"]
        conds, tconds = _conds(vs["side_conditions"]), _conds(side["conditions"])
        diff(f"{rel}.side_conditions", sorted(conds), sorted(tconds))
        if "spikes" in conds and "spikes" in tconds:
            diff(f"{rel}.spikes", conds["spikes"], tconds["spikes"]["layers"])
        for name in SCREENS:
            if name in conds and name in tconds:
                # the reading holds the turn the screen went up; the simulator, the turns it has left (one fewer
                # once this turn's end-of-turn step has run: a replacement chosen after `|upkeep|`)
                left = SCREEN_TURNS - (truth["turn"] - conds[name]) - int(view["residual_done"])
                diff(f"{rel}.screen_clock", left, tconds[name]["duration"], f"{rel} {name} (turns left)")
        t_active = [m for m in side["mons"] if m["active"] and not m["fainted"]]
        for vm in vs["mons"]:
            tm = _base(vm["species"], side["mons"])
            who = f"{rel} {vm['species']}"
            if tm is None:
                bad.append((f"{rel}.species", f"{who}: not on the simulator's side"))
                continue
            diff(f"{rel}.fainted", vm["fainted"], tm["fainted"], who)
            if tm["fainted"]:
                continue
            diff(f"{rel}.active", vm["active"], tm["active"], who)
            if tm["active"]:
                got = {VOLATILES[v] for v in vm["volatiles"] if v in VOLATILES}
                want = {v for v in tm["volatiles"] if v in _SIM_VOLATILES}
                if not stockpile:
                    got.discard("stockpile")
                    want.discard("stockpile")
                for vol in sorted(got ^ want):
                    cls = f"{rel}.substitute" if vol == "substitute" else f"{rel}.volatile"
                    bad.append((cls, f"{who}: {vol} is {'up' if vol in got else 'not up'} in the reading and "
                                     f"{'up' if vol in want else 'not up'} in the simulator"))
                # the reading keeps every count it was shown: the lowest Perish count and the highest Stockpile
                # layer are the current ones
                perish = [int(n) for n in "123" if f"perish{n}" in vm["volatiles"]]
                if perish and "perishsong" in tm["volatiles"]:
                    # the song starts at 4 and is announced (silently) as `perish3` at once; the turn's end-of-turn
                    # step brings the simulator's count down to the announced one
                    left = tm["volatiles"]["perishsong"]["duration"]
                    diff(f"{rel}.perish_count", min(perish), left - int(left == 4 and not view["residual_done"]), who)
                piled = [int(n) for n in "123" if f"stockpile{n}" in vm["volatiles"]]
                if stockpile and piled and "stockpile" in tm["volatiles"]:
                    diff(f"{rel}.stockpile_count", max(piled), tm["volatiles"]["stockpile"]["layers"], who)
            overlay = (tm["transformed"] or [m["id"] for m in tm["moves"]] != [m["id"] for m in tm["base_moves"]]
                       or "sketch" in tm["set_moves"])
            if rel == "ours":
                diff("ours.hp", (vm["current_hp"], vm["max_hp"]), (tm["hp"], tm["maxhp"]), who)
                diff("ours.status", vm["status"], tm["status"], who)
                if tm["base"] not in no_item:
                    diff("ours.item", _item(vm["item"]), _item(tm["item"]), who)
                if tm["active"]:
                    diff("ours.boosts", vm["boosts"], tm["boosts"], who)
                    if not overlay:
                        for mv in vm["moves"]:
                            t = next((x for x in tm["moves"] if _same_move(mv, x["id"])), None)
                            if t is None:
                                bad.append(("ours.move", f"{who}: {mv['id']} is not in the simulator's moveset"))
                            elif pp and any(_same_move(mv, sid) for sid in stated):
                                diff("ours.pp", (mv["id"], mv["current_pp"], mv["max_pp"]), (mv["id"], t["pp"], t["maxpp"]), who)
                continue
            where = "theirs" if tm["active"] else "theirs.bench"
            shown, _, shown_status = tm["shared"].partition(" ")
            num, _, den = shown.partition("/")
            diff(f"{where}.hp", round(vm["hp_fraction"] * int(den)), int(num), who)
            diff(f"{where}.status", vm["status"], shown_status or None, who)
            if vm["item_public"] and _item(vm["item"]) not in (None, "unknownitem") and tm["base"] not in no_item:
                diff(f"{where}.item", _item(vm["item"]), _item(tm["item"]), who)
            if not tm["active"]:
                continue  # LIMITS["their bench's stages and moves"]
            diff("theirs.boosts", vm["boosts"], tm["boosts"], who)
            if ability and vm["ability_public"] and vm["ability"]:
                diff("theirs.ability", _item(vm["ability"]), _item(tm["ability"]), who)
            if not overlay:
                for mv in vm["moves"]:
                    t = next((x for x in tm["moves"] if _same_move(mv, x["id"])), None)
                    if t is None:
                        bad.append(("theirs.move", f"{who}: {mv['id']} is not in the simulator's moveset"))
                    elif pp:
                        diff("theirs.pp", (mv["id"], mv["current_pp"], mv["max_pp"]), (mv["id"], t["pp"], t["maxpp"]), who)
        if rel == "theirs" and t_active and vs["active"] is not None:
            got = _base(vs["active"], side["mons"])
            diff("theirs.active_species", got["base"] if got else vs["active"], t_active[0]["base"])
    return bad


def _move_key(move_id: str) -> str:
    return "hiddenpower" if move_id.startswith("hiddenpower") else move_id


def request_choices(req: dict) -> Dict[Tuple[str, str], str]:
    """The choices a ``|request|`` allows → the numeric token the simulator takes for each: every move not
    disabled (keyed by its id, Hidden Power untyped), every switch to a benched, unfainted Pokemon (keyed by its
    name) unless ``trapped`` (``maybeTrapped`` leaves the switch offered: the server may still refuse it)."""
    out: Dict[Tuple[str, str], str] = {}
    switches = {("switch", p["ident"].split(": ", 1)[1]): f"switch {i + 1}" for i, p in enumerate(req["side"]["pokemon"])
                if not p.get("active") and not p["condition"].endswith(" fnt")}
    if req.get("forceSwitch"):
        return switches
    act = req["active"][0]
    for i, m in enumerate(act["moves"]):
        if not m.get("disabled"):
            out[("move", _move_key(m["id"]))] = f"move {i + 1}"
    if not out:
        out[("move", "struggle")] = "move 1"
    if not act.get("trapped"):
        out.update(switches)
    return out


def token_key(token: str) -> Tuple[str, str]:
    """A reader choice token (``move <id>`` / ``switch <name>`` / ``move 1`` for a recharge turn) as a key of
    :func:`request_choices`."""
    kind, _, what = token.partition(" ")
    if kind == "move":
        return ("move", "recharge" if what == "1" else _move_key(what))
    return (kind, what)


# ------------------------------------------------------------------------------------------------- one game
def read_seat(reader: LiveReader, game: dict, seat: int) -> Dict[str, Any]:
    """One seat of one game through the reader. → ``{"decisions", "refusal", "findings": [(class, detail, turn)]}``."""
    side = f"p{seat + 1}"
    out: Dict[str, Any] = {"decisions": 0, "refusal": None, "findings": [], "coverage": collections.Counter()}
    last_active: Dict[str, Tuple[str, bool]] = {}
    reader.open(side, game["names"][seat], game["teams"][seat])
    turn = 0
    try:
        tokens: Dict[Tuple[str, str], str] = {}
        allowed: Dict[Tuple[str, str], str] = {}
        pp_sound = ability_sound = stockpile_sound = True
        item_unsound: set = set()
        for ev in game[side]:
            if "c" in ev:
                # the driver chose by slot number; the reader is told ITS OWN token for that choice, as live
                key = next((k for k, v in allowed.items() if v == ev["c"]), None)
                if key in tokens:
                    reader.choose(tokens[key])
                else:
                    out["findings"].append(("legality", f"the simulator took {ev['c']!r} ({key}), which the reader "
                                                        f"does not offer: {sorted(tokens.values())}", turn))
                continue
            lines = [ln for ln in ev["w"] if ln != ""]
            if not lines:
                continue
            pp_sound = pp_sound and not any(
                mark in ln and (mark != "|-activate|" or "|move: Snatch|" in ln) for ln in lines for mark in _PP_UNSOUND)
            stockpile_sound = stockpile_sound and not any(
                ln.startswith("|-end|") and ln.endswith("|Stockpile") for ln in lines)
            used: Dict[str, str] = {}
            for ln in lines:
                p = ln.split("|")
                if len(p) == 4 and p[1] == "-enditem":
                    used[p[2]] = p[3]
                elif len(p) > 4 and p[1] == "-item" and p[4] in _THEFT and used.get(p[2]) == p[3]:
                    item_unsound.add(re.sub(r"[^a-z0-9]", "", p[2].split(": ", 1)[1].lower()))
            ability_sound = ability_sound and not any(mark in ln for ln in lines for mark in _ABILITY_UNSOUND)
            frame = reader.feed(lines)
            turn = reader.turn
            req = json.loads(lines[-1][len("|request|"):]) if lines[-1].startswith("|request|") else None
            decision = req is not None and not req.get("wait")
            if decision != (frame is not None):
                out["findings"].append(("framing", f"a request {'opened no' if decision else 'that is a wait opened a'} "
                                                   "decision", turn))
                continue
            if frame is None:
                continue
            out["decisions"] += 1
            tokens = {token_key(t): t for t in frame.tokens.values()}
            allowed = request_choices(req)
            if sorted(tokens) != sorted(allowed):
                out["findings"].append(("legality", f"reader offers {sorted(tokens.values())}, the request allows "
                                                    f"{sorted(allowed)}", turn))
            if "truth" in ev:
                _substitute_coverage(game["truths"][ev["truth"]], seat, last_active, out["coverage"])
                for cls, detail in check_truth(reader.view(), game["truths"][ev["truth"]], seat, req, pp=pp_sound,
                                               ability=ability_sound, no_item=item_unsound,
                                               stockpile=stockpile_sound):
                    out["findings"].append((cls, detail, turn))
    except ReaderRefusal as exc:
        out["refusal"] = {"kind": exc.kind, "message": str(exc), "turn": turn}
    return out


def node_env() -> Dict[str, str]:
    """The environment a driver child runs in: the pinned copy's packages on ``NODE_PATH``, so a checkout with no
    ``node_modules`` of its own (a sparse clone built by :func:`ensure_built`) finds the two the simulator needs."""
    env = dict(os.environ)
    env["NODE_PATH"] = os.pathsep.join(filter(None, [str(repo_path(PINNED, "node_modules")), env.get("NODE_PATH")]))
    return env


def ensure_built(showdown: Path) -> None:
    """Make ``<showdown>/dist/sim`` current: a checkout already built for the commit it is at (its own ``node
    build``, or ours) is left alone; otherwise :data:`BUILDER` transpiles it with the pinned ``esbuild``."""
    head = subprocess.run(["git", "-C", str(showdown), "rev-parse", "HEAD"], capture_output=True, text=True)
    commit = head.stdout.strip() if head.returncode == 0 else ""
    stamp = showdown / "dist" / "BUILT_FROM"
    if (showdown / "dist" / "sim" / "index.js").exists():
        if not commit or not stamp.exists() or stamp.read_text().strip() == commit:
            return  # built by its own tooling (no stamp), or by us for this commit
    subprocess.run(["node", str(BUILDER), str(showdown)], check=True, env=node_env(), stdout=subprocess.DEVNULL)
    stamp.write_text(commit + "\n")


def _substitute_coverage(truth: dict, seat: int, last: Dict[str, Tuple[str, bool]], cov: collections.Counter) -> None:
    """Count, from the SIMULATOR's state, the Substitute situations a seat's decisions covered (what the truth
    check's agreement on Substitute was measured over): up, put up, broken in place, Baton Passed, left by a switch."""
    for rel, side in (("ours", truth["sides"][seat]), ("theirs", truth["sides"][1 - seat])):
        act = next((m for m in side["mons"] if m["active"] and not m["fainted"]), None)
        if act is None:
            continue
        up = "substitute" in act["volatiles"]
        cov[f"substitute {rel}: decisions compared"] += 1
        cov[f"substitute {rel}: up"] += up
        prev = last.get(rel)
        if prev is not None:
            same = prev[0] == act["base"]
            cov[f"substitute {rel}: put up since the last decision"] += (not prev[1]) and up and same
            cov[f"substitute {rel}: broken or ended in place"] += prev[1] and (not up) and same
            cov[f"substitute {rel}: Baton Passed to a new Pokemon"] += prev[1] and up and not same
            cov[f"substitute {rel}: left behind by a switch"] += prev[1] and (not up) and not same
        last[rel] = (act["base"], up)


def games(showdown: Path, teams: Path, n: int, seed: int, max_turns: int) -> Iterator[dict]:
    """The driver's games, one at a time (a child ``node`` process; its stderr is passed through)."""
    proc = subprocess.Popen(["node", str(DRIVER), "play", "--showdown", str(showdown), "--teams", str(teams),
                             "--games", str(n), "--seed", str(seed), "--max-turns", str(max_turns)],
                            stdout=subprocess.PIPE, text=True, encoding="utf-8", env=node_env())
    assert proc.stdout is not None
    try:
        for line in proc.stdout:
            yield json.loads(line)
    finally:
        proc.stdout.close()
        rc = proc.wait()
    if rc != 0:
        raise RuntimeError(f"the game driver exited {rc}")


def build_teams(showdown: Path, n: int, seed: int, out: Path) -> Path:
    with open(out, "w", encoding="utf-8") as fh:
        subprocess.run(["node", str(DRIVER), "teams", "--showdown", str(showdown), "--n", str(n), "--seed", str(seed)],
                       stdout=fh, check=True, env=node_env())
    return out


def run(showdown: Path, out: Path, *, n: int, seed: int, teams: Optional[Path], n_teams: int, max_turns: int,
        label: str) -> Dict[str, Any]:
    out.mkdir(parents=True, exist_ok=True)
    ensure_built(showdown)
    if teams is None:
        teams = build_teams(showdown, n_teams, seed, out / "teams.json")
    t0 = time.time()
    shapes: collections.Counter = collections.Counter()
    refusals: collections.Counter = collections.Counter()
    findings: collections.Counter = collections.Counter()
    stops: collections.Counter = collections.Counter()
    coverage: collections.Counter = collections.Counter()
    examples: Dict[str, List[dict]] = collections.defaultdict(list)
    n_games = turns = decisions = lines = clean = 0
    reader = LiveReader()
    try:
        for game in games(showdown, teams, n, seed, max_turns):
            n_games += 1
            turns += game["turns"]
            lines += len(game["omni"])
            shapes.update(shape(ln) for ln in game["omni"] if ln)
            if game["sim_error"] or game["stop"]:
                stops[(game["stop"] or "simulator error: " + game["sim_error"].split("\n")[0])[:160]] += 1
            ok = True
            for seat in (0, 1):
                try:
                    r = read_seat(reader, game, seat)
                except ReaderRefusal as exc:  # the process itself died
                    r = {"decisions": 0, "refusal": {"kind": exc.kind, "message": str(exc), "turn": -1}, "findings": [],
                         "coverage": {}}
                    reader.close()
                    reader = LiveReader()
                decisions += r["decisions"]
                coverage.update(r["coverage"])
                where = {"game": game["game"], "seed": game["seed"], "seat": f"p{seat + 1}"}
                if r["refusal"]:
                    ok = False
                    key = f"{r['refusal']['kind']}: {norm(r['refusal']['message'])}"
                    refusals[key] += 1
                    if len(examples["refusal: " + key]) < 3:
                        examples["refusal: " + key].append({**where, **r["refusal"]})
                for cls, detail, turn in r["findings"]:
                    ok = False
                    findings[cls] += 1
                    if len(examples[cls]) < 5:
                        examples[cls].append({**where, "turn": turn, "detail": detail})
            clean += ok
    finally:
        reader.close()
    summary = {
        "check": "generated games through the live reader, the reading against the simulator's truth",
        "label": label, "showdown": str(showdown), "teams": str(teams), "seed": seed,
        "games": n_games, "clean_games": clean, "turns": turns, "protocol_lines": lines, "decisions": decisions,
        "refusals": dict(refusals.most_common()), "findings": dict(findings.most_common()),
        "games_stopped_early": dict(stops.most_common()), "examples": examples, "limits": LIMITS,
        "known_gaps": KNOWN_GAPS, "coverage": dict(sorted(coverage.items())),
        "shapes": dict(sorted(shapes.items())), "seconds": round(time.time() - t0, 1),
        "verdict": "PASS" if n_games and not refusals and not findings else "FAIL",
    }
    (out / "summary.json").write_text(json.dumps(summary, indent=1, sort_keys=True) + "\n")
    return summary


def report(summary: Dict[str, Any]) -> None:
    s = summary
    print(f"[sim] {s['label']}: games={s['games']} turns={s['turns']} decisions={s['decisions']} "
          f"lines={s['protocol_lines']} distinct_line_shapes={len(s['shapes'])} clean_games={s['clean_games']} "
          f"({s['seconds']} s)")
    for k, v in s["games_stopped_early"].items():
        print(f"[sim]   stopped early x{v}: {k}")
    for k, v in s["refusals"].items():
        print(f"[sim] ✗ REFUSED x{v}: {k}")
    for k, v in s["findings"].items():
        ex = s["examples"][k][0]
        print(f"[sim] ✗ {k} x{v}; first: game {ex['game']} {ex['seat']} turn {ex['turn']}: {ex['detail'][:200]}")
    if s["verdict"] == "PASS":
        print("[sim] ✓ every game read from both seats, every decision framed, legal and equal to the simulator's truth.")


def compare(control: Dict[str, Any], subject: Dict[str, Any]) -> Dict[str, Any]:
    """What ``subject`` (a newer simulator's run) shows that ``control`` (the pin's) does not."""
    new_shapes = {k: v for k, v in subject["shapes"].items() if k not in control["shapes"]}
    gone = {k: v for k, v in control["shapes"].items() if k not in subject["shapes"]}
    new_findings = {k: v for k, v in subject["findings"].items() if k not in control["findings"]}
    new_refusals = {k: v for k, v in subject["refusals"].items() if k not in control["refusals"]}
    return {"new_shapes": new_shapes, "shapes_only_in_control": gone, "new_finding_classes": new_findings,
            "new_refusals": new_refusals,
            "verdict": "PASS" if not (new_shapes or new_findings or new_refusals) else "FAIL"}


def main(argv: Optional[List[str]] = None) -> int:
    ap = argparse.ArgumentParser(prog="python -m main.live.sim_scan", description=__doc__.split("\n\n")[0])
    sub = ap.add_subparsers(dest="cmd", required=True)
    r = sub.add_parser("run")
    r.add_argument("--showdown", required=True, help="a BUILT Showdown checkout (dist/sim)")
    r.add_argument("--games", type=int, default=100)
    r.add_argument("--seed", type=int, default=1)
    r.add_argument("--teams", default=None, help="a teams.json from an earlier run (default: build --n-teams)")
    r.add_argument("--n-teams", type=int, default=120)
    r.add_argument("--max-turns", type=int, default=300)
    r.add_argument("--label", default=None)
    r.add_argument("--out", required=True)
    c = sub.add_parser("compare")
    c.add_argument("--control", required=True)
    c.add_argument("--subject", required=True)
    a = ap.parse_args(argv)
    if a.cmd == "run":
        s = run(Path(a.showdown), Path(a.out), n=a.games, seed=a.seed, teams=Path(a.teams) if a.teams else None,
                n_teams=a.n_teams, max_turns=a.max_turns, label=a.label or Path(a.showdown).name)
        report(s)
        return 0 if s["verdict"] == "PASS" else 1
    ctl = json.loads((Path(a.control) / "summary.json").read_text())
    sbj = json.loads((Path(a.subject) / "summary.json").read_text())
    d = compare(ctl, sbj)
    print(f"[sim] {sbj['label']} against {ctl['label']}: {len(d['new_shapes'])} new line shape(s), "
          f"{len(d['shapes_only_in_control'])} only in the control, {len(d['new_finding_classes'])} new finding "
          f"class(es), {len(d['new_refusals'])} new refusal(s)")
    for k, v in sorted(d["new_shapes"].items()):
        print(f"[sim]   NEW  x{v}: {k}")
    for k, v in sorted(d["shapes_only_in_control"].items()):
        print(f"[sim]   GONE x{v}: {k}")
    for k, v in d["new_finding_classes"].items():
        print(f"[sim] ✗ new finding class x{v}: {k}")
    for k, v in d["new_refusals"].items():
        print(f"[sim] ✗ new refusal x{v}: {k}")
    return 0 if d["verdict"] == "PASS" else 1


if __name__ == "__main__":
    sys.exit(main())
