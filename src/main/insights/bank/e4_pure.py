"""E4 of the EXPLOSION test (the label cause), the PURE part: numpy and the standard library only.

The rule and its Amendment 2 are ``~/.cache/gen3ai/handoffs/explosion_2026-12-25/VERDICT_RULE.md``. For each
non-forced decision row of our seat, the WINDOW is our own protocol record from that row's request to our next
non-forced request; what happens in it decides which class the opponent's chosen move belongs to:

* :func:`windows`: one seat's record -> per non-wait request, what its window holds (the opposing mover, its
  moves, its faint, opposing switch-ins, our forced requests);
* :func:`classify`: (the window, the opponent's chosen move) -> the class (i) .. (v) of Amendment 2.4;
* :func:`matched_mean`: the control's mean matched to another class by species (Amendment 2.6), as a statistic of
  per-game sums so that :func:`bank_pure.boot` resamples it.
"""
from __future__ import annotations

import dataclasses
import json
from typing import Dict, List, Optional, Sequence, Tuple

import numpy as np

from main.insights.bank import bank_pure as P

BOOM_IDS = ("explosion", "selfdestruct")
BATON_PASS = "batonpass"
#: Class codes. 0 = the choice is not a named move (left out).
NOT_A_MOVE, BOOM, BATON, FAINT_REPLACED, CONTROL, OURS_FORCED, OTHER = 0, 1, 2, 3, 4, 5, 6
CLASS_NAMES = {BOOM: "(i) Explosion / Self-Destruct", BATON: "(ii) Baton Pass",
               FAINT_REPLACED: "(iii) another move, the mover fainted and was replaced",
               CONTROL: "(iv) control: another move, no switch-in, no faint, no forced request of ours",
               OURS_FORCED: "(v) another move, a forced request of ours in the window (described)",
               OTHER: "other (e.g. a move then our Roar)"}


@dataclasses.dataclass
class Window:
    force: bool                  # this request is a forced one (no class is read on it)
    turn: int
    closed: bool                 # a later non-forced request of ours ends it (False: the game ended)
    mover: Optional[str]         # the opposing active's nickname at the request
    mover_species: Optional[str]  # its species id, from its switch line
    mover_moves: Tuple[str, ...]  # the mover's own move lines in the window, in order, before its faint
    mover_fainted: bool
    switch_after_faint: bool     # an opposing switch-in after the mover's faint, inside the window
    opp_switch_in: bool          # any opposing switch / drag / replace inside the window
    ours_forced: bool            # a forced request of ours inside the window
    ours_fainted: bool


def _side_nick(field: str) -> Tuple[str, str]:
    side, _, nick = field.partition(":")
    return side.strip()[:2], nick.strip()


def windows(lines: Sequence[str], me: str) -> List[Window]:
    """``lines``: one seat's protocol lines; ``me``: ``"p1"`` or ``"p2"``. -> one :class:`Window` per non-wait
    request, in order (the same requests :func:`bank_pure.walk_record` returns)."""
    foe = "p2" if me == "p1" else "p1"
    reqs: List[Tuple[int, int, bool]] = []          # (line position, turn, force)
    events: List[Tuple[int, str, str, str, str]] = []  # (position, kind, side, nick, move)
    active: Dict[str, str] = {}
    active_sp: Dict[str, str] = {}
    act_at: List[Tuple[Optional[str], Optional[str]]] = []
    turn = 0
    for i, t in enumerate(lines):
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
                reqs.append((i, turn, bool(rq.get("forceSwitch"))))
                act_at.append((active.get(foe), active_sp.get(foe)))
        elif tag in ("switch", "drag", "replace") and len(p) > 3:
            side, nick = _side_nick(p[2])
            active[side] = nick
            active_sp[side] = P.to_id(p[3].split(",")[0])
            events.append((i, "switch", side, nick, ""))
        elif tag == "move" and len(p) > 3:
            side, nick = _side_nick(p[2])
            mid = P.to_id(p[3])
            src = [P.to_id(x[len("[from]"):]) for x in p[4:] if x.startswith("[from]")]
            if all(x in (mid, "lockedmove") for x in src):          # a called move is not the mover's own
                events.append((i, "move", side, nick, P.fold_hp(mid)))
        elif tag == "faint" and len(p) > 2:
            side, nick = _side_nick(p[2])
            events.append((i, "faint", side, nick, ""))
    pos = [e[0] for e in events]
    out: List[Window] = []
    for k, (li, tn, force) in enumerate(reqs):
        nxt = next((reqs[j] for j in range(k + 1, len(reqs)) if not reqs[j][2]), None)
        end = nxt[0] if nxt else len(lines)
        ours_forced = any(reqs[j][2] for j in range(k + 1, len(reqs)) if reqs[j][0] < end)
        mover, mover_sp = act_at[k]
        a = int(np.searchsorted(pos, li, side="right"))
        b = int(np.searchsorted(pos, end, side="left"))
        mv: List[str] = []
        fainted = switch_after = opp_sw = ours_fnt = False
        for (_i, kind, side, nick, m) in events[a:b]:
            if side == foe:
                if kind == "switch":
                    opp_sw = True
                    if fainted:
                        switch_after = True
                elif kind == "faint" and nick == mover and not fainted:
                    fainted = True
                elif kind == "move" and nick == mover and not fainted:
                    mv.append(m)
            elif side == me and kind == "faint":
                ours_fnt = True
        out.append(Window(force, tn, nxt is not None, mover, mover_sp, tuple(mv), fainted, switch_after, opp_sw,
                          ours_forced, ours_fnt))
    return out


def chosen_move(cmd: Optional[str]) -> Optional[str]:
    """The opponent's logged command -> the chosen move's folded id, or None (a switch, a numeric index, none)."""
    if not cmd or not cmd.startswith("move "):
        return None
    arg = cmd[5:].strip()
    if not arg or arg.isdigit():
        return None
    return P.fold_hp(P.to_id(arg))


def classify(w: Window, move: Optional[str]) -> int:
    """Amendment 2.4: the class of the opponent's chosen ``move`` (folded id) on a non-forced row's window."""
    if move is None:
        return NOT_A_MOVE
    if move in BOOM_IDS:
        return BOOM
    if move == BATON_PASS:
        return BATON
    if w.mover_fainted and w.switch_after_faint:
        return FAINT_REPLACED
    if not w.opp_switch_in and not w.mover_fainted:
        if w.ours_forced:
            return OURS_FORCED
        if w.closed:
            return CONTROL
    return OTHER


# ------------------------------------------------------------------------------------------------ the matching
def matched_columns(game: np.ndarray, species: np.ndarray, is_target: np.ndarray, is_control: np.ndarray,
                    value: np.ndarray) -> Tuple[np.ndarray, np.ndarray, np.ndarray]:
    """Per-game sums for the species-matched control: columns [target count | control value sum | control count]
    for every species, in blocks of S. -> (games, sums [G, 3S], species)."""
    sp = np.unique(species[is_target | is_control])
    S = len(sp)
    j = np.searchsorted(sp, species)
    cols = np.zeros((len(game), 3 * S))
    r = np.arange(len(game))
    t = is_target & (j < S)
    c = is_control & (j < S)
    cols[r[t], j[t]] = 1.0
    cols[r[c], S + j[c]] = value[c]
    cols[r[c], 2 * S + j[c]] = 1.0
    keep = t | c
    g, sums = P.group_sums(cols[keep], game[keep])
    return g, sums, sp


def stat_matched(s: np.ndarray) -> np.ndarray:
    """sum_s w_s * mean_control(s), w_s = the target's share of species s among species with a control turn."""
    S = s.shape[-1] // 3
    tc, cv, cn = s[..., :S], s[..., S:2 * S], s[..., 2 * S:]
    have = cn > 0
    w = np.where(have, tc, 0.0)
    mean = np.where(have, cv / np.where(have, cn, 1.0), 0.0)
    return (w * mean).sum(-1) / w.sum(-1)
