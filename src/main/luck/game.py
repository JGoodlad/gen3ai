"""A GAME AS ONE SIDE SAW IT, cut into STEPS (``designs/tools/luck_tracker.md`` §2).

A :class:`Game` is the viewer's information set through the game's last write (``main.value_search.info_set``: its
lines, requests included, split into the WRITES the server shipped; its own commands), the observation row and mask at
each of its decisions, and the result. A STEP is one server update the viewer chose in: from its decision ``k`` to its
next decision (or the end of the game). An update in which only the opponent chose (its replacement after a faint,
while the viewer waits) belongs to the step it follows.

With the TRUTH (a banked game: both teams, the seed, every command) the game also carries the true core input log,
its commands normalised so that within one update the opponent's choice comes first (the order the fresh-dice matcher
feeds them, ``pokesim::fresh_dice``): the order of two simultaneous choices draws no die.
"""
from __future__ import annotations

import base64
import json
from dataclasses import dataclass, field
from typing import Dict, List, Optional, Sequence, Tuple

import numpy as np

from main.value_search import info_set as IS

ACT = 11
#: in a line's text: what follows was written by an update in which only the opponent chose
WAIT = "<only the opponent chooses>"


class GameError(ValueError):
    """A game this tracker cannot read, named."""


@dataclass
class Step:
    """The viewer's decision ``k`` and the update it resolves."""

    k: int
    turn: int
    #: the segment (write) whose last line is this decision's request
    seg: int
    #: the viewer's choice token (``move thunderbolt``, ``switch Flygon``); None: the game ended before it answered
    cmd: Optional[str]
    #: the segments this step's updates wrote (the first is the update the viewer chose in; the rest are updates in
    #: which only the opponent chose); empty when ``cmd`` is None
    writes: List[int] = field(default_factory=list)
    #: True when the step's last write ends the game
    ends: bool = False


@dataclass
class Game:
    info: IS.InfoSet                    # through the LAST write (the final one may hold no request)
    steps: List[Step]
    rows: np.ndarray                    # [K, OBS] float32, the viewer's row at each decision
    masks: np.ndarray                   # [K, 11] uint8
    #: the viewer's result on the win scale (1 win, 0 loss, 0.5 tie); None when the lines name no winner
    result: Optional[float]
    #: ``played`` (the last update ended it), ``forfeit`` (a forfeit or a forced loss: no die decided the end),
    #: ``inconclusive`` (the add-on's mark: the result is not to be counted) or ``open`` (the lines stop before any
    #: result)
    ended_by: str
    source: str
    #: the true core input log (commands normalised, module docstring), or None for a game seen from one side only
    truth: Optional[dict] = None
    #: ``truth["cmds"]``'s start index of the commands that resolve INTO each segment (``len(segments) + 1`` entries)
    truth_off: List[int] = field(default_factory=list)
    notes: List[str] = field(default_factory=list)

    @property
    def side(self) -> str:
        return self.info.side

    @property
    def segments(self) -> List[List[str]]:
        return self.info.segments()

    def prefix(self, k: int) -> IS.InfoSet:
        """I at decision ``k``: the lines through its request, the commands before it."""
        segs = self.segments
        n = sum(len(s) for s in segs[: self.steps[k].seg + 1])
        return IS.InfoSet(format_id=self.info.format_id, names=self.info.names, side=self.info.side,
                          team=self.info.team, lines=self.info.lines[:n], cmds=self.info.cmds[:k])

    def step_lines(self, k: int) -> List[str]:
        """The lines the step's updates shipped the viewer."""
        segs = self.segments
        return [ln for s in self.steps[k].writes for ln in segs[s]]


def is_decision(request_line: str) -> bool:
    """A ``|request|`` line that asks for a choice (not ``"wait":true``, not an empty request)."""
    body = request_line[len("|request|"):]
    if not body.strip():
        return False
    rq = json.loads(body)
    return not rq.get("wait") and ("active" in rq or "forceSwitch" in rq)


def result_of(lines: Sequence[str], names: Sequence[str], side: str) -> Tuple[Optional[float], str]:
    """``(result, ended_by)`` off the viewer's lines (module docstring)."""
    me = names[0 if side == "p1" else 1]
    forfeit = any("forfeited" in ln or "lost due to inactivity" in ln for ln in lines if ln.startswith("|-message|"))
    for ln in reversed(lines):
        if ln.startswith("|win|"):
            return (1.0 if ln[len("|win|"):] == me else 0.0), ("forfeit" if forfeit else "played")
        if ln == "|tie" or ln.startswith("|tie|"):
            return 0.5, ("forfeit" if forfeit else "played")
    return None, "open"


def build_steps(info: IS.InfoSet) -> List[Step]:
    """The viewer's decisions and the writes of each step, off its own lines and commands alone."""
    segs = info.segments()
    dec = [s for s, seg in enumerate(segs) if seg and seg[-1].startswith("|request|") and is_decision(seg[-1])]
    if len(info.cmds) not in (len(dec), len(dec) - 1):
        raise GameError(f"{len(dec)} decisions and {len(info.cmds)} commands: every decision but the last must be "
                        "answered")
    steps = []
    for k, s in enumerate(dec):
        cmd = info.cmds[k] if k < len(info.cmds) else None
        nxt = dec[k + 1] if k + 1 < len(dec) else len(segs) - 1
        writes = list(range(s + 1, nxt + 1)) if cmd is not None else []
        ends = bool(writes) and k + 1 == len(dec) and not segs[-1][-1].startswith("|request|")
        steps.append(Step(k=k, turn=IS.turn_of([ln for sg in segs[: s + 1] for ln in sg]), seg=s, cmd=cmd,
                          writes=writes, ends=ends))
    return steps


# ------------------------------------------------------------------------------------------------ a banked game
def log_of_capture(cap: dict) -> dict:
    """A ``ws_frontend`` capture (``{"seed", "commands"}``: the seeded START and every CHOOSE) as a core input log."""
    cmds = [c for c in cap["commands"] if c != "END"]
    if not cmds or not cmds[0].startswith("START "):
        raise GameError("a capture with no START")
    start = json.loads(cmds[0][len("START "):])
    seed = cap.get("seed", start.get("seed"))
    if seed is None:
        raise GameError("an unseeded capture does not replay")
    if isinstance(seed, list):
        seed = ",".join(str(int(x)) for x in seed)
    return {"format_id": start["formatid"], "seed": str(seed), "names": [start["p1"]["name"], start["p2"]["name"]],
            "teams": [start["p1"]["team"], start["p2"]["team"]], "cmds": cmds[1:]}


def _toid(x: str) -> str:
    return "".join(c for c in x.lower() if c.isalnum())


def _nicks(res: dict, v: int) -> Dict[str, str]:
    """``{id: nickname}`` of side ``v``'s team, off its first request."""
    for side, lines in res["chunks"]:
        if side != v:
            continue
        for ln in lines:
            if ln.startswith("|request|") and '"side"' in ln:
                rq = json.loads(ln[len("|request|"):])
                return {_toid(p["ident"].split(": ", 1)[1]): p["ident"].split(": ", 1)[1]
                        for p in rq["side"]["pokemon"]}
    return {}


def _canon(cmd: str, nicks: Dict[str, str]) -> str:
    """A command with a switch named as the core's own token names it (``switch Tyranitar``): a client may send any
    spelling the simulator resolves, the playout's replay takes the token."""
    head, side, tok = cmd.split(" ", 2)
    if tok.startswith("switch "):
        name = tok[len("switch "):]
        tok = "switch " + nicks.get(_toid(name), name)
    return f"{head} {side} {tok}"


def _pauses(res: dict) -> Tuple[List[List[bool]], List[List[int]]]:
    """``(asked, refused)``: per side, per PAUSE of the battle, whether the side was asked to choose there, and how
    many of its choices the simulator REFUSED at that pause (``|error|[Unavailable choice]``: a switch out of a trap
    the request could not rule out; the side is then asked again, alone)."""
    asked: List[List[bool]] = [[], []]
    refused: List[List[int]] = [[], []]
    err = [False, False]
    for side, lines in res["chunks"]:
        for ln in lines:
            if ln.startswith("|error|[Unavailable choice]") or ln.startswith("|error|[Invalid choice]"):
                err[side] = True
            elif ln.startswith("|request|"):
                if err[side] and asked[side]:
                    refused[side][-1] += 1
                    asked[side][-1] = is_decision(ln)
                else:
                    asked[side].append(is_decision(ln))
                    refused[side].append(0)
                err[side] = False
    return asked, refused


def normalise(log: dict, res: dict, side: str) -> Tuple[List[str], List[int]]:
    """``(cmds, off)``: the log's commands grouped by update with the opponent's first, and per viewer segment the
    start index of the commands resolving into it. The grouping is read off both sides' requests: at each pause every
    side is shipped a request, and the sides asked to choose each answer once. A choice the simulator REFUSED changes
    nothing in the battle: the opponent's is dropped (the viewer never saw it); the viewer's own stays, as an update
    of its own that writes the refusal and asks again."""
    me, opp = (0, 1) if side == "p1" else (1, 0)
    asked, refused = _pauses(res)
    if len(asked[0]) != len(asked[1]):
        raise GameError(f"the two sides were shipped {len(asked[0])} and {len(asked[1])} requests")
    queue = {0: [_canon(c, _nicks(res, 0)) for c in log["cmds"] if c.startswith("CHOOSE p1 ")],
             1: [_canon(c, _nicks(res, 1)) for c in log["cmds"] if c.startswith("CHOOSE p2 ")]}
    if len(queue[0]) + len(queue[1]) != len(log["cmds"]):
        raise GameError("a log with a forced loss or an unknown command")
    out: List[str] = []
    off = [0, 0]                      # segment 0 is START's write; segment 1's commands start at 0
    pos = {0: 0, 1: 0}
    for r in range(len(asked[0])):
        if asked[opp][r]:
            pos[opp] += refused[opp][r]             # the opponent's refused choices: dropped
            if pos[opp] < len(queue[opp]):
                out.append(queue[opp][pos[opp]])
                pos[opp] += 1
        if asked[me][r]:
            for _ in range(refused[me][r]):         # each of the viewer's writes its own segment (the refusal)
                if pos[me] < len(queue[me]):
                    out.append(queue[me][pos[me]])
                    pos[me] += 1
                    off.append(len(out))
            if pos[me] < len(queue[me]):
                out.append(queue[me][pos[me]])
                pos[me] += 1
        off.append(len(out))
    if pos[0] != len(queue[0]) or pos[1] != len(queue[1]):
        raise GameError("commands left over after every request was answered")
    return out, off


def from_log(log: dict, side: str, source: str = "log") -> Game:
    """A banked game (a core input log: both teams, the seed, every command) as ``side`` saw it, with the truth."""
    from agents.battle.core_replay import run_core
    from agents.info_levers import revealed as RV

    if any(c.startswith("FORCELOSE") for c in log["cmds"]):
        raise GameError("a game ended by a forced loss")
    viewer = 0 if side == "p1" else 1
    rec, _ = IS._recorded(log, len(log["cmds"]), side, label="luck")
    res = run_core([rec], trackers=True, obs=True)[0]
    if not res["ok"]:
        raise GameError(f"the log does not replay: {res.get('error')}")
    cmds, off = normalise(log, res, side)
    norm = dict(log, cmds=cmds)
    rec2, _ = IS._recorded(norm, len(cmds), side, label="luck_norm")
    res2 = run_core([rec2], trackers=True, obs=True)[0]
    lines = RV.viewer_lines(res, viewer)
    if not res2["ok"] or RV.viewer_lines(res2, viewer) != lines:
        raise GameError("the log's commands, reordered within their updates, replay another battle")
    ours = tuple(c.split(" ", 2)[2] for c in cmds if c.startswith(f"CHOOSE {side} "))
    info = IS.InfoSet(format_id=str(log["format_id"]), names=(str(log["names"][0]), str(log["names"][1])), side=side,
                      team=str(log["teams"][viewer]), lines=tuple(lines), cmds=ours)
    steps = build_steps(info)
    ent = [e for e in res["trackers"][viewer] if "obs" in e]
    if len(ent) != len(steps):
        raise GameError(f"{len(ent)} rows for {len(steps)} decisions")
    rows = np.stack([np.frombuffer(base64.b64decode(e["obs"]["b64"]), dtype="<f4") for e in ent]).astype(np.float32)
    masks = np.array([[int(x) for x in e["mask"]] for e in ent], dtype=np.uint8)
    result, ended = result_of(lines, info.names, side)
    g = Game(info=info, steps=steps, rows=rows, masks=masks, result=result, ended_by=ended, source=source,
             truth=norm, truth_off=off)
    if len(off) < len(g.segments) + 1:
        raise GameError(f"{len(off) - 1} command groups for {len(g.segments)} writes")
    return g


def from_capture(path: str, side: str) -> Game:
    with open(path) as f:
        return from_log(log_of_capture(json.load(f)), side, source=str(path))


def step_cmds(off: Sequence[int], cmds: Sequence[str], st: Step, side: str) -> Tuple[int, Optional[str], List[str]]:
    """For a step and a trajectory's (``cmds``, ``off``): ``(start, the opponent's choice in the viewer's update or
    None, the opponent's choices in the step's later updates)``. ``start`` is the index of the update's first command."""
    if not st.writes:
        raise GameError(f"step {st.k} resolves nothing")
    s0 = st.writes[0]
    lo, hi = off[s0], off[s0 + 1]
    grp = list(cmds[lo:hi])
    mine = f"CHOOSE {side} "
    if not grp or not grp[-1].startswith(mine) or grp[-1][len(mine):] != st.cmd:
        raise GameError(f"step {st.k}: the update's commands {grp} do not end with the viewer's {st.cmd!r}")
    if len(grp) > 2 or (len(grp) == 2 and grp[0].startswith(mine)):
        raise GameError(f"step {st.k}: an update of {grp}")
    partner = grp[0] if len(grp) == 2 else None
    later = [c for s in st.writes[1:] for c in cmds[off[s]:off[s + 1]]]
    if any(c.startswith(mine) for c in later):
        raise GameError(f"step {st.k}: a later update holds a viewer command")
    return lo, partner, later
