"""THE SHARED PIECE: full states that agree with what one side saw, and the re-roll of one server update from them
under ANY pair of choices (``designs/tools/luck_tracker.md`` §3). The luck tracker calls it with the choices played;
a review of other choices calls :meth:`Reroller.reroll` with others.

Nothing here is a new engine. A STATE is a core input log (``utils.rust_env.successors``: teams, a seed, commands, and
for a state rebuilt on fresh dice its reseed schedule and damage-roll table) cut at the viewer's decision, with the
opponent's choice for that update already fed. States come from two places:

* **the truth** (a banked game: both teams and the seed known): the true log itself;
* **hidden sets** (a game seen from one side): ``main.value_search.honest_worlds``, the leak-honest builder of S'-HONEST
  (Smogon-prior sets Showdown's validator accepts, kept only when a replay on fresh dice reproduces every line the
  viewer was shipped), built once from everything seen by the END of the game.

Either way a die the simulator rolled EARLIER and still holds (a sleep or confusion counter, an Encore) is drawn again
from what the viewer had seen by that decision: the state's last updates are re-matched on fresh dice from the
counter's onset (``pokesim::fresh_dice``: the truth with ``from_segment``, a hidden-set state with its carried
``prefix``). Without that a re-roll of the wake-up turn never varies and an early wake scores no luck.

The re-roll is the env core's playout (``rust_env_playout_*``): each branch reseeds at the viewer's choice, plays the
update, and stops at the viewer's NEXT decision, whose row the forward scores. A choice nobody made (the opponent's
replacement after a faint that did not happen) is the forward's first pick, in every line, the realised one included
(:meth:`Reroller.reroll`'s ``invented``).
"""
from __future__ import annotations

import ctypes
import dataclasses
import hashlib
import json
from dataclasses import dataclass
from typing import Any, Callable, Dict, List, Optional, Sequence, Tuple, Union

import numpy as np

from main.luck.game import ACT, WAIT, Game, GameError, Step, is_decision, step_cmds
from main.value_search import honest_worlds as HW
from main.value_search import info_set as IS

#: ``forward(rows [k, OBS] f32, masks [k, 11] u8) -> [k, 12]``: 11 policy logits, then P(win) of the row's side
Forward = Callable[[np.ndarray, np.ndarray], np.ndarray]

#: tries a segment / re-rolls a state when a held die is drawn again (a state that fails is dropped, counted)
REDRAW_TRIES = 512
REDRAW_REROLLS = 16
#: a redraw's work bound in battle feeds (about half a CPU-second); one that fails inside it is dropped, counted
REDRAW_FEEDS = 20_000


def model_forward(path: str) -> Forward:
    """The checkpoint's forward on the CPU, one thread: policy logits and the win-probability critic."""
    import torch

    from main.play import load_policy
    from main.policy_spectrum.qhat import check_winprob, logits_and_values

    torch.set_num_threads(1)
    model = load_policy(str(path), "cpu")
    check_winprob(model)
    return lambda rows, masks: logits_and_values(model, rows, masks, batch=256)


def seeds_for(key: str, n: int) -> List[str]:
    """``n`` dice seeds, a function of ``key``."""
    out = []
    for i in range(n):
        h = hashlib.sha256(f"luck:{key}:{i}".encode()).digest()
        out.append(",".join(str(int.from_bytes(h[j:j + 2], "big")) for j in (0, 2, 4, 6)))
    return out


@dataclass
class State:
    """A full state at one decision of the viewer: ``log`` replays to it (the opponent's choice for the update fed
    last when it has one); ``world`` names the sampled hidden sets it holds (0 for the truth)."""

    log: dict
    world: int
    #: its held dice were drawn again from what the viewer had seen
    redrawn: bool = False
    #: the opponent's choice in this update is a STAND-IN (it was never seen to choose: asleep, flinched, KO'd first)
    stand_in: bool = False
    #: the log's last command is the opponent's choice for this update
    fed: bool = True
    #: the update reads a die rolled earlier (a sleep counter); ``redrawn`` says whether it was drawn again
    held: bool = False

    def opened(self) -> "State":
        """This state with the opponent's choice for the update left OPEN (the forward answers it)."""
        if not self.fed:
            return self
        cmds = list(self.log["cmds"][:-1])
        lg = dict(self.log, cmds=cmds)
        if lg.get("reseed"):                         # a schedule entry may sit before the command taken out
            lg["reseed"] = [x for x in lg["reseed"] if int(x[0]) < len(cmds)]
        return dataclasses.replace(self, log=lg, fed=False)

    def with_opponent(self, token: Optional[str], opp: str) -> "State":
        """This state with ANOTHER choice of the opponent for the update (``None``: left to the forward)."""
        cmds = list(self.log["cmds"])
        if cmds and cmds[-1].startswith(f"CHOOSE {opp} ") and self.fed:
            cmds.pop()
        if token is not None:
            cmds.append(f"CHOOSE {opp} {token}")
        lg = dict(self.log, cmds=cmds)
        if lg.get("reseed"):
            lg["reseed"] = [x for x in lg["reseed"] if int(x[0]) < len(cmds)]
        return State(log=lg, world=self.world, redrawn=self.redrawn, fed=token is not None, held=self.held)


@dataclass
class Branch:
    """One re-rolled line of one update."""

    state: int                      # index into the states given
    seed: Optional[str]
    #: the viewer's win estimate where the line stops: the forward's P(win) at its next decision, or the result
    value: float
    #: the viewer's lines of the update(s), through the request it stops at (requests dropped)
    lines: List[str]
    ended: bool
    #: opponent choices the line needed that nobody made, answered by the forward's first pick
    invented: int
    row: Optional[np.ndarray] = None


class Reroller:
    """Re-rolls one update from full states (module docstring). One search handle; single caller."""

    def __init__(self, forward: Forward, lib: Any = None):
        from main.value_search.playout import release_lib
        from utils.rust_env.successors import SearchCore

        self.forward = forward
        self.core = SearchCore(lib=lib if lib is not None else release_lib())
        self.rows_forwarded = 0
        self.branches = 0

    def close(self) -> None:
        self.core.close()

    def _forward(self, rows: np.ndarray, masks: np.ndarray) -> np.ndarray:
        """The forward over the DISTINCT (row, mask) pairs (a step no die moves ships one row many times)."""
        key = np.concatenate([np.ascontiguousarray(rows).view(np.uint8).reshape(len(rows), -1),
                              masks.astype(np.uint8)], axis=1)
        v = np.ascontiguousarray(key).view(np.dtype((np.void, key.shape[1]))).ravel()
        _, first, inv = np.unique(v, return_index=True, return_inverse=True)
        self.rows_forwarded += len(first)
        return self.forward(np.ascontiguousarray(rows[first]), np.ascontiguousarray(masks[first]))[inv.ravel()]

    def _open(self, log: dict, side: str, actions: Optional[List[int]], seeds: Sequence[Optional[str]]) -> dict:
        req = {"log": log, "at": len(log["cmds"]), "side": side, "actions": actions, "seeds": list(seeds),
               "stall": None, "max_turns": 999, "keep_cmds": False, "text": side}
        return self.core._cstr(self.core.lib.rust_env_playout_open, json.dumps(req).encode())

    def tokens(self, log: dict, side: str) -> Dict[int, str]:
        """The viewer's legal action indices at the state, each with its choice token."""
        root = self._open(log, side, None, [None])
        return {int(k): v for k, v in root["tokens"].items()}

    def action_of(self, log: dict, side: str, token: str) -> int:
        toks = self.tokens(log, side)
        want = _norm_token(token)
        hit = [a for a, t in toks.items() if _norm_token(t) == want]
        if not hit and want == "move hiddenpower":           # a client's untyped Hidden Power: the set holds one
            hit = [a for a, t in toks.items() if _norm_token(t).startswith("move hiddenpower")]
        if len(hit) != 1:
            raise GameError(f"the choice {token!r} is not one of the state's legal choices {sorted(toks.values())}")
        return hit[0]

    def opponent_odds(self, state: State, side: str) -> List[float]:
        """The forward's odds for the OPPONENT's choice in this update, from the opponent's seat in this state, in
        rank order (``root_rank``'s order: the likeliest first). For a comparison of two of OUR choices made without
        knowing theirs: re-roll each under ``root_rank=[r]`` for the ranks that carry the odds and weigh the lines by
        them. Empty when the opponent has no choice in this update."""
        from utils.rust_env.successors import _raise

        st = state.opened()
        root = self._open(st.log, side, None, [None])
        if not root.get("other_open"):
            return []
        me = 0 if side == "p1" else 1
        nb = int(root["branches"])
        cap = 2 * nb
        rows = np.empty((cap, self.core.obs_dim), dtype=np.float32)
        masks = np.empty((cap, ACT), dtype=np.uint8)
        who = np.empty(cap, dtype=np.uint32)
        acts = np.zeros(cap, dtype=np.int32)
        with self.core._lock:
            k = self.core.lib.rust_env_playout_step(self.core._h, acts.ctypes.data, 0, rows.ctypes.data,
                                                    masks.ctypes.data, who.ctypes.data, cap)
            if k == ctypes.c_size_t(-1).value:
                _raise(self.core.lib)
        i = next((j for j in range(int(k)) if int(who[j]) % 2 != me), None)
        if i is None:
            return []
        r = self._forward(rows[i:i + 1], masks[i:i + 1])[0]
        lg = np.where(masks[i].astype(bool), r[:ACT].astype(np.float64), -np.inf)
        p = np.exp(lg - lg.max())
        p = p / p.sum()
        return sorted((float(x) for x in p if x > 0), reverse=True)

    def reroll(self, states: Sequence[State], side: str, action: Union[int, str],
               seeds: Sequence[Sequence[Optional[str]]], keep_rows: bool = False,
               invent: str = "first", root_rank: Optional[Sequence[Optional[int]]] = None) -> List[Branch]:
        """Every state's update under the viewer's ``action`` (an action index or a choice token) and the opponent's
        choice the state holds, once per seed in ``seeds[i]`` (``None``: the state's own dice, the realised line).
        Each line stops at the viewer's next decision or the end of the game. ``invent``: the forward's ``first`` or
        ``second`` legal pick for an opponent choice nobody made (the second is a sensitivity read). ``root_rank[i]``
        (a state whose log leaves the opponent's choice for THIS update open, :meth:`State.opened`): the opponent
        plays the forward's pick of that rank (0 the first) among its legal choices, the same in every line."""
        if invent not in ("first", "second"):
            raise ValueError(f"invent={invent!r}")
        from utils.rust_env.successors import _raise

        me = 0 if side == "p1" else 1
        out: List[Branch] = []
        for si, st in enumerate(states):
            sd = list(seeds[si])
            if not sd:
                continue
            a = action if isinstance(action, int) else self.action_of(st.log, side, action)
            root = self._open(st.log, side, [int(a)], sd)
            nb = int(root["branches"])
            cap = 2 * nb
            rows = np.empty((cap, self.core.obs_dim), dtype=np.float32)
            masks = np.empty((cap, ACT), dtype=np.uint8)
            who = np.empty(cap, dtype=np.uint32)
            acts = np.zeros(cap, dtype=np.int32)
            val: List[Optional[float]] = [None] * nb
            kept: List[Optional[np.ndarray]] = [None] * nb
            invented = [0] * nb
            n = 0
            rank = root_rank[si] if root_rank is not None else None
            first = True
            while True:
                with self.core._lock:
                    k = self.core.lib.rust_env_playout_step(self.core._h, acts.ctypes.data, n, rows.ctypes.data,
                                                            masks.ctypes.data, who.ctypes.data, cap)
                    if k == ctypes.c_size_t(-1).value:
                        _raise(self.core.lib)
                if k == 0:
                    break
                k = int(k)
                sides = who[:k].astype(np.int64) % 2
                brs = who[:k].astype(np.int64) // 2
                mine = {int(x) for x in brs[sides == me]}
                # the rows that matter: the viewer's next decision (its estimate) and a choice only the opponent has
                # (one nobody made); an opponent row beside the viewer's own is the NEXT update's and is never read
                need = [i for i in range(k) if val[int(brs[i])] is None
                        and (sides[i] == me or int(brs[i]) not in mine)]
                acts[:k] = masks[:k].argmax(axis=1).astype(np.int32)        # any legal answer for a line left behind
                if need:
                    r = self._forward(rows[need], masks[need])
                    for j, i in enumerate(need):
                        b = int(brs[i])
                        if sides[i] == me:
                            val[b] = float(r[j, ACT])
                            if keep_rows:
                                kept[b] = rows[i].copy()
                        else:
                            lg = np.where(masks[i].astype(bool), r[j, :ACT].astype(np.float64), -np.inf)
                            if first and rank is not None:      # the opponent's own choice for this update, unseen
                                order = [int(x) for x in np.argsort(-lg, kind="stable") if np.isfinite(lg[int(x)])]
                                if rank >= len(order):
                                    raise GameError(f"the opponent has {len(order)} legal choices, rank {rank} asked")
                                acts[i] = order[rank]
                                continue
                            invented[b] += 1
                            pick = int(lg.argmax())
                            if invent == "second" and int(masks[i].sum()) > 1:
                                lg[pick] = -np.inf
                                pick = int(lg.argmax())
                            acts[i] = pick
                first = False
                n = k
                if all(v is not None for v in val):
                    break                       # every line reached the viewer's next decision: abandon the rest
            res = self.core._cstr(self.core.lib.rust_env_playout_results)
            for b, br in enumerate(res["branches"]):
                v, ended = val[b], False
                if v is None:
                    e = br["end"]
                    if e is None:
                        raise GameError("a re-rolled line neither reached a decision nor ended")
                    v = 0.5 if (e["truncated"] or e["winner"] is None) else (1.0 if int(e["winner"]) == me else 0.0)
                    ended = True
                out.append(Branch(state=si, seed=sd[int(br["seed"])], value=float(v),
                                  lines=_cut(br.get("text") or [], ended), ended=ended, invented=invented[b],
                                  row=kept[b]))
            self.branches += nb
        return out


def _norm_token(t: str) -> str:
    kind, _, rest = t.strip().partition(" ")
    return kind + " " + "".join(c for c in rest.lower() if c.isalnum())


def _cut(text: Sequence[str], ended: bool) -> List[str]:
    """A branch's lines through the viewer's next DECISION request (a line stepped past it keeps playing), requests
    dropped; an update in which only the opponent chose starts after a :data:`WAIT` marker."""
    out = []
    for ln in text:
        if ln.startswith("|request|"):
            if is_decision(ln):
                if not ended:
                    break
            elif '"wait"' in ln:
                out.append(WAIT)
            continue
        out.append(ln)
    return out


# ------------------------------------------------------------------------------------------------ the states
def held_dice(info: IS.InfoSet) -> List[List[int]]:
    """Per segment, the onsets (earlier segments) of the dice the simulator rolled earlier, still holds, and reads
    in the update resolving INTO that segment: a sleep counter (not Rest's) of a Pokemon that is ACTIVE, and an active
    Pokemon's confusion, Encore, Disable, partial trap, Outrage-family lock or Uproar. It is
    ``info_set.backtrack``'s reading of the viewer's lines with two differences, both about what a RE-ROLL of this
    update can show: a sleeping Pokemon on the bench rolls nothing (its counter is left as it is until it is back),
    and a pending Future Sight is left out (its damage was rolled at the cast; that roll's luck is not scored)."""
    segs = info.segments()
    live: Dict[Tuple[str, str, str], int] = {}
    active: Dict[str, str] = {}
    pos: Dict[str, Tuple[str, str]] = {}
    lock_left: Dict[Tuple[str, str], int] = {}
    out: List[List[int]] = []
    toid = IS.toid
    for s, seg in enumerate(segs):
        out.append(sorted({v for (sd, nick, c), v in live.items() if v < s and active.get(sd) == nick}))
        for ln in seg:
            p = ln.split("|")
            if len(p) < 3:
                continue
            who = IS._mon(p[2])
            if who is None:
                continue
            kind, rest = p[1], p[3:]
            tags = [t for t in rest if t.startswith("[")]
            if kind in ("switch", "drag", "replace"):
                old = pos.get(p[2].split(":")[0])
                if old is not None and kind != "replace":
                    for c in ("confusion", "encore", "disable", "trap", "lock", "uproar"):
                        live.pop((old[0], old[1], c), None)
                    lock_left.pop(old, None)
                pos[p[2].split(":")[0]] = who
                active[who[0]] = who[1]
            elif kind == "faint":
                for c in ("slp", "confusion", "encore", "disable", "trap", "lock", "uproar"):
                    live.pop((who[0], who[1], c), None)
            elif kind == "-status" and rest and rest[0] == "slp" and not any("Rest" in t for t in tags):
                live[(who[0], who[1], "slp")] = s
            elif kind == "-curestatus" and rest and rest[0] == "slp":
                live.pop((who[0], who[1], "slp"), None)
            elif kind == "-start" and rest:
                what = toid(rest[0])
                if what == "confusion":
                    live[(who[0], who[1], "confusion")] = s
                    live.pop((who[0], who[1], "lock"), None)
                elif what in ("encore", "disable", "uproar"):
                    live[(who[0], who[1], what)] = s
            elif kind == "-end" and rest:
                what = toid(rest[0])
                if what in ("confusion", "encore", "disable", "uproar"):
                    live.pop((who[0], who[1], what), None)
                elif any(toid(t) == what or toid("move: " + t) == what for t in IS.TRAPS):
                    live.pop((who[0], who[1], "trap"), None)
            elif kind == "-activate" and rest and any(toid(rest[0]) == toid("move: " + t) for t in IS.TRAPS):
                live.setdefault((who[0], who[1], "trap"), s)
            elif (kind == "move" and rest and toid(rest[0]) in IS.LOCKS
                  and not any(t.startswith("[from]") for t in tags)):
                live[(who[0], who[1], "lock")] = s
                lock_left[who] = 3
        for w in list(lock_left):
            lock_left[w] -= 1
            if lock_left[w] <= 0:
                live.pop((w[0], w[1], "lock"), None)
                del lock_left[w]
    return out


class TruthStates:
    """States of a banked game: the true log, its held dice drawn again (module docstring)."""

    def __init__(self, game: Game, redraws: int = 4):
        if game.truth is None:
            raise GameError("the game carries no truth")
        self.game = game
        self.redraws = int(redraws)
        self.onsets = held_dice(game.info)
        self.dropped = 0
        self.held_not_redrawn = 0
        self._m: Optional[HW.Matcher] = None
        self.worlds = 1

    def close(self) -> None:
        if self._m is not None:
            self._m.close(check=False)
            self._m = None

    def base(self, st: Step) -> State:
        g = self.game
        lo, partner, _later = step_cmds(g.truth_off, g.truth["cmds"], st, g.side)
        cmds = list(g.truth["cmds"][:lo]) + ([partner] if partner else [])
        return State(log=dict(g.truth, cmds=cmds), world=0, fed=partner is not None)

    def realised(self, st: Step, every: bool = False) -> List[Tuple[State, Optional[str], int]]:
        """``(state, seed, world)`` whose re-roll IS the realised update: the true log on its own dice."""
        return [(self.base(st), None, 0)]

    def stand_in(self, st: Step) -> bool:
        """With the truth every choice is known, executed or not."""
        return False

    def at(self, st: Step) -> List[State]:
        """The states the step is re-rolled from: the true one, or ``redraws`` with its held dice drawn again."""
        g = self.game
        base = self.base(st)
        held = self.onsets[st.writes[0]] if st.writes[0] < len(self.onsets) else []
        if not held or self.redraws <= 0:
            return [base]
        info = g.prefix(st.k)
        hdr = HW.Scaffold.of(info).header
        if self._m is None:
            self._m = HW.Matcher(hdr)
        else:
            self._m._send("INFOSET " + hdr)
        t = g.truth
        theirs = [c.split(" ", 2)[2] for c in base.log["cmds"] if c.startswith(f"CHOOSE {info.opp} ")]
        if base.fed:
            theirs = theirs[:-1]
        out = []
        for m in range(self.redraws):
            job = {"label": f"k{st.k}m{m}", "formatid": t["format_id"],
                   "p1": {"name": t["names"][0], "team": t["teams"][0]},
                   "p2": {"name": t["names"][1], "team": t["teams"][1]},
                   "dice": f"luck:{info.key()}:{m}", "tries": REDRAW_TRIES, "rerolls": REDRAW_REROLLS, "rolls": True,
                   "prev_backtrack": False, "theirs": theirs, "from_segment": int(min(held)), "seed0": t["seed"],
                   "max_feeds": REDRAW_FEEDS}
            r = self._m([job])[0]
            if not r["ok"]:
                self.dropped += 1
                continue
            lg = {"format_id": t["format_id"], "seed": r["seed"], "names": t["names"], "teams": t["teams"],
                  "cmds": list(r["cmds"]) + (base.log["cmds"][-1:] if base.fed else []),
                  "reseed": [list(x) for x in r["reseed"]]}
            if r["rolls"]:
                lg["rolls"] = [list(x) for x in r["rolls"]]
            out.append(State(log=lg, world=0, redrawn=True, fed=base.fed, held=True))
        if not out:
            self.held_not_redrawn += 1
            return [State(log=base.log, world=0, fed=base.fed, held=True)]
        return out
