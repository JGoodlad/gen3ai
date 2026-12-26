"""THE TWO JUDGES of a departure from the network's pick (``designs/tools/luck_judges.md``): what a choice was worth
against the pick on the same turn, before the opponent's choice and the dice were known.

* **Judge A, one step** (:func:`one_step`): ``E(choice) - E(pick)``, the expected NEXT win estimate
  (``expect.expected``), on states that agree with what was visible at that turn, the opponent by the network's odds,
  the same dice for both: paired.
* **Judge B, playouts** (:class:`Playouts`): from the SAME states both choices are played to the END, every later
  decision of both sides the network's greedy pick; the opponent's choice in the judged update is drawn from the
  network's odds (the same draw for both choices). Win rate (choice) - win rate (pick).

Neither is shown as a verdict unless its test passed (the doc's registration). The third action scored beside the
two (:func:`placebo_action`) is the test's negative control: a choice nobody played, at the same decision.

``python -m main.luck.judge run --list <captures.txt> --out <lines.jsonl> --model <zip> --side both`` judges every
departure of banked games, one JSON line per seat-game, resumable.
"""
from __future__ import annotations

import argparse
import hashlib
import json
import os
import pickle
import sys
import time
from typing import Any, Dict, Iterator, List, Optional, Sequence, Tuple

import numpy as np

from main.luck import engine as E
from main.luck import expect as X
from main.luck import fit as FT
from main.luck.game import ACT, Game, GameError, Step
from main.luck.judge_stats import FLOOR, WIDEN, clear
from main.value_search import info_set as IS

#: the judged update's opponent: the ranks of the network's odds that carry MASS of them, at most MAX_RANKS
MASS, MAX_RANKS = 0.9, 4
#: a playout that runs this many turns past the judged turn is cut and counted half a win (reported)
HORIZON = 150
SCHEMA = "gen3_judge_lines_v1"


# ------------------------------------------------------------------------------------------------ the states
def walk(g: Game, smp: Any, want: int, state: Optional[dict] = None
         ) -> Iterator[Tuple[Step, Optional[List[E.State]], float]]:
    """Each answered decision of the viewer with full states that agree with what it had seen BY THAT TURN (the
    worlds are carried from write to write, ``fit.fit``; never the end of the game), or None from the first write no
    world reproduces. The third item is the seconds the states took. ``state`` (``{"s", "worlds", "dead"}``) is kept
    up to date in place: at each decision it holds what the walk needs to go on AFTER it, so a caller that saves it
    can start a later walk there (the crawl's checkpoint)."""
    from main.value_search.world_draws import WorldError

    segs, steps = g.segments, g.steps
    by_seg = {st.seg: st for st in steps}
    state = state if state is not None else {}
    worlds: List[dict] = list(state.get("worlds") or [])
    dead = bool(state.get("dead", False))
    for s in range(int(state.get("s", 0)), steps[-1].seg + 1):
        n = sum(1 for st in steps if st.seg < s and st.cmd is not None)
        info = IS.InfoSet(format_id=g.info.format_id, names=g.info.names, side=g.side, team=g.info.team,
                          lines=tuple(ln for sg in segs[: s + 1] for ln in sg), cmds=g.info.cmds[:n])
        t0 = time.monotonic()
        if not dead:
            try:
                got = FT.fit(smp, info, worlds, final=False, carry=want)
                if got is None:
                    dead = True
                else:
                    worlds = got[0]
                    if len(worlds) < want:
                        worlds = FT.diversify(smp, info, worlds, want)
            except WorldError:
                dead = True
        state.update(s=s + 1, worlds=worlds, dead=dead)
        st = by_seg.get(s)
        if st is None or st.cmd is None or not st.writes:
            continue
        if dead or not worlds:
            yield st, None, time.monotonic() - t0
            continue
        states = []
        for j, w in enumerate(worlds):
            r = w["rep"]
            lg = {"format_id": g.info.format_id, "seed": r["seed"], "names": list(g.info.names),
                  "teams": [g.info.team, w["team"]] if g.side == "p1" else [w["team"], g.info.team],
                  "cmds": list(r["cmds"]), "reseed": [list(x) for x in r["reseed"]]}
            if r.get("rolls"):
                lg["rolls"] = [list(x) for x in r["rolls"]]
            states.append(E.State(log=lg, world=j, fed=False))
        yield st, states, time.monotonic() - t0


# ------------------------------------------------------------------------------------------------ the actions
def ranked(logits: np.ndarray, mask: np.ndarray) -> List[int]:
    """The legal actions, the network's pick first (ties to the lowest index)."""
    lg = np.where(mask.astype(bool), logits.astype(np.float64), -np.inf)
    return [int(x) for x in np.argsort(-lg, kind="stable") if np.isfinite(lg[int(x)])]


def placebo_action(order: Sequence[int], pick: int, played: int) -> Optional[int]:
    """The negative control: the network's best-ranked legal action that is neither its pick nor the action played.
    None when the decision offers no third action."""
    for a in order:
        if a != pick and a != played:
            return int(a)
    return None


def _ranks(lg: np.ndarray) -> List[Tuple[int, float]]:
    """``expect.expected``'s reading of the opponent's odds: (action, renormalised odds) for the ranks kept."""
    order = [int(x) for x in np.argsort(-lg, kind="stable") if np.isfinite(lg[int(x)])]
    p = np.exp(lg[order] - lg[order[0]])
    p = p / p.sum()
    kept: List[Tuple[int, float]] = []
    acc = 0.0
    for a, q in zip(order[:MAX_RANKS], p[:MAX_RANKS]):
        kept.append((a, float(q)))
        acc += float(q)
        if acc >= MASS:
            break
    tot = sum(q for _a, q in kept)
    return [(a, q / tot) for a, q in kept]


def draw_rank(lg: np.ndarray, u: float) -> int:
    """One of the opponent's kept choices by its odds, from the uniform draw ``u``."""
    acc = 0.0
    kept = _ranks(lg)
    for a, q in kept:
        acc += q
        if u < acc:
            return a
    return kept[-1][0]


def uniforms(key: str, n: int) -> List[float]:
    """``n`` uniform draws, a function of ``key``."""
    out = []
    for i in range(n):
        h = hashlib.sha256(f"judge:{key}:{i}".encode()).digest()
        out.append(int.from_bytes(h[:8], "big") / 2.0 ** 64)
    return out


# ------------------------------------------------------------------------------------------------ judge A
def one_step(rr: E.Reroller, states: Sequence[E.State], side: str, actions: Sequence[int], key: str,
             n_seeds: int = 8) -> Dict[int, List[float]]:
    """``E(a)`` per state for each action (``expect.expected``, one state at a time), on the same states, opponent
    odds and dice. Each state has its OWN dice seeds (the same for every action), so the spread across states holds
    the dice too: states that are alike in everything the update reads would otherwise give a standard error of
    zero. The reference; :class:`OneStep` computes the same numbers with one forward per step."""
    out: Dict[int, List[float]] = {a: [] for a in dict.fromkeys(int(a) for a in actions)}
    for si, st in enumerate(states):
        seeds = E.seeds_for(f"{key}:{si}", n_seeds)
        for a in out:
            out[a].append(X.expected(rr, [st], side, a, seeds, mass=MASS, max_ranks=MAX_RANKS).value)
    return out


class _Cores:
    """Search handles, opened as they are needed and kept."""

    def __init__(self, lib: Any = None):
        from main.value_search.playout import engine_lib

        self.lib = lib if lib is not None else engine_lib()
        self.cores: List[Any] = []

    def get(self, n: int) -> List[Any]:
        from utils.rust_env.successors import SearchCore

        while len(self.cores) < n:
            self.cores.append(SearchCore(lib=self.lib))
        return self.cores[:n]

    def close(self) -> None:
        for c in self.cores:
            c.close()


def _step(job: dict) -> int:
    """One core step of a playout job; the number of pending rows (0: every branch ended)."""
    import ctypes

    from utils.rust_env.successors import _raise

    core = job["core"]
    with core._lock:
        k = core.lib.rust_env_playout_step(core._h, job["acts"].ctypes.data, job["n"], job["rows"].ctypes.data,
                                           job["masks"].ctypes.data, job["who"].ctypes.data, job["cap"])
        if k == ctypes.c_size_t(-1).value:
            _raise(core.lib)
    return int(k)


def _open(core: Any, log: dict, side: str, actions: Optional[List[int]], seeds: Sequence[Optional[str]],
          max_turns: int = 999) -> dict:
    req = {"log": log, "at": len(log["cmds"]), "side": side, "actions": actions, "seeds": list(seeds),
           "stall": None, "max_turns": int(max_turns), "keep_cmds": False}
    root = core._cstr(core.lib.rust_env_playout_open, json.dumps(req).encode())
    cap = 2 * int(root["branches"])
    return {"core": core, "root": root, "nb": int(root["branches"]), "cap": cap, "n": 0, "live": True,
            "rows": np.empty((cap, core.obs_dim), dtype=np.float32), "masks": np.empty((cap, ACT), dtype=np.uint8),
            "who": np.empty(cap, dtype=np.uint32), "acts": np.zeros(cap, dtype=np.int32)}


class OneStep:
    """Judge A's ``E(a)`` per state, every (state, action, opponent rank) re-rolled in lockstep through one forward
    per step. The numbers are :func:`one_step`'s (the re-roll's rules are ``engine.Reroller.reroll``'s: a line stops
    at the viewer's next decision; a choice nobody made is the forward's first pick)."""

    def __init__(self, forward: E.Forward, lib: Any = None):
        from main.value_search.playout import dedup_forward

        self.pool = _Cores(lib)
        self.forward = dedup_forward(forward)

    def close(self) -> None:
        self.pool.close()

    def run(self, states: Sequence[E.State], side: str, actions: Sequence[int], key: str,
            n_seeds: int = 8) -> Dict[int, List[float]]:
        me = 0 if side == "p1" else 1
        acts_wanted = list(dict.fromkeys(int(a) for a in actions))
        opened = [st.opened() for st in states]
        # the opponent's odds in each state: its row at the root, before any die
        probes = [_open(c, st.log, side, None, [None]) for c, st in zip(self.pool.get(len(opened)), opened)]
        rows, masks, at = [], [], []
        for si, pj in enumerate(probes):
            if not pj["root"].get("other_open"):
                continue
            k = _step(pj)
            i = next((x for x in range(k) if int(pj["who"][x]) % 2 != me), None)
            if i is not None:
                rows.append(pj["rows"][i].copy())
                masks.append(pj["masks"][i].copy())
                at.append(si)
        ranks: List[List[Tuple[Optional[int], float]]] = [[(None, 1.0)] for _ in opened]
        if at:
            r = self.forward(np.stack(rows), np.stack(masks))
            for j, si in enumerate(at):
                lg = np.where(masks[j].astype(bool), r[j, :ACT].astype(np.float64), -np.inf)
                ranks[si] = list(_ranks(lg))
        plan = [(si, a, act, p) for si in range(len(opened)) for a in acts_wanted for act, p in ranks[si]]
        jobs = []
        for core, (si, a, opp, p) in zip(self.pool.get(len(plan)), plan):
            jb = _open(core, opened[si].log, side, [a], E.seeds_for(f"{key}:{si}", n_seeds))
            jb.update(si=si, a=a, opp=opp, p=p, first=True, val=[None] * jb["nb"])
            jobs.append(jb)
        while True:
            pend = []
            for jb in jobs:
                if not jb["live"]:
                    continue
                k = _step(jb)
                if k == 0:
                    jb["live"] = False
                    continue
                sides = jb["who"][:k].astype(np.int64) % 2
                brs = jb["who"][:k].astype(np.int64) // 2
                mine = {int(x) for x in brs[sides == me]}
                need = [i for i in range(k) if jb["val"][int(brs[i])] is None
                        and (sides[i] == me or int(brs[i]) not in mine)]
                jb["acts"][:k] = jb["masks"][:k].argmax(axis=1).astype(np.int32)
                pend.append((jb, k, sides, brs, need))
            if not pend:
                break
            n_need = sum(len(x[4]) for x in pend)
            res = (self.forward(np.concatenate([jb["rows"][need] for jb, _k, _s, _b, need in pend if need]),
                                np.concatenate([jb["masks"][need] for jb, _k, _s, _b, need in pend if need]))
                   if n_need else None)
            o = 0
            for jb, k, sides, brs, need in pend:
                for i in need:
                    row = res[o]
                    o += 1
                    b = int(brs[i])
                    if sides[i] == me:
                        jb["val"][b] = float(row[ACT])
                    elif jb["first"] and jb["opp"] is not None:
                        jb["acts"][i] = jb["opp"]
                    else:
                        lg = np.where(jb["masks"][i].astype(bool), row[:ACT].astype(np.float64), -np.inf)
                        jb["acts"][i] = int(lg.argmax())
                jb["first"] = False
                jb["n"] = k
                if all(v is not None for v in jb["val"]):
                    jb["live"] = False               # every line reached the viewer's next decision
        acc: Dict[Tuple[int, int], List[Tuple[float, float]]] = {}
        for jb in jobs:
            res_ = jb["core"]._cstr(jb["core"].lib.rust_env_playout_results)
            vals = []
            for b, br in enumerate(res_["branches"]):
                v = jb["val"][b]
                if v is None:
                    e = br["end"]
                    if e is None:
                        raise GameError("a re-rolled line neither reached a decision nor ended")
                    v = 0.5 if (e["truncated"] or e["winner"] is None) else (1.0 if int(e["winner"]) == me else 0.0)
                vals.append(v)
            acc.setdefault((jb["si"], jb["a"]), []).append((jb["p"], float(np.mean(vals))))
        out: Dict[int, List[float]] = {a: [] for a in acts_wanted}
        for si in range(len(opened)):
            for a in acts_wanted:
                cells = acc[(si, a)]
                out[a].append(float(sum(p * v for p, v in cells) / sum(p for p, _v in cells)))
        return out


# ------------------------------------------------------------------------------------------------ judge B
class Playouts:
    """Both sides played to the end by ``forward``'s greedy pick, from full states, one playout per (state, action,
    seed), all stepped in lockstep through one forward per step."""

    def __init__(self, forward: E.Forward, n_cores: int = 12, lib: Any = None):
        from main.value_search.playout import dedup_forward, engine_lib
        from utils.rust_env.successors import SearchCore

        self.lib = lib if lib is not None else engine_lib()
        self.cores = [SearchCore(lib=self.lib) for _ in range(n_cores)]
        self.forward = dedup_forward(forward)
        self.playouts = 0
        self.truncated = 0

    def close(self) -> None:
        for c in self.cores:
            c.close()

    def run(self, states: Sequence[E.State], side: str, actions: Sequence[int], key: str, n_seeds: int,
            max_turns: int = 999) -> Dict[int, np.ndarray]:
        """``wins[a][state, seed]`` on the win scale (1, 0; a tie or a playout cut at ``max_turns`` 0.5). Each state
        has its own ``n_seeds`` dice seeds, the same for every action. The opponent's choice in the judged update is
        drawn from the forward's odds, the same draw for every action of a (state, seed); every other decision is the
        greedy pick."""
        import ctypes

        from utils.rust_env.successors import SuccessorsError, _raise

        me = 0 if side == "p1" else 1
        acts_wanted = list(dict.fromkeys(int(a) for a in actions))
        out = {a: np.full((len(states), n_seeds), np.nan) for a in acts_wanted}
        jobs: List[dict] = []
        for c0 in range(0, len(states) * len(acts_wanted), len(self.cores)):
            part = [(si, a) for si in range(len(states)) for a in acts_wanted][c0:c0 + len(self.cores)]
            jobs = []
            for core, (si, a) in zip(self.cores, part):
                st = states[si].opened()
                seeds = E.seeds_for(f"{key}:{si}", n_seeds)
                req = {"log": st.log, "at": len(st.log["cmds"]), "side": side, "actions": [a], "seeds": seeds,
                       "stall": None, "max_turns": int(max_turns), "keep_cmds": False}
                root = core._cstr(core.lib.rust_env_playout_open, json.dumps(req).encode())
                nb = int(root["branches"])
                if nb != n_seeds:
                    raise SuccessorsError(f"{nb} branches for {n_seeds} seeds")
                cap = 2 * nb
                jobs.append({"core": core, "si": si, "a": a, "cap": cap, "n": 0, "live": True,
                             "first": bool(root.get("other_open")), "u": uniforms(f"{key}:{si}", nb),
                             "rows": np.empty((cap, core.obs_dim), dtype=np.float32),
                             "masks": np.empty((cap, ACT), dtype=np.uint8), "who": np.empty(cap, dtype=np.uint32),
                             "acts": np.zeros(cap, dtype=np.int32)})
                self.playouts += nb
            while True:
                pend: List[Tuple[dict, int]] = []
                for j in jobs:
                    if not j["live"]:
                        continue
                    core = j["core"]
                    with core._lock:
                        k = core.lib.rust_env_playout_step(core._h, j["acts"].ctypes.data, j["n"],
                                                           j["rows"].ctypes.data, j["masks"].ctypes.data,
                                                           j["who"].ctypes.data, j["cap"])
                        if k == ctypes.c_size_t(-1).value:
                            _raise(core.lib)
                    if k == 0:
                        j["live"] = False
                        continue
                    pend.append((j, int(k)))
                if not pend:
                    break
                res = self.forward(np.concatenate([j["rows"][:k] for j, k in pend]),
                                   np.concatenate([j["masks"][:k] for j, k in pend]))
                o = 0
                for j, k in pend:
                    r = res[o:o + k]
                    o += k
                    lg = np.where(j["masks"][:k].astype(bool), r[:, :ACT].astype(np.float64), -np.inf)
                    a_ = lg.argmax(axis=1).astype(np.int32)
                    if j["first"]:
                        for i in range(k):
                            if int(j["who"][i]) % 2 != me:
                                a_[i] = draw_rank(lg[i], j["u"][int(j["who"][i]) // 2])
                        j["first"] = False
                    j["acts"][:k] = a_
                    j["n"] = k
            for j in jobs:
                res = j["core"]._cstr(j["core"].lib.rust_env_playout_results)
                for br in res["branches"]:
                    e = br["end"]
                    if e is None:
                        raise SuccessorsError("a playout did not end")
                    if e["truncated"]:
                        self.truncated += 1
                    v = 0.5 if (e["truncated"] or e["winner"] is None) else (1.0 if int(e["winner"]) == me else 0.0)
                    out[j["a"]][j["si"], int(br["seed"])] = v
        return out


# ------------------------------------------------------------------------------------------------ one difference
def paired(a: Sequence[float], b: Sequence[float]) -> Dict[str, float]:
    """``mean(a) - mean(b)`` over states, with one standard error from the paired per-state differences."""
    d = np.asarray(a, dtype=np.float64) - np.asarray(b, dtype=np.float64)
    n = len(d)
    return {"value": float(d.mean()), "se": float(d.std(ddof=1) / np.sqrt(n)) if n > 1 else float("nan"), "states": n}


def verdict(delta: float, se: float, floor: float = FLOOR, widen: float = WIDEN) -> Dict[str, Any]:
    """The verdict on one difference (choice minus pick): ``choice`` or ``pick`` when it clears both ``floor`` and
    ``widen`` standard errors, else ``no difference``; with the range ``delta -+ widen * se``."""
    lo, hi = delta - widen * se, delta + widen * se
    if abs(delta) >= floor and (lo > 0 or hi < 0):
        v = "choice" if delta > 0 else "pick"
    else:
        v = "no difference"
    return {"verdict": v, "delta": delta, "low": lo, "high": hi}


# ------------------------------------------------------------------------------------------------ a seat-game
def _each(it: Iterator, after: Any) -> Iterator:
    """``it``'s items, calling ``after()`` once the consumer has finished with each (before the next is made)."""
    it = iter(it)
    first = True
    while True:
        if not first:
            after()                      # BEFORE the source moves on: what is saved matches the items finished
        first = False
        try:
            x = next(it)
        except StopIteration:
            return
        yield x


class Paused(Exception):
    """The crawl was asked to stand aside inside a seat-game: it leaves, and a later chunk resumes the seat-game
    at its last finished decision (the checkpoint)."""


def judge_game(g: Game, fwd: E.Forward, rr: E.Reroller, smp: Any, one: "OneStep", *, n_states: int = 6,
               n_seeds: int = 8,
               play: Optional[Playouts] = None, play_seeds: int = 8, play_all: bool = False, every: bool = False,
               only: Optional[Sequence[int]] = None, tick: Any = None, resume: Optional[dict] = None,
               save: Any = None) -> Dict[str, Any]:
    """Every departure of the viewer from the forward's pick, judged (module docstring). Judge B runs where judge
    A's difference is CLEAR (``judge_stats.clear``: the differences a verdict would be shown for), or at every judged
    decision with ``play_all``. ``every``: the agreements too (the pick against the second pick, which is then the
    "played" action of the record, ``agreed`` true). ``only``: decision indices to judge (the states are still
    carried through every write). ``resume`` is what an earlier, interrupted call handed ``save`` after its last
    finished decision (``{"walk", "decisions", "n_dec", "n_dep"}``): the walk goes on from there."""
    W = fwd(g.rows, g.masks)
    resume = resume or {}
    decisions: List[Dict[str, Any]] = list(resume.get("decisions") or [])
    n_dec, n_dep = int(resume.get("n_dec", 0)), int(resume.get("n_dep", 0))
    wstate: dict = dict(resume.get("walk") or {})

    def keep() -> None:
        if save is not None:
            save({"walk": wstate, "decisions": decisions, "n_dec": n_dec, "n_dep": n_dep})

    for st, states, build_s in _each(walk(g, smp, n_states, wstate), keep):
        if tick is not None:
            tick()                                           # the crawl's stand-aside point (may raise Paused)
        n_dec += 1
        order = ranked(W[st.k, :ACT], g.masks[st.k])
        pick = order[0]
        rec: Dict[str, Any] = {"k": st.k, "turn": st.turn, "now": round(float(W[st.k, ACT]), 5),
                               "n_legal": len(order), "build_s": round(build_s, 3)}
        if states is None:
            rec.update(usable=False, why="no state reproduces the lines seen by this turn")
            decisions.append(rec)
            continue
        try:
            played = rr.action_of(states[0].log, g.side, st.cmd)
        except GameError as e:
            rec.update(usable=False, why=str(e)[:160])
            decisions.append(rec)
            continue
        agreed = played == pick
        n_dep += 0 if agreed else 1
        if only is not None and st.k not in only:
            continue
        if agreed and (not every or len(order) < 2):
            continue
        other = order[1] if agreed else played
        third = placebo_action(order, pick, other)
        lg = np.where(g.masks[st.k].astype(bool), W[st.k, :ACT].astype(np.float64), -np.inf)
        pr = np.exp(lg - lg.max())
        pr = pr / pr.sum()
        toks = rr.tokens(states[0].log, g.side)
        rec.update(usable=True, agreed=bool(agreed), states=len(states), pick=toks.get(pick), played=toks.get(other),
                   placebo=toks.get(third) if third is not None else None, p_pick=round(float(pr[pick]), 4),
                   p_played=round(float(pr[other]), 4))
        try:
            t0 = time.monotonic()
            acts = [pick, other] + ([third] if third is not None else [])
            ex = one.run(states, g.side, acts, f"exp:{st.k}", n_seeds)
            d = paired(ex[other], ex[pick])
            rec.update(a_pick=[round(v, 5) for v in ex[pick]],
                       a_played=[round(v, 5) for v in ex[other]], a_delta=round(d["value"], 5),
                       a_se=round(d["se"], 5), a_s=round(time.monotonic() - t0, 3))
            if third is not None:
                dp = paired(ex[third], ex[pick])
                rec.update(a_placebo=[round(v, 5) for v in ex[third]], a_delta_placebo=round(dp["value"], 5))
            if play is not None and (play_all or clear(d["value"], d["se"])):
                t0 = time.monotonic()
                before = play.truncated
                wins = play.run(states, g.side, [pick, other], f"play:{st.k}", play_seeds,
                                max_turns=min(999, st.turn + HORIZON))
                bp, bo = wins[pick].mean(axis=1), wins[other].mean(axis=1)
                db = paired(bo, bp)
                rec.update(b_pick=[round(float(v), 5) for v in bp], b_played=[round(float(v), 5) for v in bo],
                           b_delta=round(db["value"], 5), b_se=round(db["se"], 5), b_n=int(wins[pick].size),
                           b_cut=play.truncated - before, b_s=round(time.monotonic() - t0, 3))
        except Exception as e:                               # one decision's failure is named, the game goes on
            rec.update(usable=False, why=f"{type(e).__name__}: {str(e)[:160]}")
        decisions.append(rec)
    answered = sum(1 for st in g.steps if st.cmd is not None and st.writes)
    if n_dec != answered:                                    # a walk that lost or repeated a decision is not a result
        raise GameError(f"{n_dec} decisions walked, {answered} answered in the game")
    return {"result": g.result, "ended_by": g.ended_by, "names": list(g.info.names), "start": round(float(W[0, ACT]), 5),
            "n_decisions": n_dec, "n_departures": n_dep, "decisions": decisions}


# ------------------------------------------------------------------------------------------------ the crawl
def _run(args: argparse.Namespace) -> int:
    from main.luck.game import from_capture
    from main.luck.worlds import hidden
    from main.value_search.honest_inc import HonestIncSampler

    entries = [ln.rstrip("\n").split("\t") for ln in open(args.list) if ln.strip()]
    if args.limit:
        entries = entries[: args.limit]
    todo = []
    for i, ent in enumerate(entries):                 # a line is a capture path, or "path<TAB>p1|p2|both"
        sd = ent[1] if len(ent) > 1 else args.side
        todo += [(i, ent[0], s) for s in (("p1", "p2") if sd == "both" else (sd,))]
    if args.shard:
        i, n = (int(x) for x in args.shard.split("/"))
        todo = [t for t in todo if t[0] % n == i]
    done = set()
    if os.path.exists(args.out):
        for ln in open(args.out):
            r = json.loads(ln)
            done.add((r["path"], r["side"]))
    fwd = E.model_forward(args.model)
    rr = E.Reroller(fwd)
    one = OneStep(fwd)
    play = Playouts(fwd, n_cores=2 * args.states) if args.playouts else None
    t_start = time.monotonic()
    t_end = t_start + args.max_seconds if args.max_seconds else None
    left = 0
    last_poll = [0.0, False]

    def paused(mode: str) -> bool:
        """The stand-aside command's answer (exit 0: stand aside), asked at most every 20 s."""
        if not args.pause_cmd:
            return False
        if mode == "mid" and time.monotonic() - last_poll[0] < 20.0:
            return bool(last_poll[1])
        import subprocess

        rc = subprocess.call([args.pause_cmd, mode])
        last_poll[0], last_poll[1] = time.monotonic(), rc == 0
        return rc == 0

    def tick() -> None:
        if paused("mid"):                # the checkpoint holds every finished decision: leave at once, lose nothing
            raise Paused()

    def ckpt_path(path: str, side: str) -> str:
        return f"{args.out}.ckpt.{hashlib.sha256(f'{path}:{side}'.encode()).hexdigest()[:16]}.pkl"

    # a seat-game whose third start still ended at the same decision is left out by name (the sidecar counts starts)
    tries_path = args.out + ".starts.json"
    tries: Dict[str, int] = json.load(open(tries_path)) if os.path.exists(tries_path) else {}
    for i, path, side in todo:
        if (path, side) in done:
            continue
        if (t_end is not None and time.monotonic() > t_end) or left or paused("start"):
            left += 1
            continue
        t0 = time.monotonic()
        rec: Dict[str, Any] = {"schema": SCHEMA, "path": path, "side": side, "model": args.model,
                               "states": args.states, "seeds": args.seeds}
        with_b = play is not None and (args.b_first is None or i < args.b_first)
        key = f"{path}\t{side}"
        cp = ckpt_path(path, side)
        resume = None
        if os.path.exists(cp):
            with open(cp, "rb") as f:
                resume = pickle.load(f)
        at = int(resume["n_dec"]) if resume else 0
        if tries.get(key + "\tat") != at:                    # the last start got somewhere: the count starts again
            tries[key], tries[key + "\tat"] = 0, at
        tries[key] = tries.get(key, 0) + 1
        with open(tries_path, "w") as f:
            json.dump(tries, f)
        spent = float(resume.get("seconds", 0.0)) if resume else 0.0

        def save(st: dict, cp: str = cp, t0: float = t0, spent: float = spent) -> None:
            st = dict(st, seconds=spent + time.monotonic() - t0, resumed=(resume or {}).get("resumed", 0))
            with open(cp + ".tmp", "wb") as f:
                pickle.dump(st, f)
            os.replace(cp + ".tmp", cp)

        if resume:
            resume["resumed"] = int(resume.get("resumed", 0)) + 1
        try:
            if tries[key] > 3:
                raise GameError("left out: three chunks ended inside this seat-game at the same decision")
            g = hidden(from_capture(path, side))
            rec.update(ok=True, playouts=args.playouts if with_b else 0,
                       **judge_game(g, fwd, rr, HonestIncSampler(playout_check=False), one, n_states=args.states,
                                    n_seeds=args.seeds, play=play if with_b else None, play_seeds=args.playouts,
                                    play_all=args.playouts_all, every=args.every, tick=tick, resume=resume,
                                    save=save))
            if resume:
                rec["resumed"] = resume["resumed"]
        except Paused:
            tries[key] -= 1                                  # given up on request: not a start that failed
            with open(tries_path, "w") as f:
                json.dump(tries, f)
            print(time.strftime("%T"), i, side, "stood aside inside the seat-game; it starts again later", flush=True)
            left += 1
            continue
        except Exception as e:
            rec.update(ok=False, error=f"{type(e).__name__}: {str(e)[:200]}")
        rec["seconds"] = round(spent + time.monotonic() - t0, 1)
        with open(args.out, "a") as f:
            f.write(json.dumps(rec) + "\n")
        if os.path.exists(cp):
            os.remove(cp)
        print(time.strftime("%T"), i, side, "ok" if rec["ok"] else rec["error"], rec["seconds"], flush=True)
    return 3 if left else 0


def main(argv: Optional[Sequence[str]] = None) -> int:
    ap = argparse.ArgumentParser(prog="python -m main.luck.judge")
    sub = ap.add_subparsers(dest="cmd", required=True)
    r = sub.add_parser("run", help="judge every departure of banked captures; one JSON line per seat-game")
    r.add_argument("--list", required=True)
    r.add_argument("--out", required=True)
    r.add_argument("--model", required=True)
    r.add_argument("--side", choices=("p1", "p2", "both"), default="both")
    r.add_argument("--states", type=int, default=6)
    r.add_argument("--seeds", type=int, default=8)
    r.add_argument("--playouts", type=int, default=0, help="judge B: dice seeds per state and action (0: off)")
    r.add_argument("--b-first", type=int, default=None, help="judge B only for the list's first N games")
    r.add_argument("--playouts-all", action="store_true", help="judge B at every judged decision, not only the clear ones")
    r.add_argument("--every", action="store_true", help="the agreements too (the pick against the second pick)")
    r.add_argument("--limit", type=int, default=0)
    r.add_argument("--shard", default=None, help="i/n: the list's games whose index is i modulo n")
    r.add_argument("--max-seconds", type=float, default=0.0, help="start no seat-game after this; exit 3 if some remain")
    r.add_argument("--pause-cmd", default=None, help="a command asked `start` before a seat-game and `mid` between "
                   "its decisions; exit 0 means stand aside (no new seat-game; one under way leaves and resumes later)")
    args = ap.parse_args(argv)
    return _run(args)


if __name__ == "__main__":
    sys.exit(main())
