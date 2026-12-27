"""STATES FOR A GAME SEEN FROM ONE SIDE: the opponent's sets sampled (``designs/tools/luck_tracker.md`` §3.2).

:class:`HiddenStates` is ``engine.TruthStates``' twin for a game with no truth. It builds ``n_worlds`` full opponent
teams ONCE, from everything the viewer had seen by the end of the game, with S'-HONEST's leak-honest builder
(``main.value_search.honest_worlds.HonestSampler``: Smogon-prior sets Showdown's validator accepts; each kept only
when a replay on fresh dice reproduces every line the viewer was shipped). Each world carries the trajectory that
reproduced the game. A step's states are those worlds cut at the viewer's decision (``pokesim::fresh_dice``'s carried
``prefix``: the trajectory replayed exactly), with any die the simulator still holds re-matched on fresh dice from
its onset, so it is drawn from what the viewer had seen by then.

WHEN THE BUILDER FAILS on the whole game (a set the Smogon prior does not hold, dice too rare for its budget, a line
of ours that depends on the opponent's hidden HP: ``fit.hidden_hp_search``'s class), the worlds are built ONE WRITE
AT A TIME instead (:func:`incremental`: ``fit.fit``, the replay rebuild's own advance, then ``fit.diversify``). When
that stops too (a line the simulator cannot print at all: the public site runs newer rules), the worlds reach the
last decision before the write, every later step is LEFT OUT and named with the first line that differs
(:attr:`HiddenStates.stop`), never guessed.
"""
from __future__ import annotations

import dataclasses
import time
from typing import Any, Dict, List, Optional, Sequence, Tuple

from main.luck.engine import REDRAW_FEEDS, REDRAW_REROLLS, REDRAW_TRIES, State, held_dice
from main.luck.game import Game, GameError, Step
from main.value_search import honest_worlds as HW
from main.value_search import info_set as IS
from main.value_search.world_draws import WorldError


#: the stop of a build that ran out of TIME: nothing was found to disagree, the search was not finished
OUT_OF_TIME = "the time budget ran out"


def hidden(game: Game) -> Game:
    """The game as the viewer alone saw it: the truth dropped."""
    return dataclasses.replace(game, truth=None, truth_off=[])


def incremental(game: Game, want: int, smp: Any, budget_s: Optional[float] = None, log=lambda s: None
                ) -> Tuple[List[dict], int, Optional[dict]]:
    """``(worlds, the last step they reach, where they stopped or None)``: worlds advanced write by write through
    the game's last decision (``fit.fit``), then multiplied to ``want`` (``fit.diversify``). A world is ``fit``'s
    ``{"team", "rep", "coords"}``, its report cut at the reached step's request. ``budget_s`` is WALL time (the work
    is the matcher child's, which a process clock does not see): when it runs out the worlds reach the write before."""
    from main.luck import fit as FT

    segs = game.segments
    steps = game.steps
    last = steps[-1].seg
    worlds: List[dict] = []
    reached = -1
    stop: Optional[dict] = None
    t0 = time.monotonic()

    def info_at(s: int) -> IS.InfoSet:
        n = sum(1 for st in steps if st.seg < s and st.cmd is not None)
        return IS.InfoSet(format_id=game.info.format_id, names=game.info.names, side=game.side, team=game.info.team,
                          lines=tuple(ln for sg in segs[: s + 1] for ln in sg), cmds=game.info.cmds[:n])

    for s in range(last + 1):
        if budget_s is not None and time.monotonic() - t0 > budget_s:
            stop = {"segment": s, "turn": IS.turn_of([ln for sg in segs[: s + 1] for ln in sg]),
                    "why": OUT_OF_TIME}
            break
        info = info_at(s)
        try:
            got = FT.fit(smp, info, worlds, final=False, carry=max(2, min(want, 3)))
        except WorldError as e:
            stop = {"segment": s, "turn": IS.turn_of(list(info.lines)), "why": str(e)[:200],
                    **FT.explain(smp, info, getattr(e, "best", None))}
            break
        if got is None:
            stop = {"segment": s, "turn": IS.turn_of(list(info.lines)), "why": "no world reproduces this write"}
            break
        worlds = got[0]
        reached = s
        log(f"write {s + 1}/{last + 1}: {len(worlds)} worlds")
    reach = max((st.k for st in steps if st.seg <= reached), default=-1)
    if reach < 0 or not worlds:
        return [], -1, stop
    # the reports cut at the reached step's request (a decision: the matcher's own ``ok``), then more worlds
    info = info_at(steps[reach].seg)
    sc = HW.Scaffold.of(info)
    cut: List[dict] = []
    with HW.Matcher(sc.header) as m:
        for j, w in enumerate(worlds):
            rep = w["rep"]
            job = smp._job(sc, w["team"], f"cut{j}", info.key(), True)
            job["prefix"] = {"seed": rep["seed"], "trail": rep["trail"][: len(sc.segments)], "cmds": rep["cmds"],
                             "upto": len(sc.segments)}
            r = m([job])[0]
            if r["ok"]:
                cut.append(dict(w, rep=r))
    return FT.diversify(smp, info, cut, want), reach, stop


def _offsets(trail: Sequence[Sequence]) -> List[int]:
    """Per segment, the start index in a trajectory's commands of the commands resolving INTO it (one more entry than
    segments)."""
    off = [0]
    for _seed, _pick, n in trail:
        off.append(off[-1] + int(n))
    return off


class HiddenStates:
    """States of a game seen from one side (module docstring). ``at`` / ``realised`` / ``worlds`` / ``close`` are
    ``TruthStates``' interface."""

    def __init__(self, game: Game, n_worlds: int = 6, budget_s: Optional[float] = None,
                 sampler: Optional[HW.HonestSampler] = None, chain_feeds: Optional[int] = None,
                 max_steps: Optional[int] = None):
        self.game = hidden(game) if game.truth is not None else game
        self.worlds = int(n_worlds)
        self.dropped = 0
        self.held_not_redrawn = 0
        self.onsets = held_dice(self.game.info)
        self.intents = IS.intents(self.game.info)
        self._m: Optional[HW.Matcher] = None
        #: the whole-game builder's chain budget in battle feeds: a third of S'-HONEST's, because a game it cannot fit
        #: quickly goes to the write-by-write build anyway
        kw: Dict[str, Any] = {"chain_feeds": int(chain_feeds) if chain_feeds is not None else 1_500_000}
        if max_steps is not None:
            kw["max_steps"] = int(max_steps)
        self.sampler = sampler or HW.HonestSampler(**kw)
        #: the step index the worlds reach (they reproduce every line through its request); later steps are left out
        self.reach = -1
        self.stop: Optional[dict] = None
        self.record: Dict[str, Any] = {}
        self.hw: Any = None
        self._build(budget_s)

    # -- the build ----------------------------------------------------------------------------------------
    def _answered(self) -> List[Step]:
        return [s for s in self.game.steps if s.cmd is not None]

    def _build(self, budget_s: Optional[float]) -> None:
        from types import SimpleNamespace

        from main.value_search.honest_inc import HonestIncSampler

        g = self.game
        steps = g.steps
        if not steps:
            raise GameError("a game with no decision")
        t0 = time.process_time()
        w0 = time.monotonic()
        target = len(steps) - 1
        tried: List[dict] = []
        hw: Any = None
        try:
            hw = self.sampler.sample_info(g.prefix(target), self.worlds, None)
        except WorldError as e:
            # the whole-game builder failed: build write by write instead (module docstring); where that stops is
            # where the worlds end
            tried.append({"k": target, "turn": steps[target].turn, "error": str(e)[:200]})
            left = None if budget_s is None else max(30.0, budget_s - (time.monotonic() - w0))
            ws, reach, stop = incremental(g, self.worlds, HonestIncSampler(playout_check=False), left)
            self.record["incremental"] = {"worlds": len(ws), "reach": reach, "stop": stop}
            if stop is not None:
                self.stop = {"k": reach + 1, "turn": steps[min(reach + 1, len(steps) - 1)].turn, **stop}
            target = reach
            if ws:
                logs = []
                for w in ws:
                    r = w["rep"]
                    lg = {"format_id": g.info.format_id, "seed": r["seed"], "names": list(g.info.names),
                          "teams": [g.info.team, w["team"]] if g.side == "p1" else [w["team"], g.info.team],
                          "cmds": list(r["cmds"]), "reseed": [list(x) for x in r["reseed"]]}
                    if r.get("rolls"):
                        lg["rolls"] = [list(x) for x in r["rolls"]]
                    logs.append(lg)
                hw = SimpleNamespace(logs=logs, teams=[w["team"] for w in ws], reports=[w["rep"] for w in ws],
                                     chain={"phase": "incremental"}, fails={})
        self.record.update(tried=tried, cpu_s=round(time.process_time() - t0, 2),
                           wall_s=round(time.monotonic() - w0, 1))
        if hw is None or target < 0:
            self.reach = -1
            self.hw = None
            self.record["worlds"] = 0
            return
        self.hw = hw
        self.reach = target
        self.worlds = len(hw.logs)
        self.off = [_offsets(r["trail"]) for r in hw.reports]
        self.record.update(worlds=len(hw.logs), chain=hw.chain, fails=hw.fails, reach=target,
                           teams=[_brief(t) for t in hw.teams])
        # the update the viewer's LAST answered decision resolves (it may end the game): the worlds' trajectories end
        # at that decision's request, so each is extended over the game's remaining writes
        self.tail: List[Optional[dict]] = [None] * self.worlds
        last = steps[target]
        if last.cmd is not None and last.writes:
            full = g.info if target == len(steps) - 1 else g.prefix(target + 1)
            if target == len(steps) - 1:
                hdr = HW.Scaffold.of(full).header
                with HW.Matcher(hdr) as m:
                    for j, r in enumerate(hw.reports):
                        job = self.sampler._job(HW.Scaffold.of(full), hw.teams[j], f"tail{j}", full.key(), True)
                        job["prefix"] = {"seed": r["seed"], "trail": r["trail"], "cmds": r["cmds"],
                                         "upto": len(r["trail"])}
                        job["max_feeds"] = REDRAW_FEEDS * 4
                        rr = m([job])[0]
                        if int(rr["matched"]) == int(rr["segments"]):
                            self.tail[j] = rr
            self.record["tail_matched"] = int(sum(t is not None for t in self.tail))

    def rows(self) -> Tuple[Any, Any]:
        """``(rows, masks)`` at the viewer's decisions the worlds reach, read off one world's strict replay (a row is
        a function of the viewer's lines, so every world gives the same): for a game that carries none of its own."""
        import base64

        import numpy as np

        from agents.battle.core_replay import run_core

        if self.hw is None:
            raise GameError(f"{self._stopped()}: no row can be read")
        lg = self.hw.logs[0]
        rec, _ = IS._recorded(lg, len(lg["cmds"]), self.game.side, label="luck_rows")
        res = run_core([rec], trackers=True, obs=True)[0]
        if not res["ok"]:
            raise GameError(f"a matched world does not replay: {res.get('error')}")
        ent = [e for e in res["trackers"][self.game.info.viewer] if "obs" in e]
        rows = np.stack([np.frombuffer(base64.b64decode(e["obs"]["b64"]), dtype="<f4") for e in ent]).astype(np.float32)
        masks = np.array([[int(x) for x in e["mask"]] for e in ent], dtype=np.uint8)
        return rows, masks

    def close(self) -> None:
        if self._m is not None:
            self._m.close(check=False)
            self._m = None

    # -- a step's states ------------------------------------------------------------------------------------
    def _partner(self, j: int, st: Step) -> Tuple[Optional[str], Optional[dict]]:
        """World ``j``'s opponent choice in the step's update, and the report whose commands hold it."""
        g = self.game
        opp = g.info.opp
        rep = self.hw.reports[j]
        s0 = st.writes[0]
        off = self.off[j]
        if s0 + 1 < len(off):
            grp = rep["cmds"][off[s0]:off[s0 + 1]]
        else:
            rep = self.tail[j]
            if rep is None:
                raise GameError("this world does not reproduce the game's last update")
            o2 = _offsets(rep["trail"])
            grp = rep["cmds"][o2[s0]:o2[s0 + 1]]
        mine = f"CHOOSE {g.side} "
        if not grp or not grp[-1].startswith(mine):
            raise GameError(f"step {st.k}: the world's update {grp} does not end with the viewer's choice")
        return (grp[0] if len(grp) == 2 and grp[0].startswith(f"CHOOSE {opp} ") else None), rep

    def _log(self, j: int, r: dict, extra: Sequence[str]) -> dict:
        lg = dict(self.hw.logs[j])
        lg.update(seed=r["seed"], cmds=list(r["cmds"]) + list(extra), reseed=[list(x) for x in r["reseed"]])
        lg.pop("rolls", None)
        if r.get("rolls"):
            lg["rolls"] = [list(x) for x in r["rolls"]]
        return lg

    def _stopped(self) -> str:
        """Where the worlds end and why. A search cut off by its TIME says so and claims nothing about the game: the
        same game with a larger budget can go on. Otherwise the first line that no state tried reproduced."""
        why = self.stop or {}
        turn = why.get("turn", "?")
        if why.get("why") == OUT_OF_TIME:
            return (f"the search for full states ran out of its time before turn {turn}; nothing there was found to "
                    "disagree, and a larger --budget can go on")
        line = why.get("game_line")
        return (f"no full state was found that agrees with what was seen from turn {turn} on"
                + (f": the simulator does not reproduce {line!r} (it prints {why.get('simulator_line')!r})"
                   if line else ""))

    def why_not(self, st: Step) -> Optional[str]:
        """Why a step has no state, or no estimate of the position after it (the last step the worlds reach, when the
        next decision is past where they stop); None when neither is so."""
        if self.hw is not None and (st.k < self.reach or (st.k == self.reach and self.stop is None)):
            return None
        return self._stopped()

    def at(self, st: Step) -> List[State]:
        if self.hw is None or st.k > self.reach:
            raise GameError(self.why_not(st))
        g = self.game
        info = g.prefix(st.k)
        sc = HW.Scaffold.of(info)
        if self._m is None:
            self._m = HW.Matcher(sc.header)
        else:
            self._m._send("INFOSET " + sc.header)
        s0 = st.writes[0]
        held = self.onsets[s0] if s0 < len(self.onsets) else []
        stand_in = self.stand_in(st)
        out: List[State] = []
        n_seg = len(sc.segments)
        for j in range(self.worlds):
            try:
                partner, _rep = self._partner(j, st)
            except GameError:
                self.dropped += 1
                continue
            rep = self.hw.reports[j]
            job = self.sampler._job(sc, self.hw.teams[j], f"k{st.k}w{j}", info.key(), True, REDRAW_TRIES)
            job["rerolls"] = REDRAW_REROLLS
            job["max_feeds"] = REDRAW_FEEDS
            job["prefix"] = {"seed": rep["seed"], "trail": rep["trail"][:n_seg],
                             "cmds": rep["cmds"][: self.off[j][n_seg]], "upto": int(min(held)) if held else n_seg}
            r = self._m([job])[0]
            redrawn = bool(held)
            if not r["ok"] and held:                # the held die would not re-match: keep the world's own draw
                job["prefix"]["upto"] = n_seg
                job["label"] += "b"
                r = self._m([job])[0]
                redrawn = False
            if not r["ok"]:
                self.dropped += 1
                continue
            out.append(State(log=self._log(j, r, [partner] if partner else []), world=j, redrawn=redrawn,
                             stand_in=bool(stand_in and partner), fed=partner is not None, held=bool(held)))
        if held and out and not any(s.redrawn for s in out):
            self.held_not_redrawn += 1
        return out

    def stand_in(self, st: Step) -> bool:
        """The viewer never saw what the opponent chose in this step's update (it was asleep, flinched, fully
        paralysed, or knocked out first). The matcher's stand-in is the first choice the sampled set offers that
        reproduces the lines, an arbitrary one; the tracker replaces it with the forward's best pick, from the
        opponent's seat in that world, that still reproduces them."""
        s0 = st.writes[0] if st.writes else -1
        return 0 <= s0 < len(self.intents) and self.intents[s0] is None

    def realised(self, st: Step, every: bool = False) -> List[Tuple[State, Optional[str], int]]:
        """``(state, seed, world)`` whose re-roll IS the realised update: a world's own trajectory, on the seed its
        update was matched on, with its damage-roll table whole. One world, or ``every`` world (the step holds an
        update only the opponent chose in, where each world brings its own bench)."""
        if self.hw is None or st.k > self.reach:
            raise GameError("no full state agrees with what was seen")
        out = []
        for j in range(self.worlds):
            try:
                partner, rep = self._partner(j, st)
            except GameError:
                continue
            off = _offsets(rep["trail"])
            lo = off[st.writes[0]]
            cmds = list(rep["cmds"][:lo]) + ([partner] if partner else [])
            at = len(cmds)
            seed = next((s for k, s in rep["reseed"] if int(k) == at), None)
            lg = dict(self.hw.logs[j])
            lg.update(seed=rep["seed"], cmds=cmds, reseed=[list(x) for x in rep["reseed"] if int(x[0]) < at])
            lg.pop("rolls", None)
            if rep.get("rolls"):
                lg["rolls"] = [list(x) for x in rep["rolls"]]
            out.append((State(log=lg, world=j, fed=partner is not None,
                              stand_in=bool(partner) and self.stand_in(st)), seed, j))
            if not every:
                break
        if not out:
            raise GameError("no world reproduces this update")
        return out


def _brief(team: str) -> List[str]:
    """A sampled team in short: species, item and moves per Pokemon."""
    out = []
    for e in team.split("]"):
        f = e.split("|")
        out.append(f"{f[1] or f[0]} @ {f[2]}: {f[4]}")
    return out
