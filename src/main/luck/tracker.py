"""ONE GAME'S LUCK (``designs/tools/luck_tracker.md`` §1): for each step, the win estimate after what happened minus
its mean over what the dice could have done, both players' choices held fixed; summed over the game.

The estimate is the forward's P(win) from the VIEWER's seat at its next decision (the figure the add-on shows), or the
result when the step ends the game. It is the same function in the realised line and in every re-rolled one, so the
sum has mean zero whatever the estimate's errors, as long as the states and the dice are right.

THE LEDGER (exact): ``start + luck + follow_up + remainder = end``.

* ``luck``: the dice.
* ``follow_up``: where the realised step holds an update in which only the opponent chose (its replacement after a
  faint), every line, the realised one too, is scored with the forward's first pick there; the difference between
  the opponent's actual choice and that pick is a CHOICE, booked here, never under luck.
* ``remainder``: every choice of both players, and the estimate correcting itself. It is never split further and
  nothing here says another choice would have won.
"""
from __future__ import annotations

import math
import time
from dataclasses import dataclass
from typing import Any, Dict, List, Optional, Sequence

import numpy as np

from main.luck import events as EV
from main.luck import material as MT
from main.luck.engine import Reroller, State, seeds_for
from main.luck.game import ACT, WAIT, Game, GameError, Step

SCHEMA = "gen3_luck_v1"


@dataclass
class Config:
    #: dice seeds per state per step
    n_seeds: int = 32
    #: a game's CPU budget in seconds (None: none); when it runs out the steps covered are reported
    budget_s: Optional[float] = None
    #: the forward's pick for a choice nobody made: its ``first`` or (a sensitivity read) ``second`` legal choice
    invent: str = "first"
    #: a merged event (too few lines on the realised path) worth at least this much is split by drawing more lines,
    #: doubling up to ``max_seeds`` per state
    split_min: float = 0.02
    max_seeds: int = 512
    #: how many of the forward's picks are tried for a choice of the opponent the viewer never saw
    stand_in_ranks: int = 4
    #: the largest steps (this many, each of at least ``refine_min``) are scored again on an independent sample
    #: ``refine_mult`` times as large, which replaces the first
    refine_top: int = 3
    refine_min: float = 0.05
    refine_mult: int = 4
    #: keep each re-rolled line's text in the result (large; the planted tests read it)
    keep_lines: bool = False


def _shape_lines(lines: Sequence[str]) -> List[str]:
    """A line's text for the event walk: its FIRST update only (through the first wait marker)."""
    out = []
    for ln in lines:
        if ln == WAIT:
            break
        out.append(ln)
    return out


def track(game: Game, provider: Any, reroller: Reroller, cfg: Config, key: str = "") -> Dict[str, Any]:
    """The game's luck record (module docstring). ``provider`` gives the states of each step (``engine.TruthStates``
    or ``worlds.HiddenStates``): ``at(step)``, ``realised(step)`` and ``worlds``."""
    t0 = time.process_time()
    side = game.side
    if game.rows is None:                             # a saved game: its rows are read off a rebuilt state
        try:
            game.rows, game.masks = provider.rows()
        except GameError as exc:
            return _nothing(game, str(exc), provider)
    W = reroller.forward(game.rows, game.masks)[:, ACT].astype(np.float64)
    steps_out: List[dict] = []
    left_out: List[dict] = []
    n_worlds = int(provider.worlds)
    world_tot = np.zeros(n_worlds)
    world_n = np.zeros(n_worlds)
    segs = game.segments
    size = MT.sizes(game.info.lines)
    board: Dict[str, float] = {}
    boards = []                                   # the viewer's board at each decision
    seg_at = {st.seg: st.k for st in game.steps}
    for s_i, seg in enumerate(segs):
        board = MT.advance(board, seg)
        if s_i in seg_at:
            boards.append(board)
    def note(d: dict) -> None:
        if quiet[0] is False:
            left_out.append(d)

    quiet = [False]

    def score(st: Step, mult: int, tag: str) -> Optional[dict]:
        """One step's record on ``mult`` times the seeds (``tag`` keys an independent sample); None when it is left
        out (named in ``left_out`` on the first pass)."""
        first = tag == ""
        if st.cmd is None:
            return None
        if not st.writes:
            note({"k": st.k, "turn": st.turn,
                             "why": "its update was never completed (the game ended first)"})
            return None
        if first and cfg.budget_s is not None and time.process_time() - t0 > cfg.budget_s:
            note({"k": st.k, "turn": st.turn, "why": "the time budget ran out"})
            return None
        if st.ends and game.ended_by in ("forfeit", "inconclusive"):
            note({"k": st.k, "turn": st.turn,
                             "why": "the game ended by a forfeit or is marked inconclusive: that is not a result of "
                                    "the dice, and the last update is not scored"})
            return None
        if st.ends:
            nxt = game.result
        else:
            nxt = float(W[st.k + 1]) if st.k + 1 < len(W) else None
        if nxt is None:
            why = getattr(provider, "why_not", lambda _st: None)(st)
            note({"k": st.k, "turn": st.turn,
                             "why": why or "no estimate of the position after it (the game's lines stop, or no "
                                           "full state reaches it)"})
            return None
        opp_only = len(st.writes) - 1
        try:
            states: List[State] = provider.at(st)
            reals = provider.realised(st, every=opp_only > 0 or provider.stand_in(st)) if states else []
        except GameError as exc:
            note({"k": st.k, "turn": st.turn, "why": str(exc)})
            return None
        if not states:
            note({"k": st.k, "turn": st.turn, "why": "no full state agrees with what was seen"})
            return None
        try:
            # a choice of the opponent the viewer never saw (asleep, flinched, knocked out first): per world, the
            # forward's best pick from the opponent's seat that still reproduces the game's lines, in place of the
            # matcher's arbitrary stand-in; none found: the stand-in stays
            ranks: Dict[int, Optional[int]] = {}
            rb = []
            want = EV.shape(segs[st.writes[0]])
            for s, seed, w in reals:
                b = None
                if s.stand_in and s.fed:
                    for r in range(cfg.stand_in_ranks):
                        try:
                            c = reroller.reroll([s.opened()], side, st.cmd, [[seed]], invent=cfg.invent,
                                                root_rank=[r])[0]
                        except GameError:
                            break
                        if EV.shape(_shape_lines(c.lines)) == want and (c.invented > 0 or abs(c.value - nxt) < 1e-5):
                            b, ranks[w] = c, r
                            break
                if b is None:
                    b = reroller.reroll([s], side, st.cmd, [[seed]], invent=cfg.invent)[0]
                rb.append(b)
            use = [s.opened() if (s.stand_in and ranks.get(s.world) is not None) else s for s in states]
            rr_ = [ranks.get(s.world) if not s.fed else None for s in use]
            per = max(4, -(-cfg.n_seeds * mult // len(states)))
            seeds = [seeds_for(f"{key}:{st.k}:{i}{tag}", per) for i in range(len(states))]
            br = reroller.reroll(use, side, st.cmd, seeds, invent=cfg.invent, root_rank=rr_)
        except Exception as exc:                    # a state the playout refuses: the step is named and left out
            note({"k": st.k, "turn": st.turn, "why": f"{type(exc).__name__}: {str(exc)[:200]}"})
            return None
        # the realised line through the same machinery: with no choice nobody made inside it, it must BE the game's
        # next decision (the self-check); with one (the opponent's replacement after a faint, answered by the
        # forward's pick in every line) it differs by that pick, and the difference is booked as a choice
        real = rb[0]
        any_inv = any(b.invented > 0 for b in rb)
        v_world = {w: b.value for (_s, _sd, w), b in zip(reals, rb)}
        v_real = float(np.mean(list(v_world.values())))
        if not any_inv and not all(abs(b.value - nxt) < 1e-5 for b in rb):
            note({"k": st.k, "turn": st.turn,
                             "why": f"the realised line does not replay to the game's next decision "
                                    f"({v_real:.4f} against {nxt:.4f})"})
            return None
        follow = nxt - v_real if any_inv else 0.0
        by_world: Dict[int, List[float]] = {}
        for b in br:
            by_world.setdefault(states[b.state].world, []).append(b.value)
        means = {w: float(np.mean(v)) for w, v in by_world.items()}
        expect = float(np.mean(list(means.values())))
        var = sum(float(np.var(v, ddof=1)) / len(v) if len(v) > 1 else 0.0 for v in by_world.values()) / len(means) ** 2
        luck = v_real - expect
        # the split into events may draw MORE lines (a 1-in-16 crit leaves too few lines on the realised path to
        # see what else the update held); the step's luck stays the fixed first sample's, and the two samples'
        # difference in the mean (sampling noise) is folded into the last event
        pool = list(br)
        rounds = 0
        while True:
            cnt: Dict[int, int] = {}
            for b in pool:
                cnt[states[b.state].world] = cnt.get(states[b.state].world, 0) + 1
            wts = np.array([1.0 / (len(cnt) * cnt[states[b.state].world]) for b in pool])
            evs, exp_pool = EV.attribute(_shape_lines(real.lines), v_real, [_shape_lines(b.lines) for b in pool],
                                         np.array([b.value for b in pool]), wts,
                                         groups=[states[b.state].world for b in pool])
            merged = [e for e in evs if e.kind == "merged"]
            per_state = len(pool) // max(1, len(states))
            if not merged or abs(merged[0].credit) < cfg.split_min or per_state >= cfg.max_seeds:
                break
            try:
                more = [seeds_for(f"{key}:{st.k}:{i}{tag}:more{rounds}", per_state) for i in range(len(states))]
                pool += reroller.reroll(use, side, st.cmd, more, invent=cfg.invent, root_rank=rr_)
            except (GameError, RuntimeError, ValueError):
                break
            rounds += 1
        evs[-1].credit += exp_pool - expect
        ctx = EV.shape(_shape_lines(real.lines)) + [EV.END]
        ev_out = []
        for e in evs:
            ev_out.append({"name": EV.name_event(e, ctx[: e.pos + 1] if e.pos >= 0 else ctx, side), "kind": e.kind,
                           "odds": round(e.odds, 4), "credit": round(e.credit, 5), "se": round(e.se, 5), "n": e.n,
                           "n_match": e.n_match, "by_world": {str(g_): round(c_, 5) for g_, c_ in sorted(e.by_group.items())},
                           "line": e.line, "other": e.other})
        inv = float(np.mean([b.invented > 0 for b in br]))
        m_real = MT.margin(MT.advance(boards[st.k], real.lines), size, side)
        m_by: Dict[int, List[float]] = {}
        for b in br:
            m_by.setdefault(states[b.state].world, []).append(MT.margin(MT.advance(boards[st.k], b.lines), size, side))
        luck_m = m_real - float(np.mean([np.mean(v) for v in m_by.values()]))
        rec = {"k": st.k, "turn": st.turn, "choice": st.cmd, "before": round(float(W[st.k]), 5),
               "after": round(float(nxt), 5), "realised": round(v_real, 5), "expected": round(expect, 5),
               "luck": round(luck, 5), "se": round(math.sqrt(var), 5), "follow_up": round(follow, 5),
               "luck_material": round(luck_m, 5),
               "lines": len(br), "lines_split": len(pool), "states": len(states), "worlds": len(means),
               "held": bool(any(s.held for s in states)), "redrawn": bool(any(s.redrawn for s in states)),
               "stand_in": bool(any(s.stand_in for s in states)),
               "stand_in_by_forward": int(sum(r is not None for r in ranks.values())),
               "invented_share": round(inv, 4), "invented_realised": int(any_inv), "ends": st.ends,
               "refined": not first, "events": ev_out, "by_world": {str(w): round(v_world.get(w, v_real) - m, 5) for w, m in sorted(means.items())}}
        if cfg.keep_lines:
            rec["real_lines"] = real.lines
            rec["branch_lines"] = [b.lines for b in br]
            rec["branch_values"] = [round(b.value, 5) for b in br]
        return rec

    for st in game.steps:
        rec = score(st, 1, "")
        if rec is not None:
            steps_out.append(rec)
    covered = len(steps_out)
    # the steps that carry the report are scored AGAIN on an independent, larger sample, which replaces the first:
    # a step picked for being large is large partly by sampling luck, and a second sample does not share it
    quiet[0] = True
    for i in sorted(range(len(steps_out)), key=lambda i: -abs(steps_out[i]["luck"]))[: cfg.refine_top]:
        if abs(steps_out[i]["luck"]) < cfg.refine_min:
            continue
        again = score(game.steps[steps_out[i]["k"]], cfg.refine_mult, ":again")
        if again is not None:
            steps_out[i] = again
    for rec in steps_out:                             # a world that misses a step takes the step's mean over the others
        bw = rec["by_world"]
        if not bw:
            continue
        mean_step = float(np.mean(list(bw.values())))
        for w in range(n_worlds):
            world_tot[w] += bw.get(str(w), mean_step)
            world_n[w] += 1
    answered_k = [s.k for s in game.steps if s.cmd is not None]
    luck_total = float(sum(s["luck"] for s in steps_out))
    se_total = math.sqrt(sum(s["se"] ** 2 for s in steps_out))
    follow_total = float(sum(s["follow_up"] for s in steps_out))
    played = game.ended_by == "played" and game.result is not None
    end = float(game.result) if (played and game.result is not None) else float(W[-1])
    if played and covered and steps_out[-1]["k"] != answered_k[-1]:
        played = False                                # the worlds stop short of the end: the ledger closes there
        end = float(steps_out[-1]["after"])
    start = float(W[0])
    full = [w for w in range(n_worlds) if world_n[w] == covered and covered]
    spread = float(np.std([world_tot[w] for w in full], ddof=1)) if len(full) > 1 else 0.0
    absl = sum(abs(s["luck"]) for s in steps_out) or 1.0
    top = sorted(({"turn": s["turn"], "k": s["k"], **e} for s in steps_out for e in s["events"]),
                 key=lambda e: -abs(e["credit"]))
    answered = [s for s in game.steps if s.cmd is not None]
    return {
        "schema": SCHEMA, "source": game.source, "side": side, "names": list(game.info.names),
        "result": game.result, "ended_by": game.ended_by, "turns": game.steps[-1].turn if game.steps else 0,
        "steps_total": len(answered), "steps_covered": covered, "left_out": left_out,
        "ledger": {"start": round(start, 5), "luck": round(luck_total, 5), "follow_up": round(follow_total, 5),
                   "remainder": round(end - start - luck_total - follow_total, 5), "end": round(end, 5),
                   "end_is": "the result" if played else ("the estimate at the last step covered"
                                                          if game.ended_by == "played"
                                                          else "the estimate when the game stopped"),
                   "complete": covered == len(answered)},
        "luck": {"total": round(luck_total, 5), "se_dice": round(se_total, 5), "sd_worlds": round(spread, 5),
                 "worlds": len(full), "by_world": [round(float(world_tot[w]), 5) for w in full]},
        "invented": {"steps_with_any": int(sum(s["invented_share"] > 0 for s in steps_out)),
                     "share_of_lines": round(float(np.mean([s["invented_share"] for s in steps_out])) if steps_out
                                             else 0.0, 4),
                     "abs_luck_weighted_share": round(sum(abs(s["luck"]) * s["invented_share"] for s in steps_out)
                                                      / absl, 4),
                     "realised_steps": int(sum(s["invented_realised"] > 0 for s in steps_out)),
                     "rule": cfg.invent},
        "second_opinion": {"material_luck": round(float(sum(s["luck_material"] for s in steps_out)), 4),
                           "unit": "Pokemon (one Pokemon standing = 1, a team's whole health = 1)"},
        "estimates": [round(float(x), 4) for x in W],
        "stand_in_steps": int(sum(s["stand_in"] for s in steps_out)),
        "redrawn_steps": int(sum(s["redrawn"] for s in steps_out)),
        "held_not_redrawn_steps": int(sum(s["held"] and not s["redrawn"] for s in steps_out)),
        "top_events": top[:8], "steps": steps_out,
        "cost": {"cpu_s": round(time.process_time() - t0, 2), "lines": int(sum(s["lines_split"] for s in steps_out)),
                 "n_seeds": cfg.n_seeds},
    }


def _nothing(game: Game, why: str, provider: Any) -> Dict[str, Any]:
    """The record of a game no step of which could be scored, with the reason."""
    answered = [s for s in game.steps if s.cmd is not None]
    stop = getattr(provider, "stop", None)
    return {"schema": SCHEMA, "source": game.source, "side": game.side, "names": list(game.info.names),
            "result": game.result, "ended_by": game.ended_by, "turns": game.steps[-1].turn if game.steps else 0,
            "steps_total": len(answered), "steps_covered": 0,
            "left_out": [{"k": s.k, "turn": s.turn, "why": why} for s in answered], "stop": stop,
            "ledger": None, "luck": None, "top_events": [], "steps": [], "estimates": []}
