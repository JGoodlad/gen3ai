"""WORLDS ADVANCED ONE WRITE AT A TIME (``designs/tools/luck_tracker.md`` §3.2, §8.1): the piece the replay rebuild
and the hidden-sets states share.

:func:`fit` takes the worlds that reproduce a game up to a write (each: the opponent's team, the fresh-dice matcher's
report, its seen Pokemon's coordinates) and advances them over the next write, as ``main.value_search.honest_inc``
does: each world as it is; else projected onto the new information set; else, when a line of OURS shows other HP
than the game's, :func:`hidden_hp_search`; else the joint chain, its candidates replayed along a carried trajectory.

THE CLASS :func:`hidden_hp_search` exists for: any line of ours that depends on the opponent's hidden exact HP or
stats through something other than their own damage roll on us. Mirror Coat and Counter (twice the damage WE dealt
them), a drain or recoil of theirs, Pain Split, Endeavor, Leech Seed's heal. The matcher re-rolls an opponent's
hidden HP only when a line of THEIRS fails, and the chain judges a candidate on one set of dice, so neither finds
such a world: the HP a returned hit leaves us at fixes theirs to within a point or two of a percent line that allows
several.

:class:`LearningMatcher` also lets the LAST write end with a placeholder request: the request the simulator prints
after the write's battle lines is adopted (the replay rebuild).
"""
from __future__ import annotations

import json
from typing import Any, Dict, List, Optional, Sequence, Tuple

from main.luck.game import is_decision
from main.value_search import honest_worlds as HW
from main.value_search import info_set as IS

#: the stand-in for a request not yet rebuilt (it names a side, so the reader of the viewer's genders accepts it)
PLACEHOLDER = '|request|{"side":{"pokemon":[]},"rebuilt":false}'
#: worlds carried from one write to the next (a request needs one), and drawn anew when none carries on
CARRY, FRESH = 3, 2
#: keyed redraws of what a new write changed in a carried world, before the chain is asked
PROJECTIONS = 6
#: when a line of OURS shows other HP than the game's (a Mirror Coat or Counter returns damage dealt to an opponent
#: whose exact HP the viewer never saw), a carried world is matched again this many times before the chain is asked,
#: alternately on other dice from that opponent's first hit (its exact HP is a hidden die, and the matcher re-rolls it
#: only for THEIR lines) and with that opponent's set drawn anew (its max HP decides which exact HP its percent lines
#: allow)
HP_RETRIES = 1200
#: ``_hidden_hp_search``: local moves and fresh draws of the implicated Pokemon's set, dice per set for the game so
#: far, tries per exact HP at the write itself, and the whole search's bound in matcher jobs for the game so far
HHP_LOCAL, HHP_FRESH, HHP_DICE, HHP_LAST, HHP_JOBS = 40, 40, 28, 12, 2500


class LearningMatcher(HW.Matcher):
    """``honest_worlds.Matcher`` over an information set whose LAST segment ends with :data:`PLACEHOLDER`: the first
    world that reproduces every battle line of that segment shows the request the simulator prints after them; it is
    adopted (``request``), the matcher is given the completed information set, and the world is matched again.
    ``final``: the last segment ends the game and has no request. A world that reproduces every segment is ``ok``
    here whether or not the viewer has a decision open at the end."""

    def __init__(self, header: dict, final: bool):
        self.header = header
        self.final = final
        self.request: Optional[str] = None
        #: only a write that ends with the placeholder is given a request; a real request is compared like any line
        self.learning = bool(header["segments"]) and bool(header["segments"][-1]) \
            and header["segments"][-1][-1] == PLACEHOLDER
        super().__init__(json.dumps(header))

    def __call__(self, jobs: Sequence[dict]) -> List[dict]:
        out = []
        for j in jobs:
            r = super().__call__([j])[0]
            last = len(self.header["segments"]) - 1
            if self.learning and not self.final and self.request is None and not r["ok"]:
                f = r.get("fail") or {}
                seg = self.header["segments"][last]
                got = list(f.get("lines") or [])
                if (f.get("segment") == last and int(f.get("lcp", -1)) == len(seg) - 1 and len(got) == len(seg)
                        and got[-1].startswith("|request|")):
                    self.request = got[-1]
                    self.header["segments"][last] = seg[:-1] + [self.request]
                    self._send("INFOSET " + json.dumps(self.header))
                    r = super().__call__([j])[0]
            # the matcher's own ``ok`` also asks for an open decision of the viewer at the end; a write that ends the
            # game, or one after which only the opponent chooses, has none
            if not r["ok"] and int(r["matched"]) == int(r["segments"]):
                r = dict(r, ok=True)
            out.append(r)
        return out


def fit(smp: Any, info: IS.InfoSet, worlds: List[dict], final: bool, carry: int = CARRY
        ) -> Optional[Tuple[List[dict], Optional[str]]]:
    """Advance the carried worlds over ``info``'s last segment; the worlds that reproduce it and the request learned,
    or None when no world reproduces its battle lines. A world is ``{"team", "rep", "coords"}``: the opponent's team,
    the matcher's report through the last write, and its seen Pokemon's coordinates (the incremental builder's:
    item, ability, spread and moves by nickname). In order, as ``main.value_search.honest_inc`` does it:

    1. each carried world as it is (its trajectory replayed, the new write matched);
    2. each carried world PROJECTED onto this information set (a Pokemon newly seen drawn, a set lacking a newly
       revealed move redrawn, the never-seen ones redrawn), its trajectory replayed as far as its lines still hold;
    3. the joint chain, started from a carried world's projection when there is one."""
    sc = HW.Scaffold.of(info)
    key = info.key()
    hdr = json.loads(sc.header)
    kept: List[dict] = []
    fails_ours = False
    implicated: Optional[int] = None
    projected: Optional[dict] = None

    def ours_hp_line(r: dict) -> Optional[int]:
        """When a world's replay first differs on an HP line of OURS: the seen opponent Pokemon it implicates."""
        f = r.get("fail") or {}
        seg, k = f.get("segment"), int(f.get("lcp", 0))
        got = list(f.get("lines") or [])
        if seg is None or seg >= len(sc.segments) or k >= len(sc.segments[seg]) or k >= len(got):
            return None
        ln = sc.segments[seg][k]
        if not ln.startswith((f"|-damage|{info.side}a", f"|-heal|{info.side}a", f"|-sethp|{info.side}a")):
            return None
        return sc.implicated(seg, k)

    def coords_of(st: Sequence) -> dict:
        return {mon.nick: c for mon, c in zip(sc.seen, st)}

    with LearningMatcher(hdr, final) as m:
        for j, w in enumerate(worlds):
            job = smp._job(sc, w["team"], f"carry{j}", key, True)
            rep = w["rep"]
            job["prefix"] = {"seed": rep["seed"], "trail": rep["trail"], "cmds": rep["cmds"], "upto": len(rep["trail"])}
            r = m([job])[0]
            if r["ok"]:
                kept.append(dict(w, rep=r))
            elif ours_hp_line(r) is not None:
                fails_ours, implicated = True, ours_hp_line(r)
        if not kept:
            for j, w in enumerate(worlds):
                for a in range(PROJECTIONS):
                    st, _changed = smp._project(sc, key, f"p{j}:{a}", w["coords"])
                    ents = smp._render(sc, st)
                    never = smp._never(HW.rng_of(key, "never", j, a), sc, legal=True)
                    if never is None:
                        continue
                    tw = "]".join(ents + never)
                    if not smp._legal(sc, ents, tw):
                        continue
                    job = smp._job(sc, tw, f"proj{j}:{a}", key, True)
                    rep = w["rep"]
                    job["prefix"] = {"seed": rep["seed"], "trail": rep["trail"], "cmds": rep["cmds"],
                                     "upto": len(rep["trail"])}
                    r = m([job])[0]
                    if r["ok"]:
                        kept.append({"team": tw, "rep": r, "coords": coords_of(st)})
                        break
                    if ours_hp_line(r) is not None and projected is None:
                        fails_ours, implicated = True, ours_hp_line(r)
                        projected = {"team": tw, "rep": rep, "coords": coords_of(st)}
        if not kept and fails_ours and implicated is not None:
            base = projected or (worlds[0] if worlds else None)
            if base is not None:
                got = hidden_hp_search(smp, info, sc, hdr, base, implicated, m)
                if got is not None:
                    kept.append(got)
        if not kept:
            rec: dict = {"seen": len(sc.seen), "size": sc.size, "segments": len(sc.segments), "evaluations": 0,
                         "feeds": 0, "steps": 0}
            init = smp._project(sc, key, "init", worlds[0]["coords"])[0] if worlds else None
            match: Any = m
            if worlds:
                # every candidate is replayed along a carried world's trajectory as far as its lines still hold (one
                # attempt a segment) and matched on fresh dice only from there: the chain's work is the new write
                rep0 = worlds[0]["rep"]
                pref = {"seed": rep0["seed"], "trail": rep0["trail"], "cmds": rep0["cmds"], "upto": len(rep0["trail"])}

                def match(jobs: Sequence[dict]) -> List[dict]:
                    return m([dict(j, prefix=pref) for j in jobs])

            samples = smp._chain(sc, key, FRESH + 1, rec, match, init=init)
            fails: Dict[str, int] = {}
            for j, st in enumerate(samples):
                if len(kept) >= FRESH:
                    break
                built = smp._one_world(info, sc, key, j, st, None, rec, fails, match, strict=False)
                if built is not None:
                    kept.append({"team": built[1], "rep": built[5], "coords": coords_of(st)})
        learning = bool(sc.segments[-1]) and sc.segments[-1][-1] == PLACEHOLDER
        if not kept or (learning and m.request is None):
            return None
        return kept[:carry], m.request


def _exact_hp(lg: dict, side: str, ident: str) -> Optional[str]:
    """The exact ``hp/max`` of the opponent Pokemon ``ident`` (``p1: Nick``) at the end of a world's log, read off the
    opponent's own last request in that world's replay."""
    from agents.battle.core_replay import run_core

    rec, _ = IS._recorded(lg, len(lg["cmds"]), side, label="hp")
    res = run_core([rec], trackers=False, obs=False)[0]
    opp = 1 if side == "p1" else 0
    last = None
    for sd, lines in res.get("chunks", []):
        if sd == opp:
            for ln in lines:
                if ln.startswith("|request|") and '"side"' in ln:
                    last = ln
    if last is None:
        return None
    for p in json.loads(last[len("|request|"):])["side"]["pokemon"]:
        if p["ident"] == ident:
            return str(p["condition"]).split(" ")[0]
    return None


def hidden_hp_search(smp: Any, info: IS.InfoSet, sc: HW.Scaffold, hdr: dict, w0: dict, imp: int,
                      m: "LearningMatcher") -> Optional[dict]:
    """A world for a write in which a line of OURS depends on an opponent's exact hidden HP (Mirror Coat or Counter
    returning the damage we dealt it). The matcher re-rolls a hidden HP only for the opponent's own lines, and the
    chain judges a candidate on one set of dice, so neither finds it. Here, per candidate set of the implicated
    Pokemon (the carried one, its other natures, local moves of its spread, fresh prior draws):

    1. the game UP TO this write is matched again on other dice from that Pokemon's first hit, and the trajectories
       are sorted by the exact HP they leave it with (read off the world's own replay);
    2. each distinct exact HP gets a few cheap tries at the write itself (one segment, the trajectory replayed).

    The first world that reproduces the write is returned; None when the budget is spent."""
    side = info.side
    mon = sc.seen[imp]
    ident = f"{info.opp}: {mon.nick}"
    key = info.key()
    segs = info.segments()
    prev_decided = len(segs) >= 2 and segs[-2][-1].startswith("|request|") and is_decision(segs[-2][-1])
    prev = IS.InfoSet(format_id=info.format_id, names=info.names, side=side, team=info.team,
                      lines=tuple(ln for sg in segs[:-1] for ln in sg),
                      cmds=info.cmds[:-1] if prev_decided else info.cmds)
    sc_prev = HW.Scaffold.of(prev)
    hits = [x for idn, at in (hdr["hp_last"][-1] if hdr["hp_last"] else []) if idn.replace("a: ", ": ") == ident
            for x in at]
    if not hits:
        return None
    upto = int(min(hits))
    if not all(x.nick in w0["coords"] for x in sc.seen):
        return None
    base_state, base_moves = w0["coords"][mon.nick]
    ms = smp._sampler(f"{key}:hhp", imp, mon)
    rng = HW.rng_of(key, "hhp")
    from agents.gen3_data import natures

    cands: List[Tuple[Any, List[str]]] = [(base_state, list(base_moves))]
    for nat in sorted(natures.multipliers()):
        st1 = (base_state[0], base_state[1], nat, base_state[3], base_state[4])
        if st1 != base_state and ms.logp(st1) > -1e300:
            cands.append((st1, list(base_moves)))
    cur = base_state
    for _ in range(HHP_LOCAL):
        cur2 = ms.local(cur)[0]
        cands.append((cur2, smp._fit(rng, mon, cur2, list(base_moves))))
        if rng.random() < 0.5:
            cur = cur2
    for _ in range(HHP_FRESH):
        st1 = ms.draw()
        cands.append((st1, smp._fit(rng, mon, st1, None)))
    jobs = 0
    rep0 = w0["rep"]
    with HW.Matcher(sc_prev.header) as mp:
        for ci, (st1, mv) in enumerate(cands):
            c2 = dict(w0["coords"])
            c2[mon.nick] = (st1, mv)
            ents = smp._render(sc, [c2[x.nick] for x in sc.seen])
            tw = "]".join(ents + w0["team"].split("]")[len(sc.seen):])
            if not smp._legal(sc, ents, tw):
                continue
            tried: Dict[str, int] = {}
            misses = 0
            for a in range(HHP_DICE):
                if jobs >= HHP_JOBS:
                    return None
                job = smp._job(sc_prev, tw, f"hhp{ci}:{a}", prev.key(), True)
                job["prefix"] = {"seed": rep0["seed"], "trail": rep0["trail"], "cmds": rep0["cmds"],
                                 "upto": min(upto, len(rep0["trail"]))}
                job["max_feeds"] = 60_000
                r1 = mp([job])[0]
                jobs += 1
                if not (r1["ok"] or int(r1["matched"]) == int(r1["segments"])):
                    misses += 1
                    if misses >= 4 and not tried:
                        break                       # this set does not even reproduce the game so far
                    continue
                lg = {"format_id": info.format_id, "seed": r1["seed"], "names": list(info.names),
                      "teams": [info.team, tw] if side == "p1" else [tw, info.team], "cmds": list(r1["cmds"]),
                      "reseed": [list(x) for x in r1["reseed"]]}
                if r1.get("rolls"):
                    lg["rolls"] = [list(x) for x in r1["rolls"]]
                hp = _exact_hp(lg, side, ident) or "?"
                if tried.get(hp, 0) >= 1:
                    continue                        # this exact HP had its tries at the write
                tried[hp] = tried.get(hp, 0) + 1
                for t in range(HHP_LAST):
                    job2 = smp._job(sc, tw, f"hhp{ci}:{a}:{t}", key, True)
                    job2["prefix"] = {"seed": r1["seed"], "trail": r1["trail"], "cmds": r1["cmds"],
                                      "upto": len(r1["trail"])}
                    job2["max_feeds"] = 20_000
                    r2 = m([job2])[0]
                    if r2["ok"]:
                        return {"team": tw, "rep": r2, "coords": c2}
    return None


def explain(smp: Any, info: IS.InfoSet, best: Optional[list]) -> dict:
    """The first line the best candidate's replay prints otherwise than the game (the simulator's against the log's)."""
    if best is None:
        return {}
    try:
        sc = HW.Scaffold.of(info)
        ents = [smp._entry(m, best[i][0], best[i][1]) for i, m in enumerate(sc.seen)]
        never = smp._never(HW.rng_of(info.key(), "explain"), sc, legal=False) or []
        r = HW.match(sc.header, [smp._job(sc, "]".join(ents + never), "explain", info.key(), True)])[0]
    except Exception as e:                           # a courtesy: the stop stands without it
        return {"explain_error": f"{type(e).__name__}: {str(e)[:120]}"}
    f = r.get("fail") or {}
    seg = f.get("segment")
    if seg is None or seg >= len(sc.segments):
        return {}
    ref, have = sc.segments[seg], list(f.get("lines") or [])
    for i, want in enumerate(ref):
        got = have[i] if i < len(have) else None
        if got != want and not want.startswith("|request|"):
            return {"game_line": want[:200], "simulator_line": (got or "(nothing)")[:200]}
    return {}


def diversify(smp: Any, info: IS.InfoSet, worlds: List[dict], want: int) -> List[dict]:
    """More worlds for an information set a few already reproduce, up to ``want``: the joint chain started at a
    world's own coordinates (it fits, so the chain samples at once: Metropolis-Hastings over one seen Pokemon at a
    time), each sample's never-seen Pokemon drawn anew, every candidate replayed along that world's trajectory. The
    new worlds differ from their parent in what the lines leave open; a coordinate the lines pin (the hidden-HP class)
    stays the parent's, which is what a world of that game must hold."""
    if not worlds or len(worlds) >= want:
        return list(worlds)
    sc = HW.Scaffold.of(info)
    key = info.key()
    out = list(worlds)
    final = not (sc.segments[-1] and sc.segments[-1][-1].startswith("|request|"))
    with LearningMatcher(json.loads(sc.header), final) as m:
        for b, w in enumerate(worlds):
            if len(out) >= want or not all(mon.nick in w["coords"] for mon in sc.seen):
                continue
            rep0 = w["rep"]
            pref = {"seed": rep0["seed"], "trail": rep0["trail"], "cmds": rep0["cmds"], "upto": len(rep0["trail"])}

            def match(jobs: Sequence[dict], pref: dict = pref) -> List[dict]:
                return m([dict(j, prefix=pref) for j in jobs])

            rec: dict = {"seen": len(sc.seen), "size": sc.size, "segments": len(sc.segments), "evaluations": 0,
                         "feeds": 0, "steps": 0}
            need = -(-(want - len(worlds)) // len(worlds))
            try:
                samples = smp._chain(sc, f"{key}:div{b}", need, rec, match, init=[w["coords"][x.nick] for x in sc.seen])
            except Exception:                        # the parent stays; diversity is a courtesy
                continue
            fails: Dict[str, int] = {}
            for j, st in enumerate(samples):
                if len(out) >= want:
                    break
                built = smp._one_world(info, sc, f"{key}:div{b}", j, st, None, rec, fails, match, strict=False)
                if built is not None:
                    out.append({"team": built[1], "rep": built[5],
                                "coords": {mon.nick: c for mon, c in zip(sc.seen, st)}})
    return out
