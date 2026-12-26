"""PLANTED CASES through the whole tracker (:mod:`main.luck.planted`): tiny scripted games whose luck is known by
construction, scored with a forward that answers 0.5 everywhere, so only results move the estimate.

They pin the four things the design promises: a crit that lost the game takes the game's luck; a crit that changed
nothing is credited nothing; a miss that did not matter is credited (next to) nothing; and a wake-up from sleep is
luck at all (the simulator rolled the counter turns earlier: without the redraw of ``engine.held_dice`` the re-roll
of the wake-up turn never varies and this test fails). Also: the ledger adds up exactly, the realised line replays to
the game's own next position at every step, the record is a function of its inputs, the same engine re-rolls ANY
pair of choices, and a game written in the add-on's saved format reads back to the same lines."""
from __future__ import annotations

import json

import numpy as np
import pytest

from main.luck import engine as E
from main.luck import game as G
from main.luck import planted as P
from main.luck import saved_test as SV_T
from main.luck import tracker as T

pytestmark = [pytest.mark.sim]


@pytest.fixture(scope="module")
def reroller():
    rr = E.Reroller(P.flat_forward)
    yield rr
    rr.close()


def _track(name: str, rr: E.Reroller, redraws: int = 8, **cfg):
    g = G.from_log(P.build(name), "p1", source=name)
    prov = E.TruthStates(g, redraws=redraws)
    try:
        return g, T.track(g, prov, rr, T.Config(n_seeds=64, **cfg), key=name)
    finally:
        prov.close()


def _event(rec, turn: int, needle: str):
    hits = [e for s in rec["steps"] if s["turn"] == turn for e in s["events"] if needle in e["name"]]
    assert len(hits) == 1, f"turn {turn}: {[e['name'] for s in rec['steps'] if s['turn'] == turn for e in s['events']]}"
    return hits[0]


def _ledger_closes(rec) -> None:
    lg = rec["ledger"]
    assert lg["start"] + lg["luck"] + lg["follow_up"] + lg["remainder"] == pytest.approx(lg["end"], abs=1e-4)
    assert rec["left_out"] == [] and lg["complete"]


def test_a_crit_that_lost_the_game_takes_the_games_luck(reroller):
    g, rec = _track("losing_crit", reroller)
    assert g.result == 0.0 and len(rec["steps"]) == 1
    _ledger_closes(rec)
    crit = _event(rec, 1, "was a critical hit on your Jolteon")
    assert crit["credit"] < -0.35 and 0.01 < crit["odds"] < 0.2
    assert rec["luck"]["total"] < -0.35 and rec["top_events"][0]["name"] == crit["name"]
    assert abs(rec["luck"]["total"] - crit["credit"]) < 0.08, "the rest of the turn's dice are worth little"
    assert rec["second_opinion"]["material_luck"] < -0.5, "the material score agrees on the sign"


def test_a_crit_that_changed_nothing_is_credited_nothing(reroller):
    g, rec = _track("harmless_crit", reroller)
    assert g.result == 1.0
    _ledger_closes(rec)
    crit = _event(rec, 2, "was a critical hit on their Milotic")
    assert abs(crit["credit"]) < 1e-6 and crit["odds"] < 0.25, "rare, and worth nothing: the hit knocked it out anyway"
    assert abs(rec["luck"]["total"]) < 0.06


def test_a_miss_that_did_not_matter_is_credited_next_to_nothing(reroller):
    g, rec = _track("idle_miss", reroller)
    assert g.result == 1.0
    _ledger_closes(rec)
    miss = _event(rec, 1, "Hydro Pump missed")
    assert 0.0 <= miss["credit"] < 0.06 and 0.05 < miss["odds"] < 0.45
    assert abs(rec["luck"]["total"]) < 0.06


def test_an_early_wake_is_luck_because_the_sleep_counter_is_drawn_again(reroller):
    g, rec = _track("early_wake", reroller)
    assert g.result == 0.0
    _ledger_closes(rec)
    wake_turn = max(s["turn"] for s in rec["steps"])
    woke = _event(rec, wake_turn, "their Milotic woke up")
    assert woke["credit"] < -0.2 and woke["odds"] < 0.6
    assert rec["redrawn_steps"] >= 1 and rec["held_not_redrawn_steps"] == 0
    # the same game with the counter left as the simulator rolled it: the wake is certain, and no luck is seen
    _g, frozen = _track("early_wake", reroller, redraws=0)
    last = [s for s in frozen["steps"] if s["turn"] == wake_turn][0]
    assert abs(last["luck"]) < 1e-6 and not any("woke up" in e["name"] for e in last["events"])


def test_the_realised_line_replays_to_the_games_own_next_position(reroller):
    """The engine's self-check: with the true state, the opponent's choice and the game's own dice, the re-roll IS
    the game. A real forward is not needed: the row itself is compared."""
    g = G.from_log(P.build("harmless_crit"), "p1")
    prov = E.TruthStates(g)
    st = g.steps[0]
    state, seed, _w = prov.realised(st)[0]
    b = reroller.reroll([state], "p1", st.cmd, [[seed]], keep_rows=True)[0]
    assert not b.ended and np.array_equal(b.row, g.rows[1])
    prov.close()


def test_the_record_is_a_function_of_its_inputs(reroller):
    _g, a = _track("losing_crit", reroller)
    _g, b = _track("losing_crit", reroller)
    for r in (a, b):
        r.pop("cost")
    assert json.dumps(a, sort_keys=True) == json.dumps(b, sort_keys=True)


def test_the_same_engine_re_rolls_any_pair_of_choices(reroller):
    """The shared piece (a later review of other choices): our action by token or index, the opponent's choice
    replaced or left to the forward, the same seeds for both."""
    g = G.from_log(P.build("early_wake"), "p1")
    prov = E.TruthStates(g, redraws=0)
    state = prov.at(g.steps[0])[0]
    seeds = E.seeds_for("pair", 16)
    spore = reroller.reroll([state], "p1", "move spore", [seeds])
    upper = reroller.reroll([state], "p1", P.MOVE1 + 1, [seeds])
    assert [b.seed for b in spore] == [b.seed for b in upper] == seeds
    assert any("|-status|p2a: Milotic|slp" in ln for b in spore for ln in b.lines)
    assert not any("|slp" in ln for b in upper for ln in b.lines)
    opened = reroller.reroll([state.opened()], "p1", "move spore", [seeds], root_rank=[0])
    assert all(any(ln.startswith("|move|p2a: Milotic|Ice Beam") for ln in b.lines) for b in opened)
    other = state.with_opponent("move icebeam", "p2")
    assert other.log["cmds"] == state.log["cmds"]
    with pytest.raises(G.GameError, match="legal"):
        reroller.reroll([state], "p1", "move thunderbolt", [seeds])
    prov.close()


def test_held_dice_names_only_what_a_re_roll_of_the_update_can_show():
    g = G.from_log(P.build("early_wake"), "p1")
    held = E.held_dice(g.info)
    assert held[1] == [] and held[2] == [1] and held[3] == [1], "asleep from the first update, read from the second on"
    bench = ["|switch|p1a: A|A|100/100", "|switch|p2a: B|B|100/100", "|turn|1", '|request|{"active":[]}',
             "|-status|p2a: B|slp|[from] move: Spore", "|turn|2", '|request|{"active":[]}',
             "|switch|p2a: C|C|100/100", "|turn|3", '|request|{"active":[]}',
             "|move|p1a: A|Tackle|p2a: C", "|turn|4", '|request|{"active":[]}',
             "|switch|p2a: B|B|80/100 slp", "|turn|5", '|request|{"active":[]}', "|turn|6"]
    from main.value_search import info_set as IS

    info = IS.InfoSet(format_id="gen3ou", names=("a", "b"), side="p1", team="", lines=tuple(bench), cmds=())
    assert E.held_dice(info) == [[], [], [1], [], [], [1]], "a sleeper on the bench rolls nothing until it is back"


def test_a_saved_game_reads_back_to_the_same_lines_and_choices(tmp_path, reroller):
    """The add-on's saved format, written here from a planted game the way a server frames it (battle lines and
    request as separate messages, request ids, clock values, a rating on the player lines, the room's lines), with
    and without the packed team."""
    from main.luck import saved as SV

    g = G.from_log(dict(P.build("early_wake"), names=["Viewer", "Opponent"]), "p1")
    for with_team in (True, False):
        path = tmp_path / f"game_{int(with_team)}.jsonl"
        _write_saved(g, path, with_team)
        got, extras = SV.read(str(path))
        assert got.info.lines == g.info.lines and got.info.cmds == g.info.cmds
        assert [(s.k, s.turn, s.writes, s.ends) for s in got.steps] == [(s.k, s.turn, s.writes, s.ends) for s in g.steps]
        assert got.result == g.result and got.rows is None
        assert extras["panel"] == [0.25] * len(g.steps)
        if with_team:
            assert got.info.team == g.info.team and not extras["notes"]
        else:
            assert any("rebuilt from the request" in n for n in extras["notes"])
            assert G.from_log(dict(g.truth, teams=[got.info.team, g.truth["teams"][1]]), "p1").info.lines == g.info.lines, \
                "the rebuilt team plays the same battle"


def _write_saved(g: G.Game, path, with_team: bool) -> None:
    ev, seq, rqid, k = [], 0, 0, 0

    def add(d: dict) -> None:
        nonlocal seq
        ev.append(dict(d, seq=seq, t=1700000000000 + seq))
        seq += 1

    add({"k": "head", "where": "local", "side": "p1", "name": g.info.names[0], "rated": False, "format": "gen3ou",
         "team": {"packed": g.info.team, "from": "utm"} if with_team else None, "joined_at_turn": 0})
    for s, seg in enumerate(g.segments):
        body = [ln for ln in seg if not ln.startswith("|request|")]
        lines = ["|init|battle", "|title|a vs. b", "|j|someone"] if s == 0 else []
        for ln in body:
            if ln.startswith("|t:|"):
                ln = f"|t:|{1700000000 + s}"
            if ln.startswith("|player|"):
                p = ln.split("|")
                p[4], p[5] = "1", "1500"
                ln = "|".join(p)
            lines.append(ln)
        if lines:
            add({"k": "in", "conn": 1, "lines": lines + ["|inactive|Time left: 120 sec"], "n": len(lines) + 1,
                 "dropped": []})
        for ln in (x for x in seg if x.startswith("|request|")):
            rqid += 1
            add({"k": "in", "conn": 1, "lines": [ln[:-1] + f',"rqid":{rqid}' + "}"], "n": 1, "dropped": []})
            if G.is_decision(ln) and k < len(g.info.cmds):
                rq = json.loads(ln[len("|request|"):])
                tok = g.info.cmds[k]
                k += 1
                ids = [m["id"] for m in rq["active"][0]["moves"]]
                add({"k": "advice", "rqid": rqid, "status": "ok", "win": 0.25, "model": {"id": "none"}})
                add({"k": "out", "conn": 1, "text": "/choose move 1|%d" % rqid, "rqid": rqid})   # changed below
                add({"k": "out", "conn": 1, "text": "/undo", "rqid": rqid})
                add({"k": "out", "conn": 1, "text": f"/choose move {ids.index(tok[5:]) + 1}|{rqid}", "rqid": rqid})
    add({"k": "end", "result": "loss"})
    path.write_bytes(SV_T.piece(ev))
