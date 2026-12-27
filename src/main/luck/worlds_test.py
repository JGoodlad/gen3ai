"""Why the hidden-sets states stop (:mod:`main.luck.worlds`), on hand-written streams; no builder is run."""
from __future__ import annotations

import pytest

from main.luck import worlds as WD
from main.luck.game import Game, GameError, build_steps
from main.value_search import info_set as IS
from main.value_search.world_draws import WorldError

RQ = '|request|{"active":[{"moves":[]}],"side":{"pokemon":[]}}'
LINE = {"game_line": "|-damage|p2a: B|40/100", "simulator_line": "|-damage|p2a: B|44/100"}


def _game() -> Game:
    lines = [ln for t in range(1, 5) for ln in ("|", f"|turn|{t}", RQ)]
    info = IS.InfoSet(format_id="gen3ou", names=("Us", "Them"), side="p1", team="", lines=tuple(lines),
                      cmds=("move x",) * 3)
    return Game(info=info, steps=build_steps(info), rows=None, masks=None, result=None, ended_by="open", source="test")


class _NoWholeGame:
    def sample_info(self, *_a):
        raise WorldError("the whole game: budget")


def _stopped(monkeypatch, stop, reach=-1) -> WD.HiddenStates:
    """States whose whole-game build failed and whose write-by-write build ended at ``stop``."""
    monkeypatch.setattr(WD, "incremental", lambda *_a, **_k: ([], reach, stop))
    st = WD.HiddenStates(_game(), sampler=_NoWholeGame(), budget_s=1.0)
    if reach >= 0:                                    # as after a build that left worlds through ``reach``
        st.hw, st.reach = object(), reach
    return st


def _out_of_time(monkeypatch) -> dict:
    """The stop :func:`worlds.incremental` itself writes when its time is gone."""
    clock = iter([0.0, 100.0])
    monkeypatch.setattr(WD.time, "monotonic", lambda: next(clock))
    ws, reach, stop = WD.incremental(_game(), 6, None, budget_s=1.0)
    monkeypatch.undo()
    assert ws == [] and reach == -1 and stop is not None
    return dict(stop, turn=3)


def test_a_build_that_ran_out_of_time_says_so_and_claims_no_disagreement(monkeypatch):
    stop = _out_of_time(monkeypatch)
    st = _stopped(monkeypatch, stop)
    steps = st.game.steps
    for text in (st.why_not(steps[2]), str(pytest.raises(GameError, st.rows).value),
                 str(pytest.raises(GameError, st.at, steps[2]).value)):
        assert "ran out of its time before turn 3" in text and "--budget" in text
        assert "agrees with what was seen" not in text


def test_a_line_no_state_reproduced_is_named(monkeypatch):
    st = _stopped(monkeypatch, {"segment": 2, "turn": 3, "why": "no honest world fits", **LINE})
    text = st.why_not(st.game.steps[2]) or ""
    assert "no full state was found" in text and "turn 3" in text
    assert LINE["game_line"] in text and LINE["simulator_line"] in text and "time" not in text


def test_the_last_step_reached_gives_the_stop_as_its_reason_too(monkeypatch):
    """Its own states exist, but the position after it lies past the stop: the reason is the stop's."""
    st = _stopped(monkeypatch, _out_of_time(monkeypatch), reach=1)
    steps = st.game.steps
    assert st.why_not(steps[0]) is None
    assert "ran out of its time" in (st.why_not(steps[1]) or "")
    st.stop = None                                    # a build that reached every decision has nothing to say
    assert st.why_not(steps[1]) is None
