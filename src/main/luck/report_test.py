"""The report's headline and event rules (:mod:`main.luck.report`): corrected by phase, modest, and no "mattered
most" without a clear lead."""
from __future__ import annotations

import pytest

from main.luck import report as R


def _step(k, turn, luck, se=0.01, events=(), by_world=None, material=0.0):
    return {"k": k, "turn": turn, "luck": luck, "se": se, "luck_material": material,
            "events": [dict(name=n, kind="event", odds=o, credit=c, se=s) for n, o, c, s in events],
            "by_world": by_world or {"0": luck}}


def _rec(steps, start=0.5, end=1.0):
    luck = sum(s["luck"] for s in steps)
    return {"side": "p1", "names": ["Me", "Opponent"], "result": end, "ended_by": "played", "turns": 30,
            "steps": steps, "steps_covered": len(steps), "steps_total": len(steps), "left_out": [],
            "ledger": {"start": start, "luck": luck, "follow_up": 0.0, "remainder": end - start - luck, "end": end,
                       "end_is": "the result"},
            "luck": {"total": luck, "se_dice": 0.01, "sd_worlds": 0.0, "worlds": 1}, "invented": {}, "top_events": []}


def test_every_swing_counts_0_85_early_or_late():
    rec = _rec([_step(0, 1, 0.30), _step(1, 20, -0.20)])
    h = R.headline(rec, hidden=False)
    assert h["exact_points"] == pytest.approx(100 * 0.85 * (0.30 - 0.20), abs=0.05)
    assert h["raw_points"] == pytest.approx(10.0) and h["points"] % 5 == 0
    assert h["low"] % 5 == 0 and h["high"] % 5 == 0 and h["low"] <= h["exact_points"] <= h["high"]
    assert R.factor(1) == R.factor(40) == {"factor": 0.85, "se": 0.06}


@pytest.mark.parametrize("points,want", [(0, "about even"), (-4, "about even"), (-10, "somewhat unlucky"),
                                         (12, "somewhat lucky"), (-22, "unlucky"), (40, "very lucky")])
def test_words_come_first_and_are_modest(points, want):
    assert R.word(points) == want


def test_the_range_widens_with_hidden_sets_and_with_the_factors_uncertainty():
    rec = _rec([_step(0, 2, 0.30, by_world={"0": 0.30, "1": 0.20})])
    cal = dict(R.CAL, hidden_sd=0.10)
    open_ = R.headline(rec, hidden=False, cal=cal)
    hid = R.headline(rec, hidden=True, cal=cal)
    assert hid["sd_points"] > open_["sd_points"] and hid["sd_parts_points"]["hidden_sets"] == 10.0
    assert open_["sd_parts_points"]["factor"] == pytest.approx(100 * 0.30 * 0.06, abs=0.1)
    assert open_["sd_parts_points"]["sampled_teams"] > 0


def test_mattered_most_needs_a_clear_lead():
    clear = _rec([_step(0, 9, -0.25, events=[("a crit", 0.06, -0.24, 0.01)]),
                  _step(1, 12, 0.03, events=[("a miss", 0.2, 0.03, 0.01)])])
    ev = R.events(clear)
    assert ev["most"] is not None and ev["most"]["name"] == "a crit" and ev["most"]["points"] == pytest.approx(-20.4)
    # (-0.24 on turn 9, times the one factor 0.85)
    close = _rec([_step(0, 9, -0.12, events=[("a crit", 0.06, -0.12, 0.03)]),
                  _step(1, 12, 0.10, events=[("a miss", 0.2, 0.10, 0.03)])])
    ev = R.events(close)
    assert ev["most"] is None and [e["name"] for e in ev["top"]] == ["a crit", "a miss"], "listed in turn order"
    txt = R.text(close, hidden=False)
    assert "none stands out" in txt and "mattered most" not in txt
    assert "mattered most" in R.text(clear, hidden=False)


def test_the_report_never_names_another_choice_and_says_what_it_rests_on():
    txt = R.text(_rec([_step(0, 6, -0.25, events=[("their Machamp's Cross Chop was a critical hit", 0.06, -0.24, 0.01)])],
                      end=0.0), hidden=True)
    assert "unlucky" in txt.splitlines()[2] and "would have" not in txt and "should have" not in txt
    assert "Almost all of it was one event: on turn 6" in txt
    assert "bot games, not on people" in txt and "sampled" in txt


def test_a_forfeit_is_not_called_a_result():
    rec = _rec([_step(0, 9, -0.05)])
    rec["ended_by"] = "forfeit"
    assert "not counted as a result" in R.text(rec, hidden=False).splitlines()[0]


def test_the_word_follows_the_range():
    wide = _rec([_step(0, 20, 0.20, se=0.10)])
    h = R.headline(wide, hidden=False)
    assert not h["clear_of_zero"] and h["word"] == "probably somewhat lucky"
    assert "no luck at all is possible" in R.text(wide, hidden=False)
    tight = _rec([_step(0, 20, 0.30, se=0.02)])
    h = R.headline(tight, hidden=False)
    assert h["clear_of_zero"] and h["word"] == "lucky" and "no luck at all" not in R.text(tight, hidden=False)


def test_also_rans_under_five_points_are_dropped_and_a_blind_material_score_is_said():
    rec = _rec([_step(0, 9, -0.25, events=[("a burn", 0.2, -0.24, 0.01)], material=0.0),
                _step(1, 12, 0.04, events=[("a miss", 0.2, 0.04, 0.01)], material=0.3),
                _step(2, 15, 0.08, events=[("a crit", 0.06, 0.08, 0.01)], material=0.5)])
    ev = R.events(rec)
    assert [e["name"] for e in ev["top"]] == ["a burn", "a crit"]
    txt = R.text(rec, hidden=False)
    assert "the network's reading alone" in txt and "a miss" not in txt


def test_an_events_range_across_the_sampled_teams_is_shown():
    st = _step(0, 20, 0.20, events=[("a miss", 0.2, 0.20, 0.01)])
    st["events"][0]["by_world"] = {"0": 0.15, "1": 0.25}
    txt = R.text(_rec([st]), hidden=True)
    assert "+13 to +21 across the sampled teams" in txt, "0.15 and 0.25, times 0.85"


def test_a_forfeit_from_a_lost_position_reads_as_the_loss_it_was():
    rec = _rec([_step(0, 9, -0.05)], end=0.0)
    rec["ended_by"], rec["result"], rec["estimates"] = "forfeit", 0.0, [0.5, 0.02]
    assert "a loss (your own forfeit, at an estimate of 2 %)" in R.text(rec, hidden=False).splitlines()[0]
    rec["estimates"] = [0.5, 0.40]
    assert "not counted as a result" in R.text(rec, hidden=False).splitlines()[0]


def test_an_even_game_names_no_dominant_event():
    rec = _rec([_step(0, 1, -0.10, events=[("a crit", 0.07, -0.10, 0.01)]), _step(1, 9, 0.09)], end=0.5)
    txt = R.text(rec, hidden=False)
    assert "about even" in txt and "Almost all of it" not in txt


def test_a_team_that_misses_a_step_still_counts_towards_the_spread():
    rec = _rec([_step(0, 9, 0.10, by_world={"0": 0.05, "1": 0.15}), _step(1, 30, 0.02, by_world={"0": 0.02})])
    h = R.headline(rec, hidden=True)
    assert h["sd_parts_points"]["sampled_teams"] == pytest.approx(100 * 0.85 * 0.0707, abs=0.1)
