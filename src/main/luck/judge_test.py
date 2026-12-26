"""The judges' pure pieces: the ranking, the action nobody played, the opponent's draw, a verdict."""
import numpy as np

from main.luck import judge as J


def test_ranked_is_the_legal_actions_pick_first():
    lg = np.array([0.0, 3.0, 2.0, 9.0] + [0.0] * 7)
    mask = np.array([1, 1, 1, 0] + [0] * 7, dtype=np.uint8)
    assert J.ranked(lg, mask) == [1, 2, 0]


def test_the_placebo_is_the_best_ranked_action_nobody_played():
    assert J.placebo_action([4, 7, 2, 9], pick=4, played=7) == 2
    assert J.placebo_action([4, 7, 2, 9], pick=4, played=2) == 7
    assert J.placebo_action([4, 7], pick=4, played=7) is None


def test_the_opponents_draw_follows_the_kept_odds():
    lg = np.full(11, -np.inf)
    lg[[2, 5, 8]] = np.log([0.62, 0.30, 0.08])
    assert [a for a, _q in J._ranks(lg)] == [2, 5]            # 0.62 + 0.30 reaches the mass kept
    assert J.draw_rank(lg, 0.0) == 2 and J.draw_rank(lg, 0.67) == 2 and J.draw_rank(lg, 0.68) == 5
    assert J.draw_rank(lg, 0.999999) == 5
    u = J.uniforms("k", 2000)
    assert u == J.uniforms("k", 2000) and abs(np.mean([J.draw_rank(lg, x) == 2 for x in u]) - 0.62 / 0.92) < 0.04


def test_a_verdict_needs_the_floor_and_the_range_clear_of_zero():
    assert J.verdict(-0.08, 0.01)["verdict"] == "pick"
    assert J.verdict(0.08, 0.01)["verdict"] == "choice"
    assert J.verdict(0.03, 0.001)["verdict"] == "no difference"
    v = J.verdict(0.08, 0.05)
    assert v["verdict"] == "no difference" and v["low"] < 0 < v["high"]


def test_paired_is_the_mean_difference_with_the_states_own_error():
    d = J.paired([0.6, 0.7, 0.8], [0.5, 0.5, 0.5])
    assert abs(d["value"] - 0.2) < 1e-9 and abs(d["se"] - 0.1 / np.sqrt(3)) < 1e-9 and d["states"] == 3


def test_the_checkpoint_is_taken_before_the_source_moves_on():
    """What is saved after an item must not already hold the NEXT item's progress: a resumed walk would skip it."""
    state = {"at": 0}
    seen = []

    def source():
        for i in range(4):
            state["at"] = i + 1                              # the walk's own progress, updated before it yields
            yield i

    done = []
    for x in J._each(source(), lambda: seen.append((len(done), state["at"]))):
        done.append(x)
    assert done == [0, 1, 2, 3]
    assert seen == [(1, 1), (2, 2), (3, 3), (4, 4)]
