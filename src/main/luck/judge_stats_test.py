"""The judges' registered test on planted data: a judge whose differences ARE the effect of the choice passes; a
judge of noise fails; a judge that only marks bad positions (its differences for the action nobody played predict
the result as well) is refused as a marker; a judge right in one direction passes that direction only."""
import numpy as np

from main.luck import judge_stats as S


def _games(kind: str, n: int = 400, seed: int = 0):
    """``n`` seat-games of 20 departures each. ``truth`` is the real effect of each departure on the result."""
    rng = np.random.default_rng(seed)
    lines, luck, roles = [], {}, {}
    for i in range(n):
        start = float(rng.uniform(0.3, 0.7))
        lk = float(rng.normal(0, 0.2))
        q = float(rng.normal(0, 1))                           # the position's hidden quality (the marker case)
        truth = rng.normal(0, 0.05, 20)
        if kind == "valid":
            shown, placebo = truth + rng.normal(0, 0.01, 20), rng.normal(0, 0.05, 20)
        elif kind == "noise":
            shown, placebo = rng.normal(0, 0.05, 20), rng.normal(0, 0.05, 20)
        elif kind == "marker":                                # both read the position, neither the choice
            truth = np.zeros(20)
            shown = 0.02 * q + rng.normal(0, 0.04, 20)
            placebo = 0.02 * q + rng.normal(0, 0.04, 20)
        elif kind == "pick_only":                             # right when it favours the pick, noise when not
            shown = np.where(truth < 0, truth, rng.normal(0.06, 0.02, 20))
            truth = np.where(truth < 0, truth, 0.0)
            placebo = rng.normal(0, 0.05, 20)
        else:
            raise ValueError(kind)
        p = start + 0.85 * lk + float(truth.sum()) + (0.15 * q if kind == "marker" else 0.0)
        y = 1.0 if rng.uniform() < min(1.0, max(0.0, p)) else 0.0
        dec = [{"usable": True, "agreed": False, "a_delta": float(a), "a_se": 0.002, "a_delta_placebo": float(z),
                "a_pick": [0.5, 0.5], "a_placebo": [0.5 + float(z) - 0.001, 0.5 + float(z) + 0.001],
                "b_delta": float(a + rng.normal(0, 0.08)), "b_se": 0.04} for a, z in zip(shown, placebo)]
        path = f"g{i}"
        lines.append({"path": path, "side": "p1", "ok": True, "ended_by": "played", "result": y, "start": start,
                      "n_decisions": 40, "decisions": dec})
        luck[(path, "p1")] = lk
        roles[path] = {"p1": "strong" if i % 2 else "weak", "cluster": f"c{i // 2}"}
    return lines, luck, roles


def test_a_judge_that_reads_the_choice_passes_in_both_directions():
    res = S.analyse(*_games("valid"), boot=300)
    assert res["A"]["T1"]["verdict"] in ("PASS", "CALIBRATED")
    assert 0.6 < res["A"]["T1"]["slopes"]["x"]["slope"] < 1.4
    assert res["A"]["T2"]["passes"] == {"choice": True, "pick": True}
    assert res["B"]["T1"]["verdict"] in ("PASS", "CALIBRATED")


def test_a_judge_of_noise_fails():
    res = S.analyse(*_games("noise"), boot=300)
    assert res["A"]["T1"]["verdict"] == "FAIL"
    assert res["A"]["T2"]["passes"] == {"choice": False, "pick": False}


def test_a_judge_that_only_marks_the_position_is_not_passed():
    res = S.analyse(*_games("marker", n=800), boot=300)
    assert res["A"]["T1"]["without_placebo"]["x"]["low"] > 0             # alone, it does predict the result
    assert res["A"]["T1"]["verdict"] not in ("PASS", "CALIBRATED")       # but so does the action nobody played
    assert res["A"]["T2"]["passes"] == {"choice": False, "pick": False}


def test_a_judge_right_in_one_direction_passes_that_direction_only():
    res = S.analyse(*_games("pick_only", n=800), boot=300)
    assert res["A"]["T2"]["passes"] == {"choice": False, "pick": True}


def test_a_game_without_a_real_result_or_with_an_unjudged_decision_does_not_enter():
    lines, luck, roles = _games("valid", n=40)
    lines[0]["ended_by"] = "forfeit"
    lines[1]["decisions"][3] = {"usable": False}
    lines[2]["ok"] = False
    res = S.analyse(lines, luck, roles, boot=50)
    assert res["planned"] == 40 and res["entered"] == 37
    assert sum(res["left_out"].values()) == 3


def test_the_stronger_player_by_deal():
    lines, luck, roles = _games("valid", n=200)
    for ln in lines:                                          # the weak player's departures cost 2 points more each
        if roles[ln["path"]]["p1"] == "weak":
            for d in ln["decisions"]:
                d["a_delta"] -= 0.02
    res = S.analyse(lines, luck, roles, boot=300)
    assert res["T3"]["verdict"] == "PASS" and res["T3"]["deals"] == 100
    assert abs(res["T3"]["total"]["mean"] - 0.4) < 0.1


def test_clear_needs_the_floor_and_twice_the_error():
    assert S.clear(0.06, 0.01) and S.clear(-0.06, 0.01)
    assert not S.clear(0.04, 0.001) and not S.clear(0.06, 0.04) and not S.clear(0.06, float("nan"))
    assert not S.clear(0.06, None)


def test_too_many_seat_games_left_out_and_nothing_passes():
    lines, luck, roles = _games("valid", n=400)
    for ln in lines[:120]:
        ln["ended_by"] = "forfeit"
    res = S.analyse(lines, luck, roles, boot=100)
    assert res["downgraded"] and res["A"]["T1"]["verdict"] == "INCONCLUSIVE"
    assert res["A"]["T2"]["passes"] == {"choice": False, "pick": False}


def test_calibrated_needs_one_inside_the_interval():
    def s(low, slope, high):
        return {"x": {"low": low, "slope": slope, "high": high}, "x-z": {"low": 0.1}}

    assert S.t1(s(0.6, 0.9, 1.2)) == "CALIBRATED"
    assert S.t1(s(0.1, 0.3, 0.5)) == "PASS" and S.t1(s(1.4, 1.8, 2.2)) == "PASS"
    assert S.t1(s(-0.1, 0.3, 0.7)) == "FAIL" and S.t1(s(-0.1, 0.6, 1.3)) == "INCONCLUSIVE"
