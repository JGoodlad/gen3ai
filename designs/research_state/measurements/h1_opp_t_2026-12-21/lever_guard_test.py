"""Pins ``lever_guard.py`` (PREREG §4.4, §5.3): a fork's record must show the pool opponents sampling at 0.5 and
the control's at 1.0, the flag's other consumers off on both sides, and the pin's own plan, server table and draw
in agreement; every start of the training process must have been handed the flag. The pin's code is a stand-in
here (the real probe needs a checkout of the pin and is run by ``guard_rehearsal.py``). No model, no archive.

    PYTHONPATH=<worktree>/src python -m pytest designs/research_state/measurements/h1_opp_t_2026-12-21/lever_guard_test.py -q
"""
from __future__ import annotations

import copy
import importlib.util
from pathlib import Path

import pytest

HERE = Path(__file__).resolve().parent
_spec = importlib.util.spec_from_file_location("h1_lever_guard", HERE / "lever_guard.py")
assert _spec is not None and _spec.loader is not None
LG = importlib.util.module_from_spec(_spec)
_spec.loader.exec_module(LG)

CMD = ("/r/src/main/launcher/__main__.py --restart-interval-hours 24 --pin-commit 9e97cad5 --model /m/p/final_model.zip "
       "--steps 480000170 --device cuda --trunk-precision fp32 --seed 7381 --run-name ")


def meta(temp, typed, **cli):
    c = {"self_play_temp": temp, "self_play": True, "eval_sentinel_greedy": True, "promotion_sprt": False,
         "fork_fraction": 0.0, "stable_opponents": None, "exploiter": None}
    c.update(cli)
    return {"cli_args": c, "original_command": CMD + ("rb_h1_oppt_s7381 --self-play-temp 0.5" if typed else "rb_x76"),
            "matchup_history": [{"hash": "fb823b7177", "spec": {"mix_kind": "self_play",
                                                              "eval_opponent_play": {"kind": "greedy"}}}]}


def probe(cli):
    """What the pin's code returns for a healthy record: every figure follows the recorded temperature."""
    t = float(cli["self_play_temp"])
    return {"pool_slots": 24, "pool_route_temps": [t], "pool_routes_stochastic": True, "other_policy_routes": [],
            "server_temps": {"pool": t}, "server_force_greedy": False, "server_sampling": "keyed",
            "draw": {"freq": [0.8, 0.14, 0.02, 0.01], "illegal_drawn": 0, "max_abs_vs_sharpened": 0.0,
                     "max_abs_vs_policy": 0.0 if t == 1.0 else 0.2, "grid": 100000}}


def broken(**over):
    def f(cli):
        out = probe(cli)
        out.update(over)
        return out
    return f


def test_the_registered_pair_is_ok():
    assert LG.judge_record(meta(1.0, False), meta(0.5, True), probe) == []


def test_the_control_alone_is_ok_and_a_fork_record_is_not_a_control():
    assert LG.side_problems("the control", meta(1.0, False), 1.0, probe) == []
    assert LG.side_problems("the control", meta(0.5, True), 1.0, probe)


@pytest.mark.parametrize("fork", [meta(1.0, True), meta(0.5, False), meta(0.25, True), meta("0.5", True),
                                  meta(0.5, True, self_play=False)])
def test_a_fork_record_that_does_not_show_the_lever_is_a_fail(fork):
    assert LG.judge_record(meta(1.0, False), fork, probe)


def test_a_flag_typed_twice_or_at_another_value_is_a_fail():
    twice = meta(0.5, True)
    twice["original_command"] += " --self-play-temp 0.5"
    other = meta(0.5, True)
    other["original_command"] = other["original_command"].replace("--self-play-temp 0.5", "--self-play-temp=0.7")
    assert LG.judge_record(meta(1.0, False), twice, probe)
    assert LG.judge_record(meta(1.0, False), other, probe)
    assert LG.flag_values("x --self-play-temp=0.5 y --self-play-temp 0.25") == ["0.25", "0.5"]


def test_a_control_that_typed_the_flag_is_a_fail():
    ctl = meta(1.0, False)
    ctl["original_command"] += " --self-play-temp 1.0"
    assert LG.judge_record(ctl, meta(0.5, True), probe)


@pytest.mark.parametrize("key,value", [("eval_sentinel_greedy", False), ("promotion_sprt", True),
                                       ("fork_fraction", 0.1), ("stable_opponents", "x"), ("exploiter", "y"),
                                       ("fork_fraction", 0)])
def test_another_consumer_of_the_flag_switched_on_is_a_fail_on_either_side(key, value):
    assert LG.judge_record(meta(1.0, False, **{key: value}), meta(0.5, True), probe)
    assert LG.judge_record(meta(1.0, False), meta(0.5, True, **{key: value}), probe)
    both = LG.judge_record(meta(1.0, False, **{key: value}), meta(0.5, True, **{key: value}), probe)
    assert both                                           # equal across the sides is not enough


def test_a_missing_consumer_key_is_a_fail():
    fork = meta(0.5, True)
    del fork["cli_args"]["promotion_sprt"]
    assert LG.judge_record(meta(1.0, False), fork, probe)


def test_the_matchup_record_must_be_self_play_with_greedy_eval():
    for spec in ({"mix_kind": "bots", "eval_opponent_play": {"kind": "greedy"}},
                 {"mix_kind": "self_play", "eval_opponent_play": {"kind": "stochastic", "temperature": 0.5}}):
        fork = meta(0.5, True)
        fork["matchup_history"].append({"hash": "x", "spec": spec})
        assert LG.judge_record(meta(1.0, False), fork, probe)
    fork = meta(0.5, True)
    fork["matchup_history"] = []
    assert LG.judge_record(meta(1.0, False), fork, probe)


@pytest.mark.parametrize("over", [
    {"pool_slots": 0}, {"pool_route_temps": [1.0]}, {"pool_route_temps": [0.5, 1.0]},
    {"pool_routes_stochastic": False}, {"other_policy_routes": ["stable:x"]}, {"server_temps": {"pool": 1.0}},
    {"server_temps": {"pool": 0.5, "exploiter": 1.0}}, {"server_force_greedy": True},
    {"server_sampling": "generator"},
    {"draw": {"illegal_drawn": 0, "max_abs_vs_sharpened": 0.01, "max_abs_vs_policy": 0.2}},
    {"draw": {"illegal_drawn": 3, "max_abs_vs_sharpened": 0.0, "max_abs_vs_policy": 0.2}},
    {"draw": {"illegal_drawn": 0, "max_abs_vs_sharpened": 0.0, "max_abs_vs_policy": 0.01}}, {"draw": None}])
def test_a_pin_whose_code_does_not_sample_at_the_recorded_temperature_is_a_fail(over):
    assert LG.side_problems("the fork", meta(0.5, True), 0.5, broken(**over))


def test_a_probe_that_cannot_run_is_a_fail_never_a_pass():
    def boom(cli):
        raise RuntimeError("no checkout")
    probs = LG.judge_record(meta(1.0, False), meta(0.5, True), boom)
    assert len(probs) == 2 and all("could not be asked" in p for p in probs)


LOG = ("[00:40:01] ♻️  recipe: 40 untyped knob(s) restored from the record and passed TYPED: n_envs=256  self_play=True\n"
       "[00:40:02] ✅ Child PID 4242 started\n")
ARGV = "2026-12-21 00:40:17 child 4242: python trainer --model /m/p/final_model.zip --seed 7381 --self-play-temp 0.5\n"


def test_starts_ok_and_its_failures():
    assert LG.judge_starts(LOG, ARGV)[0] == []
    assert LG.judge_starts("", "")[0]                                                  # no start at all
    assert LG.judge_starts(LOG, "")[0]                                                 # a start with no record line
    assert LG.judge_starts(LOG, ARGV.replace(" --self-play-temp 0.5", ""))[0]          # the child was not handed it
    assert LG.judge_starts(LOG, ARGV.replace("0.5", "1.0"))[0]
    assert LG.judge_starts(LOG.replace("self_play=True", "self_play=True  self_play_temp=1.0"), ARGV)[0]
    two = LOG + LOG.replace("4242", "4343")                                            # a crash restart
    assert LG.judge_starts(two, ARGV)[0]
    assert LG.judge_starts(two, ARGV + ARGV.replace("4242", "4343"))[0] == []
    assert LG.judge_starts(LOG.splitlines()[1] + "\n", ARGV)[0]                        # a start with no recipe line


def test_an_uncaptured_start_is_printed_not_failed():
    probs, lines = LG.judge_starts(LOG, "2026-12-21 00:40:17 child 4242: UNCAPTURED the child was gone\n")
    assert probs == [] and any("UNCAPTURED" in ln for ln in lines)


def test_the_stand_in_is_not_mutated_by_the_guard():
    ctl, fork = meta(1.0, False), meta(0.5, True)
    before = copy.deepcopy((ctl, fork))
    LG.judge_record(ctl, fork, probe)
    assert (ctl, fork) == before
