"""Pins ``config_diff.py``'s ``metadata`` rule (PREREG §4.3): an H1 fork's recorded config may differ from the
control's only in ``run_name``, ``run_dir`` and ``self_play_temp`` (1.0 -> 0.5); ``_explicit_flags`` holds the flag
on both sides; both recorded matchup hashes are the pin's own. No model, no engine, no run dir, no archive.

    PYTHONPATH=<worktree>/src python -m pytest designs/research_state/measurements/h1_opp_t_2026-12-21/h1_config_diff_test.py -q
"""
from __future__ import annotations

import copy
import hashlib
import importlib.util
import json
import subprocess
from pathlib import Path

import pytest

HERE = Path(__file__).resolve().parent
_spec = importlib.util.spec_from_file_location("h1_config_diff", HERE / "config_diff.py")
assert _spec is not None and _spec.loader is not None
CD = importlib.util.module_from_spec(_spec)
_spec.loader.exec_module(CD)

#: the resolved matchup as X76's round-1 records hold it (hash fb823b7177 in those records)
CTL_SPEC = {
    "trainee_teams": {"kind": "default_biased", "pin_file": None, "bias_prob": 0.1, "pin_sha": None},
    "opponent_teams": {"kind": "pool", "pin_file": None, "bias_prob": 0.0, "pin_sha": None},
    "mix_kind": "self_play", "bot_weights": None, "exploiter_target": None, "exploiter_keep_bots": False,
    "exploiter_bot_fraction": 0.5, "opponent_play": {"kind": "stochastic", "temperature": 1.0},
    "eval_trainee_teams": {"kind": "default_biased", "pin_file": None, "bias_prob": 0.1, "pin_sha": None},
    "eval_opponent_play": {"kind": "greedy", "temperature": 1.0}}
CTL_HASH = "fb823b7177"


def formula(spec):
    """The pin's formula written out (``MatchupSpec.spec_hash``): what a stand-in hash function must agree with."""
    return hashlib.sha1(json.dumps(spec, sort_keys=True).encode()).hexdigest()[:10]


def records(**fork_cli):
    """(the control's metadata, the fork's metadata) as the trainer records them, the fork's overridable."""
    flags = {"seed", "steps", "self_play_temp"}
    base = {"seed": 7381, "steps": 480000170, "model": "/m/rb_x74_swapdose_s7371/final_model.zip", "ent_coef": 0.0,
            "self_play": True, "_explicit_flags": f"frozenset({flags!r})", "_matchup_spec": copy.deepcopy(CTL_SPEC),
            "_matchup_spec_hash": CTL_HASH}
    a = dict(copy.deepcopy(base), run_name="rb_x76_swapdose_s7381", run_dir="/m/rb_x76_swapdose_s7381",
             self_play_temp=1.0, _disk_guard={"status": "pass", "free_bytes": 1})
    b = dict(copy.deepcopy(base), run_name="rb_h1_oppt_s7381", run_dir="/m/rb_h1_oppt_s7381", self_play_temp=0.5,
             _disk_guard={"status": "pass", "free_bytes": 2})
    b.update(fork_cli)
    return {"git_hash": CD.PIN, "cli_args": a}, {"git_hash": CD.PIN, "cli_args": b}


def test_the_stand_in_formula_is_the_recorded_hash():
    assert formula(CTL_SPEC) == CTL_HASH


def test_the_registered_difference_is_ok(capsys):
    assert CD.judge_metadata(*records(), hash_fn=formula) == 0
    assert "CONFIG-DIFF OK: 12 keys compared" in capsys.readouterr().out


def test_no_lever_is_a_fail():
    a, _ = records()
    assert CD.judge_metadata(a, copy.deepcopy(a), hash_fn=formula) == 1


@pytest.mark.parametrize("temp", [1.0, 0.25, 0.7, "0.5", None])
def test_a_temperature_other_than_the_registered_one_is_a_fail(temp):
    assert CD.judge_metadata(*records(self_play_temp=temp), hash_fn=formula) == 1


def test_a_reversed_lever_is_a_fail():
    a, b = records()
    a["cli_args"]["self_play_temp"], b["cli_args"]["self_play_temp"] = 0.5, 1.0
    assert CD.judge_metadata(a, b, hash_fn=formula) == 1


@pytest.mark.parametrize("key,value", [("ent_coef", 0.01), ("seed", 7382), ("model", "/m/other.zip"),
                                       ("self_play", False), ("team_mix", "x62_recomb_v1@ALL:0.5")])
def test_any_other_differing_key_is_a_fail(key, value):
    assert CD.judge_metadata(*records(**{key: value}), hash_fn=formula) == 1


def test_the_disk_guard_is_compared_by_status_only():
    assert CD.judge_metadata(*records(_disk_guard={"status": "pass", "free_bytes": 99}), hash_fn=formula) == 0
    assert CD.judge_metadata(*records(_disk_guard={"status": "refused", "free_bytes": 2}), hash_fn=formula) == 1


def test_explicit_flags_are_compared_as_sets_and_must_hold_the_flag():
    reordered = "frozenset({'self_play_temp', 'steps', 'seed'})"
    assert CD.judge_metadata(*records(_explicit_flags=reordered), hash_fn=formula) == 0
    assert CD.judge_metadata(*records(_explicit_flags="frozenset({'seed', 'steps'})"), hash_fn=formula) == 1
    a, b = records()
    for m in (a, b):                                    # equal sets, but neither child was handed the flag
        m["cli_args"]["_explicit_flags"] = "frozenset({'seed', 'steps'})"
    assert CD.judge_metadata(a, b, hash_fn=formula) == 1


def test_a_moved_matchup_spec_is_a_fail_even_with_its_own_hash():
    spec = copy.deepcopy(CTL_SPEC)
    spec["opponent_play"]["temperature"] = 0.5          # at the pin the lever does NOT reach the matchup record
    assert CD.judge_metadata(*records(_matchup_spec=spec, _matchup_spec_hash=formula(spec)), hash_fn=formula) == 1


def test_a_recorded_hash_that_is_not_the_pins_is_a_fail():
    a, b = records()
    for m in (a, b):                                    # equal on both sides, so only the re-derivation catches it
        m["cli_args"]["_matchup_spec_hash"] = "0000000000"
    assert CD.judge_metadata(a, b, hash_fn=formula) == 1


@pytest.mark.parametrize("side", [0, 1])
def test_a_pin_other_than_the_swaps_is_a_fail(side):
    recs = records()
    recs[side]["git_hash"] = "3b5f47b7976f497ecd55688acf415cae66570c78"
    assert CD.judge_metadata(*recs, hash_fn=formula) == 1


def test_the_pins_own_code_gives_the_recorded_hash():
    """The real ``pin_spec_hash`` (``git show`` of the pin's blob): skipped where the pin is not in the clone."""
    has = subprocess.run(["git", "-C", str(HERE), "cat-file", "-e", f"{CD.PIN}:{CD.PIN_SPEC_BLOB}"],
                         capture_output=True).returncode == 0
    if not has:
        pytest.skip("the pin's blob is not in this clone")
    assert CD.pin_spec_hash(CTL_SPEC) == CTL_HASH
    assert CD.judge_metadata(*records()) == 0
