"""Pins Amendment T2's rule in ``config_diff.py``'s ``metadata`` mode (PREREG §14): the fork's recorded config may
differ from the control's only in ``run_name``, ``run_dir``, the lever's two flags, the typed-flag set by those two
names, and the lever's RESOLVED form, exactly: ``_matchup_spec`` at the two ``mix`` paths with the registered block,
and ``_matchup_spec_hash`` as the pin's own code hashes that spec. No model, no engine, no run dir.

    PYTHONPATH=<worktree>/src python -m pytest designs/research_state/measurements/g3_sixes_2026-12-20/config_diff_test.py -q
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
_spec = importlib.util.spec_from_file_location("g3_config_diff", HERE / "config_diff.py")
assert _spec is not None and _spec.loader is not None
CD = importlib.util.module_from_spec(_spec)
_spec.loader.exec_module(CD)

#: the control's resolved matchup as X76's round-1 records hold it (hash fb823b7177 in those records)
CTL_SPEC = {
    "trainee_teams": {"kind": "default_biased", "pin_file": None, "bias_prob": 0.1, "pin_sha": None},
    "opponent_teams": {"kind": "pool", "pin_file": None, "bias_prob": 0.0, "pin_sha": None},
    "mix_kind": "self_play", "bot_weights": None, "exploiter_target": None, "exploiter_keep_bots": False,
    "exploiter_bot_fraction": 0.5, "opponent_play": {"kind": "stochastic", "temperature": 1.0},
    "eval_trainee_teams": {"kind": "default_biased", "pin_file": None, "bias_prob": 0.1, "pin_sha": None},
    "eval_opponent_play": {"kind": "greedy", "temperature": 1.0}}
CTL_HASH, G3_HASH = "fb823b7177", "f7942f2136"       # the two hashes on record (X76 round 1; G3 fork 1's banner)


def formula(spec):
    """The pin's formula written out (``MatchupSpec.spec_hash``): what a stand-in hash function must agree with."""
    return hashlib.sha1(json.dumps(spec, sort_keys=True).encode()).hexdigest()[:10]


def g3_spec():
    s = copy.deepcopy(CTL_SPEC)
    s["trainee_teams"]["mix"] = dict(CD.MIX_BLOCK)
    s["opponent_teams"]["mix"] = dict(CD.MIX_BLOCK)
    return s


def records(spec=None, spec_hash=None, **cli):
    """(the control's metadata, the fork's metadata) as the trainer records them, the fork's overridable."""
    flags = ["seed", "steps"]
    base = {"seed": 7381, "steps": 480000170, "model": "/m/rb_x74_swapdose_s7371/final_model.zip", "ent_coef": 0.0,
            "team_mix": None, "team_mix_sides": None, "_disk_guard": {"status": "pass", "free_bytes": 1}}
    a = dict(base, run_name="rb_x76_swapdose_s7381", run_dir="/m/rb_x76_swapdose_s7381",
             _explicit_flags=f"frozenset({set(flags)!r})", _matchup_spec=copy.deepcopy(CTL_SPEC),
             _matchup_spec_hash=CTL_HASH)
    spec = g3_spec() if spec is None else spec
    b = dict(base, run_name="rb_g3_sixes_s7381", run_dir="/m/rb_g3_sixes_s7381", team_mix="x62_recomb_v1@ALL:0.5",
             team_mix_sides="both", _explicit_flags=f"frozenset({set(flags + ['team_mix', 'team_mix_sides'])!r})",
             _disk_guard={"status": "pass", "free_bytes": 2}, _matchup_spec=spec,
             _matchup_spec_hash=formula(spec) if spec_hash is None else spec_hash)
    b.update(cli)
    return ({"git_hash": CD.CONTROL_PIN, "cli_args": a}, {"git_hash": CD.G3_PIN, "cli_args": b})


def run(capsys, *args, **kw):
    rc = CD.judge_metadata(*records(*args, **kw), hash_fn=formula)
    return rc, capsys.readouterr().out


def test_the_registered_record_passes_and_the_formula_gives_the_hashes_on_record(capsys):
    assert formula(CTL_SPEC) == CTL_HASH and formula(g3_spec()) == G3_HASH
    rc, out = run(capsys)
    assert rc == 0 and "CONFIG-DIFF OK" in out
    assert "_matchup_spec/opponent_teams/mix" in out and "_matchup_spec/trainee_teams/mix" in out


def test_a_third_differing_path_of_the_matchup_spec_is_a_fail(capsys):
    for path, edit in (("/mix_kind", lambda s: s.__setitem__("mix_kind", "bots")),
                       ("/trainee_teams/bias_prob", lambda s: s["trainee_teams"].__setitem__("bias_prob", 0.2)),
                       ("/eval_trainee_teams/mix", lambda s: s["eval_trainee_teams"].__setitem__("mix", dict(CD.MIX_BLOCK))),
                       ("/opponent_play/temperature", lambda s: s["opponent_play"].__setitem__("temperature", 0.5))):
        spec = g3_spec()
        edit(spec)
        rc, out = run(capsys, spec)                   # its hash is the formula's own, so ONLY the path can fail it
        assert rc == 1 and "CONFIG-DIFF FAIL" in out and path in out, path


def test_a_mix_block_that_is_not_the_registered_one_or_sits_on_one_side_only_is_a_fail(capsys):
    for key, value in (("share", 0.8), ("tier", "K3"), ("n", 3000), ("data_sha256", "0" * 64), ("corpus", "w_forum_v1")):
        spec = g3_spec()
        spec["trainee_teams"]["mix"][key] = value
        rc, out = run(capsys, spec)
        assert rc == 1 and "not the registered block" in out, key
    spec = g3_spec()
    spec["opponent_teams"]["mix"]["extra"] = 1          # key for key: one key more is not the block
    assert run(capsys, spec)[0] == 1
    spec = g3_spec()
    del spec["opponent_teams"]["mix"]                   # the trainee side alone
    rc, out = run(capsys, spec)
    assert rc == 1 and "not exactly at" in out


def test_a_mix_block_in_the_controls_record_is_a_fail(capsys):
    ma, mb = records()
    ma["cli_args"]["_matchup_spec"]["trainee_teams"]["mix"] = dict(CD.MIX_BLOCK, share=0.3)
    ma["cli_args"]["_matchup_spec_hash"] = formula(ma["cli_args"]["_matchup_spec"])
    assert CD.judge_metadata(ma, mb, hash_fn=formula) == 1
    assert "is present in the control's record" in capsys.readouterr().out


def test_a_recorded_hash_that_is_not_the_recomputed_one_is_a_fail(capsys):
    rc, out = run(capsys, None, "0123456789")
    assert rc == 1 and "the pin's own code hashes the recorded spec to" in out
    rc, out = run(capsys, None, CTL_HASH)               # the control's hash on the fork's spec
    assert rc == 1 and "the pin's own code hashes the recorded spec to" in out and "equals the control's" in out
    ma, mb = records()
    ma["cli_args"]["_matchup_spec_hash"] = "0123456789"   # the control's own record is checked the same way
    assert CD.judge_metadata(ma, mb, hash_fn=formula) == 1


def test_a_recorded_hash_is_never_trusted_a_hash_function_that_disagrees_fails_it(capsys):
    ma, mb = records()
    assert CD.judge_metadata(ma, mb, hash_fn=lambda spec: "ffffffffff") == 1
    assert "CONFIG-DIFF FAIL" in capsys.readouterr().out


def test_any_other_differing_key_or_a_missing_lever_is_still_a_fail(capsys):
    for kw in ({"seed": 7382}, {"ent_coef": 0.05}, {"model": "/m/other.zip"}, {"team_mix": "x62_recomb_v1@ALL:0.8"},
               {"team_mix_sides": "trainee"}):
        rc, out = run(capsys, **kw)
        assert rc == 1 and "CONFIG-DIFF FAIL" in out, kw
    ma, mb = records()
    mb["git_hash"] = CD.CONTROL_PIN
    assert CD.judge_metadata(ma, mb, hash_fn=formula) == 1
    capsys.readouterr()
    ma, mb = records(spec=copy.deepcopy(CTL_SPEC))      # the lever typed but not resolved into the matchup
    assert CD.judge_metadata(ma, mb, hash_fn=formula) == 1


def test_the_pins_own_spec_hash_gives_the_hashes_on_record():
    """``pin_spec_hash`` executes the PIN'S blob. Skipped only where the pin commit is not in the object store (a
    clone without the off-main tag ``g3-sixes-pin-3b5f47b7``)."""
    have = subprocess.run(["git", "-C", str(HERE), "cat-file", "-e", f"{CD.G3_PIN}^{{commit}}"], capture_output=True)
    if have.returncode != 0:
        pytest.skip("the G3 pin commit is not in this repository's object store")
    assert CD.pin_spec_hash(CTL_SPEC) == CTL_HASH
    assert CD.pin_spec_hash(g3_spec()) == G3_HASH
    edited = g3_spec()
    edited["mix_kind"] = "bots"
    assert CD.pin_spec_hash(edited) == formula(edited) != G3_HASH
