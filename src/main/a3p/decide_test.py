"""The verdict's verb (``main.a3p.decide``): the two drivers' files handed to the rule, the labels and the declared
VOIDs, the refusals of two files that are not one read, the verdict written once. No game is played."""
from __future__ import annotations

import json

import pytest

from main.a3p import decide as D
from main.a3p import units as U
from main.a3p.rule_test import C0, CLOSE, FLAT, grid, units


@pytest.fixture(scope="module")
def R():
    return U.rule()


def test_decide_hands_the_two_drivers_files_to_the_rule_and_writes_the_verdict_once(R, tmp_path, capsys):
    e, g, out = tmp_path / "eprime.json", tmp_path / "gf.json", tmp_path / "verdict.json"
    e.write_text(json.dumps({"units": units(R, CLOSE, C0)}))
    g.write_text(json.dumps({"h_pp": grid(0.5), "inconclusive": []}))
    assert D.main([str(e), str(g), "--out", str(out), "--lr-moved", "3502"]) == 0
    v = json.loads(out.read_text())
    assert v["outcome"] == "ROBUSTNESS-GAIN" and v["labels"] == ["LR-MOVED (a3p s3502)"]
    assert (v["schema"], v["prereg"], v["rule"]) == ("a3p_verdict_v1", U.PREREG, U.RULE_FILE)
    assert v["inputs"] == {"eprime": str(e), "gf": str(g)} and v["gf_inconclusive"] == []
    assert json.loads(capsys.readouterr().out) == v
    # the class and its statistics are the rule's own decide on the same input, nothing added or changed
    ruled = R["decide"]({"units": units(R, CLOSE, C0), "gf_h_pp": grid(0.5), "lr_moved": ["3502"]})
    assert {k: v[k] for k in ruled} == json.loads(json.dumps(ruled))
    before = out.read_bytes()
    assert D.main([str(e), str(g), "--out", str(out)]) == 5 and out.read_bytes() == before
    assert "written ONCE" in capsys.readouterr().err
    # the seeds the E′ read lists as LR-MOVED carry the label without the flag, merged with the flag's
    e.write_text(json.dumps({"units": units(R, CLOSE, C0), "lr_moved": ["3503"]}))
    assert D.main([str(e), str(g), "--lr-moved", "3501"]) == 0
    assert json.loads(capsys.readouterr().out)["labels"] == ["LR-MOVED (a3p s3501)", "LR-MOVED (a3p s3503)"]
    assert D.main([str(e), str(g), "--lr-not-moved", "3503"]) == 0
    assert json.loads(capsys.readouterr().out)["labels"] == []
    e.write_text(json.dumps({"units": units(R, FLAT, C0)}))
    assert D.main([str(e), str(g)]) == 0 and json.loads(capsys.readouterr().out)["outcome"] == "NO-FALL"


def test_a_missing_rehearsal_or_inconclusive_g_f_and_a_declared_void_are_inconclusive(R, tmp_path, capsys):
    e, g = tmp_path / "eprime.json", tmp_path / "gf.json"
    e.write_text(json.dumps({"units": units(R, CLOSE, C0)}))
    assert D.main([str(e)]) == 6
    v = json.loads(capsys.readouterr().out)
    assert v["outcome"] == "INCONCLUSIVE" and v["inputs"]["gf"] is None and "is missing" in v["reasons"][0]
    g.write_text(json.dumps({"h_pp": [], "rehearsal_h_pp": grid(0.5), "inconclusive": []}))
    assert D.main([str(e), str(g)]) == 6
    g.write_text(json.dumps({"h_pp": [], "inconclusive": ["missing cell aaaa vs bbbb"]}))
    capsys.readouterr()
    assert D.main([str(e), str(g)]) == 6
    assert json.loads(capsys.readouterr().out)["gf_inconclusive"] == ["missing cell aaaa vs bbbb"]
    g.write_text(json.dumps({"h_pp": grid(0.5)}))
    assert D.main([str(e), str(g), "--void", "c0 s3502's responder: seed 7111", "--void", "a3p s3503: K9(b)"]) == 6
    v = json.loads(capsys.readouterr().out)
    assert v["reasons"] == ["an unrepaired VOID: c0 s3502's responder: seed 7111", "an unrepaired VOID: a3p s3503: K9(b)"]
    # a rehearsal's E′ file has no units: the rule answers INCONCLUSIVE, never a class
    e.write_text(json.dumps({"schema": "a3p_eprime_rehearsal_v1", "cells": {}}))
    assert D.main([str(e), str(g)]) == 6


def test_usage_errors_exit_two_and_write_nothing(R, tmp_path, capsys):
    e, g, out = tmp_path / "eprime.json", tmp_path / "gf.json", tmp_path / "verdict.json"
    e.write_text(json.dumps({"units": units(R, CLOSE, C0)}))
    g.write_text(json.dumps({"h_pp": grid(0.5)}))
    for bad in ([], [str(e), str(g), str(g)], [str(e), "--lr-moved", "3504"], [str(e), "--void"],
                [str(e), str(g), "--lr-moved", "3501", "--lr-not-moved", "3501"], [str(e), str(g), "--typo"],
                [str(tmp_path / "nowhere.json"), str(g)]):
        assert D.main([*bad, "--out", str(out)] if bad else bad) == 2, bad
        assert not out.exists()
    e.write_text("[1, 2]")
    assert D.main([str(e), str(g)]) == 2
    capsys.readouterr()


def test_decide_refuses_two_files_that_are_not_one_read_and_a_dose_nobody_ruled(R, tmp_path, capsys):
    e, g, out = tmp_path / "eprime.json", tmp_path / "gf.json", tmp_path / "verdict.json"
    plan = {"units": {f"{side}s{s}": {"target_sha256": f"{side}{s}"} for side in ("a3p", "c0") for s in R["SEEDS"]}}
    rows, cols = [f"a3p{s}" for s in R["SEEDS"]], [f"c0{s}" for s in range(3501, 3509)]
    g.write_text(json.dumps({"h_pp": grid(0.5), "row_sha256": rows, "col_sha256": cols}))
    # a fork whose record states no rate: the label is never dropped silently
    e.write_text(json.dumps({"units": units(R, CLOSE, C0), "plan": plan, "lr_moved": ["3501"], "lr_unknown": ["3502"]}))
    assert D.main([str(e), str(g), "--out", str(out)]) == 2 and not out.exists()
    assert "no lr_median on record for a3p s3502" in capsys.readouterr().err
    assert D.main([str(e), str(g), "--lr-not-moved", "3502"]) == 0
    assert json.loads(capsys.readouterr().out)["labels"] == ["LR-MOVED (a3p s3501)"]
    assert D.main([str(e), str(g), "--lr-moved", "3502", "--lr-not-moved", "3501"]) == 0
    assert json.loads(capsys.readouterr().out)["labels"] == ["LR-MOVED (a3p s3502)"]
    e.write_text(json.dumps({"units": units(R, CLOSE, C0), "lr_moved": ["3504"]}))
    assert D.main([str(e), str(g)]) == 2
    # a G-F read of other forks (one re-run between the two reads), or against other C0 targets
    e.write_text(json.dumps({"units": units(R, CLOSE, C0), "plan": plan}))
    assert D.main([str(e), str(g)]) == 0
    capsys.readouterr()
    for bad_rows, bad_cols, why in ((["a3p3501", "rerun", "a3p3503"], cols, "rows are not the three A3′ finals"),
                                    (rows[::-1], cols, "rows are not the three A3′ finals"),
                                    (rows, cols[1:] + cols[:1], "first three columns are not the E′ read's C0")):
        g.write_text(json.dumps({"h_pp": grid(0.5), "row_sha256": bad_rows, "col_sha256": bad_cols}))
        assert D.main([str(e), str(g), "--out", str(out)]) == 2 and not out.exists()
        assert why in capsys.readouterr().err
    assert D.input_problems({"units": {}}, {}, []) == []              # E′ alone: nothing to tie (INCONCLUSIVE anyway)
