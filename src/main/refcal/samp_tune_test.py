"""SAMPLE-TUNE's two registrations of the cross: the side read pin (``15136b61`` + the smogon32 panel), the fifth panel leg,
the parents on that leg alone, and that no other registration's pin, legs or names moved."""
from types import SimpleNamespace

import pytest

from main.refcal import cross as C
from main.refcal import spec as SP
from main.refcal.cross_test import play, plan_in, regime_of
from main.refcal.spec_test import h1_doc, make_world
from main.x73 import cross as X73

SIDE = "19a9090497adcf76fa3e9cb00687eeacfe24333e"
CTL, SAMP, PAR = (tuple(f"{f}_s{s}" for s in (7381, 7382, 7383)) for f in ("ctl", "samp", "par"))
FIVE = ["forum72", "heldout72_hpfix", "p72", "pool", "smogon32"]


def doc(name="samp_tune"):
    d = dict(h1_doc(CTL + SAMP + PAR), schema=f"{name}_files_v1", play_pin=SIDE)
    for e in d["calibrated"]:
        e["legs"] = ["smogon32"] if e["family"] == "par" or name == "samp_tune_s2" else list(FIVE)
    return d


@pytest.fixture()
def tune(tmp_path, monkeypatch):
    return make_world(tmp_path, monkeypatch, registration="samp_tune", doc=doc())


def test_the_shape_the_pin_and_the_rows_of_each_leg(tune):
    a, b = SP.registration("samp_tune"), SP.registration("samp_tune_s2")
    assert (a.play_pin, b.play_pin) == (SIDE, SIDE) and SP.registration("cool").play_pin == SP.PLAY_PIN != SIDE
    assert (list(a.legs), b.legs) == (FIVE, ("smogon32",)) and [a.rows_on(x) for x in FIVE] == [6, 6, 6, 6, 9]
    assert (a.schedule_seed, b.schedule_seed) == (10, 11)
    _, s = C.plan("smogon32", registration="samp_tune")
    _, u = C.plan("p72", registration="samp_tune")
    assert s["row_ids"] == [*CTL, *SAMP, *PAR] and u["row_ids"] == [*CTL, *SAMP]
    assert (s["panel"], s["play_pin"], s["schedule_seed"]) == ("smogon32", SIDE, 10)
    argv = C.play_argv("PY", tune.tmp, s, "cuda", tune.tmp)
    assert argv[-2:] == ["--panel", "smogon32"] and argv[argv.index("--seed") + 1] == "10"
    assert "over the smogon32 legs and the three U legs" in SP.family_rule("smogon32", "samp_tune")


def test_no_other_registration_may_play_the_smogon32_leg():
    for name in SP.REGISTRATIONS:
        if not name.startswith("samp_tune"):
            with pytest.raises(SP.SpecError, match="smogon32"):
                SP.leg_names("smogon32", False, name)


def test_a_manifest_at_the_common_play_pin_is_refused(tmp_path, monkeypatch):
    make_world(tmp_path, monkeypatch, registration="samp_tune", doc=dict(doc(), play_pin=SP.PLAY_PIN))
    with pytest.raises(SP.SpecError, match="play_pin"):
        C.plan("smogon32", registration="samp_tune")


@pytest.mark.parametrize("commit, code", [(SIDE, None), (SP.PLAY_PIN, C.EXIT_ROWS)])
def test_the_rows_are_read_at_the_side_pin_and_no_other(tune, commit, code):
    p = plan_in(tune, "smogon32", registration="samp_tune")
    play(p.ledger, p.shas, edit=lambda n, row: row.update(commit=commit))
    if code is None:
        rec = C.read(p.work, p.ledger)
        assert rec["read"] is True and rec["play_pin"] == SIDE and len(rec["matrix_pp"]) == 9 and rec["schedule_seed"] == 10
    else:
        with pytest.raises(C.CrossRefused) as e:
            C.read(p.work, p.ledger)
        assert e.value.code == code and "not the play pin 19a90904" in str(e.value)


def test_the_checkout_must_stand_at_the_registrations_own_pin(tmp_path):
    def git(head):
        return lambda argv, **kw: SimpleNamespace(returncode=0, stdout=head if "rev-parse" in argv else "")

    assert X73._pin_problems(tmp_path, git(SIDE), SIDE) == [] == X73._pin_problems(tmp_path, git(SP.PLAY_PIN))
    assert "not the play pin" in X73._pin_problems(tmp_path, git(SP.PLAY_PIN), SIDE)[0]
    assert "not the play pin" in X73._pin_problems(tmp_path, git(SIDE))[0]


def test_a_leg_played_on_another_panel_is_never_read_as_smogon32(tune):
    p = plan_in(tune, "smogon32", registration="samp_tune")
    play(p.ledger, p.shas, panel="forum72", edit=lambda n, row: row.update(commit=SIDE))
    rec = C.read(p.work, p.ledger)
    assert rec["read"] is False and any("registered panel smogon32" in x for x in rec["inconclusive"])
    assert regime_of("smogon32")["team_set"] != regime_of("forum72")["team_set"]
