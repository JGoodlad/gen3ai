"""Pins AVG's frozen rule: its self-check, its wider interval against H1's own rule file, and what it refuses."""
import copy
import importlib.util
import json
from pathlib import Path

import pytest

from main.refcal import spec as SP

HERE = Path(__file__).resolve().parent


def _load(path, name):
    spec = importlib.util.spec_from_file_location(name, path)
    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)
    return mod


R = _load(HERE / "avg_rule.py", "avg_rule_under_test")
H1 = _load(HERE.parent / "h1_opp_t_2026-12-21" / "h1_rule.py", "h1_rule_for_avg")


def reports(tmp, avg=(100, 0, 260, 0, 140), change=lambda leg, r: None):
    doc = json.loads((HERE / "files.json").read_text())
    out = []
    for leg in R.U:
        r = {"schema": R.REPORT_SCHEMA, "leg": leg, "panel": leg, "read": True, "rehearsal": False, "pairs": 500,
             "play_pin": R.PLAY_PIN, "row_ids": list(R.ROWS), "row_sha256": [e["sha256"] for e in doc["calibrated"]],
             "col_ids": [e["id"] for e in doc["references"]], "col_sha256": [e["sha256"] for e in doc["references"]],
             "inconclusive": [], "regime_ids": [leg], "played_on": [{"device": "cpu", "backend": "eager", "rows": 42}],
             "pair_counts": [[[100, 0, 300, 0, 100]] * 7] * 3 + [[list(avg)] * 7] * 3}
        r = copy.deepcopy(r)
        change(leg, r)
        p = tmp / f"{leg}.json"
        p.write_text(json.dumps(r))
        out.append(str(p))
    return out


def test_selfcheck_and_the_registrys_names():
    assert R.selfcheck() == 0
    reg = SP.registration("avg3")
    assert (R.REPORT_SCHEMA, R.PAIRS, R.PLAY_PIN, R.U) == (reg.report_schema, SP.PAIRS, SP.PLAY_PIN, reg.legs)
    assert tuple(e["id"] for e in SP.manifest("avg3")["calibrated"]) == R.ROWS


def test_decide_by_hand_and_the_wider_interval_is_h1s(tmp_path):
    rec = R.decide(reports(tmp_path))
    assert rec["D_pp"] == pytest.approx(4.0) and (rec["class"], rec["cool"]) == ("AHEAD", "COOL-LICENSED")
    for d in ([0.6, 0.6, 0.6], [1.0, 0.2, 0.1], [4.0, 0.0, -1.0]):
        vg = {r: 0.0992 for r in R.ROWS}
        mine = R.stat({**{f"fin_s{s}": 50.0 for s in R.SEEDS}, **{f"avg_s{s}": 50 + x for s, x in zip(R.SEEDS, d)}}, vg)
        h1 = H1.gate_stat({**{f"ctl_s{s}": 50.0 for s in H1.SEEDS}, **{f"opt_s{s}": 50 + x for s, x in zip(H1.SEEDS, d)}},
                          {r: 0.0992 for r in H1.ROWS})
        w = mine["reported"]["h1_rule_interval"]
        assert (w["lo_pp"], w["hi_pp"], w["class_word"]) == (h1["lo_pp"], h1["hi_pp"], h1["class"])


@pytest.mark.parametrize("change", [
    lambda leg, r: r.update(read=False), lambda leg, r: r.update(rehearsal=True),
    lambda leg, r: r.update(regime_ids=["one"]), lambda leg, r: r["pair_counts"][0][0].__setitem__(0, 99),
    lambda leg, r: r.update(play_pin="x"), lambda leg, r: r["row_sha256"].reverse(),
    lambda leg, r: r.update(played_on=[{"device": "cuda" if leg == "p72" else "cpu", "backend": "eager"}])])
def test_a_leg_that_is_not_the_registered_one_is_no_reading(tmp_path, change):
    rec = R.decide(reports(tmp_path, change=change))
    assert (rec["class"], rec["cool"]) == ("INCONCLUSIVE", "NO-READING") and "D_pp" not in rec
