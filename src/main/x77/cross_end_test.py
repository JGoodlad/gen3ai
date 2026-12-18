"""X77's REPORTED end crosses (``main.x77.cross --end x76 | swap | c0``, X72's code under X77's spec; PREREG §9).

``x76`` is the CUMULATIVE cross, a round's finals against X77's round 0 (X76's round-8 archive copies), 9 x 4,000:
at round 2 it IS the first look's cross (read, never replayed); at every archived even round from 4 to the read round
K, and at K itself when K is odd, it is its own cross under its own request. ``swap`` (the three banked swap finals,
found through ``spec.root()``: X77 -> X76 -> X74 -> X72; 9 x 4,000) and ``c0`` (the eight C0 finals; 24 x 1,000) are
played at the read round. The report is never a verdict, and carries the round of its ROWS as ``rows_round`` beside
the older ``read_round``. The refusals keep X72's, X74's, X76's and X77's end crosses apart. Synthetic finals and a
synthetic ledger; no game is played."""
from __future__ import annotations

import json
from pathlib import Path
from types import SimpleNamespace

import pytest

from agents.training import eval_ledger as L
from agents.training.eval_ledger import schema as S_
from agents.training.eval_ledger import testkit as K
from main.x72 import cross as X
from main.x72 import finals as F
from main.x72.cross_end_test import CE3D_CELLS, CE3D_H, CE3D_V
from main.x72.cross_test import BANKED
from main.x72.finals_test import c0_world  # noqa: F401  (a fixture; it builds on THIS module's ``world``)
from main.x74 import spec as S74
from main.x76 import spec as S76
from main.x77 import cross as CLI
from main.x77 import spec as S
from main.x77.finals_test import DIR, X76_R8_STEP, train_round, world, x74_world, x76_world  # noqa: F401  (fixtures)
from utils.paths import repo_path

NINE = {n: BANKED[n]["pairs"] for n in range(9)}


def sp():
    return S.x77_spec()


def x76():
    return S76.x76_spec()


def cumulative_rounds(read_round: int):
    """PREREG §9, restated: the rounds whose finals are crossed with X77's round 0 as crosses of their OWN (round 2's
    is the first look's): every archived even round from 4 to K, and K itself when K is odd; none when K < 4."""
    if read_round < 4:
        return []
    return sorted({*range(4, read_round + 1, 2), read_round})


def play(ledger: Path, shas, cells, *, skip=()) -> None:
    """Record the cross's rows under its family (one row a cell; cell ``n``'s pentanomial is ``cells[n]``)."""
    w = L.LedgerWriter(ledger, producer="h2h")
    w.register_family(shas["family"], decision_kind="ab_verdict", protocol=X.PROTOCOL, commit=X.PLAY_PIN,
                      rule=X.family_rule(shas, spec=sp()))
    req = w.open_request(shas["request"], kind="adhoc", purpose="ab", family=shas["family"])
    n = 0
    for r in shas["rows"]:
        for c in shas["cols"]:
            if n not in skip:
                row = K.make_row(w.next_row_id(), request=req, batch=0, pc=cells[n], p=r, o=c, purpose="ab",
                                 schedule_key=f"h2h:{r}:{c}", ts=S_.utc_now())
                row["commit"] = X.PLAY_PIN
                row["compute"].update(device="cuda", backend="graph")
                claim = w.claim(req["request_id"], batch=0, player=r, opponent=c,
                                regime_id=row["regime"]["regime_id"], expected_wall_s=10)
                w.append_row(row, claim)
            n += 1
    w.close()


class Runner:
    """``subprocess.run`` recorded: git answers the play pin, ``family-register`` registers in the test's ledger, the
    play records the planned cross's rows."""

    def __init__(self, ledger: Path, cells):
        self.ledger, self.cells, self.calls = ledger, cells, []

    def __call__(self, argv, **kw):
        self.calls.append((list(argv), kw))
        if argv[0] == "git":
            return SimpleNamespace(returncode=0, stdout=X.PLAY_PIN + "\n" if "rev-parse" in argv else "")
        if "family-register" in argv:
            w = L.LedgerWriter(self.ledger, producer="ledger_cli")
            w.register_family(argv[argv.index("--id") + 1], decision_kind="ab_verdict",
                              rule=argv[argv.index("--rule") + 1], protocol=argv[argv.index("--protocol") + 1],
                              commit=argv[argv.index("--commit") + 1])
            w.close()
            return SimpleNamespace(returncode=0)
        shas = json.loads((Path(argv[argv.index("--cells") + 1]).parent / "shas.json").read_text())
        play(self.ledger, shas, self.cells)
        return SimpleNamespace(returncode=0)


def _ended(c0, tmp_path, last: int):
    models, _root = c0
    for k in range(1, last + 1):
        train_round(models, k)
        F.archive(k, models_dir=models, spec=sp())
    return SimpleNamespace(models=models, ledger=tmp_path / "ledger", tmp=tmp_path,
                           kw=dict(ledger_root=tmp_path / "ledger", models_dir=models, py="PY", cpus="5-7", spec=sp()))


@pytest.fixture()
def ended(c0_world, tmp_path):  # noqa: F811
    """X77's rounds 1..8 archived over X76's archived round 8 (over X74's round 4, over X72's), the eight C0 finals
    registered: read round 8, the cap."""
    return _ended(c0_world, tmp_path, 8)


@pytest.fixture()
def ended5(c0_world, tmp_path):  # noqa: F811
    """The same with X77's rounds 1..5 only archived: an odd read round, rounds 6..8 never trained."""
    return _ended(c0_world, tmp_path, 5)


def planned(ended, end: str, k: int, **kw):
    work = ended.tmp / f"work_{end}_{k}"
    cells, shas = X.plan_end(end, k, models_dir=ended.models, spec=sp(), **kw)
    X.write_plan(work, cells, shas)
    return work, cells, shas


def x77_files(k: int):
    return [str(F.archive_root(spec=sp()) / f"r{k}" / f"rb_x77_swapdose_s{s}" / "final_model.zip") for s in S.SEEDS]


def x76_r8_files():
    return [str(F.archive_root(spec=x76()) / "r8" / f"rb_x76_swapdose_s{s}" / "final_model.zip") for s in S76.SEEDS]


# ----------------------------------------------------------------------------------- the restated registration
def test_the_three_end_crosses_are_x77s_kinds_and_x72s_x74s_and_x76s_are_unchanged():
    kinds = X.ends(sp())
    assert {k: v[:2] for k, v in kinds.items()} == {"x76": (4000, "x77_end_x76_h2h"),
                                                   "swap": (4000, "x77_end_swap_h2h"), "c0": (1000, "x77_end_c0_h2h")}
    assert [v[2] for v in kinds.values()] == ["X76's three round-8 finals", "the three banked swap finals",
                                              "the eight banked C0 finals"]
    assert sp().end_crosses and not sp().c0_beside
    # X72's two, X74's three and X76's three are unchanged, and the one that IS a round cross is each registration's
    # cross against its own round 0, at its FIRST look (round 1 for X72 and X74, round 2 for X76 and X77)
    assert X.ends() == X.ENDS and X.ends(F.x72_spec()) == X.ENDS and X.C0_PAIRS == X.ENDS["c0"][0]
    assert {k: v[1] for k, v in X.ends(S74.x74_spec()).items()} == {
        "x72": "x74_end_x72_h2h", "swap": "x74_end_swap_h2h", "c0": "x74_end_c0_h2h"}
    assert {k: v[1] for k, v in X.ends(x76()).items()} == {
        "x74": "x76_end_x74_h2h", "swap": "x76_end_swap_h2h", "c0": "x76_end_c0_h2h"}
    assert (X.round0_end(), X.round0_end(S74.x74_spec()), X.round0_end(x76()), X.round0_end(sp())) == (
        "swap", "x72", "x74", "x76")
    assert X.reuses("x76", 2, spec=sp()) and not any(X.reuses(e, k, spec=sp()) for e, k in (
        ("swap", 2), ("c0", 2), ("x76", 1), ("x76", 3), ("x76", 4), ("x76", 5), ("x76", 6), ("x76", 7), ("x76", 8),
        ("x74", 2), ("x72", 2), ("x77", 2), (None, 2)))
    assert X.reuses("x74", 2, spec=x76()) and not X.reuses("x76", 2, spec=x76())
    assert X.reuses("x72", 1, spec=S74.x74_spec()) and not X.reuses("x72", 2, spec=S74.x74_spec())
    assert X.reuses("swap", 1) and not X.reuses("swap", 2)
    rule = X.family_rule({"rehearsal": False, "end": "x76", "reuses": None}, spec=sp())
    # §15's wording item: the cumulative cross's family never says "the read finals" (its rows at rounds 4 and 6 are not)
    assert rule == (f"{S.PREREG} §9: REPORTED, decides nothing, no class: the CUMULATIVE cross, a round's finals x X76's "
                    f"three round-8 finals (the registration's round 0), 4,000 mirrored pairs a cell, played once a "
                    f"round after the STOP (every archived even round from 4 to the read round, and the read round "
                    f"itself when it is odd; one request a round); X70's rect_stat interval")
    assert "the read finals" not in rule and sp().cumulative_end and S.CUMULATIVE_END is True
    assert rule == X.family_rule({"rehearsal": False, "end": "x76", "reuses": None, "round": 4}, spec=sp())   # one text, every round
    # X76's, X74's and X72's end crosses keep the text they were registered with
    assert X.family_rule({"rehearsal": False, "end": "x74", "reuses": None}, spec=S76.x76_spec()) == (
        f"{S76.PREREG} §9: REPORTED, decides nothing, no class: the read finals x X74's three round-4 finals, 4,000 "
        f"mirrored pairs a cell, once after the STOP; X70's rect_stat interval")
    assert not S76.x76_spec().cumulative_end and not F.x72_spec().cumulative_end
    assert X.family_rule({"rehearsal": False, "end": "c0", "reuses": None}, spec=sp()) == (
        f"{S.PREREG} §9: REPORTED, decides nothing, no class: the read finals x the eight banked C0 finals, 1,000 "
        f"mirrored pairs a cell, once after the STOP; X70's rect_stat interval")
    assert X.family_rule({"rehearsal": False, "end": "x76", "reuses": "x77_round_2"}, spec=sp()) == X.family_rule_of(sp())
    assert X.END_RULE.format(what="W", pairs="P").startswith(f"{F.PREREG} §9: REPORTED")      # X72's text, as it was


def test_the_prereg_registers_these_crosses_and_these_rounds():
    text = " ".join((DIR / "PREREG.md").read_text().split())
    for want in ("**the cumulative crosses**: the finals of every archived even round from 4 to K, and of K itself "
                 "when K is odd, × X77's round 0 (X76's round-8 finals), 9 cells × 4,000 pairs each (`cross --end x76 "
                 "--round <r>`; round 2's is the first look's own cross and is not replayed)",
                 "the read finals × the three banked swap finals (300M), 9 cells × 4,000 pairs",
                 "the read finals × the eight C0 finals, 24 cells × 1,000 pairs",
                 "when the read round K is ≥ 4, X70's `rect_stat` interval, no class",
                 "At K = 8 that is three crosses"):
        assert want in text, want
    assert [cumulative_rounds(k) for k in range(1, 9)] == [[], [], [], [4], [4, 5], [4, 6], [4, 6, 7], [4, 6, 8]]
    assert len(cumulative_rounds(8)) == 3


# ------------------------------------------------------------------------------------- the cumulative crosses
def test_the_cumulative_crosses_of_read_round_eight_are_rounds_four_six_and_eight_against_x76s_round_eight(ended):
    """Each is its own cross: its own request under the ONE family ``x77_end_x76_h2h``, the same nine-cell shape,
    the same three columns (X76's round-8 archive copies at the registered sha256), never a round cross."""
    seen = []
    for k in cumulative_rounds(8):
        _work, cells, shas = planned(ended, "x76", k)
        assert cells == [[r, c] for r in x77_files(k) for c in x76_r8_files()] and len(cells) == 9
        assert (shas["cross"], shas["end"], shas["round"], shas["pairs"], shas["batch_pairs"], shas["family"],
                shas["request"], shas["rehearsal"], shas["reuses"], shas["beside"], shas["play_pin"]) == (
            f"x77_end_x76_r{k}", "x76", k, 4000, 500, "x77_end_x76_h2h", f"x77_end_x76_r{k}", False, None, None,
            X.PLAY_PIN)
        assert shas["cols"] == [S.PARENTS[s][1] for s in S.SEEDS] and shas["row_seeds"] == list(S.SEEDS)
        assert shas["col_runs"] == [f"rb_x76_swapdose_s{s}" for s in S76.SEEDS] and shas["col_seeds"] == list(S.SEEDS)
        assert shas["col_steps"] == [X76_R8_STEP[s] for s in S76.SEEDS] == [620_089_588, 620_061_733, 620_062_342]
        assert shas["rows"] == [f.sha256 for f in F.load_round(k, models_dir=ended.models, spec=sp())]
        assert shas["row_steps"] == [F.target(k, spec=sp()) + 14_000] * 3
        assert X._registered(shas, spec=sp()) == (4000, "x77_end_x76_h2h", f"x77_end_x76_r{k}")
        seen.append((shas["request"], tuple(shas["rows"]), tuple(shas["cols"])))
    assert [s[0] for s in seen] == ["x77_end_x76_r4", "x77_end_x76_r6", "x77_end_x76_r8"]
    assert len({s[1] for s in seen}) == 3 and len({s[2] for s in seen}) == 1
    # rounds 4, 6 and 8 each ALSO have a round cross (the look, against two rounds before): a different cross
    for k in (4, 6, 8):
        _cells, look = X.plan(k, models_dir=ended.models, spec=sp())
        assert (look["family"], look["request"]) == ("x77_round_h2h", f"x77_r{k}")
        assert look["cols"] == [f.sha256 for f in F.load_round(k - 2, models_dir=ended.models, spec=sp())]
        assert look["cols"] != [S.PARENTS[s][1] for s in S.SEEDS]


def test_at_round_two_the_x76_end_cross_is_round_twos_cross(ended):
    _work, cells, shas = planned(ended, "x76", 2)
    rcells, rshas = X.plan(2, models_dir=ended.models, spec=sp())
    assert cells == rcells and "end" not in rshas
    assert shas == dict(rshas, cross="x77_end_x76_r2", end="x76", reuses="x77_round_2", beside=None)
    assert (shas["family"], shas["request"], shas["pairs"]) == ("x77_round_h2h", "x77_r2", 4000)
    assert shas["cols"] == [S.PARENTS[s][1] for s in S.SEEDS]
    assert X._registered(shas, spec=sp()) == (4000, "x77_round_h2h", "x77_r2")
    with pytest.raises(F.FinalsError, match="the x76 end cross at read round 2 IS round 2's cross"):
        X.plan_end("x76", 2, models_dir=ended.models, spec=sp(), rehearsal_pairs=4)


def test_at_an_odd_round_the_x76_end_cross_is_its_own_cross_never_a_round_cross(ended):
    """No round cross exists after an odd round, so nothing is reused: round K's finals x X76's round-8 finals are
    planned (and would be played) under the end cross's own family and request (PREREG §9: K itself when K is odd)."""
    for k in (5, 7):
        _work, cells, shas = planned(ended, "x76", k)
        assert [c[0] for c in cells[::3]] == x77_files(k) and len(cells) == 9
        assert [c[1] for c in cells[:3]] == x76_r8_files()
        assert (shas["cross"], shas["round"], shas["family"], shas["request"], shas["reuses"], shas["pairs"]) == (
            f"x77_end_x76_r{k}", k, "x77_end_x76_h2h", f"x77_end_x76_r{k}", None, 4000)
        assert shas["cols"] == [S.PARENTS[s][1] for s in S.SEEDS]
        assert X._registered(shas, spec=sp()) == (4000, "x77_end_x76_h2h", f"x77_end_x76_r{k}")
        with pytest.raises(F.FinalsError, match=f"X77 plays no cross after round {k}"):
            X.plan(k, models_dir=ended.models, spec=sp())


def test_at_read_round_five_the_cumulative_crosses_are_rounds_four_and_five(ended5):
    assert cumulative_rounds(5) == [4, 5]
    got = [planned(ended5, "x76", k)[2] for k in cumulative_rounds(5)]
    assert [s["request"] for s in got] == ["x77_end_x76_r4", "x77_end_x76_r5"]
    assert got[0]["cols"] == got[1]["cols"] == [S.PARENTS[s][1] for s in S.SEEDS] and got[0]["rows"] != got[1]["rows"]
    for k in (6, 7, 8):                                              # rounds past the read round were never archived
        with pytest.raises(F.FinalsError, match=f"rb_x77_swapdose_s7391 r{k}: no finals.json"):
            X.plan_end("x76", k, models_dir=ended5.models, spec=sp())


# ----------------------------------------------------------------------------- swap and c0, at the read round
@pytest.mark.parametrize("k", [4, 5, 8])
def test_the_swap_end_cross_is_the_read_finals_against_the_banked_swap_finals(ended, k):
    """The columns are found through ``spec.root()`` (X77 -> X76 -> X74 -> X72): round 0 of the registration these
    lineages START in, in the run archive. X77 never met those files: no reuse at any round, odd K too."""
    assert sp().root().name == "X72" and sp().root().parents == F.SWAP
    _work, cells, shas = planned(ended, "swap", k)
    cols = [str(ended.models / F.SWAP[s][0] / "final_model.zip") for s in F.SEEDS]
    assert cells == [[r, c] for r in x77_files(k) for c in cols] and len(cells) == 9
    assert (shas["cross"], shas["pairs"], shas["family"], shas["request"], shas["reuses"], shas["beside"]) == (
        f"x77_end_swap_r{k}", 4000, "x77_end_swap_h2h", f"x77_end_swap_r{k}", None, None)
    assert shas["cols"] == [F.SWAP[s][1] for s in F.SEEDS] and shas["col_seeds"] == list(F.SEEDS)
    assert shas["col_runs"] == [f"rb_x35_ce3dswap_s{s}" for s in (7321, 7322, 7323)]
    assert shas["rows"] == [f.sha256 for f in F.load_round(k, models_dir=ended.models, spec=sp())]
    assert X._registered(shas, spec=sp()) == (4000, "x77_end_swap_h2h", f"x77_end_swap_r{k}")


@pytest.mark.parametrize("k", [4, 5, 8])
def test_the_c0_end_cross_is_the_read_finals_against_the_eight_c0_finals_with_nothing_beside(ended, k):
    _work, cells, shas = planned(ended, "c0", k)
    cols = [str(ended.models / f"rb_x35_c0_s{s}" / "final_model.zip") for s in range(3501, 3509)]
    assert cells == [[r, c] for r in x77_files(k) for c in cols] and len(cells) == 24
    assert (shas["cross"], shas["pairs"], shas["batch_pairs"], shas["family"], shas["request"], shas["reuses"]) == (
        f"x77_end_c0_r{k}", 1000, 500, "x77_end_c0_h2h", f"x77_end_c0_r{k}", None)
    assert shas["cols"] == list(F.C0.values()) and shas["beside"] is None      # nothing is printed beside X77's
    assert X._registered(shas, spec=sp()) == (1000, "x77_end_c0_h2h", f"x77_end_c0_r{k}")


def test_at_read_round_eight_the_end_crosses_are_round_eights_finals(ended):
    rows = [f.sha256 for f in F.load_round(8, models_dir=ended.models, spec=sp())]
    for end, n, pairs in (("x76", 9, 4000), ("swap", 9, 4000), ("c0", 24, 1000)):
        _work, cells, shas = planned(ended, end, 8)
        assert len(cells) == n and [c[0] for c in cells[::n // 3]] == x77_files(8)
        assert (shas["cross"], shas["round"], shas["pairs"], shas["family"], shas["request"], shas["reuses"]) == (
            f"x77_end_{end}_r8", 8, pairs, f"x77_end_{end}_h2h", f"x77_end_{end}_r8", None)
        assert shas["rows"] == rows and shas["row_steps"] == [780_014_170] * 3


# ------------------------------------------------------------------------------------------------ the refusals
def test_the_end_plan_refuses_what_is_not_registered_or_does_not_verify(ended5):
    kw = dict(models_dir=ended5.models, spec=sp())
    for end, k, why in (("x67", 1, r"not one of \['c0', 'swap', 'x76'\]"), ("x76", 0, r"round 0 is not one of 1\.\.8"),
                        ("c0", 9, r"round 9 is not one of 1\.\.8"), ("x76", 9, r"round 9 is not one of 1\.\.8"),
                        ("swap", 6, "r6: no finals.json"), ("c0", 8, "r8: no finals.json"),
                        ("x74", 1, "not one of"), ("x72", 1, "not one of"), ("x77", 1, "not one of")):
        with pytest.raises(F.FinalsError, match=why):
            X.plan_end(end, k, **kw)
    with pytest.raises(F.FinalsError, match=r"not one of \['c0', 'swap', 'x74'\]"):  # X76 has no cross against itself
        X.plan_end("x76", 1, models_dir=ended5.models, spec=x76())
    with pytest.raises(F.FinalsError, match=r"round 9 is not one of 1\.\.8"):       # X76's rounds end at 8
        X.plan_end("c0", 9, models_dir=ended5.models, spec=x76())
    with pytest.raises(F.FinalsError, match=r"not one of \['c0', 'swap', 'x72'\]"):  # X74 has none against X76
        X.plan_end("x76", 1, models_dir=ended5.models, spec=S74.x74_spec())
    with pytest.raises(F.FinalsError, match=r"round 5 is not one of 1\.\.4"):       # X74's read round ends at 4
        X.plan_end("c0", 5, models_dir=ended5.models, spec=S74.x74_spec())
    (ended5.models / F.SWAP[7342][0] / "final_model.zip").write_bytes(b"moved")
    with pytest.raises(F.FinalsError, match="rb_x35_ce3dswap_s7322: final_model.zip has sha256"):
        X.plan_end("swap", 4, **kw)
    X.plan_end("x76", 4, **kw)                                       # the cumulative cross reads no banked swap file
    # X76's round-8 copy moved: the cumulative cross is refused by X76's own finals.json
    p = Path(F.archive_root(spec=x76())) / "r8" / "rb_x76_swapdose_s7383" / "final_model.zip"
    p.write_bytes(b"moved")
    with pytest.raises(F.FinalsError, match="rb_x76_swapdose_s7383 r8: final_model.zip .* no longer match"):
        X.plan_end("x76", 4, **kw)


# ---------------------------------------------------------------------------------------------------- the reports
@pytest.mark.parametrize("end, k", [("x76", 4), ("x76", 6), ("x76", 7), ("x76", 8), ("swap", 8)])
def test_a_nine_cell_report_is_x70s_rect_stat_on_the_matrix_and_never_a_verdict(ended, end, k):
    work, _cells, shas = planned(ended, end, k)
    play(ended.ledger, shas, NINE)
    rec = X.read(work, ended.ledger, spec=sp())
    rep = json.loads((work / "report.json").read_text())
    m = [[BANKED[3 * i + j]["score_pp"] for j in range(3)] for i in range(3)]
    x70 = X.x70_rule()
    want = x70["rect_stat"](m, cv=x70["cell_var"](4000))
    assert rep["matrix_pp"] == m and rep["interval90_pp"] == want["interval90_pp"] and rep["cell_var_pp2"] == 0.3125
    assert rep["delta_hat_pp"] == want["delta_hat_pp"] and rep["shape"] == [3, 3]
    assert (rep["decides"], rep["read"], rep["inconclusive"], rep["end"], rep["beside"]) == (
        "nothing", True, [], end, None)
    # the round of the ROWS, under both keys: at rounds 4, 6 and 7 here it is NOT the read round (8)
    assert rep["rows_round"] == rep["read_round"] == rec["rows_round"] == k
    assert rep["row_steps"] == [F.target(k, spec=sp()) + 14_000] * 3
    assert (rep["cross"], rep["family"], rep["request"]) == (f"x77_end_{end}_r{k}", f"x77_end_{end}_h2h",
                                                             f"x77_end_{end}_r{k}")
    assert not {"outcome", "class", "reading", "h_pp", "next"} & set(rep)
    assert {p.name for p in work.iterdir()} == {"cells_plan.json", "shas.json", "cells.json", "report.json",
                                                "read.json"}
    assert rec["outcome"] == "REPORTED" and "decide" not in rec
    said = []
    assert X._report(rec, said.append, spec=sp()) == X.EXIT_OK and len(said) == 2
    assert said[1].startswith("[x77 cross] D = ") and "no class" in said[1]


def test_the_rows_round_key_is_in_every_registrations_end_report_beside_read_round(ended):
    """The shared reader writes ``rows_round`` for X72, X74 and X76 too, equal to their ``read_round``; every key
    their banked reports carry is still written, with the same value."""
    banked_keys = {"decides", "cross", "end", "read_round", "reuses", "read", "inconclusive", "pairs", "rows", "cols",
                   "row_seeds", "col_seeds", "row_sha256", "col_sha256", "row_steps", "col_steps", "family",
                   "request", "play_pin", "rehearsal", "played_on", "statistic", "beside"}
    for tag, theirs, k in (("x72", None, 4), ("x74", S74.x74_spec(), 4), ("x76", x76(), 8)):
        cells, shas = X.plan_end("swap", k, models_dir=ended.models, spec=theirs)
        work = ended.tmp / f"{tag}_swap"
        X.write_plan(work, cells, shas)
        w = L.LedgerWriter(ended.ledger, producer="h2h")
        w.register_family(shas["family"], decision_kind="ab_verdict", protocol=X.PROTOCOL, commit=X.PLAY_PIN,
                          rule=X.family_rule(shas, spec=theirs))
        w.close()
        play_as(ended.ledger, shas, theirs)
        X.read(work, ended.ledger, spec=theirs)
        rep = json.loads((work / "report.json").read_text())
        assert rep["rows_round"] == rep["read_round"] == k and rep["cross"] == f"{tag}_end_swap_r{k}"
        assert set(rep) == banked_keys | {"rows_round", "matrix_pp", *X.x70_rule()["rect_stat"](
            rep["matrix_pp"], cv=0.3125)}


def play_as(ledger: Path, shas, theirs) -> None:
    """:func:`play` for another registration's planned cross (its family is already registered)."""
    w = L.LedgerWriter(ledger, producer="h2h")
    req = w.open_request(shas["request"], kind="adhoc", purpose="ab", family=shas["family"])
    n = 0
    for r in shas["rows"]:
        for c in shas["cols"]:
            row = K.make_row(w.next_row_id(), request=req, batch=0, pc=NINE[n], p=r, o=c, purpose="ab",
                             schedule_key=f"h2h:{r}:{c}", ts=S_.utc_now())
            row["commit"] = X.PLAY_PIN
            row["compute"].update(device="cuda", backend="graph")
            claim = w.claim(req["request_id"], batch=0, player=r, opponent=c,
                            regime_id=row["regime"]["regime_id"], expected_wall_s=10)
            w.append_row(row, claim)
            n += 1
    w.close()


def test_the_c0_report_is_the_same_statistic_as_x72s_on_the_same_cells(ended):
    """CE-3d's 24 banked pentanomials read as X77's C0 end cross: X70's ``rect_stat`` gives the banked interval."""
    work, _cells, shas = planned(ended, "c0", 8)
    play(ended.ledger, shas, CE3D_CELLS)
    rec = X.read(work, ended.ledger, spec=sp())
    rep = json.loads((work / "report.json").read_text())
    assert rep["matrix_pp"] == CE3D_H and rep["shape"] == [3, 8] and rep["cell_var_pp2"] == 1.25 and rep["pairs"] == 1000
    assert rep["interval90_pp"] == pytest.approx(CE3D_V["interval90_pp"], abs=1e-12) and rep["beside"] is None
    assert rep["rows_round"] == rep["read_round"] == 8
    said = []
    assert X._report(rec, said.append, spec=sp()) == X.EXIT_OK and len(said) == 2 and "beside" not in said[1]


def test_a_missing_cell_is_inconclusive_with_no_statistic(ended):
    work, _cells, shas = planned(ended, "x76", 6)
    play(ended.ledger, shas, NINE, skip=(8,))
    rec = X.read(work, ended.ledger, spec=sp())
    rep = json.loads((work / "report.json").read_text())
    assert rec["outcome"] == "INCONCLUSIVE" and rep["read"] is False and "missing cell" in rep["inconclusive"][0]
    assert not {"matrix_pp", "delta_hat_pp", "interval90_pp"} & set(rep) and not (work / "h.json").exists()
    assert rep["rows_round"] == 6
    assert X._report(rec, lambda _m: None, spec=sp()) == X.EXIT_INCONCLUSIVE


def test_one_cumulative_crosses_rows_are_never_read_as_anothers(ended):
    """Rounds 4 and 6 are two requests of one family: a ledger that holds round 4's rows only leaves round 6's
    cross with nothing to read (exit 7), and round 4's report is not changed by round 6's rows."""
    w4, _c4, s4 = planned(ended, "x76", 4)
    w6, _c6, s6 = planned(ended, "x76", 6)
    play(ended.ledger, s4, NINE)
    with pytest.raises(X.CrossRefused, match="request x77_end_x76_r6 holds no row") as exc:
        X.read(w6, ended.ledger, spec=sp())
    assert exc.value.code == X.EXIT_ROWS
    first = X.read(w4, ended.ledger, spec=sp())
    play(ended.ledger, s6, {n: NINE[8 - n] for n in range(9)})
    again = X.read(w4, ended.ledger, spec=sp())
    assert again["matrix_pp"] == first["matrix_pp"] and again["n_cells_read"] == 9
    other = X.read(w6, ended.ledger, spec=sp())
    assert other["matrix_pp"] != first["matrix_pp"] and (other["rows_round"], first["rows_round"]) == (6, 4)


def test_the_other_registrations_readers_refuse_an_x77_end_work_dir_and_x77s_refuses_theirs(ended):
    x76_ = x76()
    for end in ("x76", "swap", "c0"):
        work, _cells, shas = planned(ended, end, 8)
        for theirs in (None, S74.x74_spec(), x76_):                  # X72's defaults, then X74's, then X76's
            # X72's and X74's readers have no round 8: for the kinds they know (swap, c0) the refusal is the round
            # check's FinalsError, raised before anything is read or written; otherwise it is exit 3
            with pytest.raises((X.CrossRefused, F.FinalsError)) as exc:
                X.read(work, ended.ledger, spec=theirs)
            if isinstance(exc.value, F.FinalsError):
                assert "round 8 is not one of 1..4" in str(exc.value) and end != "x76" and theirs is not x76_
            else:
                assert exc.value.code == X.EXIT_REFUSED
            assert {p.name for p in work.iterdir()} == {"cells_plan.json", "shas.json"}
        w4, _cells4, _shas4 = planned(ended, end, 4)                  # a round every registration has: always exit 3
        for theirs in (None, S74.x74_spec(), x76_):
            with pytest.raises(X.CrossRefused) as exc:
                X.read(w4, ended.ledger, spec=theirs)
            assert exc.value.code == X.EXIT_REFUSED and {p.name for p in w4.iterdir()} == {"cells_plan.json",
                                                                                           "shas.json"}
        for edit in ({"family": f"x76_end_{end}_h2h"}, {"request": f"x76_end_{end}_r8"}, {"pairs": 2000},
                     {"end": "x67"}, {"end": "x74"}, {"end": "x72"}, {"request": f"x77_end_{end}_r6"}):
            (work / "shas.json").write_text(json.dumps(dict(shas, **edit)))
            with pytest.raises(X.CrossRefused) as exc:
                X.read(work, ended.ledger, spec=sp())
            assert exc.value.code == X.EXIT_REFUSED
    for end in ("swap", "c0"):                                       # REAL X72, X74 and X76 end plans under X77's reader
        for tag, theirs, k in (("x72", None, 4), ("x74", S74.x74_spec(), 4), ("x76", x76(), 8)):
            cells, old = X.plan_end(end, k, models_dir=ended.models, spec=theirs)
            X.write_plan(ended.tmp / f"{tag}_{end}", cells, old)
            with pytest.raises(X.CrossRefused) as exc:
                X.read(ended.tmp / f"{tag}_{end}", ended.ledger, spec=sp())
            assert exc.value.code == X.EXIT_REFUSED and old["family"] == f"{tag}_end_{end}_h2h"
    cells, old = X.plan_end("x74", 8, models_dir=ended.models, spec=x76())    # X76's own cross against ITS round 0
    X.write_plan(ended.tmp / "x76_x74", cells, old)
    with pytest.raises(X.CrossRefused, match="plans the end cross 'x74'; X77's are") as exc:
        X.read(ended.tmp / "x76_x74", ended.ledger, spec=sp())
    assert exc.value.code == X.EXIT_REFUSED


# ----------------------------------------------------------------------------------------------------- the driver
def test_drive_plays_the_swap_end_cross_at_the_pin_in_x77s_own_family_and_reports_once(ended):
    work, pin = ended.tmp / "work", ended.tmp / "pin"
    run = Runner(ended.ledger, NINE)
    assert X.drive(8, pin, work, "cuda", end="swap", run=run, **ended.kw) == X.EXIT_OK
    argvs = [c[0] for c in run.calls]
    assert [a[0] for a in argvs] == ["git", "git", "PY", str(repo_path("scripts", "ops", "gpu_lock.sh"))]
    shas = json.loads((work / "shas.json").read_text())
    reg, played = argvs[2], argvs[3]
    assert reg[reg.index("--id") + 1] == "x77_end_swap_h2h" and reg[reg.index("--commit") + 1] == X.PLAY_PIN
    assert reg[reg.index("--rule") + 1] == X.family_rule(shas, spec=sp()) != X.family_rule_of(sp())
    assert played == X.venue_argv(X.play_argv("PY", work, shas, "cuda", ended.ledger, spec=sp()), "cuda", "")
    assert [played[played.index(f) + 1] for f in ("--pairs", "--batch-pairs", "--seed", "--family", "--request",
                                                  "--label", "--purpose", "--oracle-reveal-mode", "--device")] == [
        "4000", "500", "0", "x77_end_swap_h2h", "x77_end_swap_r8", "x77_swap_dose", "ab", "off", "cuda"]
    assert all(kw["cwd"] == str(pin) and kw["env"]["PYTHONPATH"] == str(pin / "src") for _a, kw in run.calls[2:])
    log = (work / "run.log").read_text()
    assert "[x77 cross] x77_end_swap_r8 (REPORTED, decides nothing): 9 cells x 4000 pairs on cuda" in log
    assert "[x77 cross] D = " in log and not (work / "h.json").exists()
    assert not any(f"{t} cross" in log for t in ("x72", "x74", "x76"))
    again = Runner(ended.ledger, NINE)
    assert X.drive(8, pin, work, "cuda", end="swap", run=again, **ended.kw) == X.EXIT_HOLD and again.calls == []


def test_drive_plays_the_c0_end_cross_with_a_thousand_pairs_a_cell(ended):
    work = ended.tmp / "work"
    run = Runner(ended.ledger, CE3D_CELLS)
    assert X.drive(8, ended.tmp / "pin", work, "cuda", end="c0", run=run, **ended.kw) == X.EXIT_OK
    played = run.calls[3][0]
    assert [played[played.index(f) + 1] for f in ("--pairs", "--batch-pairs", "--family", "--request")] == [
        "1000", "500", "x77_end_c0_h2h", "x77_end_c0_r8"]
    assert len(json.loads((work / "cells_plan.json").read_text())) == 24
    assert json.loads((work / "report.json").read_text())["delta_hat_pp"] == pytest.approx(CE3D_V["delta_hat_pp"])


def test_drive_at_round_two_reads_round_twos_cross_and_never_plays(ended):
    work, pin = ended.tmp / "work", ended.tmp / "pin"
    run = Runner(ended.ledger, NINE)
    assert X.drive(2, pin, work, "cuda", end="x76", run=run, **ended.kw) == X.EXIT_ROWS   # round 2 was not played
    log = (work / "run.log").read_text()
    assert run.calls == [] and "it is round 2's cross, which `drive --round 2` plays and this never replays" in log
    assert X.drive(2, pin, ended.tmp / "r2", "cuda", run=Runner(ended.ledger, NINE), **ended.kw) == X.EXIT_OK
    assert X.drive(2, pin, work, "cuda", end="x76", run=run, **ended.kw) == X.EXIT_OK and run.calls == []
    rep = json.loads((work / "report.json").read_text())
    assert rep["matrix_pp"] == json.loads((ended.tmp / "r2" / "h.json").read_text())["h_pp"]
    assert (rep["reuses"], rep["family"], rep["request"], rep["cross"], rep["rows_round"]) == (
        "x77_round_2", "x77_round_h2h", "x77_r2", "x77_end_x76_r2", 2)
    assert "[x77 cross] end cross 'x76' at read round 2 IS round 2's cross" in (work / "run.log").read_text()


def test_drive_plays_each_cumulative_cross_under_its_own_request_and_the_swap_cross_at_round_two(ended):
    """Rounds 4, 6 and 8 (the read round's three), an odd round's, and the swap end cross at round 2 are NOT a round
    cross: each is planned, registered and played, once, in its own work dir."""
    pin = ended.tmp / "pin"
    for end, k in (("x76", 4), ("x76", 6), ("x76", 8), ("x76", 5), ("swap", 2)):
        played = Runner(ended.ledger, NINE)
        work = ended.tmp / f"{end}{k}"
        assert X.drive(k, pin, work, "cuda", end=end, run=played, **ended.kw) == X.EXIT_OK
        assert len(played.calls) == 4
        reg, argv = played.calls[2][0], played.calls[3][0]
        assert reg[reg.index("--id") + 1] == f"x77_end_{end}_h2h"
        assert argv[argv.index("--request") + 1] == f"x77_end_{end}_r{k}"
        assert argv[argv.index("--family") + 1] == f"x77_end_{end}_h2h" and argv[argv.index("--pairs") + 1] == "4000"
        rep = json.loads((work / "report.json").read_text())
        assert (rep["rows_round"], rep["request"], rep["read"]) == (k, f"x77_end_{end}_r{k}", True)
        again = Runner(ended.ledger, NINE)
        assert X.drive(k, pin, work, "cuda", end=end, run=again, **ended.kw) == X.EXIT_HOLD and again.calls == []
    # a work dir belongs to ONE cross: round 6's cumulative cross in round 4's work dir is a HOLD, nothing played
    other = Runner(ended.ledger, NINE)
    (ended.tmp / "x764" / "read.json").unlink()
    assert X.drive(6, pin, ended.tmp / "x764", "cuda", end="x76", run=other, **ended.kw) == X.EXIT_HOLD
    assert [c[0][0] for c in other.calls] == ["git", "git"]
    assert json.loads((ended.tmp / "x764" / "shas.json").read_text())["request"] == "x77_end_x76_r4"


def test_the_x77_cli_plans_each_end_cross_and_refuses_round_nine(ended5, capsys):
    args = ["--models-dir", str(ended5.models), "--ledger-root", str(ended5.ledger)]
    for end, n, pairs in (("x76", 9, 4000), ("swap", 9, 4000), ("c0", 24, 1000)):
        w = ended5.tmp / f"cli_{end}"
        assert CLI.main(["plan", "--end", end, "--round", "4", "--work-dir", str(w), *args]) == 0
        assert capsys.readouterr().out == f"{n} cells planned in {w} x {pairs} pairs: x77_end_{end}_r4\n"
    assert CLI.main(["plan", "--end", "x76", "--round", "2", "--work-dir", str(ended5.tmp / "two"), *args]) == 0
    assert "x77_end_x76_r2 IS x77_round_2 (request x77_r2); nothing to play" in capsys.readouterr().out
    assert CLI.main(["plan", "--end", "x76", "--round", "5", "--work-dir", str(ended5.tmp / "five"), *args]) == 0
    assert capsys.readouterr().out.endswith("x 4000 pairs: x77_end_x76_r5\n")
    assert CLI.main(["plan", "--end", "c0", "--round", "6", "--work-dir", str(ended5.tmp / "six"), *args]) == 3
    assert "r6: no finals.json" in capsys.readouterr().err
    assert CLI.main(["plan", "--end", "c0", "--round", "9", "--work-dir", str(ended5.tmp / "nine"), *args]) == 3
    assert "round 9 is not one of 1..8" in capsys.readouterr().err
    with pytest.raises(SystemExit) as exc:
        CLI.main(["plan", "--end", "x74", "--round", "4", "--work-dir", str(ended5.tmp / "x74"), *args])
    assert exc.value.code == 2 and "'c0', 'swap', 'x76'" in capsys.readouterr().err
