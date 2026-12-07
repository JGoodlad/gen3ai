"""X74's THREE REPORTED end crosses (PREREG §9; ``main.x74.cross --end x72 | swap | c0``, X72's code under X74's
spec): the restated registration, the three plans on X74's files (9 x 4,000, 9 x 4,000, 24 x 1,000; the one that IS
round 1's cross), the report that is never a verdict, the refusals that keep X72's and X74's end crosses apart, and
the driver with a recorded runner. Synthetic finals and a synthetic ledger; no game is played."""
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
from main.x74 import cross as CLI
from main.x74 import spec as S
from main.x74.finals_test import DIR, train_round, world  # noqa: F401  (world is a fixture)
from utils.paths import repo_path

NINE = {n: BANKED[n]["pairs"] for n in range(9)}


def sp():
    return S.x74_spec()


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


@pytest.fixture()
def ended(c0_world, tmp_path):  # noqa: F811
    """X74's rounds 1 and 2 archived over X72's archived round 4, the eight C0 finals registered."""
    models, _root = c0_world
    for k in (1, 2):
        train_round(models, k)
        F.archive(k, models_dir=models, spec=sp())
    return SimpleNamespace(models=models, ledger=tmp_path / "ledger", tmp=tmp_path,
                           kw=dict(ledger_root=tmp_path / "ledger", models_dir=models, py="PY", cpus="5-7", spec=sp()))


def planned(ended, end: str, k: int, **kw):
    work = ended.tmp / f"work_{end}_{k}"
    cells, shas = X.plan_end(end, k, models_dir=ended.models, spec=sp(), **kw)
    X.write_plan(work, cells, shas)
    return work, cells, shas


def x74_files(k: int):
    return [str(F.archive_root(spec=sp()) / f"r{k}" / f"rb_x74_swapdose_s{s}" / "final_model.zip") for s in S.SEEDS]


# ----------------------------------------------------------------------------------- the restated registration
def test_the_three_end_crosses_are_the_registrations():
    text = " ".join((DIR / "PREREG.md").read_text().split())
    assert ("**Three end crosses on the card**, X70's protocol, at the play pin, once each after the STOP, when the "
            "read round K is ≥ 1: the read finals × X72's round-4 finals, 9 cells × 4,000 pairs (it IS round 1's "
            "cross when K is 1); × the three banked swap finals, 9 cells × 4,000 pairs; × the eight C0 finals, 24 "
            "cells × 1,000 pairs. ≈ 0.40 + 0.40 + 0.27 GPU-h. X70's `rect_stat` interval, no class.") in text
    assert f"**Play pin `{X.PLAY_PIN}`**, X72's" in text
    kinds = X.ends(sp())
    assert {k: v[:2] for k, v in kinds.items()} == {"x72": (4000, "x74_end_x72_h2h"),
                                                   "swap": (4000, "x74_end_swap_h2h"), "c0": (1000, "x74_end_c0_h2h")}
    assert [v[2] for v in kinds.values()] == ["X72's three round-4 finals", "the three banked swap finals",
                                              "the eight banked C0 finals"]
    # X72's two are unchanged, and the one that IS round 1's cross is each registration's cross against its round 0
    assert X.ends() == X.ENDS and X.ends(F.x72_spec()) == X.ENDS and X.C0_PAIRS == X.ENDS["c0"][0]
    assert (X.round0_end(), X.round0_end(sp())) == ("swap", "x72")
    assert X.reuses("x72", 1, spec=sp()) and not any(X.reuses(e, k, spec=sp()) for e, k in (
        ("swap", 1), ("c0", 1), ("x72", 2), (None, 1)))
    rule = X.family_rule({"rehearsal": False, "end": "x72", "reuses": None}, spec=sp())
    assert rule.startswith(f"{S.PREREG} §9: REPORTED, decides nothing, no class: the read finals x X72's three "
                           f"round-4 finals, 4,000 mirrored pairs a cell")
    assert X.family_rule({"rehearsal": False, "end": "x72", "reuses": "x74_round_1"}, spec=sp()) == X.family_rule_of(sp())
    assert X.END_RULE.format(what="W", pairs="P").startswith(f"{F.PREREG} §9: REPORTED")      # X72's text, as it was


# ------------------------------------------------------------------------------------------------------ the plans
def test_the_x72_end_cross_is_the_read_finals_against_x72s_round_four_archive_copies(ended):
    _work, cells, shas = planned(ended, "x72", 2)
    cols = [str(F.archive_root() / "r4" / f"rb_x72_swapplat_s{s}" / "final_model.zip") for s in F.SEEDS]
    assert cells == [[r, c] for r in x74_files(2) for c in cols] and len(cells) == 9
    assert (shas["cross"], shas["end"], shas["round"], shas["pairs"], shas["batch_pairs"], shas["family"],
            shas["request"], shas["rehearsal"], shas["reuses"], shas["beside"], shas["play_pin"]) == (
        "x74_end_x72_r2", "x72", 2, 4000, 500, "x74_end_x72_h2h", "x74_end_x72_r2", False, None, None, X.PLAY_PIN)
    assert shas["cols"] == [S.PARENTS[s][1] for s in S.SEEDS] and shas["row_seeds"] == list(S.SEEDS)
    assert shas["col_runs"] == [f"rb_x72_swapplat_s{s}" for s in F.SEEDS]
    assert shas["rows"] == [f.sha256 for f in F.load_round(2, models_dir=ended.models, spec=sp())]


def test_the_swap_end_cross_is_the_read_finals_against_the_banked_swap_finals_at_every_round(ended):
    for k in (1, 2):                                  # X74's round 1 never met the banked swap finals: no reuse
        _work, cells, shas = planned(ended, "swap", k)
        cols = [str(ended.models / F.SWAP[s][0] / "final_model.zip") for s in F.SEEDS]
        assert cells == [[r, c] for r in x74_files(k) for c in cols] and len(cells) == 9
        assert (shas["cross"], shas["pairs"], shas["family"], shas["request"], shas["reuses"], shas["beside"]) == (
            f"x74_end_swap_r{k}", 4000, "x74_end_swap_h2h", f"x74_end_swap_r{k}", None, None)
        assert shas["cols"] == [F.SWAP[s][1] for s in F.SEEDS] and shas["col_seeds"] == list(F.SEEDS)
        assert shas["col_runs"] == [f"rb_x35_ce3dswap_s{s}" for s in (7321, 7322, 7323)]


def test_the_c0_end_cross_is_the_read_finals_against_the_eight_c0_finals_with_nothing_beside(ended):
    _work, cells, shas = planned(ended, "c0", 2)
    cols = [str(ended.models / f"rb_x35_c0_s{s}" / "final_model.zip") for s in range(3501, 3509)]
    assert cells == [[r, c] for r in x74_files(2) for c in cols] and len(cells) == 24
    assert (shas["cross"], shas["pairs"], shas["batch_pairs"], shas["family"], shas["request"], shas["reuses"]) == (
        "x74_end_c0_r2", 1000, 500, "x74_end_c0_h2h", "x74_end_c0_r2", None)
    assert shas["cols"] == list(F.C0.values()) and shas["beside"] is None      # X74's §9 registers no neighbour


def test_at_read_round_one_the_x72_end_cross_is_round_ones_cross(ended):
    _work, cells, shas = planned(ended, "x72", 1)
    rcells, rshas = X.plan(1, models_dir=ended.models, spec=sp())
    assert cells == rcells and "end" not in rshas
    assert shas == dict(rshas, cross="x74_end_x72_r1", end="x72", reuses="x74_round_1", beside=None)
    assert (shas["family"], shas["request"], shas["pairs"]) == ("x74_round_h2h", "x74_r1", 4000)
    with pytest.raises(F.FinalsError, match="the x72 end cross at read round 1 IS round 1's cross"):
        X.plan_end("x72", 1, models_dir=ended.models, spec=sp(), rehearsal_pairs=4)


def test_the_end_plan_refuses_what_is_not_registered_or_does_not_verify(ended):
    kw = dict(models_dir=ended.models, spec=sp())
    for end, k, why in (("x67", 1, r"not one of \['c0', 'swap', 'x72'\]"), ("x72", 0, "round 0"),
                        ("c0", 5, "round 5"), ("swap", 3, "r3: no finals.json"), ("x74", 1, "not one of")):
        with pytest.raises(F.FinalsError, match=why):
            X.plan_end(end, k, **kw)
    with pytest.raises(F.FinalsError, match=r"not one of \['c0', 'swap'\]"):       # X72 has no cross against itself
        X.plan_end("x72", 1, models_dir=ended.models)
    (ended.models / F.SWAP[7342][0] / "final_model.zip").write_bytes(b"moved")
    with pytest.raises(F.FinalsError, match="rb_x35_ce3dswap_s7322: final_model.zip has sha256"):
        X.plan_end("swap", 2, **kw)
    X.plan_end("x72", 2, **kw)                                       # the x72 end cross reads no banked swap file


# ---------------------------------------------------------------------------------------------------- the reports
@pytest.mark.parametrize("end", ["x72", "swap"])
def test_a_nine_cell_report_is_x70s_rect_stat_on_the_matrix_and_never_a_verdict(ended, end):
    work, _cells, shas = planned(ended, end, 2)
    play(ended.ledger, shas, NINE)
    rec = X.read(work, ended.ledger, spec=sp())
    rep = json.loads((work / "report.json").read_text())
    m = [[BANKED[3 * i + j]["score_pp"] for j in range(3)] for i in range(3)]
    x70 = X.x70_rule()
    want = x70["rect_stat"](m, cv=x70["cell_var"](4000))
    assert rep["matrix_pp"] == m and rep["interval90_pp"] == want["interval90_pp"] and rep["cell_var_pp2"] == 0.3125
    assert rep["delta_hat_pp"] == want["delta_hat_pp"] and rep["shape"] == [3, 3]
    assert (rep["decides"], rep["read"], rep["inconclusive"], rep["read_round"], rep["end"], rep["beside"]) == (
        "nothing", True, [], 2, end, None)
    assert (rep["cross"], rep["family"], rep["request"]) == (f"x74_end_{end}_r2", f"x74_end_{end}_h2h",
                                                             f"x74_end_{end}_r2")
    assert not {"outcome", "class", "reading", "h_pp", "next"} & set(rep)
    assert {p.name for p in work.iterdir()} == {"cells_plan.json", "shas.json", "cells.json", "report.json",
                                                "read.json"}
    assert rec["outcome"] == "REPORTED" and "decide" not in rec
    said = []
    assert X._report(rec, said.append, spec=sp()) == X.EXIT_OK and len(said) == 2
    assert said[1].startswith("[x74 cross] D = ") and "no class" in said[1]


def test_the_c0_report_is_the_same_statistic_as_x72s_on_the_same_cells(ended):
    """CE-3d's 24 banked pentanomials read as X74's C0 end cross: X70's ``rect_stat`` gives the banked interval."""
    work, _cells, shas = planned(ended, "c0", 2)
    play(ended.ledger, shas, CE3D_CELLS)
    rec = X.read(work, ended.ledger, spec=sp())
    rep = json.loads((work / "report.json").read_text())
    assert rep["matrix_pp"] == CE3D_H and rep["shape"] == [3, 8] and rep["cell_var_pp2"] == 1.25 and rep["pairs"] == 1000
    assert rep["interval90_pp"] == pytest.approx(CE3D_V["interval90_pp"], abs=1e-12) and rep["beside"] is None
    said = []
    assert X._report(rec, said.append, spec=sp()) == X.EXIT_OK and len(said) == 2 and "beside" not in said[1]


def test_a_missing_cell_is_inconclusive_with_no_statistic(ended):
    work, _cells, shas = planned(ended, "swap", 2)
    play(ended.ledger, shas, NINE, skip=(8,))
    rec = X.read(work, ended.ledger, spec=sp())
    rep = json.loads((work / "report.json").read_text())
    assert rec["outcome"] == "INCONCLUSIVE" and rep["read"] is False and "missing cell" in rep["inconclusive"][0]
    assert not {"matrix_pp", "delta_hat_pp", "interval90_pp"} & set(rep) and not (work / "h.json").exists()
    assert X._report(rec, lambda _m: None, spec=sp()) == X.EXIT_INCONCLUSIVE


def test_x72s_reader_refuses_an_x74_end_work_dir_and_x74s_refuses_an_x72_one(ended):
    for end in ("x72", "swap", "c0"):
        work, _cells, shas = planned(ended, end, 2)
        with pytest.raises(X.CrossRefused) as exc:
            X.read(work, ended.ledger)                               # X72's defaults
        assert exc.value.code == X.EXIT_REFUSED and {p.name for p in work.iterdir()} == {"cells_plan.json",
                                                                                         "shas.json"}
        for edit in ({"family": f"x72_end_{end}_h2h"}, {"request": f"x72_end_{end}_r2"}, {"pairs": 2000},
                     {"end": "x67"}):
            (work / "shas.json").write_text(json.dumps(dict(shas, **edit)))
            with pytest.raises(X.CrossRefused) as exc:
                X.read(work, ended.ledger, spec=sp())
            assert exc.value.code == X.EXIT_REFUSED
    for end in ("swap", "c0"):                                       # a REAL X72 end plan under X74's reader
        cells, x72 = X.plan_end(end, 4, models_dir=ended.models)
        X.write_plan(ended.tmp / f"x72_{end}", cells, x72)
        with pytest.raises(X.CrossRefused) as exc:
            X.read(ended.tmp / f"x72_{end}", ended.ledger, spec=sp())
        assert exc.value.code == X.EXIT_REFUSED and x72["family"] == f"x72_end_{end}_h2h"


# ----------------------------------------------------------------------------------------------------- the driver
def test_drive_plays_the_swap_end_cross_at_the_pin_in_x74s_own_family_and_reports_once(ended):
    work, pin = ended.tmp / "work", ended.tmp / "pin"
    run = Runner(ended.ledger, NINE)
    assert X.drive(2, pin, work, "cuda", end="swap", run=run, **ended.kw) == X.EXIT_OK
    argvs = [c[0] for c in run.calls]
    assert [a[0] for a in argvs] == ["git", "git", "PY", str(repo_path("scripts", "ops", "gpu_lock.sh"))]
    shas = json.loads((work / "shas.json").read_text())
    reg, played = argvs[2], argvs[3]
    assert reg[reg.index("--id") + 1] == "x74_end_swap_h2h" and reg[reg.index("--commit") + 1] == X.PLAY_PIN
    assert reg[reg.index("--rule") + 1] == X.family_rule(shas, spec=sp()) != X.family_rule_of(sp())
    assert played == X.venue_argv(X.play_argv("PY", work, shas, "cuda", ended.ledger, spec=sp()), "cuda", "")
    assert [played[played.index(f) + 1] for f in ("--pairs", "--batch-pairs", "--seed", "--family", "--request",
                                                  "--label", "--purpose", "--oracle-reveal-mode", "--device")] == [
        "4000", "500", "0", "x74_end_swap_h2h", "x74_end_swap_r2", "x74_swap_dose", "ab", "off", "cuda"]
    assert all(kw["cwd"] == str(pin) and kw["env"]["PYTHONPATH"] == str(pin / "src") for _a, kw in run.calls[2:])
    log = (work / "run.log").read_text()
    assert "[x74 cross] x74_end_swap_r2 (REPORTED, decides nothing): 9 cells x 4000 pairs on cuda" in log
    assert "[x74 cross] D = " in log and "x72 cross" not in log and not (work / "h.json").exists()
    again = Runner(ended.ledger, NINE)
    assert X.drive(2, pin, work, "cuda", end="swap", run=again, **ended.kw) == X.EXIT_HOLD and again.calls == []


def test_drive_plays_the_c0_end_cross_with_a_thousand_pairs_a_cell(ended):
    work = ended.tmp / "work"
    run = Runner(ended.ledger, CE3D_CELLS)
    assert X.drive(2, ended.tmp / "pin", work, "cuda", end="c0", run=run, **ended.kw) == X.EXIT_OK
    played = run.calls[3][0]
    assert [played[played.index(f) + 1] for f in ("--pairs", "--batch-pairs", "--family", "--request")] == [
        "1000", "500", "x74_end_c0_h2h", "x74_end_c0_r2"]
    assert len(json.loads((work / "cells_plan.json").read_text())) == 24
    assert json.loads((work / "report.json").read_text())["delta_hat_pp"] == pytest.approx(CE3D_V["delta_hat_pp"])


def test_drive_at_read_round_one_reads_round_ones_cross_and_never_plays(ended):
    work, pin = ended.tmp / "work", ended.tmp / "pin"
    run = Runner(ended.ledger, NINE)
    assert X.drive(1, pin, work, "cuda", end="x72", run=run, **ended.kw) == X.EXIT_ROWS   # round 1 was not played
    assert run.calls == [] and "this never replays" in (work / "run.log").read_text()
    assert X.drive(1, pin, ended.tmp / "r1", "cuda", run=Runner(ended.ledger, NINE), **ended.kw) == X.EXIT_OK
    assert X.drive(1, pin, work, "cuda", end="x72", run=run, **ended.kw) == X.EXIT_OK and run.calls == []
    rep = json.loads((work / "report.json").read_text())
    assert rep["matrix_pp"] == json.loads((ended.tmp / "r1" / "h.json").read_text())["h_pp"]
    assert (rep["reuses"], rep["family"], rep["request"], rep["cross"]) == ("x74_round_1", "x74_round_h2h", "x74_r1",
                                                                            "x74_end_x72_r1")
    assert "[x74 cross] end cross 'x72' at read round 1 IS round 1's cross" in (work / "run.log").read_text()
    # the swap end cross at read round 1 is NOT round 1's cross for X74: it is played
    played = Runner(ended.ledger, NINE)
    assert X.drive(1, pin, ended.tmp / "sw", "cuda", end="swap", run=played, **ended.kw) == X.EXIT_OK
    assert len(played.calls) == 4


def test_the_x74_cli_plans_each_end_cross(ended, capsys):
    args = ["--models-dir", str(ended.models), "--ledger-root", str(ended.ledger)]
    for end, n, pairs in (("x72", 9, 4000), ("swap", 9, 4000), ("c0", 24, 1000)):
        w = ended.tmp / f"cli_{end}"
        assert CLI.main(["plan", "--end", end, "--round", "2", "--work-dir", str(w), *args]) == 0
        assert capsys.readouterr().out == f"{n} cells planned in {w} x {pairs} pairs: x74_end_{end}_r2\n"
    assert CLI.main(["plan", "--end", "x72", "--round", "1", "--work-dir", str(ended.tmp / "one"), *args]) == 0
    assert "x74_end_x72_r1 IS x74_round_1 (request x74_r1); nothing to play" in capsys.readouterr().out
    assert CLI.main(["plan", "--end", "c0", "--round", "3", "--work-dir", str(ended.tmp / "three"), *args]) == 3
