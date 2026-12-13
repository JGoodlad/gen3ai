"""X76's THREE REPORTED end crosses (``main.x76.cross --end x74 | swap | c0``, X72's code under X76's spec): the
three plans on X76's files (9 x 4,000, 9 x 4,000, 24 x 1,000; the one that IS round 2's cross, X76's first look), at
a read round up to 8, odd ones too, the report that is never a verdict, the refusals that keep X72's, X74's and X76's end crosses apart, and the driver
with a recorded runner. Synthetic finals and a synthetic ledger; no game is played."""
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
from main.x76 import cross as CLI
from main.x76 import spec as S
from main.x76.finals_test import X74_R4_STEP, train_round, world, x74_world  # noqa: F401  (fixtures)
from utils.paths import repo_path

NINE = {n: BANKED[n]["pairs"] for n in range(9)}


def sp():
    return S.x76_spec()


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
    """X76's rounds 1..4 archived over X74's archived round 4 (over X72's), the eight C0 finals registered."""
    models, _root = c0_world
    for k in (1, 2, 3, 4):
        train_round(models, k)
        F.archive(k, models_dir=models, spec=sp())
    return SimpleNamespace(models=models, ledger=tmp_path / "ledger", tmp=tmp_path,
                           kw=dict(ledger_root=tmp_path / "ledger", models_dir=models, py="PY", cpus="5-7", spec=sp()))


def planned(ended, end: str, k: int, **kw):
    work = ended.tmp / f"work_{end}_{k}"
    cells, shas = X.plan_end(end, k, models_dir=ended.models, spec=sp(), **kw)
    X.write_plan(work, cells, shas)
    return work, cells, shas


def x76_files(k: int):
    return [str(F.archive_root(spec=sp()) / f"r{k}" / f"rb_x76_swapdose_s{s}" / "final_model.zip") for s in S.SEEDS]


# ----------------------------------------------------------------------------------- the restated registration
def test_the_three_end_crosses_are_x76s_kinds_and_x72s_and_x74s_are_unchanged():
    kinds = X.ends(sp())
    assert {k: v[:2] for k, v in kinds.items()} == {"x74": (4000, "x76_end_x74_h2h"),
                                                   "swap": (4000, "x76_end_swap_h2h"), "c0": (1000, "x76_end_c0_h2h")}
    assert [v[2] for v in kinds.values()] == ["X74's three round-4 finals", "the three banked swap finals",
                                              "the eight banked C0 finals"]
    assert sp().end_crosses and not sp().c0_beside
    # X72's two and X74's three are unchanged, and the one that IS a round cross is each registration's cross
    # against its own round 0, at its FIRST look (round 1 for X72 and X74, round 2 for X76)
    assert X.ends() == X.ENDS and X.ends(F.x72_spec()) == X.ENDS and X.C0_PAIRS == X.ENDS["c0"][0]
    assert {k: v[1] for k, v in X.ends(S74.x74_spec()).items()} == {
        "x72": "x74_end_x72_h2h", "swap": "x74_end_swap_h2h", "c0": "x74_end_c0_h2h"}
    assert (X.round0_end(), X.round0_end(S74.x74_spec()), X.round0_end(sp())) == ("swap", "x72", "x74")
    assert X.reuses("x74", 2, spec=sp()) and not any(X.reuses(e, k, spec=sp()) for e, k in (
        ("swap", 2), ("c0", 2), ("x74", 1), ("x74", 3), ("x74", 4), ("x74", 8), ("x72", 2), (None, 2)))
    assert X.reuses("x72", 1, spec=S74.x74_spec()) and not X.reuses("x72", 2, spec=S74.x74_spec())
    assert X.reuses("swap", 1) and not X.reuses("swap", 2)
    rule = X.family_rule({"rehearsal": False, "end": "x74", "reuses": None}, spec=sp())
    assert rule.startswith(f"{S.PREREG} §9: REPORTED, decides nothing, no class: the read finals x X74's three "
                           f"round-4 finals, 4,000 mirrored pairs a cell")
    assert X.family_rule({"rehearsal": False, "end": "x74", "reuses": "x76_round_1"}, spec=sp()) == X.family_rule_of(sp())
    assert X.END_RULE.format(what="W", pairs="P").startswith(f"{F.PREREG} §9: REPORTED")      # X72's text, as it was


# ------------------------------------------------------------------------------------------------------ the plans
def test_the_x74_end_cross_is_the_read_finals_against_x74s_round_four_archive_copies(ended):
    _work, cells, shas = planned(ended, "x74", 4)
    x74 = F.archive_root(spec=S74.x74_spec()) / "r4"
    cols = [str(x74 / f"rb_x74_swapdose_s{s}" / "final_model.zip") for s in S74.SEEDS]
    assert cells == [[r, c] for r in x76_files(4) for c in cols] and len(cells) == 9
    assert (shas["cross"], shas["end"], shas["round"], shas["pairs"], shas["batch_pairs"], shas["family"],
            shas["request"], shas["rehearsal"], shas["reuses"], shas["beside"], shas["play_pin"]) == (
        "x76_end_x74_r4", "x74", 4, 4000, 500, "x76_end_x74_h2h", "x76_end_x74_r4", False, None, None, X.PLAY_PIN)
    assert shas["cols"] == [S.PARENTS[s][1] for s in S.SEEDS] and shas["row_seeds"] == list(S.SEEDS)
    assert shas["col_runs"] == [f"rb_x74_swapdose_s{s}" for s in S74.SEEDS]
    assert shas["col_steps"] == [X74_R4_STEP[s] for s in S74.SEEDS]
    assert shas["rows"] == [f.sha256 for f in F.load_round(4, models_dir=ended.models, spec=sp())]


def test_the_swap_end_cross_is_the_read_finals_against_the_banked_swap_finals_at_every_round(ended):
    for k in (1, 2, 3, 4):                            # X76 never met the banked swap finals: no reuse, odd K too
        _work, cells, shas = planned(ended, "swap", k)
        cols = [str(ended.models / F.SWAP[s][0] / "final_model.zip") for s in F.SEEDS]
        assert cells == [[r, c] for r in x76_files(k) for c in cols] and len(cells) == 9
        assert (shas["cross"], shas["pairs"], shas["family"], shas["request"], shas["reuses"], shas["beside"]) == (
            f"x76_end_swap_r{k}", 4000, "x76_end_swap_h2h", f"x76_end_swap_r{k}", None, None)
        assert shas["cols"] == [F.SWAP[s][1] for s in F.SEEDS] and shas["col_seeds"] == list(F.SEEDS)
        assert shas["col_runs"] == [f"rb_x35_ce3dswap_s{s}" for s in (7321, 7322, 7323)]


def test_the_c0_end_cross_is_the_read_finals_against_the_eight_c0_finals_with_nothing_beside(ended):
    _work, cells, shas = planned(ended, "c0", 4)
    cols = [str(ended.models / f"rb_x35_c0_s{s}" / "final_model.zip") for s in range(3501, 3509)]
    assert cells == [[r, c] for r in x76_files(4) for c in cols] and len(cells) == 24
    assert (shas["cross"], shas["pairs"], shas["batch_pairs"], shas["family"], shas["request"], shas["reuses"]) == (
        "x76_end_c0_r4", 1000, 500, "x76_end_c0_h2h", "x76_end_c0_r4", None)
    assert shas["cols"] == list(F.C0.values()) and shas["beside"] is None      # nothing is printed beside X76's


def test_at_read_round_two_the_x74_end_cross_is_round_twos_cross(ended):
    _work, cells, shas = planned(ended, "x74", 2)
    rcells, rshas = X.plan(2, models_dir=ended.models, spec=sp())
    assert cells == rcells and "end" not in rshas
    assert shas == dict(rshas, cross="x76_end_x74_r2", end="x74", reuses="x76_round_2", beside=None)
    assert (shas["family"], shas["request"], shas["pairs"]) == ("x76_round_h2h", "x76_r2", 4000)
    assert shas["cols"] == [S.PARENTS[s][1] for s in S.SEEDS]
    with pytest.raises(F.FinalsError, match="the x74 end cross at read round 2 IS round 2's cross"):
        X.plan_end("x74", 2, models_dir=ended.models, spec=sp(), rehearsal_pairs=4)


def test_at_an_odd_read_round_the_x74_end_cross_is_its_own_cross_never_a_round_cross(ended):
    """No round cross exists after an odd round, so nothing is reused: the read finals x X74's round-4 finals are
    planned (and would be played) under the end cross's own family and request."""
    for k in (1, 3):
        _work, cells, shas = planned(ended, "x74", k)
        assert [c[0] for c in cells[::3]] == x76_files(k) and len(cells) == 9
        assert (shas["cross"], shas["round"], shas["family"], shas["request"], shas["reuses"], shas["pairs"]) == (
            f"x76_end_x74_r{k}", k, "x76_end_x74_h2h", f"x76_end_x74_r{k}", None, 4000)
        assert shas["cols"] == [S.PARENTS[s][1] for s in S.SEEDS]
        assert X._registered(shas, spec=sp()) == (4000, "x76_end_x74_h2h", f"x76_end_x74_r{k}")
        with pytest.raises(F.FinalsError, match=f"X76 plays no cross after round {k}"):
            X.plan(k, models_dir=ended.models, spec=sp())


def test_the_end_plan_refuses_what_is_not_registered_or_does_not_verify(ended):
    kw = dict(models_dir=ended.models, spec=sp())
    for end, k, why in (("x67", 1, r"not one of \['c0', 'swap', 'x74'\]"), ("x74", 0, r"round 0 is not one of 1\.\.8"),
                        ("c0", 9, r"round 9 is not one of 1\.\.8"), ("swap", 5, "r5: no finals.json"),
                        ("c0", 8, "r8: no finals.json"), ("x72", 1, "not one of"), ("x76", 1, "not one of")):
        with pytest.raises(F.FinalsError, match=why):
            X.plan_end(end, k, **kw)
    with pytest.raises(F.FinalsError, match=r"not one of \['c0', 'swap', 'x72'\]"):  # X74 has no cross against itself
        X.plan_end("x74", 1, models_dir=ended.models, spec=S74.x74_spec())
    with pytest.raises(F.FinalsError, match=r"round 5 is not one of 1\.\.4"):       # X74's read round ends at 4
        X.plan_end("c0", 5, models_dir=ended.models, spec=S74.x74_spec())
    (ended.models / F.SWAP[7342][0] / "final_model.zip").write_bytes(b"moved")
    with pytest.raises(F.FinalsError, match="rb_x35_ce3dswap_s7322: final_model.zip has sha256"):
        X.plan_end("swap", 4, **kw)
    X.plan_end("x74", 4, **kw)                                       # the x74 end cross reads no banked swap file


# ---------------------------------------------------------------------------------------------------- the reports
@pytest.mark.parametrize("end", ["x74", "swap"])
def test_a_nine_cell_report_is_x70s_rect_stat_on_the_matrix_and_never_a_verdict(ended, end):
    work, _cells, shas = planned(ended, end, 4)
    play(ended.ledger, shas, NINE)
    rec = X.read(work, ended.ledger, spec=sp())
    rep = json.loads((work / "report.json").read_text())
    m = [[BANKED[3 * i + j]["score_pp"] for j in range(3)] for i in range(3)]
    x70 = X.x70_rule()
    want = x70["rect_stat"](m, cv=x70["cell_var"](4000))
    assert rep["matrix_pp"] == m and rep["interval90_pp"] == want["interval90_pp"] and rep["cell_var_pp2"] == 0.3125
    assert rep["delta_hat_pp"] == want["delta_hat_pp"] and rep["shape"] == [3, 3]
    assert (rep["decides"], rep["read"], rep["inconclusive"], rep["read_round"], rep["end"], rep["beside"]) == (
        "nothing", True, [], 4, end, None)
    assert (rep["cross"], rep["family"], rep["request"]) == (f"x76_end_{end}_r4", f"x76_end_{end}_h2h",
                                                             f"x76_end_{end}_r4")
    assert not {"outcome", "class", "reading", "h_pp", "next"} & set(rep)
    assert {p.name for p in work.iterdir()} == {"cells_plan.json", "shas.json", "cells.json", "report.json",
                                                "read.json"}
    assert rec["outcome"] == "REPORTED" and "decide" not in rec
    said = []
    assert X._report(rec, said.append, spec=sp()) == X.EXIT_OK and len(said) == 2
    assert said[1].startswith("[x76 cross] D = ") and "no class" in said[1]


def test_the_c0_report_is_the_same_statistic_as_x72s_on_the_same_cells(ended):
    """CE-3d's 24 banked pentanomials read as X76's C0 end cross: X70's ``rect_stat`` gives the banked interval."""
    work, _cells, shas = planned(ended, "c0", 4)
    play(ended.ledger, shas, CE3D_CELLS)
    rec = X.read(work, ended.ledger, spec=sp())
    rep = json.loads((work / "report.json").read_text())
    assert rep["matrix_pp"] == CE3D_H and rep["shape"] == [3, 8] and rep["cell_var_pp2"] == 1.25 and rep["pairs"] == 1000
    assert rep["interval90_pp"] == pytest.approx(CE3D_V["interval90_pp"], abs=1e-12) and rep["beside"] is None
    said = []
    assert X._report(rec, said.append, spec=sp()) == X.EXIT_OK and len(said) == 2 and "beside" not in said[1]


def test_a_missing_cell_is_inconclusive_with_no_statistic(ended):
    work, _cells, shas = planned(ended, "swap", 3)
    play(ended.ledger, shas, NINE, skip=(8,))
    rec = X.read(work, ended.ledger, spec=sp())
    rep = json.loads((work / "report.json").read_text())
    assert rec["outcome"] == "INCONCLUSIVE" and rep["read"] is False and "missing cell" in rep["inconclusive"][0]
    assert not {"matrix_pp", "delta_hat_pp", "interval90_pp"} & set(rep) and not (work / "h.json").exists()
    assert X._report(rec, lambda _m: None, spec=sp()) == X.EXIT_INCONCLUSIVE


def test_x72s_and_x74s_readers_refuse_an_x76_end_work_dir_and_x76s_refuses_theirs(ended):
    for end in ("x74", "swap", "c0"):
        work, _cells, shas = planned(ended, end, 4)
        for theirs in (None, S74.x74_spec()):                        # X72's defaults, then X74's
            with pytest.raises(X.CrossRefused) as exc:
                X.read(work, ended.ledger, spec=theirs)
            assert exc.value.code == X.EXIT_REFUSED and {p.name for p in work.iterdir()} == {"cells_plan.json",
                                                                                             "shas.json"}
        for edit in ({"family": f"x74_end_{end}_h2h"}, {"request": f"x74_end_{end}_r4"}, {"pairs": 2000},
                     {"end": "x67"}, {"end": "x72"}):
            (work / "shas.json").write_text(json.dumps(dict(shas, **edit)))
            with pytest.raises(X.CrossRefused) as exc:
                X.read(work, ended.ledger, spec=sp())
            assert exc.value.code == X.EXIT_REFUSED
    for end in ("swap", "c0"):                                       # REAL X72 and X74 end plans under X76's reader
        for tag, theirs in (("x72", None), ("x74", S74.x74_spec())):
            cells, old = X.plan_end(end, 4, models_dir=ended.models, spec=theirs)
            X.write_plan(ended.tmp / f"{tag}_{end}", cells, old)
            with pytest.raises(X.CrossRefused) as exc:
                X.read(ended.tmp / f"{tag}_{end}", ended.ledger, spec=sp())
            assert exc.value.code == X.EXIT_REFUSED and old["family"] == f"{tag}_end_{end}_h2h"


# ----------------------------------------------------------------------------------------------------- the driver
def test_drive_plays_the_swap_end_cross_at_the_pin_in_x76s_own_family_and_reports_once(ended):
    work, pin = ended.tmp / "work", ended.tmp / "pin"
    run = Runner(ended.ledger, NINE)
    assert X.drive(4, pin, work, "cuda", end="swap", run=run, **ended.kw) == X.EXIT_OK
    argvs = [c[0] for c in run.calls]
    assert [a[0] for a in argvs] == ["git", "git", "PY", str(repo_path("scripts", "ops", "gpu_lock.sh"))]
    shas = json.loads((work / "shas.json").read_text())
    reg, played = argvs[2], argvs[3]
    assert reg[reg.index("--id") + 1] == "x76_end_swap_h2h" and reg[reg.index("--commit") + 1] == X.PLAY_PIN
    assert reg[reg.index("--rule") + 1] == X.family_rule(shas, spec=sp()) != X.family_rule_of(sp())
    assert played == X.venue_argv(X.play_argv("PY", work, shas, "cuda", ended.ledger, spec=sp()), "cuda", "")
    assert [played[played.index(f) + 1] for f in ("--pairs", "--batch-pairs", "--seed", "--family", "--request",
                                                  "--label", "--purpose", "--oracle-reveal-mode", "--device")] == [
        "4000", "500", "0", "x76_end_swap_h2h", "x76_end_swap_r4", "x76_swap_dose", "ab", "off", "cuda"]
    assert all(kw["cwd"] == str(pin) and kw["env"]["PYTHONPATH"] == str(pin / "src") for _a, kw in run.calls[2:])
    log = (work / "run.log").read_text()
    assert "[x76 cross] x76_end_swap_r4 (REPORTED, decides nothing): 9 cells x 4000 pairs on cuda" in log
    assert "[x76 cross] D = " in log and "x72 cross" not in log and "x74 cross" not in log and not (work / "h.json").exists()
    again = Runner(ended.ledger, NINE)
    assert X.drive(4, pin, work, "cuda", end="swap", run=again, **ended.kw) == X.EXIT_HOLD and again.calls == []


def test_drive_plays_the_c0_end_cross_with_a_thousand_pairs_a_cell(ended):
    work = ended.tmp / "work"
    run = Runner(ended.ledger, CE3D_CELLS)
    assert X.drive(3, ended.tmp / "pin", work, "cuda", end="c0", run=run, **ended.kw) == X.EXIT_OK
    played = run.calls[3][0]
    assert [played[played.index(f) + 1] for f in ("--pairs", "--batch-pairs", "--family", "--request")] == [
        "1000", "500", "x76_end_c0_h2h", "x76_end_c0_r3"]
    assert len(json.loads((work / "cells_plan.json").read_text())) == 24
    assert json.loads((work / "report.json").read_text())["delta_hat_pp"] == pytest.approx(CE3D_V["delta_hat_pp"])


def test_drive_at_read_round_two_reads_round_twos_cross_and_never_plays(ended):
    work, pin = ended.tmp / "work", ended.tmp / "pin"
    run = Runner(ended.ledger, NINE)
    assert X.drive(2, pin, work, "cuda", end="x74", run=run, **ended.kw) == X.EXIT_ROWS   # round 2 was not played
    log = (work / "run.log").read_text()
    assert run.calls == [] and "it is round 2's cross, which `drive --round 2` plays and this never replays" in log
    assert X.drive(2, pin, ended.tmp / "r2", "cuda", run=Runner(ended.ledger, NINE), **ended.kw) == X.EXIT_OK
    assert X.drive(2, pin, work, "cuda", end="x74", run=run, **ended.kw) == X.EXIT_OK and run.calls == []
    rep = json.loads((work / "report.json").read_text())
    assert rep["matrix_pp"] == json.loads((ended.tmp / "r2" / "h.json").read_text())["h_pp"]
    assert (rep["reuses"], rep["family"], rep["request"], rep["cross"]) == ("x76_round_2", "x76_round_h2h", "x76_r2",
                                                                            "x76_end_x74_r2")
    assert "[x76 cross] end cross 'x74' at read round 2 IS round 2's cross" in (work / "run.log").read_text()
    # the swap end cross at read round 2, and the x74 one at read round 1, are NOT a round cross: they are played
    for end, k in (("swap", 2), ("x74", 1)):
        played = Runner(ended.ledger, NINE)
        assert X.drive(k, pin, ended.tmp / f"{end}{k}", "cuda", end=end, run=played, **ended.kw) == X.EXIT_OK
        assert len(played.calls) == 4
        argv = played.calls[3][0]
        assert argv[argv.index("--request") + 1] == f"x76_end_{end}_r{k}"


def test_the_x76_cli_plans_each_end_cross_and_refuses_round_nine(ended, capsys):
    args = ["--models-dir", str(ended.models), "--ledger-root", str(ended.ledger)]
    for end, n, pairs in (("x74", 9, 4000), ("swap", 9, 4000), ("c0", 24, 1000)):
        w = ended.tmp / f"cli_{end}"
        assert CLI.main(["plan", "--end", end, "--round", "4", "--work-dir", str(w), *args]) == 0
        assert capsys.readouterr().out == f"{n} cells planned in {w} x {pairs} pairs: x76_end_{end}_r4\n"
    assert CLI.main(["plan", "--end", "x74", "--round", "2", "--work-dir", str(ended.tmp / "two"), *args]) == 0
    assert "x76_end_x74_r2 IS x76_round_2 (request x76_r2); nothing to play" in capsys.readouterr().out
    assert CLI.main(["plan", "--end", "x74", "--round", "3", "--work-dir", str(ended.tmp / "three"), *args]) == 0
    assert capsys.readouterr().out.endswith("x 4000 pairs: x76_end_x74_r3\n")
    assert CLI.main(["plan", "--end", "c0", "--round", "5", "--work-dir", str(ended.tmp / "five"), *args]) == 3
    assert "r5: no finals.json" in capsys.readouterr().err
    assert CLI.main(["plan", "--end", "c0", "--round", "9", "--work-dir", str(ended.tmp / "nine"), *args]) == 3
    assert "round 9 is not one of 1..8" in capsys.readouterr().err


# ------------------------------------------------------------------------------------------------ a late read round
def test_at_read_round_eight_the_three_end_crosses_are_round_eights_finals_against_the_same_columns(ended):
    for k in range(5, 9):
        train_round(ended.models, k)
        F.archive(k, models_dir=ended.models, spec=sp())
    rows = [f.sha256 for f in F.load_round(8, models_dir=ended.models, spec=sp())]
    for end, n, pairs in (("x74", 9, 4000), ("swap", 9, 4000), ("c0", 24, 1000)):
        _work, cells, shas = planned(ended, end, 8)
        assert len(cells) == n and [c[0] for c in cells[::n // 3]] == x76_files(8)
        assert (shas["cross"], shas["round"], shas["pairs"], shas["family"], shas["request"], shas["reuses"]) == (
            f"x76_end_{end}_r8", 8, pairs, f"x76_end_{end}_h2h", f"x76_end_{end}_r8", None)
        assert shas["rows"] == rows and shas["row_steps"] == [620_014_170] * 3
        assert X._registered(shas, spec=sp()) == (pairs, f"x76_end_{end}_h2h", f"x76_end_{end}_r8")
    _work, _cells, x74 = planned(ended, "x74", 8)
    assert x74["cols"] == [S.PARENTS[s][1] for s in S.SEEDS]
