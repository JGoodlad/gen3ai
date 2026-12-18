"""X77's round cross (``main.x77.cross``, X72's code under X77's spec): a look after every SECOND round, round k's
archive copies (rows) against round (k-2)'s (columns; round 0 = X76's round-8 archive copies) for k = 2, 4, 6, 8, an
odd round refused, X77's family, request and label, the frozen ``x77_rule.py`` on the ``h.json`` the reader writes,
and the refusals that keep X72's, X74's, X76's and X77's crosses apart. Synthetic finals and a synthetic ledger; the
driver's commands are recorded, never run."""
from __future__ import annotations

import json
import re
import subprocess
import sys
from pathlib import Path
from types import SimpleNamespace

import pytest

from agents.training import eval_ledger as L
from agents.training.eval_ledger import schema as S_
from agents.training.eval_ledger import testkit as K
from main.x72 import cross as X
from main.x72 import finals as F
from main.x72.cross_test import BANKED
from main.x74 import cross as CLI74
from main.x74 import spec as S74
from main.x74.finals_test import train_round as train_x74_round
from main.x76 import cross as CLI76
from main.x76 import spec as S76
from main.x77 import cross as CLI
from main.x77 import spec as S
from main.x77.finals_test import DIR, X76_R8_STEP, train_round, world, x74_world, x76_world  # noqa: F401  (fixtures)

RULE = DIR / "x77_rule.py"


def sp():
    return S.x77_spec()


def play(ledger: Path, shas, *, skip=(), edit=None) -> None:
    """Record the cross's rows under X77's family (one row a cell, cell ``n`` = the ``n``-th banked X70 cell)."""
    w = L.LedgerWriter(ledger, producer="h2h")
    w.register_family(shas["family"], decision_kind="ab_verdict", protocol=X.PROTOCOL, commit=X.PLAY_PIN,
                      rule=X.family_rule(shas, spec=sp()))
    req = w.open_request(shas["request"], kind="adhoc", purpose="ab", family=shas["family"])
    n = 0
    for r in shas["rows"]:
        for c in shas["cols"]:
            if n not in skip:
                row = K.make_row(w.next_row_id(), request=req, batch=0, pc=BANKED[n]["pairs"], p=r, o=c,
                                 purpose="ab", schedule_key=f"h2h:{r}:{c}", ts=S_.utc_now())
                row["commit"] = X.PLAY_PIN
                row["compute"].update(device="cuda", backend="graph")
                if edit is not None:
                    edit(n, row)
                claim = w.claim(req["request_id"], batch=0, player=r, opponent=c,
                                regime_id=row["regime"]["regime_id"], expected_wall_s=10)
                w.append_row(row, claim)
            n += 1
    w.close()


def archive_to(models: Path, last: int, first: int = 1) -> None:
    """Train and archive X77's rounds ``first``..``last`` (a restart overwrites the run dir's final each round)."""
    for k in range(first, last + 1):
        train_round(models, k)
        F.archive(k, models_dir=models, spec=sp())


@pytest.fixture()
def planned(world, tmp_path):  # noqa: F811
    """X77's rounds 1 and 2 archived and round 2's cross (its FIRST look) planned: ``(work dir, ledger root, shas,
    models)``."""
    models, _root = world
    archive_to(models, 2)
    work = tmp_path / "work"
    cells, shas = X.plan(2, models_dir=models, spec=sp())
    X.write_plan(work, cells, shas)
    return work, tmp_path / "ledger", shas, models


def test_round_twos_cross_is_x77s_round_two_against_x76s_round_eight_copies_rows_outer(planned):
    work, _ledger, shas, models = planned
    x77 = F.archive_root(spec=sp()) / "r2"
    x76 = F.archive_root(spec=S76.x76_spec()) / "r8"
    cells = json.loads((work / "cells_plan.json").read_text())
    rows = [str(x77 / f"rb_x77_swapdose_s{s}" / "final_model.zip") for s in S.SEEDS]
    cols = [str(x76 / f"rb_x76_swapdose_s{s}" / "final_model.zip") for s in S76.SEEDS]
    assert cells == [[r, c] for r in rows for c in cols]
    assert shas["cols"] == [S.PARENTS[s][1] for s in S.SEEDS]
    assert (shas["cross"], shas["round"], shas["pairs"], shas["batch_pairs"]) == ("x77_round_2", 2, 4000, 500)
    assert (shas["family"], shas["request"], shas["rehearsal"], shas["play_pin"]) == (
        "x77_round_h2h", "x77_r2", False, X.PLAY_PIN)
    assert shas["row_runs"] == [f"rb_x77_swapdose_s{s}" for s in S.SEEDS]
    assert shas["col_runs"] == [f"rb_x76_swapdose_s{s}" for s in S76.SEEDS]
    assert shas["row_seeds"] == shas["col_seeds"] == list(S.SEEDS)
    assert shas["row_steps"] == [660_014_170] * 3 and shas["col_steps"] == [X76_R8_STEP[s] for s in S76.SEEDS]
    # round 1's archive copies are no part of it: the cross skips them
    r1 = {f.sha256 for f in F.load_round(1, models_dir=models, spec=sp())}
    assert r1.isdisjoint(shas["rows"] + shas["cols"])


def test_round_four_is_x77s_round_four_against_its_round_two(planned):
    _work, _ledger, r2, models = planned
    archive_to(models, 4, first=3)
    _cells, shas = X.plan(4, models_dir=models, spec=sp())
    assert shas["cols"] == r2["rows"] and shas["request"] == "x77_r4" and shas["col_runs"] == r2["row_runs"]
    assert shas["row_steps"] == [700_014_170] * 3 and shas["col_steps"] == [660_014_170] * 3


def test_round_eight_is_x77s_round_eight_against_its_round_six_and_round_nine_is_refused(planned):
    r2_work, _ledger, _r2, models = planned
    archive_to(models, 8, first=3)
    cells, shas = X.plan(8, models_dir=models, spec=sp())
    root = F.archive_root(spec=sp())
    rows = [str(root / "r8" / f"rb_x77_swapdose_s{s}" / "final_model.zip") for s in S.SEEDS]
    cols = [str(root / "r6" / f"rb_x77_swapdose_s{s}" / "final_model.zip") for s in S.SEEDS]
    assert cells == [[r, c] for r in rows for c in cols] and len(cells) == 9
    assert (shas["cross"], shas["round"], shas["pairs"], shas["family"], shas["request"]) == (
        "x77_round_8", 8, 4000, "x77_round_h2h", "x77_r8")
    assert shas["row_steps"] == [780_014_170] * 3 and shas["col_steps"] == [740_014_170] * 3
    assert shas["rows"] == [f.sha256 for f in F.load_round(8, models_dir=models, spec=sp())]
    assert shas["cols"] == [f.sha256 for f in F.load_round(6, models_dir=models, spec=sp())]
    assert X.request(8, spec=sp()) == "x77_r8" and X._registered(shas, spec=sp()) == (4000, "x77_round_h2h", "x77_r8")
    assert [X.plan(k, models_dir=models, spec=sp())[1]["request"] for k in (2, 4, 6, 8)] == [
        "x77_r2", "x77_r4", "x77_r6", "x77_r8"]
    with pytest.raises(F.FinalsError, match=r"round 9 is not one of 1\.\.8"):
        X.plan(9, models_dir=models, spec=sp())
    with pytest.raises(F.FinalsError, match=r"round 9 is not one of 1\.\.8"):
        X.request(9, spec=sp())
    work = r2_work.parent / "nine"
    assert CLI.main(["plan", "--round", "9", "--work-dir", str(work), "--models-dir", str(models)]) == 3
    assert not work.exists()
    # X76's crosses still end at round 8, X74's and X72's at round 4
    with pytest.raises(F.FinalsError, match=r"round 9 is not one of 1\.\.8"):
        X.plan(9, models_dir=models, spec=S76.x76_spec())
    for other in (S74.x74_spec(), None):
        with pytest.raises(F.FinalsError, match=r"round 5 is not one of 1\.\.4"):
            X.plan(5, models_dir=models, spec=other)
        with pytest.raises(F.FinalsError, match=r"round 5 is not one of 1\.\.4"):
            X.request(5, spec=other)


# --------------------------------------------------------------------------------- a look is every second round
ODD = "X77 plays no cross after round {k}: a look is every 2 rounds"


def test_an_odd_round_has_no_cross_although_both_its_rounds_are_archived(planned, capsys):
    work, ledger, _shas, models = planned
    archive_to(models, 8, first=3)                      # every round archived and verified: the refusal is the rule's
    for k in (1, 3, 5, 7):
        assert X.no_look(k, sp()) == ODD.format(k=k)
        for call in (lambda: X.plan(k, models_dir=models, spec=sp()), lambda: X.request(k, spec=sp()),
                     lambda: X.check_look(k, spec=sp())):
            with pytest.raises(F.FinalsError, match=re.escape(ODD.format(k=k))):
                call()
        other = work.parent / f"odd{k}"
        assert CLI.main(["plan", "--round", str(k), "--work-dir", str(other), "--models-dir", str(models)]) == 3
        assert f"REFUSED (exit 3): {ODD.format(k=k)}" in capsys.readouterr().err and not other.exists()
    assert [X.no_look(k, sp()) for k in (2, 4, 6, 8)] == [None] * 4
    assert (sp().cross_back, S.CROSS_BACK) == (2, 2)


def test_the_read_refuses_a_plan_of_an_odd_round_and_writes_nothing(planned, capsys):
    work, ledger, shas, _models = planned
    play(ledger, shas)
    odd = work.parent / "odd"
    X.write_plan(odd, [], dict(shas, round=1, cross="x77_round_1", request="x77_r1"))
    with pytest.raises(X.CrossRefused, match=re.escape(ODD.format(k=1))) as exc:
        X.read(odd, ledger, spec=sp())
    assert exc.value.code == X.EXIT_REFUSED
    assert CLI.main(["read", "--work-dir", str(odd), "--ledger-root", str(ledger)]) == X.EXIT_REFUSED
    assert ODD.format(k=1) in capsys.readouterr().err
    assert {q.name for q in odd.iterdir()} == {"cells_plan.json", "shas.json"}


def test_drive_refuses_an_odd_round_before_any_command(planned, tmp_path):
    _work, ledger, _shas, models = planned
    archive_to(models, 3, first=3)
    run = Runner(ledger)
    work = tmp_path / "odd"
    kw = dict(ledger_root=ledger, models_dir=models, py="PY", cpus="5-7", run=run, spec=sp())
    assert X.drive(3, tmp_path / "pin", work, "cuda", **kw) == X.EXIT_REFUSED and run.calls == []
    assert f"[x77 cross] REFUSED (exit 3): {ODD.format(k=3)}" in (work / "run.log").read_text()
    assert {q.name for q in work.iterdir()} == {"run.log"}


def test_x76s_x74s_and_x72s_round_crosses_are_what_they_were(world):  # noqa: F811
    """The look interval and the columns are each registration's own. X76 keeps ``cross_back`` 2 and its columns two
    rounds back (round 0 = X74's round 4), on the very archive X77's round 0 is read from; X74's and X72's specs
    keep ``cross_back`` 1, every round has a cross, and each registered rule text is the one its family carries."""
    models, _root = world
    x76, x74 = S76.x76_spec(), S74.x74_spec()
    assert (x76.cross_back, x74.cross_back, F.x72_spec().cross_back) == (2, 1, 1)
    assert [X.no_look(k, x76) is None for k in range(1, 9)] == [False, True] * 4
    for k in (2, 4, 6, 8):                               # X76's rounds 1..8 are archived in X77's world
        _cells, shas = X.plan(k, models_dir=models, spec=x76)
        assert (shas["request"], shas["family"], shas["round"]) == (f"x76_r{k}", "x76_round_h2h", k)
        assert shas["rows"] == [f.sha256 for f in F.load_round(k, models_dir=models, spec=x76)]
        assert shas["cols"] == [f.sha256 for f in F.load_round(k - 2, models_dir=models, spec=x76)]
    assert X.plan(2, models_dir=models, spec=x76)[1]["col_runs"] == [f"rb_x74_swapdose_s{s}" for s in S74.SEEDS]
    # X76's round 8 cross's ROWS are the files X77's first look has as COLUMNS
    archive_to(models, 2)
    assert X.plan(2, models_dir=models, spec=sp())[1]["cols"] == X.plan(8, models_dir=models, spec=x76)[1]["rows"]
    assert [X.no_look(k, other) for other in (x74, None) for k in (1, 2, 3, 4)] == [None] * 8
    for k in (1, 2, 3):
        train_x74_round(models, k)
        F.archive(k, models_dir=models, spec=x74)
    for k in (1, 2, 3):
        _cells, shas = X.plan(k, models_dir=models, spec=x74)
        assert shas["request"] == f"x74_r{k}" and shas["round"] == k
        assert shas["rows"] == [f.sha256 for f in F.load_round(k, models_dir=models, spec=x74)]
        assert shas["cols"] == [f.sha256 for f in F.load_round(k - 1, models_dir=models, spec=x74)]
    assert X.family_rule_of(x74) == (f"{S74.PREREG} §5-§6: round-k finals x round-(k-1) finals, 9 cells x 4,000 "
                                     f"mirrored pairs, one look a round; x74_rule.py decide-round")
    assert X.family_rule_of(F.x72_spec()) == X.FAMILY_RULE == (
        f"{F.PREREG} §5-§6: round-k finals x round-(k-1) finals, 9 cells x 4,000 mirrored pairs, one look a round; "
        f"x72_rule.py decide-round")
    assert X.family_rule_of(x76) == (f"{S76.PREREG} §5-§6: round-k finals x round-(k-2) finals, 9 cells x 4,000 "
                                     f"mirrored pairs, one look every 2 rounds; x76_rule.py decide-round")
    assert X.family_rule_of(sp()) == (f"{S.PREREG} §5-§6: round-k finals x round-(k-2) finals, 9 cells x 4,000 "
                                      f"mirrored pairs, one look every 2 rounds; x77_rule.py decide-round")


def test_the_plan_refuses_an_unarchived_round_and_round_zero(world, tmp_path):  # noqa: F811
    models, _root = world
    with pytest.raises(F.FinalsError, match="rb_x77_swapdose_s7391 r2: no finals.json .* main.x77.finals archive"):
        X.plan(2, models_dir=models, spec=sp())
    archive_to(models, 3)                                # round 4's columns are archived, its rows are not
    with pytest.raises(F.FinalsError, match="rb_x77_swapdose_s7391 r4: no finals.json"):
        X.plan(4, models_dir=models, spec=sp())
    with pytest.raises(F.FinalsError, match=r"round 0 is not one of 1\.\.8"):
        X.plan(0, models_dir=models, spec=sp())
    with pytest.raises(F.FinalsError, match="rb_x77_swapdose_s7391 r4: no finals.json"):
        X.plan_end("swap", 4, models_dir=models, spec=sp())


def test_the_read_writes_h_json_that_the_frozen_x77_rule_decides(planned):
    work, ledger, shas, _models = planned
    play(ledger, shas)
    rec = X.read(work, ledger, spec=sp())
    h = json.loads((work / "h.json").read_text())
    assert h["h_pp"] == [[BANKED[3 * i + j]["score_pp"] for j in range(3)] for i in range(3)]
    assert (rec["outcome"], h["family"], h["request"]) == ("READ", "x77_round_h2h", "x77_r2")
    assert rec["decide"] == f"python {S.RULE_FILE} decide-round 2 {work / 'h.json'}"
    out = subprocess.run([sys.executable, str(RULE), "decide-round", "2", str(work / "h.json")], capture_output=True,
                         text=True, check=True)
    got = json.loads(out.stdout)
    assert got["outcome"] in ("GAIN", "FLAT", "LOSS") and got["target_step"] == 660_000_170 and "next" in got


def test_a_missing_cell_is_inconclusive_and_the_frozen_x77_rule_holds(planned):
    work, ledger, shas, _models = planned
    play(ledger, shas, skip=(4,))
    rec = X.read(work, ledger, spec=sp())
    assert rec["outcome"] == "INCONCLUSIVE" and json.loads((work / "h.json").read_text())["h_pp"] == []
    held = json.loads(subprocess.run([sys.executable, str(RULE), "decide-round", "2", str(work / "h.json")],
                                     capture_output=True, text=True, check=True).stdout)
    assert (held["outcome"], held["next"]["action"]) == ("INCONCLUSIVE", "HOLD")


def test_x72s_x74s_and_x76s_readers_refuse_an_x77_work_dir_and_x77s_refuses_theirs(planned, tmp_path):
    work, ledger, shas, models = planned
    play(ledger, shas)
    for theirs in (None, S74.x74_spec(), S76.x76_spec()):            # X72's defaults, then X74's, then X76's
        with pytest.raises(X.CrossRefused) as exc:
            X.read(work, ledger, spec=theirs)
        assert exc.value.code == X.EXIT_REFUSED and not (work / "h.json").exists()
    for tag in ("x72", "x74", "x76"):
        old = dict(shas, family=f"{tag}_round_h2h", request=f"{tag}_r2", cross=f"{tag}_round_2")
        other = tmp_path / f"{tag}_work"
        X.write_plan(other, [], old)
        with pytest.raises(X.CrossRefused) as exc:
            X.read(other, ledger, spec=sp())
        assert exc.value.code == X.EXIT_REFUSED
    reh = dict(shas, rehearsal=True, family="x76_rehearsal_h2h", request="x76_rehearsal_r2", pairs=2)
    X.write_plan(tmp_path / "reh", [], reh)
    with pytest.raises(X.CrossRefused, match="not X77's x77_rehearsal_h2h"):
        X.read(tmp_path / "reh", ledger, spec=sp())
    # a REAL X76 plan (its round 8: the look whose rows are X77's round 0) under X77's reader, in a fresh work dir
    cells, real = X.plan(8, models_dir=models, spec=S76.x76_spec())
    X.write_plan(tmp_path / "x76_r8", cells, real)
    with pytest.raises(X.CrossRefused) as exc:
        X.read(tmp_path / "x76_r8", ledger, spec=sp())
    assert exc.value.code == X.EXIT_REFUSED and (real["family"], real["request"]) == ("x76_round_h2h", "x76_r8")
    assert {q.name for q in (tmp_path / "x76_r8").iterdir()} == {"cells_plan.json", "shas.json"}


class Runner:
    """``subprocess.run`` recorded: git answers the play pin, ``family-register`` registers in the test's ledger, the
    play records X77's rows."""

    def __init__(self, ledger: Path):
        self.ledger, self.calls = ledger, []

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
        play(self.ledger, shas)
        return SimpleNamespace(returncode=0)


def test_drive_registers_x77s_family_plays_under_x77s_label_and_reads_once(world, tmp_path):  # noqa: F811
    models, _root = world
    archive_to(models, 2)
    work, pin, ledger = tmp_path / "work", tmp_path / "pin", tmp_path / "ledger"
    run = Runner(ledger)
    kw = dict(ledger_root=ledger, models_dir=models, py="PY", cpus="5-7", run=run, spec=sp())
    assert X.drive(2, pin, work, "cuda", **kw) == X.EXIT_OK
    reg = run.calls[2][0]
    assert reg[reg.index("--id") + 1] == "x77_round_h2h" and reg[reg.index("--rule") + 1] == X.family_rule_of(sp())
    played = run.calls[3][0]
    assert played[:2] == [str(repo_scripts("gpu_lock.sh")), str(repo_scripts("mem_cap.sh"))]
    for flag, want in (("--family", "x77_round_h2h"), ("--request", "x77_r2"), ("--label", "x77_swap_dose"),
                       ("--pairs", "4000"), ("--batch-pairs", "500"), ("--seed", "0"), ("--purpose", "ab"),
                       ("--oracle-reveal-mode", "off")):
        assert played[played.index(flag) + 1] == want, flag
    log = (work / "run.log").read_text()
    assert "[x77 cross] round 2: 9 cells x 4000 pairs on cuda" in log and "x77_rule.py decide-round 2" in log
    assert json.loads((work / "h.json").read_text())["request"] == "x77_r2"
    again = Runner(ledger)
    assert X.drive(2, pin, work, "cuda", **dict(kw, run=again)) == X.EXIT_HOLD and again.calls == []


def repo_scripts(name: str) -> Path:
    from utils.paths import repo_path

    return repo_path("scripts", "ops", name)


def test_the_x77_cli_plans_and_reads_x77s_cross_and_offers_only_x77s_end_crosses(planned, capsys):
    work, ledger, shas, models = planned
    other = work.parent / "w2"
    assert CLI.main(["plan", "--round", "2", "--work-dir", str(other), "--models-dir", str(models)]) == 0
    assert json.loads((other / "shas.json").read_text()) == shas
    play(ledger, shas)
    assert CLI.main(["read", "--work-dir", str(work), "--ledger-root", str(ledger)]) == X.EXIT_OK
    assert "[x77 cross] next: python " + S.RULE_FILE in capsys.readouterr().out
    with pytest.raises(SystemExit) as exc:
        CLI.main(["plan", "--round", "2", "--end", "x67", "--work-dir", str(other)])
    err = capsys.readouterr().err
    assert exc.value.code == 2 and "python -m main.x77.cross" in err and "'c0', 'swap', 'x76'" in err
    for old in ("x72", "x74", "x77"):                                # X77's CLI knows no cross against X72's or
        with pytest.raises(SystemExit):                              # X74's round 4, and none against itself
            CLI.main(["plan", "--round", "2", "--end", old, "--work-dir", str(other)])
    with pytest.raises(SystemExit):                                  # X76's CLI knows no cross against itself
        CLI76.main(["plan", "--round", "2", "--end", "x76", "--work-dir", str(other)])
    capsys.readouterr()
    # X72's, X74's and X76's CLIs on the same work dir: refused, nothing written
    assert X.main(["read", "--work-dir", str(work), "--ledger-root", str(ledger)]) == X.EXIT_REFUSED
    assert CLI74.main(["read", "--work-dir", str(work), "--ledger-root", str(ledger)]) == X.EXIT_REFUSED
    assert CLI76.main(["read", "--work-dir", str(work), "--ledger-root", str(ledger)]) == X.EXIT_REFUSED
    assert {q.name for q in work.iterdir()} == {"cells_plan.json", "shas.json", "cells.json", "h.json", "read.json"}
