"""X74's round cross (``main.x74.cross``, X72's code under X74's spec): round k's archive copies (rows) against round
k-1's (columns; round 0 = X72's round-4 archive copies), X74's family, request and label, the frozen ``x74_rule.py``
on the ``h.json`` the reader writes, and the refusals that keep X72's and X74's crosses apart. Synthetic finals and a
synthetic ledger; the driver's commands are recorded, never run."""
from __future__ import annotations

import json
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
from main.x74 import cross as CLI
from main.x74 import spec as S
from main.x74.finals_test import DIR, train_round, world  # noqa: F401  (world is a fixture)

RULE = DIR / "x74_rule.py"


def sp():
    return S.x74_spec()


def play(ledger: Path, shas, *, skip=(), edit=None) -> None:
    """Record the cross's rows under X74's family (one row a cell, cell ``n`` = the ``n``-th banked X70 cell)."""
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


@pytest.fixture()
def planned(world, tmp_path):  # noqa: F811
    """X74's round 1 archived and planned: ``(work dir, ledger root, shas, models)``."""
    models, _root = world
    train_round(models, 1)
    F.archive(1, models_dir=models, spec=sp())
    work = tmp_path / "work"
    cells, shas = X.plan(1, models_dir=models, spec=sp())
    X.write_plan(work, cells, shas)
    return work, tmp_path / "ledger", shas, models


def test_round_one_is_x74s_forks_against_x72s_round_four_copies_rows_outer(planned):
    work, _ledger, shas, models = planned
    x74 = F.archive_root(spec=sp()) / "r1"
    x72 = F.archive_root() / "r4"
    cells = json.loads((work / "cells_plan.json").read_text())
    rows = [str(x74 / f"rb_x74_swapdose_s{s}" / "final_model.zip") for s in S.SEEDS]
    cols = [str(x72 / f"rb_x72_swapplat_s{s}" / "final_model.zip") for s in F.SEEDS]
    assert cells == [[r, c] for r in rows for c in cols]
    assert shas["cols"] == [S.PARENTS[s][1] for s in S.SEEDS]
    assert (shas["cross"], shas["round"], shas["pairs"], shas["batch_pairs"]) == ("x74_round_1", 1, 4000, 500)
    assert (shas["family"], shas["request"], shas["rehearsal"], shas["play_pin"]) == (
        "x74_round_h2h", "x74_r1", False, X.PLAY_PIN)
    assert shas["row_runs"] == [f"rb_x74_swapdose_s{s}" for s in S.SEEDS]
    assert shas["col_runs"] == [f"rb_x72_swapplat_s{s}" for s in F.SEEDS]
    assert shas["row_seeds"] == shas["col_seeds"] == list(S.SEEDS)
    assert shas["row_steps"] == [400_014_170] * 3 and shas["col_steps"] == [380_014_439, 380_011_239, 380_012_738]


def test_round_two_is_x74s_round_two_against_its_round_one(planned):
    _work, _ledger, r1, models = planned
    train_round(models, 2)
    F.archive(2, models_dir=models, spec=sp())
    _cells, shas = X.plan(2, models_dir=models, spec=sp())
    assert shas["cols"] == r1["rows"] and shas["request"] == "x74_r2" and shas["col_runs"] == r1["row_runs"]


def test_the_plan_refuses_an_unarchived_round_and_x72s_files_under_x74s_names(world, tmp_path):  # noqa: F811
    models, _root = world
    with pytest.raises(F.FinalsError, match="rb_x74_swapdose_s7371 r1: no finals.json .* main.x74.finals archive"):
        X.plan(1, models_dir=models, spec=sp())
    with pytest.raises(F.FinalsError, match="round 0 is not one of 1..4"):
        X.plan(0, models_dir=models, spec=sp())
    with pytest.raises(F.FinalsError, match="rb_x74_swapdose_s7371 r1: no finals.json"):
        X.plan_end("swap", 1, models_dir=models, spec=sp())


def test_the_read_writes_h_json_that_the_frozen_x74_rule_decides(planned):
    work, ledger, shas, _models = planned
    play(ledger, shas)
    rec = X.read(work, ledger, spec=sp())
    h = json.loads((work / "h.json").read_text())
    assert h["h_pp"] == [[BANKED[3 * i + j]["score_pp"] for j in range(3)] for i in range(3)]
    assert (rec["outcome"], h["family"], h["request"]) == ("READ", "x74_round_h2h", "x74_r1")
    assert rec["decide"] == f"python {S.RULE_FILE} decide-round 1 {work / 'h.json'}"
    out = subprocess.run([sys.executable, str(RULE), "decide-round", "1", str(work / "h.json")], capture_output=True,
                         text=True, check=True)
    got = json.loads(out.stdout)
    assert got["outcome"] in ("GAIN", "FLAT", "LOSS") and got["target_step"] == 400_000_170 and "next" in got


def test_a_missing_cell_is_inconclusive_and_the_frozen_x74_rule_holds(planned):
    work, ledger, shas, _models = planned
    play(ledger, shas, skip=(4,))
    rec = X.read(work, ledger, spec=sp())
    assert rec["outcome"] == "INCONCLUSIVE" and json.loads((work / "h.json").read_text())["h_pp"] == []
    held = json.loads(subprocess.run([sys.executable, str(RULE), "decide-round", "1", str(work / "h.json")],
                                     capture_output=True, text=True, check=True).stdout)
    assert (held["outcome"], held["next"]["action"]) == ("INCONCLUSIVE", "HOLD")


def test_x72s_reader_refuses_an_x74_work_dir_and_x74s_refuses_an_x72_one(planned, tmp_path):
    work, ledger, shas, _models = planned
    play(ledger, shas)
    with pytest.raises(X.CrossRefused) as exc:
        X.read(work, ledger)                                         # X72's defaults
    assert exc.value.code == X.EXIT_REFUSED and not (work / "h.json").exists()
    x72 = dict(shas, family="x72_round_h2h", request="x72_r1", cross="x72_round_1")
    other = tmp_path / "x72_work"
    X.write_plan(other, [], x72)
    with pytest.raises(X.CrossRefused) as exc:
        X.read(other, ledger, spec=sp())
    assert exc.value.code == X.EXIT_REFUSED
    reh = dict(shas, rehearsal=True, family="x72_rehearsal_h2h", request="x72_rehearsal_r1", pairs=2)
    X.write_plan(tmp_path / "reh", [], reh)
    with pytest.raises(X.CrossRefused, match="not X74's x74_rehearsal_h2h"):
        X.read(tmp_path / "reh", ledger, spec=sp())


class Runner:
    """``subprocess.run`` recorded: git answers the play pin, ``family-register`` registers in the test's ledger, the
    play records X74's rows."""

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


def test_drive_registers_x74s_family_plays_under_x74s_label_and_reads_once(world, tmp_path):  # noqa: F811
    models, _root = world
    train_round(models, 1)
    F.archive(1, models_dir=models, spec=sp())
    work, pin, ledger = tmp_path / "work", tmp_path / "pin", tmp_path / "ledger"
    run = Runner(ledger)
    kw = dict(ledger_root=ledger, models_dir=models, py="PY", cpus="5-7", run=run, spec=sp())
    assert X.drive(1, pin, work, "cuda", **kw) == X.EXIT_OK
    reg = run.calls[2][0]
    assert reg[reg.index("--id") + 1] == "x74_round_h2h" and reg[reg.index("--rule") + 1] == X.family_rule_of(sp())
    played = run.calls[3][0]
    assert played[:2] == [str(repo_scripts("gpu_lock.sh")), str(repo_scripts("mem_cap.sh"))]
    for flag, want in (("--family", "x74_round_h2h"), ("--request", "x74_r1"), ("--label", "x74_swap_dose"),
                       ("--pairs", "4000"), ("--batch-pairs", "500"), ("--seed", "0"), ("--purpose", "ab"),
                       ("--oracle-reveal-mode", "off")):
        assert played[played.index(flag) + 1] == want, flag
    log = (work / "run.log").read_text()
    assert "[x74 cross] round 1: 9 cells x 4000 pairs on cuda" in log and "x74_rule.py decide-round 1" in log
    assert json.loads((work / "h.json").read_text())["request"] == "x74_r1"
    again = Runner(ledger)
    assert X.drive(1, pin, work, "cuda", **dict(kw, run=again)) == X.EXIT_HOLD and again.calls == []


def repo_scripts(name: str) -> Path:
    from utils.paths import repo_path

    return repo_path("scripts", "ops", name)


def test_the_x74_cli_plans_and_reads_x74s_cross_and_offers_only_x74s_end_crosses(planned, capsys):
    work, ledger, shas, models = planned
    other = work.parent / "w2"
    assert CLI.main(["plan", "--round", "1", "--work-dir", str(other), "--models-dir", str(models)]) == 0
    assert json.loads((other / "shas.json").read_text()) == shas
    play(ledger, shas)
    assert CLI.main(["read", "--work-dir", str(work), "--ledger-root", str(ledger)]) == X.EXIT_OK
    assert "[x74 cross] next: python " + S.RULE_FILE in capsys.readouterr().out
    with pytest.raises(SystemExit) as exc:
        CLI.main(["plan", "--round", "1", "--end", "x67", "--work-dir", str(other)])
    err = capsys.readouterr().err
    assert exc.value.code == 2 and "python -m main.x74.cross" in err and "'c0', 'swap', 'x72'" in err
    with pytest.raises(SystemExit):                                  # X72's CLI knows no cross against itself
        X.main(["plan", "--round", "1", "--end", "x72", "--work-dir", str(other)])
    # X72's CLI on the same work dir: refused, nothing written
    assert X.main(["read", "--work-dir", str(work), "--ledger-root", str(ledger)]) == X.EXIT_REFUSED
