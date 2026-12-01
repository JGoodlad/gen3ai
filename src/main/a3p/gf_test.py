"""G-F's cells file, load step, driver and reader (``main.a3p.gf``): the restated protocol against §15.5 and X72's
cross; the plan over a synthetic archive; the read against a real ledger with CE-3d's 24 banked cells (the same
3 x 8 geometry) as the arithmetic's reference; every INCONCLUSIVE and every refusal; the rule taking ``gf.json``;
the driver with a recorded runner. No game is played and nothing touches ``models/``."""
from __future__ import annotations

import dataclasses
import json
from pathlib import Path
from types import SimpleNamespace

import pytest

from agents.training import eval_ledger as L
from agents.training.eval_ledger import schema as S
from agents.training.eval_ledger import testkit as T
from main.a3p import decide as D
from main.a3p import gf as G
from main.a3p import units as U
from main.a3p.rule_test import C0, CLOSE, FLAT
from main.a3p.units_test import DIR, make_fork, world  # noqa: F401  (world is a fixture)
from main.x72 import cross as XC
from main.x72 import finals as XF
from main.x73 import cross as X73
from utils.paths import repo_path

CE3D = repo_path("designs/research_state/measurements/ce3d_magnet_screen_2026-11-11/record/deciding")
#: CE-3d's 24 banked deciding cells (three finals x the same eight C0 finals, 1,000 pairs): pentanomials, matrix
BANKED = [c["pairs"] for c in json.loads((CE3D / "cells.json").read_text())]
BANKED_H = json.loads((CE3D / "h.json").read_text())["h_pp"]
BANKED_V = json.loads((CE3D / "verdict.json").read_text())


@pytest.fixture()
def planned(world):  # noqa: F811
    """The cross planned in ``world``: ``.work``, ``.ledger``, ``.shas``, ``.cells``, ``.models``."""
    work = world.tmp / "work"
    cells, shas = G.plan(models_dir=world.models)
    XC.write_plan(work, cells, shas)
    return SimpleNamespace(work=work, ledger=world.tmp / "ledger", shas=shas, cells=cells, models=world.models,
                           doc=world.doc, tmp=world.tmp)


def register(ledger: Path, shas) -> L.LedgerWriter:
    w = L.LedgerWriter(ledger, producer="h2h")
    w.register_family(shas["family"], decision_kind="ab_verdict", protocol=G.PROTOCOL, commit=G.PLAY_PIN,
                      rule=G.family_rule(shas))
    return w


def play(ledger: Path, shas, *, cells=None, skip=(), edit=None, voided=None) -> None:
    """Record the cross's rows: one row a cell, cell ``n`` (rows outer) with pentanomial ``cells[n]`` (default: the
    ``n``-th banked CE-3d cell's). ``skip`` leaves cells out; ``voided[n]`` pairs of cell ``n`` are voided (two
    aborted games each); ``edit(n, row)`` changes a row before it is appended."""
    w = register(ledger, shas)
    req = w.open_request(shas["request"], kind="adhoc", purpose="ab", family=shas["family"])
    n = 0
    for r in shas["rows"]:
        for c in shas["cols"]:
            pc = (cells or {}).get(n) or BANKED[n]
            if n not in skip:
                v = (voided or {}).get(n, 0)
                row = T.make_row(w.next_row_id(), request=req, batch=0, pc=pc, p=r, o=c, purpose="ab", voided=v,
                                 aborted=2 * v, schedule_key=f"h2h:{r}:{c}", ts=S.utc_now())
                row["commit"] = G.PLAY_PIN
                row["compute"].update(device="cuda", backend="graph")
                if edit is not None:
                    edit(n, row)
                assert L.validate_row(row) == []
                claim = w.claim(req["request_id"], batch=0, player=r, opponent=c,
                                regime_id=row["regime"]["regime_id"], expected_wall_s=10)
                w.append_row(row, claim)
            n += 1
    w.close()


# -------------------------------------------------------------------------------------- the restated protocol
def test_the_protocol_is_section_15_5s_and_x72s_cross_at_the_same_pin():
    text = " ".join((DIR / "PREREG.md").read_text().split())
    assert ("The three A3′ finals × the eight C0 finals, 1,000 mirrored pairs a cell (24 cells, 48,000 games), both "
            "greedy") in text
    assert (f"Venue: X70's, the play pin `{G.PLAY_PIN}` (it loads both a `9e97cad5` final and a `f4b25238` one: "
            "X70's `c0` cross; `f4b25238` cannot load an A3′ final), on the card or the CPU, one venue for the "
            "whole cross.") in text
    assert G.PLAY_PIN == XC.PLAY_PIN and G.VENUES is XC.VENUES and G.CrossRefused is XC.CrossRefused
    rule = U.rule()
    assert (G.PAIRS, G.BATCH_PAIRS, G.SCHEDULE_SEED, G.PROTOCOL) == (rule["GF_PAIRS"], XC.BATCH_PAIRS,
                                                                     XC.SCHEDULE_SEED, XC.PROTOCOL)
    assert (len(U.SEEDS), len(XF.C0)) == (3, rule["C0_FINALS"]) and list(XF.C0) == list(range(3501, 3509))
    assert (G.FAMILY, G.REQUEST, G.LABEL) == ("x35_a3p_gf_h2h", "x35_a3p_forks_vs_c0", "x35_a3p")
    assert len({G.FAMILY, G.REHEARSAL_FAMILY, "x35_a3_gf_h2h"}) == 3 and "§15.5" in G.FAMILY_RULE
    assert (G.EXIT_OK, G.EXIT_USAGE, G.EXIT_REFUSED, G.EXIT_PLAY, G.EXIT_HOLD, G.EXIT_INCONCLUSIVE, G.EXIT_ROWS) == (
        XC.EXIT_OK, XC.EXIT_USAGE, XC.EXIT_REFUSED, XC.EXIT_PLAY, XC.EXIT_HOLD, XC.EXIT_INCONCLUSIVE, XC.EXIT_ROWS)


def test_the_rows_are_read_under_the_terms_the_cells_are_read_under():
    import main.h2h.cross as HX

    assert dataclasses.replace(G.ROWS_READ, name=HX.FAMILY_READ_OFF.name) == HX.FAMILY_READ_OFF
    assert G.ROWS_READ.name == "main.a3p.gf.rows" != HX.FAMILY_READ_OFF.name
    assert G.ROWS_READ.regime.protocol == G.PROTOCOL


def test_the_play_argv_is_x72s_with_this_crosss_names(planned):
    mine = G.play_argv("PY", planned.work, planned.shas, "cuda", planned.ledger)
    theirs = XC.play_argv("PY", planned.work, dict(planned.shas, rehearsal=False), "cuda", planned.ledger)
    assert mine[mine.index("--label") + 1] == "x35_a3p" and theirs[theirs.index("--label") + 1] == XC.LABEL
    mine[mine.index("--label") + 1] = XC.LABEL
    assert mine == theirs
    assert mine[mine.index("--pairs") + 1] == "1000" and mine[mine.index("--batch-pairs") + 1] == "500"
    assert mine[mine.index("--family") + 1] == "x35_a3p_gf_h2h" and mine[mine.index("--oracle-reveal-mode") + 1] == "off"


# ------------------------------------------------------------------------------------------------------ the plan
def test_the_cells_file_is_the_three_forks_against_the_eight_c0_finals_rows_outer(planned):
    rows = [str(planned.models / f"rb_x35_a3p_s{s}" / "final_model.zip") for s in U.SEEDS]
    cols = [str(planned.models / f"rb_x35_c0_s{s}" / "final_model.zip") for s in range(3501, 3509)]
    assert planned.cells == [[r, c] for r in rows for c in cols] and len(planned.cells) == 24
    assert json.loads((planned.work / "cells_plan.json").read_text()) == planned.cells
    s = planned.shas
    assert (s["cross"], s["pairs"], s["batch_pairs"], s["family"], s["request"], s["rehearsal"], s["play_pin"]) == (
        "x35_a3p_gf", 1000, 500, "x35_a3p_gf_h2h", "x35_a3p_forks_vs_c0", False, G.PLAY_PIN)
    assert s["cols"] == list(XF.C0.values()) and s["col_seeds"] == list(range(3501, 3509))
    assert s["rows"] == [f.sha256 for f in U.forks(models_dir=planned.models)] and s["row_seeds"] == list(U.SEEDS)
    assert s["row_runs"] == [f"rb_x35_a3p_s{x}" for x in U.SEEDS] and s["row_files"] == rows
    assert s["cols"][:3] == [e["sha256"] for e in planned.doc["control_finals"]]


def test_the_plan_refuses_a_void_fork_a_moved_c0_final_and_a_list_that_disagrees(planned, monkeypatch):
    make_fork(planned.models, 3502, planned.doc, magnet_kl_coef=0.05)
    with pytest.raises(U.UnitsError, match=r"rb_x35_a3p_s3502: recorded magnet_kl_coef 0.05, not 0"):
        G.plan(models_dir=planned.models)
    make_fork(planned.models, 3502, planned.doc)
    z = planned.models / "rb_x35_c0_s3507" / "final_model.zip"
    keep = z.read_bytes()
    z.write_bytes(b"moved")
    with pytest.raises(U.UnitsError, match=r"rb_x35_c0_s3507: final_model.zip has sha256 .*the banked file moved"):
        G.plan(models_dir=planned.models)
    z.write_bytes(keep)
    (planned.models / "rb_x35_a3p_s3503" / "final_model.zip").write_bytes(b"c0 final 3506")
    with pytest.raises(U.UnitsError, match="names the same file twice"):
        G.plan(models_dir=planned.models)
    make_fork(planned.models, 3503, planned.doc)
    monkeypatch.setitem(XF.C0, 3502, XF.C0[3503])
    with pytest.raises(U.UnitsError):
        G.plan(models_dir=planned.models)
    for n in (0, 1000, 1001):
        with pytest.raises(U.UnitsError, match="--rehearsal-pairs"):
            G.plan(models_dir=planned.models, rehearsal_pairs=n)


def test_a_work_dir_belongs_to_one_cross(planned):
    XC.write_plan(planned.work, planned.cells, planned.shas)          # the same plan: fine
    make_fork(planned.models, 3501, planned.doc)
    (planned.models / "rb_x35_a3p_s3501" / "final_model.zip").write_bytes(b"retrained")
    cells, shas = G.plan(models_dir=planned.models)
    with pytest.raises(G.CrossRefused) as exc:
        XC.write_plan(planned.work, cells, shas)
    assert exc.value.code == G.EXIT_HOLD and json.loads((planned.work / "shas.json").read_text()) == planned.shas


# ------------------------------------------------------------------------------------------------------ the read
def test_the_read_scores_each_cell_and_the_rule_takes_gf_json(planned, tmp_path, capsys):
    play(planned.ledger, planned.shas)
    rec = G.read(planned.work, planned.ledger)
    gf = json.loads((planned.work / "gf.json").read_text())
    assert gf["h_pp"] == BANKED_H and (rec["outcome"], rec["inconclusive"], rec["n_cells_read"]) == ("READ", [], 24)
    assert gf["played_on"] == [{"device": "cuda", "backend": "graph", "rows": 24}]
    assert (gf["rows"], gf["cols"]) == ([f"rb_x35_a3p_s{s}" for s in U.SEEDS],
                                        [f"rb_x35_c0_s{s}" for s in range(3501, 3509)])
    assert [c["n_pairs"] for c in json.loads((planned.work / "cells.json").read_text())] == [1000] * 24
    # the statistic is the rule's own guard_f, and on CE-3d's banked cells it is CE-3d's banked interval
    rule = U.rule()
    assert gf["stat"] == json.loads(json.dumps(rule["guard_f"](BANKED_H))) and gf["rule"] == U.RULE_FILE
    assert gf["stat"]["interval90_pp"] == pytest.approx(BANKED_V["interval90_pp"], abs=1e-9)
    assert gf["stat"]["holds"] and not gf["stat"]["fail"] and round(gf["stat"]["d_pp"], 2) == 3.97
    assert G._report(rec, lambda _m: None) == G.EXIT_OK
    assert json.loads((planned.work / "read.json").read_text())["decide"] == (
        f"python -m main.a3p.decide <eprime.json> {planned.work / 'gf.json'} --out <verdict.json>")
    # the registered verb, on the file the reader wrote
    e = tmp_path / "eprime.json"
    for a3p, cls in ((CLOSE, "ROBUSTNESS-GAIN"), (FLAT, "NO-FALL")):
        e.write_text(json.dumps({"units": rule["_units"](a3p, C0)}))
        assert D.main([str(e), str(planned.work / "gf.json")]) == 0
        assert json.loads(capsys.readouterr().out)["outcome"] == cls


@pytest.mark.parametrize("kw, why", [
    ({"skip": (4,)}, "missing cell"),
    ({"skip": tuple(range(1, 24))}, "missing cell"),
    ({"cells": {4: [BANKED[4][0], BANKED[4][1], BANKED[4][2] - 1, BANKED[4][3], BANKED[4][4]]}},
     "999 completed pairs < 1000"),
    ({"cells": {4: [BANKED[4][0], BANKED[4][1], BANKED[4][2] + 1, BANKED[4][3], BANKED[4][4]]}},
     "1001 completed pairs > the registered 1000"),
    ({"voided": {7: 334}}, "> 25 %")])
def test_a_cell_missing_not_ok_or_not_exactly_1000_pairs_is_inconclusive_and_the_rule_says_so(planned, tmp_path, kw,
                                                                                               why, capsys):
    play(planned.ledger, planned.shas, **kw)
    rec = G.read(planned.work, planned.ledger)
    gf = json.loads((planned.work / "gf.json").read_text())
    assert rec["outcome"] == "INCONCLUSIVE" and gf["h_pp"] == [] and gf["stat"] is None
    assert any(why in r for r in gf["inconclusive"]), gf["inconclusive"]
    assert G._report(rec, lambda _m: None) == G.EXIT_INCONCLUSIVE
    rule = U.rule()
    e = tmp_path / "eprime.json"
    e.write_text(json.dumps({"units": rule["_units"](CLOSE, C0)}))
    assert D.main([str(e), str(planned.work / "gf.json")]) == 6
    v = json.loads(capsys.readouterr().out)
    assert v["outcome"] == "INCONCLUSIVE" and "is missing" in v["reasons"][0] and v["gf_inconclusive"]


def _other_venue(n, row):
    if n == 23:
        row["compute"].update(device="cpu", backend="eager")


def _other_commit(n, row):
    if n == 2:
        row["commit"] = XF.TRAIN_PIN


def _other_seed(n, row):
    if n == 5:
        row["seed"]["schedule_seed"] = 1


@pytest.mark.parametrize("edit, why", [(_other_venue, "more than one device/backend: cpu/eager x1 rows, cuda/graph x23"),
                                       (_other_commit, "not the play pin 333a73dd"),
                                       (_other_seed, "schedule seed ['1'], not 0")])
def test_rows_that_are_not_one_registered_cross_are_refused_and_nothing_is_written(planned, edit, why):
    play(planned.ledger, planned.shas, edit=edit)
    with pytest.raises(G.CrossRefused) as exc:
        G.read(planned.work, planned.ledger)
    assert exc.value.code == G.EXIT_ROWS and why in str(exc.value)
    assert not any((planned.work / f).exists() for f in ("gf.json", "cells.json", "read.json"))
    with pytest.raises(G.CrossRefused):
        G.venue_check(planned.shas, "cuda", planned.ledger)


def test_a_request_with_no_row_is_not_a_look_and_a_cross_ends_on_the_venue_it_started_on(planned):
    register(planned.ledger, planned.shas).close()
    with pytest.raises(G.CrossRefused) as exc:
        G.read(planned.work, planned.ledger)
    assert exc.value.code == G.EXIT_ROWS and "nothing was played" in str(exc.value)
    assert not (planned.work / "read.json").exists()
    G.venue_check(planned.shas, "cuda", planned.ledger)               # no row yet: either venue may start it
    G.venue_check(planned.shas, "cpu", planned.ledger)
    play(planned.ledger, planned.shas, skip=(8,), edit=lambda n, row: row["compute"].update(device="cuda:0"))
    G.venue_check(planned.shas, "cuda", planned.ledger)
    with pytest.raises(G.CrossRefused) as exc:
        G.venue_check(planned.shas, "cpu", planned.ledger)
    assert exc.value.code == G.EXIT_ROWS and "never on 'cpu'" in str(exc.value) and "one venue" in str(exc.value)


@pytest.mark.parametrize("change", [{"pairs": 500}, {"family": "x35_a3_gf_h2h"}, {"request": "other"}, "two rows"])
def test_the_read_refuses_a_plan_that_is_not_the_registered_cross(planned, change):
    shas = dict(planned.shas, **change) if isinstance(change, dict) else dict(planned.shas, rows=planned.shas["rows"][:2])
    (planned.work / "shas.json").write_text(json.dumps(shas))
    with pytest.raises(G.CrossRefused) as exc:
        G.read(planned.work, planned.ledger)
    assert exc.value.code == G.EXIT_REFUSED and not (planned.work / "gf.json").exists()


# ---------------------------------------------------------------------------------------------------- the driver
class Runner:
    """``subprocess.run`` recorded: git answers as told, the load step answers ``LOAD-OK`` for every file not in
    ``unloadable``, ``family-register`` registers in the test's ledger, the play records ``self.rows`` (keyword
    arguments of :func:`play`) and exits ``self.play_rc``."""

    def __init__(self, ledger: Path, *, head=G.PLAY_PIN, dirty="", register_rc=0, play_rc=0, rows=None,
                 unloadable=()):
        self.ledger, self.head, self.dirty = ledger, head, dirty
        self.register_rc, self.play_rc, self.rows, self.unloadable, self.calls = register_rc, play_rc, rows, unloadable, []

    def __call__(self, argv, **kw):
        self.calls.append((list(argv), kw))
        if argv[0] == "git":
            return SimpleNamespace(returncode=0, stdout=self.head + "\n" if "rev-parse" in argv else self.dirty)
        if X73.LOAD_SNIPPET in argv:
            files = argv[argv.index(X73.LOAD_SNIPPET) + 1:]
            ok = [f for f in files if not any(u in f for u in self.unloadable)]
            return SimpleNamespace(returncode=0 if ok == files else 1, stderr="" if ok == files else
                                   "TypeError: ModelVersion.__init__() got an unexpected keyword argument", stdout="".join(
                                       f"LOAD-OK {'0' * 64} {f}\n" for f in ok))
        if "family-register" in argv:
            if self.register_rc == 0:
                w = L.LedgerWriter(self.ledger, producer="ledger_cli")
                w.register_family(argv[argv.index("--id") + 1], decision_kind="ab_verdict",
                                  rule=argv[argv.index("--rule") + 1], protocol=argv[argv.index("--protocol") + 1],
                                  commit=argv[argv.index("--commit") + 1])
                w.close()
            return SimpleNamespace(returncode=self.register_rc)
        if self.play_rc == 0 and self.rows is not None:
            shas = json.loads((Path(argv[argv.index("--cells") + 1]).parent / "shas.json").read_text())
            play(self.ledger, shas, **self.rows)
        return SimpleNamespace(returncode=self.play_rc)


@pytest.fixture()
def driven(world, monkeypatch):  # noqa: F811
    monkeypatch.delenv("TORCHINDUCTOR_CACHE_DIR", raising=False)
    monkeypatch.setenv("CUDA_VISIBLE_DEVICES", "0")                   # the caller's shell sees the card
    return SimpleNamespace(kw=dict(ledger_root=world.tmp / "ledger", models_dir=world.models, py="PY", cpus="5-7"),
                           work=world.tmp / "work", pin=world.tmp / "pin", ledger=world.tmp / "ledger",
                           models=world.models, doc=world.doc, tmp=world.tmp)


def test_drive_plans_loads_at_the_pin_registers_plays_and_reads_once(driven):
    work, pin = driven.work, driven.pin
    run = Runner(driven.ledger, rows={})
    assert G.drive(pin, work, "cuda", run=run, **driven.kw) == G.EXIT_OK
    argvs = [c[0] for c in run.calls]
    assert [a[:4] for a in argvs[:2]] == [["git", "-C", str(pin), "rev-parse"], ["git", "-C", str(pin), "status"]]
    shas = json.loads((work / "shas.json").read_text())
    files = sorted(set(shas["row_files"]) | set(shas["col_files"]))
    load, lkw = run.calls[2]
    ops = repo_path("scripts", "ops")
    assert load == ["nice", "-n", "19", "taskset", "-c", "5-7", str(ops / "mem_cap.sh"), "--max-s", "600", "12", "PY",
                    "-c", X73.LOAD_SNIPPET, *files] and len(files) == 11
    assert lkw["env"]["CUDA_VISIBLE_DEVICES"] == "" and lkw["cwd"] == str(pin)       # the load is on the CPU
    reg, kw = run.calls[3]
    assert reg == ["PY", "-m", "main.eval_ledger", "family-register", "--root", str(driven.ledger), "--id",
                   "x35_a3p_gf_h2h", "--decision-kind", "ab_verdict", "--rule", G.FAMILY_RULE, "--protocol",
                   "gen3_eval_protocol_v1_h2h", "--commit", G.PLAY_PIN]
    played, pkw = run.calls[4]
    assert played == [str(ops / "gpu_lock.sh"), str(ops / "mem_cap.sh"), "32",
                      *G.play_argv("PY", work, shas, "cuda", driven.ledger)]
    assert not {"timeout", "--max-s", "--max-run-s"} & set(played)                   # no run bound: the cold compile
    for k in (lkw, kw, pkw):                             # the pin's code loads, registers and plays
        assert k["cwd"] == str(pin) and k["env"]["PYTHONPATH"] == str(pin / "src")
        assert k["env"]["GEN3AI_SHARED_COMPILE_CACHE"] == "0"
    assert pkw["env"]["CUDA_VISIBLE_DEVICES"] == "0" and pkw["env"]["TORCHINDUCTOR_CACHE_DIR"] == str(
        work / "inductor_cache")
    assert len(run.calls) == 5 and json.loads((work / "gf.json").read_text())["h_pp"] == BANKED_H
    log = (work / "run.log").read_text()
    assert "play: " in log and "G-F HOLDS" in log and "D = +3.97 pp" in log
    # ONE look: a second drive plays nothing and holds
    again = Runner(driven.ledger, rows={})
    assert G.drive(pin, work, "cuda", run=again, **driven.kw) == G.EXIT_HOLD and again.calls == []
    assert "ONE look is spent" in (work / "run.log").read_text()


def test_drive_on_cpu_hides_the_card_and_runs_niced_on_the_agent_cores(driven):
    run = Runner(driven.ledger, rows={"edit": lambda n, row: row["compute"].update(device="cpu", backend="eager")})
    assert G.drive(driven.pin, driven.work, "cpu", run=run, **driven.kw) == G.EXIT_OK
    played, kw = run.calls[4]
    assert played[:6] == ["nice", "-n", "19", "taskset", "-c", "5-7"] and played[-4:] == ["--threads", "3",
                                                                                         "--torch-threads", "3"]
    assert kw["env"]["CUDA_VISIBLE_DEVICES"] == "" and played[played.index("--device") + 1] == "cpu"
    assert json.loads((driven.work / "gf.json").read_text())["played_on"] == [
        {"device": "cpu", "backend": "eager", "rows": 24}]


@pytest.mark.parametrize("runner, code, n_calls", [
    (dict(head="0" * 40), G.EXIT_HOLD, 1), (dict(dirty=" M src/main/h2h/play.py\n"), G.EXIT_HOLD, 2),
    (dict(unloadable=("rb_x35_a3p_s3502",)), G.EXIT_HOLD, 3), (dict(register_rc=1), G.EXIT_REFUSED, 4),
    (dict(play_rc=1), G.EXIT_PLAY, 5), (dict(rows={"skip": (3,)}), G.EXIT_INCONCLUSIVE, 5),
    (dict(rows={"edit": _other_seed}), G.EXIT_ROWS, 5), (dict(), G.EXIT_ROWS, 5)])
def test_drives_exit_codes(driven, runner, code, n_calls):
    run = Runner(driven.ledger, **runner)
    assert G.drive(driven.pin, driven.work, "cuda", run=run, **driven.kw) == code and len(run.calls) == n_calls
    if runner.get("unloadable"):                          # a final the pin cannot load: named, nothing registered
        log = (driven.work / "run.log").read_text()
        assert "did not load" in log and "rb_x35_a3p_s3502" in log and "ModelVersion" in log
    if code in (G.EXIT_HOLD, G.EXIT_REFUSED, G.EXIT_PLAY, G.EXIT_ROWS):
        assert not (driven.work / "read.json").exists()               # the look is not spent
    assert G.drive(driven.pin, driven.work, "tpu", run=run, **driven.kw) == G.EXIT_USAGE


def test_drive_refuses_before_any_load_when_a_fork_does_not_verify_and_will_not_start_on_the_other_venue(driven):
    make_fork(driven.models, 3503, driven.doc, pin_history=[{"git_hash": XF.TRAIN_PIN}, {"git_hash": "f4b25238def5"}])
    run = Runner(driven.ledger, rows={})
    assert G.drive(driven.pin, driven.work, "cuda", run=run, **driven.kw) == G.EXIT_REFUSED
    assert [c[0][0] for c in run.calls] == ["git", "git"] and "rb_x35_a3p_s3503" in (driven.work / "run.log").read_text()
    make_fork(driven.models, 3503, driven.doc)
    shas = G.plan(models_dir=driven.models)[1]
    play(driven.ledger, shas, skip=tuple(range(1, 24)))               # one batch already played on the card
    run = Runner(driven.ledger, rows={})
    assert G.drive(driven.pin, driven.work, "cpu", run=run, **driven.kw) == G.EXIT_ROWS
    assert len(run.calls) == 4 and not (driven.work / "read.json").exists()


def test_a_rehearsal_has_its_own_names_and_never_yields_a_matrix_the_rule_can_read(driven, tmp_path, capsys):
    run = Runner(driven.ledger, rows={"cells": {n: [1, 0, 0, 0, 1] for n in range(24)}})
    assert G.drive(driven.pin, driven.work, "cuda", run=run, rehearsal_pairs=2, **driven.kw) == G.EXIT_OK
    shas = json.loads((driven.work / "shas.json").read_text())
    assert (shas["family"], shas["request"], shas["pairs"], shas["batch_pairs"], shas["rehearsal"]) == (
        "x35_a3p_rehearsal_h2h", "x35_a3p_rehearsal_gf", 2, 2, True)
    reg = run.calls[3][0]
    assert reg[reg.index("--rule") + 1] == G.REHEARSAL_RULE and reg[reg.index("--id") + 1] == G.REHEARSAL_FAMILY
    played = run.calls[4][0]
    assert played[played.index("--label") + 1] == "x35_a3p_rehearsal" and played[played.index("--pairs") + 1] == "2"
    gf = json.loads((driven.work / "gf.json").read_text())
    assert gf["h_pp"] == [] and gf["stat"] is None and gf["rehearsal"] and len(gf["rehearsal_h_pp"]) == 3
    assert json.loads((driven.work / "read.json").read_text())["outcome"] == "REHEARSAL"
    rule = U.rule()
    e = tmp_path / "eprime.json"
    e.write_text(json.dumps({"units": rule["_units"](CLOSE, C0)}))
    capsys.readouterr()
    assert D.main([str(e), str(driven.work / "gf.json")]) == 6
    assert json.loads(capsys.readouterr().out)["outcome"] == "INCONCLUSIVE"


def test_the_load_check_names_a_file_the_pin_does_not_load(driven):
    files = [c for pair in G.plan(models_dir=driven.models)[0] for c in pair][:4]
    ok = Runner(driven.ledger)
    assert G.load_check(driven.pin, files, run=ok, py="PY", cpus="5-7") == []
    bad = Runner(driven.ledger, unloadable=("rb_x35_a3p_s3501",))
    probs = G.load_check(driven.pin, files, run=bad, py="PY", cpus="5-7", log=driven.tmp / "load.log")
    assert len(probs) == 1 and "the play tool at the pin 333a73dd did not load" in probs[0]
    assert "rb_x35_a3p_s3501" in probs[0] and "ModelVersion" in probs[0] and (driven.tmp / "load.log").is_file()
    # exit 0 with a file that printed no LOAD-OK line is still a refusal
    silent = lambda argv, **kw: SimpleNamespace(returncode=0, stdout="", stderr="")  # noqa: E731
    assert "did not load" in G.load_check(driven.pin, files, run=silent, py="PY", cpus="5-7")[0]
    # the load step alone plans only the forks named: a fork that has not ended does not block the first one's check
    make_fork(driven.models, 3503, driven.doc, final=False)
    cells, shas = G.plan(models_dir=driven.models, seeds=[3501])
    assert len(cells) == 8 and shas["row_seeds"] == [3501]
    with pytest.raises(U.UnitsError, match="rb_x35_a3p_s3503: no final_model.zip"):
        G.plan(models_dir=driven.models)


def test_the_cli_plans_reads_and_reports_refusals(planned, capsys):
    work, ledger = planned.work, planned.ledger
    assert G.main(["plan", "--work-dir", str(planned.tmp / "w2"), "--models-dir", str(planned.models)]) == 0
    assert "24 cells planned" in capsys.readouterr().out
    assert json.loads((planned.tmp / "w2" / "shas.json").read_text()) == planned.shas
    play(ledger, planned.shas)
    assert G.main(["venue-check", "--work-dir", str(work), "--ledger-root", str(ledger), "--device", "cuda"]) == 0
    assert G.main(["venue-check", "--work-dir", str(work), "--ledger-root", str(ledger), "--device", "cpu"]) == G.EXIT_ROWS
    assert G.main(["read", "--work-dir", str(work), "--ledger-root", str(ledger)]) == 0
    out = capsys.readouterr()
    assert "x35_a3p_gf: READ; 24 cell(s) read" in out.out and "G-F HOLDS" in out.out
    assert G.main(["read", "--work-dir", str(planned.tmp / "nowhere"), "--ledger-root", str(ledger)]) == G.EXIT_USAGE
    make_fork(planned.models, 3501, planned.doc, ent_coef=0.0)
    assert G.main(["plan", "--work-dir", str(planned.tmp / "w3"), "--models-dir", str(planned.models)]) == G.EXIT_REFUSED
    assert "REFUSED" in capsys.readouterr().err
