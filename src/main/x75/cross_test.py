"""X75's three REPORTED end crosses (``main.x75.cross``): the restated protocol against §9 and X73's cross at the
same pin; the three plans over a synthetic archive and the refusal of a file that is gone; the read against a real
ledger with nine of X70's banked cells as the arithmetic's reference; every INCONCLUSIVE, hold and refusal; the
driver with a recorded runner, where a ``nom`` file the pin cannot load drops only the two ``nom`` crosses. No game
is played and nothing touches ``models/`` or the box's archive."""
from __future__ import annotations

import dataclasses
import json
import math
from pathlib import Path
from types import SimpleNamespace

import pytest

from agents.training import eval_ledger as L
from agents.training.eval_ledger import schema as S
from agents.training.eval_ledger import testkit as T
from main.x72 import cross as XC
from main.x73 import cross as X73
from main.x75 import cross as C
from main.x75 import spec as SP
from main.x75.spec_test import TEXT, world  # noqa: F401  (world is a fixture)
from utils.paths import repo_path

X70 = repo_path("designs/research_state/measurements/x70_ent0_control_2026-11-13")
#: nine of X70's banked deciding cells (4,000 pairs each): their pentanomials and the score X70's reader computed
BANKED = json.loads((X70 / "record" / "anchor" / "cells.json").read_text())[:9]
BANKED_H = [[BANKED[3 * i + j]["score_pp"] for j in range(3)] for i in range(3)]
KINDS = ("end_vs_l300", "end_vs_nom", "l300_vs_nom")


def plan_in(world, kind: str, **kw):  # noqa: F811
    work = world.tmp / f"work_{kind}"
    cells, shas = C.plan(kind, **kw)
    XC.write_plan(work, cells, shas)
    return SimpleNamespace(work=work, ledger=world.tmp / "ledger", shas=shas, cells=cells, tmp=world.tmp)


@pytest.fixture()
def planned(world):  # noqa: F811
    """The first end cross planned in ``world``: ``.work``, ``.ledger``, ``.shas``, ``.cells``."""
    return plan_in(world, "end_vs_l300")


def register(ledger: Path, shas) -> L.LedgerWriter:
    w = L.LedgerWriter(ledger, producer="h2h")
    w.register_family(shas["family"], decision_kind="ab_verdict", protocol=C.PROTOCOL, commit=C.PLAY_PIN,
                      rule=C.family_rule(shas))
    return w


def play(ledger: Path, shas, *, cells=None, skip=(), edit=None, voided=None) -> None:
    """Record the cross's rows: one row a cell, cell ``n`` (rows outer) with pentanomial ``cells[n]`` (default: the
    ``n``-th banked X70 cell's). ``skip`` leaves cells out; ``voided[n]`` pairs of cell ``n`` are voided (two
    aborted games each); ``edit(n, row)`` changes a row before it is appended."""
    w = register(ledger, shas)
    req = w.open_request(shas["request"], kind="adhoc", purpose="ab", family=shas["family"])
    n = 0
    for r in shas["rows"]:
        for c in shas["cols"]:
            pc = (cells or {}).get(n) or BANKED[n]["pairs"]
            if n not in skip:
                v = (voided or {}).get(n, 0)
                row = T.make_row(w.next_row_id(), request=req, batch=0, pc=pc, p=r, o=c, purpose="ab", voided=v,
                                 aborted=2 * v, schedule_key=f"h2h:{r}:{c}", ts=S.utc_now())
                row["commit"] = C.PLAY_PIN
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
def test_the_protocol_is_section_9s_and_x73s_cross_at_the_same_pin():
    assert C.PLAY_PIN == SP.PIN == X73.PLAY_PIN != XC.PLAY_PIN       # X75's pin is X73's, not X72's play pin
    assert f"**Pin `{C.PLAY_PIN}`**" in TEXT
    assert (C.PAIRS, C.BATCH_PAIRS, C.SCHEDULE_SEED, C.PROTOCOL, C.LABEL) == (
        4000, X73.BATCH_PAIRS, X73.SCHEDULE_SEED, X73.PROTOCOL, "x75_b1_dose")
    assert (C.BATCH_PAIRS, C.SCHEDULE_SEED) == (500, 0) == (XC.BATCH_PAIRS, XC.SCHEDULE_SEED)
    assert C.VENUES is X73.VENUES and C.CrossRefused is XC.CrossRefused and C.HOLD_FILE == X73.HOLD_FILE
    assert (C.EXIT_OK, C.EXIT_USAGE, C.EXIT_REFUSED, C.EXIT_PLAY, C.EXIT_HOLD, C.EXIT_INCONCLUSIVE, C.EXIT_ROWS) == (
        X73.EXIT_OK, X73.EXIT_USAGE, X73.EXIT_REFUSED, X73.EXIT_PLAY, X73.EXIT_HOLD, X73.EXIT_INCONCLUSIVE,
        X73.EXIT_ROWS)
    families = [c.family for c in SP.x75_crosses().values()]
    assert len({*families, C.REHEARSAL_FAMILY, X73.FAMILY, X73.REPORTED_FAMILY, X73.REHEARSAL_FAMILY}) == 7
    assert "X70's `rect_stat` interval, no class" in TEXT and XC.X70_RULE.endswith("screen_rule.py")
    assert "designs/tools/x75_tools.md" in C.VOID_CITE and repo_path("designs/tools/x75_tools.md").is_file()


def test_the_rows_are_read_under_the_terms_the_cells_are_read_under():
    import main.h2h.cross as HX

    assert dataclasses.replace(C.ROWS_READ, name=HX.FAMILY_READ_OFF.name) == HX.FAMILY_READ_OFF
    assert C.ROWS_READ.name == "main.x75.cross.rows" != HX.FAMILY_READ_OFF.name
    assert C.ROWS_READ.regime.protocol == C.PROTOCOL


def test_the_play_argv_is_x73s_with_this_crosss_names(planned):
    mine = C.play_argv("PY", planned.work, planned.shas, "cuda", planned.ledger)
    theirs = X73.play_argv("PY", planned.work, planned.shas, "cuda", planned.ledger)
    assert mine[mine.index("--label") + 1] == "x75_b1_dose" and theirs[theirs.index("--label") + 1] == X73.LABEL
    mine[mine.index("--label") + 1] = X73.LABEL
    assert mine == theirs
    assert mine[mine.index("--pairs") + 1] == "4000" and mine[mine.index("--batch-pairs") + 1] == "500"
    assert mine[mine.index("--seed") + 1] == "0" and mine[mine.index("--purpose") + 1] == "ab"
    assert mine[mine.index("--family") + 1] == "x75_end_vs_l300_h2h"
    assert mine[mine.index("--oracle-reveal-mode") + 1] == "off"


# ------------------------------------------------------------------------------------------------------ the plan
def test_the_three_plans_are_nine_cells_rows_outer_on_the_registered_files(world):  # noqa: F811
    def files(group):
        return [str(world.archive / p.rel / "final_model.zip") for p in world.groups[group]]

    for kind, rows, cols in (("end_vs_l300", "end", "l300"), ("end_vs_nom", "end", "nom"),
                             ("l300_vs_nom", "l300", "nom")):
        p = plan_in(world, kind)
        assert p.cells == [[r, c] for r in files(rows) for c in files(cols)] and len(p.cells) == 9
        assert json.loads((p.work / "cells_plan.json").read_text()) == p.cells
        s = p.shas
        assert (s["cross"], s["kind"], s["pairs"], s["batch_pairs"], s["family"], s["request"], s["rehearsal"],
                s["play_pin"], s["row_group"], s["col_group"]) == (
            f"x75_{kind}", kind, 4000, 500, f"x75_{kind}_h2h", f"x75_{kind}", False, C.PLAY_PIN, rows, cols)
        assert s["rows"] == [x.sha256 for x in world.groups[rows]] and s["row_files"] == files(rows)
        assert s["cols"] == [x.sha256 for x in world.groups[cols]] and s["col_files"] == files(cols)
        assert s["row_runs"] == [x.run for x in SP.GROUPS[rows]] and s["col_steps"] == [x.step for x in SP.GROUPS[cols]]
        assert C._registered(s) == (4000, f"x75_{kind}_h2h", f"x75_{kind}", rows, cols)
        assert C.family_rule(s) == SP.x75_crosses()[kind].rule
    assert plan_in(world, "end_vs_l300").shas["row_steps"] == [400_043_737, 350_082_194, 400_043_688]


def test_a_missing_file_refuses_only_the_crosses_that_name_it(world, capsys):  # noqa: F811
    (world.groups["nom"][0].dir() / "final_model.zip").unlink()
    C.plan("end_vs_l300")                                             # reads no nom file
    for kind in ("end_vs_nom", "l300_vs_nom"):
        with pytest.raises(SP.SpecError, match=r"rb_x72_swapplat_s7341: .*is GONE .*nothing is substituted"):
            C.plan(kind)
        work = world.tmp / f"refused_{kind}"
        assert C.main(["plan", "--cross", kind, "--work-dir", str(work)]) == C.EXIT_REFUSED
        assert "is GONE" in capsys.readouterr().err and not work.exists()
    (world.groups["end"][2].dir() / "final_model.zip").write_bytes(b"another final")
    with pytest.raises(SP.SpecError, match="rb_x75_b1c_s5110: .*the archived file moved"):
        C.plan("end_vs_l300")


def test_the_plan_refuses_an_unknown_cross_a_doubled_file_and_a_bad_rehearsal_count(world, monkeypatch):  # noqa: F811
    with pytest.raises(SP.SpecError, match=r"cross 'end_vs_c0' is not one of"):
        C.plan("end_vs_c0")
    for n in (0, 4000, 4001):
        with pytest.raises(SP.SpecError, match="--rehearsal-pairs"):
            C.plan("end_vs_nom", rehearsal_pairs=n)
    s = C.plan("end_vs_nom", rehearsal_pairs=2)[1]
    assert (s["pairs"], s["batch_pairs"], s["family"], s["request"], s["rehearsal"]) == (
        2, 2, "x75_rehearsal_h2h", "x75_rehearsal_end_vs_nom", True)
    assert C.family_rule(s) == C.REHEARSAL_RULE
    monkeypatch.setitem(SP.GROUPS, "nom", world.groups["l300"])
    with pytest.raises(SP.SpecError, match="names the same file twice"):
        C.plan("l300_vs_nom")


def test_the_plan_refuses_when_x70s_rule_file_does_not_reproduce_its_banked_interval(world, monkeypatch):  # noqa: F811
    def off():
        raise XC.F.FinalsError("screen_rule.py does not reproduce X70's banked interval")

    monkeypatch.setattr(XC, "x70_rule", off)
    with pytest.raises(SP.SpecError, match="does not reproduce X70's banked interval"):
        C.plan("end_vs_l300")


def test_a_work_dir_belongs_to_one_cross(planned, world):  # noqa: F811
    XC.write_plan(planned.work, planned.cells, planned.shas)          # the same plan: fine
    cells, shas = C.plan("end_vs_nom")
    with pytest.raises(C.CrossRefused) as exc:
        XC.write_plan(planned.work, cells, shas)
    assert exc.value.code == C.EXIT_HOLD and json.loads((planned.work / "shas.json").read_text()) == planned.shas


# ------------------------------------------------------------------------------------------------------ the read
def test_the_read_reports_the_matrix_and_x70s_rect_stat_and_no_class(planned):
    play(planned.ledger, planned.shas)
    rec = C.read(planned.work, planned.ledger)
    rep = json.loads((planned.work / "report.json").read_text())
    assert rep["matrix_pp"] == BANKED_H and rep["matrix_pp"][0][0] == 50.20625 == 100.0 * (3996 + 41 / 2) / 8000
    assert (rec["outcome"], rec["inconclusive"], rec["n_cells_read"]) == ("REPORTED", [], 9)
    assert (rep["decides"], rep["read"], rep["games"], rep["pairs"]) == ("nothing", True, 72000, 4000)
    assert rep["played_on"] == [{"device": "cuda", "backend": "graph", "rows": 9}]
    assert (rep["rows"], rep["cols"]) == ([p.run for p in SP.END], [p.run for p in SP.L300])
    assert (rep["row_group"], rep["col_group"], rep["family"], rep["request"]) == (
        "end", "l300", "x75_end_vs_l300_h2h", "x75_end_vs_l300")
    # the statistic is X70's own rect_stat at 4,000 pairs a cell; its centre is the mean lead of the rows
    rule = XC.x70_rule()
    stat = json.loads(json.dumps(rule["rect_stat"](BANKED_H, cv=rule["cell_var"](4000))))
    assert {k: rep[k] for k in stat} == stat and rep["shape"] == [3, 3] and rep["cell_var_pp2"] == 0.3125
    assert rep["delta_hat_pp"] == pytest.approx(math.fsum(x for r in BANKED_H for x in r) / 9 - 50.0, abs=1e-9)
    lo, hi = rep["interval90_pp"]
    assert lo < rep["delta_hat_pp"] < hi and rep["statistic"] == (
        f"{XC.X70_RULE} rect_stat, cell variance 2500 / (2 x 4000) pp^2")
    # no class, no reading, and nothing a rule can take
    assert not {"class", "label", "outcome", "verdict", "h_pp"} & set(rep)
    assert not any((planned.work / f).exists() for f in ("h.json", "d.json", "gf.json"))
    assert [c["n_pairs"] for c in json.loads((planned.work / "cells.json").read_text())] == [4000] * 9
    said = []
    assert C._report(rec, said.append) == C.EXIT_OK
    assert "REPORTED; 9 cell(s) read, 72000 games" in said[0] and "no class" in said[1]
    assert f"D = {rep['delta_hat_pp']:+.2f} pp, 90 % interval [{lo:+.2f}, {hi:+.2f}]" in said[1]
    # a spent look is re-derived from the ledger, the same report
    assert C.read(planned.work, planned.ledger)["matrix_pp"] == BANKED_H


def _short(n: int, by: int) -> list:
    """Banked cell ``n``'s pentanomial with ``by`` pairs taken out of its fullest bucket."""
    pc = list(BANKED[n]["pairs"])
    pc[pc.index(max(pc))] -= by
    return pc


#: (the rows played, a reason the read gives, does a planned batch lack a row)
NOT_READ = [
    ({"skip": (4,)}, "missing cell", True),
    ({"skip": tuple(range(1, 9))}, "missing cell", True),
    ({"cells": {4: _short(4, 1)}}, "3999 completed pairs < 4000", True),
    ({"cells": {4: _short(4, -1)}}, "4001 completed pairs > the registered 4000", False),
    ({"voided": {7: 1}}, "1 voided pair(s) and 2 aborted game(s) on record", False),
    ({"cells": {7: _short(7, 10)}, "voided": {7: 10}}, "10 voided pair(s) and 20 aborted game(s) on record", False),
    ({"cells": {7: _short(7, 10)}, "voided": {7: 10}}, "3990 completed pairs < 4000", False)]


@pytest.mark.parametrize("kw, why, resumable", NOT_READ)
def test_a_cell_missing_voided_or_not_exactly_4000_pairs_is_inconclusive_with_no_statistic(planned, kw, why,
                                                                                         resumable):
    play(planned.ledger, planned.shas, **kw)
    if resumable:                       # a batch a re-run can still play: a HOLD first, and nothing is read
        with pytest.raises(C.CrossRefused) as exc:
            C.read(planned.work, planned.ledger)
        assert exc.value.code == C.EXIT_HOLD and "the look is not spent" in str(exc.value)
        assert not any((planned.work / f).exists() for f in ("report.json", "cells.json", "read.json"))
    rec = C.read(planned.work, planned.ledger, accept_incomplete=resumable)
    assert (planned.work / C.HOLD_FILE).is_file() == resumable
    rep = json.loads((planned.work / "report.json").read_text())
    assert rec["outcome"] == "INCONCLUSIVE" and not rep["read"]
    assert not {"matrix_pp", "delta_hat_pp", "interval90_pp", "rehearsal_stat"} & set(rep)
    assert any(why in r for r in rep["inconclusive"]), rep["inconclusive"]
    assert C._report(rec, lambda _m: None) == C.EXIT_INCONCLUSIVE


def test_a_cell_with_a_batch_still_to_play_is_a_hold_and_accepting_it_needs_an_earlier_hold(planned, capsys):
    play(planned.ledger, planned.shas, skip=(4, 8))
    rows = C.request_rows(planned.ledger, planned.shas["family"], planned.shas["request"])
    assert C.unplayed(planned.shas, rows) == [
        "rb_x75_b1c_s5102 vs rb_b1c_s5102: 0 of 4000 planned pairs hold a row",
        "rb_x75_b1c_s5110 vs rb_b1c_s5110: 0 of 4000 planned pairs hold a row"]
    with pytest.raises(C.CrossRefused) as exc:                        # accepting before any hold: usage
        C.read(planned.work, planned.ledger, accept_incomplete=True)
    assert exc.value.code == C.EXIT_USAGE and "--accept-incomplete is taken only after" in str(exc.value)
    assert not any((planned.work / f).exists() for f in ("report.json", "read.json", C.HOLD_FILE))
    args = ["read", "--work-dir", str(planned.work), "--ledger-root", str(planned.ledger)]
    assert C.main(args) == C.EXIT_HOLD and "2 planned cell(s) have a batch with no row" in capsys.readouterr().err
    held = json.loads((planned.work / C.HOLD_FILE).read_text())
    assert len(held) == 1 and len(held[0]["unplayed"]) == 2 and not (planned.work / "read.json").exists()
    play(planned.ledger, planned.shas, skip=tuple(n for n in range(9) if n not in (4, 8)))   # the re-run's batches
    assert C.unplayed(planned.shas, C.request_rows(planned.ledger, planned.shas["family"],
                                                   planned.shas["request"])) == []
    assert C.main(args) == C.EXIT_OK and "REPORTED" in capsys.readouterr().out


def _other_venue(n, row):
    if n == 1:
        row["compute"].update(device="cpu", backend="eager")


@pytest.mark.parametrize("edit, why", [
    (_other_venue, "more than one device/backend"),
    (lambda n, row: row.update(commit=XC.PLAY_PIN) if n == 0 else None, "not the play pin 15136b61"),
    (lambda n, row: row["seed"].update(schedule_seed=1) if n == 2 else None, "schedule seed"),
])
def test_rows_of_another_venue_pin_or_seed_are_refused_before_any_cell_is_read(planned, edit, why):
    play(planned.ledger, planned.shas, edit=edit)
    with pytest.raises(C.CrossRefused) as exc:
        C.read(planned.work, planned.ledger)
    assert exc.value.code == C.EXIT_ROWS and why in str(exc.value)
    assert not (planned.work / "report.json").exists() and not (planned.work / "read.json").exists()


def test_no_row_is_a_refusal_and_the_venue_check_holds_a_cross_to_its_first_device(planned):
    register(planned.ledger, planned.shas).close()
    with pytest.raises(C.CrossRefused) as exc:
        C.read(planned.work, planned.ledger)
    assert exc.value.code == C.EXIT_ROWS and "the look is not spent" in str(exc.value)
    play(planned.ledger, planned.shas, skip=(2,), edit=lambda n, row: row["compute"].update(device="cuda:0"))
    C.venue_check(planned.shas, "cuda", planned.ledger)
    with pytest.raises(C.CrossRefused) as exc:
        C.venue_check(planned.shas, "cpu", planned.ledger)
    assert exc.value.code == C.EXIT_ROWS and "never on 'cpu'" in str(exc.value)


@pytest.mark.parametrize("change", [
    {"pairs": 2000}, {"family": "x75_end_vs_nom_h2h"}, {"request": "x75_end_vs_l300_again"},
    {"col_group": "nom"}, {"kind": "end_vs_c0"}, {"rows": ["a" * 64]},
    {"rehearsal": True, "pairs": 2}])                                # a rehearsal under a registered family
def test_the_read_refuses_a_plan_that_is_not_the_registered_cross(planned, change):
    (planned.work / "shas.json").write_text(json.dumps(dict(planned.shas, **change)))
    play(planned.ledger, planned.shas)
    with pytest.raises(C.CrossRefused) as exc:
        C.read(planned.work, planned.ledger)
    assert exc.value.code == C.EXIT_REFUSED and not (planned.work / "read.json").exists()


# ---------------------------------------------------------------------------------------------------- the driver
class Runner:
    """``subprocess.run`` recorded: git answers as told, the load step answers ``LOAD-OK`` for every file not in
    ``unloadable``, ``family-register`` registers in the test's ledger, the play records ``self.rows`` (keyword
    arguments of :func:`play`) and exits ``self.play_rc``."""

    def __init__(self, ledger: Path, *, head=C.PLAY_PIN, dirty="", register_rc=0, play_rc=0, rows=None,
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
                                   "RuntimeError: [ModelVersion] FATAL: cannot load", stdout="".join(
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
    monkeypatch.setenv("CUDA_VISIBLE_DEVICES", "0")                # the caller's shell sees the card
    return SimpleNamespace(world=world, tmp=world.tmp, ledger=world.tmp / "ledger",
                           kw=dict(ledger_root=world.tmp / "ledger", py="PY", cpus="5-7"))


def test_drive_plans_loads_at_the_pin_registers_plays_and_reads_once(driven):
    work, pin = driven.tmp / "work", driven.tmp / "pin"
    run = Runner(driven.ledger, rows={})
    assert C.drive("end_vs_nom", pin, work, "cuda", run=run, **driven.kw) == C.EXIT_OK
    argvs = [c[0] for c in run.calls]
    assert [a[:4] for a in argvs[:2]] == [["git", "-C", str(pin), "rev-parse"], ["git", "-C", str(pin), "status"]]
    assert argvs[1][4:] == ["--porcelain", "--untracked-files=no", "--", "src", "data"]
    shas = json.loads((work / "shas.json").read_text())
    files = sorted(shas["row_files"] + shas["col_files"])
    load, lkw = run.calls[2]
    ops = repo_path("scripts", "ops")
    assert load == ["nice", "-n", "19", "taskset", "-c", "5-7", str(ops / "mem_cap.sh"), "--max-s", "600", "12", "PY",
                    "-c", X73.LOAD_SNIPPET, *files] and len(files) == 6
    assert lkw["env"]["CUDA_VISIBLE_DEVICES"] == "" and lkw["cwd"] == str(pin)       # the load is on the CPU
    reg, kw = run.calls[3]
    assert reg == ["PY", "-m", "main.eval_ledger", "family-register", "--root", str(driven.ledger), "--id",
                   "x75_end_vs_nom_h2h", "--decision-kind", "ab_verdict", "--rule",
                   SP.x75_crosses()["end_vs_nom"].rule, "--protocol", "gen3_eval_protocol_v1_h2h", "--commit",
                   C.PLAY_PIN]
    played, pkw = run.calls[4]
    assert played == X73.venue_argv(C.play_argv("PY", work, shas, "cuda", driven.ledger), "cuda", "5-7")
    assert played[:3] == [str(ops / "gpu_lock.sh"), str(ops / "mem_cap.sh"), "32"]   # the card, with no run bound
    for k in (lkw, kw, pkw):                             # the pin's code loads, registers and plays
        assert k["cwd"] == str(pin) and k["env"]["PYTHONPATH"] == str(pin / "src")
        assert k["env"]["GEN3AI_SHARED_COMPILE_CACHE"] == "0"
    assert pkw["env"]["TORCHINDUCTOR_CACHE_DIR"] == str(work / "inductor_cache")
    assert pkw["env"]["CUDA_VISIBLE_DEVICES"] == "0"               # the play keeps the caller's card
    assert len(run.calls) == 5 and json.loads((work / "report.json").read_text())["matrix_pp"] == BANKED_H
    log = (work / "run.log").read_text()
    assert "play: " in log and "REPORTED, decides nothing" in log and "no class" in log
    # ONE look: a second drive plays nothing and holds
    again = Runner(driven.ledger, rows={})
    assert C.drive("end_vs_nom", pin, work, "cuda", run=again, **driven.kw) == C.EXIT_HOLD and again.calls == []
    assert "ONE look is spent" in (work / "run.log").read_text()


def test_drive_on_cpu_is_niced_on_the_agent_cores_and_hides_the_card(driven, monkeypatch):
    monkeypatch.setenv("TORCHINDUCTOR_CACHE_DIR", "/fresh/cache")
    run = Runner(driven.ledger, rows={"edit": lambda n, row: row["compute"].update(device="cpu", backend="eager")})
    assert C.drive("l300_vs_nom", driven.tmp / "pin", driven.tmp / "work", "cpu", run=run, **driven.kw) == C.EXIT_OK
    played, kw = run.calls[4]
    assert played[:6] == ["nice", "-n", "19", "taskset", "-c", "5-7"] and played[-4:] == ["--threads", "3",
                                                                                         "--torch-threads", "3"]
    assert kw["env"]["CUDA_VISIBLE_DEVICES"] == "" and played[played.index("--device") + 1] == "cpu"
    assert kw["env"]["TORCHINDUCTOR_CACHE_DIR"] == "/fresh/cache"


@pytest.mark.parametrize("runner, code, n_calls", [
    (dict(head="0" * 40), C.EXIT_HOLD, 1),
    (dict(head=XC.PLAY_PIN), C.EXIT_HOLD, 1),                        # X72's play pin is not X75's
    (dict(dirty=" M src/main/h2h/play.py\n"), C.EXIT_HOLD, 2),
    (dict(unloadable=("rb_x75_b1c_s5102",)), C.EXIT_HOLD, 3),
    (dict(register_rc=2), C.EXIT_REFUSED, 4),
    (dict(play_rc=1, rows={}), C.EXIT_PLAY, 5),
    (dict(rows={"skip": (0,)}), C.EXIT_HOLD, 5),
    (dict(rows={"voided": {0: 1}}), C.EXIT_INCONCLUSIVE, 5),
    (dict(rows={"edit": _other_venue}), C.EXIT_ROWS, 5),
])
def test_drives_exit_codes(driven, runner, code, n_calls):
    work = driven.tmp / "work"
    run = Runner(driven.ledger, **runner)
    assert C.drive("end_vs_l300", driven.tmp / "pin", work, "cuda", run=run, **driven.kw) == code
    assert len(run.calls) == n_calls
    assert (work / "read.json").exists() == (code == C.EXIT_INCONCLUSIVE)        # else the look is not spent
    assert (work / C.HOLD_FILE).exists() == bool(runner.get("play_rc") or "skip" in (runner.get("rows") or {}))
    if code == C.EXIT_PLAY:                               # an interrupted play is RESUMED by the next drive
        ok = Runner(driven.ledger, rows={})
        assert C.drive("end_vs_l300", driven.tmp / "pin", work, "cuda", run=ok, **driven.kw) == C.EXIT_OK
    if runner.get("unloadable"):                          # a final the pin cannot load: named, nothing registered
        text = (work / "run.log").read_text()
        assert "HOLD (exit 5)" in text and "rb_x75_b1c_s5102" in text and "[ModelVersion] FATAL" in text
        assert "drops the two nom crosses" not in text and not driven.ledger.exists()


def test_a_nom_file_the_pin_cannot_load_drops_the_two_nom_crosses_and_nothing_else(driven, capsys):
    """§9's UNVERIFIED: the driver's load step is the check, and a refusal drops the two nom crosses only."""
    pin = driven.tmp / "pin"
    for kind in ("end_vs_nom", "l300_vs_nom"):
        run = Runner(driven.ledger, rows={}, unloadable=("rb_x72_swapplat_s7342",))
        work = driven.tmp / f"work_{kind}"
        assert C.drive(kind, pin, work, "cuda", run=run, **driven.kw) == C.EXIT_HOLD and len(run.calls) == 3
        text = (work / "run.log").read_text()
        assert "rb_x72_swapplat_s7342" in text and "a refusal of the nom files drops the two nom crosses" in text
        assert not (work / "read.json").exists() and not driven.ledger.exists()      # nothing registered or played
    run = Runner(driven.ledger, rows={}, unloadable=("rb_x72_swapplat_s7342",))
    assert C.drive("end_vs_l300", pin, driven.tmp / "work_first", "cuda", run=run, **driven.kw) == C.EXIT_OK
    assert not any("x72_swap_plateau" in a for a in run.calls[2][0])                 # it loads no nom file
    # the load step alone says the same, a cross a line
    capsys.readouterr()
    run = Runner(driven.ledger, unloadable=("rb_x72_swapplat_s7342",))
    assert C.load_check_cli(pin, list(KINDS), run=run) == C.EXIT_HOLD
    out = capsys.readouterr().out.splitlines()
    assert [ln.split(":")[0] for ln in out] == ["LOAD-OK x75_end_vs_l300", "LOAD-HOLD x75_end_vs_nom",
                                               "LOAD-HOLD x75_l300_vs_nom"]
    assert C.load_check_cli(pin, list(KINDS), run=Runner(driven.ledger)) == C.EXIT_OK
    with pytest.raises(C.CrossRefused) as exc:
        C.load_check_cli(pin, list(KINDS), run=Runner(driven.ledger, head="0" * 40))
    assert exc.value.code == C.EXIT_HOLD


def test_drive_refuses_before_the_pin_loads_when_a_file_is_gone(driven):
    (driven.world.groups["l300"][1].dir() / "final_model.zip").unlink()
    for kind in ("end_vs_l300", "l300_vs_nom"):
        work = driven.tmp / f"work_{kind}"
        run = Runner(driven.ledger, rows={})
        assert C.drive(kind, driven.tmp / "pin", work, "cuda", run=run, **driven.kw) == C.EXIT_REFUSED
        assert len(run.calls) == 2 and not (work / "shas.json").exists()             # the two git calls only
        assert "rb_b1c_s5102" in (work / "run.log").read_text() and "is GONE" in (work / "run.log").read_text()
    run = Runner(driven.ledger, rows={})                             # the cross that does not name it still plays
    assert C.drive("end_vs_nom", driven.tmp / "pin", driven.tmp / "w", "cuda", run=run, **driven.kw) == C.EXIT_OK


def test_drive_holds_on_a_dropped_batch_and_the_re_run_plays_it_and_reads(driven):
    work, pin = driven.tmp / "work", driven.tmp / "pin"
    first = Runner(driven.ledger, rows={"skip": (1,)})
    assert C.drive("end_vs_l300", pin, work, "cuda", run=first, **driven.kw) == C.EXIT_HOLD
    assert not (work / "read.json").exists() and (work / C.HOLD_FILE).is_file()
    again = Runner(driven.ledger, rows={"skip": tuple(n for n in range(9) if n != 1)})
    assert C.drive("end_vs_l300", pin, work, "cuda", run=again, **driven.kw) == C.EXIT_OK
    assert json.loads((work / "report.json").read_text())["matrix_pp"] == BANKED_H
    # --accept-incomplete is never taken in a work dir that did not hold first
    assert C.drive("end_vs_nom", pin, driven.tmp / "fresh", "cuda", run=Runner(driven.ledger, rows={}),
                   accept_incomplete=True, **driven.kw) == C.EXIT_USAGE


def test_drive_refuses_to_start_on_the_other_venue_and_an_unknown_device(driven):
    work, pin = driven.tmp / "work", driven.tmp / "pin"
    shas = C.plan("end_vs_l300")[1]
    play(driven.ledger, shas, skip=tuple(range(1, 9)),
         edit=lambda n, row: row["compute"].update(device="cpu", backend="eager"))
    run = Runner(driven.ledger, rows={})
    assert C.drive("end_vs_l300", pin, work, "cuda", run=run, **driven.kw) == C.EXIT_ROWS and len(run.calls) == 4
    assert C.drive("end_vs_l300", pin, work, "mps", run=run, **driven.kw) == C.EXIT_USAGE


def test_a_rehearsal_has_its_own_names_and_never_yields_a_report_that_reads(driven):
    work = driven.tmp / "reh"
    tiny = {n: [0, 0, 1, 0, 1] for n in range(9)}
    run = Runner(driven.ledger, rows={"cells": tiny})
    assert C.drive("end_vs_nom", driven.tmp / "pin", work, "cuda", run=run, rehearsal_pairs=2, **driven.kw) == C.EXIT_OK
    reg, played = run.calls[3][0], run.calls[4][0]
    assert reg[reg.index("--id") + 1] == "x75_rehearsal_h2h" and reg[reg.index("--rule") + 1] == C.REHEARSAL_RULE
    assert played[played.index("--request") + 1] == "x75_rehearsal_end_vs_nom"
    assert played[played.index("--label") + 1] == "x75_rehearsal" and played[played.index("--pairs") + 1] == "2"
    rep = json.loads((work / "report.json").read_text())
    assert rep["rehearsal"] and not rep["read"] and "matrix_pp" not in rep and "delta_hat_pp" not in rep
    assert rep["rehearsal_matrix_pp"] == [[75.0] * 3] * 3 and rep["rehearsal_stat"]["shape"] == [3, 3]
    assert json.loads((work / "read.json").read_text())["outcome"] == "REHEARSAL"
    with pytest.raises(L.ReaderDeclError):                           # nothing was registered under the real family
        C.request_rows(driven.ledger, "x75_end_vs_nom_h2h", "x75_end_vs_nom")


def test_the_cli_plans_reads_and_reports_refusals(planned, capsys):
    assert C.main(["plan", "--cross", "end_vs_l300", "--work-dir", str(planned.work)]) == C.EXIT_OK
    assert "9 cells planned" in capsys.readouterr().out
    play(planned.ledger, planned.shas)
    assert C.main(["venue-check", "--work-dir", str(planned.work), "--ledger-root", str(planned.ledger), "--device",
                   "cuda"]) == C.EXIT_OK
    assert C.main(["venue-check", "--work-dir", str(planned.work), "--ledger-root", str(planned.ledger), "--device",
                   "cpu"]) == C.EXIT_ROWS
    capsys.readouterr()
    assert C.main(["read", "--work-dir", str(planned.work), "--ledger-root", str(planned.ledger)]) == C.EXIT_OK
    out = capsys.readouterr().out
    assert "x75_end_vs_l300 (REPORTED, decides nothing): REPORTED; 9 cell(s) read, 72000 games" in out
    assert "the three forks' last archived leg-end finals over the three archive parents' 300M finals" in out
    assert C.main(["read", "--work-dir", str(planned.tmp / "empty"), "--ledger-root",
                   str(planned.ledger)]) == C.EXIT_USAGE
    assert "no plan in this work dir" in capsys.readouterr().err
    with pytest.raises(SystemExit):
        C.main(["plan", "--cross", "end_vs_c0", "--work-dir", str(planned.work)])
