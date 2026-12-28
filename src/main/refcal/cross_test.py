"""G1 REF-CAL's cross (``main.refcal.cross``): the restated protocol against X73's cross at the same pin, with the
panel on a panel leg and none on the pool; the plan over stand-in files at the registered 47 x 7 and the refusal of
a file that is gone or edited; the read against a real ledger (the whole matrix, its pair counts and row means;
every INCONCLUSIVE, hold and refusal; a second regime in a leg's request); the driver with a recorded runner. No
game is played and nothing touches ``models/`` or the box's archive."""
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
from main import deals as D
from main.refcal import cross as C
from main.refcal import spec as SP
from main.refcal.spec_test import (  # noqa: F401  (fixtures)
    COOL_ROWS,
    G3_ROWS,
    H1_HALF_ROWS,
    H1_ROWS,
    cool_world,
    g3_world,
    h1_half_world,
    h1_world,
    h2_ids,
    h2_world,
    small,
    world,
)
from main.x72 import cross as XC
from main.x73 import cross as X73
from utils.paths import repo_path

REPORT_KEYS = {"schema", "decides", "cross", "leg", "panel", "read", "rehearsal", "inconclusive", "pairs", "family",
               "request", "play_pin", "played_on", "regime_ids", "games", "row_ids", "row_sha256", "col_ids",
               "col_sha256"}
MATRIX_KEYS = {"matrix_pp", "pair_counts", "row_means_pp"}


def pc_of(n: int, pairs: int) -> list:
    """Cell ``n``'s pentanomial (rows outer) at ``pairs`` pairs: distinct a cell, every bucket used at 500."""
    if pairs < 100:
        return [0, 0, pairs - 1, 0, 1]
    a, b, d, e = n % 7, (3 * n) % 11, (5 * n) % 13, 200 + n % 17
    return [a, b, pairs - a - b - d - e, d, e]


def score_pp(pc) -> float:
    """Wins plus half the draws over the games, in pp, of a pentanomial (4 = WW, 3 = WD, 2 = WL, 1 = LD, 0 = LL)."""
    w, d = 2 * pc[4] + pc[3] + pc[2], pc[3] + pc[1]
    return 100.0 * (w + d / 2) / (2 * sum(pc))


def regime_of(panel):
    """The regime a leg's rows carry: the pool's, or one whose team set is the panel's."""
    if panel is None:
        return T.regime()
    return T.regime(team_set=S.team_set_id({"kind": "registered_panel", "panel": panel}),
                    team_source=f"registered panel {panel} (stand-in): both sides draw from the panel")


def plan_in(w, leg: str = "forum72", **kw):
    work = w.tmp / f"work_{leg}{'_reh' if 'rehearsal_pairs' in kw else ''}{kw.get('registration', '')}"
    cells, shas = C.plan(leg, **kw)
    XC.write_plan(work, cells, shas)
    return SimpleNamespace(work=work, ledger=w.tmp / "ledger", shas=shas, cells=cells, tmp=w.tmp)


@pytest.fixture()
def planned(small):  # noqa: F811
    """The first panel leg planned in the small world (5 x 2): ``.work``, ``.ledger``, ``.shas``, ``.cells``."""
    return plan_in(small)


def register(ledger: Path, shas) -> L.LedgerWriter:
    w = L.LedgerWriter(ledger, producer="h2h")
    w.register_family(shas["family"], decision_kind="ab_verdict", protocol=C.PROTOCOL, commit=C.PLAY_PIN,
                      rule=C.family_rule(shas))
    return w


def play(ledger: Path, shas, *, cells=None, skip=(), edit=None, voided=None, panel="plan", extra=()) -> None:
    """Record the leg's rows: one row a cell, cell ``n`` (rows outer) with pentanomial ``cells[n]`` (default
    :func:`pc_of`). ``skip`` leaves cells out; ``voided[n]`` pairs of cell ``n`` are voided (two aborted games
    each); ``edit(n, row)`` changes a row before it is appended; ``panel`` is the panel whose regime the rows carry
    (default: the plan's); ``extra`` is (player sha256, opponent sha256) cells outside the plan. Every row carries
    the schedule seed of the leg's play argv (:func:`main.refcal.cross.play_argv`'s ``--seed``)."""
    w = register(ledger, shas)
    req = w.open_request(shas["request"], kind="adhoc", purpose="ab", family=shas["family"])
    argv = C.play_argv("PY", Path("."), shas, "cuda", ledger)        # the stand-in play tool records the seed it is
    seed = int(argv[argv.index("--seed") + 1])                       # handed, as ``main.h2h play-many`` does
    reg = regime_of(shas["panel"] if panel == "plan" else panel)
    todo = [(n, r, c) for n, (r, c) in enumerate((r, c) for r in shas["rows"] for c in shas["cols"])
            if n not in skip]
    todo += [(-1 - k, r, c) for k, (r, c) in enumerate(extra)]
    for n, r, c in todo:
        pc = (cells or {}).get(n) or pc_of(max(n, 0), shas["pairs"])
        v = (voided or {}).get(n, 0)
        row = T.make_row(w.next_row_id(), request=req, batch=0, pc=pc, p=r, o=c, purpose="ab", voided=v,
                         aborted=2 * v, reg=dict(reg), schedule_key=f"h2h:{r}:{c}", ts=S.utc_now())
        row["commit"] = C.PLAY_PIN
        row["seed"]["schedule_seed"] = seed
        row["compute"].update(device="cuda", backend="graph")
        if edit is not None:
            edit(n, row)
        assert L.validate_row(row) == []
        claim = w.claim(req["request_id"], batch=0, player=r, opponent=c, regime_id=row["regime"]["regime_id"],
                        expected_wall_s=10)
        w.append_row(row, claim)
    w.close()


# -------------------------------------------------------------------------------------- the restated protocol
def test_the_protocol_is_x73s_cross_at_the_same_pin():
    assert C.PLAY_PIN == SP.PLAY_PIN == X73.PLAY_PIN != XC.PLAY_PIN and C.PLAY_PIN.startswith("15136b61")
    assert (C.PAIRS, C.BATCH_PAIRS, C.SCHEDULE_SEED, C.PROTOCOL, C.LABEL) == (
        500, X73.BATCH_PAIRS, X73.SCHEDULE_SEED, X73.PROTOCOL, "g1_refcal")
    assert (C.BATCH_PAIRS, C.SCHEDULE_SEED) == (500, 0) == (XC.BATCH_PAIRS, XC.SCHEDULE_SEED)
    assert C.VENUES is X73.VENUES and C.CrossRefused is XC.CrossRefused and C.HOLD_FILE == X73.HOLD_FILE
    assert (C.EXIT_OK, C.EXIT_USAGE, C.EXIT_REFUSED, C.EXIT_PLAY, C.EXIT_HOLD, C.EXIT_INCONCLUSIVE, C.EXIT_ROWS) == (
        X73.EXIT_OK, X73.EXIT_USAGE, X73.EXIT_REFUSED, X73.EXIT_PLAY, X73.EXIT_HOLD, X73.EXIT_INCONCLUSIVE,
        X73.EXIT_ROWS) == (0, 2, 3, 4, 5, 6, 7)
    families = [SP.leg_names(leg)[0] for leg in SP.LEGS]
    assert len({*families, SP.REHEARSAL_FAMILY, X73.FAMILY, X73.REPORTED_FAMILY, X73.REHEARSAL_FAMILY}) == 8
    assert "designs/tools/refcal_tools.md" in C.VOID_CITE and repo_path("designs/tools/refcal_tools.md").is_file()
    assert C.REPORT_SCHEMA == "g1_refcal_leg_v1"


def test_the_rows_are_read_under_the_terms_the_cells_are_read_under():
    import main.h2h.cross as HX

    assert dataclasses.replace(C.ROWS_READ, name=HX.FAMILY_READ_OFF.name) == HX.FAMILY_READ_OFF
    assert C.ROWS_READ.name == "main.refcal.cross.rows" != HX.FAMILY_READ_OFF.name
    assert C.ROWS_READ.regime.protocol == C.PROTOCOL


@pytest.mark.parametrize("leg", SP.LEGS)
def test_the_play_argv_is_x73s_plus_the_panel_on_a_panel_leg_and_none_on_the_pool(small, leg):  # noqa: F811
    p = plan_in(small, leg)
    mine = C.play_argv("PY", p.work, p.shas, "cuda", p.ledger)
    theirs = X73.play_argv("PY", p.work, p.shas, "cuda", p.ledger)
    assert mine[mine.index("--label") + 1] == "g1_refcal" and theirs[theirs.index("--label") + 1] == X73.LABEL
    mine[mine.index("--label") + 1] = X73.LABEL
    if leg == "pool":
        assert mine == theirs and "--panel" not in mine and p.shas["panel"] is None
    else:
        assert mine == theirs + ["--panel", leg] and mine.count("--panel") == 1 and p.shas["panel"] == leg
    assert mine[:4] == ["PY", "-m", "main.h2h", "play-many"]
    assert mine[mine.index("--cells") + 1] == str(p.work / "cells_plan.json")
    assert mine[mine.index("--pairs") + 1] == "500" and mine[mine.index("--batch-pairs") + 1] == "500"
    assert mine[mine.index("--seed") + 1] == "0" and mine[mine.index("--purpose") + 1] == "ab"
    assert mine[mine.index("--family") + 1] == f"refcal_{leg}_h2h"
    assert mine[mine.index("--request") + 1] == f"refcal_{leg}"
    assert mine[mine.index("--oracle-reveal-mode") + 1] == "off" and mine[mine.index("--out") + 1] == str(p.ledger)
    reh = plan_in(small, leg, rehearsal_pairs=2)
    argv = C.play_argv("PY", reh.work, reh.shas, "cpu", reh.ledger)
    assert argv[argv.index("--label") + 1] == "refcal_rehearsal" and argv[argv.index("--pairs") + 1] == "2"
    assert argv[argv.index("--batch-pairs") + 1] == "2" and ("--panel" in argv) == (leg != "pool")


# ------------------------------------------------------------------------------------------------------ the plan
def test_the_plan_is_329_cells_rows_outer_on_the_manifests_files(world):  # noqa: F811
    cal, ref = world.doc["calibrated"], world.doc["references"]
    for leg in SP.LEGS:
        p = plan_in(world, leg)
        assert p.cells == [[r["path"], c["path"]] for r in cal for c in ref] and len(p.cells) == 329
        assert json.loads((p.work / "cells_plan.json").read_text()) == p.cells
        s = p.shas
        assert set(s) == {"cross", "leg", "panel", "pairs", "batch_pairs", "family", "request", "rehearsal",
                          "play_pin", "rows", "cols", "row_ids", "col_ids", "row_files", "col_files", "row_steps"}
        assert (s["cross"], s["leg"], s["panel"], s["pairs"], s["batch_pairs"], s["family"], s["request"],
                s["rehearsal"], s["play_pin"]) == (
            f"refcal_{leg}", leg, None if leg == "pool" else leg, 500, 500, f"refcal_{leg}_h2h", f"refcal_{leg}",
            False, C.PLAY_PIN)
        assert (s["rows"], s["row_ids"], s["row_files"], s["row_steps"]) == (
            [e["sha256"] for e in cal], [e["id"] for e in cal], [e["path"] for e in cal], [e["step"] for e in cal])
        assert (s["cols"], s["col_ids"], s["col_files"]) == (
            [e["sha256"] for e in ref], [e["id"] for e in ref], [e["path"] for e in ref])
        assert (len(s["rows"]), len(s["cols"])) == (47, 7) and C.plan_problem(s) is None
        assert C.family_rule(s) == SP.family_rule(leg)


def test_a_rehearsal_plans_the_first_file_of_each_family_under_its_own_names(world):  # noqa: F811
    for n in (0, 500, 501, -1):
        with pytest.raises(SP.SpecError, match="--rehearsal-pairs"):
            C.plan("p72", rehearsal_pairs=n)
    cells, s = C.plan("p72", rehearsal_pairs=2)
    rows = [e for e in world.doc["calibrated"] if e["id"] in ("b200_s5101", "c0_s3501", "s300_s7321")]
    assert s["row_ids"] == ["b200_s5101", "c0_s3501", "s300_s7321"] == [e["id"] for e in rows]
    assert cells == [[r["path"], c["path"]] for r in rows for c in world.doc["references"]] and len(cells) == 21
    assert len({f for c in cells for f in c}) == 10
    assert (s["pairs"], s["batch_pairs"], s["family"], s["request"], s["rehearsal"], s["cross"], s["panel"]) == (
        2, 2, "refcal_rehearsal_h2h", "refcal_rehearsal_p72", True, "refcal_p72", "p72")
    assert C.family_rule(s) == SP.REHEARSAL_RULE and C.plan_problem(s) is None
    with pytest.raises(SP.SpecError, match="leg 'home72' is not one of"):
        C.plan("home72")


def test_a_moved_or_edited_file_refuses_the_plan(world, capsys):  # noqa: F811
    row, col = world.doc["calibrated"][21], world.doc["references"][6]
    Path(col["path"]).write_bytes(b"another final")
    with pytest.raises(SP.SpecError, match=rf"{col['id']}: .*the file moved"):
        C.plan("forum72")
    work = world.tmp / "refused"
    assert C.main(["plan", "--leg", "pool", "--work-dir", str(work)]) == C.EXIT_REFUSED
    assert "the file moved" in capsys.readouterr().err and not work.exists()
    Path(col["path"]).write_bytes(f"refcal stand-in {col['id']}".encode())
    C.plan("forum72")
    Path(row["path"]).rename(Path(row["path"]).with_name("moved.zip"))
    with pytest.raises(SP.SpecError, match=rf"{row['id']}: .*is GONE .*nothing is substituted"):
        C.plan("forum72")
    C.plan("forum72", rehearsal_pairs=2)                              # a rehearsal does not name that row
    # a manifest that is not the registered one refuses every plan
    world.path.write_text(json.dumps(dict(world.doc, pairs=4000)))
    with pytest.raises(SP.SpecError, match="names {'pairs': 4000}"):
        C.plan("forum72", rehearsal_pairs=2)


def test_a_work_dir_belongs_to_one_leg(planned, small):  # noqa: F811
    XC.write_plan(planned.work, planned.cells, planned.shas)          # the same plan: fine
    for other in (C.plan("p72"), C.plan("pool"), C.plan("forum72", rehearsal_pairs=2)):
        with pytest.raises(C.CrossRefused) as exc:
            XC.write_plan(planned.work, *other)
        assert exc.value.code == C.EXIT_HOLD
    assert json.loads((planned.work / "shas.json").read_text()) == planned.shas


# ------------------------------------------------------------------------------------------------------ the read
def check_whole(p, rec, n_rows: int, n_cols: int) -> None:
    rep = json.loads((p.work / "report.json").read_text())
    pcs = [[pc_of(n_cols * i + j, 500) for j in range(n_cols)] for i in range(n_rows)]
    assert set(rep) == REPORT_KEYS | MATRIX_KEYS
    assert rep["pair_counts"] == pcs and all(sum(pc) == 500 for line in pcs for pc in line)
    assert [len(line) for line in rep["matrix_pp"]] == [n_cols] * n_rows
    for i in range(n_rows):
        for j in range(n_cols):
            assert rep["matrix_pp"][i][j] == pytest.approx(score_pp(pcs[i][j]), abs=1e-9)
    assert len({x for line in rep["matrix_pp"] for x in line}) > 1
    assert rep["row_means_pp"] == [math.fsum(line) / n_cols for line in rep["matrix_pp"]]
    assert (rep["schema"], rep["decides"], rep["read"], rep["rehearsal"], rep["inconclusive"]) == (
        "g1_refcal_leg_v1", "nothing", True, False, [])
    assert (rep["cross"], rep["leg"], rep["panel"], rep["pairs"], rep["family"], rep["request"], rep["play_pin"]) == (
        "refcal_forum72", "forum72", "forum72", 500, "refcal_forum72_h2h", "refcal_forum72", C.PLAY_PIN)
    assert rep["games"] == 1000 * n_rows * n_cols
    assert rep["played_on"] == [{"device": "cuda", "backend": "graph", "rows": n_rows * n_cols}]
    assert rep["regime_ids"] == [regime_of("forum72")["regime_id"]] != [regime_of(None)["regime_id"]]
    assert (rep["row_ids"], rep["row_sha256"], rep["col_ids"], rep["col_sha256"]) == (
        p.shas["row_ids"], p.shas["rows"], p.shas["col_ids"], p.shas["cols"])
    assert (rec["outcome"], rec["n_cells_read"]) == ("READ", n_rows * n_cols)
    assert rec["team_sources"] == [regime_of("forum72")["team_source"]] and rec["read_at"]
    assert {k: rec[k] for k in rep} == rep
    # no statistic, no class, and nothing a rule of another registration can take
    assert not {"class", "label", "outcome", "verdict", "h_pp", "delta_hat_pp", "interval90_pp"} & set(rep)
    assert not any((p.work / f).exists() for f in ("h.json", "d.json", "gf.json"))
    banked = json.loads((p.work / "cells.json").read_text())
    assert [c["n_pairs"] for c in banked] == [500] * (n_rows * n_cols) and banked == rec["cells"]


def test_the_read_reports_the_matrix_the_pair_counts_and_the_row_means_and_no_class(planned):
    import main.h2h.cross as HX

    play(planned.ledger, planned.shas)
    rec = C.read(planned.work, planned.ledger)
    check_whole(planned, rec, 5, 2)
    rep = json.loads((planned.work / "report.json").read_text())
    assert rep["matrix_pp"][0][0] == pytest.approx(100.0 * (2 * 200 + 300) / 1000, abs=1e-9)     # [0, 0, 300, 0, 200]
    # the cells are look_cells' (the same declared terms), read under the request's one regime
    assert C.request_cells(planned.ledger, "refcal_forum72_h2h", "refcal_forum72", rep["regime_ids"][0]) == (
        HX.look_cells(planned.ledger, "refcal_forum72_h2h", "refcal_forum72", C.PROTOCOL))
    said = []
    assert C._report(rec, said.append) == C.EXIT_OK
    assert (f"refcal_forum72 (decides nothing): READ; 10 cell(s) read, 10000 games; regime "
            f"{rep['regime_ids'][0]}") in said[0]
    grand = math.fsum(x for line in rep["matrix_pp"] for x in line) / 10
    assert f"grand mean {grand:.2f} pp over the 5 x 2 matrix at 500 pairs a cell" in said[1] and "no class" in said[1]
    # a spent look is re-derived from the ledger, the same report
    assert C.read(planned.work, planned.ledger)["matrix_pp"] == rep["matrix_pp"]


def test_the_read_at_the_registered_shape_is_47_by_7(world):  # noqa: F811
    p = plan_in(world)
    play(p.ledger, p.shas)
    rec = C.read(p.work, p.ledger)
    check_whole(p, rec, 47, 7)
    assert (len(rec["matrix_pp"]), len(rec["pair_counts"]), len(rec["pair_counts"][46]), len(rec["pair_counts"][46][6]),
            len(rec["row_means_pp"]), rec["games"]) == (47, 47, 7, 5, 47, 329_000)


def test_the_pool_leg_reads_under_the_pools_regime_with_no_panel(small):  # noqa: F811
    p = plan_in(small, "pool")
    play(p.ledger, p.shas)
    rec = C.read(p.work, p.ledger)
    assert (rec["outcome"], rec["read"], rec["panel"], rec["leg"]) == ("READ", True, None, "pool")
    assert rec["regime_ids"] == [regime_of(None)["regime_id"]] and rec["team_sources"] == ["pool"]


@pytest.mark.parametrize("leg, played, why", [
    ("forum72", "p72", "do not all draw from the registered panel forum72"),      # another panel's teams
    ("forum72", None, "do not all draw from the registered panel forum72"),       # --panel did not take effect
    ("pool", "forum72", "the pool leg's rows name a registered panel"),           # a panel played as the pool leg
])
def test_rows_whose_team_source_is_not_the_legs_are_never_read_as_the_leg(small, leg, played, why):  # noqa: F811
    """``--panel`` is a leg's one lever: a whole matrix under the wrong team source is INCONCLUSIVE, never a read."""
    p = plan_in(small, leg)
    play(p.ledger, p.shas, panel=played)
    rec = C.read(p.work, p.ledger)
    rep = json.loads((p.work / "report.json").read_text())
    assert (rec["outcome"], rep["read"], len(rec["regime_ids"])) == ("INCONCLUSIVE", False, 1)
    assert len(rep["inconclusive"]) == 1 and why in rep["inconclusive"][0]
    assert "matrix_pp" not in rep and "pair_counts" not in rep
    assert C.team_source_problem(p.shas["panel"], [{"regime": regime_of(p.shas["panel"])}]) is None


def _short(n: int, by: int) -> list:
    """Cell ``n``'s pentanomial with ``by`` pairs taken out of its fullest bucket."""
    pc = pc_of(n, 500)
    pc[pc.index(max(pc))] -= by
    return pc


#: (the rows played, a reason the read gives, does a planned batch lack a row)
NOT_READ = [
    ({"skip": (4,)}, "missing cell", True),
    ({"skip": tuple(range(1, 10))}, "missing cell", True),
    ({"cells": {4: _short(4, 1)}}, "499 completed pairs < 500", True),
    ({"cells": {4: _short(4, -1)}}, "501 completed pairs > the registered 500", False),
    ({"voided": {7: 1}}, "1 voided pair(s) and 2 aborted game(s) on record", False),
    ({"cells": {7: _short(7, 10)}, "voided": {7: 10}}, "10 voided pair(s) and 20 aborted game(s) on record", False),
    ({"cells": {7: _short(7, 10)}, "voided": {7: 10}}, "490 completed pairs < 500", False),
    ({"cells": {3: _short(3, 200)}, "voided": {3: 200}}, "aborted 400 of 1000 attempted games > 25 %", False),
    ({"extra": [("f" * 64, "e" * 64)]}, "1 cell(s) outside the declared rows", False)]


@pytest.mark.parametrize("kw, why, resumable", NOT_READ)
def test_a_cell_missing_voided_extra_or_not_exactly_500_pairs_is_inconclusive_with_no_matrix(planned, kw, why,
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
    assert rec["outcome"] == "INCONCLUSIVE" and rep["read"] is False and set(rep) == REPORT_KEYS
    assert not any(k.endswith(("matrix_pp", "pair_counts", "row_means_pp")) for k in rep)
    assert any(why in r for r in rep["inconclusive"]), rep["inconclusive"]
    assert C._report(rec, lambda _m: None) == C.EXIT_INCONCLUSIVE


def test_a_second_regime_in_the_legs_request_is_inconclusive_and_no_cell_is_pooled(planned, capsys, monkeypatch):
    other = planned.tmp / "another_ledger"
    play(other, planned.shas, skip=(8, 9))
    with pytest.raises(L.RequestSpecError, match="one regime per request"):      # the ledger's own writer refuses it
        play(other, planned.shas, skip=tuple(range(8)), panel="p72")
    play(planned.ledger, planned.shas, skip=(8, 9))
    # ... so the reader's guard is for rows no such writer checked: two cells on another panel, written unchecked
    with monkeypatch.context() as unchecked:
        unchecked.setattr(L.LedgerWriter, "_check_against_request", staticmethod(lambda _st, _row: None))
        play(planned.ledger, planned.shas, skip=tuple(range(8)), panel="p72")
    ids = sorted(regime_of(p)["regime_id"] for p in ("forum72", "p72"))
    assert len(set(ids)) == 2
    rows = C.request_rows(planned.ledger, planned.shas["family"], planned.shas["request"])
    assert len(rows) == 10 and C.regime_ids(rows) == ids and C.unplayed(planned.shas, rows) == []
    C.venue_check(planned.shas, "cuda", planned.ledger)               # the rows are named, the check does not fail
    rec = C.read(planned.work, planned.ledger)
    rep = json.loads((planned.work / "report.json").read_text())
    assert (rec["outcome"], rep["read"], rep["regime_ids"], rec["n_cells_read"], rep["games"]) == (
        "INCONCLUSIVE", False, ids, 0, 0)
    assert len(rep["inconclusive"]) == 2 and f"holds rows under 2 regimes {ids}" in rep["inconclusive"][0]
    assert "do not all draw from the registered panel forum72" in rep["inconclusive"][1]   # p72's rows, named too
    assert "never pooled" in rep["inconclusive"][0] and set(rep) == REPORT_KEYS
    assert json.loads((planned.work / "cells.json").read_text()) == [] and len(rec["team_sources"]) == 2
    assert C.main(["read", "--work-dir", str(planned.work), "--ledger-root", str(planned.ledger)]) == (
        C.EXIT_INCONCLUSIVE)
    assert "INCONCLUSIVE; 0 cell(s) read, 0 games; regime " + ", ".join(ids) in capsys.readouterr().out


def test_the_rehearsal_family_holds_a_regime_a_leg_and_each_leg_reads_its_own(small):  # noqa: F811
    legs = [plan_in(small, leg, rehearsal_pairs=2) for leg in ("forum72", "pool")]
    for p in legs:
        play(p.ledger, p.shas)
    for p, panel in zip(legs, ("forum72", None)):
        rec = C.read(p.work, p.ledger)
        assert (rec["outcome"], rec["regime_ids"], rec["n_cells_read"]) == (
            "REHEARSAL", [regime_of(panel)["regime_id"]], 6)
        C.venue_check(p.shas, "cuda", p.ledger)
    with pytest.raises(L.MixedRegimeError):                          # the family as ONE read is two regimes
        L.read(C.ROWS_READ, root=legs[0].ledger, family="refcal_rehearsal_h2h")


def test_a_cell_with_a_batch_still_to_play_is_a_hold_and_accepting_it_needs_an_earlier_hold(planned, capsys):
    play(planned.ledger, planned.shas, skip=(4, 9))
    rows = C.request_rows(planned.ledger, planned.shas["family"], planned.shas["request"])
    assert C.unplayed(planned.shas, rows) == [
        "c0_s3501 vs x67_s6701: 0 of 500 planned pairs hold a row",
        "s620_s7383 vs x67_s6702: 0 of 500 planned pairs hold a row"]
    with pytest.raises(C.CrossRefused) as exc:                        # accepting before any hold: usage
        C.read(planned.work, planned.ledger, accept_incomplete=True)
    assert exc.value.code == C.EXIT_USAGE and "--accept-incomplete is taken only after" in str(exc.value)
    assert not any((planned.work / f).exists() for f in ("report.json", "read.json", C.HOLD_FILE))
    args = ["read", "--work-dir", str(planned.work), "--ledger-root", str(planned.ledger)]
    assert C.main(args) == C.EXIT_HOLD and "2 planned cell(s) have a batch with no row" in capsys.readouterr().err
    held = json.loads((planned.work / C.HOLD_FILE).read_text())
    assert len(held) == 1 and len(held[0]["unplayed"]) == 2 and not (planned.work / "read.json").exists()
    play(planned.ledger, planned.shas, skip=tuple(n for n in range(10) if n not in (4, 9)))  # the re-run's batches
    assert C.unplayed(planned.shas, C.request_rows(planned.ledger, planned.shas["family"],
                                                   planned.shas["request"])) == []
    assert C.main(args) == C.EXIT_OK and "READ; 10 cell(s) read" in capsys.readouterr().out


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


def test_no_row_is_a_refusal_and_the_venue_check_holds_a_leg_to_its_first_device(planned):
    with pytest.raises(C.CrossRefused) as exc:                        # the family was never registered here
        C.read(planned.work, planned.ledger)
    assert exc.value.code == C.EXIT_ROWS and "the look is not spent" in str(exc.value)
    register(planned.ledger, planned.shas).close()
    with pytest.raises(C.CrossRefused) as exc:
        C.read(planned.work, planned.ledger)
    assert exc.value.code == C.EXIT_ROWS and "holds no row" in str(exc.value)
    assert not (planned.work / "read.json").exists() and not (planned.work / C.HOLD_FILE).exists()
    play(planned.ledger, planned.shas, skip=(2,), edit=lambda n, row: row["compute"].update(device="cuda:0"))
    C.venue_check(planned.shas, "cuda", planned.ledger)
    with pytest.raises(C.CrossRefused) as exc:
        C.venue_check(planned.shas, "cpu", planned.ledger)
    assert exc.value.code == C.EXIT_ROWS and "never on 'cpu'" in str(exc.value)


@pytest.mark.parametrize("change", [
    {"pairs": 2000}, {"batch_pairs": 250}, {"family": "refcal_p72_h2h"}, {"request": "refcal_forum72_again"},
    {"leg": "p72"}, {"leg": "home72"}, {"panel": None}, {"panel": "p72"}, {"cross": "refcal_p72"},
    {"play_pin": XC.PLAY_PIN}, {"rows": ["a" * 64]}, {"cols": ["a" * 64, "b" * 64]}, {"row_ids": ["b200_s5101"]},
    {"rehearsal": True, "pairs": 2},                                 # a rehearsal under a registered family
    {"rehearsal": True, "pairs": 2, "batch_pairs": 2, "family": "refcal_rehearsal_h2h",
     "request": "refcal_rehearsal_forum72"}])                        # a rehearsal on the registered rows
def test_the_read_refuses_a_plan_that_is_not_the_registered_leg(planned, change):
    (planned.work / "shas.json").write_text(json.dumps(dict(planned.shas, **change)))
    play(planned.ledger, planned.shas)
    with pytest.raises(C.CrossRefused) as exc:
        C.read(planned.work, planned.ledger)
    assert exc.value.code == C.EXIT_REFUSED and not (planned.work / "read.json").exists()


def test_a_rehearsal_plan_of_the_registered_count_or_more_is_not_a_rehearsal(small):  # noqa: F811
    p = plan_in(small, "forum72", rehearsal_pairs=2)
    assert C.plan_problem(p.shas) is None
    for pairs in (500, 0, 501, "2"):
        assert "is not in 1..499" in str(C.plan_problem(dict(p.shas, pairs=pairs, batch_pairs=pairs)))
    assert "row_ids, rows differ" in str(C.plan_problem(dict(p.shas, rows=p.shas["rows"][:2],
                                                              row_ids=p.shas["row_ids"][:2])))


# ---------------------------------------------------------------------------------------------------- the driver
class Runner:
    """``subprocess.run`` recorded: git answers as told, the load step answers ``LOAD-OK`` for every file not in
    ``unloadable``, ``family-register`` registers in the test's ledger, the play records ``self.rows`` (keyword
    arguments of :func:`play`) under the regime of the argv's ``--panel`` and exits ``self.play_rc``."""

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
            rc = self.register_rc
            if rc == 0:
                w = L.LedgerWriter(self.ledger, producer="ledger_cli")
                try:
                    w.register_family(argv[argv.index("--id") + 1], decision_kind="ab_verdict",
                                      rule=argv[argv.index("--rule") + 1], protocol=argv[argv.index("--protocol") + 1],
                                      commit=argv[argv.index("--commit") + 1])
                except L.RequestSpecError:              # the family is registered with other terms: the CLI exits 1
                    rc = 1
                w.close()
            return SimpleNamespace(returncode=rc)
        if self.play_rc == 0 and self.rows is not None:
            shas = json.loads((Path(argv[argv.index("--cells") + 1]).parent / "shas.json").read_text())
            panel = argv[argv.index("--panel") + 1] if "--panel" in argv else None
            play(self.ledger, shas, **{"panel": panel, **self.rows})
        return SimpleNamespace(returncode=self.play_rc)


def driven_in(w, monkeypatch):
    monkeypatch.delenv("TORCHINDUCTOR_CACHE_DIR", raising=False)
    monkeypatch.setenv("CUDA_VISIBLE_DEVICES", "0")                # the caller's shell sees the card
    return SimpleNamespace(world=w, tmp=w.tmp, ledger=w.tmp / "ledger",
                           kw=dict(ledger_root=w.tmp / "ledger", py="PY", cpus="5-7"))


@pytest.fixture()
def driven(small, monkeypatch):  # noqa: F811
    return driven_in(small, monkeypatch)


def test_drive_plans_loads_all_54_at_the_pin_registers_plays_and_reads_once(world, monkeypatch):  # noqa: F811
    driven = driven_in(world, monkeypatch)                          # noqa: F811
    work, pin = driven.tmp / "work", driven.tmp / "pin"
    run = Runner(driven.ledger, rows={})
    assert C.drive("heldout72_hpfix", pin, work, "cuda", run=run, **driven.kw) == C.EXIT_OK
    argvs = [c[0] for c in run.calls]
    assert [a[:4] for a in argvs[:2]] == [["git", "-C", str(pin), "rev-parse"], ["git", "-C", str(pin), "status"]]
    assert argvs[1][4:] == ["--porcelain", "--untracked-files=no", "--", "src", "data"]
    shas = json.loads((work / "shas.json").read_text())
    files = sorted(shas["row_files"] + shas["col_files"])
    load, lkw = run.calls[2]
    ops = repo_path("scripts", "ops")
    assert load == ["nice", "-n", "19", "taskset", "-c", "5-7", str(ops / "mem_cap.sh"), "--max-s", "600", "12", "PY",
                    "-c", X73.LOAD_SNIPPET, *files] and len(files) == 54
    assert lkw["env"]["CUDA_VISIBLE_DEVICES"] == "" and lkw["cwd"] == str(pin)       # the load is on the CPU
    reg, kw = run.calls[3]
    assert reg == ["PY", "-m", "main.eval_ledger", "family-register", "--root", str(driven.ledger), "--id",
                   "refcal_heldout72_hpfix_h2h", "--decision-kind", "ab_verdict", "--rule",
                   SP.family_rule("heldout72_hpfix"), "--protocol", "gen3_eval_protocol_v1_h2h", "--commit",
                   C.PLAY_PIN]
    played, pkw = run.calls[4]
    assert played == X73.venue_argv(C.play_argv("PY", work, shas, "cuda", driven.ledger), "cuda", "5-7")
    assert played[:3] == [str(ops / "gpu_lock.sh"), str(ops / "mem_cap.sh"), "32"]   # the card, with no run bound
    assert played[-2:] == ["--panel", "heldout72_hpfix"]
    for k in (lkw, kw, pkw):                             # the pin's code loads, registers and plays
        assert k["cwd"] == str(pin) and k["env"]["PYTHONPATH"] == str(pin / "src")
        assert k["env"]["GEN3AI_SHARED_COMPILE_CACHE"] == "0"
    assert pkw["env"]["TORCHINDUCTOR_CACHE_DIR"] == str(work / "inductor_cache")
    assert pkw["env"]["CUDA_VISIBLE_DEVICES"] == "0"               # the play keeps the caller's card
    rep = json.loads((work / "report.json").read_text())
    assert len(run.calls) == 5 and rep["read"] and len(rep["matrix_pp"]) == 47 and rep["games"] == 329_000
    assert rep["regime_ids"] == [regime_of("heldout72_hpfix")["regime_id"]]
    log = (work / "run.log").read_text()
    assert "play: " in log and "(decides nothing): READ; 329 cell(s) read" in log and "no class" in log
    assert "329 cells x 500 pairs on cuda; panel heldout72_hpfix" in log and "54 files load at the pin" in log
    # ONE look: a second drive plays nothing and holds
    again = Runner(driven.ledger, rows={})
    assert C.drive("heldout72_hpfix", pin, work, "cuda", run=again, **driven.kw) == C.EXIT_HOLD and again.calls == []
    assert "ONE look is spent" in (work / "run.log").read_text()


def test_drive_on_cpu_is_niced_on_the_agent_cores_and_hides_the_card_and_the_pool_has_no_panel(driven, monkeypatch):
    monkeypatch.setenv("TORCHINDUCTOR_CACHE_DIR", "/fresh/cache")
    run = Runner(driven.ledger, rows={"edit": lambda n, row: row["compute"].update(device="cpu", backend="eager")})
    assert C.drive("pool", driven.tmp / "pin", driven.tmp / "work", "cpu", run=run, **driven.kw) == C.EXIT_OK
    played, kw = run.calls[4]
    assert played[:6] == ["nice", "-n", "19", "taskset", "-c", "5-7"] and played[-4:] == ["--threads", "3",
                                                                                         "--torch-threads", "3"]
    assert kw["env"]["CUDA_VISIBLE_DEVICES"] == "" and played[played.index("--device") + 1] == "cpu"
    assert kw["env"]["TORCHINDUCTOR_CACHE_DIR"] == "/fresh/cache" and "--panel" not in played
    assert "panel none (the pool)" in (driven.tmp / "work" / "run.log").read_text()


@pytest.mark.parametrize("runner, code, n_calls", [
    (dict(head="0" * 40), C.EXIT_HOLD, 1),
    (dict(head=XC.PLAY_PIN), C.EXIT_HOLD, 1),                        # X72's play pin is not this cross's
    (dict(dirty=" M src/main/h2h/play.py\n"), C.EXIT_HOLD, 2),
    (dict(unloadable=("c0_s3501",)), C.EXIT_HOLD, 3),
    (dict(register_rc=2), C.EXIT_REFUSED, 4),
    (dict(play_rc=1, rows={}), C.EXIT_PLAY, 5),
    (dict(rows={"skip": (0,)}), C.EXIT_HOLD, 5),
    (dict(rows={"voided": {0: 1}}), C.EXIT_INCONCLUSIVE, 5),
    (dict(rows={"edit": _other_venue}), C.EXIT_ROWS, 5),
])
def test_drives_exit_codes(driven, runner, code, n_calls):
    work = driven.tmp / "work"
    run = Runner(driven.ledger, **runner)
    assert C.drive("forum72", driven.tmp / "pin", work, "cuda", run=run, **driven.kw) == code
    assert len(run.calls) == n_calls
    assert (work / "read.json").exists() == (code in (C.EXIT_OK, C.EXIT_INCONCLUSIVE))    # else the look is not spent
    assert (work / C.HOLD_FILE).exists() == bool(runner.get("play_rc") or "skip" in (runner.get("rows") or {}))
    if code == C.EXIT_PLAY:                               # an interrupted play is RESUMED by the next drive
        ok = Runner(driven.ledger, rows={})
        assert C.drive("forum72", driven.tmp / "pin", work, "cuda", run=ok, **driven.kw) == C.EXIT_OK
    if runner.get("unloadable"):                          # a file the pin cannot load: named, nothing registered
        text = (work / "run.log").read_text()
        assert "HOLD (exit 5)" in text and "c0_s3501" in text and "[ModelVersion] FATAL" in text
        assert not driven.ledger.exists()


def test_drive_refuses_before_the_pin_loads_when_a_file_is_gone(driven):
    Path(driven.world.doc["references"][1]["path"]).unlink()
    work = driven.tmp / "work"
    run = Runner(driven.ledger, rows={})
    assert C.drive("p72", driven.tmp / "pin", work, "cuda", run=run, **driven.kw) == C.EXIT_REFUSED
    assert len(run.calls) == 2 and not (work / "shas.json").exists()                 # the two git calls only
    assert "x67_s6702" in (work / "run.log").read_text() and "is GONE" in (work / "run.log").read_text()


def test_drive_holds_on_a_dropped_batch_and_the_re_run_plays_it_and_reads(driven):
    work, pin = driven.tmp / "work", driven.tmp / "pin"
    first = Runner(driven.ledger, rows={"skip": (1,)})
    assert C.drive("forum72", pin, work, "cuda", run=first, **driven.kw) == C.EXIT_HOLD
    assert not (work / "read.json").exists() and (work / C.HOLD_FILE).is_file()
    again = Runner(driven.ledger, rows={"skip": tuple(n for n in range(10) if n != 1)})
    assert C.drive("forum72", pin, work, "cuda", run=again, **driven.kw) == C.EXIT_OK
    assert json.loads((work / "report.json").read_text())["read"] is True
    # --accept-incomplete is never taken in a work dir that did not hold first
    assert C.drive("p72", pin, driven.tmp / "fresh", "cuda", run=Runner(driven.ledger, rows={}),
                   accept_incomplete=True, **driven.kw) == C.EXIT_USAGE
    # after a hold, it reads the leg as it stands: INCONCLUSIVE, the look spent
    held = driven.tmp / "held"
    assert C.drive("p72", pin, held, "cuda", run=Runner(driven.ledger, rows={"skip": (3,)}), **driven.kw) == (
        C.EXIT_HOLD)
    assert C.drive("p72", pin, held, "cuda", run=Runner(driven.ledger, play_rc=1), accept_incomplete=True,
                   **driven.kw) == C.EXIT_INCONCLUSIVE
    assert json.loads((held / "read.json").read_text())["outcome"] == "INCONCLUSIVE"


def test_drive_refuses_to_start_on_the_other_venue_and_an_unknown_device(driven):
    work, pin = driven.tmp / "work", driven.tmp / "pin"
    shas = C.plan("forum72")[1]
    play(driven.ledger, shas, skip=tuple(range(1, 10)),
         edit=lambda n, row: row["compute"].update(device="cpu", backend="eager"))
    run = Runner(driven.ledger, rows={})
    assert C.drive("forum72", pin, work, "cuda", run=run, **driven.kw) == C.EXIT_ROWS and len(run.calls) == 4
    assert C.drive("forum72", pin, work, "mps", run=run, **driven.kw) == C.EXIT_USAGE


def test_a_rehearsal_has_its_own_names_and_never_yields_a_report_that_reads(driven):
    work = driven.tmp / "reh"
    run = Runner(driven.ledger, rows={})
    assert C.drive("forum72", driven.tmp / "pin", work, "cuda", run=run, rehearsal_pairs=2, **driven.kw) == C.EXIT_OK
    load, reg, played = run.calls[2][0], run.calls[3][0], run.calls[4][0]
    assert len(load[load.index(X73.LOAD_SNIPPET) + 1:]) == 3 + 2      # the rehearsal's files only
    assert reg[reg.index("--id") + 1] == "refcal_rehearsal_h2h" and reg[reg.index("--rule") + 1] == SP.REHEARSAL_RULE
    assert played[played.index("--request") + 1] == "refcal_rehearsal_forum72"
    assert played[played.index("--label") + 1] == "refcal_rehearsal" and played[played.index("--pairs") + 1] == "2"
    assert played[-2:] == ["--panel", "forum72"]
    rep = json.loads((work / "report.json").read_text())
    assert rep["rehearsal"] and rep["read"] is False and not MATRIX_KEYS & set(rep)
    assert rep["rehearsal_matrix_pp"] == [[75.0] * 2] * 3 and rep["rehearsal_row_means_pp"] == [75.0] * 3
    assert rep["rehearsal_pair_counts"] == [[[0, 0, 1, 0, 1]] * 2] * 3 and rep["row_ids"] == list(SP.REHEARSAL_ROWS)
    assert json.loads((work / "read.json").read_text())["outcome"] == "REHEARSAL"
    assert "REHEARSAL (decides nothing): 6 cells x 2 pairs" in (work / "run.log").read_text()
    with pytest.raises(L.ReaderDeclError):                           # nothing was registered under the real family
        C.request_rows(driven.ledger, "refcal_forum72_h2h", "refcal_forum72")


def test_the_load_step_alone_loads_all_54_files(world, capsys):  # noqa: F811
    pin, ledger = world.tmp / "pin", world.tmp / "ledger"
    run = Runner(ledger)
    assert C.load_check_cli(pin, run=run) == C.EXIT_OK
    files = sorted(e["path"] for e in (*world.doc["calibrated"], *world.doc["references"]))
    assert run.calls[2][0][-54:] == files and len(run.calls) == 3 and run.calls[2][1]["env"]["CUDA_VISIBLE_DEVICES"] == ""
    out = capsys.readouterr().out.splitlines()
    assert out[0] == "LOAD-OK refcal: 54 file(s) load in the play tool at the pin 15136b61:"
    assert [ln.strip() for ln in out[1:]] == files
    assert C.load_check_cli(pin, run=Runner(ledger, unloadable=("x70_s7333",))) == C.EXIT_HOLD
    out = capsys.readouterr().out
    assert out.startswith("LOAD-HOLD refcal: ") and "x70_s7333" in out and "[ModelVersion] FATAL" in out
    with pytest.raises(C.CrossRefused) as exc:
        C.load_check_cli(pin, run=Runner(ledger, head="0" * 40))
    assert exc.value.code == C.EXIT_HOLD
    Path(files[0]).unlink()
    with pytest.raises(C.CrossRefused) as exc:
        C.load_check_cli(pin, run=Runner(ledger))
    assert exc.value.code == C.EXIT_REFUSED and not ledger.exists()


def test_the_cli_plans_reads_and_reports_refusals(planned, capsys):
    assert C.main(["plan", "--leg", "forum72", "--work-dir", str(planned.work)]) == C.EXIT_OK
    assert "10 cells planned" in capsys.readouterr().out
    play(planned.ledger, planned.shas)
    assert C.main(["venue-check", "--work-dir", str(planned.work), "--ledger-root", str(planned.ledger), "--device",
                   "cuda"]) == C.EXIT_OK
    assert C.main(["venue-check", "--work-dir", str(planned.work), "--ledger-root", str(planned.ledger), "--device",
                   "cpu"]) == C.EXIT_ROWS
    capsys.readouterr()
    assert C.main(["read", "--work-dir", str(planned.work), "--ledger-root", str(planned.ledger)]) == C.EXIT_OK
    out = capsys.readouterr().out
    assert "refcal_forum72 (decides nothing): READ; 10 cell(s) read, 10000 games" in out and "grand mean" in out
    assert C.main(["read", "--work-dir", str(planned.tmp / "empty"), "--ledger-root",
                   str(planned.ledger)]) == C.EXIT_USAGE
    assert "no plan in this work dir" in capsys.readouterr().err
    assert C.main(["plan", "--leg", "p72", "--work-dir", str(planned.work)]) == C.EXIT_HOLD     # another leg's dir
    assert C.main(["load-check", "--pin-dir", str(planned.tmp / "no_pin")]) == C.EXIT_HOLD
    capsys.readouterr()
    for bad in (["plan", "--leg", "home72", "--work-dir", str(planned.work)],
                ["drive", "--leg", "pool", "--work-dir", str(planned.work), "--pin-dir", "P", "--device", "mps"],
                ["drive", "--leg", "pool", "--work-dir", str(planned.work), "--device", "cpu"]):
        with pytest.raises(SystemExit) as exc:
            C.main(bad)
        assert exc.value.code == 2


# ------------------------------------------------------------------------------------- the second registration
G3 = "g3_sixes"


def test_g3s_plan_is_42_cells_rows_outer_under_g3s_names(g3_world):  # noqa: F811
    cal, ref = g3_world.doc["calibrated"], g3_world.doc["references"]
    for leg in SP.LEGS:
        p = plan_in(g3_world, leg, registration=G3)
        assert p.cells == [[r["path"], c["path"]] for r in cal for c in ref] and len(p.cells) == 42
        s = json.loads((p.work / "shas.json").read_text())
        assert s == p.shas and set(s) == {
            "registration", "cross", "leg", "panel", "pairs", "batch_pairs", "family", "request", "rehearsal",
            "play_pin", "rows", "cols", "row_ids", "col_ids", "row_files", "col_files", "row_steps"}
        assert (s["registration"], s["cross"], s["leg"], s["panel"], s["pairs"], s["batch_pairs"], s["family"],
                s["request"], s["rehearsal"], s["play_pin"]) == (
            "g3_sixes", f"g3sixes_{leg}", leg, None if leg == "pool" else leg, 500, 500, f"g3sixes_{leg}_h2h",
            f"g3sixes_{leg}", False, C.PLAY_PIN)
        assert s["row_ids"] == list(G3_ROWS) and len(s["cols"]) == 7 and C.plan_problem(s) is None
        assert C.registration_of(s) == "g3_sixes"
        rule = C.family_rule(s)
        assert rule == SP.family_rule(leg, G3) != SP.family_rule(leg)
        assert all(x in rule for x in (SP.registration(G3).prereg, " 6 calibrated files x 7 fixed references, ",
                                       "42 cells x 500 mirrored pairs", "g3_rule.py"))
        assert not any(x in rule for x in ("47", "329", "refcal_rule.py"))
        argv = C.play_argv("PY", p.work, s, "cuda", p.ledger)
        assert argv[argv.index("--label") + 1] == "g3_sixes" and ("--panel" in argv) == (leg != "pool")
        assert [argv[argv.index(k) + 1] for k in ("--pairs", "--batch-pairs", "--seed", "--family", "--request")] == [
            "500", "500", "0", f"g3sixes_{leg}_h2h", f"g3sixes_{leg}"]
        theirs = X73.play_argv("PY", p.work, s, "cuda", p.ledger)        # the same argv shape as G1's and X73's
        argv[argv.index("--label") + 1] = X73.LABEL
        assert argv == theirs + ([] if leg == "pool" else ["--panel", leg])
        # the plan without its registration is no registered leg: G1's names and rows are not these
        g1_shaped = {k: v for k, v in s.items() if k != "registration"}
        assert "differ from the registration's" in str(C.plan_problem(g1_shaped))


def test_g3s_rehearsal_plays_the_first_control_file_alone_and_never_a_lever_fork(g3_world):  # noqa: F811
    for leg in ("forum72", "pool"):
        p = plan_in(g3_world, leg, rehearsal_pairs=2, registration=G3)
        s = p.shas
        assert s["row_ids"] == ["ctl_s7381"] and len(p.cells) == 7 and not any("six_" in f for c in p.cells for f in c)
        assert (s["registration"], s["pairs"], s["batch_pairs"], s["family"], s["request"], s["rehearsal"],
                s["cross"]) == ("g3_sixes", 2, 2, "g3sixes_rehearsal_h2h", f"g3sixes_rehearsal_{leg}", True,
                                f"g3sixes_{leg}")
        assert C.family_rule(s) == SP.REHEARSAL_RULE and C.plan_problem(s) is None
        argv = C.play_argv("PY", p.work, s, "cpu", p.ledger)
        assert argv[argv.index("--label") + 1] == "g3sixes_rehearsal" and argv[argv.index("--pairs") + 1] == "2"
        assert argv[argv.index("--family") + 1] == "g3sixes_rehearsal_h2h"
        assert argv[argv.index("--request") + 1] == f"g3sixes_rehearsal_{leg}"
    with pytest.raises(SP.SpecError, match="registration 'g3' is not one of"):
        C.plan("forum72", registration="g3")


def test_g3s_read_is_6_by_7_under_its_own_schema(g3_world):  # noqa: F811
    p = plan_in(g3_world, registration=G3)
    play(p.ledger, p.shas)
    rec = C.read(p.work, p.ledger)
    rep = json.loads((p.work / "report.json").read_text())
    assert set(rep) == REPORT_KEYS | MATRIX_KEYS and rep["schema"] == "g3_sixes_leg_v1" != C.REPORT_SCHEMA
    assert (rep["read"], rep["decides"], rep["inconclusive"], rep["games"]) == (True, "nothing", [], 42_000)
    assert [len(line) for line in rep["matrix_pp"]] == [7] * 6 and len(rep["row_means_pp"]) == 6
    assert rep["matrix_pp"][5][6] == pytest.approx(score_pp(pc_of(41, 500)), abs=1e-9)
    assert (rep["cross"], rep["family"], rep["request"], rep["row_ids"]) == (
        "g3sixes_forum72", "g3sixes_forum72_h2h", "g3sixes_forum72", list(G3_ROWS))
    assert (rec["outcome"], rec["n_cells_read"], rec["registration"]) == ("READ", 42, "g3_sixes")
    assert {k: rec[k] for k in rep} == rep and "registration" not in rep
    said = []
    assert C._report(rec, said.append) == C.EXIT_OK
    assert "g3sixes_forum72 (decides nothing): READ; 42 cell(s) read, 42000 games" in said[0]
    assert "over the 6 x 7 matrix" in said[1] and said[1].endswith("no class here: g3_rule.py reads the three "
                                                                  "panel legs")
    assert "refcal_rule.py" not in said[1] and "refcal" not in said[0].replace("[refcal cross]", "")
    # a voided pair is cited in G3's words, and the rehearsal's matrix never reads
    assert C.void_cite(G3) == "designs/tools/refcal_tools.md: the conservative reading; PREREG §6 names no such row"
    assert C.void_cite() == C.VOID_CITE and "§5" in C.VOID_CITE
    reh = plan_in(g3_world, rehearsal_pairs=2, registration=G3)
    other = reh.tmp / "rehearsal_ledger"                             # a rehearsal and its leg never share a root
    play(other, reh.shas)
    rec = C.read(reh.work, other)
    assert (rec["outcome"], rec["read"], rec["schema"], len(rec["rehearsal_matrix_pp"])) == (
        "REHEARSAL", False, "g3_sixes_leg_v1", 1)
    assert not MATRIX_KEYS & set(rec)


def test_a_g1_work_dir_carries_no_registration_and_still_reads_as_g1(planned, capsys):
    text = (planned.work / "shas.json").read_text()
    assert "registration" not in text and "registration" not in planned.shas
    assert C.registration_of(planned.shas) == "g1" == C.DEFAULT_REGISTRATION
    play(planned.ledger, planned.shas)
    args = ["--work-dir", str(planned.work), "--ledger-root", str(planned.ledger)]
    # a typed registration that is not the work dir's: usage, nothing read or written
    for cmd in (["read"], ["venue-check", "--device", "cuda"]):
        assert C.main([*cmd, "--registration", "g3_sixes", *args]) == C.EXIT_USAGE
        err = capsys.readouterr().err
        assert "--registration g3_sixes is not this work dir's" in err and "the registration g1" in err
    assert not any((planned.work / f).exists() for f in ("report.json", "cells.json", "read.json"))
    assert C.main(["venue-check", "--registration", "g1", "--device", "cuda", *args]) == C.EXIT_OK
    assert C.main(["read", "--registration", "g1", *args]) == C.EXIT_OK
    rep = json.loads((planned.work / "report.json").read_text())
    assert rep["schema"] == "g1_refcal_leg_v1" and rep["read"] is True
    assert "registration" not in json.loads((planned.work / "read.json").read_text())
    assert (planned.work / "shas.json").read_text() == text
    assert "refcal_rule.py reads the three panel legs" in capsys.readouterr().out
    # a shas.json that claims another registration is not the registered leg it names
    (planned.work / "shas.json").write_text(json.dumps(dict(planned.shas, registration="g2")))
    assert "registration 'g2' is not one of" in str(C.plan_problem(json.loads((planned.work / "shas.json").read_text())))
    assert C.main(["read", *args]) == C.EXIT_REFUSED


def test_the_cli_plans_and_reads_g3_and_a_work_dir_belongs_to_one_registration(g3_world, capsys):  # noqa: F811
    work, ledger = g3_world.tmp / "w", g3_world.tmp / "ledger"
    assert C.main(["plan", "--registration", "g3_sixes", "--leg", "forum72", "--work-dir", str(work)]) == C.EXIT_OK
    assert f"42 cells planned in {work} x 500 pairs: g3sixes_forum72" in capsys.readouterr().out
    shas = json.loads((work / "shas.json").read_text())
    assert shas["registration"] == "g3_sixes"
    play(ledger, shas)
    args = ["--work-dir", str(work), "--ledger-root", str(ledger)]
    assert C.main(["read", "--registration", "g1", *args]) == C.EXIT_USAGE
    err = capsys.readouterr().err
    assert "--registration g1 is not this work dir's" in err and "the registration g3_sixes" in err
    assert not (work / "read.json").exists()
    assert C.main(["venue-check", "--device", "cuda", *args]) == C.EXIT_OK      # the work dir decides
    assert C.main(["read", *args]) == C.EXIT_OK
    assert "g3sixes_forum72 (decides nothing): READ; 42 cell(s) read" in capsys.readouterr().out
    assert json.loads((work / "report.json").read_text())["schema"] == "g3_sixes_leg_v1"
    with pytest.raises(SystemExit) as exc:
        C.main(["plan", "--registration", "g2", "--leg", "forum72", "--work-dir", str(work)])
    assert exc.value.code == 2


def test_a_g3_work_dir_refuses_g1s_plan_and_drive(g3_world, tmp_path_factory, monkeypatch, capsys):  # noqa: F811
    """One world a registration: G1's stand-in manifest beside G3's, the same work dir asked for both."""
    from main.refcal.spec_test import SMALL_COLS, SMALL_ROWS, make_world

    make_world(tmp_path_factory.mktemp("g1"), monkeypatch, SMALL_ROWS, SMALL_COLS)
    work = g3_world.tmp / "w"
    assert C.main(["plan", "--registration", "g3_sixes", "--leg", "forum72", "--work-dir", str(work)]) == C.EXIT_OK
    text = (work / "shas.json").read_text()
    assert C.main(["plan", "--leg", "forum72", "--work-dir", str(work)]) == C.EXIT_HOLD        # G1 is the default
    assert "is another cross's plan" in capsys.readouterr().err
    d = driven_in(g3_world, monkeypatch)
    run = Runner(d.ledger, rows={})
    assert C.drive("forum72", d.tmp / "pin", work, "cuda", run=run, **d.kw) == C.EXIT_HOLD
    assert len(run.calls) == 2 and (work / "shas.json").read_text() == text and not d.ledger.exists()
    g1_work = g3_world.tmp / "g1w"
    assert C.main(["plan", "--leg", "forum72", "--work-dir", str(g1_work)]) == C.EXIT_OK
    assert C.main(["plan", "--registration", "g3_sixes", "--leg", "forum72", "--work-dir", str(g1_work)]) == C.EXIT_HOLD
    assert "registration" not in (g1_work / "shas.json").read_text()


@pytest.mark.parametrize("leg", ["heldout72_hpfix", "pool"])
def test_drive_registers_g3s_family_with_g3s_rule_and_plays_under_g3s_names(g3_world, monkeypatch, leg):  # noqa: F811
    d = driven_in(g3_world, monkeypatch)
    work, pin = d.tmp / "work", d.tmp / "pin"
    run = Runner(d.ledger, rows={})
    assert C.drive(leg, pin, work, "cuda", run=run, registration=G3, **d.kw) == C.EXIT_OK
    shas = json.loads((work / "shas.json").read_text())
    assert shas["registration"] == "g3_sixes" and len(run.calls) == 5
    load, reg, played = run.calls[2][0], run.calls[3][0], run.calls[4][0]
    assert load[load.index(X73.LOAD_SNIPPET) + 1:] == sorted(shas["row_files"] + shas["col_files"])
    assert len(shas["row_files"] + shas["col_files"]) == 13
    assert reg == ["PY", "-m", "main.eval_ledger", "family-register", "--root", str(d.ledger), "--id",
                   f"g3sixes_{leg}_h2h", "--decision-kind", "ab_verdict", "--rule", SP.family_rule(leg, G3),
                   "--protocol", "gen3_eval_protocol_v1_h2h", "--commit", C.PLAY_PIN]
    assert "g3_rule.py" in reg[reg.index("--rule") + 1] and "refcal_rule.py" not in reg[reg.index("--rule") + 1]
    assert played == X73.venue_argv(C.play_argv("PY", work, shas, "cuda", d.ledger), "cuda", "5-7")
    assert played[played.index("--label") + 1] == "g3_sixes"
    assert played[played.index("--request") + 1] == f"g3sixes_{leg}"
    assert (played[-2:] == ["--panel", leg]) == (leg != "pool")
    rep = json.loads((work / "report.json").read_text())
    assert (rep["schema"], rep["read"], len(rep["matrix_pp"]), rep["games"]) == ("g3_sixes_leg_v1", True, 6, 42_000)
    log = (work / "run.log").read_text()
    assert f"g3sixes_{leg} (decides nothing): 42 cells x 500 pairs on cuda" in log and "13 files load at the pin" in log
    assert "READ; 42 cell(s) read" in log and "g3_rule.py reads" in log and "refcal_rule.py" not in log
    with pytest.raises(L.ReaderDeclError):                           # nothing was registered under G1's family
        C.request_rows(d.ledger, f"refcal_{leg}_h2h", f"refcal_{leg}")
    # ONE look
    again = Runner(d.ledger, rows={})
    assert C.drive(leg, pin, work, "cuda", run=again, registration=G3, **d.kw) == C.EXIT_HOLD and again.calls == []


def test_g3s_load_step_alone_loads_its_13_files_and_a_rehearsal_drive_its_8(g3_world, monkeypatch, capsys):  # noqa: F811
    pin = g3_world.tmp / "pin"
    run = Runner(g3_world.tmp / "ledger")
    assert C.load_check_cli(pin, run=run, registration=G3) == C.EXIT_OK
    files = sorted(e["path"] for e in (*g3_world.doc["calibrated"], *g3_world.doc["references"]))
    assert run.calls[2][0][-13:] == files and X73.LOAD_SNIPPET == run.calls[2][0][-14]
    assert capsys.readouterr().out.splitlines()[0] == (
        "LOAD-OK g3sixes: 13 file(s) load in the play tool at the pin 15136b61:")
    d = driven_in(g3_world, monkeypatch)
    run = Runner(d.ledger, rows={})
    work = d.tmp / "reh"
    assert C.drive("p72", pin, work, "cuda", run=run, rehearsal_pairs=2, registration=G3, **d.kw) == C.EXIT_OK
    load, reg, played = run.calls[2][0], run.calls[3][0], run.calls[4][0]
    assert len(load[load.index(X73.LOAD_SNIPPET) + 1:]) == 1 + 7 and not any("six_" in f for f in load)
    assert reg[reg.index("--id") + 1] == "g3sixes_rehearsal_h2h" and reg[reg.index("--rule") + 1] == SP.REHEARSAL_RULE
    assert played[played.index("--request") + 1] == "g3sixes_rehearsal_p72"
    assert played[played.index("--label") + 1] == "g3sixes_rehearsal"
    rep = json.loads((work / "report.json").read_text())
    assert rep["rehearsal"] and rep["read"] is False and rep["row_ids"] == ["ctl_s7381"]
    assert "REHEARSAL (decides nothing): 7 cells x 2 pairs" in (work / "run.log").read_text()


# ------------------------------------------------------------ the third registration: each row on its own legs
H2 = "h2_xcal"
H2_LEG_ROWS = (("forum72", 49), ("heldout72_hpfix", 24), ("p72", 24))


def test_h2s_plan_is_each_legs_own_rows_and_the_pool_is_no_leg_of_it(h2_world, capsys):  # noqa: F811
    cal, ref = h2_world.doc["calibrated"], h2_world.doc["references"]
    for leg, n in H2_LEG_ROWS:
        p = plan_in(h2_world, leg, registration=H2)
        on_leg = [r for r in cal if leg in r["legs"]]
        assert p.cells == [[r["path"], c["path"]] for r in on_leg for c in ref] and len(p.cells) == 7 * n
        s = json.loads((p.work / "shas.json").read_text())
        assert s == p.shas and s["row_ids"] == h2_ids(leg) and len(s["rows"]) == n and len(s["cols"]) == 7
        assert (s["registration"], s["cross"], s["leg"], s["panel"], s["pairs"], s["batch_pairs"], s["family"],
                s["request"], s["rehearsal"], s["play_pin"]) == (
            "h2_xcal", f"h2xcal_{leg}", leg, leg, 500, 500, f"h2xcal_{leg}_h2h", f"h2xcal_{leg}", False, C.PLAY_PIN)
        assert C.plan_problem(s) is None and C.registration_of(s) == "h2_xcal"
        rule = C.family_rule(s)
        assert rule == SP.family_rule(leg, H2) and f" {n} calibrated files x 7 fixed references, {7 * n} cells" in rule
        argv = C.play_argv("PY", p.work, s, "cuda", p.ledger)
        assert argv[argv.index("--label") + 1] == "h2_xcal" and argv[-2:] == ["--panel", leg]
        # another leg's rows under this leg's names are not the registered leg
        other = "p72" if leg == "forum72" else "forum72"
        swapped = dict(s, rows=C.plan(other, registration=H2)[1]["rows"])
        assert "rows differ from the registration's" in str(C.plan_problem(swapped))
    # a row that is not on a leg is in no cell of it
    held = plan_in(h2_world, "heldout72_hpfix", registration=H2)
    assert not any(x in f for c in held.cells for f in c for x in ("b50", "n1p_", "x60t_"))
    # the pool is no leg of H2: the plan refuses (exit 3), nothing written
    with pytest.raises(SP.SpecError, match="leg 'pool' is not a leg of the registration h2_xcal"):
        C.plan("pool", registration=H2)
    work = h2_world.tmp / "pool_work"
    assert C.main(["plan", "--registration", H2, "--leg", "pool", "--work-dir", str(work)]) == C.EXIT_REFUSED
    assert "is not a leg of the registration h2_xcal" in capsys.readouterr().err and not (work / "shas.json").exists()
    assert "leg 'pool' is not a leg" in str(C.plan_problem(dict(held.shas, leg="pool")))


def test_h2s_rehearsal_plays_one_narrow_one_wide_b1_file_and_one_c0_file_on_any_of_its_legs(h2_world):  # noqa: F811
    for leg, _n in H2_LEG_ROWS:
        p = plan_in(h2_world, leg, rehearsal_pairs=2, registration=H2)
        s = p.shas
        assert s["row_ids"] == ["b100c_s5101", "b100w_s5103", "c0_s3501"] and len(p.cells) == 21
        assert (s["registration"], s["pairs"], s["family"], s["request"], s["rehearsal"]) == (
            "h2_xcal", 2, "h2xcal_rehearsal_h2h", f"h2xcal_rehearsal_{leg}", True)
        assert C.family_rule(s) == SP.REHEARSAL_RULE and C.plan_problem(s) is None
        argv = C.play_argv("PY", p.work, s, "cpu", p.ledger)
        assert argv[argv.index("--label") + 1] == "h2xcal_rehearsal"
    with pytest.raises(SP.SpecError, match="leg 'pool' is not a leg of the registration h2_xcal"):
        C.plan("pool", rehearsal_pairs=2, registration=H2)


def test_h2s_read_on_a_24_row_leg_is_24_by_7_under_its_own_schema(h2_world):  # noqa: F811
    p = plan_in(h2_world, "heldout72_hpfix", registration=H2)
    play(p.ledger, p.shas)
    rec = C.read(p.work, p.ledger)
    rep = json.loads((p.work / "report.json").read_text())
    assert set(rep) == REPORT_KEYS | MATRIX_KEYS and rep["schema"] == "h2_xcal_leg_v1"
    assert (rep["read"], rep["decides"], rep["inconclusive"], rep["games"]) == (True, "nothing", [], 168_000)
    assert [len(line) for line in rep["matrix_pp"]] == [7] * 24 and rep["row_ids"] == h2_ids("heldout72_hpfix")
    assert rep["matrix_pp"][23][6] == pytest.approx(score_pp(pc_of(167, 500)), abs=1e-9)
    assert (rec["outcome"], rec["n_cells_read"], rec["registration"]) == ("READ", 168, "h2_xcal")
    said = []
    assert C._report(rec, said.append) == C.EXIT_OK
    assert "over the 24 x 7 matrix" in said[1] and said[1].endswith("no class here: xcal_rule.py reads the three "
                                                                   "panel legs")
    assert C.void_cite(H2) == "designs/tools/refcal_tools.md: the conservative reading; PREREG §5 names no such row"
    # a cell of a row that is on forum72 alone is outside this leg's plan: INCONCLUSIVE, no matrix
    f_only = C.plan("forum72", registration=H2)[1]["rows"][0]
    assert f_only not in p.shas["rows"]
    q = plan_in(h2_world, "p72", registration=H2)
    play(q.ledger.parent / "ledger_p", q.shas, extra=[(f_only, q.shas["cols"][0])])
    rec = C.read(q.work, q.ledger.parent / "ledger_p")
    assert rec["outcome"] == "INCONCLUSIVE" and "matrix_pp" not in rec


def test_h2s_load_step_alone_loads_every_row_whatever_its_legs_and_a_drive_its_legs_files(h2_world, monkeypatch,  # noqa: F811
                                                                                         capsys):
    pin = h2_world.tmp / "pin"
    run = Runner(h2_world.tmp / "ledger")
    assert C.load_check_cli(pin, run=run, registration=H2) == C.EXIT_OK
    files = sorted(e["path"] for e in (*h2_world.doc["calibrated"], *h2_world.doc["references"]))
    assert len(files) == 56 and run.calls[2][0][-56:] == files and X73.LOAD_SNIPPET == run.calls[2][0][-57]
    assert capsys.readouterr().out.splitlines()[0] == (
        "LOAD-OK h2xcal: 56 file(s) load in the play tool at the pin 15136b61:")
    # a registered file that is gone refuses the load step (exit 3) before the pin loads anything
    gone = Path(h2_world.doc["calibrated"][0]["path"])
    keep = gone.read_bytes()
    gone.unlink()
    with pytest.raises(C.CrossRefused) as exc:
        C.load_check_cli(pin, run=Runner(h2_world.tmp / "ledger"), registration=H2)
    assert exc.value.code == C.EXIT_REFUSED and "b50c_s5101" in str(exc.value) and "is GONE" in str(exc.value)
    gone.write_bytes(keep)
    d = driven_in(h2_world, monkeypatch)
    run = Runner(d.ledger, rows={})
    work = d.tmp / "work"
    assert C.drive("p72", pin, work, "cuda", run=run, registration=H2, **d.kw) == C.EXIT_OK
    shas = json.loads((work / "shas.json").read_text())
    load, reg, played = run.calls[2][0], run.calls[3][0], run.calls[4][0]
    assert load[load.index(X73.LOAD_SNIPPET) + 1:] == sorted(shas["row_files"] + shas["col_files"])
    assert len(shas["row_files"]) == 24 and shas["row_ids"] == h2_ids("p72")
    assert reg[reg.index("--id") + 1] == "h2xcal_p72_h2h" and reg[reg.index("--rule") + 1] == SP.family_rule("p72", H2)
    assert played[played.index("--label") + 1] == "h2_xcal" and played[-2:] == ["--panel", "p72"]
    rep = json.loads((work / "report.json").read_text())
    assert (rep["schema"], rep["read"], len(rep["matrix_pp"]), rep["games"]) == ("h2_xcal_leg_v1", True, 24, 168_000)
    log = (work / "run.log").read_text()
    assert "h2xcal_p72 (decides nothing): 168 cells x 500 pairs on cuda" in log and "31 files load at the pin" in log
    # the pool leg is refused by the driver before any pin load, registration or game
    run = Runner(d.ledger, rows={})
    assert C.drive("pool", pin, d.tmp / "pool", "cuda", run=run, registration=H2, **d.kw) == C.EXIT_REFUSED
    assert len(run.calls) == 2 and not (d.tmp / "pool" / "shas.json").exists()


# ------------------------------------- H1 OPP-T: the gate cross (G3's shape, H1's names) and its half-dose leg
H1, H1H = "h1_opp_t", "h1_opp_t_half"


def test_h1s_plan_is_42_cells_rows_outer_under_h1s_names_and_its_rehearsal_never_plays_a_fork(h1_world):  # noqa: F811
    cal, ref = h1_world.doc["calibrated"], h1_world.doc["references"]
    for leg in SP.LEGS:
        p = plan_in(h1_world, leg, registration=H1)
        assert p.cells == [[r["path"], c["path"]] for r in cal for c in ref] and len(p.cells) == 42
        s = json.loads((p.work / "shas.json").read_text())
        assert s == p.shas and (
            s["registration"], s["cross"], s["leg"], s["panel"], s["pairs"], s["batch_pairs"], s["family"],
            s["request"], s["rehearsal"], s["play_pin"]) == (
            "h1_opp_t", f"h1oppt_{leg}", leg, None if leg == "pool" else leg, 500, 500, f"h1oppt_{leg}_h2h",
            f"h1oppt_{leg}", False, C.PLAY_PIN)
        assert s["row_ids"] == list(H1_ROWS) and len(s["cols"]) == 7 and C.plan_problem(s) is None
        rule = C.family_rule(s)
        assert rule == SP.family_rule(leg, H1) and "h1_rule.py" in rule and "g3_rule.py" not in rule
        argv = C.play_argv("PY", p.work, s, "cuda", p.ledger)
        assert argv[argv.index("--label") + 1] == "h1_opp_t" and ("--panel" in argv) == (leg != "pool")
        # the same argv shape as G1's, G3's and X73's, on H1's own schedule seed (its Amendment 2: G3 played these
        # control files against these references on seed 0, and seed 0 here would replay those games)
        assert argv[argv.index("--seed") + 1] == "1" and s["schedule_seed"] == 1
        theirs = X73.play_argv("PY", p.work, s, "cuda", p.ledger)
        argv[argv.index("--label") + 1], argv[argv.index("--seed") + 1] = X73.LABEL, "0"
        assert argv == theirs + ([] if leg == "pool" else ["--panel", leg])
        # the same plan under G3's name is not a registered leg of G3 (its manifest is not this one)
        assert C.plan_problem(dict(s, registration="g3_sixes")) is not None
    for leg in ("forum72", "pool"):
        p = plan_in(h1_world, leg, rehearsal_pairs=2, registration=H1)
        s = p.shas
        assert s["row_ids"] == ["ctl_s7381"] and len(p.cells) == 7 and not any("opt_" in f for c in p.cells for f in c)
        assert (s["registration"], s["pairs"], s["family"], s["request"], s["rehearsal"]) == (
            "h1_opp_t", 2, "h1oppt_rehearsal_h2h", f"h1oppt_rehearsal_{leg}", True)
        assert C.family_rule(s) == SP.REHEARSAL_RULE and C.plan_problem(s) is None
        argv = C.play_argv("PY", p.work, s, "cpu", p.ledger)
        # the rehearsal plays the reserved seed, never H1's: on seed 1 it showed the control's first counted games
        assert argv[argv.index("--label") + 1] == "h1oppt_rehearsal"
        assert argv[argv.index("--seed") + 1] == str(SP.REHEARSAL_SEED) and s["schedule_seed"] == SP.REHEARSAL_SEED


def test_the_h1_manifest_before_arm_refuses_every_plan_the_rehearsals_too(h1_world, capsys):  # noqa: F811
    """The registration's state until Amendment 1: three control rows, six registered (``make_files.py register``)."""
    doc = dict(h1_world.doc, calibrated=h1_world.doc["calibrated"][:3])
    h1_world.path.write_text(json.dumps(doc))
    for kw in ({}, {"rehearsal_pairs": 2}):
        with pytest.raises(SP.SpecError, match="3 calibrated files and 7 references, not 6 and 7"):
            C.plan("forum72", registration=H1, **kw)
    work = h1_world.tmp / "w"
    assert C.main(["plan", "--registration", H1, "--leg", "forum72", "--work-dir", str(work)]) == C.EXIT_REFUSED
    assert "3 calibrated files and 7 references, not 6 and 7" in capsys.readouterr().err and not work.exists()
    with pytest.raises(C.CrossRefused) as exc:
        C.load_check_cli(h1_world.tmp / "pin", run=Runner(h1_world.tmp / "ledger"), registration=H1)
    assert exc.value.code == C.EXIT_REFUSED


def test_h1s_read_is_6_by_7_under_the_schema_its_frozen_rule_names(h1_world):  # noqa: F811
    p = plan_in(h1_world, registration=H1)
    play(p.ledger, p.shas)
    rec = C.read(p.work, p.ledger)
    rep = json.loads((p.work / "report.json").read_text())
    assert set(rep) == REPORT_KEYS | MATRIX_KEYS | {"schedule_seed"} and rep["schema"] == "h1_opp_t_leg_v1"
    assert rep["schedule_seed"] == 1 and {r["seed"]["schedule_seed"] for r in C.request_rows(
        p.ledger, p.shas["family"], p.shas["request"])} == {1}
    assert (rep["read"], rep["rehearsal"], rep["decides"], rep["inconclusive"], rep["games"], rep["pairs"]) == (
        True, False, "nothing", [], 42_000, 500)
    assert [len(line) for line in rep["pair_counts"]] == [7] * 6 and all(
        sum(c) == 500 for line in rep["pair_counts"] for c in line)
    assert (rep["cross"], rep["leg"], rep["panel"], rep["family"], rep["request"], rep["play_pin"]) == (
        "h1oppt_forum72", "forum72", "forum72", "h1oppt_forum72_h2h", "h1oppt_forum72", C.PLAY_PIN)
    assert (rep["row_ids"], rep["row_sha256"]) == (list(H1_ROWS), [e["sha256"] for e in h1_world.doc["calibrated"]])
    assert (rep["col_ids"], rep["col_sha256"]) == ([e["id"] for e in h1_world.doc["references"]],
                                                   [e["sha256"] for e in h1_world.doc["references"]])
    assert len(rep["regime_ids"]) == 1 and (rec["outcome"], rec["n_cells_read"], rec["registration"]) == (
        "READ", 42, "h1_opp_t")
    said = []
    assert C._report(rec, said.append) == C.EXIT_OK
    assert "h1oppt_forum72 (decides nothing): READ; 42 cell(s) read, 42000 games" in said[0]
    assert said[1].endswith("no class here: h1_rule.py reads the three panel legs")
    assert C.void_cite(H1) == "designs/tools/refcal_tools.md: the conservative reading; PREREG §6 names no such row"
    reh = plan_in(h1_world, rehearsal_pairs=2, registration=H1)
    other = reh.tmp / "rehearsal_ledger"
    play(other, reh.shas)
    rec = C.read(reh.work, other)
    assert (rec["outcome"], rec["read"], rec["schema"], rec["row_ids"]) == (
        "REHEARSAL", False, "h1_opp_t_leg_v1", ["ctl_s7381"])
    assert not MATRIX_KEYS & set(rec)


@pytest.mark.parametrize("leg", ["p72", "pool"])
def test_drive_registers_h1s_family_with_h1s_rule_and_loads_its_13_files(h1_world, monkeypatch, capsys, leg):  # noqa: F811
    d = driven_in(h1_world, monkeypatch)
    work, pin = d.tmp / "work", d.tmp / "pin"
    run = Runner(d.ledger, rows={})
    assert C.drive(leg, pin, work, "cuda", run=run, registration=H1, **d.kw) == C.EXIT_OK
    shas = json.loads((work / "shas.json").read_text())
    assert shas["registration"] == "h1_opp_t" and len(run.calls) == 5
    load, reg, played = run.calls[2][0], run.calls[3][0], run.calls[4][0]
    assert load[load.index(X73.LOAD_SNIPPET) + 1:] == sorted(shas["row_files"] + shas["col_files"])
    assert len(shas["row_files"] + shas["col_files"]) == 13
    assert reg == ["PY", "-m", "main.eval_ledger", "family-register", "--root", str(d.ledger), "--id",
                   f"h1oppt_{leg}_h2h", "--decision-kind", "ab_verdict", "--rule", SP.family_rule(leg, H1),
                   "--protocol", "gen3_eval_protocol_v1_h2h", "--commit", C.PLAY_PIN]
    assert played == X73.venue_argv(C.play_argv("PY", work, shas, "cuda", d.ledger), "cuda", "5-7")
    assert played[played.index("--label") + 1] == "h1_opp_t" and played[played.index("--request") + 1] == f"h1oppt_{leg}"
    assert (played[-2:] == ["--panel", leg]) == (leg != "pool")
    rep = json.loads((work / "report.json").read_text())
    assert (rep["schema"], rep["read"], len(rep["matrix_pp"]), rep["games"]) == ("h1_opp_t_leg_v1", True, 6, 42_000)
    log = (work / "run.log").read_text()
    assert f"h1oppt_{leg} (decides nothing): 42 cells x 500 pairs on cuda" in log and "13 files load at the pin" in log
    again = Runner(d.ledger, rows={})                                 # ONE look
    assert C.drive(leg, pin, work, "cuda", run=again, registration=H1, **d.kw) == C.EXIT_HOLD and again.calls == []
    capsys.readouterr()
    assert C.load_check_cli(pin, run=Runner(d.ledger), registration=H1) == C.EXIT_OK
    assert capsys.readouterr().out.splitlines()[0] == (
        "LOAD-OK h1oppt: 13 file(s) load in the play tool at the pin 15136b61:")


def test_h1s_half_dose_leg_plans_its_six_nodes_on_the_three_panels_and_never_the_pool(h1_half_world, capsys):  # noqa: F811
    cal, ref = h1_half_world.doc["calibrated"], h1_half_world.doc["references"]
    for leg in SP.LEGS[:3]:
        p = plan_in(h1_half_world, leg, registration=H1H)
        assert p.cells == [[r["path"], c["path"]] for r in cal for c in ref] and len(p.cells) == 42
        s = p.shas
        assert (s["registration"], s["cross"], s["leg"], s["panel"], s["pairs"], s["family"], s["request"],
                s["rehearsal"]) == ("h1_opp_t_half", f"h1oppthalf_{leg}", leg, leg, 500, f"h1oppthalf_{leg}_h2h",
                                    f"h1oppthalf_{leg}", False)
        assert s["row_ids"] == list(H1_HALF_ROWS) and C.plan_problem(s) is None
        rule = C.family_rule(s)
        assert rule == SP.family_rule(leg, H1H) and rule.endswith(
            "REPORTED by half_dose_report.py over the three U legs, never a class")
        argv = C.play_argv("PY", p.work, s, "cuda", p.ledger)
        assert argv[argv.index("--label") + 1] == "h1_opp_t_half" and argv[-2:] == ["--panel", leg]
    reh = plan_in(h1_half_world, "p72", rehearsal_pairs=2, registration=H1H)
    assert reh.shas["row_ids"] == ["ctl10_s7381"] and reh.shas["family"] == "h1oppthalf_rehearsal_h2h"
    work = h1_half_world.tmp / "pool_work"
    assert C.main(["plan", "--registration", H1H, "--leg", "pool", "--work-dir", str(work)]) == C.EXIT_REFUSED
    assert "is not a leg of the registration h1_opp_t_half" in capsys.readouterr().err and not work.exists()


def test_h1s_half_dose_read_carries_its_own_schema_which_the_gates_rule_would_not_take(h1_half_world, monkeypatch):  # noqa: F811
    d = driven_in(h1_half_world, monkeypatch)
    work, pin = d.tmp / "work", d.tmp / "pin"
    run = Runner(d.ledger, rows={})
    assert C.drive("forum72", pin, work, "cuda", run=run, registration=H1H, **d.kw) == C.EXIT_OK
    reg, played = run.calls[3][0], run.calls[4][0]
    assert reg[reg.index("--id") + 1] == "h1oppthalf_forum72_h2h"
    assert reg[reg.index("--rule") + 1] == SP.family_rule("forum72", H1H)
    assert played[played.index("--label") + 1] == "h1_opp_t_half" and played[-2:] == ["--panel", "forum72"]
    rep = json.loads((work / "report.json").read_text())
    assert set(rep) == REPORT_KEYS | MATRIX_KEYS
    assert (rep["schema"], rep["read"], rep["decides"], rep["row_ids"], rep["games"]) == (
        "h1_opp_t_half_leg_v1", True, "nothing", list(H1_HALF_ROWS), 42_000)
    assert rep["schema"] != SP.registration(H1).report_schema and not set(rep["row_ids"]) & set(H1_ROWS)
    log = (work / "run.log").read_text()
    assert "half_dose_report.py reads the three panel legs" in log and "h1_rule.py" not in log
    run = Runner(d.ledger, rows={})
    assert C.drive("pool", pin, d.tmp / "pool", "cuda", run=run, registration=H1H, **d.kw) == C.EXIT_REFUSED
    assert len(run.calls) == 2 and not (d.tmp / "pool" / "shas.json").exists()


# ------------------------------------------------- COOL: the gate cross (H1's shape, COOL's names) on seed 2
COOL = "cool"


def test_cools_plan_is_42_cells_under_cools_names_on_seed_2_and_its_rehearsal_never_plays_a_fork(cool_world):  # noqa: F811
    cal, ref = cool_world.doc["calibrated"], cool_world.doc["references"]
    for leg in SP.LEGS:
        p = plan_in(cool_world, leg, registration=COOL)
        assert p.cells == [[r["path"], c["path"]] for r in cal for c in ref] and len(p.cells) == 42
        s = json.loads((p.work / "shas.json").read_text())
        assert s == p.shas and (
            s["registration"], s["cross"], s["leg"], s["panel"], s["pairs"], s["batch_pairs"], s["family"],
            s["request"], s["rehearsal"], s["play_pin"]) == (
            "cool", f"cool_{leg}", leg, None if leg == "pool" else leg, 500, 500, f"cool_{leg}_h2h",
            f"cool_{leg}", False, C.PLAY_PIN)
        assert s["row_ids"] == list(COOL_ROWS) and len(s["cols"]) == 7 and C.plan_problem(s) is None
        rule = C.family_rule(s)
        assert rule == SP.family_rule(leg, COOL) and "cool_rule.py" in rule and "h1_rule.py" not in rule
        assert "42 cells x 500 mirrored pairs, schedule seed 2, " in rule
        assert rule.endswith("; ONE look; the class is cool_rule.py's over the three U legs")
        argv = C.play_argv("PY", p.work, s, "cuda", p.ledger)
        assert argv[argv.index("--label") + 1] == "cool" and ("--panel" in argv) == (leg != "pool")
        # the same argv shape as H1's, G3's and X73's, on COOL's own schedule seed: G3 played these control files
        # against these references on seed 0 and H1 registers them on seed 1, and either here would replay games
        assert argv[argv.index("--seed") + 1] == "2" and s["schedule_seed"] == 2
        theirs = X73.play_argv("PY", p.work, s, "cuda", p.ledger)
        argv[argv.index("--label") + 1], argv[argv.index("--seed") + 1] = X73.LABEL, "0"
        assert argv == theirs + ([] if leg == "pool" else ["--panel", leg])
        # the same plan under H1's name, or naming H1's seed, is not a registered leg
        assert C.plan_problem(dict(s, registration="h1_opp_t")) is not None
        assert C.plan_problem(dict(s, schedule_seed=1)) is not None
    for leg in ("forum72", "pool"):
        p = plan_in(cool_world, leg, rehearsal_pairs=2, registration=COOL)
        s = p.shas
        assert s["row_ids"] == ["ctl_s7381"] and len(p.cells) == 7 and not any("cool_s" in f for c in p.cells for f in c)
        assert (s["registration"], s["pairs"], s["family"], s["request"], s["rehearsal"]) == (
            "cool", 2, "cool_rehearsal_h2h", f"cool_rehearsal_{leg}", True)
        assert C.family_rule(s) == SP.REHEARSAL_RULE and C.plan_problem(s) is None
        argv = C.play_argv("PY", p.work, s, "cpu", p.ledger)
        assert argv[argv.index("--label") + 1] == "cool_rehearsal"
        assert argv[argv.index("--seed") + 1] == str(SP.REHEARSAL_SEED) and s["schedule_seed"] == SP.REHEARSAL_SEED


def test_the_cool_manifest_before_arm_refuses_every_plan_the_rehearsals_too(cool_world, capsys):  # noqa: F811
    """The registration's state until COOL's files amendment: three control rows, six registered."""
    doc = dict(cool_world.doc, calibrated=cool_world.doc["calibrated"][:3])
    cool_world.path.write_text(json.dumps(doc))
    for kw in ({}, {"rehearsal_pairs": 2}):
        with pytest.raises(SP.SpecError, match="3 calibrated files and 7 references, not 6 and 7"):
            C.plan("forum72", registration=COOL, **kw)
    work = cool_world.tmp / "w"
    assert C.main(["plan", "--registration", COOL, "--leg", "forum72", "--work-dir", str(work)]) == C.EXIT_REFUSED
    assert "3 calibrated files and 7 references, not 6 and 7" in capsys.readouterr().err and not work.exists()


def test_cools_read_is_6_by_7_on_schedule_seed_2_under_the_schema_its_frozen_rule_names(cool_world):  # noqa: F811
    p = plan_in(cool_world, registration=COOL)
    play(p.ledger, p.shas)
    rec = C.read(p.work, p.ledger)
    rep = json.loads((p.work / "report.json").read_text())
    assert set(rep) == REPORT_KEYS | MATRIX_KEYS | {"schedule_seed"} and rep["schema"] == "cool_leg_v1"
    assert rep["schedule_seed"] == 2 and {r["seed"]["schedule_seed"] for r in C.request_rows(
        p.ledger, p.shas["family"], p.shas["request"])} == {2}
    assert (rep["read"], rep["rehearsal"], rep["decides"], rep["inconclusive"], rep["games"], rep["pairs"]) == (
        True, False, "nothing", [], 42_000, 500)
    assert [len(line) for line in rep["pair_counts"]] == [7] * 6 and all(
        sum(c) == 500 for line in rep["pair_counts"] for c in line)
    assert (rep["cross"], rep["leg"], rep["panel"], rep["family"], rep["request"], rep["play_pin"]) == (
        "cool_forum72", "forum72", "forum72", "cool_forum72_h2h", "cool_forum72", C.PLAY_PIN)
    assert (rep["row_ids"], rep["row_sha256"]) == (list(COOL_ROWS), [e["sha256"] for e in cool_world.doc["calibrated"]])
    assert (rep["col_ids"], rep["col_sha256"]) == ([e["id"] for e in cool_world.doc["references"]],
                                                   [e["sha256"] for e in cool_world.doc["references"]])
    assert len(rep["regime_ids"]) == 1 and (rec["outcome"], rec["n_cells_read"], rec["registration"]) == (
        "READ", 42, "cool")
    said = []
    assert C._report(rec, said.append) == C.EXIT_OK
    assert "cool_forum72 (decides nothing): READ; 42 cell(s) read, 42000 games" in said[0]
    assert said[1].endswith("no class here: cool_rule.py reads the three panel legs")
    reh = plan_in(cool_world, rehearsal_pairs=2, registration=COOL)
    other = reh.tmp / "rehearsal_ledger"
    play(other, reh.shas)
    rec = C.read(reh.work, other)
    assert (rec["outcome"], rec["read"], rec["schema"], rec["row_ids"]) == (
        "REHEARSAL", False, "cool_leg_v1", ["ctl_s7381"])
    assert not MATRIX_KEYS & set(rec)


# ------------------------------------------------------------------- the schedule seed is the registration's own
@pytest.fixture()
def seeded_world(g3_world, monkeypatch):  # noqa: F811
    """G3's shape on stand-in files, registered on schedule seed 7 (a registration whose rows were played before
    under another registration's seed)."""
    monkeypatch.setitem(SP.REGISTRATIONS, G3, dataclasses.replace(SP.REGISTRATIONS[G3], schedule_seed=7))
    return g3_world


def _seed(argv) -> str:
    return argv[argv.index("--seed") + 1]


def test_g1_at_seed_0_plans_plays_and_reports_as_it_did_before_the_seed_was_a_field(planned):
    _is_as_before_the_seed_was_a_field(planned)


def test_g3_at_seed_0_plans_plays_and_reports_as_it_did_before_the_seed_was_a_field(g3_world):  # noqa: F811
    _is_as_before_the_seed_was_a_field(plan_in(g3_world, registration=G3))


def _is_as_before_the_seed_was_a_field(*plans) -> None:
    for p in plans:
        assert "schedule_seed" not in p.shas and "schedule_seed" not in (p.work / "shas.json").read_text()
        assert C.schedule_seed_of(p.shas) == 0 == C.SCHEDULE_SEED and C.plan_problem(p.shas) is None
        assert _seed(C.play_argv("PY", p.work, p.shas, "cuda", p.ledger)) == "0"
        assert "seed" not in C.family_rule(p.shas)
        ledger = p.tmp / f"ledger_{p.work.name}"
        play(ledger, p.shas)
        assert {r["seed"]["schedule_seed"] for r in C.request_rows(ledger, p.shas["family"], p.shas["request"])} == {0}
        rec = C.read(p.work, ledger)
        assert rec["outcome"] in ("READ", "REHEARSAL") and "schedule_seed" not in rec
        assert "schedule_seed" not in json.loads((p.work / "report.json").read_text())
        # a plan of a seed-0 registration that names a seed is not the registered leg
        assert "schedule_seed differ from the registration's" in str(C.plan_problem(dict(p.shas, schedule_seed=7)))


def test_a_seeded_registration_plans_plays_and_reports_on_its_own_seed(seeded_world):
    for leg in SP.LEGS:
        for kw in ({}, {"rehearsal_pairs": 2}):
            p = plan_in(seeded_world, leg, registration=G3, **kw)
            s = json.loads((p.work / "shas.json").read_text())
            seed = SP.REHEARSAL_SEED if kw else 7                        # a rehearsal: the reserved seed, never 7
            assert s == p.shas and s["schedule_seed"] == seed == C.schedule_seed_of(s) and C.plan_problem(s) is None
            argv = C.play_argv("PY", p.work, s, "cuda", p.ledger)
            assert _seed(argv) == str(seed)
            theirs = X73.play_argv("PY", p.work, s, "cuda", p.ledger)    # X73's argv, but for the label and the seed
            argv[argv.index("--label") + 1], argv[argv.index("--seed") + 1] = theirs[theirs.index("--label") + 1], "0"
            assert argv == theirs + ([] if leg == "pool" else ["--panel", leg])
            # the seed played is the REGISTRATION's, never the work dir's: a plan that names another seed, or
            # none, is not the registered leg, and its play argv still carries the registration's
            for other in (dict(s, schedule_seed=0), {k: v for k, v in s.items() if k != "schedule_seed"}):
                assert "schedule_seed differ from the registration's" in str(C.plan_problem(other))
                assert _seed(C.play_argv("PY", p.work, other, "cuda", p.ledger)) == str(seed)
            if not kw:
                assert ", schedule seed 7, " in C.family_rule(s)
    p = plan_in(seeded_world, "p72", registration=G3)
    play(p.ledger, p.shas)
    rows = C.request_rows(p.ledger, p.shas["family"], p.shas["request"])
    assert len(rows) == 42 and {r["seed"]["schedule_seed"] for r in rows} == {7}
    assert X73.row_problems(rows, 7) == [] and X73.row_problems(rows) == ["rows with schedule seed ['7'], not 0"]
    C.venue_check(p.shas, "cuda", p.ledger)
    rec = C.read(p.work, p.ledger)
    rep = json.loads((p.work / "report.json").read_text())
    assert set(rep) == REPORT_KEYS | MATRIX_KEYS | {"schedule_seed"} and rep["read"] is True
    assert (rec["outcome"], rec["schedule_seed"], rep["schedule_seed"], rec["n_cells_read"]) == ("READ", 7, 7, 42)


# ------------------------------------------------------- a rehearsal plays a seed that no registration plays
def _rehearsal_and_leg(w, registration):
    kw = {} if registration == SP.DEFAULT_REGISTRATION else {"registration": registration}
    return plan_in(w, "forum72", rehearsal_pairs=2, **kw), plan_in(w, "forum72", **kw)


def _played_cells(p) -> set:
    """The deals of a plan as the tool PLAYS it (``main.deals``' cell: the file pair, the leg, the ``--seed`` of its
    play argv)."""
    seed = int(_seed(C.play_argv("PY", p.work, p.shas, "cpu", p.ledger)))
    return set(D.cross_cells({"calibrated": [{"id": i, "sha256": r} for i, r in zip(p.shas["row_ids"], p.shas["rows"])],
                              "references": [{"sha256": c} for c in p.shas["cols"]]}, [p.shas["leg"]], seed))


@pytest.mark.parametrize("fixture, registration, leg_seed", [
    ("small", "g1", 0), ("g3_world", G3, 0), ("h1_world", H1, 1), ("cool_world", COOL, 2), ("seeded_world", G3, 7)])
def test_a_rehearsal_plays_the_reserved_seed_and_shares_no_deal_with_its_leg(request, fixture, registration, leg_seed):
    """On the registration's own seed a rehearsal played the first pairs of its rows' COUNTED cells game for game (the
    seed, the two files and the batch fix a game), so the control's first games were seen before the leg was read."""
    reh, leg = _rehearsal_and_leg(request.getfixturevalue(fixture), registration)
    assert C.schedule_seed_of(leg.shas) == leg_seed != SP.REHEARSAL_SEED == C.schedule_seed_of(reh.shas)
    assert _seed(C.play_argv("PY", leg.work, leg.shas, "cuda", leg.ledger)) == str(leg_seed)
    assert _seed(C.play_argv("PY", reh.work, reh.shas, "cuda", reh.ledger)) == str(SP.REHEARSAL_SEED)
    assert reh.shas["schedule_seed"] == SP.REHEARSAL_SEED and C.plan_problem(reh.shas) is None
    # the rehearsal's rows are the leg's first rows, against the same references ...
    assert set(reh.shas["rows"]) <= set(leg.shas["rows"]) and reh.shas["cols"] == leg.shas["cols"]
    mine, theirs = _played_cells(reh), _played_cells(leg)
    assert len(mine) == len(reh.cells) and len(theirs) == len(leg.cells)
    assert not mine & theirs                                          # ... and no deal of the leg's
    assert {(a, b, lg) for a, b, lg, _ in mine} <= {(a, b, lg) for a, b, lg, _ in theirs}
    # the rows it records carry that seed, the row check holds them to it, and its report names it
    root = reh.tmp / "rehearsal_seed_ledger"
    play(root, reh.shas)
    rows = C.request_rows(root, reh.shas["family"], reh.shas["request"])
    assert {r["seed"]["schedule_seed"] for r in rows} == {SP.REHEARSAL_SEED}
    C.venue_check(reh.shas, "cuda", root)
    rec = C.read(reh.work, root)
    assert (rec["outcome"], rec["schedule_seed"]) == ("REHEARSAL", SP.REHEARSAL_SEED)
    assert json.loads((reh.work / "report.json").read_text())["schedule_seed"] == SP.REHEARSAL_SEED
    # a rehearsal planned before the seed was reserved (on the registration's, named or not) is not this tool's plan
    for old in (dict(reh.shas, schedule_seed=leg_seed), {k: v for k, v in reh.shas.items() if k != "schedule_seed"}):
        assert "schedule_seed differ from the registration's" in str(C.plan_problem(old))
        assert _seed(C.play_argv("PY", reh.work, old, "cuda", reh.ledger)) == str(SP.REHEARSAL_SEED)


def test_a_rehearsal_of_any_registration_shares_no_deal_with_any_committed_registration():
    """The committed manifests, as ``main.deals`` reads them: the cells a rehearsal of each registration plays (its
    rehearsal rows against its references on its legs, on the seed of the rehearsal's own play argv) are in no
    registration's claim. Fails if a rehearsal goes back to its registration's seed (H1's rows are then its own)."""
    claimed, rehearsed, planned = {}, {}, 0       # two rehearsals may share a row file (AVG's and GROW-1's first are one)
    for name, reg in SP.REGISTRATIONS.items():
        doc = json.loads(repo_path(reg.manifest).read_text())
        for cell in D.cross_cells(doc, reg.legs, reg.schedule_seed):
            claimed.setdefault(cell, name)
        rows = [{"id": e["id"], "sha256": e["sha256"]} for e in doc["calibrated"] if e["id"] in reg.rehearsal_rows]
        assert [e["id"] for e in rows] == list(reg.rehearsal_rows), name      # the committed manifest holds them
        for leg in reg.legs:
            shas = {**C._names(leg, True, name), "pairs": 2, "batch_pairs": 2}
            seed = int(_seed(C.play_argv("PY", Path("w"), shas, "cpu", Path("r"))))
            assert seed == C.schedule_seed_of(shas) == shas["schedule_seed"]
            cells = D.cross_cells({"calibrated": rows, "references": doc["references"]}, [leg], seed)
            assert len(cells) == len(rows) * reg.n_refs, (name, leg)
            rehearsed.update({cell: name for cell in cells})
            planned += len(cells)
    assert len(claimed) > 1000 and planned >= 7 * sum(len(r.legs) for r in SP.REGISTRATIONS.values())
    shared = sorted(set(claimed) & set(rehearsed))
    assert not shared, f"a rehearsal would replay {len(shared)} registered cells, e.g. {shared[0]} of {claimed[shared[0]]}"
    assert max(r.schedule_seed for r in SP.REGISTRATIONS.values()) < SP.REHEARSAL_SEED


def test_no_registration_may_take_the_rehearsal_seed_or_one_above_it():
    g3 = SP.REGISTRATIONS[G3]
    assert dataclasses.replace(g3, schedule_seed=SP.REHEARSAL_SEED - 1).schedule_seed == SP.REHEARSAL_SEED - 1
    for bad in (SP.REHEARSAL_SEED, SP.REHEARSAL_SEED + 1, 10 * SP.REHEARSAL_SEED):
        with pytest.raises(SP.SpecError, match=f"registration g3_sixes: schedule_seed {bad} is reserved"):
            dataclasses.replace(g3, schedule_seed=bad)
    for name in SP.REGISTRATIONS:
        assert (SP.play_seed(name), SP.play_seed(name, True)) == (SP.REGISTRATIONS[name].schedule_seed, SP.REHEARSAL_SEED)


@pytest.mark.parametrize("stray", [0, 1])
def test_a_seeded_registration_never_reads_or_resumes_on_a_row_of_another_seed(seeded_world, stray):
    """The claim of a batch names no seed (request, batch, the two files, the regime), so a row of another seed in
    the request would stand in for a batch this registration never played: it is refused before the play and
    before any cell is pooled."""
    p = plan_in(seeded_world, registration=G3)
    play(p.ledger, p.shas, edit=lambda n, row: row["seed"].update(schedule_seed=stray) if n == 5 else None)
    for call in (lambda: C.read(p.work, p.ledger), lambda: C.venue_check(p.shas, "cuda", p.ledger)):
        with pytest.raises(C.CrossRefused) as exc:
            call()
        assert exc.value.code == C.EXIT_ROWS and f"rows with schedule seed ['{stray}'], not 7" in str(exc.value)
    assert not (p.work / "report.json").exists() and not (p.work / "read.json").exists()


def test_drive_plays_a_seeded_registration_on_its_seed_and_refuses_a_request_that_holds_seed_0_rows(
        seeded_world, monkeypatch, capsys):
    d = driven_in(seeded_world, monkeypatch)
    work, pin = d.tmp / "work", d.tmp / "pin"
    run = Runner(d.ledger, rows={})
    assert C.drive("forum72", pin, work, "cuda", run=run, registration=G3, **d.kw) == C.EXIT_OK
    reg, played = run.calls[3][0], run.calls[4][0]
    assert _seed(played) == "7" and ", schedule seed 7, " in reg[reg.index("--rule") + 1]
    assert "42 cells x 500 pairs on cuda, schedule seed 7; panel forum72" in (work / "run.log").read_text()
    assert json.loads((work / "report.json").read_text())["schedule_seed"] == 7
    assert C.main(["venue-check", "--work-dir", str(work), "--ledger-root", str(d.ledger), "--device", "cuda"]) == 0
    # the same leg and its rehearsal, played before on seed 0 (the registration before it took its own seed) into
    # another root
    monkeypatch.setitem(SP.REGISTRATIONS, G3, dataclasses.replace(SP.REGISTRATIONS[G3], schedule_seed=0))
    old_root, old_work = d.tmp / "ledger_seed0", d.tmp / "work_seed0"
    kw0 = {**d.kw, "ledger_root": old_root}
    assert C.drive("forum72", pin, old_work, "cuda", run=Runner(old_root, rows={"skip": tuple(range(7, 42))}),
                   registration=G3, **kw0) == C.EXIT_HOLD                                 # 7 cells on record
    # ... and a rehearsal as the tool played one before rehearsals had their own seed: on the registration's
    old_reh = plan_in(seeded_world, "p72", rehearsal_pairs=2, registration=G3)
    play(old_root, old_reh.shas, edit=lambda n, row: row["seed"].update(schedule_seed=0))
    monkeypatch.setitem(SP.REGISTRATIONS, G3, dataclasses.replace(SP.REGISTRATIONS[G3], schedule_seed=7))
    capsys.readouterr()
    # the LEG's family is registered there with the seed-0 rule text: the seeded rule is refused, nothing played
    work2, run2 = d.tmp / "work2", Runner(old_root, rows={})
    assert C.drive("forum72", pin, work2, "cuda", run=run2, registration=G3, **kw0) == C.EXIT_REFUSED
    assert "family-register exited 1" in capsys.readouterr().out
    assert len(run2.calls) == 4 and not any("play-many" in c[0] for c in run2.calls)
    assert not (work2 / "report.json").exists()
    # the REHEARSAL family's rule names no seed, so the row check is what holds: the seed-0 rehearsal rows of the
    # request are refused before the play (their claims would otherwise stand in for the rehearsal's batches)
    work3, run3 = d.tmp / "reh_seed7", Runner(old_root, rows={})
    assert C.drive("p72", pin, work3, "cuda", run=run3, registration=G3, rehearsal_pairs=2, **kw0) == C.EXIT_ROWS
    assert f"rows with schedule seed ['0'], not {SP.REHEARSAL_SEED}" in capsys.readouterr().out
    assert len(run3.calls) == 4 and not any("play-many" in c[0] for c in run3.calls)
    assert not (work3 / "report.json").exists()
    # and the seed-0 work dir is no longer a plan of the registration: nothing of it is read
    with pytest.raises(C.CrossRefused) as exc:
        C.read(old_work, old_root, accept_incomplete=True)
    assert exc.value.code == C.EXIT_REFUSED and "schedule_seed differ from the registration's" in str(exc.value)
