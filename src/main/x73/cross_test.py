"""X73's crosses (``main.x73.cross``): the restated protocol against the frozen registration and X70's driver, the
parent-paired plan over run-dir finals and their VOID-guard records, the read against a real ledger, every
INCONCLUSIVE and every refusal, the HOLD on a planned batch with no row (the ONE look is never spent on a batch a
re-run can still play), the frozen rule taking the read's ``d.json``, the driver with a recorded runner (the load
step first), and §5.3's reported cross. No game is played and nothing touches ``models/``."""
from __future__ import annotations

import json
import math
import subprocess
import sys
from pathlib import Path
from types import SimpleNamespace

import pytest

from agents.training import eval_ledger as L
from agents.training.eval_ledger import schema as S
from agents.training.eval_ledger import testkit as K
from main.x73 import cross as X
from main.x73 import forks as F
from main.x73 import guards as G
from main.x73.forks_test import DIR, launch_records, make_fork, parents_of, prereg, train_all, world  # noqa: F401
from utils.paths import repo_path

X70 = repo_path("designs/research_state/measurements/x70_ent0_control_2026-11-13")
RULE = DIR / "x73_rule.py"
#: the three paired cells' pentanomials (16,000 pairs each) and the six reported cells' (2,000 each)
PCS = {0: [3900, 60, 7980, 40, 4020], 1: [3950, 50, 8000, 50, 3950], 2: [3800, 100, 7900, 200, 4000]}
REP = {n: [480 - 5 * n, 10, 1000, 10, 500 + 5 * n] for n in range(6)}


def score(pc) -> float:
    """A pentanomial's score in pp (wins + half the draws over the games), as the ledger's cells compute it."""
    c = K.counts_of(pc)
    return 100.0 * (c["w"] + c["d"] / 2) / (c["w"] + c["l"] + c["d"])


def clear(guards: Path, world, *, void=False, sha=None, seeds=F.ORDER) -> Path:  # noqa: F811
    """A VOID-guard record for each fork, as ``main.x73.guards`` writes one (the fields the plan reads)."""
    guards.mkdir(parents=True, exist_ok=True)
    for seed in seeds:
        fork = F.load_fork(seed, models_dir=world[0], marker_dir=world[1])
        G.record_path(guards, fork.run).write_text(json.dumps({
            "schema": G.SCHEMA, "run": fork.run, "seed": seed, "pin": F.PIN, "void": void,
            "final_sha256": sha or fork.sha256,
            "guards": [{"guard": "k9b", "status": G.VOID if void else G.PASS}]}))
    return guards


@pytest.fixture()
def ready(world, tmp_path):  # noqa: F811
    """Six finished forks with clear guard records: the keyword arguments every plan and drive takes."""
    train_all(world, tb=False)
    return dict(models_dir=world[0], marker_dir=world[1], guards_dir=clear(tmp_path / "guards", world))


@pytest.fixture()
def planned(ready, tmp_path):
    """The paired cross planned: ``(work dir, ledger root, shas)``."""
    work = tmp_path / "work"
    cells, shas = X.plan(**ready)
    X.write_plan(work, cells, shas)
    return work, tmp_path / "ledger", shas


def register(ledger: Path, shas) -> L.LedgerWriter:
    w = L.LedgerWriter(ledger, producer="h2h")
    w.register_family(shas["family"], decision_kind="ab_verdict", protocol=X.PROTOCOL, commit=X.PLAY_PIN,
                      rule=X.family_rule(shas))
    return w


def play(ledger: Path, shas, *, cells=None, skip=(), edit=None, extra=(), voided=None) -> None:
    """Record the cross's rows: one row a planned cell, cell ``n`` with pentanomial ``cells[n]`` (default
    :data:`PCS` / :data:`REP`). ``skip`` leaves cells out; ``extra`` adds (player sha, opponent sha) cells outside
    the plan; ``voided[n]`` pairs of cell ``n`` are voided (two aborted games each); ``edit(n, row)`` changes a row
    before it is appended."""
    w = register(ledger, shas)
    req = w.open_request(shas["request"], kind="adhoc", purpose="ab", family=shas["family"])
    base = REP if shas["reported"] else PCS
    todo = [(n, c["player_sha256"], c["opponent_sha256"]) for n, c in enumerate(shas["cells"]) if n not in skip]
    todo += [(len(shas["cells"]) + i, p, o) for i, (p, o) in enumerate(extra)]
    for n, p, o in todo:
        pc = (cells or {}).get(n) or base.get(n) or base[0]
        v = (voided or {}).get(n, 0)
        row = K.make_row(w.next_row_id(), request=req, batch=0, pc=pc, p=p, o=o, purpose="ab", voided=v,
                         aborted=2 * v, schedule_key=f"h2h:{p}:{o}", ts=S.utc_now())
        row["commit"] = X.PLAY_PIN
        row["compute"].update(device="cuda", backend="graph")
        if edit is not None:
            edit(n, row)
        assert L.validate_row(row) == []
        claim = w.claim(req["request_id"], batch=0, player=p, opponent=o, regime_id=row["regime"]["regime_id"],
                        expected_wall_s=10)
        w.append_row(row, claim)
    w.close()


def decide_cli(work: Path) -> dict:
    out = subprocess.run([sys.executable, str(RULE), "decide", str(work / "d.json")], capture_output=True, text=True,
                         check=True)
    return json.loads(out.stdout)


# -------------------------------------------------------------------------------------- the restated protocol
def test_the_protocol_is_the_registrations_and_x70s():
    text, rule = prereg(), F.rule()
    assert f"**Play pin `{X.PLAY_PIN[:8]}`**" in text and X.PLAY_PIN == F.PIN
    assert "**3 cells × 16,000 mirrored pairs = 96,000 games**" in text and rule["PAIRS"] == X.PAIRS == 16000
    assert ("each fork's `final_model.zip`, both sides greedy, batches of 500 pairs, schedule seed 0, the players' "
            "eval team builder (no panel), `--oracle-reveal-mode off`, purpose `ab`, label `x73_ent_stack`, family "
            "`x73_swap_vs_ctl_h2h`, request `x73_swap_vs_ctl`") in text
    assert (X.BATCH_PAIRS, X.SCHEDULE_SEED, X.LABEL, X.FAMILY, X.REQUEST) == (500, 0, "x73_ent_stack",
                                                                             "x73_swap_vs_ctl_h2h", "x73_swap_vs_ctl")
    assert ("6 cells × 2,000 mirrored pairs = 24,000 games, the same protocol, family `x73_fork_vs_parent_h2h`"
            in text)
    assert (X.REPORTED_PAIRS, X.REPORTED_FAMILY) == (2000, "x73_fork_vs_parent_h2h")
    assert "`x73_rule.py decide d.json`" in text and "Played after the deciding cross." in text
    # X70's driver, flag for flag: the play line and the two venues' wrappers
    drv = (X70 / "cross" / "drive_cross.sh").read_text()
    assert ('PLAY=("$PY" -m main.h2h play-many --cells "$W/cells_plan.json" --pairs "$PAIRS" --batch-pairs 500 '
            '--seed 0 --device "$DEV"\n      --purpose ab --family "$FAMILY" --request "$REQUEST" '
            '--label x70_ent0_control --oracle-reveal-mode off)') in drv
    assert '"$OPS/gpu_lock.sh" "$OPS/mem_cap.sh" 32 "${PLAY[@]}"' in drv
    assert 'nice -n 19 taskset -c "$CPUS" "$OPS/mem_cap.sh" 24 "${PLAY[@]}" --threads 3 --torch-threads 3' in drv
    assert X.PROTOCOL == K.PROTO and X.VENUES == {"cuda": ("32", ()), "cpu": ("24", ("--threads", "3",
                                                                                   "--torch-threads", "3"))}


def test_the_play_argv_is_x70s_with_this_crosss_names_and_no_run_bound(planned):
    work, ledger, shas = planned
    got = X.play_argv("PY", work, shas, "cuda", ledger)
    assert got == ["PY", "-m", "main.h2h", "play-many", "--cells", str(work / "cells_plan.json"), "--pairs", "16000",
                   "--batch-pairs", "500", "--seed", "0", "--device", "cuda", "--purpose", "ab", "--family",
                   "x73_swap_vs_ctl_h2h", "--request", "x73_swap_vs_ctl", "--label", "x73_ent_stack",
                   "--oracle-reveal-mode", "off", "--out", str(ledger)]
    ops = repo_path("scripts", "ops")
    assert X.venue_argv(got, "cuda", "") == [str(ops / "gpu_lock.sh"), str(ops / "mem_cap.sh"), "32", *got]
    assert X.venue_argv(got, "cpu", "5-7") == ["nice", "-n", "19", "taskset", "-c", "5-7", str(ops / "mem_cap.sh"),
                                               "24", *got, "--threads", "3", "--torch-threads", "3"]
    # the cold compile of the eval graphs must fit: no run bound on either venue (PREREG §5.2's hazard)
    assert not any(a.startswith("--max") for dev in ("cuda", "cpu") for a in X.venue_argv(got, dev, "5-7"))
    assert "run bound must allow a cold compile" in prereg()
    assert (ops / "gpu_lock.sh").is_file() and (ops / "mem_cap.sh").is_file()


# ------------------------------------------------------------------------------------------------------ the plan
def test_the_plan_is_each_parents_swap_fork_against_its_own_unchanged_fork(planned, world):  # noqa: F811
    work, _ledger, shas = planned
    models = world[0]
    cells = json.loads((work / "cells_plan.json").read_text())
    assert cells == [[str(models / f"rb_x73_swap_s735{p}" / "final_model.zip"),
                      str(models / f"rb_x73_ctl_s736{p}" / "final_model.zip")] for p in (1, 2, 3)]
    assert [(c["parent"], c["player_seed"], c["opponent_run"]) for c in shas["cells"]] == [
        ("rb_b1c_s5101", 7351, "rb_x73_ctl_s7361"), ("rb_b1c_s5102", 7352, "rb_x73_ctl_s7362"),
        ("rb_b1c_s5110", 7353, "rb_x73_ctl_s7363")]
    forks = {f.seed: f for f in F.load_forks(models_dir=models, marker_dir=world[1])[1]}
    assert [c["player_sha256"] for c in shas["cells"]] == [forks[s].sha256 for s in (7351, 7352, 7353)]
    assert [c["opponent_sha256"] for c in shas["cells"]] == [forks[s].sha256 for s in (7361, 7362, 7363)]
    assert (shas["cross"], shas["pairs"], shas["batch_pairs"], shas["family"], shas["request"], shas["rehearsal"],
            shas["reported"], shas["play_pin"]) == ("x73_swap_vs_ctl", 16000, 500, "x73_swap_vs_ctl_h2h",
                                                    "x73_swap_vs_ctl", False, False, F.PIN)
    assert [p["target"] for p in shas["parents"]] == [320_000_000] * 3


def test_the_reported_plan_is_each_fork_against_its_own_parent(ready, world):  # noqa: F811
    cells, shas = X.plan(reported=True, **ready)
    models = world[0]
    assert cells == [[str(models / run / "final_model.zip"), str(models / par / "final_model.zip")]
                     for par, runs in ((F.PARENTS[p - 1], (f"rb_x73_swap_s735{p}", f"rb_x73_ctl_s736{p}"))
                                       for p in (1, 2, 3)) for run in runs]
    assert [c["arm"] for c in shas["cells"]] == ["swap", "ctl"] * 3
    assert [c["opponent_sha256"] for c in shas["cells"]] == [p["sha256"] for p in shas["parents"] for _ in (0, 1)]
    assert (shas["pairs"], shas["family"], shas["request"], shas["reported"]) == (2000, "x73_fork_vs_parent_h2h",
                                                                                 "x73_fork_vs_parent", True)


def test_a_cell_is_planned_only_with_both_forks_valid_and_cleared(ready, world, tmp_path):  # noqa: F811
    models, _markers = world
    guards = ready["guards_dir"]
    with pytest.raises(F.ForksError, match="needs each fork's VOID-guard record"):
        X.plan(**dict(ready, guards_dir=None))
    G.record_path(guards, "rb_x73_ctl_s7362").unlink()
    with pytest.raises(F.ForksError, match="rb_x73_ctl_s7362: no VOID-guard record"):
        X.plan(**ready)
    clear(guards, world)
    clear(guards, world, void=True, seeds=(7353,))
    with pytest.raises(F.ForksError, match="rb_x73_swap_s7353: its VOID-guard record is not clear"):
        X.plan(**ready)
    clear(guards, world)
    # a final rewritten after its guards were read is not the file that was cleared
    (models / "rb_x73_swap_s7351" / "final_model.zip").write_bytes(b"another final")
    with pytest.raises(F.ForksError, match="judged a final at sha256"):
        X.plan(**ready)
    clear(guards, world)
    assert len(X.plan(**ready)[0]) == 3
    # a fork whose own record is wrong refuses the WHOLE plan, naming it
    make_fork(models, 7361, parents_of(world)[0], tb=False, ent_coef=0.0)
    with pytest.raises(F.ForksError, match="rb_x73_ctl_s7361: metadata.json ent_coef"):
        X.plan(**ready)
    # a foreign record (another run's, another schema) is no clearance
    make_fork(models, 7361, parents_of(world)[0], tb=False)
    rec = G.record_path(guards, "rb_x73_ctl_s7361")
    rec.write_text(G.record_path(guards, "rb_x73_ctl_s7362").read_text())
    with pytest.raises(F.ForksError, match="names .*rb_x73_ctl_s7362"):
        X.plan(**ready)


def test_the_plan_takes_the_records_the_guard_reader_writes(world, tmp_path):  # noqa: F811
    """End to end on stand-ins: six forks judged by ``main.x73.guards``, its records clearing the plan."""
    models, markers = world
    pars = train_all(world)
    guards = tmp_path / "guards"
    for seed in F.ORDER:
        log, dry = launch_records(tmp_path / "job", seed, pars[F.parent_index(seed) - 1])
        assert G.main(["fork", "--seed", str(seed), "--launcher-log", str(log), "--rc", "0", "--dry-run", str(dry),
                       "--models-dir", str(models), "--marker-dir", str(markers), "--out",
                       str(G.record_path(guards, F.run_name(seed)))]) == 0
    assert len(X.plan(models_dir=models, marker_dir=markers, guards_dir=guards)[0]) == 3
    assert len(X.plan(reported=True, models_dir=models, marker_dir=markers, guards_dir=guards)[0]) == 6


def test_a_work_dir_belongs_to_one_cross(planned, ready):
    work, _ledger, shas = planned
    X.write_plan(work, json.loads((work / "cells_plan.json").read_text()), shas)        # the same plan: fine
    with pytest.raises(X.CrossRefused) as exc:
        X.write_plan(work, *X.plan(reported=True, **ready))
    assert exc.value.code == X.EXIT_HOLD and json.loads((work / "shas.json").read_text()) == shas


# ------------------------------------------------------------------------------------------------------ the read
def test_the_read_hands_the_frozen_rule_its_three_cells(planned):
    work, ledger, shas = planned
    play(ledger, shas)
    rec = X.read(work, ledger)
    d = json.loads((work / "d.json").read_text())
    assert d["score_pp"] == [score(PCS[n]) for n in range(3)] and d["pairs"] == [16000] * 3 and d["ok"] == [True] * 3
    # a pair scores 0, 1/2, 1, 3/2 or 2 points of its 2 games
    assert d["score_pp"][0] == 50.34375 == 100.0 * (60 / 2 + 7980 + 40 * 3 / 2 + 4020 * 2) / 32000
    assert (rec["outcome"], rec["inconclusive"], rec["n_cells_read"]) == ("READ", [], 3)
    assert d["played_on"] == [{"device": "cuda", "backend": "graph", "rows": 3}]
    assert (d["swap_runs"], d["ctl_runs"]) == ([f"rb_x73_swap_s735{p}" for p in (1, 2, 3)],
                                               [f"rb_x73_ctl_s736{p}" for p in (1, 2, 3)])
    assert [c["n_pairs"] for c in json.loads((work / "cells.json").read_text())] == [16000] * 3
    assert json.loads((work / "read.json").read_text())["decide"] == f"python {F.RULE_FILE} decide {work / 'd.json'}"
    assert X._report(rec, lambda _m: None) == X.EXIT_OK
    # the registered CLI, on the file the reader wrote: a class, and D = the mean of the three leads
    v = decide_cli(work)
    assert v["class"] in ("STACKS", "COSTS", "NOT-SEPARATED")
    assert v["D_pp"] == pytest.approx(math.fsum(score(PCS[n]) - 50.0 for n in range(3)) / 3, abs=1e-12)
    assert v == F.rule()["decide"](d["score_pp"], d["pairs"], d["ok"])


#: (the rows played, a reason the read gives, each cell's ``ok``, does a planned batch lack a row)
NOT_READ = [
    ({"skip": (1,)}, "missing cell", [True, False, True], True),
    ({"cells": {1: [3950, 50, 7999, 50, 3950]}}, "15999 completed pairs < 16000", [True, False, True], True),
    ({"cells": {1: [3950, 50, 8001, 50, 3950]}}, "16001 completed pairs > the registered 16000", [True, False, True],
     False),
    ({"skip": (0, 1)}, "missing cell", [False, False, True], True),
    ({"extra": "cross"}, "1 cell(s) of the request outside the plan", [False, False, False], False),
    # a row with a voided pair is not the registered tool's, whatever its completed count: 16,000 complete beside
    # one voided pair, and 10 voided INSIDE the plan (which §5.1's exact count already refuses)
    ({"voided": {2: 1}}, "1 voided pair(s) and 2 aborted game(s) on record", [True, True, False], False),
    ({"cells": {2: [3800, 100, 7890, 200, 4000]}, "voided": {2: 10}},
     "10 voided pair(s) and 20 aborted game(s) on record", [True, True, False], False),
    ({"cells": {2: [3800, 100, 7890, 200, 4000]}, "voided": {2: 10}}, "15990 completed pairs < 16000",
     [True, True, False], False)]


@pytest.mark.parametrize("kw, why, ok, resumable", NOT_READ)
def test_a_cell_missing_voided_or_not_exactly_16000_pairs_is_inconclusive_and_the_rule_says_so(planned, kw, why, ok,
                                                                                               resumable):
    work, ledger, shas = planned
    if kw.get("extra") == "cross":                       # a cross-parent cell: only the same-parent cells exist
        kw = {"extra": [(shas["cells"][0]["player_sha256"], shas["cells"][1]["opponent_sha256"])]}
    play(ledger, shas, **kw)
    if resumable:                       # a batch a re-run can still play: a HOLD first, and nothing is read
        with pytest.raises(X.CrossRefused) as exc:
            X.read(work, ledger)
        assert exc.value.code == X.EXIT_HOLD and "the look is not spent" in str(exc.value)
        assert not any((work / f).exists() for f in ("d.json", "cells.json", "read.json"))
    rec = X.read(work, ledger, accept_incomplete=resumable)
    assert (work / X.HOLD_FILE).is_file() == resumable
    d = json.loads((work / "d.json").read_text())
    assert rec["outcome"] == "INCONCLUSIVE" and d["ok"] == ok and any(why in r for r in d["inconclusive"]), d
    assert X._report(rec, lambda _m: None) == X.EXIT_INCONCLUSIVE
    v = decide_cli(work)
    assert v["class"] == "INCONCLUSIVE" and "D_pp" not in v


def test_a_cell_that_is_not_ok_is_inconclusive(planned):
    work, ledger, shas = planned
    play(ledger, shas, voided={2: 5334})        # 10,668 aborted of 42,668 attempted games > 25 %, 16,000 pairs complete
    rec = X.read(work, ledger)
    d = json.loads((work / "d.json").read_text())
    assert rec["outcome"] == "INCONCLUSIVE" and d["ok"] == [True, True, False] and d["pairs"] == [16000] * 3
    assert any("> 25 %" in r for r in d["inconclusive"])
    assert decide_cli(work)["class"] == "INCONCLUSIVE"


def test_a_cell_with_a_batch_still_to_play_is_a_hold_and_accepting_it_needs_an_earlier_hold(planned, capsys):
    """PREREG §5.1 reads a cell "after the driver's resume": a planned batch with no row is never read silently."""
    work, ledger, shas = planned
    assert "holds other than exactly 16,000 completed pairs after the driver's resume" in prereg()
    play(ledger, shas, skip=(0, 2))
    rows = X.request_rows(ledger, shas["family"], shas["request"])
    assert X.unplayed(shas, rows) == ["rb_x73_swap_s7351 vs rb_x73_ctl_s7361: 0 of 16000 planned pairs hold a row",
                                      "rb_x73_swap_s7353 vs rb_x73_ctl_s7363: 0 of 16000 planned pairs hold a row"]
    with pytest.raises(X.CrossRefused) as exc:                        # accepting before any hold: usage
        X.read(work, ledger, accept_incomplete=True)
    assert exc.value.code == X.EXIT_USAGE and "--accept-incomplete is taken only after" in str(exc.value)
    assert not any((work / f).exists() for f in ("d.json", "cells.json", "read.json", X.HOLD_FILE))
    args = ["read", "--work-dir", str(work), "--ledger-root", str(ledger)]
    assert X.main(args) == X.EXIT_HOLD and "2 planned cell(s) have a batch with no row" in capsys.readouterr().err
    held = json.loads((work / X.HOLD_FILE).read_text())
    assert len(held) == 1 and len(held[0]["unplayed"]) == 2 and held[0]["why"] == "a read was asked for"
    assert not any((work / f).exists() for f in ("d.json", "cells.json", "read.json"))
    play(ledger, shas, skip=(1,))                                     # the re-run's batches
    assert X.unplayed(shas, X.request_rows(ledger, shas["family"], shas["request"])) == []
    assert X.main(args) == X.EXIT_OK
    d = json.loads((work / "d.json").read_text())
    assert d["ok"] == [True] * 3 and d["pairs"] == [16000] * 3 and decide_cli(work)["class"] != "INCONCLUSIVE"


def test_a_spent_look_is_re_derived_without_the_flag_and_a_voided_row_is_never_a_hold(planned):
    work, ledger, shas = planned
    play(ledger, shas, skip=(1,))
    with pytest.raises(X.CrossRefused):
        X.read(work, ledger)
    assert X.read(work, ledger, accept_incomplete=True)["outcome"] == "INCONCLUSIVE"
    assert X.read(work, ledger)["outcome"] == "INCONCLUSIVE"          # read.json exists: re-derived
    assert len(json.loads((work / X.HOLD_FILE).read_text())) == 1     # and a re-derivation notes no new hold
    rows = [{"player": {"sha256": "p", "id": "P"}, "opponent": {"sha256": "o", "id": "O"},
             "pairs": {"n_pairs": 15990, "voided": 10}, "counts": {"aborted": 13}}]
    one = {"pairs": 16000, "cells": [{"player_sha256": "p", "opponent_sha256": "o", "player_run": "P",
                                      "opponent_run": "O"}]}
    assert X.unplayed(one, rows) == []                                # attempted, so nothing to resume
    assert X.voids_on_record(rows) == {("p", "o"): ("P", "O", 10, 13)}
    assert X.void_reason(("P", "O", 10, 13), "why") == (
        "cell P vs O: 10 voided pair(s) and 13 aborted game(s) on record; the play tool at the pin writes none, so "
        "the cell is not read (why)")
    assert X.voids_on_record([dict(rows[0], pairs={"n_pairs": 16000, "voided": 0}, counts={"aborted": 0})]) == {}
    assert X.unplayed(one, [dict(rows[0], pairs={"n_pairs": 15500, "voided": 0})]) == [
        "P vs O: 15500 of 16000 planned pairs hold a row"]


def test_the_never_voiding_claim_cites_a3ps_registered_check_and_both_tools_share_the_hold_file():
    """The module docstring rests "the play tool at the pin never voids a pair" on A3′'s executed check at ITS
    play pin: that holds for this pin only while both tools restate the same registered sentence and constants."""
    from main.a3p import gf as GF
    from main.a3p import units as U

    a3 = " ".join((repo_path(U.PREREG)).read_text().split())
    assert "`main.h2h play-many` **never voids a pair.**" in a3 and f"the play pin `{GF.PLAY_PIN[:8]}`" in a3
    assert (GF.BATCH_PAIRS, GF.SCHEDULE_SEED, GF.PROTOCOL) == (X.BATCH_PAIRS, X.SCHEDULE_SEED, X.PROTOCOL)
    assert GF.HOLD_FILE == X.HOLD_FILE == "incomplete_hold.json"


def _other_venue(n, row):
    if n == 1:
        row["compute"].update(device="cpu", backend="eager")


@pytest.mark.parametrize("edit, why", [
    (_other_venue, "more than one device/backend"),
    (lambda n, row: row.update(commit="0" * 40) if n == 0 else None, "not the play pin"),
    (lambda n, row: row["seed"].update(schedule_seed=1) if n == 2 else None, "schedule seed"),
])
def test_rows_of_another_venue_pin_or_seed_are_refused_before_any_cell_is_read(planned, edit, why):
    work, ledger, shas = planned
    play(ledger, shas, edit=edit)
    with pytest.raises(X.CrossRefused) as exc:
        X.read(work, ledger)
    assert exc.value.code == X.EXIT_ROWS and why in str(exc.value)
    assert not (work / "d.json").exists() and not (work / "read.json").exists()


def test_no_row_is_a_refusal_and_the_venue_check_holds_a_cross_to_its_first_device(planned):
    work, ledger, shas = planned
    register(ledger, shas).close()
    with pytest.raises(X.CrossRefused) as exc:
        X.read(work, ledger)
    assert exc.value.code == X.EXIT_ROWS and "the look is not spent" in str(exc.value)
    play(ledger, shas, skip=(2,), edit=lambda n, row: row["compute"].update(device="cuda:0"))
    X.venue_check(shas, "cuda", ledger)
    with pytest.raises(X.CrossRefused) as exc:
        X.venue_check(shas, "cpu", ledger)
    assert exc.value.code == X.EXIT_ROWS and "never on 'cpu'" in str(exc.value)


def test_the_read_refuses_a_plan_that_is_not_the_registered_cross(planned):
    work, ledger, shas = planned
    (work / "shas.json").write_text(json.dumps(dict(shas, pairs=4000)))
    with pytest.raises(X.CrossRefused) as exc:
        X.read(work, ledger)
    assert exc.value.code == X.EXIT_REFUSED


# ---------------------------------------------------------------------------------------------------- the driver
class Runner:
    """``subprocess.run`` recorded: git answers as told, the load step answers ``LOAD-OK`` for every file not in
    ``unloadable``, ``family-register`` registers in the test's ledger, the play records ``self.rows`` (keyword
    arguments of :func:`play`) and exits ``self.play_rc``."""

    def __init__(self, ledger: Path, *, head=X.PLAY_PIN, dirty="", register_rc=0, play_rc=0, rows=None,
                 unloadable=()):
        self.ledger, self.head, self.dirty = ledger, head, dirty
        self.register_rc, self.play_rc, self.rows, self.unloadable, self.calls = register_rc, play_rc, rows, unloadable, []

    def __call__(self, argv, **kw):
        self.calls.append((list(argv), kw))
        if argv[0] == "git":
            return SimpleNamespace(returncode=0, stdout=self.head + "\n" if "rev-parse" in argv else self.dirty)
        if X.LOAD_SNIPPET in argv:
            files = argv[argv.index(X.LOAD_SNIPPET) + 1:]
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
def driven(ready, tmp_path, monkeypatch):
    monkeypatch.delenv("TORCHINDUCTOR_CACHE_DIR", raising=False)
    monkeypatch.setenv("CUDA_VISIBLE_DEVICES", "0")                # the caller's shell sees the card
    return dict(ready, ledger_root=tmp_path / "ledger", py="PY", cpus="5-7")


def test_drive_plans_loads_at_the_pin_registers_plays_and_reads_once(driven, tmp_path):
    work, pin = tmp_path / "work", tmp_path / "pin"
    run = Runner(driven["ledger_root"], rows={})
    assert X.drive(pin, work, "cuda", run=run, **driven) == X.EXIT_OK
    argvs = [c[0] for c in run.calls]
    assert [a[:4] for a in argvs[:2]] == [["git", "-C", str(pin), "rev-parse"], ["git", "-C", str(pin), "status"]]
    assert argvs[1][4:] == ["--porcelain", "--untracked-files=no", "--", "src", "data"]
    shas = json.loads((work / "shas.json").read_text())
    files = sorted({c[k] for c in shas["cells"] for k in ("player_file", "opponent_file")})
    load, lkw = run.calls[2]
    ops = repo_path("scripts", "ops")
    assert load == ["nice", "-n", "19", "taskset", "-c", "5-7", str(ops / "mem_cap.sh"), "--max-s", "600", "12", "PY",
                    "-c", X.LOAD_SNIPPET, *files] and len(files) == 6
    assert lkw["env"]["CUDA_VISIBLE_DEVICES"] == "" and lkw["cwd"] == str(pin)       # the load is on the CPU
    reg, kw = run.calls[3]
    assert reg == ["PY", "-m", "main.eval_ledger", "family-register", "--root", str(driven["ledger_root"]), "--id",
                   "x73_swap_vs_ctl_h2h", "--decision-kind", "ab_verdict", "--rule", X.FAMILY_RULE, "--protocol",
                   "gen3_eval_protocol_v1_h2h", "--commit", X.PLAY_PIN]
    played, pkw = run.calls[4]
    assert played == X.venue_argv(X.play_argv("PY", work, shas, "cuda", driven["ledger_root"]), "cuda", "5-7")
    for k in (lkw, kw, pkw):                             # the pin's code loads, registers and plays
        assert k["cwd"] == str(pin) and k["env"]["PYTHONPATH"] == str(pin / "src")
        assert k["env"]["GEN3AI_SHARED_COMPILE_CACHE"] == "0"
    assert pkw["env"]["TORCHINDUCTOR_CACHE_DIR"] == str(work / "inductor_cache")
    assert pkw["env"]["CUDA_VISIBLE_DEVICES"] == "0"               # the play keeps the caller's card
    assert len(run.calls) == 5 and json.loads((work / "d.json").read_text())["score_pp"][0] == 50.34375
    assert "play: " in (work / "run.log").read_text()
    # ONE look: a second drive plays nothing and holds
    again = Runner(driven["ledger_root"], rows={})
    assert X.drive(pin, work, "cuda", run=again, **driven) == X.EXIT_HOLD and again.calls == []
    assert "ONE look is spent" in (work / "run.log").read_text()


def test_drive_keeps_the_callers_inductor_cache_and_on_cpu_hides_the_card(driven, tmp_path, monkeypatch):
    monkeypatch.setenv("TORCHINDUCTOR_CACHE_DIR", "/fresh/cache")
    monkeypatch.setenv("CUDA_VISIBLE_DEVICES", "0")
    work = tmp_path / "work"
    run = Runner(driven["ledger_root"], rows={"edit": lambda n, row: row["compute"].update(device="cpu",
                                                                                         backend="eager")})
    assert X.drive(tmp_path / "pin", work, "cpu", run=run, **driven) == X.EXIT_OK
    played, kw = run.calls[4]
    assert played[:6] == ["nice", "-n", "19", "taskset", "-c", "5-7"] and played[-4:] == ["--threads", "3",
                                                                                         "--torch-threads", "3"]
    assert kw["env"]["CUDA_VISIBLE_DEVICES"] == "" and played[played.index("--device") + 1] == "cpu"
    assert kw["env"]["TORCHINDUCTOR_CACHE_DIR"] == "/fresh/cache"


@pytest.mark.parametrize("runner, code, n_calls", [
    (dict(head="0" * 40), X.EXIT_HOLD, 1),
    (dict(dirty=" M src/main/h2h/play.py\n"), X.EXIT_HOLD, 2),
    (dict(unloadable=("rb_x73_swap_s7352",)), X.EXIT_HOLD, 3),
    (dict(register_rc=2), X.EXIT_REFUSED, 4),
    (dict(play_rc=1, rows={}), X.EXIT_PLAY, 5),
    (dict(rows={"skip": (0,)}), X.EXIT_HOLD, 5),
    (dict(rows={"voided": {0: 1}}), X.EXIT_INCONCLUSIVE, 5),
    (dict(rows={"edit": _other_venue}), X.EXIT_ROWS, 5),
])
def test_drives_exit_codes(driven, tmp_path, runner, code, n_calls):
    work = tmp_path / "work"
    run = Runner(driven["ledger_root"], **runner)
    assert X.drive(tmp_path / "pin", work, "cuda", run=run, **driven) == code
    assert len(run.calls) == n_calls
    assert (work / "read.json").exists() == (code == X.EXIT_INCONCLUSIVE)        # else the look is not spent
    assert (work / X.HOLD_FILE).exists() == bool(runner.get("play_rc") or "skip" in (runner.get("rows") or {}))
    if code == X.EXIT_PLAY:                               # an interrupted play is RESUMED by the next drive
        ok = Runner(driven["ledger_root"], rows={})
        assert X.drive(tmp_path / "pin", work, "cuda", run=ok, **driven) == X.EXIT_OK
    if runner.get("unloadable"):                          # a final the pin cannot load: named, nothing registered
        text = (work / "run.log").read_text()
        assert "HOLD (exit 5)" in text and "rb_x73_swap_s7352" in text and "[ModelVersion] FATAL" in text
        assert not (driven["ledger_root"]).exists()


def test_drive_holds_on_a_dropped_batch_and_the_re_run_plays_it_and_reads(driven, tmp_path):
    """A batch the play dropped while exiting 0 (a voided ledger claim) must not spend the ONE look: HOLD, resume."""
    work, pin = tmp_path / "work", tmp_path / "pin"
    first = Runner(driven["ledger_root"], rows={"skip": (1,)})
    assert X.drive(pin, work, "cuda", run=first, **driven) == X.EXIT_HOLD and len(first.calls) == 5
    assert not any((work / f).exists() for f in ("read.json", "d.json", "cells.json"))
    assert json.loads((work / X.HOLD_FILE).read_text())[0]["unplayed"] == [
        "rb_x73_swap_s7352 vs rb_x73_ctl_s7362: 0 of 16000 planned pairs hold a row"]
    log = (work / "run.log").read_text()
    assert "HOLD (exit 5): 1 planned cell(s) have a batch with no row" in log and "Re-run `drive`" in log
    again = Runner(driven["ledger_root"], rows={"skip": (0, 2)})
    assert X.drive(pin, work, "cuda", run=again, **driven) == X.EXIT_OK and len(again.calls) == 5
    d = json.loads((work / "d.json").read_text())
    assert d["score_pp"] == [score(PCS[n]) for n in range(3)] and d["ok"] == [True] * 3
    assert json.loads((work / "read.json").read_text())["outcome"] == "READ"
    assert decide_cli(work)["class"] in ("STACKS", "COSTS", "NOT-SEPARATED")


def test_accept_incomplete_reads_only_after_a_hold_and_only_after_playing_again(driven, tmp_path):
    work, pin = tmp_path / "work", tmp_path / "pin"
    never = Runner(driven["ledger_root"], rows={"skip": (1,)})
    assert X.drive(pin, work, "cuda", run=never, accept_incomplete=True, **driven) == X.EXIT_USAGE
    assert never.calls == [] and "--accept-incomplete is taken only after" in (work / "run.log").read_text()
    assert X.drive(pin, work, "cuda", run=Runner(driven["ledger_root"], rows={"skip": (1,)}), **driven) == X.EXIT_HOLD
    still = Runner(driven["ledger_root"], rows={"skip": (0, 1, 2)})                   # the re-run records nothing new
    assert X.drive(pin, work, "cuda", run=still, **driven) == X.EXIT_HOLD
    assert len(json.loads((work / X.HOLD_FILE).read_text())) == 2 and not (work / "read.json").exists()
    failing = Runner(driven["ledger_root"], play_rc=1)                                # and now the play itself fails
    assert X.drive(pin, work, "cuda", run=failing, **driven) == X.EXIT_PLAY and not (work / "read.json").exists()
    assert json.loads((work / X.HOLD_FILE).read_text())[-1]["why"] == "play-many exited 1"
    assert X.drive(pin, work, "cuda", run=failing, accept_incomplete=True, **driven) == X.EXIT_INCONCLUSIVE
    assert len(failing.calls) == 10                                                   # it played again before reading
    d = json.loads((work / "d.json").read_text())
    assert d["ok"] == [True, False, True] and any("missing cell" in r for r in d["inconclusive"])
    assert decide_cli(work)["class"] == "INCONCLUSIVE"
    assert "--accept-incomplete: reading the cross as it stands" in (work / "run.log").read_text()
    assert X.drive(pin, work, "cuda", run=failing, **driven) == X.EXIT_HOLD           # the look is spent now


def test_drive_refuses_before_the_pin_plays_when_a_fork_does_not_verify(driven, tmp_path, world):  # noqa: F811
    make_fork(world[0], 7363, parents_of(world)[2], tb=False, pins=[F.PIN, F.PIN])
    run = Runner(driven["ledger_root"], rows={})
    assert X.drive(tmp_path / "pin", tmp_path / "work", "cuda", run=run, **driven) == X.EXIT_REFUSED
    assert [c[0][0] for c in run.calls] == ["git", "git"] and not (tmp_path / "work" / "shas.json").exists()
    assert X.drive(tmp_path / "pin", tmp_path / "work", "tpu", run=run, **driven) == X.EXIT_USAGE


def test_drive_refuses_to_start_on_the_other_venue(driven, tmp_path):
    work = tmp_path / "work"
    _cells, shas = X.plan(**{k: driven[k] for k in ("models_dir", "marker_dir", "guards_dir")})
    play(driven["ledger_root"], shas, skip=(2,))                   # two cells already on the card
    run = Runner(driven["ledger_root"], rows={})
    assert X.drive(tmp_path / "pin", work, "cpu", run=run, **driven) == X.EXIT_ROWS
    assert len(run.calls) == 4 and not (work / "read.json").exists()


def test_the_load_check_names_a_file_the_pin_does_not_load(driven, tmp_path):
    files = ["/m/a/final_model.zip", "/m/b/final_model.zip"]
    ok = Runner(tmp_path / "ledger")
    assert X.load_check(tmp_path / "pin", files, run=ok, py="PY", cpus="5-7") == []
    bad = Runner(tmp_path / "ledger", unloadable=("/m/b/",))
    probs = X.load_check(tmp_path / "pin", files, run=bad, py="PY", cpus="5-7")
    assert len(probs) == 1 and "did not load ['/m/b/final_model.zip'] (exit 1)" in probs[0]
    # a loader that exits 0 without naming a file did not load it
    silent = lambda argv, **kw: SimpleNamespace(returncode=0, stdout=f"LOAD-OK {'0' * 64} {files[0]}\n", stderr="")  # noqa: E731
    assert "did not load ['/m/b/final_model.zip'] (exit 0)" in X.load_check(tmp_path / "pin", files, run=silent,
                                                                             py="PY", cpus="5-7")[0]
    # the snippet is the PIN's own loader, checked for the names it calls at the pin
    for name in ("resolve_player", "check_core_flags", "check_team_source", "_load_host"):
        assert name in X.LOAD_SNIPPET
    compile(X.LOAD_SNIPPET, "<load>", "exec")


# ------------------------------------------------------------------------------------------- the reported cross
def test_the_reported_cross_waits_for_the_deciding_one_and_reports_without_a_class(driven, tmp_path):
    pin, work2 = tmp_path / "pin", tmp_path / "work2"
    early = Runner(driven["ledger_root"], rows={})
    assert X.drive(pin, work2, "cuda", reported=True, run=early, **driven) == X.EXIT_HOLD
    assert [c[0][0] for c in early.calls] == ["git", "git"] and "AFTER the deciding one" in (work2 / "run.log").read_text()
    assert X.drive(pin, tmp_path / "work", "cuda", run=Runner(driven["ledger_root"], rows={}), **driven) == 0
    run = Runner(driven["ledger_root"], rows={})
    assert X.drive(pin, work2, "cuda", reported=True, run=run, **driven) == X.EXIT_OK
    load = run.calls[2][0]
    assert len(load[load.index(X.LOAD_SNIPPET) + 1:]) == 9          # six forks and three parents
    reg, played = run.calls[3][0], run.calls[4][0]
    assert reg[reg.index("--id") + 1] == "x73_fork_vs_parent_h2h" and reg[reg.index("--rule") + 1] == X.REPORTED_RULE
    assert (played[played.index("--pairs") + 1], played[played.index("--request") + 1],
            played[played.index("--label") + 1]) == ("2000", "x73_fork_vs_parent", "x73_ent_stack")
    rep = json.loads((work2 / "report.json").read_text())
    assert rep["decides"] == "nothing" and rep["read"] is True and "class" not in rep
    assert not (work2 / "d.json").exists()
    leads = [score(REP[n]) - 50.0 for n in range(6)]
    assert [c["lead_pp"] for c in rep["fork_vs_parent"]] == pytest.approx(leads, abs=1e-12)
    assert leads == pytest.approx([0.5, 0.75, 1.0, 1.25, 1.5, 1.75], abs=1e-12)
    assert [(c["parent"], c["arm"]) for c in rep["fork_vs_parent"]] == [(p, a) for p in F.PARENTS for a in ("swap", "ctl")]
    diffs = [leads[0] - leads[1], leads[2] - leads[3], leads[4] - leads[5]]
    assert rep["swap_minus_ctl_pp"] == pytest.approx(diffs, abs=1e-12)
    assert rep["D2_pp"] == pytest.approx(-0.25, abs=1e-12)
    # GAME NOISE ONLY: each cell's binomial bound at 2,000 pairs, two cells a parent, three parents
    half = 1.6448536269514722 * math.sqrt(2 * (2500 / (2 * 2000)) / 3)
    assert rep["half_pp"] == pytest.approx(half, abs=1e-12) and rep["half_pp"] == pytest.approx(1.0617, abs=1e-4)
    assert rep["interval90_pp"] == [rep["D2_pp"] - rep["half_pp"], rep["D2_pp"] + rep["half_pp"]]
    cell_half = 1.6448536269514722 * math.sqrt(2500 / (2 * 2000))
    assert rep["fork_vs_parent"][0]["hi_pp"] - rep["fork_vs_parent"][0]["lead_pp"] == pytest.approx(cell_half, abs=1e-12)


def test_a_reported_cross_with_a_short_cell_reports_no_statistic(driven, tmp_path):
    pin = tmp_path / "pin"
    assert X.drive(pin, tmp_path / "work", "cuda", run=Runner(driven["ledger_root"], rows={}), **driven) == 0
    work2 = tmp_path / "work2"
    run = Runner(driven["ledger_root"], rows={"cells": {3: [480, 10, 999, 10, 500]}})
    # a cell short of its pairs is a batch a re-run can still play: the reported cross HOLDs too, nothing written
    assert X.drive(pin, work2, "cuda", reported=True, run=run, **driven) == X.EXIT_HOLD
    assert (work2 / X.HOLD_FILE).is_file() and not any((work2 / f).exists() for f in ("report.json", "read.json",
                                                                                      "cells.json"))
    still = Runner(driven["ledger_root"], rows={"skip": tuple(range(6))})
    assert X.drive(pin, work2, "cuda", reported=True, run=still, accept_incomplete=True, **driven) == X.EXIT_INCONCLUSIVE
    assert not (work2 / "d.json").exists()
    rep = json.loads((work2 / "report.json").read_text())
    assert rep["read"] is False and "D2_pp" not in rep and any("1999 completed pairs" in r for r in rep["inconclusive"])


# ------------------------------------------------------------------------------------------------- the rehearsal
def test_a_rehearsal_has_its_own_names_needs_no_guards_and_never_yields_cells_the_rule_can_read(driven, tmp_path):
    work = tmp_path / "work"
    tiny = {n: [0, 0, 3, 0, 1] for n in range(3)}
    run = Runner(driven["ledger_root"], rows={"cells": tiny})
    kw = dict(driven, guards_dir=None)
    assert X.drive(tmp_path / "pin", work, "cuda", run=run, rehearsal_pairs=4, **kw) == X.EXIT_OK
    shas, d = json.loads((work / "shas.json").read_text()), json.loads((work / "d.json").read_text())
    assert (shas["family"], shas["request"], shas["pairs"], shas["batch_pairs"]) == (
        "x73_rehearsal_h2h", "x73_rehearsal_swap_vs_ctl", 4, 4)
    played, reg = run.calls[4][0], run.calls[3][0]
    assert played[played.index("--label") + 1] == "x73_rehearsal" and played[played.index("--pairs") + 1] == "4"
    assert reg[reg.index("--rule") + 1] == X.REHEARSAL_RULE
    assert (d["score_pp"], d["pairs"], d["ok"]) == ([], [], []) and d["rehearsal_score_pp"] == [62.5] * 3
    assert json.loads((work / "read.json").read_text())["outcome"] == "REHEARSAL"
    assert decide_cli(work)["class"] == "INCONCLUSIVE"
    short = Runner(tmp_path / "ledger3", rows={"cells": tiny, "skip": (2,)})     # a rehearsal holds the same way
    assert X.drive(tmp_path / "pin", tmp_path / "work3", "cuda", run=short, rehearsal_pairs=4,
                   **dict(kw, ledger_root=tmp_path / "ledger3")) == X.EXIT_HOLD
    assert not (tmp_path / "work3" / "d.json").exists()
    for bad in (0, 16000, 16001):
        with pytest.raises(F.ForksError, match="rehearsal-pairs"):
            X.plan(rehearsal_pairs=bad, **{k: driven[k] for k in ("models_dir", "marker_dir", "guards_dir")})
    # a reported rehearsal needs no deciding cross before it, and its statistic never sits where a report's does
    work2 = tmp_path / "work2"
    run2 = Runner(tmp_path / "ledger2", rows={"cells": {n: [0, 0, 3, 0, 1] for n in range(6)}})
    assert X.drive(tmp_path / "pin", work2, "cuda", reported=True, run=run2, rehearsal_pairs=4,
                   **dict(kw, ledger_root=tmp_path / "ledger2")) == X.EXIT_OK
    rep = json.loads((work2 / "report.json").read_text())
    assert rep["read"] is False and "D2_pp" not in rep and rep["rehearsal_stat"]["D2_pp"] == 0.0


def test_the_cli_plans_reads_and_reports_refusals(planned, ready, world, capsys):  # noqa: F811
    work, ledger, shas = planned
    args = ["--work-dir", str(work), "--ledger-root", str(ledger)]
    src = ["--models-dir", str(world[0]), "--marker-dir", str(world[1])]
    assert X.main(["plan", *src, "--guards-dir", str(ready["guards_dir"]), *args]) == 0
    assert X.main(["plan", *src, *args]) == X.EXIT_REFUSED                       # no guard records named
    assert X.main(["plan", *src, "--guards-dir", str(ready["guards_dir"]), "--reported", *args]) == X.EXIT_HOLD
    register(ledger, shas).close()
    assert X.main(["venue-check", "--device", "cuda", *args]) == 0
    assert X.main(["read", *args]) == X.EXIT_ROWS
    play(ledger, shas, skip=(1,))
    assert X.main(["read", *args]) == X.EXIT_HOLD and not (work / "read.json").exists()
    assert X.main(["read", "--accept-incomplete", *args]) == X.EXIT_INCONCLUSIVE
    assert X.main(["read", *args]) == X.EXIT_INCONCLUSIVE                        # the spent look, re-derived
    assert X.main(["read", "--work-dir", str(work / "nowhere"), "--ledger-root", str(ledger)]) == X.EXIT_USAGE
    assert "REFUSED" in capsys.readouterr().err


def test_the_rows_are_read_under_the_terms_the_cells_are_read_under():
    """The venue / pin / seed check must see exactly the rows the cells pool: one declaration's terms, two names."""
    import dataclasses

    import main.h2h.cross as HX

    assert dataclasses.replace(X.ROWS_READ, name=HX.FAMILY_READ_OFF.name) == HX.FAMILY_READ_OFF
    assert X.ROWS_READ.name == "main.x73.cross.rows" != HX.FAMILY_READ_OFF.name
    assert X.ROWS_READ.regime.protocol == X.PROTOCOL
