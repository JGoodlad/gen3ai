"""The floor reader on a run dir caught MID-LAUNCH (``main.x72.floor``; X73's two fixes of 2026-12-03 carried into
the shared reader, so X72's and X74's floors both have them): no lineage record yet, or an events file still being
written as ``<name>.tmp``. Each is NOT-READY while no row has passed the mark and REFUSED once one has; a torn
lineage record is refused. The tests marked REVERT fail with the fix reverted (the old reader READ such a run with no
fork boundary, or read past a ``.tmp`` as if the run were whole). Synthetic run dirs only."""
from __future__ import annotations

import json
from pathlib import Path

import pytest

from main.x72 import finals as F
from main.x72 import floor as FL
from main.x72.floor_test import GAP, line, make_run, write_tb

OWN = "events.out.tfevents.1800000000.host.1.0"


@pytest.fixture()
def models(tmp_path):
    m = tmp_path / "models"
    m.mkdir()
    return m


def launching(models: Path, seed: int) -> Path:
    """A fork's run dir as the launcher leaves it BEFORE the trainer's first save: logs, the compile cache, the
    pool's snapshots dir, and no ``metadata.json`` (the 2026-12-03 X73W HOLD at fork 7351's first floor poll)."""
    d = models / F.run_name(seed)
    for sub in ("compile_cache", "snapshots"):
        (d / sub).mkdir(parents=True, exist_ok=True)
    (d / "launcher_child.full.log").write_text("starting ...\n")
    return d


def test_a_run_dir_before_its_lineage_record_is_not_ready_at_every_mark(models):
    launching(models, 7341)
    for mark in FL.MARKS:
        rec = FL.read(1, mark, models_dir=models, seeds=[7341])
        assert (rec["outcome"], rec["not_ready"], FL.exit_code(rec)) == ("NOT-READY", [7341], FL.EXIT_NOT_READY)
        assert rec["lineages"][0]["reason"] == "no lineage record yet (metadata.json not written)"   # REVERT


def test_rows_past_the_mark_with_no_lineage_record_are_refused_never_read(models, capsys):
    """REVERT: the old reader took a dir with no record as a fresh run and READ every row, the parent's included."""
    d = launching(models, 7341)
    mark = FL.mark_step(1, "5M")
    write_tb(d, line(mark - 49 * GAP, 50, 0.45), OWN)              # the last row sits AT the mark: nothing past it
    assert FL.exit_code(FL.read(1, "5M", models_dir=models, seeds=[7341])) == FL.EXIT_NOT_READY
    write_tb(d, line(mark - 49 * GAP, 51, 0.45), OWN)              # one row past the mark, still no record
    with pytest.raises(FL.FloorError, match="no lineage record .* already pass the 5M mark"):
        FL.read(1, "5M", models_dir=models, seeds=[7341])
    assert FL.exit_code(FL.read(1, "10M", models_dir=models, seeds=[7341])) == FL.EXIT_NOT_READY
    write_tb(d, line(mark - 49 * GAP, 51, 0.45) + [(F.target(1), 1.9e9, 0.45)], OWN)
    with pytest.raises(FL.FloorError, match="already pass the end mark"):
        FL.read(1, "end", models_dir=models, seeds=[7341])
    args = ["read", "--round", "1", "--mark", "5M", "--models-dir", str(models), "--seed", "7341"]
    assert FL.main(args) == FL.EXIT_REFUSED and "REFUSED" in capsys.readouterr().err


def _tmp_beside(run: Path, tmp_path: Path) -> Path:
    """A ``*.tmp`` copy of a real events file in the run's ``tb/``: ``inherit_tb``'s write before its rename."""
    write_tb(tmp_path / "src", [(1, 1.0, 0.01)], "x")
    torn = run / "tb" / "events.out.tfevents.0000000000.inherited.0.0.tmp"
    torn.write_bytes((tmp_path / "src" / "tb" / "x").read_bytes())
    return torn


def test_an_events_tmp_is_not_ready_before_the_mark_and_refused_after_it(models, tmp_path):
    mark = FL.mark_step(1, "5M")
    run = make_run(models, 7341, line(mark - 25 * GAP, 30, 0.45))
    assert FL.read(1, "5M", models_dir=models, seeds=[7341])["outcome"] == "NOT-FIRED"
    torn = _tmp_beside(run, tmp_path)
    # REVERT: the old reader skipped the .tmp and READ the run as whole
    with pytest.raises(FL.FloorError, match=r"still being written although .* pass the 5M mark"):
        FL.read(1, "5M", models_dir=models, seeds=[7341])
    rec = FL.read(1, "10M", models_dir=models, seeds=[7341])         # +10M is not passed: a wait, not a fault
    assert rec["outcome"] == "NOT-READY"
    assert rec["lineages"][0]["reason"] == f"events file(s) being written ({torn.name})"   # REVERT
    torn.unlink()
    assert FL.read(1, "5M", models_dir=models, seeds=[7341])["outcome"] == "NOT-FIRED"


def test_a_torn_lineage_record_is_refused_not_read_as_a_fresh_run(models):
    """REVERT: a record that does not parse read as no record, so every row (the parent's too) was the run's."""
    mark = FL.mark_step(1, "5M")
    run = make_run(models, 7341, line(mark - 25 * GAP, 30, 0.45))
    (run / "tb" / "INHERITED_FROM.json").unlink()
    (run / "metadata.json").write_text('{"lineage": {"fork_st')
    with pytest.raises(FL.FloorError, match="metadata.json: unreadable or not a JSON object"):
        FL.read(1, "5M", models_dir=models, seeds=[7341])
    (run / "metadata.json").write_text("[]")
    with pytest.raises(FL.FloorError, match="not a JSON object"):
        FL.read(1, "5M", models_dir=models, seeds=[7341])


def test_the_tmp_test_is_the_shared_predicates(models, tmp_path):
    """No reader here keeps its own idea of a write in progress: ``_writing`` is the complement of
    ``agents.training.tb_inherit.is_events_data_file`` over the ``tfevents`` files."""
    from agents.training.tb_inherit import WRITE_IN_PROGRESS_SUFFIX, is_events_data_file

    run = make_run(models, 7341, line(FL.mark_step(1, "5M"), 5, 0.45))
    torn = _tmp_beside(run, tmp_path)
    (run / "tb" / "notes.tmp").write_text("not an events file")
    assert FL._writing(run) == [torn.name] and torn.name.endswith(WRITE_IN_PROGRESS_SUFFIX)
    assert not is_events_data_file(torn) and all(is_events_data_file(p) for p in (run / "tb").glob("*tfevents*")
                                                 if p != torn)
    assert json.loads((run / "metadata.json").read_text())["lineage"]["fork_step"] == 300_061_272
