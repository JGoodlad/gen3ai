"""``main.ops.run_ref.scalar_events`` and ``main.x35.tbrows.superseded`` on a RE-TRAINED step range.

A leg abandoned after a fault and redone from an earlier final leaves its rows in the older event file, at steps the
redo need not hit exactly (rb_b1c_s5110, ~200.02M-201.0M, 2026-11-28): keep-last per step would still count both
branches, so a later-written file supersedes the earlier rows at or after its own first step.
"""
import json
import os

from main.ops.run_ref import scalar_events
from main.x35.tbrows import load_segments, superseded

TAG = "train/approx_kl"


def _write(tb_dir, name, wall0, rows):
    from tensorboard.compat.proto import event_pb2
    from tensorboard.summary.writer.record_writer import RecordWriter

    os.makedirs(tb_dir, exist_ok=True)
    with open(os.path.join(tb_dir, name), "wb") as fh:
        w = RecordWriter(fh)
        w.write(event_pb2.Event(wall_time=wall0, file_version="brain.Event:2").SerializeToString())
        for i, (step, val) in enumerate(rows):
            ev = event_pb2.Event(wall_time=wall0 + i, step=step)
            ev.summary.value.add(tag=TAG, simple_value=float(val))
            w.write(ev.SerializeToString())


def _run(tmp_path):
    run = tmp_path / "rb_b1c_s9999"
    (run / "tb").mkdir(parents=True)
    (run / "metadata.json").write_text(json.dumps({"lineage": {"schema": 1, "role": "fresh"}}))
    # the abandoned leg: 100..300, its last step twice (the final dump); the redo from 150, written LATER
    _write(str(run / "tb"), "events.out.tfevents.1700000000.host.1.0", 1_000.0,
           [(100, 1.0), (200, 9.0), (250, 9.0), (300, 9.0), (300, 9.5)])
    _write(str(run / "tb"), "events.out.tfevents.1700000900.host.2.0", 5_000.0,
           [(150, 2.0), (220, 2.0), (280, 2.0), (280, 2.5)])
    return run


def test_a_later_file_supersedes_the_abandoned_branch_and_one_files_final_pair_stays(tmp_path):
    got = scalar_events(_run(tmp_path), [TAG])
    assert [(e.step, e.value) for e in got[TAG]] == [(100, 1.0), (150, 2.0), (220, 2.0), (280, 2.0), (280, 2.5)]


def test_supersede_false_returns_every_row_written(tmp_path):
    got = scalar_events(_run(tmp_path), [TAG], supersede=False)
    assert len(got[TAG]) == 9


def test_the_segments_reader_keeps_the_later_branch_and_counts_the_rest(tmp_path):
    segs, dropped = superseded(load_segments(str(_run(tmp_path)), [TAG], after_step=None))
    assert [s.rows[TAG] for s in segs] == [[(100, 1.0)], [(150, 2.0), (220, 2.0), (280, 2.0), (280, 2.5)]]
    assert dropped == 4


def test_an_events_tmp_file_is_a_write_in_progress_and_is_skipped(tmp_path):
    """``tb_inherit`` writes ``<name>.tmp`` and renames it: opening the ``.tmp`` races the rename (2026-12-03 X73W
    HOLD), and its rows are never data. A finished run holds none, so it reads as before."""
    run = _run(tmp_path)
    before = [(e.step, e.value) for e in scalar_events(run, [TAG])[TAG]]
    _write(str(run / "tb"), "events.out.tfevents.0000000000.inherited.0.0.tmp", 10.0, [(50, 7.0), (60, 7.0)])
    assert [(e.step, e.value) for e in scalar_events(run, [TAG])[TAG]] == before
    assert len(scalar_events(run, [TAG], supersede=False)[TAG]) == 9


def test_the_segments_reader_skips_a_tmp_write_in_progress(tmp_path):
    """``main.x35.tbrows`` lists ``*tfevents*`` itself: a non-inherited ``*.tmp`` would be one more segment (its rows
    counted twice), and one the rename took away must not raise. A finished run holds neither."""
    from agents.training.tb_inherit_test import plant_writes_in_progress

    run = _run(tmp_path)
    before = [(s.path, s.rows) for s in load_segments(str(run), [TAG], after_step=None)]
    plant_writes_in_progress(str(run / "tb"), [(150, TAG, 2.0), (220, TAG, 2.0)],
                             name="events.out.tfevents.1700000900.host.2.0.tmp")
    assert [(s.path, s.rows) for s in load_segments(str(run), [TAG], after_step=None)] == before
    assert len(before) == 2
