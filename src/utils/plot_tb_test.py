"""``utils.plot_tb.generate_plots`` reads a TensorBoard directory whole: never a ``*.tmp`` write in progress."""
from __future__ import annotations

import os

from utils.plot_tb import generate_plots


def test_generate_plots_never_reads_a_tmp_write_in_progress(tmp_path):
    """TensorBoard's own directory walk takes a ``*.tmp`` (``tb_inherit``'s write in progress) as data and stalls on
    one the rename took away: a group only the ``.tmp`` holds would be drawn. A finished run holds neither."""
    from agents.training.tb_inherit_test import _write_events, plant_writes_in_progress

    tb_dir = str(tmp_path / "tb")
    _write_events(tb_dir, [(s, "train/loss", float(s)) for s in (100, 200, 300)])
    before = sorted(os.path.basename(p) for p in generate_plots(tb_dir, str(tmp_path / "a")))
    assert before
    plant_writes_in_progress(tb_dir, [(10, "train/loss", 9.0), (10, "zz/only_in_the_tmp", 9.0)])
    assert sorted(os.path.basename(p) for p in generate_plots(tb_dir, str(tmp_path / "b"))) == before
