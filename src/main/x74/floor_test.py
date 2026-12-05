"""X74's entropy floor (``main.x74.floor``, X72's reader under X74's spec): the marks from X74's targets, the frozen
``x74_rule.py floor`` on the reader's numbers, and the two run-dir shapes X74's chain polls. ROUND 1 is a FORK of an
X72 run, replayed stage by stage in the launcher's REAL write order (X73's class test, with the real ``tb_inherit``
bytes and every ``.tmp`` raced away between listing and open): NOT-READY at every stage and every mark, never a
refusal. ROUNDS 2..4 RESTART the same dir (the record, the inherited prefix and round 1's rows already there, a new
events file for the restart). Synthetic run dirs only."""
from __future__ import annotations

import json
import shutil
import statistics
import subprocess
import sys
from pathlib import Path

import numpy as np
import pytest

from main.x72 import floor as FL
from main.x74 import floor as CLI
from main.x74 import spec as S
from main.x74.finals_test import DIR, X72_R4_STEP, make_x74_run
from main.x72.floor_test import write_tb

RULE = DIR / "x74_rule.py"
GAP = 65_536                    # steps between two update rows (an effective batch)
R1_OWN = "events.out.tfevents.1800000000.host.1.0"
R2_OWN = "events.out.tfevents.1810000000.host.1.0"
FORK = X72_R4_STEP[7341]        # the parent final's step: where lineage 1's own points begin


def sp():
    return S.x74_spec()


def f32(x: float) -> float:
    return float(np.float32(x))


def rows_from(first: int, n: int, ent, *, wall: float = 1.8e9):
    return [(first + i * GAP, wall + i, ent(i) if callable(ent) else ent) for i in range(n)]


def parent_dir(models: Path) -> Path:
    """X72's lineage-1 run dir as its round 4 left it: a tb/ whose rows end at the final's step (entropy 0.01: far
    under the floor, so a reader that let one in would fire)."""
    d = models / "rb_x72_swapplat_s7341"
    write_tb(d, [(FORK - (60 - i) * GAP, 1.0e9 + i, 0.01) for i in range(61)], "events.out.tfevents.1700000000.h.1.0")
    return d


def launch_stages(models: Path, scratch: Path):
    """X74 lineage 1's run dir at each point of the launcher's REAL write order for round 1's FORK (yields a stage
    name after each write; X73's ``_launch_stages``, with X74's record and an X72 parent)."""
    from agents.training import tb_inherit as TI

    par = parent_dir(models)
    d = models / "rb_x74_swapdose_s7371"
    for sub in ("compile_cache", "snapshots"):
        (d / sub).mkdir(parents=True, exist_ok=True)
    (d / "launcher_child.full.log").write_text("starting ...\n")
    yield "launcher: dir, logs, compile cache, pool"
    (d / "cuda_ledger.json").write_text("{}")
    (d / "update_fit.json").write_text("{}")
    yield "trainer startup: cuda ledger, update fit"
    done = make_x74_run(scratch, 7371, 1, step=FORK)
    for name in ("model_config.json", "metadata.json"):
        (d / name).write_bytes((done / name).read_bytes())
        yield f"save_model_snapshot: {name}"
    ref = scratch / "inherit_ref"
    ref.mkdir()
    TI.inherit_tb(str(ref), parent_run_dir=str(par), fork_step=FORK)
    inh, prov = ref / "tb" / TI.INHERITED_EVENTS_BASENAME, ref / "tb" / TI.PROVENANCE_BASENAME
    tb = d / "tb"
    tb.mkdir()
    tmp = tb / (TI.INHERITED_EVENTS_BASENAME + TI.WRITE_IN_PROGRESS_SUFFIX)
    whole = inh.read_bytes()
    tmp.write_bytes(whole[: len(whole) // 2])
    yield "inherit_tb: the events .tmp, half written"
    tmp.write_bytes(whole)
    yield "inherit_tb: the events .tmp, whole, before its rename"
    tmp.replace(tb / TI.INHERITED_EVENTS_BASENAME)
    yield "inherit_tb: renamed, no provenance yet"
    ptmp = tb / (TI.PROVENANCE_BASENAME + ".tmp")
    ptmp.write_bytes(prov.read_bytes())
    yield "inherit_tb: the provenance .tmp"
    ptmp.replace(tb / TI.PROVENANCE_BASENAME)
    yield "inherit_tb: the provenance"
    write_tb(d, [], R1_OWN)
    yield "the run's own TensorBoard writer opens its file"
    write_tb(d, rows_from(FORK + GAP, 3, 0.45), R1_OWN)
    yield "the first own rows"
    (d / "checkpoints").mkdir()
    (d / "checkpoints" / f"checkpoint_{FORK + 1_000_000}_steps.zip").write_bytes(b"ckpt")
    yield "the first checkpoint"


def test_every_stage_of_round_ones_fork_is_not_ready_at_every_mark_and_no_tmp_is_opened(tmp_path, monkeypatch):
    from tensorboard.backend.event_processing import event_accumulator as EA

    models = tmp_path / "models"
    aside, reload = tmp_path / "renamed_mid_read", EA.EventAccumulator.Reload
    aside.mkdir()
    moved, opened = [], []

    def raced(self):
        opened.append(str(self.path))
        if str(self.path).endswith(".tmp"):          # the rename lands between the listing and the open
            moved.append((Path(self.path), aside / Path(self.path).name))
            Path(self.path).replace(moved[-1][1])
        return reload(self)
    monkeypatch.setattr(EA.EventAccumulator, "Reload", raced)
    seen = []
    for stage in launch_stages(models, tmp_path / "scratch"):
        seen.append(stage)
        for mark in FL.MARKS:
            try:
                rec = FL.read(1, mark, models_dir=models, seeds=[7371], spec=sp())
            finally:
                for src, dst in moved:
                    dst.replace(src)
                moved.clear()
            assert (rec["outcome"], FL.exit_code(rec)) == ("NOT-READY", FL.EXIT_NOT_READY), (stage, mark, rec)
    assert len(seen) == 12 and "before its rename" in seen[5]
    assert opened and not [p for p in opened if p.endswith(".tmp")]


def round_one(models: Path, ent=0.45, *, n_end_rows: int = 2) -> Path:
    """Lineage 1 after round 1's launch has exited: the fork's record, the inherited prefix, its own rows from the
    fork step past 400,000,170, the last step holding the final update's two rows."""
    d = make_x74_run(models, 7371, 1)
    parent_dir(models)
    from agents.training import tb_inherit as TI

    TI.inherit_tb(str(d), parent_run_dir=str(models / "rb_x72_swapplat_s7341"), fork_step=FORK)
    n = (S.ROUND0_TARGET + 20_000_000 - FORK) // GAP + 1        # the first row at or past the target is the last
    own = rows_from(FORK + GAP, n, ent)
    last = own[-1]
    own += [(last[0], last[1] + 0.5, last[2])] * (n_end_rows - 1)
    write_tb(d, own, R1_OWN)
    return d


def test_round_one_marks_read_the_forks_own_points_from_x74s_targets(tmp_path):
    models = tmp_path / "models"
    round_one(models, ent=lambda i: 0.60 - 0.0005 * i)
    rec = FL.read(1, "5M", models_dir=models, seeds=[7371], spec=sp())
    got = rec["lineages"][0]
    assert (rec["outcome"], got["status"], got["mark_step"]) == ("NOT-FIRED", "READ", 385_000_170)
    first = (385_000_170 - FORK) // GAP - 1                     # the index of the last own row at or before +5M
    want = statistics.mean(f32(0.60 - 0.0005 * i) for i in range(first - 19, first + 1))
    assert got["stat_nats"] == pytest.approx(want, abs=1e-12) and got["min_nats"] > 0.5   # no parent row
    end = FL.read(1, "end", models_dir=models, seeds=[7371], spec=sp())["lineages"][0]
    assert end["status"] == "READ" and 400_000_170 <= end["mark_step"] < 400_000_170 + GAP
    assert end["rows_at_mark_step"] == 2
    assert rec["registration"] == S.PREREG and rec["rule_command"].startswith(f"python {S.RULE_FILE} floor ")


def test_round_two_restarts_the_same_dir_and_its_marks_wait_for_the_restarts_rows(tmp_path):
    models = tmp_path / "models"
    d = round_one(models)
    r1_end = FL.read(1, "end", models_dir=models, seeds=[7371], spec=sp())["lineages"][0]
    # the restart: the record rewritten at its first save (the lineage block unchanged), a new events file
    make_x74_run(models, 7371, 2)
    assert json.loads((d / "metadata.json").read_text())["lineage"]["fork_step"] == FORK
    write_tb(d, [], R2_OWN)
    for mark in FL.MARKS:                                        # nothing of round 2 yet: NOT-READY, never refused
        rec = FL.read(2, mark, models_dir=models, seeds=[7371], spec=sp())
        assert (rec["outcome"], FL.exit_code(rec)) == ("NOT-READY", FL.EXIT_NOT_READY), (mark, rec)
    resume = r1_end["mark_step"]
    n = (S.ROUND0_TARGET + 40_000_000 - resume) // GAP + 1
    r2 = rows_from(resume + GAP, n, lambda i: 0.40 - 0.0001 * i, wall=1.81e9)
    write_tb(d, r2[:80], R2_OWN)                                  # past +5M (405,000,170), short of +10M
    assert FL.read(2, "5M", models_dir=models, seeds=[7371], spec=sp())["lineages"][0]["mark_step"] == 405_000_170
    assert FL.read(2, "10M", models_dir=models, seeds=[7371], spec=sp())["outcome"] == "NOT-READY"
    got = FL.read(2, "5M", models_dir=models, seeds=[7371], spec=sp())["lineages"][0]
    assert got["max_nats"] <= f32(0.40) + 1e-9                    # round 2's rows only: round 1's were 0.45
    write_tb(d, r2 + [(r2[-1][0], r2[-1][1] + 0.5, r2[-1][2])], R2_OWN)
    end = FL.read(2, "end", models_dir=models, seeds=[7371], spec=sp())["lineages"][0]
    assert end["status"] == "READ" and 420_000_170 <= end["mark_step"] < 420_000_170 + GAP
    # round 1's end is a function of its mark, not of when it is read
    again = FL.read(1, "end", models_dir=models, seeds=[7371], spec=sp())["lineages"][0]
    keys = ("status", "mark_step", "stat_nats", "first_step", "last_step", "rows_at_mark_step", "min_nats", "max_nats")
    assert {k: again[k] for k in keys} == {k: r1_end[k] for k in keys}


def test_the_frozen_x74_rule_gets_the_same_numbers_and_agrees(tmp_path):
    models = tmp_path / "models"
    round_one(models, ent=0.2418)                                 # under the floor by more than 1e-9
    rec = FL.read(1, "15M", models_dir=models, seeds=[7371], spec=sp())
    assert (rec["outcome"], rec["below_floor"], FL.exit_code(rec)) == ("FIRED", [7371], FL.EXIT_FIRED)
    argv = rec["rule_command"].split()
    assert argv[:3] == ["python", S.RULE_FILE, "floor"]
    out = subprocess.run([sys.executable, str(RULE), *argv[2:]], capture_output=True, text=True, check=True)
    frozen = json.loads(out.stdout)
    assert frozen["fired"] is True and frozen["stats_nats"] == [rec["lineages"][0]["stat_nats"]]
    assert frozen["floor_nats"] == rec["floor_nats"]


def test_the_x74_cli_reads_x74s_runs_and_refuses_x72s_seeds(tmp_path, capsys):
    models = tmp_path / "models"
    round_one(models)
    out = tmp_path / "floor.json"
    args = ["read", "--round", "1", "--mark", "end", "--models-dir", str(models)]
    assert CLI.main([*args, "--seed", "7371", "--out", str(out)]) == 0
    rec = json.loads(out.read_text())
    assert rec["lineages"][0]["run"] == "rb_x74_swapdose_s7371" and rec["read"] == [7371]
    capsys.readouterr()
    assert CLI.main(args) == FL.EXIT_NOT_READY                    # 7372 and 7373 have no run dir yet
    assert CLI.main([*args, "--seed", "7341"]) == FL.EXIT_REFUSED
    assert "not X74 lineages" in capsys.readouterr().err
    shutil.rmtree(models / "rb_x74_swapdose_s7371" / "tb")
    assert CLI.main([*args, "--seed", "7371"]) == FL.EXIT_NOT_READY
