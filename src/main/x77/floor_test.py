"""X77's entropy floor (``main.x77.floor``, X72's reader under X77's spec): the marks from X77's targets for rounds
1..8, the frozen ``x77_rule.py floor`` on the reader's numbers, and the two run-dir shapes X77's chain polls. ROUND 1
is a FORK of an X76 run, replayed stage by stage in the launcher's REAL write order (X73's class test, with the real
``tb_inherit`` bytes and every ``.tmp`` raced away between listing and open): NOT-READY at every stage and every
mark, never a refusal. ROUNDS 2..8 RESTART the same dir (the record, the inherited prefix and the earlier rounds'
rows already there, a new events file for the restart). Synthetic run dirs only."""
from __future__ import annotations

import json
import runpy
import shutil
import statistics
import subprocess
import sys
from pathlib import Path

import numpy as np
import pytest

from main.x72 import floor as FL
from main.x72 import finals as F
from main.x74 import spec as S74
from main.x76 import spec as S76
from main.x77 import floor as CLI
from main.x77 import spec as S
from main.x77.finals_test import DIR, X76_R8_STEP, make_x77_run
from main.x72.floor_test import write_tb

RULE = DIR / "x77_rule.py"
GAP = 65_536                    # steps between two update rows (an effective batch)
R1_OWN = "events.out.tfevents.1800000000.host.1.0"
R2_OWN = "events.out.tfevents.1810000000.host.1.0"
FORK = X76_R8_STEP[7381]        # the parent final's step: where lineage 1's own points begin


def sp():
    return S.x77_spec()


def f32(x: float) -> float:
    return float(np.float32(x))


def rows_from(first: int, n: int, ent, *, wall: float = 1.8e9):
    return [(first + i * GAP, wall + i, ent(i) if callable(ent) else ent) for i in range(n)]


def parent_dir(models: Path) -> Path:
    """X76's lineage-1 run dir as its round 8 left it: a tb/ whose rows end at the final's step (entropy 0.01: far
    under the floor, so a reader that let one in would fire)."""
    d = models / "rb_x76_swapdose_s7381"
    write_tb(d, [(FORK - (60 - i) * GAP, 1.0e9 + i, 0.01) for i in range(61)], "events.out.tfevents.1700000000.h.1.0")
    return d


def launch_stages(models: Path, scratch: Path):
    """X77 lineage 1's run dir at each point of the launcher's REAL write order for round 1's FORK (yields a stage
    name after each write; X73's ``_launch_stages``, with X77's record and an X76 parent)."""
    from agents.training import tb_inherit as TI

    par = parent_dir(models)
    d = models / "rb_x77_swapdose_s7391"
    for sub in ("compile_cache", "snapshots"):
        (d / sub).mkdir(parents=True, exist_ok=True)
    (d / "launcher_child.full.log").write_text("starting ...\n")
    yield "launcher: dir, logs, compile cache, pool"
    (d / "cuda_ledger.json").write_text("{}")
    (d / "update_fit.json").write_text("{}")
    yield "trainer startup: cuda ledger, update fit"
    done = make_x77_run(scratch, 7391, 1, step=FORK)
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
                rec = FL.read(1, mark, models_dir=models, seeds=[7391], spec=sp())
            finally:
                for src, dst in moved:
                    dst.replace(src)
                moved.clear()
            assert (rec["outcome"], FL.exit_code(rec)) == ("NOT-READY", FL.EXIT_NOT_READY), (stage, mark, rec)
    assert len(seen) == 12 and "before its rename" in seen[5]
    assert opened and not [p for p in opened if p.endswith(".tmp")]


def round_one(models: Path, ent=0.45, *, n_end_rows: int = 2) -> Path:
    """Lineage 1 after round 1's launch has exited: the fork's record, the inherited prefix, its own rows from the
    fork step past 480,000,170, the last step holding the final update's two rows."""
    d = make_x77_run(models, 7391, 1)
    parent_dir(models)
    from agents.training import tb_inherit as TI

    TI.inherit_tb(str(d), parent_run_dir=str(models / "rb_x76_swapdose_s7381"), fork_step=FORK)
    n = (S.ROUND0_TARGET + 20_000_000 - FORK) // GAP + 1        # the first row at or past the target is the last
    own = rows_from(FORK + GAP, n, ent)
    last = own[-1]
    own += [(last[0], last[1] + 0.5, last[2])] * (n_end_rows - 1)
    write_tb(d, own, R1_OWN)
    return d


def test_round_one_marks_read_the_forks_own_points_from_x77s_targets(tmp_path):
    models = tmp_path / "models"
    round_one(models, ent=lambda i: 0.60 - 0.0005 * i)
    rec = FL.read(1, "5M", models_dir=models, seeds=[7391], spec=sp())
    got = rec["lineages"][0]
    assert (rec["outcome"], got["status"], got["mark_step"]) == ("NOT-FIRED", "READ", 625_000_170)
    first = (625_000_170 - FORK) // GAP - 1                     # the index of the last own row at or before +5M
    want = statistics.mean(f32(0.60 - 0.0005 * i) for i in range(first - 19, first + 1))
    assert got["stat_nats"] == pytest.approx(want, abs=1e-12) and got["min_nats"] > 0.5   # no parent row
    end = FL.read(1, "end", models_dir=models, seeds=[7391], spec=sp())["lineages"][0]
    assert end["status"] == "READ" and 640_000_170 <= end["mark_step"] < 640_000_170 + GAP
    assert end["rows_at_mark_step"] == 2
    assert rec["registration"] == S.PREREG and rec["rule_command"].startswith(f"python {S.RULE_FILE} floor ")


def test_round_two_restarts_the_same_dir_and_its_marks_wait_for_the_restarts_rows(tmp_path):
    models = tmp_path / "models"
    d = round_one(models)
    r1_end = FL.read(1, "end", models_dir=models, seeds=[7391], spec=sp())["lineages"][0]
    # the restart: the record rewritten at its first save (the lineage block unchanged), a new events file
    make_x77_run(models, 7391, 2)
    assert json.loads((d / "metadata.json").read_text())["lineage"]["fork_step"] == FORK
    write_tb(d, [], R2_OWN)
    for mark in FL.MARKS:                                        # nothing of round 2 yet: NOT-READY, never refused
        rec = FL.read(2, mark, models_dir=models, seeds=[7391], spec=sp())
        assert (rec["outcome"], FL.exit_code(rec)) == ("NOT-READY", FL.EXIT_NOT_READY), (mark, rec)
    resume = r1_end["mark_step"]
    n = (S.ROUND0_TARGET + 40_000_000 - resume) // GAP + 1
    r2 = rows_from(resume + GAP, n, lambda i: 0.40 - 0.0001 * i, wall=1.81e9)
    write_tb(d, r2[:80], R2_OWN)                                  # past +5M (645,000,170), short of +10M
    assert FL.read(2, "5M", models_dir=models, seeds=[7391], spec=sp())["lineages"][0]["mark_step"] == 645_000_170
    assert FL.read(2, "10M", models_dir=models, seeds=[7391], spec=sp())["outcome"] == "NOT-READY"
    got = FL.read(2, "5M", models_dir=models, seeds=[7391], spec=sp())["lineages"][0]
    assert got["max_nats"] <= f32(0.40) + 1e-9                    # round 2's rows only: round 1's were 0.45
    write_tb(d, r2 + [(r2[-1][0], r2[-1][1] + 0.5, r2[-1][2])], R2_OWN)
    end = FL.read(2, "end", models_dir=models, seeds=[7391], spec=sp())["lineages"][0]
    assert end["status"] == "READ" and 660_000_170 <= end["mark_step"] < 660_000_170 + GAP
    # round 1's end is a function of its mark, not of when it is read
    again = FL.read(1, "end", models_dir=models, seeds=[7391], spec=sp())["lineages"][0]
    keys = ("status", "mark_step", "stat_nats", "first_step", "last_step", "rows_at_mark_step", "min_nats", "max_nats")
    assert {k: again[k] for k in keys} == {k: r1_end[k] for k in keys}


def test_the_frozen_x77_rule_gets_the_same_numbers_and_agrees(tmp_path):
    models = tmp_path / "models"
    round_one(models, ent=0.2418)                                 # under the floor by more than 1e-9
    rec = FL.read(1, "15M", models_dir=models, seeds=[7391], spec=sp())
    assert (rec["outcome"], rec["below_floor"], FL.exit_code(rec)) == ("FIRED", [7391], FL.EXIT_FIRED)
    argv = rec["rule_command"].split()
    assert argv[:3] == ["python", S.RULE_FILE, "floor"]
    out = subprocess.run([sys.executable, str(RULE), *argv[2:]], capture_output=True, text=True, check=True)
    frozen = json.loads(out.stdout)
    assert frozen["fired"] is True and frozen["stats_nats"] == [rec["lineages"][0]["stat_nats"]]
    assert frozen["floor_nats"] == rec["floor_nats"] == FL.floor_nats() == 0.24188438802957535
    assert runpy.run_path(str(RULE))["floor_nats"]() == rec["floor_nats"]


def test_the_x77_cli_reads_x77s_runs_and_refuses_x76s_x74s_and_x72s_seeds(tmp_path, capsys):
    models = tmp_path / "models"
    round_one(models)
    out = tmp_path / "floor.json"
    args = ["read", "--round", "1", "--mark", "end", "--models-dir", str(models)]
    assert CLI.main([*args, "--seed", "7391", "--out", str(out)]) == 0
    rec = json.loads(out.read_text())
    assert rec["lineages"][0]["run"] == "rb_x77_swapdose_s7391" and rec["read"] == [7391]
    capsys.readouterr()
    assert CLI.main(args) == FL.EXIT_NOT_READY                    # 7392 and 7393 have no run dir yet
    for theirs in ("7341", "7371", "7381"):
        assert CLI.main([*args, "--seed", theirs]) == FL.EXIT_REFUSED
        assert "not X77 lineages" in capsys.readouterr().err
    shutil.rmtree(models / "rb_x77_swapdose_s7391" / "tb")
    assert CLI.main([*args, "--seed", "7391"]) == FL.EXIT_NOT_READY


# ------------------------------------------------------------------------------------- rounds 1..8, and no round 9
def test_the_marks_of_every_round_are_x77s_targets_and_round_nine_has_none():
    x = sp()
    assert [FL.mark_step(1, m, spec=x) for m in FL.MARKS] == [625_000_170, 630_000_170, 635_000_170, None]
    assert [FL.mark_step(k, "5M", spec=x) for k in range(1, 9)] == [625_000_170 + 20_000_000 * i for i in range(8)]
    assert [FL.mark_step(8, m, spec=x) for m in FL.MARKS] == [765_000_170, 770_000_170, 775_000_170, None]
    assert FL.mark_step(8, "15M", spec=x) == 775_000_170 < F.target(8, spec=x) == 780_000_170
    for bad in (0, 9):
        with pytest.raises(F.FinalsError, match=rf"round {bad} is not one of 1\.\.8"):
            FL.mark_step(bad, "5M", spec=x)
    # X76's marks still run from 460M to 620M over eight rounds, X74's and X72's still end at round 4
    x76 = S76.x76_spec()
    assert [FL.mark_step(1, m, spec=x76) for m in FL.MARKS] == [465_000_170, 470_000_170, 475_000_170, None]
    assert FL.mark_step(8, "15M", spec=x76) == 615_000_170
    with pytest.raises(F.FinalsError, match=r"round 9 is not one of 1\.\.8"):
        FL.mark_step(9, "5M", spec=x76)
    assert FL.mark_step(4, "15M", spec=S74.x74_spec()) == 455_000_170 and FL.mark_step(4, "15M") == 375_000_170
    for other in (S74.x74_spec(), None):
        with pytest.raises(F.FinalsError, match=r"round 5 is not one of 1\.\.4"):
            FL.mark_step(5, "5M", spec=other)


def round_eight(models: Path, ent=0.33) -> Path:
    """Lineage 1 after round 8's launch has exited: the restart's record, the inherited prefix, round 7's last rows
    (0.45) and round 8's own from 760,014,170 past 780,000,170, the last step holding the final update's two rows."""
    d = make_x77_run(models, 7391, 8)
    parent_dir(models)
    from agents.training import tb_inherit as TI

    TI.inherit_tb(str(d), parent_run_dir=str(models / "rb_x76_swapdose_s7381"), fork_step=FORK)
    resume = 760_014_170
    write_tb(d, rows_from(resume - 30 * GAP, 31, 0.45), R1_OWN)
    n = (S.ROUND0_TARGET + 8 * 20_000_000 - resume) // GAP + 1
    own = rows_from(resume + GAP, n, ent, wall=1.81e9)
    write_tb(d, own + [(own[-1][0], own[-1][1] + 0.5, own[-1][2])], R2_OWN)
    return d


def test_round_eights_marks_are_read_from_760m_to_780m_and_the_cli_refuses_round_nine(tmp_path, capsys):
    models = tmp_path / "models"
    round_eight(models)
    steps = {}
    for mark in FL.MARKS:
        rec = FL.read(8, mark, models_dir=models, seeds=[7391], spec=sp())
        got = rec["lineages"][0]
        assert (rec["outcome"], got["status"], rec["round"]) == ("NOT-FIRED", "READ", 8), (mark, rec)
        assert got["stat_nats"] == pytest.approx(f32(0.33), abs=1e-12)        # round 8's rows only: round 7's were 0.45
        steps[mark] = got["mark_step"]
    assert [steps[m] for m in ("5M", "10M", "15M")] == [765_000_170, 770_000_170, 775_000_170]
    assert 780_000_170 <= steps["end"] < 780_000_170 + GAP
    args = ["--mark", "5M", "--models-dir", str(models), "--seed", "7391"]
    assert CLI.main(["read", "--round", "8", *args]) == 0
    capsys.readouterr()
    assert CLI.main(["read", "--round", "9", *args]) == FL.EXIT_REFUSED
    assert "REFUSED: round 9 is not one of 1..8" in capsys.readouterr().err
    from main.x74 import floor as CLI74
    from main.x76 import floor as CLI76

    assert CLI76.main(["read", "--round", "9", "--mark", "5M", "--models-dir", str(models)]) == FL.EXIT_REFUSED
    assert "REFUSED: round 9 is not one of 1..8" in capsys.readouterr().err
    assert CLI74.main(["read", "--round", "5", "--mark", "5M", "--models-dir", str(models)]) == FL.EXIT_REFUSED
    assert "REFUSED: round 5 is not one of 1..4" in capsys.readouterr().err


def test_round_eights_end_fires_under_the_floor_and_the_frozen_rule_stops_the_arm_at_round_seven(tmp_path):
    """The floor at the LAST mark of the LAST round: the reader fires, the frozen ``floor`` agrees on the same
    numbers, and the frozen ``floor-stop 8`` names the round before as the one read (PREREG §7)."""
    models = tmp_path / "models"
    round_eight(models, ent=0.2418)
    rec = FL.read(8, "end", models_dir=models, seeds=[7391], spec=sp())
    assert (rec["outcome"], rec["below_floor"], FL.exit_code(rec)) == ("FIRED", [7391], FL.EXIT_FIRED)
    argv = rec["rule_command"].split()
    frozen = json.loads(subprocess.run([sys.executable, str(RULE), *argv[2:]], capture_output=True, text=True,
                                       check=True).stdout)
    assert frozen["fired"] is True and frozen["floor_nats"] == rec["floor_nats"] == 0.24188438802957535
    stop = json.loads(subprocess.run([sys.executable, str(RULE), "floor-stop", "8"], capture_output=True, text=True,
                                     check=True).stdout)
    assert (stop["next"]["action"], stop["next"]["arm_label"], stop["next"]["read_round"]) == ("STOP", "ENT-FLOOR", 7)
