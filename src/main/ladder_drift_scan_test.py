"""The drift scan's REGULAR check (`--weekly`): what it runs, what it writes, and what it may do to the ladder's gate.

Offline here (a named checkout, a replay from the testdata): the generated-game check plays the pinned simulator, the
replay check reads a real public replay; the source checks have their own tests (``main/live/effect_scan_test.py``,
``main/live/source_census_test.py``, ``main/format_drift_test.py``).
"""
import json
import shutil
from pathlib import Path

import pytest

from main import ladder_drift_scan as D
from main import ladder_guard as G
from utils.paths import repo_path

pytestmark = [pytest.mark.integration, pytest.mark.sim]

PINNED = repo_path("deps", "pokemon-showdown")
REJOIN = Path(__file__).parent / "live" / "testdata" / "player_rejoin.log"


@pytest.fixture
def box(tmp_path, monkeypatch):
    """A cache holding one real replay, and a sealed drift record."""
    cache = tmp_path / "cache"
    cache.mkdir()
    shutil.copy(REJOIN, cache / "one.log")
    drift = tmp_path / "ladder_drift_green.json"
    monkeypatch.setenv(G.DRIFT_ENV, str(drift))
    return cache, drift, tmp_path / "report.json"


def _weekly(cache, report, *extra):
    return D.main(["--weekly", "--offline", "--showdown", str(PINNED), "--no-effects", "--no-format-spec", "--no-census",
                   "--sim-games", "3", "--n", "1", "--cache", str(cache), "--report", str(report), *extra])


def test_the_regular_check_writes_its_report_and_never_grants_a_green(box, capsys):
    cache, drift, report = box
    assert _weekly(cache, report) == 0
    rec = json.loads(report.read_text())
    assert rec["schema"] == "gen3_ladder_drift_report_v1" and rec["verdict"] == "clean" and rec["exit"] == 0
    assert rec["checks"] == {"encoder_source": None, "format_spec": None, "source_census": None,
                             "generated_games": 0, "read_and_encoder_replayed": 0}
    assert "every game read from both seats" in rec["text"] and "read clean (both seats): 1/1" in rec["text"]
    text = report.with_suffix(".txt").read_text()
    assert text.startswith(rec["time"]) and "clean" in text.splitlines()[0]
    assert not drift.exists(), "the regular check must never grant the ladder's green"
    assert "ladder gate record NOT written" in capsys.readouterr().out


def test_the_regular_check_reports_a_drift_and_revokes_the_green(box):
    cache, drift, report = box
    G.record_drift_result(0, battle_format="gen3ou", n_replays=200, full=True, showdown_commit="a" * 40, checks=[])
    assert json.loads(drift.read_text())["status"] == "green"
    planted = (cache / "one.log").read_text().replace("|turn|2\n", "|turn|2\n|zzzanewkeyword|p1a: X\n", 1)
    assert "zzzanewkeyword" in planted
    (cache / "one.log").write_text(planted)
    assert _weekly(cache, report) == 1
    rec = json.loads(report.read_text())
    assert rec["verdict"] == "DRIFT" and rec["checks"]["read_and_encoder_replayed"] == 1 and rec["checks"]["generated_games"] == 0
    assert "zzzanewkeyword" in rec["text"]
    assert json.loads(drift.read_text())["status"] == "drift"


def test_a_scan_that_dies_still_leaves_a_report(box, monkeypatch):
    cache, _drift, report = box

    def boom(*_a, **_k):
        raise RuntimeError("the simulator would not start")
    monkeypatch.setattr(D, "sim_check", boom)
    with pytest.raises(RuntimeError):
        _weekly(cache, report)
    rec = json.loads(report.read_text())
    assert rec["verdict"] == "the scan did not finish" and rec["exit"] == 3


def test_the_sparse_clone_holds_what_the_checks_read():
    # `lib` for the generated-game build, `server` for the battle room's own lines (the source census)
    assert set(D.SPARSE_DIRS) == {"sim", "data", "config", "lib", "server"}
