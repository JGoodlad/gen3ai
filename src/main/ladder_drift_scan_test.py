"""The drift scan's REGULAR check (`--regular`): what it runs, what it writes, and what it may do to the ladder's gate.

Offline here (a named checkout, a replay from the testdata): the generated-game check plays the pinned simulator, the
replay check reads a real public replay; the source checks have their own tests (``main/live/effect_scan_test.py``,
``main/live/source_census_test.py``, ``main/format_drift_test.py``).
"""
import json
import os
import shutil
import subprocess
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


def _regular(cache, report, *extra):
    return D.main(["--regular", "--offline", "--showdown", str(PINNED), "--no-effects", "--no-format-spec", "--no-census",
                   "--sim-games", "3", "--n", "1", "--cache", str(cache), "--report", str(report), *extra])


def test_the_regular_check_writes_its_report_and_never_grants_a_green(box, capsys):
    cache, drift, report = box
    assert _regular(cache, report) == 0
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
    assert _regular(cache, report) == 1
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
        _regular(cache, report)
    rec = json.loads(report.read_text())
    assert rec["verdict"] == "the scan did not finish" and rec["exit"] == 3


def test_the_sparse_clone_holds_what_the_checks_read():
    # `lib` for the generated-game build, `server` for the battle room's own lines (the source census)
    assert set(D.SPARSE_DIRS) == {"sim", "data", "config", "lib", "server"}


# -- the wrapper script: a bounded wait for a heavy slot, and the daily timer's units ---------------------------------

SCRIPT = repo_path("scripts", "ops", "ladder_drift_regular.sh")


def test_a_run_that_gave_up_says_so_in_its_report(box):
    _cache, drift, report = box
    assert D.main(["--regular", "--gave-up", "no heavy slot came free", "--report", str(report)]) == D.GAVE_UP == 87
    rec = json.loads(report.read_text())
    assert rec["verdict"] == "DID NOT RUN" and "no heavy slot came free" in rec["text"] and rec["checks"] == {}
    assert "DID NOT RUN" in report.with_suffix(".txt").read_text().splitlines()[0]
    assert not drift.exists()


def test_the_wrapper_gives_up_after_its_tries_instead_of_queueing(box, tmp_path):
    """`mem_cap.sh --no-wait` answers 87 when no heavy slot is free. The wrapper asks a bounded number of times,
    then writes the report and exits 87; it never waits in the queue."""
    cache, _drift, report = box
    busy = tmp_path / "busy_mem_cap.sh"
    calls = tmp_path / "calls"
    busy.write_text(f"#!/usr/bin/env bash\necho \"$@\" >> {calls}\nexit 87\n")
    busy.chmod(0o755)
    env = {**os.environ, "GEN3AI_DRIFT_MEM_CAP": str(busy), "GEN3AI_DRIFT_SLOT_TRIES": "3", "GEN3AI_DRIFT_SLOT_PAUSE_S": "0",
           "GEN3AI_DRIFT_CACHE": str(cache)}
    r = subprocess.run([str(SCRIPT), "run", "--report", str(report)], capture_output=True, text=True, timeout=120, env=env)
    assert r.returncode == 87, r.stderr[-800:]
    asked = calls.read_text().splitlines()
    assert len(asked) == 3 and all("--no-wait" in a and "--max-s 600" in a and "nice -n 19" in a for a in asked)
    rec = json.loads(report.read_text())
    assert rec["verdict"] == "DID NOT RUN" and "no heavy slot came free in 3 tries" in rec["text"]


def test_the_wrapper_passes_a_finished_scans_exit_through(box, tmp_path):
    cache, _drift, report = box
    done = tmp_path / "done_mem_cap.sh"
    done.write_text("#!/usr/bin/env bash\nexit 1\n")
    done.chmod(0o755)
    env = {**os.environ, "GEN3AI_DRIFT_MEM_CAP": str(done), "GEN3AI_DRIFT_SLOT_PAUSE_S": "0", "GEN3AI_DRIFT_CACHE": str(cache)}
    r = subprocess.run([str(SCRIPT), "run", "--report", str(report)], capture_output=True, text=True, timeout=120, env=env)
    assert r.returncode == 1 and not report.exists(), "a drift exit is the scan's own; the wrapper writes nothing over it"


def test_the_timer_units_are_daily_low_priority_and_quiet():
    r = subprocess.run([str(SCRIPT), "timer-print"], capture_output=True, text=True, timeout=60)
    assert r.returncode == 0, r.stderr
    service, timer = r.stdout.split("\n\n# ", 1)
    assert "OnCalendar=*-*-* 06:20" in timer and "Persistent=true" in timer and "WantedBy=timers.target" in timer
    assert "Type=oneshot" in service and "Nice=19" in service and "IOSchedulingClass=idle" in service
    assert "StandardOutput=null" in service and "StandardError=null" in service
    exec_line = next(ln for ln in service.splitlines() if ln.startswith("ExecStart="))
    assert exec_line.endswith("/scripts/ops/ladder_drift_regular.sh run")


def test_the_shallow_clone_follows_a_master_that_moved(tmp_path, monkeypatch):
    """A depth-1 `git pull` refuses here ("divergent branches"); a file the check built inside the clone survives."""
    up, clone = tmp_path / "upstream", tmp_path / "clone"

    def commit(text: str) -> str:
        (up / "sim").mkdir(parents=True, exist_ok=True)
        (up / "sim" / "battle.ts").write_text(text)
        git = ["git", "-C", str(up), "-c", "user.name=t", "-c", "user.email=t@example.invalid"]
        subprocess.run([*git, "add", "-A"], check=True)
        subprocess.run([*git, "commit", "-q", "-m", text], check=True)
        return subprocess.run([*git, "rev-parse", "HEAD"], check=True, capture_output=True, text=True).stdout.strip()

    subprocess.run(["git", "init", "-q", str(up)], check=True)
    monkeypatch.setattr(D, "SHOWDOWN_GIT", up.as_uri())
    monkeypatch.setenv("GIT_CONFIG_GLOBAL", os.devnull)             # git's own defaults, not this machine's
    first = commit("one")
    assert D.fetch_showdown_master(str(clone)) == first
    (clone / "built.js").write_text("kept")
    commit("two")
    third = commit("three")
    assert D.fetch_showdown_master(str(clone)) == third
    assert (clone / "sim" / "battle.ts").read_text() == "three" and (clone / "built.js").exists()
