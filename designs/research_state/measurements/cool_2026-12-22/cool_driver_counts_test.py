"""Pins ``launch_driver.sh``'s §5.3 line counts as Amendment 2 rules them, on fork 1's REAL lines.

The fixtures are the counted lines of ``rb_cool_s7381``'s first start, copied from its launcher log
(``counts_fixture_s7381_launcher.log``) and from its ``launcher_child.full.log`` (``counts_fixture_s7381_child.log``):
the start, magnet, evaluation-regime and relayed cosine lines, and the child's own ``[TwoPhaseLR]`` lines. No
evaluation or win line is in either. The driver is SOURCED (its ``main`` runs only when executed) with the rehearsal
variables pointing at a scratch directory, and ``count_problems 1`` is called as ``guards`` calls it.

    PYTHONPATH=<worktree>/src python -m pytest designs/research_state/measurements/cool_2026-12-22/cool_driver_counts_test.py -q
"""
from __future__ import annotations

import shutil
import subprocess
from pathlib import Path

import pytest

HERE = Path(__file__).resolve().parent
LAUNCHER_FIX = HERE / "counts_fixture_s7381_launcher.log"
CHILD_FIX = HERE / "counts_fixture_s7381_child.log"

pytestmark = pytest.mark.skipif(shutil.which("bash") is None, reason="needs bash")


def _setup(tmp_path: Path, child: "str | None" = None, launcher_extra: str = "") -> tuple[Path, Path]:
    w, models = tmp_path / "w", tmp_path / "models"
    run = models / "rb_cool_s7381"
    run.mkdir(parents=True)
    w.mkdir()
    (w / "launch_s7381.launcher.log").write_text(LAUNCHER_FIX.read_text() + launcher_extra)
    if child is not None:
        (run / "launcher_child.full.log").write_text(child)
    return w, run


def _problems(tmp_path: Path, w: Path) -> list[str]:
    env = {"PATH": "/usr/bin:/bin", "COOL_W": str(w), "COOL_MODELS": str(tmp_path / "models"),
           "COOL_THIN_LOG": str(tmp_path / "thin"), "COOL_CTL": str(tmp_path / "ctl")}
    out = subprocess.run(["bash", "-c", f'source "{HERE / "launch_driver.sh"}"; count_problems 1'],
                         env=env, capture_output=True, text=True, timeout=60, check=True)
    return [line for line in out.stdout.splitlines() if line.strip()]


def test_fork_1s_real_lines_read_as_registered(tmp_path):
    w, _ = _setup(tmp_path, CHILD_FIX.read_text())
    assert _problems(tmp_path, w) == []


def test_the_real_launcher_log_alone_holds_none_of_the_childs_lines():
    """What the false FAIL of 2026-12-24 read: the launcher log relays no '[TwoPhaseLR] …' or no-handoff line."""
    text = LAUNCHER_FIX.read_text()
    assert text.count("Child PID") == 1
    assert "[TwoPhaseLR] Phase 2 (cosine)" not in text and "No persisted handoff_lr on resume" not in text
    child = CHILD_FIX.read_text()
    assert child.count("[TwoPhaseLR] Phase 2 (cosine)") == 1 and child.count("No persisted handoff_lr on resume") == 1
    assert "[AdaptiveLR]" not in text + child


def test_a_second_no_handoff_line_in_the_child_log_holds(tmp_path):
    w, _ = _setup(tmp_path, CHILD_FIX.read_text()
                  + "[TwoPhaseLR] No persisted handoff_lr on resume; using optimizer LR 3.51e-05 as cosine start.\n")
    probs = _problems(tmp_path, w)
    assert len(probs) == 1 and "2 'No persisted handoff_lr on resume' line(s) in the child log" in probs[0]


def test_a_controller_line_in_the_child_log_holds(tmp_path):
    w, _ = _setup(tmp_path, CHILD_FIX.read_text() + "[AdaptiveLR] KL 0.031 > 0.02: LR 6.98e-05 -> 5.81e-05\n")
    probs = _problems(tmp_path, w)
    assert len(probs) == 1 and "1 '[AdaptiveLR]' line(s) in the child log" in probs[0]


def test_a_controller_line_in_the_launcher_log_holds(tmp_path):
    w, _ = _setup(tmp_path, CHILD_FIX.read_text(), launcher_extra="[AdaptiveLR] relayed\n")
    probs = _problems(tmp_path, w)
    assert len(probs) == 1 and "1 '[AdaptiveLR]' line(s) in the launcher log" in probs[0]


@pytest.mark.parametrize("child", [None, ""])
def test_a_missing_or_empty_child_log_holds_never_a_passing_zero(tmp_path, child):
    w, _ = _setup(tmp_path, child)
    probs = _problems(tmp_path, w)
    assert any("is missing or empty" in p for p in probs)


def test_rotated_generations_are_read_oldest_first_and_a_seventh_holds(tmp_path):
    lines = CHILD_FIX.read_text().splitlines(keepends=True)
    w, run = _setup(tmp_path, "".join(lines[2:]))                  # the live file: the Phase 2 line
    (run / "launcher_child.full.log.1").write_text("".join(lines[:2]))  # an older generation: the no-handoff line
    assert _problems(tmp_path, w) == []
    (run / "launcher_child.full.log.7").write_text("")
    probs = _problems(tmp_path, w)
    assert len(probs) == 1 and "rotated to its last generation" in probs[0]


def test_a_second_start_needs_a_second_cosine_line_and_no_second_no_handoff_line(tmp_path):
    second = "[19:59:59] ✅ Child PID 999999 started\n" + LAUNCHER_FIX.read_text().split("\n", 1)[1]
    w, _ = _setup(tmp_path, CHILD_FIX.read_text(), launcher_extra=second)
    probs = _problems(tmp_path, w)
    assert len(probs) == 1 and "1 '[TwoPhaseLR] Phase 2 (cosine)' line(s) in the child log for 2 start(s)" in probs[0]
    run = tmp_path / "models" / "rb_cool_s7381"
    phase2 = [line for line in CHILD_FIX.read_text().splitlines(keepends=True) if "Phase 2 (cosine)" in line
              and line.startswith("[TwoPhaseLR]")]
    with open(run / "launcher_child.full.log", "a") as f:
        f.writelines(phase2)
    assert _problems(tmp_path, w) == []
