"""GROW-1's sizing cells run under the frozen GPU suite's own wall bound for their phase, never a flat one.

`designs/research_state/measurements/grow1_2026-12-24/gpu_cells.sh` bounded every cell at a flat 1,500 s. That
killed collect256 twice (2026-12-25 and 2026-12-28, mem_cap exit 89) while T2 was still compiling: the online
teacher's own slot group doubles T2's cold compiles (3 buckets x 2 architectures, about 3.5 min each), and the stack
dumps of 2026-12-28 show T2 alone took about 24.5 of the 25 minutes. The suite gives its collect phase 45 minutes.

Unmarked, CPU only, under a second. Skips when `designs/` is absent.
"""
from __future__ import annotations

import importlib.util
import re

import pytest

from agents.training import gpu_bench_suite as GS
from utils.paths import repo_path

CELLS = repo_path("designs", "research_state", "measurements", "grow1_2026-12-24")

pytestmark = pytest.mark.skipif(not (CELLS / "gpu_cells.py").exists(), reason="designs/ is absent")


def _cells():
    spec = importlib.util.spec_from_file_location("grow1_gpu_cells", CELLS / "gpu_cells.py")
    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)
    return mod


@pytest.mark.parametrize("phase", ["update", "collect"])
def test_bound_is_the_suites_phase_bound(phase):
    assert _cells().bound_s(phase) == round(60 * GS.phase_timeout_min(phase))


def test_collect_bound_outlasts_the_measured_cold_t2():
    # 1,500 s is where both kills happened, with T2 still compiling its last graph
    assert _cells().bound_s("collect") > 1500


def test_unknown_phase_refused():
    with pytest.raises(ValueError):
        _cells().bound_s("headroom")


def test_cli_prints_the_bound(capsys):
    assert _cells().main(["bound", "collect"]) == 0
    assert capsys.readouterr().out.strip() == str(round(60 * GS.phase_timeout_min("collect")))


def test_card_run_passes_the_computed_bound():
    sh = (CELLS / "gpu_cells.sh").read_text()
    card = sh.split("else", 1)[1].split("fi", 1)[0]          # the card branch of the QUICK switch
    assert 'gpu_cells.py" bound "$1"' in card
    assert '--max-run-s "$BOUND"' in card
    assert not re.search(r"--max-run-s [0-9]", card), "a literal wall bound on the card"
