"""`utils.stop_signals`: a stop-signal handler does not outlive its test, and a fork pool does not depend on one.

THE HANG THIS FILE REPRODUCES (2026-12-25, an hour of gate lock): a fork ``multiprocessing.Pool`` terminated while
a worker is busy never ends when the process carries the trainer's SIGTERM handler, because that handler only
records the request and ``Pool.terminate`` relies on SIGTERM to end a worker that is not yet at the task queue.

Every pool scenario here runs in a FORKED child of the test process (so it inherits the handlers under test) and is
judged by what happened, never by how long it took: the busy job writes a marker file only if it ran to its end,
which it can only do when SIGTERM failed to stop its worker. A scenario that does not return is killed by its
process group at a bound; that bound is the test's own timeout, so a regression FAILS instead of hanging the run.

Tests 1 to 3 are a SEQUENCE in one file (one xdist worker, file order): test 1 leaves the trainer's handlers
installed, as a dozen tests on main do; test 2 passes only if the root conftest's fixture put them back.
"""
from __future__ import annotations

import multiprocessing
import os
import signal
import threading
import time
import warnings
from pathlib import Path
from types import SimpleNamespace
from typing import Any, Dict, Optional, Tuple

import pytest

from utils import stop_signals as SS
from utils.contention import scale_timeout

#: The handlers this module was imported under: what every test here must start with.
_AT_IMPORT: Dict[signal.Signals, Any] = SS.snapshot()
BUSY_S = 1.0


def _busy(marker: str) -> int:
    time.sleep(BUSY_S)
    Path(marker).write_text("the busy job ran to its end\n")       # only if SIGTERM did not stop this worker
    return 0


def _refuse() -> None:
    raise ValueError("refused")


def _scenario(marker: str, initializer: Optional[Any]) -> None:
    """Runs in a forked child: a fork Pool(2), one worker BUSY, the other raises; leaving the ``with`` block calls
    ``pool.terminate()``. Returns only if terminate's join returned."""
    os.setsid()                                   # its own group: the test kills the whole tree at its bound
    with multiprocessing.get_context("fork").Pool(2, initializer=initializer) as pool:
        busy = pool.apply_async(_busy, (marker,))
        deadline = time.monotonic() + 30
        while not any(p.is_alive() for p in pool._pool) and time.monotonic() < deadline:      # type: ignore[attr-defined]
            time.sleep(0.01)
        time.sleep(0.2)                           # the busy job is running in one worker
        try:
            pool.apply_async(_refuse).get(timeout=60)
        except ValueError:
            pass
        assert not busy.ready()


def _run_scenario(tmp_path: Path, initializer: Optional[Any] = None) -> Tuple[Optional[int], bool]:
    """``(exit code or None when it never returned, did the busy job run to its end)``. The scenario is given
    until the busy job could have finished plus a contention-scaled margin, then its process group is killed."""
    marker = tmp_path / "busy_job_finished"
    proc = multiprocessing.get_context("fork").Process(target=_scenario, args=(str(marker), initializer))
    proc.start()
    try:
        # until the scenario returns OR the busy job has finished (it finishes only when SIGTERM did not stop its
        # worker); the bound is a failure bound, never the verdict
        end = time.monotonic() + scale_timeout(BUSY_S + 30)
        while proc.exitcode is None and not marker.exists() and time.monotonic() < end:
            time.sleep(0.02)
        if proc.exitcode is None and marker.exists():
            proc.join(scale_timeout(1.0))         # the job is over: a terminate that could return has returned
        code = proc.exitcode
    finally:
        if proc.is_alive():
            try:
                os.killpg(proc.pid, signal.SIGKILL)
            except ProcessLookupError:
                pass
            proc.join(30)
    return code, marker.exists()


def _record_only(_signum: int, _frame: Any) -> None:
    """What the trainer's stop handlers do: note the request and return (`DeferredAbort.request`)."""


# ------------------------------------------------------------------------------------------ the module's own pieces
def test_restore_puts_back_what_changed_and_names_it():
    before = SS.snapshot()
    signal.signal(signal.SIGUSR1, _record_only)
    signal.signal(signal.SIGTERM, _record_only)
    try:
        changed = SS.restore(before)
    finally:
        for s, h in before.items():
            signal.signal(s, h)
    assert set(changed) == {"SIGTERM", "SIGUSR1"} and changed["SIGTERM"][1] == "_record_only"
    assert SS.snapshot() == before and SS.restore(before) == {}


def test_a_test_that_left_a_handler_is_named_in_a_warning_and_in_the_recorded_list():
    before = SS.snapshot()
    n = len(SS.LEFT)
    signal.signal(signal.SIGHUP, _record_only)
    with pytest.warns(SS.SignalHandlersLeftWarning, match=r"a/b_test\.py::test_x left stop-signal handlers .*SIGHUP"):
        changed = SS.restore_after_test("a/b_test.py::test_x", before)
    assert changed == {"SIGHUP": (SS._name(before[signal.SIGHUP]), "_record_only")}
    assert SS.LEFT[n:] == [("a/b_test.py::test_x", changed)] and SS.snapshot() == before
    del SS.LEFT[n:]
    with warnings.catch_warnings():
        warnings.simplefilter("error")
        assert SS.restore_after_test("a/b_test.py::test_y", before) == {}       # nothing left: no warning, no row


def test_restore_does_nothing_off_the_main_thread():
    """Only the main thread may set a handler; a fixture torn down elsewhere must not raise."""
    before = dict(SS.snapshot())
    before[signal.SIGUSR2] = _record_only            # pretend it differed
    out: Dict[str, Any] = {}
    t = threading.Thread(target=lambda: out.update(changed=SS.restore(before)))
    t.start()
    t.join()
    assert out["changed"] == {}


# ------------------------------------------------------------------------------------------ the sequence (file order)
@pytest.mark.filterwarnings("ignore::utils.stop_signals.SignalHandlersLeftWarning")      # this one pollutes on purpose
def test_1_a_test_installs_the_trainers_stop_handlers_and_leaves_them():
    """What `checkpoint_commit_test`, `run_dir_gone_test`, `final_model_sidecar_test` and others do: the trainer's
    real wiring, in process, never undone."""
    from main.train.lifecycle import _setup_signal_handlers

    assert SS.snapshot() == _AT_IMPORT
    abort = _setup_signal_handlers(SimpleNamespace(), "/nonexistent", threading.Event(), None, lambda: 0.0,
                                   lambda: 1, exit_fn=lambda code: None, start_watchdog=False)
    assert abort is not None
    left = SS.snapshot()
    assert all(left[s] is not _AT_IMPORT[s] for s in (signal.SIGTERM, signal.SIGHUP, signal.SIGUSR1, signal.SIGUSR2)), \
        "vacuous: the trainer's wiring changed no handler"


def test_2_the_next_test_starts_with_the_handlers_it_would_have_had(tmp_path):
    """Fails when the conftest fixture is removed: test 1's handlers are still here, and the pool below would be
    forked under them."""
    assert SS.snapshot() == _AT_IMPORT, "a previous test's stop-signal handlers were not restored (root conftest)"
    code, busy_finished = _run_scenario(tmp_path)
    assert code == 0 and not busy_finished, (code, busy_finished)


def test_3_under_a_record_only_sigterm_handler_the_fork_pool_never_ends_which_is_the_hang(tmp_path):
    """The mechanism, on purpose and bounded: with a handler that returns, SIGTERM does not stop the busy worker,
    the job runs to its end (the marker) and ``Pool.terminate`` never returns. This is the 2026-12-25 hang."""
    before = SS.snapshot()
    signal.signal(signal.SIGTERM, _record_only)
    try:
        code, busy_finished = _run_scenario(tmp_path)
    finally:
        SS.restore(before)
    assert busy_finished, "SIGTERM stopped the busy worker under a handler that returns: the premise moved"
    assert code is None, f"terminate returned (exit {code}) with a worker left on the queue's lock: the premise moved"


def test_4_a_pool_whose_workers_reset_the_stop_signals_ends_under_the_same_handler(tmp_path):
    """`default_in_child` as the pool's initializer: the busy worker dies on SIGTERM whatever the parent installed.
    Fails when the initializer stops resetting SIGTERM (the scenario then never returns, as in test 3)."""
    before = SS.snapshot()
    signal.signal(signal.SIGTERM, _record_only)
    try:
        code, busy_finished = _run_scenario(tmp_path, initializer=SS.default_in_child)
    finally:
        SS.restore(before)
    assert code == 0 and not busy_finished, (code, busy_finished)


def test_default_in_child_resets_every_watched_signal_but_sigint():
    before = SS.snapshot()
    for s in SS.WATCHED:
        signal.signal(s, _record_only)
    try:
        SS.default_in_child()
        now = SS.snapshot()
    finally:
        for s, h in before.items():
            signal.signal(s, h)
    assert now[signal.SIGINT] is _record_only
    assert all(now[s] is signal.SIG_DFL for s in SS.WATCHED if s is not signal.SIGINT)


def test_every_production_fork_pool_resets_the_stop_signals_in_its_workers():
    """A ``multiprocessing.Pool(...)`` under ``src/`` or ``tools/`` (outside tests) either names
    ``initializer=default_in_child`` or is made from a ``spawn`` context, whose workers inherit no handler."""
    import re

    from utils.paths import repo_path

    call = re.compile(r"(?<![\w.])Pool\(|get_context\(\"fork\"\)\.Pool\(|multiprocessing\.Pool\(")
    offenders = []
    for root in ("src", "tools"):
        for dp, dirs, files in os.walk(str(repo_path(root))):
            dirs[:] = [d for d in dirs if d not in ("target", "node_modules", "__pycache__")]
            for f in files:
                if not f.endswith(".py") or f.endswith("_test.py") or f == "stop_signals.py":
                    continue                      # tests, and the helper's own docstring
                path = os.path.join(dp, f)
                text = open(path, encoding="utf-8", errors="replace").read()
                if "multiprocessing" not in text:
                    continue
                for i, line in enumerate(text.splitlines(), 1):
                    code = line.split("#", 1)[0]
                    if call.search(code) and "initializer=default_in_child" not in code and "spawn" not in code:
                        offenders.append(f"{os.path.relpath(path, str(repo_path('.')))}:{i}: {line.strip()[:80]}")
    assert not offenders, (
        "a fork pool whose shutdown depends on its parent's SIGTERM handler (utils.stop_signals): pass "
        f"initializer=default_in_child, or use a spawn context: {offenders}")
