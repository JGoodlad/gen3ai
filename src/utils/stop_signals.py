"""The STOP SIGNALS' Python handlers: restored after every test, and reset in a forked pool worker.

THE INCIDENT (2026-12-25). A routine-tier run stopped for an hour holding the gate lock. One pytest worker sat in
``multiprocessing.Pool.__exit__`` -> ``terminate`` -> ``join``, waiting for a forked pool worker that would never
exit. Two things had to be true, and both were on main:

1. HANDLERS LEFT INSTALLED. Several tests call the trainer's ``main.train.lifecycle._setup_signal_handlers`` in
   process and never put back what was there. The trainer's SIGTERM handler only RECORDS a stop request and returns
   (the run stops at its next safe point). After such a test the pytest worker, and every process it forks, carries
   that handler.
2. A FORK POOL RELIES ON SIGTERM. ``Pool.terminate`` takes the task queue's read lock itself, never releases it,
   then sends SIGTERM to the workers and joins them. A worker that is not already inside that lock blocks on it;
   SIGTERM is what ends it. With a handler that returns, the worker records the request and goes back to waiting.

So a fork pool terminated in a process that carries a returning SIGTERM handler hangs whenever a worker is busy
(or loses a race for the lock) at that moment. Two guards, one per half:

* `restore_after_test` (the root conftest's autouse fixture): whatever a test did to the handlers of `WATCHED`
  is undone at its end, and the test is NAMED (`SignalHandlersLeftWarning`, shown in pytest's warnings summary, and
  `LEFT`) so a new polluter is visible. It is a warning, not a failure.
* `default_in_child` (a ``Pool`` initializer): a forked worker puts `WATCHED` back to the default disposition, so a
  pool's shutdown does not depend on what its parent installed. A ``spawn`` pool needs none (a new interpreter).

`stop_signals_test.py` holds the reproduction: bounded by its own timeout, it fails when either guard is removed.
"""
from __future__ import annotations

import signal
import threading
import warnings
from typing import Any, Dict, List, Tuple

#: The signals a run's stop / checkpoint wiring handles (`_setup_signal_handlers`), and SIGINT.
WATCHED: Tuple[signal.Signals, ...] = (signal.SIGTERM, signal.SIGHUP, signal.SIGINT, signal.SIGUSR1, signal.SIGUSR2)

#: ``(test id, {signal name: (handler before, handler left)})`` for every test of this process that left one changed.
LEFT: List[Tuple[str, Dict[str, Tuple[str, str]]]] = []


class SignalHandlersLeftWarning(UserWarning):
    """A test ended with a stop signal's handler different from the one it started with (restored for it)."""


def _name(handler: Any) -> str:
    if handler is signal.SIG_DFL:
        return "SIG_DFL"
    if handler is signal.SIG_IGN:
        return "SIG_IGN"
    return getattr(handler, "__qualname__", None) or repr(handler)


def snapshot() -> Dict[signal.Signals, Any]:
    """The current Python-level handler of each watched signal (``None`` = installed from C, not ours to restore)."""
    return {s: signal.getsignal(s) for s in WATCHED}


def restore(before: Dict[signal.Signals, Any]) -> Dict[str, Tuple[str, str]]:
    """Put back every watched handler that differs from ``before``; returns what was changed, by signal name.
    Only the main thread may set a handler: off it nothing is restored and nothing is reported."""
    if threading.current_thread() is not threading.main_thread():
        return {}
    changed: Dict[str, Tuple[str, str]] = {}
    for s, was in before.items():
        now = signal.getsignal(s)
        if now is was or was is None:
            continue
        signal.signal(s, was)
        changed[s.name] = (_name(was), _name(now))
    return changed


def restore_after_test(nodeid: str, before: Dict[signal.Signals, Any]) -> Dict[str, Tuple[str, str]]:
    """`restore`, naming the test when it left anything changed (module docstring)."""
    changed = restore(before)
    if changed:
        LEFT.append((nodeid, changed))
        what = ", ".join(f"{sig}: {was} -> {left}" for sig, (was, left) in sorted(changed.items()))
        warnings.warn(SignalHandlersLeftWarning(
            f"{nodeid} left stop-signal handlers installed ({what}); restored. A handler that outlives its test is "
            "inherited by every process a later test forks: restore it in the test (utils.stop_signals)."),
            stacklevel=2)
    return changed


def default_in_child() -> None:
    """A ``multiprocessing.Pool(initializer=...)`` for a FORK pool: the worker's watched signals go back to the
    default disposition (SIGINT stays as inherited: a Ctrl-C at the terminal reaches the whole group, and the
    pool's parent handles it)."""
    for s in WATCHED:
        if s is not signal.SIGINT:
            signal.signal(s, signal.SIG_DFL)
