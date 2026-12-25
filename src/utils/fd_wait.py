"""Wait for a descriptor to become readable, WHATEVER ITS NUMBER: `readable(fd, timeout)`.

WHY NOT ``select.select``. ``select()`` takes descriptor SETS of a fixed size: a descriptor numbered 1,024 or above
raises ``ValueError: filedescriptor out of range in select()``. The limit is on the NUMBER, not the count, and this
box's ``RLIMIT_NOFILE`` is 524,288, so a process can hold thousands of descriptors with no other symptom until one
``select`` call meets a high one. On 2026-12-24 a ship gate went red that way: a pytest worker had accumulated more
than 1,024 descriptors, and the next child it spawned got a stdout pipe above the limit
(`utils.rust_env.proc.ProcCore._read_exact`, and a test's own ``select`` on a child's line). ``poll()`` has no such
limit and the same readiness semantics, so every wait on a pipe goes through here.

SEMANTICS (those of the ``select.select([fd], [], [], timeout)[0]`` it replaces): True when a ``read`` on ``fd``
would not block: data, END OF FILE (the writer closed: ``POLLHUP``) or an error; False when ``timeout`` seconds pass
first. ``None`` waits. A signal handler that returns does not end the wait early (PEP 475).

COST (`python -m utils.fd_wait_benchmark`, CPU time per call on a busy box, 2026-12-25): ``select.select`` 0.60 µs;
`readable` 0.96 µs (it builds and registers a ``poll`` object per call: +0.36 µs, nothing beside the pipe round trip it
waits for); a kept `Waiter` 0.57 µs, no dearer than ``select``. So a caller that waits repeatedly on one descriptor
keeps a `Waiter` (`ProcCore._read_exact` does), and a one-off wait calls `readable`.

`fd_wait_test.py` holds a pipe above 1,024 and fails on a revert to ``select``; it also refuses a new
``select.select(`` anywhere under ``src/`` or ``tools/``.
"""
from __future__ import annotations

import math
import select
from typing import Any, List, Optional, Sequence

#: What makes a read not block: data, a hang-up (EOF) or an error. ``POLLHUP`` / ``POLLERR`` / ``POLLNVAL`` are always
#: reported; ``POLLIN | POLLPRI`` is what ``select``'s read set means on Linux.
_EVENTS = select.POLLIN | select.POLLPRI


def _fileno(fd: Any) -> int:
    return fd if isinstance(fd, int) else int(fd.fileno())


def _ms(timeout: Optional[float]) -> Optional[int]:
    """``poll``'s timeout: None waits; else whole milliseconds, rounded UP so a wait never ends early."""
    if timeout is None:
        return None
    return max(0, math.ceil(float(timeout) * 1000.0))


class Waiter:
    """A registered ``poll`` object for ONE descriptor (an int, or anything with ``fileno()``), for a caller that
    waits on it repeatedly."""

    def __init__(self, fd: Any) -> None:
        self.fd = _fileno(fd)
        self._poll = select.poll()
        self._poll.register(self.fd, _EVENTS)

    def readable(self, timeout: Optional[float]) -> bool:
        return bool(self._poll.poll(_ms(timeout)))


def readable(fd: Any, timeout: Optional[float]) -> bool:
    """Would a read on ``fd`` (an int, or anything with ``fileno()``) not block, within ``timeout`` seconds?"""
    return Waiter(fd).readable(timeout)


def readable_of(fds: Sequence[Any], timeout: Optional[float]) -> List[Any]:
    """The members of ``fds`` (ints, or objects with ``fileno()``) a read would not block on, in the order given;
    ``[]`` when ``timeout`` seconds pass first. ``select.select(fds, [], [], timeout)[0]`` for any descriptor number."""
    poll = select.poll()
    by_fd = {}
    for f in fds:
        n = _fileno(f)
        by_fd.setdefault(n, f)
        poll.register(n, _EVENTS)
    hit = {n for n, _ev in poll.poll(_ms(timeout))}
    return [f for n, f in by_fd.items() if n in hit]
