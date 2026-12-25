"""`utils.fd_wait`: a wait on a descriptor works for ANY descriptor number.

The class (2026-12-24): ``select.select`` raises ``ValueError: filedescriptor out of range in select()`` on a
descriptor numbered 1,024 or above, and a process may hold far more than that here. Each test below holds a pipe
above the limit and fails when its call site goes back to ``select``:

* the helper itself (data, end of file, a timeout that does not end early, several descriptors at once);
* `ProcCore._read_exact`, the read the 2026-12-24 ship gate failed in;
* the child guard's watcher, whose leash descriptor keeps the TEST process's number;
* a scan: no ``select.select(`` call anywhere under ``src/`` or ``tools/``.
"""
from __future__ import annotations

import contextlib
import fcntl
import os
import re
import resource
import select
import socket
import subprocess
import time
from types import SimpleNamespace
from typing import Iterator, List, Tuple

import pytest

from utils import fd_wait
from utils.contention import scale_timeout
from utils.paths import repo_path

#: ``select``'s limit (FD_SETSIZE) and where the tests put their descriptors.
SELECT_LIMIT = 1024
HIGH = 1100


@pytest.fixture(autouse=True)
def _room_for_a_high_descriptor() -> Iterator[None]:
    """The soft descriptor limit covers `HIGH` for the test (raised within the hard limit, restored after). A box
    whose HARD limit is below it cannot hold such a descriptor at all, so the class cannot occur there: skip."""
    soft, hard = resource.getrlimit(resource.RLIMIT_NOFILE)
    need = HIGH + 64
    if hard != resource.RLIM_INFINITY and hard < need:
        pytest.skip(f"RLIMIT_NOFILE hard limit {hard} < {need}: no descriptor above {SELECT_LIMIT} can exist here")
    if soft != resource.RLIM_INFINITY and soft < need:
        resource.setrlimit(resource.RLIMIT_NOFILE, (need, hard))
    try:
        yield
    finally:
        resource.setrlimit(resource.RLIMIT_NOFILE, (soft, hard))


@contextlib.contextmanager
def high_pipe() -> Iterator[Tuple[int, int]]:
    """A pipe whose READ end is numbered `HIGH` or above: ``(read_fd, write_fd)``, both closed on exit."""
    r, w = os.pipe()
    hi = fcntl.fcntl(r, fcntl.F_DUPFD, HIGH)
    os.close(r)
    try:
        assert hi >= HIGH > SELECT_LIMIT
        yield hi, w
    finally:
        for fd in (hi, w):
            with contextlib.suppress(OSError):
                os.close(fd)


@contextlib.contextmanager
def held_descriptors(n: int = HIGH) -> Iterator[None]:
    """Hold descriptors until the next one the process opens is numbered ``n`` or above (what a leaking process
    looks like to the next ``pipe()``)."""
    held: List[int] = []
    try:
        while not held or held[-1] < n:
            held.append(os.open(os.devnull, os.O_RDONLY))
        yield
    finally:
        for fd in held:
            os.close(fd)


def test_select_itself_refuses_a_high_descriptor_which_is_the_class():
    with high_pipe() as (hi, _w):
        with pytest.raises(ValueError, match="out of range"):
            select.select([hi], [], [], 0)


def test_readable_sees_data_and_end_of_file_on_a_descriptor_above_the_select_limit():
    with high_pipe() as (hi, w):
        assert fd_wait.readable(hi, 0) is False
        os.write(w, b"x")
        assert fd_wait.readable(hi, 0) is True and fd_wait.readable(hi, None) is True
        assert os.read(hi, 1) == b"x" and fd_wait.readable(hi, 0) is False
        os.close(w)
        assert fd_wait.readable(hi, 1.0) is True, "end of file must read as ready (the writer is gone)"
        assert os.read(hi, 1) == b""


def test_a_timeout_is_waited_out_never_cut_short():
    with high_pipe() as (hi, _w):
        t0 = time.monotonic()
        assert fd_wait.readable(hi, 0.0504) is False
        assert time.monotonic() - t0 >= 0.0504, "poll's millisecond timeout must round UP"
    assert fd_wait._ms(None) is None and fd_wait._ms(0) == 0 and fd_wait._ms(0.0001) == 1 and fd_wait._ms(-1) == 0


def test_a_waiter_is_reusable_and_an_object_with_fileno_is_accepted():
    a, b = socket.socketpair()
    try:
        w = fd_wait.Waiter(a)
        assert w.fd == a.fileno() and w.readable(0) is False
        b.send(b"hi")
        assert w.readable(1.0) is True and fd_wait.readable(a, 0) is True
        assert a.recv(2) == b"hi" and w.readable(0) is False
    finally:
        a.close()
        b.close()


def test_a_closed_descriptor_reads_as_ready_so_the_callers_read_raises_instead_of_waiting():
    """``poll`` reports a closed descriptor as an event (POLLNVAL), never as "nothing yet": the caller's next read
    then raises, where a wait that returned False would look like a child that is merely slow."""
    r, w = os.pipe()
    waiter = fd_wait.Waiter(r)
    os.close(r)
    try:
        assert waiter.readable(0.05) is True
        with pytest.raises(OSError):
            os.read(r, 1)
    finally:
        os.close(w)


def test_a_kept_waiter_follows_the_number_when_the_descriptor_is_closed_and_reused():
    """A respawned child's pipe can get the old pipe's NUMBER. ``poll`` takes numbers per call, so a kept `Waiter`
    then waits on the new pipe: ready when the new one has data, not ready when it has none (never a stale answer
    from the old one)."""
    with high_pipe() as (hi, w):
        waiter = fd_wait.Waiter(hi)
        os.write(w, b"old")
        assert waiter.readable(0) is True
        os.close(hi)                                           # the old pipe goes away with data unread
        r2, w2 = os.pipe()
        try:
            assert os.dup2(r2, hi) == hi                       # a new pipe at the SAME number
            assert waiter.readable(0.05) is False, "a stale answer from the closed pipe"
            os.write(w2, b"new")
            assert waiter.readable(1.0) is True and os.read(hi, 3) == b"new"
        finally:
            os.close(r2)
            os.close(w2)


def test_the_process_front_end_makes_a_new_waiter_when_its_reply_pipes_number_changes():
    from utils.rust_env import proc

    core = object.__new__(proc.ProcCore)
    with high_pipe() as (a, _wa), high_pipe() as (b, _wb):
        first = core._waiter_for(a)
        assert core._waiter_for(a) is first and first.fd == a
        second = core._waiter_for(b)
        assert second is not first and second.fd == b and core._waiter_for(b) is second


def test_readable_of_returns_the_ready_members_in_the_order_given():
    with high_pipe() as (hi, w), high_pipe() as (hi2, w2):
        low_r, low_w = os.pipe()
        try:
            assert fd_wait.readable_of([hi, low_r, hi2], 0) == []
            os.write(w2, b"x")
            os.write(low_w, b"y")
            assert fd_wait.readable_of([hi, low_r, hi2], 1.0) == [low_r, hi2]
            os.write(w, b"z")
            assert fd_wait.readable_of([hi, low_r, hi2], 0) == [hi, low_r, hi2]
        finally:
            os.close(low_r)
            os.close(low_w)


def test_the_process_front_ends_read_works_on_a_reply_pipe_above_the_limit():
    """`ProcCore._read_exact` is what the handshake and every bounded op wait in. On 2026-12-24 the child's stdout
    pipe was numbered above 1,024 in a pytest worker and the handshake raised ValueError from ``select``."""
    from utils.rust_env import proc

    with high_pipe() as (hi, w):
        core = object.__new__(proc.ProcCore)
        core._proc = SimpleNamespace(stdout=SimpleNamespace(fileno=lambda: hi))
        with pytest.raises(proc._Timeout):
            core._read_exact(1, 0.05, "the handshake")
        os.write(w, b"abc")
        assert core._read_exact(3, 1.0, "a reply") == b"abc"
        os.close(w)
        with pytest.raises(proc._Eof):
            core._read_exact(1, 1.0, "a dead child")


def test_the_child_guards_watcher_works_when_the_leash_is_numbered_above_the_limit():
    """The watcher is handed the leash by NUMBER (``pass_fds``), so a test process that holds many descriptors gives
    it a high one. With ``select`` the watcher died at its first wait and the child was guarded by nobody. Here the
    leash is cut by hand: a live watcher kills the child."""
    from utils import child_guard

    with held_descriptors():
        child = child_guard.guarded_popen(["sleep", "120"])
        try:
            leash = child._child_guard_leash                      # type: ignore[attr-defined]
            assert leash.fileno() > SELECT_LIMIT, "vacuous: the leash did not get a high number"
            leash.close()
            rc = child.wait(timeout=scale_timeout(30))
            assert rc is not None and rc < 0, f"the watcher did not kill the child (rc {rc})"
        finally:
            if child.poll() is None:
                child.kill()
                child.wait(timeout=30)


_CALL = re.compile(r"\bselect\s*\.\s*select\s*\(")


def test_no_code_under_src_or_tools_calls_select_select():
    """The guard for the class: a new wait goes through `utils.fd_wait`. (This file, the helper's docstring and the
    benchmark's reference arm name the call; a measurement record under ``designs/`` is frozen and not scanned.)"""
    offenders = []
    for root in ("src", "tools"):
        base = str(repo_path(root))
        for dp, dirs, files in os.walk(base):
            dirs[:] = [d for d in dirs if d not in ("target", "node_modules", "__pycache__", ".git")]
            for f in files:
                if not f.endswith(".py"):
                    continue
                path = os.path.join(dp, f)
                rel = os.path.relpath(path, str(repo_path(".")))
                if rel in ("src/utils/fd_wait.py", "src/utils/fd_wait_test.py", "src/utils/fd_wait_benchmark.py"):
                    continue                          # the helper, its tests and the benchmark's reference arm
                with open(path, encoding="utf-8", errors="replace") as fh:
                    for i, line in enumerate(fh, 1):
                        if _CALL.search(line) and not line.lstrip().startswith("#"):
                            offenders.append(f"{rel}:{i}")
    assert not offenders, (
        "select.select() cannot wait on a descriptor numbered 1,024 or above (ValueError), and a long-lived process "
        f"here may hold more: use utils.fd_wait.readable / readable_of. Offenders: {offenders}")
    planted = "ready, _, _ = select.select([fd], [], [], 1.0)"
    assert _CALL.search(planted), "the scan's pattern lost its teeth"


def test_a_real_child_is_read_through_a_pipe_above_the_limit():
    """End to end with a real child: its stdout pipe is created while the process holds 1,100 descriptors."""
    with held_descriptors():
        p = subprocess.Popen(["sh", "-c", "echo ready; exec sleep 30"], stdout=subprocess.PIPE)
        try:
            assert p.stdout is not None and p.stdout.fileno() > SELECT_LIMIT
            assert fd_wait.readable(p.stdout, scale_timeout(30)) is True
            assert p.stdout.readline() == b"ready\n"
            assert fd_wait.readable(p.stdout, 0.05) is False
        finally:
            p.kill()
            p.wait(timeout=30)
            p.stdout.close()
