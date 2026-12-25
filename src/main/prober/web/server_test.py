"""How the app is served: sockets are bounded, and running out of them is quiet and recoverable.

The incident these pin (2026-12-20, `designs/prober/web_service.md` section 10): at the fd limit
the stock asyncio accept loop logged a traceback per failed accept, `backlog` times a pass, about
24 million syslog lines in 80 minutes, and was too busy doing it to close the sockets whose clients
had gone. The servers here are real processes on a claimed loopback port. Each test was shown to
fail on the stock server (`uvicorn.run`, whose loop and protocol `serve` replaces).
"""

from __future__ import annotations

import errno
import json
import os
import socket
import subprocess
import sys
import time
import urllib.request

import pytest

from main.prober.web.server import AcceptErrorThrottle
from utils.contention import scale_timeout
from utils.fd_wait import readable

# A server that answers every request with its own load counters. argv: port, the soft fd limit
# to impose first (0 = leave it), the connection cap, the idle timeout.
_SERVER = r"""
import json, resource, sys
port, nofile, cap, idle = int(sys.argv[1]), int(sys.argv[2]), int(sys.argv[3]), float(sys.argv[4])
if nofile:
    resource.setrlimit(resource.RLIMIT_NOFILE, (nofile, resource.getrlimit(resource.RLIMIT_NOFILE)[1]))
from main.prober.web.admission import LoadState
from main.prober.web.server import serve
load = LoadState()
async def app(scope, receive, send):
    if scope["type"] != "http":
        return
    body = json.dumps(load.snapshot()).encode()
    await send({"type": "http.response.start", "status": 200,
                "headers": [(b"content-length", str(len(body)).encode())]})
    await send({"type": "http.response.body", "body": body})
serve(app, "127.0.0.1", port, max_connections=cap, idle_timeout_s=idle, load=load, nofile=0)
"""


def _until(predicate, what: str, base_s: float = 20.0) -> None:
    """Poll until `predicate()`; the bound only names a wedge, it decides nothing."""
    deadline = time.monotonic() + scale_timeout(base_s)
    while not predicate():
        assert time.monotonic() < deadline, f"never reached: {what}"
        time.sleep(0.02)


class Server:
    def __init__(self, tmp_path, port: int, *, nofile: int = 0, cap: int = 256, idle: float = 60.0):
        self.port = port
        self.log = tmp_path / "server.log"
        env = {**os.environ, "CUDA_VISIBLE_DEVICES": ""}
        self.proc = subprocess.Popen(
            [sys.executable, "-c", _SERVER, str(port), str(nofile), str(cap), str(idle)],
            stdout=open(self.log, "w"), stderr=subprocess.STDOUT, env=env)
        _until(self._listening, "the server is listening", 60.0)
        # The probe's own connection is closed by the server a moment after the probe returns.
        self.get()
        seen: "list[int]" = []
        _until(lambda: seen.append(self.fds()) or seen[-5:] == [seen[-1]] * 5,
               "the server's fd count is at rest")
        self.baseline_fds = seen[-1]

    def _listening(self) -> bool:
        assert self.proc.poll() is None, f"the server exited:\n{self.log.read_text()}"
        try:
            socket.create_connection(("127.0.0.1", self.port), timeout=1).close()
            return True
        except OSError:
            return False

    def fds(self) -> int:
        return len(os.listdir(f"/proc/{self.proc.pid}/fd"))

    def connect(self) -> socket.socket:
        return socket.create_connection(("127.0.0.1", self.port), timeout=scale_timeout(10))

    def get(self) -> dict:
        with urllib.request.urlopen(f"http://127.0.0.1:{self.port}/", timeout=scale_timeout(10)) as r:
            return json.loads(r.read())

    def stop(self) -> None:
        self.proc.kill()
        self.proc.wait()


@pytest.fixture()
def server(tmp_path, claimed_port):
    started = []

    def start(**kwargs) -> Server:
        started.append(Server(tmp_path, claimed_port(), **kwargs))
        return started[-1]

    yield start
    for s in started:
        s.stop()


def _closed_by_peer(sock: socket.socket) -> bool:
    """Has the server closed this connection (EOF or reset), without blocking?"""
    if not readable(sock, 0):
        return False
    try:
        return sock.recv(1) == b""
    except (ConnectionResetError, BrokenPipeError):
        return True


@pytest.mark.integration
def test_running_out_of_file_descriptors_is_one_line_and_the_server_recovers(server):
    """120 idle connections against a 64-fd limit. Stock uvicorn + asyncio (measured here,
    2026-12-20): 28,557 tracebacks in 7 seconds."""
    srv = server(nofile=64, cap=10_000)          # the cap out of the way: this is about accept()
    began = time.monotonic()
    conns = [srv.connect() for _ in range(120)]  # the kernel completes these; accept() cannot
    _until(lambda: srv.fds() >= 63, "the server is at its fd limit")
    # Two retry ticks of the accept loop (it retries a second after each failure). The stock loop
    # has written megabytes by now; the bound below is what one report per 30 s allows.
    time.sleep(2.5)
    for c in conns:
        c.close()
    _until(lambda: srv.fds() <= srv.baseline_fds + 1,
           "every socket whose client has gone is closed (none left in CLOSE-WAIT)")
    # One failure, then one retry a second: the stock loop fails `backlog` times a pass and each
    # failure schedules a further pass, so its count here is in the thousands.
    errors, elapsed = srv.get()["accept_errors"], time.monotonic() - began
    assert 1 <= errors <= elapsed + 2, f"{errors} accept failures in {elapsed:.1f} s"
    text = srv.log.read_text()
    assert "Traceback" not in text, text[:2000]
    assert text.count("\n") <= 3, f"{text.count(chr(10))} log lines for one fd-limit episode"
    assert "accept() failed" in text and errno.errorcode[errno.EMFILE] not in text


@pytest.mark.integration
def test_connections_past_the_cap_are_closed_at_accept(server):
    srv = server(cap=8)
    conns = [srv.connect() for _ in range(30)]
    _until(lambda: sum(_closed_by_peer(c) for c in conns) >= 22, "the surplus is closed")
    time.sleep(0.2)                              # anything still to be closed would be by now
    assert sum(not _closed_by_peer(c) for c in conns) == 8
    assert srv.fds() <= srv.baseline_fds + 8, "the fd count is bounded by the cap"
    for c in conns:
        c.close()
    _until(lambda: srv.fds() <= srv.baseline_fds + 1, "the kept eight are released")
    assert srv.get()["refused_connections"] == 22


@pytest.mark.integration
def test_a_connection_that_never_sends_a_request_is_closed(server):
    """uvicorn arms its idle timer only after a response, so a silent connection was held forever."""
    srv = server(idle=0.3)
    quiet = srv.connect()
    _until(lambda: _closed_by_peer(quiet), "the silent connection is closed by the server")
    quiet.close()
    # Half a request line is no more of a request than silence (the timer is cancelled by the
    # first byte, and was only re-armed after a response).
    partial = srv.connect()
    partial.sendall(b"GET / HT")
    _until(lambda: _closed_by_peer(partial), "the connection holding half a request is closed")
    partial.close()
    _until(lambda: srv.fds() <= srv.baseline_fds + 1, "and their fds are gone")
    assert srv.get()["admitted"] == 0, "a whole request is still served afterwards"


class _Loop:
    def __init__(self) -> None:
        self.passed_on = []

    def default_exception_handler(self, context) -> None:
        self.passed_on.append(context)


def test_accept_failures_are_reported_once_per_interval_with_their_count():
    now, lines, loop = [0.0], [], _Loop()
    throttle = AcceptErrorThrottle(every_s=30.0, clock=lambda: now[0], log=lines.append)
    failure = {"message": "socket.accept() out of system resource",
               "exception": OSError(errno.EMFILE, "Too many open files")}
    for _ in range(5000):
        throttle(loop, failure)
    assert len(lines) == 1 and not loop.passed_on
    now[0] = 31.0
    throttle(loop, failure)
    assert len(lines) == 2 and "5000 time(s)" in lines[1], lines
    # Anything else is still the loop's to report: this handler hides one message, not errors.
    other = {"message": "Task exception was never retrieved", "exception": ValueError("boom")}
    throttle(loop, other)
    throttle(loop, {"message": "socket.accept() failed", "exception": OSError(errno.EPERM, "no")})
    assert len(loop.passed_on) == 2 and len(lines) == 2


def test_the_soft_fd_limit_is_raised_toward_the_target_never_past_the_hard_limit():
    code = ("import resource as r\n"
            "soft, hard = r.getrlimit(r.RLIMIT_NOFILE)\n"
            "r.setrlimit(r.RLIMIT_NOFILE, (64, 128))\n"
            "from main.prober.web.server import raise_nofile\n"
            "print(raise_nofile(100), r.getrlimit(r.RLIMIT_NOFILE), raise_nofile(4096), "
            "r.getrlimit(r.RLIMIT_NOFILE), raise_nofile(32))\n")
    out = subprocess.run([sys.executable, "-c", code], capture_output=True, text=True,
                         env={**os.environ, "CUDA_VISIBLE_DEVICES": ""})
    assert out.stdout.split() == "100 (100, 128) 128 (128, 128) 128".split(), out.stdout + out.stderr
