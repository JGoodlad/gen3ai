"""How the prober web app is SERVED: a connection cap, an accept loop that cannot spin, timeouts.

`admission.py` bounds the work; this module bounds the sockets, and owns the one place the
2026-12-20 incident turned an overload into 17 GB of syslog
(`designs/prober/web_service.md` section 10):

  * CPython's selector loop handles `EMFILE` from `accept()` by logging the exception with its
    traceback, removing the reader and scheduling a retry a second later, and then CARRIES ON
    round its `for _ in range(backlog)` loop. With uvicorn's backlog of 2,048 that is 2,048
    tracebacks and 2,048 retry timers per pass, and each timer starts another pass: measured here,
    28,557 tracebacks in 7 s from 120 idle connections against a 64-fd limit. The loop then has
    no time left to close the sockets whose clients have gone, so it never recovers.
    `QuietAcceptLoop` ends the pass at the first failure (one report, one timer), and
    `AcceptErrorThrottle` prints one line every `every_s`, never a traceback.
  * `bounded_h11` closes a connection AT ACCEPT once `max_connections` are open, so the fd count
    is bounded far below the limit and `EMFILE` is not reached in the first place; it also arms
    the idle timer on a fresh connection (uvicorn only arms it after a response).
  * `raise_nofile` lifts the soft fd limit to the unit's `LimitNOFILE` for an ad hoc start too.
"""

from __future__ import annotations

import asyncio
import errno
import logging
import resource
import time

logger = logging.getLogger("gen3ai.prober.web")

_ACCEPT_ERRNOS = frozenset({errno.EMFILE, errno.ENFILE, errno.ENOBUFS, errno.ENOMEM})

#: Open connections the server holds; one more is closed at accept. cloudflared multiplexes a
#: few dozen, and a refusal costs it one 502.
MAX_CONNECTIONS = 256
#: Seconds an idle connection is kept (a fresh one that has sent nothing, or keep-alive).
IDLE_TIMEOUT_S = 15
NOFILE_TARGET = 65536


def raise_nofile(target: int = NOFILE_TARGET) -> int:
    """Lift the soft RLIMIT_NOFILE toward `target` (never past the hard limit); return the result."""
    soft, hard = resource.getrlimit(resource.RLIMIT_NOFILE)
    want = target if hard == resource.RLIM_INFINITY else min(target, hard)
    if soft != resource.RLIM_INFINITY and soft < want:
        resource.setrlimit(resource.RLIMIT_NOFILE, (want, hard))
        soft = want
    return soft


class AcceptErrorThrottle:
    """An event-loop exception handler: accept() running out of a system resource is ONE warning
    line per `every_s` (with the count since the last), never a traceback per failure."""

    def __init__(self, *, every_s: float = 30.0, clock=time.monotonic, log=None, load=None) -> None:
        self.every_s = every_s
        self._clock = clock
        self._log = log or logger.warning
        self._load = load
        self._last: "float | None" = None
        self.suppressed = 0

    def __call__(self, loop, context: dict) -> None:
        exc = context.get("exception")
        if not (isinstance(exc, OSError) and exc.errno in _ACCEPT_ERRNOS
                and "accept" in str(context.get("message", ""))):
            loop.default_exception_handler(context)
            return
        self.suppressed += 1
        if self._load is not None:
            self._load.count("accept_errors")
        now = self._clock()
        if self._last is None or now - self._last >= self.every_s:
            self._log("accept() failed %d time(s) since the last report: %s (shedding; "
                      "retrying every second)" % (self.suppressed, exc.strerror or exc))
            self._last, self.suppressed = now, 0


class _OnePassSocket:
    """The listening socket as ONE accept pass sees it: after the first out-of-resource failure,
    `accept()` reports "nothing more to accept", which is the early exit asyncio's loop lacks."""

    def __init__(self, sock) -> None:
        self.listening = sock
        self._failed = False

    def accept(self):
        if self._failed:
            raise BlockingIOError
        try:
            return self.listening.accept()
        except OSError as exc:
            self._failed = exc.errno in _ACCEPT_ERRNOS
            raise

    def __getattr__(self, name):
        return getattr(self.listening, name)


class QuietAcceptLoop(asyncio.SelectorEventLoop):
    """A selector loop whose accept pass STOPS at the first out-of-resource failure (one report,
    one retry timer), where the stock loop carries on for `backlog` more.

    `_accept_connection` is private to asyncio; `server_test.py` drives a real server into
    `EMFILE`, so an interpreter that renames it fails that test rather than silently flooding."""

    def _accept_connection(self, protocol_factory, sock, *args, **kwargs):
        # The retry timer hands the wrapper of the failed pass back; every pass gets a fresh one.
        listening = getattr(sock, "listening", sock)
        return super()._accept_connection(protocol_factory, _OnePassSocket(listening), *args, **kwargs)


def bounded_h11(max_connections: int = MAX_CONNECTIONS, *, idle_timeout_s: float = IDLE_TIMEOUT_S,
                load=None):
    """uvicorn's h11 protocol, refusing a connection at accept once `max_connections` are open."""
    from uvicorn.protocols.http.h11_impl import H11Protocol

    class BoundedH11(H11Protocol):
        _refused = False

        def connection_made(self, transport) -> None:           # type: ignore[override]
            if len(self.connections) >= max_connections:
                self._refused = True
                if load is not None:
                    load.count("refused_connections")
                transport.abort()
                return
            super().connection_made(transport)
            # uvicorn arms this timer only after a response, so a connection that never sends a
            # request would be held forever; `data_received` cancels it.
            self.timeout_keep_alive_task = self.loop.call_later(
                idle_timeout_s, self.timeout_keep_alive_handler)

        def data_received(self, data: bytes) -> None:
            super().data_received(data)       # cancels the idle timer, then parses
            # Bytes that did not complete a request (no cycle running) leave the connection idle
            # again: without this a client that sends half a request line is held forever.
            if (self.timeout_keep_alive_task is None and not self.transport.is_closing()
                    and (self.cycle is None or self.cycle.response_complete)):
                self.timeout_keep_alive_task = self.loop.call_later(
                    idle_timeout_s, self.timeout_keep_alive_handler)

        def connection_lost(self, exc) -> None:
            if not self._refused:
                super().connection_lost(exc)

    return BoundedH11


def serve(app, host: str, port: int, *, max_connections: int = MAX_CONNECTIONS,
          idle_timeout_s: float = IDLE_TIMEOUT_S, load=None, nofile: int = NOFILE_TARGET) -> None:
    """Run `app` until SIGINT / SIGTERM."""
    import uvicorn

    if nofile:
        raise_nofile(nofile)
    config = uvicorn.Config(
        app, host=host, port=port, log_level="warning",
        http=bounded_h11(max_connections, idle_timeout_s=idle_timeout_s, load=load),
        # A short kernel queue: connections we are not accepting are refused by the kernel instead
        # of waiting, dead, in a 2,048-deep backlog.
        backlog=128,
        timeout_keep_alive=max(1, round(idle_timeout_s)),
        # A restart must not wait on connections a crawler is holding (measured: the stop hit
        # systemd's 90 s timeout and was SIGKILLed).
        timeout_graceful_shutdown=10)
    server = uvicorn.Server(config)

    def loop_factory() -> asyncio.AbstractEventLoop:
        loop = QuietAcceptLoop()
        loop.set_exception_handler(AcceptErrorThrottle(load=load))
        return loop

    with asyncio.Runner(loop_factory=loop_factory) as runner:
        try:
            runner.run(server.serve())
        except KeyboardInterrupt:             # Ctrl-C on an ad hoc start; uvicorn.run swallows it too
            pass
