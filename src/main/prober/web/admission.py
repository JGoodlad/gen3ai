"""Admission control for the public prober: bound the work, shed the rest at once.

WHY THIS EXISTS (the 2026-12-20 incident, `designs/prober/web_service.md` section 10). A crawler
walked every `/game` and `/analyze` link variant at about 10 requests a second; one such page is
0.4-3 s of one core. Nothing bounded what was in flight, so every request queued behind the
40-thread pool, each holding its connection until Cloudflare gave up after 100 s: about a thousand
open sockets, the 1,024 fd limit, and then asyncio's accept loop logging a traceback per failed
accept (`server.py` owns that half). Memory followed the same queue: every in-flight request can
pin a `ProbeSession` the LRU has already evicted.

So the rule is the one `heavy(...)` already applied to scans, for every route: **work is admitted
up to a small bound and everything past it is refused immediately**, on the event loop, without
touching a worker thread. There is no queue, so there is nothing to cancel when a client leaves.

  * `/api/health`, `/robots.txt`, `/static/`, the login form: never counted, never refused.
  * everything else is COSTLY: at most `max_inflight` anonymous requests run at once (plus
    `unlocked_extra` slots only a visitor holding the password cookie may use, so the owner can
    still read while a crawler holds the anonymous slots), at most `per_client_inflight` of them
    for one client, and optionally a per-client token bucket (`rate_per_min`).
  * a refusal is `503` (server busy) or `429` (that client) with `Retry-After`; an HTMX
    `/partials/` target gets a 200 fragment instead, because HTMX swallows a non-2xx.
  * a handler that has not started its response after `request_timeout_s` is answered `504`.
    A `def` handler runs on a thread that cannot be cancelled, so ITS SLOT STAYS HELD until the
    thread really returns: the bound is on work, never on how many responses are pending.

The crawler policy lives here too (`ROBOTS_TXT`, `X-Robots-Tag`): the homepage may be indexed,
nothing else, and no link is followed.
"""

from __future__ import annotations

import asyncio
import json
import threading
import time
from collections import OrderedDict
from dataclasses import dataclass

# Peers whose forwarding header we believe. Behind the Cloudflare tunnel, `cloudflared` runs on
# this same box, so every request genuinely arrives from loopback and `CF-Connecting-IP` is set by
# Cloudflare's edge (which overwrites any client-supplied value). From anywhere else the header is
# just a string the client typed.
TRUSTED_PEERS = frozenset({"127.0.0.1", "::1", "localhost"})
FORWARD_HEADER = "cf-connecting-ip"

#: Never counted and never refused: the watchdog's probe, the crawler policy, files, the login form.
FREE_PATHS = frozenset({"/api/health", "/robots.txt", "/favicon.ico", "/login", "/logout"})
FREE_PREFIXES = ("/static/",)

# The homepage (exactly `/`, no query string) may be indexed; every other URL is a per-run,
# per-battle or per-decision variant (millions of them) and is off limits. `Allow: /$` is the
# end-anchored form of RFC 9309, which the longest-match rule prefers over `Disallow: /`.
ROBOTS_TXT = (
    "# gen3ai prober: the homepage may be indexed; every other page is a compute-heavy\n"
    "# per-battle view and is off limits to crawlers.\n"
    "User-agent: *\n"
    "Allow: /$\n"
    "Allow: /static/\n"
    "Disallow: /\n"
)
ROBOTS_HOME = "nofollow"
ROBOTS_ELSEWHERE = "noindex, nofollow"


@dataclass(frozen=True)
class Limits:
    """The bounds. The defaults are what `create_app` applies with no argument; the deployed
    service adds the per-client rate (`__main__`), which a test suite firing hundreds of requests
    from one address could not live under."""
    #: Anonymous costly requests running at once. Each is a Python thread under the GIL, so more
    #: slots buy no throughput, only a longer wait for `/api/health`.
    max_inflight: int = 4
    #: Further slots only an unlocked visitor may take.
    unlocked_extra: int = 2
    #: Costly requests one client may have running. A `/game` page is one GET plus its HTMX fragment.
    per_client_inflight: int = 3
    #: Sustained per-client costly requests a minute (token bucket); None = off. `__main__` sets it.
    rate_per_min: "float | None" = None
    burst: int = 40
    #: Answer 504 when the handler has not started its response by then; None = never. Below
    #: Cloudflare's own 100 s origin timeout, so the visitor reads our message rather than a 524.
    request_timeout_s: "float | None" = 90.0
    retry_after_s: int = 30
    #: Bound on the per-client table (same class as the auth failure map).
    max_clients: int = 4096


class LoadState:
    """The counters behind admission, shared with `/api/health` (`load`) and `server.py`.

    Mutated under a lock: the middleware runs on the event loop, but a test may drive one app
    from several loops, and the release of a slot can arrive from any of them."""

    def __init__(self, limits: "Limits | None" = None, *, clock=time.monotonic) -> None:
        self.limits = limits or Limits()
        self._clock = clock
        self._lock = threading.Lock()
        self.inflight = 0
        self.peak_inflight = 0
        self.admitted = 0
        self.refused_busy = 0          # 503: every slot taken
        self.refused_client = 0        # 429: that client's own in-flight bound
        self.refused_rate = 0          # 429: that client's token bucket
        self.timed_out = 0             # 504: answered before the handler finished
        self.refused_connections = 0   # server.py: sockets closed at accept, over the cap
        self.accept_errors = 0         # server.py: accept() failures (EMFILE and kin), logged throttled
        # client -> [tokens, last refill, in flight], least recently seen first
        self._clients: "OrderedDict[str, list]" = OrderedDict()

    def admit(self, client: str, unlocked: bool) -> "tuple[int, str] | None":
        """Take a slot, or say why not as `(status, reason)`."""
        lim = self.limits
        with self._lock:
            row = self._clients.get(client)
            now = self._clock()
            if row is None:
                self._evict(room_for=1)
                row = self._clients[client] = [float(lim.burst), now, 0]
            else:
                self._clients.move_to_end(client)
            cap = lim.max_inflight + (lim.unlocked_extra if unlocked else 0)
            if self.inflight >= cap:
                self.refused_busy += 1
                return 503, "the prober is busy; retry shortly"
            if not unlocked:
                if row[2] >= lim.per_client_inflight:
                    self.refused_client += 1
                    return 429, "too many requests in flight from this address; retry shortly"
                if lim.rate_per_min is not None:
                    row[0] = min(float(lim.burst), row[0] + (now - row[1]) * lim.rate_per_min / 60.0)
                    row[1] = now
                    if row[0] < 1.0:
                        self.refused_rate += 1
                        return 429, "too many requests from this address; retry shortly"
                    row[0] -= 1.0
            row[2] += 1
            self.inflight += 1
            self.admitted += 1
            self.peak_inflight = max(self.peak_inflight, self.inflight)
            return None

    def release(self, client: str) -> None:
        with self._lock:
            self.inflight -= 1
            row = self._clients.get(client)
            if row is not None and row[2] > 0:
                row[2] -= 1

    def _evict(self, room_for: int = 0) -> None:
        # Oldest first, but never a client with work in flight (at most max_inflight + extra rows),
        # or its release would have nothing to decrement. Called BEFORE a new row goes in, so the
        # row being admitted is never the one evicted.
        over = len(self._clients) + room_for - self.limits.max_clients
        if over <= 0:
            return
        for key in [k for k, row in self._clients.items() if row[2] == 0][:over]:
            del self._clients[key]

    def count(self, field: str) -> None:
        with self._lock:
            setattr(self, field, getattr(self, field) + 1)

    def snapshot(self) -> dict:
        with self._lock:
            return {k: getattr(self, k) for k in (
                "inflight", "peak_inflight", "admitted", "refused_busy", "refused_client",
                "refused_rate", "timed_out", "refused_connections", "accept_errors")} | {
                "max_inflight": self.limits.max_inflight, "clients_tracked": len(self._clients)}


def is_free(path: str) -> bool:
    return path in FREE_PATHS or path.startswith(FREE_PREFIXES)


def client_key(peer: "str | None", forwarded: "str | None") -> str:
    """A stable-enough identity for throttling (login failures and admission both key on it).

    ONLY honours the forwarding header when the immediate peer is trusted. The first version read
    `CF-Connecting-IP` (falling back to `X-Forwarded-For`) unconditionally, which an adversarial
    review defeated completely: rotating the header per request gave **500/500 password guesses
    with the cooldown never firing**, and spoofing someone else's address could lock THEM out.

    `X-Forwarded-For` is gone entirely rather than trust-gated: it is the append-friendly one, so
    even behind a proxy a client-supplied value can survive in it. One deployment, one header.

    The failure mode when this is wrong is over-throttling (every visitor behind an untrusted
    proxy shares the peer's identity), not under-throttling; the global bounds (`auth.py`'s
    failure cap, `Limits.max_inflight`) hold regardless of how identity is derived.
    """
    peer = peer or "?"
    if peer in TRUSTED_PEERS and forwarded:
        return forwarded.split(",")[0].strip()
    return peer


def robots_value(path: str, query: bytes) -> "str | None":
    """The `X-Robots-Tag` a response on this URL carries (None: a file, which needs none)."""
    if path.startswith(FREE_PREFIXES) or path == "/robots.txt":
        return None
    return ROBOTS_HOME if (path == "/" and not query) else ROBOTS_ELSEWHERE


class Admission:
    """Pure ASGI middleware (not `BaseHTTPMiddleware`: a refusal must cost no task and no thread)."""

    def __init__(self, app, *, load: LoadState, unlocked=None) -> None:
        self.app = app
        self.load = load
        self._unlocked = unlocked or (lambda scope: False)

    async def __call__(self, scope, receive, send) -> None:
        if scope["type"] != "http":
            await self.app(scope, receive, send)
            return
        path, query = scope.get("path", ""), scope.get("query_string", b"")
        robots = robots_value(path, query)

        async def tagged(message) -> None:
            if robots and message["type"] == "http.response.start":
                message = {**message, "headers": [*message.get("headers", []),
                                                  (b"x-robots-tag", robots.encode())]}
            await send(message)

        if path == "/robots.txt":
            await _respond(send, 200, ROBOTS_TXT, extra=[(b"cache-control", b"max-age=3600")])
            return
        if is_free(path):
            await self.app(scope, receive, tagged)
            return

        headers = dict(scope.get("headers") or [])
        peer = (scope.get("client") or ("?", 0))[0]
        client = client_key(peer, (headers.get(FORWARD_HEADER.encode()) or b"").decode("latin-1"))
        refusal = self.load.admit(client, self._unlocked(scope))
        if refusal is not None:
            await self._refuse(tagged, path, *refusal)
            return
        await self._run(scope, receive, tagged, client, path)

    async def _run(self, scope, receive, send, client: str, path: str) -> None:
        started = abandoned = False

        async def guarded(message) -> None:
            nonlocal started
            if abandoned:
                return                       # the 504 below already answered this request
            started = True
            await send(message)

        task = asyncio.ensure_future(self.app(scope, receive, guarded))
        # The slot is the HANDLER's, not the response's: a thread that outlives its 504 (or its
        # client) is still spending the box's CPU, and admitting a replacement would unbound it.
        task.add_done_callback(lambda _t: self.load.release(client))
        try:
            done, _ = await asyncio.wait({task}, timeout=self.load.limits.request_timeout_s)
        except asyncio.CancelledError:
            task.add_done_callback(_retrieve)
            task.cancel()
            raise
        if done or started:
            await task                       # re-raises exactly what the app raised
            return
        abandoned = True
        task.add_done_callback(_retrieve)
        self.load.count("timed_out")
        await self._refuse(send, path, 504, "that read took too long; it is still warming the "
                                            "cache, so a retry is usually fast")

    async def _refuse(self, send, path: str, status: int, reason: str) -> None:
        retry = [(b"retry-after", str(self.load.limits.retry_after_s).encode()),
                 (b"cache-control", b"no-store")]
        if path.startswith("/partials/"):
            # HTMX swallows a non-2xx into a generic error, so the fragment says it (rule 2's shape).
            await _respond(send, 200, f'<p class="error">{reason}</p>', extra=retry,
                           content_type=b"text/html; charset=utf-8")
        elif path.startswith("/api/"):
            await _respond(send, status, json.dumps({"error": reason}), extra=retry,
                           content_type=b"application/json")
        else:
            await _respond(send, status, reason + "\n", extra=retry)


def _retrieve(task) -> None:
    """An abandoned handler's failure has nobody to report to; consume it so asyncio does not
    log "exception was never retrieved" for a request that was already answered."""
    if not task.cancelled():
        task.exception()


async def _respond(send, status: int, body: str, *, extra=(),
                   content_type: bytes = b"text/plain; charset=utf-8") -> None:
    raw = body.encode()
    await send({"type": "http.response.start", "status": status,
                "headers": [(b"content-type", content_type),
                            (b"content-length", str(len(raw)).encode()), *extra]})
    await send({"type": "http.response.body", "body": raw})
