"""Admission control: the work is bounded and everything past the bound is refused at once.

The incident these pin (2026-12-20, `designs/prober/web_service.md` section 10): a crawler's
requests queued without bound behind the worker threads, each holding a socket and possibly a
`ProbeSession`, until the process ran out of file descriptors. Each test below was shown to fail
with its fix reverted (the middleware removed from `create_app`, or the named bound lifted).
"""

from __future__ import annotations

import asyncio
import glob
import os
import re
import shutil
import threading
import weakref

import httpx
import pytest

from main.prober.session import ProbeSession
from main.prober.web import fixture_run
from main.prober.web.__main__ import DEFAULT_RATE_PER_MIN, build_parser, limits_from_args
from main.prober.web.admission import (ROBOTS_TXT, Admission, Limits, LoadState, client_key,
                                       robots_value)
from main.prober.web.app import _MAX_CACHED_SESSIONS, create_app
from utils.contention import scale_timeout

_TEMPLATES = os.path.join(os.path.dirname(os.path.abspath(__file__)), "templates")


# -- a harness: one ASGI request against the middleware, no server, no threads ------------------

class Gate:
    """An ASGI app that holds every request until `release` is set, counting what is inside."""

    def __init__(self, passthrough=()) -> None:
        self.release = asyncio.Event()
        self.passthrough = passthrough
        self.inside = self.peak = self.finished = 0

    async def __call__(self, scope, receive, send) -> None:
        self.inside += 1
        self.peak = max(self.peak, self.inside)
        try:
            if scope["path"] not in self.passthrough:
                await self.release.wait()
            await send({"type": "http.response.start", "status": 200, "headers": []})
            await send({"type": "http.response.body", "body": b"ok"})
        finally:
            self.inside -= 1
            self.finished += 1


async def call(mw, path="/game", *, peer="127.0.0.1", ip=None, query=b"", cookie=None):
    headers = []
    if ip:
        headers.append((b"cf-connecting-ip", ip.encode()))
    if cookie:
        headers.append((b"cookie", cookie.encode()))
    scope = {"type": "http", "method": "GET", "path": path, "query_string": query,
             "headers": headers, "client": (peer, 40000)}
    sent = []

    async def receive():
        await asyncio.Event().wait()

    async def send(message):
        sent.append(message)

    await mw(scope, receive, send)
    head = {k.decode(): v.decode() for k, v in sent[0]["headers"]}
    return sent[0]["status"], head, b"".join(m.get("body", b"") for m in sent[1:])


async def _settle(predicate, what: str) -> None:
    """Yield to the loop until `predicate()`; the bound only names a wedge, it decides nothing."""
    deadline = asyncio.get_running_loop().time() + scale_timeout(20)
    while not predicate():
        assert asyncio.get_running_loop().time() < deadline, f"never reached: {what}"
        await asyncio.sleep(0.005)


def _mw(app, **limits):
    load = LoadState(Limits(**limits))
    return Admission(app, load=load), load


# -- the bound, and the refusal -----------------------------------------------------------------

async def test_work_past_the_bound_is_refused_at_once_and_never_queued():
    gate = Gate()
    mw, load = _mw(gate, max_inflight=3, per_client_inflight=3)
    held = [asyncio.ensure_future(call(mw, ip=f"198.51.100.{i}")) for i in range(3)]
    await _settle(lambda: gate.inside == 3, "three requests inside the app")

    # Twenty more arrive while every slot is held. Each is answered NOW (the await returns with
    # the three still blocked), and none of them ever enters the app.
    refused = [await call(mw, ip=f"203.0.113.{i}") for i in range(20)]
    assert {status for status, _, _ in refused} == {503}
    assert all(head["retry-after"] == "30" for _, head, _ in refused)
    assert gate.peak == 3 and gate.inside == 3, "a refused request must not reach a handler"
    assert load.snapshot()["refused_busy"] == 20 and load.snapshot()["inflight"] == 3

    gate.release.set()
    assert [status for status, _, _ in await asyncio.gather(*held)] == [200, 200, 200]
    await _settle(lambda: load.inflight == 0, "every slot released")
    assert (await call(mw, ip="203.0.113.1"))[0] == 200, "a slot freed is a slot usable"


async def test_health_static_and_robots_are_never_counted_or_refused():
    free = ("/api/health", "/static/app.css", "/login")
    gate = Gate(passthrough=free)
    mw, load = _mw(gate, max_inflight=1)
    held = asyncio.ensure_future(call(mw))
    await _settle(lambda: gate.inside == 1, "the one slot is taken")
    for path in free:                        # answered while the only slot is held
        assert (await call(mw, path))[0] == 200, path
    status, head, body = await call(mw, "/robots.txt")
    assert status == 200 and body.decode() == ROBOTS_TXT
    assert (await call(mw, "/game"))[0] == 503 and gate.inside == 1
    gate.release.set()
    await held
    assert load.snapshot()["admitted"] == 1, "only the costly request took a slot"


async def test_one_client_cannot_hold_every_slot():
    gate = Gate()
    mw, load = _mw(gate, max_inflight=4, per_client_inflight=2)
    held = [asyncio.ensure_future(call(mw, ip="198.51.100.7")) for _ in range(2)]
    await _settle(lambda: gate.inside == 2, "the client's two requests are inside")
    status, head, _ = await call(mw, ip="198.51.100.7")
    assert status == 429 and head["retry-after"] == "30"
    other = asyncio.ensure_future(call(mw, ip="198.51.100.8"))
    await _settle(lambda: gate.inside == 3, "another client still gets in")
    gate.release.set()
    await asyncio.gather(*held, other)
    assert load.snapshot()["refused_client"] == 1


async def test_the_per_client_rate_is_a_token_bucket_that_refills():
    now = [0.0]
    gate = Gate()
    gate.release.set()
    load = LoadState(Limits(rate_per_min=60.0, burst=5), clock=lambda: now[0])
    mw = Admission(gate, load=load)
    statuses = [(await call(mw, ip="198.51.100.9"))[0] for _ in range(8)]
    assert statuses == [200] * 5 + [429] * 3, "the burst, then refusals"
    assert (await call(mw, ip="198.51.100.10"))[0] == 200, "another address has its own bucket"
    now[0] += 2.0                            # 60 a minute = one a second
    assert [(await call(mw, ip="198.51.100.9"))[0] for _ in range(3)] == [200, 200, 429]
    assert load.snapshot()["refused_rate"] == 4


def test_the_forwarding_header_is_believed_only_from_the_tunnel():
    assert client_key("127.0.0.1", "203.0.113.5") == "203.0.113.5"
    assert client_key("127.0.0.1", None) == "127.0.0.1"
    # From anywhere else the header is a string the client typed: rotating it must not mint
    # fresh identities (and so fresh buckets).
    assert {client_key("192.0.2.44", f"203.0.113.{i}") for i in range(50)} == {"192.0.2.44"}


async def test_rotating_a_spoofed_header_does_not_escape_the_rate():
    gate = Gate()
    gate.release.set()
    load = LoadState(Limits(rate_per_min=60.0, burst=3), clock=lambda: 0.0)
    mw = Admission(gate, load=load)
    statuses = [(await call(mw, peer="192.0.2.44", ip=f"203.0.113.{i}"))[0] for i in range(6)]
    assert statuses == [200] * 3 + [429] * 3


async def test_an_unlocked_visitor_keeps_slots_a_crawler_cannot_take():
    gate = Gate()
    load = LoadState(Limits(max_inflight=2, unlocked_extra=2, per_client_inflight=1,
                            rate_per_min=60.0, burst=1), clock=lambda: 0.0)
    mw = Admission(gate, load=load, unlocked=lambda scope: any(k == b"cookie" for k, _ in scope["headers"]))
    anon = [asyncio.ensure_future(call(mw, ip=f"198.51.100.{i}")) for i in range(2)]
    await _settle(lambda: gate.inside == 2, "the anonymous slots are full")
    assert (await call(mw, ip="198.51.100.50"))[0] == 503
    # The owner, holding the cookie: past the anonymous bound, and under no per-client limits.
    owner = [asyncio.ensure_future(call(mw, ip="198.51.100.99", cookie="k=v")) for _ in range(2)]
    await _settle(lambda: gate.inside == 4, "both reserved slots are usable")
    assert (await call(mw, ip="198.51.100.99", cookie="k=v"))[0] == 503, "the hard total still binds"
    gate.release.set()
    await asyncio.gather(*anon, *owner)


async def test_a_slow_handler_is_answered_504_and_keeps_its_slot_until_it_returns():
    gate = Gate()
    mw, load = _mw(gate, max_inflight=1, request_timeout_s=0.05)
    status, head, body = await call(mw)
    assert status == 504 and head["retry-after"] == "30" and gate.inside == 1
    # The handler is still running (a thread cannot be cancelled), so the slot is still taken:
    # freeing it at the 504 would let a crawler stack unbounded work behind timed-out requests.
    assert load.snapshot() | {"inflight": 1, "timed_out": 1} == load.snapshot()
    assert (await call(mw))[0] == 503
    gate.release.set()                       # the abandoned handler finishes; its late send is dropped
    await _settle(lambda: load.inflight == 0, "the slot is released when the handler returns")
    assert gate.finished == 1 and (await call(mw))[0] == 200


async def test_a_refused_htmx_fragment_is_a_200_the_page_can_show():
    gate = Gate()
    mw, _ = _mw(gate, max_inflight=1)
    held = asyncio.ensure_future(call(mw))
    await _settle(lambda: gate.inside == 1, "the slot is taken")
    status, head, body = await call(mw, "/partials/game/model")
    assert status == 200 and b"busy" in body and head["content-type"].startswith("text/html")
    status, head, body = await call(mw, "/api/run")
    assert status == 503 and head["content-type"] == "application/json" and b'"error"' in body
    gate.release.set()
    await held


def test_the_client_table_is_bounded():
    load = LoadState(Limits(max_clients=50))
    for i in range(5000):
        assert load.admit(f"c{i}", False) is None
        load.release(f"c{i}")
    assert load.snapshot()["clients_tracked"] <= 50
    # A table smaller than the work in flight must not evict the row being admitted: its
    # per-client count would then be kept on a row nothing can find again.
    tiny = LoadState(Limits(max_clients=1, per_client_inflight=1))
    assert tiny.admit("a", False) is None and tiny.admit("b", False) is None
    assert tiny.admit("b", False) == (429, "too many requests in flight from this address; retry shortly")
    tiny.release("a")
    tiny.release("b")
    assert tiny.admit("b", False) is None and tiny.snapshot()["inflight"] == 1


def test_the_served_instance_runs_with_the_per_client_rate_on():
    """`create_app`'s default has no rate (a suite fires hundreds of requests from one address);
    the service's must, or the deployed bound is only the global one."""
    limits = limits_from_args(build_parser().parse_args(["models"]))
    assert limits.rate_per_min == DEFAULT_RATE_PER_MIN and limits.rate_per_min > 0
    assert limits.max_inflight == Limits().max_inflight and limits.request_timeout_s
    assert limits_from_args(build_parser().parse_args(["models", "--rate-per-min", "0"])).rate_per_min is None


# -- through the real app: worker threads, the session cache, health ------------------------------

@pytest.fixture(scope="module")
def models_root(tmp_path_factory):
    """Twelve runs under one models root: more than the session LRU plus the admission bound."""
    base = tmp_path_factory.mktemp("admission")
    one = fixture_run.build(str(base / "src"))
    root = base / "models"
    root.mkdir()
    for i in range(12):
        shutil.copytree(one, root / f"run_{i:02d}")
    return str(root)


async def test_a_run_walking_burst_is_shed_and_pins_a_bounded_number_of_sessions(
        models_root, monkeypatch):
    """The incident's shape: concurrent requests, each for a different run, each slow.

    Reverted (no middleware) all twelve run at once on worker threads: twelve sessions alive
    (nine of them already evicted from the LRU but pinned by the request reading them), and the
    eight that should have been refused wait behind `hold` instead of answering."""
    alive: "weakref.WeakSet[ProbeSession]" = weakref.WeakSet()
    hold = threading.Event()
    init = ProbeSession.__init__

    def counted_init(self, *a, **k):
        init(self, *a, **k)
        alive.add(self)

    def slow_summary(self):
        hold.wait(scale_timeout(60))
        return {"steps": [], "totals": {}}

    monkeypatch.setattr(ProbeSession, "__init__", counted_init)
    monkeypatch.setattr(ProbeSession, "run_summary", slow_summary)
    app = create_app(models_root)
    limits = app.state.load.limits
    bound = _MAX_CACHED_SESSIONS + limits.max_inflight + limits.unlocked_extra
    try:
        async with httpx.AsyncClient(transport=httpx.ASGITransport(app=app),
                                     base_url="http://prober.test") as http:
            tasks = [asyncio.ensure_future(http.get(
                "/", params={"run": f"run_{i:02d}"},
                headers={"cf-connecting-ip": f"198.51.100.{i}"})) for i in range(12)]
            await _settle(lambda: sum(t.done() for t in tasks) == 12 - limits.max_inflight
                          and app.state.load.inflight == limits.max_inflight,
                          "the burst past the bound is answered while the admitted four still run")
            refused = [t.result() for t in tasks if t.done()]
            assert {r.status_code for r in refused} == {503}
            assert all(r.headers["retry-after"] for r in refused)
            assert len(alive) <= bound, f"{len(alive)} sessions alive; the bound is {bound}"

            # Health is answered while every slot is held, and says so.
            health = await http.get("/api/health")
            assert health.status_code == 200
            assert health.json()["load"]["inflight"] == limits.max_inflight
            assert health.json()["load"]["refused_busy"] == 12 - limits.max_inflight
            hold.set()
            done = await asyncio.gather(*tasks)
            assert sorted(r.status_code for r in done) == [200] * limits.max_inflight + [503] * 8
    finally:
        hold.set()


async def test_the_password_cookie_and_open_mode_lift_the_per_client_rate(models_root):
    """The owner reading through the tunnel, and a laptop started with `--open`, are not crawlers."""
    tight = Limits(rate_per_min=60.0, burst=2)

    async def statuses(app, cookies=None) -> list:
        async with httpx.AsyncClient(transport=httpx.ASGITransport(app=app), cookies=cookies,
                                     base_url="http://prober.test") as http:
            return [(await http.get("/battles", headers={"cf-connecting-ip": "198.51.100.3"})
                     ).status_code for _ in range(5)]

    locked = create_app(models_root, password="test-only-password", limits=tight)
    assert await statuses(locked) == [200, 200, 429, 429, 429], "anonymous: the burst, then refused"
    async with httpx.AsyncClient(transport=httpx.ASGITransport(app=locked),
                                 base_url="http://prober.test") as http:
        login = await http.post("/login", data={"password": "test-only-password", "next": "/"})
        assert login.status_code == 303
        cookies = dict(login.cookies)
    assert await statuses(create_app(models_root, password="test-only-password", limits=tight,
                                     cookie_key_file=None), cookies=None) == [200, 200, 429, 429, 429]
    assert await statuses(locked, cookies=cookies) == [200] * 5, "the cookie lifts it"
    assert await statuses(create_app(models_root, open_access=True, limits=tight)) == [200] * 5


# -- the crawler policy ---------------------------------------------------------------------------

def _allowed(path: str) -> bool:
    """RFC 9309 over `ROBOTS_TXT`: the longest matching rule wins; `$` anchors the end."""
    best = (-1, True)
    for line in ROBOTS_TXT.splitlines():
        kind, _, pattern = line.partition(":")
        kind, pattern = kind.strip().lower(), pattern.strip()
        if kind not in ("allow", "disallow") or not pattern:
            continue
        rx = re.escape(pattern).replace(r"\$", "$") if pattern.endswith("$") else re.escape(pattern)
        if re.match(rx, path):
            best = max(best, (len(pattern), kind == "allow"))
    return best[1]


def test_robots_txt_allows_the_homepage_and_nothing_that_computes():
    assert "User-agent: *" in ROBOTS_TXT
    assert _allowed("/") and _allowed("/static/app.css")
    for path in ("/game", "/game?run=a&battle=b&inv=3&view=truth", "/analyze?run=a", "/scan",
                 "/triage", "/battles", "/falsify", "/calibration", "/api/run", "/api/health",
                 "/partials/scan", "/?run=rb_x35_c0_s3501", "/?all_runs=1", "/login", "/battle"):
        assert not _allowed(path), path


def test_only_the_bare_homepage_may_be_indexed_and_no_page_is_followed():
    assert robots_value("/", b"") == "nofollow"
    for path, query in (("/", b"run=x"), ("/", b"all_runs=1"), ("/game", b""), ("/analyze", b"inv=2"),
                        ("/api/health", b""), ("/partials/scan", b""), ("/login", b""), ("/nope", b"")):
        assert robots_value(path, query) == "noindex, nofollow", (path, query)
    assert robots_value("/static/app.css", b"") is None


async def test_responses_carry_the_robots_header_including_refusals_and_errors(models_root):
    app = create_app(models_root, limits=Limits(max_inflight=0, unlocked_extra=0))
    async with httpx.AsyncClient(transport=httpx.ASGITransport(app=app),
                                 base_url="http://prober.test") as http:
        robots = await http.get("/robots.txt")
        assert robots.status_code == 200 and robots.text == ROBOTS_TXT
        assert robots.headers["content-type"].startswith("text/plain")
        refused = await http.get("/game")                      # no slots at all: every costly GET
        assert refused.status_code == 503 and refused.headers["x-robots-tag"] == "noindex, nofollow"
        assert (await http.get("/api/health")).headers["x-robots-tag"] == "noindex, nofollow"
        assert (await http.get("/login")).headers["x-robots-tag"] == "noindex, nofollow"
        assert "x-robots-tag" not in (await http.get("/static/app.css")).headers
    app = create_app(models_root)
    async with httpx.AsyncClient(transport=httpx.ASGITransport(app=app),
                                 base_url="http://prober.test") as http:
        home = await http.get("/")
        assert home.status_code == 200 and home.headers["x-robots-tag"] == "nofollow"
        assert '<meta name="robots" content="index, nofollow">' in home.text
        game = await http.get("/game")
        assert game.status_code == 200 and game.headers["x-robots-tag"] == "noindex, nofollow"
        assert '<meta name="robots" content="noindex, nofollow">' in game.text
        assert (await http.get("/nope")).headers["x-robots-tag"] == "noindex, nofollow"


def test_every_internal_link_in_a_template_is_nofollow():
    """The fan-out a crawler walked was ordinary `<a href>` links (every decision, three views, every
    run). A page-level directive covers them; `rel` says it on the link itself, for a crawler that
    reads only that. Derived from the templates, so a new link is covered at once."""
    missing = []
    for path in sorted(glob.glob(os.path.join(_TEMPLATES, "**", "*.html"), recursive=True)):
        text = open(path).read()
        for tag in re.findall(r"<a\s[^>]*?href=(?:\"[^\"]*\"|'[^']*')[^>]*>", text, flags=re.S):
            href = re.search(r"href=[\"']([^\"']*)", tag).group(1)
            if href.startswith("#"):
                continue                                   # a jump within the page fetches nothing
            if not re.search(r"rel=\"[^\"]*nofollow", tag):
                missing.append(f"{os.path.relpath(path, _TEMPLATES)}: {tag[:90]}")
    assert not missing, "internal links without rel=nofollow:\n" + "\n".join(missing)
