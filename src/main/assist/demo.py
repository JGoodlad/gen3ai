"""The living-room demo: one command starts everything, one page has the buttons.

    scripts/assist_demo.sh            # then open the address it prints, from any computer on the home network

It starts, on this box and nowhere else:

* a private Showdown server (the pinned ``deps/pokemon-showdown``, no accounts), port 9721, started the one way every
  local Showdown server is (``utils.showdown_server``): the home network's computers can reach it, every connection it
  tries to make to another host is refused and written down, and its config, logs and pid file are in ``--dir``
  (default :data:`DEMO_DIR`), which ONE demo holds at a time;
* its client page with three buttons, port 9722: watch the network play, play against it, guess against it;
* the add-on's service (``main.assist``), port 9371;
* one computer opponent per game, made when a button is pressed: ``main.live.client.LiveClient`` with a scripted bot, the
  best model or P*.

Everything is a child or a thread of this process: Ctrl-C stops it all and nothing else. A test game is played before
the address is printed, so a printed address means a working demo.

THE PAGE'S FILES are the public client's own static files (scripts, sprites, sounds), fetched once from
play.pokemonshowdown.com and kept in :data:`CACHE`; a file seen before needs no internet. Nothing is sent there: no
login, no battle, no request but GETs of static files under :data:`STATIC` (this process's own, not the server's).
EVERY such fetch is said in this window, one line naming the file and that it was not on the box, and a line at start
says how many of the page's files are already here.
"""
from __future__ import annotations

import argparse
import asyncio
import hashlib
import itertools
import json
import os
import random
import re
import signal
import sys
import threading
import time
import urllib.error
import urllib.parse
import urllib.request
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from pathlib import Path
from typing import Any, Callable, Dict, List, Optional, Tuple

from utils.paths import repo_path, src_path
from utils.showdown_server import EVERY_ADDRESS, HEADLESS_CONFIG, LocalShowdown, ShowdownServerError

PAGE = src_path("main", "assist", "demo_page")
CACHE = Path.home() / ".cache" / "gen3ai" / "chrome_addon" / "demo_static"
#: The demo's own directory (its Showdown server's config, logs and pid file), unless ``--dir`` names another. One
#: demo holds it at a time: a second one is refused before it reads or writes anything there.
DEMO_DIR = Path.home() / ".cache" / "gen3ai" / "assist_demo"
UPSTREAM = "https://play.pokemonshowdown.com/"
#: The public site's static host, as the demo's log names it.
HOST = urllib.parse.urlsplit(UPSTREAM).hostname
#: The only paths ever fetched or served from the cache: the client's static files.
STATIC = re.compile(r"^(?:js|style|data|sprites|audio|fx|config)/[A-Za-z0-9_./@-]+$|^(?:favicon(?:-\d+)?\.(?:ico|png)|pokemonshowdownbeta(?:@2x)?\.png)$")
TYPES = {".js": "text/javascript", ".css": "text/css", ".json": "application/json", ".png": "image/png", ".gif": "image/gif", ".jpg": "image/jpeg",
         ".mp3": "audio/mpeg", ".ogg": "audio/ogg", ".wav": "audio/wav", ".ico": "image/x-icon", ".svg": "image/svg+xml",
         ".woff": "font/woff", ".woff2": "font/woff2", ".ttf": "font/ttf", ".html": "text/html; charset=utf-8"}
SERVER_PORT, PAGE_PORT = 9721, 9722
#: The oldest add-on that runs on the page: 1.0.0 is not loaded there at all, so the page must say what to do.
ADDON = "1.1.0"
#: Ready-made teams everyone in the demo uses (species; the sets come from the project's own validated pool).
TEAMS = ("Zapdos/Swampert/Metagross/Tyranitar/Snorlax/Salamence", "Swampert/Metagross/Tyranitar/Jolteon/Celebi/Salamence",
         "Zapdos/Metagross/Tyranitar/Swampert/Jirachi/Salamence", "Swampert/Metagross/Gengar/Tyranitar/Jolteon/Salamence")
#: scene -> (who the opponent is, its name on the page, the player's name there)
SCENES = {"watch": ("bot:heuristic2", "Simple Bot", "Our Network"), "play": ("best", "Our Network", "Player"),
          "guess": ("pstar_plateau", "Older Network", "Player")}
MAX_GAMES = 8


def demo_teams() -> List[str]:
    """The packed teams of :data:`TEAMS`, in that order."""
    from utils.team_sources import packed_teams
    by: Dict[str, str] = {}
    for t in packed_teams("pool"):
        mons = [m.split("|") for m in t.split("]")]
        if all(not m[1] for m in mons):             # no nicknames: a beginner reads the species
            by.setdefault("/".join(m[0] for m in mons), t)
    missing = [t for t in TEAMS if t not in by]
    if missing:
        raise SystemExit(f"the demo's teams are not in the team pool any more: {missing}")
    return [by[t] for t in TEAMS]


# -- the opponents ----------------------------------------------------------------------------------------------------
class Opponents:
    """One fresh computer opponent per game, all on one asyncio loop in a thread of its own."""

    def __init__(self, uri: str, policies: Dict[str, Any], teams: List[str], *, think_s: float = 0.0) -> None:
        self.uri, self.policies, self.teams = uri, policies, teams
        self.think_s = think_s
        self.loop = asyncio.new_event_loop()
        self.count = itertools.count(1)
        self.games: Dict[str, "asyncio.Task[Any]"] = {}
        self.results: List[Tuple[str, str]] = []
        self.rng = random.Random()
        self.thread = threading.Thread(target=self.loop.run_forever, daemon=True, name="opponents")
        self.thread.start()

    def _client(self, who: str, name: str) -> Any:
        from main.live.bot_reader import BotPolicy, BotReader
        from main.live.client import ClientConfig, LiveClient
        cfg = ClientConfig(uri=self.uri, username=name, battle_idle_timeout_s=1800.0)
        team = self.rng.choice(self.teams)
        if who.startswith("bot:"):
            return LiveClient(cfg, policy=BotPolicy(), team_fn=lambda: team,
                              reader_factory=lambda: BotReader(who[4:], seed=self.rng.randrange(1 << 30), env=0))
        return LiveClient(cfg, policy=self.policies[who], team_fn=lambda: team)

    async def _host(self, c: Any, name: str) -> None:
        """Accept one challenge, play it out, leave."""
        try:
            r = (await c.accept(None, 1, wait_timeout_s=180.0))[0]
            self.results.append((name, f"{r.winner or 'nobody'} won in {r.turns} turns"))
            print(f"[demo] {name}: {self.results[-1][1]}", flush=True)
        except Exception as exc:  # noqa: BLE001 - one game's failure must not end the demo; it is printed, and a
            #                       reader refusal is recorded as the T28 halt it is
            from main.live.halt import LiveParseHalt, record_halt
            if isinstance(exc, LiveParseHalt):
                record_halt(reason=exc.reason, entry_point="main.assist.demo", battle_id=exc.battle_id,
                            offending_lines=exc.offending_lines, stream=exc.stream, exc=exc)
            print(f"[demo] {name}: {type(exc).__name__}: {str(exc)[:200]}", file=sys.stderr, flush=True)
        finally:
            await c.close()
            self.games.pop(name, None)

    async def _start(self, who: str, label: str) -> str:
        while len(self.games) >= MAX_GAMES:           # abandoned games make room, the oldest first
            name, task = next(iter(self.games.items()))
            task.cancel()
            await asyncio.gather(task, return_exceptions=True)
            self.games.pop(name, None)
        name = f"{label} {next(self.count)}"
        c = self._client(who, name)
        await c.connect()
        self.games[name] = asyncio.ensure_future(self._host(c, name))
        return name

    def start(self, who: str, label: str) -> str:
        """A new opponent, logged in and waiting for a challenge: its name."""
        return asyncio.run_coroutine_threadsafe(self._start(who, label), self.loop).result(60)

    def test_game(self, who_a: str, who_b: str) -> str:
        """One whole game between two of them, so that every part has worked before a person sees it."""
        async def play() -> str:
            b = await self._start(who_b, "Test B")
            a = self._client(who_a, f"Test A {next(self.count)}")
            await a.connect()
            try:
                r = (await a.challenge(b, 1))[0]
            finally:
                await a.close()
            return f"{r.turns} turns, {r.decisions} decisions"
        return asyncio.run_coroutine_threadsafe(play(), self.loop).result(300)

    def close(self) -> None:
        async def stop() -> None:
            tasks = list(self.games.values())
            for t in tasks:
                t.cancel()
            await asyncio.gather(*tasks, return_exceptions=True)
        try:
            asyncio.run_coroutine_threadsafe(stop(), self.loop).result(15)
        except Exception as exc:  # noqa: BLE001
            print(f"[demo] stopping the opponents: {exc}", file=sys.stderr)
        self.loop.call_soon_threadsafe(self.loop.stop)
        self.thread.join(5)


# -- the page ---------------------------------------------------------------------------------------------------------
class StaticFiles:
    """The public client's static files, kept on disk. A cached file is found by the hash of its path, so no request
    names a file on this box."""

    def __init__(self, root: Path = CACHE, fetch: Optional[Callable[[str], bytes]] = None,
                 say: Optional[Callable[[str], None]] = None) -> None:
        self.root = root
        self.fetch = fetch or self._fetch
        self.say = say or (lambda text: print(f"[demo] {text}", flush=True))
        self.missing: Dict[str, float] = {}
        self.fetched = 0

    def _file(self, path: str) -> Path:
        return self.root / hashlib.sha256(path.encode()).hexdigest()

    def has(self, path: str) -> bool:
        """Is this file on the box already (no fetch either way)?"""
        return self._file(path).exists()

    def report(self, names: List[str]) -> str:
        """The line said at start: how many of the page's files are here, and what happens to one that is not."""
        here = sum(self.has(n) for n in names)
        return (f"the page's files: {here} of the {len(names)} it names are on this box already; one that is missing, now "
                f"or when a browser asks for it, is fetched from {HOST} (its static files, nothing else) and named here")

    @staticmethod
    def _fetch(path: str) -> bytes:
        req = urllib.request.Request(UPSTREAM + path, headers={"User-Agent": "Mozilla/5.0"})
        with urllib.request.urlopen(req, timeout=15) as r:  # noqa: S310 - a constant https host
            return bytes(r.read())

    def get(self, path: str) -> Optional[bytes]:
        if path != "" and (not STATIC.match(path) or ".." in path):
            return None
        f = self._file(path)
        if f.exists():
            return f.read_bytes()
        if time.monotonic() - self.missing.get(path, -1e9) < 60:
            return None
        name = path or "the client's page (/)"
        try:
            data = self.fetch(path)
        except (OSError, urllib.error.URLError, ValueError) as exc:
            self.missing[path] = time.monotonic()
            self.say(f"cache miss: {name} is not on this box, and {HOST} did not give it ({type(exc).__name__}: {str(exc)[:80]})")
            return None
        self.say(f"cache miss: {name} was not on this box; fetched from {HOST} ({len(data):,} bytes) and kept")
        self.root.mkdir(parents=True, exist_ok=True)
        tmp = f.with_name(f"{f.name}.{threading.get_ident()}.tmp")
        tmp.write_bytes(data)
        os.replace(tmp, f)
        self.fetched += 1
        return data


def build_page(public: str, server_port: int) -> str:
    """The public client's own page, pointed at this box: its files from ``/ps/``, its server the private one, and
    without the analytics, the adverts and the login service."""
    page = re.sub(r"<!-- Google Analytics -->.*?<!-- End Google Analytics -->", "", public, flags=re.S)
    page = re.sub(r"<script[^>]*clean-cookies[^>]*></script>", "", page)
    page = re.sub(r"(?:https?:)?//play\.pokemonshowdown\.com/", "/ps/", page)
    page = page.replace('href="/manifest.json"', 'href="#"')
    config = re.search(r'<script src="/ps/config/config\.js[^"]*"></script>', page)
    app = re.search(r"<script>(?:(?!</script>).)*new App\(\)", page, flags=re.S)
    if config is None or app is None:
        raise SystemExit("the public client's page has changed shape: the demo page cannot be built from it")
    ours = f"<script>window.GEN3AI_DEMO = {json.dumps({'server_port': server_port, 'addon': ADDON})};</script><script src=\"/demo/config.js\"></script>"
    page = page.replace(app.group(0), '<script src="/demo/client.js"></script>\n' + app.group(0), 1)
    page = page.replace(config.group(0), config.group(0) + ours, 1)
    return page + '\n<link rel="stylesheet" href="/demo/demo.css"><script src="/demo/demo.js"></script>\n'


def page_handler(files: StaticFiles, index: Callable[[], str], new_game: Callable[[str], Dict[str, Any]]) -> type:
    ours = {p.name: p for p in PAGE.iterdir() if p.is_file()}

    class Handler(BaseHTTPRequestHandler):
        protocol_version = "HTTP/1.1"
        timeout = 60
        server_version, sys_version = "gen3ai-demo", ""

        def log_message(self, fmt: str, *args: Any) -> None:
            pass

        def _send(self, status: int, body: bytes, kind: str, keep: bool = False) -> None:
            self.send_response(status)
            self.send_header("Content-Type", kind)
            self.send_header("Content-Length", str(len(body)))
            self.send_header("Cache-Control", "max-age=86400" if keep else "no-store")
            self.end_headers()
            self.wfile.write(body)

        def do_GET(self) -> None:
            path = urllib.parse.unquote(urllib.parse.urlsplit(self.path).path)
            if path.startswith("/ps/"):
                name = path[4:]
                data = files.get(name)
                if data is None:
                    self._send(404, b"", "text/plain")
                else:
                    ext = os.path.splitext(name)[1]
                    if ext in (".js", ".css"):           # a few of them name the public site outright
                        data = data.replace(UPSTREAM.encode(), b"/ps/")
                    self._send(200, data, TYPES.get(ext, "application/octet-stream"), keep=True)
            elif path.startswith("/demo/") and path[6:] in ours:
                f = ours[path[6:]]
                self._send(200, f.read_bytes(), TYPES[f.suffix])
            elif path == "/" or path.startswith("/battle-"):
                self._send(200, index().encode(), TYPES[".html"])
            else:
                self._send(404, b"", "text/plain")

        def do_POST(self) -> None:
            self.rfile.read(min(int(self.headers.get("Content-Length") or 0), 10000))
            m = re.fullmatch(r"/demo/new/([a-z]+)", self.path)
            if m is None or m.group(1) not in SCENES:
                self._send(404, b"{}", "application/json")      # the client's login calls end here
                return
            try:
                self._send(200, json.dumps(new_game(m.group(1))).encode(), "application/json")
            except Exception as exc:  # noqa: BLE001 - said on the page and in this window
                print(f"[demo] could not start a game: {type(exc).__name__}: {exc}", file=sys.stderr, flush=True)
                self._send(500, json.dumps({"error": f"{type(exc).__name__}: {exc}"}).encode(), "application/json")

    return Handler


class PageServer(ThreadingHTTPServer):
    daemon_threads = True
    request_queue_size = 64

    def handle_error(self, request: Any, client_address: Any) -> None:
        if not isinstance(sys.exc_info()[1], (ConnectionError, TimeoutError)):      # a tab that closed is not an error
            super().handle_error(request, client_address)


def demo_server(directory: Path, port: int = SERVER_PORT) -> LocalShowdown:
    """The demo's Showdown server, not started: the pin, on every address of this box (other computers open the page
    and their browsers dial it), with the room lines the demo has always had. Its state is ``<directory>/showdown``."""
    return LocalShowdown(repo_path("deps", "pokemon-showdown"), port, directory / "showdown", bind=EVERY_ADDRESS,
                         config=HEADLESS_CONFIG)


def claim_directory(directory: Path) -> LocalShowdown:
    """Take ``directory`` for this demo, or exit: a demo that is running keeps it, and a second one is refused before it
    reads the pid file there. Then stop the server an earlier demo of this directory left behind, if its window was
    killed outright. Returns the server, not started."""
    try:
        server = demo_server(directory)
        server.claim()
        if server.reap_left_over():
            print("[demo] stopped the server an earlier demo left behind", flush=True)
    except ShowdownServerError as exc:
        raise SystemExit(f"{exc}\n(a second demo needs its own --dir)") from exc
    return server


# -- the command ------------------------------------------------------------------------------------------------------
def main(argv: Optional[List[str]] = None) -> int:
    ap = argparse.ArgumentParser(prog="scripts/assist_demo.sh", description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--port", type=int, default=None, help="the add-on service's port (default 9371)")
    ap.add_argument("--dir", default=str(DEMO_DIR), help="this demo's own directory: its Showdown server's config, logs and pid file "
                    "(default %(default)s). One demo holds a directory at a time")
    a = ap.parse_args(argv)
    os.environ["CUDA_VISIBLE_DEVICES"] = ""
    from main.assist.__main__ import keep_off_the_trainer, lan_address
    cores = keep_off_the_trainer()               # before anything is started: children and threads inherit it
    if cores:
        print(f"[demo] a training run is live: the demo stays on cores {cores}", flush=True)
    from main.assist.catalogue import load_catalogue
    from main.assist.service import DEFAULT_PORT, EXTENSION_ID, AssistServer, Service, load_token, own_hosts
    from main.live.halt import refuse_if_halted
    from main.live.policy import ModelPolicy
    from main.live.reader import live_reader_argv
    from main.live.bot_reader import bot_reader_argv
    from utils.ports import bindable
    port = a.port or DEFAULT_PORT
    refuse_if_halted("main.assist.demo")
    ip = lan_address()
    if ip is None:
        raise SystemExit("this box has no network address, so no other computer could open the demo")
    server = claim_directory(Path(a.dir).expanduser())
    for p, what in ((SERVER_PORT, "the private Showdown server"), (PAGE_PORT, "the page"), (port, "the add-on's service (is scripts/assist.sh running? stop it: the demo starts its own)")):
        if not bindable(p):
            raise SystemExit(f"port {p} is taken, and it is needed for {what}")

    stops: List[Tuple[str, Callable[[], None]]] = []

    def stopping(signum: int, frame: object) -> None:
        raise KeyboardInterrupt
    for sig in (signal.SIGTERM, signal.SIGINT, signal.SIGHUP):          # Ctrl-C, a kill, or the window being closed
        signal.signal(sig, stopping)
    say = lambda t: print(f"[demo] {t}", flush=True)                       # noqa: E731
    try:
        say("1/6 loading the models")
        best, models = load_catalogue()
        by = {m.id: m for m in models}
        policies = {"best": ModelPolicy(str(by[best].path)), "pstar_plateau": ModelPolicy(str(by["pstar_plateau"].path))}
        live_reader_argv(), bot_reader_argv()                              # built now if they are not
        teams = demo_teams()
        say("2/6 starting the private Showdown server")
        stops.append(("the Showdown server", server.stop))
        server.start()
        say("3/6 starting the add-on's service")
        svc = Service(best, models, private_ports=(SERVER_PORT,), own_hosts=own_hosts(ip))
        svc.engine.readout(best)
        for h in ("127.0.0.1", ip):
            srv = AssistServer(svc, host=h, port=port, token=load_token(), origin=f"chrome-extension://{EXTENSION_ID}")
            threading.Thread(target=srv.serve_forever, daemon=True).start()
            stops.append((f"the service on {h}", srv.stop))
        say("4/6 preparing the page")
        files = StaticFiles()
        had_page = files.has("")
        public = files.get("")
        if public is None:
            raise SystemExit("the page's files are not on this box yet and play.pokemonshowdown.com did not answer: the first start needs the internet")
        text = build_page(public.decode(), SERVER_PORT)
        need = re.findall(r'(?:src|href)="/ps/([^"?]+)', text)
        say("    " + files.report(sorted(set(need))) + ("" if had_page else " (the page itself was fetched just now)"))
        absent = [n for n in need if files.get(n) is None and STATIC.match(n) and n != "js/lib/ps-polyfill.js"]
        if absent:
            raise SystemExit(f"the page needs {absent[:4]}, which are not on this box, and play.pokemonshowdown.com did not give them")
        say("5/6 playing a test game")
        opp = Opponents(server.uri, policies, teams)
        stops.append(("the opponents", opp.close))
        t = time.monotonic()
        say(f"    our network against the simple bot: {opp.test_game('best', 'bot:heuristic2')}, {time.monotonic() - t:.0f} s")

        def new_game(scene: str) -> Dict[str, Any]:
            who, label, me = SCENES[scene]
            return {"scene": scene, "opponent": opp.start(who, label), "me": f"{me} {next(opp.count)}", "team": random.choice(teams) if scene == "watch" else teams[0]}
        page = PageServer((ip, PAGE_PORT), page_handler(files, lambda: text, new_game))
        threading.Thread(target=page.serve_forever, daemon=True).start()

        def stop_page() -> None:
            page.shutdown()
            page.server_close()
        stops.append(("the page", stop_page))
        say("6/6 checking the page")
        with urllib.request.urlopen(f"http://{ip}:{PAGE_PORT}/", timeout=10) as r:  # noqa: S310
            if b"GEN3AI_DEMO" not in r.read():
                raise SystemExit("the page did not come back as it should")
        print(f"\n  READY. On any computer on the home network, open in Chrome:\n\n      http://{ip}:{PAGE_PORT}/\n\n"
              "  Press one of the three buttons there. For WATCH, then press Autoplay in the dark panel on the right.\n"
              f"  The add-on's settings must hold this address: http://{ip}:{port}  (token: scripts/assist.sh token)\n"
              "  Leave this window open. Ctrl-C here ends the demo.\n", flush=True)
        while True:
            if server.proc is None or server.proc.poll() is not None:
                raise SystemExit("the Showdown server stopped by itself: start the demo again")
            time.sleep(1)
    except KeyboardInterrupt:
        print(flush=True)
        return 0
    finally:
        for what, stop in reversed(stops):
            try:
                stop()
            except Exception as exc:  # noqa: BLE001 - keep stopping the others
                print(f"[demo] stopping {what}: {exc}", file=sys.stderr)
        if stops:
            refused = server.refusals()
            say(f"stopped everything it started. The Showdown server tried {len(refused)} connections to other hosts; "
                f"each was refused ({server.guard_log}).")


if __name__ == "__main__":
    sys.exit(main())
