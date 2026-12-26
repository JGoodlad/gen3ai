"""The demo's page and files: what it serves, what it fetches, and that nothing on the page points at the public server."""
from __future__ import annotations

import http.client
import json
import re
import threading
from typing import Any, Dict, List

import pytest

from main.assist import demo as D
from main.assist import service as S

PUBLIC = '''<!DOCTYPE html><link rel="stylesheet" href="//play.pokemonshowdown.com/style/battle.css?1">
<!-- Google Analytics --><script>ga('create','UA');</script><!-- End Google Analytics -->
<script src="//play.pokemonshowdown.com/config/config.js?d0"></script>
<script src="//play.pokemonshowdown.com/js/oldclient/client.js?f1"></script>
<script>
	var app;
	app = new App();
</script>
<script src="//play.pokemonshowdown.com/js/oldclient/clean-cookies.php" async></script>'''


def test_the_page_points_at_this_box_and_nowhere_else():
    page = D.build_page(PUBLIC, 9721)
    assert "play.pokemonshowdown.com" not in page and "ga('create'" not in page and "clean-cookies" not in page
    order = [page.index(x) for x in ("/ps/config/config.js", "GEN3AI_DEMO", "/demo/config.js", "client.js?f1", "/demo/client.js", "new App()", "/demo/demo.js")]
    assert order == sorted(order)
    for gone in ("new App()", "config/config.js"):
        with pytest.raises(SystemExit, match="changed shape"):
            D.build_page(PUBLIC.replace(gone, "x"), 9721)


def test_the_page_says_which_addon_it_needs_and_the_built_one_is_new_enough():
    page = D.build_page(PUBLIC, 9721)
    assert f'"addon": "{D.ADDON}"' in page
    built = json.loads((D.src_path("main", "assist", "extension", "manifest.json")).read_text())["version"]
    assert [int(x) for x in built.split(".")] >= [int(x) for x in D.ADDON.split(".")]


def test_the_demo_stays_off_the_trainers_cores_while_a_run_is_live(monkeypatch):
    from main.assist import __main__ as M
    from utils import core_split
    pinned: List[Any] = []
    monkeypatch.setattr(M.os, "sched_getaffinity", lambda pid: set(range(16)))
    monkeypatch.setattr(M.os, "sched_setaffinity", lambda pid, ids: pinned.append((pid, sorted(ids))))
    monkeypatch.setattr(core_split, "live_trainers", lambda proc="/proc": {})
    assert M.keep_off_the_trainer() is None and pinned == []
    monkeypatch.setattr(core_split, "live_trainers", lambda proc="/proc": {123: "train"})
    want = [c for c in core_split.agent_cpu_ids() if c < 16]
    assert M.keep_off_the_trainer() == core_split.format_cpus(want) and pinned == [(0, want)]


def test_our_own_page_files_name_no_public_server():
    for f in D.PAGE.iterdir():
        assert not re.search(r"psim\.us|pokemonshowdown\.com|https?://", f.read_text()), f.name


def test_only_the_clients_static_files_are_fetched_and_each_once(tmp_path):
    asked: List[str] = []

    def fetch(path: str) -> bytes:
        asked.append(path)
        if path.endswith("gone.png"):
            raise OSError("404")
        return b"data:" + path.encode()
    s = D.StaticFiles(tmp_path / "c", fetch)
    assert s.get("sprites/gen3/zapdos.png") == b"data:sprites/gen3/zapdos.png" == s.get("sprites/gen3/zapdos.png")
    assert asked == ["sprites/gen3/zapdos.png"]
    assert s.get("sprites/gone.png") is None is s.get("sprites/gone.png")
    assert asked.count("sprites/gone.png") == 1, "a missing file is not asked for on every turn"
    for bad in ("../../etc/passwd", "sprites/../../x", "/etc/passwd", "action.php", "~~showdown/action.php", "api/login", "js/a b", "sprites//..//x"):
        assert s.get(bad) is None, bad
    assert len(asked) == 2 and all(re.fullmatch(r"[0-9a-f]{64}", p.name) for p in (tmp_path / "c").iterdir())


def test_a_fetch_from_the_public_site_is_said_each_time_and_a_file_on_the_box_says_nothing(tmp_path):
    """The demo's own GETs of the public client's static files are the one thing it still asks another host for: each
    is one line naming the file and that it was a cache miss; a cached file, and a miss asked again inside the minute,
    say nothing. The fetch is a stub: no network."""
    said: List[str] = []

    def fetch(path: str) -> bytes:
        if path.endswith("gone.png"):
            raise OSError("HTTP Error 404")
        return b"12345" * 300
    s = D.StaticFiles(tmp_path / "c", fetch, say=said.append)
    assert s.get("js/client.js") is not None
    assert said == ["cache miss: js/client.js was not on this box; fetched from play.pokemonshowdown.com (1,500 bytes) and kept"]
    assert s.get("js/client.js") is not None and D.StaticFiles(tmp_path / "c", fetch, say=said.append).get("js/client.js")
    assert len(said) == 1, "a file on the box is served without a word, by this demo and by the next one"
    assert s.get("sprites/gone.png") is None is s.get("sprites/gone.png")
    assert said[1:] == ["cache miss: sprites/gone.png is not on this box, and play.pokemonshowdown.com did not give it (OSError: HTTP Error 404)"]
    assert s.get("") is not None and said[2].startswith("cache miss: the client's page (/) was not on this box; fetched from ")
    assert s.get("../etc/passwd") is None and len(said) == 3, "a path that is never fetched is never said"
    # the line at start: what is here, and what a missing file will do
    assert s.has("js/client.js") and not s.has("js/other.js") and not s.has("sprites/gone.png")
    assert s.report(["js/client.js", "js/other.js", "sprites/gone.png"]) == (
        "the page's files: 1 of the 3 it names are on this box already; one that is missing, now or when a browser asks "
        "for it, is fetched from play.pokemonshowdown.com (its static files, nothing else) and named here")
    assert len(said) == 3, "the report fetches nothing"
    printed = D.StaticFiles(tmp_path / "d", fetch)             # the default says it in the demo's window
    assert printed.say is not said.append and D.HOST == "play.pokemonshowdown.com"


@pytest.fixture
def page(tmp_path):
    made: List[str] = []

    def new_game(scene: str) -> Dict[str, Any]:
        made.append(scene)
        if scene == "guess":
            raise RuntimeError("no opponent")
        return {"scene": scene}
    srv = D.PageServer(("127.0.0.1", 0), D.page_handler(D.StaticFiles(tmp_path / "c", lambda p: b"url(https://play.pokemonshowdown.com/a.png)" if p.endswith(".css") else b"x"), lambda: "THE PAGE", new_game))
    threading.Thread(target=srv.serve_forever, daemon=True).start()

    def call(method: str, path: str) -> Any:
        c = http.client.HTTPConnection("127.0.0.1", srv.server_address[1], timeout=20)
        c.request(method, path)
        r = c.getresponse()
        out = (r.status, r.read())
        c.close()
        return out
    yield call, made
    srv.shutdown()
    srv.server_close()


def test_the_page_server_serves_its_page_and_starts_only_the_three_scenes(page):
    call, made = page
    assert call("GET", "/") == (200, b"THE PAGE") and call("GET", "/battle-gen3ou-1")[1] == b"THE PAGE"
    assert call("GET", "/ps/style/x.css") == (200, b"url(/ps/a.png)")
    assert call("GET", "/ps/js/x.js") == (200, b"x") and call("GET", "/demo/demo.js")[0] == 200
    for bad in ("/demo/../demo.py", "/demo/demo.py", "/ps/../demo.py", "/ps/%2e%2e/%2e%2e/etc/passwd", "/etc/passwd"):
        assert call("GET", bad)[0] == 404, bad
    assert json.loads(call("POST", "/demo/new/watch")[1]) == {"scene": "watch"}
    status, body = call("POST", "/demo/new/guess")
    assert status == 500 and "no opponent" in json.loads(body)["error"]
    for bad in ("/demo/new/other", "/~~gen3ai-demo/action.php", "/demo/new/"):
        assert call("POST", bad)[0] == 404
    assert made == ["watch", "guess"]


def test_the_demos_server_is_the_pin_on_every_address_with_its_state_in_the_demos_own_directory(tmp_path):
    """The demo's Showdown server goes through `utils.showdown_server`: guarded, reachable from the home network, its
    config, logs and pid file under `--dir` (never `~/.cache/gen3ai/chrome_addon`, where an older demo may be running),
    and a second demo on the same directory is refused before it writes or stops anything."""
    from utils import showdown_server as SS
    srv = D.demo_server(tmp_path / "demo")
    assert srv.showdown == D.repo_path("deps", "pokemon-showdown") and srv.port == D.SERVER_PORT == 9721
    assert srv.bind == "0.0.0.0" and srv.state_dir == tmp_path / "demo" / "showdown"
    assert srv.pid_file.parent == srv.log_path.parent == srv.guard_log.parent == tmp_path / "demo" / "showdown"
    assert srv.config == {**SS.BASE_CONFIG, **SS.HEADLESS_CONFIG}
    assert not SS._inside(D.DEMO_DIR, SS.LEGACY_DEMO_DIR), "the default is not the old demo's directory"
    with pytest.raises(SS.ShowdownServerError, match="started before 2026-12-27"):
        D.demo_server(SS.LEGACY_DEMO_DIR)
    srv.claim()
    try:
        left = tmp_path / "demo" / "showdown" / "server.pid"
        left.write_text("1")
        with pytest.raises(SystemExit, match="a second demo needs its own --dir"):
            D.claim_directory(tmp_path / "demo")
        assert left.read_text() == "1"
    finally:
        srv.release()
    mine = D.claim_directory(tmp_path / "demo")      # the first demo is gone: the directory is free again
    assert mine.pid_file.read_text() == "1", "pid 1 is not this directory's server: it is left alone"
    mine.release()


def test_the_demos_teams_are_in_the_validated_pool():
    teams = D.demo_teams()
    assert len(teams) == len(D.TEAMS) and all(len(t.split("]")) == 6 for t in teams)
    assert all(who in ("best", "pstar_plateau") or who.startswith("bot:") for who, _, _ in D.SCENES.values())


def test_only_a_server_on_this_box_counts_as_private(tmp_path, monkeypatch):
    from main.live import halt as H
    monkeypatch.setenv(H.HALT_ENV, str(tmp_path / "halt.json"))
    monkeypatch.setattr(S, "catalogue_key", lambda: ())
    svc = S.Service("m", [], engine=object(), private_ports=(9721,), own_hosts=("127.0.0.1", "192.0.2.7"))
    assert svc.hello({})["private"] == ["127.0.0.1:9721", "192.0.2.7:9721"]
    ask = lambda host, port: f"{host}:{port}" in svc.hello({})["private"]  # noqa: E731 - the add-on's own rule (core.js isOurs): the whole name, exactly
    assert ask("192.0.2.7", "9721")
    for host, port in (("sim3.psim.us", "9721"), ("sim3.psim.us", "443"), ("192.0.2.7", "443"), ("192.0.2.8", "9721"), ("192.0.2.7", None)):
        assert not ask(host, port), (host, port)


def _this_box(monkeypatch, hostname: str, fqdn: str, resolves: Dict[str, List[str]]) -> None:
    """A made-up machine: no test here reads this one's name or asks its resolver."""
    def lookup(name: str) -> Any:
        if name not in resolves:
            raise OSError("unknown host")
        return name, [], resolves[name]
    monkeypatch.setattr(S.socket, "gethostname", lambda: hostname)
    monkeypatch.setattr(S.socket, "getfqdn", lambda *a: fqdn)
    monkeypatch.setattr(S.socket, "gethostbyname_ex", lookup)


def test_this_boxes_own_names_count_as_private_and_nothing_that_looks_like_them(tmp_path, monkeypatch):
    """The owner opens the demo as http://goodlad-desktop.local:9722/: the page's websocket then names the box that way."""
    from main.live import halt as H
    monkeypatch.setenv(H.HALT_ENV, str(tmp_path / "halt.json"))
    monkeypatch.setattr(S, "catalogue_key", lambda: ())
    _this_box(monkeypatch, "Goodlad-Desktop", "goodlad-desktop", {})
    hosts = S.own_hosts("192.0.2.7")
    assert hosts == ("127.0.0.1", "192.0.2.7", "goodlad-desktop", "goodlad-desktop.local")
    svc = S.Service("m", [], engine=object(), private_ports=(9721,), own_hosts=hosts)
    ask = lambda host, port: f"{host}:{port}" in svc.hello({})["private"]  # noqa: E731 - the add-on's own rule (core.js isOurs): the whole name, exactly
    for host in ("goodlad-desktop.local", "goodlad-desktop", "192.0.2.7", "127.0.0.1"):
        assert f"{host}:9721" in svc.hello({})["private"] and ask(host, "9721"), host
    refused = (("sim3.psim.us", "9721"), ("sim3.psim.us", "443"), ("sim3.psim.us", "8000"),                # a public server, any port
               ("goodlad-desktop.local.evil.example", "9721"), ("xgoodlad-desktop.local", "9721"),        # look-alikes
               ("goodlad-desktop.localx", "9721"), ("evil.goodlad-desktop.local", "9721"), ("goodlad-desktop.local.", "9721"),
               ("goodlad-desktop.example", "9721"), ("local", "9721"), ("", "9721"), ("*", "9721"), ("*.local", "9721"),
               ("192.0.2.8", "9721"), ("192.0.2.70", "9721"),                                              # another LAN address
               ("goodlad-desktop.local", None), ("goodlad-desktop.local", ""), ("192.0.2.7", None),       # no port
               ("goodlad-desktop.local", "443"), ("goodlad-desktop.local", "97210"), ("goodlad-desktop.local:9721", "9721"))
    for host, port in refused:
        assert not ask(host, port), (host, port)
        assert f"{host}:{port}" not in svc.hello({})["private"], (host, port)


@pytest.mark.parametrize("hostname, fqdn, resolves, lan, want", [
    # a router that gives the box a name in its own domain, and the name leads back to this box: it is this box's own
    ("box", "box.lan", {"box.lan": ["192.0.2.7"]}, "192.0.2.7", ("127.0.0.1", "192.0.2.7", "box", "box.local", "box.lan")),
    ("box", "box.lan", {"box.lan": ["127.0.1.1"]}, "192.0.2.7", ("127.0.0.1", "192.0.2.7", "box", "box.local", "box.lan")),
    # ... and the same name when it leads anywhere else, or nowhere, or is not this box's name at all, is not
    ("box", "box.lan", {"box.lan": ["192.0.2.7", "203.0.113.5"]}, "192.0.2.7", ("127.0.0.1", "192.0.2.7", "box", "box.local")),
    ("box", "box.lan", {"box.lan": ["192.0.2.7"]}, None, ("127.0.0.1", "box", "box.local")),
    ("box", "box.lan", {}, "192.0.2.7", ("127.0.0.1", "192.0.2.7", "box", "box.local")),
    ("box", "sim3.psim.us", {"sim3.psim.us": ["192.0.2.7"]}, "192.0.2.7", ("127.0.0.1", "192.0.2.7", "box", "box.local")),
    ("box", "boxy.lan", {"boxy.lan": ["192.0.2.7"]}, "192.0.2.7", ("127.0.0.1", "192.0.2.7", "box", "box.local")),
    ("box", "localhost", {"localhost": ["127.0.0.1"]}, "192.0.2.7", ("127.0.0.1", "192.0.2.7", "box", "box.local")),
    # a machine named with its domain: the mDNS name is the first label's
    ("Box.Example.COM", "box.example.com", {"box.example.com": ["192.0.2.7"]}, "192.0.2.7", ("127.0.0.1", "192.0.2.7", "box.example.com", "box", "box.local")),
    ("box.local", "box.local", {}, None, ("127.0.0.1", "box.local", "box")),
    # no usable name: the addresses alone, never a wildcard or an empty name
    ("", "", {}, "192.0.2.7", ("127.0.0.1", "192.0.2.7")),
    ("localhost", "localhost", {}, None, ("127.0.0.1",)),
    ("*", "*.lan", {"*.lan": ["192.0.2.7"]}, "192.0.2.7", ("127.0.0.1", "192.0.2.7")),
    ("bad name", "bad name.lan", {}, None, ("127.0.0.1",)),
])
def test_the_names_of_this_box_are_its_addresses_and_its_own_hostname_forms(monkeypatch, hostname, fqdn, resolves, lan, want):
    _this_box(monkeypatch, hostname, fqdn, resolves)
    assert S.own_hosts(lan) == want


def test_the_demo_gives_the_service_this_boxes_own_names():
    """The demo builds its service's list with the one function, so a name is never added in a second place."""
    import inspect
    assert "own_hosts=own_hosts(ip)" in inspect.getsource(D.main)
