"""A REAL pinned Showdown server started the one way (``utils.showdown_server``): what it tries to send outside is
refused and written down, its config and logs are its own, and it still plays a whole battle with our client.

THE OUTSIDE ATTEMPT is the server's own, not driven by the test: ``server/loginserver.ts`` ends with
``if (!Config.nofswriting) void LoginServer.request('invalidatecss')``, so every start with the default config POSTs to
``Config.loginserver`` (``http://play.pokemonshowdown.com/``) about a second after the module loads. The test waits
for that line in the guard's file (bounded), then plays. No packet leaves the box: the guard refuses in the process.

The guard's API coverage, with no server, is ``utils/showdown_server_test.py``.
"""
import asyncio
import json
import os
import signal
import subprocess
import sys
import time
from pathlib import Path

import pytest

from utils.contention import scale_timeout
from utils.paths import repo_path
from utils.showdown_server import HEADLESS_CONFIG, LocalShowdown, read_refusals

pytestmark = pytest.mark.integration

PIN = repo_path("deps", "pokemon-showdown")
LOGIN_SERVER = ("net.connect", "play.pokemonshowdown.com", 80)


def _wait(what: str, cond, timeout_s: float):
    deadline = time.monotonic() + scale_timeout(timeout_s)
    while time.monotonic() < deadline:
        got = cond()
        if got:
            return got
        time.sleep(0.1)
    raise AssertionError(f"timed out waiting for {what}")


def _children(pid: int) -> list:
    out = []
    for task in Path(f"/proc/{pid}/task").iterdir():
        out += [int(c) for c in (task / "children").read_text().split()]
    return out


async def _one_battle(uri: str):
    """Two of our own clients, each a scripted bot on the live reader: one challenges, the other accepts."""
    from main.live.bot_reader import BotPolicy, BotReader
    from main.live.client import ClientConfig, LiveClient
    from main.play import STAR_TSS_TEAM
    from utils.teambuilder import Gen3Teambuilder

    team = Gen3Teambuilder(STAR_TSS_TEAM).yield_team()

    def client(name: str, bot: str, seed: int) -> LiveClient:
        return LiveClient(ClientConfig(uri=uri, username=name), policy=BotPolicy(), team_fn=lambda: team,
                          reader_factory=lambda: BotReader(bot, seed=seed, env=0))
    host, guest = client("quiethost", "heuristic2", 11), client("quietguest", "aggressive_v2", 12)
    accepting = None
    try:
        await host.connect()
        await guest.connect()
        accepting = asyncio.ensure_future(host.accept(guest.name, 1, wait_timeout_s=scale_timeout(120)))
        (ours,) = await guest.challenge(host.name, 1)
        (theirs,) = await accepting
    finally:
        if accepting is not None and not accepting.done():
            accepting.cancel()
            await asyncio.gather(accepting, return_exceptions=True)
        await host.close()
        await guest.close()
    return ours, theirs


@pytest.mark.slow  # a Node server's start and a whole bot-against-bot battle: 6 s quiet, over the 8 s bar beside other jobs
def test_a_pinned_server_is_refused_its_outside_calls_keeps_its_own_state_and_plays_a_whole_battle(tmp_path, claimed_port):
    port = claimed_port()
    srv = LocalShowdown(PIN, port, tmp_path / "state", config=HEADLESS_CONFIG)
    checkout_config = sorted(os.listdir(PIN / "config"))
    with srv:
        pid = srv.proc.pid
        assert srv.pid_file.read_text() == str(pid)

        # (1) the server's own call to the login server at start: refused, and written down with where it came from
        refused = _wait("the login server's start request in the guard's file",
                        lambda: [r for r in srv.refusals() if (r["api"], r["host"], r["port"]) == LOGIN_SERVER], 60)
        assert any("loginserver" in frame for frame in refused[0]["stack"]), refused[0]["stack"]
        assert srv.proc.poll() is None, "a refusal is an error the server handles, not a crash"

        # (2) its config is the generated one and its root the state directory's, whichever checkout started it
        _wait("the worker's listening line", lambda: f"Worker 1 now listening on 127.0.0.1:{port}" in srv.log_path.read_text(), 30)
        assert "Worker 2" not in srv.log_path.read_text(), "one network worker: Showdown's default, not a checkout's count"
        kids = _children(pid)
        assert kids, "the server forks its network and simulator processes"
        for kid in kids:                       # Showdown forks each child with cwd = the root it resolved for itself
            assert os.readlink(f"/proc/{kid}/cwd") == str(srv.root), kid

        # (3) and it still plays: one whole battle over the websocket with our own client on each side
        ours, theirs = asyncio.run(asyncio.wait_for(_one_battle(srv.uri), scale_timeout(600)))
        assert ours.battle == theirs.battle and ours.turns >= 1 and ours.decisions >= 1 and theirs.decisions >= 1
        assert ours.winner == theirs.winner, "both sides read the same end"
        assert (ours.won, theirs.won) in ((True, False), (False, True), (None, None))
        assert srv.proc.poll() is None
        assert "CRASH" not in srv.log_path.read_text(), "the root lacks something a fresh checkout has"
        # the battle counter Showdown writes when it numbers a battle: in ITS logs/, which is under the state directory
        _wait("the server's own logs/lastbattle.txt", (srv.root / "logs" / "lastbattle.txt").is_file, 30)

    # every connection it tried was to one of the hosts this pin is known to call (a new one is a new call to read:
    # `designs/rust_sim/live_reader.md`), and no file appeared in the checkout's config/
    connects = {r["host"] for r in srv.refusals() if r["api"] == "net.connect"}
    assert connects and connects <= {"play.pokemonshowdown.com", "pokemonshowdown.com", "check.torproject.org"}
    assert sorted(os.listdir(PIN / "config")) == checkout_config
    # stopped by its PID: the port is free, the pid file gone, no child left behind
    assert not srv.pid_file.exists() and not srv.listening()
    _wait("the server's children to exit", lambda: not [k for k in kids if Path(f"/proc/{k}").exists()], 30)


def test_the_anchors_node_server_starts_serves_and_stops_through_the_one_starter(tmp_path, claimed_port):
    """``main.anchors --server node``'s class end to end (no game): started, answering, its PID recorded in the state
    directory beside its log, and gone on stop."""
    from main.anchors.server import build_server

    port = claimed_port()
    srv = build_server("node", port, out_dir=tmp_path)
    with srv:
        assert srv.pid is not None and (tmp_path / "showdown_server" / "server.pid").read_text() == str(srv.pid)
        assert srv._answers_tcp()
        _wait("the listening line", lambda: f"now listening on 127.0.0.1:{port}" in (tmp_path / "showdown.log").read_text(), 30)
        assert (tmp_path / "showdown_server" / "root" / "config" / "config.js").read_text() == srv.local.config_text()
    assert srv.pid is not None and srv.proc is None, "the stopped server still names the PID it reaped"
    assert not (tmp_path / "showdown_server" / "server.pid").exists() and not srv._answers_tcp()


@pytest.mark.parametrize("kill", ["the starter", "the server"])
def test_npm_run_showdown_starts_a_guarded_server_and_leaves_nothing_behind(tmp_path, claimed_port, kill):
    """``package.json``'s own ``showdown`` command, as npm runs it (``sh -c '<script> <args>'``): the server's call to the
    login server at start is refused and written down. It ends when the starter is told to stop (Ctrl-C), and the starter
    ends when the SERVER is killed by the pid it recorded (the add-on's browser bench)."""
    port, state = claimed_port(), tmp_path / "state"
    script = json.loads(repo_path("package.json").read_text())["scripts"]["showdown"]
    out = open(tmp_path / "out", "w")
    p = subprocess.Popen(["sh", "-c", f"exec {script} {port} --state-dir '{state}'"], cwd=repo_path(), stdout=out,
                         stderr=subprocess.STDOUT, env={**os.environ, "GEN3AI_PYTHON": sys.executable})
    pid = 0
    try:
        _wait("the command's own line", lambda: f"127.0.0.1:{port}" in (tmp_path / "out").read_text() or p.poll() is not None, 120)
        assert p.poll() is None, (tmp_path / "out").read_text()
        pid = int((state / "server.pid").read_text())
        _wait("the login server's start request in the guard's file",
              lambda: [r for r in read_refusals(state / "refused_connections.jsonl")
                       if (r["api"], r["host"], r["port"]) == LOGIN_SERVER], 60)
        assert (state / "root" / "config" / "config.js").read_text().count("127.0.0.1") == 1
        if kill == "the starter":
            p.send_signal(signal.SIGINT)
        else:
            os.kill(pid, signal.SIGTERM)
        p.wait(timeout=scale_timeout(60))
        assert "outgoing connection(s) refused" in (tmp_path / "out").read_text() and not (state / "server.pid").exists()
        _wait("the server to be gone", lambda: not Path(f"/proc/{pid}").exists(), 30)
    finally:
        out.close()
        if p.poll() is None:
            p.kill()
            p.wait()
        if pid and Path(f"/proc/{pid}").exists():
            os.kill(pid, signal.SIGKILL)
