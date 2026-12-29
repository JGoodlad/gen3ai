"""THE one way a local Showdown server is started (owner ruling 2026-12-25: our own servers must not call outside).

Everything that starts ``pokemon-showdown start`` goes through :class:`LocalShowdown`: ``main.live.master_series`` (a
master checkout), ``main.anchors.server.ShowdownServer`` (the pin, ``--server node``) and ``main.assist.demo`` from
Python; the add-on's browser bench (``src/main/assist/e2e/run_all.sh``) and the hand-run ``npm run showdown -- 9XXX``
(``scripts/showdown.sh``) through this module's command (:func:`main`)::

    python -m utils.showdown_server 9XXX [--state-dir D] [--log F] [--default-config]     # runs until stopped

What it guarantees, and how:

* **No outgoing connection but loopback.** ``NODE_OPTIONS`` preloads :data:`GUARD` (``showdown_netguard.js``) into
  the server and every Node child it forks: a connection, a DNS lookup or a datagram whose target is not loopback is
  refused in the process, before a packet or a query leaves it, written to :attr:`LocalShowdown.guard_log` with its
  target and stack, and returned to the caller as an ordinary error. The server keeps running. A default-config
  server tries by itself: the Tor exit list and the login server at start, the ladder-season fetch at start and
  hourly, the user-count report every 10 minutes, and a DNS blocklist query plus a reverse lookup for each client
  address.
* **Its own config and logs, never a checkout's.** Showdown takes the directory above its ``dist/`` for its root and
  reads ``config/config.js`` and writes ``logs/``, ``config/chatrooms.json``, ``config/ladders/`` and
  ``databases/`` under it; Node resolves symlinks first, so a server started from a linked worktree (whose ``dist`` is
  a link to the main checkout's) read MAIN's hand-edited config and wrote MAIN's logs, and two servers shared both.
  Here the root is ``<state_dir>/root``: links to the checkout's ``dist``, ``node_modules`` and entry script, a
  GENERATED ``config/config.js`` (:meth:`LocalShowdown.config_text`), copies of its two address tables, and ``--preserve-symlinks
  --preserve-symlinks-main`` so Node keeps the linked paths. The checkout is only read; it is not built either
  (``--skip-build``: ``pokemon-showdown start`` otherwise runs ``node build``, which rewrites ``dist/`` in place).
* **One server per state directory.** The directory is the caller's (default under its own output directory); an
  exclusive lock is held for the server's life, so a second server cannot write the first one's pid file or logs. It
  is refused inside a Showdown checkout or any ``deps/``, and inside :data:`LEGACY_DEMO_DIR`.
* **Bound to 127.0.0.1** unless the caller passes another address (the demo's home-network page: ``0.0.0.0``).
* **A 9XXX port, never 8000 / 8001** (root rule 1), and stopped by the PID it started.

STDLIB + ``utils`` only: ``main.anchors.server`` imports it, so it sits on the play path (``main.reads.playpath``).
"""
from __future__ import annotations

import argparse
import json
import os
import re
import shutil
import signal
import socket
import subprocess
import sys
import time
from pathlib import Path
from typing import IO, Any, Dict, List, Mapping, Optional, Sequence

from utils.filelock import try_exclusive
from utils.paths import repo_path, src_path
from utils.ports import RESERVED_PORTS

#: The preload that refuses every outgoing connection but loopback.
GUARD = src_path("utils", "showdown_netguard.js")
#: Where the preload writes its refusals (it throws at load when this is unset).
GUARD_LOG_ENV = "GEN3AI_NETGUARD_LOG"
#: The websocket path every Showdown server serves.
WS_PATH = "/showdown/websocket"
LOOPBACK = "127.0.0.1"
#: Every address of this box: what a caller passes as ``bind`` for a server other computers must reach.
EVERY_ADDRESS = "0.0.0.0"
PORTS = (9000, 9999)

#: Config every server gets. ``repl``: Showdown's default opens a debug socket per process under ``logs/repl/`` (a
#: way into the server nobody here uses; each child's start-up probe of its siblings' sockets crashes them with EPIPE).
BASE_CONFIG: Dict[str, Any] = {"repl": False}
#: What the main checkout's hand-edited ``config.js`` held beyond :data:`BASE_CONFIG` on 2026-12-25, when every pinned
#: server read that file: no "X joined" / "battle started" room lines and no per-request debug bookkeeping in the
#: simulator, validator and dex-search children. The pinned starters (anchors ``--server node``, the demo) pass it, so
#: their clients see the lines they saw before. Its process counts (4 network, 14 simulator) are NOT carried: a
#: server gets Showdown's default of one each unless its caller sets ``subprocesses``.
HEADLESS_CONFIG: Dict[str, Any] = {
    "reportjoins": False, "reportbattles": False, "reportbattlejoins": False,
    "debugsimprocesses": False, "debugvalidatorprocesses": False, "debugdexsearchprocesses": False,
}
#: The directories a fresh Showdown checkout carries (each a tracked README) and its server writes into without
#: creating them: a chat plugin whose ``config/chat-plugins/`` is missing logs a CRASH for every file it saves.
SKELETON = ("config/avatars", "config/chat-plugins", "config/ladders", "logs/chat", "logs/modlog", "logs/repl",
            "logs/tickets", "databases")
#: Keys a caller may not set: the two this module owns, and the ones that turn on reporting to another host.
REFUSED_KEYS = {
    "port": "the port is the constructor's", "bindaddress": "the bind address is the constructor's `bind`",
    "remoteladder": "it reports names and scores to the login server after each rated battle",
    "autosavereplays": "it uploads every battle's log to the login server",
    "crashguardemail": "it mails crash reports",
}
#: Where a server started by hand keeps its state, one directory a port.
HAND_RUN_DIR = Path.home() / ".cache" / "gen3ai" / "showdown_server"
#: ``~/.cache/gen3ai/chrome_addon``: where the add-on's demo kept its server's pid and log before this module. A demo
#: started before 2026-12-27 may still be running from it, and it holds no lock, so no server's state may live there.
LEGACY_DEMO_DIR = Path.home() / ".cache" / "gen3ai" / "chrome_addon"


class ShowdownServerError(RuntimeError):
    """A local Showdown server was refused before it started, or did not come up (named, with the fix)."""


def _inside(path: Path, root: Path) -> bool:
    return path == root or root in path.parents


def read_refusals(guard_log: "str | os.PathLike[str]") -> List[Dict[str, Any]]:
    """Every refusal the guard wrote to ``guard_log``, in order (``[]`` when the file does not exist yet)."""
    try:
        text = Path(guard_log).read_text()
    except FileNotFoundError:
        return []
    return [json.loads(line) for line in text.splitlines() if line.strip()]


class LocalShowdown:
    """One local Showdown server: ``showdown`` is a BUILT checkout (``dist/`` and ``node_modules/`` present; the pin
    ``deps/pokemon-showdown`` or a master checkout), ``state_dir`` the directory this server alone owns."""

    def __init__(self, showdown: "str | os.PathLike[str]", port: int, state_dir: "str | os.PathLike[str]", *,
                 bind: str = LOOPBACK, node: str = "node", config: Optional[Mapping[str, Any]] = None,
                 log_path: "str | os.PathLike[str] | None" = None) -> None:
        self.showdown = Path(showdown)
        self.port = int(port)
        self.state_dir = Path(state_dir).absolute()
        self.bind = bind
        self.node = node
        self.config: Dict[str, Any] = {**BASE_CONFIG, **(config or {})}
        self.log_path = Path(log_path) if log_path is not None else self.state_dir / "server.log"
        self.proc: Optional[subprocess.Popen] = None
        self._lock: Optional[IO[str]] = None
        self._log: Optional[IO[str]] = None
        self._check()

    # -- the layout ---------------------------------------------------------------------------------------------------
    @property
    def root(self) -> Path:
        """What the server takes for its own checkout: its config, logs and databases are under it."""
        return self.state_dir / "root"

    @property
    def entry(self) -> Path:
        return self.root / "pokemon-showdown"

    @property
    def config_path(self) -> Path:
        return self.root / "config" / "config.js"

    @property
    def guard_log(self) -> Path:
        return self.state_dir / "refused_connections.jsonl"

    @property
    def pid_file(self) -> Path:
        return self.state_dir / "server.pid"

    @property
    def lock_path(self) -> Path:
        return self.state_dir / "server.lock"

    @property
    def uri(self) -> str:
        return f"ws://{LOOPBACK if self.bind == EVERY_ADDRESS else self.bind}:{self.port}{WS_PATH}"

    # -- the rules ----------------------------------------------------------------------------------------------------
    def _check(self) -> None:
        if self.port in RESERVED_PORTS:
            raise ShowdownServerError(f"refusing port {self.port}: that is {RESERVED_PORTS[self.port]}")
        if not PORTS[0] <= self.port <= PORTS[1]:
            raise ShowdownServerError(f"refusing port {self.port}: a server of ours binds a 9XXX port (root rule 1)")
        try:
            socket.inet_aton(self.bind)
            literal = self.bind.count(".") == 3
        except OSError:
            literal = False
        if not literal:
            raise ShowdownServerError(f"bind {self.bind!r} is not an IPv4 address ({LOOPBACK}, or {EVERY_ADDRESS} / "
                                      "one of this box's addresses for a server other computers must reach)")
        for key in self.config:
            if not re.fullmatch(r"[a-z][A-Za-z0-9]*", key):
                raise ShowdownServerError(f"{key!r} is not a Showdown config key")
            if key in REFUSED_KEYS:
                raise ShowdownServerError(f"config key {key!r} is refused: {REFUSED_KEYS[key]}")
        state = self.state_dir.resolve()
        owners = {self.showdown.resolve(), repo_path("deps").resolve()}
        owners |= {(self.showdown / name).resolve().parent for name in ("dist", "node_modules")}
        for owner in sorted(owners):
            if _inside(state, owner):
                raise ShowdownServerError(
                    f"state directory {self.state_dir} is inside {owner}: a server's config and logs never live in a "
                    "Showdown checkout or under deps/ (pass a directory under your own output directory)")
        if _inside(state, LEGACY_DEMO_DIR.resolve()):
            raise ShowdownServerError(
                f"state directory {self.state_dir} is inside {LEGACY_DEMO_DIR}: a demo started before 2026-12-27 kept "
                "its server's pid file there and may still be running; pass another directory")

    def preflight(self) -> None:
        """Refuse a checkout that cannot serve, naming the fix (nothing is built or installed here)."""
        missing = [rel for rel in ("pokemon-showdown", "dist/server/index.js", "node_modules")
                   if not (self.showdown / rel).exists()]
        if missing:
            raise ShowdownServerError(
                f"{self.showdown} cannot serve: {', '.join(missing)} missing. For the pin run `scripts/bootstrap.sh "
                "--skip-env` in this checkout (a linked worktree links the main checkout's dist/ and node_modules/); "
                f"for another checkout build it once (`cd {self.showdown} && node build`). The server itself is "
                "started with --skip-build, so it never rewrites dist/.")
        if not GUARD.exists():
            raise ShowdownServerError(f"{GUARD} is missing: a server is never started without its connection guard")

    # -- what is run --------------------------------------------------------------------------------------------------
    def argv(self) -> List[str]:
        """``--no-security`` lets guests battle locally; the port is POSITIONAL (Showdown has no ``--port``)."""
        return [self.node, str(self.entry), "start", "--skip-build", "--no-security", str(self.port)]

    def env(self, base: Optional[Mapping[str, str]] = None) -> Dict[str, str]:
        """The server's environment: the caller's, plus the guard and the linked-path rule for EVERY Node process
        below it (``NODE_OPTIONS`` is inherited; a command-line flag would not reach a ``node`` it spawns by name)."""
        env = dict(os.environ if base is None else base)
        guard = str(GUARD).replace("\\", "\\\\").replace('"', '\\"')
        ours = f'--require "{guard}" --preserve-symlinks --preserve-symlinks-main'
        env["NODE_OPTIONS"] = f"{env['NODE_OPTIONS']} {ours}" if env.get("NODE_OPTIONS") else ours
        env[GUARD_LOG_ENV] = str(self.guard_log)
        # the simulator asks git for its version from its root: never the repository the state directory sits in
        env["GIT_CEILING_DIRECTORIES"] = str(self.state_dir)
        return env

    def config_text(self) -> str:
        """The generated ``config/config.js``: Showdown's defaults (``config-example.js``) with these keys over them."""
        lines = ["'use strict';",
                 "// GENERATED by gen3ai's utils.showdown_server for this one server; rewritten at every start.",
                 f"exports.port = {self.port};", f"exports.bindaddress = {json.dumps(self.bind)};"]
        lines += [f"exports.{key} = {json.dumps(self.config[key])};" for key in sorted(self.config)]
        return "\n".join(lines) + "\n"

    # -- lifecycle ----------------------------------------------------------------------------------------------------
    def claim(self) -> None:
        """Take this state directory for this process (idempotent); refused while another process holds it."""
        if self._lock is not None:
            return
        self.state_dir.mkdir(parents=True, exist_ok=True)
        self._lock = try_exclusive(self.lock_path, "a+")
        if self._lock is None:
            raise ShowdownServerError(
                f"{self.state_dir} is the state directory of a server another process is running "
                f"({self.lock_path} is held): give this one its own directory")

    def release(self) -> None:
        if self._lock is not None:
            self._lock.close()
            self._lock = None

    def reap_left_over(self) -> bool:
        """Stop the server an earlier holder of this state directory left behind (its window was killed outright).
        Only the process the pid file records, and only while its command line is still THIS directory's server."""
        self.claim()
        try:
            pid = int(self.pid_file.read_text())
            cmd = Path(f"/proc/{pid}/cmdline").read_bytes().decode(errors="replace").split("\0")
        except (OSError, ValueError):
            return False
        if str(self.entry) not in cmd:
            return False
        os.kill(pid, signal.SIGTERM)
        for _ in range(100):
            if not Path(f"/proc/{pid}").exists():
                break
            time.sleep(0.1)
        return True

    def prepare(self) -> None:
        """Write the server's root (idempotent): a fresh checkout's empty directories, the links, the address tables,
        the generated config."""
        self.preflight()
        self.claim()
        for rel in SKELETON:
            (self.root / rel).mkdir(parents=True, exist_ok=True)
        links = {self.root / name: self.showdown / name for name in ("pokemon-showdown", "dist", "node_modules")}
        # the SQL the chat and friends databases are created from: read-only, the databases themselves are ours
        links.update({self.root / "databases" / name: self.showdown / "databases" / name
                      for name in ("schemas", "migrations") if (self.showdown / "databases" / name).is_dir()})
        for link, target in links.items():
            target = target.absolute()
            if link.is_symlink() and Path(os.readlink(link)) == target:
                continue
            if link.is_symlink():
                link.unlink()
            link.symlink_to(target)
        # the checkout's address tables, COPIED (an admin command rewrites them): hosts.csv is what names 127.0.0.1
        # `localhost`, so a loopback client costs no reverse lookup, as in the checkout itself
        for name in ("hosts.csv", "proxies.csv"):
            if (self.showdown / "config" / name).is_file():
                shutil.copyfile(self.showdown / "config" / name, self.root / "config" / name)
        self.config_path.write_text(self.config_text())

    def spawn(self) -> subprocess.Popen:
        """Start the process (not yet serving): its own session, its output in :attr:`log_path`, its PID recorded."""
        if self.proc is not None:
            raise ShowdownServerError(f"this server is already started (pid {self.proc.pid})")
        self.prepare()
        self.log_path.parent.mkdir(parents=True, exist_ok=True)
        self._log = open(self.log_path, "w", buffering=1)  # noqa: SIM115 - held while the server runs
        self.proc = subprocess.Popen(self.argv(), cwd=str(self.root), env=self.env(), stdout=self._log,
                                     stderr=subprocess.STDOUT, start_new_session=True)
        self.pid_file.write_text(str(self.proc.pid))
        return self.proc

    def listening(self) -> bool:
        with socket.socket(socket.AF_INET, socket.SOCK_STREAM) as s:
            s.settimeout(1.0)
            return s.connect_ex((LOOPBACK if self.bind == EVERY_ADDRESS else self.bind, self.port)) == 0

    def log_tail(self, n: int = 15) -> str:
        try:
            lines = self.log_path.read_text(errors="replace").splitlines()[-n:]
        except OSError:
            return "(no server log)"
        return f"Last lines of {self.log_path}:\n" + "\n".join(lines)

    def start(self, timeout_s: float = 120.0) -> "LocalShowdown":
        """Spawn and wait until the port ANSWERS; a server that exits or never listens is stopped and named."""
        self.spawn()
        deadline = time.time() + timeout_s
        try:
            while time.time() < deadline:
                assert self.proc is not None
                if self.proc.poll() is not None:
                    raise ShowdownServerError(f"the Showdown server exited {self.proc.returncode}. {self.log_tail()}")
                if self.listening():
                    return self
                time.sleep(0.25)
            raise ShowdownServerError(f"the Showdown server never listened on {self.port} within {timeout_s:g} s. "
                                      f"{self.log_tail()}")
        except BaseException:
            self.stop()
            raise

    def stop(self, grace_s: float = 10.0) -> None:
        """Terminate EXACTLY the process we started (its own process group if it will not go). Idempotent."""
        proc, self.proc = self.proc, None
        if proc is not None and proc.poll() is None:
            proc.terminate()
            try:
                proc.wait(timeout=grace_s)
            except subprocess.TimeoutExpired:
                try:
                    os.killpg(proc.pid, signal.SIGKILL)       # start_new_session: the group is the server's alone
                except ProcessLookupError:
                    pass
                try:
                    proc.wait(timeout=grace_s)
                except subprocess.TimeoutExpired:
                    pass
        if self._log is not None:
            self._log.close()
            self._log = None
        if proc is not None:
            self.pid_file.unlink(missing_ok=True)
        self.release()

    def refusals(self) -> List[Dict[str, Any]]:
        """The outgoing attempts this server's guard refused so far."""
        return read_refusals(self.guard_log)

    def __enter__(self) -> "LocalShowdown":
        return self.start()

    def __exit__(self, *exc: object) -> None:
        self.stop()


# -- the command ------------------------------------------------------------------------------------------------------
def main(argv: Optional[Sequence[str]] = None) -> int:
    """One guarded server of the PIN, in the foreground, until it exits or this process is told to stop (Ctrl-C, TERM,
    HUP), which stops it too. A caller that kills the SERVER's own pid is served as well: this process then ends."""
    p = argparse.ArgumentParser(prog="python -m utils.showdown_server", description=main.__doc__)
    p.add_argument("port", type=int, nargs="?", help="a 9XXX port (8000 / 8001 are reserved)")
    p.add_argument("--state-dir", type=Path, help=f"this server's own directory (default {HAND_RUN_DIR}/<port>)")
    p.add_argument("--log", type=Path, help="the server's output (default server.log in the state directory)")
    p.add_argument("--default-config", action="store_true",
                   help="Showdown's default room lines, not the quieter set our other starters use (HEADLESS_CONFIG)")
    a = p.parse_args(argv)
    if a.port is None:
        p.error("name a port of your own: npm run showdown -- 9XXX")
    try:
        srv = LocalShowdown(repo_path("deps", "pokemon-showdown"), a.port, a.state_dir or HAND_RUN_DIR / str(a.port),
                            config=None if a.default_config else HEADLESS_CONFIG, log_path=a.log)
        if srv.listening():
            raise ShowdownServerError(f"port {srv.port} is already answering: something else holds it")
        srv.claim()                                          # the directory is ours before its old refusals go
        srv.guard_log.unlink(missing_ok=True)

        def stopping(signum: int, frame: object) -> None:
            raise SystemExit(0)

        for sig in (signal.SIGTERM, signal.SIGHUP, signal.SIGINT):
            signal.signal(sig, stopping)
        try:
            srv.start()
            assert srv.proc is not None
            print(f"[showdown_server] {srv.uri} (pid {srv.proc.pid}); log {srv.log_path}; stop: Ctrl-C", flush=True)
            rc = srv.proc.wait()
            return rc if rc >= 0 else 128 - rc
        finally:
            srv.stop()
            print(f"[showdown_server] stopped; {len(srv.refusals())} outgoing connection(s) refused: {srv.guard_log}",
                  flush=True)
    except ShowdownServerError as e:
        print(f"[showdown_server] {e}", file=sys.stderr)
        return 2


if __name__ == "__main__":
    sys.exit(main())
