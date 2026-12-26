"""The server this tool starts, and the PID it is obliged to stop.

An external-anchor read needs a server both clients can reach, and it must NEVER be one that was
already running: **8000 is the shared dev server** and **8001 the reserved training-tools server**.
(Training and eval themselves are IN-PROCESS on the Rust core - the trainer connects to no server -
so stopping :8001 cannot crash a training run; it is still not ours to touch, and an anchor read's
own server is always a fresh one on its own 9500-9599 port.) Both are refused in CODE here, the same
way :func:`main.play.resolve_uri` refuses them, because a warning in a document is not a guard.

🚨 **THE DEFAULT SERVER IS NOT NODE.** ``--server rust`` starts :class:`FrontEndServer` — the
in-repo websocket front end (:mod:`utils.bridge.ws_frontend`) over the Rust ``sim_bridge`` — and no
Node server exists for the life of the read. ``--server node`` starts the pinned
``deps/pokemon-showdown`` (:class:`ShowdownServer`) and is kept as the explicit opt-out, which is
what a transport differential is taken against. The promotion's evidence is
``designs/research_state/measurements/anchors_rust_frontend_2026-09-20/README.md``; the earlier
side-by-side that licensed it is ``foulplay_axes_and_frontend_validation_2026-09-16``.

Three properties, each of which has cost someone a session somewhere, and both classes inherit
them from :class:`ManagedServer` rather than restating them:

* **We start it, we stop it, BY PID.** A :class:`ManagedServer` is a context manager that records
  ``proc.pid`` and terminates exactly that process on exit — success, failure or exception. Never
  ``npm run stop``, which kills :8000, and never a blanket ``pkill``.
* **The port is ours alone.** :func:`pick_port` CLAIMS a candidate (an exclusive ``flock`` on
  ``<port>.lock`` in :data:`utils.ports.PORT_LOCK_DIR`, the directory the Kakuna lanes and the test sessions
  claim in, held for this process's life) after checking that it binds, so two anchor reads, or a read and a
  test session, cannot take one port between the pick and the server's own bind (a bind-and-release pick
  can: D1 look 1's 9540, the `peer_patience` pair's 9500). The search range comes from the config
  (``9500-9599`` by default); the two reserved ports are excluded from every path.
* **"Started" means SERVING, not "the process exists".** :meth:`ManagedServer.wait_ready` waits
  for the child's own readiness LINE when it prints one (the front end does) and polls the port
  with a real TCP connect when it does not (the Node server), then raises naming the port and the
  server's own last log lines, because a client that connects to a half-started server hangs
  rather than failing.

``--server-uri`` bypasses all of this: pass a URI and the tool starts nothing. It is then an
EXTERNAL server and the rows say so (``server_impl = "external"``) — this tool cannot vouch for a
transport it did not start.
"""
from __future__ import annotations

import os
import re
import socket
import subprocess
import sys
import time
from pathlib import Path
from typing import IO, Dict, List, Optional, Tuple

from utils.paths import repo_path, src_root
from utils.ports import PORT_LOCK_DIR, RESERVED_PORTS, claim
from utils.showdown_server import HEADLESS_CONFIG, LocalShowdown, ShowdownServerError


#: The websocket path every Showdown server serves.
WS_PATH = "/showdown/websocket"

#: ``--server`` values. ``rust`` is the DEFAULT: no Node process is started at all.
SERVER_KINDS = ("rust", "node")


class ServerError(RuntimeError):
    """The server could not be started, or did not come up inside its deadline."""


def server_uri(port: int, host: str = "localhost") -> str:
    return f"ws://{host}:{port}{WS_PATH}"


def port_of(uri: str) -> Optional[int]:
    """The port in a ``ws://host:port/path`` URI, or None when it names none."""
    m = re.match(r"^wss?://[^/:]+:(\d+)(/|$)", uri)
    return int(m.group(1)) if m else None


def refuse_reserved(port: Optional[int]) -> None:
    """Raise if ``port`` is 8000 or 8001. Called on every path that names a port, including the
    one where the caller supplied a whole URI — a reserved port reached through a URI is the same
    mistake with better camouflage."""
    if port is None:
        return
    reason = RESERVED_PORTS.get(port)
    if reason is not None:
        raise ServerError(
            f"refusing port {port}: that is {reason}. An anchor read has no business on either; "
            "start your own on a 9XXX port (this tool picks one for you if you pass neither "
            "--port nor --server-uri)."
        )


#: The claims :func:`pick_port` took and :func:`release_port` has not dropped, by port. Each is an open lock file, so
#: the claim lives as long as this process does (the read's unit); a claim is never inherited by a child (a Python
#: file is close-on-exec), so a server we start does not keep it past our own exit.
_HELD: Dict[int, IO[str]] = {}


def claim_port(port_range: Optional[List[int]] = None, lock_dir: "str | os.PathLike[str] | None" = None
               ) -> Tuple[int, IO[str]]:
    """``(port, held lock file)``: the first port in the configured range that no other claimant holds and that
    binds now, the two reserved ports excluded. The caller keeps the file open until its server has bound the port
    (or its unit ends) and closes it to release the claim; :func:`pick_port` is the form that keeps it for you."""
    lo, hi = (port_range or [9500, 9599])[:2]
    try:
        got = claim(int(lo), int(hi), PORT_LOCK_DIR if lock_dir is None else lock_dir, skip=RESERVED_PORTS)
    except OSError as exc:      # fail closed: an unclaimed pick would put the race back
        raise ServerError(f"cannot take a port claim in {lock_dir or PORT_LOCK_DIR}: {exc}") from exc
    if got is None:
        raise ServerError(f"no free, unclaimed port in {lo}-{hi}; another anchor read may still be running")
    return got


def pick_port(port_range: Optional[List[int]] = None, lock_dir: "str | os.PathLike[str] | None" = None) -> int:
    """The first free port in the configured range, CLAIMED for this process (see :func:`claim_port`), with the two
    reserved ports excluded.

    Claimed rather than merely "bound and released": the window between a release and the server's own bind is small,
    but two anchor reads (or a read and a Kakuna lane, or two test sessions) landing in it share a server and
    silently mix two measurements. The claim is held until :func:`release_port` or the process ends.
    """
    port, fh = claim_port(port_range, lock_dir)
    _HELD[port] = fh
    return port


def release_port(port: int) -> None:
    """Drop the claim :func:`pick_port` took on ``port`` (a no-op when it holds none): for a caller whose unit ends
    before its process does (a test, a long-lived session)."""
    fh = _HELD.pop(port, None)
    if fh is not None:
        fh.close()


def release_all_ports() -> None:
    """Drop every claim :func:`pick_port` still holds."""
    for port in list(_HELD):
        release_port(port)


class ManagedServer:
    """A server this tool started, stopped by its own PID. The half both transports share.

    Subclasses supply :meth:`argv` (the exact command), :attr:`label` (what the messages call it),
    optionally :meth:`preflight` (a refusal BEFORE anything is spawned, naming the fix) and
    :attr:`ready_marker` (a line the child prints when it is serving).
    """

    #: What the log lines and errors call this server.
    label = "server"
    #: The child's own readiness announcement, or None when a TCP answer is all there is.
    ready_marker: Optional[str] = None
    #: The default basename for the log, so a caller need not know which server it asked for.
    log_name = "server.log"

    def __init__(self, port: int, log_path: Optional[Path] = None,
                 start_timeout_s: float = 120.0) -> None:
        refuse_reserved(port)
        self.port = port
        self.log_path = log_path
        self.start_timeout_s = start_timeout_s
        self.proc: Optional[subprocess.Popen] = None
        #: The PID we started, kept after :meth:`stop` so the teardown line names a real process.
        self.last_pid: Optional[int] = None
        self._log: Optional[IO[str]] = None

    # -- what a subclass supplies -------------------------------------------------------------
    def argv(self) -> List[str]:
        raise NotImplementedError

    def env(self) -> Optional[Dict[str, str]]:
        """The child's environment, or None to inherit this process's."""
        return None

    def preflight(self) -> None:
        """Refuse BEFORE spawning, naming the fix. Default: nothing to check."""

    def version(self) -> str:
        """What is stamped on every row as ``server_version`` — the transport's identity."""
        return ""

    # -- lifecycle ----------------------------------------------------------------------------
    @property
    def uri(self) -> str:
        return server_uri(self.port)

    @property
    def pid(self) -> Optional[int]:
        return self.proc.pid if self.proc is not None else self.last_pid

    def start(self) -> "ManagedServer":
        self.preflight()
        if self.log_path is not None:
            self.log_path.parent.mkdir(parents=True, exist_ok=True)
            self._log = open(self.log_path, "w", buffering=1)
        self.proc = subprocess.Popen(
            self.argv(),
            cwd=str(repo_path()),
            env=self.env(),
            stdout=self._log or subprocess.DEVNULL,
            stderr=subprocess.STDOUT,
            start_new_session=True,
        )
        self.wait_ready()
        return self

    def _announced_ready(self) -> bool:
        """Has the child printed its own readiness line into a log we can read?"""
        if self.ready_marker is None or self.log_path is None or not self.log_path.exists():
            return False
        return self.ready_marker in self.log_path.read_text(errors="replace")

    def _answers_tcp(self) -> bool:
        with socket.socket(socket.AF_INET, socket.SOCK_STREAM) as s:
            s.settimeout(1.0)
            return s.connect_ex(("127.0.0.1", self.port)) == 0

    def wait_ready(self) -> None:
        """Block until the server is SERVING, or raise naming the port and the log tail.

        "The process exists" is not readiness: a client that dials a half-started server sits in
        the connect and the whole series looks dead with nothing to read. Two pieces of evidence,
        and the child's own announcement is preferred where there is one:

        * **a readiness LINE in the log** (``ready_marker``) — printed after the listener is
          bound, so it is at least as strong as a connect, and it costs the server nothing;
        * **a TCP connect** otherwise, which is all a server that announces nothing offers.

        🚨 **The probe is not free on a websocket server.** A bare TCP connect that opens and
        closes without an HTTP request makes `websockets` log `opening handshake failed` with a
        three-deep traceback — measured 2026-09-20, one per start. That is a fabricated ERROR in
        the transport's own log, and "0 ERRORs in the server log" is exactly the criterion the
        front end's validation reads. So a server that announces itself is never TCP-probed.
        """
        deadline = time.time() + self.start_timeout_s
        announces = self.ready_marker is not None and self.log_path is not None
        while time.time() < deadline:
            if self.proc is not None and self.proc.poll() is not None:
                raise ServerError(
                    f"the {self.label} exited immediately (rc={self.proc.returncode}). "
                    + self._log_tail()
                )
            if self._announced_ready() if announces else self._answers_tcp():
                return
            time.sleep(0.5)
        self.stop()
        raise ServerError(
            f"the {self.label} on :{self.port} never answered within {self.start_timeout_s:g}s. "
            + self._log_tail()
        )

    def _log_tail(self, n: int = 15) -> str:
        if self.log_path is None or not self.log_path.exists():
            return "(no server log captured)"
        lines = self.log_path.read_text(errors="replace").splitlines()[-n:]
        return "Last lines of " + str(self.log_path) + ":\n" + "\n".join(lines)

    def stop(self, grace_s: float = 10.0) -> None:
        """Terminate EXACTLY the PID we started. Idempotent; never raises.

        ``last_pid`` survives the stop so a caller can still SAY which PID it reaped — "stopped
        (pid was None)" is not a record of anything.
        """
        proc, self.proc = self.proc, None
        if proc is not None:
            self.last_pid = proc.pid
        if proc is not None and proc.poll() is None:
            proc.terminate()
            try:
                proc.wait(timeout=grace_s)
            except subprocess.TimeoutExpired:
                proc.kill()
                try:
                    proc.wait(timeout=grace_s)
                except subprocess.TimeoutExpired:
                    pass
        if self._log is not None:
            self._log.close()
            self._log = None

    def __enter__(self) -> "ManagedServer":
        return self.start()

    def __exit__(self, *exc: object) -> None:
        self.stop()


class ShowdownServer(ManagedServer):
    """A Showdown server from ``deps/pokemon-showdown``, started and stopped by its own PID.

    The ``--server node`` opt-out: a whole Node process, kept because a differential needs a
    reference transport that is not ours. It is started the ONE way every local Showdown server is
    (:class:`utils.showdown_server.LocalShowdown`): no outgoing connection but loopback (a refused
    attempt is a line in ``<state_dir>/refused_connections.jsonl``), its own generated config and
    its own logs under ``state_dir`` (default ``showdown_server/`` beside the log), bound to
    127.0.0.1. The config is :data:`utils.showdown_server.HEADLESS_CONFIG`: the room lines every
    read on this transport has seen (the main checkout's hand-edited ``config.js``, which a server
    used to read whichever checkout started it).
    """

    label = "Showdown server"
    log_name = "showdown.log"

    def __init__(self, port: int, node: str = "node", log_path: Optional[Path] = None,
                 start_timeout_s: float = 120.0, state_dir: Optional[Path] = None) -> None:
        super().__init__(port, log_path=log_path, start_timeout_s=start_timeout_s)
        self.node = node
        if state_dir is None and log_path is not None:
            state_dir = Path(log_path).parent / "showdown_server"
        self.state_dir = Path(state_dir) if state_dir is not None else None
        self._local: Optional[LocalShowdown] = None

    @property
    def local(self) -> LocalShowdown:
        """The server's launch (argv, environment, state directory). A server that is only DESCRIBED
        (``version()``, the plan) needs no state directory; one that is started does."""
        if self._local is None:
            if self.state_dir is None:
                raise ServerError(
                    "the Showdown server needs a state directory for its config and logs: pass "
                    "state_dir, or a log_path (it then takes showdown_server/ beside the log)")
            try:
                self._local = LocalShowdown(
                    repo_path("deps", "pokemon-showdown"), self.port, self.state_dir, node=self.node,
                    config=HEADLESS_CONFIG, log_path=self.log_path)
            except ShowdownServerError as exc:
                raise ServerError(str(exc)) from exc
        return self._local

    def argv(self) -> List[str]:
        """The exact command. ``--no-security`` is what lets guest accounts battle locally; the
        port is POSITIONAL (Showdown has no ``--port`` flag)."""
        return self.local.argv()

    def env(self) -> Dict[str, str]:
        return self.local.env()

    def preflight(self) -> None:
        try:
            self.local.preflight()
        except ShowdownServerError as exc:
            raise ServerError(str(exc)) from exc

    def start(self) -> "ShowdownServer":
        self.preflight()
        try:
            self.proc = self.local.spawn()
        except ShowdownServerError as exc:
            raise ServerError(str(exc)) from exc
        self.wait_ready()
        return self

    def stop(self, grace_s: float = 10.0) -> None:
        local, proc = self._local, self.proc
        if proc is not None:
            self.last_pid = proc.pid
        self.proc = None
        if local is not None:
            local.stop(grace_s)

    def _log_tail(self, n: int = 15) -> str:
        return self.local.log_tail(n) if self._local is not None else super()._log_tail(n)

    def version(self) -> str:
        return f"showdown:{showdown_pin()}"


#: The front end's forced-end record in a read's directory (``ws_frontend.FORCED_END_SCHEMA``, one JSON line per battle
#: ended by FORCELOSE): what ``main.anchors.runner.forced_end_verdict`` reads, for both placements of our front end.
FORCED_ENDS_NAME = "forced_ends.jsonl"


def arm_forced_ends(path: Optional[Path]) -> None:
    """Start the read's forced-end record EMPTY: its existence is what says the guard was armed (a missing file reads
    BLIND, never clean), and an earlier attempt's records in a reused directory never reach this one."""
    if path is not None:
        path.parent.mkdir(parents=True, exist_ok=True)
        path.write_text("")


class FrontEndServer(ManagedServer):
    """The in-repo websocket front end (:mod:`utils.bridge.ws_frontend`) — **no Node server**.

    Each battle is backed by ONE ``sim_bridge`` child instead of a Showdown server, so the read
    costs one Python process plus one short-lived bridge per battle. The front end is NOT a
    Showdown server and must never be described as one: its deferral list (no ladder, no timer, no
    reconnection) is ``designs/rust_sim/ws_frontend.md``.

    It runs as its own SUBPROCESS rather than a thread of this one, for the reason that made the
    front end exist at all: the opponent owns ``import poke_env``, and the server half must stay
    poke-env-free.

    ``seed_base``/``capture_dir`` are the reproducibility pair — a capture without a seed base is
    NOT replayable, and the front end warns about exactly that at startup.
    """

    label = "ws_frontend"
    log_name = "ws_frontend.log"
    ready_marker = "[ws_frontend] READY"

    def __init__(self, port: int, python: Optional[str] = None, impl: str = "rust",
                 battle_format: str = "gen3ou", seed_base: Optional[int] = None,
                 capture_dir: Optional[Path] = None, log_path: Optional[Path] = None,
                 start_timeout_s: float = 180.0, pair_log: Optional[Path] = None,
                 forced_ends_log: Optional[Path] = None) -> None:
        super().__init__(port, log_path=log_path, start_timeout_s=start_timeout_s)
        self.forced_ends_log = Path(forced_ends_log) if forced_ends_log is not None else None
        self.python = python or sys.executable
        self.impl = impl
        self.battle_format = battle_format
        self.seed_base = seed_base
        self.capture_dir = Path(capture_dir) if capture_dir is not None else None
        # MIRRORED TEAM PAIRS (T17): set => the front end keys each battle's seed by its unordered
        # team pair (`--pair-seeds`) and logs every battle's seed here for the pair verification.
        self.pair_log = Path(pair_log) if pair_log is not None else None

    def argv(self) -> List[str]:
        argv = [self.python, "-m", "utils.bridge.ws_frontend",
                "--port", str(self.port), "--impl", self.impl,
                "--format", self.battle_format]
        if self.seed_base is not None:
            argv += ["--seed-base", str(self.seed_base)]
        if self.capture_dir is not None:
            argv += ["--capture-dir", str(self.capture_dir)]
        if self.pair_log is not None:
            argv += ["--pair-seeds", "--pair-log", str(self.pair_log)]
        if self.forced_ends_log is not None:
            argv += ["--forced-ends-log", str(self.forced_ends_log)]
        return argv

    def env(self) -> Dict[str, str]:
        """``src`` on ``PYTHONPATH``, PREPENDED even when it is already there further down — the
        child is ``python -m``, and in a worktree an
        editable install would otherwise resolve the module out of the MAIN checkout (root
        CLAUDE.md § Python Environment). Everything else is inherited, ``POKESIM_SIM_BRIDGE_BIN``
        included: the bridge binary the child spawns is the one this process was pointed at."""
        env = dict(os.environ)
        src = str(src_root())
        rest = [p for p in env.get("PYTHONPATH", "").split(os.pathsep) if p and p != src]
        env["PYTHONPATH"] = os.pathsep.join([src, *rest])
        return env

    def preflight(self) -> None:
        if self.capture_dir is not None:
            self.capture_dir.mkdir(parents=True, exist_ok=True)
        arm_forced_ends(self.forced_ends_log)

    def version(self) -> str:
        """``ws_frontend@<gen3ai short HEAD>+<the bridge binary that backs each battle>``.

        The binary is named rather than assumed: ``POKESIM_SIM_BRIDGE_BIN`` is how a worktree
        avoids building into the main checkout's ``target/``, and a row that did not say which
        binary played could not tell two ports apart.
        """
        from utils.git import get_git_hash

        try:
            head = get_git_hash(short=True)
        except Exception:                            # noqa: BLE001 - provenance, never a blocker
            head = "unknown"
        binary = os.environ.get("POKESIM_SIM_BRIDGE_BIN") or "cargo:src/rust_sim"
        return f"ws_frontend@{head}+{self.impl}:{binary}"


class InProcessFrontEnd:
    """The websocket front end run INSIDE this process, so OUR side can be an in-process slot
    (``--our-transport core``, P3 of the poke-env retirement; :mod:`main.anchors.core_side`).

    :class:`FrontEndServer` is a subprocess because the process that ran it used to import our
    vendored poke-env for its OWN client; on the core path this process imports no poke-env at all,
    so the server can live here and our slot needs no socket. The peer still connects over a real
    websocket on a 9500–9599 port (8000/8001 refused), and it is stopped by closing the listener
    and reaping every ``sim_bridge`` child it started — there is no PID of ours to kill, because
    the server IS this process. Its log goes to ``ws_frontend.log`` in the read's directory, the
    same file the subprocess wrote, so "0 ERRORs in the server log" reads the same way.
    """

    label = "ws_frontend (in-process)"
    log_name = FrontEndServer.log_name

    def __init__(self, port: int, battle_format: str = "gen3ou", seed_base: Optional[int] = None,
                 capture_dir: Optional[Path] = None, log_path: Optional[Path] = None,
                 pair_log: Optional[Path] = None, host: str = "127.0.0.1", battle_index_base: int = 0,
                 forced_ends_log: Optional[Path] = None) -> None:
        refuse_reserved(port)
        self.port = port
        self.host = host
        #: `--deal-game G`: the front end counts battles from G, so the one battle gets the series' seed for game G
        self.battle_index_base = int(battle_index_base)
        self.battle_format = battle_format
        self.seed_base = seed_base
        self.capture_dir = Path(capture_dir) if capture_dir is not None else None
        self.pair_log = Path(pair_log) if pair_log is not None else None
        self.log_path = log_path
        self.forced_ends_log = Path(forced_ends_log) if forced_ends_log is not None else None
        self.front = None
        self._server = None
        self._handler = None
        self._saved_log: tuple = (0, True)
        self.pid = os.getpid()

    @property
    def uri(self) -> str:
        return server_uri(self.port)

    async def __aenter__(self) -> "InProcessFrontEnd":
        import logging

        from websockets.asyncio.server import serve

        from utils.bridge.seed_spec import derive_seed_from_base, validate_seed_spec
        from utils.bridge.ws_frontend import ShowdownFrontEnd

        if self.seed_base is not None:
            validate_seed_spec(derive_seed_from_base(self.seed_base, 0))
        if self.capture_dir is not None:
            self.capture_dir.mkdir(parents=True, exist_ok=True)
        arm_forced_ends(self.forced_ends_log)
        log = logging.getLogger("ws_frontend")
        self._saved_log = (log.level, log.propagate)
        if self.log_path is not None:
            self.log_path.parent.mkdir(parents=True, exist_ok=True)
            self._handler = logging.FileHandler(self.log_path, mode="w")
            self._handler.setFormatter(logging.Formatter(
                "%(asctime)s %(levelname)s %(name)s %(message)s"))
            log.addHandler(self._handler)
            log.setLevel(logging.INFO)
            log.propagate = False
        self.front = ShowdownFrontEnd(
            impl="rust", battle_format=self.battle_format, seed_base=self.seed_base,
            capture_dir=str(self.capture_dir) if self.capture_dir is not None else None,
            pair_seeds=self.pair_log is not None,
            pair_log=str(self.pair_log) if self.pair_log is not None else None,
            battle_index_base=self.battle_index_base,
            forced_ends_log=str(self.forced_ends_log) if self.forced_ends_log is not None else None)
        self._server = await serve(self.front.handler, self.host, self.port, max_size=None,
                                   ping_interval=None)
        log.info("ws_frontend listening IN-PROCESS — %s (seed_base=%s)", self.uri, self.seed_base)
        log.info("[ws_frontend] READY %s", self.uri)
        return self

    async def __aexit__(self, *exc: object) -> None:
        import logging

        try:
            if self._server is not None:
                self._server.close()
                await self._server.wait_closed()
            if self.front is not None:
                await self.front.close()
        finally:
            if self._handler is not None:
                log = logging.getLogger("ws_frontend")
                log.removeHandler(self._handler)
                self._handler.close()
                self._handler = None
                log.setLevel(self._saved_log[0])
                log.propagate = self._saved_log[1]


def in_process_version() -> str:
    """``server_version`` for the in-process front end — the subprocess form's identity with the
    placement named, so a row says the server and our side shared one process."""
    return FrontEndServer(9500).version().replace("ws_frontend@", "ws_frontend[in-process]@", 1)


def engine_stamp() -> str:
    """The ENGINE a Rust-served cell plays on, ``port=<src>/<n>;env=<src>/<n>``: this checkout's build-stamp keys of
    the ``sim_bridge`` (scope ``port``) and of the env core our ``rust_core_slot`` side loads (scope ``env``). Every
    Rust artifact is refused at resolve / load unless it was built from exactly these sources
    (``utils.rust_env.stamp``), so the tree's keys ARE the binaries'. Under ``POKESIM_ALLOW_STALE_BUILD=1`` they are
    not, and the stamp is empty: a stale run names no engine and no read imports it (``main.reads.engine``)."""
    from utils.rust_env import stamp as ST

    if ST.stale_allowed():
        return ""
    port, n_port = ST.source_hash(scope="port")
    env, n_env = ST.source_hash(scope="env")
    return f"port={port}/{n_port};env={env}/{n_env}"


def showdown_pin() -> str:
    """The pinned submodule commit. Recorded on BOTH transports: the Rust port was ported from
    this tree, and the front end still validates a ``/utm`` team through its ``validate_team.js``.
    """
    try:
        out = subprocess.run(
            ["git", "-C", str(repo_path("deps", "pokemon-showdown")), "rev-parse", "--short",
             "HEAD"], capture_output=True, text=True, timeout=30)
    except (OSError, subprocess.SubprocessError):
        return "unknown"
    return out.stdout.strip() if out.returncode == 0 else "unknown"


def build_server(kind: str, port: int, *, node: str = "node", python: Optional[str] = None,
                 battle_format: str = "gen3ou", seed_base: Optional[int] = None,
                 capture_dir: Optional[Path] = None,
                 out_dir: Optional[Path] = None, pair_log: Optional[Path] = None) -> ManagedServer:
    """The ONE place ``--server`` turns into a process. The log is named after the server, so a
    read's output directory says which transport served it before anything is parsed."""
    if kind not in SERVER_KINDS:
        raise ServerError(f"unknown --server {kind!r} (known: {', '.join(SERVER_KINDS)})")
    if kind == "node":
        cls_log = ShowdownServer.log_name
        return ShowdownServer(
            port, node=node,
            log_path=(out_dir / cls_log) if out_dir is not None else None)
    return FrontEndServer(
        port, python=python, impl="rust", battle_format=battle_format, seed_base=seed_base,
        capture_dir=capture_dir, pair_log=pair_log,
        log_path=(out_dir / FrontEndServer.log_name) if out_dir is not None else None,
        forced_ends_log=(out_dir / FORCED_ENDS_NAME) if out_dir is not None else None)
