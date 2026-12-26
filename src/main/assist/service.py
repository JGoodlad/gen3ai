"""The add-on's service: the reader, the network and the model files, over HTTP, for ONE caller.

Every request is a POST that carries the box's token (constant-time compare; the token is never in a URL and never
logged) and, from a browser, the extension's own origin: any web page can reach a port on this machine, and none may use
it. The request picks a model or a file only by an id looked up in the loaded catalogue, so nothing in it reaches the
filesystem. It binds 127.0.0.1 unless it was started with ``--lan``.

What each route does:

    /v1/hello            what this box is: the catalogue, the reader build, the live-play halt, how many battles are open
    /v1/reader/open      one battle's ``LiveReader`` (the reader ``main.live`` plays through), with what it had read, if any
    /v1/reader/feed      one server message's battle lines -> the decision's frame, or a refusal
    /v1/reader/choose    the choice sent for the open decision
    /v1/reader/label     what the opponent did in the window the previous decision opened (training's own label)
    /v1/reader/close
    /v1/infer            one observation row -> the named arrays of ``main.assist.readout``
    /v1/model/file       one browser file of a catalogue model
    /v1/halt             a refusal met by the extension's own (in-browser) reader, recorded as a T28 halt
    /v1/save             one piece of one of the owner's games: games on Showdown only (``saved_games.py``)
    /v1/save/other       one piece of a test game (not on Showdown) into a folder of its own, never the owner's
    /v1/game             one of the owner's OWN saved games, by its id, for the look-back: its compact copy, and the
                         box's one question about it when there is one. Read only: it writes nothing
    /v1/sets             the opposing Pokemon's likely moves from THE LADDER SET TABLE (``ladder_sets.py``), for games
                         on the public server only (``--set-table-for-test-servers``, for the bench: any game)

A reader refusal records the T28 halt exactly as ``main.live`` does, and while a halt is active no reader opens.
"""
from __future__ import annotations

import base64
import hmac
import ipaddress
import json
import os
import re
import secrets
import socket
import sys
import threading
import time
from collections import OrderedDict
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from pathlib import Path
from typing import Any, Callable, Dict, List, Optional, Sequence, Tuple

import numpy as np

from main.assist.catalogue import CatalogueError, Model, catalogue_key, load_catalogue
from main.assist.ladder_sets import LadderSets, sets_route
from main.assist.saved_games import SaveError, Saver, game_file, lookback, read_ask, read_game, read_review
from main.live.halt import read_halt, record_halt
from main.live.reader import LiveReader, ReaderRefusal, is_room_line

ENTRY_POINT = "main.assist"
#: The extension's id: fixed by the public ``key`` in ``extension/manifest.json`` (``manifest_test`` derives it).
EXTENSION_ID = "aobigjmlkibeebahkiaehklpaplaaejj"
DEFAULT_PORT = 9371
MAX_BODY = 4 << 20
#: Live battles held at once; one more drops the least recently used reader.
MAX_READERS = 16
MAX_LOADED_MODELS = 2
#: A held reader counts as an OPEN battle while it was fed or answered this recently. Nothing is closed at this age: it is
#: only what `open_battles` counts, so a tab closed in the middle of a battle does not hold an update back for ever.
OPEN_IDLE_S = 1800.0
SOCKET_TIMEOUT_S = 75


class ApiError(Exception):
    def __init__(self, status: int, code: str, message: str, **more: Any) -> None:
        super().__init__(message)
        self.status, self.code, self.message, self.more = status, code, message, more


# -- the token --------------------------------------------------------------------------------------------------------
def token_path() -> Path:
    env = os.environ.get("GEN3AI_ASSIST_TOKEN_FILE")
    return Path(env) if env else Path.home() / ".local" / "state" / "gen3ai" / "assist_token"


def load_token(*, rotate: bool = False) -> str:
    """The per-install secret, made on first use, readable by this user only."""
    p = token_path()
    if not rotate and p.exists():
        tok = p.read_text().strip()
        if len(tok) >= 32:
            return tok
    p.parent.mkdir(parents=True, exist_ok=True)
    tok = secrets.token_urlsafe(32)
    tmp = p.with_name(p.name + f".tmp{os.getpid()}")
    fd = os.open(tmp, os.O_WRONLY | os.O_CREAT | os.O_TRUNC, 0o600)
    with os.fdopen(fd, "w") as fh:
        fh.write(tok + "\n")
    os.replace(tmp, p)
    return tok


# -- the readers ------------------------------------------------------------------------------------------------------
class ReaderSession:
    """One battle's reader. Writes are numbered, so a retried request is answered from memory, never fed twice."""

    def __init__(self, sid: str, room: str, reader: LiveReader) -> None:
        self.sid, self.room, self.reader = sid, room, reader
        self.lock = threading.Lock()
        self.n = 0
        self.last: Optional[Dict[str, Any]] = None
        self.stream: List[str] = []
        self.touched = time.monotonic()
        self.log: List[Dict[str, Any]] = []      # with --record: what it was asked, and every frame it gave

    def step(self, n: int, do: Callable[[], Dict[str, Any]]) -> Dict[str, Any]:
        with self.lock:
            self.touched = time.monotonic()
            if n == self.n and self.last is not None:
                return self.last
            if n != self.n + 1:
                raise ApiError(409, "order", f"write {n} after write {self.n}: a message was lost")
            self.last = do()
            self.n = n
            return self.last


class ReaderPool:
    def __init__(self, factory: Callable[[], LiveReader] = LiveReader, record: Optional[Path] = None) -> None:
        self.factory = factory
        self.record = record
        self._lock = threading.Lock()
        self._by_id: "OrderedDict[str, ReaderSession]" = OrderedDict()

    def open(self, room: str, side: str, name: str, team: Optional[str]) -> ReaderSession:
        reader = self.factory()
        s = ReaderSession(secrets.token_hex(12), room, reader)
        try:
            reader.open(side, name, team)
        except ReaderRefusal:
            reader.close()
            raise
        dropped: List[ReaderSession] = []
        with self._lock:
            self._by_id[s.sid] = s
            while len(self._by_id) > MAX_READERS:
                dropped.append(self._by_id.popitem(last=False)[1])
        for d in dropped:
            self._end(d)
        return s

    def _end(self, s: ReaderSession) -> None:
        with s.lock:
            s.reader.close()
            if self.record is not None and s.log:
                self.record.mkdir(parents=True, exist_ok=True)
                (self.record / f"{re.sub(r'[^a-z0-9-]', '_', s.room)}.{s.sid}.json").write_text(json.dumps(s.log))

    def get(self, sid: Any) -> ReaderSession:
        with self._lock:
            s = self._by_id.get(sid) if isinstance(sid, str) else None
            if s is None:
                raise ApiError(410, "gone", "this battle's reader is no longer held (the box restarted, or it was dropped)")
            self._by_id.move_to_end(s.sid)
            return s

    def close(self, sid: Any) -> None:
        with self._lock:
            s = self._by_id.pop(sid, None) if isinstance(sid, str) else None
        if s is not None:
            self._end(s)

    def open_count(self) -> int:
        """Battles open NOW: readers this pool holds (opened, not closed, not dropped for a 17th) that were fed or
        answered within :data:`OPEN_IDLE_S`. A number and nothing else."""
        now = time.monotonic()
        with self._lock:
            return sum(1 for s in self._by_id.values() if now - s.touched <= OPEN_IDLE_S)

    def close_all(self) -> None:
        with self._lock:
            sids = list(self._by_id)
        for sid in sids:
            self.close(sid)


# -- the network ------------------------------------------------------------------------------------------------------
class Engine:
    """The loaded networks (CPU only), one forward at a time."""

    def __init__(self, models: Dict[str, Model]) -> None:
        self.models = models
        self._lock = threading.Lock()
        self._loaded: "OrderedDict[str, Any]" = OrderedDict()

    def readout(self, model_id: str) -> Any:
        with self._lock:
            return self._readout(model_id)

    def _readout(self, model_id: str) -> Any:
        key = self.models[model_id].sha256
        if key not in self._loaded:
            from main.assist.readout import build_readout
            from main.live.policy import ModelPolicy
            self._loaded[key] = build_readout(ModelPolicy(str(self.models[model_id].path)).model.policy)
            while len(self._loaded) > MAX_LOADED_MODELS:
                self._loaded.popitem(last=False)
        self._loaded.move_to_end(key)
        return self._loaded[key]

    def infer(self, model_id: str, row: np.ndarray, mask: np.ndarray) -> Dict[str, np.ndarray]:
        from main.assist.readout import run_row
        with self._lock:
            mod = self._readout(model_id)
            want = int(mod.policy.observation_space["observation"].shape[0])
            if row.shape != (want,) or mask.shape != (11,):
                raise ApiError(400, "shape", f"row {row.shape} / mask {mask.shape}; this model reads ({want},) and (11,)")
            return run_row(mod, row, mask)


def encode_arrays(out: Dict[str, np.ndarray]) -> Dict[str, Any]:
    return {k: {"shape": list(v.shape), "dtype": "f4" if v.dtype == np.float32 else "i4",
                "b64": base64.b64encode(v.astype("<f4" if v.dtype == np.float32 else "<i4").tobytes()).decode()}
            for k, v in out.items()}


# -- the routes -------------------------------------------------------------------------------------------------------
def _str(body: Dict[str, Any], key: str, limit: int = 4000) -> str:
    v = body.get(key)
    if not isinstance(v, str) or len(v) > limit:
        raise ApiError(400, "bad_request", f"{key!r} must be a string of at most {limit} characters")
    return v


def _lines(v: Any) -> List[str]:
    if not isinstance(v, list) or len(v) > 5000 or not all(isinstance(x, str) for x in v):
        raise ApiError(400, "bad_request", "'lines' must be a list of strings")
    return v


def reader_build() -> str:
    """The commit this checkout's reader is built from (what a halt marker names too)."""
    from utils.git import get_git_hash
    return get_git_hash()


# -- this box's own names -----------------------------------------------------------------------------------------------
_HOSTNAME = re.compile(r"[a-z0-9](?:[a-z0-9-]{0,61}[a-z0-9])?(?:\.[a-z0-9](?:[a-z0-9-]{0,61}[a-z0-9])?)*")


def _hostname_forms() -> List[str]:
    """The machine's own name as a browser can type it, lower case: the name itself, its first label (what a router's DNS
    or Windows name lookup answers to) and ``<first label>.local`` (mDNS: what a Mac or a phone uses). No lookup is made."""
    name = socket.gethostname().strip().lower()
    if not _HOSTNAME.fullmatch(name) or name == "localhost":
        return []
    short = name.split(".")[0]
    return list(dict.fromkeys((name, short, short + ".local")))


def own_hosts(lan: Optional[str]) -> Tuple[str, ...]:
    """Every name a browser on the home network can address THIS box by: the ONE list behind ``Service.private``.

    The loopback address, the network address the caller found (``lan_address()``), the hostname forms above, and the
    fully qualified name only when it is this machine's name inside a domain (first label equal) AND every address it
    resolves to here is the loopback or ``lan``. Each is compared whole and in lower case; nothing comes from a request,
    and there is no wildcard and no suffix match, so a public server or a look-alike name can never be on the list.
    Called once at start: the qualified name costs one resolver lookup."""
    names = _hostname_forms()
    out = ["127.0.0.1"] + ([lan] if lan else []) + names
    if names:
        try:
            fqdn = socket.getfqdn().strip().lower()
            if _HOSTNAME.fullmatch(fqdn) and fqdn.startswith(names[0].split(".")[0] + ".") and fqdn not in out:
                addrs = socket.gethostbyname_ex(fqdn)[2]
                if addrs and all(a == lan or ipaddress.ip_address(a).is_loopback for a in addrs):
                    out.append(fqdn)
        except (OSError, ValueError):       # no such name, or no resolver: the name is not vouched for, so it is left out
            pass
    return tuple(out)


def save_route(saver: Saver, body: Dict[str, Any]) -> Dict[str, Any]:
    """``/v1/save`` (the owner's folder) or ``/v1/save/other`` (test games): one piece of one game (``saved_games.py``).
    Said twice, it is written once."""
    try:
        return saver.save(body)
    except SaveError as exc:
        raise ApiError(exc.status, exc.code, exc.message, **exc.more) from None


def game_route(saver: Saver, body: Dict[str, Any]) -> Dict[str, Any]:
    """``/v1/game``: one of the owner's own saved games for the look-back. The request names a game only by its ID, which
    must be exactly 20 hex digits, so it can reach nothing but that game's own file in the games folder; the file is
    read through ``saved_games.read_game`` (every hash and the chain verified) and nothing is written. The answer is the
    compact look-back copy (``saved_games.lookback``: no raw array of the network), ``ask``: the object of a
    well-formed ``<game id>.ask.json`` beside the game's file, or null, and ``review``: the box's written review of the
    game as plain text (``read_review``), or null."""
    gid = body.get("game")
    if not isinstance(gid, str) or not re.fullmatch(r"[0-9a-f]{20}", gid):
        raise ApiError(400, "bad_request", "'game' must be a game's id: 20 hex digits")
    path = game_file(saver.root, gid)
    if path is None:
        raise ApiError(404, "no_game", "this box holds no such game")
    try:
        game = read_game(path)
    except (OSError, ValueError) as exc:
        raise ApiError(500, "damaged", f"the saved file of game {gid} cannot be read: {exc}") from None
    return {"game": gid, "lookback": lookback(game), "ask": read_ask(saver.root, gid), "review": read_review(saver.root, gid)}


class _NoReaders:
    def close_all(self) -> None:
        pass


def save_routes(saver: Saver, other: Saver) -> Dict[str, Callable[[Dict[str, Any]], Dict[str, Any]]]:
    """The two save routes, each with its own folder: a piece is never handed from one to the other."""
    if other.other is not True or saver.other is not False or other.root.resolve() == saver.root.resolve():
        raise ValueError("the test games' saver must be an other=True saver with a folder of its own")
    return {"/v1/save": lambda body: save_route(saver, body), "/v1/save/other": lambda body: save_route(other, body)}


class SaveOnly:
    """``python -m main.assist save``: the same server with the two save routes only. No model, no reader, nothing else."""

    def __init__(self, saver: Optional[Saver] = None, other: Optional[Saver] = None) -> None:
        self.saver = saver or Saver()
        self.other = other or Saver(other=True)
        self.pool = _NoReaders()
        self.routes: Dict[str, Callable[[Dict[str, Any]], Dict[str, Any]]] = save_routes(self.saver, self.other)

    def file_of(self, body: Dict[str, Any]) -> Path:
        raise ApiError(404, "route", "no such route")


class Service:
    """The routes, as plain functions of a parsed body (the tests call :meth:`handle` with no socket)."""

    def __init__(self, best: str, models: List[Model], *, pool: Optional[ReaderPool] = None, engine: Optional[Any] = None,
                 private_ports: Sequence[int] = (), own_hosts: Sequence[str] = (), saver: Optional[Saver] = None,
                 other: Optional[Saver] = None, sets: Optional[LadderSets] = None, sets_error: Optional[str] = None,
                 set_test_flag: bool = False) -> None:
        self.best = best
        # THE LADDER SET TABLE (`ladder_sets.py`), loaded and hash-checked by the caller; None: this box has none (and
        # `sets_error` says why, when it was refused). `set_test_flag`: --set-table-for-test-servers, for the bench only
        self.sets, self.sets_error, self.set_test_flag = sets, sets_error, bool(set_test_flag)
        self.saver = saver or Saver()
        self.other = other or Saver(other=True)
        # Showdown servers on THIS box (the demo's): treated like a local one. Built from this box's own addresses, never
        # from a request, so a public server can never be on the list.
        self.private = [f"{h}:{int(p)}" for h in own_hosts for p in private_ports]
        self.models = {m.id: m for m in models}
        self.pool = pool or ReaderPool()
        self.engine = engine or Engine(self.models)
        self.build = reader_build()
        self.catalogue_error: Optional[str] = None
        self._catalogue_key = catalogue_key()
        self._catalogue_lock = threading.Lock()
        self.routes: Dict[str, Callable[[Dict[str, Any]], Dict[str, Any]]] = {
            "/v1/hello": self.hello, "/v1/reader/open": self.reader_open, "/v1/reader/feed": self.reader_feed,
            "/v1/reader/choose": self.reader_choose, "/v1/reader/label": self.reader_label,
            "/v1/reader/close": self.reader_close, "/v1/infer": self.infer, "/v1/halt": self.halt,
            **save_routes(self.saver, self.other),
            "/v1/game": lambda body: game_route(self.saver, body),
            "/v1/sets": lambda body: sets_route(self.sets, self.set_test_flag, body),
        }

    # the T28 halt ------------------------------------------------------------------------------------------------
    @staticmethod
    def halt_state() -> Optional[Dict[str, Any]]:
        rec = read_halt()
        if rec is None:
            return None
        return {"reason": rec.get("reason", rec.get("unreadable")), "battle": rec.get("battle_id"),
                "time": rec.get("time"), "entry_point": rec.get("entry_point")}

    def _refuse_if_halted(self) -> None:
        h = self.halt_state()
        if h is not None:
            raise ApiError(423, "halted", f"live play is halted: {h['reason']} (battle {h['battle']}, {h['time']}). "
                           "It stays halted until the cause is fixed: python -m main.live.halt status")

    def _refused(self, exc: ReaderRefusal, room: str, offending: List[str], stream: List[str]) -> ApiError:
        record_halt(reason=f"the reader refused the input ({exc.kind}): {exc}", entry_point=ENTRY_POINT, battle_id=room,
                    offending_lines=offending, stream=stream, exc=exc)
        print(f"[assist] READER REFUSAL in {room}: {exc}; live play is halted (T28)", file=sys.stderr, flush=True)
        return ApiError(422, "refused", f"the reader refused this battle's input: {exc}")

    def follow_catalogue(self) -> None:
        """Read the hand-set catalogue again when the file (or a built browser bundle) changed. A bad edit keeps the last
        good catalogue and is reported to the settings page."""
        with self._catalogue_lock:
            key = catalogue_key()
            if key == self._catalogue_key:
                return
            self._catalogue_key = key
            try:
                best, models = load_catalogue()
            except CatalogueError as exc:
                self.catalogue_error = str(exc)
                print(f"[assist] the catalogue was edited and cannot be used: {exc}", file=sys.stderr, flush=True)
                return
            self.catalogue_error, self.best = None, best
            for gone in set(self.models) - {m.id for m in models}:
                del self.models[gone]
            self.models.update({m.id: m for m in models})
            print(f"[assist] catalogue read again: best is {self.models[best].name}", flush=True)

    # routes ------------------------------------------------------------------------------------------------------
    def hello(self, body: Dict[str, Any]) -> Dict[str, Any]:
        self.follow_catalogue()
        return {"service": "gen3ai-assist", "api": 1, "catalogue_error": self.catalogue_error, "reader_build": self.build, "best": self.best,
                "models": [m.public() for m in self.models.values()], "halt": self.halt_state(), "private": self.private,
                "open_battles": self.pool.open_count(),
                # (the add-on asks /v1/sets only of a box that says it has the table: an older box says nothing here)
                "sets": None if self.sets is None else {**self.sets.about(), "test_flag": self.set_test_flag},
                "sets_error": self.sets_error}

    def reader_open(self, body: Dict[str, Any]) -> Dict[str, Any]:
        self._refuse_if_halted()
        room, side, name, team = _str(body, "room", 200), _str(body, "side", 2), _str(body, "name", 100), body.get("team")
        if side not in ("p1", "p2") or not isinstance(team, str) or not team or len(team) > 20000:
            raise ApiError(400, "bad_request", "'side' must be p1 / p2 and 'team' the packed team")
        ops = body.get("ops") or []
        if not isinstance(ops, list) or len(ops) > 20000:
            raise ApiError(400, "bad_request", "'ops' must be a list of operations")
        try:
            s = self.pool.open(room, side, name, team)
        except ReaderRefusal as exc:
            raise self._refused(exc, room, [], []) from exc
        out: Dict[str, Any] = {"sid": s.sid, "frame": None, "at": None, "label": None}
        for i, op in enumerate(ops):            # a battle read before, replayed in order into this new reader
            if not isinstance(op, dict):
                raise ApiError(400, "bad_request", "an operation must be an object")
            if "c" in op:
                self._choose(s, _str(op, "c", 200))
                continue
            fed = self._feed(s, _lines(op.get("w")))
            if fed["frame"] is not None:
                out.update(frame=fed["frame"], at=i)
        if out["frame"] is not None:
            out["label"] = self._label(s)
        return out

    def _feed(self, s: ReaderSession, lines: List[str]) -> Dict[str, Any]:
        if any(ln == "" or is_room_line(ln) for ln in lines):
            raise ApiError(400, "bad_request", "a room line reached the reader route: the caller strips them")
        s.stream.extend(lines)
        try:
            frame = s.reader.feed(lines)
        except ReaderRefusal as exc:
            raise self._refused(exc, s.room, lines, s.stream) from exc
        raw = frame.raw if frame is not None else None
        if self.pool.record is not None:
            s.log.append({"w": lines, "frame": raw})
        return {"turn": s.reader.turn, "frame": raw}

    def _choose(self, s: ReaderSession, token: str) -> Dict[str, Any]:
        try:
            s.reader.choose(token)
        except ReaderRefusal as exc:
            raise self._refused(exc, s.room, [token], s.stream) from exc
        if self.pool.record is not None:
            s.log.append({"c": token})
        return {}

    def _label(self, s: ReaderSession) -> Optional[Dict[str, Any]]:
        try:
            return s.reader.intent_label()[1]
        except ReaderRefusal as exc:
            raise self._refused(exc, s.room, ["LABEL"], s.stream) from exc

    def reader_feed(self, body: Dict[str, Any]) -> Dict[str, Any]:
        self._refuse_if_halted()
        s, lines = self.pool.get(body.get("sid")), _lines(body.get("lines"))
        return s.step(int(body.get("n", 0)), lambda: self._feed(s, lines))

    def reader_choose(self, body: Dict[str, Any]) -> Dict[str, Any]:
        s, token = self.pool.get(body.get("sid")), _str(body, "token", 200)
        return s.step(int(body.get("n", 0)), lambda: self._choose(s, token))

    def reader_label(self, body: Dict[str, Any]) -> Dict[str, Any]:
        s = self.pool.get(body.get("sid"))
        with s.lock:
            return {"label": self._label(s)}

    def reader_close(self, body: Dict[str, Any]) -> Dict[str, Any]:
        self.pool.close(body.get("sid"))
        return {}

    def _model(self, body: Dict[str, Any]) -> Model:
        m = self.models.get(_str(body, "model", 100))
        if m is None:
            raise ApiError(404, "no_model", "this box's catalogue has no such model")
        return m

    def infer(self, body: Dict[str, Any]) -> Dict[str, Any]:
        m = self._model(body)
        try:
            row = np.frombuffer(base64.b64decode(_str(body, "row", 100000), validate=True), dtype="<f4")
            mask = np.asarray(body.get("mask"), dtype=np.float32)
        except (ValueError, TypeError) as exc:
            raise ApiError(400, "bad_request", f"row / mask: {exc}") from exc
        t = time.perf_counter()
        out = self.engine.infer(m.id, row, mask)
        return {"model": m.id, "sha256": m.sha256, "ms": round((time.perf_counter() - t) * 1000, 1),
                "outputs": encode_arrays(out)}

    def halt(self, body: Dict[str, Any]) -> Dict[str, Any]:
        room, reason = _str(body, "room", 200), _str(body, "reason")
        p = record_halt(reason=f"[in-browser reader] {reason}", entry_point=ENTRY_POINT + " (browser)", battle_id=room,
                        offending_lines=_lines(body.get("offending") or []), stream=_lines(body.get("stream") or []))
        print(f"[assist] the in-browser reader refused {room}: {reason}; halt recorded in {p}", file=sys.stderr, flush=True)
        return {"halt": self.halt_state()}

    def file_of(self, body: Dict[str, Any]) -> Path:
        m = self._model(body)
        p = m.files.get(_str(body, "file", 100))
        if p is None:
            raise ApiError(404, "no_file", "that model has no such browser file")
        return p


# -- HTTP -------------------------------------------------------------------------------------------------------------
def host_ok(host: str) -> bool:
    """A Host header that names this box directly. A DNS name that was pointed here (rebinding) is refused."""
    name = re.sub(r":\d+$", "", host.strip()).strip("[]").lower()
    if name == "localhost" or name in _hostname_forms():
        return True
    try:
        ipaddress.ip_address(name)
        return True
    except ValueError:
        return False


def make_handler(svc: Service, token: str, origin: str) -> type:
    want = f"Bearer {token}".encode()

    class Handler(BaseHTTPRequestHandler):
        protocol_version = "HTTP/1.1"
        timeout = SOCKET_TIMEOUT_S
        wbufsize = 1 << 16                 # one segment per reply: header and body apart cost 40 ms of Nagle each
        disable_nagle_algorithm = True
        server_version, sys_version = "gen3ai-assist", ""

        def log_message(self, fmt: str, *args: Any) -> None:  # one quiet line per refusal is printed by _error
            pass

        def _cors(self) -> None:
            if self.headers.get("Origin") == origin:
                self.send_header("Access-Control-Allow-Origin", origin)
                self.send_header("Vary", "Origin")

        def _send(self, status: int, obj: Dict[str, Any]) -> None:
            data = json.dumps(obj).encode()
            self.send_response(status)
            self._cors()
            self.send_header("Content-Type", "application/json")
            self.send_header("Content-Length", str(len(data)))
            self.send_header("Cache-Control", "no-store")
            self.end_headers()
            self.wfile.write(data)

        def _error(self, status: int, code: str, message: str) -> None:
            self.close_connection = True      # the body may not have been read
            self._send(status, {"error": {"code": code, "message": message}})

        def _gate(self) -> Optional[Tuple[int, str, str]]:
            org = self.headers.get("Origin")
            if org is not None and org != origin:
                return 403, "origin", "this service answers the add-on only"
            if not host_ok(self.headers.get("Host", "")):
                return 403, "host", "address this box by its IP address or its own name"
            return None

        def do_OPTIONS(self) -> None:  # the browser's preflight; it carries no token by design
            if self._gate() is not None or self.headers.get("Origin") != origin:
                self._error(403, "origin", "this service answers the add-on only")
                return
            self.send_response(204)
            self._cors()
            self.send_header("Access-Control-Allow-Methods", "POST")
            self.send_header("Access-Control-Allow-Headers", "authorization, content-type")
            self.send_header("Access-Control-Allow-Private-Network", "true")
            self.send_header("Access-Control-Max-Age", "600")
            self.send_header("Content-Length", "0")
            self.end_headers()

        def do_GET(self) -> None:
            self._error(405, "method", "POST only")

        def do_POST(self) -> None:
            bad = self._gate()
            if bad is not None:
                self._error(*bad)
                return
            if not hmac.compare_digest(self.headers.get("Authorization", "").encode("utf-8", "replace"), want):
                time.sleep(0.2)
                self._error(401, "token", "wrong or missing token")
                return
            try:
                n = int(self.headers.get("Content-Length", "0"))
            except ValueError:
                n = -1
            if not 0 <= n <= MAX_BODY:
                self._error(413, "size", "request too large")
                return
            try:
                body = json.loads(self.rfile.read(n) or b"{}")
                if not isinstance(body, dict):
                    raise ValueError("not an object")
            except ValueError:
                self._error(400, "json", "the body is not a JSON object")
                return
            try:
                if self.path == "/v1/model/file":
                    self._file(svc.file_of(body))
                    return
                route = svc.routes.get(self.path)
                if route is None:
                    raise ApiError(404, "route", "no such route")
                self._send(200, route(body))
            except ApiError as exc:
                self._send(exc.status, {"error": {"code": exc.code, "message": exc.message, **exc.more}})
            except (BrokenPipeError, ConnectionResetError):
                self.close_connection = True
            except Exception as exc:  # noqa: BLE001 - a bug here is reported to the panel, which then shows no advice
                import traceback
                traceback.print_exc()
                self._error(500, "internal", f"{type(exc).__name__}: {exc}")

        def _file(self, path: Path) -> None:
            with open(path, "rb") as fh:
                size = os.fstat(fh.fileno()).st_size
                self.send_response(200)
                self._cors()
                self.send_header("Content-Type", "application/octet-stream")
                self.send_header("Content-Length", str(size))
                self.end_headers()
                while chunk := fh.read(1 << 20):
                    self.wfile.write(chunk)

    return Handler


class AssistServer(ThreadingHTTPServer):
    daemon_threads = True
    request_queue_size = 32

    def __init__(self, svc: Service, *, host: str, port: int, token: str, origin: str) -> None:
        from utils.ports import RESERVED_PORTS
        if port in RESERVED_PORTS:
            raise ValueError(f"port {port} is reserved: {RESERVED_PORTS[port]}")
        self.svc = svc
        super().__init__((host, port), make_handler(svc, token, origin))

    def handle_error(self, request: Any, client_address: Any) -> None:
        if not isinstance(sys.exc_info()[1], (ConnectionError, TimeoutError)):      # a tab that closed is not an error
            super().handle_error(request, client_address)

    def stop(self) -> None:
        """From another thread: stop serving, then close."""
        self.shutdown()
        self.server_close()

    def server_close(self) -> None:
        super().server_close()
        self.svc.pool.close_all()
