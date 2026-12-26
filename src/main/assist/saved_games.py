"""The owner's saved games: what the add-on sends turn by turn, checked and kept on this box.

One file per game, ``<game id>.jsonl`` in :func:`games_dir` (games on Showdown, the owner's) or :func:`other_games_dir` (test
games: anything else, saved only when the add-on's setting "save other games too" is on): JSON Lines, append-only. A line is a PIECE HEADER (it has
``"piece"``) followed by that piece's events, exactly ``bytes`` bytes whose sha256 the header states; each header names
the piece before it by hash. This folder's ``README.md`` describes the format, under its heading on saved games; :func:`read_game` is the way in.

The browser replaces the opponent's name and nicknames before it stores anything. This module checks again before it
writes (:func:`why_not`): a piece holding a chat line, a keyword outside :data:`KEEP`, a room id, or the other seat
under any name but :data:`OPPONENT` or a species is refused whole, and nothing of it reaches the disk.

The rules (which lines are kept, which are dropped and as what) live here once; ``tables.json`` carries them to the
add-on (``extension/save.js``).
"""
import gzip
import hashlib
import hmac
import json
import os
import re
import threading
import time
from pathlib import Path
from typing import Any, Dict, FrozenSet, List, Optional, Tuple

FORMAT, VERSION = "gen3ai-owner-game", 1
#: What the other player is called in a saved game, wherever their name stood.
OPPONENT = "Opponent"
#: A piece's events, in bytes. (A request to the service may be 4 MB; the events travel as one JSON string inside it.)
MAX_PIECE = 3 << 20
DEFAULT_CAP_GB = 5.0
#: How much the test games (:func:`other_games_dir`) may fill.
DEFAULT_OTHER_CAP_GB = 1.0

#: Lines that are NOT kept, and what the marker left in their place says. Everything a room adds around a battle.
DROP: Dict[str, str] = {
    **{k: "chat" for k in ("c", "c:", "chat", ":")},
    **{k: "join" for k in ("j", "J", "join", "l", "L", "leave", "n", "N", "name")},
    **{k: "timer" for k in ("inactive", "inactiveoff")},
    **{k: "room" for k in ("raw", "html", "uhtml", "uhtmlchange", "notify", "tempnotify", "tempnotifyoff", "hidelines",
                           "unlink", "badge", "deinit", "noinit", "expire", "askreg", "bigerror", "popup", "debug",
                           "split", "showteam")},
}
#: Lines that ARE kept: the battle protocol's own (every keyword the simulator's schema knows that is not in DROP),
#: ``init`` and ``title`` from the room, and the bare ``|`` (keyword ``""``), the simulator's divider.
KEEP: FrozenSet[str] = frozenset("""
 -ability -activate -anim -block -boost -burst -center -clearallboost -clearboost -clearnegativeboost
 -clearpositiveboost -combine -copyboost -crit -curestatus -cureteam -damage -end -endability -enditem -fail
 -fieldactivate -fieldend -fieldstart -formechange -heal -hint -hitcount -immune -invertboost -item -mega -message
 -miss -mustrecharge -notarget -nothing -ohko -prepare -primal -resisted -setboost -sethp -sideend -sidestart
 -singlemove -singleturn -start -status -supereffective -swapboost -swapsideconditions -terastallize -transform
 -unboost -waiting -weather -zbroken -zpower cant clearpoke crit detailschange drag error faint gametype gen immune
 init message move player poke rated replace request resisted rule sentchoice start supereffective swap switch t:
 teampreview teamsize tie tier title turn upkeep win zbroken
""".split()) | {""}
#: In these lines ``p2: NAME`` is the SIDE (the player's name); everywhere else it is a Pokemon that is not active.
SIDE_IDENTS = frozenset({"-sidestart", "-sideend", "-swapsideconditions"})
#: Lines whose fields are not looked into for Pokemon: they hold our own side only, or fixed text.
VERBATIM = frozenset({"", "request", "sentchoice", "t:", "init", "-hint", "gametype", "gen", "tier", "rule", "teamsize",
                      "start", "upkeep", "turn", "tie", "clearpoke", "teampreview"})
#: A ``-message`` / ``message`` is kept only when it is a player's name followed by one of these (the server's own).
MESSAGES = (" forfeited.", " lost due to inactivity.", " forfeited by changing their name.",
            " lost by having an inappropriate name.")
#: An ``error`` is kept only when it answers a choice of ours.
ERRORS = ("[Invalid choice]", "[Unavailable choice]")
#: What a client sends to a battle room that is saved: the choices.
SENT = re.compile(r"^/(choose|move|switch|undo|forfeit|team)\b")

IDENT = re.compile(r"^(\[of\] )?(p[12])([a-c]?): (.*)$")
ROOM_ID = re.compile(r"battle-[a-z0-9]+-[0-9]+")
GAME_ID = re.compile(r"^[0-9a-f]{20}$")
SHA = re.compile(r"^[0-9a-f]{64}$")
#: ``shown``: what the panel was drawn from. ``mark`` and ``note`` are the owner's own: a tap, and words typed in the
#: look-back (a reason for a choice, an answer to the box's question). Both may follow ``end``, so a game's file can
#: grow after the battle is over.
EVENTS = frozenset({"head", "in", "out", "advice", "shown", "screen", "decision", "end", "gap", "mark", "note"})
HEAD_KEYS = frozenset({"seq", "k", "t", "v", "model", "where", "side", "name", "rated", "format", "team", "versions", "backend",
                       "joined_at_turn", "settings", "rejoin"})


#: SHOWDOWN'S OWN HOSTS, the one list (the add-on reads it from ``tables.json``, written from :func:`rules`). From Showdown's
#: published client, https://play.pokemonshowdown.com/config/config.js, read on 2026-12-25: the page's host is
#: ``Config.routes.client``, the game server's host ``Config.defaultserver.host``. A game is Showdown's only when its page
#: is on ``page`` AND its game connection on ``server``; anything else is not saved by default, and never into the owner's
#: folder. When Showdown moves a host, games stop being saved and the add-on says so on the panel and in "Ready".
SHOWDOWN_HOSTS: Dict[str, Tuple[str, ...]] = {"page": ("play.pokemonshowdown.com",), "server": ("sim3.psim.us",)}
#: A host name as the head carries it: a name or an address, never a port, a path or a scheme.
HOST = re.compile(r"^(?:[a-z0-9](?:[a-z0-9-]{0,61}[a-z0-9])?(?:\.[a-z0-9](?:[a-z0-9-]{0,61}[a-z0-9])?)*|\[[0-9a-f:.]{2,45}\])$")


def rules() -> Dict[str, Any]:
    """The rules as ``tables.json`` carries them to the add-on."""
    return {"opponent": OPPONENT, "keep": sorted(KEEP), "drop": dict(sorted(DROP.items())), "side_idents": sorted(SIDE_IDENTS),
            "verbatim": sorted(VERBATIM), "messages": list(MESSAGES), "errors": list(ERRORS), "max_piece": MAX_PIECE,
            "hosts": {k: list(v) for k, v in SHOWDOWN_HOSTS.items()}}


def hosts_of(head: Dict[str, Any]) -> Optional[Dict[str, Any]]:
    """The hosts a game's head names (``settings.hosts``: {page, server}), or None when it names none (an add-on before
    1.4.1). They sit inside ``settings`` because the 1.2.2 box refuses any head key it does not know."""
    s = head.get("settings")
    return s.get("hosts") if isinstance(s, dict) and "hosts" in s else None


def is_showdown(head: Dict[str, Any]) -> bool:
    """Whether a game's head says it was played on Showdown: both hosts on :data:`SHOWDOWN_HOSTS`, or, from an add-on before
    1.4.1 (no hosts), ``where: "public"``. Hosts that are there but not both listed are not Showdown's, whatever ``where`` says."""
    h = hosts_of(head)
    if h is None:
        return head.get("where") == "public"
    return isinstance(h, dict) and h.get("page") in SHOWDOWN_HOSTS["page"] and h.get("server") in SHOWDOWN_HOSTS["server"]


def games_dir() -> Path:
    """Where the owner's games are kept: beside the add-on's other files, outside the repo, ``models/`` and the prober's roots."""
    env = os.environ.get("GEN3AI_ASSIST_GAMES_DIR")
    return Path(env) if env else Path.home() / ".cache" / "gen3ai" / "chrome_addon" / "owner_games"


def other_games_dir() -> Path:
    """Where test games are kept (``/v1/save/other``): never the owner's folder."""
    env = os.environ.get("GEN3AI_ASSIST_OTHER_GAMES_DIR")
    return Path(env) if env else Path.home() / ".cache" / "gen3ai" / "chrome_addon" / "bench_games"


def to_id(s: str) -> str:
    return re.sub(r"[^a-z0-9]", "", s.lower())


def keyword(line: str) -> Optional[str]:
    """The keyword of a protocol line (``""`` for the bare ``|``), or None for a line that is not one (chat text)."""
    if not line.startswith("|"):
        return None
    return line.split("|", 2)[1]


def room_key(token: str, server: str, room: str) -> str:
    """The first twelve digits of a game's id: the room it was played in, keyed by this box's token, so that the room id
    itself is never stored and cannot be worked back from the id. ``server`` is ``"public"`` or ``host:port`` of our own."""
    return hmac.new(token.encode(), f"gen3ai room|{server}|{room}".encode(), hashlib.sha256).hexdigest()[:12]


def find(root: Path, token: str, room: str, server: str = "public") -> List[Path]:
    """The saved games of the room id a player typed (``battle-gen3ou-12345``), by name."""
    key = room_key(token, server, room.strip().lstrip(">"))
    return sorted([*root.glob(f"{key}*.jsonl"), *root.glob(f"{key}*.jsonl.gz")])


class SaveError(Exception):
    def __init__(self, status: int, code: str, message: str, **more: Any) -> None:
        super().__init__(message)
        self.status, self.code, self.message, self.more = status, code, message, more


# -- what must not be written -----------------------------------------------------------------------------------------
def _species_ids() -> FrozenSet[str]:
    from main.assist import tables
    t = json.loads(tables.TABLES_PATH.read_text())
    return frozenset(t["base_stats"]) | frozenset(v[0] for v in t["species"].values())


def why_not_line(line: str, side: str, name: str, species: FrozenSet[str]) -> Optional[str]:
    """Why this line may not be written, or None. ``side`` / ``name``: the owner's seat and name."""
    kw = keyword(line)
    if kw is None:
        return "a line that is not a battle message"
    if kw not in KEEP:
        return f"a line that is not kept ({kw[:20]!r})"
    f = line.split("|")[2:]
    if kw in VERBATIM:
        return None
    if kw == "player":
        if len(f) >= 1 and f[0] != side and len(f) >= 2 and f[1] != "":
            if f[1] != OPPONENT or (len(f) >= 3 and f[2] != "1") or (len(f) >= 4 and not re.fullmatch(r"[0-9]*", f[3])) or len(f) > 4:
                return "the other player's line was not replaced"
        return None
    if kw == "win":
        return None if f[:1] in ([name], [OPPONENT]) else "the winner's name was not replaced"
    if kw == "title":
        ok = f"{name} vs. {OPPONENT}" if side == "p1" else f"{OPPONENT} vs. {name}"
        return None if f[:1] == [ok] else "the title was not replaced"
    if kw == "rated":
        return None if f in ([], [""]) else "the rated line carries text"
    if kw in ("-message", "message"):
        return None if "|".join(f) in {who + m for who in (name, OPPONENT) for m in MESSAGES} else "a message that is not a known one"
    if kw == "error":
        return None if "|".join(f).startswith(ERRORS) else "an error that does not answer a choice"
    theirs = False
    for i, x in enumerate(f):
        m = IDENT.match(x)
        if m is None:
            if x.startswith("[wisher] ") and theirs and to_id(x[9:]) not in species:
                return "a nickname of the other side (the wisher)"
            continue
        if i == 0:
            theirs = m.group(2) != side
        if m.group(2) == side:
            continue
        if kw in SIDE_IDENTS and not m.group(3):
            if m.group(4) != OPPONENT:
                return "the other side's name was not replaced"
        elif to_id(m.group(4)) not in species:
            return "a nickname of the other side"
    return None


def why_not(events: List[Dict[str, Any]], side: str, name: str, species: Optional[FrozenSet[str]] = None) -> Optional[str]:
    """Why these events may not be written, or None: the box's own check of what the browser replaced."""
    species = species if species is not None else _species_ids()
    for ev in events:
        k = ev.get("k")
        if k not in EVENTS:
            return f"event {ev.get('seq')}: an unknown kind"
        if k == "head":
            extra = set(ev) - HEAD_KEYS
            if extra:
                return f"event {ev['seq']}: the head carries {sorted(extra)}"
        elif k == "in":
            lines = ev.get("lines")
            if not isinstance(lines, list) or not all(isinstance(x, str) for x in lines):
                return f"event {ev['seq']}: lines must be a list of strings"
            for ln in lines:
                why = why_not_line(ln, side, name, species)
                if why is not None:
                    return f"event {ev['seq']}: {why}"
        elif k == "out":
            if not isinstance(ev.get("text"), str) or not SENT.match(ev["text"]):
                return f"event {ev['seq']}: not a choice"
    return None


# -- the file ---------------------------------------------------------------------------------------------------------
def _scan(data: bytes) -> Tuple[List[Dict[str, Any]], int, Optional[str]]:
    """(the headers of the whole pieces, where they end, what is wrong after that: None, "short" or "damaged")."""
    heads: List[Dict[str, Any]] = []
    pos = 0
    while pos < len(data):
        nl = data.find(b"\n", pos)
        if nl < 0:
            return heads, pos, "short"
        try:
            h = json.loads(data[pos:nl])
            n = int(h["bytes"])
            if h["piece"] != len(heads) or h.get("format") != FORMAT:
                raise ValueError
        except (ValueError, KeyError, TypeError):
            return heads, pos, "damaged"
        if h.get("v") != VERSION:
            raise ValueError(f"a saved game of version {h.get('v')}: this reader knows version {VERSION}")
        body = data[nl + 1:nl + 1 + n]
        if len(body) < n:
            return heads, pos, "short"
        if hashlib.sha256(body).hexdigest() != h["sha256"] or h["prev"] != (heads[-1]["sha256"] if heads else None):
            return heads, pos, "damaged"
        heads.append(h)
        pos = nl + 1 + n
    return heads, pos, None


def read_bytes(path: Path) -> bytes:
    """A game's file as its JSON Lines: a finished game is kept gzipped (``.jsonl.gz``), one still going is not."""
    return gzip.decompress(path.read_bytes()) if path.suffix == ".gz" else path.read_bytes()


def read_game(path: Path) -> Dict[str, Any]:
    """One saved game, every hash and the chain verified: ``{"game", "pieces": [header], "events": [event]}``."""
    data = read_bytes(path)
    heads, end, bad = _scan(data)
    if bad is not None:
        raise ValueError(f"{path.name}: {bad} after piece {len(heads) - 1} (byte {end})")
    events: List[Dict[str, Any]] = []
    pos = 0
    for h in heads:
        nl = data.find(b"\n", pos)
        events += [json.loads(ln) for ln in data[nl + 1:nl + 1 + h["bytes"]].decode().splitlines()]
        pos = nl + 1 + h["bytes"]
    if [e["seq"] for e in events] != list(range(len(events))):
        raise ValueError(f"{path.name}: the events are not numbered 0 .. {len(events) - 1}")
    return {"game": heads[0]["game"] if heads else path.name.split(".")[0], "pieces": heads, "events": events}


class Saver:
    """Appends pieces to the games' files. One at a time: a save is a few milliseconds.

    ``other``: this folder takes test games (``/v1/save/other``) instead of the owner's. Either way the FIRST piece of a
    game this folder does not hold yet must say where it was played: the owner's folder takes only a game on Showdown
    (:func:`is_showdown`), the other folder only one that is not. Nothing else changes for later pieces, and a game
    already here goes on as it is."""

    def __init__(self, root: Optional[Path] = None, cap_gb: float = DEFAULT_CAP_GB, *, other: bool = False) -> None:
        self.other = other
        self.root = root if root is not None else other_games_dir() if other else games_dir()
        self.cap = int(cap_gb * (1 << 30))
        self._lock = threading.Lock()
        self._species: Optional[FrozenSet[str]] = None

    def used(self) -> int:
        return sum(p.stat().st_size for p in self.root.glob("*.jsonl*")) if self.root.is_dir() else 0

    def save(self, req: Dict[str, Any]) -> Dict[str, Any]:
        game, k, sha, prev, body = req.get("game"), req.get("piece"), req.get("sha256"), req.get("prev"), req.get("body")
        if req.get("v") != VERSION:
            raise SaveError(400, "version", f"this box saves version {VERSION} of the format")
        if not (isinstance(game, str) and GAME_ID.match(game) and isinstance(k, int) and not isinstance(k, bool) and k >= 0
                and isinstance(sha, str) and SHA.match(sha) and isinstance(body, str) and (prev is None or isinstance(prev, str))):
            raise SaveError(400, "shape", "a piece is {v, game, piece, turn, sha256, prev, body}")
        raw = body.encode()
        if len(raw) > MAX_PIECE:
            raise SaveError(413, "size", f"a piece is at most {MAX_PIECE} bytes")
        if hashlib.sha256(raw).hexdigest() != sha:
            raise SaveError(400, "hash", "the piece is not the bytes its sha256 names")
        with self._lock:
            return self._save(game, k, sha, prev, raw, req.get("turn"))

    def _save(self, game: str, k: int, sha: str, prev: Optional[str], raw: bytes, turn: Any) -> Dict[str, Any]:
        path, packed = self.root / f"{game}.jsonl", self.root / f"{game}.jsonl.gz"
        data = read_bytes(packed) if packed.exists() else path.read_bytes() if path.exists() else b""
        heads, end, bad = _scan(data)
        if bad == "damaged":
            raise SaveError(500, "damaged", f"the saved file of game {game} is damaged after piece {len(heads) - 1}; nothing was changed")
        if k < len(heads):
            if heads[k]["sha256"] == sha:
                return {"game": game, "piece": k, "sha256": sha, "next": len(heads)}        # said again: nothing is written
            raise SaveError(409, "differs", f"this box already holds a different piece {k} of game {game}; it keeps its own",
                            next=len(heads))
        if k > len(heads):
            raise SaveError(409, "order", f"piece {k} after piece {len(heads) - 1}", next=len(heads))
        if prev != (heads[-1]["sha256"] if heads else None):
            raise SaveError(409, "chain", f"piece {k} does not follow the piece {k - 1} this box holds", next=len(heads))
        try:
            events = [json.loads(ln) for ln in raw.decode().splitlines()]
            first = sum(h["events"] for h in heads)
            if not events or raw[-1:] != b"\n" or any(not isinstance(e, dict) for e in events) \
                    or [e.get("seq") for e in events] != list(range(first, first + len(events))):
                raise ValueError
        except ValueError:
            raise SaveError(400, "events", "a piece is JSON lines, numbered on from the piece before") from None
        if heads:
            nl = data.find(b"\n")
            head = json.loads(data[nl + 1:data.find(b"\n", nl + 1)])
        else:
            head = events[0]
        if head.get("k") != "head" or head.get("side") not in ("p1", "p2") or not isinstance(head.get("name"), str):
            raise SaveError(400, "head", "a game begins with its head: our seat and name")
        if not heads:
            self._admit(head)
        if ROOM_ID.search(raw.decode()):
            raise SaveError(422, "names", "the piece holds a room id; nothing was written")
        self._species = self._species or _species_ids()
        why = why_not(events, head["side"], head["name"], self._species)
        if why is not None:
            raise SaveError(422, "names", f"{why}; nothing was written")
        if self.used() + len(raw) > self.cap:
            raise SaveError(507, "full", f"the saved games fill their {self.cap / (1 << 30):g} GB; nothing was written")
        line = json.dumps({"piece": k, "format": FORMAT, "v": VERSION, "game": game, "turn": turn if isinstance(turn, int) else None,
                           "first_seq": first, "events": len(events), "bytes": len(raw), "sha256": sha, "prev": prev,
                           "received": time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime())}, separators=(",", ":")).encode() + b"\n"
        self.root.mkdir(parents=True, exist_ok=True, mode=0o700)
        over = any(e.get("k") == "end" for e in events)
        if over or packed.exists():
            # the battle is over: the game is kept gzipped from here on, written whole and swapped in (what follows an end,
            # a mark or a note of the owner's, is rare and small)
            tmp = self.root / f".{game}.tmp"
            fd = os.open(tmp, os.O_WRONLY | os.O_CREAT | os.O_TRUNC, 0o600)
            try:
                os.write(fd, gzip.compress(data[:end] + line + raw, mtime=0))
                os.fsync(fd)
            finally:
                os.close(fd)
            os.replace(tmp, packed)
            path.unlink(missing_ok=True)
        else:
            fd = os.open(path, os.O_RDWR | os.O_CREAT, 0o600)
            try:
                os.ftruncate(fd, end)               # a crash in the middle of an append left a short tail: it goes
                os.lseek(fd, end, os.SEEK_SET)
                os.write(fd, line + raw)
                os.fsync(fd)
            finally:
                os.close(fd)
        return {"game": game, "piece": k, "sha256": sha, "next": k + 1}


    def _admit(self, head: Dict[str, Any]) -> None:
        """A NEW game: whether it belongs in this folder, by where its head says it was played."""
        h = hosts_of(head)
        if h is not None and not (isinstance(h, dict) and set(h) == {"page", "server"}
                                  and all(v is None or (isinstance(v, str) and len(v) <= 253 and HOST.match(v)) for v in h.values())):
            raise SaveError(422, "hosts", "the head's hosts are not two host names; nothing was written")
        said = f"page {h.get('page')}, server {h.get('server')}" if h is not None else f"where {head.get('where')!r} and no hosts"
        if self.other and is_showdown(head):
            raise SaveError(422, "showdown", f"a game on Showdown ({said}) is the owner's: it is never saved with the test games")
        if not self.other and not is_showdown(head):
            raise SaveError(422, "not_showdown", f"this folder keeps games played on Showdown only; this one says {said}")


# -- a saved turn in words --------------------------------------------------------------------------------------------
def _who(ident: str) -> str:
    m = IDENT.match(ident)
    return f"{m.group(2)} {m.group(4)}" if m else ident


def _bare(tag: str) -> str:
    return tag.replace("[", "").replace("]", "")


def line_in_words(line: str) -> str:
    """One protocol line as a reader would say it; a line with no wording here is given as it is."""
    f = line.split("|")[1:]
    kw, a = (f[0], f[1:]) if f else ("", [])
    w = _who
    try:
        if kw == "move":
            return f"{w(a[0])} used {a[1]}" + (f" ({', '.join(_bare(x) for x in a[3:])})" if a[3:] else "")
        if kw in ("switch", "drag"):
            return f"{w(a[0])} ({a[1].split(',')[0]}) {'came in' if kw == 'switch' else 'was dragged in'} at {a[2]}"
        if kw in ("-damage", "-heal"):
            return f"  {w(a[0])} {'went down' if kw == '-damage' else 'went up'} to {a[1]}" + (f" ({_bare(a[2])})" if a[2:] else "")
        if kw == "faint":
            return f"{w(a[0])} fainted"
        if kw == "cant":
            return f"{w(a[0])} could not move ({a[1]})"
        if kw in ("-status", "-curestatus"):
            return f"  {w(a[0])} {'is now' if kw == '-status' else 'is no longer'} {a[1]}"
        if kw in ("-boost", "-unboost"):
            return f"  {w(a[0])}: {a[1]} {'+' if kw == '-boost' else '-'}{a[2]}"
        if kw in ("-crit", "-supereffective", "-resisted", "-immune", "-miss", "-fail"):
            return f"  ({ {'-crit': 'a critical hit', '-supereffective': 'super effective', '-resisted': 'not very effective', '-immune': 'no effect', '-miss': 'it missed', '-fail': 'it failed'}[kw]})"
        if kw in ("-start", "-end", "-activate", "-sidestart", "-sideend", "-weather", "-item", "-enditem", "-ability"):
            return f"  {kw[1:]}: {', '.join(w(x) for x in a)}"
        if kw == "turn":
            return f"-- turn {a[0]} begins"
        if kw in ("win", "tie"):
            return f"== {a[0]} won" if kw == "win" else "== a tie"
        if kw in ("", "t:", "upkeep", "request"):
            return ""
    except IndexError:
        pass
    return line


def outline_in_words(outline) -> str:
    """What a `screen` event says was on Showdown's own buttons: '' when the page did not say (before 1.3.0)."""
    if outline is None:
        return ""
    if outline is False:
        return "; nothing on Showdown's buttons"
    ring = "no ring" if outline.get("pick") is None else f"the ring on {outline['pick']}" + (" (dashed)" if outline.get("dashed") else "")
    ranks = ", ".join(f"{n} {token}" + (" (dashed)" if dashed else "") for token, n, dashed in outline.get("ranks", []))
    return f"; on Showdown's buttons: {ring}" + (f"; ranks: {ranks}" if ranks else "")


def mark_in_words(e: Dict[str, Any]) -> str:
    """One of the owner's own marks (the ``mark`` event; README "Saved games") as a sentence."""
    win = "" if e.get("win") is None else f", win estimate {e['win']:.0%}"
    if e.get("on") == "leave":
        if e.get("state") == "void":
            return "the intent to leave is void: the game went on"
        return f"you pressed \"Forfeit, mark inconclusive\" on turn {e.get('turn')}{win} (stored before the forfeit was pressed)"
    if e.get("on") == "game":
        by = {"leave": "by the forfeit popup's button", "panel": "in the after-game panel"}.get(e.get("by"), "")
        return (f"the game is marked inconclusive {by}: neither a win nor a loss (left on turn {e.get('turn')}{win})" if e.get("set")
                else f"the mark \"inconclusive\" was removed {by}")
    if e.get("on") == "decision":
        return f"you marked this choice {e.get('mark')} ({e.get('token')})"
    return f"a mark this reader does not know ({e.get('on')})"


def note_in_words(e: Dict[str, Any]) -> str:
    """One of the owner's typed notes (the ``note`` event; README "Saved games") as a sentence."""
    where = f"the choice of request {e.get('rqid')} (turn {e.get('turn')})"
    text = e.get("text")
    if e.get("why") == "answer":
        asked = (e.get("asked") or {}).get("text")
        return (f"you withdrew your answer on {where} to the question {asked!r}" if not text
                else f"on {where} you answered {text!r} to the question {asked!r}")
    return f"you withdrew your reason for {where}" if not text else f"your reason for {where}: {text!r}"


def notes(game: Dict[str, Any]) -> Dict[int, Dict[str, Any]]:
    """The owner's typed REASONS that stand, by request: the LAST ``note`` with ``why: "reason"`` of a request counts, and
    an empty ``text`` withdraws it. (An answer to the box's question is a ``note`` with ``why: "answer"`` and ``asked``;
    the same rule holds for each question's id.)"""
    last: Dict[int, Dict[str, Any]] = {}
    for e in game["events"]:
        if e["k"] == "note" and e.get("on") == "decision" and e.get("why") == "reason":
            last[e.get("rqid")] = e
    return {rqid: e for rqid, e in last.items() if e.get("text")}


# -- the look-back -------------------------------------------------------------------------------------------------------
#: The box's one question about a game (``<game id>.ask.json`` beside the game's file): its id, and its longest text.
ASK_ID = re.compile(r"[a-z0-9-]{1,40}")
ASK_TEXT_MAX = 300
#: The longest review the look-back is given, and what a longer one ends with.
REVIEW_MAX = 6000
REVIEW_CUT = "\n(cut here: the whole review is on the box)"


def lookback(game: Dict[str, Any]) -> Dict[str, Any]:
    """The compact LOOK-BACK COPY of a saved game (:func:`read_game`): one step for each CHOICE, with the last data the
    panel was drawn from, the advice's small fields, the decision, the owner's marks and notes, and the battle's lines up
    to the next choice. It holds nothing the saved game does not, and never the network's raw arrays. The add-on makes
    the same from the same events (``extension/lookback.js`` ``copy``); ``testdata/lookback_fixture.json`` holds both."""
    ev = game["events"]
    head = next((e for e in ev if e["k"] == "head"), None)
    decisions = [e for e in ev if e["k"] == "decision"]
    steps = []
    for i, d in enumerate(decisions):
        start = d.get("request_seq")
        start = -1 if start is None else start
        stop = decisions[i + 1].get("request_seq") if i + 1 < len(decisions) else None
        of = lambda k: [e for e in ev if e["k"] == k and e.get("rqid") == d.get("rqid")]            # noqa: E731
        adv = of("advice")
        a = next((e for e in reversed(adv) if e.get("status") == "ok"), adv[-1] if adv else None)
        shown = of("shown")
        steps.append({
            "rqid": d.get("rqid"), "turn": d.get("turn"), "shown": shown[-1].get("view") if shown else None,
            "advice": None if a is None else {"status": a.get("status"), "why": a.get("why"), "win": a.get("win"), "pick": a.get("pick"),
                                              "net_pick": a.get("net_pick"), "probs": a.get("probs")},
            "decision": d, "marks": [e for e in of("mark") if e.get("on") == "decision"],
            "notes": [e for e in of("note") if e.get("on") == "decision"],
            # (a reload sends the whole battle again: those lines are not a second time; a request is never a line here)
            "lines": [ln for e in ev if e["k"] == "in" and not e.get("rejoin") and e["seq"] > start and (stop is None or e["seq"] <= stop)
                      for ln in e["lines"] if not ln.startswith("|request|")]})
    return {"v": 1, "game": game["game"],
            "head": None if head is None else {"where": head.get("where"), "side": head.get("side"), "rated": head.get("rated"),
                                               "addon": (head.get("versions") or {}).get("addon"), "model": head.get("model")},
            "end": next((e for e in ev if e["k"] == "end"), None),
            "marks": [e for e in ev if e["k"] == "mark" and e.get("on") in ("game", "leave")], "steps": steps}


def game_file(root: Path, game: Any) -> Optional[Path]:
    """The file of a game BY ITS ID, or None. The id must be exactly a game id (20 hex digits), so it can name nothing
    but ``<id>.jsonl`` or ``<id>.jsonl.gz`` in ``root``: no path, no other file."""
    if not isinstance(game, str) or not re.fullmatch(r"[0-9a-f]{20}", game):
        return None
    return next((p for p in (root / f"{game}.jsonl.gz", root / f"{game}.jsonl") if p.is_file()), None)


def read_ask(root: Path, game: str) -> Optional[Dict[str, Any]]:
    """The box's ONE question about a game, when ``<game id>.ask.json`` beside the game's file holds exactly
    ``{"id", "rqid", "text"}`` (``id``: at most 40 of ``[a-z0-9-]``; ``rqid``: the request it is about; ``text``: at most
    300 characters). Read once; a file that is missing, unreadable, too large or shaped otherwise is no question."""
    if not re.fullmatch(r"[0-9a-f]{20}", game):
        return None
    try:
        raw = (root / f"{game}.ask.json").read_bytes()
        if len(raw) > 4096:
            return None
        x = json.loads(raw)
    except (OSError, ValueError):
        return None
    if not isinstance(x, dict) or set(x) != {"id", "rqid", "text"}:
        return None
    if not (isinstance(x["id"], str) and ASK_ID.fullmatch(x["id"]) and isinstance(x["rqid"], int) and not isinstance(x["rqid"], bool)
            and isinstance(x["text"], str) and 0 < len(x["text"]) <= ASK_TEXT_MAX):
        return None
    return {"id": x["id"], "rqid": x["rqid"], "text": x["text"]}


def read_review(root: Path, game: str) -> Optional[str]:
    """The box's written review of a game: ``insights/summaries/<game id>.txt`` beside the games folder ``root`` (what the
    insights pipeline writes), as plain text of at most ``REVIEW_MAX`` characters, a longer one cut at the end of a line and
    saying so. Read once; a file that is missing, unreadable, not UTF-8 or empty is no review."""
    if not re.fullmatch(r"[0-9a-f]{20}", game):
        return None
    try:
        with open(root.parent / "insights" / "summaries" / f"{game}.txt", "rb") as fh:
            raw = fh.read(4 * REVIEW_MAX + 1)          # (a character is at most 4 bytes: never more than this is needed)
        text = raw.decode("utf-8", errors="strict" if len(raw) <= 4 * REVIEW_MAX else "ignore").strip()
    except (OSError, ValueError):
        return None
    if len(text) > REVIEW_MAX:
        head = text[:REVIEW_MAX - len(REVIEW_CUT)]
        text = (head[:head.rindex("\n")] if "\n" in head else head).rstrip() + REVIEW_CUT
    return text or None


def inconclusive(game: Dict[str, Any]) -> bool:
    """Whether a saved game is marked inconclusive: its LAST ``mark`` with ``on: "game"`` says ``set: true``. Such a game is
    neither a win nor a loss for anything that reads games; ``end.result`` still says what the server said."""
    last = next((e for e in reversed(game["events"]) if e["k"] == "mark" and e.get("on") == "game" and e.get("mark") == "inconclusive"), None)
    return bool(last and last.get("set"))


def no_choice_because(game: Dict[str, Any], d: Dict[str, Any]) -> Optional[str]:
    """Why a ``decision`` holds no choice of the owner's although what they did was read, in words; None when it holds one, or
    when their choice really was not seen. Two cases: they forfeited there, and the server refused what they sent and asked
    again (a switch while trapped: the new request is a decision of its own)."""
    if d.get("seen") or d.get("inferred"):
        return None
    ev = game["events"]
    if d["seq"] == max(e["seq"] for e in ev if e["k"] == "decision"):
        name = next((e["name"] for e in ev if e["k"] == "head"), None)
        if any((e["k"] == "end" and (e.get("how"), e.get("by")) == ("forfeit", "us"))
               or (e["seq"] > (d.get("request_seq") or 0) and ((e["k"] == "out" and e["text"].startswith("/forfeit"))
                                                    or (e["k"] == "in" and any(ln in (f"|-message|{name} forfeited.", f"|message|{name} forfeited.") for ln in e["lines"])))) for e in ev):
            return "you forfeited on this turn"
    last = d["choices"][-1] if d["choices"] else None
    if last is None or last["outcome"] != "refused":
        return None
    after = [ln for e in ev if e["k"] == "in" and last["seq"] < e["seq"] < d["seq"] for ln in e["lines"] if not ln.startswith("|request|")]
    if any(not ln.startswith("|error|") for ln in after):    # the battle went on: something was chosen, and we did not see it
        return None
    said = after[0].split("|", 2)[2] if after else ""
    why = "trapped" if "trapped" in said else re.sub(r"^\[[^\]]*\] ", "", said)
    return f"you tried {last['token'] or last['text']}; the server refused it" + (f" ({why})" if why else "")


def turns(game: Dict[str, Any]) -> List[int]:
    """The turns a saved game holds anything of (0: before the first)."""
    return sorted({t for t, _ in _by_turn(game)})


def _by_turn(game: Dict[str, Any]) -> List[Tuple[int, Dict[str, Any]]]:
    out, turn = [], 0
    for e in game["events"]:
        # (a decision is summed up once its turn has gone on; a note is typed after the game, about a choice of its turn)
        out.append((e["turn"] if e["k"] == "decision" or (e["k"] == "note" and isinstance(e.get("turn"), int)) else turn, e))
        if e["k"] == "in" and not e.get("rejoin"):
            for ln in e["lines"]:
                if ln.startswith("|turn|"):
                    turn = int(ln.split("|")[2])
    return out


def describe_turn(game: Dict[str, Any], turn: int) -> str:
    """One turn of a saved game (:func:`read_game`) in words: what was asked of us, what the add-on answered and showed,
    what the owner sent and what became of it, and what then happened. For a person, and for tools that build on it."""
    us = next((e["side"] for e in game["events"] if e["k"] == "head"), "p1")
    out = [f"Turn {turn}"]
    for t, e in _by_turn(game):
        if t != turn:
            continue
        k = e["k"]
        if k == "in":
            for ln in e["lines"]:
                if ln.startswith("|request|"):
                    q = json.loads(ln[9:] or "null") or {}
                    if q.get("wait"):
                        out.append(f"  request {q.get('rqid')}: wait for the other side")
                        continue
                    mons = q.get("side", {}).get("pokemon", [])
                    act = next((m for m in mons if m.get("active")), None)
                    moves = [m["move"] + (" (disabled)" if m.get("disabled") else "") for m in (q.get("active") or [{}])[0].get("moves", [])]
                    out.append(f"  request {q.get('rqid')}{' (a forced switch)' if q.get('forceSwitch') else ''}: "
                               + (f"{act['details'].split(',')[0]} at {act['condition']}" if act else "nobody out")
                               + (f"; moves: {', '.join(moves)}" if moves else "")
                               + f"; bench: {', '.join(m['details'].split(',')[0] + ' ' + m['condition'] for m in mons if not m.get('active'))}")
                else:
                    said = line_in_words(ln)
                    if said:
                        out.append("    " + said.replace(f"{us} ", "our ").replace(f"{'p2' if us == 'p1' else 'p1'} ", "their "))
            for d in e.get("dropped", []):
                out.append(f"    (a {d['kind']} line, not saved)")
        elif k == "advice":
            if e["status"] != "ok":
                out.append(f"  the add-on had no advice ({e['status']}): {e.get('why')}")
            else:
                top = sorted(e["probs"].items(), key=lambda kv: -kv[1])[:3]
                out.append(f"  the add-on's pick: {', '.join(f'{tok} {p:.0%}' for tok, p in top)}; win estimate {e['win']:.0%}; "
                           f"model {e['model']['name']} (sha256 {e['model']['sha256'][:12]})")
        elif k == "shown":
            v = e["view"]
            n = sum(1 for m in ((v.get("calc") or {}).get("moves") or []) if isinstance(m, dict))
            out.append(f"  the panel was drawn ({'guess first: the pick hidden' if v.get('hidden') else 'the pick shown'}"
                       + (f", {n} of our moves with numbers" if n else "") + ")")
        elif k == "screen":
            tab = {"hidden": ", the tab in the background", "visible": ", the tab in front"}.get(e.get("tab"), "")
            out.append(f"  our pick {'can' if e['pick_visible'] else 'cannot'} be seen (panel {e['panel']}{tab}, guess first {e['guess_first']})"
                       + outline_in_words(e.get("outline")))
        elif k == "out":
            out.append(f"  you sent: {e['text']}")
        elif k == "decision":
            for c in e["choices"]:
                out.append(f"  choice {c['text']}: {c['outcome']}" + (f" = {c['token']}" if c["token"] else ""))
            if e.get("seen"):
                ms = e.get("pick_visible_ms_before_choice")
                # what the owner was looking at when they chose, said only when it was not the full panel in a tab in front
                how = [w for w in ("the tab was in the background" if e.get("tab") == "hidden" else None,
                                   {"minimised": "the panel was minimised", "simple": "the panel was in its simple view"}.get(e.get("panel"))) if w]
                out.append(f"  you chose {e['final'] or e['final_text']}"
                           + ("" if e["agreed"] is None else ", the add-on's pick" if e["agreed"] else f", not the add-on's pick ({e['pick']})")
                           + ("" if ms is None else f"; the pick had been on screen {ms / 1000:.1f} s")
                           + (f"; when you chose, {' and '.join(how)}" if how else ""))
            elif no_choice_because(game, e) is not None:
                out.append(f"  {no_choice_because(game, e)}")
            elif e.get("inferred"):
                out.append(f"  your choice was not seen; the battle shows {e['inferred']} (read from its lines, not a click)")
            else:
                out.append("  your choice was not seen")
        elif k == "gap":
            out.append(f"  (a gap in the record: {e['why']})")
        elif k == "end":
            how = {"forfeit": "by a forfeit", "inactivity": "on the timer"}.get(e.get("how"))
            out.append(f"  the game ended: {e['result']}, {e['turns']} turns, {e['decisions']} decisions"
                       + (f" ({how}, {'ours' if e.get('by') == 'us' else 'theirs'})" if how else ""))
        elif k == "mark":
            out.append("  " + mark_in_words(e))
        elif k == "note":
            out.append("  " + note_in_words(e))
        elif k == "head":
            m = e.get("model") or {}
            out.append(f"  saved by add-on {e['versions'].get('addon')} ({e['backend']}, {e['where']}); model {m.get('name')} sha256 {str(m.get('sha256'))[:12]}; "
                       f"reader {e['versions'].get('reader_build')}; we are {e['side']} ({e['name']})")
    return "\n".join(out)
