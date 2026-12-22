"""Linux ``/proc`` reads for the ops layer: the process table, ancestry, and who holds which lock.

STDLIB ONLY, and nothing here imports the rest of the tree. It is shared by two callers that must
stay cheap and dependency-free:

* ``scripts/ops/idle_waiter_watchdog.py`` — the 15-minute cron that flags agent waiters making no
  progress and lock SELF-DEADLOCKS (a waiter blocked on a lock its own ancestor holds);
* ``utils.gpu_lock`` — the one helper that takes the box's GPU lock, re-entrantly.

Both need the same two answers and must agree on them: *who is my ancestor* (the ``ppid`` chain) and
*who holds this lock file* (keyed by the file's ``major:minor:inode``; in ``/proc/locks`` a line
``N: -> FLOCK ...`` is a BLOCKED waiter and a line without the arrow is a HOLDER).

The ``pid`` of a lock is the process that TOOK it. For ``flock(1)`` that is the ``flock`` process itself — its
child inherits the descriptor but is not the one named — which is exactly what a self-deadlock check wants: the
holder is an ANCESTOR of the command it runs.

A ``/proc/locks`` NEGATIVE IS NEVER A VERDICT (2026-11-09). The kernel hands the listing out one page per ``read()``
and resumes by position, so a lock released between two reads makes it SKIP a live entry: a listed entry did exist,
an entry not listed proves nothing. The listing therefore has ONE reader, this module, and nothing outside it sees
its negatives (``src/lock_listing_gate_test.py`` holds the tree to that). Ask instead:

* *does THIS pid hold it?* :func:`holds_lock` — the process's own ``fdinfo``, each file one whole read;
* *who holds it / is it free?* :class:`LockTable` (:func:`lock_holders` for one file): the listing when it names a
  holder, else the pids the caller already knows, else the ``fdinfo`` of every process (:func:`scan_locks`);
* *may I take it?* a non-blocking ``flock`` — the only authority there is for a take.
"""
from __future__ import annotations

import os
import re
from dataclasses import dataclass
from typing import Dict, Iterable, List, Optional, Set, Tuple

HZ = os.sysconf("SC_CLK_TCK") if hasattr(os, "sysconf") else 100
_PROC = "/proc"


@dataclass(frozen=True)
class Proc:
    """One ``/proc/<pid>/stat`` row. CPU fields are in clock ticks (``HZ`` per second);
    ``starttime`` is ticks since boot, so ``(pid, starttime)`` is unique across PID reuse."""

    pid: int
    comm: str
    state: str
    ppid: int
    utime: int
    stime: int
    cutime: int
    cstime: int
    starttime: int
    pgrp: int = 0           # the process GROUP id (``/proc/<pid>/stat`` field 5); 0 = not read
    session: int = 0        # the SESSION id (field 6)

    @property
    def key(self) -> str:
        return f"{self.pid}:{self.starttime}"

    @property
    def cpu(self) -> int:
        """Own CPU plus that of every REAPED child — a child that exits moves its time here."""
        return self.utime + self.stime + self.cutime + self.cstime


def read_stat(pid: int, proc: str = _PROC) -> Optional[Proc]:
    """The process's stat row, or ``None`` if it is gone (or unreadable)."""
    try:
        with open(f"{proc}/{pid}/stat", "rb") as f:
            raw = f.read().decode("utf-8", "replace")
    except OSError:
        return None
    # comm is parenthesised and may itself contain ") " — split on the LAST ')'.
    lp, rp = raw.find("("), raw.rfind(")")
    if lp < 0 or rp < 0:
        return None
    rest = raw[rp + 2:].split()
    try:
        return Proc(pid=pid, comm=raw[lp + 1:rp], state=rest[0], ppid=int(rest[1]),
                    utime=int(rest[11]), stime=int(rest[12]), cutime=int(rest[13]), cstime=int(rest[14]),
                    starttime=int(rest[19]), pgrp=int(rest[2]), session=int(rest[3]))
    except (IndexError, ValueError):
        return None


def pid_alive(pid: int, proc: str = _PROC) -> bool:
    """Is ``pid`` a RUNNING process? One ``/proc/<pid>/stat`` read, no prior ``kill(pid, 0)``, so there is no
    window between a liveness check and a second read for the process to die in.

    Not alive: gone (``FileNotFoundError`` / ``ProcessLookupError`` -- ``ESRCH`` can come from the read of a
    process that exits mid-read -- or any other ``OSError``), unparseable, or a zombie / dead state (``Z`` / ``X``:
    an exited child nobody has reaped yet). Test helpers and ``gpu_lease`` use this one definition."""
    st = read_stat(pid, proc)
    return st is not None and st.state not in ("Z", "X")


def all_pids(proc: str = _PROC) -> List[int]:
    return [int(n) for n in os.listdir(proc) if n.isdigit()]


def snapshot(proc: str = _PROC) -> Dict[int, Proc]:
    """Every live process's stat row, read once."""
    out: Dict[int, Proc] = {}
    for pid in all_pids(proc):
        p = read_stat(pid, proc)
        if p is not None:
            out[pid] = p
    return out


def ancestors(pid: int, procs: Optional[Dict[int, Proc]] = None) -> List[int]:
    """The ``ppid`` chain above ``pid``, nearest first, excluding ``pid`` itself and pid 0.
    With ``procs`` the snapshot is used; without it each step is read live."""
    out: List[int] = []
    seen: Set[int] = {pid}
    cur = pid
    while True:
        p = procs.get(cur) if procs is not None else read_stat(cur)
        if p is None or p.ppid <= 0 or p.ppid in seen:
            return out
        out.append(p.ppid)
        seen.add(p.ppid)
        cur = p.ppid


def children_map(procs: Dict[int, Proc]) -> Dict[int, List[int]]:
    kids: Dict[int, List[int]] = {}
    for p in procs.values():
        kids.setdefault(p.ppid, []).append(p.pid)
    return kids


def descendants(pid: int, kids: Dict[int, List[int]]) -> List[int]:
    """Every descendant of ``pid`` (not ``pid`` itself), breadth-first."""
    out: List[int] = []
    stack = list(kids.get(pid, ()))
    seen: Set[int] = set()
    while stack:
        c = stack.pop()
        if c in seen:
            continue
        seen.add(c)
        out.append(c)
        stack.extend(kids.get(c, ()))
    return out


def subtree_cpu(procs: Dict[int, Proc], kids: Dict[int, List[int]]) -> Dict[int, int]:
    """Per pid: the CPU ticks of the process and of every live descendant (each including its
    reaped children). Iterative post-order, so a deep tree cannot hit the recursion limit."""
    total: Dict[int, int] = {}
    for root in procs:
        if root in total:
            continue
        stack: List[Tuple[int, bool]] = [(root, False)]
        while stack:
            pid, done = stack.pop()
            if done:
                total[pid] = procs[pid].cpu + sum(total.get(c, 0) for c in kids.get(pid, ()) if c in procs)
                continue
            if pid in total:
                continue
            stack.append((pid, True))
            stack.extend((c, False) for c in kids.get(pid, ()) if c in procs and c not in total)
    return total


def read_text(pid: int, name: str, proc: str = _PROC) -> str:
    try:
        with open(f"{proc}/{pid}/{name}", "rb") as f:
            return f.read().decode("utf-8", "replace")
    except OSError:
        return ""


def cmdline(pid: int, proc: str = _PROC) -> str:
    """The argv joined by spaces ('' for a kernel thread or a vanished process)."""
    return read_text(pid, "cmdline", proc).replace("\0", " ").strip()


def wchan(pid: int, proc: str = _PROC) -> str:
    """The kernel symbol the process sleeps in ('0' / '' when running or hidden)."""
    return read_text(pid, "wchan", proc).strip()


def readlink(pid: int, name: str, proc: str = _PROC) -> str:
    try:
        return os.readlink(f"{proc}/{pid}/{name}")
    except OSError:
        return ""


PAGE_SIZE = os.sysconf("SC_PAGE_SIZE") if hasattr(os, "sysconf") else 4096


def rss_bytes(pid: int, proc: str = _PROC) -> int:
    """Resident set size in bytes from ``statm`` (anon + file + shmem; 0 when gone or a kernel thread)."""
    try:
        return int(read_text(pid, "statm", proc).split()[1]) * PAGE_SIZE
    except (IndexError, ValueError):
        return 0


def status_kb(pid: int, field: str, proc: str = _PROC) -> Optional[int]:
    """One ``kB`` field of ``/proc/<pid>/status`` (``RssAnon``, ``VmHWM``, ...) in BYTES, or ``None``."""
    for line in read_text(pid, "status", proc).splitlines():
        if line.startswith(field + ":"):
            try:
                return int(line.split()[1]) * 1024
            except (IndexError, ValueError):
                return None
    return None


def cgroup_of(pid: int, proc: str = _PROC) -> str:
    """The process's cgroup-v2 path (``/user.slice/...``), '' when unknown."""
    for line in read_text(pid, "cgroup", proc).splitlines():
        if line.startswith("0::"):
            return line[3:]
    return ""


def cgroup_memory_limit(cg: str, root: str = "/sys/fs/cgroup") -> Optional[Tuple[str, int]]:
    """The nearest ``memory.max`` below ``max`` at or above the cgroup ``cg`` (a ``cgroup_of`` path),
    as ``(cgroup path, bytes)``; ``None`` when every level up to the root is unlimited (or unreadable)."""
    cur = cg.rstrip("/")
    while cur:
        try:
            with open(f"{root}{cur}/memory.max") as f:
                raw = f.read().strip()
        except OSError:
            raw = "max"
        if raw != "max":
            try:
                return cur, int(raw)
            except ValueError:
                pass
        cur = cur.rsplit("/", 1)[0]
    return None


def mem_total_bytes(path: str = f"{_PROC}/meminfo") -> int:
    """``MemTotal`` in bytes (0 if unreadable)."""
    try:
        with open(path) as f:
            for line in f:
                if line.startswith("MemTotal:"):
                    return int(line.split()[1]) * 1024
    except (OSError, ValueError, IndexError):
        pass
    return 0


def uptime_s() -> float:
    with open(f"{_PROC}/uptime") as f:
        return float(f.read().split()[0])


def age_s(p: Proc, uptime: float) -> float:
    return uptime - p.starttime / HZ


# ------------------------------------------------------------------------------------ /proc/locks

@dataclass(frozen=True)
class LockEntry:
    """One ``/proc/locks`` line. ``file`` is ``"MAJ:MIN:INODE"`` exactly as the kernel prints it
    (major and minor in two-digit hex, inode decimal); ``blocked`` marks a ``->`` waiter line."""

    kind: str       # FLOCK / POSIX / OFDLCK / LEASE / DELEG
    mode: str       # READ / WRITE
    pid: int        # -1 for an OFD lock
    file: str
    blocked: bool

    @property
    def inode(self) -> int:
        return int(self.file.rsplit(":", 1)[1])


_LOCK_RE = re.compile(r"^\s*\d+:\s+(->\s+)?(\S+)\s+\S+\s+(\S+)\s+(-?\d+)\s+([0-9a-f]+:[0-9a-f]+:\d+)\s")


def _parse_listing(lines: Iterable[str]) -> List[LockEntry]:
    out: List[LockEntry] = []
    for line in lines:
        m = _LOCK_RE.match(line)
        if m:
            out.append(LockEntry(kind=m.group(2), mode=m.group(3), pid=int(m.group(4)),
                                 file=m.group(5), blocked=bool(m.group(1))))
    return out


def _read_listing(path: str) -> List[LockEntry]:
    """One read of a ``/proc/locks`` listing, parsed; raises ``OSError`` when it cannot be read. THE ONE PLACE the
    listing is opened (``utils.lock_listing_testing`` replaces it to make a test's listing miss a live lock)."""
    with open(path) as f:
        return _parse_listing(f.readlines())


def read_locks(path: str = f"{_PROC}/locks") -> List[LockEntry]:
    """The lock table as listed. A listing can MISS a live lock: the kernel hands the table out one page per
    ``read()`` and resumes by position, so a lock released between two reads shifts the rest and the next entry is
    skipped (2026-11-09: a live GPU-lease holder read as absent). An entry listed did exist; an entry NOT listed
    proves nothing once the table is over a page. PRIVATE TO THIS MODULE in effect (the module docstring): callers
    take :class:`LockTable` / :func:`holds_lock`."""
    try:
        return _read_listing(path)
    except OSError:
        return []


def file_key(path: str) -> Optional[str]:
    """``path``'s lock key (``"MAJ:MIN:INODE"``, as ``/proc/locks`` and ``fdinfo`` print it), or ``None`` if it does
    not exist."""
    try:
        st = os.stat(path)
    except OSError:
        return None
    return f"{os.major(st.st_dev):02x}:{os.minor(st.st_dev):02x}:{st.st_ino}"


def holders(key: str, locks: Optional[Iterable[LockEntry]] = None) -> List[int]:
    """The pids LISTED holding any lock on the file ``key`` (blocked waiters excluded). A pid missing here is not
    proof it does not hold (:func:`read_locks`), so this is PRIVATE TO THIS MODULE in effect: a caller asks
    :func:`holds_lock` about a pid it knows, or :class:`LockTable` / :func:`lock_holders` about a file."""
    locks = read_locks() if locks is None else locks
    return sorted({e.pid for e in locks if e.file == key and not e.blocked and e.pid > 0})


def withheld(pid: int, proc: str = _PROC) -> bool:
    """Is ``pid`` a LIVE process of this user whose ptrace-gated files (``environ``, ``fdinfo``, ``maps``, ``cwd``) the kernel
    keeps from THIS process? That is a reader inside a CPU lane (:mod:`utils.cpu_lane`) asking about a process outside it:
    an unreadable file there says nothing about the process, so no caller may take it for "no". Not withheld, because
    unreadable from anywhere: another user's process, a non-dumpable one (its files are root's), and one with a
    capability we lack (``systemd --user``)."""
    path = f"{proc}/{pid}/environ"

    def caps(p: object) -> int:
        with open(f"{proc}/{p}/status") as f:
            return int(next(ln for ln in f if ln.startswith("CapPrm:")).split()[1], 16)

    try:
        if os.stat(path).st_uid != os.geteuid() or caps(pid) & ~caps("self"):
            return False
        with open(path, "rb"):
            return False
    except PermissionError:
        return True
    except (OSError, StopIteration):
        return False


def _fdinfo_locks(pid: int, proc: str = _PROC) -> Optional[List[LockEntry]]:
    """The locks HELD through ``pid``'s open descriptors: its ``fdinfo`` ``lock:`` lines, each file one whole read
    under the file's lock (so none is skipped the way a listing skips). An entry's ``pid`` is the lock's TAKER, which
    is another process when the descriptor was inherited. ``None``: the process is gone or not this user's to read."""
    d = f"{proc}/{pid}/fdinfo"
    try:
        fds = os.listdir(d)
    except OSError:
        return None
    out: List[LockEntry] = []
    for fd in fds:
        try:
            with open(f"{d}/{fd}", "rb") as f:
                raw = f.read()
        except OSError:
            continue                              # the descriptor closed under the listing
        if b"lock:" not in raw:
            continue
        for line in raw.decode("utf-8", "replace").splitlines():
            if not line.startswith("lock:"):
                continue
            m = _LOCK_RE.match(line[len("lock:"):])
            if m and not m.group(1):
                out.append(LockEntry(kind=m.group(2), mode=m.group(3), pid=int(m.group(4)), file=m.group(5),
                                     blocked=False))
    return out


_LISTING_TRIES = 20


def holds_lock(pid: int, key: str, proc: str = _PROC) -> bool:
    """Does ``pid`` HOLD a lock on the file ``key`` now? Read from the process's own ``fdinfo`` (a ``lock:`` line per
    lock taken through that descriptor, each file one whole read under the file's lock), never from the ``/proc/locks``
    listing, which can skip a live entry (:func:`read_locks`). False for a process that is gone or another user's.

    A pid :func:`withheld` from this process (we are in a CPU lane, it is not: a capped job asking whether its own
    ancestor holds the slot) has no ``fdinfo`` to read, so the listing answers: an entry LISTED did exist, and a held
    lock is missed only when another is released in the middle of that very read, so :data:`_LISTING_TRIES` readings that
    all miss it are taken as "not held"."""
    own = _fdinfo_locks(pid, proc)
    if own is None and withheld(pid, proc):
        return any(pid in holders(key, read_locks(f"{proc}/locks")) for _ in range(_LISTING_TRIES))
    return any(e.file == key and e.pid == pid for e in own or ())


def scan_locks(proc: str = _PROC) -> List[LockEntry]:
    """Every HELD lock found in the ``fdinfo`` of every process this user may read (one entry per taker and file).
    What a "nobody holds it" from the listing is re-checked against: a lock that is held for the whole scan through a
    descriptor some readable process keeps open the whole time IS found (``/proc`` is walked by pid, so a process
    that lives through the walk is never skipped, and each ``fdinfo`` is one whole read). NOT found: a lock all of
    whose descriptors belong to processes of another user (``fdinfo`` is unreadable; the listing still names it,
    unless it skips it), and a BLOCKED waiter (it holds nothing). Cost, measured 2026-11-09 on this box: 35 ms for
    105 readable processes and 1,341 descriptors, so it is the fallback of a reading, never a poll loop's body."""
    seen: Set[Tuple[int, str, str, str]] = set()
    out: List[LockEntry] = []
    try:
        pids = all_pids(proc)
    except OSError:
        return out
    for pid in pids:
        for e in _fdinfo_locks(pid, proc) or ():
            k = (e.pid, e.file, e.kind, e.mode)
            if k not in seen:
                seen.add(k)
                out.append(e)
    return out


class LockTable:
    """ONE reading of who holds which lock file whose "nobody holds it" may be acted on (module docstring: the
    ``/proc/locks`` listing alone cannot say it). Read lazily, each source once: the listing at the first question,
    the :func:`scan_locks` walk only when a file has no listed and no known holder.

    A reading is a moment: a lock taken after it is not in it, so a TAKE is still decided by a non-blocking ``flock``.
    The scan's blind spots are :func:`scan_locks`'s. ``unreadable`` holds the ``OSError`` of a listing that could not
    be read (the scan still answers)."""

    def __init__(self, proc: str = _PROC) -> None:
        self.proc = proc
        self.unreadable: Optional[OSError] = None
        self._listed: Optional[List[LockEntry]] = None
        self._scanned: Optional[List[LockEntry]] = None

    def _listing(self) -> List[LockEntry]:
        if self._listed is None:
            try:
                self._listed = _read_listing(f"{self.proc}/locks")
            except OSError as e:
                self._listed, self.unreadable = [], e
        return self._listed

    def listed_holders(self, key: str, known: Iterable[int] = ()) -> List[int]:
        """The CHEAP reading, for a poll loop: the listed holders of ``key``, else those of the ``known`` pids whose
        own ``fdinfo`` shows them holding it. An empty answer is NOT a verdict: whoever acts on it owes
        :meth:`holders` on this same table first (``utils.heavy_slots.admission`` is the one caller, and does)."""
        return holders(key, self._listing()) or sorted({p for p in known if holds_lock(p, key, self.proc)})

    def holders(self, key: str, known: Iterable[int] = ()) -> List[int]:
        """The pids that TOOK a lock now held on ``key``: the listed ones; when none is listed, the ``known`` pids
        that hold it by their own ``fdinfo``; when none does, whatever :func:`scan_locks` finds. ``[]`` means no
        process this user can read holds it."""
        hs = self.listed_holders(key, known)
        if hs:
            return hs
        if self._scanned is None:
            self._scanned = scan_locks(self.proc)
        return holders(key, self._scanned)

    def waiters(self, key: str) -> List[int]:
        """The pids LISTED blocked on ``key``. A blocked request has no ``fdinfo`` line, so this cannot be re-checked:
        a waiter not listed proves nothing, and nothing may act on its absence."""
        return waiters(key, self._listing())

    def blocked(self) -> Dict[int, List[str]]:
        """``{pid: [key, …]}`` of every LISTED blocked waiter (the same caveat as :meth:`waiters`)."""
        out: Dict[int, List[str]] = {}
        for e in self._listing():
            if e.blocked:
                out.setdefault(e.pid, []).append(e.file)
        return out


def lock_holders(key: str, known: Iterable[int] = (), proc: str = _PROC) -> List[int]:
    """:meth:`LockTable.holders` for one file, from a fresh reading."""
    return LockTable(proc).holders(key, known)


def waiters(key: str, locks: Optional[Iterable[LockEntry]] = None) -> List[int]:
    """The pids LISTED blocked on ``key`` (:meth:`LockTable.waiters`: its absence proves nothing)."""
    locks = read_locks() if locks is None else locks
    return sorted({e.pid for e in locks if e.file == key and e.blocked and e.pid > 0})


def fd_path_for(pid: int, key: str, proc: str = _PROC) -> str:
    """The path by which ``pid`` holds the file ``key`` open ('' when no fd matches) — how a
    lock key's inode is turned back into a name a human can read."""
    d = f"{proc}/{pid}/fd"
    try:
        fds = os.listdir(d)
    except OSError:
        return ""
    ino = key.rsplit(":", 1)[1]
    for fd in fds:
        try:
            st = os.stat(f"{d}/{fd}")
        except OSError:
            continue
        if str(st.st_ino) == ino and f"{os.major(st.st_dev):02x}:{os.minor(st.st_dev):02x}:{ino}" == key:
            try:
                return os.readlink(f"{d}/{fd}")
            except OSError:
                return ""
    return ""


def live_training_runs(proc: str = _PROC) -> Dict[str, int]:
    """``{run_dir (absolute): pid}`` of every live ``train_rl_agent.py`` process that names a
    ``--run-dir``: EVERY run, an agent's CPU-only smoke included (the answer to "is this run directory being
    written?"). Rule 5b's question - "is a TRAINING run live, so agent work takes the agent cores, low priority and a
    slot?" - is ``utils.core_split.training_runs``, which drops agent work; ``live_runs_test.py`` pins who may call this."""
    out: Dict[str, int] = {}
    for pid in all_pids(proc):
        try:
            with open(f"{proc}/{pid}/cmdline", "rb") as f:
                args = [a.decode(errors="replace") for a in f.read().split(b"\0") if a]
            cwd = os.path.realpath(f"{proc}/{pid}/cwd")
        except OSError:
            continue
        if not any(a.endswith("train_rl_agent.py") for a in args[:3]) or "--run-dir" not in args:
            continue
        i = args.index("--run-dir")
        if i + 1 >= len(args):
            continue
        rd = args[i + 1]
        out[rd if os.path.isabs(rd) else os.path.join(cwd, rd)] = pid
    return out
