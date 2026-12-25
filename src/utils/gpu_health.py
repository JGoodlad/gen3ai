"""THE GPU HEALTH PROBE: is the card faulted right now? ``python -m utils.gpu_health`` (CPU-safe, no CUDA context).

THE INCIDENT (2026-11-28; the same shape on 2026-11-01). At 18:17:20 the GSP firmware's heartbeat timed out; at 18:17:50
the driver logged a Memory Subsystem Error and Xid 175 against the training child, and at 18:17:53 Xid 154, "GPU
recovery action changed ... to 0x1 (GPU Reset Required)". CUDA never raised: reads returned stale data, the Rust env's
legality guard caught it 23 s later as a CallerError, the crash handler spent 28 min writing an exception save off the
dead card, and then a child thread spun in the driver's teardown, so the launcher blocked in ``wait()`` and every
window chain behind it blocked too. Nothing alerted; a reboot was needed. The kernel log said "reset required" at
18:17:53. This module reads it, so whoever asks (the launcher's supervisor, a window chain, an operator) gets the
answer in a second.

THE TWO SOURCES (both read-only, both bounded, neither opens a CUDA context):

* ``nvidia-smi -q`` (NVML): the live state. FAULT on a ``GPU Recovery Action`` other than None, any "requires reset",
  an ``ERR!`` field, "GPU is lost" / "Unable to determine the device handle" / "fallen off the bus", or an
  ``nvidia-smi`` still alive after SIGKILL (stuck in the driver). A timeout that kills cleanly, a missing binary, or
  a driver it cannot talk to is UNREADABLE, never OK.
* THIS BOOT's kernel log (``journalctl -k -b``; ``/dev/kmsg`` when the journal is not readable): NVRM lines only.
  FAULT on a reset-class Xid (:data:`RESET_CLASS_XIDS`), an Xid 154 whose new recovery action is not None, a GSP
  heartbeat timeout, a "GSP Timeout", a Memory Subsystem Error, "GPU marked for reset" or "fallen off the bus". Any
  other Xid (43, 13, 31, ...: usually one application's channel) is ADVISORY: reported, never a FAULT. A later Xid
  154 back to None, a driver reload ("NVRM: loading NVIDIA"), or an operator's ``clear`` (below) supersedes every
  kernel fault before it. Only an ``NVRM: Xid (`` line is an Xid: the NIC's ``r8169 ... XID 641`` is not.

THE VERDICT. FAULT if any source shows an unsuperseded fault; else OK if ``nvidia-smi`` read clean; else UNKNOWN.
Exit codes: :data:`EXIT_OK` 0, :data:`EXIT_FAULT` 3, :data:`EXIT_UNKNOWN` 4 (1 is the probe itself crashing, 2 a usage
error). One line on stdout, or ``--json``.

THE MARKER (``$GEN3AI_GPU_FAULT_FILE``, else ``~/.local/state/gen3ai/gpu_fault.json``; per user, like the live-play
halt). Written by the launcher when it stops a run on a FAULT (:func:`write_marker`): it says "a run stopped on this
card's fault; its last save may be untrusted, and no launch proceeds until the orchestrator or the owner clears
it after a clean probe" (``designs/ops/TRAINING_RUN_SOP.md``, "GPU fault"). ``python -m utils.gpu_health marker``
shows it (exit 3 while present); ``python -m utils.gpu_health clear --reason TEXT`` moves it to the history beside
it, and acknowledges every kernel line logged before the clear (the probe ignores them after,
so a successful ``nvidia-smi -r`` without a reboot does not FAULT forever; ``nvidia-smi``'s live state still does).
Under pytest the default path is sealed: a read sees no marker, a write raises :class:`MarkerPathUnsealed`.

The procedure (symptoms, recovery order) is ``designs/ops/TRAINING_RUN_SOP.md`` § GPU fault.
"""
from __future__ import annotations

import argparse
import datetime as _dt
import errno
import json
import os
import re
import shutil
import subprocess
import sys
import time
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any, Callable, Dict, List, Optional, Sequence, Tuple

OK = "OK"
FAULT = "FAULT"
UNKNOWN = "UNKNOWN"
EXIT_OK = 0
EXIT_FAULT = 3
EXIT_UNKNOWN = 4
_EXIT = {OK: EXIT_OK, FAULT: EXIT_FAULT, UNKNOWN: EXIT_UNKNOWN}

#: Xids that mean the GPU needs a reset (or worse). Every other Xid is ADVISORY. 175 and 154 are the ones the box has
#: logged before a reboot (2026-11-01, 2026-11-28); 154 is judged by the action it names, not by its number.
RESET_CLASS_XIDS: Dict[int, str] = {
    48: "double-bit ECC error",
    62: "internal micro-controller halt",
    79: "GPU has fallen off the bus",
    95: "uncontained ECC error",
    119: "GSP RPC timeout",
    120: "GSP error",
    175: "GSP RPC timeout",
}

#: Non-Xid NVRM lines that mean the same: (substring, what).
_KERNEL_FAULT_TEXT: Tuple[Tuple[str, str], ...] = (
    ("Heartbeat timed out", "GSP heartbeat timed out"),
    ("GSP Timeout", "GSP timeout"),
    ("Memory Subsystem Error", "memory subsystem error"),
    ("GPU marked for reset", "GPU marked for reset"),
    ("fallen off the bus", "GPU has fallen off the bus"),
)

_XID_RE = re.compile(r"NVRM: Xid \((?P<pci>[^)]*)\): (?P<xid>\d+)\b(?P<rest>.*)")
_XID154_TO_RE = re.compile(r"to 0x[0-9a-fA-F]+ \((?P<action>[^)]*)\)")
_JOURNAL_RE = re.compile(r"^(?P<ts>\d+(?:\.\d+)?) \S+ kernel: (?P<msg>.*)$")

#: Bounds: each source gets this long, then SIGKILL, then this long to die before it counts as stuck in the kernel.
DEFAULT_TIMEOUT_S = 15.0
KILL_REAP_S = 5.0

MARKER_ENV = "GEN3AI_GPU_FAULT_FILE"
MARKER_SCHEMA = "gen3_gpu_fault_v1"
_PYTEST_UNSEALED = Path("/nonexistent/gen3ai-gpu-fault-unsealed-under-pytest.json")


@dataclass(frozen=True)
class Signal:
    source: str                 # "nvidia-smi" | "kernel"
    kind: str                   # "fault" | "advisory" | "clear"
    what: str                   # a short human description
    line: str = ""              # the raw line it came from
    ts: Optional[float] = None  # wall-clock epoch of a kernel line

    def to_dict(self) -> Dict[str, Any]:
        return {"source": self.source, "kind": self.kind, "what": self.what, "line": self.line[:400],
                "ts": self.ts}


@dataclass(frozen=True)
class SourceRead:
    name: str
    readable: bool
    detail: str                 # how it was read, or why it could not be
    signals: Tuple[Signal, ...] = ()

    @property
    def faults(self) -> Tuple[Signal, ...]:
        return tuple(s for s in self.signals if s.kind == "fault")


@dataclass(frozen=True)
class HealthReport:
    verdict: str
    sources: Tuple[SourceRead, ...]
    checked_at: float = field(default_factory=time.time)

    @property
    def fault(self) -> bool:
        return self.verdict == FAULT

    @property
    def exit_code(self) -> int:
        return _EXIT[self.verdict]

    @property
    def faults(self) -> Tuple[Signal, ...]:
        return tuple(s for src in self.sources for s in src.faults)

    @property
    def advisories(self) -> Tuple[Signal, ...]:
        return tuple(s for src in self.sources for s in src.signals if s.kind == "advisory")

    def summary(self) -> str:
        """The reasons, deduplicated by description: ``kernel: Xid 175 (GSP RPC timeout) at 18:17:50; ...``."""
        parts: List[str] = []
        for src in self.sources:
            if not src.readable and not src.faults:
                parts.append(f"{src.name}: unreadable ({src.detail})")
                continue
            shown = src.faults or tuple(s for s in src.signals if s.kind == "advisory")
            if not shown:
                parts.append(f"{src.name}: clean")
                continue
            seen: Dict[str, List[Signal]] = {}
            for s in shown:
                seen.setdefault(s.what, []).append(s)
            items = []
            for what, sigs in seen.items():
                at = f" at {_hms(sigs[0].ts)}" if sigs[0].ts else ""
                n = f" (x{len(sigs)})" if len(sigs) > 1 else ""
                adv = "advisory " if sigs[0].kind == "advisory" else ""
                items.append(f"{adv}{what}{at}{n}")
            parts.append(f"{src.name}: " + "; ".join(items))
        return " | ".join(parts)

    def line(self) -> str:
        return f"gpu_health: {self.verdict} — {self.summary()}"

    def to_dict(self) -> Dict[str, Any]:
        return {"verdict": self.verdict, "exit_code": self.exit_code, "checked_at": self.checked_at,
                "summary": self.summary(),
                "sources": [{"name": s.name, "readable": s.readable, "detail": s.detail,
                             "signals": [g.to_dict() for g in s.signals]} for s in self.sources]}


def _hms(ts: Optional[float]) -> str:
    if not ts:
        return "?"
    return _dt.datetime.fromtimestamp(ts).strftime("%H:%M:%S")


# ----------------------------------------------------------------------------------------------------------------
# Running a command with a hard bound (a faulted driver can leave a process unkillable: never wait on it forever)
# ----------------------------------------------------------------------------------------------------------------

@dataclass(frozen=True)
class CmdResult:
    status: str                 # "ok" | "missing" | "timeout" | "stuck" | "oserror"
    returncode: Optional[int] = None
    stdout: str = ""
    stderr: str = ""
    detail: str = ""


def run_bounded(argv: Sequence[str], timeout_s: float = DEFAULT_TIMEOUT_S) -> CmdResult:
    """Run ``argv``; past ``timeout_s`` SIGKILL it, and if it is still alive :data:`KILL_REAP_S` later, LEAVE it
    (``status="stuck"``) rather than wait. ``subprocess.run`` would wait for a killed child without a bound."""
    exe = shutil.which(argv[0])
    if exe is None:
        return CmdResult("missing", detail=f"`{argv[0]}` is not on PATH")
    try:
        proc = subprocess.Popen([exe, *argv[1:]], stdout=subprocess.PIPE, stderr=subprocess.PIPE, text=True,
                                errors="replace", stdin=subprocess.DEVNULL)
    except OSError as e:
        return CmdResult("oserror", detail=f"`{argv[0]}` could not start: {e}")
    try:
        out, err = proc.communicate(timeout=timeout_s)
        return CmdResult("ok", proc.returncode, out, err)
    except subprocess.TimeoutExpired:
        proc.kill()
        try:
            proc.communicate(timeout=KILL_REAP_S)
        except subprocess.TimeoutExpired:
            return CmdResult("stuck", detail=f"`{argv[0]}` hung {timeout_s:.0f}s and was still alive "
                                             f"{KILL_REAP_S:.0f}s after SIGKILL (PID {proc.pid}, stuck in the kernel)")
        return CmdResult("timeout", detail=f"`{argv[0]}` hung past {timeout_s:.0f}s and was killed")


Runner = Callable[[Sequence[str], float], CmdResult]


# ----------------------------------------------------------------------------------------------------------------
# nvidia-smi -q
# ----------------------------------------------------------------------------------------------------------------

_SMI_FAULT_TEXT: Tuple[Tuple[str, str], ...] = (
    ("requires reset", "nvidia-smi: GPU requires reset"),
    ("gpu is lost", "nvidia-smi: GPU is lost"),
    ("unable to determine the device handle", "nvidia-smi: unable to determine the device handle"),
    ("fallen off the bus", "nvidia-smi: GPU has fallen off the bus"),
)
_RECOVERY_RE = re.compile(r"^\s*GPU Recovery Action\s*:\s*(?P<v>.+?)\s*$", re.MULTILINE)
_ERR_FIELD_RE = re.compile(r"^\s*(?P<k>[^:\n]+?)\s*:\s*ERR!\s*$", re.MULTILINE)


def parse_nvidia_smi(res: CmdResult) -> SourceRead:
    name = "nvidia-smi"
    if res.status == "stuck":
        return SourceRead(name, False, res.detail, (Signal(name, "fault", "nvidia-smi stuck in the driver",
                                                           res.detail),))
    if res.status != "ok":
        return SourceRead(name, False, res.detail)
    text = (res.stdout or "") + "\n" + (res.stderr or "")
    low = text.lower()
    sigs: List[Signal] = []
    for m in _RECOVERY_RE.finditer(text):
        v = m.group("v")
        if v.lower() not in ("none", "n/a"):
            sigs.append(Signal(name, "fault", f"recovery action {v}", m.group(0).strip()))
    for needle, what in _SMI_FAULT_TEXT:
        i = low.find(needle)
        if i >= 0:
            sigs.append(Signal(name, "fault", what, _line_at(text, i)))
    errs = [m.group("k").strip() for m in _ERR_FIELD_RE.finditer(text)]
    if errs:
        sigs.append(Signal(name, "fault", f"ERR! in {', '.join(errs[:4])}" + (" ..." if len(errs) > 4 else ""),
                           f"{len(errs)} field(s) read ERR!"))
    if sigs:
        return SourceRead(name, True, "nvidia-smi -q", tuple(sigs))
    if res.returncode != 0:
        first = next((l.strip() for l in text.splitlines() if l.strip()), "")
        return SourceRead(name, False, f"nvidia-smi -q exited {res.returncode}: {first[:200]}")
    return SourceRead(name, True, "nvidia-smi -q")


def _line_at(text: str, i: int) -> str:
    start = text.rfind("\n", 0, i) + 1
    end = text.find("\n", i)
    return text[start:end if end >= 0 else len(text)].strip()


def read_nvidia_smi(runner: Runner = run_bounded, timeout_s: float = DEFAULT_TIMEOUT_S) -> SourceRead:
    return parse_nvidia_smi(runner(["nvidia-smi", "-q"], timeout_s))


# ----------------------------------------------------------------------------------------------------------------
# The kernel log (this boot)
# ----------------------------------------------------------------------------------------------------------------

def classify_kernel_line(msg: str, ts: Optional[float] = None) -> Optional[Signal]:
    """One kernel message (without the journal prefix) → a :class:`Signal`, or ``None`` for an irrelevant line."""
    if "NVRM:" not in msg:
        return None
    name = "kernel"
    m = _XID_RE.search(msg)
    if m:
        xid = int(m.group("xid"))
        if xid == 154:
            to = _XID154_TO_RE.search(m.group("rest"))
            action = to.group("action").strip() if to else "?"
            if action.lower() == "none":
                return Signal(name, "clear", "Xid 154: recovery action back to None", msg, ts)
            return Signal(name, "fault", f"Xid 154 (recovery action: {action})", msg, ts)
        if xid in RESET_CLASS_XIDS:
            return Signal(name, "fault", f"Xid {xid} ({RESET_CLASS_XIDS[xid]})", msg, ts)
        return Signal(name, "advisory", f"Xid {xid}", msg, ts)
    if "NVRM: loading NVIDIA" in msg:
        return Signal(name, "clear", "NVIDIA driver loaded", msg, ts)
    for needle, what in _KERNEL_FAULT_TEXT:
        if needle in msg:
            return Signal(name, "fault", what, msg, ts)
    return None


def classify_kernel_lines(lines: Sequence[Tuple[Optional[float], str]], *,
                          acknowledged_until: Optional[float] = None) -> Tuple[Signal, ...]:
    """Every signal of ``lines`` (``(epoch, message)`` in log order) still in force: a clear (an Xid 154 back to
    None, a driver load) supersedes everything before it, and so does an operator's clear at ``acknowledged_until``.
    Advisories after the last clear are kept."""
    sigs: List[Signal] = []
    for ts, msg in lines:
        if acknowledged_until is not None and ts is not None and ts <= acknowledged_until:
            continue
        s = classify_kernel_line(msg, ts)
        if s is None:
            continue
        if s.kind == "clear":
            sigs = []
            continue
        sigs.append(s)
    return tuple(sigs)


def parse_journal(text: str) -> List[Tuple[Optional[float], str]]:
    """``journalctl -o short-unix`` output → ``(epoch, message)`` pairs."""
    out: List[Tuple[Optional[float], str]] = []
    for raw in text.splitlines():
        m = _JOURNAL_RE.match(raw)
        if m:
            out.append((float(m.group("ts")), m.group("msg")))
    return out


def parse_kmsg_records(records: Sequence[str], boot_epoch: float) -> List[Tuple[Optional[float], str]]:
    """``/dev/kmsg`` records (``prio,seq,usec,flags;message``) → ``(epoch, message)`` pairs."""
    out: List[Tuple[Optional[float], str]] = []
    for rec in records:
        head, sep, msg = rec.partition(";")
        if not sep:
            continue
        fields = head.split(",")
        try:
            usec = int(fields[2])
        except (IndexError, ValueError):
            continue
        out.append((boot_epoch + usec / 1e6, msg.split("\n", 1)[0]))
    return out


def _read_kmsg(path: str = "/dev/kmsg", max_records: int = 200_000) -> List[str]:
    fd = os.open(path, os.O_RDONLY | os.O_NONBLOCK)
    recs: List[str] = []
    try:
        while len(recs) < max_records:
            try:
                b = os.read(fd, 8192)
            except BlockingIOError:
                break
            except OSError as e:
                if e.errno == errno.EPIPE:      # a record overwritten while reading: skip on
                    continue
                if e.errno == errno.EAGAIN:
                    break
                raise
            if not b:
                break
            recs.append(b.decode("utf-8", "replace"))
    finally:
        os.close(fd)
    return recs


def _boot_epoch() -> float:
    with open("/proc/uptime") as f:
        return time.time() - float(f.read().split()[0])


def read_kernel_log(runner: Runner = run_bounded, timeout_s: float = DEFAULT_TIMEOUT_S, *,
                    kmsg_reader: Callable[[], List[str]] = _read_kmsg,
                    acknowledged_until: Optional[float] = None) -> SourceRead:
    name = "kernel"
    res = runner(["journalctl", "-k", "-b", "--no-pager", "-q", "-o", "short-unix"], timeout_s)
    why = res.detail
    if res.status == "ok" and res.returncode == 0:
        lines = parse_journal(res.stdout)
        if lines:
            return SourceRead(name, True, "journalctl -k -b",
                              classify_kernel_lines(lines, acknowledged_until=acknowledged_until))
        why = "journalctl -k -b returned no kernel lines (no permission to read the journal?)"
    elif res.status == "ok":
        why = f"journalctl exited {res.returncode}: {(res.stderr or '').strip()[:160]}"
    try:
        recs = kmsg_reader()
    except OSError as e:
        return SourceRead(name, False, f"{why}; /dev/kmsg: {e.strerror or e}")
    if not recs:
        return SourceRead(name, False, f"{why}; /dev/kmsg: empty")
    return SourceRead(name, True, "/dev/kmsg",
                      classify_kernel_lines(parse_kmsg_records(recs, _boot_epoch()),
                                            acknowledged_until=acknowledged_until))


# ----------------------------------------------------------------------------------------------------------------
# The probe
# ----------------------------------------------------------------------------------------------------------------

def verdict_of(smi: SourceRead, kernel: SourceRead) -> str:
    if smi.faults or kernel.faults:
        return FAULT
    return OK if smi.readable else UNKNOWN


def probe(*, runner: Runner = run_bounded, timeout_s: float = DEFAULT_TIMEOUT_S,
          kmsg_reader: Callable[[], List[str]] = _read_kmsg,
          acknowledged_until: Optional[float] = None, use_clear_history: bool = True) -> HealthReport:
    """Read both sources (bounded: at most ~2 x (timeout + KILL_REAP_S)) and decide. Never raises."""
    if acknowledged_until is None and use_clear_history:
        acknowledged_until = last_clear_epoch()
    try:
        smi = read_nvidia_smi(runner, timeout_s)
    except Exception as e:  # noqa: BLE001 - a probe answers, it never takes its caller down
        smi = SourceRead("nvidia-smi", False, f"probe error: {e!r}")
    try:
        kernel = read_kernel_log(runner, timeout_s, kmsg_reader=kmsg_reader, acknowledged_until=acknowledged_until)
    except Exception as e:  # noqa: BLE001
        kernel = SourceRead("kernel", False, f"probe error: {e!r}")
    return HealthReport(verdict_of(smi, kernel), (smi, kernel))


# ----------------------------------------------------------------------------------------------------------------
# The durable marker
# ----------------------------------------------------------------------------------------------------------------

class MarkerPathUnsealed(RuntimeError):
    """Under pytest with no ``$GEN3AI_GPU_FAULT_FILE``: a test must never write the real marker."""


def marker_path(*, write: bool = False) -> Path:
    env = os.environ.get(MARKER_ENV)
    if env:
        return Path(env)
    if os.environ.get("PYTEST_CURRENT_TEST"):
        if write:
            raise MarkerPathUnsealed(f"a test tried to WRITE the REAL GPU-fault marker: set ${MARKER_ENV}")
        return _PYTEST_UNSEALED
    return Path.home() / ".local" / "state" / "gen3ai" / "gpu_fault.json"


def history_path(path: Optional[Path] = None) -> Path:
    p = path or marker_path()
    return p.with_name(p.stem + "_history.jsonl")


def write_marker(report: HealthReport, *, cause: str, run_dir: Optional[str] = None,
                 child_pid: Optional[int] = None, extra: Optional[Dict[str, Any]] = None) -> Path:
    """Write (replace) the marker for a FAULT the caller acted on. Atomic."""
    from utils.atomic_io import atomic_write_json
    p = marker_path(write=True)
    rec: Dict[str, Any] = {
        "schema": MARKER_SCHEMA,
        "written_at": _dt.datetime.now().astimezone().isoformat(timespec="seconds"),
        "written_epoch": time.time(),
        "boot_epoch": _safe_boot_epoch(),
        "host_pid": os.getpid(),
        "cause": cause,
        "run_dir": run_dir,
        "child_pid": child_pid,
        "line": report.line(),
        "report": report.to_dict(),
        "meaning": ("a run stopped on a GPU fault: its newest save may have been written off a faulted card; "
                    "resume only from the last clean periodic checkpoint, and launch nothing on this card until "
                    "the orchestrator or the owner clears this marker after a clean probe "
                    "(python -m utils.gpu_health clear --reason ...)"),
    }
    if extra:
        rec.update(extra)
    p.parent.mkdir(parents=True, exist_ok=True)
    atomic_write_json(p, rec, indent=2, sort_keys=True)
    return p


def _safe_boot_epoch() -> Optional[float]:
    try:
        return _boot_epoch()
    except OSError:
        return None


def read_marker(path: Optional[Path] = None) -> Optional[Dict[str, Any]]:
    """The marker, or ``None``. An unreadable marker is still a marker (a stub)."""
    p = path or marker_path()
    if not p.exists():
        return None
    try:
        return json.loads(p.read_text())
    except (OSError, ValueError) as e:
        return {"schema": MARKER_SCHEMA, "unreadable": str(e), "line": f"(unreadable marker at {p})"}


def clear_marker(reason: str, path: Optional[Path] = None) -> Dict[str, Any]:
    """Move the marker (if any) into the history with ``reason``; the clear also acknowledges every kernel line
    logged before now (:func:`last_clear_epoch`). Returns the history record."""
    if not reason.strip():
        raise ValueError("a clear needs a --reason")
    p = path or marker_path(write=True)
    rec = {"cleared_at": _dt.datetime.now().astimezone().isoformat(timespec="seconds"),
           "cleared_epoch": time.time(), "reason": reason, "marker": read_marker(p)}
    h = history_path(p)
    h.parent.mkdir(parents=True, exist_ok=True)
    with open(h, "a") as f:
        f.write(json.dumps(rec, sort_keys=True) + "\n")
    if p.exists():
        p.unlink()
    return rec


def last_clear_epoch(path: Optional[Path] = None) -> Optional[float]:
    """The newest clear's epoch IN THIS BOOT (a clear from an earlier boot acknowledges nothing now), else None."""
    try:
        h = history_path(path or marker_path())
        if not h.exists():
            return None
        last = None
        for raw in h.read_text().splitlines():
            try:
                last = float(json.loads(raw)["cleared_epoch"])
            except (ValueError, KeyError, TypeError):
                continue
        boot = _safe_boot_epoch()
        if last is None or (boot is not None and last < boot):
            return None
        return last
    except OSError:
        return None


# ----------------------------------------------------------------------------------------------------------------
# CLI
# ----------------------------------------------------------------------------------------------------------------

def _marker_line(m: Optional[Dict[str, Any]]) -> str:
    if m is None:
        return "gpu_fault marker: none"
    return (f"gpu_fault marker: PRESENT since {m.get('written_at', '?')} (cause: {m.get('cause', '?')}; "
            f"run: {m.get('run_dir') or '-'}) — {m.get('line', '')}")


def main(argv: Optional[Sequence[str]] = None) -> int:
    ap = argparse.ArgumentParser(prog="python -m utils.gpu_health", description=__doc__.split("\n\n")[0],
                                 allow_abbrev=False)
    ap.add_argument("--json", action="store_true", help="print the full report as JSON")
    ap.add_argument("--timeout", type=float, default=DEFAULT_TIMEOUT_S, help="per-source bound, seconds")
    sub = ap.add_subparsers(dest="cmd")
    sub.add_parser("probe", help="(default) read nvidia-smi and the kernel log; exit 0 OK / 3 FAULT / 4 UNKNOWN")
    mk = sub.add_parser("marker", help="show the durable marker; exit 0 none / 3 present")
    mk.add_argument("--json", action="store_true", dest="json_sub")
    cl = sub.add_parser("clear", help="move the marker to its history (after the recovery steps)")
    cl.add_argument("--reason", required=True)
    args = ap.parse_args(argv)

    if args.cmd == "marker":
        m = read_marker()
        print(json.dumps(m, indent=2, sort_keys=True) if (args.json or args.json_sub) else _marker_line(m))
        return EXIT_OK if m is None else EXIT_FAULT
    if args.cmd == "clear":
        rec = clear_marker(args.reason)
        print(f"gpu_fault marker: cleared ({'was present' if rec['marker'] else 'none was present'}); "
              f"kernel lines before {rec['cleared_at']} are acknowledged; history: {history_path()}")
        return EXIT_OK
    rep = probe(timeout_s=args.timeout)
    m = read_marker()
    if args.json:
        d = rep.to_dict()
        d["marker"] = m
        print(json.dumps(d, indent=2, sort_keys=True))
    else:
        print(rep.line() + ("" if m is None else f" | marker PRESENT since {m.get('written_at', '?')}"))
    return rep.exit_code


if __name__ == "__main__":
    sys.exit(main())
