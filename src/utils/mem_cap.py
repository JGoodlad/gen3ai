"""Run ONE command under a hard memory cap, in its OWN transient systemd scope, inside ONE shared
heavy-job slice — so a runaway job is OOM-killed ALONE and never takes the Claude session with it.

USAGE
    scripts/ops/mem_cap.sh <GB> <cmd> [args...]                 # the shell form
    scripts/ops/mem_cap.sh --name k8trace 24 timeout 2h python -m main.compile_inventory run ...
    scripts/ops/mem_cap.sh --status                              # the slice and every capped job now
    python -m utils.mem_cap [--name N] [--slice-gb G] [--term-grace S] [--max-run-s S] <GB> -- <cmd> [args...]
    scripts/ops/mem_cap.sh --max-s 300 24 <cmd>                  # a SHORT job (<= 600 s): the short lane, killed past its bound
    scripts/ops/mem_cap.sh --max-run-s 3000 24 <cmd>             # a LONG job's RUN-TIME bound: counted from the command's start

    # composes with the GPU lock in BOTH orders. NEVER put a ``timeout`` OUTSIDE a job that may queue for a heavy slot:
    # it counts the queue wait, fires while the job is still waiting and loses its place (2026-11-09: three agents, 25-120
    # min of queueing each). Bound the RUN with ``--max-run-s`` (THE RUN-TIME BOUND, below). An outer signal still stops
    # the scope (STOPPING A JOB, below):
    scripts/ops/gpu_lock.sh scripts/ops/mem_cap.sh 24 timeout 1h python ...
    scripts/ops/mem_cap.sh 24 scripts/ops/gpu_lock.sh timeout 1h python ...
    scripts/ops/mem_cap.sh --term-grace 300 24 python ...         # a longer grace for a job that saves on SIGTERM

WHY. On 2026-09-30 three global OOM kills (15:33, 16:44, 16:54; ``journalctl -k``) each killed one
python3 that had grown to 74-82 GB anonymous RSS on this 89 GB box. Every agent process and the Claude
Code session itself lived in ONE ``tmux-spawn-*.scope`` whose ``OOMPolicy`` was ``stop`` (the user
manager's ``DefaultOOMPolicy``), so after the kernel killed the offender systemd tore down the whole
scope — claude, every agent, every detached ``setsid`` job — three times. The owner has since set
``DefaultOOMPolicy=continue`` (``~/.config/systemd/user.conf.d/oom.conf``), so an OOM kill no longer
stops the session's scope; this module is the other half: a heavy job never gets to exhaust the box.

THE THREE LAYERS, all put in force and VERIFIED before the command starts:

1. **A per-job cap.** The command runs in a transient scope ``gen3ai-capped-<name>-<pid>.scope`` with
   ``MemoryMax=<GB>G``, ``MemorySwapMax=0`` (swap would turn an overrun into an hour of thrash) and
   ``OOMPolicy=stop`` (an OOM kill inside the job stops the WHOLE job, not one worker of it).
2. **An aggregate cap.** Every capped job lives in ONE slice, ``gen3ai-heavy.slice``
   (``$GEN3AI_HEAVY_SLICE``), whose ``MemoryMax`` is DECLARED at every launch — default
   ``DEFAULT_SLICE_GB`` (64 GB of the box's 89 GB, leaving ~25 GB for Claude, the desktop and the page
   cache; ``--slice-gb`` / ``$GEN3AI_HEAVY_SLICE_GB``). Set with ``systemctl --user set-property
   --runtime`` — a RUNTIME drop-in under ``/run/user/<uid>/systemd/user.control/``, gone at reboot and
   re-declared by the next launch. Two jobs that fit their own caps but not the slice's: the kernel
   kills the LARGER first. ⚠️ That is NOT a guarantee that a sibling survives: a sibling that
   ALLOCATES in the few milliseconds while the victim's memory is still being released finds the
   slice still at its limit and no eligible victim left but itself, and the kernel OOM-kills it too
   (kernel 7.0 log, 2026-10-01: 2 of 85 slice-level OOMs on this box; both times the SECOND OOM was
   invoked by the sibling's own allocation, 1-5 ms after the first kill). Its report is truthful
   (its own scope's ``Result=oom-kill``, exit 86). A per-job cap has no such cross-job effect —
   treat the slice cap as the box's backstop, not as a scheduler.
3. **A victim preference.** Inside the scope the job's ``oom_score_adj`` is raised to ``+500``
   (``OOM_SCORE_ADJ``; raising needs no privilege), so if the KERNEL ever has to choose box-wide it
   picks a heavy job over the Claude processes (which sit at 0, and could only be lowered with
   ``CAP_SYS_RESOURCE``).

The command runs as a child of a tiny stdlib SUPERVISOR inside the scope, which checks
``memory.max`` / ``memory.swap.max`` / the slice's ``memory.max`` in its own cgroup BEFORE starting the
command — a cap that is not in force is a REFUSAL (``EXIT_NOCAP``), never an uncapped run — and reads
``memory.peak`` after it. A scope that ended cleanly is garbage-collected at once, so this is the only
place the peak of a well-behaved job can be read; an OOM-killed scope stays loaded as ``failed`` with
``Result=oom-kill`` and ``MemoryPeak``, which this wrapper reads and then ``reset-failed``s.

HEAVY-JOB SLOTS (2026-10-19, ``utils.heavy_slots``): while a training run is live (or with ``--slot``)
the job first takes one of the box's heavy slots, admitted by ITS CAP: it runs while the caps of the running jobs
fit the box's memory, at most 4 at once (``utils.heavy_admission``; ``python -m utils.heavy_slots --admission count``
is the fixed count of 2 again), waiting with a
visible line, FIFO (the oldest waiter gets the next free slot; ``--no-wait`` refuses at once, exit 87). A job the orchestrator marks BLOCKING
(``$GEN3AI_BLOCKING=<reason>`` or ``--blocking <reason>``) bypasses them; a job inside a holder (the
routine gate holds one) takes none. ``--status`` lists holders, the queue and the bypassers.

The slot is tied to the JOB, not the wrapper (D-2, 2026-10-20): the locked fd is handed to the supervisor and the
job (``pass_fds``), so the slot stays held while any process of the job's tree lives - including the grace a
SIGKILLed wrapper leaves a job that defers SIGTERM (``--status`` marks a slot whose locker is gone "owner gone");
a normal end still releases it at once.

THE SHORT LANE (2026-10-23, ``utils.heavy_slots``): ``--max-s S`` (or ``$GEN3AI_HEAVY_SLOT_MAX_S=S``; 0 < S <= 600) declares
the job short. It queues in the short lane - it may jump ahead of a queued LONG job (at most 3 times per long job; FIFO
among shorts and among longs) - and in return it runs under a HARD TIMEOUT of S + 30 s (``$GEN3AI_SHORT_MARGIN_S`` can only
narrow the 30), enforced by the supervisor: SIGTERM at the deadline, then the ordinary ``--term-grace`` (<= 60 s for a short
job) to SIGKILL of everything left in the scope. An overrun is labelled on stderr, ``[mem_cap] SHORT-LANE OVERRUN: ...
Re-queue it as a LONG job``, and exits ``EXIT_SHORT_OVERRUN`` (88): its output is incomplete and it must be re-run WITHOUT
the declaration, in bounded chunks. The deadline binds only a job that took a slot of its own: with no run live and no
lease (no slot wanted), under BLOCKING / ``gpu_lock`` (bypass) or inside a slot holder (re-entrant) nothing is killed, so an
ambient ``$GEN3AI_HEAVY_SLOT_MAX_S`` cannot cut a ship gate. A declaration above 600 s or a ``--term-grace`` above 60 s is
refused (exit 2).

THE RUN-TIME BOUND (2026-11-09): ``--max-run-s S`` (S > 0, any lane, no ceiling) stops the job S seconds after THE COMMAND
STARTS. The clock is the supervisor's, started when the command is spawned, so the wait for a heavy slot (and, under
``gate_lock.sh``, for the gate lock) is NEVER counted and a queued job cannot be killed by it. At the bound the job is
stopped exactly like a stop signal (SIGTERM forwarded, ``--term-grace`` later SIGKILL of everything left in the scope, a
``setsid`` worker included - which a ``timeout`` INSIDE the wrapper never reaches), labelled ``[mem_cap] RUN-TIME BOUND:
...`` and exits ``EXIT_RUN_TIMEOUT`` (89). Unlike the short lane's deadline it binds whether or not the job took a slot of
its own (it is a bound on the run, not the price of a lane). It is also how an INDIVISIBLE job holds a slot past the 45-minute
chunk (``utils.heavy_slots``, "HOLD A SLOT PER BOUNDED CHUNK"): the slot records the bound, ``--status`` shows what is left of
it, and a bound up to 2 h is within policy (an unbounded hold past 60 min is the one that is flagged). With ``--max-s`` too, the earlier of the two deadlines stops
the job and names itself (88 or 89). It is the replacement for a ``timeout`` OUTSIDE the wrapper, which counts the queue
wait and, firing there, loses the job's place in the queue.

STOPPING A JOB (2026-10-19, ``gen3_mem_cap_stop_v1``; backlog row "a ``timeout`` OUTSIDE mem_cap.sh does not
stop a trainer", U4 finding (a) 2026-10-02: ``timeout 590 mem_cap.sh … <trainer>`` ran 12 min past its bound
and needed a SIGKILL by PID). SIGINT / SIGTERM / SIGHUP — from ``timeout``, a terminal, a ``kill`` of the
wrapper — are forwarded wrapper -> supervisor -> command (the command may save and exit: the trainer's
deferred abort does). Then ``--term-grace`` seconds (default ``DEFAULT_TERM_GRACE_S``; ``$GEN3AI_MEM_CAP_
TERM_GRACE_S``) after the FIRST stop signal the supervisor SIGKILLs **every process left in the scope** — a
worker that ``setsid``-ed out of the process group included, which ``timeout``'s own group kill never
reaches — and a command that exits on the signal gets its leftover descendants swept the same way (SIGTERM,
then SIGKILL at the deadline), so a stopped job leaves an EMPTY scope. The wrapper's own death by SIGKILL
(``timeout -k``, ``kill -9`` of its PID) is a stop signal too: the supervisor asks the kernel for
``PR_SET_PDEATHSIG`` SIGTERM, so the job never outlives its wrapper (and its heavy slot) uncapped and
unslotted. The exit status is the command's (143 for SIGTERM, 137 once the grace killed it). What it does
NOT cover: a command that exits NORMALLY leaving a detached background process behind (nothing was asked to
stop; that process stays in the scope, listed by ``--status``).

THE CPU LANE (2026-12-21, ``utils.cpu_lane``): a job started with every GPU hidden (``CUDA_VISIBLE_DEVICES`` empty or ``-1``)
is CPU-only, and its command is started so that neither it nor any descendant can OPEN the NVIDIA driver (the variable alone
does not stop ``cuInit`` or ``nvidia-smi``). A GPU job is never put in one: the variable unset or naming a device, a job
under ``gpu_lock`` (``gpu_lock.gpu_job``), or one whose command line names ``gpu_lock.sh``. A lane that cannot be put in force
is ``cpu_lane.EXIT_NO_LANE`` (84) and the command did not run.

EXIT STATUS: the command's own (128+N if signal N killed it); ``EXIT_OOM`` (86) when the job was
OOM-killed at its cap or the slice's; ``EXIT_NOCAP`` (85) when the cap could not be put in force (no
user manager, no memory controller, systemd-run refused); 2 = usage. The ``[mem_cap]`` lines on
stderr are the record — a command may itself exit 85/86; ``EXIT_SHORT_OVERRUN`` (88) / ``EXIT_RUN_TIMEOUT`` (89)
when the short lane's deadline / ``--max-run-s`` stopped it.

VERIFIED on this box (systemd 259, cgroup v2, ``memory`` delegated to ``user@1000.service``): a
``systemd-run --user --scope`` from INSIDE the tmux scope creates a sibling scope under the user
manager with the cap in force; it does NOT inherit the caller's cgroup. Linux + systemd only.
"""
from __future__ import annotations

import os
import re
import shutil
import signal
import subprocess
import sys
import tempfile
from dataclasses import dataclass
from typing import Callable, Dict, List, Optional, Sequence, Tuple

from utils import cpu_lane
from utils import gpu_lock as GL
from utils import heavy_admission as HA
from utils import heavy_slots as HS

#: the heavy slice's names live in ``utils.heavy_admission`` (the slots read the running caps from the slice's cgroup)
SLICE_ENV, SLICE_GB_ENV = HA.SLICE_ENV, HA.SLICE_GB_ENV
DEFAULT_SLICE, DEFAULT_SLICE_GB = HA.DEFAULT_SLICE, HA.DEFAULT_SLICE_GB
slice_name, slice_gb = HA.slice_name, HA.slice_gb
OOM_SCORE_ADJ = 500
TERM_GRACE_ENV = "GEN3AI_MEM_CAP_TERM_GRACE_S"
#: Seconds from the FIRST stop signal to SIGKILL of everything left in the scope. A graceful stop
#: (the trainer's checkpoint-and-exit, a pytest teardown, a cargo shutdown) takes seconds; a job that has
#: not ended in a minute is not going to, and "a timeout that does not stop the job" was the hazard.
DEFAULT_TERM_GRACE_S = 60.0
UNIT_PREFIX = HA.UNIT_PREFIX
#: every option ``main`` takes before ``<GB>`` (:func:`declared_cap_gb` reads a command line with the same two lists)
VALUE_FLAGS = ("--name", "--slice-gb", "--term-grace", "--blocking", "--max-s", "--max-run-s")
BARE_FLAGS = ("--slot", "--no-wait")
EXIT_NOCAP = 85
EXIT_OOM = 86
EXIT_SHORT_OVERRUN = HS.EXIT_SHORT_OVERRUN       # 88
#: ``--max-run-s``: the job was still running S seconds after its command STARTED (queue time never counted) and was stopped.
EXIT_RUN_TIMEOUT = 89
#: The supervisor's report tag for the deadline that fired: the short lane's, or ``--max-run-s``.
DEADLINE_SHORT, DEADLINE_RUN = "overrun", "runlimit"
GiB = 1 << 30
PAGE = 4096

# Runs INSIDE the scope, as ``python -I -S -c SUPERVISOR <report> <job max> <slice max> <adj> <grace> <wrapper pid> -- cmd...``.
# Stdlib only and import-light: it must not depend on PYTHONPATH (and must not perturb the command's).
# STOPPING (module docs): the handlers are installed BEFORE the command starts (a stop signal in the window
# between its start and its handlers used to kill the supervisor and orphan the command); the first stop
# signal is forwarded to the command and arms SIGALRM for ``grace`` seconds, which SIGKILLs EVERY process in
# the scope; a command that ends on the signal has its leftover descendants swept; and the supervisor asks the
# kernel for SIGTERM when its own parent (the wrapper) dies.
SUPERVISOR = r"""
import os, signal, subprocess, sys, time
report, want, want_slice, adj, grace, wrapper, slot_fd, deadline, kind = sys.argv[1:10]
cmd = sys.argv[11:]
grace, deadline = float(grace), float(deadline)
def rd(p):
    try:
        with open(p) as f:
            return f.read().strip()
    except OSError:
        return ""
def out(s):
    with open(report, "a") as f:
        f.write(s + "\n")
def say(s):
    os.write(2, ("[mem_cap] " + s + "\n").encode())
rel = ""
for line in rd("/proc/self/cgroup").splitlines():
    if line.startswith("0::"):
        rel = line[3:]
cg = "/sys/fs/cgroup" + rel
got, swap, got_slice = rd(cg + "/memory.max"), rd(cg + "/memory.swap.max"), rd(os.path.dirname(cg) + "/memory.max")
if (got, swap, got_slice) != (want, "0", want_slice):
    out("nocap cgroup=%s memory.max=%r (want %s) memory.swap.max=%r (want 0) slice memory.max=%r (want %s)"
        % (rel, got, want, swap, got_slice, want_slice))
    sys.exit(%(nocap)d)
with open("/proc/self/oom_score_adj", "w") as f:
    f.write(adj)
def scope_pids():
    # every LIVE process of the scope but this one (a zombie is dead; its parent or the subreaper reaps it)
    me, live = os.getpid(), []
    for tok in rd(cg + "/cgroup.procs").split():
        pid = int(tok)
        st = rd("/proc/%d/stat" % pid)
        if pid != me and st and st[st.rfind(")") + 2:][:1] != "Z":
            live.append(pid)
    return live
def sweep(sig):
    n = 0
    for pid in scope_pids():
        try:
            os.kill(pid, sig)
            n += 1
        except OSError:
            pass
    return n
child, stop = None, []        # stop = [first stop signal's time, its number]
def on_stop(n, _f):
    if not stop:
        stop.extend([time.monotonic(), n])
        signal.setitimer(signal.ITIMER_REAL, grace)
        say("signal %d received: forwarded to the job; every process left in the scope is SIGKILLed in %g s" % (n, grace))
    if child is not None:
        child.send_signal(n)
def on_alarm(_n, _f):
    say("the %g s grace after the stop signal is over: SIGKILL to the %d process(es) still in the scope" % (grace, sweep(signal.SIGKILL)))
for s in (signal.SIGINT, signal.SIGTERM, signal.SIGHUP):
    signal.signal(s, on_stop)
signal.signal(signal.SIGALRM, on_alarm)
try:    # the wrapper's death (kill -9, timeout -k) is a stop signal too: the job must not outlive it
    import ctypes
    ctypes.CDLL(None).prctl(1, int(signal.SIGTERM), 0, 0, 0)        # PR_SET_PDEATHSIG
    if os.getppid() != int(wrapper):                                # already orphaned: the kernel will not say so
        on_stop(signal.SIGTERM, None)
except Exception:
    pass
out("started cgroup=%s" % rel)
try:
    # the heavy slot's locked fd rides into the job (D-2): the slot lives as long as the job's process tree does,
    # so the grace a SIGKILLed wrapper leaves a SIGTERM-deferring job is not a window with a free slot
    child = subprocess.Popen(cmd, pass_fds=(int(slot_fd),) if int(slot_fd) >= 0 else ())
except OSError as e:
    out("done 127 %s 0" % (rd(cg + "/memory.peak") or "0"))
    print("[mem_cap] cannot run %r: %s" % (cmd[0], e), file=sys.stderr)
    sys.exit(127)
if stop:
    child.send_signal(stop[1])
# a declared-SHORT job (the short lane; kind "overrun") or one with --max-run-s (kind "runlimit") has a hard timeout: at
# ``deadline`` seconds FROM THE COMMAND'S START (this clock starts here, after every queue) it is stopped exactly as if its
# wrapper had been SIGTERMed (forward, grace, sweep) and the report says which bound fired - the wrapper labels it and
# exits EXIT_SHORT_OVERRUN / EXIT_RUN_TIMEOUT
t_start, rc = time.monotonic(), None
while rc is None:
    try:
        rc = child.wait(timeout=max(0.0, t_start + deadline - time.monotonic()) if deadline > 0 and not stop else None)
    except subprocess.TimeoutExpired:
        if not stop:
            out("%s %g %g" % (kind, deadline, time.monotonic() - t_start))
            say(("RUN-TIME BOUND" if kind == "runlimit" else "SHORT-LANE deadline") + ": still running %g s after it started; stopping it (SIGTERM, SIGKILL in %g s)" % (deadline, grace))
            on_stop(signal.SIGTERM, None)
if stop:    # asked to stop: the scope must end up EMPTY (the command's descendants, a setsid-ed worker too)
    left = scope_pids()
    if left:
        say("the job ended on the stop signal with %d process(es) left in the scope: SIGTERM to them" % sweep(signal.SIGTERM))
        while scope_pids() and time.monotonic() < stop[0] + grace:
            time.sleep(0.05)
    for _ in range(100):
        if not sweep(signal.SIGKILL):
            break
        time.sleep(0.02)
    signal.setitimer(signal.ITIMER_REAL, 0)
kills = 0
for line in rd(cg + "/memory.events").splitlines():
    k, _, v = line.partition(" ")
    if k == "oom_kill":
        kills = int(v)
out("done %d %s %d" % (rc, rd(cg + "/memory.peak") or "0", kills))
sys.exit(128 - rc if rc < 0 else rc)
""".replace("%(nocap)d", str(EXIT_NOCAP))


def _stderr(msg: str) -> None:
    print(msg, file=sys.stderr, flush=True)


def gb_to_bytes(gb: float) -> int:
    """GB (GiB) -> bytes, page-aligned DOWN exactly as the kernel stores ``memory.max``."""
    if not gb > 0:
        raise ValueError(f"a memory cap must be > 0 GB, got {gb!r}")
    return max(PAGE, int(gb * GiB) // PAGE * PAGE)


def fmt_gb(n: Optional[int]) -> str:
    return "?" if n is None else f"{n / GiB:.2f} GB"


def _declared(cmd: Sequence[str]) -> Optional[Tuple[Dict[str, str], float]]:
    """``({flag: value}, cap in GB)`` of a command line that IS a capped job (``…/mem_cap.sh [options] <GB> <cmd…>``), else
    ``None`` (not mem_cap, an unknown option, no or a malformed cap): the one scan the two ``declared_*`` readers share."""
    args = list(cmd)
    if not args or os.path.basename(args[0]) != "mem_cap.sh":
        return None
    flags: Dict[str, str] = {}
    i = 1
    while i < len(args) and args[i].startswith("--") and args[i] != "--":
        if args[i] in VALUE_FLAGS:
            if i + 1 < len(args):
                flags[args[i]] = args[i + 1]
            i += 2
        elif args[i] in BARE_FLAGS:
            i += 1
        else:
            return None
    try:
        gb = float(args[i])
        gb_to_bytes(gb)
    except (IndexError, ValueError):
        return None
    return (flags, gb) if gb < float("inf") else None


def declared_cap_gb(cmd: Sequence[str]) -> Optional[float]:
    """The cap a command line declares when it IS a capped job (``…/mem_cap.sh [options] <GB> <cmd…>``), else ``None``.
    ``utils.gate_lock`` takes the routine gate's heavy slot before its ``mem_cap.sh`` child exists; this is how that slot
    is admitted by the gate's own cap (``utils.heavy_admission``) and not by the fixed count."""
    d = _declared(cmd)
    return None if d is None else d[1]


def declared_run_bound_s(cmd: Sequence[str]) -> Optional[float]:
    """The ``--max-run-s`` a capped command line declares (``ship_gate.sh run --max-run-s S`` builds one), else ``None``:
    the gate's own heavy slot records it, so ``--status`` shows the gate's end and a bounded hold is not flagged."""
    d = _declared(cmd)
    if d is None or "--max-run-s" not in d[0]:
        return None
    try:
        return parse_max_run_s(d[0]["--max-run-s"])
    except ValueError:
        return None


def term_grace_s() -> float:
    """The grace between the first stop signal and the SIGKILL of the scope (``$GEN3AI_MEM_CAP_TERM_GRACE_S``
    or `DEFAULT_TERM_GRACE_S`). A malformed value raises ValueError — never a silently different bound."""
    raw = os.environ.get(TERM_GRACE_ENV)
    return parse_grace(raw) if raw else DEFAULT_TERM_GRACE_S


def parse_grace(raw: object) -> float:
    try:
        g = float(raw)  # type: ignore[arg-type]
    except (TypeError, ValueError):
        raise ValueError(f"a stop grace must be a number of seconds > 0, got {raw!r}") from None
    if not (0.0 < g < float("inf")):        # NaN fails the comparison too
        raise ValueError(f"a stop grace must be a number of seconds > 0 and finite, got {raw!r}")
    return g


def parse_max_run_s(raw: object) -> float:
    """``--max-run-s``: a finite number of seconds > 0 (``ValueError`` otherwise). No ceiling: it bounds a LONG job's run."""
    try:
        s = float(raw)  # type: ignore[arg-type]
    except (TypeError, ValueError):
        raise ValueError(f"must be a number of seconds > 0, got {raw!r}") from None
    if not (0.0 < s < float("inf")):
        raise ValueError(f"must be a finite number of seconds > 0, got {raw!r}")
    return s


def effective_deadline(short_deadline_s: Optional[float], max_run_s: Optional[float]) -> Tuple[Optional[float], str]:
    """The ONE deadline the supervisor enforces, and whose it is: the EARLIER of the short lane's hard timeout and
    ``--max-run-s`` (a tie is the short lane's: its label says what to do next). Both count from the command's start."""
    if max_run_s is not None and (short_deadline_s is None or max_run_s < short_deadline_s):
        return max_run_s, DEADLINE_RUN
    return short_deadline_s, DEADLINE_SHORT


def default_name(cmd: Sequence[str]) -> str:
    """A unit-name-safe label for ``cmd``: the module of a ``python -m X``, else argv[0]'s basename,
    looking through the wrappers that usually lead (``timeout``, ``env``, ``nice``, the GPU lock)."""
    args = list(cmd)
    while args:
        base = os.path.basename(args[0])
        if base in ("timeout", "env", "nice", "ionice", "nohup", "setsid", "gpu_lock.sh", "mem_cap.sh"):
            args = args[1:]
            while args and (args[0].startswith("-") or "=" in args[0] or re.fullmatch(r"[\d.]+[smhd]?", args[0])):
                args = args[1:]
            continue
        if base.startswith("python") and "-m" in args[1:]:
            i = args.index("-m")
            if i + 1 < len(args):
                return sanitize(args[i + 1])
        return sanitize(base)
    return "job"


def sanitize(s: str) -> str:
    return (re.sub(r"[^A-Za-z0-9_.]+", "_", s).strip("_.") or "job")[:48]


def _env() -> dict:
    """The environment the systemd clients need — ``XDG_RUNTIME_DIR`` locates the user manager, and a
    cron or a ``setsid`` job may not carry it."""
    env = dict(os.environ)
    if not env.get("XDG_RUNTIME_DIR"):
        cand = f"/run/user/{os.getuid()}"
        if os.path.isdir(cand):
            env["XDG_RUNTIME_DIR"] = cand
    return env


def _systemctl(*args: str) -> subprocess.CompletedProcess:
    return subprocess.run(["systemctl", "--user", *args], env=_env(), capture_output=True, text=True)


def unit_props(unit: str, *props: str) -> dict:
    r = _systemctl("show", unit, *(f"-p{p}" for p in props))
    out = {}
    for line in r.stdout.splitlines():
        k, _, v = line.partition("=")
        out[k] = v
    return out


def declare_slice(name: str, cap_bytes: int) -> Optional[str]:
    """Put the aggregate cap on the slice (runtime only). Returns an error string, or ``None``."""
    r = _systemctl("set-property", "--runtime", name, f"MemoryMax={cap_bytes}", "MemorySwapMax=0")
    return None if r.returncode == 0 else (r.stderr.strip() or f"systemctl exited {r.returncode}")


@dataclass
class CapResult:
    rc: int                   # this wrapper's exit status (the command's own, or EXIT_OOM / EXIT_NOCAP)
    unit: str
    oom: bool
    peak_bytes: Optional[int]
    cmd_rc: Optional[int]     # the command's own exit status, when it ran to an exit
    overrun: bool = False     # a declared-short job ran past its hard timeout and was stopped (rc = EXIT_SHORT_OVERRUN)
    timed_out: bool = False   # --max-run-s: still running S s after the command started, stopped (rc = EXIT_RUN_TIMEOUT)


def is_cpu_job(cmd: Sequence[str]) -> bool:
    """Is this a CPU-only job, which runs in a CPU lane (module docs, THE CPU LANE)?"""
    return (cpu_lane.cuda_hidden() and GL.gpu_job() is None
            and not any(os.path.basename(a) == "gpu_lock.sh" for a in cmd))


def capped_argv(cmd: Sequence[str], cap_bytes: int, *, unit: str, slice_: str, slice_bytes: int,
                report: str, adj: int = OOM_SCORE_ADJ, grace: float = DEFAULT_TERM_GRACE_S,
                slot_fd: Optional[int] = None, deadline_s: Optional[float] = None,
                deadline_kind: str = DEADLINE_SHORT) -> List[str]:
    """The ``systemd-run`` argv that runs ``cmd`` under the supervisor in a capped scope. ``deadline_s``: the hard timeout,
    seconds from the command's start (``None``: none); ``deadline_kind``: whose it is (the short lane's or ``--max-run-s``).
    ``--expand-environment=no``: the command's arguments reach it AS TYPED. Without it ``systemd-run --scope`` expands
    them itself (systemd 259, executed 2026-12-24): ``$$`` arrives as ``$``, ``$X`` / ``${X}`` as the WRAPPER's value,
    and an argument that is one unset ``$X`` is dropped, shifting every later one."""
    return ["systemd-run", "--user", "--scope", "--quiet", "--expand-environment=no", f"--slice={slice_}",
            "-p", f"MemoryMax={cap_bytes}", "-p", "MemorySwapMax=0", "-p", "OOMPolicy=stop",
            "--unit", unit, "--",
            sys.executable, "-I", "-S", "-c", SUPERVISOR, report, str(cap_bytes), str(slice_bytes), str(adj),
            repr(grace), str(os.getpid()), str(-1 if slot_fd is None else slot_fd),
            repr(float(deadline_s)) if deadline_s else "0", deadline_kind, "--", *cmd]


def run_capped(cmd: Sequence[str], gb: float, *, name: Optional[str] = None,
               slice_: Optional[str] = None, slice_gb_: Optional[float] = None,
               term_grace: Optional[float] = None, slot_fd: Optional[int] = None,
               deadline_s: Optional[float] = None, declared_s: Optional[float] = None,
               max_run_s: Optional[float] = None,
               log: Callable[[str], None] = _stderr) -> CapResult:
    """Run ``cmd`` capped at ``gb`` GB in its own scope inside the heavy slice; report and return.
    ``slot_fd``: the heavy slot's locked fd (``heavy_slots.slot_fd``), handed to the supervisor and the job so
    the slot lives as long as any process of the job's tree (a SIGKILLed wrapper stops the job after the grace).
    A stop signal (SIGINT / SIGTERM / SIGHUP) reaching this process is forwarded to the supervisor, which
    SIGKILLs the whole scope ``term_grace`` seconds after the first one (module docs, STOPPING A JOB).
    ``deadline_s`` (+ ``declared_s``, for the label): the short lane's hard timeout - an overrun is stopped like a stop
    signal and reported as ``CapResult(rc=EXIT_SHORT_OVERRUN, overrun=True)`` (module docs, THE SHORT LANE).
    ``max_run_s``: the run-time bound, seconds from the COMMAND's start (no queue wait is ever counted) - stopped the same
    way and reported as ``CapResult(rc=EXIT_RUN_TIMEOUT, timed_out=True)``. With both, the earlier deadline binds."""
    deadline_s, kind = effective_deadline(deadline_s, max_run_s)
    cap = gb_to_bytes(gb)
    lane = is_cpu_job(cmd)
    grace = parse_grace(term_grace) if term_grace is not None else term_grace_s()
    sl = slice_ or slice_name()
    sl_bytes = gb_to_bytes(slice_gb() if slice_gb_ is None else slice_gb_)
    unit = f"{UNIT_PREFIX}{sanitize(name) if name else default_name(cmd)}-{os.getpid()}.scope"
    if shutil.which("systemd-run") is None or shutil.which("systemctl") is None:
        log("[mem_cap] REFUSING: systemd-run/systemctl not found — the cap cannot be put in force")
        return CapResult(EXIT_NOCAP, unit, False, None, None)
    err = declare_slice(sl, sl_bytes)
    if err is not None:
        log(f"[mem_cap] REFUSING: could not declare {sl} MemoryMax={fmt_gb(sl_bytes)}: {err}")
        return CapResult(EXIT_NOCAP, unit, False, None, None)
    if cap > sl_bytes:
        log(f"[mem_cap] WARNING: job cap {fmt_gb(cap)} exceeds the slice cap {fmt_gb(sl_bytes)} — the slice binds")
    log(f"[mem_cap] cap {fmt_gb(cap)} (swap 0) · unit {unit} · slice {sl} (aggregate cap {fmt_gb(sl_bytes)}) "
        f"· oom_score_adj +{OOM_SCORE_ADJ}" + (" · CPU lane (the NVIDIA driver cannot be opened)" if lane else ""))
    fd, report = tempfile.mkstemp(prefix="gen3ai_mem_cap_", suffix=".txt", dir=_env().get("XDG_RUNTIME_DIR"))
    os.close(fd)
    holder: List[subprocess.Popen] = []
    pending: List[int] = []                 # a stop signal that arrives before the supervisor exists

    def _forward(n: int, _frame: object) -> None:
        if holder:
            holder[0].send_signal(n)
        else:
            pending.append(n)

    # the handlers are in place BEFORE the supervisor starts: a SIGTERM in that window used to kill this
    # wrapper outright, leaving a scope nobody reports on or stops
    fwd = {s: signal.signal(s, _forward) for s in (signal.SIGINT, signal.SIGTERM, signal.SIGHUP)}
    try:
        child = subprocess.Popen(capped_argv(cpu_lane.argv(cmd) if lane else cmd, cap, unit=unit, slice_=sl, slice_bytes=sl_bytes, report=report,
                                             grace=grace, slot_fd=slot_fd, deadline_s=deadline_s, deadline_kind=kind),
                                 env=_env(),
                                 pass_fds=() if slot_fd is None else (slot_fd,))
        holder.append(child)
        for n in pending:
            child.send_signal(n)
        raw_rc = child.wait()
        with open(report) as f:
            lines = f.read().splitlines()
    finally:
        for s, h in fwd.items():
            signal.signal(s, h)
        os.unlink(report)
    return _verdict(unit, cap, sl, sl_bytes, raw_rc, lines, log, declared_s=declared_s, grace=grace)


def _verdict(unit: str, cap: int, sl: str, sl_bytes: int, raw_rc: int, lines: List[str],
             log: Callable[[str], None], *, declared_s: Optional[float] = None,
             grace: float = DEFAULT_TERM_GRACE_S) -> CapResult:
    props = unit_props(unit, "Result", "MemoryPeak", "LoadState")
    rc = 128 - raw_rc if raw_rc < 0 else raw_rc
    done = [ln.split() for ln in lines if ln.startswith("done ")]
    nocap = [ln for ln in lines if ln.startswith("nocap ")]
    peak: Optional[int] = None
    if props.get("Result") == "oom-kill" or (done and int(done[-1][3]) > 0):
        try:
            peak = int(props.get("MemoryPeak", ""))
        except ValueError:
            peak = int(done[-1][2]) if done else None
        which = "its OWN cap" if peak is not None and peak >= cap - (8 << 20) else f"the SLICE's aggregate cap ({sl})"
        log(f"[mem_cap] OOM-KILLED: {unit} hit {which} — peak {fmt_gb(peak)} of job cap {fmt_gb(cap)} "
            f"(slice cap {fmt_gb(sl_bytes)}); only this scope was stopped. exit {EXIT_OOM}")
        _systemctl("reset-failed", unit)
        return CapResult(EXIT_OOM, unit, True, peak, None)
    if nocap:
        log(f"[mem_cap] REFUSING: the cap was not in force inside {unit}: {nocap[-1][6:]}")
        return CapResult(EXIT_NOCAP, unit, False, None, None)
    late = [ln.split() for ln in lines if ln.startswith(DEADLINE_RUN + " ")]
    if late:
        bound, elapsed = float(late[-1][1]), float(late[-1][2])
        peak = int(done[-1][2]) if done else None
        log(f"[mem_cap] RUN-TIME BOUND: {unit} was still running {bound:g} s after its command started (--max-run-s; the "
            f"wait for a heavy slot or the gate lock is not counted): SIGTERM sent, SIGKILL of everything left in the scope "
            f"{grace:g} s later. Its work is INCOMPLETE. exit {EXIT_RUN_TIMEOUT}")
        HS.log_event(HS.lock_dir(), "run_timeout", unit=unit, max_run_s=bound, ran_s=round(elapsed, 1))
        return CapResult(EXIT_RUN_TIMEOUT, unit, False, peak, None, timed_out=True)
    over = [ln.split() for ln in lines if ln.startswith(DEADLINE_SHORT + " ")]
    if over:
        deadline, elapsed = float(over[-1][1]), float(over[-1][2])
        peak = int(done[-1][2]) if done else None
        log(f"[mem_cap] SHORT-LANE OVERRUN: {unit} was declared short ({HS.MAX_S_ENV} / --max-s "
            f"{declared_s if declared_s is not None else '?'} s) and was still running at its {deadline:g} s hard timeout "
            f"(declared + {HS.short_margin_s():g} s margin): SIGTERM sent, SIGKILL of everything left in the scope "
            f"{grace:g} s later. Its work is INCOMPLETE - re-queue it as a LONG job: drop --max-s / unset {HS.MAX_S_ENV} and "
            f"hold the slot per bounded chunk (<= {HS.CHUNK_MIN} min). exit {EXIT_SHORT_OVERRUN}")
        HS.log_event(HS.lock_dir(), "overrun", unit=unit, declared_s=declared_s, deadline_s=deadline, ran_s=round(elapsed, 1))
        return CapResult(EXIT_SHORT_OVERRUN, unit, False, peak, None, overrun=True)
    if not done:
        if not any(ln.startswith("started") for ln in lines):
            log(f"[mem_cap] REFUSING: {unit} never started (systemd-run exit {rc}) — the command did NOT run")
            _systemctl("reset-failed", unit)
            return CapResult(EXIT_NOCAP, unit, False, None, None)
        log(f"[mem_cap] {unit} ended without reporting (supervisor exit {rc}: killed by a signal?) — peak unknown")
        _systemctl("reset-failed", unit)
        return CapResult(rc, unit, False, None, None)
    cmd_rc, peak = int(done[-1][1]), int(done[-1][2])
    cmd_rc = 128 - cmd_rc if cmd_rc < 0 else cmd_rc
    log(f"[mem_cap] done: {unit} exit {cmd_rc} · peak {fmt_gb(peak)} of cap {fmt_gb(cap)} "
        f"({100.0 * peak / cap:.0f}%) · not OOM-killed")
    return CapResult(cmd_rc, unit, False, peak, cmd_rc)


def status(log: Callable[[str], None] = print) -> int:
    sl = slice_name()
    p = unit_props(sl, "MemoryMax", "MemoryCurrent", "MemoryPeak", "ActiveState")
    log(f"{sl}: {p.get('ActiveState', '?')} · current {p.get('MemoryCurrent', '?')} · cap {p.get('MemoryMax', '?')}")
    r = _systemctl("list-units", "--all", "--no-legend", "--plain", f"{UNIT_PREFIX}*")
    for line in r.stdout.splitlines():
        unit = line.split()[0]
        q = unit_props(unit, "ActiveState", "Result", "MemoryCurrent", "MemoryPeak", "MemoryMax")
        log(f"  {unit}: {q.get('ActiveState')}/{q.get('Result')} current {q.get('MemoryCurrent')} "
            f"peak {q.get('MemoryPeak')} cap {q.get('MemoryMax')}")
    return 0


def main(argv: Optional[Sequence[str]] = None) -> int:
    args = list(sys.argv[1:] if argv is None else argv)
    if not args or args[0] in ("-h", "--help"):
        print(__doc__)
        return 0 if args else 2
    if args[0] == "--status":
        status()
        print(HS.format_human(HS.collect()))
        return 0
    name: Optional[str] = None
    sgb: Optional[float] = None
    grace: Optional[float] = None
    force_slot, wait = False, True
    max_s: Optional[float] = None
    max_run_s: Optional[float] = None
    while args and args[0].startswith("--") and args[0] != "--":
        flag = args.pop(0)
        if flag not in VALUE_FLAGS + BARE_FLAGS:
            print(f"[mem_cap] unknown option {flag!r}", file=sys.stderr)
            return 2
        if flag == "--name" and args:
            name = args.pop(0)
        elif flag == "--slice-gb" and args:
            sgb = float(args.pop(0))
        elif flag == "--term-grace" and args:
            try:
                grace = parse_grace(args.pop(0))
            except ValueError as e:
                print(f"[mem_cap] REFUSING: --term-grace: {e}", file=sys.stderr)
                return 2
        elif flag == "--slot":
            force_slot = True
        elif flag == "--no-wait":
            wait = False
        elif flag == "--blocking" and args:
            os.environ[HS.BLOCKING_ENV] = args.pop(0)      # the child inherits the mark
        elif flag == "--max-s" and args:
            try:
                max_s = HS.parse_max_s(args.pop(0), source="--max-s")
            except HS.ShortLaneError as e:
                print(f"[mem_cap] REFUSING: {e}", file=sys.stderr)
                return 2
        elif flag == "--max-run-s" and args:
            try:
                max_run_s = parse_max_run_s(args.pop(0))
            except ValueError as e:
                print(f"[mem_cap] REFUSING: --max-run-s: {e}", file=sys.stderr)
                return 2
        else:
            print(f"[mem_cap] unknown option {flag!r}", file=sys.stderr)
            return 2
    if not args:
        print("[mem_cap] REFUSING: no cap given (mem_cap <GB> <cmd...>)", file=sys.stderr)
        return 2
    try:
        gb = float(args.pop(0))
        gb_to_bytes(gb)
    except ValueError as e:
        print(f"[mem_cap] REFUSING: the first argument must be the cap in GB (> 0): {e}", file=sys.stderr)
        return 2
    if args and args[0] == "--":
        args.pop(0)
    if not args:
        print("[mem_cap] REFUSING: no command to run", file=sys.stderr)
        return 2
    try:
        grace = term_grace_s() if grace is None else grace        # a bad $GEN3AI_MEM_CAP_TERM_GRACE_S is a refusal
    except ValueError as e:
        print(f"[mem_cap] REFUSING: ${TERM_GRACE_ENV}: {e}", file=sys.stderr)
        return 2
    try:
        max_s = HS.declared_max_s() if max_s is None else max_s    # the ambient declaration; a malformed one is a refusal
    except HS.ShortLaneError as e:
        print(f"[mem_cap] REFUSING: {e}", file=sys.stderr)
        return 2
    if max_s is not None and grace > HS.SHORT_GRACE_MAX_S:
        print(f"[mem_cap] REFUSING: a SHORT-lane job's stop grace is at most {HS.SHORT_GRACE_MAX_S:g} s (its worst-case slot hold "
              f"is declared + {HS.short_margin_s():g} s margin + the grace), got {grace:g} s: lower --term-grace / "
              f"${TERM_GRACE_ENV}, or drop the declaration and queue as a LONG job", file=sys.stderr)
        return 2
    try:
        with HS.heavy_slot(args, force=force_slot, wait=wait, max_s=max_s, cap_gb=gb, run_bound_s=max_run_s) as slot:
            res = run_capped(args, gb, name=name, slice_gb_=sgb, term_grace=grace, slot_fd=HS.slot_fd(slot),
                             deadline_s=HS.short_deadline_s(slot, max_s), declared_s=max_s, max_run_s=max_run_s)
            if slice_name() == DEFAULT_SLICE:
                # the measurement the admission rule is tuned from: every capped job's cap and peak (a test slice logs none)
                HS.log_event(HS.lock_dir(), "capped", unit=res.unit, cap_gb=gb, slot=slot, rc=res.rc, oom=res.oom,
                             peak_gb=None if res.peak_bytes is None else round(res.peak_bytes / GiB, 3))
            return res.rc
    except (HS.SlotsFull, TimeoutError) as e:
        print(str(e), file=sys.stderr)
        return HS.EXIT_SLOTS_FULL


if __name__ == "__main__":
    sys.exit(main())
