"""THE CPU LANE: start a command that CANNOT open the NVIDIA driver, whatever it or its children do.

    scripts/ops/cpu_lane.sh <cmd> [args...]            # the shell form
    cpu_lane.argv([...])                               # the Python form: the argv that starts it that way

WHY. ``CUDA_VISIBLE_DEVICES=""`` hides the GPU from CUDA's device LIST, not the driver from the process:
``torch.cuda.is_available()`` still calls ``cudaGetDeviceCount`` -> ``cuInit``, which opens the driver whatever the variable
says (Metamon's agent asks it: ``amago.Experiment`` builds an ``accelerate.Accelerator``, whose default device does), and
``nvidia-smi`` ignores the variable. On 2026-12-21 the kernel's Xid 175 named a CPU-only Kakuna peer in a driver call, on a card
whose firmware had already stopped: a victim, not a shown cause. But a CPU lane that makes and drops driver clients
beside a live training run is needless exposure, and an environment variable cannot end it.

HOW. A Landlock domain (an unprivileged kernel LSM, ABI 5+), put on this process and then ``exec``: the command keeps the
pid, process group, session, cgroup, affinity, nice, environment, descriptors and exit status, with no process in
between. The kernel checks every ``open`` in the domain BEFORE the device driver's own open runs, every descendant
inherits it, and nothing can lift it. The rules grant read, write and device ioctls on everything that exists EXCEPT the
nodes of :func:`denied` (``/dev/nvidia*``, ``/dev/dri``); a node that appears in ``/dev`` later has no rule, so it is
refused too. FAIL CLOSED: a kernel without Landlock, a rule that cannot be added, or an inherited descriptor on a denied
node is exit :data:`EXIT_NO_LANE` and the command does not run.

WHAT ELSE CHANGES IN A LANE (inherent to the domain, so in-lane code must know it):

* ``no_new_privs``: a setuid program (``sudo``, ``nvidia-modprobe``) gains nothing; ``mount`` / ``bwrap`` are refused;
* a process OUTSIDE the lane keeps its ptrace-gated ``/proc`` files (``environ``, ``fdinfo``, ``maps``, ``cwd``, ``exe``) from
  one inside; ``stat``, ``cmdline``, ``cgroup`` and signals are unchanged. :func:`utils.procfs.withheld` tells that refusal
  from another user's process; ``procfs.holds_lock`` answers without ``fdinfo`` there.

NOT covered: a process started for the lane by someone outside it (``systemd-run --user`` as a SERVICE, an existing daemon),
and ``open(node, 3)`` (access mode 3, which asks for neither read nor write: the open passes, every later ioctl is refused;
no NVIDIA library uses it). This is a guard against accident, not a sandbox for hostile code.

STDLIB ONLY and standalone: it runs as ``python -I -S <this file>`` in front of any interpreter's command.
"""
from __future__ import annotations

import ctypes
import os
import signal
import struct
import sys
from typing import Callable, Dict, List, Mapping, NoReturn, Optional, Sequence

#: The lane could not be put in force, so the command did NOT run.
EXIT_NO_LANE = 84
#: ``CUDA_VISIBLE_DEVICES`` values that hide every GPU: the declaration "this job is CPU-only".
CUDA_HIDDEN = ("", "-1")
DEV = "/dev"
#: More names in ``/dev`` to refuse (comma list). It can only ADD: a test proves the lane on ``zero``, not on the card.
ALSO_DENY_ENV = "GEN3AI_CPU_LANE_ALSO_DENY"

_CREATE_RULESET, _ADD_RULE, _RESTRICT_SELF = 444, 445, 446      # one number on every architecture
_CREATE_RULESET_VERSION = 1
_RULE_PATH_BENEATH = 1
_PR_SET_NO_NEW_PRIVS = 38
_WRITE_FILE, _READ_FILE, _REFER, _IOCTL_DEV = 1 << 1, 1 << 2, 1 << 13, 1 << 15
#: What the domain decides. Every other right (execute, list, create, remove, truncate) is left alone. ``REFER`` is named
#: because an unnamed one is always refused, and a cross-directory rename would then fail.
_FILE_RIGHTS = _READ_FILE | _WRITE_FILE | _IOCTL_DEV
_HANDLED = _FILE_RIGHTS | _REFER
#: ``_IOCTL_DEV`` arrived in ABI 5 (Linux 6.10).
MIN_ABI = 5


class NoLane(RuntimeError):
    """The lane cannot be put in force."""


def cuda_hidden(env: Optional[Mapping[str, str]] = None) -> bool:
    """Does ``env`` (default: this process's) declare a CPU-only job, i.e. hide every GPU? Unset does not."""
    return (os.environ if env is None else env).get("CUDA_VISIBLE_DEVICES") in CUDA_HIDDEN


def argv(cmd: Sequence[str]) -> List[str]:
    """The argv that runs ``cmd`` in a CPU lane, in place (the pid ``Popen`` returns IS the command's)."""
    return [sys.executable, "-I", "-S", os.path.abspath(__file__), "--", *cmd]


def denied(path: str) -> bool:
    """Is ``path`` a node the lane may not open: ``/dev/nvidia*`` (control, UVM, modeset and capability nodes included),
    ``/dev/dri`` (the same driver's DRM nodes; a CPU lane draws nothing), or one ``$GEN3AI_CPU_LANE_ALSO_DENY`` adds?"""
    d, name = os.path.split(path)
    return d == DEV and (name.startswith("nvidia") or name == "dri"
                         or name in os.environ.get(ALSO_DENY_ENV, "").split(","))


def _syscall(nr: int, *args: object) -> int:
    libc = ctypes.CDLL(None, use_errno=True)
    r = libc.syscall(ctypes.c_long(nr), *args)
    if r < 0:
        e = ctypes.get_errno()
        raise OSError(e, os.strerror(e))
    return int(r)


def abi() -> int:
    """The kernel's Landlock ABI (0: it has none, or it is disabled)."""
    try:
        return _syscall(_CREATE_RULESET, None, ctypes.c_size_t(0), ctypes.c_uint32(_CREATE_RULESET_VERSION))
    except OSError:
        return 0


def _allow(ruleset: int, path: str, access: int) -> None:
    """Grant ``access`` on ``path`` and everything beneath it (a node that has gone since it was listed is skipped)."""
    try:
        fd = os.open(path, os.O_PATH | os.O_NOFOLLOW | os.O_CLOEXEC)
    except FileNotFoundError:
        return
    try:
        rule = struct.pack("=Qi", access, fd)
        _syscall(_ADD_RULE, ctypes.c_int(ruleset), ctypes.c_int(_RULE_PATH_BENEATH), rule, ctypes.c_uint32(0))
    finally:
        os.close(fd)


def _allow_entries(ruleset: int, parent: str, skip: Callable[[str], bool]) -> None:
    """Grant every entry of ``parent`` but those ``skip`` names. A link gets no rule: it is decided where it points."""
    for name in sorted(os.listdir(parent)):
        p = os.path.join(parent, name)
        if not skip(p) and not os.path.islink(p):
            _allow(ruleset, p, _FILE_RIGHTS)


def close_driver() -> None:
    """Put THIS process (and all it will start) in the lane, for good. :class:`NoLane` when the kernel cannot."""
    for name in os.listdir("/proc/self/fd"):
        try:
            target = os.readlink(f"/proc/self/fd/{name}")
        except OSError:
            continue                    # the listing's own descriptor
        if any(denied(p) for p in _with_parents(target)):
            raise NoLane(f"descriptor {name} is already open on {target}: the caller handed a GPU node to a CPU lane")
    have = abi()
    if have < MIN_ABI:
        raise NoLane(f"this kernel's Landlock ABI is {have}, the lane needs {MIN_ABI} (Linux 6.10+ with landlock in "
                     "/sys/kernel/security/lsm)")
    try:
        ruleset = _syscall(_CREATE_RULESET, struct.pack("=Q", _HANDLED), ctypes.c_size_t(8), ctypes.c_uint32(0))
        try:
            _allow(ruleset, "/", _REFER)
            _allow_entries(ruleset, "/", lambda p: p == DEV)
            _allow_entries(ruleset, DEV, denied)
            if ctypes.CDLL(None, use_errno=True).prctl(_PR_SET_NO_NEW_PRIVS, 1, 0, 0, 0) != 0:
                raise OSError(ctypes.get_errno(), "prctl(PR_SET_NO_NEW_PRIVS)")
            _syscall(_RESTRICT_SELF, ctypes.c_int(ruleset), ctypes.c_uint32(0))
        finally:
            os.close(ruleset)
    except OSError as e:
        raise NoLane(f"the kernel refused the lane: {e}") from e


def why_not(timeout_s: float = 30.0) -> Optional[str]:
    """Why a lane cannot be put in force here, or ``None`` when one can: a lane is really started, around ``true``. This
    process stays outside it. For a caller that must go on without its child (the trainer) and cannot learn it from the
    exit status of a detached one."""
    import subprocess

    try:
        r = subprocess.run(argv(["true"]), capture_output=True, text=True, timeout=timeout_s)
    except (OSError, subprocess.SubprocessError) as e:
        return f"{type(e).__name__}: {e}"
    return None if r.returncode == 0 else (r.stderr.strip() or f"exit {r.returncode}")


def _with_parents(path: str) -> List[str]:
    out = [path]
    while os.path.dirname(path) not in ("", path):
        path = os.path.dirname(path)
        out.append(path)
    return out


def _started_env() -> Dict[bytes, bytes]:
    """The environment this process was STARTED with: the interpreter may have added to its own (``LC_CTYPE``)."""
    with open("/proc/self/environ", "rb") as f:
        return dict(kv.split(b"=", 1) for kv in f.read().split(b"\0") if b"=" in kv)


def run(cmd: Sequence[str]) -> NoReturn:
    """Become ``cmd``, in a CPU lane."""
    try:
        close_driver()
    except (NoLane, OSError) as e:
        print(f"[cpu_lane] REFUSING: {e}. The command did NOT run. exit {EXIT_NO_LANE}", file=sys.stderr, flush=True)
        sys.exit(EXIT_NO_LANE)
    for s in (signal.SIGPIPE, signal.SIGXFSZ):      # the interpreter ignores these two, and exec would pass that on
        signal.signal(s, signal.SIG_DFL)
    try:
        os.execvpe(cmd[0], list(cmd), _started_env())
    except OSError as e:
        print(f"[cpu_lane] cannot run {cmd[0]!r}: {e.strerror}", file=sys.stderr, flush=True)
        sys.exit(127)


def main(args: Optional[Sequence[str]] = None) -> int:
    a = list(sys.argv[1:] if args is None else args)
    if a[:1] == ["--"]:
        a = a[1:]
    elif not a or a[0] in ("-h", "--help"):
        print(__doc__)
        return 0 if a else 2
    if not a:
        print("[cpu_lane] REFUSING: no command to run", file=sys.stderr)
        return 2
    run(a)


if __name__ == "__main__":
    sys.exit(main())
