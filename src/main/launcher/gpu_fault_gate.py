"""The launcher's GPU-FAULT guard: a faulted card stops the run LOUDLY, at once, and is never restarted onto.

THE INCIDENT (2026-11-28, ``utils.gpu_health``'s docstring has the timeline): the card's GSP firmware died, CUDA never
raised, the child wrote an exception save off the dead card for 28 min and then hung in the driver's teardown; the
launcher waited in ``wait()`` for ever and nothing alerted.

THE THREE SEAMS (no new process: the probe is two bounded reads, ``nvidia-smi -q`` and the kernel log):

1. THE PREFLIGHT (:func:`verdict_for_launch`, from ``_prepare_session`` and ``--dry-run``): a CUDA launch is refused
   while the probe says FAULT or the durable marker (``utils.gpu_health.marker_path``) is present; exit
   ``LAUNCHER_GPU_FAULT`` (10), before the pin, the worktree or the run dir exist.
2. THE WATCH (:class:`GpuWatch`, driven by ``_supervise``): the probe every :data:`GPU_HEALTH_INTERVAL_S` while the
   child runs, and once after EVERY child exit (a crash, an interval restart, a window pause, a quit), so no restart is
   ever spawned onto a card the probe calls faulted. On a FAULT the launcher writes the marker, SIGKILLs the child (a
   SIGTERM would ask it for one more save off the faulted card) and exits 10.
3. THE REAP BOUND (``_supervise``): a child still alive :data:`UNREAPABLE_AFTER_S` after its SIGKILL is stuck in the
   kernel (a driver teardown). The launcher stops waiting, says so, leaves the PID behind and exits 10 on a FAULT,
   else ``LAUNCHER_CHILD_UNREAPABLE`` (11).

UNKNOWN is never a stop (a box with no readable source must still train); it is reported once at the preflight.
Under pytest the probe is SEALED (an UNKNOWN that reads nothing) unless a test injects its own: a test must never
depend on this box's kernel log.
"""
from __future__ import annotations

import os
import time
from dataclasses import dataclass
from typing import Any, Callable, Dict, List, Optional

from utils import gpu_health

#: How often the supervisor asks while a child runs. A probe costs ~0.2 s; the incident's fault sat 28 min unseen.
GPU_HEALTH_INTERVAL_S = 300.0
#: How long a SIGKILLed child may take to be reaped before the launcher stops waiting on it.
UNREAPABLE_AFTER_S = 60.0

ProbeFn = Callable[[], "gpu_health.HealthReport"]


def _sealed_probe() -> "gpu_health.HealthReport":
    s = gpu_health.SourceRead("probe", False, "sealed under pytest")
    return gpu_health.HealthReport(gpu_health.UNKNOWN, (s,))


def default_probe() -> ProbeFn:
    """The real probe, or the sealed one under pytest."""
    if os.environ.get("PYTEST_CURRENT_TEST"):
        return _sealed_probe
    return gpu_health.probe


def applies(device: Optional[str], debug: bool) -> bool:
    """A launch whose child will run on CUDA, by the trainer's own device rule (``utils.desktop_gpu``)."""
    from utils.desktop_gpu import nvidia_gpu_visible, resolve_device
    return resolve_device(device or "auto", debug, nvidia_gpu_visible).startswith("cuda")


@dataclass(frozen=True)
class GpuFaultVerdict:
    applies: bool
    report: Optional["gpu_health.HealthReport"] = None
    marker: Optional[Dict[str, Any]] = None

    @property
    def refused(self) -> bool:
        return self.applies and (self.marker is not None or (self.report is not None and self.report.fault))

    def lines(self) -> List[str]:
        if not self.applies:
            return ["gpu health   : - exempt (the child runs on CPU)"]
        out: List[str] = []
        if self.report is not None and self.report.fault:
            out.append(f"gpu health   : ✗ REFUSED (GPU FAULT, exit 10): {self.report.line()}")
        elif self.report is not None and self.report.verdict == gpu_health.UNKNOWN:
            out.append(f"gpu health   : ⚠ UNKNOWN (not a refusal): {self.report.line()}")
        elif self.report is not None:
            out.append(f"gpu health   : ✓ {self.report.line()}")
        if self.marker is not None:
            out.append(f"gpu health   : ✗ REFUSED (GPU FAULT, exit 10): the GPU-fault marker {gpu_health.marker_path()} "
                       f"is present ({self.marker.get('written_at', '?')}, cause: {self.marker.get('cause', '?')}, "
                       f"run: {self.marker.get('run_dir') or '-'}). Follow TRAINING_RUN_SOP.md § GPU fault, then "
                       "`python -m utils.gpu_health clear --reason ...`")
        return out


def verdict_for_launch(device: Optional[str], *, debug: bool, probe_fn: Optional[ProbeFn] = None,
                       marker_fn: Callable[[], Optional[Dict[str, Any]]] = gpu_health.read_marker) -> GpuFaultVerdict:
    if not applies(device, debug):
        return GpuFaultVerdict(False)
    return GpuFaultVerdict(True, (probe_fn or default_probe())(), marker_fn())


class GpuWatch:
    """The supervisor's periodic probe. ``check()`` never raises (an error is an UNKNOWN)."""

    def __init__(self, probe_fn: Optional[ProbeFn] = None, *, interval_s: float = GPU_HEALTH_INTERVAL_S,
                 clock: Callable[[], float] = time.monotonic) -> None:
        self._probe = probe_fn or default_probe()
        self._interval = float(interval_s)
        self._clock = clock
        self._next = clock() + self._interval

    def due(self) -> bool:
        return self._clock() >= self._next

    def check(self) -> "gpu_health.HealthReport":
        self._next = self._clock() + self._interval
        try:
            return self._probe()
        except Exception as e:  # noqa: BLE001 - a probe fault never stops a run
            return gpu_health.HealthReport(gpu_health.UNKNOWN,
                                           (gpu_health.SourceRead("probe", False, f"probe error: {e!r}"),))


def record_fault(report: "gpu_health.HealthReport", *, cause: str, run_dir: Optional[str],
                 child_pid: Optional[int]) -> List[str]:
    """Write the marker and return the FATAL banner's lines (the caller shows them). A marker that cannot be written
    is said so in the banner, never swallowed."""
    try:
        where = f"marker written: {gpu_health.write_marker(report, cause=cause, run_dir=run_dir, child_pid=child_pid)}"
    except Exception as e:  # noqa: BLE001
        where = f"⚠ the GPU-fault marker could NOT be written ({e!r})"
    return [
        f"🛑🛑 GPU FAULT ({cause}) — will NOT restart onto this card: {report.summary()}",
        f"   {where}",
        "   the child's newest save may be untrusted: resume only from the last CLEAN periodic checkpoint; "
        "recovery order: designs/ops/TRAINING_RUN_SOP.md § GPU fault (nvidia-smi -r, else a reboot = the owner)",
    ]
