"""The per-call cost of `utils.fd_wait` against the ``select.select`` it replaced.

    python -m utils.fd_wait_benchmark [--calls 200000] [--reps 7]

Three ways to ask "is this pipe readable?" on a low-numbered descriptor (the only kind ``select`` can take), each
with data waiting and with none (timeout 0, so no call sleeps): ``select.select([fd], [], [], t)``,
``fd_wait.readable(fd, t)`` (a new ``poll`` object per call: what the call sites use) and ``Waiter.readable(t)`` (one
registered ``poll`` object kept). Arms are interleaved; the figure is this process's CPU time per call (the box is
shared), median over the repeats. A benchmark warns, it never stretches: the load average is printed, not used.
"""
from __future__ import annotations

import argparse
import json
import os
import select
import statistics
import sys
import time
from typing import Callable, Dict, List, Optional, Sequence

from utils import fd_wait


def _per_call_ns(fn: Callable[[], object], calls: int) -> float:
    t0 = time.process_time_ns()
    for _ in range(calls):
        fn()
    return (time.process_time_ns() - t0) / calls


def run(calls: int, reps: int) -> Dict[str, object]:
    out: Dict[str, object] = {"schema": "gen3_fd_wait_benchmark_v1", "calls": calls, "reps": reps,
                              "loadavg": list(os.getloadavg()), "python": sys.version.split()[0]}
    for state in ("ready", "empty"):
        r, w = os.pipe()
        try:
            if state == "ready":
                os.write(w, b"x")
            waiter = fd_wait.Waiter(r)
            arms: Dict[str, Callable[[], object]] = {
                "select": lambda: select.select([r], [], [], 0)[0],
                "readable": lambda: fd_wait.readable(r, 0),
                "waiter": lambda: waiter.readable(0),
            }
            want = state == "ready"
            assert bool(arms["select"]()) == arms["readable"]() == arms["waiter"]() == want
            times: Dict[str, List[float]] = {k: [] for k in arms}
            for _ in range(reps):
                for k, fn in arms.items():
                    times[k].append(_per_call_ns(fn, calls))
            med = {k: statistics.median(v) for k, v in times.items()}
            out[state] = {"ns_per_call": med,
                          "readable_over_select": med["readable"] / med["select"],
                          "waiter_over_select": med["waiter"] / med["select"]}
        finally:
            os.close(r)
            os.close(w)
    return out


def main(argv: Optional[Sequence[str]] = None) -> int:
    p = argparse.ArgumentParser(prog="python -m utils.fd_wait_benchmark", description=(__doc__ or "").split("\n")[0])
    p.add_argument("--calls", type=int, default=200_000)
    p.add_argument("--reps", type=int, default=7)
    a = p.parse_args(argv)
    print(json.dumps(run(a.calls, a.reps), indent=1))
    return 0


if __name__ == "__main__":
    sys.exit(main())
