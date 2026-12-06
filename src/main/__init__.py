"""The ``main`` package: every ``python -m main.<tool>`` imports this file before any of the tool's own modules.

**Idle OpenMP threads SLEEP in every ``main.*`` process** (T70; ``designs/ops/core_split.md`` §10). A CPU forward
on more than one torch thread (``main.h2h`` on cpu, ``main.untaught_meter``, ``main.plateau``, ``main.cycle_monitor``,
``main.team_strength``, ``main.probe_battery``, ``main.ops.eval_trace_gen``: 3 or 4 threads) leaves its waiting
threads SPINNING under libgomp's default wait policy; three such jobs on the six agent CPUs collapsed more than 6x,
99 % of their samples in libgomp's barrier waits. libgomp reads ``OMP_WAIT_POLICY`` once, when it is loaded (at
``import torch``), so it is set HERE, before any tool can import torch, and every process a tool spawns inherits it.
``setdefault``: a value already in the environment wins. It changes scheduling, never a number.
"""
import os as _os

#: libgomp's wait policy for every ``main.*`` process (the docstring); ``main/omp_wait_policy_test.py`` pins it
OMP_WAIT_POLICY = "passive"
_os.environ.setdefault("OMP_WAIT_POLICY", OMP_WAIT_POLICY)
