"""T70: every ``main.*`` process makes libgomp's idle threads SLEEP (``main/__init__.py``; ``designs/ops/core_split.md``
§10). A multi-threaded CPU forward under libgomp's default wait policy spins its idle threads, and three such jobs on
the six agent CPUs collapsed more than 6x. libgomp reads ``OMP_WAIT_POLICY`` once, at ``import torch``, so the package
must set it before any tool module can load torch. Each case fails when the line in ``main/__init__.py`` is removed."""
from __future__ import annotations

import ast
import os
import subprocess
import sys

import main
from utils.paths import src_path, src_root

#: what a fresh process reports after ``import main``: the policy, and whether torch was already loaded
_PROBE = "import os, sys, main; print(os.environ.get('OMP_WAIT_POLICY'), 'torch' in sys.modules)"


def _fresh(inherited):
    env = {k: v for k, v in os.environ.items() if k != "OMP_WAIT_POLICY"}
    env["PYTHONPATH"] = str(src_root())
    env["CUDA_VISIBLE_DEVICES"] = ""
    if inherited is not None:
        env["OMP_WAIT_POLICY"] = inherited
    out = subprocess.run([sys.executable, "-c", _PROBE], env=env, capture_output=True, text=True, timeout=60,
                         check=True).stdout.split()
    return out[0], out[1] == "True"


def test_a_main_process_sets_the_passive_wait_policy_before_torch_can_load():
    """With nothing inherited, ``import main`` (which ``python -m main.<tool>`` runs before the tool's own modules)
    leaves ``OMP_WAIT_POLICY=passive`` in the environment, torch not yet loaded, so libgomp reads it."""
    assert main.OMP_WAIT_POLICY == "passive"
    assert _fresh(None) == ("passive", False)


def test_an_inherited_wait_policy_wins():
    """``setdefault``: a policy the caller typed (a measurement of the spinning default) is kept."""
    assert _fresh("active") == ("active", False)


def test_the_package_imports_nothing_that_could_load_torch_first():
    """The owner only works if ``main/__init__.py`` stays import-light: ``os`` and nothing else."""
    tree = ast.parse(src_path("main", "__init__.py").read_text())
    mods = {a.name for n in tree.body if isinstance(n, ast.Import) for a in n.names} | {
        n.module for n in tree.body if isinstance(n, ast.ImportFrom)}
    assert mods == {"os"}
