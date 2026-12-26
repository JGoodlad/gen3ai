"""Make this folder importable as ``main.insights.bank`` under ANY code tree on ``PYTHONPATH``.

A model runs with the code of its training pin, where ``main.insights`` does not exist. A bank script is run by
path and loads this file by path before anything else (``runpy``: it is not an import, so the scripts' only imports
of the library are ``from main.insights.bank import ...``, which every gate reads as local code):

    import os, runpy, sys
    runpy.run_path(os.path.join(sys.argv[1], "pin_boot.py"))["as_package"](sys.argv[1])
    from main.insights.bank import bank_model as BM

Standard library only.
"""
from __future__ import annotations

import os
import sys
import types


def as_package(bank_dir: str) -> None:
    """Register ``bank_dir`` as the package ``main.insights.bank`` (and its parent as ``main.insights``), so that
    ``from main.insights.bank import bank_pure`` finds THIS folder's files whatever tree ``main`` comes from.
    The modules are bare packages (no ``__init__`` runs): nothing of the host tree's ``main.insights`` is read."""
    import main

    bank_dir = os.path.abspath(bank_dir)
    if not os.path.isfile(os.path.join(bank_dir, "bank_pure.py")):
        raise RuntimeError(f"{bank_dir} is not the trace-bank folder (no bank_pure.py)")
    for name in [n for n in sys.modules if n == "main.insights" or n.startswith("main.insights.")]:
        del sys.modules[name]
    parent = types.ModuleType("main.insights")
    parent.__path__ = [os.path.dirname(bank_dir)]
    bank = types.ModuleType("main.insights.bank")
    bank.__path__ = [bank_dir]
    sys.modules["main.insights"] = parent
    sys.modules["main.insights.bank"] = bank
    parent.bank = bank                                        # type: ignore[attr-defined]
    main.insights = parent                                    # type: ignore[attr-defined]
