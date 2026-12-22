"""A hermetic reference world for every archive-grooming test: the named-checkpoint scan (``named_refs``) never reads
the owner's real ``~/.claude/jobs`` / handoffs / chain scripts, and a synthetic repo need not be a git checkout.

* ``$HOME`` is a fresh ``<tmp_path>/home`` holding the three reference roots, empty (``refs_home(tmp_path)`` returns
  it), so every default-home scan is the test's own.
* A ``repo_root`` that is NOT a git work tree is listed by walking it (the fixtures' repos are plain dirs); a real git
  repo still goes through the real ``git ls-files``, and ``named_refs_test.py`` calls the unpatched function to pin
  the production refusal of a non-git root.
"""

from __future__ import annotations

import os

import pytest

from main.ops.archive_grooming import named_refs
from utils import procfs

_REAL_COMMITTED = named_refs.committed_sources


def refs_home(tmp_path) -> str:
    home = os.path.join(str(tmp_path), "home")
    for rel, _pattern in named_refs.HOME_ROOTS:
        os.makedirs(os.path.join(home, rel), exist_ok=True)
    return home


def _walk_or_git(repo_root: str):
    if os.path.exists(os.path.join(repo_root, ".git")):
        return _REAL_COMMITTED(repo_root)
    out = []
    for d, dirs, files in os.walk(repo_root):
        dirs.sort()
        for f in sorted(files):
            p = os.path.join(d, f)
            rel = os.path.relpath(p, repo_root)
            if named_refs._wanted(rel) and not named_refs.tiers.is_bookkeeping(rel):
                out.append((p, rel))
    return out


@pytest.fixture(autouse=True)
def _named_refs_sandbox(tmp_path, monkeypatch):
    monkeypatch.setenv("HOME", refs_home(tmp_path))
    monkeypatch.setattr(named_refs, "committed_sources", _walk_or_git)
    # the ship gate runs in a CPU lane, where a thin refuses because it cannot see who holds the run dir open
    # (``utils/cpu_lane_test.py`` holds that refusal): these tests are judged as from outside one
    monkeypatch.setattr(procfs, "withheld", lambda *a: False)
