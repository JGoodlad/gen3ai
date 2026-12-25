"""The index's KEEPER connections are bounded (`incremental._KEEPERS`, 2026-12-25).

A keeper holds one database, its WAL and its shared-memory file open so that closing a working connection does not
checkpoint. The table grew by one keeper per database path for the life of the process: a pytest worker that
touched 86 temporary ledgers in one test file was left holding 344 descriptors on deleted files, and descriptors
past 1,024 broke the next ``select`` in that worker (a ship gate, 2026-12-24). Each test fails when its half of
the bound is removed: the deleted-database sweep, the cap, the use order, and that an evicted database still works.
"""
from __future__ import annotations

import os
import shutil
from pathlib import Path
from typing import Iterator, List

import pytest

from agents.training.eval_ledger import incremental as INC


def _mine() -> List[str]:
    return [path for (pid, path) in INC._KEEPERS if pid == os.getpid()]


def _open_fds_on(root: Path) -> List[str]:
    """This process's open descriptors whose target lies under ``root`` (a deleted file reads ``... (deleted)``)."""
    out = []
    for name in os.listdir("/proc/self/fd"):
        try:
            target = os.readlink(f"/proc/self/fd/{name}")
        except OSError:
            continue
        if target.startswith(str(root)):
            out.append(target)
    return out


@pytest.fixture(autouse=True)
def _no_keepers_before_or_after() -> Iterator[None]:
    """Every test starts and ends with none of this process's keepers (other tests in the worker leave theirs)."""
    def clear() -> None:
        for path in _mine():
            INC.close_keepers(Path(path))
    clear()
    yield
    clear()


def _use(db: Path) -> None:
    conn = INC.connect(db, create=True)
    conn.execute("CREATE TABLE IF NOT EXISTS t (x INTEGER)")
    conn.execute("INSERT INTO t VALUES (1)")
    conn.close()


def test_a_keeper_of_a_deleted_database_is_closed_when_the_next_keeper_is_added(tmp_path):
    gone, kept = tmp_path / "gone" / "events.sqlite3", tmp_path / "kept" / "events.sqlite3"
    _use(gone)
    assert _mine() == [str(gone)] and _open_fds_on(gone.parent), "vacuous: the keeper holds nothing open"
    shutil.rmtree(gone.parent)
    assert any("(deleted)" in t for t in _open_fds_on(gone.parent)), "vacuous: the deleted file is not held"
    _use(kept)
    assert _mine() == [str(kept)], "the deleted database's keeper outlived its file"
    assert _open_fds_on(gone.parent) == []


def test_at_most_max_keepers_stay_and_the_oldest_are_the_ones_closed(tmp_path):
    n = INC.MAX_KEEPERS + 10
    dbs = [tmp_path / f"ledger_{i:02d}" / "events.sqlite3" for i in range(n)]
    for db in dbs:
        _use(db)
    assert _mine() == [str(db) for db in dbs[-INC.MAX_KEEPERS:]]
    held = _open_fds_on(tmp_path)
    assert held and not any(str(db.parent) in t for db in dbs[:10] for t in held), "an evicted keeper is still open"
    assert len(held) <= 4 * INC.MAX_KEEPERS, len(held)          # database (twice), WAL, shared memory per keeper


def test_using_a_database_again_makes_it_the_most_recent(tmp_path):
    first = tmp_path / "first" / "events.sqlite3"
    _use(first)
    others = [tmp_path / f"o{i:02d}" / "events.sqlite3" for i in range(INC.MAX_KEEPERS)]
    for db in others[:-1]:
        _use(db)
    _use(first)                                                 # touched again: now the newest
    _use(others[-1])                                            # one over the cap: the OLDEST goes, not `first`
    mine = _mine()
    assert str(first) in mine and str(others[0]) not in mine and len(mine) == INC.MAX_KEEPERS


def test_an_evicted_database_still_works_and_gets_a_keeper_again(tmp_path):
    first = tmp_path / "first" / "events.sqlite3"
    _use(first)
    for i in range(INC.MAX_KEEPERS):
        _use(tmp_path / f"o{i:02d}" / "events.sqlite3")
    assert str(first) not in _mine()
    conn = INC.connect(first, create=False)
    try:
        assert conn.execute("SELECT count(*) FROM t").fetchone() == (1,), "the evicted database lost its rows"
    finally:
        conn.close()
    assert _mine()[-1] == str(first) and len(_mine()) == INC.MAX_KEEPERS


def test_another_processs_entries_are_left_alone(tmp_path):
    """A fork inherits the parent's table; a connection is not closed across a fork, so a foreign pid's entry is
    neither counted against the cap nor closed."""
    foreign = (os.getpid() + 1, str(tmp_path / "foreign.sqlite3"))

    class _Conn:
        closed = False

        def close(self) -> None:
            self.closed = True
    conn = _Conn()
    INC._KEEPERS[foreign] = (0, conn)                           # type: ignore[assignment]
    try:
        for i in range(INC.MAX_KEEPERS + 2):
            _use(tmp_path / f"o{i:02d}" / "events.sqlite3")
        assert foreign in INC._KEEPERS and not conn.closed and len(_mine()) == INC.MAX_KEEPERS
    finally:
        INC._KEEPERS.pop(foreign, None)
