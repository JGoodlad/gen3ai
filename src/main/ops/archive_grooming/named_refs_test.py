"""Named-checkpoint protection (``named_refs``) and the per-run snapshot drop (``per_run``), on SYNTHETIC trees.

Nothing here reads the real archive or the real home: ``conftest.py`` points ``$HOME`` at an empty tmp home.

    python -m pytest src/main/ops/archive_grooming/named_refs_test.py -q
"""

from __future__ import annotations

import json
import os
import subprocess

import pytest

from main.ops.archive_grooming import dryrun as ag
from main.ops.archive_grooming import named_refs, per_run, tiers
from main.ops.archive_grooming.conftest import _REAL_COMMITTED, refs_home
from main.ops.archive_grooming.thin_run_test import RUN, make_fork, make_x35, tree, zips
from main.ops.archive_grooming.tiered_test import _stamp_old, census
from main.ops.archive_grooming.dryrun_test import make_run

# make_fork's checkpoints: step (380 + k)M + (7k mod 200), k = 1..30; the F22 nodes are 390M / 400M / 410M
STEP = {k: (380 + k) * 1_000_000 + (k * 7) % 200 for k in range(1, 31)}


def ck(k: int) -> str:
    return f"checkpoint_{STEP[k]}_steps.zip"


def _w(path: str, text: str) -> None:
    os.makedirs(os.path.dirname(path), exist_ok=True)
    with open(path, "w") as fh:
        fh.write(text)


def _cli(tmp_path, *extra):
    x35 = make_x35(str(tmp_path / "x35root"))
    return ag.main(["--thin-run", RUN, "--models-dir", str(tmp_path / "models"),
                    "--repo-root", str(tmp_path / "repo"), "--x35-dir", x35,
                    "--log-dir", str(tmp_path / "log"), *extra])


def _world(tmp_path):
    """models/<RUN> (a finished 30M fork), an empty repo and the conftest's empty home."""
    run = make_fork(str(tmp_path / "models"))
    os.makedirs(tmp_path / "repo", exist_ok=True)
    return run, refs_home(tmp_path)


# ------------------------------------------------------------------ a named checkpoint survives ----


def test_every_kind_of_reference_protects_its_checkpoint_through_apply(tmp_path, capsys):
    """Each source protects one non-node checkpoint; on revert (no protection) all five are deleted."""
    run, home = _world(tmp_path)
    _w(os.path.join(home, ".cache/gen3ai/handoffs/queue.md"),
       f"read models/{RUN}/checkpoints/{ck(3)} next\n")                        # 1. a handoff names the path
    _w(os.path.join(home, ".claude/jobs/x35/read.sh"),
       f"for s in rb_x35_test_s350{{1..3}}; do run $s {ck(5).removesuffix('.zip')}; done\n")  # 2. family + token
    _w(os.path.join(home, "gen3ai_archive/x72_window_chain.sh"),
       f"python -m main.anchors --model /m/{RUN}/checkpoints/{ck(7)}\n")       # 3. a chain script
    _w(str(tmp_path / "repo/designs/research_state/measurements/r/PREREG.md"),
       f"the 387M look: `{RUN}/checkpoints/{ck(8)}`\n")                         # 4. a committed registration
    _w(str(tmp_path / "models/rb_child_s1/metadata.json"),                    # 5. another run's sidecar
       json.dumps({"original_command": f"--model models/{RUN}/checkpoints/{ck(12)}"}))
    assert _cli(tmp_path, "--apply") == 0
    left = {f"checkpoint_{s}_steps.zip" for s in zips(run)}
    for k in (3, 5, 7, 8, 12):
        assert ck(k) in left, k
    assert left == {ck(k) for k in (3, 5, 7, 8, 10, 12, 20, 30)}           # the nodes + the five named, nothing else
    log = json.load(open(next((tmp_path / "log").iterdir())))
    assert set(log["plan"]["named_protected"]) == {ck(k) for k in (3, 5, 7, 8, 12)}


def test_a_reads_record_protects_the_files_it_states_by_step_and_sha256(tmp_path):
    """PLAIN-1's looks: ``inputs.json`` states each played file as ``"<run>": [step, sha256]`` and names no path, and the
    word "checkpoint" need not appear. A step without a hash, or of another run, protects nothing."""
    run, _home = _world(tmp_path)
    rows = {"gpu_70M": {RUN: [STEP[4], "a" * 64], RUN + "x": [STEP[6], "b" * 64]}, "curve": {RUN: [STEP[7], 41.5]}}
    text = json.dumps(rows, indent=1)
    assert "checkpoint" not in text
    _w(str(tmp_path / "repo/designs/research_state/measurements/r/record/inputs.json"), text)
    p = ag.build_thin_plan(run, str(tmp_path / "models"), str(tmp_path / "repo"), set())
    assert ck(4) in p["named_protected"] and ck(4) not in p["delete"]
    assert {ck(6), ck(7)} <= set(p["delete"])


def test_a_family_token_outside_the_window_of_a_large_file_protects_nothing(tmp_path):
    run, home = _world(tmp_path)
    filler = "x" * 200 + "\n"
    # "near" sits exactly WINDOW_LINES lines below the mention, "far" one line further than that from it
    body = (filler * 600 + "rb_x35_test_s3501 results\n" + filler * (named_refs.WINDOW_LINES - 1)
            + f"near {ck(4)}\n" + f"far {ck(6)}\n" + filler * 600)
    assert len(body) > named_refs.SMALL_FILE_CHARS
    _w(os.path.join(home, ".cache/gen3ai/handoffs/big.log"), body)
    p = ag.build_thin_plan(run, str(tmp_path / "models"), str(tmp_path / "repo"), set())
    assert ck(4) in p["named_protected"] and ck(4) not in p["delete"]
    assert ck(6) not in p["named_protected"] and ck(6) in p["delete"]


def test_a_large_markdown_file_ties_a_token_to_the_family_of_its_section(tmp_path):
    """The x60t registration's case (2026-11-28): a resume table names the checkpoint a screen below the run name."""
    run, home = _world(tmp_path)
    filler = "x" * 200 + "\n"
    body = ("# 22. Look 1\n" + f"`models/{RUN}` was relaunched\n" + filler * 30 + f"| resumed | from `{ck(4)}` |\n"
            + "# 23. Look 2\n" + filler * 30 + f"| resumed | from `{ck(6)}` |\n" + filler * 600)
    assert len(body) > named_refs.SMALL_FILE_CHARS
    _w(os.path.join(home, ".cache/gen3ai/handoffs/PREREG.md"), body)
    _w(os.path.join(home, ".cache/gen3ai/handoffs/PREREG.txt"), body)          # not Markdown: the window only
    p = ag.build_thin_plan(run, str(tmp_path / "models"), str(tmp_path / "repo"), set())
    assert "PREREG.md:33 (family rb_x35_test_s in the same # section)" in p["named_protected"][ck(4)]
    assert "PREREG.txt" not in p["named_protected"][ck(4)]
    assert ck(6) in p["delete"]


def test_a_trainers_report_about_its_own_pool_is_not_a_reference(tmp_path):
    """2026-11-28: launcher logs under ~/.claude/jobs report every snapshot promotion with its hardlinked checkpoint;
    read as references they would have kept nearly every checkpoint of every run that has a launcher log there."""
    run, home = _world(tmp_path)
    _w(os.path.join(home, ".claude/jobs/x35", f"{RUN}.launcher.log"),
       f"launch {RUN}\n"
       f"[20:45:29] 📦 [SELFPLAY] Snapshot promoted at step 383,000,021 → snapshot_000383000021.zip (pool size: 4) "
       f"[hard link to checkpoints/{ck(3)}; sha256 verified]\n"
       f"[09:28:59] disk space  : ✓ 52.02 GiB free (checkpoint archive run {RUN} {ck(4)})\n"
       f"[10:00:00] resumed from models/{RUN}/checkpoints/{ck(5)}\n")
    p = ag.build_thin_plan(run, str(tmp_path / "models"), str(tmp_path / "repo"), set())
    assert ck(3) in p["delete"] and ck(4) in p["delete"]
    assert ck(5) in p["named_protected"] and ":4 (names" in p["named_protected"][ck(5)]


def test_a_longer_run_name_is_not_read_as_this_run(tmp_path):
    """``<RUN>9/…`` is not a NAMED path of RUN; only the family belt (same family, same step) ties it."""
    run, home = _world(tmp_path)
    _w(os.path.join(home, ".cache/gen3ai/handoffs/other.md"), f"models/{RUN}9/checkpoints/{ck(3)}\n")
    scan = named_refs.scan([RUN], repo_root=str(tmp_path / "repo"), models_dir=str(tmp_path / "models"))
    refs = scan["ckpt_steps"][RUN][str(STEP[3])][1]
    assert refs and all("(family rb_x35_test_s in the same small file)" in r for r in refs)


def test_a_fork_childs_lineage_protects_the_file_it_resolved_to(tmp_path):
    run, _home = _world(tmp_path)
    _w(str(tmp_path / "models/rb_child_s2/metadata.json"), json.dumps(
        {"lineage": {"fork_parent": {"run_name": RUN, "resolved_file": ck(9)}}}))
    p = ag.build_thin_plan(run, str(tmp_path / "models"), str(tmp_path / "repo"), set())
    assert ck(9) in p["keep"] and "model graph" in p["named_protected"][ck(9)]


# --------------------------------------------------------------------------- fail closed ----


@pytest.mark.skipif(os.geteuid() == 0, reason="root reads a mode-000 dir")
def test_an_unreadable_reference_dir_refuses_and_deletes_nothing(tmp_path, capsys):
    run, home = _world(tmp_path)
    locked = os.path.join(home, ".claude/jobs/x35/segB")
    os.makedirs(locked)
    os.chmod(locked, 0)
    before = tree(run)
    try:
        assert _cli(tmp_path, "--apply") == 3
    finally:
        os.chmod(locked, 0o755)
    err = capsys.readouterr().err
    assert "named-checkpoint scan cannot run" in err and "segB" in err
    assert tree(run) == before and not (tmp_path / "log").exists()


@pytest.mark.skipif(os.geteuid() == 0, reason="root reads a mode-000 file")
def test_an_unreadable_reference_file_refuses(tmp_path):
    run, home = _world(tmp_path)
    f = os.path.join(home, ".cache/gen3ai/handoffs/locked.md")
    _w(f, "x")
    os.chmod(f, 0)
    try:
        with pytest.raises(named_refs.ScanFailed, match="locked.md"):
            ag.build_thin_plan(run, str(tmp_path / "models"), str(tmp_path / "repo"), set())
    finally:
        os.chmod(f, 0o644)


def test_a_missing_root_a_non_git_repo_and_the_budget_each_refuse(tmp_path):
    run, home = _world(tmp_path)
    os.rmdir(os.path.join(home, ".cache/gen3ai/handoffs"))
    with pytest.raises(named_refs.ScanFailed, match="handoffs"):
        named_refs.scan([RUN], repo_root=str(tmp_path / "repo"), models_dir=str(tmp_path / "models"))
    with pytest.raises(named_refs.ScanFailed, match="git ls-files"):
        _REAL_COMMITTED(str(tmp_path / "repo"))                  # the production lister, on a non-git dir
    refs_home(tmp_path)
    with pytest.raises(named_refs.ScanFailed, match="budget"):
        named_refs.scan([RUN], repo_root=str(tmp_path / "repo"), models_dir=str(tmp_path / "models"),
                        timeout_s=-1)


def test_the_real_lister_reads_a_git_repos_committed_files(tmp_path):
    repo = tmp_path / "gitrepo"
    _w(str(repo / "designs/a.md"), "x")
    _w(str(repo / "src/main/ops/archive_grooming/fixture_test.py"), "x")   # the tool's own tests: bookkeeping
    subprocess.run(["git", "init", "-q", str(repo)], check=True)
    subprocess.run(["git", "-C", str(repo), "add", "-A"], check=True)
    assert [lab for _p, lab in _REAL_COMMITTED(str(repo))] == ["designs/a.md"]


def test_apply_refuses_a_plan_built_without_the_scan_or_deleting_a_named_file(tmp_path):
    run, _home = _world(tmp_path)
    p = ag.plan_thin_run(run, set())                             # no named= : the scan never ran
    before = tree(run)
    with pytest.raises(ag.UnsafeDeletion, match="without the named-checkpoint scan"):
        ag.apply_thin_run(p, str(tmp_path / "log"))
    p = ag.plan_thin_run(run, set(), named={ck(3): "NAMED by x"})
    p["delete"].append(ck(3))                                    # a forged plan
    with pytest.raises(ag.UnsafeDeletion, match="NAMED"):
        ag.apply_thin_run(p, str(tmp_path / "log"))
    assert tree(run) == before


# ------------------------------------------------------------------------ the dry run lists ----


def test_the_dry_run_lists_every_protection_with_the_reference_that_made_it(tmp_path, capsys):
    run, home = _world(tmp_path)
    note = os.path.join(home, ".cache/gen3ai/handoffs/a3_window.md")
    _w(note, f"line one\nopponent models/{RUN}/checkpoints/{ck(3)}\n")
    _w(os.path.join(home, ".claude/jobs/x/readme.md"), f"see {RUN}/checkpoints/ for all of them\n")
    before = tree(run)
    assert _cli(tmp_path) == 0
    out = capsys.readouterr().out
    assert f"    PROTECTED {ck(3)}  <- {note}:2 (names {RUN}/checkpoints/{ck(3)})" in out
    assert "NAMED (protected)       1" in out
    assert "note: checkpoints/ named as a directory or glob" in out
    assert f"    {ck(3)}   {named_refs.NAMED_BY_PREFIX}{note}:2" in out          # the keep line names it too
    assert "read: " + os.path.join(home, ".claude/jobs") in out
    assert tree(run) == before and "NOTHING WAS DELETED" in out


# --------------------------------------------------------------- the per-run snapshot drop ----


def _pool(run: str, link_to: "dict[str, str]") -> None:
    """snapshots/ with metadata, and one snapshot per entry HARDLINKED to the named checkpoint zip."""
    d = os.path.join(run, "snapshots")
    os.makedirs(d, exist_ok=True)
    for meta in tiers.SNAPSHOT_META:
        _w(os.path.join(d, meta), "{}")
    for snap, ckpt in link_to.items():
        os.link(os.path.join(run, "checkpoints", ckpt), os.path.join(d, snap))


def _blocks(p: str) -> int:
    return os.stat(p).st_blocks * 512


def test_a_hardlinked_snapshot_is_counted_once_and_only_when_every_link_goes(tmp_path, capsys):
    run, _home = _world(tmp_path)
    for k in (3, 10):                                            # give the two inodes real, distinct allocations
        with open(os.path.join(run, "checkpoints", ck(k)), "wb") as fh:
            fh.write(os.urandom(64 * 1024 * k))
    _pool(run, {f"snapshot_{STEP[3]:012d}.zip": ck(3),          # its zip is DELETED by F22: the inode frees
                f"snapshot_{STEP[10]:012d}.zip": ck(10)})       # its zip is the 390M node, KEPT: frees nothing
    z3, z10 = (os.path.join(run, "checkpoints", ck(k)) for k in (3, 10))
    b3, b10 = _blocks(z3), _blocks(z10)
    pool_only = sum(_blocks(os.path.join(run, "snapshots", f)) for f in ("snapshot_1.zip", *tiers.SNAPSHOT_META))
    p = ag.build_thin_plan(run, str(tmp_path / "models"), str(tmp_path / "repo"), set(), drop_snapshots=True)
    assert p["snapshots"]["action"] == "delete"
    zips_freed = sum(_blocks(os.path.join(run, "checkpoints", n)) for n in p["delete"])
    # the zips alone: ck(3) still has its snapshot link, so it frees NOTHING; the rest free their blocks
    assert p["alloc_zips"]["freed"] == zips_freed - b3
    # zips + pool: ck(3)'s inode once (both links go), ck(10)'s never (the kept zip holds it)
    assert p["alloc"]["freed"] == zips_freed + pool_only
    assert p["alloc"]["n_inodes_still_linked"] == 1 and p["alloc"]["bytes_still_linked"] == b10
    res = ag.apply_thin_run(p, str(tmp_path / "log"))
    assert res["bytes_freed"] == p["alloc"]["freed"]
    assert not os.path.exists(os.path.join(run, "snapshots")) and os.stat(z10).st_nlink == 1
    assert res["sha_mismatch"] == [] and res["leftovers"] == []


def test_the_pool_keep_rule_is_the_tiered_one_plus_named_pools(tmp_path):
    run, home = _world(tmp_path)
    models, repo = str(tmp_path / "models"), str(tmp_path / "repo")

    def verdict():
        return ag.build_thin_plan(run, models, repo, set(), drop_snapshots=True)["snapshots"]

    assert verdict()["action"] == "delete" and verdict()["reason"].startswith("FREED")
    _w(os.path.join(home, ".claude/jobs/x/play.sh"), f"--stable-opponents models/{RUN}\n")   # a script names it
    assert verdict()["action"] == "keep"
    os.remove(os.path.join(home, ".claude/jobs/x/play.sh"))
    _w(os.path.join(home, ".cache/gen3ai/handoffs/q.md"), f"pool {RUN}/snapshots/snapshot_1.zip\n")  # named pool
    v = verdict()
    assert v["action"] == "keep" and named_refs.NAMED_REASON in v["reason"]
    os.remove(os.path.join(home, ".cache/gen3ai/handoffs/q.md"))
    _w(str(tmp_path / "models/rb_kid_s1/metadata.json"),                               # a run forks it
       json.dumps({"lineage": {"fork_parent": {"run_name": RUN, "resolved_file": ck(30)}}}))
    assert verdict()["action"] == "keep" and "fork parent" in verdict()["reason"]


def test_without_drop_snapshots_the_pool_is_untouched(tmp_path, capsys):
    run, _home = _world(tmp_path)
    assert _cli(tmp_path, "--apply") == 0
    assert os.path.exists(os.path.join(run, "snapshots", "snapshot_1.zip"))
    assert "snapshots/              untouched" in capsys.readouterr().out
    assert _cli(tmp_path, "--apply", "--drop-snapshots") == 0
    assert not os.path.exists(os.path.join(run, "snapshots"))


# ------------------------------------------------------------------ the census policies ----


@pytest.mark.parametrize("policy", ["standing", "tiered"])
def test_a_named_checkpoint_survives_the_census_policies(tmp_path, policy):
    models = tmp_path / "models"
    models.mkdir()
    for run in ("ai_v9_70_closed_0820", "ai_v7_70_closed_0703"):
        make_run(str(models), run, latest_step=25000)
    _w(str(models / "ai_v7_70_closed_0703/final_model.zip"), "f")      # tier 4 resolves its final model
    (tmp_path / "repo").mkdir()
    _stamp_old(str(models))
    home = refs_home(tmp_path)
    _w(os.path.join(home, ".cache/gen3ai/handoffs/h.md"),
       "ai_v9_70_closed_0820/checkpoints/checkpoint_5000_steps.zip\n"
       "ai_v7_70_closed_0703/checkpoints/checkpoint_6000_steps.zip and ai_v7_70_closed_0703/snapshots/\n")
    build = ag.build_census if policy == "standing" else census
    c = build(str(models), str(tmp_path / "repo"), recent_days=0)
    for run, rel in (("ai_v9_70_closed_0820", "checkpoints/checkpoint_5000_steps.zip"),
                     ("ai_v7_70_closed_0703", "checkpoints/checkpoint_6000_steps.zip")):
        plan = c["runs"][run]["plan"]
        assert plan["delete"], run
        assert rel not in plan["delete"] and rel in plan["named_protected"]
    if policy == "tiered":
        assert c["runs"]["ai_v7_70_closed_0703"]["tier"] == 4
        assert "snapshots" not in c["runs"]["ai_v7_70_closed_0703"]["plan"]["delete"]
    ag.apply_plan(c)
    assert os.path.exists(models / "ai_v9_70_closed_0820/checkpoints/checkpoint_5000_steps.zip")
    assert os.path.exists(models / "ai_v7_70_closed_0703/checkpoints/checkpoint_6000_steps.zip")
    assert os.path.exists(models / "ai_v7_70_closed_0703/snapshots/snapshot_1.zip")


def test_apply_plan_refuses_a_census_without_the_scan_or_a_forged_named_deletion(tmp_path):
    models = tmp_path / "models"
    models.mkdir()
    make_run(str(models), "ai_v9_70_closed_0820", latest_step=25000)
    (tmp_path / "repo").mkdir()
    _stamp_old(str(models))
    _w(os.path.join(refs_home(tmp_path), ".cache/gen3ai/handoffs/h.md"),
       "ai_v9_70_closed_0820/checkpoints/checkpoint_5000_steps.zip\n")
    c = census(str(models), str(tmp_path / "repo"))
    plan = c["runs"]["ai_v9_70_closed_0820"]["plan"]
    plan["delete"].append("checkpoints/checkpoint_5000_steps.zip")
    with pytest.raises(ag.UnsafeDeletion, match="NAMED"):
        ag.apply_plan(c)
    c["named_scan"]["ok"] = False
    with pytest.raises(ag.UnsafeDeletion, match="without the named-checkpoint scan"):
        ag.apply_plan(c)
    assert os.path.exists(models / "ai_v9_70_closed_0820/checkpoints/checkpoint_5000_steps.zip")


def test_the_census_cli_refuses_when_the_scan_cannot_run(tmp_path, capsys):
    models = tmp_path / "models"
    models.mkdir()
    make_run(str(models), "ai_v9_70_closed_0820", latest_step=25000)
    (tmp_path / "repo").mkdir()
    os.rmdir(os.path.join(refs_home(tmp_path), ".claude/jobs"))
    rc = ag.main(["--policy", "tiered", "--models-dir", str(models), "--repo-root", str(tmp_path / "repo"),
                  "--recent-days", "0", "--no-write", "--apply"])
    assert rc == 3 and "failing closed" in capsys.readouterr().err
    assert os.path.exists(models / "ai_v9_70_closed_0820/checkpoints/checkpoint_2000_steps.zip")


def test_allocated_freed_counts_an_inode_once(tmp_path):
    a = tmp_path / "a"
    a.write_bytes(os.urandom(50_000))
    os.link(a, tmp_path / "b")
    one = per_run.allocated_freed([str(a)])
    both = per_run.allocated_freed([str(a), str(tmp_path / "b")])
    assert one["freed"] == 0 and one["bytes_still_linked"] == _blocks(str(a))
    assert both["freed"] == _blocks(str(a)) and both["apparent"] == 100_000
