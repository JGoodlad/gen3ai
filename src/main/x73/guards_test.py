"""X73's VOID-guard reader (``main.x73.guards``): the restated strings against the frozen registration, a clean swap
fork and a clean unchanged fork, and every guard of §9's list going VOID on its own. The K9(b) judge is the X35
kit's real reader on real TensorBoard event files: the parent's inherited rows (far over the ceilings) are never
judged. Synthetic run dirs only."""
from __future__ import annotations

import json
import shutil
from pathlib import Path

import pytest

from main.x73 import forks as F
from main.x73 import guards as G
from main.x73.forks_test import (ENT_TAG, K9B_TAGS, launch_records, make_fork, own_rows, parents_of, prereg,  # noqa: F401
                                 world, write_tb)
from utils.hashing import sha256_file

OWN = "events.out.tfevents.1800000000.host.1.0"


def judged(world, seed, tmp_path, *, rc=0, last=None, extra=(), mutate=None, **fork_kw):  # noqa: F811
    """Build the fork of ``seed`` and its launch records, apply ``mutate(run dir, launcher log, dry run)``, judge."""
    models, markers = world
    par = parents_of(world)[F.parent_index(seed) - 1]
    shutil.rmtree(models / F.run_name(seed), ignore_errors=True)        # a fresh run dir: no earlier fault stays
    d = make_fork(models, seed, par, **fork_kw)
    log, dry = launch_records(tmp_path / "job", seed, par, last=last, extra=extra)
    if mutate is not None:
        mutate(d, log, dry)
    return G.judge(seed, log, rc, dry, models_dir=models, marker_dir=markers)


def void_of(rec):
    return {g["guard"]: g["problems"] for g in rec["guards"] if g["status"] == G.VOID}


# ---------------------------------------------------------------------------------------- the registered strings
def test_the_restated_strings_and_bars_are_the_registrations():
    text = prereg()
    assert f'{{"expect": "{G.BANNER_EXPECT}",' in text
    assert '"void": ["ent_coef | 0.05 ", "ent_coef | 0.0125 ", "ent_coef | 0.1 ", "[ModelVersion] FATAL"]' in text
    assert sorted(" ".join(v.split()) + (" " if v.endswith(" ") else "") for v in G.BANNER_VOID) == sorted(
        ["ent_coef | 0.05 ", "ent_coef | 0.0125 ", "ent_coef | 0.1 ", "[ModelVersion] FATAL"])
    assert "Each unchanged fork must show NO `[MAGNET]` line and `ent_coef` 0.0125" in text
    assert "the newest checkpoint within 98,304 steps of it" in text and G.ONE_ROLLOUT == 98_304
    assert "`magnet/refreshes` (`python -m main.ops.tb_read <run> --tag magnet/refreshes`) at least nine" in text
    assert (G.REFRESH_TAG, G.MIN_REFRESHES) == ("magnet/refreshes", 9)
    assert "`python -m main.dose` reading other than 10 epochs and an effective batch of 65,536" in text
    assert (G.N_EPOCHS, G.EFFECTIVE_BATCH) == (10, 65_536)
    assert "K9(b) not PASS over the fork's own rows (ceilings 1e-3 max, 1e-4 p99" in text
    from main.x35 import batch as B
    from main.x35.kit import POOL_SEED_SCHEMA

    assert B.K9B_CEILINGS == {"judged_max": 1e-3, "p99": 1e-4} and tuple(B.K9B_TAGS.values()) == K9B_TAGS
    assert G.POOL_SEED_SCHEMA == POOL_SEED_SCHEMA
    assert G.GUARDS == ("finished", "k9b", "pin", "parent", "pool_seed", "lever", "record", "dose")


# ------------------------------------------------------------------------------------------------ the clean forks
@pytest.mark.parametrize("seed", [7351, 7361, 7353, 7362])
def test_a_clean_fork_passes_every_guard_and_its_final_is_recorded(world, tmp_path, seed):  # noqa: F811
    rec = judged(world, seed, tmp_path)
    assert void_of(rec) == {} and rec["void"] is False and rec["void_guards"] == []
    assert [g["guard"] for g in rec["guards"]] == list(G.GUARDS)
    run = world[0] / F.run_name(seed)
    assert rec["final_sha256"] == sha256_file(run / "final_model.zip")
    assert (rec["schema"], rec["run"], rec["seed"], rec["pin"], rec["target"]) == (
        G.SCHEMA, F.run_name(seed), seed, F.PIN, 320_000_000)
    by = {g["guard"]: g for g in rec["guards"]}
    # K9(b): the fork's OWN rows only (201 a tag), although the inherited rows sit at 5.0, far over both ceilings
    k = by["k9b"]["k9b"]
    assert k["verdict"] == "PASS" and k["fork_step"] == rec["parent"]["step"]
    assert k["rows_after_fork"] == {"judged_max": 201, "p99": 201}
    assert k["max_after_fork"]["judged_max"] == pytest.approx(1e-4, rel=1e-6)
    assert by["k9b"]["judge"].startswith("main.x35.batch.k9b_read")
    assert (by["dose"]["n_epochs"], by["dose"]["effective_batch"]) == (10, 65_536)
    assert by["finished"]["last_step"] == 320_024_000 and by["finished"]["newest_checkpoint"] == 320_000_148
    assert by["pool_seed"]["startup_filter"] == [rec["parent"]["step"]]
    if F.arm_of(seed) == F.SWAP:
        assert by["lever"]["magnet_refreshes"] == 9.0 and by["lever"]["ent_coef_rows"] == ["0"]
    else:
        assert by["lever"]["magnet_lines"] == 0 and by["lever"]["ent_coef_rows"] == ["0.0125"]
    assert rec["reported"]["argv_differs"] is None


# ------------------------------------------------------------------------------------------- each guard, VOID alone
def _rm(name):
    return lambda d, log, dry: (d / name).unlink()


def _tb(rows_of):
    def go(d, log, dry):
        par = F.load_parent(F.parent_index(int(d.name[-4:])), models_dir=d.parent,
                            marker_dir=d.parent.parent / "markers")
        write_tb(d, OWN, rows_of(par))
    return go


def _spike(par):
    rows = own_rows(par, F.SWAP)
    step, wall, tags = rows[40]
    rows[40] = (step, wall, dict(tags, **{K9B_TAGS[0]: 2e-3}))
    return rows


def _few_refreshes(par):
    return [(s, w, dict(t, **{"magnet/refreshes": min(t["magnet/refreshes"], 8.0)})) for s, w, t in
            own_rows(par, F.SWAP)]


def _restart_at(par, i0, cap=None):
    """The swap fork's own rows with ONE process restart at row ``i0``: the per-process counter drops to 0 there
    (the 2026-12-05 shape), so the real total is unchanged (``cap`` clips the second process's count)."""
    rows = own_rows(par, F.SWAP)
    base = rows[i0][2]["magnet/refreshes"]
    assert rows[i0 - 1][2]["magnet/refreshes"] == base > 0        # the restart lands between two refreshes
    return [(s, w, dict(t, **{"magnet/refreshes": (v if i < i0 else min(v - base, cap if cap is not None else v))}))
            for i, (s, w, t) in enumerate(rows) for v in [t["magnet/refreshes"]]]


def _restarted_ok(par):
    return _restart_at(par, 65)


def _restarted_short(par):
    return _restart_at(par, 65, cap=5)               # 3 + 5 = 8 real refreshes


def _foreign_segment(par):
    rows = own_rows(par, F.SWAP)
    return [(s, w, dict(t, **{"magnet/refreshes": 3.0 if i == 0 else t["magnet/refreshes"]}))
            for i, (s, w, t) in enumerate(rows)]


def _no_refresh_tag(par):
    return [(s, w, {k: v for k, v in t.items() if k != "magnet/refreshes"}) for s, w, t in own_rows(par, F.SWAP)]


def _edit_json(rel, **kv):
    def go(d, log, dry):
        doc = json.loads((d / rel).read_text())
        doc.update(kv)
        (d / rel).write_text(json.dumps(doc))
    return go


def _append(which, text):
    def go(d, log, dry):
        p = {"log": log, "dry": dry, "child": d / "launcher_child.full.log",
             "rot": d / "launcher_child.full.log.1"}[which]
        p.write_text((p.read_text() if p.is_file() else "") + text + "\n")
    return go


def _replace(which, old, new):
    def go(d, log, dry):
        p = {"log": log, "dry": dry, "child": d / "launcher_child.full.log"}[which]
        assert old in p.read_text()
        p.write_text(p.read_text().replace(old, new))
    return go


CKPT = "checkpoints/checkpoint_320000148_steps"
OTHER_PIN = "9e97cad5709da21a1f9d4d8846096c87eb17b1d0"


@pytest.mark.parametrize("seed, kw, guard, why", [
    # not finished
    (7351, {"rc": 1}, "finished", "the launcher exited 1"),
    (7351, {"rc": -15}, "finished", "the launcher exited -15"),
    (7351, {"last": 319_999_999}, "finished", "Last step 319,999,999 is short of the target 320,000,000"),
    (7351, {"mutate": _replace("log", "  Last step  :", "  Lost step  :")}, "finished", "Last step None"),
    (7351, {"mutate": _rm(CKPT + ".zip")}, "finished", "the newest checkpoint 319000150 is not within 98,304"),
    (7351, {"last": 320_000_147}, "finished", "the newest checkpoint 320000148 is not within"),
    # K9(b)
    (7351, {"mutate": _tb(_spike)}, "k9b", "K9(b) is VOID, not PASS: judged_max"),
    (7351, {"mutate": _rm("tb/" + OWN)}, "k9b", "K9(b) is INCONCLUSIVE, not PASS"),
    (7361, {"mutate": _rm("launcher_child.full.log")}, "k9b", "no launcher_child.full.log"),
    (7361, {"mutate": _append("rot", "FATAL: a NON-FINITE |d log pi| at update 7")}, "k9b",
     "the child log carries 'FATAL: a NON-FINITE |d log pi|' (launcher_child.full.log.1)"),
    # the pin
    (7351, {"extra": [f"[16:00:00] 📌 --pin-commit {OTHER_PIN} → {OTHER_PIN}"]}, "pin",
     "the launcher log names pin(s) ['15136b61', '9e97cad5']"),
    (7351, {"mutate": _replace("log", "--pin-commit", "--pin-kommit")}, "pin", "the launcher log names pin(s) none"),
    (7361, {"pins": [F.PIN, F.PIN]}, "pin", "not ONE entry"),
    # the parent
    (7352, {"mutate": _replace("dry", "rb_b1c_s5102", "rb_b1c_s5101")}, "parent", "the dry run's role line(s)"),
    (7352, {"mutate": _replace("dry", "FORK of", "RESTART of")}, "parent", "the dry run's role line(s)"),
    (7352, {"mutate": _edit_json(CKPT + ".json", git_hash=OTHER_PIN)}, "parent", "1 of 2 sidecar(s) off the run's pin"),
    (7352, {"parent_sha": "0" * 64}, "record", "the wrong parent"),
    # the pool seed
    (7361, {"mutate": _rm("snapshots/pool_seed.json")}, "pool_seed", "unreadable"),
    (7361, {"mutate": _edit_json("snapshots/pool_seed.json", schema=1)}, "pool_seed", "schema 1 != 2"),
    (7361, {"mutate": _edit_json("snapshots/pool_seed.json", parent_run_name="rb_b1c_s5102")}, "pool_seed",
     "seeded from 'rb_b1c_s5102', not rb_b1c_s5101"),
    (7361, {"mutate": _edit_json("snapshots/pool_seed.json", fork_step=None)}, "pool_seed", "fork_step is NULL"),
    (7361, {"mutate": _edit_json("snapshots/pool_seed.json", fork_step=300_000_000)}, "pool_seed",
     "fork_step 300000000 != the parent final's step 300029001"),
    (7361, {"mutate": _edit_json("snapshots/pool_seed.json", snapshots=["snapshot_000301000000.zip"])}, "pool_seed",
     "seeded snapshot(s) later than fork_step"),
    (7361, {"mutate": _replace("log", "[step filter <= ", "[step filtre <= ")}, "pool_seed", "no startup"),
    (7361, {"mutate": _replace("log", "[step filter <= 300029001", "[step filter <= 300000000")}, "pool_seed",
     "the startup line's step filter [300000000] != the record's fork_step 300029001"),
    (7361, {"extra": ["[pool] step filter OFF"]}, "pool_seed", "the step filter is OFF"),
    # the lever, swap
    (7351, {"mutate": _replace("log", "beside the entropy bonus (ent_coef 0;", "beside the entropy bonus (ent_coef 0.0125;")},
     "lever", "no §4.3 banner line"),
    (7351, {"mutate": _append("child", "|    ent_coef   | 0.0125   |")}, "lever", "a VOID string of §4.3: 'ent_coef   | 0.0125 '"),
    (7351, {"mutate": _append("child", "|    ent_coef   | 0.05     |")}, "lever", "a VOID string of §4.3: 'ent_coef   | 0.05 '"),
    (7351, {"extra": ["[ModelVersion] FATAL: config 170 vs 161"]}, "lever", "'[ModelVersion] FATAL'"),
    (7351, {"mutate": _tb(_few_refreshes)}, "lever", "magnet/refreshes totalled 8"),
    (7351, {"mutate": _tb(_restarted_short)}, "lever", "magnet/refreshes totalled 8"),
    (7351, {"mutate": _tb(_foreign_segment)}, "lever", "segment starts at 3.0"),
    (7351, {"mutate": _tb(_no_refresh_tag)}, "lever", "magnet/refreshes totalled None over 0 own point(s)"),
    (7351, {"ent_coef": 0.0125}, "record", "metadata.json ent_coef is 0.0125"),
    (7351, {"mutate": _rm("final_model.magnet.pt")}, "record", "final_model.magnet.pt"),
    # the lever, unchanged
    (7361, {"extra": ["[15:55:02] 🧲 [MAGNET] --magnet-kl-coef 0.05: loss += ..."]}, "lever",
     "a [MAGNET] line on an unchanged fork"),
    (7361, {"mutate": _replace("child", "| 0.0125   |", "| 0.05     |")}, "lever", "read ['0.05'], not 0.0125 only"),
    (7361, {"mutate": _append("child", "|    ent_coef   | 0        |")}, "lever", "read ['0', '0.0125']"),
    (7361, {"kl": 0.05}, "record", "on an unchanged fork"),
    # the dose, and the pair's target
    (7351, {"mutate": _edit_json(CKPT + ".json", n_epochs=8)}, "dose", "main.dose reads 8 epochs"),
    (7361, {"mutate": _edit_json(CKPT + ".json", grad_accum_steps=16)}, "dose", "effective batch 32768"),
    (7362, {"steps": 320_000_170}, "record", "not the pair's target 320000000"),
])
def test_each_guard_goes_void_on_its_own(world, tmp_path, seed, kw, guard, why):  # noqa: F811
    rec = judged(world, seed, tmp_path, **kw)
    bad = void_of(rec)
    assert rec["void"] is True and guard in bad and any(why in p for p in bad[guard]), bad
    assert rec["void_guards"] == sorted(bad, key=G.GUARDS.index)
    assert void_of(judged(world, seed, tmp_path)) == {}            # the same fork without the fault is clean


def test_a_restarted_swap_fork_counts_refreshes_across_processes(world, tmp_path):  # noqa: F811
    """Each process held fewer than nine, the real total is the full run's: the maximum alone would VOID it."""
    rows = own_rows(parents_of(world)[F.parent_index(7351) - 1], F.SWAP)
    assert max(r[2]["magnet/refreshes"] for r in rows) >= G.MIN_REFRESHES
    rec = judged(world, 7351, tmp_path, mutate=_tb(_restarted_ok))
    assert void_of(rec) == {}
    seg_max = [max(r[2]["magnet/refreshes"] for r in _restarted_ok(parents_of(world)[F.parent_index(7351) - 1])[a:b])
               for a, b in ((0, 65), (65, len(rows)))]
    assert max(seg_max) < G.MIN_REFRESHES <= sum(seg_max)          # so max() would have failed this fork


def test_a_missing_final_voids_and_records_no_sha(world, tmp_path):  # noqa: F811
    rec = judged(world, 7361, tmp_path, mutate=_rm("final_model.zip"))
    assert rec["final_sha256"] is None and {"finished", "record"} <= set(void_of(rec))
    models, markers = world
    par = parents_of(world)[2]
    log, dry = launch_records(tmp_path / "job", 7353, par)
    rec = G.judge(7353, log, 0, dry, models_dir=models, marker_dir=markers)      # no run dir at all
    assert rec["void_guards"] == list(G.GUARDS) and rec["final_sha256"] is None


# -------------------------------------------------------------------------------------------------------- the CLI
def test_the_cli_writes_the_record_the_cross_reads_and_exits_by_the_verdict(world, tmp_path, capsys):  # noqa: F811
    models, markers = world
    par = parents_of(world)[0]
    make_fork(models, 7351, par)
    log, dry = launch_records(tmp_path / "job", 7351, par)
    out = G.record_path(tmp_path / "guards", "rb_x73_swap_s7351")
    assert out.name == "rb_x73_swap_s7351.guards.json"
    args = ["fork", "--seed", "7351", "--launcher-log", str(log), "--dry-run", str(dry), "--models-dir", str(models),
            "--marker-dir", str(markers), "--out", str(out)]
    assert G.main([*args, "--rc", "0"]) == G.EXIT_OK
    rec = json.loads(out.read_text())
    assert rec == json.loads(capsys.readouterr().out) and rec["void"] is False
    assert rec["inputs"]["launcher_rc"] == 0 and rec["final_sha256"] == sha256_file(Path(rec["inputs"]["run_dir"]) /
                                                                                   "final_model.zip")
    assert G.main([*args, "--rc", "137"]) == G.EXIT_VOID and json.loads(out.read_text())["void"] is True
    capsys.readouterr()
    # a missing chain record is a usage error, never a pass; an unknown seed too
    assert G.main(["fork", "--seed", "7351", "--launcher-log", str(tmp_path / "none.log"), "--rc", "0", "--dry-run",
                   str(dry)]) == G.EXIT_USAGE
    assert G.main(["fork", "--seed", "7341", "--launcher-log", str(log), "--rc", "0", "--dry-run", str(dry)]) == 2
    # a parent that no longer verifies: a HOLD, no guard read
    (models / par.run / "final_model.zip").write_bytes(b"moved")
    assert G.main([*args, "--rc", "0"]) == G.EXIT_VOID and "the parent does not verify" in capsys.readouterr().err
