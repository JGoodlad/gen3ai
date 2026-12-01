"""X73's parents and forks (``main.x73.forks``): the restated tables against the frozen registration, the parents
read from stand-in Segment B markers, and every way a fork's own record stops being the registered fork. Synthetic
run dirs only; nothing here touches ``models/`` or the real markers. The builders are shared with the floor's, the
guards' and the cross's tests."""
from __future__ import annotations

import json
from pathlib import Path
from typing import Any, Dict, Iterable, List, Optional, Sequence, Tuple

import pytest

from main.x73 import forks as F
from utils.hashing import sha256_file
from utils.paths import repo_path

DIR = repo_path("designs/research_state/measurements/ent_stack_2026-11-28")
STOP = 300_000_000
GAP = 100_000                    # steps between two TensorBoard points
ENT_TAG = "train/entropy_loss"
K9B_TAGS = ("behaviour/max_abs_dlogp_judged", "behaviour/p99_abs_dlogp_current")
BANNER = ("[15:55:02] [MAGNET] --magnet-kl-coef 0.05: loss += 0.05 · KL(π ‖ π_mag) over the legal actions, beside "
          "the entropy bonus (ent_coef 0; the KL's own entropy part adds 0.05 to that weight). The magnet: sidecar")


def prereg() -> str:
    return " ".join((DIR / "PREREG.md").read_text().split())


def write_tb(run: Path, name: str, rows: Iterable[Tuple[int, float, Dict[str, float]]]) -> None:
    """``rows`` = [(step, wall_time, {tag: value})], written as a real writer writes scalars, in the order given."""
    from tensorboard.compat.proto import event_pb2
    from tensorboard.summary.writer.record_writer import RecordWriter

    tb = run / "tb"
    tb.mkdir(parents=True, exist_ok=True)
    with open(tb / name, "wb") as fh:
        w = RecordWriter(fh)
        w.write(event_pb2.Event(wall_time=0.0, file_version="brain.Event:2").SerializeToString())
        for step, wall, tags in rows:
            for tag, value in tags.items():
                ev = event_pb2.Event(wall_time=float(wall), step=int(step))
                ev.summary.value.add(tag=tag, simple_value=float(value))
                w.write(ev.SerializeToString())


def make_parent(models: Path, markers: Path, p: int, *, stop: int = STOP, tag: str = "NOT-PLATEAUED") -> Path:
    """A stand-in Segment B candidate: its run dir (a final and the record beside it) and its marker."""
    run = F.PARENTS[p - 1]
    d = models / run
    d.mkdir(parents=True)
    (d / "final_model.zip").write_bytes(f"parent final {run}".encode())
    (d / "metadata.json").write_text(json.dumps({"num_timesteps": stop + 29_000 + p}))
    markers.mkdir(parents=True, exist_ok=True)
    (markers / f"{run}.candidate").write_text(
        f"run={run}\ntag={tag}\nstop_step={stop}\nnewest_checkpoint={stop + 50}\n"
        f"final=models/{run}/final_model.zip\nfinal_sha256={sha256_file(d / 'final_model.zip')}\n"
        f"status=status=CLIMBING as_of={stop}\nat=2026-11-30T14:59:54-08:00\n")
    return d


def own_rows(par: F.Parent, arm: str, ent: Any = None) -> List[Tuple[int, float, Dict[str, float]]]:
    """A finished fork's own TensorBoard rows: a point every GAP from the parent's step to the target, then the
    launch's last step with its TWO rows (the final dump)."""
    def row(i: int, step: int) -> Tuple[int, float, Dict[str, float]]:
        e = ent(i) if callable(ent) else (0.45 if ent is None else ent)
        tags = {ENT_TAG: -e, K9B_TAGS[0]: 1e-4, K9B_TAGS[1]: 2e-5}
        if arm == F.SWAP:
            tags["magnet/refreshes"] = float((step - par.step) // 2_000_000)
        return step, 1.8e9 + i, tags

    n = (par.target - par.step) // GAP
    rows = [row(i, par.step + (i + 1) * GAP) for i in range(n)]
    end = par.target + 24_000
    return rows + [row(n, end), row(n + 1, end)]


def make_fork(models: Path, seed: int, par: F.Parent, *, tb: bool = True, ent: Any = None, **edit) -> Path:
    """A stand-in finished X73 fork as the trainer leaves one. ``edit`` overrides record fields: ``step``,
    ``pins``, ``ent_coef``, ``cli_ent``, ``kl``, ``refresh``, ``role``, ``parent_run``, ``parent_sha``,
    ``fork_step``, ``steps`` (the typed ``--steps``), ``cli_seed``, ``cli_run``, ``extra_argv``."""
    arm, run = F.arm_of(seed), F.run_name(seed)
    d = models / run
    (d / "checkpoints").mkdir(parents=True, exist_ok=True)
    (d / "final_model.zip").write_bytes(f"x73 final {seed}".encode())
    if arm == F.SWAP:
        (d / "final_model.magnet.pt").write_bytes(f"magnet {seed}".encode())
    argv = F.registered_argv(seed, par)
    argv[argv.index("--steps") + 1] = str(edit.get("steps", par.target))
    step = edit.get("step", par.target + 24_000)
    fork_step = edit.get("fork_step", par.step)
    md = {"num_timesteps": step, "git_hash": F.PIN, "torch_version": "2.8.0+cu126", "init_num_threads": 1,
          "pin_history": [{"git_hash": p, "first_step": fork_step, "last_step": step}
                          for p in edit.get("pins", [F.PIN])],
          "ent_coef": edit.get("ent_coef", F.ENT_COEF[arm]),
          "cli_args": {"ent_coef": edit.get("cli_ent", F.ENT_COEF[arm]), "seed": edit.get("cli_seed", seed),
                       "run_name": edit.get("cli_run", run), "n_epochs": 10},
          "original_command": " ".join(["/repo/src/main/launcher/__main__.py", *argv, *edit.get("extra_argv", [])]),
          "lineage": {"schema": 1, "role": edit.get("role", "fork"), "fork_step": fork_step,
                      "fork_parent": {"run_name": edit.get("parent_run", par.run),
                                      "run_dir": str(models / edit.get("parent_run", par.run)),
                                      "sha256": edit.get("parent_sha", par.sha256), "num_timesteps": fork_step}}}
    (d / "metadata.json").write_text(json.dumps(md))
    (d / "model_config.json").write_text(json.dumps({
        "config_version": 170, "magnet_kl_coef": edit.get("kl", 0.05 if arm == F.SWAP else 0.0),
        "magnet_refresh_steps": edit.get("refresh", 2_000_000)}))
    for n in (par.target - 1_000_000 + 150, par.target + 148):
        (d / "checkpoints" / f"checkpoint_{n}_steps.zip").write_bytes(b"ckpt")
        (d / "checkpoints" / f"checkpoint_{n}_steps.json").write_text(json.dumps({
            "git_hash": F.PIN, "num_timesteps": n, "lr": 1.2e-4, "batch_size": 2048, "grad_accum_steps": 32,
            "n_epochs": 10, "dose": {"rollout_rows": 98_304}}))
    (d / "snapshots").mkdir(exist_ok=True)
    (d / "snapshots" / "pool_seed.json").write_text(json.dumps({
        "schema": 2, "parent_run_name": par.run, "fork_step": par.step,
        "snapshots": ["snapshot_000298000120.zip", "snapshot_000300000050.zip"], "dropped_steps": []}))
    ent_row = "|    ent_coef   | 0        |" if arm == F.SWAP else "|    ent_coef   | 0.0125   |"
    (d / "launcher_child.full.log").write_text(f"| hyperparameters |\n{ent_row}\ntraining ...\n")
    if tb:
        write_tb(d, "events.out.tfevents.0000000000.inherited.0.0",
                 [(par.step - (60 - i) * GAP, 1.0e9 + i, {ENT_TAG: -0.01, K9B_TAGS[0]: 5.0, K9B_TAGS[1]: 5.0})
                  for i in range(61)])
        write_tb(d, "events.out.tfevents.1800000000.host.1.0", own_rows(par, arm, ent))
        (d / "tb" / "INHERITED_FROM.json").write_text(json.dumps({"marker": "gen3_tb_inherit_v1",
                                                                  "fork_step": par.step}))
    return d


def launch_records(job: Path, seed: int, par: F.Parent, *, last: Optional[int] = None,
                   extra: Sequence[str] = ()) -> Tuple[Path, Path]:
    """``(launcher log, dry-run transcript)`` of a fork's launch, in the launcher's own line shapes."""
    job.mkdir(parents=True, exist_ok=True)
    run = F.run_name(seed)
    lines = [f"[15:54:39] 📌 --pin-commit {F.PIN} → {F.PIN}",
             f"[15:54:51] 🌱 [SELFPLAY] [pool] seeded 2 snapshots + metadata from {par.run} "
             f"[step filter <= {par.step}: none later]"]
    if F.arm_of(seed) == F.SWAP:
        lines.append(BANNER)
    lines += [*extra, "  Restarts   : 0", f"  Last step  : {(par.target + 24_000 if last is None else last):,}",
              "  FPS        : 1,331"]
    log, dry = job / f"{run}.launcher.log", job / f"{run}.dryrun.txt"
    log.write_text("\n".join(lines) + "\n")
    dry.write_text(f"  role        : FORK of {Path(par.path).parent}\n  pin         : {F.PIN}  (source: pin_commit)\n")
    return log, dry


@pytest.fixture()
def world(tmp_path):
    """``(models, markers)`` with the three stand-in parents and their markers."""
    models, markers = tmp_path / "models", tmp_path / "markers"
    for p in (1, 2, 3):
        make_parent(models, markers, p)
    return models, markers


def parents_of(world) -> List[F.Parent]:
    models, markers = world
    return F.load_parents(models_dir=models, marker_dir=markers)


def train_all(world, **kw) -> List[F.Parent]:
    """All six stand-in forks, finished."""
    pars = parents_of(world)
    for seed in F.ORDER:
        make_fork(world[0], seed, pars[F.parent_index(seed) - 1], **kw)
    return pars


# ------------------------------------------------------------------------------------- the restated tables
def test_the_restated_tables_are_the_frozen_registrations():
    text, rule = prereg(), F.rule()
    assert F.PARENTS == rule["PARENTS"] and repo_path(F.RULE_FILE) == DIR / "x73_rule.py"
    for p, run in enumerate(F.PARENTS, 1):
        swap, ctl = F.pair(p)
        assert f"| {p}. `{run}` | `{F.run_name(swap)}` | `{F.run_name(ctl)}` |" in text
        assert (F.parent_index(swap), F.parent_index(ctl)) == (p, p)
        assert (F.arm_of(swap), F.arm_of(ctl)) == (F.SWAP, F.CTL)
    assert "**Order:** swap 7351, unchanged 7361, swap 7352, unchanged 7362, swap 7353, unchanged 7363" in text
    assert F.ORDER == (7351, 7361, 7352, 7362, 7353, 7363)
    assert f"**Pin `{F.PIN}`**" in text and f"**Play pin `{F.PIN[:8]}`**" in text
    assert "the pair's target is `stop_step` + 20,000,000" in text and F.FORK_STEPS == 20_000_000
    assert ("`ent_coef` 0.0 in `metadata.json` and its `cli_args`, `magnet_kl_coef` 0.05 with "
            "`magnet_refresh_steps` 2,000,000 in `model_config.json`") in text
    assert "unchanged: `ent_coef` 0.0125, `magnet_kl_coef` 0.0 or absent, no magnet sidecar" in text
    assert (F.ENT_COEF, F.MAGNET_KL_COEF, F.MAGNET_REFRESH_STEPS) == ({"swap": 0.0, "ctl": 0.0125}, 0.05, 2_000_000)
    assert "`~/.claude/jobs/x35/segB/<run>.candidate`" in text and F.MARKERS == "~/.claude/jobs/x35/segB"
    for bad in (7341, 7354, True, "7351"):
        with pytest.raises(F.ForksError):
            F.arm_of(bad)
    for bad in (0, 4, True):
        with pytest.raises(F.ForksError):
            F.pair(bad)


def test_the_registered_argv_is_the_registrations_command_with_the_markers_target(world):
    """§4.1's two commands, token for token: the launcher's two flags from §4.1's block, then the recorded argv
    files (the trainer's part, which checkargs validated), which differ only in the target (they were written
    against the 250M final) and the parent's absolute path (the stand-in's here)."""
    par = parents_of(world)[0]
    block = (DIR / "PREREG.md").read_text()
    assert ("python -m main.launcher --restart-interval-hours 24 --pin-commit $PIN --model $M --steps $T --device "
            "cuda \\\n  --ent-coef 0 --magnet-kl-coef 0.05 --seed 735N --run-name rb_x73_swap_s735N") in block
    assert ("python -m main.launcher --restart-interval-hours 24 --pin-commit $PIN --model $M --steps $T --device "
            "cuda \\\n  --seed 736N --run-name rb_x73_ctl_s736N") in block
    for seed, name in ((7351, "argv_x73_swap_s7351.txt"), (7361, "argv_x73_ctl_s7361.txt")):
        recorded = (DIR / name).read_text().split()
        recorded[recorded.index("--steps") + 1] = str(par.target)
        assert recorded[recorded.index("--model") + 1].endswith(f"/models/{par.run}/final_model.zip")
        recorded[recorded.index("--model") + 1] = par.path
        assert F.registered_argv(seed, par) == ["--restart-interval-hours", "24", "--pin-commit", F.PIN, *recorded]
    assert "--ent-coef" not in F.registered_argv(7361, par) and "--magnet-kl-coef" not in F.registered_argv(7361, par)
    assert par.target == STOP + 20_000_000


# ---------------------------------------------------------------------------------------------------- the parents
def test_a_parent_is_its_marker_and_its_final_hashes_to_it(world):
    models, markers = world
    pars = parents_of(world)
    assert [(p.index, p.run, p.tag, p.stop_step, p.target) for p in pars] == [
        (i, F.PARENTS[i - 1], "NOT-PLATEAUED", STOP, STOP + 20_000_000) for i in (1, 2, 3)]
    assert [p.step for p in pars] == [STOP + 29_001, STOP + 29_002, STOP + 29_003]
    assert all(p.sha256 == sha256_file(Path(p.path)) and p.path == str(models / p.run / "final_model.zip")
               for p in pars)


def test_a_missing_marker_a_moved_parent_and_a_foreign_record_are_holds(world):
    models, markers = world
    (models / F.PARENTS[1] / "final_model.zip").write_bytes(b"moved")
    with pytest.raises(F.ForksError, match="rb_b1c_s5102: final_model.zip has sha256 .* not its marker's"):
        F.load_parent(2, models_dir=models, marker_dir=markers)
    (markers / f"{F.PARENTS[2]}.candidate").unlink()
    with pytest.raises(F.ForksError) as exc:                       # every parent's problem in ONE refusal
        F.load_parents(models_dir=models, marker_dir=markers)
    assert "rb_b1c_s5102" in str(exc.value) and "rb_b1c_s5110: no marker" in str(exc.value)
    assert "rb_b1c_s5101" not in str(exc.value)
    (models / F.PARENTS[0] / "metadata.json").write_text(json.dumps({"num_timesteps": STOP - 1}))
    with pytest.raises(F.ForksError, match="not in the leg its marker stopped at"):
        F.load_parent(1, models_dir=models, marker_dir=markers)
    marker = markers / f"{F.PARENTS[0]}.candidate"
    marker.write_text(marker.read_text().replace("tag=NOT-PLATEAUED", "tag=CHOSEN"))
    with pytest.raises(F.ForksError, match="tag 'CHOSEN'"):
        F.load_parent(1, models_dir=models, marker_dir=markers)


# ------------------------------------------------------------------------------------------------------ the forks
def test_a_finished_fork_verifies_and_is_hashed(world):
    models, markers = world
    pars = train_all(world, tb=False)
    parents, forks = F.load_forks(models_dir=models, marker_dir=markers)
    assert parents == pars and [f.seed for f in forks] == list(F.ORDER)
    assert [(f.arm, f.parent) for f in forks] == [("swap", 1), ("ctl", 1), ("swap", 2), ("ctl", 2), ("swap", 3),
                                                  ("ctl", 3)]
    assert all(f.sha256 == sha256_file(Path(f.path)) and f.step == STOP + 20_024_000 for f in forks)
    assert len({f.sha256 for f in forks}) == 6
    for seed in F.ORDER:
        assert F.argv_differs(models / F.run_name(seed), seed, pars[F.parent_index(seed) - 1]) is None


@pytest.mark.parametrize("seed, edit, why", [
    (7351, {"step": STOP + 19_999_999}, "short of the pair's target"),
    (7351, {"pins": [F.PIN, F.PIN]}, "not ONE entry at the pin"),
    (7351, {"pins": ["9e97cad5709da21a1f9d4d8846096c87eb17b1d0"]}, "not ONE entry at the pin"),
    (7351, {"pins": []}, "pin_history names nothing"),
    (7351, {"ent_coef": 0.0125}, "metadata.json ent_coef is 0.0125, not 0.0"),
    (7351, {"cli_ent": 0.05}, "cli_args.ent_coef is 0.05, not 0.0"),
    (7351, {"kl": 0.0}, "magnet_kl_coef 0.0 / magnet_refresh_steps 2000000, not 0.05"),
    (7351, {"refresh": 1_000_000}, "magnet_refresh_steps 1000000"),
    (7361, {"ent_coef": 0.0}, "metadata.json ent_coef is 0.0, not 0.0125"),
    (7361, {"cli_ent": 0.05}, "cli_args.ent_coef is 0.05, not 0.0125"),
    (7361, {"kl": 0.05}, "magnet_kl_coef is 0.05 on an unchanged fork"),
    (7352, {"role": "fresh"}, "the wrong parent"),
    (7352, {"parent_run": "rb_b1c_s5101"}, "the wrong parent"),
    (7352, {"parent_sha": "0" * 64}, "the wrong parent"),
    (7352, {"fork_step": STOP + 1}, "lineage.fork_step is 300000001, not the parent final's step"),
    (7362, {"steps": STOP + 20_000_170}, "launched with --steps '320000170', not the pair's target 320000000"),
    (7353, {"cli_seed": 7351}, "cli_args.seed is 7351"),
    (7353, {"cli_run": "rb_x73_swap_s7351"}, "cli_args.run_name"),
])
def test_a_record_that_is_not_the_registered_fork_is_refused(world, seed, edit, why):
    models, markers = world
    par = parents_of(world)[F.parent_index(seed) - 1]
    d = make_fork(models, seed, par, tb=False, **edit)
    probs = F.record_problems(d, seed, par)
    assert len(probs) >= 1 and any(why in p for p in probs), probs
    with pytest.raises(F.ForksError):
        F.load_fork(seed, models_dir=models, marker_dir=markers)
    make_fork(models, seed, par, tb=False)                         # the same fork without the edit verifies
    assert F.record_problems(d, seed, par) == []


def test_the_files_a_fork_must_and_must_not_hold(world):
    models, _markers = world
    pars = parents_of(world)
    swap = make_fork(models, 7351, pars[0], tb=False)
    (swap / "final_model.magnet.pt").unlink()
    assert "missing or empty final_model.magnet.pt" in F.record_problems(swap, 7351, pars[0])[0]
    ctl = make_fork(models, 7361, pars[0], tb=False)
    assert F.record_problems(ctl, 7361, pars[0]) == []
    cfg = json.loads((ctl / "model_config.json").read_text())
    del cfg["magnet_kl_coef"]                                      # "0.0 or absent"
    (ctl / "model_config.json").write_text(json.dumps(cfg))
    assert F.record_problems(ctl, 7361, pars[0]) == []
    (ctl / "checkpoints" / "checkpoint_320000148_steps.magnet.pt").write_bytes(b"m")
    assert "a magnet sidecar on an unchanged fork" in F.record_problems(ctl, 7361, pars[0])[0]
    (ctl / "final_model.zip").write_bytes(b"")
    assert "missing or empty final_model.zip" in F.record_problems(ctl, 7361, pars[0])[0]
    assert "is not this fork's" in F.record_problems(swap, 7351, pars[1])[0]


def test_an_argv_beyond_the_registered_one_is_reported_never_refused(world):
    models, _markers = world
    par = parents_of(world)[0]
    d = make_fork(models, 7361, par, tb=False, extra_argv=["--log-level", "periodic"])
    assert F.record_problems(d, 7361, par) == []
    assert "--log-level periodic" in F.argv_differs(d, 7361, par)


def test_the_cli(world, capsys):
    models, markers = world
    where = ["--models-dir", str(models), "--marker-dir", str(markers)]
    assert F.main(["parents", *where]) == 0
    assert [p["run"] for p in json.loads(capsys.readouterr().out)] == list(F.PARENTS)
    assert F.main(["verify", *where]) == 3 and "no run dir" in capsys.readouterr().err
    train_all(world, tb=False)
    assert F.main(["verify", "--seed", "7362", *where]) == 0
    assert [f["run"] for f in json.loads(capsys.readouterr().out)] == ["rb_x73_ctl_s7362"]
    assert F.main(["argv", "--seed", "7353", *where]) == 0
    assert capsys.readouterr().out.split() == F.registered_argv(7353, parents_of(world)[2])
    assert F.main(["argv", *where]) == 3 and F.main(["verify", "--seed", "7341", *where]) == 3
