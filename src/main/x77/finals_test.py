"""X77's archive step (``main.x77.finals``, X72's code under X77's spec): round 0 is X76's round-8 ARCHIVE COPY at the
sha256 X77's registration names, round 1 is a FORK of it into ``rb_x77_swapdose_s739N``, rounds 2..8 RESTART that run;
round 9 is no round, X76's rounds stay eight and X74's and X72's four. The record fixtures are shaped like the
launcher's real records (X76's real round-8 copies: a fork's ``lineage`` block names the parent's sha256 and keeps
naming it across restarts, which type no ``--run-name``; ``trunk_precision`` in ``model_config.json`` and
``cli_args``). Synthetic run dirs and a synthetic archive only (``$GEN3AI_ARCHIVE_DIR`` is a tmp dir); nothing touches
``models/`` or the real archive."""
from __future__ import annotations

import json
import re
from pathlib import Path

import pytest

from main.x72 import finals as F
from main.x74 import spec as S74
from main.x76 import spec as S76
from main.x76.finals_test import make_x76_run
from main.x76.finals_test import world as x76_world  # noqa: F401  (a fixture, under another name: X76's world)
from main.x76.finals_test import x74_world  # noqa: F401  (the fixture X76's world builds on)
from main.x77 import finals as CLI
from main.x77 import spec as S
from utils.hashing import sha256_file
from utils.paths import repo_path

DIR = repo_path("designs/research_state/measurements/x77_swap_dose_2026-12-18")
#: X76's round-8 finals' steps, as PREREG §2 records them (the stand-ins carry the same)
X76_R8_STEP = {7381: 620_089_588, 7382: 620_061_733, 7383: 620_062_342}
#: what a round's launch overshoots its target by in these stand-ins (one rollout or so)
OVER = 14_000
ROUNDS = tuple(range(1, 9))


def sp():
    return S.x77_spec()


def x76():
    return S76.x76_spec()


def parent_seed(seed: int) -> int:
    return seed - 10                                      # 7391 -> 7381: lineage N of X77 grows from lineage N of X76


def make_x77_run(models: Path, seed: int, k: int, **edit) -> Path:
    """Lineage ``seed``'s run dir as the trainer leaves it after X77's round ``k``. Round 1 is a FORK of X76's
    round-8 final (``--model`` the X76 run's final, ``--seed`` and ``--run-name`` typed); rounds 2..8 RESTART the same
    run from its own ``final_model.zip`` (no ``--run-name`` typed, the seed inherited, the lineage block unchanged).
    Every launch types ``--trunk-precision fp32``. ``edit`` overrides: ``step``, ``pins``, ``ent``, ``cli_ent``,
    ``kl``, ``refresh``, ``parent``, ``cli_seed``, ``cli_run``, ``trunk``, ``cli_trunk``."""
    run = S.RUN_FMT.format(seed=seed)
    prun, psha = S.PARENTS[seed]
    d = models / run
    (d / "checkpoints").mkdir(parents=True, exist_ok=True)
    (d / "final_model.zip").write_bytes(f"x77 final {seed} r{k}".encode())
    (d / "final_model.magnet.pt").write_bytes(f"x77 magnet {seed} r{k}".encode())
    step = edit.get("step", F.target(k, spec=sp()) + OVER)
    fork_step = X76_R8_STEP[parent_seed(seed)]
    fork_model = str(models / prun / "final_model.zip")
    cli = {"ent_coef": edit.get("cli_ent", 0.0), "seed": edit.get("cli_seed", seed),
           "run_name": edit.get("cli_run", run if k == 1 else None),
           "model": fork_model if k == 1 else str(d / "final_model.zip"),
           "steps": F.target(k, spec=sp()), "trunk_precision": edit.get("cli_trunk", "fp32")}
    md = {"num_timesteps": step,
          "pin_history": [{"git_hash": p, "pin_source": "pin_commit", "first_step": fork_step, "last_step": step}
                          for p in edit.get("pins", [F.TRAIN_PIN])],
          "ent_coef": edit.get("ent", 0.0), "cli_args": cli,
          "lineage": {"schema": 1, "role": "fork", "fork_step": fork_step,
                      "fork_parent": {"run_name": prun, "path": fork_model, "num_timesteps": fork_step,
                                      "sha256": edit.get("parent", psha), "git_hash": F.TRAIN_PIN}}}
    (d / "metadata.json").write_text(json.dumps(md))
    (d / "model_config.json").write_text(json.dumps({"magnet_kl_coef": edit.get("kl", 0.05),
                                                     "magnet_refresh_steps": edit.get("refresh", 2_000_000),
                                                     "trunk_precision": edit.get("trunk", "fp32")}))
    return d


def train_round(models: Path, k: int, **edit) -> None:
    for s in S.SEEDS:
        make_x77_run(models, s, k, **edit)


@pytest.fixture()
def world(x76_world, tmp_path, monkeypatch):  # noqa: F811
    """``(models, X77's archive root)``: X76's world (X74's round 4 archived by X74's own step, over X72's), X76's
    three lineages trained through their rounds 1..8 and each round ARCHIVED by X76's own step (round 8 at the steps
    X77's PREREG §2 records), and X77's registered parents (``S.PARENTS``) patched to the round-8 copies' sha256."""
    models, _x76_root = x76_world
    r8 = []
    for k in ROUNDS:
        for s in S76.SEEDS:
            make_x76_run(models, s, k, **({"step": X76_R8_STEP[s]} if k == 8 else {}))
        r8 = F.archive(k, models_dir=models, spec=x76())
    parents = {seed: (S.PARENTS[seed][0], f.sha256) for seed, f in zip(S.SEEDS, r8)}
    monkeypatch.setattr(S, "PARENTS", parents)
    return models, tmp_path / "archive" / "x77_swap_dose" / "finals"


# ------------------------------------------------------------------------------------- the spec's own tables
def test_the_spec_is_x77s_and_the_cli_is_bound_to_it_by_module_name():
    x = sp()
    assert (x.name, x.tag, x.prereg, x.rule_file) == ("X77", "x77", S.PREREG, S.RULE_FILE)
    assert x.seeds == (7391, 7392, 7393) and [x.run_name(s) for s in x.seeds] == [
        "rb_x77_swapdose_s7391", "rb_x77_swapdose_s7392", "rb_x77_swapdose_s7393"]
    assert x.family == "x77_round_h2h" and x.request(8) == "x77_r8" and x.label == "x77_swap_dose"
    assert x.module("finals") == "main.x77.finals" and x.end_crosses and x.root().name == "X72"
    up, k = x.round0_from
    assert up().name == "X76" and k == 8
    assert [F.target(k, spec=x) for k in (0, 1, 8)] == [620_000_170, 640_000_170, 780_000_170]
    # X72's, X74's and X76's defaults are untouched by X77's spec
    assert F.target(4) == 380_000_170 and F.run_name(7341) == "rb_x72_swapplat_s7341"
    assert F.target(4, spec=S74.x74_spec()) == 460_000_170 and F.target(8, spec=x76()) == 620_000_170
    assert F.run_name(7381, spec=x76()) == "rb_x76_swapdose_s7381"
    for bad in (7341, 7371, 7381, 7321):
        with pytest.raises(F.FinalsError, match="not an X77 lineage"):
            F.run_name(bad, spec=x)
    with pytest.raises(F.FinalsError, match="not an X76 lineage"):
        F.run_name(7391, spec=x76())
    with pytest.raises(F.FinalsError, match="not an X74 lineage"):
        F.run_name(7391, spec=S74.x74_spec())
    with pytest.raises(F.FinalsError, match="not an X72 lineage"):
        F.run_name(7391)


def test_the_archive_root_is_x77s_under_the_gen3ai_archive(monkeypatch, tmp_path):
    monkeypatch.setenv("GEN3AI_ARCHIVE_DIR", str(tmp_path))
    assert F.copy_dir(8, 7392, spec=sp()) == tmp_path / "x77_swap_dose" / "finals" / "r8" / "rb_x77_swapdose_s7392"
    assert F.copy_dir(8, 7382, spec=x76()) == tmp_path / "x76_swap_dose" / "finals" / "r8" / "rb_x76_swapdose_s7382"
    assert F.copy_dir(2, 7372, spec=S74.x74_spec()) == (tmp_path / "x74_swap_dose" / "finals" / "r2"
                                                        / "rb_x74_swapdose_s7372")


def test_round_nine_is_no_round_of_x77_or_x76_and_round_five_none_of_x74_or_x72(monkeypatch, tmp_path):
    monkeypatch.setenv("GEN3AI_ARCHIVE_DIR", str(tmp_path))
    for bad in (0, 9, True, "1"):
        with pytest.raises(F.FinalsError, match=r"is not one of 1\.\.8"):
            F.copy_dir(bad, 7391, spec=sp())
    for call in (lambda: F.archive(9, models_dir=tmp_path, spec=sp()),
                 lambda: F.record_problems(tmp_path, 9, 7391, spec=sp())):
        with pytest.raises(F.FinalsError, match=r"round 9 is not one of 1\.\.8"):
            call()
    with pytest.raises(F.FinalsError, match=r"round 9 is not one of 0\.\.8"):
        F.load_round(9, models_dir=tmp_path, spec=sp())
    assert F.check_round(8, lo=1, spec=sp()) == 8
    # the bound is each registration's own: X76 still ends at round 8, X74 and X72 at round 4
    assert F.check_round(8, lo=1, spec=x76()) == 8
    with pytest.raises(F.FinalsError, match=r"round 9 is not one of 1\.\.8"):
        F.copy_dir(9, 7381, spec=x76())
    for other, seed in ((S74.x74_spec(), 7371), (None, 7341), (F.x72_spec(), 7341)):
        assert F.check_round(4, lo=1, spec=other) == 4
        with pytest.raises(F.FinalsError, match=r"round 5 is not one of 1\.\.4"):
            F.copy_dir(5, seed, spec=other)
        with pytest.raises(F.FinalsError, match=r"round 5 is not one of 1\.\.4"):
            F.archive(5, models_dir=tmp_path, spec=other)
        with pytest.raises(F.FinalsError, match=r"round 5 is not one of 0\.\.4"):
            F.load_final(5, seed, models_dir=tmp_path, spec=other)
    assert CLI.main(["verify", "--round", "9", "--models-dir", str(tmp_path)]) == 3


# ---------------------------------------------------------------------------------------------------- round zero
def test_round_zero_is_x76s_round_eight_archive_copy_at_the_registered_sha256(world):
    models, root = world
    got = F.load_round(0, root=root, models_dir=models, spec=sp())
    r8 = Path(F.archive_root(spec=x76())) / "r8"
    assert [(f.round, f.seed, f.run, f.sha256, f.step) for f in got] == [
        (0, s, S.PARENTS[s][0], S.PARENTS[s][1], X76_R8_STEP[parent_seed(s)]) for s in S.SEEDS]
    assert [f.step for f in got] == [620_089_588, 620_061_733, 620_062_342]              # PREREG §2's table
    assert got[1].path == str(r8 / "rb_x76_swapdose_s7382" / "final_model.zip") and got[0].source == "archive"
    # it is the ARCHIVE copy that is read: the X76 run dir's live final may move without changing X77's round 0
    (models / "rb_x76_swapdose_s7382" / "final_model.zip").write_bytes(b"overwritten after the archive step")
    assert F.load_round(0, root=root, models_dir=models, spec=sp()) == got


def test_round_zero_refuses_a_copy_that_is_not_the_registered_file_or_does_not_verify(world, monkeypatch):
    models, root = world
    # the registration names another file than X76's archive holds
    monkeypatch.setitem(S.PARENTS, 7392, (S.PARENTS[7392][0], "0" * 64))
    with pytest.raises(F.FinalsError, match=r"rb_x77_swapdose_s7392 r0: X76's round-8 copy .* not the 000000000000"):
        F.load_round(0, root=root, models_dir=models, spec=sp())
    # X76's copy moved after X76 archived it: X76's own finals.json refuses it
    p = Path(F.archive_root(spec=x76())) / "r8" / "rb_x76_swapdose_s7381" / "metadata.json"
    p.write_text(p.read_text() + " ")
    with pytest.raises(F.FinalsError, match="rb_x76_swapdose_s7381 r8: metadata.json .* no longer match"):
        F.load_final(0, 7391, root=root, models_dir=models, spec=sp())


def test_round_zero_refuses_when_x76s_round_eight_is_not_archived(tmp_path, monkeypatch):
    monkeypatch.setenv("GEN3AI_ARCHIVE_DIR", str(tmp_path / "empty"))
    with pytest.raises(F.FinalsError, match="rb_x76_swapdose_s7381 r8: no finals.json .* python -m main.x76.finals"):
        F.load_final(0, 7391, models_dir=tmp_path, spec=sp())


# ------------------------------------------------------------------------------- the copy step: fork, then restarts
def test_round_one_a_fork_of_x76s_final_is_archived_and_verified(world):
    models, root = world
    train_round(models, 1)
    md = json.loads((models / "rb_x77_swapdose_s7391" / "metadata.json").read_text())
    assert md["lineage"]["role"] == "fork" and md["cli_args"]["run_name"] == "rb_x77_swapdose_s7391"
    assert (md["lineage"]["fork_parent"]["run_name"], md["lineage"]["fork_parent"]["sha256"]) == (
        "rb_x76_swapdose_s7381", S.PARENTS[7391][1])
    got = F.archive(1, models_dir=models, spec=sp())
    assert [(f.round, f.seed, f.run, f.source) for f in got] == [(1, s, S.RUN_FMT.format(seed=s), "archive")
                                                                for s in S.SEEDS]
    for f in got:
        d = root / "r1" / f.run
        man = json.loads((d / "finals.json").read_text())
        assert man["schema"] == "x72_finals_v1" and (man["round"], man["seed"], man["run"]) == (1, f.seed, f.run)
        assert set(man["files"]) == set(F.FILES)
        assert all(man["files"][n]["sha256"] == sha256_file(models / f.run / n) for n in F.FILES)
        assert f.step == F.target(1, spec=sp()) + OVER == 640_014_170
    # X76's run dirs and archive were only read
    assert [f.sha256 for f in F.load_round(8, models_dir=models, spec=x76())] == [S.PARENTS[s][1] for s in S.SEEDS]


def test_rounds_two_to_eight_restart_the_same_run_and_archive_beside_the_earlier_copies(world):
    models, root = world
    shas = []
    for k in ROUNDS:
        train_round(models, k)                          # the restart overwrites the run dir's final
        shas.append([f.sha256 for f in F.archive(k, models_dir=models, spec=sp())])
    assert len({s for r in shas for s in r}) == 24
    for k in ROUNDS:                                     # every round's copy still verifies after the next round
        assert [f.sha256 for f in F.load_round(k, models_dir=models, spec=sp())] == shas[k - 1]
    r8 = F.load_round(8, models_dir=models, spec=sp())
    assert [f.step for f in r8] == [780_014_170] * 3 and [f.round for f in r8] == [8] * 3
    assert r8[2].path == str(root / "r8" / "rb_x77_swapdose_s7393" / "final_model.zip")
    md = json.loads((models / "rb_x77_swapdose_s7393" / "metadata.json").read_text())
    assert md["cli_args"]["run_name"] is None and md["lineage"]["fork_parent"]["sha256"] == S.PARENTS[7393][1]
    assert md["lineage"]["fork_parent"]["run_name"] == "rb_x76_swapdose_s7383"
    with pytest.raises(F.FinalsError, match=r"round 9 is not one of 1\.\.8"):       # the run dir is past round 8
        F.archive(9, models_dir=models, spec=sp())


def test_round_eights_final_is_in_its_own_window_and_no_other_rounds(world):
    models, _root = world
    for step, why in ((780_000_169, "final at 780,000,169, not in [780,000,170, 800,000,170)"),
                      (800_000_170, "final at 800,000,170")):
        d = make_x77_run(models, 7391, 8, step=step)
        probs = F.record_problems(d, 8, 7391, spec=sp())
        assert len(probs) == 1 and why in probs[0], probs
    d = make_x77_run(models, 7391, 8)
    assert F.record_problems(d, 8, 7391, spec=sp()) == []
    assert any("final at 780,014,170, not in [760,000,170, 780,000,170)" in p
               for p in F.record_problems(d, 7, 7391, spec=sp()))


@pytest.mark.parametrize("edit, why", [
    ({"step": 640_000_169}, "final at 640,000,169, not in [640,000,170, 660,000,170)"),
    ({"step": 660_000_170}, "final at 660,000,170"),
    ({"pins": ["15136b61634b667bb9da5ccc6647ff9265238829"]}, "not only the training pin 9e97cad5"),
    ({"pins": []}, "pin_history names nothing"),
    ({"ent": 0.05}, "metadata.json ent_coef is 0.05"),
    ({"cli_ent": 0.05}, "cli_args.ent_coef is 0.05"),
    ({"kl": 0.0}, "magnet_kl_coef 0.0"),
    ({"refresh": 1_000_000}, "magnet_refresh_steps 1000000"),
    ({"parent": "8638213219123338c61b6ad488a6e23200c2a32bf66ea548a90b1e16b0a77b18"}, "the wrong parent"),
    ({"cli_seed": 7381}, "cli_args.seed is 7381"),
    ({"cli_run": "rb_x76_swapdose_s7381"}, "cli_args.run_name is 'rb_x76_swapdose_s7381'"),
    ({"trunk": "bf16"}, "model_config.json trunk_precision is 'bf16', not 'fp32'"),
    ({"trunk": None}, "model_config.json trunk_precision is None, not 'fp32'"),
    ({"cli_trunk": "bf16"}, "cli_args.trunk_precision is 'bf16', not 'fp32'"),
])
def test_each_record_guard_refuses_an_x77_final_alone(world, edit, why):
    models, root = world
    d = make_x77_run(models, 7391, 1, **edit)
    probs = F.record_problems(d, 1, 7391, spec=sp())
    assert len(probs) == 1 and why in probs[0] and probs[0].startswith("rb_x77_swapdose_s7391 r1: "), probs
    train_round(models, 1)
    make_x77_run(models, 7391, 1, **edit)
    with pytest.raises(F.FinalsError, match=re.escape(why)):
        F.archive(1, models_dir=models, spec=sp())
    assert not root.exists()                              # judged before anything is copied


def test_a_missing_magnet_sidecar_refuses_the_round(world):
    models, root = world
    train_round(models, 1)
    (models / "rb_x77_swapdose_s7392" / "final_model.magnet.pt").unlink()
    probs = F.record_problems(models / "rb_x77_swapdose_s7392", 1, 7392, spec=sp())
    assert len(probs) == 1 and "missing or empty final_model.magnet.pt" in probs[0]
    with pytest.raises(F.FinalsError, match="missing or empty final_model.magnet.pt"):
        F.archive(1, models_dir=models, spec=sp())
    assert not root.exists()


def test_the_trunk_precision_guard_is_x77s_and_x76s_and_none_of_x74s_or_x72s(world):
    """X74's and X72's record checks do not read the trunk precision (their specs name none): X74's round-4 stand-ins
    carry no ``trunk_precision`` at all and were archived by X74's own step in X76's ``world``."""
    models, _root = world
    d = models / "rb_x74_swapdose_s7371"
    assert "trunk_precision" not in json.loads((d / "model_config.json").read_text())
    assert F.record_problems(d, 4, 7371, spec=S74.x74_spec()) == []
    assert S74.x74_spec().trunk_precision is None and F.x72_spec().trunk_precision is None
    assert (sp().trunk_precision, x76().trunk_precision, S.TRUNK_PRECISION) == ("fp32", "fp32", "fp32")


def test_an_x76_final_is_never_an_x77_final(world):
    """X77's guard reads X77's parents and X77's targets: X76's round-8 run dir itself fails as X77's round 1 (the
    step is X76's, and its ``fork_parent`` is X74's round-4 final, not X76's round-8 one), and an X77 final is no
    round of X76."""
    models, _root = world
    probs = F.record_problems(models / "rb_x76_swapdose_s7381", 1, 7391, spec=sp())
    assert any("final at 620,089,588, not in [640,000,170, 660,000,170)" in p for p in probs)
    assert any("the wrong parent" in p for p in probs) and any("cli_args.seed is 7381" in p for p in probs)
    d = make_x77_run(models, 7391, 1)
    back = F.record_problems(d, 8, 7381, spec=x76())
    assert any("final at 640,014,170, not in [620,000,170, 640,000,170)" in p for p in back)
    assert any("the wrong parent" in p for p in back)


# ----------------------------------------------------------------------------------------------------------- CLI
def test_the_x77_cli_archives_and_verifies_x77s_rounds_and_round_zero(world, capsys):
    models, root = world
    args = ["--models-dir", str(models)]
    assert CLI.main(["verify", "--round", "1", *args]) == 3
    assert "rb_x77_swapdose_s7391 r1: no finals.json" in capsys.readouterr().err
    train_round(models, 1)
    assert CLI.main(["archive", "--round", "1", *args]) == 0
    assert [f["run"] for f in json.loads(capsys.readouterr().out)] == [f"rb_x77_swapdose_s{s}" for s in S.SEEDS]
    assert (root / "r1" / "rb_x77_swapdose_s7392" / "finals.json").is_file()
    assert CLI.main(["verify", "--round", "0", *args]) == 0
    r0 = json.loads(capsys.readouterr().out)
    assert [f["run"] for f in r0] == [f"rb_x76_swapdose_s{s}" for s in S76.SEEDS]
    assert [f["step"] for f in r0] == [620_089_588, 620_061_733, 620_062_342]
    train_round(models, 8)
    assert CLI.main(["archive", "--round", "8", *args]) == 0 and CLI.main(["verify", "--round", "8", *args]) == 0
    capsys.readouterr()
    assert CLI.main(["archive", "--round", "9", *args]) == 3
    assert "REFUSED: round 9 is not one of 1..8" in capsys.readouterr().err
    with pytest.raises(SystemExit):
        CLI.main(["verify"])
    assert "python -m main.x77.finals" in capsys.readouterr().err
