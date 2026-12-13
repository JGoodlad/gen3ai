"""X76's archive step (``main.x76.finals``, X72's code under X76's spec): round 0 is X74's round-4 ARCHIVE COPY at the
sha256 X76's registration names, round 1 is a FORK of it into ``rb_x76_swapdose_s738N``, rounds 2..8 RESTART that run;
round 9 is no round, and X74's and X72's rounds stay four. The record fixtures are shaped like the launcher's real
records (X74's real round-4 copies: a fork's ``lineage`` block names the parent's sha256 and keeps naming it across
restarts, which type no ``--run-name``; ``trunk_precision`` in ``model_config.json`` and ``cli_args``). Synthetic run
dirs and a synthetic archive only (``$GEN3AI_ARCHIVE_DIR`` is a tmp dir); nothing touches ``models/`` or the real
archive."""
from __future__ import annotations

import json
import re
from pathlib import Path

import pytest

from main.x72 import finals as F
from main.x74 import spec as S74
from main.x74.finals_test import make_x74_run
from main.x74.finals_test import world as x74_world  # noqa: F401  (a fixture, under another name: X74's world)
from main.x76 import finals as CLI
from main.x76 import spec as S
from utils.hashing import sha256_file
from utils.paths import repo_path

DIR = repo_path("designs/research_state/measurements/x76_swap_dose_2026-12-12")
#: X74's round-4 finals' steps, as its archive's finals.json records them (the stand-ins carry the same)
X74_R4_STEP = {7371: 460_088_622, 7372: 460_062_308, 7373: 460_062_946}
#: what a round's launch overshoots its target by in these stand-ins (one rollout or so)
OVER = 14_000
ROUNDS = tuple(range(1, 9))


def sp():
    return S.x76_spec()


def parent_seed(seed: int) -> int:
    return seed - 10                                      # 7381 -> 7371: lineage N of X76 grows from lineage N of X74


def make_x76_run(models: Path, seed: int, k: int, **edit) -> Path:
    """Lineage ``seed``'s run dir as the trainer leaves it after X76's round ``k``. Round 1 is a FORK of X74's
    round-4 final (``--model`` the X74 run's final, ``--seed`` and ``--run-name`` typed); rounds 2..8 RESTART the same
    run from its own ``final_model.zip`` (no ``--run-name`` typed, the seed inherited, the lineage block unchanged).
    Every launch types ``--trunk-precision fp32``. ``edit`` overrides: ``step``, ``pins``, ``ent``, ``cli_ent``,
    ``kl``, ``refresh``, ``parent``, ``cli_seed``, ``cli_run``, ``trunk``, ``cli_trunk``."""
    run = S.RUN_FMT.format(seed=seed)
    prun, psha = S.PARENTS[seed]
    d = models / run
    (d / "checkpoints").mkdir(parents=True, exist_ok=True)
    (d / "final_model.zip").write_bytes(f"x76 final {seed} r{k}".encode())
    (d / "final_model.magnet.pt").write_bytes(f"x76 magnet {seed} r{k}".encode())
    step = edit.get("step", F.target(k, spec=sp()) + OVER)
    fork_step = X74_R4_STEP[parent_seed(seed)]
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
        make_x76_run(models, s, k, **edit)


@pytest.fixture()
def world(x74_world, tmp_path, monkeypatch):  # noqa: F811
    """``(models, X76's archive root)``: X74's world (X72's round 4 archived by X72's own step), X74's three lineages
    at their round 4 ARCHIVED by X74's own step, and X76's registered parents (``S.PARENTS``) patched to those
    copies' sha256."""
    models, _x74_root = x74_world
    for s in S74.SEEDS:
        make_x74_run(models, s, 4, step=X74_R4_STEP[s])
    r4 = F.archive(4, models_dir=models, spec=S74.x74_spec())
    parents = {seed: (S.PARENTS[seed][0], f.sha256) for seed, f in zip(S.SEEDS, r4)}
    monkeypatch.setattr(S, "PARENTS", parents)
    return models, tmp_path / "archive" / "x76_swap_dose" / "finals"


# ------------------------------------------------------------------------------------- the spec's own tables
def test_the_spec_is_x76s_and_the_cli_is_bound_to_it_by_module_name():
    x = sp()
    assert (x.name, x.tag, x.prereg, x.rule_file) == ("X76", "x76", S.PREREG, S.RULE_FILE)
    assert x.seeds == (7381, 7382, 7383) and [x.run_name(s) for s in x.seeds] == [
        "rb_x76_swapdose_s7381", "rb_x76_swapdose_s7382", "rb_x76_swapdose_s7383"]
    assert x.family == "x76_round_h2h" and x.request(8) == "x76_r8" and x.label == "x76_swap_dose"
    assert x.module("finals") == "main.x76.finals" and x.end_crosses and x.root().name == "X72"
    up, k = x.round0_from
    assert up().name == "X74" and k == 4
    assert [F.target(k, spec=x) for k in (0, 1, 8)] == [460_000_170, 480_000_170, 620_000_170]
    # X72's and X74's defaults are untouched by X76's spec
    assert F.target(4) == 380_000_170 and F.run_name(7341) == "rb_x72_swapplat_s7341"
    assert F.target(4, spec=S74.x74_spec()) == 460_000_170
    for bad in (7341, 7371, 7321):
        with pytest.raises(F.FinalsError, match="not an X76 lineage"):
            F.run_name(bad, spec=x)
    with pytest.raises(F.FinalsError, match="not an X74 lineage"):
        F.run_name(7381, spec=S74.x74_spec())
    with pytest.raises(F.FinalsError, match="not an X72 lineage"):
        F.run_name(7381)


def test_the_archive_root_is_x76s_under_the_gen3ai_archive(monkeypatch, tmp_path):
    monkeypatch.setenv("GEN3AI_ARCHIVE_DIR", str(tmp_path))
    assert F.copy_dir(8, 7382, spec=sp()) == tmp_path / "x76_swap_dose" / "finals" / "r8" / "rb_x76_swapdose_s7382"
    assert F.copy_dir(2, 7372, spec=S74.x74_spec()) == (tmp_path / "x74_swap_dose" / "finals" / "r2"
                                                        / "rb_x74_swapdose_s7372")


def test_round_nine_is_no_round_of_x76_and_round_five_none_of_x74_or_x72(monkeypatch, tmp_path):
    monkeypatch.setenv("GEN3AI_ARCHIVE_DIR", str(tmp_path))
    for bad in (0, 9, True, "1"):
        with pytest.raises(F.FinalsError, match=r"is not one of 1\.\.8"):
            F.copy_dir(bad, 7381, spec=sp())
    for call in (lambda: F.archive(9, models_dir=tmp_path, spec=sp()),
                 lambda: F.record_problems(tmp_path, 9, 7381, spec=sp())):
        with pytest.raises(F.FinalsError, match=r"round 9 is not one of 1\.\.8"):
            call()
    with pytest.raises(F.FinalsError, match=r"round 9 is not one of 0\.\.8"):
        F.load_round(9, models_dir=tmp_path, spec=sp())
    assert F.check_round(8, lo=1, spec=sp()) == 8
    # the bound is each registration's own: X74 and X72 still end at round 4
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
def test_round_zero_is_x74s_round_four_archive_copy_at_the_registered_sha256(world):
    models, root = world
    got = F.load_round(0, root=root, models_dir=models, spec=sp())
    x74 = Path(F.archive_root(spec=S74.x74_spec())) / "r4"
    assert [(f.round, f.seed, f.run, f.sha256, f.step) for f in got] == [
        (0, s, S.PARENTS[s][0], S.PARENTS[s][1], X74_R4_STEP[parent_seed(s)]) for s in S.SEEDS]
    assert got[1].path == str(x74 / "rb_x74_swapdose_s7372" / "final_model.zip") and got[0].source == "archive"


def test_round_zero_refuses_a_copy_that_is_not_the_registered_file_or_does_not_verify(world, monkeypatch):
    models, root = world
    # the registration names another file than X74's archive holds
    monkeypatch.setitem(S.PARENTS, 7382, (S.PARENTS[7382][0], "0" * 64))
    with pytest.raises(F.FinalsError, match=r"rb_x76_swapdose_s7382 r0: X74's round-4 copy .* not the 000000000000"):
        F.load_round(0, root=root, models_dir=models, spec=sp())
    # X74's copy moved after X74 archived it: X74's own finals.json refuses it
    p = Path(F.archive_root(spec=S74.x74_spec())) / "r4" / "rb_x74_swapdose_s7371" / "metadata.json"
    p.write_text(p.read_text() + " ")
    with pytest.raises(F.FinalsError, match="rb_x74_swapdose_s7371 r4: metadata.json .* no longer match"):
        F.load_final(0, 7381, root=root, models_dir=models, spec=sp())


def test_round_zero_refuses_when_x74s_round_four_is_not_archived(tmp_path, monkeypatch):
    monkeypatch.setenv("GEN3AI_ARCHIVE_DIR", str(tmp_path / "empty"))
    with pytest.raises(F.FinalsError, match="rb_x74_swapdose_s7371 r4: no finals.json .* python -m main.x74.finals"):
        F.load_final(0, 7381, models_dir=tmp_path, spec=sp())


# ------------------------------------------------------------------------------- the copy step: fork, then restarts
def test_round_one_a_fork_of_x74s_final_is_archived_and_verified(world):
    models, root = world
    train_round(models, 1)
    got = F.archive(1, models_dir=models, spec=sp())
    assert [(f.round, f.seed, f.run, f.source) for f in got] == [(1, s, S.RUN_FMT.format(seed=s), "archive")
                                                                for s in S.SEEDS]
    for f in got:
        d = root / "r1" / f.run
        man = json.loads((d / "finals.json").read_text())
        assert man["schema"] == "x72_finals_v1" and (man["round"], man["seed"], man["run"]) == (1, f.seed, f.run)
        assert all(man["files"][n]["sha256"] == sha256_file(models / f.run / n) for n in F.FILES)
        assert f.step == F.target(1, spec=sp()) + OVER == 480_014_170
    # X74's run dirs and archive were only read
    assert [f.sha256 for f in F.load_round(4, models_dir=models, spec=S74.x74_spec())] == [S.PARENTS[s][1]
                                                                                           for s in S.SEEDS]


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
    assert [f.step for f in r8] == [620_014_170] * 3 and [f.round for f in r8] == [8] * 3
    assert r8[2].path == str(root / "r8" / "rb_x76_swapdose_s7383" / "final_model.zip")
    md = json.loads((models / "rb_x76_swapdose_s7383" / "metadata.json").read_text())
    assert md["cli_args"]["run_name"] is None and md["lineage"]["fork_parent"]["sha256"] == S.PARENTS[7383][1]
    with pytest.raises(F.FinalsError, match=r"round 9 is not one of 1\.\.8"):       # the run dir is past round 8
        F.archive(9, models_dir=models, spec=sp())


def test_round_eights_final_is_in_its_own_window_and_no_other_rounds(world):
    models, _root = world
    for step, why in ((620_000_169, "final at 620,000,169, not in [620,000,170, 640,000,170)"),
                      (640_000_170, "final at 640,000,170")):
        d = make_x76_run(models, 7381, 8, step=step)
        probs = F.record_problems(d, 8, 7381, spec=sp())
        assert len(probs) == 1 and why in probs[0], probs
    d = make_x76_run(models, 7381, 8)
    assert F.record_problems(d, 8, 7381, spec=sp()) == []
    assert any("final at 620,014,170, not in [600,000,170, 620,000,170)" in p
               for p in F.record_problems(d, 7, 7381, spec=sp()))


@pytest.mark.parametrize("edit, why", [
    ({"step": 480_000_169}, "final at 480,000,169, not in [480,000,170, 500,000,170)"),
    ({"step": 500_000_170}, "final at 500,000,170"),
    ({"pins": ["15136b61634b667bb9da5ccc6647ff9265238829"]}, "not only the training pin 9e97cad5"),
    ({"ent": 0.05}, "metadata.json ent_coef is 0.05"),
    ({"cli_ent": 0.05}, "cli_args.ent_coef is 0.05"),
    ({"kl": 0.0}, "magnet_kl_coef 0.0"),
    ({"refresh": 1_000_000}, "magnet_refresh_steps 1000000"),
    ({"parent": "8512d06afed234f62f8fd5817fcbb67c4a3ce1743e607d38b5b2a20563e9ce8f"}, "the wrong parent"),
    ({"cli_seed": 7371}, "cli_args.seed is 7371"),
    ({"cli_run": "rb_x74_swapdose_s7371"}, "cli_args.run_name is 'rb_x74_swapdose_s7371'"),
    ({"trunk": "bf16"}, "model_config.json trunk_precision is 'bf16', not 'fp32'"),
    ({"trunk": None}, "model_config.json trunk_precision is None, not 'fp32'"),
    ({"cli_trunk": "bf16"}, "cli_args.trunk_precision is 'bf16', not 'fp32'"),
])
def test_each_record_guard_refuses_an_x76_final_alone(world, edit, why):
    models, root = world
    d = make_x76_run(models, 7381, 1, **edit)
    probs = F.record_problems(d, 1, 7381, spec=sp())
    assert len(probs) == 1 and why in probs[0] and probs[0].startswith("rb_x76_swapdose_s7381 r1: "), probs
    train_round(models, 1)
    make_x76_run(models, 7381, 1, **edit)
    with pytest.raises(F.FinalsError, match=re.escape(why)):
        F.archive(1, models_dir=models, spec=sp())
    assert not root.exists()                              # judged before anything is copied


def test_the_trunk_precision_guard_is_x76s_alone(world):
    """X74's and X72's record checks do not read the trunk precision (their specs name none): X74's round-4 stand-ins
    carry no ``trunk_precision`` at all and were archived by X74's own step in ``world``."""
    models, _root = world
    d = models / "rb_x74_swapdose_s7371"
    assert "trunk_precision" not in json.loads((d / "model_config.json").read_text())
    assert F.record_problems(d, 4, 7371, spec=S74.x74_spec()) == []
    assert S74.x74_spec().trunk_precision is None and F.x72_spec().trunk_precision is None
    assert sp().trunk_precision == "fp32"


def test_an_x74_final_is_never_an_x76_final(world):
    """X76's guard reads X76's parents: X74's round-4 run dir itself fails as X76's round 0 + anything."""
    models, _root = world
    probs = F.record_problems(models / "rb_x74_swapdose_s7371", 1, 7381, spec=sp())
    assert any("final at 460,088,622" in p for p in probs) and any("the wrong parent" in p for p in probs)


# ----------------------------------------------------------------------------------------------------------- CLI
def test_the_x76_cli_archives_and_verifies_x76s_rounds_and_round_zero(world, capsys):
    models, root = world
    args = ["--models-dir", str(models)]
    assert CLI.main(["verify", "--round", "1", *args]) == 3
    assert "rb_x76_swapdose_s7381 r1: no finals.json" in capsys.readouterr().err
    train_round(models, 1)
    assert CLI.main(["archive", "--round", "1", *args]) == 0
    assert [f["run"] for f in json.loads(capsys.readouterr().out)] == [f"rb_x76_swapdose_s{s}" for s in S.SEEDS]
    assert (root / "r1" / "rb_x76_swapdose_s7382" / "finals.json").is_file()
    assert CLI.main(["verify", "--round", "0", *args]) == 0
    assert [f["run"] for f in json.loads(capsys.readouterr().out)] == [f"rb_x74_swapdose_s{s}" for s in S74.SEEDS]
    train_round(models, 8)
    assert CLI.main(["archive", "--round", "8", *args]) == 0 and CLI.main(["verify", "--round", "8", *args]) == 0
    capsys.readouterr()
    assert CLI.main(["archive", "--round", "9", *args]) == 3
    assert "REFUSED: round 9 is not one of 1..8" in capsys.readouterr().err
    with pytest.raises(SystemExit):
        CLI.main(["verify"])
    assert "python -m main.x76.finals" in capsys.readouterr().err
