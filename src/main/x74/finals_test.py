"""X74's archive step (``main.x74.finals``, X72's code under X74's spec): round 0 is X72's round-4 ARCHIVE COPY at the
sha256 X74's PREREG §2 names, round 1 is a FORK of it into ``rb_x74_swapdose_s737N``, rounds 2..4 RESTART that run.
The record fixtures are shaped like the launcher's real records (a fork's ``lineage`` block names the parent's sha256
and keeps naming it across restarts, which type no ``--run-name``: X72's real round-4 record). Synthetic run dirs and
a synthetic archive only (``$GEN3AI_ARCHIVE_DIR`` is a tmp dir); nothing touches ``models/`` or the real archive."""
from __future__ import annotations

import json
import re
from pathlib import Path

import pytest

from main.x72 import finals as F
from main.x72.finals_test import make_run as make_x72_run
from main.x72.finals_test import make_swap
from main.x74 import finals as CLI
from main.x74 import spec as S
from utils.hashing import sha256_file
from utils.paths import repo_path

DIR = repo_path("designs/research_state/measurements/x74_swap_dose_2026-12-04")
#: X72's round-4 finals' steps, as PREREG §2 records them (the stand-ins carry the same)
X72_R4_STEP = {7341: 380_014_439, 7342: 380_011_239, 7343: 380_012_738}
#: what a round's launch overshoots its target by in these stand-ins (one rollout or so)
OVER = 14_000


def sp():
    return S.x74_spec()


def parent_seed(seed: int) -> int:
    return seed - 30                                      # 7371 -> 7341: lineage N of X74 grows from lineage N of X72


def make_x74_run(models: Path, seed: int, k: int, **edit) -> Path:
    """Lineage ``seed``'s run dir as the trainer leaves it after X74's round ``k``. Round 1 is a FORK of X72's
    round-4 final (``--model`` the X72 run's final, ``--seed`` and ``--run-name`` typed); rounds 2..4 RESTART the same
    run from its own ``final_model.zip`` (no ``--run-name`` typed, the seed inherited, the lineage block unchanged).
    ``edit`` overrides: ``step``, ``pins``, ``ent``, ``cli_ent``, ``kl``, ``refresh``, ``parent``, ``cli_seed``,
    ``cli_run``."""
    run = S.RUN_FMT.format(seed=seed)
    prun, psha = S.PARENTS[seed]
    d = models / run
    (d / "checkpoints").mkdir(parents=True, exist_ok=True)
    (d / "final_model.zip").write_bytes(f"x74 final {seed} r{k}".encode())
    (d / "final_model.magnet.pt").write_bytes(f"x74 magnet {seed} r{k}".encode())
    step = edit.get("step", F.target(k, spec=sp()) + OVER)
    fork_model = str(models / prun / "final_model.zip")
    cli = {"ent_coef": edit.get("cli_ent", 0.0), "seed": edit.get("cli_seed", seed),
           "run_name": edit.get("cli_run", run if k == 1 else None),
           "model": fork_model if k == 1 else str(d / "final_model.zip"),
           "steps": F.target(k, spec=sp())}
    md = {"num_timesteps": step,
          "pin_history": [{"git_hash": p, "pin_source": "pin_commit", "first_step": X72_R4_STEP[parent_seed(seed)],
                           "last_step": step} for p in edit.get("pins", [F.TRAIN_PIN])],
          "ent_coef": edit.get("ent", 0.0), "cli_args": cli,
          "lineage": {"schema": 1, "role": "fork", "fork_step": X72_R4_STEP[parent_seed(seed)],
                      "fork_parent": {"run_name": prun, "path": fork_model,
                                      "num_timesteps": X72_R4_STEP[parent_seed(seed)],
                                      "sha256": edit.get("parent", psha), "git_hash": F.TRAIN_PIN}}}
    (d / "metadata.json").write_text(json.dumps(md))
    (d / "model_config.json").write_text(json.dumps({"magnet_kl_coef": edit.get("kl", 0.05),
                                                     "magnet_refresh_steps": edit.get("refresh", 2_000_000)}))
    return d


def train_round(models: Path, k: int, **edit) -> None:
    for s in S.SEEDS:
        make_x74_run(models, s, k, **edit)


@pytest.fixture()
def world(tmp_path, monkeypatch):
    """``(models, X74's archive root)``: X72's three lineages trained to round 4 and ARCHIVED by X72's own step (under
    stand-in banked swap finals), and X74's registered parents (``S.PARENTS``) patched to those copies' sha256."""
    monkeypatch.setenv("GEN3AI_ARCHIVE_DIR", str(tmp_path / "archive"))
    models = tmp_path / "models"
    swap = {s: (F.SWAP[s][0], make_swap(models, s)) for s in F.SEEDS}
    monkeypatch.setattr(F, "SWAP", swap)
    for s in F.SEEDS:
        make_x72_run(models, s, 4, parent_sha=swap[s][1], step=X72_R4_STEP[s], cli_run=None)
    r4 = F.archive(4, models_dir=models)
    parents = {seed: (S.PARENTS[seed][0], f.sha256) for seed, f in zip(S.SEEDS, r4)}
    monkeypatch.setattr(S, "PARENTS", parents)
    return models, tmp_path / "archive" / "x74_swap_dose" / "finals"


# ------------------------------------------------------------------------------------- the spec's own tables
def test_the_spec_is_x74s_and_the_cli_is_bound_to_it_by_module_name():
    x = sp()
    assert (x.name, x.tag, x.prereg, x.rule_file) == ("X74", "x74", S.PREREG, S.RULE_FILE)
    assert x.seeds == (7371, 7372, 7373) and [x.run_name(s) for s in x.seeds] == [
        "rb_x74_swapdose_s7371", "rb_x74_swapdose_s7372", "rb_x74_swapdose_s7373"]
    assert x.family == "x74_round_h2h" and x.request(3) == "x74_r3" and x.label == "x74_swap_dose"
    assert x.module("finals") == "main.x74.finals" and x.end_crosses and x.root().name == "X72"
    up, k = x.round0_from
    assert up().name == "X72" and k == 4
    assert [F.target(k, spec=x) for k in range(5)] == [380_000_170, 400_000_170, 420_000_170, 440_000_170, 460_000_170]
    # X72's defaults are untouched by X74's spec
    assert F.target(4) == 380_000_170 and F.run_name(7341) == "rb_x72_swapplat_s7341"
    for bad in (7341, 7321):
        with pytest.raises(F.FinalsError, match="not an X74 lineage"):
            F.run_name(bad, spec=x)
    with pytest.raises(F.FinalsError, match="not an X72 lineage"):
        F.run_name(7371)


def test_the_archive_root_is_x74s_under_the_gen3ai_archive(monkeypatch, tmp_path):
    monkeypatch.setenv("GEN3AI_ARCHIVE_DIR", str(tmp_path))
    assert F.copy_dir(2, 7372, spec=sp()) == tmp_path / "x74_swap_dose" / "finals" / "r2" / "rb_x74_swapdose_s7372"
    assert F.copy_dir(2, 7342) == tmp_path / "x72_swap_plateau" / "finals" / "r2" / "rb_x72_swapplat_s7342"


# ---------------------------------------------------------------------------------------------------- round zero
def test_round_zero_is_x72s_round_four_archive_copy_at_the_registered_sha256(world):
    models, root = world
    got = F.load_round(0, root=root, models_dir=models, spec=sp())
    x72 = Path(F.archive_root()) / "r4"
    assert [(f.round, f.seed, f.run, f.sha256, f.step) for f in got] == [
        (0, s, S.PARENTS[s][0], S.PARENTS[s][1], X72_R4_STEP[parent_seed(s)]) for s in S.SEEDS]
    assert got[1].path == str(x72 / "rb_x72_swapplat_s7342" / "final_model.zip") and got[0].source == "archive"


def test_round_zero_refuses_a_copy_that_is_not_the_registered_file_or_does_not_verify(world, monkeypatch):
    models, root = world
    # the registration names another file than X72's archive holds (G2's archive half)
    monkeypatch.setitem(S.PARENTS, 7372, (S.PARENTS[7372][0], "0" * 64))
    with pytest.raises(F.FinalsError, match=r"rb_x74_swapdose_s7372 r0: X72's round-4 copy .* not the 000000000000"):
        F.load_round(0, root=root, models_dir=models, spec=sp())
    # X72's copy moved after X72 archived it: X72's own finals.json refuses it
    p = Path(F.archive_root()) / "r4" / "rb_x72_swapplat_s7341" / "metadata.json"
    p.write_text(p.read_text() + " ")
    with pytest.raises(F.FinalsError, match="rb_x72_swapplat_s7341 r4: metadata.json .* no longer match"):
        F.load_final(0, 7371, root=root, models_dir=models, spec=sp())


def test_round_zero_refuses_when_x72s_round_four_is_not_archived(tmp_path, monkeypatch):
    monkeypatch.setenv("GEN3AI_ARCHIVE_DIR", str(tmp_path / "empty"))
    with pytest.raises(F.FinalsError, match="rb_x72_swapplat_s7341 r4: no finals.json .* python -m main.x72.finals"):
        F.load_final(0, 7371, models_dir=tmp_path, spec=sp())


# ------------------------------------------------------------------------------- the copy step: fork, then restarts
def test_round_one_a_fork_of_x72s_final_is_archived_and_verified(world):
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
        assert f.step == F.target(1, spec=sp()) + OVER
    # X72's run dirs and archive were only read
    assert [f.sha256 for f in F.load_round(4, models_dir=models)] == [S.PARENTS[s][1] for s in S.SEEDS]


def test_rounds_two_to_four_restart_the_same_run_and_archive_beside_the_earlier_copies(world):
    models, root = world
    shas = []
    for k in (1, 2, 3, 4):
        train_round(models, k)                          # the restart overwrites the run dir's final
        shas.append([f.sha256 for f in F.archive(k, models_dir=models, spec=sp())])
    assert len({s for r in shas for s in r}) == 12
    for k in (1, 2, 3, 4):                               # every round's copy still verifies after the next round
        assert [f.sha256 for f in F.load_round(k, models_dir=models, spec=sp())] == shas[k - 1]
    md = json.loads((models / "rb_x74_swapdose_s7373" / "metadata.json").read_text())
    assert md["cli_args"]["run_name"] is None and md["lineage"]["fork_parent"]["sha256"] == S.PARENTS[7373][1]


@pytest.mark.parametrize("edit, why", [
    ({"step": 400_000_169}, "final at 400,000,169, not in [400,000,170, 420,000,170)"),
    ({"step": 420_000_170}, "final at 420,000,170"),
    ({"pins": ["15136b61634b667bb9da5ccc6647ff9265238829"]}, "not only the training pin 9e97cad5"),
    ({"ent": 0.05}, "metadata.json ent_coef is 0.05"),
    ({"cli_ent": 0.05}, "cli_args.ent_coef is 0.05"),
    ({"kl": 0.0}, "magnet_kl_coef 0.0"),
    ({"refresh": 1_000_000}, "magnet_refresh_steps 1000000"),
    ({"parent": "c068bb1a0df29afe3ebdaba4e15452c42df76020f02e1d48871ba68216100cb7"}, "the wrong parent"),
    ({"cli_seed": 7341}, "cli_args.seed is 7341"),
    ({"cli_run": "rb_x72_swapplat_s7341"}, "cli_args.run_name is 'rb_x72_swapplat_s7341'"),
])
def test_each_record_guard_refuses_an_x74_final_alone(world, edit, why):
    models, root = world
    d = make_x74_run(models, 7371, 1, **edit)
    probs = F.record_problems(d, 1, 7371, spec=sp())
    assert len(probs) == 1 and why in probs[0] and probs[0].startswith("rb_x74_swapdose_s7371 r1: "), probs
    train_round(models, 1)
    make_x74_run(models, 7371, 1, **edit)
    with pytest.raises(F.FinalsError, match=re.escape(why)):
        F.archive(1, models_dir=models, spec=sp())
    assert not root.exists()                              # judged before anything is copied


def test_an_x72_final_is_never_an_x74_final(world):
    """X74's guard reads X74's parents: X72's round-4 run dir itself fails as X74's round 0 + anything."""
    models, _root = world
    probs = F.record_problems(models / "rb_x72_swapplat_s7341", 1, 7371, spec=sp())
    assert any("final at 380,014,439" in p for p in probs) and any("the wrong parent" in p for p in probs)


# ----------------------------------------------------------------------------------------------------------- CLI
def test_the_x74_cli_archives_and_verifies_x74s_rounds_and_round_zero(world, capsys):
    models, root = world
    args = ["--models-dir", str(models)]
    assert CLI.main(["verify", "--round", "1", *args]) == 3
    assert "rb_x74_swapdose_s7371 r1: no finals.json" in capsys.readouterr().err
    train_round(models, 1)
    assert CLI.main(["archive", "--round", "1", *args]) == 0
    assert [f["run"] for f in json.loads(capsys.readouterr().out)] == [f"rb_x74_swapdose_s{s}" for s in S.SEEDS]
    assert (root / "r1" / "rb_x74_swapdose_s7372" / "finals.json").is_file()
    assert CLI.main(["verify", "--round", "0", *args]) == 0
    assert [f["run"] for f in json.loads(capsys.readouterr().out)] == [f"rb_x72_swapplat_s{s}" for s in F.SEEDS]
    with pytest.raises(SystemExit):
        CLI.main(["verify"])
    assert "python -m main.x74.finals" in capsys.readouterr().err
