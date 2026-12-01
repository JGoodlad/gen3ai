"""A3′'s units (``main.a3p.units``): the six targets against the registration and the kit, each record guard alone,
and the rule file every reader runs. The fixtures here build a synthetic archive (no game, nothing under
``models/``) that the E′ and G-F tests share."""
from __future__ import annotations

import copy
import json
from pathlib import Path
from types import SimpleNamespace

import pytest

from main.a3p import units as U
from main.x35 import a3p as K
from main.x35 import kit as KIT
from main.x35.a3p_test import GOOD_RECORD, SIDE_PIN
from main.x72 import finals as XF
from utils.hashing import sha256_file
from utils.paths import repo_path

DIR = repo_path("designs/research_state/measurements/x35_a3_main_exploiters_2026-11-16")
FORK_OVER = 60_000          # a fork's last step past its floor
C0_STEP = 300_061_000


def make_fork(models: Path, seed: int, doc, **edit) -> Path:
    """A stand-in A3′ fork whose record is the registered one. ``edit`` overrides: ``step``, ``role``, ``parent``,
    ``fork_step``, ``cli_seed``, ``final`` (False removes the final), and any top-level record field."""
    d = models / K.FORK_RUN.format(seed=seed)
    d.mkdir(parents=True, exist_ok=True)
    (d / "final_model.zip").write_bytes(f"a3p final {seed}".encode())
    if not edit.pop("final", True):
        (d / "final_model.zip").unlink()
    md = dict(copy.deepcopy(GOOD_RECORD), num_timesteps=edit.pop("step", 300_000_170 + FORK_OVER + seed),
              lineage={"schema": 1, "role": edit.pop("role", "fork"),
                       "fork_step": edit.pop("fork_step", doc["parent"]["step"]),
                       "fork_parent": {"sha256": edit.pop("parent", doc["parent"]["sha256"])}})
    md["cli_args"] = dict(md["cli_args"], seed=edit.pop("cli_seed", seed))
    md.update(edit)
    (d / "metadata.json").write_text(json.dumps(md))
    return d


@pytest.fixture()
def world(tmp_path, monkeypatch):
    """A synthetic archive: eight stand-in C0 finals REGISTERED (``XF.C0`` and the list's ``control_finals``
    patched to their sha256 and steps) and three stand-in A3′ forks with clean records. ``.models``, ``.doc``."""
    models = tmp_path / "models"
    doc = copy.deepcopy(K.load_opponents())
    c0 = {}
    for seed in XF.C0:
        d = models / XF.C0_RUN_FMT.format(seed=seed)
        d.mkdir(parents=True)
        (d / "final_model.zip").write_bytes(f"c0 final {seed}".encode())
        (d / "metadata.json").write_text(json.dumps({"num_timesteps": C0_STEP + seed}))
        c0[seed] = sha256_file(d / "final_model.zip")
    monkeypatch.setattr(XF, "C0", c0)
    for e in doc["control_finals"]:
        seed = int(e["run"][-4:])
        e.update(sha256=c0[seed], step=C0_STEP + seed, path=str(models / e["run"] / "final_model.zip"))
    monkeypatch.setattr(U, "registered", lambda: doc)
    monkeypatch.setattr(KIT, "_final_step",
                        lambda p: int(json.loads((Path(p).parent / "metadata.json").read_text())["num_timesteps"]))
    for seed in U.SEEDS:
        make_fork(models, seed, doc)
    return SimpleNamespace(models=models, doc=doc, tmp=tmp_path)


# ------------------------------------------------------------------------------------------- the registration
def test_the_six_targets_are_the_registrations_in_its_launch_order():
    assert U.TAGS == ("a3ps3501", "c0s3501", "a3ps3502", "c0s3502", "a3ps3503", "c0s3503")
    assert U.SIDES == ("a3p", "c0") and U.SEEDS == (3501, 3502, 3503) == K.FORK_SEEDS
    assert [U.side_seed(t) for t in U.TAGS[:2]] == [("a3p", 3501), ("c0", 3501)]
    assert [U.responder_run(t) for t in U.TAGS] == [
        "rb_x35_a3pr_a3ps3501_s7113", "rb_x35_a3pr_c0s3501_s7113", "rb_x35_a3pr_a3ps3502_s7113",
        "rb_x35_a3pr_c0s3502_s7113", "rb_x35_a3pr_a3ps3503_s7113", "rb_x35_a3pr_c0s3503_s7113"]
    text = " ".join((DIR / "PREREG.md").read_text().split())
    assert ("Names `rb_x35_a3pr_c0s350{1,2,3}_s7113` and `rb_x35_a3pr_a3ps350{1,2,3}_s7113`" in text
            and "a3p s3501, c0 s3501, a3p s3502, c0 s3502, a3p s3503, c0 s3503" in text)
    for bad in (("a3p", 3504), ("c0", 3504), ("x70", 3501)):
        with pytest.raises(U.UnitsError, match="is not one of the six targets"):
            U.tag(*bad)
    with pytest.raises(U.UnitsError, match="is not one of the six targets"):
        U.arm("c0s3508")


def test_the_registered_list_is_read_only_while_section_15_is_the_registration(monkeypatch):
    doc = U.registered()
    assert doc == K.load_opponents() and [e["run"] for e in doc["control_finals"]] == [
        "rb_x35_c0_s3501", "rb_x35_c0_s3502", "rb_x35_c0_s3503"]
    # the first three C0 columns of G-F are the list's control finals: one table, two registrations
    assert [e["sha256"] for e in doc["control_finals"]] == list(XF.C0.values())[:3]
    monkeypatch.setattr(K, "registration_problem", lambda prereg=None: "§15 was withdrawn")
    with pytest.raises(U.UnitsError, match="A3′ is not registered in this checkout: §15 was withdrawn"):
        U.registered()
    monkeypatch.setattr(K, "registration_problem", lambda prereg=None: None)
    monkeypatch.setattr(K, "OPPONENTS_SHA256", "0" * 64)
    with pytest.raises(U.UnitsError, match="the registered list moved"):
        U.registered()


def test_the_rule_file_is_run_from_the_registrations_folder_and_never_restated():
    rule = U.rule()
    assert repo_path(U.RULE_FILE) == DIR / "a3prime" / "a3p_rule.py" and rule is U.rule()
    assert (rule["SIDES"], tuple(int(s) for s in rule["SEEDS"])) == (U.SIDES, U.SEEDS)
    assert f"`{Path(U.RULE_FILE).name}`" in (DIR / "PREREG.md").read_text()


# ------------------------------------------------------------------------------------------------ the targets
def test_a_c0_target_is_the_banked_final_at_the_lists_sha256_and_step(world):
    f = U.target("c0", 3502, models_dir=world.models)
    z = world.models / "rb_x35_c0_s3502" / "final_model.zip"
    assert f == U.Final("c0", 3502, "rb_x35_c0_s3502", str(z), sha256_file(z), C0_STEP + 3502) and f.tag == "c0s3502"
    z.write_bytes(b"moved")
    with pytest.raises(U.UnitsError, match=r"rb_x35_c0_s3502: final_model.zip has sha256 .* not the registered"):
        U.target("c0", 3502, models_dir=world.models)
    z.unlink()
    with pytest.raises(U.UnitsError, match="rb_x35_c0_s3502: no final_model.zip under"):
        U.target("c0", 3502, models_dir=world.models)


def test_an_a3p_target_is_the_forks_final_judged_by_its_own_record(world):
    forks = U.forks(models_dir=world.models)
    assert [(f.side, f.seed, f.run, f.step) for f in forks] == [
        ("a3p", s, f"rb_x35_a3p_s{s}", 300_000_170 + FORK_OVER + s) for s in U.SEEDS]
    assert all(f.sha256 == sha256_file(f.path) and f.path.endswith(f"{f.run}/final_model.zip") for f in forks)


@pytest.mark.parametrize("edit, why", [
    ({"step": 300_000_169}, r"final at 300,000,169 < 300,000,170"),
    ({"ent_coef": 0.0}, r"recorded ent_coef 0.0, not 0.05"),
    ({"magnet_kl_coef": 0.05}, r"recorded magnet_kl_coef 0.05, not 0"),
    ({"grad_accum_steps": 16}, r"is not the effective batch 65,536"),
    ({"pin_history": [{"git_hash": SIDE_PIN}]}, r"recorded pin\(s\) \['f4b25238def5'\], not only 9e97cad5709d"),
    ({"role": "exploiter"}, r"recorded lineage role 'exploiter', not 'fork'"),
    ({"parent": "f" * 64}, r"forked from a file with sha256 ffffffffffff, not the registered parent's 814823c514fb"),
    ({"fork_step": 300_000_170}, r"forked at 300000170, not at the parent's step 280,000,170"),
    ({"cli_seed": 3502}, r"recorded seed 3502, not 3501"),
    ({"final": False}, r"rb_x35_a3p_s3501: no final_model.zip under")])
def test_each_record_guard_of_a_fork_refuses_alone(world, edit, why):
    make_fork(world.models, 3501, world.doc, **edit)
    with pytest.raises(U.UnitsError, match=why) as exc:
        U.target("a3p", 3501, models_dir=world.models)
    assert "final_model.zip" in str(exc.value) or "§15.9" in str(exc.value) or "300,000,170" in str(exc.value)
    U.target("a3p", 3502, models_dir=world.models)                    # its siblings are not touched
    make_fork(world.models, 3501, world.doc)
    assert U.target("a3p", 3501, models_dir=world.models).seed == 3501


def test_one_refusal_names_every_problem_of_every_fork(world):
    make_fork(world.models, 3501, world.doc, ent_coef=0.0)
    make_fork(world.models, 3503, world.doc, final=False)
    with pytest.raises(U.UnitsError) as exc:
        U.forks(models_dir=world.models)
    assert "rb_x35_a3p_s3501: recorded ent_coef 0.0" in str(exc.value) and "rb_x35_a3p_s3503: no final" in str(exc.value)
    with pytest.raises(U.UnitsError, match="no run archive at"):
        U.models(world.tmp / "nowhere")
