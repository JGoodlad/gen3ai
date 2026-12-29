"""K10(a) THE RECIPE SURFACE — `main.train.recipe_surface`, and the surfaces that read it.

Every test here FAILS on a revert of the piece it names: the umbrella's recipe half, the typed
record, the fresh-argv refusal, the fresh / fork split, the restart routes and their refusal, the
mirror strip + exemption + agreement, the KL-controller pin, and the `--sync-config` carry-over.
"""
from __future__ import annotations

import ast
import contextlib
import copy
import dataclasses
import inspect
import io
import json
import pathlib
import types

import pytest

from agents.training import baselines
from main.train import recipe_surface as rs
from main.train.parser import build_parser


def _desugared(argv):
    from main.train.config import desugar_umbrella_flags
    ns = build_parser().parse_args(["--steps", "1", *argv])
    with contextlib.redirect_stdout(io.StringIO()):
        desugar_umbrella_flags(ns)
    return ns


# ------------------------------------------------------------------------------ the umbrella
def test_a_fresh_arch_production_argv_omitting_ent_coef_resolves_to_N0s_recipe():
    ns = _desugared(["--arch", "production"])
    assert ns.ent_coef == 0.05                      # parser default 0.02
    want = rs.production_recipe()
    for r in rs.ROWS:
        assert getattr(ns, r.dest) == want[r.dest], r.dest
    assert (ns.n_envs, ns.batch_size, ns.grad_accum_steps, ns.n_epochs, ns.lr) == (256, 2048, 32, 10, 3e-4)
    assert ns.clip_range_vf is None and ns.self_play is True and ns.critic == "winprob"
    assert ns.opp_intent_coef == 0.05 and ns.max_lr is None
    assert ns.recipe_source.startswith("production_config@")


def test_an_explicit_token_wins_even_when_it_equals_the_parser_default():
    ns = _desugared(["--arch", "production", "--ent-coef", "0.02", "--no-self-play"])
    assert ns.ent_coef == 0.02 and ns.self_play is False
    assert {"ent_coef", "self_play"} <= rs.typed_dests(ns)
    assert ns.n_envs == 256                         # the untyped rest still applied


def test_without_the_umbrella_nothing_is_applied():
    ns = _desugared([])
    assert ns.ent_coef == 0.02 and ns.n_envs == 32 and rs.typed_dests(ns) == frozenset()


# ------------------------------------------------------------------ the fresh / fork split
def test_E5s_five_epochs_live_only_in_the_fork_block_beside_its_frozen_lr():
    """E5 (5 epochs) was measured at a FROZEN 5.6e-5 fork LR. It is never paired with the fresh
    3e-4 — that pairing was never measured (Decision record)."""
    fresh, fork = rs.production_recipe(), rs.production_recipe(kind="fork")
    assert fresh["n_epochs"] == 10 and fresh["lr"] == 3e-4
    assert fork["n_epochs"] == 5 and fork["fork_lr"] == 5.6e-05 and fork["fork_lr_freeze"] is True
    raw = rs._raw_mirror()
    assert raw["recipe"]["fork"]["n_epochs"] == 5 and "fork_lr" not in raw["recipe"]["fresh"]


def test_the_kl_controller_record_is_what_the_trainer_constructs():
    """N0 ran `AdaptivePPOCallback` with its constructor defaults (no flag sets them); a change to
    those defaults must move the recipe record with it."""
    from agents.training.adaptive_lr_callback import AdaptivePPOCallback, TwoPhaseLRCallback
    kl = rs.kl_controller()
    for cls in (AdaptivePPOCallback, TwoPhaseLRCallback):
        sig = inspect.signature(cls.__init__).parameters
        for k in rs.KL_CONSTANTS:
            assert sig[k].default == kl[k], (cls.__name__, k)


# ------------------------------------------------------------------------------- the refusal
def _check(argv):
    from main.checkargs import check
    with contextlib.redirect_stdout(io.StringIO()), contextlib.redirect_stderr(io.StringIO()):
        return check(["--steps", "1", *argv])


def test_checkargs_refuses_a_fresh_argv_whose_untyped_recipe_differs():
    rep = _check(["--allow-nonproduction-arch"])["recipe"]
    assert rep.fresh and rep.refuses and rep.kind == "fresh"
    silent = {d.dest for d in rep.silent}
    assert {"n_envs", "batch_size", "grad_accum_steps", "n_epochs", "ent_coef", "clip_range_vf",
            "self_play", "opp_intent_coef"} <= silent
    # the bare-argv flip (deletion pass D2): its three reward values
    # now AGREE with the recipe untyped, so none of them is a silent difference any more
    # (the reward values and the discount are namespace constants since P11b — no recipe rows at all)
    assert not {"terminal_indicator", "victory_value", "draw_penalty", "gamma"} & {r.dest for r in rs.ROWS}
    assert any("--ent-coef" in line for line in rs.report_lines(rep))


def test_checkargs_main_exits_nonzero_on_recipe_drift_alone(capsys):
    from main.checkargs import main
    assert main(["--argv", "--steps 1 --arch production --clip-range-vf 0.5 --ent-coef 0.05"]) == 0
    assert main(["--argv", "--steps 1 --allow-nonproduction-arch"]) == 1
    assert "trains a recipe nobody chose" in capsys.readouterr().out


def test_a_typed_deviation_or_the_consent_flag_does_not_refuse():
    typed = _check(["--arch", "production", "--n-epochs", "2", "--ent-coef", "0.01"])["recipe"]
    assert {d.dest for d in typed.diffs} == {"n_epochs", "ent_coef"} and not typed.refuses
    allowed = _check(["--allow-nonproduction-arch", "--allow-nonproduction-recipe"])["recipe"]
    assert allowed.silent and not allowed.refuses


def test_the_production_umbrella_passes_clean():
    res = _check(["--arch", "production"])
    assert not res["recipe"].diffs and not res["recipe"].refuses


def test_a_fork_is_info_only_and_is_judged_against_the_fork_recipe(tmp_path):
    ckpt = tmp_path / "parent" / "checkpoints" / "c.zip"
    ckpt.parent.mkdir(parents=True)
    ckpt.write_bytes(b"")
    rep = _check(["--model", str(ckpt), "--fork-lr", "2.8e-05", "--fork-lr-freeze",
                  "--n-epochs", "10"])["recipe"]
    assert not rep.fresh and not rep.refuses and rep.kind == "fork"
    assert {"fork_lr", "n_epochs"} <= {d.dest for d in rep.diffs}


# ---------------------------------------------------------------------------- the restart path
_LAUNCH_CLI = {"ent_coef": 0.05, "n_envs": 48, "grad_accum_steps": 32, "n_epochs": 10,
               "min_lr": 1e-05, "max_lr": None, "anneal_lr_start_steps": None,
               "weight_decay": 1e-05, "clip_range": 0.15, "clip_range_vf": None, "self_play": True,
               # a PRE-break run's cli_args carries the deleted `beta_setvalued_coef`; it must never reach
               # the namespace (no recipe row, no flag: the X5 version break, config v144, part 2)
               "beta_setvalued_coef": 0.05, "opp_intent_coef": 0.05,
               # INERT on resume: deliberately DIFFERENT from the parser's, to prove they are
               # never written back (`gamma` is no recipe row any more — a PRE-P11b run's cli_args still
               # carries it, and it must never reach the namespace's constant)
               "lr": 9e-9, "batch_size": 7, "n_steps": 3, "gamma": 0.5}
_SAVED = types.SimpleNamespace(vf_coef=0.5)


def _run(tmp_path, original_command, cli_args):
    run = tmp_path / "run"
    (run / "checkpoints").mkdir(parents=True)
    (run / "checkpoints" / "c.zip").write_bytes(b"")
    meta = {"original_command": original_command}
    if cli_args is not None:
        meta["cli_args"] = cli_args
    (run / "metadata.json").write_text(json.dumps(meta))
    return run


def _restart_ns(run, *extra):
    return build_parser().parse_args(["--steps", "1", "--model", str(run / "checkpoints" / "c.zip"),
                                      "--run-dir", str(run), *extra])


def test_each_row_has_exactly_one_restart_route():
    fields = rs._model_version_fields()
    p = build_parser()
    route = {r.dest: rs.restart_route(r.dest, p.get_default(r.dest), fields) for r in rs.ROWS}
    assert {d for d, v in route.items() if v == "inert"} == {"batch_size", "n_steps"}
    assert {d for d, v in route.items() if v == "ceiling"} == {"lr"}       # restored, but it still bounds the controller
    assert "critic" not in route and route["move_belief_coef"] == "resume"     # the critic is no recipe row (P11b)
    assert route["policy_gae_lambda"] == "resume"
    assert route["vf_coef"] == "model_config"
    assert {route[d] for d in ("n_envs", "n_epochs", "ent_coef", "self_play")} \
        == {"cli_args"}
    assert "beta_setvalued_coef" not in route


def test_a_same_run_restart_resolves_every_untyped_row_by_its_route(tmp_path):
    run = _run(tmp_path, "launcher --steps 9 --arch production --run-name x", _LAUNCH_CLI)
    ns = _restart_ns(run, "--ent-coef", "0.03")
    got = {d: (v, s) for d, v, s in rs.inherit_recorded_recipe(ns, str(run), _SAVED)}
    assert ns.ent_coef == 0.03 and "ent_coef" not in got                 # typed wins
    assert got["n_envs"] == (48, "metadata.json:cli_args") and ns.n_epochs == 10
    assert ns.clip_range_vf is None and not hasattr(ns, "beta_setvalued_coef")
    # value-CHECKED recorded fields come from the CHECKPOINT, not cli_args:
    assert got["vf_coef"] == (0.5, "model_config.json")
    # INERT on resume — never written back, whatever cli_args says (and a pre-P11b `gamma` never reaches
    # the namespace's constant):
    assert (ns.lr, ns.batch_size, ns.n_steps, ns.gamma) == (3e-4, 4096, 2048, 1.0)
    assert not {"lr", "batch_size", "n_steps", "gamma"} & set(got)
    # recorded tri-state fields are the resume's own inheritance:
    assert ns.critic == "winprob" and ns.move_belief_coef is None      # a constant; the tri-state ones inherit
    rep = rs.report(ns, fresh=False, restart=True)
    assert rep.record_inherited and not rep.refuses and rep.kind == "fresh"


def _kl_controller(tmp_path, *extra):
    """The KL controller the trainer's own `build_callbacks` constructs for a `--model` launch, and the ceiling
    `model_build` clamps the restored rate (and a `--fork-lr` pin) to."""
    from main.train.callbacks import build_callbacks
    from main.train.config import resolve_config
    p = build_parser()
    args = p.parse_args(["--steps", "15000000", *extra])
    with contextlib.redirect_stdout(io.StringIO()):
        resolve_config(args, p)
    args.model = "models/parent/checkpoints/c.zip"          # set after the resolution, which would read the zip
    b = build_callbacks(args=args, model_dir=str(tmp_path / "run"), annealing_mode=False, _pool=None,
                        _fixed_opponents=None, _bot_weight_vec=None, OPPONENT_NAMES=(), _specialist_team_str=None,
                        _promote_threshold=0.6, _heuristic_floor=0.0, _sp_start_wr=0.5, _sp_full_wr=0.9)
    assert b.effective_max_lr == b.adaptive_ppo_callback.max_lr
    return b.adaptive_ppo_callback


def test_lr_is_not_inert_on_a_resume_it_sets_the_KL_ceiling(tmp_path, run_archive):
    """THE DEFECT (2026-12-28): the record called `--lr` INERT on a resume, but the KL controller's upper bound is
    2 x `args.lr`. The classification must say so exactly for the flags the controller really reads."""
    base = _kl_controller(tmp_path).max_lr
    assert base == pytest.approx(6e-4)
    assert _kl_controller(tmp_path, "--lr", "1e-4").max_lr == pytest.approx(2e-4)
    assert _kl_controller(tmp_path, "--lr", "1e-4", "--max-lr", "5e-4").max_lr == pytest.approx(5e-4)
    moves = {d for d, extra in {"lr": ("--lr", "1e-4"), "batch_size": ("--batch-size", "512"),
                                "n_steps": ("--n-steps", "512")}.items()
             if _kl_controller(tmp_path, *extra).max_lr != base}
    assert moves == rs.CEILING_ON_RESUME < rs.INERT_ON_RESUME
    with pytest.raises(SystemExit), contextlib.redirect_stdout(io.StringIO()):
        _kl_controller(tmp_path, "--lr", "1e-6")             # below --min-lr: a resume exits on it


def test_the_report_never_calls_an_untyped_lr_inert_on_a_resume(tmp_path):
    run = _run(tmp_path, "launcher --arch production", _LAUNCH_CLI)
    ns = _restart_ns(run)
    rs.inherit_recorded_recipe(ns, str(run), _SAVED)
    mirror = copy.deepcopy(rs._raw_mirror())
    mirror[baselines.RECIPE_BLOCK_KEY][rs.FRESH_KEY]["lr"] = 6e-4
    diffs = {d.dest: d for d in rs.diff_against_production(ns, mirror)}
    assert diffs["lr"].source == "ceiling" and "INERT" not in diffs["lr"].line() and "KL ceiling" in diffs["lr"].line()
    assert diffs["batch_size"].source == "inert" and "INERT" in diffs["batch_size"].line()
    text = "\n".join(rs.report_lines(rs.report(ns, fresh=False, restart=True)))
    assert "--lr still sets the KL controller's ceiling" in text


def test_no_always_current_doc_calls_lr_inert():
    """`--lr` ... inert, in one sentence, in any doc an agent reads as fact (root `CLAUDE.md`, the runbook, the SOPs)."""
    import re

    from claude_md_freshness_gate_test import always_current_docs
    docs = always_current_docs()
    assert len(docs) > 50 and any(d.name == "training_runbook.md" for d in docs)
    claim = re.compile(r"--lr\b(?!-)[^.;:]{0,120}?\binert", re.IGNORECASE)
    assert claim.search("`--lr` / `--batch-size` / `--n-steps` are inert on a resume"), "the scan is not vacuous"
    bad = [f"{d}: {m.group(0)}" for d in docs for m in claim.finditer(" ".join(d.read_text().split()))]
    assert not bad, bad


def test_a_missing_value_REFUSES_by_name_never_a_default(tmp_path):
    cli = dict(_LAUNCH_CLI)
    del cli["ent_coef"]
    run = _run(tmp_path / "a", "launcher --arch production", cli)
    with pytest.raises(rs.RecipeRecordError, match="--ent-coef"):
        rs.inherit_recorded_recipe(_restart_ns(run), str(run), _SAVED)
    no_cli = _run(tmp_path / "b", "launcher --arch production", None)
    with pytest.raises(rs.RecipeRecordError, match="--n-envs"):
        rs.inherit_recorded_recipe(_restart_ns(no_cli), str(no_cli), _SAVED)
    run_c = _run(tmp_path / "c", "launcher --arch production", _LAUNCH_CLI)
    with pytest.raises(rs.RecipeRecordError, match="--vf-coef"):
        rs.inherit_recorded_recipe(_restart_ns(run_c), str(run_c), None)
    # …and a typed value closes the gap it names
    ns = _restart_ns(run, "--ent-coef", "0.05")
    assert rs.inherit_recorded_recipe(ns, str(run), _SAVED)


def test_checkargs_reports_the_restart_refusal(tmp_path, capsys):
    from main.checkargs import main
    cli = dict(_LAUNCH_CLI)
    del cli["n_envs"]
    run = _run(tmp_path, "launcher --arch production", cli)
    (run / "model_config.json").write_text(json.dumps(baselines.production_config()))
    rc = main(["--argv", f"--steps 2 --model {run / 'checkpoints' / 'c.zip'} --run-dir {run}"])
    assert rc == 3 and "--n-envs" in capsys.readouterr().out


# ------------------------------------------- THE 2026-10-14 FORK-RECIPE GIGO: every --model launch inherits
#: A recorded 256-env SELF-PLAY parent — the end-state runs' shape (`rb_es_end2_s2001`: n_envs 256, K 32, ent 0.05,
#: self-play on). Every value differs from the parser default, so a fork that fell to the parser cannot pass.
_PARENT_CLI = {**_LAUNCH_CLI, "n_envs": 256, "rollout_target_samples": 98304, "trainee_slots": 1, "t2_lanes": 0,
               "t2_buckets": None}
#: A fork's own `original_command`: no `--arch` (a resume / fork never carries it).
_FORK_CMD = "launcher --model /x/parent/final_model.zip --fork-lr 0.00036 --steps 9 --run-name the_fork"


def _fork_ns(parent_run, *extra):
    """A fork argv: `--model` is the PARENT's checkpoint, and the run dir is elsewhere (none given)."""
    return build_parser().parse_args(["--steps", "1", "--model", str(parent_run / "checkpoints" / "c.zip"),
                                      "--fork-lr", "3.6e-4", *extra])


def test_a_FORK_restores_its_PARENTs_recorded_recipe_not_the_parsers(tmp_path):
    """THE DEFECT (Training Oct, 2026-10-14): a fork's untyped recipe knobs fell to the PARSER (n_envs 32, K 1, ent
    0.02, self-play off, …) — the parent's record was read only for a same-run restart of an `--arch production`
    run. Fails on revert (the old function returned [] for a fork)."""
    parent = _run(tmp_path, "launcher --steps 9 --run-name parent", _PARENT_CLI)   # NOT an --arch launch either
    ns = _fork_ns(parent)
    got = {d: (v, s) for d, v, s in rs.inherit_recorded_recipe(ns, str(tmp_path / "the_fork"), _SAVED)}
    assert (ns.n_envs, ns.self_play, ns.grad_accum_steps, ns.ent_coef) == (256, True, 32, 0.05)
    assert ns.rollout_target_samples == 98304 and ns.clip_range_vf is None and ns.n_epochs == 10
    assert got["n_envs"] == (256, "parent metadata.json:cli_args") and ns._recipe_record_role == "fork"
    assert got["vf_coef"] == (0.5, "model_config.json")
    # INERT on a resume (SB3 restores them from the zip) and the typed fork LR: untouched
    assert (ns.lr, ns.batch_size, ns.n_steps, ns.fork_lr) == (3e-4, 4096, 2048, 3.6e-4)
    assert not {"lr", "batch_size", "n_steps", "fork_lr"} & set(got)
    # the report judges a fork against recipe.fork, INFO only, and says where the knobs came from
    rep = rs.report(ns, fresh=False)
    assert rep.kind == "fork" and not rep.refuses and rep.record_role == "fork"
    assert not {"n_envs", "self_play", "grad_accum_steps", "ent_coef"} & {d.dest for d in rep.diffs}
    assert any("PARENT run's record" in line for line in rs.report_lines(rep))


def test_a_typed_knob_still_wins_on_a_fork_and_the_precision_stays_the_resumes_own(tmp_path):
    parent = _run(tmp_path, "launcher --steps 9", _PARENT_CLI)
    ns = _fork_ns(parent, "--n-envs", "64", "--no-self-play")
    got = {d for d, _v, _s in rs.inherit_recorded_recipe(ns, None, _SAVED)}
    assert (ns.n_envs, ns.self_play) == (64, False) and not {"n_envs", "self_play"} & got
    # `trunk_precision` is a recorded tri-state field (route `resume`): `_resolve` inherits it, never this
    assert "trunk_precision" not in got and ns.trunk_precision is None


def test_a_MANUAL_resume_of_a_fork_restores_the_forks_own_record(tmp_path):
    """The second shape of the defect: a same-run resume of a run launched WITHOUT `--arch` (a fork) used to get
    the parser's recipe too (the restart path keyed on the umbrella in `original_command`)."""
    fork = _run(tmp_path, _FORK_CMD, _PARENT_CLI)
    ns = _restart_ns(fork)
    got = {d: s for d, _v, s in rs.inherit_recorded_recipe(ns, str(fork), _SAVED)}
    assert (ns.n_envs, ns.self_play, ns.grad_accum_steps) == (256, True, 32)
    assert got["n_envs"] == "metadata.json:cli_args" and ns._recipe_record_role == "restart"
    assert rs.report(ns, fresh=False, restart=True).kind == "fresh"


def test_a_fork_of_a_checkpoint_with_NO_record_REFUSES_by_name(tmp_path):
    """No metadata.json (a bare zip, a foreign checkpoint): every cli_args-route knob is NAMED, never defaulted."""
    lone = tmp_path / "lone"
    (lone / "checkpoints").mkdir(parents=True)
    ns = _fork_ns(lone)
    with pytest.raises(rs.RecipeRecordError, match="--n-envs") as e:
        rs.inherit_recorded_recipe(ns, None, _SAVED)
    assert "--self-play" in str(e.value) and "--ent-coef" in str(e.value) and "PARENT" in str(e.value)
    # …and typing every one of them closes it (a typed value is a deliberate choice)
    typed = []
    for d in ("n_envs", "grad_accum_steps", "n_epochs", "min_lr", "weight_decay", "clip_range", "ent_coef"):
        typed += [rs._ROW[d].flag, str(_PARENT_CLI[d])]
    typed += ["--clip-range-vf", "none", "--self-play", "true", "--max-lr", "1e-3", "--anneal-lr-start-steps", "0",
              "--rollout-target-samples", "98304",           # the update size; T2's serving sizes are derived
              "--overlap-collect", "false",                  # no record at all: X14's row is named too
              "--adv-filter-fraction", "1.0"]                # ...and the advantage filter's
    assert [d for d, _v, _s in rs.inherit_recorded_recipe(_fork_ns(lone, *typed), None, _SAVED)] == ["vf_coef"]


def test_the_launcher_passes_the_restored_recipe_TYPED_so_a_PRE_FIX_child_trains_it(tmp_path):
    """A fork runs PINNED, by default to the checkpoint's own commit — a commit from BEFORE the fix, whose trainer
    resolves an untyped knob to the parser default. `materialize_recorded_recipe` writes the restored knobs into the
    child argv as TYPED tokens, so a plain parse (no inheritance at all: the pre-fix child) trains the parent's."""
    parent = _run(tmp_path, "launcher --steps 9", _PARENT_CLI)
    argv = ["--steps", "1", "--model", str(parent / "checkpoints" / "c.zip"), "--fork-lr", "3.6e-4",
            "--n-epochs", "5"]
    out, added = rs.materialize_recorded_recipe(argv, str(tmp_path / "the_fork"))
    assert out[:len(argv)] == argv
    child = build_parser().parse_args(out)                       # the pre-fix child: argv only
    assert (child.n_envs, child.self_play, child.grad_accum_steps, child.ent_coef) == (256, True, 32, 0.05)
    assert child.rollout_target_samples == 98304 and child.clip_range_vf is None
    assert child.n_epochs == 5                                   # typed: never overwritten
    assert {"n_envs", "self_play", "clip_range_vf"} <= rs.typed_dests(child)
    # INERT rows and the value-checked model_config row are never written; a None default is not spelled
    assert not {"lr", "batch_size", "n_steps", "vf_coef", "max_lr", "t2_buckets"} & {d for d, _v, _s in added}
    # a FRESH argv is untouched, and a fork with no record is refused before anything exists
    assert rs.materialize_recorded_recipe(["--steps", "1", "--arch", "production"], None) == (
        ["--steps", "1", "--arch", "production"], [])
    lone = tmp_path / "lone"
    (lone / "checkpoints").mkdir(parents=True)
    with pytest.raises(rs.RecipeRecordError, match="--n-envs"):
        rs.materialize_recorded_recipe(["--steps", "1", "--model", str(lone / "checkpoints" / "c.zip")], None)


def test_resolve_config_trains_a_FORK_on_its_PARENTs_recipe_end_to_end(tmp_path):
    """The child's own resolution, end to end (`resolve_config`), on a REAL recorded parent: a fresh
    `--arch production` run is saved, then FORKED with only `--model` + `--fork-lr` typed. Every non-INERT recipe
    row resolves to what the parent trained. Fails on revert (n_envs 32, self_play False, K 1, …)."""
    from main.train.derived_toggle_resume_test import _resolve, _run_dir, _saved_version
    fresh = _resolve(["--arch", "production", "--steps", "1000"])
    assert fresh.n_envs == 256 and fresh.self_play is True and fresh.grad_accum_steps == 32
    _run, ckpt = _run_dir(tmp_path, _saved_version(fresh),
                          cli_args=json.loads(json.dumps(vars(fresh), default=str)))
    forked = _resolve(["--model", ckpt, "--fork-lr", "3.6e-4", "--steps", "2000"])
    drift = {r.dest: (getattr(fresh, r.dest), getattr(forked, r.dest)) for r in rs.ROWS
             if r.dest not in rs.INERT_ON_RESUME and not rs._agree(getattr(fresh, r.dest), getattr(forked, r.dest))}
    assert not drift, f"a FORK trained a recipe its parent did not: {drift}"


def test_arch_production_is_still_refused_beside_model():
    from main.train.combination_checks import fresh_only_flags
    assert "--arch" in fresh_only_flags()


# ------------------------------------------------------------------------ the mirror and rows
def test_the_mirror_accessor_strips_the_block_and_the_validator_exempts_it():
    assert baselines.RECIPE_BLOCK_KEY not in baselines.production_config()
    assert set(baselines.production_recipe_block()) == {"fresh", "fork", "sizing"}
    b = baselines.get("production")
    raw = rs._raw_mirror()
    run_cfg = {k: v for k, v in raw.items() if k != baselines.RECIPE_BLOCK_KEY}
    for k, v in b.config_overrides.items():          # make the declared overrides DIFFER
        run_cfg[k] = "run-value" if not isinstance(v, bool) else (not v)
    assert baselines.compare_production(run_cfg, raw, b) == []
    # …and WITHOUT a declared migration, i.e. not by the migration's grace for key deltas:
    no_migration = dataclasses.replace(b, config_mirror_version=None)
    assert baselines.compare_production(run_cfg, raw, no_migration) == []


def test_the_live_mirror_validator_still_passes():
    findings = [f for f in baselines.validate(verify_sha=False)
                if f.name == "production" and f.level == "error"]
    assert not findings, findings


def test_every_row_names_a_real_parser_dest_and_flag():
    p = build_parser()
    by_dest: dict = {}
    for a in p._actions:
        by_dest.setdefault(a.dest, set()).update(a.option_strings)
    for r in rs.ALL_ROWS:
        assert r.flag in by_dest.get(r.dest, set()), r


def test_every_tri_state_unset_equals_what_resolve_config_fills():
    src = pathlib.Path(__file__).with_name("config.py").read_text()
    literals = {}
    for node in ast.walk(ast.parse(src)):
        if (isinstance(node, ast.Call) and getattr(node.func, "id", None) == "_resolve"
                and len(node.args) == 2 and isinstance(node.args[0], ast.Constant)):
            try:
                literals[node.args[0].value] = ast.literal_eval(node.args[1])
            except ValueError:
                pass
    p = build_parser()
    for r in rs.ALL_ROWS:
        if r.unset == rs.PARSER_DEFAULT:
            assert p.get_default(r.dest) is not None, f"{r.dest}: tri-state needs a declared unset"
        elif r.dest in literals:
            assert r.unset == literals[r.dest], r.dest


def test_block_defects_are_refused_by_name():
    raw = rs._raw_mirror()
    stray = copy.deepcopy(raw)
    stray["recipe"]["fresh"]["mystery_knob"] = 1
    with pytest.raises(rs.RecipeError, match="mystery_knob"):
        rs.production_recipe(stray)
    dropped = copy.deepcopy(raw)
    del dropped["recipe"]["fresh"]["ent_coef"]
    with pytest.raises(rs.RecipeError, match="ent_coef"):
        rs.production_recipe(dropped)
    clash = copy.deepcopy(raw)
    clash["recipe"]["fresh"]["vf_coef"] = 1.5
    with pytest.raises(rs.RecipeError, match="vf_coef"):
        rs.production_recipe(clash)
    fork = copy.deepcopy(raw)
    fork["recipe"]["fork"]["ent_coef"] = 0.01
    with pytest.raises(rs.RecipeError, match="recipe.fork"):
        rs.production_recipe(fork)


def test_the_arch_block_no_longer_lists_recipe_knobs_as_unapplied():
    from main.train.arch_surface import unapplied_production_keys
    flags = {f for f, _ in unapplied_production_keys()}
    assert not flags & {r.flag for r in rs.ROWS}


def test_sync_config_carries_the_recipe_block_over(tmp_path, monkeypatch):
    from agents.model import delivery_graph
    mirror = tmp_path / "production_config.json"
    mirror.write_text(json.dumps({"recipe": {"fresh": {"n_envs": 48}}, "total_dim": 1}))
    run_cfg = tmp_path / "model_config.json"
    run_cfg.write_text(json.dumps({"arch_signature": "s", "config_version": 1, "total_dim": 2}))
    monkeypatch.setattr(delivery_graph, "_DEFAULT_CONFIG", str(mirror))

    class _Stop(Exception):
        pass

    def _stop(*_a, **_k):
        raise _Stop

    monkeypatch.setattr(delivery_graph, "build_graph", _stop)
    with contextlib.redirect_stdout(io.StringIO()), pytest.raises(_Stop):
        delivery_graph.main(["--sync-config", str(run_cfg)])
    out = json.loads(mirror.read_text())
    assert out["recipe"] == {"fresh": {"n_envs": 48}} and out["total_dim"] == 2


# ------------------------------------------------ end to end, on cutover-prep's restart mechanism
def test_a_launcher_restart_of_a_fresh_arch_production_run_keeps_the_whole_recipe(tmp_path, capsys):
    """fresh `--arch production` (NO recipe token typed) → save → the launcher's OWN restart argv
    (`resume_child_args`, which strips `--arch`) → `resolve_config`. Every non-INERT recipe row comes
    back as launched: the recorded ones through the resume's inheritance (`_resolve`, cutover-prep's
    v125 `opp_intent_coef` included), the rest through `inherit_recorded_recipe`, each announced."""
    from main.launcher.checkpoint import resume_child_args
    from main.train.derived_toggle_resume_test import _resolve, _run_dir, _saved_version

    argv = ["--arch", "production", "--steps", "1000"]
    fresh = _resolve(argv)
    saved = _saved_version(fresh)
    run, ckpt = _run_dir(tmp_path, saved, cli_args=json.loads(json.dumps(vars(fresh), default=str)))
    meta = pathlib.Path(run) / "metadata.json"
    meta.write_text(json.dumps({**json.loads(meta.read_text()),
                                "original_command": "launcher " + " ".join(argv)}))
    restart_argv, stripped = resume_child_args(list(argv), ckpt, run)
    assert stripped and "--arch" not in restart_argv
    capsys.readouterr()
    restarted = _resolve(restart_argv)
    drift = {r.dest: (getattr(fresh, r.dest), getattr(restarted, r.dest)) for r in rs.ROWS
             if r.dest not in rs.INERT_ON_RESUME
             and not rs._agree(getattr(fresh, r.dest), getattr(restarted, r.dest))}
    assert not drift, f"a launcher restart changed what the recipe set: {drift}"
    out = capsys.readouterr().out
    assert "ent_coef=0.05 from metadata.json:cli_args" in out
    assert "vf_coef=0.5 from model_config.json" in out
    # a recorded field is the resume's own inheritance (cutover-prep's v125 route), never ours:
    assert "opp_intent_coef=" not in out and "critic=" not in out
    assert restarted.opp_intent_coef == 0.05


# ------------------------------------------------------------ the bf16 trunk (ADOPTED 2026-10-14)
def test_arch_production_applies_the_bf16_trunk_and_a_typed_fp32_is_the_opt_out():
    """The bf16 strength A/B PASSED, so `recipe.fresh.trunk_precision` is `bf16`: `--arch production` writes it,
    a typed `--trunk-precision fp32` wins (and is recorded as TYPED), and with no umbrella the flag stays unset
    (it resolves to fp32 — the recipe surface is what refuses that on a fresh run)."""
    assert rs.production_recipe()["trunk_precision"] == "bf16"
    ns = _desugared(["--arch", "production"])
    assert ns.trunk_precision == "bf16" and "trunk_precision" not in rs.typed_dests(ns)
    opt_out = _desugared(["--arch", "production", "--trunk-precision", "fp32"])
    assert opt_out.trunk_precision == "fp32" and "trunk_precision" in rs.typed_dests(opt_out)
    assert _desugared([]).trunk_precision is None


def test_the_report_prints_the_resolved_trunk_precision_and_refuses_it_untyped():
    clean = _check(["--arch", "production"])["recipe"]
    assert clean.trunk_precision == "bf16" and not clean.diffs and not clean.refuses
    assert any(line.strip().startswith("trunk       : bf16") for line in rs.report_lines(clean))
    typed = _check(["--arch", "production", "--trunk-precision", "fp32"])["recipe"]
    assert [(d.dest, d.source, d.resolved, d.production) for d in typed.diffs] \
        == [("trunk_precision", "argv", "fp32", "bf16")] and not typed.refuses
    assert typed.trunk_precision == "fp32"
    bare = _check(["--allow-nonproduction-arch"])["recipe"]
    assert "trunk_precision" in {d.dest for d in bare.silent} and bare.refuses
    assert any("--trunk-precision" in line for line in rs.report_lines(bare))


def test_a_fork_keeps_its_parents_precision_and_the_report_says_so():
    """DECIDED 2026-10-14: `recipe.fork` carries no precision row — a fork INHERITS (the A/B measured fresh runs, not a
    mid-lineage switch). An fp32 parent's fork therefore reads `fp32 (inherited)` against production's bf16: INFO only."""
    assert "trunk_precision" not in rs.recipe_blocks()[1]
    assert "trunk_precision" in {r.dest for r in rs.FRESH_ROWS} and "trunk_precision" not in rs.FORK_OVERRIDES
    ns = build_parser().parse_args(["--steps", "1"])
    ns.trunk_precision = "fp32"                      # what `_resolve` fills from an fp32 parent's model_config.json
    inherited = frozenset({"trunk_precision"})
    diffs = {d.dest: d for d in rs.diff_against_production(ns, kind="fork", inherited=inherited)}
    assert diffs["trunk_precision"].source == "inherited" and diffs["trunk_precision"].production == "bf16"
    rep = rs.report(ns, fresh=False, inherited=inherited)
    assert rep.kind == "fork" and not rep.refuses and rep.trunk_precision == "fp32"
    assert any("KEEPS its parent's recorded precision" in line for line in rs.report_lines(rep))
    ns.trunk_precision = "bf16"                      # a bf16 parent's fork matches production: no diff at all
    assert "trunk_precision" not in {d.dest for d in rs.diff_against_production(ns, kind="fork")}


def test_a_same_run_restart_leaves_the_precision_to_the_resume_s_own_inheritance(tmp_path):
    """`trunk_precision` is a recorded tri-state field (route `resume`), so a restart never re-applies the recipe's bf16
    over a pre-adoption fp32 run: `_resolve` inherits the recorded value."""
    p = build_parser()
    assert rs.restart_route("trunk_precision", p.get_default("trunk_precision"), rs._model_version_fields()) == "resume"
    run = _run(tmp_path, "launcher --steps 9 --arch production --run-name x", _LAUNCH_CLI)
    ns = _restart_ns(run)
    got = {d for d, _v, _s in rs.inherit_recorded_recipe(ns, str(run), _SAVED)}
    assert "trunk_precision" not in got and ns.trunk_precision is None


# ------------------------------------------------------------- X14 `--overlap-collect` is a recorded row (C-2)
def test_overlap_collect_is_a_cli_args_row_and_arch_production_writes_it_off():
    """Core review 2026-10-20 C-2: the flag changes the objective (stale rows, decoupled PPO) but was no row. Fails on
    revert (no row: `checkargs` never shows it and a resume / fork never inherits it)."""
    fields = rs._model_version_fields()
    assert rs.restart_route("overlap_collect", build_parser().get_default("overlap_collect"), fields) == "cli_args"
    assert rs.production_recipe()["overlap_collect"] is False
    ns = _desugared(["--arch", "production"])
    assert ns.overlap_collect is False and "overlap_collect" not in rs.typed_dests(ns)
    on = _check(["--arch", "production", "--overlap-collect"])["recipe"]          # the X14 arm: its lever, INFO
    assert [(d.dest, d.source, d.resolved, d.production) for d in on.diffs] \
        == [("overlap_collect", "argv", True, False)] and not on.refuses
    assert any("overlap_collect" in line and "TYPED" in line for line in rs.report_lines(on))   # checkargs shows it


def test_a_fork_or_resume_of_an_overlap_arm_inherits_it_and_a_pre_flag_parent_trains_off(tmp_path):
    """C-2: a fork of an ON arm (and a manual resume of one) keeps `--overlap-collect` from the record — restored in
    the child's own resolution AND written TYPED into the argv by the launcher; a parent from BEFORE the flag (its
    cli_args lack the key) trained OFF: nothing is refused, nothing is written (a child pinned before X14 would not
    parse the flag), and the untyped flag resolves OFF. Fails on revert."""
    on_parent = _run(tmp_path / "on", "launcher --steps 9", {**_PARENT_CLI, "overlap_collect": True})
    ns = _fork_ns(on_parent)
    got = {d: (v, s) for d, v, s in rs.inherit_recorded_recipe(ns, str(tmp_path / "the_fork"), _SAVED)}
    assert ns.overlap_collect is True and got["overlap_collect"] == (True, "parent metadata.json:cli_args")
    resumed = _restart_ns(on_parent)
    rs.inherit_recorded_recipe(resumed, str(on_parent), _SAVED)
    assert resumed.overlap_collect is True
    argv = ["--steps", "1", "--model", str(on_parent / "checkpoints" / "c.zip"), "--fork-lr", "3.6e-4"]
    out, added = rs.materialize_recorded_recipe(argv, str(tmp_path / "the_fork"))
    assert ("overlap_collect", True, "parent metadata.json:cli_args") in added
    assert build_parser().parse_args(out).overlap_collect is True
    typed_off = _fork_ns(on_parent, "--no-overlap-collect")                       # a typed choice still wins
    rs.inherit_recorded_recipe(typed_off, None, _SAVED)
    assert typed_off.overlap_collect is False

    pre = _run(tmp_path / "pre", "launcher --steps 9", _PARENT_CLI)               # no `overlap_collect` key
    ns = _fork_ns(pre)
    got = {d for d, _v, _s in rs.inherit_recorded_recipe(ns, None, _SAVED)}
    assert "overlap_collect" not in got and ns.overlap_collect is None
    out, added = rs.materialize_recorded_recipe(
        ["--steps", "1", "--model", str(pre / "checkpoints" / "c.zip"), "--fork-lr", "3.6e-4"], None)
    assert "--overlap-collect" not in out and "overlap_collect" not in {d for d, _v, _s in added}
    from main.train.rust_env_setup import resolve_env_core_args
    resolve_env_core_args(ns)
    assert ns.overlap_collect is False


# ------------------------------------------------- the advantage filter's `--adv-filter-fraction` is a recorded row
def test_adv_filter_fraction_is_a_cli_args_row_and_arch_production_writes_it_off():
    """gen3_adv_filter_v1: the flag changes which rows an update trains on. Fails on revert (no row: `checkargs` never
    shows it and a resume / fork never inherits it)."""
    fields = rs._model_version_fields()
    assert rs.restart_route("adv_filter_fraction", build_parser().get_default("adv_filter_fraction"), fields) == "cli_args"
    assert rs.production_recipe()["adv_filter_fraction"] == 1.0
    ns = _desugared(["--arch", "production"])
    assert ns.adv_filter_fraction == 1.0 and "adv_filter_fraction" not in rs.typed_dests(ns)
    on = _check(["--arch", "production", "--adv-filter-fraction", "0.25", "--grad-accum-steps", "12"])["recipe"]
    assert sorted((d.dest, d.source, d.resolved, d.production) for d in on.diffs) \
        == [("adv_filter_fraction", "argv", 0.25, 1.0), ("grad_accum_steps", "argv", 12, 32)] and not on.refuses
    assert any("adv_filter_fraction" in line and "TYPED" in line for line in rs.report_lines(on))


def test_a_fork_of_a_filtered_arm_inherits_the_fraction_and_a_pre_flag_parent_trains_every_row(tmp_path):
    """A fork of a filtered arm (and a manual resume of one) keeps the fraction from the record, restored in the
    child's own resolution AND written TYPED into the argv by the launcher; a parent from BEFORE the flag trained
    every row: nothing is refused, nothing is written, and the untyped flag stays 1.0. Fails on revert."""
    on_parent = _run(tmp_path / "on", "launcher --steps 9", {**_PARENT_CLI, "adv_filter_fraction": 0.25})
    ns = _fork_ns(on_parent)
    got = {d: (v, s) for d, v, s in rs.inherit_recorded_recipe(ns, str(tmp_path / "the_fork"), _SAVED)}
    assert ns.adv_filter_fraction == 0.25 and got["adv_filter_fraction"] == (0.25, "parent metadata.json:cli_args")
    resumed = _restart_ns(on_parent)
    rs.inherit_recorded_recipe(resumed, str(on_parent), _SAVED)
    assert resumed.adv_filter_fraction == 0.25
    argv = ["--steps", "1", "--model", str(on_parent / "checkpoints" / "c.zip"), "--fork-lr", "3.6e-4"]
    out, added = rs.materialize_recorded_recipe(argv, str(tmp_path / "the_fork"))
    assert ("adv_filter_fraction", 0.25, "parent metadata.json:cli_args") in added
    assert build_parser().parse_args(out).adv_filter_fraction == 0.25
    typed_off = _fork_ns(on_parent, "--adv-filter-fraction", "1.0")              # a typed choice still wins
    rs.inherit_recorded_recipe(typed_off, None, _SAVED)
    assert typed_off.adv_filter_fraction == 1.0

    pre = _run(tmp_path / "pre", "launcher --steps 9", _PARENT_CLI)               # no `adv_filter_fraction` key
    ns = _fork_ns(pre)
    got_pre = {d for d, _v, _s in rs.inherit_recorded_recipe(ns, None, _SAVED)}
    assert "adv_filter_fraction" not in got_pre and ns.adv_filter_fraction == 1.0
    out, added = rs.materialize_recorded_recipe(
        ["--steps", "1", "--model", str(pre / "checkpoints" / "c.zip"), "--fork-lr", "3.6e-4"], None)
    assert "--adv-filter-fraction" not in out and "adv_filter_fraction" not in {d for d, _v, _s in added}


# ------------------------------------------------- the fork arm's `--fork-fraction` is a recorded row (C-2 residual)
def test_fork_fraction_is_a_resume_route_row_and_a_fork_arm_run_s_fork_inherits_it(tmp_path):
    """The residual of core review 2026-10-20 C-2. `--fork-fraction` changes the OBJECTIVE (branch rows in the PPO
    buffer) and was no row, so `checkargs` never showed it. It is ALSO a recorded v120 `ModelVersion` field, so its route
    is `resume` (`_resolve` restores it on a restart, a fork, a fork's resume): no `cli_args` restore, no materialized
    token. Fails on revert (no row: nothing below holds)."""
    from main.train.config import inherit_saved_flag
    p = build_parser()
    assert rs.production_recipe()["fork_fraction"] == 0.0 and "fork_fraction" in {r.dest for r in rs.FRESH_ROWS}
    assert rs.restart_route("fork_fraction", p.get_default("fork_fraction"), rs._model_version_fields()) == "resume"
    ns = _desugared(["--arch", "production"])
    assert ns.fork_fraction == 0.0 and "fork_fraction" not in rs.typed_dests(ns)
    arm = _check(["--arch", "production", "--fork-fraction", "0.02"])["recipe"]              # the arm's lever: INFO
    assert [(d.dest, d.source, d.resolved, d.production) for d in arm.diffs] \
        == [("fork_fraction", "argv", 0.02, 0.0)] and not arm.refuses
    assert any("fork_fraction" in line and "TYPED" in line for line in rs.report_lines(arm))      # checkargs shows it

    # a fork (or a resume) of a fork-arm run keeps the fraction from the parent's model_config.json - and the recipe
    # record path neither re-applies the row nor writes a token for it
    parent = _run(tmp_path, "launcher --steps 9 --run-name parent", _PARENT_CLI)
    fork = _fork_ns(parent)
    got = {d for d, _v, _s in rs.inherit_recorded_recipe(fork, None, _SAVED)}
    assert "fork_fraction" not in got and fork.fork_fraction is None
    assert inherit_saved_flag(fork, types.SimpleNamespace(fork_fraction=0.02), "fork_fraction", 0.0) is True
    assert fork.fork_fraction == 0.02
    out, added = rs.materialize_recorded_recipe(
        ["--steps", "1", "--model", str(parent / "checkpoints" / "c.zip"), "--fork-lr", "3.6e-4"], None)
    assert "--fork-fraction" not in out and "fork_fraction" not in {d for d, _v, _s in added}
    diffs = {d.dest: d for d in rs.diff_against_production(fork, kind="fork", inherited=frozenset({"fork_fraction"}))}
    assert diffs["fork_fraction"].source == "inherited" and diffs["fork_fraction"].production == 0.0
    # a parent from before the flag has no such field: the registry default, neither refused nor injected
    old = _fork_ns(parent)
    assert inherit_saved_flag(old, types.SimpleNamespace(), "fork_fraction", 0.0) is False and old.fork_fraction == 0.0
    assert "fork_fraction" not in {d.dest for d in rs.diff_against_production(old, kind="fork")}


# ------------------------------------------------- the trailing magnet's `--magnet-kl-coef` is a recorded row (CE-3d)
def test_magnet_kl_coef_is_a_resume_route_row_and_a_magnet_run_s_fork_inherits_it(tmp_path):
    """`--magnet-kl-coef` changes the OBJECTIVE (a reverse-KL term toward a frozen copy of the policy). Like
    `--fork-fraction` it is a recorded `ModelVersion` field (v170), so its route is `resume`; the row exists so that
    `checkargs` shows the resolved coefficient and a magnet arm reads INFO against production's 0. Fails on revert (no
    row: `checkargs --magnet-kl-coef 0.05` prints nothing about the lever)."""
    from main.train.config import inherit_saved_flag
    p = build_parser()
    assert rs.production_recipe()["magnet_kl_coef"] == 0.0 and "magnet_kl_coef" in {r.dest for r in rs.FRESH_ROWS}
    assert rs.restart_route("magnet_kl_coef", p.get_default("magnet_kl_coef"), rs._model_version_fields()) == "resume"
    ns = _desugared(["--arch", "production"])
    assert ns.magnet_kl_coef == 0.0 and "magnet_kl_coef" not in rs.typed_dests(ns)
    arm = _check(["--arch", "production", "--magnet-kl-coef", "0.05"])["recipe"]             # the arm's lever: INFO
    assert [(d.dest, d.source, d.resolved, d.production) for d in arm.diffs] \
        == [("magnet_kl_coef", "argv", 0.05, 0.0)] and not arm.refuses
    assert any("magnet_kl_coef" in line and "TYPED" in line for line in rs.report_lines(arm))     # checkargs shows it

    # a fork (or a resume) of a magnet run keeps the coefficient from the parent's model_config.json; the recipe record
    # path neither re-applies the row nor writes a token for it (a child pinned before the flag would not parse it)
    parent = _run(tmp_path, "launcher --steps 9 --run-name parent", _PARENT_CLI)
    fork = _fork_ns(parent)
    got = {d for d, _v, _s in rs.inherit_recorded_recipe(fork, None, _SAVED)}
    assert "magnet_kl_coef" not in got and fork.magnet_kl_coef is None
    assert inherit_saved_flag(fork, types.SimpleNamespace(magnet_kl_coef=0.05), "magnet_kl_coef", 0.0) is True
    assert fork.magnet_kl_coef == 0.05
    out, added = rs.materialize_recorded_recipe(
        ["--steps", "1", "--model", str(parent / "checkpoints" / "c.zip"), "--fork-lr", "3.6e-4"], None)
    assert "--magnet-kl-coef" not in out and "magnet_kl_coef" not in {d for d, _v, _s in added}
    diffs = {d.dest: d for d in rs.diff_against_production(fork, kind="fork", inherited=frozenset({"magnet_kl_coef"}))}
    assert diffs["magnet_kl_coef"].source == "inherited" and diffs["magnet_kl_coef"].production == 0.0
    # a parent from before the flag has no such field: OFF, neither refused nor injected
    old = _fork_ns(parent)
    assert inherit_saved_flag(old, types.SimpleNamespace(), "magnet_kl_coef", 0.0) is False and old.magnet_kl_coef == 0.0
    assert "magnet_kl_coef" not in {d.dest for d in rs.diff_against_production(old, kind="fork")}
