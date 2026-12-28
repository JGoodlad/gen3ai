"""What a ``--model`` resume does to ``cli_args`` (``main.b1.resumed``) and how the fresh-cell guard judges a resumed run.

The run under test is PLAIN-1's registered cell: its argv is resolved by the trainer's own parser and ``resolve_config``,
saved as a launch saves it, RESUMED by the kit's phase-2 command through the launcher's and the trainer's own resolvers,
and the record that resume leaves is what the guard reads. Nothing about a resume is typed here by hand, except the
measured record of the real runs. No training step runs.
"""
import dataclasses
import json
from pathlib import Path
from types import SimpleNamespace
from typing import Any, Callable, Dict, List, Tuple

import pytest

from main.b1 import arms as A
from main.b1 import fresh as F
from main.b1 import fresh_rule as FR
from main.b1 import resume_check as RC
from main.b1 import resumed as R
from main.b1.fresh_test import _stub_k9b
from utils.paths import repo_path

ARM = "designs/research_state/measurements/plain1_2026-12-24/fresh_arm_plain1.json"
OWN = {"model", "run_dir", "run_name", "steps"}
#: MEASURED 2026-12-28 on the real runs, the pin's resolver on each ``original_command`` against its ``cli_args``: the keys
#: ``rb_plain1_s5301``-``s5303`` differ in after phase 2, beyond a run's own (``rb_b1w_*``'s are these less ``damage_matrices``;
#: ``rb_b1c_*``'s also less the consent and with ``unified_*``). In all 21 runs read (B1, Q5-N, Q6-N, PLAIN-1), ``model_config.json`` equalled
#: the resolved argv on every recorded field.
MEASURED = {"allow_nonproduction_arch", "arch", "batch_size", "damage_matrices", "eval_mirrored_pairs_source",
            "eval_sentinel_greedy_source", "n_steps", "promote_threshold_source", "promotion_sprt_source"}


def _json(v: Any) -> Any:
    return json.loads(json.dumps(v, default=str))


class Cell:
    """PLAIN-1's first registered run: the lever check, the fresh namespace, and the namespace its resume resolves to."""

    def __init__(self, root: Path, spec: F.ArmSpec) -> None:
        from main.train.fork_arch import resume_model_version

        self.spec, self.run = spec, spec.fresh[0]
        self.lc = F.lever_check(spec, F.in_process_resolver)
        self.argv = F.fresh_argv(spec, self.run, A.PHASE_STEPS[0])
        self.fresh: Dict[str, Any] = _json(A.resolved_namespace(self.argv))
        self.config = _json(dataclasses.asdict(resume_model_version(SimpleNamespace(**A.resolved_namespace(self.argv)))))
        d = root / self.run.run
        d.mkdir(parents=True)
        (d / "final_model.zip").write_bytes(b"")
        (d / "model_config.json").write_text(json.dumps(self.config))
        (d / "metadata.json").write_text(json.dumps({"cli_args": self.fresh}))
        typed = F.resume_argv(spec, self.run)
        typed[typed.index("--model") + 1] = str(d / "final_model.zip")
        child, _dir = RC.phase2_child_argv(typed)
        self.resumed: Dict[str, Any] = _json(RC.child_namespace(child))
        self.shape = {k: self.fresh[k] for k in R.TRUE_KEYS}

    def write(self, models: Path, cli: Dict[str, Any], edit: Callable[[Dict[str, Any], Dict[str, Any]], Any]) -> Path:
        d = models / self.run.run
        (d / "checkpoints").mkdir(parents=True)
        history = [{"git_hash": self.spec.pin, "first_step": 0, "last_step": 100_050_000}]
        md: Dict[str, Any] = {
            "cli_args": dict(cli), "original_command": " ".join(["/x/src/main/launcher/__main__.py", *self.argv]),
            "ent_coef": 0.0125, "pin_history": history, "lineage": {"role": "fresh", "fork_parent": None},
            "torch_version": "2.8.0+cu126", "init_num_threads": 8, **self.shape}
        mc = dict(self.config)
        edit(md, mc)
        (d / "metadata.json").write_text(json.dumps(md))
        if mc:
            (d / "model_config.json").write_text(json.dumps(mc))
        z = d / "checkpoints" / "checkpoint_100000044_steps.zip"
        z.write_bytes(b"x")
        z.with_suffix(".json").write_text(json.dumps({"num_timesteps": 100_000_044, "ent_coef": 0.0125,
                                                      "git_hash": self.spec.pin, "pin_history": history}))
        return d

    def judge(self, models: Path, cli: Dict[str, Any],
              edit: Callable[[Dict[str, Any], Dict[str, Any]], Any] = lambda md, mc: None) -> List[str]:
        d = self.write(models, cli, edit)
        return F.default_guard(self.spec, self.lc, _stub_k9b)(FR.FRESH, d, self.run, 100_000_000)[0]


@pytest.fixture(scope="module")
def plain(tmp_path_factory: pytest.TempPathFactory) -> Cell:
    return Cell(tmp_path_factory.mktemp("plain"), F.load_arm(repo_path(ARM)))


# ------------------------------------------------------------------------------------------- the derived set
def test_every_key_the_phase_two_resume_rewrites_is_derived_and_every_other_is_carried(plain):
    """The launcher's and the trainer's own resume of a plain run: what moved is the derived set's, nothing else."""
    moved = {k for k in {*plain.fresh, *plain.resumed} if plain.fresh.get(k) != plain.resumed.get(k)} - OWN
    assert moved == MEASURED, "the trainer resumes another way than the real runs did"
    assert moved <= set(R.rewrites())
    assert all(R.resume_value(R.rewrites()[k], plain.resumed[k]) for k in moved)
    assert R.process_kind(plain.resumed) == "resume" and R.process_kind(plain.fresh) == "fresh"


def test_the_kinds_of_the_derived_set_and_the_flags_no_record_stands_for():
    by: Dict[str, set] = {}
    for k, kind in R.rewrites().items():
        by.setdefault(kind, set()).add(k)
    assert by[R.UMBRELLA] == {"arch", "damage_matrices", "unified_damage", "unified_moves"}
    assert by[R.SHAPE] == {"batch_size", "n_steps"} == set(R.TRUE_KEYS)
    assert "allow_nonproduction_arch" in by[R.CONSENT] and all(k.startswith("allow_") or k.endswith("_consent")
                                                              for k in by[R.CONSENT])
    assert {"promote_threshold_source", "eval_mirrored_pairs_source"} <= by[R.LABEL]
    from main.train.launch_flags import INHERITED_DESTS, OWN_ROUTE

    assert not set(R.rewrites()) & (set(INHERITED_DESTS) | set(OWN_ROUTE)), "a key a resume carries is never excused"
    assert "arch_source" not in by[R.LABEL] and "recipe_source" not in by[R.LABEL], "a restart keeps both tags"
    assert "ceiling" in (R.dropped_reason("lr") or "") and "a resume does not carry it" in (R.dropped_reason("device_batch") or "")
    assert R.dropped_reason("d_model") is None and R.dropped_reason("damage_matrices") is None
    assert set(RC.CLI_ARGS_VOLATILE) <= set(R.rewrites()) | OWN, "the smoke's list names a key the trainer does not rewrite"


# --------------------------------------------------------------------------------------------- the guard
def test_a_resumed_plain_run_is_judged_on_what_the_rewritten_flags_stand_for(plain, tmp_path):
    """The PLAIN-1 fault: refused at 100M on ``allow_nonproduction_arch`` False and ``damage_matrices`` None alone."""
    assert (plain.resumed["allow_nonproduction_arch"], plain.resumed["damage_matrices"]) == (False, None)
    want = plain.lc["expected"][plain.run.run]
    assert (want["allow_nonproduction_arch"], want["damage_matrices"]) == (True, "off")
    assert plain.judge(tmp_path / "resumed", plain.resumed) == []
    assert plain.judge(tmp_path / "fresh", plain.fresh) == []


Edit = Callable[[Dict[str, Any], Dict[str, Any]], Any]
WRONG: List[Tuple[Edit, str]] = [
    (lambda md, mc: mc.update(damage_matrices_outgoing=True), "model_config.json damage_matrices_outgoing True is not its argv's False"),
    (lambda md, mc: mc.pop("damage_matrices_incoming"), "model_config.json has no damage_matrices_incoming"),
    (lambda md, mc: mc.clear(), "model_config.json cannot be read"),
    (lambda md, mc: mc.update(trunk_layers=4), "model_config.json trunk_layers 4 is not its argv's 3"),   # NOT a declared key
    (lambda md, mc: md["cli_args"].update(d_model=128), "cli_args.d_model 128 is not its argv's 256"),
    (lambda md, mc: md["cli_args"].update(damage_op=True), "cli_args.damage_op True is not its argv's False"),
    (lambda md, mc: md["cli_args"].update(damage_matrices="both"), "cli_args.damage_matrices 'both' was typed on the resume"),
    (lambda md, mc: md.update(original_command=md["original_command"].replace(" --allow-nonproduction-arch", "")),
     "original_command does not carry --allow-nonproduction-arch"),
    (lambda md, mc: md.update(original_command=md["original_command"].replace(" --damage-matrices off", "")),
     "original_command is not the registered argv"),
]


@pytest.mark.parametrize("edit,why", WRONG)
def test_a_resumed_run_with_a_really_different_architecture_or_lever_is_refused(plain, tmp_path, edit, why):
    probs = plain.judge(tmp_path, plain.resumed, edit)
    assert any(why in p for p in probs), probs


def test_a_fresh_or_restarted_process_is_still_held_to_every_flag_in_its_cli_args(plain, tmp_path):
    """The excuse is the resume's alone: the same two values in a process that typed its argv are a wrong launch."""
    restarted = {**plain.fresh, "model": "/m/x/final_model_interrupted.zip", "run_dir": "/m/x"}
    assert R.process_kind(restarted) == "restart" and plain.judge(tmp_path / "ok", restarted) == []
    for name, cli in (("fresh", plain.fresh), ("restart", restarted)):
        for key, value in (("allow_nonproduction_arch", False), ("damage_matrices", None)):
            probs = plain.judge(tmp_path / name / key, {**cli, key: value})
            assert probs == [f"cli_args.{key} {value!r} is not its argv's {plain.lc['expected'][plain.run.run][key]!r} at the pin"]
        assert plain.judge(tmp_path / name / "mc", cli, lambda md, mc: mc.update(damage_op=True))


def test_a_resumed_run_given_no_recorded_fields_is_refused(plain, tmp_path):
    d = plain.write(tmp_path, plain.resumed, lambda md, mc: None)
    probs, _ = F.check_cell_run(d, plain.run, pin=plain.spec.pin, step=100_000_000, argvs=[plain.argv],
                                expected=plain.lc["expected"][plain.run.run], k9b=_stub_k9b)
    assert probs == ["its last process is a resume and no recorded fields were given: its architecture is unshown"]


# ------------------------------------------------------------------------------ the other keys of the class
RESUMED = {"model": "/m/x/final_model.zip", "run_name": None}


def test_a_lever_on_the_rollout_shape_is_judged_at_the_records_top_level():
    """``--batch-size`` / ``--n-steps`` read the parser's default after a resume; the run's own value is the top level's."""
    want = {"batch_size": 1024, "n_steps": 768}
    cli = {**RESUMED, "batch_size": 4096, "n_steps": 2048}
    assert R.expected_problems({"cli_args": cli, **want}, want) == []
    assert R.expected_problems({"cli_args": cli, **want, "batch_size": 2048}, want) == [
        "metadata.json's batch_size 2048 is not its argv's 1024 at the pin"]
    assert len(R.expected_problems({"cli_args": cli}, want)) == 2, "an absent record is never a pass"


def test_a_source_label_is_a_resumes_own_and_the_field_it_labels_is_still_compared():
    want = {"promotion_sprt": True, "promotion_sprt_source": "argv"}
    assert R.expected_problems({"cli_args": {**RESUMED, "promotion_sprt": True, "promotion_sprt_source": "inherited"}}, want) == []
    assert R.expected_problems({"cli_args": {**RESUMED, "promotion_sprt": False, "promotion_sprt_source": "inherited"}}, want) == [
        "cli_args.promotion_sprt False is not its argv's True at the pin"]
    assert "typed on the resume" in R.expected_problems(
        {"cli_args": {**RESUMED, "promotion_sprt": True, "promotion_sprt_source": "default"}}, want)[0]


def test_a_learning_rate_or_host_lever_a_resume_really_drops_stays_refused():
    """``lr`` is not inert: a resume without the lever's ``--lr`` trains under the parser's 2 x ceiling (callbacks.py)."""
    from agents.training.adaptive_lr_callback import AdaptivePPOCallback

    assert AdaptivePPOCallback(initial_lr=6e-4).max_lr == 2 * AdaptivePPOCallback(initial_lr=3e-4).max_lr
    probs = R.expected_problems({"cli_args": {**RESUMED, "lr": 3e-4, "device_batch": None}}, {"lr": 6e-4, "device_batch": 4})
    assert len(probs) == 2 and "a resume does not carry it" in probs[0] and "ceiling is 2 x it" in probs[1]
