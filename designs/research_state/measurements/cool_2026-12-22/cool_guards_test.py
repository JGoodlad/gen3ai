"""Pins COOL's two launch guards (PREREG §4.3, §4.4, §5.4) on stand-in data: the config guard's exact rule on the
schedule keys and the three derived keys, the effective-lever guard's record rule (the pin's probe is a stand-in
here; ``guard_rehearsal.log`` is the run through the pin's own code on X76's real records), the logged-rate rule
and the restart rule. Also: the guard's cosine against the numbers the PIN'S code installed (``lr_probe.log``), and
the Kakuna read's reserved unit seeds. No model, no game, no box file but the committed logs beside this file.

    PYTHONPATH=<worktree>/src python -m pytest designs/research_state/measurements/cool_2026-12-22/cool_guards_test.py -q
"""
from __future__ import annotations

import copy
import importlib.util
import json
import re
from pathlib import Path

import pytest

HERE = Path(__file__).resolve().parent


def _load(name):
    spec = importlib.util.spec_from_file_location(f"cool_guards_{name}", HERE / f"{name}.py")
    assert spec is not None and spec.loader is not None
    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)
    return mod


CD, LG = _load("config_diff"), _load("lever_guard")
FORK_STEP = 460_088_622
PARENT = "/m/rb_x74_swapdose_s7371/final_model.zip"


def _fs(names):
    return "frozenset({" + ", ".join(repr(n) for n in sorted(names)) + "})"


def control():
    """A stand-in for the control's record: the keys the two guards read, shaped as the trainer records them."""
    cli = {"run_name": "rb_x76_swapdose_s7381", "run_dir": "/m/rb_x76_swapdose_s7381", "model": PARENT,
           "steps": 480_000_170, "seed": 7381, "lr": 0.0003, "min_lr": 1e-05, "max_lr": None, "ent_coef": 0.0,
           "anneal_lr_start_steps": None, "anneal_min_lr": None, "fork_lr": None, "fork_lr_freeze": False,
           "adaptive_batch": "off", "self_play_temp": 1.0,
           "_explicit_flags": _fs({"steps", "seed", "lr", "min_lr", "ent_coef", "self_play_temp"}),
           "_recipe_typed": _fs({"min_lr", "ent_coef", "trunk_precision"}),
           "_recipe_record_inherited": [["t2_buckets", None, "parent metadata.json:cli_args"],
                                        ["max_lr", None, "parent metadata.json:cli_args"],
                                        ["anneal_lr_start_steps", None, "parent metadata.json:cli_args"],
                                        ["vf_coef", 0.5, "model_config.json"]],
           "_matchup_spec": {"mix_kind": "self_play"}, "_matchup_spec_hash": "h-self_play",
           "_disk_guard": {"status": "pass", "free_bytes": 1}}
    cmd = ("/r/src/main/launcher/__main__.py --restart-interval-hours 24 --pin-commit " + CD.PIN + " --model " + PARENT
           + " --steps 480000170 --device cuda --trunk-precision fp32 --seed 7381 --run-name rb_x76_swapdose_s7381")
    return {"git_hash": CD.PIN, "cli_args": cli, "original_command": cmd, "lineage": {"fork_step": FORK_STEP}}


def fork(**edits):
    m = copy.deepcopy(control())
    cli = m["cli_args"]
    cli.update(run_name="rb_cool_s7381", run_dir="/m/rb_cool_s7381", anneal_lr_start_steps=460_000_000,
               anneal_min_lr=1e-06, _disk_guard={"status": "pass", "free_bytes": 2})
    cli["_explicit_flags"] = _fs({"steps", "seed", "lr", "min_lr", "ent_coef", "self_play_temp",
                                  "anneal_lr_start_steps", "anneal_min_lr"})
    cli["_recipe_typed"] = _fs({"min_lr", "ent_coef", "trunk_precision", "anneal_lr_start_steps"})
    cli["_recipe_record_inherited"] = [e for e in cli["_recipe_record_inherited"] if e[0] != "anneal_lr_start_steps"]
    m["original_command"] = m["original_command"].replace("rb_x76_swapdose", "rb_cool") + (
        " --anneal-lr-start-steps 460000000 --anneal-min-lr 1e-6")
    cli.update(edits)
    return m


def spec_hash(spec):
    return f"h-{spec['mix_kind']}"


# ------------------------------------------------------------------------------------------- the config guard
def test_the_config_guard_takes_exactly_the_schedule_keys_and_the_three_derived_keys_that_name_them(capsys):
    assert CD.judge_metadata(control(), fork(), hash_fn=spec_hash) == 0
    out = capsys.readouterr().out
    assert "CONFIG-DIFF OK: 21 keys compared" in out and "anneal_lr_start_steps None -> 460000000" in out
    assert CD.EXPECTED_METADATA == {"run_name", "run_dir", "anneal_lr_start_steps", "anneal_min_lr",
                                    "_explicit_flags", "_recipe_typed", "_recipe_record_inherited"}
    assert CD.EXPECTED_ARGV == {"run_name", "anneal_lr_start_steps", "anneal_min_lr", "_recipe_typed"}
    assert (CD.START, CD.FLOOR, CD.PIN[:8]) == (460_000_000, 1e-6, "9e97cad5")
    assert CD.judge_metadata(control(), control(), hash_fn=spec_hash) == 1          # no lever at all


@pytest.mark.parametrize("edits, why", [
    ({"anneal_min_lr": 1e-05}, "anneal_min_lr is (None, 1e-05)"),
    ({"anneal_lr_start_steps": 470_000_000}, "anneal_lr_start_steps is (None, 470000000)"),
    ({"anneal_lr_start_steps": 460_000_000.0}, "anneal_lr_start_steps is"),
    ({"ent_coef": 0.01}, "the differing keys are"),
    ({"fork_lr_freeze": True}, "the differing keys are"),
    ({"min_lr": 1e-06}, "the differing keys are"),
    ({"self_play_temp": 0.5}, "the differing keys are"),
    ({"model": "/m/rb_cool_s7381/checkpoints/checkpoint_470000000_steps.zip"}, "the differing keys are"),
    ({"_explicit_flags": control()["cli_args"]["_explicit_flags"]}, "the differing keys are"),
    ({"_recipe_typed": control()["cli_args"]["_recipe_typed"]}, "the differing keys are"),
    ({"_recipe_record_inherited": control()["cli_args"]["_recipe_record_inherited"]}, "the differing keys are"),
    ({"_explicit_flags": _fs({"steps", "seed", "lr", "min_lr", "ent_coef", "self_play_temp",
                              "anneal_lr_start_steps"})}, "_explicit_flags: the fork's set holds"),
    ({"_recipe_typed": _fs({"min_lr", "ent_coef", "trunk_precision", "anneal_lr_start_steps", "anneal_min_lr"})},
     "_recipe_typed: the fork's set holds"),
    ({"_recipe_typed": _fs({"ent_coef", "trunk_precision", "anneal_lr_start_steps"})},
     "_recipe_typed: the fork's set holds"),
    ({"_recipe_record_inherited": [["t2_buckets", None, "parent metadata.json:cli_args"]]},
     "_recipe_record_inherited: the control restored"),
    ({"_matchup_spec": {"mix_kind": "other"}}, "the pin's own code hashes"),
    ({"_disk_guard": {"status": "warn"}}, "the differing keys are"),
])
def test_the_config_guard_fails_on_any_other_difference(edits, why, capsys):
    assert CD.judge_metadata(control(), fork(**edits), hash_fn=spec_hash) == 1
    assert why in capsys.readouterr().out


def test_the_config_guard_fails_on_another_pin_on_either_side(capsys):
    for side in (0, 1):
        pair = [control(), fork()]
        pair[side]["git_hash"] = "15136b61634b667bb9da5ccc6647ff9265238829"
        assert CD.judge_metadata(*pair, hash_fn=spec_hash) == 1
        assert "recorded pin is 15136b61" in capsys.readouterr().out


# -------------------------------------------------------------------------------------- the record, at the pin
def probe(cli, fork_step):
    """What ``lr_probe_at_pin.py`` returned for these arguments in ``lr_probe.log`` (the keys the guard reads)."""
    assert fork_step == FORK_STEP
    if cli.get("anneal_lr_start_steps") is None:
        return {"anchors_missing": [], "mode": "kl_controller", "callback": "AdaptivePPOCallback",
                "kl_controller": {"moved_down": True, "moved_up": True, "held_inside_band": True,
                                  "band": [0.005, 0.02], "lr_factor": 1.2}}
    return {"anchors_missing": [], "mode": "cosine", "callback": "TwoPhaseLRCallback", "phase_at_start": 2,
            "frozen": bool(cli.get("fork_lr_freeze")), "kl_ignored": True, "monotone_down": True,
            "floors": {"max_lr_below_every_rate": True, "min_lr_above_every_rate": True},
            "handoff_lr": LG.HANDOFF, "max_rel_err": 0.0, "lr_at_target": cli["anneal_min_lr"], "n_updates": 203,
            "lr_annealing_recorded": 203,
            "restart": {"from_a_sidecar_with_handoff": {"equals_uninterrupted": True, "handoff_read": LG.HANDOFF}}}


def test_the_record_guard_reads_the_cosine_in_the_fork_and_the_live_controller_in_the_control():
    assert LG.judge_record(control(), fork(), probe) == []
    assert LG.side_problems("the control", control(), False, probe) == []
    assert (LG.START, LG.TARGET, LG.FLOOR, LG.PIN) == (CD.START, 480_000_170, CD.FLOOR, CD.PIN)
    assert LG.HANDOFF == pytest.approx(6.977041180841337e-05, rel=1e-12)


@pytest.mark.parametrize("edits, why", [
    ({"anneal_min_lr": 1e-05}, "cli_args.anneal_min_lr is 1e-05"),
    ({"anneal_lr_start_steps": None}, "cli_args.anneal_lr_start_steps is None"),
    ({"steps": 500_000_000}, "cli_args.steps is 500000000"),
    ({"fork_lr_freeze": True}, "cli_args.fork_lr_freeze is True"),
    ({"fork_lr": 5.6e-05}, "cli_args.fork_lr is 5.6e-05"),
    ({"adaptive_batch": "on"}, "cli_args.adaptive_batch is 'on'"),
    ({"min_lr": 1e-06}, "cli_args.min_lr is 1e-06"),
])
def test_the_record_guard_fails_on_a_fork_record_that_is_not_the_registered_schedule(edits, why):
    probs = LG.judge_record(control(), fork(**edits), probe)
    assert any(why in p for p in probs), probs


def test_the_record_guard_fails_on_a_command_that_does_not_type_the_flags_once_or_a_control_that_types_one():
    f = fork()
    f["original_command"] = f["original_command"].replace(" --anneal-min-lr 1e-6", "")
    assert any("types --anneal-min-lr as []" in p for p in LG.judge_record(control(), f, probe))
    f = fork()
    f["original_command"] += " --anneal-lr-start-steps 470000000"
    assert any("types --anneal-lr-start-steps as ['460000000', '470000000']" in p
               for p in LG.judge_record(control(), f, probe))
    c = control()
    c["original_command"] += " --anneal-min-lr 1e-6"
    assert any("the control: original_command names --anneal-min-lr" in p for p in LG.judge_record(c, fork(), probe))


@pytest.mark.parametrize("edit, why", [
    (lambda f: f.update(callback="AdaptivePPOCallback"), "the pin's code on the recorded arguments gives"),
    (lambda f: f.update(phase_at_start=1), "the pin's code on the recorded arguments gives"),
    (lambda f: f.update(kl_ignored=False), "the pin's code on the recorded arguments gives"),
    (lambda f: f.update(floors={"max_lr_below_every_rate": True, "min_lr_above_every_rate": False}),
     "the pin's code on the recorded arguments gives"),
    (lambda f: f.update(handoff_lr=3.5e-05), "the pin's cosine starts at 3.5e-05"),
    (lambda f: f.update(max_rel_err=1e-3), "leave the registered cosine"),
    (lambda f: f.update(lr_at_target=1e-05), "the pin's rate at the target is 1e-05"),
    (lambda f: f.update(lr_annealing_recorded=0), "logged train/lr_annealing in 0 of 203"),
    (lambda f: f["restart"]["from_a_sidecar_with_handoff"].update(equals_uninterrupted=False),
     "does not reproduce the run"),
    (lambda f: f.update(anchors_missing=["main/train/callbacks.py: 'x'"]), "do not hold the lines"),
])
def test_the_record_guard_fails_when_the_pins_code_does_not_give_the_registered_cosine(edit, why):
    def bent(cli, fork_step):
        f = probe(cli, fork_step)
        if cli.get("anneal_lr_start_steps") is not None:
            edit(f)
        return f

    assert any(why in p for p in LG.judge_record(control(), fork(), bent))

    def broken(cli, fork_step):
        raise RuntimeError("the checkout is not the clean pin")

    assert any("could not be asked" in p for p in LG.judge_record(control(), fork(), broken))


# ------------------------------------------------------------------------------------------ the logged rate
STEPS = [FORK_STEP + 204_324 + 98_304 * i for i in range(202)]
HAND = {"checkpoint_461000119_steps.json": LG.HANDOFF, "checkpoint_462000119_steps.json": LG.HANDOFF}


def rows(lag=1, steps=STEPS):
    src = [FORK_STEP] * lag + list(steps)
    return [(s, LG.cosine(src[j])) for j, s in enumerate(steps)]


@pytest.mark.parametrize("lag", [0, 1, 2])
def test_the_registered_cosine_passes_at_every_logging_lag_the_band_allows(lag):
    assert LG.curve_problems(rows(lag), rows(0), HAND, FORK_STEP) == []
    full = rows(lag) + [(480_000_170, LG.cosine(STEPS[-1])), (480_000_170, LG.cosine(480_000_170))]
    assert LG.curve_problems(full, full, HAND, FORK_STEP, final=True) == []
    assert full[-1][1] == pytest.approx(1e-6) and LG.cosine(FORK_STEP) < LG.HANDOFF
    assert LG.cosine(460_000_000) == LG.HANDOFF and LG.cosine(480_000_170) == LG.FLOOR == LG.cosine(490_000_000)
    assert LG.cosine(470_000_085) == pytest.approx((LG.HANDOFF + LG.FLOOR) / 2)


def test_a_rate_three_rows_late_or_one_row_early_is_off_the_cosine_at_mid_decay():
    late = rows(3)
    assert any("off the registered cosine" in p for p in LG.curve_problems(late, rows(0), HAND, FORK_STEP))
    early = [(s, LG.cosine(s + 2 * 98_304)) for s in STEPS]
    assert any("off the registered cosine" in p for p in LG.curve_problems(early, rows(0), HAND, FORK_STEP))


@pytest.mark.parametrize("bend, why", [
    (lambda r, m: r[:m] + [(s, v / 1.2) for s, v in r[m:]], "train/learning_rate row(s) are off"),   # one KL cut
    (lambda r, m: r[:m] + [(s, v * 1.2) for s, v in r[m:]], "train/learning_rate row(s) are off"),   # one KL raise
    (lambda r, m: r[:m] + [(s, r[m][1]) for s, _v in r[m:]], "train/learning_rate row(s) are off"),  # frozen
    (lambda r, m: r[:m] + [(s, LG.FLOOR + (r[m][1] - LG.FLOOR) * (v - LG.FLOOR) / (LG.HANDOFF - LG.FLOOR))
                           for s, v in r[m:]], "train/learning_rate row(s) are off"),                # re-seeded
    (lambda r, m: [(s, LG.HANDOFF) for s, _v in r], "train/learning_rate row(s) are off"),           # never decayed
])
def test_a_rate_that_left_the_cosine_fails(bend, why):
    base = rows(1)
    probs = LG.curve_problems(bend(base, len(base) // 2), rows(0), HAND, FORK_STEP)
    assert any(why in p for p in probs), probs


def test_the_sidecars_the_cosine_tag_and_the_end_are_each_held():
    base = rows(1)
    assert any("no checkpoint sidecar" in p for p in LG.curve_problems(base, rows(0), {}, FORK_STEP))
    for bad in (None, 3.5e-05, "<unreadable>", True):
        hand = dict(HAND, **{"checkpoint_470000119_steps.json": bad})
        assert any("carry a handoff_lr other than" in p for p in LG.curve_problems(base, rows(0), hand, FORK_STEP))
    assert any("the cosine branch did not run at every update" in p
               for p in LG.curve_problems(base, rows(0)[:150], HAND, FORK_STEP))
    assert LG.curve_problems(base, rows(0)[:-2], HAND, FORK_STEP) == []            # the tag may trail by two rows
    assert LG.curve_problems([], [], HAND, FORK_STEP) == ["no train/learning_rate row of the fork's own"]
    # --final: a run that stopped early, and one whose decay ended above the floor
    early = LG.curve_problems(base[:150], rows(0)[:150], HAND, FORK_STEP, final=True)
    assert any("not within 10 % above the floor" in p for p in early) and any("short of 480,000,170" in p for p in early)
    assert any("fewer than 195" in p for p in early)
    assert LG.curve_problems(base[:150], rows(0)[:150], HAND, FORK_STEP) == []     # not a failure before the end
    high = [(s, 1e-5 + (v - LG.FLOOR) * (LG.HANDOFF - 1e-5) / (LG.HANDOFF - LG.FLOOR)) for s, v in base]
    assert any("not within 10 % above the floor" in p for p in LG.curve_problems(high, high, HAND, FORK_STEP, final=True))


def test_the_controls_rates_are_rungs_of_the_ladder_and_a_cosine_is_not():
    ladder = [(s, LG.HANDOFF if i < 100 else LG.HANDOFF / 1.2) for i, s in enumerate(STEPS)]
    assert LG.control_curve_problems(ladder, []) == []
    assert any("off the controller's ladder" in p for p in LG.control_curve_problems(rows(1), []))
    assert any("it ran a cosine" in p for p in LG.control_curve_problems(ladder, rows(0)[:3]))
    assert LG.control_curve_problems([], []) == ["no train/learning_rate row of the control's own"]
    said = LG.kl_report([(s, 0.019 if i < 60 else 0.002) for i, s in enumerate(STEPS)])
    assert "under the controller's lower band edge 0.005 in 142 of 202 updates" in said


def test_the_guards_cosine_is_the_one_the_pins_code_installed():
    """``lr_probe.log`` holds the rates the PIN'S ``TwoPhaseLRCallback`` installed on the recorded arguments."""
    text = (HERE / "lr_probe.log").read_text()
    blocks = [json.loads(b[b.index("{"):b.rindex("}") + 1]) for b in text.split("## lineage ")[1:]]
    forks = [b for b in blocks if b["mode"] == "cosine"]
    assert len(forks) == 3 and len(blocks) == 4 and all(b["anchors_missing"] == [] for b in blocks)
    for b in forks:
        assert b["handoff_lr"] == LG.HANDOFF and b["max_rel_err"] == 0.0 and b["lr_at_target"] == LG.FLOOR
        assert all(lr == pytest.approx(LG.cosine(step), rel=1e-12) for step, lr in b["lr_at"])
        assert b["kl_ignored"] is True and b["phase_at_start"] == 2 and b["callback"] == "TwoPhaseLRCallback"
        good, bare = b["restart"]["from_a_sidecar_with_handoff"], b["restart"]["from_a_zip_with_no_sidecar"]
        assert good["equals_uninterrupted"] is True and bare["equals_uninterrupted"] is False
        assert bare["handoff_read"] is None and 0.45 < bare["ratio_to_registered_at_restart"] < 0.55
    assert blocks[0]["callback"] == "AdaptivePPOCallback" and blocks[0]["kl_controller"]["moved_up"] is True


# ------------------------------------------------------------------------------------------------- the starts
ARGV = ("python train --model {model} --steps 480000170 --seed 7381 --run-dir /m/rb_cool_s7381 "
        "--anneal-lr-start-steps 460000000 --anneal-min-lr 1e-06")
RUN = "/m/rb_cool_s7381"


def starts(models, sidecars=None, argv=ARGV):
    log = "".join(f"x Child PID {100 + n} started\n" for n in range(len(models)))
    rec = "".join(f"2026-12-30 01:0{n}:00 child {100 + n}: {argv.format(model=m)}\n" for n, m in enumerate(models))
    return LG.judge_starts(log, rec, RUN, parents=[PARENT], sidecar=lambda z: (sidecars or {}).get(z))


def test_a_first_start_from_the_parent_and_a_restart_from_a_sidecar_with_the_handoff_pass():
    probs, lines = starts([PARENT])
    assert probs == [] and "1 child start(s), 0 restart(s)" in lines[-1]
    ckpt = f"{RUN}/checkpoints/checkpoint_470000119_steps.zip"
    probs, lines = starts([PARENT, ckpt, f"{RUN}/final_model_interrupted.zip"],
                          {ckpt: LG.HANDOFF, f"{RUN}/final_model_interrupted.zip": LG.HANDOFF})
    assert probs == [] and "2 restart(s)" in lines[-1]


def test_a_restart_that_re_seeds_the_cosine_is_void():
    ckpt = f"{RUN}/checkpoints/checkpoint_470000119_steps.zip"
    crash = f"{RUN}/final_model_exception.zip"
    probs, _ = starts([PARENT, crash], {crash: LG.HANDOFF})
    assert len(probs) == 1 and "it resumed the crash save final_model_exception.zip" in probs[0]
    for bad in (None, 3.5e-05):
        probs, _ = starts([PARENT, ckpt], {ckpt: bad})
        assert len(probs) == 1 and "the cosine was re-seeded" in probs[0]
    probs, _ = starts([PARENT, "/m/rb_x76_swapdose_s7381/checkpoints/checkpoint_470000143_steps.zip"])
    assert any("is not inside the fork's run dir" in p for p in probs)
    probs, _ = starts(["/m/other/final_model.zip"])
    assert any("is not a registered parent" in p for p in probs)
    probs, _ = starts([PARENT], argv=ARGV.replace(" --anneal-min-lr 1e-06", ""))
    assert any("types --anneal-min-lr as []" in p for p in probs)
    probs, _ = starts([PARENT], argv=ARGV.replace("460000000", "470000000"))
    assert any("types --anneal-lr-start-steps as ['470000000']" in p for p in probs)
    probs, _ = LG.judge_starts("x Child PID 100 started\n", "", RUN)
    assert probs == ["child 100: no line in the child-argv record"]
    probs, _ = LG.judge_starts("x Child PID 100 started\n", "d t child 100: UNCAPTURED (the child was gone)\n", RUN)
    assert len(probs) == 1 and "was not captured" in probs[0]
    assert LG.judge_starts("", "", RUN)[0] == ["the launcher log shows no child start"]


# --------------------------------------------------------------------------- the Kakuna read's unit seeds (§8.1)
def test_the_unit_seeds_940_to_979_are_the_registered_block_and_no_other_committed_spec_names_one():
    log = (HERE / "unit_seeds_check.log").read_text()
    assert log.rstrip().endswith("THE BLOCK BY THE REGISTERED RULE: 940-979")
    assert "3. block 940-979: seeds named by a committed spec: 0; seeds carried by an archived cell directory: 0" in log
    assert "h1_opp_t_2026-12-21/read_spec_kakuna.json | kakuna" in log           # H1's 900-939 was in the scan
    mine, seen = set(range(940, 980)), 0
    for f in sorted(HERE.parent.rglob("*.json")):
        if HERE.name in f.parts:
            continue
        try:
            d = json.loads(f.read_text())
        except (ValueError, OSError):
            continue
        if not (isinstance(d, dict) and d.get("schema") == "gen3_read_spec_v1"):
            continue
        for name, a in (d.get("anchor") or {}).items():
            seen += 1
            named = set()
            for part in str(a.get("unit_seeds")).split(","):
                m = re.fullmatch(r"\s*(\d+)(?:-(\d+))?\s*", part)
                if m:
                    named |= set(range(int(m.group(1)), int(m.group(2) or m.group(1)) + 1))
            assert not named & mine, f"{f}: group {name} names a unit seed in 940-979, COOL's registered block"
    assert seen >= 100


# ------------------------------------------------------------------------------- Amendment 0: the launch driver
def test_the_starts_cli_holds_the_first_start_to_a_registered_parent(tmp_path, capsys):
    assert LG.PARENTS == tuple(f"/home/goodlad/dev/gen3ai/models/rb_x74_swapdose_s737{n}/final_model.zip"
                               for n in (1, 2, 3))
    run = tmp_path / "rb_cool_s7381"
    run.mkdir()
    log, rec = tmp_path / "launcher.log", tmp_path / "childargv.txt"
    log.write_text("[t] Child PID 100 started\n")
    rec.write_text("d t child 100: " + ARGV.format(model=LG.PARENTS[0]) + "\n")
    assert LG.main(["starts", str(log), str(rec), str(run)]) == 0
    rec.write_text("d t child 100: " + ARGV.format(model="/m/rb_x76_swapdose_s7381/final_model.zip") + "\n")
    assert LG.main(["starts", str(log), str(rec), str(run)]) == 1
    assert "is not a registered parent" in capsys.readouterr().out
    # a restart: the sidecar beside the zip is read from disk
    ckpt = run / "checkpoints" / "checkpoint_470000119_steps.zip"
    ckpt.parent.mkdir()
    ckpt.write_bytes(b"x")
    log.write_text("[t] Child PID 100 started\n[t] Child PID 101 started\n")
    rec.write_text("d t child 100: " + ARGV.format(model=LG.PARENTS[0]) + "\n"
                   + "d t child 101: " + ARGV.format(model=str(ckpt)) + "\n")
    assert LG.main(["starts", str(log), str(rec), str(run)]) == 1                   # no sidecar beside it
    ckpt.with_suffix(".json").write_text(json.dumps({"handoff_lr": LG.HANDOFF}))
    assert LG.main(["starts", str(log), str(rec), str(run)]) == 0
    ckpt.with_suffix(".json").write_text(json.dumps({"handoff_lr": None}))
    assert LG.main(["starts", str(log), str(rec), str(run)]) == 1


def test_the_drivers_dry_run_patterns_are_in_the_committed_dry_runs():
    """``launch_driver.sh run`` refuses a launch whose dry run lacks one of these lines. Today's dry runs stop at
    the GPU fault's refusals (exit 3), so only the patterns are checked here, on the three committed outputs."""
    driver = (HERE / "launch_driver.sh").read_text()
    wants = ["recipe      : 41 untyped recipe knob(s) / run flag(s) restored from the PARENT's record",
             "anneal_lr_start_steps    460000000  (TYPED)", "ent_coef                 0.0 ",
             "magnet_kl_coef           0.05 ", "trunk_precision          'fp32'     (TYPED)"]
    assert all(f'"{w}"' in driver for w in wants)
    assert '"role        : FORK of $MAIN/models/rb_x74_swapdose_s737$N"' in driver
    assert '"pin         : $PIN  (source: pin_commit)"' in driver and f"PIN={LG.PIN}\n" in driver
    assert 'grep -qF -- "anneal_lr_start_steps=" "$D" && hold' in driver
    for n in (1, 2, 3):
        dry = (HERE / f"dryrun_cool_s738{n}.txt").read_text()
        assert all(w in dry for w in wants) and "anneal_lr_start_steps=" not in dry
        assert f"role        : FORK of /home/goodlad/dev/gen3ai/models/rb_x74_swapdose_s737{n}" in dry
        assert f"pin         : {LG.PIN}  (source: pin_commit)" in dry
        argv = (HERE / f"argv_cool_s738{n}.txt").read_text()
        assert f"--model {LG.PARENTS[n - 1]} " in argv and f"--run-name rb_cool_s738{n} " in argv
    # the counts §5.3 registers, as the driver greps them
    for s in ("'[TwoPhaseLR] Phase 2 (cosine)'", "'[AdaptiveLR]'", "'No persisted handoff_lr on resume'",
              "'beside the entropy bonus (ent_coef 0;'", "'[EVAL REGIME] eval sentinels GREEDY + symmetric teams'"):
        assert f"grep -c -F {s}" in driver
    assert "kill -TERM -- \"-$lp\"" in driver and "exec setsid" in driver


def test_the_committed_smoke_record_says_what_amendment_0_quotes():
    """``smoke.log`` is ``smoke_check.py``'s output on the real records of the CPU smoke at the pin (G9)."""
    log = (HERE / "smoke.log").read_text()
    assert log.rstrip().endswith("SMOKE CHECK PASS\nexit 0") and log.count("  PASS  ") == 26 and "  FAIL  " not in log
    assert "the pin's trainer at 9e97cad5709da21a1f9d4d8846096c87eb17b1d0, tree clean: yes" in log
    # which dump a rate lands in: one rollout end late, the final dump's second row on its own step
    assert "a train/learning_rate row carries the cosine of the rollout end this many dumps earlier: {'0': 1, '1': 24}" in log
    assert "a train/lr_annealing row: {'0': 25}" in log
    assert "the last logged rate 1.000000e-06; the final's optimizer holds 1.000000e-06" in log
    # the control's controller moved, the fork's never did
    assert "the rates [0.0003, 0.00036, 0.000432, 0.0005184]; 0 train/lr_annealing rows" in log
    # the restart from a periodic checkpoint is the uninterrupted cosine; the one from the crash save is not
    assert "latest.txt -> checkpoints/checkpoint_32000_steps.zip" in log
    assert "the rate after the restart is 1.000 of the registered one" in log
    assert "latest.txt -> final_model_exception.zip" in log and "its sidecar: NONE (no .json beside the zip)" in log
    assert "a logged rate is 0.514 of the registered cosine" in log
    assert "CONFIG-DIFF OK: 209 keys compared" in log
    status = (HERE / "smoke_status.log").read_text()
    assert status.count("SMOKE RUNS COMPLETE") == 2 and "HOLD" not in status
    assert "final_model_exception.zip --debug" in status           # the restart main's launcher code built
