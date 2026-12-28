"""Pins GROW-1's launch pieces on stand-in data: the frozen rule, every guard's refusal, the argvs' rulings, the manifests' arming, and
that the driver starts nothing without its registration and stage B nothing without its own go file. No model, game, GPU or box file.

    PYTHONPATH=<worktree>/src python -m pytest designs/research_state/measurements/grow1_2026-12-24/grow1_tools_test.py -q
"""
from __future__ import annotations

import importlib.util
import json
import os
import subprocess
from pathlib import Path

import pytest

HERE = Path(__file__).resolve().parent
PIN = "2120cd6722657a80a5afdacdd186afe8ab2fd37e"


def _load(name):
    spec = importlib.util.spec_from_file_location(f"grow1_tools_{name}", HERE / f"{name}.py")
    assert spec is not None and spec.loader is not None
    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)
    return mod


R, G = _load("grow1_rule"), _load("grow1_guard")


# ------------------------------------------------------------------------------------------------------ the rule
def test_the_rules_selfcheck_passes(capsys):
    assert R.selfcheck() == 0 and "FAIL" not in capsys.readouterr().out


def test_the_bars_are_the_registered_ones():
    assert (R.GATE_A_PP, R.STOP_A_PP, R.STOP_B_PP, R.EPS, R.SIGMA_F) == (-1.0, -4.0, -3.0, 0.005, 0.5) and abs(R.Z90 - 1.6448536) < 1e-6
    from main.refcal import spec as SP
    for k, (seed, _ctl, _stu, _rep, _lin) in R.CROSSES.items():
        reg = SP.registration(f"grow1_{k}")
        assert (reg.schedule_seed, reg.n_rows, reg.report_schema) == (seed, len(R.row_ids(k)), f"grow1_{k}_leg_v1")
        assert tuple(dict.fromkeys(i.split("_l")[0] for i in R.row_ids(k))) == reg.families


def test_the_gate_statistic_is_cools_on_the_same_leads():
    spec = importlib.util.spec_from_file_location("grow1_tools_cool", HERE.parent / "cool_2026-12-22" / "cool_rule.py")
    cool = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(cool)
    for d in ([1.95, 1.35, 1.27], [4.0, 0.0, -1.0], [-1.0, -2.0, -3.5], [0.2, 0.1, 0.0]):
        h = {**{f"ctl_s{s}": 50.0 for s in cool.SEEDS}, **{f"cool_s{s}": 50.0 + x for s, x in zip(cool.SEEDS, d)}}
        a, b = cool.gate_stat(h, {r: 0.0992 for r in cool.ROWS}), R.gate_b(d, 6 * 0.0992 / 9)
        assert (a["D_pp"], a["lo_pp"], a["hi_pp"]) == pytest.approx((b["D_pp"], b["lo_pp"], b["hi_pp"]), abs=1e-12)
        assert (a["class"] == cool.AHEAD) == (b["class"] == "AHEAD")


# --------------------------------------------------------------------------------------------------- the argvs
def tokens(stage, n=1):
    return (HERE / f"argv_stage_{stage}_s550{n}.txt").read_text().split()


@pytest.mark.parametrize("n", [1, 2, 3])
def test_the_argvs_carry_the_rulings(n):
    a, b, c = (tokens(s, n) for s in "abc")
    v = G.value
    assert {v(x, "--pin-commit") for x in (a, b, c)} == {PIN} and {v(x, "--seed") for x in (a, b, c)} == {f"550{n}"}
    assert (v(a, "--batch-size"), v(a, "--grad-accum-steps"), v(a, "--n-epochs"), v(a, "--steps")) == ("1024", "2", "2", "20000000")
    assert v(a, "--team-mix") == "w_forum_v1@ABC:0.5" and "--team-mix" not in b + c and "--online-teacher" not in b + c
    assert {len(v(x, "--stable-opponents").split(",")) for x in (a, b, c)} == {5}
    assert (v(b, "--grad-accum-steps"), v(b, "--magnet-kl-coef"), v(b, "--magnet-anneal-steps"), v(b, "--steps")) == ("64", "1.0", "10000000", "@END_A_PLUS_10M@")
    assert (v(c, "--grad-accum-steps"), v(c, "--magnet-kl-coef"), v(c, "--magnet-anneal-steps"), v(c, "--steps")) == ("64", "0.05", "0", "@END_A_PLUS_40M@")
    assert v(c, "--model").endswith(f"/rb_grow1b_s550{n}/final_model.zip") and "--fork-lr" not in c and {v(x, "--max-lr") for x in (a, b, c)} == {"0.0006"}


# --------------------------------------------------------------------------------------------------- the guards
@pytest.fixture
def started(tmp_path):
    """A run dir, its argv file and a child-argv record: ``add(tokens)`` appends one start."""
    run = tmp_path / "models" / "rb_grow1a_s5501"
    (run / "checkpoints").mkdir(parents=True)
    rec = tmp_path / "childargv.txt"
    G.expect(HERE / "argv_stage_a_s5501.txt", run, tmp_path / "expected.json")
    first = json.loads((tmp_path / "expected.json").read_text())
    assert first == G.child_tokens(HERE / "argv_stage_a_s5501.txt") + ["--run-dir", str(run)]      # a fresh launch restores nothing

    def add(toks):
        with open(rec, "a") as f:
            f.write(f"2026-12-29 00:00:00 child 7: python3 /tmp/x/trainer.py {' '.join(toks)}\n")
        return G.starts(tmp_path / "expected.json", rec, run)
    return run, first, add


def test_a_first_start_is_the_registered_argv_token_for_token(started):
    _run, first, add = started
    assert add(first) == []


@pytest.mark.parametrize("change", [lambda t: [x for x in t if x != "--allow-nonproduction-arch"], lambda t: [*t, "--fork-lr", "1e-4"],
                                    lambda t: ["0.5" if x == "0.0006" else x for x in t]])
def test_a_first_start_with_a_token_missing_added_or_changed_is_refused(started, change):
    _run, first, add = started
    assert "not the registered argv" in add(change(first))[0]


def test_a_restart_resumes_a_file_of_its_own_run_and_never_a_forensic_save(started, tmp_path):
    from main.launcher.checkpoint import resume_child_args
    run, first, add = started
    assert add(first) == []

    def again(path):
        return add(resume_child_args(first, str(path), str(run))[0])
    assert again(run / "checkpoints" / "checkpoint_1000000_steps.zip") == []
    drifted = resume_child_args(first, str(run / "checkpoints" / "checkpoint_1000000_steps.zip"), str(run))[0]
    assert "not the launcher's own restart" in add([x for x in drifted if x not in ("--online-teacher-obs-gap", "accept")])[-1]
    rec = run.parent.parent / "childargv.txt"
    rec.write_text("".join(rec.read_text().splitlines(keepends=True)[:-1]))
    (run / "latest.txt").write_text("final_model_exception.zip")
    assert again(run / "final_model_exception.zip") == []                    # the committed save of an exit-6 stop
    (run / "latest.txt").write_text("checkpoints/checkpoint_1000000_steps.zip")
    probs = again(tmp_path / "models" / "rb_other" / "final_model.zip")
    assert any("forensic" in p for p in probs) and any("not a file of rb_grow1a_s5501" in p for p in probs)
    assert any("carries no --model" in p for p in add(first))


def test_a_model_launch_is_held_to_the_recorded_knobs_its_launcher_types(tmp_path, monkeypatch):
    """The CPU rehearsal of 2026-12-28: the launcher hands a resume's child 35 recorded knobs as TYPED flags after the argv's own, and a
    check against the typed argv alone voided a sound start."""
    from main.train import recipe_surface as RS
    monkeypatch.setattr(RS, "materialize_recorded_recipe", lambda args, run: ([*args, "--n-envs", "256"], [("n_envs", 256, "record")]))
    (tmp_path / "argv.txt").write_text(f"--restart-interval-hours 24 --pin-commit {PIN} --model /m/rb/final_model.zip --steps 7\n")
    run, rec = tmp_path / "rb", tmp_path / "childargv.txt"
    G.expect(tmp_path / "argv.txt", run, tmp_path / "e.json")
    rec.write_text(f"d t child 7: python3 x.py --model /m/rb/final_model.zip --steps 7 --n-envs 256 --run-dir {run}\n")
    assert G.starts(tmp_path / "e.json", rec, run) == []
    rec.write_text(f"d t child 7: python3 x.py --model /m/rb/final_model.zip --steps 7 --run-dir {run}\n")
    assert "not the registered argv" in G.starts(tmp_path / "e.json", rec, run)[0]


def log(leg, pool=(8, 90), teacher=None):
    t = tokens("a")
    want = teacher or f"[TEACHER] --online-teacher {G.value(t, '--online-teacher')} (sha256 {G.value(t, '--online-teacher-sha256')[:16]}…"
    groups = "[('pool0', 24), ('stable1', 5), ('trainee2', 7)" + (", ('teacher3', 1)]" if leg == "a" else "]")
    head = {"a": want, "b": "[MAGNET] --magnet-kl-coef 1 --magnet-anneal-steps 10,000,000: loss +=", "c": "[MAGNET] --magnet-kl-coef 0.05: loss += 0.05"}[leg]
    return "\n".join(["[STABLE] 5 cross-run opponent(s): ext", f"[SELFPLAY] Pool has {pool[0]} snapshots, win_rate_vs_bots=93.00% → self_play_fraction={pool[1]}% (live)", head,
                      f"T2 up in 1319.8s: 4 slot group(s) {groups}, trainee slot(s) [29]", ""])


def lines(tmp_path, leg, text, starts=1):
    (tmp_path / "launcher.log").write_text(text)
    (tmp_path / "argv.txt").write_text((HERE / f"argv_stage_{leg}_s5501.txt").read_text().replace("@", ""))
    return G.lines(leg, tmp_path / "argv.txt", tmp_path / "launcher.log", starts)


def test_an_argv_with_an_unfilled_placeholder_is_refused():
    with pytest.raises(SystemExit, match="a placeholder is not filled"):
        G.child_tokens(HERE / "argv_stage_c_s5501.txt")


def test_what_every_start_must_print(tmp_path):
    assert lines(tmp_path, "a", log("a")) == [] and lines(tmp_path, "b", log("b")) == [] and lines(tmp_path, "c", log("c")) == []
    assert lines(tmp_path, "a", log("a") * 2, 2) == [] and lines(tmp_path, "a", log("a"), 2)
    assert any("naming the registered teacher" in p for p in lines(tmp_path, "a", log("a", teacher="[TEACHER] --online-teacher /other.zip (sha256 00")))
    assert any("teacher's slot group" in p for p in lines(tmp_path, "a", log("a").replace(", ('teacher3', 1)", "")))
    assert any("a teacher is served in stage B" in p for p in lines(tmp_path, "b", log("b") + log("a")))
    assert any("[MAGNET] --magnet-kl-coef 0.05" in p for p in lines(tmp_path, "c", log("b")))


def test_a_fork_whose_pool_is_empty_would_play_bots_and_is_refused(tmp_path):
    """The memory cell's own stage B printed this line (2026-12-28): 0 snapshots, 0 %."""
    assert any("this fork would play bots" in p for p in lines(tmp_path, "b", log("b", pool=(0, 0))))


def rows(**kw):
    base = {"lr": [(100, 3e-4)], "free": [(100, 3846.0)], "coef": [], "age": [], "ent": [], "p2": [(100, 0.0)]}
    return {**base, **kw}


def test_the_logged_rows(capsys):
    live = G.live_problems
    assert live("a", rows()) == []
    assert "over the ceiling" in live("a", rows(lr=[(1, 6e-4), (2, 6.1e-4)]))[0] and live("a", rows(lr=[(1, 6e-4)])) == []
    assert "under 512" in live("a", rows(free=[(1, 3846.0), (2, 511.0)]))[0] and live("a", rows(free=[(2, 512.0)])) == []
    assert "never cleared 55 %" in live("a", rows(p2=[(5_900_000, 0.0), (6_000_000, 0.0)]))[0]
    assert live("a", rows(p2=[(5_900_000, 0.0)])) == [] and live("a", rows(p2=[(2_100_000, 9e4), (6_000_000, 9e4)])) == []
    assert "plays bots only" in live("b", rows(p2=[(1, 0.0), (2, 0.0), (3, 0.0)]))[0]


def test_the_anchors_weight_is_the_registered_anneal():
    """The memory cell's real rows (2026-12-28): the weight of an update is the anchor's age at the end of the rollout before the row."""
    age = [(698624, 103424.0), (796160, 200960.0), (894208, 299008.0), (992512, 397312.0)]
    coef = [(796160, 0.989658), (894208, 0.979904), (992512, 0.970099), (992512, 0.960269)]
    p2 = [(1, 9e4)]
    assert G.live_problems("b", rows(age=age, coef=coef, p2=p2, lr=[(796160, 6.977041180841337e-05)]), fork_lr=6.977041180841337e-05) == []
    assert "magnet_coef" in G.live_problems("b", rows(age=age, coef=[(796160, 1.0)], p2=p2))[0]
    assert "not the fork's" in G.live_problems("b", rows(p2=p2, lr=[(1, 3e-4)]), fork_lr=6.977041180841337e-05)[0]
    assert G.live_problems("c", rows(p2=p2, age=[(1, 10.1e6), (2, 98304.0), (3, 2.0e6)])) == []
    assert "was not refreshed" in G.live_problems("c", rows(p2=p2, age=[(1, 10.1e6), (2, 10.2e6), (3, 10.3e6)]))[0]


def test_an_entropy_collapse_after_the_second_fork_is_a_hold():
    ent = [(k, -0.9) for k in range(5)] + [(k, -0.5) for k in range(5, 20)]
    assert G.live_problems("c", rows(p2=[(1, 9e4)], ent=ent)) == []
    ent = ent[:5] + [(k, -0.44) for k in range(5, 20)]
    assert "under half" in G.live_problems("c", rows(p2=[(1, 9e4)], ent=ent))[0]


def test_a_forks_record_is_its_parents_with_the_typed_flags_over_it():
    par = {"ent_coef": 0.0, "n_epochs": 2, "grad_accum_steps": 2, "online_teacher": "/t.zip", "team_mix": "w@A:0.5", "clip_range": 0.15, "max_lr": 6e-4, "seed": 5501, "steps": 1}
    tok = ["--model", "/a.zip", "--n-epochs", "10", "--grad-accum-steps", "64", "--magnet-kl-coef", "1.0", "--steps", "7", "--seed", "5501"]
    cli = {**par, "n_epochs": 10, "grad_accum_steps": 64, "magnet_kl_coef": 1.0, "online_teacher": None, "team_mix": None, "steps": 7, "model": "/a.zip", "run_name": "b"}
    mc, pmc = {"d_model": 256, "magnet_kl_coef": 1.0}, {"d_model": 256, "magnet_kl_coef": 0.0}

    def probs(**kw):
        return G.fork_problems(tok, {"cli_args": {**cli, **kw.pop("cli", {})}}, {**mc, **kw}, {"cli_args": par}, pmc)
    assert probs() == []
    for bad, where in (({"clip_range": 0.2}, "clip_range"), ({"team_mix": "w@A:0.5"}, "team_mix"), ({"online_teacher": "/t.zip"}, "online_teacher"), ({"n_epochs": 2}, "n_epochs")):
        assert [p for p in probs(cli=bad) if where in p], where
    assert "d_model" in probs(d_model=128)[0] and "magnet_kl_coef" in probs(magnet_kl_coef=0.0)[0]


# ----------------------------------------------------------------------------------------------- files and driver
def test_the_controls_mark_is_the_first_at_or_after_the_students_hours():
    def mark(h):
        r = subprocess.run([os.sys.executable, str(HERE / "grow1_files.py"), "mark", str(h)], capture_output=True, text=True)
        return r.stdout.strip() if r.returncode == 0 else "REFUSED"
    assert [mark(h) for h in (13.0, 15.9, 15.96, 16.7, 18.56, 21.0, 21.1)] == ["510", "520", "530", "530", "540", "540", "REFUSED"]


def driver(tmp_path, script, **env):
    e = {**os.environ, "GROW1_W": str(tmp_path / "w"), **env}
    r = subprocess.run(["bash", "-c", f". {HERE}/launch_driver.sh; {script}"], capture_output=True, text=True, env=e, timeout=60)
    status = tmp_path / "w" / "driver.status"
    return r.returncode, status.read_text() if status.exists() else ""


def test_the_driver_starts_nothing_without_an_owners_yes(tmp_path):
    reg = tmp_path / "PREREG.md"
    assert driver(tmp_path, f"registered {reg}")[0] == 1
    ready = (HERE / "PREREG_READY.md").read_text()
    reg.write_text(ready)                                            # renamed, its first line left in place
    rc, status = driver(tmp_path, f"registered {reg}")
    assert rc == 1 and "still says it registers nothing" in status
    body = ready.split("\n", 1)[1]
    assert "REGISTERS NOTHING" in ready.split("\n", 1)[0] and "REGISTERS NOTHING" not in body
    reg.write_text(body)
    rc, status = driver(tmp_path, f"registered {reg}")
    assert rc == 1 and "OWNER-YES-STAGE-A" in status
    reg.write_text("OWNER-YES-STAGE-A: the test's stand-in words\n" + body)
    assert driver(tmp_path, f"registered {reg}")[0] == 0


def test_stage_b_needs_its_own_go_file_that_names_gate_a(tmp_path):
    import hashlib
    dec = tmp_path / "w" / "cross_a" / "decision.json"
    dec.parent.mkdir(parents=True)
    go = tmp_path / "go.txt"

    def tried(cls, text):
        dec.write_text(json.dumps({"class": cls}))
        go.write_text(text.replace("SHA", hashlib.sha256(dec.read_bytes()).hexdigest()))
        return driver(tmp_path, f"go_b {go}")[0]
    good = "OWNER-YES-STAGE-B: the test's stand-in words\ngate_a_sha256: SHA\n"
    assert tried("CONTINUE", good) == 0
    assert tried("SECOND-20M", good) == 1 and tried("CONTINUE", good.replace("SHA", "0" * 64)) == 1 and tried("CONTINUE", "gate_a_sha256: SHA\n") == 1
    assert driver(tmp_path, "go_b ''")[0] == 1


def test_stage_a_has_no_path_to_stage_b():
    text = (HERE / "launch_driver.sh").read_text()
    body = text[text.index("\nstage_a() {"):text.index("\nhours() {")]
    assert "leg b" not in body and "leg c" not in body and "stage_b" not in body
    assert text.count("stage_b ;;") == 1 and 'go_b "${3:-}"' in text.split("stage_b ;;")[0].splitlines()[-1]


def test_a_rehearsal_variable_refuses_every_launching_command(tmp_path):
    for cmd in ("ready t o", "stage-a t o", "stage-b t o g", "resume a 1 1000000 t o"):
        rc, status = driver(tmp_path, f"main {cmd}")
        assert rc == 1 and "a rehearsal variable is set" in status.splitlines()[-1]


def test_every_rehearsal_variable_of_the_driver_is_in_that_refusal():
    text = (HERE / "launch_driver.sh").read_text()
    import re
    names = set(re.findall(r"\$\{(GROW1_[A-Z_]+):-", text))
    refusal = next(line for line in text.splitlines() if "a rehearsal variable is set" in line)
    assert names and all(f"${{{n}:-}}" in refusal for n in names)
