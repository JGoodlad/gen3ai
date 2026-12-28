"""GROW-1's guards that a run IS the registered run (§6), read from the processes, their logs and their records.

    python grow1_guard.py expect <argv file> <run dir> <out.json>                      # BEFORE a launch: its first child's argv
    python grow1_guard.py starts <that json> <childargv file> <run dir>                # every child start so far
    python grow1_guard.py lines  <a|a2|b|c> <argv file> <launcher log> <starts>        # what each start of this launch printed
    python grow1_guard.py record <a|a2|b|c> <argv file> <run dir> --registered <argv file> --pin-tree <dir> [--step N] [--parent-sha256 S]
    python grow1_guard.py live   <a|a2|b|c> <argv file> <run dir>                      # the logged rows so far
    python grow1_guard.py pace   <run dir>                                             # REPORTED, never a problem

Exit 0 = sound, 3 = a PROBLEM line says which guard failed; anything else = the guard could not run (the driver HOLDs on it too).
``<argv file>`` is the launch's own filled argv. Legs: ``a`` a fresh student, ``a2`` its second 20M, ``b`` the anchored fork, ``c``
the second fork. ``--registered``: the argv that CREATED the run (a second 20M or a resume by hand has its own). Adapted from ``../plain1_2026-12-24/arm_guard.py``. Run from MAIN with PYTHONPATH=<main>/src; it prints no result.

``expect`` + ``starts``: the first child's argv, token for token, is the registered one, plus (on a ``--model`` launch) every recorded knob it
leaves untyped, which the launcher passes TYPED (``materialize_recorded_recipe``, its own code), plus ``--run-dir``; a later one is
what the launcher's own code (``resume_child_args``) builds from the registered argv and a file of the run's OWN folder, which is never
a crash's forensic save (``final_model_exception.zip`` counts only while latest.txt names it: the committed save of an exit-6 stop).
``lines`` (from the launcher's log): stage A shows the ``[TEACHER]`` line of ITS teacher and the teacher's T2 slot group at every start; stage B the anchor
(b) or the trailing magnet (c), no teacher, and a self-play pool that is not empty: a poolless fork plays bots only (§3.4).
``record``: the argv resolved at the pin against ``metadata.json`` and ``model_config.json`` through ``main.b1.resumed`` (a fresh
run), or the parent's record with the typed flags laid over it (a fork); the pin, the command, the lineage, K9(b), 6,258,079
trained parameters, every float finite. ``live``: the logged rate never above 6e-4, and 6.977e-5 at a fork's first update; free device memory never under 512 MiB; the
anchor's weight equals 1 - age / 10M; a stage-A student that has met no opponent but bots by 6M steps, or a fork that meets
none in its first three rollouts; in ``c`` a trailing magnet that is not refreshed, or the entropy under half its value at the anchor's end."""
import argparse
import io
import json
import re
import shlex
import sys
import zipfile
from pathlib import Path

LAUNCHER_ONLY = ("--restart-interval-hours", "--pin-commit")
PARAMS, FREE_MIB = 6_258_079, 512.0
BOTS_ONLY_UNTIL = 6_000_000
FORKS = ("b", "c")
FORENSIC = "final_model_exception.zip"
#: a fork's cli_args that a fork neither types nor inherits (the lever's own flags and the team mix)
NOT_CARRIED = {"online_teacher": None, "online_teacher_sha256": None, "online_teacher_obs_gap": None, "team_mix": None, "team_mix_sides": None}


def child_tokens(argv_file):
    t = Path(argv_file).read_text().split()
    if [x for x in t if "@" in x and x.startswith("@")]:
        raise SystemExit(f"{argv_file}: a placeholder is not filled")
    for f in LAUNCHER_ONLY:
        i = t.index(f)
        del t[i:i + 2]
    return t


def value(argv, flag):
    return argv[argv.index(flag) + 1] if flag in argv and argv.index(flag) + 1 < len(argv) else None


# ------------------------------------------------------------------------------------------------------ starts
def expect(argv_file, run_dir, out):
    from main.train.recipe_surface import materialize_recorded_recipe
    run = str(Path(run_dir).resolve())
    Path(out).write_text(json.dumps([*materialize_recorded_recipe(child_tokens(argv_file), run)[0], "--run-dir", run], indent=0) + "\n")
    return []


def starts(expected_file, child_file, run_dir):
    from main.launcher.checkpoint import resume_child_args
    run, first, probs = Path(run_dir).resolve(), json.loads(Path(expected_file).read_text()), []
    lines = [ln for ln in Path(child_file).read_text().splitlines() if ln.strip()]
    if not lines:
        return ["no child start is recorded"]
    for n, ln in enumerate(lines, 1):
        m = re.match(r"^\S+ \S+ child (\d+): (.*)$", ln)
        if not m or m.group(2).startswith("UNCAPTURED"):
            probs.append(f"start {n}: its argv was not captured")
            continue
        got = m.group(2).split()[2:]                       # the interpreter and the trainer's script
        if n == 1:
            if got != first:
                probs.append(f"start 1 is not the registered argv: {difference(first, got)}")
            continue
        model = value(got, "--model")
        if model is None:
            probs.append(f"start {n} carries no --model: a restart from step 0")
            continue
        p = Path(model).resolve()
        if run not in p.parents:
            probs.append(f"start {n} resumes {model}, not a file of {run.name}")
        elif "aborted" in p.name:
            probs.append(f"start {n} resumes {p.name}: an aborted save")
        elif p.name == FORENSIC and _latest(run) != FORENSIC:
            probs.append(f"start {n} resumes {p.name}, a crash's forensic save (latest.txt names {_latest(run)!r})")
        expected, _removed = resume_child_args(first, model, str(run))
        if got != expected:
            probs.append(f"start {n} is not the launcher's own restart of the registered argv: {difference(expected, got)}")
    return probs


def _latest(run):
    try:
        return (run / "latest.txt").read_text().strip()
    except OSError:
        return None


def difference(want, got):
    k = next((i for i, (a, b) in enumerate(zip(want, got)) if a != b), min(len(want), len(got)))
    return f"{len(got)} tokens for {len(want)}, first difference at {k}: {got[k:k + 2]} for {want[k:k + 2]}"


# ------------------------------------------------------------------------------------------------------- lines
def lines(leg, argv_file, launcher_log, n_starts):
    # the trainer's startup lines reach the LAUNCHER's log; launcher_child.full.log holds none of them (the CPU rehearsal, 2026-12-28)
    t, text, n, probs = child_tokens(argv_file), Path(launcher_log).read_text(errors="replace"), int(n_starts), []
    up = re.findall(r"T2 up in [0-9.]+s: \d+ slot group\(s\) \[(.*?)\], trainee", text)

    def need(what, count):
        if count < n:
            probs.append(f"{count} {what} for {n} start(s)")
    need("'T2 up' line(s)", len(up))
    need("'5 cross-run opponent(s)' line(s)", text.count("[STABLE] 5 cross-run opponent(s)"))
    teacher = [g for g in up if "('teacher" in g]
    if leg not in FORKS:
        want = f"[TEACHER] --online-teacher {value(t, '--online-teacher')} (sha256 {value(t, '--online-teacher-sha256')[:16]}"
        need("[TEACHER] line(s) naming the registered teacher", text.count(want))
        need("T2 start(s) with the teacher's slot group", len(teacher))
        return probs
    if teacher or "[TEACHER] --online-teacher" in text:
        probs.append("a teacher is served in stage B")
    coef, anneal = float(value(t, "--magnet-kl-coef")), int(value(t, "--magnet-anneal-steps"))
    head = f"[MAGNET] --magnet-kl-coef {coef:g}" + (f" --magnet-anneal-steps {anneal:,}: " if anneal else ": loss += ")
    need(f"line(s) '{head}...'", text.count(head))
    pools = re.findall(r"\[SELFPLAY\] Pool has (\d+) snapshots, .*?self_play_fraction=(\d+)%", text)
    need("self-play pool line(s)", len(pools))
    probs += [f"start {i}: the pool holds {a} snapshots and self-play opens at {b} %: this fork would play bots"
              for i, (a, b) in enumerate(pools, 1) if int(a) < 1 or int(b) < 50]
    return probs


# ------------------------------------------------------------------------------------------------------ record
def typed(tokens):
    """{dest: parsed value} of the flags the argv types, by the trainer's own parser."""
    from main.train.parser import build_parser
    p = build_parser()
    ns = vars(p.parse_args(list(tokens)))
    return {p._option_string_actions[x].dest: ns[p._option_string_actions[x].dest] for x in tokens if x in p._option_string_actions}


def same(a, b):
    return json.loads(json.dumps(a, default=str)) == json.loads(json.dumps(b, default=str))


def fork_problems(tokens, md, mc, parent_md, parent_mc):
    """A fork's record against its PARENT's with the typed flags laid over it."""
    from main.b1 import resumed as R
    from main.train.launch_flags import PER_LAUNCH
    cli, par, t = md.get("cli_args") or {}, parent_md.get("cli_args") or {}, typed(tokens)
    skip = {k for k in set(PER_LAUNCH) | set(R.rewrites()) if k not in t} | {"model", "run_dir", "batch_size", "n_steps", "arch_source"}
    skip |= {k for k in t if k in PER_LAUNCH and k != "steps"}               # a launch's own acts: a restart need not repeat them (`live` reads the rate)
    want = {**par, **NOT_CARRIED, **t}
    probs = [f"cli_args.{k} {cli.get(k)!r}, not {want.get(k)!r} ({'typed' if k in t else 'inherited'})"
             for k in sorted(set(want) | set(cli)) if not k.startswith("_") and k not in skip and not same(cli.get(k), want.get(k))]
    for k in sorted((set(mc) | set(parent_mc)) - {"arch_source"}):
        w = t.get(k, parent_mc.get(k))
        if not same(mc.get(k), w):
            probs.append(f"model_config.json {k} {mc.get(k)!r}, not {w!r}")
    return probs


def weights(path):
    import torch
    z = zipfile.ZipFile(path)
    sd = torch.load(io.BytesIO(z.read("policy.pth")), map_location="cpu", weights_only=False)
    probs = [f"non-finite: {k}" for k, v in sd.items() if torch.is_tensor(v) and v.is_floating_point() and not bool(torch.isfinite(v).all())]
    opt = torch.load(io.BytesIO(z.read("policy.optimizer.pth")), map_location="cpu", weights_only=False)
    n = sum(int(s["exp_avg"].numel()) for s in opt["state"].values())       # one entry a trained parameter: no alias, no buffer
    return probs + ([] if n == PARAMS else [f"the optimizer trains {n:,} parameters, not {PARAMS:,}"])


def record(leg, argv_file, run_dir, registered, pin_tree, step, parent_sha):
    from main.b1 import fresh as F
    from main.b1 import look as K
    from main.b1 import resumed as R
    run, raw, probs = Path(run_dir), Path(argv_file).read_text().split(), []
    own = Path(registered).read_text().split()
    pin, tokens = value(own, "--pin-commit"), child_tokens(registered)
    md, mc = (json.loads((run / f).read_text()) for f in ("metadata.json", "model_config.json"))
    if step is None:
        z, n = run / "final_model.zip", int(md["num_timesteps"])
        side = json.loads(z.with_suffix(".json").read_text())
        if n < int(value(raw, "--steps")):
            probs.append(f"the final is at step {n:,}, under the target {value(raw, '--steps')}")
    else:
        z, n, why = K.find_checkpoint(run, step)
        if z is None:
            return [why]
        side = json.loads(z.with_suffix(".json").read_text())
    probs += [f"{w}: commit {h}, not the pin {pin[:12]}" for w, h in
              [("pin_history", e.get("git_hash")) for e in md.get("pin_history") or [{}]] + [(z.name, side.get("git_hash"))] if h != pin]
    if shlex.split(str(md.get("original_command") or ""))[1:] != own:
        probs.append("original_command is not the registered launch")
    lin = md.get("lineage") or {}
    if leg in FORKS:
        par = lin.get("fork_parent") or {}
        if lin.get("role") != "fork" or not parent_sha or par.get("sha256") != parent_sha:
            probs.append(f"lineage: role {lin.get('role')!r}, parent {str(par.get('sha256'))[:12]}, not a fork of the banked {str(parent_sha)[:12]}")
        if lin.get("teachers") or lin.get("online_teacher") or md.get("online_teacher"):
            probs.append("a stage-B run records an online teacher")
        else:
            src = Path(str(par.get("run_dir")))
            pmd = json.loads((src / "metadata.json").read_text())
            if md.get("batch_size") != pmd.get("batch_size"):
                probs.append(f"the micro-batch is {md.get('batch_size')!r}, not the parent's {pmd.get('batch_size')!r}")
            probs += fork_problems(tokens, md, mc, pmd, json.loads((src / "model_config.json").read_text()))
    else:
        if str(md.get("batch_size")) != value(tokens, "--batch-size"):
            probs.append(f"the micro-batch is {md.get('batch_size')!r}, not the registered {value(tokens, '--batch-size')}")
        ns = F.pin_tree_resolver(pin_tree, pin)([own])[0]
        from main.train.launch_flags import PER_LAUNCH
        kind = R.process_kind(md.get("cli_args") or {})
        skip = {"run_dir", "model", "steps"} | (set() if kind == "fresh" else set(PER_LAUNCH) | {k for k in ns if k.endswith("_source")} | {"batch_size", "n_steps"})
        probs += R.expected_problems(md, {k: v for k, v in ns.items() if k not in skip})
        probs += R.architecture_problems(run, {k: v for k, v in ns.items() if k in R.recorded_fields()})
        rec = lin.get("online_teacher") or {}
        gap = rec.get("obs_semantics_gap") or {}
        got = (lin.get("role"), lin.get("fork_parent"), rec.get("sha256"), gap.get("trained"), gap.get("current"), rec.get("policy_coef"), rec.get("value_coef"))
        want = ("fresh", None, value(tokens, "--online-teacher-sha256"), 151, 168, 1.0, 0.5)
        if got != want:
            probs.append(f"lineage: (role, parent, teacher, gap from, gap to, coefficients) {got}, not {want}")
    bad = K.k9b_problem(K.k9b_read(run, n))
    return probs + ([bad] if bad else []) + weights(z)


# -------------------------------------------------------------------------------------------------------- live
def live(leg, argv_file, run_dir):
    from main.ops.run_ref import scalar_events
    tags = {"lr": "train/learning_rate", "free": "lifecycle/cuda_device_free_mib", "coef": "train/magnet_coef", "age": "magnet/age_steps",
            "ent": "train/entropy_loss", "p2": "rust_env/p2_policy_decisions"}
    ev = scalar_events(Path(run_dir), list(tags.values()))
    v = {k: [(int(e.step), float(e.value)) for e in ev.get(t, [])] for k, t in tags.items()}
    t = child_tokens(argv_file)
    return live_problems(leg, v, max_lr=float(value(t, "--max-lr") or 6e-4), fork_lr=float(value(t, "--fork-lr") or 0),
                         anneal=int(value(t, "--magnet-anneal-steps") or 10_000_000), cuda=value(t, "--device") == "cuda")


def live_problems(leg, v, *, max_lr=6e-4, fork_lr=0.0, anneal=10_000_000, cuda=True):
    probs = [f"the logged rate is {x:.3e} at step {s:,}, over the ceiling {max_lr:g}" for s, x in v["lr"] if x > max_lr * (1 + 1e-6)][:1]
    probs += [f"{x:.0f} MiB of the card are free at step {s:,}, under {FREE_MIB:.0f}" for s, x in v["free"] if cuda and x < FREE_MIB][:1]
    met, seen = [s for s, x in v["p2"] if x > 0], [s for s, _x in v["p2"]]
    if leg == "a" and not met and seen and seen[-1] >= BOTS_ONLY_UNTIL:
        probs.append(f"no game against a network by step {seen[-1]:,}: the student never cleared 55 % against the bots (§3.4)")
    if leg != "a" and len(seen) >= 3 and not met:
        probs.append(f"no game against a network in the first {len(seen)} rollouts: this leg plays bots only")
    if leg == "b":
        ages = v["age"]
        if fork_lr and v["lr"] and abs(v["lr"][0][1] - fork_lr) > 1e-9:
            probs.append(f"the first logged rate is {v['lr'][0][1]:.4e}, not the fork's {fork_lr:.4e}")
        for k, (s, x) in enumerate(v["coef"]):
            last = k + 1 == len(v["coef"]) and k > 0 and v["coef"][k - 1][0] == s        # a launch's final dump: this rollout's own update
            prior = [a for st, a in ages if (st <= s if last else st < s)]
            if prior and abs(x - max(0.0, 1.0 - prior[-1] / anneal)) > 1e-5:
                probs.append(f"train/magnet_coef {x:.6f} at step {s:,}: the anchor is {prior[-1]:,.0f} steps old, so {max(0.0, 1.0 - prior[-1] / anneal):.6f}")
                break
    if leg == "c":
        # leg c loads b's expired anchor; after its first update the magnet is the student itself, refreshed every 2M (no weight is logged)
        probs += [f"the trailing magnet is {x:,.0f} steps old at step {s:,}: it was not refreshed at its 2M cadence" for s, x in v["age"][2:] if x > 2_200_000][:1]
        e = [abs(x) for _s, x in v["ent"]]
        if len(e) >= 15 and sum(e[-10:]) / 10 < 0.5 * sum(e[:5]) / 5:
            probs.append(f"entropy {sum(e[-10:]) / 10:.3f} over the last ten updates, under half its {sum(e[:5]) / 5:.3f} at the anchor's end")
    print(f"live: {len(v['lr'])} updates to step {max([s for s, _ in v['lr']] or [0]):,}; rate {v['lr'][-1][1] if v['lr'] else float('nan'):.2e}; least free "
          f"{min([x for _s, x in v['free']] or [float('nan')]):.0f} MiB, since networks play {min([x for s, x in v['free'] if met and s >= met[0]] or [float('nan')]):.0f}; "
          f"first game against a network by step {met[0] if met else None}")
    return probs


def pace(run_dir):
    import statistics
    from main.ops.run_ref import scalar_events
    ev = scalar_events(Path(run_dir), ["rollout/collect_ms", "train/train_ms", "rust_env/p2_policy_decisions"])
    c = {e.step: (e.wall_time, e.value) for e in ev.get("rollout/collect_ms", [])}
    st = sorted(c)
    for what, on in (("bots alone", False), ("with networks", True)):
        steps = {e.step for e in ev.get("rust_env/p2_policy_decisions", []) if (e.value > 0) == on}
        gap = [(c[b][0] - c[a][0]) for a, b in zip(st, st[1:]) if b in steps][1:]
        if gap:
            print(f"PACE {what}: cycle {statistics.median(gap):.1f} s, collect {statistics.median(c[s][1] for s in steps if s in c) / 1000:.1f} s over {len(gap)} cycles")
    return []


def main(argv=None):
    ap = argparse.ArgumentParser()
    sub = ap.add_subparsers(dest="cmd", required=True)
    legs = ("a", "a2", "b", "c")
    p = sub.add_parser("expect")
    for x in ("argv_file", "run_dir", "out"):
        p.add_argument(x)
    p = sub.add_parser("starts")
    for x in ("expected_file", "child_file", "run_dir"):
        p.add_argument(x)
    for name, extra in (("lines", ("launcher_log", "n_starts")), ("record", ("run_dir",)), ("live", ("run_dir",))):
        p = sub.add_parser(name)
        p.add_argument("leg", choices=legs)
        p.add_argument("argv_file")
        for x in extra:
            p.add_argument(x)
        if name == "record":
            p.add_argument("--registered", required=True)
            p.add_argument("--pin-tree", required=True)
            p.add_argument("--step", type=int)
            p.add_argument("--parent-sha256", dest="parent_sha")
    sub.add_parser("pace").add_argument("run_dir")
    kw = vars(ap.parse_args(argv))
    cmd = kw.pop("cmd")
    probs = {"expect": expect, "starts": starts, "lines": lines, "record": record, "live": live, "pace": pace}[cmd](**kw)
    for q in probs:
        print("PROBLEM:", q)
    print(f"GROW1-GUARD {cmd}: {'OK' if not probs else 'FAIL'}")
    return 0 if not probs else 3


if __name__ == "__main__":
    sys.exit(main())
