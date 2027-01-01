"""SAMPLE-TUNE, Amendment 1 (AMENDMENT.md): what a resume of a half-finished fork needs, and how three guards are read across it.
CPU only, no model, no game; it reads no win or evaluation figure and writes only into the archive folder it is given. The
registration's own guards (../sample_tune_2026-12-31, and COOL's under them) are loaded by path and never changed.

    python resume_tools.py pick    <fork run dir> [--step <N>]                 # the save a resume would use, as JSON
    python resume_tools.py argv    <registered argv file> <save zip>           # the resume command's arguments
    python resume_tools.py record  <W> <N> <session> <fork run dir> <save zip> # before a resume: what it starts from
    python resume_tools.py combine <W> <N>                                     # the sessions' logs as one log
    python resume_tools.py starts  <W> <N> <fork run dir>
    python resume_tools.py config  <COOL archive metadata.json> <fork metadata.json>
    python resume_tools.py teams   <W> <N> <fork run dir>
    python resume_tools.py ended   <W> <N> <fork run dir>                      # how the fork's last launch ended
    python resume_tools.py spent   <W> [<N>]                                   # launcher seconds so far
"""
import copy
import importlib.util
import json
import os
import re
import sys
import time
import zipfile
from pathlib import Path

HERE = Path(__file__).resolve().parent
REG = HERE.parent / "sample_tune_2026-12-31"


def _load(name):
    spec = importlib.util.spec_from_file_location(f"samp_{name}", REG / f"{name}.py")
    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)
    return mod


LG, CD = _load("lever_guard"), _load("config_diff")
COOL = LG.COOL
ZIP_PARTS = {"policy.pth", "policy.optimizer.pth", "data"}
#: a session's process numbers in the combined log are written `<session><8 digits>`: two boots can hand out one number twice
PID_PAD = 8


def _write(path, text):
    tmp = Path(f"{path}.tmp")
    with open(tmp, "w", encoding="utf-8") as f:
        f.write(text)
        f.flush()
        os.fsync(f.fileno())
    os.replace(tmp, path)


# ------------------------------------------------------------------------------------------------ the save
def save_problems(zip_path):
    """``(problems, facts)`` for one save: COOL PREREG §5.4's rule, plus that the files are whole."""
    z = Path(zip_path)
    facts = {"zip": str(z)}
    if z.name == COOL.EXCEPTION_ZIP:
        return [f"{z.name} is a crash's save: never resumed (COOL PREREG §5.4)"], facts
    probs = []
    for path, parts in ((z, ZIP_PARTS), (z.with_suffix(".magnet.pt"), set())):
        try:
            with zipfile.ZipFile(path) as f:
                bad = f.testzip()
                lost = parts - set(f.namelist())
            if bad or lost:
                probs.append(f"{path.name} is damaged ({bad or 'it lacks ' + ', '.join(sorted(lost))})")
        except (OSError, zipfile.BadZipFile) as e:
            probs.append(f"{path.name} cannot be read ({type(e).__name__})")
    try:
        d = json.loads(z.with_suffix(".json").read_text())
    except (OSError, ValueError) as e:
        return probs + [f"{z.stem}.json cannot be read ({type(e).__name__})"], facts
    step, lr = d.get("num_timesteps"), d.get("lr")
    facts.update(step=step, lr=lr, handoff_lr=d.get("handoff_lr"), git_hash=d.get("git_hash"))
    if not COOL._close(d.get("handoff_lr"), COOL.HANDOFF):
        probs.append(f"{z.stem}.json carries handoff_lr {d.get('handoff_lr')!r}, not {COOL.HANDOFF!r}")
    if d.get("git_hash") != CD.TUNE_PIN:
        probs.append(f"{z.stem}.json was written at {d.get('git_hash')!r}, not at the training pin")
    if not isinstance(step, int) or not COOL.START < step < COOL.TARGET:
        probs.append(f"{z.stem}.json's step {step!r} is not inside the fork ({COOL.START:,} to {COOL.TARGET:,})")
    else:        # the rate it was saved at is the schedule's own, at most two updates behind its step, the guard's own band
        lo, hi = COOL.cosine(step) * (1 - COOL.TOL), COOL.cosine(step - COOL.LAG_ROWS * COOL.UPDATE) * (1 + COOL.TOL)
        facts["schedule_lr_at_step"] = COOL.cosine(step)
        if not (isinstance(lr, float) and lo <= lr <= hi):
            probs.append(f"{z.stem}.json's rate {lr!r} is off the schedule at its step ([{lo:.4e}, {hi:.4e}])")
    return probs, facts


def saves(run_dir):
    run = Path(run_dir)
    return sorted([*run.glob("checkpoints/checkpoint_*.zip"), *run.glob("final_model_interrupted.zip")])


def pick(run_dir, step=None):
    """The sound save with the most steps (or the one at ``step``): ``(facts or None, every refused save's problems)``."""
    sound, refused = [], {}
    for z in saves(run_dir):
        probs, facts = save_problems(z)
        if probs:
            refused[z.name] = probs
        elif step is None or facts["step"] == step:
            sound.append(facts)
    best = max(sound, key=lambda f: (f["step"], "interrupted" not in f["zip"])) if sound else None
    return best, refused


def resume_argv(text, zip_path):
    """The registered argv with the value of ``--model`` replaced, and nothing else (H1's approved form)."""
    toks = text.split()
    if toks.count("--model") != 1:
        raise ValueError("the registered argv does not hold --model exactly once")
    toks[toks.index("--model") + 1] = str(zip_path)
    return " ".join(toks)


# --------------------------------------------------------------------------------------------- the sessions
def session_files(w, n):
    """``[(session, launcher log, child-argv record)]`` in order; ``[]`` for a fork that was never resumed."""
    out = []
    for p in Path(w).glob(f"launch_s738{n}.session*.launcher.log"):
        k = int(re.search(r"\.session(\d+)\.", p.name).group(1))
        out.append((k, p, Path(w) / f"launch_s738{n}.session{k}.childargv.txt"))
    return sorted(out)


def combined(w, n):
    """The fork's launcher logs and child records as ONE of each, in session order."""
    log, argv = [], []
    for k, lf, af in session_files(w, n):
        a, b = lf.read_text(errors="replace"), (af.read_text(errors="replace") if af.exists() else "")
        if k > 1:
            a = re.sub(r"Child PID (\d+) started", lambda m: f"Child PID {k}{int(m[1]):0{PID_PAD}d} started", a)
            b = re.sub(r"(?m)^(\S+ \S+) child (\d+): ", lambda m: f"{m[1]} child {k}{int(m[2]):0{PID_PAD}d}: ", b)
        log.append(a if a.endswith("\n") or not a else a + "\n")
        argv.append(b if b.endswith("\n") or not b else b + "\n")
    return "".join(log), "".join(argv)


def resumes(w, n):
    return [json.loads(p.read_text()) for p in sorted(Path(w).glob(f"resume_s738{n}.session*.json"))]


def record(w, n, session, run_dir, zip_path):
    """What a resume starts from, kept outside the run dir (the run's own record is rewritten by the resume)."""
    probs, facts = save_problems(zip_path)
    if probs:
        raise ValueError("; ".join(probs))
    meta = json.loads((Path(run_dir) / "metadata.json").read_text())
    table = meta.get("team_win_rates") or {}
    try:
        tb = COOL._own_rows(run_dir)[0]
    except Exception:  # noqa: BLE001  the figure is a disclosure; a torn event file never stops a resume
        tb = []
    rec = {**facts, "session": int(session), "at": time.strftime("%F %T"), "cli_args_model_before": meta["cli_args"]["model"],
           "team_table_step": int(table["step"]), "last_logged_update_step": tb[-1][0] if tb else None}
    rec["steps_trained_twice"] = max(0, max(rec["team_table_step"], rec["last_logged_update_step"] or 0) - facts["step"])
    _write(Path(w) / f"pre_resume_s738{n}.session{session}.metadata.json", json.dumps(meta))
    _write(Path(w) / f"resume_s738{n}.session{session}.json", json.dumps(rec, indent=1) + "\n")
    return rec


# ---------------------------------------------------------------------------------- three guards across a restart
def starts_problems(w, n, run_dir):
    """The registered ``starts`` rule over every session. A resumed save's start rate is read from the record made before the
    resume when there is one (the boundary step thins the run dir's own copies)."""
    kept = {r["zip"]: r["handoff_lr"] for r in resumes(w, n)}

    def sidecar(z):
        if z in kept:
            return kept[z]
        try:
            return json.loads(Path(z).with_suffix(".json").read_text()).get("handoff_lr")
        except (OSError, ValueError):
            return None
    log, argv = combined(w, n)
    return LG.judge_starts(log, argv, run_dir, parents=COOL.PARENTS, sidecar=sidecar)


def undo_restart(ctl, fork):
    """``(problems, the fork's record with the restart's three known traces put back)``. Closed list, from H1's fork 3 (the
    one fork of these lineages that was resumed): the role, the label of where three knobs were read, and ``model``."""
    fork = copy.deepcopy(fork)
    a, b = ctl["cli_args"], fork["cli_args"]
    probs = []
    role = (a.get("_recipe_record_role"), b.get("_recipe_record_role"))
    if role != ("fork", "restart"):
        probs.append(f"_recipe_record_role is {role!r}, not ('fork', 'restart')")
    plain = [[k, v, str(src).replace("parent ", "", 1)] for k, v, src in a.get("_recipe_record_inherited") or []]
    got = [list(e) for e in b.get("_recipe_record_inherited") or []]
    if got != plain:
        probs.append(f"_recipe_record_inherited is {got!r}, not the control's knobs and values read from the run's own record")
    z, run = Path(str(b.get("model"))), Path(str(b.get("run_dir")))
    if z.name == COOL.EXCEPTION_ZIP or not (z.parent in (run, run / "checkpoints") and z.suffix == ".zip"):
        probs.append(f"model is {str(z)!r}, not a save of the fork's own run dir")
    for k in ("_recipe_record_role", "_recipe_record_inherited", "model"):
        b[k] = copy.deepcopy(a.get(k))
    return probs, fork


def teams_problems(ctl, fork, recs):
    """The registered ratio, per step REALLY played into the table: a resume from a save behind the table plays those steps again
    (their games count twice), one from a save ahead of it lost the games between (they were never counted)."""
    t = fork["team_win_rates"]
    span = int(t["step"]) - COOL.fork_step_of(fork) + sum(r["team_table_step"] - r["step"] for r in recs)
    if span <= 0:
        raise ValueError(f"the steps the team record covers are {span}")
    r = (1e6 * int(t["n_games"]) / span) / LG.tracked_rate(ctl)
    ok = LG.RATIO_BAND[0] <= r <= LG.RATIO_BAND[1]
    return ([] if ok else [f"the fork's games on tracked pool teams are {r:.3f} of the control's a step played, outside "
                           f"{LG.RATIO_BAND}"]), r


# ------------------------------------------------------------------------------------------- the launcher hours
LINE = re.compile(r"^(\S+ \S+) SAMPW: (START|RESUME|END|CLOSED) s738(\d)[:\s](.*)$")


def launches(w):
    """Every launch on the driver's record: ``{fork, began, seconds or None, exit or None}``, in order."""
    out = []
    for ln in (Path(w) / "driver.status").read_text().splitlines():
        m = LINE.match(ln)
        if not m:
            continue
        at, verb, n, rest = m.groups()
        if verb in ("START", "RESUME"):
            out.append({"fork": int(n), "began": at, "seconds": None, "exit": None, "closed": False})
            continue
        s = re.search(r"after (\d+) s", rest)
        opened = [x for x in out if x["fork"] == int(n) and x["seconds"] is None]
        if s and opened:
            e = re.search(r"launcher exit (-?\d+)", rest)
            opened[-1].update(seconds=int(s.group(1)), exit=int(e.group(1)) if e else None, closed=verb == "CLOSED")
    return out


def last_sign(w, n, run_dir):
    """The last moment the fork's launch is known to have lived: the newest write to its run dir or its launcher log."""
    run = Path(run_dir)
    logs = [p for _k, p, _a in session_files(w, n)] or [p for p in [Path(w) / f"launch_s738{n}.launcher.log"] if p.exists()]
    return max(p.stat().st_mtime for p in [*run.glob("*"), *run.glob("checkpoints/*"), *run.glob("tb/*"), *logs])


def main(argv):
    step = None
    if "--step" in argv:
        i = argv.index("--step")
        step = int(argv[i + 1])
        del argv[i:i + 2]
    verb, a = (argv[0] if argv else ""), argv[1:]
    if verb == "pick" and len(a) == 1:
        best, refused = pick(a[0], step)
        for name, probs in refused.items():
            print(f"  not used: {name}: {'; '.join(probs)}", file=sys.stderr)
        print(json.dumps(best) if best else "NO SOUND SAVE")
        return 0 if best else 1
    if verb == "argv" and len(a) == 2:
        print(resume_argv(open(a[0]).read(), a[1]))
        return 0
    if verb == "record" and len(a) == 5:
        r = record(a[0], a[1], a[2], a[3], a[4])
        print(f"from {Path(r['zip']).name} at step {r['step']:,}; about {r['steps_trained_twice']:,} steps are trained twice")
        return 0
    if verb == "combine" and len(a) == 2:
        if session_files(*a):
            log, childargv = combined(*a)
            _write(Path(a[0]) / f"launch_s738{a[1]}.launcher.log", log)
            _write(Path(a[0]) / f"launch_s738{a[1]}.childargv.txt", childargv)
        return 0
    if verb == "starts" and len(a) == 3:
        probs, lines = starts_problems(*a)
        print("\n".join(lines))
        return COOL._finish(probs, "every start was handed both schedule flags and both team-mix flags, and every restart "
                                   "resumed a save that carries the schedule's start")
    if verb == "config" and len(a) == 2:
        ctl, fork = (json.load(open(p)) for p in a)
        probs, plain = undo_restart(ctl, fork)
        if probs:
            print("CONFIG-DIFF FAIL (the restart's own traces): " + "; ".join(probs))
            return 1
        print("  the restart's three traces are as Amendment 1 lists them; with them put back, the registered comparison:")
        return CD.judge_metadata(ctl, plain)
    if verb == "teams" and len(a) == 3:
        run = Path(a[2])
        ctl = json.load(open(LG.CTL / run.name.replace("rb_samp_", "rb_cool_") / "metadata.json"))
        probs, r = teams_problems(ctl, json.load(open(run / "metadata.json")), resumes(a[0], a[1]))
        return COOL._finish(probs, f"tracked pool games a step played are {r:.3f} of the control's (registered: about {LG.RATIO})")
    if verb == "ended" and len(a) == 3:
        mine = [x for x in launches(a[0]) if x["fork"] == int(a[1])]
        if not mine:
            print("never")
        elif mine[-1]["closed"]:
            print("closed")                     # a power cut, already accounted for
        elif mine[-1]["seconds"] is not None:
            print(f"exit {mine[-1]['exit']}")
        else:
            began = time.mktime(time.strptime(mine[-1]["began"], "%Y-%m-%d %H:%M:%S"))
            print(f"cut {max(0, round(last_sign(*a) - began))}")
        return 0
    if verb == "spent" and len(a) in (1, 2):
        ls = [x for x in launches(a[0]) if len(a) == 1 or x["fork"] == int(a[1])]
        print(sum(x["seconds"] or 0 for x in ls))
        return 0
    print(__doc__)
    return 2


if __name__ == "__main__":
    sys.exit(main(sys.argv[1:]))
