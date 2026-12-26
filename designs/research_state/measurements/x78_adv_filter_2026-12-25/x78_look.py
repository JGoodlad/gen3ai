"""X78's one look (PREREG §5, §7): plan, play and decide it with BOUNDARY-1's own kit, `main.b1.fresh`. PLAIN-1's look tool
(../plain1_2026-12-24/plain1_look.py) with an arm whose TRAINING pin is not the control's, three time points and the critic guard.

    python x78_look.py lever-check                          # the resolved config of every run at the arm's pin -> lever_check_x78.json; exit 3 = FAIL
    python x78_look.py check-run --run rb_x78_s5401 [--step N]   # the kit's guards on one filtered run
    python x78_look.py plan    --out <W>                    # CPU: guards every run, writes one folder a cross; exit 3 = REFUSED
    python x78_look.py play    --work <W> --device cuda     # inside the lease, in the PLAY pin's checkout; resumable
    python x78_look.py decide  --work <W>                   # ONCE: <W>/result/{inputs,verdict}.json, and the outcome
    python x78_look.py recheck --work <W>                   # the outcome again from inputs.json alone; exit 3 = differs

Run from MAIN at the commit that holds this registration, PYTHONPATH=<main>/src.

THE CROSSES (rows = the three filtered runs, columns = the three control runs; a file is a run's first checkpoint at or after the
named step, the kit's rule), m = 30, 40, 50 (millions of the arm's steps):
  steps_<m>M   both sides at m, the three U panels (50M: home72 too, REPORTED); at 50M the control's files must be the bytes BOUNDARY-1 read
  gpu_<m>M     the arm at m, the control at the first 1M multiple at or after rho x m, U
  yard         REPORTED: the control at 50M against the control at its gpu_50M step, U: what the bought steps were worth to an arm that
               learns as well a game
rho = the LARGER of two readings of the kit's registered step-time meter over 10M to 50M (`rho_of`): the runs' own seconds a step,
and the same with collection charged to both arms at the control's measured time (the filter does not touch collection, so a faster
box today may not be credited to it). The larger rho gives the control more steps.

THE TWO PINS. The arm trains at ARM_PIN (the control's launch pin plus the filter's one commit); the control trained at B1_PIN and
every game is played at B1_PIN by one engine. The kit's loader refuses such an arm file (FRAME §2 item 1), so `load` validates it as
the kit does with the control's pin in its place and then sets the arm's pin; each side is guarded at its own pin. PREREG §3 says why
this control may serve. Everything else guarded by the kit is guarded by its own functions.

THE PROVENANCE WAIVER (PREREG §12, Amendment 1, 2026-12-26). The kit's cross-run guard compares each run's last process with the
first control run's, and two of those keys are provenance stamps, `arch_source` and `recipe_source` = "production_config@<blob>":
the git blob of designs/production_config.json at the run's own pin. The two pins' files differ by the filter's own default, so the
stamps can never match here. `waived_cross` (check_sides' own `cross=` hook, so the sha256 and duplicate-checkpoint guards still run)
drops exactly the kit's string "<arm run>: its last process differs from <control>'s in ['arch_source', 'recipe_source'] (beyond its
own keys and the declared lever)" for the three registered arm runs, and only after it has checked both stamps on all six runs' own
recorded processes and that the two pins' parsed files differ in exactly recipe.fresh.adv_filter_fraction (absent -> 1.0). Any
other difference, value or string refuses as before; a missing run fact waives nothing. The waiver is written into plan.json.
"""
import argparse
import dataclasses
import json
import math
import os
import subprocess
import sys
from fractions import Fraction
from pathlib import Path

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))
import x78_guard as G  # noqa: E402
import x78_rule as RULE  # noqa: E402

from main.b1 import arms as A  # noqa: E402
from main.b1 import cross as X  # noqa: E402
from main.b1 import fresh as F  # noqa: E402
from main.b1 import fresh_rule as FR  # noqa: E402
from main.b1 import look as K  # noqa: E402
from main.b1 import lr_report as LR  # noqa: E402

M = 1_000_000
LOOK, END = "50M", 50 * M
U_PANELS = tuple(X.VIEWS["U"])
ARM_FILE = HERE / "fresh_arm_x78.json"
B1_LOOK = HERE.parent / "q6n_policy_readout_fresh_2026-11-20" / "b1_look_50M.json"
WT = Path("/home/goodlad/dev/gen3ai-worktrees")
ARM_TREE, PLAY_TREE = WT / "x78_pin", WT / "b1_look_pin"
GAMES, DECISIONS = "rust_env/games_ended", "rollout/collect_decisions"
RULE_TEXT = ("x78_adv_filter_2026-12-25/PREREG.md §5: the filtered arm against BOUNDARY-1's control on panel {p}, {n} mirrored pairs a cell; "
             "decided by x78_rule.py on U, never by b1_fresh_cell")


class Refused(Exception):
    pass


def load(path=ARM_FILE):
    doc = json.loads(Path(path).read_text())
    spec = F.arm_from_doc(dict(doc, pin=F.B1_LAUNCH_PIN))
    return dataclasses.replace(spec, pin=doc["pin"])


def played_as(spec):
    """The same arm under the pin its games are played at: what the look documents carry."""
    return dataclasses.replace(spec, pin=F.B1_LAUNCH_PIN)


def guard(spec, lc, k9b=None):
    def g(side, run_dir, run, step):
        if side == FR.BANKED:
            return K.check_run(run_dir, spec.banked_arm, run.seed, F.B1_LAUNCH_PIN, step, lc["banked_levers"], k9b)
        return F.check_cell_run(run_dir, run, pin=spec.pin, step=step, argvs=[F.fresh_argv(spec, run, s) for s in A.PHASE_STEPS],
                                expected=lc["expected"][run.run], k9b=k9b)
    return g


# ------------------------------------------------------------------------------------------------ the provenance waiver (§12 Amendment 1)
WAIVER_KEYS = ("arch_source", "recipe_source")
ARM_STAMP, CONTROL_STAMP = "production_config@d22145ff7843", "production_config@8a9be0753ba9"
CONFIG_PATH = "designs/production_config.json"
CONFIG_DIFF = [["recipe.fresh.adv_filter_fraction", "absent", 1.0]]
WAIVED = []


def git_show(pin, path):
    return subprocess.run(["git", "-C", str(HERE), "show", f"{pin}:{path}"], capture_output=True, text=True, check=True).stdout


def git_blob(pin, path):
    return subprocess.run(["git", "-C", str(HERE), "rev-parse", f"{pin}:{path}"], capture_output=True, text=True,
                          check=True).stdout.strip()


def leaf_diff(a, b, path=""):
    """Every leaf where two parsed JSON documents differ, as [path, value at a or "absent", value at b or "absent"]."""
    if isinstance(a, dict) and isinstance(b, dict):
        out = []
        for k in sorted(set(a) | set(b), key=str):
            q = f"{path}.{k}" if path else str(k)
            if k not in a:
                out.append([q, "absent", b[k]])
            elif k not in b:
                out.append([q, a[k], "absent"])
            else:
                out.extend(leaf_diff(a[k], b[k], q))
        return out
    return [] if json.dumps(a, sort_keys=True) == json.dumps(b, sort_keys=True) else [[path, a, b]]


def config_waiver(arm_pin, control_pin, show=git_show, blob=git_blob):
    """The two pins' production_config.json: the blobs the stamps name, and a parsed difference of exactly CONFIG_DIFF."""
    bad = [f"{CONFIG_PATH} at {pin[:8]} is blob {blob(pin, CONFIG_PATH)[:12]}, not the stamp's {stamp.split('@')[1]}"
           for pin, stamp in ((arm_pin, ARM_STAMP), (control_pin, CONTROL_STAMP))
           if not blob(pin, CONFIG_PATH).startswith(stamp.split("@")[1])]
    diff = leaf_diff(json.loads(show(control_pin, CONFIG_PATH)), json.loads(show(arm_pin, CONFIG_PATH)))
    if json.dumps(diff) != json.dumps(CONFIG_DIFF):
        bad.append(f"{CONFIG_PATH} differs between the pins in {json.dumps(diff)}, not exactly {json.dumps(CONFIG_DIFF)}")
    if bad:
        raise Refused("the provenance waiver: " + "; ".join(bad))
    return diff


def waived_cross(spec, facts, where, control_pin=F.B1_LAUNCH_PIN, show=git_show, blob=git_blob, kit=None):
    """check_sides' ``cross=``: the kit's cross_problems, less the three registered stamp strings (module docstring)."""
    kit = kit or F.cross_problems
    have = {f["run"]: f for s in FR.SIDES for f in facts[s]}
    arm_runs, ctl_runs = [r.run for r in spec.fresh], [r.run for r in F.banked_runs(spec, None)]
    if not all(r in have and "_cli" in have[r] for r in arm_runs + ctl_runs):
        return kit(spec, facts)              # another guard already failed: its reason stands, nothing is waived
    bad = [f"{r}: {k} is {have[r]['_cli'].get(k)!r}, not {want!r}"
           for runs, want in ((arm_runs, ARM_STAMP), (ctl_runs, CONTROL_STAMP)) for r in runs for k in WAIVER_KEYS
           if have[r]["_cli"].get(k) != want]
    if bad:
        raise Refused("the provenance waiver: " + "; ".join(bad))
    diff = config_waiver(spec.pin, control_pin, show, blob)
    control = next(f["run"] for f in facts[FR.BANKED] if "_cli" in f)
    want = {f"{r}: its last process differs from {control}'s in {list(WAIVER_KEYS)} (beyond its own keys and the declared lever)"
            for r in arm_runs}
    probs = kit(spec, facts)
    dropped = sorted(p for p in probs if p in want)
    if dropped != sorted(want):
        raise Refused(f"the provenance waiver: {len(dropped)} of the {len(want)} expected stamp strings in the kit's cross-run "
                      f"guard; the recorded stamps and the kit disagree: " + "; ".join(probs))
    WAIVED.append({"arm_at": where[0], "control_at": where[1], "config_diff": diff, "dropped": dropped})
    return [p for p in probs if p not in want]


def waiver_record(spec, control_pin=F.B1_LAUNCH_PIN):
    return {"amendment": "PREREG §12, Amendment 1 (2026-12-26)", "keys": list(WAIVER_KEYS), "arm_stamp": ARM_STAMP,
            "control_stamp": CONTROL_STAMP, "arm_pin": spec.pin, "control_pin": control_pin, "config_path": CONFIG_PATH,
            "config_diff": CONFIG_DIFF, "crosses": list(WAIVED)}


def checked_lever(spec, tree):
    lc = F.lever_check(spec, F.pin_tree_resolver(tree, spec.pin))
    if not lc["ok"]:
        raise Refused("lever check: " + "; ".join(lc["problems"]))
    return lc


def memoise_rows():
    """`plan` guards the same runs at several steps and each guard parses a run's whole event log again. One parse a run a process."""
    import copy
    import main.x35.tbrows as T
    real, seen = T.load_segments, {}

    def segs(run_dir, tags, **kw):
        k = (str(run_dir), tuple(tags), tuple(sorted(kw.items())))
        if k not in seen:
            seen[k] = real(run_dir, tags, **kw)
        return copy.deepcopy(seen[k])
    T.load_segments = segs


# ------------------------------------------------------------------------------------------------ rho, the reported meters
def rho_of(models, spec):
    rho, rec = F.gpu_time_rho(models, spec, None)
    runs = rec["runs"]

    def mean(side, key):
        return sum(Fraction(r[key]).limit_denominator(10 ** 9) / Fraction(r["median_dsteps"]).limit_denominator(10 ** 9) for r in runs[side]) / len(runs[side])
    ua, uc, cc = mean(FR.FRESH, "median_update_s"), mean(FR.BANKED, "median_update_s"), mean(FR.BANKED, "median_collect_s")
    held = (ua + cc) / (uc + cc)
    return max(rho, held), {"rho_runs": float(rho), "rho_control_collection": float(held), "rho": float(max(rho, held)), "meter": rec}


def reported(models, spec):
    """REPORTED, never deciding: the controller's rate and KL, entropy, and games a decision, each run's median over 25M to 50M."""
    import statistics
    tags = {LR.LR_TAG, LR.KL_TAG, LR.ENTROPY_LOSS_TAG, GAMES, DECISIONS, "adv_filter/win_label_kept_minus_all", "adv_filter/abs_adv_threshold"}
    out = {}
    for r in [*spec.fresh, *F.banked_runs(spec)]:
        s, *_ = LR.load_tags(models / r.run, tags.__contains__)
        w = {t: [float(v) for k, v in s.get(t, {}).items() if 25 * M <= k <= END] for t in tags}
        out[r.run] = {t: statistics.median(v) if v else None for t, v in w.items() if t not in (GAMES, DECISIONS)}
        out[r.run]["games_per_1k_decisions"] = 1000 * sum(w[GAMES]) / sum(w[DECISIONS]) if w[DECISIONS] and sum(w[DECISIONS]) else None
    return out


# ------------------------------------------------------------------------------------------------ plan
def write(out, doc, panels, tag):
    for p in X.PANELS:
        doc["names"][p]["request"] = f"b1fresh_x78_{tag}_{p}"
        doc["names"][p]["rule"] = RULE_TEXT.format(p=p, n=X.PAIRS[p])
    doc["x78_cross"], doc["x78_panels"] = tag, list(panels)
    out.mkdir(parents=True, exist_ok=True)
    (out / "cells_plan.json").write_text(json.dumps(doc["cells"], indent=1))
    (out / "look.json").write_text(json.dumps(doc, indent=1, default=str))


def pair_doc(models, spec, lc, arm_at, ctl_at):
    facts, probs = F.check_sides(models, spec, lc, {FR.FRESH: arm_at, FR.BANKED: ctl_at}, None, guard=guard(spec, lc),
                                 cross=lambda s, f: waived_cross(s, f, (arm_at, ctl_at)))
    if probs:
        raise Refused(f"arm at {arm_at:,}, control at {ctl_at:,}: " + "; ".join(probs))
    return F.look_doc(played_as(spec), LOOK, arm_at, lc, facts, {"checked": False, "why": "no BOUNDARY-1 look read the control at this step"}, None)


def yard_doc(spec, lc, at50, gpu50):
    """The control's own files at 50M (rows) and at its equal-GPU-time step (columns)."""
    facts = {FR.FRESH: [dict(f, run=f["run"] + "_at50M") for f in at50["runs"][FR.BANKED]],
             FR.BANKED: [dict(f) for f in gpu50["runs"][FR.BANKED]]}
    return F.look_doc(played_as(spec), LOOK, END, lc, facts, {"checked": False, "why": "REPORTED: the control against itself"}, None)


def plan(a):
    memoise_rows()
    models, spec = F._models(), load()
    lc = checked_lever(spec, a.arm_tree)
    out = Path(a.out)
    rho, rec = rho_of(models, spec)
    docs, steps = {}, {}
    for m in RULE.POINTS:
        c = math.ceil(rho * m) * M
        if c >= m * M:
            raise Refused(f"rho {float(rho):.3f}: at {m}M the arm is not cheaper by a checkpoint")
        steps[m] = c
        docs[f"steps_{m}M"], docs[f"gpu_{m}M"] = pair_doc(models, spec, lc, m * M, m * M), pair_doc(models, spec, lc, m * M, c)
    top = docs["steps_50M"]
    bad = F.b1_look_problems(json.loads(B1_LOOK.read_text()), played_as(spec), LOOK, top["runs"][FR.BANKED])
    if bad:
        raise Refused("; ".join(bad))
    for name, doc in docs.items():
        write(out / name, doc, X.PANELS if name == "steps_50M" else U_PANELS, name.lower())
    write(out / "yard", yard_doc(spec, lc, docs["steps_50M"], docs["gpu_50M"]), U_PANELS, "yard")
    for r in spec.fresh:
        bad = G.lever(models / r.run)
        if bad:
            raise Refused(f"{r.run}: the lever was not effective: " + "; ".join(bad))
    rec.update(control_steps={str(m): c for m, c in steps.items()}, reported=reported(models, spec),
               provenance_waiver=waiver_record(spec))
    (out / "plan.json").write_text(json.dumps(rec, indent=1, default=str))
    print(json.dumps({k: rec[k] for k in ("rho_runs", "rho_control_collection", "rho", "control_steps")}))
    return 0


# ------------------------------------------------------------------------------------------------ play, decide
def crosses(work):
    order = [f"{k}_{m}M" for m in RULE.POINTS for k in ("gpu", "steps")] + ["yard"]
    return [work / d for d in order if (work / d / "look.json").exists()]


def play(a):
    work, pin_dir = Path(a.work).resolve(), Path(a.pin_dir).resolve()
    ledger = Path(a.ledger) if a.ledger else None
    pairs = {p: a.rehearsal_pairs for p in X.PANELS} if a.rehearsal_pairs else None
    if pairs and ledger is None:
        raise Refused("--rehearsal-pairs plays into its own --ledger only")
    py = os.environ.get("GEN3AI_PYTHON") or sys.executable
    env, agent = dict(os.environ, PYTHONPATH=str(pin_dir / "src"), GEN3AI_SHARED_COMPILE_CACHE="0"), None
    if a.device == "cpu":
        from utils.core_split import agent_cpus
        env["CUDA_VISIBLE_DEVICES"], agent = "", agent_cpus()
    for d in crosses(work):
        doc = json.loads((d / "look.json").read_text())
        bad = F.tree_problems(pin_dir, doc["pin"])
        if bad:
            raise Refused("; ".join(bad))
        if (d / "played").exists() or (a.only and d.name != a.only):
            continue
        for panel, what, argv in F.play_commands(doc, d, pin_dir, a.device, py=py, ledger=ledger, agent_cpus=agent, pairs=pairs):
            if panel not in doc["x78_panels"]:
                continue
            F._log(d / "run.log", f"{d.name} {panel}: {what}")
            with (d / "run.log").open("a") as fh:
                rc = subprocess.run(argv, cwd=str(pin_dir), env=env, stdout=fh, stderr=subprocess.STDOUT, check=False).returncode
            if rc != 0:
                print(f"HOLD: {d.name} {panel}: {what} exited {rc} (see {d / 'run.log'})", file=sys.stderr)
                return 4
        (d / "played").write_text("ok\n")
    print("played")
    return 0


def score(d, root, pairs):
    """(panel -> 3 x 3 list of the row file's scores in %, reasons, files) of one cross, by the kit's ledger read and cell rules."""
    from main.h2h import panel as PN
    doc = json.loads((d / "look.json").read_text())
    cells, rows = F.ledger_rows(root, doc)
    want = doc["x78_panels"]
    reasons = list(K.row_problems({p: rows[p] for p in want}, str(doc["pin"]), {p: PN.panel_team_set_id(p) for p in X.PANELS}))
    design = FR.design_of({s: [f["run"] for f in doc["runs"][s]] for s in FR.SIDES})
    run_of = {f["sha256"]: f["run"] for s in FR.SIDES for f in doc["runs"][s]}
    out = {}
    for p in want:
        got, why = X.scores_from_cells(cells[p], run_of, design, int((pairs or X.PAIRS)[p]))
        if got is None:
            reasons += [f"{p}: {w}" for w in why]
        else:
            out[p] = [[got[(r, c)] for c in design.runs[FR.BANKED]] for r in design.runs[FR.FRESH]]
    return out, [f"{d.name}: {r}" for r in reasons], {f["run"]: [f["steps"], f["sha256"]] for s in FR.SIDES for f in doc["runs"][s]}


def view(panels, name):
    w = X.VIEWS[name]
    return [[math.fsum(w[p] * panels[p][i][j] for p in w) for j in range(3)] for i in range(3)]


def decision(inp):
    """The outcome from the input document alone. The critic guard is read first and needs no game."""
    if inp["reasons"]:
        return {"outcome": "INCONCLUSIVE", "reasons": inp["reasons"], "critic": [dict(r, fails=RULE.critic_problems(r)) for r in inp["critic"]]}
    import numpy as np
    c = inp["crosses"]
    got = RULE.decide({m: view(c[f"gpu_{m}M"], "U") for m in RULE.POINTS}, {m: view(c[f"steps_{m}M"], "U") for m in RULE.POINTS}, inp["critic"])
    top = c["steps_50M"]
    got["REPORTED"] = {
        "steps_50M_by_view": {v: RULE.interval(np.asarray(view(top, v)) - 50.0) for v in X.VIEWS},
        "yard_U": RULE.interval(np.asarray(view(c["yard"], "U")) - 50.0) if "yard" in c else {"not_read": inp.get("yard_not_read", ["not played"])},
        "critic_runs": inp["critic"], "critic_control": inp["critic_control"], "plan": inp["plan"]}
    return got


def decide(a):
    work = Path(a.work).resolve()
    res = work / "result"
    if (res / "verdict.json").exists():
        raise Refused(f"{res / 'verdict.json'} exists: the look is decided once (recheck re-decides it)")
    root = Path(a.ledger) if a.ledger else F._models() / "_ledger"
    pairs = {p: a.rehearsal_pairs for p in X.PANELS} if a.rehearsal_pairs else None
    models, spec = F._models(), load()
    pl = json.loads((work / "plan.json").read_text())
    inp = {"schema": "gen3_x78_look_v1", "crosses": {}, "files": {}, "reasons": [],
           "critic": [G.critic(models / r.run) for r in spec.fresh], "critic_control": [G.critic(models / r.run) for r in F.banked_runs(spec)],
           "plan": {k: pl[k] for k in ("rho", "rho_runs", "rho_control_collection", "control_steps", "reported")}}
    names = {d.name for d in crosses(work)}
    inp["reasons"] += [f"{k}_{m}M: not planned" for m in RULE.POINTS for k in ("gpu", "steps") if f"{k}_{m}M" not in names]
    for d in crosses(work):
        got, why, files = score(d, root, pairs)
        if d.name == "yard" and why:          # the REPORTED cross never makes the look INCONCLUSIVE
            inp["yard_not_read"] = why
            continue
        inp["reasons"] += why
        inp["crosses"][d.name], inp["files"][d.name] = got, files
    out = decision(inp)
    res.mkdir(exist_ok=True)
    (res / "inputs.json").write_text(json.dumps(inp, indent=1, default=str))
    (res / "verdict.json").write_text(json.dumps(out, indent=1, default=str))
    print(out["outcome"])
    return 0


def recheck(a):
    res = Path(a.work) / "result"
    got = json.loads(json.dumps(decision(json.loads((res / "inputs.json").read_text())), default=str))
    print(got["outcome"])
    return 0 if got == json.loads((res / "verdict.json").read_text()) else 3


# ------------------------------------------------------------------------------------------------ one run
def lever_check(a):
    lc = F.lever_check(load(), F.pin_tree_resolver(a.arm_tree, load().pin))
    (HERE / "lever_check_x78.json").write_text(json.dumps(lc, indent=1, sort_keys=True) + "\n")
    print("LEVER-CHECK", "OK" if lc["ok"] else "FAIL: " + "; ".join(lc["problems"]), "| declared:", lc["declared_keys"])
    return 0 if lc["ok"] else 3


def check_run(a):
    spec = load()
    _side, run = F.find_run(spec, a.run)
    probs, facts = guard(spec, checked_lever(spec, a.arm_tree))(FR.FRESH, F._models() / run.run, run, a.step)
    print(json.dumps({"run": run.run, "step": a.step, "ok": not probs, "problems": probs,
                      "facts": {k: v for k, v in facts.items() if not k.startswith("_")}}, indent=1, default=str))
    return 0 if not probs else 3


def main(argv=None):
    ap = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    sub = ap.add_subparsers(dest="cmd", required=True)
    ps = {k: sub.add_parser(k) for k in ("lever-check", "check-run", "plan", "play", "decide", "recheck")}
    for k in ("lever-check", "check-run", "plan"):
        ps[k].add_argument("--arm-tree", default=str(ARM_TREE))
    ps["check-run"].add_argument("--run", required=True)
    ps["check-run"].add_argument("--step", type=int, default=M)
    ps["plan"].add_argument("--out", required=True)
    ps["play"].add_argument("--device", required=True, choices=("cuda", "cpu"))
    ps["play"].add_argument("--pin-dir", default=str(PLAY_TREE))
    ps["play"].add_argument("--only", help="one cross's folder name (the rehearsal's)")
    for k in ("play", "decide", "recheck"):
        ps[k].add_argument("--work", required=True)
    for k in ("play", "decide"):
        ps[k].add_argument("--ledger", help="another ledger root (the rehearsal's)")
        ps[k].add_argument("--rehearsal-pairs", type=int, help="the rehearsal's pairs a cell, never the look's")
    a = ap.parse_args(argv)
    try:
        return {"lever-check": lever_check, "check-run": check_run, "plan": plan, "play": play, "decide": decide, "recheck": recheck}[a.cmd](a)
    except (Refused, F.FreshError, K.LookError, A.ArmError, X.CrossInputError, LR.ReportError, OSError, ValueError, KeyError) as e:
        print(f"REFUSED: {type(e).__name__}: {e}", file=sys.stderr)
        return 3


if __name__ == "__main__":
    sys.exit(main())
