"""PLAIN-1's looks (PREREG §5, §7): plan, play and decide them with BOUNDARY-1's own kit, `main.b1.fresh`.

    python plain1_look.py plan    --look 50M --out <W>      # CPU: guards every run, writes one folder a cross; exit 3 = REFUSED
    python plain1_look.py play    --work <W> --device cuda  # inside the lease; each cross in the pin's checkout; resumable
    python plain1_look.py decide  --work <W>                # ONCE: <W>/result/{inputs,verdict}.json, and the outcome
    python plain1_look.py recheck --work <W>                # the outcome again from inputs.json alone; exit 3 = differs

Run from MAIN at the commit that holds this registration, PYTHONPATH=<main>/src.

THE CROSSES OF A LOOK (rows = the three plain runs, columns = three banked runs; every file is a run's first checkpoint at or
after the named step, the kit's rule), as Amendment 1 of 2026-12-25 has them:
  steps        both sides at the look's step, all four panels; the banked files must be the bytes BOUNDARY-1's look read
  steps_<m>M   both sides at m, for every other curve and level point of plain1_rule, the three U panels
  gpu_<m>M     the plain runs at the three level points, the control at plain1_rule.CONTROL_AT (0.668 x m, the profile's ratio). DECIDES
  gpurun_<m>M  only if the runs' own step times (the kit's registered meter over 10M to 50M) give a ratio more than 0.05 from 0.668
  games_<m>M   only if the games per decision differ by more than 5 %: the control at the first 1M mark at or after that ratio x m
  wide         REPORTED, 100M only: against BOUNDARY-1's W (our design at the SAME width and depth), both sides at the look's step, U
  yard         REPORTED, 100M only: the control at the look's step against the control at its equal-GPU-time step, U: what the bought steps are worth
               to an arm that learns as well a game (X78's yardstick)
A point another look has played is read from the ledger, never played twice (one request id a point).
Everything the kit guards is guarded by the kit's own functions; nothing here changes a panel, a pair count or a seed. One guard
differs (Amendment 4, 2026-12-27): a plain run whose last process is phase 2's resume is guarded by resume_guard.plain1_guard,
which does not compare two cli_args keys the resume rewrites and checks what they stand for instead (its docstring); it reaches
F.plan / F.check_sides through their `guard=` parameter, which the kit marks TESTS ONLY, because src/main/b1 is frozen.

THE COMPILE CACHE (Amendment 2, 2026-12-26; operational): `play` declares ONE compile cache a look, <W>/play_compile_cache, to its play
children only (GEN3AI_COMPILE_CACHE_DIR, TORCHINDUCTOR_CACHE_DIR, TRITON_CACHE_DIR): without it every panel process compiled into a
private temp cache deleted at its exit (X78's look: about 11 of each panel's 14 minutes). The driver exports nothing, so a training
run keeps its own per-run cache. A resumed `play` of the same look reuses the same folder. No rule, panel, seed or pair count changes.
"""
import argparse
import json
import math
import os
import subprocess
import sys
from fractions import Fraction
from pathlib import Path

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))
import plain1_rule as RULE  # noqa: E402
import resume_guard as RG  # noqa: E402

from main.b1 import arms as A  # noqa: E402
from main.b1 import cross as X  # noqa: E402
from main.b1 import fresh as F  # noqa: E402
from main.b1 import fresh_rule as FR  # noqa: E402
from main.b1 import look as K  # noqa: E402
from main.b1 import lr_report as LR  # noqa: E402

M = 1_000_000
STEP = {"50M": 50 * M, "100M": 100 * M}
U_PANELS = tuple(X.VIEWS["U"])
B1_LOOK = {k: HERE.parent / "q6n_policy_readout_fresh_2026-11-20" / f"b1_look_{k}.json" for k in STEP}
GAMES, DECISIONS = "rust_env/games_ended", "rollout/collect_decisions"
GAMES_BAND = (Fraction(95, 100), Fraction(105, 100))
RHO_BAND = Fraction(5, 100)
WIDE = ("w", "W")          # the REPORTED cross's arm: BOUNDARY-1's kit name and label
RULE_TEXT = ("plain1_2026-12-24/PREREG.md §5: the plain arm against a banked BOUNDARY-1 cell on panel {p}, {n} mirrored pairs a cell; "
             "decided by plain1_rule.py on U (level and slope), never by b1_fresh_cell")


class Refused(Exception):
    pass


def memoise_rows():
    """`plan` guards the same runs at five to seven steps, and each guard parses a run's whole event log again (≈ 50 s for C's
    300M). One parse a run a process; every caller gets its own copy. No guard changes."""
    import copy
    import main.x35.tbrows as T
    real, seen = T.load_segments, {}

    def load(run_dir, tags, **kw):
        k = (str(run_dir), tuple(tags), tuple(sorted(kw.items())))
        if k not in seen:
            seen[k] = real(run_dir, tags, **kw)
        return copy.deepcopy(seen[k])
    T.load_segments = load


def totals(run_dir, step):
    """(games, decisions) one run has trained on up to `step`: its own rows, a resume's superseded rows removed."""
    s, _sup, _f, _d = LR.load_tags(run_dir, {GAMES, DECISIONS}.__contains__)
    if not s.get(GAMES) or max(s[GAMES]) < step:
        raise Refused(f"{run_dir.name}: its {GAMES} rows do not reach {step:,}")
    return (sum(Fraction(v) for k, v in s[GAMES].items() if k <= step),
            sum(Fraction(v) for k, v in s[DECISIONS].items() if k <= step), s[GAMES])


def equal_games(models, spec, step):
    """The two arms' games per decision at `step`, and their exact ratio (plain over control)."""
    fresh = [totals(models / r.run, step) for r in spec.fresh]
    ctl = [totals(models / r.run, step) for r in F.banked_runs(spec)]
    ratio = (sum(g / d for g, d, _ in fresh) / 3) / (sum(g / d for g, d, _ in ctl) / 3)
    return ratio, {"games_per_decision_ratio": float(ratio), "plain_games": [int(g) for g, _, _ in fresh], "control_games": [int(g) for g, _, _ in ctl]}


def mark(x, m):
    """The first 1M mark at or after x times m million steps (exact), inside the control's bank."""
    c = math.ceil(Fraction(x) * m) * M
    if not 0 < c <= 300 * M:
        raise Refused(f"ratio {float(x):.3f} at {m}M needs the control at {c:,}")
    return c


def write(out, doc, panels):
    out.mkdir(parents=True, exist_ok=True)
    doc["plain1_panels"] = list(panels)
    (out / "cells_plan.json").write_text(json.dumps(doc["cells"], indent=1))
    (out / "look.json").write_text(json.dumps(doc, indent=1, default=str))


def rename(doc, tag):
    """This registration's own request ids and rule text on the kit's document."""
    for p in X.PANELS:
        doc["names"][p]["request"] = f"b1fresh_plain1_{tag}_{p}"
        doc["names"][p]["rule"] = RULE_TEXT.format(p=p, n=X.PAIRS[p])
    doc["plain1_cross"] = tag
    return doc


def pair_doc(models, spec, lc, look, tag, fresh_at, banked_at):
    facts, probs = F.check_sides(models, spec, lc, {FR.FRESH: fresh_at, FR.BANKED: banked_at}, None, guard=RG.plain1_guard(spec, lc))
    if probs:
        raise Refused(f"{tag}: " + "; ".join(probs))
    ident = {"checked": False, "why": "no BOUNDARY-1 look read the control at this step"}
    return rename(F.look_doc(spec, look, fresh_at, lc, facts, ident, None), tag)


def wide_doc(models, spec, lc, look, resolver, step, plain_facts):
    levers = {k: F._json(v) for k, v in resolver([A.build_argv(WIDE[0], A.SEEDS[WIDE[0]][0], spec.pin, STEP["50M"])])[0].items()
              if k in K.CONFIG_KEYS}
    facts = {FR.FRESH: [dict(f) for f in plain_facts], FR.BANKED: []}
    probs = []
    from utils.hashing import sha256_file
    for s in A.SEEDS[WIDE[0]]:
        name = A.run_name(WIDE[0], s)
        p, f = K.check_run(models / name, WIDE[1], s, spec.pin, step, levers)
        probs += [f"{name}: {x}" for x in p]
        if not p:
            f = {k: v for k, v in f.items() if not k.startswith("_")}
            facts[FR.BANKED].append(dict(f, run=name, seed=s, sha256=sha256_file(f["checkpoint"])))
    if probs:
        raise Refused("wide: " + "; ".join(probs))
    doc = F.look_doc(spec, look, step, lc, facts, {"checked": False, "why": "REPORTED cross against BOUNDARY-1's W"}, None)
    doc["banked_arm"] = WIDE[1]
    return rename(doc, f"wide_{look.lower()}")


def yard_doc(spec, lc, look, top, at_gpu):
    """The control's own files at the look's step (rows) and at its equal-GPU-time step (columns)."""
    facts = {FR.FRESH: [dict(f, run=f["run"] + "_late") for f in top["runs"][FR.BANKED]], FR.BANKED: [dict(f) for f in at_gpu["runs"][FR.BANKED]]}
    return rename(F.look_doc(spec, look, STEP[look], lc, facts, {"checked": False, "why": "REPORTED: the control against itself"}, None), f"yard_{look.lower()}")


def plan(a):
    memoise_rows()
    models, spec = F._models(), F.load_arm(HERE / "fresh_arm_plain1.json")
    resolver = F.pin_tree_resolver(a.pin_tree, spec.pin)
    out, step, top = Path(a.out), STEP[a.look], STEP[a.look] // M
    lc0 = F.lever_check(spec, resolver)              # Amendment 4: the guard needs it; F.plan computes the same one again
    if not lc0["ok"]:
        raise Refused("steps: " + "; ".join(f"lever check: {p}" for p in lc0["problems"]))
    doc, probs = F.plan(models, spec, a.look, resolver, b1_look=json.loads(B1_LOOK[a.look].read_text()),
                        guard=RG.plain1_guard(spec, lc0))
    if doc is None:
        raise Refused("steps: " + "; ".join(probs))
    lc, plain = doc["lever_check"], [dict(f) for f in doc["runs"][FR.FRESH]]
    if json.dumps(lc, sort_keys=True, default=str) != json.dumps(lc0, sort_keys=True, default=str):
        raise Refused("steps: the lever check moved between two readings at the pin")
    write(out / "steps", rename(doc, f"steps_{top}m"), X.PANELS)
    for m in sorted({*RULE.POINTS[a.look], *RULE.LEVELS[a.look]} - {top}):
        write(out / f"steps_{m}M", pair_doc(models, spec, lc, a.look, f"steps_{m}m", m * M, m * M), U_PANELS)
    for m in RULE.LEVELS[a.look]:
        d = pair_doc(models, spec, lc, a.look, f"gpu_{m}m", m * M, RULE.CONTROL_AT[m] * M)
        write(out / f"gpu_{m}M", d, U_PANELS)
    rho, meter = F.gpu_time_rho(models, spec, None)
    ratio, games = equal_games(models, spec, step)
    rec = {"look": a.look, "step": step, "rho_profile": RULE.RHO, "rho_runs": float(rho), "step_time": meter, "games": games,
           "control_at": {str(m): RULE.CONTROL_AT[m] for m in RULE.LEVELS[a.look]}}
    if abs(rho - Fraction(str(RULE.RHO))) > RHO_BAND:
        rec["control_at_rho_runs"] = {str(m): mark(rho, m) // M for m in RULE.LEVELS[a.look]}
        for m in RULE.LEVELS[a.look]:
            write(out / f"gpurun_{m}M", pair_doc(models, spec, lc, a.look, f"gpurun_{m}m", m * M, mark(rho, m)), U_PANELS)
    if not GAMES_BAND[0] <= ratio <= GAMES_BAND[1]:
        rec["control_at_equal_games"] = {str(m): mark(ratio, m) // M for m in RULE.LEVELS[a.look]}
        for m in RULE.LEVELS[a.look]:
            write(out / f"games_{m}M", pair_doc(models, spec, lc, a.look, f"games_{m}m", m * M, mark(ratio, m)), U_PANELS)
    for name, make in () if a.look == "50M" and not a.with_reported else (("wide", lambda: wide_doc(models, spec, lc, a.look, resolver, step, plain)), ("yard", lambda: yard_doc(spec, lc, a.look, doc, d))):
        try:                                             # REPORTED: neither ever holds a look
            write(out / name, make(), U_PANELS)
            rec[name] = "planned"
        except (Refused, X.CrossInputError) as e:
            rec[name] = f"NOT PLANNED: {e}"
    (out / "plan.json").write_text(json.dumps(rec, indent=1, default=str))
    print(json.dumps({k: v for k, v in rec.items() if k != "step_time"}, default=str))
    return 0


CACHE_DIR = "play_compile_cache"


def cache_env(work):
    """The look's ONE compile cache (Amendment 2), as the three variables `agents.model.compile_cache` reads: a parent that
    declares the root and the Inductor dir makes every compile site of its children use them (`ensure_hermetic_cache`)."""
    c = Path(work).resolve() / CACHE_DIR
    c.mkdir(exist_ok=True)
    return {"GEN3AI_COMPILE_CACHE_DIR": str(c), "TORCHINDUCTOR_CACHE_DIR": str(c / "inductor"), "TRITON_CACHE_DIR": str(c / "triton")}


def crosses(work):
    order = [f"{k}_{m}M" for k in ("gpu", "gpurun", "steps", "games") for m in range(1, 101)] + ["steps", "wide", "yard"]
    return [work / d for d in order if (work / d / "look.json").exists()]


def play(a):
    """The kit's own commands, one cross after another, this registration's panels only. A finished cross is a marker."""
    work, pin_dir = Path(a.work).resolve(), Path(a.pin_dir).resolve()
    ledger = Path(a.ledger) if a.ledger else None
    pairs = {p: a.rehearsal_pairs for p in X.PANELS} if a.rehearsal_pairs else None
    if pairs and ledger is None:
        raise Refused("--rehearsal-pairs plays into its own --ledger only")
    py = os.environ.get("GEN3AI_PYTHON") or sys.executable
    env = dict(os.environ, PYTHONPATH=str(pin_dir / "src"), GEN3AI_SHARED_COMPILE_CACHE="0", **cache_env(work))
    agent = None
    if a.device == "cpu":
        from utils.core_split import agent_cpus
        env["CUDA_VISIBLE_DEVICES"], agent = "", agent_cpus()
    for d in crosses(work):
        doc = json.loads((d / "look.json").read_text())
        bad = F.tree_problems(pin_dir, doc["pin"])
        if bad:
            raise Refused("; ".join(bad))
        if (d / "played").exists():
            continue
        for panel, what, argv in F.play_commands(doc, d, pin_dir, a.device, py=py, ledger=ledger, agent_cpus=agent, pairs=pairs):
            if panel not in doc["plain1_panels"]:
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
    """(panel -> 3 x 3 list of the plain run's scores in %, reasons) of one cross, by the kit's ledger read and cell rules."""
    from main.h2h import panel as PN
    doc = json.loads((d / "look.json").read_text())
    cells, rows = F.ledger_rows(root, doc)
    want = doc["plain1_panels"]
    reasons = [r for r in K.row_problems({p: rows[p] for p in want}, str(doc["pin"]), {p: PN.panel_team_set_id(p) for p in X.PANELS})]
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
    """The outcome from the input document alone."""
    if inp["reasons"]:
        return {"look": inp["look"], "outcome": "INCONCLUSIVE", "reasons": inp["reasons"]}
    import numpy as np
    look, c = inp["look"], inp["crosses"]
    top = STEP[look] // M

    def points(kind):
        got = {int(n.split("_")[1][:-1]): view(v, "U") for n, v in c.items() if n.startswith(kind + "_")}
        return got or None
    got = RULE.decide(look, {**points("steps"), top: view(c["steps"], "U")}, points("gpu"), points("gpurun"), points("games"))
    got["REPORTED"] = {"steps_by_view": {v: RULE.interval(np.asarray(view(c["steps"], v)) - 50.0, RULE.FLOOR) for v in X.VIEWS}, "plan": inp["plan"]}
    fam = np.asarray(view(c["steps"], "home72")) - np.asarray(view(c["steps"], "U"))
    got["REPORTED"]["home72_minus_U"] = RULE.interval(fam, RULE.TAU)
    for n in ("wide", "yard"):
        got["REPORTED"][n] = (RULE.interval(np.asarray(view(c[n], "U")) - 50.0, RULE.FLOOR) if n in c else {"not_read": inp.get(n + "_not_read", ["not planned"])})
    return got


def decide(a):
    work = Path(a.work).resolve()
    res = work / "result"
    if (res / "verdict.json").exists():
        raise Refused(f"{res / 'verdict.json'} exists: a look is decided once (recheck re-decides it)")
    root = Path(a.ledger) if a.ledger else F._models() / "_ledger"
    pairs = {p: a.rehearsal_pairs for p in X.PANELS} if a.rehearsal_pairs else None
    plan_doc = json.loads((work / "plan.json").read_text())
    inp = {"schema": "gen3_plain1_look_v1", "look": plan_doc["look"], "crosses": {}, "files": {}, "reasons": [],
           "plan": {k: v for k, v in plan_doc.items() if k != "step_time"}}
    for d in crosses(work):
        got, why, files = score(d, root, pairs)
        if d.name in ("wide", "yard") and why:          # a REPORTED cross never makes the look INCONCLUSIVE
            inp[d.name + "_not_read"] = why
            continue
        inp["reasons"] += why
        inp["crosses"][d.name], inp["files"][d.name] = got, files
    out = decision(inp)
    res.mkdir(exist_ok=True)
    (res / "inputs.json").write_text(json.dumps(inp, indent=1, default=str))
    (res / "verdict.json").write_text(json.dumps(out, indent=1, default=str))
    print(out["outcome"], "|", out.get("per_game"))
    return 0


def recheck(a):
    res = Path(a.work) / "result"
    got = json.loads(json.dumps(decision(json.loads((res / "inputs.json").read_text())), default=str))
    print(got["outcome"])
    return 0 if got == json.loads((res / "verdict.json").read_text()) else 3


def main(argv=None):
    ap = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    sub = ap.add_subparsers(dest="cmd", required=True)
    pin = "/home/goodlad/dev/gen3ai-worktrees/b1_look_pin"
    p = sub.add_parser("plan")
    p.add_argument("--look", required=True, choices=tuple(STEP))
    p.add_argument("--out", required=True)
    p.add_argument("--pin-tree", default=pin)
    p.add_argument("--with-reported", action="store_true", help="the rehearsal: plan wide and yard at 50M too")
    y = sub.add_parser("play")
    y.add_argument("--device", required=True, choices=("cuda", "cpu"))
    y.add_argument("--pin-dir", default=pin)
    d, r = sub.add_parser("decide"), sub.add_parser("recheck")
    for q in (y, d, r):
        q.add_argument("--work", required=True)
    for q in (y, d):
        q.add_argument("--ledger", help="another ledger root (the rehearsal's)")
        q.add_argument("--rehearsal-pairs", type=int, help="the rehearsal's pairs a cell, never a look's")
    a = ap.parse_args(argv)
    try:
        return {"plan": plan, "play": play, "decide": decide, "recheck": recheck}[a.cmd](a)
    except (Refused, F.FreshError, K.LookError, A.ArmError, X.CrossInputError, LR.ReportError, OSError, ValueError, KeyError) as e:
        print(f"REFUSED: {type(e).__name__}: {e}", file=sys.stderr)
        return 3


if __name__ == "__main__":
    sys.exit(main())
