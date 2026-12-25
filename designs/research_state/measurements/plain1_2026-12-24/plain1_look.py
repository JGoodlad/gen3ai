"""PLAIN-1's looks (PREREG §5, §7): plan, play and decide them with BOUNDARY-1's own kit, `main.b1.fresh`.

    python plain1_look.py plan    --look 50M --out <W>      # CPU: guards every run, writes one folder a cross; exit 3 = REFUSED
    python plain1_look.py play    --work <W> --device cuda  # inside the lease; each cross in the pin's checkout; resumable
    python plain1_look.py decide  --work <W>                # ONCE: <W>/result/{inputs,verdict}.json, and the outcome
    python plain1_look.py recheck --work <W>                # the outcome again from inputs.json alone; exit 3 = differs

Run from MAIN at the commit that holds this registration, PYTHONPATH=<main>/src.

THE CROSSES OF A LOOK (rows = the three plain runs, columns = three banked runs; every file is a run's first checkpoint at or
after the named step, the kit's rule):
  curve_<m>M   m in plain1_rule.POINTS[look] below the look's step: both sides at m, the three U panels
  steps        both sides at the look's step, all four panels; the banked files must be the bytes BOUNDARY-1's look read
  gpu          the plain runs at the look's step, the control at the first 1M multiple at or after rho x step (rho = the
               kit's registered step-time meter over 10M to 50M); not played when that is the look's step
  games        only when the games per decision differ by more than 5 %: the control at the first 1M multiple by which its
               three runs' mean games reach the plain runs' at the look's step
  wide         REPORTED: against BOUNDARY-1's W (our design at the SAME width and depth), both sides at the look's step, U
A curve point another look has played is read from the ledger, never played twice (one request id a point).
Everything the kit guards is guarded by the kit's own functions; nothing here changes a guard, a panel, a pair count or a seed.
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
    """{ratio of games per decision, control step at equal games or None within the band}."""
    fresh = [totals(models / r.run, step) for r in spec.fresh]
    ctl = [totals(models / r.run, step) for r in F.banked_runs(spec)]
    ratio = (sum(g / d for g, d, _ in fresh) / 3) / (sum(g / d for g, d, _ in ctl) / 3)
    rec = {"games_per_decision_ratio": float(ratio), "plain_games": [int(g) for g, _, _ in fresh],
           "control_games": [int(g) for g, _, _ in ctl], "control_step": None}
    lo, hi = GAMES_BAND
    if lo <= ratio <= hi:
        return rec
    want = sum(g for g, _, _ in fresh) / 3
    m = M
    while sum(sum(Fraction(v) for k, v in rows.items() if k <= m) for _, _, rows in ctl) / 3 < want:
        m += M
        if m > 300 * M:
            raise Refused("the control's games at 300M do not reach the plain arm's")
    rec["control_step"] = m
    return rec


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
    facts, probs = F.check_sides(models, spec, lc, {FR.FRESH: fresh_at, FR.BANKED: banked_at}, None)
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


def plan(a):
    memoise_rows()
    models, spec = F._models(), F.load_arm(HERE / "fresh_arm_plain1.json")
    resolver = F.pin_tree_resolver(a.pin_tree, spec.pin)
    out, step = Path(a.out), STEP[a.look]
    doc, probs = F.plan(models, spec, a.look, resolver, b1_look=json.loads(B1_LOOK[a.look].read_text()))
    if doc is None:
        raise Refused("steps: " + "; ".join(probs))
    lc, plain = doc["lever_check"], doc["runs"][FR.FRESH]
    write(out / "steps", rename(doc, f"steps_{a.look.lower()}"), X.PANELS)
    for m in RULE.POINTS[a.look][:-1]:
        if m * M in STEP.values():      # the 100M look's 50M point IS the 50M look's equal-steps cross
            tag = f"steps_{m}m"
        else:
            tag = f"curve_{m}m"
        write(out / f"curve_{m}M", pair_doc(models, spec, lc, a.look, tag, m * M, m * M), U_PANELS)
    rho, meter = F.gpu_time_rho(models, spec, None)
    gm = math.ceil(rho * step / M) * M
    if gm > 300 * M:
        raise Refused(f"rho {float(rho):.3f} puts the control past its 300M")
    rec = {"look": a.look, "step": step, "rho": float(rho), "rho_exact": f"{rho.numerator}/{rho.denominator}",
           "step_time": meter, "gpu_control_step": gm, "games": equal_games(models, spec, step)}
    low = a.look.lower()
    if gm != step:
        write(out / "gpu", pair_doc(models, spec, lc, a.look, f"gpu_{low}", step, gm), U_PANELS)
    if rec["games"]["control_step"] not in (None, step):
        write(out / "games", pair_doc(models, spec, lc, a.look, f"games_{low}", step, rec["games"]["control_step"]), U_PANELS)
    try:
        write(out / "wide", wide_doc(models, spec, lc, a.look, resolver, step, plain), U_PANELS)
        rec["wide"] = "planned"
    except (Refused, X.CrossInputError) as e:      # REPORTED: it never holds a look
        rec["wide"] = f"NOT PLANNED: {e}"
    (out / "plan.json").write_text(json.dumps(rec, indent=1, default=str))
    print(json.dumps({k: rec[k] for k in ("look", "rho", "gpu_control_step", "wide")} | {"games": rec["games"]}, default=str))
    return 0


def crosses(work):
    order = [f"curve_{m}M" for m in (12, 18, 25, 35, 50, 70)] + ["steps", "gpu", "games", "wide"]
    return [work / d for d in order if (work / d / "look.json").exists()]


def play(a):
    """The kit's own commands, one cross after another, this registration's panels only. A finished cross is a marker."""
    work, pin_dir = Path(a.work).resolve(), Path(a.pin_dir).resolve()
    ledger = Path(a.ledger) if a.ledger else None
    pairs = {p: a.rehearsal_pairs for p in X.PANELS} if a.rehearsal_pairs else None
    if pairs and ledger is None:
        raise Refused("--rehearsal-pairs plays into its own --ledger only")
    py = os.environ.get("GEN3AI_PYTHON") or sys.executable
    env = dict(os.environ, PYTHONPATH=str(pin_dir / "src"), GEN3AI_SHARED_COMPILE_CACHE="0")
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
    c, last = inp["crosses"], RULE.POINTS[inp["look"]][-1]
    pts = {m: view(c[f"curve_{m}M"], "U") for m in RULE.POINTS[inp["look"]][:-1]}
    pts[last] = view(c["steps"], "U")
    others = {"gpu": view(c["gpu"], "U") if "gpu" in c else pts[last]}
    if "games" in c:
        others["games"] = view(c["games"], "U")
    got = RULE.decide(inp["look"], pts, others)
    import numpy as np
    got["REPORTED"] = {
        "steps_by_view": {v: RULE.interval(np.asarray(view(c["steps"], v)) - 50.0, RULE.FLOOR) for v in X.VIEWS},
        "plain_minus_wide_U": RULE.interval(np.asarray(view(c["wide"], "U")) - 50.0, RULE.FLOOR) if "wide" in c
        else {"not_read": inp.get("wide_not_read", ["not planned"])}, "plan": inp["plan"]}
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
           "plan": {k: plan_doc[k] for k in ("rho", "gpu_control_step", "games")}}
    for d in crosses(work):
        got, why, files = score(d, root, pairs)
        if d.name == "wide" and why:          # the REPORTED cross never makes the look INCONCLUSIVE
            inp["wide_not_read"] = why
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


def main(argv=None):
    ap = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    sub = ap.add_subparsers(dest="cmd", required=True)
    pin = "/home/goodlad/dev/gen3ai-worktrees/b1_look_pin"
    p = sub.add_parser("plan")
    p.add_argument("--look", required=True, choices=tuple(STEP))
    p.add_argument("--out", required=True)
    p.add_argument("--pin-tree", default=pin)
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
