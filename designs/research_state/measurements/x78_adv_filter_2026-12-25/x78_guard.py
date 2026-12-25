"""X78's guards on one run (PREREG §4, §6, §8), read from what was logged and saved, not from the argv.

    python x78_guard.py lever  <run dir> [--kept-rows N]               # the filter ran, at a quarter, in every update; exit 0 = effective
    python x78_guard.py starts <1|r> <argv file> <childargv file> <run dir>   # every child start so far carries the lever; exit 0 = sound
    python x78_guard.py counts <launcher log> <run dir>                # the registered line counts of both logs; exit 0 = as registered
    python x78_guard.py pace   <run dir>                               # seconds per 1M steps, 0.3M to 2M, over C's pilot; exit 3 above 0.60
    python x78_guard.py critic <run dir> [--json]                      # THE CRITIC GUARD's three numbers of one run (exit 0; the bars are x78_rule's)

`critic` reads the run's value sidecar (`<run>/value_sidecar/rows.jsonl`, on by default at the pin): a 1/64 sample of EVERY rollout's
rows, not of the kept ones, each with the value the network gave it when the state was played and the game's outcome. A row is written
before the update that could train on it, so it is held out. Rows against the run's own snapshots (opp_class 1) whose game ended:
fitted on 25M to 35M (two numbers: outcome on a + b x logit(V)), scored on 35M to 50M.
  raw_ece      mean |outcome rate - V| over ten equal-width bins of V, weighted by rows
  recal_ece    the same after the two-number map
  recal_skill  1 - Brier(mapped V) / Brier(always the mean outcome): what the critic knows, whatever its scale
It prints no win rate and no mean value.
"""
import json
import re
import sys
from pathlib import Path

LAUNCHER_ONLY = {"--restart-interval-hours", "--pin-commit"}
KEPT, ROWS = 0.25, 24576
PILOT_S, PACE_MAX = 517.86, 0.60          # C's seconds per 1M steps over the same early window (PLAIN-1's arm_guard.py): 42 s of update, 9 of collection
#                                           a cycle; 0.60 is an update cut to about half, a quarter of the rows should give 0.40
FIT, SCORE, POOL = (25e6, 35e6), (35e6, 50e6), 1


# ------------------------------------------------------------------------------------------------ the critic
def rows(run_dir, lo, hi):
    import numpy as np
    out = []
    with open(Path(run_dir) / "value_sidecar" / "rows.jsonl") as fh:
        for ln in fh:
            r = json.loads(ln)
            if r.get("kind") == "header" or not lo <= r["step"] < hi or not r["outcome_known"] or r["opp_class"] != POOL:
                continue
            out.append((r["step"], r["env"], r["t"], r["v"], r["outcome"]))
    a = np.array(out, float)
    if not len(a):
        return a
    # a resume repeats steps: the later writer's row stands (one row a (step, env, t))
    keep = {}
    for i, k in enumerate(map(tuple, a[:, :3])):
        keep[k] = i
    return a[sorted(keep.values())]


def logit(v):
    import numpy as np
    v = np.clip(v, 1e-4, 1 - 1e-4)
    return np.log(v / (1 - v))


def fit(x, y):
    import numpy as np
    A, w = np.c_[np.ones_like(x), x], np.array([0.0, 1.0])
    for _ in range(40):
        p = 1 / (1 + np.exp(-A @ w))
        w = w + np.linalg.solve((A * (p * (1 - p))[:, None]).T @ A, A.T @ (y - p))
    return w


def ece(v, y):
    import numpy as np
    b = np.minimum((v * 10).astype(int), 9)
    return float(sum(abs(y[b == k].mean() - v[b == k].mean()) * (b == k).mean() for k in range(10) if (b == k).any()))


def critic(run_dir, fit_window=FIT, score_window=SCORE, min_rows=50_000):
    import numpy as np
    a = rows(run_dir, fit_window[0], score_window[1])
    tr, te = a[a[:, 0] < fit_window[1]], a[a[:, 0] >= score_window[0]]
    if min(len(tr), len(te)) < min_rows:
        raise ValueError(f"{run_dir}: {len(tr)} rows to fit and {len(te)} to score; each needs {min_rows}")
    w = fit(logit(tr[:, 3]), tr[:, 4])
    v, y = te[:, 3], te[:, 4]
    q = 1 / (1 + np.exp(-(w[0] + w[1] * logit(v))))
    base = y.mean() * (1 - y.mean())
    return {"run": Path(run_dir).name, "rows_fit": len(tr), "rows_scored": len(te), "raw_ece": ece(v, y), "recal_ece": ece(q, y),
            "recal_skill": float(1 - ((q - y) ** 2).mean() / base), "slope": float(fit(logit(v), y)[1]), "map": [float(w[0]), float(w[1])],
            "gap_at_or_above_0.8": float((y - v)[v >= 0.8].mean()) if (v >= 0.8).any() else None,
            "gap_at_or_below_0.2": float((y - v)[v <= 0.2].mean()) if (v <= 0.2).any() else None}


# ------------------------------------------------------------------------------------------------ the lever
def lever(run_dir, kept_rows=ROWS):
    """The filter's own scalars, one a rollout: every update kept a quarter; and the record's dose block counts two steps a pass."""
    from main.b1 import lr_report as LR
    tags = {"adv_filter/kept_fraction", "adv_filter/kept_rows", "train/approx_kl"}
    s, *_ = LR.load_tags(Path(run_dir), tags.__contains__)
    frac, rows_, kl = (s.get(t, {}) for t in ("adv_filter/kept_fraction", "adv_filter/kept_rows", "train/approx_kl"))
    probs = []
    if not frac:
        probs.append("no adv_filter/kept_fraction row: the filter never ran")
    probs += [f"step {k}: kept_fraction {v}" for k, v in sorted(frac.items()) if abs(v - KEPT) > 1e-6][:3]
    probs += [f"step {k}: kept_rows {v}" for k, v in sorted(rows_.items()) if abs(v - kept_rows) > 0.5][:3]
    if len(frac) < len(kl):
        probs.append(f"{len(frac)} filtered updates logged for {len(kl)} updates")
    md = json.loads((Path(run_dir) / "metadata.json").read_text())
    cli = md.get("cli_args") or {}
    if (cli.get("adv_filter_fraction"), cli.get("grad_accum_steps")) != (KEPT, 8):
        probs.append(f"the record holds adv_filter_fraction {cli.get('adv_filter_fraction')!r}, grad_accum_steps {cli.get('grad_accum_steps')!r}")
    side = sorted((Path(run_dir) / "checkpoints").glob("checkpoint_*_steps.json"), key=lambda p: int(p.name.split("_")[1]))
    dose = (json.loads(side[-1].read_text()).get("dose") or {}) if side else {}
    if side and (dose.get("adv_filter_fraction"), dose.get("trained_rows_per_update")) != (KEPT, kept_rows):
        probs.append(f"{side[-1].name}'s dose block: {({k: dose.get(k) for k in ('adv_filter_fraction', 'trained_rows_per_update', 'optimizer_steps_per_epoch')})}")
    print(f"{run_dir}: {len(frac)} filtered updates of {len(kl)}; optimizer steps a pass {dose.get('optimizer_steps_per_epoch')}")
    return probs


def child_tokens(argv_file):
    t, out, i = Path(argv_file).read_text().split(), [], 0
    while i < len(t):
        if t[i] in LAUNCHER_ONLY:
            i += 2
            continue
        out.append(t[i])
        i += 1
    return out


def value(argv, flag):
    for i, t in enumerate(argv):
        if t == flag and i + 1 < len(argv):
            return argv[i + 1]
        if t.startswith(flag + "="):
            return t.split("=", 1)[1]
    return None


def starts(phase, argv_file, child_file, run_dir):
    """The first start of a launch from step 0 carries every registered child token in order and no --model. Any other start resumes a
    file of the run's own folder that is not a crash save, and still types the lever (the launcher keeps a run's typed flags at a
    restart); a resume by ruling (r) may leave it to the record, and then types nothing that contradicts it."""
    run, want, probs = Path(run_dir).resolve(), child_tokens(argv_file), []
    lines = [ln for ln in Path(child_file).read_text().splitlines() if ln.strip()]
    if not lines:
        return ["no child start is recorded"]
    for n, ln in enumerate(lines, 1):
        m = re.match(r"^\S+ \S+ child (\d+): (.*)$", ln)
        if not m or m.group(2).startswith("UNCAPTURED"):
            probs.append(f"start {n}: its argv was not captured")
            continue
        got = m.group(2).split()
        model, frac, acc = (value(got, f) for f in ("--model", "--adv-filter-fraction", "--grad-accum-steps"))
        if n == 1 and phase == "1":
            if model is not None:
                probs.append(f"start 1 resumes {model}: a registered start is fresh")
            k = want.index("--run-name")           # the launcher may rewrite --run-name to --run-dir
            it = iter(got)
            if not all(any(w == g for g in it) for w in want[:k]):
                probs.append("start 1 does not carry the registered tokens in order")
            continue
        if (frac, acc) != ("0.25", "8") and not (phase == "r" and (frac, acc) == (None, None)):
            probs.append(f"start {n}: --adv-filter-fraction {frac}, --grad-accum-steps {acc}")
        if model is None:
            probs.append(f"start {n} carries no --model")
            continue
        p = Path(model)
        p = p if p.is_absolute() else run.parent.parent / p
        if run not in p.resolve().parents:
            probs.append(f"start {n} resumes {model}, not a file of {run.name}")
        elif re.search(r"exception|aborted", p.name):
            probs.append(f"start {n} resumes {p.name}: a crash save, half an update in")
    return probs


def counts(launcher_log, run_dir):
    """COUNTS only. The trainer's own lines are the CHILD's: they are counted in the run's launcher_child.full.log, every generation
    (COOL's Amendment 2: the launcher log relays none of them). A missing or empty child log is a problem, never a zero."""
    L, C, probs = Path(launcher_log).read_text(errors="replace"), Path(run_dir) / "launcher_child.full.log", []
    n = len(re.findall(r"Child PID \d+ started", L))
    if n < 1:
        probs.append("no child start in the launcher log")
    if not C.is_file() or not C.stat().st_size:
        return probs + [f"the child log {C} is missing or empty: its counts cannot be read"]
    if Path(f"{C}.7").exists():
        probs.append("the child log has rotated to its last generation: a count can be short")
    text = "".join(p.read_text(errors="replace") for p in [*(Path(f"{C}.{g}") for g in range(7, 0, -1)), C] if p.is_file())
    for s in ("[TwoPhaseLR]", "[ModelVersion] FATAL"):
        k = text.count(s) + L.count(s)
        if k:
            probs.append(f"{k} line(s) {s!r}: none is registered")
    print(f"counts: {n} start(s), {text.count('[AdaptiveLR]')} controller line(s) in the child log (REPORTED: the KL controller is live)")
    return probs


def pace(run_dir):
    import statistics
    from main.b1 import lr_report as LR
    s, *_ = LR.load_tags(Path(run_dir), {LR.UPDATE_TAG, LR.COLLECT_TAG}.__contains__)
    u, c = s.get(LR.UPDATE_TAG, {}), s.get(LR.COLLECT_TAG, {})
    every = sorted(set(u) & set(c))
    got = [k for k in every if 300_000 <= k < 2_000_000]
    if len(got) < 10:
        print(f"PACE: {len(got)} rows between 0.3M and 2M, too few to read")
        return []
    d = statistics.median(b - a for a, b in zip(every, every[1:]) if 300_000 <= b < 2_000_000)
    up, co = statistics.median(u[k] for k in got), statistics.median(c[k] for k in got) / 1000
    sec = (up + co) / d * 1e6
    print(f"PACE: {sec:.1f} s per 1M steps (update {up:.1f} s, collection {co:.1f} s) over {len(got)} rows; over C's pilot ({PILOT_S}): {sec / PILOT_S:.3f}")
    return [f"the arm costs {sec / PILOT_S:.3f} of the control a step, above {PACE_MAX}: the saving the experiment is about is not there"] if sec / PILOT_S > PACE_MAX else []


if __name__ == "__main__":
    what, args = sys.argv[1], sys.argv[2:]
    if what == "critic":
        rec = critic(args[0])
        print(json.dumps(rec) if "--json" in args else "\n".join(f"{k}: {v}" for k, v in rec.items()))
        sys.exit(0)
    if what == "lever":
        problems = lever(args[0], kept_rows=int(args[args.index("--kept-rows") + 1]) if "--kept-rows" in args else ROWS)
    else:
        problems = {"lever": lever, "starts": starts, "counts": counts, "pace": pace}[what](*args)
    for q in problems:
        print("PROBLEM:", q)
    print(f"X78-GUARD {what}: {'OK' if not problems else 'FAIL'}")
    sys.exit(0 if not problems else 3)
