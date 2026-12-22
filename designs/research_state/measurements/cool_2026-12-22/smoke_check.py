"""COOL's CPU smoke of the cosine at the swap's pin (PREREG §5.2 G9; Amendment 0): what the REAL records say.

    PYTHONPATH=<main>/src python smoke_check.py [<smoke dir>] > smoke.log        # in a CPU lane; exit 0 iff all hold

It reads the five run dirs ``smoke_driver.sh`` trained in the scratch models directory (``parent``, ``ctl``, ``cos``,
``kill``, ``crash``): their ``metadata.json`` (``cli_args``, lineage, commands), checkpoint sidecars, ``latest.txt``,
three scalars (the learning rate, the cosine's tag, the KL), the saved optimizer rate of a final, and COUNTS of five
fixed strings in the processes' logs. No win or evaluation figure, and no other log text.

The registered guards (``lever_guard.py``, ``config_diff.py``) are loaded by path and run UNCHANGED but for the four
numbers of the schedule, which are the smoke's here (start 8,000, target 58,000, floor 1e-6, the handoff the
parent's optimizer was saved at) and the smoke's update size. Their rules, bands and tolerances are the registered
ones.
"""
import importlib.util
import io
import json
import re
import statistics
import sys
import zipfile
from pathlib import Path

HERE = Path(__file__).resolve().parent
W = Path(sys.argv[1] if len(sys.argv) > 1 else Path.home() / ".cache/gen3ai/cool_smoke")
M = W / "models"
START, TARGET, FLOOR = 8000, 58000, 1e-6
COUNTED = {"cosine": "[TwoPhaseLR] Phase 2 (cosine)", "no_handoff": "No persisted handoff_lr on resume",
           "controller": "[AdaptiveLR]", "injected": "[COOL-SMOKE] injected", "saved_exception": "final_model_exception"}


def _load(name):
    spec = importlib.util.spec_from_file_location(f"cool_smoke_{name}", HERE / f"{name}.py")
    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)
    return mod


LG, CD = _load("lever_guard"), _load("config_diff")
KEEP = ("cli_args", "git_hash", "original_command", "launcher_command", "lineage", "num_timesteps")


def record(run):
    doc = json.load(open(M / run / "metadata.json"))
    return {k: doc[k] for k in KEEP if k in doc}


def optimizer_lr(zip_path):
    import torch
    sd = torch.load(io.BytesIO(zipfile.ZipFile(zip_path).read("policy.optimizer.pth")), map_location="cpu",
                    weights_only=False)
    rates = sorted({float(g["lr"]) for g in sd["param_groups"]})
    assert len(rates) == 1, rates
    return rates[0]


def counts(name):
    text = (W / "logs" / f"{name}.log").read_text(errors="replace")
    return {k: text.count(v) for k, v in COUNTED.items()}


def lags(rows, ends):
    """For each logged row: how many ROLLOUT ENDS earlier the step lies whose cosine the row's value is. ``ends``
    are the run's rollout-end steps, the fork step first (every step a row of either tag was dumped at). 0 = the
    row's own step, 1 = the rollout end before it; None = on no rollout end's cosine."""
    out = []
    for step, v in rows:
        before = [e for e in ends if e <= step]
        hit = None
        for lag, e in enumerate(reversed(before)):
            if abs(v - LG.cosine(e)) <= 1e-6 * LG.cosine(e):
                hit = lag
                break
        out.append(hit)
    return out


def tally(xs):
    return {str(k): xs.count(k) for k in sorted(set(xs), key=str)}


def main():
    ok = True

    def check(label, cond, detail=""):
        nonlocal ok
        ok = ok and bool(cond)
        print(f"  {'PASS' if cond else 'FAIL'}  {label}" + (f"  [{detail}]" if detail else ""))

    parent = record("rb_coolsmoke_parent")
    handoff = optimizer_lr(M / "rb_coolsmoke_parent" / "final_model.zip")
    side = M / "rb_coolsmoke_parent" / "final_model.json"
    print(f"the parent: a fresh run to step {parent['num_timesteps']:,}; its final's optimizer holds the rate {handoff!r}; "
          f"its final's sidecar carries handoff_lr {json.load(open(side)).get('handoff_lr', '<no such key>') if side.exists() else '<no sidecar>'!r}")
    # the smoke's four numbers in place of the registered ones; every rule, band and tolerance is the registered one
    LG.START, LG.TARGET, LG.FLOOR, LG.HANDOFF = START, TARGET, FLOOR, handoff
    CD.START, CD.FLOOR = START, FLOOR
    CD.SCHEDULE = {"anneal_lr_start_steps": (None, START), "anneal_min_lr": (None, FLOOR)}
    LG.FLAGS = {"--anneal-lr-start-steps": ("anneal_lr_start_steps", START), "--anneal-min-lr": ("anneal_min_lr", FLOOR)}

    ctl, cos = record("rb_coolsmoke_ctl"), record("rb_coolsmoke_cos")
    fork_step = LG.fork_step_of(cos)
    lr, ann, kl = LG._own_rows(M / "rb_coolsmoke_cos")
    gaps = [b - a for (a, _), (b, _) in zip(lr, lr[1:]) if b > a]
    LG.UPDATE, LG.MIN_UPDATES = int(statistics.median(gaps)), len(lr) - 2
    c = cos["cli_args"]
    print(f"the shape of a smoke run (what it is NOT: the real launch's): device {c.get('device')!r}, n_envs {c.get('n_envs')}, "
          f"an update every {LG.UPDATE:,} steps, batch {c.get('batch_size')}, epochs {c.get('n_epochs')}, trunk "
          f"{c.get('trunk_precision')!r}, compile_trainer {c.get('compile_trainer')!r}, self_play {c.get('self_play')!r}, "
          f"magnet_kl_coef {c.get('magnet_kl_coef')!r}, ent_coef {c.get('ent_coef')!r}")

    print(f"\n== cos: the parent + 50,000 steps under the cosine, ONE process (fork step {fork_step:,})")
    print(f"  train/learning_rate: {len(lr)} rows, steps {lr[0][0]:,} to {lr[-1][0]:,}; first {lr[0][1]:.6e}, last {lr[-1][1]:.6e}")
    print(f"  train/lr_annealing : {len(ann)} rows, steps {ann[0][0]:,} to {ann[-1][0]:,}; first {ann[0][1]:.6e}, last {ann[-1][1]:.6e}")
    ends = sorted({fork_step, *(s for s, _v in lr), *(s for s, _v in ann)})
    lag_lr, lag_ann = lags(lr, ends), lags(ann, ends)
    print(f"  the rollout ends on record (the steps a row was dumped at): {len(ends) - 1} after the fork step; the first "
          f"is step {ends[1]:,}, where train/lr_annealing has a row and train/learning_rate has none (no update yet)")
    print(f"  WHICH DUMP A RATE LANDS IN: a train/learning_rate row carries the cosine of the rollout end this many "
          f"dumps earlier: {tally(lag_lr)}; a train/lr_annealing row: {tally(lag_ann)}")
    for j in (0, 1, len(lr) // 2, len(lr) - 2, len(lr) - 1):
        before = [e for e in ends if e < lr[j][0]]
        print(f"    learning_rate row {j}: dumped at step {lr[j][0]:,}, logged {lr[j][1]:.6e}; the cosine at its own step is "
              f"{LG.cosine(lr[j][0]):.6e}, at the rollout end before it (step {before[-1]:,}) {LG.cosine(before[-1]):.6e}")
    check("every logged rate is the cosine of a rollout end at most the band's two dumps earlier",
          all(isinstance(x, int) and x <= LG.LAG_ROWS for x in lag_lr), str(tally(lag_lr)))
    check("the last update trained at the floor's rate: the final dump's second row is the cosine at its own step",
          lag_lr[-1] == 0 and lr[-1][0] == lr[-2][0])
    hand = LG._handoffs(M / "rb_coolsmoke_cos")
    probs = LG.curve_problems(lr, ann, hand, fork_step, final=True)
    check("lever_guard `curve --final` on the real record: OK", not probs, "; ".join(probs)[:300]
          or f"{len(hand)} sidecars, every handoff_lr {handoff!r}")
    end_opt = optimizer_lr(M / "rb_coolsmoke_cos" / "final_model.zip")
    print(f"  THE EFFECTIVE END RATE: the last logged rate {lr[-1][1]:.6e}; the final's optimizer holds {end_opt:.6e}; the "
          f"floor is {FLOOR:.1e}; the run ended at step {cos['num_timesteps']:,} against the target {TARGET:,}")
    check("the final's optimizer rate is within 10 % above the floor", FLOOR * (1 - LG.TOL) <= end_opt <= FLOOR * 1.10,
          f"{end_opt:.6e}")
    print("  REPORTED: " + LG.kl_report(kl))
    n = counts("cos")
    check("log counts: one cosine line, one no-handoff line (the first start's), no controller line", (
        n["cosine"], n["no_handoff"], n["controller"]) == (1, 1, 0), str(n))
    probs = [p for p in LG.side_problems("the fork", cos, True, lambda *_a: (_ for _ in ()).throw(RuntimeError("skipped")))
             if "could not be asked" not in p]
    check("lever_guard R1 to R3 on the real fork record: OK (R4, the probe, is replaced here by the real process)",
          not probs, "; ".join(probs)[:300])

    print("\n== ctl: the parent + 50,000 steps, nothing typed (the KL controller)")
    clr, cann, ckl = LG._own_rows(M / "rb_coolsmoke_ctl")
    print(f"  train/learning_rate: {len(clr)} rows; the rates {sorted({round(v, 10) for _s, v in clr})}; "
          f"{len(cann)} train/lr_annealing rows")
    print("  REPORTED: " + LG.kl_report(ckl))
    check("lever_guard `control-curve` on the real control: OK", not LG.control_curve_problems(clr, cann),
          "; ".join(LG.control_curve_problems(clr, cann))[:200])
    probs = LG.curve_problems(clr, cann, LG._handoffs(M / "rb_coolsmoke_ctl"), fork_step)
    check("the fork's rule on the real control: FAIL", bool(probs), "; ".join(probs)[:260])
    n = counts("ctl")
    check("log counts on the control: no cosine line, no no-handoff line", (n["cosine"], n["no_handoff"]) == (0, 0), str(n))
    print("  the config guard on ctl against cos, two REAL records whose argv was the TRAINER's, not a launcher's "
          "(no recipe flag typed in the control, no --run-dir on either side):")
    rc = CD.judge_metadata(ctl, cos)
    diff = CD._diff(CD._normalised(ctl["cli_args"]), CD._normalised(cos["cli_args"]))
    check("it FAILS, and only in the two ways such an argv differs from a launcher's: run_dir is None on both sides, "
          "and the control, which typed no recipe flag, records no _recipe_typed at all",
          rc == 1 and set(diff) == CD.EXPECTED_METADATA - {"run_dir"}
          and diff["_recipe_typed"] == (CD.ABSENT, ["anneal_lr_start_steps"])
          and set(diff["_explicit_flags"][1]) - set(diff["_explicit_flags"][0])
          == {"anneal_lr_start_steps", "anneal_min_lr", "_recipe_typed"})
    ctl2, cos2 = record("rb_coolsmoke_ctl2"), record("rb_coolsmoke_cos2")
    print("  the config guard on ctl2 against cos2, the same pair with an argv of the launcher's shape (a recipe flag "
          "typed on both sides, an absolute --run-dir):")
    rc = CD.judge_metadata(ctl2, cos2)
    check("config_diff `metadata` on two REAL records of the pin: OK", rc == 0,
          f"{len(set(ctl2['cli_args']) | set(cos2['cli_args']))} keys")
    lr2, ann2, _k2 = LG._own_rows(M / "rb_coolsmoke_cos2")
    LG.TARGET = 16000                                       # cos2's own target: its cosine is steeper
    probs = LG.curve_problems(lr2, ann2, LG._handoffs(M / "rb_coolsmoke_cos2"), LG.fork_step_of(cos2))
    check("lever_guard `curve` on cos2 (a cosine over 8,000 steps, 4 updates): OK", not probs, "; ".join(probs)[:300]
          or f"{len(lr2)} rows, last {lr2[-1][1]:.3e}")
    LG.TARGET = TARGET

    for kind, what in (("kill", "SIGKILLed at its 13th update, restarted from what latest.txt named"),
                       ("crash", "an exception inside learn() at its 13th update, restarted from what latest.txt named")):
        run = M / f"rb_coolsmoke_{kind}"
        meta = record(f"rb_coolsmoke_{kind}")
        argv = [ln.split(": ", 1)[1] for ln in (W / "logs" / f"{kind}.childargv.txt").read_text().splitlines()]
        models = [LG.flag_values(a, "--model")[0] for a in argv]
        died = [ln for ln in (W / "smoke.status").read_text().splitlines() if f" {kind}: the first process died" in ln][-1]
        print(f"\n== {kind}: the cosine fork, {what}")
        print(f"  {died.split('COOLSMOKE: ')[1]}")
        print(f"  the restart's --model (main's launcher code: find_latest_checkpoint, resume_child_args): "
              f"{Path(models[1]).relative_to(run)}; its sidecar: "
              + (f"handoff_lr {json.load(open(models[1][:-4] + '.json')).get('handoff_lr')!r}"
                 if Path(models[1][:-4] + ".json").exists() else "NONE (no .json beside the zip)"))
        klr, kann, _kkl = LG._own_rows(run)
        hand = LG._handoffs(run)
        # the harness's own line (smoke_entry.py), the one line of a log that is read for more than a count
        t_death = int(re.search(r"\[COOL-SMOKE\] injected \w+ at update call \d+, step (\d+)",
                                (W / "logs" / f"{kind}.log").read_text(errors="replace")).group(1))
        ends = sorted({s for s, _v in klr} | {s for s, _v in kann})
        after = [(s, v, max(e for e in ends if e < s)) for s, v in klr if s > t_death + 2 * LG.UPDATE]
        ratio = statistics.median(v / LG.cosine(e) for _s, v, e in after[: max(1, len(after) // 2)])
        print(f"  {len(klr)} train/learning_rate rows; the first process died at step {t_death:,}; after the restart a "
              f"logged rate is {ratio:.3f} of the registered cosine at the rollout end it belongs to (median of the "
              f"first half); sidecar handoffs {sorted({repr(h) for h in hand.values()})}; last rate {klr[-1][1]:.6e}")
        probs = LG.curve_problems(klr, kann, hand, LG.fork_step_of(meta), final=True)
        log = "".join(f"x Child PID {100 + i} started\n" for i in range(len(argv)))
        rec = "".join(f"d t child {100 + i}: {a}\n" for i, a in enumerate(argv))
        sprobs, _lines = LG.judge_starts(log, rec, run, parents=[str(M / "rb_coolsmoke_parent" / "final_model.zip")])
        n = counts(kind)
        print(f"  log counts: {n}")
        if kind == "kill":
            check("latest.txt named a PERIODIC checkpoint and the restart resumed it", "checkpoints/checkpoint_" in models[1])
            check("the restart's sidecar carries the handoff, and every later sidecar does", all(
                LG._close(h, handoff) for h in hand.values()), f"{len(hand)} sidecars")
            check("lever_guard `curve --final` across the restart: OK (the cosine is the uninterrupted one)", not probs,
                  "; ".join(probs)[:300] or f"the rate after the restart is {ratio:.3f} of the registered one")
            check("lever_guard `starts` on the two real argvs: OK", not sprobs, "; ".join(sprobs)[:300])
            check("log counts: two cosine lines, ONE no-handoff line, no controller line", (
                n["cosine"], n["no_handoff"], n["controller"]) == (2, 1, 0), str(n))
        else:
            check("the pin saved final_model_exception.zip with NO sidecar and moved latest.txt to it", (
                Path(models[1]).name == LG.EXCEPTION_ZIP and not (run / "final_model_exception.json").exists()))
            check("main's launcher code resumed the crash save", Path(models[1]).name == LG.EXCEPTION_ZIP)
            check("lever_guard `curve` after the restart: FAIL (the VOID case)", bool(probs), "; ".join(probs)[:330])
            check("lever_guard `starts` on the two real argvs: FAIL, naming the crash save",
                  any(LG.EXCEPTION_ZIP in p for p in sprobs), "; ".join(sprobs)[:200])
            check("log counts: two cosine lines and TWO no-handoff lines (the driver's count check fires)", (
                n["cosine"], n["no_handoff"]) == (2, 2), str(n))
            check("the re-seeded cosine runs near half the registered rate", 0.3 < ratio < 0.7, f"{ratio:.3f}")
            reseed = sorted({h for h in hand.values() if not LG._close(h, handoff)})
            last_trained = LG.cosine(max(e for e in ends if e < t_death))     # the rate of the last update that ran
            check("the restarted process took the optimizer's decayed rate (the last update's) as a NEW handoff and "
                  "wrote it to its sidecars", len(reseed) == 1 and LG._close(reseed[0], last_trained, 1e-9),
                  f"{reseed}; the registered cosine at the last trained update is {last_trained!r}")
        print("  the config guard on the restarted fork's record (registered to FAIL after any restart):")
        rc = CD.judge_metadata(ctl, meta)
        check("config_diff `metadata` after a restart: FAIL by design", rc == 1)
    print("\nSMOKE CHECK " + ("PASS" if ok else "FAIL"))
    return 0 if ok else 1


if __name__ == "__main__":
    sys.exit(main())
