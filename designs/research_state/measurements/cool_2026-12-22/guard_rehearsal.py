"""COOL: the guards rehearsed BEFORE the launch on X76 round 1's own archived records and logged learning rates
(PREREG §4.3, §4.4; G3 SIXES' Amendment T2 is why a guard meets a real record before the launch). CPU only; it
writes nothing. It reads ``cli_args``, the lineage record and the commands of a ``metadata.json``, and three
scalars (the learning rate, the cosine's own tag, the KL): no win or evaluation figure. For each lineage:

 A  the control's record against ITSELF: the config guard and the lever guard's ``record`` must FAIL (no lever);
 B  a STAND-IN fork record = the control's REAL record with exactly what a COOL launch changes (``run_name``,
    ``run_dir``, the two schedule keys, the three derived keys moved as the pin's own code moved them in
    ``config_diff_argv.log``, the two typed flags appended to the recorded commands): both must read OK, the lever
    guard through the pin's own code;
 C  the stand-in with the schedule keys recorded but one derived key unmoved (a typed flag the child did not
    resolve as typed), and with another floor (1e-05): the config guard must FAIL on each;
 D  the stand-in with one more differing key (``ent_coef`` 0.01), and with ``fork_lr_freeze`` true: the config
    guard must FAIL on each, and the lever guard on the frozen one (a frozen controller never runs the cosine);
 E  the config guard on G3 SIXES' archived fork record, a REAL fork of the same parent: it must FAIL, and its
    differing keys must be exactly G3's own seven and no other, so no key of a real 210-key record moves with the
    day, the box or the launch;
 F  the lever guard's ``control`` mode on the control's real record: OK (the pin builds the live KL controller);
 G  the logged learning rate. On the control's REAL rows of its round 1: ``control-curve`` reads OK (every rate a
    rung of the controller's ladder, no cosine row), and the FORK's rule on those same real rows FAILS. On the
    control's real row STEPS with the registered cosine written in at a logging lag of 0, 1 and 2 rows: the fork's
    rule reads OK, and OK with ``--final``'s conditions. With one KL-controller step (a factor 1 / 1.2) written in
    at mid-decay, with the cosine re-seeded at mid-decay from the decayed rate (what the pin does on a restart from
    a zip with no sidecar; the factor is the probe's), with the rate frozen from mid-decay, with a sidecar that
    carries another handoff, and with a decay that ends at 1e-05: it FAILS on each.

    PYTHONPATH=<main>/src python guard_rehearsal.py > guard_rehearsal.log     # in a CPU lane; exit 0 iff all pass
"""
import contextlib
import copy
import importlib.util
import io
import json
import sys
from pathlib import Path

HERE = Path(__file__).resolve().parent
CTL = Path("/home/goodlad/gen3ai_archive/x76_swap_dose/finals/r1")
CTL_RUNS = Path("/home/goodlad/dev/gen3ai/models")
G3 = Path("/home/goodlad/gen3ai_archive/g3_sixes/finals")
G3_KEYS = ["_explicit_flags", "_matchup_spec", "_matchup_spec_hash", "run_dir", "run_name", "team_mix",
           "team_mix_sides"]                                            # G3's Amendment T2 list, on its own record
#: the only blocks of a metadata.json this rehearsal keeps in memory (no ``latest_eval``, no history)
KEEP = ("cli_args", "git_hash", "original_command", "launcher_command", "lineage")


def _load(name):
    spec = importlib.util.spec_from_file_location(f"cool_{name}", HERE / f"{name}.py")
    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)
    return mod


CD, LG = _load("config_diff"), _load("lever_guard")


def record(path):
    doc = json.load(open(path))
    return {k: doc[k] for k in KEEP if k in doc}


def _set_str(names):
    return "frozenset({" + ", ".join(repr(n) for n in sorted(names)) + "})"


def stand_in(ctl, seed, floor=CD.FLOOR, derived=("_explicit_flags", "_recipe_typed", "_recipe_record_inherited")):
    """The control's real record with exactly what a COOL launch changes (``derived``: the derived keys moved)."""
    m = copy.deepcopy(ctl)
    old, new = f"rb_x76_swapdose_s{seed}", f"rb_cool_s{seed}"
    cli = m["cli_args"]
    cli["run_name"], cli["run_dir"] = new, cli["run_dir"].replace(old, new)
    cli["anneal_lr_start_steps"], cli["anneal_min_lr"] = CD.START, floor
    for k, gain in CD.SET_GAIN.items():
        if k in derived:
            cli[k] = _set_str(set(CD._as_set(cli[k])) | gain)
    if "_recipe_record_inherited" in derived:
        cli["_recipe_record_inherited"] = [e for e in cli["_recipe_record_inherited"] if e not in CD.INHERITED_LOSS]
    for k in ("original_command", "launcher_command"):
        m[k] = m[k].replace(old, new) + f" --anneal-lr-start-steps {CD.START} --anneal-min-lr 1e-6"
    return m


def quiet(fn, *a):
    buf = io.StringIO()
    with contextlib.redirect_stdout(buf):
        out = fn(*a)
    return out, buf.getvalue()


def main():
    ok = True

    def check(label, cond, detail=""):
        nonlocal ok
        ok = ok and bool(cond)
        print(f"  {'PASS' if cond else 'FAIL'}  {label}" + (f"  [{detail}]" if detail else ""))

    def last(text):
        return text.strip().splitlines()[-1][:260] if text.strip() else ""

    for seed in (7381, 7382, 7383):
        ctl = record(CTL / f"rb_x76_swapdose_s{seed}" / "metadata.json")
        cli = ctl["cli_args"]
        fork_step = LG.fork_step_of(ctl)
        print(f"lineage s{seed}: the control's record holds {len(cli)} cli_args keys, fork step {fork_step:,}, "
              f"anneal_lr_start_steps {cli.get('anneal_lr_start_steps')!r}, anneal_min_lr {cli.get('anneal_min_lr')!r}")
        fork = stand_in(ctl, seed)

        rc, out = quiet(CD.judge_metadata, ctl, ctl)
        check("A config guard, control against itself: FAIL", rc == 1, last(out))
        probs = LG.side_problems("the fork", ctl, True, LG.probe_at_pin)
        check("A lever guard, the control's record as the fork: FAIL", bool(probs), "; ".join(probs)[:200])

        rc, out = quiet(CD.judge_metadata, ctl, fork)
        check("B config guard, stand-in fork: OK", rc == 0, last(out))
        probs = LG.judge_record(ctl, fork)
        check("B lever guard `record`, stand-in fork, through the pin's code: OK", not probs, "; ".join(probs)[:300])

        for k in ("_explicit_flags", "_recipe_typed", "_recipe_record_inherited"):
            rest = tuple(x for x in ("_explicit_flags", "_recipe_typed", "_recipe_record_inherited") if x != k)
            rc, out = quiet(CD.judge_metadata, ctl, stand_in(ctl, seed, derived=rest))
            check(f"C config guard, {k} unmoved: FAIL", rc == 1, last(out)[:160])
        rc, out = quiet(CD.judge_metadata, ctl, stand_in(ctl, seed, floor=1e-5))
        check("C config guard, another floor (1e-05): FAIL", rc == 1, last(out)[:160])

        more = copy.deepcopy(fork)
        more["cli_args"]["ent_coef"] = 0.01
        rc, out = quiet(CD.judge_metadata, ctl, more)
        check("D config guard, one more differing key: FAIL", rc == 1, last(out)[:160])
        frozen = copy.deepcopy(fork)
        frozen["cli_args"]["fork_lr_freeze"] = True
        rc, out = quiet(CD.judge_metadata, ctl, frozen)
        check("D config guard, fork_lr_freeze true: FAIL", rc == 1, last(out)[:160])
        probs = LG.side_problems("the fork", frozen, True, LG.probe_at_pin)
        check("D lever guard, fork_lr_freeze true: FAIL", any("fork_lr_freeze" in p for p in probs))

        g3 = record(G3 / f"rb_g3_sixes_s{seed}" / "metadata.json")
        rc, _out = quiet(CD.judge_metadata, ctl, g3)
        diff = CD._diff(CD._normalised(cli), CD._normalised(g3["cli_args"]))
        check("E config guard, G3's real fork record: FAIL", rc == 1)
        check("E its differing keys are exactly G3's own (Amendment T2's list)", sorted(diff) == G3_KEYS,
              f"{len(g3['cli_args'])} keys in G3's record")

        probs = LG.side_problems("the control", ctl, False, LG.probe_at_pin)
        check("F lever guard `control`, the control's real record, through the pin's code: OK", not probs,
              "; ".join(probs)[:300])

        lr, anneal, _kl = LG._own_rows(CTL_RUNS / f"rb_x76_swapdose_s{seed}", upto=LG.TARGET + LG.UPDATE)
        rates = sorted({round(v, 10) for _s, v in lr})
        probs = LG.control_curve_problems(lr, anneal)
        check("G `control-curve`, the control's real logged rates: OK", not probs,
              f"{len(lr)} rows, steps {lr[0][0]:,} to {lr[-1][0]:,}, rates {rates}, {len(anneal)} cosine rows")
        hand = {"checkpoint_461000000_steps.json": LG.HANDOFF}
        probs = LG.curve_problems(lr, anneal, hand, fork_step)
        check("G the fork's rule on the control's real rows: FAIL", bool(probs), "; ".join(probs)[:230])
        steps = [s for s, _v in lr]
        for lag in (0, 1, 2):
            src = [fork_step] * lag + steps
            rows = [(s, LG.cosine(src[j])) for j, s in enumerate(steps)]
            ann = [(s, LG.cosine(s)) for s in steps]
            probs = LG.curve_problems(rows, ann, hand, fork_step, final=True)
            check(f"G the registered cosine on the control's real row steps, logged {lag} row(s) late: OK, also "
                  f"with --final", not probs, "; ".join(probs)[:200] or f"last rate {rows[-1][1]:.4e}")
        base = [(s, LG.cosine(s)) for s in steps]
        mid = len(steps) // 2
        ladder = base[:mid] + [(s, v / 1.2) for s, v in base[mid:]]
        check("G one KL-controller step (1 / 1.2) at mid-decay: FAIL", bool(LG.curve_problems(ladder, base, hand, fork_step)))
        h2 = base[mid][1]
        reseed = base[:mid] + [(s, LG.FLOOR + (h2 - LG.FLOOR) * (LG.cosine(s) - LG.FLOOR) / (LG.HANDOFF - LG.FLOOR))
                              for s, _v in base[mid:]]
        probs = LG.curve_problems(reseed, reseed, hand, fork_step)
        check("G the cosine re-seeded at mid-decay from the decayed rate: FAIL", bool(probs),
              f"the rate after the restart is {reseed[mid][1] / base[mid][1]:.3f} of the registered one")
        flat = base[:mid] + [(s, base[mid][1]) for s, _v in base[mid:]]
        check("G the rate frozen from mid-decay: FAIL", bool(LG.curve_problems(flat, base, hand, fork_step)))
        check("G a sidecar with another handoff: FAIL",
              bool(LG.curve_problems(base, base, {"checkpoint_471000000_steps.json": base[mid][1]}, fork_step)))
        check("G no sidecar: FAIL", bool(LG.curve_problems(base, base, {}, fork_step)))
        short = [(s, 1e-5 + (v - LG.FLOOR) * (LG.HANDOFF - 1e-5) / (LG.HANDOFF - LG.FLOOR)) for s, v in base]
        check("G a decay that ends at 1e-05: FAIL", bool(LG.curve_problems(short, short, hand, fork_step, final=True)))
        check("G the cosine with no train/lr_annealing row: FAIL", bool(LG.curve_problems(base, [], hand, fork_step)))
    print("GUARD REHEARSAL " + ("PASS" if ok else "FAIL"))
    return 0 if ok else 1


if __name__ == "__main__":
    sys.exit(main())
