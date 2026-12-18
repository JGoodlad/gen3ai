"""Does `x77_rule.py self-check` FAIL when the rule is wrong? Each row loads a fresh copy of the rule, changes ONE
thing in memory (a constant, or what a function returns for one input), and runs the self-check: the unmutated rule
must read OK and every mutation must not (MISMATCH, or an exception out of the self-check, which the command line
turns into a non-zero exit). Nothing on disk is changed. A frozen record beside the rule:

    PYTHONPATH=<a checkout>/src python selfcheck_mutations.py > selfcheck_mutations.log     # exit 0 iff all caught
"""
import importlib.util
import sys
from pathlib import Path

RULE = Path(__file__).resolve().parent / "x77_rule.py"


def load():
    spec = importlib.util.spec_from_file_location("x77_rule_mutant", RULE)
    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)
    return mod


def wrap(name, change):
    """A mutation that post-processes one function's result: ``change(module, args, result) -> result``."""
    def mutate(m):
        orig = getattr(m, name)

        def f(*args, **kwargs):
            return change(m, args, orig(*args, **kwargs))
        setattr(m, name, f)
    return mutate


def launch_on(label_name):
    def change(m, args, res):
        if res.get("x76_label") == getattr(m, label_name):
            res["launch"] = m.LAUNCH_ALLOWED
        return res
    return wrap("launch_condition", change)


def probe_gates(m, args, res):
    probe = args[1]
    more = isinstance(probe, dict) and (probe.get("cls") or {}).get(m.X76_PROBE["tag"]) == m.MORE_EXPLOITABLE
    if more and res.get("launch") == m.LAUNCH_ALLOWED:
        res["launch"] = m.NOT_LAUNCHED
    return res


def guards_not_consulted(m):
    orig = m.launch_condition
    m.launch_condition = lambda record, probe, pinned=None: orig(record, probe)      # a moved pin is never seen


def typed_class_accepted(m):
    orig = m.probe_class

    def f(probe, ident, read_round, target_sha256):
        if isinstance(probe, str) and probe in m.PROBE_CLASSES:
            return probe, []
        return orig(probe, ident, read_round, target_sha256)
    m.probe_class = f


def any_probe_verdict_accepted(m):
    orig = m.probe_class

    def f(probe, ident, read_round, target_sha256):
        if isinstance(probe, dict) and isinstance(probe.get("cls"), dict) and len(probe["cls"]) == 1:
            return next(iter(probe["cls"].values())), []         # no schema, round, target or prereg check
        return orig(probe, ident, read_round, target_sha256)
    m.probe_class = f


def retire_on_no_label(m, args, res):
    if res.get("launch") == m.WAIT:
        res["launch"] = m.NOT_LAUNCHED
    return res


def launch_on_refusal(m, args, res):
    if res.get("launch") == m.REFUSED:
        res["launch"] = m.LAUNCH_ALLOWED
    return res


def supersede_unread(m, args, res):
    if res.get("label") == m.DOSE_PAYS and args[5] == "NOT-READ":
        res["nomination"] = m.SUPERSEDE
    return res


def pays_on_spans(m, args, res):
    if res.get("label") == m.DOSE_UNRESOLVED:
        res["label"] = m.DOSE_PAYS
    return res


def x76_seeds(m):
    m.SEEDS = m.X76_SEEDS
    m.SLOT_LABELS = tuple(f"{slot}_s{s}" for slot in ("prev", "end") for s in m.SEEDS)


MUTATIONS = [
    ("the bar at +1.0 pp per 80M", lambda m: setattr(m, "BAR_PP_PER_80M", 1.0)),
    ("round 0 at 600M (X76's round 7)", lambda m: setattr(m, "ROUND0_TARGET", 600_000_170)),
    ("a cap of six rounds", lambda m: setattr(m, "MAX_ROUNDS", 6)),
    ("a look after every round", lambda m: setattr(m, "LOOK_ROUNDS", 1)),
    ("a Kakuna read from round 2", lambda m: setattr(m, "MIN_READ_ROUND", 2)),
    ("the floor at 0.6 of the lowest swap end entropy", lambda m: setattr(m, "FLOOR_FRACTION", 0.6)),
    ("the read named as X76's", lambda m: setattr(m, "READ_NAME", "x76_kakuna_2026-12-12")),
    ("another spec sha256 pinned", lambda m: setattr(m, "SPEC_SHA256", "0" * 64)),
    ("X76's seeds for X77's slots", x76_seeds),
    ("X76's slots file pinned at another sha256", lambda m: setattr(m, "X76_SLOTS_SHA256", "0" * 64)),
    ("X76's frozen rule pinned at another sha256", lambda m: setattr(m, "X76_RULE_SHA256", "0" * 64)),
    ("X76's stop record pinned at another sha256", lambda m: m.X76_LOOKS.__setitem__(8, "0" * 64)),
    ("LAUNCH on DOSE-UNRESOLVED", launch_on("DOSE_UNRESOLVED")),
    ("LAUNCH on DOSE-BELOW-BAR", launch_on("DOSE_BELOW_BAR")),
    ("LAUNCH on DOSE-HURTS", launch_on("DOSE_HURTS")),
    ("LAUNCH on a record X76's rule refuses", wrap("launch_condition", launch_on_refusal)),
    ("the pinned guards switched off", lambda m: setattr(m, "launch_guards", lambda *a: [])),
    ("the launch condition does not consult its guards", guards_not_consulted),
    ("an inconclusive cell in the record accepted", lambda m: setattr(m, "completeness_problems", lambda r: (
        [] if isinstance(r.get("completeness"), dict) and r["completeness"].get("class") == m.COMPLETE else ["x"]))),
    ("a record of an incomplete read accepted", lambda m: setattr(m, "completeness_problems", lambda r: [])),
    ("a probe class typed by hand accepted", typed_class_accepted),
    ("any probe verdict accepted, whatever its target", any_probe_verdict_accepted),
    ("X76's probe class gates the launch", wrap("launch_condition", probe_gates)),
    ("RETIRE where X76 has no label (WAIT)", wrap("launch_condition", retire_on_no_label)),
    ("SUPERSEDE with X77's probe unread", wrap("kakuna_verdict", supersede_unread)),
    ("DOSE-PAYS on a SPANS-ZERO late_U", wrap("kakuna_verdict", pays_on_spans)),
]


def run(mutate):
    m = load()
    mutate(m)
    try:
        res = m.self_check()
    except Exception as exc:                         # the self-check itself fell over: the CLI exits non-zero
        return "EXCEPTION", f"{type(exc).__name__}: {exc}"
    return res["self_check"], (res["problems"][0] if res["problems"] else "")


def main():
    status, _ = run(lambda m: None)
    print(f"{'the rule as registered':<52} {status}")
    caught = 0
    for name, mutate in MUTATIONS:
        got, first = run(mutate)
        caught += got != "OK"
        print(f"{name:<52} {got:<9} {first[:150]}")
    ok = status == "OK" and caught == len(MUTATIONS)
    print(f"\n{caught} of {len(MUTATIONS)} mutations caught; the unmutated rule reads {status}: "
          f"{'ALL CAUGHT' if ok else 'A MUTATION SURVIVED'}")
    return 0 if ok else 1


if __name__ == "__main__":
    sys.exit(main())
