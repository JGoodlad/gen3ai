"""PLAIN-1: a rehearsal of `plain1_look.py` end to end on BANKED runs, before any PLAIN-1 run exists. BOUNDARY-1's three W runs
stand in the plain arm's place (their look against C is played and public, so nothing is learned). RUN 2026-12-24 and, with Amendment 1's crosses, 2026-12-25: `plan` whole
(look_rehearsal_plan.log; W's cost ratio, 1.40, is far from 0.668, so the second-ratio crosses were planned too); `play`
stopped after three cells because a cell of 4 games takes two minutes on the agent cores, then one cell of one cross played to its end;
`decide` and `recheck` are rehearsed on real ledger rows by decide_rehearsal.py. Only what a stand-in cannot pass is replaced: the arm's names, its lever check and its own-argv
guard (W is guarded by the kit's own `check_run` instead). The control's guards, the step-time and games meters, the
documents, the play commands, the ledger read, the cell rules and the decision are the real ones.

    python look_rehearsal.py <scratch dir> plan|play|decide|recheck
"""
import dataclasses
import sys

import plain1_look as PL
from main.b1 import arms as A
from main.b1 import fresh as F
from main.b1 import look as K

S, what = sys.argv[1], sys.argv[2]
real_load, real_guard = F.load_arm, F.default_guard


def load(path):
    spec = real_load(path)
    return dataclasses.replace(spec, fresh=tuple(F.Run(s, A.run_name("w", s)) for s in A.SEEDS["w"]))


def lever_check(spec, resolver):
    c, w = resolver([A.build_argv(k, A.SEEDS[k][0], spec.pin, PL.STEP["50M"]) for k in ("c", "w")])
    lev = {k: F._json(c.get(k)) for k in K.CONFIG_KEYS}
    return {"ok": True, "problems": [], "banked_levers": lev, "wide_levers": {k: F._json(w.get(k)) for k in K.CONFIG_KEYS},
            "expected": {}, "declared_keys": ["d_model", "trunk_ffn_dim", "allow_nonproduction_arch"]}


def guard(spec, lc, k9b=None):
    real = real_guard(spec, lc, k9b)

    def g(side, run_dir, run, step):
        if side == "fresh":
            return K.check_run(run_dir, "W", run.seed, spec.pin, step, lc["wide_levers"], k9b)
        return real(side, run_dir, run, step)
    return g


F.load_arm, F.lever_check, F.default_guard = load, lever_check, guard
real_cross = F.cross_problems
F.cross_problems = lambda spec, facts: real_cross(dataclasses.replace(
    spec, declared_keys=("allow_nonproduction_arch", "d_model", "trunk_ffn_dim")), facts)
PL.WIDE = ("wb", "WB")             # W cannot meet itself: BOUNDARY-1's fourth arm stands in for the reported cross
if what == "plan":
    sys.exit(PL.main(["plan", "--look", "50M", "--out", f"{S}/look50", "--with-reported"]))
extra = {"play": ["--device", "cpu", "--ledger", f"{S}/ledger", "--rehearsal-pairs", "2"],
         "decide": ["--ledger", f"{S}/ledger", "--rehearsal-pairs", "2"], "recheck": []}[what]
sys.exit(PL.main([what, "--work", f"{S}/look50", *extra]))
