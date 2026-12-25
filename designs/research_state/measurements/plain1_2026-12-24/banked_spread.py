"""PLAIN-1: how far apart three from-scratch runs of one arm land, and how much an arm's gap to another MOVES over a
doubling of steps, read from BOUNDARY-1's played looks (W, 256 wide, against C, production, at 50M, 75M and 100M) and the
Q5-N / Q6-N 50M looks. Reads the eval COUNT ledger and committed verdict files; plays nothing.

    PYTHONPATH=src python designs/research_state/measurements/plain1_2026-12-24/banked_spread.py > .../banked_spread.log
"""
import json
from pathlib import Path

import numpy as np

from main.b1 import cross as X
from main.b1 import look as K
from utils.paths import main_models_dir

M = Path(__file__).resolve().parent.parent
B1 = M / "boundary1_scratch_2026-11-09" / "record"
C = ["rb_b1c_s5101", "rb_b1c_s5102", "rb_b1c_s5110"]
W = ["rb_b1w_s5103", "rb_b1w_s5104", "rb_b1w_s5111"]
CELL_SD = {"N": 0.68, "U": 0.86, "home72": 1.05}   # boundary1 power_matrix.py: game noise of one cell, pp


def look(name):
    """view -> 3 x 3 array: the score of W run i against C run j, in % (games flipped where C was the player)."""
    ver = json.loads((B1 / f"look_{name}" / "verdict.json").read_text())
    run_of = {v["sha256"]: r for r, v in ver["checkpoints"].items()}
    root = main_models_dir() / "_ledger"
    panels = {}
    for panel in X.PANELS:
        got = dict(K.L.looks(K.L.read(K.LOOK_READ, root=root, family=K.family(panel))))
        req = K.request(name, panel, survivor="width" if name != "50M" else None)
        a = np.full((3, 3), np.nan)
        for c in got[req]:
            p, o = run_of.get(c.player), run_of.get(c.opponent)
            if p in W and o in C:
                a[W.index(p), C.index(o)] = 100.0 * float(c.score)
            elif p in C and o in W:
                a[W.index(o), C.index(p)] = 100.0 - 100.0 * float(c.score)
        assert not np.isnan(a).any(), (name, panel)
        panels[panel] = a
    return {v: sum(w * panels[p] for p, w in X.VIEWS[v].items()) for v in CELL_SD}


def spread(a, view):
    r, c = a.mean(1), a.mean(0)
    noise = CELL_SD[view] / np.sqrt(3)
    return (f"mean-50 {a.mean()-50:+.2f} | rows (W) {np.round(r-50, 2).tolist()} SD {r.std(ddof=1):.2f} | "
            f"cols (C) {np.round(c-50, 2).tolist()} SD {c.std(ddof=1):.2f} | game noise in a run mean {noise:.2f}")


if __name__ == "__main__":
    ls = {n: look(n) for n in ("50M", "75M", "100M")}
    for v in CELL_SD:
        for n, d in ls.items():
            print(f"{v:6s} {n:4s} W vs C: {spread(d[v], v)}")
    print()
    print("THE CHANGE of the gap over 50M -> 100M (one doubling), run by run: each run's own mean change, game noise removed")
    for v in CELL_SD:
        ch = ls["100M"][v] - ls["50M"][v]
        r, c = ch.mean(1), ch.mean(0)
        noise = np.sqrt(2) * CELL_SD[v] / np.sqrt(3)
        for lab, x in (("W", r), ("C", c)):
            sd = x.std(ddof=1)
            print(f"{v:6s} {lab}: changes {np.round(x, 2).tolist()} mean {x.mean():+.2f} SD {sd:.2f} "
                  f"(game noise alone {noise:.2f}; removed {np.sqrt(max(0.0, sd**2 - noise**2)):.2f})")
    print()
    for q in ("q5n_epochs_fresh_2026-11-20", "q6n_policy_readout_fresh_2026-11-20"):
        d = json.loads((M / q / "record/look_50M/result/verdict.json").read_text())
        inp = json.loads((M / q / "record/look_50M/result/inputs.json").read_text())
        rows, cols = d["rows"], d["cols"]
        for v in CELL_SD:
            a = np.zeros((3, 3))
            for p, w in X.VIEWS[v].items():
                for i, j, s in inp["scores"][p]:
                    a[rows.index(i), cols.index(j)] += w * s
            r, c = a.mean(1), a.mean(0)
            print(f"{q[:3]} 50M {v:6s} fresh vs C: mean-50 {a.mean()-50:+.2f} | fresh SD {r.std(ddof=1):.2f} | C SD {c.std(ddof=1):.2f}")
