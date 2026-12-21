"""H1 OPP-T: what the PIN'S OWN collector code does with a run's recorded arguments. Run by ``lever_guard.py`` in a
subprocess whose ``PYTHONPATH`` is the ``src`` of a clean checkout of the swap's pin; never imported. CPU only, no
model, no env core, no game, nothing written.

stdin: a JSON object ``{"cli_args": <a metadata.json's cli_args>}``. stdout: one JSON object:

* ``pool_slots``, ``pool_route_temps`` (the distinct temperatures of the plan's POOL routes), ``other_policy_routes``
  (stable / exploiter routes: the lever must be the pool's alone), from
  ``OpponentPlan.from_args(<the recorded args>)``, the call ``main.train.rust_env_setup`` makes at a start;
* ``server_temps``: ``PolicyOpponentServer(plan, None, ...).temperature``, the table the live server samples from
  (``sampling="keyed"``, the collector's own mode);
* ``draw``: the server's keyed draw (``keyed_draw.keyed_actions``) at that temperature on a fixed four-action
  policy (0.60 / 0.25 / 0.10 / 0.05 and one illegal action) over an even grid of 100,000 uniforms: the realised
  frequencies, and their largest distance from the policy sharpened to that temperature and from the policy itself.
  An inverse-CDF draw on an even grid is exact to one count an action, so the check is deterministic.
"""
import json
import sys
from argparse import Namespace

import numpy as np

BOTS = ("heuristic", "heuristic2", "staller", "staller_v2", "aggressive", "aggressive_v2", "setup_sweep",
        "setup_sweep_v2")                                  # the lineages' floor roster (their startup banner)
P0 = np.array([0.60, 0.25, 0.10, 0.05])
GRID = 100000


def main():
    from agents.training import keyed_draw as KD
    from agents.training import rust_env_opponents as E

    cli = json.load(sys.stdin)["cli_args"]
    plan = E.OpponentPlan.from_args(Namespace(**cli), bot_names=BOTS)
    routes = plan.routes()
    pool = [r for r in routes if r.family == "pool"]
    server = E.PolicyOpponentServer(plan, None, 2, policy_seed=0, seed_stride=1, run_seed=0, sampling="keyed")
    out = {"pool_slots": int(plan.pool_slots),
           "pool_route_temps": sorted({float(r.temperature) for r in pool}),
           "pool_routes_stochastic": bool(pool) and all(bool(r.stochastic) for r in pool),
           "other_policy_routes": sorted({r.family for r in routes if r.kind == "policy" and r.family != "pool"}),
           "server_temps": {k: float(v) for k, v in sorted(server.temperature.items())},
           "server_force_greedy": bool(server.force_greedy), "server_sampling": str(server.sampling)}
    temp = out["server_temps"].get("pool")
    if temp is not None:
        logp = np.concatenate([np.log(P0), [-np.inf]])
        u = (np.arange(GRID) + 0.5) / GRID
        a, _margin = KD.keyed_actions(np.tile(logp, (GRID, 1)), u, np.full(GRID, temp))
        freq = np.bincount(a, minlength=5)[:4] / GRID
        sharp = P0 ** (1.0 / temp)
        sharp /= sharp.sum()
        out["draw"] = {"freq": [float(x) for x in freq], "illegal_drawn": int((a == 4).sum()),
                       "max_abs_vs_sharpened": float(np.abs(freq - sharp).max()),
                       "max_abs_vs_policy": float(np.abs(freq - P0).max()), "grid": GRID}
    json.dump(out, sys.stdout, sort_keys=True)


if __name__ == "__main__":
    main()
