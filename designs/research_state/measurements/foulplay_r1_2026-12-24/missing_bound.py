"""Amendment 2: how far the games left out could move each cell of the look. Run once, straight after `r1.py decide`.

    python missing_bound.py <record>/verdict.json <record>/missing_bound.json

It reads the verdict's counts and `state/events.jsonl` (units, attempts, whether they count; no result). A LOST unit was
attempted and never counted. Each lost game is scored as our loss, then as our win; the registered labels do not change.
"""
import json
import sys
from pathlib import Path

HERE = Path(__file__).resolve().parent
if str(HERE) not in sys.path:
    sys.path.insert(0, str(HERE))
import r1  # noqa: E402


def lost_units(events):
    """{unit name: attempts} for every unit attempted and never counted, from the runner's event rows."""
    tried, good = {}, set()
    for e in events:
        tried.setdefault(e["unit"], []).append(e["attempt"])
        if e["counts"]:
            good.add(e["unit"])
    return {u: a for u, a in sorted(tried.items()) if u not in good}


def bound(cell, lost):
    """One read cell with `lost` units scored all lost, then all won. Percentage points; the cell's own half-widths."""
    m = r1.GAMES * lost
    n, wins = cell["n"], cell["wins"]
    lo, hi = 100 * wins / (n + m), 100 * (wins + m) / (n + m)
    down, up = cell["rate_pp"] - cell["lo_pp"], cell["hi_pp"] - cell["rate_pp"]
    ends = {"all_lost": {"rate_pp": lo, "lo_pp": lo - down, "hi_pp": lo + up},
            "all_won": {"rate_pp": hi, "lo_pp": hi - down, "hi_pp": hi + up}}
    labels = {k: r1.label(v) for k, v in ends.items()}
    holds = {k: all(labels[e][k] == cell[k] for e in ends) for k in ("even", "band")}
    return {"lost_units": lost, "lost_games": m, **ends, "labels": labels, "holds": holds}


def main(verdict, out):
    doc = json.loads(Path(verdict).read_text())
    events = [json.loads(x) for x in (r1.STATE / "events.jsonl").read_text().splitlines()]
    lost = lost_units(events)
    got = {"lost": lost, "cells": {}}
    for key, cell in doc["cells"].items():
        arm, teams = key.split("/")
        mine = [u for u in lost if u.startswith(arm) and f"_{teams}_u" in u]
        short = cell["planned_units"] - cell["counted_units"]
        if cell["even"] == "NOT-READ":
            got["cells"][key] = {"lost_units": len(mine), "not_attempted_units": short - len(mine), "bound": "NOT-READ"}
            continue
        got["cells"][key] = {**bound(cell, len(mine)), "not_attempted_units": short - len(mine)}
    Path(out).write_text(json.dumps(got, indent=1) + "\n")
    print(json.dumps(got, indent=1))


if __name__ == "__main__":
    main(*sys.argv[1:3])
