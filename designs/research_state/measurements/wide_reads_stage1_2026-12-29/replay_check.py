"""WIDE-A stage 1: every unit of legs i and ii that was played more than once, and every game that hit our turn cap.

It asks whether re-playing a unit dropped a very long game: it compares each voided attempt with the counted play of the
same unit, game by game. It reads legs i and ii ONLY and never names leg ii-b, which was blind when this was written.

    python replay_check.py > replay_check.log
"""
from __future__ import annotations

import collections
import glob
import json
import os

ARCHIVE = os.path.expanduser("~/gen3ai_archive/wide_reads_2026-12-25")
LEGS = ("gap", "lever")
FIELDS = ("our_team", "turns", "result", "won", "hit_forfeit_limit")


def games(cell: str) -> list[dict]:
    with open(os.path.join(cell, "games.jsonl")) as fh:
        return [json.loads(line) for line in fh]


def key(game: dict) -> tuple[str, int]:
    return game["half"], game["index"]


def main() -> None:
    print("ATTEMPTS THAT DID NOT COUNT, by file (units.jsonl)")
    for leg in LEGS:
        for path in sorted(glob.glob(f"{ARCHIVE}/{leg}/state/anchor/kakuna/*/units.jsonl")):
            with open(path) as fh:
                ends = [e for e in map(json.loads, fh) if e["event"] == "end"]
            failed = collections.Counter(e["unit"] for e in ends if not e["counted"])
            counted = {e["unit"] for e in ends if e["counted"]}
            for unit, n in sorted(failed.items()):
                print(f"  {leg:5s} {unit}: {n} failed, then counted: {unit in counted}")

    print("\nEACH FAILED ATTEMPT AGAINST THE COUNTED PLAY OF THE SAME UNIT")
    for leg in LEGS:
        for part in sorted(glob.glob(f"{ARCHIVE}/{leg}/state/anchor/kakuna/*/cells/*.partial.*")):
            old, new = games(part), {key(g): g for g in games(part.split(".partial")[0])}
            caps = [key(g) for g in old if g["hit_forfeit_limit"]]
            kept = [k for k in caps if new[k]["hit_forfeit_limit"] and new[k]["result"] == "loss"]
            with open(os.path.join(part, "summary.json")) as fh:
                cause = json.load(fh)["failure"]["cause"]
            moved = [f"{key(g)}: " + ", ".join(f"{f} {g[f]} -> {new[key(g)][f]}" for f in FIELDS
                                               if g[f] != new[key(g)][f])
                     for g in old if any(g[f] != new[key(g)][f] for f in FIELDS)]
            print(f"  {os.path.basename(part)}: {cause}; {len(old)} games recorded; capped {caps}, "
                  f"kept as the same capped loss {len(kept)} of {len(caps)}; other games that differ: {moved or 'none'}")

    print("\nCAPPED GAMES AMONG THE COUNTED ONES (turn 250, our forfeit, booked a loss)")
    count: dict = collections.defaultdict(collections.Counter)
    for leg in LEGS:
        for cell in glob.glob(f"{ARCHIVE}/{leg}/state/anchor/kakuna/*/cells/*"):
            if ".partial" in cell:
                continue
            name, panel, _seed = os.path.basename(cell).split("__")
            c = count[leg, panel, name.split("_")[0]]
            for g in games(cell):
                c["games"] += 1
                c["capped"] += g["hit_forfeit_limit"]
                c["capped losses"] += g["hit_forfeit_limit"] and g["result"] == "loss"
    pct = {}
    for k, c in sorted(count.items()):
        pct[k] = 100 * c["capped"] / c["games"]
        print(f"  {k}: {dict(c)} = {pct[k]:.3f} pp of the arm's rate")
    with open(os.path.join(ARCHIVE, "stage1.json")) as fh:
        stat = json.load(fh)["statistics"]
    g, d = stat["G"]["psi_pp"], stat["D_fork"]["psi_pp"]
    print("\nTHE WORST THE CAP ITSELF COULD DO (every capped game of ONE side turned from a loss into a win)")
    print(f"  G      {g:+.2f} -> {g - pct['gap', 'wide72', 'nom']:+.2f} pp (bar 3)")
    print(f"  D_fork {d:+.2f} -> {d - pct['lever', 'wide72', 'c0']:+.2f} pp (bar 1)")


if __name__ == "__main__":
    main()
