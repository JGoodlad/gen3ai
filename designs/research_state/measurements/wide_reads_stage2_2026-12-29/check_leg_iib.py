"""WIDE-A stage 2: leg ii-b's record without its per-deal rows, and its replayed units and capped games.

    python check_leg_iib.py > replay_check.log     # also writes records_summary.json

The same two checks as stage 1's `summarize_records.py` and `replay_check.py`, whose legs are fixed in their code; the
helpers that read a game file are imported from there.
"""
from __future__ import annotations

import collections
import glob
import hashlib
import json
import os
import sys

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, os.path.join(os.path.dirname(HERE), "wide_reads_stage1_2026-12-29"))
from replay_check import ARCHIVE, FIELDS, games, key  # noqa: E402

LEG = "lever_nonwide"


def summarize() -> None:
    path = f"{ARCHIVE}/{LEG}/record.json"
    with open(path, "rb") as fh:
        raw = fh.read()
    record = json.loads(raw)
    inputs = record.pop("inputs")
    out = {LEG: {"archived_record": path.replace(os.path.expanduser("~"), "~"),
                 "archived_record_sha256": hashlib.sha256(raw).hexdigest(),
                 "teams_dealt": {p: len(t) for p, t in inputs["teams"].items()},
                 "unplayed": inputs["unplayed"], "record_without_inputs": record}}
    with open(os.path.join(HERE, "records_summary.json"), "w") as fh:
        json.dump(out, fh, indent=1, sort_keys=True)
        fh.write("\n")
    with open(f"{ARCHIVE}/gap/record.json") as fh:
        dealt_in_leg_i = set(json.load(fh)["inputs"]["teams"]["nonwide72"])
    print("TEAMS OF nonwide72 DEALT IN LEG i AND NEVER IN LEG ii-b:",
          sorted(dealt_in_leg_i - set(inputs["teams"]["nonwide72"])))


def main() -> None:
    summarize()
    state = f"{ARCHIVE}/{LEG}/state/anchor/kakuna"
    ends = []
    for path in sorted(glob.glob(f"{state}/*/units.jsonl")):
        with open(path) as fh:
            ends += [e for e in map(json.loads, fh) if e["event"] == "end"]
    counted = {e["unit"] for e in ends if e["counted"]}
    print(f"\nUNITS COUNTED: {len(counted)}; ATTEMPTS THAT DID NOT COUNT:")
    for unit, n in sorted(collections.Counter(e["unit"] for e in ends if not e["counted"]).items()):
        print(f"  {unit}: {n} failed, then counted: {unit in counted}")

    print("\nEACH FAILED ATTEMPT AGAINST THE COUNTED PLAY OF THE SAME UNIT")
    for part in sorted(glob.glob(f"{state}/*/cells/*.partial.*")):
        old, new = games(part), {key(g): g for g in games(part.split(".partial")[0])}
        with open(os.path.join(part, "summary.json")) as fh:
            print(f"  {os.path.basename(part)}: {json.load(fh)['failure']['cause']}; {len(old)} games recorded")
        for g in old:
            n = new[key(g)]
            if g["hit_forfeit_limit"]:
                print(f"    capped {key(g)}: in the counted unit capped {n['hit_forfeit_limit']}, {n['result']}")
            for f in FIELDS:
                if g[f] != n[f]:
                    print(f"    differs {key(g)}: {f} {g[f]} -> {n[f]}")

    print("\nCAPPED GAMES AMONG THE COUNTED ONES (turn 250, our forfeit, booked a loss)")
    count: dict = collections.defaultdict(collections.Counter)
    for cell in glob.glob(f"{state}/*/cells/*"):
        if ".partial" not in cell:
            for g in games(cell):
                c = count[os.path.basename(cell).split("_")[0]]
                c["games"] += 1
                c["capped"] += g["hit_forfeit_limit"]
                c["capped losses"] += g["hit_forfeit_limit"] and g["result"] == "loss"
    pct = {arm: 100 * c["capped"] / c["games"] for arm, c in count.items()}
    for arm, c in sorted(count.items()):
        print(f"  {arm}: {dict(c)} = {pct[arm]:.3f} pp of the arm's rate")
    with open(os.path.join(HERE, "stage2.json")) as fh:
        d = json.load(fh)["leg_iib"]["statistics"]["D_fork_nonwide"]["psi_pp"]
    print("\nTHE MOST THE CAP ITSELF COULD DO (every capped game of ONE side turned from a loss into a win)")
    print(f"  D_fork on nonwide72 {d:+.2f} -> {d - pct['c0']:+.2f} to {d + pct['proc']:+.2f} pp")


if __name__ == "__main__":
    main()
