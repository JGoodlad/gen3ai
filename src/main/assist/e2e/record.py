"""Record battles as ``main.live.client`` reads them: every room message, the packed team, every decision's frame.

    python -m main.assist.e2e.record --port 9721 --name asrec1 --opponent asbot1 --games 20 --out DIR [--model ZIP]

One JSON file per battle. ``parity.mjs`` feeds the same messages through the add-on's session and compares every frame,
byte for byte. The player's own choices are ``RandomPolicy``'s (diverse) or a model's.
"""
from __future__ import annotations

import argparse
import asyncio
import json
import random
from pathlib import Path
from typing import Any, Dict


async def run(a: argparse.Namespace) -> None:
    from main.live.client import ClientConfig, LiveClient
    from main.live.policy import ModelPolicy, RandomPolicy
    from main.play import resolve_uri
    from utils.team_sources import packed_teams
    teams = packed_teams(a.pool)
    rng = random.Random(a.seed)
    out = Path(a.out)
    out.mkdir(parents=True, exist_ok=True)
    recs: Dict[str, Dict[str, Any]] = {}
    current: Dict[str, Any] = {}

    def team() -> str:
        current["team"] = rng.choice(teams)
        return str(current["team"])

    def rec(room: str) -> Dict[str, Any]:
        return recs.setdefault(room, {"room": room, "name": a.name, "team": current["team"], "messages": [], "decisions": []})

    c = LiveClient(ClientConfig(uri=resolve_uri("local", a.port), username=a.name),
                   policy=ModelPolicy(a.model) if a.model else RandomPolicy(a.seed), team_fn=team,
                   on_message=lambda room, lines: rec(room)["messages"].append(lines),
                   on_decision=lambda d: rec(d.battle)["decisions"].append(
                       {"raw": d.frame.raw, "index": d.index, "token": d.token, "after": len(rec(d.battle)["messages"])}))
    await c.connect()
    try:
        for _ in range(a.games):
            r = (await c.challenge(a.opponent, 1))[0]
            (out / f"{r.battle}.json").write_text(json.dumps(recs.pop(r.battle)))
            print(r, flush=True)
    finally:
        await c.close()


if __name__ == "__main__":
    p = argparse.ArgumentParser()
    p.add_argument("--port", type=int, required=True)
    p.add_argument("--name", default="asrec1")
    p.add_argument("--opponent", required=True)
    p.add_argument("--games", type=int, default=1)
    p.add_argument("--seed", type=int, default=1)
    p.add_argument("--pool", default="pool")
    p.add_argument("--model", default=None)
    p.add_argument("--out", required=True)
    asyncio.run(run(p.parse_args()))
