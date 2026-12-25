"""A scripted opponent for the browser proof: accepts every challenge on a LOCAL server, plays seeded random moves.

    python -m main.assist.e2e.bot --port 9721 --name asbot1 --games 20 [--record DIR]

It is ``main.live.client.LiveClient`` with ``RandomPolicy``: never a public server (the port rule refuses the reserved
ones, and the address is loopback by construction).
"""
from __future__ import annotations

import argparse
import asyncio
import random


async def run(a: argparse.Namespace) -> None:
    from main.live.client import ClientConfig, LiveClient
    from main.live.policy import RandomPolicy
    from main.play import resolve_uri
    from utils.team_sources import packed_teams
    teams = packed_teams("pool")
    rng = random.Random(a.seed)
    c = LiveClient(ClientConfig(uri=resolve_uri("local", a.port), username=a.name), policy=RandomPolicy(a.seed),
                   team_fn=lambda: rng.choice(teams))
    await c.connect()
    print("ready", flush=True)
    try:
        for i in range(a.games):
            r = (await c.accept(None, 1))[0]
            print(f"game {i + 1}: {r}", flush=True)
    finally:
        await c.close()


if __name__ == "__main__":
    p = argparse.ArgumentParser()
    p.add_argument("--port", type=int, required=True)
    p.add_argument("--name", default="asbot1")
    p.add_argument("--games", type=int, default=1)
    p.add_argument("--seed", type=int, default=1)
    asyncio.run(run(p.parse_args()))
