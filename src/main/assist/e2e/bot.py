"""A scripted opponent for the browser proof: accepts every challenge on a LOCAL server, plays seeded random moves.

    python -m main.assist.e2e.bot --port 9721 --name asbot1 --games 20 [--team PACKED] [--script CHOICES]

It is ``main.live.client.LiveClient`` with ``RandomPolicy``: never a public server (the port rule refuses the reserved
ones, and the address is loopback by construction).
"""
from __future__ import annotations

import argparse
import asyncio
import random


class ScriptPolicy:
    """The choices of ``script`` in order (a token as the reader names it: ``move substitute``, ``switch Skarmory``), each
    taken when it is legal at that decision; past the script, or when it is not, a seeded random legal choice."""

    def __init__(self, script: "list[str]", seed: int) -> None:
        self.script, self.rng = list(script), random.Random(seed)

    def choose(self, frame: "object") -> int:
        legal = [i for i in range(len(frame.mask)) if frame.mask[i] == 1 and i in frame.tokens]  # type: ignore[attr-defined]
        want = self.script.pop(0) if self.script else None
        return next((i for i in legal if frame.tokens[i] == want), None) or self.rng.choice(legal)  # type: ignore[attr-defined]


async def run(a: argparse.Namespace) -> None:
    from main.live.client import ClientConfig, LiveClient
    from main.live.policy import RandomPolicy
    from main.play import resolve_uri
    from utils.team_sources import packed_teams
    teams = packed_teams("pool")
    rng = random.Random(a.seed)
    policy = ScriptPolicy(a.script.split(","), a.seed) if a.script else RandomPolicy(a.seed)
    c = LiveClient(ClientConfig(uri=resolve_uri("local", a.port), username=a.name), policy=policy,
                   team_fn=lambda: a.team or rng.choice(teams))
    await c.connect()
    print("ready", flush=True)
    try:
        for i in range(a.games):
            # (--challenge NAME: the bot challenges, so NAME plays seat p2: the seat a ladder game gives half the time)
            r = (await (c.challenge(a.challenge, 1) if a.challenge else c.accept(None, 1)))[0]
            print(f"game {i + 1}: {r}", flush=True)
    finally:
        await c.close()


if __name__ == "__main__":
    p = argparse.ArgumentParser()
    p.add_argument("--port", type=int, required=True)
    p.add_argument("--name", default="asbot1")
    p.add_argument("--games", type=int, default=1)
    p.add_argument("--seed", type=int, default=1)
    p.add_argument("--team", default=None, help="a packed team to use in every game (default: a seeded pick from the pool); its first Pokemon leads")
    p.add_argument("--challenge", default=None, help="challenge this user instead of waiting to be challenged")
    p.add_argument("--script", default=None, help="its first choices, comma-separated, as the reader names them (move substitute,move thunderwave)")
    asyncio.run(run(p.parse_args()))
