"""The Arena's Foul Play agent on a websocket: `run.py` of this read's own Foul Play checkout. A frozen record of the
registration (PREREG §3), never a tool; `setup_foulplay.sh` copies it over the checkout's `run.py` and commits it there.

`fp.pkmn_ai.PkmnAiAgent` (fork scheibo/foul-play, branch pkmn.ai, 2006827f) is the agent the pkmn.ai Arena runs. It reads
Showdown lines on stdin and answers with a bare choice. Here a socket stands where the Arena's coordinator stood: the
lines go in unchanged, and after each active request one `|inactive|` clock line follows, which is what makes the agent
move. Nothing in the agent, its search or its data is changed. Three things are set from outside:

- FP_MAX_ITERS worlds' visits are the budget, FP_TIME_MS only a guard that is never meant to bind (FP_DYNAMIC_CLOCK=0:
  the Arena's clock rule shortens the WALL time of long games, which would let a busy core weaken the search);
- FP_WORKERS worlds run at once (the worlds are all sampled first, so this changes the wall time and no search);
- the team of game g is the g-th draw of random.Random("<FP_TEAM_SEED>:<role>") over the sorted files of --team-name.

It logs in with a bare `/trn` (our front end accepts any assertion), so no outside server is contacted. It never logs a
result. One `R1DEC` line a decision: turn, worlds, the least and the mean visits a world, the worlds below the budget
that had more than one option, wall seconds, and the search's CPU seconds.
"""
import argparse
import asyncio
import json
import logging
import os
import random
import sys
import time

import websockets

from fp import pkmn_ai
from fp.config import FoulPlayConfig
from fp.teams.team_converter import export_to_packed

log = logging.getLogger("r1")
CLOCK = "|inactive|Time left: 150.0 sec this turn | 150.0 sec total | 0.0 sec grace"
_WORLDS = []


def team_files(d):
    out = []
    for root, dirs, names in os.walk(d):
        dirs[:] = sorted(x for x in dirs if not x.startswith("."))
        out += [os.path.join(root, f) for f in sorted(names) if not f.startswith(".")]
    if not out:
        raise SystemExit(f"no team files under {d}")
    return sorted(out)


def instrument(cap, workers):
    """Record every world's visits (a world with one option is a forced quick exit at 100, never a shortfall), and hold
    the shared pool at ``workers`` threads."""
    import fp.search.main as sm

    pool = sm.get_shared_executor
    sm.get_shared_executor = lambda _n: pool(workers)
    raw = sm.get_result_from_mcts

    def wrapped(state, search_time_ms, index, threads, max_iterations=0):
        t = time.thread_time()
        res = raw(state, search_time_ms, index, threads, max_iterations)
        _WORLDS.append((int(res.total_visits), len(res.side_one), time.thread_time() - t))
        return res

    sm.get_result_from_mcts = wrapped


def decide(agent, cap):
    _WORLDS.clear()
    t = time.monotonic()
    choice = agent.handle_line(CLOCK)
    wall = time.monotonic() - t
    real = [v for v, n, _ in _WORLDS if n > 1]
    log.info("R1DEC turn=%s worlds=%d real=%d min=%d mean=%d short=%d wall=%.2f cpu=%.2f",
             getattr(agent.battle, "turn", None), len(_WORLDS), len(real), min(real or [0]),
             sum(real) // max(1, len(real)), sum(v < cap for v in real), wall, sum(c for _, _, c in _WORLDS))
    return choice


async def main():
    p = argparse.ArgumentParser()
    for a in ("--websocket-uri", "--ps-username", "--bot-mode", "--pokemon-format", "--team-name"):
        p.add_argument(a, required=True)
    p.add_argument("--user-to-challenge", default=None)
    p.add_argument("--run-count", type=int, default=1)
    p.add_argument("--log-level", default="INFO")
    p.add_argument("--search-time-ms", type=int)          # main.anchors' names for the budget: checked, not used
    p.add_argument("--search-parallelism", type=int)
    p.add_argument("--search-threads", type=int)
    a = p.parse_args()
    logging.basicConfig(level=a.log_level, stream=sys.stdout, format="%(levelname)-8s %(name)s: %(message)s", force=True)

    cfg = pkmn_ai.ArenaConfig.from_env()
    if (cfg.search_time_ms, cfg.parallelism, cfg.search_threads) != (a.search_time_ms, a.search_parallelism, a.search_threads):
        raise SystemExit("the FP_* environment and main.anchors' flags name different budgets")
    if cfg.dynamic_clock or os.environ.get("PKMN_AI_OFFLINE") != "1":
        raise SystemExit("set FP_DYNAMIC_CLOCK=0 and PKMN_AI_OFFLINE=1")
    cfg.pokemon_format = a.pokemon_format
    cfg.emit_info = False
    agent = pkmn_ai.PkmnAiAgent(cfg)
    FoulPlayConfig.parallelism = cfg.parallelism * cfg.batches_norm      # every world of a decision in ONE batch...
    instrument(cfg.max_iterations, int(os.environ["FP_WORKERS"]))        # ...on FP_WORKERS threads
    seed, role = int(os.environ["FP_TEAM_SEED"]), a.bot_mode
    files, draw = team_files(a.team_name), random.Random(f"{os.environ['FP_TEAM_SEED']}:{role}")
    log.info("R1CFG worlds=%dx%d visits=%d guard_ms=%d workers=%s files=%d", cfg.parallelism, cfg.batches_norm,
             cfg.max_iterations, cfg.search_time_ms, os.environ["FP_WORKERS"], len(files))

    async with websockets.connect(a.websocket_uri, max_size=None, ping_interval=None) as ws:
        async def send(room, text):
            await ws.send(f"{room}|{text}")

        async for msg in ws:
            if "|challstr|" in msg:
                break
        await send("", f"/trn {a.ps_username},0,")
        await asyncio.sleep(1)
        log.info("Successfully logged in")
        loop = asyncio.get_running_loop()
        for g in range(a.run_count):
            path = draw.choice(files)
            with open(path) as f:
                packed = export_to_packed(f.read())
            log.info("R1TEAM game=%d file=%s", g, os.path.basename(path))
            random.seed(f"{seed}:{role}:{g}")
            await send("", f"/utm {packed}")
            if a.bot_mode == "challenge_user":
                await send("", f"/challenge {a.user_to_challenge},{a.pokemon_format}")
            agent.handle_line(f"|utm|{packed}")
            room = None
            done = False
            while not done:
                msg = await ws.recv()
                lines = msg.split("\n")
                if not lines[0].startswith(">battle-"):
                    s = msg.split("|")
                    if (a.bot_mode == "accept_challenge" and len(s) == 9 and s[1] == "pm"
                            and s[4].startswith("/challenge") and s[5] == a.pokemon_format):
                        await send("", f"/accept {s[2].strip()}")
                    continue
                if room is None:
                    room = lines[0][1:].strip()
                    agent.handle_line("|init|battle")
                    log.info("Starting battle %s", room)
                if lines[0][1:].strip() != room:
                    continue
                for line in lines[1:]:
                    if line.startswith(("|init|", "|title|", "|j|", "|l|")):
                        continue
                    if line.startswith("|win|") or line in ("|tie", "|tie|"):
                        done = True
                    if line.startswith("|error|"):
                        log.warning("R1ERR %s", line)
                    agent.handle_line(line)
                    ask = line.startswith("|request|") and agent.has_active_request
                    if line.startswith("|error|[Invalid choice]"):
                        agent.has_active_request = ask = True
                    if ask and not done:
                        rqid = json.loads(line[9:]).get("rqid") if line.startswith("|request|") else rqid
                        choice = await loop.run_in_executor(None, decide, agent, cfg.max_iterations)
                        await send(room, f"/choose {choice}|{rqid}")
            await send("", f"/leave {room}")
            log.info("R1END game=%d", g)


if __name__ == "__main__":
    asyncio.run(main())
