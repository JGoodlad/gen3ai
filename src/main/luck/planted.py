"""PLANTED CASES: tiny one-against-one games whose luck is known by construction
(``designs/tools/luck_tracker.md`` §6; the tests are ``planted_integration_test.py``).

Each case is a scripted game found by scanning dice seeds for a pattern, so it is rebuilt from nothing at every run
(no stored fixture to go stale against the simulator). With a forward that answers 0.5 at every position
(:func:`flat_forward`) only the RESULT moves the estimate, so what the tracker must say is arithmetic:

* ``losing_crit``: the viewer's Jolteon out-speeds Milotic and wins in two hits; Milotic needs two hits as well. A
  critical hit on turn 1 knocks Jolteon out at once: the crit lost the game.
* ``harmless_crit``: Jolteon's SECOND Thunderbolt is a critical hit. It would have knocked Milotic out anyway.
* ``idle_miss``: Milotic's Hydro Pump misses on turn 1. Jolteon wins on turn 2 either way.
* ``early_wake``: the viewer's Breloom puts Milotic to sleep and needs three more hits; Milotic wakes before the
  third and knocks it out. The wake is decided by a counter the simulator rolled when the sleep began, so this case
  fails unless that counter is drawn again at each turn (``engine.held_dice``).
* ``free_choice``: Jolteon also knows Agility and Milotic also knows Recover; Jolteon wins with two Thunderbolts.
  Before its second, Thunderbolt wins at once and Agility loses to Surf: the case for tests about a CHOICE, where
  the choice is worth the game and the opponent's own choice is worth half of it.
* ``clean_win`` (the judges' case, ``designs/tools/luck_judges.md`` §4): Jolteon also knows Flash and wins with two
  plain Thunderbolts. With :func:`wrong_forward`, whose pick is always Flash, the second Thunderbolt is a departure
  that wins on the spot where the pick loses: a judge must rule for the choice and against the pick.
"""
from __future__ import annotations

from typing import Dict, List, Optional, Sequence

import numpy as np

from main.luck.engine import seeds_for

JOLTEON = "Jolteon||Leftovers|VoltAbsorb|Thunderbolt|Timid|,,,252,4,252|M||||"
JOLTEON_FLASH = "Jolteon||Leftovers|VoltAbsorb|Thunderbolt,Flash|Timid|,,,252,4,252|M||||"
MILOTIC_SURF = "Milotic||Leftovers|MarvelScale|Surf|Modest|252,,,252,4,|F||||"
MILOTIC_PUMP = "Milotic||Leftovers|MarvelScale|HydroPump|Modest|252,,,252,4,|F||||"
JOLTEON_TWO = "Jolteon||Leftovers|VoltAbsorb|Thunderbolt,Agility|Timid|,,,252,4,252|M||||"
MILOTIC_TWO = "Milotic||Leftovers|MarvelScale|Surf,Recover|Modest|252,,,252,4,|F||||"
BRELOOM = "Breloom||Leftovers|EffectSpore|Spore,SkyUppercut|Adamant|252,252,,,4,|M||||"
MILOTIC_ICE = "Milotic||Leftovers|MarvelScale|IceBeam|Modest|252,,,252,4,|F||||"


def flat_forward(rows: np.ndarray, masks: np.ndarray) -> np.ndarray:
    """A forward that knows nothing: every legal action equal, every position worth 0.5."""
    out = np.zeros((len(rows), 12), dtype=np.float32)
    out[:, 11] = 0.5
    return out


def wrong_forward(rows: np.ndarray, masks: np.ndarray) -> np.ndarray:
    """A forward whose pick is WRONG by construction: it always prefers the second move (``clean_win``: Flash) and
    rates every position 0.5."""
    out = flat_forward(rows, masks)
    out[:, MOVE1 + 1] = 5.0
    return out


def _has(lines: Sequence[str], *needles: str) -> bool:
    return all(any(n in ln for ln in lines) for n in needles)


def _turns(lines: Sequence[str]) -> Dict[int, List[str]]:
    out: Dict[int, List[str]] = {}
    t = 0
    for ln in lines:
        if ln.startswith("|turn|"):
            t = int(ln.split("|")[2])
        out.setdefault(t, []).append(ln)
    return out


def _losing_crit(lines: Sequence[str], winner: Optional[int]) -> bool:
    t = _turns(lines)
    return winner == 1 and max(t) == 1 and _has(t[1], "|-crit|p1a: Jolteon", "|faint|p1a: Jolteon")


def _harmless_crit(lines: Sequence[str], winner: Optional[int]) -> bool:
    t = _turns(lines)
    return (winner == 0 and max(t) == 2 and not _has(t[1], "|-crit|") and _has(t[2], "|-crit|p2a: Milotic")
            and not _has(t[1], "[miss]"))


def _idle_miss(lines: Sequence[str], winner: Optional[int]) -> bool:
    t = _turns(lines)
    return winner == 0 and max(t) == 2 and _has(t[1], "|move|p2a: Milotic|Hydro Pump|p1a: Jolteon|[miss]") \
        and not _has(lines, "|-crit|")


def _early_wake(lines: Sequence[str], winner: Optional[int]) -> bool:
    t = _turns(lines)
    woke = [k for k, v in t.items() if _has(v, "|-curestatus|p2a: Milotic|slp")]
    slept = [k for k, v in t.items() if _has(v, "|cant|p2a: Milotic|slp")]
    return (winner == 1 and bool(woke) and len(slept) == 1 and _has(t[1], "|-status|p2a: Milotic|slp")
            and not _has(lines, "|-crit|") and not _has(lines, "Effect Spore") and not _has(lines, "[miss]"))


def _two_plain_hits(lines: Sequence[str], winner: Optional[int]) -> bool:
    t = _turns(lines)
    return winner == 0 and max(t) == 2 and not _has(lines, "|-crit|") and not _has(lines, "[miss]")


#: the action index of a set's first move (0-5 are the switches)
MOVE1 = 6
#: name -> (p1 team, p2 team, p1's action at its n-th decision, the pattern)
CASES: Dict[str, tuple] = {
    "losing_crit": (JOLTEON, MILOTIC_SURF, lambda n: MOVE1, _losing_crit),
    "harmless_crit": (JOLTEON, MILOTIC_SURF, lambda n: MOVE1, _harmless_crit),
    "idle_miss": (JOLTEON, MILOTIC_PUMP, lambda n: MOVE1, _idle_miss),
    "free_choice": (JOLTEON_TWO, MILOTIC_TWO, lambda n: MOVE1, _two_plain_hits),
    "clean_win": (JOLTEON_FLASH, MILOTIC_SURF, lambda n: MOVE1, _two_plain_hits),
    "early_wake": (BRELOOM, MILOTIC_ICE, lambda n: MOVE1 if n == 0 else MOVE1 + 1, _early_wake),
}


def build(name: str, scan: int = 600, core=None) -> dict:
    """The case's core input log (the first scanned seed whose game shows the pattern). Raises when none does."""
    from main.value_search.playout import engine_lib
    from utils.rust_env.successors import SearchCore, play_out

    p1, p2, mine, pattern = CASES[name]
    log = {"format_id": "gen3ou", "seed": "1,2,3,4", "names": ["Viewer", "Opponent"], "teams": [p1, p2], "cmds": []}
    own = core is None
    core = core or SearchCore(lib=engine_lib())
    try:
        count: Dict[int, int] = {}

        def policy(rows: np.ndarray, masks: np.ndarray, who: np.ndarray) -> np.ndarray:
            acts = np.zeros(len(who), dtype=np.int32)
            for i, w in enumerate(who):
                b, s = int(w) // 2, int(w) % 2
                if s == 0:
                    n = count.get(b, 0)
                    count[b] = n + 1
                    a = mine(n + 1)                 # the root action was decision 0
                else:
                    a = MOVE1
                acts[i] = a if masks[i][a] else int(masks[i].argmax())
            return acts

        for seed in seeds_for(f"planted:{name}", scan):
            count.clear()
            lg = dict(log, seed=seed)
            res = play_out(lg, 0, "p1", policy=policy, seeds=[None], actions=[mine(0)], stall=None, keep_cmds=True,
                           text="p1", core=core)
            b = res.branches[0]
            e = b["end"]
            if e is None or e["truncated"]:
                continue
            if pattern(list(res.prefix_text) + list(b["text"]), e["winner"]):
                return dict(lg, cmds=list(b["cmds"]))
    finally:
        if own:
            core.close()
    raise LookupError(f"no seed of {scan} shows the planted case {name!r}")
