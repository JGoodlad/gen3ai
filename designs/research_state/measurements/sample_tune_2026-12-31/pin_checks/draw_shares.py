"""What each side really draws at the training pin: the pin's own MatchupSpec and builders on an argv file, 200,000 draws
a side. ``cd <pin checkout> && PYTHONPATH=$PWD/src python <this> <argv file> [<argv file> ...]``. CPU, no game."""
import collections
import json
import random
import shlex
import sys

from agents.training.matchup_spec import MatchupSpec
from main.train.parser import build_parser
from utils.team_corpora import load_corpus
from utils.team_loader import TeamLoader
from utils.teambuilder import Gen3Teambuilder

N = 200_000
GAMES = 451_000        # a COOL fork's games: 406,164 tracked (metadata team_win_rates, which leave out bias draws) / 0.9
corpus = Gen3Teambuilder(list(load_corpus("smogon32_v1").texts)).packed_teams
loader = TeamLoader()
sample, every = loader.get_sample_teams(), loader.get_all_teams()
home = Gen3Teambuilder(sample).packed_teams
# the pool holds OUR Curse RestLax ForreDol, the corpus the live one: both count as that one of the 32 here
moved = [i for i, t in enumerate(corpus) if t not in set(home)]
assert len(moved) == 1 and moved[0] == 17, moved
the32 = set(corpus) | {home[17]}
for path in sys.argv[1:]:
    toks = shlex.split(open(path).read())
    for flag in ("--restart-interval-hours", "--pin-commit"):
        i = toks.index(flag)
        del toks[i:i + 2]
    m = MatchupSpec.from_args(build_parser().parse_args(toks))
    print(path.rsplit("/", 1)[-1], json.dumps((m.to_dict()["trainee_teams"].get("mix") or {}).get("share")))
    for side, src in (("trainee", m.trainee_teams), ("opponent", m.opponent_teams), ("eval trainee", m.eval_trainee_teams)):
        b = src.build(every, sample)
        b._rng = random.Random(20261231)
        c = collections.Counter(b.yield_team() for _ in range(N))
        s = sum(c[t] for t in the32) / N
        rest = sum(c[t] for t in set(home) - the32) / N
        lo = min(c[t] for t in corpus)
        print(f"  {side:12s}: the 32 {100 * s:5.2f} % (about {s * GAMES / 32:,.0f} of a fork's games a team); the 40 promoted sample teams "
              f"{100 * rest:5.2f} %; the rest of the pool {100 * (1 - s - rest):5.2f} %; the least drawn corpus team {lo}")
