"""SAMPLE-TUNE: the EFFECTIVE-LEVER guard (PREREG.md §4.3, §5.3). Two things must be true of every start of a fork: it
practises on the 32 teams (the lever), and it follows COOL's learning-rate schedule (what it shares with its control).
A frozen record: CPU only, no model, no game, no win or evaluation figure. The schedule half is COOL's own guard, loaded
by path from its frozen folder (the parents, the start rate, the schedule and the target are COOL's to the digit).

    python lever_guard.py record <COOL archive metadata.json> <fork metadata.json> [--pin-src <checkout at 9e97cad5>/src]
    python lever_guard.py curve  <fork run dir> [--final]         # PYTHONPATH = main's src, in a CPU lane
    python lever_guard.py starts <launcher log> <child argv record> <fork run dir>
    python lever_guard.py teams  <fork run dir> [--final]         # did the draws really change? (below)

Exit 0 = OK; exit 1 = FAIL = that fork is VOID (§5.3). ``record``: BOTH sides type the schedule (COOL's R1 to R4 on each),
the fork alone types the two team-mix flags, once each, at the registered values. ``curve``: COOL's, unchanged.
``starts``: COOL's (each start handed both schedule flags, no restart from a crash save or a zip without the start rate)
plus the two team-mix flags on every start. ``teams``: the run's own record of games by POOL team (``metadata.json``
``team_win_rates``, COUNTS only) leaves out corpus and bias draws, so the lever takes a known bite out of it. A fork's tracked
games over its trained steps must be :data:`RATIO` of the control's, within :data:`RATIO_BAND`; a lever that did not reach the
draws reads 1.0. It never reads a win count.
"""
import importlib.util
import json
import sys
from pathlib import Path

HERE = Path(__file__).resolve().parent
_spec = importlib.util.spec_from_file_location("cool_lever_guard", HERE.parent / "cool_2026-12-22" / "lever_guard.py")
COOL = importlib.util.module_from_spec(_spec)
_spec.loader.exec_module(COOL)

MIX_FLAGS = {"--team-mix": "smogon32_v1@ALL:0.4", "--team-mix-sides": "trainee"}
#: tracked draws (the pool branch alone): 0.6 x 0.9 of a fork's games against the control's 0.9
RATIO = 0.6
RATIO_BAND = (0.55, 0.65)
#: tracked games a million steps of COOL's three forks (406,164 / 19.96M and its siblings; `teams` re-reads the control)
CTL = Path("/home/goodlad/gen3ai_archive/cool/finals")


def mix_problems(who, command, want=True):
    probs = []
    for flag, value in MIX_FLAGS.items():
        got = COOL.flag_values(command, flag)
        if got != ([value] if want else []):
            probs.append(f"{who}: types {flag} as {got!r}, not {[value] if want else []!r}")
    return probs


def judge_record(ctl, fork, probe):
    probs = COOL.side_problems("the control", ctl, True, probe) + COOL.side_problems("the fork", fork, True, probe)
    probs += mix_problems("the control's command", ctl.get("original_command"), False)
    probs += mix_problems("the fork's command", fork.get("original_command"))
    a, b = ctl.get("cli_args") or {}, fork.get("cli_args") or {}
    probs += [f"cli_args.{k} differs across the sides: {a.get(k)!r}, {b.get(k)!r}" for k in COOL.OTHER_SETTERS
              if a.get(k, "<absent>") != b.get(k, "<absent>")]
    return probs


def judge_starts(launcher_log, childargv, run_dir, parents=None, sidecar=None):
    probs, lines = COOL.judge_starts(launcher_log, childargv, run_dir, parents=parents, sidecar=sidecar)
    for ln in childargv.splitlines():
        if " child " in ln and "UNCAPTURED" not in ln:
            who, _, argv = ln.partition(": ")
            probs += mix_problems(who.split(" ", 2)[-1], argv)
    return probs, lines


def tracked_rate(meta):
    """Tracked games a million trained steps since the fork (counts; no win figure is read)."""
    t = meta["team_win_rates"]
    span = int(t["step"]) - COOL.fork_step_of(meta)
    if span <= 0:
        raise ValueError(f"the team record's step {t['step']} is not past the fork step")
    return 1e6 * int(t["n_games"]) / span


def judge_teams(ctl, fork):
    r = tracked_rate(fork) / tracked_rate(ctl)
    ok = RATIO_BAND[0] <= r <= RATIO_BAND[1]
    return ([] if ok else [f"the fork's games on tracked pool teams are {r:.3f} of the control's a step, outside "
                           f"{RATIO_BAND}: about {RATIO} is what a share of 0.4 gives, 1.0 is no lever"]), r


def main(argv):
    pin_src = COOL.PIN_SRC
    if "--pin-src" in argv:
        i = argv.index("--pin-src")
        pin_src = Path(argv[i + 1])
        del argv[i:i + 2]
    if len(argv) == 3 and argv[0] == "record":
        ctl, fork = (json.load(open(p)) for p in argv[1:])
        return COOL._finish(judge_record(ctl, fork, lambda cli, step: COOL.probe_at_pin(cli, step, pin_src)),
                            "both sides type COOL's schedule and nothing else sets the rate; the fork alone types the "
                            "team mix")
    if len(argv) == 4 and argv[0] == "starts":
        probs, lines = judge_starts(open(argv[1], errors="replace").read(), open(argv[2]).read(), argv[3],
                                    parents=COOL.PARENTS)
        print("\n".join(lines))
        return COOL._finish(probs, "every start was handed both schedule flags and both team-mix flags, and every "
                                   "restart resumed a zip whose sidecar carries the schedule's start")
    if argv and argv[0] == "curve":
        return COOL.main(argv)
    if argv and argv[0] == "teams":
        run = Path(argv[1])
        fork = json.load(open(run / "metadata.json"))
        ctl = json.load(open(CTL / run.name.replace("rb_samp_", "rb_cool_") / "metadata.json"))
        probs, r = judge_teams(ctl, fork)
        return COOL._finish(probs, f"tracked pool games a step are {r:.3f} of the control's (registered: about {RATIO})")
    print(__doc__)
    return 2


if __name__ == "__main__":
    sys.exit(main(sys.argv[1:]))
