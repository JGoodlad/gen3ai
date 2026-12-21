"""H1 OPP-T: is the opponents' sampling temperature the ONLY difference between an H1 fork and its X76 round-1
control? A frozen record of the registration (PREREG §4), two modes, CPU only, nothing created. G3 SIXES' guard
(``../g3_sixes_2026-12-20/config_diff.py``) with the lever changed and its Amendment T2 lesson applied BEFORE the
launch: the expected set is written from the trainer's RECORD (210 keys, derived keys included), not from the
parser's keys.

    # (1) before a launch, at a checkout of the pin with ITS src on PYTHONPATH: both argvs through the pin's own
    #     trainer parser (the launcher-owned tokens dropped), every parsed key compared
    cd <checkout at 9e97cad5> && PYTHONPATH=$PWD/src python <this> argv <X76 round-1 argv file> <H1 argv file>
    # (2) after a fork's first save and at its final: the run's recorded effective config against the control's
    #     archived record
    python <this> metadata <X76 r1 archive metadata.json> <models/rb_h1_oppt_s738N/metadata.json>

Exit 0 iff the keys that differ are EXACTLY the expected set and the lever reads 1.0 -> 0.5; exit 1 otherwise, every
difference printed. Mode 1 expects ``run_name`` and ``self_play_temp``. Mode 2 expects ``run_name``, ``run_dir``
and ``self_play_temp``, and nothing else, with three normalisations that are facts of the record and not of the
recipe: ``_disk_guard`` is the launch's free-disk measurement (only its ``status`` is compared); ``_explicit_flags``
and ``_recipe_typed`` are stringified sets, compared AS SETS.

WHY THE DERIVED KEYS MUST BE EQUAL HERE (each read at the pin, PREREG §4.3):

* ``_explicit_flags`` holds ``self_play_temp`` in BOTH arms. The launcher restores the parent's recorded value and
  hands it to the child typed (the control's dry run lists ``self_play_temp=1.0`` among its 41 restored knobs; an H1
  dry run lists 40 and carries the typed 0.5). So the set is EQUAL, and it must contain ``self_play_temp`` on both
  sides: a fork whose set lacks it did not receive the flag.
* ``_matchup_spec`` and ``_matchup_spec_hash`` are EQUAL. At the pin the recorded ``opponent_play`` temperature is
  built from ``--stable-opponent-temp``, never from ``--self-play-temp`` (``MatchupSpec.from_args``), so the lever
  does not appear in the matchup record and the hash does not move. Both recorded hashes are re-derived with the
  pin's own code (``MatchupSpec.spec_hash`` of the blob ``<pin>:src/agents/training/matchup_spec.py``); the recorded
  value is never trusted.

Both pins must be the swap's pin. Any other differing key, a lever value other than 1.0 -> 0.5, a set without the
flag, or a hash that is not the pin's is a FAIL = VOID with no further ruling. ``config_diff_test.py`` beside this
file pins the rule; ``config_guard_rehearsal.log`` is its rehearsal on X76 round 1's records.
"""
import ast
import json
import subprocess
import types
from pathlib import Path
import shlex
import sys

LEVER_KEY = "self_play_temp"
LEVER = (1.0, 0.5)                                  # control -> fork
EXPECTED_ARGV = {"run_name", LEVER_KEY}
EXPECTED_METADATA = {"run_name", "run_dir", LEVER_KEY}
PIN = "9e97cad5709da21a1f9d4d8846096c87eb17b1d0"   # the swap's pin: the control's AND the forks'
LAUNCHER_ONLY = ("--restart-interval-hours", "--pin-commit")
ABSENT = "<absent>"
PIN_SPEC_BLOB = "src/agents/training/matchup_spec.py"


def _tokens(path):
    toks = shlex.split(open(path).read())
    for flag in LAUNCHER_ONLY:
        if flag in toks:
            i = toks.index(flag)
            del toks[i:i + 2]
    return toks


def _diff(a, b):
    return {k: (a.get(k, ABSENT), b.get(k, ABSENT)) for k in sorted(set(a) | set(b))
            if a.get(k, ABSENT) != b.get(k, ABSENT)}


def _as_set(x):
    """A stringified ``frozenset({...})`` / ``set()`` of ``cli_args`` as a sorted list (anything else unchanged)."""
    if isinstance(x, str) and x.startswith("frozenset("):
        inner = x[len("frozenset("):-1]
        return sorted(ast.literal_eval(inner)) if inner else []
    return x


def _normalised(cli):
    out = {k: _as_set(v) for k, v in cli.items()}
    if isinstance(out.get("_disk_guard"), dict):
        out["_disk_guard"] = {"status": out["_disk_guard"].get("status")}
    return out


def pin_spec_hash(spec, pin=PIN, repo=None):
    """The hash the PIN'S OWN code gives the recorded matchup ``spec``: ``MatchupSpec.spec_hash`` of the pin's blob
    (``git show <pin>:src/agents/training/matchup_spec.py``, executed as its own module), applied to an object
    whose ``to_dict()`` is the recorded dict (the pin's ``spec_hash`` reads nothing else)."""
    repo = repo or Path(__file__).resolve().parent
    src = subprocess.run(["git", "-C", str(repo), "show", f"{pin}:{PIN_SPEC_BLOB}"], check=True, capture_output=True,
                         text=True).stdout
    mod = types.ModuleType(f"h1_pin_matchup_spec_{pin[:8]}")
    sys.modules[mod.__name__] = mod                     # the pin's dataclasses resolve their module by name
    try:
        exec(compile(src, f"{pin[:8]}:{PIN_SPEC_BLOB}", "exec"), mod.__dict__)
        recorded = types.SimpleNamespace(to_dict=lambda: spec)
        return mod.MatchupSpec.spec_hash(recorded)
    finally:
        del sys.modules[mod.__name__]


def derived_problems(a, b, hash_fn=pin_spec_hash):
    """The exact rule on the record's derived keys, for the control's (``a``) and the fork's (``b``) normalised
    ``cli_args``: ``[]`` iff ``_explicit_flags`` holds the lever's name on both sides and each recorded
    ``_matchup_spec_hash`` is the pin's own hash of that side's recorded ``_matchup_spec``. (Their EQUALITY across
    the arms is the key-set rule's: neither is an expected difference.)"""
    probs = []
    for who, cli in (("the control", a), ("the fork", b)):
        flags = cli.get("_explicit_flags")
        if not isinstance(flags, list):
            probs.append(f"{who}'s _explicit_flags is not a recorded set")
        elif LEVER_KEY not in flags:
            probs.append(f"{who}'s _explicit_flags does not hold {LEVER_KEY!r}: its child was not handed the flag")
        spec, rec = cli.get("_matchup_spec"), cli.get("_matchup_spec_hash")
        if not isinstance(spec, dict):
            probs.append(f"{who}'s _matchup_spec is not a recorded object")
            continue
        want = hash_fn(spec)
        if rec != want:
            probs.append(f"{who}'s _matchup_spec_hash is recorded as {rec!r}, but the pin's own code hashes its "
                         f"recorded spec to {want!r}")
    return probs


def judge_metadata(ma, mb, hash_fn=pin_spec_hash):
    """Mode 2 on two loaded ``metadata.json`` documents (the control's archived record, the fork's): 0 = OK."""
    probs = []
    if ma.get("git_hash") != PIN:
        probs.append(f"the control's recorded pin is {ma.get('git_hash')}, not {PIN}")
    if mb.get("git_hash") != PIN:
        probs.append(f"the H1 run's recorded pin is {mb.get('git_hash')}, not {PIN}")
    a, b = _normalised(ma["cli_args"]), _normalised(mb["cli_args"])
    probs += derived_problems(a, b, hash_fn)
    return _judge(_diff(a, b), len(set(a) | set(b)), probs, EXPECTED_METADATA)


def _judge(diff, n_keys, extra_problems=(), expected=frozenset(EXPECTED_ARGV)):
    for k, (x, y) in diff.items():
        print(f"  {k}: control {str(x)[:300]!r} -> H1 {str(y)[:300]!r}")
    probs = list(extra_problems)
    if set(diff) != set(expected):
        probs.append(f"the differing keys are {sorted(diff)}, not exactly {sorted(expected)}")
    if LEVER_KEY in diff and diff[LEVER_KEY] != LEVER:
        probs.append(f"{LEVER_KEY} is {diff[LEVER_KEY]!r}, not {LEVER!r}")
    if probs:
        print("CONFIG-DIFF FAIL: " + "; ".join(probs))
        return 1
    print(f"CONFIG-DIFF OK: {n_keys} keys compared; the only differences are run_name"
          + (", run_dir" if "run_dir" in diff else "") + f" and the lever ({LEVER_KEY} {LEVER[0]} -> {LEVER[1]})"
          + ("; _explicit_flags holds the flag on both sides and both recorded matchup hashes are the pin's own"
             if expected == EXPECTED_METADATA else ""))
    return 0


def main():
    if len(sys.argv) != 4 or sys.argv[1] not in ("argv", "metadata"):
        print(__doc__)
        return 2
    mode, ctl, h1 = sys.argv[1], sys.argv[2], sys.argv[3]
    if mode == "argv":
        from main.train.parser import build_parser
        a = vars(build_parser().parse_args(_tokens(ctl)))
        b = vars(build_parser().parse_args(_tokens(h1)))
        return _judge(_diff(a, b), len(set(a) | set(b)))
    return judge_metadata(json.load(open(ctl)), json.load(open(h1)))


if __name__ == "__main__":
    sys.exit(main())
