"""G3 SIXES: is the team mix the ONLY difference between a G3 fork and its X76 round-1 control? A frozen record of
the registration (PREREG §4), two modes, CPU only, nothing created:

    # (1) before a launch, at a checkout of the G3 pin with ITS src on PYTHONPATH: both argvs through the pin's own
    #     trainer parser (the launcher-owned tokens dropped), every parsed key compared
    cd <checkout at 3b5f47b7> && PYTHONPATH=$PWD/src python <this> argv <X76 round-1 argv file> <G3 argv file>
    # (2) after a fork's first save: the run's recorded effective config against the control's archived record
    python <this> metadata <X76 r1 archive metadata.json> <models/rb_g3_sixes_s738N/metadata.json>

Exit 0 iff the keys that differ are EXACTLY ``EXPECTED`` (and, in mode 2, the two pins are the registered pair);
exit 1 otherwise, every difference printed. ``run_name`` differs by construction; ``team_mix`` and
``team_mix_sides`` are the lever. The parent (``model``), the seed, the target and every recipe knob must be equal.

Mode 2 reads the record's ``cli_args`` with three normalisations, each a fact of the record and not of the recipe:
``run_dir`` follows ``run_name`` (expected to differ); ``_disk_guard`` is the launch's free-disk measurement (only
its ``status`` is compared); ``_explicit_flags`` and ``_recipe_typed`` are stringified sets, compared AS SETS, and
``_explicit_flags`` may differ only by the lever's two names.

AMENDMENT T2 (2026-12-20, PREREG §14; the orchestrator's ruling). The trainer also records two DERIVED keys the
registered expected set did not list, and the registered guard fired on fork 1's first save because of them. Mode 2
now requires them to differ, EXACTLY so (:func:`spec_problems`):

* ``_matchup_spec`` (the resolved matchup) differs from the control's at ``/trainee_teams/mix`` and
  ``/opponent_teams/mix`` and NOWHERE else; each is absent in the control and, in the fork, equal key for key to the
  registered block ``MIX_BLOCK`` (corpus, tier, share, n, the three sha256);
* ``_matchup_spec_hash`` equals the hash the G3 PIN'S OWN code computes from the fork's recorded ``_matchup_spec``
  (:func:`pin_spec_hash`: ``MatchupSpec.spec_hash`` of the blob ``<pin>:src/agents/training/matchup_spec.py``, read
  with ``git show``; the recorded value is never trusted), and differs from the control's.

Any other differing path, a block that is not the registered one, or a hash that is not the pin's is a FAIL = VOID
with no further ruling. ``config_diff_test.py`` beside this file pins the rule.
"""
import ast
import json
import subprocess
import types
from pathlib import Path
import shlex
import sys

EXPECTED = {"run_name", "team_mix", "team_mix_sides"}
LEVER = {"team_mix": (None, "x62_recomb_v1@ALL:0.5"), "team_mix_sides": (None, "both")}
CONTROL_PIN = "9e97cad5709da21a1f9d4d8846096c87eb17b1d0"
G3_PIN = "3b5f47b7976f497ecd55688acf415cae66570c78"
LAUNCHER_ONLY = ("--restart-interval-hours", "--pin-commit")
#: the registered team-mix block (PREREG §4.1, §5.3): what ``_matchup_spec`` gains on EACH side, key for key
MIX_BLOCK = {"schema": "gen3_team_mix_v1", "corpus": "x62_recomb_v1", "tier": "ALL", "share": 0.5, "n": 12000,
             "tier_sha256": "f20326386208905b3e819ea77c8922fdc54bda276b0a97cbf32ce179f7674d69",
             "data_sha256": "60a4d2e02b68a11da0c284aa4d8ae156b32e199bf6ea0e64000b919016fc5ea6",
             "manifest_sha256": "4204418607edb1e9b4b2032af4b2e7da7bcd17a2eb11ed3331bbb6b6682f6b6c"}
MIX_PATHS = ("/opponent_teams/mix", "/trainee_teams/mix")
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
    return {k: (a.get(k, "<absent>"), b.get(k, "<absent>")) for k in sorted(set(a) | set(b))
            if a.get(k, "<absent>") != b.get(k, "<absent>")}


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


def pin_spec_hash(spec, pin=G3_PIN, repo=None):
    """The hash the PIN'S OWN code gives the recorded matchup ``spec``: ``MatchupSpec.spec_hash`` of the pin's blob
    (``git show <pin>:src/agents/training/matchup_spec.py``, executed as its own module), applied to an object
    whose ``to_dict()`` is the recorded dict (the pin's ``spec_hash`` reads nothing else)."""
    repo = repo or Path(__file__).resolve().parent
    src = subprocess.run(["git", "-C", str(repo), "show", f"{pin}:{PIN_SPEC_BLOB}"], check=True, capture_output=True,
                         text=True).stdout
    mod = types.ModuleType(f"g3_pin_matchup_spec_{pin[:8]}")
    sys.modules[mod.__name__] = mod                     # the pin's dataclasses resolve their module by name
    try:
        exec(compile(src, f"{pin[:8]}:{PIN_SPEC_BLOB}", "exec"), mod.__dict__)
        recorded = types.SimpleNamespace(to_dict=lambda: spec)
        return mod.MatchupSpec.spec_hash(recorded)
    finally:
        del sys.modules[mod.__name__]


def walk(x, y, path=""):
    """Every path at which two JSON values differ: ``[(path, x, y), ...]``; a key one side lacks is ``ABSENT``."""
    if isinstance(x, dict) and isinstance(y, dict):
        out = []
        for k in sorted(set(x) | set(y)):
            if k not in x or k not in y:
                out.append((f"{path}/{k}", x.get(k, ABSENT), y.get(k, ABSENT)))
            else:
                out += walk(x[k], y[k], f"{path}/{k}")
        return out
    return [] if x == y else [(path, x, y)]


def spec_problems(a, b, hash_fn=pin_spec_hash):
    """Amendment T2's exact rule on the two derived keys of the control's (``a``) and the fork's (``b``) ``cli_args``:
    ``[]`` iff ``_matchup_spec`` differs only by the registered mix block on both sides and ``_matchup_spec_hash`` is
    the pin's own hash of the fork's recorded spec and differs from the control's."""
    sa, sb = a.get("_matchup_spec"), b.get("_matchup_spec")
    if not (isinstance(sa, dict) and isinstance(sb, dict)):
        return ["_matchup_spec is not a recorded object on both sides"]
    probs = []
    d = walk(sa, sb)
    paths = [p for p, _, _ in d]
    if paths != list(MIX_PATHS):
        probs.append(f"_matchup_spec differs at {paths}, not exactly at {list(MIX_PATHS)}")
    for side in ("opponent_teams", "trainee_teams"):
        if isinstance(sa.get(side), dict) and "mix" in sa[side]:
            probs.append(f"_matchup_spec/{side}/mix is present in the control's record: {sa[side]['mix']!r}")
    for path, x, y in d:
        if path in MIX_PATHS:
            if y != MIX_BLOCK:
                probs.append(f"_matchup_spec{path} is {y!r}, not the registered block {MIX_BLOCK!r}")
    ha, hb = a.get("_matchup_spec_hash"), b.get("_matchup_spec_hash")
    want = hash_fn(sb)
    if hb != want:
        probs.append(f"_matchup_spec_hash is recorded as {hb!r}, but the pin's own code hashes the recorded spec to "
                     f"{want!r}")
    if hb == ha:
        probs.append(f"_matchup_spec_hash {hb!r} equals the control's")
    if hash_fn(sa) != ha:
        probs.append(f"the control's _matchup_spec_hash is recorded as {ha!r}, but the pin's own code hashes its "
                     f"recorded spec to {hash_fn(sa)!r}")
    return probs


def judge_metadata(ma, mb, hash_fn=pin_spec_hash):
    """Mode 2 on two loaded ``metadata.json`` documents (the control's archived record, the fork's): 0 = OK."""
    probs = []
    if ma.get("git_hash") != CONTROL_PIN:
        probs.append(f"the control's recorded pin is {ma.get('git_hash')}, not {CONTROL_PIN}")
    if mb.get("git_hash") != G3_PIN:
        probs.append(f"the G3 run's recorded pin is {mb.get('git_hash')}, not {G3_PIN}")
    a, b = _normalised(ma["cli_args"]), _normalised(mb["cli_args"])
    diff = _diff(a, b)
    expected = set(EXPECTED) | {"run_dir", "_matchup_spec", "_matchup_spec_hash"}
    if "_explicit_flags" in diff:
        x, y = diff["_explicit_flags"]
        if isinstance(x, list) and isinstance(y, list) and set(x) ^ set(y) <= set(LEVER) and set(y) >= set(x):
            expected.add("_explicit_flags")
    probs += spec_problems(a, b, hash_fn)
    sa, sb = a.get("_matchup_spec"), b.get("_matchup_spec")
    if isinstance(sa, dict) and isinstance(sb, dict):
        for path, x, y in walk(sa, sb):
            print(f"  _matchup_spec{path}: control {json.dumps(x)} -> G3 {json.dumps(y, sort_keys=True)}")
        print(f"  the pin's own spec_hash of the recorded specs: control {hash_fn(sa)} -> G3 {hash_fn(sb)}")
    return _judge(diff, len(set(a) | set(b)), probs, expected)


def _judge(diff, n_keys, extra_problems=(), expected=EXPECTED):
    for k, (x, y) in diff.items():
        print(f"  {k}: control {str(x)[:300]!r} -> G3 {str(y)[:300]!r}")
    probs = list(extra_problems)
    if set(diff) != set(expected):
        probs.append(f"the differing keys are {sorted(diff)}, not exactly {sorted(expected)}")
    probs += [f"{k} is {diff[k]!r}, not {want!r}" for k, want in LEVER.items() if k in diff and diff[k] != want]
    if probs:
        print("CONFIG-DIFF FAIL: " + "; ".join(probs))
        return 1
    print(f"CONFIG-DIFF OK: {n_keys} keys compared; the only differences are run_name"
          + (", run_dir" if "run_dir" in diff else "") + " and the lever (team_mix, team_mix_sides"
          + ("; its resolved form _matchup_spec, exactly the registered mix block on both sides, and "
             "_matchup_spec_hash, the pin's own hash of it" if "_matchup_spec" in diff else "") + ")")
    return 0


def main():
    mode, ctl, g3 = sys.argv[1], sys.argv[2], sys.argv[3]
    if mode == "argv":
        from main.train.parser import build_parser
        a = vars(build_parser().parse_args(_tokens(ctl)))
        b = vars(build_parser().parse_args(_tokens(g3)))
        return _judge(_diff(a, b), len(set(a) | set(b)))
    if mode == "metadata":
        return judge_metadata(json.load(open(ctl)), json.load(open(g3)))
    print(__doc__)
    return 2


if __name__ == "__main__":
    sys.exit(main())
