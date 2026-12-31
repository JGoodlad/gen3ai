"""SAMPLE-TUNE: is the team mix the ONLY difference between a fork and its COOL control? A frozen record of the
registration (PREREG.md §4), two modes, CPU only, nothing created. G3 SIXES' guard (its Amendment T2 rule) with the mix on
the TRAINEE side alone, and COOL's way of asking the pin's own code.

    # (1) before a launch, at a checkout of the training pin with ITS src on PYTHONPATH: both argvs through the pin's
    #     trainer parser, its ``_explicit_flags`` line and its ``inherit_recorded_recipe`` for a fork of the parent
    cd <checkout at the pin> && PYTHONPATH=$PWD/src python <this> argv <COOL argv file> <our argv file>
    # (2) after a fork's first save and at its final: the recorded config against the control's archived record
    python <this> metadata <COOL archive metadata.json> <models/rb_samp_s738N/metadata.json>

Exit 0 iff the keys that differ are EXACTLY the expected set and each differs exactly as registered; else exit 1 with
every difference printed. Expected: ``run_name`` (and ``run_dir``); ``team_mix`` and ``team_mix_sides``; the derived
``_explicit_flags`` (the control's set plus those two names); and in the record ``_matchup_spec``, which gains exactly
:data:`MIX_BLOCK` under ``/trainee_teams/mix`` and nothing on the opponent's side, with ``_matchup_spec_hash`` the pin's
own hash of it. ``_disk_guard`` is compared by its status. The two pins are the registered pair. A fork that RESTARTED
fails by design (another ``model``, the restart role): a restart is PREREG.md §5.4's, never this guard's to wave through.
"""
import ast
import json
import shlex
import subprocess
import sys
import types
from pathlib import Path

CONTROL_PIN = "9e97cad5709da21a1f9d4d8846096c87eb17b1d0"      # COOL's, X76's and X74's
TUNE_PIN = "aa8e613f4585573448a9f58b4539531e8825312f"         # the same + the corpus commit
LEVER = {"team_mix": (None, "smogon32_v1@ALL:0.4"), "team_mix_sides": (None, "trainee")}
MIX_BLOCK = {"schema": "gen3_team_mix_v1", "corpus": "smogon32_v1", "tier": "ALL", "share": 0.4, "n": 32,
             "tier_sha256": "2ab929331228e8e2d14b2996ec58209e53dff9add21108e7bb413ad3879d1b46",
             "data_sha256": "1b65252dbd01288739318bd5fa4d22034735984dc9d3ce23888f44cc13ac992d",
             "manifest_sha256": "59c08dde69b4bb603ed89bde08252c6990e8f845a402447c4b493a9b1fb655db"}
MIX_PATH = "/trainee_teams/mix"
EXPECTED_ARGV = {"run_name", *LEVER, "_explicit_flags"}
EXPECTED_METADATA = EXPECTED_ARGV | {"run_dir", "_matchup_spec", "_matchup_spec_hash"}
LAUNCHER_ONLY = ("--restart-interval-hours", "--pin-commit")
EXPLICIT_LINE = "args._explicit_flags = frozenset(d for d, v in vars(args).items() if v is not None)"
PIN_SPEC_BLOB = "src/agents/training/matchup_spec.py"
ABSENT = "<absent>"


def _tokens(path):
    toks = shlex.split(open(path).read())
    for flag in LAUNCHER_ONLY:
        if flag in toks:
            i = toks.index(flag)
            del toks[i:i + 2]
    return toks


def _as_set(x):
    if isinstance(x, (set, frozenset)):
        return sorted(x)
    if isinstance(x, str) and x.startswith("frozenset("):
        inner = x[len("frozenset("):-1]
        return sorted(ast.literal_eval(inner)) if inner else []
    return x


def _normalised(cli):
    out = {k: _as_set(v) for k, v in cli.items()}
    if isinstance(out.get("_disk_guard"), dict):
        out["_disk_guard"] = {"status": out["_disk_guard"].get("status")}
    if isinstance(out.get("_recipe_record_inherited"), (list, tuple)):
        out["_recipe_record_inherited"] = [list(e) for e in out["_recipe_record_inherited"]]
    return out


def _diff(a, b):
    return {k: (a.get(k, ABSENT), b.get(k, ABSENT)) for k in sorted(set(a) | set(b))
            if a.get(k, ABSENT) != b.get(k, ABSENT)}


def walk(x, y, path=""):
    """Every path at which two JSON values differ."""
    if isinstance(x, dict) and isinstance(y, dict):
        return [d for k in sorted(set(x) | set(y))
                for d in ([(f"{path}/{k}", x.get(k, ABSENT), y.get(k, ABSENT))] if k not in x or k not in y
                          else walk(x[k], y[k], f"{path}/{k}"))]
    return [] if x == y else [(path, x, y)]


def pin_spec_hash(spec, pin=TUNE_PIN, repo=None):
    """``MatchupSpec.spec_hash`` of the pin's own blob on the recorded matchup (G3's guard's function)."""
    repo = repo or Path(__file__).resolve().parent
    src = subprocess.run(["git", "-C", str(repo), "show", f"{pin}:{PIN_SPEC_BLOB}"], check=True, capture_output=True,
                         text=True).stdout
    mod = types.ModuleType(f"tune_pin_matchup_spec_{pin[:8]}")
    sys.modules[mod.__name__] = mod
    try:
        exec(compile(src, f"{pin[:8]}:{PIN_SPEC_BLOB}", "exec"), mod.__dict__)
        return mod.MatchupSpec.spec_hash(types.SimpleNamespace(to_dict=lambda: spec))
    finally:
        del sys.modules[mod.__name__]


def spec_problems(a, b, hash_fn=pin_spec_hash):
    sa, sb = a.get("_matchup_spec"), b.get("_matchup_spec")
    if not (isinstance(sa, dict) and isinstance(sb, dict)):
        return ["_matchup_spec is not a recorded object on both sides"]
    probs = []
    d = walk(sa, sb)
    if [p for p, _, _ in d] != [MIX_PATH]:
        probs.append(f"_matchup_spec differs at {[p for p, _, _ in d]}, not exactly at {MIX_PATH}")
    if (sa.get("trainee_teams") or {}).get("mix") is not None:
        probs.append("the control's record holds a mix")
    if (sb.get("trainee_teams") or {}).get("mix") != MIX_BLOCK:
        probs.append(f"the trainee's mix is {(sb.get('trainee_teams') or {}).get('mix')!r}, not the registered {MIX_BLOCK!r}")
    ha, hb = a.get("_matchup_spec_hash"), b.get("_matchup_spec_hash")
    for who, spec, rec in (("control", sa, ha), ("fork", sb, hb)):
        if hash_fn(spec) != rec:
            probs.append(f"the {who}'s _matchup_spec_hash is {rec!r}, but the pin's code hashes its spec to {hash_fn(spec)!r}")
    if ha == hb:
        probs.append("the two matchup hashes are equal")
    return probs


def judge(diff, n_keys, expected, extra=()):
    for k, (x, y) in diff.items():
        if isinstance(x, list) and isinstance(y, list):
            print(f"  {k}: the fork holds {[e for e in y if e not in x]} beyond the control, the control "
                  f"{[e for e in x if e not in y]} beyond the fork")
        else:
            print(f"  {k}: control {str(x)[:200]!r} -> fork {str(y)[:400]!r}")
    probs = list(extra)
    if set(diff) != set(expected):
        probs.append(f"the differing keys are {sorted(diff)}, not exactly {sorted(expected)}")
    probs += [f"{k} is {diff[k]!r}, not {want!r}" for k, want in LEVER.items() if k in diff and diff[k] != want]
    if "_explicit_flags" in diff:
        x, y = diff["_explicit_flags"]
        if not (isinstance(x, list) and isinstance(y, list) and set(y) - set(x) == set(LEVER) and not set(x) - set(y)):
            probs.append("_explicit_flags moved otherwise than by the lever's two names")
    if probs:
        print("CONFIG-DIFF FAIL: " + "; ".join(probs))
        return 1
    print(f"CONFIG-DIFF OK: {n_keys} keys compared; the only differences are {', '.join(sorted(diff))}, each exactly as "
          "registered: the run's name and the team mix on the trainee's side")
    return 0


def judge_metadata(ma, mb, hash_fn=pin_spec_hash):
    probs = [f"the {who}'s recorded pin is {m.get('git_hash')}, not {pin}" for who, m, pin in
             (("control", ma, CONTROL_PIN), ("fork", mb, TUNE_PIN)) if m.get("git_hash") != pin]
    a, b = _normalised(ma["cli_args"]), _normalised(mb["cli_args"])
    return judge(_diff(a, b), len(set(a) | set(b)), EXPECTED_METADATA, probs + spec_problems(a, b, hash_fn))


def _parsed_at_pin(tokens):
    import main.train.config as C
    from main.train.parser import build_parser
    from main.train.recipe_surface import inherit_recorded_recipe
    if EXPLICIT_LINE not in open(C.__file__, encoding="utf-8").read():
        raise SystemExit(f"{C.__file__} does not hold the line this mode restates: {EXPLICIT_LINE}")
    ns = build_parser().parse_args(tokens)
    ns._explicit_flags = frozenset(d for d, v in vars(ns).items() if v is not None)
    inherit_recorded_recipe(ns, None, None, model=ns.model, partial=True)
    return _normalised(vars(ns))


def main():
    if len(sys.argv) != 4 or sys.argv[1] not in ("argv", "metadata"):
        print(__doc__)
        return 2
    mode, ctl, fork = sys.argv[1:]
    if mode == "argv":
        a, b = _parsed_at_pin(_tokens(ctl)), _parsed_at_pin(_tokens(fork))
        return judge(_diff(a, b), len(set(a) | set(b)), EXPECTED_ARGV)
    return judge_metadata(json.load(open(ctl)), json.load(open(fork)))


if __name__ == "__main__":
    sys.exit(main())
