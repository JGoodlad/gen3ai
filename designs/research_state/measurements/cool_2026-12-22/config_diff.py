"""COOL: is the learning-rate schedule the ONLY difference between a COOL fork and its X76 round-1 control? A frozen
record of the registration (PREREG §4.3), two modes, CPU only, nothing created. H1 OPP-T's guard
(``../h1_opp_t_2026-12-21/config_diff.py``) with the lever changed. The expected set is written from the trainer's
RECORD (the control's 210 ``cli_args`` keys, derived keys included), and each DERIVED key that must move with the
lever is held to the exact movement the pin's code gives it.

    # (1) before a launch, at a checkout of the pin with ITS src on PYTHONPATH: both argvs through the pin's own
    #     trainer parser (the launcher-owned tokens dropped), its ``_explicit_flags`` line and its
    #     ``inherit_recorded_recipe`` for a fork of the parent, every key of the namespace compared
    cd <checkout at 9e97cad5> && PYTHONPATH=$PWD/src python <this> argv <X76 round-1 argv file> <COOL argv file>
    # (2) after a fork's first save and at its final: the run's recorded effective config against the control's
    #     archived record
    python <this> metadata <X76 r1 archive metadata.json> <models/rb_cool_s738N/metadata.json>

Exit 0 iff the keys that differ are EXACTLY the expected set and each differs exactly as registered; exit 1 otherwise,
every difference printed.

THE EXPECTED DIFFERENCES, AND WHY EACH IS ONE (read at the pin, PREREG §4.2 and §4.3):

* ``anneal_lr_start_steps`` None -> 460000000 and ``anneal_min_lr`` None -> 1e-06: the two typed schedule flags.
* ``run_name`` (both modes) and ``run_dir`` (the record): the fork's own name.
* ``_recipe_typed`` (both modes): the recipe-surface flags the child's argv typed. ``--anneal-lr-start-steps`` is a
  recipe row at the pin (``main.train.recipe_surface.FRESH_ROWS``), so the fork's set is the control's plus that one
  name. ``--anneal-min-lr`` is not a recipe row and is not in either set.
* ``_explicit_flags`` (the record): every flag whose value was not None after the parse
  (``main.train.config.resolve_config``'s first line). The control's two schedule values are None, the fork's are
  not: the fork's set is the control's plus the two names.
* ``_recipe_record_inherited`` (the record): the untyped recipe rows the child restored from its parent's record. The
  control restored ``anneal_lr_start_steps`` = None from the parent; the fork typed it, so the fork's list is the
  control's less that one entry.

``_disk_guard`` is the launch's free-disk measurement (only its ``status`` is compared). Both recorded matchup hashes
are re-derived with the pin's own code, as in H1's guard, and both pins must be the swap's pin.

A key outside this list that differs, a schedule value other than the registered one, or a derived key that moved
otherwise, is a FAIL = VOID with no further ruling. **A fork that RESTARTED fails by design** (its record then names
another ``model`` and the restart role): a restart is PREREG §5.4's, never this guard's to wave through.
``cool_guards_test.py`` beside this file pins the rule; ``guard_rehearsal.log`` is its rehearsal on X76 round 1's
real records.
"""
import ast
import json
import shlex
import subprocess
import sys
import types
from pathlib import Path

START, FLOOR = 460_000_000, 1e-6
SCHEDULE = {"anneal_lr_start_steps": (None, START), "anneal_min_lr": (None, FLOOR)}     # control -> fork
#: derived SET keys: the names the fork's set holds beyond the control's (the control's holds none beyond the fork's)
SET_GAIN = {"_recipe_typed": {"anneal_lr_start_steps"}, "_explicit_flags": {"anneal_lr_start_steps", "anneal_min_lr"}}
#: the one entry the control's ``_recipe_record_inherited`` holds beyond the fork's
INHERITED_LOSS = [["anneal_lr_start_steps", None, "parent metadata.json:cli_args"]]
EXPECTED_ARGV = {"run_name", *SCHEDULE, "_recipe_typed"}
EXPECTED_METADATA = {"run_name", "run_dir", *SCHEDULE, *SET_GAIN, "_recipe_record_inherited"}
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
    """A set of ``cli_args`` (a live ``frozenset``, or the record's stringified ``frozenset({...})``) as a sorted
    list; anything else unchanged."""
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


def pin_spec_hash(spec, pin=PIN, repo=None):
    """The hash the PIN'S OWN code gives the recorded matchup ``spec`` (H1's guard's function, unchanged)."""
    repo = repo or Path(__file__).resolve().parent
    src = subprocess.run(["git", "-C", str(repo), "show", f"{pin}:{PIN_SPEC_BLOB}"], check=True, capture_output=True,
                         text=True).stdout
    mod = types.ModuleType(f"cool_pin_matchup_spec_{pin[:8]}")
    sys.modules[mod.__name__] = mod                     # the pin's dataclasses resolve their module by name
    try:
        exec(compile(src, f"{pin[:8]}:{PIN_SPEC_BLOB}", "exec"), mod.__dict__)
        recorded = types.SimpleNamespace(to_dict=lambda: spec)
        return mod.MatchupSpec.spec_hash(recorded)
    finally:
        del sys.modules[mod.__name__]


def lever_problems(diff):
    """Each expected difference differs EXACTLY as registered (``diff``: the differing keys of the two normalised
    sides, control first). A key that does not differ at all is the key-set rule's to name."""
    probs = []
    for k, want in SCHEDULE.items():
        if k in diff and (diff[k] != want or type(diff[k][1]) is not type(want[1])):
            probs.append(f"{k} is {diff[k]!r}, not {want!r}")
    for k, gain in SET_GAIN.items():
        if k not in diff:
            continue
        a, b = diff[k]
        if not (isinstance(a, list) and isinstance(b, list)):
            probs.append(f"{k} is not a recorded set on both sides")
        elif set(b) - set(a) != gain or set(a) - set(b):
            probs.append(f"{k}: the fork's set holds {sorted(set(b) - set(a))} beyond the control's and lacks "
                         f"{sorted(set(a) - set(b))} of it; registered: exactly {sorted(gain)} more, none fewer")
    if "_recipe_record_inherited" in diff:
        a, b = diff["_recipe_record_inherited"]
        if not (isinstance(a, list) and isinstance(b, list)):
            probs.append("_recipe_record_inherited is not a recorded list on both sides")
        elif [e for e in a if e not in b] != INHERITED_LOSS or [e for e in b if e not in a]:
            probs.append(f"_recipe_record_inherited: the control restored {[e for e in a if e not in b]} beyond the "
                         f"fork and the fork {[e for e in b if e not in a]} beyond the control; registered: the "
                         f"control alone restored {INHERITED_LOSS}")
    return probs


def hash_problems(a, b, hash_fn=pin_spec_hash):
    """Each side's recorded ``_matchup_spec_hash`` is the pin's own hash of that side's recorded ``_matchup_spec``."""
    probs = []
    for who, cli in (("the control", a), ("the fork", b)):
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
        probs.append(f"the COOL run's recorded pin is {mb.get('git_hash')}, not {PIN}")
    a, b = _normalised(ma["cli_args"]), _normalised(mb["cli_args"])
    probs += hash_problems(a, b, hash_fn)
    return _judge(_diff(a, b), len(set(a) | set(b)), probs, EXPECTED_METADATA)


def _judge(diff, n_keys, extra_problems=(), expected=frozenset(EXPECTED_ARGV)):
    for k, (x, y) in diff.items():
        if isinstance(x, list) and isinstance(y, list):
            print(f"  {k}: the fork holds {[e for e in y if e not in x]} beyond the control, the control "
                  f"{[e for e in x if e not in y]} beyond the fork")
        else:
            print(f"  {k}: control {str(x)[:300]!r} -> COOL {str(y)[:300]!r}")
    probs = list(extra_problems)
    if set(diff) != set(expected):
        probs.append(f"the differing keys are {sorted(diff)}, not exactly {sorted(expected)}")
    probs += lever_problems(diff)
    if probs:
        print("CONFIG-DIFF FAIL: " + "; ".join(probs))
        return 1
    print(f"CONFIG-DIFF OK: {n_keys} keys compared; the only differences are run_name"
          + (", run_dir" if "run_dir" in diff else "")
          + f", the schedule (anneal_lr_start_steps None -> {START}, anneal_min_lr None -> {FLOOR}) and the derived "
            f"keys that name it ({', '.join(sorted(k for k in diff if k.startswith('_')))}), each exactly as registered"
          + ("; both recorded matchup hashes are the pin's own" if expected == EXPECTED_METADATA else ""))
    return 0


#: the pin's line that stamps ``_explicit_flags`` (``main.train.config.resolve_config``'s first statement); mode 1
#: checks it is in the pin's file and evaluates the same expression on the parsed namespace
EXPLICIT_LINE = "args._explicit_flags = frozenset(d for d, v in vars(args).items() if v is not None)"


def _parsed_at_pin(tokens):
    """Mode 1's namespace, by the pin's own code (run with the pin's ``src`` on ``PYTHONPATH``): the pin's parser
    (which records ``_recipe_typed``), the pin's ``_explicit_flags`` expression, and the pin's
    ``inherit_recorded_recipe`` for a fork of the argv's ``--model`` (which records ``_recipe_record_inherited``; the
    ``model_config.json`` route is left out: it needs a loaded version and is the same on both sides)."""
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
    mode, ctl, cool = sys.argv[1], sys.argv[2], sys.argv[3]
    if mode == "argv":
        a, b = _parsed_at_pin(_tokens(ctl)), _parsed_at_pin(_tokens(cool))
        return _judge(_diff(a, b), len(set(a) | set(b)), expected=EXPECTED_ARGV | set(SET_GAIN)
                      | {"_recipe_record_inherited"})
    return judge_metadata(json.load(open(ctl)), json.load(open(cool)))


if __name__ == "__main__":
    sys.exit(main())
