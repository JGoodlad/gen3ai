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
"""
import ast
import json
import shlex
import sys

EXPECTED = {"run_name", "team_mix", "team_mix_sides"}
LEVER = {"team_mix": (None, "x62_recomb_v1@ALL:0.5"), "team_mix_sides": (None, "both")}
CONTROL_PIN = "9e97cad5709da21a1f9d4d8846096c87eb17b1d0"
G3_PIN = "3b5f47b7976f497ecd55688acf415cae66570c78"
LAUNCHER_ONLY = ("--restart-interval-hours", "--pin-commit")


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
    print(f"CONFIG-DIFF OK: {n_keys} keys compared; the only differences are run_name and the lever "
          f"(team_mix, team_mix_sides)")
    return 0


def main():
    mode, ctl, g3 = sys.argv[1], sys.argv[2], sys.argv[3]
    if mode == "argv":
        from main.train.parser import build_parser
        a = vars(build_parser().parse_args(_tokens(ctl)))
        b = vars(build_parser().parse_args(_tokens(g3)))
        return _judge(_diff(a, b), len(set(a) | set(b)))
    if mode == "metadata":
        ma, mb = json.load(open(ctl)), json.load(open(g3))
        probs = []
        if ma.get("git_hash") != CONTROL_PIN:
            probs.append(f"the control's recorded pin is {ma.get('git_hash')}, not {CONTROL_PIN}")
        if mb.get("git_hash") != G3_PIN:
            probs.append(f"the G3 run's recorded pin is {mb.get('git_hash')}, not {G3_PIN}")
        a, b = _normalised(ma["cli_args"]), _normalised(mb["cli_args"])
        diff = _diff(a, b)
        expected = set(EXPECTED) | {"run_dir"}
        if "_explicit_flags" in diff:
            x, y = diff["_explicit_flags"]
            if isinstance(x, list) and isinstance(y, list) and set(x) ^ set(y) <= set(LEVER) and set(y) >= set(x):
                expected.add("_explicit_flags")
        return _judge(diff, len(set(a) | set(b)), probs, expected)
    print(__doc__)
    return 2


if __name__ == "__main__":
    sys.exit(main())
