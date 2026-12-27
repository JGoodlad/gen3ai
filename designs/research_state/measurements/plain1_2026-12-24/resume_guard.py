"""PLAIN-1's per-run guard for a RESUMED plain run (PREREG §14, Amendment 4 of 2026-12-27): ONE helper, used by the driver's
END guard (`check-run`, in place of `python -m main.b1.fresh check-run`) and by plain1_look.py's `plan` (`plain1_guard`).

    python resume_guard.py check-run --run <name> --pin-tree <PIN_DIR> --step N   # the kit's JSON; exit 3 = a problem

Run from MAIN at the commit that holds this registration, PYTHONPATH=<main>/src.

WHY. The kit's guard (main.b1.fresh.check_cell_run) compares metadata.json's cli_args with values expected from the FRESH argv.
metadata.json is rewritten at every save, and after phase 2's `--model` resume cli_args holds the resume launch's own flags:
two flags of the fresh argv are not typed on a resume and read allow_nonproduction_arch False and damage_matrices None. The
kit already lists allow_nonproduction_arch among main.b1.look.RESUME_REWRITES; damage_matrices is the launcher's shorthand
for damage_matrices_incoming / _outgoing, which stay in the expected values. s5301's END guard at 100M held on exactly these
two keys (2026-12-27 14:45:36), after the same guard passed at 50M.

THE RULE.
  1. It applies only to a plain (fresh-side) run whose LAST process is a resume (main.b1.look.process_kind(cli) == "resume").
     A fresh or restart process, and every banked run, keeps the kit's guard unchanged.
  2. For such a run exactly two keys of cli_args are not compared: allow_nonproduction_arch and damage_matrices (EXEMPT).
     No other key, and no pattern.
  3. In their place: model_config.json has damage_matrices_incoming False and damage_matrices_outgoing False, and the recorded
     original_command carries both flags as registered (--allow-nonproduction-arch; --damage-matrices off). A missing file
     or key is a problem, never a pass.
  4. Everything else is the kit's: pin, lineage, original_command against the registered argv, ent_coef, K9(b), every other
     expected key; the cross-run guards, the weights guard and the config stamp are untouched.
src/main/b1 is not edited (frozen until PLAIN-1 ends): the look passes this guard through F.plan / F.check_sides's `guard=`
parameter, which the kit marks TESTS ONLY (Amendment 4 says why).
"""
import argparse
import json
import shlex
import sys
from collections.abc import Mapping
from pathlib import Path
from typing import Any

HERE = Path(__file__).resolve().parent

from main.b1 import fresh as F
from main.b1 import fresh_rule as FR
from main.b1 import look as K

ARM = HERE / "fresh_arm_plain1.json"
EXEMPT = ("allow_nonproduction_arch", "damage_matrices")
#: what stands in for each exempt key: the effective record (model_config.json) and the flag's registered spelling
MODEL_CONFIG_FALSE = ("damage_matrices_incoming", "damage_matrices_outgoing")
REGISTERED_FLAGS = (("--allow-nonproduction-arch",), ("--damage-matrices", "off"))


def _has(argv: list[str], flag: tuple[str, ...]) -> bool:
    n = len(flag)
    return any(tuple(argv[i:i + n]) == flag for i in range(len(argv) - n + 1))


def resume_problems(run_dir: Path) -> list[str]:
    """Rule 3: what must hold in place of the two exempt cli_args keys."""
    probs: list[str] = []
    try:
        mc = json.loads((run_dir / "model_config.json").read_text())
    except (OSError, ValueError) as e:
        return [f"model_config.json cannot be read ({type(e).__name__}): the resumed run's damage matrices are unshown"]
    for k in MODEL_CONFIG_FALSE:
        if k not in mc:
            probs.append(f"model_config.json has no {k}")
        elif mc[k] is not False:
            probs.append(f"model_config.json {k} is {mc[k]!r}, not False")
    try:
        md = json.loads((run_dir / "metadata.json").read_text())
        argv = shlex.split(str(md.get("original_command") or ""))
    except (OSError, ValueError) as e:
        return probs + [f"original_command cannot be read ({type(e).__name__})"]
    for flag in REGISTERED_FLAGS:
        if not _has(argv, flag):
            probs.append(f"original_command does not carry {' '.join(flag)}")
    return probs


def last_process(run_dir: Path) -> str | None:
    try:
        return K.process_kind(json.loads((run_dir / "metadata.json").read_text()).get("cli_args") or {})
    except (OSError, ValueError):
        return None                                   # the kit's guard reports an unreadable metadata.json itself


def plain1_guard(spec: Any, lc: Mapping[str, Any], k9b: Any | None = None) -> F.RunGuard:
    """The kit's default guard, except rules 1 to 3 for a resumed plain run."""
    kit = F.default_guard(spec, lc, k9b)

    def guard(side: str, run_dir: Path, run: Any, step: int) -> tuple[list[str], dict[str, Any]]:
        if side != FR.FRESH or last_process(run_dir) != "resume":
            return kit(side, run_dir, run, step)
        want = dict(lc["expected"][run.run])
        missing = [k for k in EXEMPT if k not in want]
        if missing:
            return [f"the registered expected values have no {missing}: the exemption has nothing to stand for"], {}
        for k in EXEMPT:
            del want[k]
        exp = dict(lc["expected"], **{run.run: want})
        probs, facts = F.default_guard(spec, dict(lc, expected=exp), k9b)(side, run_dir, run, step)
        return probs + resume_problems(run_dir), dict(facts, resume_exempt=list(EXEMPT))

    return guard


def check_run(run: str, pin_tree: str, step: int) -> int:
    """`python -m main.b1.fresh check-run`, with plain1_guard: the same JSON on stdout, exit 3 on a problem."""
    spec = F.load_arm(ARM)
    resolver = F.pin_tree_resolver(pin_tree, spec.pin)
    side, r = F.find_run(spec, run)
    lc = F.lever_check(spec, resolver)
    if not lc["ok"]:
        print("REFUSED: lever check: " + "; ".join(lc["problems"]), file=sys.stderr)
        return 3
    probs, facts = plain1_guard(spec, lc)(side, F._models() / r.run, r, step)
    facts.pop("_cli", None)
    facts.pop("_true", None)
    print(json.dumps({"run": r.run, "side": side, "ok": not probs, "problems": probs, **facts}, indent=1, default=str))
    return 0 if not probs else 3


def main(argv: list[str] | None = None) -> int:
    ap = argparse.ArgumentParser(description=(__doc__ or "").split("\n")[0])
    sub = ap.add_subparsers(dest="cmd", required=True)
    c = sub.add_parser("check-run", help="ONE plain run at a step (exit 3 = a problem)")
    c.add_argument("--run", required=True)
    c.add_argument("--pin-tree", required=True)
    c.add_argument("--step", type=int, required=True)
    a = ap.parse_args(argv)
    try:
        return check_run(a.run, a.pin_tree, a.step)
    except (F.FreshError, K.LookError, OSError, KeyError, ValueError) as e:   # the kit's own exit 2
        print(f"REFUSED: {type(e).__name__}: {e}", file=sys.stderr)
        return 2


if __name__ == "__main__":
    sys.exit(main())
