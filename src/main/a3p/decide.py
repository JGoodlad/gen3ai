"""X35-A3′'s VERDICT (the A3 PREREG's §15.6): the read's last verb, from the two drivers' files to ONE class.

    python -m main.a3p.decide <eprime.json> [<gf.json>] --out <verdict.json>
                              [--void "<which unit, why>"]... [--lr-moved SEED]... [--lr-not-moved SEED]...

``eprime.json`` is :mod:`main.a3p.eprime`'s read, ``gf.json`` :mod:`main.a3p.gf`'s. The class is the RULE's:
this module builds the rule's input (``units``, ``gf_h_pp``, ``void``, ``lr_moved``) and runs ``decide`` from
``a3prime/a3p_rule.py`` (:func:`main.a3p.units.rule`); it classifies nothing itself. What it adds is the plumbing a
frozen rule file cannot own:

* **Two files that are not one read are REFUSED** (exit 2, nothing written; :func:`input_problems`): a G-F read
  whose rows are not the three A3′ finals the E′ read played, or whose first three columns are not its C0 targets
  (a fork re-run between the two reads), compared by sha256.
* **§15.9's ``LR-MOVED`` label is never dropped silently.** The seeds the E′ read lists under ``lr_moved`` carry
  the label; ``--lr-moved`` adds one and ``--lr-not-moved`` overrules one; a fork the E′ read lists under
  ``lr_unknown`` (its record states no ``lr_median``) must be ruled with one of the two flags, else exit 2.
* **``--void``** declares an unrepaired VOID (§15.9; the launch-log rows are the window chain's, which no reader
  re-reads): the rule answers ``INCONCLUSIVE``.
* **The verdict is written ONCE**: ``--out`` that exists is exit 5 and nothing is read. Without ``--out`` the
  verdict is only printed.

A missing ``gf.json``, a rehearsal's (its ``h_pp`` is empty) or an inconclusive one is handed on as it is: the rule
answers a missing G-F with ``INCONCLUSIVE``. Exit codes: 0 a class, 6 ``INCONCLUSIVE``, 5 ``--out`` exists, 2 usage
or refused inputs.
"""
from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path
from typing import Any, Dict, List, Mapping, Optional, Sequence

from main.a3p import units as U

SCHEMA = "a3p_verdict_v1"
EXIT_OK, EXIT_USAGE, EXIT_EXISTS, EXIT_INCONCLUSIVE = 0, 2, 5, 6


def input_problems(e_doc: Mapping[str, Any], g_doc: Mapping[str, Any], ruled: Sequence[str]) -> List[str]:
    """Why the two drivers' files cannot be judged TOGETHER (``[]`` = they can; module docstring). ``ruled`` is the
    fork seeds the caller ruled with ``--lr-moved`` / ``--lr-not-moved``."""
    seeds, sides = U.rule()["SEEDS"], U.rule()["SIDES"]
    probs: List[str] = []
    listed = [str(s) for key in ("lr_moved", "lr_unknown") for s in e_doc.get(key) or ()]
    if any(s not in seeds for s in listed):
        probs.append(f"the E′ read lists lr_moved / lr_unknown seeds {listed}, not all of {list(seeds)}")
    owed = [str(s) for s in e_doc.get("lr_unknown") or () if str(s) not in ruled]
    if owed:
        probs.append(f"the E′ read found no lr_median on record for a3p s{', s'.join(owed)}: rule each with "
                     f"--lr-moved SEED or --lr-not-moved SEED (§15.9: the label travels with the class)")
    plan = e_doc.get("plan")
    plan_units = plan.get("units") if isinstance(plan, Mapping) else None
    rows, cols = g_doc.get("row_sha256"), g_doc.get("col_sha256")
    if isinstance(plan_units, Mapping) and isinstance(rows, list) and isinstance(cols, list):
        want = {side: [(plan_units.get(f"{side}s{s}") or {}).get("target_sha256") for s in seeds] for side in sides}
        if rows != want[sides[0]]:
            probs.append("G-F's rows are not the three A3′ finals the E′ read played (sha256): read G-F on these "
                         "forks")
        if cols[:len(seeds)] != want[sides[1]]:
            probs.append("G-F's first three columns are not the E′ read's C0 targets (sha256)")
    return probs


def verdict(e_doc: Mapping[str, Any], g_doc: Mapping[str, Any], *, void: Sequence[str] = (),
            lr_moved: Sequence[str] = (), lr_not_moved: Sequence[str] = ()) -> Dict[str, Any]:
    """The rule's verdict of the two files, with the label list merged. Call :func:`input_problems` first."""
    moved = sorted((set(lr_moved) | {str(s) for s in e_doc.get("lr_moved") or ()}) - set(lr_not_moved))
    out: Dict[str, Any] = U.rule()["decide"]({"units": e_doc.get("units"), "gf_h_pp": g_doc.get("h_pp"),
                                              "void": list(void), "lr_moved": moved})
    out.update(schema=SCHEMA, prereg=U.PREREG, rule=U.RULE_FILE,
               gf_inconclusive=list(g_doc.get("inconclusive") or []))
    return out


def main(argv: Optional[Sequence[str]] = None) -> int:
    ap = argparse.ArgumentParser(prog="python -m main.a3p.decide", description=(__doc__ or "").split("\n\n")[0])
    ap.add_argument("eprime", type=Path, help="main.a3p.eprime's read (eprime.json)")
    ap.add_argument("gf", type=Path, nargs="?", default=None, help="main.a3p.gf's read (gf.json); without it the "
                                                                   "rule answers INCONCLUSIVE (G-F missing)")
    ap.add_argument("--out", type=Path, default=None, help="the verdict file, written ONCE")
    ap.add_argument("--void", action="append", default=[], help="an unrepaired VOID (§15.9): which unit, why")
    seeds = U.rule()["SEEDS"]
    ap.add_argument("--lr-moved", action="append", default=[], choices=seeds, help="a fork labelled LR-MOVED")
    ap.add_argument("--lr-not-moved", action="append", default=[], choices=seeds,
                    help="a fork ruled NOT LR-MOVED (overrules the E′ read's list; rules an unknown rate)")
    try:
        a = ap.parse_args(argv)
    except SystemExit as exc:
        return EXIT_USAGE if exc.code else EXIT_OK
    if set(a.lr_moved) & set(a.lr_not_moved):
        print(f"REFUSED: {sorted(set(a.lr_moved) & set(a.lr_not_moved))} ruled both ways", file=sys.stderr)
        return EXIT_USAGE
    if a.out is not None and a.out.exists():
        print(f"{a.out} exists: the verdict is written ONCE", file=sys.stderr)
        return EXIT_EXISTS
    try:
        e_doc = json.loads(a.eprime.read_text())
        g_doc = json.loads(a.gf.read_text()) if a.gf is not None else {}
    except (OSError, ValueError) as exc:
        print(f"REFUSED: an input is unreadable ({exc})", file=sys.stderr)
        return EXIT_USAGE
    if not isinstance(e_doc, dict) or not isinstance(g_doc, dict):
        print("REFUSED: an input is not a JSON object", file=sys.stderr)
        return EXIT_USAGE
    why = input_problems(e_doc, g_doc, a.lr_moved + a.lr_not_moved)
    if why:
        print("REFUSED, nothing written: " + "; ".join(why), file=sys.stderr)
        return EXIT_USAGE
    doc = verdict(e_doc, g_doc, void=a.void, lr_moved=a.lr_moved, lr_not_moved=a.lr_not_moved)
    doc["inputs"] = {"eprime": str(a.eprime), "gf": str(a.gf) if a.gf is not None else None}
    text = json.dumps(doc, indent=1)
    if a.out is not None:
        with open(a.out, "x", encoding="utf-8") as f:
            f.write(text + "\n")
    print(text)
    return EXIT_INCONCLUSIVE if doc["outcome"] == U.rule()["INCONCLUSIVE"] else EXIT_OK


if __name__ == "__main__":
    sys.exit(main())
