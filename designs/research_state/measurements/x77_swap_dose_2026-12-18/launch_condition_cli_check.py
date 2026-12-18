"""The launch condition's COMMAND LINE, run end to end (PREREG §0): synthetic X76 read records and probe verdict
files are written to a temp dir and handed to `python x77_rule.py launch-condition <record.json> <probe verdict.json |
NOT-READ> [<sha256>]` as the orchestrator and the window chain will hand it the real ones; the exit code and the
printed `launch` must be the registered ones (0 LAUNCH-ALLOWED, 4 NOT-LAUNCHED-RETIRE, 5 WAIT, 3 REFUSED). The
records carry X76's REAL committed slot sha256 and spec sha256 and INVENTED contrasts and probe classes: no game of
X76 is read, and neither its record nor its probe verdict existed when this ran.

    PYTHONPATH=<a checkout>/src python launch_condition_cli_check.py > launch_condition_cli.log     # exit 0 iff all match
"""
import hashlib
import importlib.util
import json
import subprocess
import sys
import tempfile
from pathlib import Path

HERE = Path(__file__).resolve().parent
spec = importlib.util.spec_from_file_location("x77_rule", HERE / "x77_rule.py")
R = importlib.util.module_from_spec(spec)
spec.loader.exec_module(R)
X76 = R._frozen(R.X76_RULE, "x76_rule_frozen")
BANKED = json.loads(R.X76_SLOTS.read_text())["slots"]


def record(cls, psi, lo, hi, **over):
    doc = {"read": X76.READ_NAME, "rule": X76.READ_RULE, "spec_sha256": X76.spec_sha256(), "void": None,
           "completeness": {"class": R.COMPLETE}, "cells_inconclusive": [],
           "models": {lab: {"sha256": BANKED[lab], "step": X76.target(X76.slot_round(lab, 8)) + 61_234}
                      for lab in X76.SLOT_LABELS},
           "decision": {"decision": {"class": "CLASSIFIED"}, "contrasts": {
               "late_U": {"class": cls, "psi_pp": psi, "lo_pp": lo, "hi_pp": hi, "arms": dict(X76.LATE)},
               "step_U": {"class": "SPANS-ZERO", "psi_pp": 0.1, "lo_pp": -2.0, "hi_pp": 2.2, "arms": dict(X76.STEP)}}}}
    doc.update(over)
    return doc


def probe(cls):
    """X76's probe verdict in the shape `main.x72.probe` writes it, with an INVENTED class."""
    ident = R.X76_PROBE
    return {"schema": ident["schema"], "prereg": ident["prereg"], "round": 8, "cls": {ident["tag"]: cls},
            "plan": {"tag": ident["tag"], "rehearsal": False, "round": 8, "target_sha256": BANKED[ident["slot"]]}}


PAYS = record("POSITIVE", 6.0, 2.0, 10.0)
EARLY = record("POSITIVE", 6.0, 2.0, 10.0)
del EARLY["completeness"]
#: (what, the record or None for no file, the probe: a document, the literal NOT-READ or a typed string, the
#: record's sha256 as passed: True the file's own, False another one, None NOT PASSED (a usage error: the script
#: prints its help and exits 2), the exit code, the printed launch)
CASES = [
    ("late_U POSITIVE [+0.5, +2.5] pp per 80M, probe verdict NOT-MORE-BY-BAR", PAYS, probe("NOT-MORE-BY-BAR"), True, 0, R.LAUNCH_ALLOWED),
    ("the same, with another sha256 named", PAYS, probe("NOT-MORE-BY-BAR"), False, 3, R.REFUSED),
    ("the same, with NO sha256 named (a usage error, never a launch)", PAYS, probe("NOT-MORE-BY-BAR"), None, 2, None),
    ("late_U POSITIVE, probe verdict MORE-EXPLOITABLE", PAYS, probe("MORE-EXPLOITABLE"), True, 0, R.LAUNCH_ALLOWED),
    ("late_U POSITIVE, the probe NOT-READ", PAYS, R.NOT_READ, True, 0, R.LAUNCH_ALLOWED),
    ("late_U POSITIVE, a probe class typed by hand", PAYS, "NOT-MORE-BY-BAR", True, 3, R.REFUSED),
    ("late_U POSITIVE [+0.1, +1.0] pp per 80M (under the bar)", record("POSITIVE", 2.0, 0.4, 4.0), probe("NOT-MORE-BY-BAR"), True, 0, R.LAUNCH_ALLOWED),
    ("late_U SPANS-ZERO, upper end +1.0 pp per 80M", record("SPANS-ZERO", 1.0, -2.0, 4.0), probe("NOT-MORE-BY-BAR"), True, 4, R.NOT_LAUNCHED),
    ("late_U SPANS-ZERO, upper end +1.5 pp per 80M", record("SPANS-ZERO", 2.0, -2.0, 6.0), probe("NOT-MORE-BY-BAR"), True, 4, R.NOT_LAUNCHED),
    ("late_U NEGATIVE", record("NEGATIVE", -6.0, -10.0, -2.0), probe("NOT-MORE-BY-BAR"), True, 4, R.NOT_LAUNCHED),
    ("the read INCONCLUSIVE", record("SPANS-ZERO", 0.0, -1.0, 1.0, decision={"decision": {"class": "INCONCLUSIVE", "reasons": ["x"]}, "contrasts": {}}), R.NOT_READ, True, 5, R.WAIT),
    ("a record of another read", record("POSITIVE", 6.0, 2.0, 10.0, read="x74_kakuna_2026-12-04"), R.NOT_READ, True, 3, R.REFUSED),
    ("a record with no completeness block", EARLY, R.NOT_READ, True, 3, R.REFUSED),
    ("a record with an inconclusive cell", record("POSITIVE", 6.0, 2.0, 10.0, cells_inconclusive=["end_s7381/p72"]), R.NOT_READ, True, 3, R.REFUSED),
    ("a record file that holds a JSON list", [PAYS], R.NOT_READ, True, 3, R.REFUSED),
    ("no such record file", None, R.NOT_READ, True, 3, R.REFUSED),
]


def main():
    bad = 0
    with tempfile.TemporaryDirectory() as tmp:
        for i, (name, doc, pr, name_sha, want_rc, want) in enumerate(CASES):
            path = Path(tmp) / f"record_{i}.json"
            if doc is not None:
                path.write_text(json.dumps(doc))
            if isinstance(pr, dict):
                probe_path = Path(tmp) / f"x76_probe_verdict_{i}.json"
                probe_path.write_text(json.dumps(pr))
                pr = str(probe_path)
            argv = [sys.executable, str(HERE / "x77_rule.py"), "launch-condition", str(path), pr]
            if name_sha is not None:
                argv.append(hashlib.sha256(path.read_bytes()).hexdigest() if name_sha and doc is not None else "0" * 64)
            run = subprocess.run(argv, capture_output=True, text=True)
            try:
                out = json.loads(run.stdout)
            except ValueError:                       # the usage text, not a verdict
                out = {"launch": None}
            ok = run.returncode == want_rc and out["launch"] == want
            bad += not ok
            print(f"{'OK ' if ok else 'BAD'} exit {run.returncode} (want {want_rc})  {str(out['launch']):<20} "
                  f"X76 label {str(out.get('x76_label')):<16} probe {str(out.get('x76_probe_class')):<17} bar ruled out "
                  f"{str(out.get('x76_interval_excludes_the_bar')):<5} standing candidate: {out.get('standing_candidate')}  <- {name}")
    print(f"\n{len(CASES) - bad} of {len(CASES)} command-line cases as registered")
    return 1 if bad else 0


if __name__ == "__main__":
    sys.exit(main())
