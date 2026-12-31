"""GROW-1 stage A, POST HOC and not registered: COOL's interval on gate A's committed leg reports. A record, never a tool.

    PYTHONPATH=<checkout>/src python post_hoc.py > post_hoc.json

It first re-decides gate A with the frozen rule from the copies under ``record/`` and stops unless the bytes are the driver's own
``decision.json``. Then it hands the six files' means and game-noise variances to ``cool_rule.gate_stat`` (teacher as the control, student
as the lever). The registered gate has no interval; nothing here moves its class."""
import importlib.util
import json
import sys
from pathlib import Path

HERE = Path(__file__).resolve().parent
REC = HERE / "record"


def load(folder, name):
    spec = importlib.util.spec_from_file_location(name, HERE.parent / folder / f"{name}.py")
    assert spec is not None and spec.loader is not None
    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)
    return mod


def main():
    rule, cool = load("grow1_2026-12-24", "grow1_rule"), load("cool_2026-12-22", "cool_rule")
    doc = json.loads((REC / "files_a.json").read_text())
    rows, refs = ([(e["id"], e["sha256"]) for e in doc[k]] for k in ("calibrated", "references"))
    if refs != [(e["id"], e["sha256"]) for e in json.loads(rule.G1.read_text())["references"]]:
        sys.exit("the armed manifest's references are not G1's seven")
    legs = [json.loads((REC / f"report_a_{p}.json").read_text()) for p in rule.U]
    again = rule.decide("a", legs, {1: 0, 2: 0, 3: 0}, (rows, refs, []))
    if json.dumps(again, indent=1) + "\n" != (REC / "decision_a.json").read_text():
        sys.exit("the frozen rule does not reproduce the driver's decision from these copies")
    st = {i: rule.file_stats([leg["pair_counts"][k] for leg in legs]) for k, (i, _) in enumerate(rows)}
    pair = {f"{arm}_s{s}": st[f"{fam}_l{n}"] for n, s in enumerate(cool.SEEDS, 1) for arm, fam in (("ctl", "tea"), ("cool", "stu"))}
    stat = cool.gate_stat({k: v[0] for k, v in pair.items()}, {k: v[1] for k, v in pair.items()})
    lead = [[[leg["matrix_pp"][3 + n][c] - leg["matrix_pp"][n][c] for c in range(7)] for n in range(3)] for leg in legs]
    flat = [x for leg in lead for row in leg for x in row]
    print(json.dumps({
        "status": "POST HOC, NOT REGISTERED: gate A is a point rule", "gate_a_reproduced": again["class"], "D_pp": stat["D_pp"],
        "d_pp": again["d_pp"], "sd_of_the_three_leads_pp": stat["s2_pp2"] ** 0.5, "level": stat["level"],
        "cool_statistic": {k: stat[k] for k in ("lo_pp", "hi_pp", "half_width_pp", "v_floor_pp2", "labels")},
        "student_t_2df": stat["reported"]["student_t_2df"],
        "mean_lead_by_panel_pp": {p: sum(sum(r) for r in leg) / 21 for p, leg in zip(rule.U, lead)},
        "mean_lead_by_reference_pp": {i: sum(leg[n][c] for leg in lead for n in range(3)) / 9 for c, (i, _) in enumerate(refs)},
        "cells_with_a_student_lead": [sum(x > 1e-9 for x in flat), len(flat)]}, indent=1))


if __name__ == "__main__":
    main()
