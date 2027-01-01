"""GROW-1 stage B: what the committed copies reproduce, and POST HOC intervals on gate B's reported rows. A record, never a tool.

    PYTHONPATH=<checkout>/src python post_hoc.py > post_hoc.json

It re-decides gate B with the frozen rule from the copies under ``record/`` and stops unless the bytes are the driver's own ``decision.json``;
re-derives the control's mark from ``spend.tsv``; then hands the reported contrasts (students minus teachers, students minus COOL's finals) to
the gate's own statistic. Those two intervals, the split by reference and the Student's t interval are not registered and move no class."""
import importlib.util
import json
import math
import sys
from pathlib import Path

HERE = Path(__file__).resolve().parent
REC = HERE / "record"
T90_2DF = 2.919985580355516                    # Student's t, 0.95 quantile, 2 degrees of freedom


def load(name):
    folder = HERE.parent / "grow1_2026-12-24"
    sys.path.insert(0, str(folder))
    spec = importlib.util.spec_from_file_location(name, folder / f"{name}.py")
    assert spec is not None and spec.loader is not None
    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)
    return mod


def main():
    rule, files = load("grow1_rule"), load("grow1_files")
    doc = json.loads((REC / "files_b.json").read_text())
    rows, refs = ([(e["id"], e["sha256"]) for e in doc[k]] for k in ("calibrated", "references"))
    if refs != [(e["id"], e["sha256"]) for e in json.loads(rule.G1.read_text())["references"]]:
        sys.exit("the armed manifest's references are not G1's seven")
    legs = [json.loads((REC / f"report_b_{p}.json").read_text()) for p in rule.U]
    again = rule.decide("b", legs, None, (rows, refs, []))
    if json.dumps(again, indent=1) + "\n" != (REC / "decision_b.json").read_text():
        sys.exit("the frozen rule does not reproduce the driver's decision from these copies")
    spend = [line.split("\t") for line in (REC / "spend.tsv").read_text().splitlines()]
    hours = [sum(int(s) for _st, what, n, s in spend if what.startswith("launch") and n == str(k)) / 3600 for k in (1, 2, 3)]
    mean_h = sum(hours) / 3
    st = {i: rule.file_stats([leg["pair_counts"][k] for leg in legs]) for k, (i, _) in enumerate(rows)}
    out = {}
    for fam in ("ctl", "tea", "cool"):
        d = [st[f"grown_l{n}"][0] - st[f"{fam}_l{n}"][0] for n in (1, 2, 3)]
        g = rule.gate_b(d, math.fsum(st[f"{f}_l{n}"][1] for f in (fam, "grown") for n in (1, 2, 3)) / 9)
        half = T90_2DF * math.sqrt(g["s2_pp2"] / 3)
        out[f"students_minus_{fam}"] = {"registered": fam == "ctl", "d_pp": d, "mean_pp": g["D_pp"], "gate_statistic_90": [g["lo_pp"], g["hi_pp"]],
                                        "student_t_2df_90": [g["D_pp"] - half, g["D_pp"] + half]}
    lead = [[[leg["matrix_pp"][9 + n][c] - leg["matrix_pp"][n][c] for c in range(7)] for n in range(3)] for leg in legs]
    flat = [x for leg in lead for row in leg for x in row]
    print(json.dumps({
        "status": "POST HOC but for the row marked registered", "gate_b_reproduced": [again["class"], *again["labels"]],
        "games": sum(leg["games"] for leg in legs), "launcher_hours": hours, "mean_launcher_hours": mean_h,
        "control_mark": {"gate": files.mark(mean_h), "lineage_1_look": files.mark(hours[0])},
        "gpu_hours": {"stage_a": sum(int(r[3]) for r in spend if r[0] == "A") / 3600, "stage_b": sum(int(r[3]) for r in spend if r[0] == "B") / 3600,
                      "all_with_the_memory_cell": (sum(int(r[3]) for r in spend) + 6739) / 3600},
        "contrasts": out,
        "mean_lead_by_panel_pp": {p: sum(sum(r) for r in leg) / 21 for p, leg in zip(rule.U, lead)},
        "mean_lead_by_reference_pp": {i: sum(leg[n][c] for leg in lead for n in range(3)) / 9 for c, (i, _) in enumerate(refs)},
        "cells_with_a_student_lead": [sum(x > 1e-9 for x in flat), len(flat)]}, indent=1))


if __name__ == "__main__":
    main()
