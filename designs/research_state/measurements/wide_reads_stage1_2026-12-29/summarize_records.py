"""The two stage-1 records without their per-deal inputs: `python summarize_records.py` writes records_summary.json.

A record is `python -m main.reads record`'s output; `inputs` (the per-deal rows, nine tenths of the bytes) stays in the
archive, named here by the sha256 of the whole file. Legs i and ii only.
"""
from __future__ import annotations

import hashlib
import json
import os

ARCHIVE = os.path.expanduser("~/gen3ai_archive/wide_reads_2026-12-25")


def main() -> None:
    out = {}
    for leg in ("gap", "lever"):
        path = f"{ARCHIVE}/{leg}/record.json"
        with open(path, "rb") as fh:
            raw = fh.read()
        record = json.loads(raw)
        inputs = record.pop("inputs")
        out[leg] = {"archived_record": path.replace(os.path.expanduser("~"), "~"), "archived_record_sha256":
                    hashlib.sha256(raw).hexdigest(), "teams_dealt": {p: len(t) for p, t in inputs["teams"].items()},
                    "unplayed": inputs["unplayed"], "record_without_inputs": record}
    target = os.path.join(os.path.dirname(os.path.abspath(__file__)), "records_summary.json")
    with open(target, "w") as fh:
        json.dump(out, fh, indent=1, sort_keys=True)
        fh.write("\n")


if __name__ == "__main__":
    main()
