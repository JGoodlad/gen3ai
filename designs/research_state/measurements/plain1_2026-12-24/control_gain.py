"""PLAIN-1 Amendment 1: what the control gains over the extra steps an equal GPU hour buys a run at rho 0.668. X78's meter unchanged
(`../x78_adv_filter_2026-12-25/control_gain.py`): a rating curve per control run, fitted to the games its own training ladder banked
(snapshot against snapshot of one run, pool teams). python control_gain.py > control_gain.log"""
import re
import runpy
import sys
import tempfile
from pathlib import Path

SRC = Path(__file__).resolve().parent.parent / "x78_adv_filter_2026-12-25" / "control_gain.py"
P = ((35, 24), (42, 29), (50, 34), (70, 47), (85, 57), (100, 67), (150, 101), (200, 134))
text = re.sub(r"^P=.*$", f"P={P!r}", SRC.read_text(), flags=re.M).replace("KN=[1,2,4,8,12,17,22,27,32,40,50,70,100,140,200,300]",
                                                                         "KN=[1,2,4,8,12,17,24,29,34,42,50,60,70,85,100,140,200,300]")
assert f"P={P!r}" in text and "KN=[1,2,4,8,12,17,24" in text
with tempfile.TemporaryDirectory() as d:
    f = Path(d) / "gain.py"
    f.write_text(text)
    sys.argv = [str(f)]
    runpy.run_path(str(f), run_name="__main__")
