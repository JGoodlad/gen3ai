"""SAMPLE-TUNE: put the smogon32 panel's two byte copies where the symmetric Kakuna cell reads them. Only the Kakuna read
needs them (the in-house cross reads the panel from the read pin's checkout). Idempotent; refuses a target that holds other
files. ``python install_panel.py [--dry]``: ours under ~/gen3ai_archive/sample_tune, Metamon's under its team cache."""
import json
import sys
from pathlib import Path

HERE = Path(__file__).resolve().parent


def targets():
    cfg = json.loads((HERE / "anchors_smogon32_kakuna.json").read_text())
    mm = cfg["opponents"]["metamon"]
    return ((Path(cfg["our_team_sources"]["home"]["path"]), ".txt"),
            (Path(mm["cache_dir"]) / "teams" / mm["team_sets"]["home"] / "gen3ou", ".gen3ou_team"))


def install(dirs, dry=False):
    want = {p.stem: p.read_bytes() for p in sorted((HERE / "teams_smogon32").glob("*.txt"))}
    if len(want) != 32:
        raise SystemExit(f"the committed panel holds {len(want)} teams, not 32")
    for d, ext in dirs:
        have = {p.name for p in d.iterdir()} if d.is_dir() else set()
        extra = have - {k + ext for k in want}
        bad = [n for n in have - extra if (d / n).read_bytes() != want[n[:-len(ext)]]]
        if extra or bad:
            raise SystemExit(f"{d} holds other files {sorted(extra)[:3]} or other bytes {bad[:3]}: nothing written")
        if not dry:
            d.mkdir(parents=True, exist_ok=True)
            for k, b in want.items():
                (d / (k + ext)).write_bytes(b)
        print(f"{d}: {'would hold' if dry else 'holds'} 32 teams ({len(have)} were there)")


if __name__ == "__main__":
    install(targets(), dry="--dry" in sys.argv[1:])
