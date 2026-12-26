"""The Kakuna cells of `wide72` and `nonwide72`: their two anchors configs, and the out-of-repo install a unit needs.

A frozen record of the wide panels' registration (README "The Kakuna cells"). Standard library only, so it runs
unchanged at the branch tip and at the reads' side pin (`15136b61` plus the one registration commit).

    python make_kakuna_cells.py configs              write the two configs beside the manifests; print each sha256
    python make_kakuna_cells.py install --dry-run    what `install` would create, and each side's state now
    python make_kakuna_cells.py install              the OPERATOR's step, before the first unit and never by a test

A symmetric cell: both sides pilot the panel. Each config is X37a's committed `anchors_x37a_forum72.json` with FOUR
values changed (the note, Metamon's team set, our team dir, Foul Play's team dir); Kakuna's entry, the ports and the
reference team dirs are forum72's, byte for byte. `main.x35.kakuna.PANEL_CELLS` pins each config by sha256 and
`check_panel_cell` re-checks both sides' team dirs against the registry's content digest before every unit.

`install` is ADDITIVE: it creates `OURS/teams_<panel>/<id>.txt` and Metamon's `gen3ai_<panel>/gen3ou/<id>.gen3ou_team`
as byte copies of the committed `teams_<panel>/<id>.txt`, as `x37a_eval_matrix_2026-10-18/scripts/make_stage2_panels.py`
did for forum72 and p72. It refuses a target directory that exists with any other file or other bytes, and it never
writes a file that exists.
"""
import hashlib
import json
import sys
from pathlib import Path

HERE = Path(__file__).resolve().parent.parent
TEMPLATE = HERE.parent / "x37a_eval_matrix_2026-10-18" / "configs" / "anchors_x37a_forum72.json"
TEMPLATE_SHA256 = "0546e7c34c8083503dfae7dab2c45b3826b801e45cdc5a90e02e711fa2d15ea6"
PANELS = ("wide72", "nonwide72")
#: our byte copies (outside git, as every panel cell's are), and Metamon's cache
OURS = Path("/home/goodlad/dev/gen3ai-reads/wide_stage_a_2026-12-25")
METAMON_TEAMS = Path("/home/goodlad/dev/metamon/cache/teams")


def sha(b: bytes) -> str:
    return hashlib.sha256(b).hexdigest()


def config(panel: str) -> bytes:
    raw = TEMPLATE.read_bytes()
    if sha(raw) != TEMPLATE_SHA256:
        raise SystemExit(f"{TEMPLATE}: not the committed forum72 cell config ({sha(raw)})")
    cfg = json.loads(raw)
    ours = str(OURS / f"teams_{panel}")
    cfg["_README"] = [f"wide_panel_2026-12-25 symmetric cell {panel}: both sides pilot {panel} (our byte copy; Metamon "
                      f"set gen3ai_{panel}), checked against the held-out panel registry before every unit."]
    cfg["opponents"]["metamon"]["team_sets"]["home"] = f"gen3ai_{panel}"
    cfg["opponents"]["foulplay"]["team_dirs"]["home"] = ours
    cfg["our_team_sources"]["home"]["path"] = ours
    return (json.dumps(cfg, indent=1) + "\n").encode()


def sides(panel: str):
    return ((OURS / f"teams_{panel}", ".txt"), (METAMON_TEAMS / f"gen3ai_{panel}" / "gen3ou", ".gen3ou_team"))


def install(dry: bool) -> int:
    bad = 0
    for panel in PANELS:
        src = sorted((HERE / f"teams_{panel}").glob("*.txt"))
        if len(src) != 72:
            raise SystemExit(f"{HERE / f'teams_{panel}'}: {len(src)} team files, not 72")
        for d, ext in sides(panel):
            want = {f.stem + ext: f.read_bytes() for f in src}
            have = {f.name: f.read_bytes() for f in d.iterdir()} if d.is_dir() else {}
            foreign = sorted(n for n in have if n not in want or have[n] != want[n])
            missing = sorted(n for n in want if n not in have)
            state = "COMPLETE" if not missing and not foreign else "ABSENT" if not have else "PARTIAL"
            if foreign:
                bad += 1
                print(f"REFUSED {d}: {len(foreign)} file(s) that are not this panel's bytes, e.g. {foreign[:3]}")
                continue
            print(f"{panel} {d}: {state}, {len(missing)} of 72 to write")
            if dry:
                continue
            d.mkdir(parents=True, exist_ok=True)
            for n in missing:
                with open(d / n, "xb") as f:                     # never over an existing file
                    f.write(want[n])
    return 1 if bad else 0


def main(argv) -> int:
    if argv == ["configs"]:
        for panel in PANELS:
            b = config(panel)
            (HERE / f"anchors_{panel}_kakuna.json").write_bytes(b)
            print(f"anchors_{panel}_kakuna.json {sha(b)}")
        return 0
    if argv and argv[0] == "install" and argv[1:] in ([], ["--dry-run"]):
        return install(dry=bool(argv[1:]))
    print(__doc__)
    return 2


if __name__ == "__main__":
    sys.exit(main(sys.argv[1:]))
