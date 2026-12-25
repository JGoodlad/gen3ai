"""Zip the extension for the Mac: ``python -m main.assist.package [--out FILE]``.

The zip holds one folder, ``gen3ai-addon``, and exactly the files Chrome needs. A second build of the same tree is
byte-identical (fixed times and order).
"""
from __future__ import annotations

import argparse
import sys
import zipfile
from pathlib import Path
from typing import List, Optional, Tuple

from utils.paths import src_path

EXTENSION = src_path("main", "assist", "extension")
DEFAULT_OUT = Path.home() / ".cache" / "gen3ai" / "chrome_addon" / "gen3ai-addon.zip"


#: What the in-browser backend needs (``build_browser.py`` makes it); without it the add-on uses the box only.
VENDOR = Path.home() / ".cache" / "gen3ai" / "chrome_addon" / "vendor"


def extension_files(vendor: Path = VENDOR) -> List[Tuple[str, Path]]:
    """(name in the add-on, file): the extension's own files, then ``vendor/`` when it was built."""
    own = [(p.name, p) for p in sorted(EXTENSION.iterdir()) if p.is_file() and p.name != "package.json"]
    built = [("vendor/" + p.relative_to(vendor).as_posix(), p) for p in sorted(vendor.rglob("*")) if p.is_file()]
    return own + built


def build(out: Path, vendor: Path = VENDOR) -> List[str]:
    out.parent.mkdir(parents=True, exist_ok=True)
    names = []
    tmp = out.with_name(out.name + ".tmp")
    with zipfile.ZipFile(tmp, "w", zipfile.ZIP_DEFLATED) as z:
        for name, p in extension_files(vendor):
            info = zipfile.ZipInfo("gen3ai-addon/" + name, (2026, 1, 1, 0, 0, 0))
            info.external_attr = 0o644 << 16
            info.compress_type = zipfile.ZIP_DEFLATED
            z.writestr(info, p.read_bytes())
            names.append(info.filename)
    tmp.replace(out)
    return names


def main(argv: Optional[List[str]] = None) -> int:
    ap = argparse.ArgumentParser(prog="python -m main.assist.package")
    ap.add_argument("--out", type=Path, default=DEFAULT_OUT)
    a = ap.parse_args(argv)
    names = build(a.out)
    if not any("/vendor/" in n for n in names):
        print("note: no in-browser backend in this zip (python -m main.assist.build_browser makes it)")
    print(f"{a.out} ({a.out.stat().st_size / 1e6:.1f} MB, {len(names)} files)")
    return 0


if __name__ == "__main__":
    sys.exit(main())
