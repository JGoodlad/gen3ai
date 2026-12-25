"""Build what the add-on needs to play inside the browser: the WASM reader (which also holds the damage calculation),
its data files, Smogon's sets for the damage numbers, and onnxruntime-web.

    python -m main.assist.build_browser            # into ~/.cache/gen3ai/chrome_addon/vendor (package.py zips it)

Chrome forbids an extension to download code, so these travel in the zip; the networks are data and are downloaded from
the box. Needs ``rustup target add wasm32-wasip1`` once, and ``npm`` for onnxruntime-web (a pinned version, checked by
hash). Nothing is installed into the repo or the shared environment.
"""
from __future__ import annotations

import argparse
import hashlib
import json
import os
import shutil
import subprocess
import sys
import tarfile
import tempfile
from pathlib import Path
from typing import List, Optional

from main.assist.tables import READER_DATA, build_sets
from utils.git import get_git_hash
from utils.paths import repo_path, src_path

#: Where the build goes. ``$GEN3AI_ASSIST_CACHE`` moves it (a second build beside a running demo, a test's own copy).
CACHE = Path(os.environ.get("GEN3AI_ASSIST_CACHE") or Path.home() / ".cache" / "gen3ai" / "chrome_addon")
VENDOR = CACHE / "vendor"
ORT = "onnxruntime-web@1.23.2"
#: file -> sha256, as published on npm.
ORT_FILES = {
    "ort.wasm.min.mjs": "69751720f611e37d1ce2fa3c6ebaa80f949014752636c5f8887a63d40feadcc7",
    "ort-wasm-simd-threaded.mjs": "90a557d15c02bac4504d95b67f431d8594635ed2a0a62a7f2cd83d090ff91d3e",
    "ort-wasm-simd-threaded.wasm": "45eaee27761ad883742a8d4b8fce1538d60ce43b51adf1726fafccc59b8c1a15",
}


def sha(b: bytes) -> str:
    return hashlib.sha256(b).hexdigest()


def build_reader(out: Path) -> str:
    crate = src_path("main", "assist", "reader_wasm")
    target = CACHE / "cargo_target"
    cargo = shutil.which("cargo") or str(Path.home() / ".cargo" / "bin" / "cargo")
    subprocess.run([cargo, "build", "--release", "--locked", "--target", "wasm32-wasip1"], cwd=crate, check=True,
                   env={**os.environ, "CARGO_TARGET_DIR": str(target)})
    b = (target / "wasm32-wasip1" / "release" / "assist_reader.wasm").read_bytes()
    out.write_bytes(b)
    return sha(b)


def fetch_ort(out: Path, have: Optional[Path] = None) -> None:
    """The three onnxruntime-web files, from ``have`` when it already holds exactly them, else from npm."""
    if have is not None and all((have / n).is_file() and sha((have / n).read_bytes()) == want for n, want in ORT_FILES.items()):
        for n in ORT_FILES:
            shutil.copyfile(have / n, out / n)
        return
    with tempfile.TemporaryDirectory() as td:
        subprocess.run(["npm", "pack", ORT, "--silent"], cwd=td, check=True, stdout=subprocess.DEVNULL)
        (tgz,) = Path(td).glob("*.tgz")
        with tarfile.open(tgz) as t:
            for name, want in ORT_FILES.items():
                fh = t.extractfile(f"package/dist/{name}")
                assert fh is not None
                b = fh.read()
                if sha(b) != want:
                    raise SystemExit(f"{ORT}: {name} is not the file this was built and gated with")
                (out / name).write_bytes(b)


def main(argv: Optional[List[str]] = None) -> int:
    ap = argparse.ArgumentParser(prog="python -m main.assist.build_browser", description=__doc__)
    ap.add_argument("--ort-from", type=Path, default=None, metavar="DIR", help="take onnxruntime-web from this folder when "
                    "its files are the pinned ones (an earlier build's vendor/ort), instead of from npm")
    a = ap.parse_args(argv)
    CACHE.mkdir(parents=True, exist_ok=True)
    new = VENDOR.with_name("vendor.new")
    shutil.rmtree(new, ignore_errors=True)
    (new / "ort").mkdir(parents=True)
    (new / "data").mkdir()
    reader = build_reader(new / "reader.wasm")
    for n in READER_DATA:
        shutil.copyfile(repo_path("data", "pokemon", n), new / "data" / n)
    fetch_ort(new / "ort", a.ort_from or (VENDOR / "ort"))
    sets = json.dumps(build_sets(), separators=(",", ":"), sort_keys=True).encode()
    (new / "sets.json").write_bytes(sets)
    data = sha(b"".join((new / "data" / n).read_bytes() for n in READER_DATA))
    (new / "manifest.json").write_text(json.dumps({"reader_build": f"{reader[:16]}-{data[:16]}", "sets": sha(sets)[:16], "commit": get_git_hash(), "ort": ORT}) + "\n")
    shutil.rmtree(VENDOR, ignore_errors=True)
    new.replace(VENDOR)
    print(f"{VENDOR}: {sum(p.stat().st_size for p in VENDOR.rglob('*') if p.is_file()) / 1e6:.1f} MB")
    return 0


if __name__ == "__main__":
    sys.exit(main())
