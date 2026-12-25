"""The model catalogue the box publishes: a HAND-SET list (``catalogue.json``), verified by hash.

"Best available" is the file's ``best`` key. Nothing here scans ``models/`` or follows a run: an unread result must
never reach the add-on, so the only way a model enters or becomes the best is an edit of that file.
``$GEN3AI_ASSIST_CATALOGUE`` names another file.

A model's BROWSER files (what the extension downloads to play without the box) are the exported bundle
``python -m main.assist.export_onnx`` writes under :func:`bundle_dir`, keyed by the checkpoint's sha256.
"""
from __future__ import annotations

import hashlib
import json
import os
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any, Dict, List, Optional

from utils.paths import main_models_dir, src_path

CATALOGUE_ENV = "GEN3AI_ASSIST_CATALOGUE"
BUNDLES_ENV = "GEN3AI_ASSIST_BUNDLES"
#: What a bundle's manifest must say it is (a different readout or export is a different schema).
BUNDLE_SCHEMA = "gen3_assist_bundle_v1"


class CatalogueError(RuntimeError):
    """The catalogue file is malformed, or a model file is absent or not the one its hash names."""


def catalogue_path() -> Path:
    env = os.environ.get(CATALOGUE_ENV)
    return Path(env) if env else src_path("main", "assist", "catalogue.json")


def bundle_dir() -> Path:
    env = os.environ.get(BUNDLES_ENV)
    return Path(env) if env else Path.home() / ".cache" / "gen3ai" / "chrome_addon" / "bundles"


def sha256_file(path: Path) -> str:
    h = hashlib.sha256()
    with open(path, "rb") as fh:
        for chunk in iter(lambda: fh.read(1 << 20), b""):
            h.update(chunk)
    return h.hexdigest()


@dataclass
class Model:
    id: str
    name: str
    description: str
    date: str
    steps: int
    path: Path
    sha256: str
    size: int
    bundle: Optional[Dict[str, Any]] = None              # the browser bundle's manifest, when one is built
    files: Dict[str, Path] = field(default_factory=dict)  # browser file name -> path (the only paths ever served)

    def public(self) -> Dict[str, Any]:
        """What the extension is told: no path on this box."""
        return {"id": self.id, "name": self.name, "description": self.description, "date": self.date,
                "steps": self.steps, "sha256": self.sha256, "size": self.size, "browser": self.bundle}


def _expand(raw: str) -> Path:
    if raw.startswith("{models}"):
        root = main_models_dir()
        if root is None:
            raise CatalogueError("the catalogue names {models}, and no main checkout with models/ was found")
        raw = str(root) + raw[len("{models}"):]
    return Path(raw).expanduser()


def load_bundle(sha256: str) -> "tuple[Optional[Dict[str, Any]], Dict[str, Path]]":
    """The browser bundle of the checkpoint with this hash: (public manifest, name -> path), or (None, {})."""
    d = bundle_dir() / sha256
    mf = d / "manifest.json"
    if not mf.exists():
        return None, {}
    m = json.loads(mf.read_text())
    if m.get("schema") != BUNDLE_SCHEMA or m.get("checkpoint_sha256") != sha256:
        raise CatalogueError(f"{mf}: not a {BUNDLE_SCHEMA} bundle of {sha256[:12]}")
    files: Dict[str, Path] = {}
    for f in m["files"]:
        p = d / f["name"]
        if p.parent != d or not p.is_file() or p.stat().st_size != f["size"] or sha256_file(p) != f["sha256"]:
            raise CatalogueError(f"{p}: absent, or not the file its manifest names")
        files[f["name"]] = p
    return m, files


def catalogue_key() -> "tuple[object, ...]":
    """Changes whenever the catalogue file or a built bundle does (cheap: no file is read)."""
    paths = [catalogue_path(), *sorted(bundle_dir().glob("*/manifest.json"))]
    return tuple((str(p), p.stat().st_mtime_ns if p.exists() else 0) for p in paths)


def load_catalogue(path: Optional[Path] = None, *, verify: bool = True) -> "tuple[str, List[Model]]":
    """``(best id, models)``. ``verify`` hashes every checkpoint against its entry (a wrong file is refused)."""
    p = path or catalogue_path()
    try:
        obj = json.loads(p.read_text())
        entries, best = obj["models"], str(obj["best"])
    except (OSError, ValueError, KeyError, TypeError) as exc:
        raise CatalogueError(f"{p}: unreadable catalogue ({type(exc).__name__}: {exc})") from exc
    out: List[Model] = []
    for e in entries:
        f = _expand(str(e["path"]))
        if not f.is_file():
            raise CatalogueError(f"model {e['id']!r}: no file at {f}")
        if verify and sha256_file(f) != e["sha256"]:
            raise CatalogueError(f"model {e['id']!r}: {f} is not the file the catalogue names (sha256 differs)")
        bundle, files = load_bundle(str(e["sha256"]))
        out.append(Model(id=str(e["id"]), name=str(e["name"]), description=str(e["description"]), date=str(e["date"]),
                         steps=int(e["steps"]), path=f, sha256=str(e["sha256"]), size=f.stat().st_size,
                         bundle=bundle, files=files))
    ids = [m.id for m in out]
    if len(set(ids)) != len(ids) or best not in ids:
        raise CatalogueError(f"{p}: ids {ids} must be unique and hold best={best!r}")
    return best, out
