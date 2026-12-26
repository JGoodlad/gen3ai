"""Where the pipeline's files live, and the one way they are written: private (folder 700, file 600) and whole
(a temporary file beside the target, then a rename), so a reader never meets half a file."""
from __future__ import annotations

import hashlib
import json
import os
import time
from pathlib import Path
from typing import Any, Optional

from main.assist import saved_games as G

ENV = "GEN3AI_INSIGHTS_DIR"
FACTS, REVIEWS, SUMMARIES, WORK = "facts", "reviews", "summaries", "work"
LOG = "register.jsonl"


def root(given: Optional[Path] = None) -> Path:
    """The pipeline's folder: beside the owner's saved games, outside the repo. Made 700 with its subfolders (``work`` is
    where a reviewer keeps its working copies: never in a temporary folder outside)."""
    env = os.environ.get(ENV)
    r = Path(given) if given is not None else Path(env) if env else G.games_dir().parent / "insights"
    for d in (r, r / FACTS, r / REVIEWS, r / SUMMARIES, r / WORK):
        d.mkdir(mode=0o700, parents=True, exist_ok=True)
        os.chmod(d, 0o700)
    return r


def write(path: Path, text: str) -> None:
    tmp = path.with_name(f".{path.name}.{os.getpid()}.tmp")
    fd = os.open(tmp, os.O_WRONLY | os.O_CREAT | os.O_TRUNC, 0o600)
    with os.fdopen(fd, "w") as f:
        f.write(text)
    os.replace(tmp, path)


def write_json(path: Path, data: Any) -> None:
    write(path, json.dumps(data, indent=1, ensure_ascii=False) + "\n")


def read_json(path: Path) -> Any:
    return json.loads(path.read_text())


def sha256(path: Path) -> Optional[str]:
    return hashlib.sha256(path.read_bytes()).hexdigest() if path.exists() else None


def now() -> str:
    return time.strftime("%Y-%m-%dT%H:%M:%S%z")
