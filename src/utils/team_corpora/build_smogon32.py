"""(Re)build ``smogon32_v1``: Smogon's CURRENT 32 ADV OU sample teams, the corpus SAMPLE-TUNE practises on.

    python -m utils.team_corpora.build_smogon32 [--check]

The list is the live thread's (smogon.com/forums/threads/adv-ou-sample-teams.3687813, read 2026-12-31), in its order
(:data:`TEAMS`). 31 of the 32 are the first entries of ``data/teams/sample/teams.json`` under the thread's own
pokepast.es id: their text here is that file's, ``.strip()``ed, byte for byte. The 32nd, *Curse RestLax ForreDol*, moved
on the thread from ``0972146213a667c9`` to ``04e417ef9822abe9``. The new paste drops one line, Dugtrio's
``IVs: 30 SpD / 30 Spe``. That is NOT nothing: Hidden Power stays Bug at base power 70, but our Hidden-Power IV fix then
gives Dugtrio 30 / 30 / 30 in Attack, Defense and Special Defense and 31 in Speed, so Speed goes 371 -> 372 (it no longer
loses the tie-break to every other Dugtrio) and Attack and Defense drop by one. So the corpus holds the LIVE text,
derived here by removing that one line from ours (:data:`MOVED`), and :func:`rows` refuses unless exactly one line goes.
``data/`` is read and never written.

🚨 **The one corpus that is IN the pool on purpose.** Every other corpus excludes the pool and the in-pool panels
(``home72`` included) so that it never re-weights the sample ground (``main.heldout_panels``). Re-weighting the sample
ground is this corpus's whole job: at ``--team-mix smogon32_v1:<share> --team-mix-sides trainee`` the trainee pilots these
teams more often. The rule it still obeys is the training guard's: no team is a copy or a near neighbour of a HELD-OUT
panel (:func:`build` raises; the startup guard re-checks). TRAINING DATA, never a prior.
"""
from __future__ import annotations

import argparse
import hashlib
import json
import os
import sys
from typing import Any, Dict, List, Optional, Tuple

from utils.paths import repo_path
from utils.team_corpora import (CORPORA, DATA_NAME, MANIFEST_NAME, SCHEMA, check_label_encodable, encode_rows,
                                 tier_sha256)

NAME = "smogon32_v1"
TIER = "ALL"
THREAD = "https://www.smogon.com/forums/threads/adv-ou-sample-teams.3687813"
READ_ON = "2026-12-31"
SAMPLE_REL = ("data", "teams", "sample")
#: The live thread's pokepast.es ids, in its order.
TEAMS: Tuple[str, ...] = tuple("""
    f6229d2c867e21d6 a04c29cf769e9a11 82e97fe2bfbb6f69 9f27f5d3e34021a7 b89e1e37caa40e6a e11829f0561ef5a9
    9909f2e98e981ccc 9283210847f806ee dbf81d8ecae51c39 d4e74946b54f1a4b 9eb3abdc52876a63 ce35b7368c3d692e
    90b94599967c6b77 6d56d06b9fca508e f7ba5702fe856292 0fa105ae42dc85ec 8cdc78b2d46f0515 04e417ef9822abe9
    460b8c99ee366f6c 63eda9d8d491d6a4 f5a4f4f0f5dc49ce 53f215cb45b7d729 eccfe630ec08de27 023a2d47648b85e6
    61590463ee85d456 7036a0a1dcb59a19 a3ca232f030ef625 e541f7be8713393c 710d8d529538ff90 e0d97b0ed592889d
    8e768980fc8f3b5f 9d5f845869e899ee""".split())
#: A live id our ``data/`` does not hold: ``{live id: (the id we hold, the one line the live paste dropped)}``.
MOVED: Dict[str, Tuple[str, str]] = {"04e417ef9822abe9": ("0972146213a667c9", "IVs: 30 SpD / 30 Spe")}


class SampleError(RuntimeError):
    """The corpus cannot be built as specified (a sample team moved, a held-out panel hit, a rejected team)."""


def rows() -> List[Dict[str, Any]]:
    """The corpus rows from ``data/teams/sample``, in the thread's order; raises :class:`SampleError` on any surprise."""
    index = {t["id"]: t for t in json.loads(repo_path(*SAMPLE_REL, "teams.json").read_text(encoding="utf-8"))}
    out: List[Dict[str, Any]] = []
    for i, tid in enumerate(TEAMS):
        have, dropped = MOVED.get(tid, (tid, ""))
        if have not in index:
            raise SampleError(f"{have} is not in {'/'.join(SAMPLE_REL)}/teams.json")
        text = repo_path("data", *index[have]["file"].split("/")).read_text(encoding="utf-8").strip()
        if dropped:
            lines = text.splitlines()
            keep = [ln for ln in lines if ln.strip() != dropped]
            if len(lines) - len(keep) != 1:
                raise SampleError(f"{have}: {len(lines) - len(keep)} line(s) read {dropped!r}, not one")
            text = "\n".join(keep)
        out.append({"i": i, "id": tid, "tier": TIER, "curator": index[have]["author"], "name": index[have]["name"],
                    "sample_id": have, "sha256": hashlib.sha256(text.encode()).hexdigest(), "text": text})
    if len({r["sha256"] for r in out}) != len(TEAMS):
        raise SampleError("two teams of the list are one text")
    return out


def build() -> Tuple[bytes, Dict[str, Any]]:
    from main import heldout_panels as HP
    from main.anchors.team_overlap import Reference, parse_items, parse_team
    from utils.ladder_corpus.build import engine_verdicts
    from utils.team_corpora import engine_pin
    from utils.team_corpora.build_w_forum import showdown_rows

    rs = rows()
    items = [(r["id"], r["text"]) for r in rs]
    hits = HP.contamination(items)
    if hits:
        raise SampleError("held-out panel hit(s): " + "; ".join(f"{h.label} ~ {h.panel}:{h.nearest} ({h.shared}/6)"
                                                               for h in hits))
    sd = showdown_rows(dict(items))
    bad = {k: v["verdict"] for k, v in sd.items() if v["verdict"] != "ok"}
    if bad:
        raise SampleError(f"the pinned validator rejects {bad}")
    unplayable = engine_pin.unplayable(NAME, engine_verdicts([sd[i] for i, _ in items]))
    if any(unplayable.values()):
        raise SampleError(f"ids the engine cannot run: {unplayable}")
    check_label_encodable([i for i, _ in items], [t for _, t in items], f"the {NAME} build")
    teams = [parse_team(t, i) for i, t in items]
    shared = {p: max(Reference(parse_items(HP.panel_team_texts(p))).max_shared(t)[0] for t in teams)
              for p in HP.panel_names()}
    data = encode_rows(rs)
    texts = [t for _, t in items]
    manifest = {
        "schema": SCHEMA, "name": NAME, "built_by": "python -m utils.team_corpora.build_smogon32",
        "what": "Smogon's current 32 ADV OU sample teams, in the thread's order; IN our pool on purpose (it re-weights "
                "the sample ground); TRAINING DATA, never a prior",
        "source": {"thread": THREAD, "read_on": READ_ON, "sample_dir": "/".join(SAMPLE_REL),
                   "moved": {k: {"we_hold": a, "line_dropped_on_the_thread": b} for k, (a, b) in MOVED.items()}},
        "panels": {"held_out_hits": 0, "max_shared_sets_with_one_team": shared,
                   "refused_at": HP.NEAR_NEIGHBOUR_MIN_SHARED, "panel_registry": HP.REGISTRY_REL},
        "validator": "TeamValidator('gen3ou') via src/rust_sim/harness/ladder_corpus_filter.js: all 32 pass",
        "engine": {"oracle": "scan_move_probe", "output_unplayable": unplayable},
        "tiers": {TIER: {"n": len(texts), "sha256": tier_sha256(texts)}},
        "default_tier": TIER, "data_file": DATA_NAME, "data_sha256": hashlib.sha256(data).hexdigest(),
    }
    return data, manifest


def _dump(obj: Dict[str, Any]) -> str:
    return json.dumps(obj, indent=1, sort_keys=True, ensure_ascii=False) + "\n"


def main(argv: Optional[List[str]] = None) -> int:
    ap = argparse.ArgumentParser(description=(__doc__ or "").split("\n\n")[0])
    ap.add_argument("--check", action="store_true", help="exit 1 unless the committed files reproduce")
    a = ap.parse_args(argv)
    os.environ.setdefault("CUDA_VISIBLE_DEVICES", "")
    data, manifest = build()
    out = CORPORA[NAME]
    if a.check:
        same = ((out / DATA_NAME).read_bytes() == data and (out / MANIFEST_NAME).read_text() == _dump(manifest))
        print("reproduces the committed corpus" if same else "DOES NOT reproduce the committed corpus")
        return 0 if same else 1
    out.mkdir(parents=True, exist_ok=True)
    (out / DATA_NAME).write_bytes(data)
    (out / MANIFEST_NAME).write_text(_dump(manifest))
    print(manifest["tiers"], manifest["panels"]["max_shared_sets_with_one_team"])
    return 0


if __name__ == "__main__":
    sys.exit(main())
