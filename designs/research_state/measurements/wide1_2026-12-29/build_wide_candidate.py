"""The CANDIDATE of WIDE-1's corpus `wide_v1`: 2,400 teams, every one wide, cut from `n1_proc_v1`. DRAFT material.

    PYTHONPATH=src python designs/research_state/measurements/wide1_2026-12-29/build_wide_candidate.py [--check]

IT IS NOT A REGISTERED CORPUS. `utils.team_corpora.CORPORA` does not name it, so no `--team-mix` can load it and no
trainer, pool or test reads it. It is here to show that the specification can be met and what comes out.

PROVENANCE. `n1_proc_v1`'s teams were drawn from Smogon usage alone (`utils.team_corpora.build_n1_proc`). This script draws
nothing new: it keeps rows of that corpus byte for byte. Our team pool is read for ONE question, "is this team wide", through
`main.wide_teams`; no pool team, set or count enters a row. No result of any read is an input: the floors are the
wider-game plan's of 2026-12-25, and WIDE-A's by-kind split must not tilt them.

THE CUT, deterministic (seed 7201):
1. ELIGIBLE: a row of `n1_proc_v1@ALL` that is wide (`gen3_wide_team_v1` against the pool as loaded), carries no
   Frustration (the swap's training pin plays it at base power 1) and shares fewer than 3 mon sets with any one team of
   any held-out panel or of `n1p72`.
2. FLOORS: the 18 rare-state moves, scarcest first; each takes teams in the seeded order until 5 % of the corpus carries
   it or none is left.
3. FILL: the rest in the seeded order, so in the proportions Smogon usage gave them.
4. ORDER: a second seeded shuffle. One tier, `ALL`.
"""
from __future__ import annotations

import argparse
import collections
import hashlib
import json
import random
import sys
from pathlib import Path

from main import heldout_panels as HPN
from main import wide_teams as WT
from main.anchors.team_overlap import Reference, parse_items, parse_team
from utils.paths import repo_path
from utils.team_corpora import (
    DATA_NAME,
    MANIFEST_NAME,
    SCHEMA,
    check_label_encodable,
    encode_rows,
    load_corpus,
    load_dir,
    tier_sha256,
)
from utils.team_corpora.build_n1_proc import PANEL_REL

NAME, SOURCE, SEED, N, FLOOR, PANEL_MIN_SHARED = "wide_v1", "n1_proc_v1", 7201, 2400, 0.05, 3
OUT = Path(__file__).resolve().parent / "corpus_candidate"


def panels() -> dict[str, Reference]:
    out = {p: Reference(parse_items(list(HPN.panel_team_texts(p)))) for p in HPN.panel_names(held_out_only=True)}
    out["n1p72"] = Reference(parse_items([(f.name, f.read_text()) for f in sorted(repo_path(*PANEL_REL.split("/")).glob("*.txt"))]))
    return out


def build() -> tuple[bytes, dict]:
    HPN.verify()
    source, pool, refs = load_corpus(SOURCE, "ALL"), WT.pool_sets(), panels()
    n_wide, eligible = 0, []
    dropped: collections.Counter = collections.Counter()
    near: collections.Counter = collections.Counter()
    for cid, text in zip(source.ids, source.texts):
        wide = WT.classify(text, pool)
        if not wide.is_wide:
            continue
        n_wide += 1
        if "frustration" in WT.species_and_moves(text)[1]:
            dropped["frustration"] += 1
            continue
        team = parse_team(text)
        shared = max(int(r.max_shared(team)[0]) for r in refs.values())
        if shared >= PANEL_MIN_SHARED:
            dropped["near_panel"] += 1
            continue
        near[shared] += 1
        eligible.append((cid, text, wide))
    rng = random.Random(SEED)
    rng.shuffle(eligible)
    supply = {m: sum(m in w.rare_state_moves for _, _, w in eligible) for m in WT.RARE_STATE_MOVES}
    want = round(FLOOR * N)
    chosen: dict[str, tuple[str, WT.Wide]] = {}
    for move in sorted(WT.RARE_STATE_MOVES, key=lambda m: (supply[m], m)):
        have = sum(move in w.rare_state_moves for _, w in chosen.values())
        for cid, text, wide in eligible:
            if have >= want:
                break
            if cid not in chosen and move in wide.rare_state_moves:
                chosen[cid] = (text, wide)
                have += 1
    by_floor = len(chosen)
    for cid, text, wide in eligible:
        if len(chosen) >= N:
            break
        chosen.setdefault(cid, (text, wide))
    if len(chosen) != N:
        raise SystemExit(f"{len(chosen)} teams, not {N}: the floors overfill or the supply is short")
    order = list(chosen)
    rng.shuffle(order)
    texts = [chosen[c][0] for c in order]
    check_label_encodable(order, texts, f"the {NAME} candidate")
    rows = [{"i": i, "id": c, "tier": "ALL", "curator": SOURCE, "sha256": hashlib.sha256(chosen[c][0].encode()).hexdigest(),
             "text": chosen[c][0]} for i, c in enumerate(order)]
    data = encode_rows(rows)
    wides = [chosen[c][1] for c in order]
    species = collections.Counter(s for w in wides for s in w.new_species)
    moves = collections.Counter(m for w in wides for m in w.new_moves)
    manifest = {
        "schema": SCHEMA, "name": NAME, "status": "CANDIDATE, not registered: no trainer can load it",
        "what": "WIDE-1's candidate corpus: 2,400 rows of n1_proc_v1, byte for byte, every team wide; TRAINING DATA, never a "
                "prior; Smogon usage only, not a human-data source",
        "source": source.ident(), "pool_wide_was_judged_against": pool.ident(), "seed": SEED,
        "wide_in_source": n_wide, "dropped": dict(sorted(dropped.items())), "eligible": len(eligible),
        "panels_checked": sorted(refs), "panel_min_shared_refused": PANEL_MIN_SHARED,
        "max_shared_with_any_panel_hist_eligible": {str(k): v for k, v in sorted(near.items())},
        "floor": {"share": FLOOR, "teams": want, "chosen_by_floors": by_floor},
        "rare_state_moves": {m: {"supply": supply[m], "in_corpus": sum(m in w.rare_state_moves for w in wides)}
                             for m in WT.RARE_STATE_MOVES},
        "kinds": dict(sorted(collections.Counter(str(w.kind) for w in wides).items())),
        "species_the_pool_lacks": {"distinct": len(species), "teams": dict(sorted(species.items()))},
        "moves_the_pool_lacks": {"distinct": len(moves), "teams": dict(sorted(moves.items()))},
        "tiers": {"ALL": {"n": N, "sha256": tier_sha256(texts), "source_tiers": ["ALL"]}}, "default_tier": "ALL",
        "data_file": DATA_NAME, "data_sha256": hashlib.sha256(data).hexdigest(),
    }
    return data, manifest


def main() -> int:
    ap = argparse.ArgumentParser(description=(__doc__ or "").split("\n\n")[0])
    ap.add_argument("--check", action="store_true", help="exit 1 unless the committed files reproduce")
    check = ap.parse_args().check
    data, manifest = build()
    text = json.dumps(manifest, indent=1, sort_keys=True) + "\n"
    if check:
        same = (OUT / DATA_NAME).read_bytes() == data and (OUT / MANIFEST_NAME).read_text() == text
        print("reproduces the committed candidate" if same else "DOES NOT reproduce the committed candidate")
        return 0 if same else 1
    OUT.mkdir(exist_ok=True)
    (OUT / DATA_NAME).write_bytes(data)
    (OUT / MANIFEST_NAME).write_text(text)
    print(f"{NAME}: {len(load_dir(OUT, 'ALL', NAME))} teams, read back through the corpus reader; "
          f"wide in the source {manifest['wide_in_source']}, eligible {manifest['eligible']}, dropped {manifest['dropped']}, "
          f"kinds {manifest['kinds']}, by the floors {manifest['floor']['chosen_by_floors']}")
    print("  " + ", ".join(f"{m} {c['in_corpus']}/{c['supply']}" for m, c in manifest["rare_state_moves"].items()))
    return 0


if __name__ == "__main__":
    sys.exit(main())
