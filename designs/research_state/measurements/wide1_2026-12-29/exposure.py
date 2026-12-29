"""How much of the wide game each team mix puts on a side: WIDE-1's quarter against the lever WIDE-A already read. DRAFT.

    PYTHONPATH=src python designs/research_state/measurements/wide1_2026-12-29/exposure.py > .../exposure.log

A side draws a corpus team with the mix's share, else a pool team, taken uniform over the 719 (the trainee's 10 % lean to
the sample teams is left out). Team text only: no game, no model, no result.
"""
from __future__ import annotations

from collections.abc import Sequence
from pathlib import Path

from main import wide_teams as WT
from utils.paths import repo_path
from utils.team_corpora import load_corpus, load_dir
from utils.team_loader import TeamLoader


def shares(texts: Sequence[str]) -> dict[str, float]:
    pool, n = WT.pool_sets(), len(texts)
    wides = [WT.classify(t, pool) for t in texts]
    out = {"any wide team": sum(w.is_wide for w in wides) / n,
           "a species the pool lacks": sum(bool(w.new_species) for w in wides) / n,
           "a move the pool lacks": sum(bool(w.new_moves) for w in wides) / n}
    out.update({m: sum(m in w.rare_state_moves for w in wides) / n for m in WT.RARE_STATE_MOVES})
    return out


def main() -> None:
    pool = shares(TeamLoader(str(repo_path("data", "teams"))).get_all_teams())
    n1 = shares(load_corpus("n1_proc_v1", "ALL").texts)
    wide = shares(load_dir(Path(__file__).resolve().parent / "corpus_candidate", "ALL", "wide_v1").texts)
    print("share of SIDES that carry it, in %")
    print(f"{'':26s}{'pool alone':>11s}{'N1-P: half':>12s}{'WIDE-1: quarter':>17s}{'WIDE-1 / N1-P':>15s}")
    for k in pool:
        a, b, c = 100 * pool[k], 100 * (0.5 * pool[k] + 0.5 * n1[k]), 100 * (0.75 * pool[k] + 0.25 * wide[k])
        print(f"{k:26s}{a:11.2f}{b:12.2f}{c:17.2f}{c / b:15.2f}")


if __name__ == "__main__":
    main()
