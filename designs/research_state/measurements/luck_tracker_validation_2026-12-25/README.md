# The luck tracker's validation (2026-12-25)

What `designs/tools/luck_tracker.md` §6 and §12 cite. Bot games only: banked P* against Kakuna games of
`sprime_honest_play_2026-11-06`'s raw arm. Estimator: `x74_r4_s7371` (`final_model.zip`, sha256
`8638213219123338...`). CPU.

| file | made by |
|---|---|
| `fit.json` | `python -m main.luck.validate stats truth_0.jsonl truth_1.jsonl` (300 games, both teams known) |
| `heldout.json` | the same on `truth_heldout_0.jsonl truth_heldout_1.jsonl` (100 games outside the fit) |
| `both.json` | the same on all four |
| `second_pick.json` | the two `truth_*` files and `truth2_0.jsonl` (a choice nobody made = the network's second pick) |
| `hidden.json` | the two `truth_*` files and `hidden_0.jsonl hidden_1.jsonl` (the opponent's sets sampled) |
| `other_figures.json` | `python other_figures.py <the raw records' folder>` |

The raw records (one JSON line a seat-game or decision, 36 MB) stay outside the repository, in
`~/.cache/gen3ai/luck_tracker/`; `raw.sha256` holds their hashes, and those of the two lists of games.
