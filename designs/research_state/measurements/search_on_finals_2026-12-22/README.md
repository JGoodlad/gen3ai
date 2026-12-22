# Search on the finals: the record behind the review of 2026-12-22

The scripts and outputs behind every number marked **[mine]** in
[`../../reviews/search_on_finals_2026-12-22.md`](../../reviews/search_on_finals_2026-12-22.md). DESCRIPTIVE: nothing
here is registered, no game was played, no game result was opened, and no setting was chosen from these numbers.
The scripts are a frozen record, not tools; they name this box's paths.

**What was run** (2026-12-22, CPU only, CUDA hidden, one torch thread, through main's `scripts/ops/cpu_lane.sh`):

| script | what it does | output under `record/` |
|---|---|---|
| `sf_check.py rows` | builds the two fixed position sets (not committed, 1.9 MB): A, 1,536 training positions kept by the trainer's numerics check in X76's three run directories; B, the first 512 decisions of S′-HONEST's registered re-score order, each row rebuilt from its kept log and refused unless it is the live row | — |
| `sf_check.py parity` | in one checkout, for P\* and the three finals: the strict load the live player does, then the raw player's path against the search's forward on both sets, and the policy's sharpness | `parity_pine46e3ddf8.json`, `parity_pin15136b61.json`, `parity_main.json` |
| `sf_check.py xver` | compares the per-position probabilities of two checkouts | `xver_151_e46.json`, `xver_151_main.json` |
| `sf_check.py search` | the live searcher's own `_search` on the first states of that re-score order, each from the carry its live game kept (`seeded`): P\* at `e46e3ddf8` against the banked records (`--identity`), P\* at `15136b616` on the fields that do not depend on the network (`--honest-only`), then P\* and each final at `15136b616` | `search_rows/*.jsonl.gz` |
| `search_stats.py` | departures, exclusions, CPU and value leads from those rows | `search_stats.json`, `search_stats.log` |
| `bank_stats.py` | S′-HONEST's banked searched decisions (P\*, pin `e46e3ddf8`): sharpness, the departure rate, and the rate re-scored at other penalty weights; it opens `search_decisions.jsonl` only | `bank_stats.log` |
| `power.py` | the review's power, staging and cost tables | `power.log` |

**Checkouts.** `e46e3ddf8` and `15136b616` were the agent's own detached worktrees, each bootstrapped with its own
Rust build and stamping the engine `port=f0fe71f6c54757b2/95;env=c0b7c649acfb48d8/130`; "main" is the main checkout
between `98f5de5ea` and `3deee472d`. The files: P\* `814823c5…91ed`; the finals as Z1's spec pins them
(`86382132…7b18`, `f9ca2dd0…2a9c`, `e1f7ba5c…735c`).

**Cost.** The offline search rows used 56 CPU-min in all; the parity runs about 1.4 CPU-h; two Rust builds.
