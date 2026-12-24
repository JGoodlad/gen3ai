# `CLAUDE.md` archive — narrative lifted out of the rules files

Created **2026-09-07**, when the root `CLAUDE.md` — 2,644 lines, 206 KB, ~57k tokens loaded into
EVERY session — was cut to a constitution, a command card and a map. It stands at **396 lines
(36 KB, ~10k tokens)**.

**The rule applied** (from `designs/research_state/claude_md_census_2026-09-06.md` §0):

> A `CLAUDE.md` earns a line only if an agent that has NOT read it would do the work WRONG.

Four classes stayed in `CLAUDE.md` — a **RULE**, a **COMMAND/GATE**, a **MAP**, and a **HAZARD**
(with just enough evidence to be believed). Everything else — how we found out, what we measured,
which arm won, what the number was in August — is **NARRATIVE**, and lives here, where it is read
**on purpose** rather than **on every turn**.

| file | lifted from |
|---|---|
| `bridge_transport_history.md` | § In-process bridge transport (225 → 44 lines) |
| `checkargs_incidents.md` | § Will this command still launch? (188 → 57) |
| `model_versioning_history.md` | § Model Versioning (104 → 50) |
| `benchmark_measurements.md` | § Benchmarks (85 → 46) |
| `contention_measurements.md` | § Running beside a live training run (72 → 39) |
| `pythonpath_archaeology.md` | § The `export PYTHONPATH` prefix (67 → 40) |
| `file_size_paydown.md` | § The FILE-SIZE ratchet (50 → 30) |

**Added 2026-09-07 (second pass), from `designs/CLAUDE.md`** — 95 KB → 20 KB, the same rule applied
to the leaf every session that touches `designs/` loads:

| file | lifted from |
|---|---|
| `designs_version_map_config_version_ladder.md` | the **Code on main** state-table cell (21.7 KB in one cell) |
| `designs_version_map_ai_v9_stages_and_forward_designs.md` | the **ai_v9** state-table cell (20.8 KB in one cell) |
| `designs_version_map_state_table_2026-09-07.md` | the remaining long cells — the active run and its generation history, and the ai_v12 / ai_v10 / ai_v11 chapter cells |

**Added 2026-09-08 (third pass), from `src/rust_sim/CLAUDE.md`** — 2,659 → 791 lines, the same
rule applied to the leaf every session that touches the Rust port loads. The topic detail went to
`designs/rust_sim/`; only the passages that were **rewritten** rather than moved are archived here:

| file | lifted from |
|---|---|
| `rust_sim_leaf_history.md` | the passages the split restated as a rule / a command / a hazard |

**Added 2026-09-08 (fourth pass), from `src/agents/training/CLAUDE.md`** — 3,183 → 740 lines, the
same rule applied to the leaf every session that touches `src/agents/training/` loads:

| file | lifted from |
|---|---|
| `training_leaf_faint_attribution_history.md` | § Faint attribution in the trace (49 → 13 lines) |
| `training_leaf_deleted_subsystems_history.md` | § Latent-belief loss — DELETED (v75) and § V_pub — DELETED (v88) (35 → 8) |

**Added 2026-09-08 (fourth pass), from `src/main/prober/CLAUDE.md`** — 1,624 → 712 lines, the same
rule applied to the leaf every session that touches the prober loads:

| file | lifted from |
|---|---|
| `prober_leaf_history.md` | the Textual TUI's retirement and what was dropped with it, the TUI's model-tier keys, manual review mode, and two TUI-only gotchas (48 → 5 lines in the leaf) |

**Added 2026-09-08 (fifth pass), from `src/agents/model/CLAUDE.md`** — 1,279 → 453 lines, the same
rule applied to the leaf every session that touches `src/agents/model/` loads. Its topic detail went
to the new `designs/model/` tree; only the dated records came here:

| file | lifted from |
|---|---|
| `model_leaf_history.md` | § Phase module structure's SimSiam-deletion parenthetical, the two refactor-proof bundles (the op split + the 2026-08-23 class split), and the M1 ortho-init measurement (25 lines) |

**Added 2026-10-09 / 2026-10-10 — WHOLE-FILE snapshots** taken before a rewrite to the current world (owner,
2026-10-10: "clean up the docs fully with our current world"). Each is the leaf byte-for-byte as it stood,
under a three-line FROZEN header; the topic detail went to the leaf's `designs/<area>/` docs and the false
statements were deleted:

| file | snapshot of | size before → after |
|---|---|---|
| `root_CLAUDE_2026-10-09.md` | the root `CLAUDE.md`, before `d53ba5f0` | 71 KB → 31 KB |
| `designs_CLAUDE_2026-10-10.md` | `designs/CLAUDE.md` — its 2026-09-07 version-state table (a dead active run, the ai_v12 "live chapter") | 29.4 KB → 13.0 KB |
| `src_rust_sim_CLAUDE_2026-10-10.md` | `src/rust_sim/CLAUDE.md` — every section moved to a `designs/rust_sim/` topic doc's "Moved from the leaf (2026-10-10)" section (new: `fuzzers.md`, `move_census.md`) | 101.3 KB → 21.8 KB |
| `src_agents_training_CLAUDE_2026-10-10.md` | `src/agents/training/CLAUDE.md` — each section moved to its `designs/training/` topic doc (a "From the training leaf (moved 2026-10-10)" block, or the new `eval_rules.md` / `ridealong_heads.md`) | 133.7 KB → 26.1 KB |
| `src_agents_model_CLAUDE_2026-10-10.md` | `src/agents/model/CLAUDE.md` — each section moved to a `designs/model/` topic doc's "Moved from the leaf (2026-10-10)" section | 63.2 KB → 19.1 KB |
| `src_main_launcher_CLAUDE_2026-10-10.md` | `src/main/launcher/CLAUDE.md` — detail moved to the new `designs/launcher/` tree; removed as false: its poke-env stall guards in the flag table, the launcher's `:8001` default, a 60 s pinned-probe box (180 s in code), the stale 49-row arch-surface count | 91.8 KB → 14.8 KB |
| `src_main_prober_CLAUDE_2026-10-10.md` | `src/main/prober/CLAUDE.md` — each section moved to its `designs/prober/` topic doc ("From the prober leaf (moved 2026-10-10)"; new: `result_vocabulary.md`, `retention.md`) | 62.2 KB → 22.7 KB |
| `src_agents_observation_CLAUDE_2026-10-10.md` | `src/agents/observation/CLAUDE.md` — each section moved to the new `designs/observation/` tree (`per_block_reference.md`, `volatile_vocabulary.md`, `typing.md` + README) | 39.3 KB → 9.3 KB |
| `tools_CLAUDE_2026-10-10.md` | `tools/CLAUDE.md` — detail moved to the new `designs/tools/` tree; removed as false: "32 sample + 687 others" (72 + 647 now), "the downloaders key by sha256" (only `others`), four stale Rust function locations | 28.1 KB → 7.7 KB |
| `src_main_prober_web_CLAUDE_2026-10-10.md` | `src/main/prober/web/CLAUDE.md` — detail moved to the new `designs/prober/web_service.md`, `web_pages.md`, `web_tests.md` | 67.6 KB → 10.8 KB |
<!-- leaf rows: append below -->

**Added 2026-10-25 (the docs-health sweep): narrative lifted out of always-current docs**, verbatim and in original
order, when the freshness gate began to scan and byte-cap the seven `designs/<topic>/` trees (a tree doc is
capped at 120 KB) and the README sweep ran. The live doc keeps the rule and points here.

| file | lifted from |
|---|---|
| `rust_sim_port_build_log.md` | `designs/rust_sim/port_build_log.md` — the CLOSED rounds of the Rust port (535 KB; moved here whole, a log of closed rounds is history) |
| `rust_sim_readme_history.md` | `src/rust_sim/README.md` — the status blockquote, the layout tree, the fuzzer-mode prose and the golden-regeneration narrative (115 KB -> 14 KB) |
| `bridge_readme_history.md` | `src/utils/bridge/README.md` — deleted-road passages, incident narratives and Node-vs-Rust measurements (63 KB -> 17 KB) |
| `research_state_readme_history.md` | `designs/research_state/README.md` — the 2026-08-30 programme state, the August frontier table and the defect-genre specimens (62 KB -> 14 KB) |
| `training_compile_flags_history.md` | `designs/training/compile_flags.md` — the incident and measurement narratives of the compile chapter (245 KB -> 99 KB) |
| `training_compile_flags_history_2026-12-24.md` | `designs/training/compile_flags.md` — the second lift: the canary / gate incident narratives, measurement blow-by-blows and passages whose one home is now `learner_lifecycle.md` (120 KB -> 91 KB) |
| `training_eval_and_rating_history.md` | `designs/training/eval_and_rating.md` — dated measurements, Python-worker era text and superseded designs (166 KB -> 100 KB) |
| `training_cf_grounding_deleted_history.md` | `designs/training/cf_grounding.md` — the counterfactual-label stack deleted 2026-10-02 / 2026-10-08 (the live doc is now a tombstone) |

**Nothing here is current.** Every guard these incidents produced is live and described in
`CLAUDE.md`; this is the evidence behind them. Do not re-derive a plan from anything here without
checking the code first — an entry that outlives its own fix misleads every reader after it.

Related, from the same passes: `designs/training/` (the training leaf's topics), `designs/model/`
(the model leaf's topics), `designs/prober/` (the prober leaf's topics), `designs/rust_sim/` (the
port's topics; its closed coverage rounds are `rust_sim_port_build_log.md` here), and
`designs/research_state/memory_archive/` (retired agent memories).
