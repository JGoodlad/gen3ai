# SET-BELIEF: does the belief know which moves go together?

A light read of 2026-12-25 (scored by 2026-12-26). The finding is the ledger's entry; the tool is `src/main/insights/bank/` (`designs/tools/insights.md` §5).

- **Models:** the three nominated finals (X74 round 4, `rb_x74_swapdose_s7371` / `s7372` / `s7373`), run with the code of their training pin `9e97cad5`, on the CPU.
- **Rows:** own games: 7,763 banked evaluation games of the X74 runs at step >= 438M; public games: every rated Gen 3 OU log of 2026-12-01 to 12-25. Nothing was played or trained.
- **Files:** the producers' output, unchanged. `VERDICT_RULE.md` is a copy with the remarks on the project owner's own games left out (marked where they stood) or reworded; no unit, bar or class was changed, and no such game was a row of this read.
- **Outside the repository:** rows, stored forwards and logs, in `~/gen3ai_archive/insights_bank_2026-12-25/set_belief_2026-12-25/`; its `MANIFEST.sha256` lists every file and has sha256 `43d5fae13ecddb1423b020273e428f76c209bafc3ad8f0319494c10700328bb2`.

| file | what | sha256 |
|---|---|---|
| `VERDICT_RULE.md` | the rule, written before any forward, and its eight dated amendments | `f555f0743223d9ea85a3600009d05ea37b2d5579c7b3257bbb0711bddeefa2e6` (the original) |
| `fixed.json` | what was fixed from the index before any forward (species, named pairs) | `71feb3142d236581a734885ab660d3cd98f1b990057367561f29335012b17f97` |
| `result.json` | Stage A, own games: every number | `f2b1873e26a9ed09f3aa1096cce5b561102742f26122686ad572449a71d57462` |
| `tables.md` | Stage A as tables | `7487786746a77cb108b0e27f4b6ae22d573a1edc828745fb4f086fc35005b0f9` |
| `result_stage_b.json` | Stage B, public games and the ladder set table | `dfd6554fc2d84fd55409a38708391fc1952609f15389b5ec9d620a53446f3a64` |
| `result_stage_b_addenda.json` | Amendment 8: the network against the usage prior on unselected rows | `a078feea8bd3e2c05b2a53367d3ec92cad7db92ca9ab84070ac590b7349a6167` |
| `result_stage_b_extra.json` | a supplement to Stage B | `e2c2526142e142d5353f27fa814443e1a2dba09e43869f0e0aaca836ce2cd40a` |
