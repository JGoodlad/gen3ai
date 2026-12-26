# EXPLOSION: is the move forecast, and used, as often as it happens?

A light read of 2026-12-25 (scored by 2026-12-26). The finding is the ledger's entry; the tool is `src/main/insights/bank/` (`designs/tools/insights.md` §5).

- **Models:** the three nominated finals (X74 round 4, `rb_x74_swapdose_s7371` / `s7372` / `s7373`), run with the code of their training pin `9e97cad5`, on the CPU. E4 also reads BOUNDARY-1's three finals at `15136b61`.
- **Rows:** the same banked games; for people, every rated public log on disk (E1) and December's (E3). Nothing was played or trained.
- **Files:** the producers' output, unchanged. `VERDICT_RULE.md` is a copy with the remarks on the project owner's own games left out (marked where they stood) or reworded; no unit, bar or class was changed, and no such game was a row of this read.
- **Outside the repository:** rows, stored forwards and logs, in `~/gen3ai_archive/insights_bank_2026-12-25/explosion_2026-12-25/`; its `MANIFEST.sha256` lists every file and has sha256 `43d5fae13ecddb1423b020273e428f76c209bafc3ad8f0319494c10700328bb2`.

| file | what | sha256 |
|---|---|---|
| `VERDICT_RULE.md` | the rule and its three amendments, with the note on the ill-posed arm of E4 | `f64aa53695f01d4e4eaf97119f4688df2ccf2e1d91562f8327eaa1b919405fdc` (the original) |
| `result_e1.json` | how often our seats and people use it | `ebab998d52a7934385e0d2cfa38325f0dea6c2a785f58f928c1ba14c39605026` |
| `result_e3.json` | the forecast against people | `c51cfde3d78af70fd29c2f713e37521aac46efb1af910bf468afecb51dc51cec` |
| `result_e4.json` | the forecast by kind of move, X74 and BOUNDARY-1 finals. E2 is in the SET-BELIEF read's `result.json` (`forecast_against_belief`) | `6854ab57470e465e05c0f622cd4f305cab30badbbec583cc635e855bc6add3c4` |
