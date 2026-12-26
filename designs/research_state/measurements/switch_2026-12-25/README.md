# SWITCH: do people switch where the model would, and where it expects them to?

A light read of 2026-12-25 (scored by 2026-12-26). The finding is the ledger's entry; the tool is `src/main/insights/bank/` (`designs/tools/insights.md` §5).

- **Models:** the three nominated finals (X74 round 4, `rb_x74_swapdose_s7371` / `s7372` / `s7373`), run with the code of their training pin `9e97cad5`, on the CPU.
- **Rows:** people: every rated public log of 2026-12-01 to 12-25 (2,928 games); control: 919 past-self games through the same spectator view. Nothing was played or trained.
- **Files:** the producers' output, unchanged. `VERDICT_RULE.md` is a copy with the remarks on the project owner's own games left out (marked where they stood) or reworded; no unit, bar or class was changed, and no such game was a row of this read.
- **Outside the repository:** rows, stored forwards and logs, in `~/gen3ai_archive/insights_bank_2026-12-25/switch_2026-12-25/`; its `MANIFEST.sha256` lists every file and has sha256 `43d5fae13ecddb1423b020273e428f76c209bafc3ad8f0319494c10700328bb2`.

| file | what | sha256 |
|---|---|---|
| `VERDICT_RULE.md` | the rule; Amendment 1 (before any count) and Amendment 2 (after the score, decides nothing) | `6131bb4eb09e9537ca4fc4c90b9fe7bf28a31ac189b8fb935402dc3f885cfa0c` (the original) |
| `result_switch.json` | S1, S2 and every split | `2a0f273505e118877bd89f2d08af72e64cd988d26a4b24e785e19957add81de9` |
| `tables.md` | the same as tables | `002c1522b99c6bfbfcbccf09a37de088f52f25783bf398e27e93e14e71632f76` |
| `checks.json` | the log reader against real commands, requests and labels | `d31a5a5cf46b14109ca18b2cb526cbb18f6a09656b7412dd211d77e476349e64` |
| `result_switch_seat.json` | Amendment 2: the spectator seat against the model's real one | `2623fc69a4bcc345ff0178934adb4f863b9d830cd727ec9f705a3325cc0bafe2` |
