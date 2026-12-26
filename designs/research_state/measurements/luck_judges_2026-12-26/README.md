# The two judges' registered test (read once, 2026-12-26)

What `designs/tools/luck_judges.md` §5 cites. Bot games only: 40 banked P* against Kakuna games of
`sprime_honest_play_2026-11-06`'s raw arm (both seats), and 120 of Z3a's games of two from-scratch files against Kakuna
on the same 60 deals. Judge model: `x74_r4_s7371` (`final_model.zip`). CPU.

| file | made by |
|---|---|
| `result.json` | `python -m main.luck.judge_stats` on the two `judge_*` files, with the known-teams luck of the two `luck_*` files here and of `truth_0.jsonl`, `truth_1.jsonl` (hashes in `luck_tracker_validation_2026-12-25/raw.sha256`), `--roles roles.json` |
| `raw.sha256` | the hashes of the raw records, the list of games and the roles; they stay outside the repository, in `~/.cache/gen3ai/judges/test/` |

Registered 2026-12-25 19:59 -0800, before any game of the test was judged, on a branch that is not published. The
registered `luck_judges.md` has sha256 `8b74c13b9ba627a5af3f1d4646e3588fffe7d87a267abc8a116495aa9560af65`; the analysis
`judge_stats.py`, unchanged from then to the read, `bdde75cf609f30a3d22d8fd8e1ec93ffcc005281e5a409c0c4a119e125fa5595`.

`judge_stats.py` was edited twice after the read: CALIBRATED now also needs the interval's lower end at or below 1, as
the registered text says (the read's interval, 0.07 to 0.46, never reached 1), and one table's keys are sorted. Run on
the same records it gives every figure and verdict of `result.json` again; only that table's key order differs.
