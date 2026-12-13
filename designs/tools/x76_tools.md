# `main.x76` — X76's round tools: the archive step, the round cross, the floor's reader

X76 (X74's three swap lineages carried up to EIGHT more rounds of +20M, 460M → 620M, as new fork runs) is registered
in [`../research_state/measurements/x76_swap_dose_2026-12-12/PREREG.md`](../research_state/measurements/x76_swap_dose_2026-12-12/PREREG.md).
This page maps §15's row "the archive step, the look's cross, the floor's reader" (GO condition G6; **built
2026-12-12**) and the three end crosses (§9). NOT built here: the probe at a seventh target (`src/main/x76/` holds
no probe module) and the slots step (§8.2); the window chain is not this package's.

**One code, three registrations.** The tools are X72's (`src/main/x72/`, [`x72_tools.md`](x72_tools.md)) under a
third parameter set, `main.x72.lineage_spec.LineageSpec` built from `main.x76.spec`'s tables; X74's
([`x74_tools.md`](x74_tools.md)) is the second, and that page is the pattern this one follows: the modules, the
commands, the exit codes and the caller's rules are X74's with `x76` for `x74`, except what this page says. Each
module in `src/main/x76/` is a thin entry point, so `python -m main.x76.<tool>` is ALWAYS X76's. **Nothing here
changes a number, a class or a rule of the registration**; the frozen `x76_rule.py` is never imported, and
`spec_test.py` pins every restated value to the registration's tables, the recorded round-1 argvs and dry runs, the
rule file (RUN) and the PREREG's literal strings.

## What differs from X74

| | X74 | X76 |
|---|---|---|
| lineages | seeds 7371..7373, `rb_x74_swapdose_s{seed}` | seeds 7381..7383, `rb_x76_swapdose_s{seed}` |
| round 0 | X72's round-4 archive copies | **X74's round-4 archive copies**, read through X74's own `finals.json` and record check, at the three sha256 `main.x76.spec.PARENTS` names |
| targets | 380,000,170 + 20M k | **460,000,170 + 20M k** (round 8: 620,000,170) |
| rounds (`LineageSpec.max_rounds`) | 1..4 | **1..8**; round 9 is refused by every tool (`round 9 is not one of 1..8`) |
| the round cross (`LineageSpec.cross_back`) | after EVERY round: round-k finals × round-(k−1) finals | **after every SECOND round** (k = 2, 4, 6, 8): round-k finals × **round-(k−2)** finals; round 2's columns are round 0 |
| the record check | the step, the pin, the lever, the parent, the typed seed and run name | the same, plus **`trunk_precision` `fp32`** in `model_config.json` and in `metadata.json`'s `cli_args` (`LineageSpec.trunk_precision`) |
| names | `x74_swap_dose`, `x74_round_h2h`, `x74_r<k>` | archive dir and label `x76_swap_dose`, family `x76_round_h2h`, request `x76_r<k>` |
| end crosses (`--end`) | `x72`, `swap`, `c0` | **`x74`** (the read finals × X74's round-4 finals), `swap`, `c0`; nothing beside the C0 one |

Unchanged, shared constants of `src/main/x72/`: the training pin `9e97cad5`, the play pin `333a73dd`, the lever
(`ent_coef` 0.0, `magnet_kl_coef` 0.05, `magnet_refresh_steps` 2,000,000), the four archived files, `finals.json`'s
schema, the cross's protocol (9 cells × 4,000 mirrored pairs, ONE look a work dir), the floor (0.2419 nats) and its
marks (round start + 5M, + 10M, + 15M, the end; round start = the previous round's target, 460,000,170 in round 1).

## What the window chain calls

`PYTHONPATH` = the checkout's `src`; `K` is the round (1..8); `L` is a LOOK round (2, 4, 6, 8).

```bash
python -m main.x76.finals verify --round 0          # X74's round-4 copies at the registered sha256
python -m main.x76.floor read --round K --mark 5M --out <J>/r<K>.floor_5M.json   # also 10M, 15M, end; --seed 738N
python -m main.x76.finals archive --round K         # after EVERY round's three launches pass, before the next launch
python -m main.x76.finals verify --round K
python -m main.x76.cross drive --round L --pin-dir <checkout at 333a73dd> --work-dir <W> --device cuda
python designs/research_state/measurements/x76_swap_dose_2026-12-12/x76_rule.py decide-round L <W>/h.json
```

After the STOP, `python -m main.x76.cross drive --end x74|swap|c0 --round K ...` as X74's three, K the read round.
§9 plays them only when K ≥ 4; **the tool does not check that** (it plans an end cross at any archived round), so
the post driver must.

## Rules a caller must know

- **An odd round has no cross.** `cross plan`, `drive` and `read` refuse it with exit 3 and one line, `X76 plays no
  cross after round K: a look is every 2 rounds`, before any final is read; `drive` refuses before it checks the pin
  checkout, and `read` refuses a work dir whose `shas.json` names an odd round. The archive step and the floor reader
  run after EVERY round: a cross of round L needs rounds L and L−2 archived and verified, and never reads round L−1.
- **The family's registered rule text is derived from the spec**: `… round-k finals x round-(k-2) finals, 9 cells x
  4,000 mirrored pairs, one look every 2 rounds; x76_rule.py decide-round`. X72's and X74's texts are byte for byte
  what their families were registered with (`round-(k-1)`, `one look a round`).
- **`--end x74 --round 2` plays nothing**: it IS round 2's cross (X76's first look, whose columns are round 0), read
  from request `x76_r2`. At every other read round, odd ones too, `--end x74` is its own cross (family
  `x76_end_x74_h2h`, request `x76_end_x74_r<K>`); `--end swap` and `--end c0` are played at every K. Under §9
  (K ≥ 4) the reuse never arises.
- **The trunk-precision check (§11's last VOID) is X76's alone.** X72's and X74's specs name no precision and their
  record checks do not read it (X74's "a recorded precision other than fp32" VOID stayed its chain's check). A fork
  or restart keeps its parent's recorded precision and every X76 launch types `--trunk-precision fp32`, so both
  fields hold `fp32` on a run of the registered shape; X74's twelve real archive copies do. `metadata.json` holds
  the precision only under `cli_args`, so that is the field read there.
- **Round 0 honours `$GEN3AI_ARCHIVE_DIR`** like X76's own copies; `--archive-root` moves only X76's.

## Verified by execution, and not

- **Executed on CPU, on the box's real files (read-only, 2026-12-12):** `main.x76.finals verify --round 0` passes
  on X74's round-4 archive copies (the three registered sha256, steps 460,088,622 / 460,062,308 / 460,062,946);
  `main.x76.floor read --round 1 --mark 5M` is NOT-READY (no run dir, exit 5); `main.x76.cross plan --round 1`
  refuses (no cross after round 1) and `--round 2` refuses (round 2 not archived), both exit 3. Under the shared
  code, `main.x74.finals verify --round 4` and `main.x72.finals verify --round 4` pass as before and X74's
  `--round 5` is still refused.
- **Tested on synthetic runs:** round 1's fork replayed stage by stage in the launcher's real write order
  (NOT-READY at every stage and mark); the restart shape; the floor's marks of round 8; the archive step for eight
  rounds; the round cross's plan for rounds 2, 4 and 8, its read, driver argv and the frozen rule on its `h.json`;
  the three end crosses at odd and even read rounds up to 8; X72's and X74's suites unchanged.
- **UNVERIFIED:** anything on `cuda` (no lease was held); every guard on a REAL X76 run (none exists: a false
  refusal is a HOLD, never a wrong read), the trunk-precision check among them (it was read on X74's real copies
  only); the floor on a live X76 fork; an end cross of X76 played at all.
