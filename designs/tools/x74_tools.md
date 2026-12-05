# `main.x74` — the tools that gate X74's first launch

X74 (X72's three swap lineages carried up to four more rounds, and the dose read against Kakuna) is registered in
[`../research_state/measurements/x74_swap_dose_2026-12-04/PREREG.md`](../research_state/measurements/x74_swap_dose_2026-12-04/PREREG.md).
Its §15 row "the archive step, the round cross, the floor's reader" is the unit this page maps, and its GO condition
G6 waits on it. **Built 2026-12-04.** The other §15 rows (the three end crosses, the probe at a sixth target, the
slots step, the window chain) are NOT built; they are needed only after the STOP, and the chain is the Training
session's.

**One code, two registrations.** The three tools are X72's (`src/main/x72/`, [`x72_tools.md`](x72_tools.md)), run
under X74's parameter set: `main.x72.lineage_spec.LineageSpec`, built from `main.x74.spec`'s tables. Each module in
`src/main/x74/` is a thin entry point, so `python -m main.x74.<tool>` is ALWAYS X74's and `python -m main.x72.<tool>`
always X72's: no flag selects the registration, so none can be left out. Each module's docstring in `src/main/x72/`
is the detail of record. **Nothing here changes a number, a class or a rule of the registration**; the frozen
`x74_rule.py` is never imported, and `spec_test.py` pins every restated value to the PREREG's text, the recorded
round-1 argvs and dry runs, and the rule file (RUN).

| module | job (PREREG §) | what it hands on |
|---|---|---|
| `main.x74.spec` | X74's tables: seeds 7371..7373, runs `rb_x74_swapdose_s{seed}`, round 0 = X72's round-4 archive copies at §2's sha256, round 0's target 380,000,170, the archive dir `x74_swap_dose`, the cross's label | `x74_spec()` |
| `main.x74.finals` | the ARCHIVE COPIES of a round's three finals (§3): the copy step with `finals.json` (X72's schema, `x72_finals_v1`) and the sha256-and-record check every cross plays through | `~/gen3ai_archive/x74_swap_dose/finals/r<k>/<run>/` |
| `main.x74.cross` | the round cross (§5): round-k finals × round-(k−1) finals, 9 cells × 4,000 mirrored pairs, X70's protocol at the play pin `333a73dd`, family `x74_round_h2h`, request `x74_r<k>`, label `x74_swap_dose`, ONE look. No `--end` (not built for X74) | `<work dir>/h.json`, the input of `x74_rule.py decide-round` |
| `main.x74.floor` | the entropy floor's reader (§7): the mean of a lineage's last 20 own entropy points at a mark (round start + 5M, + 10M, + 15M, and the round's end), against 0.2419 nats; the output carries the exact `x74_rule.py floor` command | a JSON read and an exit code |

## What the window chain calls

`PYTHONPATH` = the checkout's `src`; `K` is the round (1..4); one work dir a round's cross, never reused.

```bash
python -m main.x74.finals verify --round 0          # G2's archive half: X72's round-4 copies at §2's sha256
python -m main.x74.floor read --round K --mark 5M --out <J>/r<K>.floor_5M.json   # also 10M, 15M, end; --seed 737N
python -m main.x74.finals archive --round K         # after round K's three launches pass §11, BEFORE the next launch
python -m main.x74.finals verify --round K          # re-hash and re-judge the three copies
python -m main.x74.cross drive --round K --pin-dir <checkout at 333a73dd> --work-dir <W> --device cuda
python designs/research_state/measurements/x74_swap_dose_2026-12-04/x74_rule.py decide-round K <W>/h.json
```

| tool | exit codes |
|---|---|
| `finals` | 0 done; 3 refused (a file missing; a sha256 or a record that does not verify; round 0 not X72's archived round-4 file at §2's sha256; an archive that already holds other bytes) |
| `cross drive` | 0 read; 2 usage; 3 the plan or the family registration refused; 4 play failed (re-run resumes); 5 HOLD (the pin checkout does not verify, or the work dir already holds its ONE read); 6 `INCONCLUSIVE` (`h.json` carries an empty matrix, which the frozen rule answers `INCONCLUSIVE` / HOLD); 7 the rows name another venue, pin or seed |
| `floor read` | 0 no lineage under the floor; **10 FIRED**; 5 NOT-READY (the mark is not on disk yet; no run dir; the run dir has no `metadata.json` yet; an events file is still a `*.tmp`); 3 refused (fewer than 20 own points, an unreadable run or record, an unknown fork boundary, or no record / a `*.tmp` although rows already pass the mark); 2 usage |

## Rules a caller must know

- **Round 1 is a FORK, rounds 2..4 RESTART the same run** (PREREG §3). The archive step judges each run dir's OWN
  record before copying anything: the step in [target, target + 20M), `pin_history` only `9e97cad5`, the lever
  (`ent_coef` 0.0 in `metadata.json` and its `cli_args`, `magnet_kl_coef` 0.05 with `magnet_refresh_steps` 2,000,000),
  `lineage.fork_parent.sha256` = §2's sha256 (a restart keeps the fork's lineage block), and a typed `--seed` /
  `--run-name` that is the lineage's. What only the run dir shows (rc, newest checkpoint, K9(b), the launcher log's
  pin, the pool seed, `main.dose`, `magnet/refreshes`) is the chain's own §11 check.
- **Round 0 is read from X72's archive**, through X72's own `finals.json` and record check, at the sha256 X74's §2
  names. It honours `$GEN3AI_ARCHIVE_DIR` like X74's own copies; `--archive-root` moves only X74's.
- **The floor reader is read-only and safe on a live run.** It polls a FORK's dir from its first second: before
  the trainer's first save (no `metadata.json`) and while `tb_inherit` writes the inherited prefix as `<name>.tmp`,
  a mark is NOT-READY; only rows already past the mark make either state a refusal. No reader opens a `*.tmp`
  (`agents.training.tb_inherit.is_events_data_file`). Read the END after the launch has exited.
- **X72's and X74's crosses cannot be mixed up:** a work dir planned by one is refused by the other's `read`
  (exit 3), and every name X74 registers starts `x74_`.

## Verified by execution, and not

- **Executed on CPU, on the box's real files (read-only):** `main.x74.finals verify --round 0` passes on X72's
  round-4 archive copies (the three §2 sha256, steps 380,014,439 / 380,011,239 / 380,012,738);
  `main.x74.floor read --round 1 --mark 5M` is NOT-READY (no run dir); `main.x74.cross plan --round 1` refuses
  (round 1 not archived). X72 under the shared code: its round-1 cross re-read from the ledger re-derives
  `record/decide_r1.json` exactly (equal JSON) (`GAIN`, +2.0007 pp), its round-4 cross `GAIN` +1.5208 pp, and its floor
  at the round-1 and round-4 ends reads 0.4305 / 0.4287 / 0.4272 and 0.3803 / 0.3841 / 0.3777 nats.
- **Tested on synthetic runs:** round 1's fork replayed stage by stage in the launcher's real write order (real
  `tb_inherit` bytes, every `.tmp` renamed away between listing and open): NOT-READY at every stage and mark; the
  round-2 restart shape; the archive step for four rounds; the cross's plan, read, driver argv and both rules on its
  `h.json`; the frozen `x74_rule.py floor` on the reader's numbers.
- **UNVERIFIED:** anything on `cuda` (no lease was held); any guard on a REAL X74 run (none exists: a false refusal
  is a HOLD, never a wrong read); the floor on a live X74 fork.
