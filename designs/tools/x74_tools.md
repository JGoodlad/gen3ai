# `main.x74` — X74's tools: the round tools, the end crosses, the probe

X74 (X72's three swap lineages carried up to four more rounds, and the dose read against Kakuna) is registered in
[`../research_state/measurements/x74_swap_dose_2026-12-04/PREREG.md`](../research_state/measurements/x74_swap_dose_2026-12-04/PREREG.md).
This page maps three of its §15 rows: "the archive step, the round cross, the floor's reader" (GO condition G6;
**built 2026-12-04**), and the two that are needed only after the STOP, "the three end crosses" (§9) and "the probe
at a sixth target" (§10) (**built 2026-12-07**). Still NOT built as tools: the slots step (§8.2, done by hand) and
the window chain (the Training session's).

**One code, a parameter set a registration** (X72's, X74's, since 2026-12-12 X76's:
[`x76_tools.md`](x76_tools.md), and since 2026-12-18 X77's: [`x77_tools.md`](x77_tools.md)). The tools are X72's (`src/main/x72/`, [`x72_tools.md`](x72_tools.md)), run
under X74's parameter sets: `main.x72.lineage_spec.LineageSpec`, built from `main.x74.spec`'s tables, and
`main.x72.probe.ProbeSpec`, built from `main.x74.probe`'s. Each module in
`src/main/x74/` is a thin entry point, so `python -m main.x74.<tool>` is ALWAYS X74's and `python -m main.x72.<tool>`
always X72's: no flag selects the registration, so none can be left out. Each module's docstring in `src/main/x72/`
is the detail of record. **Nothing here changes a number, a class or a rule of the registration**; the frozen
`x74_rule.py` is never imported, and `spec_test.py`, `cross_end_test.py` and `probe_test.py` pin every restated
value to the PREREG's text, the recorded round-1 argvs and dry runs, the rule file (RUN) and X71's frozen rule.

| module | job (PREREG §) | what it hands on |
|---|---|---|
| `main.x74.spec` | X74's tables: seeds 7371..7373, runs `rb_x74_swapdose_s{seed}`, round 0 = X72's round-4 archive copies at §2's sha256, round 0's target 380,000,170, the archive dir `x74_swap_dose`, the cross's label | `x74_spec()` |
| `main.x74.finals` | the ARCHIVE COPIES of a round's three finals (§3): the copy step with `finals.json` (X72's schema, `x72_finals_v1`) and the sha256-and-record check every cross plays through | `~/gen3ai_archive/x74_swap_dose/finals/r<k>/<run>/` |
| `main.x74.cross` | the round cross (§5): round-k finals × round-(k−1) finals, 9 cells × 4,000 mirrored pairs, X70's protocol at the play pin `333a73dd`, family `x74_round_h2h`, request `x74_r<k>`, label `x74_swap_dose`, ONE look | `<work dir>/h.json`, the input of `x74_rule.py decide-round` |
| `main.x74.cross --end` | §9's THREE REPORTED end crosses at the read round K, same pin, protocol and cell rule: `x72` = the round-K finals × X72's round-4 finals (9 × 4,000); `swap` = × the three banked swap finals (9 × 4,000); `c0` = × the eight C0 finals (24 × 1,000) | `<work dir>/report.json`: the matrix and X70's `rect_stat` interval, no class; never an `h.json` |
| `main.x74.probe` | the exploitability probe at a SIXTH target (§10), tag `end` = lineage 7371's round-K archive copy: the two responders' launch card and dry run, X71's G6 record check, the read that pools X71's twelve banked cells and X72's three with three new ones | `<work dir>/x74_probe_verdict.json` |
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

## After the STOP (not in the chain)

`K` is the READ round the stop decision names (PREREG §6.3: `x74_rule.py decide-round`'s `next.read_round`; a stop
in round 4 reads 4 on `GAIN` or `FLAT` and 3 on `LOSS` or `ENT-FLOOR`). No tool here can see the decision: a wrong
`K` is two responders on the wrong target. When it is 0 nothing here runs.
One work dir each, outside every checkout; the crosses need the GPU lease, the probe's read is CPU.

```bash
A=~/gen3ai_archive/x74_swap_dose; PIN=/home/goodlad/dev/gen3ai-reads/ce3d_play_333a73dd
python -m main.x74.cross drive --end x72  --round K --pin-dir $PIN --work-dir $A/end_x72  --device cuda
python -m main.x74.cross drive --end swap --round K --pin-dir $PIN --work-dir $A/end_swap --device cuda
python -m main.x74.cross drive --end c0   --round K --pin-dir $PIN --work-dir $A/end_c0   --device cuda
python -m main.x74.probe card --round K [--dry-run]   # the two responders' launch lines; --dry-run RUNS each dry run
python -m main.x74.probe record-check --seed 7111     # also 7112: X71's G6, once the responder wrote its record
python -m main.x74.probe plan --round K               # the read's files, judged; nothing played
python -m main.x74.probe drive --round K --play-dir /home/goodlad/dev/gen3ai-reads/x71_play_62c4fe05 --work-dir $A/probe_read_r<K>
```

- **The three end crosses decide nothing.** Families `x74_end_x72_h2h` / `x74_end_swap_h2h` / `x74_end_c0_h2h`,
  requests `x74_end_<kind>_r<K>`, label `x74_swap_dose`; the statistic is X70's `rect_stat`, RUN from its frozen
  file, and the plan refuses unless that file reproduces X70's banked interval. `--end x72 --round 1` plays nothing
  (it IS round 1's cross, read from request `x74_r1`); `--end swap` is played at every K. X74's §9 registers no
  number beside the C0 cross, so its report's `beside` is `null` (X72's carries CE-3d's +3.97 pp).
- **The responders' argv is §10's block, token for token** (`probe_test.py` pins it to the PREREG and to X71's
  frozen rule): `--model <T> --exploiter <T> --no-self-play --trainee-teams <X71's five> --fork-lr 5.6e-05
  --fork-lr-freeze --behaviour-check warn --steps <T's step + 5,000,000> --checkpoint-every-steps 1000000 --device
  cuda --ent-coef 0.05 --magnet-kl-coef 0 --seed <7111|7112> --run-name rb_x35_x71_end_s<seed>`, T = the archive
  copy. The card puts X72's responders' launcher flags in front (`--restart-interval-hours 24 --pin-commit
  9e97cad5…`, from their records' `original_command`). §10 types no `--trunk-precision`: a fork keeps its parent's
  recorded precision, so the responders train with an **fp32** trunk (the dry run prints `trunk_precision 'fp32'
  (inherited)`), where the five banked targets' responders trained in bf16.
- **`card --dry-run` from an agent's shell exits 3** at exactly the launcher's two refusals of that shell (`cuda
  devices`: the card is hidden; `inherited nice`: nice 19), named on one line (`refused by: …`). Everything else
  resolves. The launch's own dry run is the same line from a nice-0 shell with the card visible (§16 item 7).
- **The read's three cells are played at X71's play commit `62c4fe05`**, the commit the fifteen banked cells were
  played at; `drive` HOLDs at any other. X71's twelve cells come from its record (each chunk re-hashed against its
  `SHA256SUMS`); X72's three are the `plat` cells of its committed verdict
  (`x72_swap_plateau_2026-11-25/record/probe_verdict.json`, pinned by sha256 in `main.x74.probe`), accepted only
  as the same game: X71's same twelve chunks, play commit, transport, regime, seed, counts and team files.
- **The statistic:** `D = L(end) − L(c0)`, the responder variance pooled over the SIX targets, multiplier
  t(0.975, 6) = 2.447, X71's classes with rule 8 at 0.05 pp, and `L(end) − L(plat)` reported without a class.
  The player's log lines say `[x72 probe]` (`probe_play.py` is shared and unchanged); the driver's say
  `[x74 probe]`.

| tool | exit codes |
|---|---|
| `cross drive --end` | the round cross's codes; 3 also when X70's rule file does not reproduce its banked interval; 6 = a cell missing or not exactly the cross's pairs (no statistic); 7 also when `--end x72 --round 1` finds round 1's cross unplayed |
| `probe card` | 0 printed (and, with `--dry-run`, every dry run exited 0); 3 the target does not verify, or a dry run refused |
| `probe record-check` | 0 the record holds the typed recipe; 3 a problem; 5 no record yet |
| `probe drive` | X71's driver's: 0 a verdict; 2 usage; 3 refused (a file or record is not the registered one; the player refused); 4 a cell's play failed (re-run resumes); 5 HOLD (the play checkout, the work dir, the lock); 6 `INCONCLUSIVE`; 8 a cell ran past its bound |

## Exit codes of the round tools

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
- **X72's and X74's crosses and probes cannot be mixed up:** a work dir planned by one is refused by the other's
  `read` (exit 3), every name X74 registers starts `x74_`, and X74's probe chunks are `end__<cell>.json` under
  schema `x74_probe_chunk_v1`.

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
- **The post-STOP tools, executed on CPU on the real files at K = 3 (2026-12-07, read-only):** the three end
  crosses' plans (9 / 9 / 24 cells; every row, X72 round-4, banked swap and C0 file at its registered sha256);
  `probe card --round 3 --dry-run` (both responders resolve as a FORK of lineage 7371's round-3 archive copy at
  440,026,906, +5,000,000, pin `9e97cad5`, fp32 inherited, **14.45 GiB of free disk REQUIRED each**, and stop at the
  shell's two refusals); `probe plan --round 3` verifies the target and all fifteen banked cells and refuses only
  for the two responders that do not exist yet. X72's own verdict is re-derived by the shared code field for field.
- **UNVERIFIED for the post-STOP tools:** an end cross played at all on X74's files (the play line is the round
  cross's with other names and counts, which X74's three rounds ran on the card); the probe's read on real `end`
  responders; the dry run from a nice-0 shell with the card visible.
