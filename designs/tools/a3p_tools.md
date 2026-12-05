# `main.a3p` — the read-side tools X35-A3′'s registration owes

A3′ (three P\* + 20M forks against nine banked exploiters, decided by the change in what a fresh responder LEARNS)
is registered in §15 (Amendment 1) of
[`../research_state/measurements/x35_a3_main_exploiters_2026-11-16/PREREG.md`](../research_state/measurements/x35_a3_main_exploiters_2026-11-16/PREREG.md);
its §15.12 items 3 and 4 list the read's pieces as owed, and its §16 (Amendment 2) holds two rulings on how §15 is
read. **The read was run once, on 2026-12-04 and 2026-12-05: `NO-FALL`** (the PREREG's §17; its record is
`a3prime/read/` beside the PREREG). This page is the map of the tools that produced it: the rule
file beside the PREREG and `src/main/a3p/`. The launch side (the kit arms, the chain items) is `main.x35.a3p`. Each
module's docstring is the detail of record (what it refuses, every file it writes). **None of them changes a number,
a class or a rule of the registration.** The statistic and the classes live in ONE place, the rule file: no module
restates them, each RUNS them from the file.

| piece | job (PREREG §) | what it hands on |
|---|---|---|
| `a3prime/a3p_rule.py` (beside the PREREG) | the rule (§15.4–§15.6): the learned gap, E′ with its 90 % interval and the 0.05 pp bands, the control-responded check, G-F at 95 %, the four classes; `self-check`; `decide <read.json>` | a verdict for one read; its self-check log |
| `main.a3p.units` | the six targets (the three A3′ finals, C0's finals s3501–s3503), each judged by its own record: a C0 final by the registered list's sha256 and step, an A3′ final by §15.9's record rows and its fork lineage | a verified final, or a refusal that names every problem |
| `main.a3p.eprime` | E′'s driver (§15.4): the plan, the eleven new cells at X71's play commit `62c4fe05`, X71's banked C0 s3501 `k0` cell reused by hash, lanes | `<work dir>/eprime.json`: the rule's `units`, E′ and the REPORTED E_raw and Δk0, X71's banked C0 unit beside it, each fork's dose row with §15.9's `LR-MOVED` label |
| `main.a3p.gf` | G-F's cells file, load step, driver and reader (§15.5): the three A3′ finals × the eight C0 finals, 24 cells × 1,000 mirrored pairs at the play pin `333a73dd`, ONE look | `<work dir>/cells_plan.json` (the cells file) and `<work dir>/gf.json`: the rule's `gf_h_pp` with the rule's own FAIL / HOLDS |
| `main.a3p.decide` | the verdict's verb (§15.6): ties the two files together, carries the labels and the declared VOIDs, runs the rule's `decide` from the file | one verdict JSON, written once |

## What the read calls

Set `PYTHONPATH` to the checkout's `src` first. `P62` is a checkout at X71's play commit with the Rust eval core
built; `P33` is a checkout at the play pin `333a73dd`; `W1`, `W2` are work dirs outside every checkout and `models/`.
None of this is in the window chain (§15.13 item 8: the chain plays no game and runs no read).

```bash
# as soon as the FIRST fork ends: do the two play commits load an A3′ final? (§15.11 leaves both UNVERIFIED)
python -m main.a3p.gf load-check --pin-dir P33 --seed 3501
python -m main.a3p.eprime drive --play-dir P62 --work-dir <scratch> --rehearsal-games 1 --target a3ps3501 --k0-only

# once the third fork's arm-end checks pass (§15.8 item 3): G-F, on the card (needs the GPU lease) or the CPU
python -m main.a3p.gf drive --pin-dir P33 --work-dir W2 --device cuda

# once the sixth responder's pass: E′'s 64,000 games on the CPU, ONE serial drive (≈ 6.2 h), then the read
python -m main.a3p.eprime drive --play-dir P62 --work-dir W1 --max-chunk-s 14400   # plays every cell, reads

# the class, written ONCE
python -m main.a3p.decide W1/eprime.json W2/gf.json --out <verdict.json> \
    [--void "<which unit, why>"] [--lr-moved 3502] [--lr-not-moved 3503]
```

| tool | exit codes |
|---|---|
| `decide` | 0 a class; **6 `INCONCLUSIVE`**; 5 `--out` exists (the verdict is written once); 2 usage, or the two files are not one read, or a fork's rate is unknown and not ruled (nothing written) |
| `a3p_rule.py self-check` | 0 OK; 1 a mismatch |
| `eprime drive` | X71's driver's: 0 the read is written and every unit is readable (or a lane's share is banked, or a rehearsal ended); 2 usage; 3 refused (a file or record is not the registered one; the player refused); 4 a cell's play failed (re-run resumes); 5 HOLD (the play checkout, the work dir, a lock: a lane still playing); 6 the read is written with an unreadable unit (the rule answers `INCONCLUSIVE`); 8 a cell ran past its bound or banked nothing |
| `eprime plan` | 0 the plan is printed; 3 refused; 2 usage |
| `gf drive` | X70's driver's: 0 read; 2 usage (also `--accept-incomplete` before any hold); 3 the plan or the family registration refused; 4 play failed (re-run resumes); 5 HOLD (the pin checkout does not verify, a file does not load at the pin, the work dir already holds its ONE read, **or a planned batch has no row: re-run to resume, nothing was read**); 6 `INCONCLUSIVE` (a cell not OK, over 1,000 pairs or with a voided pair; with `--accept-incomplete`, a cell missing or short: `gf.json` carries an empty matrix); 7 the rows name another venue, pin or seed |
| `gf read` | `drive`'s 0, 2, 5, 6 and 7 for the read alone |
| `gf load-check` | 0 every file loads; 5 a file does not load (a HOLD); 3 a fork or a C0 final does not verify |

## Rules a caller must know

- **The readers judge a run's RECORD, never its launch.** A fork must be at or past 300,000,170, a FORK of
  `rb_x26_s2601` @280,000,170 by sha256 at its own seed, with `ent_coef` 0.05, `magnet_kl_coef` 0, 10 epochs,
  effective batch 65,536 and no pin but `9e97cad5`. A responder must be a finished fork of its target's final (path,
  step, sha256) trained against it alone, +5,000,000, on the five offense teams, at `ent_coef` 0.05, no magnet, the
  frozen rate 5.6e-05, seed 7113, no pin but `9e97cad5`. **What only the launch shows is the window chain's arm-end
  check and is NOT re-read here** (§15.9: the banner, a VOID line, the first table rows, the launcher's exit code,
  K9(b)): an unrepaired VOID is declared with `decide --void`.
- **`decide` refuses two files that are not one read:** a G-F read whose rows are not the three A3′ finals the E′
  read played, or whose first three columns are not its C0 targets (a fork re-run between the two reads), by
  sha256.
- **`LR-MOVED` travels by itself.** The E′ read runs `main.dose` on each fork and lists under `lr_moved` the seeds
  whose `lr_median` is off C0's registered 1.005e-04 by more than 10 %; `decide` carries them as the label. A fork
  whose record states no rate is listed under `lr_unknown`, and `decide` refuses until the caller rules it with
  `--lr-moved SEED` or `--lr-not-moved SEED` (which also overrules a listed seed).
- **E′'s cells are played at X71's play commit**, not at G-F's play pin: the two differ in game code, and X71's
  banked cell and the eleven new ones must be one game. The driver HOLDs at any other commit. The player is the
  by-path one X72's probe built (`src/main/x72/probe_play.py`), which X72's build checked against X71's banked
  cells game for game. Cells run on the CPU (the Rust eval core), nice 19 on the agent cores, each under
  `scripts/ops/mem_cap.sh --max-run-s` (never an outer `timeout`). The driver's `OMP_NUM_THREADS=1` does not bind
  the forward (the meter sets four threads itself).
- **X71's banked C0 s3501 `k0` cell is reused by hash, never replayed:** X71's twelve chunks are re-verified
  against its `SHA256SUMS`, the chunk must name C0 s3501's registered sha256 as both sides, and the plan and the
  read carry the chunk's own sha256.
- **Lanes work since the player's fix (T70), and three of them buy about 1.6× one cell at a time, not 3×.**
  `--lane I/N` plays lane I's share of the eleven cells (balanced by games: 24,000 / 20,000 / 20,000 at N = 3) and
  writes no read. One lane count a work dir. The reading `drive` HOLDs while a lane holds the work dir's lock, and no
  lane starts under a reading driver. **What went wrong in the read (2026-12-05):** three lanes did not finish one
  `k0` cell in 18,000 s (alone a `k0` cell took 2,630–2,881 s) and banked nothing. The meter plays its forward on
  four OpenMP threads whatever `OMP_NUM_THREADS` says, and libgomp's default makes an idle thread spin: three cells
  were twelve always-runnable threads on the six agent CPUs, with 99 % of a player's CPU inside libgomp's barrier
  waits. The player now sets `OMP_WAIT_POLICY=passive` before torch loads; four cells (3,200 games) were byte for
  byte the chunks played with spinning threads. **Measured the same day** on 1,000-game `k0` rehearsal cells (agent
  cores, a training run live, one run each): alone 418 s (before the fix 365 s at 06:22, 474 s at 15:07); two at
  once 573–599 s each; three at once 736–766 s each (before the fix: none in 1,800 s). That is 2.4, 3.3 and 3.9
  games a second: the agent cores are three physical cores and a cell wants more than one. A fourth lane buys
  nothing (200-game cells: three at once 226–252 s each, four at once 307–337 s each). With ONE forward thread (a
  scratch player, not shipped; six cells, 3,600 games, the same bytes as four threads) three at once took
  516–543 s each, 5.5 games a second: the lever a later read's own registration can take, since it changes the
  recorded compute.
- **G-F needs the GPU lease** on `--device cuda` (it runs under `scripts/ops/gpu_lock.sh`), carries NO run bound
  (the first batch compiles the eval graphs cold) and has a `TORCHINDUCTOR_CACHE_DIR` of its own. One venue for
  the whole cross (§15.5): a cross started on one device is refused on the other.
- **Both drivers write their read once.** A second `drive` on a finished work dir plays nothing; `gf read`
  re-derives G-F from the ledger without a game.
- **G-F never reads a cross with a batch still to play.** While a planned cell's rows hold fewer pairs than
  planned, `gf drive` and `gf read` exit 5, write only `incomplete_hold.json`, and leave the look unspent: run
  `drive` again (recorded batches are skipped). If a re-run still cannot complete the cross, `--accept-incomplete`
  reads it as it stands (`INCONCLUSIVE`, §15.6's "a cell missing"). The flag is refused (exit 2) in a work dir with
  no earlier hold, and `drive` plays once more before it reads.
- **A rehearsal is never a result.** `eprime drive --rehearsal-games N` writes counts to `rehearsal.json` and no
  `eprime.json` (and does not reuse X71's cell); `gf drive --rehearsal-pairs N` has its own family and request and
  writes `gf.json` with an EMPTY `h_pp`, which the rule answers `INCONCLUSIVE`. The rule also answers
  `INCONCLUSIVE` on any cell whose `attempted` is not the registered 8,000 / 4,000.
- **Names the registration leaves open, chosen by the build:** G-F's family `x35_a3p_gf_h2h`, its request
  `x35_a3p_forks_vs_c0` and its label `x35_a3p`; the read files `eprime.json` and `gf.json`.

## Readings of §15 the rule had to choose

Each is the reading closest to the text, moves no registered number, and is listed in the rule file's docstring
and in the build note beside the PREREG (`a3prime/BUILD_NOTE_READ_2026-12-01.md`):

1. the variance floor is the constant 0.9375 pp², not 2500 / finished of each cell;
2. a cell whose `attempted` is not the registered count is `INCONCLUSIVE`;
3. a `near_boundary` end on E′ means EITHER end (a lower end within 0.05 pp of 0 leaves the label undecided);
   **ruled so by the orchestrator, PREREG §16.2**;
4. a missing G-F and a control that did not respond are `INCONCLUSIVE` whatever E′ reads; a G-F that FAILs beside
   a `NO-FALL` is reported and does not change the class;
5. the REPORTED E_raw and Δk0 are floored at their own cell's binomial variance (2500 / 4000 and 2500 / 8000).

**G-F reads a cell only at exactly 1,000 completed pairs with no voided pair** (ruled, PREREG §16.1). The play
tool at the pin never voids a pair (a failed batch records nothing and is replayed whole; a 250-turn game is a
DRAW), so a cell holds 0, 500 or 1,000 pairs and the exact count is §15.6's "missing or > 25 % unfinished". A row
with a voided pair cannot come from the registered tool and makes G-F `INCONCLUSIVE`.

## Verified by execution, and not

- **Executed on CPU, 2026-12-01:** the rule's `self-check` (X71's banked C0 learned gap, +5.66 pp, from X71's
  cells; `rect_stat` and `welch` equal to A3's frozen rule on CE-3d's banked 3 × 8). Both plans against the real
  archive: each refuses and names the three missing forks and the six missing responders. The load step at
  `333a73dd` on real C0 finals. E′ end to end at X71's play commit as a REHEARSAL
  on stand-ins built in a scratch dir from real banked checkpoints (three A1 forks of P\* as the A3′ finals, six of
  X71's real responders re-pointed at the six targets): twelve cells, 90 games, counts only and no read; two lanes
  and then the reading driver on four cells (the reading driver HOLDs, exit 5, while a lane plays); the load step
  alone on one stand-in final. G-F end to end on the CPU at `333a73dd`: `load-check` on nine files, then the
  driver's load step on eleven, 24 cells × 2 pairs into a scratch ledger, a rehearsal `gf.json` with an empty
  `h_pp`, and a second `drive` that HOLDs (exit 5). The fork record guard refused the stand-ins as first built (a
  recorded `f4b25238` pin). The play tool at `333a73dd` with one game removed from a batch's log: exit 1, no row
  for the batch, and the re-run replays it whole at the same seed (`a3prime/gf_void_check_2026-12-01.txt`).
- **Executed for the read, 2026-12-04 and 2026-12-05** (ledger 2026-12-05 · *X35-A3′ ENDS `NO-FALL`*): the three
  real forks and six real responders passed every record guard; the real finals loaded at `62c4fe05` and at
  `333a73dd`; G-F on `cuda` took 23 min for its 48,000 games, cold compile included; E′'s eleven cells banked on
  their first attempt in one serial drive of 6.2 h; `decide` wrote the verdict once.
- **A rehearsal's games are a PREFIX of the real cell's.** `--rehearsal-games N` plays the same seed, teams and
  deals as the read, so its counts are the real cell's first games: a rehearsal on a REAL target shows part of the
  read (the 2026-12-05 blinding disclosure). Rehearse on a stand-in, or never look at a rehearsal's counts.
- **UNVERIFIED:** a ledger claim voided while its batch plays (read at the pin, not executed: `play-many` drops the
  batch and exits 0, which the HOLD on a planned batch with no row is for; the HOLD itself is tested with a
  recorded runner).
- **Not built here:** the window chain (§15.13; the Training session's); §15.5's REPORTED item 3 (the in-run
  series, the mastery events) and the end entropy of item 5 (read by hand for the ledger entry, from
  `eval_results.jsonl` and `main.ops.tb_read`); the PFSP weights and the optional item 6 (not produced).
