# `main.x73` — the tools X73's registration owes

X73 (ENT-STACK: the swap on Segment B's three plateau candidates, paired by parent) is registered in
[`../research_state/measurements/ent_stack_2026-11-28/PREREG.md`](../research_state/measurements/ent_stack_2026-11-28/PREREG.md);
its §14 lists tool paths as "NOT built" and its GO condition G6 waits on three of them. This page is the map of the
ones that now exist, in `src/main/x73/`. Each module's docstring is the detail of record (what it refuses, every
file it writes). **None of them changes a number, a class or a rule of the registration.** The frozen rule file
`x73_rule.py` is never edited: the tables a tool needs are restated and pinned to the frozen files by test, and the
arithmetic (`floor`, `cell_var`, the z multiplier) is RUN from the frozen file, never restated.

| module | job (PREREG §) | what it hands on |
|---|---|---|
| `main.x73.forks` | the parents and the forks (§2, §3): each parent read from its Segment B marker and its final re-hashed against it; each fork's OWN RECORD judged against §9 | a verified parent / fork, or a refusal (a HOLD) |
| `main.x73.guards` | §9's VOID list on ONE finished fork: finished, K9(b), the pin, the parent, the pool seed, the lever, the record, the dose | `<guards dir>/<run>.guards.json`: every guard `PASS` / `VOID`, and the sha256 of the final that was judged |
| `main.x73.floor` | the entropy floor's reader (§7): the mean of a fork's last 20 own entropy points at a mark, the marks counted from the PARENT's step, against 0.2419 nats | a JSON read and an exit code |
| `main.x73.cross` | the paired cross (§5.1): plan, load step, driver, reader. Each parent's swap fork × its own unchanged fork, 3 cells × 16,000 mirrored pairs, X70's protocol at the play pin `15136b61`, ONE look | `<work dir>/d.json`, the input of `x73_rule.py decide` |
| `main.x73.cross --reported` | §5.3's REPORTED cross, after the deciding one: each fork × its own parent, 6 cells × 2,000 pairs | `<work dir>/report.json`: each lead and the second estimate of D with its game-noise interval, no class; never a `d.json` |

## What the window chain calls

Set `PYTHONPATH` to the checkout's `src` first. `S` is a fork's seed (7351, 7361, 7352, 7362, 7353, 7363, the
launch order); `J` is the chain's own job directory; `P` is a checkout at the play pin.

```bash
python -m main.x73.forks parents                     # G2 and before EACH launch: the markers, each parent's sha256
python -m main.x73.forks argv --seed S               # §4.1's launcher argv for that fork, one token a line
python -m main.x73.floor read --seed S --mark 5M --out J/S.floor_5M.json     # also 10M, 15M, end (swap forks)
python -m main.x73.guards fork --seed S --launcher-log J/S.launcher.log --rc <the launcher's exit code> \
    --dry-run J/S.dryrun.txt --out J/guards/<run>.guards.json                # after each launch; exit 3 = a HOLD
python -m main.x73.cross load-check --pin-dir P --seed 7351                  # after the FIRST swap fork (§4.2 item 2)
python -m main.x73.cross drive --pin-dir P --work-dir <W> --guards-dir J/guards --device cuda    # after the sixth
python designs/research_state/measurements/ent_stack_2026-11-28/x73_rule.py decide <W>/d.json
python -m main.x73.cross drive --reported --pin-dir P --work-dir <W2> --guards-dir J/guards --device cuda
```

| tool | exit codes |
|---|---|
| `forks parents` / `verify` / `argv` | 0 done; 3 refused (a marker missing or malformed, a parent whose final no longer hashes to its marker, a fork whose record is not the registered one) |
| `floor read` | 0 every named fork read, no swap fork under the floor; **10 FIRED**; 5 NOT-READY (the mark is not on disk yet, or fewer than 20 own points lie before it: a HOLD at that mark); 3 refused (a parent that does not verify, a fork step that is not the parent's); 2 usage |
| `guards fork` | 0 no guard is VOID; **3 a VOID (a HOLD)**, also when the parent no longer verifies; 2 usage (the launcher log or the dry run is missing: a missing chain record is never a pass) |
| `cross drive` | X70's driver's: 0 read; 2 usage; 3 the plan or the family registration refused; 4 play failed (re-run resumes); 5 HOLD (the pin checkout does not verify, a file does not load at the pin, the work dir already holds its ONE read, the reported cross before the deciding one); 6 `INCONCLUSIVE` (a cell missing, not OK, or not exactly its pairs: the frozen rule answers `INCONCLUSIVE`); 7 the rows name another venue, pin or seed |
| `cross load-check` | 0 every file loads; 5 a file does not load (a HOLD); 3 a fork or parent does not verify |

## Rules a caller must know

- **The chain supplies three records a guard read cannot find by itself:** the launcher's log of that launch, its
  exit code, and the transcript of the `--dry-run` taken before it (§13 step 2; its role line is §9's "wrong
  parent" check).
- **K9(b) on a fork is judged by the X35 kit's reader** (`main.x35.batch.k9b_read`, the function behind
  `python -m main.x35.kit k9b --run-dir`), which cuts at the fork step. `main.b1.look check-run` is not a fork's
  judge: it addresses a BOUNDARY-1 arm's run by arm and seed, wants a FRESH lineage and a pin entry from step 0,
  and answers `ok: false` (exit 3) on any fork. The guard reader adds two things the kit's read lacks: the full
  child log must exist, and its non-finite FATAL line is looked for in every rotation.
- **The cross plays only cleared forks.** A registered plan needs `--guards-dir`: each fork's guard record must say
  no guard is VOID and name the sha256 of the final now on disk. One refusal names every problem of every fork.
  A relaunch or a dropped parent is a dated amendment (§9), never a tool option.
- **The cross needs the GPU lease** on `--device cuda` (it runs under `scripts/ops/gpu_lock.sh`). The play carries
  NO run bound, because the first batch compiles the eval graphs cold (BOUNDARY-1's 720 s bound killed exactly
  that); never put a `timeout` around it. The driver gives the play a `TORCHINDUCTOR_CACHE_DIR` of its own
  (`<work dir>/inductor_cache`) unless the caller exported one.
- **The load step runs first**, on the CPU, on the pin's own loader: a final the pin cannot load is a HOLD before
  a family is registered. `load-check` runs it alone, so the first swap final (a config with the magnet on and a
  sidecar beside it, which no banked file at this pin has) can be tried hours before the cross.
- **The floor's marks start at the parent final's own step** (300,029,717 for `rb_b1c_s5101`), not at the leg
  level; the fork's lineage record must name that step. Only swap forks are compared; an unchanged fork is read
  and reported with `judged: false`. The floor and its comparison are `x73_rule.py floor`'s, run from the file.
- **`d.json` always holds one entry a parent.** A cell that is missing, not OK or not exactly 16,000 pairs has
  `ok: false`; a reason that is not one cell's (a cell outside the plan) sets every `ok` false.
- **The reported cross's request name `x73_fork_vs_parent` is this tool's:** the registration names only its
  family. Its interval is game noise only: z(0.95) × sqrt(2 × cell variance / 3), ±1.06 pp at 2,000 pairs.
- **A rehearsal is never a result.** `cross drive --rehearsal-pairs N` needs no guard records, has its own family
  and request, and writes its scores where the rule does not read them.
- **An argv beyond §4.1's is REPORTED, never refused** (`reported.argv_differs` in the guard record): §9 lists no
  such VOID. The pair's target, the seed and the run name are guarded.

## Verified by execution, and not

- **Executed on CPU, 2026-12-01:** `forks parents` on the three real markers (all three finals hash to their
  markers; targets 320,000,000). The load step at the play pin on the three real parent finals. Both K9(b) readers
  on `rb_b1c_s5101` and on a stand-in fork built from its real 250M to 300M rows: both judge the same 507 own rows
  PASS; only the kit's exit is 0. The guard reader's parsers on a REAL finished swap fork with its chain's real
  launcher log and dry run (X72 round 1, lineage 7341: finished, K9(b), pool seed, banner, 10 refreshes and dose
  read PASS; the pin and the run hash read VOID, as they must for a fork at another pin), and the unchanged arm's
  parsers on `rb_b1c_s5101`'s 300M leg at the X73 pin (finished, pin, lever, dose PASS). The floor reader on that
  X72 fork: its END statistic equals X72's own recorded one to the last digit. The paired cross and the reported
  cross end to end at two pairs a cell on the CPU at the play pin, on stand-in forks built from real checkpoints.
- **UNVERIFIED:** any cross on `cuda` (no lease was held), so the cold compile's length and the 16,000-pair cell's
  wall time are not measured; a REAL swap final loading at the pin (the load step is what checks it); every guard
  on a real X73 fork (none exists: a false refusal is a HOLD, never a wrong read); that `15136b61` prints the
  banner line verbatim (§4.3 says so too).
- **Not built here:** the window chain (§13; the Training session's), a paired-by-parent `b1_kakuna` contrast (§8).
