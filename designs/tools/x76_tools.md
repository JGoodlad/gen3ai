# `main.x76` — X76's tools: the round tools, the end crosses, the probe, the slots step

X76 (X74's three swap lineages carried up to EIGHT more rounds of +20M, 460M → 620M, as new fork runs) is registered
in [`../research_state/measurements/x76_swap_dose_2026-12-12/PREREG.md`](../research_state/measurements/x76_swap_dose_2026-12-12/PREREG.md).
This page maps §15's row "the archive step, the look's cross, the floor's reader" (GO condition G6; **built
2026-12-12**), the three end crosses (§9), and the two rows needed only after the STOP: "the probe at a seventh
target" (§10) and "the slots step" (§8.2) (**both built 2026-12-15**). NOT built here: the post-STOP driver of §16
step 7 (the end crosses, the responders and the slots step are run from the commands below); the window chain is not
this package's.

**One code, a parameter set a registration** (X77's is the fourth: [`x77_tools.md`](x77_tools.md)). The tools are
X72's (`src/main/x72/`, [`x72_tools.md`](x72_tools.md)) under a
third parameter set, `main.x72.lineage_spec.LineageSpec` built from `main.x76.spec`'s tables (the probe:
`main.x72.probe.ProbeSpec`, built from `main.x76.probe`'s); X74's ([`x74_tools.md`](x74_tools.md)) is the second,
and that page is the pattern this one follows: the modules, the commands, the exit codes and the caller's rules are
X74's with `x76` for `x74`, except what this page says. Each module in `src/main/x76/` is a thin entry point, so
`python -m main.x76.<tool>` is ALWAYS X76's; `main.x76.slots` holds the slots step's code (X72's, X74's and X75's
slots were filled by hand under their amendments), since 2026-12-18 parameterised by registration: X76's parameter
set is its default and `main.x77.slots` runs the same code under X77's ([`x77_tools.md`](x77_tools.md)). **Nothing here changes a number, a class or a rule of the registration**;
the frozen `x76_rule.py` is never imported, and `spec_test.py`, `probe_test.py` and `slots_test.py` pin every
restated value to the registration's tables, the recorded round-1 argvs and dry runs, the rule file (RUN), the
registered read spec and the PREREG's literal strings.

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
| the slots step (§8.2) | by hand, under Amendment 2 | **`main.x76.slots fill` / `mark`**: six slots (`prev_s738N` = round K − 1, `end_s738N` = round K), `slots_K<K>.json`, the marker line |
| the probe (`main.x76.probe`) | a SIXTH target `end` = lineage 7371's read final; banked: X71's twelve cells and X72's three; t(0.975, 6) = 2.447; `L(end) − L(plat)` reported; any read round but 0 | a **SEVENTH** target **`end2`** = lineage 7381's round-K archive copy, responders `rb_x35_x71_end2_s7111` / `s7112`; banked: X71's twelve, X72's three AND X74's three (`end`); **t(0.975, 7) = 2.365**; `L(end2) − L(end)` reported; **read rounds 4..8 only**; verdict `x76_probe_verdict.json` |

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

After the STOP, K the READ round the stop record names (`next.read_round`); §9, §10 and §16 step 7 play all of it
only when K ≥ 4:

```bash
python -m main.x76.cross drive --end x74|swap|c0 --round K ...   # as X74's three; on the card
python -m main.x76.probe card --round K [--dry-run]              # the two responders' launch lines; --dry-run RUNS each dry run
python -m main.x76.probe record-check --seed 7111                # also 7112: X71's G6, once the responder wrote its record
python -m main.x76.probe plan --round K                          # the read's files, judged; nothing played
python -m main.x76.probe drive --round K --play-dir /home/goodlad/dev/gen3ai-reads/x71_play_62c4fe05 --work-dir <W>
# §8.2, off the card. <stop record> = the journal's decide_r<k>.json, or floor_stop_r<k>.json after an ENT-FLOOR stop
python -m main.x76.slots fill --decision <stop record> [--dry-run]   # verify six archive copies, copy, hash, stage slots_K<K>.json
#   the orchestrator commits the dated amendment with slots_K<K>.json beside the PREREG, after the chain's end line
python -m main.x76.slots mark --decision <stop record> --amendment <that commit> [--dry-run]   # the marker line, once
python designs/research_state/measurements/x76_swap_dose_2026-12-12/x76_rule.py verdict <record.json> <the probe's class | NOT-READ> <the committed slots_K<K>.json>
```

**The end crosses do not check K ≥ 4** (the tool plans one at any archived round), so the caller must; **the probe
does**: `probe card`, `argv`, `plan` and `drive` refuse a round below 4 (exit 3).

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
- **The probe is X74's with a seventh target** (its commands, exit codes, launcher flags, the `card --dry-run`
  behaviour from an agent's shell and the play commit `62c4fe05` are [`x74_tools.md`](x74_tools.md)'s). What is
  X76's: the tag `end2`, lineage 7381, the work dir's `x76_probe_*` schemas and `end2__<cell>.json` chunks, and the
  banked cells. **The banked cells are a chain** (`ProbeSpec.upstream`, walked by `main.x72.probe.banked`): X71's
  twelve from its record, X72's three (`plat`) from its committed verdict as X74's probe pinned it, X74's three
  (`end`) from ITS committed verdict (`x74_swap_dose_2026-12-04/record/probe_verdict.json`, sha256 pinned in
  `main.x76.probe`), accepted only as the same game: X74's verdict must have pooled exactly the fifteen cells this
  checkout verifies, from the same X72 verdict, at the same play commit, transport, regime, seed, counts and team
  files. Any link that no longer verifies is a refusal (exit 3), never a read on fewer targets.
- **A read round below 4 has no probe** (§10, §16 step 7; `x76_rule.MIN_READ_ROUND`): `ProbeSpec.min_round` = 4, so
  `card`, `argv`, `plan` and `drive` refuse rounds 1..3 even when they are archived. After an `ENT-FLOOR` stop the
  read round can be odd (5, 7): its target is that round's archive copy. The verdict's class is the second argument
  of `x76_rule.py verdict` (`NOT-READ` while no verdict exists).
- **Nothing binds the probe's `--round` to the stop record** (X74's design, unchanged): the caller types K. After a
  `DOSE-HARM` stop at look k the read round is k − 2 while rounds up to k are archived, so a wrong `--round` would
  class a final that is not the read final. **Before the class is typed into `x76_rule.py verdict`, check that
  `x76_probe_verdict.json`'s `round` is the amendment's `slots_K<K>.json`'s `read_round` and its
  `plan.target_sha256` is that file's `end_s7381`.** One work dir a read round: a work dir that already holds a
  verdict answers with that verdict whatever `--round` a later `drive` names.
- **The slots step takes K from the chain's stop record, not from a typed K.** `slots fill` and `slots mark` read
  `--decision`: `x76_rule.py decide-round` / `floor-stop`'s output under the chain's own journal name
  (`decide_r<k>.json`, or `floor_stop_r<k>.json` for an `ENT-FLOOR` stop; another name is refused), and refuse
  anything that is not a STOP the rule can write (the arm label, the round and the read round must agree as
  `next_action` gives them: `PLATEAU-AT-REACH` reads k, `DOSE-HARM` k − 2, `NOT-AT-PLATEAU-AT-CAP` 8, `ENT-FLOOR`
  k − 1) or whose read round is below 4. The tool cannot see where the file came from: passing the JOURNAL's file
  (`~/.claude/jobs/x35/x76/`) is the caller's rule, and a chain abandoned without a STOP record (§8.1) is outside
  the tool. `fill` then re-verifies the archive copies of rounds K − 1 and K (every file against `finals.json`, then
  the record check), copies `final_model.zip`, `model_config.json` and `metadata.json` into each of the six slots
  under `<gen3ai archive>/x76_swap_dose/kakuna_slots/` (hashed in the copy and after; file times kept, as the
  hand copies were), and writes there **`slots_K<K>.json`**, byte for byte the file §8.2 has committed beside the
  PREREG, and `amendment_K<K>.md`, the amendment's FACTS (the arm label, K, the six archive paths, steps and
  sha256, each `finals.json`'s sha256); the amendment's prose is its author's.
- **`slots mark` writes the marker ONCE**: `X76 KAKUNA SLOTS VERIFIED round=<K> amendment=<full sha>` in
  `kakuna_slots/SLOTS_VERIFIED`, only when the staged slots file is the stop record's read round's, the commit is on
  `main`, is the commit that ADDS `slots_K<K>.json` (its parent carries none; a later commit is refused) equal (as
  JSON) to what the archive copies hash to now, its `PREREG.md` names all six sha256, `main` still carries that
  file, and every slot file still hashes equal to its archive copy. "On main" is the LOCAL `main` branch of the
  checkout the tool runs from: run it from main after the ship's push. **It cannot see whether a chain is still
  live**: committing the amendment only after the end line of every chain that checks the registration dir stays
  the committer's rule (§8.2, §16 step 9).
- **The slots step writes only under the slots root**: a root inside ANY git checkout (the registration dir with
  it), `models/` or the finals archive is refused, and the registered slots root takes its files only from the
  registered finals archive (`--archive-root` elsewhere is for a scratch `--slots-root`). It never overwrites a slot
  file with other bytes and refuses on ANY mismatch (exit 3, every problem named): an archive copy, a slot holding
  other bytes or another file, a slot dir or file that is a symbolic link, a slots file of another read round, a
  marker of another round or commit. Both commands may be re-run (the same bytes are left as they are; after a
  hard kill the refusal names the `.<file>.tmp-<pid>` to remove first); `--dry-run` runs every check and creates
  nothing. Exit codes: 0 done, 2 usage, 3 refused (an unreadable or unwritable path too). The check of the PLAYED
  slot files against the amendment stays `x76_rule.py verdict`'s own.
- **The responders' precision is not checked.** §10 types no `--trunk-precision` (a fork keeps its parent's, so they
  train under fp32) and registers no check of it: the record check is X71's G6 (the typed recipe), as X74's was. The
  launch's dry run prints the inherited precision.

## Verified by execution, and not

- **The probe, executed on CPU on the real records (read-only, 2026-12-15, X76 in round 4):** the banked chain
  verifies end to end (X71's twelve chunks against its `SHA256SUMS`, X72's and X74's verdicts at their pinned
  sha256: eighteen cells, six targets), and the shared code re-derives X74's verdict of record from its own cells
  (D −2.00 pp [−5.34, +1.34], `NOT-MORE-BY-BAR`; `probe_test.py` holds both on the committed files);
  `probe card --round 3` refuses (below 4) and `--round 4` refuses (round 4 not archived yet), both exit 3.
- **The probe, tested on synthetic runs:** the statistic against X71's frozen `classify` asked about seven targets
  (600 seeded cell sets, every class), rule 8, the pooled variance over seven; every way X74's or X72's verdict
  stops verifying; the plan, the driver (resume, another commit, another registration's chunk, a rehearsal), the
  card and the CLI at read rounds 4 and 5; rounds 0..3 and 9 refused; a changed X71 record refused through both
  links; X74's and X72's probe suites unchanged.
- **The slots step, executed on the real files (read-only, `--dry-run` only, 2026-12-15):** the live chain's
  `decide_r2.json` is refused as a `CONTINUE`; a K = 4 stop record (the rule's own `floor-stop 5` output, in a
  scratch dir) verifies round 3's three real archive copies and refuses only for round 4, not archived yet; `mark`
  refuses with no slots file. Nothing was written under the archive.
- **The slots step, tested on synthetic archives and a scratch git repository:** the stop record against the
  frozen rule's `next_action` for every (round, outcome, floor) and against its CLI's output; the fill at K = 4, 5,
  6 and 8, whose slots file and files the frozen rule's own `slot_problems` accepts (and refuses under another K);
  every mismatch above, each writing nothing; a file torn under the copy, at its source, or after it is in place;
  the marker against the read's own settled rule (`main.reads.models.settled_final`: WAITING before the line,
  settled after) and the read's copy step on a filled slot; a commit off main, before or after the amendment's,
  without the file, with another file, a PREREG that omits a sha256, a `main` that moved, a stop record of another
  read round.
- **UNVERIFIED for the slots step:** a fill on real round ≥ 4 copies and a mark against a real amendment commit
  (neither exists before the STOP); the chain's real STOP record (a file of the same CLI, read here only as round
  2's `CONTINUE`).
- **UNVERIFIED for the probe:** `card --dry-run` on a real X76 target (none of round ≥ 4 exists; X74's needed
  14.45 GiB of free disk for each responder); the read on real `end2` responders; anything on `cuda`.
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
