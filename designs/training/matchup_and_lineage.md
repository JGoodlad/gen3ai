# Training — matchup, run-spec resolution and lineage

Moved verbatim out of `src/agents/training/CLAUDE.md` on **2026-09-08**, in the second pass of the
topic split (that leaf was 3,183 lines / 264 KB, loaded in full for any session touching the
training package). Each section below is unchanged, including its dated measurements.

`src/agents/training/CLAUDE.md` keeps the heading and a short summary of each, and points here.
**This file is the owner of the detail.**

---

## MatchupSpec — the declared matchup (`matchup_spec.py`)

**The ONE explicit declaration of what a run's battles look like** (design:
`designs/ai_v8/design_matchup_config.md`, P0 built). One week produced four independent failures with a
shared root — *the matchup a run plays is assembled implicitly across seams that nothing forces to
agree*: the eval worker rebuilt its own default teams (specialists measured OOD), the env's single
`team=` fed BOTH sides (the training mirror), training/eval play modes drifted (stochastic
noise-farming), and the launcher's exit summary resolved "Last model" to a global-glob golden. The spec
makes the matchup EXPLICIT: built ONCE in `train_rl_agent` (`MatchupSpec.from_args(args)`), then
CONSUMED — never re-derived — by the consumers (the `plan.json` pattern).

- **`TeamSource`** — where one side's teams come from; its `build(all_teams, sample_teams)` is the ONLY
  constructor of that side's `Gen3Teambuilder` (the env factory no longer assembles builders inline).
  Kinds: `pool` (opponent default), `default_biased` (trainee default — full pool + 10% sample-team
  bias, `DEFAULT_TRAINEE_BIAS_PROB`), `pinned` (`--trainee-team`), `pin_multi` (`--trainee-teams` — a
  SMALL FIXED SET sampled uniformly, the z-near multi-team exploiter / 1-vs-3-team A/B; `pin_str`
  mirrors `pin_strs[0]` so single-team consumers keep working, and unlike a single pin z_arch VARIES
  across the set), `pin_biased` (the future
  `--trainee-team-prob` shape — supported, no CLI yet). Each is byte-parity with the legacy
  construction (pinned by `matchup_spec_test.py`). **The two sides are independent BY CONSTRUCTION**
  (`trainee_teams` / `opponent_teams` → the env's `team=` / `opponent_team=`; the Python `Gen3Env` that took them was deleted in U3) — the mirror-bug class is
  structurally closed.
  A source may also carry a **team MIX** (`TeamSource.mix`, a `TeamMix`; `--team-mix`, `gen3_team_mix_v1`):
  the side's builder draws a uniform team of a verified corpus tier with probability `share` BEFORE its usual
  draw. `to_dict()` carries a `mix` block (the corpus `ident()` + the share) ONLY when one is declared, so the
  spec hash of every run without the flag is unchanged (pinned: `7cdbc69447` flagless, `fb823b7177` with
  `--self-play` = X26's record; `src/agents/training/team_mix_test.py`). `eval_trainee_teams` is the trainee
  source WITHOUT the mix (`TeamSource.without_mix`): eval stays on the pool. Detail:
  `designs/training/team_curriculum.md` "The team mix".
- **`PlayMode`** — how the frozen-NN opponents select actions (greedy | stochastic@temp, schedule
  fixed | anneal | ratchet). Descriptive in P0 — the executors (the sampler temperature, the anneal/ratchet
  callbacks; `RLPlayer`'s was deleted in T27 P6) already exist; the spec records the intent so echo/provenance say what a metric was
  measured under. `eval_opponent_play` defaults greedy; `eval_trainee_teams` defaults to
  `trainee_teams` (**the eval-OOD fix made structural**: eval pilots what training pilots) — except a
  `--team-mix`, which eval never pilots (a mix arm and its no-mix control evaluate on the same pool).
- **Provenance** — `to_dict()` (pin fingerprints via sha1, not full text) + `spec_hash()` (a 10-hex
  **measurement-regime tag**: two runs/eras with different hashes are NOT metric-comparable) are
  stamped into `metadata.json` beside `cli_args` (`_matchup_spec` / `_matchup_spec_hash`).
- **Startup echo** — `summary_lines()` emits a `🧭 [MATCHUP <hash>]` block to the launcher Events
  panel: trainee teams, opponent teams + mix, exploiter target + play mode, eval regime — one glance
  at what the run actually plays.
- **The realized-matchup fuzz** (`poke_env_gaps/matchup_realized_fuzz_test.py`, bridge, no server) was
  the mirror-catcher — DELETED with the Python env core (U3), so nothing now drives the real construction path over battles to catch a mirror; the Rust env core's team plumbing is `rust_rollout/teams.py` (UNVERIFIED as an equivalent catcher). It drove the REAL construction path (spec → builders →
  `Gen3Env(team=, opponent_team=)` → bridge) over real battles and asserted per episode that the
  trainee fields EXACTLY the declared pin, the opponent does NOT (the mirror signature), and opponent
  rosters VARY across episodes. P1+ (not built): controllers keyed on eval play modes, per-row regime
  tags, per-opponent team pools.

### Matchup provenance (what a run trained/evaled against — the diligence layer)

Four self-describing records, all metadata-only + additive (old readers unaffected), closing the
"a row/trace/checkpoint can't say what regime produced it" gap the OOD-eval era exposed:

- **`eval_results.jsonl` rows carry `matchup_hash` + `externals`** (`append_eval_result_row`):
  each append-only ladder row is stamped with the run's CURRENT declared-matchup hash (rows from
  different regimes/eras are distinguishable IN-FILE, not by dates), and the per-cycle vs-target
  record (`{ext label: {win_rate, counts}}` — e.g. the exploiter VERDICT) now survives in the
  jsonl instead of only the overwritten `latest_eval` + TensorBoard. Externals stay OUT of `bots`
  (the ELO fit's ladder is untouched).
- **`metadata.json:matchup_history`** (append-only, maintained by `save_model_snapshot` from the
  `cli_args` stamp): one `{hash, spec, recorded_at}` entry per ERA — a resume that changes the
  declared matchup appends a new era instead of silently overwriting the old one (cli_args keeps
  only the latest). Saves without cli_args (the periodic-checkpoint path) preserve it.
- **The MATCHUP-DRIFT guard** (`main.train.matchup_setup`, warn-not-fatal): a `--model` launch whose
  declared matchup hash ≠ the checkpoint's recorded one emits a loud `⚠️ [MATCHUP DRIFT]` + the
  field-level diff (`matchup_spec.describe_drift`) — a mid-run curriculum change is legitimate,
  doing it SILENTLY is not. The headline (`matchup_drift_header`) says **RESTART** when `--model` is
  the run's own checkpoint and **FORK of <parent>** otherwise: a fork is compared against its
  PARENT's matchup and is expected to differ (every exploiter fork of a self-play parent does).
  Launcher restarts forward flags verbatim → never fire it.
- **`eval_manifest.json` records the eval REGIME**: `matchup_hash`, `trainee_team_sha` (the pin
  the trainee piloted; None = pool), `opponent_pins` ({ext label: sha} for a fold-back-pinned
  opponent; a LIST of per-team shas for a MULTI-team one, every pin it is measured on —
  `eval_launch.opponent_pins_of`; before 2026-09-30 only the first pin was recorded AND measured,
  F-LH-13) — a trace dir is self-describing about HOW its numbers were measured.
- **Checkpoint sidecars + `snapshot_history` entries carry `matchup_hash`** (via
  `record_checkpoint` → `_build_snapshot_entry`, like the `latest_eval` stamp) — each checkpoint
  is self-describing about what it was training against as of its save, robust to later eras.

Readers: `snapshot._read_matchup_hash(model_dir)` (current era) /
`snapshot.read_recorded_matchup(model_path)` (the drift guard's input). Tests:
`snapshot_test.py::test_matchup_*`/`test_eval_row_*`/`test_checkpoint_sidecar_*`,
`matchup_spec_test.py::test_describe_drift_*`, `eval_callback_test.py::test_eval_manifest_records_the_regime`.

## WHICH FILE a run spec names — the ruling, and why it changed

> The rungs table and the DISAGREEMENT rule stay in `src/agents/training/CLAUDE.md`.

**A bare run directory resolves to the run's LAST SNAPSHOT, not to `best_model/best_model.zip`.**
Owner ruling, 2026-09-06, verbatim: *"I would either prefer us do best against target or just do the
last snapshot. I feel like best against target will always have a nuance that we need to keep track
of, whereas the last one is probably what our metrics would measure anyway."*

**WHY IT CHANGED.** `best_model/best_model.zip` is exported on **BOT win rate** — an opponent set
with nothing to do with what a teacher is wanted FOR. Ledger 2026-09-06 (probe H8,
*exploiter off-slice competence*) measured the consequence: for 2 of 8 unfunded R5F teachers
(`ai_v9_94_R5F02`, `ai_v9_98_R5F06`) the exported file was a **~0.93M-step exploiter rather than the
~2.93M final**, so "the teacher" a fold distilled from was neither the last snapshot nor the best
against its target — and **nothing recorded which file was used**. It made `teacher_distance`'s
UNF budget covariate (3.07M) heterogeneous (≈2.43M mean) on the very axis it had found
rank-indistinguishable from D_off. Every meter this programme banks scores a run at its END, so the
last snapshot is what the metrics already measure.

### Every consumer goes through the ONE choke point

`agents.training.fixed_opponent_pool.resolve_model_ref(path, step=None)` → a `ResolvedModel`
(`zip_path`, `config_path`, `run_base`, `run_dir`, `rung`, `rule`, `num_timesteps`). The flags it
serves: **`--stable-opponents`** and **`--exploiter`** (via `resolve_stable_opponents`)
(`--exploiter-ladder`, `--distill-teacher`, `--distill-anchor-parent`, `--win-prob-pbrs-source` and
`--warmstart-consensus` were the others until they were deleted). `run_spec_test.py` holds the census that fails, naming the file and its flags, when one
of them stops.

**`_resolve_zip_and_config(path, step)` is a FROZEN 3-tuple wrapper over it** — the offline probe
scripts under `designs/research_state/measurements/arch_transfer_2026-09-05/`
(`content_locality_v2`, `exploiter_competence`) import it by name to reproduce exactly the call
`model_build.py` once made for a teacher. **They measured the OLD rule's files, by design, and stay as
records of it.** New call sites that want the rung or the step should call `resolve_model_ref`.

### Provenance — a run records which file each model reference loaded

* `metadata.json`'s **`lineage`** block: every model reference (`fork_parent`, each entry of
  `teachers`, `exploiter_target`) carries `resolved_file`, `resolved_num_timesteps`,
  `resolution_rung` and `resolution_rule`. `python -m main.lineage <run>` prints them.
* **Startup lines**: `🐴 [STABLE]` and `🥊 [EXPLOITER]` emit the resolved file, its step and the rung
  per opponent (`FixedOpponentEntry.provenance()`). (The `🧪 [DISTILL]` per-teacher line went with the
  fold.)

🚨 **EVERY TEACHER LOADED BEFORE 2026-09-06 WENT THROUGH THE OLD RULE** (`best_model` first, then
`final_model.zip`, then `<run>/best_model.zip`) and recorded nothing about it. A pre-change run's
teacher identity is therefore **not recoverable from its metadata**, and `main.lineage` says
`resolved file not recorded (pre gen3_last_snapshot_resolution_v1)` rather than re-resolving it
under today's rule — a current answer presented as history is worse than no answer. A reference
this change DID try and fail to resolve records `unresolved`, so the two are distinguishable.

**NOT VERSIONED.** This changes which FILE a run loads, never a weight shape, so it is absent from
`ModelVersion.check_compatible` / `arch_signature` by design, and no checkpoint on disk becomes
incompatible with it. Gates: `agents/training/fixed_opponent_pool_test.py` (each rung, both
disagreement directions, the explicit-form passthroughs, the frozen 3-tuple, the entry's
provenance), `agents/training/run_spec_test.py` (the choke-point + consumer census),
`agents/training/lineage_test.py` (the recorded fields and the legacy message).

## LINEAGE — who forked whom (`lineage.py`, `python -m main.lineage`)

**Every exploiter, fold, funding fork and dose arm is a fork of some parent, and every comparison
the ledger makes is a claim about that graph.** Until `gen3_run_lineage_v1` that graph was
recoverable only by REGEXing `--model` out of `metadata.json`'s recorded `original_command` —
brittle in the obvious ways (a renamed flag, a quoted path, a `--model=X` spelling) and silent in
the worst one: **a failed parse reads exactly like a fresh run.** `metadata.json` now states the
answer instead of implying it.

**The block** — one top-level `lineage` key, written ONCE at fork creation:

```
lineage: {schema, role, fork_step, recorded_at,
          fork_parent: {path, resolved_path, run_dir, run_name, git_hash, arch_signature,
                        model_config_version, num_timesteps, sha256, created_at} | null,
          teachers: [ …same shape… ], exploiter_target: {…} | null,
          ancestry: [ {run_name, run_dir, git_hash, arch_signature, fork_step, role,
                       model_path, source} … ],
          ancestry_stop: {at, reason},
          pool_seeded_from: {…},                       # a sibling key, when the fork auto-seeded its pool
          diagnostic_fork: {schema, reason, date, parent_model,
                            parent_spec: {label, canonical, hash, levers},
                            child_spec: {label, canonical, hash, levers}}}   # the DIAGNOSTIC-FORK consent
```

**`diagnostic_fork` — the DIAGNOSTIC-FORK consent (`main.train.diagnostic_fork`,
`designs/endstate/design_information_levers.md` §6).** `--oracle-reveal` is resume-immutable; a FORK may change it from
its parent's recorded spec only under `--diagnostic-fork-consent "<reason>"`, and the decision (made before the run
directory exists, on the ONE fork predicate `is_same_run_checkpoint`) is stamped here, once, as a sibling key: the
reason, the date, the parent checkpoint and both specs' `InfoReveal.record()` blocks. Refused: a same-run resume that
flips the spec (consent or not), the consent with no spec change (meaningless — except on a restart of a run whose own
block already records one), and a fork INTO a run the baselines registry names. `agents.training.lineage
.diagnostic_fork_stamps(run_dir)` returns the run's own stamp and every ANCESTOR's (a plain fork of a consented run is a
diagnostic lineage too); `main.lineage` prints a `🧪 DIAGNOSTIC FORK` line per stamp, `main.sidecar_audit` likewise,
and `main.baselines set` REFUSES a run that carries one (`check` reports one already registered), so a diagnostic
lineage can never become the `production` entry `--arch production` resolves from.

`role` is `fresh` / `fork` / `fold` / `exploiter` (`--exploiter`, which wins
— a double-sided exploiter is an exploiter that also distilled, and its TARGET is what identifies
it). **`fold` and the `teachers` list are HISTORICAL**: `--distill-teacher` was deleted (deletion pass L3,
2026-10-02), so nothing new writes them, but `agents.training.lineage` still derives them from an OLD
run's recorded command, and `main.lineage` still prints them for those runs. `ancestry` is walked through each parent's OWN block, nearest ancestor first, bounded and
cycle-safe on realpaths; `ancestry_stop` says where the chain went dark and why, because *"the
chain ends at a fresh root"* and *"the parent directory is gone"* are different facts a bare list
conflates.

🚨 **IMMUTABILITY is the whole feature, and it reuses `original_command`'s mechanism verbatim**:
`save_model_snapshot` reads the existing value first and the existing value always wins. A launcher
run restarts every few hours and an idempotent FORK has its `--model` swapped to the fork's OWN
latest checkpoint on each relaunch (`launcher.checkpoint.resolve_fork_resume_model`), so a block
re-derived on a restart would silently re-point the recorded parent at the DRIFTED student — the
exact failure the (deleted) distill-anchor callback had a module of prose defending against. Belt and braces:
`build_lineage` also returns `None` on a same-run restart, decided by
**`main.train.fork_lr.is_same_run_checkpoint`, IMPORTED rather than re-derived** (a second
predicate for the same question is a second answer waiting to disagree; a nested run dir that is not
`checkpoints/` is deliberately a FORK there — `<run>/warmstart/…` was the case until P11 deleted the
consensus warm start; the seam captures `args.model` as parsed).

**The FRESH form is explicit** (`fork_parent: null, role: "fresh", ancestry: []`) — "no block" and
"no parent" are different facts and only one of them is a measurement.

**THE ACCESSOR is the API** — `agents.training.lineage.fork_parent(run_dir) -> ForkParent | None`
and `.ancestry(run_dir)`. It returns the recorded block's parent when there is one and otherwise
DERIVES it from `original_command`, printing
`[lineage] WARNING: derived from original_command (legacy run, pre-lineage)` to stderr.
`ForkParent.derived` says which, so a legacy guess is never mistaken for a recorded fact. Every run
on disk today is legacy, so the derive path is not a corner case — but it lives in exactly ONE
place, marked as legacy, instead of in each consumer.

**The CLI** is `python -m main.lineage <run>…` (torch-free and model-free, so it reads a run whose
architecture drifted past current code — which is most of `models/`). It prints the tree with each
node's `git_hash` / `arch_signature` / `role` / `fork_step`, plus the run's teachers and target, and
**flags a broken link**: a parent run directory that is gone, a parent checkpoint whose sha256 no
longer matches the file on disk, and an `arch_signature` that CHANGED across a link (a fork cannot
have loaded a differently-shaped parent, so the recorded parent is wrong). `--json` for scripts;
exit 1 when anything is flagged. `--backfill` derives a block for a LEGACY run and writes it marked
`"derived": true` — **dry-run unless `--apply`**, and it REFUSES a run that already records one,
because a backfill that overwrote a recorded parent with a re-parsed guess would defeat the point of
recording it.

🚨 **RECORDED and DERIVED are INDEPENDENT, and the CLI's header line states both.** A `--backfill`
block is on disk *and* was REGEXed out of `original_command`, so it prints
`[recorded ⚠ DERIVED from original_command]` — a recorded GUESS, not a lesser kind of recording. A
run with no block but a parseable command prints `[⚠ DERIVED from original_command]`; a DERIVED
ANCESTOR is a third fact, marked `⚠ derived` on its own node. Each row carries `derived_self` (this
run's lineage was derived), `parent_derived` (the parent REFERENCE it names carries the flag) and
`derived`, their union; more than one run also prints a summary counting each. **Until 2026-09-07
the flag was computed from the parent alone**, so a block whose derivation concluded `fresh` — no
parent, hence no parent-side signal — read `derived: false` while its metadata said the opposite:
**47 runs invisible to the marker, and an archive count of 115 against the census's 162**
(`designs/research_state/measurements/tech_debt_census_2026-09-07/lineage_review.md` defect 1).

**The seam is two lines.** `run_io._run_lineage(args, model_dir, model_path=…, fork_step=…)` is the
one place that knows which argparse fields carry the parent, teachers and target; `model_build`
builds the block once per path and passes it to every `save_model_snapshot` call. All the work is in
`agents/training/lineage.py`, which is torch-free and reads a checkpoint's `num_timesteps` out of
the SB3 zip's plain-JSON `data` member via `zipfile` — never by loading the model.

Tests: `lineage_test.py` (41) — the fork block incl. the sha256 and the zip/filename step read; the
same-run restart building nothing and the recorded block surviving a restart byte-for-byte against
a DIFFERENT offered parent; the fresh null form; ancestry over two recorded levels, a legacy stop,
a missing directory, a CYCLE and the depth limit; the accessor's recorded-vs-derived split and its
warning; the three integrity checks; the CLI on a synthetic tree; backfill's dry-run, apply and
refusal; and the seam pins (both build paths ask for it, every save carries it, the pre-warm-start
capture, and `dose` staying current while `lineage` stays immutable).

### A FORK INHERITS ITS PARENT'S CURVES (`tb_inherit.py`, `gen3_tb_inherit_v1`)

**Bookkeeping over two facts this tree already had, not a new mechanism.** (1) TensorBoard merges
every `events.out.tfevents.*` in ONE run directory into one series per tag, ordered by step — not a
claim: `ai_v8_03_zarch_control_0718` carries **29** event files (one per launcher restart) in a
single `tb/` and renders as one curve. (2) A fork's global step CONTINUES the parent's
(`reset_num_timesteps=False`), measured on that same run — its `tb/` opens at step **148,401,356**,
precisely the `fork_step` its `lineage` block records. So the parent's curve occupies `[0, fork_step]`
and the fork's occupies `[fork_step, …]`: two halves of one line, apart only because they live in two
directories. `<fork>/tb/` now also gets a TRUNCATED copy of the parent's scalar events at steps
**≤ `fork_step`**, and the fork's TensorBoard reads from step 0.

**TRUNCATION is not optional.** The parent usually trained PAST the fork (`ai_v8_01` reached 170.6M
having been forked at 148.4M); copying its tail would draw parent-only progress inside the fork's own
step range, where it reads as the fork's.

**FORK-OF-A-FORK composes for free.** The parent's `tb/` already holds its own inherited prefix, so
reading the parent's WHOLE directory and truncating again yields grandparent `[0, parent_fork_step]`
+ parent `[parent_fork_step, fork_step]`. One rule per link.

🚨 **THE VALUE FORM IS PART OF THE COPY, AND GETTING IT WRONG IS INVISIBLE.** A TB scalar has two
on-disk spellings — the classic `simple_value` field and a rank-0 tensor tagged with the `scalars`
plugin — and **`EventFileLoader` MIGRATES the first into the second as it reads**. Every writer in
this tree emits `simple_value`, so copying what that loader returns writes the migrated form, which
`EventAccumulator` files under `tensors` rather than `scalars`: the events are in the file, the
provenance is right, the byte count is right, and **the scalars dashboard shows nothing**. Measured
while building this — the fork's prefix read back as 124 `tensors` tags and **0** `scalars` tags,
beside its own 124 `scalars`. `scalar_prefix` therefore reads with **`LegacyEventFileLoader`** (raw),
and the test writes its synthetic parent in `simple_value` form and reads back through
`EventAccumulator.Scalars` — the accessor the dashboard uses — because a test that writes and reads
the same migrated form cannot see it. Two guards fail on revert.

**IDEMPOTENCY is load-bearing.** `<fork>/tb/INHERITED_FROM.json` is the key: if it exists, no-op. A
launcher restart that still names the parent as `--model` (which happens before the fork has written
its own checkpoint) re-enters the fork path and would otherwise append a SECOND copy of the prefix —
the same series twice, which renders as a saw-tooth rather than an error.

**The seam is the LINEAGE seam.** `inherit_from_lineage(model_dir, lineage_block, enabled=…)` is
called in `main/train/model_build.py` immediately after the block is recorded and BEFORE
`_attach_run_tb_logger`. The block being non-None **is already the fork decision**
(`build_lineage` returns None on a same-run restart, via `fork_lr.is_same_run_checkpoint`), and the
parent + `fork_step` are read out of it — so the curve a fork inherits and the parent it claims
cannot disagree, and nothing here owns a second answer to "is this a fork?" (pinned by an AST test).
It **never raises**: a cosmetic convenience must not be able to kill a launch, so a failure returns a
reason and the run simply starts its chart at `fork_step`.

🚨 **THE READ SIDE: a fork's `tb/` is NOT its own, and every reader cuts it** (2026-10-19, ledger
`36f8f7eb`; the 2026-09-18 G7 read froze its reference on the PARENT's 2M/4M cycles and reported the
fork's 8M against it as "95.0 % of bar"). The arm's points are the steps **> `fork_step`**, and the
boundary is the LINEAGE RECORD's `fork_step` — `tb_inherit.own_step_floor(run_dir)`, read off the
block `main.lineage` reads, never re-derived from the curves. It REFUSES (`ArmBoundaryError`) when the
`tb/` carries an inherited prefix (`INHERITED_FROM.json`) that the record cannot confirm (no
`fork_step`, or a different one). Every live-tier TensorBoard reader goes through
`main.ops.run_ref.scalar_events` (`tb_read`, `killbar`, `stall_exhibit`, `vf_framings`,
`restart_startup`) and prints where it cut (`floor_line`). **No reader takes a `*.tmp` events file as
data** (the inherited prefix is written to `<name>.tmp` and renamed just after the lineage record lands, so a
live poll can list the `.tmp` and lose it to the rename, the 2026-12-03 X73W HOLD, or count the prefix
under both names): every reader under `src/` filters through `tb_inherit.is_events_data_file` (`event_files` for a
file list, `events_accumulator` for a directory TensorBoard would otherwise walk itself). `agents.training.elo`'s TB
backfill drops the inherited cycles. `main.dose` excludes the inherited FILE. Display tools that WANT
the whole history (`main.tb_curate`, `utils.plot_tb`, the TensorBoard UI) keep it; `tb_read
--include-inherited` shows it on request. Census 2026-10-19: 194 forks in `models/`, 193 with a
prefix, 0 refusals.

**SCALARS ONLY** — histograms/images/audio and every non-`scalars` plugin are skipped. Measured
2026-09-06: every value in `models/*/tb/` is a scalar, so the filter drops nothing today; it exists
so adding a histogram later cannot silently multiply the copy cost. `tb/` is 262 MB across 217 runs;
a prefix is a few hundred KB.

**`--no-tb-inherit`** opts out. Worth it for a large sibling FLEET under an UNCURATED logdir — 8
exploiters off one target then draw 8 identical prefixes in every chart (under `main.tb_curate` that
is exactly what you want). Training-runtime class: reaches no extractor, scales no loss, changes no
weight shape ⇒ no `ARCH_SIGNATURE` bump, not on `ModelVersion`, not in `check_compatible`, not in
`flag_registry`; it lands in `cli_args` and the launcher forwards it verbatim.

**Existing forks are NOT backfilled.** `python -m main.tb_inherit --list` censuses them (**137**
missing a prefix as of 2026-09-06); `--backfill <run>… | --all` writes one, **dry-run unless
`--apply`**, `--show` prints a run's provenance. ⚠️ **105 of the 137 name a DERIVED parent** — every
`lineage` block on disk was written by `main.lineage --backfill`, i.e. by REGEXING `--model` out of a
recorded shell command — and the derivation can be wrong: `ai_v8_01_zarch_film_0717` records
`role="fresh", fork_step=0` while its own `tb/` opens at step **148,401,356**, which is arithmetically
impossible for a fresh run (it was built by a hand-written `tmp/fork_zarch_v8.py` the regex cannot
read). Every row prints that flag and the census prints the caveat.

Tests: `tb_inherit_test.py` (22) — truncation at the exact boundary; the one-continuous-series claim
read through `EventAccumulator.Scalars`; the on-disk value-form preservation (both spellings) and its
revert-catcher; the non-scalar skip; provenance content + sha; the second call being a no-op and
`force` replacing rather than appending; dry-run touching nothing; fork-of-a-fork truncating the
grandparent prefix; the seam's restart/fresh/disabled/missing-parent no-ops; the census incl. the
`derived` flag; and the torch-free + no-second-fork-predicate contracts.

## From the training leaf (moved 2026-10-10)

> These sections headed `src/agents/training/CLAUDE.md` until its 2026-10-10 cleanup; moved here as they
> stood (minus statements verified FALSE). Where an earlier section of this doc says the same in more
> detail, both are current; fix both in the same pass.

### MatchupSpec — the declared matchup (`matchup_spec.py`)

**The ONE explicit declaration of what a run's battles look like** — built ONCE in `train_rl_agent`
(`MatchupSpec.from_args(args)`), then CONSUMED, never re-derived (the `plan.json` pattern). It
exists because one week produced four independent failures with a shared root: *the matchup a run
plays was assembled implicitly across seams that nothing forced to agree*.

🚨 **`spec_hash()` is a MEASUREMENT-REGIME TAG: two runs or eras with different hashes are NOT
metric-comparable.** It is stamped into `metadata.json`, every `eval_results.jsonl` row,
`eval_manifest.json`, each checkpoint sidecar and `snapshot_history`; a `--model` launch whose
declared matchup differs from the checkpoint's recorded one prints `⚠️ [MATCHUP DRIFT]` with the
field-level diff, worded **RESTART** (a mid-run change) or **FORK of <parent>** (the expected case for an
exploiter fork of a self-play parent). **The two sides are
independent BY CONSTRUCTION** (`trainee_teams` / `opponent_teams`), so the mirror-bug class is
structurally closed.
**Full detail — in [`designs/training/matchup_and_lineage.md`](matchup_and_lineage.md).**

### WHICH FILE a run spec names — the ONE resolution rule (`gen3_last_snapshot_resolution_v1`)

**A bare run directory resolves to the run's LAST SNAPSHOT, not to `best_model/best_model.zip`.**
Owner ruling, 2026-09-06. `best_model` is exported on **BOT win rate** — an opponent set with
nothing to do with what a model reused as a teacher / target is needed FOR — and probe H8 measured the consequence:
for 2 of 8 unfunded R5F teachers the exported file was a ~0.93M-step exploiter rather than the
~2.93M final, and **nothing recorded which file was used**. Every meter this programme banks scores
a run at its END, so the last snapshot is what the metrics already measure.

#### The rungs, for a BARE run dir (no `@step`)

| # | rung | file |
|---|---|---|
| 1 | `latest_txt` | `<run>/latest.txt` — a run-RELATIVE path (root CLAUDE.md); resolves both forms it can hold (`checkpoints/checkpoint_<N>_steps.zip` and the bare `final_model.zip`) |
| 2 | `highest_checkpoint` | the highest-step `checkpoints/checkpoint_<N>_steps.zip`, **including** the SIGUSR1 `checkpoint_forced_<N>_<HHMMSS>.zip`; legacy run-root copies too |
| 3 | `final_model` | `final_model.zip` / `final_model_interrupted.zip` (the higher of the two) |
| 4 | `best_model_fallback` | `best_model/best_model.zip`, then the legacy `<run>/best_model.zip` — **LAST**, only for a run that has nothing else, and it says so on **stderr** when it fires |

Two more rungs are not ladder steps at all — they are the ways a caller names a file outright, and
both **bypass the ladder entirely**: `explicit_step` (`<run>@<step>` → that checkpoint) and
`explicit_zip` (a path ending `.zip`, **`best_model/best_model.zip` included**, used verbatim).
**Naming the file is how you pin it.** Each rung also reports a coarse `rule` — `explicit_step` /
`explicit_zip` / `last_snapshot` (rungs 1-3) / `best_model_fallback`.

#### 🚨 DISAGREEMENT: the higher `num_timesteps` wins, not the earlier rung

Rungs 1-3 are three names for "the end of this run", and they disagree in **both** directions:

* a **COMPLETED** run writes `latest.txt → final_model.zip` *after* its last periodic checkpoint, so
  `latest.txt` is AHEAD of `checkpoints/`. Measured on the eight R5F runs (2026-09-06):
  `final_model.zip` @**28,115,184** vs the highest checkpoint @**28,067,760** — **47,424 steps
  apart**, and rung 1 fires for every one of them;
* an **INTERRUPTED** / crashed run can leave `latest.txt` naming a file a later
  `final_model_interrupted.zip` has since passed.

Taking the earlier rung is right in the first case and wrong in the second, so neither ordering is
the rule. The rule is **the file that trained furthest**, with the rung order used only to break a
tie — or to decide when NO candidate declares a step at all (an unreadable zip). `num_timesteps` is
read from the SB3 zip's plain-JSON `data` member (`lineage.checkpoint_num_timesteps` — no torch, no
model load), falling back to the `checkpoint_<N>_steps.zip` filename. `best_model` is not on that
tier at all: it is a different SELECTION rule, so it never competes on steps and loses to every
other rung even when it trained further.

**Every consumer goes through ONE choke point** —
`agents.training.fixed_opponent_pool.resolve_model_ref(path, step=None)` → a `ResolvedModel`
carrying the rung, the rule and `num_timesteps`. It serves `--stable-opponents` and `--exploiter`
(and, until deletion pass L1 / L3 / L4 / P11, the exploiter ladder, the distillation, PBRS-source and
consensus-warm-start flags); `run_spec_test.py` holds the census that
fails, naming the file and its flags, when one of them stops. 🚨 **EVERY TEACHER LOADED BEFORE
2026-09-06 WENT THROUGH THE OLD RULE and recorded nothing about it** — `main.lineage` says so
rather than re-resolving under today's rule, because a current answer presented as history is worse
than no answer. **NOT VERSIONED**: this changes which FILE a run loads, never a weight shape.
**Full detail — in [`designs/training/matchup_and_lineage.md`](matchup_and_lineage.md).**

### LINEAGE — who forked whom (`lineage.py`, `python -m main.lineage`)

`metadata.json`'s **`lineage`** block states the fork graph instead of implying it: `role`
(`fresh`/`fork`/`fold`/`exploiter` — `fold` and `teachers` are HISTORICAL: nothing writes them since
distillation was deleted, but the reader still derives them from OLD recorded commands),
`fork_parent`, `exploiter_target`, a walked
`ancestry` and an `ancestry_stop` saying where the chain went dark and why. 🚨 **IMMUTABILITY is the
whole feature** — the existing value always wins, because a launcher restart re-derives the block
and would silently re-point the recorded parent at the DRIFTED student. 🚨 **RECORDED and DERIVED
are INDEPENDENT**: a block REGEXed out of `original_command` is a recorded GUESS, and the CLI's
header says both. **The FRESH form is explicit** (`fork_parent: null`) — "no block" and "no parent"
are different facts. A fork also inherits its parent's TB curves as a TRUNCATED prefix
(`tb_inherit.py`, `--no-tb-inherit` opts out); truncation is not optional, or parent-only progress
draws inside the fork's own step range.
**Full detail — in [`designs/training/matchup_and_lineage.md`](matchup_and_lineage.md).**
