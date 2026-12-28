# COOL — does letting the learning rate decay to near zero lift the swap line on unfamiliar teams: PRE-REGISTRATION (2026-12-22)

**Tier: FULL. Status: REGISTERED by this file's landing commit, BLIND: before any training step of a COOL fork and
before any game of either meter.** No COOL fork exists (`models/` holds no `rb_cool_*` directory). No network of
this line has trained under a decaying learning rate (§2). Nothing below changes after the first training step except
by a dated amendment written before the step or the game it governs. It is a full registration because its verdict
closes or opens step size on the strongest line, and decides whether the one long run on the card is bought
(`../../README.md` § Registration tiers).

**The template is H1 OPP-T** ([its PREREG](../h1_opp_t_2026-12-21/PREREG.md) with Amendments 0, 1 and 2). The section
numbers follow it. What differs: the lever; the effective-lever guard, which here reads the LOGGED learning rate
(§4.4); the restart rules, which a decaying schedule needs and H1 did not (§5.4); and the gate's schedule seed (§6.1).

**Words.**

| code | meaning |
|---|---|
| Kakuna | Metamon's strongest public model; the goal meter is our win rate against it |
| U | the three registered panels of teams we never trained on: `forum72` (F), `heldout72_hpfix` (H), `p72` (P); 72 teams each |
| home72 | 72 of our training teams |
| the swap | the recipe `--ent-coef 0 --magnet-kl-coef 0.05` (the entropy bonus replaced by a pull toward a trailing copy of the policy); its three sibling lineages are the strongest line on the goal meter |
| the finals | X74's three round-4 finals at 460M (`rb_x74_swapdose_s7371` / `s7372` / `s7373`), nominated to the owner and not adopted: the three PARENTS here |
| the learning rate (LR) | how far one update moves the weights along its gradient |
| the KL controller | the trainer's rule for the LR on this line: it cuts the LR by a factor 1.2 when the policy changed too much in an update (KL above 0.02) and raises it when it changed too little (below 0.005). It holds the policy's change per update, not its progress |
| the cosine | the schedule this registration types: from a start step to the target step the LR falls from its value at the start to a floor along half a cosine wave, slowly at first, fastest in the middle, slowly at the end |
| the handoff | the LR the cosine starts from |
| `cool` / `ctl` | the two arms: `cool` = the three COOL forks (a parent + 20M under the cosine); `ctl` = X76's three round-1 finals (the same parents + 20M under the KL controller) |
| the gate cross | G1's fixed-reference cross: a file against seven frozen references, both sides piloting a U panel, 500 mirrored pairs a cell |
| H[f] | a file's in-house score: the mean of its 21 gate cells (7 references × 3 panels), in pp |
| pp | percentage points of win rate |

---

## 0. One screen

| | |
|---|---|
| question | On the finals, do +20M steps with the learning rate decayed from its current value (6.98e-5) to 1e-6 beat +20M steps at the KL controller's rate? |
| the one lever | the schedule: `--anneal-lr-start-steps 460000000 --anneal-min-lr 1e-6`, typed (the control typed neither) |
| arm | three forks, one a parent: `rb_cool_s7381` / `s7382` / `s7383`, 460M → 480,000,170 steps, at the swap's own pin `9e97cad5` |
| control (not trained here) | X76's banked round-1 finals: the same parents, seeds, target, pin and precision; archive copies, sha256 in §3. They are H1's and G3's control files |
| meter 1, the GATE | the gate cross on U, six rows × seven references × three panels × 500 pairs = 126,000 games on the card at pin `15136b61`, **schedule seed 2, both arms** (§6.1). D = the mean paired lead of `cool` over `ctl`, 90 % interval: `AHEAD` / `NOT-SEPARATED` / `BEHIND` (§6) |
| meter 2, only on `AHEAD` | Kakuna on U and on home72: six files × four panels × 40 unit seeds (940–979) = 19,200 games, rule `b1_kakuna`, pin `15136b61` (§8) |
| candidate | iff the gate is `AHEAD`, the Kakuna net Δ_home72 + Δ_U is ≥ 0, and Δ_U is not NEGATIVE (§9) |
| on `NOT-AHEAD` | step size closes in fork form on this line, and the long large-batch run (BATCH-LONG) is not bought (§9) |
| price | ≈ 15.8 GPU-h of training, ≈ 1.2 GPU-h of gate cross, ≈ 0.4 of pool leg; hard stops 19.0 and 1.0 a leg (§10) |
| not yet met | the card is faulted; H1 and H2 go first; the launch driver and the Kakuna spec are Amendment 0 (§5.2) |

**How large the lever is (§4.5).** Under the cosine a fork trains at half the control's learning rate on average
(3.5e-5 against 5.9e-5 to 7.0e-5), below a quarter of it for the last 6.5M steps and within 2 % of the floor for the
last 1M. In the control the rate barely moves (one cut of 1/1.2 in two lineages, none in the third).

**The gate's reach:** a 90 % half-width of 0.79 pp in-house; a true lead of +1.5 pp reads `AHEAD` 87 to 100 times in
100, +1.0 pp 59 to 79, +0.5 pp 13 to 22 (§6.3). The review's GUESS is +0.7 pp (−0.4, +2.0) and about three chances in
ten of `AHEAD`. **The Kakuna read's reach:** ±2.2 pp on U. Both are stated before any game.

---

## 1. Why, what licenses it, and what it can and cannot say

### 1.1 The licence, quoted with its weakness

- **The review.** Candidate 2 of the research-programme review of 2026-12-22
  ([`reviews/next_card_2026-12-22.md`](../../reviews/next_card_2026-12-22.md), §1.2, §2, §3). On this line the
  trainer's own gauge says the policy's updates are now almost all gradient noise (the batch the policy gradient
  needs over the batch it gets: 11 to 35 between 420M and 620M). The KL controller keeps the policy moving by the same
  amount each update whether or not the gradient carries a signal. A network circling a good point is usually worse
  than the centre of its circle. Smaller steps are one way to the centre.
- **AVG's `COOL-LICENSED`** ([its PREREG](../avg_2026-12-22/PREREG.md) §5.5 and §10; ledger 2026-12-22). AVG's rule
  licensed COOL iff its class was `AHEAD` or its point was at or above +0.3 in-house pp. It read
  **`NOT-SEPARATED`, D = +0.52 pp [−0.28, +1.33] (90 %)**: licensed on the point alone. **The licence is weak and is
  quoted so:** one lineage carries it (7372 at +1.36; the other two pairs average +0.10), and at the standard error
  that read had, an average that does nothing passes the bar about 27 times in 100. AVG shows no lead. The review's
  reading is neither supported at 90 % nor contradicted.
- **H1's Amendment 1** ([its PREREG](../h1_opp_t_2026-12-21/PREREG.md)). H1's `NOT-AHEAD` row says "No further recipe
  fork is proposed on these lineages". The orchestrator set that sentence aside for this ONE fork, before H1's gate was
  played and only if AVG read `COOL-LICENSED`, which it did. The reason given there: H1 closes policy SHARPNESS; COOL
  tests STEP SIZE, on evidence independent of H1. Every other consequence of H1 stands.
- **The orchestrator** (session gen3ai-42) dispatched this registration to agent `cool-reg`, with the gate's schedule
  seed ruled before any game (§6.1).

**The order on the card.** H1 finishes first (its third fork's resume, then its gate), then H2 XCAL, then COOL. If
H1 reads `AHEAD`, its second round (already licensed by H1's §9) goes before COOL, and the two are not stacked.
COOL's launch needs the orchestrator's GO at that time (§5.2).

### 1.2 What it can and cannot say

- **The control is free.** X76's round 1 carried the same three parents +20M at the same pin, seeds, target and
  precision under the KL controller. Its finals are banked (§3), and its logged learning rates are on record (§4.5).
- **It cannot separate "settling" from "less movement".** A COOL fork takes about half the control's total step
  length. `AHEAD` says that this schedule beat the controller over 20M steps on these lineages; it does not say that
  the decay's shape matters, or that a constant lower rate would not do the same.
- **It cannot say that step size does nothing, on a class other than `AHEAD`:** one schedule, one floor, one length,
  three sibling lineages of one ancestor, a proxy calibrated in sample. A decay over 20M steps may be too short for a
  network that keeps drifting, or too fast to leave useful learning at a moderate rate.
- **It supports no goal claim and adopts nothing.** Kakuna decides candidacy; the owner decides a baseline.

**The proxy.** G1's licence covers this case in kind: a recipe fork of the swap family paired against a same-parent
control. As in G3 and H1, Kakuna plays only when the proxy says `AHEAD`, so a proxy that wrongly reads "not ahead" is
never caught here; H2 XCAL is the two-sided test of the meter, and it is played before this registration's gate.

---

## 2. What was looked at before this file landed

- **Read, as inputs:** the review; AVG's PREREG and record; H1's PREREG, amendments and committed tools (the
  template); the pin's training code (§4.2, §5.4); X76's and X74's archive `finals.json`; the control's three archived
  `metadata.json` (their `cli_args`, lineage block and commands) and G3's three archived fork `metadata.json` (the same
  blocks, for §4.3's rehearsal); the parents' saved optimizer state (one number each, §4.5).
- **Read through the scalar reader, banked runs only:** `train/learning_rate`, `train/lr_annealing`,
  `train/approx_kl` and `train/noise_scale_ratio_policy` of X76's three run dirs up to 480.1M and of X74's three. No
  win or evaluation scalar of any run.
- **Known, and not blind: the control's level on the gate cross.** G3 played these three control files against these
  references on these panels on schedule seed 0 (53.55, 53.76 and 53.87 pp; its record is on `main`), and H1's gate
  will play them on seed 1. **COOL plays both arms on schedule seed 2**, so no game of a COOL gate cell has been or
  will be played by another registration (§6.1). What is blind is every game of a `cool` file: none exists.
- **Not opened:** any trainer log text or win figure of an H1 fork; H1's gate (unplayed); H2's legs (unplayed).
- **Run for this registration, CPU only, no game, no training step, nothing created under `models/`:** `checkargs`
  and the launcher's dry run of the three argvs; the config guard's argv mode at the pin; the learning-rate probe at
  the pin; the guards' rehearsal on X76's real records and logged rates; the rule's self-check, noise and power; the
  manifest's `register` and `check`; the unit-seed check.
- **During training** the agent reads launcher status lines, the driver's status file, throughput and the guards of
  §5.3, which read the learning rate, the cosine's tag and the KL. A trainer's own evaluation lines are not a meter of
  this registration and are not read.

---

## 3. The arm, and the control that is not trained

| lineage | parent (X74 round 4, 460M) | parent's step | `cool`: the COOL fork | `ctl`: X76's round-1 final (archive copy) | `ctl` step | `ctl` sha256 |
|---|---|---:|---|---|---:|---|
| 1 | `rb_x74_swapdose_s7371/final_model.zip` | 460,088,622 | `rb_cool_s7381` | `x76_swap_dose/finals/r1/rb_x76_swapdose_s7381/final_model.zip` | 480,052,004 | `57373ac7f74553e7eba15bf43a2ba64c2eeb28fab14f29e2b0b7fde3ecd05fca` |
| 2 | `rb_x74_swapdose_s7372/final_model.zip` | 460,062,308 | `rb_cool_s7382` | `…/rb_x76_swapdose_s7382/final_model.zip` | 480,025,390 | `121acf2b4d041768468ab95e77eb6e2f793528d3c136681488b16bba079fd098` |
| 3 | `rb_x74_swapdose_s7373/final_model.zip` | 460,062,946 | `rb_cool_s7383` | `…/rb_x76_swapdose_s7383/final_model.zip` | 480,026,231 | `b8c2e696af86bc404eefbc3f365c466e08b5a275ce8249931447156fc2571a74` |

- **The control verifies (executed 2026-12-22).** [`make_files.py`](make_files.py) `register` and `check` re-hashed the
  three archive copies under `/home/goodlad/gen3ai_archive/x76_swap_dose/finals/r1/` and G1's seven references: all ten
  equal [`files.json`](files.json), whose three control rows are H1's committed rows entry for entry
  ([`make_files_register.log`](make_files_register.log)). The parents' sha256 are H1's §3's and G3's §3's; the launch
  re-checks them (§5.2). **The control files are never thinned, moved or modified by this unit.**
- **Pairing.** A pair is one parent: the `cool` fork and the `ctl` file start from the same bytes, with the same typed
  seed and the same target step. A fork re-seeds the opponent pool in both arms.
- **The lever, in full:** `--anneal-lr-start-steps 460000000 --anneal-min-lr 1e-6`. Nothing else is typed that the
  control did not type.
- **Everything else is the parent's record, as in the control:** `--ent-coef 0`, `--magnet-kl-coef 0.05`, 10 epochs,
  the fp32 trunk (typed, as X76 typed it), an update of 98,304 steps, the opponents' temperature 1.0, K9(b) `warn`,
  the 1M checkpoint cadence, a self-play fraction of 0.9, greedy in-loop sentinels.
- **What the arms do not share, stated as limits.** The control trained on 2026-12-13 and the forks train later on the
  same box and interpreter, after a GPU fault and a reboot. G3's and H1's forks stand in the same relation to it.

---

## 4. The proof that the schedule is the only difference, and that it is effective

### 4.1 The pin

**`9e97cad5709da21a1f9d4d8846096c87eb17b1d0`** (tag `ce3d-pin-9e97cad5`): the pin every swap lineage trained at,
X76's round 1 included. Both flags exist there, so the forks and the control share one pin.

### 4.2 What the two flags do at the pin: the schedule wins, the controller is not read, `--min-lr` is no floor

Read in the pin's code (`git show 9e97cad5:<path>`), then executed on a stand-in learner
([`lr_probe_at_pin.py`](lr_probe_at_pin.py), [`lr_probe.log`](lr_probe.log): the pin's own classes, with the lines of
the two long functions it restates checked to be in the pin's files).

| question | at the pin | executed |
|---|---|---|
| which controller runs? | `main.train.config`: `annealing_mode = args.anneal_lr_start_steps is not None`. With it, `main.train.callbacks` builds ONE object, `TwoPhaseLRCallback`, IN PLACE OF the KL controller `AdaptivePPOCallback` | the fork's arguments build `TwoPhaseLRCallback`, the control's `AdaptivePPOCallback` |
| when does the cosine begin? | the callback is in its cosine phase when the step count is at or past the start. The parents stand at 460.06M to 460.09M and the start is 460,000,000, so a fork is in the cosine **from its first update** | phase 2 at the fork step, for all three |
| what does the cosine start from? | on a `--model` launch `main.train.callbacks` reads `handoff_lr` from the sidecar beside the zip. The parents have none (no `final_model.json`: a resumed child at this pin writes none), so `main.train.model_build` takes **the optimizer's saved rate** | handoff 6.977041180841337e-05 = 0.0003 / 1.2⁸, the rate all three parents' optimizers were saved at |
| what is the rate at step t? | `floor + (handoff − floor) × (1 + cos(π x)) / 2`, x = (t − 460,000,000) / (480,000,170 − 460,000,000), installed at the end of every rollout | 203 updates a fork; relative error against that formula 0.0; 1e-06 at the target |
| what does the KL controller do meanwhile? | **Nothing: it is never called.** In the cosine phase `_on_rollout_end` takes the cosine branch; `_adapt_lr_from_kl` runs only in phase 1. No other code path changes the rate (`target_kl` early stop is off; `--adaptive-batch` is off; `--fork-lr` is untyped) | the same 203 rates to the last bit with the KL at 0.5, at 0.00001 and not a number |
| which floor wins? | `--anneal-min-lr` is the cosine's end. `--min-lr` (1e-05 on this line, ten times ABOVE it) and `--max-lr` bound phase 1 only; the cosine never reads them. So `--min-lr` is not typed: it would add a differing key and change nothing | the same rates with `--min-lr` above every rate and with `--max-lr` below them |

**So the flags do what the question asks at this pin:** from its first update a fork's rate is a fixed function of its
step, from the parent's current rate to 1e-6, and the controller cannot move it. (The review's argv typed `--min-lr
1e-6` too; §4.2's last row is why this registration does not.)

### 4.3 What was executed, on CPU, no game, nothing created under `models/`

- **`python -m main.checkargs --argv "<argv>" --pin 9e97cad5…`: exit 0, all three**
  ([`checkargs_cool_s7381.txt`](checkargs_cool_s7381.txt) and siblings; the argvs are
  [`argv_cool_s7381.txt`](argv_cool_s7381.txt) and siblings): 10 flags, 8 accepted by the pinned parser, 2
  launcher-owned, 0 unrecognized; `anneal_lr_start_steps 460000000 (TYPED)` on the recipe surface.
- **`python -m main.launcher --dry-run …`: exit 3, all three** ([`dryrun_cool_s7381.txt`](dryrun_cool_s7381.txt) and
  siblings), stopping at four refusals and no other: the registering shell's own two (the hidden card; nice 19) and
  **the two GPU-fault refusals** (the card reads FAULT; the marker `~/.local/state/gen3ai/gpu_fault.json` is present).
  The dry run resolves everything else while the marker stands. **A dry run that exits 0 is a GO condition (§5.2); the
  marker is never cleared by an agent.**
- **Against X76's round-1 launch** ([`dryrun_diff_vs_x76_r1.txt`](dryrun_diff_vs_x76_r1.txt): the banked X76 dry runs
  diffed line by line with COOL's): they differ in the run dir, the timing of a check, the day's disk and GPU lines,
  and the lever: the control restores `anneal_lr_start_steps=None` from its parent's record, COOL types it (9 recipe
  knobs differ from the production fork recipe instead of 8). Both restore the same 41 knobs and hand them to the
  child typed. The pin, role, parent, steps (`→ +19,911,548` for lineage 1) and seed are identical.
- **The resolved config, key by key, by the pin's own code** ([`config_diff.py`](config_diff.py) `argv`,
  [`config_diff_argv.log`](config_diff_argv.log)): both argvs through the pin's trainer parser, its
  `_explicit_flags` line and its `inherit_recorded_recipe` for a fork of the parent, at a clean checkout of the pin;
  194 keys a lineage. **The only differences are `run_name`, the two schedule keys, and three derived keys that name
  them,** each moved exactly as below.
- **The config guard's rule, exact** ([`config_diff.py`](config_diff.py) `metadata`; pinned by
  [`cool_guards_test.py`](cool_guards_test.py)). The fork's recorded `cli_args` (210 keys in the control's record)
  may differ from the control's in these and in NOTHING else:

  | key | control → fork | why |
  |---|---|---|
  | `run_name`, `run_dir` | the fork's own | |
  | `anneal_lr_start_steps` | None → 460000000 | typed |
  | `anneal_min_lr` | None → 1e-06 | typed |
  | `_explicit_flags` | the fork's set = the control's + those two names | every flag whose value is not None after the parse |
  | `_recipe_typed` | the fork's set = the control's + `anneal_lr_start_steps` | the recipe-surface flags the child's argv typed; `--anneal-min-lr` is not a recipe row |
  | `_recipe_record_inherited` | the control's list = the fork's + `["anneal_lr_start_steps", None, "parent metadata.json:cli_args"]` | the control restored the unset value from its parent; the fork typed it |

  `_disk_guard` is compared by its `status`; each recorded matchup hash must be the pin's own hash of that side's
  recorded matchup; both recorded pins must be `9e97cad5`. **A fork that restarted fails this guard by design** (its
  record then names another `model` and the restart role): a restart is §5.4's.
- **Rehearsed on X76 round 1's REAL records before the launch** ([`guard_rehearsal.py`](guard_rehearsal.py),
  [`guard_rehearsal.log`](guard_rehearsal.log), 79 checks, `GUARD REHEARSAL PASS`). Per lineage: the control against
  itself FAILs; a stand-in fork record (the control's real record with exactly what a COOL launch changes, the derived
  keys moved as the pin's code moved them) reads `CONFIG-DIFF OK` over 210 keys; a stand-in with any one derived key
  unmoved, with another floor, with one more differing key or with `fork_lr_freeze` true FAILs; and **G3's three REAL
  fork records FAIL with exactly G3's own seven keys differing and no other**, which is the evidence that no key of a
  real record moves with the day, the box or the launch.

### 4.4 The effective-lever guard ([`lever_guard.py`](lever_guard.py); pinned by [`cool_guards_test.py`](cool_guards_test.py))

A record that names the two flags does not show that the rate followed the decay. Three things can break it with
every config check green: a restart that re-seeds the cosine from an already-decayed rate (§5.4), a frozen controller
(`--fork-lr-freeze` holds the rate and the cosine never runs), and a child that was not handed the flags.

| | check | where it is read |
|---|---|---|
| R1 | the fork records `anneal_lr_start_steps` 460000000, `anneal_min_lr` 1e-06, `steps` 480000170; the control records both schedule keys None | `metadata.json` `cli_args` |
| R2 | the fork's command types each flag once at its value; the control's names neither | `metadata.json` `original_command` (immutable) |
| R3 | nothing else sets the rate, and it is equal on both sides: `fork_lr` None, `fork_lr_freeze` false, `adaptive_batch` off, `lr` 0.0003, `min_lr` 1e-05, `max_lr` None | `cli_args` |
| R4 | §4.2's table, re-run on the recorded arguments: the fork's give the cosine from the first update, from the parent's saved rate, exact, with the KL and the two bounds unread, ending at the floor, and a restart from a sidecar with the handoff reproduces it; the control's give the live KL controller (it cuts above its band, raises below it, holds inside) | executed with the `src` of a clean checkout of the pin (`~/.cache/gen3ai/h1_opp_t/pin_9e97cad5`, verified at each call) |
| C1 | every checkpoint sidecar in the fork's run dir carries `handoff_lr` = 6.977041180841337e-05, and there is at least one | `checkpoints/*.json`, `final_model_interrupted.json` |
| C2 | **every logged `train/learning_rate` of the fork's own lies on the registered cosine**: between the cosine at the row's own step and the cosine two rows earlier (the trainer logs an update's rate at a later dump; the first rows are bounded by the fork step), each bound widened by 0.1 % | the run's TensorBoard rows, own steps only (`main.ops.run_ref.scalar_events`) |
| C3 | `train/lr_annealing`, which only the cosine branch logs, has a row for all but at most two of the updates, each in the same band | the same |
| C4 | at the end: the last logged rate is within 10 % above the floor; the last row is within two updates of the target; at least 195 updates were logged | the same |
| S | every start of a fork's training process was handed both flags; the first start's `--model` is the parent's final; every LATER start's `--model` is a file inside the fork's run dir, is not `final_model_exception.zip`, and has a sidecar that carries the handoff | the driver's child-argv record and the launcher log's `Child PID … started` lines |

**Why C2's band decides.** On the cosine a row moves by at most 0.8 % of the handoff an update, so the band is at most
about 3 % wide in the middle of the decay. A KL-controller step is a factor 1.2; a cosine re-seeded at mid-decay is a
factor near 0.5 (§5.4); a frozen rate leaves the band within a few updates. None is inside it, and no real row sits
within rounding of an edge unless it is on the cosine (root rule 8).

**REPORTED beside it, never a check:** the KL per update by quarter of the run, and in how many updates it sat under
the controller's lower band edge 0.005, where the control's controller would have RAISED the rate. A falling KL under a
falling rate is the direct sign that the controller is off.

`record`, `curve` and `starts` exit 1 on any failure: **that fork is VOID** (§5.3). **Rehearsed before the launch**
([`guard_rehearsal.log`](guard_rehearsal.log)): R1 to R4 through the pin's own code read OK on the stand-in fork record
and FAIL on the control's record taken as a fork and on a frozen stand-in; the control's mode reads OK on its real
record. **On the control's REAL logged rates** (203 rows a lineage, 460.3M to 480.05M): the control's rule reads OK
(every rate a rung of the controller's ladder: 6.977e-05, and 5.814e-05 after one cut in lineages 2 and 3; no cosine
row), and the fork's rule FAILS on them (197 to 199 of 203 rows off the cosine). On the control's real row steps with
the registered cosine written in at a logging lag of 0, 1 and 2 rows it reads OK, also at the end; with one controller
step, a re-seeded cosine, a frozen rate, a wrong sidecar, no sidecar, no cosine tag, or a decay ending at 1e-05 it
FAILS. **What the guard cannot show before the launch:** a real cosine record. No run of this era has trained in the
cosine phase (§12 item 1).

### 4.5 How large the lever is on this line

| | lineage 1 | lineage 2 | lineage 3 |
|---|---:|---:|---:|
| the parent's saved rate = the cosine's start | 6.977e-05 | 6.977e-05 | 6.977e-05 |
| the control's logged rate over its 203 updates, mean | 6.977e-05 (no change) | 6.479e-05 (one cut to 5.814e-05 at 471.6M) | 5.877e-05 (one cut at 461.3M) |
| the control's KL per update, median | 0.0193 | 0.0185 | 0.0171 |
| the control's noise ratio, median of its 21 logged rows (above 1: a step is mostly noise) | 12.8 | 37.3 | 15.5 |
| the fork's rate under the cosine, mean over its 203 updates | 3.53e-05 | 3.54e-05 | 3.54e-05 |
| the fork's mean rate over the control's | 0.51 | 0.55 | 0.60 |

Under the cosine the rate is below half its start from 470.1M (the last 101 updates), below a quarter from 473.5M (66
updates), below a tenth from 476.2M (39 updates) and within 2 % of the floor for the last 10 updates. The control's
figures are its own logged scalars (banked; [`guard_rehearsal.log`](guard_rehearsal.log) names the rates); the fork's
are the pin's installed rates ([`lr_probe.log`](lr_probe.log)).

---

## 5. The launches

### 5.1 The commands

```bash
# lineage N (1..3), one at a time in lineage order, from main, nice 0, the trainer cores, the GPU lease held
python -m main.launcher --restart-interval-hours 24 --pin-commit 9e97cad5709da21a1f9d4d8846096c87eb17b1d0 \
  --model /home/goodlad/dev/gen3ai/models/rb_x74_swapdose_s737N/final_model.zip \
  --steps 480000170 --device cuda --trunk-precision fp32 --seed 738N --run-name rb_cool_s738N \
  --anneal-lr-start-steps 460000000 --anneal-min-lr 1e-6
```

X76's round-1 command with the two flags added and the run name changed. The same start step is typed for the three
lineages, so the three forks follow one cosine in absolute steps. **No restart is planned:** a launch takes about
5.3 h against a 24 h restart interval, so a launch that goes well is one training process from the parent to the
final. The X74 and X76 run dirs are never written.

### 5.2 GO conditions

| | condition | state on 2026-12-22 |
|---|---|---|
| G1 | this file is on `main`, and the orchestrator has given the GO for the launch | registered; no GO |
| G2 | the card order: H1's gate has been read and H2's legs played; if H1 read `AHEAD`, its second round is done | not met: H1's third fork is unfinished |
| G3 | **the card is healthy:** rebooted, `utils.gpu_health` reads OK, and the GPU-fault marker has been cleared BY A HUMAN (`TRAINING_RUN_SOP.md` "GPU fault"). No agent clears it | not met: the marker stands |
| G4 | Amendment 0 has landed (§5.5): the launch driver, rehearsed on a stand-in run dir, and the Kakuna spec | not built |
| G5 | the agent named by the orchestrator holds the GPU lease; the card is empty | |
| G6 | the three parents and the three control files hash to §3 (re-checked before the first launch) | |
| G7 | the pin resolves; the guards' checkout is the clean pin; **the dry run of the next launch exits 0** from a nice-0 shell with the card visible, printing the FORK role, the pin, 41 restored knobs, `anneal_lr_start_steps 460000000 (TYPED)`, `ent_coef 0.0`, `magnet_kl_coef 0.05`, `trunk_precision 'fp32' (TYPED)`, and no `anneal_lr_start_steps=` among the restored knobs | today's exit 3 at four refusals (§4.3) |
| G8 | free disk ≥ the dry run's REQUIRED figure before every launch | 158.6 GiB free, 21.13 required |
| G9 | **the cosine smoke at the pin** (§12 item 1): on the CPU, in a scratch models directory, the pin's trainer in `--debug` forks a small debug run under the two flags, is stopped at a periodic checkpoint and restarted once; `lever_guard.py`'s C2 form holds on its logged rate across the restart. It is the first real process to train in the cosine phase at this pin. If it cannot be run at the pin, the orchestrator rules, and fork 1's first-save guards are then the first evidence | not run: nothing was trained for this registration |

### 5.3 What every start must show, VOID, HOLD

**At every start** (checked within 60 minutes of every start of a training process), by COUNT in the launcher log,
never by reading its text: the magnet line "beside the entropy bonus (ent_coef 0; …" and `[EVAL REGIME] eval
sentinels GREEDY + symmetric teams`, as in H1's §5.3; **one `[TwoPhaseLR] Phase 2 (cosine)` line a start; no
`[AdaptiveLR]` line at all** (the controller's adjustment line); **the line `No persisted handoff_lr on resume`
exactly once, at the FIRST start, and never at a later one** (at a restart it means the cosine was re-seeded: §5.4);
none of X76's void strings (`ent_coef   | 0.05 `, `ent_coef   | 0.1 `, `ent_coef   | 0.0125 `,
`[ModelVersion] FATAL`). And `lever_guard.py starts`.

**At the first save** of each fork: `config_diff.py metadata`, `lever_guard.py record` and `lever_guard.py curve`.
**At every agent wake** (at most 55 minutes apart): `lever_guard.py curve`. **At the final:** the three again, `curve`
with `--final`.

**VOID** (any one voids that fork): not finished (launcher exit 0, a `final_model.zip` at or past 480,000,170, the
newest checkpoint within 98,304 steps of it); a recorded pin other than `9e97cad5`; the wrong parent;
`config_diff.py metadata` not OK at the final; **`lever_guard.py record`, `curve --final` or `starts` not OK** (the
fork's rate did not follow the registered decay to the floor, or a start re-seeded it); either half of the swap
missing (`ent_coef` 0.0, `magnet_kl_coef` 0.05, `final_model.magnet.pt` beside the final); a recorded trunk precision
other than fp32; K9(b) not PASS over the fork's own rows at X76's ceilings (1e-3 max, 1e-4 p99).

**A guard that FAILs is reported to the orchestrator at once.** A FAIL of `starts`, of R1, or of `curve` (the fork is
training off the registered decay) stops that fork by its launcher's process group: every further step would be off
the lever. A FAIL of the config guard on a key this file did not foresee does not by itself stop a running fork: the
agent reports it with the differing keys and the orchestrator rules; the guard's rule is never widened by the agent.

**A VOID or a failed launch is a HOLD.** The gate's statistic needs three pairs. A relaunch or a resume of a fork, or
a read on two pairs, is a dated amendment written before any gate game, and the orchestrator's ruling (§5.4 says which
resume is sound). A startup numerics FATAL holds that fork; nothing further starts and the orchestrator rules.

**A PAGE that keeps training:** throughput below 1,000 steps/s in a launch's first hour.

### 5.4 The restart hazard, settled in the pin's code

The save fixes for a decaying schedule landed on 2026-12-01, after this pin (`designs/training/checkpoint_writes.md`).
At the pin a `--model` start reads the cosine's start from the sidecar beside the zip it loads, and **falls back to
the optimizer's saved rate when there is none**. On the first start that fallback is the lever (§4.2). At a restart
in mid-decay it is a defect: the optimizer's saved rate is already decayed, the cosine is re-seeded from it, and the
factor is applied twice. Executed at the pin ([`lr_probe.log`](lr_probe.log)): a restart at 470.1M from a zip with no
sidecar trains at 0.51 of the registered rate at once and 0.54 of it midway to the end; the same restart from a
sidecar that carries the handoff reproduces the uninterrupted run to the last bit.

| what a restart resumes | written by, at the pin | sidecar with the handoff? | the cosine after it |
|---|---|---|---|
| a periodic checkpoint `checkpoints/checkpoint_<N>_steps.zip` | `main.train.run_io`'s checkpoint callback, every 1M steps | **yes** (`_record_sidecars` passes the callback's `handoff_lr`) | **correct** |
| a forced checkpoint (SIGUSR1) | `main.train.lifecycle` | **yes** | **correct** |
| the interrupted save `final_model_interrupted.zip`: the launcher's own restart interval, its `r` key, a GPU window's pause, a quit | `main.train.lifecycle`'s deferred abort | **yes** | **correct** |
| **the crash save `final_model_exception.zip`**: any Python exception inside `learn()` on a `--model` launch | `main.train.model_build`: `commit_checkpoint(model, model_dir, final_path)` with NO sidecar, and `latest.txt` is moved to it | **no** | **WRONG: re-seeded from the decayed rate** |
| the fork's own `final_model.zip` (an extension past the target) | the resume path's final save | **no** | wrong, and out of scope: no extension is registered |

**What the launcher does.** A restart resumes whatever `latest.txt` names (`main.launcher.checkpoint.
find_latest_checkpoint`). After a crash inside `learn()` at this pin that is the crash save, so **the launcher's
automatic crash restart re-seeds the cosine.** (It also resumes a crash's weights, which later code treats as forensic
only; that part is not specific to COOL.) A child killed without a Python exception (the launcher's SIGKILL on a GPU
fault, an out-of-memory kill, a power loss) leaves `latest.txt` on the last periodic checkpoint, which is sound.
`--max-crash-restarts 0` does not forbid a crash restart (0 means unlimited; the cap counts only rapid crashes), so
no launcher flag closes this. It is closed by rule and by guard:

- **Preferred: no restart.** §5.1's launch needs none.
- **VALID, disclosed with the steps trained twice:** a restart whose `--model` is a periodic or forced checkpoint, or
  the interrupted save, inside the fork's own run dir, whose sidecar carries `handoff_lr` 6.977041180841337e-05.
  `lever_guard.py starts` checks each one, and `curve` then holds the rate to the same cosine across it.
- **VOID:** a start that resumed `final_model_exception.zip`, or any zip whose sidecar does not carry that handoff.
  It is caught three ways: `starts` (the child's `--model`), the count of `No persisted handoff_lr on resume` lines
  (two, where one is registered), and `curve` (the rate at half the cosine). The fork is stopped by its launcher's
  process group as soon as one of them fires.
- **RESUME after a VOID, a fault or a failed launch (a dated amendment, the orchestrator's ruling):** either (a) from
  the newest periodic checkpoint that is at or before the last update on the registered cosine, by naming it as
  `--model` in the launcher's restart form, as H1's third fork is resumed: its sidecar carries the handoff, and the
  crash save is never named; or (b) from the parent, into a new run dir, when no such checkpoint exists. After a GPU
  fault the newest save may have been written off a faulted card: the last CLEAN periodic checkpoint is the one named.
- **The config guard fails after any restart** (§4.3). That FAIL is expected, is reported with its keys, and is ruled
  on in the amendment that records the restart; it is not waved through by the agent.

### 5.5 The planned amendments

**Amendment 0, the launch driver and the read's remaining tools: before any training step.** It adds, and changes no
rule: (i) `launch_driver.sh`, H1's driver with the pin's names and flags replaced, the child-argv recorder (§4.4, S),
§5.3's counts and guards at each start, first save and final, and H1's boundary step (§5.5 there); its `guards` and
`boundary` steps rehearsed on a stand-in run dir; (ii) the Kakuna spec and its writer (H1's, with the rows renamed and
the unit seeds 940–979), `check-spec` at the pin; (iii) G9's smoke, if the orchestrator keeps it. **It may not change**
§4's rules, §5.3's VOID list, §5.4, §6's statistic, floor, classes, bar, pairs, panels, references or seed, §8's
panels, seeds or game counts, or §9's table.

**The files amendment: after the last fork, before any game.** As H1's: `make_files.py archive` (each fork's
`final_model.zip`, `final_model.magnet.pt`, `model_config.json` and `metadata.json` copied to
`/home/goodlad/gen3ai_archive/cool/finals/rb_cool_s738N/` with a `finals.json`, hashed before and after), `arm` (the
three `cool` rows added to `files.json`; until then the cross tool refuses the manifest: "3 calibrated files and 7
references, not 6 and 7"), `slots` (the Kakuna read's three slots filled and verified), §5.3's guards per fork, the
GPU-hours, and every restart, HOLD or disclosure. It may not change a rule, a bar, a seed, a panel or a pair count.

---

## 6. Meter 1: the gate cross

### 6.1 What is played, and on which seed

`python -m main.refcal.cross --registration cool` (`designs/tools/refcal_tools.md`): six rows (`ctl_s7381`–
`ctl_s7383`, `cool_s7381`–`cool_s7383`) against G1's seven references (the same files at the same sha256), 42 cells a
leg, 500 mirrored pairs a cell. X70's protocol at the play pin `15136b61634b667bb9da5ccc6647ff9265238829` from the
clean checkout `/home/goodlad/dev/gen3ai-reads/x72_kakuna_15136b61`: `main.h2h play-many`, both sides greedy, batches
of 500 pairs, `--oracle-reveal-mode off`. Three deciding legs, `forum72`, `heldout72_hpfix`, `p72`, 126,000 games, on
the card, into their own ledger root `/home/goodlad/gen3ai_archive/cool/_ledger`. **One look a leg**: no top-up, no
replay.

**Schedule seed 2, both arms** (the orchestrator's ruling, made before any H1 gate game and any COOL game; the entry's
`schedule_seed`, `main.refcal.spec`). On this cross a game's seed follows from the two files' sha256, the batch, the
panel and the schedule seed. The control files met these references on these panels on seed 0 in G3 and meet them on
seed 1 in H1. On either seed COOL's control cells would replay those games: a control score known before the gate,
and one draw of game luck shared by three reads (AVG measured it on its own control: 60 of 63 cells repeated pair for
pair). On seed 2 the control is played FRESH beside the forks, in the same legs, engine and venue, on the same deals
as its pair. The leg's family rule text, plan and report name the seed; rows of another seed are refused before the
play and before a cell is pooled; and `cool_rule.py gate` refuses a report that does not name seed 2.

**REPORTED, played only after the gate's file is written; the orchestrator may drop it:** the pool leg (the players'
evaluation team builder): the in-house price or gain on familiar teams. No half-dose leg is registered.

### 6.2 The statistic and the classes ([`cool_rule.py`](cool_rule.py) `gate`; self-check [`selfcheck.log`](selfcheck.log))

H1's, unchanged: `cool_rule.py` is `h1_rule.py` with the lever arm renamed `opt` → `cool`, the bootstrap's and the
power simulation's seeds set to this registration's date, the one added check of §6.1 (the report's schedule seed),
and no statistic, floor, multiplier, bar or class changed (its self-check log is H1's with the arm renamed;
[`cool_tools_test.py`](cool_tools_test.py) holds its arithmetic and constants equal to H1's rule).

    d_N = H[cool_s738N] − H[ctl_s738N]   (N = 1, 2, 3: a pair shares its parent and its seed)
    D   = (d_1 + d_2 + d_3) / 3
    V   = max(s² / 3, V_FLOOR),  s² the sample variance of the d_N (2 df)
    V_FLOOR = 2 × 0.5² / 3 + V_GAME,  V_GAME = the six files' own game-noise variance of H (from each cell's
              five-way pair counts), summed / 9
    interval = D ∓ 1.645 × √V   (90 %)

| class | when | next |
|---|---|---|
| **`AHEAD`** | the lower end is above 0 | the Kakuna read is played (§8) |
| `NOT-SEPARATED` | the interval holds 0 | no Kakuna game |
| `BEHIND` | the upper end is below 0 | no Kakuna game |
| `INCONCLUSIVE` | a leg missing, not read, or not the registered leg, rows, references, pin or schedule seed; two legs under one regime; two venues. A leg is not read when a cell lacks exactly 500 completed pairs or its rows carry a voided pair or an aborted game | nothing; the leg's look is spent, and a re-play needs a dated amendment naming the cause |

An end within 0.005 pp of 0 is AT-BOUNDARY and yields `NOT-SEPARATED` (root rule 8). The label `SAMPLE-WIDER`
(s² / 3 above the floor) says which variance ran; it never changes the class.

**Why this interval.** H1's §6.2 and G3's: three pairs cannot resolve 1 pp on a Student-t interval with 2 df; the
floor is 0.5 pp of luck a fork on each side of a pair plus the game noise the read measures
([`noise.log`](noise.log): every figure equal to H1's). **Two facts since G3 registered, neither changing the rule:**
G3's three paired leads spread by an SD of 0.72 pp, which is at the floor, and AVG's (no training on either side) by
0.85 pp, just above it: its widening ran and its half-width was 0.80 pp. So two reads of this size on these lineages
came out at about the half-width planned here, and one of them needed the widening to do so.

**REPORTED, never deciding:** the Student-t interval on 2 df; the pair-redraw bootstrap (files fixed, 10,000 draws,
seed 20261222); D on each panel; each d_N and each H; the pool leg's D; and D × G1's slope `b_S` = +0.545
[+0.293, +0.724] Kakuna pp per in-house pp.

### 6.3 Power ([`power.log`](power.log): `cool_rule.py power`, 50,000 reps a row, seed 20261222)

Model: d_N = effect + τ_N + e_N − f_N + game noise; σ_τ the lever-by-parent SD, σ_F a fork's luck SD on each side.

| σ_τ / σ_F (pp) | median half-width | false `AHEAD` at 0 | coverage at 0 | P(`AHEAD`) at +0.5 | +1.0 | +1.5 | +2.0 | +3.0 |
|---|---:|---:|---:|---:|---:|---:|---:|---:|
| 0 / 0 (C0's banked spread) | 0.79 | 0.001 | 1.00 | 0.13 | 0.79 | 1.00 | 1.00 | 1.00 |
| 0 / 0.3 | 0.79 | 0.011 | 0.98 | 0.19 | 0.69 | 0.97 | 1.00 | 1.00 |
| 0 / 0.5 (the floor) | 0.79 | 0.038 | 0.92 | 0.22 | 0.59 | 0.87 | 0.98 | 1.00 |
| 0 / 0.7 | 0.86 | 0.068 | 0.87 | 0.22 | 0.49 | 0.74 | 0.91 | 0.99 |
| 0 / 1.0 | 1.17 | 0.095 | 0.81 | 0.21 | 0.39 | 0.58 | 0.75 | 0.94 |
| 0.5 / 0.3 | 0.79 | 0.033 | 0.93 | 0.22 | 0.60 | 0.89 | 0.98 | 1.00 |
| 0.5 / 0.5 | 0.79 | 0.056 | 0.89 | 0.22 | 0.53 | 0.80 | 0.94 | 1.00 |
| 1.0 / 0.5 | 1.03 | 0.083 | 0.83 | 0.22 | 0.43 | 0.65 | 0.82 | 0.97 |

**Read plainly.** While forks spread no more than the floor, a false `AHEAD` stays under 4 % and a lead of +1.5 pp is
seen 87 to 100 times in 100. **At the review's GUESS (+0.7 pp in-house) the gate reads `AHEAD` about two times in
five; at AVG's point (+0.5) about one in five.** The expected outcome is `NOT-SEPARATED`, which is the
futility the gate is for and never means "no effect". The rows with a spread of 1.0 are worse cases than G3's and
AVG's pairs showed (§6.2). In Kakuna pp at G1's slope, +1.0 / +1.5 / +2.0 pp in-house are about +0.55 / +0.82 / +1.09 pp.

---

## 7. The order of reads, and blinding

1. No read game of this registration is played while a COOL fork trains.
2. After the last fork: the files amendment (§5.5), landed. Then, under the GPU lease: `make_files.py check`,
   `cool_rule.py selfcheck`, `main.refcal.cross load-check --registration cool`, the three U legs in the order
   `forum72`, `heldout72_hpfix`, `p72`. A CPU rehearsal of the tool path is allowed and not required; if run, it plays
   the control row `ctl_s7381` only, into its own scratch ledger root, and is never a look.
3. `cool_rule.py gate` ONCE on the three reports → `gate.json`: the registered class. Then the pool leg if the
   orchestrator keeps it, and a second `gate --pool` that must print the same class. Then the lease is released.
4. **Only on `AHEAD`:** the Kakuna read (§8) on the CPU lanes. On any other class no Kakuna game is played under this
   registration.
5. **Blind until each meter's last unit.** Before the third U leg is read, no cell, row mean or grand mean of any leg
   is read: a leg's own output and its report stay unopened, and blind work reads cell counts and status files only
   (the play tool prints `W/L/D` and pair-count lines that no word filter hides: AVG's finding). Any log line read
   before that passes `grep -v -i -E 'won|win|loss|eval|pool|grand mean'`. Before every planned Kakuna unit is counted,
   only `python -m main.reads status`, slot status and supervisor event lines are read; then `python -m main.reads
   record` ONCE, then `cool_rule.py verdict`.

---

## 8. Meter 2: Kakuna, on U and on home72 (only on `AHEAD`)

### 8.1 What is played (the spec is Amendment 0's; its content is fixed here)

- **Six files:** `ctl_s7381`–`ctl_s7383`, pinned at §3's sha256; `cool_s7381`–`cool_s7383`, `final` refs on three read
  slots under `/home/goodlad/gen3ai_archive/cool/kakuna_slots/` that stay empty until the files amendment fills and
  verifies them.
- **Panels:** `forum72`, `heldout72_hpfix`, `p72` and `home72`. **Opponent:** `metamon:Kakuna`, greedy against
  greedy. **40 unit seeds**: 40 units of 20 games a file a panel, 800 games a file a panel, 960 units, **19,200
  games**, one state, one look, rule `b1_kakuna`. This is H1's and G3's spec with the rows renamed.
- **The unit seeds are 940–979** ([`unit_seeds_check.py`](unit_seeds_check.py) `940`,
  [`unit_seeds_check.log`](unit_seeds_check.log): H1's tool, its code unchanged): of the 127 anchor groups of every
  committed read spec none names a seed from 940 to 979, and no cell directory under the archive carries one. (Z1 / Z2
  hold 400–459, Z3 460–579, X65 600–674, X66 700–784, G3 800–839, H1 900–939; **1000–1199 are X63's**, so the next
  round hundred was not free.) [`cool_guards_test.py`](cool_guards_test.py) fails if a spec that lands later names
  one of them. If the block is no longer free when the spec is written, Amendment 0 names the lowest free block of 40
  above it by the same check and says so.
- **Pin `15136b61`**, from the same clean checkout as the gate cross; `python -m main.reads check-spec` from that
  checkout must exit 0 with `play_path_differs_at_head: 0`.

### 8.2 The statistics (the rule's own; nothing is recomputed)

| name | what it is | class |
|---|---|---|
| `cool_U` | `cool` minus `ctl` on the three U panels at equal weight, the same deals | POSITIVE / SPANS-ZERO / NEGATIVE on the rule's two-way (seeds × teams) 90 % interval, the wider of its two team schemes |
| `cool_home` | the same on home72 | the same |
| `cool_net` | `cool_home` + `cool_U`: the owner's exchange rate of 1 between home72 and unfamiliar teams | the rule's net sign: `>= 0` iff the sum is above 0.005 pp, else `< 0` |
| `cool_F`, `cool_H`, `cool_P` | `cool_U` on each panel | REPORTED |

### 8.3 Reach

H1's §8.3, re-run as `cool_rule.py kakuna-power` on X76's committed record thinned to this size
([`kakuna_power.log`](kakuna_power.log), H1's log with the arm renamed): `cool_U` standard error 1.02 pp, 90 %
half-width 2.18 pp, P(POSITIVE) at +2 / +3 / +4 pp of 0.43 / 0.79 / 0.96; the home72 contrast by proxy ±3.7 to
±4.0 pp; the net a standard error of about 2.2 pp. **Read plainly: the Kakuna read is WEAK by registration.** At the
gate's slope a lead of +1.5 in-house pp is about +0.8 pp against Kakuna, which this read calls SPANS-ZERO nearly always;
it can show a gain of 3 pp or more, or a cost.

### 8.4 Validity, VOID, one look

`main.reads`' guards run unchanged, as in H1's §8.4. **VOID** (`cool_rule.py verdict` exits 3): a record of another
rule, read or spec, not COMPLETE, with `cells_inconclusive`, with the rule's decision not CLASSIFIED, or with other
bytes than `files.json`'s six. No re-deal on other seeds without a dated amendment. No interim look, no stopping rule.

---

## 9. The verdict, and what each outcome licenses ([`cool_rule.py`](cool_rule.py) `verdict`)

| gate | Kakuna | label | what it licenses |
|---|---|---|---|
| `NOT-SEPARATED` or `BEHIND` | not played | **`NOT-AHEAD`** | **Step size closes in fork form on this line:** a 20M decay to near zero did not beat the controller, with its interval, never "the learning rate does not matter". **BATCH-LONG is not bought** (the review's long run on four times the data per update rested on the same reading). H1's `NOT-AHEAD` consequence then stands in full: no further recipe fork is proposed on these lineages, and the next model question is a new network or opponents from other lineages, with search on the finals as the CPU alternative (the review's §3). `BEHIND` adds that this decay COST in-house play on unfamiliar teams. |
| `AHEAD` | net `>= 0`, `cool_U` POSITIVE | **`CANDIDATE (U POSITIVE)`** | The first step-size lever with a resolved Kakuna gain on this line. The three forks are a candidate at the owner's exchange rate. Before any nomination, an X71-style exploitability probe is a veto. It licenses the orchestrator to register a cool-down as the last phase of a later run, and BATCH-LONG. Nothing is adopted and `baselines.json` does not move. |
| `AHEAD` | net `>= 0`, `cool_U` SPANS-ZERO | **`CANDIDATE (U NOT RESOLVED)`** | Ahead on the proxy and not negative against Kakuna. It licenses BATCH-LONG, or a larger read; it is not a Kakuna gain and is never quoted as one. The same veto applies before any nomination. |
| `AHEAD` | net `< 0` | **`PRICE-TOO-HIGH`** | The decay lifts the proxy on unfamiliar teams and fails the owner's exchange rate on Kakuna. Not a candidate. |
| `AHEAD` | `cool_U` NEGATIVE | **`NOT-A-CANDIDATE (U NEGATIVE)`** | Not a candidate whatever the net. It is also a contradiction of the proxy (below). |
| `INCONCLUSIVE` / VOID | | `GATE-INCONCLUSIVE` / `VOID` | Nothing. |

**The proxy's out-of-sample line (REPORTED on `AHEAD`).** The gate predicts `cool_U` inside
[lo(b_S) × lo(D), hi(b_S) × hi(D)]. `PROXY-NOT-CONTRADICTED` when the rule's 90 % interval of `cool_U` overlaps that
range, else `PROXY-CONTRADICTED`. One-sided by construction and weak. It does not change this registration's label.

**Never licensed, whatever the label:** adoption or a baseline move; "a cosine beats the KL controller" as a recipe
claim (three lineages of one ancestor, one schedule); a claim about another floor, start, length or shape, or about a
line that is not at its plateau; a claim that the noise reading is right (`AHEAD` is consistent with it and does not
isolate it, §1.2); a ranking of the three forks; anything from the trainer's own evaluation lines.

**Who decides.** The class and the label are this file's. What is registered next is the orchestrator's; a baseline
is the owner's.

---

## 10. Cost, hard stops, disk

| part | games / steps | GPU-h | hard stop |
|---|---:|---:|---|
| three forks, +19.9M steps each | ≈ 59.8M steps | ≈ 15.8 (X76's fp32 launches took 296 to 299 minutes each; G3's three took 16.04 GPU-h; the schedule changes no compute) | 19.0 GPU-h of launcher wall in all: past it no fork starts (HOLD). A single launch past 7.0 h is stopped by its process group and is VOID (the agent's check at each wake, at most 55 minutes apart) |
| the gate cross, three U legs | 126,000 | ≈ 1.2 (G3's four legs took 1.86 GPU-h) | 1.0 GPU-h a leg: a leg past it is ended and resumed by re-running `drive` (recorded batches are skipped), never read short |
| the pool leg (REPORTED) | 42,000 | ≈ 0.4 | the same |
| Kakuna, only on `AHEAD` | 19,200 | 0 | none in wall time: about 19 h at three units at once |
| G9's smoke, if kept | a `--debug` run | 0 | ten minutes on the CPU |

**A timeout is never an outcome:** a cell without exactly 500 completed pairs is `INCONCLUSIVE` by the tool; a Kakuna
unit is counted whole or not at all.

**Disk.** 158.6 GiB free at the registration; a fork writes about 5.7 GiB and the launcher's guard asks 21.13 GiB
before the first. If the guard ever refuses, the launch HOLDs and nothing is deleted without the orchestrator's
ruling. The Kakuna state needs about 6.5 GiB.

---

## 11. Tool paths: what exists, what is not built

| piece | state |
|---|---|
| the pin | the swap's own; a clean checkout for the guards at `~/.cache/gen3ai/h1_opp_t/pin_9e97cad5` (H1's) |
| the three argvs | WRITTEN; `checkargs` exit 0; dry runs exit 3 at four refusals, two of them the GPU fault's (§4.3) |
| the config guard | BUILT, unit-tested, its derived keys produced by the pin's own code, rehearsed on X76 round 1's and G3's real records (§4.3). **Its `metadata` mode meets a real COOL record for the first time at fork 1's first save** |
| the effective-lever guard | BUILT, unit-tested; `record` rehearsed through the pin's code; `control-curve` and the fork's rule rehearsed on the control's real logged rates (§4.4). **`curve` and `starts` meet a real cosine run for the first time at fork 1** (or at G9's smoke) |
| the learning-rate probe | BUILT and executed at the pin (§4.2, §5.4) |
| the gate rule and the verdict | BUILT ([`cool_rule.py`](cool_rule.py)): H1's with the arm renamed and the seed check; `selfcheck`, `noise`, `power`, `kakuna-power` executed. `gate` needs the files amendment and has not run on real reports; it is tested on stand-in reports written by the cross tool |
| the gate cross's registration entry, the manifest | BUILT: `--registration cool`, schedule seed 2; [`files.json`](files.json) holds three of six rows until the files amendment, so every plan is refused (executed: exit 3) |
| the launch driver, the Kakuna spec, G9's smoke | **NOT BUILT: Amendment 0**, before any training step |
| a window chain | NOT BUILT: the agent runs §7 in order and stops at the first non-zero exit |

---

## 12. UNVERIFIED, and hazards

1. **No real trainer process has run the cosine phase at this pin, or in this era.** The 50 run dirs under `models/`
   whose record names a cosine are pre-era runs at other code (`ai_v5` to `ai_v8`). §4.2 and §5.4 are the pin's
   own classes executed on a stand-in learner, plus the pin's code read; the lines restated are checked to be in the
   pin's files. That the live loop calls them as read (the rate installed at each rollout end reaches the optimizer;
   the sidecar is written at each save) is G9's smoke or fork 1's first-save guards.
2. **Which dump a logged rate lands in.** C2's band allows a lag of up to two rows; the control's first row sits two
   updates after its fork step. If a real cosine run logs otherwise, `curve` FAILs falsely; that is reported and the
   orchestrator rules (§5.3). The band is never widened by the agent.
3. That a +20M fork under a vanishing learning rate keeps the swap's numerics gates quiet. The magnet's pull and the
   KL shrink with the rate; the fp32 canary ran every launch of this lineage at the controller's rates only. A FATAL
   is §5.3's HOLD.
4. That the real record of a COOL fork differs from the control's in exactly §4.3's seven keys. The derived keys are
   the pin's own code's on the argvs; the launcher's half (41 restored knobs handed to the child typed) is the dry
   run's. Fork 1's first save is the first real record.
5. That fork luck on this cross is at or under 0.5 pp a fork for forks that differ in their learning rate. G3's
   pairs spread at the floor and AVG's just above it (§6.2); `SAMPLE-WIDER` and the Student-t interval tell the reader.
6. **No leg of the cross has been played on a schedule seed other than 0.** H1's gate (seed 1) is the first, before
   this one. G1's slope was fitted on seed-0 cells; the seed picks the deals inside the same panels, references and
   protocol.
7. H2 XCAL is played before this gate. If it reads `XCAL-CONTRADICTED`, the cross remains valid for recipe levers of
   the swap family by the review's §3, which is this lever's kind; the orchestrator rules before the launch.
8. The licence is weak (§1.1). A reader should hold `NOT-AHEAD` here as more likely than not before any game.
9. The six files are trained under an fp32 trunk; the references mostly under bf16. X70's four references are
   `LR-MOVED` in their own registration: a property of the columns, the same for both arms.
10. `files.json` and the spec hold absolute paths on this box; a moved file refuses the plan, nothing is substituted.
11. At this pin a crash inside `learn()` makes the launcher resume the crash's own save (§5.4). For COOL that is a
    VOID by rule. The same pin behaviour applies to any run launched at `9e97cad5`, a decaying schedule or not.

---

## 13. What this file does not do

It trains nothing and plays nothing by itself. It adopts nothing, moves no baseline and no recipe, and re-reads no
banked read. It registers no second round, no other schedule, no half-dose leg and no BATCH-LONG. It does not change
G1's, G3's, H1's, H2's or AVG's rule, files or record. It clears no GPU-fault marker. It plays no Kakuna game unless
the gate reads `AHEAD`.

## 14. The registration's record, and amendments

Registered 2026-12-22 by agent `cool-reg` on the orchestrator's dispatch, before any training step and any game.
Beside this file: the three argv, `checkargs` and dry-run files, `dryrun_diff_vs_x76_r1.txt`, `config_diff.py` and
`config_diff_argv.log`, `lr_probe_at_pin.py` and `lr_probe.log`, `lever_guard.py`, `guard_rehearsal.py` and its log,
`cool_guards_test.py`, `cool_rule.py` with `selfcheck.log`, `noise.log`, `power.log` and `kakuna_power.log`,
`make_files.py` with `files.json` and `make_files_register.log`, `cool_tools_test.py`, `unit_seeds_check.py` and its
log. In `src/`: the registration entry `cool` (`main.refcal.spec`, schedule seed 2) and its tests. Amendments: none
yet; Amendment 0 and the files amendment are planned (§5.5).

### Amendment 0 (2026-12-22, the planned amendment of §5.5): the cosine smoke, the launch driver and the Kakuna spec, before any training step of a COOL fork

Written while the card is faulted and nothing trains, **before any training step of a COOL fork and any game of
either meter**. It adds the three pieces §5.5 names, and one bounded look at banked records on the orchestrator's
instruction. **No rule of §4, no VOID condition of §5.3, nothing of §5.4, no statistic, floor, class, bar, pair count,
panel, reference, seed or game count, and no row of §9's table is changed.** `cool_rule.py`, `config_diff.py`,
`lr_probe_at_pin.py` and the three argv files are byte for byte what the registration landed. The orchestrator's
rulings on the registration's open points stand: the unit seeds 940–979; `--min-lr` is not typed; the curve guard's
band is not widened.

**1. The cosine smoke at the pin (§5.2 G9): MET.** [`smoke_driver.sh`](smoke_driver.sh),
[`smoke_entry.py`](smoke_entry.py), [`smoke_check.py`](smoke_check.py); the record is [`smoke.log`](smoke.log)
(`SMOKE CHECK PASS`, 26 checks) and [`smoke_status.log`](smoke_status.log). The pin's own trainer, at a second clean
checkout of `9e97cad5` with its Rust core built there, trained ten small `--debug` processes on the CPU in a scratch
models directory (`~/.cache/gen3ai/cool_smoke/models`, never `models/`), through main's `mem_cap.sh` in a CPU lane, at
nice 19 on the agent cores: about 55 minutes in all. No win or evaluation line was read: the checker reads records,
three scalars, saved optimizer rates and counts of five fixed strings.

| run | what it is | what the real records show |
|---|---|---|
| `parent` | a fresh run to 8,194 steps under the KL controller | its final's optimizer holds 0.0003: the rate the cosine must start from |
| `ctl` | the parent + 50,000 steps, nothing typed | the KL controller ran: the rate rose 0.0003 → 0.00036 → 0.000432 → 0.0005184 (the KL sat under its band in all 25 updates); no cosine row; the control's rule reads OK and the fork's rule FAILS on it |
| `cos` | the parent + 50,000 steps under `--anneal-lr-start-steps 8000 --anneal-min-lr 1e-6`, ONE process | in the cosine from its first update, from 0.0003; **every logged rate is on the cosine; the last update trained at 1.000000e-06 and the final's optimizer holds 1.000000e-06**; `curve --final` reads OK; with the KL under the controller's band in 25 of 25 updates the rate never rose, where the control's rose three times |
| `kill` | the same, SIGKILLed at its 13th update (step 34,844), restarted once in the launcher's resume role | `latest.txt` named the periodic checkpoint at 32,000; its sidecar carries the handoff 0.0003; after the restart the logged rate is 1.000 of the registered cosine and `curve --final` reads OK across it; one "No persisted handoff_lr" line in two starts |
| `crash` | the same, an exception raised inside `learn()` at its 13th update, restarted once the same way | **§5.4's VOID case on a real process.** The pin saved `final_model_exception.zip` with no sidecar and moved `latest.txt` to it; main's launcher code (`find_latest_checkpoint`, `resume_child_args`) resumed it; the restarted process took the optimizer's decayed rate 1.526e-04 as a NEW handoff and wrote it to its later sidecars; the logged rate after it is 0.514 of the registered cosine. `curve` FAILS (7 rows off, 6 sidecars with the wrong handoff), `starts` FAILS naming the crash save, and the log holds TWO "No persisted handoff_lr" lines |
| `ctl2`, `cos2` | the pair again to 16,000 steps with an argv of the launcher's shape (a recipe flag typed on both sides, an absolute `--run-dir`) | `config_diff.py metadata` reads `CONFIG-DIFF OK` on two REAL records of the pin, 209 keys: the differing keys are exactly §4.3's seven, each moved as registered |

- **Which dump a logged rate lands in (§12 item 2): one rollout end late.** A `train/learning_rate` row dumped at a
  rollout end carries the rate the cosine installed at the rollout end BEFORE it (24 of 25 rows; the final dump holds
  two rows, the second on its own step). `train/lr_annealing` is on its own step (25 of 25) and has a row one dump
  before the first `train/learning_rate` row. The first rate row therefore carries the cosine at the first rollout
  end, which is neither the fork step nor a rate row's step; it lies inside C2's band. The registered band (two rows)
  holds both; it is not changed.
- **The config guard on a trainer-typed argv.** On `ctl` against `cos` (started as the trainer is started by hand:
  no recipe flag typed in the control, no `--run-dir`) the guard FAILS, in exactly two ways and no other: `run_dir` is
  None on both sides, and a control that typed no recipe flag records no `_recipe_typed` key at all (so the fork's
  `_explicit_flags` gains that name too). Neither can occur under the launcher, which always passes an absolute
  `--run-dir` and hands its restored recipe knobs to the child typed; `ctl2` / `cos2` are that shape and read OK.
- **After a restart the config guard FAILS, as §4.3 registers:** on `kill` and `crash` the record names another
  `model`, the role `restart`, a `run_dir`, and re-sourced inherited rows.
- **What the driver's start check would have done on `crash`:** the restart's `--model` is the crash save, so
  item 2's check stops the launcher at that start.

**What a CPU smoke at this size does not show.** It is one debug env set (32 envs) on the CPU with the eager
inference backend: updates of about 2,045 steps and 5 epochs where the launch has 98,304 and 10; no compiled learner
and no warm start (`--debug` bypasses both); no CUDA, so none of the card's numerics gates (the fp32 canary and
sentinel) ran, though the trunk was fp32 as in the launch; no self-play pool and no magnet (`self_play` false,
`magnet_kl_coef` 0, `ent_coef` 0.02: not the swap recipe), so how a vanishing rate meets the magnet's pull and K9(b)
is untested; a fresh 8,194-step parent, not a 460M network; a cosine over 25 updates from 0.0003, not over 203 from
6.98e-05; no in-loop evaluation; and **no launcher**: each process was started through `smoke_entry.py`, so the
launcher's 41 restored knobs, its supervision and its GPU-health probes did not run (the restart argv was built by
the launcher's own two functions). The two deaths were injected around the learner's `train()` (a SIGKILL of the
process; a `RuntimeError`); the callback, the checkpoint writers, the sidecar reader and the exception handler are the
pin's files, untouched.

**2. The launch driver** ([`launch_driver.sh`](launch_driver.sh), [`driver_rehearsal.sh`](driver_rehearsal.sh),
[`driver_rehearsal.log`](driver_rehearsal.log)). H1's driver with the names and the flags changed, and three
additions for a decaying schedule:

- **A check at every start.** The launcher runs in its own process group. Each `Child PID … started` line's child argv
  is read from the kernel within two seconds and recorded, and `lever_guard.py starts` runs on the record at once. A
  start that was not handed both schedule flags, a first start whose `--model` is not a registered parent, or a
  restart whose `--model` is `final_model_exception.zip`, lies outside the fork's run dir, or has a sidecar without
  the handoff 6.977041180841337e-05, is a VOID start: the driver stops the launcher's process group and HOLDs.
- **The registered counts of §5.3** in the launcher log at the first save and at the end (counts only): one cosine
  line a start, no `[AdaptiveLR]` line, exactly one "No persisted handoff_lr on resume" line, the magnet and
  evaluation-regime lines once a start, no void string.
- **Subcommands for §5.3's schedule:** `first-save N` (config, record, curve so far, starts, counts), `curve N` (every
  agent wake), `guards N` (the end, `curve --final`), `boundary N` (H1's step, unchanged, run outside a CPU lane
  because the thin planner refuses inside one).

`run <lease token file> <lease owner>` also refuses while the GPU-fault marker is present, and never relaunches or
resumes a fork whose run dir exists without a final. **Rehearsed on a stand-in** (exit 0): the guards and counts
read OK on a stand-in fork run dir (the control's real record with a COOL launch's changes, G3 fork 3's real
sidecars carrying the handoff, the registered cosine at the control's real 203 row steps logged one dump late); an
`[AdaptiveLR]` line and a second no-handoff line each HOLD; the boundary step waited out a process in the run dir and
thinned 20 checkpoints to the two 10M nodes with the four kept files unchanged; and the driver's own `launch`
function, on a stand-in launcher with real child processes, let a sound restart run to exit 0 and stopped the
launcher's group within 2 to 8 seconds on a restart from the crash save, on a restart from a sidecar without the
handoff, and on a start without `--anneal-min-lr`. **Its launch path with the real launcher runs for the first time
at the launch.**

**3. The Kakuna spec** ([`read_spec_kakuna.json`](read_spec_kakuna.json), sha256
`523c82bcee43ed48532ab9e0d406f2834b9c73d1574640696c6d5df2c27a54b7`, written by [`make_spec.py`](make_spec.py)). H1's
spec with the rows renamed. Field by field it differs from H1's in the arm's names (the models, the contrasts
`cool_U` / `cool_home` / `cool_F` / `cool_H` / `cool_P`, the net `cool_net`), the read name
(`cool_kakuna_2026-12-22`), the path of this file, the note, the slot root
(`/home/goodlad/gen3ai_archive/cool/kakuna_slots/cool_s738N`) with its marker line, **the unit seeds 940–979** and
the seed of the rule's two REPORTED bootstraps (20261222). The control files are pinned at §3's sha256; the panels,
the opponent, the rule `b1_kakuna`, the level, 800 games a file a panel and the pin are H1's.
**`python -m main.reads check-spec` at the read pin: exit 0 with `play_path_differs_at_head: 0`**
([`check_spec_at_pin.txt`](check_spec_at_pin.txt)), from the clean checkout
`/home/goodlad/dev/gen3ai-reads/x72_kakuna_15136b61` (its head the pin, its tree clean before and after). It runs
that far without the trained forks; no slot directory exists, and `make_files.py slots` makes them in the files
amendment. [`cool_tools_test.py`](cool_tools_test.py) now holds the committed spec to its writer and to H1's, runs
`cool_rule.py verdict` on a stand-in record shaped by it (each label of §9's table, and each VOID), and shows the
spec's `final` references settle on the slots `make_files.py slots` fills on stand-in directories.

**4. One correction to a registered tool, which implements the registered rule.** §4.4's S says "the first start's
`--model` is the parent's final". `lever_guard.py starts` checked that only when its caller passed the parents, and
its command line passed none. It now passes the three registered parents (`PARENTS`). No other line of the guard
changed; [`cool_guards_test.py`](cool_guards_test.py) pins it.

**5. A bounded look at banked records, on the orchestrator's instruction (§12 item 11): no run at the swap's pin
shows a resume from a crash save.** Read: file names and dates in the run dirs, `latest.txt`, and the names and step
ranges in `metadata.json`'s `snapshot_history` and `pin_history`; no log text. Of the fourteen run dirs (X72's,
X74's and X76's three lineages each, G3's three forks, H1's forks 1 and 2), **none holds a
`final_model_exception.zip`**, every `latest.txt` names `final_model.zip`, every `snapshot_history` holds periodic
checkpoints only, and every `pin_history` is one unbroken step range. Thirteen hold no launcher crash record. The
fourteenth, `rb_x74_swapdose_s7371`, holds two of 2026-12-05 beside a `final_model_canary_fatal.zip` of the same
hour: the startup numerics stop X74's own record discloses, a different save from the crash save. **Limits:** an
exception save writes no history entry, so the evidence is the file's absence, and a tool that removed such a file
would hide it (the thinning tool names no such file); which zip X74's lineage 1 resumed after that stop is not
settled by these records and was not pursued.

**6. Executed for this amendment**, all on the CPU: the smoke (item 1); `driver_rehearsal.sh` (exit 0);
`make_spec.py`; `check-spec` at the read pin (exit 0); the tests of this directory (76, of which 56 in
`cool_guards_test.py` and 20 in `cool_tools_test.py`) and of `src/main/refcal`; the static tier. Nothing was created under `models/` or under
`/home/goodlad/gen3ai_archive/cool/`. The smoke's checkout and run dirs stay under `~/.cache/gen3ai/cool_smoke/`
(about 2.0 GiB) until the orchestrator releases them.

**7. The GO conditions of §5.2 after this amendment.** MET: G4 (this amendment), G9 (the smoke). Still open, none
of them an agent's to meet alone: G1 (the orchestrator's GO), G2 (H1's gate and H2's legs first; H1's second round
first if H1 reads `AHEAD`), **G3 (the reboot, a healthy card, and the fault marker cleared by a human)**, G5 (the
lease), G6 (the parents and the control re-hashed before the first launch), **G7 (a dry run that exits 0 from a
nice-0 shell with the card visible; the driver checks its lines)**, G8 (free disk).

**8. UNVERIFIED after this amendment.** (a) The cosine under the REAL launch shape: 98,304-step updates, the
compiled learner on the card, the swap's magnet, the self-play pool, a 460M network. The loop code is the same; the
smoke's shape is not. Fork 1's first-save guards remain the first evidence at that shape. (b) The driver's launch
path and its start check under the real launcher (rehearsed on a stand-in launcher only). (c) That the launcher's
record of a fork differs from the control's in exactly §4.3's seven keys: shown on real records of a launcher-shaped
argv, not on a launcher's. (d) `archive`, `arm` and `slots` on real forks, `cool_rule.py gate` and `verdict` on real
reports and a real record. (e) §12 items 3, 5, 6, 7 and 8, unchanged.

### Amendment 1 (2026-12-24): G3 met on the owner's word, and the home72 alias disclosed, before any training step of a COOL fork

Written after the reboot, **before any training step of a COOL fork and any game of either meter** (`models/` holds no
`rb_cool_*` directory). It records two facts and changes no rule: no line of §4, §5.3's VOID list, §5.4, §6's
statistic, floor, classes, bar, pairs, panels, references or seed, §8's panels, seeds or game counts, §9's table, or
any tool or spec in this directory. `read_spec_kakuna.json` keeps its sha256 (`523c82bc…a54b7`, Amendment 0 item 3).

**1. The GPU fault, the reboot and the clearing of the marker (§5.2 G3).**

- **The fault.** At 17:12:54 PST on 2026-12-21 the card's firmware stopped answering while H1's third fork
  (`rb_h1_oppt_s7383`) trained: GSP heartbeat timeouts, Xid 175 and Xid 154 ("GPU Reset Required") at 17:13:24 to
  17:13:27. The launcher wrote the marker `~/.local/state/gen3ai/gpu_fault.json` at 17:15:16. No COOL process existed.
- **The reboot.** The owner rebooted the box; the boot is at **17:19:47 PST on 2026-12-24** (`uptime -s`).
- **The clear.** At **17:20:20** the orchestrator (session gen3ai-42) ran `python -m utils.gpu_health clear` after the
  probe read OK, with the reason "owner rebooted 2026-12-24 17:19:47; probe OK; rb_h1_oppt_s7383 resumes from
  checkpoint_479000119 (17:00:14, before the first fault line 17:12:54)" (the marker's history,
  `~/.local/state/gen3ai/gpu_fault_history.jsonl`). **The orchestrator cleared it BEFORE the owner was asked.** As §5.2
  G3 is written ("cleared BY A HUMAN … No agent clears it") that act did not meet G3; the training session pointed
  that out, and the orchestrator declined to rule its own act as meeting it and put the question to the owner.
- **The owner's answer, in their own words, 2026-12-24** (given in the orchestrator's session after being told the
  orchestrator had cleared the marker, and relayed verbatim): *"honestly, you can always just clear it. Like, you know
  my intent, which is the high throughput research lab that we are, etc."*
- **The ruling.** The orchestrator takes that answer as **G3 MET** for this registration, and as standing permission
  for the orchestrator to clear the marker once the card reads OK. G3's other two parts stand as written and are met:
  the reboot, and `utils.gpu_health` reading OK. What a FUTURE fault means for COOL is unchanged: the driver's `run`
  still refuses while the marker is present (`launch_driver.sh`, byte for byte as Amendment 0 landed it), and a fork
  stopped by a fault is §5.4's resume, a dated amendment and the orchestrator's ruling.

**2. The home72 panel holds one team under two file names, and the Kakuna spec declares no `team_aliases` (§8).**

- **What it is** (`designs/tools/reads.md`, rule `b1_kakuna`; found 2026-12-24 in `c5cd1f585`). On home72 one team
  sits under two file names (`dbbfac7bd5` and `63eda9d8d491d6a4`). Our side labels a draw by its packed team, the peer
  by its file, so without an alias the rule's team clustering splits that team's games into two clusters. The rule now
  REQUIRES `team_aliases` of a NEW spec with a home72 panel, and says a registered spec is not amended for it. This
  spec was written on 2026-12-22, before the requirement, and declares none.
- **What it touches: the interval of `cool_home` only.** Aliasing regroups clusters; it moves no game and no score.
  So `cool_home`'s point, `cool_U` (the three U panels hold no aliased team) and `cool_net`'s point (a sum of the two
  points) are unchanged. Measured on Z12 (2026-12-24): `cand_home` at 6.86 pp reads [0.62, 13.10] without the alias and
  [0.70, 13.02] with it, the dyadic standard error 2.137 against 2.097 pp: **about 0.08 pp a side**, the point, the
  class, `cand_U` and the net unchanged.
- **Why no label can move.** §9's labels read `cool_U`'s class and `cool_net`'s sign, never `cool_home`'s class
  (§8.2: `cool_home` decides nothing alone). The spec is not changed; `cool_home`'s interval is REPORTED as the rule
  computes it on this spec, with this disclosure beside it.

**3. The GO conditions after this amendment.** MET: G3 (item 1), G4 and G9 (Amendment 0). **G6 checked early**
(2026-12-24, on the CPU, read-only): the three parents' `final_model.zip` hash to H1's and G3's committed sha256
(`86382132…0b77b18`, `f9ca2dd0…742a9c`, `e1f7ba5c…e77735c`) and `make_files.py check` exits 0 (three control rows and
seven references equal `files.json`); it is re-run immediately before fork 1. Still open: G1 (the orchestrator's GO),
G2 (H1's gate read, H2 read; H1's second round first if H1 reads `AHEAD`), G5 (the lease), G6 at the launch, G7 (a
dry run that exits 0 with the card visible), G8 (free disk; 161 GiB free on 2026-12-24 against 21.13 GiB required).

### Amendment 2 (2026-12-24): §5.3's cosine, no-handoff and controller counts read the child's log, during fork 1 and before its end

Written while fork 1 (`rb_cool_s7381`, started 19:40:43 PST on 2026-12-24) trains, **before its end, before forks 2
and 3 and before any game of either meter.** It moves where three of §5.3's registered counts are READ; it changes no
expected number, no guard of §4.3 or §4.4, no VOID condition, nothing of §5.4, §6, §8 or §9.

**1. What happened.** At fork 1's first save (`checkpoint_461000100`, 19:59:11) `launch_driver.sh first-save 1` ran
§5.3's guards. `config_diff.py metadata` read `CONFIG-DIFF OK` over 210 keys; `lever_guard.py record`, `curve` (every
logged rate on the registered cosine from 6.9770e-05) and `starts` each read `LEVER-GUARD OK`. The driver's count of
§5.3's lines then FAILED: "0 '[TwoPhaseLR] Phase 2 (cosine)' line(s) for 1 start(s); 0 'No persisted handoff_lr on
resume' line(s)". **The FAIL was false.** At this pin the trainer prints its `[TwoPhaseLR]` lines into its own output,
which main's launcher writes to the run's `launcher_child.full.log`; the launcher's log relays none of them (it prints
its own "▶️ Resuming TwoPhaseLR Phase 2 (cosine) at LR 6.98e-05 … (handoff=6.98e-05, …)"). Counted in the two files:
the launcher log holds 1 child start, 0 cosine, 0 no-handoff and 0 `[AdaptiveLR]` lines; `launcher_child.full.log`
holds exactly 1 `[TwoPhaseLR] Phase 2 (cosine)` line, exactly 1 "No persisted handoff_lr on resume; using optimizer LR
6.98e-05 as cosine start." and 0 `[AdaptiveLR]`. So the registered facts held; the check read the wrong file. This is
**Amendment 0's UNVERIFIED item 8(b)**: the smoke ran without a launcher and the driver's rehearsal used a stand-in
launcher log that carried the trainer's lines. §5.3 lists no count FAIL as a stop, so fork 1 trained on.

**2. The ruling** (the orchestrator, session gen3ai-42, 2026-12-24, who re-counted the two files itself). Fork 1 is not
VOID. It was made **from log COUNTS and config records alone: no evaluation or win text of any run was read.**

- The `[TwoPhaseLR] Phase 2 (cosine)`, "No persisted handoff_lr on resume" and `[AdaptiveLR]` counts read the run's
  `launcher_child.full.log`; `[AdaptiveLR]` = 0 stays required in the launcher log as well. **The expected numbers do
  not change:** one cosine line a start, exactly one no-handoff line a fork, no controller line. The start, magnet,
  evaluation-regime and void-string counts stay on the launcher log.
- **A missing or empty child log is a FAIL, never a zero that passes.**
- **Across a restart the child log is appended, not truncated** (main's `src/main/launcher/child.py`,
  `_RotatingChildLog`: opened with mode `"a"`). It ROTATES at 64 MiB to `.1` … `.7`, deleting what was at `.7`, so
  the count reads every generation, oldest first, and a `.7` is a FAIL (a generation may be gone). The launcher that
  writes it is main's at launch, not the pin's.

**3. The fix** ([`launch_driver.sh`](launch_driver.sh) `count_problems`, a `child_cat` helper; pinned by
[`cool_driver_counts_test.py`](cool_driver_counts_test.py)). Its fixtures are fork 1's REAL counted lines
([`counts_fixture_s7381_launcher.log`](counts_fixture_s7381_launcher.log),
[`counts_fixture_s7381_child.log`](counts_fixture_s7381_child.log); no evaluation or win line). They read as
registered; a planted second no-handoff line, a planted `[AdaptiveLR]` line in the child log, the same in the launcher
log, a missing and an empty child log, a `.7` generation and a second start without its cosine line each HOLD; the
generations are read oldest first. Run on fork 1's live logs with the fixed driver: "1 start(s), 1 cosine line(s) and
1 no-handoff line(s) in the child log, 0 + 0 controller line(s)", no problem. No other line of the driver changed.

**4. The running driver is not touched.** The driver started at 19:40:37 (process group 333327) holds the old
`launch_driver.sh` open as its script (`/proc/333327/fd/255`); a git checkout writes a changed file as a NEW inode and
leaves an open one alone (checked before landing, and on this path after). It will HOLD at fork 1's end on the old
count. Then the fixed driver is started under the same lease: it SKIPs fork 1 (its final at the target), runs fork 1's
end guards (`guards 1 final`) on the fixed count, and goes on to the boundary step and fork 2. The card's gap is the
minutes between the HOLD and the restart. The fixed driver counts launcher wall from zero, so the agent adds
fork 1's launcher wall to it for §10's 19.0 GPU-h hard stop.

### Amendment 3 (2026-12-25, the files amendment of §5.5): the three forks ended; their finals are FIXED before any game

It completes [`files.json`](files.json) and fills the Kakuna slots. It changes no rule, bar, seed, panel or pair count.
The record of the training window is [`record_training/`](record_training/): the driver's status lines
(`driver.status.txt`), every guard log of every fork at its start, first save, wakes and final, the recorded child
argv of each start, the boundary hashes of forks 1 and 2, and each fork's `finals.json`.

1. **The three forks:**

   | fork | launched (PST) | launcher wall | final step (control's) | newest checkpoint before the final | `final_model.zip` sha256 (archive copy) |
   |---|---|---:|---:|---:|---|
   | `rb_cool_s7381` | 12-24 19:40:43 | 18,325 s | 480,050,988 (480,052,004) | 50,785 steps | `f5dc1bc3cdeb59d4955c788658f5d7361efe819c85b56e1753b3774e787d9776` |
   | `rb_cool_s7382` | 12-25 00:48:02 | 18,309 s | 480,025,362 (480,025,390) | 25,340 steps | `e5b30d0e439557ced529b075fd7e2ef9f366a4eee7646400cb575ec149b67055` |
   | `rb_cool_s7383` | 12-25 05:54:10 | 17,709 s | 480,026,398 (480,026,231) | 26,289 steps | `08bc48559ba8e6c3a66f9d70c8c489b9472a0b17ed0d962fca6b052dc28bbed8` |

   **54,343 s = 15.10 GPU-h of launcher wall** (§10 priced ≈ 15.8; the hard stop is 19.0). One start a fork: no
   restart, no crash save, no resume. The longest launch took 5.09 h (the 7.0 h stop was checked by hand at every wake,
   at most 56 minutes apart). The driver that finished counts 36,018 s, forks 2 and 3; fork 1's 18,325 s ran under the
   first driver (Amendment 2, item 4), and the sum is the agent's.
2. **§5.3's guards, at each fork's start, first save and final, and §4.4's `curve` at every wake: all OK.** On every
   fork: CONFIG-DIFF OK over 210 keys (the only differences the run's name and directory, the schedule and the derived
   keys that name it); the effective-lever guard OK on the record, on every start and on the logged rate (every logged
   rate on the registered cosine from 6.9770e-05); the counts as registered, read as Amendment 2 rules: 1 start,
   1 cosine line and 1 no-handoff line in the child log, 0 + 0 controller lines (child + launcher). The first driver's
   two HOLD lines on fork 1 (its first save and its final) are the false FAIL of Amendment 2 and stand in
   `driver.status.txt` as written; the fixed driver's fork-1 final guards read OK. **No fork is VOID.**
3. **First-hour throughput** (steps per second between consecutive checkpoints, the best pair, X76's measure):
   1,150 / 1,138 / 1,160 against X76 round 1's 1,107 to 1,117 and X76's later rounds' 1,169 to 1,190 on the same shape.
   Within 5 % on every fork, so the Foul Play R1 read on the agent cores was never held.
4. **`make_files.py archive`:** each fork's four files copied to
   `/home/goodlad/gen3ai_archive/cool/finals/rb_cool_s738N/` with a `finals.json`, hashed before and after. For forks 1
   and 2 the four hashes equal the record the boundary step wrote before thinning; fork 3 is not thinned (§5.5's
   boundary step runs after forks 1 and 2 only).
5. **`make_files.py arm`:** [`files.json`](files.json) (sha256
   `76bd03a2e281802d9adb08c41acc164c97a0af02905bacefa156a5d23741e7a6`) holds six rows and seven references;
   `make_files.py check` re-hashed all 13 before this landed ("6 rows and 7 references re-hashed: all equal the
   manifest"). §7 item 2's checks run in their order after it lands, under the lease: `make_files.py check`,
   `cool_rule.py selfcheck`, `python -m main.refcal.cross load-check --registration cool`, then the three U legs.
6. **`make_files.py slots`:** the three Kakuna slots under `/home/goodlad/gen3ai_archive/cool/kakuna_slots/` hold the
   finals at the manifest's sha256. No Kakuna game is played unless the gate reads `AHEAD`, and then only on the
   orchestrator's ruling (its order of 2026-12-25: the class is sent to it first, whatever it is).
7. **Disclosures of the training window.**
   - The card sat idle between forks: 114 s from fork 1's end to fork 2's start (13 s of it between the first driver's
     HOLD and the fixed driver's start, the rest its guards and boundary), and 59 s from fork 2's end to fork 3's.
   - CPU neighbours on the agent cores throughout: the Foul Play R1 read, the Chrome add-on demo, the PLAIN-1
     registration agent and a throughput build agent; from about 07:00 on 12-25 the owner's demo on this machine. The
     trainer kept its cores (item 3).
   - Commits landed on `main` during the window (other registrations' and docs); none touched this folder after
     Amendment 2 or the cross's registration entry.
   - No evaluation or win text of any fork was read. The only status lines a word filter matched are the boundary
     step's count of snapshot-pool files removed (0).
   - No rehearsal of the cross was played (§7 allows one and does not require it).

## 15. The gate (2026-12-25): `AHEAD`; the Kakuna read is next, not before 2026-12-27 11:00

**The gate reads `AHEAD`: D = +1.53 pp [+0.73, +2.32] (90 %), all three pairs positive. The registered next step is the
Kakuna read (§8).** This is a lead on the in-house score on unfamiliar teams. It is not a Kakuna gain, and it is not a
claim that this schedule beats the usual controller in general (§9's "never licensed"). The label is §9's and waits for
the Kakuna read. The record is [`record/`](record/): the four legs' `report.json`, `gate.json` (the registered class,
written once from the three U legs before the pool leg began), `gate_with_pool.json` (the same class, D, interval and
pairs, with the REPORTED pool block), the status lines, and the two scripts that ran them.

- **What was played.** §7 item 2 in its order, after Amendment 3 landed (`6f69daaaa`): `make_files.py check` (13 files
  equal the manifest), `cool_rule.py selfcheck` (PASS), `python -m main.refcal.cross load-check --registration cool`
  (all 13 load at pin `15136b61`, on the CPU). Then the three U legs on the card at pin `15136b61` from the clean
  checkout, both arms on schedule seed 2, 42 cells × 500 mirrored pairs each, 126,000 games, every cell whole, three
  distinct regimes (`0c972bc06eab468f`, `04c74bb478c5f351`, `88f0de6fbb7e15a9`), one venue (cuda, graph); 10:53 to 12:07
  PST (1,487 + 1,436 + 1,514 s). Then the pool leg, 42,000 games (1,628 s, regime `adfdbee824c9eb0a`, ended 12:34:23).
  One look a leg; no leg was resumed or replayed. Blind: no cell, row mean or grand mean was read before `cool_rule.py
  gate` had written its file at 12:07:15.
- **The statistic.** H in pp, 21 cells a file:

  | lineage | `ctl` (X76 round 1) | `cool` (the COOL fork) | d_N |
  |---|---:|---:|---:|
  | 1 (s7381) | 52.85 | 54.80 | +1.95 |
  | 2 (s7382) | 54.01 | 55.36 | +1.35 |
  | 3 (s7383) | 53.99 | 55.26 | +1.27 |

  D = +1.525; s² = 0.138 pp², so s² / 3 = 0.046 is under the floor 0.233 and the floor ran (no `SAMPLE-WIDER`); the
  game-noise variance V_GAME 0.066 pp²; SE 0.483, half-width 0.79 pp; no end at the boundary.
- **REPORTED, deciding nothing.** The Student-t interval on 2 df: [+0.90, +2.15]. The pair-redraw bootstrap (files fixed,
  10,000 draws, seed 20261222): [+1.11, +1.95]. D by panel: `forum72` +1.37, `heldout72_hpfix` +1.54, `p72` +1.67. D × G1's
  slope b_S: about +0.83 Kakuna pp (the products of the interval ends run +0.21 to +1.68): what the gate predicts for
  `cool_U`, never a class (§9's proxy line is read only after the Kakuna read). **The pool leg** (familiar teams, 7 cells
  a file): D = +0.96 pp [−0.05, +1.97], pairs +0.36 / +1.46 / +1.07.
- **The control was played fresh.** On seed 2 the control's cells are new games beside the forks' (§6.1). Its H here
  (52.85 / 54.01 / 53.99) is a different draw from its H in H1's gate on seed 1 (53.72 / 53.32 / 54.58); the gate reads
  only the pairs' differences.
- **Cost.** Training 15.10 GPU-h (Amendment 3), the cross 1.68 GPU-h (6,065 s), **16.78 GPU-h in all**; no hard stop was
  reached. The lease was released at 12:34:24 PST and read FREE.

**The Kakuna read: ready, and held by the orchestrator's ruling.** The orchestrator approved it in principle on
2026-12-25 and set its start no earlier than Sunday 2026-12-27 11:00, because of the owner's demo and its service on the
agent cores; it will name the start and the number of units at once. Nothing of §8 changes. Re-checked on 2026-12-25 on the CPU,
after the gate: the unit seeds by §8.1's rule are still **940–979** (no committed spec names one, no archived cell carries
one; [`record/unit_seeds_check_2026-12-25.log`](record/unit_seeds_check_2026-12-25.log)); `python -m main.reads
check-spec` from the clean checkout at the read pin exits 0 with `play_path_differs_at_head: 0`, its output identical to
the registered [`check_spec_at_pin.txt`](check_spec_at_pin.txt), the checkout clean before and after
([`record/check_spec_at_pin_2026-12-25.txt`](record/check_spec_at_pin_2026-12-25.txt)); the three slots hold the
manifest's sha256 with their marker (Amendment 3, item 6). The swap's pin checkout (`pin_9e97cad5`) and the read pin's
checkout are kept until the Kakuna read is over.

## 16. The verdict (2026-12-28): `CANDIDATE (U NOT RESOLVED)`; ahead in-house, not resolved against Kakuna

**The label is `CANDIDATE (U NOT RESOLVED)`. This is NOT a resolved Kakuna gain.** The gate is `AHEAD` (§15), the Kakuna
net is ≥ 0, and `cool_U` is SPANS-ZERO: +1.63 pp [−0.76, +4.01] (90 %). Nothing is adopted and `designs/baselines.json`
does not move.

The record is [`record/kakuna_read.json`](record/kakuna_read.json) (sha256 `e4124413…da80a`, byte for byte the state's own
record) and [`record/verdict.json`](record/verdict.json). `cool_rule.py verdict` was run once on the read's files by the
orchestrator, then re-run on the committed copies against [`record/gate.json`](record/gate.json): exit 0, the same bytes.
`python -m main.reads check-record` on the committed copy: OK.

**What was played.** §8.1's spec unchanged (sha256 `523c82bc…a54b7`): six files × `forum72`, `heldout72_hpfix`, `p72` and
`home72` × 40 unit seeds (940–979), 960 of 960 units, 19,200 games, rule `b1_kakuna`, regime `eb565bf20ca656ed`, from the
clean checkout at the read pin `15136b61`. The six models carry `files.json`'s sha256. One supervisor life, three units
at once, 2026-12-27 11:03:39 to 2026-12-28 04:51:20 PST; no unit uncounted, no resume, no re-pin. `check-spec` before the
start printed the registered [`check_spec_at_pin.txt`](check_spec_at_pin.txt). One look, after the last unit.

**The statistics** (§8.2; 90 %, the rule's two-way seeds × teams interval, the wider of its two team schemes; none at a
boundary):

| name | psi (pp) | interval | class or sign |
|---|---:|---|---|
| `cool_U` | +1.63 | [−0.76, +4.01] | SPANS-ZERO |
| `cool_home` | +2.75 | [−1.26, +6.76] | SPANS-ZERO |
| `cool_net` = `cool_home` + `cool_U` | +4.38 | reported [−0.13, +8.88] | sign `>= 0` |
| `cool_F` (REPORTED) | −0.25 | [−4.37, +3.87] | SPANS-ZERO |
| `cool_H` (REPORTED) | +2.63 | [−1.40, +6.65] | SPANS-ZERO |
| `cool_P` (REPORTED) | +2.50 | [−1.88, +6.88] | SPANS-ZERO |

The net's class is the sign of its POINT and nothing more: its reported interval holds 0. `cool_U` came with a standard
error of 1.12 pp and a half-width of 2.38, against the 1.02 and 2.18 §8.3 expected, so the read was weak as registered.

**The home72 alias (Amendment 1, item 2).** The spec declares no `team_aliases`, so one home72 team held under two file
names counts as two clusters in `cool_home`'s interval above. It moves no point, not `cool_U`, and no label. The same
split enters the REPORTED interval of `cool_net`, which item 2 did not name; the net's sign is read off its point and is
untouched. The effect was about 0.08 pp a side on Z12's home72 contrast; it was not re-measured here.

**The proxy (REPORTED): `PROXY-NOT-CONTRADICTED`.** The gate predicted `cool_U` inside [+0.21, +1.68] pp; the rule's
interval [−0.76, +4.01] overlaps it. One-sided by construction and weak: an interval this wide would also overlap it if
the lever did nothing. It is not evidence that the cross tracks Kakuna.

**The three pairs, one by one** (points from the record's `run_scores`, pp; no interval is registered for a pair, and a
ranking of the forks is never licensed):

| pair | F | H | P72 | U | home72 | home72 + U |
|---|---:|---:|---:|---:|---:|---:|
| s7381 | +1.88 | +3.50 | +3.63 | +3.00 | +0.63 | +3.63 |
| s7382 | −1.63 | +4.00 | +1.88 | +1.42 | +4.38 | +5.79 |
| s7383 | −1.00 | +0.38 | +2.00 | +0.46 | +3.25 | +3.71 |

**Each arm's win rate against Kakuna** (%, a tie a non-win; three files, 2,400 games an arm a panel; descriptions: the
rule computes no interval for a single arm, so none is a reading against 50 % and none is a goal-(b) read):

| arm | F | H | P72 | U | home72 |
|---|---:|---:|---:|---:|---:|
| `cool` | 57.75 | 55.50 | 53.21 | **55.49** | **68.75** |
| `ctl` | 58.00 | 52.88 | 50.71 | **53.86** | **66.00** |

By file on U: `cool` 55.83 / 55.63 / 55.00, `ctl` 52.83 / 54.21 / 54.54 (s7381 / s7382 / s7383); on home72: `cool`
67.75 / 70.13 / 68.38, `ctl` 67.13 / 65.75 / 65.13. 14 ties and 82 games at our turn cap in 19,200.

**The guards.** `COMPLETE`, no inconclusive cell, `void` null. The re-derived guards checked all 960 units with no hit. On
the 240 home72 units the forced-end check reads `unavailable`, because this pin writes no capture there (the same as Z1 /
Z2's read at this pin): those units were judged by the in-tree guards, armed on every unit.

**What the label licenses, in §9's words.** "Ahead on the proxy and not negative against Kakuna. It licenses BATCH-LONG,
or a larger read; it is not a Kakuna gain and is never quoted as one. The same veto applies before any nomination": an
X71-style exploitability probe, not run. A licence is not a registration: nothing is registered, launched or nominated
here, and what comes next is the orchestrator's.

**What it never licenses (§9).** Adoption or a baseline move; "a cosine beats the KL controller" as a recipe claim (three
lineages of one ancestor, one schedule); a claim about another floor, start, length or shape, or about a line that is
not at its plateau; a claim that the noise reading is right; a ranking of the three forks; anything from the trainer's
own evaluation lines. It cannot say that the decay's shape matters, or that a constant lower rate would not do the same
(§1.2).

**Cost.** The Kakuna read: 64,061 s (17.8 h) of the anchor lane at three units at once, 0 GPU-h (§10 priced about 19 h).
The registration in all: 16.78 GPU-h (§15). The read's state (4.9 GiB) and the two pin checkouts are kept; releasing
them is the orchestrator's.
