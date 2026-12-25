# H1 OPP-T — do sharper self-play opponents lift the swap line on unfamiliar teams: PRE-REGISTRATION (2026-12-21)

**Tier: FULL. Status: REGISTERED by this file's landing commit, BLIND: before any training step of an H1 fork and
before any game of either meter.** No H1 fork exists (`models/` holds no `rb_h1_oppt_*` directory) and no file
trained at an opponent temperature other than 1.0 has played anything (§2). Nothing below changes after the first
training step except by a dated amendment written before the step or the game it governs. A verdict here can
close the last untested half of the one lever family with a positive record on the strongest line, or open it,
so it is a full registration (`../../README.md` § Registration tiers).

**What licenses it.** The research-programme review of 2026-12-21
([`reviews/next_card_2026-12-21.md`](../../reviews/next_card_2026-12-21.md)) ranks it first (its H1). G1 REF-CAL
read `TRACKS` on 2026-12-20 ([its PREREG](../g1_refcal_2026-12-19/PREREG.md) §7: "a fork lever may be registered
with this cross as the gate of its Kakuna read, the gate's own rule fixed by that registration"). The
orchestrator (session gen3ai-42) gave the GO and dispatched this unit to the leased agent `h1-opp-t`.

**The template is G3 SIXES** ([its PREREG](../g3_sixes_2026-12-20/PREREG.md) with Amendments T1, T2, T3 and 1). The
section numbers follow it. What differs: the lever; no side pin, corpus or pack oracle (§4 is the proof that the
temperature is the one difference, and the guard that it is EFFECTIVE); and the lessons of G3's three incidents
are built in before the launch (§4.3, §5.5, §10).

**Words.**

| code | meaning |
|---|---|
| Kakuna | Metamon's strongest public model; the goal meter is our win rate against it |
| U | the three registered panels of teams we never trained on: `forum72` (F), `heldout72_hpfix` (H), `p72` (P); 72 teams each |
| home72 | 72 of our training teams |
| the swap | the recipe `--ent-coef 0 --magnet-kl-coef 0.05` (the entropy bonus replaced by a pull toward a trailing copy of the policy); its three sibling lineages are the strongest line on the goal meter |
| the nominated finals | X74's three round-4 finals at 460M (`rb_x74_swapdose_s7371` / `s7372` / `s7373`), nominated to the owner and not adopted (`STATUS.md` §6 item 9): the three PARENTS here |
| the pool opponents | in training, nine episodes in ten are played against a snapshot of the lineage drawn from its self-play pool (the other tenth against scripted bots). The snapshot does not play its best move: it SAMPLES a move from its own policy |
| the temperature T | how that sample is drawn. T = 1.0 samples from the policy as it is; T = 0.5 squares the probabilities and renormalises, so likely moves become likelier and rare ones nearly vanish; T → 0 is the best move every time |
| `opt` / `ctl` | the two arms: `opt` = the three H1 forks (a parent + 20M with the pool opponents at T = 0.5); `ctl` = X76's three round-1 finals (the same parents + 20M with the pool opponents at T = 1.0) |
| the gate cross | G1's fixed-reference cross: a file against seven frozen references (X67's three finals, X70's four), both sides piloting a U panel, 500 mirrored pairs a cell |
| H[f] | a file's in-house score: the mean of its 21 gate cells (7 references × 3 panels), in pp |
| r = 1 | the owner's exchange rate between home72 and unfamiliar teams (`STATUS.md` §6 item 4): a lever is a candidate when Δ_home72 + Δ_U ≥ 0 against Kakuna |
| pp | percentage points of win rate |

---

## 0. One screen

| | |
|---|---|
| question | On the nominated finals, does +20M against pool opponents that sample at T = 0.5 raise play on unfamiliar teams, where +20M against pool opponents at T = 1.0 is the control? |
| the one lever | the pool opponents' sampling temperature: `--self-play-temp 0.5`, typed (the control's is 1.0) |
| arm | three forks, one a parent: `rb_h1_oppt_s7381` / `s7382` / `s7383`, 460M → 480,000,170 steps, at the swap's own pin `9e97cad5` |
| control (not trained here) | X76's banked round-1 finals: the same parents, seeds, target, pin and precision; archive copies, sha256 in §3 |
| meter 1, the GATE | the gate cross on U, six rows × seven references × three panels × 500 pairs = 126,000 games on the card at pin `15136b61`. D = the mean paired lead of `opt` over `ctl`, 90 % interval: `AHEAD` / `NOT-SEPARATED` / `BEHIND` (§6) |
| meter 2, only on `AHEAD` | Kakuna on U and on home72: six files × four panels × 40 unit seeds = 19,200 games, rule `b1_kakuna`, pin `15136b61` (§8) |
| candidate | iff the gate is `AHEAD`, the Kakuna net Δ_home72 + Δ_U is ≥ 0 (r = 1), and Δ_U is not NEGATIVE (§9) |
| price | ≈ 15.8 GPU-h of training, ≈ 1.2 GPU-h of gate cross, ≈ 0.4 of pool leg; hard stops 19.0 and 1.0 a leg (§10). Kakuna: CPU lanes, about 19 h at three units at once |

**How large the lever is, measured before this file landed (§4.5).** On 44,737 banked decisions of the three
parents, the policy plays its own best move 85.8 % of the time when sampled at T = 1.0 and 92.5 % at T = 0.5: the
pool opponents' off-best moves fall from 14.2 % to 7.5 %, about half. Nine training episodes in ten meet a pool
opponent. The lever is not inert, and it is far smaller than when it was proposed in September (37 % off-best).

**The gate's reach:** a 90 % half-width of 0.79 pp in-house; a true in-house lead of +1.5 pp reads `AHEAD` 87 to
100 times in 100, +1.0 pp 58 to 78, +0.5 pp 13 to 23 (§6.3). The review's GUESS for this lever is an in-house lead
of +0.5 pp (−0.5, +1.5) and about one chance in five of `AHEAD`. **The Kakuna read's reach:** ±2.2 pp on U
(§8.3). Both are stated before any game.

---

## 1. Why, and what it can and cannot say

- **The one family that moved the goal meter is policy sharpness, and only its regulariser half was run.**
  Against Kakuna on U one training change has an interval that excludes zero: removing the entropy bonus (the
  swap: +2.61 pp, then +3.33 pp at 380M). The recipe doc wrote the other half down on 2026-09-29
  (`endstate/design_learner_recipe.md` §3.19, arm A5; `EXPERIMENT_BACKLOG.md` §3, row X23 (b)): we are scored
  greedy against a greedy Kakuna and train against opponents that sample at T = 1.0, so the value head learns
  the win rate of sampled play; lower the OPPONENTS' temperature and leave the trainee's own rollout alone, which
  changes the data the trainee sees and not its regulariser. It was never run: no committed argv types a
  temperature other than 1.0 (the review's search; UNVERIFIED for runs with no committed argv).
- **Dose, team mix and opponent mix now all read flat on this line** (X76 `DOSE-BELOW-BAR`; G3 `NOT-SEPARATED`;
  G1's step (a) left G2 without a case). The review's §1.2 reading: a +20M fork of a network at its plateau
  changes what it trains ON, not what it is.
- **The control is free.** X76's round 1 carried the same three parents +20M at the unchanged recipe, pin, seeds
  and precision. Its finals are banked (§3). The lever is one typed flag at that pin, so no side pin is needed.

**It cannot say** that opponent temperature does nothing, on a class other than `AHEAD`: one temperature, one
dose, three sibling lineages of one ancestor, a policy that had already sharpened to 0.36 nats before the lever
was applied, a proxy calibrated in sample. It supports no goal claim and adopts nothing: Kakuna decides candidacy,
the owner decides a baseline. It is not the September proposal's test either: that was written for a diffuse
policy (1.01 nats, 37 % off-best), and §4.5 measures 14 % here.

**The proxy.** G1's licence covers this case in kind: a recipe fork of the swap family paired against a
same-parent control is what the slope was fitted on, and a term common to both arms cancels in the pair. As in
G3, Kakuna plays only when the proxy says `AHEAD`, so a proxy that wrongly reads "not ahead" is never caught
here (H2 XCAL is the two-sided test of the meter). §9 reports the comparison on `AHEAD`.

---

## 2. What was looked at before this file landed

- **Read, as inputs:** the review; G3's PREREG, amendments and committed tools (the template); G1's committed
  record (through `h1_rule.py noise`: its 47 files hold neither arm of this read); X76's and X74's archive
  `finals.json` and the control's three archived `metadata.json`; G3's three archived fork `metadata.json` (for
  §4.3's rehearsal: a record of configuration, no game); the parents' banked in-loop evaluation traces (§4.5: the
  trainee's own logits on its own decisions) and the entropy rows of their training logs. One line of the
  control's training log carrying an in-loop win rate was printed while looking for the self-play fraction; it
  is the control's own training telemetry, not a meter here.
- **Known, and not blind: the control's level on the gate cross.** G3's gate played these same three control
  files against the same references on the same panels on 2026-12-20; the review quotes their in-house scores
  (53.55, 53.76 and 53.87 pp). G3's record is on `main`. The control is played FRESH here (§6.1) and no G3 cell
  is reused. What is blind is every game of an `opt` file: none exists.
- **Not opened:** Z3's records; H2's legs; any state of a read still playing.
- **Run for this registration, CPU only, no game, nothing created under `models/`:** §4.5's measurement;
  `checkargs`, the launcher's dry run, the two config checks, the two guards' rehearsal, the driver's rehearsal
  on a stand-in run dir, the rule's self-check, noise and power (§4, §5, §6).
- **During training** the agent reads launcher status lines, the driver's status file, throughput and the guards
  of §5.3. A trainer's own evaluation lines (pool teams, in-house) are not a meter of this registration and are
  not read for a result.

---

## 3. The arm, and the control that is not trained

| lineage | parent (X74 round 4, 460M) | parent sha256 | `opt`: the H1 fork | `ctl`: X76's round-1 final (archive copy) | `ctl` step | `ctl` sha256 |
|---|---|---|---|---|---:|---|
| 1 | `rb_x74_swapdose_s7371/final_model.zip` | `86382132…0b77b18` | `rb_h1_oppt_s7381` | `x76_swap_dose/finals/r1/rb_x76_swapdose_s7381/final_model.zip` | 480,052,004 | `57373ac7f74553e7eba15bf43a2ba64c2eeb28fab14f29e2b0b7fde3ecd05fca` |
| 2 | `rb_x74_swapdose_s7372/final_model.zip` | `f9ca2dd0…742a9c` | `rb_h1_oppt_s7382` | `…/rb_x76_swapdose_s7382/final_model.zip` | 480,025,390 | `121acf2b4d041768468ab95e77eb6e2f793528d3c136681488b16bba079fd098` |
| 3 | `rb_x74_swapdose_s7373/final_model.zip` | `e1f7ba5c…e77735c` | `rb_h1_oppt_s7383` | `…/rb_x76_swapdose_s7383/final_model.zip` | 480,026,231 | `b8c2e696af86bc404eefbc3f365c466e08b5a275ce8249931447156fc2571a74` |

- **The control and the parents verify (executed 2026-12-21, 01:20 PST).** Each archive copy under
  `/home/goodlad/gen3ai_archive/x76_swap_dose/finals/r1/` and each parent's `final_model.zip` in its run dir
  hashes to the table's digest (the full parent digests are X74's Amendment 2's and G3's §3's). **The control
  files are never thinned, moved or modified by this unit.** The X76 run dirs themselves now hold the 620M finals;
  only the archive copies are the control.
- **Pairing.** A pair is one parent: the `opt` fork and the `ctl` file start from the same bytes, with the same
  typed seed (7381 / 7382 / 7383) and the same target step. A fork re-seeds the opponent pool in both arms.
- **The lever, in full:** `--self-play-temp 0.5`. In every training episode against a pool snapshot the
  snapshot's move is sampled at T = 0.5. Nothing else is typed that the control did not type.
- **Everything else is the parent's record, as in the control:** `--ent-coef 0`, `--magnet-kl-coef 0.05`, 10
  epochs, the fp32 trunk (typed, as X76 typed it), K9(b) `warn`, the 1M checkpoint cadence, a self-play fraction
  of 0.9, greedy in-loop sentinels, promotion at 0.55.
- **What the arms do not share, stated as limits.** The control trained on 2026-12-13 and the forks train eight
  days later on the same box and interpreter (the launcher checks the recorded torch). G3's forks stood in the
  same relation to this control.

---

## 4. The proof that the temperature is the only difference, and that it is effective

### 4.1 The pin

**`9e97cad5709da21a1f9d4d8846096c87eb17b1d0`** (tag `ce3d-pin-9e97cad5`): the pin every swap lineage trained at,
X76's round 1 included. The flag exists there (`src/main/train/parser/eval_subprocess.py`: "Sampling temperature
for self-play TRAINING opponents"), so the forks and the control share one pin and no commit separates them.

### 4.2 What the flag reaches at the pin (read in the pin's code, `git show 9e97cad5:<path>`)

| consumer | where | on this line |
|---|---|---|
| **the collector's pool routes** | `rust_env_opponents.OpponentPlan.from_args` gives every pool route `temperature=self_play_temp`; `PolicyOpponentServer.complete` draws the opponent's move with `keyed_draw.keyed_actions(logp, u, temperature)` (the live collector's mode is `keyed`, `rust_rollout/build.py`) | **the lever** |
| in-loop evaluation sentinels | `cycle_ledger.opponent_play`, `rust_eval/executor.py`: sampled at the temperature ONLY when `eval_sentinel_greedy` is false | OFF: the lineages record `eval_sentinel_greedy True` (inherited); sentinels play their best move whatever T |
| snapshot promotion | the 0.55 threshold on that greedy evaluation; `--promotion-sprt` passes the temperature to its own games | unchanged directly: the evaluation is greedy and `promotion_sprt` is False. Which snapshots a fork promotes still follows from its own weights, in both arms |
| the counterfactual fork arm | `rust_rollout/fork.py` replays a branch with the route's temperature | OFF: `fork_fraction` 0.0 |
| stable opponents, an exploiter | their own temperature flags, never this one | none on this line |

So on this line the flag changes one thing: how a pool snapshot's move is drawn in a training episode. The
review's second effect (sampled sentinels in the in-loop evaluation, promotion shifting with them) does not
apply: it holds only under `--no-eval-sentinel-greedy`. The trainee's own rollout is sampled at 1.0 in both arms.

**The matchup record does NOT carry the lever.** At the pin `MatchupSpec.from_args` builds the recorded
`opponent_play` temperature from `--stable-opponent-temp`, so a fork's `matchup_history` entry will read
`stochastic@1` and its matchup hash will equal the control's (`fb823b7177`). That is why §4.4 exists.

### 4.3 What was executed, on CPU, no game, nothing created under `models/`

- **`python -m main.checkargs --argv "<argv>" --pin 9e97cad5…`: exit 0, all three**
  ([`checkargs_h1_s7381.txt`](checkargs_h1_s7381.txt) and siblings; the argvs are
  [`argv_h1_s7381.txt`](argv_h1_s7381.txt) and siblings): 9 flags, 7 accepted by the pinned parser, 2
  launcher-owned, 0 unrecognized.
- **`python -m main.launcher --dry-run …`: exit 3, all three** ([`dryrun_h1_s7381.txt`](dryrun_h1_s7381.txt) and
  siblings), stopping at exactly the registering shell's own two refusals (the hidden card; nice 19), as X76's and
  G3's registrations did.
- **Against X76's round-1 launch** ([`dryrun_diff_vs_x76_r1.txt`](dryrun_diff_vs_x76_r1.txt): the banked X76
  outputs diffed line by line with H1's, per lineage): the dry runs differ only in the run dir, the checkout they
  ran from, the disk guard's figures of the day, and the restored-knob list: the control restores 41 knobs from
  its parent's record, `self_play_temp=1.0` among them, and hands them to the child typed; an H1 launch restores
  40, the same list without that one token, because its argv carries the flag. `checkargs` differs in its flag
  counts and in that same token. The pin, role, parent, steps (`→ +19,911,548` for lineage 1), seed and every
  recipe-surface line are identical.
- **The resolved config, key by key** ([`config_diff.py`](config_diff.py) `argv`,
  [`config_diff_argv.log`](config_diff_argv.log)): both argvs through the pin's own trainer parser, at a clean
  checkout of the pin, 190 keys compared a lineage. **The only differences are `run_name` and `self_play_temp`
  (1.0 → 0.5).**
- **The config guard, rehearsed on X76 round 1's records BEFORE the launch**
  ([`config_diff.py`](config_diff.py) `metadata`, [`guard_rehearsal.py`](guard_rehearsal.py),
  [`guard_rehearsal.log`](guard_rehearsal.log); pinned by [`config_diff_test.py`](config_diff_test.py)). G3's
  guard first met a real record after its launch and fired falsely on two derived keys (its Amendment T2). This
  one's expected set is written from the trainer's RECORD: the control's 210 `cli_args` keys. **The rule, exact:**
  the fork's recorded `cli_args` may differ from the control's in `run_name`, `run_dir` and `self_play_temp`
  (exactly 1.0 → 0.5) and in NOTHING else, with `_disk_guard` compared by its `status` and the two stringified
  sets compared as sets; `_explicit_flags` must hold `self_play_temp` on both sides (the launcher hands the
  child the flag in both arms); each recorded `_matchup_spec_hash` must be the hash the pin's own code computes
  from that side's recorded `_matchup_spec`; both recorded pins must be `9e97cad5`. The rehearsal, per lineage:
  the control against itself FAILs; a stand-in fork record (the control's with exactly what an H1 launch
  changes) reads `CONFIG-DIFF OK` over 210 keys; a stand-in recorded at 1.0, and one with a further differing
  key, FAIL; and **G3's three REAL fork records FAIL with exactly G3's own seven keys differing and no other**,
  which is the evidence that no key of a real record moves with the day, the box or the launch.
  `GUARD REHEARSAL PASS`.
- **After each fork's first save, and at its final,** the same `metadata` mode is run on the fork's record
  against the control's archived one (§5.3).

### 4.4 The effective-lever guard ([`lever_guard.py`](lever_guard.py), [`lever_probe_at_pin.py`](lever_probe_at_pin.py); pinned by [`lever_guard_test.py`](lever_guard_test.py))

The flag is not on the recipe surface (`checkargs` prints 34 knobs and not this one), no startup banner prints
it, and §4.2 shows the matchup record cannot carry it. A fork could therefore run at T = 1.0 with every other
guard green. The guard names where the record shows the temperature, and asks the pin's own code what it does
with the recorded arguments:

| | check | where it is read |
|---|---|---|
| R1 | `self_play_temp` is exactly 0.5 in the fork and 1.0 in the control; `self_play` is true | `metadata.json` `cli_args` (written at every save from the arguments the trainer ran with) |
| R2 | the fork's command types `--self-play-temp 0.5` once; the control's does not name the flag | `metadata.json` `original_command` (immutable) |
| R3 | the flag's other consumers are off and equal on both sides: `eval_sentinel_greedy` true, `promotion_sprt` false, `fork_fraction` 0.0, no stable opponent, no exploiter; the newest matchup entry is a `self_play` mix with greedy evaluation opponents | `cli_args`, `matchup_history` |
| R4 | the plan `OpponentPlan.from_args` builds from the recorded arguments has pool slots, every pool route stochastic at exactly that temperature and no other policy route; the opponent server's table reads `{"pool": T}` in `keyed` mode, not forced greedy; the server's draw at T, on a fixed four-action policy over an even grid of 100,000 uniforms, realises the policy sharpened to T within two counts an action and, at 0.5, sits at least 0.05 from the unsharpened one | executed with the `src` of a clean checkout of the pin (`~/.cache/gen3ai/h1_opp_t/pin_9e97cad5`, verified at each call) |
| S | every start of a fork's training process (crash restarts included) was handed the flag: the child's argv, read from the kernel by the launch driver within seconds of each `Child PID … started` line, carries `--self-play-temp 0.5` once; no restored-knob line of the launcher log lists `self_play_temp=` | `launch_s738N.childargv.txt`, `launch_s738N.launcher.log` |

`record` (R1 to R4, both sides) and `starts` (S) exit 1 on any failure: **that fork is VOID** (§5.3).
**Rehearsed before the launch** ([`guard_rehearsal.log`](guard_rehearsal.log)): on the control's three real
records R1 to R4 read OK at 1.0 (the pin's plan: 24 pool slots, all at 1.0; the draw exact); the control against
itself FAILs; a stand-in fork record reads OK at 0.5 through the pin's own code (pool routes and server table at
0.5; the grid draw realises the squared policy); a stand-in recorded at 1.0 FAILs. `starts` on G3's three
real launcher logs: one child start and one restored-knob line each, and each FAILs as it must (a restored
`self_play_temp=1.0`). **What the guard cannot show:** it does not observe a live opponent's draw. R4 executes the
pin's code on the recorded arguments; that the running process holds those arguments is S's and R1's.

### 4.5 How large the lever is on this line: the premise ([`premise_k1.py`](premise_k1.py), [`premise_k1.log`](premise_k1.log), [`premise_k1.json`](premise_k1.json))

Measured before registration, on the orchestrator's instruction (the review's K1 and its UNVERIFIED item 3), as
the condition for registering at all: a lever that left the opponents' play nearly unchanged would have been
stopped here. For a decision with legal-move probabilities p at T = 1.0, the probabilities at T = 0.5 are
p² / Σp², so both rates follow from p alone. Input: the three parents' banked in-loop evaluation traces of their
last three cycles (456M to 460M), games against pool sentinels: the trainee's own logits and legal mask at each of
its decisions. No game was played and no model loaded.

| | decisions | own best move at T = 1.0 | at T = 0.5 | entropy at T = 1.0 | at T = 0.5 |
|---|---:|---:|---:|---:|---:|
| lineage 1 (s7371) | 14,694 | 85.1 % | 92.2 % | 0.381 nats | 0.195 |
| lineage 2 (s7372) | 15,161 | 86.5 % | 93.0 % | 0.345 | 0.174 |
| lineage 3 (s7373) | 14,882 | 85.6 % | 92.4 % | 0.366 | 0.188 |
| pooled | 44,737 | **85.8 %** | **92.5 %** | 0.364 | 0.186 |

- Off-best moves fall from 14.2 % to 7.5 %. 52.8 % of decisions already have a best move at or above 0.95, where
  the temperature changes almost nothing; 14.4 % have it under 0.60, where a 60 / 40 choice becomes 69 / 31; 2 %
  have one legal move.
- **The states are representative in sharpness:** the parents' training logs record a rollout entropy of 0.36 to
  0.37 nats over their last 200 updates (sampled self-play states), against 0.364 here.
- **The lever's reach:** the control's training log records a self-play fraction of 0.9 at every cycle.
- **Limits.** The states come from evaluation games (both sides greedy), and the trace sample is loss-enriched by
  the trainer's quota (re-weighting each trace by its outcome's share moves no figure past the third decimal).
  The logits are the 460.0M evaluation-cycle policies, at most one update before each final. In a fork the pool
  holds the lineage's snapshots, not the parent alone. Over all evaluation opponents (bots included) the pooled
  rates are 84.0 % and 91.5 %.

The premise passed: 85.8 % is far under the 95 % at which the orchestrator would have stopped the unit.

---

## 5. The launches

### 5.1 The commands

```bash
# lineage N (1..3), one at a time in lineage order, from main, nice 0, the trainer cores, the GPU lease held
python -m main.launcher --restart-interval-hours 24 --pin-commit 9e97cad5709da21a1f9d4d8846096c87eb17b1d0 \
  --model /home/goodlad/dev/gen3ai/models/rb_x74_swapdose_s737N/final_model.zip \
  --steps 480000170 --device cuda --trunk-precision fp32 --seed 738N --run-name rb_h1_oppt_s738N \
  --self-play-temp 0.5
```

X76's round-1 command with one flag added and the run name changed. [`launch_driver.sh`](launch_driver.sh) runs
them (G3's third driver with the pin, the names and the flag): for each fork the launcher's dry run must exit 0
with the card visible, print the role, the pin, 40 restored knobs, `ent_coef 0.0`, `magnet_kl_coef 0.05` and
`trunk_precision 'fp32' (TYPED)`, and must NOT list `self_play_temp` among the restored knobs; the launch runs
detached, never under a timeout, at nice 0 on the trainer cores; a launch that does not end with exit 0 and a
final at the target is a HOLD and nothing further starts. The driver records each child's argv (§4.4, S), runs
§4.3's and §4.4's record guards at each fork's end (a FAIL is a HOLD) and then the boundary step (§5.5). No
interval restart falls inside a launch (24 h against about 5.3 h). The X74 and X76 run dirs are never written.

### 5.2 GO conditions

| | condition |
|---|---|
| G1 | this file is on `main`; the agent `h1-opp-t` holds the GPU lease; the card is empty |
| G2 | the three parents and the three control files hash to §3 (re-checked before the first launch; the dry run's role line) |
| G3 | the pin resolves in the repository and the lever guard's checkout is the clean pin; the dry run of the next launch exits 0 from a nice-0 shell; the driver runs from main's committed copy of this directory |
| G4 | free disk ≥ the dry run's REQUIRED figure before every launch (the launcher's own guard; 176 GiB free against 21 required at registration). Short ⇒ HOLD; nothing is deleted without the orchestrator's ruling |

### 5.3 What every start must show, VOID, HOLD

**At every start** (checked by the agent within 60 minutes of every start of a training process, crash restarts
included): the magnet line "beside the entropy bonus (ent_coef 0; …" in the launcher log (X76 §4.3's `expect`);
the line `[EVAL REGIME] eval sentinels GREEDY + symmetric teams`; the child-argv record's line for that start
carrying `--self-play-temp 0.5`; a restored-knob line without `self_play_temp=`; none of X76's void strings
(`ent_coef   | 0.05 `, `ent_coef   | 0.1 `, `ent_coef   | 0.0125 `, `[ModelVersion] FATAL`). A start whose argv
shows another temperature or no flag, or with a void string, is stopped by its launcher's process group and is
VOID. **At the first save** of each fork: `config_diff.py metadata` and `lever_guard.py record`.

**VOID** (any one voids that fork): not finished (launcher exit 0, a `final_model.zip` at or past 480,000,170, the
newest checkpoint within 98,304 steps of it); a recorded pin other than `9e97cad5`; the wrong parent (the dry
run's role line; `metadata.json`'s lineage); `config_diff.py metadata` not OK at the final; **`lever_guard.py
record` or `starts` not OK** (the fork's record does not show the pool opponents at 0.5, or the control's at
1.0); either half of the swap missing (`ent_coef` 0.0, `magnet_kl_coef` 0.05, `final_model.magnet.pt` beside the
final); a recorded trunk precision other than fp32; K9(b) not PASS over the fork's own rows at X76's ceilings
(1e-3 max, 1e-4 p99; the lineages run `--behaviour-check warn`, so violation files alone are not a VOID).

**A guard that FAILs is reported to the orchestrator at once.** A FAIL of `starts` or of R1 (the fork is running
at the wrong temperature) stops that fork by its launcher's process group. A FAIL of the config guard on a key
this file did not foresee does not by itself stop a running fork: the agent reports it with the differing keys
and the orchestrator rules (G3's Amendment T2 is the precedent); the guard's rule is never widened by the agent.

**A VOID or a failed launch is a HOLD.** The gate's statistic needs three pairs. A relaunch of a fork from its
parent or from its newest checkpoint, or a read on two pairs, is a dated amendment written before any gate game,
and the orchestrator's ruling. The launcher's own crash restarts (at most 3, from the run's newest checkpoint,
with the launch's own argv, so the flag is typed again) are valid and are disclosed with the steps trained
twice; each owes the start checks. A startup numerics FATAL (the fp32 canary or sentinel) holds that fork; the
driver starts nothing further and the orchestrator rules.

**A PAGE that keeps training:** throughput below 1,000 steps/s in a launch's first hour (X74's fp32 launches read
1,094 to 1,128; G3's about 1,100 to 1,250).

### 5.4 The two planned amendments

**Amendment 0, the read's tools: before any game; it may land while the forks train.** It adds, and changes no
rule: (i) the gate cross's registration entry `h1_opp_t` in `main.refcal.spec` (six rows `ctl_s738N` /
`opt_s738N`, the seven references, the label `h1_opp_t`, report schema `h1_opp_t_leg_v1`), with its tests, beside
`g1`, `g3_sixes` and `h2_xcal`; (ii) `make_files.py` and `files.json` with the three control rows and G1's seven
references at their sha256 (G3's tool); (iii) the Kakuna spec and its writer (G3's, with the rows renamed), its
unit seeds, `check-spec` at the pin and `h1_rule.py kakuna-power` (§8); (iv) the mechanics of the REPORTED
half-dose leg (§6.1). **It may not change** §6's statistic, floor, classes, bar, pairs, panels or references,
§8's panels or game counts, or §9's table.

**Amendment 1, the files: after the last fork, before any game.** As G3's §5.4: `make_files.py archive` (each
fork's `final_model.zip`, `final_model.magnet.pt`, `model_config.json` and `metadata.json` copied to
`/home/goodlad/gen3ai_archive/h1_opp_t/finals/rb_h1_oppt_s738N/` with a `finals.json`, hashed before and after),
`arm` (the three `opt` rows added to `files.json`; until then the cross tool refuses the manifest), `slots` (the
Kakuna read's three slots filled and verified), §5.3's guards per fork, the GPU-hours, and every restart, HOLD or
disclosure. It may not change a rule, a bar, a seed, a panel or a pair count.

### 5.5 The boundary step (G3's Amendments T1 and T3, with their incidents built in)

After forks 1 and 2 have ended and their guards have passed, the driver thins that fork to its 10M nodes and its
final with the grooming tool (`python -m main.ops.archive_grooming.dryrun --thin-run <run> --apply`; the owner's
12-07 grant and its 10M-bucket rule): the newest-checkpoint guard first; the four kept files hashed before and
after, ANY difference a HOLD. Three differences from G3's step:

1. **It waits for the fork's own end-of-run processes.** G3's fork 2 was refused by the tool because its
   snapshot ladder still held the run dir. The driver asks the tool for its plan every 20 s for at most 15
   minutes while it is refused; a plan still refused then thins nothing and is not a HOLD.
2. **No pool is dropped** (no `--drop-snapshots`) and no `compile_cache/` is removed: disk is not short (176 GiB
   free), and G3 found the tool keeps a pool that committed scripts name.
3. **Fork 3 is not thinned by the driver.** The agent may run `launch_driver.sh boundary 3` after Amendment 1's
   archive step.

What a thin cannot touch that a meter reads: both meters read the finals from the archive copies; the REPORTED
half-dose leg reads each fork's 470M node, which the 10M rule keeps.

**The driver's own files are frozen while it runs:** `launch_driver.sh`, the three argv files, `config_diff.py`,
`lever_guard.py` and `lever_probe_at_pin.py` are not changed by any commit until the third fork has ended.
Additions to this directory (the two planned amendments' files) do not disturb it: it checks the directory
against `main` once, at arming.

---

## 6. Meter 1: the gate cross

### 6.1 What is played

G3's gate cross with the lever rows renamed (`python -m main.refcal.cross --registration h1_opp_t`,
`designs/tools/refcal_tools.md`; the entry is Amendment 0's): six rows (`ctl_s7381`–`ctl_s7383`,
`opt_s7381`–`opt_s7383`) against G1's seven references (the same files at the same sha256), 42 cells a leg, 500
mirrored pairs a cell. X70's protocol at the play pin `15136b61634b667bb9da5ccc6647ff9265238829` from the clean
checkout `/home/goodlad/dev/gen3ai-reads/x72_kakuna_15136b61`: `main.h2h play-many`, both sides greedy, batches of
500 pairs, schedule seed 0, `--oracle-reveal-mode off`. Three deciding legs, `forum72`, `heldout72_hpfix`, `p72`
(both sides draw from the panel), 126,000 games, on the card, into their own ledger root
`/home/goodlad/gen3ai_archive/h1_opp_t/_ledger`. **One look a leg**: a work dir with a `read.json` is finished; no
top-up, no replay.

The control files are played fresh beside the forks, in the same legs, engine and venue: no banked cell is
reused, G3's included (§2).

**REPORTED, played only after the gate's file is written; the orchestrator may drop either:**

- **the pool leg** (the players' evaluation team builder): the in-house price or gain on familiar teams;
- **the half-dose leg** (the review's §1.4): each fork's 470M node against the control's banked 470M node
  (`rb_x76_swapdose_s738N/checkpoints/checkpoint_470000143_steps.zip`, `…470000238…`, `…470000200…`), the same
  three U legs and statistic, D₁₀ REPORTED with its interval. It decides nothing here; it says whether a later
  arm could be read at half the dose. Its six files are fixed by sha256 in Amendment 1.

### 6.2 The statistic and the classes ([`h1_rule.py`](h1_rule.py) `gate`; self-check [`selfcheck.log`](selfcheck.log))

G3's, unchanged: `h1_rule.py` is `g3_rule.py` with the lever arm renamed `six` → `opt`, the bootstrap's and the
power simulation's seeds set to this registration's date, and no statistic, floor, multiplier, bar or class
changed (its self-check log is byte-identical to G3's).

    d_N = H[opt_s738N] − H[ctl_s738N]   (N = 1, 2, 3: a pair shares its parent and its seed)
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
| `INCONCLUSIVE` | a leg missing, not read, or not the registered leg, rows, references or pin; two legs under one regime; two venues. A leg is not read when a cell lacks exactly 500 completed pairs or its rows carry a voided pair or an aborted game | nothing; the leg's look is spent, and a re-play needs a dated amendment naming the cause |

An end within 0.005 pp of 0 is AT-BOUNDARY and yields `NOT-SEPARATED` (root rule 8). The label `SAMPLE-WIDER`
(s² / 3 above the floor) says which variance ran; it never changes the class.

**Why this interval** (X73's, on this cross; G3's §6.2). The three pairs are a sample of the lever across
lineages, but a Student-t interval on 2 df cannot resolve 1 pp; the floor is 0.5 pp of luck a fork on each side
of a pair plus the game noise the read measures. [`noise.log`](noise.log) (`h1_rule.py noise`, on G1's banked U
cross, every figure equal to G3's): a file's game-noise SD of H is 0.311 to 0.321 pp; C0's eight forks of one
parent spread by 0.16 pp, below game noise; the swap's three lineages at one dose by 0 to 0.50 pp beyond it.
**One new fact since G3 registered:** G3's own three paired leads spread by an SD of 0.72 pp (the review's §4),
about 0.4 pp of luck a fork with game noise taken out: at the floor, not above it.

**REPORTED, never deciding:** the Student-t interval on 2 df; the pair-redraw bootstrap (files fixed, 10,000
draws, seed 20261221); D on each panel; each d_N and each H; the pool leg's D; D₁₀; and D × G1's slope `b_S` =
+0.545 [+0.293, +0.724] Kakuna pp per in-house pp.

### 6.3 Power ([`power.log`](power.log): `h1_rule.py power`, 50,000 reps a row, seed 20261221)

Model: d_N = effect + τ_N + e_N − f_N + game noise; σ_τ the lever-by-parent SD, σ_F a fork's luck SD on each side.

| σ_τ / σ_F (pp) | median half-width | false `AHEAD` at 0 | coverage at 0 | P(`AHEAD`) at +0.5 | +1.0 | +1.5 | +2.0 | +3.0 |
|---|---:|---:|---:|---:|---:|---:|---:|---:|
| 0 / 0 (C0's banked spread) | 0.79 | 0.001 | 1.00 | 0.13 | 0.78 | 1.00 | 1.00 | 1.00 |
| 0 / 0.3 | 0.79 | 0.012 | 0.98 | 0.19 | 0.69 | 0.97 | 1.00 | 1.00 |
| 0 / 0.5 (the floor) | 0.79 | 0.037 | 0.93 | 0.22 | 0.58 | 0.87 | 0.98 | 1.00 |
| 0 / 0.7 | 0.86 | 0.068 | 0.86 | 0.23 | 0.49 | 0.74 | 0.91 | 0.99 |
| 0 / 1.0 | 1.17 | 0.091 | 0.82 | 0.21 | 0.39 | 0.58 | 0.75 | 0.94 |
| 0.5 / 0.3 | 0.79 | 0.033 | 0.93 | 0.22 | 0.60 | 0.89 | 0.98 | 1.00 |
| 0.5 / 0.5 | 0.79 | 0.056 | 0.89 | 0.23 | 0.52 | 0.80 | 0.94 | 1.00 |
| 1.0 / 0.5 | 1.03 | 0.084 | 0.83 | 0.22 | 0.42 | 0.65 | 0.82 | 0.98 |

**Read plainly.** While forks spread no more than the floor, a false `AHEAD` stays under 4 % and an in-house lead
of +1.5 pp is seen 87 to 100 times in 100. **At the review's GUESS for this lever (+0.5 pp in-house) the gate
reads `AHEAD` about one time in five:** the expected outcome is `NOT-SEPARATED`, which is the futility the gate
is for and never means "no effect". In Kakuna pp at G1's slope, +1.0 / +1.5 / +2.0 pp in-house are about +0.55 /
+0.82 / +1.09 pp. **Limits:** the scenarios are G3's; the slope is an in-sample fit on dose and recipe contrasts
of this family, which is this lever's kind.

---

## 7. The order of reads, and blinding

1. No read game of this registration is played while an H1 fork trains. Reads already playing on the CPU lanes
   are other agents' and stay.
2. After the last fork: Amendment 1 (§5.4), landed (Amendment 0 having landed before it). Then, under the GPU
   lease: `make_files.py check`, `h1_rule.py selfcheck`, `main.refcal.cross load-check`, the three U legs in the
   order `forum72`, `heldout72_hpfix`, `p72`. A CPU rehearsal of the tool path is allowed and not required; if
   run, it plays the control row `ctl_s7381` only, into its own scratch ledger root, and is never a look.
3. `h1_rule.py gate` ONCE on the three reports → `gate.json`: the registered class. Then the REPORTED legs the
   orchestrator keeps (§6.1) and a second `gate --pool` that must print the same class. Then the lease is
   released.
4. **Only on `AHEAD`:** the Kakuna read (§8) on the CPU lanes, queued behind whatever read holds them (Z3b until
   about 19:30 PST on 12-21). On any other class no Kakuna game is played under this registration.
5. **Blind until each meter's last unit.** Before the third U leg is read, no cell, row mean or grand mean of any
   leg is read (the driver prints a grand mean at the end of a leg: its output is read only through
   `grep -v 'grand mean'` and `grep -v -i -E 'won|win|loss'` until then). Before every planned Kakuna unit is
   counted, only `python -m main.reads status`, slot status and supervisor event lines are read, a lane's log only
   through that filter and a unit's own log never; then `python -m main.reads record` ONCE, then
   `h1_rule.py verdict`.

---

## 8. Meter 2: Kakuna, on U and on home72 (only on `AHEAD`)

### 8.1 What is played (the spec is Amendment 0's; its content is fixed here)

- **Six files:** `ctl_s7381`–`ctl_s7383`, pinned at §3's sha256; `opt_s7381`–`opt_s7383`, `final` refs on three
  read slots under `/home/goodlad/gen3ai_archive/h1_opp_t/kakuna_slots/` that stay empty until Amendment 1 fills
  and verifies them (X76's mechanism).
- **Panels:** `forum72`, `heldout72_hpfix`, `p72` and `home72`. **Opponent:** `metamon:Kakuna`, greedy against
  greedy. **40 unit seeds**: 40 units of 20 games a file a panel, 800 games a file a panel, 960 units, **19,200
  games**, one state, one look, rule `b1_kakuna`. This is G3's spec with the rows renamed.
- **The seeds, fixed by rule now and by number in Amendment 0:** the 40 consecutive unit seeds starting at 900,
  provided G3's `unit_seeds_check.py` finds that no committed read spec names a seed from 900 to 939 and no cell
  directory under the archive carries one; otherwise the lowest block of 40 above it that is free by the same
  check. (Z1 / Z2 hold 400–459, Z3 460–579, X65 600–674, X66 700–784; G3 registered 800–839 and played none.)
- **Pin `15136b61`**, the read pin of X72, X74, X75, X76, Z1 / Z2 and Z3, from the same clean checkout as the
  gate cross; `python -m main.reads check-spec` from that checkout must exit 0 with
  `play_path_differs_at_head: 0`.

### 8.2 The statistics (the rule's own; nothing is recomputed)

| name | what it is | class |
|---|---|---|
| `opt_U` | `opt` minus `ctl` on the three U panels at equal weight, the same deals | POSITIVE / SPANS-ZERO / NEGATIVE on the rule's two-way (seeds × teams) 90 % interval, the wider of its two team schemes |
| `opt_home` | the same on home72 | the same |
| `opt_net` | `opt_home` + `opt_U`: the owner's r = 1 | the rule's net sign: `>= 0` iff the sum is above 0.005 pp, else `< 0` |
| `opt_F`, `opt_H`, `opt_P` | `opt_U` on each panel | REPORTED |

### 8.3 Reach

G3's §8.3, measured on X76's committed record thinned to this size through the rule's own `contrast` (three
files against three on the same deals, this pin): `opt_U` SE 1.02 pp, 90 % half-width 2.18 pp, P(POSITIVE) at +2
/ +3 / +4 pp of 0.43 / 0.79 / 0.96; the home72 contrast by proxy ±3.7 to ±4.0 pp; the net a standard error of
about 2.2 pp. Amendment 0 re-runs it as `h1_rule.py kakuna-power` and records the log; it is a description of
reach and decides nothing. **Read plainly: the Kakuna read is WEAK by registration.** At the review's GUESS
(+0.3 pp on U) it reads SPANS-ZERO nearly always; it can show a gain of 3 pp or more, or a cost.

### 8.4 Validity, VOID, one look

`main.reads`' guards run unchanged, as in G3's §8.4 (bytes re-hashed before every unit, the pin and clean-tree
guard, one regime per group and panel, one engine, the forced-end and peer-fault guards in `count` mode, the
rule's own refusals and INCONCLUSIVE conditions). **VOID** (`h1_rule.py verdict` exits 3): a record of another
rule, read or spec, not COMPLETE, with `cells_inconclusive`, with the rule's decision not CLASSIFIED, or with
other bytes than `files.json`'s six. No re-deal on other seeds without a dated amendment. There is no interim
look and no stopping rule.

---

## 9. The verdict, and what each outcome licenses ([`h1_rule.py`](h1_rule.py) `verdict`)

| gate | Kakuna | label | what it licenses |
|---|---|---|---|
| `NOT-SEPARATED` or `BEHIND` | not played | **`NOT-AHEAD`** | Sharpness closes in fork form on the swap line from both sides: the regulariser by the swap's own plateau, the data by this read. No further recipe fork is proposed on these lineages; the card goes to the review's H3 and then to filler. With the interval, never "opponent temperature does nothing". `BEHIND` adds that sharper opponents COST in-house play on unfamiliar teams at this temperature. |
| `AHEAD` | net `>= 0`, `opt_U` POSITIVE | **`CANDIDATE (U POSITIVE)`** | The first data-side lever with a resolved Kakuna gain on this line. The three forks are a candidate at r = 1. Before any nomination, an X71-style exploitability probe is a veto (opponents that sample less may teach a policy that is easier to exploit). Nothing is adopted and `baselines.json` does not move. |
| `AHEAD` | net `>= 0`, `opt_U` SPANS-ZERO | **`CANDIDATE (U NOT RESOLVED)`** | The first data-side lever with a case on this line: ahead on the proxy and not negative at r = 1. It licenses a larger read or a longer run of the lever; it is not a Kakuna gain and is never quoted as one. The same veto applies before any nomination. |
| `AHEAD` | net `< 0` | **`PRICE-TOO-HIGH`** | The lever lifts the proxy and fails the owner's exchange rate on Kakuna. Not a candidate. |
| `AHEAD` | `opt_U` NEGATIVE | **`NOT-A-CANDIDATE (U NEGATIVE)`** | Not a candidate whatever the net. It is also a contradiction of the proxy (below). |
| `INCONCLUSIVE` / VOID | | `GATE-INCONCLUSIVE` / `VOID` | Nothing. |

**On `AHEAD`, at once and before the Kakuna read is seen,** the orchestrator may register a second round (the
three forks +20M at T = 0.5 against X76's banked round-2 finals, ≈ 15.8 GPU-h). That is a new registration and
the orchestrator's decision; this file only says the gate's class licenses it.

**The proxy's out-of-sample line (REPORTED on `AHEAD`).** The gate predicts `opt_U` inside
[lo(b_S) × lo(D), hi(b_S) × hi(D)]. `PROXY-NOT-CONTRADICTED` when the rule's 90 % interval of `opt_U` overlaps
that range, else `PROXY-CONTRADICTED`. One-sided by construction and weak. It does not change this
registration's label.

**Never licensed, whatever the label:** adoption or a baseline move; "the recipe at T = 0.5 beats the swap at
matched dose" as a recipe claim (three lineages of one ancestor); a claim about another temperature or dose, or
about the lever on a diffuse policy; a ranking of the three forks; anything from the trainer's own evaluation
lines.

**Who decides.** The class and the label are this file's. What is registered next is the orchestrator's; a
baseline is the owner's.

---

## 10. Cost, hard stops, disk

| part | games / steps | GPU-h | hard stop |
|---|---:|---:|---|
| three forks, +19.9M steps each | ≈ 59.8M steps | ≈ 15.8 (X76's fp32 launches took 296 to 299 minutes each; G3's three took 16.04 GPU-h with a cold compile cache on the first) | 19.0 GPU-h of launcher wall in all: past it the driver starts no fork (HOLD). A single launch past 7.0 h is stopped by its process group and is VOID (the agent's check at each wake, at most 55 minutes apart) |
| the gate cross, three U legs | 126,000 | ≈ 1.2 (G3's four legs took 1.86 GPU-h) | 1.0 GPU-h a leg: a leg past it is ended and resumed by re-running `drive` (recorded batches are skipped), never read short |
| the pool leg (REPORTED) | 42,000 | ≈ 0.4 | the same |
| the half-dose leg (REPORTED) | 126,000 | ≈ 1.2 | the same; dropped first if the queue behind this read is waiting |
| Kakuna, only on `AHEAD` | 19,200 | 0 | none in wall time: about 19 h at three units at once, longer behind Z3b |

**A timeout is never an outcome:** a cell without exactly 500 completed pairs is `INCONCLUSIVE` by the tool; a
Kakuna unit is counted whole or not at all.

**Disk.** 176 GiB free at the registration; a fork writes about 5.7 GiB and the launcher's guard asks 21.13 GiB
before the first. G3's disk incidents (a guard refusal 139 MiB short after a system-log burst; pools removed by
hand on a ruling) are not expected at this headroom; if the guard ever refuses, the driver HOLDs and nothing is
deleted without the orchestrator's ruling. The Kakuna state needs about 6.5 GiB.

---

## 11. Tool paths: what exists, what is not built

| piece | state |
|---|---|
| the pin | the swap's own; a clean checkout for the guards at `~/.cache/gen3ai/h1_opp_t/pin_9e97cad5` |
| the config guard | BUILT, unit-tested, rehearsed on X76 round 1's and G3's real records (§4.3) |
| the effective-lever guard | BUILT, unit-tested, rehearsed on the control's real records through the pin's own code and on G3's real launcher logs (§4.4). **Its `record` mode meets a real H1 record, and its `starts` mode a real child-argv record, for the first time at fork 1's first save** |
| the launch driver | BUILT ([`launch_driver.sh`](launch_driver.sh)). Its dry-run patterns were tested on the banked dry runs; its `guards` and `boundary` steps were executed on a stand-in run dir in a scratch models directory ([`driver_rehearsal.log`](driver_rehearsal.log)). **Its launch path and its child-argv recorder run for the first time at the launch** (the launch code is G3's v3, which launched two forks) |
| the gate rule and the verdict | BUILT ([`h1_rule.py`](h1_rule.py)): G3's with the arm renamed; `selfcheck`, `noise` and `power` executed. `gate` and `verdict` need Amendment 0's files and have not run |
| the gate cross's registration entry, the manifest, the Kakuna spec, the half-dose leg's mechanics | **NOT BUILT: Amendment 0**, before any game |
| a window chain | NOT BUILT: the agent runs §7 in order and stops at the first non-zero exit |

---

## 12. UNVERIFIED, and hazards

1. That a +20M fork against sharper opponents keeps the swap's numerics gates quiet (the fp32 canary passed
   twenty-three launches on this lineage, all at T = 1.0). Each start's own gate is the check; a FATAL is §5.3's
   HOLD.
2. That the lever is effective in a LIVE collector: §4.4 executes the pin's code on recorded arguments and reads
   each child's argv; it does not observe a live draw.
3. That the real record of an H1 fork differs from the control's in exactly §4.3's three keys. The rehearsal uses
   stand-ins and G3's real records; fork 1's first save is the first real one. A FAIL there is reported at once
   (§5.3).
4. That fork luck on this cross is at or under 0.5 pp a fork for forks that differ in their opponents' play (the
   banked figures are forks of one recipe, and G3's of one team mix). `SAMPLE-WIDER` and the Student-t interval
   tell the reader.
5. That the forks' own in-loop evaluation lines compare with the control's: they do in regime (greedy sentinels
   in both arms), but they are pool-team telemetry and are not read here.
6. §4.5's limits: evaluation states, a loss-enriched trace sample, the parents' policy standing in for the pool's
   snapshots.
7. The six files were trained under an fp32 trunk; the references and G1's calibration files mostly under bf16.
   The play tool serves all of them one way, as G1's, G3's and X76's reads did.
8. X70's four references are `LR-MOVED` in their own registration: a property of the columns, the same for both
   arms.
9. `files.json` and the spec will hold absolute paths on this box; a moved file refuses the plan, nothing is
   substituted.
10. The first launch of this driver; the first leg of the cross under its new registration entry (§11).
11. H2 XCAL's legs are queued on the card behind this read's gate cross; the lease is released as soon as §7
    item 3 is done.

---

## 13. What this file does not do

It adopts nothing, moves no baseline and no recipe, and re-reads no banked read. It registers no second round,
no other temperature and no trainee-side temperature. It does not change G1's, G3's or H2's rule, files or
record. It plays no Kakuna game unless the gate reads `AHEAD`.

## 14. The registration's record, and amendments

Registered 2026-12-21 by agent `h1-opp-t` on the orchestrator's GO, before any training step. Beside this file:
the three argv, `checkargs` and dry-run files, `dryrun_diff_vs_x76_r1.txt`, `config_diff.py` with its test and
`config_diff_argv.log`, `lever_guard.py`, `lever_probe_at_pin.py` and their test, `guard_rehearsal.py` and its
log, `premise_k1.py` with its log and data, `launch_driver.sh` and `driver_rehearsal.log`, `h1_rule.py`,
`selfcheck.log`, `noise.log`, `power.log`. Gate: the static tier and this directory's tests (no file under `src/`
changes with this commit). Amendments: none yet; Amendments 0 and 1 are planned (§5.4).

### Amendment 0 (2026-12-21, the planned amendment of §5.4): the read's tools, before any game, while fork 1 trains

Written while fork 1 (`rb_h1_oppt_s7381`) trains, with no fork ended and **before any game of either meter**. It
adds the four pieces §5.4 names and nothing else. **No statistic, floor, class, bar, pair count, panel,
reference, game count or row of §9's table is changed.** `h1_rule.py` and the driver's frozen files (§5.5) are
byte for byte what the registration landed. Everything below ran on the CPU (central processor) beside the
training run; nothing was created under `models/` or under `/home/goodlad/gen3ai_archive/h1_opp_t/`, where the
live driver keeps its status files. For §14's record: Amendment 0 landed 2026-12-21; Amendment 1 is still planned.

1. **The gate cross's registration entry** (§5.4 (i); `src/main/refcal/spec.py`, `designs/tools/refcal_tools.md`).
   `python -m main.refcal.cross --registration h1_opp_t` is G3's entry with the names replaced and no other
   difference: six rows in the families `ctl` and `opt` against seven references, the four legs, the rehearsal
   row `ctl_s7381`, the label `h1_opp_t`, the family and request prefix `h1oppt`, the report schema
   `h1_opp_t_leg_v1`, and a family rule text that cites this file's §6 and `h1_rule.py`. The entries of G1, G3
   and H2 are unchanged and their tests pass as they were, except three assertions that enumerate the whole
   registry (the sorted names, the message for an unknown name, the count of distinct family and request names),
   which now count two more names.

   **What `h1_rule.py gate` takes, and the evidence that this entry writes it.** From `files.json`: exactly the
   six row ids `ctl_s7381` to `opt_s7383` in that order, each with its sha256, and G1's seven references in
   G1's order with G1's sha256. From each of the three leg reports: `schema` `h1_opp_t_leg_v1`; `leg` and `panel`
   equal to one of the three panels, one report a panel; `read` true; `rehearsal` false; `pairs` 500; `play_pin`
   `15136b61…`; `row_ids` and `row_sha256` equal to the manifest's six in order; `col_ids` and `col_sha256` equal
   to the seven references in order; an empty `inconclusive`; exactly one `regime_ids` entry, different in each
   leg; `pair_counts` of 6 × 7 cells, each summing to 500; and one device and backend in `played_on` across the
   three legs. The pool report is held to the per-report conditions of that list with `leg` `pool` and `panel`
   null; the two conditions across legs (a regime of its own, the one venue) are not applied to it.
   [`read_tools_test.py`](read_tools_test.py) plans, records and reads the four legs through
   `main.refcal.cross` on stand-in files and a written ledger, hands the `report.json` files it wrote to the
   frozen `h1_rule.py gate` (loaded by path; only its two manifest paths point at the stand-ins) and gets no
   inconclusive reason, the hand-computed statistic (every control cell 50.0 pp, every fork cell 52.0 pp: D =
   +2.00 pp, the floor's variance, `AHEAD`) and the pool figure; equal arms read `NOT-SEPARATED`; a rehearsal's
   report, a report with other bytes in a row, a cell short of 500 pairs, another pin, a shared regime, a second
   venue, a leg handed in twice and the half-dose leg's reports are each `INCONCLUSIVE`.
2. **The manifest and its tool** (§5.4 (ii); [`make_files.py`](make_files.py), [`files.json`](files.json), sha256
   `6f21fc83c56a75e5e83839c5823373ccda7228135458453bfb3e5848d667fbf6`). `make_files.py` is G3's tool with the lever
   arm renamed. Four things are stricter than G3's: `register` re-hashes the seven references as well as the
   control files; a control file must hash to §3's sha256 as well as to its own `finals.json`; `archive` checks
   all three forks (the four files present, the recorded step at or past 480,000,170) before it copies anything;
   and `arm` before `archive` is refused by name. **`register` executed:** the three control rows are G3's
   manifest's three control rows entry for entry (§3's paths, steps and sha256), and the seven references are
   G1's entry for entry; all ten files were re-hashed at their paths. **`check` executed:** exit 0, all ten
   equal the manifest. **The manifest holds three of its six rows until Amendment 1**, so the cross tool
   refuses every plan, a rehearsal's included, and `h1_rule.py gate` refuses too
   ([`cross_refuses_before_arm.txt`](cross_refuses_before_arm.txt): exit 3, "3 calibrated files and 7
   references, not 6 and 7"; the rule: "rows … are not the registered six").
   `archive`, `arm` and `slots` were NOT run on the box. They were executed on stand-in directories by
   [`read_tools_test.py`](read_tools_test.py): three stand-in fork run dirs archived with their `finals.json`,
   the manifest armed and then accepted by the cross tool's plan and by `h1_rule.py`, the three slots filled, the
   marker line written, and each of the spec's three `final` references resolved by `main.reads`' own settled-file
   rule on its slot; each refusal fired (a fork below the target or missing a file, an archive copy or a slot
   that already holds other bytes, `arm` twice, `slots` before `arm`); and no file under a run dir was written,
   moved or removed by any step.
3. **The Kakuna spec** (§5.4 (iii), §8.1; [`read_spec_kakuna.json`](read_spec_kakuna.json), sha256
   `2ba0d60fe15f344715800410543d29703fb9d9f67c27e901b267757c67535468`, written by [`make_spec.py`](make_spec.py)).
   It is G3's spec with the rows renamed. Field by field it differs from G3's in the read name
   (`h1_opp_t_kakuna_2026-12-21`), the path of this file, the note, the slot root
   (`/home/goodlad/gen3ai_archive/h1_opp_t/kakuna_slots/opt_s738N`) with its marker line, the unit seeds, and the
   seed of the read rule's two REPORTED bootstraps (20261221, this registration's date, as X76's, Z1 / Z2's and
   G3's specs each carry their own date; it enters no class). The control files are pinned at §3's sha256; the
   panels, the opponent, the rule `b1_kakuna`, the level, 800 games a file a panel and the pin `15136b61` are
   G3's.
   - **The unit seeds are 900–939, by §8.1's rule** ([`unit_seeds_check.py`](unit_seeds_check.py) `900`,
     [`unit_seeds_check.log`](unit_seeds_check.log)): of the 126 anchor groups of every committed read spec none
     names a seed from 900 to 939, and of the 25,803 cell directories under the archive none carries one, so the
     first block the rule tries is free. A test now fails if a spec that lands later names one of them.
   - **`python -m main.reads check-spec` at the pin:** exit 0 with `play_path_differs_at_head: 0`
     ([`check_spec_at_pin.txt`](check_spec_at_pin.txt)), run from the clean checkout
     `/home/goodlad/dev/gen3ai-reads/x72_kakuna_15136b61` (its head is the pin and its tree was clean before and
     after).
   - **`h1_rule.py kakuna-power`** ([`kakuna_power.log`](kakuna_power.log)): byte for byte G3's log with the arm
     renamed, as §8.3 quotes it: `opt_U` standard error 1.02 pp, 90 % half-width 2.18 pp, P(POSITIVE) 0.43 / 0.79
     / 0.96 at +2 / +3 / +4 pp; one panel standing in for home72, half-widths 3.70 to 4.04 pp; the net's standard
     error 2.15 to 2.25 pp.
   - No slot directory exists yet: G3's writer created none at registration and this one creates none. `slots`
     makes them in Amendment 1.
4. **The mechanics of the REPORTED half-dose leg** (§5.4 (iv), §6.1). Three pieces, none of which the gate or
   the verdict reads.
   - A second registration entry, `--registration h1_opp_t_half`: six rows in the families `ctl10` and `opt10`
     (`ctl10_s738N`, `opt10_s738N`) against the same seven references, on the three panels and no pool leg, the
     label `h1_opp_t_half`, the prefix `h1oppthalf`, the report schema `h1_opp_t_half_leg_v1`. Its family rule
     text ends "REPORTED by half_dose_report.py over the three U legs, never a class", where every other
     entry's ends with its rule file's class.
   - Its manifest [`files_half.json`](files_half.json) (sha256
     `05bc7ed88f0ff488e7ff6cffa7245148e61f8c6cdeba7930affa545a5c91b946`; `make_files.py register-half`, executed,
     and re-hashed by `check`): the control's three 470M nodes that §6.1 names, read where they lie in X76's run
     dirs, hashed here for the first time:

     | row | file under `models/` | sha256 |
     |---|---|---|
     | `ctl10_s7381` | `rb_x76_swapdose_s7381/checkpoints/checkpoint_470000143_steps.zip` | `f6deda0bbbc9bd69ce5d7ed87c03bb2e27034e609af3243f64be1224dcdb82c0` |
     | `ctl10_s7382` | `rb_x76_swapdose_s7382/checkpoints/checkpoint_470000238_steps.zip` | `a2745ab5e230d90bb8e378007ebdcad8860595bc1ae864cb040ea53c3059f6e1` |
     | `ctl10_s7383` | `rb_x76_swapdose_s7383/checkpoints/checkpoint_470000200_steps.zip` | `cffd8461c68ab3925eb35f2a0864072460c34917200ff404bd11210901e297ee` |

     A checkpoint in a run dir is an admissible row: it carries no archive record, as nine of G1's 47 rows do.
     `make_files.py arm-half` (Amendment 1) adds each fork's 470M node by this rule: the checkpoint of the lowest
     step at or above 470,000,000 in the fork's `checkpoints/`, which is the node the thinning tool keeps (its
     rule: the first checkpoint at or past the multiple), refused unless that step is below 471,000,000, so a
     later checkpoint is never substituted. Until then this manifest too holds three of six rows and is refused.
   - [`half_dose_report.py`](half_dose_report.py): from the leg's three reports it prints D₁₀ with its 90 %
     interval, computed by `h1_rule.py`'s own `file_stats` and `gate_stat` (loaded by path, unchanged) on the six
     470M nodes. It drops the class word `gate_stat` returns and prints none: D₁₀ is REPORTED, is never
     `AHEAD`, `NOT-SEPARATED` or `BEHIND`, and licenses or forbids nothing. It refuses reports that are not the
     three registered half-dose legs, the gate's own included.

   The half-dose legs can be played into the gate legs' ledger root: a ledger's seed block is keyed by the two
   files' sha256 and the regime (read in the pin's `eval_ledger`), and no half-dose row is a gate row.
5. **What was executed for this amendment**, all on the CPU, no game: `make_files.py register`,
   `register-half` and `check` (exit 0 each); `unit_seeds_check.py 900` (exit 0); `make_spec.py`; `check-spec`
   at the pin (exit 0); `h1_rule.py kakuna-power` (exit 0); `python -m main.refcal.cross plan` and `load-check`
   on the three-row manifests (exit 3 each, as registered); the tests of `src/main/refcal/` (149 passed) and of
   this directory run alone (73 passed, of which `read_tools_test.py` is 18); the static tier (2,414 passed).
   **A defect of the registration's own commit, found by the routine gate and fixed here.** The registration
   (`e26458bbd`) landed a test file named `config_diff_test.py` in this directory while G3's directory holds one
   of the same name. The routine gate's collector refuses a second test file of one name, so from that commit
   the routine gate on `main` carried one collection error and this directory's 21 config-guard tests were not
   collected by it (they passed when the directory was run alone, which is all the registration's targeted gate
   ran). This amendment renames the file to [`h1_config_diff_test.py`](h1_config_diff_test.py); its tests are
   unchanged. §4.3 and `config_diff.py`'s own text still call it `config_diff_test.py`: §0 to §13 are not
   edited, and `config_diff.py` is one of the driver's frozen files until the third fork has ended (§5.5), so
   its docstring is corrected after that. The guard's rule and code are untouched. The routine gate
   (`scripts/ops/ship_gate.sh run`) on this amendment's tree after the rename is recorded in the landing
   commit's message.
6. **UNVERIFIED until Amendment 1, or later.**
   - `archive`, `arm`, `arm-half` and `slots` on the real forks (item 2: executed on stand-ins only).
   - That the thirteen files of the gate cross and the thirteen of the half-dose leg load in the play tool at
     the pin: `load-check` cannot run on a three-row manifest. The three control finals and the seven references
     loaded at this pin under G3 on 2026-12-20; the six 470M nodes and the three fork finals have never been
     loaded by it.
   - `h1_rule.py verdict` on a real record: the test hands it a stand-in record shaped by the committed spec
     (its read name, sha256, contrast and net names, the six files).
   - A leg of either registration entry: none has been planned on real files or played.
   - That no read spec naming a unit seed from 900 to 939 lands before this read's Kakuna state is made: the
     check is of the tree this amendment was written on; the test in item 3 guards the later ones.

### Amendment 1 (2026-12-21): one named exception to the `NOT-AHEAD` row, decided before H1's gate is played

**It relaxes a registered consequence. It is written while no H1 game of either meter exists** (fork 3 is not finished,
[`files.json`](files.json) holds three of its six rows and the cross tool refuses it), so no result of H1 can have
prompted it. It is the ORCHESTRATOR's ruling (session gen3ai-42), on the request in the review of 2026-12-22
([`reviews/next_card_2026-12-22.md`](../../reviews/next_card_2026-12-22.md) §0); agent `avg` wrote it down.

1. **What changes.** §9's `NOT-AHEAD` row says "No further recipe fork is proposed on these lineages". That sentence is
   set aside for ONE fork only: **COOL**, the finals + 20M steps with the learning rate decayed to near zero (the
   review's candidate 2). It is set aside only if **AVG** ([its PREREG](../avg_2026-12-22/PREREG.md) §5, registered in this
   same commit) reads `COOL-LICENSED`. If AVG reads anything else, or is never read, §9's row stands in full.
2. **Why.** That row closes policy SHARPNESS on these lineages from both sides, the regulariser and the data. COOL tests
   STEP SIZE: whether updates that are now almost all gradient noise hide strength the network already has. Its evidence
   (the review's §1.2, and AVG's own read) is independent of H1.
3. **What does not change.** H1's classes, thresholds, statistic, floor, panels, files, seeds and every other consequence
   in §9, the rest of the `NOT-AHEAD` row included. An H1 that reads `NOT-AHEAD` still closes sharpness in fork form on
   this line, and COOL is not evidence about sharpness.
4. **What was seen (the review's §7 item 1).** Two agents have seen in-loop telemetry lines of fork 3: the trainer's own
   self-play evaluation percentages on training teams, which the log filter `won|win|loss` did not hide. They are not a
   meter of this registration (§2). The ruling and AVG's rule use none of them.
5. **Numbering.** §5.4 and Amendment 0 call the files amendment (`archive`, `arm`, `slots`) "Amendment 1". This one has
   taken that number, so wherever this file or its tools say "Amendment 1" for that step, read "the files amendment".
   Fork 3's resume after the GPU fault will be Amendment 2, by another agent.

### Amendment 2 (2026-12-22): the gate cross is played on schedule seed 1, both arms, decided before any gate game

**It changes one setting of the play and no rule.** It is the ORCHESTRATOR's ruling (session gen3ai-42), made after
AVG's result showed what a shared seed does and **before any game of H1's gate**: the ledger root
`/home/goodlad/gen3ai_archive/h1_opp_t/_ledger` does not exist, [`files.json`](files.json) still holds three of its six
rows and the cross tool refuses it, and fork 3 is not finished. Agent `cool-reg` wrote it down. No H1 trainer log text
and no win figure of an H1 fork was read for it.

1. **What was wrong as registered.** §2 says "The control is played FRESH here (§6.1) and no G3 cell is reused", and
   §6.1 says "The control files are played fresh beside the forks […] no banked cell is reused, G3's included". No
   banked ROW would have been reused (H1's legs go into their own ledger root). But the GAMES would have been G3's. On
   this cross a game's seed is a pure function of the two files' sha256, the batch, the panel and the schedule seed
   (`main.h2h.play.cycle_seed` at the play pin), and §6.1 registers "schedule seed 0", the seed G3 played on. H1's
   three control files are G3's three control files at the same sha256, against the same seven references on the same
   panels ([`files.json`](files.json) against G3's manifest: the three `ctl` rows are shared; no other committed
   manifest holds any row of it). So the control's 63 deciding cells would have REPLAYED G3's games. AVG measured
   exactly this on its own control: its three finals repeated 60 of G1's 63 cells pair for pair, the other three
   within 0.1 pp ([its PREREG](../avg_2026-12-22/PREREG.md) §10).
2. **Why that matters.** (a) The control arm's score would have been known to the game before the gate was played
   (G3's record is on `main`: 53.55, 53.76 and 53.87 pp), so only the forks would have been blind. (b) One draw of game
   luck for these three files would have sat unchanged in G3's read, in H1's and then in COOL's, whose control is the
   same three files: three reads sharing one sample, where each rule's game-noise term assumes its own.
3. **What changes.** The registration entry `h1_opp_t` plays on **schedule seed 1**: `main.h2h play-many --seed 1`
   for every leg it plays (the three deciding legs and the REPORTED pool leg) and for its rehearsal, for the control
   rows and the fork rows alike, so a pair still shares its deals. With it, "played FRESH" in §2 and §6.1 becomes
   true: no game of an H1 gate cell has been played by any registration. Wherever §6.1 says "schedule seed 0", read
   "schedule seed 1". The seed is a field of the entry (`main.refcal.spec.Registration.schedule_seed`,
   `designs/tools/refcal_tools.md`), the leg's family rule text, plan and report name it, and rows of any other seed
   are refused before the play and before a cell is pooled (exit 7).
4. **What does not change.** The statistic, the floor, the interval, the classes, the bar, the pairs, the panels, the
   references, the files, the legs, the venue rule, the one look a leg, the order of §7, §8 and §9 in full, and the
   frozen [`h1_rule.py`](h1_rule.py), which reads no seed and takes the reports as they are
   ([`read_tools_test.py`](read_tools_test.py) now pins both). The Kakuna read's unit seeds (900–939) are another
   kind of seed and are untouched.
5. **The REPORTED half-dose leg stays on schedule seed 0.** The ruling names the gate. Its six files (the 470M nodes)
   are rows of no other committed manifest, so no game of it has been played on any seed and seed 0 replays nothing.
   Its rows may still share the gate's ledger root (Amendment 0, item 4): they sit under their own families and
   requests, and a seed block names the two files.
6. **Verified in the play pin's code, not assumed** ([`seed_check_at_pin.py`](seed_check_at_pin.py),
   [`seed_check_at_pin.log`](seed_check_at_pin.log): executed with the `src` of the clean checkout at `15136b61`, in
   a CPU lane, on a scratch ledger, no game). Three seeds give three different game-seed bases for one batch of one
   pair of files. A ledger's seed block names the schedule seed, so seed-1 rows are new games. **The one way a seed-0
   row could have been reused silently:** a batch's claim names the request, the batch, the two files and the regime
   and no seed, so in a request that already held seed-0 rows the play tool would skip those batches as recorded.
   Two refusals at the pin come first (a request re-opened on another schedule seed is refused; a family
   re-registered with another rule text is refused, and the rule text now names the seed), and the cross tool's own
   row check is the third. None of them is needed here, since H1's ledger root is empty.
7. **Tools, tests and committed commands that named seed 0.** None of H1's tools hard-codes a schedule seed:
   `h1_rule.py`, `half_dose_report.py`, `make_files.py`, `make_spec.py` and the launch driver name none, and the
   agent's leg script in the archive calls `python -m main.refcal.cross drive --registration h1_opp_t` from `main`,
   so it plays the entry's seed. The one place was the shared constant in `main.refcal.cross`, now the entry's field.
   Changed with this amendment: the entry (`schedule_seed=1`); `src/main/refcal/spec_test.py` and `cross_test.py`
   (H1's entry, rule text, play argv and report on seed 1; every other entry on 0);
   [`read_tools_test.py`](read_tools_test.py) (the gate's stand-in rows and reports carry seed 1, the half-dose leg's
   name none, and the frozen rule takes both).
8. **UNVERIFIED.** No leg of any registration has been played on a seed other than 0 on real files; the first is
   H1's `forum72`. G1's slope `b_S` was fitted on seed-0 cells; the seed picks the deals inside the same panels,
   references and protocol, and D is a difference of two arms on the same deals.
9. **Numbering.** Amendment 1, item 5, says fork 3's resume after the GPU fault "will be Amendment 2". This amendment
   has taken that number: **the resume of fork 3 will be Amendment 3**, and the files amendment (`archive`, `arm`,
   `slots`) follows it under whatever number is next. Wherever the handoff notes say "Amendment 2" for the resume,
   read "Amendment 3".

### Amendment 3 (2026-12-24): fork 3's GPU fault and its resume, the half-dose leg dropped, and one panel fact, all before any gate game

Written after fork 3 ended (17:43:39 PST on 2026-12-24) and **before any game of either meter**: the gate's ledger
root does not exist and the cross tool has refused every plan until this commit. It changes no statistic, floor,
class, bar, pair count, panel, reference, seed or row of §9's table. The rulings are the ORCHESTRATOR's (session
gen3ai-42); agent `h1-opp-t` executed them and wrote this.

1. **The fault** (the ledger's INCIDENT entry of 2026-12-21). The GPU's firmware stopped answering while fork 3
   trained: first kernel line 17:12:54 PST, the last heartbeat at about 17:11:45. The launcher detected it, killed the
   child without a save and exited 10 after 18,682 s, at step 479,731,908, 268,262 short of the target. Only a reboot
   resets this card; the owner rebooted at 17:19:47 on 2026-12-24. Until then nothing of H1 ran.
2. **The resume** (ruling of 2026-12-21: approved, from the last clean checkpoint, as the equivalent of a launcher
   restart, §5.3). The launch's own argv with `--model` set to `checkpoints/checkpoint_479000119_steps.zip`
   ([`record_training/argv_h1_s7383_resume.txt`](record_training/argv_h1_s7383_resume.txt)). That file was written at
   17:00:14, before the fault; its sha256 is in
   [`record_training/resume_checkpoint_sha256.txt`](record_training/resume_checkpoint_sha256.txt). **The 731,789 steps
   trained past it were lost and trained again.** No pool snapshot and no in-loop evaluation was written between the
   checkpoint and the fault, so the resumed run met the pool it had at the checkpoint.
   - **The first start was refused and trained nothing.** The reboot had brought the login screen back onto the card,
     and the trainer refuses a run while a display process holds it
     ([`record_training/refused_start_s7383.txt`](record_training/refused_start_s7383.txt)). The launcher exited 3 after
     15 s; `metadata.json` and the checkpoint were byte for byte unchanged. The agent stopped `gdm.service` (the run SOP's
     own launch step, §1 item 0b) and launched the same argv again; the desktop is still off, and on the orchestrator's
     word stays off after this read, for the card's next run. The dry run had exited 0 with the display named only as an advisory.
   - **The second start is the resume:** launcher exit 0 after 1,226 s, one child start, final step 480,088,940. Both
     child argvs were read from the kernel and carry `--self-play-temp 0.5` once
     ([`record_training/childargv_s7383.txt`](record_training/childargv_s7383.txt)).
   - **How fork 3 now differs from its control, named:** the control's three forks, and forks 1 and 2 here, each ran
     in one start. Fork 3 ran in two, so its last 1.09M steps began from a saved checkpoint, with new environments and
     a new random stream. The pairs' final steps:

     | lineage | `opt` final | `ctl` final | `opt` − `ctl` | share of the 20M dose |
     |---|---:|---:|---:|---:|
     | 1 (s7381) | 480,051,802 | 480,052,004 | −202 | 0.001 % |
     | 2 (s7382) | 480,026,094 | 480,025,390 | +704 | 0.004 % |
     | 3 (s7383) | 480,088,940 | 480,026,231 | +62,709 | 0.31 % |

     No line of this file, of `h1_rule.py`, of `make_files.py` or of the cross's entry limits the step gap of a pair (a
     file must be at or past 480,000,170, and its newest checkpoint within 98,304 steps of its final): all three pass.
   - **Launcher wall, all starts:** 56,365 s before the reboot + 15 s + 1,226 s = **57,606 s = 16.00 GPU-h** of the 19.0.
3. **The config guard FAILed on fork 3's final, on keys the resume itself writes, and the orchestrator ruled.**
   `config_diff.py metadata` (its rule is exact on three keys, written for a fork of one launch) printed six:

   | key | control | fork 3 |
   |---|---|---|
   | `run_dir`, `run_name`, `self_play_temp` | | the registered three |
   | `model` | the parent's `final_model.zip` | its own `checkpoint_479000119_steps.zip` |
   | `_recipe_record_role` | `fork` | `restart` |
   | `_recipe_record_inherited` | four knobs, three with the source `parent metadata.json:cli_args` | the same four knobs at the same values, the source `metadata.json:cli_args` |

   Fork 3's record from before the resume holds the control's value for all three, and passed this guard at its first
   save. At the pin the last two are written from the launch's role (`src/main/train/recipe_surface.py`, lines
   464 and 465). No recipe value differs. **Ruling (2026-12-24, before any gate game, on
   configuration records alone):** for fork 3's final only, `model`, `_recipe_record_role` and
   `_recipe_record_inherited` are accepted at exactly the values above; every other key as registered. Fork 3 is not
   VOID. The orchestrator checked it independently: X76's own s7383 run, since restarted, carries the same role and
   source labels in its record, so they are what a restart writes and not a recipe change. The guard's
   rule and code are unchanged, and its FAIL is on record in
   [`record_training/guards_s7383.txt`](record_training/guards_s7383.txt).
4. **The half-dose leg is DROPPED** (§6.1 and §10 let the orchestrator drop it, first when the queue behind this read is
   waiting; ruling of 2026-12-21, when H2 XCAL's legs were queued on the card). H2 has since been played on the CPU and
   the card's next work is COOL; the drop stands. `arm-half` was not run and `files_half.json` keeps three rows, so its
   legs stay unplayable. The pool leg is played.
5. **H2's reading changes nothing here.** H2 XCAL read `NOT-CONTRADICTED` on 2026-12-24 (its PREREG §17): no gross
   failure of this cross on six contrasts outside its fit. §6 and §9 stand as registered.
6. **home72 holds one team under two file names** (`dbbfac7bd5` and `63eda9d8d491d6a4`), and
   [`read_spec_kakuna.json`](read_spec_kakuna.json) declares no `team_aliases`. If Kakuna is played, the rule's team
   clustering counts that team as two. Only the INTERVAL of `opt_home` is touched, by about 0.08 pp a side as measured on
   Z12; not the net's point, whose sign decides `opt_net`, and nothing on U. The spec is not changed.
7. **Numbering.** Amendment 1's item 5 and Amendment 2's item 9 reserve this number for the resume. The files
   amendment is Amendment 4, below, in the same commit.

### Amendment 4 (2026-12-24, the files amendment of §5.4): the three forks ended; their finals are FIXED before any game

It completes [`files.json`](files.json) and fills the Kakuna slots. It changes no rule, bar, seed, panel or pair count.

1. **The three forks** ([`record_training/driver.status.txt`](record_training/driver.status.txt)):

   | fork | launched (PST) | launcher wall | final step (control's) | `final_model.zip` sha256 (archive copy) |
   |---|---|---:|---:|---|
   | `rb_h1_oppt_s7381` | 12-21 01:34 | 18,917 s | 480,051,802 (480,052,004) | `5fb36afb49d7fcfcf2c1950ea531b83c77e5e0fe791812d7497049325b0313a6` |
   | `rb_h1_oppt_s7382` | 12-21 06:51 | 18,766 s | 480,026,094 (480,025,390) | `e8dfeabd7e8208d44265c2bed689af7c011e6f0c369f6fb462021c5146f6dc3d` |
   | `rb_h1_oppt_s7383` | 12-21 12:05, resumed 12-24 17:23 | 18,682 + 15 + 1,226 s | 480,088,940 (480,026,231) | `906519df01e92bca5ceab6f1c8de01953d3dfde8d155d4c2bff096d25106902f` |

   **57,606 s = 16.00 GPU-h of launcher wall** (§10 priced ≈ 15.8; the hard stop is 19.0).
2. **§5.3's guards** ([`record_training/`](record_training/): `guards_s7381.txt`, `guards_s7382.txt`,
   `guards_s7383.txt`): launcher exit 0 at each fork's end; the newest checkpoint 51,795 / 26,040 / 88,837 steps before
   the final (the bound is 98,304); the recorded pin `9e97cad5` and the parent at §3's sha256; the magnet line, greedy
   sentinels and no void string on every start that trained; `ent_coef` 0.0, `magnet_kl_coef` 0.05,
   `final_model.magnet.pt` beside the final; the trunk fp32; **the effective-lever guard OK on all three records and on
   every start**; **K9(b) PASS on all three** (judged max 3.0e-4 / 3.1e-4 / 3.1e-4 against 1e-3; p99 4.0e-5 / 4.4e-5 /
   5.1e-5 against 1e-4; 203 / 203 / 210 rows, fork 3's holding the steps trained twice); the config guard OK on forks
   1 and 2 at the first save and the final, and on fork 3 at the first save, with its final under Amendment 3's item 3.
   No fork is VOID.
3. **`make_files.py archive`:** each fork's four files copied to
   `/home/goodlad/gen3ai_archive/h1_opp_t/finals/rb_h1_oppt_s738N/` with a `finals.json`, hashed before and after. For
   forks 1 and 2 the four hashes equal the record the boundary step wrote before thinning. Fork 3 is not thinned.
4. **`make_files.py arm`:** [`files.json`](files.json) (sha256 `6ecb141427956184286f089120eb5b3534925de61a0b28a96cb1802193eb243e`) holds six
   rows and seven references; `make_files.py check` re-hashed all 13; `python -m main.refcal.cross load-check
   --registration h1_opp_t` loaded all 13 in the play tool at pin `15136b61` on the CPU
   ([`load_check_15136b61.log`](load_check_15136b61.log)); `h1_rule.py selfcheck` PASS; `python -m main.deals check`
   finds no deal shared with another registration.
5. **`make_files.py slots`:** the three Kakuna slots under `/home/goodlad/gen3ai_archive/h1_opp_t/kakuna_slots/` hold
   the finals at the manifest's sha256. No Kakuna game is played unless the gate reads `AHEAD`.
6. **`config_diff.py` is left byte for byte as registered**, its docstring included. The docstring still names
   `config_diff_test.py` and `config_guard_rehearsal.log`; the files are
   [`h1_config_diff_test.py`](h1_config_diff_test.py) and [`guard_rehearsal.log`](guard_rehearsal.log).
7. **Disclosures of the training window.**
   - The card sat idle from 00:14 to 01:34 PST on 12-21 while this registration was written, about 90 s and 48 s at the
     two fork boundaries, and from the fault to the reboot.
   - An untracked `premise_k1.json` lay in the main checkout for a few minutes at about 00:04 on 12-21 (moved out).
   - `main`'s routine gate carried one collection error from 01:34 to 02:50 on 12-21 (Amendment 0, item 5).
   - A worktree bootstrap ran for about 40 s at 16:47 on 12-21, at nice 19 but not pinned to the agent cores, while
     fork 3 trained.
   - In-loop evaluation lines were seen on 12-21: one of the control's and about a dozen of fork 3's (Amendment 1, item
     4). They are pool-team telemetry, not a meter here. None was read on 12-24.
   - The driver has no stop of its own for a single launch past 7.0 h; the longest took 5.3 h.
   - No rehearsal of the cross was played (§7 allows one and does not require it). The first leg is the first play of a
     schedule seed other than 0 on real files (Amendment 2, item 8).

## 15. The READ (2026-12-24)

**The gate reads `NOT-SEPARATED`: D = +0.01 pp [−0.78, +0.80] (90 %), no lead or cost detected. No Kakuna game is
played. Label `NOT-AHEAD (NOT-SEPARATED)`.** The record is [`record/`](record/): the four legs' `report.json`,
`gate.json` (the registered class, written once from the three U legs before the pool leg began), `gate_with_pool.json`
(the same class, D, interval and pairs, with the REPORTED pool block), `verdict.json` and the status lines.

- **What was played.** The three U legs on the card at pin `15136b61`, both arms on schedule seed 1 (Amendment 2), 42
  cells × 500 mirrored pairs each, 126,000 games, every cell whole, three distinct regimes (`0c972bc06eab468f`,
  `04c74bb478c5f351`, `88f0de6fbb7e15a9`), one venue; 17:51 to 19:13 PST (1,504 + 1,622 + 1,766 s). Then the pool leg,
  42,000 games (1,621 s, ended 19:40:18). One look a leg; no leg was resumed or replayed. Blind: no cell, row mean or
  grand mean was read before `h1_rule.py gate` had written its file at 19:13:17.
- **The statistic.** H in pp, 21 cells a file:

  | lineage | `ctl` (X76 round 1) | `opt` (the H1 fork) | d_N |
  |---|---:|---:|---:|
  | 1 (s7381) | 53.72 | 53.56 | −0.16 |
  | 2 (s7382) | 53.32 | 54.03 | +0.72 |
  | 3 (s7383) | 54.58 | 54.06 | −0.52 |

  D = +0.011; s² = 0.406 pp², so s² / 3 = 0.135 is under the floor 0.233 and the floor ran (no `SAMPLE-WIDER`); SE
  0.483, half-width 0.79 pp; no end at the boundary.
- **Fork 3 is both the resumed fork (Amendment 3) and the lowest pair.** Reported as a fact; nothing is inferred from one
  fork.
- **REPORTED, deciding nothing.** The Student-t interval on 2 df: [−1.06, +1.08]. The pair-redraw bootstrap (files
  fixed): [−0.42, +0.43]. D by panel: `forum72` +0.40, `heldout72_hpfix` −0.38, `p72` +0.02. Converted by G1's slope:
  about +0.01 Kakuna pp (the products of the interval ends run −0.57 to +0.58). **The pool leg** (familiar teams, 7 cells
  a file): D = −0.44 pp [−1.45, +0.57], pairs +0.59 / −1.11 / −0.79. The half-dose leg was dropped (Amendment 3, item 4).
- **What it licenses (§9).** Sharpness closes in fork form on the swap line from both sides: the regulariser by the swap's
  own plateau, the data by this read. No further recipe fork is proposed on these lineages, with Amendment 1's one named
  exception, COOL (step size), which AVG licensed. Read it with the interval, never as "opponent temperature does
  nothing": the gate saw an in-house lead of +1.5 pp at least 87 times in 100 and mostly cannot see one under about
  +0.8 pp (§6.3), roughly +0.4 pp against Kakuna at G1's slope. One temperature, one dose, three lineages of one ancestor,
  on a policy already sharp (its opponents' off-best moves fell from 14.2 % to 7.5 %, §4.5).
- **The proxy's one-sided line (§9) is not printed:** Kakuna plays only on `AHEAD`. H2 XCAL is the two-sided test. The six
  files' Kakuna cells are unplayed; the spec is checked and its slots are filled.
- **A false start, before any game.** The push of Amendments 3 and 4 lost a race to another landing, and the agent's
  command chain started the legs all the same. The cross tool refused at its plan (exit 3: `main` still held the
  three-row manifest); no ledger root was made and no game played
  ([`record/refused_plan1.txt`](record/refused_plan1.txt)). The amendments landed as `3b2038ef0` and the legs started
  after it, at 17:51:41.
- **Cost.** Training 16.00 GPU-h, the cross 1.81 GPU-h (6,513 s), **17.81 GPU-h in all**; no hard stop was reached. The
  lease was released at 19:40:18 PST and read FREE.
- **Kept on disk:** the three run dirs (forks 1 and 2 thinned to their 10M nodes and final; fork 3 whole), the archive
  copies of the finals, the slots, the legs' ledger root and work dirs under `/home/goodlad/gen3ai_archive/h1_opp_t/`.
  Nothing of the control or of any other experiment was touched.
