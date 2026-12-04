# X73 (ENT-STACK) — the swap on Segment B's three plateau candidates, paired by parent: PRE-REGISTRATION (2026-11-28)

**Status: REGISTERED 2026-11-28, blind: before any X73 training step, any X73 game and any read, and before any
Segment B candidate exists. NOTHING HAS TRAINED and no launch is authorised by this file.** The launch is the
orchestrator's GO (§4.4), through a window chain the Training session builds (§13). Nothing below changes after the
first fork launches except by a dated amendment that says why, written before the game it governs.

**This is a NEW registration, resting on the orchestrator's queue ruling, and not on any banked class.** X70's read
(`../x70_ent0_control_2026-11-13/PREREG.md` §15.4) licenses only registering a matched-realised-entropy arm; CE-3d's
PASS licensed X70. The orchestrator's queue places this item after X72 ("the swap … as a paired fork screen on
Segment B's three plateau candidates, one swap fork and one unchanged fork per candidate, +20M"), from the
post-Segment-B proposal's row C2, "ENT-STACK" (`~/.cache/gen3ai/handoffs/post_segb_queue_proposal_2026-11-25.md`,
§3 and FINDINGS F7–F10), and from the 2026-11-25 screening ruling: screen a lever on forks, paired by parent, with a
half-width under 1 pp, rather than on fresh cells. X73 is the next free X number (`git grep -Iw X73 -- designs src
scripts` was empty at the registration).

**The question.** Does the swap lift lineages that were trained from scratch and already train with a small entropy
bonus (`ent_coef` 0.0125), on three independent parents, at +20M?

**The tier is FULL** (`../../README.md` § Registration tiers): it is the first lever read replicated at the lineage
level (UNDERSTANDING §7 rule 19), its class feeds a recipe question for the BOUNDARY-1 base, and it commits ≈ 26
GPU-h.

**Abbreviations, and what every code means.**

| code | meaning |
|---|---|
| X73 / ENT-STACK | this registration: does the entropy swap "stack" on top of a lineage already at a low entropy bonus |
| the swap | `--ent-coef 0 --magnet-kl-coef 0.05`: the entropy bonus switched off and replaced by a pull toward "the magnet", a frozen copy of the policy refreshed every 2,000,000 steps, with weight β = 0.05 on the Kullback–Leibler (KL) divergence KL(π ‖ π_mag) over the legal actions (CE-3d's arm) |
| `ent_coef` | the weight of the entropy bonus in the PPO (proximal policy optimisation) loss |
| Segment B | BOUNDARY-1 Amendment 6 item 3: BOUNDARY-1's control cell C (three from-scratch runs at the production architecture, `ent_coef` 0.0125) continued in 50M legs until each reads plateau, at most to 300M; runs `rb_b1c_s5101`, `rb_b1c_s5102`, `rb_b1c_s5110` |
| BOUNDARY-1 (B1) | the from-scratch campaign whose cell C these runs are (`../boundary1_scratch_2026-11-09/PREREG.md`) |
| candidate | a Segment B run's final at the leg end where it reads `TIER1_PLATEAU` (the plateau meter's tier-1 "no gain over the node 50M earlier"), else at its last leg (300M) |
| parent | one candidate, the network a pair of X73 forks starts from |
| swap fork / unchanged fork | a +20M fork of a parent with the swap typed / with nothing typed (the parent's recipe, `ent_coef` 0.0125) |
| P\* | `rb_x26_s2601` at step 280,000,170, the production-recipe plateau every X35 fork starts from (`pstar_plateau`) |
| CE-3d | the trailing-magnet screen: three P\* + 20M swap forks beat the eight unchanged P\* + 20M forks (C0) head to head, +3.97 pp [+3.31, +4.63] |
| C0 | `rb_x35_c0_s3501`–`s3508`, P\* + 20M at the production recipe (`ent_coef` 0.05) |
| X67 | the `ent_coef` 0.0125 screen on P\* forks: +1.97 pp [+1.35, +2.59] over C0; the swap over X67's forks read +1.01 pp [−0.12, +2.13] |
| X70 | `--ent-coef 0` with no magnet on P\* forks: the swap beat it +0.73 pp [+0.22, +1.23] |
| X72 | the swap forks of P\* carried on in +20M rounds toward their plateau (the queue item before this one) |
| Kakuna | Metamon's strongest published policy (`metamon:Kakuna`), our external opponent |
| F / H / P / U | the three 72-team panels of unfamiliar teams `forum72`, `heldout72_hpfix`, `p72`; U = the three at equal weight |
| K9(b) | the behaviour-policy consistency check (does the learner's log-probability of each played action match the one stored at play time) |
| pp | percentage points of win rate (a draw scores 1/2) |
| pin | the commit a run's code is frozen at |
| GPU-h / lane-h | hours of the one card / of one CPU read lane |
| SD / SE / df | standard deviation / standard error / degrees of freedom |

**In one paragraph.** For each of the three Segment B candidates, two forks of +20M at the parents' own training pin
`15136b61`: one with the swap typed, one with nothing typed. Six forks, one at a time, swap first within each parent.
Then each parent's swap fork plays its own unchanged fork, one cell of 16,000 mirrored pairs (3 cells, 96,000 games,
on the card, one look). **The deciding statistic is D = the mean of the three paired leads, with a 90 % interval that
treats the parents as a sample, its variance floored at a banked-fork planning figure: `STACKS` (lower end > 0) /
`COSTS` (upper end < 0) / `NOT-SEPARATED` / `INCONCLUSIVE`.** The interval's half-width is 0.72 pp while the forks
spread no more than the floor assumes; P(`STACKS`) is 0.66–0.81 at a true +1 pp and 0.92–0.99 at +1.5 pp (§6.3). **No
Kakuna read follows under this registration, on any class** (§8: the read the rule could run sees the GUESSed
effect less than one time in ten). Price ≈ 26.3 GPU-h (§12), no CPU lanes. A disk HOLD before the last forks is
likely and is the owner's to resolve (§11).

---

## 1. Why now, and what this can and cannot say

**What is banked** (the ledger wins any disagreement with this summary).

| read | result | record |
|---|---|---|
| swap vs C0, P\* forks, head to head | +3.97 pp [+3.31, +4.63], `PASS` | CE-3d §16 |
| swap vs X67's forks (`ent_coef` 0.0125), reported | +1.01 pp [−0.12, +2.13]: "plausibly the lower uniform push alone" | CE-3d §16 |
| swap vs X70 (ent 0, no magnet) | +0.73 pp [+0.22, +1.23], `ANCHOR-ADDS`, `ENT-BELOW-SWAP`, `LR-MOVED` | X70 §15 |
| swap vs C0 on Kakuna, F and H | +2.61 pp [+0.95, +4.28], `KAKUNA-CONFIRMED`; against X67's finals there +0.86 pp [−1.98, +3.71] | ledger 2026-11-18 |
| the parents now | `rb_b1c_s5101` / `s5102` at 250M, `s5110` running its leg to 250M, all `CLIMBING` (every 10M check `GAIN` through 200M); policy entropy ≈ 0.603 / 0.604 nats at 250M (`main.ops.tb_read --tag train/entropy_loss`, read 2026-11-28); `lr_median` 0.0001206 (s5101, `rb_b1c_s5101_to250M.dose.txt`) | `~/.claude/jobs/x35/segB/` |

**Why it matters.** Every swap result so far is about forks of ONE network, P\*, which trained at `ent_coef` 0.05.
BOUNDARY-1's base already trains at 0.0125 (the owner said yes on 2026-11-11), and on P\* the swap's lead over 0.0125
was not resolved (+1.01 pp, interval holding 0). So the swap's increment over the recipe the next base would use is
both the open question and the smaller number. Three from-scratch parents answer it at the lineage level, which no
fork of P\* can (UNDERSTANDING §7: a lever is replicated only across independent parents).

**What the two arms' losses are** (X70 §1's algebra). β · KL(π ‖ π_mag) = −β · H(π) − β · Σ π log π_mag. So the
unchanged fork carries a uniform push 0.0125 · H(π); the swap fork carries no `ent_coef` term and the KL term, whose
minimum is π = π_mag (stay near the copy of yourself from up to 2M steps ago). The P\* swap forks ended sharper than
X67's (0.49 against 0.66–0.69 nats), so in practice the swap sharpens past 0.0125.

**What X73 can say.** Whether the swap, typed on a from-scratch lineage at 0.0125, beats the unchanged recipe after
+20M, averaged over three independent parents, at the reach of §6.3.

**What it cannot say.**

1. **Nothing about the plateau height.** +20M from a candidate is a screen of the first 20M, as CE-3d and X67 were.
   Whether the lead grows, holds or fades with dose is X72's question on P\*.
2. **Nothing against Kakuna** (§8).
3. **Not which half of the lever works** (X70's question stays where X70 left it).
4. **Not the recipe at the production default.** Both arms start from networks trained at 0.0125; the production
   default stays 0.05 and nothing here moves it.
5. **Three parents is a small sample.** The interval treats them as a sample of lineages; its variance has 2 df, so
   the registered interval leans on a banked planning floor for the fork spread (§6.2), and a lever whose lift
   depends strongly on the parent is labelled, not resolved (§6.4).

**A GUESS, written before any step (it binds nothing).** D ≈ +1.0 pp (80 % range −0.5 to +2.5), the swap over X67 on
P\* (the proposal's figure). The swap forks end at 0.35–0.45 nats from ≈ 0.60, and the floor (§7) does not fire.

## 2. The parents, named by rule

**The rule.** The three parents are, in this order, the candidates of `rb_b1c_s5101`, `rb_b1c_s5102` and
`rb_b1c_s5110`, each read from its marker `~/.claude/jobs/x35/segB/<run>.candidate`, which Segment B's window chain
(`/home/goodlad/gen3ai_archive/segb_window_chain.sh`, `candidate()`) writes once, when the run stops:

| marker field | what X73 takes from it |
|---|---|
| `final=models/<run>/final_model.zip` | the fork's `--model` (absolute: `/home/goodlad/dev/gen3ai/models/<run>/final_model.zip`) |
| `final_sha256` | the parent's identity: the file must hash to it at GO and immediately before each of the pair's two launches |
| `stop_step` | the leg level (250,000,000 or 300,000,000, or 200,000,000 if a run reads plateau there); the pair's target is `stop_step` + 20,000,000 |
| `tag` | `PLATEAU` or `NOT-PLATEAUED`: recorded beside the parent, never a selection |
| `newest_checkpoint`, `status` | recorded |

The parent's step is its final's own (its sidecar), as the launcher's dry run prints it ("checkpoint at
250,071,457 (sidecar)" for s5101 at 250M today).

**No selection.** All three candidates are parents whatever their tag or step; no parent is chosen after a
candidate's number is seen. **A run with no marker** (Segment B HOLDs, or ends by its GPU-h budget, before that run
stops) means X73 does not launch: the orchestrator rules by a dated amendment before any X73 step. A marker whose
`final_sha256` no longer matches the file is a HOLD.

**Blindness.** The registration is written before any candidate exists. Segment B's own plateau verdicts are not an
X73 input beyond the marker; reading them changes nothing here.

## 3. The arms, seeds, pin, dose

| parent | swap fork | unchanged fork | `--steps` (both) |
|---|---|---|---|
| 1. `rb_b1c_s5101` | `rb_x73_swap_s7351` | `rb_x73_ctl_s7361` | `stop_step` + 20,000,000 |
| 2. `rb_b1c_s5102` | `rb_x73_swap_s7352` | `rb_x73_ctl_s7362` | the same rule |
| 3. `rb_b1c_s5110` | `rb_x73_swap_s7353` | `rb_x73_ctl_s7363` | the same rule |

- **The swap fork** types `--ent-coef 0 --magnet-kl-coef 0.05`; the refresh cadence (2,000,000) is the flag's
  default, as in CE-3d. **The unchanged fork** types no recipe knob: `ent_coef` 0.0125 and every other knob come from
  the parent's record. **This is the paired control**: same parent file, same pin, same target step, same pool
  re-seeding at the fork, a different seed and the lever.
- **Seeds 7351–7353 and 7361–7363.** None appears as a seed or run name in `src/`, `designs/`, `scripts/`,
  `tools/`, `models/` or the run archive (searched 2026-11-28: every textual hit is a digit string inside a decimal).
  A new seed per fork, as every X35 fork carries; no seed is shared within a pair, so a pair's two forks see
  independent luck.
- **Pin `15136b61634b667bb9da5ccc6647ff9265238829`**, the parents' own launch pin (every parent's `pin_history` is one
  entry at it, 0 to its last step), on every launch. It is on main, carries `src/main/launcher/pinned_data_test.py`
  (so its runs read their own `data/`, and queuing X73 freezes no `data/` change on main, root rule 6), and is
  BOUNDARY-1's look pin and Kakuna pin. §4.2 is the evidence that it takes the magnet.
- **Dose.** Both forks of a parent start from one file and stop at one target: +20M less the parent final's
  overshoot (+19,928,543 for s5101 at 250M). Effective batch 65,536 and 10 epochs, the parents' (`main.dose`).
  `--fork-lr` is untyped in both arms (the parents' adaptive learning-rate controller continues; X72 §4.2 item 3).
- **Order:** swap 7351, unchanged 7361, swap 7352, unchanged 7362, swap 7353, unchanged 7363, one at a time. The
  swap goes first so that a lever-own failure (§9) costs no control fork; alternating keeps the day and the box's
  load balanced within a parent. All six train before any cell is played.
- **No interval restart falls inside a launch** (`--restart-interval-hours 24`; a launch is ≈ 4.2–4.4 h).
- **The parents' run dirs are never written**: every launch is a FORK into its own new run dir (`--run-name`).

## 4. The launch commands, their validation, and the GO

### 4.1 The commands

```bash
PIN=15136b61634b667bb9da5ccc6647ff9265238829
M=/home/goodlad/dev/gen3ai/models/rb_b1c_s51NN/final_model.zip     # the parent's marker `final`
T=<stop_step + 20000000>
# swap fork of parent N
python -m main.launcher --restart-interval-hours 24 --pin-commit $PIN --model $M --steps $T --device cuda \
  --ent-coef 0 --magnet-kl-coef 0.05 --seed 735N --run-name rb_x73_swap_s735N
# unchanged fork of parent N
python -m main.launcher --restart-interval-hours 24 --pin-commit $PIN --model $M --steps $T --device cuda \
  --seed 736N --run-name rb_x73_ctl_s736N
```

No kit arm exists for X73; adding one is a code unit outside this registration, so the direct command is the
registered form, as X71's and X72's were.

### 4.2 The fork pin: what was EXECUTED on CPU at the registration

From a worktree at `517a45918` (origin/main), `CUDA_VISIBLE_DEVICES=""`, nice 19 on the agent cores, against the
existing 250M final of `rb_b1c_s5101` (step 250,071,457; `--steps 270000000`). Nothing was created under `models/`
(no `rb_x73_*` dir exists after).

| what | pin | result | record |
|---|---|---|---|
| `python -m main.checkargs --argv "<swap argv>" --pin` | `15136b61` | exit 0: "argv validated against PINNED parser @15136b61 … 395 options" | [`checkargs_x73_swap_s7351_at_15136b61.txt`](checkargs_x73_swap_s7351_at_15136b61.txt) |
| the same, unchanged argv | `15136b61` | exit 0 | [`checkargs_x73_ctl_s7361_at_15136b61.txt`](checkargs_x73_ctl_s7361_at_15136b61.txt) |
| the same, swap argv | `9e97cad5` | exit 0 (390 options) | [`checkargs_x73_swap_s7351_at_9e97cad5.txt`](checkargs_x73_swap_s7351_at_9e97cad5.txt) |
| `python -m main.launcher --dry-run`, swap | `15136b61` | exit 3, stopping ONLY at the registering shell's two refusals (the hidden card; nice 19). Role `FORK of …/rb_b1c_s5101`; pin `15136b61` (source `pin_commit`); `ent_coef 0.0 (TYPED)`, `magnet_kl_coef 0.05 (TYPED) production: 0.0`; n_epochs 10, `behaviour_check 'warn'`, seed and the rest restored from the PARENT's record; `--steps 270,000,000 vs checkpoint at 250,071,457 (sidecar) → +19,928,543`; `fork arch ✓ compatible`; disk 61.20 GiB free vs 27.39 GiB REQUIRED | [`dryrun_x73_swap_s7351_at_15136b61.txt`](dryrun_x73_swap_s7351_at_15136b61.txt) |
| the same, unchanged | `15136b61` | exit 3, the same two refusals; `ent_coef 0.0125` restored, no magnet line; the same steps; 27.39 GiB REQUIRED | [`dryrun_x73_ctl_s7361_at_15136b61.txt`](dryrun_x73_ctl_s7361_at_15136b61.txt) |
| the same, swap | `9e97cad5` | exit 3, the same two refusals; resolves as at `15136b61` | [`dryrun_x73_swap_s7351_at_9e97cad5.txt`](dryrun_x73_swap_s7351_at_9e97cad5.txt) |
| the same, swap, `--pin-commit` omitted | — | exit 3, the same two refusals; the launcher takes the pin from the checkpoint: `15136b61 (source: checkpoint)` | [`dryrun_x73_swap_s7351_no_pin.txt`](dryrun_x73_swap_s7351_no_pin.txt) |

**From the source** (git, the same day):

- The magnet landed at `251bbfb87` (config v170) and the startup fit check's fix that let a magnet launch pass its
  first step on the card is `13c50a5e6` (CE-3d Amendment 3); **both are ancestors of `15136b61`**.
- `src/agents/training/magnet.py` and `src/agents/training/update_fit.py` are **byte-identical at `15136b61`,
  `9e97cad5` and origin/main** (`git diff --quiet`), and neither has changed on main since `15136b61`.
- `MODEL_CONFIG_VERSION` is **170** at `15136b61` and at origin/main, and the parents' `model_config.json` records
  `config_version` 170. At `9e97cad5` it is **161**.

**The answer: a fork of a run trained at `15136b61` takes the magnet at `15136b61` itself.** The pin parses the flag,
resolves it onto a fork of the parent, carries the fit-check fix, and is the parents' own code, so the unchanged fork
is exactly "the parent continued" and the swap fork differs from it by the lever only. **`9e97cad5` is rejected**:
it is the production side pin `f4b25238` plus the magnet's backport, a different game, observation and learner from
the one the parents trained on, and its config version (161) is below the parents' (170). Its dry run passing is
NOT evidence that it can load them: the launcher's `fork arch` line is HEAD's `check_compatible`, and the child's
ModelVersion round-trip is "child-only" (the dry run says so). **HEAD is rejected** as a pin: it would put two and a
half weeks of main's changes between each parent and its forks.

**UNVERIFIED, each with the check that covers it:**

1. **The magnet on the card at a main-lineage pin.** Every magnet run so far trained at `9e97cad5` (CE-3d, X72). At
   `15136b61` the magnet's own two files are the same bytes, but the rest of the learner (`instrumented_ppo/ppo.py`,
   `train_setup.py`, `rust_rollout/build.py`, `main/train/*`) is main's, not the backport's. The first swap launch
   is the check: §5.3's banner and `magnet/refreshes`; a lever-own FATAL STOPS the screen (§9).
2. **A swap final loads in the play tool at `15136b61`** (a v170 config with `magnet_kl_coef` 0.05 and a
   `final_model.magnet.pt` beside it). No such final exists at this pin. Covered by the cross plan's load step; a
   refusal is a HOLD.
3. **The rate across the fork** (`fork_lr None`): where each fork's controller starts. Reported (§10), no bar.
4. **The dry run from a nice-0 shell with the card visible** (no lease here): GO condition G3.

### 4.3 What the first launch of each swap fork must show (CE-3d's banner check)

```json
{"expect": "beside the entropy bonus (ent_coef 0; the KL's own entropy part adds 0.05 to that weight)",
 "void": ["ent_coef   | 0.05 ", "ent_coef   | 0.0125 ", "ent_coef   | 0.1 ", "[ModelVersion] FATAL"],
 "within_min": 30}
```

The expected text is the line `magnet.attach` prints; **UNVERIFIED that `15136b61` prints it verbatim** (the file is
byte-identical to `9e97cad5`'s, where it did). Each unchanged fork must show NO `[MAGNET]` line and `ent_coef` 0.0125;
a magnet line on an unchanged fork is a VOID.

### 4.4 The GO conditions (the orchestrator's, with the Training session)

| | condition |
|---|---|
| G1 | X72's chain has written its end line (or the orchestrator has ruled on its HOLD), X72's card work is done, the card is empty, and the launching session holds the GPU lease |
| G2 | all three Segment B markers exist and each parent file hashes to its marker's `final_sha256` |
| G3 | the dry run of the next launch exits 0 with the card visible from a nice-0 shell and prints the role (`FORK of …/rb_b1c_s51NN`), pin `15136b61`, the arm's `ent_coef` (0.0 / 0.0125), `magnet_kl_coef` (0.05 / absent) and the expected `--steps` |
| G4 | free disk ≥ that dry run's REQUIRED figure; at GO, also ≥ the first launch's REQUIRED + 5 × 5.5 GiB (§11), so that the screen is not stranded after one parent. Short ⇒ HOLD; the chain deletes nothing |
| G5 | the play checkout at `15136b61` (§5.2) exists and verifies |
| G6 | the cross's plan, driver and reader, the floor's reader and the VOID-guard reader are built and checked (§14); until then no launch |
| G7 | the lease covers the whole screen (≈ 26.3 GPU-h, §12) plus 12 h; it ends 2026-12-11 15:42 PST |

## 5. The meter

### 5.1 The paired cross (DECIDES)

- **Cells:** for each parent p, the swap fork of p (the player) against the unchanged fork of p: **3 cells × 16,000
  mirrored pairs = 96,000 games**, each fork's `final_model.zip`, both sides greedy, batches of 500 pairs, schedule
  seed 0, the players' eval team builder (no panel), `--oracle-reveal-mode off`, purpose `ab`, label `x73_ent_stack`,
  family `x73_swap_vs_ctl_h2h`, request `x73_swap_vs_ctl`. X70's protocol with the cell size a parameter.
- **Only the same-parent cells are played.** In a full 3 × 3 cross the cross-parent cells carry the two parents'
  difference, which cancels in the mean but adds no degree of freedom to the fork spread (`x73_rule.py`'s
  docstring); the games are better spent on the three paired cells.
- **`INCONCLUSIVE`** iff any cell is missing, not `OK`, or holds other than exactly 16,000 completed pairs after the
  driver's resume. Then no statistic is computed and the chain HOLDs.
- **One look.** The cross is played once, after the sixth fork's VOID guards; no top-up, no replay.

### 5.2 Play pin and venue

**Play pin `15136b61`**, the training pin of all eight files (parents and forks): no pin gap between how a file
trained and how it plays. The BOUNDARY-1 look checkout `/home/goodlad/dev/gen3ai-worktrees/b1_look_pin` (at
`15136b61` on 2026-11-28) is used read-only if it verifies (`rev-parse`, clean `src` and `data`); otherwise a fresh
detached checkout. **Venue: the card**, under the lease, one venue a cross (X70 §14.2). **Hazard carried from
BOUNDARY-1:** the look engine's CUDA rehearsal at this pin was killed by its own 720 s run bound during the cold
compile of the eval graphs (B1 PREREG, the card check of 2026-11-17); the cross's run bound must allow a cold compile
and its caller exports a fresh `TORCHINDUCTOR_CACHE_DIR`, as BOUNDARY-1's looks did ("plan A").

### 5.3 REPORTED crosses (decide nothing)

**Each fork against its own parent:** 6 cells × 2,000 mirrored pairs = 24,000 games, the same protocol, family
`x73_fork_vs_parent_h2h`. They say whether the unchanged recipe still moved a candidate in 20M (a `PLATEAU` parent
should not move much; a `NOT-PLATEAUED` one may), and give a second, noisier estimate of D as
(swap vs parent) − (unchanged vs parent), with the game-noise interval only. Played after the deciding cross.

## 6. The rule ([`x73_rule.py`](x73_rule.py); self-check [`selfcheck.log`](selfcheck.log))

### 6.1 The statistic and the class

d_p = the swap fork's score against its own unchanged fork, in pp, minus 50. Then

```
D       = mean(d_1, d_2, d_3)
s2      = the sample variance of the three d (ddof 1)
V_FLOOR = 2 × 0.5² + 2500 / (2 × 16,000) = 0.578125 pp²
SE      = sqrt(max(s2, V_FLOOR) / 3)
90 % interval = D ± 1.6449 × SE         (half-width ≥ 0.7221 pp)
```

| class | condition | reading |
|---|---|---|
| **`STACKS`** | the interval's lower end > 0 | on these three lineages the swap beats the unchanged recipe at +20M |
| **`COSTS`** | the upper end < 0 | the unchanged recipe beats the swap on these lineages at +20M |
| **`NOT-SEPARATED`** | neither | quoted with its upper end and §6.3's power line: "the swap adds less than `<hi>` pp at +20M on these lineages" |
| **`INCONCLUSIVE`** | an input is missing or invalid (§5.1) | never interpreted |

**Rule 8:** an end within 1e-9 pp of 0 satisfies neither class and is recorded in `near_boundary`.

### 6.2 Why this interval

- **The claim is about the lever across lineages**, so the parents are a sample and each d_p carries the two forks'
  luck, the lever-by-parent spread and game noise. Its sample variance has 2 df.
- **The exact small-sample interval (Student t on 2 df) cannot meet the 1 pp target**: its median half-width is
  0.89–1.07 pp at the banked fork spreads and its power at +1 pp is 0.45–0.55 (`power.log`). It is REPORTED.
- **The floor is a fact-derived planning figure, not a fit.** The banked P\* + 20M forks spread, beyond game noise,
  by an SD of ≈ 0 (the swap's three, in CE-3d's and X70's crosses), ≈ 0.21 pp (X70's four, from X70 §15.1's column
  means), ≈ 0 (X67's three) and ≈ 0.39 pp (C0's eight) (X70 §6.1). The floor takes **0.5 pp a fork**, above every
  banked figure, on each side of a pair. Whether forks of a from-scratch candidate spread like forks of P\* is
  UNVERIFIED; if they spread more, the sample variance takes over (`SAMPLE-WIDER`) and §6.3 prices the cost.
- **The normal multiplier with the floored variance** is valid (coverage ≥ 0.90) while the true spread is at or
  under the floor, and under-covers above it; the max with the sample variance limits that.

### 6.3 Operating characteristics ([`power.log`](power.log): `x73_rule.py simulate`, 50,000 reps a row, seed 20261128)

Model: d_p = effect + τ_p + e_p − f_p + game noise; σ_F = a fork's luck SD (each side), σ_τ = the lever-by-parent SD.

| σ_τ / σ_F (pp) | median half-width | false `STACKS` at 0 | coverage at 0 | P(`STACKS`) at +0.5 | **+1.0** | +1.5 | +2.0 |
|---|---:|---:|---:|---:|---:|---:|---:|
| 0 / 0.3 | 0.72 | 0.006 | 0.99 | 0.21 | **0.81** | 0.99 | 1.00 |
| 0 / 0.4 | 0.72 | 0.020 | 0.96 | 0.24 | **0.73** | 0.97 | 1.00 |
| 0 / 0.5 (the floor) | 0.72 | 0.037 | 0.93 | 0.25 | **0.66** | 0.92 | 0.99 |
| 0 / 0.7 | 0.81 | 0.071 | 0.86 | 0.24 | 0.52 | 0.78 | 0.93 |
| 0 / 1.0 | 1.14 | 0.095 | 0.81 | 0.22 | 0.40 | 0.60 | 0.77 |
| 0.5 / 0.4 | 0.72 | 0.046 | 0.91 | 0.25 | 0.63 | 0.90 | 0.98 |
| 0.5 / 0.5 | 0.72 | 0.058 | 0.88 | 0.25 | 0.58 | 0.84 | 0.96 |
| 1.0 / 0.4 | 0.94 | 0.084 | 0.83 | 0.24 | 0.47 | 0.71 | 0.87 |

`COSTS` is the mirror image. **Read plainly:** while the forks spread no more than the floor and the lift does not
depend much on the parent, the screen meets the 1 pp target (half-width 0.72 pp), resolves +1.5 pp (0.92–0.99; 0.84
at 0.5 / 0.5) and sees +1 pp two times in three to four in five; its false `STACKS` stays under 5 % (5.8 % at
0.5 / 0.5). If forks spread at 0.7–1.0 pp, or
the lift varies by parent at SD 1 pp, the false-positive rate rises to 7–10 % and +1 pp is a coin flip or worse;
`SAMPLE-WIDER` then fires in 58–83 % of null experiments, so the label tells the reader which regime the read was in.

**The cell size** (`power.log`'s 4,000- and 8,000-pair rows): at σ_F 0.4, P(`STACKS`) at +1 pp is 0.57 / 0.66 / 0.73
for 4,000 / 8,000 / 16,000 pairs. 16,000 costs ≈ 0.5 GPU-h of play (§12), under 2 % of the screen: registered.
**UNVERIFIED:** that a cell's noise falls as 1/√pairs out to 16,000 pairs (no banked cell holds more than 4,000);
any excess shows in s2 and widens the interval.

### 6.4 Labels (beside the class; they never change it)

- **`SAMPLE-WIDER`**: s2 > V_FLOOR. The interval ran on a 2-df sample variance with a normal multiplier; a
  `STACKS` or `COSTS` with it is quoted with the reported 2-df t interval beside it.
- **`SIGN-SPLIT`**: one parent's d_p has a game-noise 90 % interval wholly above 0 and another's wholly below. The
  lift depends on the parent; quoted as such whatever the class.
- **`LR-SPLIT`**: within a pair, the two forks' `lr_median` differ by more than 10 % of the unchanged fork's (the
  arms then also learned at different rates; X70's `LR-MOVED` lesson). Reported with both numbers.
- **`ENT-LOW`**: a swap fork ends below 0.5 × its parent's end entropy (CE-3d's label, on this lineage's own scale).

## 7. The entropy floor

**X72's floor, unchanged: 0.24188438802957535 nats** (0.5 × the lowest banked CE-3d swap end entropy,
0.4837687760591507; X70's `ENT-COLLAPSED` bar; `x73_rule.py self-check` re-derives it from CE-3d's
`record/diag9_ce3d.json`). A judgment, not a measured cliff. **The statistic** (X72 §7 and Amendment 1 item 3): the
mean of a swap fork's last 20 points of −`train/entropy_loss` at or before a mark, the fork's own points only (cut at
its fork step), the later-written of two rows at one step kept; fewer than 20 points is NOT-READY, a HOLD at that
mark. **The marks:** parent step + 5M, + 10M, + 15M and the fork's end. **It FIRES** iff the statistic is below the
floor by more than 1e-9 nats (`x73_rule.py floor`). **On firing:** the chain stops the run it started (SIGTERM to
its own launcher's PID, TRAINING_RUN_SOP §4), launches nothing further, and the screen STOPS with **`ENT-FLOOR`**:
no cross is played. The interrupted run dir is kept as it is. Unchanged forks are read and reported, never judged.

## 8. Whether a Kakuna read follows: NO, under this registration, on any class

**The read the rule could run** is `b1_kakuna` (the only built Kakuna rule) on the six finals, F, H and P, 1,200
games a final a panel, at pin `15136b61`: 21,600 games, ≈ 150 lane-h at BOUNDARY-1's registered 144 games a lane-h,
≈ 21 h of wall at the 11-18 read's realised rate. Its deciding contrast would be swap − unchanged on U.

**Its power** ([`kakuna_power.log`](kakuna_power.log): [`kakuna_power.py`](kakuna_power.py), through the rule's own
`contrast` / `classify`, BOUNDARY-1's assumed team model, fork luck 0.5 pp, 1,000 simulated reads a cell):

| the parents' spread on Kakuna (SD) | median half-width | P(`POSITIVE`) at +1 | +2 | +3 | +4 |
|---|---:|---:|---:|---:|---:|
| 0 | 2.23 pp | 0.09 | 0.41 | 0.79 | 0.96 |
| 1.0 pp | 2.31 | 0.06 | 0.29 | 0.69 | 0.88 |
| 1.76 pp (BOUNDARY-1's from-scratch seed floor) | 3.00 | 0.04 | 0.18 | 0.46 | 0.69 |
| 2.5 pp | 3.90 | 0.02 | 0.12 | 0.31 | 0.49 |

`b1_kakuna` pools the WITHIN-ARM run variance, so the parents' spread enters its interval although it cancels in
the estimate (each parent once an arm): the rule is not paired by parent. Even with that removed (the first row) it
sees +2 pp less than half the time. **The GUESS for this lever on Kakuna is +0.9 pp (80 % range −1.5 to +3), the
proposal's**, where the read fires under one time in ten. 150 lane-h for a class that is SPANS-ZERO nine times in
ten at the GUESS buys nothing a decision uses, so it is not registered.

**What a lineage-level Kakuna confirmation would need** (a NEW registration, which a `STACKS` licenses, §10): a
paired-by-parent contrast in `b1_kakuna` (a code unit, not built), and more finals or games than these six. Its
first input is free: BOUNDARY-1 Amendment 6 item 4 plays the three candidates against Kakuna on U, which measures the
parents' spread there.

## 9. VOID guards, STOPs, HOLDs

**VOID** (any one ⇒ that fork is VOID; CE-3d §8's list):

- not finished: rc 0, `Last step` ≥ the target, `final_model.zip`, the newest checkpoint within 98,304 steps of it;
- K9(b) not PASS over the fork's own rows (ceilings 1e-3 max, 1e-4 p99; the forks run `--behaviour-check warn`, so
  violation files alone are not a VOID). **UNVERIFIED:** which reader judges a B1-lineage fork's own rows (the X35
  kit's `k9b` or BOUNDARY-1's `main.b1.look check-run`); the chain names it and records its output;
- the launcher log names another pin than `15136b61`, or `pin_history` holds more than one entry;
- the wrong parent: the dry run's role line, `metadata.json`'s lineage (fork parent = the marker's run, the parent's
  sha256 and step) and `python -m main.sidecar_audit`;
- the post-spawn pool-seed check fails;
- the lever wrong on either arm: swap: §4.3's banner, `ent_coef` 0.0 in `metadata.json` and its `cli_args`,
  `magnet_kl_coef` 0.05 with `magnet_refresh_steps` 2,000,000 in `model_config.json`, `final_model.magnet.pt` beside
  the final, `magnet/refreshes` (`python -m main.ops.tb_read <run> --tag magnet/refreshes`) at least nine;
  unchanged: `ent_coef` 0.0125, `magnet_kl_coef` 0.0 or absent, no magnet sidecar, no `[MAGNET]` line;
- `python -m main.dose` reading other than 10 epochs and an effective batch of 65,536;
- the two forks of a pair at different target steps.

**A VOID is a HOLD.** The design is paired by parent, so a cell is played only with both forks valid. A relaunch of
a VOID fork (same seed, same name, after the dead dir is moved aside, TRAINING_RUN_SOP §4) or dropping a parent is a
dated amendment written before any cell is played; the chain does neither by itself.

**STOP (the screen ends, no cross):** a lever-own FATAL on the first swap launch (the magnet's T2 slot, the compile
gate, the fit check, the sidecar; class **`LEVER-FATAL`**, a FINDING about the pin, never "the swap is worse"); the
entropy floor (`ENT-FLOOR`, §7). **A launch failure from a cause outside the pin's code** (the lease, disk, a box
fault) is not a fork: the dead dir is moved aside, the same seed relaunches with the orchestrator's word.

**Also a HOLD:** disk short of the guard (§11); the cross `INCONCLUSIVE`; a missing or mismatched marker (§2); a
canary FATAL ("no family bar"). **A PAGE that keeps training:** throughput below 1,000 steps/s in a launch's first
hour (the parents' legs averaged ≈ 1,330–1,370 steps/s with start-up: 50M in 36,425–37,570 s, `legs.tsv`).

## 10. What each outcome licenses, and who decides

| class | licenses | does not license |
|---|---|---|
| **`STACKS`** | the sentence "on three independent from-scratch lineages at `ent_coef` 0.0125, the swap beats the unchanged recipe after +20M, in-house, by D [lo, hi]", the first lever replicated at the lineage level; REGISTERING (a) a lineage-level Kakuna read (§8's form) and (b) a proposal to the owner that BOUNDARY-1's base or a fresh-run arm take the swap, with X72's Kakuna class beside it | any recipe, baseline or default change by itself; "Kakuna-confirmed at the lineage level"; anything about plateau height or about dose |
| **`NOT-SEPARATED`** | "the swap adds less than `<hi>` pp at +20M on these lineages", with §6.3's power line; the swap stays a P\*-only result and no further swap fork of these parents is queued on it | "the swap does nothing"; a claim about P\* |
| **`COSTS`** | "on lineages already at `ent_coef` 0.0125 the swap is worse than the unchanged recipe at +20M": strong evidence that the P\* gain was the move off 0.05, which 0.0125 already made; it closes the swap as a candidate for the BOUNDARY-1 base | reading it back onto P\*'s banked results |
| `INCONCLUSIVE`, `ENT-FLOOR`, `LEVER-FATAL` | nothing about strength; `ENT-FLOOR`: the collapse becomes a question for its own registration; `LEVER-FATAL`: a fix is a new pin and a dated amendment or a new registration, the orchestrator's choice | — |

Labels qualify every quote (§6.4). **Adoption is not this registration's to grant:** a named baseline changes only by
`python -m main.baselines set … --reason`, the production recipe only in code; both are the orchestrator's proposal
and **the owner's decision**. No X73 outcome moves a recipe, a baseline or a default.

**With X72.** X72 asks whether the swap's networks on P\* keep gaining and beat production on Kakuna; X73 asks
whether the lever transfers to a second, independent lineage family at the base recipe. The combination that would
carry a recipe proposal is X72 `POSITIVE` with X73 `STACKS`; either alone is a sentence, not a proposal.

## 11. Disk

Free on `/` at the registration: **61.2 GiB** (the dry runs; `df` 63 GiB). Before X73's GO, Segment B's remaining legs
(≈ 2 GiB each) and X72 (≈ 7.2 GiB a round, X72 §13, plus its probe) come first.

- **The launcher's guard:** 27.39 GiB free REQUIRED for each fork (both arms, the dry runs). It is a floor on FREE
  disk; it includes 13.95 GiB of headroom for the shared compile cache.
- **What a fork leaves behind (GUESS from the guard's own per-run items):** 20 periodic checkpoints 0.69 GiB, final
  and friends 0.10, eval traces 0.72, the re-seeded pool 0.69, the run's compile cache 2.39, logs 0.12 ≈ **4.7 GiB**;
  a swap fork adds a magnet sidecar beside each checkpoint (≤ 54.7 MiB each, X72 §13) ≈ 1.1 GiB. ≈ 5.5 GiB a fork on
  average, ≈ 33 GiB for six.
- **To launch all six, X73 needs ≈ 27.4 + 5 × 5.5 ≈ 55 GiB free at its start** (G4). After Segment B and X72 that is
  unlikely: **a disk HOLD before the third or fourth fork is the expected case.** The chain HOLDs and never thins,
  moves or deletes; freeing disk is a deletion of run data, the owner's act. X73's periodic checkpoints are needed
  by no registered read (the cross plays finals), and thinning the earlier forks' after each launch is the cheapest
  thing the owner could approve; the orchestrator asks in advance, or not at all.

## 12. Cost

| item | GPU-h | provenance |
|---|---|---|
| an unchanged fork, +20M | ≈ 4.16 | DERIVED: Segment B's eight legs averaged 36,881 s a 50M leg (`legs.tsv`), 0.2049 GPU-h per M including start-up; a 6-min start-up (GUESS) counted once |
| a swap fork, +20M | ≈ 4.36 | the same × 1.049 on the training part (the magnet's measured overhead, CE-3d, STATUS) |
| six forks | **≈ 25.6** | 3 × 4.16 + 3 × 4.36 |
| the deciding cross, 96,000 games | ≈ 0.5 | GUESS: X70's 96,000 games in 32 min on the card, scaled; plus one cold compile |
| the reported crosses, 24,000 games | ≈ 0.15 | the same rate |
| **total** | **≈ 26.3** | ≈ 1.1 days of card |

CPU: no Kakuna read (§8), no lanes; the floor's and the diagnostics' readers take minutes (GUESS). The proposal's
estimate was 25.8 + 0.4 (its §3, C2); this one is the same within the start-up GUESS.

## 13. What the window chain must check (for the Training session)

1. **Before anything:** G1–G7 (§4.4). Preconditions first; any failure HOLDs and launches nothing.
2. **Before EACH launch:** the parent file hashes to its marker; the dry run from a nice-0 shell with the card
   visible exits 0 and prints the role `FORK of …/rb_b1c_s51NN`, pin `15136b61`, the arm's `ent_coef` and magnet,
   and the pair's `--steps`; free disk ≥ its REQUIRED figure, else HOLD (§11). The order is §3's.
3. **Within 30 min of each launch:** swap: §4.3's banner, else stop that run and HOLD; unchanged: no `[MAGNET]` line
   and `ent_coef` 0.0125. A lever-own FATAL on the FIRST swap launch: STOP the screen, `LEVER-FATAL` (§9).
4. **During each swap launch:** the floor at the +5M, +10M, +15M marks and at the end (§7); firing ⇒ SIGTERM the
   chain's own launcher PID, launch nothing, STOP with `ENT-FLOOR`. Throughput below 1,000 steps/s in the first hour
   ⇒ PAGE, keep training.
5. **After each launch:** §9's VOID list, recorded per fork. Any VOID ⇒ HOLD. Record each fork's final sha256.
6. **After the sixth fork:** the deciding cross once on the card at the play pin (§5); `x73_rule.py decide d.json`;
   then the reported crosses (§5.3). The verdict is written by the read, not by the chain.
7. **Never:** a write under a parent's run dir or under `~/.claude/jobs/x35/segB/`; a deletion, thinning or move to
   pass the disk guard; a relaunch of a VOID fork; a second look at the cross; a launch on a HOLD. A HOLD in this
   chain stops every chain behind it.

## 14. Tool paths: what exists, what is NOT built (each an UNVERIFIED path until built and checked)

| piece | state |
|---|---|
| the launch commands, the pin, the lever on a fork of a parent | checkargs and dry runs recorded (§4.2) |
| the rule, the floor's arithmetic, the power | `x73_rule.py`, self-check OK; it reads no game and no run. `kakuna_power.py` (§8) |
| **the paired cross's plan, driver and reader** | **NOT built.** Templates: `main.x72.cross` (archive-copy guards, plan, driver, `h.json`) and X70's `cross/`. X73 needs the parent-paired cell list, 16,000 pairs, run-dir finals at `15136b61` and §9's record guards |
| **the floor's reader** | **NOT built.** `main.x72.floor` fixes X72's marks (round start = the previous target); X73's marks are parent step + 5M / 10M / 15M / end |
| **the VOID-guard reader** | **NOT built.** Template: X70's `record/void_guards.sh` |
| **the window chain** | **NOT built**; §13 is its checklist. Template: X72's chain, Segment B's |
| a paired-by-parent contrast in `b1_kakuna` | NOT built, NOT registered (§8) |

Each is a build unit with its own review; none may change a number, a class or a rule of this file.

## 15. What this file does NOT do

It authorises no launch. It registers no Kakuna read, no dose beyond +20M, no second β or refresh cadence, no
entropy bonus beside the magnet, no fresh-run arm, no fourth parent and no selection among candidates. It moves no
recipe, baseline or default. It builds no driver, chain, reader or kit arm (§14). It does not thin, delete or move run
data, and it writes nothing under `models/` or `~/.claude/jobs/x35/`.

## 16. Amendment 1 (2026-12-01): two rulings on how §5.1 is read

**Status: REGISTERED 2026-12-01 as a dated amendment, blind: before any X73 training step, any X73 game and any
read. No X73 fork, game or read exists, and there is no GO marker.** It records two rulings of the orchestrator on
readings the build of the paired cross raised ([`BUILD.md`](BUILD.md), its section of 2026-12-01, later). **It
changes no number, bar, class, seed, arm, statistic or budget of this file**, §1–§15 are unedited, and
[`x73_rule.py`](x73_rule.py) is unchanged.

### 16.1 A cell whose rows carry a voided pair or an aborted game is `INCONCLUSIVE`

- **The question.** §5.1 makes the cross `INCONCLUSIVE` iff a cell is missing, not `OK`, or holds other than
  exactly 16,000 completed pairs. The build (`python -m main.x73.cross`) also refuses a cell whose rows carry a
  voided pair or an aborted game, whatever its completed count. §5.1 names no such row.
- **Ruling: adopt it.** Such a cell makes the cross `INCONCLUSIVE`; it is never read on its completed pairs.
- **Why it moves nothing.** The registered play tool cannot write such a row. `main.h2h play-many` at the play pin
  `15136b61` writes `voided: 0` and `aborted: 0` as constants and never records a partial batch. That behaviour
  was executed at `333a73dd`, where a batch with a game missing exits 1, records no row and is replayed whole at
  the same seed
  ([`gf_void_check_2026-12-01.txt`](../x35_a3_main_exploiters_2026-11-16/a3prime/gf_void_check_2026-12-01.txt));
  `src/main/h2h` differs between `333a73dd` and `15136b61` in one test file only. So with batches of 500 a cell
  holds a multiple of 500 completed pairs, and the two readings give the same class in every state the registered
  tool can reach. The ruling makes only the unreachable case conservative.

### 16.2 The one look is not spent on a planned batch with no row

- **The question.** `play-many` at the play pin can exit 0 with a planned batch unrecorded (it drops a batch whose
  ledger claim was voided while it played; read at `15136b61`, not executed). A driver that read at once would
  spend §5.1's one look on a cross a re-run could have completed.
- **Ruling: the driver HOLDs.** While a planned batch has no row, `cross drive` exits 5, writes only
  `incomplete_hold.json` and reads nothing; a re-run in the same work dir resumes, plays the missing batches and
  then reads. This is §5.1's "after the driver's resume" made explicit, not a second look: nothing is read before
  the cross is complete, and no recorded batch is replayed or topped up.
- **A read with a missing cell** is written only by `--accept-incomplete`, and only after an earlier hold in that
  work dir. It is `INCONCLUSIVE`, as §5.1 says, and it spends the look.

### 16.3 What this section does NOT do

It launches nothing and holds no GO. It adds no look, no cell, no game and no statistic, and it edits nothing in
§1–§15. **The GO marker `GO_X73` (§4.4) names this amendment's commit on main or a descendant of it:** the window
chain refuses a GO whose commit predates a change to this file.

## 17. The READ (2026-12-04)

Written after the window chain's end line (`X73 WINDOW COMPLETE`, 04:53:38 PST on 2026-12-04), after both crosses
were played once. Nothing in §1 to §16 is changed by it. The ledger's entries of 2026-12-03 (INCIDENT) and
2026-12-04 (two READs, a FINDING and the VERDICT) carry the detail; [`record/`](record/) holds byte copies of the
chain's `decide.json`, the reported cross's `report.json` (as `cross_reported_report.json`) and the six finals'
`finals.sha256`. The originals and the cells stay under `~/.claude/jobs/x35/x73/`.

**The forks.** All six COMPLETE at the pin `15136b61` (launcher rc 0, every §9 guard PASS, K9(b) PASS by the X35
kit's reader, thin: none), from the three parents at 300M, all `NOT-PLATEAUED`. The entropy floor (§7) did not
fire at any mark: the swap forks ended at 0.399 / 0.413 / 0.423 nats. For forks 7351 and 7352 the +5M, +10M and +15M
marks were read after the fork's end, because the chain had HELD on its own readers and the resumed chain adopted
the finished launch (the INCIDENT entry); the statistic and the marks are §7's.

**The deciding cross (§5.1), one look, 96,000 games on the card.**

| | |
|---|---|
| d_p, 90 % game-noise interval | `rb_b1c_s5101` +1.31 pp [+0.85, +1.77]; `s5102` +0.06 [−0.40, +0.52]; `s5110` −1.75 [−2.21, −1.29] |
| D, 90 % interval | **−0.126 pp [−1.587, +1.336]** (s2 2.368 pp² > V_FLOOR 0.578, so SE from s2) |
| class | **`NOT-SEPARATED`**; `near_boundary` empty |
| labels (§6.4) | `SAMPLE-WIDER`; `SIGN-SPLIT`; `LR-SPLIT` on `s5101` (swap 8.372e-05 against unchanged 0.0001005, `main.dose`); not `ENT-LOW` |
| reported | 2-df t [−2.72, +2.47]; fixed files [−0.39, +0.14] |

**The reported cross (§5.3), 24,000 games.** Fork minus parent: swap +5.11 / +3.19 / +1.21 pp, unchanged +3.60 /
+3.56 / +3.87 (± 1.30, 90 %); D2 −0.51 pp, game-noise 90 % [−1.57, +0.55]; no class.

**What §10 licenses.** "The swap adds less than +1.34 pp at +20M on these lineages", with §6.3's power line (P of
seeing a true +1 pp 0.66–0.81 at the floor's spread; this read is `SAMPLE-WIDER`, the 0.40–0.52 regime) and the
labels beside it. The swap stays a P\*-only result; no further swap fork of these parents is queued on it; with
X72 `POSITIVE` and X73 not `STACKS`, no recipe proposal follows (§10 "With X72"). Not "the swap does nothing".

**FINDING for the next registration.** The three d spread with an SD of 1.54 pp against the floor's 0.76 (§6.2's
UNVERIFIED, now answered: forks of these candidates spread more than P\*'s). One fork pair per parent cannot
separate fork luck from the lever's dependence on the parent; a paired-fork screen on these lineages needs at least
two fork pairs per parent or a floor measured on the lineage.
