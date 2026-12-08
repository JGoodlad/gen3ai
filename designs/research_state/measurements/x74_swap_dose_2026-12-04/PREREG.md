# X74 — the swap lineages carried four more rounds, and the dose read against Kakuna: PRE-REGISTRATION (2026-12-04)

**AMENDED 2026-12-05 (Amendment 1, §18: every remaining X74 launch trains with an fp32 trunk; lineage 7371's round 1
continues from its own 388,000,208 checkpoint).**
**AMENDED 2026-12-07 (Amendment 2, §18: §8.2's planned amendment: the read round is K = 4; the three `end` Kakuna
slots hold round 4's archive copies, sha256 pinned).**

**Status: REGISTERED 2026-12-04, blind: before any X74 training step, any X74 game and any read. NOTHING HAS
TRAINED and no launch is authorised by this file.** The launch is the orchestrator's GO (§4.4), through a window
chain the Training session builds (§16). Nothing below changes after the first fork launches except by a dated
amendment that says why, written before the game it governs. One amendment is planned and bounded: §8.2's.

**What licenses it.** X72's arm label: "`NOT-AT-PLATEAU-AT-CAP` ⇒ a further continuation may be REGISTERED (a new
registration; this one ends at four rounds)" ([X72's PREREG](../x72_swap_plateau_2026-11-25/PREREG.md) §12; ledger
2026-12-03, *X72 ENDS*). The orchestrator's brief of 2026-12-04 asks for the card's next item after A3′ and names
this continuation as a candidate; §1 says why it is the one registered. X74 is the next free X number
(`git grep -Iw X74 -- designs src scripts` was empty at the registration).

**The question.** Does more training on the swap recipe keep making these three networks stronger, and does that
dose buy anything against Kakuna on teams they never trained on? X72 answered the first half four times with
`GAIN` and could not answer the second: `dose_U` +0.80 pp [−1.14, +2.73], `SPANS-ZERO`, from a contrast registered
as underpowered.

**The tier is FULL** (`../../README.md` § Registration tiers): its Kakuna label decides whether dose on this line
is registered again and which network stays nominated to the owner, and its arm commits up to ≈ 57 GPU-h.

**Abbreviations, and what every code means.**

| code | meaning |
|---|---|
| X74 | this registration: four more rounds of the swap lineages, and the Kakuna read of their dose |
| P\* | `rb_x26_s2601` at step 280,000,170, the production-recipe plateau checkpoint (the named baseline `pstar_plateau`) |
| the swap | `--ent-coef 0 --magnet-kl-coef 0.05`: the entropy bonus switched off and replaced by a pull (a Kullback–Leibler term, weight 0.05) toward "the magnet", a frozen copy of the policy refreshed every 2,000,000 steps (CE-3d's recipe) |
| `ent_coef` | the weight of the entropy bonus in the PPO (proximal policy optimisation) loss |
| CE-3d | the screen that first ran the swap: three P\* + 20M swap forks, `rb_x35_ce3dswap_s7321`–`s7323`, the "banked swap finals" at 300M |
| β | the weight of the pull toward the magnet (0.05) |
| C0 | `rb_x35_c0_s3501`–`s3508`, P\* + 20M at the unchanged production recipe: the control of every P\* fork read |
| X72 | the registration that carried the three swap finals four rounds of +20M, to 380M: runs `rb_x72_swapplat_s7341`–`s7343` |
| X67 / X70 | two earlier screens on P\* forks: a quarter of the entropy bonus (`ent_coef` 0.0125) / no entropy bonus and no magnet |
| X71 | the exploitability probe: how much a fresh "best responder" (a 5M fork trained only against one fixed final) learns to beat that final |
| X73 | the swap tried on three lineages trained from scratch: `NOT-SEPARATED` (its interval holds zero) |
| X26c | P\*'s own run trained on to 480M at the production recipe, which read flat |
| BOUNDARY-1 | the from-scratch campaign; its "cell C" is three control runs, its "fresh-cell frame" a comparison of a new three-run cell against them |
| A3′ | the league experiment on the card before this one (X35-A3's Amendment 1); "G-F" is its in-house cross |
| the 11-16 read | the Kakuna read of the banked swap finals and C0 on F and H, played 2026-11-16 to 11-18 |
| goals 1, 2, 3; goal (b) | the owner's goals in `designs/STATUS.md` §1: the strongest baseline; beating Kakuna, (b) on unfamiliar teams; knowing where we stand |
| a lineage | one banked swap final and everything trained on from it: `s7321` → `s7341` (X72) → `s7371` (X74), and likewise `…2`, `…3` |
| a round | three launches of +20M, one lineage at a time; X74's rounds are 1 to 4 |
| dose index x | how many +20M rounds a final is past the banked swap finals: 0 = 300M, 4 = X72's round 4 (380M), 4 + k = X74's round k |
| `d0` … `d4`, `end` | the six arms of the Kakuna read: the three finals at dose index 0, 1, 2, 3, 4, and the three finals X74's stop rule names |
| read round K | the X74 round whose finals the stop rule names for the Kakuna read (0 = none: X72's finals stay) |
| `trend_K<K>` | the deciding Kakuna contrast: the straight-line slope of the six arm means on the dose index |
| psi | the value of a contrast as the rule computes it: the sum of each arm's mean win rate times its coefficient |
| `POSITIVE` / `SPANS-ZERO` / `NEGATIVE` | the Kakuna rule's class of a contrast: its 90 % interval lies above zero / holds zero / lies below zero |
| `h`, D | a cell of an in-house cross (the row file's score against the column file, in pp) and the cross's statistic, the mean of the cells minus 50; in §10, D is the probe's statistic |
| `LR-MOVED` | a reported label: the learning-rate controller moved a run's rate outside X70's bounds |
| `GAIN` / `FLAT` / `LOSS` | the class of a round's in-house cross: the new finals beat / are level with / lose to the round before |
| `PLATEAU-AT-REACH`, `DOSE-HARM`, `NOT-AT-PLATEAU-AT-CAP`, `ENT-FLOOR` | the arm label when the chain stops: on a `FLAT`, on a `LOSS`, on a `GAIN` at the fourth round, on the entropy floor |
| `DOSE-PAYS` / `DOSE-BELOW-BAR` / `DOSE-UNRESOLVED` / `DOSE-HURTS` | the Kakuna label (§8.3): the trend is above zero / not above zero and below +1 pp per 80M / not above zero and not excluded up to that bar / below zero |
| `SUPERSEDE` / `KEEP` | whether X74's read finals replace X72's round-4 finals as the candidate nominated to the owner |
| `MORE-EXPLOITABLE`, `NOT-MORE-BY-BAR`, … | the classes of the exploitability probe (X71's): does a fresh best responder learn more against this final than against C0's |
| Kakuna | Metamon's strongest published policy (`metamon:Kakuna`), our external opponent |
| F / H / P / U | the three 72-team panels of unfamiliar teams `forum72`, `heldout72_hpfix`, `p72`; U = the three at equal weight |
| K9(b) | the behaviour-policy consistency check every fork is read against |
| engine E6 | the identity of the game engine and environment build a Kakuna read was played on; two reads compare only on one engine |
| the canary | the trainer's compiled-numerics self-test at startup; its "family bar" is the pass threshold measured for a family of pins |
| a lever-own FATAL | a refusal raised by the lever's own code (here the magnet) at startup |
| rule 5b, rule 8 | the root `CLAUDE.md`'s standing rules: agent CPU work at low priority under a memory cap; a check never decides within a rounding error of its boundary |
| pp | percentage points of win rate |
| pp per 80M | the unit of the dose rate: pp of Kakuna win rate per 80,000,000 steps (four rounds), the unit X72's `dose_U` is in |
| pin | the commit a run's code is frozen at |
| GPU-h / lane-h | hours of the one card / of one CPU read lane |
| SD / SE / df | standard deviation / standard error / degrees of freedom |
| VOID / HOLD | a launch whose record fails a guard / the chain stopping with nothing launched until the orchestrator rules |

**In one paragraph.** One arm, no newly trained control. The three X72 round-4 finals continue in ROUNDS of +20M
each, at the pin and recipe they trained at, at most FOUR rounds (380M → 460M). Round 1 FORKS each into a new run,
so the nominated X72 run dirs are never written. After every round the three new finals play the three finals of
the round before (X72's cross and rule, unchanged: 3 × 3 cells × 4,000 mirrored pairs, on the card): the arm
CONTINUES only on a `GAIN`, and stops on `FLAT`, on `LOSS`, at the cap, or on the entropy floor (0.2419 nats).
**Then the dose is read against Kakuna: eighteen finals, three at each of six dose points (300M, 320M, 340M, 360M,
380M, and the finals the stop rule names), on F, H and P at fresh deals, 64,800 games, rule `b1_kakuna`. The
deciding contrast is the straight-line trend of the Kakuna win rate on dose, `trend_K<K>`: `POSITIVE` reads
`DOSE-PAYS`; otherwise the label says whether a rate of +1 pp per 80M is excluded (`DOSE-BELOW-BAR`) or not
(`DOSE-UNRESOLVED`).** An X71-style exploitability probe of one read final is a veto on the nomination. Price:
≈ 12.9 GPU-h a round (≈ 13.8 the first), **≈ 57 GPU-h at the cap**; 64,800 Kakuna games, ≈ 64 h of wall on three
lanes, about 40,000 of them playable while the card trains (§14). The honest size of it: three lineages of ONE parent; the read sees a dose
rate of +1.5 pp per 80M nine times in ten, +1 pp about two times in three, and X72's own point estimate (+0.8) a
little under half the time (§8.4); and a `POSITIVE` trend does not show that X74's own rounds, as distinct from
X72's, are what paid (§8.6).

---

## 1. Why now, and what this can and cannot say

**What is banked** (the ledger wins any disagreement with this summary).

| read | result | record |
|---|---|---|
| X72's four round crosses, each round's finals against the round before, in-house | +2.00, +1.78, +1.82, +1.52 pp, each 90 % ± 0.31: four `GAIN`s, `NOT-AT-PLATEAU-AT-CAP` | ledger 2026-12-01, 12-02 |
| X72's round-4 finals against the banked swap finals they grew from, in-house (reported) | +5.71 pp [+5.08, +6.34] | ledger 2026-12-03 |
| the same finals against C0's eight, in-house (reported) | +7.79 pp [+7.00, +8.59], beside CE-3d's +3.97 [+3.31, +4.63] for the banked swap finals (another venue) | ledger 2026-12-03 |
| **X72's finals minus C0, against Kakuna on U** (`plat_U`, deciding) | **+3.33 pp [+1.95, +4.72]**, `POSITIVE`; arm means on U: C0 0.490, banked swap 0.515, X72 0.523 | ledger 2026-12-03 |
| the banked swap finals minus C0, the same read (`s0_U`) | +2.54 pp [+1.15, +3.92] | the same |
| **X72's finals minus the banked swap finals, the same read (`dose_U`)** | **+0.80 pp [−1.14, +2.73], `SPANS-ZERO`**; by panel F −0.50, H +2.25, P +0.64 | the same |
| X72's exploitability probe | D −1.79 pp [−5.52, +1.94], `NOT-MORE-BY-BAR`: "not a clean bill" | ledger 2026-12-03 |
| the lineages' policy entropy at X72's four round ends | ≈ 0.43, 0.41, 0.39, 0.38 nats (the floor is 0.2419); every lineage-round `LR-MOVED` | the X72 chain's floor reads |
| X73: the swap on three from-scratch lineages at +20M | `NOT-SEPARATED`, −0.13 pp [−1.59, +1.34]: the swap stays a P\*-only result | ledger 2026-12-04 |

**The dose question, head on.** In-house the continuation is the only thing in this project that keeps gaining at
a plateau: P\*'s own line reads flat on the same kind of meter (X26c, 380M → 480M: −0.01 pp [−1.54, +1.52]), and
these lineages gained ≈ 1.5 to 2 pp every 20M for 80M against their own earlier files, and the end cross against
C0's eight reads +7.79 pp. Against Kakuna the same 80M reads +0.80 pp with an interval ±1.94 wide. Three things follow, and X74 is built on them.

1. **`dose_U` did not say "no", and it did not say "yes".** It was registered as resolving +4 pp and little below
   (X72 §8.4: P(`POSITIVE`) 0.09 at a true +1 pp, 0.39 at +2). Its interval holds zero. It also holds +2.4 pp,
   which is what the 80M would give if the in-house gain carried to Kakuna at the rate the swap's first 20M did
   (+2.54 on Kakuna for +3.97 in-house), taking the in-house gain through C0 (+7.79 − 3.97 = +3.82; two venues, no
   interval). It excludes the +3.7 pp the same rate predicts from the direct cross (+5.71). The point estimate is
   about a fifth of that rate. So: the 80M is not shown to transfer at all, it is not shown to have stopped
   transferring, and the in-house meter overstates it by an unknown factor.
2. **More games of the same two arms cannot settle it.** The interval `b1_kakuna` gives a contrast of three finals
   against three stays ≈ 2 pp wide whatever the game count: its variance is a team term taken run by run, and its
   t quantile has 4 df. Doubling the deals narrows it from 2.2 to 1.96 pp in simulation (`kakuna_power.log`,
   part 7). What narrows it is more finals and a longer dose. Per 80M of dose, the trend over six dose points has
   a simulated half-width of 0.83–0.87 pp (§8.4), against 2.2 for X72's `dose_U` (its dose was 80M) and 1.1 for
   the two-arm contrast across this read's whole 160M.
3. **So the dose is worth card hours only as an experiment that can read it**, and only while nothing better is
   ready. X74's end read is therefore not X72's `plat_U` again (it would read `POSITIVE` on the banked +3.33 alone
   and decide nothing): it is the dose trend, with a registered label that CLOSES the dose line when the trend is
   not positive and a rate of +1 pp per 80M is excluded.

**The alternatives weighed, and why they are not registered here.**

| candidate | verdict |
|---|---|
| a fresh-run swap arm (from scratch against BOUNDARY-1's cell C) | not now: the fresh-cell frame has a half-width of at least 3.06 pp and read no class three times (EXPERIMENT_BACKLOG §2.0's screening rule keeps fresh cells for levers that cannot be forked and carry a GUESS ≥ 4 pp); X73 read the swap `NOT-SEPARATED` on from-scratch lineages; ≥ 44 GPU-h for a read that cannot see the GUESS |
| the matched-realised-entropy arm on P\* forks (X70's licence) | not now: it resolves at most the +0.73 pp between the anchor and no regulariser, a question of mechanism; it adds no strength toward goals 1 and 2, and needs a pilot to tune the bonus first |
| a matched-dose production control (C0 forks carried 80M) | not now: 51 GPU-h for the sentence "the recipe beats production at equal dose", which no pending decision needs; P\*'s line is banked flat |
| training BOUNDARY-1's candidates past 300M | needs its own amendment; a from-scratch line that read `SPANS-ZERO` against P\* on a weak read |
| a league follow-up | waits for A3′'s read |
| leaving the card idle | the alternative this is actually compared with: nothing else is registered behind A3′ |

**What X74 can say.** (1) Whether THESE three networks kept getting stronger against their own earlier selves,
round by round, at a reach of ±0.31 pp, up to 460M (§6). (2) Whether, on these three lineages, the Kakuna win rate
on unfamiliar teams rises with swap dose from 300M to the read round, at a reach of about ±0.85 pp per 80M when
all four rounds run (§8). (3) Whether one read final is more exploitable by a fresh responder than C0's final, at
X71's reach (§10).

**What it cannot say.**

1. **Nothing at the lineage level.** All three lineages descend from one parent, P\*. X73 is the only lineage-level
   read of the swap, and it is `NOT-SEPARATED`.
2. **Not "the swap recipe beats production at matched dose".** No production-recipe network is trained here.
3. **Not that X74's own rounds are what paid.** The trend pools X72's 80M and X74's (§8.6 limit 1).
4. **Not a plateau in `main.plateau`'s sense** (X72 §1 item 4: the stop rule has its own label and reach).
5. **Not goal (b)'s level.** The read finals' own rate on U against Kakuna is reported with no class (§9).
6. **Not exploitability in general**: one final, one responder recipe, 5M (§10).

**GUESS (mine, binding nothing; 80 % ranges).** In-house round gains fade from X72's: +1.3, +1.1, +0.9, +0.7 pp
(each between 0 and +2); the chain reaches the cap with probability ≈ 0.6. The Kakuna dose rate is +0.6 pp per 80M
(−0.5 to +1.5). P(`DOSE-PAYS`) ≈ 0.4, P(`DOSE-BELOW-BAR`) ≈ 0.2, P(`DOSE-UNRESOLVED`) ≈ 0.4. The entropy floor
does not fire (the lineages settle near 0.36 nats).

## 2. The arm, and the control that is NOT trained

**The arm.** Three lineages, each an X72 round-4 final continued at the swap's own recipe:

| lineage | starts from (X74's round 0) | step | sha256 of that final | run |
|---|---|---|---|---|
| 1 | `rb_x72_swapplat_s7341/final_model.zip` | 380,014,439 | `8512d06afed234f62f8fd5817fcbb67c4a3ce1743e607d38b5b2a20563e9ce8f` | `rb_x74_swapdose_s7371` |
| 2 | `rb_x72_swapplat_s7342/final_model.zip` | 380,011,239 | `27ab1eeaf830359061d4875a791fe8bb4f1a0653fce6446600afcfc96ac7bff0` | `rb_x74_swapdose_s7372` |
| 3 | `rb_x72_swapplat_s7343/final_model.zip` | 380,012,738 | `2cee2edb8a7d21a4b13fcfd74442c060646fc12b5ef0504070a4155c809feaf4` | `rb_x74_swapdose_s7373` |

These are the files X72's Amendment 3 records and nominates. At the registration each run dir's `final_model.zip`
hashed equal to its archive copy under `/home/goodlad/gen3ai_archive/x72_swap_plateau/finals/r4/` (executed).

**One lever: dose, on a fixed recipe.** Nothing is typed but the target, the seed and the run name: the recipe is
the parent's record (§4.2).

**No control is trained, and the Kakuna read needs none.** The deciding contrast compares these lineages with
their own earlier files, which exist: X72 archived every round's finals. A production-recipe continuation would
double the arm for the matched-dose sentence (§1's table).

## 3. Rounds, seeds, pin, dose

- **A round** is three launches, one lineage at a time in lineage order, each to the round's target step.

  | round | form | `--model` | `--steps` | dose a lineage |
  |---|---|---|---|---|
  | 1 | FORK into a new run dir | the X72 round-4 final | 400,000,170 | +19,985,731 / +19,988,931 / +19,987,432 |
  | 2 | RESTART of the same run | `models/rb_x74_swapdose_s737N/final_model.zip` | 420,000,170 | +20M less the final's overshoot |
  | 3 | RESTART | the same | 440,000,170 | the same |
  | 4 | RESTART | the same | 460,000,170 | the same |

  Round 1's dose is ≈ 13 thousand steps short of 20M because the parents landed a few rollouts past 380,000,170; the
  targets are fixed steps (`x74_rule.target`).
- **Seeds 7371 / 7372 / 7373**, typed on round 1 and inherited after (unused at the registration: no run and no
  registration names them).
- **Pin `9e97cad5709da21a1f9d4d8846096c87eb17b1d0`** (tag `ce3d-pin-9e97cad5`, off main), the lineages' own
  training pin through CE-3d and X72, on every launch of every round.
- **The X72 run dirs are never written.** Round 1 is a fork so that the nominated finals stay where the nomination
  names them (`python -m main.baselines set` takes `<run>/<file>.zip`).
- **After every round, before anything else is launched,** each lineage's `final_model.zip`,
  `final_model.magnet.pt`, `model_config.json` and `metadata.json` are COPIED to
  `/home/goodlad/gen3ai_archive/x74_swap_dose/finals/r<k>/rb_x74_swapdose_s737N/` and their sha256 recorded
  (`finals.json` beside them, X72's schema): the next round overwrites the run dir's final, and every cross and
  read of X74 plays the archive copy, never a run dir's live file. ≈ 0.25 GiB a round.
- **No interval restart falls inside a launch** (`--restart-interval-hours 24`; a launch is ≈ 4.3 h).
- **The chain may be PAUSED between rounds** by the orchestrator (a `NO_GO` marker) to give the card to a
  higher-ranked item. A pause is not a stop: it sets no label, and the chain resumes at the next round's first
  launch. A launch is never interrupted for a pause.

**One asymmetry, as in X72 and stated as a limit.** A fork re-seeds the opponent pool; a restart keeps the pool it
has. Round 1 starts from a fresh pool and rounds 2–4 from an inherited one. X72 had the same shape and its four
rounds read +2.00 (fork) and +1.78, +1.82, +1.52 (restarts), which shows no step at the fork that the meter can
see. Rounds are compared only with the round before, never pooled.

## 4. The launch commands, their validation, and the GO

### 4.1 The commands

```bash
# round 1, lineage N (1..3)
python -m main.launcher --restart-interval-hours 24 --pin-commit 9e97cad5709da21a1f9d4d8846096c87eb17b1d0 \
  --model /home/goodlad/dev/gen3ai/models/rb_x72_swapplat_s734N/final_model.zip \
  --steps 400000170 --device cuda --seed 737N --run-name rb_x74_swapdose_s737N
# rounds 2, 3, 4 (TARGET = 420000170 | 440000170 | 460000170)
python -m main.launcher --restart-interval-hours 24 --pin-commit 9e97cad5709da21a1f9d4d8846096c87eb17b1d0 \
  --model /home/goodlad/dev/gen3ai/models/rb_x74_swapdose_s737N/final_model.zip --steps TARGET --device cuda
```

The direct command is the registered form, as X72's was.

### 4.2 What was validated, on CPU, at the registration

Run from a worktree at `5bd660bb7` with `CUDA_VISIBLE_DEVICES=""`, nice 19 on the agent cores; nothing was created
under `models/` (no `rb_x74*` directory existed after the runs).

- **`python -m main.checkargs --argv "<round-1 argv>" --pin 9e97cad5…`: exit 0, all three**
  ([`checkargs_x74_r1_s7371.txt`](checkargs_x74_r1_s7371.txt), `…s7372`, `…s7373`; the argvs are
  [`argv_x74_r1_s7371.txt`](argv_x74_r1_s7371.txt) and its two siblings): "argv validated against PINNED parser
  @9e97cad5 … 390 options", 5 flags accepted, 0 unrecognized, 75 unset flags inherited from the parent's record.
- **`python -m main.launcher --dry-run …`: exit 3, all three** ([`dryrun_x74_r1_s7371.txt`](dryrun_x74_r1_s7371.txt)
  and siblings), stopping at exactly the registering shell's own two refusals (the hidden card; nice 19). Each
  resolves: role `FORK of …/rb_x72_swapplat_s734N`; run dir `…/rb_x74_swapdose_s737N [would be created]`; pin
  `9e97cad5…` (source: `pin_commit`); 41 untyped knobs restored from the PARENT's record and passed typed, among
  them **`ent_coef 0.0` (production: 0.05)**, **`magnet_kl_coef 0.05` (inherited; production: 0.0)**, `n_epochs`
  10, `behaviour_check` `warn`, `checkpoint_every_steps` 1,000,000; `--steps 400,000,170 vs checkpoint at
  380,014,439 (sidecar) → +19,985,731` (lineage 1); `fork arch: compatible`; `gpu health: OK`; disk 76.43 GiB free
  against **21.15 GiB REQUIRED**.
- **The restart form** cannot be dry-run on a run that does not exist. Its shape was run against the banked
  `rb_x72_swapplat_s7341` instead
  ([`dryrun_restart_form_on_banked_s7341.txt`](dryrun_restart_form_on_banked_s7341.txt); a dry run creates
  nothing, and X74 never launches this form on an X72 run): role `RESTART of …`, the same pin, `ent_coef 0.0` and
  `magnet_kl_coef 0.05` from the run's OWN record, **20.42 GiB REQUIRED**.

**What X72's twelve launches already exercised on the card at this pin** (so not UNVERIFIED here): a magnet start
from a final's sidecar on a fork; a same-run restart, which loaded the run's own `final_model.zip` every time (the
X72 chain's log, nine restarts); the entropy floor's reader on a live run.

**UNVERIFIED, each with the check that covers it:**

1. **The dry run from a nice-0 shell with the card visible** (no lease in this session): GO condition G3.
2. **The rate across the fork.** `fork_lr None (untyped default)`: the fork's first learning rate against the
   parent's last is REPORTED (§9), with no bar, as in X72.
3. **A fork whose parent is itself a restarted run with four rounds of history** (X72's round 1 forked a run with
   one launch). `checkargs` and the dry run resolve the parent's record; the first launch's banner and guards
   (§4.3, §11) are the check, and a lever-own FATAL on the first launch STOPS everything.

### 4.3 What every launch must show (the chain's banner check; CE-3d's and X72's, verbatim)

```json
{"expect": "beside the entropy bonus (ent_coef 0; the KL's own entropy part adds 0.05 to that weight)",
 "void": ["ent_coef   | 0.05 ", "ent_coef   | 0.1 ", "ent_coef   | 0.0125 ", "[ModelVersion] FATAL"],
 "within_min": 30}
```

It is checked on EVERY launch of every round: a launch that came up without the magnet, or with an entropy bonus,
is stopped by the chain and is VOID.

### 4.4 The GO conditions (the orchestrator's, with the Training session)

| | condition |
|---|---|
| G1 | A3′'s chain has written its end line (its cross G-F included), the card is empty, and the launching session holds the GPU lease |
| G2 | the three parents hash to §2's sha256, in the run dirs and in X72's round-4 archive copies |
| G3 | the launcher's dry run of the next launch exits 0 with the card visible from a nice-0 shell, and prints the role, pin, `ent_coef 0.0` and `magnet_kl_coef 0.05` of §4.2 |
| G4 | free disk ≥ that dry run's REQUIRED figure (§13). Short ⇒ HOLD; the chain deletes nothing |
| G5 | the play checkout at `333a73dd` (§5) and the off-main pin tag `ce3d-pin-9e97cad5` exist and verify |
| G6 | the round cross's driver, plan and reader, the archive step and the floor's reader accept X74's lineages and are checked (§15); until then no launch |
| G7 | the GO marker names a commit that carries this file unchanged since the registration, or a dated amendment |

## 5. The round cross (the meter of the stop rule)

X72's §5, with X74's files. After round k (1 to 4), once the three round-k finals pass §11 and are archived:

- **rows** = the three round-k finals; **columns** = the three round-(k−1) finals (round 0 = X72's round-4
  archive copies at §2's sha256); every row against every column, **9 cells × 4,000 mirrored pairs = 72,000
  games**.
- **Protocol: X70's deciding cross, unchanged**, as X72 played it: each file's network, both sides greedy, batches
  of 500 pairs, schedule seed 0, the players' eval team builder (no panel), `--oracle-reveal-mode off`, purpose
  `ab`, label `x74_swap_dose`, family `x74_round_h2h`, request `x74_r<k>`.
- **Play pin `333a73ddda7829b9ccdf9e17ef04624eb40edeba`**, X72's (the checkout
  `/home/goodlad/dev/gen3ai-reads/ce3d_play_333a73dd` read-only if it verifies, else a fresh detached one).
- **Venue: the card**, ≈ 0.40 GPU-h. One venue a cross.
- **`INCONCLUSIVE`** iff any cell is missing, not `OK`, or holds other than exactly 4,000 completed pairs after the
  driver's resume. Then no statistic is computed and the chain HOLDs.
- **One look a round.** A round's cross is played once; no top-up, no replay.

## 6. The stop rule ([`x74_rule.py`](x74_rule.py); self-check [`selfcheck.log`](selfcheck.log))

### 6.1 The statistic and the class: X72's, unchanged

D = mean of the nine `h` − 50. SE = √(0.3125 / 9) pp. The **90 % interval is D ± 0.3065 pp** (fixed finals: game
noise is its only noise). **`GAIN`** iff its lower end > 0; **`LOSS`** iff its upper end < 0; **`FLAT`**
otherwise. **Rule 8:** an end within 1e-9 pp of 0 fires nothing (the class is `FLAT`) and is recorded.

`x74_rule.py` restates X72's functions and its self-check RUNS X72's frozen `x72_rule.py` beside them on sixteen
matrices, every action and eight floor inputs, requiring equal output; it also reproduces X72's banked round-1
class and interval from its recorded D.

### 6.2 What the interval claims

X72's §6.2 holds word for word: the interval is about six files, and makes no claim about the recipe. X70's
`rect_stat` interval, which treats the lineages as a sample of forks, is REPORTED beside every class and never
decides. In X72's four rounds that interval was [+1.32, +2.68], [+0.71, +2.85], [+0.35, +3.29] and
[+0.43, +2.62]: each above zero, each 2 to 5 times wider.

### 6.3 The next action (a pure function; `x74_rule.next_action`)

| after round k | action | arm label | the round that is READ |
|---|---|---|---|
| the entropy floor fired in round k (§7) | STOP; the cross of round k is not played | `ENT-FLOOR` | k − 1 |
| cross `INCONCLUSIVE` | HOLD: nothing is launched, the orchestrator rules | — | — |
| `LOSS` | STOP | `DOSE-HARM` | k − 1 |
| `FLAT` | STOP | `PLATEAU-AT-REACH` | k |
| `GAIN`, k < 4 | CONTINUE to round k + 1 | — | — |
| `GAIN`, k = 4 | STOP | `NOT-AT-PLATEAU-AT-CAP` | 4 |

**"Read round 0" means X72's round-4 finals: no Kakuna game and no probe is played under this registration**
(§8.6 limit 4). The cap is four rounds because that doubles the dose the Kakuna read spans (80M → 160M), which is
what its reach needs (§8.4), at a price the card can pay in about 2.4 days; it is not a claim that 160M suffices.

### 6.4 Operating characteristics ([`power.log`](power.log): `x74_rule.py simulate`, 50,000 reps, seed 20261204)

One look's table is X72's (its §6.4; the rule is the same): the rule resolves a round gain of +0.75 pp or more
(0.84–0.99) and of +0.5 pp two times in three. The chain, at three spreads of fork luck (sig_L / sig_F = a
lineage's persistent offset / one round's fresh fork-to-fork SD, in pp). X72's four crosses showed row means
spreading with an SD of 0.43, 0.70, 0.94 and 0.71 pp, so the third column is not a remote case:

| true gain by round | P(`PLATEAU-AT-REACH`) at 0 / 0.3, 0.5 / 0.5, 0 / 1.0 | P(`DOSE-HARM`) | P(cap) | P(read round 0) | mean training GPU-h |
|---|---|---|---|---|---|
| none | 0.80 / 0.63 / 0.40 | 0.20 / 0.37 / 0.60 | 0.00 / 0.00 / 0.00 | 0.15 / 0.25 / 0.36 | 15.0 / 16.5 / 18.3 |
| +1, then none | 0.79 / 0.65 / 0.45 | 0.21 / 0.35 / 0.55 | 0.00 / 0.00 / 0.00 | 0.00 / 0.00 / 0.06 | 27.7 / 28.0 / 26.6 |
| +1, +0.5, +0.25, 0 | 0.88 / 0.77 / 0.53 | 0.10 / 0.21 / 0.46 | 0.02 / 0.02 / 0.02 | 0.00 / 0.00 / 0.06 | 38.5 / 35.8 / 30.3 |
| +1.3, +1.1, +0.9, +0.7 (X72's fade, continued) | 0.13 / 0.30 / 0.47 | 0.00 / 0.02 / 0.22 | 0.87 / 0.69 / 0.31 | 0.00 / 0.00 / 0.03 | 51.1 / 49.0 / 40.1 |
| +1.5 every round | 0.00 / 0.02 / 0.23 | 0.00 / 0.00 / 0.06 | 1.00 / 0.99 / 0.71 | 0.00 / 0.00 / 0.02 | 51.6 / 51.3 / 45.8 |
| harm at once (−1 every round) | 0.01 / 0.06 / 0.14 | 0.99 / 0.94 / 0.86 | 0.00 / 0.00 / 0.00 | 0.99 / 0.94 / 0.80 | 12.9 / 12.9 / 13.6 |

The GPU-h column prices every round at 12.9 h; the first, a fork with its compiles, costs ≈ 0.9 h more (§14).

**Read plainly:** if the lineages keep gaining as in X72, the chain runs all four rounds seven to ten times in
ten when forks differ little, and three to seven times in ten when one lineage's luck is as large as X72's widest
round; a chain cut short by one unlucky round still reads Kakuna, with a shorter dose and a wider interval (§8.4).
With no real gain it ends after the first round two times in three or more.

## 7. The entropy floor

X72's §7 and its Amendment 1 item 3, unchanged in number, statistic and marks:

- **The floor: 0.5 × the lowest banked CE-3d swap end entropy = 0.24188438802957535 nats**, read by
  `x74_rule.floor_nats` from CE-3d's banked `record/diag9_ce3d.json`, never retyped. A judgment, not a measured
  cliff: no banked run of this family has trained below 0.37 nats.
- **The statistic:** the mean of a run's last 20 points of −`train/entropy_loss` at or before a MARK; at a
  launch's last step, where two update rows share a step, the LATER-written row is kept. Fewer than 20 points is
  NOT-READY: a HOLD at that mark, never a pass.
- **The marks:** for each lineage in each round, round start + 5M, + 10M, + 15M (round start = the previous
  target; 380,000,170 in round 1) and the round's end (the first entropy point at or past the target, after the
  launch has exited). The chain evaluates each mark within 30 min of the run passing it.
- **It FIRES** iff any lineage's statistic at any mark is below the floor by more than 1e-9 nats
  (`x74_rule.py floor <e1> [<e2> <e3>]`); a value within 1e-9 fires nothing and is recorded (rule 8).
- **On firing:** the chain stops the run it started (SIGTERM to its own launcher's PID, the Training Run SOP §4
  procedure), launches nothing further, and the arm STOPs with `ENT-FLOOR`; the round before is the one read.
- **Expectation, not a bar:** the lineages' round-end means fell 0.428 → 0.406 → 0.388 → 0.380 nats over X72, each
  step smaller than the last; at that pace they stay above 0.35 through 460M. A GUESS.

## 8. The decisive read: the dose, against Kakuna, on unfamiliar teams

### 8.1 What is played ([`read_spec_kakuna.json`](read_spec_kakuna.json), sha256 `b1d358daee642b88ebe3cbb2eeddb51fa054071f98fa7ac07faeb45aedf040c4`)

`python -m main.reads` ([`../../../tools/reads.md`](../../../tools/reads.md)), read `x74_kakuna_2026-12-04`, rule
`b1_kakuna`, opponent `metamon:Kakuna`.

| arm | dose index x | finals | ref |
|---|---|---|---|
| `d0` | 0 (300M) | the 3 banked CE-3d swap finals | `pinned`, the sha256 of X72's read |
| `d1`, `d2`, `d3` | 1, 2, 3 (320M, 340M, 360M) | X72's round-1, -2, -3 finals | `pinned`: X72's archive copies at the sha256 of their `finals.json` (each re-hashed at the registration) |
| `d4` | 4 (380M) | X72's round-4 finals, the nominated networks | `pinned`: §2's sha256 |
| `end` | 4 + K (400M … 460M) | the 3 finals the stop rule names (§6.3) | `final` refs on three read SLOTS (§8.2) |

Panels `forum72`, `heldout72_hpfix`, `p72`; **unit seeds 60–119**: fresh deals, none of which X72's read (seeds
0–59) played, so every cell of this read is unseen, including the twelve X72 finals'; 1,200 games a final a
panel; **18 finals, 64,800 games**, CPU only. `min_games_frac` 0.95; `allow_partial_at_stop` true; bootstrap
10,000 draws, seed 20261204 (reported). **Pin `15136b61634b667bb9da5ccc6647ff9265238829`**, X72's read pin, at
which X72's finals of this training pin played and the banked swap finals re-played their 11-18 counts exactly;
engine E6 is expected and a group spanning two engines is the rule's own `INCONCLUSIVE`.

`check-spec` exits 0 on the spec from the registering worktree ([`check_spec.txt`](check_spec.txt)) and from the
clean checkout at the pin, where `play_path_differs_at_head` is 0
([`check_spec_at_pin_15136b61.txt`](check_spec_at_pin_15136b61.txt)).

**ONE state**, `/home/goodlad/gen3ai_archive/x74_kakuna_2026-12-04/state`, ONE group `kakuna`, played from a clean
detached checkout at the pin (`/home/goodlad/dev/gen3ai-reads/x72_kakuna_15136b61` if it verifies: `rev-parse`,
a clean tree; else a fresh one). `b1_kakuna` imports no banked cell.

**When it plays.** The fifteen `d0`–`d4` finals (54,000 games) do not depend on X74. They may play from the moment
round 1's decision is `CONTINUE` or a STOP whose read round is 1, which is when a read is certain to follow; not
before (a read round of 0 plays nothing, §8.6). The three `end` finals (10,800 games) play into the same state
once their slots are filled. **One look:** no win field of the state is read (no `assemble`, `record` or `decide`,
and no unit's result) until every unit of all eighteen finals is counted, or exhausted after a resume; only
`status` is read meanwhile. **No stop is registered:** `record` is never run on this state before the `end` units
have been played, and `allow_partial_at_stop` applies only to a stop a dated amendment registers (the `end` units
play last, so a read cut short would thin the arm with the largest weight). **If the chain is abandoned** at a
pause or an unresolved HOLD after cells have been played, a dated amendment names the read round, or that there is
none, before any win field is read.

### 8.2 The one planned amendment

The three `end` refs are `final` refs on `/home/goodlad/gen3ai_archive/x74_swap_dose/kakuna_slots/end_s737N/`
(N = 1, 2, 3), `min_step` 400,000,170 (round 1's target, so no round-0 file can settle), `quiet_s` 300, and the
`done_marker` line `X74 KAKUNA SLOTS VERIFIED` in `…/kakuna_slots/SLOTS_VERIFIED`. Until the marker holds the line
an `end` final is WAITING and none of its units is planned (X72's Amendment 2 executed this mechanism).

After the arm STOPs with a read round K ≥ 1 and BEFORE any `end` game, a dated amendment (appended to this file)
records K and the three (archive path, sha256) of round K's three `finals.json` (one in each run's archive dir);
each slot then receives `final_model.zip`, `model_config.json` and `metadata.json` copied from the round-K archive
copy and is hashed equal to it; the amendment is committed, after the end line of every chain that checks this
directory (§16 step 9); only then is the marker line written (as `X74 KAKUNA SLOTS VERIFIED
round=<K> amendment=<its commit>`). The spec is not edited. Before `record`, each `end_*` sha256 in the state's
`models.json` must equal the amendment's: a mismatch is a HOLD (those units are discarded and the right file
played), never a read. **The amendment changes nothing else**: no arm, panel, seed, count, contrast, level, class,
bar or pin. It is written knowing the in-house crosses and blind to every Kakuna game.

### 8.3 The statistic, the classes and the label

**The deciding contrast is `trend_K<K>`**, for the read round K the stop rule named: the least-squares slope of
the six arm means on the dose index, on F, H and P at equal weight. The spec registers it for every K with integer
coefficients (they sum to 0; an arm whose coefficient is 0 is not named):

| K | dose indices | `d0` | `d1` | `d2` | `d3` | `d4` | `end` | pp per 80M = psi × |
|---|---|---|---|---|---|---|---|---|
| 1 | 0, 1, 2, 3, 4, 5 | −5 | −3 | −1 | +1 | +3 | +5 | 4 / 35 |
| 2 | 0, 1, 2, 3, 4, 6 | −8 | −5 | −2 | +1 | +4 | +10 | 4 / 70 |
| 3 | 0, 1, 2, 3, 4, 7 | −17 | −11 | −5 | +1 | +7 | +25 | 4 / 185 |
| 4 | 0, 1, 2, 3, 4, 8 | −3 | −2 | −1 | — | +1 | +5 | 4 / 40 |

The contrast's seed variance is pooled within arms on 12 df for K = 1 to 3 and on 10 df for K = 4, where `d3`
has coefficient 0 and its games enter no deciding statistic. The class is `b1_kakuna`'s own, from its analytic
two-way (run and team) interval at level 0.90: **`POSITIVE`**
iff the lower end > 0; **`NEGATIVE`** iff the upper end < 0; **`SPANS-ZERO`** otherwise; an end within 0.005 pp
of 0 is AT-BOUNDARY and takes `SPANS-ZERO` (the rule's rule 8). The rule also computes the other three `trend_K`
contrasts and its verdict line lists their classes: they use a dose index the `end` arm does not have, they are
not X74's class, and nobody reads them. The last column converts the rule's psi and interval ends into pp per 80M of dose,
a change of unit that cannot change a class (`x74_rule.per_80m`; the self-check holds that a line of 1 pp per 80M
reads exactly 1, and that the spec's coefficients are this table's).

**The label** (`x74_rule.py verdict <K> <the read's record.json> <the probe's class>`; the probe's class is the
literal `NOT-READ` while the probe has no verdict). The command takes `trend_K<K>`'s class and interval ends and
`step_U`'s class from the record itself, in the rule's own units, converts them, and prints both units; it refuses
a record of another read, rule or spec, and no number is typed by hand:

| label | iff |
|---|---|
| **`DOSE-PAYS`** | `trend_K<K>` is `POSITIVE` |
| **`DOSE-HURTS`** | it is `NEGATIVE` |
| **`DOSE-BELOW-BAR`** | it is `SPANS-ZERO` and its upper end, in pp per 80M, is below **+1.0** by more than 0.005 |
| **`DOSE-UNRESOLVED`** | it is `SPANS-ZERO` and its upper end is at or above that; an upper end within 0.005 pp per 80M of the bar is AT-BOUNDARY, takes `DOSE-UNRESOLVED` and is recorded (rule 8) |

**Why +1.0 pp per 80M is the bar.** 80M of dose on three lineages costs ≈ 51.6 GPU-h. The swap's own screen cost
12.75 GPU-h and read +2.61 pp against Kakuna (CE-3d; X67's, at the same price, +1.75, unconfirmed). Dose that
buys less than 1 pp per 80M is under a tenth of the swap's first-round rate per GPU-h: below that, the card is
better spent screening. The bar is a judgment about price, stated before any game; it is not a claim that smaller
gains are worthless.

**A final with fewer than 95 % of a panel's 1,200 games counted (or more than 1,200)** ⇒ the rule's own
`INCONCLUSIVE`, with its reasons; nothing is classed and there is no label (§12's last row but one).

**REPORTED, never deciding:** `dose_U` = `end` − `d0` (X72's `dose_U` at up to twice the dose); **`step_U`** =
`end` − `d4` (what X74's own rounds added; its class gates the nomination, §12); `mid_U` = `d4` − `d0` (X72's
`dose_U` again, on deals it did not play); `x72trend_U` (the trend over `d0`…`d4` alone); `dose_F`, `dose_H`,
`dose_P`; both bootstraps.

### 8.4 Power ([`kakuna_power.log`](kakuna_power.log): [`kakuna_power.py`](kakuna_power.py), through the rule's own `contrast` / `classify` and this file's `kakuna_verdict`; 600 simulated reads a cell)

BOUNDARY-1's ASSUMED team model (our-team SD 10 pp, their-team SD 9 pp, team-by-arm interaction 5 pp), the three
lineages persisting across arms, a response linear in dose at a true rate r (pp per 80M):

| read round K | lineage SD / final SD (pp) | median half-width (pp per 80M) | false `POSITIVE` at r = 0 | P(`DOSE-PAYS`) at +0.5 | +0.8 | +1 | +1.5 | +2 | P(`DOSE-BELOW-BAR`) at r = 0 |
|---|---|---|---|---|---|---|---|---|---|
| **4** | 0 / 0 | 0.83 | 0.01 | 0.21 | 0.45 | 0.69 | 0.97 | 1.00 | 0.65 |
| | 0 / 0.5 | 0.84 | 0.02 | 0.22 | 0.46 | 0.66 | 0.96 | 1.00 | 0.64 |
| | 0.5 / 0.5 | 0.85 | 0.03 | 0.23 | 0.45 | 0.64 | 0.94 | 1.00 | 0.60 |
| | 0 / 1.0 | 0.87 | 0.04 | 0.22 | 0.42 | 0.53 | 0.85 | 0.98 | 0.53 |
| | 0 / 1.5 | 1.10 | 0.05 | 0.20 | 0.30 | 0.42 | 0.73 | 0.91 | 0.39 |
| 3 | 0 / 0.5 | 0.94 | 0.02 | 0.17 | 0.42 | 0.55 | 0.90 | 0.98 | 0.51 |
| 2 | 0 / 0.5 | 1.08 | 0.03 | 0.15 | 0.35 | 0.43 | 0.78 | 0.95 | 0.43 |
| 1 | 0 / 0.5 | 1.25 | 0.03 | 0.10 | 0.22 | 0.36 | 0.64 | 0.87 | 0.30 |

Coverage of the true slope is 0.95–0.99 in the first three rows, 0.91–0.92 at a final SD of 1 pp and 0.88–0.92
at 1.5 pp, where the interval slightly under-covers its nominal 0.90. With no team-by-arm interaction the K = 4 rows
read 0.81 pp and 0.51 / 0.71 at +0.8 / +1. The central case is a final SD of 0 to 0.5 pp: X72's read saw its
finals' scores on U spread by 0.17 and 0.78 pp at 3,600 games a final, where game noise alone is 0.83 pp.

**Read plainly, at K = 4 and a final SD up to 1 pp: the read resolves a dose rate of +1.5 pp per 80M (0.85–0.97)
and of +1 pp two times in three (0.53–0.69); at X72's point estimate, +0.8, it is a little under a coin flip
(0.42–0.46); it does not resolve +0.5. With no dose effect it reads `DOSE-BELOW-BAR` about three times in five,
`DOSE-PAYS` or `DOSE-HURTS` 1 to 4 % of the time each, and `DOSE-UNRESOLVED` the rest.** At a final SD of 1.5 pp
every figure is weaker (the table's fifth row). Each cell is 600 simulated reads, so a rate carries a Monte-Carlo
SE of up to 0.02. For scale, X72's `dose_U` at the same rates (its own log, in the same unit because its dose was 80M):
half-width 2.23 pp, P(`POSITIVE`) 0.09 at +1 and 0.39 at +2. The two-arm contrast in this read's own data,
`dose_U`, has a half-width of 2.2 pp over the whole dose and reads `POSITIVE` 0.40 of the time at +1 pp per 80M:
the trend's reach comes from the doubled dose span and the six dose points, not from the game count (twice the
deals, 129,600 games, would move the trend's half-width from 0.84 to 0.74 pp: part 7, a comparison, not
registered).

**A chain that stops early reads less:** at K = 1 the half-width is 1.25 pp per 80M and +1 pp is seen one time in
three.

### 8.5 Price

| rate | provenance | 64,800 games |
|---|---|---|
| 144 games a lane-h | BOUNDARY-1's PREREG §12, the registered price | **450 lane-h** |
| ≈ 1,012 games an hour of wall on three lanes | the 11-16 to 11-18 read: 33,600 games in 33.2 h | **≈ 64 h of wall**: ≈ 53 h for the fifteen banked finals, of which rounds 2–4 with their crosses give ≈ 40 h, and ≈ 11 h for the three `end` finals after the STOP. At K = 4 that leaves ≈ 21 h of lanes after the STOP; at K = 1 or 2 it leaves 2 to 2.7 days |

At most three units at once, each its own short-lane heavy-slot job under `mem_cap.sh` at nice 19 on the agent
cores (rule 5b). The orchestrator may hold the lane (`python -m main.reads hold`) for a read it ranks higher,
A3′'s decider among them; none of that is a rule, the games and their counting are the same.

### 8.6 Limits of the read

1. **The trend pools X72's dose and X74's.** If X72's 80M paid and X74's added nothing, the least-squares slope is
   still positive: at +0.8 / +1.6 / +2.4 pp over X72's rounds and nothing after, the trend reads `POSITIVE` 0.14 /
   0.48 / 0.82 of the time (`kakuna_power.log`, part 6). `step_U` is the contrast about X74's own rounds, and with
   three finals a side it sees a true +2 pp only two times in five. So `DOSE-PAYS` says "dose on this line, from
   300M to the read round, raises the Kakuna rate"; it does not say the last 80M did.
2. **A straight line is the registered summary, not a claim about the shape.** The six arm means are reported;
   a response that saturates reads as its average slope.
3. **The three lineages are not independent runs across arms**: lineage i's finals at every dose are successive
   checkpoints of one run. A PERSISTENT lineage offset cancels in the trend while the rule's pooled within-arm
   variance still holds it, so there the interval errs wide (the simulation's 0.5 / 0.5 row). An offset that
   ACCUMULATES with dose does not cancel, and the simulation does not model it: for a random walk of SD σ a round,
   the trend's true run variance at K = 4 is 206 σ² / 3 in the rule's units against the pooled formula's
   120 σ² / 3, so the interval errs narrow by that much. The registered sentence is therefore about THESE three
   lineages, as the stop rule's is about six files; it is not a claim about a fresh lineage of the recipe.
4. **When the read round is 0** (`DOSE-HARM` or `ENT-FLOOR` in round 1) **no Kakuna game and no probe is played
   under X74**, and no cell of this read exists (§8.1). X72's verdict stands as it is.
5. **P's team SDs are ASSUMED** in §8.4, as in X72; the model's interaction term is BOUNDARY-1's assumption.
6. **The read finals play at the read pin's game and observation, not their training pin's**, as X72's did. That
   an X74 archive copy loads at the read pin is expected (X72's copies of the same training pin and recipe did)
   and UNVERIFIED until the first `end` unit plays; a refusal is a HOLD, and a read at another pin is a new
   amendment that replays all 64,800 games there.
7. One opponent, three panels, 216 teams, three lineages of one parent.

## 9. REPORTED (decides nothing)

- **Three end crosses on the card**, X70's protocol, at the play pin, once each after the STOP, when the read
  round K is ≥ 1: the read finals × X72's round-4 finals, 9 cells × 4,000 pairs (it IS round 1's cross when K is
  1); × the three banked swap finals, 9 cells × 4,000 pairs; × the eight C0 finals, 24 cells × 1,000 pairs.
  ≈ 0.40 + 0.40 + 0.27 GPU-h. X70's `rect_stat` interval, no class.
- **The lineages-as-a-sample interval** of every round cross (§6.2).
- **Per lineage per round:** the entropy at every mark, the learning rate's median, its changes and its first
  value against the previous round's last (§4.2 item 2), `train/approx_kl`, `train/magnet_kl`,
  `magnet/refreshes`, `time/fps`; the file and step each restart loaded.
- **Label `LR-MOVED`** (X70's bounds): a lineage whose round `lr_median` is below 0.0000905 or above 0.0001105.
  Every X72 lineage-round carried it; it never changes a class.
- **The six arm means on U and by panel**, and the read finals' own rate on U against Kakuna: descriptions, no
  class. Goal (b)'s level is not read here.
- **The transfer ratio**, the Kakuna trend over the in-house gain across the same dose (the end cross against the
  banked swap finals): a description of how far the in-house meter and Kakuna have come apart on this line. No
  interval, no class.
- **`mid_U` beside X72's `dose_U`**: the same six files on two disjoint sets of deals.

## 10. The exploitability probe at the end

**What.** X71's design as X72 ran it (X72 §10 and its Amendment 1 item 2), on ONE new target: the read final of
lineage 1 (the lowest seed, chosen now, by rule). Two fresh responders, X71's seeds 7111 and 7112, runs
`rb_x35_x71_end_s7111` / `s7112`, at pin `9e97cad5`:

```
--model <T> --exploiter <T> --no-self-play --trainee-teams <X71's five offense teams>
--fork-lr 5.6e-05 --fork-lr-freeze --behaviour-check warn --steps <T's step + 5,000,000>
--checkpoint-every-steps 1000000 --device cuda --ent-coef 0.05 --magnet-kl-coef 0 --seed <7111|7112>
```

T is the archive copy. They train right after the STOP (the card is free then). Read: X71's reader regime at
X71's play commit `62c4fe05` (the Rust eval core on CPU, greedy against greedy, seed 20261020; the target against
itself 8,000 games, each responder's final against the target 4,000: 16,000 games). L = the responders' mean rate
against the target − the target's own rate against itself. **D = L(`end`) − L(`c0`)**, with X71's twelve banked
cells and X72's three reused and never re-played; the responder variance is pooled over the SIX targets,
multiplier t(0.975, 6) = 2.447 (X71's intervals are 95 %, and so is this one). Classes, X71's: `MORE-EXPLOITABLE`
(lower end > +0.05 pp), `LESS-EXPLOITABLE` (upper end < −0.05 pp), `NOT-MORE-BY-BAR` (upper end < +5 − 0.05 pp),
`UNRESOLVED`, `INCONCLUSIVE`; rule 8 at 0.05 pp. Also reported, no class: L(`end`) − L(`plat`), against X72's
target.

**Power** ([`probe_power.log`](probe_power.log): X71's own `simulate` at six targets, 20,000 reads a row):

| responder spread | half-width | true D 0 → `NOT-MORE-BY-BAR` | true D +5 → `MORE-EXPLOITABLE` | true D +2.5 → `UNRESOLVED` |
|---|---|---|---|---|
| 0 | 2.72 pp | 0.958 | 0.966 | 0.276 |
| 1 pp (the five banked targets pool to 0.93) | 3.52 pp | 0.784 | 0.798 | 0.516 |
| 2 pp | 5.32 pp | 0.412 | 0.430 | 0.734 |

**Its role: a registered VETO on the nomination, never on a class or a label.** `MORE-EXPLOITABLE`, or a probe
that is `INCONCLUSIVE` or not read, keeps the nomination with X72's finals (§12). Why it is run: X74 pushes the
policy entropy lower than any banked final. One final, one responder recipe, 5M: a pass is "not a clean bill".

**Price:** ≈ 0.93 GPU-h a responder realised: **≈ 1.9–2.1 GPU-h**; ≈ 0.6 GiB of disk a responder realised
(7.91 GiB REQUIRED free by the launcher's guard at X72's registration; UNVERIFIED today, the fork guard has grown
since: each responder's own dry run is the check); ≈ 1.6 lane-h of CPU.

## 11. VOID guards, HOLDs, the canary

**VOID** (any one ⇒ that launch, and with it the lineage's round, is VOID; X72 §11's list):

- not finished: rc 0, `Last step` ≥ the round's target, `final_model.zip`, the newest checkpoint within 98,304
  steps of it;
- K9(b) not PASS over the round's own rows (ceilings 1e-3 max, 1e-4 p99; the lineages run `--behaviour-check
  warn`, so violation files alone are not a VOID);
- the launcher log names another pin than `9e97cad5`;
- the wrong parent: round 1, the GO dry run's role line, `metadata.json`'s lineage (`fork_parent.sha256` = §2's)
  and `python -m main.sidecar_audit`; rounds 2–4, a role other than RESTART of the lineage's own run, or a restart
  that loaded another file than the run's own `final_model.zip` or its newest periodic checkpoint;
- round 1: the post-spawn pool-seed check fails;
- either half of the lever missing from the record: §4.3's banner; `ent_coef` 0.0 in `metadata.json` and its
  `cli_args`; `magnet_kl_coef` 0.05 with `magnet_refresh_steps` 2,000,000 in `model_config.json`;
  `final_model.magnet.pt` beside the final; `python -m main.dose` reading 10 epochs and an effective batch of
  65,536;
- a magnet that never refreshed: `python -m main.ops.tb_read <run> --tag magnet/refreshes` short of the nine
  refreshes a 20M round owes.

**A VOID is a HOLD.** A round is read only with all three lineages. A relaunch of a VOID launch from the lineage's
previous archive copy, or dropping to two lineages, is a dated amendment written before any cell of that round's
cross is played; the chain does neither by itself.

**Also a HOLD, never resolved by the chain:** a lever-own FATAL on the first launch (it STOPS everything); a
launch failure; disk short of the guard (§13); a cross `INCONCLUSIVE`; a floor mark that is NOT-READY past its
30 minutes; a refusal by any tool's own record guard (a false refusal is a HOLD, never a wrong read). **A PAGE
that keeps training:** throughput below 1,000 steps/s in a launch's first hour (X72's twelve launches averaged 1,116–1,317 over a whole launch, mean ≈ 1,270).
**The canary:** no family bar exists at this pin with the magnet live; a canary FATAL on a lineage HOLDs.

## 12. What each outcome licenses, and who decides

The verdict line carries the arm label (§6.3), the read round, the Kakuna label with `trend_K<K>` in pp per 80M
and its interval, `step_U`'s class, and the probe's class.

| Kakuna label | licenses | does not license |
|---|---|---|
| **`DOSE-PAYS`**, `step_U` not `NEGATIVE`, probe read and neither `MORE-EXPLOITABLE` nor `INCONCLUSIVE` | the sentence "on these three lineages, swap dose from 300M to <the read round's step> raises the Kakuna win rate on U, by <trend> pp per 80M and its interval"; **`SUPERSEDE`**: NOMINATING the read finals to the orchestrator and the owner as the in-house baseline candidate IN PLACE OF X72's round-4 finals; on Kakuna grounds, registering a further continuation of this line (the arm label must also allow it, below); registering a goal-(b) level read of the read finals | any change by itself (below); "X74's own rounds paid" (§8.6 limit 1); "the recipe beats production at matched dose"; anything about another lineage |
| **`DOSE-PAYS`**, with `step_U` `NEGATIVE` or the probe `MORE-EXPLOITABLE`, `INCONCLUSIVE` or not read | the sentence; on Kakuna grounds, registering a further continuation (the arm label must also allow it); **`KEEP`**: X72's round-4 finals stay the nominated candidate, and the reason is quoted beside it | the nomination of the read finals, until a registered follow-up |
| **`DOSE-BELOW-BAR`** | "on these lineages, swap dose from 300M to <step> buys less than +1 pp per 80M against Kakuna on U". **The dose line CLOSES on Kakuna grounds**: no further continuation of these lineages is registered for strength against Kakuna. `KEEP`. The read finals are reported to the owner as stronger in-house (the end crosses) and not shown stronger outside | "dose does nothing" (the interval may hold +0.9); a claim of harm; closing the swap as a lever (its +3.33 pp over C0 stands) |
| **`DOSE-UNRESOLVED`** | "not shown, and a rate of +1 pp per 80M is not excluded, at this read's reach (§8.4)". `KEEP`. A further continuation is registered only together with a sharper Kakuna meter (more dose points, or more finals a point) | a nomination; "dose helps"; "dose does not help" |
| **`DOSE-HURTS`** | "on these lineages, more swap dose LOWERS the Kakuna win rate on U while the in-house crosses read <their classes>". The dose line closes. `KEEP`. The in-house round cross is shown not to track Kakuna on this line, which is a finding for goal 3 with its own entry | reading it back onto X72's `plat_U`, which is a contrast with C0 on other deals |
| the read is the rule's own `INCONCLUSIVE` | no label. `KEEP`. Nothing is licensed and nothing closes; replaying units, or reading at a registered stop, is a dated amendment written before any win field is read | any sentence about dose |
| no read (read round 0) | the arm label alone: "the first further round did not help these networks (`DOSE-HARM`)" or "the entropy floor stopped it (`ENT-FLOOR`)". X72's verdict and nomination stand | anything about Kakuna |

The arm label licenses, by itself: `NOT-AT-PLATEAU-AT-CAP` ⇒ the in-house climb has not ended at 460M; a further
continuation needs a new registration AND, on Kakuna grounds, the label above. `PLATEAU-AT-REACH` and `DOSE-HARM`
⇒ no further dose of this arm on in-house grounds, whatever the Kakuna label: a further continuation needs BOTH. `ENT-FLOOR` ⇒ the floor and what lies under it become a
question for a registration of their own.

**Adoption is not this registration's to grant.** A named baseline changes only by
`python -m main.baselines set <name> <run>/<file>.zip --reason "<ledger title>"`
([`../../../baselines.json`](../../../baselines.json)), and the production recipe only in code: both are the
orchestrator's proposal and **the owner's decision**. If the owner adopts X72's round-4 finals while X74 runs,
nothing here changes: `SUPERSEDE` is then a nomination against the adopted baseline. No X74 outcome moves a
recipe, a baseline or a default.

## 13. Disk

The box had **76.4 GiB free** at the registration's dry run (`df`: 77 GiB), with A3′ still training.

- **The launcher's guard:** 21.15 GiB free REQUIRED for a round-1 launch, 20.42 GiB for a restart (both from the
  dry runs of §4.2; they include 8.14 GiB of headroom for the shared compile cache), and for a probe responder
  7.91 GiB at X72's registration (UNVERIFIED today). A floor on FREE disk, and the launcher refuses below it.
- **What a launch leaves behind (MEASURED on X72):** the three X72 run dirs hold 8.4–8.5 GiB each after four
  rounds, ≈ 2.1 GiB a lineage a round, so ≈ 6.3 GiB a round, + 0.25 GiB of archive copies.
- **The Kakuna state (MEASURED rate):** X72's state holds 17 GiB for 50,400 games, so ≈ 22 GiB for 64,800: ≈ 18 GiB
  for the fifteen banked finals' cells, which arrive while the rounds train, and ≈ 4 GiB for the `end` finals'.

| to launch all of | free disk needed at X74's start with NO Kakuna cell yet (the guard + what earlier launches left) | with the banked finals' Kakuna cells playing beside the rounds (≈ 0.34 GiB an hour of lanes, from round 1's decision) |
|---|---|---|
| round 1 | ≈ 25.4 GiB | the same (no cell before round 1's decision) |
| round 2 | ≈ 31.2 GiB | ≈ 34 GiB |
| round 3 | ≈ 37.8 GiB | ≈ 45 GiB |
| round 4 | ≈ 44.3 GiB | ≈ 56 GiB |
| everything, consumed by the end | ≈ 50 GiB: 26 of runs and archive copies, 22 of Kakuna state, 1.2 of responders | the same |

**All four rounds fit on today's disk, with ≈ 20 GiB to spare at the last launch when the cells play beside the
rounds, less whatever A3′ still writes (GUESS: a few GiB).** The chain checks G4
before EVERY launch and, when it is short, **HOLDs: freeing disk is a deletion, a deletion of run data is the
owner's act, and the chain never thins, moves or deletes anything to pass the guard.** The training has the first
claim on the disk: the orchestrator holds the Kakuna lane whenever free disk is within 5 GiB of the next launch's
REQUIRED figure plus what the round will write (≈ 6.5 GiB), and the cells then play after the STOP (≈ 64 h of
wall instead of ≈ 11). What the owner could approve in advance, cheapest first, none registered here: thinning
X72's and X74's periodic checkpoints (no registered read needs them; ≈ 4.7 GiB a round), or releasing the 11-16
Kakuna state (12 GiB) or X72's (17 GiB), both read and recorded.

## 14. Cost

| item | GPU-h | provenance |
|---|---|---|
| training, a round (3 × +20M) | ≈ 12.9; ≈ 13.8 for round 1 | MEASURED: X72's rounds took 13.79 (the first, a fork with its compiles, as X74's is), 13.08, 12.75 and 12.91 h |
| training, four rounds | ≈ 52.5 | X72's four rounds took 52.53 h; the cap is rounds, not hours |
| a round cross (72,000 games) | ≈ 0.40, ≈ 1.6 in all | X72's crosses |
| the three reported end crosses | ≈ 1.07 | the same rate |
| the probe's two responders | 1.9–2.1 | X71 and X72 realised |
| **total at the cap** | **≈ 57.3** | the rows above. By §6.4's chain table, crosses, end crosses and the probe included: ≈ 17–22 with no gain, ≈ 45–57 with gains that continue (GUESS: which row is true is the question) |

| item | CPU | provenance |
|---|---|---|
| the Kakuna read, 64,800 games | 450 lane-h at 144 a lane-h; ≈ 64 h of wall on three lanes at the realised rate | §8.5 |
| the probe's read, 16,000 games | ≈ 1.6 lane-h | X71's realised |
| the floor's and the diagnostics' readers | minutes | X72's |

Wall: a round with its cross is ≈ 13.3 h of card; four rounds, the end crosses and the probe ≈ 2.4 days of card;
the verdict ≈ 1 day after the STOP at K = 4 if the banked finals' cells played beside the rounds, ≈ 2.7 days after
it if they did not or the chain stopped early.

## 15. Tool paths: what exists, what is NOT built (each an UNVERIFIED path until built and checked)

| piece | state |
|---|---|
| the launch commands, the pin, the inherited lever | dry-run and checkargs recorded (§4.2) |
| the stop rule, the floor's arithmetic, the Kakuna label | `x74_rule.py`, self-check OK (it runs X72's frozen rule beside its own); it reads no game and no run |
| the Kakuna spec and rule | `read_spec_kakuna.json` validates at HEAD and at the pin; `b1_kakuna` is the banked rule; the fifteen pinned files hash to the spec |
| the powers | `power.log`, `kakuna_power.log`, `probe_power.log`: executed |
| **the archive step, the round cross, the floor's reader** | **NOT built for X74.** `main.x72.finals` / `cross` / `floor` are built and were executed on the card for X72, but they hold X72's lineages as module constants (`SEEDS`, `RUN_FMT`, the parents' sha256, `ROUND0_TARGET` 300,000,170, the archive root, the registration path, the request and family names). X74 needs the same code under a second parameter set: seeds 7371–7373, `rb_x74_swapdose_s{seed}`, round 0 = §2's files, `ROUND0_TARGET` 380,000,170, `…/x74_swap_dose/finals`, this file, `x74_r<k>` / `x74_round_h2h`, and `x74_rule.py` in place of `x72_rule.py`. A build unit with tests that pin every restated value to this file and to `x74_rule.py`. **It must carry X73's fixes of 2026-12-03**, which landed in `src/main/x73/` and the shared readers and not in `src/main/x72/`: the floor reader reads a run dir before its first save as NOT-READY and never as a refusal (`44807e331`), and no reader opens a `*.tmp` events file (`f9ff99eba`, `5bd660bb7`) |
| **the three end crosses** | **NOT built for X74.** `main.x72.cross --end swap` / `--end c0` exist for X72's lineages; the third (the read finals × X72's round-4 finals) is the round cross's shape with round 0's files as columns |
| **the probe at a sixth target** | **NOT built.** `main.x72.probe` freezes five targets; a sixth adds X72's three banked cells to the pooled ones and the tag `end` |
| **the slots step** (§8.2: copy, hash, the marker line) | **NOT built** as a tool; X72's was done by hand under its Amendment 3 |
| **the window chain** | **NOT built**; §16 is its checklist. X72's chain (the Training session's) is the template, with the resume fixes of X73's chains (ledger 2026-12-03, INCIDENT: the held chain's end line, the core split compared only when nothing is live) |
| an import path in `b1_kakuna` for same-pin banked cells | NOT built, NOT registered, not needed (every cell here is new) |

Each is a build unit with its own review; none may change a number, a class or a rule of this file. **Until the
first row marked NOT built (the archive step, the round cross, the floor's reader) exists and is checked (G6), no
launch.** The end crosses, the probe and the slots step are needed only after the STOP.

## 16. What the window chain must check (for the Training session)

X72's §16, with X74's names. In order:

1. **Before anything:** G1–G7 of §4.4. Preconditions first; any failure HOLDs and launches nothing.
2. **Before EACH launch:** the dry run from a nice-0 shell with the card visible exits 0 and prints the expected
   role (round 1: `FORK of …/rb_x72_swapplat_s734N`; later: `RESTART` of the lineage's own
   `rb_x74_swapdose_s737N`), the pin, `ent_coef 0.0`, `magnet_kl_coef 0.05`, and the expected `--steps`; free
   disk ≥ its REQUIRED figure, else HOLD (§13). A `NO_GO` marker between rounds pauses (§3); it is never read
   inside a round.
3. **Within 30 min of each launch:** §4.3's banner, else stop that run and HOLD. Round 2+: record the file and
   step the restart loaded.
4. **During each launch:** the floor at the + 5M, + 10M, + 15M marks and at the end (§7); firing ⇒ SIGTERM the
   chain's own launcher PID, launch nothing, STOP with `ENT-FLOOR`. Throughput below 1,000 steps/s in the first
   hour ⇒ PAGE, keep training.
5. **After each launch:** §11's VOID list. Any VOID ⇒ HOLD.
6. **After each round:** copy the three finals with sidecar, `model_config.json` and `metadata.json` to the
   archive and record sha256 (§3) BEFORE the next launch; play the round cross once on the card at the play pin
   (§5); `x74_rule.py decide-round <k> h.json`; act on `next.action` and on nothing else: `CONTINUE` ⇒ step 2 for
   the next round; `STOP` ⇒ step 7; `HOLD` ⇒ stop and report. After round 1's decision, when it is `CONTINUE` or
   a STOP with read round 1, write the line that lets the orchestrator start the banked finals' Kakuna cells
   (§8.1); the chain starts no read itself.
7. **After the STOP, when the read round is ≥ 1:** the three reported end crosses (§9); the probe's two
   responders (§10), each with its own dry run, disk check and X71's G6 record check. When the read round is 0:
   nothing more on the card. The chain may END at the stop decision and leave this step to its own driver, as
   X72's did: that frees the registration dir for §8.2's amendment at once.
8. **Then, off the card:** the amendment of §8.2 and the slots; the `end` finals' Kakuna cells; the probe's read;
   `record`; `x74_rule.py verdict`. The verdict is written by the read, not by the chain.
9. **Never:** a write under an X72 or any other banked run dir; a deletion, thinning or move to pass the disk
   guard; a relaunch of a VOID launch; a second look at a cross; a launch on a `HOLD`. A HOLD in this chain stops
   every chain behind it. The registration dir is frozen while the chain is live: a record lands under it only
   after the chain's end line, or the GO is re-issued for the new commit.

## 17. What this file does NOT do

It authorises no launch. It trains no control and registers no matched-dose claim, no lineage-level claim, no
second β or refresh cadence, no entropy bonus beside the magnet, no fresh-run arm, no fifth round, no Kakuna
column for C0, X67 or X70, no class on `dose_U`, `step_U`, `mid_U`, any end cross or goal (b)'s level, and no rule
for what lies below the entropy floor. It moves no recipe, baseline or default. It builds no driver, chain or reader
(§15). It does not thin, delete or move run data, and it writes nothing under an X72 run dir.

## 18. Amendments

### Amendment 1 (2026-12-05, before any X74 cross game and any X74 read): an fp32 trunk for every remaining launch

**What happened.**
- Round 1, lineage 7371 (`rb_x74_swapdose_s7371`) FORKED at 380,014,439, as registered. Its banner, pool-seed and
  throughput checks passed (best 1,358 steps/s), and so did its +5M floor (0.3811 nats).
- At update 100 (2026-12-05 01:40) the CompileCanary FATALed on the bf16 rule's per-parameter gradient statistic:
  `features_extractor.history_events.denial_emb.weight`, compiled 1.55 vs eager 7.33e-2, about 21x against the
  bar of 12. §11 HOLDs on a canary FATAL, and the chain HELD.
- The GPU diagnosis at the pin read the FATAL's weights, checkpoints 389,000,137 and 388,000,208, and the parent's
  final. It ran the Training session's read-only supplement to `main.ops.diag_bf16_canary`, because the stock tool
  crashed on a magnet argv; the fix is `06989584e`. Evidence: `~/.cache/gen3ai/diag_x74_canary/supp_gpu/`, and the
  weights are copied with SHA256SUMS to `~/gen3ai_archive/x74_canary_evidence/s7371/`. It found:
  - the compiled graph is arithmetically correct: compiled fp32 vs eager fp32 per-parameter rel-L2 ≤ 1.1e-4 and
    |Δ log π| ≤ 1.1e-4 on every checkpoint;
  - the FATAL's statistic (23.4 / 28.8) sits inside the dithered eager-bf16 null (32 seeds, 992 pairs, max 214.8;
    2.5 % of the healthy pairs exceed 23.4). `--canary-shift-max 0.30` leaves it unchanged (27.6 / 21.2, still
    refused);
  - but past 380M every bf16 read trips some bf16 gate:
    - 389,000,137 fails the EAGER loss-drift rule (2.48e-2 / 3.95e-2 > 0.014, "bf16 no longer represents this
      model: run --trunk-precision fp32");
    - 388,000,208 has a compiled bf16 forward shift of 0.966 against the 0.72 margin. A RESTART there at the default
      shift was refused by its startup gate (2026-12-05 02:35:43). The orchestrator's resume ruling had missed this
      number in the diagnosis table;
    - the parent at 380M passes everything (compiled bf16 shift 0.243).

**The reading.** These lineages train with `ent_coef` 0 under the magnet. Their policies sharpen, and past 380M the
bf16 trunk no longer represents them within the gates' bars. This is not a miscompile. The code's own remedy is an
fp32 trunk.

**The amendment.**
1. Every remaining X74 launch, all three lineages and every round, TYPES `--trunk-precision fp32`. A fork or
   restart keeps its parent's recorded precision, but the token is typed anyway so that the chain's argv gate can
   check it. The §4.1 commands become:
   ```bash
   # round 1, lineage 7371: a RESTART of its own run from its 388,000,208 checkpoint
   python -m main.launcher --restart-interval-hours 24 --pin-commit 9e97cad5709da21a1f9d4d8846096c87eb17b1d0 \
     --model /home/goodlad/dev/gen3ai/models/rb_x74_swapdose_s7371/checkpoints/checkpoint_388000208_steps.zip \
     --steps 400000170 --device cuda --trunk-precision fp32
   # round 1, lineages 7372 and 7373: §4.1's fork command plus --trunk-precision fp32
   # rounds 2, 3, 4: §4.1's restart command plus --trunk-precision fp32
   ```
   Both forms dry-ran clean at the pin (2026-12-05: `trunk_precision 'fp32' (TYPED)`, `✓ DRY RUN`). Transcripts:
   `~/.claude/jobs/x35/x74/resume/fp32_dry_737{1,2}.txt`.
2. **Lineage 7371's round-1 final is mixed precision, and is disclosed as such.** It trained 380,014,439 →
   388,000,208 in bf16, under a passing startup gate and a passing u10 canary, then 388,000,208 → 400,000,170 in
   fp32. The dead bf16 segment, 388.0M → 389.85M, stays on disk and is never read. Floor marks exclude any point
   written before the restart's start (`floor_live`; the +10M mark's disclosure line names the one excluded point,
   388,083,218). §11's "the wrong parent" for this launch reads: a RESTART of `rb_x74_swapdose_s7371` that loaded
   `checkpoint_388000208_steps.zip` (sha256 `3a89f188a67cbaeb…`), first and on every crash restart before its own
   first save.
3. **§11 VOID adds:** a launch whose `model_config.json` / `metadata.json` record a trunk precision other than
   fp32, other than 7371's pre-388M segment.
4. **The canary.** The orchestrator's ruling of 2026-12-02, as extended to X74 on 2026-12-04, is WITHDRAWN for
   X74: no `--canary-shift-max` resume is pre-ruled. Under an fp32 trunk the canary runs the fp32 rule (per-parameter
   gradient ≤ 9.88e-3, loss ≤ 1e-4). The diagnosis read 4.7e-5 / 6.4e-5 at 388M, about 150x of headroom. Any
   canary FATAL or startup refusal HOLDs and goes to the orchestrator.
   - **UNVERIFIED:** the fp32 rule's LOSS term at 388M was not measured; the first launch's startup gate is the
     check.
5. **Cost (§14), an ESTIMATE until the first fp32 hour.** The fp32 trunk's `train_ms` is +29 % (measured at another
   pin, `designs/training/compile_flags.md`). That gives about 1,160 steps/s, about 4.9–5.0 h per +20M launch, a
   round about 15 GPU-h and the cap about 66 GPU-h. §11's PAGE bar stays at 1,000 steps/s.
6. **What the read can claim (§8.6, §12).** X74's continuation trains in fp32 on lineages that trained in bf16 to
   380M, so the precision switch coincides with the dose increment. The bf16 adoption A/B (ledger 2026-10-14)
   showed bf16 NOT-WORSE than fp32 at 15M, which does not cover this regime. So every X74 class reads as "the dose
   of continued training **under an fp32 trunk**". A `DOSE-PAYS` or `DOSE-HURTS` cannot separate the dose from the
   precision change. No class, statistic, bar, read spec or stop rule changes.

### Amendment 2 (2026-12-07): the read round is 4; the three `end` slots hold its archive copies

§8.2's planned amendment, written after X74's chain ended (2026-12-07 18:15:37 PST: `X74 WINDOW COMPLETE`, round 4
cross `GAIN` → `STOP`, `NOT-AT-PLATEAU-AT-CAP`, read round K = 4; the record `~/.claude/jobs/x35/x74/decide_r4.json`
with `next.read_round` 4) and before any `end` game. **Written knowing the four in-house stop-rule crosses** (§5;
rounds 1 to 4: D +1.301, +1.482, +0.708 and +0.806 pp, each `GAIN`) **and blind to every `end` Kakuna game: none
exists** (the read's `status` lists the three `end` finals as `waiting` and not planned; no win field of the state
was read). **It changes nothing else**: no arm, panel, unit seed, count, contrast, level, class, rule, bar, spec or
pin, and not the frozen `x74_rule.py`, `read_spec_kakuna.json` or `selfcheck.log`. It registers no stop.

1. **K = 4.** `python -m main.x74.finals verify --round 4` exited 0. §8.2 names round K's three `finals.json`
   (one per final, under `/home/goodlad/gen3ai_archive/x74_swap_dose/finals/r4/rb_x74_swapdose_s737N/`); the table
   gives each file's sha256 and the `final_model.zip` sha256 it records:

   | label | `finals.json` sha256 | recorded step | `final_model.zip` sha256 |
   |---|---|---|---|
   | `end_s7371` | `cd463e510d7f660ac533f62b3199371ae25dd94f3cb37abf968397de8a26bad7` | 460,088,622 | `8638213219123338c61b6ad488a6e23200c2a32bf66ea548a90b1e16b0a77b18` |
   | `end_s7372` | `146daf142b6ffe4f85ab5aabd708e5a156818c83a9f0023232997ec9a3ff0748` | 460,062,308 | `f9ca2dd0cb37d55b70d23c4c361dff36106e30b813794d76d64a126d13742a9c` |
   | `end_s7373` | `395e5c4ca66ea397539016272f0f8218de1273eb36d57e48906b7eb5c6e7c3b4` | 460,062,946 | `e1f7ba5c61a133ea235966d97266abeb8a6b624ef867f48158a7d3c78e77735c` |

2. **The slots.** Each `/home/goodlad/gen3ai_archive/x74_swap_dose/kakuna_slots/end_s737N/` received
   `final_model.zip`, `model_config.json` and `metadata.json` from `finals/r4/rb_x74_swapdose_s737N/`
   (2026-12-07 18:16); every one of the nine files hashes equal to its entry in that final's `finals.json`. The
   marker line `X74 KAKUNA SLOTS VERIFIED round=4 amendment=<this commit>` is written only after this commit is on
   main. Before `record`, each `end_*` sha256 in the state's `models.json` must equal the table's `final_model.zip`
   column (§8.2: a mismatch is a HOLD).
3. **Disclosed with the read (Amendment 1 items 2 and 6).** All three round-4 finals trained 380M → 460M under an
   fp32 trunk, except lineage 7371's bf16 segment 380,014,439 → 388,000,208 in round 1.
