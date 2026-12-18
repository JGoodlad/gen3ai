# X76 — the swap lineages carried past 460M under an fp32 trunk, toward their plateau, and the new dose read against Kakuna: PRE-REGISTRATION (2026-12-12)

**Status: REGISTERED 2026-12-12, blind: before any X76 training step, any X76 game and any read. NOTHING HAS
TRAINED and no launch is authorised by this file.** The launch is the orchestrator's GO (§4.4), through the window
chain of §16. Nothing below changes after the first fork launches except by a dated amendment that says why,
written before the game it governs. One amendment is planned and bounded: §8.2's.

**What licenses it.** X74's two labels, both required by its §12: the Kakuna label `DOSE-PAYS` ("on Kakuna grounds,
registering a further continuation of this line") and the arm label `NOT-AT-PLATEAU-AT-CAP` ("a further
continuation needs a new registration") ([X74's PREREG](../x74_swap_dose_2026-12-04/PREREG.md) §12; ledger
2026-12-08, *X74 ENDS*). `designs/STATUS.md` §3 lists it as licensed and not registered. X76 is the next free X
number (`git grep -Iw X76 -- designs src scripts` was empty at the registration).

**The question.** Two halves. (1) Where do these three networks stop getting stronger against their own earlier
selves? X72 and X74 read eight `GAIN`s in a row and stopped at their caps, never at a plateau. (2) Does dose
**past 460M** still buy win rate against Kakuna on teams they never trained on? X74's `DOSE-PAYS` pooled the dose
from 300M to 460M; its own 80M alone read `step_U` +1.66 pp [−0.30, +3.62], `SPANS-ZERO`, and it coincided with a
switch of trunk precision.

**The tier is FULL** (`../../README.md` § Registration tiers): its Kakuna label decides whether dose on this line
is registered again and which network stays nominated to the owner, and its arm commits up to ≈ 132 GPU-h.

**Abbreviations, and what every code means.**

| code | meaning |
|---|---|
| X76 | this registration: up to eight more rounds of the swap lineages under an fp32 trunk, and the Kakuna read of that new dose |
| P\* | `rb_x26_s2601` at step 280,000,170, the production-recipe plateau checkpoint (the named baseline `pstar_plateau`) |
| the swap | `--ent-coef 0 --magnet-kl-coef 0.05`: the entropy bonus switched off and replaced by a pull (a Kullback–Leibler term, weight 0.05) toward "the magnet", a frozen copy of the policy refreshed every 2,000,000 steps (CE-3d's recipe) |
| `ent_coef` | the weight of the entropy bonus in the PPO (proximal policy optimisation) loss |
| CE-3d | the screen that first ran the swap: three P\* + 20M swap forks, the "banked swap finals" at 300M |
| C0 | `rb_x35_c0_s3501`–`s3508`, P\* + 20M at the unchanged production recipe: the control of every P\* fork read |
| X72 / X74 | the two registrations that carried the swap finals 300M → 380M (`rb_x72_swapplat_s7341`–`s7343`) and 380M → 460M (`rb_x74_swapdose_s7371`–`s7373`), four rounds of +20M each |
| X70 | an earlier screen on P\* forks (no entropy bonus and no magnet); X76 reuses its cross protocol and its `rect_stat` interval, which treats the files as a sample of forks |
| X71 | the exploitability probe: how much a fresh "best responder" (a 5M fork trained only against one fixed final) learns to beat that final; "X71's G6" is its check that a responder's record holds the typed recipe |
| X73 | the swap tried on three lineages trained from scratch: `NOT-SEPARATED` (its interval holds zero) |
| BOUNDARY-1 | the from-scratch campaign; its three control runs are the only other lineages near a plateau, and its "fresh-cell frame" compares a new three-run cell with them |
| X75 | the registration on the card before this one (BOUNDARY-1's from-scratch candidates carried past 300M) |
| ExIt-1, X62, R9 | three queued levers of `EXPERIMENT_BACKLOG.md` §2.0: search targets in the training loop; P\* forks on recombined teams; a human-replay clone as an initialisation or an opponent |
| β | the weight of the pull toward the magnet (0.05) |
| goals 1, 2, 3; goal (b) | the owner's goals in `designs/STATUS.md` §1: the strongest baseline; beating Kakuna, (b) on unfamiliar teams; knowing where we stand |
| a lineage | one banked swap final and everything trained on from it: `s7321` → `s7341` (X72) → `s7371` (X74) → `s7381` (X76), and likewise `…2`, `…3` |
| a round | three launches of +20M, one lineage at a time; X76's rounds are 1 to 8 |
| a look | the in-house cross and the stop decision; X76 looks after every SECOND round (rounds 2, 4, 6, 8) |
| fp32 / bf16 | the precision the trunk of the network trains in: 32-bit floats / 16-bit "bfloat" (production's) |
| the canary, the sentinel | the trainer's compiled-numerics self-tests (`[CompileCanary]`, `[CompileSentinel]`): they compare the compiled training graph with a reference and FATAL when it is out of tolerance; a startup gate runs at EVERY start of the training process |
| an interval restart | the launcher's scheduled stop and restart of the training process every `--restart-interval-hours` |
| read round K | the X76 round whose finals the stop rule names for the Kakuna read (below 4: no Kakuna game) |
| `lo1`, `lo2`, `hi1`, `hi2` | the four arms of the Kakuna read: X74's round-3 and round-4 finals (440M, 460M), and X76's finals of round K − 1 and round K |
| `late_U` | the deciding Kakuna contrast: (`hi1` + `hi2`) − (`lo1` + `lo2`) on U |
| psi | the value of a contrast as the rule computes it: the sum of each arm's mean win rate times its coefficient |
| `POSITIVE` / `SPANS-ZERO` / `NEGATIVE` | the Kakuna rule's class of a contrast: its 90 % interval lies above zero / holds zero / lies below zero |
| `h`, D | a cell of an in-house cross (the row file's score against the column file, in pp) and the cross's statistic, the mean of the cells minus 50; in §10, D is the probe's statistic |
| `GAIN` / `FLAT` / `LOSS` | the class of a look's cross: the new finals beat / are level with / lose to the finals of two rounds before |
| `PLATEAU-AT-REACH`, `DOSE-HARM`, `NOT-AT-PLATEAU-AT-CAP`, `ENT-FLOOR` | the arm label when the chain stops: on a `FLAT`, on a `LOSS`, on a `GAIN` at the eighth round, on the entropy floor |
| `DOSE-PAYS` / `DOSE-BELOW-BAR` / `DOSE-UNRESOLVED` / `DOSE-HURTS` | the Kakuna label (§8.3): `late_U` is above zero / not above zero and below +1.25 pp per 80M / not above zero and not excluded up to that bar / below zero |
| `SUPERSEDE` / `KEEP` | whether X76's read finals replace X74's round-4 finals as the candidate nominated to the owner |
| `MORE-EXPLOITABLE`, `NOT-MORE-BY-BAR`, … | the classes of the exploitability probe (X71's): does a fresh best responder learn more against this final than against C0's |
| `LR-MOVED` | a reported label: the learning-rate controller moved a run's rate outside X70's bounds |
| `LINEAGE-HELD` | the chain's line when one lineage's launch dies at a numerics gate: that lineage waits for a ruling while the round's other launches finish (§11) |
| Kakuna | Metamon's strongest published policy (`metamon:Kakuna`), our external opponent |
| F / H / P / U | the three 72-team panels of unfamiliar teams `forum72`, `heldout72_hpfix`, `p72`; U = the three at equal weight |
| K9(b) | the behaviour-policy consistency check every fork is read against |
| engine E6 | the identity of the game engine and environment build a Kakuna read was played on; two reads compare only on one engine |
| rule 5b, rule 8 | the root `CLAUDE.md`'s standing rules: agent CPU work at low priority under a memory cap; a check never decides within a rounding error of its boundary |
| pp; pp per 80M | percentage points of win rate; pp of Kakuna win rate per 80,000,000 steps of dose, the unit of X74's trend |
| pin | the commit a run's code is frozen at |
| GPU-h / lane-h | hours of the one card / of one CPU read lane |
| VOID / HOLD / PAGE | a launch whose record fails a guard / the chain stopping with nothing launched until the orchestrator rules / a line that asks for attention while training goes on |

**In one paragraph.** One arm, no newly trained control. The three X74 round-4 finals continue in ROUNDS of +20M
each, at the pin and recipe they trained at, **every launch typing `--trunk-precision fp32`**, at most EIGHT
rounds (460M → 620M). Round 1 FORKS each into a new run, so the nominated X74 run dirs are never written. **After
every second round** the three newest finals play the three finals of two rounds before (X72's cross and class,
unchanged: 3 × 3 cells × 4,000 mirrored pairs, on the card): the arm CONTINUES only on a `GAIN`, and stops on
`FLAT`, on `LOSS`, at the cap, or on the entropy floor (0.2419 nats). **Then the new dose is read against Kakuna:
twelve finals in four arms, X74's rounds 3 and 4 against X76's last two read rounds, on F, H and P at fresh deals,
43,200 games, rule `b1_kakuna`; the deciding contrast `late_U` is the difference between the two blocks, in pp per
80M of dose: `POSITIVE` reads `DOSE-PAYS`; otherwise the label says whether +1.25 pp per 80M is excluded.** Every
step past 388M of all twelve files, and so all the dose that separates the arms, trained under an fp32 trunk, so
X74's precision confound does not enter `late_U`. An X71-style
exploitability probe of one read final is a veto on the nomination. Price: ≈ 15.8 GPU-h a round, **≈ 132 GPU-h
and ≈ 5.6 days of card at the cap**; ≈ 43 h of wall on three lanes for the read (§14). The honest size of it: three
lineages of ONE parent; at the cap the read sees +1.25 pp per 80M 74 to 97 % of the time and X74's own rate
(+1.57) 90 to 100 %, but a chain that stops at round 4 sees +1.57 only about three times in five (§8.4); the read
round is chosen by the in-house looks, which selects the files (§8.6 limit 9); and the disk
holds about two rounds before something must be freed (§13).

---

## 1. Why now, and what this can and cannot say

**What is banked** (the ledger wins any disagreement with this summary).

| read | result | record |
|---|---|---|
| X72's four round crosses, each round against the round before, in-house | +2.00, +1.78, +1.82, +1.52 pp, each 90 % ± 0.31: four `GAIN`s | ledger 2026-12-01, 12-02 |
| X74's four round crosses, the same rule | +1.30, +1.48, +0.71, +0.81 pp: four `GAIN`s, `NOT-AT-PLATEAU-AT-CAP` at 460M; as a sample of lineages the last two intervals hold zero ([−0.06, +1.48], [−0.50, +2.11]) | ledger 2026-12-07; the chain's lines |
| **X74's dose trend against Kakuna on U, 300M → 460M** (deciding) | **+1.57 pp per 80M [+0.81, +2.34]**, `POSITIVE`, `DOSE-PAYS`; arm means 0.496, 0.506, 0.505, 0.513, 0.513, 0.530 | ledger 2026-12-08 |
| X74's own 80M alone (`step_U`, 460M − 380M) | +1.66 pp [−0.30, +3.62], `SPANS-ZERO` | the same |
| X74's exploitability probe of one 460M final | D −2.00 pp [−5.34, +1.34], `NOT-MORE-BY-BAR`: "not a clean bill" | ledger 2026-12-07 |
| the lineages' policy entropy at X74's round ends | 0.373 / 0.364 / 0.374 nats at 440M, 0.365 / 0.358 / 0.365 at 460M (the floor is 0.2419); every lineage-round `LR-MOVED` | the X74 chain's floor reads |
| the trunk precision | past 380M every bf16 read of lineage 7371 tripped a bf16 gate, so X74 trained under fp32 (its Amendment 1); its eleven fp32 launches passed every gate | X74 §18 |
| X73: the swap on three from-scratch lineages at +20M | `NOT-SEPARATED`, −0.13 pp [−1.59, +1.34]: the swap stays a P\*-only result | ledger 2026-12-04 |

**Why this, and not something else, is the card's next item.** The ranked queue
(`../../EXPERIMENT_BACKLOG.md` §2.0) has no other model lever that is licensed today:

| candidate | verdict |
|---|---|
| **this continuation** | the only line in the project with a MEASURED positive dose trend on the goal-(b) meter: +1.57 pp per 80M for ≈ 66 GPU-h, ≈ 0.024 pp of Kakuna win rate a GPU-h. X74's 460M finals score 0.530 on U; an interval on an arm's own rate needs about 0.53 to clear 0.50. Licensed by both of X74's labels |
| a goal-(b) level read of X74's 460M finals | licensed, CPU only: it does not compete for the card, and it is NOT registered here (§17). It should be registered beside this one |
| a fresh-run swap arm | not now, for X74's reasons, unchanged: the fresh-cell frame's half-width is at least 3.06 pp and read no class three times; X73 read the swap `NOT-SEPARATED` on from-scratch lineages; ≥ 44 GPU-h for a read that cannot see the GUESS |
| a follow-up of X75 | cannot be licensed today: X75's Kakuna read is blind until its six slot files have played (≈ 21 h of lanes after its chain ends). If it then licenses one the orchestrator ranks higher, X76 PAUSES between rounds (§3) |
| ExIt-1, X62, the league, R9's arms | each waits on a prerequisite that is not met, or is priced at ≤ 0.05 pp a GPU-h on a GUESS (§2.0's table) |
| a matched-dose production control | not now: ≈ 63 GPU-h per 80M for the sentence "the recipe beats production at equal dose", which no pending decision needs |
| leaving the card idle | the alternative this is actually compared with |

**Three things X76 changes against X74, and why.**

1. **fp32 from the first step.** X74 switched mid-round after a canary FATAL, and X75 lost lineage 5102 on
   2026-12-12 to a `[CompileSentinel] FATAL: --compile-trainer region R1 (bf16 rule)` when a 6-hour interval
   restart re-ran the startup gate mid-leg. These lineages sharpen as they train and bf16 stopped representing
   them past 380M. X76 types `--trunk-precision fp32` on every launch and keeps the restart interval (24 h) far
   above a launch (≈ 5.3 h), so the startup gate runs once a launch and never mid-launch (§3, §11).
2. **A look every 40M, not every 20M.** X74's last two rounds gained ≈ 0.7–0.8 pp per 20M. At that size a
   per-round look stops on fork luck long before a plateau: with +0.75 pp a round HELD, a chain of eight per-round
   looks reaches its cap 54 %, 20 % or 2 % of the time at the three spreads of fork luck X72 registered, after
   6.2, 4.5 or 2.7 rounds on average ([`power_per_round_look.log`](power_per_round_look.log): `x76_rule.py
   simulate 1`, a comparison and not the registered rule). A look every second round doubles the signal at the
   same noise: the same chain reaches the cap 100 %, 99 % or 71 % of the time (§6.4). The rule, its interval and its classes are X72's; only the dose between the two sets
   of files changes, so **a look's D is a gain per 40M and is never compared with X72's or X74's per-20M D**.
3. **A Kakuna contrast about the NEW dose only.** A trend from 300M or 380M on would read `POSITIVE` on what X74
   already measured and decide nothing. `late_U` compares X76's last two read rounds with X74's last two rounds:
   only files at or past 440M, whose every step past 388M trained under fp32, on deals no read has played (§8).

**What X76 can say.** (1) Whether THESE three networks kept getting stronger against their own files of 40M
earlier, at a reach of ±0.31 pp, up to 620M (§6). (2) Whether, on these three lineages, the Kakuna win rate on
unfamiliar teams rises with swap dose past 460M under an fp32 trunk, at a reach of about ±0.7 pp per 80M when all
eight rounds run (§8). (3) Whether one read final is more exploitable by a fresh responder than C0's final, at
X71's reach (§10).

**What it cannot say.**

1. **Nothing at the lineage level.** All three lineages descend from one parent, P\*.
2. **Not "the swap recipe beats production at matched dose".** No production-recipe network is trained here.
3. **Not whether fp32 or bf16 is the better precision.** Every file in the read trained under fp32 from 388M on
   (under bf16 before: all three lineages to 380M, lineage 7371 to 388M); nothing compares precisions. X74's confound (its dose coincided with the switch) is not resolved, it is stepped around.
4. **Not a plateau in `main.plateau`'s sense**: the stop rule has its own label and reach (X72 §1 item 4).
5. **Not goal (b)'s level.** The read finals' own rate on U against Kakuna is reported with no class (§9).
6. **Not exploitability in general**: one final, one responder recipe, 5M (§10).

**GUESS (mine, binding nothing; 80 % ranges).** In-house gains per look (40M) fade: +1.2, +0.9, +0.6, +0.4 pp
(each between 0 and +2); the chain reaches the cap with probability ≈ 0.35 and stops at its first look with
≈ 0.1. The Kakuna rate past 460M is +0.8 pp per 80M (−0.3 to +1.8). P(`DOSE-PAYS`) ≈ 0.4, P(`DOSE-BELOW-BAR`)
≈ 0.25, P(`DOSE-UNRESOLVED`) ≈ 0.25, no Kakuna read ≈ 0.1. The entropy floor does not fire (the lineages settle
near 0.35 nats).

## 2. The arm, and the control that is NOT trained

**The arm.** Three lineages, each an X74 round-4 final continued at the swap's own recipe:

| lineage | starts from (X76's round 0) | step | sha256 of that final | run |
|---|---|---|---|---|
| 1 | `rb_x74_swapdose_s7371/final_model.zip` | 460,088,622 | `8638213219123338c61b6ad488a6e23200c2a32bf66ea548a90b1e16b0a77b18` | `rb_x76_swapdose_s7381` |
| 2 | `rb_x74_swapdose_s7372/final_model.zip` | 460,062,308 | `f9ca2dd0cb37d55b70d23c4c361dff36106e30b813794d76d64a126d13742a9c` | `rb_x76_swapdose_s7382` |
| 3 | `rb_x74_swapdose_s7373/final_model.zip` | 460,062,946 | `e1f7ba5c61a133ea235966d97266abeb8a6b624ef867f48158a7d3c78e77735c` | `rb_x76_swapdose_s7383` |

These are the files X74's Amendment 2 records and nominates. At the registration each run dir's `final_model.zip`
hashed equal to that table and to its archive copy under
`/home/goodlad/gen3ai_archive/x74_swap_dose/finals/r4/` (executed).

**One lever: dose, on a fixed recipe and a fixed precision.** Nothing is typed but the target, the trunk
precision, the seed and the run name: the recipe is the parent's record (§4.2), and the parents' recorded
precision is already fp32.

**No control is trained, and the Kakuna read needs none.** The deciding contrast compares these lineages with
their own earlier files, which exist in X74's archive.

## 3. Rounds, looks, seeds, pin, dose

- **A round** is three launches, one lineage at a time in lineage order, each to the round's target step,
  **460,000,170 + 20,000,000 × k** for round k:

  | round | form | `--model` | `--steps` |
  |---|---|---|---|
  | 1 | FORK into a new run dir | the X74 round-4 final | 480,000,170 |
  | 2 … 8 | RESTART of the same run | `models/rb_x76_swapdose_s738N/final_model.zip` | 500,000,170 … 620,000,170 |

  Round 1's dose is ≈ 62 to 89 thousand steps short of 20M because the parents landed a few rollouts past
  460,000,170; the targets are fixed steps (`x76_rule.target`).
- **A look** follows rounds 2, 4, 6 and 8 (§5, §6). After an odd round the chain archives and goes on.
- **Seeds 7381 / 7382 / 7383**, typed on round 1 and inherited after (unused at the registration: no run and no
  registration names them).
- **Pin `9e97cad5709da21a1f9d4d8846096c87eb17b1d0`** (tag `ce3d-pin-9e97cad5`, off main), the lineages' own
  training pin through CE-3d, X72 and X74, on every launch of every round.
- **`--trunk-precision fp32` on every launch.** A fork or a restart keeps its parent's recorded precision; the
  token is typed anyway so that the chain's argv gate and the dry run's `(TYPED)` line can check it.
- **The X74 run dirs are never written.** Round 1 is a fork so that the nominated finals stay where the nomination
  names them.
- **After EVERY round, before anything else is launched,** each lineage's `final_model.zip`,
  `final_model.magnet.pt`, `model_config.json` and `metadata.json` are COPIED to
  `/home/goodlad/gen3ai_archive/x76_swap_dose/finals/r<k>/rb_x76_swapdose_s738N/` and their sha256 recorded
  (`finals.json` beside them, X72's schema): the next round overwrites the run dir's final, and every cross and
  read of X76 plays the archive copy, never a run dir's live file. ≈ 0.25 GiB a round.
- **No interval restart falls inside a launch** (`--restart-interval-hours 24`; an fp32 launch is ≈ 5.3 h). The
  startup gate therefore runs once a launch, at its start, and again only on a crash restart (§11).
- **The chain may be PAUSED between rounds** by the orchestrator (a `NO_GO` marker) to give the card to a
  higher-ranked item or to free disk (§13). A pause is not a stop: it sets no label, and the chain resumes at the
  next round's first launch. A launch is never interrupted for a pause.

**One asymmetry, as in X72 and X74 and stated as a limit.** A fork re-seeds the opponent pool; a restart keeps the
pool it has. The first look's rows (round 2) descend from a fresh pool and its columns (X74's round 4) from an
inherited one. X72's and X74's first rounds, both forks, read +2.00 and +1.30 beside +1.78 and +1.48 for the
restarts after them, which shows no step at the fork that the meter can see.

## 4. The launch commands, their validation, and the GO

### 4.1 The commands

```bash
# round 1, lineage N (1..3)
python -m main.launcher --restart-interval-hours 24 --pin-commit 9e97cad5709da21a1f9d4d8846096c87eb17b1d0 \
  --model /home/goodlad/dev/gen3ai/models/rb_x74_swapdose_s737N/final_model.zip \
  --steps 480000170 --device cuda --trunk-precision fp32 --seed 738N --run-name rb_x76_swapdose_s738N
# rounds 2 … 8 (TARGET = 460000170 + 20000000 × k)
python -m main.launcher --restart-interval-hours 24 --pin-commit 9e97cad5709da21a1f9d4d8846096c87eb17b1d0 \
  --model /home/goodlad/dev/gen3ai/models/rb_x76_swapdose_s738N/final_model.zip --steps TARGET --device cuda \
  --trunk-precision fp32
# a CRASH RESUME of a launch the chain had started (§11 (c)): the restart form, with
#   --model /home/goodlad/dev/gen3ai/models/rb_x76_swapdose_s738N/<the file that run's latest.txt names>
```

### 4.2 What was validated, on CPU, at the registration

Run from a worktree at `70d66b1da` with `CUDA_VISIBLE_DEVICES=""`, nice 19 on the agent cores; nothing was created
under `models/` (no `rb_x76*` directory existed after the runs).

- **`python -m main.checkargs --argv "<round-1 argv>" --pin 9e97cad5…`: exit 0, all three**
  ([`checkargs_x76_r1_s7381.txt`](checkargs_x76_r1_s7381.txt), `…s7382`, `…s7383`; the argvs are
  [`argv_x76_r1_s7381.txt`](argv_x76_r1_s7381.txt) and its two siblings).
- **`python -m main.launcher --dry-run …`: exit 3, all three** ([`dryrun_x76_r1_s7381.txt`](dryrun_x76_r1_s7381.txt)
  and siblings), stopping at exactly the registering shell's own two refusals (the hidden card; nice 19). Each
  resolves: role `FORK of …/rb_x74_swapdose_s737N`; run dir `…/rb_x76_swapdose_s738N [would be created]`; pin
  `9e97cad5…` (source: `pin_commit`); 74 unset flags inherited from the PARENT's record, among them **`ent_coef 0.0`
  (production: 0.05)**, **`magnet_kl_coef 0.05` (inherited; production: 0.0)**, `n_epochs` 10, K9(b) `warn`,
  `checkpoint_every_steps` 1,000,000; **`trunk_precision 'fp32' (TYPED)`**; `--steps 480,000,170 vs checkpoint at
  460,088,622 (sidecar) → +19,911,548` (lineage 1); `fork arch: compatible`; `gpu health: OK`; restarts every 24 h;
  disk 33.08 GiB free against **13.88 GiB REQUIRED**.
- **The restart form** cannot be dry-run on a run that does not exist. Its shape was run against the banked
  `rb_x74_swapdose_s7371`
  ([`dryrun_restart_form_on_banked_x74_s7371.txt`](dryrun_restart_form_on_banked_x74_s7371.txt); a dry run creates
  nothing, and X76 never launches this form on an X74 run): role `RESTART of …`, the same pin, `ent_coef 0.0`,
  `magnet_kl_coef 0.05`, trunk fp32, **13.14 GiB REQUIRED**.
- **The crash-resume form** (a restart whose `--model` is a periodic checkpoint) was run the same way against the
  banked `rb_x74_swapdose_s7372` and its `checkpoints/checkpoint_460000212_steps.zip`
  ([`dryrun_crash_resume_form_on_banked_x74_s7372.txt`](dryrun_crash_resume_form_on_banked_x74_s7372.txt)): role
  `RESTART of …`, `--steps 480,000,170 vs checkpoint at 460,000,212 (sidecar)`, 13.14 GiB REQUIRED, the same two
  refusals and no other.

**What X72's and X74's launches already exercised on the card at this pin** (so not UNVERIFIED here): a magnet
start from a final's sidecar on a fork; a same-run restart loading the run's own final; a restart from a periodic
checkpoint (X74's lineage 7371, from `checkpoint_388000208_steps.zip`); twelve fp32 launches (eleven of +20M and
lineage 7371's last 12M of round 1) with every startup gate and canary passing; the entropy floor's reader on a
live run.

**UNVERIFIED, each with the check that covers it:**

1. **The dry run from a nice-0 shell with the card visible** (no lease in this session): GO condition G3.
2. **The fp32 gates past 460M.** X74 measured the fp32 canary's statistics at 388M with about 150× of headroom and
   passed twelve launches to 460M; nothing has run past that. Each launch's own startup gate is the check, and a
   FATAL is §11's `LINEAGE-HELD`.
3. **A fork whose parent ran two precisions** (lineage 7371's record holds a bf16 segment to 388M). `checkargs` and
   the dry run resolve the parent's record as fp32; the first launch's banner and guards are the check.
4. **The rate across the fork**: `fork_lr None (untyped default)`; the fork's first learning rate against the
   parent's last is REPORTED (§9), with no bar, as in X72 and X74.

### 4.3 What every START must show (the chain's banner check; CE-3d's, X72's and X74's, verbatim)

```json
{"expect": "beside the entropy bonus (ent_coef 0; the KL's own entropy part adds 0.05 to that weight)",
 "void": ["ent_coef   | 0.05 ", "ent_coef   | 0.1 ", "ent_coef   | 0.0125 ", "[ModelVersion] FATAL"],
 "within_min": 30}
```

It is checked after EVERY start of the training process (the launch, and any crash or interval restart): a start
that came up without the magnet, or with an entropy bonus, is stopped by the chain and is VOID.

### 4.4 The GO conditions (the orchestrator's, with the Training session)

| | condition |
|---|---|
| G1 | X75's chain has written its end line (`X75 WINDOW COMPLETE`; a chain that ended in a HOLD has none, and X76 then waits for the orchestrator's ruling on it), the card is empty, and the launching session holds the GPU lease |
| G2 | the three parents hash to §2's sha256, in the run dirs and in X74's round-4 archive copies |
| G3 | the launcher's dry run of the next launch exits 0 with the card visible from a nice-0 shell, and prints the role, pin, `ent_coef 0.0`, `magnet_kl_coef 0.05` and `trunk_precision 'fp32' (TYPED)` of §4.2 |
| G4 | free disk ≥ that dry run's REQUIRED figure before every launch, and ≥ REQUIRED + 5.0 GiB before the FIRST launch of every round (§13). Short ⇒ HOLD; the chain deletes nothing |
| G5 | the play checkout at `333a73dd` (§5) and the off-main pin tag `ce3d-pin-9e97cad5` exist and verify |
| G6 | the round tools `python -m main.x76.finals` / `cross` / `floor` and the window chain accept X76's lineages and are checked (§15, §16): the chain's `--check` shows no FAIL and its fixtures pass |
| G7 | the GO marker names a commit that carries this file unchanged since the registration, or a dated amendment |

## 5. The look's cross (the meter of the stop rule)

X72's §5, with X76's files and one change: the columns are the finals of TWO rounds before. After round k
(k = 2, 4, 6, 8), once the three round-k finals pass §11 and are archived:

- **rows** = the three round-k finals; **columns** = the three round-(k-2) finals (round 0 = X74's round-4
  archive copies at §2's sha256); every row against every column, **9 cells × 4,000 mirrored pairs = 72,000
  games**.
- **Protocol: X70's deciding cross, unchanged**, as X72 and X74 played it: each file's network, both sides greedy,
  batches of 500 pairs, schedule seed 0, the players' eval team builder (no panel), `--oracle-reveal-mode off`,
  purpose `ab`, label `x76_swap_dose`, family `x76_round_h2h`, request `x76_r<k>`.
- **Play pin `333a73ddda7829b9ccdf9e17ef04624eb40edeba`**, X72's and X74's (the checkout
  `/home/goodlad/dev/gen3ai-reads/ce3d_play_333a73dd` read-only if it verifies, else a fresh detached one).
- **Venue: the card**, ≈ 0.53 GPU-h (X74's four crosses took 26, 32, 32 and 33 minutes). One venue a cross.
- **`INCONCLUSIVE`** iff any cell is missing, not `OK`, or holds other than exactly 4,000 completed pairs after the
  driver's resume. Then no statistic is computed and the chain HOLDs.
- **One look a cross.** A cross is played once; no top-up, no replay. A cross whose play was cut by a fault of the
  box is RESUMED in the same work dir (the driver completes the missing cells; the pairs are fixed by the
  schedule seed): that is the same look.

## 6. The stop rule ([`x76_rule.py`](x76_rule.py); self-check [`selfcheck.log`](selfcheck.log))

### 6.1 The statistic and the class: X72's, unchanged

D = mean of the nine `h` − 50. SE = √(0.3125 / 9) pp. The **90 % interval is D ± 0.3065 pp** (fixed finals: game
noise is its only noise). **`GAIN`** iff its lower end > 0; **`LOSS`** iff its upper end < 0; **`FLAT`**
otherwise. **Rule 8:** an end within 1e-9 pp of 0 fires nothing (the class is `FLAT`) and is recorded.

`x76_rule.py` restates X72's functions and its self-check RUNS X72's frozen `x72_rule.py` beside them on eighteen
matrices and nine floor inputs, requiring equal output; it reproduces X72's banked round-1 class and interval and
X74's rounds 3 and 4 from their recorded D.

### 6.2 What the interval claims

X72's §6.2 holds word for word: the interval is about six files, and makes no claim about the recipe. X70's
`rect_stat` interval, which treats the lineages as a sample of forks, is REPORTED beside every class and never
decides. In X74's four rounds that interval was [+0.39, +2.21], [+0.75, +2.21], [−0.06, +1.48] and
[−0.50, +2.11]: two to four times wider, and the last two hold zero.

### 6.3 The next action (a pure function; `x76_rule.next_action`)

| after round k | action | arm label | the round that is READ |
|---|---|---|---|
| the entropy floor fired in round k (§7) | STOP; no cross is played after it | `ENT-FLOOR` | k − 1 |
| k odd | CONTINUE to round k + 1 (no cross exists; `x76_rule.py after-round k`) | — | — |
| k even, cross `INCONCLUSIVE` | HOLD: nothing is launched, the orchestrator rules | — | — |
| k even, `LOSS` | STOP | `DOSE-HARM` | k − 2 |
| k even, `FLAT` | STOP | `PLATEAU-AT-REACH` | k |
| k even, `GAIN`, k < 8 | CONTINUE to round k + 1 | — | — |
| `GAIN`, k = 8 | STOP | `NOT-AT-PLATEAU-AT-CAP` | 8 |

**A read round below 4 plays no Kakuna game and no probe under this registration** (§8.6 limit 4): a `LOSS` or a
`FLAT` at the first look, a `LOSS` at the second, or the floor before round 5. X74's verdict and nomination then
stand. The cap is eight rounds because that is the dose at which the Kakuna contrast about X76's own rounds
reaches the half-width X74's pooled trend had (§8.4); it is a bound on the price, not a claim that 160M suffices.

### 6.4 Operating characteristics ([`power.log`](power.log): `x76_rule.py simulate`, 50,000 reps, seed 20261212)

X72's chain model, unchanged, at its three spreads of fork luck (sig_L / sig_F = a lineage's persistent offset /
one look's fresh fork-to-fork SD, in pp). X72's and X74's crosses showed row means spreading with an SD of 0.4 to
1.0 pp, so the third column is not a remote case:

| true gain by round (pp per 20M) | P(`PLATEAU-AT-REACH`) at 0 / 0.3, 0.5 / 0.5, 0 / 1.0 | P(`DOSE-HARM`) | P(cap) | P(a Kakuna read) | mean rounds | mean training GPU-h |
|---|---|---|---|---|---|---|
| none | 0.80 / 0.63 / 0.40 | 0.20 / 0.37 / 0.60 | 0.00 / 0.00 / 0.00 | 0.11 / 0.14 / 0.16 | 2.3 / 2.5 / 2.9 | 36.7 / 40.0 / 45.0 |
| +0.75 every round (X74's last two, held) | 0.00 / 0.01 / 0.23 | 0.00 / 0.00 / 0.06 | 1.00 / 0.99 / 0.71 | 1.00 / 1.00 / 0.91 | 8.0 / 8.0 / 7.1 | 126.4 / 125.7 / 112.1 |
| +0.5 every round | 0.04 / 0.22 / 0.47 | 0.00 / 0.01 / 0.20 | 0.96 / 0.78 / 0.34 | 0.99 / 0.94 / 0.74 | 7.9 / 7.3 / 5.7 | 124.4 / 115.5 / 90.0 |
| +0.7, 0.6, 0.5, 0.45, 0.4, 0.35, 0.3, 0.3 (a slow fade) | 0.24 / 0.43 / 0.51 | 0.00 / 0.03 / 0.27 | 0.76 / 0.54 / 0.22 | 1.00 / 0.99 / 0.82 | 7.8 / 7.3 / 6.0 | 123.1 / 115.7 / 94.0 |
| +0.6, 0.4, 0.2, then nothing | 0.86 / 0.71 / 0.48 | 0.14 / 0.29 / 0.52 | 0.00 / 0.00 / 0.01 | 0.94 / 0.81 / 0.54 | 4.7 / 4.7 / 4.3 | 74.9 / 74.2 / 67.9 |
| +0.7, 0.7, then nothing | 0.80 / 0.63 / 0.43 | 0.20 / 0.37 / 0.57 | 0.00 / 0.00 / 0.00 | 0.85 / 0.75 / 0.56 | 4.3 / 4.5 / 4.5 | 68.3 / 71.4 / 70.9 |
| +0.7 for four rounds, then harm (−1 a round) | 0.00 / 0.01 / 0.16 | 1.00 / 0.99 / 0.84 | 0.00 / 0.00 / 0.00 | 1.00 / 0.99 / 0.88 | 6.0 / 6.0 / 5.4 | 94.8 / 94.1 / 85.8 |
| harm at once (−1 every round) | 0.00 / 0.00 / 0.02 | 1.00 / 1.00 / 0.98 | 0.00 / 0.00 / 0.00 | 0.00 / 0.00 / 0.00 | 2.0 / 2.0 / 2.0 | 31.6 / 31.6 / 31.7 |

**Read plainly:** if the lineages keep gaining half a point or more per 20M, the chain runs all eight rounds
three to ten times in ten, depending on fork luck; if the gain has ended, it stops at the first look (40M,
≈ 32 GPU-h) 64 to 85 % of the time, and when forks differ by a point it calls that stop `DOSE-HARM` more often
than `PLATEAU-AT-REACH` (a false `DOSE-HARM` costs the Kakuna read, never a wrong nomination). A plateau two looks
in is seen at the look after it, so the chain trains 40M past the last real gain.

## 7. The entropy floor

X72's §7 and its Amendment 1 item 3, unchanged in number, statistic and marks:

- **The floor: 0.5 × the lowest banked CE-3d swap end entropy = 0.24188438802957535 nats**, read by
  `x76_rule.floor_nats` from CE-3d's banked `record/diag9_ce3d.json`, never retyped. A judgment, not a measured
  cliff: no banked run of this family has read a statistic below 0.356 nats.
- **The statistic:** the mean of a run's last 20 points of −`train/entropy_loss` at or before a MARK; at a
  launch's last step, where two update rows share a step, the LATER-written row is kept. Fewer than 20 points is
  NOT-READY: a HOLD at that mark, never a pass.
- **The marks:** for each lineage in each round, round start + 5M, + 10M, + 15M (round start = the previous
  target; 460,000,170 in round 1) and the round's end (the first entropy point at or past the target, after the
  launch has exited). The chain evaluates each mark within 30 min of the run passing it; a mark passed while the
  chain was down is evaluated when it is re-armed, and the lateness is disclosed.
- **It FIRES** iff any lineage's statistic at any mark is below the floor by more than 1e-9 nats
  (`x76_rule.py floor <e1> [<e2> <e3>]`); a value within 1e-9 fires nothing and is recorded (rule 8).
- **On firing:** the chain stops the run it started (SIGTERM to its own launcher's PID, the Training Run SOP §4
  procedure), launches nothing further, and the arm STOPs with `ENT-FLOOR` (`x76_rule.py floor-stop k`); the round
  before is the one read.
- **Expectation, not a bar:** the lineages' round-end statistics fell from ≈ 0.38 nats (380M) to ≈ 0.36 (460M)
  over X74's 80M; at that pace they stay above 0.32 through 620M. A GUESS.

## 8. The decisive read: the new dose, against Kakuna, on unfamiliar teams

### 8.1 What is played ([`read_spec_kakuna.json`](read_spec_kakuna.json), sha256 `9d56879afede7028a38333bdf0b43fb5a62a71785c3ac7ed042ffd4bcd9534c7`, written by [`make_spec.py`](make_spec.py))

`python -m main.reads` ([`../../../tools/reads.md`](../../../tools/reads.md)), read `x76_kakuna_2026-12-12`, rule
`b1_kakuna`, opponent `metamon:Kakuna`.

| arm | step | finals | ref |
|---|---|---|---|
| `lo1` | 440M | X74's three round-3 finals | `pinned`: X74's archive copies at the sha256 of their `finals.json` (each re-hashed at the registration) |
| `lo2` | 460M | X74's three round-4 finals, the nominated networks | `pinned`: §2's sha256 |
| `hi1` | 460M + 20M × (K − 1) | X76's three finals of round K − 1 | `final` refs on three read SLOTS `prev_s738N` (§8.2) |
| `hi2` | 460M + 20M × K | X76's three finals of the read round K | `final` refs on three read SLOTS `end_s738N` (§8.2) |

Panels `forum72`, `heldout72_hpfix`, `p72`; **unit seeds 180–239**: fresh deals at this pin and on these panels
(X72's read played 0–59, X74's 60–119, X75's 120–179), so every cell is unseen, the six X74 files' included; 1,200
games a final a panel; **12 finals, 43,200 games**, CPU only. `min_games_frac` 0.95; `allow_partial_at_stop`
false (X76 registers no stop and never records a partial read); bootstrap 10,000 draws, seed 20261212 (reported).
**Pin `15136b61634b667bb9da5ccc6647ff9265238829`**, the read pin of X72, X74 and X75, at which X74's files of this
training pin and precision played; engine E6 is expected and a group spanning two engines is the rule's own
`INCONCLUSIVE`.

**One spec serves every read round**, because the two new arms are named by their place relative to the read
round and not by a step. `check-spec` exits 0 on it from the registering worktree
([`check_spec.txt`](check_spec.txt)). **UNVERIFIED:** `check-spec` from the clean checkout at the pin (the
read-only checkouts were not touched for this registration); it is run before `plan`.

**ONE state**, `/home/goodlad/gen3ai_archive/x76_kakuna_2026-12-12/state`, ONE group `kakuna`, played from a clean
detached checkout at the pin (`/home/goodlad/dev/gen3ai-reads/x72_kakuna_15136b61` if it verifies: `rev-parse` and
a clean tree, both true at the registration; else a fresh one). `b1_kakuna` imports no banked cell.

**When it plays.** The six `lo` files (21,600 games) do not depend on X76. They may play from the moment the
chain has written `X76W: BANKED KAKUNA CELLS MAY START`, which it writes at the first decision after which a read
is certain to follow (a CONTINUE at round 4 or later, or a STOP whose read round is 4 or more;
`kakuna_cells_may_start` in the rule's output); not before. **X75's read has the lanes first**: no X76 unit is
planned before X75's record exists. The six slot files (21,600 games) play into the same state once their slots
are filled. **One look:** no win field of the state is read (no `assemble`, `record` or `decide`, and no unit's
result) until every unit of all twelve finals is counted, or exhausted after a resume; only `status` is read
meanwhile. **If the chain is abandoned** at a pause or an unresolved HOLD after cells have been played, a dated
amendment names the read round, or that there is none, before any win field is read.

### 8.2 The one planned amendment

The slot refs are `final` refs on `/home/goodlad/gen3ai_archive/x76_swap_dose/kakuna_slots/prev_s738N/` and
`…/end_s738N/` (N = 1, 2, 3), `min_step` 520,000,170 (`prev`: round 3's target) and 540,000,170 (`end`: round
4's), `quiet_s` 300, and the `done_marker` line `X76 KAKUNA SLOTS VERIFIED` in `…/kakuna_slots/SLOTS_VERIFIED`.
Until the marker holds the line the six slot files are WAITING and none of their units is planned (X72's
Amendment 3 and X74's Amendment 2 executed this mechanism).

After the arm STOPs with a read round K ≥ 4 and BEFORE any slot game, a dated amendment (appended to this file)
records the arm label, K, and the six (archive path, sha256) of rounds K − 1 and K, from each archive copy's
`finals.json`; the same six are committed beside it as `slots_K<K>.json`:
`{"read_round": K, "slots": {"prev_s7381": "<sha256 of final_model.zip>", …, "end_s7383": "…"}}`. Each slot then
receives `final_model.zip`, `model_config.json` and `metadata.json` copied from its archive copy and is hashed
equal to it; the amendment is committed after the end line of every chain that checks this directory; only then
is the marker line written (as `X76 KAKUNA SLOTS VERIFIED round=<K> amendment=<its commit>`). The spec is not
edited. **The check of the played slot files against the amendment is automatic:** `x76_rule.py verdict` refuses
(exit 3, a HOLD, never a read) unless every slot model in the record carries the sha256 of `slots_K<K>.json` AND
a recorded step inside its round's window (`prev_*`: [target(K − 1), + 20M); `end_*`: [target(K), + 20M)). It
takes K from that file and checks it against the files that were played, so a slots file that names the wrong
read round, or a swapped `prev` / `end` pair, is refused; the self-check holds both.

**The amendment changes nothing else**: no arm, panel, seed, count, contrast, level, class, bar or pin. It is
written knowing the in-house crosses and blind to every Kakuna game of this read.

### 8.3 The statistic, the classes and the label

**The deciding contrast is `late_U`** = (`hi1` + `hi2`) − (`lo1` + `lo2`), coefficients +1, +1, −1, −1, on F, H
and P at equal weight. Its two blocks of six files are centred at 460M + 20M × (K − ½) and at 450M, so they lie
**20M × K apart**: psi is twice the mean gain over that dose, and

**pp per 80M = psi × 2 / K** (`x76_rule.per_80m`: K = 4 → psi × 0.5, K = 8 → psi × 0.25).

That is a change of unit and cannot change a class (the self-check holds that a line of r pp per 80M through the
four arms reads exactly r at every K from 4 to 8, and that the spec's coefficients are these). The class is
`b1_kakuna`'s own, from its analytic two-way (run and team) interval at level 0.90, the seed variance pooled
within arms on 8 df: **`POSITIVE`** iff the lower end > 0; **`NEGATIVE`** iff the upper end < 0; **`SPANS-ZERO`**
otherwise; an end within 0.005 pp of 0 is AT-BOUNDARY and takes `SPANS-ZERO` (the rule's rule 8).

**The label** (`python x76_rule.py verdict <the read's record.json> <the probe's class> slots_K<K>.json`; the
probe's class is the literal `NOT-READ` while the probe has no verdict). The command takes `late_U`'s class and
interval ends and `step_U`'s class from the record itself, in the rule's own units, and K from the amendment's
slots file, checked against the steps of the slot files the record played; it refuses a record of another read,
rule or spec:

| label | iff |
|---|---|
| **`DOSE-PAYS`** | `late_U` is `POSITIVE`, wherever its upper end lies |
| **`DOSE-HURTS`** | it is `NEGATIVE` |
| **`DOSE-BELOW-BAR`** | it is `SPANS-ZERO` and its upper end, in pp per 80M, is below **+1.25** by more than 0.005 |
| **`DOSE-UNRESOLVED`** | it is `SPANS-ZERO` and its upper end is at or above that; an upper end within 0.005 pp per 80M of the bar is AT-BOUNDARY, takes `DOSE-UNRESOLVED` and is recorded (rule 8) |

**Why +1.25 pp per 80M is the bar.** It is X74's bar at X76's price, rounded up. X74 set +1 pp per 80M when 80M
on three lineages cost ≈ 51.6 GPU-h under bf16 (≈ 53.2 with its crosses), as "under a tenth of the swap's
first-round rate per GPU-h: below that, the card is better spent screening". Under fp32 the same 80M costs
≈ 63.2 GPU-h of training (≈ 64.3 with its two crosses): the same pp per GPU-h is +1.21 to +1.22 pp per 80M, and
the bar is set at the next quarter point above it. A judgment about price, stated before any game; it is not a
claim that smaller gains are worthless.

**A final with fewer than 95 % of a panel's 1,200 games counted (or more than 1,200)** ⇒ the rule's own
`INCONCLUSIVE`, with its reasons; nothing is classed and there is no label.

**REPORTED, never deciding:** **`step_U`** = `hi2` − `lo2` (the read finals against the nominated finals; its
class gates the nomination, §12); `hi_U` = `hi2` − `hi1` (X76's last round alone); `lo_U` = `lo2` − `lo1` (X74's
round 4 alone, on deals it did not play); `late_F`, `late_H`, `late_P`; each arm's mean on U and by panel; both
bootstraps.

### 8.4 Power ([`kakuna_power.log`](kakuna_power.log): [`kakuna_power.py`](kakuna_power.py), through the rule's own `contrast` / `classify` and this file's `kakuna_verdict`; 600 simulated reads a cell)

BOUNDARY-1's ASSUMED team model (our-team SD 10 pp, their-team SD 9 pp, team-by-arm interaction 5 pp), the three
lineages persisting across arms, a response linear in dose at a true rate r (pp per 80M):

| read round K | lineage SD / final SD (pp) | median half-width (pp per 80M) | false `POSITIVE` at r = 0 | P(`DOSE-PAYS`) at +0.5 | +1 | +1.25 | +1.57 | +2 | P(`DOSE-BELOW-BAR`) at r = 0 | at +0.5 |
|---|---|---|---|---|---|---|---|---|---|---|
| **8** | 0 / 0 | 0.68 | 0.01 | 0.29 | 0.89 | 0.97 | 1.00 | 1.00 | 0.96 | 0.56 |
| | 0 / 0.5 | 0.68 | 0.02 | 0.28 | 0.85 | 0.94 | 0.99 | 1.00 | 0.94 | 0.57 |
| | 0.5 / 0.5 | 0.69 | 0.02 | 0.27 | 0.83 | 0.95 | 1.00 | 1.00 | 0.93 | 0.55 |
| | 0 / 1.0 | 0.71 | 0.04 | 0.29 | 0.72 | 0.89 | 0.98 | 1.00 | 0.85 | 0.53 |
| | 0 / 1.5 | 0.87 | 0.05 | 0.23 | 0.57 | 0.74 | 0.90 | 0.98 | 0.68 | 0.36 |
| 6 | 0 / 0.5 | 0.91 | 0.02 | 0.14 | 0.56 | 0.79 | 0.93 | 1.00 | 0.75 | 0.35 |
| | 0 / 1.0 | 0.94 | 0.03 | 0.22 | 0.52 | 0.69 | 0.84 | 0.97 | 0.69 | 0.31 |
| 4 | 0 / 0.5 | 1.36 | 0.03 | 0.10 | 0.35 | 0.42 | 0.64 | 0.83 | 0.39 | 0.16 |
| | 0 / 1.0 | 1.41 | 0.04 | 0.13 | 0.27 | 0.37 | 0.56 | 0.73 | 0.32 | 0.18 |

**Every rate in this table is for a FIXED read round, unconditional on the in-house looks that choose it**
(§8.6 limit 9). Coverage of the true value is 0.95–0.99 at a final SD up to 0.5 pp, 0.90–0.94 at 1 pp and
0.88–0.90 at 1.5 pp, where the interval under-covers its nominal 0.90. With no team-by-arm interaction the K = 8
rows read 0.66–0.69 pp and 0.91 / 0.76 at +1. **Which row is the central case is not known.** In X74's read the
three finals of an arm spread on U with an SD of 0.62, 0.66, 0.96, 0.63 and 0.63 pp in its five older arms, where
game noise alone is 0.83 pp at 3,600 games a final, and of **1.42 pp in its 460M arm** (0.546, 0.524, 0.519),
which is X76's `lo2` and its parents: lineage 1 pulled ahead between 380M and 460M, the accumulating offset of
§8.6 limit 3. So the rows at a final SD of 1.0 and 1.5 pp are not remote.

**Read plainly. At the cap (K = 8), the read resolves +1.25 pp per 80M 89 to 97 % of the time at a final SD up to
1 pp and 74 % at 1.5 pp; X74's own rate, +1.57, 98 to 100 % and 90 %; +1 pp 72 to 89 % and 57 %; it does not
resolve +0.5. With no dose effect it reads `DOSE-BELOW-BAR` 85 to 96 % of the time (68 % at 1.5 pp) and
`DOSE-PAYS` or `DOSE-HURTS` 1 to 5 % each. A chain that stops at round 6 sees +1.57 pp 84 to 93 % of the time; one
that stops at round 4 only 56 to 64 %, and closes the line on a true zero only a third of the time** (rounds 6
and 4 were simulated at a final SD of 0.5 and 1 pp only). Each cell is
600 simulated reads, so a rate carries a Monte-Carlo SE of up to 0.02. Below round 4 the half-width is above
1.8 pp per 80M (it scales as 1 / K), which is why no game is played there.

### 8.5 Price

| rate | provenance | 43,200 games |
|---|---|---|
| 144 games a lane-h | BOUNDARY-1's PREREG §12, the registered price | **300 lane-h** |
| ≈ 1,012 games an hour of wall on three lanes | the 11-16 to 11-18 read: 33,600 games in 33.2 h | **≈ 43 h of wall**: ≈ 21 h for the six `lo` files, beside rounds 5 and 6, and ≈ 21 h for the six slot files after the STOP |

At most three units at once, each its own short-lane heavy-slot job under `mem_cap.sh` at nice 19 on the agent
cores (rule 5b). Play a read one cell at a time on a lane: on 12-05 three concurrent probe-style lanes ran more
than six times slower a cell (ledger 2026-12-05). The orchestrator may hold the lane (`python -m main.reads hold`)
for a read it ranks higher; none of that is a rule, the games and their counting are the same.

### 8.6 Limits of the read

1. **`late_U` holds a trace of X74's round 4.** If X74's round 4 gained g on Kakuna and X76's rounds add nothing,
   `lo1` sits g below the other three arms and `late_U` reads 2g / K pp per 80M: at X74's rate (g ≈ 0.4 pp) that
   is +0.1 at K = 8 and +0.2 at K = 4, and the read then says `DOSE-PAYS` 3 to 4 % of the time, 6 to 7 % at
   twice that g (`kakuna_power.log`, parts 5 and 6). It is the price of anchoring on six files instead of three (a third
   narrower interval); `step_U` and `hi_U` are the contrasts with no X74 dose in them, and with three finals a
   side they see a true +2 pp only two times in five.
2. **A difference of two blocks is the registered summary, not a claim about the shape.** The four arm means are
   reported; a response that saturates between the blocks reads as its average rate.
3. **The three lineages are not independent runs across arms**: lineage i's four finals are successive
   checkpoints of one run. A PERSISTENT lineage offset cancels in the contrast while the rule's pooled within-arm
   variance still holds it, so there the interval errs wide. An offset that ACCUMULATES with dose does not cancel
   and the simulation does not model it, so there the interval errs narrow. The registered sentence is therefore
   about THESE three lineages; it is not a claim about a fresh lineage of the recipe.
4. **When the read round is below 4, no Kakuna game and no probe is played under X76**, and no cell of this read
   exists (§8.1). X74's verdict stands as it is.
5. **P's team SDs are ASSUMED** in §8.4, as in X72 and X74; the model's interaction term is BOUNDARY-1's
   assumption.
6. **The read finals play at the read pin's game and observation, not their training pin's**, as X72's and X74's
   did. That an X76 archive copy loads at the read pin is expected (X74's fp32 copies of the same training pin
   did) and UNVERIFIED until the first slot unit plays; a refusal is a HOLD, and a read at another pin is a new
   amendment that replays all 43,200 games there.
7. **Levels are not comparable across deal sets** (X74's 380M finals read 0.523 on X72's deals and 0.513 on
   X74's): the arms' levels here are not set beside X74's.
8. One opponent, three panels, 216 teams, three lineages of one parent, one precision.
9. **The in-house looks choose the files of the read, and that selection is not in §8.4's rates.** Every Kakuna
   read needs a `GAIN` at the first look, whose columns are the `lo2` files; a `FLAT` at round K keeps the flat
   round as `hi2`; a `LOSS` drops the two rounds that looked worst; an `ENT-FLOOR` stop can make K odd (5 or 7),
   and then `hi2` was never a row of any cross. The Kakuna games are independent of the crosses' games, so the
   read is unbiased about THE FILES IT PLAYS; it is the reading of `late_U` as a dose rate that is selected.
   [`selection_bias.log`](selection_bias.log) ([`selection_bias.py`](selection_bias.py), the chain model of §6.4,
   in-house units): **with no real gain, a read happens 11 to 16 % of the time (up to 23 % if luck accumulates),
   mostly at K = 4, and the fork luck inside `late_U` at K = 4 then averages +0.1 to +0.5 pp per 80M when a file's
   luck is drawn fresh each round and +0.3 to +1.0 when it accumulates**; a chain that truly gains and reaches the cap carries 0.0 to +0.1 (up to
   +0.5 with accumulating luck of 1 pp a round), and one that truly gains but stops early on a `FLAT` is mostly
   selected DOWN (to −0.8). How much of in-house fork luck shows against Kakuna is not measured (X74's Kakuna trend
   was about 0.7 of its in-house gain over the same dose: a description). So a `DOSE-PAYS` at K = 4 after weak
   looks is the label most exposed to it, and is quoted with its look's D beside it.

## 9. REPORTED (decides nothing)

- **Three end crosses on the card**, X70's protocol, at the play pin, once each after the STOP, when the read
  round K is ≥ 4: the read finals × X74's round-4 finals, 9 cells × 4,000 pairs (X76's whole in-house gain); × the
  three banked swap finals, 9 cells × 4,000 pairs; × the eight C0 finals, 24 cells × 1,000 pairs.
  ≈ 0.53 + 0.53 + 0.36 GPU-h. X70's `rect_stat` interval, no class.
- **The lineages-as-a-sample interval** of every look's cross (§6.2).
- **Per lineage per round:** the entropy at every mark, the learning rate's median, its changes and its first
  value against the previous round's last, `train/approx_kl`, `train/magnet_kl`, `magnet/refreshes`, `time/fps`;
  the file and step each start loaded; every start of the training process and its kind.
- **Label `LR-MOVED`** (X70's bounds): a lineage whose round `lr_median` is below 0.0000905 or above 0.0001105.
  Every X72 and X74 lineage-round carried it; it never changes a class.
- **The four arm means on U and by panel**, and the read finals' own rate on U against Kakuna: descriptions, no
  class, in the record. The rule computes no interval for a single arm, so a doc that quotes an arm mean quotes it
  beside a contrast's team-clustered interval (`../../README.md`'s rule), never alone. Goal (b)'s level is not read
  here.
- **`lo_U` beside X74's banked arms**: the same six files on two disjoint sets of deals.

## 10. The exploitability probe at the end

**What.** X71's design as X72 and X74 ran it, on ONE new target, tag `end2`: the read final of lineage 1 (seed
7381, the lowest, chosen now, by rule), when the read round K is ≥ 4. Two fresh responders, X71's seeds 7111 and
7112, runs `rb_x35_x71_end2_s7111` / `s7112`, at pin `9e97cad5`:

```
--model <T> --exploiter <T> --no-self-play --trainee-teams <X71's five offense teams>
--fork-lr 5.6e-05 --fork-lr-freeze --behaviour-check warn --steps <T's step + 5,000,000>
--checkpoint-every-steps 1000000 --device cuda --ent-coef 0.05 --magnet-kl-coef 0 --seed <7111|7112>
```

T is the archive copy. No trunk precision is typed: a fork keeps its parent's, so the responders train under
fp32, as X74's did and the five older targets' did not (disclosed). Read: X71's reader regime at X71's play commit
`62c4fe05` (the Rust eval core on CPU, greedy against greedy, seed 20261020; the target against itself 8,000
games, each responder's final against the target 4,000: 16,000 games). L = the responders' mean rate against the
target − the target's own rate against itself. **D = L(`end2`) − L(`c0`)**, with X71's twelve banked cells, X72's
three and X74's three reused and never re-played; the responder variance is pooled over the SEVEN targets,
multiplier t(0.975, 7) = 2.365 (95 %, as X71's). Classes, X71's: `MORE-EXPLOITABLE` (lower end > +0.05 pp),
`LESS-EXPLOITABLE` (upper end < −0.05 pp), `NOT-MORE-BY-BAR` (upper end < +5 − 0.05 pp), `UNRESOLVED`,
`INCONCLUSIVE`; rule 8 at 0.05 pp. Also reported, no class: L(`end2`) − L(`end`), against X74's target.

**Power** ([`probe_power.log`](probe_power.log): X71's own `simulate` at seven targets, 20,000 reads a row):

| responder spread | half-width | true D 0 → `NOT-MORE-BY-BAR` | true D +5 → `MORE-EXPLOITABLE` | true D +2.5 → `UNRESOLVED` |
|---|---|---|---|---|
| 0 | 2.63 pp | 0.969 | 0.973 | 0.209 |
| 1 pp | 3.41 pp | 0.802 | 0.816 | 0.475 |
| 2 pp | 5.19 pp | 0.435 | 0.450 | 0.726 |

**Its role: a registered VETO on the nomination, never on a class or a label.** `MORE-EXPLOITABLE`, or a probe
that is `INCONCLUSIVE` or not read, keeps the nomination with X74's finals (§12). Why it is run: X76 trains the
policy to a lower entropy than any banked final. One final, one responder recipe, 5M: a pass is "not a clean
bill".

**Price:** ≈ 2 GPU-h (X74's two fp32 responders); 14.45 GiB of free disk REQUIRED for each responder's launch at
X74's (UNVERIFIED today: each responder's own dry run is the check); ≈ 1.6 lane-h of CPU.

## 11. VOID guards, HOLDs, crash restarts, the numerics gates

**(a) VOID** (any one ⇒ that launch, and with it the lineage's round, is VOID; X74 §11's list with its
Amendment 1 item 3):

- not finished: rc 0, `Last step` ≥ the round's target, `final_model.zip`, the newest checkpoint within 98,304
  steps of it;
- K9(b) not PASS over the round's own rows (ceilings 1e-3 max, 1e-4 p99; the lineages run `--behaviour-check
  warn`, so violation files alone are not a VOID);
- the launcher log names another pin than `9e97cad5`;
- the wrong parent: round 1, the GO dry run's role line, `metadata.json`'s lineage (`fork_parent.sha256` = §2's)
  and `python -m main.sidecar_audit`; rounds 2–8, a role other than RESTART of the lineage's own run, or a start
  that loaded another file than the run's own `final_model.zip`, its newest periodic checkpoint, or the file
  (c) names;
- round 1: the post-spawn pool-seed check fails;
- either half of the lever missing from the record: §4.3's banner; `ent_coef` 0.0 in `metadata.json` and its
  `cli_args`; `magnet_kl_coef` 0.05 with `magnet_refresh_steps` 2,000,000 in `model_config.json`;
  `final_model.magnet.pt` beside the final; `python -m main.dose` reading 10 epochs and an effective batch of
  65,536;
- a magnet that never refreshed: `python -m main.ops.tb_read <run> --tag magnet/refreshes` short of the nine
  refreshes a 20M round owes;
- **a recorded trunk precision other than fp32** in `model_config.json` / `metadata.json`.

**A VOID is a HOLD.** A round is archived, and a look is played, only with all three lineages. A relaunch of a
VOID launch from the lineage's previous archive copy, or dropping to two lineages, is a dated amendment written
before any cell of the next cross is played; the chain does neither by itself.

**(b) Also a HOLD, never resolved by the chain:** a lever-own FATAL on the first launch (it STOPS everything); a
launch failure that is not (c) or (d); disk short of the guard (§13); a cross `INCONCLUSIVE`; a floor mark that is
NOT-READY past its 30 minutes; a refusal by any tool's own record guard (a false refusal is a HOLD, never a wrong
read). **A PAGE that keeps training:** throughput below 1,000 steps/s in a launch's first hour (X74's eleven full
fp32 launches read 1,094 to 1,128 there).

**(c) A launch cut by a fault of the box is RESUMED, and the round stays valid.** This pre-registers the
orchestrator's rulings R1 to R3 of 2026-12-11 (the power loss under X75), so that no ruling file and no
hand-built copy of the chain is needed:

- When the chain is armed and finds a launch it had started with no end record, its launcher gone and no trainer
  on the card, it relaunches THAT launch with §4.1's crash-resume form from the file the run's `latest.txt`
  names, after checking it (the zip's CRC, its sidecar's step, its magnet sidecar, that it is the run's newest
  save) and recording its sha256; a checkpoint's sidecar carries no hash to compare with. That is a crash restart
  of a valid launch.
- (a)'s "loaded another file" guard accepts exactly that file for the relaunch's first start.
- The launch's row in `launches.tsv` is the resumed launcher alone; the dead launcher's seconds and the step
  range trained twice (from the checkpoint to the dead process's last logged step) are DISCLOSED in the chain's
  line and in the record. Both launches' TensorBoard rows are kept; a reader takes the resumed launch's.
- **HOLD, never a guess and never a deletion:** `latest.txt` is missing; the file it names is absent, fails a
  check or is not the newest save; its step is at or below the round's start (a round-1 fork that died before its
  first checkpoint).
- A launcher that is still alive when the chain is re-armed is ADOPTED: the chain waits on it and never starts a
  second trainer.

**(d) The numerics gates** (the lesson of X74's canary and of X75's sentinel). Under an fp32 trunk the canary
and the sentinel run the fp32 rule; no `--canary-shift-max` and no precision change is pre-ruled. With the
restart interval at 24 h a gate runs once a launch, at its start, and on a crash restart. **When a startup gate
refuses, or a `[CompileCanary] FATAL` / `[CompileSentinel] FATAL` ends lineage i's launch in round k:** the chain
writes `X76W: LINEAGE-HELD` with the FATAL's line, FINISHES round k's remaining launches of the other lineages
(the card stays busy while the orchestrator rules), then HOLDs before the archive step. It never archives,
crosses or starts round k + 1 with a lineage missing, and never changes a flag. The ruling is a dated amendment:
a relaunch of the held lineage from its newest checkpoint when the diagnosis shows a healthy model, or the rest
of X76 on two lineages (a 3 × 2 or 2 × 2 cross needs its own statistic, registered then). An interval restart
inside a launch should not occur; if one does, the chain records it, checks its banner and reports it as a
FINDING.

## 12. What each outcome licenses, and who decides

The verdict line carries the arm label (§6.3), the read round, the Kakuna label with `late_U` in pp per 80M and
its interval, `step_U`'s class, and the probe's class.

| Kakuna label | licenses | does not license |
|---|---|---|
| **`DOSE-PAYS`**, `step_U` not `NEGATIVE`, probe read and neither `MORE-EXPLOITABLE` nor `INCONCLUSIVE` | the sentence "on these three lineages, swap dose under an fp32 trunk from X74's last two rounds (440M, 460M) to <the two read rounds' steps> raises the Kakuna win rate on U, by <late_U> pp per 80M and its interval"; **`SUPERSEDE`**: NOMINATING the read finals to the orchestrator and the owner as the in-house baseline candidate IN PLACE OF X74's round-4 finals; on Kakuna grounds, registering a further continuation (the arm label must also allow it, below); registering a goal-(b) level read of the read finals | any change by itself (below); "X76's own rounds, as distinct from X74's round 4, are what paid" (§8.6 limit 1: the low block is centred at 450M); "the recipe beats production at matched dose"; "fp32 is the better precision"; anything about another lineage |
| **`DOSE-PAYS`**, with `step_U` `NEGATIVE` or the probe `MORE-EXPLOITABLE`, `INCONCLUSIVE` or not read | the sentence; on Kakuna grounds, registering a further continuation (the arm label must also allow it); **`KEEP`**: X74's round-4 finals stay the nominated candidate, and the reason is quoted beside it | the nomination of the read finals, until a registered follow-up |
| **`DOSE-BELOW-BAR`** | "on these lineages, swap dose past 460M buys less than +1.25 pp per 80M against Kakuna on U". **The dose line CLOSES on Kakuna grounds**: no further continuation of these lineages is registered for strength against Kakuna. `KEEP`. The read finals are reported to the owner as stronger in-house (the end crosses) and not shown stronger outside | "dose does nothing" (the interval may hold +1); a claim of harm; reading it back onto X74's `DOSE-PAYS`, which is about 300M to 460M; closing the swap as a lever |
| **`DOSE-UNRESOLVED`** | "not shown, and a rate of +1.25 pp per 80M is not excluded, at this read's reach (§8.4)". `KEEP`. A further continuation is registered only together with a sharper Kakuna meter | a nomination; "dose helps"; "dose does not help" |
| **`DOSE-HURTS`** | "on these lineages, swap dose past 460M LOWERS the Kakuna win rate on U while the in-house crosses read <their classes>". The dose line closes. `KEEP`. The in-house cross is shown not to track Kakuna on this line, a finding for goal 3 with its own entry | reading it back onto X74's trend |
| the read is the rule's own `INCONCLUSIVE` | no label. `KEEP`. Nothing is licensed and nothing closes; replaying units is a dated amendment written before any win field is read | any sentence about dose |
| no read (read round below 4) | the arm label alone: "40M more did not help these networks" (`PLATEAU-AT-REACH` or `DOSE-HARM` at the first look), "the gain ended between 500M and 540M" (`DOSE-HARM` at the second), or "the entropy floor stopped it" (`ENT-FLOOR`). X74's verdict and nomination stand | anything about Kakuna |

The arm label licenses, by itself: `NOT-AT-PLATEAU-AT-CAP` ⇒ the in-house climb has not ended at 620M; a further
continuation needs a new registration AND, on Kakuna grounds, the label above. `PLATEAU-AT-REACH` ⇒ "against
their own files of 40M earlier these networks gained less than the look can see (±0.31 pp)": the in-house plateau
of this line at this reach, and no further dose of this arm on in-house grounds, whatever the Kakuna label.
`DOSE-HARM` ⇒ the same closure. `ENT-FLOOR` ⇒ the floor and what lies under it become a question for a
registration of their own; after it the read round can be odd (5 or 7), and its finals were then never the rows of
a cross: a `SUPERSEDE` there rests on the Kakuna read and the probe alone, and says so.

**Adoption is not this registration's to grant.** A named baseline changes only by
`python -m main.baselines set <name> <run>/<file>.zip --reason "<ledger title>"`
([`../../../baselines.json`](../../../baselines.json)), and the production recipe only in code: both are the
orchestrator's proposal and **the owner's decision**. If the owner adopts X74's round-4 finals while X76 runs,
nothing here changes: `SUPERSEDE` is then a nomination against the adopted baseline. No X76 outcome moves a
recipe, a baseline or a default.

## 13. Disk: about two rounds fit today

The box had **33.0 GiB free** at the registration's dry runs (2026-12-12 17:50 PST), with X75's last leg still
training and its Kakuna read owed 21,600 more games (≈ 7 GiB at its state's measured 0.32 GiB per 1,000 games).

- **The launcher's guard:** 13.88 GiB free REQUIRED for a round-1 launch, 13.14 GiB for a restart (§4.2's dry
  runs). A floor on FREE disk; the launcher refuses below it.
- **What a launch leaves behind:** ≈ 2.1 GiB a lineage a round (MEASURED on X72 before the thinning of 12-07:
  8.4–8.5 GiB a run dir after four rounds, X74's PREREG §13), so ≈ 6.3 GiB a round, + 0.25 GiB of archive copies.
- **The Kakuna state:** ≈ 14.5 GiB for 43,200 games at X74's measured rate (22 GiB for 64,760), half of it from
  round 4's decision on.

| to launch all of | free disk needed at X76's start, nothing else writing | with X75's remaining cells (≈ 7 GiB) and X76's `lo` cells (≈ 7 GiB from round 5) beside it |
|---|---|---|
| round 1 | ≈ 18.9 GiB | ≈ 26 GiB |
| round 2 | ≈ 24.7 GiB | ≈ 32 GiB |
| round 3 | ≈ 31.2 GiB | ≈ 38 GiB |
| round 4 | ≈ 37.8 GiB | ≈ 45 GiB |
| round 6 | ≈ 50.9 GiB | ≈ 65 GiB |
| round 8 | ≈ 64.0 GiB | ≈ 78 GiB |
| the probe's two responders after it (14.45 GiB REQUIRED each, X74's figure) | ≈ 67 GiB | ≈ 81 GiB |
| everything, consumed by the end | ≈ 68 GiB: 52 of runs and archive copies, 14.5 of Kakuna state, 1.2 of responders | ≈ 75 GiB |

**Today's disk carries round 1 and, barely, round 2; round 3 only if X75's cells wait. Eight rounds need
≈ 45 to 48 GiB more than the box has.** The chain checks G4 before EVERY launch and before every round and, when it is short, **HOLDs:
freeing disk is a deletion, a deletion of run data is the owner's act, and the chain never thins, moves or
deletes anything to pass the guard.** What can be freed, cheapest first, none of it registered here:

1. **Under the owner's standing grant of 2026-12-07** (periodic checkpoints judged unneeded; first of every
   10M-step bucket, the last, and every cited one kept; `src/main/ops/archive_grooming/`): X75's three fork runs
   once X75 is read (14 GiB of run dirs, a GUESS of 6 to 8 GiB freeable), and X76's own checkpoints of rounds
   already archived (≈ 1.3 GiB a lineage a round: ≈ 4 GiB a round, so a thinned round costs ≈ 2.6 GiB). X76 needs
   of a closed round only its archive copy; a crash resume needs only the newest checkpoint of the live launch.
   The orchestrator does this at a pause between rounds, never the chain.
2. **The owner's decision, asked in advance:** releasing a Kakuna state that is read and recorded, X72's (17 GiB)
   or X74's (22 GiB). With (1) alone the plan runs ≈ 5 GiB short at round 6 and ≈ 10 GiB short at the cap (a
   GUESS, as (1)'s figures are); with one of these it fits.

The training has the first claim on the disk: the orchestrator holds the Kakuna lane whenever free disk is within
5 GiB of the next round's need, and the cells then play after the STOP.

## 14. Cost

| item | GPU-h | provenance |
|---|---|---|
| training, a round (3 × +20M, fp32) | ≈ 15.8 | MEASURED: X74's fp32 rounds 2, 3 and 4 took 15.86, 15.64 and 15.85 h of launcher wall (`launches.tsv`; 18,741 to 19,198 s a launch, ≈ 1,056 steps/s over a launch, 1,094 to 1,128 in the first hour, against ≈ 1,380 to 1,430 under bf16 on X75); its two fp32 forks took 5.05 and 5.10 h |
| training, eight rounds | ≈ 126.4 | the cap is rounds, not hours |
| a look's cross (72,000 games) | ≈ 0.53, ≈ 2.1 in all | X74's four crosses took 26, 32, 32 and 33 minutes |
| the three reported end crosses | ≈ 1.4 | the same rate |
| the probe's two responders | ≈ 2 | X74's realised |
| **total at the cap** | **≈ 132** | the rows above. By §6.4's chain table: ≈ 37–45 of training with no gain, ≈ 68–75 when the gain ends inside the first 60M, ≈ 90–126 with gains that continue (GUESS: which row is true is the question) |

| item | CPU | provenance |
|---|---|---|
| the Kakuna read, 43,200 games | 300 lane-h at 144 a lane-h; ≈ 43 h of wall on three lanes at the realised rate | §8.5 |
| the probe's read, 16,000 games | ≈ 1.6 lane-h | X71's realised |
| the floor's and the diagnostics' readers | minutes | X72's |

Wall: two rounds and their look are ≈ 32.1 h of card; eight rounds, the end crosses and the probe ≈ 5.6 days of
card; the verdict ≈ 1 day after the STOP when the `lo` cells played beside the rounds, ≈ 2 days when they did
not. Any G4 HOLD or pause adds to it.

## 15. Tool paths: what exists, what is NOT built (each an UNVERIFIED path until built and checked)

| piece | state |
|---|---|
| the launch commands, the pin, the inherited lever, the typed precision | dry-run and checkargs recorded (§4.2) |
| the stop rule, the floor's arithmetic, the Kakuna label | `x76_rule.py`, self-check OK (it runs X72's frozen rule beside its own); it reads no game and no run |
| the Kakuna spec and rule | `read_spec_kakuna.json` validates at HEAD; `b1_kakuna` is the banked rule; the six pinned files hash to the spec |
| the powers and the selection | `power.log`, `power_per_round_look.log`, `kakuna_power.log`, `selection_bias.log`, `probe_power.log`: executed |
| **the archive step, the look's cross, the floor's reader** | `python -m main.x76.finals` / `cross` / `floor`: X72's shared code under a THIRD parameter set (`main.x76.spec`: eight rounds, the cross's columns two rounds back), with tests that pin every restated value to this file and to `x76_rule.py`; [`../../../tools/x76_tools.md`](../../../tools/x76_tools.md) says what is executed and what is not. G6 |
| **the window chain** | `~/gen3ai_archive/x76_window_chain.sh` with its helper and fixtures, built from §16; its `--check` and fixture counts and the three files' sha256 are in the registration's ledger entry. Not armed. G6. **NOT built in it:** a way on after a `LINEAGE-HELD` or a launch-failure ruling (a re-arm HOLDs again on the same fact until the ruling's amendment brings its own change); UNVERIFIED: everything on the card, the archive step on a partial archive, the cross driver's resume |
| **the three end crosses** | `main.x76.cross --end x74 / swap / c0`: the shared code's end crosses under X76's set; needed only after the STOP |
| **the probe at a seventh target** | **NOT built.** `main.x74.probe` freezes six targets; a seventh adds X74's three banked cells to the pooled ones and the tag `end2`. Needed only after the STOP |
| **the slots step** (§8.2: copy, hash, `slots_K<K>.json`, the marker line) | **NOT built** as a tool; X72's and X74's were done by hand under their amendments |
| an import path in `b1_kakuna` for same-pin banked cells | NOT built, NOT registered, not needed (every cell here is new) |

Each is a build unit with its own review; none may change a number, a class or a rule of this file.

## 16. The window chain: its build spec

X74's §16 as its chain ran it, with X76's names, a look every second round, and three things that are new: it is
re-armable after any crash (§11 (c)), it holds one lineage at a numerics gate while the others finish the round
(§11 (d)), and it checks the disk before every round. Files: `~/gen3ai_archive/x76_window_chain.sh`,
`x76_window_helper.py`, `x76_window_fixtures.py`; journal `~/.claude/jobs/x35/x76/`; lines `X76W: …` appended to
`~/.claude/jobs/x35/status.txt`; GO marker `…/x76/GO_X76`; pause marker `…/x76/NO_GO`.

1. **At every arm, before anything:** G1–G7 of §4.4, preconditions first; any failure writes ONE
   `X76W: HOLD: <why>` line, launches nothing and exits 3. Then the chain DERIVES where the experiment stands from
   its journal and the disk (`launches.tsv`, each launch's start and end records, the decision files, `python -m
   main.x76.finals verify --round k` for every completed round, the cross work dirs) and continues from there. A
   first arm is the case "nothing exists". There is ONE script and ONE `arm` verb: no resume copy.
2. **Before EACH launch:** the dry run from a nice-0 shell with the card visible exits 0 and prints the expected
   role (round 1: `FORK of …/rb_x74_swapdose_s737N`; later: `RESTART` of the lineage's own
   `rb_x76_swapdose_s738N`), the pin, `ent_coef 0.0`, `magnet_kl_coef 0.05`, trunk fp32 (TYPED), and the expected
   `--steps`; G4. A `NO_GO` marker between rounds pauses (§3); it is never read inside a round.
3. **After EVERY start of the training process** (the launch, a crash restart, an interval restart): record its
   kind and the file and step it loaded; §4.3's banner within 30 min, else stop that run and HOLD.
4. **During each launch:** the floor at the + 5M, + 10M, + 15M marks and at the end (§7); firing ⇒ SIGTERM the
   chain's own launcher PID, launch nothing, `x76_rule.py floor-stop k`, STOP. Throughput below 1,000 steps/s in
   the first hour ⇒ PAGE, keep training.
5. **After each launch:** §11 (a)'s VOID list. Any VOID ⇒ HOLD. A gate FATAL ⇒ §11 (d).
6. **After each round:** copy the three finals with sidecar, `model_config.json` and `metadata.json` to the
   archive and record sha256 (§3) BEFORE the next launch. **Odd round:** `x76_rule.py after-round k`, then the
   next round. **Even round:** play the cross once on the card at the play pin (§5); `x76_rule.py decide-round k
   h.json`; act on `next.action` and on nothing else: `CONTINUE` ⇒ step 2 for the next round; `STOP` ⇒ step 7;
   `HOLD` ⇒ stop and report. The first time a decision's `next.kakuna_cells_may_start` is true, write
   `X76W: BANKED KAKUNA CELLS MAY START` once; the chain starts no read itself.
7. **The chain ENDS at the stop decision** with one end line carrying the arm label and the read round. After it,
   when the read round is ≥ 4, a post driver plays the three end crosses (§9) and the probe's two responders
   (§10), each with its own dry run, disk check and X71's G6 record check. Below 4: nothing more on the card.
8. **Then, off the card:** the amendment of §8.2 and the slots; the slot files' Kakuna cells; the probe's read;
   `record`; `x76_rule.py verdict`. The verdict is written by the read, not by the chain.
9. **Never:** a write under an X74 or any other banked run dir; a deletion, thinning or move to pass the disk
   guard; a relaunch of a VOID launch; a second look at a cross; a launch on a `HOLD`; a signal to a process the
   chain did not start; a second trainer beside a live one. A HOLD in this chain stops every chain behind it. The
   registration dir is frozen while the chain is live: a record lands under it only after the chain's end line,
   or the GO is re-issued for the new commit.
10. **Fixtures**, replayed on synthetic journals in temp dirs in the real interleaved order of X74's and X75's
    lines: the clean path to the cap; a `FLAT` at round 4 and at round 2; a `LOSS` at round 6; the floor in
    rounds 3 and 5; every VOID; G4 short before a round and before a launch; the pause marker; a gate FATAL on
    one lineage; and every crash point (mid-launch with the launcher dead and `latest.txt` good, missing, stale
    or below the round's start; mid-launch with the launcher alive; between launches; before and after an
    archive; before, during and after a cross; between rounds).

## 17. What this file does NOT do

It authorises no launch. It trains no control and registers no matched-dose claim, no lineage-level claim, no
precision comparison, no second β or refresh cadence, no entropy bonus beside the magnet, no fresh-run arm, no
ninth round, no Kakuna column for the files between 300M and 420M or for C0, no class on `step_U`, `hi_U`, `lo_U`,
any end cross or goal (b)'s level, and no rule for what lies below the entropy floor. It does NOT register the
goal-(b) level read of X74's 460M finals that X74 licensed. It moves no recipe, baseline or default. It does not
thin, delete or move run data, and it writes nothing under an X74 run dir.

## 18. The registration's record, and amendments

Registered from a worktree at `70d66b1da`. Executed at the registration, all on CPU: the three dry runs and
`checkargs` of §4.2 and the two restart-form dry runs; `x76_rule.py self-check` (OK), `simulate` and `simulate 1`;
`make_spec.py` and `check-spec` (exit 0); `kakuna_power.py`; `selection_bias.py`; `probe_power.py`; the sha256 of
the three parents in their run dirs and of the six pinned X74 archive copies.

**Reviewed before landing (2026-12-12), by an agent that had not seen the draft's reasoning:** three MAJOR and
eleven MINOR findings, no BLOCKER, each fixed here before the registration: the verdict now checks the slots
file's read round against the steps of the files the record played (it had trusted it); §8.4 states X74's
within-arm spreads as measured (0.62 to 1.42 pp) and no longer calls 0 to 0.5 pp the central case; §8.6 limit 9
and `selection_bias.log` disclose that the in-house looks select the read's files; and the smaller ones (the
bar's arithmetic, the fp32 wording, §12's sentence, the responders' disk, undefined codes). The review re-derived
`per_80m`, walked every (round, outcome, floor) of §6.3, re-hashed the nine files and checked every table against
its log. One amendment, below.

### Amendment 1 (2026-12-18): the read round and the slots (§8.2's one planned amendment)

**Written after the window chain's end line** (`X76W: X76 WINDOW COMPLETE`, 2026-12-18 02:38 PST; the chain, pid
1392088, has exited), so no chain checks this directory any more. **What was known when it was written:** the four
in-house looks (rounds 2, 4, 6, 8: all `GAIN`, D +2.141, +2.099, +2.062, +1.828 pp; ledger) and so the stop record
below. **What was NOT read:** no win field of the Kakuna state `/home/goodlad/gen3ai_archive/x76_kakuna_2026-12-12/state`
(the six `lo` files are played and counted, 1,080 of 1,080 units, none exhausted, known from `status` alone; no
`assemble`, `record` or `decide` has run), and neither the end crosses of §9 nor the probe of §10 had been read.
The spec `read_spec_kakuna.json` is not edited. **This amendment changes nothing else.**

After the chain's end the three run dirs `models/rb_x76_swapdose_s738{1,2,3}` were thinned by the 10M-bucket rule
(§13 (1); `~/gen3ai_archive/retention_thin/thin_rb_x76_swapdose_s738*_20261218T02*.json`); the slots are copied from
the archive copies, never from the run dirs. The stop record `decide_r8.json` has sha256
`c1b6a92a5c79fe8b59705e34de4064be4573cd7d0a975c688dd69fd533c785fa`.

**Arm label `NOT-AT-PLATEAU-AT-CAP`; read round K = 8.** The chain's stop record `/home/goodlad/.claude/jobs/x35/x76/decide_r8.json` (round 8): `next.action` `STOP`, `next.arm_label` `NOT-AT-PLATEAU-AT-CAP`, `next.read_round` 8. The six archive copies of rounds 7 and 8 verify (every file against its `finals.json`, then the record check: what `python -m main.x76.finals verify --round 7` and `--round 8` run). The `final_model.zip` column is committed beside this file as [`slots_K8.json`](slots_K8.json):

| slot | round | archive copy | recorded step | `final_model.zip` sha256 | its `finals.json` sha256 |
|---|---|---|---|---|---|
| `prev_s7381` | 7 | `/home/goodlad/gen3ai_archive/x76_swap_dose/finals/r7/rb_x76_swapdose_s7381/final_model.zip` | 600,028,623 | `5ade52028f19acc7e7f9a53580edcf577fdb586aafaafcfd23c4d1c09fa2b3de` | `345bef7d3efe60b98c15d4ed5ab3318cc65da7aaf85ccc97104b90d39d6c611d` |
| `prev_s7382` | 7 | `/home/goodlad/gen3ai_archive/x76_swap_dose/finals/r7/rb_x76_swapdose_s7382/final_model.zip` | 600,000,312 | `59e5d78473f2939edde4ea2962b98b7af04819e42abd38fcd8976293bf5c3cca` | `7c5e55a281a749793e113a43b27c3089e63fb8b0a3bfc03c6441ca921fa8a015` |
| `prev_s7383` | 7 | `/home/goodlad/gen3ai_archive/x76_swap_dose/finals/r7/rb_x76_swapdose_s7383/final_model.zip` | 600,000,916 | `83738be794ad4157b3f81bf8d7133bd11cea36d8e9727a3259241f8c99727423` | `66973ced640f0a6caa703d043f610f2903822698e74f47c394f867d09100ef8c` |
| `end_s7381` | 8 | `/home/goodlad/gen3ai_archive/x76_swap_dose/finals/r8/rb_x76_swapdose_s7381/final_model.zip` | 620,089,588 | `4b4d724b3468d7e6c0b5f38a68edab7f3be5163579c9d93841918a6d247026e2` | `6e4ea71ea55326d9a80d37093cdf10020035ee879c7ffe1aadabd4030ab9fa75` |
| `end_s7382` | 8 | `/home/goodlad/gen3ai_archive/x76_swap_dose/finals/r8/rb_x76_swapdose_s7382/final_model.zip` | 620,061,733 | `606011f5af386b60251e1c98ce3243456885ecedc3ef6aafcebfa6ee871aef61` | `17384e54d4b3499df6f9e56976e3d5ea8f9f8879d756117a308d2f0ef09c33d4` |
| `end_s7383` | 8 | `/home/goodlad/gen3ai_archive/x76_swap_dose/finals/r8/rb_x76_swapdose_s7383/final_model.zip` | 620,062,342 | `8b27c5ba2a9aa46539e48d526d389263e4694ed686196612bbc95c48eba57261` | `49d4136d73f63dbaa510d26db1bf150d48229ad529d96c48fe27a0cb20732bd8` |

**The slots.** Each `/home/goodlad/gen3ai_archive/x76_swap_dose/kakuna_slots/<slot>/` received `final_model.zip`, `model_config.json`, `metadata.json` from its archive copy; every one of the 18 files hashes equal to its entry in that copy's `finals.json`. The marker line `X76 KAKUNA SLOTS VERIFIED round=8 amendment=<this commit>` is written to `/home/goodlad/gen3ai_archive/x76_swap_dose/kakuna_slots/SLOTS_VERIFIED` by `python -m main.x76.slots mark --decision /home/goodlad/.claude/jobs/x35/x76/decide_r8.json --amendment <this commit>`, only after this commit is on main.
