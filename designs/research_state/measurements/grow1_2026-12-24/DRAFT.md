# GROW-1 — is size the limit at the level we play at now: the nominated finals distilled online into a larger student, then trained on. DRAFT (2026-12-24)

**Status: DRAFT. This file registers nothing and launches nothing.** It becomes a registration only by the
orchestrator's GO, as a `PREREG.md` landed before any training step, with every `<…>` below filled (the student is
fixed since 2026-12-28, §2); its training goes to the owner with its cost first. Until then no `rb_grow1_*` run exists. Tier when registered: FULL (its result decides whether a larger network
is trained at scale; [`../../README.md`](../../README.md) § Registration tiers).

**Proposed by** [`reviews/scale_and_architecture_2026-12-24.md`](../../reviews/scale_and_architecture_2026-12-24.md)
§3.5. **The machinery** is built and off by default: [`designs/training/online_teacher.md`](../../../training/online_teacher.md)
(stage A) and [`designs/training/magnet_kl.md`](../../../training/magnet_kl.md) §10 (stage B). Never run on the GPU.

**Words.** *Step*: one decision the network learns from. *The finals*: X74's three nominated files at 460M steps
(`rb_x74_swapdose_s7371`, `s7372`, `s7373`), the TEACHERS. *X76's finals*: the same lineages continued by PPO, the
CONTROL. *The student*: a larger network, one per teacher. *U*: the three panels of unfamiliar teams (`forum72`,
`heldout72_hpfix`, `p72`). *The cross*: the in-house meter, a file against the frozen references on U. *pp*:
percentage points of win rate. *GPU-h*: hours of our RTX 3080 Ti. *Marker*: an observation-semantics version
(`OBS_SEMANTICS_HISTORY`).

## 0. One screen

| | |
|---|---|
| question | Does a network 2.4 to 4.4 times the size, started from our best network's play by online distillation and then trained by the same PPO recipe, beat that network's own continuation at equal GPU hours? |
| the student | **OUR DESIGN at 256 wide × 3** (6,258,079 parameters; §2, S1). It was a parameter until PLAIN-1's 100M look; that look read `BEHIND-CLOSING` on 2026-12-28 ([PREREG §15](../plain1_2026-12-24/PREREG.md)), not `AHEAD`, so the plain network is not the student. The deficit belongs to the specialised bundle, including the information in `h` and `r`; never to the physics or to the priors alone. |
| stage A | three FRESH students, each distilled from its own teacher on its own games (`--online-teacher`); 20M steps each, one more 20M at most |
| the gate of stage A | the cross on U, student minus teacher, paired by lineage: CONTINUE at −1.0 pp or better; STOP-ROUTE if under it at the cap |
| stage B | three FORKS of the distilled files: PPO with a KL anchor to the distilled checkpoint annealed 1 → 0 over 10M steps, then plain PPO, +40M steps |
| the gate of stage B | the cross on U against X76's finals at equal GPU hours from 460M: `AHEAD` if the 90 % lower bound is above 0, else `NOT-AHEAD` |
| first | the sizing cells of §6 (at most 30 GPU-minutes): they fix the student's micro-batch and the stage-A recipe, or hold |
| price | ≈ 45 to 75 GPU-h to stage B's gate; **hard caps: stage A 40 GPU-h, the whole experiment `<cap, proposed 80>` GPU-h** |

## 1. What it can and cannot say

- **It can say** whether size pays at our plateau when the larger network does not have to re-learn what the finals
  know. It is the first read of size that is neither a graft onto a plateaued network (X47, N4, X48) nor a
  from-scratch run at 2.4M games (BOUNDARY-1's W).
- **`NOT-AHEAD` does not say** that a larger network cannot be better: it says this size, by this route, at +40M
  steps, did not beat the teacher's own continuation. `STOP-ROUTE` says nothing about size at all: it says online
  distillation did not copy the teacher within 1 pp at the cap.
- **It is in-house.** No outcome is a claim against Kakuna or Foul Play. After `AHEAD` a Kakuna read on U of the
  three students against the three finals is registered separately (CPU lanes).
- **Agreement with the teacher is not strength** (ledger `L04499`, `L21195`). The meters of §5 stop the distillation
  and hold the hand-over; only the cross passes a gate.

## 2. The student (S1, fixed by PLAIN-1 on 2026-12-28), the teacher, the control, and the pin

| | |
|---|---|
| the teachers | `models/rb_x74_swapdose_s737{1,2,3}/final_model.zip`, each named by path and sha256 (7371: `8638213219123338c61b6ad488a6e23200c2a32bf66ea548a90b1e16b0a77b18`; the other two are read at registration). 2,609,183 trained parameters, 128 wide × 3, config v161, fp32 trunk, served fp32 |
| student S1 (**the student**) | our design at 256 wide × 3: `--arch production --d-model 256 --trunk-ffn-dim 512`, 6,258,079 parameters. Measured as a from-scratch run: 1,008 steps/s at ten passes, 9.4 GiB update peak (`rb_b1w_s5103`) |
| student S2 (NOT TAKEN: only on PLAIN-1 `AHEAD`, which it did not read) | PLAIN-1's registered arm (`../plain1_2026-12-24/fresh_arm_plain1.json`), 3,870,564 parameters at 256 wide, or the larger plain network PLAIN-1's follow-up names. Its teacher is still a nominated final: another token set, the same observation and actions ([`pair_check.py`](pair_check.py), §9) |
| student S3 (not proposed here) | our design at 384 wide × 3, 11,610,911 parameters. The cells of §6 size it; running it is a later stage |
| the control | X76's three finals at the step whose GPU hours from 460M equal the student's stage A + stage B (the file is fixed at registration from the measured hours; the review's estimate is about the 520M files), and the 460M finals themselves, REPORTED |

**One pin for every read.** Student, teacher and control are all read at ONE pin: the commit that lands this build,
whose observation semantics (marker 168) and forward are those of pin `15136b61`, where every banked cross and Kakuna
read of these files was played.
- Checked 2026-12-24 (CPU): `model_version/constants.py` has no diff between `15136b61` and HEAD; no commit between
  them touches the observation code, the Rust encoder, `data/`, the played-bits sentinel or a golden; the 7371 final
  computes the bit-identical function at both (2,873 sampled decision rows, eager fp32: maximum difference 0.0 in
  log-probabilities and in value, 0 changed top actions).
- **The teachers' own records say config v161, trained under marker 151.** So each stage-A launch types
  `--online-teacher-obs-gap accept`, and its lineage records the gap. The student learns the function the pin reads,
  which is the function whose strength was measured.
- **A difference between the arms, stated plainly:** X76's training ran at marker 151 (pin `9e97cad5`); the
  students train at marker 168. The control was optimised under the older reading of six observation cells and is
  played under the newer one; the students are trained and played under the newer one. Every banked read of X76
  carries the same step, so the comparison is the one all our reads of that line make, and it is still a difference.

## 3. Stage A: distillation

**What runs** (`designs/training/online_teacher.md`): a fresh student plays its own sampled games; the loss is
`1.0 · KL(teacher ‖ student)` over each row's legal actions plus `vf_coef · BCE(student win logit, teacher win
probability)` plus the student's own auxiliary terms. PPO's policy-gradient, entropy and outcome terms are scored and
not trained.

**Parameters the registration fixes, with the draft's proposal:**

| parameter | proposal | why, and what decides it |
|---|---|---|
| steps | 20M a student; one more 20M only if §5's `status` reads CONTINUE and the cross is under the bar | the review's; three students ≈ 10 to 17 GPU-h |
| batch recipe | micro-batch 2,048, **no accumulation, two passes** (`--grad-accum-steps 1 --n-epochs 2`) | production's 32-fold accumulation gives about 15 to 20 optimizer steps per rollout, sized for PPO's noise; a supervised target wants more, smaller steps. Cell `d256` of §6 measures its cost |
| learning rate | the recipe's start (3e-4) under the live KL-to-rate controller | the controller caps the student's own movement per update, the measured remedy for Adam's overshoot at a phase start (`L05595`). A frozen rate is not available on a fresh run. UNVERIFIED how low the controller settles |
| trunk precision | bf16 (the student's own; the teacher is served fp32) | the production recipe. The swap line's fp32 is a property of that lineage, not of the student |
| opponents | scripted bots at the recipe's share; the teacher's own banked pool snapshots (`rb_x74_swapdose_s737N/snapshots/`, the teacher's architecture) as stable opponents holding the whole self-play share; no student snapshot in the pool | the teacher's win probability is its value against that mix. `<the --stable-opponents list and --stable-opponent-selfplay-share, fixed at registration; their dynamics on a fresh student are UNVERIFIED beyond the smoke>` |
| teams | `<--team-mix, fixed at registration>`. Proposal: half the pool, half a widening corpus that the held-out registry admits (`main.heldout_panels` refuses a source that hits a held-out panel) | the goal is unfamiliar teams: a student that copies only on pool teams inherits less there. U itself stays held out |
| auxiliary coefficients | the student's own (0.05 each for our design; none for a plain student) | they are labels, independent of the phase |
| the architecture consent | `--allow-nonproduction-arch` | every width but production's needs it ([`checkargs_stage_a_s1.txt`](checkargs_stage_a_s1.txt)) |

**Guards at each launch:** the committed registration unmodified; a dry run that prints FRESH and the teacher's
record; at the first save the lineage block holds the teacher's sha256 and the recorded gap; `teacher/*` is logged; no
`magnet/*` exists.

## 4. Stage B: anchored PPO, then PPO

A FORK of each distilled final, **without** `--online-teacher` (a fork never inherits it):

```
--model <stage A final> --magnet-kl-coef 1.0 --magnet-anneal-steps 10000000 --fork-lr <rate> --steps <stage A end + 40M>
```

| parameter | proposal | why |
|---|---|---|
| the recipe | the teacher's line, typed: `--ent-coef 0 --n-epochs <the swap line's> --grad-accum-steps 32`, the student's own aux coefficients | "one lever": stage B changes the network and nothing else. The fork inherits stage A's two-pass, no-accumulation shape unless these are typed |
| the anchor | weight 1 at the distilled checkpoint, linear to 0 over the first 10M steps, static | the review's; `magnet_kl.md` §10. From 10M on the term is exactly 0 and the next process start drops the slot |
| the swap line's own trailing magnet (0.05, refreshed every 2M) | **NOT carried in stage B**: one magnet per run, and it is the anchor. `<decide at registration: after the anneal, a second fork may restore --magnet-kl-coef 0.05 with no anneal; the draft's stage B ends before that question>` | a difference from X76's recipe, to be named if kept |
| `--fork-lr` | `<the teacher line's rate at 460M, read from its record at registration>`, the controller live | a fork carries Adam's state; a pinned start rate avoids both a fresh Adam's full-size first steps and the distillation phase's settled rate |
| opponents and teams | the same lists as stage A; `--allow-empty-pool`, so the student's own pool grows from stage B's first promotion | MEASURED in the smoke: a fork of a distilled run whose pool is empty is REFUSED at startup (`[SELFPLAY] FATAL: --self-play on a FORK whose snapshot pool is EMPTY`); the ways out are the consent flag, or seeding the pool by hand. Stage A's own snapshots, if it promotes any, are half-distilled students: `<decide at registration whether the fork's auto-seed from them is wanted; the draft proposes NOT: --no-fork-pool-seed with --allow-empty-pool>` |

## 5. The meters and the rules

| read | tool | rule (numbers are the draft's proposals) | role |
|---|---|---|---|
| held-out agreement, in the run | `python -m main.online_teacher status <run> --window-steps 2000000 --min-gain 0.005 --cap-steps 20000000` | STOP `plateau` when the mean first-pass agreement of the last 2M steps is less than 0.005 above the 2M before; STOP `cap` at 20M; else CONTINUE | **stops** the distillation. Each row is scored before the student trains on it (every rollout is new games) |
| the critic before PPO | `python -m main.online_teacher handover <run> --window-steps 2000000 --max-excess 0.005` | PASS when the student's Brier score on the real outcomes of its own games is at most 0.005 above the teacher's on the same rows, over the last 2M steps; else HOLD | **holds the hand-over**: stage B does not start on a HOLD. A second 20M is the remedy; a HOLD after it is `STOP-ROUTE` |
| agreement on unfamiliar teams | `python -m main.online_teacher agree --student … --teacher … --teacher-sha256 … --obs-gap accept --battles 200` | per panel of U and pooled: agreement, KL(teacher ‖ student), win-probability distance, 95 % intervals over games | REPORTED beside the same read on a pool panel (`home72`): the gap between them says how much of the copy is pool-only |
| **the cross, stage A** | the frame's kit, each student against its teacher's references on U, paired by lineage | **CONTINUE** at −1.0 pp or better (student minus teacher); **STOP-ROUTE** if under −1.0 at the 40 GPU-h cap | **decides** |
| **the cross, stage B** | the same, against X76's finals at equal GPU hours, and against the 460M finals (REPORTED) | **AHEAD** if the 90 % lower bound of student minus control is above 0; else **NOT-AHEAD** | **decides** |

`<the cross's exact cells, seeds, interval and the bound's tie rule are copied from the banked swap-line crosses at
registration; a bound within 0.005 pp of 0 fails its comparison>`

## 6. The sizing cells, first ([`gpu_cells.sh`](gpu_cells.sh), [`gpu_cells.py`](gpu_cells.py)): at most 30 GPU-minutes

One lease. Each cell is one process of the frozen GPU benchmark suite's update or collect phase with the student's
argv. A cell that does not fit records `oom` and the queue continues.

| # | cell | what it reads | minutes |
|---|---|---|---:|
| 1 | `d256`: our design at 256 wide (no ride-along heads, 6,258,079 parameters), the distillation update, micro-batch 2,048, no accumulation, 1 and 2 passes (`update_s_est` is the two-pass recipe's) | seconds per pass and peak memory of stage A's update at the proposed recipe; **the fold on the compiled route** (it raises if R1's outputs carry no gradient) and its parity gate | 6 |
| 2 | `d384`: our design at 384 wide, the same at micro-batch 1,024 | whether 11.6M fits, and what a pass costs | 7 |
| 3 | `collect256`: the real trainer collecting for a 256-wide student with the 7371 final as its teacher | T2 with the teacher's own slot group (capture, parity), the teacher's pass per rollout (`teacher/forward_ms`), env steps per second, collection's peak | 12 |
| 4 (not due: PLAIN-1 did not pick S2) | `dplain256`: PLAIN-1's arm, the distillation update | the same as cell 1 for the plain student | 6 |
| 5 (optional) | `ppo256`: our design at 256 wide under PPO at production's shape | stage B's update cost; `rb_b1w_s5103`'s measured cycle already gives it | 6 |

Cells 1 to 3 are the default list: about 25 minutes. With 4 in place of 2: about 24.

**The registered reading:** stage A's cycle = the two-pass update + one collected rollout with the teacher's pass.
LAUNCH S1 if cell 1's gate passes and its peak plus cell 3's teacher slot is under 10,240 MiB; else HOLD and choose a
micro-batch by amendment. The cells also give stage A's steps per second, so §8's hours are re-stated from them before
the GO.

## 7. Failures

PLAIN-1's §6.3 holds by reference with `rb_grow1_*` for its run names: a GPU fault, a lost process or an unsaved
stop is a HOLD and continues from the newest periodic checkpoint written before the event; never from
`final_model_exception.zip` unless the stop committed it (the leak guard's exit 6). In addition:

- **A teacher file that no longer hashes to its record** refuses every restart (`FATAL_CONFIG`): restore the file.
- **A restart of stage A without its teacher flags** is refused; one of stage B past its anneal declares no anchor
  slot and is plain PPO.
- **A student lost to its lever** (divergence, memory) is not replaced: that lineage is missing from the paired
  cross, which then reads two lineages and says so.

## 8. Cost and hard stops (ESTIMATES until §6 runs)

| item | GPU-h | hard stop |
|---|---:|---|
| the sizing cells | 0.5 | the queue's own bounds |
| stage A, three students × 20M | 10 to 17 | **40 GPU-h for stage A, a second 20M included** |
| the stage-A cross | 1.2 | |
| stage B, three students × 40M | ≈ 33 (at `rb_b1w`'s 1,008 steps/s) | |
| the stage-B cross | 1.2 | |
| **total** | **≈ 46 to 53; ≈ 75 with a second stage-A leg** | **`<80>` GPU-h: past it the experiment holds** |

## 9. The record so far (CPU only)

| check | result | file |
|---|---|---|
| the pair: a nominated final as teacher, PLAIN-1's arm as student | refused without the semantics consent, naming markers 162 to 168; loaded with it; the teacher served by its own slot group equals its eager reference exactly on 1,024 recorded decisions (max difference 0.0), 0.0 on illegal entries, a probability in [8.5e-5, 0.99989]; the untrained student starts at 12.1 % agreement and a KL of 1.50 nats | [`pair_check.py`](pair_check.py), [`pair_check.json`](pair_check.json) |
| the CPU smoke, real trainer under `--debug` in a scratch models directory: the 7371 final as TEACHER (with the semantics consent), PLAIN-1's 256-wide arm as STUDENT | **every check holds (45)**. Stage A to 16,119 steps over a SIGKILL and the launcher's restart (the teacher's flags restored, the file re-hashed), then extended to 28,441 with no lever flag typed. First-pass KL(teacher ‖ student): 1.499 nats untrained → 1.359 → 1.245 → 1.279 → 1.281 → 1.273 → 1.292; first-pass agreement 12.1 % → 23.3 % → 29.3 %; the critic's distance to the teacher's win probability 0.290 → 0.137. That is seven rollouts and 224 optimizer steps: it shows the direction, and the KL is flat over the last four rollouts, which says nothing about a 20M run. The three reads ran (`status`: STOP cap; `handover`: PASS, excess 0.0044; `agree` on `forum72`, 2 games: 33.1 % [18.6, 43.8]). Stage B: a fork without the teacher, anchored at step 16,119 at weight 1; a committed crash save after its 2nd update; its restart resumed mid-anneal from the save's own sidecar (weight 0.414 at age 8,206); the weight read 0.707, 0.121, 0, 0 at the updates logged, crossing 0 in a process; an extension that started past the anneal declared no anchor slot; the final played the teacher in one engine | [`smoke_driver.sh`](smoke_driver.sh), [`smoke_entry.py`](smoke_entry.py), [`smoke_check.py`](smoke_check.py), [`smoke.log`](smoke.log) |
| the smoke's first run, with a teacher trained here for 8,192 steps | every mechanic held, and the KL read nothing: after two updates such a teacher is uniform to 1e-6 nats. A smoke of this lever needs a teacher with a policy | (not kept) |
| the sizing cells through their CPU code path (`QUICK=1`, tiny shapes, one thread; the numbers mean nothing as costs) | all five ran end to end, status ok: `d256` (6,258,079 parameters), `d384` (11,610,911) and `dplain256` (3,870,564) trained with the teacher fold on a fixture rollout carrying the two columns, at the two-pass, no-accumulation argv; `ppo256` is the suite's own cell; `collect256` started the real trainer with `--online-teacher`, declared the teacher's slot and logged its pass | [`cells_quick.log`](cells_quick.log) |
| the stage-A argv of student S1 resolves | `main.checkargs --argv`: 0 unrecognised, "this command still launches", with `--allow-nonproduction-arch` (without it: "launches, and builds the wrong architecture", as for every non-production width) | [`checkargs_stage_a_s1.txt`](checkargs_stage_a_s1.txt) |

## 10. UNVERIFIED, and hazards

- Everything on the card (§6 reads it): the teacher's slot group, the fit, the fold on the compiled route.
- How many steps a student needs, and how low the controller settles in stage A: no measurement exists. The 20M and
  the 2M window are proposals.
- Stable opponents holding the whole self-play share on a fresh student and a team mix with a widening corpus:
  existing flags, never run in this shape. The fork's pool: an empty one is refused without `--allow-empty-pool`
  (seen in the smoke); what a 20M stage A promotes into its own pool is unknown until it runs.
- `python -m main.dose` does not label distillation steps; a dose match between a stage-B student and X76 counts
  from the fork step.
- The three teachers' teacher-pool snapshots are files of a finished run: they must be held from thinning for the
  experiment's life (`designs/research_state/models_retention_policy.md`).
- X76's finals were trained at marker 151 and the students at 168 (§2).
- The stage-B recipe drops the swap line's trailing magnet for the anchor (§4): the students' recipe is not X76's
  in that one term.
