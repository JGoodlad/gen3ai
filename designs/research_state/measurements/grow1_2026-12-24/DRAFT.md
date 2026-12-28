# GROW-1 — is size the limit at the level we play at now: the nominated finals distilled online into a larger student, then trained on. DRAFT (ready to register, 2026-12-28)

**Status: DRAFT, awaiting the owner's yes. THE OWNER HAS BEEN ASKED AND HAS NOT ANSWERED. This file registers nothing, and
nothing is launched or queued.** No training step has run on the card. It becomes a registration only as a `PREREG.md` landed
before any training step, after the owner's yes to at most **80 GPU-h**, with §11's choices ruled and §10.1's list met. Until
then no `rb_grow1*` run exists. Tier when registered: FULL (its result decides whether a larger network is trained at scale;
[`../../README.md`](../../README.md) § Registration tiers).

**Proposed by** [`reviews/scale_and_architecture_2026-12-24.md`](../../reviews/scale_and_architecture_2026-12-24.md)
§3.5. **The machinery** is built and off by default: [`designs/training/online_teacher.md`](../../../training/online_teacher.md)
(stage A) and [`designs/training/magnet_kl.md`](../../../training/magnet_kl.md) §10 (stage B). It has never trained on the GPU.

**Words.** *Step*: one decision the network learns from. *The finals*: X74's three nominated files at 460M steps
(`rb_x74_swapdose_s7371`, `s7372`, `s7373`), the TEACHERS. *X76*: the same lineages trained on by the usual recipe, the
CONTROL. *COOL*: the finals + 20M with the learning rate decayed to near zero. *W*: BOUNDARY-1's three from-scratch runs of our
design at the student's size. *The student*: a larger network, one per teacher. *U*: the three panels of unfamiliar teams
(`forum72`, `heldout72_hpfix`, `p72`). *The cross*: the in-house meter, a file against G1's seven frozen references on U.
*pp*: percentage points of win rate. *GPU-h*: hours of our RTX 3080 Ti, a launcher's whole wall. *T2*: the inference service
that plays every network's games on the card. *The controller*: the rule that cuts the learning rate when the policy moves too
much in an update and raises it when too little. *Marker*: an observation-semantics version.

## 0. One screen

| | |
|---|---|
| question | Does a network 2.4 times the size, started from our best network's play by online distillation and then trained by the same PPO recipe, beat that network's own continuation at equal GPU hours? |
| the student | our design at 256 wide × 3, 6,258,079 parameters (fixed by PLAIN-1's `BEHIND-CLOSING`, [PREREG §15](../plain1_2026-12-24/PREREG.md)) |
| first | the memory cell (§6.2), 1 to 1.3 GPU-h: does the real process fit the card. **It is likely to be close**, and what follows if it does not is fixed there |
| stage A | three FRESH students, each distilled from its own teacher on its own games, 20M steps; one more 20M at most |
| its gate | the cross on U, student minus teacher, paired by lineage: CONTINUE at −1.0 pp or better, as a point |
| stage B | three FORKS: PPO with a KL anchor to the distilled file, weight 1 → 0 over 10M steps, then plain PPO, +40M steps |
| its gate | the cross on U against X76 at equal GPU hours (its 520M finals): `AHEAD` if the 90 % lower end is above 0, else `NOT-AHEAD` |
| what the gates see (§5.4) | A passes a true equal 80 to 100 times in 100, and a student 2 points worse 0 to 21. B sees a true +1 / +2 / +3 pp 30 to 69 / 56 to 100 / 79 to 100 times |
| price | **≈ 52 GPU-h; ≈ 64 with a second stage-A leg.** Hard caps: stage A 26, the whole experiment **80** |
| the drafter's view | §12: a fair test of a question nothing has answered, and a poor purchase of strength. Its evidence against is real (§2) |

## 1. What it can and cannot say

- **It can say** whether size pays at our plateau, on this line, when the larger network does not have to re-learn what the finals
  know. It is the first read of size that is neither a graft onto a plateaued network (X47, N4, X48) nor a
  from-scratch run at 2.4M games (BOUNDARY-1's W).
- **`NOT-AHEAD` does not say** that a larger network cannot be better: it says this size, by this route, at +40M
  steps, did not beat the teacher's own continuation. `STOP-ROUTE` says nothing about size at all: it says online
  distillation did not copy the teacher within 1 pp at the cap.
- **It is in-house.** No outcome is a claim against Kakuna or Foul Play. After `AHEAD` a Kakuna read on U of the
  three students against the three finals is registered separately (CPU lanes).
- **Agreement with the teacher is not strength** (ledger `L04499`, `L21195`). The meters of §5 stop the distillation
  and hold the hand-over; only the cross passes a gate.

## 2. The evidence against it

| read | what it did | result (90 %) | what it says to GROW-1 |
|---|---|---|---|
| **W, in-house** (ledger 2026-11-21) | **the student's exact network**, from scratch to 100M steps, three runs against three of our size | +0.39 pp [−3.55, +4.32] on N, **−0.31 [−3.64, +3.02] on U**; at 75M −0.76 on U; `NO-CLASS` | At 2.4 times the parameters no lead at EQUAL STEPS, and W's step costs 1.40 of ours: its 100M cost what 140M of ours cost. Gate B asks at equal GPU hours, which is harder |
| **W, against Kakuna** (Z3, 2026-12-21) | the same six files, 21,580 games | **−0.52 pp [−3.90, +2.87]**, `LEVEL-POINT-DOWN` | A second meter agrees in sign |
| X47 | the toy network, depth 2 → 4 at its plateau, +70M | −0.88 pp [−3.20, +1.44] | a graft inherits its parent's plateau |
| N4 | the toy, feed-forward 256 → 1,024, +70M | +0.46 pp [−0.28, +1.20]; Kakuna +0.20 [−2.91, +3.31] | the new units moved only as far as drift |
| X48 | ours at P\*, per-kind feed-forward copies, +20M | −0.55 pp [−1.32, +0.21] | no added width |
| Q6-N | the reverse: the policy tower retired, 41 % fewer parameters, 50M from scratch | −0.68 pp [−3.74, +2.39] | the missing parameters were not shown to be missed |

- **Five reads that added capacity, on U or its panel: four points under zero, none ahead.** None sees a lead under about 1 to 4 pp, and W carried about half the control's
  learning rate (the same controller settled it at 0.47 times).
- **The one argument left is the start.** Every flat read grew a plateaued network, or asked a new one to re-learn 10M games in
  2.4M. GROW-1 starts at the plateau's level in a network that never sat there. That is untested; it is not a reason to expect a lead.
- **Distillation has failed here before**, offline: students agreed with their teacher less than the starting network did (X65,
  X66), and agreement of 0.92 went with large losses of strength (`L04499`, `L21195`). Online, from another architecture: no precedent.
- **A cheaper lead exists.** COOL's 5 GPU-h a file reads +1.53 pp [+0.73, +2.32] over X76's 480M files in-house. A stage-B `AHEAD` of
  +1.0 over X76 would still be a weaker file than one we have. So COOL's three finals are rows of stage B's cross, REPORTED (§11 item 4).

**What a `NOT-AHEAD` can and cannot rule out.** With no true lead its upper end lands near +0.8 to +1.6 pp (90th percentile +1.3 to
+3.6): it rules out a larger lead at +40M, for this size, by this route. It cannot tell "size does not pay" from three other
readings: the copy lost something the 40M spent re-learning; the larger network moves slower under the same controller (W did); 40M
was too short. The first is READ, not argued: the students' own stage-A files minus their teachers is gate A's number. The other two stay open.

**What stops it early, and what each stop has cost:** the memory cell (1 GPU-h); `status` reading `plateau` on student 1 (from about 2);
lineage 1's stage-A look (≈ 5); gate A (≈ 13 at 20M); lineage 1's stage-B look (≈ 26). §5.3 has the bars.

## 3. Stage A: distillation

**What runs** (`designs/training/online_teacher.md`): a fresh student plays its own sampled games; the loss is
`1.0 · KL(teacher ‖ student)` over each row's legal actions plus `0.5 · BCE(student win logit, teacher win probability)` plus the
student's own auxiliary terms. PPO's policy-gradient, entropy and outcome terms are scored and not trained.

### 3.1 The files, the pins

| | |
|---|---|
| the teachers | `models/rb_x74_swapdose_s737{1,2,3}/final_model.zip`, 460,088,622 / 460,062,308 / 460,062,946 steps, 2,609,183 parameters, sha256 `86382132…`, `f9ca2dd0…`, `e1f7ba5c…`. Equal to the archive's round-4 finals |
| every banked file named here | [`files_draft.json`](files_draft.json): 33 files with paths and sha256 (teachers, opponents, controls, COOL's finals), derived with the argvs by [`make_argv.py`](make_argv.py) (`--check` re-hashes) |
| the training pin | the registration's own commit, `@PIN@` in the argv files, for all six launches. A new commit compiles T2 once, cold: 25 minutes with two slot groups; stage A has four (§6.2) |
| the read pin | `15136b61`, as every cross and Kakuna read of these files. `model_version/constants.py` and `data/` have no diff between it and main (`1c51b38fe`). The reader and the encoder have five commits (2026-12-25), each for lines or items only the PUBLIC server writes; their own gates read the pinned engine's games unchanged (991 of 991 golden observation hashes). The 7371 final computed the same bits at both on 2026-12-24, before those five. The pin **plays a student main trained** (§9) |

**A difference between the arms:** X76 trained under marker 151 and the students train under 168; every read of either plays at 168
(six observation cells moved). The teacher is served at 168 too, which is the function whose strength was measured, so each stage-A
launch types `--online-teacher-obs-gap accept` and its lineage records the gap.

### 3.2 The recipe ([`argv_stage_a_s5501.txt`](argv_stage_a_s5501.txt), `s5502`, `s5503`)

| parameter | value | why |
|---|---|---|
| steps, seeds | 20M; 5501, 5502, 5503 (no run or committed argv holds them); `rb_grow1a_s550N` | one more 20M only by §5.3 |
| batch recipe | `--batch-size 2048 --grad-accum-steps 1 --n-epochs 2`: 96 optimizer steps an update | production's accumulation gives 20, sized for PPO's noise. `d256` measured it: 13.05 s an update |
| **the learning rate, start and ceiling** | `--lr 0.0003 --max-lr 0.0006`, both TYPED; floor 1e-5 | the controller's ceiling is `--max-lr`, or 2 × `--lr` when that is unset (`main.train.callbacks`), so `--lr` is NOT inert on a `--model` launch. §3.3 |
| trunk precision | bf16 (the teacher is served fp32) | the production recipe |
| opponents | bots until the student beats them 55 % of the time (the first 2M steps at least), rising to nine games in ten against **five of its own teacher's pool snapshots**, evenly spaced (`--stable-opponents`, `--stable-opponent-selfplay-share 1.0`). The student's own snapshots are never drawn while one of the five is under an 80 % win rate | the teacher's win probability is its value against that family. Five and not twenty: each is a T2 slot and an opponent in every evaluation |
| teams | `--team-mix w_forum_v1@ABC:0.5 --team-mix-sides both`: half the pool, half 1,981 human-built forum teams | the copy must hold on unfamiliar teams. The trainer's own guard re-checks the corpus against every held-out panel at startup and passed here |
| entropy | `--ent-coef 0`, scored and not trained | stage B's value, so the fork inherits it |
| K9(b), checkpoints | `warn`, every 1M | X76's and W's |

### 3.3 The controller's ceiling, launch by launch (read at the source, 2026-12-28)

| launch | `args.lr` | `args.max_lr` | ceiling |
|---|---|---|---|
| stage A, fresh | 3e-4 typed | 6e-4 typed | 6e-4 |
| the launcher's own restart, after a crash or at 24 h | the argv re-passed without `--arch`: typed | typed | 6e-4 |
| a resume typed by hand, or the second 20M | the parser's 3e-4 unless typed: **a resume does not restore `--lr`** | restored from the run's record (a recipe row) | 6e-4 |
| stage B, the fork, and its restarts | the parser's 3e-4 (not typed: the start is `--fork-lr`) | 6e-4 typed | 6e-4 |
| X76, the control | 3e-4 | unset | 6e-4 |

One ceiling everywhere, and because `--max-lr` is typed it no longer hangs on `--lr`. **The other end is the risk:** 96 optimizer steps an
update move the policy further than PPO's 20, so the controller may cut the rate by up to 1.2 every eighth update. W fell from
3e-4 to 1e-4 in 20M steps. UNVERIFIED how low stage A settles; the memory cell prints the KL of its first six updates (REPORTED).

## 4. Stage B: anchored PPO, then PPO ([`argv_stage_b_s5501.txt`](argv_stage_b_s5501.txt), `s5502`, `s5503`)

A FORK of each distilled final without `--online-teacher` (a fork never inherits it), to the fork's step + 40M.

| parameter | value | why |
|---|---|---|
| the recipe | typed back to X76's: `--ent-coef 0 --n-epochs 10 --grad-accum-steps 32`. X76's record and W's agree on every other recipe key; what differs is the network, bf16 for fp32, the ride-along heads (detached) and the magnet | "one lever" |
| the micro-batch | **inherited, and it cannot be changed here**: `--batch-size` is inert on a `--model` launch | so §6.2 decides it once for both stages |
| start rate, ceiling | `--fork-lr 6.977041180841337e-05` (the three teachers' saved rate), `--max-lr 0.0006`, the controller live | a fork carries Adam's state; the pin avoids stage A's settled rate. W settled at 5.8e-5 to 7.0e-5 under PPO |
| the anchor | `--magnet-kl-coef 1.0 --magnet-anneal-steps 10000000`, static | `magnet_kl.md` §10. From 10M on the term is exactly 0 |
| X76's trailing magnet (0.05, refreshed every 2M) | **not carried**: one magnet a run, and it is the anchor | a named difference. The students' last 30M are plain PPO without an entropy bonus or a magnet, a recipe **no run of this line has trained** (§10) |
| opponents | the same five, sharing the self-play games half and half (`--stable-opponent-selfplay-share 0.5`) with the student's own pool, seeded by the fork from what stage A promoted (the trainer's default, as X76's forks). `--allow-empty-pool` covers a stage A that promoted none | X76's forks started with twenty past selves and nine games in ten against them. The CPU rehearsal showed the price of an empty pool: `self_play_fraction=0%`, bots only until the first evaluation 2M steps in, the five opponents included. Stage A's early snapshots are half-distilled and leave as newer ones come |
| teams | the pool alone: a fork does not inherit `--team-mix`, and it is not typed | X76's. The mix belongs to the copying |

## 5. The meters and the rules

### 5.1 In and beside the runs

| read | tool | rule | role |
|---|---|---|---|
| held-out agreement | `python -m main.online_teacher status <run> --window-steps 2000000 --min-gain 0.005 --cap-steps 20000000` | STOP `plateau` when the mean first-pass agreement of the last 2M steps is under 0.005 above the 2M before; STOP `cap` at 20M | **stops** the distillation. Read at every agent wake |
| the critic before PPO | `python -m main.online_teacher handover <run> --window-steps 2000000 --max-excess 0.005` | PASS when the student's Brier score on its own games' outcomes is at most 0.005 above the teacher's on the same rows | **holds the hand-over**. The second 20M is the remedy; a HOLD after it is `STOP-ROUTE` |
| agreement on unfamiliar teams | `python -m main.online_teacher agree … --battles 200`, on U and on `home72` | none | REPORTED (CPU): how much of the copy is pool-only |

**Agreement is not strength** (`L04499`, `L21195`): only the crosses pass a gate.

### 5.2 The crosses

`main.refcal.cross`, COOL's protocol: read pin `15136b61`, both sides greedy, G1's seven references, `forum72`, `heldout72_hpfix`
and `p72`, 500 mirrored pairs a cell, the card, one look a leg. No read game is played while a student trains.

| cross | rows | games | schedule seed |
|---|---|---:|---:|
| stage A, lineage 1 alone | teacher 1, student 1 | 42,000 | 7 |
| **stage A's gate** | the three teachers, the three students | 126,000 | **4** |
| stage A's gate again, after a second 20M | the same teachers, the students' 40M files | 126,000 | 5 |
| stage B, lineage 1 alone | X76's 520M file of lineage 1, student 1 | 42,000 | 8 |
| **stage B's gate** | X76's three 520M finals, the three students; REPORTED: the 460M finals, COOL's three | 252,000 | **6** |

[`deals_draft.log`](deals_draft.log): every one is fresh against all 65 committed claims, and stage A's on seed 0, where the teachers were
played, is refused. Seeds 0 to 2 hold G1's to COOL's games and 3 is BATCH-LONG's draft. A Kakuna read, if `AHEAD` buys one, is its
own registration (unit seeds 1270–1309 are free).

**The control at equal GPU hours.** The rule: X76's first 10M mark at or after the students' mean hours, both sides counted as launcher
wall from 460M, starts included. X76's marks, from its launches and its own logs: 510M 13.4 h, **520M 16.0**, 530M 18.6, 540M 20.9–21.1. The
students are priced at 3.3 + 12.0 = 15.3 h, so 520M: X76's round-3 finals, archived (520,077,748 / 520,050,027 / 520,050,304 steps).
With a second stage-A leg 18.6 h: 530M or 540M. **The 510M and 530M marks exist only as checkpoints in `models/`: they are copied to
the archive at registration.** The file matters little: X76 moved +0.41 pp in 160M steps.

### 5.3 The rules

`d_N` = the student's mean over the 21 cells minus its pair's (N = 1, 2, 3; a pair is one lineage). `D` = their mean.

| look | rule |
|---|---|
| **gate A** | `D` ≥ −1.0 pp AND every `handover` PASS → **CONTINUE**. `D` under −1.0: a second 20M (never a third), then the same rule on seed 5; still under → **STOP-ROUTE**. A point rule: passing says "close enough to go on", **never "equal to the teacher"** |
| **gate B** | COOL's statistic (`../cool_2026-12-22/cool_rule.py` `gate`): variance the larger of the sample's and the floor, 90 %, `D` ∓ 1.645 √V. **AHEAD** if the lower end is above 0; else **NOT-AHEAD**, with `BEHIND` beside it if the upper end is under 0. Once |
| the lineage-1 looks, STOP only | after student 1's 20M: `d_1` ≤ −4.0 → the route stops there. After its 40M of PPO: `d_1` ≤ −3.0 → stage B stops there. Anything else says nothing and is not quoted |
| ties | a point within 0.005 pp of its bar, or an end within 0.005 pp of 0, FAILS the comparison |
| a missing leg or cell | `INCONCLUSIVE`; a re-play needs a dated amendment |

### 5.4 Power ([`power.py`](power.py), [`power.log`](power.log); 400,000 draws a cell)

No student has been distilled here, so the spread of a pair's lead is a parameter. 0.60 pp is what three fork reads of this line showed; 0.84 is
the floor COOL's rule assumes; X73's pairs read 1.54; 2.1 is two fresh seeds a pair. **I expect the students nearer the last two than
the first: each is a new network, not a fork.**

| SD of a pair's lead | A passes a true equal | A passes −1.0 | **A passes −2.0** | B false `AHEAD` | **B sees +1** | **+2** | **+3** |
|---|---:|---:|---:|---:|---:|---:|---:|
| 0.60 | 1.00 | 0.50 | 0.002 | 0.009 | 0.69 | 1.00 | 1.00 |
| 0.84 | 0.98 | 0.50 | 0.02 | 0.037 | 0.58 | 0.98 | 1.00 |
| 1.50 | 0.88 | 0.50 | 0.12 | 0.09 | 0.38 | 0.74 | 0.94 |
| 2.10 | 0.80 | 0.50 | 0.21 | 0.11 | 0.30 | 0.56 | 0.79 |

With a second look (after the second 20M, nothing learned in it) a true equal passes 0.83 to 1.00 and a true −2.0 passes 0.004 to 0.24. The
lineage-1 looks stop a true 0 in 0 to 3 (A) and 0 to 8 (B) of 100, and a true −8 / −5 nearly always.
**Read plainly:** at the wider spreads gate B misses a true +1 two times in three and calls a lead that is not there one time in ten.

## 6. The cells on the card

### 6.1 Done (`~/gen3ai_archive/grow1_2026-12-24/`)

| cell | reading |
|---|---|
| `d256` | stage A's update, micro-batch 2,048: 6.60 s a pass, **13.05 s for two**; peak 6,822 MiB reserved, alone on the card; the fold works on the compiled route, parity gate PASS |
| `d384` | 384 wide at micro-batch 1,024: 20.6 s for two passes, 4,804 MiB. Not a student here |
| `collect256` | T2 with the teacher, 32 slots, no update: 2,506 steps/s, 39.27 s a rollout, 4,014 MiB peak. The teacher's pass (3.65 s) is inside that wall: it runs in the fill, and collect without it equals W's 35.0 s. T2's cold start: 25 minutes (`d8d91f04f`) |

### 6.2 To run first: the memory cell ([`mem_cell.sh`](mem_cell.sh), [`mem_cell.py`](mem_cell.py); NOT RUN on the card)

**Why.** The peaks above are separate processes; their sum (10,836 MiB) is not a run's peak, and the draft's old bar (10,240) was the wrong
one: **the trainer itself refuses a launch that leaves under 1,024 MiB free of its measured demand.** W's three runs, the same network
with T2 resident and no teacher, measured a demand of 9,414 of 10,792 MiB, headroom 1,378. The teacher added 264 MiB to T2's reserve. The five
opponents add an unknown amount: T2 then has four slot groups (the CPU run shows them: the pool's, the opponents', the student's, the teacher's)
and 31 slots became 36 or more. So the expected headroom is **about 1,100 MiB less the opponents', against 1,024: more likely than not it does not fit.**

| | |
|---|---|
| what runs | the real trainer with [`argv_stage_a_s5501.txt`](argv_stage_a_s5501.txt) itself, six whole cycles; then stage B's argv forked from the file it left, four cycles, the anchor's slot resident. Scratch models only |
| what it reads | demand and headroom at the startup check, the largest reserve over every update and rollout, the least free memory, the cycle's wall and where the pass sits, steps/s, out-of-memory. REPORTED: the KL and rate of each update |
| **FITS** | headroom ≥ 1,024 MiB, ≥ 512 MiB free throughout, ≥ 1,500 steps/s (A) and ≥ 850 (B) → LAUNCH as written |
| **NOFIT, decided now** | micro-batch 1,024 with accumulation 2 (A) and 64 (B): the same rows and optimizer steps an update, about 2.3 GiB less at the peak. The script runs that cell at once. **Price:** ≈ +2 s a cycle in A (a GUESS, +0.4 GPU-h); in B 6 to 12 s of 102 (a GUESS; the cell measures it), **+2 to 4 GPU-h**. The policy term's advantages are normalised per micro-batch, so stage B then differs from X76 in that too |
| still NOFIT, or under the speed bars | HOLD; the orchestrator's |
| time | **60 to 80 minutes** (25 to 45 of them T2's cold compile), 20 more if the first does not fit; wall bounds 90 + 65 + 50 minutes |

```bash
# from a clean checkout of the commit to be launched, at nice 0, the card visible, the lease held
GEN3AI_GPU_LEASE_TOKEN=<token> GROW1_CELL_APPROVED_BY="<who, when>" \
  designs/research_state/measurements/grow1_2026-12-24/mem_cell.sh ~/gen3ai_archive/grow1_2026-12-24/mem_cell
```

The launches should pin that same commit: the shared compile cache is keyed by it, so stage A then starts warm. Its code path ran on the CPU
([`mem_cell_quick.log`](mem_cell_quick.log)).

## 7. Failures and restarts

COOL's §5.3 and PLAIN-1's §6.3 hold by reference with `rb_grow1*` for their names: a GPU fault, a failed launch, a guard FAIL or an
unsaved stop is a HOLD, and a resume is the orchestrator's ruling, by a dated amendment. In addition:

- **What a restart may resume.** At this pin a crash's `final_model_exception.zip` is forensic and the launcher skips it, except the save a
  controlled stop committed (the leak guard's exit 6). So the launcher's own crash restart is sound here; it was not at X76's and COOL's pin.
- **What a restart loses.** Games played since the last update count in the step number and die with the process: up to 98,304 steps.
  A checkpoint's weights can be that much older than its name.
- **After a GPU fault:** the last periodic checkpoint written before it, never a save made on the faulted card.
- **The teacher's file** is re-hashed at every start; other bytes, or a restart without its flags, are refused (`FATAL_CONFIG`). A stage-B restart
  past its anneal declares no anchor slot. `--fork-lr` is not re-applied on a restart: the controller goes on from the saved rate.
- **A student lost to its lever** (divergence, memory) is not replaced. Both gates need three pairs, so its loss is `INCONCLUSIVE` unless an
  amendment written before any gate game says otherwise.

## 8. Cost and hard stops

| item | GPU-h | from | hard stop |
|---|---:|---|---|
| the memory cell | 1.0 to 1.7 | §6.2 | its own bounds |
| stage A, three × 20M | **10.4** (3.3 each, the first + 0.5 cold) | a cycle of 39.3 + 13.05 + 0.8 s and 2 % of evaluations: ≈ 1,800 steps/s | one launch 5 h |
| lineage 1's look; gate A | 0.5 + 1.3 | COOL: 126,000 games in 4,437 s | |
| a second 20M and its gate | (+ 9.9 + 1.3) | | **stage A: 26 in all** |
| stage B, three × 40M | **36** (12.0 each) | W: 98.7 s a cycle over 100M, evaluations in; the anchor's pass + 5 s (an ESTIMATE; 3.55 s at 128 wide): ≈ 945 steps/s | one launch 15 h |
| lineage 1's look; gate B with COOL's rows | 0.5 + 2.6 | | |
| **total** | **≈ 52; ≈ 64 with the second leg; + 2 to 4 at micro-batch 1,024** | | **80: past it the experiment holds. No launch starts whose own length no longer fits** |

**Disk:** the dry run asks 10.0 GiB of 57 free for a stage-A run (2026-12-28). **Host memory:** `collect256`'s peak was 22.3 GB; the agents' reserve of 28 GiB
(`GEN3AI_HEAVY_RESERVE_GB`) assumes about 18.5 for the trainer, so **set it to 32 while a student trains**; the memory cell prints the real peak.

## 9. The record so far (CPU)

| check | result | file |
|---|---|---|
| the pair: a nominated final as teacher, PLAIN-1's arm as student | refused without the semantics consent, naming markers 162 to 168; loaded with it; the teacher served by its own slot group equals its eager reference exactly on 1,024 recorded decisions (max difference 0.0), 0.0 on illegal entries, a probability in [8.5e-5, 0.99989]; the untrained student starts at 12.1 % agreement and a KL of 1.50 nats | [`pair_check.py`](pair_check.py), [`pair_check.json`](pair_check.json) |
| the CPU smoke, real trainer under `--debug` in a scratch models directory: the 7371 final as TEACHER (with the semantics consent), PLAIN-1's 256-wide arm as STUDENT | **every check holds (45)**. Stage A to 16,119 steps over a SIGKILL and the launcher's restart (the teacher's flags restored, the file re-hashed), then extended to 28,441 with no lever flag typed. First-pass KL(teacher ‖ student): 1.499 nats untrained → 1.359 → 1.245 → 1.279 → 1.281 → 1.273 → 1.292; first-pass agreement 12.1 % → 23.3 % → 29.3 %; the critic's distance to the teacher's win probability 0.290 → 0.137. That is seven rollouts and 224 optimizer steps: it shows the direction, and the KL is flat over the last four rollouts, which says nothing about a 20M run. The three reads ran (`status`: STOP cap; `handover`: PASS, excess 0.0044; `agree` on `forum72`, 2 games: 33.1 % [18.6, 43.8]). Stage B: a fork without the teacher, anchored at step 16,119 at weight 1; a committed crash save after its 2nd update; its restart resumed mid-anneal from the save's own sidecar (weight 0.414 at age 8,206); the weight read 0.707, 0.121, 0, 0 at the updates logged, crossing 0 in a process; an extension that started past the anneal declared no anchor slot; the final played the teacher in one engine | [`smoke_driver.sh`](smoke_driver.sh), [`smoke_entry.py`](smoke_entry.py), [`smoke_check.py`](smoke_check.py), [`smoke.log`](smoke.log) |
| the smoke's first run, with a teacher trained here for 8,192 steps | every mechanic held, and the KL read nothing: after two updates such a teacher is uniform to 1e-6 nats. A smoke of this lever needs a teacher with a policy | (not kept) |
| the sizing cells through their CPU code path (`QUICK=1`, tiny shapes, one thread; the numbers mean nothing as costs) | all five ran end to end, status ok: `d256` (6,258,079 parameters), `d384` (11,610,911) and `dplain256` (3,870,564) trained with the teacher fold on a fixture rollout carrying the two columns, at the two-pass, no-accumulation argv; `ppo256` is the suite's own cell; `collect256` started the real trainer with `--online-teacher`, declared the teacher's slot and logged its pass | [`cells_quick.log`](cells_quick.log) |
| the three stage-A argvs, at main's `1c51b38fe` in place of `@PIN@` (2026-12-28) | `main.checkargs`: exit 0, 0 unrecognised, "this command still launches"; four recipe knobs differ from production, all typed. `main.launcher --dry-run`: FRESH, nothing created, card healthy, disk 10.0 of 57 GiB; **exit 3 at two refusals, both this shell's** (the card hidden, nice 19) | `checkargs_stage_a_s550N.txt`, `dryrun_stage_a_s550N.txt` |
| stage B's argv, on the file the CPU rehearsal left (its record holds a 2,048-row target, so the real 98,304 was typed) | the same two refusals and no other; FORK; the teacher's flags NOT carried; the trainer says the team mix is not inherited and the rate is pinned at 6.98e-5 | [`dryrun_stage_b_on_the_quick_student.txt`](dryrun_stage_b_on_the_quick_student.txt) |
| the memory cell's own path on the CPU (`QUICK=1`: `--debug`, one battle at a time, 2,048 rows; the costs mean nothing) | stage A's real argv, forum teams, five opponents and the teacher's slot included: six updates, exit 0; then stage B's argv forked from that file: three updates, exit 0, the anchor's slot resident, `DONE`. The reader was also run on COOL's real fork 1 (it prints 8,942 MiB, 1,830 free, a cycle of 86.1 s, `FITS`) and on a record with 900 MiB of headroom and a log with an out-of-memory (`NOFIT`) | [`mem_cell_quick.log`](mem_cell_quick.log) |
| a student trained by main's code, played at the read pin `15136b61` against its teacher (CPU, 2 mirrored pairs, the rehearsal seed) | loads and plays; the scores were not read | (not kept) |

## 10. UNVERIFIED, hazards, and what blocks a launch

### 10.1 What blocks a launch

1. The owner's yes to the cost. 2. §11's rulings. 3. The memory cell, FITS. 4. `PREREG.md`, landed. 5. **Not built** (one build unit, no trainer code):
   - the launch driver: PLAIN-1's `launch_driver.sh` with six launches, two gates and the two lineage-1 looks, rehearsed on a stand-in;
   - the start check (every child's argv token for token; a later start resumes a file of its own run, never a forensic save; the `[TEACHER]`
     line and slot in A, the anchor's slot and no teacher in B), adapted from `../plain1_2026-12-24/arm_guard.py`;
   - the first-save guard: the registered argv resolved at the pin against the run's record, through `main.b1.resumed` (`expected_problems` and
     `architecture_problems`), which judges a resumed run on its `original_command` and `model_config.json`; the lineage's teacher sha256 and gap;
     6,258,079 trained parameters; the logged rate never above 6e-4; `train/magnet_coef` = 1 − age / 10M in B;
   - five entries of `main.refcal.spec` with their manifests, and the rule file (COOL's statistic, gate A's point rule, the looks);
   - the archive copies of X76's 510M and 530M checkpoints and of the fifteen opponents' files.
6. **A dry run that exits 0 from the launch shell.** Here all three exit 3 at two refusals, both this shell's (the card hidden, nice 19).

### 10.2 Unverified

- The memory cell's numbers; stage B's anchor pass and fold at 256 wide; T2 with the opponents' slots, its cold compile included.
- How many steps a student needs, how low the controller settles in stage A, how wide the students spread.
- Bots only for the first 2M steps or more, then five fixed opponents and forum teams: run on the CPU for a few updates, never for a leg.
- **The last 30M of stage B have neither an entropy bonus nor a magnet.** On this line the magnet replaced the bonus; without both a
  policy can sharpen. `train/entropy_loss` is watched; under half its value at the anchor's end is a HOLD. §11 item 3.
- `python -m main.dose` does not label distillation steps.

### 10.3 Hazards

- The teachers' pool snapshots and X76's 510M / 530M checkpoints live only in `models/`. Until they are archived they must not be thinned.
- `production_config.json` and `src/main/b1` must not move under a live launch: the dry run's counts and the pin's stamp are guards.

## 11. Open choices, each with a recommendation and its price

| # | choice | recommendation | price |
|---|---|---|---|
| 1 | buy it at all, and when | §12 | ≈ 52 GPU-h, ≈ 2.5 days of the card |
| 2 | teams in stage A: half forum teams, or the pool alone (X76's) | **half forum teams** | nothing. The pool alone removes a difference from X76 and risks a copy that holds only on the pool |
| 3 | stage B's end: no magnet after 10M; or a second fork at 10M that restores X76's trailing 0.05 | **the second fork**: it makes the last 30M X76's recipe, and closes §10.2's untrained-recipe risk. The argv files are the plain form; the fork adds `--magnet-kl-coef 0.05 --magnet-anneal-steps 0` at the 10M checkpoint, in its own run | + 0.25 GPU-h a student (a start), one more launch a student to guard. To be dry-run before it is registered |
| 4 | COOL's three finals as REPORTED rows of gate B | **yes**: the run should be worth more than a file we have | + 0.65 GPU-h (in §8) |
| 5 | the two lineage-1 looks, which can only stop | **yes** | 1.0 GPU-h (in §8); they save 7 and 24 when they fire |
| 6 | five opponents, or three | **five**. They are what splits T2 into four groups; dropping to three saves two slots and no group. If the cell does not fit, micro-batch 1,024 is the answer, not fewer opponents | in the memory and compile time of §6.2 |
| 7 | a futility cross of all three students at stage B's +20M | **no**: a lead is not due 10M after the anchor ends | would cost 1.3 GPU-h and three restarts |

## 12. The drafter's opinion (a judgement, for the owner and the orchestrator)

1. **As a purchase of strength it is poor.** GUESS: gate A passes 6 times in 10; gate B then reads `AHEAD` 2 times in 10, of which some are false. So about one
   chance in eight of a lead, for 52 GPU-h, and a lead of +1 would still trail COOL's file. The review guessed 2 in 3 and 1 in 3. Mine are lower
   because W is this very network and showed nothing on two meters.
2. **As a test it is the only one of its kind.** Everything we say about size rests on grafts and on 100M-step runs. If the programme will ever pay
   for a larger network, this answers the question first, and `STOP-ROUTE` or gate A alone is worth having: a working staged copy is what
   any later larger network would start from.
3. **So buy it in two parts.** Stage A to its gate is ≈ 13 GPU-h with the cell, and it alone says whether the route works. Stage B's 39 should be asked
   for again with gate A's number in hand. If the owner wants the next lead rather than the answer about size, a cheaper lead comes first: a cool-down
   of X76's 620M finals (≈ 16 GPU-h, [BATCH-LONG §10](../batch_long_2026-12-28/DRAFT.md) item 4), or a larger Kakuna read of COOL's files (none).
