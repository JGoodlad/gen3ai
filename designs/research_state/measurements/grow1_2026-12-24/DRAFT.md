# GROW-1 — is size the limit at the level we play at now: the nominated finals distilled online into a larger student, then trained on. DRAFT (launch pieces built, 2026-12-28)

**Status: DRAFT, awaiting the owner's yes to STAGE A. THE OWNER HAS BEEN ASKED AND HAS NOT ANSWERED. This file registers nothing, and
nothing is launched or queued.** What is asked now is stage A alone: at most **26 GPU-h** with its reads. Stage B is a separate, later yes, asked with
gate A's number in hand; the whole stays under **80 GPU-h**. No distillation run exists; the memory cell (§6.2) trained ten
throwaway updates. The registration's text is [`PREREG_READY.md`](PREREG_READY.md); it registers nothing until it is renamed. Tier when registered:
FULL (its result decides whether a larger network is trained at scale; [`../../README.md`](../../README.md) § Registration tiers). §11 holds the
orchestrator's rulings, §3.4 the one question still open.

**Proposed by** [`reviews/scale_and_architecture_2026-12-24.md`](../../reviews/scale_and_architecture_2026-12-24.md)
§3.5. **The machinery** is built and off by default: [`designs/training/online_teacher.md`](../../../training/online_teacher.md)
(stage A) and [`designs/training/magnet_kl.md`](../../../training/magnet_kl.md) §10 (stage B). On the GPU it has run ten throwaway updates (§6.2) and no training run.

**Words.** *Step*: one decision the network learns from. *The finals*: X74's three nominated files at 460M steps
(`rb_x74_swapdose_s7371`, `s7372`, `s7373`), the TEACHERS. *X76*: the same lineages trained on by the usual recipe, the
CONTROL. *COOL*: the finals + 20M with the learning rate decayed to near zero. *W*: BOUNDARY-1's three from-scratch runs of our
design at the student's size. *The student*: a larger network, one per teacher. *U*: the three panels of unfamiliar teams
(`forum72`, `heldout72_hpfix`, `p72`). *The cross*: the in-house meter, a file against G1's seven frozen references on U.
*pp*: percentage points of win rate. *GPU-h*: hours of our RTX 3080 Ti, a launcher's whole wall. *T2*: the inference service
that plays every network's games on the card. *Leg*: one launch; a = distillation, a2 = its second 20M, b = the anchored fork, c = the
second fork. *The controller*: the rule that cuts the learning rate when the policy moves too
much in an update and raises it when too little. *Marker*: an observation-semantics version.

## 0. One screen

| | |
|---|---|
| question | Does a network 2.4 times the size, started from our best network's play by online distillation and then trained by the same PPO recipe, beat that network's own continuation at equal GPU hours? |
| the student | our design at 256 wide × 3, 6,258,079 parameters (fixed by PLAIN-1's `BEHIND-CLOSING`, [PREREG §15](../plain1_2026-12-24/PREREG.md)) |
| first | DONE: the memory cell (§6.2). At micro-batch 2,048 the process does not fit; **at 1,024 both stages fit with 3.8 GiB to spare** |
| stage A | three FRESH students, each distilled from its own teacher on its own games, 20M steps; one more 20M at most |
| its gate | the cross on U, student minus teacher, paired by lineage: CONTINUE at −1.0 pp or better, as a point |
| stage B | three FORKS: PPO with a KL anchor to the distilled file, weight 1 → 0 over 10M steps, then a second fork on X76's own recipe (its trailing 0.05 magnet) to +40M steps |
| its gate | the cross on U against X76 at equal GPU hours (its 530M files, at the priced hours): `AHEAD` if the 90 % lower end is above 0, else `NOT-AHEAD` |
| what the gates see (§5.4) | A passes a true equal 80 to 100 times in 100, and a student 2 points worse 0 to 21. B sees a true +1 / +2 / +3 pp 30 to 69 / 56 to 100 / 79 to 100 times |
| price | **stage A ≈ 12 GPU-h with its reads (≈ 23 with a second leg); stage B ≈ 43; the whole ≈ 57, ≈ 68 with the second leg**, the memory cell's 1.9 inside. Hard caps: stage A 26, the whole experiment **80** |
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

**What stops it early, and what each stop has cost:** `status` reading `plateau` on student 1 (from about 1.5 GPU-h); lineage 1's stage-A look
(≈ 4); gate A (≈ 12 at 20M); lineage 1's stage-B look (≈ 26 in all). §5.3 has the bars.

## 3. Stage A: distillation

**What runs** (`designs/training/online_teacher.md`): a fresh student plays its own sampled games; the loss is
`1.0 · KL(teacher ‖ student)` over each row's legal actions plus `0.5 · BCE(student win logit, teacher win probability)` plus the
student's own auxiliary terms. PPO's policy-gradient, entropy and outcome terms are scored and not trained.

### 3.1 The files, the pins

| | |
|---|---|
| the teachers | `models/rb_x74_swapdose_s737{1,2,3}/final_model.zip`, 460,088,622 / 460,062,308 / 460,062,946 steps, 2,609,183 parameters, sha256 `86382132…`, `f9ca2dd0…`, `e1f7ba5c…`. Equal to the archive's round-4 finals |
| every banked file named here | [`files_draft.json`](files_draft.json): 33 files with paths and sha256 (teachers, opponents, controls, COOL's finals), derived with the argvs by [`make_argv.py`](make_argv.py) (`--check` re-hashes) |
| the training pin | `2120cd672`, the commit the memory cell ran at, for every launch. The shared compile cache is keyed by the commit, the architecture, the micro-batch and the magnet's weight, so legs a and b can start warm from the cell's entries if the cache's 20 GiB cap has not evicted them; leg c is a new key and compiles cold once |
| the read pin | `15136b61`, as every cross and Kakuna read of these files. `model_version/constants.py` and `data/` have no diff between it and main (`1c51b38fe`). The reader and the encoder have five commits (2026-12-25), each for lines or items only the PUBLIC server writes; their own gates read the pinned engine's games unchanged (991 of 991 golden observation hashes). The 7371 final computed the same bits at both on 2026-12-24, before those five. The pin **plays a student main trained** (§9) |

**A difference between the arms:** X76 trained under marker 151 and the students train under 168; every read of either plays at 168
(six observation cells moved). The teacher is served at 168 too, which is the function whose strength was measured, so each stage-A
launch types `--online-teacher-obs-gap accept` and its lineage records the gap.

### 3.2 The recipe ([`argv_stage_a_s5501.txt`](argv_stage_a_s5501.txt), `s5502`, `s5503`)

| parameter | value | why |
|---|---|---|
| steps, seeds | 20M; 5501, 5502, 5503 (no run or committed argv holds them); `rb_grow1a_s550N` | one more 20M only by §5.3 |
| batch recipe | `--batch-size 1024 --grad-accum-steps 2 --n-epochs 2`: 96 optimizer steps an update of 2,048 rows each | production's accumulation gives 20, sized for PPO's noise. The micro-batch is the memory cell's (§6.2); an update takes 14.4 s |
| **the learning rate, start and ceiling** | `--lr 0.0003 --max-lr 0.0006`, both TYPED; floor 1e-5 | the controller's ceiling is `--max-lr`, or 2 × `--lr` when that is unset (`main.train.callbacks`), so `--lr` is NOT inert on a `--model` launch. §3.3 |
| trunk precision | bf16 (the teacher is served fp32) | the production recipe |
| opponents | bots until the student beats them 55 % of the time (the first 2M steps at least), rising to nine games in ten (§3.4) against **five of its own teacher's pool snapshots**, evenly spaced (`--stable-opponents`, `--stable-opponent-selfplay-share 1.0`). The student's own snapshots are never drawn while one of the five is under an 80 % win rate | the teacher's win probability is its value against that family. Five and not twenty: each is a T2 slot and an opponent in every evaluation |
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
3e-4 to 1e-4 in 20M steps. UNVERIFIED how low stage A settles: over the memory cell's six updates the KL was 0.05 to 0.26 and the rate had not moved (the
controller acts every eighth update).

### 3.4 When the five opponents enter (read in the code, 2026-12-28; ONE QUESTION OPEN, §11 item 8)

`--stable-opponent-selfplay-share 1.0` is a share OF the self-play games. The share of self-play itself follows the win rate against the eight
bots at each evaluation (every 2M steps, played greedy): 0 % under 55 %, rising smoothly to 90 % at 80 % (`snapshot_pool.heuristic_fraction`,
`selfplay_callback`). Between evaluations it does not move.

- **Stage A, as drafted:** a fresh student plays bots alone until its first evaluation at 2M steps. It should open at 90 % there: the memory
  cell's student won 63 % of its own SAMPLED games against the bots after 0.6M steps, and 74 to 79 % from 0.7M to 1.0M under the anchor (W, from
  scratch, evaluated at 48 % at 2M, 77 % at 4M, 87 % at 6M). Bots alone for 2M steps, then one game in ten: **about 19 % of stage A's games are
  against bots**; about 28 % if it opens only at 4M. If none has opened by 6M steps the driver HOLDs.
- **From the first game, by existing flags:** `--self-play-start-wr -0.2 --self-play-full-wr -0.1` puts the ramp at 90 % at a win rate of 0. One line of
  [`make_argv.py`](make_argv.py) (`OPPONENTS_FROM`); `checkargs` exit 0; the CPU rehearsal trained with it. It lowers the bots' share to 10 %, costs about 8 minutes a
  student, and has the untrained student lose its first games to strong networks. Its side effect: the trainer then seeds the student's own pool with
  its RANDOM weights at step 0, which stage B's fork inherits and would play. (`--eval-freq 1000000` is a middle way: open at 1M, about
  15 % bots, ten more evaluations; the fork inherits that too.)
- **Recommendation: as drafted.** The teacher's targets on bot games are valid rows, X76's own diet has one bot game in ten, and 1.8M steps are 9 % of the leg.
- **Stage B:** a fork seeds its pool AND the recorded win rate from stage A's run, so it opens at 90 % from its first game, half of those against the
  five. If stage A had promoted nothing the pool would be empty and the fork would play bots alone for 2M steps, the five included (the memory
  cell's stage B did exactly that). The driver refuses such a start. Nothing to change.

## 4. Stage B: anchored PPO, then X76's recipe ([`argv_stage_b_s5501.txt`](argv_stage_b_s5501.txt), `s5502`, `s5503`)

A FORK of each distilled final without `--online-teacher` (a fork never inherits it), to the fork's step + 10M (leg b), then a second FORK of that
final ([`argv_stage_c_s5501.txt`](argv_stage_c_s5501.txt), leg c, its own run) to the first fork's step + 40M.

| parameter | value | why |
|---|---|---|
| the recipe | typed back to X76's: `--ent-coef 0 --n-epochs 10 --grad-accum-steps 64` (at micro-batch 1,024: X76's 65,536 rows an optimizer step). X76's record and W's agree on every other recipe key; what differs is the network, bf16 for fp32, the ride-along heads (detached) and the magnet | "one lever" |
| the micro-batch | **inherited, and it cannot be changed here**: `--batch-size` is inert on a `--model` launch | 1,024, from stage A (§6.2). The policy term's advantages are normalised per micro-batch, so this differs from X76's 2,048 |
| start rate, ceiling | `--fork-lr 6.977041180841337e-05` (the three teachers' saved rate), `--max-lr 0.0006`, the controller live | a fork carries Adam's state; the pin avoids stage A's settled rate. W settled at 5.8e-5 to 7.0e-5 under PPO |
| the anchor | `--magnet-kl-coef 1.0 --magnet-anneal-steps 10000000`, static | `magnet_kl.md` §10. From 10M on the term is exactly 0 |
| X76's trailing magnet (0.05, refreshed every 2M) | **restored by leg c**: `--magnet-kl-coef 0.05 --magnet-anneal-steps 0`, no `--fork-lr` (the controller goes on from the saved rate) | one magnet a run, so it needs a second fork. It loads the expired anchor from the file's sidecar, 10M steps old and so past the 2M cadence: the magnet becomes the student itself after leg c's FIRST update, which alone is pulled at 0.05 toward the distilled file |
| opponents | the same five, sharing the self-play games half and half (`--stable-opponent-selfplay-share 0.5`) with the student's own pool, seeded by the fork from what stage A promoted (the trainer's default, as X76's forks). `--allow-empty-pool` covers a stage A that promoted none | X76's forks started with twenty past selves and nine games in ten against them. The CPU rehearsal showed the price of an empty pool: `self_play_fraction=0%`, bots only until the first evaluation 2M steps in, the five opponents included. Stage A's early snapshots are half-distilled and leave as newer ones come |
| teams | the pool alone: a fork does not inherit `--team-mix`, and it is not typed | X76's. The mix belongs to the copying |

## 5. The meters and the rules

### 5.1 In and beside the runs

| read | tool | rule | role |
|---|---|---|---|
| held-out agreement | `python -m main.online_teacher status <run> --window-steps 2000000 --min-gain 0.005 --cap-steps 20000000` | STOP `plateau` when the mean first-pass agreement of the last 2M steps is under 0.005 above the 2M before; STOP `cap` at 20M | **stops** the distillation. The driver reads it at every checkpoint from 4M on; on `plateau` it ends the run and the student is that checkpoint |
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
| stage B, lineage 1 alone | X76's file of lineage 1 at student 1's hours, student 1 | 42,000 | 8 |
| **stage B's gate** | X76's three files at equal GPU hours (530M as priced), the three students; REPORTED: the 460M finals, COOL's three | 252,000 | **6** |

The five are entries of `main.refcal.spec` (`grow1_a1`, `grow1_a`, `grow1_a2`, `grow1_b1`, `grow1_b`) with manifests `files_a1.json` … `files_b.json`, which hold the banked
rows only: the tool refuses to plan any of them until the students' rows are armed ([`grow1_files.py`](grow1_files.py), in the driver's read worktree). `python -m
main.deals check`: fresh against every committed claim (70, 0 undeclared). Seeds 0 to 2 hold G1's to COOL's games and 3 is BATCH-LONG's draft. A Kakuna read, if
`AHEAD` buys one, is its own registration.

**The control at equal GPU hours.** The rule: X76's first 10M mark at or after the students' mean hours, both sides counted as launcher
wall from 460M, starts included. X76's marks, from its launches and its own logs: 510M 13.4 h, 520M 16.0, **530M 18.6**, 540M 20.9–21.1. The
students are priced at 3.3 + 13.2 = 16.5 h, so **530M**; with a second stage-A leg 19.9 h, so 540M. The driver computes the mark from the hours really spent
(`grow1_files.py mark`; an input within 0.05 h of a mark takes the later one; past 21.1 h it HOLDs) and uses student 1's own hours for its look. The
510M and 530M marks existed only as checkpoints in `models/`: archived 2026-12-28, with the fifteen opponents' files, sha256-verified
([`archive_copies.py`](archive_copies.py), `~/gen3ai_archive/grow1_2026-12-24/banked_files/`). The file matters little: X76 moved +0.41 pp in 160M steps.

### 5.3 The rules ([`grow1_rule.py`](grow1_rule.py), [`selfcheck.log`](selfcheck.log))

`d_N` = the student's mean over the 21 cells minus its pair's (N = 1, 2, 3; a pair is one lineage). `D` = their mean.

| look | rule |
|---|---|
| **gate A** | `D` ≥ −1.0 pp AND every `handover` PASS → **CONTINUE**. `D` under −1.0: a second 20M from the student's own end (never a third, and no plateau stop in it), then the same rule on seed 5; still under → **STOP-ROUTE**. A point rule: passing says "close enough to go on", **never "equal to the teacher"** |
| **gate B** | COOL's statistic (`../cool_2026-12-22/cool_rule.py` `gate`): variance the larger of the sample's and the floor, 90 %, `D` ∓ 1.645 √V. **AHEAD** if the lower end is above 0; else **NOT-AHEAD**, with `BEHIND` beside it if the upper end is under 0. Once |
| the lineage-1 looks, STOP only | after student 1's 20M: `d_1` ≤ −4.0 → the route stops there. After its 40M of PPO: `d_1` ≤ −3.0 → stage B stops there. Anything else says nothing and is not quoted |
| ties | a point within 0.005 pp of its bar FAILS a gate and STOPS at a look; an end within 0.005 pp of 0 is not above it |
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

### 6.2 The memory cell: DONE, 2026-12-28, at `2120cd672` ([`mem_cell.sh`](mem_cell.sh), [`mem_cell.py`](mem_cell.py), [`mem_cell_reading.log`](mem_cell_reading.log); raw in `~/gen3ai_archive/grow1_2026-12-24/mem_cell/`)

The real trainer with stage A's argv for six whole cycles, then stage B's forked from the file it left, four cycles; 6,739 s (1.9 GPU-h) in all.

| cell | the trainer's startup check (it refuses under 1,024 MiB of headroom) | update | reading |
|---|---|---:|---|
| stage A, micro-batch 2,048 | demand 9,698 MiB, headroom **876** | | **NOFIT** (exit 3) |
| stage A, 1,024 × 2 | demand 6,728, headroom **3,848** | 14.3 to 14.7 s | **FITS**; the teacher's pass 3.62 s |
| stage B, 1,024 × 64 | demand 6,758, headroom **3,856** | 66.6 and 69.0 s | **FITS**; the anchor's pass 4.85 s |

- **One update in ten, and the first of every process, also runs the per-term noise probe:** 84.0 s in stage B and 16.0 s in stage A. It is that probe
  (16.6 s logged), not the compile canary.
- **The cell's collect times (14 to 17 s) are not a run's.** Every game of both cells was against a bot: `self_play_fraction=0%` at the start, no
  evaluation inside 1M steps, `p2_policy_decisions` 0 in every rollout, a wait for the card of 11.6 ms a step. `collect256` played nine games in ten against twenty
  snapshots: 96,000 decisions by opponents' networks a rollout, 60 ms, **39.3 s**. The price uses 39.3. It is probably high for stage A: W collected in 18 to 21 s over its
  first 18M steps, its pool still filling, and in 36 with twenty snapshots, and stage A has five opponents.
- **UNVERIFIED: the rollout's memory once networks play.** The demand and the updates' peaks stand. The driver HOLDs if the card's free memory falls under
  512 MiB at any logged update.
- The cycle's parts add up when taken cycle by cycle (the script took three medians of different cycles until 2026-12-28): nothing is outside the
  update and the rollout, so the teacher's and the anchor's passes are inside the rollout's wall, as the page assumed.
- **Startup, cold:** 38 minutes to the end of stage A's cell and 28 to stage B's, 33 and 22 of them T2's compile (four slot groups, three). With the
  shared cache's entry present COOL's starts took 2 minutes in T2.

## 7. Failures and restarts

COOL's §5.3 and PLAIN-1's §6.3 hold by reference with `rb_grow1*` for their names: a GPU fault, a failed launch, a guard FAIL or an
unsaved stop is a HOLD, and a resume is the orchestrator's ruling, by a dated amendment. The driver's guards, each a HOLD that
ends the launcher's process group: a child argv that is not the registered one, token for token, or a restart from another run's file or a crash's forensic
save; a start that does not print its teacher (A), its anchor or magnet and a filled self-play pool (B); at the first checkpoint a record, lineage, pin,
teacher hash or parameter count that is not the registered one; every five minutes, a logged rate over 6e-4, under 512 MiB of the card free, an anchor weight off its
anneal, a student that has met only bots by 6M steps, a trailing magnet that is not refreshed or an entropy collapse in leg c. `launch_driver.sh resume` starts one run again from its own periodic checkpoint. In addition:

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
| the memory cell | 1.9, spent | §6.2 | |
| stage A, three × 20M | **10.0** (3.3 each), 10.5 if the first compiles cold | a cycle of 39.3 + 14.4 + 0.2 s (the probe) for 98,304 steps, 3.5 % of evaluations, 10 minutes of start and end | one launch 5 h |
| lineage 1's look; gate A | 0.4 + 1.2 | COOL: 126,000 games in 4,437 s | |
| **stage A with its reads** | **≈ 12** | | **26** |
| a second 20M and its gate | (+ 11.2: ≈ 23) | | inside the 26 |
| stage B, three × 40M in two launches each | **39.6** (13.2 each), 40.4 with two cold compiles | a cycle of 40.5 (39.3, the anchor's pass for the teacher's) + 67.8 + 1.7 s; the same evaluations and starts | a student's two launches 15 h |
| lineage 1's look; gate B with COOL's rows | 0.4 + 2.5 | | |
| **stage B with its reads** | **≈ 43** | | |
| **total** | **≈ 57; ≈ 68 with the second leg** | | **80: past it the experiment holds. No launch starts whose own length no longer fits** |

The collect time is the largest guess in it. At W's 20 s with five opponents stage A's three launches would take 7 hours, not 10; nothing is priced on that.

**Disk:** the dry run asks 10.0 GiB of 52 free for a stage-A launch, 10.7 and 15.1 for a stage-B student's two (margins in). The three stage-A runs write about 14.5 GiB, **stage B's
six about 43 GiB: more than will be free then. Stage B needs a cleanup first**, the owner's or the orchestrator's; the driver deletes nothing. **Host memory:** `collect256`'s peak was
22.3 GB; the agents' reserve of 28 GiB (`GEN3AI_HEAVY_RESERVE_GB`) assumes about 18.5 for the trainer, so **set it to 32 while a student trains**.

## 9. The record so far (CPU)

| check | result | file |
|---|---|---|
| the pair: a nominated final as teacher, PLAIN-1's arm as student | refused without the semantics consent, naming markers 162 to 168; loaded with it; the teacher served by its own slot group equals its eager reference exactly on 1,024 recorded decisions (max difference 0.0), 0.0 on illegal entries, a probability in [8.5e-5, 0.99989]; the untrained student starts at 12.1 % agreement and a KL of 1.50 nats | [`pair_check.py`](pair_check.py), [`pair_check.json`](pair_check.json) |
| the CPU smoke, real trainer under `--debug` in a scratch models directory: the 7371 final as TEACHER (with the semantics consent), PLAIN-1's 256-wide arm as STUDENT | **every check holds (45)**. Stage A to 16,119 steps over a SIGKILL and the launcher's restart (the teacher's flags restored, the file re-hashed), then extended to 28,441 with no lever flag typed. First-pass KL(teacher ‖ student): 1.499 nats untrained → 1.359 → 1.245 → 1.279 → 1.281 → 1.273 → 1.292; first-pass agreement 12.1 % → 23.3 % → 29.3 %; the critic's distance to the teacher's win probability 0.290 → 0.137. That is seven rollouts and 224 optimizer steps: it shows the direction, and the KL is flat over the last four rollouts, which says nothing about a 20M run. The three reads ran (`status`: STOP cap; `handover`: PASS, excess 0.0044; `agree` on `forum72`, 2 games: 33.1 % [18.6, 43.8]). Stage B: a fork without the teacher, anchored at step 16,119 at weight 1; a committed crash save after its 2nd update; its restart resumed mid-anneal from the save's own sidecar (weight 0.414 at age 8,206); the weight read 0.707, 0.121, 0, 0 at the updates logged, crossing 0 in a process; an extension that started past the anneal declared no anchor slot; the final played the teacher in one engine | [`smoke_driver.sh`](smoke_driver.sh), [`smoke_entry.py`](smoke_entry.py), [`smoke_check.py`](smoke_check.py), [`smoke.log`](smoke.log) |
| the smoke's first run, with a teacher trained here for 8,192 steps | every mechanic held, and the KL read nothing: after two updates such a teacher is uniform to 1e-6 nats. A smoke of this lever needs a teacher with a policy | (not kept) |
| the sizing cells through their CPU code path (`QUICK=1`, tiny shapes, one thread; the numbers mean nothing as costs) | all five ran end to end, status ok: `d256` (6,258,079 parameters), `d384` (11,610,911) and `dplain256` (3,870,564) trained with the teacher fold on a fixture rollout carrying the two columns, at the two-pass, no-accumulation argv; `ppo256` is the suite's own cell; `collect256` started the real trainer with `--online-teacher`, declared the teacher's slot and logged its pass | [`cells_quick.log`](cells_quick.log) |
| the three stage-A argvs as they would launch (2026-12-28) | `main.checkargs`: exit 0, 0 unrecognised, five recipe knobs differ from production, all typed. `main.launcher --dry-run`: FRESH, pin `2120cd672`, card healthy, disk enough; **exit 3 at two refusals, both this shell's** (the card hidden, nice 19) | `checkargs_stage_a_s550N.txt`, `dryrun_stage_a_s550N.txt` |
| legs a2, b and c on the memory cell's own files | the same two refusals and no other; RESTART / FORK / FORK; b: the teacher's flags NOT carried, the rate pinned at 6.98e-5; c: the magnet at 0.05, no fork rate | `dryrun_leg_{a2,b,c}_on_the_cells_files.txt` |
| **the driver's flow** ([`rehearse_flow.sh`](rehearse_flow.sh)): thirteen flows and six stopped launches, the heavy steps stood in | every order, skip, cap, stop and HOLD as registered: stage A never reaches stage B; a go file that is missing, unsigned or names another gate A is refused; a refusal of each guard ends the launcher's whole process group | [`rehearse_flow.log`](rehearse_flow.log) |
| **the driver on real processes** ([`rehearse_real.sh`](rehearse_real.sh)): the real launcher and trainer under `--debug`, student 1 through legs a, b and c | every guard passed on real records from the fresh start to leg c's end. The trainer SIGKILLed after its first checkpoint: the launcher's own restart, checked and sound. The launcher SIGKILLed: HOLD, the same command HOLDs, `resume` finishes the leg. b's pool was seeded and played, its anchor's weight fell 0.48 → 0; c loaded the expired anchor. **It found three defects, fixed and pinned by tests:** the start lines are in the launcher's log, not the child's; a `--model` launch's child carries 35 recorded knobs as typed flags, which the first start check refused (it would have voided every leg but a); the anchor's line was checked against a fixed number. Not exercised: a magnet refresh (its cadence is 2M steps) | [`rehearse_real.log`](rehearse_real.log) |
| the memory cell's own path on the CPU (`QUICK=1`: `--debug`, one battle at a time, 2,048 rows; the costs mean nothing) | stage A's real argv, forum teams, five opponents and the teacher's slot included: six updates, exit 0; then stage B's argv forked from that file: three updates, exit 0, the anchor's slot resident, `DONE`. The reader was also run on COOL's real fork 1 (it prints 8,942 MiB, 1,830 free, a cycle of 86.1 s, `FITS`) and on a record with 900 MiB of headroom and a log with an out-of-memory (`NOFIT`) | [`mem_cell_quick.log`](mem_cell_quick.log) |
| a student trained by main's code, played at the read pin `15136b61` against its teacher (CPU, 2 mirrored pairs, the rehearsal seed) | loads and plays; the scores were not read | (not kept) |

## 10. UNVERIFIED, hazards, and what blocks a launch

### 10.1 What blocks a launch

1. The owner's yes to stage A. 2. §11 item 8's ruling, or none (the argvs are as drafted). 3. `PREREG.md` landed: `PREREG_READY.md` renamed, its first line replaced by the
owner's words (`OWNER-YES-STAGE-A: …`), which the driver looks for. 4. A dry run that exits 0 from the launch shell: `launch_driver.sh ready <token file> <owner>` runs all
three and launches nothing. That shell needs nice 0, `CUDA_VISIBLE_DEVICES` unset, main's checkout at the registration, the GPU lease held under that owner's name with its token in
the file, no GPU-fault marker, 20 GB of free disk (each launch's own dry run asks for more).

**Built** (2026-12-28, no trainer code): [`launch_driver.sh`](launch_driver.sh), [`grow1_guard.py`](grow1_guard.py) (the start check, the first-save record, the logged rows), [`grow1_rule.py`](grow1_rule.py),
[`grow1_files.py`](grow1_files.py), the five `main.refcal.spec` entries, the archive copies, [`grow1_tools_test.py`](grow1_tools_test.py) (in the routine gate).

### 10.2 Unverified

- The rollout's memory and time once networks play (§6.2); that the compile cache still holds the cell's entries at the launch.
- How many steps a student needs, how low the controller settles in stage A, how wide the students spread.
- Bots only for the first 2M steps or more, then five fixed opponents and forum teams: run on the CPU for a few updates, never for a leg.
- Leg c on the card (its CPU rehearsal ran): 30M steps of X76's recipe from a distilled, then anchored, file. `train/entropy_loss` is watched: a mean of ten
  updates under half its value at the anchor's end is a HOLD.
- `python -m main.dose` does not label distillation steps.

### 10.3 Hazards

- The launches read the teachers' pool snapshots and finals from `models/` (`rb_x74_swapdose_s737N`): they must not be thinned or moved while a student trains. Copies are archived.
- `production_config.json` and `src/main/b1` must not move under a live launch: the dry run's counts and the pin's stamp are guards.

## 11. The choices and the orchestrator's rulings (2026-12-28)

| # | choice | ruling |
|---|---|---|
| 1 | buy it at all, and when | **the OWNER's, asked and not answered.** Stage A alone is asked now, 26 GPU-h at most with its reads; stage B is a separate later yes |
| 2 | teams in stage A | half forum teams |
| 3 | stage B's end | the second fork at the 10M mark, restoring X76's trailing 0.05 magnet (leg c) |
| 4 | COOL's three finals as REPORTED rows of gate B | yes |
| 5 | the two lineage-1 looks | yes, both, and they can only stop |
| 6 | five opponents, or three | five |
| 7 | a futility cross at stage B's +20M | no |
| – | the micro-batch | 1,024 in both stages (§6.2) |
| **8** | **when the five opponents enter stage A (§3.4)** | **OPEN, the orchestrator's.** Built as drafted (bots alone to the first evaluation at 2M); recommended |

## 12. The drafter's opinion (a judgement, for the owner and the orchestrator)

1. **As a purchase of strength it is poor.** GUESS: gate A passes 6 times in 10; gate B then reads `AHEAD` 2 times in 10, of which some are false. So about one
   chance in eight of a lead, for 57 GPU-h, and a lead of +1 would still trail COOL's file. The review guessed 2 in 3 and 1 in 3. Mine are lower
   because W is this very network and showed nothing on two meters.
2. **As a test it is the only one of its kind.** Everything we say about size rests on grafts and on 100M-step runs. If the programme will ever pay
   for a larger network, this answers the question first, and `STOP-ROUTE` or gate A alone is worth having: a working staged copy is what
   any later larger network would start from.
3. **So buy it in two parts**, as it is now asked. Stage A to its gate is ≈ 12 GPU-h, and it alone says whether the route works. Stage B's ≈ 43 should be asked
   for again with gate A's number in hand. If the owner wants the next lead rather than the answer about size, a cheaper lead comes first: a cool-down
   of X76's 620M finals (≈ 16 GPU-h, [BATCH-LONG §10](../batch_long_2026-12-28/DRAFT.md) item 4), or a larger Kakuna read of COOL's files (none).
