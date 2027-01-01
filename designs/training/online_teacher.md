# Training — THE ONLINE TEACHER (`--online-teacher`, `gen3_online_teacher_v1`): growing a network in stages

**Owner of:** `src/agents/training/online_teacher.py` (the two terms, the fold, the teacher's load and refusals, the
collector's side, the stop measure), the five flags, `python -m main.online_teacher` (the offline reads), and the
teacher's seams in the collector, the buffer, the startup fit check, `train()`'s eager tail and the lineage block.
Built for GROW-1 ([`../research_state/reviews/scale_and_architecture_2026-12-24.md`](../research_state/reviews/scale_and_architecture_2026-12-24.md) §3.5).
**OFF by default. Used once: GROW-1's stage A, three students of 13M steps on 2026-12-29** ([result](../research_state/measurements/grow1_stage_a_2026-12-30/RESULT.md): gate A `CONTINUE`; trained on by PPO, the students
fell behind the teachers' own continuation: [stage B](../research_state/measurements/grow1_stage_b_2027-01-01/RESULT.md), `NOT-AHEAD`, no reason known). The second
half of the staged form, the annealed anchor, is [`magnet_kl.md`](magnet_kl.md) §10. The experiment's
registration ([`PREREG.md`](../research_state/measurements/grow1_2026-12-24/PREREG.md)), its draft, its CPU smoke's record and the GPU sizing cells are in
[`../research_state/measurements/grow1_2026-12-24/DRAFT.md`](../research_state/measurements/grow1_2026-12-24/DRAFT.md).

```
stage A, a FRESH student:   --online-teacher <zip> --online-teacher-sha256 <hex>          phase 1, distillation
stage B, a FORK of its end: --magnet-kl-coef 1 --magnet-anneal-steps N [--fork-lr …]      phase 2 anchored PPO → phase 3 PPO
```

## 1. Where it comes from, and what our own record says

- **Loxias** (pkmn.ai/wiki/projects/Loxias) reaches each network size from the last one: online distillation (the
  student plays its own games and regresses onto the teacher's policy by KL and onto its value, on the states the
  student visits), then PPO with a KL anchor to the distilled checkpoint annealed 1 → 0, then plain PPO. It reports
  that offline distillation overfit and collapsed. It publishes no losses, coefficients or schedules: every number
  here is ours.
- **Our record** (ledger line numbers):
  - Offline students agreed with their teacher LESS than the starting network did (X65 `L30645`, X66 `L31109`): the
    target there was not a function of the observation. A network teacher is one, and the rows here are the
    student's own.
  - A converged KL is not a strength result: agreement 0.92 with retention down 47 to 87 % (`L04499`), and the
    highest agreement went with the worst cost (`L21195`). So the stop measure below describes the copy, and the
    cross decides the hand-over.
  - The critic is the first casualty of an unprotected policy distillation (`L05595`), and a value term trained
    beside PPO's own biased the critic (`deleted_flags.md`, `--search-teacher-value-coef`). Here the critic has one
    target per phase, and a check before PPO takes it (§8).
  - Adam overshoots at the start of a distillation phase (`L05595`: a lower rate improved ceiling and collateral
    together), and a live learning-rate controller made replicates wander (`L09825`).
  - Growing a network in place at its plateau bought nothing (X47 `L28052`, N4 `L30533`, X48 `L30115`): the grown
    network is the parent's function and inherits its plateau. A student of another architecture starts elsewhere.
  - No entry tests a student of another architecture or a teacher's win probability as the critic's target: no
    in-house precedent.

## 2. The loss, and its directions

```
loss = [the belief bank and the opponent-intent term, unchanged]
       + c_pi · mean over rows of KL(π_T(·|s) ‖ π_S(·|s))          over the row's LEGAL actions
       + c_v  · mean over rows of BCE(p_S(s), p_T(s))               p_S the student's win probability, p_T the teacher's
```

- **Whose actions drive the games:** the student's own sampled actions, every game. The teacher never acts. The
  collector, the opponents and the buffer are the run's own.
- **What the teacher sees:** the same observation row and the same legal mask the student's decision was made on.
- **The policy term is the FORWARD KL**, the expectation under the teacher: `Σ_legal π_T · (log π_T − log π_S)`. Its
  gradient with respect to a legal logit is `π_S − π_T`. The student must put mass wherever the teacher does. The
  anchor of stage B is the reverse one (`magnet_kl.md` §2). No temperature (the record holds no temperature arm).
- **The value term** is the cross-entropy of the student's win probability (R1's critic value, the sigmoid of its
  win logit) against the teacher's (a soft label): `−p_T · log p_S − (1 − p_T) · log(1 − p_S)`. Its minimum is at
  `p_S = p_T`; through the sigmoid its gradient with respect to the student's win logit is `p_S − p_T`. `p_S` is
  clamped into [1e-7, 1 − 1e-7] before its logs, so a critic saturated past a logit of ±16 gets no gradient from
  the term (the nominated final's win probabilities on 2,873 sampled rows lie in [8.5e-5, 0.99989], a logit under
  9.4). The meter `teacher/value_kl` is the excess over the label's own entropy, 0 at the match.
- **Coefficients:** `--online-teacher-policy-coef` (unset = 1.0), `--online-teacher-value-coef` (unset = the run's
  `--vf-coef`, so the critic's gradient scale is the one PPO will give it).
- **Legal actions only.** Both distributions are the masked ones over the row's own legal set. `forward_kl_rows`
  reads the teacher's column on legal entries only and sums legal entries only: an illegal entry contributes exactly
  0 to the value and to the gradient whatever either tensor holds there.
- **No gradient reaches the teacher.** Its outputs arrive as numpy columns; its parameters are frozen, in no
  optimizer and in no checkpoint.

## 3. What is not trained, and how

R1 is untouched: it computes its PPO loss as always, with the run's recorded coefficients. `train()`'s eager tail
(`ppo_step.md`, fold 10) then

1. subtracts R1's own policy-gradient term, entropy term and win-prob (outcome) term from R1's loss. Each then has a
   cotangent of `1 − 1 = 0` exactly, so it sends no gradient;
2. adds the two teacher terms, computed from R1's OUTPUTS (`MicroOut.logp`, the masked log-probabilities, and
   `MicroOut.values`, the critic's win probabilities) and the buffer's two teacher columns. No forward runs and no
   stash is read: a compiled R1 hands both outputs over through its own backward (torch 2.8's compiler FAQ: each
   captured segment's forward and backward are wrapped as one autograd function; what the docs do not state is what
   an attribute written inside a compiled region carries, which is why the win logits' stash is not used).

Consequences:

- **Today's runs and R1's compiled program are unchanged by construction.** The compile key, the gate fixture and the
  learner golden do not move (`online_teacher_test.py` reproduces the recorded fp32 golden with the columns planted
  and no teacher).
- **The run's recorded recipe stays the PPO recipe.** `policy_grad_coef`, `ent_coef` and `vf_coef` are what stage B
  will train with, so the fork inherits a working recipe and nothing has to be typed back on.
- **PPO's scalars are still scored**: `train/policy_gradient_loss`, `train/entropy_loss`, `win_prob/*` and the
  calibration meters describe the student's play and its critic on the REAL outcomes of its own games, every update.
  `train/approx_kl` is the student's own movement per update, which the learning-rate controller reads as always.
- **The auxiliary heads** (beliefs, opponent's next action) keep their own labels and coefficients. A student built
  without them has none.
- **Fail closed:** if R1's log-probabilities or critic values reach the tail without a gradient, the fold raises
  `TeacherError` instead of running an update that only looks like distillation.
- **What the gradient probes read:** the grad-balance and per-term noise probes re-run R1, so in this phase their
  shares describe R1's terms, not the loss in force. Read `teacher/*`.
- **Cost:** a fold makes `train()` take the full K9(c) loss check with its own host read on every micro-batch
  (`loss is not _mo.loss`), plus one small host read of the meters at each optimizer step. **UNVERIFIED on the GPU.**

## 4. Where the teacher's outputs come from

T2, at the fill, the trailing magnet's mechanism (`magnet_kl.md` §4). `RustEnvDecl.teacher` declares ONE more T2 slot
after eval's, at the trainee's full bucket, in a slot group of the teacher's own architecture (its template IS the
teacher, so nothing is ever loaded into it). At each fill the collector serves every row of the buffer through it
once (`online_teacher.fill_columns`) and writes

| column | shape | holds |
|---|---|---|
| `RolloutBuffer.teacher_logp` | `[n_steps, n_envs, n_actions]` float32 | the teacher's masked log-probabilities, 0.0 on illegal entries |
| `RolloutBuffer.teacher_value` | `[n_steps, n_envs]` float32 | the teacher's win probability |

A non-finite log-probability on a legal action, or a value outside [0, 1], is `NonFiniteLearnerError`. The columns
ride the buffer's `get` in every device-batch mode.

- **Precision.** T2 serves the fp32 function whatever the learner trains at (`slots.served_replica`). The nominated
  finals were trained and are read at fp32. The teacher's record states `served_precision` and the precision it was
  trained at; the `[TEACHER]` line states the student's.
- **The startup fit check serves its own columns** (`update_fit.FILL_INPUTS`): the dry update trains with the two
  terms on a fixture rollout no fill made, so its memory is in the measured demand and a CUDA launch does not die at
  step 0 (the magnet's first launch did).
- **Memory on the 12 GB card.** The fit check at startup decides: it refuses under 1,024 MiB of headroom. A 256-wide
  run without the lever demands 9,414 of the 10,792 MiB its process can have (`rb_b1w_s5103`'s `update_fit.json`), and the
  teacher's slot adds 264 MiB to T2's reserve (3,750 → 4,014, GROW-1's `collect256`). At micro-batch 2,048 the two together with five stable opponents leave 876 MiB: REFUSED
  (measured 2026-12-28). **At micro-batch 1,024 the demand is 6,728 MiB and 3,848 stay free**; the rollout's memory while the
  opponents' networks play is not measured. The
  384-wide student needs the 1,024-row micro-batch (4,804 MiB alone, `d384`).
- **Time (measured, `collect256`):** the teacher's pass takes 3.65 s per 98,304 rows, inside the rollout's wall. T2's cold
  compile with the teacher's group takes 25 minutes at a new commit.

## 5. The teacher is a file

`--online-teacher <zip> --online-teacher-sha256 <hex>`. `load_teacher` re-reads and re-hashes it at every process
start; the teacher has no sidecar and is never in the student's checkpoint.

**Refused, each by name (`TeacherError`, FATAL_CONFIG, never restarted):**

| refused | why |
|---|---|
| a path that is not one `.zip` file | a run directory resolves to whatever the run left on disk; a hash pins a file |
| no hash, a malformed one, or a file whose bytes hash to something else | a restart must never meet another file |
| a human-replay clone | it enters a run only through `--human-data` |
| no `model_config.json` beside it, or another architecture signature | `load_foreign_opponent`'s gate; the signature is one code-wide string, so it does NOT separate widths, depths or token sets |
| another observation width | the teacher is served the student's own rows |
| another action count | one row of log-probabilities must mean the same actions |
| another oracle-reveal mode | the observation's contents differ |
| a critic that is not the win-prob critic, on either side | the value term regresses one win probability onto the other |
| observation semantics older than this code's, unless `--online-teacher-obs-gap accept` | under this code such a file is not the function that was trained; with the consent the gap (trained marker, current marker, every marker between, with its reason) is recorded in the lineage |
| the flag on a FORK | stage A is a fresh student; extend it by resuming its own run |
| an active magnet, `--fork-fraction` > 0, `--overlap-collect` | the anchor is the next phase; the columns cover the played rows of a main-thread fill |
| `--adv-filter-fraction` < 1 | the filter keeps the rows with the largest absolute advantage, and this phase trains no advantage term: every row carries a teacher target |
| both coefficients 0, or one negative | nothing would be taught |

**Not refused:** another trunk width, depth or token set; another auxiliary-head set; ride-along heads.

**The nominated finals and the semantics gap (measured 2026-12-24).** `rb_x74_swapdose_s7371` records config v161,
trained under marker 151; HEAD reads observations at 168 (six markers later). Every banked read of those files was
played at pin `15136b61`, which is also at 168, and the file computes the bit-identical function at that pin and at
HEAD (2,873 sampled decision rows, CPU, eager fp32: maximum difference 0.0 in log-probabilities and in value). So a
teacher served at HEAD is the function whose strength was measured. Loading it still needs the consent, and the run's
lineage then carries the gap.

## 6. Records, a restart and a fork

- **The flags are RESTART-ONLY rows** (`main/train/launch_flags.py`): a same-run restart restores all five from the
  run's own `metadata.json`; a fork never inherits them.
- **The lineage block** (`metadata.json`, written once, immutable): `role` stays `fresh` (the student's weights have
  no parent), the teacher is an entry of `teachers` (the block's own reference shape, its file hashed), and
  `online_teacher` holds the record: path, sha256, step, the config version its run recorded, architecture
  signature, parameters, width and depth, trained and served precision, the semantics gap, both coefficients, the
  student's parameters and trunk precision. `metadata.json`'s hparams carry the same record under `online_teacher`.
  `python -m main.lineage <run>` prints the teacher.
- **A restart must meet the recorded teacher** (`online_teacher.check_recorded`): no teacher (it would silently
  continue as PPO), another file's bytes, other coefficients, or a teacher on a run that recorded none are refused.
- **Restart exactness.** The phase's state is the learner, the buffer's columns and the teacher's file. The update is
  a function of those (`online_teacher_test.py`: the same three give the same bytes), and a new learner and collector
  that attach the same file serve the same columns for the same rows bit for bit
  (`online_teacher_integration_test.py`). As in every run, a restart begins new games: it does not replay the games
  that were in flight.
- **A crash save** is the periodic checkpoint's protocol (`checkpoint_writes.md`); the teacher adds no file to it.
- **The hand-over is a FORK without the flag.** The fork carries the student's whole optimizer (the existing fork
  rule, `../model/versioning.md`) and seeds its magnet at the loaded weights (`magnet_kl.md` §6, §10). Pin the rate
  with `--fork-lr`: a fresh Adam would take full-size steps in every parameter for its first updates, while stale
  second moments wash out in about two rollouts under the anchor at full weight.
- **`python -m main.dose` does not label distillation steps.** A reader matching forks by dose counts from the
  fork's own step.

## 7. Telemetry

| tag | reads |
|---|---|
| `teacher/policy_kl`, `teacher/value_kl` | the two trained terms' means over every micro-batch of the update, before their coefficients (nats) |
| `teacher/heldout_kl`, `teacher/heldout_agree`, `teacher/heldout_rows`, `teacher/heldout_value_abs_err` | the FIRST pass only: KL, top-1 agreement over the decided rows, their count, and the mean distance between the two win probabilities |
| `teacher/student_brier_outcome`, `teacher/teacher_brier_outcome` | the first pass: each network's Brier score against the REAL outcomes of the student's games, on the same rows |
| `teacher/forward_ms` | wall time of the teacher's pass over the buffer |

- **Held-out by construction.** Every rollout is new games, so in the first pass each row is scored before the
  student has trained on it. Rows of later micro-batches are scored by weights that have already stepped on OTHER
  rows of the rollout: still never on themselves.
- **A decided row** has two or more legal actions and a teacher top-2 log-probability gap of at least 1e-4
  (`TIE_EPS`). A tie is counted out, never decided by rounding.
- None is emitted without a teacher. A sum with no row behind it records nothing.

## 8. When to stop, and when to hand over

Three reads, in `python -m main.online_teacher`. The numbers (window, bars, cap) are the registration's.

| read | what | says |
|---|---|---|
| `status <run> --window-steps W --min-gain G --cap-steps C` | `stop_measure` on the run's own `teacher/heldout_agree` points: mean of the last W env steps minus the mean of the W before | STOP `plateau` when the gain is under G, STOP `cap` at or past C, else CONTINUE. Raw readings, never an EMA (a trend through an EMA reads noise as a rise, `L08656`). Fewer than two full windows never stops. It cannot fire while agreement is still rising: the cap is the other stop |
| `handover <run> --window-steps W --max-excess E` | `handover_check`: the student's Brier on real outcomes minus the teacher's, same rows, last W steps | PASS when the excess is at most E. The teacher's own Brier on those rows is the yardstick, so the bar needs no absolute level. HOLD when a series is missing or the two do not cover the same updates |
| `agree --student <zip> --teacher <zip> --teacher-sha256 <hex> [--panels …]` | the student plays its own sampled games on each held-out panel (default `forum72`, `heldout72_hpfix`, `p72`), against itself or the Rust bot; both networks are read on every decision the student made | per panel and pooled: agreement, KL(teacher ‖ student) and the win-probability distance, each with a 95 % interval over games. CPU only. A sealed panel is refused |

**None of the three is a strength verdict.** The registered gate of stage A is the cross on unfamiliar teams, student
minus teacher (the review's §3.5).

## 9. With the other levers

| lever | rule |
|---|---|
| the trailing magnet / the annealed anchor | refused in one run with the teacher; it is the phase after, on the fork |
| the fork arm, overlap collection | refused (§5) |
| the advantage filter (`--adv-filter-fraction`) | refused with the teacher (§5). ALLOWED on the fork with the annealed anchor: the anchor's column rides the kept rows (`magnet_kl.md` §10) |
| the edge-bias assembly (`--edge-bias-assembly`) | a model flag of the learner; composes freely (the teacher's slot is built from a state dict and takes the default) |
| `--trunk-precision` | the student's own; the teacher is served fp32 either way |
| `--team-mix`, the opponents | the run's own, existing flags; the registration sets them. A student trained only on pool teams copies the teacher only there: measure `agree` on the held-out panels |
| gradient accumulation, passes | the run's own. Production's 32-fold accumulation gives about 15 to 20 optimizer steps per rollout, sized for PPO's noise; a supervised target wants more, smaller steps (the registration's choice; sized by the GPU cells) |

## 10. Tests (each fails on revert)

- `agents/training/online_teacher_test.py`: both terms against hand sums; illegal entries inert in value and
  gradient; the direction; the fold equals the two terms plus the auxiliaries and does not depend on PPO's ratio by
  one bit; no gradient to the teacher; fail-closed on detached outputs; OFF reproduces the recorded golden; ON
  drives the KL down; the update is a function of its inputs; the columns in every device-batch mode; the fill; the
  load's refusals (hash, path, spaces, reveal mode, critic, the semantics gap and its consent); attach, fork and
  magnet refusals; a restart must meet the recorded teacher; the lineage block; the flags' class; the launch-time
  combination checks; the stop measure and the hand-over check on hand series.
- `agents/training/rust_rollout/online_teacher_integration_test.py` (`slow`, real core and real T2, a student of
  another architecture, the teacher loaded from a file): the slot and its group; the columns are the teacher's
  function on the student's rows; nothing is loaded into the slot after startup; a restart serves the same columns
  bit for bit and another file is refused; a whole `learn()` distils (the first-pass KL falls, agreement rises, the
  teacher never moves); the startup dry update trains on served columns and restores the learner.
- `main/online_teacher_test.py`: the row scores and the per-game interval; `status` and `handover` exit by the
  rules; `agree` reads a checkpoint against itself as full agreement on a held-out panel (`slow`).
- `agents/training/update_fit_test.py`: the fill's teacher writes are declared to the dry update.

## 11. UNVERIFIED

- How many steps a student needs, at another batch recipe or rate. GROW-1's three met the plateau rule at 13M steps, at 0.776 agreement, after the KL
  controller had cut the rate from 3e-4 to 2.3e-5 to 2.8e-5: whether they stopped because the copy was done or because the rate was gone is not known.
- The opponent pool across the hand-over. MEASURED in the CPU smoke: a fork of a distilled run whose pool is empty
  is REFUSED at startup (`self_play_and_pool.md` "A FORK starts POOLLESS") unless it types `--allow-empty-pool` or
  its pool is seeded. What a long distillation promotes into its own pool has not been run.
- How fast the copy closes. The smoke's 28,000 steps (224 optimizer steps) took the first-pass KL from 1.50 to 1.28
  nats and agreement from 12 % to 29 %, flat over its last four rollouts: a direction, not a rate.
