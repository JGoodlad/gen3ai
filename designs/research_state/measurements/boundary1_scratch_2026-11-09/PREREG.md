# BOUNDARY-1 — the from-scratch 2 × 2, width × team breadth: PRE-REGISTRATION (2026-11-09)

**Status: REGISTERED (tier FULL) before any launch, any game and any read; AMENDED 2026-11-10 (Amendment 1, §18:
three runs a cell, twelve runs) and 2026-11-12 (Amendment 2, §18: every run types `--ent-coef 0.0125
--behaviour-check warn`, the look judges K9(b), the memory fit at width 256) and again 2026-11-12 (Amendment 3,
§18: a startup fit refusal at any start of a run is a start failure, retried from the same checkpoint), all also
before any launch, game or read; and once more 2026-11-12 (Amendment 4, §18: the early check and every look are
read from the kit at `1d592e6cd`, while every run still trains at the launch pin), after [1]'s first launch attempt
and before any look or game; and 2026-11-12 (Amendment 5, §18: a signalled stop that saved nothing is an UNSAVED
STOP, resumed on the same pin from the checkpoint `latest.txt` names; no re-pin), also before any look or game;
and 2026-11-16 (Amendment 6, §18: a DEFAULT with an owner veto for every outcome that went to the owner, the
plateau continuation's order, stop rule and bound, the candidates' read against P\*, and a torch precondition on
every resume), during phase 1 and before any look or game; and 2026-11-17 (Amendment 7, §18: the twelve runs'
retention after §9 closes, and a disclosure that two rehearsals played BOUNDARY-1 runs head-to-head into scratch
ledgers only; no term changes) and again 2026-11-17 (Amendment 8, §18: a learning-rate report beside each look,
produced by `python -m main.b1.lr_report`, REPORTED; no statistic moves; written with no game result but not
blind to the training curves, its item 3), both during phase 1 and before any look.
LAUNCHED 2026-11-12 17:18 PST** ([1] `rb_b1c_s5101`; that first attempt was stopped
by a kit bug at its early check and is discarded whole, Amendment 4). **THE 50M LOOK WAS PLAYED 2026-11-18
(§18, "The 50M look's record"): width CONTINUE, breadth STOP-HARM. By §8 no class is read at 100M for either
factor, Br and WB get no phase 2, and the survivor (W against C) alone trains on to 100M.** **THE SURVIVOR LOOKS
AT 75M AND 100M WERE PLAYED 2026-11-21 (§18, "The survivor looks' record"): both `NO-CLASS`, the simple effect
REPORTED; the *owner* row's 72 hours are counted from the 100M verdict.** **The LAUNCH pin is
`15136b61634b667bb9da5ccc6647ff9265238829` (§18's re-pin record, 2026-11-12); the registered pin launches
nothing. The KIT commit is `1d592e6cd5ff2b6b9f634e67573a98e3cdaede44` (Amendment 4): it trains nothing and plays nothing.**
**§13's GPU items 1 to 7 are green at the launch pin (2026-11-12; §18, slots S1 to S7): ρ = 1.392, the EQ step is
71,000,000, §12 is rewritten from ρ.** The launch is the orchestrator's GO through the Training session, after
CE-3d's three forks finish; §13 items 8 and 9 are checked at the launch (slot S8).
Nothing below changes after the first run launches except by a dated amendment (§18), written before the look
it touches is played, that says why. **Once the first look has been played, no amendment touches §5, §6, §8 or §9**
except by the owner, and it is then recorded as written after data.

**The question.** Trained from scratch to 100M steps on the production recipe, does (a) a trunk twice as wide, and
(b) training half of each side's team draws on 12,000 procedurally built teams, make a stronger agent — each read
with the other present and absent, and do the two help each other?

Abbreviations. pp = percentage points of win rate (1 pp ≈ 7 Elo near 50 %). SD = standard deviation; df = degrees of
freedom; lo / hi = the ends of a two-sided 90 % interval. Seed SD = the SD, across the seeds of one arm, of a seed's
mean score, with game noise removed. Panels (72 teams each, `../../heldout_panels.json`): **home72** = the
training pool's own teams; **H** = `heldout72_hpfix`; **F** = `forum72`; **P72** = `p72`; **U** = the equal-weight
mean of H, F and P72 (the unfamiliar teams). Kakuna = Metamon's strongest public agent, our external anchor. P\* =
baseline `pstar_plateau`. A mirrored pair = two games on one deal with the sides swapped. GPU-h = hours of the one
training card. The design that led here: [`DRAFT_DESIGN.md`](DRAFT_DESIGN.md) (explicit-only; where it and this
file disagree, this file is the registration).

## 1. What was adopted, and what changed since the draft

- **The orchestrator adopted the draft's 2 × 2 variant** (design §7) on 2026-11-09: eight fresh runs, two a cell.
  **Amendment 1 (2026-11-10, §18) makes it twelve, three a cell**: at two runs the registered answer to the
  likeliest unclear outcome (UNDECIDED) was a third seed anyway, read as a second look.
- **Breadth is decided on the in-house cross, not on Kakuna** (orchestrator ruling, 2026-11-09, "Option A"). The
  draft read breadth on Kakuna on U. At two seeds a cell Kakuna finds, 80 % of the time, only a gain of ≈ 4–6 pp
  on U and ≈ 5–7 pp on forum72, and the fork evidence for breadth there is +0.55 pp on F, so that rule could not
  have fired. Kakuna stays as the CONFIRMING meter for both factors. At registration twelve runs were declined as
  +104 GPU-h for a Kakuna rule that would still be unpowered. Amendment 1 buys the third seed for the in-house
  meter, not for Kakuna, whose 80 % resolution it improves to ≈ 3–4 pp on U and ≈ 4–5 pp on forum72 (§11.4): still
  far above the fork evidence, so the ruling stands.
- **The base is today's production**, which since the draft gained: per-run trunk width (`0220f8408`, config v169;
  production stays 128 and byte-identical), E13, their max HP as a belief (`3b1733f50`, v168), and the mechanics
  round 2 (`566d878b2`).
- **No critic or policy-tower change.** The architecture diagnosis (`a8265f36b`) found the tanh tower 0.897
  saturated but not dead, and the critic head's hidden layer unused; it recommends no change for this base. The
  draft's "critic is linear on 128" was wrong: the head has a hidden layer.
- **`ent_coef` is 0.0125 in every run (Amendment 2, §18)**: the owner's yes of 2026-11-11, after X67's PASS, for
  this experiment only. Every fresh argv types `--ent-coef 0.0125`; `designs/production_config.json` stays at 0.05
  and the owner's 2026-09-29 ruling stands for production. No arm trains at 0.05, so the experiment says nothing
  about the coefficient (§16).
- **Not in this experiment:** the MF-3 off-pool belief work, human teams (X60-T read NO-TRANSFER on 2026-11-11, so
  §10's HOLD did not fire), E9, any search.
- **The team is the unit against Kakuna** (`96adb152c`, `UNDERSTANDING.md` §8 rule 10): §6's interval is clustered
  by team.

## 2. The arms

Every run is a FRESH `--arch production` launch: the architecture and the recipe both come from
`designs/production_config.json` (ten PPO epochs), plus **the base every run types (Amendment 2, §18): `--ent-coef
0.0125 --behaviour-check warn`** (production's defaults are 0.05 and `fatal`; neither default moves). An arm types
the base and its lever and nothing else; the control types the base alone.

| arm | kit key | what differs from the control | lever typed | learner parameters | runs (seed) |
|---|---|---|---|---|---|
| **C** control | `c` | nothing | — (the base alone) | 2,609,183 | `rb_b1c_s5101`, `rb_b1c_s5102`, `rb_b1c_s5110` |
| **W** wide | `w` | the trunk at 256 with its feed-forward at 512 (production: 128 / 256) | `--d-model 256 --trunk-ffn-dim 512 --allow-nonproduction-arch` | 6,258,079 | `rb_b1w_s5103`, `rb_b1w_s5104`, `rb_b1w_s5111` |
| **Br** breadth | `br` | on EACH side, every fresh team draw is an `n1_proc_v1` team with probability 0.5, else the usual pool draw | `--team-mix n1_proc_v1@ALL:0.5 --team-mix-sides both` | 2,609,183 | `rb_b1br_s5105`, `rb_b1br_s5106`, `rb_b1br_s5112` |
| **WB** wide + breadth | `wb` | both | both levers | 6,258,079 | `rb_b1wb_s5107`, `rb_b1wb_s5108`, `rb_b1wb_s5113` |

- **The two factors.** Width ON = {W, WB}, OFF = {C, Br}. Breadth ON = {Br, WB}, OFF = {C, W}.
- **The shape of every fresh argv:** `--restart-interval-hours 6 --pin-commit <PIN> --arch production --ent-coef
  0.0125 --behaviour-check warn [lever] --checkpoint-every-steps 1000000 --steps <target> --seed <seed> --device
  cuda --log-level periodic --run-name <run>`. The 1M checkpoint series is typed because the looks and the
  equal-compute read need it. A phase-2 resume types neither base knob: it inherits both from the run's record.
- **`--allow-nonproduction-arch`** is the consent the launcher demands for a width other than production's; it is
  part of the wide lever, not a second lever.
- **The corpus** is `n1_proc_v1`, tier `ALL`, 12,000 teams, data sha256 `99e3425a…0bad6`, as it verifies at the pin.
  Evaluation never draws from it: every look and the Kakuna read play the registered panels.
- **The argvs are code**, `src/main/b1/arms.py` (`python -m main.b1.arms describe`); the committed transcripts are
  what it prints at the LAUNCH pin (§3), written by §18's re-pin record: `launch_block.txt` (twelve fresh launches,
  then twelve resumes) and `argv_<run>.txt`, `checkargs_<run>.txt`, `dryrun_<run>.txt` for the first seed of each
  arm. The eight-run block of the registered pin is not kept past that record (history: `507d0c119`). `python -m
  main.checkargs --argv` accepts each with 0 unrecognised flags; the control resolves the base as typed
  (`ent_coef` 0.0125, `behaviour_check` `warn`) and each resolved config differs from the control's in its lever's
  keys alone (`d_model`, `trunk_ffn_dim`, `allow_nonproduction_arch`; `team_mix`, `team_mix_sides`), at both step
  targets. `python -m main.launcher --dry-run` on CPU, from an agent's nice-19 shell, refuses each for TWO reasons:
  the CUDA preflight (`CUDA_VISIBLE_DEVICES=""` with `--device cuda`) and the inherited-nice gate
  (`src/main/launcher/nice_gate.py`: a GPU launch from a shell above nice 10); every other preflight passes. The
  dry run with the card visible, from a shell at nice ≤ 10, is §13 item 2.
- **Parameter counts** are a CPU build of the four learners at the pin (`python -m main.b1.arms check --params`).

## 3. The pin, the seeds, and the checks before launch

- **ONE pin for everything: the LAUNCH pin, `15136b61634b667bb9da5ccc6647ff9265238829`** (set once, by §18's re-pin
  record of 2026-11-12, which lists what main gained since the registered pin). All runs train at it, every look plays
  at it, and the Kakuna read plays at it. **The look's KIT alone is read from a later commit, `1d592e6cd`** (Amendment 4,
  §18: the early check, the arm-end check, and each look's plan, read and team bootstrap), which differs from the
  pin under `src/` and `data/` in `src/main/b1/look.py` and its test and in nothing else.
- **Registered: `507d0c11961da8d4243a4c8877bcc04ef220058c`** (main at registration, the commit that carried the
  kit, the cross statistic and the Kakuna rule). It is `0220f8408` plus the nine commits main gained while this was written
  (`c4a842d12` to `c8c212214`: the light-screen tier's docs, the heavy slots admitted by memory, the core split and
  its owner, the off-pool belief meter with X68's records, three gate-reliability fixes; none touches a trainer,
  launcher, model or head-to-head file) and this unit's tooling; `designs/production_config.json` and
  `src/agents/model/model_version/` are unchanged between `0220f8408` and the pin, and `checkargs` at the pin
  resolves the same production surface (`production_config@51496e4209fc`).
- **The registered pin launches nothing (Amendment 1).** Its kit holds two seeds an arm and no base knob; the
  three-seed kit, the early check, the team bootstrap, Amendment 2's base and K9(b) reads, and the memory-fit unit
  reached main after it. What this file says of "the pin" holds for the LAUNCH pin.
- **The pin is an ARGUMENT of every command (`--pin`), never a constant in the code.** A commit cannot name
  itself, so the kit, the look and its driver carry no default pin and refuse without one. This file and the
  committed transcripts are the only places the pin is written.
- **Seeds 5101–5108 and 5110–5113, one per run; 5109 is the spare.** C 5101 / 5102 / 5110, W 5103 / 5104 / 5111, Br
  5105 / 5106 / 5112, WB 5107 / 5108 / 5113 (the first two of each arm are the registration's, the third is
  Amendment 1's; no registered seed or name moved). No two runs share a seed, so no cell of the cross is a matched
  pair and the statistic treats every run as independent.
- **Disjointness, checked 2026-11-09:** `python -m main.b1.arms check --tree <a checkout of the pin>` scanned 640
  `metadata.json` files and 3,888 directory names under the main checkout's `models/` and `~/gen3ai_archive`: no
  recorded seed, no run name and no `_s51NN` directory name collides with 5101–5109 or the twelve run names. **Again
  2026-11-10, with the amended kit, for Amendment 1's seeds:** 646 `metadata.json` files and 3,922 directory names,
  no collision with 5101–5113 or the sixteen run names (the twelve runs and the spare under each arm). **Again at
  the launch pin, 2026-11-12:** 664 `metadata.json` files and 4,017 directory names, no collision (§18's re-pin
  record). The same
  command verifies the corpus identity and that each arm differs from the control by its lever alone. **It is re-run
  immediately before the first launch** (§13 item 1): a hit refuses the launch. Run again later, it lists the
  experiment's own folders as `own` (a folder whose immutable `original_command` and seed are the registered run's
  at the pin); a foreign run under one of these names or seeds is still a hit.

## 4. The schedule

- **One run at a time on the one card, in this order within each phase:** C 5101, W 5103, Br 5105, WB 5107, C 5102,
  W 5104, Br 5106, WB 5108, C 5110, W 5111, Br 5112, WB 5113 (one seed of every arm before any arm's next, so an
  early stop leaves a balanced set).
- **Phase 1:** each run fresh to 50,000,000 steps. **The 50M look** (§8) is read. **Phase 2:** each surviving run is
  RESUMED in its own folder to 100,000,000 (`--model models/<run>/final_model.zip --steps 100000000`, no
  `--run-name`, no `--arch`: a same-run resume, never a fork).
- **Why stopping at 50M is the same run.** The claim is NOT bit equality with a run that never
  stopped, and none is needed: a stop at the 50M target is ONE MORE RESTART of the kind every run takes every six
  hours, at a chosen step, applied to all twelve runs alike. Measured by the kit's two-segment smoke on CPU
  (`python -m main.b1.resume_check smoke`, arm WB, a phased run against a run-through of the same seed, 2026-11-09;
  repeated at the launch pin with the base typed, §13 item 6, in §18's re-pin record). Its coverage is that and no more: one arm (WB), on the CPU, a `--debug
  --no-pin` run with a typed rollout shape; the card and the other three arms are covered by item 6's static
  check alone:
  - the phase-2 command resolves to a same-run RESTART of the run's own folder, and its child's namespace equals the
    launcher's own six-hour-restart child's but for three keys that are inert on a resume (`batch_size`,
    `allow_nonproduction_arch`, `run_name`);
  - the optimizer and weights phase 2 LOADS are tensor-equal to what the stop SAVED; the learning rate resumes at the
    saved value; the entropy coefficient, clip range, matchup specification and team mix are the same before and
    after; the pin record stays one entry from step 0; lineage and `original_command` do not change; every
    checkpoint written before the stop is byte-identical afterwards;
  - what DOES change, as at every restart: the environment's seeds are a function of `--seed` and the step the
    process started at, so the games after the stop differ from the ones a run-through would have played; and a
    stop at a target trains on its last rollout, where a six-hour restart saves without training on it.
  - the checkpoint the 50M look reads (§5.1) is written BEFORE the run stops, during phase 1's last rollout: it holds
    the policy one update before `final_model.zip`, in the phased block and the fallback alike.
- **The fixed fallback.** If §13 item 6 (the stop-and-resume check at the pin) is not green at launch, the twelve
  runs launch straight to 100M with `python -m main.b1.arms describe --block fallback --pin <PIN>`. **Under the
  fallback the 50M look is REPORTED and stops nothing**: it needs all twelve runs at 50M, which first holds midway
  through the twelfth run, when a stop could save at most half a run; and it can then be played only on CPU (≈ 27
  h), because the card is training. Which block launched is recorded in §18. The looks' checkpoint rule (§5.1) is
  the same under both blocks.
- **Restarts.** The launcher restarts each child every 6 h, as for every production run.
- **No run of the twelve is thinned before §9's reading is closed.** The looks read the 1M checkpoints (the
  equal-compute look at a step fixed only by the pilot, §13), and phase 2 resumes with the self-play pool the stop
  left; the standard thin plan would cut both. Disk: ≈ 100 checkpoints a run, ≈ 55 MiB each at width 128
  (`rb_x60t_s3501`'s) and 73 MiB at width 256 (the smoke's WB zip), so ≈ 75 GiB for the twelve runs; the launcher's
  dry run sizes the wide arms from a 128-wide checkpoint and understates them.

## 5. Meter 1, which decides: the head-to-head cross

### 5.1 The cells

- **54 cells a look:** every run against every run of another arm, once (4 arms, 6 arm pairs, 3 × 3 runs each).
  The arm later in (C, W, Br, WB) is the player; the other side's score is 100 − score.
- **Each cell:** 1,000 mirrored pairs on home72 and 500 on each of H, F and P72; both sides greedy (the deployed
  policy); one engine, the pin's; `--seed 0`; oracle reveal off. 270,000 games a look.
- **Which file a run plays at a look:** the first `checkpoints/checkpoint_<N>_steps.zip` with N at or after the
  look's step and below the look's step + 1,000,000. Never `final_model.zip`, so the phased and the fallback block
  read the same bytes.
- **Views.** A cell's score on a view is a fixed weighted mean of its panel rates: **N** = ½ home72 + ⅙ H + ⅙ F +
  ⅙ P72 (the owner's exchange rate r = 1 between home and unfamiliar teams, `../../../STATUS.md` §6.4); **F** =
  forum72 alone; **HF** = ½ home72 + ½ forum72; home72, U, H, P72 alone are reported.

### 5.2 A factor's statistic

For a factor and a view, rows = the factor's six ON runs, columns = its six OFF runs, 36 cells.

- **Δ̂** = the mean of the 36 cell scores − 50.
- **Variance.** A run's row mean is its mean score against all six OFF runs. Within one ON arm the other factor is
  constant, so the sample variance of that arm's three row means estimates the seed variance free of the other
  factor's effect. s²_rows = the mean over the two ON arms of that within-arm variance, **each floored at 1.76²**
  (the measured seed SD, §11.1: a lucky small variance from three seeds must not pass). s²_cols likewise over the
  two OFF arms. **V̂ = s²_rows / 6 + s²_cols / 6**, on **8 df** (two per arm), Student's t = 1.860. (In general, at
  n runs an arm: V̂ = s²_rows / 2n + s²_cols / 2n on 4(n − 1) df; the registration's n = 2 gave / 4, 4 df, 2.132.)
- **The interval** is Δ̂ ± 1.860 · √V̂, two-sided 90 %. Its half-width is never below 1.89 pp (all four variances at
  the floor; 2.653 at two runs); its simulated median is 2.14 pp on N and 2.19 pp on F (§11.2).
- A bound within 0.005 pp of the threshold it is compared with FAILS that comparison and is named `at_boundary`
  (root rule 8: the conservative class, deterministically).
- **The assumption.** The 8-df t is exact when the four arms share one seed variance. If one arm's seed SD is
  several times the others', each 5 % tail grows (to ≈ 5–7 % in §11.2's cases); nothing here tests for it, and the
  four within-arm variances are printed with every statistic.
- Code: `main.b1.cross.factor_stat`, which takes any equal number of runs an arm. `power_matrix_n3.py` classes
  every simulated draw twice, with the rule code and with its own transcription of the formula above (0 mismatches
  in 448,800 at three runs; the registration's `power_matrix.py`, 0 in 624,800). That checks the transcription; it
  is not an independent validation of the formula.

### 5.3 The 100M decision, per factor

Classes, tested in this order on the factor's DECIDING view:

| class | condition | reads as |
|---|---|---|
| **WIN** | lo > 0 | the factor makes a stronger agent at 100M |
| **LOSS** | hi < 0 | it makes a weaker one |
| **NO-USEFUL-GAIN** | hi < +4.0 | any gain is below the +4 pp that would pay for the arm |
| **UNDECIDED** | otherwise | the interval admits both a useful gain and none |

- **Width is decided on N.** Its ON and OFF sides each hold one breadth-trained arm, so the overlap between
  `n1_proc_v1` and the H and P72 panels (hazard M4) cancels in width's contrast.
- **Breadth is decided on F alone.** 62 % of H's and 56.5 % of P72's full team sets are in `n1_proc_v1`, so a
  breadth-trained run meets its own training teams there; forum72 is the one unfamiliar panel it has not seen.
  - **GAIN** = breadth's class on F is WIN.
  - **The net rule** (the owner's r = 1): a breadth WIN stands only if **Δ̂_home72 + Δ̂_F > 0** (the same statistic's
    point estimates on the two panels; a sum within 0.005 pp of zero fails). A WIN that fails it is
    **WIN-NET-NEGATIVE** and is not adopted.
  - **Written before any outcome: the in-house home72 meter alone never vetoes a generalisation lever.** Breadth's
    home72 statistic is reported as its cost; no class is read from its interval; a negative home72 estimate, however
    clear, changes nothing unless it makes the sum above negative. The net rule is the ONLY home-team cost this
    registration recognises.
- LOSS, NO-USEFUL-GAIN and UNDECIDED for breadth are read on F exactly as for width on N.

### 5.4 The interaction (REPORTED; it decides nothing)

- With m(A, B) the mean of the nine cells of arm A against arm B: **Î = ½ [(m(WB, Br) − m(W, C)) + (m(WB, W) −
  m(Br, C))]**: how much more width is worth with breadth on than off, estimated from both ways of pairing the four
  arms. Each run enters through ONE per-run quantity u: its mean score against the two arms that differ from its
  own in exactly one factor (for a WB or a C run: against W and against Br; for a W or a Br run: against C and
  against WB), which a run's own strength moves one for one. V̂ = the sum over the four arms of the within-arm
  variance of u (not of §5.2's row means), each floored at 1.76², divided by 3 (the runs an arm); on 8 df.
- Classes: SYNERGY (lo > 0), ANTAGONISM (hi < 0), NOT-SHOWN, **read on N**; the estimate and interval are also
  printed on F, without a class.
- **It is resolved only when large:** its half-width is never below 3.78 pp and its median is 4.26 pp (§11.3;
  5.31 and 6.09 at two runs). It is a point estimate with an honest interval; a NOT-SHOWN is not evidence of
  additivity.
- The six simple effects (W, Br, WB each against C; WB against Br and against W; Br against W) are reported with
  4-df intervals (half-width at least 3.06 pp).

### 5.5 The team-cluster bootstrap (REPORTED; it decides nothing; Amendment 1)

§5.2's interval treats the RUNS as the sample and a panel's 72 teams as fixed: it answers "would other seeds
agree?". Whether another 72 teams would agree is reported beside every full look, and changes no class.

- **Tool:** `python -m main.b1.team_bootstrap --work <WORK_DIR>` → `<WORK_DIR>/result/team_bootstrap.json`. The
  look's driver runs it after the read; its exit never changes the driver's.
- **What is resampled.** The ledger banks no per-game row: each batch of a cell banks a per-TEAM tally (each side's
  games and wins by the team it piloted). A cell's score is exactly 50 + 50 · Σ d_t / Σ g_t over the panel's teams,
  with g_t the games the player piloted team t and d_t the player's wins piloting t minus the opponent's wins
  piloting t. The tool refuses a cell whose tallies do not reproduce the ledger's score and a factor whose tallies
  do not reproduce the registered estimate. One draw resamples each panel's teams with replacement: ONE draw shared
  by every cell of the panel, the panels drawn independently, the runs held fixed. 10,000 draws, seed 20261110.
- **What it prints**, per factor on the view the look reads it on: the team SE and percentile interval; the
  registered interval and class; a COMBINED interval, Δ̂ ± t · √(V̂ + V_team) at the registered df, with the class
  it WOULD give and whether that differs (`class_moves`); for breadth, the share of draws whose net stays above
  zero; and the team SE on every view.
- **Its limits.** The combined variance counts the game noise twice, so it is an upper bound on "seeds and teams
  both resampled", never a second verdict. Clustering is one-way, by the team the WINNER piloted, not by the pair of
  teams a game was played on. A team that sits on two panels is drawn on each independently. A survivor look is
  refused (not built).
- **A `class_moves` goes to the owner beside the outcome and acts on nothing**: §5.3's class stands.

## 6. Meter 2, which confirms: Kakuna, clustered by team

- **Games.** Each run's 100M final plays Kakuna on H, F and P72, 720 games a panel (unit seeds 0–35), 25,920
  games. No Kakuna games on home72. Spec: [`read_spec_kakuna.json`](read_spec_kakuna.json) (read
  `boundary1_kakuna_2026-11-09`, rule `b1_kakuna`, `src/main/b1/kakuna_rule.py`). The committed spec names the
  twelve runs; its `pin` is filled by §18's re-pin record (without one it is reviewed with `check-spec
  --pin-pending` and plans nothing). The rule takes any
  number of runs an arm (the seed variance pooled on Σ(n − 1) df) and is not changed.
- **Contrasts.** CONFIRMING: **`width_U`** = ½(W + WB) − ½(C + Br) on U, and **`breadth_F`** = ½(Br + WB) − ½(C +
  W) on F. REPORTED: `breadth_U`, `width_F`, and `interaction_U` = WB − W − Br + C on U (the full difference of
  differences, the same scale as §5.4's Î).
- **The interval** is analytic and two-way, computed once for each of the two team clusterings of record
  (`96adb152c`'s addendum): by OUR team, and dyadic (a team is one cluster in either role). With V_S the pooled
  within-arm seed variance of the contrast, V_T the team-cluster sandwich variance across the twelve runs and V_TS
  the same sandwich with every cluster split by run: **V = max(V_S, V_TS) + max(0, V_T − V_TS)**. Satterthwaite
  df; two-sided 90 %; **the WIDER of the two schemes' intervals decides.** A tied game counts as a non-win. The
  lane deals teams with replacement, so a panel is not balanced by team (the record reports each panel's design).
  Classes: POSITIVE (lo > 0), NEGATIVE (hi < 0), SPANS-ZERO, with the same 0.005 pp boundary rule; INCONCLUSIVE if
  any run has fewer than 95 % of its games on a panel or more than a quarter of a panel's games ended by timeout.
- **REPORTED beside it:** two team × seed bootstraps on one shared index set (10,000 draws, seed 20261109). The
  draft named the bootstrap as the statistic; a seed bootstrap has three distinct resamples an arm at two seeds
  and ten at three, and it still understates a large seed spread (§11.4), so the analytic interval is the
  registered one (deviation, §17).
- **What it does to a 100M outcome** (`main.b1.cross.confirm`). It never changes the class.

| in-house outcome | Kakuna contrast | label | goes to the owner |
|---|---|---|---|
| WIN | POSITIVE | CONFIRMED | no |
| WIN | SPANS-ZERO | UNCONFIRMED | no |
| WIN | NEGATIVE | IN-HOUSE-ONLY | **yes** |
| anything else | POSITIVE | KAKUNA-ONLY | **yes** |
| anything else | NEGATIVE or SPANS-ZERO | NO-CONTRADICTION | no |
| any | INCONCLUSIVE (games unplayed, short or timed out) | **UNREAD** | **yes**, if it cannot be finished |

- **UNREAD is not a label to act on.** An unfinished Kakuna read is finished (the lanes resume until no unit is
  unplayed) or replayed; §9 acts on nothing meanwhile. Only a read that cannot be finished goes to the owner.
- **The files differ by design:** the Kakuna read plays each run's `final_model.zip` (at or after 100M, settled),
  the cross its first checkpoint at or after 100M. Both are the run within one rollout of 100M.
- **The finals are copied before anything continues.** `python -m main.reads plan` copies the twelve finals into
  the read's state and every unit re-hashes its copy. It is run when phase 2 ends; no run is resumed past 100M
  (§9) before that copy exists, so the read can never play a later final as "the 100M final".
- **After a 50M STOP-HARM** fewer than twelve runs reach 100M and this spec cannot plan. No Kakuna read is
  registered for that case (§8).
- Its resolution is §11.4: at three runs a cell it finds, four times in five, a width gain on U of ≈ 3–4 pp and a
  breadth gain on forum72 of ≈ 4–5 pp. It can contradict a large in-house effect; it cannot find a +2 pp one
  alone, and it cannot confirm a breadth gain much below the +4 pp bar.

## 7. Reported, never a verdict

- **Curve dominance** on each run's own snapshot ladder (`<run>/snapshot_ladder/ladder.json`, ± 10 Elo), compared
  across runs only at matched snapshot COUNT (`python -m main.elo compare`), the newest node excluded. A factor
  DOMINATES iff its ON arms' mean is above its OFF arms' at every matched count from 30M to 100M and at least five
  of its six ON runs end above the OFF runs' median (three of four at registration). Ladders of different runs meet
  different opponent pools: this is pace evidence.
- **The 75M look**: the same cross at 75M, played with the 100M look. No class.
- **The equal-compute look (EQ):** the wide arms at an earlier step against the narrow arms at 100M, the same 54
  cells. The step is fixed BEFORE launch from §13 item 4's measured step-time ratio ρ: **eq step = 1,000,000 ×
  ⌊100 / ρ⌋** (at most 99M), written into §18 when the pilot lands. **Measured 2026-11-12: ρ = 1.392, so the EQ
  step is 71,000,000** (§18, slots S1 and S3; the look takes `--eq-step 71000000`). No class: the entity toy led
  at equal compute and lost at its plateau (`UNDERSTANDING.md` §4.9), so this is a cost statement. The realised GPU-hours of each run
  are reported beside it.
- **Every factor on every view** (N, home72, U, H, F, P72, HF), with intervals; breadth's on H, P72, U and N carry
  the M4 overlap and are labelled so.
- **The control against X26's snapshot at the matched step**, for continuity with the previous lineage (different
  observation: E13 and the mechanics rounds landed since; a difference is not attributable).
- **The learning-rate report** (Amendment 8, §18), beside the 50M and the 100M outcome: `python -m
  main.b1.lr_report` on all twelve runs. Per run, the geometric-mean learning rate over the second half of the
  steps, the rung held at the look's step, the summed `train/approx_kl` and the median of `train/approx_kl` /
  LR²; per factor, the ON / OFF ratio of each with its 90 % interval; and once, at 50M, the weights'
  root-mean-square displacement from 30M to 50M by module group. No class.

## 8. The looks

| look | when | what is read | consequence |
|---|---|---|---|
| **50M** | after phase 1 (all twelve at 50M) | each factor's HARM view | **STOP-HARM** iff hi < −2.0; else CONTINUE (REPORTED only under §4's fallback) |
| 75M | with the 100M look | everything, REPORTED | none |
| **100M** | after phase 2 | §5.3's classes, §5.4, then §6's labels when the Kakuna read lands | §9 |
| EQ | with the 100M look | §7, REPORTED | none |

- **The 50M harm stop is the only early rule, and it only stops.** No class at 50M can adopt, retire or extend.
  At a true effect of zero it fires in 0.0–0.3 % of simulations (§11.2), so it costs the 100M look nothing there.
  It is not free for a factor that is behind at 50M and would be ahead at 100M: that factor is stopped and never
  read (§16).
- **Harm views.** Width: N. Breadth: **HF** = ½ home72 + ½ forum72, the same sum the net rule reads (Δ̂_HF = half
  the net). So breadth is stopped only when its net at 50M is below −4 pp with 95 % one-sided confidence, never by
  home72 alone. (A registrar's choice, flagged in §17.)
- **After a STOP-HARM of a factor, NO class is read at 100M, for either factor.**
  - Its two ON arms get no phase 2 (width: W and WB; breadth: Br and WB). The stopped factor is recorded as
    STOPPED-FOR-HARM at 50M: its from-scratch arms are not continued. That is not a LOSS at 100M and claims
    nothing about 100M (§16).
  - The other factor's surviving comparison (W against C, or Br against C) is played at 100M and 75M with `look
    plan --survivor <that factor>`: 9 cells a panel, three runs against three. Its simple effect is REPORTED on
    every view with a 4-df interval (half-width at least 3.06 pp; for breadth, with the net's point estimate), under
    the outcome `NO-CLASS`, and goes to the owner (its default: §18 Amendment 6 item 1).
  - Why still no class: at registration two runs against two found a +4 pp effect one time in six, and a class
    there would have been decided by noise. Three against three find it about six times in ten at a seed SD of 1.76
    and four in ten at 2.5 (§11.5), so a class is now arguable; Amendment 1 moves no class rule, and registering
    one is the orchestrator's decision, by an amendment before the 50M look (Amendment 6 item 2 registers none). No
    Kakuna read is registered for this case.
  - If both factors stop, only the control continues.
- **Where the 50M look is played.** It gates phase 2, so it is played on the card between the phases (≈ 2 GPU-h,
  §12). On the three agent cores it takes ≈ 27 h with the card idle; that is the fallback, not the plan.
- **A look is planned and read by code** (`python -m main.b1.look`, driven by [`looks/drive_look.sh`](looks/drive_look.sh);
  both from the kit commit, the games from the pin: Amendment 4).
  It refuses to plan unless every run passes §10's guards. It reads INCONCLUSIVE, never a class, if:
  - any cell on any panel is missing, duplicated, or not OK by the ledger's rule;
  - any cell holds a number of completed pairs other than the registered one (fewer OR more: no games are added
    to a look);
  - more than a quarter of any cell's games are drawn (§10);
  - any row was played at another commit than the pin, or on another team set than its panel's, or the look's
    rows name more than one device or backend (a near-tie greedy decision can differ between CPU and CUDA, so a
    look is played on ONE device).
- **Ledger.** One family a panel, `b1_scratch_h2h_<panel>`; one request a look and panel, `b1_<look>_<panel>`
  (for example `b1_50m_forum72`); the EQ look's request carries its step (`b1_eq71m_<panel>`; this example read
  `b1_eq61m_<panel>`, the name at the guessed ρ, until Amendment 6 item 5) and a survivor
  look's its factor (`b1_100m_breadthonly_<panel>`); protocol `gen3_eval_protocol_v1_h2h`.

## 9. What each outcome does

A WIN is not an adoption. It selects which runs continue to the plateau; the plateau candidate against P\* is its
own registered read (each at its own pin, Kakuna on U, clustered by team). **§18 Amendment 6 registers the
continuation (item 3) and that read (item 4).**

**The order of reading, fixed here:**

1. **Nothing acts before the confirming meter.** No row below acts, and no run is resumed past 100M, until the
   Kakuna read's record exists and neither factor's label is UNREAD (§6).
2. **Owner rows first.** If ANY row marked *owner* applies to either factor, the whole outcome goes to the owner
   and no other row acts. **Since Amendment 6 (§18, item 1) that holds for a 72-hour veto window: the owner is
   notified, and each owner row's DEFAULT acts after the window unless the owner has ruled.**
3. **Otherwise each factor's own row applies**, and the cell that continues is set by which factors read WIN:
   width alone → W; breadth alone → Br; both → WB; neither → C.

| 100M outcome | action |
|---|---|
| **WIN** (for breadth: with the net rule passed) | The factor is in the continuing cell (rule 3). The cell's three runs continue to the plateau (`python -m main.plateau tick`; order, stop rule and bound: §18 Amendment 6 item 3). |
| **LOSS** | The factor is retired from scratch as specified (this width under this recipe; this corpus at this share). |
| **NO-USEFUL-GAIN** | **Not shown at this size**: no gain of +4 pp at 100M with three runs a cell. The factor is not carried forward by this experiment. It is never recorded or quoted as retired, nor as "no effect" (§16). |
| neither factor WIN, no owner row | The control is BOUNDARY-1's lineage; its three runs are the candidates, continued as the WIN row's (Amendment 6 item 3). |
| *owner:* **UNDECIDED**, either factor | With the intervals and no pre-priced option (below). |
| *owner:* **WIN-NET-NEGATIVE** (breadth) | Not adopted, not retired: reported with its cost and gain. |
| *owner:* both WIN and the interaction reads **ANTAGONISM on N** | The choice of cell. |
| *owner:* IN-HOUSE-ONLY or KAKUNA-ONLY (§6), or an UNREAD that cannot be finished | Before any action. |
| *owner:* a **STOP-HARM** at 50M (§8) | No class for either factor; the survivor's reported simple effect. |
| *owner:* INCONCLUSIVE, or any §10 hazard | No adoption. |

**Every *owner* row above has a default since Amendment 6** (§18, item 1's table): UNDECIDED width keeps the
lineage at 128, UNDECIDED breadth keeps it on the pool, and no default adopts a factor that did not read WIN or
retires one that did not read LOSS. The owner's veto is the 72-hour window.

**No extension is registered (Amendment 1).** The registration priced ONE option after an UNDECIDED: a third seed in
every arm (≈ 104 GPU-h), read as a second stage. That seed is now in the design from the start, so the option is
spent and the three-run class is read ONCE. An UNDECIDED at three runs goes to the owner with both factors'
intervals (and, since Amendment 6, with item 1's default). A fourth seed an arm would cost ≈ 104 GPU-h more; that figure is quoted for scale, not registered, and
such a step would need its own amendment (seeds, a fresh scan, the kit's seed table, and its error rates as a
two-stage rule) before any of it is played.

## 10. Validity, exclusions, replacement, holds

- **A run counts at a look iff** (`main.b1.look.check_run`, all checked from the run's own records):
  its look checkpoint exists and its sidecar's step equals the file's; the run and the checkpoint carry ONE pin
  entry, the registered pin, from step 0; its lineage role is `fresh` with no fork parent; its immutable
  `original_command` is token for token the registered argv of its arm and seed (at either phase target);
  the last process still ran ten epochs at `ent_coef` 0.0125 (the run's metadata, its recorded arguments and the
  checkpoint's sidecar all say so) with the arm's `d_model`, `trunk_ffn_dim`, `team_mix` and `team_mix_sides`; and
  its K9(b) read through the look checkpoint's step is PASS (the next bullet). Across the look: one torch version and one init thread count (every fresh build records
  a thread count of 1, so that half cannot fire: §13 item 9), and no two runs with the same
  bytes; and every run's last process records the same public `cli_args` as the first control run's, except its
  own keys (`model`, `run_dir`, `run_name`, `seed`, `steps`) and its arm's lever keys, so any other knob that moved
  in one run and not in the control refuses the plan. Ten recorded keys are rewritten by ANY resume to the parser's
  default or an "inherited" label (`arch`, `batch_size`, `n_steps`, `unified_moves`, `unified_damage`,
  `allow_nonproduction_arch` and four `*_source` labels; measured on the kit's smoke, §4): those are compared only
  between two last processes of the same kind (fresh, six-hour restart child, typed resume), and the rollout shape
  they stand for is compared where a resume cannot rewrite it, `metadata.json`'s top-level `batch_size` and
  `n_steps`, which must equal the control's in every run. REPORTED in the driver's log beside these guards, never a gate: `python -m main.sidecar_audit
  --strict` and `python -m main.checkargs models/<run>` on every run of the look.
- **K9(b) is judged by the look, not by the trainer (Amendment 2).** Every run trains under `--behaviour-check
  warn`: at a behaviour-policy violation the trainer logs, runs its bounded scan and continues, where `fatal`
  would stop a 100M fresh run on one threshold crossing (X26 first crossed 1e-4 near 137M; the X35 forks train
  under `warn`). The judged read is `main.b1.look.k9b_read`, by X35 AM-6's rule (`main.x35.batch.judge_k9b`): on
  the rows it reads, the judged maximum below 1e-3 AND the 99th percentile below 1e-4, with X35's boundary
  band; the required tag family present; no non-finite row and no non-finite FATAL line in any generation of the
  child's full log; a full child log present. Verdicts PASS / VOID / INCONCLUSIVE; only PASS lets a run count. The
  ceilings are X35's and were NOT re-derived for fresh runs or for width 256.
  - **Where it is read:** at the early check, on the rows through 1M; at every look, for each run, on the rows
    through the look checkpoint's own step (not PASS ⇒ `look plan` exits 3 and no game is played); and at each
    run's END, on every row it wrote (§14's arm-end command, all twelve runs, after phase 2 and BEFORE the Kakuna
    `plan`). Every record goes into §18.
  - **VOID** ⇒ the run is "lost to its lever" (below): not a replacement cause, seed 5109 is not spent. The look
    that refuses is not played: it is INCONCLUSIVE and goes to the owner with every run's K9(b) record, the
    simple effects that remain REPORTED and unclassed.
  - **A look already read stands.** An arm-end VOID whose fires all lie on rows after the 100M look checkpoint's
    step leaves the 100M look standing and holds the Kakuna read (UNREAD, to the owner): the Kakuna read plays
    `final_model.zip`, which those rows trained.
  - **INCONCLUSIVE** (a missing record: no rows of the required family, no full child log) is repaired from the
    run's own records and re-read; it is never waived. If it cannot be recovered it is treated as VOID.
  - An early-check exit 3 on K9(b) stops that run before the next launch, like any other early-check refusal.
- **The early check, one run at a time (Amendment 1).** As soon as a run has written its first checkpoint
  (1,000,000 steps), from a clean checkout of the KIT commit (Amendment 4; `--pin` is still the launch pin):
  `python -m main.b1.look check-run --arm <C|W|Br|WB> --seed
  <seed> --pin <PIN>`. It applies the per-run guards above to that checkpoint (`check_run` with `expected_levers`
  resolved by the pin's own parser, which the kit commit carries byte for byte) and the K9(b) read on the rows
  through that checkpoint, and prints a JSON
  record. Exit 0 is required. Exit 3 stops the run and goes to
  the orchestrator before the next launch: a wrong argv then costs an hour, not a run (the replacement rule below
  applies). Exit 2 is a seed that is not the arm's. The JSON goes into §18 with `git rev-parse HEAD` of the main
  checkout at that launch: main's launcher starts every run and main may move during the campaign, while the pin
  fixes only the child's code. The check cannot see the across-look guards (one torch version, recipe drift against
  the control); those first run when the 50M look is planned.
- **A parity-gate FATAL, in any arm (Amendment 1).** If a run's child stops on a FATAL of a compile-parity or
  opponent-parity gate (`src/agents/model/opponent_parity.py`, `compile_control.py`; X60-T's `s3501` took one on a
  healthy run, 2026-11-06): ONE same-pin resume of that run is allowed, in its own folder, from its last
  checkpoint, to the phase's target, recorded in §18 with the FATAL's text. A second FATAL of the same run holds
  the campaign. A re-pin to fix a gate is the orchestrator's decision, recorded as an amendment, and it REPLACES
  the affected run or runs from scratch at the new pin; a look refuses a set of runs on more than one pin, so that
  amendment also says what becomes of the runs already trained and names the seeds and folders. A parity FATAL is
  not one of the two replacement causes below and does not spend seed 5109.
- **A startup fit refusal, in any arm, at any start (Amendment 3).** The memory fit check runs at every start of
  a run on the card (the first launch, each six-hour restart, the phase-2 resume) BEFORE that process trains a
  step. A refusal there (`UpdateWontFit`, the child's exit 3) is a START FAILURE: not a FATAL of the bullet above,
  not a VOID, not "lost to its lever" and not a replacement cause; it spends neither that bullet's one resume nor
  seed 5109. The operator records it and starts the SAME segment again from the same checkpoint on the same pin;
  a repeat on an otherwise empty card HOLDs that run for the orchestrator. §18 Amendment 3 holds the rule, what
  the launcher does and the three retry forms. The list below keeps its meaning for an out-of-memory failure
  AFTER a segment's first training step: that one is "lost to its lever".
- **An unsaved stop, in any arm (Amendment 5).** At the launch pin a SIGNAL that reaches the child during a
  compiled learner update can kill it with a `[CompileSentinel] FATAL` (the child's exit 3) and no save. The
  registered flow sends none (a six-hour restart and a run's end at its `--steps` target are the child's own); an
  operator's stop, the early check's stop, a GPU-window pause and the launcher's overrun fallback do. Such an
  UNSAVED STOP (main's launcher exits 9 and logs `🛑 UNSAVED stop`; or the sentinel FATAL follows a stop signal
  and no `final_model_interrupted.zip` was written) is not a FATAL of the parity bullet above, not a VOID, not a
  start failure, not "lost to its lever" and not a replacement cause; it spends neither that bullet's one resume
  nor seed 5109. The run stands at the checkpoint `latest.txt` names. If the stop was not meant to end the run it
  is resumed on the same pin from that checkpoint by Amendment 3's form (c); a stop that was meant to end or HOLD
  it is recorded and nothing more. Either way the record goes into §18 (slot S8). §18 Amendment 5 holds the rule.
- **Replacement, by a closed list.** A run is replaced by seed 5109 in ITS OWN arm, from step 0, only when it
  cannot reach a look for one of these two causes:
  - its files are lost or unreadable (a disk or filesystem fault, a corrupt checkpoint it cannot resume from);
  - it was launched with an argv other than its registered one (an operator error, which the guard above
    catches).
  **Anything else is "lost to its lever"**, including a NaN or divergence, an out-of-memory failure at the arm's own
  width, a failure to load the corpus, and a K9(b) VOID (Amendment 2). The cause is written into §18 by the orchestrator before any look that
  would contain the run is read. The look then takes `look plan --replace <the registered seed that 5109 replaced>`
  (for example `--replace 5103`). One replacement exists, for twelve runs now; a second loss goes to the owner.
- **A run lost to its lever is the result**: not replaced, reported. The factor statistics need equal runs an arm,
  so that look is INCONCLUSIVE and goes to the owner with the simple effects that remain, REPORTED and unclassed.
- **A timeout is never an outcome.** `main.h2h` ends a game at the declared turn limit and records it as a DRAW,
  half a win to each side; it records no aborted games. A cell with more than 25 % of its games drawn therefore
  makes the look INCONCLUSIVE, and `verdict.json` carries each panel's drawn share and its worst cell's. The
  Kakuna read applies its own quarter per panel to timed-out games. **If the rule trips** (the pre-launch review
  found no remedy registered; its worst cell on record is 2.62 % drawn): the look stays INCONCLUSIVE and goes to
  the owner with the drawn shares. No cell is replayed at another turn limit and no drawn game is dropped or
  rescored, except by an amendment written before the replay (after the first look, the owner's: header).
- **No game is excluded for its outcome.** No panel, cell, seed or look is added after a look is read.
- **Every "goes to the owner" in this section has a default since Amendment 6** (§18, item 1's last row): no
  adoption, no retirement, no class, no game replayed or added, a second loss not replaced; whether the remaining
  phases and looks run is the orchestrator's recorded decision, and nothing of BOUNDARY-1's launches before it.
- **HOLD before every resume (Amendment 6 item 8): the run's own torch.** A resume's `--dry-run` must print `run
  torch   : 2.8.0+cu126` and an `interpreter :` line at torch 2.8.0+cu126; `--allow-torch-switch` is never typed.
  A save under another torch appends a second pin entry, and the guard above then refuses the run at every later
  look, with no replacement cause to cover it.
- **HOLDs before launch** (the registration is re-read, not launched, if either holds): X60-T reads
  ADOPT-CANDIDATE (human teams would then enter the base of every run); the owner changes `ent_coef` after X67.
  **Both are closed (Amendment 2).** X60-T read NO-TRANSFER, final (`75abf79d8`, 2026-11-11): the HOLD fired only
  on ADOPT-CANDIDATE, and the breadth arm's corpus and share are unchanged. The owner decided `ent_coef` (0.0125
  for this experiment, 2026-11-11) and this file was re-read for it: Amendment 2 is that re-reading.

## 11. Power, registered honestly

Simulation (Amendment 1, three runs an arm): [`power_matrix_n3.py`](power_matrix_n3.py) →
[`power_matrix_n3.log`](power_matrix_n3.log), 50,000 draws a row, with game noise by view (cell SD 0.68 pp on N,
1.05 on home72, 1.48 on a 500-pair panel) and the registered rule. It imports the registration's own helpers, so
the score model is the same. The registration's two-run tables are [`power_matrix.py`](power_matrix.py) →
[`power_matrix.log`](power_matrix.log), kept as the record and quoted below only where a row says so.
Every row assumes what §5.2 assumes (independent runs, one seed variance in all four arms) unless it says otherwise.

### 11.1 The seed SD is the unknown that sets everything

- Measured: **1.76 pp**, pooled over 14 arm groups of FRESH 15M production-family runs (range 0.60–3.09; 90 nominal
  df that overstate it, the groups share seeds). [`seed_spread.log`](seed_spread.log).
- **Measured at `ent_coef` 0.05** (every group above trained at it); the runs here train at 0.0125 (Amendment
  2). UNVERIFIED that the spread is the same there. The floor does not move: Amendment 2 moves no bar.
- **UNVERIFIED at 100M.** Every row is at 15M; the one deeper hint is three toy seeds, 0.67 pp at ≈ 47M and 1.82 pp
  at 100M. Hence the floor at 1.76 and the 2.5 and 3.1 columns.
- **UNMEASURED on forum72 alone**, the view that decides breadth: every measured cross is on home teams. A
  per-panel seed SD above the N-view's is plausible (72 unfamiliar teams, half the pairs).

### 11.2 One factor at 100M (three runs a cell)

| view, true seed SD | median half-width | P(WIN) at +2 / +3 / +4 / +5 / +6 pp | at 0: NO-USEFUL-GAIN / UNDECIDED | false WIN / false LOSS at 0 |
|---|---|---|---|---|
| **N (width), 1.76** | 2.14 | 0.42 / 0.77 / **0.95** / 1.00 / 1.00 | 0.93 / 0.03 | 0.02 / 0.018 |
| N, 2.5 | 2.71 | 0.30 / 0.56 / **0.78** / 0.92 / 0.98 | 0.75 / 0.18 | 0.04 / 0.035 |
| N, 3.1 | 3.28 | 0.25 / 0.44 / **0.63** / 0.80 / 0.91 | 0.60 / 0.32 | 0.04 / 0.042 |
| **F (breadth), 1.76** | 2.19 | 0.40 / — / **0.94** / — / 1.00 | 0.92 / 0.04 | 0.02 / — |
| **F, 2.5** | 2.76 | 0.30 / — / **0.77** / — / 0.98 | 0.73 / 0.20 | 0.03 / — |
| F, 3.1 | 3.31 | 0.24 / — / **0.62** / — / 0.91 | 0.58 / 0.33 | 0.04 / — |
| N, 1.76, two runs a cell (the registration, `power_matrix.log`) | 3.04 | 0.19 / 0.44 / 0.72 / 0.90 / 0.97 | 0.72 / 0.27 | 0.01 / 0.009 |

- **In words.** The design finds a +4 pp effect about nineteen times in twenty if the seed SD at 100M is what it
  was at 15M, about four times in five if it is 2.5 pp and five times in eight at 3.1 (at two runs a cell: seven in
  ten, one in two, two in five). It finds +3 pp three times in four in the first case. It still cannot find +2 pp
  reliably (0.42, with UNDECIDED 0.17; at a seed SD of 3.1 UNDECIDED is the likeliest reading of a true +2, 0.51).
  A true zero (N, 1.76) reads NO-USEFUL-GAIN 93 % of the time, UNDECIDED 3 %, WIN 1.8 % and LOSS 1.8 %. At two runs
  it read UNDECIDED 27 % of the time: that is what the third seed buys.
- **Breadth is the weaker read**: one 500-pair panel, an unmeasured seed SD, and fork evidence of a small effect
  (X61P: +0.55 pp against Kakuna on F, and −3.28 pp [−4.14, −2.43] in-house on home teams). If the fork evidence
  holds from scratch, the likeliest breadth outcome is NO-USEFUL-GAIN. This is registered knowingly: the
  alternative meter could not fire.
- **The 50M harm stop** (N): P(STOP-HARM) at a seed SD of 1.76 is 0.000 at 0, 0.019 at −2, 0.42 at −4, 0.78 at −5,
  0.95 at −6 and 1.00 at −8; at 2.5 it is 0.001, 0.036, 0.31, 0.56, 0.79 and 0.98. It catches a clear harm, not a
  mild one. The same numbers are its cost: a factor that is 4–5 pp BEHIND at 50M and would have led at 100M (a wide
  arm that starts slowly) is stopped 42–78 % of the time and never read (§16).
- **Breadth's 50M stop reads HF, half its net.** With seed effects shared across panels (seed SD 1.76),
  P(STOP-HARM) is 0.000 at a true (home72, F) of (0, 0) and of (−4, +4), 0.019 at (−4, 0), 0.42 at (−8, 0), 0.95 at
  (−12, 0) and at (−6, −6), 1.00 at (−16, 0); a home cost of −12 with an F gain of +4 stops 42 % of the time. With
  independent seed effects the same rows read 0.000, 0.000, 0.004, 0.51, 1.00, 1.00, 1.00 and 0.51. So breadth is
  stopped at 50M about half the time by a net of −8 pp and almost always by −12; X61P's fork cost (−3.28 on home
  teams) would stop it less than 2 % of the time.
- **An interaction does not bias a main effect's interval**: it shifts the main effect by half its size, which is
  what a main effect is (at registration: width +4 with interaction +6 reads +6.99, P(WIN) 1.00).

**Breadth as registered: the WIN on F and the net rule together** (seed SD 1.76; each cell is P(WIN, adopted) /
P(WIN-NET-NEGATIVE)):

| true (home72, F), pp | true net | seed effects shared across panels | independent across panels |
|---|---|---|---|
| (0, +4) | +4 | 0.94 / 0.00 | 0.94 / 0.00 |
| (−2, +4) | +2 | 0.83 / 0.11 | 0.88 / 0.06 |
| (−4, +4) | 0 | 0.50 / 0.44 | 0.50 / 0.45 |
| (−6, +4) | −2 | 0.17 / 0.77 | 0.09 / 0.86 |
| (−3, +6) | +3 | 0.93 / 0.07 | 0.98 / 0.02 |
| (−6, +6) | 0 | 0.50 / 0.50 | 0.50 / 0.50 |
| (−9, +6) | −3 | 0.07 / 0.93 | 0.02 / 0.98 |
| (−3.28, +2), X61P's fork cost with a +2 gain | −1.28 | 0.26 / 0.15 | 0.16 / 0.25 |
| (0, 0) | 0 | 0.02 / 0.00 | 0.02 / 0.00 |

- **Near a true net of zero the net rule is a coin flip**: a WIN is adopted half the time. At a true net of −2 a
  WIN is still adopted 9–17 % of the time, and at +2 it is refused 6–11 % of the time. The net rule compares point
  estimates; it is the owner's exchange rate applied to this sample, not a test that the net is positive.
- At a seed SD of 2.5 the same rows are in the log: (0, +4) 0.77 / 0.00, (−4, +4) 0.50 / 0.27 shared and 0.47 /
  0.31 independent.

**If the arms do NOT share one seed variance** (no true effect; width on N; seed SDs of C, W, Br, WB):

| seed SDs (C, W, Br, WB) | false WIN | false LOSS | NO-USEFUL-GAIN | median half-width |
|---|---|---|---|---|
| 1.76 in all four | 0.018 | 0.018 | 0.93 | 2.13 |
| 1, 6, 1, 1 | 0.055 | 0.054 | 0.56 | 3.15 |
| 0.5, 8, 0.5, 0.5 | 0.068 | 0.068 | 0.41 | 3.94 |
| 1, 6, 1, 6 (both wide arms) | 0.056 | 0.055 | 0.38 | 4.39 |
| 6, 1, 6, 1 (both narrow arms) | 0.054 | 0.056 | 0.38 | 4.40 |
| 1, 1, 6, 6 (both breadth arms) | 0.056 | 0.055 | 0.37 | 4.41 |

The floor makes the rule conservative when the arms are alike (false WIN 1.8 %, not 5 %); one arm several times
noisier than the rest brings each tail back to 5–7 %.

**No two-stage rule (Amendment 1).** The registration's table for its extension (read at two runs, extend an
UNDECIDED, read again at three) is part (10) of `power_matrix.log`. It no longer applies: the class is read once,
at three runs, and the first table's error columns are the whole rate.

**Multiplicity.** Two factors are each read two-sided at 90 % (5 % a tail); nothing is corrected for there being
two. With no true effect in either, the chance that a given factor reads a false WIN is 1.8 % at a seed SD of 1.76
and about 4 % at 2.5 to 3.1; the chance that at least one of the two does is at most twice that. The interaction,
the simple effects, the 75M and EQ looks, the team bootstrap and every non-deciding view are REPORTED and decide
nothing, so they add no decision error.

### 11.3 The interaction

Median half-width 4.26 pp at seed SD 1.76 (5.43 at 2.5). P(SYNERGY) 0.43 / 0.77 / 0.95 / 1.00 at a true +4 / +6 /
+8 / +10 pp (0.31 / 0.56 / 0.78 / 0.92 at 2.5); false SYNERGY or ANTAGONISM ≈ 0.02 each at zero (0.04 at 2.5). An
interaction of +6 pp or more would usually show; one the size of the +4 pp bar would not.

### 11.4 Kakuna, the confirming meter

Simulated at three runs a cell (Amendment 1: [`kakuna_oc_n3.py`](kakuna_oc_n3.py) →
[`kakuna_oc_n3.log`](kakuna_oc_n3.log) section 4, which runs the registration's `kakuna_oc.py` with twelve runs;
4,000 experiments a cell, a rate's Monte-Carlo error at most 0.008), on the registered design (360 deals × 2 games
= 720 games a run a panel) and the registered analytic interval at its 90 % level, under an ASSUMED team model:
our-team SD 10 pp, their-team SD 9 pp, team-by-arm interaction SD 5 pp. The seed SD on Kakuna is unmeasured, so
three values are shown.

| contrast | seed SD | false POSITIVE / NEGATIVE at 0 | P(POSITIVE) at +2 / +3 / +4 / +5 / +6 pp | median half-width | found 80 % of the time from |
|---|---|---|---|---|---|
| `width_U` | 1.0 | 0.034 / 0.035 | 0.62 / 0.92 / 0.99 / 1.00 / 1.00 | 1.60 | 2.6 pp |
| `width_U` | 1.5 | 0.042 / 0.045 | 0.51 / 0.82 / 0.95 / 0.99 / 1.00 | 1.87 | 2.9 pp |
| `width_U` | 2.5 | 0.043 / 0.056 | 0.32 / 0.53 / 0.74 / 0.90 / 0.97 | 2.78 | 4.4 pp |
| `breadth_F` | 1.0 | 0.021 / 0.023 | 0.28 / 0.56 / 0.81 / 0.95 / 0.99 | 2.73 | 4.0 pp |
| `breadth_F` | 1.5 | 0.025 / 0.030 | 0.29 / 0.55 / 0.77 / 0.92 / 0.98 | 2.78 | 4.2 pp |
| `breadth_F` | 2.5 | 0.039 / 0.047 | 0.24 / 0.43 / 0.63 / 0.80 / 0.91 | 3.20 | 5.0 pp |
| `width_U`, two runs a cell (the registration, `kakuna_oc.log`) | 1.5 | 0.030 / 0.033 | 0.33 / 0.57 / 0.79 / 0.93 / 0.98 | 2.52 | 4.1 pp |
| `breadth_F`, two runs a cell (the registration) | 1.5 | 0.014 / 0.017 | 0.14 / 0.28 / 0.48 / 0.70 / 0.85 | 3.92 | 5.7 pp |

- **What it means for §6's labels.** A true +4 pp width gain on U is CONFIRMED nineteen times in twenty at a seed
  SD of 1.5 pp and three times in four at 2.5 (four in five and one in two at two runs). A true +4 pp breadth gain
  on forum72 is CONFIRMED about four times in five at 1.0 to 1.5 and five times in eight at 2.5 (one in two at
  best at two runs). So at three runs CONFIRMED is the expected label for a gain of the bar's size, and an
  UNCONFIRMED WIN is weak evidence that the gain is smaller; it still changes no decision (§6).
- **Below the bar the meter cannot see breadth.** It confirms a true +2 pp on forum72 about one time in four, and
  the fork evidence there is +0.55 pp. An UNCONFIRMED breadth WIN therefore means the in-house meter decided alone
  (§16).
- **A contradiction is rare when there is none**: with no true effect the meter reads NEGATIVE at most 5.6 % of the
  time, and POSITIVE (the KAKUNA-ONLY owner row) at most 4.3 %.
- **At three runs the interval is no longer conservative.** Its coverage at a true zero is 0.93 / 0.91 / 0.90 on U
  and 0.96 / 0.94 / 0.91 on forum72 at a seed SD of 1.0 / 1.5 / 2.5, against a nominal 0.90 (0.97 / 0.94 / 0.91 on
  U at two runs). Across the log's five sensitivity models (section 2: smaller team effects, a larger or absent
  interaction; seed SD 1.5) it is 0.889 to 0.925 on U and 0.908 to 0.961 on forum72: on U about one point BELOW
  nominal in four of the five (Monte-Carlo error 0.005; 0.906 or better at two runs). The rule is not changed:
  this amendment moves no bar and the meter changes no class. Flagged in §17 item 28.
- **Why the bootstraps are REPORTED and decide nothing.** The literal team × seed bootstrap still under-covers
  when the seed spread is large: on U 0.93 at a seed SD of 1.5 pp and 0.86 at 2.5, against 0.90 (section 3; 1,000
  experiments; 0.88 and 0.78 at two runs).
- Every number here is conditional on the assumed team model; the read's own record reports the measured variance
  components, which replace the assumption after the fact and change no class.

### 11.5 After a STOP-HARM of the other factor

No class is registered there (§8). What the surviving three-against-three comparison would show, had the +4 pp
bar been applied to it (4 df):

| view, seed SD | median half-width | P(lo > 0) at +4 / +6 / +8 / +10 pp | P(hi < +4) at 0 |
|---|---|---|---|
| N (width's survivor), 1.76 | 3.28 | 0.61 / 0.93 / 1.00 / 1.00 | 0.60 |
| N, 2.5 | 4.20 | 0.43 / 0.75 / 0.93 / 0.99 | 0.41 |
| F (breadth's survivor), 1.76 | 3.46 | 0.57 / 0.90 / 0.99 / 1.00 | 0.56 |
| F, 2.5 | 4.37 | 0.41 / 0.72 / 0.91 / 0.98 | 0.39 |

It finds +4 pp four to six times in ten and +6 pp seven to nine times in ten (at two runs an arm: one time in six
and one in two to three). It still carries no class: Amendment 1 moves no class rule (§8).

## 12. Cost and timeline

Rewritten 2026-11-12 from the measured ρ = 1.392 (§18, slots S1 and S2, which show the arithmetic). The figures
this replaces were built on a guessed ρ of 1.65: ≈ 311 GPU-h (270–340) and ≈ 16 days.

| item | GPU-h | CPU | calendar |
|---|---|---|---|
| phase 1, twelve runs to 50M | ≈ 136 (6 × 9.48 + 6 × 13.20) | — | ≈ 5.7 days |
| phase 2, 50M → 100M | ≈ 145 (6 × 10.07 + 6 × 14.02) | — | ≈ 6.0 days |
| starts: ≈ 60 over the twelve runs | ≈ 20 if every one is cold (0.33 h each) | — | ≈ 0.8 days |
| four looks, 270,000 games each | ≈ 2.0 each under the GPU lock | or ≈ 27 h each on the three agent cores | between runs |
| Kakuna, 25,920 games | — | ≈ 180 lane-h | ≈ 60 h on 3 lanes |
| **to the decision** | **≈ 281 of training (210–281) + ≈ 20 of starts + ≈ 8 of looks ≈ 309** | | **≈ 15.4 days** |
| after a WIN: three candidates to the plateau | ≈ 154 for a wide cell, ≈ 111 for a narrow one (GUESS) | ≈ 45 lane-h | ≈ 6.4 / 4.6 days |
| Amendment 6 item 3's bound: the cell's three runs in 50M legs, at most four a run (to 300M) | at most ≈ 123 narrow, ≈ 171 wide (GUESS), + ≈ 2 / ≈ 3 of warm starts | the plateau ticks (cost UNVERIFIED) | at most ≈ 5.2 / ≈ 7.3 days |
| Amendment 6 item 4: the candidates' read against P\*, 8,640 games | — | ≈ 60 lane-h | ≈ 20 h on 3 lanes |
| not registered, for scale: a fourth seed an arm | ≈ 94 | ≈ 60 lane-h | ≈ 3.9 days |

- **The narrow figure is X26's measured hours, and it is the central one**: `rb_x26_s2601` took 4.40 / 9.48 /
  19.55 GPU-h to 25M / 50M / 100M (704 s per 1M steps over its first 100M). X26 carried five ride-along heads,
  predates E13 and trained at `ent_coef` 0.05; whether its hours include its own starts is UNMEASURED. They are
  kept because they hold what a pilot cannot: evaluations, a growing self-play pool and 100M steps of it.
- **The wide figure is the narrow one × ρ, with ρ = 1.392 MEASURED** (§13 item 4, at the launch pin, 2026-11-12:
  734.6 s per 1M steps at width 256 against 527.7 at 128, medians over 37 steady updates each between 0.3M and
  3.9M steps, `ent_coef` 0.0125, the self-play pool still empty; the update alone is 1.450×, the collection
  1.126×). It replaces the guess of 1.65 (1.3–1.9). 13.20 / 27.21 GPU-h to 50M / 100M a wide run. **UNVERIFIED
  that the ratio holds after the pool is seeded and late in training**: no steady row was read after the seed
  (it came at 4M, where the pilots stopped).
- **The interval's two ends are two different measurements.** Its LOW end, ≈ 210 GPU-h, prices all twelve runs at
  the pilots' own steady rates (14.66 GPU-h per 100M at 128, 20.41 at 256): early training, pool empty,
  evaluation and checkpoint time excluded, so it is a floor and not an estimate. Its HIGH end is the central
  figure, ≈ 281 (X26's hours and × ρ). The control pilot's rate is 25 % below X26's average over 100M and 17 %
  below X26's over its first 25M (634 s per 1M); which of the differences above accounts for that is UNMEASURED.
  Nothing prices a run slower than X26: the first control run's realised hours to 50M are the check (S8).
- **Starts are priced separately; ρ does not hold them.** A cold start took 1,195 s (W) and 1,192 s (C) from the
  launch to the last startup line before the first rollout on the pilots, of which the inference service's start
  (its CUDA-graph captures) was 886.1 / 891.0 s, the trainer's compile prewarm ≈ 245 s and the fit check's dry
  update 21 to 31 s. A child lives six hours from its own start, so a narrow run takes 2 starts a phase (9.48 and
  10.07 h) and a wide one 3 (13.20 and 14.02 h): 6 × 4 + 6 × 6 = 60 starts, ≈ 20 GPU-h if every one cost the cold
  figure (≈ 15 for the service's part alone). Every restart and resume at the pin finds the shared compile cache
  the first start filled; what such a WARM start costs is UNMEASURED and is read off the first run's first
  restart (§18, slot S8). The de-risk's four cold starts at other commits read 938 to 1,011 s for the service
  alone.
- **The probes' own forwards** (`e112cbcbf`: about 1 % of the learner's wall on a diagnostics update, an
  estimate) are inside both pilots' rates and not in X26's.
- **After a WIN** the cell's three runs go on to the plateau: X26 took 36.95 GPU-h from 100M to its plateau at
  280M (56.5 − 19.55), so three runs cost ≈ 111 GPU-h in a narrow cell and ≈ 154 (× ρ) in a wide one. A GUESS
  either way: nothing says this lineage plateaus near 280M. Amendment 6 item 3 bounds the continuation at 300M a
  run (the same rate: at most ≈ 123 / ≈ 171 GPU-h) and item 4 prices the read against P\* (the row's ≈ 45 lane-h
  priced the three candidates alone; with P\* re-played it is ≈ 60).
- **Figures elsewhere that were priced at the guessed ρ and are not edited:** §9's and Amendment 1's "≈ 104 GPU-h"
  for a seed an arm (≈ 94 at the measured ρ: 2 × 19.55 + 2 × 27.21), and Amendment 1's bill (twelve runs cost
  ≈ 94 GPU-h more than eight, ≈ 281 against ≈ 187; it was written as ≈ 104 more than ≈ 207). A look holds 2.25
  times the registration's cells (54 for 24), so the four looks cost ≈ 8 GPU-h instead of ≈ 4, and the Kakuna read
  half as much again.
- **Timeline.** Registered Mon 2026-11-09, amended Tue 11-10 and Thu 11-12 (twice). The launch day L is the
  orchestrator's GO after CE-3d's three forks. One card, the runs serial, the card doing nothing else. From L:
  phase 1 ends ≈ L + 6.1 days (136 GPU-h and ≈ 10 of starts), the 50M look that day on the card, phase 2 ends
  ≈ L + 12.6 days, the 100M, 75M and EQ looks ≈ 6 GPU-h after it, Kakuna ≈ 2.5 days on three lanes, the decision
  ≈ L + 15.4 days. At the interval's low end (≈ 210 GPU-h, 48 starts) the decision is ≈ L + 12.3 days.

## 13. The GPU pre-launch checklist

**Status, 2026-11-12: items 1 to 7 are GREEN at the launch pin.** Items 1, 6 and 7 and the CPU half of item 2 are
in §18's re-pin record; items 3, 4 and 5 and the card-visible half of item 2 ran on the card on 2026-11-12
(04:54 to 08:51 PST, ≈ 3.95 h of the lease) and every one passed: §18's slots S1 to S7 hold the records. Items 8
and 9 are checked at the launch (slot S8). The text below is the checklist as it was registered.

Nothing here could be verified on the card by the registrar, by Amendment 1 or by the re-pin: none had a GPU
lease. Every item is done at the LAUNCH pin. Items 1, 6 and 7 and the CPU form of item 2 are in §18's re-pin
record. Items 3, 4 and 5 and the card-visible form of item 2 are done by the agent the orchestrator leases the card
to (runbook: `~/.cache/gen3ai/handoffs/b1_pin_runbook_2026-11-12.md`), and each result is recorded in §18 before
the first launch. **No record made at another commit satisfies an item (Amendment 2)**: the de-risk of 2026-11-11
ran at `aee363bc9` and `e112cbcbf`, trainer code changed after both, and its pilots typed neither base knob.

1. **The kit's check at the pin**, from a clean checkout of it: `python -m main.b1.arms check --tree <checkout>
   --pin <PIN> --params` (seeds and names still free; corpus identity; levers; parameter counts 2,609,183 /
   6,258,079).
2. **Each first-seed dry run with the card visible, from a shell at nice ≤ 10**: `python -m main.launcher
   --dry-run <argv>` for the four arms passes EVERY preflight (on CPU from a nice-19 shell its two refusals are
   the CUDA preflight and the inherited-nice gate, §2).
3. **The CUDA-only slow tests at the pin**, banked in a leased `slow-gpu` window (`python -m
   main.ops.gpu_fill_window`, `../../../ops/testing.md` § The GPU slow tier). They have not run on the code this
   experiment trains: E13's ship skipped 9 (the compile-region gates on trained weights among them) and the width
   ship skipped 11 in `src/agents/model`. A FAIL in a test the wide or the production path touches holds the launch.
   History, which satisfies nothing: at `aee363bc9` the window read 29 of 30 PASS, the one FAIL being the
   production forward + backward compile at B = 2 on Triton 3.4.0 (fixed at `1d2aa1695`; its card run was this
   item's, and it passed: §18, slot S4); at `1fe7283f7` a shakedown read 30 of 32, the FAILs being that compile and the offload cell's
   ledger assertion (fixed at `ef89ca99f`).
4. **The wide-arm pilot, to trained weights** (Amendment 1; the two pilots take 1.2–2.6 GPU-h, an estimate that
   predates the measured ≈ 16-minute cold start of each: the first evaluation is at 2M and the pool is seeded at
   bots ≥ 0.55): W's argv into a scratch models dir, and C's the same, **each in the launch shape at the launch
   pin (the base typed; only the seed and the run name differ from the kit's argv, Amendment 2)**, each run until
   it has written its first 1,000,000-step checkpoint, finished its
   first evaluation cycle AND made its first promotion into the self-play pool, whichever comes last. The
   registration's pilot ran "a few updates", where every parity gate compares an initialisation; this one makes
   them compare TRAINED 256-wide weights and a promoted 256-wide snapshot. It gives (a) step time at 256 against
   128, over the steady updates after the compile → **ρ**, which REWRITES §12's budget and fixes §7's EQ step, both
   recorded in §18 before the first launch; (b) the bf16 compile at 256 completes and its compile-parity check
   passes; (c) the inference CUDA-graph capture at 256 succeeds; (d) peak GPU memory at 256 fits with the
   production batch: the startup fit check passes and `update_fit.json`'s headroom is at or above its 1,024 MiB
   bar, recorded with the demand (§18 Amendment 2 item 6; at `e112cbcbf` it read 1,318.5 MiB at 256 and 3,472.5 at
   128); (e) no parity gate FATALs through the first promotion. The width commit records (b) to (d) as
   UNVERIFIED on GPU. Any failure holds the launch and comes back as a build. The pilot's 1M checkpoints serve
   item 5. A FATAL after the launch is §10's rule.
5. **A 128-against-256 head-to-head cell on the card**: one short `main.h2h` cell between the W and the C pilot's
   1M checkpoint on the look's device and settings, to prove the engine pairs two widths in one process on the card.
   On CPU it is proven: `src/main/b1/width_pairing_integration_test.py` plays cross-width cells in both directions
   and a same-width cell of each width on ONE engine, from checkpoints built at the control's and the width arm's
   own resolved configs (3 tests, 520 s beside a live run, banked 2026-11-09). The GPU inference path (graph
   capture, bf16) is not covered by it.
6. **The stop-and-resume check at the pin**: `python -m main.b1.resume_check static --tree <checkout> --pin <PIN>`
   prints `PASS` (CPU, seconds; no lease). Its two-segment smoke (`python -m main.b1.resume_check smoke --models-dir
   <an empty scratch dir> --arm wb --half 4000`, CPU, ≈ 35 min, 8 GB peak) is banked in
   [`resume_check.log`](resume_check.log); it is repeated only if the trainer, launcher or model code at the launch
   pin differs from the tree it ran on. It does (the base knobs, the memory-fit unit and more: §18's re-pin
   record), so the re-pin repeats it at the launch pin and `resume_check.log` is that run's transcript. Not green
   ⇒ §4's fixed fallback block.
7. **The spec**: `python -m main.reads check-spec --spec <this folder>/read_spec_kakuna.json` at the pin reports
   `play_path_differs_at_head` 0, or names the files.
8. **The HOLDs of §10** are checked against the day's STATUS: X60-T's verdict, the owner's word on `ent_coef`.
   Both are closed by Amendment 2; the check at launch is that STATUS still says so.
9. **The core split stays frozen from the first launch to the last run's end** (an operator rule; Amendment 1).
   `python -m utils.core_split show` is recorded in §18 at every launch, and a launch whose split differs from the
   first launch's is not made. No code enforces it. The registration relied on the look refusing runs whose
   recorded `init_num_threads` differ, but every fresh build records 1 whatever the split
   (`utils.torch_state_guard.single_thread_build`), so that guard cannot fire. The core-split A/B that
   `designs/ops/core_split.md` proposes runs at X67, never on a BOUNDARY-1 run.

## 14. Commands

Run every training command from the MAIN checkout with the launcher's interpreter (`$GEN3AI_PYTHON`), one at a time,
**from a shell at nice ≤ 10** (Amendment 2: the launcher's inherited-nice gate, `src/main/launcher/nice_gate.py`,
refuses a GPU launch typed from a shell above nice 10). **`<PIN>` in every command below is the launch pin,
`15136b61634b667bb9da5ccc6647ff9265238829`** (§3; §18's re-pin record).

- **Launch block** (the Training session's): `launch_block.txt`, which is `python -m
  main.b1.arms describe --pin <PIN>` (twelve fresh launches, then twelve resumes). **It is written by §18's re-pin
  record and names the launch pin on its second line**; no other block launches anything. The fallback is `python -m main.b1.arms describe --block fallback --pin <PIN>`.
  The block is typed ONE COMMAND AT A TIME by the Training session: the arm chain (`main.x35`'s kit) knows only the
  X35 fork arms and refuses a fresh arm (`kind 'fresh' has no implementation`), and no chain backend was built for
  this unit. Each command is followed, commented, by its own `--dry-run` form; run it first, and expect "would
  launch" (a phase-2 dry run reads "RESTART of models/<run>"). Re-issuing a phase-2 command on a run that already
  reached 100M exits 0 and trains nothing. On a phase-2 launch the launcher's banner reads "`--model` launch
  (fork)"; that wording is the launcher's for every `--model` command. The dry run's `role : RESTART`, the child's
  `[Recipe] --model launch (restart)` lines and the lineage sidecar are what say it is the same run. **Every
  resume's dry run must also show the run's own torch (§10's HOLD; Amendment 6 item 8).**
- **After every launch** (§10's early check; no lease, seconds), once the run has its first checkpoint, from a
  clean checkout of the KIT commit (Amendment 4), with `git -C <main checkout> rev-parse HEAD` and `python -m utils.core_split show`
  noted at the launch itself; all three go into §18:

  ```bash
  python -m main.b1.look check-run --arm W --seed 5103 --pin <PIN>     # exit 0 required; 3 = stop the run
  ```
- **At each run's end, before the Kakuna `plan`** (Amendment 2; §10's K9(b) rule; no lease, seconds): for all
  twelve runs, after phase 2, from a clean checkout of the KIT commit (Amendment 4). Each JSON goes into §18. No code orders it before
  `plan`: it is an operator rule.

  ```bash
  python -m main.b1.look check-run --arm W --seed 5103 --pin <PIN> --step 100000000 --arm-end   # exit 0 required
  ```
- **A look** (any agent holding the GPU lease for the `cuda` form; the `cpu` form needs no lease), from TWO clean
  detached checkouts (Amendment 4): the kit commit plans and reads, the pin plays every game:

  ```bash
  git worktree add --detach <PIN_DIR> <PIN>          # the launch pin of §18, never the registered 507d0c11…
  git worktree add --detach <KIT_DIR> <KIT>          # the kit commit of Amendment 4
  <KIT_DIR>/designs/research_state/measurements/boundary1_scratch_2026-11-09/looks/drive_look.sh \
      <KIT_DIR> <KIT> <PIN_DIR> <PIN> <WORK_DIR> 50M cuda
  # or 75M / 100M; EQ takes --eq-step <N>; after a replacement, --replace <the registered seed 5109 replaced>;
  # after a STOP-HARM of the other factor, --survivor width|breadth
  ```

  It plans (exit 3 = a §10 guard refused), registers each panel's family (idempotent), plays the 54 cells a panel
  with `python -m main.h2h play-many` under `gpu_lock.sh` + `mem_cap.sh`, writes `<WORK_DIR>/result/verdict.json`
  with `python -m main.b1.look read`, and then the REPORTED `<WORK_DIR>/result/team_bootstrap.json` (§5.5; `python
  -m main.b1.team_bootstrap --work <WORK_DIR>`). One look is played on ONE device. After the Kakuna read: `python -m
  main.b1.look read --work <WORK_DIR> --kakuna width=<class> --kakuna breadth=<class>` adds §6's labels (the full
  100M look only).
- **The Kakuna read** (CPU lanes, rule 5b), from the same checkout, state outside the repo:

  ```bash
  python -m main.reads check-spec --spec <spec>
  python -m main.reads plan   --spec <spec> --state ~/gen3ai_archive/boundary1_kakuna
  setsid nohup python -m main.reads run --state ~/gen3ai_archive/boundary1_kakuna --lane anchor \
      --concurrency 3 --hours 44 > ~/gen3ai_archive/boundary1_kakuna/anchor.log 2>&1 &
  python -m main.reads record --state ~/gen3ai_archive/boundary1_kakuna
  ```

  `plan` runs as soon as phase 2 ends and the twelve arm-end K9(b) reads are PASS, before any run continues (§6). `run` is resumable: it is re-issued until no
  unit is unplayed (≈ 180 lane-hours; one lane alone would play a ninth of the read in 20 h). `record` on an
  unfinished read gives UNREAD (§6), never a label to act on.

## 15. What was built for this registration

| tool | where | pinned by |
|---|---|---|
| the fresh-run kit: arms, the base every run types (Amendment 2), argvs, seeds, the collision scan, the launch block | `src/main/b1/arms.py` | `arms_test.py` |
| the stop-and-resume equivalence check | `src/main/b1/resume_check.py` | `resume_check_test.py` |
| the multi-panel cross: views, the floored statistic, classes, the net rule, the confirming labels, the interaction | `src/main/b1/cross.py` | `cross_test.py` |
| the look: run guards, checkpoint rule, cells plan, ledger names, the read; the per-run early check (`check-run`, Amendment 1); the K9(b) read at the early check, at each look and at arm end (`k9b_read`, `check-run --arm-end`, Amendment 2) | `src/main/b1/look.py`, `looks/drive_look.sh` | `look_test.py` |
| the REPORTED team-cluster bootstrap (Amendment 1) | `src/main/b1/team_bootstrap.py` | `team_bootstrap_test.py` |
| the Kakuna rule, clustered by team and seed | `src/main/b1/kakuna_rule.py` | `kakuna_rule_test.py` |
| the two widths on one head-to-head engine (CPU) | (no new code: `main.h2h`'s two-architecture engine) | `width_pairing_integration_test.py` (slow) |
| the operating characteristics | `power_matrix.py`, `kakuna_oc.py`; at three runs an arm (Amendment 1) `power_matrix_n3.py`, `kakuna_oc_n3.py`, which import the first two | each checks the rule code against its own formula |

Each test file holds cases that fail when the rule it pins is reverted (the floor, the df, the boundary band, the
net rule's sum, each guard's refusal, each estimator against a hand-computed case). For `main.b1.cross` and `main.b1.look` that was
measured once, on a hand-listed set (not an exhaustive one): 32 single-site changes (every registered constant, each
degrees-of-freedom and variance term, the deciding and harm views, the net rule's comparison, each guard), run
against the two test files in a shadow copy; 32 of 32 fail a test. (Measured at registration, on the two-seed kit;
not repeated for Amendment 1, whose kit changes are the seed table, `check-run` and the bootstrap, each with its
own tests.)

## 16. What is not claimed, whatever the outcome

- Nothing about the plateau from a 100M look.
- Nothing about widths other than 256, about depth, the critic, the policy tower or entropy.
- **Nothing about `ent_coef`** (Amendment 2). Every run trains at 0.0125 and none at 0.05, so no number here says
  what the coefficient did. It is a base choice resting on X67 (late forks, each LR-MOVED, no Kakuna game), not a
  finding of this experiment; a bad base cannot confound a contrast between arms that share it, but it can lower
  all four.
- **Width is read under the 128-wide recipe alone**: the learning rate, batch and epochs are production's, tuned
  at 128, and `ent_coef` 0.0125 was screened at 128 only. A LOSS or a NO-USEFUL-GAIN is about 256 under that recipe, not about width with a
  recipe of its own. **And the factor is "width plus the learning-rate controller's response to it"** (Amendment
  6 item 7, REPORTED): at 50M the adaptive controller's median rate is 1.005e-4 on all four wide runs read and
  1.74e-4 to 2.5e-4 on the four narrow ones, so no class separates the trunk's width from the step size.
  **The controller held the policy change per update equal across widths to within a few percent** (Amendment 8,
  REPORTED; the nine runs complete at 50M on 2026-11-17, wide / narrow with 90 % intervals: summed
  `train/approx_kl` ×1.03 [1.00, 1.05] over 25M to 50M and ×1.06 [1.03, 1.09] over 0 to 50M); the wide arms'
  learning rate was ×0.48 [0.45, 0.51] the narrow arms', and the layers the lever did not widen moved ×0.31 (the
  policy tower, [0.28, 0.34]) to ×0.59 (the trunk's same-shape tensors, [0.55, 0.64]) as far between 30M and
  50M. The factor is width with every unwidened layer at about half its step. The twelve runs' figures are in
  each look's record (Amendment 8 item 1).
- Nothing about other corpora or shares than `n1_proc_v1` at 0.5 on both sides.
- No pp against Kakuna from a pp in-house: the mapping is unmeasured.
- **Kakuna cannot confirm a breadth gain much below +4 pp** (it finds a true +2 pp on forum72 one time in four,
  §11.4). An UNCONFIRMED breadth WIN is the in-house meter deciding alone: not a contradiction, not a
  confirmation.
- A NOT-SHOWN interaction is not additivity; a NO-USEFUL-GAIN is not "no effect"; UNDECIDED is not a null.
- A STOP-HARM at 50M says the factor was behind at 50M. It is not a LOSS at 100M: a factor that starts slowly and
  would have led at 100M is stopped and never read.
- A breadth WIN that passes the net rule is not evidence that the net is positive: near a true net of zero the
  rule passes about half the time (§11.2).
- Nothing from the survivor's three-against-three comparison after a STOP-HARM, beyond its printed interval.
- Nothing from the team bootstrap (§5.5) beyond "the class would, or would not, survive another 72 teams", and
  that only as an upper bound.
- Breadth's read on H, P72, U and N is contaminated by its own training teams and is never quoted as generalisation.
- **A default (Amendment 6 item 1) is not a finding.** A factor a default leaves out is unresolved at this size,
  not retired and not "no effect"; it keeps its class and interval in every quote.
- **Nothing from the candidates' read against P\* beyond its printed class and interval** (Amendment 6 item 4).
  SPANS-ZERO is not "equal to P\*": the read finds a true +4 pp about one time in five. A NOT-PLATEAUED
  candidate is not a plateau, and `TIER1_PLATEAU` alone names a candidate, not the two-tier plateau of
  `designs/endstate/design_evaluation.md` §8.3.

## 17. Deviations from the draft, and the registrar's choices (each flagged for the orchestrator)

1. **Breadth decided in-house on F** with the net rule, Kakuna confirming (orchestrator's ruling; §1, §5.3).
2. **Breadth's 50M harm view is HF** (§8): the draft had one harm rule on N; under the ruling the only recognised
   home-team cost is the net, so the stop reads the net's view. Registrar's choice.
3. **The Kakuna interval is analytic**, the bootstrap reported (§6; accepted by the orchestrator).
4. **Seeds:** one per run, 5101–5108, spare 5109 (the draft reused seed numbers across arms; accepted).
   Amendment 1 adds 5110–5113 (item 19).
5. **Checkpoints every 1M, typed** (accepted); looks read checkpoints, never `final_model.zip`.
6. **One pin** for training, the cross and Kakuna; registered in two commits (the tooling, then this file naming
   the tooling's commit as the pin).
7. **After a STOP-HARM no class is read**, for either factor: the survivor's simple effect (4 df at three runs an
   arm) is REPORTED and goes to the owner, and no Kakuna read is registered (§8; the draft's single-factor options
   had no such case). At registration the alternative, a class on two runs against two, would have found +4 pp one
   time in six; at three against three it is four to six in ten (item 22).
8. **A measured ρ above 1.9** goes to the orchestrator, not the owner (§12).
9. **The EQ step is fixed from the pilot's ρ** before launch (§7), not from the runs' own realised time; its
   ledger request carries the step.
10. **An unfinished Kakuna read is UNREAD**, never UNCONFIRMED: it is finished or replayed, and §9 waits (§6, §9).
11. **§9's order of reading**: the Kakuna record first, owner rows before any action, then the continuing cell
    from the set of WINs. No run continues before the read's `plan` has copied the twelve finals.
12. **A look's cells must hold exactly the registered pairs, at most a quarter of a cell's games drawn, rows at
    the pin on the panel's team set, and one device and backend** (§8, §10): the draft had none of the four.
    `main.h2h` scores a turn-limit game as a draw, so the draft's "aborted" clause could never have fired.
13. **Under the fallback block the 50M look stops nothing** (§4).
14. **Replacement is a closed list of two causes**; everything else is lost to its lever (§10).
15. **The extension** (re-read both factors at three runs an arm after an UNDECIDED) **is withdrawn by Amendment
    1**: three runs an arm are registered from the start and read once (§9).
16. **No amendment to §5, §6, §8 or §9 after the first look** except by the owner (header).
17. **The pin is an argument**, never a constant in the code (§3).
18. **A look refuses recipe drift** (§10): any recorded knob of a run's last process that differs from the first
    control run's, beyond the run's own keys and its arm's lever, refuses the plan. It compares records with
    records, so it catches a flag typed on one run's resume; it cannot catch a knob every run got wrong alike
    (that is `checkargs` at launch, §13 item 2). Its blind spot, by construction: one of the ten keys a resume
    rewrites, moved in a run whose last process is of another KIND than the control's (a replacement run still on
    its restart children beside eleven phase-2 resumes), is not compared in `cli_args`; of those ten, the rollout
    shape is still caught at `metadata.json`'s top level, the width keys by the lever check, and `arch` by the
    token-for-token `original_command`; `unified_moves` / `unified_damage` and the four `*_source` labels are not.

**Amendment 1's choices** (2026-11-10; the decisions are the orchestrator's, these are the registrar's readings of
them):

19. **Third seeds 5110–5113; the spare stays 5109 and stays ONE** for twelve runs. No registered seed or run name
    moves. The third seeds are the last four launches of each phase.
20. **Curve dominance asks five of six ON runs** (§7; three of four at registration): the nearest count not below
    three quarters. REPORTED either way.
21. **After a WIN the cell's THREE runs continue to the plateau** (§9, §12: ≈ 154 GPU-h in a wide cell, a guess). Continuing fewer
    is the orchestrator's to decide, by an amendment before the 100M look, with the rule that picks them.
22. **The survivor look stays unclassed** although three against three now finds +4 pp four to six times in ten
    (§8, §11.5): this amendment moves no class rule.
23. **A parity-gate FATAL: the second FATAL of the same run holds the campaign** (§10): the registrar's reading of
    "one same-pin resume allowed".
24. **The early check is a kit command** (`python -m main.b1.look check-run`), not a hand-written call: the same
    `check_run` and `expected_levers`, with an exit code and a JSON record (§10).
25. **The team bootstrap resamples per-batch team tallies**, one-way by the winning pilot's team, because the
    ledger banks no per-game row; its combined interval is an upper bound (§5.5).
26. **If the draw rule trips, nothing is replayed without an amendment** (§10).
27. **No re-pin in this amendment.** Three seeds need a kit change, hence a new pin, whatever `ent_coef` does; it
    is taken once, after that decision (§18).
28. **The Kakuna rule is unchanged although at three runs its interval is no longer conservative** (§11.4): its
    coverage on U is about one point below the nominal 0.90 in four of five sensitivity models, and a false
    NEGATIVE reaches 5.6 %. It labels and never decides; widening it would be a rule change after a simulation,
    which is the orchestrator's to make, by an amendment before the read.

**Amendment 2's choices** (2026-11-12; the `ent_coef` decision is the owner's, the rest the orchestrator's;
these are the registrar's readings of them):

29. **`ent_coef` is TYPED by the kit, and `designs/production_config.json` is not moved.** That overrides §18's
    re-pin step 1 as Amendment 1 wrote it and X67 §10's sentence that the config and the recipe design move
    together in this registration: the owner's yes is for this experiment only.
30. **`--behaviour-check warn` with X35's ceilings**, not re-derived for fresh runs or width 256 (§10).
31. **K9(b) is read through the look checkpoint's step at a look, and on every row at arm end.** That the arm-end
    reads come before the Kakuna `plan` is an operator rule; no code enforces it (§14).
32. **A K9(b) VOID is "lost to its lever"**, and an INCONCLUSIVE that cannot be repaired is treated as VOID (§10).
33. **This reader is stricter than X35's own**: a run with no full child log is INCONCLUSIVE, and a fresh run has
    no inherited rows to exclude, so every row is judged.
34. **No skip rule for §13.** The pre-launch review's F19 / F20 proposed letting a record made at another commit
    satisfy a GPU item under a code-equality rule. None is registered: trainer code changed after the de-risk, so
    every GPU item runs at the launch pin in full, and nothing here needs the rule.
35. **The de-risk's pilots fill no slot.** They typed neither base knob, reached no checkpoint and gave no ρ; they
    are read only as the memory-fit history and the cold-start readings (§12, §18).
36. **The pin holds this amendment and the kit; the records that name it are a later commit** (a commit cannot
    name itself, §3). Between the two the spec has no `pin` and the record-bound tests skip.
37. **No fit lever is typed.** The memory fit at width 256 is a trainer-code unit applying to every run (§18
    Amendment 2 item 6). What a fit refusal at a RESTART of a running campaign means was not decided by
    Amendment 2; **Amendment 3 decides it** (§18, §10: a start failure, retried from the same checkpoint).
38. **The two-segment smoke is repeated at the launch pin on CPU** (§13 item 6): trainer code moved.
39. **The seed floor and the narrow arm's cost were measured at 0.05** and are not re-measured at 0.0125; no bar
    moves for it (§11.1, §12).

**Amendment 3's choices** (2026-11-12; the classification is the orchestrator's, these are the registrar's
readings of it and of the code):

40. **A fit refusal is classed by WHEN it happens, not by the arm.** Before a segment's first training step it is
    a start failure; an out-of-memory failure after it stays "lost to its lever" (§10). The wide arms are the ones
    near the bar (374.5 MiB above it), but the rule is the same for all four.
41. **A start-failure retry is not the parity bullet's one resume** and does not count against it; no number of
    retries is registered. The limit is item 6's: one repeat on an empty card HOLDs the run.
42. **The move-aside at a fresh first start is registered although the launcher would accept the leftover dir**
    (it holds no checkpoint and no `model_config.json`). Read from the code, not executed. The one precedent on
    disk, CE-3d's refused FORK dir at another pin (`models/rb_x35_ce3dswap_s7321.FITCHECK_NO_MAGNET_COLUMN`),
    agrees: it holds the child logs, `crashes/`, `cuda_ledger.json`, `compile_cache/` and the fork's copied
    `snapshots/`, and no checkpoint, `metadata.json` or run-root `model_config.json`.
43. **The mid-phase retry is typed by hand.** The kit's `resume_argv` builds the phase-2 form alone and its
    resume check covers that form alone; form (c) differs in `--model` and `--steps` only and must pass
    `--dry-run` first. UNVERIFIED by execution: no run has been resumed from a periodic checkpoint with this kit.
44. **That a run counts after a retry is read from `main.b1.look` (now the kit commit's, Amendment 4), not executed**: the look reads the
    pin history, the lineage, `original_command`, the last process's recorded arguments and the K9(b) rows; it
    does not read `crashes/`.
45. **The seed's timing (item 7) changes nothing.** §13 item 4's stop rule read "its first promotion into the
    self-play pool" as the pool's SEED, which is what a fresh run's first promotion is; neither pilot ran on to a
    later promotion (slot S5).

**Amendment 5's choices** (2026-11-12; the ruling is the orchestrator's, these are the registrar's readings of it
and of the code):

46. **No re-pin for the signal defect.** The fix (`207aa0ae3`) is trainer code, so taking it would put every run
    on a second pin or restart the campaign; the registered flow sends a child no signal, and a hit costs at most
    one checkpoint interval of one run (§18 Amendment 5 item 2).
47. **An unsaved stop is recognised by EITHER of two signs, because the launcher's exit code depends on which
    path sent the signal.** Exit 9 is the launcher's code for a QUIT (the `q` key, a SIGTERM or SIGHUP to the
    launcher, a quit during a GPU-window HOLD). After the overrun fallback's SIGTERM, or the `r` key's, main's
    launcher still ends "Fatal config error — will NOT restart" with exit 3 (`6183d2249`'s own commit body); that
    stop, and any record older than `6183d2249`, is read by the second sign: the sentinel FATAL after the signal
    and no `final_model_interrupted.zip`. Read from the code and the commit, not executed on a BOUNDARY-1 run.
48. **"Lost steps" are the dead child's last logged step minus the step of the checkpoint `latest.txt` names.**
    The registered checkpoint interval is 1,000,000 steps, so the figure is below about one interval.
49. **The resume after an unsaved stop is Amendment 3's form (c), still typed by hand** and still UNVERIFIED by
    execution on a BOUNDARY-1 run (item 43): its `--dry-run` must pass first.
50. **An unsaved stop before a run's FIRST checkpoint is not ruled on.** `latest.txt` then names nothing form (c)
    can resume from. The run HOLDs and goes to the orchestrator; this amendment registers no restart from step 0.
51. **The dead segment's rows are kept, not trimmed.** `main.b1.look.k9b_read` reads every segment's rows up to
    the look step and counts them without deduplicating by step, so rows the dead child logged past the resume
    step are judged beside the resumed child's rows at the same steps. That can only add a fire. The sentinel's
    FATAL line is not the non-finite FATAL line the read looks for, so it does not fire by itself (as the read of
    [1]'s stopped attempt showed: PASS, Amendment 4 item 3).

**Amendment 6's choices** (the registrar's, each flagged for the orchestrator; §18 Amendment 6):

52. **The veto window is 72 hours, and its clock starts at the COMPLETE outcome** (the look's verdict and the
    Kakuna record), with a heads-up at the 100M look that starts no clock. The decision asked for "N days"; three
    costs the card nothing, since other queued work runs meanwhile.
53. **The defaults are per factor**, by one principle (a default never adopts without a clean WIN and never
    retires without a clean LOSS), where the queue proposal priced every owner row as "neither, on the narrow
    side". They agree on UNDECIDED; they differ when one factor reads a clean WIN beside the other's owner row:
    here that WIN's cell continues.
54. **The ANTAGONISM default is the least certain choice.** It picks the cell from three forum72 point estimates
    whose intervals are at least 3.06 pp wide a side, so near a tie it is decided by noise; a tie goes to the
    narrow cell. The alternatives were "always Br" (cheapest, blind to the data) and no default (the card's
    continuation waits on the owner).
55. **A mid-flow INCONCLUSIVE goes to the ORCHESTRATOR, with nothing launched until its record**, where the other
    rows act by themselves: continuing phase 2 after a lost run would buy a 100M look that is already
    INCONCLUSIVE (unequal runs an arm). **The STOP-HARM default acts with no Kakuna record**, because §8
    registers no Kakuna read for that case; §9 rule 1 is read as not applying there.
56. **A run stops on Tier 1 alone, per run, at leg ends**, with Tier 2 REPORTED. The cycle monitor and the panel
    are not conditions because §9 named Tier 1's tool alone and the tool itself calls a Tier-1 plateau a
    candidate. Legs of 50M and a 300M bound follow X26's 280M; the 1.25 cap on realised hours is a
    round figure, not a measurement.
57. **A NOT-PLATEAUED run is still read against P\***, tagged, where it could have been dropped: dropping would
    leave fewer candidates and a read chosen by its own data.
58. **The read against P\* uses `b1_kakuna` three against one, and it is WEAK** (a true +4 pp reads POSITIVE
    about one time in five; four in five only from 6.4 to 8.6 pp). It was chosen because it is the registered
    rule, unchanged, its error is on the safe side, and the lineage question is the one a re-base needs. The
    alternative, a files-fixed team-clustered class as §9's "clustered by team" and x26c's precedent suggest,
    would be sharper (item 4's figures) and has no existing rule for three candidates; it is REPORTED. Registering it
    as the class would need a new rule and its own simulation, by an amendment before the read is planned.
59. **The read's spec file is not committed**, only its fixed blocks; the cell, the stop steps and the pin are
    filled by a records commit. Which candidate's file a POSITIVE would make the baseline is not registered.
60. **Lane priority is stated in THIS file** (item 6) rather than left to X70's GO, because the read that would
    be delayed is BOUNDARY-1's. X70's PREREG is not edited.
61. **The learning-rate note is REPORTED and changes nothing** (item 7), though a 2 × difference in step size
    rides on the width contrast. Holding the rate fixed would be a different experiment; four runs were unread
    when it was written and the cause of the wide runs' identical median was not looked for.
62. **The torch precondition is a HOLD read off the dry run**, not a new guard in the kit: the launcher at main
    already refuses a switch, and the kit commit does not move.

## 18. Amendments and pre-launch records

### Amendment 1 (2026-11-10): three runs a cell, and the pre-launch review's fixes

Written before any launch, any game and any read, on the orchestrator's decisions after an independent pre-launch
review. **Blind: no BOUNDARY-1 run, checkpoint, game or Kakuna row exists. It moves no bar**: the +4 pp bar, the
−2 pp harm stop, the 1.76 pp floor, the 90 % level, the 0.005 pp band, the views, the classes and their order, the
net rule, the panels, the pairs a cell and the Kakuna rule are the registration's. `ent_coef` is unchanged.

1. **Three runs a cell, twelve runs, registered up front** (§2 to §5, §11, §12). Third seeds C 5110, W 5111, Br
   5112, WB 5113. Why: at two runs a cell a true zero read UNDECIDED 27 % of the time and a true +4 pp read WIN
   72 % (51 % at a seed SD of 2.5), and the registered answer to an UNDECIDED was a third seed (≈ 104 GPU-h) read
   as a second look. Three up front cost the same ≈ 104 GPU-h, are read once on 8 df (half-width floor 1.89 pp, was
   2.65), and find +4 pp 95 % / 78 % / 63 % of the time at a seed SD of 1.76 / 2.5 / 3.1.
2. **The extension is withdrawn** (§9, §10, §11.2, §12): an UNDECIDED at three runs goes to the owner with no
   pre-priced option.
3. **NO-USEFUL-GAIN reads "not shown at this size"**, never a retirement; a LOSS is scoped to this width under this
   recipe (§9, §16).
4. **The wide pilot runs to trained weights**: the first 1M checkpoint, the first eval cycle and the first pool
   promotion; its ρ rewrites §12 before the first launch (§13 item 4).
5. **A parity-gate FATAL**: one same-pin resume; a re-pin is the orchestrator's, by amendment, and replaces the
   affected runs from scratch (§10).
6. **The core split is frozen by an operator rule**, because the thread-count guard cannot fire (§13 item 9, §10).
7. **A per-run early check** after each run's first checkpoint, recorded with main's HEAD (§10, §14).
8. **A REPORTED team-cluster bootstrap** of each factor's deciding statistic (§5.5).
9. **Text from the review's small notes**: Kakuna's resolution for breadth (§1, §6, §11.4, §16); width under the
   128 recipe (§16); the draw rule's remedy (§10); where the 50M look is played and what it costs (§8, §12); the
   harm stop's cost to a slow starter (§11.2); the resume check's coverage (§4).
10. **Scaled with the runs, no rule moved**: 54 cells and 270,000 games a look; the interaction on 8 df; the
    survivor look three against three on 4 df, still unclassed; curve dominance five of six; the Kakuna read
    25,920 games (§5 to §8, §17 items 19 to 28).

**`ent_coef` stays an OPEN HOLD.** (Closed by Amendment 2, below.) It is 0.05 in every arm until X67 is read AND the owner says yes. This amendment
does not touch it. The value is a constant of the kit (`main.b1.look`) and of `designs/production_config.json`, so
changing it is a code change and therefore a new pin (the review's finding 4).

**Code, and what is deliberately NOT done here.** The amended kit (the seed table, `check-run`, the team bootstrap,
the look's driver) is on main in the commit immediately before this amendment's (`feat(b1): …`). The registered pin
`507d0c11…` holds two seeds an arm and cannot launch this design, so a re-pin is needed whatever is decided on
`ent_coef`. It is not taken now: a pin taken today would be taken again after that decision, with §13 repeated
twice. So the committed `argv_`, `checkargs_` and `dryrun_` transcripts, `read_spec_kakuna.json` and the renamed
launch block still describe eight runs at the registered pin, and the kit's record-bound tests skip until
`launch_block.txt` exists again.

**The single re-pin** (once; after the `ent_coef` decision, with §10's HOLDs clear), by the agent the orchestrator
names, recorded here as the next amendment before the first launch:

1. **Choose the pin**: a main commit that holds this amendment's kit and, if the owner changed `ent_coef`, that
   change (in `designs/production_config.json`, in `main.b1.look`'s `ENT_COEF`, in §1, §2 and §10 of this file,
   with their tests). If X60-T read ADOPT-CANDIDATE the registration is re-read first (§10). *(Amendment 2: the
   change is typed by the kit's base, `main.b1.arms`, and `designs/production_config.json` is not moved; the pin
   also holds Amendment 2 and the memory-fit unit with its follow-ups.)*
2. **Say what the pin adds**: the commits main gained since `507d0c119`, as §3 does, naming any that touch a
   trainer, launcher, model, observation or head-to-head file; `checkargs` at the pin states the production
   surface it resolves.
3. **Regenerate the records from a clean checkout of the pin**: `python -m main.b1.arms describe --pin <PIN> >
   launch_block.txt` (twelve launches, twelve resumes) and delete the superseded block; the `argv_`, `checkargs_`
   and `dryrun_` transcripts of each arm's first seed; `read_spec_kakuna.json` with the twelve models at the pin,
   and the model list `src/main/b1/kakuna_rule_test.py` pins.
4. **Check at the pin**: `python -m main.b1.arms check --tree <checkout> --pin <PIN> --params` (a fresh
   disjointness scan for 5101–5113; the corpus; the levers; the parameter counts), `python -m main.b1.resume_check
   static --tree <checkout> --pin <PIN>`, and `pytest src/main/b1`, where no record-bound test may skip.
5. **Repeat §13 items 1, 2, 6 and 7 at the pin**; item 6's two-segment smoke again only if trainer, launcher or
   model code moved *(it did: the smoke is repeated)*. Items 3, 4 and 5 are done at the pin on the card as
   written; items 8 and 9 at the launch.
6. **Write the pin** into §3 and §14, `designs/STATUS.md` and the backlog's MF-5 row.

Until that amendment exists nothing launches, and no command of §14 is run with the registered pin.

### Amendment 2 (2026-11-12): the base every run types, K9(b) judged by the look, the memory fit at width 256

Written before any launch, any game and any read, on the owner's decision of 2026-11-11 and the orchestrator's
decisions after the pre-launch review and the de-risk of 2026-11-11. **Blind: no `rb_b1*` run, checkpoint, game or
Kakuna row exists.** The de-risk's pilots (scratch models dirs, pilot seeds, the registered design's argvs without
this amendment's base) reached no checkpoint and played no game; what they gave is items 6 and 9. **It moves no
bar**: the +4 pp bar, the −2 pp harm stop, the 1.76 pp floor, the 90 % level, the 0.005 pp band, the views, the
classes and their order, the net rule, the panels, the pairs a cell, the seeds and the Kakuna rule are Amendment
1's. It changes the base all twelve runs share, and adds one condition for a run to count.

1. **`ent_coef` is 0.0125 in every run** (§1, §2, §10, §16; closes Amendment 1's OPEN HOLD).
   - **The decision is the owner's**: yes to 0.0125 for BOUNDARY-1, in writing to the orchestrator on 2026-11-11.
     It lifts the 2026-09-29 ruling for this experiment only.
   - **The basis is X67's PASS** (verdict at `aee363bc9`): D +1.97 pp [+1.35, +2.59] for 0.0125 against 0.05.
   - **Its caveats, which the decision was made with:** X67 read LATE FORKS (P* + 20M), not fresh 100M runs ("a
     late fork is not a fresh run", its §10); every fork was LR-MOVED (8.372e-05 against 1.0047e-04, a dose rate
     of 0.83×); it played no Kakuna game; its REPORTED fresh-run-floor interval, [−0.65, +4.58], spans zero.
     0.0125 is a base choice here, not a result of this experiment, which cannot test it (§16).
   - **Not re-measured at 0.0125:** §11's seed floor (1.76 pp) and §12's narrow-arm cost, both measured at 0.05.
     UNVERIFIED there; no bar moves for it.
   - **How it is carried:** every fresh argv types `--ent-coef 0.0125` (the kit's `BASE`); a resume inherits it;
     the look and the early check refuse a run whose metadata, recorded arguments or checkpoint sidecar say
     otherwise. `designs/production_config.json` stays at 0.05 (a kit test pins that).
2. **`--behaviour-check warn` in every run, and K9(b) judged by the look** (the review's F1; §2, §10, §14). The
   trainer warns and continues; `main.b1.look.k9b_read` judges by X35 AM-6's rule at the early check, at every
   look through its checkpoint's step, and at each run's end on every row. A VOID is "lost to its lever"; the look
   that refuses is not played and goes to the owner; a look already read stands; an INCONCLUSIVE is repaired or
   treated as VOID. §10 holds the full rule.
3. **Launch shells at nice ≤ 10** (F6; §14, §13 item 2, §2): the launcher's inherited-nice gate refuses a GPU
   launch typed from a shell above nice 10, so an agent's nice-19 shell cannot launch a run and its CPU dry runs
   show two refusals, not one.
4. **§13 item 4's cost** (F4): 1.2–2.6 GPU-h for the two pilots, plus each one's cold start, not "≈ 1 h".
5. **§10's HOLDs are closed**: X60-T read NO-TRANSFER (final, `75abf79d8`); `ent_coef` is decided (item 1).
6. **The memory fit at width 256** (§13 item 4(d), §17 item 37). All figures are MiB on the training card.
   - **The finding** (`aee363bc9`, the de-risk's wide pilot): the startup fit check refused the run
     (`UpdateWontFit`): demand 10,768.0 of a 10,770.5 card, headroom 2.5 against the 1,024 bar. The binding term
     was the first update's gradient probes (peak allocated 9,053 at the grad-balance probes and 9,106 at the
     per-term noise probe, against 7,139 at the forward), then the mid-run canary's fp32 reference (8,703). No
     argv lever that leaves the numbers identical cleared the bar.
   - **The fix** (`e112cbcbf`, trainer code, every run): the probes take their gradients from their own re-run of
     R1 on the same rows and parameters instead of holding the update's graph, and the canary's fp32 reference
     keeps 2,048 MiB of saved activations on the card and holds the rest in host memory. Training numbers are
     bit-identical in every arm; the probe values equal the old ones to the bit on one CPU thread.
   - **Read on the card at `e112cbcbf`** (the de-risk's validation starts, pre-amendment argvs): width 256 demand
     9,452.0, peak allocated 7,210.6, headroom **1,318.5** (294.5 above the bar); width 128 demand 7,298.0,
     headroom 3,472.5. Evidence: `~/.cache/gen3ai/b1_derisk_2026-11-11/results/` (`update_fit_w.json`,
     `probeval/`).
   - **Follow-ups the pin also holds:** `1fe7283f7` (the per-term noise estimator's state is always written, item
     7); `ef89ca99f` (the reference offload's ledger; its CUDA cell passed on the card); `13c50a5e6` (the dry
     update of the fit check is given the collector-only columns a run trains with, such as the magnet's);
     `1d2aa1695` (the production forward + backward compiles at B = 2 again on Triton 3.4.0; its card run is §13
     item 3's); `90699348f` (test-only: two CPU slow tests that pinned the update's compiled-dispatch and
     host-read counts were red on main since `e112cbcbf`, because the probes' re-runs of R1 are counted
     dispatches; they now count the training micro-batches and the re-runs separately, and no production code
     moved).
   - **`13c50a5e6` and this experiment:** no B1 run types `--magnet-kl-coef`, so the fix supplies nothing to a B1
     dry update. It is still on every B1 launch's path: the fit check's fixture buffer no longer inherits optional
     columns and its inputs go through the new table. Its logic passed on the card in a magnet run at the CE-3d
     pin (`9e97cad57`, a different base); main's commit has NOT run on the card. §13 item 4(d) at the launch pin
     is that run.
   - **What is NOT settled:** the margin at 256 is 294.5 above the bar on one reading; the card's free memory at
     a start varies with what else holds it (10,770.5 at the de-risk, 10,742.5 at the CE-3d start of 11-12). A fit
     refusal at a restart of a running wide run is not classified by this amendment (§17 item 37); Amendment 3
     classifies it, and at the launch pin the margin read 374.5 (slot S5). Nothing in the
     probe path is caught any more: an out-of-memory error in the dry update is `UpdateWontFit`, and one mid-run
     stops the run.
7. **The per-term noise keys may be absent, at either width, by their own gate.** The estimator's state
   (`train/noise_scale_g2_<g>`, `train/noise_scale_trsigma_<g>`, `train/noise_per_term_groups`) is always
   written; the derived value and ratio keys of a term are written only where that term's squared gradient is at
   least 1e-12. A fresh run's policy is uniform, so the entropy term's keys are absent at first at 128 and at 256
   alike. Nothing BOUNDARY-1 reads uses any of them, at any look, so no run types the switch that turns the probe
   off and no measurement exists in one arm only.
8. **No skip rule: every GPU item of §13 runs at the launch pin, in full** (F19 / F20; §13, §17 item 34). Trainer
   code changed after `aee363bc9` and after `e112cbcbf`, and the de-risk typed pre-amendment argvs, so none of its
   records satisfies an item. The code-equality rule the review proposed is not registered and not invoked.
9. **Costs the budget does not yet hold** (§12): a start cost 938 to 1,011 s on the de-risk's four starts, at both
   widths, each on a cold shared compile cache; what a warm start costs is UNMEASURED. The probes' own forwards
   add about 1 % of the learner's wall on a diagnostics update, an estimate, UNMEASURED.
10. **What only the card can fill** is listed under "Pre-launch and launch records" below (slots S1 to S8).
    Nothing launches until S1 to S7 are written there.

**Code.** The kit's change (the base, `k9b_read`, `check-run --arm-end`, the twelve-model spec without a pin) is
on main at `35362d348`, the commit before this amendment's. The memory-fit unit and its follow-ups are the commits
item 6 names. **The launch pin is not in this commit**: it is a main commit that holds this amendment, the kit and every
fix above, and the re-pin record that names it is a later commit (§17 item 36).

### Amendment 3 (2026-11-12): a startup fit refusal is a start failure

Written before any launch, any game and any read, on the orchestrator's decision after §13's GPU items ran at the
launch pin (slots S1 to S7 below). **Blind: no `rb_b1*` run, checkpoint, game or Kakuna row exists.** The two
pilots it draws on ran in a scratch models dir on pilot seeds, stopped just past 4M steps, and are read for S1,
S5 and S6 alone. **It moves no bar**: the +4 pp bar, the −2 pp harm stop, the 1.76 pp floor, the 90 % level, the
0.005 pp band, the views, the classes and their order, the net rule, the panels, the pairs a cell, the seeds, the
Kakuna rule, the K9(b) ceilings and §10's two replacement causes are as they were. It classifies one operational
failure that Amendment 2 left open (its item 6, §17 item 37) and reports one fact (item 7). The launch pin does
not move: this amendment is a `designs/` commit after it, like the re-pin record.

1. **Why now.** At the pin the fit check read, on two clean starts (no other compute app on the card, no display
   process; this process could reach 10,770.5 MiB both times): width 256 demand 9,372.0, headroom **1,398.5**,
   which is **374.5 above the 1,024 bar**; width 128 headroom 3,710.5 (slot S5). So anything that holds more than
   374.5 MiB of the card when a wide run starts gets that start refused. The registration did not say what such a
   refusal means once a campaign is running.
2. **The class.** `UpdateWontFit` at ANY start of a BOUNDARY-1 run (the first launch, a six-hour restart, the
   phase-2 resume; an out-of-memory error inside the dry update is the same refusal) is a **START FAILURE**. The
   check runs before that process's first rollout and before its first save, so the process trains no step and
   writes no checkpoint and no `metadata.json` or `model_config.json` (the run's recorded arguments, lineage and
   pin history are written at a save). It is therefore not a FATAL in §10's
   sense, not a VOID, not "lost to its lever" and not one of §10's two replacement causes: it spends neither seed
   5109 nor the parity bullet's one resume. An out-of-memory failure AFTER a segment's first training step keeps
   §10's class ("lost to its lever").
3. **What the launcher does (read from the code at the pin; main's launcher differs from the pin's by nothing
   under `src/` today).** The child exits 3 (`FATAL_CONFIG`). The launcher saves the child's output under
   `<run>/crashes/`, logs "Fatal config error — will NOT restart" and itself exits 3. **It does not retry**, at a
   first launch or at a restart: after a refusal the run has no launcher and no child, and it waits for the
   operator. The refusing process also overwrites `<run>/update_fit.json` and `<run>/cuda_ledger.json` with its
   own readings and appends to the run's child logs.
4. **What the operator records, before anything else**, into §18's launch records: `nvidia-smi` (the card's
   total and free memory and every compute app on it), whether a display process holds the card, a COPY of the
   refusing `update_fit.json` (the retry overwrites it), the crash log's name, and the checkpoint the refused
   start was given. The operator then removes only card holders it started itself, never another's process
   (one lease on the card at a time means there should be none).
5. **The retry: the SAME segment, from the same checkpoint, on the same pin and recipe.** Which command that is
   depends on where the run stood:
   - **(a) The first start of a fresh run** (the run dir holds no checkpoint and no training step). The failed
     run dir is MOVED ASIDE to `models/<run>.FITCHECK_REFUSED_<n>` (n = 1, 2, …), never deleted (CE-3d's
     precedent: `models/rb_x35_ce3dswap_s7321.FITCHECK_NO_MAGNET_COLUMN`), and the run's identical registered
     argv is launched again. The counted run's dir, child logs and `crashes/` then hold only its own processes,
     which is what the K9(b) read's "every generation of the child's full log" reads. By the code the launcher
     refuses a fresh launch only into a dir that holds a checkpoint or `model_config.json`, which this one does
     not; the move is the rule all the same.
   - **(b) The phase-2 resume's own first start** (phase 2 has trained nothing). The identical registered resume
     command again (`python -m main.b1.arms`'s, from `models/<run>/final_model.zip` to 100M). Nothing is moved.
   - **(c) A six-hour restart, or any other start after the segment has trained.** The launcher's own restart
     resumes from the checkpoint `<run>/latest.txt` names, in the same run dir (after a restart's graceful stop
     that is the stopped child's own save, `final_model_interrupted.zip`). It has
     exited, and the fresh argv cannot be typed again (the launcher refuses a fresh launch into a dir with
     progress), so the operator types the same-run resume from that same checkpoint: `python -m main.launcher
     --restart-interval-hours 6 --pin-commit <PIN> --model models/<run>/<the path latest.txt names> --steps
     <50000000 in phase 1, 100000000 in phase 2> --device cuda --log-level periodic`, with no `--run-name` (a run
     name beside `--model` is a fork) and no lever or recipe flag (a resume inherits them). **Never
     `final_model.zip` in phase 2 once phase 2 has trained**: until phase 2 ends that file is the 50M final, and
     resuming from it rewinds the run. The kit builds and checks only form (b); form (c) is the same command with
     another `--model` (and, in phase 1, another `--steps`), so its `--dry-run` must pass before it is typed, and
     the command goes into §18. Nothing is moved.
   - **What the look then sees.** The run still carries one pin entry from step 0 and its immutable registered
     `original_command`, so it counts (§10) if everything else holds. After form (c) in PHASE 1 the run's last
     process is a typed resume where the other runs' is a restart child, so §10's ten resume-rewritten keys are
     not compared for it at the 50M look; the rollout shape still is (`metadata.json`'s `batch_size`, `n_steps`).
6. **A repeat on an empty card is a build gap.** If the retry is refused again with no other compute app on the
   card and no display process holding it, that run HOLDs and goes to the orchestrator. A code fix would put the
   run on a second pin, which the look refuses (one pin entry from step 0, §10), so the orchestrator rules before
   any change and records the ruling as a further amendment, before the look it touches.
7. **Reported, no rule moves: when a fresh run seeds its pool at this base.** Both pilots seeded the self-play
   pool at step 4,000,000, their SECOND evaluation (bots 0.7125 at 256, 0.725 at 128, against the 0.55
   threshold); the first, at 2M, read 0.4437 and 0.4962. That is the first reading of the seed's timing for a
   fresh run at `ent_coef` 0.0125, one run a width.

### Amendment 4 (2026-11-12): the early check and every look are read from the kit at `1d592e6cd`; every run still trains at the launch pin

Written after [1]'s first launch attempt and before any look, on the orchestrator's decision. **Blind: no look has
been planned or played, no head-to-head game and no Kakuna row exists.** What has been read is what the early
check reads by design, from that one attempt: its first checkpoint's sidecar, its `metadata.json`, and its K9(b)
rows through step 1,000,192. **It moves no bar and no class**: the +4 pp bar, the −2 pp harm stop, the 1.76 pp
floor, the 90 % level, the 0.005 pp band, the views, the classes and their order, the net rule, the panels, the
pairs a cell, the seeds, the run names, the argvs, the Kakuna rule, the K9(b) ceilings, §10's guards as worded and
its two replacement causes are as they were. The launch pin does not move.

1. **What happened.** [1] `rb_b1c_s5101` (C, seed 5101) launched 2026-11-12 17:18:18 PST at the launch pin with
   its registered argv (main at `60efef08c`, the GO at `63745f628`). At its first checkpoint
   (`checkpoint_1000192_steps.zip`) §10's early check, run from a clean checkout of the pin, exited 3 with one
   problem stated twice, for the run and for the checkpoint: "its pin entry ends at 0, before the checkpoint's
   1,000,192". Every other guard passed and K9(b) read PASS (9 rows, maximum 4.8e-07). As §10 orders, the launch
   driver stopped the run (SIGTERM to its launcher, 17:32:34; its last logged step 1,086,720) and held for the
   orchestrator.
2. **Why it is the kit and not the run.** A pin entry's `last_step` is the step of the run's last
   `metadata.json` save at that commit (`agents.model.snapshot._update_pin_history`): a process's save at its
   START, and the save that CLOSES a segment (the final save, or the quit-save of a restart or a stop). A periodic
   checkpoint advances nothing; its sidecar copies the history as it stood. So in a healthy run `last_step` is the
   step the open segment STARTED at: 0 throughout a first segment, and below the checkpoint's own step in the
   sidecar of every periodic checkpoint a run ever writes. The pin's kit (`look._one_pin`) required `last_step`
   to reach the checkpoint in both records. No look checkpoint's sidecar can satisfy that, so the pin's kit would
   have refused all twelve runs at the early check and again at every look. Its tests passed on a fixture whose
   sidecars carried a `last_step` no run writes. The attempt's own records were what §10 asks for: one entry, the
   launch pin, from step 0, in the run and in the checkpoint.
3. **The rule is §10's, unchanged; the code that reads it is fixed** (`main.b1.look.pin_problems`, commit
   `1d592e6cd5ff2b6b9f634e67573a98e3cdaede44`). The run's `metadata.json` and the look checkpoint's sidecar must each
   carry exactly ONE pin entry, at the launch pin, with `first_step` 0; the sidecar's own `git_hash` (the commit
   of the process that wrote those bytes) must be the launch pin; and the run's entry must either reach the
   checkpoint (`last_step` ≥ its step) or be the very entry the checkpoint was written under (the same
   `last_step` as the sidecar's: the run has saved nothing since, so the checkpoint lies in its open segment).
   Still refused: a second entry, another commit, a `first_step` other than 0, and a run whose entry was closed
   below the checkpoint after the checkpoint was written. The regression tests carry the shapes real runs write
   (`rb_b1c_s5101`'s first checkpoint; `rb_x26_s2601`'s checkpoints before and after a restart) and fail on the
   pin's code. Run on the stopped attempt's records from a clean checkout of the kit commit, the check exits 0
   with no problem and K9(b) PASS.
4. **What is read from where, from now on.** The early check, the arm-end check (`check-run`, `--arm-end`) and
   each look's plan, read and team bootstrap (`main.b1.look`, `main.b1.team_bootstrap`, `looks/drive_look.sh`)
   are run from a clean detached checkout of the KIT commit `1d592e6cd`. Every run TRAINS at the launch pin
   (`--pin-commit 15136b616…`, each argv token for token as registered), every look's games are played by
   `main.h2h` from the pin checkout, the Kakuna read plays at the pin, and `--pin <PIN>` in every kit command is
   still the launch pin. The kit commit differs from the pin under `src/` and `data/` in two files,
   `src/main/b1/look.py` and `src/main/b1/look_test.py`; so the parser that resolves each arm's levers, the K9(b)
   reader's rule (`main.x35.batch`), the ledger and everything a game runs are the pin's own bytes.
   `drive_look.sh` now takes both checkouts and exits 5 unless the kit checkout is clean at the kit commit and
   differs from the pin under `src/` and `data/` only inside `src/main/b1/`. The text this replaces: §3's first
   bullet, §9's "planned and read by code", §10's early-check bullet, §14's three operator blocks, §17 item 44.
   Executed 2026-11-12 on CPU as far as the plan: both checkouts verified, `main.b1.look` imported from the kit
   and `main.h2h` from the pin, and the 50M plan REFUSED as it must (no run has a 50M checkpoint), with no family
   registered and no game played. **UNVERIFIED by execution: the play and read steps of the two-checkout form.**
5. **[1]'s first attempt is a kit-caused stop.** It is not a VOID, not a FATAL of §10, not a start failure
   (Amendment 3) and not a replacement cause: it spends neither Amendment 1's one same-pin resume nor seed 5109.
   The attempt is discarded whole, and no look, early check or Kakuna read reads anything it wrote. Its
   directory is moved aside to `~/.cache/gen3ai/b1_aside/rb_b1c_s5101.EARLYCHECK_KIT_1`, and [1] is relaunched
   from step 0 under its registered seed 5101, name `rb_b1c_s5101` and argv (the Training session's actions on
   the orchestrator's GO, after the kit commit lands), then early-checked from the kit commit. The folder goes
   OUTSIDE `models/` and `~/gen3ai_archive` because it still records seed 5101: under either root `python -m
   main.b1.arms check` would list it as two collision hits (its sidecar's seed, its name), and there
   the scan does not see it.
6. **Recorded, classified by nothing here: the stopped child's FATAL.** On the driver's SIGTERM the child logged
   `[CompileSentinel] FATAL at update end: dynamo RECOMPILED after the compile lock` and exited without a
   quit-save (no `final_model_interrupted.zip`; `latest.txt` still names `checkpoint_1000192`). The stop signal
   came first and the FATAL followed it within the same second; the run had been stopped by the early check
   already. What a FATAL of that kind means for a COUNTED run that is signalled is the orchestrator's ruling, in
   a further amendment if it changes anything (**Amendment 5 is that ruling**). The registered flow sends a child no signal: the 6 h restart is
   the child's own, at a rollout boundary, and the 50M and 100M stops are completions.

### Amendment 5 (2026-11-12): a signalled stop that saved nothing is an UNSAVED STOP; no re-pin

Written after [1]'s first launch attempt and before any look, on the orchestrator's ruling (the one Amendment 4
item 6 left to it). **Blind: no look has been planned or played, no head-to-head game and no Kakuna row exists**,
and nothing a run wrote was read to write it beyond what Amendment 4 already records. **It moves no bar and no
class**: the +4 pp bar, the −2 pp harm stop, the 1.76 pp floor, the 90 % level, the 0.005 pp band, the views, the
classes and their order, the net rule, the panels, the pairs a cell, the seeds, the run names, the argvs, the
Kakuna rule, the K9(b) ceilings and reader, §10's guards as worded and its two replacement causes are as they
were; §5, §6, §8 and §9 are untouched. The launch pin does not move and neither does the kit commit. It classifies
one operational failure and says what follows it.

1. **The defect, at the launch pin.** A SIGNAL that reaches the child while a compiled learner update is running
   can kill it without a save.
   - **Which signals:** the launcher's SIGTERM to its child (sent for an operator's stop, for the early check's
     own stop, for a GPU-window pause, and by the overrun fallback when a child runs past its restart deadline),
     and SIGINT, SIGHUP, SIGUSR1 or SIGUSR2 delivered to the child.
   - **What happens:** the update runs under `fail_on_recompile`. Python runs the signal's handler inside the
     compiled call, where that stance rejects it; the handler's body never runs, the child logs
     `[CompileSentinel] FATAL`, exits 3 and saves nothing (no `final_model_interrupted.zip`). A signal that lands
     outside a compiled call is handled as designed: the child saves and exits INTERRUPTED.
   - **It has happened once:** `rb_b1c_s5101`'s first attempt, at the kit-caused stop of 2026-11-12 17:32:34 PST
     (Amendment 4 items 1 and 6). That attempt was already discarded whole, so the defect cost nothing counted.
   - **It is fixed on main, not in the pin:** `207aa0ae3` registers the trainer's five handlers through
     `compile_control.lock_immune`. The child's code is the pin's (`--pin-commit 15136b616…`), which does not
     hold that commit, so every BOUNDARY-1 child still has the defect.
   - **What main's launcher reports, from `6183d2249` on:** a quit whose child did not end INTERRUPTED is an
     UNSAVED stop. The launcher logs `🛑 UNSAVED stop (quit) — the child exited <rc>, not INTERRUPTED (15) …`,
     naming the checkpoint `latest.txt` points at and the saved crash log, and exits **9**. Before that commit
     it logged "Quit complete" and exited 0 (what [1]'s first attempt's launcher did). §10 lets main's launcher
     move during the campaign, and BOUNDARY-1 launches from main: the launcher's report is main's, the child's
     behaviour is the pin's.
2. **No re-pin.**
   - **The registered flow sends a child no signal.** A six-hour restart is the child's own: its
     graceful-restart callback stops it at a rollout end, where it saves, and the launcher starts the next
     child. A run's end at its `--steps` target (50M, 100M) is a completion. Neither is exposed.
   - **What is exposed** is a stop someone or something sends: an operator's, the early check's (§10: exit 3
     stops the run), a GPU-window pause, the overrun fallback.
   - **What a hit costs:** the steps since the last periodic checkpoint, at most one checkpoint interval
     (1,000,000 steps). The run stands intact at the checkpoint `latest.txt` names: the dead child wrote no
     save, so `metadata.json`, its pin history and `latest.txt` are as that child's last save left them.
   - A re-pin would put the fix on every run's path at the price §10 names for one (a look refuses runs on
     more than one pin). The orchestrator ruled against it.
3. **The class: an UNSAVED STOP.** A stop is one when a signal was sent to stop or pause the child and EITHER
   main's launcher exited 9 with the `🛑 UNSAVED stop` line, OR (a record older than `6183d2249`, or a stop
   path the launcher does not report as 9: §17 item 47) the child's log carries the sentinel FATAL after the
   signal and no `final_model_interrupted.zip` was written for that stop. An unsaved stop is:
   - **not a parity-gate FATAL** under §10's Amendment-1 bullet: it spends neither that bullet's one same-pin
     resume nor counts toward its "second FATAL holds the campaign";
   - **not a VOID**, not "lost to its lever", **not a replacement cause** (seed 5109 is not spent), and **not a
     start failure** (Amendment 3: the process had trained).
   A sentinel FATAL with NO signal before it is not this class: it stays under §10's parity bullet.
4. **What follows, by what the stop was for.**
   - **(a) The stop was NOT meant to end the run** (a window pause, an overrun fallback, an operator's stop to
     be undone). The run resumes on the same pin from the checkpoint `latest.txt` names, by Amendment 3's form
     (c): the `--dry-run` first, which must pass; then `python -m main.launcher --restart-interval-hours 6
     --pin-commit <PIN> --model models/<run>/<the path latest.txt names> --steps <the phase's: 50000000 in phase
     1, 100000000 in phase 2> --device cuda --log-level periodic`, with no `--run-name` and no lever or recipe
     flag. Form (c)'s warning holds: never `final_model.zip` once phase 2 has trained. Nothing is moved aside.
   - **(b) The stop WAS meant to end or HOLD the run** (the early check's exit-3 stop is the example). Nothing
     is resumed for the stop's sake: the unsaved-stop fact is recorded, and what becomes of the run is decided
     by the rule that stopped it.
   - **The record, either way, into slot S8:** the time, who or what sent the signal and why, the launcher's
     exit code and its `🛑 UNSAVED stop` line (or the FATAL's text), the crash log's name, the checkpoint
     `latest.txt` names and its step, the dead child's last logged step, the LOST STEPS (the difference of
     those two), and under (a) the resume command with its dry run's result.
   - **What the look then sees.** One pin entry from step 0 and the immutable registered `original_command`,
     so the run counts (§10) if everything else holds; after a resume in phase 1 its last process is a typed
     resume, as Amendment 3 item 5 says of form (c). The rows the dead child logged past the resume step stay
     in the run's K9(b) read: `look.py` reads every segment's rows. That is the conservative direction (more
     rows judged, none dropped), and no row is removed to change a verdict.
5. **Not ruled on here.** An unsaved stop before a run's first checkpoint (nothing for form (c) to resume
   from) HOLDs that run for the orchestrator. A child that ends INTERRUPTED without a save (its safe-point
   deadline, a failed save) still reads "Quit complete" / 0 at main's launcher and is not detected by this
   class's signs (`designs/launcher/crashes_and_exit_codes.md`, row 9).
6. **The GPU evidence is the Training session's quit-save probe**, `rb_b1quitprobe_c_s9205` (2026-11-12; a
   scratch run on a probe seed under `~/.cache/gen3ai/b1_pin_2026-11-12/`, not a BOUNDARY-1 run, read at no
   look). **Its numbers are not in this amendment and none was used to write it**: they go into slot S8 when
   the Training session reports them. Until then the defect's evidence on the card is the one occurrence of
   item 1; the fix's and the launcher's are CPU tests on main
   (`src/main/train/signals_under_compile_lock_test.py`, `src/main/launcher/unsaved_stop_test.py`), which do
   not run the pin's code.

### Amendment 6 (2026-11-16): a default for every outcome that went to the owner; the plateau continuation; the candidates' read against P\*

Written during phase 1 (eight of the twelve runs complete at 50M, [9] `rb_b1c_s5110` training, [10] to [12] not
launched), before the 50M look and every other look, on the orchestrator's decision (the queue proposal
`~/.cache/gen3ai/handoffs/post_b1_queue_proposal_2026-11-16.md`, D2 and D3: the owner has given the orchestrator
full discretion and has little time, and the likeliest unclear outcome had no default). **Blind to every score: no
look has been planned or played, no head-to-head game between BOUNDARY-1 runs and no Kakuna row exists.** What WAS
read to write it, none of it a score: the 50M look-readiness review
(`~/.cache/gen3ai/handoffs/b1_look50_readiness_2026-11-16.md`), which read the eight complete runs' guard records
(early checks, K9(b), pin histories, torch) and `python -m main.dose`'s learning-rate medians (item 7); and three
runs' `metadata.json` pin histories (item 8). **It moves no bar and no class**: the +4 pp bar, the −2 pp harm stop,
the 1.76 pp floor, the 90 % level, the 0.005 pp band, the views, the classes and their order, the net rule, the
panels, the pairs a cell, the seeds, the run names, the argvs, the Kakuna rule, the K9(b) ceilings and reader,
§10's guards as worded and its two replacement causes are as they were; §5 and §6 are untouched. **It does touch §8
and §9**, which the header allows before the first look: §8's printed request name (item 5), and in §9 what
follows each *owner* row (item 1), the plateau continuation (item 3) and the read §9 named and never registered
(item 4). The launch pin and the kit commit do not move.

1. **Every *owner* row now has a DEFAULT, and the owner keeps a veto.** Until this amendment an outcome on an
   owner row stopped everything until the owner ruled, with no option priced (§9).
   - **The veto window.** When an *owner* row of §9, or an owner clause of §8 or §10, applies, the orchestrator
     notifies the owner with the outcome, the row and the default it triggers. **The default acts 72 hours after
     that notification unless the owner has ruled otherwise.** For a 100M outcome the notification that starts
     the clock is the one sent when the outcome is complete (the 100M look's verdict and the Kakuna record, §9
     rule 1); a heads-up with the in-house classes goes out when the 100M look is read and starts no clock.
     Nothing of BOUNDARY-1's acts inside the window (§9 rule 2 holds for that long), and the card and the lanes
     take other queued work meanwhile: nothing waits on the owner. A ruling inside the window replaces the
     default and is recorded in slot S9 with its date. A ruling after it governs only what is not yet spent (a
     leg not launched, a game not played) and is recorded as written after data (header).
   - **What a default may do.** It never puts a factor in the continuing cell unless that factor read WIN with
     the net rule passed and no Kakuna contradiction, and it never records a factor as retired unless it read
     LOSS with no Kakuna contradiction. A factor it leaves out keeps its class, its interval and its label in
     every quote. It adds no game, seed, panel, look or class, and it changes no class already read. After the
     window each factor's own row or default applies, and the continuing cell is §9 rule 3's over the factors
     that are IN the cell.

   | *owner* row | DEFAULT, acting after the veto window |
   |---|---|
   | **UNDECIDED, width** (§9) | **The lineage stays at width 128.** Width is not in the cell. It is recorded UNDECIDED with its interval: not retired, not "no effect", not a null (§16). |
   | **UNDECIDED, breadth** (§9) | **Pool only.** Breadth is not in the cell. Recorded the same way. |
   | WIN-NET-NEGATIVE, breadth (§9) | As registered: not adopted, not retired, reported with its cost and gain. Breadth is not in the cell. |
   | both WIN and ANTAGONISM on N (§9) | The cell is read off the 100M look's `simple_effects.<a>_vs_<b>.forum72.estimate_pp` (forum72 is the one panel no arm trained on): **WB** if `WB_vs_W` and `WB_vs_Br` are both above +0.005 pp; otherwise **W** if `Br_vs_W` is below −0.005 pp; otherwise **Br** (a tie goes to the narrow, cheaper cell). Both factors stay recorded WIN, with the interaction's class beside them. |
   | IN-HOUSE-ONLY (§6) | The factor is not in the cell and is not retired. Its WIN is quoted only with the label. |
   | KAKUNA-ONLY (§6) | The factor is not in the cell. Its in-house class stands in every quote, with the label, but an in-house LOSS is NOT acted on as a retirement. The POSITIVE contrast is recorded as a lead for a later registration. |
   | an UNREAD that cannot be finished (§6) | Declared by the orchestrator in slot S9 with the cause, and only after `python -m main.reads run` was re-issued and still could not finish the read. The in-house classes then act as they would under UNCONFIRMED (a WIN) or NO-CONTRADICTION (anything else), and every quote carries UNREAD: decided in-house alone. |
   | a STOP-HARM at 50M (§8, §9) | §8 is unchanged: the stopped factor's ON arms get no phase 2, no class is read for either factor, and the survivor's simple effect is REPORTED under `NO-CLASS`. Default: no factor is adopted or carried forward from a `NO-CLASS`; the survivor is not retired and is not continued past 100M; **the control's three runs are the candidates**. §8 registers no Kakuna read for this case, so §9 rule 1 has no record to wait for: the default acts once the survivor look's verdict exists and the window has passed. |
   | INCONCLUSIVE; any §10 hazard; a look made INCONCLUSIVE by a run lost to its lever, by a K9(b) VOID or by the drawn-share rule; a second loss (§10) | No adoption, no retirement, no class. No game is replayed, dropped, rescored or added, and a second lost run is not replaced: it is treated as lost to its lever. **Whether BOUNDARY-1's remaining registered phases and looks still run is the ORCHESTRATOR's decision**, written into slot S9 with its reason; until that record exists no further BOUNDARY-1 run is launched and the card takes other queued work. If the 100M look itself is INCONCLUSIVE, the control's runs that reached 100M and pass §10's guards are the candidates. |

   §5.5's `class_moves` "goes to the owner beside the outcome and acts on nothing": it is a notification and needs
   no default.
2. **What this amendment does NOT register.**
   - **No fourth seed.** An UNDECIDED at three runs is the result (§9's "no extension" stands; ≈ 94 GPU-h at the
     measured ρ stays a figure for scale).
   - **No class for the survivor after a STOP-HARM.** §8 left that to the orchestrator "by an amendment before
     the 50M look"; none was asked for here, so the hook stays open until the 50M look is played and closes then.
   - **Not fewer than three continuing runs** (§17 item 21): the cell's three continue.
   - **No second replacement seed**, and no new look, panel or view.
3. **The plateau continuation: its order, stop rule and bound.** §9 said the continuing cell's runs "continue to
   the plateau (`python -m main.plateau tick`)" and nothing more.
   - **When.** After §9 rule 1 holds (the Kakuna record exists and no label is UNREAD; after a STOP-HARM, item
     1's row), after `python -m main.reads plan` has copied the 100M finals (§6), and after the veto window if an
     owner row applied. With no owner row it starts at once: it needs no further decision.
   - **Which runs.** The three runs of the continuing cell (W, Br, WB or C), each in its own folder, on the launch
     pin. No fork, no new run name, no new seed, no lever or recipe flag.
   - **Before the first leg.** `python -m main.plateau tick models/<run>` on each of the three at 100M plays the
     due Tier-1 checks on the 10M grid (60M against 10M, up to 100M against 50M), with the tool's defaults and
     none typed: Δ = 10M, lag 5, slack 500,000; H0 0.50 / H1 0.52, α = β = 0.05, 40-pair batches, cap 6,000
     pairs. A run that already reads `TIER1_PLATEAU` is not resumed: its candidate is its 100M final.
   - **A leg** is one resume of 50,000,000 steps by the registered resume form (§14), with the next multiple of
     50,000,000 as `--steps` (150M, 200M, 250M, 300M): `python -m main.launcher --restart-interval-hours 6
     --pin-commit <PIN> --model models/<run>/final_model.zip --steps <target> --device cuda --log-level periodic`,
     nothing else typed, from a shell at nice ≤ 10. Its `--dry-run` comes first and must read `role : RESTART of
     models/<run>` and pass item 8's precondition.
   - **Order.** Round-robin in the launch block's order within the cell: one leg of every run still continuing
     before any run's next leg, so a stop for any cause leaves the cell's runs within one leg of each other.
   - **No signalled stop.** A leg ends by reaching its step (Amendment 5's hazard), and the stop rule is read
     only at leg ends.
   - **After each leg:** `python -m main.plateau tick models/<run>`, then `python -m main.plateau status
     models/<run> --json`. The ticks run on the agent cores in rule 5b's shape (CPU, the tool's default), or with
     `--device cuda` under the GPU lease between legs; which, and every check's verdict, go to slot S9. The
     status is read only when no check at or below the leg's end step is still due; a `MISSING_NODE` check is a
     HOLD for the orchestrator, never played against a substitute.
   - **The stop rule, per run.** A run STOPS at the first leg end where `tier1.status` is `TIER1_PLATEAU` (the
     newest decided check FLAT, and the check 10M before it FLAT). Its candidate is its `final_model.zip` at
     that leg end. Every other status (`CLIMBING`, `FLAT_ONCE`, `CONTINUE`, `NOT_YET`) takes the next leg. No run
     is launched on its next leg before its status is read; if none is ready, the card takes other queued work.
     The candidates may therefore stand at different steps; the read takes each at its own.
   - **Tier 2** (`python -m main.cycle_monitor tick`: the cycle monitor and the panel) is REPORTED beside each
     candidate and stops nothing. Tier 1 alone names a CANDIDATE, the tool's own word, and a candidate is what
     item 4 reads.
   - **The bound.** At most four legs a run (300M), twelve in the cell. At §12's rate (X26: 36.95 GPU-h from
     100M to 280M, so ≈ 10.3 GPU-h a narrow leg and ≈ 14.3 a wide one) that is at most ≈ 123 GPU-h of training
     in a narrow cell and ≈ 171 in a wide one, plus ≈ 2 / ≈ 3 GPU-h of warm starts (two starts a narrow leg,
     three a wide one, 251 s each: slot S8). A GUESS, as §12's is. The bound binds in STEPS. If the realised
     training hours reach 1.25 times the priced figure (≈ 154 / ≈ 214 GPU-h) before the legs are done, no
     further leg is launched and the rest goes to the orchestrator.
   - **At the bound.** A run at 300M without `TIER1_PLATEAU` is tagged **NOT-PLATEAUED**. It is still read
     (item 4), every quote of it carries the tag, and training it further needs a new amendment.
   - **Checkpoints.** No periodic checkpoint of a continuing run is thinned before item 4's record exists: the
     ticks need the 10M nodes, and a node file that changed is a refusal.
   - **UNVERIFIED:** what a tick costs on the CPU (a check is at most 6,000 pairs; no rate is measured for a
     BOUNDARY-1 run); that main's `tick` loads a launch-pin checkpoint (`tick --dry-run` on the first run is the
     check, and a refusal is a HOLD); and that this recipe plateaus by 300M at all (X26 read its plateau at
     280M at `ent_coef` 0.05; nothing says this lineage does).
4. **The candidates' read against P\*, registered.** §9 named it ("its own registered read (each at its own pin,
   Kakuna on U, clustered by team)") with no spec, rule or power figure.
   - **Meter and games.** Kakuna (`metamon:Kakuna`) on H `heldout72_hpfix`, F `forum72` and P72 `p72` (U is the
     three at equal weight), unit seeds 0–35: 720 games a model a panel, as in §6. Four models: the cell's three
     candidates (arm `cand`: `final` refs, `min_step` each run's stop step, `quiet_s` 300) and P\* (arm `pstar`),
     the named baseline `pstar_plateau` of `designs/baselines.json`
     (`models/rb_x26_s2601/checkpoints/checkpoint_280000170_steps.zip`, sha256
     `814823c514fb791e3c6e671ba126f7d0fd90733098b0539bb85babe7c5ab91ed`, a `pinned` ref). **P\* is re-played in
     this read**, so the four models meet the same deals; no earlier Kakuna number of P\* is reused. 8,640
     games, ≈ 60 lane-h, ≈ 20 h on three lanes at §12's rate.
   - **The rule** is `b1_kakuna`, unchanged (§6's interval: both clusterings, the wider decides, Satterthwaite
     df, two-sided 90 %, the 0.005 pp boundary, INCONCLUSIVE under 95 % of a panel's games or over a quarter
     timed out). **CONFIRMING contrast: `candidate_U`, the mean of the three candidates minus P\*, on U.**
     POSITIVE (lo > 0), NEGATIVE (hi < 0), SPANS-ZERO. REPORTED, never a class: `candidate_F` (forum72 alone),
     each candidate's own rate on each panel, the two bootstraps, and a FILES-FIXED figure, the contrast's
     team-clustered standard error from the record's `v_t_pp2` with no seed term ("these four files on other
     teams").
   - **What the class does.** The read adopts nothing by itself. POSITIVE: this lineage's plateau is above P\*
     on unfamiliar teams, and the orchestrator MAY re-base `pstar_plateau` with `python -m main.baselines set …
     --reason` citing the record; which candidate's file would become the baseline is not registered here.
     SPANS-ZERO: P\* stands, and the result is never quoted as "equal to P\*" or "no gain". NEGATIVE: P\* stands.
   - **Power, said plainly: the read is WEAK and conservative.** P\* is ONE run, so the rule charges it the
     candidates' pooled seed variance on 2 degrees of freedom. `kakuna_oc_pstar.py` in this folder is the
     registration's simulation (`kakuna_oc.py`, imported) with the arms table and the contrast changed: 4,000
     experiments a cell, seed 20261109, the registration's team model (our-team SD 10 pp, their-team SD 9 pp,
     team-by-arm 5 pp); its log is `kakuna_oc_pstar.log`. For `candidate_U` at the registered level:

     | seed SD | false POSITIVE at 0 | coverage at 0 | median half-width | P(POSITIVE) at +4 pp | at +6 pp | at +8 pp | found four times in five from |
     |---|---|---|---|---|---|---|---|
     | 0 pp | 0.0003 | 0.9995 | 4.94 pp | 0.22 | 0.76 | 0.98 | 6.4 pp |
     | 1.0 pp | 0.0013 | 0.9972 | 5.10 pp | 0.24 | 0.61 | 0.88 | 7.4 pp |
     | 1.5 pp | 0.0063 | 0.9865 | 5.38 pp | 0.22 | 0.48 | 0.76 | 8.6 pp |
     | 2.5 pp | 0.0217 | 0.9560 | 7.68 pp | 0.18 | 0.33 | 0.49 | above 10 pp |

     A true +4 pp over P\* reads POSITIVE about one time in five. The read finds a gain reliably only from
     about 6.5 to 8.5 pp, and it almost never errs the other way (a false POSITIVE in at most 2.2 % against a
     nominal 5 %). `candidate_F` is weaker still: at +4 pp it reads POSITIVE in 0.03 to 0.06, with a half-width
     of 8.6 to 9.5 pp. The seed SD of a BOUNDARY-1 cell at its plateau is unknown.
   - **Why this rule, and what it cannot say** (flagged, §17 item 58). The rule asks whether this LINEAGE's
     plateau is above P\*'s lineage, and with one P\* run no rule answers that tightly. The narrower question,
     "are these three files above this P\* file", is the REPORTED files-fixed figure: at the simulation's team
     model the contrast's true SD with no seed spread is 1.29 pp (the log's "true SD of psi"). No existing rule
     classes it for three candidates (x26c's `anchor_trajectory` is one file against one). The log's section
     (1b), a paired composition that is NOT registered, shows the size of what a different variance rule would
     buy: a median half-width of 2.87 pp and P(POSITIVE) at +4 pp of 0.69 at a seed SD of 0, and 3.97 pp and
     0.49 at 1.0 pp.
   - **Guards.** A candidate enters the read only if its pin history is still ONE entry from step 0 (item 8)
     and its K9(b) read through its stop step is not VOID (§10's rule, by the kit's `python -m main.b1.look
     check-run`; **UNVERIFIED:** that the kit's check reads a run past 100M). A candidate that fails is
     REPORTED and not read. With two candidates the rule still reads, on 1 degree of freedom; with one it
     refuses and no class is read. **UNVERIFIED:** nothing was simulated below three candidates.
   - **The spec is not written today**: the cell, the stop steps and the pin do not exist. A records commit
     writes `read_spec_plateau_pstar.json` after the last leg and before `plan`, filling ONLY the three run
     names, their stop steps and `pin`. Everything else is fixed here: `anchor {"kakuna": {"opponent":
     "metamon:Kakuna", "teamsets": ["heldout72_hpfix", "forum72", "p72"], "unit_seeds": "0-35", "models": [the
     four]}}` and `decision {"rule": "b1_kakuna", "params": {"group": "kakuna", "contrasts": {"candidate_U":
     {"arms": {"cand": 1.0, "pstar": -1.0}, "panels": ["heldout72_hpfix", "forum72", "p72"]}, "candidate_F":
     {"arms": {"cand": 1.0, "pstar": -1.0}, "panels": ["forum72"]}}, "reported_contrasts": ["candidate_F"],
     "nets": {}, "level": 0.9, "games_per_panel": 720, "min_games_frac": 0.95, "bootstrap": {"draws": 10000,
     "seed": 20261109}}}`. A draft of exactly this shape, with the C cell standing in, passes `python -m
     main.reads check-spec --pin-pending` at main `bd0a49871` (2026-11-16). It was not checked at the launch
     pin and it is not committed.
   - **The pin** is the launch pin first, so the candidates play on the code they trained on. **UNVERIFIED:**
     that P\* (config version 158, commit `9c0334890` in the registry) loads at the launch pin; `check-spec` and `plan` are
     the check. If it does not, the pin is the oldest main commit at which all four load, with the reason in
     slot S9. §9's "each at its own pin" is read as: each file is loaded through its own recorded config
     version by the read's ONE pin, which is how the x26c read loaded P\* beside its continuation.
   - **Playing it.** `python -m main.reads plan` once the last candidate exists, then `run --lane anchor
     --concurrency 3`, under item 6's priority; `record` writes the class.
5. **§8's printed request name, corrected: cosmetic.** §8's Ledger bullet gave `b1_eq61m_<panel>` as the EQ
   look's request, the name at the guessed ρ. The EQ step is 71,000,000 (slot S3), so the name is
   `b1_eq71m_<panel>`. The kit builds the name from `--eq-step`, so no request, family or game changes; only
   the example in the text did.
6. **Lanes: BOUNDARY-1's Kakuna read comes first, and that priority is stated HERE.** X70's three crosses are
   priced at ≈ 53 CPU lane-h on the same three anchor lanes (its PREREG §11). From `plan`'s copy of the twelve
   finals until the Kakuna record exists, the three anchor lanes on the agent cores are this read's and no other
   read's CPU games share them. X70's crosses go on the card, as its own §12 option A already says (≈ 1.3
   GPU-h; **UNVERIFIED:** that rate, no cross was played on the card), or wait for the record. The same
   priority holds while item 4's read plays. The plateau ticks of item 3 claim no priority and yield to either
   read. X70's PREREG is not edited by this amendment: its GO names which of the two it takes.
7. **REPORTED, no statistic moves: the width factor is "width plus the learning-rate controller's response to
   it".** `python -m main.dose` on the eight runs complete at 50M (2026-11-16, each at ≈ 50.05M steps, effective
   batch 65,536 and 10 epochs on every run) reads these median learning rates: C 1.736e-4 (`rb_b1c_s5101`) and
   2.083e-4 (`rb_b1c_s5102`); Br 2.5e-4 (`rb_b1br_s5105`) and 2.083e-4 (`rb_b1br_s5106`); and **1.005e-4 on all
   four wide runs** (`rb_b1w_s5103`, `rb_b1w_s5104`, `rb_b1wb_s5107`, `rb_b1wb_s5108`). The rate is the
   KL-adaptive controller's, and the registered argvs differ in the lever flags alone, so the gap is the
   controller's response to the wider trunk: the wide runs train at 0.40 to 0.58 of the narrow runs' rate. A
   width WIN, LOSS, NO-USEFUL-GAIN or UNDECIDED is therefore about "256 wide, at the rate the controller chose
   for it, under the recipe tuned at 128"; it does not separate the trunk's width from the step size. This
   sharpens §16's width bullet and changes no view, bar, class or statistic. The twelve runs' medians at 100M
   are REPORTED beside the 100M outcome. **UNVERIFIED:** why all four wide runs sit at exactly 1.005e-4 (a
   bound of the controller is one reading; it was not checked); the four runs not yet at 50M are unread.
8. **A precondition on every resume of a BOUNDARY-1 run: the run's own torch, 2.8.0+cu126.** It covers phase
   2's twelve resumes, every form (b) or (c) resume, and every leg of item 3.
   - **Why.** The pin's `src/agents/model/snapshot.py` (`_update_pin_history`) extends a run's last pin entry
     only while BOTH the commit and the torch version are unchanged. A save under another torch appends a
     second entry, and §10 then refuses the run at every later look (ONE pin entry from step 0; one torch
     version across a look). That is neither of §10's two replacement causes: the run would be lost to an
     operator error with no remedy registered.
   - **What holds today.** `rb_b1c_s5101`, `rb_b1w_s5103` and `rb_b1wb_s5108` each carry one entry: the launch
     pin, `first_step` 0, torch `2.8.0+cu126` (read 2026-11-16); the look-readiness review reports the same of
     all eight complete runs. `gen3ai_torch28` carries 2.8.0+cu126. Main's launcher
     (`src/main/launcher/torch_runtime.py`) requires the run's recorded torch on every `--model` launch, by
     release and CUDA build, and refuses with `FATAL_CONFIG` unless `--allow-torch-switch` is typed.
   - **The precondition**, checked on the `--dry-run` that already precedes every resume (§14): it prints `run
     torch   : 2.8.0+cu126`, an `interpreter :` line at torch 2.8.0+cu126, and `role : RESTART of
     models/<run>`. `--allow-torch-switch` is never typed on a BOUNDARY-1 run. Any other reading is a HOLD for
     the orchestrator and nothing launches. The shared environment is not updated while a BOUNDARY-1 run can
     still be resumed.
9. **Records.** Slot S9 holds every owner notification with its time and text, every ruling, every default that
   acted, each leg's command, dry run, realised GPU-hours and plateau status, the ticks' device and verdicts,
   and the plateau read's spec commit and record.

### Amendment 7 (2026-11-17): the banked runs' retention; a disclosure of two rehearsals that played BOUNDARY-1 runs into scratch

Written during phase 1 (nine of the twelve runs complete at 50M and [10] `rb_b1w_s5111` training at the driver's
last record folded here, 2026-11-17 12:05 PST; the 50M look needs all twelve), before the 50M look and every
other look, on the orchestrator's instruction, from the Training session's pending list
(`~/.claude/jobs/x35/b1/S8_pending.txt`; outside the repository). **Blind to every score, with the one disclosure
of item 2: no registered look has been planned or played and no Kakuna row exists; the writer of this amendment
did not open, list or read the rehearsals' scratch outputs and reports only what the pending list says of them.**
**It moves no bar and no class**: the +4 pp bar, the −2 pp harm stop, the 1.76 pp floor, the 90 % level, the
0.005 pp band, the views, the classes and their order, the net rule, the panels, the pairs a cell, the seeds, the
run names, the argvs, the budget, the Kakuna rule, the K9(b) ceilings and reader, §10's guards as worded and its
two replacement causes are as they were; §5, §6, §8 and §9 are untouched, and so is every default of
Amendment 6. The launch pin and the kit commit do not move. The same pending list's operations records are in
slot S8 below.

1. **Retention of the twelve runs, as the orchestrator's record words it (2026-11-17 03:20 PST):** "S9, retention
   (2026-11-17): the twelve BOUNDARY-1 runs rb_b1{c,w,br,wb}_s51NN are never thinned, moved or rewritten after
   section 9 closes, until a written owner decision releases them. Their 50M and 100M look checkpoints, sidecars
   and final models are the controls of every fresh-cell arm. Held by archive_grooming_tiers.BANKED_B1_PREFIXES
   and models_retention_policy.md, commit 07fc04c1d."
   - **What it adds.** A constraint on what is done with the run directories once §9 has acted (its rows, the
     continuation of Amendment 6 item 3 and the read of item 4 included, all of which still run as registered).
     It names no outcome and follows from none; no row of §9 changes.
   - **Where it is held.** `07fc04c1d` is on main (`docs(retention): BOUNDARY-1's banked cells are protected`);
     the constant is in `src/main/ops/archive_grooming/tiers.py` and the policy is
     `designs/research_state/models_retention_policy.md`. **UNVERIFIED here:** that the constant's prefixes cover
     exactly the twelve run names (the code was not re-read for this amendment).
2. **DISCLOSURE: two CPU rehearsals played real head-to-head games between BOUNDARY-1 runs, into SCRATCH ledgers
   only.** Amendment 6's blindness statement says no head-to-head game between BOUNDARY-1 runs exists; that was
   true when it was written and is no longer true of scratch. As the orchestrator's record (2026-11-17 04:32
   PST) states them:
   - **(1) The `drive_look.sh` rehearsal, 2026-11-16 / 17**: on 8 of the 12 runs' 50M finals, 96 cells × 1 pair
     (192 games), plus a minimal pass on the real `b1_look_pin`. Its read returned INCONCLUSIVE (pairs / draws),
     and a relaxed in-process statistic run exercised the code path.
   - **(2) The `b1_fresh_cell` kit rehearsal, 2026-11-17**: on 1M checkpoints (C 5101 and W 5103 against C 5102
     and W 5104), 4 pairs a cell.
   - **What reached whom.** No number from either reached the orchestrator or any registered record. The scratch
     outputs (the look rehearsal's scratch directory and the fresh-kit agent's scratch) **are not to be read**.
   - **What it changes: nothing.** No term changes. No rehearsal game is a registered game: none may enter a
     look, a cell, a ledger of record or any count.
   - **UNVERIFIED:** everything in this item beyond the record's own words. The games' counts, the checkpoints
     and "no number reached the orchestrator" are the orchestrator's statement and were not checked against the
     scratch outputs, by design.

### Amendment 8 (2026-11-17): the learning-rate report beside each look. REPORTED; no statistic moves

Written during phase 1 (nine of the twelve runs complete at 50M; [10] `rb_b1w_s5111` training, its last
TensorBoard row at 49,767,440 steps when the report's tool was run on 2026-11-17 at about 13:30 PST; [11]
`rb_b1br_s5112` and [12] `rb_b1wb_s5113` with no run directory; the 50M look needs all twelve), before the 50M
look and every other look is played, on the orchestrator's instruction, from the learning-rate handoff
(`~/.cache/gen3ai/handoffs/b1_lr_confound_plan_2026-11-17.md`, its §3, §4 and the first draft block of its §7;
outside the repository). **It touches §7 and §16 only. It moves no bar, class, view, panel, pair count, seed, run
name, argv, pin or kit commit, and adds no look, cell or game**: the +4 pp bar, the −2 pp harm stop, the 1.76 pp
floor, the 90 % level, the 0.005 pp band, the views, the classes and their order, the net rule, the panels, the
pairs a cell, the seeds, the run names, the argvs, the budget, the Kakuna rule, the K9(b) ceilings and reader,
§10's guards as worded and its two replacement causes are as they were; §5, §6, §8 and §9 are untouched, and so
are every default of Amendment 6 and the retention of Amendment 7. Nothing it reports enters a statistic, a
class, a guard or a plan: `main.b1.look` reads none of it. **What was read to write it is item 3; it is written
with no game result, and not without the training curves.**

1. **The record, beside the 50M and the 100M outcome and beside Amendment 6 item 7's medians.** It is produced
   by `python -m main.b1.lr_report --look 50M --displacement` and `python -m main.b1.lr_report --look 100M`
   (`src/main/b1/lr_report.py`) on all twelve runs. The tool REFUSES, naming the run, when a registered run is
   missing or has not reached the look's step; it never drops one. It reads each run's own TensorBoard files
   (`train/learning_rate` and `train/approx_kl`, one row an update) and, for the displacement, checkpoint zips;
   it writes nothing in a run directory and refuses an output path inside a models directory.
   - **Per run**, on the rows up to the run's first row at or after the look's step (within one checkpoint
     interval of it, the look's own checkpoint rule), "the second half" being those at or after half the look's
     step: the geometric-mean learning rate over the second half; the rate at the look's step and its rung, the
     integer k in 3e-4 × 1.2^k (a rate within float error of a rung is on it, one clearly off the ladder is
     reported as off it, and one that is neither is refused, never rounded); the summed `train/approx_kl`, over
     the second half and over every row up to the look; and the median over the second half's updates of
     `train/approx_kl` / LR².
   - **Per factor** (width; breadth beside it, for symmetry), the ON / OFF ratio of each of those with its 90 %
     interval over the twelve runs, the other factor matched: least squares on the log of the per-run value with
     an intercept and an additive term for each factor, the interval from Student's t on runs − 3 degrees of
     freedom (9 at twelve runs). **The interval is run-to-run spread and nothing else**: the rate is quantized
     on the ladder and no effect of a restart on the controller is modelled.
   - **Once, at 50M** (`--displacement`): the root-mean-square displacement per weight between each run's 30M
     and 50M checkpoints (each the first at or after its step), by module group: the trunk's tensors the width
     lever resized, the projection's weight, the policy tower, the critic head and the embeddings, and beside
     them the trunk's same-shape tensors and the pointer head (resized, same shape). The groups come from the
     checkpoints' own parameter names, and "resized" is read off the runs. It is the NET displacement, not a
     path length, and a per-weight mean hides which weights moved.
   - **The tool is not the kit.** It is on main from the commit that adds this amendment and is run from main.
     It plans nothing, plays nothing, and nothing the look checks reads it; the kit commit `1d592e6cd` and the
     launch pin do not move.
   - **Checked by executing it on the nine complete runs, 2026-11-17** (five narrow, four wide; 6 degrees of
     freedom), against the handoff's §3, which computed the same figures with scratch scripts. Width, wide /
     narrow:

     | quantity | the handoff | `main.b1.lr_report` |
     |---|---|---|
     | geometric-mean rate, 25M to 50M | ×0.48 [0.45, 0.51] | ×0.477 [0.448, 0.509] |
     | summed `train/approx_kl`, 25M to 50M | ×1.03 [1.00, 1.05] | ×1.025 [1.000, 1.050] |
     | summed `train/approx_kl`, 0 to 50M | ×1.06 [1.03, 1.09] | ×1.059 [1.033, 1.086] |
     | median `train/approx_kl` / LR², 25M to 50M | ×4.4 [3.9, 4.9] | ×4.359 [3.913, 4.856] |
     | displacement 30M to 50M, policy tower | ×0.31 [0.28, 0.34] | ×0.309 [0.280, 0.341] |
     | displacement, trunk's resized tensors | ×0.44 [0.42, 0.46] | ×0.442 [0.423, 0.462] |
     | displacement, trunk's same-shape tensors | ×0.59 [0.55, 0.64] | ×0.591 [0.548, 0.637] |

     The rung at 50M is −3 on all five narrow runs, −8 on `rb_b1w_s5103` and `rb_b1w_s5104`, and −7 on
     `rb_b1wb_s5107` and `rb_b1wb_s5108`. **UNVERIFIED:** the three runs not yet at 50M are unread, and the
     twelve-run figures (9 degrees of freedom) will differ from these. The tool has read no real 100M row: its
     rule for a resumed run's event files (a later file supersedes an earlier file's rows at or after its own
     first step) is tested on synthetic files only, and superseded no row on the nine runs.
2. **§16's width bullet gains the draft's sentence, its three blanks filled from item 1's nine-run figures and
   labelled so there.** The controller held the policy change per update equal across widths to within a few
   percent (summed `train/approx_kl` ×1.03 [1.00, 1.05] over 25M to 50M, ×1.06 [1.03, 1.09] over 0 to 50M); the
   wide arms' learning rate was ×0.48 [0.45, 0.51] the narrow arms'; the layers the lever did not widen moved
   ×0.31 to ×0.59 as far between 30M and 50M; and the factor is width with every unwidened layer at about half
   its step. The twelve runs' figures are item 1's record at each look and do not edit that sentence.
3. **DISCLOSURE: what was read to write this, and what was not.**
   - **The writer of the handoff** read, on 2026-11-17, of the nine runs complete at 50M (`rb_b1c_s5101`,
     `rb_b1c_s5102`, `rb_b1c_s5110`, `rb_b1br_s5105`, `rb_b1br_s5106`, `rb_b1w_s5103`, `rb_b1w_s5104`,
     `rb_b1wb_s5107`, `rb_b1wb_s5108`): the learning-rate, KL, clip, gradient-norm, entropy-loss, value-loss and
     explained-variance series, and checkpoint weights. Its provenance section also lists the per-epoch KL and
     `train/dose_rate` series and the checkpoints' optimizer state.
   - **The builder of the tool** read, the same day: the handoff, its scratch scripts and the series files they
     extracted; through the tool, the learning-rate and KL series and the 30M and 50M weights of the same nine
     runs (the tool's reader passes over every tag of an event file and keeps those two); the learning-rate
     fields of `rb_b1c_s5101`'s `metadata.json`; and the run directories' file listings. The tool's twelve-run
     default also opened `rb_b1w_s5111`'s two series and refused; it printed that run's last step and nothing
     else.
   - **Neither read** a game outcome, `eval/*`, `signal/outcome_*`, `rollout/ep_rew_mean`, a snapshot ladder, a
     ledger or a rehearsal's output.
   - **What that leaves.** The entropy-loss, value-loss and explained-variance series are training diagnostics
     that differ by arm, so this amendment is not written blind to how the arms trained. No registered look has
     been planned or played, and no game result of any kind was read.
4. **The registrar's choices, flagged for the orchestrator** (here, since §17 is not touched): the summed KL is
   reported on BOTH windows, because the draft's sentence reads either way and the two differ (×1.03 and
   ×1.06); breadth's ratios and three module groups beyond the draft's five are reported beside the rest; item
   2's sentence carries nine-run figures now rather than blanks filled after a look; and it says "equal to
   within a few percent" where the draft said "equal", because the 0-to-50M interval excludes 1.

### Amendment 9 (2026-11-26): the plateau read's spec is written by a builder, from the chain's candidate markers; the choices item 4 left open

Written while Segment B trains (the three C runs have each finished their leg to 150M; `rb_b1c_s5101` is training
toward 200M; no `<run>.candidate` marker exists), before any candidate exists and before any game of Amendment 6
item 4's read is planned or played, on the orchestrator's instruction. **It touches this section only, and
Amendment 6's text is not edited** (the continuation chain checks its section's hash). **It moves no opponent,
panel, unit seed, game count, model, arm, contrast, level, bootstrap, class, guard or priority of item 4**; it
records how the three things item 4 left unfilled are filled, and each choice the filling forces. **What was read
to write it:** the chain's script and its record directory (`legs.tsv`, the three `_to150M.arm_end_check.json`
files), the three runs' `metadata.json` pin histories and file listings, their 150M checkpoints and P\*'s file
(copied and loaded as stand-ins, item 4 below), and the baseline registry. No game outcome, `eval/*` series,
ledger or ladder was read; that `rb_b1c_s5101` continues past 150M is the one plateau fact its writer knew.

1. **The writer of the spec is a tool, `python -m main.b1.plateau_read build`** (`src/main/b1/plateau_read.py`,
   pinned by `plateau_read_test.py`). Item 4 says a records commit writes `read_spec_plateau_pstar.json` "after
   the last leg and before `plan`, filling ONLY the three run names, their stop steps and `pin`". The tool is that
   writer, so the spec is not committed today (a `final` reference cannot carry a pending `min_step`). It holds
   item 4's `anchor` and `decision` blocks, P\*'s path and sha256, the `final` reference's `quiet_s` and the
   price as constants, and its test compares each with Amendment 6's text in THIS file, so a constant cannot
   drift from the registration. It takes the candidates from the chain's markers
   (`~/.claude/jobs/x35/segB/<run>.candidate`: `run`, `tag`, `stop_step`, `newest_checkpoint`, `final`,
   `final_sha256`), never from a typed path: the run names are the cell's (`main.b1.arms`), `min_step` is the
   marker's `stop_step`, and `--pin` is typed once. Without `--out` it writes nothing and prints the read's size.
2. **Choices item 4 left open, each flagged for the orchestrator.** None enters the statistic.
   - **Names.** The read is `boundary1_plateau_pstar_2026-11-16` (Amendment 6's date). A candidate's label is its
     run name less `rb_` (`b1c_s5101`), its `seed` the run's; P\* is label `pstar`, arm `pstar`, seed 2601 (its
     run's). `anchor.models` lists the candidates in launch order, then `pstar`.
   - **The spec's `note`** carries each candidate's stop step and plateau tag, and any run left out with its
     reason. That is more than "ONLY the three run names, their stop steps and `pin`"; a note is read by no rule.
   - **P\* is named through the registry** (`pstar_plateau`), and the tool REFUSES if the registry no longer
     resolves to item 4's file and sha256: a re-base before the read would change the comparator.
   - **Where it plays.** State `~/gen3ai_archive/boundary1_plateau_pstar`; the playing checkout is a detached
     worktree at the pin under `/home/goodlad/dev/gen3ai-reads/`; the spec is read by its path in main.
   - **`--hours 24`.** `python -m main.reads run` refuses without a stop and item 4 names none. 24 h bounds one
     supervisor's life (the read is priced at ≈ 20 h on three lanes); the spec carries no `allow_partial_at_stop`,
     so a stop is never a read, and `run` is re-issued until no unit is unplayed, as §14 says of the Kakuna read.
   - **The price printed.** `plan` and `status` print units, not games or lane-hours, so the tool prints them:
     units × 20 games, at 144 games a lane-hour (§12's Kakuna row: 25,920 games, ≈ 180 lane-h) on three lanes.
   - **The FILES-FIXED figure** is `python -m main.b1.plateau_read files-fixed --record <record>`: the square
     root of the record's `v_t_pp2`, for both contrasts under BOTH clusterings, with the wider named. Item 4
     names no clustering; the figure is REPORTED under each and classes nothing.
3. **How item 4's two guards are read, and what is refused rather than decided.**
   - **Pin history**: the run's `metadata.json` holds exactly ONE entry, at the run's pin, from step 0, whose
     last step reaches the stop step. Otherwise the candidate is LEFT OUT (REPORTED and not read).
   - **K9(b)**: read from the chain's recorded arm-end check at the stop step
     (`<run>_to<N>M.arm_end_check.json`, the output of the kit's `python -m main.b1.look check-run --arm-end`),
     which must name this run, pin and step. VOID leaves the candidate out. Item 4 says "not VOID" and the kit's
     check passes only on PASS: any other reading (INCONCLUSIVE, HOLD, another problem the check names) is
     decided by neither text, so the tool REFUSES, writes nothing, and the case goes to the orchestrator.
     **Item 4's UNVERIFIED is resolved for 150M:** the kit's check read all three runs at 150,000,000 (the
     chain's records, read 2026-11-26: `ok` true, K9(b) PASS). A candidate that stopped at 100M without a leg
     has no check beside the markers (`--checks` names another directory); no run is in that case.
   - **Refused, nothing written:** a run of the cell with no marker yet (the read is not ready until every run
     has stopped); a marker that is not the chain's shape, or one for a run outside the cell; a
     `final_model.zip` that no longer hashes to its marker; fewer than two entering candidates (item 4).
   - With two candidates the spec carries three models: 6,480 games, ≈ 45 lane-h, 1 degree of freedom.
   - `--run-pin` names the commit the candidates trained at when the read's pin is not the launch pin (item 4's
     fallback); by default the two are the same.
4. **Validated by execution on stand-ins, 2026-11-26; no game was played.** In a scratch directory: three markers
   of the chain's shape naming each run's newest 150M checkpoint as a stand-in final (`stop_step` 150,000,000),
   copies of the three arm-end checks, and a scratch models root (`GEN3AI_MODELS_DIR`) holding those files and
   P\*. The tool wrote the spec and printed **4 models, 432 units, 8,640 games, 60.0 lane-hours, 20.0 h on three
   lanes**. In a checkout at the launch pin `15136b61634b667bb9da5ccc6647ff9265238829`, `python -m main.reads
   check-spec` passed (rule `b1_kakuna`, `is_head` true), `plan` settled and copied all four files (the stand-ins
   at steps 150,000,011, 150,000,010 and 150,000,046; P\* at 280,000,170, sha256 `814823c514fb…`) and planned 108
   units a model, and `status` read 432 planned, 0 counted.
   - **Item 4's UNVERIFIED on the pin is resolved as far as a load:** at the launch pin, on the CPU, the anchor
     lane's own loader (`main.anchors.core_side.load_policy`, `auto`) loaded P\*'s planned copy through the
     `bare` path (5,624,179 parameters, step 280,000,170, eval mode) and a stand-in candidate the same way
     (2,609,183 parameters). **The read's pin is therefore the launch pin.**
   - **UNVERIFIED:** a game of P\* at the launch pin (none was played; the read's first units are the check,
     and a failure there goes to the orchestrator before any re-pin); the real finals, which do not exist;
     `files-fixed` on a played record (no `b1_kakuna` record exists yet; the test's record is synthetic).
5. **The commands, once the last marker exists** (the first in a worktree of main, for the S9 records commit; the
   rest in the checkout at the pin, CPU lanes under Amendment 6 item 6's priority):

   ```bash
   python -m main.b1.plateau_read build --cell C --pin 15136b61634b667bb9da5ccc6647ff9265238829 \
       --out designs/research_state/measurements/boundary1_scratch_2026-11-09/read_spec_plateau_pstar.json
   python -m main.reads check-spec --spec <spec>
   python -m main.reads plan   --spec <spec> --state ~/gen3ai_archive/boundary1_plateau_pstar
   setsid nohup python -m main.reads run --state ~/gen3ai_archive/boundary1_plateau_pstar --lane anchor \
       --concurrency 3 --hours 24 > ~/gen3ai_archive/boundary1_plateau_pstar/anchor.log 2>&1 &
   python -m main.reads record --state ~/gen3ai_archive/boundary1_plateau_pstar
   python -m main.b1.plateau_read files-fixed --record ~/gen3ai_archive/boundary1_plateau_pstar/record.json
   ```

### Amendment 10 (2026-12-07, with X75's registration): training past 300M is X75's, in FORKS; the candidates' run dirs stay unwritten

**A pointer; it registers nothing by itself. It lands in the commit that registers X75.** Amendment 6
item 3, at the bound: a run at 300M without `TIER1_PLATEAU` is NOT-PLATEAUED, "and training it further needs a new
amendment". This is that amendment. Written after the candidates' read against P\* (`candidate_U SPANS-ZERO`,
2026-11-30) and after X73's forks of them, so NOT blind to this registration's own games; it is blind to every
game of the continuation it points to, none of which exists.

1. **The continuation past 300M is registered in its own file**:
   [`../x75_b1_dose_2026-12-07/PREREG.md`](../x75_b1_dose_2026-12-07/PREREG.md) (X75, full tier).
2. **It does NOT continue the three runs in place, and item 3's "No fork, no new run name" does not bind it.**
   Amendment 7 item 1 and `designs/research_state/models_retention_policy.md` protect the twelve run dirs ("never
   thinned, moved or rewritten … until a written owner decision releases them"), and a resume rewrites a run's
   final, metadata and pool in place. Item 3's in-place legs ran as registered because Amendment 7 excepted them;
   a new continuation has no such exception and asks for none. X75 therefore FORKS each candidate's 300M final
   into a new run (`rb_x75_b1c_s5101`, `_s5102`, `_s5110`) at the launch pin, from a sha256-verified archive copy
   of the final and of the files a fork reads beside it, and trains at most two 50M legs a lineage (400M) under
   item 3's stop rule read on the forked lineage and item 8's torch precondition. **Nothing under
   `models/rb_b1c_*` is written by X75**: the three finals keep the sha256 of their Segment B markers, so
   BOUNDARY-1's read, the fresh-cell frame's banked cell C and X73's `main.x73.forks.load_parent` re-hash stay
   valid, and the retention rule is neither used up nor in conflict.
3. **What X75 owns, and this registration does not:** the archive parents; the forks and every difference a
   fork makes against a restart (its §2.2); the hours stop on its own price; a Kakuna DOSE read of the lineages'
   files at 200M to 400M (the 200M to 300M files read in place from these run dirs, never copied or changed)
   beside the nominated swap finals; its labels and what they license. Its records live in X75's folder, not in
   slot S9.
4. **Nothing of BOUNDARY-1 moves**: no class, bar, view, panel, seed, run name, argv, pin or kit commit; the
   candidates stay the three 300M finals, NOT-PLATEAUED; their read and its `SPANS-ZERO` stand as recorded;
   `pstar_plateau` is unchanged. Tier 2 (slot S9 item (a)) stays open and REPORTED.

### Pre-launch and launch records

Written here, each before the launch or look it gates: the re-pin; §13's
results; ρ, §12 rewritten from it, and the EQ step; which block launched (phased or fallback); for EVERY launch its
date, run, `git rev-parse HEAD` of the main checkout, `python -m utils.core_split show`, and the early check's
JSON once the run has its first checkpoint; every FATAL, resume and replacement with its cause; every K9(b) record
(Amendment 2); every start failure and its retry (Amendment 3); every unsaved stop and its resume (Amendment 5);
every owner notification, ruling and default, each continuation leg with its plateau status, and the plateau
read's spec commit (Amendment 6, slot S9).

**The re-pin record (2026-11-12; §18's single re-pin, steps 1 to 6).** Written by the agent the orchestrator
named, on CPU (no GPU lease), in the commit after the launch pin. It launches nothing and fills none of the slots
below.

1. **The launch pin is `15136b61634b667bb9da5ccc6647ff9265238829`**: main's commit of Amendment 2 (`prereg(b1):
   Amendment 2 …`). Its parent is the
   kit's commit `35362d348`; it also holds the memory-fit unit and its follow-ups (`e112cbcbf`, `1fe7283f7`,
   `ef89ca99f`, `13c50a5e6`, `1d2aa1695`) and the test-only `90699348f`. This record's commit differs from the pin
   only under `designs/` (the records, the spec's `pin`, this file, STATUS and the backlog).
2. **What the pin adds since the registered `507d0c119`**: 42 commits, 363 files, 153 of them under `src/`.
   - **Trainer, model or launcher code, on every run's path:** `e112cbcbf`, `1fe7283f7`, `ef89ca99f`, `13c50a5e6`
     (the memory fit, Amendment 2 item 6); `1d2aa1695` (the damage op reads OUR spread off the real context, so
     the CUDA forward + backward compiles at B = 2 again; every number bit-identical; no `ARCH_SIGNATURE`, config
     or floor change); `6e4a0300e` and `d4b0576ea` (the launcher's inherited-nice gate, Amendment 2 item 3).
   - **Trainer or model code behind a switch no BOUNDARY-1 run types** (each off by default, and each dry run
     says so): `251bbfb87` (the trailing magnet, `--magnet-kl-coef`, default 0.0; it adds the recipe row
     `magnet_kl_coef: 0.0` to `designs/production_config.json` and moves `MODEL_CONFIG_VERSION` 169 → 170);
     `3c7f3bedd` (`--belief-grad-mode move_label_only`); `d0e2715d8` (the human-replay clone's two uses behind the
     human-data lever; the dry runs print `human data : off`).
   - **Tests and goldens only:** `55334e88a` (two flag-off numerics goldens re-recorded behind config v165 to
     v168; its one head-to-head file is a test), `90699348f` (Amendment 2 item 6).
   - **The kit:** `c92a5e290` (three seeds a cell), `35362d348` (the base, the K9(b) reads).
   - **Not touched by any of the 42:** the observation encoder, the inference service, the Rust core, the
     head-to-head play code (`src/agents/observation`, `src/agents/inference`, `src/rust_sim`, `src/main/h2h`).
     `ARCH_SIGNATURE` (`gen3_mon_tied_gain_v1`) and the migration floor (145) are unchanged.
   - **The rest** are ops and gate fixes (`4038f8915`, `7c25230ba`, `b27c78383`, `5eabc4a79`, `218d093c0`,
     `f85f7f3dd`), a tools meter (`811c08ddc`), the X35 kit's CE-3d arms (`08b998d12`, `71c20b521`, `e9f55e723`)
     and registrations, verdicts and docs (X66, X67, X69, X60-T, CE-3d, R9's registry row, this file).
   - **`checkargs` and the dry runs at the pin resolve `production_config@8a9be0753ba9`** (the registered pin
     resolved `@51496e4209fc`; the whole difference is the `magnet_kl_coef: 0.0` row). Per argv: 1 of 32 recipe
     knobs differs from `recipe.fresh`, `ent_coef` 0.0125, TYPED, in all four arms; 2 of 42 ARCH-surface keys
     differ in W and WB (`d_model` 256, `trunk_ffn_dim` 512) and none in C and Br; `K9(b) check : warn (typed)`;
     0 unrecognised flags.
3. **The records, regenerated from a clean detached checkout of the pin** (`git worktree add --detach`,
   bootstrapped, `git status` empty): [`launch_block.txt`](launch_block.txt) (`python -m main.b1.arms describe
   --pin 15136b61634b667bb9da5ccc6647ff9265238829`: twelve fresh launches, then twelve resumes, each with its
   commented dry-run form; its second line
   names the pin), and the eight-run block of the registered pin is deleted; `argv_`, `checkargs_` and `dryrun_`
   for `rb_b1c_s5101`, `rb_b1w_s5103`, `rb_b1br_s5105`, `rb_b1wb_s5107`; `read_spec_kakuna.json` now carries
   `"pin"` (spec sha256 `00269676…613b6a`), its twelve models and the model list `kakuna_rule_test.py` pins
   unchanged.
4. **The checks at the pin** (the same checkout, CPU):
   - `python -m main.b1.arms check --tree <checkout> --pin 15136b61634b667bb9da5ccc6647ff9265238829 --params`: `CHECK
     PASSED`. (a) 664
     `metadata.json` files and 4,017 directory names under the main checkout's `models/` and `~/gen3ai_archive`:
     no seed of 5101–5113 and none of the sixteen run names is taken; (b) the corpus `n1_proc_v1@ALL` verifies
     (data sha256 `99e3425a…0bad6`, 12,000 teams); (c) the control resolves the base and each arm differs from it
     by its lever alone, at 50M and at 100M; (d) parameters 2,609,183 (C, Br) and 6,258,079 (W, WB).
   - `python -m main.b1.resume_check static --tree <checkout> --pin 15136b61634b667bb9da5ccc6647ff9265238829`: `PASS:
     no difference`.
   - `pytest src/main/b1` on this record's tree: 266 passed, 0 skipped (no record-bound test skips). The kit's slow
     tier ran
     at `35362d348`, whose `src/` is the pin's: 5 passed (the cross-width pairing on CPU, the parameter counts).
5. **§13 items 1, 2, 6 and 7 at the pin, on CPU:**
   - **Item 1**: the kit's check, above. It is run again immediately before the first launch (§3).
   - **Item 2, the CPU half**: the four first-seed dry runs, from a nice-19 shell with the card hidden, exit 3
     with exactly two refusals each, `cuda devices` and `inherited nice`; every other preflight passes (the pin
     resolves, the run dir would be created, disk 165.9 GiB free against 14.45 GiB required, no display process
     on the card, the Showdown validator present). The card-visible half is slot S7.
   - **Item 6**: the static check above, and the two-segment smoke REPEATED at the pin
     ([`resume_check.log`](resume_check.log) is its transcript): arm WB, seed 5107, half = 4,000 steps, CPU
     `--debug`, the base typed. `PASS: no difference`; 68 checks ok and 7 notes, every segment exited 0, on the first
     run at this pin (1,299 s, peak 9.49 GB of a 16 GB cap). Phase 1 stopped at 4,346 and phase 2 resumed at that
     count, ending at 8,510 against the run-through's 8,203 (an update boundary is a count of completed games' rows);
     the optimizer (280 entries) and 809 policy tensors are tensor-equal across the stop; both runs record `ent_coef`
     0.0125, one matchup hash and one code version, `15136b61634b`. Its coverage is §4's: one arm, the CPU, a
     debug rollout shape. The phased block stays the registered one.
   - **Item 7**: `python -m main.reads check-spec --spec <this folder>/read_spec_kakuna.json`, with the spec's
     `pin` filled in and read on a checkout whose HEAD is the pin, reports the pin `15136b616…`, `is_head` true and
     `play_path_differs_at_head` 0. (The spec committed AT the pin carries no pin, so there is nothing to read
     in the pin's own tree.) This record's commit changes files under `designs/` only, none of them on the play
     path, and the read is repeated on it before it is pushed.
   - **Also read at the pin, though no item asks it**: the three CPU slow tests of
     `src/agents/model/update_performance_shape_test.py` that `90699348f` repaired pass (127 s; their CUDA cell is
     one of §13 item 3's).
6. **The pin is written** into this file's header, §3 and §14, `designs/STATUS.md` and the backlog's MF-5 row.

**Not done by the re-pin, and not claimable from it:** anything on the card. §13 items 3, 4 and 5 and the
card-visible half of item 2 are slots S1 to S7 below; the runbook is
`~/.cache/gen3ai/handoffs/b1_pin_runbook_2026-11-12.md` (≈ 3.6 GPU-h, 3.0 to 4.4). `13c50a5e6` and `1d2aa1695` as
main's commits had not run on the card when the re-pin was written (Amendment 2 item 6); the pilots' startup fit
check and item 3's compile cell were their first card runs, and both passed (slots S4 and S5 below).

**Slots only the card can fill (all at the launch pin). S1 to S7 were filled on 2026-11-12, every one green; their
records follow the table. S8 is written at and after the launch; phase 1 is in it whole. S9 (Amendment 6) was
opened on 2026-11-18 by the 50M look's STOP-HARM, an *owner* row; the 50M look's record, the survivor looks'
record (2026-11-21) and S9 follow S8.**

| slot | what | from |
|---|---|---|
| S1 | ρ (`rho_pre.rho_total`: wall-clock per step at 256 over 128, steady updates after the compile), with its provenance and regime | §13 item 4's two pilots |
| S2 | §12's table rewritten from ρ, with starts priced separately (cold, and warm once read) | S1 |
| S3 | the EQ step, 1,000,000 × ⌊100 / ρ⌋ (§7) | S1 |
| S4 | §13 item 3's record: the CUDA slow tests, each PASS / FAIL | the slow-gpu window |
| S5 | §13 item 4 (b) to (e)'s records, with the fit check's demand and headroom at 256 and at 128 | the pilots |
| S6 | §13 item 5's record: the cross-width cell | one played cell |
| S7 | §13 item 2 with the card visible, from a shell at nice ≤ 10: four dry runs, every preflight green | the leased agent |
| S8 | §13 items 8 and 9; the per-launch records; the warm start's cost; each run's realised GPU-hours; every start failure and its retry (Amendment 3); every unsaved stop, its lost steps and its resume, and the quit-save probe's record (Amendment 5); the twelve arm-end K9(b) records | at and after launch |
| S9 | Amendment 6's records: each owner notification (time, text), each ruling, each default that acted; each continuation leg's command, dry run (role, torch), realised GPU-hours and plateau status; the ticks' device and verdicts; the plateau read's spec commit and record | from the first owner row or the first leg |

**The slot records (2026-11-12; S1 to S7 at the launch pin, on the card).** Run by the Training session under one
GPU lease, 04:54 to 08:51 PST (≈ 3.95 h; the runbook planned ≈ 3.6), from a clean detached checkout of
`15136b61634b667bb9da5ccc6647ff9265238829`, with CE-3d's chain paused between its first and second fork. Every
item passed and nothing was skipped. Evidence: `~/.cache/gen3ai/b1_pin_2026-11-12/` (`results/`, `logs/`,
`slow_gpu_out/`; a scratch root, not in the repository). The pilots are `rb_b1pinpilot_w_s9203` (W's argv) and
`rb_b1pinpilot_c_s9201` (C's), each the kit's launch argv with only the seed and the run name changed, into a
scratch models dir; neither is a BOUNDARY-1 run and neither is read at any look.

- **S1, ρ = 1.392** (`rho.json`: `rho_pre.rho_total` 1.39214). Seconds per 1M steps over the steady updates:
  **734.59 at width 256** (37 rows, steps 300,288 to 3,936,256; median update 60.92 s, median collection 10.09 s,
  the update 86.0 % of the wall) against **527.67 at width 128** (37 rows, steps 300,800 to 3,937,792; 42.01 s
  and 8.93 s, 82.7 %). By part: `rho_update` 1.450, `rho_collect` 1.126. Regime: `ent_coef` 0.0125, the pool
  EMPTY (every row is before the seed at 4M), the launcher at its own nice 10, CE-3d not training. `rho_post`
  (after the seed) is null: the pilots stopped within five rows of it. Over all rows, evaluations and checkpoints
  included, the walls are 757.62 and 547.58 s per 1M and their ratio 1.384. **What ρ does not say:** the ratio
  late in training or with a full pool (UNVERIFIED).
- **S2, §12 rewritten** (above). The arithmetic:
  - Narrow, from `rb_x26_s2601`: 9.48 GPU-h to 50M, 19.55 to 100M, so 10.07 for phase 2. Wide = narrow × 1.39214:
    13.20, 27.21, 14.02.
  - Phase 1: 6 × 9.48 + 6 × 13.20 = 56.9 + 79.2 = **136.1**. Phase 2: 6 × 10.07 + 6 × 14.02 = 60.4 + 84.1 =
    **144.5**. Training: **280.6 GPU-h** (it was ≈ 311 at the guessed 1.65).
  - The interval's low end, at the pilots' own rates: 527.67 s × 100 = 14.66 GPU-h per narrow run, 734.59 s × 100
    = 20.41 per wide run, 6 × 14.66 + 6 × 20.41 = **210.4**. It is a floor (pool empty, the first 4M steps,
    evaluation and checkpoint time excluded); the central figure is X26's. The registered interval was ρ's guessed
    range (270–340); with ρ measured, what remains uncertain is the narrow hours, and these two readings bound it
    from below only.
  - Starts: a child lives six hours from its start. Narrow: 2 starts in phase 1 (9.48 h) and 2 in phase 2
    (10.07 h); wide: 3 and 3 (13.20 h, 14.02 h; two six-hour children train ≈ 11.3 h between them once each has
    spent ≈ 0.33 h starting). 6 × 4 + 6 × 6 = **60 starts**. Cold, launch to the last startup line before the
    first rollout: 1,195 s (W, 06:11:52 to 06:31:47) and 1,192 s (C, 07:27:02 to 07:46:54), 0.33 h, of which
    `T2 up in 886.1s` and `891.0s`, the prewarm 244.7 and 244.4 s, the fit check's dry update 30.8 and 21.5 s.
    60 × 0.33 = **≈ 20 GPU-h** if every start is cold (60 × 0.247 = 14.8 for the service's part alone). Both
    pilots' starts were cold (a new shared compile-cache entry each). **The warm figure is OPEN: read off the
    first run's first restart (S8).**
  - To the decision: 280.6 + ≈ 20 + ≈ 8 (four looks) = **≈ 309 GPU-h**; (280.6 + 20) / 24 = 12.5 days of
    training on the one card, the looks ≈ 0.3 day, Kakuna ≈ 2.5 days: **≈ L + 15.4 days**. At the low end (48
    starts, since a wide run then takes 2 a phase): 210.4 + 15.9 + 8 = ≈ 234 GPU-h, ≈ L + 12.3 days.
  - After a WIN: 56.5 − 19.55 = 36.95 GPU-h a narrow run from 100M to X26's plateau step; × 3 = 110.9, and
    × 1.39214 = 154.3 in a wide cell (it was 183 at 1.65). A fourth seed an arm: 2 × 19.55 + 2 × 27.21 = 93.5
    (it was ≈ 104).
- **S3, the EQ step is 71,000,000**: 1,000,000 × ⌊100 / 1.39214⌋ = 1,000,000 × ⌊71.83⌋, below §7's 99M cap. The
  look takes `--eq-step 71000000` and its requests are named `b1_eq71m_<panel>` (§8's printed example,
  `b1_eq61m_<panel>`, was the name at the guessed ρ; the code builds the name from the step). The floor's next
  step is close: 72M needs ρ ≤ 1.3889, and the all-rows ratio (1.384) would give it. The registered statistic is
  `rho_pre.rho_total`, so 71M stands; the EQ look is REPORTED and carries no class.
- **S4, the CUDA-only slow tests: 32 of 32 PASS at the pin** (`python -m main.ops.gpu_fill_window`, the
  `slow-gpu` window; one commit on every row, the pin; no NOT-PASS row, no skip; the tests' own time 71.8 min, the
  window 76 min, its supervisor exit 0 at 06:11:20 PST). Among them the two cells that had failed before:
  `extractor_compiles_test.py::test_production_arch_compiles_forward_and_backward_on_cuda` (the production
  forward + backward compile at B = 2 on Triton 3.4.0, 163 s) and the reference-offload cell
  (`saved_offload_test.py::test_on_the_card_the_bounded_reference_arm_matches_the_unbounded_one_and_peaks_lower`).
  **So `1d2aa1695`'s fix is now VERIFIED on the card at main's code**; a separate confirmation the same morning
  (`~/.cache/gen3ai/triton_fwdbwd_2026-11-11/summary.txt`, stamped 04:44 PST; torch 2.8.0+cu126, Triton 3.4.0)
  read the commit before the fix failing on the same kernel and the fix passing (forward + backward at B = 2,
  inference at B = 8).
- **S5, the pilots, §13 item 4 (b) to (e): all PASS at both widths.**
  - **Events, the same at 256 and at 128:** first checkpoint at 1,000,192; checkpoints at 1,000,192, 2,000,128,
    3,000,064 and 4,000,000; first evaluation at 2,000,128 (bots 0.4437 W, 0.4962 C, no seed); second at
    4,000,000 (0.7125 W, 0.725 C) and **the pool seeded there** (`snapshot_000004000000.zip`; the self-play
    share then 65 % W, 71 % C). §13 item 4's "first promotion into the self-play pool" was read as this seed;
    neither pilot ran to a later promotion. Rows logged after the seed: 4 (W), 5 (C). Last logged step 4,330,926
    (W, 44 rows) and 4,429,200 (C, 45 rows). W ran 06:11:52 to 07:26:34, C 07:27:02 to 08:27:26; each launcher
    made no restart and attached one child; no crash log, no bad line.
  - **(b)** the bf16 compile at 256 completed and the startup parity check passed (both widths; the prewarm took
    244.7 s at 256, 244.4 s at 128). **(c)** the inference CUDA-graph capture succeeded (`T2 up … backend graph
    on cuda`). **(e)** no parity gate FATAL through the seed and after it; the mid-run canary passed at update 10
    (W at step 988,416, C at 988,672) and the memory trend read OK at update 44 in both.
  - **(d) the memory fit** (`update_fit.json`, schema `gen3_update_fit_v2`, 98,304 rows, MiB; before each launch
    `nvidia-smi` read 33 MiB used of 12,288 with no compute app and no display process):

    | width | demand (peak reserved) | peak allocated | headroom | reachable card | above the 1,024 bar |
    |---|---|---|---|---|---|
    | 256 (W) | 9,372.0 | 7,210.6 | **1,398.5** | 10,770.5 | **374.5** |
    | 128 (C) | 7,060.0 | 4,930.5 | 3,710.5 | 10,770.5 | 2,686.5 |

    At `e112cbcbf` width 256 read 9,452.0 and 1,318.5. **The margin at 256 is thin**: more than 374.5 MiB held
    by anything else at a wide run's start refuses that start. Amendment 3 says what that is and what follows.
    `13c50a5e6`'s fit-check path ran here on the card at main's code for the first time, in both pilots.
  - **K9(b)** (`main.b1.look.k9b_read`, ceilings 1e-3 on the maximum and 1e-4 on the 99th percentile): W PASS
    through 4,330,926 (44 rows, maximum 1.10e-05, 99th percentile 4.5e-06), C PASS through 4,429,200 (45 rows,
    1.20e-05, 5.5e-06); no behaviour-policy line in either child log. **A PASS inside 4M steps says nothing
    about 100M at `ent_coef` 0.0125** (X26 first crossed 1e-4 near 137M, at 0.05): the early check, each look
    and the arm-end read are the guard (§10).
- **S6, the cross-width cell on the card: PASS.** `main.h2h`, W's against C's `checkpoint_1000192_steps.zip`, one
  cell: "1 cell(s), 2 checkpoint(s) — 2 architecture(s)"; one engine, "64 envs, T2 graph on cuda; 2 slot
  group(s)" (up in 1,359.6 s); 500 mirrored pairs, 1,000 games, exit 0, the row valid under
  `gen3_eval_count_row_v2`. W scored 40.15 % [37.37, 42.93] (W/L/D 399/596/5); at 1M steps that is a pairing
  proof and no evidence about width.
- **S7, the four first-seed dry runs with the card visible: every preflight green.** `rb_b1c_s5101`,
  `rb_b1w_s5103`, `rb_b1br_s5105`, `rb_b1wb_s5107`, from a shell at nice 0 (`inherited nice : ✓ 0 (<= 10)`),
  main at `96ff6448f`: 0 refusals each and "DRY RUN — this command would launch"; the child's code by
  `--pin-commit`; `K9(b) check : warn (typed)`; `ent_coef 0.0125 (TYPED)` against production's 0.05; no display
  process on the card; disk 170.21 GiB free against 17.88 GiB required. **The disk figure is the same for all
  four arms and wrong for each**: the preflight sized a checkpoint at 54.7 MiB from another lineage's archive run
  with the same `ARCH_SIGNATURE`, which does not carry the width; a B1 checkpoint is 35.5 MiB at 128 and
  77.3 MiB at 256 (the pilots' files). No launch is at risk at 170 GiB free; the defect is filed in
  `designs/ops/TECH_DEBT_BACKLOG.md` (§2 (g)), and **what the twelve runs need in total is not computed by any
  gate** (UNVERIFIED).
- **S8: written at and after the launch, and still OPEN.** It holds §13 items 8 and 9; each launch's record;
  the warm start's cost; each run's realised GPU-hours (§7; the first control run's hours to 50M check §12's
  central figure); every start failure and its retry (Amendment 3); every unsaved stop with its lost steps and
  its resume, and the quit-save probe's record once the Training session reports it (Amendment 5); the twelve
  arm-end K9(b) records. **Written so far (2026-11-18): run [1]'s two launches, the warm start's cost, all
  twelve runs at phase 1, the card check between [10] and [11], and the twelve K9(b) reads at the end of phase 1
  (the last two sub-items). Phase 2's launches are in the 50M look's record (its first) and the survivor looks'
record (all six, with C's and W's arm-end K9(b) reads at 100M) below.**
  Evidence: `~/.claude/jobs/x35/b1/` (the driver's records; outside the repository). Every launch is from main
  with `--pin-commit 15136b61634b667bb9da5ccc6647ff9265238829`, on an RTX 3080 Ti that `nvidia-smi` read at
  33 MiB used of 12,288 with no compute app, `gdm` inactive.
  - **[1] `rb_b1c_s5101`, first launch: 2026-11-12 17:18:18 PST**, by the Training session's driver v3, main
    at `60efef08c`, the GO marker at `63745f628`. Item 8: STATUS read at 17:18:14 (X60-T NO-TRANSFER, the
    owner's `ent_coef` 0.0125), no REOPEN. Item 9: `core split 5+3: trainer 0-4,8-12, agents 5-7,13-15 (the
    default: no state file)`, the trainer pinned to 0-4,8-12. Startup: the shared compile cache HIT the fresh-C
    entry `1bdf57369a43` (written by C's pilot at 07:27), `T2 up in 142.1s`, launch to `LEARNER FREEZE` 278 s
    (17:18:18 to 17:22:56). **Stopped by the driver at 17:32:34** (SIGTERM to launcher pid 911089, identity
    checked): the early check from the pin's look kit exited 3 at `checkpoint_1000192_steps.zip`, a bug in the
    kit (an open pin segment read as `last_step` 0; fixed in `1d592e6cd`), not anything in the run. **The stop
    was an UNSAVED STOP, form (b) of Amendment 5:** `CompileSentinel FATAL` at 17:32:34, no
    `final_model_interrupted.zip`, no crash log, and that launcher (main before `6183d2249`) printed "Quit
    complete" with exit 0; `latest.txt` named `checkpoint_1000192_steps.zip`, the dead child's last logged step
    was 1,086,720, so **86,528 steps were lost**, and nothing was resumed. The fixed kit's check-run on that
    directory before the move: exit 0, no problems, K9(b) PASS through 1,000,192. **The attempt was set aside
    whole at 19:26:00** by a same-filesystem rename (`mv -T`, nothing deleted, 42 MB) to
    `~/.cache/gen3ai/b1_aside/rb_b1c_s5101.EARLYCHECK_KIT_1` (Amendment 4: it spent no resume and no spare
    seed); its driver records are in `rb_b1c_s5101.attempt_EARLYCHECK_KIT_1/` with a `MOVE_RECORD.txt`.
  - **[1] `rb_b1c_s5101`, relaunch: 2026-11-12 19:26:24 PST**, by driver v4 (the early check and every look
    from the kit at `1d592e6cd`), main at `cf9258ab6`, the GO marker at `cf9258ab6`. Item 8: STATUS read at
    19:26:19, the same two lines, no REOPEN. Item 9: the same split as the first launch. The argv: `--restart-interval-hours
    6 --pin-commit 15136b61634b667bb9da5ccc6647ff9265238829 --arch production --ent-coef 0.0125
    --behaviour-check warn --checkpoint-every-steps 1000000 --steps 50000000 --seed 5101 --device cuda
    --log-level periodic --run-name rb_b1c_s5101`; its dry run: every preflight green, `inherited nice : ✓ 0
    (<= 10)`, disk 163.34 GiB free against 17.74 required. Startup: the cache HIT `1bdf57369a43` again,
    `T2 up in 155.2s`, launch to `LEARNER FREEZE` 304 s (19:26:24 to 19:31:28). **The early check PASSED at
    19:41:28** on `checkpoint_1000192_steps.zip`: no problems; K9(b) PASS through 1,000,192 (9 rows judged,
    maximum 4.77e-07 against 1e-3, 99th percentile 2.38e-07 against 1e-4); the canary at update 10 matched.
  - **The warm start's cost: 251 s, about 0.070 h.** It was read off [1]'s first restart, as §12 says. The
    six-hour mark was at 01:26:30 on 2026-11-13. The child reached a rollout boundary at 01:31:32 and was
    restarted from `final_model_interrupted.zip`; no signal was sent. The shared cache HIT the C-arm restart entry
    `70105b399543`, written by the quit-save probe at 17:57. `T2 up in 118.4s`, the compile reset and prewarm took
    81.0 s, and the restart line to `LEARNER FREEZE` was 251 s (01:31:32 to 01:35:43). The child log held no
    sentinel FATAL and no traceback. **What this does not say: what any other arm's first restart costs.**
    At the pin the shared key of a `--model` start carries the inert `--batch-size` default (4096) where a
    fresh start carries 2048, so a restart and a fresh start of one arm use different entries. Before the
    launch only the C arm's restart entry had been filled, by the probe. W's first restart is expected COLD;
    whether Br's and WB's share an entry with C's or W's is UNVERIFIED (read since: the last sub-item). On the
    probe a cold restart's service
    came up in ≈ 1,041 s. Both of [1]'s launches above started warm because C's pilot had filled the
    fresh-start entry.
  - **Runs [1] to [12] at phase 1 (written 2026-11-17 and 2026-11-18, from the Training session's driver
    records; each line of its list is checked against the logs by that session, not re-read here; [10]'s to
    [12]'s early checks were re-read from their JSON for this record).** **All twelve runs are COMPLETE at 50M
    ([2] to [12] logged with launcher exit 0), and PHASE 1 ENDED 2026-11-18 13:33:23 PST**, when [12] completed
    and the phase-1 driver exited. A green dry run is recorded for each of [4] to [12]; the core split is
    recorded as equal at [2] and as 5 + 3 from [4] on (the trainer on 0-4,8-12 from [7] on). Every early check
    PASSED on 9 rows with maximum
    4.77e-07 (ceiling 1e-3) and the canary at update 10 equal to eager. Times are PST; "fresh" is START to
    `LEARNER FREEZE`; "wall" is START to COMPLETE, restarts included (it is not a GPU-hours reading of the card).

    | # | run | START | fresh start (s; T2 s) | early check (99th pct) | restarts (s; T2 s) | COMPLETE (steps) | wall h |
    |---|---|---|---|---|---|---|---|
    | [1] | `rb_b1c_s5101` | 11-12 19:26:24 | 304; 155.2 | 19:41:28 (2.38e-07) | 1 warm: 251; 118.4 | 11-13 05:07:57 (50,000,412) | 9.69 |
    | [2] | `rb_b1w_s5103` | 11-13 05:10:54 | 285; 142.8 | 05:28:56 (not logged) | 1 COLD: 1,182; 878.8 | 11-13 18:31:43 (50,000,086) | 13.35 |
    | [3] | `rb_b1br_s5105` | 11-13 18:31:48 | ≈ 297; 136.9 | 18:45:51 (3.58e-07) | 1 warm: 295; 128.4 | 11-14 04:01:52 (50,000,082) | 9.50 |
    | [4] | `rb_b1wb_s5107` | 11-14 04:01:57 | 309; 138.6 | 04:19:59 (2.38e-07) | 2 warm: 286; 118.6, then not logged | 11-14 17:04:45 (50,000,127) | 13.05 |
    | [5] | `rb_b1c_s5102` | 11-14 17:04:51 | 280; 139.8 | 17:18:52 (2.38e-07) | 1 warm: 250; 119.0 | 11-15 02:36:31 (50,000,041) | 9.53 |
    | [6] | `rb_b1w_s5104` | 11-15 02:36:37 | 289; 139.7 | 02:54:38 (2.38e-07) | 2 warm: 239; 107.0 and 278; 121.4 | 11-15 15:37:27 (50,000,080) | 13.01 |
    | [7] | `rb_b1br_s5106` | 11-15 15:37:33 | 301; 137.0 | 15:51:35 (2.38e-07) | 1 warm: 280; 118.4 | 11-16 01:06:17 (50,000,139) | 9.48 |
    | [8] | `rb_b1wb_s5108` | 11-16 01:06:23 | 309; 137.8 | 01:24:24 (2.38e-07) | 2 warm: 266; 107.1 and 301; 119.2 | 11-16 14:05:09 (50,000,005) | 12.98 |
    | [9] | `rb_b1c_s5110` | 11-16 14:05:14 | 271; 137.7 | 14:19:16 (3.58e-07) | 1 warm: 249; 120.7 | 11-16 23:45:42 (50,000,220) | 9.68 |
    | [10] | `rb_b1w_s5111` | 11-16 23:45:49 | 368; 186.2 | 00:05:52 (3.58e-07) | 2 warm: 332; 158.4 and 374; 165.8 | 11-17 13:37:20 (50,000,117) | 13.86 |
    | [11] | `rb_b1br_s5112` | 11-17 13:49:48 | 372; 182.2 | 14:05:52 (2.38e-07) | 1 warm: 341; 151.1 | 11-18 00:03:38 (50,000,126) | 10.23 |
    | [12] | `rb_b1wb_s5113` | 11-18 00:03:46 | 395; 186.0 | 00:23:49 (4.77e-07) | 2 warm: 353; 151.0 and 350; 142.1 | 11-18 13:33:23 (50,000,201) | 13.49 |

    - **[2]'s launch** was from main at `5fecaee43`, the GO marker at `cf9258ab6`, the core split equal; the
      early check also read peak reserved 9,372 MiB (as at [4]; S5's figure at 256). [10]'s early check
      recorded torch 2.8.0+cu126 and its dry run 0 refusals, with "item 8 anchors present (as at [8])" in the
      record's words. [11] and [12] each launched with item 8's anchors present at main `524ae8490`, a dry run
      that read a FRESH run on torch 2.8.0+cu126, and the trainer on 0-4,8-12; [12]'s card read 33 MiB used
      with no compute app. Their argvs are [7]'s and [8]'s with the seed and the run name changed.
    - **The HOLD between [1] and [2], 2026-11-13 05:07:57: not a run event.** The cause was the Training
      session's own orphaned pytest trainer (pid 1672381, with a `rust_env_proc` 1673545), left by a pytest on
      the main checkout that timed out. The card idled ≈ 3 min (05:07:57 to 05:10:54) and the chain resumed
      with `--go --from 2` on the orchestrator's GO. No run was stopped, resumed or replaced by it.
    - **The card check between [10] and [11], 2026-11-17 13:37:21 to 13:49:48: not a run event.** A rehearsal
      of the look's engine on CUDA (the look pin, 2 cells of 1 pair on home72, a scratch ledger) FAILED with
      exit 4: its own `--max-run-s 720` bound killed the play (exit 89) during the cold compile of the two
      architectures' eval graphs, before any game. No game result exists and the real ledger was not touched;
      its CPU rehearsal had passed in 370 s. The card idled ≈ 12.5 min. The orchestrator ordered no rerun
      (≈ 14:15): the 50M look plays on CUDA with a fresh `TORCHINDUCTOR_CACHE_DIR` exported by its caller
      ("plan A"), which no look check reads. Between [11] and [12] the card idled ≈ 8 s.
    - **No start failure (Amendment 3) and no unsaved stop (Amendment 5) is in the records for [1]'s relaunch
      to [12]**; the restart lines logged for [6] to [12] each read no FATAL and no traceback. Every restart
      is logged at its child's six-hour mark; [9]'s to [12]'s are recorded as taken at the rollout boundary
      from `final_model_interrupted.zip`. The list words [3]'s and [4]'s as "signal"; whether a signal was sent
      there is UNVERIFIED (none was at [1]'s, above).
    - **The compile-cache sharing left UNVERIFIED above is now read, both ways VERIFIED by the launcher's
      SHARED-HIT lines.** Br shares C's entries: fresh `1bdf57369a43` ([3], 11-13 18:32:33) and restart
      `70105b399543` ([3]'s first restart, 11-14 00:38:43; the entry made 11-12 17:57:43). WB shares W's: fresh
      `652315d6d32f` ([4], 11-14 04:02:41; the entry made 11-12 06:12:07) and restart `fac918815f6b` ([4]'s first
      restart, 11-14 10:08:01). **W's first restart was COLD, as expected**: [2]'s, 1,182 s (T2 878.8 s, the
      prewarm 246.4 s), which made `fac918815f6b` (11-13 11:16:37). It is the one cold start among the 29 starts
      recorded from [1]'s relaunch on (12 fresh, 17 restarts); the 15 warm restarts with a logged duration read
      239 to 374 s. [11] and [12] hit the same four entries (fresh `1bdf57369a43` and `652315d6d32f`, restarts
      `70105b399543` and `fac918815f6b`).
    - **[10]'s, [11]'s and [12]'s starts are slower than the earlier runs'**: fresh 368, 372 and 395 s (T2
      182 to 186 s) against 271 to 309 s (137 to 155 s) for [1] to [9]; warm restarts 332 to 374 s (T2 142 to
      166 s) against 239 to 301 s (107 to 128 s). All were warm cache hits. The Training session's record names
      a cause for the pace, not for the starts: the registered Kakuna read of the entropy finals held the three
      agent cores at nice 19 from 11-16 22:18 to 11-18 07:28, and it puts [10] 6 to 7 % slower per step than
      [6], [11] 8.1 % slower than [7] over 18M to 23M, and [12] 5.3 % slower than [8] over 16M to 21M and 2.9 %
      over 37M to 42M (after that read ended). **UNVERIFIED:** that the read is the cause of either.
    - **Wall hours against §12's central figures** (9.48 narrow, 13.20 wide, GPU-h to 50M): the six narrow
      runs read 9.48 to 10.23 h (58.11 h together) and the six wide runs 12.98 to 13.86 h (79.74 h together):
      137.85 h of run wall for phase 1, against 136.08 h at the central figures. [2] carries the one cold
      restart; [10] to [12] are the slow three of the bullet above.
  - **The twelve K9(b) reads at the end of phase 1 (2026-11-18 13:34 to 13:35 PST, the look chain's
    pre-checks, from the kit commit): all twelve PASS.** For each run `check-run --step 50000000` and
    `check-run --step 50000000 --arm-end` exited 0 with no problem (`look50_pre_<run>_step.json` and
    `look50_pre_<run>_armend.json` in the evidence directory). The `--arm-end` read judges every row the run
    wrote (507 rows on a wide run, 508 on a narrow one, the last at ≈ 50.05M steps): no fire, no row near a
    ceiling, no overlap, the `behaviour` family present, torch 2.8.0+cu126.

    | # | run | checkpoint read | judged maximum (ceiling 1e-3) | 99th percentile (ceiling 1e-4) |
    |---|---|---|---|---|
    | [1] | `rb_b1c_s5101` | 50,000,412 | 9.39e-05 | 1.67e-05 |
    | [2] | `rb_b1w_s5103` | 50,000,086 | 8.94e-05 | 1.56e-05 |
    | [3] | `rb_b1br_s5105` | 50,000,082 | 1.02e-04 | 1.54e-05 |
    | [4] | `rb_b1wb_s5107` | 50,000,127 | 8.08e-05 | 1.48e-05 |
    | [5] | `rb_b1c_s5102` | 50,000,041 | 1.02e-04 | 1.62e-05 |
    | [6] | `rb_b1w_s5104` | 50,000,080 | 1.27e-04 | 1.69e-05 |
    | [7] | `rb_b1br_s5106` | 50,000,139 | 9.86e-05 | 1.69e-05 |
    | [8] | `rb_b1wb_s5108` | 50,000,005 | 8.28e-05 | 1.61e-05 |
    | [9] | `rb_b1c_s5110` | 50,000,220 | 7.46e-05 | 1.60e-05 |
    | [10] | `rb_b1w_s5111` | 50,000,117 | 1.55e-04 | 1.65e-05 |
    | [11] | `rb_b1br_s5112` | 50,000,126 | 1.05e-04 | 1.61e-05 |
    | [12] | `rb_b1wb_s5113` | 50,000,201 | 1.13e-04 | 1.82e-05 |

    Br's and WB's six are those runs' arm-end records: the 50M look stopped breadth, so 50M is where each of them
    ends (§8; the recorder's reading of "at each run's END", §10). C's and W's six are reads at the end of phase 1;
    their arm-end records are owed at 100M.
  - **Still OPEN in S8:** the quit-save probe's record (Amendment 5; the Training session has reported none);
    each run's GPU-hours as a card reading (only wall hours are recorded). C's and W's six arm-end K9(b) records
    at 100M and phase 2's per-launch records were written on 2026-11-21 (the survivor looks' record, items 6
    and 7).


**The 50M look's record (2026-11-18).** Written after the look was played and read, by the agent the orchestrator
named, on CPU, from the look's own files and the Training session's records. **It is a record. It moves no rule,
bar, view or class, and it is no amendment**; from this look on, §5, §6, §8 and §9 change only by the owner
(header). The four record files are in [`record/look_50M/`](record/look_50M/) (item 12); no place for a look's
record was registered, so that folder is the recorder's choice.

1. **How it was played.** The look chain's pre-checks passed at 13:35:16 PST (twelve COMPLETE lines; S8's twelve
   K9(b) reads; the kit and the look's pin checkout both clean). `looks/drive_look.sh 50M cuda` then ran under the
   Training session's GPU lease from 13:35:16 to 15:19:51 (6,275 s) and exited 0. One device and backend for
   every row (CUDA, the compiled graph); no cell was replayed on the CPU. The plan was 54 cells a panel on four
   panels: home72 at 1,000 pairs a cell (started 13:35:53), `heldout72_hpfix` (14:28:51), forum72 (14:44:51) and
   p72 (15:03:05) at 500 pairs a cell; 270,000 games; requests `b1_50m_<panel>`, families
   `b1_scratch_h2h_<panel>`. The caller exported a fresh `TORCHINDUCTOR_CACHE_DIR` ("plan A", S8's card-check
   bullet): the engine came up cold in 1,360.7 s on the first panel and in 64.3, 65.0 and 64.5 s on the next
   three.
2. **The twelve checkpoints** (each the first at or after 50,000,000; their sha256 are in `verdict.json`): C
   50,000,412 / 50,000,041 / 50,000,220; W 50,000,086 / 50,000,080 / 50,000,117; Br 50,000,082 / 50,000,139 /
   50,000,126; WB 50,000,127 / 50,000,005 / 50,000,201 (seeds in the launch block's order within each arm).
3. **Draws**, far under §10's quarter: home72 1,244 of 108,000 games (1.15 %; worst cell 2.9 %),
   `heldout72_hpfix` 424 of 54,000 (0.79 %; 2.4 %), forum72 722 of 54,000 (1.34 %; 4.2 %), p72 710 of 54,000
   (1.31 %; 5.3 %).
4. **The outcome, as `verdict.json` prints it: width CONTINUE (read on N), breadth STOP-HARM (read on HF).**
   `at_boundary` is empty for both. Every row is the factor's ON arms minus its OFF arms in pp, with the 90 %
   interval at 8 df; only the harm view decides at 50M, and the other rows are REPORTED.

   | view | width (W, WB against C, Br) | breadth (Br, WB against C, W) |
   |---|---|---|
   | N | **−0.37 [−3.32, +2.57]** (the harm view: CONTINUE) | −3.66 [−6.77, −0.55] |
   | HF | −0.21 [−3.22, +2.80] | **−5.18 [−8.35, −2.01]** (the harm view: STOP-HARM) |
   | home72 | +0.33 [−2.67, +3.34] | −7.97 [−11.10, −4.84] |
   | forum72 | −0.76 [−3.82, +2.29] | −2.40 [−5.62, +0.83] |
   | `heldout72_hpfix` | −1.48 [−4.43, +1.48] | +0.62 [−2.40, +3.64] |
   | p72 | −0.99 [−3.91, +1.93] | +3.72 [+0.63, +6.81] |
   | U | −1.08 [−3.99, +1.84] | +0.65 [−2.45, +3.75] |

   **Breadth's rows on `heldout72_hpfix`, p72, U and N are contaminated by its own training teams and are never
   quoted as generalisation (§16).**
5. **How close the stop was.** Breadth's upper end on HF is −2.0138 pp against the bar of −2.0: 0.0138 pp past
   it, outside the 0.005 pp band, so the code reads a STOP-HARM and names no boundary. The interval's half-width
   (3.17 pp, standard error 1.70) is set by the within-arm variances on HF: Br's and C's are at the floor (raw
   0.27 and 0.26 against 1.76² = 3.10), W's is 6.38 and WB's is 22.30. WB's per-run means on HF are 44.59, 38.16
   and 47.37: `rb_b1wb_s5108` is the low run there and on every other view (41.91 against 48.27 and 50.45 on N
   in the width contrast). The four within-arm variances are printed for every view in `verdict.json`.
6. **REPORTED beside it; nothing here decides.**
   - Breadth's net block (home72 cost −7.97 pp, forum72 gain −2.40 pp, net −10.37 pp; `passes` is null, since
     no net rule is read at 50M).
   - The interaction: class NOT-SHOWN (REPORTED); on N −4.61 pp [−10.85, +1.63], on forum72 −5.91 pp
     [−12.58, +0.77] (8 df).
   - The six simple effects (4 df), N then forum72: W against C +1.71 [−1.48, +4.90], +1.71 [−1.35, +4.77]; Br
     against C −1.35 [−4.41, +1.71], +0.23 [−2.84, +3.29]; WB against C −3.82 [−9.58, +1.95], −2.35
     [−7.78, +3.08]; WB against Br −2.43 [−8.43, +3.57], −4.24 [−11.08, +2.59]; WB against W −6.43
     [−13.32, +0.46], −5.63 [−13.06, +1.80]; Br against W −3.05 [−6.57, +0.48], −1.84 [−5.88, +2.20].
7. **The team-cluster bootstrap (§5.5; REPORTED, 10,000 draws, seed 20261110) reads `class_moves: true` for
   breadth.** With the team variance added (team standard error 0.19 pp, 1.2 % of the combined variance) the
   interval on HF is [−8.37, −1.99], and its upper end, −1.9948, would read CONTINUE. **By §5.5 this goes to the
   owner beside the outcome and acts on nothing: the registered class, STOP-HARM, stands.** The combined
   interval counts the game noise twice and is an upper bound (§5.5's limits). The share of team resamples with
   the net above zero is 0.0. For width `class_moves` is false: combined [−3.33, +2.58] on N, CONTINUE either
   way. The tool resampled 71 home72 teams (the panel's 72 entries are 71 distinct teams) and 72 on each other
   panel; no team id is shared between panels.
8. **The learning-rate record (Amendment 8 item 1; `python -m main.b1.lr_report --look 50M --displacement`,
   twelve runs, 9 df, 90 %; REPORTED, it enters no statistic).** The controller's rung at 50M (k in
   3e-4 × 1.2^k): −3 on the three C runs and on Br's 5105 and 5106, −2 on Br's 5112; −8 on W's 5103 and 5104, −7
   on W's 5111 and on the three WB runs.

   | ON / OFF ratio | width | breadth |
   |---|---|---|
   | geometric-mean rate, 25M to 50M | ×0.473 [0.451, 0.495] | ×1.119 [1.068, 1.172] |
   | rate at the look | ×0.440 [0.408, 0.475] | ×1.095 [1.015, 1.183] |
   | summed `train/approx_kl`, 25M to 50M | ×1.015 [0.995, 1.035] | ×1.011 [0.991, 1.031] |
   | summed `train/approx_kl`, 0 to 50M | ×1.045 [1.023, 1.068] | ×0.994 [0.973, 1.016] |
   | median `approx_kl` / LR², 25M to 50M | ×4.426 [4.079, 4.803] | ×0.795 [0.733, 0.863] |

   Displacement per weight between the 30M and the 50M checkpoints, width ON / OFF: the trunk's resized tensors
   ×0.443 [0.428, 0.458], the projection ×0.299 [0.270, 0.332], the policy tower ×0.309 [0.285, 0.336], the
   critic head ×0.322 [0.289, 0.359], the embeddings ×0.474 [0.452, 0.497], the trunk's same-shape tensors
   ×0.590 [0.556, 0.626], the pointer head ×0.411 (resized) and ×0.465 (same shape). Breadth ON / OFF: the
   trunk's resized tensors ×1.061 [1.025, 1.097], its same-shape tensors ×1.291 [1.216, 1.370], the embeddings
   ×1.152 [1.098, 1.209]; every other group's interval holds 1. These are the twelve-run figures §16's
   nine-run sentence points to; that sentence is not edited (Amendment 8 item 2).
9. **What §8 does with it, applied by the orchestrator at about 15:23 PST** (its ruling, in the evidence
   directory's `phase2_notes.txt`: "a CODED STOP-HARM. It stands; no amendment, no re-read").
   - **Breadth is recorded STOPPED-FOR-HARM at 50M.** Br (`rb_b1br_s5105`, `rb_b1br_s5106`, `rb_b1br_s5112`)
     and WB (`rb_b1wb_s5107`, `rb_b1wb_s5108`, `rb_b1wb_s5113`) get no phase 2. Their run directories are left
     as they are: not resumed, not thinned, not deleted (Amendment 7's retention).
   - **No class is read at 100M, for either factor.** No survivor class was registered before this look, so
     Amendment 6 item 2's hook is closed.
   - **The survivor is width: W against C.** Its six runs train to 100M, then the 75M and the 100M survivor
     looks are played (`--survivor width`, 9 cells a panel, CUDA, plan A), each expected to read `NO-CLASS`
     with the simple effect REPORTED at 4 df. No Kakuna read is registered for this case.
   - **The *owner* row "a STOP-HARM at 50M" applies** (§9; its default is Amendment 6 item 1's: the control's
     three runs are the candidates, no factor is adopted or carried forward, W is not retired and not continued
     past 100M). By the orchestrator's ruling the 72-hour window starts when the 100M survivor look's verdict
     exists. Slot S9, below.
10. **The survivor's phase 2 (the launch records S8 asks for).** The look chain held at 15:19:51 and launched
    nothing: its rule was phase 2 only on a CONTINUE of both factors. The Training session then built
    `b1_phase2_driver_v2.sh`, the phase-2 driver with one change (it keeps the launch block's six C and W lines
    and asserts exactly three of each); its `--check` exited 0 in 26 s. It was armed at 15:25:14. Order, the
    block's: `rb_b1c_s5101`, `rb_b1w_s5103`, `rb_b1c_s5102`, `rb_b1w_s5104`, `rb_b1c_s5110`, `rb_b1w_s5111`,
    one at a time.
    - **[1] `rb_b1c_s5101`, phase 2: START 2026-11-18 15:25:18 PST**, main at `b8adcb5a6`: `python -m
      main.launcher --restart-interval-hours 6 --pin-commit 15136b61634b667bb9da5ccc6647ff9265238829 --model
      models/rb_b1c_s5101/final_model.zip --steps 100000000 --device cuda --log-level periodic`, nothing else
      typed (§14's resume form). Its dry run read `RESTART`, torch 2.8.0+cu126 (Amendment 6 item 8's
      precondition). Item 8: STATUS read at 15:25:14, both anchors present, no REOPEN. Item 9: `core split 5+3`,
      the trainer on 0-4,8-12. The card read 33 MiB used with no compute app. The shared compile cache HIT
      `70105b399543` at 15:25:34 (the narrow arms' restart entry), `T2 up in 105.5s`, START to `LEARNER FREEZE`
      255 s (15:29:33), resumed at the checkpoint's own rate (1.74e-04); no FATAL and no traceback in the log.
      The phase-1 end checkpoint is 50,000,412. The driver's early check PASSED at 15:41:25 (`check-run
      --step 51000000`, checkpoint 51,000,096; the driver's line, its JSON not re-read here).
    - **The survivor looks' chain** was armed at 15:27:41: it waits for the phase-2 driver to exit, then plays
      the 75M and the 100M looks; anything but exit 0 and `NO-CLASS` holds and goes to the orchestrator.
    - **Cost, a GUESS from phase 1's wall hours:** three narrow runs at ≈ 9.6 h and three wide at ≈ 13.4 h,
      ≈ 69 h of training plus starts (the orchestrator's figure: ≈ 72 GPU-h), ending about 2026-11-21.
11. **What this look does not say (§16, unchanged).** A STOP-HARM at 50M says breadth was behind at 50M. It is
    not a LOSS at 100M and claims nothing about 100M: a factor that starts slowly and would have led at 100M is
    stopped and never read. It retires nothing and says nothing about other corpora or shares than `n1_proc_v1`
    at 0.5. Width's CONTINUE is no class: nothing was read for it but "not stopped". The NOT-SHOWN interaction
    is not additivity. Nothing will be claimed from the survivor's three-against-three comparison beyond its
    printed interval, and the default that follows is not a finding.
12. **The record files** ([`record/look_50M/`](record/look_50M/); byte copies, sha256 first 12):
    `verdict.json` (`9a2c55091d19`, the look's read) and `team_bootstrap.json` (`ce2d3def61aa`), both from the
    look's work directory `~/.cache/gen3ai/b1_aside/look50_20261118T133516/result/`; `look_record.txt`
    (`eea910f86329`, the chain's record: the engine and panel lines); `lr_report.json` (`e2cef06d516b`, item
    8). The games' rows are in the eval ledger under the requests of item 1. Evidence outside the repository:
    `~/.claude/jobs/x35/b1/` (`S8_pending.txt`, `phase2_notes.txt`, `look50_chain.out`, the `look50_pre_*`
    and `p2_rb_b1c_s5101.*` files).

**The survivor looks' record (2026-11-21).** Written after both looks were played and read, by the agent the
orchestrator named, on CPU, from the looks' own files and the Training session's records. **It is a record. It
moves no rule, bar, view or class, and it is no amendment.** The record files are in
[`record/look_75M/`](record/look_75M/) and [`record/look_100M/`](record/look_100M/) (item 8), the 50M record's
pattern.

1. **How they were played.** The survivor looks' chain (armed 2026-11-18 15:27:41; the 50M look's record, item
   10) saw the phase-2 driver exit and ran its pre-checks at 19:53:04 PST on 2026-11-21: six PHASE-2 COMPLETE
   lines, and on each of the six runs `check-run --step 75000000` and `check-run --step 100000000 --arm-end`,
   all exit 0. Before each look `main.sidecar_audit --strict` and `main.checkargs` exited 0 on the six runs.
   Each look is `looks/drive_look.sh <look> cuda --survivor width` from the look's pin checkout with a fresh
   `TORCHINDUCTOR_CACHE_DIR`: W's three runs against C's three, 9 cells a panel, home72 at 1,000 pairs a cell
   and `heldout72_hpfix`, forum72 and p72 at 500, 45,000 games a look, every row on CUDA, under requests
   `b1_75m_widthonly_<panel>` and `b1_100m_widthonly_<panel>`. **75M:** 19:53:04 to 20:32:17 PST, 2,353 s,
   exit 0; engine up 1353.2 s, 58.9 s, 59.4 s, 59.5 s over the four panels. **100M:** 20:32:17 to 21:09:42
   PST, 2,245 s, exit 0; engine up 1270.0 s, 58.4 s, 58.8 s, 58.7 s over the four panels. The chain classified each look CLEAN
   (outcome `NO-CLASS`, survivor width, 6 checkpoints) and wrote its end line at 21:09:42 PST: the 100M
   verdict exists since 2026-11-21 21:09:41 PST.
2. **The checkpoints played** (each run's first at or after the look's step; their sha256 are in each
   `verdict.json`). At 75M: C 75,000,191 / 75,000,231 / 75,000,181; W 75,000,178 / 75,000,179 / 75,000,229. At 100M: C 100,000,127 / 100,000,172 / 100,000,025; W 100,000,162 / 100,000,089 / 100,000,185 (the arm-end
   checkpoints of item 6).
3. **The outcome, both looks: `NO-CLASS`, `class_is: REPORTED`, effect `W_vs_C`, stopped breadth, to the
   owner.** W minus C in pp, 90 % interval at 4 df, within-arm variance floor 1.76 pp; every row is REPORTED
   and none decides anything (§8).

   | view | 75M | 100M |
   |---|---|---|
   | N | +0.80 [−2.27, +3.86] | **+0.39 [−3.55, +4.32]** |
   | HF | +1.02 [−2.04, +4.09] | +0.62 [−3.21, +4.44] |
   | home72 | +2.36 [−0.76, +5.48] | **+1.08 [−3.52, +5.69]** |
   | forum72 | −0.31 [−3.37, +2.75] | **+0.15 [−3.07, +3.37]** |
   | `heldout72_hpfix` | −1.00 [−4.21, +2.21] | −0.97 [−4.47, +2.53] |
   | p72 | −0.98 [−4.55, +2.59] | −0.12 [−3.53, +3.30] |
   | U | −0.76 [−3.83, +2.30] | **−0.31 [−3.64, +3.02]** |

4. **Draws**, far under §10's quarter. At 75M: home72 175 of 18,000 (0.97 %; worst cell 1.5 %); `heldout72_hpfix` 54 of 9,000 (0.60 %; worst cell 0.8 %); forum72 94 of 9,000 (1.04 %; worst cell 1.9 %); p72 106 of 9,000 (1.18 %; worst cell 1.9 %) (429 of 45,000). At 100M: home72 158 of 18,000 (0.88 %; worst cell 1.1 %); `heldout72_hpfix` 41 of 9,000 (0.46 %; worst cell 0.7 %); forum72 93 of 9,000 (1.03 %; worst cell 1.9 %); p72 89 of 9,000 (0.99 %; worst cell 1.9 %) (381 of 45,000).
5. **Not produced for these looks (each REPORTED, never a gate).** The team-cluster bootstrap: `main.b1.team_bootstrap`
   exits 2 on a survivor look ("REFUSED: TeamBootstrapError: a survivor look (two arms) has no factor statistic:
   not built"). Amendment 8's learning-rate report: `python -m main.b1.lr_report --look 100M` exits 3 on the
   twelve runs ("REFUSED: 6 of 12 runs cannot be read at 100M, and no run is dropped": the breadth runs ended
   at 50M) and exits 3 with `--runs` naming the six survivors ("6 runs over arms ['c', 'w'] cannot separate the
   factors with an interval: both levels of each factor and more than 3 runs are needed"); it has no 75M look.
   The recorder did not change either tool. Amendment 8's "beside each look" is therefore unmet at 75M and at
   100M, and the 50M report (the 50M look's record, item 8) is the only one.
6. **C's and W's six arm-end K9(b) reads at 100M, owed since the 50M look's record: all PASS**
   (`check-run --step 100000000 --arm-end`, exit 0, at the chain's pre-checks; ceilings 1e-3 on the judged
   maximum and 1e-4 on the 99th percentile; no fire, no overlap, torch 2.8.0+cu126):

   | run | arm-end checkpoint | K9(b) | judged maximum | 99th percentile | rows judged |
   |---|---|---|---|---|---|
   | `rb_b1c_s5101` | 100,000,127 | PASS | 1.06e-04 | 1.83e-05 | 1,015 |
   | `rb_b1c_s5102` | 100,000,172 | PASS | 1.07e-04 | 1.77e-05 | 1,015 |
   | `rb_b1c_s5110` | 100,000,025 | PASS | 9.05e-05 | 1.73e-05 | 1,015 |
   | `rb_b1w_s5103` | 100,000,162 | PASS | 8.94e-05 | 1.80e-05 | 1,013 |
   | `rb_b1w_s5104` | 100,000,089 | PASS | 1.30e-04 | 2.03e-05 | 1,013 |
   | `rb_b1w_s5111` | 100,000,185 | PASS | 1.55e-04 | 2.19e-05 | 1,013 |

   Each look also judged K9(b) on the six checkpoints it played, up to each checkpoint's step: PASS on all six
   at 75M and at 100M (each look's `look.json`).
7. **Phase 2's launches (the per-launch records S8 asks for; the first is in the 50M look's record, item 10).**
   One run at a time under the phase-2 driver, 2026-11-18 15:25:14 to 2026-11-21 19:51:48 PST (76.4 h of wall),
   each launch §14's resume form at the launch pin from the run's `final_model.zip` to `--steps 100000000`,
   the trainer on CPUs 0-4,8-12. Times are the status file's lines, PST:

   | # | run | START | early check PASS (checkpoint) | END, launcher rc | wall h | arm-end checkpoint | restarts |
   |---|---|---|---|---|---|---|---|
   | 1 | `rb_b1c_s5101` | 11-18 15:25:18 | 15:41:25 (51,000,096) | 11-19 02:21:01, 0 | 10.93 | 100,000,127 | 1 |
   | 2 | `rb_b1w_s5103` | 11-19 02:21:13 | 02:42:18 (51,000,007) | 11-19 17:05:40, 0 | 14.74 | 100,000,162 | 2 |
   | 3 | `rb_b1c_s5102` | 11-19 17:05:53 | 17:22:58 (51,000,158) | 11-20 03:59:27, 0 | 10.89 | 100,000,172 | 1 |
   | 4 | `rb_b1w_s5104` | 11-20 03:59:42 | 04:20:48 (51,000,353) | 11-20 18:55:43, 0 | 14.93 | 100,000,089 | 2 |
   | 5 | `rb_b1c_s5110` | 11-20 18:55:59 | 19:13:05 (51,000,048) | 11-21 05:32:54, 0 | 10.62 | 100,000,025 | 1 |
   | 6 | `rb_b1w_s5111` | 11-21 05:33:05 | 05:53:08 (51,000,211) | 11-21 19:51:42, 0 | 14.31 | 100,000,185 | 2 |

   Every restart was warm and the driver's arm-end check PASSED on each run (the Training session's notes; the
   restart count and the rates below are its log lines, not re-read from the runs here). Each C run started
   phase 2 at a learning rate of 1.74e-04 and restarted once at 1.45e-04; `rb_b1w_s5103` and `rb_b1w_s5104`
   started and first restarted at 6.98e-05 and restarted again at 5.81e-05; `rb_b1w_s5111` started at 8.37e-05
   and restarted twice at 6.98e-05. Wall hours are START to END (the first three are the Training session's
   figures, the last three the recorder's subtraction); no card reading of GPU-hours exists (still OPEN in S8).
8. **The record files** (byte copies, sha256 first 12): [`record/look_75M/`](record/look_75M/) holds
   `verdict.json` (`1c563658ca90`, from `~/.cache/gen3ai/b1_aside/survlook75m_20261121T195304/result/`) and
   `look_record.txt` (`e40d1ec10616`, the chain's record); [`record/look_100M/`](record/look_100M/) holds
   `verdict.json` (`09e7bb383b21`, from `~/.cache/gen3ai/b1_aside/survlook100m_20261121T203217/result/`) and
   `look_record.txt` (`4cf2efee569c`). Evidence outside the repository: those two work directories (`look.json`,
   `cells_plan.json`, `run.log`) and `~/.claude/jobs/x35/b1/` (`survlooks_chain.out`, `S8_pending.txt`, the
   `survlook_pre_*` files).
9. **What these looks do not say (§16, unchanged).** `NO-CLASS` is not a null and not "no effect". Nothing is
   claimed from three runs against three beyond the printed interval, and the default that follows is not a
   finding. The 50M, 75M and 100M rows read the same six runs. The factor is width plus the learning-rate
   controller's response to it, under the 128-wide recipe alone. Nothing here is about the plateau, and
   nothing about breadth.

- **S9: OPENED 2026-11-18 by the 50M look's STOP-HARM (the first *owner* row to apply).** Written so far:
  - **The outcome that goes to the owner:** breadth STOP-HARM at 50M on HF, −5.18 pp [−8.35, −2.01]; width
    CONTINUE on N, −0.37 pp [−3.32, +2.57]; no class for either factor at 100M; the survivor's simple effect
    will be REPORTED under `NO-CLASS`. **Beside it, §5.5's notification: `class_moves` is true for breadth**
    (with the team variance the upper end is −1.99, which would read CONTINUE); it acts on nothing.
  - **The owner notification, an operational record (not an amendment; it changes no rule or row).** The owner
    was sent a heads-up on 2026-11-18 at about 15:24 PST (a push notification and the orchestrator's session
    report) with the 50M outcome, the STOP-HARM row and its default; the team bootstrap's `class_moves: true`
    was reported to the owner at about 16:10 PST the same day. Per the ruling the 72 h veto clock starts when
    the 100M survivor look's verdict exists. **No owner ruling and no default that acted is on record here.**
    The orchestrator's ruling of about 15:23 PST (the look record's item 9) is the orchestrator applying §8, not
    an owner ruling.
  - **The 100M survivor look's verdict exists since 2026-11-21 21:09:41 PST** (the survivor looks' record, item 1): outcome
    `NO-CLASS`; W minus C at 100M is +0.39 [−3.55, +4.32] pp on N and −0.31 [−3.64, +3.02] on U (90 %, 4 df, REPORTED). By the ruling the
    72 hours are counted from it, to 2026-11-24 21:09 PST. Amendment 6 item 1 words the default as acting 72 hours "after
    that notification"; **the owner notification for this verdict is the orchestrator's and is not on record
    here yet**, so if it goes out later than the verdict the two wordings differ by that gap, and the later end
    is the safe one. No owner ruling and no default that acted is on record as of this record's writing.
  - **The owner notification for the 100M verdict, an operational record:** a push notification on 2026-11-21
    at 21:12:54 PST, text: "BOUNDARY-1 done: width vs control at 100M +0.39 pp [-3.55,+4.32], no class. Default:
    control runs continue to plateau. Your 72h veto window ends 11-24 21:13." The two wordings of the window's
    end therefore differ by about 3 min: 21:09:41 from the verdict (the ruling), 21:13 from the notification
    (Amendment 6 item 1). **The later end governs: the window ended 2026-11-24 21:13 PST.**
  - **The default that acted (Amendment 6 item 1), 2026-11-24 21:13 PST.** No owner ruling and no veto reached
    the orchestrator between the 50M heads-up (2026-11-18) and the window's end. The default therefore acted as
    worded: the control's three runs (`rb_b1c_s5101`, `rb_b1c_s5102`, `rb_b1c_s5110`; width 128, the pool) are the
    candidates; no factor is adopted or carried forward; the wide arm is not retired and not continued past 100M.
    This record is committed after the window's end, so it is the records commit that the continuation's GO names
    (item 9).
  - **The 100M plateau ticks (item 3), played inside the window, on CPU.** The orchestrator ruled them in on
    2026-11-20 (they write `models/_ledger` only, and change no run). They were played from 2026-11-21 21:19 to
    21:56 PST under rule 5b, with `python -m main.plateau` at its registered rule (the pentanomial GSPRT over
    mirrored pairs, p0 0.50 against p1 0.52, α = β = 0.05, LLR bounds ±2.944, 40 to 6,000 pairs; a 50M look-back,
    nodes every 10M). **`tick_device=cpu`.** Each run reads Tier 1 `CLIMBING` at 100M: 15 of 15 checks are `GAIN`,
    decided at 120 to 280 pairs. LLR at 60M / 70M / 80M / 90M / 100M:
    `s5101` +4.18 / +3.67 / +3.34 / +3.13 / +2.98; `s5102` +4.09 / +4.06 / +3.68 / +3.72 / +3.84; `s5110` +3.85 /
    +3.08 / +3.63 / +3.05 / +3.15. Each run's 50M check reads `MISSING_NODE` (no node 50M back, at step 0). No run
    stops at 100M, so all three take leg 1 (to 150M). The records are `~/.claude/jobs/x35/segB/ticks/`
    (`status_rb_b1c_<run>_100M.json`).
  - **Two operational rulings of the orchestrator (2026-11-20), carried in the continuation's GO; no rule
    moves.** (a) `finals_copy=waived-stop-harm`: item 3 starts once `main.reads plan` has copied the 100M finals
    (§6), but after a STOP-HARM the spec cannot plan, so nothing would copy them, and a resume rewrites
    `final_model.zip` in place. The window chain therefore byte-copies each run's 100M final, with its sha256, to
    `~/.claude/jobs/x35/segB/finals100/` before any leg, and launches no leg without that copy. (b)
    `missing_node_50m=structural`: every run's 50M check has no node at 0 and reads `MISSING_NODE` for ever, so
    item 3's "a `MISSING_NODE` check is a HOLD" is read as excluding the 50M check after a STOP-HARM. A
    `MISSING_NODE` at 60M or above still holds the window.
  - **Order on the card (the orchestrator's queue ruling):** Q5-N's window to its 50M look runs first. The
    continuation's GO is written after that window, not at the veto window's end.
  - **The plateau read's spec (Amendment 6 item 4, Amendment 9), 2026-11-30.** After the window chain's
    `SEGMENT B WINDOW COMPLETE` (15:53 PST), every run's marker reads `tag=NOT-PLATEAUED`, `stop_step=300000000`
    (Tier 1 `CLIMBING` at 300M, every check from 60M to 300M `GAIN`). `python -m main.b1.plateau_read build --cell
    C --pin 15136b61634b667bb9da5ccc6647ff9265238829 --out …` refused nothing: three candidates entered, none left
    out (pin history and the 300M arm-end K9(b) PASS on each), 2 degrees of freedom, P\* resolved to item 4's
    file and sha256; 4 models, 432 units, 8,640 games, ≈ 60 lane-h, ≈ 20 h on three lanes. Its output is
    `read_spec_plateau_pstar.json` in this folder, written by the commit that adds this bullet (sha256
    `c2b5fdab567197cb19c6c5f2d9cfe10ad0d606747991bbbd658274c36e51b430`). Every quote of the read carries
    NOT-PLATEAUED (item 3, at the bound).
  - **The continuation's legs (Amendment 6 item 3), 2026-11-25 to 11-30: twelve legs, each `launcher_rc=0`; all
    three runs stop at the 300M bound, NOT-PLATEAUED.** Read 2026-12-01 from the chain's records under
    `~/.claude/jobs/x35/segB/` (`legs.tsv`; each leg's `.launch.txt`, `.dryrun.txt`, `.arm_end_check.json` and
    `.dose.txt`; the `status_<run>_L<N>M.json` files; `ticks.tsv` and the tick logs; the three `.candidate`
    markers; the chain's logs `segb_window_chain.out` and `chain_20261128T2018.out`). Byte copies of `legs.tsv`,
    `ticks.tsv`, the three markers and the leg-9 fault note are in [`record/segment_b/`](record/segment_b/)
    (sha256 first 12: `54bc3d9f2f07`, `13565bb6e46a`, `532a54932edf` / `7ba7b3dc212f` / `8512391e308e` in run
    order, `8a3a926149f0`).
    - **Command.** Every leg typed the registered resume form and nothing else, from the main checkout: `python
      -m main.launcher --restart-interval-hours 6 --pin-commit 15136b61634b667bb9da5ccc6647ff9265238829 --model
      models/<run>/final_model.zip --steps <target> --device cuda --log-level periodic`, with `<target>`
      150,000,000, 200,000,000, 250,000,000 and 300,000,000. `--allow-torch-switch` was never typed. Trainer
      cores 0-4,8-12 (each leg's record).
    - **Dry run before every leg** (item 8's precondition), on all twelve: `role : RESTART of` the run's own
      folder, `run torch : 2.8.0+cu126`, an `interpreter :` line at torch 2.8.0+cu126; the chain's line reads
      "45 knobs restored" each time.
    - **Order:** round-robin in the launch block's order (`s5101`, `s5102`, `s5110`), four rounds. Each leg's
      record carries the run's plateau status read BEFORE its launch, and every one reads `CLIMBING` with every
      decided check `GAIN`.

      | leg | run | resumed from | to | start (PST) | end (PST) | wall | GPU-h | arm-end check |
      |---|---|---|---|---|---|---|---|---|
      | 1 | `rb_b1c_s5101` | 100,008,594 | 150M | 11-25 07:54:38 | 11-25 18:20:48 | 37,570 s | 10.44 | PASS through 150,062,354 |
      | 2 | `rb_b1c_s5102` | 100,007,468 | 150M | 11-25 18:21:02 | 11-26 04:37:31 | 36,989 s | 10.27 | PASS through 150,062,459 |
      | 3 | `rb_b1c_s5110` | 100,008,982 | 150M | 11-26 04:37:43 | 11-26 15:00:13 | 37,350 s | 10.38 | PASS through 150,063,205 |
      | 4 | `rb_b1c_s5101` | 150,062,354 | 200M | 11-26 15:00:25 | 11-27 01:11:10 | 36,645 s | 10.18 | PASS through 200,018,110 |
      | 5 | `rb_b1c_s5102` | 150,062,459 | 200M | 11-27 01:11:23 | 11-27 11:24:35 | 36,792 s | 10.22 | PASS through 200,017,121 |
      | 6 | `rb_b1c_s5110` | 150,063,205 | 200M | 11-27 11:24:51 | 11-27 21:34:06 | 36,555 s | 10.15 | PASS through 200,020,296 |
      | 7 | `rb_b1c_s5101` | 200,018,110 | 250M | 11-27 21:34:20 | 11-28 07:41:25 | 36,425 s | 10.12 | PASS through 250,071,457 |
      | 8 | `rb_b1c_s5102` | 200,017,121 | 250M | 11-28 07:41:40 | 11-28 17:53:44 | 36,724 s | 10.20 | PASS through 250,072,117 |
      | 9 (second attempt) | `rb_b1c_s5110` | 200,020,296 | 250M | 11-28 20:17:41 | 11-29 06:57:17 | 38,376 s | 10.66 | PASS through 250,076,502 |
      | 10 | `rb_b1c_s5101` | 250,071,457 | 300M | 11-29 06:57:38 | 11-29 17:38:29 | 38,451 s | 10.68 | PASS through 300,029,717 |
      | 11 | `rb_b1c_s5102` | 250,072,117 | 300M | 11-29 17:38:52 | 11-30 04:19:59 | 38,467 s | 10.69 | PASS through 300,028,635 |
      | 12 | `rb_b1c_s5110` | 250,076,502 | 300M | 11-30 04:20:21 | 11-30 14:59:33 | 38,352 s | 10.65 | PASS through 300,032,754 |

    - **Realised: 448,696 s = 124.64 GPU-h over the twelve legs** (the sum of `legs.tsv`'s walls, each the
      launcher's start to its exit, so the warm starts are inside it; the chain's end line prints the same
      figure). The priced figure was ≈ 123 GPU-h of training plus ≈ 2 of warm starts, and the stop at 1.25 times
      the price (≈ 154) was not reached. With leg 9's first attempt (next bullet) the card spent 125.04 GPU-h.
    - **The arm-end check after each leg** (the kit's `python -m main.b1.look check-run --arm-end`, the chain's
      twelve `.arm_end_check.json` files): each names its run, the launch pin and the leg's step, with `ok` true,
      `problems` empty, K9(b) `PASS` and torch 2.8.0+cu126. Amendment 6 item 4's UNVERIFIED ("that the kit's
      check reads a run past 100M") is therefore resolved through 300M. Each run's `metadata.json` still holds
      ONE pin entry, the launch pin from step 0 on torch 2.8.0+cu126, through its last step (read 2026-12-01);
      `rb_b1c_s5110`'s too, after the fault. The chain's lines read "thin: none" on every leg.
    - **Plateau status at every leg end: Tier 1 `CLIMBING`**, for each run at 150M, 200M, 250M and 300M (the
      `status_<run>_L<N>M.json` files; `flat_checks` empty, nothing pending). At 300M every decided check from
      60M to 300M reads `GAIN`: 25 of 25 a run, 75 of 75, each LLR between +2.96 and +4.18 against the bound of
      +2.944, decided at 120 to 1,160 pairs (26,200 pairs in all). Each run's 50M check reads `MISSING_NODE`,
      the structural case of the GO's ruling. No check read `FLAT` at any step, so no run stopped by the rule.
    - **The ticks: `tick_device=cpu`, twelve of them** (`ticks.tsv`: each `cpu`, `rc=0`; one after every leg,
      each deciding the five checks that leg made due, all `GAIN`), each inside a `mem_cap.sh` heavy slot (the
      tick logs' first lines). The first eleven ran on the CPU while the next leg trained; the twelfth
      (`rb_b1c_s5110` at 300M) ended 2026-11-30 15:53:43 PST.
    - **At the bound.** Each marker (`<run>.candidate`) reads `tag=NOT-PLATEAUED`, `stop_step=300000000`, and
      names the run's `final_model.zip` with its sha256 (`cdcc7f76…`, `9289ce5e…`, `586e4805…`; newest
      checkpoints 300,000,050 / 300,000,143 / 300,000,162). By item 3 each is still read (item 4), every quote
      of it carries the tag, and training it further needs a new amendment.
  - **Leg 9's first attempt died in the GPU fault of 2026-11-28; it is not a row of `legs.tsv`** (the
    orchestrator's ruling: no row for an `rc` other than 0). `rb_b1c_s5110`, 200M to 250M, resumed from its final
    at 200,020,296 at 17:54:01 PST; the card lost its GSP heartbeat at 18:16:34 (then Xid 175 and Xid 154, "GPU
    Reset Required"), and the child died at 18:18:13 on the env's legality guard ("p2 action 4 is not legal
    here"). **1,452 s, about 0.40 GPU-h.** The cause is the card (RTX 3080 Ti), not code; the box was rebooted at
    about 19:33. A clean checkpoint at 201,000,206 (written 18:09:50, before the fault) was moved aside so the
    chain read the run's level as 200M; `final_model_exception.zip` is marked untrusted; `tb/` and
    `value_sidecar/` carry the abandoned branch's rows from about 200.02M to 201M. The second attempt (row 9
    above) resumed from the same final at 200,020,296, and the run's pin history is still one entry. No signal
    was sent to the child, so this is not Amendment 5's class, and no amendment names a run killed by a card
    fault: the one ruling on record is the orchestrator's "no row". Source:
    `leg9_attempt1_gpu_fault_20261128.txt`, copied to `record/segment_b/`.
  - **The plateau read's record (Amendment 6 item 4, Amendment 9), 2026-11-30: `candidate_U SPANS-ZERO`. P\*
    stands. Every candidate is NOT-PLATEAUED, and every quote of this read carries that tag.**
    - **The record** is [`record/plateau_pstar/record.json`](record/plateau_pstar/record.json), a byte copy of
      `~/gen3ai_archive/boundary1_plateau_pstar/record.json` (sha256 `f5bf10bbca77…`), written 2026-11-30
      23:55:57 PST by `python -m main.reads record`; `python -m main.reads check-record` reads it `OK` at main
      `33b7fa9cc`. Read `boundary1_plateau_pstar_2026-11-16`, rule `b1_kakuna`, spec sha256 `c2b5fdab5671…` (the
      spec this folder holds, shipped in `33b7fa9cc`), class `CLASSIFIED`, completeness `COMPLETE`, no cell
      inconclusive, `void` null, no re-pin.
    - **Played** 2026-11-30 16:19:01 to 23:55:18 PST by one supervisor at concurrency 3 (7.60 h of wall; priced
      ≈ 20 h), from a clean detached checkout at the launch pin `15136b61634b667bb9da5ccc6647ff9265238829`: 432
      units, 8,640 games, every unit counted, none skipped or exhausted. Regime `5840e458780b1586`, engine
      `port=f0fe71f6c54757b2/95;env=c0b7c649acfb48d8/130`, policy mode `eval`; the re-derived guards checked all
      432 units with no hit. The files played: `b1c_s5101` at step 300,029,717 (`cdcc7f76…`), `b1c_s5102` at
      300,028,635 (`9289ce5e…`), `b1c_s5110` at 300,032,754 (`586e4805…`), each its marker's `final_sha256`, and
      `pstar` at 280,000,170 (`814823c5…`, item 4's file). **P\* played at the launch pin**, which closes
      Amendment 9 item 4's UNVERIFIED.
    - **The CONFIRMING contrast, `candidate_U`** (the three candidates' mean minus P\*, on U): **ψ = +2.79 pp,
      90 % interval [−1.78, +7.37], 2 df, class SPANS-ZERO.** The our-team clustering decides, being the wider
      (the dyadic interval is [−1.21, +6.80]); it is not at the 0.005 pp boundary. By panel: `heldout72_hpfix`
      +0.69, forum72 +3.15, p72 +4.54 pp. On U the candidates score 0.500, 0.486 and 0.507 and P\* 0.470. The
      candidates' pooled seed variance is 1.17 pp² (an SD of 1.08 pp, itself read off three runs).
    - **Each file's rate by panel** (wins of 720; a tie is a non-win):

      | model | `heldout72_hpfix` | forum72 | p72 |
      |---|---|---|---|
      | `b1c_s5101` | 342 (0.475) | 392 (0.544) | 346 (0.481) |
      | `b1c_s5102` | 327 (0.454) | 378 (0.525) | 345 (0.479) |
      | `b1c_s5110` | 363 (0.504) | 378 (0.525) | 355 (0.493) |
      | `pstar` | 339 (0.471) | 360 (0.500) | 316 (0.439) |

      Ties: 10 of 8,640. Games ended by the turn cap: 34 of 8,640, at most 7 of a cell's 720 (the guard is a
      quarter).
    - **REPORTED, never a class.** `candidate_F` (forum72 alone): +3.15 pp [−4.60, +10.90], 2 df. The two
      team × seed bootstraps of `candidate_U`: literal [+0.35, +5.20] and Rao-Wu [+0.23, +5.33] (10,000 draws,
      seed 20261109); of `candidate_F`: [−1.20, +7.51] and [−1.23, +7.71]. §6 registers the analytic interval
      because a seed bootstrap understates a large seed spread, and here P\* is one run, an arm with no seed
      to resample (the rule's own note). **The FILES-FIXED figure** (`python -m main.b1.plateau_read files-fixed`, its output in
      [`record/plateau_pstar/files_fixed.json`](record/plateau_pstar/files_fixed.json), sha256 `b1fd4dcfccc0…`):
      the contrast's team-clustered standard error with no seed term is 1.30 pp by our team and 1.21 pp dyadic
      for `candidate_U` (the simulation's figure was 1.29), and 2.48 / 2.10 pp for `candidate_F`. It closes
      Amendment 9 item 4's UNVERIFIED on a played record. Both bootstraps and the files-fixed figure speak to the
      narrower question "these three files against this P\* file, on other teams"; no registered rule classes
      that question (item 4), and they class nothing.
    - **What the class does (item 4).** The read adopts nothing. **SPANS-ZERO: P\* stands, and the result is
      never quoted as "equal to P\*" or "no gain".** The read was registered WEAK: at a seed SD of 0 to 1.5 pp it
      reads a true +4 pp POSITIVE about one time in five and a true +6 pp between half and three-quarters of the
      time (0.76, 0.61, 0.48; 0.33 at 2.5 pp). +2.79 pp is the point estimate of a read that could not have
      resolved a gain of that size; it is not a finding of a gain, and the interval does not exclude a loss.
    - **The baselines registry is unchanged.** `designs/baselines.json` is not edited: `pstar_plateau` still
      resolves to `models/rb_x26_s2601/checkpoints/checkpoint_280000170_steps.zip`, sha256 `814823c514fb…`. No
      `python -m main.baselines set` was run, and none is licensed by SPANS-ZERO.
    - **What travels with every quote.** The candidates are NOT-PLATEAUED: each stopped at the 300M bound still
      reading Tier 1 `CLIMBING`, so this is not a read of the lineage's plateau, which is not known to exist.
      P\* is ONE run at 280M of another lineage and recipe (X26, `ent_coef` 0.05), so the contrast compares
      files, never recipes at a matched dose. Kakuna on U is one opponent on three panels.
  - **Still OPEN in S9.** (a) **Tier 2** (item 3: the cycle monitor and the panel, "REPORTED beside each
    candidate"): no record exists. Each run's 300M status file reads the monitor `NOT_STARTED` and the panel
    `NOT_DECLARED` at every check; `python -m main.cycle_monitor tick` was not run. It stops nothing and enters
    no class. (b) Not verified from the records: each leg's shell priority (item 3's "nice ≤ 10"), and the
    ticks' nice and CPU affinity (the logs show the heavy slot only). Every other record the S9 row names is
    written above.
