# PLAIN-1 — is our hand-built specialisation a head start or a ceiling: a plain entity transformer at our cost, from scratch, against BOUNDARY-1's three production runs: PRE-REGISTRATION (2026-12-24)

**Tier: FULL. Status: REGISTERED by this file's landing commit, BLIND: before any training step, any game and the GPU
profile.** No `rb_plain1_*` run exists and no plain network with our history tokens has ever been trained. **This file
launches nothing: the GO is the orchestrator's.** After the first training step it changes only by a dated amendment
written before the step or the game it governs. FULL because its result picks which network the next long runs grow
(`../../README.md` § Registration tiers).

**Proposed by** [`reviews/scale_and_architecture_2026-12-24.md`](../../reviews/scale_and_architecture_2026-12-24.md) §3.4.
**The template** is the fresh-cell frame ([`FRAME.md`](../fresh_cell_frame_2026-11-17/FRAME.md)) and its kit
`python -m main.b1.fresh`; §5 says where this file leaves the frame, and why.

**Words.** *Step*: one decision the network learns from. *C*: BOUNDARY-1's three production runs (`rb_b1c_s5101`,
`s5102`, `s5110`), the control. *W*: its three runs of the same design at 256 wide (`rb_b1w_s5103`, `s5104`, `s5111`).
*U*: the three panels of teams we never trained on (`forum72`, `heldout72_hpfix`, `p72`). *home72*: 72 of our training
teams. *Kakuna*: Metamon's strongest public model, the goal meter's opponent. *pp*: percentage points of win rate.
*GPU-h*: hours of our RTX 3080 Ti. *rho*: the plain arm's GPU time per step over C's. Intervals are two-sided 90 %.

## 0. One screen (as registered; **Amendment 1 of 2026-12-25 replaces** the rows "first", "looks", "outcomes", "it can see" and "price": equal GPU time decides, ≈ 44 GPU-h, cap 52)

| | |
|---|---|
| question | At the same GPU hours and the same games, does a plain entity transformer that spends our specialisation's cost on width beat our network, trail it, or close on it? |
| the arm | three fresh runs `rb_plain1_s5301`–`s5303` (spare 5309): 51 tokens (12 Pokémon, 3 board, 4 own moves, 32 history events), 256 wide × 3 rounds, **3,870,564 parameters**; no damage operator, no edges, no beliefs or usage priors, no threat seats |
| the control | C, banked, **not retrained**: the same pin `15136b61`, recipe, controller, precision, team pool and step targets |
| first | the GPU profile (§4): does the arm cost what production costs? 60 minutes; it licenses the launch, or holds it |
| looks | 50M and 100M steps. Level: the arm's three files against C's three **at equal steps and at equal GPU time**, both must agree. Trend: the gap at five fixed steps over the last two octaves. Decided on U |
| outcomes | `AHEAD`, `BEHIND-CLOSING`, `BEHIND-NOT-CLOSING`, `BEHIND-TREND-OPEN`, `NOT-SEPARATED` (§8 has the exact words) |
| stop | at 50M only on `BEHIND-NOT-CLOSING`; at 100M always. No third leg is registered |
| it can see | a level of 3.1 pp at best (3 runs against 3), a trend of 1.3 pp per doubling at best |
| price | ≈ 65 to 70 GPU-h to 100M, ≈ 35 if it stops at 50M; **hard cap 80 GPU-h**, profile and looks in |

## 1. What it can and cannot say

- **It can say** whether, from scratch and by 2.4M games a run, the capacity bought with our specialisation's cost has
  overtaken the specialisation, and whether the gap is on course to be gone by 300M steps (C's banked bound).
- **It reads the regime that flatters us.** A head start is largest early. The toy trailed by 25.5 pp at 5M and by 14.1 at
  15M. So "behind at 100M" is the expected result and **is not by itself evidence that there is no ceiling**: that is why the
  TREND carries a class of its own, and why `BEHIND` alone names nothing.
- **It is a bundle.** The arm differs from C in physics, priors, seats, auxiliary losses, some information (§3.2) and width.
  No outcome says which part mattered (a `BEHIND` is attributed as Amendment 0 item 2 says). The REPORTED cross against W (§5.3) removes width from that list.
- **A null (`NOT-SEPARATED`) cannot say** that the two networks are equal; that specialisation is worthless; that the
  simpler network may replace ours (nothing here can adopt it: "no worse by 2 pp" needs about ten runs a side, FRAME §8);
  anything about a larger plain network; anything past 100M steps; anything about Kakuna. More steps would not sharpen
  it: the noise is between runs, not between games. Only more runs of BOTH arms would.
- **No outcome is a claim against Kakuna or Foul Play**, and none moves a baseline, the recipe or the production config.

## 2. What was read before this file landed

BOUNDARY-1's looks, Q5-N's and Q6-N's 50M looks, and the toy's crosses (all public; C's strength is known, the arm's is
not); the seed spreads they imply (§9); C's and W's step-time and games counters; H2's result. Not opened: any log or record
of COOL, H1's logs, the Foul Play read. H1's verdict is on `STATUS.md` and changes nothing here.

## 3. The arm and the control

### 3.1 What is switched off, what is kept

| | plain arm | production (C) |
|---|---|---|
| computed physics: damage, knock-out odds, speed order, hazard cost, end-of-turn residuals, move resolution, effective stats | **off** | on |
| relations as attention bias (17 edge families) | **off** | on |
| hidden information: the four belief heads, hypothesis tokens, the Smogon usage priors | **off** | on |
| opponent-threat seats (12) and the hypothesis tail seat | **off** | on |
| the critic's extra pool over the entities and the operator's rows | **off** (a plain attention pool stays) | on |
| auxiliary losses (beliefs, opponent's next action) | **off** (they supervise parts that are gone) | on, 0.05 each |
| tokens | 51 | 64 |
| 32 history tokens, public events, no reference edges | **kept** | on, with reference edges |
| per-Pokémon, side, field and move tokens; the observation's facts block; entity attention; the pointer readout; the policy tower; the win-probability critic | **kept** | the same |
| trunk | 256 wide, feed-forward 512, 3 rounds, 4 heads | 128, 256, 3, 4 |
| parameters | 3,870,564 | 2,609,183 |

Verified by BUILDING both at the pin (2026-12-24, CPU): no module of a specialised part exists in the arm.

### 3.2 What "plain" does not mean, stated so that no outcome hides it

- **The observation is the same 2,845 numbers, and a few of them are hand-made:** base stats and type ids, move power and
  accuracy, Protect odds, sleep-wake odds, the ability prior, an opponent's Hidden Power row after one was seen, screen and
  volatile counters. Birch's network receives less. Both arms read them.
- **The arm loses information, not only computation.** (a) The Smogon usage tables: outside knowledge, nowhere in the
  observation. (b) The whole-battle tallies for each pair of Pokémon (switch-ins, attacks, status clicks, shared turns),
  which production reads only through edge family `h`: the 32 event tokens cannot rebuild them in a long game. (c) The
  pointer from an event to its Pokémon (family `r`), which the arm must learn from matching species. **So a `BEHIND` cannot be
  laid wholly on "a transformer did not learn the physics"**; the review's §3.4 says the arms differ only in physics, priors and
  seats, and that is not quite so. §11 C1 offers the arm that keeps (b) and (c).

### 3.3 The resolved-config diff

[`lever_check_plain1.json`](lever_check_plain1.json): both argvs resolved by THE PIN's own parser, at both step targets and
for all three seeds. The keys that differ are exactly the 36 declared in [`fresh_arm_plain1.json`](fresh_arm_plain1.json)
beside `seed` and `run_name`: `d_model` 128 → 256, `trunk_ffn_dim` 256 → 512, the consent flag, 26 architecture switches to
off, and the seven auxiliary coefficients 0.05 → 0. **No recipe key moves:** epochs, learning rate and its bounds, entropy
coefficient, clip, batch, rollout, precision, opponents, teams, evaluation cadence. `main.checkargs`: 0 unrecognised, the
command launches ([`checkargs_plain1.txt`](checkargs_plain1.txt)).

### 3.4 Must the arms share a pin, epochs, learning-rate control and precision? Yes, all four, and they do

| | shared | why, and what is left |
|---|---|---|
| pin | `15136b61`, both | another commit trains other code; FRAME §7 would then require a new control. Its known faults are shared too (§6.3) |
| epochs | 10 | fewer passes would change cost and learning at once |
| learning-rate control | the same live controller, target, start and bounds | it holds the policy's movement per update, not the rate. **Expect the arm's rate to settle lower:** W, also 256 wide, trained at 0.47 of C's rate over 25M to 50M at an equal summed movement. Matching the RATE instead would unmatch the movement. REPORTED at each look (`python -m main.b1.lr_report --look <L> --fresh-arm fresh_arm_plain1.json`) |
| trunk precision | bf16, both | the swap line's fp32 belongs to another lineage |

**What differs between the arm and the BANKED control, disclosed:** C trained in November, the arm in late December; the
NVIDIA driver is 595.112.07 today and what C trained under was not recorded (UNVERIFIED); main's launcher has moved (it starts
the child; the pin's code trains); other jobs beside the runs differ, which moves speed and not learning. The core split is the
same (5 + 3), and so is torch (2.8.0+cu126).

**The control can serve.** Checked today: all three C runs hold a checkpoint every 1M to 300M; they pass the kit's guards at
25M, 50M, 100M, 115M and 130M; the 50M and 100M look files are the bytes BOUNDARY-1 read. **Three fresh control runs would
cost ≈ 58 GPU-h** (C's measured pace, 677 seconds per 1M steps, plus its starts) and would remove only the calendar and driver differences: not bought.
What a banked control cannot remove: three lucky seeds in C would pull this verdict, Q5-N's and Q6-N's down together.

## 4. The GPU profile, first (its reading is replaced by Amendment 1) ([`gpu_profile.py`](gpu_profile.py), [`eager_parts.py`](eager_parts.py))

The arm was sized on an ESTIMATE (about 1,230 steps a second against 1,364). The profile measures it at the pin with the
frozen benchmark suite's own phases. Tier A decides; tier B informs GROW-1 and fills what is left of the budget.

| # | tier | cell | minutes |
|---|---|---|---:|
| 1, 2 | A | the update, production and the plain arm (cold compile, the parity gate, one and three passes, peak memory) | 6 + 6 |
| 3, 4 | A | collection at 256 battles against 20 snapshots, the plain arm and production | 18 + 18 |
| 5 | B | the update, production at 256 wide (GROW-1's student: its memory) | 6 |
| 6 | B | the update, plain without history, 384 wide × 4 (the Loxias shape) | 6 |
| 7, 8 | B | the update, production without its history tokens, and without its edges | 6 + 6 |
| 9 | B | one eager micro-step by component, device time | 4 |

**Budget 60 minutes** (1 to 6 fit; 7 to 9 are recorded OWED), or 80 for all nine by `--budget-min 80`. A cell that does not
fit is never started. Output: `profile.json` (each cell whole), `verdict.json`, `nvsmi_100ms.csv` (the card's load ten times a
second). Cell 7 as the review wrote it does not build: with no event tokens, family `r` has no rows; it is dropped there.

**The registered reading.** Cost of a cycle = the ten-pass update + one collected rollout; rho = the arm's over production's.

| rho and the gates | what happens |
|---|---|
| 0.80 < rho < 1.25, both parity gates PASS, the arm's peak memory under 10,240 MiB | **LAUNCH** as registered. The arm need not match exactly: the equal-GPU-time comparison uses the control file at rho × the look's step |
| rho ≥ 1.25: dearer than ours | **HOLD.** A dated amendment, before any step, chooses the size. Candidates that build at the pin today: 224 × 3 (3,175,556 parameters), 192 × 3 (2,562,468). The registration's text, rule and control stay; the arm file, argvs and parameter count change |
| rho ≤ 0.80: cheaper than ours | **HOLD**, the same: the arm would not be the plain network our cost buys. Candidates: 256 × 4 (4,397,668), 320 × 3 (5,506,340) |
| a gate refuses, or memory does not fit | **HOLD**: a build question. A fix after the pin sends the arm to FRAME §7 and its own control |

A measured bound already exists: W, which is this trunk plus everything the arm lacks, ran at rho 1.40 (950 against 677
seconds per 1M steps). The arm should cost less than that. The run's own first 2M steps are read again (`PACE`, reported).

## 5. The meter and the rule (5.1 and 5.2 are replaced by Amendment 1) ([`plain1_rule.py`](plain1_rule.py); [`selfcheck.log`](selfcheck.log); [`plain1_look.py`](plain1_look.py))

### 5.1 What is played

BOUNDARY-1's head-to-head cells through the frame's kit: greedy both sides, mirrored pairs, 500 a cell on each U panel (1,000 on
home72), `--seed 0`, the pin's engine, one device, each run's first checkpoint at or after the named step.

| cross (3 × 3) | control file | panels | role |
|---|---|---|---|
| equal steps, at the look | the bytes BOUNDARY-1's look read | U and home72 | **decides** |
| equal GPU time, at the look | the first 1M multiple at or after rho × the look's step (rho: the kit's registered step-time meter over 10M to 50M; C is banked to 300M) | U | **decides** |
| equal games | played only if the two arms' games per decision differ by more than 5 %; within it, equal steps ARE equal games | U | **decides** if played |
| the curve: 12, 18, 25, 35M (50M look); 25, 35, 50, 70M (100M look) | the same step | U | **decides** the trend |
| against W at the look's step | W's file | U | REPORTED |

About 207,000 games at 50M and 126,000 more at 100M. Every deal is new: a cell's seed hashes both files, and the arm's do not
exist yet.

### 5.2 The two numbers and the outcome

- **The level D** is the mean of the nine cells minus 50, with BOUNDARY-1's interval unchanged (`main.b1.cross.simple_effect`:
  each side's run-to-run variance floored at 1.76² pp², 4 df).
- **The slope b** is pp of the equal-steps gap per doubling of steps, a straight line over the five points, run by run; its
  floor is a checkpoint's own wobble, 1.22 pp, measured on C and W. **The projection P300** is that line at 300M steps.
- **`AHEAD`**: every D has its lower end above 0. **`BEHIND`**: every D has its upper end below 0; then
  **`-NOT-CLOSING`** if every P300 has its upper end below 0, else **`-CLOSING`** if b's lower end is above 0, else
  **`-TREND-OPEN`**. Anything else is **`NOT-SEPARATED`**. A bound within 0.005 pp of 0 fails its comparison.
- **At 50M** the same rule may only stop: `BEHIND-NOT-CLOSING` ends the experiment. Anything else continues and is no class.
- A straight line in log2(steps) flatters the plain arm: the one gap we have measured closed ever more slowly. That makes
  `NOT-CLOSING` the hard claim and `CLOSING` the easy one, on purpose.
- `INCONCLUSIVE` by the kit's own rules (a cell missing, short, more than a quarter drawn, or played otherwise).

### 5.3 Where this leaves the frame and the review, and why

1. **U decides, not N.** N is half home72, our training teams, where production's belief stack recalls the pool (on an older network, zeroing its learned
   part cost 5.2 pp there and 0.4 on ladder teams). The goal is unfamiliar teams. N and home72 are REPORTED.
2. **The frame's 50M rule (go on only if ahead) is replaced.** It would kill a slow starter, which is what a ceiling
   looks like early.
3. **"The gap no smaller than at 50M" (the review) is replaced by the slope over five checkpoints.** One checkpoint wobbles by
   about 1.2 pp, so a two-point change has a half-width of 3 pp. Playing four more banked steps costs ≈ 0.7 GPU-h and cuts it to 1.3.
4. **No 200M leg on a null** (the review had one). It would cost ≈ 65 GPU-h and leave the seed noise where it is.
5. **W is added.** At equal width, depth and controller, W minus the arm is our specialisation alone, on banked files. It is not a
   cost-matched comparison (W costs 1.40 × C), so it decides nothing.

### 5.4 The meter's limits (H2 XCAL's PREREG §7, first row, asks for this)

H2 read `NOT-CONTRADICTED` with a positive slope. **That is the absence of a gross failure, not a calibration:** it passes a
meter 2 pp off on BOUNDARY-1's breadth factor about two times in three. And it licenses the fixed-reference cross as the
gate of a FORK lever in a from-scratch family. PLAIN-1 is neither: fresh runs of another architecture, read head to head. So
**its verdict is in-house and stays in-house.** A plain network could beat ours head to head and not gain against Kakuna: on this
very line the in-house checks read a gain at every step from 60M to 300M while Kakuna stood still (X75). Any step from
`AHEAD` to strength needs its own Kakuna registration.

## 6. The launches

### 6.1 Commands

[`argv_plain1_s5301.txt`](argv_plain1_s5301.txt), `s5302`, `s5303` (C's argv token for token, the lever inserted, a new seed and
name); phase 2 is BOUNDARY-1's resume form, `--model models/<run>/final_model.zip --steps 100000000`. The driver runs them:

```bash
# one lease (its token file in GEN3AI_GPU_LEASE_TOKEN_FILE), nice 0, detached. 1: the profile, from the pin's checkout (≈ 60 min)
cd /home/goodlad/dev/gen3ai-worktrees/b1_look_pin
REG=/home/goodlad/dev/gen3ai/designs/research_state/measurements/plain1_2026-12-24; OUT=/home/goodlad/gen3ai_archive/plain1
CPUS=$(PYTHONPATH=/home/goodlad/dev/gen3ai/src $GEN3AI_PYTHON -m utils.core_split trainer-cpus)
PYTHONPATH=$PWD/src taskset -c $CPUS /home/goodlad/dev/gen3ai/scripts/ops/gpu_lock.sh $GEN3AI_PYTHON $REG/gpu_profile.py run --out $OUT/profile
PYTHONPATH=$PWD/src $GEN3AI_PYTHON $REG/gpu_profile.py verdict --out $OUT/profile --license $OUT       # exit 0 = LAUNCH
# 2: the whole experiment, looks included; the same command continues after a stop
setsid nohup $REG/launch_driver.sh run <lease token file> <lease owner> > /dev/null 2>&1 &
```

### 6.2 What every launch must show (the driver, [`launch_driver.sh`](launch_driver.sh), COOL's with three fresh runs)

- **Before:** the committed registration unmodified; no GPU-fault marker; `PROFILE_OK`; the lease; a dry run that exits 0 and
  prints FRESH, the pin, torch, 27 of 42 architecture keys and 8 of 32 recipe knobs differing, all typed.
- **At every child start:** the child's argv as the kernel holds it carries the registered tokens in order (a first start), or
  resumes a file of its own run that is not a crash save. Otherwise the launcher's process group is stopped: VOID start.
- **At the first save (1M):** the kit's `check-run`, and [`arm_guard.py`](arm_guard.py) `weights` on the saved tensors: no
  specialised tensor, the event tokens there, 256 wide, exactly 3,870,564 trained parameters, all finite. A FAIL stops the run.
- **At each end:** the same two, and the final's sha256. A FAIL is a HOLD. Nothing is thinned: a run writes about 7 GB a phase.
- `gdm.service` stays stopped (a display on the card refuses the trainer).

### 6.3 Failures

BOUNDARY-1's PREREG §10 and its Amendments 3 and 5 hold, by reference, with `rb_plain1_*` for its run names:

- **A GPU fault, a lost process, a FATAL without a signal, an unsaved stop:** the driver HOLDs. On the orchestrator's ruling the
  run continues from its newest PERIODIC checkpoint written before the event: `launch_driver.sh resume <seed> <step> …` (the
  weights guard first, the file's sha256 recorded), then `run` again. Never from `final_model_exception.zip`, which holds half an
  update. A second compile- or opponent-parity FATAL of one run holds the experiment.
- **Known at this pin and shared with C:** a restart recompiles once (≈ 0.3 h); a signal inside an update kills the child unsaved; a
  parity gate can refuse a healthy trained run at a restart (it ended X75's 5102 at 350M).
- **A run lost to its lever** (divergence, memory, a K9(b) VOID) is not replaced: that look is `INCONCLUSIVE`. **Files lost or a
  wrong argv:** replaced once, from step 0, by seed 5309, by amendment.

## 7. The order of reads, and blinding

Training telemetry shows in-loop win rates. Until a look is decided no one opens the runs' evaluation rows, `latest_eval`, ladder
files or log text; the driver prints exit codes, steps and guard verdicts only. A look is planned, played whole and decided once
(`decide` refuses a second time; `recheck` re-derives it). No panel, step, cross or seed is added after a look is decided. The profile
holds no strength, so choosing a size from it is blind.

## 8. Outcomes: the exact words, and what each does (the table is replaced by Amendment 1 item 5)

**x**, **[a, b]** stand for the numbers on U; "level" is quoted at equal steps and at equal GPU time. **Each `BEHIND`
sentence ends with Amendment 0 item 2's attribution.**

| outcome | the sentence, and nothing stronger | what follows |
|---|---|---|
| `AHEAD` | "At 100M steps, at equal games and at equal GPU hours, the plain network beats ours in-house on unfamiliar teams by x pp [a, b]. At this budget our specialisation, as a bundle, costs more than it gives." | The plain network is a CANDIDATE. A Kakuna read of the three 100M files against C's is registered next, and a continuation to 300M only after it. GROW-1's student is the plain network. No adoption |
| `BEHIND-CLOSING` | "Behind by x pp [a, b], closing at y pp per doubling [c, d]. The head start is real at this dose and shrinking; whether it runs out was not read." | Stop. A continuation to 200M (≈ 65 GPU-h) is the orchestrator's choice, by its own amendment. GROW-1's student stays our wider network |
| `BEHIND-NOT-CLOSING` | "Behind by x pp [a, b], and even the line that flatters it leaves it behind at 300M steps, by at least z pp. At equal cost, from scratch, by this dose, the specialised network keeps its lead. Not shown: which part earns it, or that no larger plain network would pass it." | Stop, at 50M or at 100M. GROW-1's student is our wider network. A plain mega run is not proposed on this evidence |
| `BEHIND-TREND-OPEN` | "Behind by x pp [a, b]. Whether the gap is closing was not resolved: y pp per doubling [c, d]." | Stop. The default is our design; the ceiling question stays open |
| `NOT-SEPARATED` | "Neither network is shown ahead: x pp [a, b] at equal steps, … at equal GPU hours. The read rules out a lead beyond b or a deficit beyond a, and nothing between. It does not say they are equal." | Stop. Our design stays the default and GROW-1's student (the review would switch to the plain one on "level"; a null cannot carry that). More seeds of both arms would be a new registration |
| `INCONCLUSIVE` | "No read." | The orchestrator's; no replay without an amendment |

If D at equal steps and D at equal GPU time land on opposite sides, the outcome is `NOT-SEPARATED` by the rule, and the sentence
gives both numbers.

## 9. Power (the table is replaced by Amendment 1 item 6; [`banked_spread.log`](banked_spread.log))

**The spread is measured on banked runs of this family, at these steps:** on U the three runs of C lie 0.24 to 0.89 pp apart (SD) at
50M and 100M, W's 1.2 to 2.1, Q5-N's 1.4, Q6-N's 0.3. The 1.76 floor holds the interval honest at three runs; the plain arm's own
spread is unknown.

Chance of each outcome, for a true gap at 100M and a true slope (total seed spread 1.76):

| gap at 100M | slope a doubling | stopped at 50M | AHEAD | CLOSING | NOT-CLOSING at 100M | TREND-OPEN | NOT-SEPARATED |
|---:|---:|---:|---:|---:|---:|---:|---:|
| +6 | 0 | 0 | **0.95** | 0 | 0 | 0 | 0.05 |
| +4 | 0 | 0 | **0.65** | 0 | 0 | 0 | 0.35 |
| +2 | 0 | 0 | 0.15 | 0 | 0 | 0 | **0.85** |
| 0 | 0 | 0.00 | 0.01 | 0 | 0.00 | 0.00 | **0.98** |
| −4 | +2 | 0.01 | 0 | **0.49** | 0.02 | 0.13 | 0.34 |
| −4 | 0 | 0.20 | 0 | 0 | 0.25 | 0.24 | 0.31 |
| −6 | +2 | 0.10 | 0 | **0.63** | 0.14 | 0.09 | 0.04 |
| −8 | 0 | **0.81** | 0 | 0 | 0.17 | 0.02 | 0.00 |
| −8 | +2 | 0.33 | 0 | 0.31 | 0.33 | 0.03 | 0.00 |
| −12 | +2 | **0.89** | 0 | 0.00 | 0.11 | 0 | 0 |

With a spread of 2.5 the half-width grows from 3.2 to 4.3 pp and +4 reads `AHEAD` 0.42 of the time. **In words:** a lead or deficit
of 6 pp is named nine times in ten; 4 pp about two in three; 2 pp mostly not. A gap of 6 to 8 pp that
closes by 4 pp a doubling reads `BEHIND-CLOSING` nine times in ten.

**The prior** (the review's, a GUESS): behind by 2 to 8 pp at 100M and closing; one chance in ten of `AHEAD`, one in three of
`NOT-SEPARATED`.

## 10. Cost and hard stops (replaced by Amendment 1 item 7)

| item | GPU-h, estimate at rho 1.1 | hard stop |
|---|---:|---|
| the profile | 1.0 (1.3 for all nine cells) | the script's own budget |
| three runs to 50M | ≈ 31.5 (C: 9.55 a run) | **40 h of launcher wall:** no phase-1 leg starts unless it fits, at the longest leg so far |
| the 50M look | ≈ 1.5 | |
| three runs 50M → 100M, only on CONTINUE | ≈ 33 | **76 h of launcher wall in all:** the same rule |
| the 100M look | ≈ 1.1 | |
| **total** | **≈ 68; ≈ 34 if it stops at 50M** | **80 GPU-h: past it the experiment holds** |

At rho 1.25 the total is ≈ 77. Calendar: about three days of the card. Disk: the first launch asks 39 GiB (146 free today); the
three runs write about 40 GB in all.

## 11. Choices that change the question: the orchestrator's, before the GO (RULED 2026-12-24, Amendment 0: all as registered)

- **C1. Should the plain arm keep `h` and `r`** (`--edge-bias-families h,r`: the pair tallies and the event pointers)? It builds at the pin
  (3,870,644 parameters). It would close the information gap of §3.2 (b) and (c), at the price of two hand-built relations no
  outside agent has and of an attention bias whose cost is unmeasured. **Registered: without them**, as the brief says.
- **C2. The deciding view is U** (§5.3 item 1). On N the control keeps its memory of our own teams.
- **C3. A null keeps our design** for GROW-1 (§8), where the review would switch.
- **C4. This tests one size.** If the profile shows room, a larger plain network is another experiment, not this one.

## 12. UNVERIFIED, and hazards

- The arm's cost, memory, compile gate and inference capture on the card: §4 reads them. Never run on a GPU.
- The arm's seed spread; how late a plain network catches up; the driver version C trained under.
- `rust_env/games_ended` counts a run's own games only from its own rows; a resume's repeated steps are removed by the kit's rule.
- C's own checkpoint wobble enters every plain comparison: three of its runs dipped at 75M (`banked_spread.log`).
- A look's `plan` reads nine runs' logs and take ≈ 10 minutes of CPU while the lease is held (18 on the busy
  agent cores today, before each log was parsed once instead of six times).
- The pin's checkout for the guards and the looks is `~/dev/gen3ai-worktrees/b1_look_pin`; `b1_launch_pin` has no Showdown
  dependency and cannot run teams.

## 13. The registration's record

| check | result | file |
|---|---|---|
| the arm builds at the pin | 3,870,564 parameters, no specialised module | §3.1 |
| lever check at the pin, both targets, three seeds | exit 0 | [`lever_check_plain1.json`](lever_check_plain1.json) |
| `main.checkargs --argv` | exit 0, 0 unrecognised | [`checkargs_plain1.txt`](checkargs_plain1.txt) |
| `main.launcher --dry-run` from an agent shell | exit 3 with exactly the two refusals an agent shell owes (no visible card, nice 19) | [`dryrun_plain1.txt`](dryrun_plain1.txt) |
| seeds and names | no hit | [`seed_scan_plain1.txt`](seed_scan_plain1.txt) |
| the rule | hand-worked cases; equals `main.b1.cross` on 500 random arrays | [`selfcheck.log`](selfcheck.log) |
| the CPU smoke at the pin: the arm trained, was SIGKILLed, restarted from its periodic checkpoint, was resumed in the phase-2 form; its final played ours in one engine | every check holds | [`smoke_driver.sh`](smoke_driver.sh), [`smoke_check.py`](smoke_check.py), [`smoke.log`](smoke.log) |
| the driver around the REAL launcher on the CPU: the start check on a real child, the weights guard at the first save, a clean end; and three stand-in starts, two of them VOID as they must be | as designed | [`driver_rehearsal.sh`](driver_rehearsal.sh), [`driver_rehearsal.log`](driver_rehearsal.log) |
| the driver's order of work with every heavy step faked: the whole run, the same command again, a stop at 50M, an INCONCLUSIVE, a run too slow for its cap | as designed | [`driver_flow_rehearsal.sh`](driver_flow_rehearsal.sh), [`driver_flow_rehearsal.log`](driver_flow_rehearsal.log) |
| phase 2's dry run on that run | role RESTART, the arm's architecture inherited, torch 2.8.0+cu126. Its disk refusal is the rehearsal's own checkpoint interval (4,000 steps) | [`dryrun_plain1_phase2.txt`](dryrun_plain1_phase2.txt) |
| the look's plan on banked runs (W in the arm's place): guards, step time, games, documents | planned: rho 1.403, control file at 71M, games ratio 0.978 | [`look_rehearsal.py`](look_rehearsal.py), [`look_rehearsal_plan.log`](look_rehearsal_plan.log) |
| `play` on one cell; `decide` and `recheck` on Q5-N's real rows | Q5-N's committed verdict comes back on every view | [`decide_rehearsal.log`](decide_rehearsal.log) |
| the profile's nine cells through their CPU code path | every cell ran; the numbers mean nothing | [`profile_quick.log`](profile_quick.log) |

## 14. Amendments

### Amendment 0 (2026-12-24): the orchestrator's rulings on §11, and what a `BEHIND` is attributed to

Before any training step, any game and the GPU profile. It changes words, not the arm, the rule, a bar, a look or a cost.

1. **C1: families `h` and `r` stay OFF, as registered.** The question acted on is whether a plain network of the kind others
   scale can beat ours at equal cost, and none of theirs has them.
2. **The attribution, binding on every `BEHIND` outcome (added to §1's list and to all three `BEHIND` sentences of §8, word for
   word):** "The deficit belongs to **the specialised bundle, including the information in `h` and `r`**; never to the physics or to
   the priors alone." If a `BEHIND` leaves the information question worth asking, a plain arm that keeps `h` and `r` is a later,
   separate arm under its own registration.
3. **C2: unfamiliar teams (U) decide.** Accepted as registered.
4. **C3: a null keeps our design for GROW-1.** Accepted as registered.
5. **Accepted as registered:** no 200M leg on a null; on `BEHIND-CLOSING` the experiment stops and the next leg is the
   orchestrator's decision.
6. **No GO is given here.** The order on the card: COOL and its gate; the profile of §4, beside the throughput agent's cells;
   then PLAIN-1, if the profile licenses it.
7. **An operator's fact §6.1 left out:** a GPU lease expires after 12 hours unless it is taken with `--max-hours`. This experiment
   needs about 70 (cap 80), so its lease is taken with `--max-hours 96`.

### Amendment 1 (2026-12-25): the profile read HOLD, the arm is a third cheaper than ours; the size stays, equal GPU time decides

**Approved by the orchestrator on 2026-12-25 (the arm, the deciding comparison, the landing).** Landing is not a GO: whether PLAIN-1 follows X78 on
the card is decided with a plan for the narrow team pool. Written before any training step of any `rb_plain1_*` run and any game. It
follows the profile, which holds no strength. Known to the writer and bearing on no plain network: COOL's gate, the model audit of
2026-12-25, that X78 is training (nothing of it was opened). It replaces §4's reading, §5.1, §5.2, §8's table, §9's table and §10; the
arm, its argvs, pin, seeds, control, guards, failure rules and Amendment 0 stand.

**1. What the profile measured** (at the pin, `~/gen3ai_archive/plain1/profile/`; the card faulted during `collect_production`, which was
run again after the reboot, under the same driver).

| a cycle of 98,304 decisions | update | collection | total | s per 1M steps | peak memory |
|---|---:|---:|---:|---:|---:|
| production | 41.4 s | 27.6 s | 69.0 s | 702 | 5,706 MiB |
| the plain arm | 28.0 s | 18.1 s | 46.1 s | 469 | 3,678 MiB |

**rho = 0.668**, both parity gates PASS. The review's estimate (1.1) was wrong by a factor of 1.65: it charged the arm the arithmetic of its
trunk and missed what production pays outside the trunk (its edges alone are 9.0 s of the 41.4).

**2. What the HOLD protected, and why launching is sensible.** The 0.80 bound guarded one misreading: "the plain network lost because we gave it
less than our cost." Under the registered rule, where both comparisons had to agree, that was a real danger, and the rule also had a
second fault at this ratio: a network that is ahead per GPU hour and behind per game could only read `NOT-SEPARATED`. **Letting equal GPU
time decide removes both.** The arm then gets our whole cost, as steps: its 100M are set against our 67M. What stays unprotected is SIZE:
no outcome here speaks for a larger plain network, and §1 already says so. The bound's floor moves to 0.60, a margin under the
measured value and nothing deeper, and the profile's verdict re-reads `LAUNCH`.

**3. The arm: 256 wide × 3 rounds stays. One arm.** The equal-cost candidate is plain **320 wide × 4 rounds**: 6,329,060 parameters, rho 0.96 to
1.09 ([`size_candidates.log`](size_candidates.log): the three measured plain updates fall on one line in counted arithmetic, to about 0.3 s). The
384 × 4 of the profile's tier B is not it: its update takes 31.1 s only because it has no history tokens, which changes the information the arm reads.

| | 256 × 3, a third cheaper (KEPT) | 320 × 4, our cost |
|---|---|---|
| what the arm does with our cost | 1.5 times the steps | 1.6 times the parameters |
| what that is worth at this dose | **+8.9 pp**: what C gained in-house from 47 to 70M, 57 to 85M and 67 to 100M ([`control_gain.log`](control_gain.log)); against Kakuna C still rose from 0.431 at 100M to 0.496 at 200M | **nothing we have seen:** W is C at 2.4 times the parameters and read +0.39 pp [−3.55, +4.32] at 100M, −0.5 pp against Kakuna; X47, N4 and X48 flat |
| so it is | the strongest plain challenger we can name for these GPU hours | a challenger that gives up about 9 pp of steps for size |
| the REPORTED cross against W | the same width and depth: our specialisation alone | lost |
| state | measured, gates passed, every tool rehearsed | needs the two cells again; memory and gate unmeasured |
| price to 100M | ≈ 44 GPU-h | ≈ 62 to 70 |

**The case against, stated:** the owner's question is about bigger plain networks, and size may pay only later than 100M. This arm cannot answer
that. If it trails even with the extra steps, a larger one at our cost is less likely still at this dose; if it does well, the larger one is the next
registration, and its size, 320 × 4, is named here.

**4. The comparison: equal GPU time decides; the per-game reading says what a long run may take from it** (X78's design and its level;
[`plain1_rule.py`](plain1_rule.py), [`plain1_look.py`](plain1_look.py)).

- **Why GPU time decides.** The card's hours are what we run out of; games cost nothing else. "At equal cost" is the question of Amendment 0.
- **Why it may not decide alone.** Extra steps stop paying: against Kakuna C read 0.496 at 200M and 0.497 at 300M (X75). A lead bought by speed
  fades there; a lead per game does not. So every outcome carries a per-game label with its trend, and only that label can move a long run.

| crosses (3 × 3, U, as §5.1) | the arm at | C at | role |
|---|---|---|---|
| equal GPU time | 70, 85, 100M (50M look: 35, 42, 50M) | 47, 57, 67M (24, 29, 34M): the first 1M mark at or after 0.668 × | **decides**: `D_gpu`, the three averaged |
| equal steps | the same three | the same steps | `D_steps`, the per-game label |
| the curve | §5.1's five points | the same steps | the slope and the projection to 300M, unchanged |
| REPORTED, 100M only | 100M; and C at 100M | W at 100M; C at 67M | our specialisation at equal size; what the bought steps are worth on U |

- **The cost ratio is fixed now**, at the profile's 0.668, so no file is chosen later. If the runs' own step times (the kit's meter) give a ratio more
  than 0.05 away, the same crosses are played at that ratio too and a class needs both. If games per decision differ by more than 5 %, the
  per-game label is read at equal games instead.
- **The interval is §5.2's**, its floor not lowered for the averaging. `P300` at equal GPU time grants the plain arm today's bought steps for ever.
- **At 50M** the rule may still only stop, on `BEHIND-NOT-CLOSING`.

**5. The outcomes** (replaces §8's table; x [a, b] is `D_gpu`, y [c, d] is `D_steps`, on U). Every sentence with "behind" in it ends with Amendment 0
item 2's attribution, the per-game label included. No outcome is an adoption or a claim against Kakuna.

| outcome | the sentence, and nothing stronger | what follows |
|---|---|---|
| `AHEAD` | "At equal GPU hours the plain network is ahead by x pp [a, b], and at equal games by y pp [c, d], in-house on unfamiliar teams, from scratch, to 100M steps." | A Kakuna read of both arms is registered next. GROW-1's student is the plain network |
| `AHEAD-BY-SPEED` | "At equal GPU hours, up to our 67M steps' worth, the plain network is ahead by x pp [a, b]. At equal games it is y pp [c, d]: the lead is bought by its cheaper step." | A candidate for runs of this length. **For long runs our design stays, and so does GROW-1's student**, unless the label is `BEHIND-PER-GAME-CLOSING` or `PER-GAME-NOT-SEPARATED`: then a leg to 200M (≈ 40 GPU-h; C is banked at 134M and 200M) is proposed to the orchestrator |
| `NOT-SEPARATED` | "Neither is shown ahead at equal GPU hours: x pp [a, b]. A lead beyond b or a deficit beyond a is ruled out, nothing between; not equality. At equal games y pp [c, d]." | Our design stays, GROW-1's student too |
| `BEHIND-CLOSING` | "Behind by x pp [a, b] even with a half more steps, the gap per game closing at z pp a doubling." | Stop; the next leg is the orchestrator's |
| `BEHIND-NOT-CLOSING` | "Behind by x pp [a, b] even with a half more steps, and still behind at 300M on a projection that flatters it." | Stop, at 50M or 100M. GROW-1's student is ours |
| `BEHIND-TREND-OPEN` | "Behind by x pp [a, b] even with a half more steps; the trend was not resolved." | Stop; ours is the default |

The per-game label, always printed: `AHEAD-PER-GAME`, `PER-GAME-NOT-SEPARATED`, or `BEHIND-PER-GAME-` `NOT-CLOSING` (not on course to catch up by 300M), `CLOSING`,
`TREND-OPEN`. **Read this before quoting `AHEAD-BY-SPEED`:** a plain network exactly as good a game as ours would read it almost every time. It is news about
cost, not about whether specialisation is a ceiling; that news is the label's.

**6. Power** ([`power.log`](power.log), seed 20261225; a run's spread 1.76 in all). d is the true gap per game at 100M, s its slope a doubling, g what the bought
steps are worth (8.9 on pool teams; on U unmeasured, so 6 is shown beside it).

| d, s | g = 8.9: by speed / not separated / behind | g = 6: the same | the per-game label |
|---|---|---|---|
| +4, 0 | 0.27 (`AHEAD` 0.73) / 0 / 0 | 0.27 (0.73) / 0 / 0 | ahead 0.73 |
| 0, 0 | **1.00** / 0 / 0 | 0.98 / 0.02 / 0 | not separated 0.99 |
| −3, 0 | 0.98 / 0.02 / 0 | 0.42 / 0.58 / 0 | not separated 0.58, behind 0.41 |
| −6, 0 | 0.38 / 0.62 / 0 | 0 / **0.99** / 0 | behind 0.99, not closing 0.74 |
| −6, +2 | 0.24 / 0.76 / 0 | 0 / 0.99 / 0.01 | behind 0.99, closing 0.73 |
| −9, 0 | 0 / **0.99** / 0 | 0 / 0.56 / 0.44 | behind, not closing 0.98 (g = 6: 0.90, 0.08 stopped at 50M) |
| −12, 0 | 0 / 0.54 / 0.46 | 0 / 0.01 / 0.99 | behind, not closing 0.91 (0.49, 0.51 stopped at 50M) |

**The headline is partly predictable, and the per-game label is the sharper half.** For the likely gaps (behind by 2 to 8 pp a game) the headline will be `AHEAD-BY-SPEED` or `NOT-SEPARATED`, and which of the two depends as
much on how steep our own curve still is as on the plain network. The label does not depend on that: a 6 pp gap is seen 99 times in 100
and its trend named about three times in four; a 3 pp gap, two times in five.

**7. Price and stops** (replaces §10; the profile, already spent, is outside it).

| item | GPU-h | hard stop |
|---|---:|---|
| three runs to 50M (6.7 h each: 469 s per 1M steps plus C's measured overhead) | ≈ 20 | **24 h of launcher wall** for phase 1 |
| the 50M look, 261,000 games | ≈ 1.8 | |
| three runs to 100M, on CONTINUE | ≈ 20 | **47 h of launcher wall** in all |
| the 100M look, 234,000 games | ≈ 1.8 | |
| **total** | **≈ 44; ≈ 22 if it stops at 50M** | **52 GPU-h** |

It was ≈ 68 with a cap of 80. The lease: `--max-hours 72`. **The card has just faulted 21 powered hours after a reboot** (ledger, 2026-12-25), so plan for one or two
stops: §6.3's resume from a periodic checkpoint loses at most 1M steps, about 8 minutes.

**8. What the two new results change: the words, not the design.**

- **The narrow game (the model audit).** Our training teams produce few of the situations people do (0 or almost 0 of our decisions with Reflect, Encore, Yawn, Torment),
  so both arms learn the same narrow game, and the U panels barely leave it: 0.2 to 0.7 % of their Pokémon are species our team files never use, 3 to 5 % of their
  species-and-move pairs are new ([`panel_coverage.log`](panel_coverage.log)). **So this experiment cannot say how either network would do on a wide game**, and the direction is not known: computed
  damage carries over to a move never trained on and a learned one does not, which our narrow meter hides; a wide game also gives a learner more to learn from. Added to
  §1's list. REPORTED: home72 minus U at equal steps, the plain arm's familiarity gap against ours.
- **COOL (`AHEAD`, +1.53 pp in-house).** Decaying the learning rate lifts a finished run, so any file read mid-training sits under its own best by an amount that depends
  on its rate. The arm may settle at a lower rate than C, as W did (0.47 of it), and part of any lead could be that. No cool-down is added:
  C had none, and it would be a second lever. The rates are REPORTED (§3.4), and a long run that ends in a cool-down needs this comparison read after it.
- **X78** decides nothing here. If the filter reads `FASTER`, a filtered plain arm against X78's three runs is another registration, which X78's §9 prices.

**9. What was checked for this amendment** (CPU): the rule's hand-worked cases ([`selfcheck.log`](selfcheck.log)); the look's plan with W in the arm's place, the second-ratio
crosses included ([`look_rehearsal_plan.log`](look_rehearsal_plan.log)); decide and recheck on Q5-N's real rows ([`decide_rehearsal.log`](decide_rehearsal.log)); the driver's order and
new caps ([`driver_flow_rehearsal.log`](driver_flow_rehearsal.log)). Nothing under `src/` changes. The looks run the kit from main's `src/main/b1/`, so nothing there may change on
main while PLAIN-1 runs. **UNVERIFIED:** g on U; the real runs' cost ratio (the profile plays fixture opponents; production's 702 s per 1M there against 677 in
C's runs); how low the arm's rate settles; that size stays worthless past 100M.

### Amendment 2 (2026-12-26): one compile cache a look; X78 read NOT-SEPARATED, so the arm stays unfiltered; one registered change under `src/main/b1`

**Approved by the orchestrator on 2026-12-26.** Written before any training step of any `rb_plain1_*` run and any game. Known to the writer:
X78's outcome (`NOT-SEPARATED`, `LEARNS-LESS-PER-GAME`; the filter is not adopted), which bears on no plain network. Nothing of Amendment 1 or
earlier changes but what is named here.

1. **The looks' compile cache: operational, no rule, panel, seed or pair count changes.** [`plain1_look.py`](plain1_look.py) `play` now
   declares ONE compile cache a look, `<W>/look_<step>/play_compile_cache`, to its play children only, as the three variables
   `agents.model.compile_cache` reads (`GEN3AI_COMPILE_CACHE_DIR`, `TORCHINDUCTOR_CACHE_DIR`, `TRITON_CACHE_DIR`). Without it every panel
   process compiled into a private temp cache deleted at its exit: in X78's look about 11 of each panel's 14 minutes, against 13 to 16 s of
   play a cell; with the cache declared there, a panel's first cell started 43 s after the panel did. The driver exports none of the three, so
   each training run keeps its own per-run cache. A resumed `play` of the same look reuses the same folder.
   Checked on the CPU ([`cache_check.py`](cache_check.py), [`cache_check.log`](cache_check.log), 12 of 12): the three variables reach every
   play command at the look's own folder, `GEN3AI_SHARED_COMPILE_CACHE=0` stays, a play stopped mid-look resumes into the same folder with
   what was compiled before the stop still there and only the unfinished cross replayed, another look gets its own folder, and neither
   `play`'s own process nor `launch_driver.sh` carries the variables. That a declared cache passes through `gpu_lock.sh` and `mem_cap.sh` into
   the play process and fills there was seen live in X78's look.
2. **X78 read `NOT-SEPARATED`, so the arm stays unfiltered.** Amendment 1 item 8's conditional (a filtered plain arm, on `FASTER`) does not
   arise.
3. **One change under `src/main/b1` is registered to land while PLAIN-1 runs; everything else there stays frozen** (this narrows Amendment 1
   item 9's "nothing there may change on main while PLAIN-1 runs" by exactly this value). `main.b1.arms.CORPUS_IDENT["manifest_sha256"]`, the
   identity of `n1_proc_v1`'s manifest, moves from `4db822ba1e0c…` to the branch `wide-stage-a-2026-12-25`'s `459d201a2fbf…`, as that branch
   rewrites the manifest. **Checked from the code at main (`e20bf8bb2`):** the value is read only by `arms.check_corpus_at`, which only
   `python -m main.b1.arms check` calls (BOUNDARY-1's pre-launch check). No PLAIN-1 guard (the kit's `check-run`, [`arm_guard.py`](arm_guard.py)),
   plan, play or decide reads it: [`plain1_look.py`](plain1_look.py) takes `build_argv`, `SEEDS`, `run_name` and `ArmError` from `main.b1.arms`;
   `main.b1.fresh`, `look` and `lr_report` take seeds, run names, argvs, phase steps and lever keys; the pin's resolver runs the pin's own
   `arms.py` in a subprocess. The games are played in the pin's checkout, whose `n1_proc_v1` manifest is still `4db822ba1e0c…`.

### Amendment 3 (2026-12-26): the dry run's recipe count follows main's config, which gained a no-op knob after registration; the run's own config stamp is now checked; main's `designs/production_config.json` is frozen until PLAIN-1 ends

**Approved by the orchestrator on 2026-12-26.** Written before any training step of any `rb_plain1_*` run and any game: the first launch
under Amendment 2 HOLDs at s5301's dry run (2026-12-26 11:50:39), before any child started. The arm, its argvs, pin, seeds, rule, panels,
pair counts and caps are unchanged.

1. **What held.** The driver requires the dry run to print "8 of 32 RECIPE knob(s) differ from recipe.fresh"; it printed "8 of 33". The
   dry run's RECIPE and ARCH counts are computed from MAIN's `designs/production_config.json`, which `babc7a9ce` (2026-12-24 22:39, an hour
   after the registered dry run of 21:41) changed from blob `8a9be0753ba9` to `d22145ff7843` by one line: `recipe.fresh.adv_filter_fraction
   = 1.0`, the value that keeps every row (the filter off). The pin's file is still `8a9be0753ba9` and has no such knob; the child runs at
   the pin; the phase-1, phase-2 and resume dry runs pass no `adv_filter_fraction` to it and validate every argv against the pin's parser.
   The same eight knobs differ, all typed, as registered.
2. **The change** ([`launch_driver.sh`](launch_driver.sh)). The dry run's registered lines are two lists, `WANT_ALL` (the pin, torch; every
   launch) and `WANT_P1` (FRESH, "27 of 42 ARCH-surface key(s) differ from production", "8 of 33 RECIPE knob(s) differ from
   recipe.fresh", the typed `ent_coef`, "every differing knob was TYPED"; phase 1). Only `WANT_P1`'s two counts are computed from main,
   and only phase 1 checks them: phase 2's and a resume's dry runs check `WANT_ALL` alone (they print main-computed counts that no line
   checks). **New:** at the first save and at each end, the run must record the PIN's config, `production_config@8a9be0753ba9`, as
   `metadata.json` `cli_args.recipe_source`, `cli_args.arch_source` and `model_config.json` `arch_source` (C's three runs record exactly
   that); anything else, or a missing sidecar, stops the run at the first save (VOID ARM) and HOLDs at an end.
3. **Main's `designs/production_config.json` is frozen until PLAIN-1 ends** (the orchestrator holds every other unit to it): `WANT_P1`'s
   counts depend on it, and a phase-1 relaunch after a stop reads it again.
4. **What was checked** (CPU, nothing created under `models/`; [`dryrun_amendment3.sh`](dryrun_amendment3.sh),
   [`dryrun_amendment3.log`](dryrun_amendment3.log), 11 of 11). The three phase-1 dry runs as the driver issues them (nice 0, the card
   visible, the lease's token file): exit 0, every line of both lists ([`dryrun_plain1_amendment3.txt`](dryrun_plain1_amendment3.txt) is
   s5301's); the registered dry run of 2026-12-24 fails `WANT_P1` on the count alone. Phase 2 and a resume at the driver's own paths go as far
   as a missing run allows (refused: no recipe record). On the driver rehearsal's stand-in run (8,000 steps at the pin, checkpoints every
   4,000) both print `WANT_ALL`; their one refusal is that stand-in's disk need, 25,000 checkpoints to 100M. The stamp check passes the
   stand-in and refuses main's blob in either `cli_args` key, a changed `model_config.json` stamp and a missing `metadata.json`. The driver's
   order ([`driver_flow_rehearsal_amendment3.log`](driver_flow_rehearsal_amendment3.log), its faked dry run now
   `dryrun_plain1_amendment3.txt`): every ARMED, END, SKIP, LOOK and HOLD line as in
   [`driver_flow_rehearsal.log`](driver_flow_rehearsal.log); the new log also prints the START and GUARDS lines, which the registered one does not hold.

### Amendment 4 (2026-12-27): a resumed plain run is guarded on what two rewritten flags stand for, at the driver's 100M guard and in the 100M look's plan

**Approved by the orchestrator on 2026-12-27.** Written after s5301 reached 100M (END 2026-12-27 14:45:28) and before any 100M game was
played or any phase-2 or 100M result was opened. The rule, panels, pair counts, seeds, argvs, pin and caps are unchanged; the 50M look
(CONTINUE, 2026-12-27 07:55:42) is untouched.

1. **What held.** The driver's END guard of s5301 at 100M ran the kit's `python -m main.b1.fresh check-run`, which compares `metadata.json`
   `cli_args` with values expected from the FRESH argv (`main.b1.fresh.check_cell_run`). `metadata.json` is rewritten at every save, and
   after phase 2's typed `--model` resume `cli_args` is the resume launch's own: two flags of the fresh argv are not typed on a resume and
   read `allow_nonproduction_arch False` and `damage_matrices None`. The guard refused on exactly those two (HOLD 2026-12-27 14:45:36); every
   other guard passed, and the same guard passed at 50M before the resume. The kit already lists `allow_nonproduction_arch` among
   `main.b1.look.RESUME_REWRITES`; `damage_matrices` is the launcher's shorthand for `damage_matrices_incoming` / `_outgoing`, which are in
   the expected values and pass. C's three runs, also resumed, read the same False / None. `plain1_look.py plan --look 100M` guards every
   plain run through the same function (`F.plan`, `F.check_sides` → `default_guard` → `check_cell_run`), in the `steps` cross and in every
   pair document, including the points at or below 50M (the run's `metadata.json` is the resumed one by then): it would have refused after
   both remaining legs were paid for. Amendment 3's driver rehearsal dry-ran phase 2 only and never ran this guard on a resumed run.
2. **The rule** ([`resume_guard.py`](resume_guard.py), ONE helper used by both). (a) It applies only to a plain run whose LAST process is a
   resume (`main.b1.look.process_kind(cli_args) == "resume"`); a fresh or restart process, and every banked run, keeps the kit's guard
   unchanged. (b) For such a run exactly two `cli_args` keys are not compared: `allow_nonproduction_arch` and `damage_matrices`; no other
   key, and no pattern. (c) In their place `model_config.json` must hold `damage_matrices_incoming False` and `damage_matrices_outgoing
   False`, and the recorded `original_command` must carry `--allow-nonproduction-arch` and `--damage-matrices off` as registered; a missing
   file or key is a problem, never a pass. (d) Everything else is the kit's: pin, lineage, `original_command` against the registered argv,
   `ent_coef`, K9(b), every other expected key, the cross-run guards, the weights guard and Amendment 3's config stamp.
3. **Where it is used.** [`launch_driver.sh`](launch_driver.sh)'s END guard calls `resume_guard.py check-run` (the kit's JSON and exit
   codes) in place of the kit's `check-run`; the first save keeps the kit's own (a fresh process). [`plain1_look.py`](plain1_look.py)'s
   `plan` passes `resume_guard.plain1_guard` to `F.plan` and `F.check_sides` through their `guard=` parameter, which the kit marks **TESTS
   ONLY**: `src/main/b1` is frozen until PLAIN-1 ends, and this parameter is the kit's only seam for a per-run guard; the guard it receives
   is the kit's own `default_guard` for every run the rule does not name. `plan` reads the lever check once more for the guard and refuses
   if it differs from `F.plan`'s. The class fix in the kit is the orchestrator's, after PLAIN-1.
4. **What was checked** (CPU, `CUDA_VISIBLE_DEVICES=""`, nothing written under `models/`; [`amendment4_check.py`](amendment4_check.py),
   [`amendment4_check.log`](amendment4_check.log), 24 of 24; guard verdicts only). The driver's guard passes the real s5301 at 100M (exit 0)
   and s5302 and s5303 at 50M (last process a restart: the kit's guard); the kit's own `check-run` still refuses s5301 at 100M on exactly the
   two keys. On copies of s5301 (symlinks, two sidecars copied and changed) it refuses `damage_matrices_outgoing True`, a missing
   `damage_matrices_incoming`, a missing `model_config.json`, another expected key changed (`d_model`), and either flag dropped from
   `original_command`; a non-resumed copy of s5302 with `damage_matrices None` still refuses. The look's guard passes s5301 at every
   100M-look step (25, 35, 50, 70, 85, 100M); the three banked runs pass the kit's guard at 100M, and `cross_problems` of s5301 against them
   is empty. REPORTED only (never holds a look): the wide cross's per-run guards pass BOUNDARY-1's three W runs at 100M. **Unrehearsed**
   (it needs s5302 and s5303 at 100M): `F.plan`'s three-run `steps` cross with the B1 look identity at 100M, the pair documents for
   s5302 and s5303, the checkpoints' sha256 uniqueness, and `gpu_time_rho` and equal games at 100M.
5. **Relaunch.** `launch_driver.sh run`, not `resume`: phase 1 SKIPs all three (finals past 50M, the 50M weights logs present), the 50M
   verdict is rechecked, s5301 SKIPs phase 2 and runs its 100M guards (its 100M weights log does not exist), then s5302 starts. Launcher
   wall spent 90,879 s, longest leg 24,582 s; both remaining legs fit phase 2's cap of 169,200 s.

### Disclosure D1 (2026-12-27, the orchestrator's): a file count over s5301's in-loop evaluation traces

At about 17:45 on 2026-12-26 an orchestrator agent tracing the simulator's order of two simultaneous replacements ran
`~/.cache/gen3ai/handoffs/sim_switch_order_2026-12-26/count.py` over `models/rb_plain1_s5301/eval_traces/step_*/*/*.p1.jsonl.gz`. By the
orchestrator's search of the script and its report it used the "win" line only to mark where a turn's events stop and tallied no result;
nothing was written to the run and no process was touched; the look's games are separate. Seen by the orchestrator and by the training
session: s5301 5,511 trace files, 307 with the order difference, 10 with an entrant dying on Spikes; X78's s5403 5,718, 254 and 5. The
saved games are loss-enriched, so a file count could carry a faint hint of strength; the two runs were at different points in training,
and nothing is drawn from it. Cause: the agent's brief did not name PLAIN-1's blind paths; the orchestrator's briefs name them from now on.

## 15. The read (2026-12-28): `BEHIND-CLOSING`, per game `BEHIND-PER-GAME-NOT-CLOSING`

Decided once by `plain1_look.py decide` at 06:42:41 PST on 2026-12-28, at the 100M look; the 50M look had read `CONTINUE`, which is no class
(2026-12-27 07:55:42). The records are the looks' own bytes: [`record/look_100M/`](record/look_100M/) and [`record/look_50M/`](record/look_50M/)
(`verdict.json`, `inputs.json`), the driver's lines [`record/driver.status.txt`](record/driver.status.txt). `recheck` on the committed copies
returns both verdicts (exit 0). No cross carries a reason, no bound is at the boundary.

**Amendment 1 item 5's sentence:** "Behind by 5.60 pp [2.52, 8.68] even with a half more steps, the gap per game closing at 1.64 pp a doubling. The
deficit belongs to **the specialised bundle, including the information in `h` and `r`**; never to the physics or to the priors alone."

On U, in pp, the plain arm minus the control C, 90 %:

| | 70M | 85M | 100M | averaged |
|---|---:|---:|---:|---:|
| equal GPU time (C at 47, 57, 67M): `D_gpu`, decides | −6.96 | −4.64 | −5.19 | **−5.60 [−8.68, −2.52]** |
| equal steps: `D_steps`, the per-game label | −11.31 | −9.67 | −8.42 | **−9.80 [−12.86, −6.74]** |

| the trend | estimate |
|---|---:|
| the equal-steps gap at 25, 35, 50, 70, 100M | −11.66, −13.02, −13.43, −11.31, −8.42 |
| its slope, pp a doubling | **+1.64 [+0.15, +3.14]** |
| the line at 300M steps, per game | −7.31 [−11.54, −3.08] |
| the same, with today's bought steps granted for ever | −3.11 [−7.34, +1.12] |

**The two labels do not contradict each other** (`plain1_rule.decide`): `CLOSING` in the outcome says that the equal-steps gap is shrinking (the
slope's lower end is above 0) and that, with the cheaper step's advantage kept, the 300M projection no longer excludes catching up (its upper end is
+1.12), while `NOT-CLOSING` in the per-game label says that at equal games the same projection is still under zero at 300M (its upper end is −3.08): the gap
shrinks, and not fast enough to be gone by then.

**How firm the closing is.** The slope's lower end is 0.15 pp above 0. The gap did not shrink from 25M to 50M; all of the narrowing is after 50M. At
the 50M look the slope was +1.29 [−0.08, +2.67], which holds 0. The line is straight in log2(steps), which flatters the plain arm (§5.2).

**REPORTED, deciding nothing** (90 %):

- **Our specialisation at equal size** (`wide`: the plain arm against W, our design at the same 256 wide × 3 rounds, both at 100M steps): −8.20 pp
  [−11.26, −5.13]. It is not cost-matched: W's step costs 1.40 of C's.
- **What the bought steps are worth on U** (`yard`: C at 100M against C at 67M): +3.41 pp [+0.35, +6.48]. Amendment 1 item 3 priced them at +8.9 pp, measured on
  pool teams, and called the size on U unmeasured. On U the three equal-time crosses sit 4.20 pp above the equal-steps ones.
- **Equal steps at 100M by view:** U −8.42 [−11.48, −5.36]; `forum72` −7.56, `heldout72_hpfix` −8.82, `p72` −8.88; home72 −5.71 [−9.07, −2.35]; N −7.06; HF −6.63.
  home72 minus U: +2.71 [+0.12, +5.31], so the gap is smaller on our own training teams than on unfamiliar ones.
- **The cost ratio.** The runs' own step times over 10M to 50M give 0.650 against the profile's 0.668, inside the 0.05 band, so the second set of
  equal-time crosses was not due. Games per decision differ by 1.4 % (ratio 0.986), so equal steps stand for equal games.
- **The learning rates** ([`record/lr_report_100M.txt`](record/lr_report_100M.txt), [`record/lr_report_50M.txt`](record/lr_report_50M.txt); `main.b1.lr_report`, run after the verdict):
  the same controller settled the plain arm at 0.61 of C's rate over the second half (geometric means 8.64e-5 to 8.93e-5 against 1.41e-4 to 1.48e-4),
  as it did W (0.47 over 25M to 50M). The fresh cell's KL median is inside the band, no label.

**What was played.** 495,000 games on the card at pin `15136b61`: 252 cells at 50M (261,000 games), 225 new ones at 100M (234,000), 81 more read from
the ledger. **Cost:** 141,741 s of launcher wall (39.4 GPU-h, cap 47 h) and about 3.1 h of looks, guards included: about 42.5 GPU-h against ≈ 44 priced and a
hard cap of 52, the profile outside it. Two HOLDs, both guard texts and neither a run's (Amendments 3 and 4); no GPU fault, no run lost.

**What it does not say.** In-house games on unfamiliar teams, from scratch, to 100M steps, three seeds a side. It is not an adoption, moves no baseline,
recipe or production config, and is no claim against Kakuna or Foul Play. It says nothing about a larger plain network (320 × 4, the one at our cost,
was not trained), about anything past 100M steps but a projection, about which part of the bundle earns the lead, or about a wide game (Amendment 1
item 8). Both arms read the same observation and its few hand-made columns (§3.2). It does not show that specialisation has no ceiling: §1 says a head start is largest early.

**What follows** (Amendment 1 item 5): the experiment stops. The next leg is the orchestrator's choice and none is chosen. GROW-1's student stays our own
design, 256 wide × 3 rounds. Any new training goes to the owner with its cost first. Nothing is registered, approved or launched by this section. The
condition Amendment 2 item 3 and Amendment 3 item 3 named for their two freezes on main (`src/main/b1`, `designs/production_config.json`), PLAIN-1's end, is met;
lifting them, and the kit's class fix of Amendment 4 item 3, are the orchestrator's.
