# Q5-G — five learning passes against ten, at equal GPU time: PRE-REGISTRATION (2027-01-01)

**Tier: FULL. Status: REGISTERED by this file's landing commit, before any game of it. Not launched: the GO is the orchestrator's word, after
SAMPLE-TUNE's read legs.** Nothing trains. Before the first game it changes only by a dated amendment.

**Words.** *Passes*: how many times an update goes over the decisions it just collected. *The arm*: Q5-N's three fresh runs `rb_q5n_s5201` to
`s5203`, five passes at twice the starting learning rate (`--n-epochs 5 --lr 6e-4`), trained to 50M steps in November. *C*: BOUNDARY-1's three
production runs `rb_b1c_s5101`, `s5102`, `s5110`, ten passes at 3e-4, banked to 300M. *U*: the three panels of teams we never trained on
(`forum72`, `heldout72_hpfix`, `p72`). *pp*: points of win rate, head to head between our own networks. Intervals are two-sided 90 %.

## 0. One screen

| | |
|---|---|
| question | From scratch, over a run's first six and a half GPU hours, is a five-pass run ahead of a ten-pass run that spent the same GPU time? |
| decides | whether the next from-scratch run may use five passes (§5) |
| the match | the arm's 30M, 40M and 50M files against C's 21M, 28M and 35M (§2) |
| primary, the only one | `D_gpu` on U: the three points averaged cell by cell, minus 50 |
| tool, rule, statistic | X78's, imported unchanged: [`x78_look.py`](../x78_adv_filter_2026-12-25/x78_look.py), [`x78_rule.py`](../x78_adv_filter_2026-12-25/x78_rule.py) |
| looks | one, after every cell is played |
| it can see | a lead of 3.06 pp or more as an estimate. A true +4 is called ahead 3 times in 4, +3 2 in 5, +2 1 in 7 |
| expected | ahead 3 times in 4, not separated 1 in 4, behind never (§3) |
| price | 162,000 games, **about 1.2 GPU-h**; no cross starts after 2 h of play |

## 1. Why, and what was already known

Q5-N stopped at 50M at equal STEPS: −1.54 pp [−4.99, +1.91] on N, **−0.52 [−3.58, +2.55] on U** (ledger 2026-11-25). Its step cost 0.695 of C's. The cross
at equal GPU time was one of its 100M items and was never played.

**This changes the question after a result, on the same six runs, and that is its main weakness.** Q5-N registered that it "CANNOT adopt five epochs for their
speed alone". That sentence governs Q5-N's equal-steps comparison; this file registers the comparison that can speak of speed, knowing Q5-N's 50M numbers. So:
- it is not an independent confirmation: whatever luck the six runs had in Q5-N they have here (§3);
- the writer knew the 50M equal-steps scores, the runs' step times, entropy and critic numbers, and every public cross of C. **Nobody has played the 30M or
  40M five-pass files, or any five-pass file against C at 21, 28 or 35M:** none of the 54 new pairs of files has a row among the 74,537 of `models/_ledger`
  (`q5g_look.py fresh`), and no result of those files was looked up.

## 2. The match, by a rule

**rho = 0.6946**, from the kit's registered step-time meter (`main.b1.fresh.gpu_time_rho`: each run's median update and collection seconds a step over 10M to
50M, the mean of the three runs a side: 470.2 against 677.0 s per 1M steps). X78's second reading, collection charged to both sides at C's time, is 0.688; the
larger is used. C is read at **the first 1M mark at or after rho × the arm's step**, each run at its first file at or after the mark: 20.8 → **21M**, 27.8 → **28M**,
34.7 → **35M**. Rounding favours C. All 27 files exist and load at the play pin; they are named, with sha256, in [`files.json`](files.json). Any other answer from the meter refuses.

*Checked a second way* ([`predict.log`](predict.log) §1): by whole wall time since 1M steps, C (the one run on record there, the slowest of the three) reaches the arm's 30, 40 and 50M
at 20.5, 28.1 and 35.8M. At the last point the match is up to 1M steps kind to the arm, worth about 0.3 pp there and 0.1 in the average.

## 3. The challenge: what this can resolve, and what it cannot

**The precedent is X78** (equal GPU time decides, equal steps beside it, three points averaged, one look); PLAIN-1 read equal GPU time by the same statistic. Nothing new is built: X78's own look
tool had been rehearsed on exactly these runs. U, not Q5-N's N, because both precedents decide on U, unfamiliar teams are what we care about, and half of N is teams we train on.

**Power** ([`predict.py`](predict.py), [`predict.log`](predict.log)). BOUNDARY-1's interval floors a run's spread at 1.76 pp, so the half-width is never under 3.06, and averaging does not lower
it. The banked spreads on U are under the floor (the arm 1.43, C 0.89 at 50M); the 2.18 quoted for Q5-N is on N.

| true lead at equal GPU time | 0 | +1 | +2 | +3 | +4 | +5 | −2 | −4 |
|---|---:|---:|---:|---:|---:|---:|---:|---:|
| called ahead | 0.00 | 0.03 | 0.14 | 0.41 | **0.73** | 0.92 | 0.00 | 0.00 |
| called behind | 0.00 | 0.00 | 0.00 | 0.00 | 0.00 | 0.00 | 0.16 | 0.73 |

At a spread of 2.5 pp a run, +4 is called ahead only 0.45 of the time.

**What the banked numbers already predict.** The steps five passes buy (×1.43) were worth about +4.4 pp to C on U (seven readings from X78's and PLAIN-1's public crosses, +2.8 to +5.1). With Q5-N's −0.52 that
puts `D_gpu` near **+4.3, give or take 1.4**: ahead 0.76, not separated 0.24.

**So, in plain words:**
- It is worth 1.2 GPU-h because we adopt on a shown lead, not on an inferred one, and the inference joins games that were never played against each other: two routes to C's own gain from 30 to 50M differ by 2 pp (+3.9, +6.0).
- It adds little knowledge. The true lead is uncertain by about ±1.7 pp (one SD) now and by about ±1.5 after it: six runs are six runs. Only new seeds would do better.
- `NOT-SEPARATED` would not mean five passes are no better; the best guess would still be a lead of about 2.7 pp. It would mean it was not shown.
- **It cannot say whether the lead lasts on a long run.** Extra steps buy less and less (about +1.4 pp for ×1.43 between 200M and 350M, by G1's +2.7 a doubling), and a loss per game smaller than 3 pp is invisible here. Showing "no worse within 2 pp" takes about ten runs a side.

**Why it was not stopped.** The bar for registering was: an outcome that changes what we do is more likely than not, at the lead the banked data imply. It is, 3 to 1. **If no from-scratch run is being planned, it can wait: nothing in it ages.**

## 4. What is played, and the rule

Greedy on both sides, mirrored pairs, 500 a cell and panel, one engine at C's pin `15136b61`, 3 × 3 runs a cross.

| cross | the arm at | C at | games | role |
|---|---|---|---:|---|
| `gpu_30M`, `gpu_40M`, `gpu_50M` | 30, 40, 50M | 21, 28, 35M | 81,000 | **decide** (`D_gpu`) |
| `steps_30M`, `steps_40M` | 30, 40M | 30, 40M | 54,000 | the per-game label (`D_steps`), with the next row |
| `steps_50M` | 50M | 50M | 0 | **Q5-N's own look, read back, never replayed**: the same files and schedule seed are the same games |
| `yard` | C at 50M | C at 35M | 27,000 | REPORTED: what the bought steps were worth to C |

**Deals.** Schedule seed 0. A cell's games are seeded by that number and both files' bytes, so the 54 new pairs are new deals. They are outside `main.deals`' record, like every cross of this
kit, and touch nothing of SAMPLE-TUNE's (schedule seeds 10 and 11, Kakuna unit seeds 1230 to 1309); no Kakuna game is played.

**The outcome, the first that holds** (`x78_rule.decide`): `INCONCLUSIVE` a cell or file could not be read · `CRITIC-FAILED` two of three runs fail X78's critic guard (read already: all pass, raw error 0.010 to 0.011) ·
`SLOWER` the upper end of `D_gpu` is below 0 · `FASTER` its lower end is above 0 and that of `D_steps` above −5 · `FASTER-AT-THIS-LENGTH` its lower end is above 0 and that of `D_steps` is not above −5 · `NOT-SEPARATED`
anything else. A bound within 0.005 pp of its threshold fails. Beside it, always: `LEARNS-LESS-PER-GAME`, `LEARNS-MORE-PER-GAME` or `PER-GAME-NOT-SEPARATED`. The three points are printed and none is ever read alone.

## 5. What each outcome licenses

| outcome | the sentence, and nothing stronger | the next from-scratch run |
|---|---|---|
| `FASTER` | "From scratch, over the first six and a half GPU hours, five passes at twice the learning rate are ahead of ten by x pp [a, b] at equal GPU time, in-house on unfamiliar teams; at equal games y pp [c, d]. Same six runs as Q5-N." | **Five passes are its CANDIDATE recipe:** the orchestrator may type `--n-epochs 5 --lr 6e-4` in a run of C's kind (that network, the live learning-rate controller). A run past 50M steps writes its own equal-GPU-time comparison against C first (C is banked to 300M), and goes back to ten if it is behind |
| `FASTER-AT-THIS-LENGTH` | the same, and "a loss of 5 pp at equal games is not ruled out" | five passes for runs of at most 50M steps; ten for anything longer |
| `NOT-SEPARATED` | "Neither is shown ahead at equal GPU time: x pp [a, b]. A lead beyond b or a deficit beyond a is ruled out, nothing between." | **ten passes.** A tie keeps them; the question closes on these runs and only new seeds ask it again |
| `SLOWER` | "Behind by x pp [a, b] at equal GPU time." | ten passes; five at this dose are dropped |
| `CRITIC-FAILED`, `INCONCLUSIVE` | "No read." | ten passes; the orchestrator's |

**The 5 pp margin is X78's and is loose here:** the whole saving is worth about 4.4 pp. It is kept so that the rule stays unchanged, and it is why `FASTER` asks a long run for its own comparison.

**No outcome** moves a baseline, `designs/production_config.json` or a default, is a claim against Kakuna, or says anything about our plateau line, its forks, another network, five passes at the old learning rate, or two passes.

## 6. The launch (the training session; a nice-0 shell, the card free)

```bash
cd /home/goodlad/dev/gen3ai
[ "$(cat /sys/module/nvidia/version)" = 595.112.07 ] && . ~/.cache/gen3ai/nvidia_595.112.07/env.sh   # until the next reboot
scripts/ops/gpu_lease.sh acquire --owner "<owner>" --note "Q5-G" --max-hours 4 --token-file ~/.cache/gen3ai/q5g.token
setsid nohup designs/research_state/measurements/q5n_equal_gpu_2027-01-01/launch.sh run ~/.cache/gen3ai/q5g.token "<owner>" > /dev/null 2>&1 &
# then wait for an OUTCOME or HOLD line in ~/gen3ai_archive/q5g/status; the lease stays held until:
GEN3AI_GPU_LEASE_TOKEN_FILE=~/.cache/gen3ai/q5g.token scripts/ops/gpu_lease.sh release
```

[`launch.sh`](launch.sh) checks main, the play checkout (`~/dev/gen3ai-worktrees/b1_look_pin`), the fault marker, the driver libraries and the lease; plans, scans the ledger and loads every file (about 7 CPU minutes, done ahead by
`launch.sh preflight`); plays the six crosses with one compile cache (X78's Amendment 2); decides once and rechecks. Any failure is a HOLD; the same command resumes and skips what is recorded.

**Blind:** until the OUTCOME line nobody opens `~/gen3ai_archive/q5g/look/*/run.log` or the read's ledger rows: they print win lines.

**Cost**, from X78's look on the same engine: about 3.2 min a panel of nine cells, 18 panels, plus one cold compile of 11 min: **70 min**. Hard stop: no cross starts after 2 h of play; then it is the orchestrator's.

## 7. The registration's record

| check | result | file |
|---|---|---|
| the plan on the CPU | every guard of the kit passes on the 27 files; no waiver (the arm trained at C's pin); Q5-N's look read the same six 50M files by sha256 | [`files.json`](files.json) |
| the load check at the play pin | all seven crosses load, no game | |
| the play and decide paths without a game | 18 panel commands as registered; `steps_50M` read back from the ledger gives Q5-N's committed U verdict to 1e-9; a second `decide` refuses | [`rehearsal.py`](rehearsal.py), [`rehearsal.log`](rehearsal.log) |
| `launch.sh` with stubs | order, a HOLD on a failed cross, the resume and its skips, the refusal of another owner's lease | |
| `x78_rule.py selfcheck` | OK | [X78's log](../x78_adv_filter_2026-12-25/selfcheck.log) |

**UNVERIFIED:** anything on the card at this commit. The grooming hold on `rb_q5n_` was released in November; these files are safe because this record names them, and no one should thin those runs before the look.
