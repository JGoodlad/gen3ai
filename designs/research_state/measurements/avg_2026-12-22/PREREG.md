# AVG — does averaging a swap lineage's last three checkpoints beat its final on unfamiliar teams: PRE-REGISTRATION (2026-12-21)

**Tier: FULL. Status: REGISTERED by this file's landing commit, BLIND: before any game that counts.** No averaged
file has played a reference. Nothing below changes after the first counted game except by a dated amendment written
before the game it governs. Nothing is trained by this unit.

**What licenses it.** Candidate 1 of the research-programme review
[`reviews/next_card_2026-12-22.md`](../../reviews/next_card_2026-12-22.md) (its §2.1, §4, §5 item 1, §8). The
orchestrator (session gen3ai-42) dispatched it to agent `avg` with the outcomes of §5 fixed.

**Words.**

| code | meaning |
|---|---|
| the swap | the recipe that replaced the entropy bonus with a pull toward a trailing copy of the policy; its three sibling lineages (seeds 7371, 7372, 7373) are the strongest line against Kakuna |
| a final (`fin`) | X74's round-4 final of a lineage at 460M steps, nominated to the owner and not adopted |
| an average (`avg`) | the tensor-by-tensor mean of the same lineage's 440M, 450M and 460M checkpoints |
| U | the three registered panels of teams we never trained on: `forum72`, `heldout72_hpfix`, `p72`; 72 teams each |
| the cross | G1's fixed-reference cross: a file against seven frozen references on U, both sides piloting the panel's teams, 500 mirrored pairs (1,000 games) a cell |
| H | a file's score on the cross: the mean of its 21 cells, in in-house pp (percentage points of win rate); one is worth about 0.545 pp against Kakuna |
| Kakuna | Metamon's strongest public model, the goal opponent |
| COOL | the review's candidate 2: the finals + 20M steps with the learning rate decayed to near zero |

---

## 0. One screen

| | |
|---|---|
| question | Does the average of each lineage's 440M, 450M and 460M weights beat that lineage's 460M final on unfamiliar teams? |
| the deciding arm | three averages against three finals, paired by lineage, both played fresh |
| meter | the cross on U: 6 files × 7 references × 3 panels × 1,000 games = **126,000 games** |
| statistic | D = the mean of the three paired leads, 90 % interval from game noise, widened when the pairs spread more (§5) |
| outcomes | `AHEAD` / `NOT-SEPARATED` / `BEHIND`, and **`COOL-LICENSED`** iff `AHEAD` or D ≥ +0.3 in-house pp, else `COOL-NOT-LICENSED` |
| reach | half-width 0.42 pp; a true lead of +0.65 pp reads `AHEAD` 73 times in 100, +1.0 pp 96 (§5.4) |
| venue | the CPU, both arms: the card is faulted (§6) |
| what `AHEAD` buys | a Kakuna read, as a separate unit. It is not started here |

**What it tests.** The review found the swap line's updates almost all gradient noise since about 300M. If the policy
is circling a good point, the centre of the circle should play better than a point on it. The average is the cheapest
way to stand at the centre; COOL (smaller steps) is the next cheapest, and this read decides whether COOL runs.

---

## 1. What was looked at before this file landed

- **Known, and not blind: the finals' level.** G1 played these three files on this cross on the card (H = 53.04, 53.80
  and 54.09), and the three lineages' 440M finals (54.12, 53.16 and 54.23). The finals are played FRESH here, on the
  CPU, and no banked cell is reused. One consequence for the reader: lineage 7371's final sits 1.1 pp under its own
  440M file, where game noise alone gives a difference an SD of 0.45. §5.3 says what that means for D.
- **Seen for the averages:** how they act on stored positions (§3), no game against a reference. The rehearsal (§7)
  played each average four games against a copy of a 460M checkpoint and recorded them outside the counted ledger;
  their scores were not read.
- **Not opened:** any result of H1 or H2.

## 2. The files

**The averages** ([`make_averages.py`](make_averages.py) `build`; full record [`averages.json`](averages.json)). They
live under `/home/goodlad/gen3ai_archive/avg_2026-12-22/averages/`; nothing was written under `models/`.

| lineage | source checkpoints (`models/rb_x74_swapdose_s737N/checkpoints/checkpoint_<step>_steps.zip`) | the average's sha256 |
|---|---|---|
| 7371 | 440000152: `fe29117df8313a584cf0c043f8acea70a46744d81690a640790ecb2930c647cc`<br>450000200: `2d785b89b0ce0082cd04ebe9b6c559dc07f23ef72611f1095273b6a4e36f4831`<br>460000234: `9690a74965be44a01e7ffc869eb0ad745ce01b4281291db611e7102dcab1f56f` | `c545a58cb050fc4f6cc26b1a96dd3dfefb0b772971bf47fd0b0d98243d27904e` |
| 7372 | 440000181: `803b9199c53bc167a66c5f5198646fdc6bb81ca4adfddf67316b22739c44c154`<br>450000136: `608ab9d005743af561a4e036af851f84870cad755d3c9b9e9242425d9a31a0e4`<br>460000212: `6e2442f9a6d1fea7788f6b48707e4d740a415547c8613d0fcd68695e58167fb7` | `3f0daf4e9a174c21c1fd4875445e058697c7990f9bc08d63e572b4e596f760f2` |
| 7373 | 440000099: `1b8e66e1f7601257781ad8d538bebe8a8a950fa94763c7b855b50aee0bb9cd8f`<br>450000180: `bf7277b766f7e48ed45281ee1bc0475371f565dfd4f8eaa725980da74d9a8e22`<br>460000012: `5ec91c4b5f0fb9ce0fbed617453f112e9a3b786aff4fdd29eff80d94bb591950` | `ff98df5e1c73387409b5cfba624d6521fbc73b52d665829e384e195e08c1d31f` |

**The finals** are G1's 460M rows at G1's sha256 (`8638213219…`, `f9ca2dd0cb…`, `e1f7ba5c61…`), the archive copies
under `gen3ai_archive/x74_swap_dose/finals/r4/`. **The references** are G1's seven, entry for entry. All thirteen are
in [`files.json`](files.json).

**The third source is the 460M checkpoint, not the final.** They are different files of the same line, 62,000 to
88,000 steps apart (less than one update). The three sources are thus the trainer's own 10M nodes, as in the review's
check. No file is in both arms.

**What the average does to each kind of tensor** (1,113 a file):

| kind | count | rule |
|---|---:|---|
| floating-point weights and biases, LayerNorm's included | 806 | the mean, computed in float64, rounded once to float32; all 806 differ between the sources |
| the exploration ensembles and random-network-distillation twins (`ridealong.*`), with ALL the running normalisation state in the file (observation and error means, variances, counts) | 304 | copied from the 460M checkpoint. No forward that picks a move reads them (§3 proves it), and a running mean belongs with the network it normalises |
| non-float lookup tables outside those | 3 | must be identical in the three sources, and are; copied |
| non-float or running state that differs, outside `ridealong.*` | 0 | would be refused |

The optimiser state and the training record inside the zip stay the 460M checkpoint's. An average is a file to play,
never one to resume.

## 3. Proof that averaging does what it says (no game; [`output_probe_at_pin.py`](output_probe_at_pin.py), [`output_probe.log`](output_probe.log))

At the read pin `15136b61`, through the play tool's own strict loader, on 1,920 stored positions of training games (640 a
lineage):

- **(a) Three copies of one file reproduce it EXACTLY.** Averaging the 460M checkpoint of lineage 7371 with itself gives
  every tensor bit for bit, and on every position the same logits and values bit for bit. No bound is needed.
- **(b) The averages load and act.** Each averaged tensor equals an independent numpy mean to within half a float32
  rounding step; outputs are finite; the chosen move is legal at every position; zeroing `ridealong.*` changes no
  output bit.
- `python -m main.refcal.cross load-check --registration avg3`: all 13 files load at the pin.
- **REPORTED, decides nothing:** an average picks the move its three sources would pick by joint vote at 87 to 88 % of
  positions; a single source does at 83 to 87 %. Its entropy is a single source's. This repeats the review's check.

## 4. The cross

`python -m main.refcal.cross --registration avg3` (`designs/tools/refcal_tools.md`): six rows (`fin_s7371`–`s7373`,
`avg_s7371`–`s7373`) against the seven references, 42 cells a panel, three panels, no pool leg. The protocol is G1's:
pin `15136b61634b667bb9da5ccc6647ff9265238829` from the clean checkout
`/home/goodlad/dev/gen3ai-reads/x72_kakuna_15136b61`, both sides greedy, 500 mirrored pairs a cell, schedule seed 0. Its
own ledger root: `/home/goodlad/gen3ai_archive/avg_2026-12-22/_ledger`. **One look a leg**: no top-up, no replay.

**The review's two REPORTED-only arms (a six-checkpoint average, and an average across the three siblings) are NOT
registered.** They would add about two thirds to the play and decide nothing.

## 5. The rule ([`avg_rule.py`](avg_rule.py); [`selfcheck.log`](selfcheck.log), [`power.log`](power.log))

### 5.1 The statistic and the outcomes

    d_N = H[avg_s737N] − H[fin_s737N]          D = (d_1 + d_2 + d_3) / 3
    V_GAME = the six files' own game-noise variance of H (each cell's five-way pair counts), summed / 9
    V = max(s² / 3, V_GAME),  s² the sample variance of the three d_N (2 df)
    interval = D ∓ 1.645 √V   (90 %)

| class | when |
|---|---|
| **`AHEAD`** | the lower end is above 0 |
| `NOT-SEPARATED` | the interval holds 0, or an end lies within 0.005 pp of 0 |
| `BEHIND` | the upper end is below 0 |
| `INCONCLUSIVE` | a leg missing or not the registered one, two legs under one regime, or two venues. It licenses nothing |

**`COOL-LICENSED`** iff `AHEAD`, or D ≥ +0.3 pp (a D within 0.005 pp of +0.3 does not pass on the point).
Otherwise **`COOL-NOT-LICENSED`**.

### 5.2 The variance, and the ruling on it (made before any game)

Agent `avg` asked, on 2026-12-21: *"The cross's registered rule (G3, H1) uses a variance floor of 2 x 0.5^2 / 3 for
training luck between two forks, plus game noise. Its 90 % half-width is about 0.79 in-house pp. The review computes
AVG's power with that luck term dropped, because nothing is trained here. The half-width is then about 0.43 pp, still
widened to s^2/3 if the three pairs spread more. […] Reply "literal" or "no luck term"."*

The orchestrator ruled: *"'no luck term'. My brief's 'the cross's registered rule' was imprecise; this replaces it. AHEAD
is decided on the 90 % interval from game noise alone, widened to s^2/3 when the three pairs spread more than game noise
explains (the review's version). Reason: the luck floor in G3 and H1 stands for the random outcome of training a fork,
and nothing is trained here; an average is a fixed function of files we already hold."*

**H1's wider interval is REPORTED beside it and decides nothing.** If the two disagree (`AHEAD` here, holding zero under
H1's rule), the record says so in its headline (the rule prints `WIDER-RULE-DISAGREES`).

### 5.3 Scope: what `AHEAD` would and would not say

It would say that these three averages beat these three finals. It would not say that averaging helps in general. A
final is one snapshot of a moving line, so part of any lead could be that snapshot's bad luck, and three pairs estimate
that only weakly. §1's figures make this concrete: lineage 7371's final already reads low beside its own 440M file.

### 5.4 Reach (50,000 simulated reads a row; 0.315 pp of game noise a file)

| spread of the true lead between lineages | true D: 0 | +0.3 | +0.5 | +0.65 | +1.0 |
|---|---:|---:|---:|---:|---:|
| none: P(`AHEAD`) / P(`COOL-LICENSED`) | 0.04 / 0.12 | 0.25 / 0.49 | 0.53 / 0.78 | 0.73 / 0.91 | 0.96 / 1.00 |
| SD 0.3 pp | 0.06 / 0.16 | 0.25 / 0.49 | 0.47 / 0.74 | 0.64 / 0.87 | 0.91 / 0.99 |
| SD 0.6 pp | 0.09 / 0.24 | 0.23 / 0.50 | 0.37 / 0.67 | 0.49 / 0.79 | 0.74 / 0.95 |

So the licence is lenient by design: averaging that does nothing still licenses COOL about one time in eight. The
review's GUESS is +0.6 pp (−0.4, +1.8).

**REPORTED, never deciding:** H1's interval; the Student-t interval on 2 df; D on each panel; each d_N and H; D times
G1's slope.

### 5.5 What each outcome licenses

- **`AHEAD`:** a Kakuna read of the averages, registered as a separate unit. Nothing is adopted; `baselines.json` does
  not move; averaging does not enter the recipe on this read alone.
- **`COOL-LICENSED`:** COOL may be registered on these lineages, whatever H1's gate says. This needs H1's Amendment 1,
  which lands in this file's commit.
- **`COOL-NOT-LICENSED`:** COOL and the review's BATCH-LONG are not run on this evidence, and H1's own `NOT-AHEAD`
  consequence stands in full.

## 6. Venue, order, blinding

- **The CPU, for every cell of both arms.** The card is faulted and waits for the owner's reboot. If the card is healthy
  and the orchestrator grants a lease BEFORE the first counted game, the three legs are played on the card instead.
  Venues are never mixed: the tool refuses to finish a leg on another device and the rule refuses two venues.
- [`run_legs.sh`](run_legs.sh): the legs in the order `forum72`, `heldout72_hpfix`, `p72`, one engine at a time with three threads,
  nice 19, on the agent cores, under the 24 GB cap. A cell is one durable unit: a stop or a reboot loses at most the cells in play, and
  the same command resumes. A leg is never read short.
- **In the CPU lane** (`utils.cpu_lane`, `e0eefa2b8`): `mem_cap.sh` starts each play so that the kernel refuses it the
  NVIDIA driver, because the games may still run when training resumes. It changes no game setting: seven rehearsal
  cells played outside and inside the lane gave the same game digests (§7).
- **When a training launch comes** the run keeps to one engine, the normal agent share. A second engine (`LANES=2`) is
  allowed only while nothing trains; it changes no game.
- **Blind until the last leg is counted.** `run_legs.sh` writes only starts and exit codes to its status file; a leg's own
  output (which ends in a grand mean) and its report stay unread. Any log read before that passes
  `grep -v -i -E 'won|win|loss|eval|pool'`. Then `avg_rule.py decide` runs ONCE.

**Cost:** about 14 h if the agent cores are free: one engine measured 2.52 games a second at its best, and 0.4 to 1.7 beside two
other agents' test suites (§7). Two engines beside those suites played 1.0 to 1.4 together. No GPU. Disk: under 0.3 GB.

## 7. Rehearsal: seeds and ledger roots that cannot meet a counted leg

G1's rehearsal shared the counted ledger and blocked a leg (its Amendment 1). A seed block here is keyed by the two
files' sha256, the panel's regime and the schedule seed. The rehearsal used its own ledger roots under
`avg_2026-12-22/rehearsal/`, schedule seeds 990001 and 990002 where the counted seed is 0, and pairs of files that no
counted cell holds (G3's row was played at seed 0, against files whose sha256 pairs are not here either). The registration's own rehearsal mode was therefore NOT run: it would replay the first two pairs of
`fin_s7371`'s cells. What ran ([`rehearsal.log`](rehearsal.log)):

| what | result |
|---|---|
| `load-check --registration avg3` | exit 0: 13 files load at the pin |
| `drive` end to end on the CPU, on G3's registration (its own rehearsal row, 2 pairs a cell, 7 cells) | exit 0 |
| the same seven cells again inside the CPU lane, in a fresh root | exit 0; all seven game digests equal the first run's; no open NVIDIA device was seen in a sample every 2 s |
| each average against the three-copies file, 2 pairs | exit 0: all three act in real games |
| the three-copies file against six references, 250 pairs each (the rate) | exit 0; memory peak 0.96 GB |
| SIGKILL of a play in the middle of its second cell, then the same command | exit 0: the recorded cell was skipped and the lost one played whole |

## 8. UNVERIFIED, and hazards

1. That the cross's slope to Kakuna holds for averaged networks: G1 fitted it on trained files. A Kakuna read is the
   check.
2. That the CPU and the card give the same H. Both arms share the venue, so a venue effect common to the arms cancels in
   D; the levels are not compared with G1's.
3. The average is of three equally spaced points. Another count, spacing or weighting is another experiment.
4. Two of the seven references' families carry their own registrations' notes (G1's §3); they are the same columns for
   both arms.
5. After a reboot a cell that was in play is free at once if its process number is unused, otherwise after its claim
   expires; the resume then waits, it does not fail.

## 9. The registration's record

Beside this file: `make_averages.py`, `averages.json`, `files.json`, `build.log`, `output_probe_at_pin.py` and its log,
`avg_rule.py` with its test and logs, `run_legs.sh`, `rehearsal.log`. The registration entry `avg3` is in
`src/main/refcal/spec.py`. Registered by agent `avg` on the orchestrator's delegation. Amendments: none.

## 10. The result (2026-12-22; §0 to §9 are as registered)

**`NOT-SEPARATED`, `COOL-LICENSED`.** D = **+0.52 in-house pp [−0.28, +1.33]** (90 %), run once on the three complete legs
([`record/decide.json`](record/decide.json); 126 cells, 126,000 games, every cell whole, one venue).

| lineage | final | average | lead |
|---|---:|---:|---:|
| 7371 | 53.03 | 53.58 | +0.54 |
| 7372 | 53.80 | 55.16 | +1.36 |
| 7373 | 54.09 | 53.76 | −0.33 |

- **No lead is shown.** The three pairs spread more than game noise explains, so the registered widening ran
  (`SAMPLE-WIDER`): half-width 0.80 pp, not the 0.42 planned. H1's interval is the same one here, so the two rules agree.
- **COOL is licensed on the point alone** (+0.52 against the bar of +0.3). The licence rests on lineage 7372: the other two
  pairs average +0.10. At the standard error this read had, averaging that does nothing would pass the bar about 27 times in
  100, not the 12 of §5.4.
- **No Kakuna read** is licensed.
- REPORTED: by panel, `forum72` +0.29, `heldout72_hpfix` +0.70, `p72` +0.59; Student-t on 2 df [−0.90, +1.95]; at G1's slope
  about +0.29 Kakuna pp. Game noise alone would have given [+0.10, +0.95]; it is not the registered interval.

**A correction to §1.** §1 says the finals "are played FRESH here" and that no banked cell is reused. In substance that was
wrong. A game's seed follows from the two files' sha256, the panel and the schedule seed, which is 0 in G1's read and here,
so the finals' 63 cells REPLAYED G1's games: 60 have identical pair counts, the other three differ by 0.1 pp, and every
final's H equals G1's to 0.01 pp. So the control arm was known, to the game, before the registration; only the averages were
blind. The rule, the bar and the files do not depend on the finals' scores, and no number changes. But a lucky or unlucky
draw in G1's cells for these finals sits unchanged in D. The one gain: the CPU and the card give the same H (§8 item 2).

**What ran otherwise than §6 says.** A second engine, on the orchestrator's yes, played `p72` and the last 20 cells of
`heldout72_hpfix` on the trainer cores while nothing trained (scripts in [`record/`](record/)). It shared the ledger, whose claims refuse a
cell twice; the ledger holds 126 rows for 126 cells. The run was never stopped or resumed. It took 8.0 h of wall time.
