# G1 REF-CAL — does a fixed-reference in-house cross on unfamiliar teams track the banked Kakuna reads, and what does the two-tier plateau test say about the swap line: PRE-REGISTRATION (2026-12-19)

**Status: REGISTERED 2026-12-19, blind: before any game of either step.** No in-house game on a U panel between a
calibrated file and a reference has been played, and no Tier-1 or Tier-2 row exists for the swap runs (§2). NOTHING
IS LAUNCHED by this file: every game of either step, on the CPU or the card, waits for the orchestrator's GO to
one leased agent, and that GO waits for the X14 pilot's runs to end (its `SCREEN.md` §3: no read game while a run
is live). Nothing below changes after the first game of a step except by a dated amendment written before the
game it governs.

**What licenses it.** The research-programme review of 2026-12-19
([`reviews/next_card_2026-12-19.md`](../../reviews/next_card_2026-12-19.md), `7610d92c9`) ranks it first (its G1),
and the orchestrator dispatched this registration with the frame "the nominated finals" (X74's round-4 finals at
460M, not adopted).

**The question, in two independent steps.**

- **(a) TIER 2.** X72, X74 and X76 stopped three times at `NOT-AT-PLATEAU-AT-CAP` on a predecessor cross alone. What
  does the two-tier plateau test of record (`designs/endstate/design_evaluation.md` §8.3) say about the same
  lineages from 390M to 620M: `TRANSITIVE_IMPROVEMENT`, `TREADMILL`, `TRUE_PLATEAU`, or `CONTINUE`?
- **(b) THE CALIBRATION.** Across the 47 files whose Kakuna rate on unfamiliar teams is banked, does a file's score
  against a FROZEN set of seven reference files, both sides piloting the same unfamiliar panels, move with its
  Kakuna rate? If it does, a cross that costs minutes may gate a Kakuna read that costs days.

**The tier is FULL** (`../../README.md` § Registration tiers). Step (b)'s class decides whether any in-house number
may gate a goal-meter read on the next card (the review's G3 is run only on `TRACKS`), and `DOES-NOT-TRACK` is
itself a finding the ledger will quote. That fails eligibility tests 2 and 3 of a light screen.

**Words.**

| code | meaning |
|---|---|
| Kakuna | Metamon's strongest public model; the goal meter is our win rate against it |
| U | the three registered panels of teams we never trained on: `forum72` (F, human forum teams), `heldout72_hpfix` (H, replay-derived), `p72` (P, procedural). 72 teams each |
| pool | the players' own evaluation team builder (the training pool): every banked in-house cross of these lineages used it |
| P\* | `rb_x26_s2601` at 280,000,170 steps, the plateau checkpoint every file here but BOUNDARY-1's descends from |
| C0 | `rb_x35_c0_s3501`–`s3508`: P\* + 20M at the unchanged recipe (an entropy bonus) |
| the swap | `--ent-coef 0 --magnet-kl-coef 0.05`: the entropy bonus replaced by a pull toward a trailing copy of the policy. The swap line is three sibling lineages (`swap1`–`swap3`: seeds 7321 → 7341 → 7371 → 7381 and the two beside them), 300M to 620M |
| B1 | BOUNDARY-1's three from-scratch control lineages (`rb_b1c_s5101`, `s5102`, `s5110`), 200M to 350M |
| X67 / X70 | two earlier screens on P\* + 20M forks: X67 at a quarter of the entropy bonus (`--ent-coef 0.0125`), X70 with no bonus and no magnet. Their seven finals are the reference set |
| predecessor cross | a lineage's newest files against its own files of 20M to 40M earlier: the stop rule of X72, X74 and X76 |
| fixed-reference cross | files against a frozen set that never changes from look to look: this registration's meter |
| Tier 1 / Tier 2 | the plateau test's two tiers: Tier 1 a sequential test of the newest node against the node 50M back (`python -m main.plateau`); Tier 2 the cycle monitor plus a frozen outside panel (`python -m main.cycle_monitor`) |
| file-read | one file's Kakuna rate in one banked read. A file read twice is two file-reads |
| pp | percentage points of win rate |

---

## 0. One screen

| | step (a): Tier 2 | step (b): the calibration |
|---|---|---|
| lever | none: a meter | none: a meter |
| files | the three lineages' own 10M checkpoints in X74's and X76's run dirs, 390M to 620M (24 nodes each) | 47 calibrated files × 7 references ([`files.json`](files.json), every sha256) |
| games | Tier 1 then the cycle monitor, as built; the outside panel `outside_v2` only where it can change the signature | 3 U legs × 329 cells × 500 mirrored pairs = 987,000 games; a pool leg of 329,000 beside |
| code | this registration's landing commit, one checkout | the play pin `15136b61` (the Kakuna reads' pin) |
| decides | the line's two-tier status; whether the review's G2 has a case | `TRACKS` / `DOES-NOT-TRACK` / `UNRESOLVED`; whether the review's G3 gate opens |
| price | ≈ 4–9 GPU-h, its rate on the card UNVERIFIED; hard stop 9 | ≈ 5.1–6.2 GPU-h for U, ≈ 1.7–2.1 for the pool leg |

The two steps share no input and neither rule reads the other's output, so their order on the card is the
orchestrator's. **The price is ≈ 11–17 GPU-h for everything, not the review's ≈ 5–8** (§9 says why). The three U
legs alone, ≈ 5–6 GPU-h, are the part that decides the next card's meter.

---

## 1. Why, and what it can and cannot say

- **The predecessor cross read `GAIN` through two flat lines.** X75: Kakuna +0.04 pp per 100M [−1.11, +1.18]; X76:
  +0.34 pp per 80M [−0.27, +0.94] (both 90 %), with a `GAIN` at every in-house look. Against fixed old references,
  on pool teams, the swap line has read flat since 380M in the same records (the review's §1.2).
- **A three-fork Kakuna read resolves ±1.9 pp**, and every remaining lever has read +1 to +2.5 pp. Read one at a
  time on Kakuna, levers will mostly read UNDECIDED. A validated fast proxy is one of three ways out.
- **Two cells were never read**: any swap file in-house on unfamiliar teams, and Tier 2 on these lineages.

**It cannot say** that a proxy which tracks here will track a new lever: the calibration files include the ones
whose divergence prompted the review, so `TRACKS` is an in-sample fit on three swap lineages. The review's G2 and
G3 must register their own two-meter reads as its out-of-sample test. It supports no goal claim: Kakuna decides
adoption, under every class.

---

## 2. What was looked at before this file landed

- **Read, as inputs:** the four committed Kakuna records (`x72`, `x74`, `x75`, `x76`: `record/kakuna_read.json`), each
  file's rates and per-team counts; the banked POOL crosses of these families (CE-3d, X67, X70, X72, X74, X75 and
  X76 end crosses), which set the expected scale of an in-house difference; the tools' code. No read state was
  opened.
- **Not played, by anyone, as far as the records show:** an in-house game on a U panel between a calibrated file and
  an X67 or X70 final. The families `refcal_*` do not exist in the archive ledger. **UNVERIFIED:** that no other
  family holds a U-panel cell of these pairs (the ledger was searched by family name, not row by row).
- **Tier 2:** an inventory found no `monitor_row`, `cycle_flag` or outside-panel row for any run, and no Tier-1 row
  for a swap run, by `grep` over the archive ledger. **UNVERIFIED** for compressed shards.
- **One rehearsal played games:** the monitor's tool path on ONE check of X72's nodes (320M against 310M, 1,000
  games on the CPU into a scratch ledger; exit 0, the row played, decided and read by `status`). Those nodes are
  not step (a)'s, so it is not a look. A first attempt was started on X74's 400M and 390M nodes, which step (a)
  now includes: it was stopped while its first batches played, and its log and ledger were deleted unread.
- **FINDING:** both overlapped the live X14 pilot run `rb_x14p_off_s1401`, whose screen forbids a read game beside
  it (about 01:55 to 02:22 PST on 2026-12-19, CPU only, nice 19 on the agent cores). Reported to the orchestrator
  at once; whether the pilot's wall-clock comparison is touched is its registration's to say.
- **Not rehearsed:** the cross tool end to end. Its CPU rehearsal was cancelled before any game for the same
  rule; it is §12's first step after the GO.

---

## 3. The files ([`files.json`](files.json), written by [`make_files.py`](make_files.py))

**47 calibrated files, 59 file-reads.** Every file that has a Kakuna rate on U in one of the four reads, which share
one read pin (`15136b61`), one regime (`5840e458780b1586`) and one engine. `make_files.py` takes each sha256 from
the read's own record, checks it against the archive copy's `finals.json` where one exists, and re-hashes the file
on disk; all 47 agree (2026-12-19).

| family | files | doses | Kakuna reads |
|---|---:|---|---|
| C0 | 8 | 300M | x72 (`c0`) |
| swap | 27 | 300M, 320M, 340M, 360M, 380M, 440M, 460M, 600M, 620M (three lineages each) | x72 (`s0`, `plat`), x74 (`d0`–`d4`, `end`), x75 (`nom`), x76 (`lo1`, `lo2`, `hi1`, `hi2`) |
| B1 | 12 | 200M, 250M, 300M, 350M (three lineages each) | x75 (`d200`–`d350`) |

P\* is not calibrated: its Kakuna rate is in none of the four records and it shares deals with no other file.
[`kakuna_side.log`](kakuna_side.log) lists the 59 file-reads as the rule reads them.

**7 reference files, frozen.** X67's three finals and X70's four, at 300M (`files.json`, each sha256 from its own
committed cross plan, re-hashed). Why these:

- they are in no calibrated arm and are no file's ancestor (all seven fork P\* at 280M, as C0 and the swap do);
- two recipes, neither the calibrated ones, so a file is not scored against its own recipe's habits;
- they sit at the plateau's level: banked on pool teams, X67 leads C0 by +1.97 pp [+1.35, +2.59] and X70 by
  +3.00 pp [+2.48, +3.51], and the 300M swap finals lead X67 by +1.01 pp [−0.12, +2.13] and X70 by +0.73 pp
  [+0.22, +1.23] (ledger 2026-11-11, 2026-11-12, 2026-11-22; quoted, not re-derived). A calibrated file should
  score between about 45 % and 58 % against them, far from any ceiling.

Rejected: X35's reference population R (four of its seven members are ancestors of P\*, and C0 already scores
57 % against it) and `outside_v2` (P\* scores about 71 % against a member).

**A limit that follows.** The references are P\*'s family; B1 is not. A B1 file meets strangers where a swap file
meets cousins, so differences BETWEEN families carry a relatedness term Kakuna does not have. The deciding slope
is therefore taken inside the swap family, and B1 enters through one call on its own dose trend (§6).

**They all load at one pin.** The play tool's own resolver, record checks and strict loader at `15136b61`, on the
CPU, loaded all 54 files ([`load_check_15136b61.log`](load_check_15136b61.log)). The three U panels pack whole
there (72 of 72 each; team sets `ts:61b475d436a91eb8`, `ts:422f00c902a2789f`, `ts:2aa09a83c393d494`).

---

## 4. Step (a): Tier 2 as built, from 390M to 620M

**What runs.** For each of the three lineages, in the order `rb_x76_swapdose_s7381`, `s7382`, `s7383`, each with
its X74 parent run as `--lineage-run`: Tier 1 (`python -m main.plateau tick`), then the cycle monitor
(`python -m main.cycle_monitor tick`), then the two status reads. No flag changes a rule: every bar is the tool's
registered one.

- **Nodes:** the two run dirs' own periodic checkpoints, the first in each [k·10M, k·10M + 0.5M): 390M to 460M in
  X74's, 470M to 620M in X76's, 24 nodes a lineage, all on disk. **These are not the calibrated finals** (the 620M
  node is `checkpoint_620000023`; the calibrated final is at 620,089,588 steps).
- **Why X74's nodes are in.** The monitor plays the newest node against the nodes 1 to 8 checks back and then 16,
  32 and 64 back. Its lag-curve signal compares adjacent lags. The pattern the review describes sits between 80M
  and 160M (X76's four 40M looks sum to +8.13 pp over a dose whose direct cross reads +4.06), so the 16-back edge
  must exist: with X74's nodes every check from 550M has it, and the 620M check's is the 460M node. X72's and
  CE-3d's nodes (the 32-back edge, from 610M only) are left out: they would add 92 edges a lineage for two checks.
- **Tier 1:** the newest node against the node 50M back, checks 440M to 620M (19): a sequential test of 50 %
  against 52 %, α = β = 0.05, 40-pair batches, at most 6,000 pairs. `GAIN` / `FLAT` / `UNDECIDED`.
- **The monitor:** 23 checks (400M to 620M), 500 mirrored pairs an edge in 50-pair batches, 164 edges a lineage; a
  `SUSPECTED` check plays 500 more pairs on at most three edges. `NONE` / `SUSPECTED` / `CONFIRMED` /
  `INCONCLUSIVE`; a flag counts only when its size on the last eight checks' nodes is `MATERIAL` against the
  1.7 pp bar.
- **The panel, only where it can change the signature.** `outside_v2` (six frozen 15M finals; 500 pairs a member a
  node, 1,000 at a candidate plateau) enters the signature in one case: Tier 1 `FLAT` and the counted monitor
  `NONE` at two consecutive checks, where it separates `TRUE_PLATEAU` from `PLATEAU_BUT_PANEL`. So the first tick
  is played WITHOUT `--panel`; a lineage whose status then reads `PLATEAU_BUT_PANEL` is ticked again with
  `--panel outside_v2` and re-read. Under every other status the panel is not played: it would cost about 144,000
  games a lineage, and its known limit is that swap files may sit at its band edge, where it reads `UNDECIDED`.
- **Teams, play:** pool teams, greedy both sides, as every Tier-1 and monitor row of record.
- **Code:** ONE detached checkout at this registration's landing commit, built with its Rust core, for every tick
  of all three lineages. The play tool at this registration's tree loads the X76 nodes and the panel members
  (checked on the CPU at the registration: three nodes, two members).

**The signature** is `agents.training.plateau_t2.signature`'s, at the newest check that has both tiers:

| code's class | rule as coded |
|---|---|
| `TREADMILL` | the monitor `CONFIRMED` and its size `MATERIAL` |
| `TRANSITIVE_IMPROVEMENT` | Tier 1 `GAIN` and the counted monitor `NONE` |
| `TRUE_PLATEAU` | Tier 1 `FLAT`, counted `NONE` and the panel `FLAT`, at two consecutive checks |
| `PLATEAU_BUT_PANEL` | as `TRUE_PLATEAU` but the panel not `FLAT` or not played |
| `CONTINUE` | anything else |

**What is reported.** Per lineage: the signature at the 620M check; for every check from 520M, Tier 1's verdict,
the monitor's raw and counted verdict, the size with its interval against the bar, and the panel's verdict (the
tools' own status output, saved whole). For the line:

    LINE = the signature at 620M shared by at least two of the three lineages;  MIXED when no two agree;
           NOT-READ while fewer than two lineages hold a 620M signature.

**What it licenses.**

- `LINE = TRANSITIVE_IMPROVEMENT`: the review's reading of its §1.2 is wrong on the design's own instrument. The
  review's G2 (a frozen cross-family opponent mix) has no case and is not registered on it.
- Any other `LINE`, `MIXED` included: G2 may be registered. `TREADMILL` confirms its premise; the others neither
  confirm nor refute it, and G2's registration must say which it stands on. `NOT-READ` licenses nothing.
- Whatever it reads: from now on a continuation's registration carries Tier 2 in its stop rule; three
  `NOT-AT-PLATEAU-AT-CAP` labels are restated in the two-tier vocabulary by the ledger entry of this read.
- It moves no baseline and reopens no dose line: X76's `DOSE-BELOW-BAR` stands on Kakuna grounds.

**Not registered here:** Tier 2 on B1's lineages (their Tier-1 rows are keyed on runs whose nodes start at 10M:
316 edges a lineage; the orchestrator's brief names the swap lines), and the swap line's nodes below 390M.

---

## 5. Step (b): the cross

**Four legs, one cross each** (`python -m main.refcal.cross`): `forum72`, `heldout72_hpfix`, `p72`, and `pool`.

- **Cells:** every calibrated file (the row, the measured side) against every reference (the column): 47 × 7 = 329
  cells a leg, 500 mirrored pairs a cell (1,000 games), 329,000 games a leg.
- **Teams:** on a U leg both sides draw from the leg's registered panel (`--panel`; a uniform draw a side, the
  mirror hands the two teams over). On the pool leg, the players' evaluation team builder, as every banked cross.
- **Protocol:** X70's deciding cross, unchanged: `main.h2h play-many`, both sides greedy, batches of 500 pairs,
  schedule seed 0, `--oracle-reveal-mode off`, purpose `ab`, label `g1_refcal`; family `refcal_<leg>_h2h`, request
  `refcal_<leg>`. A cell's score is wins plus half the draws over the games, from the row's side.
- **The pin:** `15136b61634b667bb9da5ccc6647ff9265238829`, at the clean checkout
  `/home/goodlad/dev/gen3ai-reads/x72_kakuna_15136b61`. **Not the swap line's usual play pin `333a73dd`:**
  `15136b61` is the only pin shown to load all 54 files (B1's are a later config version, served as a second
  architecture in one engine, as X75's end crosses did on the card); it is the pin whose code produced every
  banked Kakuna rate; and it packs the U panels as those reads did. `src/main/h2h`'s non-test files are identical
  at the two pins (`designs/tools/x73_tools.md`).
- **One look a leg.** A work dir that holds `read.json` is finished. No top-up, no replay.
- **The pool leg is REPORTED** (§8) and is played last. The orchestrator may drop it before it starts; a dropped
  leg is reported `NOT-PLAYED` and changes no class.

**Why 500 pairs.** A file's score H averages 21 cells: its game noise is about 0.32 pp, against Kakuna noise of
about 1 pp a file-read, so the banked Kakuna side sets the power. At 250 pairs the power is the same unless the
in-house scale is compressed (a true slope of 2 Kakuna pp per in-house pp: 0.91 against 0.96;
[`power.log`](power.log)). The pool crosses suggest a slope of 0.4 to 1.0; what U does to it is unknown, and 500
pairs buys that margin for ≈ 2.5 GPU-h.

---

## 6. The statistics ([`refcal_rule.py`](refcal_rule.py); self-check [`selfcheck.log`](selfcheck.log))

**The data.** K[f, r] is file f's Kakuna rate on U in read r: the mean of its three panel rates (wins over games,
`b1_kakuna`'s own rate), in pp, from the committed record. H[f] is its in-house score: the unweighted mean of its
21 U cells, in pp. Arm coefficients are read from the Kakuna records, never restated; the rule refuses unless its
own Kakuna contrasts reproduce the records' `psi_pp`.

| name | what it is | the banked Kakuna side |
|---|---|---|
| `b_S` | the least-squares slope of K on H over the 39 swap file-reads, both centred within their read (files that shared Kakuna deals) | |
| `b_pre` | `b_S` without X76's 12 file-reads: the slope learned at ≤ 460M | |
| `b_swap1`–`b_swap3` | `b_S` on one lineage's own file-reads; only the point is read | |
| `c1` | the in-house contrast of X72's `plat_U`: the 380M swap finals minus C0 | +3.33 pp [+1.95, +4.72], `POSITIVE` |
| `c2` | the in-house contrast of X74's `dose_U`: 460M minus 300M | +3.41 pp [+1.41, +5.42], `POSITIVE` |
| `p3`, `d3` | `p3` = `b_pre` × the in-house contrast of X76's `late_U`, in pp per 80M: the Kakuna dose effect the cross PREDICTS for 440–460M → 600–620M. `d3` = the banked Kakuna effect minus `p3` | +0.34 pp per 80M [−0.27, +0.94], `DOSE-BELOW-BAR` at 1.25 |
| `p4`, `d4` | the same for X75's `trend_L1` (B1, 200M → 350M) with `b_S`, in pp per 100M | +0.04 pp per 100M [−1.11, +1.18], `DOSE-BELOW-BAR` at 1.2 |

**Why predicted effects, not signs, for the two flat calls.** In-house pp are not Kakuna pp, and the cross is far
more precise than a Kakuna read: a real +0.5 pp Kakuna gain would read as a resolved in-house gain and fail a bare
"not positive" call for being right. Any later use of the cross converts by the slope, so the calibration replays
exactly that: it asks whether the converted prediction lands under the bar X75 and X76 registered, and whether it
contradicts the games Kakuna played. `p3` uses the slope fitted without X76 so that the late call is predicted, not
fitted.

**The intervals.** One bootstrap, 10,000 draws at seed 20261219, the 47 files fixed. Kakuna side: per read and
panel, the teams we pilot resampled with replacement, one resample shared by every file of the read
(`b1_kakuna`'s index scheme; shared deals stay shared). In-house side: each cell's 500 pairs redrawn from its own
five-way pair counts. Conditions read the 90 % percentile interval; a contradiction needs the 99 % one.

**What the interval claims.** That among THESE files the Kakuna rate rises with the in-house score beyond the noise
of both meters. It does not treat the files as a sample of lineages: three swap lineages give a lineage-clustered
interval two degrees of freedom. The replication across lineages is carried by the three per-lineage slopes
instead.

---

## 7. The classes, and what each licenses

    TRACKS          iff  lo(b_S) > 0  and  lo(b_pre) > 0  and  lo(c1) > 0  and  lo(c2) > 0
                         and  hi(p3) < 1.25 pp per 80M  and  hi(p4) < 1.2 pp per 100M        (90 % ends)
                         and  b_swap1 > 0  and  b_swap2 > 0  and  b_swap3 > 0                (points)
                         and  no contradiction
    DOES-NOT-TRACK  iff  a contradiction at 99 %:  hi(b_S) < 0,  hi(c1) < 0,  hi(c2) < 0,
                         or the interval of d3 or of d4 excludes 0
    UNRESOLVED      otherwise
    INCONCLUSIVE    a U leg is missing, not read, or not the registered leg: no statistic, no class

Rule 8: an end within 0.005 (pp, or slope units) of its threshold is AT-BOUNDARY and can only yield `UNRESOLVED`.
A contradiction beats met conditions. Contradictions sit at 99 % because `DOES-NOT-TRACK` is a finding, and five
tests at 90 % would call a perfect proxy one time in six.

| class | what it licenses |
|---|---|
| `TRACKS` | **G3's gate opens:** a fork lever may be registered with this cross (these seven references, the three U panels, this pin and protocol) as the gate of its Kakuna read, the gate's own rule fixed by that registration. The cross becomes a column of every continuation's stop rule, converted by `b_S` with its interval as recorded here. Never a goal claim, never an adoption: Kakuna decides those. G2 and G3 register their two-meter reads as this result's out-of-sample test |
| `DOES-NOT-TRACK` | **G3's gate stays closed:** no in-house number gates or licenses anything for goal (b). The review's G3 is not run as a fork; lever reads go straight to Kakuna with six or more forks an arm, or a wider panel. The ledger records which contradiction fired: it is a statement about these 47 files |
| `UNRESOLVED` | as `DOES-NOT-TRACK` for every gate; no finding either way |
| `INCONCLUSIVE` | nothing. A leg's look is spent: a re-play needs an amendment that names the cause, before any game |

`TRACKS` does not certify the cross unbiased. A cross that carries true skill plus an in-house-only gain of 1 pp
per 40M of dose reads `TRACKS` about 45 % of the time (§8): its converted prediction stays under the registered
bars. Such a term is common to a lever arm and its matched control, so it cancels in a fork gate; in a stop rule
it is bounded by the bar.

---

## 8. Power, and what is REPORTED

[`power.log`](power.log): `refcal_rule.py power --sims 2000`. Each simulated data set draws the 47 files' true
skill (the banked dose shape: +3.4 pp from 300M to 460M, flat after; C0 and B1 at their banked offsets; a seed
term of 0.34 pp²), adds Kakuna noise drawn from the banked reads' own team bootstrap, and in-house noise of
0.32 pp a file. β is the true slope (Kakuna pp per in-house pp of skill).

| scenario | `TRACKS` | `UNRESOLVED` | `DOES-NOT-TRACK` |
|---|---:|---:|---:|
| a perfect proxy, β = 0.25, 0.5, 1.0 | 0.97 | 0.01 | 0.02 |
| a perfect proxy, β = 2 (in-house scale compressed) | 0.96 | 0.01 | 0.02 |
| a perfect proxy, β = 4 | 0.74 | 0.22 | 0.04 |
| a perfect proxy, a true late effect of +0.34 pp per 80M | 0.98 | 0.00 | 0.02 |
| skill + an in-house-only gain of 1 pp per 40M | 0.45 | 0.04 | 0.52 |
| skill + 2 pp per 40M | 0.13 | 0.09 | 0.78 |
| skill + 4 pp per 40M (the predecessor cross's size) | 0.02 | 0.09 | 0.89 |
| only an in-house gain of 2 pp per 40M, no skill | 0.09 | 0.15 | 0.76 |
| unrelated to Kakuna within a family | 0.05 | 0.55 | 0.39 |
| perfect on the swap line, B1 gaining 2 pp per 50M in-house only | 0.00 | 0.16 | 0.85 |

**Limits of the table.** The scenarios are mine; the Kakuna noise is the files-fixed team noise, the in-house noise
a normal stand-in for the pair redraw; a simulated data set's interval reuses one pool of Kakuna deviations. A
false `TRACKS` near 0.09 against a pure 2 pp treadmill is the rule's weakest cell.

**REPORTED, decides nothing** (`refcal_rule.py decide` writes them beside the class): `b_S` on each U panel alone,
with each read left out, and over all three families; each call's in-house contrast in its own pp; every file's H;
and, from the pool leg, the same slope and contrasts on pool teams and the correlation of the files' pool and U
scores. The pool leg fills the cell the review's §1.5 names (the swap line in-house on familiar against unfamiliar
teams) and says whether U adds anything to a pool cross as a proxy. None of it carries a class.

---

## 9. Cost, stops, and what a timeout is

Rates are the card's banked ones: 67 games/s on one architecture (X76's end crosses), 55–57 with a second
architecture in the engine (X75's), a cold engine 11–16 min, about 1.5 s to swap a cell.

| part | games | GPU-h |
|---|---:|---:|
| (b) three U legs | 987,000 | ≈ 5.1–6.2 |
| (b) the pool leg | 329,000 | ≈ 1.7–2.1 |
| (a) three lineages, no panel | ≈ 0.55–1.2 M | ≈ 4–9, UNVERIFIED |

- **The review priced G1 at ≈ 5–8 GPU-h.** It counted step (b) at 500 pairs a (file, reference) with the three
  panels sharing them, and step (a) as "CPU or a few GPU-h". Three panels are three engines and three sets of
  cells; and step (a) is 164,000 monitor games and between about 20,000 and 228,000 Tier-1 games a lineage (a
  Tier-1 check stops early on a clear `GAIN` and runs to 12,000 games otherwise), on a CPU that plays 0.3–0.4
  games/s beside a live run. A panel tick, if §4's condition calls for one, is about 144,000 games more a lineage
  and is inside the same hard stop.
- **Step (a)'s rate on the card is UNVERIFIED**: its batches are 40 and 50 pairs, and no monitor row has been
  played on a GPU. **Hard stop: 9 GPU-h of lock time for step (a).** At the stop the tick is ended by its process
  group; every played batch and every decided check is kept, and the lineage is `INCOMPLETE`. Finishing it later is
  the orchestrator's cost decision and cannot change a decided check (each check is decided once, oldest first).
- **Step (b) hard stop: 4 GPU-h a leg.** A leg that passes it is ended and resumed by re-running `drive` (recorded
  batches are skipped); it is never read short. **A timeout is never an outcome:** a cell without exactly 500
  completed pairs, a voided pair, a second venue, pin, seed or regime is `INCONCLUSIVE` or a refusal, by the tool.
- **Disk:** the legs write ledger rows and four small reports; no checkpoint is created.
- **No Kakuna game, no training step, no CPU lane.**

---

## 10. Guards, and the defect genres read against this design

- **recorded ≠ effective.** `--panel` is the lever of a U leg, and the panel's content digest is in the regime.
  The reader (`main.refcal.cross read`) makes a leg `INCONCLUSIVE` when its rows carry two regime ids, or a team
  source that is not the leg's registered panel (the pool leg: any panel at all). The rule refuses two legs that
  share a regime id, the pool leg included.
- **composition drift.** One pin for every leg; the rows' commit is checked against it before any cell is pooled.
- **silent-inert.** Every leg writes `shas.json` (the 54 sha256 it planned), `cells.json` and `report.json`.
- **global-random coupling.** A cell's schedule key is a digest of its two files; no leg shares a process with
  another.
- **untested intersections.** A B1 file against a reference is two architectures in one engine WITH `--panel`:
  never yet played. §12's rehearsal (a B1, a C0 and a swap file against the seven references on `forum72`, 2
  pairs a cell) plays exactly that before the first leg; a leg does not start unless it exits 0.
- **the metric's model of the data.** H is a mean of win-rate cells, K a mean of win rates; the slope is fitted
  on win-rate pp on both sides and nothing is treated as a magnitude that is not one.
- **Every file is re-hashed** against `files.json` at each leg's plan, and loaded by the pin's own loader before a
  family is registered.

---

## 11. Tool paths: what exists, what is not built

| piece | state |
|---|---|
| Tier 1, the cycle monitor, the panel rule, `outside_v2` | BUILT (`main.plateau`, `main.cycle_monitor`). The monitor's tool path was rehearsed on the CPU on one check of X72's nodes into a scratch ledger; **on the card it has never run** |
| `main.h2h play-many --cells --panel` at the pin | BUILT; the panel path **has never run on a GPU** (every banked panel cross was a CPU one) |
| the cross driver over the manifest (`python -m main.refcal.cross`: plan, load-check, drive, read) | BUILT with this registration (`designs/tools/refcal_tools.md`), unit-tested against a recorder and a written ledger; its load step ran on all 54 files at the pin. **Not yet run end to end:** §12's rehearsal is first |
| the file manifest and its builder | BUILT (`files.json`, `make_files.py`) |
| the calibration rule, its self-check and power | BUILT (`refcal_rule.py`) |
| a window chain (unattended sequencing, HOLD markers) | **NOT BUILT.** The leased agent runs §12's commands in order and stops on the first non-zero exit |
| the reference set as a registered panel (`plateau_panels.json` or a named baseline) | **NOT BUILT.** `files.json` is its registration; a later user cites it by this folder |
| a step-(a) reader that writes `LINE` | **NOT BUILT.** `LINE` is read off the three status outputs by §4's sentence and written in the ledger entry |
| the gate rule of a fork lever on this cross | **NOT BUILT, deliberately:** it belongs to the registration that uses it (G3's) |
| Tier 2 on B1's lineages; a joint operating-characteristics simulation of the two-tier test | **NOT BUILT / not registered** (§4) |

---

## 12. The commands (the leased agent's; nothing here is launched by this file)

From a checkout at this registration's landing commit, with the GPU lease token in the environment
(`GEN3AI_GPU_LEASE_TOKEN`), `PY` the `gen3ai_torch28` interpreter and `PYTHONPATH` that checkout's `src`:

```bash
REG=designs/research_state/measurements/g1_refcal_2026-12-19
P=/home/goodlad/dev/gen3ai-reads/x72_kakuna_15136b61          # the play pin's checkout
W=/home/goodlad/gen3ai_archive/g1_refcal                       # work dirs and logs
M=/home/goodlad/dev/gen3ai/models

# preconditions (CPU; each must exit 0)
"$PY" $REG/make_files.py --check
"$PY" $REG/refcal_rule.py selfcheck
"$PY" -m main.refcal.cross load-check --pin-dir $P
# the rehearsal of the tool path (CPU, 21 cells x 2 pairs, its own family and request; never a look)
"$PY" -m main.refcal.cross drive --leg forum72 --pin-dir $P --work-dir $W/rehearsal_forum72 --device cpu \
    --rehearsal-pairs 2

# step (b): the three U legs, then the rule, then the REPORTED pool leg
for leg in forum72 heldout72_hpfix p72; do
  "$PY" -m main.refcal.cross drive --leg $leg --pin-dir $P --work-dir $W/leg_$leg --device cuda || break
done
"$PY" $REG/refcal_rule.py decide --legs $W/leg_forum72/report.json $W/leg_heldout72_hpfix/report.json \
    $W/leg_p72/report.json --out $W/verdict.json
"$PY" -m main.refcal.cross drive --leg pool --pin-dir $P --work-dir $W/leg_pool --device cuda
"$PY" $REG/refcal_rule.py decide --legs $W/leg_forum72/report.json $W/leg_heldout72_hpfix/report.json \
    $W/leg_p72/report.json --pool $W/leg_pool/report.json --out $W/verdict_with_pool.json

# step (a): per lineage N = 1, 2, 3; ONE checkout at ONE commit for every tick (record `git rev-parse HEAD`)
mkdir -p $W/tier2
G="scripts/ops/gpu_lock.sh scripts/ops/mem_cap.sh 32"
L="$M/rb_x76_swapdose_s738N --lineage-run $M/rb_x74_swapdose_s737N"
$G "$PY" -m main.plateau tick $L --device cuda
$G "$PY" -m main.cycle_monitor tick $L --device cuda
"$PY" -m main.plateau status $L --json > $W/tier2/status_s738N.json
"$PY" -m main.cycle_monitor status $L --json > $W/tier2/monitor_s738N.json
# ONLY if status_s738N.json's two-tier status is PLATEAU_BUT_PANEL (§4): the panel, then both status reads again,
# each with `--panel outside_v2`, into status_panel_s738N.json and monitor_panel_s738N.json
$G "$PY" -m main.cycle_monitor tick $L --panel outside_v2 --device cuda
```

Step (a) runs from one checkout whose HEAD is this registration's landing commit or a later commit that changes
no file under `src/`; if `main` has moved past that, a detached worktree at the landing commit, bootstrapped with
its Rust build. The commit is recorded before the first tick and every tick of the three lineages uses it.

`drive` wraps the play in `gpu_lock.sh` and `mem_cap.sh 32` itself, registers the family from the pin checkout and
reads once. Its exit codes: 0 read, 3 a file or the plan refused, 4 play failed (re-run resumes), 5 HOLD, 6
INCONCLUSIVE, 7 refused rows. The class of the first `decide` is the registered one; the second adds only the
pool's REPORTED block and must print the same class. `decide` exits 6 on `INCONCLUSIVE`.

**The record.** The four `report.json`, `verdict.json`, `verdict_with_pool.json` and every status file are
copied byte for byte to `record/` in this folder by the commit that ledgers the read.

---

## 13. UNVERIFIED, and hazards

1. The panel path's rate on a GPU, and the monitor's (§9, §11). The first leg's log gives the first; step (a)'s
   first checks give the second.
2. That no U-panel cell of these pairs exists under another family (§2).
3. That the swap line's 10M nodes load and play at this registration's commit on the card (loaded on the CPU).
4. X76's finals were trained under an fp32 trunk and every other file under bf16; the play tool serves all of them
   one way, as X76's own end crosses and its Kakuna read did.
5. The venue's effect on a cell (card against CPU) is `STATUS.md`'s open item; every leg here is on the card.
6. X70's four forks are `LR-MOVED` in their own registration: a property of the references, fixed for every file.
7. `files.json` holds absolute paths on this box; a moved file refuses the plan, and nothing is substituted.
8. The archive ledger is shared: a leg writes under its own family and request and touches no other row.

---

## 14. What this file does not do

It launches nothing, plays no Kakuna game, trains nothing, moves no baseline and adopts no recipe. It does not
re-read or re-score any Kakuna read: X72's, X74's, X75's and X76's verdicts stand as ledgered. It registers no
gate rule for G3 and no opponent mix for G2.

## 15. The registration's record, and amendments

Registered by this file's landing commit. Beside it: `files.json`, `make_files.py`, `refcal_rule.py`,
`selfcheck.log`, `power.log`, `kakuna_side.log`, `load_check_15136b61.log`. No amendment.

### Amendment 1 (2026-12-19): step (b)'s legs get their own ledger root; step (a) may run first

Written on the orchestrator's ruling of 2026-12-19 (session gen3ai-42), **before any step-(b) game is recorded
and before any step-(a) result is read** (step (a)'s first tick was playing; none of its rows had been read).
"No amendment" above was true at registration. **It moves no file, reference, panel, pair count, protocol, pin,
statistic, bar, class or seed, and not the frozen `refcal_rule.py`.** §0 to §14 are untouched; §12's step-(b)
commands are superseded only where item 2 says so.

1. **The defect.** §12's CPU rehearsal (`drive --leg forum72 --rehearsal-pairs 2`) and the legs write into the
   same default ledger root (`models/_ledger`), and the rehearsal's rows share the leg's regime
   (`0c972bc06eab468f` on `forum72`) and its seed derivation: the request is not part of a seed block's key, and
   the eval ledger refuses a seed block a second time anywhere in one root. The rehearsal (2026-12-19, 12:35 to
   13:02 PST; 21 cells, 84 games) therefore holds batch 0's seed block of 21 of the 329 cells (each family's first
   file against the seven references). The first `forum72` leg on the card refused at its first cell
   (`DuplicateBatchError`, the seed block "already recorded as" the rehearsal's batch; `play-many` exit 1, `drive`
   exit 4) after a 900 s cold engine and before any row: no leg row, no `read.json`, no look spent. A re-run
   fails the same way, so §9's resume does not apply.
2. **The fix.** All four step-(b) legs play in FRESH work dirs into their OWN ledger root under the archive, with
   nothing under `models/`:

       LR=/home/goodlad/gen3ai_archive/g1_refcal/_ledger
       for leg in forum72 heldout72_hpfix p72; do   # then decide, then pool, then decide: as §12
         "$PY" -m main.refcal.cross drive --leg $leg --pin-dir $P --work-dir $W/amd1/leg_$leg --ledger-root $LR \
             --device cuda || break
       done
       # decide / the pool leg / decide as §12, with $W/amd1/leg_<leg>/report.json and --ledger-root $LR

   Family, request, label, regime and the read are as registered; only the root and the work dirs change. **Verified
   by execution at `c947ad41f`, no game:** `plan --leg forum72` into a scratch work dir (329 cells, exit 0); the
   real `drive` code on `forum72` with a scratch `--ledger-root`, its subprocess calls recorded (the git pin checks
   executed, the pin's own `main.eval_ledger family-register` executed and wrote the family into the scratch root,
   `play-many` recorded and not run): `family-register --root` and `play-many --out` both name the scratch root,
   the venue check and the read ran against it (exit 7, "request refcal_forum72 holds no row under <scratch
   root>", nothing written). The pin's `check_write_root` accepts `$LR` and refuses a directory under
   `models/`. `$LR` is not inside `models/` (real paths checked).
3. **The order.** Step (a) may run before step (b): §0 already makes the order the orchestrator's, and §12's
   order is procedural, not part of either frozen rule. Step (a) runs as §4 and §12 register it (one checkout at
   `c947ad41f`, recorded before the first tick; the 9 GPU-h hard stop; the panel tick only on `PLATEAU_BUT_PANEL`).
   One GPU job at a time; step (b) follows in the same lease.
4. **The exposure.** The rehearsal's 84 games (21 cells × 2 pairs) were printed per cell, with a grand mean, while
   the failed leg was diagnosed. The collision shows the legs derive the same batch-0 seed block for those 21 cells,
   so those games are probably the first 2 of 500 pairs in 21 of `forum72`'s 329 cells (**UNVERIFIED** game for
   game): 84 of the leg's 329,000 games (0.026 %), 0.006 % of step (b)'s 1,316,000. The rule is frozen and the
   cross is not re-planned. The rehearsal's numbers are never handed to the rule, and no per-cell result or mean of
   any run is read again before every step-(b) leg is complete.
5. **Left in the shared root.** The failed attempt opened request `refcal_forum72` in `models/_ledger` with one
   claim (cell 1, batch 0, expired) and no row; the rehearsal's rows stay there under `refcal_rehearsal_forum72`.
   G1 does not use, read or delete either.
6. **The rehearsal's pass** rests on its `read.json` (outcome `REHEARSAL`, 21 cells, 84 games, one regime,
   nothing inconclusive) and a clean log: its `drive` exit code was not captured.
7. **Cost.** The failed attempt held the card about 0.35 GPU-h of wall time; it is no leg's look and does not count
   against a leg's 4 GPU-h.
