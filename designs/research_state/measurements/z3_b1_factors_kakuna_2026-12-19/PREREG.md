# Z3 — BOUNDARY-1's banked breadth and width cells against Kakuna: PREREG (2026-12-19)

**Tier: FULL. Status: REGISTERED by this file's landing commit, BLIND: before any game of either read.** The
orchestrator allowed a light screen. Z3 is not eligible: at the measured rate its 36,000 games are about 107 lane-hours
(a screen's bound is about 50), and its result can reopen a direction BOUNDARY-1 closed in-house. Changes are
dated amendments in §11, written before the look.

**Words.** BOUNDARY-1 is the from-scratch 2 × 2 of 2026-11-12: width (`D_MODEL` 128 against 256) × team breadth
(the pool against half procedural teams), three fresh runs a cell: C (narrow, pool), W (wide, pool), Br (narrow,
breadth), WB (wide, breadth). Kakuna is Metamon's strongest public model. F is the forum panel `forum72`, H the
held-out replay panel `heldout72_hpfix`, P the procedural panel `p72`; U is the three together. G4 is the
"FACTOR" proposal of [`../../reviews/next_card_2026-12-19.md`](../../reviews/next_card_2026-12-19.md): one
from-scratch factor carried one more leg as forks. "pp" is percentage points of win rate.

## 0. One screen

- **The question.** BOUNDARY-1 decided both factors in-house: breadth was stopped for harm at 50M and width read
  `NO-CLASS` at 100M. Its own registered Kakuna meter needed twelve 100M finals and was never played ("no Kakuna
  read is registered for that case", its PREREG §6). On the goal meter, is either factor ahead of, level with or
  behind its control?
- **Z3a, breadth at 50M:** the twelve 50M files on F, the one panel unfamiliar to both breadth arms; deciding
  contrast `breadth_F` = ½(Br + WB) − ½(C + W). 14,400 games, unit seeds 460–519.
- **Z3b, width at 100M:** the three C and three W files at 100M on U; deciding contrast `width_U` = W − C.
  21,600 games, unit seeds 520–579.
- **Rule `b1_kakuna`** unchanged, 90 %, pin `15136b61`; both contrasts are BOUNDARY-1's own registered confirming
  contrasts (its §6), on the files that exist. One look a read.
- **What it gates:** G4, and nothing else (§5). It moves no baseline, no recipe and no verdict of BOUNDARY-1.
- **Reach (§6):** a half-width of 2.1 to 3.2 pp. It sees a factor 4 pp ahead or behind most of the time and
  cannot see 2 pp.

## 1. Why, and what is banked

- **No banked game answers it.** No Kakuna game of any BOUNDARY-1 file at 50M or 100M exists: the candidates'
  read against P\* played the control cell at 300M (unit seeds 0–35) and X75 played it at 200M to 350M
  (120–179); Br, WB and W have never met Kakuna (the committed specs:
  `../z12_nominated_level_2026-12-19/unit_seeds_check.log`).
- **Why the in-house classes are not enough here.** Breadth's stop was read on a view that is half home72, the
  pool arms' own training teams (home72 −7.97 pp; F −2.40 pp [−5.62, +0.83]), 0.0138 pp past its bar. Since then
  two lines have read an in-house `GAIN` over a dose where the Kakuna rate did not move (X75, X76), and every
  team lever at the plateau has paid an in-house price on home72 while its Kakuna point on unfamiliar panels was
  mostly positive (the review's §1.6). So the in-house sign is a weak guide to the Kakuna sign for exactly these
  two factors, and the files are banked.

## 2. What is played

**The files** are the periodic checkpoints BOUNDARY-1's own looks played, pinned at the sha256 the looks'
committed `verdict.json` record (`../boundary1_scratch_2026-11-09/record/look_50M/`, `look_100M/`). All eighteen
were re-hashed in the run dirs at this registration and match; each has its sidecar and its run's
`model_config.json`. The run dirs are BOUNDARY-1's protected ones: `main.reads plan` copies from them and nothing
is written there. This settles the review's UNVERIFIED item 9 except for the load, which `plan` and each unit's
preflight prove (a smoke at the unregistered unit seed 9991 played two breadth files, 40 games, before this
page landed; its one W and one WB unit were still queued for a slot, so the wide files' load at this pin rests
on BOUNDARY-1's own looks, which loaded them at it).

| read | arms × files | step | panels | unit seeds | games |
|---|---|---|---|---|---:|
| Z3a `z3a_b1_breadth_50m_2026-12-19` | C, W, Br, WB × 3 | 50,000,005 to 50,000,412 | `forum72` | 460–519 | 14,400 |
| Z3b `z3b_b1_width_100m_2026-12-19` | C, W × 3 | 100,000,025 to 100,000,185 | `forum72`, `heldout72_hpfix`, `p72` | 520–579 | 21,600 |

- **Opponent** `metamon:Kakuna`, greedy against greedy; 60 units of 20 games a file a panel (1,200 games).
- **Seeds:** no registered spec names a unit seed from 400 to 599 and no archived unit carries one
  (`unit_seeds_check.log`, above); Z1 / Z2 hold 400–459.
- **Pin `15136b61634b667bb9da5ccc6647ff9265238829`**: BOUNDARY-1's launch pin, so the files load at the code that
  trained them, and the read pin of X72 to X76; played from the clean checkout
  `/home/goodlad/dev/gen3ai-reads/x72_kakuna_15136b61`.
- **Why F alone for breadth.** It is BOUNDARY-1's registered choice: P is drawn by the generator half of the
  breadth arms' training teams came from, so only F (and H, which BOUNDARY-1 kept out of its breadth contrast) is
  unfamiliar to both arms in kind. `breadth_U` is not played.
- **Three departures from BOUNDARY-1's §6, each forced by what exists:** the files are the looks' checkpoints,
  not 100M finals (the breadth cells have none; the C and W run dirs' finals are now far past 100M); 1,200 games
  a file a panel, not 720 (the rule floors the seed term at the per-file team term, which only games shrink:
  §6); and width is the simple effect W − C at the pool, three files against three, because Br and WB stopped at
  50M.

## 3. The specs

Written by [`make_spec.py`](make_spec.py); `python -m main.reads check-spec` from the pinned checkout exits 0 for
both, `play_path_differs_at_head: 0` (`check_spec_at_pin_*.txt`).

| spec | sha256 | deciding | reported contrasts |
|---|---|---|---|
| [`read_spec_breadth_50m.json`](read_spec_breadth_50m.json) | `4953196f02f6590e0f7ab4455a80ea878ddc4ae1a21a3e589ecebd3ffd336832` | `breadth_F` | `width_F`, `interaction_F`, `breadth_narrow_F` (Br − C), `breadth_wide_F` (WB − W) |
| [`read_spec_width_100m.json`](read_spec_width_100m.json) | `67b09ed30a61eb8beeb193e7e9b1079917d6b879a9294dcb5aa94b6b2ac4f714` | `width_U` | `width_F`, `width_H`, `width_P` |

Both: one anchor group, `allow_partial_at_stop` false, `rederived_guards` `count`, level 0.90, the rule's
two-way analytic interval (the pooled within-arm seed variance and the team clusters, the wider of `our_team` and
`dyadic`), exactly as BOUNDARY-1 registered it. Here the seed term is the right one: the question is about a
factor, and a cell's three runs are a sample of what the factor produces.

## 4. The labels ([`z3_rule.py`](z3_rule.py) `verdict <Z3a record> <Z3b record>`; [`selfcheck.log`](selfcheck.log))

The rule classes each deciding contrast POSITIVE / NEGATIVE / SPANS-ZERO (an end within 0.005 pp of 0 crosses
nothing). The factor's label adds the sign of the point estimate, by exact fractions, an estimate within 0.005 pp
of 0 counting as not above it (root rule 8):

| rule class | point estimate | label | G4 for that factor |
|---|---|---|---|
| POSITIVE | | `AHEAD` | `ELIGIBLE` |
| SPANS-ZERO | above 0 | `LEVEL-POINT-UP` | `ELIGIBLE` |
| SPANS-ZERO | not above 0 | `LEVEL-POINT-DOWN` | `NOT-ELIGIBLE` |
| NEGATIVE | | `BEHIND` | `NOT-ELIGIBLE` |

**Why the gate reads the point estimate.** The review's gate was "not behind". At this read's reach a
not-NEGATIVE gate passes a factor that is truly 2 pp behind 57 to 74 times in 100 (§6, a seed SD of 2 pp or
less); the point-estimate gate passes it 3 to 13 times in 100 and still passes a factor 2 pp ahead 87 to 97
times in 100. A factor at a true zero passes half the time, which is the price of a futility gate: `ELIGIBLE` is
a licence to register, not a finding.

## 5. What each label licenses

- **`AHEAD`:** the first goal-meter evidence for that factor from scratch, at that dose, on those panels. It
  licenses REGISTERING G4 for the factor (a new full registration on forks into new run dirs, as X75 was), and
  the sentence "against Kakuna on {F at 50M | U at 100M}, {half procedural teams | width 256} from scratch is
  ahead of its control by x pp [lo, hi] (90 %)". For breadth it is also a registered disagreement between the
  in-house stop and the goal meter, to be quoted beside BOUNDARY-1's `STOP-HARM`, which stands.
- **`LEVEL-POINT-UP`:** "not separated, the point above zero". G4 for the factor may be registered; this read is
  no evidence for the factor and is never quoted as one.
- **`LEVEL-POINT-DOWN`:** "not separated, the point not above zero". G4 for the factor is not registered on this
  read. Not "the factor is behind".
- **`BEHIND`:** the factor is behind its control on the goal meter too. Its direction stays closed at this size,
  now on Kakuna grounds; for breadth, the review's advice on the owner's procedural-teams offer (decline for
  now) has a registered basis.
- **Both factors `ELIGIBLE`:** G4 forks ONE factor; which one is the orchestrator's choice, and the registered
  point estimates and intervals are its only input from here. **Neither:** nothing is forked.
- **Never licensed, whatever the labels:** a change to any BOUNDARY-1 verdict or class (its 50M `STOP-HARM`, its
  `NO-CLASS` at 100M and its default of 2026-11-24 stand); adopting a factor; a claim about breadth past 50M or
  width past 100M; "width" without its confound (the wide runs ran at about half the learning rate:
  BOUNDARY-1's Amendment 8); a goal claim; any sentence about P72 or home72 for breadth.

## 6. Power ([`power.log`](power.log): `python z3_rule.py power`)

The team terms are MEASURED on cells of the same shape in X75's committed record (BOUNDARY-1's control lineages
at 200M to 350M, 1,200 games a file a panel, this pin). **The seed SD of 50M and 100M files against Kakuna is not
measured** (on X75's files it was 1.2 pp on U and 1.8 pp on F), so each row assumes one. 200,000 draws a row.

| contrast | seed SD | median half-width | P(`AHEAD`) at +3 / +4 / +5 pp | P(`BEHIND`) at −3 / −4 pp | P(`ELIGIBLE`) at −2 / 0 / +2 pp |
|---|---:|---:|---|---|---|
| `breadth_F` (6 v 6, F) | 1.0–2.0 pp | 2.34 pp | 0.65–0.73 / 0.85–0.94 / 0.96–0.99 | 0.65–0.73 / 0.85–0.94 | 0.03–0.08 / 0.50 / 0.92–0.97 |
| | 3.0 pp | 3.09 pp | 0.47 / 0.66 / 0.81 | 0.47 / 0.65 | 0.15 / 0.50 / 0.85 |
| `width_U` (3 v 3, U) | 1.0 pp | 2.10 pp | 0.78 / 0.96 / 1.00 | 0.78 / 0.95 | 0.03 / 0.50 / 0.97 |
| | 1.5 pp | 2.39 pp | 0.60 / 0.81 / 0.93 | 0.60 / 0.81 | 0.07 / 0.50 / 0.93 |
| | 2.0 pp | 3.19 pp | 0.44 / 0.63 / 0.79 | 0.44 / 0.63 | 0.13 / 0.50 / 0.87 |
| | 3.0 pp | 4.78 pp | 0.27 / 0.39 / 0.52 | 0.27 / 0.39 | 0.21 / 0.50 / 0.78 |

- **The review's arithmetic holds:** it guessed "about 3 pp, so it sees effects of 3 pp and more". Measured, the
  half-width is 2.1 to 3.2 pp unless the cells' seed SD is 3 pp, and a true ±3 pp is classed 44 to 78 times in
  100; ±4 pp is the size it sees reliably. A false `AHEAD` or `BEHIND` at a true zero: 0.01 to 0.06.
- **Why 1,200 games a file a panel and not BOUNDARY-1's 720.** The rule floors the seed term at V_TS, the
  per-file team and game term (1.59 pp² for `breadth_F`, 0.97 pp² for `width_U` at 1,200 games), and V_TS scales
  with one over the games. At 720 the half-widths would be about 3.0 and 2.7 pp where they are 2.3 and 2.1.
- For scale, in-house: breadth on F −2.40 pp [−5.62, +0.83] at 50M; width on U −0.31 pp [−3.64, +3.02] at 100M.

## 7. Validity, blinding, the one look

As Z1 / Z2's §8, per read: `main.reads`' guards unchanged; no partial read (`--hours` is a supervisor's bound,
the lane resumes until every planned unit is counted or uncounted by a guard); VOID (`z3_rule.py` exits 3) on a
record of another rule, read or spec, not `COMPLETE`, with `cells_inconclusive`, or with the rule's decision
INCONCLUSIVE; blind until a read's last unit is counted (only `main.reads status`, the slot status and event
lines, the lane log through `grep -v -i won`), then `record` ONCE for that read. Z3a is recorded when Z3a is
complete; its record is not opened by `z3_rule.py` or anyone before Z3b's is written, so the two labels are read
together, once.

## 8. Price, order, disk

- **Order:** after Z1 / Z2's read, Z3a then Z3b, `--concurrency 3` for whatever is running (the orchestrator's
  cap for this agent's reads together).
- **Rate:** 36,000 games are about 36 h at X76's measured 1,012 games an hour (three units at once) and about
  58 h at the 625 an hour measured with ONE unit admitted, which is what the heavy slots allow while a 40 GiB
  capped training scope is live (Z1 / Z2's PREREG §10, a FINDING).
- **Disk:** about 12 GiB of captures at 0.33 MiB a game and 0.9 GiB of model copies, under
  `~/gen3ai_archive/z3a_b1_breadth_50m_2026-12-19/` and `~/gen3ai_archive/z3b_b1_width_100m_2026-12-19/`. Never
  deleted by this unit.

## 9. Commands (from the pinned checkout, `PYTHONPATH=$PWD/src`, `CUDA_VISIBLE_DEVICES=""`), per read

```bash
python -m main.reads check-spec --spec <main>/designs/research_state/measurements/z3_b1_factors_kakuna_2026-12-19/<spec>
python -m main.reads plan --spec <that spec> --state ~/gen3ai_archive/<read>/state
setsid nohup nice -n 19 taskset -c "$(python -m utils.core_split agent-cpus)" python -m main.reads run \
    --state ~/gen3ai_archive/<read>/state --lane anchor --hours 48 --concurrency 3 > …/anchor_lane.log 2>&1 &
python -m main.reads record --state ~/gen3ai_archive/<read>/state --out ~/gen3ai_archive/<read>/record.json
python designs/research_state/measurements/z3_b1_factors_kakuna_2026-12-19/z3_rule.py verdict <Z3a record> <Z3b record>   # from main
```

## 10. Limits

1. **Three runs a cell, one dose each.** Breadth is read at 50M only, where it was stopped; width at 100M only.
   Neither says where the factor would be later, which is G4's question.
2. **Width is width with about half the learning rate** (BOUNDARY-1's Amendment 8), and here a simple effect at
   the pool, not the 2 × 2's main effect.
3. **The seed SD is unknown at these doses** (§6); if the cells spread by 3 pp the width read resolves little.
4. **Two factors, two looks at a futility gate.** Under no effect at all, at least one factor reads `ELIGIBLE`
   three times in four. The gate licenses a registration, never a claim.
5. **One opponent, one regime; F is 72 teams.** As every Kakuna read here.
6. **The 50M look's record carries the line "classification: NOTCLEAN 12 checkpoints".** What that flag covers
   was not traced at this registration (UNVERIFIED; the word appears nowhere else in the repository). BOUNDARY-1
   read these twelve files as they are and so does this read.

## 11. The registration's record, and amendments

Registered 2026-12-19 by agent `zreads` on the orchestrator's delegation, before any game of either read. Gate:
the static tier. Amendments: none.

**Start condition (2026-12-19, written before any game; no term of the read moves).** No game of this registration is played while a run of the X14 pilot is live: the pilot's page (`../x14_pilot_2026-12-19/SCREEN.md` §3) registers "no read game while a run is live", and the orchestrator ruled that it covers every read game. The lane starts on the orchestrator's go after the pilot's last run. Ledger 2026-12-19, CORRECTION.

### Amendment 1 (2026-12-21, before Z3 is read): which factor G4 forks is fixed in advance

Written at about 00:05 PST on 2026-12-21 by agent `h2-xcal` on the orchestrator's delegation, **blind**: Z3a's record
was written and sealed at 22:22 on 2026-12-20 and has not been opened by this agent or by `z3_rule.py`; Z3b is
playing and its record does not exist. This agent has not opened either read's record, record log, state or unit
logs; it listed the two archive directories' file names and read this page, `z3_rule.py` and `power.log`.
"Amendments: none" above was true at registration. **No term of either read moves:** no file, panel, seed, game
count, rule, class, label or VOID condition changes, and §4's labels and §5's licences stand as written.

**What it fixes.** §5 leaves the choice between two `ELIGIBLE` factors to the orchestrator. The orchestrator now
binds that choice, and narrows the licence, by the rule the review of 2026-12-21 proposed
([`../../reviews/next_card_2026-12-21.md`](../../reviews/next_card_2026-12-21.md) §3, H3) **before either label is
known**. The rule never forks a factor §4 calls `NOT-ELIGIBLE`; it declines some that §4 calls `ELIGIBLE`.

**Inputs.** Only the four fields `breadth.label`, `breadth.psi_pp`, `width.label` and `width.psi_pp` of
`z3_rule.py verdict`'s output (`psi_pp` is the deciding contrast's point estimate in pp: `breadth_F` for breadth,
`width_U` for width). The labels are the code's: `AHEAD`, `LEVEL-POINT-UP`, `LEVEL-POINT-DOWN`, `BEHIND`, `VOID`.

**A factor PASSES** iff its label is `AHEAD`, or its label is `LEVEL-POINT-UP` and its `psi_pp` is above +1.5 pp.
Comparisons are by exact fractions with the rule's own tolerance (`rules_search_headroom.cmp`, `EPS_PP` 0.005): a
point within 0.005 pp of +1.5 counts as below it, and a difference within 0.005 pp of 2 counts as under 2 (root
rule 8).

**The rule, applied in this order.** The outcome is one of three codes: `G4-FORK-BREADTH` (G4 is registered for
breadth), `G4-FORK-WIDTH` (G4 is registered for width), `G4-NO-FORK` (no G4 is registered on this read).

| # | breadth's label | width's label | outcome |
|---|---|---|---|
| 0 | `VOID` (either factor) | | `G4-NO-FORK`: nothing is decided on a VOID read; what follows is a new dated amendment, written before that read is re-recorded |
| 1 | `AHEAD` | `LEVEL-POINT-UP`, `LEVEL-POINT-DOWN` or `BEHIND` | `G4-FORK-BREADTH` |
| 1 | `LEVEL-POINT-UP`, `LEVEL-POINT-DOWN` or `BEHIND` | `AHEAD` | `G4-FORK-WIDTH` |
| 2 | `AHEAD` | `AHEAD` | `G4-FORK-BREADTH` (breadth first; width is then the next registration) |
| 3 | `LEVEL-POINT-UP`, point above +1.5 pp | not `AHEAD`, and not passing | `G4-FORK-BREADTH` |
| 3 | not `AHEAD`, and not passing | `LEVEL-POINT-UP`, point above +1.5 pp | `G4-FORK-WIDTH` |
| 4 | `LEVEL-POINT-UP`, point above +1.5 pp | `LEVEL-POINT-UP`, point above +1.5 pp | `G4-FORK-BREADTH`, unless `width.psi_pp − breadth.psi_pp` is 2 pp or more: then `G4-FORK-WIDTH` |
| 5 | every other pair (`LEVEL-POINT-UP` at or under +1.5 pp, `LEVEL-POINT-DOWN`, `BEHIND`, in any combination) | | `G4-NO-FORK` |

Row 1 holds whatever the other factor's point is: one factor `AHEAD` beats a `LEVEL-POINT-UP` at any size.

**What a fork is** (the review's two legs; each is its own full registration, on forks into new run dirs, read
against Kakuna only):

| outcome | the leg | GPU-h | read against |
|---|---|---:|---|
| `G4-FORK-BREADTH` | the three narrow breadth runs (Br) forked 50M → 100M | about 22 | the control's 100M files (Z3b's three C files), on F |
| `G4-FORK-WIDTH` | the three wide runs (W) forked 100M → 150M | about 30.6 | the control's 150M checkpoints, on U |

The control's three 150M checkpoints are on disk with their sidecars (hashed for this amendment; this settles the
review's UNVERIFIED item 8 for their existence, not for their load, and none has played Kakuna):

| run | checkpoint | sha256 |
|---|---|---|
| `rb_b1c_s5101` | `checkpoint_150000011_steps.zip` | `3c07ab70b830429f7b4755e0fad1b0e3df7465eb4ae3483a91180898035ae72d` |
| `rb_b1c_s5102` | `checkpoint_150000010_steps.zip` | `3ea107be2799cd2495df1803c965de7d91a08f1a03a040d6f0929a0c1f93531b` |
| `rb_b1c_s5110` | `checkpoint_150000046_steps.zip` | `ed40a75e08d6d4b507c04d28cd5fb2dc92d6b87b173d9836e7f15dbacd2845e2` |

**Why +1.5 pp, and what the bar does: ARITHMETIC, not a simulation.**

- **The review's arithmetic** (from §6's half-widths of 2.1 to 3.2 pp): +1.5 pp is 1.0 to 1.5 standard errors of
  either contrast. A factor with no effect then passes about one time in eight, one in six at worst, where §4's
  gate passes it one time in two; a factor truly 3 pp ahead still passes at least four times in five.
- **This amendment's check of it** (closed-form normal tails, the point estimate distributed as §6's power draws
  it: variance = seed SD² × Σw² + V_T, with `power.log`'s measured V_T of 0.77 pp² for `breadth_F` and 0.43 pp²
  for `width_U`; no draw was made and `z3_rule.py power` was not re-run). At §6's measured team terms an `AHEAD`
  always has its point above about +1.6 pp (the interval's half-width cannot be under 1.62 pp), so passing is in
  effect "the point is above +1.5 pp":

  | assumed seed SD | P(pass) at a true 0: breadth / width | at a true +2 pp | at a true +3 pp | at a true −2 pp |
  |---:|---|---|---|---|
  | 1.0 pp | 0.08 / 0.08 | 0.68 / 0.68 | 0.92 / 0.92 | under 0.001 |
  | 1.5 pp | 0.11 / 0.14 | 0.66 / 0.64 | 0.89 / 0.86 | under 0.01 |
  | 2.0 pp | 0.15 / 0.20 | 0.64 / 0.61 | 0.85 / 0.80 | 0.01 / 0.02 |
  | 3.0 pp | 0.22 / 0.28 | 0.60 / 0.58 | 0.78 / 0.72 | 0.04 / 0.08 |

- **Where the review's figures hold and where they do not (a FINDING of this amendment).** They hold for a seed
  SD of 1 to 2 pp, the range X75's files measured (1.2 pp on U, 1.8 pp on F): a null factor passes 8 to 20 times
  in 100 and a factor 3 pp ahead 80 to 92 times in 100. "One in six at worst" does not hold for width at a seed
  SD of 2 pp (one in five), nor for either factor at 3 pp (about one in four), where a factor 3 pp ahead passes
  72 to 78 times in 100. The seed SD at these doses is not measured (§10 item 3). The bar is fixed at +1.5 pp
  regardless.
- **Both factors together.** With no effect in either, at least one factor passes 15 to 32 times in 100 at a seed
  SD of 1 to 2 pp (44 at 3 pp), where §10 item 4's gate passes at least one three times in four.
- **The price.** A factor truly 2 pp ahead passes 58 to 68 times in 100 where §4's gate passes it 78 to 97 (§6):
  the bar buys fewer unresolved 22 to 31 GPU-h legs by declining some real small effects. `G4-NO-FORK` is never
  "the factor does nothing".

**What does not change.** §5's sentences for each label, and its "never licensed" list. A `LEVEL-POINT-UP` that
passes the bar is still no evidence for the factor. The owner's standing decisions are untouched. The rule's two
details the review left open are fixed here in the direction that forks less: the tolerance on the 2 pp tie-break
(under 2 unless clear of it, so breadth), and row 0 (a VOID read forks nothing).

Gate: the static tier; no file under `src/`.
