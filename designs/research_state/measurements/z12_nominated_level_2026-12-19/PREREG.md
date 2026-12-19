# Z1 / Z2 — the nominated finals' LEVEL against Kakuna, on unfamiliar teams and on home72: PREREG (2026-12-19)

**Tier: FULL. Status: REGISTERED by this file's landing commit, BLIND: before any game of the read.** Z1 can
support a goal claim (goal 2b), so it is a full registration (`../../README.md` § Registration tiers). Changes are
dated amendments in §13, written before the look.

**Words.** P\* is X26 at 280M steps, the named baseline `pstar_plateau`. Kakuna is Metamon's strongest public model
(checkpoint 34). **The nominated finals** are X74's three round-4 finals at 460M (`rb_x74_swapdose_s7371` / `s7372`
/ `s7373`), nominated to the owner as the in-house baseline candidate and not adopted (`STATUS.md` §6 item 9). U is
the three panels of teams we never trained on: the forum panel F (`forum72`), the held-out replay panel H
(`heldout72_hpfix`) and the procedural panel P (`p72`). home72 is 72 of our training teams. A **deal** is one
(panel, unit seed, half, game): the two teams and the seed of one game. "pp" is percentage points of win rate.

## 0. One screen

- **Z1, the question that decides something.** Against Kakuna, on teams they never trained on, at deals no read
  has played, do the three nominated finals win more than half their games? The statistic is their mean win rate
  on U, `L_U`; the interval is 95 %, with the files held fixed and the games clustered on teams; the class is
  `GOAL-B-MET-IN-REGIME` iff its lower end is above 50 % (§4).
- **Z2, the cell no swap file has played.** The same three files on home72, on the same unit seeds: their level
  there, their familiarity premium (home72 minus U), and both against P\* on the same deals (§5). REPORTED with
  registered classes; it gates and adopts nothing.
- **One read:** four files (the three finals and P\*) × four panels × unit seeds 400–459 = 960 units, 19,200
  games, rule `b1_kakuna`, pin `15136b61`, one state, one look.
- **Why a blind read when banked games exist (§1).** The same three files already played 21,580 games on U in two
  earlier reads. Under this registration's interval each of those reads puts them above 50 %. Those rates were
  known before this rule was written, so they are a description and never the verdict.
- **Reach (§7).** A true 53 % reads `GOAL-B-MET-IN-REGIME` 86 times in 100, a true 52 % one time in two.

## 1. What the banked games already say, and why they do not decide

Before anything was registered the banked games were checked for the answer. They describe it and cannot
decide it. `python z12_rule.py banked` ([`banked.log`](banked.log)), through §4's own interval, on the committed records
of X74's read (unit seeds 60–119) and X76's (180–239), both at this read's pin and regime `5840e458780b1586`:

| banked cell | games | `L_U` | files-fixed 95 % | two-way 95 % |
|---|---:|---:|---|---|
| X74's read, arm `end` | 10,780 | 52.97 % | [51.07, 54.87] | [50.25, 55.69] |
| X76's read, arm `lo2` | 10,800 | 52.81 % | [50.87, 54.76] | [50.61, 55.02] |
| both pooled | 21,580 | 52.89 % | [51.23, 54.55] | [51.04, 54.74] |

**DESCRIPTIVE, NOT BLIND.** Both arm means (0.530 and 0.528) were published before this rule existed
(ledger 2026-12-08 and 2026-12-19), and the review that proposed this read quoted them. A rule written after the
numbers can choose its interval, its level and its pooling to suit them; the tier rules require the page to land
before the first game. So: the banked cells are quoted as descriptions, they set this read's power (§7), and the
verdict is this read's alone, on deals nobody has seen. The files themselves were not chosen on these games: X74's
read round was fixed by its Amendment 2 "blind to every `end` Kakuna game", from the in-house crosses.

## 2. What is played

| arm | file | step | sha256 |
|---|---|---:|---|
| `nom` | `~/gen3ai_archive/x74_swap_dose/finals/r4/rb_x74_swapdose_s7371/final_model.zip` | 460,088,622 | `86382132…0b77b18` |
| `nom` | `…/rb_x74_swapdose_s7372/final_model.zip` | 460,062,308 | `f9ca2dd0…742a9c` |
| `nom` | `…/rb_x74_swapdose_s7373/final_model.zip` | 460,062,946 | `e1f7ba5c…e77735c` |
| `pstar` | `models/rb_x26_s2601/checkpoints/checkpoint_280000170_steps.zip` | 280,000,170 | `814823c5…5ab91ed` |

The three `nom` files are the archive copies of X74's Amendment 2, byte for byte the `lo2` arm of X76's read; all
four were re-hashed at this registration. The full digests are in the spec.

- **Panels:** `forum72`, `heldout72_hpfix`, `p72` (Z1) and `home72` (Z2). **Opponent:** `metamon:Kakuna`, greedy
  against greedy. **Unit seeds 400–459**, 60 units of 20 games a file a panel: 1,200 games a file a panel, 960
  units, 19,200 games (10,800 of them Z1's).
- **The seeds are fresh.** Every registered spec's anchor seeds are listed in
  [`unit_seeds_check.log`](unit_seeds_check.log): at this pin X67 and X72 played 0–59 and BOUNDARY-1 0–35, X74
  60–119, X75 120–179, X76 180–239, and X77 reserved 240–299 (retired unplayed; left unused). At other pins:
  100–109, 200–244, 300–344, 600–674, 700–784, 1000–1199, 2000–2009 and 2100–2129. No spec names a seed from 400
  to 599, and no cell directory under `~/gen3ai_archive` carries one (the log's second half).
- **Pin `15136b61634b667bb9da5ccc6647ff9265238829`**, the read pin of X72, X74, X75 and X76, played from the
  clean checkout `/home/goodlad/dev/gen3ai-reads/x72_kakuna_15136b61` (never edited). Engine
  `port=f0fe71f6c54757b2/95;env=c0b7c649acfb48d8/130`, X76's. **The regime, read from the smoke below:** the
  three U panels carry X76's ids (`forum72` `51c5c50746cd7a45`, `heldout72_hpfix` `f0f4f4426fdeaa89`, `p72`
  `b7e87d6ef70d4ba2`); home72's id at this pin is `2db6343d8e9c0565` (no earlier Kakuna read at this pin played
  home72); the group's id is `eb565bf20ca656ed`, not X76's `5840e458780b1586`, because the group holds a fourth
  panel. No banked row is imported or pooled by the rule.
- **Why P\* plays: a FINDING of the registration.** The orchestrator asked for the nominated finals alone. Rule
  `b1_kakuna`, the only rule at this pin that carries the team-clustered Kakuna interval, classifies contrasts of
  arms: its spec check refuses a group with no contrast whose coefficients sum to zero. A single-arm read has
  none, a new rule would be a code build and a new pin, and that is outside this unit. One file of a second arm
  makes the spec valid, and P\* is the one that buys something: the candidate against the named baseline on the
  same deals, which no read has registered ("no contrast between the X74 finals and P\* or C0 against Kakuna is
  registered", ledger 2026-12-08), and P\*'s own premium on these deals. Cost: 4,800 of the 19,200 games. The
  review's Z2 named a same-deal control of P\* and three C0 finals; C0 and X76's 620M finals are NOT played here
  (§12).
- **A pipeline smoke, disclosed.** Before this page landed, 240 games were played in a scratch state at unit seed
  9990 (two `nom` files and P\*, the four panels) to prove that home72 plays, assembles and records under this
  rule at this pin, and that `z12_rule.py verdict` runs on a real record (it refuses the smoke's as VOID: another
  spec). Seed 9990 is in no read; those games enter nothing. It also found that **home72 units write no capture
  at this pin** (§8).

## 3. The spec

[`read_spec_kakuna.json`](read_spec_kakuna.json), sha256
`f878e5d4f4a1429607618ec532de3b131093bdec8be32df18c4e4b9ae0ff8ff8`, written by [`make_spec.py`](make_spec.py);
`python -m main.reads check-spec` from the pinned checkout: exit 0, `play_path_differs_at_head: 0`
([`check_spec_at_pin.txt`](check_spec_at_pin.txt)). One anchor group, `allow_partial_at_stop` false,
`rederived_guards` `count`.

**The rule's own verdict line is REPORTED, never deciding.** The spec's contrasts are `cand_U` and `cand_home`
(`nom` minus `pstar` on U and on home72), their net `cand_net`, and `cand_F` / `cand_H` / `cand_P` (reported in
the rule's own terms). The rule's interval is two-way (seeds × teams) at 0.90; with one P\* file the seed term has
2 degrees of freedom and the half-width on U is about 3.5 pp (§7): WEAK by registration, as BOUNDARY-1's
candidates-against-P\* read was. The registered statistics are §4's and §5's, computed from the record.

## 4. Z1: the statistic, the interval, the class

[`z12_rule.py`](z12_rule.py) `verdict <record.json>` computes everything below from the record's `inputs` (the
per-deal rows the rule wrote), through the rule's own functions; [`selfcheck.log`](selfcheck.log) shows it
reproducing X76's committed record and BOUNDARY-1's committed files-fixed figures to 1e-9.

- **`L_U`** = the mean over the three `nom` files and the three U panels, at equal weight, of wins / games (a tie
  a non-win, as in every Kakuna read here).
- **The interval: files fixed, clustered on teams, 95 % two-sided.** The variance is the rule's `V_T`: the
  cluster-robust sandwich of the per-game linear terms, clusters taken ACROSS the three files (they play the same
  deals), each panel a stratum with G / (G − 1). It is computed twice, with the team we pilot as the cluster
  (`our_team`) and with a team as one cluster in either role (`dyadic`); the WIDER decides. The quantile is
  Student-t on the panels' summed (clusters − 1).
- **Why files-fixed.** Goal (b) asks for a network that beats Kakuna on unfamiliar teams. The three files are
  given, not sampled, and their mean rate is the rate of an agent that fields one of the three at random each
  battle. What is sampled is the teams and the deals, and `UNDERSTANDING.md` §7 rule 10 makes the team the unit.
  The seed term of the rule's two-way interval answers another question ("a fourth lineage like these"); it is
  REPORTED beside the class (`two_way_lower_end_clears_half`).
- **The class**, by exact fractions (`rules_search_headroom.cmp`), an end within 0.005 pp of 50 crossing nothing
  (root rule 8; it is flagged AT-BOUNDARY and takes the middle class):

| class of `L_U` | label | when |
|---|---|---|
| `ABOVE-HALF` | **`GOAL-B-MET-IN-REGIME`** | the lower end is above 50 % |
| `SPANS-HALF` | `GOAL-B-NOT-ESTABLISHED` | the interval holds 50 % |
| `BELOW-HALF` | `BELOW-KAKUNA-ON-U` | the upper end is below 50 % |

## 5. Z2: the familiar cell, and the same deals against P\*

All with §4's interval (files fixed, team-clustered, 95 %, the wider scheme), each with a registered class;
the two-way interval beside each where an arm holds two files. None decides, gates or adopts.

| statistic | what it is | class |
|---|---|---|
| `L_home` | the three files' mean rate on home72 | against 50 %: `ABOVE-HALF` / `SPANS-HALF` / `BELOW-HALF` (goal 2a's question, for the candidate) |
| `premium_nom` | `L_home` − `L_U`: the candidate's familiarity premium | against 0: POSITIVE / SPANS-ZERO / NEGATIVE |
| `cand_U` | the three files' mean minus P\* on U, the same deals | against 0 |
| `cand_home` | the same on home72 | against 0 |
| `cand_net` | `cand_home` + `cand_U` (the owner's exchange rate r = 1, `STATUS.md` §6 item 4, which was set for breadth levers: reported as a description of the candidate) | against 0 |
| `premium_diff` | `premium_nom` minus P\*'s premium on the same deals | NEGATIVE = `PREMIUM-SMALLER-THAN-PSTAR`, POSITIVE = `PREMIUM-LARGER-THAN-PSTAR`, else `PREMIUM-NOT-SEPARATED` |

## 6. REPORTED, never classed into a verdict

Each `nom` file's own level on U and on home72 (a registered baseline is one file, so the owner may ask which);
`L_F`, `L_H`, `L_P` and `cand_F` / `cand_H` / `cand_P`; P\*'s own levels on these deals; the rule's verdict line
and both of its bootstraps; ties, turn caps and counted units per cell; and `python z12_rule.py pooled`, the
`nom` files' `L_U` over all three deal sets (X74's, X76's and this read's) under §4's interval, only if the three
states' `cells.json` carry one engine and the same regime id on each U panel, labelled as a pool of one blind
and two non-blind reads.

## 7. Power ([`power.log`](power.log): `python z12_rule.py power`)

No simulation: each statistic's files-fixed standard error is MEASURED on banked cells of the same shape in X76's
committed record (three files of one arm, 1,200 games a file a panel, this pin), and P(class) is a normal
approximation at that standard error.

| true `L_U` | 50 % | 51 % | 52 % | 52.5 % | 53 % | 53.5 % | 54 % |
|---|---:|---:|---:|---:|---:|---:|---:|
| P(`GOAL-B-MET-IN-REGIME`) | 0.02 | 0.17 | 0.52 | 0.71 | 0.86 | 0.94 | 0.98 |

- `L_U`: standard error 0.99 pp, half-width 1.95 pp. **The review's arithmetic holds:** it guessed a clustered
  half-width of about ±2 pp and a lower bound near 51 % at a true 53 %; measured, 1.95 pp and 51.05 %.
- More games on these panels would buy little: of `V_T` ≈ 0.97 pp², about 0.23 pp² is binomial noise at 10,800
  games; the rest is carried by the 216 teams. A sharper level needs more teams, which no registered panel has.
- `L_home` has no banked cell of these files. With a single U panel standing in for home72 (a PROXY), the
  half-width is 3.0 to 3.9 pp, so a true 56 % or more reads `ABOVE-HALF` at least 86 times in 100. P\*'s banked
  home72 rate is 0.598 (X51, another engine and other deals).
- `cand_U` (three files minus the one file P\*, same deals): half-width 1.69 pp; a true +3 pp reads POSITIVE 94
  times in 100, +2 pp 64. `cand_home` by proxy: 2.7 to 3.5 pp. `premium_nom` and `premium_diff` by proxy: 3.4 to
  4.4 pp, so only a change of the premium of 4 pp or more is separated. P\*'s banked premium is about 11 pp.

## 8. Validity, blinding, the one look

- **`main.reads`' guards run unchanged**: the model bytes re-hashed before every unit, the pin and clean-tree
  guard, one regime id per (group, panel), one engine, the side identities, the re-derived forced-end and
  peer-fault guards in `count` mode, the rule's own refusals (a unit without per-game rows, Kakuna's team per
  game or the turn-cap flag; a deal whose teams differ between files) and its INCONCLUSIVE conditions (a
  file-panel under 95 % of 1,200 games, or over a quarter of its games at our turn cap).
- **home72 units write no capture at this pin** (the smoke; as X63's and X61P's home72 units), so the re-derived
  forced-end check reads `unavailable` on the 240 home72 units and they are judged by the in-tree guards, which
  are armed on every unit; the re-derived peer-fault check runs on all 960. The record lists the units.
- **VOID** (`z12_rule.py verdict` exits 3 and classes nothing): a record of another rule or spec, not `COMPLETE`,
  with `cells_inconclusive`, with the rule's decision INCONCLUSIVE, with other arms or other bytes than §2's.
  A VOID is reported with its reasons; the read is not re-dealt on other seeds without a dated amendment.
- **No partial read.** `--hours` bounds a supervisor's life and is not a registered stop; a lane that ends early
  is resumed until every planned unit is counted or uncounted by a guard.
- **Blind until the last unit.** Before every planned unit is counted, only `python -m main.reads status`, the
  slot status and supervisor event lines are read, the lane's log only through `grep -v -i won`. No `cells.json`,
  no `assemble`, no cell file. Then `python -m main.reads record` ONCE, then `z12_rule.py verdict` on that record.
- **One look.** There is no interim look and no stopping rule.

## 9. What each outcome licenses

**Z1.**
- **`GOAL-B-MET-IN-REGIME`** licenses the sentence "against Kakuna, on teams they never trained on and at deals no
  earlier read played, X74's three round-4 finals win more than half their games: `L_U` = x % [lo, hi] (95 %,
  files fixed, clustered on teams)", always with its regime (Kakuna checkpoint 34, greedy against greedy, this
  pin and engine, the three panels' 216 teams as the sample of unfamiliar teams). `STATUS.md` §1 goal 2b becomes
  "MET by a network alone, in this regime". It is the strongest argument for the owner's item 9 and adopts
  nothing: `baselines.json` does not move.
- **`GOAL-B-NOT-ESTABLISHED`**: goal 2b's row says so with the interval and the margin still missing; the banked
  cells stay descriptions. No further level read of these files on these panels is licensed by this page (§7:
  the team term binds).
- **`BELOW-KAKUNA-ON-U`**: quoted as read, and the regime ids are compared with X74's and X76's before anything
  else is said, because it would contradict two banked cells.
- **Never licensed, whatever the class:** adoption; "the swap recipe meets goal (b)" (three sibling lineages of
  one parent; the two-way interval is reported for that reader); "each of the three files clears 50 %"; anything
  about another opponent (Foul Play has never been read against P\* or these files) or another
  Kakuna checkpoint or temperature; a ranking of the three files; "goal (b) is finished" (the margin is what the
  interval says, on three panels of 72 teams).

**Z2.** It rewrites descriptions and decides nothing: the candidate's home72 level and whether goal 2a's question
holds for it; its premium; and, for the owner's item 9, the candidate against P\* on the same deals on both kinds
of team. For the next card (the review's §1.5): `PREMIUM-SMALLER-THAN-PSTAR` says the swap line's Kakuna gain is
larger on unfamiliar teams than on familiar ones; `PREMIUM-LARGER-THAN-PSTAR` the reverse; `PREMIUM-NOT-SEPARATED`
says a change of the premium under about 4 pp cannot be told from none here. `cand_U` POSITIVE is a statement
about these four files, not "the swap beats the entropy bonus at matched dose" (P\* is at 280M, the finals at
460M).

## 10. Price, lanes, disk

- **Rate.** X76's read: about 1,012 games an hour of wall at three units at once. **FINDING: while the X14
  pilot's launcher holds its 40 GiB capped scope, the heavy slots admit ONE 12 GiB Kakuna unit at a time**
  (40 + 12 = 52 GiB of the 61.7 GiB budget; a second unit would make 64). The smoke measured 115 s a 20-game unit
  alone, about 625 games an hour. So 19,200 games are about 19 h at three at once and about 31 h at one. The
  slots are also shared with another agent's capped CPU jobs today (the cycle monitor's ticks declare 24 GiB and
  a Kakuna unit cannot be admitted beside one), so the wall time is not this read's to promise.
- **Lanes.** `--concurrency 3`, the orchestrator's cap for all of this agent's reads; the slots admit what fits,
  and the queue is FIFO with every other agent's capped job. Each unit is its own short-lane `mem_cap` job at nice
  19 on the agent cores (`main.x35.kakuna`, rule 5b); the supervisor runs at nice 19 on the same cores.
- **Disk.** About 0.33 MiB a game (X76's state: 14 GiB for 43,200 games) and 0.23 GiB of model copies: about
  6.5 GiB, in `~/gen3ai_archive/z12_kakuna_2026-12-19/`. The state is never deleted by this unit.

## 11. Commands (from the pinned checkout, `PYTHONPATH=$PWD/src`, `CUDA_VISIBLE_DEVICES=""`)

```bash
python -m main.reads check-spec --spec <main>/designs/research_state/measurements/z12_nominated_level_2026-12-19/read_spec_kakuna.json
python -m main.reads plan --spec <that spec> --state ~/gen3ai_archive/z12_kakuna_2026-12-19/state
setsid nohup nice -n 19 taskset -c "$(python -m utils.core_split agent-cpus)" python -m main.reads run \
    --state ~/gen3ai_archive/z12_kakuna_2026-12-19/state --lane anchor --hours 48 --concurrency 3 > …/anchor_lane.log 2>&1 &
python -m main.reads record --state ~/gen3ai_archive/z12_kakuna_2026-12-19/state --out ~/gen3ai_archive/z12_kakuna_2026-12-19/record.json
python designs/research_state/measurements/z12_nominated_level_2026-12-19/z12_rule.py verdict <record> --out <verdict.json>   # from main
```

## 12. Limits

1. **Three files of one parent.** The class is about these files. The two-way interval beside it has 2 seed
   degrees of freedom.
2. **One opponent, one regime, 216 teams.** The team-clustered interval generalises to teams like these panels',
   not to unfamiliar teams of another kind; assumption A-K (whether Kakuna's self-play saw near copies of the
   panels) is open (`STATUS.md` §7 risk 2).
3. **Levels do not compare across deal sets** (`UNDERSTANDING.md` §4.16): this read's `L_U` is not set beside
   0.487 (P\*, X51) as a difference. `cand_U` is the same-deal difference.
4. **P\* is one file** and is 180M steps younger than the finals; C0 (P\* + 20M at the unchanged recipe) is not
   played. The review's Z2 also named X76's 620M finals on home72 (does home72 still rise with dose while U is
   flat?). That cell is not played: the orchestrator's frame is the 460M finals. It stays cheap to add later: a
   read of those files on home72 at unit seeds 400–459 plays this read's deals.
5. **home72's reach is by proxy** (§7): no banked home72 cell of these files exists to measure it on.
6. **The deals of a unit seed are not independent draws** (games g and g + 10 share their two teams; our teams at
   seed s + 1 are Kakuna's at s: the clustering addendum's findings). The team-clustered interval covers the
   first; the `dyadic` scheme is the design-faithful one for the second, and the wider decides.

## 13. The registration's record, and amendments

Registered 2026-12-19 by agent `zreads` on the orchestrator's delegation, before any game of the read. Gate: the
static tier. Amendments: none.

**Start condition (2026-12-19, written before any game; no term of the read moves).** No game of this registration is played while a run of the X14 pilot is live: the pilot's page (`../x14_pilot_2026-12-19/SCREEN.md` §3) registers "no read game while a run is live", and the orchestrator ruled that it covers every read game. The lane starts on the orchestrator's go after the pilot's last run. Ledger 2026-12-19, CORRECTION.
