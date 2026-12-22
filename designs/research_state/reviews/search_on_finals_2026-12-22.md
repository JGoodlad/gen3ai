# Search on the finals: a load check and a design draft (review, 2026-12-22)

**What this is.** A reviewer's answer to one question from the orchestrator: can the leak-honest search that gained
+2.00 pp on the older checkpoint P\* be put on our strongest networks, and should it be? It registers nothing, trains
nothing and plays no game. It is a dated review, history once the read it drafts is registered or declined. It
follows item 5 of §5 of [`next_card_2026-12-22.md`](next_card_2026-12-22.md).

**How it was made.** On the CPU, with the GPU faulted, every process inside the CPU lane. Numbers marked **[mine]**
are measurements made for this review on 2026-12-22; their scripts and outputs are in
[`../measurements/search_on_finals_2026-12-22/`](../measurements/search_on_finals_2026-12-22/README.md) and §7 says
how each was made. They are DESCRIPTIVE: no game result was opened, and no setting was chosen from them. A
**GUESS** is a judgement with an 80 % range. Every other number names its record. The ledger wins any disagreement.

**Words.** Kakuna: Metamon's strongest public model, the goal opponent (checkpoint 34, playing its best move). U:
our three panels of teams never trained on (F forum teams, H held-out replay teams, P72 procedural teams). The
finals: X74's three nominated files at 460M steps, `rb_x74_swapdose_s7371`, `s7372`, `s7373`. P\*: the plateau
checkpoint, X26 at 280M. The swap: the recipe that replaced the entropy bonus with a pull toward a trailing copy of
the policy; the finals were trained with it. The search (S′h): the registered preset `r0s4_honest_inc@10`, exactly
as S′-HONEST played it. At each of our decisions from turn 10 it builds 8 possible worlds from what our side has
seen, plays every legal action 4 turns deep in each with the network moving both sides, scores the end with the
network's win probability, and picks the action with the best score after a penalty for leaving the network's own
choice. A departure: a decision where the search plays another action than the network. A deal: one seeded game
(teams, roles, dice), played once by each arm. pp: percentage points of win rate. MDE: minimum detectable effect,
the true gain a read calls positive four times in five. CPU-h: CPU-hours. A pin: the commit a read plays at.

---

## 0. One screen

**Loading: yes, strictly, at all three code versions, and the search runs on the finals.** The three finals load
with the strict loader at S′-HONEST's pin `e46e3ddf8`, at Z1's pin `15136b616` and on main, and the searched player
builds on each. At each version the network inside the searched player gives the same move probabilities as the raw
player, bit for bit, on 2,048 fixed positions (tolerance: the searched player's own guard, 1e-5 in a logit; measured
difference 0). At `15136b616` the search itself ran to the end on 120 banked decision states for each final, with no
error. **[mine]**

**But the pin is part of the player.** The same file plays differently at `e46e3ddf8` and at `15136b616`: the best
move differs on 4 to 6 % of searched-game positions for the finals and 8 % for P\* **[mine]**, because three fixes
to the model's hand-computed inputs landed between them (the changelog measured 8.4 % for P\* when it shipped the
third). `15136b616` and main agree bit for bit. So the read must play both arms at `15136b616`, where Z1 measured
the finals, and S′-HONEST's +2.00 pp is a number for a P\* that no current pin plays.

**Is the search still well posed? Yes, with one mechanical change that nothing licenses us to tune away.** The
search reads four things from the network: its move probabilities (the penalty), its win probability (the leaf),
and its best move for our side and for the opponent in every playout. Nothing in the preset was fitted on P\*; the
penalty weight was fitted on a 15M-step policy. The finals are much sharper (they put 99 % or more on one move at
40 % of searched positions, P\* at 5 %), so the same penalty binds 3.5 to 4 times harder. Measured on the same 114
states, the search departs from the finals on 23 % of decisions against 38 % for P\*: almost never where the
network is that sure, and as often as on P\* elsewhere. **[mine]** The search is alive, on about two thirds of
the decisions.

**The design (a draft, §3).** All three finals, each with and without the search, against Kakuna on U at
`15136b616`, on fresh deals split evenly between the files (unit seeds 3000 to 3149). Z1's raw games cannot be an
arm. Two stages: 2,700 deals, then on to 9,000 only if the gain's point is at least +0.5 pp. Positive iff the lower
95 % bound of the mean gain is above 0.

| size | MDE (95 % rule) | chance of a positive read at a true +1.0 / +2.0 pp | CPU-h | whole box, GPU down | agent cores beside training |
|---|---:|---|---:|---:|---:|
| stage 1 alone, 2,700 deals | 3.2 pp | 0.14 / 0.42 | ≈ 380 | ≈ 29 h | ≈ 3.2 days |
| S′-HONEST's size, 5,400 | 2.25 pp | 0.24 / 0.70 | ≈ 740 | ≈ 2.4 days | ≈ 6.1 days |
| **both stages, 9,000** | **1.75 pp** | **0.32 / 0.83** (with the stop) | ≈ 1,210 | ≈ 3.9 days | ≈ 10 days |

**The recommendation: run stage 1 on idle CPU lanes, behind every model lever's read, and before any more is
spent on the deployable search player.** GUESS for the gain: +1.0 pp (−0.3, +2.3); on it, a stop at stage 1 and a
positive read at 9,000 are about two chances in five each. Stage 1 is worth 380 CPU-h of lanes that are otherwise
idle, because it decides whether the search programme's next 540 to 765 CPU-h (its cost read, planned on P\*) has
a target at all. The case against is §5, and it is strong: a gain here is a player we cannot field, not a stronger
network.

---

## 1. Loading

### 1.1 What was checked, and the answer

The live searched player loads a file with `main.anchors.core_side.load_policy(…, "bare")`, the strict loader, and
hands the same object to the raw decision rule (`CorePolicy`) and to the search (`LiveSearcher`). The check ran that
exact path in three checkouts: my own worktrees at `e46e3ddf8` and `15136b616` (each built with its own Rust
library, both stamping the registered engine `port=f0fe71f6c54757b2/95;env=c0b7c649acfb48d8/130`), and main between
`98f5de5ea` and `3deee472d` (in `src/` the commits in between touch only `main/refcal` and one file of `main/x73`).

| at | the three finals and P\*: strict load | policy mode | critic | the searched player builds (`r0s4_honest_inc@10`) |
|---|---|---|---|---|
| `e46e3ddf8` (S′-HONEST's pin) | OK, loader `bare` | `eval` | win probability | yes |
| `15136b616` (Z1's pin) | OK, loader `bare` | `eval` | win probability | yes |
| main | OK, loader `bare` | `eval` | win probability | yes |

No refusal occurred, so no fix is needed. (The finals' config carries two training-only fields that the older pin
does not know, the trailing-copy coefficient and its refresh interval; its strict load passes all the same.)
**[mine]**

### 1.2 The searched player's network is the raw player's network

Two fixed sets of positions: **A**, 1,536 positions from training games of the swap line (the rows the trainer's
numerics check kept in X76's three run directories); **B**, 512 live decisions of S′-HONEST's searched games, the
first 512 of its registered re-score order, each row rebuilt from the kept game log and refused unless it equals the
row that was played. On each, two paths through one loaded file: the raw player's (`get_distribution`, one row at a
time, and `CorePolicy.decide` itself) and the search's forward (`main.policy_spectrum.qhat.logits_and_values`).

| file, at each of the three versions | raw path against the search's forward, one row at a time | against the search's forward in one batch of all rows |
|---|---|---|
| each final and P\*, sets A and B | **0 difference** in every logit and probability; the best move equal on 2,048 of 2,048 | logits within 3.7e-4, probabilities within 5.9e-5; the best move equal on 2,048 of 2,048 |

- **The tolerance is the player's own.** At every searched decision `LiveSearcher._search` re-computes the root with
  its forward on one row and fails the game by name if another action leads the acting choice by more than 1e-5 in
  a logit. On these positions that condition never holds, at any version, for any file. No position had its top
  two moves within 1e-5, so none was excluded (rule 8).
- **Batching moves the numbers a little.** The same forward on a batch of rows differs from the one-row forward in
  the fifth decimal of a probability. The root guard uses one row, so it is unaffected; inside the playouts it can
  only matter at a near-tie. It is the same for P\* as for the finals.
- **`15136b616` against main: bit-identical** probabilities for all four files on all 2,048 positions.

### 1.3 The search runs on the finals (offline, no game)

At `15136b616` the live searcher's own decision routine was run on the first 120 states of S′-HONEST's registered
re-score order, once with P\* and once with each final, each state started from the worlds the live game had
carried to it (the identity guard's `seeded` mode). **[mine]**

| check | result |
|---|---|
| the harness is the live search | at `e46e3ddf8`, P\* on the first 40 states reproduces the banked live records on every compared field (the pick, every action's value and log-probability, the root value, the search key and the build record): 40 of 40 |
| the world builder is unchanged at `15136b616` | on the same 40 states every field that does not depend on the network (the search key, the build record, searched or excluded) equals the banked record: 40 of 40 |
| the finals complete | 120 of 120 states for each final, no error: 114 searched and 6 excluded for every file, as for P\* (an exclusion depends only on what our side has seen) |
| CPU a searched decision, final ÷ P\* on the same 114 states | 1.00, 0.99, 0.92 |

### 1.4 The same file is a different player at the two pins

| file | best move differs between `e46e3ddf8` and `15136b616`, set A | set B |
|---|---:|---:|
| P\* | 178 of 1,536 (11.6 %) | 42 of 512 (8.2 %) |
| `s7371` | 162 (10.5 %) | 30 (5.9 %) |
| `s7372` | 136 (8.9 %) | 28 (5.5 %) |
| `s7373` | 156 (10.2 %) | 21 (4.1 %) |

**[mine]** The cause is on record: between the two pins the model's hand-computed inputs were corrected three
times (config versions 166 to 168: our stats, the end-of-turn amounts, the opponent's maximum HP as a belief), and
every older file "stamps through", so it runs with the corrected inputs. The changelog measured the third alone at
1,411 best-move changes in 16,785 rows of P\* (8.4 %) and called it "NOT a stamp-through in effect"
(`designs/CHANGELOG.md`, 2026-11-09). I did not bisect which fix moves which row. What follows:

- **Both arms play at `15136b616`.** Z1 read the finals there, and that the finals play "at the read pin's game and
  observation, not their training pin's" is a registered limit of the swap line's reads
  ([X72's PREREG](../measurements/x72_swap_plateau_2026-11-25/PREREG.md) §8.6). The finals were trained before all
  of these corrections (their training pin `9e97cad57` is the production pin `f4b25238d` plus the trailing copy,
  config version 161).
- **S′-HONEST's +2.00 pp belongs to P\* as `e46e3ddf8` plays it.** P\* with the search at `15136b616` has never been
  played. A comparison of the new read with S′-HONEST is across pins, deals and networks: reported, never pooled.
- **Not main.** `main.reads check-spec` counts 73 play-path files that differ between `15136b616` and main. The
  forward is identical on my positions, but a read on main is a new regime and buys nothing.

---

## 2. Is the search still well posed on this line?

### 2.1 What the search takes from the network, and where each setting came from

Read from `src/main/anchors/search_presets.py`, `search_side.py` and `src/main/value_search/`.

| quantity | how the search uses it | where its setting came from | on the finals |
|---|---|---|---|
| the move probabilities at the root | the penalty: the pick is the action with the largest (value + 0.015 × log-probability) | the weight 0.015 was fitted by L1 on 1,477 states of a 15M-step policy, graded by our own model, and read held out (`search_ledger.md` §1) | binds harder, §2.2 |
| the win-probability head | scores every playout after 4 turns | depth 4 and 8 playouts an action from the value-discrimination pilot (`design_value_discrimination.md` §7.11) | read on P\* only: V-RANK found no ranking deficit of 0.25 or more on U (`STATUS.md` goal 5); **UNVERIFIED** on the finals |
| the rollout policy | the network's best move for our side in every playout | no setting: the best move has no temperature | unchanged by sharpness |
| the opponent model | the same network's best move for the opponent | no setting; never varied (`design_search_next.md`) | a stronger network stands in for Kakuna; whether it predicts Kakuna better is **UNVERIFIED** |
| temperature | none anywhere: the raw arm, the playouts and the pick are all best-move | — | — |
| the worlds | drawn from the Smogon usage tables and what our side has seen; the network is not consulted | S′-HONEST's builder | the same code; exclusions follow the games the finals reach |
| the first searched turn | 10 | where the forensics put P\*'s gap on unfamiliar teams, and it gives the arms a shared prefix | where the finals' gap lies is **UNVERIFIED** |

So nothing in the preset was tuned on P\*, and nothing was tuned on Kakuna games.

### 2.2 The finals are sharper, and the penalty follows

At `15136b616`, on set B (positions P\* reached in searched games against Kakuna on U). **[mine]**

| | P\* | `s7371` | `s7372` | `s7373` |
|---|---:|---:|---:|---:|
| mean entropy over the legal moves (nats) | 1.01 | 0.35 | 0.34 | 0.39 |
| mean probability of the best move | 0.61 | 0.86 | 0.87 | 0.85 |
| positions with 0.99 or more on one move | 4.7 % | 41.6 % | 39.8 % | 39.5 % |
| median log-probability gap, best to second | 0.95 | 3.68 | 3.73 | 3.23 |
| what the second move's value must lead by to be played (0.015 × that gap), in win probability | 0.014 | 0.055 | 0.056 | 0.048 |

On set A (training positions) the same order holds: entropy 1.14 against 0.53 to 0.56. These are P\*'s states, not
the finals' own, so the finals may be a little less sure here than in their own games.

**What the search then does** (§1.3's 114 searched states, at `15136b616`): **[mine]**

| | P\* | `s7371` | `s7372` | `s7373` |
|---|---:|---:|---:|---:|
| departures | 43 (37.7 %) | 28 (24.6 %) | 25 (21.9 %) | 26 (22.8 %) |
| share of states with 0.99 or more on one move; departures there | 3.5 %; 0 % | 37 %; 5 % | 33 %; 3 % | 39 %; 0 % |
| departures on the other states | 39 % | 36 % | 32 % | 37 % |
| the value lead of a departure (median) | 0.075 | 0.075 | 0.082 | 0.103 |

P\*'s 37.7 % here is close to the 37.2 % of its 188,000 banked live decisions at the older pin (S′-HONEST's
record). The spread of the search's values across actions is alike for all four files (standard deviation 0.050
to 0.058), so the finals' search has as much to say; it is overruled more often. With 114 states a rate carries
about ±8 points, and a panel split (38 states each) is not quoted.

**A cross-check from the bank.** Re-scoring P\*'s own 188,429 banked searched decisions with a larger weight
(P\*'s values and probabilities unchanged; outcome-blind) gives departure rates of 37.2 % at 0.015, 26.9 % at
0.03 and 17.1 % at 0.06. **[mine]** The finals at 0.015 depart about as often as P\* would at a weight near 0.04.

### 2.3 Does anything need a new setting? My answer: no, and here is why not

- **The penalty is the only setting that moves, and it moves by itself.** It is defined on the network's own
  probabilities, so a surer network is trusted more. That is what the rule is for. Whether the finals' certainty is
  earned is exactly what the game read would test.
- **We have no honest way to re-fit it.** The only offline meter grades a search with the searched network on both
  sides, and it read search's gain at P\* as +0.0001 [−0.0097, +0.0101] while the same kind of search won +2.00 pp
  in games (`search_ledger.md`, the Priority block). Fitting the weight on Kakuna games is forbidden by the brief
  and would cost a read per value.
- **Any other weight is a second lever.** The read's one lever is the network. A weight chosen to "restore" 37 %
  departures would be a preset invented after S′-HONEST's outcome, which that registration requires us to say
  (its §8, §10), and it could not be told apart from the network's effect.
- **So the draft plays the registered preset unchanged**, and treats the departure rate as a reported fact with an
  outcome-blind floor (§3.6). If the read ends flat with few departures, a weight screen is its own registration.

---

## 3. The design (a draft for a full registration, not a PREREG)

**Working name: S′-FINALS.** The question: does each nominated final with S′h beat the same final alone, against
the real Kakuna on unfamiliar teams, on deals no read has played?

### 3.1 Arms, pin, regime

- **Six labels, three pairs.** For each final: the file raw, and the same bytes with `load.search:
  r0s4_honest_inc@10` (its sha256 as Z1's spec pins it). Both best-move, against Kakuna best-move, on H, F and P72.
- **Pin `15136b616`, both arms, one clean detached worktree.** Engine as registered above; the peer packs teams as
  Showdown does (`gen3_peer_showdown_pack_v1`) and our packer is the corrected one, as in Z1
  ([`../../tools/reads.md`](../../tools/reads.md), "OUR side's pack regime": a read's arms never split across a
  play pin). The pin predates the CPU lane, so its supervisor starts under main's `scripts/ops/cpu_lane.sh`.
- **Every unit is one game, alone in a fresh process**, deal by deal, the raw game then its searched twin
  (`per_game`), with the paired-prefix guard through turn 10 and the identity re-score, as S′-HONEST.
- **Inside the owner's limits.** The search is one ply (only our action is branched at the root), and its worlds
  are drawn from the Smogon usage tables alone.
- **The spec form passes.** A draft one-file spec of this shape was accepted by `python -m main.reads check-spec
  --pin-pending` at the pin; nothing was planned. **[mine]**

### 3.2 One lineage or three: all three, on disjoint deals

- **The candidate is three files, and Z1's level is their mean.** Two of the three files' own intervals held 50 %
  in Z1, and `s7373` read highest. Picking one file after seeing that is selection; picking one before is a claim
  about one file.
- **Three cost no more than one.** With the files held fixed (Z1's scope) the mean gain over n deals has the same
  standard error whether one file plays them all or three share them, because the deal is the unit. Disjoint deals
  are better than shared ones: three files on one deal face the same matchup, so their gains would be correlated,
  and disjoint deals cover three times the matchups.
- **What it costs is bookkeeping.** The rule `searched_play` reads one searched label and its raw twin. So: three
  specs, one a file, each a complete `searched_play` read with every guard, and the deciding number computed from
  the three records' inputs by a script frozen in the read's folder. Z1 did the same for its level
  (`z12_rule.py`). No `src/` change. (A rule that takes several pairs would be tidier; it is a rule, its tests and
  its golden record, so I name it and do not build it.)
- **Each file's own gain is reported, never decided**: at 3,000 deals a file its standard error is about 1.08 pp.

### 3.3 The deals

- **Unit seeds 3000 to 3149**, 20 deals a seed on each of three panels: `s7371` 3000–3049, `s7372` 3050–3099,
  `s7373` 3100–3149. Stage 1 is the first 15 seeds of each block; stage 2 the other 35.
- **Fresh.** No committed spec names a unit seed above 2129 and no archived cell carries one in 3000–3999 (my
  search of every `unit_seeds` field and of `~/gen3ai_archive`, 2026-12-22). The registration re-checks it by
  machine, as Z1's `unit_seeds_check.py` did.
- Used blocks today: 0–344, 400–579, 600–674, 700–784, 800–839, 900–939, 1000–1199, 2000–2009 and
  2100–2129; COOL's registration of today reserves 940–979 for its Kakuna read.

### 3.4 Why Z1's raw games cannot be the raw arm

1. **The spec refuses it.** A group holding a searched label must be `per_game`, import nothing and hold exactly
   one raw twin for it ([`../../tools/reads.md`](../../tools/reads.md) §1).
2. **A lone one-game replay is not always game G of its 20-game unit.** Kakuna chose differently in 9 of 2,100
   such replays on an identical view (the same doc, "Replay determinism"). Z1 played 20-game units; the searched
   arm must play lone games, and the paired-prefix guard needs its twin played the same way.
3. **The pairing is the design.** S′-HONEST's 0.80 pp standard error comes from playing both arms on one deal. An
   unpaired contrast of 9,000 searched games against Z1's 10,800 has a standard error near 1.5 pp on teams.
4. **The brief asks for deals no read has played.** Z1 played 400–459.

Z1's level stays a **reported regime check**: the fresh raw arm should agree with 52.36 % [50.54, 54.18] within
noise, at the same pin, engine, loader and policy mode.

### 3.5 The estimand, the rule, the power

- **G** = the mean over the three files of each file's paired gain on U (panels at equal weight; a tie counts
  half), searched minus raw, by deal.
- **Positive (GO-HONEST)** iff the lower 95 % bound of G is above 0, with every unpaired finished deal imputed at
  its worst case; **NULL** iff not, and the upper bound with the opposite imputation is below **+2.0 pp** (the
  search keeps less than its point gain on P\*); **STOP** otherwise. The interval is `searched_play`'s bootstrap
  over (panel, unit seed) units within each file. The gain has no team clustering to speak of (design effect 0.95
  to 1.05 in S′-HONEST's [addendum](../measurements/sprime_honest_play_2026-11-06/addendum_clustering/README.md)),
  and the team-clustered intervals are reported beside it.
- **No level is decided.** Goal 2b is already met by the network alone in this regime. The searched arm's level is
  reported with Z1's team clustering.
- **Reported, with the prediction written down first:** S′-HONEST's gain sat on P72 (+4.69 pp, post hoc), and P72
  is where the finals are weakest (49.39 %). A P72 gain above the other two panels' would be that pattern's first
  replication; it decides nothing.

The standard error is scaled from S′-HONEST's realised 0.80 pp at 5,097 pairs; the conservative form is
√(0.350 / n) from its discordance. Fewer departures can only lower the discordance, so both are upper guides.
Figures from `power.py` in the record folder, conservative form.

| deals (seeds a file) | standard error | MDE at the rule's 95 % | MDE at 90 % | chance of a positive read at +1.0 / +1.5 / +2.0 pp | positive iff the point ≥ | NULL iff ≤ |
|---|---:|---:|---:|---|---:|---:|
| 2,700 (15) | 1.14 | 3.19 | 2.83 | 0.14 / 0.26 / 0.42 | +2.23 | −0.23 |
| 5,400 (30) | 0.81 | 2.25 | 2.00 | 0.24 / 0.46 / 0.70 | +1.58 | +0.42 |
| 7,200 (40) | 0.70 | 1.95 | 1.74 | 0.30 / 0.58 / 0.82 | +1.37 | +0.63 |
| 9,000 (50) | 0.62 | 1.75 | 1.55 | 0.36 / 0.67 / 0.89 | +1.22 | +0.78 |
| 10,800 (60) | 0.57 | 1.59 | 1.42 | 0.42 / 0.75 / 0.94 | +1.12 | +0.88 |

### 3.6 Stopping

- **One futility look, no early success.** After stage 1 (2,700 deals) the frozen script prints the pooled paired
  point. **Stage 2 is played iff it is at least +0.5 pp.** A look that can only stop does not raise the chance of
  a false positive; it costs a little power.

  | true gain | 0 | +0.5 | +1.0 | +1.5 | +2.0 |
  |---|---:|---:|---:|---:|---:|
  | stopped at stage 1 | 0.67 | 0.50 | 0.33 | 0.19 | 0.09 |
  | positive at 9,000 | 0.02 | 0.11 | 0.32 | 0.61 | 0.83 |
  | mean deals played | 4,800 | 5,900 | 6,900 | 7,800 | 8,400 |

- **A stop at stage 1 is read as STOP-FUTILE**, not NULL: 2,700 deals cannot bound the gain below +2.0 pp.
- **The form:** six specs (file × stage), all committed at registration; stage 2's are planned only on the look.
- **An outcome-blind checkpoint** after the first 120 units a file, as S′-HONEST's: cost, exclusions against its
  bounds (H 5 %, F 13 %, P72 9 %), the paired prefix, the first re-scored decisions, and the departure rate. A HOLD
  for the orchestrator iff a guard fails, an exclusion share passes its bound, a searched game costs more than
  twice the estimate, or the pooled departure rate is below 10 % (the search would be nearly off; expected ≈ 23 %).
- **It gives way.** The queue is deal by deal and resumable; a model lever's Kakuna read takes the lanes when it is
  ready, and units in flight finish.

### 3.7 What each outcome changes

| outcome | what it means | what changes |
|---|---|---|
| **GO-HONEST** | the search adds wins to the strongest networks, a second and much sharper set of files | the search programme's cost read and the deployable player (Q19) are re-aimed at the finals; the searched finals' level is quoted with its regime as a PLAYER's number. No baseline, recipe or nomination moves |
| **NULL** | the search keeps less than its P\* gain on a surer, stronger network | W13 is a result about P\* at an older pin; Q19's game stage on P\* is not played, since the player it would deploy is P\* + S′h at 51.5 %, below the finals alone at 52.4 % (two reads, two pins: a guide, not a contrast); a weight screen may be drafted |
| **STOP-FUTILE** (stage 1) | no sign of a gain at 2,700 deals | as NULL for Q19's queue position, without NULL's claim |
| **STOP** (9,000) | between | nothing; no re-run without a new registration |

---

## 4. Cost

**Why the banked costs transfer.** The finals and P\* are the same architecture (one signature,
`gen3_mon_tied_gain_v1`; their configs differ in training-only fields and two arithmetic settings), and a
searched decision cost the same CPU for a final as for P\* on the same states (ratios 1.00, 0.99, 0.92, §1.3). The
world builder never consults the network. What differs is the games: on Z1's deals the finals' raw games ran 48.3
turns against P\*'s 45.8, 5.4 % longer **[mine, from Z1's cell summaries]**, and a late decision costs more than an
early one. I scale a searched game by 1.10 (GUESS, 1.00 to 1.25). No self-play timing was needed.

**Per deal:** a searched game 6.64 CPU-min × 1.10 and its raw twin 0.60 (S′-HONEST's README and PREREG §11), so
≈ 7.9 CPU-min; plus 25.8 CPU-h once for the identity re-score of 600 decisions (200 a file).

**Rates:** the whole box at 14 units cleared ≈ 13 CPU-h a wall hour in S′-HONEST; the agent cores at 6 units beside
a pinned training run ≈ 5 (the searched-cost draft §6).

| | CPU-h (range over the game-length GUESS) | whole box while the GPU is down | agent cores beside a live run |
|---|---:|---:|---:|
| stage 1, 2,700 deals | 380 (350–430) | 29 h (27–33) | 3.2 days (2.9–3.6) |
| 5,400 deals | 740 (680–830) | 2.4 days | 6.1 days |
| both stages, 9,000 deals | 1,210 (1,110–1,360) | 3.9 days (3.6–4.4) | 10 days (9.3–11.3) |

- **The whole-box shape exists only while nothing trains and no GPU lease is held.** The card is faulted today and
  comes back with a reboot, after which H1's last fork, H2 and COOL train. Plan on the agent cores.
- **Six units on the agent cores for days is not free for the agents.** Beside a live run every other heavy job
  queues for the same slots; the searched-cost build waited 12 to 47 minutes a chunk in that state.
- **Agent work:** a full registration (S′-HONEST's ran to 79 KB), three or six specs, the frozen pooling script
  with its hand check, and the operating of a multi-day lane.

---

## 5. The recommendation, and the case against it

**Run stage 1, on idle CPU lanes only, strictly behind every model lever's read. Do not run it at `e46e3ddf8`. Do
not change the preset.**

**Why.** The lanes are idle. The search is alive on the finals (§2.2). And the result steers a larger spend: the
search programme's next step is a 6,900-deal game read of a cheaper preset on P\* (540 to 765 CPU-h, the
searched-cost draft), and after it a deployable player. P\* is no longer the network we would deploy. If the
search adds nothing to the finals, that work has no target; if it adds something, it should be aimed at the
finals. Stage 1 is the cheapest step that can say either.

**What I expect. GUESS:** a gain of +1.0 pp (−0.3, +2.3). The search departs three fifths as often as it did on
P\*; the finals are 3.6 pp stronger, so there is less to find; S′-HONEST's +2.00 is one read's point with a
lower bound of +0.34. Against that, the departures that survive the penalty carry larger value leads. On this
guess, read as a normal spread: a stop at stage 1 0.37, a positive read at 9,000 0.39, NULL 0.13, STOP 0.10
(`power.py`).

**The case against, as strongly as I can make it.**

1. **A gain by search is a player, not a network.** The owner's direction is model-first. A positive read changes
   no weight, moves no baseline and nominates nothing. Its number cannot be fielded: replayed through Showdown's
   turn timer the searched player forfeits 16.2 % of its games, and a searched game costs 6.6 CPU-min. It cannot be
   taught back either: both distillations of the search's choices into P\* read NOT-DELIVERED (X65, X66). Goal 2b
   is already met by a network alone. The best case is a thicker margin for a player that exists only in our lanes.
2. **It is underpowered for what we expect.** At a true +1.0 pp the staged read is positive one time in three and
   stops at stage 1 as often; the rest is NULL or undecided. The likely result is one more flat read, at 380 to
   1,210 CPU-h and up to ten days of saturated agent cores.
3. **A null would not mean what it seems.** The penalty binds 3.5 to 4 times harder for a reason that has nothing
   to do with whether lookahead helps a strong network. "Search does not help the finals" would really be "this weight,
   fitted on a 15M-step policy, does not". And the comparison with S′-HONEST crosses a pin that changed 8 % of
   P\*'s moves.
4. **A positive would be over-read.** "Goal (b) by a wider margin" would be quoted for a non-deployable player
   against one opponent, when S′-HONEST's own level did not survive clustering on teams.
5. **The gain may be one panel's.** S′-HONEST's was detected on P72 alone, post hoc. A replication that again
   lives on procedural teams tells us about that generator as much as about search.
6. **The lanes have other uses.** A Kakuna precision read for COOL or H1, if either reads ahead, is model work and
   outranks this. A registration as heavy as S′-HONEST's also costs a day or more of agent attention.

**Why I still recommend stage 1.** Points 1 and 4 are about what a positive would be worth, and the answer here is
"a decision about Q19, not a claim". Point 2 is why it is staged. Point 3 is why a flat result is recorded as
STOP-FUTILE with its departure rate, not as a verdict on search. Point 6 is why it runs only on idle lanes and
yields. If the orchestrator weighs point 1 as decisive, the consistent alternative is not to run this and also to
close Q19's game stage, because that stage has the same weakness on a weaker network.

**Something cheaper first?** The only zero-game check that bears on it is done here: the search loads, runs and
still departs on the finals. No offline meter is trusted for a search gain, so the next cheaper step is stage 1
itself.

---

## 6. Findings and limits

1. **FINDING (the pin is part of the player).** §1.4. Any search number is tied to its pin's forward. S′-HONEST's
   gain was measured before config versions 166 to 168; P\* + S′h has not been played under the current forward.
2. **FINDING (the bank's states are P\*'s).** Every position and state I used from S′-HONEST came from P\*'s games
   against Kakuna. I opened decision records only, never a result, and chose no setting from them. The brief allowed
   a self-play timing instead; the live searched player has no in-house opponent (`main.anchors` plays external
   peers only), and the cost did not need one. The offline search check used 56 CPU-min.
3. **FINDING (the searched-cost draft's deals are taken).** Its reserved unit seeds 800–914 now overlap G3's
   Kakuna spec (800–839) and H1's (900–939). The draft is unregistered; its block must be re-drawn.
4. **FINDING (no in-house game path for the searched player).** A searched game can only be played against a
   Metamon or Foul Play peer. A cost or smoke check of the searched player without an external opponent needs an
   in-house peer for `main.anchors`, which is not built.
5. **FINDING (three files need three specs).** §3.2. The pooled decision lives in a frozen script, not in a rule.
6. **FINDING (a batch changes the forward's last digits).** §1.2. The search's forward on a batch differs from the
   one-row forward by up to 6e-5 in a probability. The root guard is on one row; no guard covers the playouts. It
   is the same for P\*, so it was S′-HONEST's regime too; the identity re-score holds a read to it.
7. **UNVERIFIED:** which of the three input corrections moves which decision (not bisected); the finals' value head
   on unfamiliar teams; the departure rate in the finals' own games (mine is on P\*'s states, 114 of them); a live
   searched game of a final (no game was played: the live path is S′-HONEST's plus the load and forward checked
   here); that a searched game of the finals costs 1.10 times P\*'s; the discordance of 0.35 for the finals; that
   Kakuna's peer code and environment are unchanged at registration; the unit-seed check beyond my search; every
   GUESS.
8. **Not done, by the brief:** nothing registered, no game, no GPU, no `src/` change. My two pin worktrees were my
   own and are removed; the checkouts under `gen3ai-reads` were not touched.

---

## 7. Sources, and how the new numbers were made

- **S′-HONEST:** [README](../measurements/sprime_honest_play_2026-11-06/README.md), its
  [PREREG](../measurements/sprime_honest_play_2026-11-06/PREREG.md) §3, §9, §11 and the clustering addendum. **Z1:**
  [`verdict.log`](../measurements/z12_nominated_level_2026-12-19/record/verdict.log) and its spec. **The searched-cost
  draft and the timer:** [`DRAFT_PREREG.md`](../measurements/searched_cost_2026-11-09/DRAFT_PREREG.md) §3 to §6.
  **The search's parts and L1's fit:** [`search_ledger.md`](../../endstate/search_ledger.md) §1, §6.4 and its
  Priority block. **The input corrections:** `designs/CHANGELOG.md` (2026-11-09, config versions 166 to 168) and
  `src/agents/model/model_version/migrations.py`. **The pack regime, per-game units and the lone-replay
  finding:** [`reads.md`](../../tools/reads.md) §1, §3, §4.
- **The record folder** ([README](../measurements/search_on_finals_2026-12-22/README.md)): `sf_check.py` (the load,
  parity, cross-version and offline-search checks), `bank_stats.py` (S′-HONEST's banked decisions),
  `search_stats.py`, `power.py`, and their outputs under `record/`.
- **Loading and parity:** `sf_check.py parity` in each checkout, one torch thread, CUDA hidden, through main's
  `scripts/ops/cpu_lane.sh`; `sf_check.py xver` compares the per-position probabilities across checkouts.
- **The offline search:** `sf_check.py search` calls `main.value_search.live_identity`'s own pieces (the sampled
  records in registered order, the scorer, the seeded carry, the root replay) and then `LiveSearcher._search`,
  with the file's own best move as the acting choice. It never calls the self-referee.
- **Game length:** the `mean_turns` of every counted cell under Z1's state, weighted by games, U panels only.
- **Power:** `power.py`; normal approximation; the staged rows are a simulation of 200,000 draws on a fixed seed.
