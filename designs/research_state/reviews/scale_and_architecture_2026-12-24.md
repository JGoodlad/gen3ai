# Is network depth what limits us, and should we start a mega run? (architecture and scale review, 2026-12-24)

> **What this is.** A dated review for the owner's questions after
> [`sota_review_2026-12-24.md`](sota_review_2026-12-24.md): is network depth really what limits us, should we start a
> very large training run, are the other agents' architectures and training scale in the same ballpark as ours,
> are they entity architectures, and are we over-specialised.
> It is a SNAPSHOT and is never updated. It registers nothing, launches nothing and moves no baseline or view; the
> ledger wins any disagreement. Every plan in §3 is a proposal.
>
> **How it was made.** On the CPU on 2026-12-24, with the card committed to COOL (about 17 hours, by the
> orchestrator's brief). No game was played and nothing was trained. No record or log of COOL, H1, H2 or R1 was
> opened. H1's and H2's verdicts landed on main while this was being written; they are quoted from `STATUS.md` §4 in
> the two places that name them and changed no number here.
> - **Our side:** the TensorBoard rows and sidecars of nine finished runs, read through `main.ops.run_ref`
>   (`scalar_events`, own rows only); the archived GPU cells of 2026-10-19 and 2026-12-18; a CPU build that counts
>   parameters at other widths. Method and run names are in §4.
> - **Their side:** web pages only, read by three read-only sub-agents and in part by me. Nothing was cloned or
>   downloaded. Birch has no licence: it is described here, and no line of it is copied.
>
> **How each claim is marked.** **MEASURED**: read from our own records or cells. **[V]**: I fetched the primary
> source. **[S]**: a sub-agent fetched it and I did not. Every fetch went through a tool that summarises, so a
> quotation may be a paraphrase. **INFERRED**: arithmetic on stated figures, shown. **ESTIMATE**: a cost or speed
> derived from measured parts. **GUESS**: a judgement of mine. **NOT STATED**: the source is silent.
>
> **Words.** A *step* is one decision of the network being trained (one row it learns from). A *game* is one battle.
> A *pass* (epoch) is one sweep of the learner over a batch of collected rows. P\*: the X26 run at 280M steps. The
> nominated finals: X74's three files at 460M steps. U: our three panels of unfamiliar teams. Kakuna: Metamon's
> strongest public model. The cross: the in-house meter, a file against seven frozen references on U. pp: percentage
> points of win rate. GPU-h: hours of our RTX 3080 Ti. bf16: 16-bit floating point in the trunk.

---

## 0. The answers, in plain language

**1. Is network depth what limits us? Nothing we or anyone else has measured says so, and nothing rules it out.**
- Our network is the smallest in the field: 2.61M parameters, three attention rounds 128 wide. The Gen 3 self-play
  agents run 4.7M to 21.9M and five to twelve layers (§1).
- Our capacity reads are flat, but none of them tests the question. Three grew a network that had already
  plateaued and trained it 20M to 70M steps more; one trained a 6.26M network from scratch to 100M steps (2.4M
  games) at about half the learning rate, on a meter that cannot see less than 3 pp (§1.4).
- Nobody outside has shown that size is what matters either. No self-play Pokémon agent publishes a size ablation.
  Loxias's largest Gen 1 network is 27 rating points above the next size down, inside both error bars. Birch
  dropped a 21M network for a 4.7M one because the small one ran three to five times faster and played better.
- **What separates us more clearly is fresh data.** They train on 3 to 50 times more games (§2.2), and they look
  at each decision once where we look at it ten times. Our own gauge says our updates are now mostly noise.

**2. Are we in the same ballpark? In design yes; in size at the small end; in games no.**
- **Games, measured for the first time:** the nominated finals trained on **10.57M games and 460M decisions in
  98 GPU-hours** (§2.1). MissingNo.Zero trains 100M+ games a model, Loxias 150M+ games for a large run, Pokérus
  claims 5 billion.

**3. Are they using an entity architecture? The two Gen 3 agents with a public method are, as we are. Kakuna is
not.**
- In Birch and in Loxias a token is a Pokémon or a move, and the action is read out by scoring the token of the
  move or of the Pokémon to switch to (§1.5). That is our shape.
- Kakuna reads each turn as text and numbers, treats the battle as a sequence of turns, and picks one of 13 flat
  actions.
- What differs is what rides on the tokens. Theirs carry identities and tracked state. Ours also carry computed
  damage, speed and knock-out odds, relation biases between tokens, and priors from usage tables. Nobody else
  feeds a damage calculation; Birch's author lists the missing move type and power as a known gap.
- And yes: the agents ahead of Foul Play on the Arena whose method is public are plainer and bigger than ours
  (8.6M and 21.9M), on 3 to 14 times the games.

**4. Are we over-specialised? The evidence does not say so. It does not clear us either: the comparison that
would decide it has never been run.**
- **The hand-computed physics is small.** It has 13,429 parameters and is 7 % of the learner's arithmetic. The
  costly parts are ordinary tokens: the 32 history tokens are 39 % and the 13 threat and hypothesis seats 14 %
  (§1.6).
- **For the specialisation:** per decision trained, the full network learns far faster than a plain entity
  network (25 pp ahead at 5M steps, 14 pp at 15M), and at the plateaus, at about equal games, it is still 7 to
  10 pp ahead against Kakuna.
- **Against it:** at equal GPU time at 15M the plain toy won by 6.5 pp, because it runs 3.3 times as fast. The
  lead per step shrinks with training. The two belief parts measured alone bought nothing per GPU-hour, and the
  belief stack memorises our team pool.
- **Untested:** a plain network given the same GPU budget per step as ours. The toy was 1.42M parameters and a
  quarter of our cost. For what ours costs, a plain entity transformer could have about 4M parameters with our
  history tokens, or 9M to 14M without them (§2.7, ESTIMATE). That is the case the owner fears, and no record
  shows it either way.

**5. How do they get so much more on one card? Not by a faster simulator.**
- In October MissingNo.Zero ran at 1,204 decisions a second, which is our speed today (1,364). It now runs at
  25,300 on one RTX 5090 [V]. Its write-up names what moved it: thousands of battles in one inference batch, 16-bit
  inference, a single stacked forward for the opponent pool, and training on about half the rows.
- **Our bottleneck is the GPU, and most of it is repetition.** 58 % of a cycle is the update, which sweeps the
  same 98,304 rows ten times. Another 22 % is waiting on about 21 small inference calls per step of 256 battles.
  The Rust simulator is 9 % (§2.3).
- **Reachable on our card at the present network: about 2 times with flags that exist, about 3 times with one
  small build, about 5 times at the floor (§2.5). Not 40.** The rest of their lead is a card about twice as fast,
  up to five times our CPU threads, and designs built around one large batch.

**6. Should we start a mega run now? No. The one thing a mega run multiplies is a slope, and we have none.**
- On our best line, 160M more steps moved the Kakuna score by +0.34 pp per 80M [−0.27, +0.94] (X76). From scratch,
  150M more steps moved it +0.04 pp per 100M (X75). A run ten times longer on the same recipe and network buys
  ten times a number that reads as zero.
- A mega run becomes worth its weeks when one test leg shows the score still rising at its end, and when we know
  which network to scale. §3 prices the routes.

**7. The first step: PLAIN-1, then GROW-1.**
- **PLAIN-1** (§3.4) is the smallest experiment that can show whether our specialisation is a head start or a
  ceiling. A plain entity transformer with our history tokens, sized to cost what our network costs per step
  (256 wide × 3 rounds, 3.87M parameters), three seeds from scratch, against the three banked production runs at
  the same steps. Because the costs match, the same steps are also the same GPU hours and the same games. About
  70 GPU-h to its decision at 100M steps. It needs no build: the flags exist and the command resolves. Its first
  hour is the GPU profile of §2.6, so it can start when COOL ends.
- **GROW-1** (§3.5) answers the depth question at the level we play at now: the nominated finals distilled online
  into a larger student, then trained on. 45 to 75 GPU-h, after a build of 4 to 8 agent-days that can start on the
  CPU now. PLAIN-1's 100M look picks the student: the wider network of our design if the head start holds, the
  plain one if it does not.
- A mega run is proposed only if one of the two shows a score still rising.

---

## 1. Architecture, side by side

### 1.1 The Gen 3 self-play agents

| | **ours** (production; the nominated finals) | **Birch's Brew** (`cs` default, `cs2` released) [S, part V] | **Loxias** `xl`, Gen 3 [V] |
|---|---|---|---|
| **inputs** | 64 tokens: 12 Pokémon, 3 board, 4 own-move seats, 12 opponent-threat seats, 1 hypothesis tail, 32 event seats; built from a 2,845-number observation | 22 tokens at the decision: 1 value, 1 history summary, 11 request (header, 4 moves, 6 own Pokémon), 9 state (field, 2 actives, 6 foes) | "move tokens, own-Pokémon tokens, a global token"; contents and count NOT STATED |
| **history** | the last 32 public events, one token each, in every attention round (half the tokens) | the log lines since the last decision are encoded into one vector per decision; a causal stack attends over the last 32 decisions | **none**: "pure embedding of the current state - no direct history" |
| **hidden information** | a belief stack: opponent species, moves, items, spreads, Hidden Power type, from Smogon tables and what was revealed | revealed facts only; no beliefs, no usage statistics | public state only; NOT STATED beyond that |
| **hand-computed features** | **the damage operator** (damage, knock-out probability, speed order, recovery, end-of-turn residuals per pair), **15 edge families** as attention bias, effective stats | **none**: no damage, type chart or speed comparison; the author lists the missing move type and power as a gap | NOT STATED |
| **trunk** | 128 wide × 3 rounds, 4 heads, feed-forward 256 | 256 wide, 4 heads, feed-forward 768; `cs`: 2 + 2 + 1 layers; `cs2`: 2 + 4 + 5 | 384 wide × 12 layers |
| **heads** | pointer over legal moves and switches; win-probability value; an opponent-action auxiliary head; belief heads | pointer (key and query); win / draw / loss value; no auxiliary head | one logit per move token and per own Pokémon token; value from the global token; opponent-action head |
| **parameters at play** | **2,609,183** (2.51M without the belief auxiliary readout) | 4.68M (`cs`); 8.62M (`cs2`, the released weights) | **21.9M** |
| **loss** | clipped PPO (0.15); the swap line adds 0.05 × KL to a trailing copy of the policy in place of the entropy bonus; win/loss reward only, no discount, λ 0.8 | clipped PPO (0.2) + 0.1 × KL to the data policy + a decaying KL to a "half moves, half switches" magnet; win/draw/loss reward only, λ 0.5 | "PPO self-play" + cross-entropy on the opponent head; values NOT STATED |
| **fresh rows per update** | 98,304 (256 battles × 384 steps), every row used | default 16,384 games an iteration, both seats; only the top quarter by absolute advantage is trained | NOT STATED |
| **passes over each row** | **10** | **1** | NOT STATED |
| **learning rate** | adapts to hold the policy change per update near a target | a power-law decay to 5e-6 | "stepped down when evaluation scores plateau" |
| **opponents** | up to 20 past snapshots of itself, plus scripted bots for a tenth of the games; only our seat is trained | the main run: the current network on both seats, both trained. The released weights: an exploiter leg against six frozen checkpoints | a league: past versions of smaller models, past and current versions of this one, heuristic bots, other nets |
| **teams** | 719 pool teams | 4,863 Gen 3 OU teams, sampled by a bandit (Exp3) over teams; the released leg used 136 unusual teams | a third random battles, a third generated OU teams, a third real OU teams |
| **played weights** | the last checkpoint | a running average (0.961 to 0.99 an iteration) | NOT STATED |
| **how each size was reached** | one size, from scratch | from scratch | **staged**: each size starts from the last by online distillation (2 to 10M games), then PPO with an anchor to the distilled checkpoint annealed 1 → 0 (2 to 5M games), then plain PPO |

### 1.2 The other systems the owner named

| | **MissingNo.Zero** (Gen 9; six random-battle formats) [V gist, S rest] | **Metamon Kakuna** [S] | **Ataraxos** (Stratego) [S] | **Generals.io agent** [S] |
|---|---|---|---|---|
| **inputs and history** | not published; "native per-turn features" are computed in Rust | text and numbers per turn (the paper's form: 87 words and 48 numbers); a causal transformer over up to 128 turns | 93 tokens (92 squares + value); 455 hand-built board channels plus the last 32 moves | 36 to 64 map patches + 3 tokens; 24 channels plus a 7-step delta history; hand-built memory channels |
| **hand-computed features** | some (not listed) | no damage calculation | many summary channels | many |
| **trunk** | a transformer; Gen 1 model 64 wide × 4 layers; final width and depth NOT STATED | turn encoder 168 wide × 10 layers, then 900 wide × 10 layers | 384 wide × 8 layers | 448 wide × 7 layers |
| **parameters** | 10.5M and 10.7M | 142M | 14.7M | 15.35M |
| **loss** | PPO; details not published | offline actor-critic: filtered imitation plus a Q term | clipped PPO + KL to the data policy + a decaying magnet | clipped PPO, decaying entropy bonus |
| **fresh rows per update** | 133,000 to 240,000, about half trained | not applicable (a stored data set; batch NOT STATED) | about 5M, the top quarter trained | about 2.1M, the top quarter trained |
| **passes** | NOT STATED | many (offline) | 1 | 1 |
| **opponents** | a pool of 20 past versions; only its own seat is trained | none (offline) | the current policy only | the current policy only |
| **search at play** | a short look-ahead | none | yes | none |

### 1.3 Which differences plausibly matter, and what our ledger says about each

Ranked by how much I think each could matter to play on unfamiliar teams (JUDGEMENT), with the dose at which we
have tested it.

| # | difference | ours against theirs | our ledger | tested at |
|---|---|---|---|---|
| 1 | **fresh data per update, and passes** | 98,304 rows × 10 passes, against 0.13M to 5M rows × 1 pass where the count is stated | five passes from scratch: not ahead at 50M and stopped (Q5-N, −1.54 pp [−4.99, +1.91], matched steps). Four times the rows per update: designed (BATCH-LONG), never run. An advantage filter: never built | 50M steps; the large-batch form never |
| 2 | **games** | 10.6M against 32M+ to 5B | on both lines more steps read flat against Kakuna (X75, X76) | to 350M and 620M steps, **at this network and this recipe only** |
| 3 | **network size and depth** | 2.61M, 3 rounds, against 4.7M to 21.9M, 5 to 12 layers | flat four times (§1.4) | plateau grafts of 20M to 70M; from scratch to 100M |
| 4 | **team breadth** | 719 teams against 4,863 (Birch) or thirds of random, generated and real (Loxias) | flat or behind in every form (D1, D3, N1-P, X63, G3, BOUNDARY-1) | 20M forks; from scratch to 50M |
| 5 | **the learning-rate schedule** | adaptive against a decay toward zero | COOL, running | pending |
| 6 | **the played weights** | last checkpoint against a running average | AVG: three checkpoints, +0.52 in-house pp [−0.28, +1.33], not separated | the per-update average is not built |
| 7 | **opponents** | a pool of past selves against the current policy alone, or a league | every pool lever null, the opponents' sampling temperature included (H1, `NOT-AHEAD`, 2026-12-24); no pool-free arm | 20M forks |
| 8 | **history** | 32 event tokens against none (Loxias) or learned summaries (Birch) | never isolated; it is 37 % of our learner's arithmetic | never |
| 9 | **hand-computed physics** | the damage operator and edges against none (Birch) | the end state passed as a bundle; the toy without most of it plateaued 7 to 10 pp lower against Kakuna | bundle only |

Rows 8 and 9 cut the other way from the rest: we carry more structure than they do. That is the likely reason a
2.61M network holds Kakuna level at all, and it is also why "parameters" compares badly across these agents. A
fairer unit is trunk arithmetic per decision, in millions of floating-point operations: about 2 × trunk parameters ×
tokens (ESTIMATE). Ours is 57 (MEASURED, 3 rounds of 18.9; 95 with the operator, the edges and the beliefs), Birch
`cs` about 110 and `cs2` about 230, Loxias `xl` between 500 and 1,300 depending on its unstated token count,
Ataraxos about 2,700. **By that unit we are 2 to 20 times smaller than
the Gen 3 agents, not 2 to 8.**

### 1.4 What our capacity nulls show, exactly

| read | what was changed | where and for how long | result (90 %) | what it cannot say |
|---|---|---|---|---|
| X47 | depth 2 → 4 rounds, new rounds starting as identity | the **toy** (1.42M) at its plateau, +70M steps | −0.88 pp [−3.20, +1.44] in-house, UNDECIDED | nothing about production, about a network grown before its plateau, or about a longer dose |
| N4 | trunk feed-forward 256 → 1,024 | the toy at its plateau, +70M | +0.46 pp [−0.28, +1.20] in-house; the new units moved only as far as drift | the same; "weak evidence about production's width" by its own record |
| X48 | per-token-kind copies of the feed-forward | production at P\*, +20M | −0.55 pp [−1.32, +0.21] in-house; "experts not engaged" | no added width at all |
| BOUNDARY-1 W, Z3 | 128 → 256 wide, from scratch (6.26M) | 100M steps (2.37M games a run), three runs, at 0.47 × the control's learning rate | in-house +0.39 pp [−3.55, +4.32]; Kakuna on U −0.52 pp [−3.90, +2.87] | anything under 3 pp; anything past 100M; width apart from the halved learning rate |

**So: two grafts onto a plateaued toy, one regrouping of existing weights, and one from-scratch read at 2.4M games
with a 3 pp blind spot.** Loxias's large runs are 150M+ games each, sixty times that dose. The ledger also holds one
observation in favour of capacity: at their plateaus the full network beats the stripped toy by 7.3 to 10.5 pp
against Kakuna (`UNDERSTANDING.md` §4.9), though that contrast bundles history, depth, seats and the damage
operator. And one against "parameters": dropping the flat policy tower, 41 % of the parameters, cost nothing
detectable at 50M (Q6-N).

### 1.5 Entity or not, system by system

"Entity" here means: one token stands for one game object (a Pokémon, a move, a board square), and attention
relates the objects to each other.

| system | entity tokens? | what one token is | how an action is read out | history or current state | relations and hand-computed inputs | read from |
|---|---|---|---|---|---|---|
| **ours** | **yes** | a Pokémon (12), a side or the field (3), one of our moves (4), an opponent threat (12), a hypothesis tail (1), a past event (32) | a pointer: one score per move seat and per bench Pokémon | 32 event tokens | **computed**: damage, knock-out odds and speed on the tokens; 15 pair-physics families as attention bias; beliefs from usage priors | our code |
| **Birch's Brew** | **yes** | each of our 4 moves and 6 Pokémon (from the request), the field, each active, each of the 6 foes; plus one value token and one history summary | a pointer: a query from our active's token against a key from each legal move's or switch target's token | a learned vector per past decision, 32 back, through causal attention | **none computed**; tracked state only (boosts, volatiles, side conditions) | its code [S; sizes V] |
| **Loxias** | **yes** | "move tokens, own-Pokémon tokens, a global token"; the rest NOT STATED | "one logit per move token", "one logit per own Pokémon token" | **current state only** | NOT STATED | the author's page [V] |
| **MissingNo.Zero** | NOT STATED | a transformer; the encoding is deliberately unpublished | a policy and a value | NOT STATED (a recurrent variant is mentioned) | "native per-turn features", unspecified | its write-up [V] |
| **xTimeCrystalBot** | **no** | a stream of history tokens plus a "snapshot token" of tracked state | NOT STATED | the whole game | "matchup features are critical" | the author's thread [S] |
| **Pokérus** | NOT STATED | "transformer" | NOT STATED | NOT STATED | "only what's revealed"; no usage statistics | the author's thread [S] |
| **Metamon Kakuna** | **no** | the words and numbers of one turn's observation, pooled to one vector a turn; the sequence is turns | a flat choice among 13 actions from an MLP | up to 128 turns | none computed | its configs and paper [S] |
| **Ataraxos** | yes, spatial | a board square (92) and a value token | a key and query product over squares | the last 32 moves as input channels | many hand-built channels | its paper [S] |
| **Generals.io agent** | yes, spatial | a 3 × 3 map patch, a value token, two scalar-history tokens | a 9-way choice per cell | hand-built memory channels | many hand-built channels | its paper [S] |

**So the shape is shared and the content is not.** Among the Pokémon agents, Birch and Loxias are entity
transformers with pointer readouts, as ours is. We are alone in computing the game's physics for the network.
The two board-game agents hand-build far more input channels than Birch or Loxias do, so "plain inputs, big
network" describes the Pokémon self-play agents, not the field's strongest systems in general.

### 1.6 Every specialised part of our network, with its cost and what it bought

Parameters and arithmetic shares are MEASURED on the CPU (the component table of 2026-10-16,
`design_compute_efficiency.md` §1.2 and §1.3: production's learner, forward plus backward, counted matrix
arithmetic; CPU time is profiled time, which inflates code made of many small operations). The rows sum to the
whole network: 2,609,183 parameters.

| part | parameters | share of the learner's arithmetic | CPU time: update / inference | could a transformer learn it from the same inputs? | what the ledger says it bought, and at what dose | kind |
|---|---:|---:|---|---|---|---|
| **damage operator** (incoming rows, content, recovery and fact rules) | 10,589 | 0.5 % | 6.5 % / 12.8 % | yes in principle: stats, types, items and move identities are in the observation. It is a table-and-product formula over pairs, which is slow to learn | never ablated on the current network. Dependence only (older networks, 9.6M to 40M): zeroing it flips 65 % of choices | **a head start**, size UNKNOWN |
| **edge families**: 15 pair-physics tensors as attention bias | 696 | 6.7 % | 35.4 % / 32.4 % | yes: they are functions of the operator's output | never ablated. Dependence grew 1.6 to 2.7 times from 9.6M to 40M (older networks) | a head start, UNKNOWN |
| move resolution, speed physics, exact knock-out odds, hazard and end-of-turn facts | 2,144 | ≈ 0 % | 0.3 % / 0.8 % | yes | only inside the end-state bundle: +0.60 pp [−0.72, +1.92] against the older network at 15M | a head start |
| **belief stack**: four belief heads, the hidden-opponent pool, hypothesis tokens, the usage-table prior | 531,750 | 7.8 % | 5.7 % / 14.0 % | what was revealed, yes. **The usage-table priors, no**: they are outside information, and a plain network can only learn its own training pool's habits | hypothesis tokens: equal per step, **−5.9 pp per GPU-hour** at 15M. Told the true hidden facts: nothing detectable at 15M to 18M. The prior mixed in against Kakuna on U at the plateau: ±1.5 pp, not detected. Its learned part zeroed: −5.2 pp on pool teams, −0.4 pp on ladder teams (an older network at 103M): it memorises the pool | **information the others lack**, with a measured value to the policy near zero. Its use is to search |
| opponent threat seats (12) and the hypothesis tail (1) | 9,600 | 13.9 % | 0.2 % / 0.4 % | they present the beliefs and the operator as tokens | never ablated | a head start at a generic cost |
| **history**: 32 event tokens | 25,824 | **38.6 %** | 0.7 % / 0.7 % | it is not a computed feature: it is information a current-state network does not have | never isolated on the current network; the count of 32 was never sized | **information** (Birch has it; Loxias does not) |
| opponent-action auxiliary head | 24,832 | 0.6 % | 0.2 % / 0.3 % | Loxias has the same head | no strength read | a training signal |
| per-kind parts | 0 | | | | the per-kind feed-forward experts read NO-GO (X48) and are off | not in the network |
| ride-along heads | 0 of the 2.61M (X26's runs only, detached) | at most 1.5 % of an X26 update | | | neutral by construction | not in the network |
| **the plain entity core**: 19 tokens through the trunk, the static per-Pokémon tokens, the pools, the policy tower, the pointer, the critic | 2,003,748 (the tower 1,117,952) | 31.6 % | | | this is what the T-ENT toy is, at two rounds | generic |

- **By parameters, 23 % of the network is specialised** (605,435), and 88 % of that is the belief stack. The
  physics is 13,429 parameters.
- **By arithmetic, 68 % of the learner is not the plain core**, and most of that is tokens: history 39 %, threat
  seats 14 %, beliefs 8 %, physics 7 %. The third trunk round is 23 % and overlaps all of them.
- **On the GPU the per-part split is UNMEASURED** (backlog T44; §2.6 cells 5 and 6). What is measured: the whole
  update tracks counted arithmetic (production against the toy 4.56 times in time, 4.67 in arithmetic), the third
  round costs +15.5 % of an update, and the hypothesis tokens +12.7 % on the older surface.
- **On the CPU the physics is the cost**: 42 % of an update and 46 % of inference. That is why our CPU
  evaluations and search run at a thirteenth of the toy's speed.

### 1.7 What the plain toy supports, and what it does not

T-ENT is the plain entity transformer we have: 19 tokens (12 Pokémon, 3 board, 4 own moves), two rounds 128 wide,
1.42M parameters, no damage operator, no edges, no beliefs, no threat seats and no history. It runs at 5,075 steps
a second against production's 1,364 to 1,697.

| comparison | result | what it is |
|---|---|---|
| equal steps, 5M | production +25.5 pp [+23.0, +28.0] | in-house, 2026-10-16 |
| equal steps, 15M | production +14.1 pp [+11.0, +17.2] | in-house |
| equal GPU time at production's 15M (the toy at about 47M) | **the toy +6.5 pp [+4.5, +8.4]** | in-house |
| the plateaus: the toy at 290M, P\* at 280M (about equal games; P\* used 3.5 times the GPU hours) | **P\* +7.3 pp (forum teams) and +10.5 pp (our teams)** against Kakuna, both detected | `UNDERSTANDING.md` §4.9 |
| equal GPU time beyond 15M | never read (backlog X33; the checkpoints exist) | |

**It supports:**
- Specialisation is a large head start per decision trained, and the head start shrinks as training goes on.
- Against a plain network of this small size it is not a ceiling. At about equal games the full network
  plateaus 7 to 10 pp higher, and the toy had stopped climbing by its own plateau rule after about 16 GPU-hours.
- Speed alone does not win: three times the steps per second did not carry the toy past P\*.

**It does not support:**
- Any statement about the physics alone. The toy also lacks history, a third round and the beliefs, and history
  is information, not specialisation.
- Any statement about a plain network with capacity. The toy's trunk is the smallest in the field. The agents the
  owner means are 8.6M to 21.9M.
- Any statement at equal cost. The toy is a quarter of our cost per step, so "plain at our budget" was never built.

**So, directly: we are not shown to be over-specialised, and we are not shown to be safe from it.** The one
plain network we trained lost at the plateau, but it was a small one. The parts measured alone (the hypothesis
tokens and the belief knock-ins) did not pay for themselves, and that is a finding about the belief stack, not
about the physics. PLAIN-1 (§3.4) is the comparison that is missing.

---

## 2. Scale

### 2.1 Our games and decisions, measured from the run records

The lineage of one nominated final (seed path 2601 → 7321 → 7341 → 7371), summed from each run's own
`rust_env/games_ended` and `rollout/collect_decisions` rows. MEASURED.

| leg | run | decisions trained on | games | active GPU-h | median steps/s | trunk |
|---|---|---:|---:|---:|---:|---|
| 0 → 280M | `rb_x26_s2601` | 279.7M | 6,460,995 | 56.6 | 1,364 | bf16 |
| 280 → 300M | `rb_x35_ce3dswap_s7321` | 20.1M | 481,957 | 4.0 | 1,372 | bf16 |
| 300 → 380M | `rb_x72_swapplat_s7341` | 80.0M | 1,841,864 | 17.2 | 1,327 | bf16 |
| 380 → 460M | `rb_x74_swapdose_s7371` | 80.2M | 1,787,191 | 20.1 | 1,101 | fp32 |
| **total** | | **459.9M** | **10,572,007** | **97.9** | | |

- **43.5 decisions a game on our seat.** The snapshot opponents made another 428.1M decisions (40.5 a game),
  which cost inference and are thrown away. A game is about 84 decisions in all.
- **About 30 games a second** over the whole lineage, 31.4 on the bf16 legs.
- The earlier estimate, 7M to 13M games, holds: the figure is 10.57M. In-loop evaluation games (1,400 every 2M
  steps) are not in it.
- "Active" hours sum the gaps between consecutive rollouts that are under 20 minutes, so restarts and queue time
  are out and in-loop evaluation is in.
- The swap line has trained under an fp32 trunk since X74: 1,101 steps a second against 1,364, a fifth slower.

### 2.2 Us and them in one unit

| system | games | decisions trained on | passes | network | hardware and wall time | decisions/s while training |
|---|---:|---:|---|---:|---|---:|
| **ours** (a nominated final) | **10.57M** MEASURED | **0.46B** (4.6B row-passes) | 10 | 2.61M | one RTX 3080 Ti, 98 h | **1,364** (one seat) |
| Birch's Brew (released weights) [S] | 32.4M in the exploiter leg (INFERRED: 3,950 iterations × 8,192 games), plus 2,000 iterations of the main run whose size is NOT STATED | NOT STATED; a quarter of what is played | 1 | 8.62M | one rented RTX 4090; time NOT STATED | actor alone 130,000 at 8,192 battles; "about 10,000" acting plus training (the author's estimate, for `cs`) |
| Loxias, Gen 3 [V] | "on the order of 500M … across all sizes"; "the larger runs are 150M+ games each" | NOT STATED | NOT STATED | 21.9M | one RTX 5090; time NOT STATED | NOT STATED |
| MissingNo.Zero [V gist, S wiki] | 100M+ a model (49.5M in its first Gen 9 campaign) | 4.6B+ collected (100M × 46 to 51), about 51 % trained | NOT STATED | 10.5M | one RTX 5090 with 48 CPU threads; 100M games ≈ 50 h (INFERRED) | **25,300 to 25,900** (one seat) |
| Pokérus [S] | about 5B (claim) | NOT STATED | NOT STATED | about 16M | NOT STATED | NOT STATED |
| xTimeCrystalBot [S] | 700M (claim) | NOT STATED | NOT STATED | 4M | NOT STATED; under two weeks | NOT STATED |
| Metamon Kakuna [S] | about 23M stored trajectories (INFERRED from three data sets), 4M+ of them human | about 0.9B stored (INFERRED, 40 a trajectory); batch NOT STATED | many | 142M | NOT STATED for Kakuna; the paper used 8 A5000s | not applicable |
| Ataraxos [S] | 163M | at most 52B of 208B played | 1 | 14.7M | 16 H100s for a week | about 344,000 (INFERRED) |
| Generals.io agent [S] | about 55M (INFERRED) | about 20B of 80B played (INFERRED) | 1 | 15.35M | 4 H200s for 7 days | about 29,000 a GPU (INFERRED) |

**Reading it.** In games we are 3 times under Birch's released leg, 10 times under MissingNo.Zero and 14 times
under one large Loxias run. In fresh decisions the gap is the same or wider, because Birch's main run trains both seats.
In row-passes through the learner the gap nearly closes: our 4.6B is about what MissingNo.Zero spends
on a 100M-game model. **We do a comparable amount of learner work on a tenth of the data.**

### 2.3 Where our time goes

Medians over each run's whole log, per cycle of 98,304 decisions. MEASURED.

| run | cycle | update | GPU wait in collection | Rust env core | Python glue and transfer | everything else (eval, saves, fill) | update peak memory |
|---|---:|---:|---:|---:|---:|---:|---:|
| `rb_x26_s2601` (2.61M, bf16) | 72.1 s | 42.1 s (58 %) | 16.2 s (22 %) | 6.4 s (9 %) | 2.8 s (4 %) | 4.6 s (6 %) | 8.3 GiB |
| `rb_b1c_s5101` (2.61M, bf16, no ride-along heads) | 71.3 s | 42.0 s | 17.0 s | 6.7 s | 2.4 s | 3.2 s | 7.2 GiB |
| `rb_x74_swapdose_s7371` (2.61M, fp32, anchor slot) | 89.3 s | 55.5 s (62 %) | 16.6 s | 7.0 s | 3.0 s | 7.2 s | 8.9 GiB |
| `rb_b1w_s5103` (**6.26M**, 256 wide, bf16) | 97.5 s | 61.1 s (63 %) | 22.5 s (23 %) | 7.2 s | 2.8 s | 3.9 s | 9.4 GiB |
| `rb_toy_ent_s4002` (1.42M toy) | 19.4 s | 9.2 s | 1.9 s | 5.5 s | 2.4 s | 0.4 s | 2.0 GiB |

- **The GPU owns 80 % of a production cycle** (update plus inference wait). The simulator is 9 %.
- **The update is ten passes.** On our card one pass over 98,304 rows takes 5.2 s and each further pass 4.0 s
  (the 2026-10-19 suite, bf16; MEASURED). That is 41 microseconds per row per pass.
- **Per pass our learner is not slow.** MissingNo.Zero's update is 4.28 s for about 123,000 kept rows on a 5090
  [V], about 35 microseconds a row (INFERRED). Ours would be about 19 on the same card (the benchmark's 2.15
  times). The difference is the ten passes.
- **Inference is spread thin.** A collection step serves about 236 of our rows in one call and about 223 opponent
  rows in about 20 calls, one per snapshot, each padded to 64. A row costs about 88 microseconds of GPU wait in
  collection against about 14 inside the learner (the 2026-10-18 audit).

- **Cost per decision trained** (`rb_x26_s2601`): 733 microseconds of wall clock. 428 are the update (ten passes
  of 43), 164 are inference wait (our rows and the opponents', about 82 for each row served), 65 the simulator,
  28 the Python glue and 47 the rest. On a rented RTX 5090 that would be about $8.90 per 100M decisions
  (ESTIMATE: 20.4 GPU-h ÷ 1.70 × $0.74), against the $0.73 MissingNo.Zero states.
- **The GPU's busy share.** The cycle waits on the GPU for 81 % of its wall clock. In the update the card does
  5.7 trillion counted operations a second, about 8 % of its dense peak (the 2026-10-18 audit). **The plain toy
  reads the same, 5.6**, so the low rate comes from the 128 width and the 2,048-row micro-batch, not from the
  specialised parts. At 256 wide the same card delivers about 12 (ESTIMATE, from `rb_b1w_s5103`'s measured update).
  The card's busy percentage over a live cycle is not on record: the suite's sampler averages over compile and
  idle time (§2.6 samples it).

### 2.4 How they get it

Only two sources document their throughput, and both say the same three things.

**MissingNo.Zero** [V]. Its October baseline was 1,204 decisions and about 30 games a second: ours. Then:
- **lockstep batched inference**: 46 worker processes × 74 battles = 3,404 battles feed one GPU inference server.
  This alone took it from 30 to 310 games a second "before any simulator rewrite";
- a Rust engine in-process (1.48 times). Raw simulation is "under ~10 %" of its wall clock, as it is of ours;
- **the opponent pool in one forward**: the past versions' weights stacked along a new dimension and run with
  batched matrix products. It reports `torch.func.vmap` about twice as slow, which is the form our grouped forward
  used when it read 11 % slower on 2026-12-18;
- **16-bit inference**, compact buffers and pre-draining (+11.7 % together);
- **advantage subsampling**: the top 35 % of rows by absolute advantage plus a random quarter of the rest,
  reweighted. 402.8 → 532.0 games a second, the update 7.11 → 4.28 s, and a 51,200-game head-to-head at 50.09 %;
- one RTX 5090 and 48 CPU threads, at $0.676 an hour: $0.73 per 100M decisions.
- Like us, it trains one seat against a pool of 20 past versions. A single live opponent was 10.9 % faster and
  failed its parity gate (−0.26 pp).

**Birch** [S, the sizes and defaults V]. 8,192 battles in lockstep on 16 threads, one batched forward per step for
every live decision, CUDA graphs and bf16: 130,000 decisions a second from the actor on a 4090, against 78,000
without CUDA graphs. Its simulator alone does 580,000 decisions a second on 8 threads. One pass, the top quarter
of rows, both seats trained.

**The factors between MissingNo.Zero's 25,300 and our 1,364 (18.5 times), as far as each can be sized:**

| factor | size | basis |
|---|---|---|
| the card (5090 against 3080 Ti) | about 1.7 on our cycle; 2.15 on the update alone | MEASURED, `ops/cloud_gpu_benchmark.md` §0 |
| passes over each row | up to 2.0 on our cycle (10 → 1) | ESTIMATE from MEASURED parts, §2.5; their count is NOT STATED |
| rows trained | 1.32 for them | [V] |
| inference batching and 16-bit inference | most of the rest: batching alone was about 10 times in their own history (30 → 310 games a second) | [V]; ours UNMEASURED beyond §2.5 |
| CPU threads | 48 against our 10 trainer threads | matters only once collection is CPU-bound |

Loxias states no speed, wall time, batch or pass count, so its part of "40 times" cannot be decomposed.

### 2.5 Our bottleneck, and what is reachable on the 3080 Ti at the present network

Built on `rb_x26_s2601`'s measured cycle (42.1 s update + 26.7 s collection + 3.3 s other = 72.1 s; 1,364 steps/s).
Each row adds to the one above. Every figure after the first is an ESTIMATE from measured parts; none is a measured
cycle.

| step | what changes | the cycle | fresh steps/s | evidence | what it risks |
|---|---|---|---:|---|---|
| today | | 42.1 + 26.7 + 3.3 | **1,364** | MEASURED | |
| two passes (`--n-epochs 2`) | update 42.1 → 9.4 s | 39.4 s | **≈ 2,500 (×1.8)** | the per-pass split is MEASURED on our card (5.2 s, then 4.0 s a pass) | sample efficiency. Five passes from scratch were not ahead at matched steps at 50M (Q5-N); at matched GPU time it is unread |
| one pass | update → 5.3 s | 35.3 s | ≈ 2,800 (×2.0) | the same | the same, more so |
| 1,024 battles (`--n-envs 1024 --n-steps 96`) | collection 26.7 → about 17.9 s | 26.5 s at one pass | ≈ 3,700 (×2.7) | collection alone is MEASURED: 3,507 → 4,492 (512) → 5,220 (1,024) env steps/s, cells of 2026-10-19, a fixture pool | memory: the collect cell's peak rose 2.8 → 5.5 GiB and the update fit is UNVERIFIED; rows are staler |
| an advantage filter, top quarter | update → about 2.2 s | 23.4 s | ≈ 4,200 (×3.1) | arithmetic; three outside sources (§2.4, Ataraxos 2.5 times an iteration, Generals.io twice the iterations) | a build; never tried here |
| **the floor** | only the env core, the glue and the overheads left | ≈ 15 s | ≈ 6,500 (×4.8) | arithmetic on MEASURED parts | |

Levers that do not stack on that ladder, or are already spent:

| lever | measured | note |
|---|---|---|
| finer inference buckets (`--t2-buckets 8,16,64,256`) | collection +26 % at 256 battles; ×1.07 to ×1.10 on a full cycle (2026-12-18) | at 1,024 battles a snapshot's slot is nearly full already, so expect less (UNMEASURED) |
| overlap collection (off by default) | ×1.116 at ten passes (2026-12-18) | it hides collection behind a long update; with a short update there is nothing to hide behind |
| five live snapshots a rollout, not twenty | collection ×1.55 to ×1.6 (cells) | a build and an opponent-diversity question |
| bf16 trunk | −22.5 % of the update, already in production | the swap line runs fp32; going back is ×1.24 for that lineage |
| 16-bit inference | UNMEASURED here (X19 is registered and unread) | part of MissingNo.Zero's +11.7 % bundle |
| dropping training-only heads | at most 1.5 % of an update for the ride-along heads; the belief auxiliary readout is 1.6 % of the arithmetic | not a lever |
| training both seats | 1.9 times the trained decisions per game at no extra simulation or inference | needs the current policy as the opponent; untested here, and MissingNo.Zero's nearest attempt failed its gate |
| a faster simulator | at most ×1.1 today | it becomes the largest part of collection at 1,024 battles (7.4 s of 19 s) |

**The honest total: 1.8 to 2 times with flags that exist; 2.4 to 2.7 if the 1,024-battle run fits and its cycle
reads as its collection cell did; about 3 with the filter built; under 5 at the floor.** Hand-written kernels
are excluded by standing rule, and none is assumed.

### 2.6 The GPU profile to run when COOL ends: at most one GPU-hour

No GPU profile was possible. This is the exact list, in order. Each row but the sixth is a cell of the frozen
suite (`python -m agents.training.gpu_bench_suite`) with its argv changed, as the 2026-10-19 gap cells were. One
lease, with `nvidia-smi` sampled ten times a second throughout, so the card's busy share and power are on record
for every cell.

| # | cell | what it reads | minutes |
|---|---|---|---:|
| 1 | the update phase, bf16, one and three passes, micro-batch 2,048: **production** | the reference: seconds per pass, peak memory, busy share | 6 |
| 2 | the same for **PLAIN-1's arm**: the toy's flags, `--history-events`, `--d-model 256 --trunk-ffn-dim 512 --trunk-layers 3` | whether a plain network of 3.87M with history costs what production costs. PLAIN-1 is sized from this | 6 |
| 3 | the same for **plain without history, 384 wide × 4 rounds** (8.58M) | the Loxias-shaped alternative: how large a current-state network one of our steps buys | 6 |
| 4 | the same for **production at 256 wide** (6.26M) | GROW-1's student: its memory with the fit check's headroom | 6 |
| 5 | production with `--no-history-events`, and production with `--edge-bias-families off` | the compiled GPU cost of the history tokens and of the edges, by difference (backlog T44, never run) | 12 |
| 6 | one eager micro-step of production under the profiler with CUDA timing and the component labels of the 2026-10-16 cost script, 20 repeats | GPU time per part: the operator, the edges, the beliefs, the trunk by token group | 3 |
| 7 | the collect phase at 256 battles for cell 2's network, on a warm compile cache | its inference wait per step: the other half of its cycle | 10 to 15 |

About 50 to 55 minutes. Cell 5's two flags resolve on the CPU in the toy's command; that production builds with
only one of them changed, and that the plain commands pass the suite's compile and parity gate on the card, are
UNVERIFIED (F18).

**If more of the card is granted, about 6 GPU-h of throughput cells**, the shape of the 2026-12-18 read:
1. collection at 1,024 battles with the real update-fit check, at 128 and 256 wide, default and `8,16,64,256`
   buckets, 20 snapshots;
2. three full-cycle arms in X14's shape (forks of one nominated final, 15 updates each): ten passes, two passes,
   and two passes at 1,024 battles. It turns §2.5's first three rows into measurements;
3. the update phase at 384 wide with micro-batches of 2,048 and 1,024: the fit that §3.1 only estimates.

### 2.7 What a plain entity transformer would cost on our card

Built on the CPU from the toy's flag set at other widths and depths (parameters MEASURED, 2026-12-24;
`python -m main.checkargs` reads the commands as "still launches" on HEAD). Arithmetic per decision is the
trunk formula of `design_compute_efficiency.md` §1.3 plus the toy's measured non-trunk part scaled by width.
Speeds assume the card's measured rate at each width (5.6 trillion operations a second at 128 wide, 12 at 256)
and an extrapolated 18 at 384 and 24 at 512. **Every speed not marked MEASURED is an ESTIMATE**; §2.6 cells 2 and
3 measure two of them.

| network | parameters | forward arithmetic per decision (millions) | steps/s at ten passes | against ours today |
|---|---:|---:|---:|---|
| **ours, production** (64 tokens) | 2,609,183 | 94.8 MEASURED | **1,364** MEASURED | 1.0 |
| ours at 256 wide | 6,258,079 | ≈ 267 | **1,008** MEASURED | 0.74 |
| *plain, current state only (19 tokens; Loxias's form)* | | | | |
| 128 wide × 2 (the toy) | 1,423,748 | 17.5 MEASURED | **5,075** MEASURED | 3.7 |
| 256 wide × 2 | 3,292,292 | ≈ 62 | ≈ 3,500 | ≈ 2.6 |
| 256 wide × 4 | 4,346,500 | ≈ 100 | ≈ 2,450 | ≈ 1.8 |
| 384 wide × 4 | 8,577,156 | ≈ 230 | ≈ 1,800 (1,500 to 2,200) | ≈ 1.3 |
| 512 wide × 4 | 14,380,676 | ≈ 400 | ≈ 1,400 (1,050 to 1,800) | ≈ 1.0 |
| 384 wide × 12 (Loxias's largest; needs the depth build) | ≈ 21M | ≈ 590 | ≈ 800 (600 to 1,000) | ≈ 0.6 |
| *plain with our 32 history tokens (51 tokens; Birch's information)* | | | | |
| 128 wide × 3 | 1,582,052 | ≈ 53 | ≈ 2,000 | ≈ 1.5 |
| **256 wide × 3** (PLAIN-1's arm) | **3,870,564** | ≈ 194 | **≈ 1,230** | **≈ 0.9** |
| 256 wide × 4 | 4,397,668 | ≈ 250 | ≈ 1,030 | ≈ 0.75 |
| 384 wide × 3 | 7,469,796 | ≈ 420 | ≈ 920 (750 to 1,100) | ≈ 0.7 |
| 384 wide × 4 | 8,653,668 | ≈ 550 | ≈ 750 | ≈ 0.55 |

**Reading it for the sizes the owner named.** Without history, a plain network of 2.6M to 3.3M runs about two and
a half times as fast as ours, one of 4M to 5M nearly twice as fast, one of 9M a third faster, one of 14M at our
speed, and one of 20M at about 0.6 of it. With our history tokens, a plain network at our speed is about 4M.
Memory: the 512-wide and 384 × 12 rows need the 1,024-row micro-batch (ESTIMATE); the others fit.

**What this says about us.** Our step is as expensive as a plain current-state network five times our size.
Most of that is the 45 extra tokens, not the physics. It is the strongest reason to run PLAIN-1: we have
never asked whether those tokens and that physics beat the same GPU time spent on width.

---

## 3. The plan

### 3.1 What the sizes cost, measured where it can be

Parameter counts are MEASURED on the CPU (a fresh build at each setting, 2026-12-24). The depth flag accepts 2 to
4 rounds; a deeper trunk is a build.

| setting (existing flags) | parameters | steps/s, ten passes | steps/s, two passes | update peak memory, of 11.6 GiB usable |
|---|---:|---:|---:|---|
| 128 wide × 3 (production) | 2,609,183 | **1,364** MEASURED | ≈ 2,500 ESTIMATE | 7.2 to 8.9 GiB MEASURED |
| 128 wide × 4 | 2,741,663 | ≈ 1,250 ESTIMATE | ≈ 2,300 | ≈ +0.4 GiB ESTIMATE |
| **256 wide × 3** (`--d-model 256 --trunk-ffn-dim 512`) | **6,258,079** | **1,008** MEASURED (`rb_b1w_s5103`) | ≈ 1,900 ESTIMATE | **9.4 GiB** MEASURED: fits |
| 256 wide × 4 | 6,785,183 | ≈ 900 ESTIMATE | ≈ 1,700 | ≈ 10.2 GiB ESTIMATE: at the fit check's margin |
| **384 wide × 3** (`--d-model 384 --trunk-ffn-dim 768`) | **11,610,911** | ≈ 700 (600 to 800) ESTIMATE | ≈ 1,500 | ≈ 11.5 to 12 GiB at micro-batch 2,048: **does not fit**; ≈ 7 to 8 GiB at 1,024: fits. UNVERIFIED |
| 384 wide × 4 | 12,794,783 | ≈ 600 ESTIMATE | ≈ 1,300 | micro-batch 1,024 only. UNVERIFIED |
| 512 wide × 3 | 18,667,679 | ≈ 400 GUESS | | micro-batch 512 or less. UNVERIFIED |

**Doubling the width cost 27 % of the speed, not the 3.8 times its trunk arithmetic suggests** (MEASURED: 1,008
against the same-pin control's 1,379). The trunk is the part of our network the GPU runs efficiently, and the rest
does not grow with width. The 384 rows extrapolate that one measured step and are the least certain numbers here.

### 3.2 The four options

Days are on the 3080 Ti at 43.5 decisions a game: 50M games is 2.18 billion steps, 150M games 6.53 billion. The
rented-card column is information for the owner, not a recommendation; the standing rule is no renting. It applies
the benchmark's measured factors for an RTX 5090 (the update 2.15 times, the inference wait 2.13 times, the host's
CPU share unchanged) to each option's cycle: about 1.7 to 1.8 times at ten passes and 1.5 to 1.6 at two (ESTIMATE),
at $0.68 to $0.94 an hour.

| | **(a) grow in stages by online distillation** | **(b) a larger network from scratch** | **(c) the present size, several times the throughput** | **(d) the mix** |
|---|---|---|---|---|
| what it is | the nominated finals → 6.26M (256 wide), later 11.6M (384 wide), each student distilled on its own games, then anchored PPO, then PPO | a 6.26M or 11.6M network from zero | 2.61M with fewer passes, more battles and more fresh rows per update | the throughput recipe, then (a) on top |
| memory on 12 GB | 6.26M fits (9.4 GiB + a teacher slot, about 0.5); 11.6M needs the smaller micro-batch | the same | fits today; 1,024 battles UNVERIFIED | the same |
| steps/s | 1,008 at 6.26M; ≈ 700 at 11.6M | the same | ≈ 2,500 to 3,700 | ≈ 1,900 at 6.26M; ≈ 1,500 at 11.6M |
| days to 50M / 150M games | 25 / 75 at 6.26M; ≈ 36 / 108 at 11.6M | the same, plus the dose the finals already hold (4 days) | ≈ 10 / 30 at two passes; ≈ 7 / 20 at 3,700 | ≈ 13 / 40 at 6.26M; ≈ 17 / 50 at 11.6M |
| one rented 5090: days and cost to 50M / 150M games | 6.26M: ≈ 14 d, $230 to $310 / ≈ 42 d, $680 to $940 | the same | two passes: ≈ 7 d, $110 to $155 / ≈ 20 d, $330 to $460 | 6.26M at two passes: ≈ 8 d, $135 to $190 / ≈ 25 d, $410 to $560 |
| what exists | the 256-wide and 384-wide builds; the anchor (the trailing magnet). **Missing:** a teacher of another size in the collector | everything; BOUNDARY-1's three 256-wide runs sit at 100M | every flag; the filter is missing | the union |
| the cheapest early test | **GROW-1** (§3.5): about 45 to 75 GPU-h to its decisive gate | continue the three 256-wide runs 100M → 200M: about 83 GPU-h; the control's 200M files are banked | BATCH-LONG as the 12-22 card designed it (four times the rows per update, +40M, against X76's banked finals): about 32 GPU-h | (c)'s test, then GROW-1 |
| its stop rule, fixed in advance | stage A: stop if the students are more than 1.0 in-house pp under their teachers at the 40 GPU-h cap. Stage B: stop unless ahead of the teacher's own continuation at equal GPU time on the cross; only then Kakuna on U | stop unless the 200M files are ahead of the control's on the cross; then Kakuna on U against the control's banked 200M read | stop unless ahead of X76's banked +40M finals on the cross; then +80M, then Kakuna on U | each test's own |
| likely gain against Kakuna on U (GUESS, 80 % range) | +0.5 pp (−0.5, +3); about 1 chance in 5 of licensing a mega run | 0 pp (−1.5, +2) over the control, which itself sits 3 pp under the finals | +0.3 pp (−0.5, +1.5), about double if COOL reads ahead | +0.7 pp (−0.5, +3.5) |
| what it answers | **is size the limit**, at the level the finals already play | the same, at a level 3 pp lower and 2 to 3 times the cost | is noise per update the limit (COOL asks nearly the same question) | both |

PLAIN-1 (§3.4) is not one of the four: it is the test of which network (a), (b) and (d) should grow.

**Why (b) is the weakest.** It pays again for everything the finals already know. Its only existing arm read
level with the point below zero at 100M, at half the learning rate. And the from-scratch control it would be
compared with sits 2.9 to 3.5 pp under the swap finals against Kakuna (X75). A win there would still leave it
behind the network we have.

**Why (c) alone is not a mega run.** Throughput multiplies steps, and steps on this network and recipe read flat
(X75, X76). It pays only if more fresh rows per update restart the climb, which is BATCH-LONG's question. COOL is
asking a close relative of it now: a smaller step and a larger batch reduce the same noise. If COOL reads not
ahead, the 12-22 card already drops BATCH-LONG, and (c) closes in fork form.

### 3.3 What would have to be true for a mega run to be worth it

1. **We are behind.** R1 (our finals against the Arena's Foul Play, registered on the CPU lanes) is the first
   measurement of that. At 65 % or more on unfamiliar teams we are in the Arena leaders' pack and a mega run buys rank, not survival.
2. **Some network and recipe shows the Kakuna score on U still rising at the end of a test leg.** Today none does.
   This is the condition everything else waits on.
3. **The larger student learns at least as fast per GPU-hour as its teacher's own continuation** (GROW-1's stage
   B). Loxias gives no evidence that it will: it publishes no size comparison.
4. **Throughput of at least 2 times at that size**, so that 50M games is two weeks and not four. §2.6's
   throughput cells measure it.
5. **A meter that can see one run.** Our evidence rule uses three lineages; a mega run is one. It needs dose
   points on fixed files against Kakuna on U (the form of X74's read, here a point every 10M games) and a second outside yardstick
   (R1's Foul Play cell), because on the from-scratch line the in-house checks read a gain at every step while
   Kakuna stayed flat.

6. **The network to scale is chosen by a measurement.** PLAIN-1 (§3.4) says whether a week of the card is
   better spent on our design or on a plain network of the same cost.

If 2 and 3 hold, the mega run is one lineage of the chosen network for 50M games: about 13 days at 6.26M and two
passes (ESTIMATE), stopped by a rule of X74's form at each 10M-game point.

### 3.4 PLAIN-1: is our specialisation a head start or a ceiling?

**The design.** One new arm, three seeds, from scratch: a plain entity transformer with our history tokens.
The toy's flag set (no damage operator, no edges, no beliefs, no threat seats, no computed facts) plus
`--history-events --d-model 256 --trunk-ffn-dim 512 --trunk-layers 3`: 3,870,564 parameters, 51 tokens. It is
sized so that one of its steps costs about what one of production's costs (≈ 1,230 against 1,364 steps a
second, ESTIMATE; §2.6 cell 2 measures it and the width is fixed from that measurement before launch). Its
recipe, pin and team pool are BOUNDARY-1's control's (`--ent-coef 0.0125`, pin `15136b616`).

- **Why history is in.** The public event record is information, not hand-built knowledge. With it the arm
  differs from ours in exactly what the owner asks about: the computed physics, the usage priors and the seats
  that present them. Without it a loss could be blamed on missing information.
- **Why cost-matched.** Equal steps are then equal GPU hours and equal games, to within the measured speed
  ratio, so one comparison answers both of the owner's conditions. The capacity the physics would have cost goes
  into width: the arm has 1.5 times our parameters and twice our width.
- **The control is banked.** BOUNDARY-1's three production runs hold a checkpoint every 1M steps to 300M, a
  Kakuna read on U at 100M (Z3) and at 200M, 250M, 300M and 350M (X75).

| look | what is played | the rule, fixed in advance |
|---|---|---|
| 50M steps | the arm's three files against the control's three at the same step, and against the control's files at equal GPU hours; BOUNDARY-1's nine-cell design, 45,000 games | reported; decides nothing. It gives the gap's first point |
| **100M steps** (≈ 68 GPU-h + 2.4 for the two crosses) | the same, at 100M | **CEILING-SIGN**: the arm ahead at equal GPU hours, 90 % lower bound above 0: continue to 300M with Kakuna reads on U at 100M, 200M and 300M against the control's banked ones. **HEAD-START-HOLDS**: the arm behind, upper bound under 0, and its gap no smaller than at 50M: stop; the specialised network keeps its lead at equal cost at this dose. **Anything else**: one more leg to 200M under the same rule |
| 300M (≈ 200 GPU-h in all), only by the rule | Kakuna on U, the arm against the control's banked 300M read (0.497) | the registered Kakuna rule |

- **What it can see.** Three runs against three have a half-width of about 3 pp. The toy's gaps at equal steps
  were 14 and 25 pp, so a lead or a deficit of that order is far outside the noise. A read inside ±3 pp is an
  answer too: at equal cost, the plain network is level, and then simplicity and CPU speed decide.
- **What it cannot see.** The plateau, and anything a larger plain network would do. It reads the level the
  from-scratch runs reach (about 0.50 against Kakuna on U), 3 pp under the nominated finals.
- **Zero-GPU companions, on the CPU lanes when they are free:** the equal-GPU-time curve from the toy's and
  X26's banked checkpoints (backlog X33, about 2 to 3 CPU-hours a budget), and the registered plateau
  head-to-head (R-T2). They show where the small plain network is passed.
- **My prior (GUESS):** behind by 2 to 8 pp at 100M, the gap closing; about 1 chance in 10 of CEILING-SIGN, 1 in
  3 of a read inside ±3 pp.

### 3.5 GROW-1: is size the limit, at the level we play at now?

Three students, one per nominated final, each taught by its own teacher. The student is 256 wide × 3 rounds of
our design (6,258,079 parameters, flags that exist) unless PLAIN-1's 100M look reads CEILING-SIGN or level, in
which case it is the plain network at the same cost.

| stage | what runs | GPU cost | gate, fixed before it runs |
|---|---|---|---|
| **A. online distillation** | each student plays its own games against its teacher's pool; the loss is the KL from the teacher's move distribution plus the teacher's win probability, on the states the student visits; no PPO term | 20M steps a student: ≈ 10 to 17 GPU-h for the three, one more 20M if needed; **cap 40 GPU-h** | the cross on U, student minus teacher, paired by lineage. **CONTINUE** at −1.0 in-house pp or better. **STOP-ROUTE** if still under −1.0 at the cap: staged growth is closed on this card |
| **B. anchored PPO, then PPO** | the teacher's recipe at the student's size, the anchor held on the distilled checkpoint and annealed 1 → 0 over the first 10M, +40M steps a student | ≈ 33 GPU-h + 1.2 for the cross | the cross on U against **X76's banked finals at equal GPU-hours** from the 460M finals (about the 520M files; the file is fixed at registration), reported against the 460M finals too. **AHEAD** if the 90 % lower bound is above 0. **NOT-AHEAD**: a network 2.4 times the size does not beat its teacher's own continuation; size is closed at this dose and no mega run is proposed |
| **the Kakuna read** | the three students and the three finals on U, paired, on the CPU lanes | 0 GPU | only after AHEAD. The registered Kakuna rule decides: outside the swap family the cross is not contradicted (H2, 2026-12-24) and not calibrated |

- **Why it is one lever.** Stage B changes the network and nothing else: ten passes, the same batch, the same
  anchor. The throughput recipe is not mixed in until it has its own read.
- **What it costs.** About 45 to 75 GPU-h from stage A to stage B's gate, 2 to 3 days of the card, and a build of 4 to 8
  agent-days (UNVERIFIED): a frozen teacher of another shape served in the collector the way the anchor's copy is
  (`designs/training/magnet_kl.md` §4), a value target beside it, and a schedule on the anchor's weight. The
  build is the same whichever student PLAIN-1 picks.
- **My prior (GUESS):** stage A passes about 2 times in 3; stage B reads ahead about 1 time in 3 after that. A
  NOT-AHEAD is worth having: it would be the first read of size at our plateau that is not a graft or a
  from-scratch run at 2.4M games.

### 3.6 The recommendation

**Run PLAIN-1 first, starting with the one-hour profile when COOL ends; build GROW-1 on the CPU meanwhile and
run it second.**

- **Why PLAIN-1 first.** It needs no build. It answers the question the owner put most sharply. And its answer
  chooses what GROW-1 grows and what a mega run would scale: we should not spend weeks scaling a design before
  knowing whether the same GPU time spent on a plain network does as well.
- **Why not a mega run, and not throughput first.** Throughput multiplies steps, and steps on this network and
  recipe read flat. The throughput levers are worth their cells (§2.6) and belong in whichever run comes after
  these two.
- **It holds whichever way COOL reads.** A positive COOL adds a cool-down to the recipe and leaves both questions
  open. A flat COOL closes step size in fork form and drops BATCH-LONG (the 12-22 card), which leaves a new
  network as the open model question, and these are the two tests of a new network.
- **The cost of both first gates:** about 70 GPU-h for PLAIN-1 and 45 to 75 for GROW-1, five to six days of the
  card. What the card does between them is the orchestrator's queue.

---

## 4. Sources and method

**Our records** (finished runs only; TensorBoard rows through `main.ops.run_ref.scalar_events`, each run's own
rows, the inherited prefix cut; sidecars `metadata.json` and `model_config.json`):
`rb_x26_s2601`, `rb_x26c_s2601`, `rb_x35_ce3dswap_s7321`, `rb_x72_swapplat_s7341`, `rb_x74_swapdose_s7371`,
`rb_x76_swapdose_s7381`, `rb_b1c_s5101`, `rb_b1w_s5103`, `rb_toy_ent_s4002`.
- Games: the sum of `rust_env/games_ended`; decisions: the sum of `rollout/collect_decisions`; X26 cut at step
  280,000,170. Opponent decisions: `rust_env/p2_policy_decisions` (snapshot-played only).
- The cycle: medians of `train/train_ms`, `rollout/collect_ms`, `time/fps`, and of each `rust_env/*_ms_per_host_step`
  tag times the median `rust_env/host_steps`. Memory: `lifecycle/cuda_update_peak_reserved_mib`.
- Parameter counts: `main.fresh_checkpoint.build_fresh_model` on the resolved `--arch production` namespace with
  `--d-model`, `--trunk-ffn-dim` and `--trunk-layers` typed, CPU, 2026-12-24.
- The plain networks of §2.7: the same build on `rb_toy_ent_s4002`'s recorded command with the 17 flags that no
  longer exist removed (each belonged to a part the command switches off), with and without `--history-events`;
  128 wide × 2 rebuilds the toy's own 1,423,748. `python -m main.checkargs --argv` on HEAD reads the 256-wide
  commands as "this command still launches".
- The parts table of §1.6: `design_compute_efficiency.md` §1.2 and §1.3 (2026-10-16), regrouped; its rows sum to
  2,609,183 parameters and 99.7 % of the counted arithmetic. The value column: the same doc's §2.
- The toy's crosses: `../measurements/toy_crosses_2026-10-16/RESULTS.md` as quoted in that doc.
- The per-pass split, the micro-batch fit and the 512 / 1,024-battle collection cells:
  `~/gen3ai_archive/gpu_gap_2026-10-19/` (`suite_3080ti/phases/`, `cells/phases/`).
- Quoted, not re-measured: [`../../endstate/design_compute_efficiency.md`](../../endstate/design_compute_efficiency.md)
  §1, [`../measurements/throughput_audit_2026-10-18/README.md`](../measurements/throughput_audit_2026-10-18/README.md),
  [`../measurements/tput_2026-12-18/README.md`](../measurements/tput_2026-12-18/README.md),
  [`../../ops/cloud_gpu_benchmark.md`](../../ops/cloud_gpu_benchmark.md) §0,
  [`../UNDERSTANDING.md`](../UNDERSTANDING.md) §4.9, §4.13, §4.14, §4.16, §4.17,
  [`next_card_2026-12-22.md`](next_card_2026-12-22.md), [`../../ARCHITECTURE.md`](../../ARCHITECTURE.md) §2, §2.3.

**Outside sources** (read 2026-12-24):
- Birch: [repository](https://github.com/pokemon-labs/birch): `CLAUDE.md`, `python/nn/causal.py`,
  `python/nn/encoders.py`, `python/rl/train.py`, `python/rl/buffer.py`, `python/rl/teams.py`, `src/env.hpp`,
  `src/tokens.hpp`, `src/state_tokens.hpp`, `docs/net_input_limits.md`, `docs/SURVEY.md`, `tools/box/*.sh`, the
  release notes [S]; `causal.py` and `train.py` again by me [V].
- Loxias: [wiki page](https://pkmn.ai/wiki/projects/Loxias) [V]; its Arena page [S].
- MissingNo.Zero: the [throughput write-up](https://gist.github.com/nickgreenquist/b90fb5160161446d280f2760620dd392)
  [V]; the [repository](https://github.com/nickgreenquist/missingno-zero) README and `GEN1_IN_13_HOURS.md`, the
  Smogon thread 3790707 and the pkmn.ai wiki page [S].
- Pokérus (Smogon thread 3790884) and xTimeCrystalBot (thread 3791538) [S].
- Metamon: the [repository](https://github.com/UT-Austin-RPL/metamon) README, `superkazam.gin`, `kakuna.gin`,
  `pretrained.py`, `train.py`, and [arXiv 2504.04395](https://arxiv.org/abs/2504.04395) [S].
- Ataraxos: [arXiv 2511.07312](https://arxiv.org/abs/2511.07312), text and supplement tables [S].
- Generals.io: [arXiv 2606.23348](https://arxiv.org/abs/2606.23348), text and supplement tables [S].

---

## 5. FINDINGS: hazards, skips, and what could not be verified

- **F1. No GPU measurement was made.** Every speed or memory figure for a network other than 128 wide × 3 and
  256 wide × 3, and every row of §2.5 after the first, is an ESTIMATE. The 384-wide figures extrapolate one
  measured width step.
- **F2. No new CPU profile of the simulator was taken.** The benchmark tool rebuilds the release library in the
  main checkout, which I would not do beside a live run and the Foul Play read on a box at load 13 to 14. §2.3
  uses the runs' own per-step timers and the 2026-10-18 profile.
- **F3. The 2026-10-19 cells for 512 and 1,024 battles and for small effective batches were run and never reached
  a doc.** `design_compute_efficiency.md` §1.6 and backlog row X46 still read as if unmeasured. The numbers are in
  §2.5 and their files in §4; the always-current docs were not edited in this unit.
- **F4. The swap line trains under an fp32 trunk** (X74 onward): 1,101 steps a second against 1,364. A mega run
  on that lineage inherits it unless the precision is moved, which is its own question.
- **F5. Birch's released weights are not its plain self-play run.** They are an exploiter leg: the 8.62M network
  started from the main run's iteration 2,000 and trained against six frozen checkpoints on 136 unusual teams
  [S]. The main run's configuration and totals are not in the repository. This bears on the 12-24 review's R2.
- **F6. Nobody publishes a size ablation.** "Larger is stronger" is not shown by any self-play source read here.
  Metamon's paper has one for offline learning; its figures were not extracted.
- **F7. Loxias states no speed, wall time, batch, pass count or game length**, and "500M … for RBY and ADV" may
  mean each or both. Its token count is unstated, so its arithmetic per decision is a range.
- **F8. MissingNo.Zero's pass count is NOT STATED**, and its "about 240k rollout rows" does not match the 133k
  that its cycle time and rate imply. Its architecture is deliberately unpublished.
- **F9. Kakuna's batch size, hardware and training time are published nowhere I could reach**; its trajectory
  count mixes "battles" and "trajectories" between the README and the code comments.
- **F10. Ataraxos's and the Generals.io agent's games per second and totals are INFERRED** from stated iteration
  sizes and durations, not quoted.
- **F11. The game count is one lineage** (2601 → 7321 → 7341 → 7371). The other two nominated finals share the
  first 280M steps and the recipe; their forks were not summed.
- **F12. `rust_env/p2_policy_decisions` counts snapshot opponents only**, so "40.5 opponent decisions a game"
  leaves out the scripted bots' moves.
- **F13. The distillation build is unscoped.** That a teacher of another width can be served in the collector as
  the anchor's copy is, and the 4 to 8 agent-days, are UNVERIFIED. The depth flag stops at four rounds.
- **F14. Every sub-agent source [S] came through a summarising fetch and was not re-fetched by me.** I re-fetched
  the Loxias wiki page, the MissingNo.Zero write-up and two Birch files, which carry the headline figures.
- **F15. Every gain is a GUESS and every day count an ESTIMATE.** The rented-card costs assume the benchmark's
  cycle factor holds at other sizes and pass counts, and a rented host's CPU is not ours.
- **F16. A mega run is one lineage.** Our rules of evidence compare three. §3.3 item 5 is a condition, not a
  detail.
- **F17. The GPU cost of each specialised part is UNMEASURED** (backlog T44 was never run). §1.6's shares are
  counted arithmetic and CPU time; the card's busy percentage over a live cycle is not on record either.
- **F18. The plain commands are verified on the CPU only.** They build, and `main.checkargs` reads them as
  launching on HEAD. Not verified: the compile and parity gates on the card, the same commands at BOUNDARY-1's
  pin `15136b616` (where PLAIN-1's control was trained), and production with only the history or only the edges
  switched off (§2.6 cell 5).
- **F19. Every plain-network speed in §2.7 but the toy's is an ESTIMATE** resting on the card's rate at each
  width: measured at 128 and 256 wide, assumed at 384 and 512. PLAIN-1's cost match stands or falls on §2.6
  cell 2.
- **F20. The toy's plateau comparison is at unequal GPU hours** (P\* used about 3.5 times the toy's), and the
  equal-GPU-time curve past 15M (backlog X33) and the registered plateau head-to-head (R-T2) are unread.
- **F21. PLAIN-1 sees about ±3 pp and reads from-scratch runs**, which sit 3 pp under the nominated finals
  against Kakuna. It cannot say what a plain network does at the plateau or at a larger size.
- **F22. No damage-operator-off or edges-off arm has ever been trained on the current network.** "The physics is
  a head start" in §1.6 is the toy bundle's result and a judgement, not an isolated read.
