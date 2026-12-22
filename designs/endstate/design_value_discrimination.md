# BUYING VALUE DISCRIMINATION: a measurement-first pilot, and the label-factory direction that enables search

🚨 **ALWAYS-CURRENT (owner, 2026-09-27; `README.md` in this directory).** A decision or build that differs from this
doc updates it in the same commit, and the Decision record at the end says what changed and why.

**Status (2026-10-11, checked 2026-12-21: still true; search is UN-PAUSED since 2026-11-09, CPU-side (S′-HONEST), no goal rests on it alone since a network alone met goal (b) in one regime (Z1, 2026-12-20), and §13's in-loop factory and the S0b game read are NOT built, `search_ledger.md` Status and Q5): DESIGN, REVIEWED AND REVISED the same day** (an independent adversarial review at the owner's
request; §12 lists every change and what remains disputed). **The pilot RAN and is READ (§7.11–§7.12): in the ORACLE
world an 8-rollout leaf beats the policy's pick by +7–8 points per decision (R-LEAF LEAF-AHEAD, both closing-test
seeds 2001); in HONEST (determinized) worlds that gain is gone (R-HONEST NOT DETECTED, R-INFO INFO-COSTS): it was
hidden information about the opponent's team (moves AND the never-seen Pokémon; apportioned by `design_hidden_info_binding.md`).
**2026-10-12: every honest read re-done on the FIXED world builder (v2, after the hidden-info study's R-GIGO FAIL;
Amendment 8, §7.14) with the same verdicts; Phase 2c (worlds from the network's own MOVE belief) closes ~⅕ (end2) /
~1⁄20 (prod) of the oracle gap and honest search still does not beat the critic; Phase 3 (an offline per-action value
head on oracle labels) is null (§7.13).** The bootstrap design is §13 (an in-loop search factory, decision
brief at its top), the alternatives and the theoretical best §14** (`research_state/measurements/value_disc_pilot_2026-10-11/`;
the reusable search module `src/main/value_search/`). The only numbers measured under this doc
are the review's POST-HOC reads of BANKED rows (`research_state/measurements/value_disc_review_2026-10-11/`, §12.2):
CPU, no playout run, no outcome of the pilot seen. §7 is the pilot's DRAFT pre-registration: it becomes a registration
only when its own commit lands BEFORE the first playout and a ledger entry records it. §5's RNG findings are read from
the code at `c1fae513` and re-verified by the review. The pilot is an OFFLINE CPU measurement. Any IN-LOOP use of
playouts to the end (a label factory feeding training) stays DEFERRED under the owner's one-ply scope rule (2026-09-30,
§10 Q1); whether that rule also covers an OFFLINE evaluation battery with a playout leaf is an owner question (Q1).

**The world builder's information is now a LEVER (2026-10-12, [`design_information_levers.md`](design_information_levers.md)):**
what `src/main/value_search/worlds.py` keeps true and what it draws is declared by the ONE information-lever spec the
training observation and the model-input injection also read. This pilot's builder (v1 / v2: a seen mon's item,
ability and spread true) is the `pilot` preset; the default becomes HONEST (`off`: those are drawn and conditioned
on the log too). The pilot's archived worlds and rows are unaffected (they were built by the pinned twin
`determinize.py`).

## 0. Summary

| | |
|---|---|
| question (owner, 2026-10-11) | "We need at least an order of magnitude more rollouts to enable discrimination for search, which we can't get in the current regime. **Do we really?**" |
| short answer (revised) | **Probably not for DECISIONS; yes only for RESOLVING pairs, which is the wrong target.** On banked Rustboro-era rows (the X5 blob arm, the Rust core, off-distribution Lane S states, an ORACLE world), picking the action an 8-rollout leaf likes best among all legal actions beats the policy's own pick by **+0.062 win probability per decision [+0.045, +0.079]**; 1 rollout already buys **+0.025 [+0.012, +0.037]**; the critic buys **+0.008 [−0.005, +0.021]** (§2.3). The old playout arm bought nothing in games because its ACTING RULE demanded each pair be RESOLVED at 2 SE and so acted on ~5 % of pairs at 4 rollouts. More rollouts do still pay (8 vs 1: **+0.037 [+0.025, +0.050]**), so the curve is not flat, but the first few rollouts carry most of the value and cheaper multipliers exist (a truncated leaf, a luck-adjusting control variate, a regret-aware acting rule). **Pairing (CRN) is measured, not predicted, at VRF ≈ 1.06–1.13 in today's dice mode** (§5.2). The training side is separate: a frozen-trunk READOUT refit on de-noised labels does not help (one checkpoint); a TRUNK trained on sibling targets is untested |
| **the pilot (2026-10-11, measured)** | ORACLE world, the closing test's end-state and production seeds, 600 own states each: LEAF-K8 +0.081 / +0.071 per decision, the critic +0.026 / +0.012, still climbing at K16. HONEST worlds (8 Smogon-prior or belief-sampled worlds that replay our observations byte-equal): the gain is GONE (LEAF-K8 +0.007 / +0.004, not clear of 0 or of the critic; R-INFO +0.07 on both): the oracle's edge was hidden information about the opponent's team (moves and the never-seen Pokémon both carry it: `design_hidden_info_binding.md` §16.1). The one honest signal: on the end-state seed the one-ply critic search +0.013 [+0.001, +0.026] and a 4-turn leaf +0.017–0.020, small and unproven in games (§7.11–§7.12, §13). **On the fixed builder (v2, §7.14), same verdicts** (end2 critic +0.014, 4-turn K8 +0.021); worlds from the network's MOVE belief: LEAF-K8 +0.018 / +0.009, not clear of their critic; with the seen mons' TRUE moves +0.042 / +0.018 (half / a fifth of the oracle gap). An offline per-action value head on oracle labels: −0.004, null (§7.13) |
| the caveats that bound every number above | ORACLE world: the playouts know the opponent's real team and sets, and the critic does not (§3 row 5); determinization is DEFERRED (owner, 2026-09-23), so none of this transfers to the ladder yet. Off-distribution states for that checkpoint. A greedy-continuation truth, not Nash. A per-decision improvement is not a per-game win rate. POST-HOC on banked rows: the pilot re-measures it on the adopted end-state checkpoint's own states |
| the RNG finding (re-verified) | ONE PRNG per battle (`BattleState.prng`, a port of Showdown's `prng.ts`); every die of both sides comes from it in execution order (47 direct call sites, 46 on the driver path, plus 7 `speed_sort` sites). A reseed at the branch shares the STREAM across siblings, not the roll-to-event MAPPING. Draw COUNTS depend on the action far more than the first draft said: speed-tie shuffles at every `eachEvent` when the two actives tie, two always-tied handler pairs, secondaries drawn into a KO, and in gen 3 ANY faint cancelling the rest of the turn (§5.1) |
| the proposal | two COUNTERFACTUAL-ONLY dice modes, never reachable from training: **S1 per-turn reseed** (≈ 0.5–1 agent-day; the hook must sit BEFORE the end-of-turn Quick Claw roll) and **S2 counter-keyed draws** (≈ 2–3 agent-days; keys refined in §5.3). Both are equal IN LAW to normal play by construction (§5.4). **Demoted:** each is built only if the pilot says a FULL-length rollout leaf is still needed after the cheaper levers (§7.5 R-PAIR) |
| the pilot (§7, revised) | the closing test's adopted checkpoint; **600 eligible states stratified by the policy's top-2 gap** (torn states are a stratum, not the sample: the banked read finds the leaf's value NOT concentrated there); **all legal actions**; 32 shared seeds (8 for the leaves, 24 for the truth); greedy continuation; a per-turn value trace. **Primary metric: DECISION IMPROVEMENT** over the policy's own pick (unbiased against held-out truth seeds). Scorers: the critic, the rollout leaf at K = 1/2/4/8, TRUNCATED leaves (d = 1/2/4 turns then the critic), an AlphaGo-style mix, policy-prior-restricted leaves. The independent-seed control is DROPPED (the derangement estimator reads 1.000 [0.996, 1.005] on 10,667 banked pairs) |
| cost | ≈ 134,000 CPU playouts ≈ 4–15 CPU-hours (0.10 CPU-s per playout measured in steady state on the blob arm; the end-state network's cost UNVERIFIED), capped at 12 by the size rule, at `nice -n 19` beside the live run. **No GPU** |
| fit | after the closing-test verdict (its adopted arm is the frozen checkpoint), alongside the bf16 A/B (GPU; this is CPU) |

---

## 1. The problem, and the owner's question

A one-ply search picks, at a decision, the action whose successor looks best. That needs a scorer that **orders
sibling actions at the same state**, and, more exactly, one whose ARGMAX is a better action than the policy's own pick.
Today's evidence on the win-prob critic, with its provenance (the critic has changed under these numbers):

- The ai_v12 / ai_v13 heads (September 2026, pre-Rustboro, the Python encoder on the Rust sim bridge) ordered
  contested siblings at **0.567–0.578** across twelve heads (UNDERSTANDING §4.x). The Rustboro-era X5 blob arm
  (`rb_x5ab_blob_s1001`, 15M, the Rust core) reads **0.5932 [0.5578, 0.6274]** on Lane S contested pairs
  (`crn_label_refit_2026-10-06/result.md`; a different state set and truth, so not a level comparison).
- An 8-rollout leaf reads **0.670** on those same blob pairs (+0.077 [+0.035, +0.115]).
- Every naive search built on a critic leaf lost or tied (`search_dividend_winprob_heads_2026-09-11`, ai_v12 heads:
  0.495–0.507 paired mirror win rate, none clear of 0.50). **The end-state critic's sibling ranking has never been
  measured** (the pilot's first read of it).

The owner's worry: buying the playout-level ordering by brute force needs ~10× more rollouts than the current regime
can produce. The orchestrator's answer was that brute force buys discrimination only at √n, and that cheaper levers
exist. This doc turns that answer into claims that can fail, prices each lever, and registers a pilot. **The review's
reframing:** search consumes DECISIONS, not resolved pairs. A pair the rollouts cannot resolve is, on average, a pair
where picking wrong costs little, so the right currency is the decision's improvement, and the question becomes "how
many rollouts per decision buy how much improvement", which the banked rows already answer in part (§2.3).

---

## 2. Definitions, and what is already measured

### 2.1 Definitions

| term | meaning | the meter here |
|---|---|---|
| **calibration** | predicted win probabilities match observed frequencies. A monotone remap fixes it without changing any ORDER | ECE against a truth mean |
| **discrimination (resolution)** | the scorer ORDERS states or actions the way their true values are ordered. A rank property, invariant to any monotone remap | AUC; pairwise accuracy |
| **GLOBAL AUC** | wins vs losses separated ACROSS states: "is this position winning?" Dominated by between-state variation (material, matchup) | the critic's own win-prob vs the outcome: **0.766 / 0.763** (legacy / static seed means; `probe_battery_2026-10-09/critic_auc.json`) |
| **SIBLING RANKING** | at ONE state, which of two ACTIONS leads to the better outcome: `sign(V(s′_a) − V(s′_b))` vs the sign of the true gap. A critic can have a high global AUC and a near-chance sibling ranking | pairwise accuracy on non-tied sibling pairs under shared dice (UNDERSTANDING rule 25). **Weights a near-tie the same as a decisive pair** |
| **DECISION IMPROVEMENT** (added by the review) | IMP(s) = E[ T(â_s) − T(top1) ]: how much better, in win probability, the scorer's argmax over the legal actions is than the policy's own top-1, scored against a truth T on seeds the scorer never saw. Unbiased (no max over noisy truth means is taken). Zero for a scorer that agrees with the policy; it counts a near-tie as nearly free and a decisive error as costly, which is what a search's results in games are made of | §7.4 D1 (the pilot's PRIMARY) |
| **true sibling gap** Δ_ab(s) | Q(s,a) − Q(s,b) under a FIXED continuation policy in the TRUE world (policy evaluation): the expected outcome of "this action, then that policy on both sides" | the mean over M shared seeds of `o_a − o_b` |
| **ORACLE vs HONEST world** (added) | every playout tool here plays from the TRUE battle (both real teams; `truth.py` `to_log`); each side's policy still sees only its own one-sided rows. So a rollout leaf is an ORACLE leaf: it estimates the true-world Q, while the critic estimates E[Q \| observation]. An HONEST leaf needs determinization (sampled opponent worlds), DEFERRED by the owner 2026-09-23 (`program_rust_core.md` §6a) | stamped `world=oracle` on every number |
| **TORN state** | the policy itself is undecided: its top-2 masked-logit gap is STRICTLY BELOW the 40th percentile of the eligible pool (`fork_arm.contested_threshold`, `gen3_fork_select_v1`; the strict `<` is what `crn_label_refit_2026-10-06/score.py` applied). Since π(top2)/π(top1) = exp(−gap) exactly under the masked softmax, a probability-ratio cut is the SAME ordering (§10 Q8). The blob arm's cut was 0.597 logits, i.e. π₂/π₁ > 0.55 | — |
| **separable pair** | a pair whose gap the playouts resolve at budget M: `|Δ̂_M| > 1.96 · SE_M` (paired). A property of the BUDGET as much as of the game: every pair with Δ ≠ 0 is separable as M → ∞ | §7.4 M2 |
| **the irreducible-luck ceiling** | two different limits: (i) a SINGLE game outcome is a Bernoulli draw, so a yardstick of single outcomes caps any scorer (the single-rollout label mis-ordered top1 vs top2 39.7 % of the time on arm W, ceiling ≈ 0.61; `leaf_ceiling_controls_2026-09-19/`); (ii) many sibling pairs are TRULY near-tied: no scorer orders them, and the decision currency charges almost nothing for them. (i) shrinks with M; (ii) does not | (i): split-half agreement; (ii): the method-of-moments gap SD (§7.4 M2) |

**The pooled-correlation trap, named in advance.** The Python fork arm saw **79.7 %** of branch pairs TIED (same
outcome; `designs/training/forks.md` §2). That is NOT evidence that pairing correlates sibling outcomes. With no
within-state correlation at all, heterogeneity in p across states inflates the tie rate (p ∈ {0.1, 0.9} gives
P(tie) = 0.82). Correlation is measured only WITHIN a state, across seeds, after centring each action's mean
(memory note `feedback_pooled_correlation_simpson_trap`). The review's §2.3 read does exactly that.

### 2.2 What the repo already knows (each claim with its tag AND its provenance)

**Provenance key.** *v13-W* = arm W, `ai_v13_02_flywheel_winprob` @ 75,005,952, config_version 119, `ARCH_SIGNATURE`
`gen3_critic_route_wave_v1`, `win_prob_mode shaping`: pre-Rustboro, pre-X5, Python encoder, playouts on the Rust sim
bridge. *rb-blob* = `rb_x5ab_blob_s1001` @ 15.05M (pin `e5e660dd`): Rustboro era, the Rust env core, the win-prob-only
critic, X5's blob arm (not the end state), read on the Lane S bank (ai_v14-lineage eval traces: OFF its own
distribution). Every playout in both is ORACLE-world, greedy on both sides.

| fact | tag | provenance | source |
|---|---|---|---|
| The critic ranks contested siblings at 0.567–0.578 across **twelve heads** (two 10M, two 75M+, refits, a 6× wider head, a ranking term, a pre-pool tap). A READOUT fitted on the frozen trunk's features in 1.1 s matches the 75M head | MEASURED | ai_v12 / v13-W heads; **transfer to the end-state critic: UNVERIFIED** | UNDERSTANDING §4.x; `offline_leaf_fit_2026-09-18/` |
| A **rollout leaf** beats it: 0.543 / 0.580 / 0.613 / 0.652 / 0.671 at K = 1/2/4/8/16 on the top1/top2 column vs the critic's 0.574. Knee at K = 4 (K = 8 on the leaf column) | MEASURED, DETECTED at K ≥ 8 on the column | v13-W | `rollout_leaf_kcurve_2026-09-19/` |
| **The acting rule threw the leaf away**: `|mean d| ≥ 2·SE`, ≥ 4 pairs, resolved 4.5 % of pairs at R = 4 and 12.5 % at R = 16; live, it changed 1 of 250 decisions. When it resolved, it was right 83–92 % of the time (a selection effect) | MEASURED | v13-W; **REPRODUCED by the review on rb-blob**: 6.7 / 15.3 / 17.7 / 26.9 % at R = 4/8/16/32 on contested pairs, 4.9 / 12.3 / 12.3 / 18.0 % on top1/top2 (§2.3) | same; `value_disc_review_2026-10-11/pairing_read.out.jsonl` |
| **A de-noised LABEL does not help a frozen-trunk READOUT**: refit on the mean of 8 shared-dice rollouts: REFIT-K8 − BASE **−0.014 [−0.032, +0.002]** (a gain is excluded); K8 vs K1 label no difference. The 8-rollout leaf beats the head by **+0.077 [+0.035, +0.115]**. The refit buys calibration (ECE 0.065 → 0.032), not resolution | MEASURED · NOT DETECTED, gain excluded · ONE checkpoint, 3,247 training actions, the trunk FROZEN, the readout sees `value_pooled` of the one-ply successor only | rb-blob | `crn_label_refit_2026-10-06/result.md` |
| On STARVED near-best actions vs DOMINATED ones the head is at 0.440 while 8 rollouts are at 0.885 | MEASURED · descriptive | rb-blob | same, M3b |
| λ-return targets for the win-prob BCE (λ 0.9, 0.95): the 0.9 resolution gain was NOT CONFIRMED by its replicate and 0.95 failed its registered claim. `--win-prob-lambda` is deleted (L2) | MEASURED · NOT CONFIRMED | ai_v12 ladder arms (2026-09-11) | `designs/deleted_flags.md`; ledger 2026-09-11 (L17453, L17578) |
| Contested-state FORKS into the PPO buffer (top-2 + random, CRN dice and draws) did not move the head: Δ −0.0003 [−0.0148, +0.0136] | MEASURED · NOT DETECTED | `ai_v13_03_fork` (pre-Rustboro) | `fork_arm_read_2026-09-16/`; `designs/training/forks.md` |
| The top-1 vs top-2 true gap: E\|gap\| ≈ 0.177 (sd 0.222) on the win scale, while the policy's top-1 edge over its top-2 is +0.008, not clear of zero. **Corrected reading:** this is NOISE-CORRECTED (method of moments: observed variance minus the label-noise variance), not "biased up by noise", and E\|gap\| = sd·√(2/π) ASSUMES a Normal gap; a spiky distribution (many near-ties, few large gaps) has a smaller E\|gap\| at the same sd. On rb-blob the same estimator gives a top-1/top-2 gap sd of **0.129** (contested) and the split-half agreement (0.577, n = 78) is below what a Normal gap of that sd predicts (≈ 0.67): the spiky shape | MEASURED (v13-W); REVIEW read (rb-blob) | v13-W; rb-blob | `leaf_ceiling_controls_2026-09-19/` §5.3; `value_disc_review_2026-10-11/` |
| Within a decision's one-step value-target variance, the DICE carry 13.9 % (uniform over legal) / 26.5 % (behaviour-weighted); the opponent's action the most | MEASURED · Node era, 140 decisions | Node era | memory `project_three_axis_value_variance` |
| 🚨 **"CRN in this sim shares the dice STREAM, not the roll-to-event MAPPING"**: a single-seed action sweep over-read the action effects by ~2× because a different action consumes the stream differently | MEASURED · Node era; **now measured on the Rust core too** (§2.3: ρ ≈ 0.06–0.12 at the terminal) | Node era; rb-blob | same; §2.3 |
| Playout cost: **0.21–0.23 CPU-s** per playout in the refit's PILOT on a loaded box; **0.10 CPU-s in steady state** over 160,256 playouts (~30 sim turns each, greedy both sides, CPU torch forward) | MEASURED | rb-blob | `crn_label_refit_2026-10-06/README.md` Amendment 1; `result.md` § Cost |

### 2.3 The review's reads of banked rows (POST-HOC, 2026-10-11)

The refit's committed held-out truth rows hold, for each of 563 Lane S turns, EVERY legal action's outcome on the SAME
32 `sodium,` seeds (rb-blob greedy on both sides, Rust core, oracle world). That is the pilot's M1 at the terminal,
already played. Three scripts (`research_state/measurements/value_disc_review_2026-10-11/`, outputs beside them) read
it; battle-clustered bootstrap, 1,000–2,000 draws, `default_rng(20261011)`. POST-HOC and descriptive: nothing here is a
registered verdict, and the pilot re-measures every one on the adopted checkpoint's own states.

| read | value [95 %] | what it settles |
|---|---|---|
| **VRF(terminal), S0, all 10,667 held-out pairs** | **1.057 [1.045, 1.072]** (ρ 0.059) | today's pairing is worth ~6 % fewer playouts |
| contested turns, all pairs (3,398) / top1\|top2 (122) | 1.086 [1.052, 1.125] / 1.125 [1.039, 1.221] | the first draft's prediction (1.0–1.3) holds |
| by class (contested): move-move / move-switch / switch-switch | **1.276 [1.194, 1.381]** (ρ 0.23) / 1.042 / 1.046 | some luck IS shared where the draw profiles match; almost none otherwise |
| derangement VRF (seed j vs j+1), all pairs | **1.000 [0.996, 1.005]** | the unpaired-variance estimator is unbiased from shared-seed data alone: the independent-seed control is redundant (Q4) |
| separable share at M = 32 (contested all pairs / top1\|top2) | 0.289 / 0.197 | the "ceiling" depends on the budget; 30 % of contested pairs resolve at 32 paired playouts |
| method-of-moments true-gap sd, win scale (contested all / top1\|top2) | 0.183 / 0.129 | real within-state spread exists; the top-2 pair is the hard column |
| **DECISION IMPROVEMENT over the policy's top-1, ALL legal actions, 468 eligible free turns** | **LEAF-K8 +0.062 [+0.045, +0.079]** · LEAF-K1 +0.025 [+0.012, +0.037] · CRITIC +0.008 [−0.005, +0.021] | the playouts carry decision value the critic lacks; even one rollout carries some |
| paired contrasts: LEAF-K8 − CRITIC / LEAF-K8 − LEAF-K1 | **[+0.038, +0.069]** / **[+0.025, +0.050]** | more rollouts DO still pay per decision (the owner's question is not moot) |
| by the policy's top-2 gap: the torn 40 % (187 turns) / the most decided 20 % (94) | LEAF-K8 +0.049 [+0.028, +0.073] / **+0.082 [+0.044, +0.125]** | the value is NOT concentrated on torn states: the policy's confident picks have larger stakes (mean truth spread 0.23 → 0.37 from the first quintile to the last). "Focus on torn states" is the wrong selector on this checkpoint |
| contested turns, 3 options (top1, top2, a hash-chosen random): pairwise accuracy CRITIC 0.609 vs LEAF-K8 0.604; improvement CRITIC +0.0001 vs LEAF-K8 +0.013 | descriptive (179 turns) | equal pairwise ACCURACY, unequal DECISIONS: the accuracy currency hides where the critic is wrong on what matters (Q3) |

**What these reads do NOT settle.** (1) The ORACLE world: an honest leaf (determinized) may lose much of the
+0.062; how much is the price of hidden information plus the determinizer's error (`program_rust_core.md` §6a's
oracle yardstick). (2) Off-distribution states: rb-blob's policy may be confidently wrong on ai_v14-lineage states,
inflating the improvement. (3) A per-decision improvement in the greedy continuation's Q is a one-step policy
improvement; how it compounds over a game against an opponent that adapts is a battery question. (4) The end-state
checkpoint. The pilot (§7) addresses (2) and (4) and stratifies by hidden information for (1).

**The reading that frames this doc (revised).** The critic READOUT is not label-limited, not loss-form-limited, not
width-limited and not (at the readout level) moving-target-limited (§6); whether the TRUNK is, under sibling-paired
targets, is untested. What separates siblings is in the PLAYOUTS, and part of what the playouts know is the
opponent's real team. So "buying discrimination" splits into two products with different economics:
- **A. a better VALUE FUNCTION** (training side): the bound is the representation / coverage of the states search
  queries. Rollout VOLUME into the same readout does not buy it (measured, one checkpoint). The levers are the
  representation (e), coverage, a trunk trained on sibling-level targets (j), and eventually a search-improved policy
  to evaluate (f).
- **B. a better SEARCH-TIME DECISION** (inference side): an oracle rollout leaf already improves decisions; its
  price is playouts per DECISION. Here the acting rule, truncation, control variates, candidate allocation and
  pairing are the levers, and the owner's "order of magnitude" is the wrong worry: the measured curve says the first
  rollouts buy the most.

---

## 3. The five error sources, and which lever addresses each

| source | what it is | levers that address it | evidence that it binds TODAY |
|---|---|---|---|
| **1. LABEL NOISE** | the training target is one game outcome: high variance | TD(λ) / bootstrapped targets; K-rollout labels; CRN-paired labels | **not binding for the readout** — K8 vs K1 refit no difference; λ arms not confirmed (§2.2). In the large-data limit a regressor's minimizer E[y \| x] is the same for a single outcome and a K-mean, so noise only costs samples; consistent with the null |
| **2. LUCK** (estimator variance) | a search-time or yardstick estimate of Δ from finite playouts carries dice variance (the opponent's team is fixed in the oracle world) | **an acting rule that spends noise wisely** (regret, not resolution); truncated rollouts; control variates (AIVAT-style); pairing (CRN, split streams); more rollouts (√n); candidate allocation (sequential halving) | **binding for the 2-SE acting rule** (5–7 % of pairs resolve at R = 4); **NOT binding for an argmax decision** at K = 8 (§2.3). Part of it is irreducible (§2.1 (ii)) |
| **3. REPRESENTATION / COVERAGE** (bias) | what `value_pooled` encodes about a one-ply difference; which states it was trained on (the successors of starved actions are rarely visited) | the end-state facts and depth (closing test; `probe_battery_2026-10-09` hunt list); a per-action value read (`design_q_head.md`); a trunk trained on sibling targets; training data on the states search queries | **the measured bound for the READOUT**: twelve ai_v12/v13 heads on 0.567–0.578 and the rb-blob refit null. UNVERIFIED for the trunk and the end state |
| **4. MOVING TARGET** | the critic chases π_t; its target V^{π_t} changes as π learns | freeze for measurement (policy evaluation); staleness meters (§6) | **not binding at the readout level** — readout fits on v13-W's frozen self-play match the live head (`offline_leaf_fit_2026-09-18/`). UNVERIFIED for a full fresh value NETWORK and for the end state |
| **5. HIDDEN INFORMATION** (added by the review) | the playouts (leaf AND yardstick) are in the TRUE world; the critic sees one side's view. In gen 3 the hidden part is IDENTITY and MOVESET, not material (`leaf_ceiling_controls_2026-09-19/` §4.4: 1.94 of 6 opponent mons unrevealed at the average successor) | determinization (DEFERRED, owner 2026-09-23); the X5 belief tokens as the sampler's proposal; for TRAINING, oracle labels are correct targets (a regressor on them converges to E[Q_true \| obs]) | **UNMEASURED.** Part of every leaf-minus-critic gap above is this, and no critic can close it. The pilot stratifies by the count of unrevealed opponent mons (§7.4 D2) as the free proxy |

---

## 4. The levers, with an expected cost per unit discrimination

**Assumptions** (back-of-envelope; MEASURED where marked):
- Outcomes on the win scale {0, 1}. The UNPAIRED difference of two actions' single outcomes has variance **≈ 0.28
  (SD ≈ 0.53) on contested Lane S pairs** (MEASURED, rb-blob: mean s²_a + s²_b = 1.11 on the ±1 scale); paired in S0,
  0.256 (SD 0.51).
- A pair with true gap Δ, estimated from K paired playouts with within-state correlation ρ, is ordered correctly with
  probability ≈ Φ(|Δ|·√K / (0.53·√(1−ρ))). The playouts needed for a fixed resolution scale as **K ∝ (1−ρ) / Δ²**;
  VRF = 1/(1−ρ) divides the bill.
- Worked numbers for a 2-SE RESOLUTION at 50 % power (|Δ̂| ≥ 2 SE when |Δ| = 2 SE): Δ = 0.18 needs K ≈ 32 paired;
  Δ = 0.05 needs K ≈ 420. 80 % power needs ≈ 2× more. **This is the cost of RESOLVING, which a decision does not
  need**: an argmax decision is wrong mostly where |Δ| is small, and there a wrong pick costs ≈ |Δ|.

| lever | attacks | price model | expected gain per unit cost | confidence |
|---|---|---|---|---|
| **(0) brute force**: more independent rollouts | luck | √n per pair. Per DECISION (rb-blob, all legal actions): K1 +0.025, K8 +0.062 improvement | the baseline every lever is priced against | MEASURED (K-curve; §2.3) |
| **(a) pairing / CRN** | luck in the DIFFERENCE | free in compute once the dice align; S1 ≈ 0.5–1, S2 ≈ 2–3 agent-days (§5.3) | S0 **MEASURED 1.06–1.13**; move-move 1.28. What S1 / S2 would reach is UNMEASURED; even a VRF of 2 halves K, and the cheaper levers below cut K or the rollout length more | S0 MEASURED (rb-blob); S1/S2 UNVERIFIED |
| **(b) bootstrapped targets (TD(λ))** | label noise (training side) | cheap (a target change) | **low**: the label is not the bound (§2.2). A bootstrapped target can also import the critic's own sibling blindness | MEASURED (indirectly) |
| **(c) focus the spend** (active learning) | where the budget goes | a selector | **a POLICY-gap selector is the wrong one on rb-blob**: the leaf's improvement is +0.049 on torn states and +0.082 on the most decided 20 % (§2.3). A STAKES selector (the critic's Q̂ spread, an ensemble's disagreement, a 1-rollout screen) is the candidate | REVIEW read (rb-blob); UNVERIFIED on the end state → **D2** |
| **(d) ensembles for uncertainty** | WHERE to spend rollouts (V's own doubt as a gate) | the X26 ride-along V ensemble (`--ridealong-ensemble K`) exists, OFF | a GATE for (c), not discrimination by itself. Whether disagreement predicts the leaf's improvement is untested | UNVERIFIED |
| **(e) representation** (the end state) | the critic's bias | already being paid (the closing test, ≈ 47 GPU-h) | the only lever with evidence against the measured readout bound. Its effect on SIBLING decisions has never been measured | UNVERIFIED → D1 on the adopted arm gives the first read |
| **(f) search-as-teacher** (the AlphaZero flywheel) | policy and critic together | needs a search that BEATS the policy first | the long-run product; not priced here | — |
| **(g) truncated / mixed leaf** (added) | rollout LENGTH and luck after the cut | d turns then the critic: cost ≈ d / 26 of a full rollout (a rollout runs ≈ 25.7 turns, `rollout_leaf_kcurve`); AlphaGo's mix (1−λ)·v + λ·z | if a d ≤ 4 truncated leaf keeps most of the improvement, it is a **6×–26× cheaper leaf** with less luck (luck after the cut is replaced by the critic's bias). Tesauro & Galperin 1996 found truncated rollouts "a favourable trade-off" in backgammon | UNVERIFIED → **R-TRUNC**, free in the pilot |
| **(h) luck-adjusting control variates** (added) | luck along each playout, no sibling alignment needed | branch-turn form: free (the per-turn value trace; X − β(V_{t+1} − its leave-one-out mean)); per-turn form: k extra one-turn dice samples per turn | AIVAT cut the SD of a poker match by 85 % (44× fewer games); GNU Backgammon's rollouts subtract each roll's luck as standard. Unknown here | UNVERIFIED → M1 reads the branch-turn form free; the per-turn form is a priced follow-up |
| **(i) the acting rule and candidate allocation** (added) | how the leaf's information becomes a decision | free (a rule change); sequential halving over the policy's top-k (Gumbel AlphaZero) spends the budget on contenders | the measured gap between "act on the argmax" (+0.062) and "act only on a resolved pair" (~0) is the largest single factor in this doc | REVIEW read (rb-blob) → **D1's PRIOR-k-K scorers** |
| **(j) sibling-level training signal for the TRUNK** (added) | representation | a per-action advantage head on CRN-paired DIFFERENCES (`design_q_head.md`); auxiliary one-ply consequence targets (KataGo-style); a trunk fine-tune on paired labels | the readout refits froze the trunk; the trunk's capacity to carry the within-state signal is the untested half of "the representation is the bound" | UNVERIFIED; GPU; its own registration |

**The answer to "do we really need 10×?" (revised).** For RESOLVING sibling pairs at 2 SE, yes: a near-tie needs
hundreds of playouts, and pairing in today's dice mode buys ~1.1×. **But resolution is the wrong target.** For the
DECISION a search makes, the banked read says 8 rollouts per action already buy ≈ +6 points of win probability per
decision over the policy (oracle world, off-distribution states, one checkpoint), 1 rollout buys ≈ +2.5, and the
critic ≈ 0. The binding constraints are the acting rule (it discarded the value), the information question (oracle
vs honest), and cost per decision (≈ 7 legal actions × K × ~26 turns; truncation attacks the 26). The pilot measures
the curve on the adopted checkpoint's own states with the cheaper leaf forms beside it.

---

## 5. The RNG-alignment investigation (from the code at `c1fae513`, re-verified by the review)

### 5.1 How the Rust engine draws randomness

| # | finding | where |
|---|---|---|
| R1 | **ONE PRNG per battle.** `BattleState.prng: Prng`, a port of Showdown's `sim/prng.ts`, pinned against **2,916** golden records from the real `prng.js` (NEXT, RANDN, RANDMN, CHANCE, SHUFFLE; `sample` and `random_float` are not covered directly). Two backends chosen by the seed prefix: `sodium,<hex>` (ChaCha20: one block per `next`, re-keyed from bytes 0..32, output bytes 32..36) and the gen-5 64-bit LCG (`gen5,<hex16>` or decimal `m,n,o,p`; output = the upper 32 bits). Every primitive takes ONE `next()`: `random(n)` = ⌊next·n / 2³²⌋, `random(m,n)` = ⌊next·(n−m) / 2³²⌋ + m, `random_chance(a,b)` = `random(b) < a`, `sample` = `random(len)` (even for len 1); `shuffle_range` takes k−1 draws for a group of k | `src/rust_sim/src/prng/{mod,gen5,sodium}.rs`; `state.rs` (`pub prng: Prng`); `src/rust_sim/tests/vectors/prng_golden.txt` |
| R2 | **Every die of BOTH sides comes from that one stream, in execution order.** 47 direct production call sites (46 on the driver path; the 47th is the legacy `run_turn`'s Quick Claw roll) plus 7 `speed_sort` sites (6 on the driver path). By purpose: ACCURACY (`turn/speed.rs`, every numeric accuracy, 100 % included, skipped only for never-miss, drawn even into an immune target); CRIT; DAMAGE ROLL `random(16)` (incl. Future Sight and the confusion self-hit); SECONDARY (incl. Tri Attack's chance and pick, King's Rock); MULTI-HIT count; DURATIONS (sleep, confusion, partial trap 3–6, Outrage/Thrash/Petal Dance, Uproar, Encore 3–6, Disable 2–5); ACTION CHECKS (thaw 1/5, confusion 1/2, attract 1/2, full paralysis 1/4, the Protect/Endure stall chance); PICKS (Sleep Talk, Conversion 2, stat berry, Effect Spore); the PHAZING pick; ITEM / ABILITY PROCS (contact procs, Cute Charm, **Focus Band on every damage event to its holder**, Shed Skin, Trace); QUICK CLAW; the `insertChoice` splice tie; the turn-0 gender draw; SPEED-TIE shuffles. No draw sites exist for Metronome, Assist, Mirror Move, Present, Magnitude, Spite or Bide (Psywave, Bide, Fly, Dig, Dive and Bounce panic as unsupported) | `src/rust_sim/src/turn/*.rs`, `event.rs` |
| R2b | 🚨 **QUICK CLAW is ONE battle-wide roll per turn, drawn whatever the items, at the END of turn t** (after residuals, the DisableMove / trap shuffles and `bump_active_turns`), and it sets turn t+1's order. So the BRANCH turn's roll was drawn from the RECORDED stream before any reseed, and is shared by every sibling | `turn/driver.rs` (the end-of-turn block before `bs.turn += 1`; turn 0's roll at the start) |
| R2c | 🚨 **SPEED-TIE shuffles reach far beyond the action queue**: `speed_sort` runs at every `eachEvent` (BeforeTurn, an Update after each action, switch-ins, residuals: 22 calls), the residual handler sort, and the end-of-turn DisableMove / trap shuffles. With the two actives at EQUAL speed, each of those draws a size-2 shuffle, whatever the actions, and their number depends on how many actions ran and whether a mon fainted. Two effect-handler pairs ALWAYS tie and draw with no speed tie at all: the SetStatus clause pair (one draw per status application) and the ModifyDamagePhase1 screens (one draw per hit with ≥ 2 screens up) | `turn/speed.rs` (incl. the always-tied pairs), `turn/residuals.rs`, `turn/driver.rs` |
| R3 | **PARITY-only DISCARDED draws** consume the stream with no effect: the `selfDrops` `random(100)` (Overheat / Superpower; defined in `residuals.rs`, called at move time), the non-Ghost Curse `selfDrops` `random(100)` (`status_moves.rs`), Rest's `slp.onStart` `random(2,6)` (`status_moves.rs`), Trace's `random(1)` (`event.rs`), the SetStatus clause and screen shuffles (their result is never used). And MOOT-value draws: the crit roll under Battle Armor / Shell Armor, Cute Charm on a same-gender attacker, a secondary behind a Substitute, `sample` with n = 1. Even a no-op mechanic shifts the stream | same |
| R4 | **Training AND eval battles use the LCG backend.** The env core stages `ep_seed` as four 16-bit words and joins them into the decimal `m,n,o,p` form; the Rust eval core's seeds are four 16-bit words too. ChaCha20 (sodium) appears only for a seedless bridge START and for the truth tool's seeds | `src/rust_env/src/core/pool.rs`; `src/agents/training/rust_eval/seeds.py` |
| R5 | **Counterfactual tooling REPLACES the whole stream at the branch point** — except the training fork arm. `BridgeSession::reseed(seed)` sets `st.prng = Prng::new(seed)`; the playout tool reseeds each branch before any feed (`Game::branch(Some(seed))`). A root at a divergence turn sits at the START of turn T, before any turn-T choice: the branch turn's own dice come from the new seed (its Quick Claw roll does not, R2b). The truth tool roots at a COMMAND INDEX (`branch_turn` → `cmd_index`); whether the other side's turn choice is the recorded one or answered by the greedy policy depends on the log's command order (`root.other_open`); either way it is identical across siblings. `search_driver`'s `reroll` / `reroll_many` rebuild each arm in a FRESH session from turn 1 and reseed at turn start, resolve ONE turn only, and pick forced switches inside it with `AuxRng`. The persistent search tree clones the node and reseeds unless the seed is `"original"`. **The training fork arm keeps the battle's own stream (seed `null`)**, still shared from the branch. The truth tool's seeds are `turn_seeds(id, S)` = `sodium,` + 32 hex of sha256, NESTED (seed k depends only on k) | `src/rust_sim/src/bridge.rs`; `src/rust_env/src/search/{game,playout}.rs`; `src/rust_sim/src/bin/search_driver.rs`; `src/main/policy_spectrum/truth.py`; `src/agents/training/rust_rollout/fork.py` |
| R6 | **Policy-SAMPLING draws are already counter-based**: a pure function of (run seed, stream = 0 for p1 / 1 for p2, env, episode, the per-SIDE decision ordinal `dec_n`) via a splitmix64 chain, inverse-CDF on 53 bits over the legal log-probs. Siblings that share the parent's keys consume the same uniform at the same `dec_n`; `dec_n` slips when one branch has an extra decision (a forced switch after a faint). `play_out` itself has no sampler (its policies are `greedy` and a numpy `uniform_random`) | `src/agents/training/keyed_draw.py`; `designs/training/forks.md` §14.3 |
| R7 | The search driver's follow-up `AuxRng` (FNV-1a of the seed string → mulberry32) is a SEPARATE stream from the battle's dice, used by its `random` follow-up policy and `reroll`'s forced switches. It does not touch a policy playout | `src/rust_sim/src/search.rs` |
| R8 | **Hidden information (added).** Every playout tool plays the TRUE world: `truth.py`'s `to_log` passes both real teams and the engine replays the real input log; each side's policy sees only its own one-sided rows. No determinization exists in the current tools (it lived in the deleted `main.search_dividend`, `designs/deleted_flags.md`) | `src/main/policy_spectrum/truth.py`; `src/rust_env/src/search/game.rs` |

### 5.2 The consequence: sibling alignment decays at the first differing draw (now MEASURED)

Two siblings that share a seed start the branch turn with the same stream. They stay aligned only while they consume
the SAME draws in the SAME order. That breaks almost at once:
- **a damaging move consumes several draws (accuracy, crit, roll, any secondary and procs); a switch usually none**
  (it can draw: Trace, a splice tie, a speed-tie shuffle in an Update, Pursuit), so move vs switch misaligns the
  opponent's dice in the branch turn itself;
- **two moves differ in draw count** when one has a secondary (Ice Beam's freeze roll vs Surf's none), a multi-hit
  count (each hit then draws crit, roll, secondary and procs, stopping at a faint), never-miss accuracy, or a
  fixed-damage effect (accuracy only); a secondary is drawn even into a KO or behind a Substitute (only Shield Dust
  skips it); Focus Band draws on every damage event to its holder;
- **ORDER changes**: a switch or a priority move goes first, so the opponent's draws come from different positions.
  Worse than independence in principle: a draw that was OUR luck in one sibling can be the OPPONENT's in the other
  (an anti-correlating coupling); measured on balance it is ≈ independent (below);
- **in gen 3 singles ANY faint ends the turn's actions**: Showdown cancels every remaining move AND switch of the
  non-fainted actives and skips to residuals (`battle.ts`, the `gen <= 3 && singles` branch; the port's
  `turn/driver.rs` `cancel_active_actions`), so a KO in one sibling removes every later draw of that turn;
- **speed ties and the always-tied handler pairs** (R2c) draw a number of shuffles that depends on how many actions
  ran, and the R3 parity draws make even a no-op difference shift the stream.

After the shift, sibling A's draw i is sibling B's draw i + δ, effectively independent for ChaCha20 or the LCG. **The
review measured it** on the refit's banked rows (§2.3, rb-blob, `sodium,` seeds, greedy): **VRF(terminal) = 1.057
[1.045, 1.072] over all pairs, 1.086 on contested pairs, 1.125 on top1|top2, and 1.276 [1.194, 1.381] on move-move
pairs** (ρ 0.23) against ≈ 1.04 on move-switch and switch-switch. So the pairing the tooling calls "COMMON RANDOM
NUMBERS" buys ~6–13 % in today's mode, and the only class with materially shared luck is the one whose draw profiles
match longest. Whether ALIGNED dice would share more luck (S1 / S2's premise) is UNMEASURED: the move-move ρ of 0.23
is the hint that some would be shared.

### 5.3 The proposal: two counterfactual-only dice modes (DEMOTED to conditional on R-PAIR)

**S0, the status quo, is unchanged and byte-identical.** Two new modes are selected ONLY by a new seed PREFIX that the
training path cannot produce:

| mode | seed prefix | what it does | aligns | build |
|---|---|---|---|---|
| **S0** (today) | `sodium,` / `gen5,` / `m,n,o,p` | one stream per battle | up to the first differing draw | — |
| **S1 per-turn reseed** | `crnturn,<hex>` | at each turn BOUNDARY the battle's stream is replaced by a fresh one seeded `H(base, t)`; within a turn it is one stream | every turn boundary: a misalignment in turn t cannot leak into turn t+1. Within a turn it still breaks at the first differing draw, so S1 pays only where the siblings' later turns make the same draws (same actions, same draw profile) | ≈ 0.5–1 agent-day: one hook, the prefix, the gates below |
| **S2 split, counter-keyed** | `crnsplit,<hex>` | every draw is `u = PRF(base, key)`, a 32-bit integer, with the key unique within the battle (below); each primitive maps u exactly as R1 maps `next()` | every draw of a given key, whatever the other draws did | ≈ 2–3 agent-days: a key at every call site (47 + 7), the counter table in `BattleState`, the PRF, the gates |

**Where S1's hook goes (corrected).** `bs.turn` increments at the end of turn t right after the Quick Claw roll
(turn 1 is the exception: it increments at commit). Every draw between turns (residuals, a forced replacement after
a move- or residual-faint, the DisableMove / trap shuffles, the Quick Claw roll) runs with `bs.turn == t` and
belongs to turn t, including a mid-turn forced switch. A hook at commit (`Driver::feed_await_move`, before
`sort_actions`) would leave the Quick Claw roll that governs turn t+1 in turn t's stream, the one place two
misaligned siblings could still differ. So: **reseed BEFORE the end-of-turn Quick Claw roll** (and handle turn 0's roll
at the start), or give the Quick Claw roll its own key. Replies and one-sided feeds draw nothing.

**S2's keys (refined; the brief's "is (turn, purpose, side) enough?").** In gen-3 SINGLES the side's active IS the
actor, a single-target move's target is the other side, and a per-key counter k orders multi-hit hits, so (turn,
purpose, side, k) is LAW-safe (keys never repeat). For COUPLING quality, three refinements:
1. **Purposes split by SOURCE**, not by mechanic alone: the move's own ACCURACY / CRIT / DAMAGE_ROLL / SECONDARY /
   MULTIHIT vs the confusion self-hit's roll vs each ability / item proc (Focus Band, King's Rock, Shed Skin, Effect
   Spore, Cute Charm, contact procs, Trace) vs the stall chance vs each pick. Otherwise a confused self-hit in one
   sibling shares its u with a move's damage roll in the other (harmless to the law, poor coupling).
2. **Durations keyed by (purpose, the mon that receives it, occurrence index)**, not by turn: "the sleep this mon
   gets lasts 3 turns" is then shared even when the siblings inflict it on different turns.
3. **Shuffles keyed by (turn, the event kind, k)**: the `eachEvent` Update shuffles, the residual sort, the end-of-turn
   shuffles, the always-tied handler pairs and the action-queue tie each get their own counter, so an extra Update in
   one sibling does not shift the residual-sort tie. The PARITY draws keep their own tags so they shift nothing.

"Actor" adds nothing beyond side in gen-3 singles, and "target" adds nothing except for a self-targeting effect
(covered by the source split). Mon-keying ACTION luck (accuracy, crit, roll) instead of side-keying is the open
empirical question (§10 Q5); it waits until S1 shows that aligned luck is shared at all.

Design rules for both modes:
- **Comonotone coupling.** With a shared u and the same inverse-CDF map, "both branches got a high roll" is the
  coupling that maximises the positive correlation of luck (the textbook CRN with inverse transforms). It cannot
  exceed the Fréchet bound for two Bernoullis with different p, so even perfect alignment cannot give ρ = 1 on a pair
  with a real gap.
- **Stream backends IGNORE the tag**: the default path calls `next()` in the same order as today, so S0 is
  byte-identical BY CONSTRUCTION, not by test alone. The single choke point is `Prng::next` (`prng/mod.rs`); S2
  replaces the typed entry points `random_below`, `random_range`, `random_chance`, `sample`, `shuffle_range`.
- **The PRF output is a 32-bit integer** mapped as R1 maps `next()` (⌊u·n / 2³²⌋), never the keyed policy draw's
  53-bit float; `shuffle_range` takes k−1 keyed draws.
- **The policy-sampling draws in a sampled continuation** move to the same keying: (turn, side, k) instead of the
  per-side `dec_n` (R6), so a forced switch in one branch does not shift the other's draws.
- **Never the training path.** `Prng::try_new` (the bridge's START and the env core's seed path) REFUSES the `crn*`
  prefixes; only a new `Prng::counterfactual(seed)` constructor, reached from `reseed` in the playout / search APIs,
  accepts them. The env core's `ep_seed` is four integer words, so it cannot spell one anyway. Showdown's `setSeed`
  throws on the prefix, so no log made under it can be mistaken for a Showdown battle.

### 5.4 Statistical equivalence, and the gates

**The argument.** In S0, a battle's dice are a sequence of 32-bit outputs treated as i.i.d. uniform. In S1 and S2,
every draw is a PRF output on a key no other draw of that battle uses (distinct t per stream in S1; a unique key in
S2), and which key comes next may depend on earlier outputs, which does not matter for a random function: outputs on
distinct, adaptively chosen keys are still i.i.d. uniform. Under the PRF assumption the draws a single battle
consumes are i.i.d. uniform, and the mechanics map them identically. **The law of one battle is therefore the same in
all three modes**, up to the backend's own quality (training's LCG is a weaker generator than ChaCha20; the truth tool
already uses ChaCha20, so the yardstick and training already differ in backend at that level). What changes is only
the JOINT law of SIBLINGS, which is the point. Two caveats: a key collision inside one battle would correlate two of
its draws (prevented by construction, and a gate asserts no repeat); and a batch of siblings is a correlated sample,
so sibling playouts are never used as if independent. The continuation POLICY is a separate choice from the dice
(greedy here); "identical to normal play" is a claim about the dice only.

**The gates** (each must FAIL on revert):
1. **S0 byte-identity**: the existing differential ladder, the obs golden (`golden_obs_core --check`), the K9 golden
   and the A/B fuzzers, unchanged, all on S0 seeds.
2. **Uniformity of the raw draws (added; tests the actual assumption)**: log every u a fixed set of N battles draws
   under S1 / S2 and test it directly (a χ² on 256 bins, lag-1 serial correlation, a no-repeated-key assertion), with
   bars set before the first run and wide enough (≥ 4 SE, Bonferroni over every statistic) that an equal law fails by
   chance with negligible probability. Fixed seeds make the verdict deterministic; a statistic within a rounding error
   of its bar counts as a FAIL (rule 8).
3. **Law equivalence downstream**: N greedy self-play battles per mode from the same starting set, with registered
   bars on the win rate and on per-purpose event rates (crit, miss, damage-roll histogram, sleep and confusion
   durations, speed-tie splits), under the same bar rules as gate 2. Gate 2 is the sharp test; this one checks that the
   mechanics consume the new draws as they consumed the old.
4. **Tag coverage** (S2): the untagged draw API is REMOVED, so an untagged site does not compile.
5. **Alignment**: two branches with different root actions; for every key both consume after the branch, the
   uniforms are equal (S2), and every draw of turn ≥ t+1 is equal when both reach it with the same draw sequence (S1).
6. **Determinism**: a `crn*` seed reproduces its battle byte for byte.
7. **Refusal**: the bridge START and the env core refuse a `crn*` seed with a typed error.

**Risk.** S2 touches ~54 sites in the parity-critical core (an `opus-high` / `opus-xhigh` unit per the agent rules).
The risk to production is contained by gate 1 and the tag-ignoring backends. The risk to the measurement is a law
break in the new mode, which gates 2–3 catch only at their N; that is the declared limit.

---

## 6. The MOVING TARGET: do we need a plateau?

**For MEASUREMENT: no.** Freeze a policy snapshot and do POLICY EVALUATION: the pilot's truth is "this action, then
the frozen policy's greedy play on both sides", a stationary target by construction. That is also what a search
consumes at play time: the leaf is the CURRENT policy's value, not an average over training.

**For TRAINING a better value function from playouts: measure how much target we chase before deciding.** Three
meters, all CPU, all offline on banked snapshots of one lineage:

| meter | what it reads | status |
|---|---|---|
| **MT1 policy drift** | per-snapshot KL, margin-bucketed flips and action mix vs the previous, the 10M-back and an anchor snapshot (`main.policy_drift`) | BUILT |
| **MT2 critic STALENESS** | the critic of checkpoint t scored on games played by π_{t+k} (k = 1, 2, 5, 10M steps): global AUC, Brier, sibling accuracy and DECISION IMPROVEMENT, against the critic of t+k on the same games. The staleness curve and its half-life k½. It sets how fresh a label must be to be worth anything in the loop | to build (≈ 0.5 agent-day, B6) |
| **MT3 frozen-policy readout vs the live critic** | a readout refit (trunk frozen) on π_t's own games vs π_t's live head | **measured at the READOUT level on v13-W only** (`offline_leaf_fit_2026-09-18/`: seven fits on 17,904 branched positions of arm W's frozen self-play, 0.567–0.576, matching the live head). The readout-level null REPLICATES on rb-blob in another form (the label refit). Pre-Rustboro for the frozen-policy form; **UNVERIFIED for the end-state critic and for a trunk** |

**Reading.** At the readout level the moving target is not what binds sibling ranking. The untested variant is a full
fresh VALUE NETWORK (its own trunk) trained to convergence on frozen-policy data (stationary, abundant): a GPU job, not
in this pilot (Q6 prices it).

---

## 7. THE PILOT (DRAFT pre-registration, house style; REVISED by the review)

Registered when this section's commit lands before the first playout, with a ledger REGISTRATION entry. Amendments go
in §7.10, dated, each saying whether any outcome had been seen. **Disclosure, required by the house style:** the
reviewer saw the §2.3 reads of BANKED rb-blob rows before revising this section; no row of the pilot's checkpoint,
states or seeds had been played or read.

### 7.1 The question

On the adopted end-state checkpoint's own states: (1) how much does each scorer's argmax improve on the policy's own
pick (the decision currency), and how does that grow with rollouts per action? (2) Does a TRUNCATED leaf (a few turns,
then the critic) keep most of a full leaf's improvement at a fraction of its cost? (3) How much luck does pairing
remove in today's dice mode as a function of how far past the branch it is read, and is there an alignment-loss
signature that S1 could recover? (4) Where is the improvement (by the policy's gap, by outcome stratum, by hidden
information)? (5) What does a decision cost?

### 7.2 What is fixed

| item | value |
|---|---|
| checkpoint **CP** | the closing test's ADOPTED arm, seed 2001's final (`design_endstate_closing_test.md` §3.3's verdict, §6): on PASS `rb_es_end2_s2001`, on FAIL `rb_es_prod_s2001`. READ-ONLY, loaded on CPU through the strict loader (`main.policy_spectrum.reader.load_checkpoint`; `qhat.check_winprob` passes), with `CUDA_VISIBLE_DEVICES=` empty (the CUDA-context lesson of `crn_label_refit` Amendment 2) |
| states | a bank built from CP's own Rust eval traces (each carries `<prefix>_reconstruction.json`, the input log) through `main.policy_spectrum.bank`, re-encode gate ① checked. **Fallback**, chosen and recorded BEFORE any outcome: the committed Lane S bank `m5_laneS/bank_v1/`, stamped OFF-DISTRIBUTION for CP. The eval quota is loss-enriched: the per-outcome stamp and the cycle's `eval_manifest.json` selection are carried; D1 is reported raw AND re-weighted to the natural win/loss rate (both registered; the raw one decides) |
| eligible | a free move round (not a forced switch), turn ∈ [2, 40], ≥ 3 legal actions, gate ① passed |
| **STRATA** | CP's top-2 masked-logit gap over the eligible pool, in QUINTILES (edges computed once over the whole eligible pool, recorded before any playout). A state within 1e-6 logits of an edge is EXCLUDED (rule 8). **TORN** = quintiles 1–2 (gap strictly below the 40th percentile), kept as the legacy stratum |
| sample | **600 states: 120 per quintile**, at most 2 per battle, in `sha256("value_disc_pilot_2026:" + decision_id)` order within each quintile |
| options | **ALL legal actions** (the truth tool's construction; ≈ 7.1 per eligible turn on Lane S). `top1` / `top2` by CP's masked logits at the root |
| continuation | CP GREEDY on both sides to the end (`utils.rust_env.successors.play_out`, `stall="production"`, `max_turns` 999), rooted as `truth.branch_turn` roots it (the decision's command index; the other side's root decision, where still open, answered by CP's greedy policy, identically across siblings; `root.other_open` recorded). Value: +1 win / −1 loss (a stall forfeit included) / 0 tie or truncated, from the searched side. Greedy makes the dice the only luck. **World: ORACLE**, stamped |
| **dice** | seeds j = 0..31, `truth.turn_seeds(id, 32)` (nested), every option on every seed. **No independent-seed arm** (the derangement estimator replaces it; §2.3) |
| **value trace** | for every (option, seed): CP's win-prob V at the searched side's FIRST decision of each turn after the branch (turn offset d = 1, 2, …), plus every forced-switch decision with its turn, and the terminal; after the end, X_d is the terminal value (absorbing). One forward gives logits and V (`qhat.logits_and_values`) |
| critic successors | `qhat.one_ply` on 8 SEPARATE seeds (indices 32–39 of `turn_seeds(id, 40)`): Q̂(a) = the mean over successors of 2·σ(head) − 1, a branch that ends scoring its terminal |
| truth | T(a) = the mean of `o_a` over seeds 8–31 (24 seeds). Every leaf scorer uses seeds 0..K−1 only (K ≤ 8) and never sees 8–31; the critic uses 32–39 |
| scorer ties | an argmax tie (\|Δscore\| < 1e-6) breaks toward the policy's own order (top1 first), deterministically |
| CIs | battle-clustered bootstrap, 2,000 draws, `numpy.random.default_rng(20261011)`, percentile 95 %; every contrast PAIRED on the same draws |

### 7.3 Why these choices (the revisions)

- **All legal actions, not three.** The decision a search makes is among all of them, and the banked read shows the
  difference matters: restricted to {top1, top2, rand} the leaf's improvement is +0.013, over all legal actions
  +0.062. It also makes the starved near-best moves (the X4 blind spot) part of the read.
- **Stratified by the gap, not restricted to torn states.** The banked read finds the leaf's improvement LARGER on the
  policy's most decided states (+0.082) than on its torn ones (+0.049). A torn-only sample would mis-price lever (c).
- **No independent-seed arm.** Its 20 % buys states instead; the derangement estimator is validated (§2.3).
- **Truncated leaves read from the value trace**: free, and the cheapest lever if it works.

### 7.4 The metrics

| meter | definition |
|---|---|
| **D1, DECISION IMPROVEMENT (PRIMARY)** | IMP(s) = mean over states of [T(â_s) − T(top1)] / 2 (win scale), â_s = the argmax of scorer s over all legal actions. Scorers: **CRITIC** (Q̂); **LEAF-K** = the mean outcome over seeds 0..K−1, K = 1, 2, 4, 8; **TRUNC-d-K** = the mean over seeds 0..K−1 of X_d (d = 1, 2, 4 turns), K = 1, 4, 8; **MIX-K** = ½·Q̂ + ½·LEAF-K (AlphaGo's λ = 0.5), K = 1, 4, 8; **PRIOR-k-K** = LEAF-K's argmax restricted to the policy's top-k, k = 2, 3, K = 4, 8; and the policy itself (IMP = 0 by definition). The ORACLE upper bound max_a T(a) − T(top1) is reported with its winner's-curse stamp |
| **D2, WHERE** (descriptive) | D1 for LEAF-K8, TRUNC-4-8 and CRITIC by gap quintile; by outcome stratum; by the number of opponent team slots never revealed at the root in the searched side's one-sided view (0–1 / 2–3 / 4–5: the free proxy for how much of the leaf's edge is hidden information); by game phase (turn 2–10 / 11–25 / 26–40) |
| **M1, PAIRING** (mechanism) | for each pair (a, b) of a state and turn offset d: s²_pair(d) = the sample variance over seeds of X_d(a,j) − X_d(b,j); s²_unp(d) = s²_a(d) + s²_b(d). **VRF(d) = Σ s²_unp / Σ s²_pair** (a ratio of sums); ρ(d) = Σ cov / Σ √(s²_a s²_b). Reported at d = 1, 2, 3, 5, 8 and the terminal, by pair class (move-move same draw profile at the branch turn where the trace can tell, move-move, move-switch, switch-switch). Note: X_d for d < terminal is the CRITIC's value, a smoother variable than the outcome, so ρ(d) is the comparable quantity across depths, not VRF(d). **Validity:** the DERANGEMENT VRF (b's seed j+1 mod 32 against a's seed j) must have a 95 % CI containing 1.0 on the terminal, or M1 is VOID. Also the **branch-turn control variate**: the variance of o(a,j) − β·(X_1(a,j) − X̄_1(a, −j)) (leave-one-out mean; β fitted on the other half of the states) over that of o, the free AIVAT-style read |
| **M2, the GAP DISTRIBUTION** (descriptive) | the method-of-moments true-gap SD (var(Δ̂_32) − mean s²_pair / 32), the separable share at M = 32 (paired), SPLIT-HALF agreement (seeds 0–15 vs 16–31, pairs non-tied in both halves) |
| **M3, PAIRWISE ACCURACY** (descriptive, continuity with UNDERSTANDING rule 25) | against the 24-seed truth on non-tied pairs (Δ is a multiple of 1/24; an exact zero is a TIE and is EXCLUDED, rule 8): CRITIC, LEAF-K1 / K4 / K8; all pairs and top1\|top2 |
| **M1b, the OLD ACTING RULE** (descriptive) | the share of top1-vs-alternative pairs resolved by `|mean d| ≥ 2·SE`, n ≥ 4, SE floored at 0.5/n on the win scale (the deleted `search_dividend/playoff.py` rule, re-implemented in `score.py`) at R = 4, 8, 16, 32, and the IMP of "act only when resolved" |
| **M4, COST** | CPU-s per playout and per simulated turn (the job's cgroup `cpu.stat`), playouts per state, and the derived CPU-s per DECISION for each scorer (LEAF-K: legal × K × the mean rollout length; TRUNC-d-K: legal × K × d) |

### 7.5 Decision rules (registered)

A bound within ±0.0005 of its boundary is a BOUNDARY result and counts as not clear (rule 8).

**R-LEAF (PRIMARY), on D = IMP(LEAF-K8) − IMP(CRITIC), paired:**

| outcome | condition | implies |
|---|---|---|
| **LEAF-AHEAD** | lower bound > +0.0005 | the playouts carry decision value the critic lacks on CP's own states (oracle world). Training side: the representation and a sibling-level trunk signal (lever (j)) are the route, not more labels of today's kind. Inference side: R-TRUNC picks the leaf's form; an offline battery needs the owner (Q1) and an honest-world read needs determinization (deferred) |
| **CRITIC-EQUIVALENT** | the CI lies inside ±0.01 | the end-state critic decides as well as an 8-rollout oracle leaf: rollout leaves are not worth building on this checkpoint; search can use the critic directly |
| **NOT DETECTED** | otherwise | nothing is concluded; report |

**R-TRUNC (secondary), on the cheapest leaf that keeps the value:** the smallest d ∈ {1, 2, 4} whose TRUNC-d-8
satisfies BOTH IMP(TRUNC-d-8) − IMP(LEAF-K8) lower bound > −0.01 (non-inferior within 1 point of win probability per
decision) AND IMP(TRUNC-d-8) − IMP(CRITIC) lower bound > +0.0005. If one exists, it is the recommended leaf (cost ≈
d / mean rollout length of a full leaf) and S1 / S2 are NOT built (pairing pays mainly on full-length rollouts). If none
does, the full leaf stays the reference and R-PAIR decides the RNG build.

**R-K (secondary, the owner's "10×" question), on IMP(LEAF-K8) − IMP(LEAF-K4), paired:**

| outcome | condition | implies |
|---|---|---|
| **SATURATING** | upper bound < +0.01 | past 4 rollouts per action, more buys < 1 point per decision: spend compute on breadth (more decisions searched), not depth |
| **STILL CLIMBING** | lower bound > +0.0005 | more rollouts still pay at 8; extrapolate on √K and price the next doubling against R-TRUNC's leaf |
| **UNRESOLVED** | otherwise | report the K-curve |

**R-PAIR (secondary, gates the RNG build only when R-TRUNC found no truncated leaf), in S0:**

| outcome | condition | implies |
|---|---|---|
| **ALIGNMENT-LOSS SIGNATURE** | ρ(1) over all pairs has lower bound ≥ 0.30 AND ρ(terminal) has upper bound < 0.20 | the luck IS shared while the dice align and lost after: **build S1**, re-run the leaf scorers on the SAME states and seeds (Phase 2). Build S2 only if S1's ρ(terminal) upper bound is still < 0.20 |
| **NO SIGNATURE** | otherwise | do not build split streams; pairing is not a lever on this engine at this depth |

### 7.6 Prediction (written before measurement; the banked rb-blob reads of §2.3 are its basis)

- IMP(LEAF-K8): **+0.02 to +0.06** (rb-blob +0.062 off-distribution; CP's own states and a stronger policy should
  leave less to find). IMP(CRITIC): **−0.01 to +0.02**. **R-LEAF: LEAF-AHEAD.**
- R-K: **UNRESOLVED or STILL CLIMBING** (rb-blob K8 − K1 +0.037 [+0.025, +0.050] across a factor 8).
- R-TRUNC: d = 4 non-inferior, d = 1 not (UNVERIFIED guess: one turn of dice is a small share of a 26-turn game's luck,
  but most of the decisive consequences of a move land within a few turns).
- D2: the improvement does NOT fall toward the decided quintiles (rb-blob: it rises), and it shrinks where more of
  the opponent is revealed (a guess about the information share).
- ρ(terminal): **0.05–0.12** (rb-blob contested 0.088); ρ(1): 0.2–0.5. **R-PAIR: NO SIGNATURE** (a guess).
- Cost: 0.10–0.40 CPU-s per playout (the end-state network is larger than the blob arm's).

### 7.7 Compute budget, and where it runs

- Playouts: 600 states × ≈ 7.1 options × 32 seeds ≈ **136,000**, plus ≈ 34,000 one-ply successors (cheap). At
  0.10–0.40 CPU-s ⇒ **≈ 4–15 CPU-hours**.
- **CPU only. No GPU, no lease.** CP's forward runs on CPU (the playout loop batches every pending decision of a root
  into one forward).
- Standing rule 5's heavy-job clause: under `scripts/ops/mem_cap.sh` (the heavy slots admit it by its cap), `nice -n 19`, detached
  (`setsid nohup`), durable rows (one fsync'd JSONL row per state), resumable by state id, kill-and-resume tested once
  on a pilot subset (the `crn_label_refit` pattern). The live run's trainer and Rust core keep priority.
- "Small GPU slices" belong to the LABEL FACTORY at scale (a T2-batched forward makes a playout's sim + encode the
  cost; an UNVERIFIED estimate is ~10 ms of CPU per playout vs ~100–250 ms with the CPU forward). Not needed here.

### 7.8 Size rule

A throughput pilot (≤ 20 states, throughput only, no outcome read) measures CPU-s per playout on CP. If the full job
exceeds **12 CPU-hours**, states are dropped in reverse hash order EQUALLY from every quintile until it fits (never
below 80 per quintile; below that the pilot runs at 400 states and says so), the count recorded as an amendment before
any outcome is read.

### 7.9 Files (to be created under `designs/research_state/measurements/value_disc_pilot_<date>/`)

`README.md` (this pre-registration, copied, plus amendments), `make_states.py`, `run_playouts.py` (the value-trace
driver), `score.py` (D1–D2, M1–M4, the re-implemented acting rule, the bootstrap, the verdicts), `run_all.sh`,
`rows/`, `result.md`, `result.json`.

### 7.10 Amendments

**Amendment 1 (2026-10-11, the REGISTRATION; written and committed before any playout outcome was played or read;
the only playouts run were a 4-state throughput pilot that printed cost alone).** The owner's brief (2026-10-11:
"you have my permission to make any decisions to gather data that would be useful for design or our roadmap")
widens the pilot. The full text, with every number of the state build, is
`research_state/measurements/value_disc_pilot_2026-10-11/README.md` §2–§5; the changes to §7.2–§7.8:

1. **Two checkpoints, not the adopted arm alone:** `rb_es_end2_s2001/final_model.zip` (pin `62085750`) and
   `rb_es_prod_s2001/final_model.zip` (pin `95d014fa`), each loaded, encoded and played at its OWN pin's code, each on
   its OWN states; every rule is evaluated per checkpoint, and an end2-vs-prod difference is descriptive (different
   state sets). The closing-test verdict is no longer needed to start.
2. **States:** the last three eval-trace cycles of each run (its 10M / 12M / 14M snapshots), EVERY trace (not the
   bank's 2/2/1 quota; the loss-enriched selection is stamped and re-weighted). Gate ① passed on every recorded
   decision (end2 24,036, prod 23,392); the obs clock decodes to the protocol turn on all of them. top1 / top2 /
   the gap come from the FINAL checkpoint's root forward. 600 states per checkpoint, 120 per quintile, ≤ 2 per
   battle (end2 417 battles, prod 416).
3. **Seeds:** `turn_seeds(id, 48)`: **0–15 leaf, 16–39 truth (24), 40–47 the critic's one-ply successors** (was
   0–7 / 8–31 / 32–39), so sequential halving at matched budgets up to n·4 and a K = 16 point fit; the truth stays
   24 seeds that no scorer reads.
4. **Scorers added:** LEAF-K16; TRUNC-d-K at K = 1, 4, 8, 16 (X_d = V at the searched side's first decision with
   turn ≥ T + d, the terminal if ended); **CV-K, the AIVAT-style branch-turn control variate**: LEAF-K(a) −
   (mean over the K leaf seeds of X₁′(a, j) − Q̂(a)), with X₁′ = V at the searched side's first decision after the
   root (exactly what `qhat.one_ply` captures) and Q̂ the critic's independent one-ply estimate on seeds 40–47
   (unbiased for LEAF-K's mean; the per-turn AIVAT form is DEFERRED: it needs extra dice samples at every turn).
5. **Acting rules, defined before any outcome:** ARGMAX; PRIOR-k (k = 2, 3); **GUMBEL** (the prior-aware rule:
   Gumbel MuZero's final selection without noise, `mctx` defaults: argmax of logit(a) + (50 + N_max)·0.1·q̃(a), q̃
   the scorer min-max rescaled over the legal actions, N_max the per-action sample count); PUCT (descriptive:
   s(a) + 1.25·π(a)·√(n·K)/(1 + K)); **SH-m, sequential halving** (Gumbel AlphaZero's allocation, no noise) over the
   policy's top-m (m = 4 and m = all) at budgets B = n·K, K = 1, 2, 4, 8, matched to LEAF-K's spend: ⌈log₂ m⌉
   rounds, max(1, ⌊B / (R·|S|)⌋) new playouts per survivor per round (its leaf seeds in order, ≤ 16), halving by the
   GUMBEL score, the spent budget reported; **GATE-2SE** (the deleted rule: switch from top1 to LEAF-K's argmax only if
   K ≥ 4 and the paired mean d ≥ 2·SE, SE = max(sd/√K, 0.5/K), win scale).
6. **Decision rules added (secondary):** R-PRIOR on IMP(GUMBEL∘LEAF-K4) − IMP(ARGMAX∘LEAF-K4) and R-SH on IMP(SH-4 at
   B = n·2) − IMP(ARGMAX∘LEAF-K2): HELPS (lower > +0.0005) / HURTS (upper < −0.0005) / NOT DETECTED. R-LEAF (primary),
   R-TRUNC, R-K and R-PAIR stand as written. D1 adds strata by phase and by the trace's outcome.
7. **Cost:** CPU-s per decision from the forward rows (both sides) each scorer's playouts need at the state's
   measured CPU-s per row, and the critic's measured one-ply CPU.
8. **Size rule:** the throughput pilot measured 0.060 CPU-s per playout (end2, CPU forward, identical pending rows
   deduplicated), ≈ 15 CPU-s per state, ≈ 2.5 CPU-hours per checkpoint: no state is dropped.
9. **Phase 2 (determinized worlds)** is NOT part of this registration; if built it is registered by its own
   amendment before its first playout.

**Amendment 2 (2026-10-11, PHASE 2 REGISTERED: determinized worlds; committed before any determinized playout
outcome was read: a 2-state smoke run of the driver printed cost and was deleted unread; the world builder was
run on 16 + 24 states, which reads no outcome).** An offline measurement only; the owner's deferral of
determinization on the training side and the ladder stands. Full text: the measurement README §8.

1. **Worlds:** for every state, 16 opponent teams drawn from the SMOGON prior (`data/pokemon` at the pin: species
   by teammate co-occurrence with the revealed species, sets by move / item / ability / spread usage; only moves
   and items the pin's engine runs), each REJECTED unless the world's input log, replayed at the pin up to the
   root, gives the searched side BYTE-EQUAL observation rows at every one of its decisions (≤ 30 tries per world;
   a state enters only with all 16). What is sampled: every never-seen opponent slot whole, and every never-seen
   move slot of a seen mon. What stays TRUE (named leaks): a seen mon's species, item, ability, nature, EVs, IVs;
   a past opponent move choice the searched side never saw executed is rewritten to its SLOT (`move k`), a past
   switch to a never-seen mon to the world's mon in that slot, except an ambiguous move (in several seen mons'
   sets), kept by name and counted; the opponent's ROOT-turn choice when the log already holds it (~1 % of roots,
   as in Phase 1); and, because the gate replays under the TRUE pre-root dice, a world must match the true team's
   construction draws (the gender-draw class of each never-seen slot): a conditioning slightly stronger than the
   observations alone.
2. **Playouts:** world j with Phase 1's dice seed j (j = 0..15), every legal action to the end, CP greedy on both
   sides; the opponent's open root decision is answered by CP greedy IN THE WORLD. The HONEST critic: one-ply
   successors in worlds 0–7 on seeds 40–47. The referee is Phase 1's TRUE-world truth (seeds 16–39); the scorers,
   rules and costs are Phase 1's, computed on the world rows.
3. **Rules:** **R-HONEST (Phase 2's primary)** on IMP(det LEAF-K8) − IMP(det CRITIC): LEAF-AHEAD (lower > +0.0005)
   / CRITIC-EQUIVALENT (inside ±0.01) / NOT DETECTED. **R-INFO** on IMP(oracle LEAF-K8) − IMP(det LEAF-K8), same
   states: INFO-COSTS (lower > +0.0005) / INFO-FREE (inside ±0.01) / NOT DETECTED. Descriptive: the share of the
   oracle improvement the honest leaf keeps (det / oracle, ratio of means on the same bootstrap draws), by the
   count of unrevealed opponent slots.
4. **Predictions:** R-HONEST LEAF-AHEAD with about half the oracle's improvement; R-INFO INFO-COSTS; the gap largest
   where ≥ 2 opponent slots are unrevealed.
5. **Build:** ≈ 0.5 agent-day (within the brief's ≤ 1 agent-day bound): `determinize.py`, `det_worlds.py`,
   `run_det_playouts.py`, `score_det.py`. World building before registration: 16 prod states all reached 16 worlds
   (mean 3.2 tries per world).

**Amendment 3 (2026-10-11, before any Phase 2 playout and before any Phase 1 outcome was read).** The orchestrator
capped this pilot's CPU at 6 logical CPUs (physical cores 5–7 and their SMT siblings) until the closing test ends
(~Mon 09:00; rule 5b, `94c324ab`: logical-CPU pins still slowed the live seed ~30 %). To keep Phase 2 inside the
day: **Phase 2 plays the FIRST 8 of the 16 built worlds per state** (det LEAF-K up to 8, the det honest critic on
worlds 0–7 unchanged; sequential halving capped at 8 samples per action, so its B = n·4 point is cap-bound and
B = n·8 is not computed). R-HONEST and R-INFO are unchanged (both at K = 8); the retained share is read at K = 1, 4,
8. Phase 1 is unchanged (its shard count changed on the restart; resume reads every shard file).

**Amendment 4 (2026-10-11, a DRIVER BUG fixed before any Phase 2 outcome was read).** The first Phase 2 pass refused
153 of 554 prod states: the world builder rewrote a past opponent move it never saw executed to a numeric slot token
(`move k`), which `core_events` (the gate) accepts but the playout core's replay REFUSES (it resolves a replayed
choice against the offered tokens by NAME). Such states are exactly those with a chosen-but-unseen opponent move, so
excluding them would bias the sample. Fix: the slot-tagged choice is rendered as the WORLD's move id at that slot of
that mon (same semantics, accepted by both). Also a state needs only its first 8 worlds (Amendment 3), not all 16.
Every world was rebuilt (deterministic: unaffected states get the same teams); the 406 states that had played were
kept, the refused ones re-run. The same fix is in `src/main/value_search/worlds.py`.

**Amendment 5 (2026-10-11, PHASE 2b REGISTERED: worlds from the network's OWN belief; written AFTER Phase 2's prod
read (the Smogon-prior sampler: honest IMP ≈ 0, §7.12) and before any Phase 2b playout).** Disclosure: the prod
Phase 2 result motivated this arm, as did two descriptive reads that use no outcome: the Smogon worlds put a true
hidden species in a never-seen slot 22 % of the time (`world_accuracy_read.json`), while the network's X5 species
presence puts 47 % of its mass on the true hidden species (top-k recall 60 %; `belief_accuracy_prod.json`).
1. **Sampler B:** a never-seen slot draws its species ∝ the network's own X5 species presence π at the root
   (`last_hypothesis.species.pi`, one CPU forward per root at the pin) instead of the teammate prior; sets, the gate,
   the slot rewrites, the 16 built / 8 played worlds, the seeds and the referee are Phase 2's exactly. Archive
   `<cp>/det_b/`.
2. **Rules:** **R-HONEST-B** on IMP(det-B LEAF-K8) − IMP(det-B CRITIC), as R-HONEST; **R-BELIEF** on IMP(det-B LEAF-K8) −
   IMP(det-A LEAF-K8) (belief vs Smogon worlds), on the states both arms played: HELPS (lower > +0.0005) / HURTS
   (upper < −0.0005) / NOT DETECTED. Descriptive: the same table as Phase 2.
3. **Prediction:** R-BELIEF HELPS; R-HONEST-B NOT DETECTED or a small LEAF-AHEAD (the sets still come from the
   Smogon prior, and §7.12 found the move slots matter).

**Amendment 6 (2026-10-11, PHASE 2c REGISTERED: worlds whose hidden MOVES come from the network's OWN move belief;
written AFTER the Phase 2 / 2b reads (§7.12) and BEFORE any Phase 2c playout was played; the 2c worlds were built
and a descriptive move-hit read that uses no outcome was run first, disclosed in 4).** Motivation: §7.12 found the
oracle's edge is the opponent's hidden moves. Full text: the measurement README §10.

1. **Sampler C** (archive `<cp>/det_c/`): a never-seen slot draws its species ∝ the network's X5 species presence
   (Phase 2b's); a SEEN mon's unseen move slots, and a never-seen slot whose drawn species is one of the root's
   HYPOTHESIS species, draw their moves from the network's own per-mon move presence: the X5 op roster's `move_w`
   (`hypothesis_tokens.OpRoster`; π_m = σ(a + τ) over the species' legal moves minus its revealed ones, Σ π_m = 4 − r,
   a = the composed move posterior: the Smogon prior fused with the network's learned correction), read from one CPU
   forward per root at the pin (`move_belief.py`). The draw is a conditional-Poisson fixed-size sample (independent
   presences conditioned on the count: the natural sampler for fixed-mass marginals); only moves the pin's engine
   runs; at most one Hidden Power, and on a seen mon only of its kept IV type. A never-seen slot's item, ability and
   spread stay Smogon; every Phase 2 leak stays. **8 worlds built per state (the 8 played), ≤ 60 tries each** (was 30:
   more tries change only the attrition, not the conditional distribution). Gate, slot rewrites, dice seeds, the
   honest critic's seeds, the referee and every scorer: Phase 2's.
2. **Ceiling arm 2c-T** (archive `<cp>/det_ct/`): sampler C, but every SEEN mon keeps its TRUE set: a perfect move
   belief for the revealed mons. It prices those moves (an upper bound on what any better belief about the revealed
   mons' moves can buy here).
3. **Rules** (states every compared arm played; Phase 1's rule-8 band):
   - **R-MOVES (primary of 2c):** IMP(det-C LEAF-K8) − IMP(det-B LEAF-K8): HELPS (lower > +0.0005) / HURTS (upper <
     −0.0005) / NOT DETECTED.
   - **R-HONEST-C:** IMP(det-C LEAF-K8) − IMP(det-C CRITIC): LEAF-AHEAD / CRITIC-EQUIVALENT (inside ±0.01) / NOT
     DETECTED.
   - **R-MOVES-CEILING:** IMP(det-CT LEAF-K8) − IMP(det-C LEAF-K8): HELPS / HURTS / NOT DETECTED.
   - Descriptive: CRITIC, TRUNC-4-K4, TRUNC-4-K8 and LEAF-K8 in the A / B / C / CT / oracle worlds on common states; the
     CLOSED SHARE of the oracle − honest gap, (C − B) / (oracle − B) and (CT − B) / (oracle − B) at LEAF-K8 (ratio of
     means on the same bootstrap draws); the move-hit read.
4. **Disclosure (descriptive, no outcome; `move_accuracy_read.json`, the 558 end2 / 568 prod states where samplers A,
   B and C all built 8 worlds):** the network's move belief is only slightly sharper than the Smogon prior. A re-drawn
   move slot holds the true move **18.7 % / 17.2 %** of the time (Smogon 16.6 % / 16.0 %: Phase 2's "16 %", a
   slot-POSITION metric); a world's set contains **51 % / 48 %** of the true unseen moves (Smogon 45 % / 45 %: the
   game-relevant SET recall); the network's own expected share before the gate is 47 % / 43 %.
5. **Predictions:** R-MOVES NOT DETECTED (+3–6 points of move recall is too little); R-HONEST-C NOT DETECTED;
   R-MOVES-CEILING HELPS, +0.01 to +0.03 at LEAF-K8, with det-CT still clearly below the oracle (the never-seen slots'
   sets, items and the critic's own errors remain).

**Amendment 7 (2026-10-11, PHASE 3 REGISTERED: the OFFLINE per-action value head on ORACLE labels, the §13 brief's
option 4; written BEFORE any Q head was fit or scored on an evaluation state; the training states were built and
their oracle labels played first, which reads no evaluation outcome).** Offline only: no training integration (the
in-loop use needs the owner's ruling, §13.8). Full text: the measurement README §11.

1. **Theory.** An oracle playout of action a from the TRUE state s, with continuation policies that act on their
   OWN observations, has expectation Q^π(s, a). Least-squares regression of such labels on (observation o, a), over
   states drawn from a data distribution, converges to **E[Q^π(s, a) | o] = Σ_s P(s | o) Q^π(s, a)**: the
   information-set value of a under the DATA's posterior over the hidden state. It never acts on hidden information:
   the head sees only o. Using the same playouts to CHOOSE at decision time instead takes argmax_a Q^π(s, a) with s
   known (the R-INFO gap, §7.12), and an oracle-world POLICY target averages per-world best responses (strategy
   fusion). **Verified at the pins:** the playout core folds each side's OWN protocol stream with its OWN team
   (`rust_env/src/search/game.rs`: one `SideStream` per side built from `log.teams[side]`, fed only the chunks
   addressed to that side) and never sets the encoder's oracle-reveal input (`SideStream.oracle` stays `None` on the
   playout path), and the continuation is CP greedy on each side's own row and mask; Phase 2's gate (byte-equal rows
   across worlds with different hidden sets) is the same fact, measured. **Caveats:** the posterior is the TRAINING
   data's (the eval roster's teams and play), so the head learns an honest value FOR THAT DISTRIBUTION; and the value
   is under the CP-greedy-vs-CP-greedy continuation (the referee's own).
2. **Data.** TRAINING (`make_qstates.py`): every eval-trace cycle of `rb_es_end2_s2001` (7, all recorded at the pin)
   MINUS the 417 evaluation battles: 964 battles, gate ① on 30,139 decisions (0 failures), 20,719 eligible (Phase 1's
   filter), ≤ 10 per battle in `sha256("vdp_qstates_v1:" + id)` order = **9,629 states**. Labels (`run_qlabels.py`):
   **K_Q = 2 oracle playouts per legal action** to the end, seeds `turn_seeds("q:" + id, 2)` (disjoint from every
   evaluation seed), Phase 1's continuation. EVALUATION: the 600 registered Phase-1 states, never in training (checked
   by battle), scored on their truth seeds 16–39.
3. **Features** (`qfeatures.py`): the FROZEN end2 checkpoint at its pin, one CPU forward per state: `value_pooled`,
   the pointer head's per-action inputs (move token ⊕ op cells; team token ⊕ switch cells), its per-action hidden
   layer (checked to reproduce the logits within 1e-4), the logit, log π and V. The body is not trained.
4. **The head and the fit** (`fit_qhead.py`, fixed here): per action, family projection of its entity + projections
   of `value_pooled`, the pointer hidden and (logit, log π, V) → ReLU → Linear(256, 256) → ReLU → Linear(256, 1);
   inputs standardized on the fit split; loss = the per-state CENTRED squared error over the legal actions (the head
   learns the action's advantage); AdamW 1e-3, weight decay 1e-4, 256 states per batch, ≤ 60 epochs, early stopping
   (patience 8) on a 15 % battle-split validation part of the TRAINING states (`sha256("vdp_qsplit_v1:" + battle)`);
   an ensemble of 5 seeds; â = the argmax of the members' mean centred q over the legal actions (ties within 1e-6
   toward the policy's order). **No rollout and no world at decision time.**
5. **Rules:**
   - **R-QHEAD (primary of Phase 3):** IMP(QHEAD) over the policy's pick, all evaluation states: HELPS (lower >
     +0.0005) / HURTS (upper < −0.0005) / NOT DETECTED.
   - **R-QHEAD-CRITIC:** IMP(QHEAD) − IMP(the honest one-ply CRITIC, Phase 2's Smogon worlds), common states: AHEAD
     (lower > +0.0005) / BEHIND (upper < −0.0005) / EQUIVALENT (inside ±0.01) / NOT DETECTED.
   - Descriptive: vs honest TRUNC-4-K4, vs the oracle CRITIC, vs the ride-along A head (the network's own on-policy
     per-action readout, `adv_mean`: a free no-rollout comparator); the label-size curve (25 / 50 / 100 % of the fit
     battles); the validation R² of the centred labels; the mean within-state Spearman ρ against the truth; the share
     of states moved off the policy's pick.
6. **Predictions:** R-QHEAD NOT DETECTED or HELPS by ≤ +0.015; R-QHEAD-CRITIC NOT DETECTED; validation R² < 0.05 (two
   playouts per label); the A head ≈ 0.
7. **Against the old null** (`crn_label_refit_2026-10-06/`, NOT DETECTED): that refit a STATE-value readout on the
   one-ply SUCCESSORS' features (a search at decision time) of an older architecture (the X5 blob), on ~800 training
   turns, and read sibling accuracy. This fits a per-ACTION head at the ROOT (one forward, no successor), on the
   end-state checkpoint, on ~9,600 states × 7.4 actions, read in decision currency. What it shares: a frozen body
   (if the body does not encode what separates siblings, no head can find it; fine-tuning is a GPU step, later).

**Amendment 8 (2026-10-11, THE FIXED WORLD BUILDER (v2) and the RE-RUN of every honest arm; written after the
hidden-info study's R-GIGO FAIL (`design_hidden_info_binding.md` §16.4) and BEFORE any v2 playout was played or read;
Phase 2c's v1 playout rows (end2 complete, prod partial) were never read and are reported afterwards only beside the
v2 read, descriptively; Phase 3's R-QHEAD-CRITIC stands PROVISIONAL until its comparator is re-read).** Full text: the
measurement README §13.

1. **Builder v2** (`determinize.build_worlds(builder="v2")`, now the default; the same rules in
   `src/main/value_search/worlds.py`):
   - (a) the gate ALSO requires every protocol line the searched side was sent up to the root to be byte-equal to the
     truth's (the rows missed gender tokens, a Focus Punch tightening line, a Beat Up hit);
   - (b) `reveals` also parses `|-singleturn|<mon>|move: M` and `|cant|<mon>|<reason>|M` (the mon's own move);
   - (c) a past opponent move choice is attributed to the mon that MADE it (the opponent's active mon at that
     command, from its own request) — a defect found while fixing: v1 kept a choice by name when ANOTHER mon had the
     same move seen, so worlds whose actual chooser lacked it were refused (a rejection on an unseen fact; v1's
     "ambiguous move" leak class disappears with it);
   - (d) GENDERS: the world's never-seen mons (an exchangeable draw) are placed so the turn-0 gender draws fall on
     exactly the true team's draw slots (`place_genders`), every other never-seen mon names a gender from the
     engine's prior; the pre-root dice and every seen mon's gender are then the truth's whatever species were drawn.
     **Residual (named):** a world needs at least as many gender-ratio never-seen mons as the truth drew (m ≥ r); a
     world with fewer is rejected (`gender_count`). Removing it needs an engine-side draw pad (a construction draw for
     a mon whose gender is named), a Rust change not made here. Measured by `gender_leak_read.py`. **UPDATE 2026-10-12: the ENGINE half of the pad is BUILT** (packed gender `M*` / `F*` / `N*`, `utils.team_packing.GENDER_DRAW_PAD`: the named gender is kept and the turn-0 window spends one gender draw on the mon; `designs/rust_sim/module_map.md`, the `team.rs` row); its wiring into HEAD's builder is DONE the same day (`place_genders`: any never-seen mon may sit on a true draw slot; no world is rejected on its gender count; `design_information_levers.md` §9) — the archived v2 worlds and every read above were built without it;
   - (e) a world whose team breaks a gen3ou rule (`agents.gen3_data.team_legality`) the true team does not break is
     rejected; (f) a never-seen slot that cannot be sampled fails the try instead of keeping its TRUE set.
2. **The acceptance gate (before any v2 outcome is read):** the hidden-info study's audits re-run on the v2 worlds
   (`HIB_AUDIT_DIRS=det2,det2_b,det2_c,det2_ct`, `HIB_AUDIT_TAG=_v2`): A1 (the true team through the builder, text
   invariant on every state, Phase 1 outcomes on a subset), A2 (0 unexpected cells; 0 worlds whose searched-side
   protocol differs), A3 100 %, A4 (0 sampled-part violations), A6 + `gender_leak_read.py` (descriptive), the
   planted-defect teeth. R-GIGO(v2) must PASS; a FAIL stops the re-run and is reported.
3. **The re-run:** every honest arm with v2 on both checkpoints, 8 worlds per state (all played), ≤ 60 tries, Phase
   1's dice seeds and referee: **A′** Smogon prior (`det2`), **B′** belief species (`det2_b`), **C′** the network's move
   belief (`det2_c`), **CT′** the seen mons' true sets (`det2_ct`). Every registered rule re-read on them, with its own
   thresholds: Phase 2's R-HONEST and R-INFO on A′; 2b's R-HONEST-B and R-BELIEF (B′ − A′); Amendment 6's R-MOVES
   (C′ − B′), R-HONEST-C and R-MOVES-CEILING (CT′ − C′); Phase 3's R-QHEAD-CRITIC against A′'s CRITIC. The v1 numbers
   are reported beside, descriptive.
4. **Prediction:** every re-read contrast within ±0.01 of its v1 value (the audit's sensitivity read: the defects are
   small and mixed in sign); Amendment 6's predictions stand.

### 7.11 Phase 1 RESULTS (oracle world, 2026-10-11; `research_state/measurements/value_disc_pilot_2026-10-11/README.md` §6)

600 own-trace states per checkpoint, every legal action, 40 shared seeds (16 leaf, 24 truth), all played. IMP on the
win scale [95 %, battle-clustered], end2 / prod:

| read | end2 | prod |
|---|---|---|
| IMP CRITIC (one-ply) | +0.026 [+0.014, +0.039] | +0.012 [+0.000, +0.023] |
| IMP LEAF-K1 / K4 / **K8** / K16 | +0.035 / +0.069 / **+0.081** / +0.098 | +0.026 / +0.058 / **+0.071** / +0.082 |
| IMP TRUNC-4-K1 / K4 / K8 | +0.027 / +0.052 / +0.051 | +0.028 / +0.037 / +0.037 |
| IMP MIX-K8 (best scorer) | +0.087 | +0.076 |
| **R-LEAF** (LEAF-K8 − CRITIC) | +0.055 [+0.040, +0.068] **LEAF-AHEAD** | +0.059 [+0.045, +0.075] **LEAF-AHEAD** |
| R-TRUNC | **NONE** (TRUNC-4-K8 is −0.029 below the full leaf, +0.025 above the critic) | **NONE** (−0.035 / +0.025) |
| R-K (K8 − K4) | +0.012 [+0.004, +0.020] **STILL CLIMBING** | +0.014 [+0.006, +0.021] **STILL CLIMBING** |
| R-PRIOR (GUMBEL − ARGMAX at K4) | −0.013 [−0.021, −0.005] **PRIOR HURTS** | −0.022 [−0.031, −0.013] **PRIOR HURTS** |
| R-SH (SH-4 at B = n·2 − ARGMAX K2) | −0.005 [−0.015, +0.006] NOT DETECTED | −0.002 [−0.012, +0.008] NOT DETECTED |
| R-PAIR: ρ(1) / ρ(terminal) | 0.44 [0.37, 0.52] / 0.062 | 0.53 [0.45, 0.62] / 0.065 → **ALIGNMENT-LOSS SIGNATURE** |

**What it says.**
- The oracle rollout leaf improves decisions by 7–8 points per decision at 8 rollouts and is still climbing at 16
  (above the predicted +0.02–0.06); the owner's "10×" question has a decision-currency answer: doubling 8 → 16 buys
  +1–2 points more.
- The end-state critic's one-ply decisions are better than production's (+0.026 vs +0.012; descriptive, different
  state sets), but both are far below the leaf.
- A 4-turn leaf keeps HALF the full leaf's value at a seventh of the cost (end2 TRUNC-4-K4 +0.052 at 1.3 CPU-s vs
  LEAF-K8 +0.081 at 19.6), so it is the cost-efficient leaf; it does NOT clear R-TRUNC's 1-point non-inferiority.
  1–2 turns buy nothing over the critic.
- **Trust the leaf, not the prior:** Gumbel's prior-aware selection at the `mctx` defaults and the top-k
  restrictions (PRIOR-2 / 3, SH-4) LOSE value; uniform allocation with an argmax (or SH over ALL legal actions at the
  smallest budget) is the best acting rule measured. The value is spread across the policy's confident and torn
  states alike, and it lives in the moves the policy ranks low. Consequence for §13's target: the completed-Q policy
  target needs a larger σ scale (c_scale) than 0.1, or a sharper target, to carry the leaf's information.
- The AIVAT-style branch-turn control variate buys nothing (CV-K8 − LEAF-K8 ≈ 0); averaging the critic into the leaf
  (MIX) buys a little (+0.005–0.007 at K8, CI clear of 0).
- **R-PAIR:** shared dice keep half their correlation for one turn (ρ(1) 0.44–0.53) and lose it by the end (0.06):
  the registered rule says build S1 (per-turn reseed). Its payoff is in pairwise comparisons (sequential halving,
  ranking two actions), less in an argmax over independent means.

### 7.12 Phase 2 and 2b RESULTS (HONEST worlds, 2026-10-11; README §7, `result_det.md`, `result_belief.md`)

> **v1 builder; SUPERSEDED by §7.14** (the fixed v2 builder, after the hidden-info study's R-GIGO FAIL): every verdict
> below holds on v2 (R-HONEST NOT DETECTED, R-INFO INFO-COSTS, R-HONEST-B and R-BELIEF NOT DETECTED, both seeds); the
> numbers move by ≤ 0.011.

8 gate-passed worlds per state (Smogon-prior species and sets; Phase 2b: species from the network's own X5 belief),
Phase 1's dice seeds, against Phase 1's TRUE-world truth. 578 / 579 states (22 / 21 lacked 8 worlds).

| read | end2 | prod |
|---|---|---|
| honest IMP CRITIC (one-ply in the worlds) | **+0.013 [+0.001, +0.026]** | +0.002 [−0.010, +0.014] |
| honest IMP LEAF-K1 / K4 / K8 | −0.001 / +0.004 / +0.007 | −0.002 / −0.005 / +0.004 |
| honest IMP TRUNC-4-K4 | **+0.017 [+0.002, +0.031]** | +0.008 [−0.008, +0.023] |
| **R-HONEST** (det LEAF-K8 − det CRITIC) | −0.006 [−0.022, +0.010] **NOT DETECTED** | +0.002 [−0.012, +0.016] **NOT DETECTED** |
| **R-INFO** (oracle − det LEAF-K8) | +0.072 [+0.057, +0.087] **INFO-COSTS** | +0.067 [+0.053, +0.080] **INFO-COSTS** |
| retained share (det / oracle, K8) | 0.09 [−0.10, +0.26] | 0.05 [−0.17, +0.23] |
| **R-HONEST-B** (belief worlds) | −0.006 [−0.020, +0.009] **NOT DETECTED** | −0.003 [−0.018, +0.012] **NOT DETECTED** |
| **R-BELIEF** (belief − Smogon worlds, K8) | +0.001 [−0.014, +0.015] **NOT DETECTED** | −0.003 [−0.016, +0.009] **NOT DETECTED** |

**What it says.**
- **The oracle leaf's value is hidden information.** Honest rollouts keep ~5–9 % of it; R-INFO is clear on both
  seeds. The prediction (R-HONEST LEAF-AHEAD at half the oracle) was wrong.
- **It is the MOVES, not the species.** With 0–1 opponent slots unrevealed, the honest leaf is +0.019 / +0.014
  against the oracle's +0.072 / +0.062; a Smogon world guesses a re-drawn move slot right 16 % of the time and a
  hidden species 22 %; worlds whose species come from the network's own belief (47 % of its mass on true hidden
  species) are no better (R-BELIEF NOT DETECTED on both seeds). **QUALIFIED 2026-10-11** by the adversarial follow-up
  [`design_hidden_info_binding.md`](design_hidden_info_binding.md) §16.1 (registered descriptive reads): the 0–1
  stratum pools two different groups. With all six opponent mons seen the honest leaf keeps about half the oracle's
  edge (+0.035 vs +0.066, pooled); with exactly ONE unseen it keeps nothing (−0.002 vs +0.068). The never-seen mons
  and the seen mons' hidden moves both carry the gap, and this pilot's fair worlds never hid a seen mon's item,
  ability or spread; that study apportions them.
- **In wrong worlds, shorter is better:** end2's 4-turn leaf beats its full leaf (+0.016 [+0.001, +0.031]; TRUNC-4-K8
  honest +0.020 [+0.007, +0.035] under either sampler, the best honest read); the
  critic, which reads only the TRUE observation, carries what is honestly knowable.
- **The one honest signal:** on the END-STATE seed, the one-ply critic search (+0.013) and the 4-turn K4 leaf (+0.017)
  improve the policy's pick with CIs just clear of 0; neither is clear of the other, and nothing is clear on
  production. That is the "value + search beats the policy" signal the bootstrap needs, small and unproven in games
  (§13.6, S0b).
- **The oracle critic was also partly oracle:** its one-ply successor shows one turn of TRUE reveals; in honest worlds
  the critic search loses −0.014 / −0.011 of its oracle value.
- **Validity:** the Phase 2 driver reproduces Phase 1 exactly when handed the true team (12 states, 93 actions, 0
  mismatches); a driver bug that refused states with a rewritten opponent move was fixed before any read
  (Amendment 4).

### 7.13 Phase 3 RESULTS (the offline per-action value head, end2, 2026-10-11; README §12, `result_qhead.md`)

A per-action head on the FROZEN end2 checkpoint, fit on K = 2 oracle playout labels of 9,629 states from 964
battles disjoint from the evaluation's, acting with no rollout and no world at decision time; the 600 registered
states, truth seeds 16–39.

| read | value [95 %] |
|---|---|
| **R-QHEAD** (QHEAD − policy) | −0.004 [−0.016, +0.009] **NOT DETECTED** |
| **R-QHEAD-CRITIC** (QHEAD − honest one-ply critic, 578 common) | −0.018 [−0.032, −0.004] **BEHIND** (confirmed on the fixed v2 builder: −0.018 [−0.032, −0.004], §7.14) |
| validation R² of the centred labels (25 / 50 / 100 % of the fit battles) | −0.004 / −0.001 / +0.002 (best epoch 1–2) |
| the labels' dice-noise share (K = 2; POST-HOC, training states) | 83 % of the centred variance (R² ceiling 0.17 on these labels) |
| one slope on the policy logit / the A head (validation R²) | +0.005 / +0.005 |
| ride-along A head's argmax (descriptive, no rollout) | **+0.010 [+0.001, +0.020]** (moves off the policy's pick on 20 % of states) |

**What it says.**
- **Oracle labels are an unbiased honest target, but at K = 2 on ~10k states they are almost all noise for a
  sibling-ranking head:** 83 % of the label spread between sibling actions is dice, and most of the rest is what the
  hidden team decides (R-INFO), so the observation-predictable advantage is a few percent of the label variance; the
  head over-fits within two epochs and ranks siblings worse than the policy's own logits (Spearman 0.10 vs 0.14). The
  §13.8 route is not refuted, but it needs far more label signal per action (many more playouts or states) or a
  TRAINED body, both outside this offline test.
- **It agrees with the old CRN null** (a state-value readout refit on one-ply successors, older architecture): a
  frozen body with a refit readout does not learn to separate siblings from oracle labels at these budgets.
- **The network's own ride-along A head** (trained on-policy on the taken action's advantage, built for meters, never
  for acting) improves the policy's pick by +0.010 at zero extra cost, as much as the honest one-ply critic search
  (+0.013) that needs 8 worlds × one ply (descriptive; worth a registered replication on another checkpoint).

### 7.14 Phase 2c and the v2 re-read RESULTS (the FIXED builder, 2026-10-12; README §13–§14, `result_moves.md`, `result_det_v2.md`, `result_qhead_v2.md`)

R-GIGO on the v2 worlds PASSED before any v2 playout (README §13: 0 protocol-inconsistent worlds, was 469 / 312; 0
clause-illegal teams; teeth 6 / 6 + gender plants 20 / 20; the gender leak reduced, accepted P(m = r) 0.67 / 0.64 vs
the proposal's 0.57, v1 0.98 / 0.97). LEAF-K8 IMP on the states every world kind played (end2 591 / prod 595):

| worlds | end2 | prod |
|---|---|---|
| A′ Smogon prior | +0.011 | +0.007 |
| B′ network species belief | +0.001 | +0.005 |
| **C′ network species AND move belief** | **+0.018 [+0.002, +0.033]** | +0.009 [−0.004, +0.022] |
| **CT′ C′ + the seen mons' TRUE sets** | **+0.042 [+0.028, +0.058]** | **+0.018 [+0.004, +0.033]** |
| oracle | +0.081 | +0.071 |
| honest one-ply critic (A′ / C′) | +0.014 / +0.016 | +0.006 / +0.004 |

| rule | end2 | prod |
|---|---|---|
| **R-MOVES** (C′ − B′) | +0.017 [+0.001, +0.031] **HELPS** | +0.004 [−0.009, +0.016] NOT DETECTED |
| **R-HONEST-C** (C′ LEAF-K8 − C′ CRITIC) | +0.002 NOT DETECTED | +0.005 NOT DETECTED |
| **R-MOVES-CEILING** (CT′ − C′) | +0.024 [+0.011, +0.039] **HELPS** | +0.010 [−0.003, +0.023] NOT DETECTED |
| R-HONEST / R-INFO (A′) | −0.003 NOT DETECTED / +0.070 INFO-COSTS | +0.001 NOT DETECTED / +0.065 INFO-COSTS |
| R-HONEST-B / R-BELIEF (B′) | −0.015 / −0.010, both NOT DETECTED | +0.001 / −0.002, both NOT DETECTED |
| R-QHEAD-CRITIC (Phase 3 vs A′'s critic) | −0.018 [−0.032, −0.004] **BEHIND** (confirmed) | — |
| closed share of the oracle − B′ gap: C′ / CT′ | 0.21 [0.02, 0.37] / 0.51 [0.38, 0.64] | 0.06 [−0.15, 0.22] / 0.20 [−0.02, 0.37] |

**What it says.**
- **The network's own move belief is a slightly better world sampler than Smogon usage, not a different one.** It
  gets a world's set of hidden moves 51 % / 48 % right vs Smogon's 45 % (README §10), and buys honest rollouts at
  most 1–2 points per decision: R-MOVES is a barely-clear HELPS on end2 that the v1 builder's own 2c rows do not
  reproduce (+0.004 [−0.010, +0.020], descriptive) and that prod does not show. It closes ~⅕ / ~1⁄20 of the oracle gap.
- **Perfect knowledge of the SEEN mons' moves is worth more** (CT′: +0.042 end2, +0.018 prod; half / a fifth of the
  gap), and on end2 it is the first world kind short of the full oracle in which rollouts beat their critic (+0.025
  [+0.009, +0.040], descriptive; CT′ is NOT honest: it knows the seen mons' sets). So the moves of the revealed mons are a real lever for search, but the network does not know
  them much better than Smogon does, and the never-seen mons (with what v2 still keeps true) carry the remaining
  +0.04–0.05.
- **Every v1 honest verdict survives the fixed builder** (the numbers move ≤ 0.011): the R-GIGO defects did not
  create or erase anything this doc concluded.
- **For §13:** no honest scorer clears its critic on either seed, so the bootstrap's S0 go / no-go still FAILS; the
  cheapest scorers with an honest gain remain the one-ply critic search (≈ 1.3–1.9 CPU-s per decision here) and, at
  zero cost, the ride-along A head (§7.13).

---

## 8. Build list

| # | item | exists? | cost |
|---|---|---|---|
| — | `play_out` (CRN branches × seeds, an `actions` subset, a host-driven policy; returns the END outcome per branch only) | ✅ `src/utils/rust_env/successors.py` | — |
| — | `turn_seeds`, `branch_turn`, the truth convention | ✅ `src/main/policy_spectrum/truth.py` | — |
| — | `one_ply`, `logits_and_values`, `check_winprob` | ✅ `src/main/policy_spectrum/qhat.py` | — |
| — | the turn bank from eval traces (re-encode gate ①) | ✅ `src/main/policy_spectrum/bank.py` | — |
| — | the torn threshold and the random-branch draw | ✅ `src/agents/training/fork_arm.py` (`contested_threshold`) | — |
| — | the pair / bootstrap / tie-exclusion scoring pattern; the decision-improvement and pairing reads | ✅ `crn_label_refit_2026-10-06/score.py`; `value_disc_review_2026-10-11/*.py` | — |
| — | ~~the playoff (acting) rule~~ | ❌ **DELETED** with `main.search_dividend` (P6 slice 6d-1, `8b5c7e4d`); `rollout_leaf_kcurve_2026-09-19/playoff_rule_offline.py` imports it and no longer runs. Its constants: `SE_MULTIPLE` 2.0, `MIN_PAIRS` 4, the SE floor 0.5/n (win scale). Re-implemented in B3 | in B3 |
| B1 | the pilot DRIVER: a policy wrapper that records V per (branch, seed, side, decision, turn) from the `who` array | ❌ | ≈ 0.5 agent-day |
| B2 | a bank SOURCE for CP's Rust eval traces (verify `bank.py` reads a core trace's reconstruction record); the unrevealed-slot count per root from the one-sided view | ❌ (verify) | ≈ 0.25 |
| B3 | `score.py`: D1–D2 (incl. the truncated / mixed / prior scorers from the trace), M1 (ρ(d), derangement, the branch-turn CV), M2–M4, the acting rule | ❌ | ≈ 0.75 |
| B4 | **S1** per-turn reseed (`crnturn,`; the hook before the end-of-turn Quick Claw roll) + gates 1–3, 5–7 | ❌, CONDITIONAL on R-TRUNC (none) AND R-PAIR (signature) | ≈ 0.5–1 |
| B5 | **S2** counter-keyed draws (`crnsplit,`; §5.3's keys) + gates 1–7 + a per-battle key-tagged draw log | ❌, CONDITIONAL on S1 | ≈ 2–3 |
| B6 | MT2 critic staleness meter | ❌ | ≈ 0.5 |

Pilot (B1–B3): ≈ 1.5 agent-days of build plus ≈ 1 wall-day of CPU at low priority.

---

## 9. Roadmap fit

- **After the closing-test verdict** (`design_endstate_closing_test.md`): CP is the adopted arm's seed 2001 final, so
  D1 is also the first DECISION-level read of the end state's critic (lever (e)).
- **Alongside the bf16 A/B**: that is GPU work; the pilot is CPU at `nice -n 19`. They do not compete for the lease.
- **The plateau-first funnel** (memory `project_plateau_first_funnel`): the pilot is a measurement, not a screen or a
  run; it blocks nothing and informs the search half of the north stars (memory `project_north_stars_2026-09-27`).
- **Order after the pilot**: R-LEAF decides whether rollout leaves are worth anything on this checkpoint; R-TRUNC
  picks the leaf's form and gates the RNG build with R-PAIR; R-K answers the owner's "10×" question on the decision
  currency. An offline battery with a playout leaf, and any IN-LOOP use, wait for the owner (Q1). Determinization (an
  honest leaf) stays deferred (owner, 2026-09-23) and is the named prerequisite for any of this on the ladder.

---

## 10. Open questions, with the reviewer's recommendation on each

1. **The one-ply scope rule (OWNER DECISION).** The owner deferred playouts to the end IN THE TRAINING LOOP
   (2026-09-30: in-loop additions ≤ one ply). This pilot is offline. **Recommendation:** the pilot needs no lift. On
   LEAF-AHEAD, ask the owner one narrow question: may an OFFLINE evaluation battery play a K-rollout (or R-TRUNC's
   truncated) leaf acting on its argmax, oracle world, stamped `world=oracle`? That is evaluation, not training, and it
   is the test of whether +k points per decision becomes win rate. Keep the TRAINING-side deferral (the label factory)
   until a registered, priced experiment exists; and say plainly that nothing transfers to the ladder before
   determinization, which the owner also deferred.
2. **Greedy vs sampled continuation.** **Greedy for the pilot.** It is the eval regime (greedy vs greedy), what a
   greedy search leaf evaluates, and it keeps the dice the only luck; a sampled continuation adds policy-draw luck
   whose keyed draws slip on `dec_n` (R6). A sampled arm belongs to the LABEL FACTORY if its target is the training
   ecology (T = 1 self-play), after S1 / S2 if those are built.
3. **Is VRF the right currency?** **No: DECISION IMPROVEMENT is the decision currency, and the pilot's primary.** VRF
   is a mechanism diagnostic, and pairwise accuracy weights a near-tie like a decisive pair (on the banked 3-option
   set the critic and the leaf have equal accuracy, 0.609 vs 0.604, while only the leaf improves the decision). M1b's
   resolved share stays as the reason the old arm did nothing.
4. **The independent-seed control.** **Drop it.** The derangement estimator reads 1.000 [0.996, 1.005] on 10,667
   banked shared-seed pairs, and per-option means are unbiased under shared seeds by construction; the 20 % buys
   states.
5. **S2's keying by SIDE vs by MON.** **Hybrid, no factorial yet:** side for per-action luck (accuracy, crit, roll,
   secondary), the receiving mon plus an occurrence index for DURATIONS, the event kind for SHUFFLES (§5.3). A
   side-vs-mon factorial for action luck waits until S1 shows aligned luck is shared at all (R-PAIR).
6. **A full fresh value NETWORK on frozen-policy data** (MT3's untested variant). **Not now; price ≈ 10–20 GPU-hours,
   UNVERIFIED:** frozen-policy greedy self-play to ~50M frames on the Rust core (training runs at ~1,700–1,900 fps
   with learning; inference-only collection should be faster), a value-only end-state trunk trained to convergence, and
   the pilot's bank as its read. Gate it on R-LEAF = LEAF-AHEAD. The cheaper first step is lever (j): a per-action
   advantage head or a trunk fine-tune on CRN-paired sibling differences, which attacks the untested half of "the
   representation is the bound" directly.
7. **The ceiling's estimator.** **Drop the ceiling as a decision input.** The decision currency needs none (it is
   unbiased against held-out truth). Register the method-of-moments gap SD as the descriptive "how much is there to
   find", report split-half agreement beside it, and stamp the oracle max − top1 as an UPPER bound (winner's curse). A
   deconvolved accuracy needs a model of Δ's shape, which the split-half deficit on top1|top2 says is not Normal.
8. **The torn definition.** **Keep the quantile, strict `<`, rule-8 exclusion at the edge; stop restricting to it.**
   A probability-ratio threshold is the same ordering (π₂/π₁ = exp(−gap)); the quantile is portable across checkpoints
   and fixes the stratum's share. The banked read says policy-torn is not where the leaf's value is, so torn becomes a
   STRATUM and the sample spans every quintile.
9. **State source.** **CP's own eval traces** (the regime where a search leaf would act: greedy vs pool and bots),
   with the selection weights recorded and D1 reported raw and re-weighted. Greedy SELF-PLAY states are the label
   factory's distribution, a second stratum when that experiment is registered. Lane S is the fallback only.

---

## 11. Related work (added by the review)

| work | what it offers here |
|---|---|
| **Common random numbers and synchronization**: Glasserman & Yao 1992 ("Some guidelines and guarantees for common random numbers", Management Science); L'Ecuyer et al. 2002 (RngStreams: many streams and substreams) | CRN's guarantee needs monotone responses AND synchronized draws; the textbook fix for synchronization is a dedicated stream per source of randomness. S1 is a substream per turn; S2 is a stream per source. Our measured ρ ≈ 0.06 is what un-synchronized CRN gives |
| **PEGASUS** (Ng & Jordan 2000) | fixing the random scenarios turns a stochastic policy comparison into a deterministic one; the same idea as shared seeds, with the same synchronization requirement |
| **Variance reduction in MCTS** (Veness, Lanctot & Bowling, NIPS 2011) | CRN, antithetic variates and control variates applied inside MCTS on stochastic games (Pig, Can't Stop, Dominion); the direct precedent for choosing among (a), (h) and antithetic draws (a free S2 add-on: u ↔ 1 − u) |
| **AIVAT** (Burch, Schmid, Moravčík & Bowling, AAAI 2018); DIVAT / MIVAT before it | a provably unbiased evaluator that subtracts, at each chance node and each known-strategy decision, the value change a heuristic value function attributes to it: −85 % SD on a heads-up no-limit hold'em man-machine match (44× fewer games). The template for lever (h): our critic is the heuristic, each turn's dice the chance node |
| **GNU Backgammon rollouts** (the manual's Rollouts chapter) | the dice-game practice: "variance reduction" cancels each roll's luck as the evaluation difference before and after the roll, and the first 2 plies use quasi-random (stratified) dice. Backgammon is the closest analogue to a dice-driven game with a neural evaluator and rollouts |
| **On-line policy improvement with Monte-Carlo search** (Tesauro & Galperin, NIPS 1996); Bertsekas's rollout algorithms | rollouts of a base policy pick the action with the best measured return: one-step policy improvement, which is exactly D1's estimand; TRUNCATED rollouts that end on the evaluator were a favourable trade-off in backgammon (lever (g)) |
| **AlphaGo** (Silver et al. 2016) | the leaf as a mix (1 − λ)·v + λ·z of the value network and a fast rollout, λ = 0.5 best: D1's MIX scorer |
| **Sequential halving** (Karnin, Koren & Somekh, ICML 2013); **Gumbel AlphaZero / MuZero** (Danihelka, Guez, Schrittwieser & Silver, ICLR 2022) | fixed-budget best-arm identification; with the policy's Gumbel-top-k proposing candidates, a policy improvement guarantee at a handful of simulations. The principled replacement for the 2-SE resolve-or-defer rule (lever (i); D1's PRIOR scorers are its crude form) |
| **KataGo** (Wu 2019, "Accelerating Self-Play Learning in Go") | playout cap randomization (full searches on p = 0.25 of turns, only those recorded as training targets) resolves the policy-vs-value data tension; auxiliary ownership / score / opponent-move targets, "predicting subcomponents of desired targets", sped training. The analogue for lever (j): one-ply consequence targets (HP, faints, status) per action |
| **TD(λ), n-step returns, GAE** (Sutton 1988; Schulman et al. 2016); **MuZero** n-step targets and Reanalyse (Schrittwieser et al. 2020) | bootstrapped targets trade variance for the critic's own bias; our λ arms did not move resolution, and a bootstrapped target can import the critic's sibling blindness |
| **Distributional and ensemble critics** (C51, Bellemare et al. 2017; QR-DQN, Dabney et al. 2018; bootstrapped DQN, Osband et al. 2016) | for a binary outcome a distributional head adds nothing beyond p; an ensemble's value is as a GATE for where to spend rollouts (lever (d)), and it must predict the leaf's IMPROVEMENT, not just disagree |
| **Dueling / advantage heads** (Wang et al. 2016) | separating V(s) from A(s, a) is the architectural form of a per-action sibling signal; a CRN-paired DIFFERENCE target is A's natural label (`design_q_head.md`) |
| **Foul Play** (determinized MCTS for Showdown; read in `design_x5_belief_tokens.md`) | the honest-world baseline a deployed leaf must match: sampled opponent worlds, not the true one |

---

## 12. Reviewer notes (2026-10-11)

### 12.1 What changed, and why (most important first)

1. **Measured the pilot's headline before the pilot.** The refit's committed rows ARE shared-seed playouts of every
   legal action: VRF(terminal) in S0 = 1.057 [1.045, 1.072] (contested 1.086, move-move 1.276). The draft's prediction
   holds; the headline is no longer an unknown.
2. **Changed the currency to DECISION IMPROVEMENT.** The banked read shows the oracle 8-rollout leaf improves on the
   policy's pick by +0.062 per decision while the critic buys ≈ 0, and that equal pairwise accuracy can hide unequal
   decisions. The draft's R-GAP (on accuracy and a budget-dependent "separable share") is replaced by R-LEAF; the
   owner's "10×" question becomes R-K on the decision currency.
3. **Named the ORACLE-world asymmetry** (§2.1, §3 row 5, R8). Every rollout number here plays from the true teams;
   the critic sees one side. Part of every leaf-minus-critic gap is information no critic can have; an honest leaf
   needs determinization, deferred by the owner.
4. **Stopped restricting to torn states.** The leaf's value is not concentrated there on rb-blob (+0.049 torn vs
   +0.082 most decided); the sample is stratified by the gap and lever (c) re-priced.
5. **Added the cheaper levers the draft missed**: truncated / mixed leaves (free from the value trace), AIVAT-style
   control variates (the branch-turn form free), a regret-aware acting rule and candidate allocation, and a
   sibling-level TRUNK signal. S1 / S2 are demoted to conditional on R-TRUNC finding no truncated leaf.
6. **Corrected the RNG facts** (verified file by file): 47 + 7 sites, not ~49 + 6; Quick Claw is one battle-wide
   roll at the END of the previous turn (moves S1's hook, and the branch turn's roll is the recorded one); speed-tie
   shuffles at every `eachEvent` plus two always-tied handler pairs; the R3 list completed; secondaries drawn into a
   KO; ANY faint ends the turn's actions in gen-3 singles; the training fork arm does NOT reseed; `reroll` resolves one
   turn; `n` is the per-side `dec_n`; the eval core is LCG too; the golden vectors do not cover `sample`.
7. **Softened the training-side claims to their provenance.** "More rollouts of the same kind do not help critic
   training" is, as measured, "a frozen-trunk READOUT refit on 8-rollout labels does not help, on one rb-era X5-blob
   checkpoint, 3,247 training actions, off-distribution states". The twelve-head band and the frozen-policy readout
   fit are ai_v12 / v13-W (pre-Rustboro, pre-X5); none of it is measured on the end-state critic or on a trunk.
8. **Corrected the "E|gap| ≈ 0.177, biased up by noise" reading**: it is noise-CORRECTED, and the Normal assumption
   behind E|gap| = sd·√(2/π) fails on the top-2 column (split-half deficit).
9. **Fixed the build list**: the playoff acting rule was DELETED (`8b5c7e4d`); its constants are recorded and B3
   re-implements it. Dropped the independent-seed arm. [Orchestrator correction 2026-10-11: rule 5b DOES exist in root CLAUDE.md (added `0cecbda7` / `38136597`, CPU work at `nice -n 19` uncapped while a run is live); the reviewer's worktree predated it] Fixed "rule 5b" to standing rule 5's heavy-job
   clause. Defined torn with the strict `<` the refit applied.
10. **Tightened S1 / S2's design and gates**: S2's keys split by source, durations mon-keyed, shuffles event-keyed, a
    32-bit PRF output; a raw-draw uniformity gate added ahead of the downstream law gate, with bars wide enough that
    an equal law cannot fail by chance.

### 12.2 The review's reads (POST-HOC, banked, CPU, reproducible)

`designs/research_state/measurements/value_disc_review_2026-10-11/`: `pairing_read.py` (VRF, derangement, separable
share, acting rule, split-half, gap SD), `decision_read.py` (the 3-option decision currency and power projections at
500 states), `focus_read.py` (all-legal-action improvement by the policy's gap quintile); each `*.out.json*` is its
output. Inputs: the refit's committed `rows/truth_held_S32.compact.jsonl.gz` and `rows/scores.npz`, the committed Lane
S bank, and the blob root read `blob.probs.npz` (ARCHIVE only: `~/gen3ai_archive/crn_label_refit_2026-10-06/rows/reads/`;
not committed). No playout was run. **Power, projected from these rows:** at 500 states the 3-option LEAF-K8 − CRITIC
improvement contrast has a CI of about ±0.010; the all-legal-action contrast on 468 turns had ±0.016, so 600 stratified
states over ≥ 300 battles should give about ±0.012, enough to detect a 2-point difference.

### 12.3 What remains disputed or unverified

- **How much of the leaf's edge is hidden information.** UNMEASURED; D2's unrevealed-slot strata are a proxy, not an
  answer. Only an honest (determinized) leaf against the oracle one answers it, and that is deferred.
- **Whether "the representation is the bound" holds for a trained TRUNK** (only frozen-trunk readouts were refit), and
  for the end-state critic at all.
- **Whether per-decision improvement becomes win rate.** One-step improvement in the greedy continuation's Q; the
  opponent does not search; compounding over ~26 decisions is not additive. Only a battery answers it (Q1).
- **Whether aligned dice share luck** (S1 / S2's premise): the move-move ρ of 0.23 says some; nothing says how much.
- **Whether the rb-blob reads transfer to CP**: off-distribution states may inflate the improvement and the "torn is
  the wrong selector" finding; the pilot re-measures both on CP's own states.
- **The draft's cost model for S1 / S2** (agent-days) is the author's estimate, unchanged and UNVERIFIED.

---

## 13. THE BOOTSTRAP: an in-loop SEARCH FACTORY (DESIGN; owner-funded 2026-10-11; nothing built on the training side)

### 13.0 Decision brief (one page; the owner's bar: "relative cost, performance and a convincing story")

**The shape (owner, 2026-10-11).** Search's enablers live INSIDE the training loop, like the self-play pool: a
SEARCH FACTORY built at startup, dormant until its gates open, with one smooth knob f (the fraction of training
decisions searched, KataGo's playout-cap randomisation). It is a CLIENT of the same inference service the
collectors use, its worlds are sampled in the Rust core, and its outputs are extra TARGET COLUMNS in the rollout
buffer read by a SEPARATE auxiliary loss. PPO's objective and its behaviour policy are untouched: search changes
LABELS, never the actions PPO learns from. The offline label factory is its stage-0 validation harness.

**THE HEADLINE (read this first).** In FAIR worlds, search over our network does NOT yet clearly beat the network's
own value. The large gains of rollout search (+7–8 points of win probability per decision) are HIDDEN INFORMATION:
they vanish when the rollouts may not see the opponent's real team (R-INFO, both checkpoints), and mostly because
they knew the opponent's MOVES. What survives honestly is small and sits at the critic's level: on the end-state seed
the one-ply critic search and a 4-turn leaf improve the policy's pick by +1.3 and +1.7 points per decision (CIs clear
of 0, barely), and no honest scorer is clearly better than the critic (R-HONEST NOT DETECTED); on production nothing
is clear of 0. So the bootstrap's first stage FAILS its go / no-go for rollout search today, and the design below is
kept as the vehicle for when a better opponent-set belief makes honest search pay, plus one cheap, in-scope signal
worth a battery read now. **Re-measured on the FIXED world builder (2026-10-12, §7.14): unchanged.** Worlds drawn from
the network's OWN move belief help honest rollouts by at most 1–2 points (end2 +0.018, prod +0.009; still not clear of
the critic), because that belief is barely sharper than Smogon usage (51 % / 48 % of a world's hidden moves right vs
45 %). Worlds that know the seen mons' TRUE moves would get +0.042 / +0.018 and beat the critic on end2: the lever is
real, the network does not hold it. An offline per-action value head trained on oracle labels is null (−0.004).

**PERFORMANCE (measured, this pilot).** Per decision, over the raw policy's own pick, against held-out truth
[95 %]:

| search (per decision) | ORACLE world end2 / prod | HONEST, 8 Smogon-prior worlds, FIXED builder (v2) end2 / prod | HONEST, network species + MOVE belief (v2) end2 / prod |
|---|---|---|---|
| critic one-ply (8 successors, ≈ 110 rows; 1.3–1.9 CPU-s here) | +0.026 / +0.012 | **+0.014 [+0.002, +0.026]** / +0.005 [−0.006, +0.017] | +0.016 / +0.004 |
| 4-turn leaf, 4 per action (≈ 260 rows; 1.1–1.6 CPU-s) | +0.052 / +0.037 | **+0.016 [+0.002, +0.029]** / +0.009 [−0.005, +0.024] | +0.014 / +0.007 |
| 4-turn leaf, 8 per action (≈ 520 rows; 2.1–3.2 CPU-s) | +0.051 / +0.037 | **+0.021 [+0.008, +0.035]** / +0.007 [−0.007, +0.021] | +0.023 / +0.012 |
| full leaf, 8 per action (≈ 3,550 rows; 13–22 CPU-s) | +0.081 / +0.071 | +0.011 [−0.002, +0.024] / +0.007 [−0.007, +0.021] | +0.018 [+0.002, +0.033] / +0.009 |
| per-action value head on oracle labels (no search, ≈ 0 extra) | — | −0.004 [−0.016, +0.009] / — | — |
| the network's ride-along A head (no search, 0 extra) | — | +0.010 [+0.001, +0.020] / — (descriptive) | — |

(v1 builder, superseded: the same verdicts within 0.011, §7.12.)

Worlds drawn from the network's own species belief instead (Phase 2b): no better (R-BELIEF NOT DETECTED on both
seeds, v1 and v2). The network's own MOVE belief (Phase 2c): R-MOVES HELPS on end2 by +0.017 [+0.001, +0.031] (not
reproduced by the v1 builder's rows, not on prod), closing ~⅕ / ~1⁄20 of the oracle gap. The seen mons' TRUE moves
(the ceiling): ~½ / ~⅕ of the gap. The never-seen mons and what the builder keeps true carry the rest
(`design_hidden_info_binding.md` apportions it).

**RELATIVE COST (§13.5; measured where marked, else ESTIMATE).** The one-ply critic search is ≈ 110 forward rows per
decision (≈ 7–12 GPU-ms on the inference service: 0.063 ms per row MEASURED for production's slot layout, ×1.75 for
the end state, ESTIMATE) plus 8 determinized worlds (≈ 0.08 CPU-s each with today's subprocess gate, MEASURED). The
4-turn K4 leaf is ≈ 260 rows. Against ~1,700 training decisions per second, f = 0.25 % of decisions searched adds
≈ 470 (critic) to 1,100 (4-turn K4) rows/s, +14 % to +32 % of the inference service's rows, ≈ +3 % to +12 % of GPU
time (ESTIMATE), and labels ≈ 37,000 decisions per 15M-step run. Today's subprocess world builder fits the 3 spare
physical cores beside the trainer only at f ≤ 0.25 %; an in-Rust builder (gap G5) is the precondition for more.

**THE STORY (§13.2–13.4).** Search turns the network's own value into a better decision than its policy makes; the
completed-Q policy target (and a search value) are distilled into the network by an auxiliary loss; the stronger
network is the next search's prior and critic. It improves rather than collapses because (i) with unbiased q the
target is a policy improvement (Gumbel MuZero's theorem), (ii) where search finds nothing the target EQUALS the
prior and the aux loss goes quiet (the loop stalls, it does not corrupt), and (iii) every stage has a meter (§13.3).
**The measured caveat:** step (i) needs search to beat the prior in FAIR worlds, and today it does so only at the
critic's level on the end-state seed. The two cheap routes were measured (2026-10-12) and neither changes that: the
network's own move belief buys at most 1–2 points (Phase 2c, §7.14), and a per-action value head on oracle labels over
a frozen body is null (Phase 3, §7.13). What remains is a SHARPER move belief than the network has (the ceiling says
it would pay: CT′ beats the critic on end2), a trained body, or a bigger label budget. The search here is a one-ply best response to a MODELLED opponent, not an
equilibrium method (§14 prices what that gives up).

**THE ASK.**
1. **Do not build the in-loop factory's policy-target path yet**: its first go / no-go (honest rollout search beats
   the critic) failed on both seeds.
2. **Approve the cheap read that decides whether the honest one-ply signal is real in games (S0b):** the end-state
   checkpoint with a one-ply honest critic search vs the same checkpoint raw, mirrored head-to-head, offline
   (≈ 1–2 CPU-days, or a short GPU window). The search is one ply, so it fits the owner's scope rule.
3. **Phase 2c is DONE (§7.14):** the network's own move belief does not make honest rollout search beat the critic
   (R-HONEST-C NOT DETECTED on both seeds); it closes ~⅕ (end2) / ~1⁄20 (prod) of the oracle gap. Rollout search
   becomes the bootstrap's engine only with a move belief much closer to the truth than the network's (the
   true-seen-moves ceiling beats the critic on end2 by +0.025). No ask.
4. **§13.8 (oracle playout labels as targets for a per-action value head) is MEASURED offline and NULL at the cheap
   budget (Phase 3, §7.13):** a per-action head on the frozen end-state body, fit on 2 oracle playouts per action of
   ~9,600 states, does not beat the policy's pick (−0.004, NOT DETECTED) and is worse than the honest critic search
   (−0.018, BEHIND); the labels are 83 % dice noise. The route stays open only with a TRAINED body or far more label
   signal (GPU / many CPU-days), so no ruling is needed now. A free by-product: the network's own ride-along A head
   (no rollout) improves the pick by +0.010 [+0.001, +0.020], about the honest critic search's +0.013: a zero-cost
   scorer worth one registered replication before anything is built on it.

### 13.1 The loop, concretely

1. **Select:** each collected decision of the trainee is searched with probability f (seeded, recorded), never in
   the first M updates (dormant) and never while a stage gate is closed.
2. **Worlds:** J honest worlds per searched decision from the BELIEF sampler (the network's own per-slot species
   belief + the Smogon set prior; the measured fallback is §7.10 Amendment 2's Smogon-prior sampler), gated by the
   byte-equal replay of the searched side's observations. **Never the trainer's true state:** an oracle label would
   teach the policy to act on information it cannot have.
3. **Leaves:** per legal action, the ONE-PLY critic over the J worlds (one successor per world; in the owner's
   one-ply scope, and the only honest scorer clear of 0 on the end-state seed), or K playouts scored at the critic
   after d = 4 turns (§7.11's cost-efficient leaf; honest +0.017 on end2, not clear of the critic; needs a ruling and
   Phase 2c); uniform allocation (sequential halving over the policy's top-4 measured no better at small budgets and
   worse at larger).
4. **Targets:** π′ = softmax(logit + (50 + K)·c·q̃(completed)), c = 1.0 (the `mctx` default 0.1 under-trusts the leaf
   and lost 1–3 points; at c ≥ 1 sampling π′ recovers the full argmax gain, `target_scale_read.json`, post-hoc);
   v′ = Σ π′·completed q. Columns: π′ [11], v′, the budget, J, the weights version, a `searched` flag.
5. **Loss:** PPO's clipped objective unchanged on every row; an AUXILIARY λ_π·KL(π′ ‖ π_θ) + λ_v·BCE(v′, V_θ) on the
   searched rows only, λ ramped by the stage gate. One lever per A/B.
6. **Behaviour policy:** the action PPO records and learns from is ALWAYS the policy's own sampled action. Search does
   not act in training. (Acting with search would make the PPO ratio π_θ/π_behaviour wrong: the search's choice is a
   deterministic function of noisy playouts with no recorded log-probability. If S3 is ever wanted, the clean form is
   to act by SAMPLING π′ and record log π′ as the behaviour log-probability, and to exclude those rows from the
   value-target GAE, or to restrict acting to evaluation and live play. Not proposed.)

### 13.2 Why it improves rather than collapses

- **Policy improvement:** with unbiased q, Gumbel's completed-Q target improves on the prior (Danihelka, Guez,
  Schrittwieser, Silver, ICLR 2022), and Gumbel MuZero "learns reliably even with 2 simulations" on 9×9 Go where
  MuZero fails at ≤ 16. Expert Iteration (Anthony, Tian, Barber, NeurIPS 2017) beat MoHex 1.0 at Hex from scratch with
  the distil-then-search loop. In a Pokémon format, Wang (2024) measured PPO + inference-time MCTS beating the network
  alone 80.9 % (gen-4 random battles; the author calls it inflated, its search knew the opponent model).
- **The per-decision gain compounds in a game.** By the performance-difference lemma, a policy that takes search's
  pick at every decision gains, against the raw policy, the SUM over its game's decisions of the per-decision
  improvement in Q^π (exactly what IMP measures, with the opponent playing the raw policy). Even +0.02 per decision
  over ~25 own decisions is a large head-to-head gain before saturation (§13.6). The distilled network captures some
  fraction of it; how much is S3's question.
- **The fixed point is safe:** if search finds nothing, π′ = π and the KL is zero.
- **The value target's bias falls with depth:** a 4-turn leaf replaces 4 turns of the critic's bias with real play.

### 13.3 How it stalls or degrades, and the meter for each (all on TensorBoard)

| failure | mechanism | meter (TensorBoard) and guard-rail |
|---|---|---|
| search no better than the prior | noisy q at budget B; the critic's sibling blindness | `search/imp` (IMP vs a held-out truth on a 1 % shadow subsample, CI); gate S1→S2 on its lower bound > 0; `search/agree` (π′'s argmax = the policy's) |
| overfitting to search noise | π′ chases B playouts' luck | `search/kl_target_policy` on held-out searched states; λ_π small; c fixed |
| oracle leakage | true-state worlds teach unexecutable play | honest worlds only, enforced in code (the factory has no path to the true opponent team); `search/belief_world_*` (acceptance rate, tries, leaks) |
| value-target bias | the 4-turn leaf imports the critic's bias | λ_v = 0 until a calibration read of v′ vs held-out playout truth passes |
| starvation reinforced | uniform allocation still visits every move; a top-k would not | uniform allocation by default; the X4 starvation meter on labelled states |
| stale or mixed weights | a search spans a weight swap | every request carries the weights VERSION; a search whose replies mix versions is discarded (`search/discarded_version`) |
| collection starved | search crowds the inference batcher | a declared budget share in the batcher; `search/cost_ms`, `search/fraction`, the trainer's fps |

### 13.4 Staged plan, each stage with its go / no-go and cost

| stage | what | go / no-go | cost (ESTIMATE unless marked) |
|---|---|---|---|
| **S0** (DONE) | this pilot: oracle + honest IMP; `main.value_search` | honest search beats the critic at a realistic budget: **FAILED** (R-HONEST NOT DETECTED on both seeds; only end2's one-ply critic +0.013 and 4-turn K4 +0.017 are clear of 0, neither clear of the other; re-confirmed on the FIXED builder and with the network's own move belief, R-HONEST-C NOT DETECTED, §7.14). **Per stage: §13.10** (the aggregate failure hides a gradient; the gate is re-defined per stage there) | ≈ 30 CPU-h + ≈ 45 worker-h for 2c, Phase 3 and the v2 re-run, no GPU (MEASURED) |
| **S0b** offline battery (OWNER approval) | the end-state checkpoint with the one-ply honest critic search (8 worlds) vs the same checkpoint raw, mirrored h2h | h2h gain lower bound > +4.57 pp (the replicate floor) | ≈ 1 CPU-day at f = 1 (every decision searched), or a GPU window |
| **S0c** offline label factory | label N = 50k states of the adopted arm's own self-play on idle CPU; no training | held-out IMP of argmax π′ ≥ S0's; label throughput ≥ S2's need | ≈ 1 agent-day build (reuses the module) + idle CPU |
| **S1 SHADOW** | the in-loop factory at f = 0.25 %, logs only (`search/*`) | `search/imp` lower bound > 0 over a 15M run; fps cost ≤ 5 % | build ≈ 3–5 agent-days (gaps G1–G6); one GPU run |
| **S2 LABELS** | the aux loss at f = 0.25–1 %, λ ramp gated on S1's meter | the pre-registered A/B (§13.7) | ≈ 1–2 agent-days more; the A/B's GPU |
| S3 acting | not proposed for training | — | — |

### 13.5 Cost model

| quantity | value | source |
|---|---|---|
| forward rows per full playout / per 4-turn playout | ≈ 60 / ≈ 8–9 (both sides) | MEASURED, Phase 1 (28 turns per playout) |
| rows per decision: critic / 4-turn K1 / 4-turn K4 / full K8 (n ≈ 7.4 legal) | ≈ 60–100 / 65 / 260 / 3,550 | MEASURED rows × n |
| CPU all-in per row, CPU forward (contended, this box) | 6.1 ms end2 / 3.5 ms prod | MEASURED |
| GPU per row on the inference service | 0.063 ms (production, 457-row steps, compiled) | MEASURED (`perf_phase_2026-10-10` T2_lead) |
| GPU per row, end state | ≈ 0.11 ms | ESTIMATE (×1.75, the CPU ratio) |
| sim + glue per row with a GPU forward | ≈ 0.25 ms CPU | ESTIMATE (sim was ~5 % of the CPU-forward cost) |
| determinized world (subprocess gate) | ≈ 0.08 CPU-s per world (2.5 tries) | MEASURED (1.2–1.3 CPU-s per 16 worlds) |
| training throughput | ~1,700 decisions / s; ~2 served rows per decision | MEASURED (closing test fps 1,685–1,868; T2_lead 245 trainee + 212 opponent rows per step) |

At a 4-turn K4 search (260 rows, J = 4 worlds):

| f | searched / s | extra served rows / s (vs ~3,400) | GPU time added | CPU added (subprocess worlds → in-Rust) | labels per 15M run |
|---|---|---|---|---|---|
| 0.1 % | 1.7 | 440 (+13 %) | ≈ +3–5 % | 0.7 → 0.2 cores | 15k |
| 0.25 % | 4.3 | 1,100 (+32 %) | ≈ +7–12 % | 1.7 → 0.4 cores | 37k |
| 1 % | 17 | 4,400 (+130 %) | ≈ +28–48 % | 6.5 → 1.6 cores | 150k |

(GPU time = extra rows × 0.063–0.11 ms; today's inference is ≈ 3,400 rows/s × 0.063 ms ≈ 21 % of GPU time, ESTIMATE. CPU = worlds (4 × 0.08 CPU-s per search, MEASURED subprocess; in-Rust assumed 10× cheaper, ESTIMATE) + 0.25 ms per row.) **Recommendation:** S1 SHADOW with the one-ply honest critic search (≈ 110 rows, 8 worlds) at f = 0.25 %, after
S0b reads a game-level gain; the 4-turn leaf only as a second shadow arm after the owner's ruling and Phase 2c; S2
at f = 0.5 % once the in-Rust world builder (G5) lands; never f > 1 % without a fresh fps read. The trainer's 5
physical cores are respected at every row of the table only with G5.

### 13.6 From per-decision improvement to win rate (UNVERIFIED projection; the battery measures it)

Performance-difference lemma: V^{π′}(s₀) − V^{π}(s₀) = Σ_t E_{s_t ∼ π′}[Q^π(s_t, π′(s_t)) − V^π(s_t)], with the
opponent fixed at π. The bracket is the per-decision IMP (relative to π's greedy pick), so a search-player gains, over
its game's ~25–30 own decisions, the SUM of its per-decision improvements, saturating at a won game. The oracle's
+0.07–0.08 per decision would saturate at once (a search that knows the opponent's team should crush the raw
policy; Wang's 80.9 % is the public calibration point, with the same caveat). The HONEST +0.013 (end2, one-ply critic)
summed over ~25 decisions projects to roughly +0.1–0.3 in head-to-head win probability before the shrinkage of IMP
on the search-player's own trajectories, and the CI's lower end (+0.001) projects to almost nothing. That spread is
why S0b measures it rather than this doc asserting it. **What IMP must be for distillation to pay:** S0b's mirrored
h2h gain must clear the 4.57 pp replicate floor (below it, no distilled fraction could be read in a strength A/B),
and the honest IMP must stay > 0 on fresh checkpoints (search must keep beating the prior it is distilled into).

### 13.7 The pre-registered first A/B (DRAFT; registered only when its commit lands before any seed)

Factory ON (S2: f = 0.5 %, the search arm S0b and S1 passed (today: the one-ply honest critic search, J = 8), λ_π ramped from 0 to 0.1 over 2M steps after the S1 gate, λ_v = 0)
vs OFF, ONE lever, on the adopted arm's recipe, 8 seeds per arm, 15M steps, read on the closing test's mirrored 8×8
h2h cross and rule. Secondary: the raw policy's IMP gap (search's gain over the policy should SHRINK in the ON arm:
the policy absorbed it); `main.best_response_gap` at matched exploiter budget; fps. Cost ≈ 16 seeds × ~3 GPU-h.

### 13.8 The route the data favour: oracle playouts as VALUE labels (DESIGN, needs an owner ruling)

Phase 2 shows the oracle's edge is hidden information, unusable at DECISION time. As a TRAINING target it is a
different matter: a regressor trained on Q_oracle(s, a) = the outcome of action a played out from the TRUE state
converges to E[Q_oracle(s, a) | the observation], which is exactly the honest one-ply value under the TRUE posterior
of the game's own data (better than any sampler we have). So oracle playouts can teach a per-action value head
(`design_q_head.md`; lever (j)) what the honest search cannot compute, without ever acting on hidden information: the
network learns to EXPECT what the playouts know. A POLICY target from an oracle search is different (an average of
per-world best responses, strategy fusion), which is why the factory's policy path stays honest-worlds-only. The
one related test was null: a FROZEN-trunk readout refit on 8-rollout oracle labels of the critic's successors did not
gain sibling ranking (`crn_label_refit_2026-10-06/`); a per-action head on the root with the trunk TRAINING is
untested. Cost: the label is a full or 4-turn oracle playout per action, the same factory and cost table, with no
world sampling at all (the cheapest form). It conflicts with the owner's 2026-09-30 deferral of in-loop playouts and
needs his ruling; an OFFLINE label factory over recorded decisions (S0c) is the in-scope first step.

**MEASURED, offline (Phase 3, §7.13, 2026-10-11): null at the cheap budget.** The theory holds and was verified at the
pin (the playout continuation acts on its own observations), but a per-action head on the FROZEN end-state body, fit
on K = 2 oracle labels of 9,629 states, has validation R² +0.002 and does not beat the policy's pick (R-QHEAD NOT
DETECTED, −0.004) or the honest critic search (R-QHEAD-CRITIC BEHIND, −0.018). The labels are 83 % dice noise and
most of the rest is hidden information, so the observation-predictable part is small (a one-slope logit predictor
explains ~0.5 % of the label variance). What remains untested: a TRAINED body (the aux loss shaping the trunk, as
the in-loop form would) and a much larger label budget; neither is a CPU step.

### 13.9 The architecture end state, and the gaps from today's code

**End state:** the factory is a CLIENT of the trainer's inference service (`agents/inference/service/`), not a
separate process with a stale checkpoint (the deleted counterfactual producer's failure). Its requests enter the
same batcher under a declared SEARCH budget share; each carries the weights VERSION; many searches are in flight at
once so their sequential playout steps still fill GPU batches; worlds are sampled and gated in the Rust core; its
outputs land in the rollout buffer as target columns for a separate auxiliary loss.

What the inference service has today (read 2026-10-11): fixed weight SLOTS × fixed BUCKETS with a declared
lifecycle; `submit(slot, obs, mask, priority)` → `Ticket`; three priority classes `ROLLOUT` / `EVAL` / `FILLER`, and
`flush()` serves every ROLLOUT row plus at most `filler_batches_per_flush` batches of the rest; a `Decision` carries
`logp`, `value`, `greedy`; `load(slot, policy, model_id)` swaps a slot's weights in place.

| gap | what is missing | estimate |
|---|---|---|
| G1 priority / share | a SEARCH class (or FILLER) with a declared share in rows per flush, never starving ROLLOUT | 0.5 agent-day |
| G2 version tag | tickets / decisions do not record the slot's `model_id` or a load epoch; a reload mid-search would mix weights silently. Add the epoch to `Decision`; the factory discards mixed searches, or the trainer barriers searches before a swap | 0.5 |
| G3 non-blocking client | `score()` flushes for everyone; the factory needs submit-now / collect-at-the-collector's-next-flush, with many searches in flight | 1 |
| G4 batched playouts in Rust | today one Python-driven playout handle per world; in-loop needs a pool-style API (many searches, rows / masks as columns, like the env core) | 1–2 |
| G5 in-Rust world builder | today the gate replays the prefix through a `core_events` SUBPROCESS from Python (≈ 0.08 CPU-s per world); in-process Rust sampling + replay + byte compare, with Python supplying only prior tables / belief logits | 1–2 |
| G6 belief sampler | species per unrevealed slot drawn from the network's own belief (`BeliefHead` species logits, `agents/inference/belief_decode.py`; `species_exclusivity.py`), sets from the Smogon prior | 0.5 |
| G7 buffer columns + aux loss | target columns in the rollout buffer and an auxiliary loss behind a flag (registry row, OFF), plus the `search/*` TensorBoard surface | 1–1.5 |
| G8 declared lifecycle | the factory constructed at startup (cores, buffers, service class), dormant until its gate; no lazy construction | in G3/G7 |

**The staged path:** P0 (DONE) the pilot + `main.value_search` (Python, CPU forward, offline) → P1 the offline label
factory over the trainer's recorded decisions (S0c) → P2 G4 + G5 (Rust: batched playouts, in-process worlds) → P3 G1–G3
+ G6 (the service client, belief sampler) and S1 SHADOW → P4 G7 and S2 LABELS + the A/B. ≈ 6–9 agent-days in all
(UNVERIFIED).

**The owner's scope rule (2026-09-30: in-loop additions ≤ one ply, subsample-eligible; playout to terminal deferred).**
The factory is subsample-eligible by construction (f). Its one-ply form (the critic scorer) FITS the rule as written
but buys little (+0.012–0.026 oracle). The recommended 4-turn leaf is four turns of playout then the critic: not to
terminal, but more than one ply, so it **needs the owner's ruling**. The full-rollout leaf stays deferred.

### 13.10 STAGE-GATED BOOTSTRAP (a DESIGN PROPOSAL for the owner's review; nothing is built; owner, 2026-10-12: "this gives us a way to bootstrap, and it tells us the binding constraint to bootstrap more")

**The S0 gate, per stage.** S0 (§13.4) failed IN AGGREGATE: honest search does not clearly beat the critic. The per-stage read
([`design_hidden_info_binding.md`](design_hidden_info_binding.md) §16.7, post hoc, both seeds pooled) shows the aggregate hides
a gradient. Early (1–2 opponent mons seen) honest search is at or below the policy (leaf −0.004; 3 seen −0.016) and the
critic; it clears the critic only LATE (all six seen: the 4-turn leaf over the critic search +0.026 [+0.004, +0.051],
beating the policy by +0.041 [+0.018, +0.066]; with ≤ 7 mons alive it beats the policy but not the critic). A PER-STAGE gate over
the registered stage buckets (reveal count k, material remaining, turn; §12.13.1 there) with the pre-registered rule
R-STAGE-SEARCH (rule 8): **GATE-OPEN(b)** iff honest TRUNC-4-K8 beats BOTH the policy and the critic search with
lower95 > +0.0005 on EACH checkpoint separately and pooled (Bonferroni 99.6 % over the 13 buckets), n_b ≥ 150 per
checkpoint. The set of GATE-OPEN buckets is the FRONTIER. The factory (§13.1) would then run its auxiliary search labels
ONLY on decisions whose root falls in a GATE-OPEN bucket (k and the fainted counts are in the trainer's own rows: no oracle
read), and the shadow meter `search/imp` (§13.3) would be kept PER STAGE. **Today no bucket is GATE-OPEN under the
replicated rule** (k = 6 passes pooled only: GATE-WEAK); the descriptive read is the first reading of where the frontier
sits: the late game, where the gap to the oracle is also smallest (G +0.035 at k = 6; +0.012 on production). The cheapest
labels are in the stage with the least headroom; that is the honest caveat.

**The flywheel.** Search labels where honest search works → the network improves (policy AND belief, through the
auxiliary loss on the stage's completed-Q target) → honest search improves in the NEIGHBOURING stages → the frontier
expands toward the early game, where the value of perfect information is largest (G +0.086 at k ≤ 2). The per-stage,
per-class value of information names the knowledge class to improve next to push the frontier: **early (k ≤ 3, turn ≤ 7, all
12 mons alive) the never-seen mons' species and sets** (the seen mons' moves explain 0.00–0.09 of the headroom there);
**in the middle (k = 4, turns 15–21, 8–9 alive) the seen mons' moves** (share 0.55 [0.27, 0.81], 0.54, 0.43); little is left
late. The belief-quality dose-response says how far: the rollout leaf needs ≈ 0.2–0.35 weight on the true world early (≈ 0.05
late) to beat the critic search with confidence, and our best honest belief is worth ≈ 0.01 in the same units (§16.7 there).
Whether the frontier actually moves as the network matures is measured by the maturity battery on the X26 deep run
(`design_hidden_info_binding.md` §12.13.7: R-MATURITY FRONTIER-MOVES-EARLIER / -STATIC / -RECEDES).

**The risks.** (1) A training-distribution SKEW: labels from the open stages only make the auxiliary loss a subset loss.
It is auxiliary, so PPO's objective and behaviour policy stay untouched on every row (§13.1), but the labels' stage mix is
not the data's: weight the loss (the inverse of each stage's label probability, or a λ ramp per stage), log the stage mix of
searched rows, and watch the policy's shift on UNsearched stages; S1 SHADOW (logs only) runs before any λ. (2) PROVISIONAL:
every stage verdict is 'at 15M, current architecture'; the frontier is a function of the network's maturity, so it may unlock
only cheap reversible work until the plateau series confirms it (`design_hidden_info_binding.md` §10.5, §12.13.8). (3) The
owner's standing deferral of in-training search (2026-09-30: in-loop additions ≤ one ply, playout to terminal deferred): the
4-turn leaf the gate uses is more than one ply, and the one-ply critic search alone (in scope) beats the policy on end2 in
some late buckets (k = 5 +0.023 [+0.001, +0.047]; turns 15–21 +0.035; ≤ 7 alive +0.028) but in no bucket on BOTH
checkpoints (k = 6: end2 +0.023 [−0.000, +0.046], prod +0.006 [−0.005, +0.018]). **This section is a design
proposal for the owner's review, not a build and not a request to lift the deferral.**

---

## 14. ALTERNATIVES CONSIDERED / THE THEORETICAL BEST (FUTURE WORK; no build)

The owner asked (2026-10-11) to "know what we're giving up, what is the gap, what the theoretical best would be". Every
compute figure below is from the cited paper (verified 2026-10-11 by a literature pass); anything not verified is
marked UNVERIFIED.

### 14.1 The theoretical best, and why we are not chasing it

Gen-3 singles is a two-player zero-sum game with SIMULTANEOUS moves and IMPERFECT information (the opponent's six
Pokémon, their moves, items, abilities and spreads are hidden until revealed, and dice decide much of each turn). Its
"best" policy is a NASH EQUILIBRIUM: one that no opponent can exploit, which in a simultaneous-move hidden-information
game is in general MIXED (it randomises when guessing a switch-in or a move matters) and hides its own information
(it plays its sets so that its choices do not reveal them).

Our system is not equilibrium-seeking:
- PPO self-play against a pool converges, at best, to a policy good against the pool it trained on; the literature
  (Sokota et al. 2023) shows plain PPO does not reliably reduce exploitability.
- The search in this doc is a ONE-PLY BEST RESPONSE to a MODELLED opponent (the network's own greedy play, in worlds
  sampled from a prior): it improves the decision against the opponent we assume, not against the worst one. It
  plays a single action, so it cannot mix, and nothing in it values hiding information.
- Determinized ("perfect-information Monte Carlo") search suffers STRATEGY FUSION (it assumes it could play a
  different move in each sampled world, when it must play the same one in all) and NON-LOCALITY (Frank & Basin 1998;
  Long et al., AAAI 2010). Long et al. find it works well when "leaf node correlation" is high, which a dice-heavy
  game with gradual reveals plausibly has. UNVERIFIED here.

What that costs: EXPLOITABILITY (a best-response opponent can find our predictable choices) and no principled
bluffing or information hiding. What it buys: a method that runs on one box, inside the PPO loop we own, and that
measurably improves decisions now (§7 results).

### 14.2 The game-theoretic lineage, and what each would take here

| method | mechanism | reported compute | here |
|---|---|---|---|
| **ReBeL** (Brown, Bakhtin, Lerer, Gong, NeurIPS 2020) | public belief states (public info + each player's probability over EVERY private hand); depth-limited CFR subgame solving with a PBS value net at the leaves; provably converges to Nash in two-player zero-sum | HUNL: 90 DGX-1 (8×V100 each) for data generation ("up to 128 machines with 8 GPUs each"); test time ≤ 5 s per decision on 1 CPU thread. Liar's Dice: 1 GPU + 60 CPU threads | the belief vector is over hidden HANDS; poker has 1,326 per player, gen-3 OU has ~10²¹–10³⁸ hidden team configurations (ESTIMATE: ~100 viable species → C(100,6) ≈ 1.2×10⁹ teams × 10²–7×10⁴ plausible sets per mon, to the 6th). A PBS would have to be FACTORED (per-slot marginals, like X5's hypothesis tokens) and the CFR subgame over simultaneous moves × dice × factored beliefs is unpriced. Out of reach |
| **Student of Games** (Schmid et al., Science Advances 2023) | growing-tree CFR + a counterfactual value-and-policy network; sound self-play with exploitability bounds | "a similar amount of TPU resources" to AlphaZero's baseline (3,500 concurrent actors, one TPUv4 each); 1.1M training steps for poker | the same belief-size wall, plus fleet-scale compute. Out of reach |
| **DeepNash / R-NaD** (Perolat et al., Science 2022) | Regularized Nash Dynamics: reward reshaped by a KL penalty toward a regularisation policy; iterate to a fixed point, make it the new regulariser; converges toward Nash; model-free, NO test-time search | 768 TPU nodes (learners) + 256 (actors), 7.21M learner steps; wall-clock UNVERIFIED | the most budget-relevant: it is a PPO-like update on our existing loop. A full R-NaD schedule is a research program; a single regulariser term is a one-lever A/B (§14.3) |
| **Magnetic Mirror Descent** (Sokota et al., ICLR 2023) | π_{t+1} = argmax E_π[q] − α·KL(π, ρ) − (1/η)·KL(π, π_t), ρ a "magnet" policy; converges linearly to a quantal-response equilibrium; in deep RL, PPO with the adaptive forward-KL replaced by a reverse KL to a magnet | small games (Kuhn, Leduc, Dark Hex, Liar's Dice; deep runs to 10M steps); lower exploitability than PPO and NFSP | the CHEAPEST equilibrium-flavoured step: a reverse-KL-to-magnet term on our PPO loss, one lever, no new data path (§14.3) |
| **Simultaneous-move MCTS** (Lisý et al., NIPS 2013; Kovařík & Lisý 2015; Smooth UCT, Heinrich & Silver 2015) | per-node selection by Exp3 / regret matching (Hannan-consistent) converges to approximate Nash when the mixed strategy is read from average frequencies; DECOUPLED UCT (UCB per player) does NOT converge, even in a one-stage game | modest; Smooth UCT took 3 silver medals at the 2014 ACPC | a multi-ply tree is outside the owner's one-ply scope rule; the selection-rule lesson matters if a tree is ever built (use regret matching, not UCB) |
| **Information-set MCTS** (Cowling, Powley, Whitehouse 2012) | one tree over information sets instead of one per sampled world; removes strategy fusion | modest | the principled fix for our determinized search's strategy fusion, at multi-ply cost |
| **Foul Play** (pmariglia/foul-play, current source) | samples N determinized worlds (a team-sets dataset, then Smogon usage stats), runs `poke_engine` MCTS per world with DECOUPLED UCB1 at each node and a heuristic leaf (`sigmoid(evaluate(state) − root_eval)`), sums root visit shares across worlds, samples among moves ≥ 75 % of the best | default 100 ms per world, N = parallelism (1 by default), doubled early | a determinized, decoupled-UCT search with a HAND-WRITTEN evaluator: not equilibrium-seeking either (decoupled UCB does not converge). The owner's long-term target is beatable by a better evaluator plus search — exactly the direction of §13. Its ladder rating: UNVERIFIED. Metamon (Grigsby et al. 2025, no search, 15M–200M-parameter transformers trained offline on 475k human battles, one 8×A5000 machine) DREW Foul Play in gen-3 OU |
| **Wang 2024** (MIT MEng) | PPO self-play + inference-time MCTS; each trajectory samples a complete opponent world from Showdown's random-battle generator, rejection-sampled against the revealed info (the same rejection idea as our sampler) | 150M steps in 4 days on 1 A6000 + 80 CPU workers; 1,000–2,000 rollouts per 10 s decision on 20 workers | MCTS+NN beat NN alone 80.9 % (the author calls it "inflated": the search knows the opponent model exactly); peak rank 8 in gen-4 random battles. The closest public precedent for §13 |

### 14.3 THE GAP, measurably, and the cheapest equilibrium-flavoured step

We already own the meters that bound "what we give up":
- `main.exploitability` and `main.best_response_gap`: a fresh exploiter's win rate against a frozen generalist,
  minus 0.5, per round and per team archetype. It is a LOWER bound on exploitability (a stronger best response could
  find more), and it is the direct read of what equilibrium methods buy: if R-NaD / MMD-style training lowers it at
  matched strength, the gap was real and closable.
- the population loop's per-round gap trend (it must FALL round over round for the loop to be working).

The cheapest step is a **single-lever A/B: an MMD-style reverse-KL "magnet" term on the PPO loss** (the magnet = a
slowly updated copy of the policy, or the uniform policy), at matched dose, against production. Cost: one flag, one
fresh 15M arm pair (≈ 2 × 3 GPU-hours per seed on today's throughput; UNVERIFIED for the end-state arch), read on
BOTH strength (the h2h cross) and exploitability (`main.best_response_gap` at matched exploiter budget). Pass =
non-inferior strength AND a lower gap. It is the equilibrium-direction lever that fits our compute; it is not built
and not registered.

### 14.4 The per-turn MATRIX-GAME solve (a simultaneous-move one-ply equilibrium; owner discussion 2026-10-11)

**The idea.** Gen-3 turns are SIMULTANEOUS: both sides choose, then the turn resolves. Instead of best-responding to
the modelled opponent's one predicted action (what this doc's search does: the opponent's open root decision is the
network's greedy choice), estimate Q(our action a, their action b) for the joint pairs, prune each side to its top-k
(Gumbel-style, e.g. 4 × 4 = 16 pairs) over belief-sampled worlds, and SOLVE the k × k zero-sum matrix game (an LP or
regret matching: microseconds) for a MIXED strategy over our actions. Compare: the best response to the opponent-intent
head's distribution over b, and the pure maximin ("safest").

**Who has done it (verified 2026-10-11).**
- **Foul Play shipped it in 2019** (pmariglia/foul-play, commits `c5e7a78` "nash" and `762195e` "configureable nash or
  safest", `showdown/decide.py`, `showdown/engine/select_best_move.py`): `get_payoff_matrix` filled (our move, their
  move) with a heuristic evaluation after a 1–2-turn expectiminimax; `DECISION_METHOD="safest"` took the pure maximin,
  and `"nash"` solved each sampled world's matrix (Gambit's `gambit-enummixed`, nashpy), averaged our mixed strategy
  across worlds and SAMPLED it. The author's own comment: "This is the WRONG way to find a Nash Equilibrium from
  different potential games … should be modelled properly based on incomplete information (see Harsanyi
  Transform)"; the README called it experimental and recommended "safest". The Nash bot was deleted in 2024
  (`3b22d97`), the minimax bot in 2025 (`4a07757`); today's Foul Play is decoupled-UCB MCTS only. `poke-engine` exposes
  expectiminimax with `pick_safest` (maximin) and MCTS, no Nash solver.
- **Sarantinos 2022** ("Teamwork under extreme uncertainty: AI for Pokémon ranks 33rd in the world", arXiv
  2212.13338): a 2-turn lookahead building a payoff matrix per node and pruning dominated strategies, then a
  BEST RESPONSE to a regret-minimisation predictor of the opponent's move; no Nash solve.
- A Radboud thesis ("Nash equilibrium estimation in competitive Pokémon using search and supervised learning")
  reports a per-turn payoff matrix from search plus an evaluation network; its solver and results are UNVERIFIED
  (full text unreachable).

**The soundness limit.** A one-ply matrix solved over Q averaged across OUR sampled worlds is not an equilibrium of
the real game: the opponent's information differs from ours (it knows its own team and has its own belief about
ours), so the optimal strategy at this turn depends on parts of the game outside the one-ply subgame (non-locality;
Brown & Sandholm 2017 on safe subgame solving), and averaging per-world solutions lets our strategy differ across
worlds the opponent cannot tell apart (strategy fusion). It hedges the simultaneous-move guess within the turn; it
does not make the policy unexploitable.

**The framing (owner, 2026-10-11).** In extensive-form game theory a simultaneous move IS hidden information (each
side moves without seeing the other's choice), so one formalism, and CFR, covers both. The scalable search
methods patch one dimension each: SM-MCTS with regret matching handles the simultaneity, IS-MCTS the hidden
state. ReBeL handles both soundly, and its crux is the SIZE of the private information it must carry in the public
belief state: 1,326 hands per player in hold'em versus per-mon sets to the 6th power here (§14.2). A "factored ReBeL"
over per-mon marginals (like X5's hypothesis tokens) is open research, not a build.

**Cost vs this doc's search, and the measurement.** Our Phase 1 / 2 data hold ONE opponent root action per
playout (the network's greedy answer), so no joint-action Q exists and the mixed-vs-pure gap cannot be read from
them. A future measurement: on the same states, k × k = 16 joint pairs × K playouts per pair over J honest worlds
(the playout core would need to accept a FORCED opponent root action; today it branches the searched side only).
At K = 4, 4-turn leaves: 16 × 4 × ≈ 8–9 rows ≈ 550 rows per decision, ≈ 2× the recommended one-ply search (≈ 260
rows); with full leaves ≈ 3,800 rows. Read: IMP of the mixed strategy (its expected truth under the opponent's
GREEDY reply and under its intent-head distribution) vs the pure best response and the maximin. Cost ≈ 1 agent-day
(the forced-opponent root in the playout API + the solver) + ≈ 2× Phase 1's CPU. Not built; it ranks below the
belief-sampler work because the opponent here plays a fixed (greedy) policy, against which a best response is
already optimal; a mixed strategy pays only against an ADAPTIVE opponent (people, exploiters), which the
exploitability meters (§14.3) measure.

### 14.5 The decision-rationale table (the whole doc)

| decision | alternatives | why chosen | what we give up | trigger to revisit |
|---|---|---|---|---|
| the currency is DECISION IMPROVEMENT over the policy's pick, against held-out truth | pairwise sibling accuracy; resolving pairs at 2 SE; VRF | equal accuracy hid unequal decisions on banked rows (§2.3); a decision is what search consumes; unbiased by construction | a direct read of the critic's ranking quality (kept as M3, descriptive) | a training target that needs pairwise ranking (lever (j)) |
| greedy continuation on both sides | sampling at T = 1 | the eval regime; keeps the dice the only luck | the value under the training ecology's sampled play | a label factory whose target is T = 1 self-play |
| oracle world first, then honest worlds | honest only | the oracle is the upper bound and needs no sampler; the gap is the price of hidden information | nothing (both are read) | — |
| Smogon-prior world sampler (Phase 2) | the network's own belief (X5 species belief) | the owner's prior rule; available today; the belief sampler is a build (G6) | consistency with what the network believes; a sharper posterior | the in-loop factory (S1) |
| rejection by byte-equal observation replay under the TRUE pre-root dice | a state constructor in the Rust core; marginalising the pre-root dice | no new parity-critical crossing; rejection IS conditioning on observations | residual leaks (a seen mon's hidden stats, the construction-draw class) | R-INFO's gap concentrated in leak classes, or acceptance collapsing |
| one-ply best response to a modelled opponent | equilibrium search (ReBeL, Student of Games, SM-MCTS with regret matching) | fits one box and our PPO loop; measurably improves decisions now | exploitability; mixing; information hiding (§14.1) | `main.best_response_gap` stops falling, or exploiters find cheap, durable wins |
| uniform allocation + argmax (Gumbel score at c = 1.0) | Gumbel MuZero's sequential halving over the top-k at `mctx` defaults | measured: the prior-aware rule lost 1–3 points and top-4 halving lost at B ≥ n·4 (§7.11) | budget concentration on contenders | a budget regime where SH over ALL legal actions wins (end2 at B = n·1: +0.017) |
| the one-ply honest critic search for the factory's first arm; the 4-turn leaf second | the full rollout leaf | in honest worlds nothing beats the critic clearly, the one-ply form fits the owner's scope rule, and the full leaf's oracle value is hidden information (§7.12); in the oracle world the 4-turn leaf is the cost-efficient one | the oracle-world leaf value, which no honest player has | honest-world R-TRUNC, or a cheaper GPU forward making the full leaf affordable |
| search changes LABELS, not actions, in training | acting with search (S3) | keeps PPO on-policy (no wrong importance ratios) and keeps the PPO objective separate from search's findings | stronger play during collection | never for training; evaluation and live play may act |
| an IN-LOOP factory as a client of the inference service | an offline label factory; a separate producer process | the owner's shape: one batcher, current weights, a smooth knob; the separate producer's stale checkpoints were the failure | isolation from the trainer's throughput | an fps cost > 5 % at the chosen f |
| no S1 / S2 dice modes yet | build S1 (R-PAIR's registered consequence) | an argmax over independent means gains little from pairing; the measured acting rule does not compare pairs | ~0.2–0.4 of a turn's luck in pairwise comparisons | adopting sequential halving or any pairwise rule |
| CPU only, pinned (rule 5b) | a GPU window | the closing test holds the GPU | wall time | the closing test ends |

---

## Decision record

| date | decision | chosen | rejected / alternatives | evidence |
|---|---|---|---|---|
| 2026-10-11 | **This doc CREATED at the owner's request** ("write the design doc, then have an agent review it and improve on it") | A measurement-first plan: the RNG read from the code (one stream per battle, alignment lost at the first differing draw); two counterfactual-only dice modes (S1 per-turn reseed, S2 counter-keyed split draws) proposed, each CONDITIONAL on the pilot; the pilot DRAFTED (frozen checkpoint, 500 torn states, K = 3, 32 shared seeds + an independent control, greedy continuation, M1–M4, R-PAIR and R-GAP); CPU only | building split streams first (unmeasured gain, a parity-critical crossing); brute-force rollout volume for the critic (excluded by the CRN label refit); a training-side label factory now (deferred by the one-ply scope rule) | §2.2; §5 (code at `c1fae513`); owner 2026-10-11 |
| 2026-10-11 | **REVIEWED AND REVISED (independent review, owner request)** | The pilot's PRIMARY becomes DECISION IMPROVEMENT over the policy's own pick (R-LEAF), with R-TRUNC (truncated leaves), R-K (the "10×" question on the decision currency) and R-PAIR (now gating S1 only when no truncated leaf works); 600 states stratified by the policy's gap over ALL legal actions; the independent-seed arm dropped; the ORACLE-world asymmetry named as a fifth error source; truncated / mixed leaves, AIVAT-style control variates, a regret-aware acting rule and a sibling-level trunk signal added as levers; the RNG table corrected file by file (47 + 7 sites; Quick Claw at the end of the previous turn moves S1's hook; speed-tie and always-tied shuffles; any faint ends the turn's actions; the fork arm keeps its stream); training-side claims scoped to their provenance (v13-W, rb-blob readout refits; UNVERIFIED for a trunk and the end state); related work added | keeping pairwise accuracy and the separable share as the decision currency (equal accuracy hid unequal decisions on banked rows); a torn-only sample (the banked leaf value is larger on decided states); the independent-seed control (the derangement estimator reads 1.000 [0.996, 1.005]); building S1 on an S0 VRF the banked rows already put at 1.06–1.13 without first trying truncation | §2.3 and §12 (POST-HOC reads of banked rows, `research_state/measurements/value_disc_review_2026-10-11/`); §5 re-verified at `f56621db`; owner 2026-10-11 |
| 2026-10-11 | **PILOT REGISTERED (§7.10 Amendment 1), owner brief "make any decisions to gather data useful for design or our roadmap"** | Both closing-test seeds 2001 (end2 at `62085750`, prod at `95d014fa`), each at its own pin and on its own eval-trace states (600 each, gap quintiles); seeds 0–15 leaf / 16–39 truth / 40–47 critic; added scorers LEAF-K16, TRUNC at K up to 16, the AIVAT-style branch-turn control variate CV-K; acting rules defined before any outcome (ARGMAX, PRIOR-k, GUMBEL with `mctx` defaults, PUCT, sequential halving at matched budgets, the old 2·SE gate); R-PRIOR and R-SH added as secondary rules | waiting for the closing-test verdict to pick one arm (both are read instead, so the end-state critic's decision value and production's are both measured); the Lane S bank (off-distribution); the per-turn AIVAT form (needs extra dice samples per turn: deferred) | `research_state/measurements/value_disc_pilot_2026-10-11/README.md`; ledger 2026-10-11 REGISTRATION |
| 2026-10-11 | **PHASE 2 REGISTERED (§7.10 Amendment 2): determinized worlds, offline** | 16 Smogon-prior worlds per state, rejection by byte-equal replay of the searched side's observations; Phase 1's scorers re-measured against the true world's truth; R-HONEST (honest leaf vs honest critic) and R-INFO (oracle vs honest leaf) registered | the model's own belief (X5 hypothesis tokens) as the sampler (a decoder for sampling sets from the network's belief is a bigger build, and the Smogon prior is the owner's prior rule); a fresh state constructor in the Rust core (a parity-critical crossing; rejection over the true log needs none); full determinization of a seen mon's item / EVs / nature (they shape the observed history, so the byte-equal gate would reject almost every redraw) | `research_state/measurements/value_disc_pilot_2026-10-11/README.md` §8; ledger 2026-10-11 REGISTRATION "PHASE 2" |
| 2026-10-11 | **PHASE 1 READ (oracle world)** | R-LEAF LEAF-AHEAD on both seeds (LEAF-K8 − CRITIC +0.055 / +0.059); R-K STILL CLIMBING; R-TRUNC NONE; R-PRIOR PRIOR HURTS; R-SH NOT DETECTED; R-PAIR ALIGNMENT-LOSS SIGNATURE. The search module's DEFAULT acting rule becomes a uniform-allocation ARGMAX (the measured best), with Gumbel's rule kept as an option; the 4-turn truncated leaf is the cost-efficient leaf (half the value at a seventh of the cost); S1 (per-turn reseed) is now indicated by the registered rule | Gumbel's prior-aware rule at the `mctx` defaults and top-k sequential halving as the default (both measured WORSE here); the AIVAT branch-turn CV (no gain); building S2 before S1 | §7.11; `research_state/measurements/value_disc_pilot_2026-10-11/README.md` §6; ledger 2026-10-11 "PHASE 1" |
| 2026-10-11 | **PHASE 2 / 2b READ (honest worlds) and the bootstrap brief (§13) + alternatives (§14) written** | R-HONEST NOT DETECTED and R-INFO INFO-COSTS on both seeds; R-HONEST-B and R-BELIEF NOT DETECTED on both: the oracle leaf's +0.07–0.08 is hidden information (mostly the opponent's moves). §13's brief: do NOT build the in-loop factory's policy-target path yet (S0 failed); read the one honest signal (end-state one-ply critic search +0.013) in games first (S0b battery, owner approval); Phase 2c (worlds from the network's MOVE belief) decides whether rollout search can pay; oracle playouts as per-action VALUE labels (§13.8) is the route the data favour and needs the owner's scope ruling. The search module's defaults moved to the measured best (uniform, c_scale 1.0, depth 4) | building the in-loop factory now (no honest gain to distil); oracle POLICY targets (strategy fusion; unexecutable); the Smogon-prior or species-belief samplers as sufficient (both measured null) | §7.12; README §7; ledger 2026-10-11 "PHASE 2"; `src/main/value_search/` |
| 2026-10-11 | **PHASE 2c and PHASE 3 REGISTERED (§7.10 Amendments 6, 7), owner's standing data-gathering grant** | 2c: worlds whose hidden moves come from the network's OWN per-mon move belief (the X5 op roster's fixed-mass `move_w`, conditional-Poisson draws), plus a ceiling arm with the seen mons' TRUE sets; R-MOVES, R-HONEST-C, R-MOVES-CEILING. 3: an OFFLINE per-action Q head on the frozen end2 checkpoint, fit on oracle playout labels (K = 2) of 9,629 states from disjoint battles, acting with NO rollout at decision time; R-QHEAD, R-QHEAD-CRITIC | fine-tuning the body (GPU, later); training integration (needs the owner's §13.8 ruling); building the battery (option 2) before a fair scorer wins; item / ability beliefs in the worlds (a seen mon's item is already kept TRUE; never-seen slots stay Smogon) | §7.10 Amendments 6–7; README §10–§11 |
| 2026-10-11 | **The "it is the MOVES" reading of §7.12 QUALIFIED** (by the adversarial follow-up's registered descriptive reads, not by a new playout) | §0, the status line and §7.12 now say the oracle's edge is hidden information about the opponent's TEAM, carried by the never-seen mons AND the seen mons' hidden moves: split by unseen slots, the honest leaf keeps about half the oracle's edge with all six seen and nothing with one unseen | keeping "moves, not species" (it pooled the 0- and 1-unseen-slot groups, and this pilot's worlds never hid a seen mon's item, ability or spread) | `design_hidden_info_binding.md` §16.1; `research_state/measurements/hidden_info_binding_2026-10-11/descriptive_reads.json` |
| 2026-10-11 | **THE FIXED WORLD BUILDER (v2), Amendment 8, after the hidden-info study's R-GIGO FAIL** | v2 gates on the searched side's protocol bytes as well as its rows, parses `-singleturn` / `cant` reveals, credits each past move choice to the mon that made it, places never-seen mons so the gender draws fall on the true draw slots, rejects gen3ou-illegal teams, never keeps a never-seen slot's TRUE set; R-GIGO re-read on its worlds PASS; every honest arm re-run on it | an engine-side construction-draw pad (removes the residual m ≥ r gender conditioning; a Rust change at the pins, not made); dropping the affected states (the study's sensitivity read: the gap unchanged, but the sampler stays wrong) | §7.10 Amendment 8; README §13; `design_hidden_info_binding.md` §16.4 |
| 2026-10-12 | **PHASE 2c READ and every honest read RE-DONE on the fixed builder (v2)** | R-MOVES HELPS on end2 (+0.017 [+0.001, +0.031]; not reproduced by the v1 builder's rows) and NOT DETECTED on prod; R-HONEST-C NOT DETECTED on both; R-MOVES-CEILING HELPS on end2 (+0.024), not on prod; every v1 honest verdict and Phase 3's R-QHEAD-CRITIC hold on v2. §13: the S0 go / no-go still FAILS; the network's own move belief is not the lever (barely sharper than Smogon); a much better move belief would be (the ceiling beats the critic on end2). The battery (option 2) stays unbuilt: no fair rollout scorer beats the critic; its candidate stays the one-ply critic search | building the in-loop factory on the move-belief sampler (≤ 1–2 points, not clear of the critic); treating end2's barely-clear R-MOVES as a lever (one seed, builder-sensitive) | §7.14; README §14; ledger 2026-10-12 "PHASE 2c" |
| 2026-10-11 | **PHASE 3 READ (offline per-action value head)** | R-QHEAD NOT DETECTED (−0.004), R-QHEAD-CRITIC BEHIND (−0.018): a frozen-body head on K = 2 oracle labels of ~10k states learns nothing usable (validation R² +0.002; the labels are 83 % dice noise). §13.8's oracle-label route stays OPEN but is priced: it needs far more label signal per action or a trained body (GPU), so it is not the next CPU step. The ride-along A head's argmax (+0.010, clear of 0, no rollout) is recorded as a free scorer to replicate | more K = 2 states on the same frozen head (a simple observation-side predictor explains ~0.5 % of the label variance; the budget that would suffice is UNVERIFIED); fine-tuning the body now (GPU, and §13.8 needs the owner's ruling) | §7.13; README §12; ledger 2026-10-11 "PHASE 3" |
| 2026-10-12 | **The world builder's information becomes a LEVER of the ONE information-lever spec** (owner: one DRY implementation for training, search and the model's inputs, to read ceilings and the value of better determinization) | `design_information_levers.md`: the builder takes an `InfoReveal`; this pilot's v1 / v2 behaviour is the `pilot` preset; the default becomes honest (a seen mon's item, ability, spread and exact HP drawn from the prior and conditioned on the log); hidden counters are the builder's named residual (the pre-root dice) | keeping the pilot's leaks as the default (a search that is not honest by default measures the wrong thing whenever a caller forgets); a separate builder per study arm | `design_hidden_info_binding.md` §2.2 item 1; `design_information_levers.md` §7 |
| 2026-10-12 | **The bootstrap's S0 gate becomes PER STAGE: a STAGE-GATED BOOTSTRAP proposal (§13.10)** (owner: "this gives us a way to bootstrap, and it tells us the binding constraint to bootstrap more") | The aggregate S0 failure hides a gradient (honest search is at or below the critic early, clears it only with all six opponent mons seen); a per-stage gate R-STAGE-SEARCH over the registered stage buckets (k, material, turn), rule 8, replicated per checkpoint; search labels only where the gate is open; a flywheel whose next knowledge class is named by the per-stage VOI (the never-seen mons early, the seen mons' moves in the middle); the risks (a stage-skewed auxiliary loss, provisional at 15M, the owner's deferral of in-training search); a DESIGN PROPOSAL for the owner's review, nothing built | opening the factory on the aggregate (S0 failed); a per-stage gate on the oracle's edge (it is flat across stages: the information lives on the honest side) | `design_hidden_info_binding.md` §12.13.4, §16.7; `measurements/hidden_info_by_reveal_count_2026-10-12/` |
| 2026-10-25 | **Status line checked against the later search work (docs-health pass)** | Unchanged in substance: every verdict above stands; later reads (the world sampler, L1-L5, stage 1c, the human opponent model) live in `search_ledger.md`, search is PAUSED, and the S0b game read of the honest one-ply critic search was never run | — | `search_ledger.md` Status (2026-10-24) and §7 Q5 |
| 2026-12-21 | **Status line: search is no longer PAUSED** (docs agent, orchestrator brief; docs only) | the pause ended 2026-11-09 (S′-HONEST), and goal (b) does not rest on search alone (Z1); every verdict above stands | leaving "PAUSED" | `search_ledger.md` Status; [`z12_nominated_level_2026-12-19`](../research_state/measurements/z12_nominated_level_2026-12-19/record/), ledger 2026-12-20, `6c6e98022` |
