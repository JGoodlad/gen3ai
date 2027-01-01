# UNDERSTANDING.md — what we believe about the research, NOW

## 0. What this file is, and how to read a claim

`ARCHITECTURE.md` states what the MODEL is now; `ledger.md` records what was believed at each moment and is never
edited; the `learning/` notes explain concepts. **This file is what we currently believe about the research**:
always-current, present tense, no story of how a belief changed (that is the ledger's job). When the two disagree,
**the later ledger entry wins and this file is a bug: fix it in the same pass.** The one-page dashboard of the same
beliefs (each goal's number, what is running, what waits on the owner) is [`../STATUS.md`](../STATUS.md): STATUS is
the dashboard, this file the reasoning.

**Scope: the Rustboro era** (runs named `rb_…`, from 2026-10-03; `utils/era.py`). Pre-era work appears only as the
few lessons in §2, or with an era caveat where it still steers a decision. The last full text before this rewrite
is `git show cdca64227:designs/research_state/UNDERSTANDING.md`; an older pointer to a section cut on 2026-10-26
(the flywheel §2.x, the pre-era meters §3.3–§3.6, the win-prob critic era §4.1–§4.3 and §4.2b, the search dividend
§4.x) resolves there.

**Words used throughout.** "pp" is percentage points of win rate. A bracket is a 95 % interval unless it says
90 %; LB / UB are its lower / upper bound, and Δ̂ is a point estimate. "Greedy" play takes the top action. A "nat" is
the unit of log loss (lower predicts better).

Every claim carries three things.

**(a) An evidence tag.** A floor is an **operational replicate floor**: what two same-recipe arms differ by, the MAX
pairwise |Δ| over the replicates in hand.

| tag | means |
|---|---|
| **SIGNIFICANT** | magnitude above the replicate floor AND the 95 % interval excludes zero |
| **WITHIN FLOOR** | the interval excludes zero but the magnitude is under the floor |
| **NOT DETECTED** | the interval spans zero |
| **EQUIVALENCE SUPPORTED** | the DELTA's own interval lies inside the floor band (never "the intervals overlap") |
| **INDETERMINATE** | outside the floor AND straddling zero: the instrument answered nothing |
| **REFUTED** | a pre-registered prediction contradicted |
| **UNVERIFIED** | asserted, not checked against code or a measurement |

A registered read uses its own rule's words: **GAIN** (lower bound > 0), **LOSS** (upper bound < 0), **NULL** (the
interval inside the registered band: ±2 pp in-house, ±3 pp against Kakuna), **UNDECIDED** (anything else; at look 1
with a positive point it CONTINUEs to look 2), **NON-INFERIOR** (lower bound above the registered loss bar). Also:
**DESCRIPTIVE** (post hoc, no registered verdict), **PROVISIONAL** (one seed or one checkpoint), **SELF-REFEREE**
(scored by our own network playing both sides). "No effect" is never a label.

**(b) A pointer**: a ledger entry by DATE + *TITLE*, a landing commit (backticked hex, `git show <sha>`), or a path
under `measurements/`. A number with no pointer is not a measurement.

**(c) A regime**: what the number was measured against. The Rustboro regimes:

| regime | what it measures |
|---|---|
| **Kakuna** | our model against Metamon's strongest public model, Kakuna (checkpoint 34, 142.8M parameters; ours has 2.61M), both sides greedy, on CPU: 400 games a panel in 20-game units with paired seeds (`main.anchors`, `main.reads`). The goal reads. Kakuna's peer packs teams as Showdown does since `b0441623e` (`gen3_peer_showdown_pack_v1`): before it Kakuna's forum72 Gyarados played Frustration at base power 1, so a forum72, away or pool read before it is its own regime and does not compare with a new one |
| **the panels** | **home72**: 72 of the 719 teams we train on. Three UNFAMILIAR panels, teams our model never trained on: **H** (`heldout72_hpfix`, 72 ladder-replay teams with Hidden Power repaired), **F** (`forum72`, human-built Smogon-forum teams), **P72** (procedural teams built from Smogon usage). **U** is H, F and P72 at equal weight. Registered in `heldout_panels.json` and `diagnostic_panels.json` |
| **in-house S** | the population score: mirrored-pair games against a frozen 7-member reference population R, 500 pairs a member, greedy, CPU (X35's readout). Every plateau lever's in-pool guard |
| **the fork frame** | an X35 plateau lever is P\* + 20M steps with ONE change, at the production pin, seeds 3501–3503 (3504–3505 at look 2), read against **C0** = P\* + 20M of plain training on the same seeds. Its primary statistic R1 is the lever's S minus C0's |
| **search banks** | banked decision states, every legal action played to the end under shared dice ("common random numbers", CRN), in win probability per decision. **Oracle** worlds know both real teams; **honest** worlds are drawn to agree with everything our side saw |

---

## TL;DR — what we know now

1. **P\* is our strongest model, and it has plateaued.** P\* is X26 (`rb_x26_s2601`) at 280M steps, the named baseline
   `pstar_plateau`. It beats the production baseline 0.694 [0.666, 0.721] in-house. Training it 100M further (380M → 480M,
   X26c) moves neither Kakuna U (+0.08 pp [−3.90, +4.06]) nor in-house S (−0.01 [−1.54, +1.52]). [FLAT · Kakuna and
   in-house S · one seed · `d172c10ed`, `204204bbf`; ledger 2026-10-25 · *X26c CONTINUATION vs KAKUNA*]
2. **Goal (a) is met: P\* beats Kakuna on our own teams**, home72 **0.598 [0.549, 0.644]**. **Goal (b) is met by a
   network alone, in one regime (Z1, 2026-12-20): X74's three nominated round-4 finals win **52.36 % [50.54, 54.18]**
   against Kakuna on U at fresh deals, the files fixed and the games clustered on teams (item 5, §4.16). With search on
   P\* it is met as registered and not established once games are clustered on teams (item 10).** P\* alone is level on unfamiliar teams, U **0.487 [0.459, 0.515]** (0.4948 on S′-HONEST's 5,097
   fresh deals), short of the ≈ 0.53 a lower bound above 0.50 needs; P\* + the leak-honest search S′h scores
   **0.5145 [0.5008, 0.5282]** against Kakuna (checkpoint 34, greedy) on U = H, F, P72 over 5,100 deals, ties as
   non-wins (item 10). The familiarity premium (home72 − U, ≈ 11 pp) has not moved from 161M to the plateau. No panel is shown
   Kakuna-familiar. [MEASURED · Kakuna · `3010c81ba`, `4f555e577`; ledger 2026-10-21 · *X51 PLATEAU vs KAKUNA*]
3. **The deficit is PILOTING an unfamiliar team, not facing one.** Corrected for team strength, piloting costs
   +0.123 [+0.039, +0.206] and facing +0.017 [−0.062, +0.095]. It is about teams unseen BY US (forum and procedural
   teams drop as far as replay teams), and not about the teams being weak. In-house it is invisible: against its own
   25M checkpoint P\* keeps about four fifths of its progress on unseen teams. [MEASURED · Kakuna (X26 @161M) and
   in-house · PROVISIONAL · `8b43eb44a`, `71270538b`, `82858f433`, `fd005a6a4`]
4. **It is lost from level mid-game positions; whether it goes with the team or the set is OPEN.** From level
   material at turn 10 P\* wins 0.609 on home72 and 0.501 on U; nothing measurable is lost in the opening. The
   per-mon evidence for "the team, not the set" (+0.093 [+0.004, +0.176]) is the win gap restated, and the
   within-team comparison cannot separate the two (±0.08). [DESCRIPTIVE · banked X51 games, replicated on the
   PastaMittens twins · `c758fcb82`; review: `measurements/h_mid_value_test_2026-10-26/REVIEW.md` B1] P\*'s own
   critic does not see that deficit: its 3.5 pp set gap is a turn-1 team prior that it never revises, and at equal V
   P\* wins 8.6 pp less on U (H-MID: CRITIC-MISCALIBRATED-ON-U, below). **The premium does not go with the SETS
   (H-CTX SUPPORTED):** on 72 new sixes made only of familiar pool sets (rc72b), P\* scores 0.514 against Kakuna, below
   F's 0.540 and far below home72's 0.615 on the same engine; it recovers −0.34 [−2.05, +0.20] of the home premium, so
   the sets keep at most about a fifth (a quarter against X51's U, across engines). Why the six matters (memorised
   sixes, broken cores, or no plan on a recombined six: rc72b's sixes are less coherent than both controls) is open.
   [MEASURED · registered, one checkpoint, symmetric cells · `hctx_rc72_2026-10-26`, record `read_am2/record.json`;
   review `REVIEW.md` M1, M2]
   - **Under a neutral pilot rc72b is slightly weaker.** With Kakuna on both sides it scores 0.459 [0.428, 0.493]
     against home72 + F teams (−28 Elo, UNDECIDED against the 35-Elo bar). It is uniformly weaker: there is no
     coherence gradient inside the panel. [MEASURED · registered · `hctx_kk_2026-10-27`]
   - **Strength-adjusted (POST HOC, across engines, assuming the weakness transfers in full):** rc72b would recover
     about 0.21 [−0.88, +0.88] of the premium. Under the first-order cancellation of H-CTX's symmetric cells, the
     registered −0.34 stands.
   - **So:** the premium is mostly team-level either way, and "no plan" explains at most the ~4 pp part of the
     rc72b − F gap. The policy keys on our sets' exact identity only weakly: a Smogon re-draw of one familiar
   bench set moves it 1.19× [1.07, 1.33] as much as re-drawing an unfamiliar one, a small real premium under the
   registered 1.5× bar (bench mons only; plan memorisation keyed on the battle's course is not ruled out). Erasing
   all six mons' identity embeddings costs familiar and unfamiliar teams alike (1.07 [0.91, 1.25]). Lever N2 is
   dropped. [MEASURED · CPU, P\* vs P\* rows, one checkpoint · PREREG `98bcb1146`, `fd4160d76`;
   `measurements/n2_identity_test_2026-10-26/`]
5. **No single lever has closed goal (b); one training change shows against Kakuna (CE-3d, below), and its networks carried to 460M meet goal (b) in one regime (Z1).** Against its own control each of the others reads +1 to +3 pp with intervals
   ±3–4 pp wide: practice on 36 teams (X52) +1.3 pp on the unpractised half, UNDECIDED; a wider pool (D1) +2.10
   [−0.92, +5.11], UNDECIDED (final), at −1.61 pp in-pool; set mutation (D3, final, every game on one engine) +2.33 [−0.69, +5.35],
   UNDECIDED, at −0.45 pp in-pool; the belief prior mix ±1.50, NOT DETECTED; plain training FLAT. [Kakuna · `42bb0858d`,
   `eb99ab362`, D3's look-2 record, `f299a7243`, `71c76dfbb`, `204204bbf`] Breadth at 10⁴ procedural teams (N1-P) reads NULL
   (final): F +0.55 [−1.26, +2.36] at −3.28 pp in-pool; a long union continuation (X63 Stage A, +100M at share 0.8 on 17,876 teams) reads NOT PURSUED, F −0.69 [−3.75, +2.37]; human 1300+ data teaches less than our own self-play data, closing nothing (X59-S, item 13); human-built ladder teams in half the pool (X60-T, final) read NO-TRANSFER: F −0.23 [−1.95, +1.49] at −2.12 pp in-pool, with the corpus's own teams +1.69 pp in-house (§3.1); from scratch, procedural teams in half the pool are behind the pool arms in-house at 50M (BOUNDARY-1: HF −5.18 pp [−8.35, −2.01], 90 %; stopped at 50M and never read at 100M; forum72, the one unfamiliar panel those arms did not train on, −2.40 pp [−5.62, +0.83]; against Kakuna on forum72 at 50M −1.13 pp [−4.02, +1.76], 90 %, `LEVEL-POINT-DOWN`, and width 256 at 100M on U −0.52 pp [−3.90, +2.87], the same label, so neither factor is forked (Z3); §4.17); growing the network at the plateau gives no in-house gain (depth X47 and FFN width N4 on the toy, per-kind experts X48 in production: §4.13, §4.14); a quarter of the entropy bonus beats its siblings in-house (X67, +1.97 pp [+1.35, +2.59] head to head, §4.15) and against Kakuna on F and H reads +1.75 pp [−0.12, +3.63] (90 %), UNCONFIRMED, in a read that sees a +2 pp gain only about half the time; replacing the bonus with a pull toward a trailing copy of the policy beats the same siblings by more (CE-3d, +3.97 pp [+3.31, +4.63], §4.16), ends sharper still, and against Kakuna reads **+2.61 pp [+0.95, +4.28]** (90 %), KAKUNA-CONFIRMED: the only lever in this item whose interval against its control excludes 0 on Kakuna, on forks whose control C0 is level there (0.5026 on F and H). It is not separated from X67 against Kakuna (+0.86 pp [−1.98, +3.71]). In-house, removing the bonus alone reaches +3.00 pp [+2.48, +3.51] over the same siblings (reported) and the anchor adds +0.73 pp [+0.22, +1.23] head to head on top (X70, `ANCHOR-ADDS`, with the two arms' entropy and learning rate both differing, so not yet "the anchor"; no Kakuna read of the ent-0 forks; §4.16). None of the three sharper finals is shown easier to exploit: a fresh 5M best responder gains no more against X67's, the swap's or the ent-0 arm's final than against C0's (X71, all three `NOT-MORE-BY-BAR`, the extra bounded below +5 pp; §4.16). Carried on 4 × 20M to 380M (X72, every round a GAIN in-house), the swap networks beat C0's eight finals against Kakuna on U, P72 included: **+3.33 pp [+1.95, +4.72]** (90 %, `plat_U` POSITIVE; 0.523 on U, the strongest in-house networks there), with the probe again `NOT-MORE-BY-BAR`. Carried four more rounds to 460M (X74, every round a GAIN in-house again), the dose itself shows against Kakuna: across six dose points from 300M to 460M the three lineages' win rate on U rises **+1.57 pp per 80M [+0.81, +2.34]** (90 %, `DOSE-PAYS`; 460M minus 300M +3.41 pp [+1.41, +5.42]), so from 300M to 460M the in-house crosses and Kakuna agree in sign on this line. On BOUNDARY-1's three from-scratch lineages the in-house checks and Kakuna do not agree: every in-house check from 60M to 350M read a gain, and across four dose points from 200M to 350M the Kakuna win rate on U is flat, **+0.04 pp per 100M [−1.11, +1.18]** (90 %, X75, `DOSE-BELOW-BAR`: less than +1.2 pp per 100M, by a thin margin; never "dose does nothing"; §4.17), so that dose line is closed on Kakuna grounds. Neither half of that dose resolves alone (X72's 80M +1.75 pp [−0.21, +3.72] on these deals, X74's own 80M +1.66 pp [−0.30, +3.62]), X74's 80M trained under an fp32 trunk that the read cannot separate from the dose, and no matched-dose control exists; the 460M finals, with the probe `NOT-MORE-BY-BAR`, are NOMINATED to the owner as the in-house baseline candidate in place of X72's (§4.16). Carried eight more rounds to 620M under an fp32 trunk (X76), the in-house crosses keep reading GAIN (four looks, +2.14, +2.10, +2.06 and +1.83 pp per 40M; the 620M finals +4.06 pp [+2.01, +6.11] over the 460M finals, 90 %) while the Kakuna slope is under the bar: the 600M and 620M finals minus the 440M and 460M finals read **+0.34 pp per 80M [−0.27, +0.94]** on U (90 %, `DOSE-BELOW-BAR`: "swap dose past 460M buys less than +1.25 pp per 80M against Kakuna on U"; never "dose does nothing", not a claim of harm, and X74's trend from 300M to 460M stands), so this dose line is closed on Kakuna grounds too, the 460M finals stay the nominated candidate, and the 620M finals are stronger in-house and not shown stronger outside (§4.16). On three from-scratch lineages already at `ent_coef` 0.0125 (Segment B's candidates), the swap is NOT-SEPARATED from their own recipe at +20M head to head (X73: "the swap adds less than +1.34 pp at +20M on these lineages", D −0.13 pp [−1.59, +1.34], 90 %, with the forks spreading twice the registered floor and the sign split by parent), so the swap's gains stay a P\* result and no recipe proposal follows (§4.16). None of these contrasts is a goal-(b) read (contrasts with a control or a trend across doses, three lineages of one parent, one opponent). The level read of the 460M finals is (Z1, 2026-12-20, blind, at fresh deals): **52.36 % [50.54, 54.18]** on U (95 %, files fixed, clustered on teams; `GOAL-B-MET-IN-REGIME`, narrowly: P72 alone SPANS-HALF), 63.69 % on home72, and +3.64 pp [+1.67, +5.61] over P\* on the same deals on U (§4.16); H-CTX says the breadth that matters is breadth of TEAMS (item 4). The plan after them is §6.
6. **The belief stack memorises the pool, but that is not where games are lost.** On unfamiliar opponents 63–85 %
   of the hidden slots hold the wrong species guess, yet mixing in the Smogon prior (λ = 0.25: U +1.50 pp [−2.74,
   +5.74]) or using the prior alone (λ = 1: −1.50 [−5.47, +2.47]) moves Kakuna games by nothing detectable at ±5 pp.
   The nominated finals show the same on people's games: their move belief is below the plain usage prior there, and even
   on our own teams it hardly knows which moves go together (§4.5).
   [MEASURED · calibration DESCRIPTIVE, games registered · ledger 2026-10-26 · *H3 … BANKED ON CALIBRATION*, *THE
   BELIEF PRIOR MIX* (both λ); 2026-12-25 · SET-BELIEF]
7. **Kakuna is the right opponent.** Metamon's ensemble PastaMittens is not stronger for us (U −0.25 pp [−4.23,
   +3.73]), and P\* beats all three of Metamon's human-only models (0.666 / 0.631 / 0.790 on U). Foul Play has never
   played P\*. [MEASURED · Kakuna harness · `82f273eff`, `4d8d9eef8`, `df35d1bb0`]
8. **Population levers: the headroom is there, the cheap levers do not reach it.** A fresh best responder beats
   P\* by +11.1 pp [+8.3, +13.8], saturated by 8M steps; an archive opponent pool (A1, +0.19 pp) and promotion by a sequential
   test (SPRT, −0.25 pp) are NULL in-house. Training P\* + 20M against nine banked exploiters does not measurably
   lower what a fresh responder of that family learns against the result (A3′ `NO-FALL`, +0.54 pp [−1.35, +2.44],
   90 %); the responder's raw edge on the exploiters' five teams falls 9.4 pp, all of it through the term the
   registration subtracts as team familiarity (§4.10).
   [MEASURED · in-house · `c456b6a09`, `806e50931`, `4290d652a`; ledger 2026-12-05 · *X35-A3′ ENDS `NO-FALL`*]
9. **The plateau is a treadmill, not a collapse.** About 30 % of greedy choices change per 20M steps without
   improvement, the self-play pool goes stale and the learning rate halves; no coverage, rank or dormant-unit
   collapse, and no repeat of the pre-era lineage's starvation. Holding the rate up shows no sign of lifting S (LR-F, −1.13 pp
   [−2.45, +0.18], UNDECIDED final, §4.12). [DESCRIPTIVE · one seed · `3e8a41249`; LR-F MEASURED · in-house]
10. **Leak-honest search beats P\* against the real Kakuna on unfamiliar teams; scored by our own model on the banks,
    it still does not.** S′-HONEST (2026-11-09): P\* + S′h (`r0s4_honest_inc@10`, every eligible decision from turn
    10, its worlds built from our side's information set alone) against P\* alone on 5,097 fresh paired U deals wins
    **+2.00 pp [+0.34, +3.51]** (GO-HONEST; worst-case-imputed LB +0.32), and the searched arm's U score 0.5145
    [0.5008, 0.5282] is GOAL-B-REACHED: "goal (b) met with search", in that regime only. That interval treats the
    5,100 deals as independent. By §7's rule 10 (the team is the unit) the score reads [0.494, 0.535] clustered on our
    team, [0.495, 0.534] on Kakuna's and [0.491, 0.538] on both (even on the matchup, with the teams held fixed, the LB
    is 0.4992): the 0.50 clearance is a statement about these 216 teams, not about unfamiliar teams in general. The
    GAIN is robust: its LB stays above 0 under every clustering (+0.31 pp at worst). Panels are reported, never
    decided: P72 +4.7, H +1.3, F 0.0; the gain is detected on P72 alone (H + F +0.66 [−1.39, +2.67]; P72 − F +4.6
    [+0.7, +8.6], post hoc, p ≈ 0.07 after correction). P72 is built from the same Smogon tables the search's sampler
    draws from, but the sampled worlds match the truth no better there (species hit 0.842 against 0.862 and 0.866), so
    the concentration is a caveat, not a shown artefact: the gain is not yet shown on human-built teams. The leak-inclusive S′-LIVE read +4.60 [+2.66, +6.48] on other deals; the
    unpaired, selected difference (+2.60 [+0.12, +5.07]) is reported only. On the self-referee banks the fully honest
    rollout leaf's edge is gone (it was hidden information about the opponent's team), the oracle − honest gap is flat
    to the plateau (−0.003 [−0.020, +0.015]) and the one replicating cell is nil at P\* (+0.0001): a per-decision
    estimand, never pooled with the game-level GO. [GO-HONEST (registered) · Kakuna ·
    `measurements/sprime_honest_play_2026-11-06/`, its `addendum_clustering/` REPORTED; GO-LEAKY ·
    `measurements/sprime_live_play_2026-11-01/`;
    SELF-REFEREE banks · `e7048bb1d`, `f756019d7`, `015f00e20`] Distilling S′'s leak-inclusive choices into P\* does
    not deliver them on unseen teams (X65 NOT-DELIVERED, pooled Δagree −1.26 pp [−1.40, −1.11]), and the learnability
    probe reads them unlearnable at this scale (a same-rate control target transfers, S′'s departures do not).
    [NOT-DELIVERED (registered) · offline · `measurements/x65_exit0_2026-11-05/`; DESCRIPTIVE ·
    `measurements/x65_learnability_probe_2026-11-06/`] Distilling the HONEST search's choices at the probe's stronger
    recipe does not deliver them either (X66 NOT-DELIVERED, pooled Δagree −7.05 pp [−7.31, −6.78]); by its
    registration that is no evidence about network size, because the labels are noisy (a third of S′h's departures
    reproduce under another key) and the game gain behind them is one panel's.
    [NOT-DELIVERED (registered) · offline · `measurements/x66_exit0h_2026-11-09/`]
11. **Hidden information is a search lever, not a policy lever.** Telling the network the opponent's hidden facts
    for 3M steps buys nothing (moves −0.38 pp [−1.86, +1.10]) and makes it depend on them; perfect species knowledge
    buys ≈ +2.4 pp, within floor. [NULL · PROVISIONAL at 15M · `ffd2280ee`, `c344ccd1a`]
12. **The architecture is settled for now.** The end state (static per-mon tokens with the recovery and fact
    levers) passed its closing test (+0.60 pp, 90 % [−0.72, +1.92]); the bf16 (16-bit "bfloat") trunk passed its A/B (+1.06 pp, 90 %
    [−1.19, +3.31]) and trains 22.5 % faster. A small entity-and-attention toy beats production at equal wall clock
    at 15M (+6.5 pp), but at the plateaus P\* is ahead of the toy's T\* against Kakuna. Retiring the flat policy
    tower for a trunk readout, from scratch, is not ahead at 50M (Q6-N: −0.68 pp, 90 % [−3.74, +2.39]) and stopped
    there, which is not "no effect" (§4.17). **A plain transformer without our hand-built physics, relations, beliefs and priors, from scratch to 100M steps, is
    behind ours at equal GPU hours in-house, −5.60 pp, 90 % [−8.68, −2.52], the gap per game shrinking (PLAIN-1, §4.17). The deficit belongs to the specialised bundle, including the
    information in `h` and `r`; never to the physics or to the priors alone.** [PASS ×2 · `748f90e6f`, `89d258af6`, `38d767462`, `3010c81ba`;
    STOPPED-AT-50M · ledger 2026-11-24; `BEHIND-CLOSING` · ledger 2026-12-28]
13. **Human data carries signal, but at matched volume it teaches our network less than our own self-play data.**
    Our intent head predicts human opponents 0.253 nats worse than our own snapshots, and a human opponent model learns
    humans (0.582 nats better than P\*) but does not help search. In X59-S, fresh students of our architecture taught by
    1300+ ladder players' games and choices play unfamiliar teams **7.28 pp [4.28, 10.29] worse** against Kakuna than
    students taught by P\*'s own games and choices (SELF-PLAY-DATA-BETTER; the in-house meter −9.06), and human labels
    lose to P\*'s on the same human states by 4.50 pp (OWN-LABELS-BETTER): H-BC is dropped. It closes nothing: restricting
    labels to the human's support costs 2.85 pp [0.14, 5.56]. Human TEAMS in the pool are a separate lever, read
    NO-TRANSFER at the plateau (X60-T, §3.1). [SIGNIFICANT · Kakuna and
    in-house · X59-S record 2026-10-30; `f8d58205c`, `92af1f121`, `73428c077`]

---

## 1. The mission, the goals and the era

**The mission.** A Generation 3 OverUsed (gen3 OU) generalist that keeps improving: not a specialist, and not a search-first agent: the trained network is the product and the yardstick for every training lever, and one-ply, leak-honest search at play time (only our action branched at the root, the network on both sides of every playout, inside the ladder's turn timer) is a separately measured layer on top of it, never a substitute for improving the network, while making the network a better driver of that search (its beliefs about the opponent's hidden team, a value that ranks the leaves) counts as improving the network. The owner's
permanent side constraint is that it must be able to play the public ladder; no ladder campaign runs without the
owner's approval (`designs/endstate/design_ladder_campaign.md`).

**The current goals (owner, 2026-10-17), in order**, each with its status in STATUS §1:
1. the strongest baseline (P\*, at its plateau);
2. beat Metamon: (a) on our teams (MET), (b) on unfamiliar teams (MET BY A NETWORK ALONE in one regime: X74's nominated
   finals, Z1 `GOAL-B-MET-IN-REGIME`, 52.36 % [50.54, 54.18], §4.16; with search on P\* met as registered in S′-HONEST's
   regime and not established once clustered on teams; P\* alone NOT MET; the programme's focus);
3. know where we are (mapped: the piloting deficit, §3.1);
4. AlphaStar-style improvement: league, prioritised fictitious self-play (PFSP), exploiters (§4.10–§4.11);
5. what search needs, read as a trajectory across checkpoints (§4.7);
6. which collapse we see, and a source of counterfactuals (§4.4).

The plan for goal (b) is `designs/endstate/design_beat_metamon_path.md`; D3 has missed (UNDECIDED, final) and human
1300+ labels are no route (X59-S: SELF-PLAY-DATA-BETTER and OWN-LABELS-BETTER, closing nothing); human ladder teams in the pool have missed (X60-T NO-TRANSFER, final); N1-P has missed (NULL, final) and X63 stopped at Stage A (NOT PURSUED), so the fallback is `designs/endstate/strategy_if_levers_null_2026-10-26.md`.

**The Rustboro era.** It starts with the X5 belief A/B and X26 (2026-10-03): the fixed bots and the Rustboro anchor
base, the Rust environment core, the END STATE architecture (adopted 2026-10-12, §4.6b) and the bf16 trunk (§4.6c).
Pre-era runs are history and never comparators: their inputs carried garbage-in-garbage-out (GIGO) defects fixed
since, and their environment, opponent regime and team curriculum differ (§2).

**The runs that matter.** Cite each by its NAMED BASELINE (`designs/baselines.json`, resolved through
`agents.training.baselines`; change one only with `python -m main.baselines set … --reason`).

| run | baseline name | what it is |
|---|---|---|
| `rb_x26_s2601` @ 280,000,170 (**P\***) | `pstar_plateau` | the strongest checkpoint; every X35 lever forks from it and every goal read quotes it |
| `rb_es_end2_s2005` | `production` | the production ARCHITECTURE surface: the end state, 15M |
| `rb_es_end2_s200{1,2,3,6,7}` | `outside_es_end2_s…` | the Tier-2 outside panel's members (`designs/endstate/design_evaluation.md` §8.2) |
| X26 @ 380M → `rb_x26c_s2601` @ 480M | — | the continuation that read FLAT (TL;DR 1) |
| X34 @ 290M (**T\***) | — | the entity toy's plateau (§4.9) |

---

## 2. Pre-era lessons that still guide us

Measured before Rustboro on inputs with since-fixed GIGO: directions, never levels. Detail in the cited ledger
entries.

- **A plain continuation is the control.** The pre-era flywheel's one "gift" (v8, +69 anchored Elo) was its parent
  still learning: a plain continuation gained +3.45 pp against the full fold recipe's +4.56 (difference −1.11
  [−3.12, +0.91], EQUIVALENCE SUPPORTED). Hence C0 in every fork read. [ledger 2026-09-06 · *CELL 2*]
- **Exploiters learn counterplay to one target, not skill.** A teacher that beat its parent 0.657 head-to-head was
  level with it on its own teams against a third party, and distilling exploiters robbed off-slice. A head-to-head
  number and a third-party number are different measurements. [ledger 2026-09-21 · *NONE OF THE THREE 5-TEAM
  TEACHERS IS ADMITTED*]
- **In-house meters rank arms, but their pp are not external pp**: a +15.5 pp in-house gain was ≈ +3 pp against an
  outside model. Rustboro shows the same split (TL;DR 3). [ledger 2026-09-20 · *THE CONTINUATION'S +15.50 pp DOES NOT
  APPEAR EXTERNALLY*]
- **One arm is not a result**: of three replicates of a real effect, one cleared zero alone. [ledger 2026-09-05 ·
  *P1*]
- **Learned value heads hit a ceiling as search leaves** (twelve heads at 0.567–0.578 pairwise accuracy; a few
  rollouts beat them). The leaf is bound by information and representation, not by the learner (§4.7). [ledger
  2026-09-19 · *THE LEAF CEILING*]
- **A V-bootstrapped one-ply Q̂ is used only as a lookahead or a diagnostic**, never as a training target (owner
  ruling 2026-09-30, `designs/endstate/design_q_head.md` §5.0, `006156b7`): the critic is blind to the moves the
  policy starves.
- **Learned belief heads memorise a closed pool** (first seen 2026-09-24; re-measured on P\*, §3.1).

---

## 3. Strength against outside opponents

### 3.1 The head-to-head: P\* against Kakuna and Metamon

**Goal (a), and the plateau read (X51).** P\* vs Kakuna, 400 games a panel, the X26 reads' own harness `63f97a57`,
paired seeds: **home72 0.598 [0.549, 0.644]**, MET. Unfamiliar: H 0.497, F 0.530, P72 0.433; **U 0.487 [0.459,
0.515]**, NOT MET, ≈ 4.3 pp short. P\* − X26 @161M on U is +3.0 pp [−1.0, +7.0], not detected; the familiarity
premium stays ≈ 11 pp. Kakuna's checkpoint 28 is not stronger than 34 (0.515 against it), so 34 stays the
opponent. [MEASURED · PROVISIONAL · `3010c81ba`; ledger 2026-10-21 · *X51 PLATEAU vs KAKUNA*;
`measurements/x51_plateau_vs_kakuna_2026-10-20/`]

**The panels are honest.** H can be in Kakuna's data only as its one source replay. Ladder near-copies (≥ 4
shared sets): H 4.2 %, a random ladder team 8.9 %, F 14 %, P72 0 %, home72 47 %. Without H, P\* reads 0.481
[0.447, 0.516], and X51, X26c and D1 keep their verdicts on every subset. Open: whether Kakuna's self-play saw near
copies of H (assumption A-K). [DESCRIPTIVE · `4f555e577`; ledger 2026-10-26 · *GOAL (b)'S PANELS ARE NOT SHOWN
KAKUNA-FAMILIAR*] Metamon's `competitive` set is NOT unfamiliar: 19 of its 20 teams are copies of pool teams;
every read reports its panel's overlap with the pool (`gen3_team_overlap_v1`). [ledger 2026-10-18 · *THE AWAY SET
IS NOT HELD OUT*]

**What the deficit is (X26 @161M, 2026-10-18 / 19; PROVISIONAL, preregistered).**
- **Piloting, not facing (X37a stage 1).** When X26 brings home72 and Kakuna brings H teams, X26 wins in every
  species stratum (the ladder-weighted headline L = 0.630 [0.573, 0.686]); when X26 PILOTS the H teams it reads
  0.380 [0.334, 0.428]. Corrected by a Kakuna-vs-Kakuna cell for team strength, piloting costs **+0.123 [+0.039,
  +0.206]** and facing +0.017 [−0.062, +0.095] (their difference +0.106 [−0.009, +0.221]: H-PILOT UNDECIDED, 0.9 pp
  short of SUPPORTED); X26 pilots off-meta (FAR-core) teams 0.199 [0.017, 0.385] worse
  than sample-core ones. The correction rests on assumption A-K (Kakuna's own familiarity is symmetric),
  UNVERIFIED. [`8b43eb44a`; ledger 2026-10-18 · *X37a STAGE 1*]
- **Unseen by us, not a different population (X37a stage 2).** Forum72 0.470 and P72 0.453 drop as far as H
  (0.448, Hidden Power repaired) from home72's 0.575. [`71270538b`; ledger 2026-10-18 · *X37a STAGE 2*]
- **Not weak teams (TSR).** Rated by one pilot on both sides, replay teams are ≈ 70 Elo below forum teams, but
  matched on strength the piloting gap stays (+0.28 [+0.12, +0.44] per team). [`82858f433`; ledger 2026-10-19 ·
  *TEAM STRENGTH*]
- **Invisible in-house (X37b).** Against X26 @25M, P\*'s edge is +18.8 pp on home72 and +14.8 pp [+11.6, +17.9]
  on unseen teams; the shortfall (+4.0 [−0.7, +8.4]) is not detected. So in-house meters cannot steer goal (b);
  only Kakuna games can. [`fd005a6a4`; ledger 2026-10-19 · *X37b TRANSFER*]

**Where it is lost (the piloting-gap forensics, 2026-10-26).** [DESCRIPTIVE, post hoc · X51's 1,600 banked games,
replicated on the 1,600 PastaMittens twins · `c758fcb82`; `measurements/piloting_gap_forensics_2026-10-26/`]
- **Not the opening.** Through turn 10 the material state carries none of the 11.2 pp gap (−0.4 pp [−2.6, +1.3]).
  From LEVEL material at turn 10 (≈ 3 games in 4) P\* wins 0.609 on home72 and 0.501 on U (+10.8 pp [+4.8, +17.0]);
  the state carries 2 pp of the gap by turn 20 and 8 by turn 40.
- **Not the kind of decision.** The mix of attacks, switches, setup, status, hazards and Explosions shifts alike
  for both pilots (each pilot-specific shift ≤ ±1 pp).
- **Team against set: NOT separated.** P\*'s mons out-kill Kakuna's by +0.081 per entry on home72 and −0.028 on U.
  Restricted to sets in our pool on both sides the drop is **+0.093 [+0.004, +0.176]**. But KOs per entry restate
  the result (the winner KOs all six): within won and lost games the drop is −0.011 and −0.027. The comparison that
  holds the result fixed (seen against unseen sets on the same U team, Kakuna-controlled) reads −0.007 [−0.093,
  +0.070], which neither account is excluded by. So neither "the team, not the set" nor "set novelty is a third"
  is measured, and nothing here bounds D3. [review `measurements/h_mid_value_test_2026-10-26/REVIEW.md` B1, M3]
- **Team against set: separated by intervention (H-CTX, registered, 2026-10-27): not the set.** P\* vs Kakuna on rc72b
  (72 new sixes of verbatim pool sets, ≤ 2 shared with any pool or corpus team), home72 and F, interleaved on ONE
  engine: home72 **0.615 [0.581, 0.648]**, F **0.540 [0.505, 0.574]**, rc72b **0.514 [0.486, 0.542]** (800 / 800 /
  1,200 games). Premium +7.5 pp [+2.9, +12.1]; rc72b − F −2.6 pp [−7.2, +2.0]; rc72b − home72 **−10.1 pp [−14.2,
  −6.0]** (unit bootstrap). Familiar sets in unfamiliar combinations play like unfamiliar teams: the sets keep at
  most about a fifth of the premium (R − 0.25 P −4.5 pp [−8.5, −0.5]; 0.25 against X51's U, across engines), so
  set-level breadth (D3) works the smaller channel.
  - **What the six carries is open.** rc72b's sixes are less coherent than both controls (Smogon teammate lift
    −0.005 against home72 +0.20 and F +0.14; pool species-pair PMI −0.22 against +0.08 and +0.05). Three accounts
    fit: memorised pool sixes, core (pair) knowledge that F keeps and rc72b breaks, or a recombined six with no plan.
  - **P\*'s edge barely moves with coherence** across rc72b's thirds (0.50 / 0.51 / 0.53). The most coherent third
    sits at F's level, which leans against "no plan" alone, but the read is underpowered.
  - **A-K, measured (registered, 2026-10-28):** Kakuna on BOTH sides, rc72b against home72 + F teams, scores
    **0.459 [0.428, 0.493]** (1,080 games, one engine). Class UNDECIDED, detected weaker by about 4 pp (−28 Elo).
    - Kakuna finds home72 and F equal opponents.
    - The deficit is flat across rc72b's coherence thirds (lift 0.459 / 0.458 / 0.461), so "no plan" is not what
      the coherence metrics track.
    - P\*'s banked per-team edge does not move with PMI once team strength is held fixed (partial r ≈ 0; direction
      only, reliability ≈ 0.33): no sign of (b) or (c) inside the panel.
    - **POST HOC, across engines:** if the 4 pp weakness transferred fully into P\*'s symmetric score, the recovered
      share would be 0.21 [−0.88, +0.88], an UNDECIDED reading. Under first-order cancellation it is the registered
      −0.34.
    - (a) against (b) needs the rc72c core-preserving panel (predictions registered).
    [`measurements/hctx_kk_2026-10-27/README.md`]
  [MEASURED · one checkpoint, one draw · PREREG `b044d214b` + Amendments `aaf7ced86`, `905c29f5b`; record
  `measurements/hctx_rc72_2026-10-26/read_am2/record.json`; review `measurements/hctx_rc72_2026-10-26/REVIEW.md`]
- Facing stays minor: Kakuna's unseen-set and rare-species mons do not out-kill its familiar ones.
- **The critic does not see the deficit (H-MID, registered, 2026-10-26).** [MEASURED · forward passes on the same
  1,600 X51 games, replayed exactly (79,799 / 79,799 greedy choices reproduced) · PREREG `2dd522785`, `f200258f6`;
  `measurements/h_mid_value_test_2026-10-26/`] From level states at turn 10, P\*'s V is 0.557 on home72 and 0.525 on
  U (G_V +0.033 [+0.010, +0.059]), against outcomes 0.609 / 0.501. Δbias **+0.076 [+0.016, +0.139]**: the verdict is
  **CRITIC-MISCALIBRATED-ON-U**. At equal V P\* wins **+0.086 [+0.023, +0.151]** more on home72; where V ≥ 0.6 it
  converts 0.756 vs 0.650. V's set gap is already there at turn 1 (+0.035) and does not grow; it does not revise U
  positions down by turn 20. That gap is a turn-1 team prior, mostly P72's (G_V +0.063 on P72, +0.016 / +0.018 on
  H / F) and not ordered by set familiarity, so V's in-game view sees none of the gap (review M2). It ranks positions equally well on both sets (AUC 0.663 vs 0.667), so the miss is in
  its LEVEL, not its ordering, and Brier barely moves (+0.004, the forensics' ΔBrier ≥ 0.02 prediction MISSES). In
  absolute terms V is under-confident on home72 (−5.2 pp) and about calibrated on U; the registered rule reads only
  the difference. PastaMittens points the same way, INCONCLUSIVE (Δbias +0.033 [−0.027, +0.098]). Reading: V's
  level does not carry the premium, but a self-play critic cannot learn an opponent-relative premium (it cancels when
  both pilots are P\*), so this does NOT show the critic shares the policy's memorisation, nor that value breadth is
  a lever (review M1). Whether search on V has headroom on U is NOT settled by this read (S-U's question).

**The levers, each against its own control (Kakuna, U unless stated).**
- **Practice (X52, 2026-10-23).** P\* + 5M piloting only 36 forum teams: practised half +3.2 pp [−0.2, +6.8],
  unpractised half +1.3 pp [−3.5, +6.1]; UNDECIDED. Exposure is worth at most a few pp per team at this dose.
  [`42bb0858d`; ledger 2026-10-23 · *X52 PRACTICE CEILING*]
- **A wider pool (D1, final, 2026-10-24).** Half of each side's teams from 1,981 forum teams: **+2.10 pp [−0.92,
  +5.11]**, UNDECIDED; the gain sits on the forum panel (F +4.0, H +2.1, P72 +0.1); in-house S **−1.61 pp [−2.90,
  −0.32]**, a real in-pool cost. [`eb99ab362`; ledger 2026-10-24 · *X35 D1 LOOK 2*]
- **Plain training (X26c, 2026-10-25).** 380M → 480M: U 0.4875 vs P\* 0.4867, **+0.08 pp [−3.90, +4.06]**, FLAT;
  in-house S −0.01; the 290–380M drift (+2.05 pp / 100M) did not continue. Kakuna-cell play is deterministic per
  (model, seed, ENGINE): P\* re-played on E1 reproduced X51 (E0) on 1,200 / 1,200 games. Across an engine that changed
  what our side observes, OUR policy diverges in about 1 % of games, Kakuna never first
  (`measurements/kakuna_determinism_2026-10-27/`). [`204204bbf`; ledger 2026-10-25 · *X26c
  CONTINUATION vs KAKUNA*]
- **Set mutation (D3 / X41), FINAL (look 2, 2026-10-28): UNDECIDED.** 30 % of each side's teams come from 2,876
  variants of our 719 pool teams, with 1–2 mons' sets redrawn from Smogon.
  - **On Kakuna's three unfamiliar panels, five seeds a side: +2.33 pp [−0.69, +5.35].** D3 0.494 vs C0 0.471. Per seed
    +2.1 / −3.1 / +4.3 / +2.1 / +6.2, so 4 of 5 are positive. Every panel reads positive: H +3.7, P72 +2.1, F +1.1.
  - **In-house −0.45 pp [−1.16, +0.25], NON-INFERIOR.**
  - **Every game ran on ONE engine, E1** (the arms' training engine), at a play pin carrying E1's game code (PREREG
    AM-D3-L2). An identity check replayed 80 / 80 banked games choice by choice, and the guard 140 / 140. That
    removes look 1's engine-mix caveat.
  - **Look 1 was not moved by the engine.** Its D3 games re-played on E1 differ from E2 in 9 of 1,260 games (net −2
    wins), and look 1 recomputed on E1 reads +1.11 [−2.79, +5.00], still CONTINUE.
  - **The read is TERMINAL.** NULL was unreachable at this size. As a bound, the effect lies in [−0.7, +5.3] pp: a
    loss is excluded, and a gain of up to ≈ 5 pp is not.
  [MEASURED · Kakuna + in-house · `measurements/x41_d3_setmut_2026-10-25/read/README_look2.md`; ledger 2026-10-28 ·
  *X41 D3 LOOK 2*]
- **The belief prior mix (2026-10-26).** P\*'s learned belief deltas are confidently wrong off the pool: 63–85 % of
  an unfamiliar team's hidden slots hold the wrong species (24–29 % on a familiar one), and the true species'
  log-presence is −4.6 to −10.0 against the prior's −2.0 to −3.2 (calibration, 48 games a panel). Our own unseen
  sets are encoded compositionally and are not the problem. In games: **λ = 0.25 (a quarter-weight prior mix) +1.50
  pp [−2.74, +5.74]; λ = 1 (prior only) −1.50 pp [−5.47, +2.47]**, both NOT DETECTED; H3 (the belief-memorisation
  hypothesis) is not killed: its interval is too wide. The memorisation is real and invisible in Kakuna games at ±5 pp; the belief-anchoring levers have no
  game-level case. [`f299a7243`, `71c76dfbb`; ledger 2026-10-26 · *H3 … BANKED ON CALIBRATION*, *THE BELIEF PRIOR
  MIX* ×2; `measurements/belief_prior_mix_2026-10-26/`; `../model/generalisation_review_2026-10-26.md`]
- **The off-pool belief baseline (2026-11-09, REPORTED).** Team-clustered and against each checkpoint's own Smogon
  prior, the true unseen species' log-presence is **P\* −3.00 [−4.23, −1.86] on H, −3.97 [−5.34, −2.79] on F, −7.66
  [−8.84, −6.51] on P72** (nats, belief − prior; +1.22 in the pool), and a pool-only continuation keeps it. Broad
  teams in the loop bring it to the prior with the head unchanged: N1-P +0.04 / −0.07 / −0.13, X60-T −0.05 / −0.29 /
  −0.84. A 0.25 prior floor on P\* stays WORSE (−0.17 / −0.30 / −0.79). No arm beats the prior off the pool, and the
  unshown-move leg is WORSE than its prior for every arm on H and P72 (its cause: the next bullet). Every belief leg is already
  prior + a zero-initialised residual, so the off-pool defect is the label population: no head reshape for
  BOUNDARY-1 (`../endstate/design_offpool_belief.md`). The head has a second gap, on the pool too: it hardly reacts to
  which move was shown (§4.5). Still no strength claim: the two game reads above are NOT
  DETECTED. [MEASURED · DESCRIPTIVE · `python -m main.offpool_belief`; ledger 2026-11-09 · *OFF-POOL BELIEF
  BASELINE*; `measurements/offpool_belief_baseline_2026-11-09/`]
- **The move leg's deficit is an over-confident species × move table, not the pool's movesets (2026-11-10,
  REPORTED).** On the full Bernoulli log-likelihood over a mon's candidate moves (a proper score, the meter's
  `moves_ll`; its `moves_logp` scores only the true moves and is blind to a raised move that is not there) P\* is **+0.39 in the
  pool and −1.83 / −0.61 / −2.21 nats a unit below its prior on H / F / P72**. 83 % of the head's residual is a fixed
  (species, move) offset; the pool's own per-species move frequencies would score +1.22 / +0.06 / +0.19 / −0.40, so a
  memoriser of the pool would sit at the prior on H and F; and the residual is over-confident against its own
  labels where it trained (best scale 0.5 in the pool; the label loss's descent shrinks it on 8 of 8 batches). Two
  measured gradients hold it up: the losses that read the head's published posterior (≈ 350 times the label's
  gradient, unrelated in direction; X68's fine-tune drove the leg 9 to 12 nats below the prior through this route
  alone) and the move latent loss's variance hinge. Which one holds production's table is NOT shown: no full-tier
  training contrast exists. The lever `--belief-grad-mode move_label_only` (off by default) cuts the first for the
  move head alone; its light screen X69 read DROP on 2026-11-11 (ledger 2026-11-11 SCREEN; screen evidence, never a
  claim), so the lever stays off and is closed at the P\* + 20M dose. No strength claim. [MEASURED · DESCRIPTIVE; ledger 2026-11-10 · *MOVE-LEG DIAGNOSIS*;
  `measurements/move_leg_offpool_2026-11-10/`; `../endstate/design_offpool_belief.md` §8]
- **Breadth at 10⁴ teams (N1-P / X61P) at the plateau: NULL (final), at a resolved in-pool cost.** Every system
  that generalises across teams trained on 10⁴–10⁵ of them; every breadth test here ran at 10³. A fork of P\* with half
  its teams from 12,000 procedural teams (`n1_proc_v1`), 5 seeds, read on F alone by D1's rule against C0 on one
  engine (E3): **F +0.55 pp [−1.26, +2.36]** (N1-P 0.509 vs C0 0.504, 6,000 games per arm; seeds +1.0 / −0.25 / +1.5 /
  +1.0 / −0.5; the guess was +1.5), inside ±3 pp, so NULL; **in-house S on home72 −3.28 pp [−4.14, −2.43]**, twice
  D1's −1.61 at the same 0.5 share. H and P72 overlap the corpus and are reported only: H +4.14 [−1.08, +9.34], P72
  +2.86, U +2.52 [−0.02, +5.05], without H +1.70 [−1.06, +4.47], **Δ_H − Δ_F +3.59** (descriptive: the gain sits on
  the generator-adjacent panel, the "learned the generator's sets" reading, not on human-built F). It rules out "N1 at
  the plateau" (share 0.5, 20M) beyond ±3 pp only, not N1 from step 0 (the plasticity confound), the toy screen or a
  human-derived corpus; X53-N1 is not triggered. [Kakuna · ledger 2026-10-30 · *X61P N1-P LOOK 2*;
  `measurements/x61p_n1_production_2026-10-26/read_look2/`; look 1: `read/`]
- **Human-built ladder teams in the pool (X60-T / H-TEAMS) at the plateau: NO-TRANSFER (final).** A fork of P\*
  with half of each side's teams from 2,295 teams human ladder players built (`hr_spec_v1.r3`: ≥ 1500 seats whose
  six mons were all revealed in the replay, 39 % winners), 8 seeds, + 20M, against C0's eight on one engine (E3). On F against Kakuna: **−0.23 pp
  [−1.95, +1.49]** (X60-T 0.511 vs C0 0.513, 9,600 games an arm; 4 of 8 seeds positive; the guess was +1.5), inside
  ±3 pp. In-house (S against the frozen reference pool): the positive control, 72 of the corpus's own teams, **+1.69
  pp [+1.08, +2.30]** (8 of 8 seeds), so the lever was delivered; F **−0.34 pp [−1.14, +0.46]**, no gain; home72
  **−2.12 pp [−2.99, −1.25]** (8 of 8 seeds negative; D1 −1.61 and N1-P −3.28 at the same share). It moved what it
  trained on and not unfamiliar human-built teams on either meter. Against the forum-team lever D1 on H + F at five
  seeds each: +0.60 pp [−1.58, +2.78], no difference at 3 pp, with source and outcome selection confounded. Reported
  only, on panels adjacent to the corpus, at 140 games a final and with no seed term: H +2.77 [−1.36, +6.88], P72
  +5.80 [+1.66, +9.92], home72 against Kakuna +2.41 [−1.70, +6.51], **Δ_H − Δ_F +3.00**, the same shape as N1-P's.
  It stops this lever for this six-seen, loser-enriched slice at the plateau only: not human teams from step 0, not
  a winners' or higher-rated slice, not human replays as behaviour data. [Kakuna and in-house · ledger 2026-11-11 ·
  *X60-T / H-TEAMS look 2 (FINAL)*; `measurements/x60t_h_teams_2026-11-06/read_look2/`; look 1: `read/`]
- **New sixes of familiar sets on the swap line (G3 SIXES) at 460M: NOT-AHEAD on the in-house gate; Kakuna not
  played.** Three forks of X74's round-4 finals, + 20M with half of each side's teams from the 12,000 recombined
  sixes `x62_recomb_v1`, against X76's round-1 finals (the same parents, seeds and target with no team mix), paired
  by parent. On G1's fixed-reference cross on U (seven frozen references, F, H and P72, 126,000 games): **+0.14 pp
  [−0.65, +0.94]** (90 %; pairs −0.69, +0.57, +0.56; the registered floor on the variance ran), `NOT-SEPARATED`,
  so by registration no Kakuna game. Reported: by panel F −0.30, H +0.03, P72 +0.70; on pool teams −0.64 pp
  [−1.64, +0.36], all three pairs negative. It closes team breadth in FORK form on this line, as on P\*; it is
  not "the corpus does nothing" (the gate mostly cannot see an in-house lead under about +0.8 pp, roughly +0.4
  Kakuna pp at G1's slope), and it leaves G1's proxy untested out of sample. One corpus, one share, one dose,
  three lineages of one ancestor. [in-house · ledger 2026-12-21 · *G3 SIXES ENDS*;
  `measurements/g3_sixes_2026-12-20/record/`]
- **Sharper self-play opponents on the swap line (H1 OPP-T) at 460M: NOT-AHEAD on the in-house gate, no lead or cost
  detected; Kakuna not played.** Three forks of X74's round-4 finals, + 20M with the pool opponents sampling at temperature
  0.5 (off-best moves about halved, 14.2 % to 7.5 %, on the parents' banked decisions), against X76's round-1 finals (the same parents, seeds, target
  and pin at 1.0), paired by parent, on G1's fixed-reference cross on U (126,000 games, schedule seed 1): **+0.01 pp
  [−0.78, +0.80]** (90 %; pairs −0.16, +0.72, −0.52; the floor on the variance ran), `NOT-SEPARATED`. Reported: by panel F
  +0.40, H −0.38, P72 +0.02; on pool teams −0.44 pp [−1.45, +0.57]. It closes sharpness in FORK form on this line from the
  data side, as the swap's plateau did from the regulariser's; it is not "opponent temperature does nothing" (the gate
  mostly cannot see an in-house lead under about +0.8 pp), and it says nothing about a diffuse policy or a run from step 0.
  One temperature, one dose, three lineages of one ancestor. [in-house · ledger 2026-12-24 · *H1 OPP-T ENDS*;
  `measurements/h1_opp_t_2026-12-21/record/`]
- **Averaging a swap lineage's last three 10M checkpoints (AVG) at 460M: NOT-SEPARATED on the in-house cross.** The mean of
  each lineage's 440M, 450M and 460M weights against its 460M final on G1's fixed-reference cross on U (126,000 games, nothing
  trained): **+0.52 pp [−0.28, +1.33]** (90 %; pairs +0.54, +1.36, −0.33; they spread more than game noise explains). A
  gain is neither shown nor excluded; a loss of more than about 0.3 pp is excluded at this level. The point is over the
  registered +0.3 bar, so COOL (step size, tested by training) is licensed, weakly: one lineage carries it. It says nothing
  against Kakuna. [in-house · ledger 2026-12-22 · *AVG reads `NOT-SEPARATED`*; `measurements/avg_2026-12-22/record/`]
- **Letting the learning rate decay to near zero on the swap line (COOL) at 460M: ahead in-house, NOT resolved against
  Kakuna.** Three forks of X74's round-4 finals, + 20M under a cosine from 6.98e-5 to 1e-6, against X76's round-1 finals (the
  same parents, seeds, target and pin under the KL controller), paired by parent. On G1's fixed-reference cross on U
  (126,000 games, schedule seed 2): **+1.53 pp [+0.73, +2.32]** (90 %; pairs +1.95, +1.35, +1.27), `AHEAD`, the only one
  of the three levers gated on this line (G3, H1, COOL) to be so. Against Kakuna (19,200 games): **U +1.63 pp [−0.76, +4.01], SPANS-ZERO**; home72
  +2.75 [−1.26, +6.76], SPANS-ZERO; the net ≥ 0 by its point. Label `CANDIDATE (U NOT RESOLVED)`: not a Kakuna gain and never
  quoted as one, and not "no effect" (the read calls a true +2 pp positive about 0.43 of the time). It is not "a cosine
  beats the controller": one schedule, three lineages of one ancestor, and a constant lower rate was not tried. The gate's
  prediction for Kakuna ([+0.21, +1.68] pp) is not contradicted, a one-sided and weak test. Nothing is adopted.
  [in-house and Kakuna · ledger 2026-12-25 and 2026-12-28 · *COOL ENDS*; `measurements/cool_2026-12-22/record/`]
- **A network 2.4 times the finals' size, distilled from them and trained on (GROW-1), is BEHIND the finals' own continuation in-house.** Three students
  (256 wide, 6.26M parameters), each fitted online to one final for 13M steps, then 40M steps of PPO, against X76's 510M files at equal GPU hours on G1's
  fixed-reference cross on U (252,000 games, schedule seed 6): **−2.02 pp [−2.82, −1.22]** (90 %; pairs −1.71, −1.83, −2.53), gate B `NOT-AHEAD` with `BEHIND`.
  Reported on the same deals: −1.86 pp against their own teachers, −2.97 against COOL's finals. It says this ROUTE lost. **It does not say that size does not pay:**
  the arms differ in size and in the route, and no same-size student was trained. No reason is known. [in-house · ledger 2027-01-01 · *GROW-1 stage B*; `measurements/grow1_stage_b_2027-01-01/record/`]
- **The distillation itself lost nothing this meter can see (GROW-1 stage A).** The students minus the finals they copied, before any PPO (126,000 games, schedule seed 4):
  **+1.66 pp** (pairs +1.72, +2.23, +1.03), gate A `CONTINUE` at a bar of −1.0 on the point; never a registered lead. Post hoc, [+0.87, +2.45] (90 %). Why they read ahead is open (a tenfold
  cut of the learning rate on the way, averaging, forum teams or size). It is another cross than stage B's: the two numbers are not subtracted. **Agreement with a teacher does not measure strength, in either direction:** 0.78 lost nothing here, 0.92 went
  with large losses before (ledger `L04499`, `L21195`). [in-house · ledger 2026-12-30 · *GROW-1 stage A*; `measurements/grow1_stage_a_2026-12-30/record/`]
- **Wide teams against Kakuna (WIDE-A): a gap of +7.44 pp, and a gain of +3.00 pp from forks we already own, not shown to be about width.** A
  *wide* team holds a species or a move our pool lacks, or one of 18 moves whose state our self-play almost never produces. With
  both sides on one panel of 72 teams from ladder replays, the nominated finals score 53.9 % on teams that are not wide and
  46.4 % on wide ones: **`G` +7.44 pp** [+3.45, +11.44] with the files fixed, [+3.05, +11.84] two-way (90 %); each final
  shows it, and so does P\* (+8.67). On the wide panel N1-P's five forks lead C0's eight by **`D_fork` +3.00 pp**
  [+1.24, +4.76], two-way [+0.29, +5.72]; from scratch the same lever is not separated (+2.61 [−1.97, +7.19], reported). The
  registered rule, on the two POINTS, says `GO`: WIDE-1 may be proposed, no more. Against it: with no gap the
  first leg passes 1 time in 10, with an idle lever the second passes 1 in 5; half of `G`'s variance is the choice of teams; the
  lever is half procedural teams from P\*, not WIDE-1's quarter of all-wide teams from the finals, and it read NULL on F and
  cost 3.28 pp in the pool (above). Never "width limits us", never a statement about another opponent or about people. **Whether the
  gain is about width is NOT SETTLED** (leg ii-b, reported): on the 72 teams that are not wide the same forks lead by +1.92 pp
  [+0.21, +3.63], two-way [−0.67, +4.51]; the difference, +1.08 [−2.67, +4.84] two-way, is no larger than selection alone gives, and too
  wide to say that width is irrelevant. From scratch the point leans the other way (+4.83 [+0.01, +9.65] on teams that are not wide).
  WIDE-1, whose corpus is all wide, is on hold.
  [Kakuna · ledger 2026-12-29 · *WIDE-A stage 1*, *WIDE-A stage 2*; [stage 1](measurements/wide_reads_stage1_2026-12-29/RESULT.md),
  [stage 2](measurements/wide_reads_stage2_2026-12-29/RESULT.md)]
- **A long union continuation (X63 Stage A) at the plateau: NOT PURSUED.** X26 @380M + 100M with 80 % of each
  side's teams from the 17,876-team union `x63_union_v1` (X62's recombined sixes, N1-P's procedural teams at 3,000, D3's
  set-mutated teams; no forum teams), one seed, against the same +100M on the pool alone (X26c, X63-C), on F against
  Kakuna, every game on one engine (E1): **Δ_F −0.69 pp [−3.75, +2.37]** (X63-U 0.512, X26c 0.521, X63-C 0.517; 4,000
  games each), short of the registered +1.0 pp screen; home72 −1.05 [−4.62, +2.52] (reported). The seed spread of a
  +100M continuation is unresolved: σ̂_CC = 0 (the two controls differ by 0.43 pp, inside binomial noise). A true +3 pp
  lies above the interval; the registered P(NOT PURSUED) at a true +2 pp was 0.15. It claims nothing for the era beyond
  this lever. [Kakuna · ledger 2026-10-31 · *X63 STAGE A*; `measurements/x63_2026-10-29/reads/`]

**The opponents.**
- **PastaMittens** (Metamon's deployed ensemble over Kakuna checkpoints 28, 34, 30 and Alakazam): P\* 0.484 [0.456,
  0.512] on U and 0.550 [0.501, 0.598] on home72; **Δ-U −0.25 pp [−4.23, +3.73]**, NOT DETECTED, so Kakuna stays the
  opponent at a quarter of the CPU. [`82f273eff`; ledger 2026-10-26 · *P\* vs PastaMittens*]
- **Metamon's human-only models** (trained only on human replays), 1,600 games each, twins of X51's: P\* wins
  **0.666 [0.639, 0.692] vs `SmallRL`** (14M, offline reinforcement learning, RL), **0.631 [0.603, 0.658] vs `LargeRL`** (195M, offline RL),
  **0.790 [0.766, 0.812] vs `LargeIL`** (194M, imitation). Each is weaker than Kakuna on every panel; offline RL beats
  imitation on the same data by ≈ 16 pp. Against all three the unfamiliar panels are level, so P\*'s P72 deficit is
  something Kakuna exploits. These compare recipes, not data; X59-S compares data inside our architecture (§4.8: self-play data wins). [OURS-BEATS ×3 · `4d8d9eef8`,
  `df35d1bb0`; `measurements/human_only_vs_pstar_2026-10-25/`]
- **Foul Play** (Monte Carlo tree search over a hand-written evaluator; a Gen 9 OU champion) has NEVER played P\*.
  By proxy: Kakuna draws it, 0.490 [0.422, 0.559], and P\* beats Kakuna on home72. A pre-era 75M policy lost to it
  0.388 [0.288, 0.497]. [`8cba100f8`, `e00e78da0`; ledger 2026-09-14 · *FOUL PLAY DE-RISKED*]

### 3.2 Reading a rating

1. The in-run headline is `<run>/snapshot_ladder/ladder.json` (dense, ±10), never `eval/elo` (±29).
2. A rating is final only once the run is: Bradley-Terry re-solves every node on every add, and the newest node is
   systematically inflated.
3. Compare runs at matched snapshot COUNT, not matched step.
4. A bot-anchored gap between two models far above the bots needs a direct match before it is quoted.
5. A windowed rating never crosses an opponent-regime boundary; the regime is recorded per run and per eval row.
6. The bot frame is precise and wrong near the frontier (274 Elo of disagreement against a fitted se of 9.5), so a
   strength claim carries an outside opponent's number. [ledger 2026-09-14 · `elo_calibration_external_anchors`]

---

## 4. What the Rustboro era has measured in-house

### 4.4 Collapse: no starvation on X26; a treadmill at the plateau

**The pre-era baseline.** Along the ai_v14 lineage the share of decisive turns where a near-best action got < 1 %
of the policy rose ≈ 0.33 → 0.50 ("starvation"), and the critic was as blind to those moves as the policy.
[ledger 2026-09-29 · *M5 LANE S GATE ④ AT SCALE*; 2026-09-30 · *X4 PRE-READ*]

**X26 does not repeat it (collapse pilot, 2026-10-17).** Starvation is FLAT from 10M to 160M (−0.011 [−0.090,
+0.061] on its own truth) while dominated mass and greedy regret FALL: healthy sharpening, at ≈ 0.3 of decisive
turns. About 3/4 of what starvation there is is MISRANK, not ties; the starved moves are worth +0.35 to +0.39 per
turn in the TRUE world, but an honest one-ply read cannot find them. [DESCRIPTIVE · `393fe716f`;
`measurements/collapse_pilot_2026-10-17/`]

**A cleaner value label does not help (2026-10-06).** Refitting the win-prob readout on 8-rollout CRN labels moves
held-out sibling accuracy −0.014 [−0.032, +0.002] (a gain excluded); an 8-rollout leaf reads +0.077. The bound is
representation or coverage, not the label. [ledger 2026-10-06 · *CRN LABEL REFIT*]

**The plateau (180M–380M) is a TREADMILL (2026-10-20).** ≈ 30 % greedy churn per 20M whose distance barely grows
with lag; the pool goes stale (promotions per 50M 9 → 3, median member age 63M → 135M); the learning rate halves (1.74e-4 →
8.4e-5) under its adaptive controller, which holds the policy change per update (the KL divergence) at
0.017–0.019. Starvation creeps up +0.03 to +0.06. No coverage, rank, dormant-unit or opponent-model collapse. The toy shows the same halving and staleness, but its
rate held for 80M before its plateau, so the step size covaries with the plateau without coinciding. Every X35 fork
starts at P\*'s halved rate, so a NULL there reads "NULL at the halved rate". The learning-rate floor (LR-F) tested
it and found no sign that the halving holds the plateau (§4.12). [DESCRIPTIVE · PROVISIONAL, one seed · `3e8a41249`; ledger 2026-10-20 · *X26 COLLAPSE BATTERY*]

**…and it is not a loss of plasticity (2026-10-27).** X26 @25M … X26c @480M, C0 and two fresh inits were refit on
11,511 states from teams the lineage never saw. Under the strategy doc's registered bars the class is **NO-LOSS**:
- P\*'s end-to-end refit of its own greedy labels has an area under the loss curve 0.986× @25M's (the bar is < 1.10).
- Its near-dormant share is 0.78× @25M's; LOSS needs ≥ 2×.

On a neutral target (random projections of a fresh network's features) the trunk refits slower than @25M, 1.11×
(UNCLEAR by the same bars, inside the seed noise of the 1.10 line; the verdict rests on the P\* target above).
That slow-down is paid by 175M and does not grow across the plateau: 100M 0.576 → P\* 0.598 → 480M 0.602, with C0
level with P\*. Dormancy, feature rank, weight norm and gradient interference are flat or near-flat from 100M. Only the
policy MLP's tanh units keep saturating (layer 1: 0.84 → 0.92 of activations at |a| > 0.99). The probe measures
supervised refitting, not PPO under a team-distribution shift. So the strategy tree took the capacity branch (X48, N4: §6); both read NO-GO (§4.13, §4.14).
[MEASURED · DESCRIPTIVE · one lineage · `8bebdfe31`, `measurements/plasticity_check_2026-10-26/`; ledger 2026-10-27 ·
*PLASTICITY CHECK*]

**The saturated tower attenuates the policy gradient but is not dead, and it is the same off the pool
(2026-11-09).** At P\* the first actor tanh layer has 0.897 of its activations at |a| > 0.99 on pool teams and 0.897
on unfamiliar ones (per-unit rates correlate 0.982); the second layer has 0.235, and the projection is ReLU with no
dead unit. The policy gradient reaching the projection is 15–18× smaller than under an identity backward pass, and
71 of 512 first-layer units (13.9 %) are constants. Yet cutting the tower path leaves the trunk a third of its policy
gradient (2.37 against 6.98), and from 270M to 280M the tower's weights moved further than the trunk's (relative
displacement 0.067 against 0.040). The critic head is not linear as built (LayerNorm → Linear(128, 128) → ReLU →
Linear(128, 1)), but its trained function is 98.9 % linear in its input and 36 % of its hidden units never fire.
Over all decisions against Kakuna its error on U is a level (U − home bias +0.054 [+0.003, +0.108], present at
turn 1, absent against PastaMittens) with ordering equal or better (AUC 0.813 against 0.781). Whether saturation
costs strength is still UNVERIFIED: the one from-scratch A/B, a trunk readout in the tower's place (Q6-N, §4.17),
stopped at 50M at −0.68 pp [−3.74, +2.39] (90 %), which is no class and not "no effect".
[MEASURED · DESCRIPTIVE · REPORTED, no verdict · one checkpoint, banked rows, a pseudo-loss for the gradients ·
`measurements/arch_diag_2026-11-09/`; ledger 2026-11-09 · *ARCHITECTURE DIAGNOSIS*]

### 4.5 Beliefs: hypothesis tokens adopted; hidden facts are not a policy lever

**X5 (look 3, final, 2026-10-07).** Hypothesis tokens ("fixed_mass": concrete weighted guesses of the opponent's
hidden mons) against the older belief "blob", 8 seeds a side: matched steps −0.99 pp [−2.92, +0.94], **NON-INFERIOR**;
matched wall time −5.91 pp, INFERIOR (a cost-now finding); opponent-intent log loss −0.151 nats, better. Adopted
under the owner's pre-committed rule; the blob path is deleted. [`c344ccd1a`; ledger 2026-10-07 · *X5 A/B LOOK 3*]

**Perfect information buys little strength.** A network trained TOLD the opponent's species beats blob by +2.44 pp
[+0.31, +4.57], told the whole set +2.18 [+0.53, +3.84]; both under the 4.57 pp floor, and the set adds nothing over
the species. Handing an untrained network the truth costs it 8.1 pp. [WITHIN FLOOR · same entry]

**The knock-in forks (2026-10-15).** The end state forked for 3M steps with the truth in 95 % of rows: told moves
**−0.38 pp [−1.86, +1.10]**, items +0.13, species −0.59, all NULL; spreads NOT DETECTED. Withheld at play, the moves
and species forks lose ≈ 2.4–2.6 pp: the network swaps its own inference for the told facts. Privileged information,
if ever used, belongs in the critic. [NULL · PROVISIONAL (+3M from one 15M parent, no placebo) · `ffd2280ee`;
`designs/endstate/design_hidden_info_binding.md` §8.7]

**The belief does not know which moves go together (SET-BELIEF, light, 2026-12-25; X74's three 460M finals).** With one
move shown, counting whole training sets predicts the rest better than the network by 1.0 nat a moment on our own games
(all three finals), and swapping the shown move moves the belief 0.16 of what it moves counting. On public games at 1500+
a table counted from older ladder games beats it by 2.1 to 2.3 nats, and the plain usage prior by 0.36 to 0.49.
*Inferred:* one independent share a move cannot hold a conditional, and what the head learned on top of the prior is
knowledge of our training teams (it gains 0.33 to 0.35 nats on them and costs 1.1 to 1.2 on people's). Wider teams
in training bring a belief up to the prior off the pool (§3.1), not past it; whether they teach the conditional is unread. Better belief is not shown to be better play (the knock-ins above, §3.1's prior mix).
[MEASURED · CPU, one lineage · `measurements/set_belief_2026-12-25/`; ledger 2026-12-25]

**The forecast misses Explosion and over-reads switches (EXPLOSION and SWITCH, light, 2026-12-25 and 12-26; same finals).**
It gives Explosion 0.0001 to 0.0003 on turns where past selves choose it on 9.0 %. Self-play is not short of it: our
seats use it 0.88 [0.84, 0.91] times as often as people at 1500+. Where it says 0.80 for "any switch", past selves switch
on 0.61 to 0.64 (reported after the score). *Inferred:* the cause of the first is the label at pin `9e97cad5`, empty whenever a switch-in follows
the move, and it is part of the second: s7371's head refitted alone on the mended label expects Explosion at its executed rate and expects switches 1.13 times
as often as past selves make them (before, 1.32). **A forecast that is right about past selves is not right about people:** at 1500+ the unrepaired head's switch total was about right
(0.97 of what came) and the refit's is 0.77, a real loss, so it was not adopted (it failed two tests, 2026-12-30). BOUNDARY-1's finals, trained after that fix, do expect Explosion (0.19 to 0.22), but differ in more than the fix, and
the test's own class is `LABEL-DOES-NOT-EXPLAIN`, from an arm that was badly put. People at 1500+ switch 6 to 9 points
less than past selves where the model would, or expects them to: under the bar of 10, `UNCLEAR` twice. Read from a
public log, only 46 to 49 % of its switch picks are its picks with full information, so such rows are not its advice.
[MEASURED · CPU, one lineage · `measurements/explosion_2026-12-25/`, `measurements/switch_2026-12-25/`, `measurements/assist_forecast_2026-12-30/`;
ledger 2026-12-25, 2026-12-26, 2026-12-30]

### 4.6 The static-token screen (closed 2026-10-09)

Static per-mon tokens alone were slightly weaker than the legacy encoder: look 3, 8 seeds a side, **−2.32 pp
[−3.68, −0.95]**, NOT DETECTED as non-inferior at the 3.5 pp margin (t 1.623 against 1.874). Not slow learning: the
deficit is flat over training; it is expressiveness for board facts that arrive only through attention (own-side
Spikes R² 0.33 vs 0.46), worst on stall teams (−10.7 pp). A probe battery found five decision facts poorly decodable
in both encodings (the end-of-turn race, boost size, the opponent's HP at our move seats, the speed margin, their
Spikes). The fix was the end-state bundle (§4.6b); the isolated value of its third trunk round is unknown. [NOT
DETECTED · `6956cccf8`; ledger 2026-10-09 · *STATIC-TOKEN SCREEN LOOK 3*, *WHERE IS STATIC WORSE?*, *THE
REPRESENTATION PROBE BATTERY*]

### 4.6b The end-state closing test: PASS (2026-10-12)

The full end state (static tokens + the recovery levers incl. a third trunk round + the fact levers), 8 seeds × 15M
against production's legacy encoder, the registered 8 × 8 mirrored cross: **Δ̂ +0.596 pp, 90 % [−0.723, +1.915]**.
Both clauses of the owner's rule hold (upper > 0, lower > −2.0): **PASS**, adopted; not a superiority read. Which
levers carry the recovery is unknown (no bisection). [PASS · `748f90e6f`; ledger 2026-10-12 · *THE END-STATE
CLOSING TEST: PASS*]

### 4.6c The bf16 trunk: PASS (2026-10-14)

The trunk rounds under bf16 autocast (heads, losses, decisions and rollouts in fp32), 8 seeds × 15M a side, the same
rule: **Δ̂ +1.06 pp, 90 % [−1.19, +3.31]**, PASS; `train_ms` 54.3 s → 42.1 s (−22.5 %). It covers fresh runs, not an
fp32 lineage switched midway: a fork inherits its parent's precision. [PASS · `89d258af6`; ledger 2026-10-14 · *THE
bf16 STRENGTH A/B: PASS*]

### 4.7 What search needs: the information, not the acting rule

The consolidated search view is [`../endstate/search_ledger.md`](../endstate/search_ledger.md) (always-current;
every search result updates it). The findings that steer it, all on search banks:

- **Oracle rollouts carry value the critic lacks** (2026-10-11): an 8-rollout leaf's pick beats the policy's by
  +0.081 / +0.071 per decision on the end-state and production seeds, the critic by +0.055 / +0.059 (SIGNIFICANT,
  oracle world). Trusting the policy prior hurts. [ledger 2026-10-11 · *VALUE-DISCRIMINATION PILOT PHASE 1*]
- **In honest worlds that edge is gone**: +0.007 / +0.004, not clear of zero; oracle − honest ≈ +0.07. The value was
  hidden information about the opponent's team. Oracle playouts as value labels for a frozen body do not help.
  [SIGNIFICANT (the information cost) · NOT DETECTED (honest gain) · ledger 2026-10-11 / 12 · *PHASE 2 / 2b*, *PHASE
  2c + the v2 RE-READ*, *PHASE 3*]
- **Which hidden facts bind (Tier 1 of the hidden-information study, 2026-10-15, and its replications).** The gap is ≈ 7 points per decision;
  "the opponent's hidden moves are THE binding constraint" is REFUTED. At 15M the never-seen mons carry more
  (replicated by a blind build at the 8-rollout leaf; U-FIRST on the competent-opponent bank E2); at P\* the two
  classes are SHARED. The gap falls with the turn (+0.095 early → +0.033 late), and no stage has honest search
  clearly above the critic. [ledger 2026-10-15 · *HIDDEN-INFO STUDY TIER 1*, *THE RED TEAM*; 2026-10-16 · *THE BLIND
  U-ARM BUILD*; 2026-10-18 · *E2*]
- **Maturity does not bring honest search closer (2026-10-25).** X26 25M → P\* on 719 plateau-drawn states: the gap
  +0.061 → +0.058, change **−0.003 [−0.020, +0.015]**, NOT DETECTED; the network's belief is worth p ≈ 0.014 of
  weight on the true world against the ≈ 0.2–0.5 a search needs; no stage opens. [SELF-REFEREE · `e7048bb1d`;
  `measurements/hidden_info_maturity_x26_2026-10-18/`]
- **The acting rule is not what binds (L1, 2026-10-20; replication 2026-10-25).** A policy-anchored rule (piKL)
  lifts honest search from below the policy to about the policy, never above it on X26. Its one paying cell (the
  4-turn leaf) replicates thinly, **+0.0097 [+0.0025, +0.0169]**, all of it at the 25M anchor (+0.0193) and nil at P\*
  (**+0.0001 [−0.0097, +0.0101]**). [PAYS-SCOPED · REPLICATES thinly · `f756019d7`; `measurements/search_l1_plateau_2026-10-25/`]
- **Only identifying the opponent's whole team pays (world sampler stage 1, 2026-10-21).** The training pool's
  consistent teams beat today's honest worlds by +0.038 [+0.022, +0.055] (0.72 of the oracle gap); every
  open-population sampler (Smogon teammates, a ladder-corpus model, the forum corpus, the network's own species) is
  NOT DETECTED, and calibration buys nothing. [`537670f7a`; `measurements/world_sampler_stage1_2026-10-19/`]
- **The opponent's own choices identify the truth only when the opponent plays like our network (L3, off-pool,
  stage 1c, 2026-10-20 / 21).** At P\* against our snapshots the truth outranks honest worlds 79 % of the time;
  against scripted bots not at all (0.472). Worlds resampled by that likelihood are slightly nearer and do not pay
  (best arm +0.007 [−0.003, +0.017]). A human opponent model as the judge does no better (R-b2, §4.8). [`0d0058408`;
  ledger 2026-10-20 · *L3*, *L3 OFF-POOL*; 2026-10-21 · *stage 1c phase B*]
- **The referee (E1-0, 2026-10-25).** With a real bot scoring the banked bot-stratum picks, oracle-bot − self is
  −0.024 [−0.054, +0.009]: UNDECIDED, no relabel; descriptively the self-referee's gains shrink against the bot
  (oracle gap +0.050 → +0.010 at 225M). Every figure above is a self-referee size. [`015f00e20`;
  `measurements/search_e1_0_2026-10-26/`]
- **The deviation-only live read (2026-11-01): STOP.**
  - **What it measured:** at 1,793 departures of S′ (`r0s4_rolls@10`) from P\* on unfamiliar teams, S′'s pick was
    forced in a replay of the real game against Kakuna, and P\* played on greedy.
  - **The result:** the branch won +0.0120 [−0.0155, +0.0388] more than the game as played (STOP; home72 +0.027
    [−0.040, +0.096]). Its live sign accuracy is 0.521 [0.472, 0.569].
  - **The self-referee on the same departures:** +0.0099 [+0.0014, +0.0193], against +0.034 on the gate's states.
    Live tracks it (live − T +0.002 [−0.026, +0.029]), so the gate's headroom mostly did not carry to fresh states.
    The opponent-model share (review M2) is unresolved.
  - **What it does not claim:** the STOP is a power statement (≈ 0.11 at T's measured effect), not "no better than
    the policy".
  - **One more finding:** in a lone replay Kakuna chose differently first in 0.43 % of games.
  - [registered rule `deviation_live` · `measurements/dlive_read_2026-10-28/`; ledger 2026-11-01 · *The
    deviation-only live read: STOP*]
- **S′-LIVE, the game-level read (2026-11-05): GO-LEAKY.**
  - **What it measured:** P\* + S′ deciding every eligible decision from turn 10 against P\* alone, both against the
    real Kakuna, on 2,698 fresh paired U deals (two lone one-game units a deal; no referee, no opponent model).
  - **The result:** G_U **+4.60 pp [+2.66, +6.48]**; GO-imputed LB +2.57; H +4.5, F +5.2, p72 +4.1, each interval
    above 0. Searched-arm U score 0.545 [0.526, 0.564], raw 0.498 [0.479, 0.517].
  - **What it does not claim:** S′ replays the true battle seed, so the gain includes the leak (§6.1 of the search
    ledger); dlive's strata leaned leak-exposed. Not deployable search, not goal (b) met. The per-departure → game
    bridge is not tested (S′L-3).
  - **Also measured:** departure rate 0.366; F excludes ≈ 12× as often as H and p72 (no consistent world, P\*
    plays). Every guard PASS (G-PREFIX 0 mismatches; identity re-score 600 / 600; 2 post-treatment drops).
  - [GO-LEAKY (registered) · Kakuna · leak-inclusive · registered rule `searched_play` ·
    `measurements/sprime_live_play_2026-11-01/`; ledger 2026-11-05 · *S′-LIVE: GO-LEAKY*]
- **X65 ExIt-0, distilling S′ into P\* (2026-11-06): NOT-DELIVERED.**
  - **What it measured:** three P\* students, each fine-tuned (one supervised pass, KL anchor to P\*, β = 1) toward
    S′'s piKL targets on two panels' banked decisions, scored on the third panel's banked decisions: does the
    student's greedy choice match S′'s pick more often than P\*'s does?
  - **The result:** pooled Δagree **−1.26 pp [−1.40, −1.11]**, every panel negative (H −1.06, F −0.94, p72 −1.78).
    The students moved off P\*'s choice on 5–8 % of decisions, nearly unrelated to where S′ moved. Even on the training
    panels' own held-out deals the label KL fell only ≈ 3 %. No game was played.
  - **What it does not claim:** that the network cannot absorb search. One recipe, leak-inclusive labels; the read
    cannot separate targets the observation cannot support from a too-weak recipe.
  - **The learnability probe** (2026-11-06, DESCRIPTIVE, no verdict) matches its reading 2, (U) unlearnable at this
    scale: a control target of S′'s departure rate (P\*'s 100M ancestor) transfers to unseen teams (+11.70 pp
    [+11.05, +12.32]) and a capacity arm memorises S′'s departures in-sample, yet at a 3–10× stronger recipe the curve
    arms' Δagree on unseen deals and teams stays ≤ 0 at every checkpoint (val-selected −4.79 / −5.16 pp). It cannot
    split the leak, S′'s key noise and real lookahead. [`measurements/x65_learnability_probe_2026-11-06/`, `0b9e6f354`]
  - [NOT-DELIVERED (registered) · offline, banked decisions · `measurements/x65_exit0_2026-11-05/`; ledger
    2026-11-06 · *X65 ExIt-0: NOT-DELIVERED*]
- **S′-HONEST, the leak-honest replication (2026-11-09): GO-HONEST, GOAL-B-REACHED.**
  - **What it measured:** S′-LIVE's design with one lever moved: the searched arm `r0s4_honest_inc@10`, whose worlds
    are a function of our information set alone (fresh dice matched segment by segment, carried through the battle;
    the leak test passes on every channel), against P\* alone, on 5,097 fresh paired U deals (seeds 700–784).
  - **The result:** G_U **+2.00 pp [+0.34, +3.51]**; GO-imputed LB +0.32; NULL-imputed UB +3.53. Searched-arm U
    score **0.5145 [0.5008, 0.5282]** over 5,100 deals (ties non-wins), raw 0.4948 on the pairs. Panels reported:
    P72 +4.69 [+2.00, +7.37], H +1.32 [−1.39, +4.00], F 0.00 [−2.98, +2.71].
  - **What it does not claim:** any public play, any training change, other opponents or budgets, a panel claim, or a
    measured leak share (S′-LIVE − this read +2.60 [+0.12, +5.07] is unpaired and selected). The GOAL-B LB clears 0.50
    by 0.0008, on these panels' teams.
  - **Clustered on teams ([addendum](measurements/sprime_honest_play_2026-11-06/addendum_clustering/README.md), REPORTED; the verdict is unchanged):** the gain keeps its sign under
    every dependence model (GO-imputed +1.98 pp; LB +0.31 on our team, +0.39 on Kakuna's, +0.38 two-way). The score
    does not keep its clearance: [0.4942, 0.5353] on our team, [0.4954, 0.5337] on Kakuna's, [0.4908, 0.5382] two-way
    with the roles independent, [0.4973, 0.5317] with a team one cluster in either role; one-sided mass at or below
    0.50 is 0.05 to 0.12. Games g and g + 10 of a unit seed replay one matchup, so the deals are not independent even
    with the teams fixed. By panel under team clustering: P72 +4.62 [+1.78, +7.52], H +1.32 [−1.70, +4.25], F 0.00
    [−2.76, +2.66].
  - **Also measured:** departure rate 0.372; exclusions U 5.6 % (F 10.0 %), above stage 1b's 3.4 % projection, under
    every bound; 6.6 CPU-min of whole-unit CPU a searched game, ≈ 4.9× cheaper than the cold honest builder
    (stage 1b, `f7da935ab`). Every guard PASS (identity re-score 600 / 600 at the pin, rebuilding every carry).
  - [GO-HONEST + GOAL-B-REACHED (registered) · Kakuna · registered rule `searched_play` ·
    `measurements/sprime_honest_play_2026-11-06/`; ledger 2026-11-09 · *S′-HONEST: GO-HONEST*]
- **X66 ExIt-0H, distilling the honest search S′h into P\* (2026-11-10): NOT-DELIVERED.**
  - **What it measured:** X65's question on S′-HONEST's 188,297 honest labels, at the learnability probe's stronger
    recipe (lr 1e-4, KL anchor to P\* at β = 0.1, 12 epochs, the checkpoint picked on the training panels' withheld
    deals): three P\* students, each trained on two panels' banked decisions and scored on the third's. Does the
    student's greedy choice match S′h's pick more often than P\*'s does?
  - **The result:** pooled Δagree **−7.05 pp [−7.31, −6.78]**, every panel negative (H −6.48, F −7.16, P72 −7.50;
    60k–66k label rows a panel). The students recover ≈ 16 % of S′h's departures from P\* and lose ≈ 20 % of the
    1.7× more numerous decisions where S′h kept P\*'s choice. On unseen deals of familiar teams and on unseen teams
    alike, Δagree is ≤ 0 at every one of 24 checkpoints; of a student's own departures, 21–24 % land on S′h's pick,
    where a gain needs about half. No game was played.
  - **Reported beside it (DESCRIPTIVE):** the honest students' precision equals the leak-inclusive probe arms' at
    the same recipe (0.22–0.23), so honest labels were no more predictable from the observation. P\* already
    agrees with S′h's pick (62.7–62.9 %) about as often as S′h agrees with itself under another search key (61.8 %
    [54.0, 69.0], 157 pairs). The recipe moved the whole policy: before turn 10, where nothing is labelled, the
    students pick P\*'s action on 74–75 % of rows.
  - **What it does not claim (the registration's binding pre-commitments):** nothing about network size or the
    scale bet, in either direction: a failure to distil cannot tell "the network is too small" from "the target is
    mostly key noise, and its game gain lives on one panel". It plans no in-loop distillation (ExIt-1), and says
    nothing about more labels, another recipe or a de-noised target. Whether P\*'s network can even memorise S′h's
    departures in-sample is unmeasured (the students' training-row agreement at departures ends at 0.29 under the
    anchor). S′-HONEST's game gain is untouched: this read measured agreement with the search's picks, not their value.
  - [NOT-DELIVERED (registered) · offline, banked decisions · `measurements/x66_exit0h_2026-11-09/`; ledger
    2026-11-10 · *X66 ExIt-0H: NOT-DELIVERED*]

**The view.** A leak-honest one-ply search pays against the real bot at the game level (S′-HONEST; its point is
about half the leak-inclusive S′'s, on other deals, unpaired), and it carries P\* over the goal-(b) bar in that
regime as registered; clustered on teams the bar is not cleared, and the gain is detected on the procedural panel alone. The self-referee banks did not detect it, and supervised distillation delivered neither S′'s leak-inclusive choices (X65) nor S′h's honest ones (X66) to a P\* student on unseen teams, at the recipes tried (not a statement about network size: X66's registration). The search
program for goal (b) is un-paused: what it costs (6.6 CPU-min a searched game; a cheaper budget or builder is a new
registration) and what a deployable player needs (a game clock, the hardware) are the next questions (§6).

### 4.8 Human data: signal in the labels; a human opponent model that learns but does not judge; less than self-play as a teacher

- **The intent head's gap (X50 R1 / R0).** X26's intent head predicts human ladder opponents (rated ≥ 1500) worse
  than its own pool snapshots: through the fixed spectator pipeline **+0.253 nats [+0.232, +0.276]**, most on
  switches (+0.411; on a human switch it is worse than uniform). Human labels carry signal self-play labels lack.
  [SIGNIFICANT · `6888a5ec4`, `f8d58205c`; ledger 2026-10-20 · *X50 R1*, 2026-10-23 · *X50 R0*]
- **The human opponent model (HOM; R-b1 / R-b2).** P\* fine-tuned on 1.76M completed human choices predicts held-out
  humans **0.582 nats [0.565, 0.599] better than P\*** (top-1 57 % vs 46 %); on accounts never seen in training
  0.503 [0.467, 0.542], so mostly not account memory. As search's judge it does not help: the truth's rank against
  scripted bots 0.459 [0.406, 0.510] (P\* 0.472), HOM-NONE. Whether a human's choices identify a human's team
  (L3-H) is unread. [SIGNIFICANT · `92af1f121`, `73428c077`; ledger 2026-10-24 · *X50 R-b1*, *X50 R-b2*]
- **The data card (2026-10-25).** The frozen spectator snapshot `hr_spec_v1`: 376,410 ladder logs, 0 parse errors;
  actors rated ≥ 1500 give 1.80M informative rows; ≈ 6 % of sides are rule-flagged bots; keeping our panels
  unfamiliar removes ≈ 71 % of ≥ 1500 battles. Whether human labels carry the unfamiliar-team skill goal (b) lacks
  has no evidence either way. Human replays may train the policy only as a toggleable lever, off by default (owner).
  [DESCRIPTIVE · `14ae42035`; `measurements/human_replay_quality_2026-10-25/`;
  `../endstate/human_data_architecture.md`, `../endstate/design_human_replay_lever.md`]
- **Human vs self-play data (X59-S, 2026-10-30).** Fifteen fresh students of our architecture (5 seeds each, one
  init a seed, 7,041 steps of behaviour cloning on matched volume): S-H on 1.2M 1300+ human rows (human states and
  choices), S-P on the same rows with P\*'s choice restricted to what the log allows the human, S-S on P\*'s own
  self-play games and choices. Against Kakuna on U (900 units): **Δ_data = S-H − S-S −7.28 pp [−10.29, −4.28]**,
  SELF-PLAY-DATA-BETTER (S-H 0.320, S-S 0.393), the in-house meter agreeing (−9.06 [−10.98, −7.14]) and F alone too
  (−8.80); **Δ_labels = S-H − S-P −4.50 [−7.42, −1.58]**, OWN-LABELS-BETTER; the states part −2.78 [−5.68, +0.12],
  UNCLEAR. H-BC is dropped. The closure ("1300+ ladder data in the panel-distant, forfeit-heavy slice, at this mix and
  volume, as a cloning target for a fresh network at 3 epochs") is BLOCKED: its registered guard Δ_restriction = S-P0 −
  S-P read +2.85 pp [+0.14, +5.56] (restricting labels to the human's support costs a student; P\*'s unrestricted
  labels on human states, S-P0 0.393, teach as well as self-play, S-S 0.393), so human data is not closed; the route
  taken first, H-TEAMS, read NO-TRANSFER at the plateau (X60-T, §3.1). It says nothing about adding human data to P\* (X60's
  question). **Its scope is SHORT cloning** (relabelled 2026-11-10 on the 2026-11-09 independent review's R9): the
  students' schedule ended at 3 epochs with the S-H held-out NLL still falling in all five seeds (a mean 0.023 nats
  over the last epoch), so it is a null on short fresh-student cloning, not on a clone trained to convergence, nor on a
  clone used as a from-scratch initialisation or as a frozen self-play opponent (the kit for both is built, none is
  trained: the R9 card of `EXPERIMENT_BACKLOG.md`). [SIGNIFICANT · Kakuna and in-house · `measurements/x59s_matched_students_2026-10-25/README.md`; ledger
  2026-10-30 · *X59-S*]
- **Rating does not rescue it (X59-S's ≥ 1500 follow-up, 2026-11-03).** At a fixed slice and volume (270,260 rows an
  arm, 15 fresh students, in-house only), a student taught by ≥ 1500 players against one taught by the same slice's
  rating mix reads **+1.33 pp [−2.76, +5.43], NOT-RESOLVED**. The ≥ 1500 student still loses to a self-play student at
  the same N: **−4.42 pp [−6.07, −2.76], SELF-PLAY-DATA-BETTER**, below 0.50 on every seed and panel. Limits: the same
  panel-excluded, forfeit-heavy slice; concentrated accounts (top 10 hold 15.4 % / 25.6 % of the two human arms' rows);
  63,670 shared rows; S-S cut is S-S's first N rows. It routes nothing alone, and the closure stays blocked by
  Δ_restriction. [SIGNIFICANT (data) / NOT DETECTED (rating) · in-house · same README; ledger 2026-11-03 · *X59-S's ≥ 1500
  follow-up*]
- The X50 reads and the HOM's rows used the pre-fix intent masks (opponent Explosion / Self-Destruct and 12–17 % of
  attacks unlabelled); no result is invalidated, but an extraction at HEAD is a different population. X74's line trained on those masks (§4.5). [ledger
  2026-10-26 · FIX · *the obs / label GIGO audit*]

### 4.9 The entity toy: ahead at equal compute, behind at the plateau; depth 2 → 4 UNDECIDED

- **At production's 15M budget, equal GPU wall clock** (T-ENT: 1.42M parameters, ≈ 3.3× production's steps per
  second, so ≈ 46–48M steps): **+6.5 pp, 90 % [+4.5, +8.4]** against the 8 bf16 end-state finals; −14.1 pp at matched
  steps. [DESCRIPTIVE (seeds-as-units interval) · `38d767462`; ledger 2026-10-16 · *THE T-ENT TOY AT EQUAL COMPUTE*]
- **At the plateaus the order reverses**: against Kakuna the toy's T\* (290M) is −10.5 pp (home72) and −7.3 pp
  (forum72) below P\*, both detected. [`3010c81ba`] The registered toy-cap vs X26-plateau head-to-head (R-T2) is
  unread.
- **Depth (X47, 2026-10-21).** T\* grown from 2 to 4 attention rounds, +70M, against toy C0 at equal learn time: **Δ
  −0.88 pp [−3.20, +1.44]**, UNDECIDED with Δ̂ ≤ 0, FINAL at look 1. The new rounds did change the policy (zeroing
  them moves the argmax on 25–29 % of decisions) without raising S. X47b (production 3 → 4) is not run. Never "depth
  does not help": one growth recipe, on the toy. [`d6e57f2e9`; ledger 2026-10-21 · *X47 LOOK 1*]

### 4.10 The population at the plateau: no archive hole, a real best-responder gap

- **The archive (X55 / LG-0, 2026-10-20).** X26's archive Nash sits in C0's own recent pool (0.90 of the mass on
  164–268M); P\* scores 0.45–0.61 against every node and 0.514 ± 0.014 against the Nash mixture: a wide flat top with
  no hole to repair. [DESCRIPTIVE · `bb962c132`; ledger 2026-10-20 · *X55 LG-0*]
- **The cycle monitor (2026-10-19).** X26's snapshot ladder is non-transitive at every 10M check, with ≈ 3–5 pp of
  per-edge cyclic spread around P\*: MATERIAL at 28 of 37 checks under the size bar, so P\* is a plateau by the in-run
  meter, with cycling suspected, not confirmed. [DESCRIPTIVE · `6730430b9`; ledger 2026-10-19 · *THE CYCLE MONITOR*, *THE SIZE BAR*]
- **The archive pool (X35 A1, 2026-10-22).** Half the self-play games against 8 frozen X26 nodes, 3 seeds a side:
  **R1 +0.19 pp [−1.07, +1.46]**, NULL (final). The variance gate passed (seed σ̂ 0.41 pp against a 1.2 pp bar), so
  the X35 frame resolves ±2 pp. [`806e50931`; ledger 2026-10-22 · *X35 A1 LOOK 1*]
- **The best responder (R0, 2026-10-21 / 22).** A fresh exploiter trained against the frozen target finds **+11.1 pp
  [+8.3, +13.8]** against P\* (SATURATED, 90 % of it by 8M) and +11.8 pp against the toy's T\*; its edge transfers to
  C0 (+14.5 [+7.6, +21.2]). Both plateau policies leave ≈ 11–12 pp on the table; whether one-ply search defends it is
  deferred with search. [`92f1aa93e`, `c456b6a09`, `1459416fb`]
- **Exploiters folded back into training (X35-A3 and A3′).** Three 5M unpinned exploiters of P\* do not measurably
  beat it (+1.91 pp [−0.99, +4.81], 90 %), so A3's own phase 2 never ran. A3′ trains three P\* + 20M forks against
  nine exploiters that already beat their targets (R0 and X71's eight responders, frozen, on the five offense teams,
  36 % of episodes, PFSP), then trains one fresh 5M responder against each fork and each of C0's finals s3501–s3503.
  - **The registered answer: `NO-FALL`.** The gap a responder LEARNS (its score minus the target's own score against
    itself on the same teams) is +6.97 pp against the forks and +6.43 against C0: **E′ +0.54 pp [−1.35, +2.44]**
    (90 %). "Training against this family did not close, by a size the read can see, the hole this family finds":
    it sees a 3 pp fall 63–88 % of the time and is blind at 1 pp. Never "exploiters do not help".
  - **Reported, no class.** After 5M a responder is level with a fork (49.4 %) where it beats a C0 final (58.8 %): the
    raw gap falls 9.43 pp [−10.81, −8.06]. All of it is k0, the fork's own score against itself on those five teams
    (−9.97 pp [−11.02, −8.93], on every one of the five), which the registration subtracts as team familiarity.
    Whether that is narrow familiarity or something broader is not separated: no other team family was read.
  - **The price.** Head to head the forks read −1.28 pp [−2.06, −0.50] against the eight C0 finals: inside the −2 pp
    guard, and not zero. The forks trained at another pin than C0 (`9e97cad5`), so this is not assigned to the lever.
    No exploiter was mastered (the forks ended near 50 % against the nine).
  - **What it steers.** The scheduled exploiter rounds are dropped from the league continuation's first build
    (`../endstate/design_alphastar_league_path.md` §7).
  [MEASURED · in-house best-response gap, CPU, greedy; forks and responders at tag `ce3d-pin-9e97cad5`, C0 at pin
  `f4b25238` · one responder a target · ledger 2026-11-23 · *X35-A3 the phase-boundary gate*; 2026-12-05 · *X35-A3′
  ENDS `NO-FALL`*; [`a3prime/read/`](measurements/x35_a3_main_exploiters_2026-11-16/a3prime/read/README.md)]

### 4.11 A fresher pool via SPRT promotion: the lever acts, S does not move (2026-10-24)

SPRT (a sequential probability ratio test) admits each 2M snapshot to the pool only on a fresh test (H0 0.50 vs H1
0.55). It acted as predicted: 10 of 30 accepted, 10 promotions against C0's 3, median pool age 60–68M against 72M.
**R1 −0.25 pp [−1.65, +1.16]**, NULL (final). With A1, neither a fresher pool nor an older one moves S at P\*: pool
freshness is not the binding constraint. It costs 15 % of throughput. [`4290d652a`; ledger 2026-10-24 · *X35 SPRT
LOOK 1*]

### 4.12 Holding the learning rate up: no sign it helps (LR-F, 2026-10-28)

LR-F continued P\* 20M with the adaptive controller forbidden to go below 1.7361e-4, two rungs above P\*'s rate. C0
cut to 1.0047e-4, so the contrast was about ×1.73. The lever acted: the rate sat at the floor on every update, and the
per-update policy change (approx KL) rose from 0.018 to 0.024. That is below the predicted 0.025–0.045. **R1 −1.13 pp
[−2.45, +0.18]** (Welch 97.5 %, 3 seeds; every LR-F seed below every C0 seed): UNDECIDED, final at look 1 because
Δ̂ ≤ 0. It excludes a gain above +0.2 pp and does not exclude a loss down to −2.45 pp. The halving is not what holds
the plateau, as far as three seeds can tell. Nothing is licensed: the capacity reads (X48, N4) proceed as "not GAIN",
and the X35 NULLs keep their meaning. It is not a NULL, so it retires nothing (§5's rule). [MEASURED · in-house S only,
E1 · `f7fddc39b`; ledger 2026-10-28 · *X35 LR-F LOOK 1*]


### 4.13 Per-kind FFN experts at the plateau: no in-house gain, the experts barely moved (X48, 2026-10-30)

X48 untied each trunk round's shared FFN at P\* into five per-token-kind experts (copies of the FFN, with its AdamW
state), then trained 20M steps against C0, re-played on one engine (E1). **NO-GO under N4's one-look screen.**
- In-house: **Δ_S −0.55 pp [−1.32, +0.21]** (90 %), so no ≥ 2 pp gain.
- Against Kakuna on forum72: **Δ_K +2.06 pp [−0.06, +4.19]**, UNDECIDED. It is the weak meter (1,000 games a final),
  never goal-(b) progress.
- **The NO-GO is weak, labelled "experts not engaged."** At the final the experts had diverged from the Pokémon FFN
  by only 0.72–0.93 of a two-copy chance null (registered ≤ 1). The board, threat and event experts moved
  0.24–0.43× as far as the shared FFN, because the copied second moments throttled them, as its review predicted.
- The learning rate matched C0's (×1.01).
- It closes per-kind untying at the same width within 20M, nothing wider. FFN width has since read NO-GO on the toy
  (N4, §4.14); `D_MODEL` and from-scratch capacity stay open (§4.17).

[MEASURED · S on E1 + Kakuna F (post-H22 pack) · `efe8ea1fa`; ledger 2026-10-30 · *X48 LOOK 1*]

### 4.14 A 4× wider trunk FFN at the toy plateau: no in-house gain; the new units moved only as far as drift (N4, 2026-11-04)

N4 grew every trunk FFN of the toy plateau T\* from 256 to 1,024 hidden units (zero-init outputs, fresh optimizer
state) and trained 70M steps against a same-pin control C0′, 3 + 3 seeds, every row at one commit. **NO-GO.**
- In-house: **Δ_S +0.46 pp [−0.28, +1.20]** (90 %), so no ≥ 2 pp gain (and below GO-S's +1.0 pp floor).
- Against Kakuna on forum72: **Δ_K +0.20 pp [−2.91, +3.31]**, UNDECIDED (seeds overdispersed, φ̂ 2.19). The weak
  meter, never goal-(b) progress.
- **"Used, buys nothing", at drift scale.** The new units carry 0.18–0.22 of the FFN output and move the policy
  (KL 0.08–0.09 when zeroed, rising over the 70M), so the optimizer did use them. But the control's own base FFN drifts
  as far (scaled null 0.18–0.23) and its 70M drift moves the policy more (KL 0.12–0.14). The battery shows no relief:
  `team_tokens` rank and the policy head's tanh saturation are at C0′'s level.
- With X47 (depth) it closes growth at the plateau on the toy within 70M. It is weak evidence about production's width
  (the toy asks less of the same width), and it does not touch from-scratch width (the scale bet, unread at 50M:
  §4.17), `D_MODEL` or a longer dose.

[MEASURED · S + Kakuna F (post-H22 pack) on `31bd9ced9`'s engine · `8ed8164ea`; ledger 2026-11-04 · *N4 (the toy capacity screen) LOOK 1*]

### 4.15 A quarter of the entropy bonus at the plateau: the sharper forks beat their siblings; against Kakuna UNCONFIRMED (X67, 2026-11-11; Kakuna read 2026-11-18)

X67 continued P\* 20M with `ent_coef` 0.0125 instead of 0.05 (three seeds), at the production side pin. It played
every fork against all eight C0 finals head to head, both sides greedy (3 × 8 cells, 48,000 games). **PASS: D +1.97 pp
[+1.35, +2.59]** (90 %). The forks' seed spread was within one cell's binomial noise, so the binomial floors set the
width. The banked and the top-up columns read alike (+1.95 / +2.00). Under the fresh-run seed floor the interval
would be [−0.65, +4.58].
- **The lever acted.** End entropy 0.68 nats against C0's 1.01, reached within ≈ 10M steps.
- **The dose differs (LR-MOVED).** The per-update policy change ran slightly higher (approx KL 0.0185–0.0188 vs
  0.0179–0.0183), so the KL controller cut the rate once more (8.372e-05 vs 1.0047e-04; dose rate 0.83×). That is
  the lever's own effect, but the forks did not learn at C0's rate.
- **Against Kakuna: UNCONFIRMED.** The three finals against C0's eight, each against Kakuna on F (`forum72`) and H
  (`heldout72_hpfix`), 1,200 games a final a panel, U = F and H at equal weight: **+1.75 pp [−0.12, +3.63]** (90 %;
  X67 0.5201, C0 0.5026; F +1.35, H +2.15, both spanning 0). The point is close to the in-house one and the
  interval holds 0: neither shown nor shown missing. The read sees a true +2 pp about half the time (0.43 to 0.59)
  and +1 pp 0.10 to 0.18, so "for X67, SPANS-ZERO is as likely as POSITIVE even if the whole in-house gain
  transfers: UNCONFIRMED is not CONTRADICTED". Its limits: every final plays on the play pin's observation
  (semantics 168), not the one it trained on (151); three forks an arm, one parent, one dose, F and H only; Kakuna
  is one opponent. The label never changes the PASS.
- **What it does not show.** A late fork is not a fresh run. One coefficient, one dose. Its lowest seed's final is not
  shown easier to exploit than C0's: X71 `NOT-MORE-BY-BAR`, −1.06 pp [−4.60, +2.47] (§4.16).
- **Below 0.0125 (X70, REPORTED 2026-11-22).** Forks with the bonus fully off read +0.29 pp [−0.85, +1.43] against
  these three finals: "ent_coef 0 is not separated from ent_coef 0.0125 at this horizon", in a cross that sees a
  true +1 pp with probability only 0.34 to 0.41 (§4.16).
- **What it moves.** By its registration a PASS names 0.0125 for the base of every BOUNDARY-1 arm. The owner said
  yes on 2026-11-11 (in writing, to the orchestrator), and BOUNDARY-1's Amendment 2 (2026-11-12) types
  `--ent-coef 0.0125` on all twelve runs. The owner's 2026-09-29 ruling ("no direct adoption of a lower bonus") is lifted for that
  experiment only: the production recipe still trains at 0.05, and a fresh run at 0.0125 is unmeasured until
  BOUNDARY-1's runs exist.

[MEASURED · in-house head to head at pin `f4b25238`, CPU · ledger 2026-11-11 · *X67 the entropy screen: PASS*]
[MEASURED · Kakuna on F and H, engine E6 at pin `15136b616`, rule `b1_kakuna` at 0.90 · ledger 2026-11-18 · *The Kakuna read of the banked entropy finals, RECORDED*]

### 4.16 A trailing anchor in place of the entropy bonus: on P\* forks it wins by more, ends sharper still and shows against Kakuna, carried to 380M too, and from 300M to 460M its dose pays there at +1.57 pp per 80M, while past 460M it buys less than +1.25 pp per 80M; in-house, removing the bonus alone reads +3.00 pp of the swap's +3.97; no sharper final is shown more exploitable; on three from-scratch lineages at a small bonus it is NOT-SEPARATED (CE-3d, 2026-11-12; Kakuna read 2026-11-18; the ent-0 control X70, 2026-11-22; the exploitability probe X71, 2026-11-23; X72, 2026-12-03; X73, 2026-12-04; X74, 2026-12-08; X76, 2026-12-19)

CE-3d continued P\* 20M with no entropy bonus and, at the bonus's weight, a pull toward a trailing copy of the policy
(a "magnet", refreshed every 2M steps: `--ent-coef 0 --magnet-kl-coef 0.05`, three seeds). It played every fork
against the same eight C0 finals with X67's cross and rule. **PASS: D +3.97 pp [+3.31, +4.63]** (90 %; 48,000 games,
all 24 cells above 50). Under the fresh-run seed floor the interval is [+1.35, +6.58], which still excludes 0.
- **The forks ended at half of C0's entropy** (`ENT-LOW`): 0.49 nats against C0's 1.01 and X67's 0.68, and still
  falling at +20M. Nothing in this loss holds entropy up.
- **The dose matches C0's** (no fork LR-MOVED: `lr_median` 0.0001005), unlike X67's.
- **The anchor is not separated from the missing bonus.** The swap adds the pull AND removes the uniform push, and
  X67 showed that less push wins. Played directly against X67's three finals the swap forks read **+1.01 pp
  [−0.12, +2.13]** (18,000 games; an interval that holds 0), and the registered reading of that is "the swap's
  gain over C0 is plausibly the lower uniform push alone". That cross is weak (it misses a true +1 pp three times
  in four), and X67 keeps a quarter of the bonus. Through C0 the swap's lead over X67's is +2.00 pp, with no
  interval.
- **Against Kakuna: KAKUNA-CONFIRMED.** In the same read as X67's (§4.15), the three swap finals against C0's
  eight on U: **+2.61 pp [+0.95, +4.28]** (90 %; CE-3d 0.5287, C0 0.5026). It is smaller than the in-house number,
  whose interval does not hold it. By panel (REPORTED): F +3.99 pp [+1.73, +6.26]; H, the held-out set of record,
  +1.24 pp [−1.18, +3.65], not resolved. Against X67's finals **+0.86 pp [−1.98, +3.71]**: not separated there
  either, so CONFIRMED beside X67's UNCONFIRMED is not evidence that the swap is the better of the two. §4.15's
  three limits apply. The label changes neither the PASS nor what it licenses.
- **The control's level: C0 against Kakuna on these panels** (by hand, REPORTED; 90 %, seed variance and a team
  sandwich): F **0.5165** [0.4951, 0.5378], H **0.4887** [0.4636, 0.5139], U **0.5026** [0.4861, 0.5191], 9,600
  games a panel over eight finals. P\* + 20M of plain training is level with Kakuna on F and H. On F the banked
  cells of another engine read 0.5130 (§3.1's X60-T bullet), +0.34 pp apart, never pooled.
- **What it does not show.** The C0 finals trained at another pin and on other days (the evidence that this does
  not matter is CPU only). A late fork with nine refreshes is not a fresh run, and nothing here measures
  cycling; exploitability, which is what the lever was proposed for, is X71's (below). One weight, one cadence.
- **The ent-0 control (X70): removing the bonus alone beats C0 by +3.00 pp, and the anchor adds a little on top
  (`ANCHOR-ADDS`).** Four forks with the bonus off and NO anchor (the swap's pin, new seeds) are the
  control the PASS named
  ([`measurements/x70_ent0_control_2026-11-13/PREREG.md`](measurements/x70_ent0_control_2026-11-13/PREREG.md) §15).
  The three swap forks beat them head to head by **+0.73 pp [+0.22, +1.23]** (90 %, Welch df 5.00; 12 cells, 96,000
  games, one look). The ent-0 forks themselves beat the eight C0 finals by **+3.00 pp [+2.48, +3.51]** (REPORTED, it
  decides nothing: "removing the entropy bonus alone, with no anchor, beats the C0 finals at this horizon"), beside
  the swap's +3.97 over the same finals (two crosses; no interval on their difference). Against X67's three finals they read +0.29 pp [−0.85, +1.43], not separated,
  in a cross that sees a true +1 pp with probability only 0.34 to 0.41. All three crosses were played on the card; the banked
  crosses beside them were played on the CPU, and the venue's effect on a cell is UNVERIFIED.
  - **The class is the registered one, by a small margin.** The lower end clears 0 by 0.22 pp, on a row variance
    set by the binomial floor (three swap forks, 2 df); under the fresh-run seed floor the interval is
    [−2.06, +3.51] and holds 0.
  - **It is not yet "the anchor".** Two labels fired. `ENT-BELOW-SWAP`: the ent-0 forks ended at 0.463–0.477 nats,
    each below every swap fork's 0.484–0.496 (≈ 0.10 nats below the swap over the first 5M steps, ≈ 0.02 at the
    end), so the verdict reads "the anchor OR its entropy level". `LR-MOVED`, all four forks: the KL controller cut
    their rate three times (median 8.372e-05, last 6.977e-05, against the swap's 0.0001005; dose rate 0.83×, one
    fork 0.76×), so the arms also learned at different rates.
  - **No fork collapsed** with no regulariser over 20M steps: the lowest ended at 0.463 nats, and all were still
    falling.
  - **Its own cross does not measure exploitability** (X71 does, below). No Kakuna game of the ent-0 forks
    was played.
- **What it moves: nothing.** X70's class licensed REGISTERING one thing first: the matched-realised-entropy arm (a
  small entropy bonus tuned to end near 0.49 nats, against the swap). **That arm's own blind draft refuses it**
  (ledger 2026-12-07): its exit `X70-IS-MATCHED` fires because X70's forks ended at 0.4718 nats, within the
  draft's 0.030 band of the swap's 0.4907, so X70's own cross already was the comparison at a matched END
  entropy, and no matched arm is trained (§6). The production recipe and BOUNDARY-1's arms are untouched.
- **Exploitability (X71): no sharper final is shown easier to exploit, and none is cleared.** Two fresh best
  responders against one final of each arm (its lowest seed), each R0's responder cut to 5M steps with the control
  recipe typed, at the swap's pin; the statistic is the gap they LEARNED over the target's own rate, minus the gap
  C0's responders learned on C0's final (+5.66 pp)
  ([`measurements/x71_exploitability_probe_2026-11-16/PREREG.md`](measurements/x71_exploitability_probe_2026-11-16/PREREG.md) §13).
  **Swap −0.59 pp [−4.12, +2.95], X67 −1.06 pp [−4.60, +2.47], ent-0 (X70) −0.67 pp [−3.76, +2.41]**
  (t intervals, df 3 / 3 / 4; 64,000 CPU games): all three `NOT-MORE-BY-BAR`, every interval holding 0. The
  registered reading: "no veto from this probe, at this probe's reach. Not a clean bill: one final, one responder
  recipe, 5M"; it moves nothing.
  - **What bounds it.** Each class is about one final, never the arm. One 5M responder on the five offense teams;
    a hole it does not find is not ruled out. A responder starts as a copy of its target, so the gap mixes
    exploitability with how fast those weights move. C0's responders learned +5.66 pp, not the +9.0 pp the design
    assumed from R0, so the +5 pp bar is most of the control's own gap. Two responders of one target differed by
    no more than game noise (the pooled spread is 0 on four pairs), which is not a measurement of zero.
- **Carried toward their plateau (X72): the networks win against Kakuna on U, P72 included; its own read could
  not resolve the dose (X74 does, below).** The three swap finals continued at their own recipe and pin in rounds of +20M
  ([`measurements/x72_swap_plateau_2026-11-25/PREREG.md`](measurements/x72_swap_plateau_2026-11-25/PREREG.md)).
  Every round's in-house cross against the round before read GAIN (+2.00, +1.78, +1.82, +1.52 pp, each 90 % ± 0.31),
  so the arm stopped at the four-round cap at 380M (`NOT-AT-PLATEAU-AT-CAP`), with the entropy floor never near
  (≈ 0.38 nats at the end) and every lineage-round `LR-MOVED` (the KL controller held the rate at 8.4e-05 or below).
  - **The decisive read:** the round-4 finals minus C0's eight against Kakuna on U, **+3.33 pp [+1.95, +4.72]**
    (90 %, `plat_U` POSITIVE; 50,400 games at one pin; F +3.49, H +3.49, P72 +3.02, each resolved). On U the arms
    score C0 0.490, the banked swap finals 0.515, X72's 0.523.
  - **The dose, unresolved in this read.** The round-4 finals minus the swap finals they grew from read `dose_U`
    +0.80 pp [−1.14, +2.73], SPANS-ZERO (registered underpowered), though in-house they beat those files by +5.71 pp
    [+5.08, +6.34] (and C0's by +7.79 [+7.00, +8.59], on the card; reported). No matched-dose control was trained,
    so "the recipe beats production at equal dose" is not shown.
  - **Play at the read pin is deterministic:** the banked swap finals re-played here reproduced their 11-18 counts
    on F and H exactly (+2.61 pp again).
  - **Exploitability:** the X71-style probe of one round-4 final reads `NOT-MORE-BY-BAR`, D −1.79 pp
    [−5.52, +1.94] (95 %); not a clean bill (one final, one 5M responder recipe), and its responder spread (0.93 pp)
    is wider than X71's.
  - **What it moved:** the round-4 finals were NOMINATED to the owner as the in-house baseline candidate (X74's
    finals now stand in their place, below); P\* stays `pstar_plateau` until the owner decides. A fresh-run swap arm
    is licensed, not registered; the lineage-level replication (C2) is X73, below; the further continuation its
    arm label licensed is X74.
- **Carried four more rounds, to 460M (X74): the dose pays against Kakuna, `DOSE-PAYS`; X74's own rounds alone are
  not shown to.** X72's three round-4 finals continued as new runs in rounds of +20M under X72's cross and rule
  ([`measurements/x74_swap_dose_2026-12-04/PREREG.md`](measurements/x74_swap_dose_2026-12-04/PREREG.md)). Every
  round's in-house cross read GAIN again, smaller than X72's (+1.30, +1.48, +0.71, +0.81 pp, each 90 % ± 0.31; as
  a sample of lineages the last two intervals hold zero), so the arm stopped at its four-round cap
  (`NOT-AT-PLATEAU-AT-CAP`), the entropy floor never near (0.36 nats at the end), every lineage-round `LR-MOVED`.
  - **The decisive read:** eighteen finals, three at each of 300M, 320M, 340M, 360M, 380M and 460M, against Kakuna
    on F, H and P72 at deals no earlier read played (64,760 games, one pin). The straight-line trend of the win
    rate on dose is **+1.57 pp per 80M [+0.81, +2.34]** (90 %, `trend_K4` POSITIVE): "on these three lineages, swap
    dose from 300M to 460M raises the Kakuna win rate on U". The arm means on U climb 0.496, 0.506, 0.505, 0.513,
    0.513, 0.530; 460M minus 300M reads +3.41 pp [+1.41, +5.42] (F +3.79, H +4.00, each resolved; P72 +2.46
    [−0.90, +5.81], not).
  - **So over this dose the in-house cross and Kakuna agree in sign on this line**, with Kakuna the smaller: the trend line rises
    +3.15 pp over the 160M where the 460M finals beat the 300M files in-house by +4.39 pp [+3.18, +5.61] (a ratio
    near 0.7, described, no interval).
  - **Not "X74's own rounds paid".** Neither half of the dose resolves alone: X74's 80M reads `step_U` +1.66 pp
    [−0.30, +3.62] and X72's 80M, on these deals, +1.75 pp [−0.21, +3.72] (+0.80 on X72's own deals). The trend
    pools both; over the five X72-era doses alone it is positive too.
  - **Confounded with a precision switch.** Past 380M the bf16 trunk no longer represented these sharpened
    policies within its gates, so X74 trained under an fp32 trunk (one lineage's first 8M excepted); the 460M arm
    is the only fp32-trained one, and the sentence reads "the dose of continued training under an fp32 trunk".
  - **In-house, the 460M finals beat X72's by +3.79 pp [+2.74, +4.85], the 300M files by +4.39 and C0's eight by
    +6.57 [+4.51, +8.62]** (on the card, reported). X72's own finals read +5.71 and +7.79 over those same 300M and
    C0 files: X74's point estimates are the lower ones on overlapping intervals, with no contrast registered, so
    no ordering against old files is claimed either way.
  - **Exploitability:** the probe of one 460M final reads `NOT-MORE-BY-BAR`, D −2.00 pp [−5.34, +1.34] (95 %),
    read before the Kakuna record; its two responders trained under fp32 where the banked ones trained under
    bf16 (disclosed). Not a clean bill.
  - **What it moves:** the three 460M finals are NOMINATED to the owner as the in-house baseline candidate in
    place of X72's; nothing is adopted and no recipe moves. It licensed a further continuation of the line, which
    was X76 (below), and a goal-(b) level read of the 460M finals, which was Z1 (below). It
    says nothing about a fresh lineage, a matched-dose control or another parent, and levels are not comparable
    across deal sets (the 380M finals read 0.523 on X72's deals and 0.513 here).
- **Carried eight more rounds, to 620M (X76): in-house the climb goes on, against Kakuna the new dose buys less than
  +1.25 pp per 80M, `DOSE-BELOW-BAR`; the dose line is closed on Kakuna grounds (2026-12-19).** X74's three
  round-4 finals were forked into new runs and trained in rounds of +20M under an fp32 trunk, with a look after
  every second round (the newest finals against the finals of 40M earlier, X72's cross and class)
  ([`measurements/x76_swap_dose_2026-12-12/PREREG.md`](measurements/x76_swap_dose_2026-12-12/PREREG.md)). All
  four looks read GAIN (+2.14, +2.10, +2.06, +1.83 pp, each 90 % ± 0.31), so the arm stopped at its eight-round
  cap (`NOT-AT-PLATEAU-AT-CAP`), the entropy floor never near (0.33–0.35 nats at the end).
  - **The decisive read:** twelve finals in four arms of three, at 440M and 460M (X74's last two rounds) and at
    600M and 620M (X76's), against Kakuna on F, H and P72 at deals no earlier read played (43,200 games, one pin).
    The late block minus the early block is **+0.34 pp per 80M of dose [−0.27, +0.94]** (90 %, `late_U`
    SPANS-ZERO, 8 df): not above zero, its upper end 0.31 under the registered +1.25 bar, both reported bootstraps
    under it. "On these lineages, swap dose past 460M buys less than +1.25 pp per 80M against Kakuna on U." The
    arm means on U are 0.537, 0.528, 0.546, 0.533, not monotone in dose; the 620M finals minus the 460M finals
    read +0.45 pp [−1.48, +2.38] and X76's last round alone −1.32 pp [−3.25, +0.60], neither resolved.
  - **In-house the same files keep winning.** The 620M finals beat the 460M finals by +4.06 pp [+2.01, +6.11],
    the 300M files by +5.08 pp [+4.38, +5.77] and C0's eight by +7.99 pp [+7.35, +8.64] (on the card, reported;
    the four looks sum to +8.13 pp, and head-to-head gains do not add across files). So past 460M the in-house
    crosses keep reading GAIN while the Kakuna slope is under the bar: on the same six files, +4.06 pp head to
    head beside +0.45 pp [−1.48, +2.38] against Kakuna. No contrast between the two meters is registered, and the
    Kakuna interval does not exclude a gain a fraction that size, so this is not "the in-house cross does not
    track Kakuna" (X76 reserved that sentence for a negative read). The from-scratch line shows the same pattern
    at its late dose (X75, §4.17). G1 (below) measured both meters on these files: against fixed references the
    late dose is flat in-house too.
  - **It is not "dose does nothing", not harm, and not a reading of X74.** The interval admits up to +0.94 pp per
    80M; the read was registered to see a true +1.25 pp per 80M 89 to 97 % of the time at the spread it ran at and
    not to resolve +0.5. X74's `DOSE-PAYS` is about 300M to 460M and stands; the two rates' intervals overlap
    ([+0.81, +2.34] and [−0.27, +0.94]) and no contrast between them is registered. It closes more dose on three
    lineages of one parent, not the swap as a lever.
  - **Exploitability:** the probe of one 620M final, a policy trained to a lower entropy than any banked
    final, reads `NOT-MORE-BY-BAR`, D −3.01 pp [−6.12, +0.09] (95 %), read before the Kakuna record; its two
    responders trained under fp32, as X74's did (disclosed). Not a clean bill.
  - **What it moves:** nothing is nominated (`KEEP`): X74's 460M finals stay the candidate before the owner, and
    the 620M finals are reported as stronger in-house and not shown stronger outside. No further continuation of
    these lineages is registered for strength against Kakuna; X77, registered blind on 2026-12-18 to continue
    them only on a `DOSE-PAYS`, is RETIRED and never launched. The goal-(b) level read of the 460M finals is Z1
    (below).
- **The 460M finals' own level (Z1 / Z2, 2026-12-20): goal (b) MET by a network alone, in this regime,
  `GOAL-B-MET-IN-REGIME`.** X74's three round-4 finals and P\* played Kakuna on F, H, P72 and home72 at deals no
  read had played (unit seeds 400–459, 19,200 games, one pin, one look;
  [`measurements/z12_nominated_level_2026-12-19/PREREG.md`](measurements/z12_nominated_level_2026-12-19/PREREG.md)).
  - **Z1:** the three files' mean win rate on U is **52.36 % [50.54, 54.18]** (95 %, the files fixed, the games
    clustered on teams, the wider of two schemes), its lower end 0.54 pp over 50; with the files treated as a sample
    of lineages the interval is [50.12, 54.60] (reported). "Against Kakuna, on teams they never trained on and at
    deals no earlier read played, these three files win more than half their games", always with its regime
    (checkpoint 34, greedy, pin `15136b616`, the panels' 216 teams). Narrow: by panel F 54.0 %, H 53.7 %, P72 49.4 %
    (SPANS-HALF), and two of the three files' own intervals hold 50 %. Pooled with the same files' two earlier,
    non-blind deal sets, 52.71 % [51.19, 54.24] (described).
  - **Z2, reported:** on home72 63.69 % [60.46, 66.93], a familiarity premium of +11.33 pp [+7.74, +14.92];
    P\*'s on the same deals +8.11 pp, the difference +3.22 pp [−0.43, +6.87] (`PREMIUM-NOT-SEPARATED`: the swap
    line's Kakuna gain is not shown to be larger on unfamiliar teams than on familiar ones, nor smaller). Against
    P\* on the same deals the finals lead +3.64 pp [+1.67, +5.61] on U and +6.86 pp [+3.74, +9.98] on home72
    (files fixed; with P\* one file the rule's two-way intervals span zero). These are four files, not "the swap
    beats the entropy bonus at matched dose" (P\* is 180M younger).
  - **What it moves:** STATUS §1 goal 2b reads "MET by a network alone, in this regime"; it is the strongest argument
    for the nomination before the owner and adopts nothing (`baselines.json` does not move). Not licensed: "the swap
    recipe meets goal (b)", "each file clears 50 %", anything about another opponent, "goal (b) is finished".
- **Calibrated against Kakuna (G1 REF-CAL, 2026-12-20): a cross against FIXED references on unfamiliar teams
  tracks Kakuna on these files, `TRACKS`; the two-tier plateau test reads the line `TRANSITIVE_IMPROVEMENT`.**
  The 47 files with a banked Kakuna rate on U (C0, the swap line from 300M to 620M, BOUNDARY-1's control lineages)
  each played seven frozen references (X67's and X70's finals) with both sides on the U panels, 329 cells × 500
  pairs a panel ([`measurements/g1_refcal_2026-12-19/PREREG.md`](measurements/g1_refcal_2026-12-19/PREREG.md)).
  A file's Kakuna rate rises with its in-house score: **+0.545 Kakuna pp per in-house pp [+0.293, +0.724]** over
  the swap file-reads (90 %); its point is positive on each lineage, each panel and with any one read left out. The cross
  predicts X76's late dose at +0.12 pp per 80M and BOUNDARY-1's at +0.77 per 100M, both under the bars Kakuna read
  them against, and no contradiction fires at 99 %. Against these fixed references X76's late dose is flat in-house
  too (+0.22 in-house pp per 80M on U, −0.01 on pool teams), where its predecessor crosses read `GAIN`: on these
  files the predecessor cross, not in-house play as such, parted from Kakuna (described; no registered contrast).
  On pool teams the same cross ranks the files almost as U does (correlation 0.96, slope 0.26). Limits: an in-sample fit on three lineages of one parent (G2 was not run; G3's gate
  read `NOT-SEPARATED`, so its Kakuna read was not played), and BOUNDARY-1's in-house trend converts above its Kakuna rate
  (+0.77 against +0.04, not a contradiction). Step (a): Tier 1 read `GAIN` at nearly every check from 440M to
  620M, and the cycle monitor's counted verdict left two lineages `TRANSITIVE_IMPROVEMENT` and one `CONTINUE` (its
  620M cycling size 0.0036 pp over the 1.7 pp bar's edge). Both tiers compare a lineage with its own past, so
  "transitive" here is not "better against outsiders". [MEASURED · in-house against Kakuna · 47 files ·
  ledger 2026-12-20 · *G1 REF-CAL ENDS*]
- **Held to six banked Kakuna contrasts outside that fit (H2 XCAL, 2026-12-24): `NOT-CONTRADICTED`, the absence of a
  gross failure and not a calibration.** For BOUNDARY-1's breadth factor at 50M and width factor at 100M (Z3's records)
  and for D1, D3, N1-P and X60-T against C0, the banked Kakuna contrast minus G1's slope × the in-house contrast is
  −0.31 to +2.13 Kakuna pp, and no 99 % interval excludes 0 (the tightest [−1.82, +2.34], the widest [−1.98, +6.35]).
  Six tests at 99 % call a cross as good as G1 measured about 1 time in 16; the read sees a cross off by 4 Kakuna pp on
  its four tightest contrasts and by 6 on D1 or D3, and a 2 pp discrepancy only 9 to 48 times in 100. The first slope
  outside the references' family is positive: +1.03 Kakuna pp per in-house pp across BOUNDARY-1's twelve 50M files on
  forum teams, 90 % [+0.74, +1.27], on files that score 26 to 36 % in-house, far below the range G1's slope was fitted
  on. So the cross MAY be registered as the gate of a fork lever in a from-scratch family, that registration fixing its
  own rule; G1's licence in the swap family (H1's and COOL's gates) is unchanged. Described, deciding nothing: all four
  team levers' discrepancies are positive, and N1-P's and X60-T's finals are behind C0 in-house on forum teams (−1.02
  and −0.94 in-house pp, intervals excluding 0) where their Kakuna reads hold 0. Limits: C0's cells repeated G1's games
  (the levers' control was known before play); each leg was played as two engine sessions on the CPU, and the wide and
  narrow BOUNDARY-1 files met the references in different sessions (forward-pass numerics argued, not measured).
  [MEASURED · in-house against banked Kakuna · 49 files, six contrasts · ledger 2026-12-24 · *H2 XCAL reads*]
- **On from-scratch lineages (X73): NOT-SEPARATED.** One +20M swap fork and one unchanged fork of each of Segment B's
  three candidates (BOUNDARY-1's control runs at 300M, `ent_coef` 0.0125, still climbing), at their own pin; each
  swap fork played its own unchanged fork, 3 × 16,000 mirrored pairs on the card
  ([`measurements/ent_stack_2026-11-28/PREREG.md`](measurements/ent_stack_2026-11-28/PREREG.md) §17).
  **D −0.13 pp [−1.59, +1.34]** (90 %): "the swap adds less than +1.34 pp at +20M on these lineages".
  - **Two labels qualify it.** `SAMPLE-WIDER`: the three paired leads spread with an SD of 1.54 pp, twice the
    registered floor's 0.76 (built from P\*'s forks), so the screen ran where it sees a true +1 pp about 0.4 of the
    time, not the registered 0.66–0.81. `SIGN-SPLIT`: +1.31 [+0.85, +1.77], +0.06, −1.75 [−2.21, −1.29] pp by
    parent. One fork pair per parent cannot tell fork luck from a lever that depends on the parent.
  - **Reported:** the unchanged forks gained +3.6 to +3.9 pp on their parents in 20M (the parents were not at a
    plateau), the swap forks +5.1 / +3.2 / +1.2; the swap forks ended at 0.40–0.42 nats, the floor never near.
  - **What it moves:** the swap's gains stay a P\* result; no further swap fork of these parents is queued; X72's
    POSITIVE without an X73 `STACKS` carries no recipe proposal. It is not "the swap does nothing", and it says
    nothing about P\* or Kakuna.

[`GOAL-B-MET-IN-REGIME` (registered) · Kakuna on F, H and P72 (home72 reported) at unit seeds 400–459, engine E6 at pin `15136b616`, rule `b1_kakuna`, regime `eb565bf20ca656ed`, 95 % files-fixed team-clustered interval; three files of one parent, P\* one file · ledger 2026-12-20 · *Z1 reads `GOAL-B-MET-IN-REGIME`*; [`measurements/z12_nominated_level_2026-12-19/record/verdict.json`](measurements/z12_nominated_level_2026-12-19/record/verdict.json)]
[NOT-SEPARATED (registered) · in-house head to head, forks and play at pin `15136b616` on the card, one fork pair per parent · ledger 2026-12-04 · *X73 (ENT-STACK) ENDS `NOT-SEPARATED`*, *Method: forks of from-scratch candidates spread far more*]
[`DOSE-BELOW-BAR` (registered) · Kakuna on F, H and P72 at unit seeds 180–239, engine E6 at pin `15136b616`, rule `b1_kakuna` at 0.90, regime `5840e458780b1586`, a contrast of two blocks of six finals in pp per 80M; three lineages of one parent, all the separating dose under an fp32 trunk; in-house crosses at tag `ce3d-pin-333a73dd` on the card, REPORTED; probe at X71's play commit `62c4fe05`, CPU · ledger 2026-12-18 and 2026-12-19 · *X76 ENDS*, *X76's decisive Kakuna read, RECORDED*, *For goal 3, on the swap line past 460M*; [`measurements/x76_swap_dose_2026-12-12/record/kakuna_read.json`](measurements/x76_swap_dose_2026-12-12/record/kakuna_read.json)]
[MEASURED · Kakuna on F, H and P72 at unit seeds 60–119, engine E6 at pin `15136b616`, rule `b1_kakuna` at 0.90, a dose trend over six arms; in-house crosses at tag `ce3d-pin-333a73dd` on the card; probe at X71's play commit `62c4fe05`, CPU; X74's rounds under an fp32 trunk · ledger 2026-12-07 and 2026-12-08 · *X74 ENDS*, *X74's decisive Kakuna read*]
[MEASURED · Kakuna on F, H and P72, engine E6 at pin `15136b616`, rule `b1_kakuna` at 0.90; in-house crosses at tag `ce3d-pin-333a73dd` on the card; probe at X71's play commit `62c4fe05`, CPU · ledger 2026-12-02 and 2026-12-03 · *X72 ENDS*, *X72's decisive Kakuna read*]
[MEASURED · in-house best-response gap, CPU, greedy; responders at tag `ce3d-pin-9e97cad5`, targets at pin `f4b25238` (C0, X67) and tag `ce3d-pin-9e97cad5` (swap, ent-0) · ledger 2026-11-23 · *X71 the exploitability probe of the entropy arms: all three arms `NOT-MORE-BY-BAR`*]
[MEASURED · in-house head to head, forks at tag `ce3d-pin-9e97cad5` vs C0 at pin `f4b25238`, played at tag `ce3d-pin-333a73dd`, CPU · ledger 2026-11-12 · *CE-3d the trailing-magnet screen: PASS*]
[MEASURED · in-house head to head, both arms forks at tag `ce3d-pin-9e97cad5`, played at tag `ce3d-pin-333a73dd` on the card; the crosses against C0's and X67's finals REPORTED · ledger 2026-11-22 · *X70 the ent-0 control of the trailing-magnet screen: `ANCHOR-ADDS`*]
[MEASURED · Kakuna on F and H, engine E6 at pin `15136b616`, rule `b1_kakuna` at 0.90; C0's level DESCRIPTIVE · ledger 2026-11-18 · *The Kakuna read of the banked entropy finals, RECORDED*]

### 4.17 From scratch at 50M: procedural teams in half the pool are behind in-house and stopped; width 256 is not stopped and not read; the trunk readout and five epochs at matched dose are each not ahead and stopped; the control's three runs at 300M, NOT-PLATEAUED, read SPANS-ZERO against P\* on Kakuna, and carried to 350M as forks their dose buys less than +1.2 pp per 100M there (BOUNDARY-1, 2026-11-18 and 2026-11-30; Q6-N, 2026-11-24; Q5-N, 2026-11-25; X75, 2026-12-14); a plain network without our hand-built knowledge, to 100M (PLAIN-1, 2026-12-28)

BOUNDARY-1 trains twelve fresh runs in a 2 × 2: width (`d_model` 128 against 256) × team breadth (the pool against
half `n1_proc_v1` procedural teams), three seeds a cell, every run at `ent_coef` 0.0125, registered to 100M. Its 50M
look plays the twelve against each other and asks one thing of each factor: is it behind by more than 2 pp on its
harm view? It reads no gain.
- **Breadth: STOP-HARM, HF −5.18 pp [−8.35, −2.01]** (90 %, 8 df; HF is half home72, half forum72; 270,000 games).
  The breadth arms lose to the pool arms on the pool's teams (home72 −7.97 pp [−11.10, −4.84]) and do not make it
  back on the forum's (forum72 −2.40 pp [−5.62, +0.83]). The breadth arms end at 50M.
- **The stop is a 50M fact and a thin one.** STOPPED-FOR-HARM at 50M is not a LOSS at 100M and says nothing about
  100M: a factor that starts slowly is stopped and never read. The interval's upper end is 0.0138 pp past the bar;
  with the team variance added it is −1.99, which would read CONTINUE (REPORTED; it acts on nothing). The
  interval's width comes from one arm, WB, whose three runs read 44.59, 38.16 and 47.37 where the other arms'
  spreads sit at the floor.
- **Breadth's rows on P72, H, U and N hold its own training teams** (P72 +3.72 pp [+0.63, +6.81]) and are not
  generalisation; forum72 is the one unfamiliar panel those arms have not seen.
- **Width: CONTINUE, which is no class.** N −0.37 pp [−3.32, +2.57]; W against C alone +1.71 pp [−1.48, +4.90]
  (4 df, REPORTED). The interaction is NOT-SHOWN (N −4.61 pp [−10.85, +1.63]), which is not additivity.
- **The width factor is width plus half the learning rate.** The KL-adaptive controller holds the wide arms at
  ×0.473 [0.451, 0.495] of the narrow arms' rate over 25M to 50M at an equal summed KL (×1.015 [0.995, 1.035]);
  their resized trunk tensors moved ×0.443 as far per weight between 30M and 50M (REPORTED, 9 df).
- **At 75M and 100M the survivor is REPORTED, with no class (2026-11-21).** C and W trained on to 100M, three
  runs each, and played each other at both steps (9 cells a panel, 45,000 games a look). W minus C at 100M:
  **+0.39 [−3.55, +4.32] pp on N**, −0.31 [−3.64, +3.02] on U, +1.08 [−3.52, +5.69] on home72, +0.15 [−3.07, +3.37] on forum72 (90 %, 4 df); at 75M +0.80 [−2.27, +3.86] on N and
  −0.76 [−3.83, +2.30] on U. Every interval of both looks spans zero. `NO-CLASS` is not a null and not "no effect": three runs against three have a
  half-width of at least 3.06 pp, the 50M, 75M and 100M rows read the same six runs, and the factor is still
  width plus the lower learning rate (no learning-rate report exists for these two looks).
- **What it moves.** Nothing by class. No factor is adopted or carried forward; the wide arm is not retired and
  not continued past 100M. The owner's 72-hour veto window ended 2026-11-24 21:13 PST with no ruling, so the
  registered default acted: the control's three runs are the candidates and continued toward their plateau (next
  bullet). No recipe,
  baseline or production config moves, and procedural teams as a training lever are not retired by it.
- **Against Kakuna, where each factor was decided in-house (Z3, 2026-12-21): both `LEVEL-POINT-DOWN`, so no factor
  is forked (`G4-NO-FORK`).** BOUNDARY-1's own registered Kakuna meter was never played; Z3 played its confirming
  contrasts on the files that exist
  ([`measurements/z3_b1_factors_kakuna_2026-12-19/PREREG.md`](measurements/z3_b1_factors_kakuna_2026-12-19/PREREG.md)).
  Breadth at 50M on F (the twelve 50M files): **−1.13 pp [−4.02, +1.76]** (90 %); width 256 at 100M on U (C's and
  W's six 100M files): **−0.52 pp [−3.90, +2.87]**; each SPANS-ZERO with its point not above zero. Reported:
  breadth at width 128 (Br − C) +1.67 pp [−1.85, +5.18], at width 256 (WB − W) −3.93 pp [−10.46, +2.61], their
  interaction −5.59 pp [−11.37, +0.18]; width at 100M by panel F −0.09, H −2.06, P72 +0.58 pp, all SPANS-ZERO. The
  cells spread wide (a seed SD of about 2.7 pp at 50M and 1.9 pp at 100M, where the registration assumed 1 to 3), so
  the read sees about ±4 pp, not ±2. The in-house signs and the Kakuna points agree here (breadth on F −2.40
  in-house, −1.13 against Kakuna; width on U −0.31 and −0.52), described, with no contrast between the meters.
  What it moves: by the PREREG's Amendment 1, fixed before the read, neither factor passes, so the review's G4
  (one from-scratch factor carried one more leg) is not registered. It is not "the factor is behind", it changes no
  BOUNDARY-1 verdict, and width is still width plus about half the learning rate.
- **The candidates against P\*: SPANS-ZERO, on three NOT-PLATEAUED files; P\* stands (2026-11-30).** The control's
  three runs trained on in 50M legs to the registered bound of 300M (124.64 GPU-h) and never read a plateau: all
  75 in-house plateau checks from 60M to 300M read `GAIN`, so each stopped at the bound still Tier 1 `CLIMBING`.
  Their 300M finals and P\* then played Kakuna on unfamiliar teams (U: `heldout72_hpfix`, forum72, p72; 8,640
  games, the four files on the same deals). **The candidates' mean minus P\*: +2.79 pp [−1.78, +7.37]** (90 %,
  2 df, NOT-PLATEAUED; by panel +0.69, +3.15, +4.54; the candidates 0.500 / 0.486 / 0.507 on U, P\* 0.470).
  - **The read is weak, and +2.79 pp is its point estimate, not a finding.** P\* is one run, so the rule charges it
    the candidates' seed variance on 2 df. As registered, it reads a true +4 pp POSITIVE about one time in five
    and a true +6 pp half to three-quarters of the time. A real gain of this size would mostly read SPANS-ZERO,
    and so would no difference: the read does not tell them apart.
  - **By its registration it is never quoted as "equal to P\*" or "no gain"; with an interval that spans zero it
    is not a gain either.** P\* stays the named baseline; the registry and production do not move.
  - **REPORTED, classed by no rule:** with the four files held fixed (no seed term) the standard error is 1.30 pp,
    and the two bootstraps read [+0.35, +5.20] and [+0.23, +5.33]. That is the narrower question "these three
    files against this P\* file, on other teams", and a seed bootstrap cannot resample a one-run arm. It decides
    nothing.
  - **What it cannot say.** It compares files, not recipes: P\* is another lineage at `ent_coef` 0.05 and 280M,
    the candidates are from scratch at 0.0125 and 300M, and nothing is matched. It is not a read of this
    lineage's plateau, which is not known to exist: the runs were still climbing in-house at the bound. Tier 2
    of the plateau rule (the cycle monitor, the panel) was not run.
- **Carried past 300M as forks (X75): the dose buys less than +1.2 pp per 100M against Kakuna, `DOSE-BELOW-BAR`;
  the dose line is closed on Kakuna grounds (2026-12-14).** Each candidate's 300M final was forked into a new run
  at its own recipe, pin and seed and trained in 50M legs. Two lineages reached 400M still climbing in-house
  (every 10M check a `GAIN`); lineage 5102 stopped at 350M when the startup compile gate refused its relaunch at
  an interval restart, so the read round is the mark all three reached, 350M. The lineages' files at 200M, 250M,
  300M and 350M then played Kakuna on U at fresh deals (54,000 games with X72's three round-4 swap finals beside
  them). **The straight-line trend of the win rate on dose: +0.04 pp per 100M [−1.11, +1.18]** (90 %, 8 df); the
  four arms score 0.496, 0.484, 0.497, 0.492 on U. X75's own leg (350M minus 300M) reads −0.53 pp [−2.62, +1.57]
  and the dose the parents had already trained (300M minus 200M) +0.14 pp [−2.00, +2.28].
  - **What it closes.** No further leg of these lineages is registered for strength against Kakuna. These files
    are stronger in-house (each lineage's 350M node beat its 300M node, as every check since 60M had) and not
    shown stronger against Kakuna: on this line the in-house plateau check does not track the goal meter, where
    on the swap line it agreed in sign (§4.16).
  - **The margin is thin, and it is not "dose does nothing".** The interval's upper end is 0.024 under the bar and
    both reported team bootstraps reach the bar ([−1.17, +1.20], [−1.33, +1.40]); the analytic interval decides,
    as registered. Read at 350M instead of 400M, the read was registered to see a true +1.2 pp per 100M as
    `DOSE-PAYS` 0.38 of the time and a true +2 pp 0.84.
  - **Its in-house end crosses (played 2026-12-18, reported, deciding nothing):** the forks' end files (400M on
    two lineages, 350M on the one a compile gate stopped) read +2.78 pp [−0.67, +6.22] over the three parents'
    300M finals (90 %, three lineages as a sample; each fork beat its own parent, 54.1 to 56.9); against X72's
    round-4 swap finals the end files read −0.80 pp [−5.27, +3.68] and the 300M finals −2.87 pp [−4.08, −1.66],
    the last agreeing in sign and size with the Kakuna read's −2.94 pp for the same two file sets. The
    registered transfer ratio (the Kakuna trend over the in-house gain) is about 0.01 under either dose
    convention, with no interval and both terms' intervals holding zero: its terms do not cover one dose.
  - **REPORTED, classed by no rule that decides:** on the same deals the from-scratch files score below X72's
    nominated swap finals (0.527 on U), by −3.47 pp [−5.51, −1.43] at 350M and −2.94 pp [−5.02, −0.87] at 300M
    (90 %, 4 df). Three files of one parent a side, at another pin, precision history and dose: not "the
    from-scratch recipe loses to the swap".
  - **What it cannot say.** Nothing about 400M (those two finals played no Kakuna game), about an in-place
    continuation (the dose past 300M was trained in forks), about the recipe, or about these lineages as
    parents for a lever's replication, which stays open. The registration's three in-house end crosses were not
    played. Lineage 5102's precision is a question for a registration of its own.
- **The flat policy tower retired: STOPPED-AT-50M (Q6-N, 2026-11-24).** One fresh cell of three runs whose move
  chooser reads the trunk through one learned query (`--policy-readout trunk`, 40.7 % fewer parameters) played C's
  three banked runs at 50M (9 cells, 45,000 games): **fresh minus C on N −0.68 pp [−3.74, +2.39]** (90 %, 4 df;
  every view's interval spans zero, H the lowest at −1.43 [−4.50, +1.63]). CONTINUE needed an estimate above +0.005 pp,
  so the cell stops at 50M with no class; it is not HARM-AT-50M. Both cells' seed spreads sit under the 1.76 pp floor
  (the fresh cell's ≈ 0.35 pp, as tight as C's), so the half-width is the floor's 3.06 pp. It is not a LOSS, not
  "no effect" and not a retirement: a slow starter can still win later, nothing is read at 100M, and production's
  tower does not move. Its step is ≈ 3–4 % slower than C's despite the smaller network.
- **Five PPO epochs at matched dose: STOPPED-AT-50M (Q5-N, 2026-11-25).** One fresh cell of three runs making five
  passes over each rollout at twice the starting learning rate (`--n-epochs 5 --lr 6e-4`: the control's starting
  dose, under the same live KL controller) played C's three banked runs at 50M (9 cells, 45,000 games): **fresh
  minus C on N −1.54 pp [−4.99, +1.91]** (90 %, 4 df; every view's interval spans zero, home72 the lowest at −2.57
  [−6.79, +1.65], P72 the one above zero at +0.47). CONTINUE needed an estimate above +0.005 pp, so the cell stops
  at 50M with no class; it is not HARM-AT-50M. Unlike Q6-N's, this cell's three seeds spread wider than the 1.76 pp
  floor (run means 50.8 / 48.1 / 46.5 on N, SD 2.18 pp on 2 df: not evidence about the lever), so the half-width is
  3.45 pp. The movement matched as registered: the dose ratio is 1, the last-epoch KL sits inside the controller's
  band, and both cells end three rungs under their starting rate. Realised entropy, an outcome, is lower (0.507
  against C's 0.578 nats over 10M to 50M). A step costs 0.69 of C's over 10M to 50M, not the 0.59 its first 2M
  showed: halving the update saves a fixed ≈ 21 s a rollout while the collect grows. It is not a LOSS, not "no
  effect" and not a retirement: **a tie keeps ten epochs**, the cell cannot adopt five for their speed (showing "no
  worse within 2 pp" needs about ten runs an arm), nothing is read at 100M, and the matched-GPU-time cross, a 100M
  item, is not played.
- **A plain network without our hand-built knowledge (PLAIN-1, 2026-12-28): `BEHIND-CLOSING`.** Three fresh runs of a plain entity transformer (256 wide
  × 3 rounds, 3,870,564 parameters, our 32 history tokens kept; no damage operator, edges, beliefs, usage priors or threat seats; the observation's few hand-made columns kept) against C, at C's
  pin and recipe. A step costs it 0.65 of ours, so equal GPU time sets its 70, 85 and 100M steps against our 47, 57 and 67M: **−5.60 pp [−8.68, −2.52] on U**
  (90 %, 4 df). The deficit belongs to the specialised bundle, including the information in `h` and `r`; never to the physics or to the priors alone.
  - At equal steps: −9.80 pp [−12.86, −6.74]. That gap shrinks by 1.64 pp a doubling [+0.15, +3.14], a thin sign that rests on the points after 50M, and
    at equal games its straight-line projection is still under zero at 300M steps (−7.31 [−11.54, −3.08]; the per-game label is the not-closing one).
  - REPORTED: against W, our design at the same width and depth, −8.20 pp [−11.26, −5.13] at 100M steps each; our own 67M to 100M is worth +3.41 pp
    [+0.35, +6.48] on U; at equal steps the gap is smaller on home72 (−5.71) than on U (−8.42).
  - In-house, from scratch, to 100M steps, three seeds a side. It adopts nothing and says nothing against Kakuna, about a larger plain network, about which
    part of the bundle earns the lead, or that specialisation has no ceiling (a head start is largest early). It is the from-scratch test §4.9's toy,
    smaller and without history, could not be.

[MEASURED · in-house head to head among the twelve runs' 50M checkpoints, and among C's and W's six at 75M and at 100M, at pin `15136b616`, CUDA · ledger 2026-11-18 · *BOUNDARY-1's 50M look, PLAYED*; ledger 2026-11-21 · *BOUNDARY-1's survivor looks at 75M and 100M, PLAYED*; [`measurements/boundary1_scratch_2026-11-09/PREREG.md`](measurements/boundary1_scratch_2026-11-09/PREREG.md) §18]
[`LEVEL-POINT-DOWN` ×2 (registered) · Kakuna, breadth on F at 50M (regime `3a44637480dfe027`) and width on U at 100M (regime `5840e458780b1586`), unit seeds 460–579, engine E6 at pin `15136b616`, rule `b1_kakuna` at 0.90; three runs a cell; G4 by Amendment 1 · ledger 2026-12-21 · *Z3 reads both factors `LEVEL-POINT-DOWN`*; [`measurements/z3_b1_factors_kakuna_2026-12-19/record/verdict.json`](measurements/z3_b1_factors_kakuna_2026-12-19/record/verdict.json)]
[MEASURED · Kakuna on U (H, F, P72), engine E6 at pin `15136b616`, rule `b1_kakuna` at 0.90, regime `5840e458780b1586`; NOT-PLATEAUED; the files-fixed figure and the bootstraps DESCRIPTIVE · ledger 2026-11-30 · *BOUNDARY-1's candidates against P\* on Kakuna, RECORDED*; [`measurements/boundary1_scratch_2026-11-09/PREREG.md`](measurements/boundary1_scratch_2026-11-09/PREREG.md) §18 slot S9, [`record/plateau_pstar/record.json`](measurements/boundary1_scratch_2026-11-09/record/plateau_pstar/record.json)]
[`DOSE-BELOW-BAR` (registered) · Kakuna on U (H, F, P72), engine E6 at pin `15136b616`, rule `b1_kakuna` at 0.90, regime `5840e458780b1586`, unit seeds 120–179; three lineages, the dose past 300M trained in forks; the lead contrasts, the bootstraps and the in-house end crosses (on the card at that pin) REPORTED · ledger 2026-12-14 · *X75's decisive Kakuna read, RECORDED*; ledger 2026-12-18 · *X75's three end crosses*; [`measurements/x75_b1_dose_2026-12-07/PREREG.md`](measurements/x75_b1_dose_2026-12-07/PREREG.md) §8 and Amendment 1, [`record/kakuna_read.json`](measurements/x75_b1_dose_2026-12-07/record/kakuna_read.json)]
[MEASURED · in-house head to head, Q6-N's three 50M checkpoints against C's, at pin `15136b616`, CUDA · ledger 2026-11-24 · *Q6-N the flat policy tower retired, the 50M look: STOPPED-AT-50M*; [`measurements/q6n_policy_readout_fresh_2026-11-20/PREREG.md`](measurements/q6n_policy_readout_fresh_2026-11-20/PREREG.md) §13]
[MEASURED · in-house head to head, Q5-N's three 50M checkpoints against C's, at pin `15136b616`, CUDA; the meters REPORTED from the runs' own logs · ledger 2026-11-25 · *Q5-N five PPO epochs at matched dose, the 50M look: STOPPED-AT-50M*; [`measurements/q5n_epochs_fresh_2026-11-20/PREREG.md`](measurements/q5n_epochs_fresh_2026-11-20/PREREG.md) §13]
[`BEHIND-CLOSING` (registered) · in-house head to head, PLAIN-1's three runs against C's (and W's, REPORTED), at pin `15136b616`, CUDA, 495,000 games · ledger 2026-12-28 · *PLAIN-1 ENDS*; [`measurements/plain1_2026-12-24/PREREG.md`](measurements/plain1_2026-12-24/PREREG.md) §15, [`record/`](measurements/plain1_2026-12-24/record/)]

---

## 5. Retired hypotheses

| hypothesis | retired by |
|---|---|
| The unseen-team drop is the replay POPULATION (H4) | forum and procedural teams drop as far (X37a stage 2) |
| Unseen teams are simply WEAKER | matched on team strength the piloting gap stays (TSR) |
| The opponent's hidden MOVES are THE binding constraint on honest search | REFUTED by Tier 1, in both builds (§4.7) |
| An archive of past selves holds holes a league would repair | X55's flat top; A1 NULL (§4.10) |
| Pool FRESHNESS binds S at the plateau | SPRT: 3× the promotions, S −0.25 pp (§4.11) |
| The opponent's choices, judged by our network or a human model, make search pay | stage 1c NOT DETECTED on every arm; HOM-NONE (§4.7) |
| Plain training past 380M keeps lifting goal (b) | X26c FLAT (§3.1) |
| Better policy-side beliefs are a strength lever at this maturity | the knock-in forks NULL; the prior mix NOT DETECTED (§4.5, §3.1) |
| 10⁴ procedural teams at share 0.5 lift human-built-team piloting at the plateau within 20M (N1 at the plateau) | N1-P NULL: F +0.55 [−1.26, +2.36], 5 seeds (§3.1; effects beyond ±3 pp only) |
| 2,295 human-built ladder teams at share 0.5 lift unfamiliar-team piloting at the plateau within 20M (H-TEAMS at the plateau) | X60-T NO-TRANSFER: F −0.23 [−1.95, +1.49], 8 seeds, with the corpus's own teams +1.69 in-house (§3.1; this six-seen, loser-enriched slice and effects beyond ±3 pp only) |

The flywheel-era retirements (fold dose, length, team count, budget, teacher quality, the architecture account) are
retired for the fold-gift question only; they live in the last full text (§0) and the ledger (2026-09-05 / 06).

**A retired hypothesis stays retired at the power it was retired with**: a NULL at ±2 pp rules out effects above
±2 pp, not above zero.

---

## 6. Open questions

> The ranked queue is [`EXPERIMENT_BACKLOG.md`](EXPERIMENT_BACKLOG.md); builds are in
> [`../ops/TASK_BACKLOG.md`](../ops/TASK_BACKLOG.md). Each question below names the read that answers it.

**In flight** (what runs now, and its progress: [`../STATUS.md`](../STATUS.md) §2)

No read is playing on the CPU lanes now. The Kakuna read of the entropy finals finished 2026-11-18 (§4.15, §4.16).
BOUNDARY-1's survivor ended on 2026-11-21 (C's and W's six runs at 100M and both survivor looks, §4.17). X70's
window (four forks and three crosses on the card) ran 2026-11-21 to 11-22 and is read (§4.16); the card then went
to the next armed window chains (STATUS §2's rows). Q6-N's window ran 2026-11-23 to 11-24 and Q5-N's 2026-11-24 to 11-25; both are
read, STOPPED-AT-50M (§4.17). Segment B, the continuation of BOUNDARY-1's control runs, ran on the card from
2026-11-25 to 2026-11-30 and ended at its 300M bound with every run NOT-PLATEAUED; its candidates' read against P\*
on Kakuna is recorded, SPANS-ZERO (§4.17). X72 ran four rounds on the card from 2026-11-30 to 2026-12-02 and its
Kakuna read and probe were read on 2026-12-03 (§4.16). X73 (ENT-STACK), the swap on Segment B's three candidates
paired by parent, ran on the card from 2026-12-03 to 2026-12-04 and is read, NOT-SEPARATED (§4.16). A3′ ran on the
card on 2026-12-04 and is read, NO-FALL (§4.10). X74 trained on the card from 2026-12-04 to 2026-12-07 (four rounds, each
cross a `GAIN`, stopped at its cap) and its probe and Kakuna read were read on 2026-12-07 and 2026-12-08,
`DOSE-PAYS` (§4.16). X75 trained on the card from 2026-12-08 to 2026-12-12 (two lineages to 400M, one stopped at 350M
by a compile-gate refusal, so its read round is L = 1) and its Kakuna read was recorded on 2026-12-14,
`DOSE-BELOW-BAR` (§4.17); its three reported end crosses were played on the card on 2026-12-18. X76, the
continuation of X74's lineages past 460M, trained on the card from 2026-12-12 to 2026-12-18 (eight rounds, its four
looks each a `GAIN`, stopped at its cap); its probe was read on 2026-12-18 and its Kakuna read recorded on
2026-12-19, `DOSE-BELOW-BAR` (§4.16). X77, registered blind on 2026-12-18 to carry those lineages past 620M only if
X76 read `DOSE-PAYS`, is RETIRED and was never launched (ledger 2026-12-19). The 460M finals' level against Kakuna
was read on the CPU lanes from 2026-12-19 to 2026-12-20, `GOAL-B-MET-IN-REGIME` (Z1, §4.16). G3 SIXES
([PREREG](measurements/g3_sixes_2026-12-20/PREREG.md)), registered blind on 2026-12-20, trained three +20M forks of
those finals with half of both sides' teams from the recombined-sixes corpus and read `NOT-AHEAD` on 2026-12-21 (its
gate `NOT-SEPARATED`, no Kakuna game; §3.1). Z3, BOUNDARY-1's two from-scratch factors against Kakuna, was read on the
CPU lanes on 2026-12-21, both `LEVEL-POINT-DOWN`, `G4-NO-FORK` (§4.17).

H1 OPP-T ([PREREG](measurements/h1_opp_t_2026-12-21/PREREG.md)), registered blind on 2026-12-21, trained three +20M forks
of the same finals against pool opponents sampling at temperature 0.5 (its third fork resumed after the GPU fault of
2026-12-21) and read `NOT-AHEAD` on 2026-12-24 (its gate `NOT-SEPARATED`, no Kakuna game; §3.1). H2 XCAL, registered with
it, read `NOT-CONTRADICTED` the same day (§4.16).

**Read: COOL, `CANDIDATE (U NOT RESOLVED)`** ([PREREG](measurements/cool_2026-12-22/PREREG.md) §16; ledger 2026-12-28; §3.1):
the same finals +20M with the learning rate decayed to 1e-6 lead the control in-house and are NOT shown ahead of it against
Kakuna on U. The label licenses the long large-batch run (BATCH-LONG) or a larger read; neither is registered, an
exploitability probe is a veto before any nomination, nothing is adopted and no baseline moves.

**Read: X78, the advantage filter, `NOT-SEPARATED`, `LEARNS-LESS-PER-GAME`** ([PREREG](measurements/x78_adv_filter_2026-12-25/PREREG.md)
§13, 2026-12-26; ledger 2026-12-26): three fresh runs that update on the top quarter of rows by absolute advantage are level with
BOUNDARY-1's production runs at equal GPU time to 50M steps, −0.98 pp [−4.05, +2.08] (90 %), and behind at equal games, −6.77 pp
[−9.83, −3.70], in-house on unfamiliar teams. The cheaper step (0.58 of C's) buys about what the dropped rows cost: C's own 30M to 50M
was worth +6.02 pp [2.96, 9.08]. The critic stayed usable, squeezed toward 0.5 as expected (raw ECE about 0.07 against 0.02, skill
unchanged after recalibration). Not adopted; the default stays off.

**Read: PLAIN-1, `BEHIND-CLOSING`** ([PREREG](measurements/plain1_2026-12-24/PREREG.md) §15; ledger 2026-12-28; §4.17): a plain entity transformer
without our hand-built physics, relations, beliefs and priors, from scratch to 100M steps, trails our network in-house at equal GPU hours. The deficit belongs to the specialised bundle, including the information in `h` and `r`; never to the physics or to the priors alone. It stops there. Not answered:
whether our specialisation is a ceiling past 100M steps, and what a larger plain network would do. GROW-1's student
stays our design at 256 wide × 3 rounds.

**Read: GROW-1, `NOT-AHEAD` with `BEHIND`** ([stage B](measurements/grow1_stage_b_2027-01-01/RESULT.md), [stage A](measurements/grow1_stage_a_2026-12-30/RESULT.md); ledger 2027-01-01; §3.1): the
larger students, distilled and then trained on for 40M steps, trail the finals' own continuation in-house at equal GPU hours. Not answered: whether size pays, and why this route lost. Its same-size
control (GROW-1S, a draft) is shelved: it could only split stage A's gain. Nothing of it goes to Kakuna.

**Running: SAMPLE-TUNE** ([PREREG](measurements/sample_tune_2026-12-31/PREREG.md); ledger 2026-12-31): does +20M steps with 45 % of our own side's
games on Smogon's 32 sample teams pilot them better than COOL's finals do, at no more than 1.5 in-house pp on unfamiliar teams? It answers for these teams, this share and these
lineages; it does not ask whether practice carries over to teams it did not name (G3, X60-T: it did not).

**Read: WIDE-A, `GO` at stage 1; stage 2 leaves its question open** ([stage 1](measurements/wide_reads_stage1_2026-12-29/RESULT.md),
[stage 2](measurements/wide_reads_stage2_2026-12-29/RESULT.md); ledger 2026-12-29; §3.1): the finals score 7.4 pp lower against Kakuna on wide
teams than on matched ones that are not, and forks trained on procedural teams lead their controls by 3.0 pp there and by 1.9 pp on the others.
Not answered: whether that gain is about width, whether it holds on unfamiliar teams for other forks, and whether an all-wide corpus moves the
finals at all (WIDE-1: a draft, on hold, not proposed).

**Queued and planned** (the ranked order after REVIEW_2 `69c7cd34d` §6: PR-1′; X48 read NO-GO 2026-10-30, §4.13; N4 read NO-GO 2026-11-04, §4.14; X63 read NOT PURSUED 2026-10-31, §3.1)

| question | the read that answers it |
|---|---|
| Do the breadth levers help by +1–2 pp each, below what one read can see? | **PR-1′**, the zero-GPU precision read re-scoped by [`REVIEW_2.md`](measurements/strategy_review_2026-10-26/REVIEW_2.md): D3 and N1-P against C0 on F (D1 reported only: its F is its own population), 30,000–38,000 new Kakuna games at one post-`b0441623e` pin. Information only; X48's read has landed (2026-10-30) and the agent cores are free (X60-T's read ended 2026-11-11), so it can run on them (no rented box: owner, 2026-11-09) |
| Does training against sharper opponents (the pool at temperature 0.5) raise play on unfamiliar teams on the swap line? | **H1 OPP-T read `NOT-AHEAD` (2026-12-24)**: no lead or cost detected in-house, +0.01 pp [−0.78, +0.80], no Kakuna game (§3.1). Closed in fork form; no read is registered for a from-scratch form |
| Does the fixed-reference cross predict Kakuna outside the files it was fitted on (§4.16, G1)? | **H2 XCAL read `NOT-CONTRADICTED` (2026-12-24)** on six banked contrasts, two-sided at 99 %: no gross failure; a discrepancy under about 4 Kakuna pp is not excluded, so the question of calibration stays open and no read is registered for it |
| Does training on new sixes of familiar sets close the piloting gap? | **X62** (REVISED DRAFT, `../endstate/design_x62_team_recombination.md`, `58cb02dc6`): its first gate, H-CTX, read SUPPORTED (2026-10-27), so its corpus `x62_recomb_v1` is built (2026-10-29, inside X63's union, which read NOT PURSUED at Stage A); PR-1′ KILL retires the 20M fork; N1-P read NULL, so it is not redundant. Its in-pool cost is a registered price (net = Δ_home72 + r · Δ_U, r = 1). **The corpus alone was read on the swap line (G3 SIXES, 2026-12-21): `NOT-AHEAD` on the in-house gate, +0.14 pp [−0.65, +0.94], no Kakuna game (§3.1)**; X62 itself (a P\* fork against C0) was never run |
| Does one-ply search on V have headroom on unfamiliar teams (H-MID's open question)? | **S-U** registered (`ffd9a443a`, `../endstate/design_search_u_headroom.md`), stage 0 HELD. Its review (`7aafa527f`, `measurements/su_headroom_2026-10-27/REVIEW.md`): 2 BLOCKERs; where the registered search rule departs from the policy at P\* it picks the better move 0.513 [0.447, 0.580] of the time (0.580 at 25M), so a 10–15 CPU-h sign-accuracy gate came first. **That gate read GO** (2026-10-28, `measurements/su_gate_2026-10-27/`): 0.635 [0.578, 0.687] on U, home72 0.537, but its review (`52f470c21`) put the excess in the TRUE-SEED-LEAK-exposed states (the leak's value, not its exposure, is higher on U). **The leak-reduced re-gate SUPERSEDES it and also reads GO** (`measurements/su_regate_rolls_2026-10-28/`, `dice="rolls"`): 0.599 [0.543, 0.649] (home72 0.551; exposed 0.632, leak-clean 0.564 [0.478, 0.639]). GO is a licence under S's own referee, not a gain. **The deviation-only live read against the real Kakuna then read STOP** (2026-11-01, `measurements/dlive_read_2026-10-28/`): +0.0120 [−0.0155, +0.0388] a departure on U, with the self-referee's own edge on those fresh states only +0.0099. So S-U is not played on S′. **S′-LIVE then read GO-LEAKY on G_U alone** (2026-11-05, `measurements/sprime_live_play_2026-11-01/`): +4.60 pp [+2.66, +6.48] on 2,698 fresh U deals, leak-inclusive; the home72 interaction stays unplayed. **The leak-honest replication, S′-HONEST, was built, played and read GO-HONEST** (2026-11-09, `e81f80657`; `../endstate/design_sprime_honest.md`; +2.00 pp [+0.34, +3.51] on 5,097 fresh paired U deals; §3); V-RANK (`../endstate/design_v_rank_on_u.md`), re-pointed at MF-4's funding, was REGISTERED 2026-11-18 (`measurements/v_rank_2026-11-18/PREREG.md`); it READ **RANK-HOLDS-ON-U** on 2026-11-20 (the final look, 200 blocks; ledger 2026-11-20): β_U +0.315 [+0.153, +0.449], β_home +0.333 [+0.210, +0.447], Δβ −0.018 [−0.215, +0.167] on 1,124 U / 1,114 home positions, so a within-position deficit of 0.25 or more on U is excluded (LB(Δβ) clears the bar by 0.035; "equal" is not shown), MF-4's leaf-value step is NOT FUNDED on this evidence, and the class licenses nothing about search (the contender slope is near zero on both sets) |

**Dropped.** **X64**, the toy context-count curve: DROPPED by its review (`c0fd72bd8`,
`../endstate/reviews/x64_review_2026-10-27.md`): its statistic rewards the in-pool price it predicts, a U-side
primary cannot be powered on the toy, and it costs more than the production reads it would gate. **N2** (TL;DR 4).
**PR-1 as first written** (→ PR-1′). **The 20M stack fork** (superseded by X63).

**Open, no read scheduled**

| question | what would settle it |
|---|---|
| Did Kakuna's self-play see near copies of our unfamiliar panels (assumption A-K)? | the sealed `forum216b` panel and the reverse cell; the open part needs downloads not made |
| Does Foul Play beat P\*? | a direct read; only the Kakuna proxy exists (§3.1) |
| Do a human's choices identify a human's team (L3-H)? | the L3 read on ladder states with a human opponent model |
| Is the anchor's +0.73 pp over no regulariser the anchor's direction, or the learning rate and the path it held (X70, §4.16)? | **Not the matched-realised-entropy arm: its own blind draft refuses it** (`X70-IS-MATCHED`: X70's forks ended at 0.4718 nats against the swap's 0.4907, inside the draft's 0.030 band, so X70's cross already compared the two at a matched END entropy; ledger 2026-12-07). What X70 left unmatched is the learning rate (its four forks were all `LR-MOVED`, 0.83 of the swap's rate) and the entropy along the way (≈ 0.10 nats lower over the first 5M); a rate-matched ent-0 arm would address the first and is neither licensed nor registered. By the draft's own table the licence that remains is a fresh-run anchor arm, weighed and not registered. Not registered either: a C0-recipe control at the same pin, and any exploitability read of the swap |
| Is the 10 pp fall in A3′'s forks' own score on the exploiters' five teams narrow team familiarity, or robustness that reaches other teams (§4.10)? | a responder of another team family against the same finals, and a responder trained longer than 5M; neither is registered |
| Does one-ply search add to a best responder, or defend its target? | R0's search cells, DEFERRED (S′-HONEST un-paused search for goal (b) only) |
| Can P\* + S′h's gain be bought cheaper, and played as a deployable player? | search ledger Q19: the player is designed (`../endstate/design_searched_player.md`) and its cost read DRAFTED, not registered; CPU-side, below the model-first GPU queue (owner, 2026-11-09; [`EXPERIMENT_BACKLOG.md`](EXPERIMENT_BACKLOG.md) §2.0) |
| Can the network absorb honest search's gain? | Supervised distillation at two recipes did not deliver the search's choices: X65 on the leak-inclusive labels and X66 (ExIt-0H) on S′h's 188k honest labels both read NOT-DELIVERED (§4). What stays open, each needing its own case and registration and none planned on X66 alone: a de-noised target (several search keys a decision; a third of S′h's departures reproduce under another key), whether the network can memorise the honest departures in-sample at all, more labels, an in-loop form (ExIt-1). X66 is not evidence for or against the scale bet |
| Does the value pool need an explicit SIDE embedding on the 12 entity tokens? Today it separates ours from theirs only through content asymmetry (a probe reads own-team identity at 0.97 from `value_pooled`); belief machinery that makes opponent tokens look like ours would erode that. UNVERIFIED as a defect | first a test that swapping the two sides' tokens flips the value pool's "who is winning"; then, if it fails, a learned side embedding behind a flag in a fresh arm (an ARCH-surface build) |

---

## 7. Standing rules of evidence

Numbered as first written, so ledger citations still resolve; rules 18, 20, 27 and 28 retired with the pre-era
instruments and boundaries they governed.

1. **PRE-REGISTER before any number exists**: both branches, the bar, the comparator, and the PRIOR the result reads
   against.
2. **One arm is not a result**: replicate seeds, and attach the single-arm caveat to any one-arm reading.
3. **A floor is the MAX pairwise |Δ| over the replicates in hand**, and belongs to its regime and depth.
4. **A continuation control at matched depth** wherever a delta is taken against a frozen parent (C0 in the fork
   frame).
5. **Matched SNAPSHOT COUNT** for any cross-run rating comparison (§3.2).
6. **Equivalence needs the DELTA's own interval inside the bar.** A bar against a point estimate, or "the intervals
   overlap", is vacuous.
7. **Validate by executing**: `python -m main.launcher --dry-run`, not clause-checking.
8. **Check the banked reads before promoting a cell**: the answer may already exist.
9. **Quote a model from the RESOLVED file**, never from an argv: a bare run dir means its last snapshot.
10. **The team is the unit**: cluster-bootstrap over teams; state- and team-weighted statistics have disagreed in
    sign.
11. **Human-readable names**: every code (C0, D3, H-CTX) gets a description where it is used.
12. **A timeout is never a semantic outcome**, nor a draw; above 25 % timeouts a read is INCONCLUSIVE.
13. **A result is not a result until every registered look has landed.**
14. **Write the kills**, here or in the ledger.
15. **A windowed statistic never crosses an OPPONENT-REGIME boundary** (a step in the opponent distribution);
    read each arm's own boundary, never assume a common step. [ledger 2026-09-06 · STANDING RULE 15]
16. **An instrument that reads an artifact another process is still writing asks first whether it is complete.**
17. **A statistic on the eval-trace tree is reweighted by each cycle's recorded capture rate** (the tree is
    loss-enriched by design); a tree without a manifest is SELECTION UNKNOWN.
19. **Find which variance component dominates, then replicate at THAT level**: eval-draw variance needs more draws,
    run-level variance needs more runs.
21. **A post-hoc candidate that replicates at about half its size with intervals covering zero is SELECTION
    INFLATION**: NOT CONFIRMED, and a reason to stop.
22. **A control's replicate floor bounds the control, not the lever**: a single-arm detection is a candidate until
    its own seed replicate agrees.
23. **A meter whose value depends on box throughput needs a contemporaneous control or width matching.**
24. **A committed `ladder.json` carries the recipe it was fitted with**; quote it only if its recipe stamp matches
    the current fitter.
25. **Measure the label ceiling before reading a bar against it**, and read pairwise accuracy on contested siblings
    before any battle.
26. **A mirror battery's null is its contemporaneous unsearched cell**, not 0.500, and its width is set by the arm's
    own spread.
29. **Every outside read reports its panel's overlap with our training pool** (`summary.json["team_overlap"]`): a
    panel described as "theirs" was 19 of 20 our own teams. [ledger 2026-10-18 · *THE AWAY SET IS NOT HELD OUT*]
30. **A banked cell is reused only at the same engine, or after a game-for-game replay guard, and the mix is
    stated** (the D3 engine-mix caveat). [ledger 2026-10-26 · CORRECTION · *THE VIEWS AUDIT*]
31. **A search number names its referee**: a self-referee size is not a gain against a real opponent (E1-0).

---

## 8. Pointers

| what | where |
|---|---|
| the append-only record | [`ledger.md`](ledger.md): cite an entry by DATE + TITLE, or by its landing commit |
| finding an entry in it | [`ledger_index.md`](ledger_index.md), generated (`python -m main.ledger_index --write`); never hand-edit it |
| every number behind a claim | [`measurements/`](measurements/): each record carries its checkpoint, step, state count and date |
| the dashboard · the plans | [`../STATUS.md`](../STATUS.md) · [`../endstate/README.md`](../endstate/README.md) |
| goal (b)'s plan · the fallback if the levers miss | [`../endstate/design_beat_metamon_path.md`](../endstate/design_beat_metamon_path.md) · [`../endstate/strategy_if_levers_null_2026-10-26.md`](../endstate/strategy_if_levers_null_2026-10-26.md) |
| the search view | [`../endstate/search_ledger.md`](../endstate/search_ledger.md) |
| the literature survey | [`literature/sota_survey_2026-10-26.md`](literature/sota_survey_2026-10-26.md) |
| outside opponents | [`../ops/EXTERNAL_ANCHORS_SOP.md`](../ops/EXTERNAL_ANCHORS_SOP.md) |
| what the MODEL is now · how it got here | [`../ARCHITECTURE.md`](../ARCHITECTURE.md) · [`../CHANGELOG.md`](../CHANGELOG.md) |
| the orientation, the defect genres | [`README.md`](README.md) |

**Instruments** (offline; none needs a GPU): `python -m main.reads` (registered reads) · `python -m main.anchors`
(outside opponents) · `python -m main.h2h` · `python -m main.elo` · `python -m main.best_response_gap` ·
`python -m main.dose` · `python -m main.lineage` · `python -m main.capacity` · `python -m main.prober.query` ·
`python -m main.ledger_index`.
