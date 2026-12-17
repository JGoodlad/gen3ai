# STATUS — where gen3ai stands, on one page

**As of 2026-12-16.** The dashboard: where each goal stands, what is running, what is queued and what waits on the
owner. Each number carries its interval and the commit that proves it. The reasoning is in
[`research_state/UNDERSTANDING.md`](research_state/UNDERSTANDING.md), the plans are in
[`endstate/README.md`](endstate/README.md), and the research ledger wins any disagreement. A backticked hex string
is a commit on `main` (`git show <sha>`).

**How to keep it current:** a new verdict, a launch or a finished job rewrites its row here in the same commit.
**A finished read keeps ONE line in §4** (its verdict, one number with its interval, a link): its detail lives in its
PREREG or measurement directory, the ledger and UNDERSTANDING, never here, and a row that no longer steers a decision
is deleted. `src/status_doc_gate_test.py` fails when a cited commit is not in `main`'s history (it reads every
backticked hex token of 7 or more characters as a commit, so never backtick a bare number that long), or when the
date in the "Running now" heading is more than 3 days older than the newest commit. This page replaces the
orchestrator's status digests in chat. Other docs cite its sections and items by number: keep the numbering.

**Terms.** **P\*** is our strongest checkpoint: the X26 run at 280M steps, the named baseline `pstar_plateau`.
**Kakuna** is Metamon's strongest public model (142.8M parameters; ours has 2.61M: `ARCHITECTURE.md`). **home72** is
our 72 training teams. **Unfamiliar teams** ("U") are teams our model never trained on: the held-out panel **H**, the
forum panel **F** and the procedural panel **P72**. **C0** is the control that P\* + 20M fork reads compare against: the eight
banked forks at the unchanged recipe. **The swap** is CE-3d's recipe, the entropy bonus replaced by a pull toward
a trailing copy of the policy (`--ent-coef 0 --magnet-kl-coef 0.05`). "pp" is percentage points of win rate.
**NOT DETECTED / UNDECIDED / SPANS-ZERO**: the interval holds zero, so we cannot tell the lever from noise.

---

## 1. The goals, in the owner's order

**The owner's direction (2026-11-09): model-first.** Build the most performant model possible; making the model a
better driver of search counts as improving it. Search that changes no weight is valued but CPU-side and lower
priority (§3).

| # | goal | status | best number [95 % interval] | proof |
|---|---|---|---|---|
| 1 | **The strongest baseline** | **AT ITS PLATEAU.** P\* = X26 @ 280M. Training on to 480M changed nothing, and LR-F, X48 and the toy N4 showed no in-house gain at the plateau (§4). BOUNDARY-1's three from-scratch runs at 300M (NOT-PLATEAUED) read SPANS-ZERO against P\* on a weak read: P\* stands, and that is never "equal to P\*", "no gain" or a gain. Carried on as forks (X75), those lineages' dose from 200M to 350M buys less than +1.2 pp per 100M against Kakuna on U (`DOSE-BELOW-BAR`, §4), so that dose line is closed on Kakuna grounds. **A candidate is NOMINATED to the owner (§6 item 9):** X74's three round-4 finals (P\* + 20M of the swap + 160M more, the last 80M under an fp32 trunk but for one lineage's first 8M), in place of X72's at 380M, which beat C0 against Kakuna on U; on these lineages swap dose from 300M to 460M raises the Kakuna win rate on U (X74, `DOSE-PAYS`). Adoption is the owner's, and P\* stays the named baseline until then. On the three from-scratch lineages the swap is NOT-SEPARATED from their own recipe at +20M (X73), so no recipe proposal follows. | P\* vs the production baseline: 0.694 [0.666, 0.721]. The 480M continuation vs P\* against Kakuna: +0.08 pp [−3.90, +4.06]. The from-scratch runs minus P\* against Kakuna on U: +2.79 pp [−1.78, +7.37] (90 %, 2 df). X72's finals minus C0 against Kakuna on U: **+3.33 pp [+1.95, +4.72]** (90 %). The swap lineages' dose trend against Kakuna on U, 300M to 460M: **+1.57 pp per 80M [+0.81, +2.34]** (90 %). | `d172c10ed`, `204204bbf`, `f7fddc39b`, `1355d2d3f`, `b01dc048b`, `59cee3ca6`, `4e836e92c` |
| 2a | **Beat Metamon on our teams** | **MET.** | P\* vs Kakuna on home72: **0.598 [0.549, 0.644]** | `3010c81ba` |
| 2b | **Beat Metamon on unfamiliar teams** | **MET WITH SEARCH only, AS REGISTERED** (S′-HONEST), **and NOT ESTABLISHED once the games are clustered on teams** (the project's own unit of analysis). P\* alone is NOT MET, about 4 pp short (the lower bound must clear 0.50). "Goal (b) met with search" is only ever quoted with its regime (the leak-honest search S′h, `r0s4_honest_inc@10`, on every eligible decision from turn 10; Kakuna checkpoint 34, greedy; the deals treated as independent) AND its team-clustered interval. No TRAINING lever's interval clears 0.50 on U. One training change is detected against its control on Kakuna: the swap forks, **+2.61 pp [+0.95, +4.28]** (90 %) on F and H, and carried on to 380M (X72) **+3.33 pp [+1.95, +4.72]** (90 %) on U, P72 included: those networks score 0.523 on U, beside P\* alone's 0.487. Carried on to 460M (X74), the same lineages' Kakuna win rate on U rises with dose, **+1.57 pp per 80M [+0.81, +2.34]** (90 %, `DOSE-PAYS`), and their finals score 0.530 on U in that read (X72's 0.513 on its deals). None of these is a goal-(b) read (each is a contrast with a control or a trend across doses; no interval on an arm's own rate against 0.50 is registered, and a goal-(b) level read of X74's finals is licensed, not registered). Human data is no lever so far (X59-S), and human ladder teams did not transfer at the plateau for the slice read (X60-T; §4). | P\* + S′h against Kakuna on U: **0.5145 [0.5008, 0.5282]**, 5,100 fresh deals, ties as non-wins. Clustered on our team [0.494, 0.535], on both sides' teams [0.491, 0.538] ([addendum](research_state/measurements/sprime_honest_play_2026-11-06/addendum_clustering/README.md)). P\* alone 0.487 [0.459, 0.515] (X51). | `3010c81ba`, `e81f80657`, `f299a7243`, `eb99ab362`, `25a736170`, `c1d2d7fcb`, `71ef78a79` |
| 3 | **Know where we are** | **MAPPED.** The deficit is **piloting** an unfamiliar team, not facing one. In-house meters cannot see it; only Kakuna games can. It shows from level positions after turn 10 (descriptive) and goes with the TEAM, not its sets (H-CTX SUPPORTED); P\*'s own critic does not see it (H-MID). Why the six matters is open. | Piloting deficit, strength-corrected (X26 @161M, PROVISIONAL, resting on the unverified assumption A-K): +0.123 [+0.039, +0.206]; facing +0.017 [−0.062, +0.095]; their difference is UNDECIDED. New sixes of familiar sets minus home72: −10.1 pp [−14.2, −6.0]. | `8b43eb44a`, `82858f433`, `c758fcb82`, `905c29f5b`, `f200258f6`, `90708bff5`, `6f126c4af` |
| 4 | **AlphaStar-style improvement** (league, PFSP, exploiters) | **NO GAIN YET; the first league arm read `NO-FALL`.** The archive-pool and promotion levers are NULL. A best responder beats P\* easily, so headroom exists. X35-A3 ended at its gate (its 5M exploiters did not measurably beat P\*), and its amendment A3′ is read (§4): three P\* + 20M forks trained against nine banked exploiters did not measurably lower what a fresh responder of that family LEARNS against them, so the scheduled exploiter rounds are dropped from the league continuation's first build (§3). Never "exploiters do not help": the responder's raw edge on the exploiters' five teams fell 9.4 pp, all of it the term the registration subtracts as team familiarity (reported, no class). | Best responder vs P\*: **+11.1 pp [+8.3, +13.8]** (saturates by 8M steps). A3′, the change in the learned gap: **+0.54 pp [−1.35, +2.44]** (90 %) | `806e50931`, `4290d652a`, `c456b6a09`, `7076fce94` |
| 5 | **What search needs** | **A LEAK-HONEST GO in games against the real bot (S′-HONEST).** P\* + S′h beats P\* alone against Kakuna on unfamiliar teams. The gain holds under every team clustering and is detected on P72 alone. The search program for goal (b) is un-paused, CPU-side and below the model-first GPU queue (owner, 11-09; §3). Distilling the search's choices into P\* did not deliver them (X65, X66), V-RANK reads no ranking deficit of 0.25 or more at the leaf on U, so no leaf-value step is funded, and graded by our own model alone search gains do not show at P\* (L1). | S′-HONEST **+2.00 pp [+0.34, +3.51]** (5,097 paired deals; P72 +4.69, H +1.32, F 0.00; team-clustered lower bound ≥ +0.31; H and F together +0.66 [−1.39, +2.67], post hoc). S′-LIVE (leaky) +4.60 [+2.66, +6.48]. L1 at P\*: +0.0001 [−0.0097, +0.0101]. | `e81f80657`, `f7da935ab`, `9c2f023e4`, `f756019d7`, `0b9e6f354` |
| 6 | **Which collapse, and counterfactuals** | **READ: a treadmill, not a collapse** (one seed, provisional). The policy keeps changing without improving, the opponent pool goes stale and the learning rate halves. No coverage, rank or dormant-unit collapse. No counterfactual source is built into training. | about 30 % of greedy choices change per 20M steps | `3e8a41249` |

**Pack regimes (2026-10-27).** A Kakuna read before and one after `b0441623e` (the peer packs teams as Showdown
does) are different regimes, and an import of banked rows across them refuses; Foul Play reads of the pool after the
validator's re-pack are their own regime too. Our own packer played Frustration at base power 1 before `d8d674b99`, which covers
the training of P\*, X26c and every X35 arm (arm-vs-C0 bias ≤ 0.2 pp, no verdict moves; §7 risk 4). Foul Play on
`away` cannot run (`48eeb0b70`). Detail: [`tools/reads.md`](tools/reads.md) and
[`x35_pack_regime_2026-10-27/`](research_state/measurements/x35_pack_regime_2026-10-27/README.md).

## 2. Running now (as of 2026-12-16)

The GPU row was read at 20:25 PST on 2026-12-16 from the chain's status lines under `~/.claude/jobs/x35/`; the CPU
row from the orchestrator's report of about 09:00 the same day. **X75 ENDED on 2026-12-14,
`DOSE-BELOW-BAR`** (§3 item 5, §4), and nothing of X75 is running. X76's chain armed at 21:05 PST on 12-12 and has
held the card since.

| where | job | state | what it decides |
|---|---|---|---|
| GPU | **X76, round 7 of at most 8** (the swap lineages carried past 460M under an fp32 trunk, §3 item 6) | Rounds 1 to 6 ended and were archived (round 6 at 19:59 PST on 12-16); the looks follow rounds 2, 4 and 6. Round 2's read `GAIN` (D +2.141 pp, 90 % interval [+1.834, +2.447]) and round 4's `GAIN` too (+2.099 pp [+1.793, +2.406]); **round 6's look, the round-6 finals (580M) against the round-4 finals (540M) (9 cells × 4,000 mirrored pairs), read `GAIN` again: D +2.062 pp, 90 % interval [+1.755, +2.368]** (reported, never deciding: the interval that treats the three lineages as a sample, [+0.87, +3.25]); the rule says CONTINUE. Round 7 (→ 600M) started at 20:25 on 12-16 with lineage 7381 (the disk gate passed with 34.52 GiB free against 13.44 plus 5.0 required); a launch takes ≈ 5 h and a round ≈ 15 h, so round 7 should end near 12:00 on 12-17 and round 8, the cap, with the last look, near 03:00 on 12-18 (a look adds ≈ 26 min). Every launch so far: exit 0, the entropy floor never reached (0.33–0.37 nats against a floor of 0.242), first-hour throughput 1,035–1,186 steps/s (bar 1,000). | Where these lineages' in-house plateau is: a look that is not `GAIN` stops the arm, and the cap is round 8 (620M), so round 8's look is the last. Then whether the dose past 460M still buys Kakuna win rate on U (§3 item 6). |
| GPU queue | nothing | Nothing is registered behind X76. | |
| CPU lanes | **idle until X76 STOPs: X76's Kakuna read state has played its six lo files** (the anchor lane held at about 09:00 PST on 12-16) | The state `~/gen3ai_archive/x76_kakuna_2026-12-12/state` was planned at pin `15136b61` on 12-15 (the spec check exited 0 from the clean pinned checkout, which closes its PREREG §8.1's UNVERIFIED item). Its six lo files are all counted, 1,080 of 1,080 units with none exhausted (as of about 08:50 PST on 12-16; the orchestrator's report, not re-read here). The six slot files wait as registered and are filled and verified only after the STOP. One look; no win field is read until all twelve finals are counted. | The late dose against Kakuna (§3 item 6), once its read round is fixed at the stop. |

**The current baselines.** No read since 2026-11-01 moved a baseline, the recipe or the production config. X74's
round-4 finals are NOMINATED as the in-house baseline candidate, in place of X72's (§6 item 9), not adopted.
- `pstar_plateau` = `rb_x26_s2601` at 280M steps (P\*, frozen at `d172c10ed`); C0 and the X35 forks fork from it.
- `production` = the registry's production checkpoint (`rb_es_end2_s2005`'s final), the architecture surface that
  `--arch production` runs. The recipe's entropy coefficient stays 0.05; BOUNDARY-1's 0.0125 was typed for that
  experiment only (§6 item 6).
- C0 = the eight banked P\* + 20M forks at the unchanged recipe (pin `f4b25238`).
- BOUNDARY-1's three control runs at 300M (`rb_b1c_s5101`, `s5102`, `s5110`) are candidates only: not adopted, not
  registered as a baseline. X73 and X75 forked from them (both read, §4).
- The registry is `baselines.json` (`python -m main.baselines`); a change needs the orchestrator's proposal and the
  owner's decision.

**Hazards for a launch or a fork today.**
- **Fork a run from a periodic checkpoint when the cosine schedule or the adaptive batch is on.** The trainer now
  REFUSES such a fork (`[ResumeSidecar] FATAL`, exit 3) from a zip with no checkpoint sidecar, where it used to
  restart the cosine from the decayed LR and K from the argv: a `final_model.zip` written at a pin before
  `413ca1249`, a `best_model.zip` written at any live pin (its sidecar held no handoff LR and no K), a pool or an
  eval snapshot ([`training/checkpoint_writes.md`](training/checkpoint_writes.md)). Every live pin predates the save
  fixes of 2026-12-01 (`807538d73`, `475799a5a`, `413ca1249`, then the best model's sidecar and this refusal).
- **Pin `15136b616`** (Segment B's and X73's). It predates the two trainer-side guards shipped since the
  11-28 GPU fault, so a run at it does not carry them: the T2 output-integrity guard (`1e35dddd2`) and the
  forensic-only crash save (`abb35095b`: never the resume point, except for exit 6); the launcher's GPU-health check
  (`19bee5aa4`) is launcher-side ([`launcher/crashes_and_exit_codes.md`](launcher/crashes_and_exit_codes.md)). At
  that pin a stop signal inside a compiled update saves nothing, and the run resumes on the same pin from
  `latest.txt`'s checkpoint (BOUNDARY-1's Amendment 5, `cf9258ab6`). Every run at it logs its last update twice and
  `main.b1.lr_report` keeps the second row silently; the fix is not built
  ([Q5-N's PREREG](research_state/measurements/q5n_epochs_fresh_2026-11-20/PREREG.md) §13.5).
- **A startup numerics gate runs again at every interval restart, and a launch that passed it can be refused
  later.** X75's lineage 5102 passed at its launch (04:18 PST on 12-12) and was refused at its 6-hour restart
  (10:27; the compile gate's bf16 rule on one parameter, compiled error 2.10e-01 against eager's 1.37e-02): the
  launcher exits 3 and does not restart, and the leg's steps are lost to the experiment. A registration on a bf16
  trunk either keeps `--restart-interval-hours` above a launch's length (X76 types 24 under fp32) or registers
  what a mid-leg refusal means; making the restart's gate outcome follow the launch's is backlog T71 (not built).
- **UNVERIFIED:** the venue's effect on a cross's cell (the card against the CPU), which bears on reading a card
  cross beside a banked CPU cross (X70's Amendment 1).

## 3. The plan, ranked (model-first)

MODEL levers come first on the GPU, ranked by expected strength per GPU-h in
[`research_state/EXPERIMENT_BACKLOG.md`](research_state/EXPERIMENT_BACKLOG.md) §2.0. Every item needs its GO. A
finished item's verdict is in §4; what each open question needs is in UNDERSTANDING §6.

**On the card, in this order.**

1. **X72, the swap forks carried toward their plateau, then read on unfamiliar teams: ENDED 2026-12-03** (§4;
   [PREREG](research_state/measurements/x72_swap_plateau_2026-11-25/PREREG.md), full tier). All four rounds read
   GAIN, so the arm stopped at the cap (`NOT-AT-PLATEAU-AT-CAP`); the Kakuna read is `plat_U` POSITIVE and the
   probe `NOT-MORE-BY-BAR`. Its nomination is superseded by X74's (item 4; §6 item 9). Its lineage-level
   replication, the post-Segment-B proposal's C2, is X73 (registered 2026-11-28, before X72's class; item 2). A
   fresh-run swap arm is licensed and not registered. It does not license "the recipe beats production at matched
   dose"; whether dose helps on Kakuna was X74's question (item 4).
2. **X73 (ENT-STACK), the swap on Segment B's three candidates, paired by parent: ENDED 2026-12-04, `NOT-SEPARATED`**
   (§4; [PREREG](research_state/measurements/ent_stack_2026-11-28/PREREG.md) §17, full tier). On three from-scratch
   lineages at `ent_coef` 0.0125, "the swap adds less than +1.34 pp at +20M on these lineages" (D −0.13 pp
   [−1.59, +1.34], 90 %), with `SAMPLE-WIDER` and `SIGN-SPLIT` beside it. The swap stays a P\*-only result, no
   further swap fork of these parents is queued, and X72's POSITIVE without an X73 `STACKS` carries no recipe
   proposal. Not "the swap does nothing".
3. **A3′, the league arm with exploiters that are already banked: ENDED 2026-12-05, `NO-FALL`** (§4;
   [PREREG](research_state/measurements/x35_a3_main_exploiters_2026-11-16/PREREG.md) §15 and §17, full tier). Three P\* + 20M forks
   met R0 and X71's eight banked responders at share 0.4; the gap a fresh 5M responder then learned against them
   did not fall below the gap learned against C0's finals (E′ +0.54 pp [−1.35, +2.44], 90 %). Licensed:
   "training against this family did not close, by a size §15.7 can see, the hole this family finds", and the
   scheduled exploiter rounds (B-ROUND) are dropped from the league continuation's first build
   ([`endstate/design_alphastar_league_path.md`](endstate/design_alphastar_league_path.md) §7). Never "exploiters
   do not help". Reported, no class: the responder's raw edge fell 9.43 pp, all of it through the forks' own score
   on the five exploiter teams (the team-familiarity term); head to head the forks read −1.28 pp against C0's
   finals, inside the guard.

4. **X74, the swap lineages carried four more rounds, and the dose read against Kakuna: ENDED 2026-12-08,
   `DOSE-PAYS`** (§4; [PREREG](research_state/measurements/x74_swap_dose_2026-12-04/PREREG.md), full tier, blind;
   licensed by X72's arm label). X72's three round-4 finals continued as new runs `rb_x74_swapdose_s7371`–`s7373`
   in four rounds of +20M (380M → 460M); every in-house round cross read `GAIN` (D +1.30, +1.48, +0.71, +0.81 pp),
   so the arm stopped at its cap (`NOT-AT-PLATEAU-AT-CAP`, read round 4: Amendment 2, `4e836e92c`). Against Kakuna
   on U the win rate rises with dose from 300M to 460M, and the probe is `NOT-MORE-BY-BAR`, so the round-4 finals
   are NOMINATED in place of X72's (`SUPERSEDE`; §6 item 9).
   - **Licensed, not registered:** a further continuation of these lineages (the Kakuna label and the arm label
     both allow it; a new registration), and a goal-(b) level read of the read finals.
   - **Not licensed:** "X74's own rounds paid" (its own 80M reads `step_U` +1.66 pp [−0.30, +3.62], SPANS-ZERO);
     "the recipe beats production at matched dose"; anything about another lineage.
   - **Amendment 1 (2026-12-05, `8cea43b05`):** every launch from then on typed `--trunk-precision fp32`, because
     past 380M every bf16 read of lineage 7371 tripped a bf16 gate; the precision switch coincides with X74's dose,
     so its sentence reads "the dose of continued training under an fp32 trunk". Its tools:
     `python -m main.x74.finals` / `cross` / `floor` / `probe` ([`tools/x74_tools.md`](tools/x74_tools.md)).

5. **X75, BOUNDARY-1's three from-scratch candidates carried past 300M as forks, and their dose read against
   Kakuna: ENDED 2026-12-14, `DOSE-BELOW-BAR`** (§4;
   [PREREG](research_state/measurements/x75_b1_dose_2026-12-07/PREREG.md), full tier, blind; under BOUNDARY-1's
   Amendment 6 item 3 and its Amendment 10). Each candidate's 300M final was forked into a new run
   (`rb_x75_b1c_s5101` / `s5102` / `s5110`) at its own recipe, pin and seed and trained in 50M legs toward 400M;
   BOUNDARY-1's protected run dirs were never written.
   - **How the training ended (ledger 2026-12-12; Amendment 1, `6e15107fc`):** lineages 5101 and 5110 completed
     both legs and stopped at the 400M bound still climbing (`NOT-PLATEAUED-AT-BOUND`: every 10M in-house check
     from 310M to 400M a `GAIN`). Lineage 5102 completed leg 1 only: in leg 2, near 379M, the startup compile gate
     refused its relaunch at the 6-hour interval restart (`PRECISION-STOP`), and that leg is not re-run. The read
     round is the least of the three, L = 1: the files at 200M, 250M, 300M and 350M beside X72's three round-4
     swap finals (15 files, 54,000 games); the two 400M finals were played in no Kakuna read.
   - **The read (ledger 2026-12-14):** against Kakuna on U the straight-line trend of the win rate on dose is
     +0.04 pp per 100M, 90 % interval [−1.11, +1.18]: not above zero, and its upper end is below the registered
     +1.2 bar, by 0.024. X75's own leg (350M minus 300M) reads −0.53 pp [−2.62, +1.57], so no continuation
     licence. The four dose arms score 0.496, 0.484, 0.497 and 0.492 on U.
   - **What it closes:** the from-scratch dose line, on Kakuna grounds. No further leg of these lineages is
     registered for strength against Kakuna, although two of them were still climbing in-house at 400M. For
     goal 3: these files are stronger in-house and not shown stronger against Kakuna.
   - **Not licensed:** "dose does nothing" (the interval admits up to +1.18 pp per 100M, the margin under the
     bar is thin, and both reported team bootstraps reach the bar); closing these lineages as parents for a
     lever's replication; any sentence about the recipe or the swap. Reported, never deciding: on the same
     deals the from-scratch files score below X72's nominated swap finals, −3.47 pp [−5.51, −1.43] at 350M and
     −2.94 pp [−5.02, −0.87] at 300M (90 %; three files of one parent a side).
   - **Not done:** the three in-house end crosses the registration reports (its §9) are not built and were
     not played; they decide nothing. Tools: `python -m main.x75.guards`
     ([`tools/x75_tools.md`](tools/x75_tools.md)).

6. **X76, the swap lineages carried past 460M under an fp32 trunk, toward their plateau, and the new dose read
   against Kakuna: RUNNING since 2026-12-12, round 7 of at most 8; the looks at rounds 2, 4 and 6 all read `GAIN`** (§2) ([PREREG](research_state/measurements/x76_swap_dose_2026-12-12/PREREG.md), full tier, blind; licensed by X74's
   `DOSE-PAYS` and its arm label).
   - **Arm:** X74's three round-4 finals are FORKED into new runs `rb_x76_swapdose_s7381`–`s7383` (the nominated
     X74 run dirs are never written) and trained in rounds of +20M, at most eight (460M → 620M), at their own pin
     and recipe, every launch typing `--trunk-precision fp32`. The restart interval (24 h) stays above a launch
     (≈ 5.3 h), so a startup numerics gate runs once a launch.
   - **Stopped by a look every second round:** the newest finals against the finals of 40M earlier (X72's cross
     and class, unchanged): `GAIN` continues; `FLAT`, `LOSS`, the cap or the entropy floor stops. A per-20M look
     would stop on fork luck: at +0.75 pp a round held it reaches the cap 2 to 54 % of the time, a 40M look 71 to
     100 % (simulated).
   - **Looks so far:** round 2 (500M against the 460M parents, 2026-12-14): D +2.141 pp, 90 % interval
     [+1.834, +2.447], `GAIN`, CONTINUE; round 4 (540M against the round-2 finals, 2026-12-15): D +2.099 pp
     [+1.793, +2.406], `GAIN`, CONTINUE; round 6 (580M against the round-4 finals, 2026-12-16): D +2.062 pp
     [+1.755, +2.368], `GAIN`, CONTINUE (the chain's records `~/.claude/jobs/x35/x76/decide_r2.json`, `decide_r4.json`
     and `decide_r6.json`). The next look follows round 8, the cap, and is the last.
   - **Decided by the NEW dose, against Kakuna:** X74's round-3 and round-4 finals (440M, 460M) against X76's
     last two read rounds, F, H and P at fresh deals (unit seeds 180–239), 43,200 games; the deciding contrast
     `late_U` in pp per 80M: `DOSE-PAYS` / `DOSE-BELOW-BAR` (not positive, +1.25 pp per 80M excluded) /
     `DOSE-UNRESOLVED` / `DOSE-HURTS`. All the dose that separates its arms trained under fp32. At the cap it sees
     +1.25 pp per 80M 74 to 97 % of the time and X74's +1.57 90 to 100 %; stopped at round 4, +1.57 about three
     times in five; a read round below 4 plays no Kakuna game, and the looks select the files it reads (the
     PREREG's §8.6). An X71-style probe of one read final is a veto on the nomination.
   - **Price:** ≈ 15.8 GPU-h a round (X74's measured fp32 rounds), ≈ 132 GPU-h and ≈ 5.6 days of card at the cap;
     ≈ 43 h of wall on three CPU lanes.
   - **Tools:** `python -m main.x76.finals` / `cross` / `floor` ([`tools/x76_tools.md`](tools/x76_tools.md)); the
     window chain `~/gen3ai_archive/x76_window_chain.sh` is re-armable after a crash from the file `latest.txt`
     names, with no resume copy (the PREREG's §11 (c), §16).

**Disk:** the chain's gate before each round's first launch read 36.58 GiB free at round 5 (13:06 PST on 2026-12-15), 42.04 at
round 6 and 34.52 at round 7 (20:25 on 12-16), against 13.44 GiB required plus 5.0. Free space fell ≈ 11.8 GiB a round through
round 2 (X76's checkpoints and archive copies); the later figures are not that rate, because other jobs and the
orchestrator's thinning also move it. **UNVERIFIED:** whether round 8's first launch (≈ 12:00 PST on 12-17) will pass
is not read here, and the chain HOLDs rather than free anything. X75's Kakuna read is recorded, which is the condition
its registration set for thinning the three X75 fork runs' periodic checkpoints (its §3), and the grooming tool's hold
on that run prefix is released (`tiers.RELEASED_FRESH_CELLS`): the plan is that the orchestrator thins them under
the owner's grants of 12-07 and 12-12, between rounds.

**Licensed or open, not registered.** Nothing below is queued.
- **X74's follow-ups** (its `DOSE-PAYS`, §4): the further continuation of the three swap lineages past 460M is
  X76, registered (item 6). Still licensed and not registered: a goal-(b) level read of its round-4 finals against
  Kakuna on U (CPU only).
- **X72's follow-ups** (its POSITIVE, §4): a fresh-run swap arm (weighed and not registered: X74's PREREG §1). Its
  further continuation was X74, now read (item 4); its lineage-level replication (C2) was X73, now read.
- **X73's method finding** (ledger 2026-12-04): forks of the from-scratch candidates spread far more than the P\*
  forks X73's floor assumed (SD of the paired lead 1.54 pp against 0.76). A paired-fork screen on these lineages
  needs at least two fork pairs per parent or a floor measured on the lineage.
- **The matched-realised-entropy arm is NOT licensed to register: its own blind draft refuses it.** The draft of
  2026-11-17 has an exit, `X70-IS-MATCHED`: X70's forks ended within 0.030 nats of the swap's (0.4718 against
  0.4907), so "X70's own deciding cross already compared the anchor with no regulariser at a matched entropy: no
  matched arm is trained" (its `coef_rule.py pick` exits 3 on X70's recorded entropies; ledger 2026-12-07, X75's
  REGISTRATION entry). X70's `ANCHOR-ADDS` then reads as the licence of the fresh-run anchor arm, which is weighed
  and not registered (X74's PREREG §1). What X70 left open is the learning rate its forks ran at, not their end
  entropy.
- **Carrying an entropy lever into the baseline** stays the orchestrator's proposal and the owner's decision.
- **BOUNDARY-1's candidates:** their continuation past 300M was X75, read `DOSE-BELOW-BAR` (item 5): no further
  leg is registered for strength against Kakuna. They stay available as parents for a lever's replication, and
  lineage 5102's precision (its `PRECISION-STOP`) is a question for a registration of its own. Tier 2 of the
  plateau rule (the cycle monitor and the panel) was not run for them (the PREREG's slot S9, open).
- **After A3′'s `NO-FALL`:** no league arm is registered. A responder of another team family, a longer responder
  or unpinned exploiters would each need a new registration; X35-A3's own phase 2 stays unlaunched.
- **MF-2**, one retrain boundary for the op's opponent side (E13, round 2 of the mechanics fixes, E9), each screened
  first by a forward census on P\*'s rows: it rides fresh runs and has no GPU of its own (EXPERIMENT_BACKLOG §2.0).

**CPU-side, below the GPU queue.**
- **Search for goal (b)** ([`endstate/search_ledger.md`](endstate/search_ledger.md) Q19): the deployable player is
  designed ([`endstate/design_searched_player.md`](endstate/design_searched_player.md)); its cost read (a budget or
  builder cheaper than S′h's 6.6 CPU-min a searched game) is DRAFTED, not registered. Its stage-0 tooling goes on; its stage-1
  games (540–765 CPU-h) wait until no model lever's read needs the lanes. Public play needs the owner's approval file and the
  drift scan.
- **PR-1′**, the precision read of D3 and N1-P against C0 on F (30,000–38,000 new Kakuna games): information only,
  it gates nothing; the orchestrator places it.

**Gated.** **X62** (P\*-forks on 12,000 recombined teams; REVISED DRAFT `58cb02dc6`, its corpus built): below
the league arm since X60-T's verdict, its gate NOT MET (EXPERIMENT_BACKLOG §2.0, MF-6); a PR-1′ KILL retires it. **S-U** (one-ply search on unfamiliar teams, registered
`ffd9a443a`): two review BLOCKERs (`7aafa527f`), and the deviation-only live read's STOP means it is not played on
S′. **X53-N1** is not triggered (N1-P read NULL).

**Closed or not pursued at this scale** (verdicts in §4; each closes one form at one dose, and its record names
what stays open): growth at the plateau (X48, N4; `D_MODEL` stays open and unqueued); breadth at the plateau,
except X62 (D1 and D3 UNDECIDED, N1-P NULL, X63 NOT PURSUED, X60-T NO-TRANSFER); from-scratch breadth (stopped for
harm at 50M: not a LOSS at 100M, and procedural teams are not retired by it); from-scratch width 256 (`NO-CLASS`:
not adopted, not retired); more dose on the three from-scratch lineages for strength against Kakuna (X75,
`DOSE-BELOW-BAR` from 200M to 350M: not "dose does nothing", and the lineages stay open as parents); distilling search labels at two recipes (X65, X66); the move-belief gradient lever at
this dose (X69); the leaf-value step (V-RANK: not funded on this evidence). Dropped: X64, N2, PR-1 as first
written, rc72, the 20M stack fork (UNDERSTANDING §6).

## 4. Finished reads, one line each

Since 2026-11-01, newest first. Intervals are 95 % unless marked. A verdict's limits and what it licenses are in
its record; the ledger entry of the same date has the rest.

| read (date) | what was compared | verdict | number | record |
|---|---|---|---|---|
| X75 (12-14) | BOUNDARY-1's three from-scratch lineages at four dose points, 200M to 350M (the last 50M trained in forks; two lineages still climbing in-house at 400M, one stopped at 350M by a compile gate: read round L = 1), against Kakuna on U at fresh deals: the straight-line trend of the win rate on dose | `DOSE-BELOW-BAR` (`trend_L1` SPANS-ZERO, its upper end 0.024 under the +1.2 pp per 100M bar; both reported bootstraps reach the bar), no continuation licence: the from-scratch dose line closes on Kakuna grounds. Not "dose does nothing". Reported: 350M minus 300M −0.53 pp [−2.62, +1.57]; 300M minus 200M +0.14 pp [−2.00, +2.28]; the 350M files minus X72's nominated swap finals −3.47 pp [−5.51, −1.43]. The in-house end crosses were not played | **+0.04 pp per 100M [−1.11, +1.18]** (90 %; 54,000 games) | [PREREG](research_state/measurements/x75_b1_dose_2026-12-07/PREREG.md), [`record/`](research_state/measurements/x75_b1_dose_2026-12-07/record/), Amendment 1 `6e15107fc` |
| X74 (12-08) | the three swap lineages at six dose points, 300M to 460M (X74's four rounds each `GAIN`: `NOT-AT-PLATEAU-AT-CAP`), against Kakuna on U at fresh deals: the straight-line trend of the win rate on dose | `DOSE-PAYS` (`trend_K4` POSITIVE); the probe `NOT-MORE-BY-BAR` (−2.00 pp [−5.34, +1.34]), so the round-4 finals are NOMINATED in place of X72's (§6 item 9). Reported: 460M minus 300M +3.41 pp [+1.41, +5.42]; X74's own 80M `step_U` +1.66 pp [−0.30, +3.62] SPANS-ZERO (not "X74's own rounds paid"); end crosses +3.79 pp over X72's finals, +4.39 over the banked swap finals, +6.57 over C0's (90 %, on the card). The last 80M trained under an fp32 trunk (Amendment 1; one lineage's first 8M in bf16), not separable from the dose | **+1.57 pp per 80M [+0.81, +2.34]** (90 %; 64,760 games) | [PREREG](research_state/measurements/x74_swap_dose_2026-12-04/PREREG.md), [`record/`](research_state/measurements/x74_swap_dose_2026-12-04/record/), Amendment 2 `4e836e92c` |
| X35-A3′ (12-05) | what a fresh 5M responder LEARNS against three P\* + 20M forks trained against nine banked exploiters, minus against C0's finals (64,000 CPU games) | `NO-FALL`, labels none: "training against this family did not close, by a size §15.7 can see, the hole this family finds"; never "exploiters do not help". The guard holds (head to head −1.28 pp [−2.06, −0.50]). Reported, no class: the raw gap fell 9.43 pp, all through the team-familiarity term (Δk0 −9.97 pp). The exploiter rounds are dropped from the league continuation's first build | E′ +0.54 pp [−1.35, +2.44] (90 %) | [PREREG §17](research_state/measurements/x35_a3_main_exploiters_2026-11-16/PREREG.md), [`a3prime/read/`](research_state/measurements/x35_a3_main_exploiters_2026-11-16/a3prime/read/README.md) |
| X73, ENT-STACK (12-04) | on Segment B's three from-scratch candidates (300M, `ent_coef` 0.0125), each +20M swap fork minus its own unchanged fork, head to head (96,000 games, on the card) | `NOT-SEPARATED`: "the swap adds less than +1.34 pp at +20M on these lineages"; `SAMPLE-WIDER` (the forks spread twice the floor's SD) and `SIGN-SPLIT` (+1.31 / +0.06 / −1.75 pp by parent). The swap stays P\*-only; no recipe proposal. Not "the swap does nothing" | −0.13 pp [−1.59, +1.34] (90 %) | [PREREG §17](research_state/measurements/ent_stack_2026-11-28/PREREG.md), [`record/`](research_state/measurements/ent_stack_2026-11-28/record/) |
| X72 (12-03) | the three swap forks carried 4 × 20M to 380M (every round GAIN: `NOT-AT-PLATEAU-AT-CAP`), minus C0's eight finals, against Kakuna on U | `plat_U` POSITIVE; the probe `NOT-MORE-BY-BAR` (−1.79 pp [−5.52, +1.94]), so the finals were NOMINATED to the owner (superseded by X74's on 12-08, §6 item 9). Reported: `dose_U` +0.80 pp [−1.14, +2.73] SPANS-ZERO (not "more dose helps"); end crosses +5.71 pp over the banked swap finals, +7.79 over C0's (90 %, on the card) | **+3.33 pp [+1.95, +4.72]** (90 %; 50,400 games) | [PREREG](research_state/measurements/x72_swap_plateau_2026-11-25/PREREG.md), [`record/`](research_state/measurements/x72_swap_plateau_2026-11-25/record/), Amendment 3 `59cee3ca6` |
| BOUNDARY-1's candidates vs P\* (11-30) | the control cell's three from-scratch runs at 300M, NOT-PLATEAUED, minus P\*, against Kakuna on U | `candidate_U SPANS-ZERO`; P\* stands. Registered WEAK (a true +4 pp reads POSITIVE one time in five): a point estimate, not a finding | +2.79 pp [−1.78, +7.37] (90 %, 2 df) | [PREREG §18](research_state/measurements/boundary1_scratch_2026-11-09/PREREG.md), [`record/plateau_pstar/`](research_state/measurements/boundary1_scratch_2026-11-09/record/plateau_pstar/); spec `33b7fa9cc` |
| Segment B (11-25 to 11-30 15:53 PST) | the same three runs trained from 100M toward their plateau, at the launch pin `15136b616` | NOT-PLATEAUED at the 300M bound: Tier 1 CLIMBING | 75 of 75 plateau checks GAIN; 124.64 GPU-h | the same PREREG, Amendment 6 (`3abdcf118`) |
| Q5-N (11-25) | five PPO epochs at matched dose, from scratch, minus the control cell at 50M | STOPPED-AT-50M: "not continued, no class". Never "no effect"; a tie keeps ten epochs | −1.54 pp [−4.99, +1.91] (90 %) | [PREREG §13](research_state/measurements/q5n_epochs_fresh_2026-11-20/PREREG.md), `9ee285b92` |
| Q6-N (11-24) | the policy read from the trunk through one learned query, from scratch, minus the control cell at 50M | STOPPED-AT-50M: "not continued, no class"; production's tower stays | −0.68 pp [−3.74, +2.39] (90 %) | [PREREG §13](research_state/measurements/q6n_policy_readout_fresh_2026-11-20/PREREG.md), `1b0cea450` |
| X71 (11-23) | what a fresh 5M best responder learns against the final of X67, the swap and X70, minus against C0's | all three `NOT-MORE-BY-BAR`: no veto at this probe's reach, not a clean bill | swap −0.59 pp [−4.12, +2.95]; X67 −1.06 [−4.60, +2.47]; X70 −0.67 [−3.76, +2.41] | [PREREG §13](research_state/measurements/x71_exploitability_probe_2026-11-16/PREREG.md), `335bfabca` |
| X35-A3's gate (11-23) | three 5M main exploiters of P\* against P\* | `gate not EXPLOITS`: phase 2 did not launch. Weak by registration | +1.91 pp [−0.99, +4.81] (90 %) | [PREREG §5.3](research_state/measurements/x35_a3_main_exploiters_2026-11-16/PREREG.md), `6f92bf999` |
| X70 (11-22) | the three swap forks minus four forks with no entropy bonus and no anchor | `ANCHOR-ADDS`, with `ENT-BELOW-SWAP` and `LR-MOVED`: "the anchor OR its entropy level". Reported, deciding nothing: removing the bonus alone reads +3.00 pp [+2.48, +3.51] over C0 (90 %) | +0.73 pp [+0.22, +1.23] (90 %) | [PREREG §15](research_state/measurements/x70_ent0_control_2026-11-13/PREREG.md), `761a5c015`, `2205a2ea2` |
| BOUNDARY-1's survivor looks (11-21) | width 256 minus 128, three from-scratch runs each, at 75M and 100M | both `NO-CLASS`: not a null; width is not adopted and not retired | at 100M, all panels: +0.39 pp [−3.55, +4.32] (90 %, 4 df) | [PREREG §18](research_state/measurements/boundary1_scratch_2026-11-09/PREREG.md), kit `1d592e6cd` |
| V-RANK look 2, final (11-20) | does the search's value rank one position's moves worse on U than on home72? | RANK-HOLDS-ON-U: the leaf-value step is NOT FUNDED on this evidence | Δβ −0.018 [−0.215, +0.167] | `research_state/measurements/v_rank_2026-11-18/PREREG.md`, `c933afd5a`, `98afcb415` |
| BOUNDARY-1's 50M look (11-18) | twelve from-scratch runs: half procedural teams against the pool, width 256 against 128 | breadth STOP-HARM, width CONTINUE. The stop is thin (0.0138 pp past the bar; the reported team bootstrap would read CONTINUE) | breadth, on home72 and forum72: −5.18 pp [−8.35, −2.01] (90 %, 8 df) | [PREREG §8](research_state/measurements/boundary1_scratch_2026-11-09/PREREG.md), [`record/look_50M/`](research_state/measurements/boundary1_scratch_2026-11-09/record/look_50M/) |
| The Kakuna read of the entropy finals (11-18) | the swap's and X67's finals minus C0's, against Kakuna on F and H | the swap KAKUNA-CONFIRMED; X67 UNCONFIRMED, which is not CONTRADICTED. It labels the two PASSes and decides neither | swap +2.61 pp [+0.95, +4.28]; X67 +1.75 [−0.12, +3.63] (90 %) | [X67 PREREG §13](research_state/measurements/x67_entropy_screen_2026-11-09/PREREG.md), `79ccaaa97` |
| CE-3d, the trailing-magnet screen (11-12) | three P\* + 20M swap forks minus C0, head to head | PASS, labelled ENT-LOW (0.49 nats against C0's 1.01). Not separated from X67's forks | +3.97 pp [+3.31, +4.63] (90 %) | [PREREG §16](research_state/measurements/ce3d_magnet_screen_2026-11-11/PREREG.md), `08b998d12`, `e9f55e723` |
| X69, the move-belief light screen (11-11) | the move head trained by its labels alone, on the off-pool belief meter | DROP (screen evidence, never a verdict): the lever closes at this dose | H +0.552 nats [+0.480, +0.624] against a +0.6 bar | [SCREEN](research_state/measurements/x69_move_label_only_screen_2026-11-10/SCREEN.md), `228dec074`, `75abf79d8` |
| X60-T (11-11) | P\* + 20M with human ladder teams in half the pool, minus C0, on forum72 against Kakuna | **X60-T look 2 (final): NO-TRANSFER.** The corpus's own teams gained in-house (+1.69 pp), home72 lost 2.12 pp | Δ_F −0.23 pp [−1.95, +1.49] | [`read_look2/`](research_state/measurements/x60t_h_teams_2026-11-06/read_look2/README.md), `aea028c60`, `1f3a3b38a` |
| X67, the entropy screen (11-11) | three P\* + 20M forks at a quarter of the entropy bonus, minus C0 | PASS, every fork LR-MOVED. It named 0.0125 for BOUNDARY-1's base (§6 item 6) | +1.97 pp [+1.35, +2.59] (90 %) | [README](research_state/measurements/x67_entropy_screen_2026-11-09/README.md), `1bab9e87a` |
| The R9 human clone (11-11) | a behaviour clone fitted to human replays; no game played | TRAINED and REGISTERED; the R9 unit owns the rest | held-out NLL 1.1078 (uniform 1.8388) | `d79f08ec2`, kit `d0e2715d8` |
| X66, ExIt-0H (11-10) | P\* students distilled from S′h's 188k honest labels: agreement with S′h on an unseen panel, minus P\*'s | NOT-DELIVERED; no ExIt-1 is planned on it | −7.05 pp [−7.31, −6.78] | [README](research_state/measurements/x66_exit0h_2026-11-09/README.md), `a2dbc9616` |
| The off-pool belief baseline (11-09) and its light screen X68 | P\*'s belief about unseen species against its Smogon prior, off the pool | REPORTED: 3 to 8 nats worse than the prior; breadth in the loop brings it to the prior. X68 (residuals retrained, trunk frozen): DROP | still 0.74 / 0.68 nats below the prior on F / H | `endstate/design_offpool_belief.md`, `9ba2e80b8` |
| S′-HONEST (11-09) | P\* + S′h minus P\* alone, both against the real Kakuna, on fresh unfamiliar-team deals | GO-HONEST, GOAL-B-REACHED as registered (§1, goal 2b, for its clustered reading) | +2.00 pp [+0.34, +3.51] | [README](research_state/measurements/sprime_honest_play_2026-11-06/README.md), `e81f80657`, pin `e46e3ddf8` |
| X65: ExIt-0 and the learnability probe (11-06) | P\* students distilled from the leaky search's labels | NOT-DELIVERED; the probe reads its departures unlearnable at this scale (descriptive) | −1.26 pp [−1.40, −1.11] | [README](research_state/measurements/x65_exit0_2026-11-05/README.md), `df7288a04`, `0b9e6f354` |
| S′-LIVE (11-05) | P\* + S′ (leak-inclusive) minus P\* alone, against the real Kakuna | GO-LEAKY: it licensed only the honest replication | +4.60 pp [+2.66, +6.48] | [README](research_state/measurements/sprime_live_play_2026-11-01/README.md), `9c2f023e4` |
| N4, the toy capacity screen (11-04) | every trunk FFN 4× wider at the toy plateau, +70M | NO-GO ("used, buys nothing") | +0.46 pp [−0.28, +1.20] (90 %) | `research_state/measurements/n4_capacity_screen_2026-10-27/`, `8ed8164ea`, `31bd9ced9` |
| X59-S's ≥ 1500 follow-up (11-03) | fresh students on higher-rated human rows against self-play rows | rating NOT-RESOLVED; SELF-PLAY-DATA-BETTER | in-house −4.42 pp [−6.07, −2.76] | `71ef78a79` |
| The deviation-only live read (11-01) | S′'s departures from P\* forced against the real Kakuna | STOP | +1.20 pp [−1.55, +3.88] a departure | [README](research_state/measurements/dlive_read_2026-10-28/README.md), `715e0b482`, `276c5b7e6` |

**Before 2026-11-01**, the verdicts §1 and §7 lean on whose numbers are not in §1 (the rest: UNDERSTANDING §3 and
§4, and the ledger):

| lever / read | verdict | effect | record |
|---|---|---|---|
| A1, archive opponent pool; SPRT promotion | NULL, final (both) | +0.19 pp [−1.07, +1.46]; −0.25 pp [−1.65, +1.16] | `806e50931`, `4290d652a` |
| LR-F, hold the learning rate up | UNDECIDED, final, leaning negative | in-house −1.13 pp [−2.45, +0.18] (97.5 %) | `1355d2d3f` |
| X48, per-kind FFN experts at P\* | NO-GO, weak ("experts not engaged") | in-house −0.55 pp [−1.32, +0.21] (90 %) | `b01dc048b` |
| D1, widen the team pool | UNDECIDED, final | Kakuna on U +2.10 pp [−0.92, +5.11]; in-pool −1.61 [−2.90, −0.32] | `eb99ab362` |
| D3, set mutation (look 2, final) | UNDECIDED, terminal | Kakuna on U +2.33 pp [−0.69, +5.35] | `25a736170` |
| N1-P, procedural breadth at the plateau (final) | NULL | F +0.55 pp [−1.26, +2.36]; in-house −3.28 [−4.14, −2.43] | `62e46874a` |
| X63 Stage A, +100M on a 17,876-team union | NOT PURSUED | F −0.69 pp [−3.75, +2.37] | [`reads/`](research_state/measurements/x63_2026-10-29/reads/README.md) |
| X52, practise 36 teams for 5M | UNDECIDED | practised +3.2 pp [−0.2, +6.8]; unpractised +1.3 [−3.5, +6.1] | `42bb0858d` |
| Belief prior mix, λ = 0.25 | NOT DETECTED | +1.50 pp [−2.74, +5.74] | `f299a7243` |
| X59-S, human against self-play data | SELF-PLAY-DATA-BETTER | U vs Kakuna −7.28 pp [−10.29, −4.28] | `c1d2d7fcb`, `5bbba6096` |
| H-MID: does P\*'s critic see the deficit? | CRITIC-MISCALIBRATED-ON-U | at equal V, P\* wins 8.6 pp less on U | `f200258f6` |
| Plasticity probe: has the plateau trunk stopped bending to new data? | NO-LOSS: plasticity loss unlikely | refit speed 0.986× X26 @25M's (bar < 1.10) | `8bebdfe31` |

## 5. How we compare with the state of the art

| opponent | what it is | our result | record |
|---|---|---|---|
| **Kakuna** | Metamon's best public model; 142.8M parameters, offline RL on human and self-play data | home72 **0.598** (ahead); unfamiliar **0.487** (about even, goal not met); P\* + S′h on unfamiliar **0.5145 [0.5008, 0.5282]** (ahead as registered; team-clustered [0.494, 0.535], not established); X72's round-4 finals on unfamiliar 0.523, +3.33 pp [+1.95, +4.72] over C0 (90 %); the same lineages at 460M (X74) 0.530 on other deals, their win rate rising +1.57 pp per 80M of dose [+0.81, +2.34] (90 %; no interval against 0.50 registered for either) | `3010c81ba`, `e81f80657`, `59cee3ca6`, `4e836e92c` |
| **PastaMittens** | Metamon's ensemble | U 0.484 [0.456, 0.512], home72 0.550 [0.501, 0.598]: no stronger than Kakuna | `82f273eff` |
| **Metamon human-only models** | trained only on human replays (SmallRL 14M, LargeRL 195M, LargeIL 194M parameters) | P\* beats all three (0.63–0.79) | `4d8d9eef8`, `df35d1bb0` |
| **Foul Play** (search bot; Gen 9 OU champion) | MCTS over a hand-written evaluator | **By proxy only:** Kakuna draws it, 0.490 [0.422, 0.559], and P\* beats Kakuna on home72. **Never read against P\*.** Our old 75M policy lost 0.388 [0.288, 0.497]. | `8cba100f8`, `e00e78da0` |

So: at the state of the art on familiar teams with a model about 55 times smaller, and level with it on unfamiliar
teams without search, an interval that spans 0.50 (the survey words it "behind";
[`research_state/literature/sota_survey_2026-10-26.md`](research_state/literature/sota_survey_2026-10-26.md),
`fd3a99b65`).

## 6. Decisions waiting on the owner

**Two items are open: items 3 and 9.** Items keep their numbers so that other docs' citations (§6.2, §6.4, §6.5)
resolve. X73 read `NOT-SEPARATED`, so no recipe proposal comes to the owner from the swap (§3 item 2).
Not asked, and the owner's alone: deleting Q5-N's and Q6-N's six runs (their grooming hold is released).

1–2. **Rented compute (a cloud GPU, a rented CPU box): DECLINED by the owner, 2026-11-09** ("No need to rent. I
   barely have any time for this project, so latency isn't urgent"). No rental is planned and longer wall times are
   accepted; the rental runbooks (`ops/cloud_gpu_plan.md`, `ops/cloud_gpu_benchmark.md`) are history.
3. **The history rewrite: OPEN, not run.** It replaces human account names with salted codes in every past version
   of every file, then replaces `main`'s history on GitHub; it is built as a dry-run kit (`39c60355c`,
   [`ops/history_rewrite.md`](ops/history_rewrite.md)). The owner's part: the go, the rulings of that page's
   "Decisions first" section (recommended: purge all 77 accounts, not only the 61 flagged), and a GitHub Support
   request to purge cached copies of the old commits, which only the repository owner can file. Every commit gets a
   new SHA, so this page's gate fails until its SHAs are re-mapped from the table the rewrite writes.
4. **The exchange rate r between home72 and unfamiliar teams: DECIDED, r = 1** (2026-10-29; the owner: "You
   choose"; [X63's PREREG](research_state/measurements/x63_2026-10-29/PREREG.md), AM-X63-R). A breadth lever is
   adopted when Δ_home72 + r · Δ ≥ 0, Δ being its gain against Kakuna on U (X62) or F (X63). It is never changed
   after a launch.
5. **The scale bet, a network wider from step 0: nothing is asked any more.** It launched on 2026-11-12 as
   BOUNDARY-1's from-scratch 2 × 2 (width × team breadth, three seeds a cell); what that left with the owner is
   item 8.
6. **`ent_coef` 0.0125 for BOUNDARY-1: ANSWERED YES, 2026-11-11**, in writing to the orchestrator after X67's PASS,
   for that experiment only (Amendment 2 types it on every run). The production default stays 0.05.
7. **The quota hook** (it blocked every session from 10:28 to 12:59 on 2026-11-10, when the Fable weekly window hit
   100 %): a fix scoped to the model that is out of quota was proposed, and the owner said yes on 2026-11-11 ("Yes
   to both. In general your call."). Nothing is asked.
8. **BOUNDARY-1 after its 50M look: CLOSED by its registered default.** The owner was notified on 2026-11-18 and
   2026-11-21; no ruling came inside the 72 h window, so the default acted at 21:13 PST on 2026-11-24: the control
   cell's three runs (width 128, the pool) are the candidates, no factor is adopted or carried forward, and the wide
   arm is neither retired nor continued past 100M. A ruling the owner makes later governs only what is not yet spent
   (the PREREG's Amendment 6 item 1).
9. **X74's round-4 finals as the in-house baseline candidate: NOMINATED in place of X72's, the owner's decision.**
   X74's `DOSE-PAYS`, with `step_U` not NEGATIVE and the probe not MORE-EXPLOITABLE, licenses `SUPERSEDE` (§4;
   PREREG §12): `rb_x74_swapdose_s7371` / `s7372` / `s7373` at 460M, sha256 pinned in its Amendment 2, replace
   X72's round-4 finals at 380M (nominated on 2026-12-03) as the candidate. Adopting one is
   `python -m main.baselines set … --reason`, on the orchestrator's proposal; nothing is set, and the production
   recipe does not move. The claim is about networks and these three lineages, never "the recipe beats production
   at matched dose"; the last 80M trained under an fp32 trunk (X74's Amendment 1).

## 7. The biggest risks and unknowns

1. **No TRAINING lever we have measured closes goal (b)'s ≈ 4 pp alone; only search does, and only as registered**
   (S′-HONEST, at ≈ 6.6 CPU-min a searched game and not yet a deployable player; clustered on teams the searched score's
   lower bound is 0.494). D1, D3, X52 and the belief mix each read +1 to +3 pp with intervals ±3–4 pp wide, and neither the swap's
   +2.61 pp, X72's +3.33 pp over C0 (0.523 on U) nor X74's dose trend (0.530 on U at 460M) is a goal-(b) read. Kakuna games run on CPU at 160–230 an hour on the shared agent cores, so each look costs days. If
   the levers miss, the fallback is
   [`endstate/strategy_if_levers_null_2026-10-26.md`](endstate/strategy_if_levers_null_2026-10-26.md), re-ranked by
   [REVIEW_2](research_state/measurements/strategy_review_2026-10-26/REVIEW_2.md) (`69c7cd34d`).
2. **The meter itself.** It is unverified whether Kakuna's self-play saw near copies of our unfamiliar-team panel
   (assumption A-K, open). Foul Play has never been read against P\*. In-house meters are blind to the deficit, so
   only slow Kakuna reads steer goal (b).
3. **The plateau may be the recipe, not the ceiling.** Plain training is FLAT and the population levers are NULL,
   yet a best responder still finds +11 pp, training against nine banked exploiters did not measurably lower what a
   fresh one learns (A3′), and the plateau trunk has not lost its plasticity. Holding the learning
   rate up, per-kind FFN experts and a 4× wider toy FFN showed no in-house gain (§4).
4. **The X35 family trains under the legacy packer.** `f4b25238` and its corpus-only pins predate `d8d674b99` and
   launch without the pack oracle, so a new corpus can bring Frustration sets that play at base power 1, unseen.
   Forks against a banked `f4b25238` control stay on that family, but only if the PREREG records the corpus's
   material share. Above 2 % of its teams, the arm needs a packer-backport pin and a matched control. Fresh runs
   train at a post-fix pin.
5. **The compile canary can refuse a healthy run pinned before its fix.** Its bf16 per-parameter rule refused on
   the confirmation slice in six of seven recorded refusals; the 10-30 GPU replay read CONDITIONING at all 5
   states, so a compiled-numerics fault is ruled out there (`7775b2241`). The fixed bar applies to new pins only,
   and the row bar's cap stays 0.72
   ([`training/canary_recalibration_2026-10-28.md`](training/canary_recalibration_2026-10-28.md)).
