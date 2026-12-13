# X75 — BOUNDARY-1's three from-scratch candidates carried past 300M as forks, and their dose read against Kakuna: PRE-REGISTRATION (2026-12-07)

**AMENDED 2026-12-12 (Amendment 1, §18: the read round is L = 1; the `d350` slots hold the 350M archive copies,
pinned in [`slots_L1.json`](slots_L1.json); the L2 state is abandoned unread and the L1 spec is played whole in a
fresh state).**

**Status: REGISTERED 2026-12-07, blind: before any X75 training step, game or read. NOTHING HAS TRAINED and no
launch is authorised by this file.** It was drafted and twice reviewed the same day (§18's revision record), while
X74's Kakuna read was running and unread: no win field of that read was opened (only
`python -m main.reads status`), and nothing here depends on its label. The launch is the orchestrator's GO (§4.4),
through a window chain the Training session builds from §16. Nothing below changes after the first leg launches
except by a dated amendment that says why, written before the game it governs. One amendment is planned and
bounded: §8.2's.

**What licenses it.** BOUNDARY-1's Amendment 6 item 3, at the bound: "A run at 300M without `TIER1_PLATEAU` is
tagged NOT-PLATEAUED … training it further needs a new amendment"
([BOUNDARY-1's PREREG](../boundary1_scratch_2026-11-09/PREREG.md) §18). No banked class gates it: the candidates'
read against P\* was `SPANS-ZERO` on a read registered weak, which "leaves P\* standing" and closes nothing. This
file is that continuation, written as its own full registration so that its Kakuna read has one home; BOUNDARY-1's
PREREG gets a pointer, Amendment 10, in the same commit. X75 is the next free X number
(`git grep -Iw X75 -- designs src scripts` printed nothing before this registration).

**The question.** Do the three from-scratch lineages keep getting stronger past 300M, and does that dose buy
anything against Kakuna on teams they never trained on? In-house they are the fastest-climbing networks the
project has; against Kakuna their dose has never been read.

**The tier is FULL** (`../../README.md` § Registration tiers): its Kakuna label decides whether dose on the
from-scratch line is registered again, and its arm commits up to ≈ 64 GPU-h.

**Abbreviations, and what every code means.**

| code | meaning |
|---|---|
| X75 | this registration: each of BOUNDARY-1's three candidates forked into a new run and trained at most two 50M legs, and the Kakuna read of the lineages' dose |
| BOUNDARY-1, cell C | the from-scratch campaign; its control cell, three runs from step 0 at width 128, the pool's teams, `ent_coef` 0.0125 |
| the candidates, the parents | `rb_b1c_s5101`, `rb_b1c_s5102`, `rb_b1c_s5110` at 300M, each tagged NOT-PLATEAUED (Segment B's end). Their run dirs are protected and are never written here |
| the forks | X75's three new runs `rb_x75_b1c_s5101`, `rb_x75_b1c_s5102`, `rb_x75_b1c_s5110`, each started from one parent's 300M final |
| a lineage | one parent and its fork: files of one lineage at successive doses are successive checkpoints of one training history |
| Segment B | the continuation of the three parents from 100M to 300M in 50M legs, in place (2026-11-25 to 11-30) |
| a leg | 50,000,000 steps of one lineage: leg 1 is the FORK (300M → 350M), leg 2 a RESTART of the fork run (350M → 400M) |
| a leg-round | one leg of every lineage still continuing, in the order `s5101`, `s5102`, `s5110` |
| a node | the plateau tool's checkpoint at a 10M mark: the first periodic checkpoint at or above the mark, below it + 500,000 steps |
| Tier 1, `TIER1_PLATEAU` | `python -m main.plateau`'s in-house test: every 10M the newest node plays the node 50M behind it; a lineage is `TIER1_PLATEAU` once two consecutive checks read FLAT |
| `ent_coef` | the weight of the entropy bonus in the PPO (proximal policy optimisation) loss |
| KL controller | the trainer's adaptive learning-rate rule: it lowers the rate when an update's KL divergence overshoots |
| P\* | `rb_x26_s2601` at step 280,000,170, the production-recipe plateau checkpoint (the named baseline `pstar_plateau`) |
| the swap, X72, X74 | the recipe `--ent-coef 0 --magnet-kl-coef 0.05` on three forks of P\*; X72 carried them to 380M, X74 to 460M |
| `nom` | X72's three round-4 finals at 380M, the networks nominated to the owner as the in-house baseline candidate |
| X73 | the swap tried on forks of these three parents; its unchanged-recipe forks `rb_x73_ctl_s7361`–`s7363` (300M → 320M) are the executed precedent for X75's fork |
| `d200` … `d400` | the five dose arms of the Kakuna read: the lineages' files at 200M, 250M, 300M (the parents' banked nodes) and 350M, 400M (the forks' leg-end finals) |
| read round L | how many of X75's leg marks ALL three lineages reached (0, 1 or 2): the dose arms the deciding trend uses |
| `trend_L<L>` | the deciding Kakuna contrast: the straight-line slope of the arm means on dose |
| the late contrast | the contrast about the last dose the read round holds: `step400_U` (L = 2), `step350_U` (L = 1), `trend_L0` itself (L = 0) |
| psi | the value of a contrast as the rule computes it: the sum of each arm's mean win rate times its coefficient |
| `POSITIVE` / `SPANS-ZERO` / `NEGATIVE` | the Kakuna rule's class of a contrast: its 90 % interval lies above zero / holds zero / lies below zero |
| `DOSE-PAYS` / `DOSE-BELOW-BAR` / `DOSE-UNRESOLVED` / `DOSE-HURTS` | the Kakuna label (§8.3): the trend is above zero / not above zero and below +1.2 pp per 100M / not above zero and not excluded up to that bar / below zero |
| `TIER1-PLATEAU` / `NOT-PLATEAUED-AT-BOUND` / `PRECISION-STOP` | a lineage's arm label when it stops: on Tier 1's plateau / at 400M still climbing / because its canary FATALed or its startup gate refused |
| Kakuna | Metamon's strongest published policy (`metamon:Kakuna`), our external opponent |
| F / H / P / U | the three 72-team panels of unfamiliar teams `forum72`, `heldout72_hpfix`, `p72`; U = the three at equal weight |
| K9(b) | the behaviour-policy consistency check every run is read against |
| the canary | the trainer's compiled-numerics self-test at startup and at updates 10, 100 and 200 |
| rule 5b, rule 8 | the root `CLAUDE.md`'s standing rules: agent CPU work at low priority under a memory cap; a check never decides within a rounding error of its boundary |
| pp, pp per 100M | percentage points of win rate; pp of Kakuna win rate per 100,000,000 steps |
| pin | the commit a run's code is frozen at |
| GPU-h / lane-h | hours of the one card / of one CPU read lane |
| VOID / HOLD | a launch whose record fails a guard / the chain stopping with nothing launched until the orchestrator rules |

**In one paragraph.** One arm, no newly trained control. Each of BOUNDARY-1's three candidates is FORKED at its
300M final into a new run, at the pin and recipe it trained at from step 0, and trained in LEGS of 50M, at most
TWO legs (300M → 400M), round-robin; the parents' protected run dirs are never written. The stop rule is Segment
B's: after each leg a lineage's Tier-1 plateau status is read, a lineage at `TIER1_PLATEAU` stops, every other
takes its next leg up to the bound. **Then the dose is read against Kakuna: the lineages' files at 200M, 250M,
300M, 350M and 400M, beside the three nominated swap finals, on F, H and P at fresh deals, 64,800 games, rule
`b1_kakuna`. The deciding contrast is the straight-line trend of the Kakuna win rate on dose, `trend_L<L>`:
`POSITIVE` reads `DOSE-PAYS`; otherwise the label says whether a rate of +1.2 pp per 100M is excluded
(`DOSE-BELOW-BAR`) or not (`DOSE-UNRESOLVED`).** Price: ≈ 10.6 GPU-h for a fork leg and ≈ 10.4 for a restart leg,
≈ 32 a leg-round, **≈ 64 GPU-h at the bound**; 64,800 Kakuna games, ≈ 57–64 h of wall on three lanes, two thirds
of them playable while the card trains (§14). The honest size of it: three lineages of one recipe; the read sees
a dose rate of +2 pp per 100M nine times in ten or better and the bar's own +1.2 pp six to seven times in ten in
the central case, and it does not resolve +0.6 (§8.4); a `POSITIVE` trend does not show that X75's own legs, as
distinct from the 200M → 300M the parents already trained, are what paid, and X75's dose coincides with a fork
(§8.6). **Disk: the whole plan fits today's 65 GiB, the worst branch included (§13).**

---

## 1. Why now, and what this can and cannot say

**What is banked** (the ledger wins any disagreement with this summary).

| read | result | record |
|---|---|---|
| Segment B's plateau checks, each parent's newest node against the node 50M behind it, 60M to 300M | 75 of 75 `GAIN`, none `FLAT`; each decided at 120 to 1,160 pairs; every run Tier 1 `CLIMBING` at the 300M bound | BOUNDARY-1 PREREG §18, slot S9; ledger 2026-11-30 |
| the three candidates at 300M minus P\*, against Kakuna on U (`candidate_U`, registered WEAK) | +2.79 pp [−1.78, +7.37] (90 %, 2 df), `SPANS-ZERO`; the candidates score 0.500, 0.486, 0.507 on U, P\* 0.470 on the same deals | ledger 2026-11-30 |
| X73's reported cross: each candidate's unchanged-recipe +20M fork against its own 300M parent, in-house | +3.60 / +3.56 / +3.87 pp at 2,000 pairs (no class) | ledger 2026-12-04 |
| X74's four round crosses: the swap lineages, each +20M round against the round before, 380M → 460M, in-house | D +1.301, +1.482, +0.708, +0.806 pp, each `GAIN` (the fixed-finals 90 % interval is D ± 0.31) | X74 PREREG §18, Amendment 2 (`4e836e92c`); round 4's record is `~/.claude/jobs/x35/x74/decide_r4.json`. No ledger entry for these crosses existed at the registration |
| X72's `dose_U`: 80M of swap dose against Kakuna on U | +0.80 pp [−1.14, +2.73], `SPANS-ZERO` | ledger 2026-12-03 |
| X74's Kakuna dose read | RUNNING, BLIND, unread at this registration (its `end` arm about a quarter played) | `python -m main.reads status` only |

**The case, head on.**

1. **These are the fastest-climbing networks we have, by the in-house meter.** A candidate's +20M fork beats its
   parent by ≈ 3.6 to 3.9 pp; the swap lineages now gain ≈ 0.7 to 0.8 pp a +20M round, at about the same card
   price a lineage (≈ 4.2 against ≈ 5 GPU-h per 20M). That is roughly five times the in-house gain per GPU-h. The
   two numbers come from different crosses at different pins and are not a measured ratio.
2. **Against Kakuna the from-scratch line already stands near the swap line, on weak evidence.** The candidates
   read +2.79 pp over P\* on U at 300M; X72's finals read +3.33 pp over the P\* + 20M control. Different deals and
   controls, and the first interval holds zero: a point estimate, not a finding.
3. **They are the project's only three independent lineages near a plateau.** The swap result is a one-parent
   result, and X73 could not replicate it on these runs partly because the parents were still climbing and their
   forks spread twice the floor. A lever replicated "at plateau" on a second lineage needs a second lineage at
   its plateau; this line is the only route to one.
4. **Nobody knows whether the in-house climb is worth anything outside.** X72 and X74 exist because the swap
   line's in-house gains did not obviously carry to Kakuna. The same question is open here and has never been
   read: the candidates' only Kakuna number is one dose point. So the continuation is worth card hours only as an
   experiment that can read its own dose, which is why the end read is a dose trend and not `candidate_U` again.

**The alternatives weighed, and why they are not registered here.**

| candidate | verdict |
|---|---|
| the matched-realised-entropy arm (X70's licence; [draft](../x70_followups_drafts_2026-11-17/DRAFT_PREREG_i_matched_entropy.md)) | **refused by its own blind rule.** The draft's `coef_rule.py pick`, run on X70's four recorded end entropies, exits 3 with `X70-IS-MATCHED` ([`x70_matched_entropy_pick.log`](x70_matched_entropy_pick.log)): X70's forks ended at a mean of 0.4718 nats, within the draft's 0.030 band of the swap's 0.4907, so "X70's own deciding cross already compared the anchor with no regulariser at a matched entropy: no matched arm is trained" (draft §1). The curve would put the bonus near 0.0004, an arm that is X70's again. What X70 left open is the learning rate and the path (its forks ran at 0.83 of the swap's rate), which a matched END entropy does not address. No strength follows from it either way |
| starting an X74 continuation's training now, with its reads waiting on X74's Kakuna label | **not registered: it would undo X74's own gate.** The case for it: the training never touches the Kakuna state, so the read stays blind; a new registration could bind itself to stop at the next launch boundary on `DOSE-BELOW-BAR` or `DOSE-HURTS`; and an idle card costs nothing. The case against, which holds: X74 §12 says a further continuation "needs a new registration AND, on Kakuna grounds, the label", so three of the five labels forbid or reshape what would already be training (`DOSE-BELOW-BAR` and `DOSE-HURTS` close the line; `DOSE-UNRESOLVED` allows it "only together with a sharper Kakuna meter", which cannot be designed before the label); the +1 pp per 80M bar was set as a price ("below that, the card is better spent screening"), and the card is not idle while this registration is ready; a gate turned into a stop rule leaves sunk rounds that argue for being read; and the label is about ten hours away, so the most it saves is two of a round's three launches. After the label, a continuation is the label's to license |
| a fresh-run swap arm (X72's licence; the draft's licence (ii) after `X70-IS-MATCHED`) | not now, for X74 §1's reasons, which stand: the fresh-cell frame's half-width is at least 3.06 pp and X73 read the swap `NOT-SEPARATED` on from-scratch lineages; ≥ 44 GPU-h for a read that cannot see the GUESS |
| MF-2, R9's arms, a league follow-up, a matched-dose production control | MF-2 has no GPU of its own; R9's arms cost ≈ 59–88 GPU-h on a prior of a null; no league arm is registered after A3′'s `NO-FALL`; the matched-dose sentence is needed by no pending decision |
| leaving the card idle | the alternative this is actually compared with tonight: nothing is registered behind X74 |

**What X75 can say.** (1) Whether each of THESE three lineages reads a Tier-1 plateau by 400M (§6). (2) Whether,
on these three lineages, the Kakuna win rate on unfamiliar teams rises with dose from 200M to the read round's
mark, at a reach of about ±0.9 to 1.0 pp per 100M when both leg-rounds run (§8). (3) Reported, with intervals too
wide to decide: where the from-scratch files stand against the nominated swap finals on the same deals (§9).

**What it cannot say.**

1. **Not that X75's own legs are what paid.** The trend pools the banked 200M → 300M with X75's 300M → 400M
   (§8.6 limit 1); the late contrast gates the continuation licence for that reason (§12).
2. **Not that an in-place continuation would have done the same.** X75's dose past 300M is trained in forks;
   §2.2 lists every difference a fork makes and the evidence for each.
3. **Not a recipe claim.** No production-recipe run is trained here; P\* is another lineage at `ent_coef` 0.05.
   Every licensed sentence is about "these three lineages".
4. **Not "from scratch beats the swap".** `nom` is three files of one parent; the lead contrasts are reported.
5. **Not a plateau in §8.3 of `design_evaluation.md`'s sense**: Tier 1 alone names a candidate; Tier 2 (the cycle
   monitor and the panel) is reported and has never been run on these lineages.
6. **Not goal (b)'s level, and nothing about exploitability.** The files' own rates on U are reported with no
   class; no probe is registered (§10).

**GUESS (mine, binding nothing; 80 % ranges).** Every lineage reads `CLIMBING` at 350M and at 400M (probability
≈ 0.8 that all six legs run and L = 2). The Kakuna dose rate is +1.5 pp per 100M (−0.5 to +4).
P(`DOSE-PAYS`) ≈ 0.5, P(`DOSE-UNRESOLVED`) ≈ 0.37, P(`DOSE-BELOW-BAR`) ≈ 0.10, P(`DOSE-HURTS`) ≈ 0.03. The end
files' lead over `nom` is +1 pp (−2 to +4) and spans zero.

## 2. The arm, and the control that is NOT trained

### 2.1 The three forks

| lineage | the parent (protected, never written) | its 300M final: step, sha256 (Segment B's marker; re-hashed at the registration, equal) | the fork run | `--seed` |
|---|---|---|---|---|
| 1 | `rb_b1c_s5101` | 300,029,717, `cdcc7f76735dcff5f3c7f8fb4b95bf111fcd4992e4f8f287da35e22c91c06b74` | `rb_x75_b1c_s5101` | 5101 |
| 2 | `rb_b1c_s5102` | 300,028,635, `9289ce5e5ec35cb4a0f65eae114b604b8d360ab0c8bd1eab547dac726198f807` | `rb_x75_b1c_s5102` | 5102 |
| 3 | `rb_b1c_s5110` | 300,032,754, `586e4805961f190d176e7f2e98974c55ea75a9bdeb024df04b1b0d3463a89c0a` | `rb_x75_b1c_s5110` | 5110 |

**Why forks, and not the parents continued in place.** The twelve BOUNDARY-1 run dirs are protected: "never
thinned, moved or rewritten … until a written owner decision releases them"
(`designs/research_state/models_retention_policy.md`; BOUNDARY-1's Amendment 7 item 1). A restart re-saves
`final_model.zip`, `metadata.json` and the pool in place. No release exists, so X75 writes nothing under
`models/rb_b1c_*`: each lineage's first leg is a FORK into a new run dir, as X26's continuation was (`rb_x26c`)
and as X74's round 1 was. The parents' finals stay the files BOUNDARY-1's read and X73's `load_parent` re-hash
name.

**The fork source is an archive copy, made and verified at the registration.**
`/home/goodlad/gen3ai_archive/x75_b1_dose/parents/<parent>/` holds, for each parent, a byte copy of exactly the
files a fork at this pin reads out of its parent's run dir: `final_model.zip`, `metadata.json`,
`model_config.json`, `snapshots/` (the 20 pool snapshots with `summary.json`, `win_rate_vs_bots.txt` and the
pool's `model_config.json`) and `tb/` (the parent's TensorBoard events, which a fork inherits below its fork
step). 38, 38 and 39 files, 2.4 GiB in all, read-only, each with a `SHA256SUMS` whose every line equalled the
run dir's file at the copy (executed 2026-12-07; the three finals hash to the table above). The file set was
read off the pin's source: `agents.training.lineage.run_dir_of` (the zip's directory), `pool_seed` (its
docstring lists the pool's complete file set), `tb_inherit`, and the four readers of the parent's
`metadata.json` (`main.train.config`, `recipe_surface`, `rust_env_setup`, `human_data_setup`).

**One lever: dose, on a fixed recipe.** The argv types the target, the seed (the parent's own) and the run name;
every recipe knob comes from the parent's record (§4.2). `--fork-lr` is NOT typed: the parents' KL controller
continues, as in X73's unchanged forks.

**No control is trained, and the Kakuna read needs none.** The deciding contrast compares these lineages with
their own earlier files, which exist: no periodic checkpoint of the parents was ever thinned.

### 2.2 What a fork changes against a restart in place, and the evidence for each

X73's three unchanged forks (`rb_x73_ctl_s7361`–`s7363`: the same three parent files, this pin, no lever, +20M,
trained 2026-12-03 to 12-04) are the executed precedent; what was read from them for this table was read at the
registration, on the CPU, from their records and the parents'.

| | a restart in place (Segment B's legs) | X75's fork (leg 1) | evidence |
|---|---|---|---|
| weights, the optimizer's state (Adam's moments), the learning-rate number | from the zip | from the same zip (the archive copy, byte-equal) | the trainer loads both through one path; each X73 fork's `dose.lr_now` equals its parent's to the last digit (1.0047e-4, 8.372e-5, 8.372e-5) and its 204 logged rates never moved |
| the KL controller | live; a new process every 6 h | live, at the parent's rate; `fork_lr None`, `fork_lr_freeze False` | the dry run; `main.dose` reads each X73 fork `lr_median` = its parent's `lr_last` |
| a cosine schedule, the adaptive batch | none | none | the parents' record: `anneal_lr_start_steps=None`, `adaptive_batch 'off'`. So the checkpoint-sidecar hazard of `designs/STATUS.md` §2 (a fork of a final written before `413ca1249`) does not apply: neither lever it protects is on |
| the step counter | continues | continues: `--steps` is absolute, the fork starts at the parent's 300,029,717 | the dry run's `→ +49,970,283 steps`; each X73 fork's lineage `fork_step` and first logged step (300,235,291) |
| epochs, effective batch | 10, 65,536 | 10, 65,536 | `python -m main.dose` on the three parents and the three X73 forks |
| every other recipe value | 45 knobs restored from the run's own record | 41 restored from the PARENT's record; the seed typed; four stable-opponent run flags fall to the parser's defaults | the two dry runs differ in these lines only; in the EXECUTED forks' `metadata.json:cli_args` no value key differs from the parent's except `model`, `run_dir`, `run_name`, `seed`, `steps` and the launcher's own bookkeeping, and `model_config.json` differs in `arch_source` alone |
| the opponent pool | the run's own, on disk | a byte copy of the parent's 20 snapshots and pool metadata, PFSP win rates included (`pool_seed.json`); then its own | each X73 fork's `snapshots/pool_seed.json`: 20 of 20 seeded, none dropped, `fork_step` the parent's step |
| the seed | 5101 / 5102 / 5110 restored | the same number, typed | the dry run: `--seed 5101 (TYPED - from the argv)`. X73's forks typed new seeds; X75 keeps the parent's so that the fork's process starts where a restart's would |
| the run dir | the same | NEW: a cold run compile cache, an empty `best_model`, eval record, snapshot ladder, value sidecar and canary record; `tb/` inherits the parent's curve below the fork | X73's fork dirs |
| the record | role `restart`; ONE pin entry from step 0 | role `fork` with the parent's sha256 and step; ONE pin entry from the fork step | X73's forks' `lineage` and `pin_history` |
| the plateau tool | checks keyed by the run | the tool is asked about the PARENT with the fork as its lineage run, so the parent's 25 decided checks stand and only the new ones are due (§5) | `python -m main.plateau status models/rb_b1c_s5101 --lineage-run models/rb_x73_ctl_s7361`, executed: 25 `GAIN`, the 50M `MISSING_NODE`, two new checks due |
| the guard reader | `main.b1.look check-run` | not that one (§16.11): it wants a fresh lineage and answers `ok: false` on any fork (`main.x73.guards`' own record, 2026-12-01); the X35 kit's K9(b) reader judges a fork's own rows | §15, §16.11 |

**The conclusion.** Nothing in the record says a fork of these parents at this pin trains differently from the
parent continued: the weights, the optimizer, the rate, the controller, the dose arithmetic, the pool's content
and every recipe value carry over, and the three executed forks each gained ≈ 3.6 to 3.9 pp on their parents in
20M, in line with the parents' own `GAIN` checks. **What a fork cannot be shown to equal is the path**: a new run
dir, a re-read pool and a process start are a discontinuity that an in-place restart also has every 6 hours, but
no in-place continuation past 300M exists to compare with, and X73 measured forks of these parents spreading
more than P\*'s (paired leads with an SD of 1.54 pp). That is carried as a limit of the read (§8.6 limit 4) and
simulated (§8.4), not waved away.

**UNVERIFIED, each with the check that covers it:**

1. **A fork whose parent directory is the archive copy**, not the run dir X73 forked from. The launcher's dry
   run resolves it identically (§4.2: five lines differ, each the parent's path). The child-only steps (the pool
   seed, the TensorBoard inheritance, the lineage record) run only on the card: §11's guards read
   `pool_seed.json` (20 snapshots, the archive parent, the parent's step), `tb/INHERITED_FROM.json` and the
   lineage's sha256 after leg 1's start, and a miss is a HOLD before the leg has trained an hour.
2. **An interval restart inside a fork's first leg** (`--restart-interval-hours 6`; X73's forks ran 24 h and
   never restarted). It is the launcher's general path (a fork with progress restarts from its own newest
   checkpoint); §4.3's check repeats after it.

## 3. Legs, order, pin, dose

- **Leg 1 is the FORK** of the parent's 300M final to 350,000,000; **leg 2 is a RESTART** of the fork run from
  its own `final_model.zip` to 400,000,000 (`x75_rule.target`). Leg 1's realised dose is +49,970,283 /
  +49,971,365 / +49,967,246 steps, because the parents landed a few rollouts past 300M.
- **Order: round-robin**, `s5101`, `s5102`, `s5110`: leg 1 of every lineage before any leg 2, so a stop for any
  cause leaves the lineages within one leg of each other.
- **Pin `15136b61634b667bb9da5ccc6647ff9265238829`**, the parents' launch pin from step 0, on every leg. It is on
  main and carries `src/main/launcher/pinned_data_test.py`, so queuing X75 freezes no `data/` change (executed).
- **No signalled stop** (BOUNDARY-1's Amendment 5: at this pin a stop signal inside a compiled update saves
  nothing). A leg ends by reaching its step, and the stop rule is read only at leg ends.
- **`--restart-interval-hours 6`**, the parents' own interval through Segment B: one interval restart falls
  inside a ≈ 10.4 h leg.
- **After every leg, before that lineage's next leg,** the fork run's `final_model.zip`, `model_config.json` and
  `metadata.json` are COPIED to `/home/goodlad/gen3ai_archive/x75_b1_dose/finals/L350/<fork run>/` (or `L400`)
  with their sha256 in a `finals.json` beside them (X72's schema). The Kakuna read plays these copies, never a
  run dir's live final.
- **Nothing under `models/rb_b1c_*` is written, thinned, moved or deleted, by this registration or its chain.**
  The read's nine banked files and the plateau tool's older nodes are read from those dirs in place.
- **No periodic checkpoint of the three fork runs is thinned** until §8's record exists (the plateau ticks need
  their 10M nodes). The code holds it: `rb_x75_b1c_` is a held prefix in `tiers.OPEN_FRESH_CELLS`
  (`src/main/ops/archive_grooming/tiers.py`, with this registration; `models_retention_policy.md`), so no
  grooming plan and no `--thin-run` may touch a fork run until the commit that records the read releases it.
- **The chain may be PAUSED between legs** by the orchestrator (the `NO_GO` marker, §16) to give the card to a
  higher-ranked item, an X74 continuation its label licenses among them. A pause is not a stop: it sets no label
  and the chain resumes at the next leg. A leg is never interrupted for a pause.

## 4. The launch commands, their validation, and the GO

### 4.1 The commands

```bash
PIN=15136b61634b667bb9da5ccc6647ff9265238829
# leg 1, lineage s51NN in (5101, 5102, 5110): the FORK
python -m main.launcher --restart-interval-hours 6 --pin-commit $PIN \
  --model /home/goodlad/gen3ai_archive/x75_b1_dose/parents/rb_b1c_s51NN/final_model.zip \
  --steps 350000000 --device cuda --log-level periodic --seed 51NN --run-name rb_x75_b1c_s51NN
# leg 2: a RESTART of the fork run
python -m main.launcher --restart-interval-hours 6 --pin-commit $PIN \
  --model /home/goodlad/dev/gen3ai/models/rb_x75_b1c_s51NN/final_model.zip \
  --steps 400000000 --device cuda --log-level periodic
```

Nothing else is typed: no `--fork-lr`, no `--ent-coef`, no `--allow-torch-switch`. Leg 1 is X73's unchanged-fork
form with the parent's seed, the archive path and Segment B's 6-hour interval; leg 2 is Segment B's resume form.

### 4.2 What was validated, on CPU, at the registration

Run from the registering worktree at main `4e836e92c` with `CUDA_VISIBLE_DEVICES=""`, nice 19 on the agent cores;
nothing was created under `models/` (no `rb_x75*` directory exists). The dry runs were re-run for the
registering commit (2026-12-07 ≈ 22:30 PST, main still `4e836e92c`); the transcripts beside this file are those.

- **`python -m main.checkargs --argv "$(cat argv_x75_leg1_s51NN.txt)" --pin 15136b61…`: exit 0, all three**
  ([`checkargs_x75_leg1_s5101.txt`](checkargs_x75_leg1_s5101.txt), `…s5102`, `…s5110`; each was produced from its
  argv file, [`argv_x75_leg1_s5101.txt`](argv_x75_leg1_s5101.txt) and siblings, which hold the trainer's argv
  exactly as §4.1 types it after the two launcher flags).
- **`python -m main.launcher --dry-run --restart-interval-hours 6 --pin-commit … $(cat argv file)`: exit 3, all
  three** ([`dryrun_x75_leg1_s5101.txt`](dryrun_x75_leg1_s5101.txt) and siblings), stopping at exactly the
  registering shell's own two refusals (the hidden card; nice 19). Each resolves: `role : FORK of
  …/x75_b1_dose/parents/rb_b1c_s51NN`; run dir `…/models/rb_x75_b1c_s51NN [would be created]`; pin `15136b61…`
  (source: `pin_commit`); 41 untyped knobs restored from the PARENT's record, among them **`ent_coef=0.0125`**,
  `n_epochs=10`, K9(b) `warn`, `--checkpoint-every-steps 1000000`; `--seed 5101 (TYPED)`; `--fork-lr None`;
  `--steps 350,000,000 vs checkpoint at 300,029,717 (sidecar) → +49,970,283 steps` (`s5101`); `run torch :
  2.8.0+cu126` and an `interpreter :` line at torch 2.8.0+cu126 (Amendment 6 item 8's precondition); `fork arch:
  compatible`; `gpu health: OK`; disk **65.02 GiB free against 15.68 GiB REQUIRED** (§13).
- **The same fork from the parent's RUN DIR**, as X73 launched it
  ([`dryrun_fork_from_run_dir_s5101.txt`](dryrun_fork_from_run_dir_s5101.txt)): the two transcripts differ in
  five lines, each the parent's path. A dry run creates nothing; X75 never launches this form.
- **Leg 2's form** cannot be dry-run on a run that does not exist. Its shape was run against the banked X73 fork
  `rb_x73_ctl_s7361`, a fork of the same parent at this pin
  ([`dryrun_restart_form_on_banked_x73_ctl_s7361.txt`](dryrun_restart_form_on_banked_x73_ctl_s7361.txt)): `role
  : RESTART of …/rb_x73_ctl_s7361`, `→ +49,907,726 steps`, 15.64 GiB REQUIRED. A dry run creates nothing, and
  X75 never launches on an X73 run.
- **`python -m main.dose`** on the three parents and the three X73 forks, and the record diffs of §2.2:
  executed; the table there is their output.

**UNVERIFIED, each with the check that covers it:** §2.2's two items; and

3. **The dry run from a nice-0 shell with the card visible** (no lease in the registering session): GO condition G3.
4. **The startup compile gate and the canary past 300M under the bf16 trunk** (§7).

### 4.3 What every START must show

The dry run before the leg: the role, pin, `ent_coef=0.0125`, torch, seed, `--fork-lr None` and `--steps` lines
of §4.2. **After every start of the child, the launch and each interval or crash restart alike,** within 1,800
seconds the child's log shows the hyperparameter table's row `|    ent_coef   | 0.0125   |` and no
`[MAGNET] --magnet-kl-coef` line and no `[ModelVersion] FATAL`, and the file the child loaded is the one §11
allows for that kind of start; after leg 1's first start the pool-seed, inheritance and learner-seed records are
read as well. §16.6 has the exact strings. A miss HOLDs the chain. The chain does not signal the run (§3): a leg
that came up wrong is reported to the orchestrator, who rules.

### 4.4 The GO conditions (the orchestrator's, with the Training session)

| | condition |
|---|---|
| G1 | a line containing `X74 POST-STOP COMPLETE` is in `~/.claude/jobs/x35/status.txt` (it exists: 2026-12-07 22:22:19), the card is empty, and the launching session holds the GPU lease with at least 46,800 s left |
| G2 | each archive parent's `SHA256SUMS` verifies and its final hashes to §2.1's sha256; each parent's RUN-DIR final still hashes to the same (the parents were not written); the nine banked nodes and the three `nom` files hash to `read_spec_kakuna_L2.json` |
| G3 | the launcher's dry run of the next leg exits 0 with the card visible from a nice-0 shell, and prints §4.2's lines |
| G4 | **per leg-round, before its first leg:** free disk ≥ that leg's REQUIRED figure + 18.0 GiB in round 1 (2 × 3.5 for the round's other two legs, 11.0 for the Kakuna lanes) or + 9.4 GiB in round 2 (2 × 2.8, and 3.8); the constants always apply (`x75_rule.py g4 <round> <REQUIRED> <free>`). Before each later leg of the round: free ≥ its own REQUIRED figure. Short ⇒ HOLD; the chain deletes nothing (§13) |
| G5 | each lineage's plateau status was read after its last leg with no check at or below that step still due, and it is one the stop rule continues on (§6) |
| G6 | the chain, the archive step and the guard reader are built from §16 and checked (§15); until then no launch |
| G7 | the GO marker `~/.claude/jobs/x35/x75/GO_X75` names a commit that carries this file unchanged since it landed, or a dated amendment, and BOUNDARY-1's PREREG with its Amendment 10; no `~/.claude/jobs/x35/x75/NO_GO` exists |

## 5. The stop rule's meter: the plateau ticks

Amendment 6 item 3's meter, on a forked lineage. The tool is asked about the PARENT, with the fork as its lineage
run:

```bash
python -m main.plateau tick   models/rb_b1c_s51NN --lineage-run models/rb_x75_b1c_s51NN
python -m main.plateau status models/rb_b1c_s51NN --lineage-run models/rb_x75_b1c_s51NN --json
```

with the tool's defaults and none typed (Δ = 10M, lag 5, slack 500,000; H0 0.50 / H1 0.52, α = β = 0.05, 40-pair
batches, cap 6,000 pairs). The tool keys every check by the run it is asked about, so under the parent's name
**the 25 checks Segment B decided stand, nothing is replayed**, and the fork's checkpoints supply the nodes past
300M (a run's own file wins at a mark both hold, and the parent holds none past 300M). The tool writes only to
the run archive's ledger, never into either run dir. A leg makes five new checks due (310M against 260M … 350M
against 300M), each a fork node against a parent node, or a fork node against a fork node from 360M on.

**Executed at the registration** on the banked X73 fork (`python -m main.plateau status models/rb_b1c_s5101
--lineage-run models/rb_x73_ctl_s7361 --json`, and `tick --dry-run`): 25 `GAIN`, the 50M check `MISSING_NODE`,
Tier 1 `CLIMBING` as of 300M, and exactly the two checks that fork made possible (310M, 320M) listed as due.
Nothing was played. (Asked the other way round, about the fork with the parent as lineage, the tool lists the
25 parent-era checks as due again under the fork's name; X75 never asks it that way.)

**Before a lineage's FIRST tick**, the status must show exactly that: 25 checks `GAIN` (60M to 300M), the 50M
check `MISSING_NODE` (structural: Segment B's ruling) and nothing else decided; otherwise HOLD.

The ticks run on the agent cores in rule 5b's shape while the next leg trains, or with `--device cuda` under the
lease between legs; which, and every check's verdict, are recorded. The status is read only when no check at or
below the leg's end step is still due. A `MISSING_NODE` check at 60M or above is a HOLD, never played against a
substitute.

## 6. The stop rule ([`x75_rule.py`](x75_rule.py); self-check [`selfcheck.log`](selfcheck.log))

### 6.1 Per lineage, read only at a leg end (`x75_rule.py next <status> <legs done>`)

| the lineage's `tier1.status` after its leg n (n = 0 before leg 1) | action | arm label | its stop mark |
|---|---|---|---|
| `TIER1_PLATEAU` | STOP | `TIER1-PLATEAU` | 300M + 50M × n |
| `CLIMBING`, `FLAT_ONCE`, `CONTINUE` or `NOT_YET`, n < 2 | CONTINUE to leg n + 1 | — | — |
| the same, n = 2 | STOP | `NOT-PLATEAUED-AT-BOUND` | 400M |
| any other value, or a check still due | HOLD | — | — |
| its canary FATALed or its startup gate refused (§7; `x75_rule.py precision-stop <legs done>`) | STOP | `PRECISION-STOP` | 300M + 50M × (its completed legs) |

**When a lineage stops before finishing leg 1** (its stop mark is 300M) the read round can no longer exceed 0:
the rule's output then carries `chain: HOLD-AFTER-THE-LEG-IN-FLIGHT`, and the chain finishes the leg that is in
flight, launches nothing further and HOLDs for the orchestrator's ruling (62 GPU-h for a read the banked nodes
alone could give is the orchestrator's to weigh). A stop at 350M or 400M leaves L ≥ 1 and the chain continues with
the other lineages as registered.

### 6.2 The bound, and the hours stop

At most two legs a lineage, six in all (400M). The bound binds in STEPS. It is two legs because that doubles the
dose span the Kakuna read has past 300M and brings its reach under 1 pp per 100M (§8.4), at a price the card pays
in about 2.7 days; it is not a claim that 400M suffices.

**The hours stop is ONE number: 280,435 seconds** (`x75_rule.HOURS_STOP_S`: 1.25 × six legs × Segment B's mean
leg, 448,696 s over twelve legs; 77.9 GPU-h). The realised figure is the sum of the wall column of the chain's
`legs.tsv` (Segment B's schema: run, target, start epoch, end epoch, wall seconds, launcher rc; a faulted launch
is no row). Before each leg the chain runs `python x75_rule.py hours-stop <legs.tsv>`; `no_further_leg: true`
launches nothing further and the rest goes to the orchestrator. The self-check holds the boundary (280,434 s
launches, 280,435 s does not).

### 6.3 The read round L (`x75_rule.py read-round <l1> <l2> <l3>`)

L = the number of X75's leg marks that ALL three lineages reached with valid legs: the least of the three
lineages' completed legs. L = 2 when every lineage has a 400M final; L = 1 when every lineage has a 350M final and
not every one a 400M final; L = 0 otherwise. **A lineage that stops early lowers L for the read**, whatever its
label (`TIER1-PLATEAU`, `PRECISION-STOP`, a VOID or faulted leg the orchestrator does not re-run). The other
lineages' later finals are then archived, are played in NO Kakuna read under this registration (no spec names
them, §8.2), and are reported in-house only (§9). At L = 1 the chain goes on as registered; when L can no longer
exceed 0 it HOLDs (§6.1).

### 6.4 What the stop rule has shown so far (no simulation is registered)

The rule is `plateau_t1_gsprt`, the project's registered Tier-1 test; its operating characteristics are the
tool's own (`designs/endstate/design_evaluation.md` §8.1) and are not re-simulated here. On the parents it
decided 75 checks, all `GAIN`, at 120 to 1,160 pairs each. A lineage needs two consecutive FLAT checks to stop,
so a stop inside X75's 100M is expected only if the climb ends abruptly.

## 7. Precision, the canary and the pin's known hazards

- **The registered default: no precision switch.** The parents trained with a bf16 trunk and the forks inherit
  it. X74's Amendment 1 found that the swap lineages' sharpened policies tripped the bf16 gates past 380M. These
  lineages keep an entropy bonus (`rb_b1c_s5102`'s last logged entropy at 300M is 0.598 nats, against the swap
  lineages' ≈ 0.38), so the same failure is less likely here; it is not excluded. **A lineage whose canary FATALs
  or whose startup compile gate refuses STOPS with `PRECISION-STOP` at its last completed leg; nothing is
  retried, no `--canary-shift-max` and no `--trunk-precision fp32` is typed, and L is the least over the three
  lineages (§6.3), disclosed with the read.** The other lineages go on, unless the stopped lineage had not
  finished leg 1, in which case the chain HOLDs after the leg in flight (§6.1). Training the stopped lineage further at
  another precision is a new dated amendment, which would have to disclose the confound as X74's did; none is
  pre-ruled. A canary family bar does not exist for `rb_x75_b1c_*` at this pin.
- **The pin predates three guards** (`designs/STATUS.md` §2, hazards): the T2 output-integrity guard, the
  forensic crash save, and the fix for the last update being logged twice. A crash resumes on the same pin from
  the checkpoint `latest.txt` names (BOUNDARY-1's Amendment 5); the diagnostics of §9 keep the later-written row
  where two share a step.
- **A card fault is not a leg.** A launch that dies with `rc` other than 0 from a cause outside the pin's code is
  no row of `legs.tsv` (Segment B's ruling for its leg 9); the chain HOLDs and the orchestrator rules on a re-run
  from the same file (for leg 1: after the dead fork dir is moved aside, TRAINING_RUN_SOP §4).

## 8. The decisive read: the dose, against Kakuna, on unfamiliar teams

### 8.1 What is played: three registered specs, one per read round ([`make_spec.py`](make_spec.py))

| spec | sha256 | read name | files | games |
|---|---|---|---|---|
| [`read_spec_kakuna_L2.json`](read_spec_kakuna_L2.json) — **the spec the read starts on** | `1612c150735447eed686c21da6fcb98402ea2b89fb6c29e789be57110f28b642` | `x75_kakuna_L2_2026-12-07` | `d200`–`d400`, `nom`: 18 | 64,800 |
| [`read_spec_kakuna_L1.json`](read_spec_kakuna_L1.json) | `e26d25fdb633f00a98284af5e3bf21c415da168d6f1186f64def29dc6cdf846d` | `x75_kakuna_L1_2026-12-07` | `d200`–`d350`, `nom`: 15 | 54,000 |
| [`read_spec_kakuna_L0.json`](read_spec_kakuna_L0.json) | `1a1f98ab61a8b8358dbc730055eb9d702a320b91add1e6a0d0fd3d53637f42ab` | `x75_kakuna_L0_2026-12-07` | `d200`–`d300`, `nom`: 12 | 43,200 |

Each spec holds ONLY its own read round's models and its own trend, so each can be recorded whole. `check-spec`
exits 0 on all three from the registering worktree ([`check_spec_L2.txt`](check_spec_L2.txt), `…_L1`, `…_L0`).
**UNVERIFIED:** `check-spec` from the clean checkout at the pin (the read-only checkouts were not touched for
this registration); it is run before `plan`.

`python -m main.reads` ([`../../../tools/reads.md`](../../../tools/reads.md)), rule `b1_kakuna`, opponent
`metamon:Kakuna`, in all three:

| arm | mark | files | ref |
|---|---|---|---|
| `d200`, `d250`, `d300` | 200M, 250M, 300M | the three parents' plateau nodes at the mark (periodic checkpoints in BOUNDARY-1's run dirs, read in place) | `pinned`, each hashed at the registration |
| `d350`, `d400` | 350M, 400M | the three forks' leg-end finals | `final` refs on read SLOTS (§8.2) |
| `nom` | 380M of another lineage | X72's three round-4 archive copies | `pinned`, X72's Amendment 3 sha256 (re-hashed at the registration) |

Panels `forum72`, `heldout72_hpfix`, `p72`; **unit seeds 120–179**: fresh deals at this pin and on these panels
(X72's read played 0–59, X74's 60–119, BOUNDARY-1's candidate read 0–35), so every cell is unseen, `nom`'s
included; 1,200 games a file a panel, CPU only. `min_games_frac` 0.95; `allow_partial_at_stop` false; bootstrap 10,000 draws, seed 20261207
(reported). **Pin `15136b61634b667bb9da5ccc6647ff9265238829`**: the lineages' training pin, at which the parents
and P\* played BOUNDARY-1's read, and X72's and X74's read pin, at which the `nom` files played both.

**The 300M arm is the parent's NODE, not the candidate final.** The banked arms are the plateau tool's nodes
(steps 200,000,041 to 300,000,162) because the 200M and 250M leg-end finals were overwritten by Segment B's next
leg; the new arms are the forks' leg-end finals (≈ 30,000 to 80,000 steps past the mark). The two kinds differ by
under 0.2M steps of a 50M step (§8.6 limit 5).

**ONE state a spec**: the L2 read's is `/home/goodlad/gen3ai_archive/x75_kakuna_L2_2026-12-07/state`, ONE group
`kakuna`, played from a clean detached checkout at the pin (`/home/goodlad/dev/gen3ai-reads/x72_kakuna_15136b61`
if it verifies: `rev-parse` and a clean tree, both true at the registration; else a fresh one). `b1_kakuna` imports no
banked cell.

**When it plays.** The twelve banked files of the L2 state (`d200`–`d300` and `nom`, 43,200 games) do not depend
on X75's training. They may play from the moment the chain has written §16.10's line `X75W: BANKED KAKUNA CELLS
MAY START` (leg 1 of the first lineage has started and passed §4.3's check), which is when a read is certain to follow; not before. **X74's read
has the lanes first**: no X75 unit is planned before X74's record exists. The six slot files (21,600 games) play
into the same state once their slots are filled. **One look:** no win field of any X75 state is read (no
`assemble`, `record` or `decide`, and no unit's result) until every planned unit of the state that will be
recorded is counted, or exhausted after a resume; only `status` is read meanwhile.

**`allow_partial_at_stop` is `false` in all three specs.** The flag exempts only the unplayed units of RESOLVED
models at a registered stop; X75 registers no stop and never records a partial read, and a slot that is never
filled is an unresolved model, which that flag does not cover (the reviewer's check, 2026-12-07: with the `d400` slots empty the rule reads the L2 spec `INCONCLUSIVE`).
That is why there are three specs.

### 8.2 The one planned amendment, and what happens when L < 2

The slot refs are `final` refs on `/home/goodlad/gen3ai_archive/x75_b1_dose/kakuna_slots/d<mark>_s51NN/`,
`min_step` the mark, `quiet_s` 300, and the `done_marker` line `X75 KAKUNA SLOTS VERIFIED d<mark>` in
`…/kakuna_slots/SLOTS_VERIFIED_d<mark>`. Until a mark's marker holds its line, that mark's files are WAITING and
none of their units is planned (X72's Amendment 3 and X74's Amendment 2 executed this mechanism).

After the arm has stopped (every lineage STOPPED, or the chain abandoned at a pause or an unresolved HOLD) and
BEFORE any slot game, a dated amendment appended to this file records: each lineage's arm label and stop mark;
**L** (`x75_rule.py read-round`); and, for each mark ≤ L, the three (archive path, sha256) of that mark's
`finals.json`, also committed as `slots_L<L>.json` (a map from slot label to sha256). Each slot of a mark ≤ L then
receives `final_model.zip`, `model_config.json` and `metadata.json` copied from the archive copy and is hashed
equal to it; the amendment is committed after the end line of every chain that checks this directory; only then
are the marker lines written (as `X75 KAKUNA SLOTS VERIFIED d<mark> amendment=<its commit>`). No spec is edited.
**The check of the played slot files against the amendment is automatic:** `x75_rule.py verdict <record.json>
slots_L<L>.json` refuses (exit 3, a HOLD, never a read) unless every slot model in the record carries the
amendment's sha256.

**When L = 2** the L2 state is completed and recorded.

**When L < 2** (a lineage stopped early, §6.3): **the L2 state is ABANDONED UNREAD.** No win field of it is ever
read, no `record` is run on it, and it is not deleted by this registration. The amendment names the L spec, and
**the L spec is played whole in a FRESH state** (`/home/goodlad/gen3ai_archive/x75_kakuna_L<L>_2026-12-07/state`),
on the same unit seeds, which stay unseen because the abandoned state was never read. The slots of marks above L
are never filled and no file above L is played against Kakuna under this registration. **The price of that
branch, stated now:** L = 1 replays 54,000 games (≈ 48–53 h on three lanes, ≈ 18 GiB), L = 0 replays 43,200
(≈ 38–43 h, ≈ 15 GiB), on top of whatever the abandoned state already cost and holds. It is paid so that the
banked cells can play beside the training in the likely case (GUESS: L = 2 with probability ≈ 0.8).

**The amendment changes nothing else**: no arm, panel, seed, count, contrast, level, class, bar or pin. It is
written knowing the in-house plateau checks and blind to every Kakuna game of this read.

### 8.3 The statistic, the classes and the label

**The deciding contrast is `trend_L<L>`**: the least-squares slope of the arm means on dose, over the marks all
three lineages reached, on F, H and P at equal weight. Integer coefficients (they sum to 0; an arm whose
coefficient is 0 is not named):

| L | marks | `d200` | `d250` | `d300` | `d350` | `d400` | pp per 100M = psi × | the late contrast |
|---|---|---|---|---|---|---|---|---|
| 0 | 200M, 250M, 300M | −1 | — | +1 | | | 1 | `trend_L0` itself |
| 1 | 200M … 350M | −3 | −1 | +1 | +3 | | 1 / 5 | `step350_U` = `d350` − `d300` |
| 2 | 200M … 400M | −2 | −1 | — | +1 | +2 | 1 / 5 | `step400_U` = `d400` − `d300` |

The class is `b1_kakuna`'s own, from its analytic two-way (run and team) interval at level 0.90: **`POSITIVE`**
iff the lower end > 0; **`NEGATIVE`** iff the upper end < 0; **`SPANS-ZERO`** otherwise; an end within 0.005 pp
of 0 is AT-BOUNDARY and takes `SPANS-ZERO` (the rule's rule 8). The last-but-one column converts psi and the
interval ends to pp per 100M, a change of unit that cannot change a class (`x75_rule.per_100m`; the self-check
holds that a line of 1 pp per 100M reads exactly 1, and that each spec's coefficients are this table's and that
each spec holds its own trend and no other).

**The label** (`python x75_rule.py verdict <the read's record.json> [slots_L<L>.json]`). **The read round is not
typed: it is the registered spec whose sha256 and read name the record carries**, and a record of any other
read, rule or spec is refused, as is a read round outside 0 to 2 anywhere in the rule and a missing or unreadable input file (each
a clean `REFUSED`, exit 3, never a traceback; the self-check holds each).
The class and the interval ends come from the record itself, in the rule's own units:

| label | iff |
|---|---|
| **`DOSE-PAYS`** | `trend_L<L>` is `POSITIVE`, **wherever its upper end lies**: a positive trend whose upper end is below the bar still reads `DOSE-PAYS` (the bar only splits a trend that is not positive) |
| **`DOSE-HURTS`** | it is `NEGATIVE` |
| **`DOSE-BELOW-BAR`** | it is `SPANS-ZERO` and its upper end, in pp per 100M, is below **+1.2** by more than 0.005 |
| **`DOSE-UNRESOLVED`** | it is `SPANS-ZERO` and its upper end is at or above that; an upper end within 0.005 pp per 100M of the bar is AT-BOUNDARY, takes `DOSE-UNRESOLVED` and is recorded (rule 8) |

**The continuation licence is tied to the late segment** (`x75_rule.continuation_licence`, printed by `verdict`):
`CONTINUATION-MAY-BE-REGISTERED` iff the label is `DOSE-PAYS` AND the late contrast's class is not `NEGATIVE` AND
its point estimate is above 0 by more than 0.005 pp; a point estimate within 0.005 pp of 0 is AT-BOUNDARY, gives
no licence and is recorded (rule 8). This is a deterministic guard against the one case the trend cannot see by
itself (the banked dose paid and X75's did not, §8.6 limit 1); it is not a test of the late segment, whose own
interval is ≈ ±2.3 pp wide.

**Why +1.2 pp per 100M is the bar.** It is X74's bar at X75's price. X74 set +1 pp per 80M of swap dose, 51.6
GPU-h on three lineages, as "under a tenth of the swap's first-round rate per GPU-h: below that, the card is
better spent screening". 100M on these three lineages costs ≈ 63 GPU-h; the same pp per GPU-h is +1.2 pp per
100M. A judgment about price, stated before any game; it is not a claim that smaller gains are worthless.

**REPORTED, never deciding:** `banked_U` = `d300` − `d200`; `step350_U` and `step400_U` where they are not the
late contrast; **`lead300_U`, `lead350_U`, `lead400_U`** = the from-scratch arm − `nom`; each arm's mean on U and
by panel; both bootstraps.

### 8.4 Power ([`kakuna_power.log`](kakuna_power.log): [`kakuna_power.py`](kakuna_power.py), through the rule's own `contrast` / `classify` and this file's `kakuna_verdict`; 600 simulated reads a cell)

BOUNDARY-1's ASSUMED team model (our-team SD 10 pp, their-team SD 9 pp, team-by-arm interaction 5 pp), the three
lineages persisting across the dose arms, a response linear in dose at a true rate r (pp per 100M):

| read round L | lineage SD / file SD (pp) | median half-width (pp per 100M) | false `POSITIVE` at r = 0 | P(`DOSE-PAYS`) at +0.6 | +1.2 | +2 | +3 | P(`DOSE-BELOW-BAR`) at r = 0 |
|---|---|---|---|---|---|---|---|---|
| **2** | 0 / 0 | 0.87 | 0.01 | 0.24 | 0.78 | 1.00 | 1.00 | 0.83 |
| | 1 / 0.5 | 0.91 | 0.01 | 0.21 | 0.70 | 0.99 | 1.00 | 0.68 |
| | 1 / 1 | 1.01 | 0.03 | 0.21 | 0.58 | 0.94 | 1.00 | 0.54 |
| | 2 / 1 | 1.39 | 0.01 | 0.11 | 0.39 | 0.76 | 0.97 | 0.34 |
| | 1 / 1.5 | 1.25 | 0.04 | 0.18 | 0.42 | 0.84 | 0.99 | 0.39 |
| 1 | 1 / 0.5 | 1.29 | 0.00 | 0.11 | 0.38 | 0.84 | 0.99 | 0.36 |
| 0 | 1 / 0.5 | 2.33 | 0.01 | 0.02 | 0.10 | 0.31 | 0.65 | 0.10 |

Coverage of the true slope is 0.92 to 0.99 in every row above. The rule's pooled within-arm variance holds a
persistent lineage offset that the trend itself cancels, so a large lineage SD widens the interval without moving
the truth: the 2 / 1 row errs wide. With no team-by-arm interaction the 1 / 0.5 row reads 0.89 pp and 0.74 at
+1.2. The central case is a lineage SD of 1 pp and a file SD of 0 to 1 pp: BOUNDARY-1's candidate read saw the
three runs' scores on U spread by 1.08 pp at 2,160 games a file, where game noise alone is 1.08 pp.

**The two ways the lineages can differ that do NOT cancel in the trend** (the log's parts 7 and 8, L = 2, lineage
SD 1 / file SD 0.5; "coverage" is of the MEAN slope r, which is what a sentence about the recipe would need and
what X75 does not claim):

| what differs by lineage | its SD | median half-width (pp per 100M) | coverage of the mean slope | P(`POSITIVE`) at r = 0 | P(`NEGATIVE`) at r = 0 | P(`DOSE-PAYS`) at +1.2 | +2 | P(`DOSE-BELOW-BAR`) at r = 0 |
|---|---|---|---|---|---|---|---|---|
| its own dose slope (pp per 100M) | 0.5 | 0.93 | 0.93–0.95 | 0.03 | 0.04 | 0.64 | 0.97 | 0.60 |
| | 1.0 | 1.01 | 0.84–0.87 | 0.07 | 0.07 | 0.57 | 0.92 | 0.48 |
| | 1.5 | 1.18 | 0.74–0.78 | 0.11 | 0.12 | 0.49 | 0.77 | 0.40 |
| its fork's own offset on `d350` and `d400` (pp) | 0.5 | 0.93 | 0.96–0.97 | 0.02 | 0.02 | 0.65 | 0.97 | 0.60 |
| | 1.0 | 0.96 | 0.92–0.96 | 0.02 | 0.02 | 0.61 | 0.95 | 0.58 |
| | 1.5 | 1.07 | 0.85–0.91 | 0.07 | 0.09 | 0.52 | 0.85 | 0.43 |

So if the three lineages' own slopes differ by an SD of 1 pp per 100M or more, or their forks by 1.5 pp, the 90 %
interval covers the recipe's MEAN slope only about three times in four to nine in ten, and a class is wrong at
r = 0 in 7 to 12 % of reads a side instead of 1 to 3 %. **That is why every licensed sentence of §12 says "these
three lineages", as X74's said "these three lineages": the interval is about the files that were played.** The
size of either spread against Kakuna is not known; in-house, X73's forks of these parents spread with an SD of
1.54 pp in a paired lead.

**Read plainly, at L = 2 and the central case: the read resolves a dose rate of +2 pp per 100M (0.94–0.99) and
the bar's own +1.2 pp six to seven times in ten (0.58–0.70); it does not resolve +0.6. With no dose effect it
reads `DOSE-BELOW-BAR` five to seven times in ten, `DOSE-PAYS` or `DOSE-HURTS` 1 to 3 % of the time each, and
`DOSE-UNRESOLVED` the rest.** A chain that stops after one leg-round reads less (half-width 1.29, +2 pp seen
0.84 of the time); the banked nodes alone (L = 0) cannot decide anything short of +3 pp per 100M. The two-arm
contrasts are weak, as X72's `dose_U` was: `step400_U` and `lead400_U` have a half-width of ≈ 2.2 to 2.4 pp.
**A comparison that is NOT registered** (the log's part 6): half the deals (600 games a file a panel, 32,400
games) gives a half-width of 1.08 pp per 100M and sees +1.2 pp 0.51 of the time and +2 pp 0.95.

### 8.5 Price

| rate | provenance | 64,800 games |
|---|---|---|
| 144 games a lane-h | BOUNDARY-1's PREREG §12, the registered price | **450 lane-h** |
| ≈ 1,012 to 1,137 games an hour of wall on three lanes | the 11-16 read (33,600 games in 33.2 h) and BOUNDARY-1's candidate read (8,640 in 7.6 h) | **≈ 57–64 h of wall**: ≈ 38–43 h for the twelve banked files, which fit beside the two leg-rounds (≈ 63 h of card), and ≈ 19–21 h for the six slot files after the stop |

At most three units at once, each its own short-lane heavy-slot job under `mem_cap.sh` at nice 19 on the agent
cores (rule 5b). The orchestrator may hold the lane (`python -m main.reads hold`) for a read it ranks higher.
The L < 2 branch's price is §8.2's.

### 8.6 Limits of the read

1. **The trend pools the banked dose and X75's.** If 200M → 300M paid and X75's legs added nothing, the slope is
   still positive: at +1.2 / +2.4 / +4 pp over the banked 100M and nothing after, the trend reads `POSITIVE`
   0.19 / 0.66 / 0.98 of the time (the log's part 5). The late contrast is the one about X75's own legs, and with
   three files a side it cannot see less than about 2.5 pp; the licence asks only that it not point the wrong
   way (§8.3). So `DOSE-PAYS` says "dose on these lineages, from 200M to the read round's mark, raises the Kakuna
   rate"; it does not say the last 100M did.
2. **A straight line is the registered summary, not a claim about the shape.** The arm means are reported; a
   response that saturates reads as its average slope. The parents' 100M and 150M nodes would show more of the
   shape. **They are NOT added, by the orchestrator's ruling at registration: 21,600 more games would widen the
   scope and take ≈ 20 h of lanes for arms that decide nothing.**
3. **The three lineages are not independent across arms, and they may not share one slope.** A persistent
   lineage offset cancels in the trend while the rule's variance still holds it (the interval errs wide). A
   lineage-specific slope does not cancel and the rule does not model it: the interval then errs narrow (§8.4's
   second table). The registered sentence is about THESE three lineages.
4. **X75's dose coincides with a fork.** The files at 350M and 400M come from runs forked at 300M; whatever a
   fork does to a lineage (§2.2 found nothing in the record; the path is not testable) sits exactly on the dose
   X75 adds, and one fork a lineage cannot separate fork luck from dose. §8.4's second table prices a fork offset.
5. **Nodes and finals are mixed** (§8.1): under 0.2M steps of difference a file.
6. **The arms are not played at the same time.** The banked arms play while the card trains and the slot arms
   after it, under different loads on the box. Play at this pin is deterministic given a unit (X72's read
   reproduced the 11-18 counts exactly), and a game that hits the turn cap or times out is never an outcome; the
   record's turn-cap and timeout counts are REPORTED BY ARM with the hours each arm was played in, and an arm
   whose cap share differs from the others' by more than a factor of two is named beside the label. REPORTED
   only: it changes no class, label or licence.
7. **The team model's SDs are ASSUMED**, as in BOUNDARY-1, X72 and X74.
8. **`nom` is another lineage, pin and precision history** (forks of P\* at pin `9e97cad5`); it plays here at
   this read's pin, as it did in X72's and X74's reads. Its contrasts are reported.
9. One opponent, three panels, 216 teams, three lineages of one recipe.

## 9. REPORTED (decides nothing)

- **Three end crosses on the card**, X70's protocol at this pin (both sides greedy, batches of 500 pairs,
  schedule seed 0, `--oracle-reveal-mode off`, purpose `ab`, label `x75_b1_dose`), once each after the stop:
  the end files (each fork's last archived leg-end final) × the three archive parents' 300M finals, 9 cells ×
  4,000 pairs; the end files × the three `nom` files, 9 × 4,000; the parents' finals × `nom`, 9 × 4,000.
  ≈ 0.4 GPU-h each at X72's rate. X70's `rect_stat` interval, no class. **UNVERIFIED:** that the play tool at
  this pin loads the `nom` files for an in-house cross on the card (it loaded them for two Kakuna reads on the
  CPU); the driver's load step is the check, and a refusal drops the two `nom` crosses, nothing else.
- **Per lineage per leg:** entropy (the mean of the last 20 points of −`train/entropy_loss`), the learning
  rate's first value against the parent's last, its median and changes, `train/approx_kl`, `time/fps`, the file
  and step each restart loaded; `python -m main.dose`.
- **Every plateau check** of §5 with its pairs and LLR, and
  **Tier 2** (`python -m main.cycle_monitor tick`) if the orchestrator has it run: reported, it stops nothing
  (BOUNDARY-1's slot S9 item (a) is still open).
- **The arm means on U and by panel**, the end files' own rate on U against Kakuna, and limit 6's counts by arm.
- **A later final of a lineage above L** (§6.3): its plateau checks and the end cross, in-house only.
- **The transfer ratio**: the Kakuna trend over the in-house gain across the same dose (the first end cross). No
  interval, no class.

## 10. No probe

No exploitability probe is registered. X71's responder protocol is built for forks at pin `9e97cad5`; a
responder of a `15136b61` run is not built and not costed. A nomination of these files would need one (§12).

## 11. VOID guards, HOLDs

**VOID** (any one ⇒ that leg is VOID; X73 §9's list for an unchanged fork, with X75's names):

- not finished: rc 0, `Last step` ≥ the leg's target, `final_model.zip`, the newest checkpoint within 98,304
  steps of it;
- K9(b) not PASS over the fork run's OWN rows through the leg's step, by the X35 kit's reader
  (`main.x35.batch.k9b_read`, which cuts at the fork step: the judge X73's guards used on forks of these
  parents; `main.b1.look check-run` is not a fork's judge);
- the launcher log names another pin than `15136b61`, or `pin_history` holds more than one entry, or a torch
  other than `2.8.0+cu126`;
- the wrong parent or role: leg 1: the dry run's role line (`FORK of` the archive parent), the lineage record
  (the parent's run name, §2.1's sha256 and step) and `python -m main.sidecar_audit`; leg 2: a role other than
  `RESTART` of the fork run;
- **the wrong file at a child start, on either leg.** A child may load exactly: (a) at the leg's launch, the
  argv's `--model` (leg 1: the archive parent's final; leg 2: the fork run's own `final_model.zip`); (b) after
  the launcher's line `♻️  Restart interval (360.0m) elapsed — restarting at rollout boundary`, the run's own
  `final_model_interrupted.zip` (the launcher's next line is `✅ Restarting from final_model_interrupted.zip`:
  every Segment B leg shows the pair, `~/.claude/jobs/x35/segB/rb_b1c_s5101_to300M.launcher.log` lines 156–157);
  (c) after a crash restart, the file the run's `latest.txt` names. Any other file is VOID;
- the fork's last `matchup_history` entry carries a hash other than `fb823b7177` (the three parents' and X73's
  forks' one entry: the fork trains the parents' matchup, the pool against itself);
- leg 1: the pool-seed record is not schema 2 with 20 snapshots seeded from the archive parent at the parent's
  step and none dropped, or `tb/INHERITED_FROM.json` does not name that parent and step;
- the lever's record: §4.3's table row missing after any start; `ent_coef` other than 0.0125 in `metadata.json`
  or its `cli_args`; a `magnet_kl_coef` above 0 or a magnet sidecar; `--seed` other than the parent's;
  `python -m main.dose` reading other than 10 epochs and an effective batch of 65,536;
- anything written under `models/rb_b1c_*`: each parent's run-dir final re-hashed after every leg (G2's hash).

**A VOID is a HOLD.** The read round counts only marks all three lineages reached with valid legs. A re-run of a
VOID leg (leg 1: the dead fork dir moved aside, the same seed and name; leg 2: from the fork's `L350` archive
copy) is a dated amendment; the chain does not do it by itself.

**Also a HOLD, never resolved by the chain:** a launch failure or a card fault (§7); disk short of G4 (§13); a
lineage stopped before finishing leg 1 (§6.1); a `MISSING_NODE` at or above 60M; a tick that fails; a status that is none of §6.1's; a refusal by any tool's own
record guard. **Not a HOLD, a registered STOP of one lineage:** a canary FATAL or a startup gate's refusal
(`PRECISION-STOP`, §7). **A PAGE that keeps training:** throughput below 1,000 steps/s in a leg's first hour
(Segment B's legs averaged ≈ 1,300 to 1,370 over a whole leg).

## 12. What each outcome licenses, and who decides

The verdict line carries each lineage's arm label and stop mark, L, the Kakuna label with `trend_L<L>` in pp per
100M and its interval, the late contrast with the continuation licence, and the lead contrasts with their
classes.

| Kakuna label | licenses | does not license |
|---|---|---|
| **`DOSE-PAYS`** | the sentence "on these three from-scratch lineages, dose from 200M to <the mark> raises the Kakuna win rate on U, by <trend> pp per 100M and its interval". **With `CONTINUATION-MAY-BE-REGISTERED`** (§8.3: the late contrast not `NEGATIVE` and its point estimate above +0.005 pp): on Kakuna grounds, REGISTERING a further continuation of the lineages whose arm label is `NOT-PLATEAUED-AT-BOUND`. When the read round's lead contrast is also `POSITIVE`: REGISTERING a nomination read of the end files (with a probe) | a continuation when the late contrast is `NEGATIVE` or its point estimate is not above +0.005 pp ("the banked dose paid; X75's own legs are not shown to"); a nomination or any change by itself; "X75's own legs paid"; any sentence about the recipe, another lineage or the swap |
| **`DOSE-BELOW-BAR`** | "on these three lineages, dose from 200M to <the mark> buys less than +1.2 pp per 100M against Kakuna on U". **The dose line CLOSES on Kakuna grounds**: no further leg of these lineages is registered for strength against Kakuna. The files are reported as stronger in-house and not shown stronger outside, which is a finding for goal 3 beside X74's | "dose does nothing"; closing the from-scratch lineages as parents for a lever's replication |
| **`DOSE-UNRESOLVED`** | "not shown, and a rate of +1.2 pp per 100M is not excluded, at this read's reach (§8.4)". A further continuation is registered only together with a sharper Kakuna meter (more marks, or more deals a mark) | "dose helps"; "dose does not help" |
| **`DOSE-HURTS`** | "on these three lineages, more dose LOWERS the Kakuna win rate on U while the in-house checks read `GAIN`". The dose line closes; the in-house plateau check is shown not to track Kakuna on this line, with its own ledger entry | reading it back onto BOUNDARY-1's `candidate_U` |
| the read is the rule's own `INCONCLUSIVE` | no label; nothing is licensed and nothing closes; replaying units is a dated amendment written before any win field is read | any sentence about dose |

The arm labels license, by themselves: a lineage at `TIER1-PLATEAU` ⇒ the first Tier-1 plateau candidate of this
line exists, and registering work that needs one (Tier 2 on it; a lever's replication on a from-scratch
plateau) is open; `NOT-PLATEAUED-AT-BOUND` ⇒ the in-house climb has not ended at 400M, and a further continuation
needs a new registration AND, on Kakuna grounds, the licence above; `PRECISION-STOP` ⇒ the bf16 trunk stopped
representing that lineage within the gates' bars, a finding for its own entry, and its precision becomes a
question for a registration of its own.

**Adoption is not this registration's to grant.** A named baseline changes only by `python -m main.baselines set`
on the orchestrator's proposal and **the owner's decision**. No X75 outcome moves a recipe, a baseline, a default
or X72's nomination.

## 13. Disk

**The box had 65.02 GiB free at this registration's dry run** (2026-12-07 ≈ 22:30 PST: after the owner's thinning
of the same evening, and with this registration's 2.4 GiB of archive parents already on it). X74's read still has
≈ 3 GiB to write, so ≈ 62 GiB is the figure the arithmetic starts from.

- **The launcher's guard:** 15.68 GiB free REQUIRED for a fork leg and 15.64 GiB for a restart leg (the dry runs
  of §4.2; each includes 4 GiB left free and 2.3 GiB of headroom for the shared compile cache). A floor on FREE
  disk; the launcher refuses below it.
- **What a leg leaves behind:** ≈ 3.5 GiB for a fork leg and ≈ 2.8 GiB for a restart leg, ≈ 19 GiB for the six.
  Scaled from MEASURED run dirs: X73's unchanged fork of the same parent holds 1.8 GiB after 20M (0.57 of it the
  seeded pool, 0.68 its 20 checkpoints, 0.23 eval traces); a parent's dir holds 15 GiB after 300M with no
  thinning. Archive and slot copies ≈ 0.5 GiB.
- **The Kakuna state (MEASURED rate):** X74's state holds 19 GiB at ≈ 55,000 counted games, so ≈ 22 GiB for the
  L2 state's 64,800: ≈ 15 GiB for the twelve banked files and ≈ 3.7 GiB for each mark's three.

| G4, before | REQUIRED | + the round's other two legs | + the lanes during the round | needed free | free then (from ≈ 62, the lanes playing throughout) | spare |
|---|---|---|---|---|---|---|
| leg-round 1 | 15.68 | 7.0 | 11.0 (≈ 32 h at ≈ 1,012 games an hour) | **≈ 33.7 GiB** | ≈ 62 | ≈ 28 |
| leg-round 2 | 15.64 | 5.6 | 3.8 (the rest of the banked cells) | **≈ 25.0 GiB** | ≈ 40.5 | ≈ 15 |
| after the last leg | — | — | the six slot files, ≈ 7.3 | 7.3 | ≈ 28 | ≈ 21 |

**So the whole plan fits, with ≈ 15 GiB to spare at its tightest point.** By its end it has consumed ≈ 41 GiB
(19 of runs, 22 of Kakuna state, 0.5 of copies). **The worst L < 2 branch fits too:** with every leg trained, an
abandoned L2 state holding the banked cells (≈ 15 GiB) and a fresh L1 state (≈ 18 GiB), ≈ 50 to 53 GiB of the
≈ 62.

**G4's constants always apply** (§4.4; there is no variant for held lanes). **The chain HOLDs when G4 is short:
freeing disk is a deletion, a deletion of run data is the owner's act, and the chain never thins, moves or
deletes anything to pass the guard.**

## 14. Cost

| item | GPU-h | provenance |
|---|---|---|
| training, a restart leg (+50M) | ≈ 10.4 | MEASURED: Segment B's twelve legs took 124.64 GPU-h, 10.12 to 10.69 each |
| training, a fork leg (+50M) | ≈ 10.6 | the same, plus a new run dir's cold start: X72's fork round took 0.24 h a launch more than its restart rounds (13.79 against 13.08 h for three) |
| training, leg-round 1 / both | ≈ 31.9 / ≈ 63.1 | the rows above; the hours stop is at 280,435 s (77.9 GPU-h) |
| the three reported end crosses | ≈ 1.2 | X72's rate (≈ 0.40 GPU-h for 72,000 games); UNVERIFIED at this pin for these files |
| **total at the bound** | **≈ 64** | the rows above |

| item | CPU | provenance |
|---|---|---|
| the Kakuna read, 64,800 games | 450 lane-h at 144 a lane-h; ≈ 57–64 h of wall on three lanes | §8.5; the L < 2 branch replays 43,200 to 54,000 (§8.2) |
| the plateau ticks: 30 new checks | **UNVERIFIED** lane-h: Segment B's 75 checks played 26,200 pairs in all, ≈ 350 a check; its lane time was not recorded | §5 |

Wall: a leg-round is ≈ 1.3 days of card; both, with the end crosses, ≈ 2.7 days; the verdict ≈ 1 day after the
stop if the banked cells played beside the legs.

## 15. Tool paths: what exists, what is NOT built (each an UNVERIFIED path until built and checked)

| piece | state |
|---|---|
| the launch commands, the pin, the inherited recipe | dry-run and checkargs recorded (§4.2); the fork form ran three times in X73, the restart form twelve times in Segment B |
| the archive parents | made and verified (§2.1) |
| the stop rule's meter | `python -m main.plateau tick` / `status <parent> --lineage-run <fork> --json`: built; executed on the parents through 300M and, as a status and a dry run, with a banked fork as the lineage run (§5) |
| the stop rule's action, the hours stop, G4, the read round, the Kakuna label and licence | `x75_rule.py`, self-check OK; it reads no game and no run |
| the Kakuna specs and rule | the three specs validate at main's HEAD; `b1_kakuna` is the banked rule; the twelve pinned files hash to the specs |
| the power | `kakuna_power.log`: executed |
| the grooming hold on the forks | BUILT with this registration: `rb_x75_b1c_` in `tiers.OPEN_FRESH_CELLS`, tests in `src/main/ops/archive_grooming/fresh_cell_hold_test.py` that fail when the entry is removed |
| **the window chain** | **NOT built. §16 is its build spec.** `~/gen3ai_archive/segb_window_chain.sh` with `segb_window_helper.py` and `segb_window_fixtures.py` is Segment B's chain for this loop, and `x73_window_chain.sh` with its resumes is the one that launched forks of these parents; it must carry the resume fixes of X73's and X74's chains (ledger 2026-12-03, INCIDENT) |
| **the guard reader, `python -m main.x75.guards`** | **NOT built; the Training session builds it from §16.11.** `python -m main.x73.guards fork` reads the same list on a fork of these parents and holds X73's seeds, names and pair targets as constants. Segment B's reader, `main.b1.look check-run` from the kit checkout `/home/goodlad/dev/gen3ai-worktrees/b1_kit_1d592e6c` at `1d592e6cd5ff2b6b9f634e67573a98e3cdaede44`, is NOT usable: it answers `ok: false` on any fork |
| **the archive step** | **NOT built** as a tool; §16.12 is its spec. `main.x72.finals` holds X72's lineages as constants and is under the code freeze; the chain's helper may do it with `sha256sum` as Segment B's did |
| **the slots step** (§8.2: copy, hash, `slots_L<L>.json`, the marker lines) | **NOT built** as a tool; X72's and X74's were done under their amendments |
| **the three end crosses** | **NOT built.** Spec: X70's `cross/plan_cross.py` / `drive_cross.sh` / `read_cross.py` shape (`main.h2h play-many --cells`, one venue a cross, `rect_stat`) for three 3 × 3 matrices at pin `15136b61`, families `x75_end_vs_l300_h2h`, `x75_end_vs_nom_h2h`, `x75_l300_vs_nom_h2h`, with a load step before any game. `main.x73.cross` is the nearest built code at this pin; it holds X73's files as constants |
| an import path in `b1_kakuna` for same-pin banked cells | NOT built, NOT registered, not needed (every cell here is new) |

Each is a build unit with its own review; none may change a number, a class or a rule of this file, and none
touches `src/main/x72` or `src/main/x74` while their freeze holds. **Until the chain, the guard reader and the
archive step exist and are checked (G6), no launch.** The slots step and the end crosses are needed only after
the stop.

## 16. The window chain: its BUILD SPEC (for the Training session)

Everything the chain decides is a string, a number or a command's exit code named here; where this section and
another disagree, this section is the one the chain is built from and the disagreement is a HOLD for the
orchestrator. `<i>` is 5101, 5102 or 5110; "the fork run" is `rb_x75_b1c_s<i>`; "the parent" is `rb_b1c_s<i>`.

### 16.1 Files

| what | path |
|---|---|
| the main checkout, the interpreter | `/home/goodlad/dev/gen3ai`; `/home/goodlad/miniconda3/envs/gen3ai_torch28/bin/python3` |
| the registration, the rule | `designs/research_state/measurements/x75_b1_dose_2026-12-07/` in the main checkout; `python <that dir>/x75_rule.py` |
| the job dir | `~/.claude/jobs/x35/x75/` |
| the status file (one line an event, prefix `X75W: `) | `~/.claude/jobs/x35/status.txt` |
| the markers (the orchestrator's; the chain writes neither) | GO: `~/.claude/jobs/x35/x75/GO_X75`; pause and veto: `~/.claude/jobs/x35/x75/NO_GO` (it wins over a GO) |
| the leg table | `~/.claude/jobs/x35/x75/legs.tsv` |
| a leg's records, `<leg>` = `<fork run>_to<350M or 400M>` | in the job dir: `<leg>.dryrun.txt`, `<leg>.launch.txt` (the command), `<leg>.launcher.log`, `<leg>.starts.tsv` (one row a child start), `<leg>.guards.json`, `<leg>.dose.txt`, `<leg>.tick.log`, `<leg>.status.json` |
| a lineage's stop marker | `~/.claude/jobs/x35/x75/<fork run>.stopped` |
| the archive parents | `/home/goodlad/gen3ai_archive/x75_b1_dose/parents/<parent>/` (read-only; `SHA256SUMS` inside) |
| the archived leg-end finals | `/home/goodlad/gen3ai_archive/x75_b1_dose/finals/L<350 or 400>/<fork run>/` |
| the chain, its helper, its fixtures | `~/gen3ai_archive/x75_window_chain.sh`, `x75_window_helper.py`, `x75_window_fixtures.py` |

### 16.2 Constants

| name | value |
|---|---|
| the pin | `15136b61634b667bb9da5ccc6647ff9265238829` |
| the parents' final steps and sha256 | §2.1's table |
| the order | 5101, 5102, 5110; leg 1 of all three, then leg 2 of those still continuing |
| the targets | leg 1: 350000000; leg 2: 400000000 (`x75_rule.py next` prints `next_target`) |
| the launch commands | §4.1's two, token for token; the trainer argv of leg 1 is the registration's `argv_x75_leg1_s<i>.txt` |
| the banner window | 1,800 s after a child start |
| the lease | at least 46,800 s left before each leg (`ends=never` passes) |
| the newest-checkpoint and archive tolerance | 98,304 steps |
| the PAGE bar | 1,000 steps/s over a leg's first hour |
| G4's extras | 18.0 GiB before leg-round 1, 9.4 GiB before leg-round 2 (`x75_rule.py g4`) |
| the hours stop | 280,435 s (`x75_rule.py hours-stop`) |

### 16.3 The ARM checks (once, before anything; a failure writes ONE `X75W: HOLD: <why>` line and exits 3)

1. The status file holds a line containing `X74 POST-STOP COMPLETE`.
2. `GO_X75` exists and names a commit; the main checkout's HEAD is that commit or a descendant of it; `git diff
   --quiet <that commit> HEAD -- <the registration dir>` exits 0 or the differing commit is a dated amendment the
   GO names. `NO_GO` does not exist.
3. `python x75_rule.py selfcheck` exits 0.
4. For each parent: `sha256sum -c SHA256SUMS` passes in its archive dir; the archive `final_model.zip` hashes to
   §2.1's sha256; the RUN-DIR `models/<parent>/final_model.zip` hashes to the same.
5. Every `pinned` file of `read_spec_kakuna_L2.json` hashes to the spec (twelve files).
6. No `models/rb_x75_b1c_s*` directory exists (on the first arm; a resume instead adopts the leg table and the
   stop markers it finds, and re-checks every completed leg's archive copy).
7. For each parent, `python -m main.plateau status models/<parent> --json` (no lineage run yet): exactly 25 checks
   `GAIN` (60M to 300M), the 50M check `MISSING_NODE`, `tier1.status` `CLIMBING`, `as_of_check` 300000000.
8. The launching session holds the GPU lease with at least 46,800 s left, and no trainer is on the card.

### 16.4 G4 (disk)

Before the FIRST leg of a leg-round: `python x75_rule.py g4 <1 or 2> <the dry run's REQUIRED GiB> <its free GiB>`
must print `"ok": true`. Before each later leg of the round: the dry run's own disk line must pass. Otherwise
HOLD. Both figures are read from the dry run's line `disk space  : ✓ <free> GiB free on … vs <REQUIRED> GiB
REQUIRED`.

### 16.5 Before EACH leg, in this order (any miss is a HOLD; nothing is launched)

1. `NO_GO` does not exist (read only here, between legs: a pause, §3).
2. Leg 2 only: the lineage's status file of its leg 1 exists (§16.9 step 6).
3. `python x75_rule.py next <tier1.status> <the lineage's completed legs>` prints `"action": "CONTINUE"`. (`STOP`
   ⇒ §16.9 step 7; `HOLD` ⇒ HOLD.) Before leg 1 the status is §16.3 item 7's.
4. `python x75_rule.py hours-stop legs.tsv` prints `"no_further_leg": false` (true ⇒ write the end line of
   §16.10 with the reason `hours stop` and stop).
5. The dry run (the leg's command with `--dry-run` after `main.launcher`), from a shell at nice ≤ 10 with the card
   visible, exits 0 and its transcript holds, as regular expressions on single lines:
   - leg 1: `role\s+: FORK of /home/goodlad/gen3ai_archive/x75_b1_dose/parents/rb_b1c_s<i>$`; leg 2:
     `role\s+: RESTART of /home/goodlad/dev/gen3ai/models/rb_x75_b1c_s<i>$`;
   - `pin\s+: 15136b61634b667bb9da5ccc6647ff9265238829\s+\(source: pin_commit\)`;
   - `ent_coef=0\.0125` on the `recipe` line;
   - `run torch\s+: 2\.8\.0\+cu126` and an `interpreter` line holding `torch 2.8.0+cu126`;
   - leg 1: `--seed\s+<i>\s+\(TYPED - from the argv\)`; leg 2: `--seed\s+<i>\s+\(RESTORED from metadata\.json:cli_args`;
   - `--fork-lr\s+None`;
   - `--steps <target with commas> vs checkpoint at <step with commas>`, the step being the parent's (leg 1, §2.1)
     or the `step` of the lineage's `L350` `finals.json` (leg 2).
6. G4 (§16.4).
7. The lease has at least 46,800 s left.

### 16.6 After EVERY start of the child (the launch, each interval restart, each crash restart)

A child start is the launcher-log line `✅ Child PID <n> started`. At that line the chain records, in
`<leg>.starts.tsv`: the time, the PID, the kind of start, the file loaded, and the byte size of
`models/<fork run>/launcher_child.full.log` at that moment (0 if it does not exist yet): the OFFSET.

1. **The kind of start and the file it may load (§11).** The launch: the argv's `--model`. A start whose
   preceding launcher lines include `♻️  Restart interval (360.0m) elapsed — restarting at rollout boundary`: an
   interval restart, and the line `✅ Restarting from final_model_interrupted.zip` must precede the child start.
   Any other restart is a crash restart: the launcher's `Restarting from <file>` line must name the file
   `models/<fork run>/latest.txt` held when it was written. A line the chain cannot classify is a HOLD.
2. **Within 1,800 s, in the bytes of `launcher_child.full.log` after the OFFSET:** the line
   `|    ent_coef   | 0.0125   |` is present; the string `[MAGNET] --magnet-kl-coef` is absent; the string
   `[ModelVersion] FATAL` is absent. A miss at 1,800 s, or either forbidden string at any time, is a HOLD.
3. **Leg 1's FIRST start only**, within the same 1,800 s:
   - `models/<fork run>/snapshots/pool_seed.json`: `schema` 2, `n_snapshots` 20, `dropped_steps` empty,
     `fork_step` the parent's step, `parent_run_dir` the archive parent's directory;
   - `models/<fork run>/tb/INHERITED_FROM.json`: `parent_run_dir` the archive parent's directory, `fork_step`
     the parent's step;
   - a line `[LearnerSeed] --seed <i>:` in the child log that holds `for the segment at step <the parent's step
     with commas>`.

The chain signals nothing on a miss: it writes the HOLD line, keeps waiting on the launcher's PID, and reports.

### 16.7 During a leg

A plain wait on the launcher's own PID (`[ -d /proc/<PID> ]`). `time/fps` below 1,000 over the first hour ⇒ one
`X75W: PAGE:` line, keep training. No floor, no early check, no signalled stop, no read of `NO_GO`.

### 16.8 The leg's end, by the launcher's exit code

| launcher rc | and | the chain |
|---|---|---|
| 0 | — | §16.9 |
| 3 | the launcher log holds `[CompileCanary] FATAL after update` or `[CompileSentinel] FATAL: --compile-trainer region` | **`PRECISION-STOP`** (§7): `python x75_rule.py precision-stop <the lineage's completed legs>`; write the lineage's stop marker; NO `legs.tsv` row; nothing is retried or moved. If the output's `chain` is `HOLD-AFTER-THE-LEG-IN-FLIGHT` (the lineage had not finished leg 1): HOLD. Otherwise go on with the next leg in order |
| any other, or rc 3 without either string | — | HOLD (a launch failure or a fault, §7); NO `legs.tsv` row |

### 16.9 After a leg that ended with rc 0, in this order

1. Append the row `<fork run>\t<target>\t<start epoch>\t<end epoch>\t<wall s>\t0` to `legs.tsv` (tabs; the
   epochs are the launcher's start and exit, the wall their difference in whole seconds).
2. `python -m main.x75.guards leg --run <fork run> --leg <1 or 2> --launcher-log <leg>.launcher.log --rc 0
   --dry-run <leg>.dryrun.txt --starts <leg>.starts.tsv --out <leg>.guards.json` exits 0 (§16.11). Exit 3 is a
   VOID: HOLD.
3. `python -m main.dose models/<fork run>` to `<leg>.dose.txt`.
4. The archive step (§16.12) for this leg's final. A refusal is a HOLD.
5. `sha256sum models/<parent>/final_model.zip` equals §2.1's (the parent was not written). A mismatch is a HOLD
   and a FINDING.
6. The tick, on the agent cores in rule 5b's shape (inside one `scripts/ops/mem_cap.sh` slot, `nice -n 19`,
   `taskset` on `python -m utils.core_split agent-cpus`), beside the next leg:
   `python -m main.plateau tick models/<parent> --lineage-run models/<fork run>` to `<leg>.tick.log`, then
   `python -m main.plateau status models/<parent> --lineage-run models/<fork run> --json` to `<leg>.status.json`.
   Before the lineage's first tick the same status command must show §16.3 item 7's picture plus the new checks
   `NOT_STARTED`. The status counts only when `tier1.pending_after` holds no step at or below the leg's target;
   a check `MISSING_NODE` at 60M or above, or a tick that exits non-zero, is a HOLD.
7. `python x75_rule.py next <tier1.status> <completed legs>`: `CONTINUE` ⇒ the lineage takes its next leg in
   its turn; `STOP` ⇒ write the lineage's stop marker (the fork run, the arm label, `stop_mark`, each archived
   final's path, step and sha256, the status line), and if `chain` is `HOLD-AFTER-THE-LEG-IN-FLIGHT`, HOLD after
   the leg in flight; `HOLD` ⇒ HOLD. A lineage is never launched on its next leg before this step has run for
   it; if no lineage is ready, the chain waits for a tick.

### 16.10 The lines and the end

- After leg 1 of `rb_x75_b1c_s5101` has passed §16.6 (its first start): the status-file line
  **`X75W: BANKED KAKUNA CELLS MAY START (leg 1 of rb_x75_b1c_s5101 started <time> and passed its start check)`**.
  The chain starts no read.
- Every HOLD: one line `X75W: HOLD: <why>`; the chain launches nothing further, finishes waiting on a leg in
  flight (recording its end by §16.8 and §16.9 steps 1 to 5), and exits 3.
- When every lineage has a stop marker, or at the hours stop: `python x75_rule.py read-round <l1> <l2> <l3>`
  (each lineage's completed, valid legs) and the status-file line
  **`X75W: X75 WINDOW COMPLETE: read round L=<L>; <fork run> <arm label> at <stop mark>; …; legs <n>, <s> s`**.
  The chain ends here; the end crosses (§9) are their own driver's.

### 16.11 The guard reader, `python -m main.x75.guards leg` (NOT BUILT; a spec)

`main.x73.guards fork`'s shape and exit codes (0 no guard VOID · 3 a VOID · 2 usage), read-only on the run dir
and the job dir, one record a leg at `<leg>.guards.json` with every guard `PASS` or `VOID`, what was read, and
the sha256 of the `final_model.zip` judged. A guard that cannot be read is VOID. The guards are §11's:

1. `finished`: rc 0; the launcher's `Last step` at or past the leg's target; `final_model.zip`; the newest
   checkpoint within 98,304 steps of the last step and not past it.
2. `k9b`: K9(b) PASS over the fork run's OWN rows through the leg's step, by `main.x35.batch.k9b_read`.
3. `pin`: the launcher log names the pin and no other; `pin_history` is ONE entry at it, torch `2.8.0+cu126`.
4. `parent`: leg 1: the dry run's role line, the lineage record (`fork_parent.run_name` the parent,
   `fork_parent.sha256` and `num_timesteps` §2.1's, `fork_step` the parent's step) and `python -m
   main.sidecar_audit`; leg 2: the dry run's `RESTART of` line.
5. `starts`: every row of `<leg>.starts.tsv` loaded a file §11 allows for its kind of start, and passed §16.6
   item 2.
6. `pool_seed` and `inherit` (leg 1): §16.6 item 3's two records, re-read.
7. `matchup`: the last entry of `metadata.json`'s `matchup_history` has hash `fb823b7177`.
8. `lever`: `ent_coef` 0.0125 in `metadata.json` and in its `cli_args`; `magnet_kl_coef` 0.0 or absent and no
   `final_model.magnet.pt`; `cli_args.seed` = `<i>`; `fork_lr` None and `lr_frozen` false in the `dose` block.
9. `dose`: `main.dose` reads 10 epochs and an effective batch of 65,536.

REPORTED beside them, never a guard: the leg's first learning rate against the parent's (or leg 1's) last,
`lr_median`, `lr_last`, the entropy's last-20 mean, `time/fps`.

### 16.12 The archive step

Destination `/home/goodlad/gen3ai_archive/x75_b1_dose/finals/L<350 or 400>/rb_x75_b1c_s<i>/`. Copy the fork
run's `final_model.zip`, `model_config.json` and `metadata.json`; write `finals.json` in X72's shape
(`x72_finals_v1`: `schema`, `seed`, `run`, `step`, `source_dir`, `archived_at`, and `files` mapping each name to
its `sha256` and `bytes`) with **`mark`** (350000000 or 400000000) in place of `round`; re-hash the copies
against it. **Refuse** (exit non-zero, nothing left half-written) when the destination already exists, when the
final's step is below the mark or more than 98,304 steps past it, or when a copy's hash differs.

### 16.13 The fixtures

The chain's `--check` mode runs its fixtures on the CPU and writes only to scratch. They replay the REAL
interleaved order of status lines and launcher lines (a tick finishing while the next leg trains; an interval
restart's two lines; X73's and X74's held-chain resumes), and hold at least: each arm check of §16.3 failing
alone; `NO_GO` between legs and its removal; G4 short before each round; the hours stop at 280,434 and 280,435
s; a banner miss at 1,800 s and a forbidden string; each allowed and each forbidden file at a launch, an interval
restart and a crash restart; leg 1's three records each wrong in one field; rc 3 with each canary string at leg
1 (the chain HOLDs) and at leg 2 (it goes on); rc 3 with neither; rc 1; a VOID from the guard reader; the
archive step's three refusals; `TIER1_PLATEAU` at 350M; a check still pending at a leg's end; the end line at
L = 2, 1 and 0; a resume after each kind of HOLD that adopts the held chain's last line.

### 16.14 After the chain's end, off the card

The amendment of §8.2 with `slots_L<L>.json` and the slots (and, when L < 2, the fresh L state); the remaining
Kakuna cells; `record`; `python x75_rule.py verdict <record.json> slots_L<L>.json`. The verdict is written by the
read, not by the chain.

### 16.15 Never

A write, a thinning, a move or a deletion under `models/rb_b1c_*` or the archive parents; a typed recipe flag,
`--fork-lr`, a canary shift or a precision flag; a thinning, deletion or move of anything to pass the disk
guard; a signal to a training run; a re-run of a VOID, faulted or precision-stopped leg; a second look at a
decided plateau check; a launch on a `HOLD`. A HOLD in this chain stops every chain behind it. The registration
dir is frozen while the chain is live: a record lands under it only after the chain's end line, or the GO is
re-issued for the new commit.

## 17. What this file does NOT do

It authorises no launch. It writes nothing under a BOUNDARY-1 run dir and asks for no release of the retention
rule. It trains no control and registers no recipe claim, no lineage-versus-lineage claim, no third leg, no
second fork a parent, no swap or other lever on these lineages, no precision switch, no probe, no class on any
lead or step contrast beyond the licence's guard, on any end cross or on goal (b)'s level, and no Tier 2
requirement. It moves no recipe, baseline, default or nomination. It builds no driver, chain or reader (§15). It
does not thin, delete or move run data, and it does not register the half-deals design (§8.4) or the parents' 100M
and 150M nodes as arms (§8.6: not added, by ruling).

## 18. The registration's record, and amendments

**The registering commit carries, beside this folder:** the ledger's `REGISTRATION` entry of 2026-12-07 and the
regenerated ledger index; `designs/STATUS.md` (§2 "Running now", §3's card and its "Licensed or open" list, with
the matched-realised-entropy arm re-worded to its draft's `X70-IS-MATCHED` exit and BOUNDARY-1's row pointed
here); `UNDERSTANDING.md` §4.16 and §6 (the same two rows); `EXPERIMENT_BACKLOG.md` §2.0's card order;
BOUNDARY-1's Amendment 10; and the grooming hold on `rb_x75_b1c_` with its tests and its line in
`models_retention_policy.md`.

**How the text got here (all on 2026-12-07, before registration; no amendment).** The first draft
continued the parents in place and read one spec. An independent review and the
orchestrator's rulings changed it twice. Round 1: the legs became FORKS into new run dirs from verified archive
parents (the retention rule); three specs, one a read round, with the L < 2 branch replayed in a fresh state; the
read round taken from the record's spec; the continuation licence tied to the late contrast; `PRECISION-STOP`;
one hours-stop number with its command; G4 per leg-round; the two non-cancelling spreads simulated. Round 2: the
file a child may load at each kind of start (§11); the plateau tool asked about the parent with the fork as its
lineage run, so nothing is replayed (§5); a HOLD when the read round can no longer exceed 0; `allow_partial_at_stop`
false; a missing file a clean refusal; the matchup guard; the grooming hold; the disk table at 65 GiB; §16 as the
chain's build spec. The orchestrator's rulings that stand: the parent's seed on each fork; the 6-hour interval;
the turn-cap flag REPORTED only; the 100M and 150M nodes not added.

### Amendment 1 (2026-12-12): the read round is L = 1; the three `d350` slots hold the 350M archive copies; the L2 state is abandoned unread

§8.2's planned amendment, written after X75's chain ended (2026-12-12 21:03:33 PST: `X75W: X75 WINDOW COMPLETE:
read round L=1; rb_x75_b1c_s5101 NOT-PLATEAUED-AT-BOUND at 400000000; rb_x75_b1c_s5102 PRECISION-STOP at
350000000; rb_x75_b1c_s5110 NOT-PLATEAUED-AT-BOUND at 400000000; legs 5, 174484 s`) and before any slot game.
**Written knowing the in-house plateau checks** (the markers `~/.claude/jobs/x35/x75/<fork run>.stopped`: lineages
5101 and 5110 `CLIMBING` at 400M, every 10M tick from 310M to 400M a `GAIN`) **and blind to every Kakuna game of
this read**: only `python -m main.reads status` was run on the L2 state; no win field, unit result, `assemble`,
`record` or `decide` of it was read or run, and no slot game exists. **It changes nothing else**: no arm, panel,
unit seed, count, contrast, level, class, bar, spec or pin, and not the frozen `x75_rule.py`, the three read specs
or `selfcheck.log`.

1. **The lineages' stops** (the chain's markers and `legs.tsv`, five rows):

   | lineage (fork run) | label | stop mark | completed legs |
   |---|---|---|---|
   | `rb_x75_b1c_s5101` | `NOT-PLATEAUED-AT-BOUND` | 400M | 2 |
   | `rb_x75_b1c_s5102` | `PRECISION-STOP` | 350M | 1 |
   | `rb_x75_b1c_s5110` | `NOT-PLATEAUED-AT-BOUND` | 400M | 2 |

   Lineage 5102's leg 2 ended at its 6-hour interval restart (2026-12-12 10:27:49 PST, near 379M): the startup
   compile gate refused (`[CompileSentinel] FATAL: --compile-trainer region R1 (bf16 rule)`, on
   `features_extractor.edge_bias.t_map`), launcher exit 3. §7 and §16.15: the leg is not re-run and has no
   `legs.tsv` row.

2. **L = 1.** `python x75_rule.py read-round 2 1 2` prints `1` (§6.3: the least of the three lineages' completed
   legs). The read is the **L1 spec**, [`read_spec_kakuna_L1.json`](read_spec_kakuna_L1.json) (sha256
   `e26d25fdb633f00a98284af5e3bf21c415da168d6f1186f64def29dc6cdf846d`, read `x75_kakuna_L1_2026-12-07`: `d200` to
   `d350` and `nom`, 15 files, 54,000 games, unit seeds 120–179, pin `15136b61`). The label and the licence come
   from `trend_L1` and its late and lead contrasts, as registered (§8.3).

3. **Mark 350: the three `finals.json`** (under `/home/goodlad/gen3ai_archive/x75_b1_dose/finals/L350/<fork run>/`),
   each file's sha256 and the `final_model.zip` sha256 it records. The last column is committed as
   [`slots_L1.json`](slots_L1.json):

   | slot label | `finals.json` of | `finals.json` sha256 | recorded step | `final_model.zip` sha256 |
   |---|---|---|---|---|
   | `d350_s5101` | `rb_x75_b1c_s5101` | `6e2c5d64d7e9a06eb3e827a9795644f4f6c03b45c3f26b0ff773555cfefdae4a` | 350,084,527 | `d16f482396ec7638dd052cdad5ed2a79f6240ce000c8c0dc8c270b0ab79178ec` |
   | `d350_s5102` | `rb_x75_b1c_s5102` | `374f6e91a3416e9c4886011127c4e232ccef702e54f78bd892959eb4b4b7fb54` | 350,082,194 | `31122e266e80baec96c13e9d1ff8e4f23f75f11f0bbdcc07f2aa708bd686706b` |
   | `d350_s5110` | `rb_x75_b1c_s5110` | `f9e9b8ffc0ae75e24dd88dd217120e36c61ef5317504e6023825b953a44f93d0` | 350,087,262 | `f9db2de04f0b468c7458fc4328951aee3673f2d8fd9e9d52f51baac13ede5f29` |

4. **The slots.** Each `/home/goodlad/gen3ai_archive/x75_b1_dose/kakuna_slots/d350_s51NN/` received
   `final_model.zip`, `model_config.json` and `metadata.json` from `finals/L350/rb_x75_b1c_s51NN/` (2026-12-12
   21:09 PST, after the L2 state's supervisor had stopped); every one of the nine files hashes equal to its entry
   in that final's `finals.json`, and to the chain's own archive lines. The marker line `X75 KAKUNA SLOTS VERIFIED
   d350 amendment=<this commit>` is written to `…/kakuna_slots/SLOTS_VERIFIED_d350` only after this commit is on
   main. **No `d400` slot is filled and no `SLOTS_VERIFIED_d400` is written, ever** (§8.2): the two 400M finals
   (5101 step 400,043,737, 5110 step 400,043,688, under `finals/L400/`) are played in no Kakuna read under this
   registration and are reported in-house only (§9). `x75_rule.py verdict <record.json> slots_L1.json` refuses a
   record whose slot files are off this table.

5. **The L2 state is ABANDONED UNREAD** (§8.2, L < 2): `/home/goodlad/gen3ai_archive/x75_kakuna_L2_2026-12-07/`.
   At its abandonment `status` showed the twelve banked files' 2,160 units counted (43,200 games), none exhausted,
   and the six slot files waiting and never planned. Its supervisor was stopped on 2026-12-12 at 21:08:09 PST,
   before any slot file or marker existed. No win field of it was read and no `record` was run on it, and none
   can be now: at 21:10 PST the orchestrator, on the owner's instruction to free disk, deleted its per-game results
   (`state/anchor`, `state/ckpts`, ≈ 14 GiB) unread; the state's spec, model list, locks and logs remain. That
   deletion is the owner's act, not this registration's. **The L1 spec is played whole in a FRESH state**,
   `/home/goodlad/gen3ai_archive/x75_kakuna_L1_2026-12-07/state`, on the same unit seeds, from the clean checkout
   at the pin; the seeds stay unseen because the abandoned state was never read. One look, as registered (§8.1):
   only `status` is read until every planned unit of the L1 state is counted, or exhausted after a resume.

6. **Disclosed with the read.** The three 350M finals come from leg 1, each one launch with its guards reader at
   exit 0. The power loss of 2026-12-09 and the ruled crash restart (the ledger's `INCIDENT` entry of 2026-12-11)
   touched only lineage 5101's leg 2, whose final is not played. **Disk:** the box has ≈ 60 GiB free at this
   amendment (after that deletion), against §8.2's ≈ 18 GiB for the L1 state and X76's rounds live beside it.
