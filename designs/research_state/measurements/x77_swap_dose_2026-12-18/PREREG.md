# X77 — the swap lineages carried past 620M under an fp32 trunk, IF X76's Kakuna label is `DOSE-PAYS`, and that newer dose read against Kakuna: PRE-REGISTRATION (2026-12-18)

**Status: RETIRED 2026-12-19, NEVER LAUNCHED.** X76's Kakuna label is `DOSE-BELOW-BAR`, so §0's launch condition
printed `NOT-LAUNCHED-RETIRE` (exit 4) on X76's record of record; the dated line is in §18. No launch, no chain, no
tool build, no game and no read happens under this file, ever. Its seeds (7391–7393), run names, unit seeds (240–299
at the read pin), slot and state paths were never used and are free for any later registration. A retired
registration is not revived by an amendment. Everything below this paragraph is the registration as it was written
on 2026-12-18, unchanged but for §18's dated line, kept as the record of a registration that did not run (its
present tense is that day's).

**Status as registered: REGISTERED 2026-12-18, blind twice. (1) Before any X77 training step, any X77 game and any read.
(2) Before X76's Kakuna read was counted: that read was still playing its six slot files when this file landed, by
the orchestrator's brief no win field of it had been read, and the registering agent did not open its state or any
record of it. NOTHING HAS TRAINED. No launch is authorised by this file, and none MAY be authorised while §0's
condition is unmet.** The launch is the orchestrator's GO (§4.4), through the window chain of §16. Nothing below
changes after this file lands except by a dated amendment that says why, written before the game it governs. Two dated lines are
planned and bounded: §0's (the launch condition's outcome) and §8.2's (the read round and the slots). **The design
closes when X76's Kakuna record exists:** from then on an amendment may only be OPERATIONAL (a HOLD's ruling, a
VOID's relaunch, a path, a tool's behaviour, a replay of units), and each says whether X76's label was known when
it was written. A change to anything §3.1 decides, or to an arm, panel, seed, count, contrast, class, bar, level,
cap, cadence, floor or pin, is from then on a NEW registration under a new number: otherwise the blindness this
file is written for could be amended away.

**What licenses it, in advance and conditionally.** X76's §12
([PREREG](../x76_swap_dose_2026-12-12/PREREG.md)): "`NOT-AT-PLATEAU-AT-CAP` ⇒ … a further continuation needs a new
registration AND, on Kakuna grounds, the label above", and that label must be `DOSE-PAYS`. The first half is
known: X76's chain stopped at its cap on 2026-12-18 02:38 PST (its Amendment 1). The second half does not exist
yet. X77 is the next free X number (`git grep -Iw X77 -- designs src scripts` was empty at the registration).

**Why it is written now.** For two reasons, and the second is the stronger. The card has nothing registered behind
X76 (`designs/STATUS.md` §2), so a registration written only after X76's verdict would leave the card idle while it
is designed, reviewed and its tools built. And a continuation designed AFTER seeing X76's Kakuna number could be
shaped by it (the cap, the bar, the arms of the read): this one cannot be. Every choice below was made knowing
X76's in-house record and nothing of its Kakuna games or its probe.

**The question.** X76's, one registration later. (1) Do these three networks keep getting stronger against their
own files of 40M earlier, past 620M? (2) Does dose **past 620M** still buy win rate against Kakuna on teams they
never trained on, at a rate worth the card?

**The tier is FULL** (`../../README.md` § Registration tiers): its Kakuna label decides whether dose on this line
is registered again and which network stays nominated to the owner, and its arm commits up to ≈ 129 GPU-h.

**Abbreviations, and what every code means.** X76's table holds here; the rows that are new or changed:

| code | meaning |
|---|---|
| X77 | this registration: up to eight more rounds of the swap lineages under an fp32 trunk, 620M → 780M, launched only under §0, and the Kakuna read of that dose |
| X76 | the registration before it: the same three lineages carried 460M → 620M in eight rounds (`rb_x76_swapdose_s7381`–`s7383`); its four in-house looks all read `GAIN`, its arm label is `NOT-AT-PLATEAU-AT-CAP`, its read round is 8, and its Kakuna read (43,200 games) was unread at this registration |
| the swap | `--ent-coef 0 --magnet-kl-coef 0.05`: the entropy bonus switched off and replaced by a pull (a Kullback–Leibler term, weight 0.05) toward "the magnet", a frozen copy of the policy refreshed every 2,000,000 steps |
| a lineage | one banked swap final and everything trained on from it: `s7321` → `s7341` (X72) → `s7371` (X74) → `s7381` (X76) → `s7391` (X77), and likewise `…2`, `…3` |
| a round | three launches of +20M, one lineage at a time; X77's rounds are 1 to 8 |
| a look | the in-house cross and the stop decision, after every SECOND round (rounds 2, 4, 6, 8) |
| the launch condition | §0: a pure function of X76's read record and probe class, computed by X76's own frozen rule; its four outputs are `LAUNCH-ALLOWED`, `NOT-LAUNCHED-RETIRE`, `WAIT`, `REFUSED` |
| RETIRED | the state of this registration when the launch condition says `NOT-LAUNCHED-RETIRE`: it never trains, by a dated line in §18 |
| the standing candidate | the finals nominated to the owner when X77's verdict is written: X76's round-8 finals if X76's nomination of record is `SUPERSEDE`, X74's round-4 finals if it is `KEEP` (X76's probe may be read after X77's GO, so §0's dated line records who it was at the GO and X77's verdict names who it is then) |
| read round K | the X77 round whose finals the stop rule names for the Kakuna read (below 4: no Kakuna game) |
| `lo1`, `lo2`, `hi1`, `hi2` | the four arms of X77's Kakuna read: X76's round-7 and round-8 finals (600M, 620M), and X77's finals of round K − 1 and round K |
| `late_U` | the deciding Kakuna contrast: (`hi1` + `hi2`) − (`lo1` + `lo2`) on U, in pp per 80M of dose |
| `GAIN` / `FLAT` / `LOSS` | the class of a look's cross: the new finals beat / are level with / lose to the finals of two rounds before |
| `PLATEAU-AT-REACH`, `DOSE-HARM`, `NOT-AT-PLATEAU-AT-CAP`, `ENT-FLOOR` | the arm label when the chain stops: on a `FLAT`, on a `LOSS`, on a `GAIN` at the eighth round, on the entropy floor |
| `DOSE-PAYS` / `DOSE-BELOW-BAR` / `DOSE-UNRESOLVED` / `DOSE-HURTS` | the Kakuna label (§8.3), X76's unchanged: `late_U` is above zero / not above zero and below +1.25 pp per 80M / not above zero and not excluded up to that bar / below zero |
| `SUPERSEDE` / `KEEP` | whether X77's read finals replace the standing candidate as the candidate nominated to the owner |
| a cumulative cross | a REPORTED cross of a round's finals against X77's round 0 (X76's round-8 finals): the gain since 620M, as opposed to a look's gain since 40M earlier (§9) |
| P\*, C0, CE-3d, X70, X71, X72, X74, Kakuna, F / H / P / U, K9(b), engine E6, fp32 / bf16, the canary, the sentinel, pp, pin, GPU-h, lane-h, VOID / HOLD / PAGE, `LR-MOVED`, `LINEAGE-HELD`, rule 5b, rule 8 | as in X76's table |

**In one paragraph.** X76 again, from where X76 stopped, **and only if X76's own Kakuna read says the dose it
trained paid**. One arm, no newly trained control. The three X76 round-8 finals continue in ROUNDS of +20M each at
the pin and recipe they trained at, every launch typing `--trunk-precision fp32`, at most EIGHT rounds (620M →
780M). Round 1 FORKS each into a new run, so the X76 run dirs are never written. After every second round the
three newest finals play the three finals of two rounds before (X72's cross and class, unchanged): the arm
CONTINUES only on a `GAIN` and stops on `FLAT`, on `LOSS`, at the cap, or on the entropy floor (0.2419 nats). Then
the new dose is read against Kakuna exactly as X76's was: twelve finals in four arms, X76's rounds 7 and 8 against
X77's last two read rounds, on F, H and P at fresh deals, 43,200 games, rule `b1_kakuna`, deciding contrast
`late_U` in pp per 80M of dose; `POSITIVE` reads `DOSE-PAYS`; otherwise the label says whether +1.25 pp per 80M is
excluded. An X71-style exploitability probe of one read final is a veto on the nomination. **Under any X76 label
but `DOSE-PAYS`, X77 is not launched and this registration is retired with a dated line (§0).** Price if launched:
≈ 15.4 GPU-h a round, **≈ 129 GPU-h and ≈ 5.4 days of card at the cap**; ≈ 43 h of wall on three lanes for the
read (§14). The honest size of it: three lineages of ONE parent; the in-house look is a tripwire and not a
strength meter (X76's four looks summed to +8.13 pp while its finals beat the files of 160M earlier by +4.06 pp,
§6.2); at the cap the read sees +1.25 pp per 80M 90 to 97 % of the time and X74's rate (+1.57) 98 to 100 %, a true
rate of +1 only 70 to 86 %, and all three less often if finals of one arm differ by 1.5 pp (74, 90 and 56 %,
§8.4) or if the lineages keep drifting apart with dose (92, 65 or 44 % at the bar itself for three sizes of
drift, of which the middle one may be the realistic one: §8.6 limit 10 (c)); the launch condition itself biases the read
slightly DOWN (limit 10); and the disk holds two rounds for certain before something must be freed (§13).

---

## 0. The launch condition: X77 trains only if X76's Kakuna label is `DOSE-PAYS`

**The condition is a pure function, and nothing in it is typed.**

```
python x77_rule.py launch-condition <X76's record.json> <X76's probe verdict.json | NOT-READ> <sha256 of the record file>
```

It loads X76's frozen [`x76_rule.py`](../x76_swap_dose_2026-12-12/x76_rule.py) and calls X76's own
`verdict_from_record` on X76's Kakuna read record, with X76's committed
[`slots_K8.json`](../x76_swap_dose_2026-12-12/slots_K8.json). So the label that decides is the one X76's
registration prints, from the record X76's read writes. What it takes, and from where:

- **X76's record of record**: the file `python -m main.reads record` writes for the read `x76_kakuna_2026-12-12`
  once every unit is counted, the one X76's verdict is computed from and its ledger entry cites, committed under
  X76's measurement directory (as X74's is, `record/kakuna_read.json`). **It is identified by content:** the
  third argument, REQUIRED, is the sha256 the FILE must hash to, and §0's dated line and the GO marker carry it.
  `main.reads record` itself refuses to write a record while a unit is uncounted (X76's spec registers no reduced
  read); behind that, the function refuses a record whose `completeness.class` is not `COMPLETE` or whose
  `cells_inconclusive` is not empty.
- **X76's probe class, from X76's probe verdict FILE** (`x76_probe_verdict.json`, committed with X76's verdict), or
  the literal `NOT-READ` while none exists. The function checks that the file is X76's probe of X76's read final
  (its schema and prereg, target tag `end2`, not a rehearsal, round 8, and the target's sha256 equal to
  `slots_K8.json`'s `end_s7381`); a class typed on the command line is refused.
- **Four pinned inputs**, each by sha256 in [`x77_rule.py`](x77_rule.py): `x76_rule.py`, `slots_K8.json`, X76's
  `read_spec_kakuna.json`, and the X76 chain's stop record, copied byte for byte to
  [`inputs/x76_decide_r8.json`](inputs/x76_decide_r8.json) (`c1b6a92a…`, the one X76's Amendment 1 cites), which
  must say `STOP`, `NOT-AT-PLATEAU-AT-CAP`, read round 8: the in-house half of X76's §12.

| X76's outcome | the function prints (exit code) | what happens to X77 |
|---|---|---|
| **`DOSE-PAYS`** (whatever `late_U`'s upper end, `step_U`'s class and the probe's class) | `LAUNCH-ALLOWED` (0) | The orchestrator MAY issue the GO (§4.4, G0). A dated line in §18 is written before the GO (below). |
| **`DOSE-BELOW-BAR`** | `NOT-LAUNCHED-RETIRE` (4) | **NOT LAUNCHED. RETIRED.** X76's §12 closes the dose line on Kakuna grounds; X77 has nothing to add to that. |
| **`DOSE-UNRESOLVED`** | `NOT-LAUNCHED-RETIRE` (4) | **NOT LAUNCHED. RETIRED.** X76's §12 allows a further continuation "only together with a sharper Kakuna meter". X77's meter is X76's meter, so X77 is not that continuation. |
| **`DOSE-HURTS`** | `NOT-LAUNCHED-RETIRE` (4) | **NOT LAUNCHED. RETIRED.** |
| X76's read is the rule's own `INCONCLUSIVE` (no label) | `WAIT` (5) | **NOT LAUNCHED, and not retired yet.** X76's §12 allows a dated amendment that replays units. While one is open, X77 waits; this table is applied again to the record that amendment produces. If X76 is closed with no label, X77 is RETIRED. |
| X76's rule REFUSES the record (another read, a VOID record, a slot file its amendment does not pin, an inconsistent class); the record is not of the complete read or is not a JSON object; the probe argument is a typed class or a verdict of another probe, round or file; a pinned input has changed; the named sha256 does not match | `REFUSED` (3) | **NOT LAUNCHED.** A HOLD: the orchestrator rules on the input first; nothing here is retired on a refusal. |
| X76's read has no record: it is not finished, it cannot be recorded (units exhausted: `main.reads record` writes nothing), or it is abandoned | no record, so no output | **NOT LAUNCHED.** X77 waits while X76's read is still playing or a replay amendment of X76's is open; RETIRED when X76 is closed with no label. |

**Reading the output.** The caller, the orchestrator by hand and the chain at every arm, requires BOTH exit code 0
AND the printed `"launch": "LAUNCH-ALLOWED"`; exit 0 alone is not enough (the script's other commands also exit
0). An exit 4 retires X77 only when the input is X76's record of record; on any other file it retires nothing.

**The dated line of §18, written before the GO**, carries: the record's repository path and sha256, X76's verdict
entry in the ledger, the probe verdict's path and sha256 (or `NOT-READ`), and the function's output: X76's label,
the standing candidate, and `x76_interval_excludes_the_bar`. The last is reported and decides nothing. **If it is
true** (X76's interval lies above zero AND wholly under +1.25 pp per 80M: possible only when that interval's
half-width is under half the bar, which §8.4's model gives to fewer than 2 reads in 100 at K = 8), the launch is
still allowed, as X76's §12 allows it, and the line says in words that X77 continues a line whose last measured
rate is under the registered price. The GO is then the orchestrator's decision with that sentence in front of it.
Decided now, blind, so that it is not decided after seeing the number.

**RETIRED means exactly this.** One dated line is appended to §18 of this file: `RETIRED <date>: X76's Kakuna
label is <label> (<the ledger entry>); X77 was never launched`, or, with no label, `RETIRED <date>: X76 closed
with no Kakuna label (<abandoned | INCONCLUSIVE and not replayed>; <the ledger entry>); X77 was never launched`.
The ledger records it in X76's verdict entry if that entry is being written then, and otherwise in an entry of its
own (the ledger is append-only). After it: no launch, no chain, no tool build, no game and no read under this
file, ever; the status line above is rewritten to say so. Its seeds (7391–7393), run names, unit seeds (240–299
at this read pin), slot and state paths were never used and are free for any later registration. A retired
registration is not revived by an amendment: dose on this line after a retirement is a NEW registration under
whatever X76's §12 allows for its label. The measurement directory stays as the record of a registration that did
not run.

**X76's probe class does not gate the launch. Decided, with the reason.** X76's §12 licensed "a further
continuation, on Kakuna grounds" on the Kakuna label alone, in the row where the probe is `MORE-EXPLOITABLE`,
`INCONCLUSIVE` or not read as much as in the row where it passes, and it did so before any X76 game. X77 does not
tighten that after the fact, for three reasons: the probe is one final, one responder recipe and 5M ("not a clean
bill" in either direction); what it protects is the NOMINATION, and it still does (under a failed or unread X76
probe the standing candidate stays X74's round-4 finals, and X77's own nomination needs X77's own probe to pass,
§10, §12); and the dose question against Kakuna is goal 2's, which an exploitability reading of one final does
not answer. The function passes the probe class through X76's rule only to name the standing candidate.

**What the condition is not.** It is not the GO: `LAUNCH-ALLOWED` authorises nothing by itself, the orchestrator
may still rank another item first, and G1–G7 must hold. It has no expiry: a launch weeks after X76's verdict is
the same registration (G2 re-hashes the parents), **and it is the same design: once X76's record exists, nothing
that §3.1 decides may be amended (§18)**. It does not use the SIZE of X76's `late_U`: nothing in X77 depends on
how large the paid dose was. That the condition selects the worlds in which X76's last finals read high is a
limit of X77's read, measured in §8.6 limit 10.

**Self-check.** [`selfcheck.log`](selfcheck.log) runs the function on twenty-eight cases: thirteen synthetic X76
records and probe verdicts that carry X76's real committed slot sha256 and spec sha256, so that X76's frozen rule
accepts them (every label, every probe class, `step_U` `NEGATIVE`, an interval under the bar, the bar's boundary,
no label), and fifteen refusals, among them X77's own record, X74's banked record and probe verdict, an unpinned
slot file, a VOID or reduced record, a record with no completeness block or with an inconclusive cell, a record
that is not an object, a typed class, and a probe verdict of another round or another final. It runs the pinned
guards on twelve inputs, each guard fired alone, both directly and THROUGH the launch condition (the same
`DOSE-PAYS` record is allowed on the pinned inputs and refused when any one is moved), and reads X74's real
banked probe verdict through the same reader. [`selfcheck_mutations.log`](selfcheck_mutations.log)
([`selfcheck_mutations.py`](selfcheck_mutations.py)) shows the self-check failing on each of twenty-six
deliberate mutations, among them a launch on each of the three other labels, a launch on a refused record, the
guards switched off, the guards not consulted, an incomplete record accepted, a typed class accepted, "the probe
gates the launch" and "retire where X76 has no label". [`launch_condition_cli.log`](launch_condition_cli.log)
([`launch_condition_cli_check.py`](launch_condition_cli_check.py)) runs the command itself on sixteen sets of
files and checks the four exit codes, and that a call without the record's sha256 is a usage error.
**UNVERIFIED until X76's record exists:** that a real `main.reads record` output of X76's read and a real
`x76_probe_verdict.json` are accepted (the shapes are X74's banked files', which the same code wrote); a refusal
there is a HOLD and never a launch.

## 1. Why this, and what it can and cannot say

**What is banked** (the ledger wins any disagreement with this summary; rows marked † were not yet in the ledger
at this registration and are read from the files named).

| read | result | record |
|---|---|---|
| X76's four looks, each the newest finals against the finals of 40M earlier, in-house | **+2.14, +2.10, +2.06, +1.83 pp, each 90 % ± 0.31: four `GAIN`s, `NOT-AT-PLATEAU-AT-CAP` at 620M**; as a sample of lineages [+1.53, +2.75], [+0.55, +3.64], [+0.87, +3.25], [+0.36, +3.29] | ledger 2026-12-14, 12-15, 12-16; round 8 †: [`inputs/x76_decide_r8.json`](inputs/x76_decide_r8.json) |
| † X76's three end crosses at 620M | against X74's round-4 finals (160M earlier) **+4.06 pp [+2.01, +6.11]**; against the banked swap finals (300M) +5.08 [+4.38, +5.77]; against C0 +7.99 [+7.35, +8.64] (X70's `rect_stat` interval, no class) | [`inputs/x76_end_x74_r8_report.json`](inputs/x76_end_x74_r8_report.json) and its two siblings |
| the lineages' policy entropy at X76's round ends | 0.342 / 0.332 / 0.355 nats at 620M (0.365 / 0.358 / 0.365 at 460M; the floor is 0.2419); the lowest of X76's 96 marks was 0.332 nats, 0.090 above the floor | the X76 chain's floor reads |
| X76's training under fp32 | 24 launches of +20M, each exit 0 at its first start: no HOLD, no VOID, no PAGE, no gate FATAL, no crash restart; K9(b) PASS on all 24; first-hour throughput 1,035 to 1,190 steps/s | the X76 chain's lines; [`inputs/x76_launches.tsv`](inputs/x76_launches.tsv) |
| X74's dose trend against Kakuna on U, 300M → 460M | +1.57 pp per 80M [+0.81, +2.34], `POSITIVE`, `DOSE-PAYS` | ledger 2026-12-08 |
| **X76's Kakuna read of 460M → 620M, and its probe** | **NOT KNOWN at this registration** | — |

**Why this, and not something else, would be the card's next item.** X76's §1 table holds unchanged for every
other candidate: none became licensed in the six days X76 ran (`../../EXPERIMENT_BACKLOG.md` §2.0), and X75's
follow-up closed (`DOSE-BELOW-BAR`, `designs/STATUS.md` §2). If X76 reads `DOSE-PAYS`, this line is then the only
one in the project with a positive dose trend on the goal-(b) meter measured TWICE on disjoint dose and deals,
and continuing it is licensed. If X76 reads anything else, this file retires itself and the card's next item is
not here. The orchestrator ranks; this file only removes the delay.

**What X77 keeps from X76, and the three things it changes.** Kept, each decided in §3.1: the recipe, the pin,
fp32, +20M rounds, a look every second round, X72's cross and class, the entropy floor, the cap of eight rounds,
the read's design and size, the bar, the probe. Changed:

1. **A launch condition on a result that did not exist at the registration** (§0).
2. **The read's low block is X76's last two rounds** (600M, 620M) on deals no read has played (unit seeds
   240–299), so `late_U` is about dose past 620M only (§8).
3. **Cumulative crosses are REPORTED** (§9): rounds 4, 6 and K against X77's round 0, because X76 measured that a
   look's D does not add up (§6.2), so "four `GAIN`s" alone no longer says how far the files moved.

**What X77 can say.** (1) Whether THESE three networks kept getting stronger against their own files of 40M
earlier, at a reach of ±0.31 pp, up to 780M (§6). (2) Whether, on these three lineages, the Kakuna win rate on
unfamiliar teams rises with swap dose past 620M under an fp32 trunk, at a reach of about ±0.7 pp per 80M when all
eight rounds run (§8). (3) Whether one read final is more exploitable by a fresh responder than C0's final, at
X71's reach (§10).

**What it cannot say.** X76's six items hold word for word with 620M for 460M: nothing at the lineage level (one
parent, P\*); not "the swap recipe beats production at matched dose" (no production-recipe network is trained);
not which precision is better; not a plateau in `main.plateau`'s sense; not goal (b)'s level (§9); not
exploitability in general (§10). And one more: **7. Not an unconditional rate.** X77 exists only if X76 read
`DOSE-PAYS`; its `late_U` is a rate measured in those worlds (§8.6 limit 10).

**GUESS (mine, binding nothing; 80 % ranges; written blind to X76's Kakuna games).** X76 reads `DOSE-PAYS` with
probability ≈ 0.55 (its own registration guessed 0.4 before its chain ran all eight rounds at +2 pp a look), so
X77 launches about one time in two. If it launches: the looks read +1.7, +1.6, +1.5, +1.4 pp (each between +0.8
and +2.3); the chain reaches the cap with probability ≈ 0.95; the entropy floor does not fire (the lineages end
above 0.31 nats). The Kakuna rate past 620M is +0.9 pp per 80M (−0.1 to +1.9). P(`DOSE-PAYS`) ≈ 0.5,
P(`DOSE-UNRESOLVED`) ≈ 0.25, P(`DOSE-BELOW-BAR`) ≈ 0.2, no Kakuna read or `DOSE-HURTS` ≈ 0.05.

## 2. The arm, and the control that is NOT trained

**The arm.** Three lineages, each an X76 round-8 final continued at the swap's own recipe:

| lineage | starts from (X77's round 0) | step | sha256 of that final | run |
|---|---|---|---|---|
| 1 | `rb_x76_swapdose_s7381/final_model.zip` | 620,089,588 | `4b4d724b3468d7e6c0b5f38a68edab7f3be5163579c9d93841918a6d247026e2` | `rb_x77_swapdose_s7391` |
| 2 | `rb_x76_swapdose_s7382/final_model.zip` | 620,061,733 | `606011f5af386b60251e1c98ce3243456885ecedc3ef6aafcebfa6ee871aef61` | `rb_x77_swapdose_s7392` |
| 3 | `rb_x76_swapdose_s7383/final_model.zip` | 620,062,342 | `8b27c5ba2a9aa46539e48d526d389263e4694ed686196612bbc95c48eba57261` | `rb_x77_swapdose_s7393` |

These are the `end_s738N` files of X76's Amendment 1 and `slots_K8.json`, X76's read finals. At the registration
each run dir's `final_model.zip` hashed equal to that table and to its archive copy under
`/home/goodlad/gen3ai_archive/x76_swap_dose/finals/r8/`, and the three round-7 archive copies hashed equal to
`slots_K8.json`'s `prev_s738N` (executed, nine files). The X76 run dirs were thinned on 2026-12-18 by the
10M-bucket rule (X76's Amendment 1); their finals and `final_model.magnet.pt` are in place.

**One lever: dose, on a fixed recipe and a fixed precision.** Nothing is typed but the target, the trunk
precision, the seed and the run name: the recipe is the parent's record (§4.2), and the parents' recorded
precision is fp32.

**No control is trained, and the Kakuna read needs none.** The deciding contrast compares these lineages with
their own earlier files, which exist in X76's archive.

## 3. Rounds, looks, seeds, pin, dose

- **A round** is three launches, one lineage at a time in lineage order, each to the round's target step,
  **620,000,170 + 20,000,000 × k** for round k:

  | round | form | `--model` | `--steps` |
  |---|---|---|---|
  | 1 | FORK into a new run dir | the X76 round-8 final | 640,000,170 |
  | 2 … 8 | RESTART of the same run | `models/rb_x77_swapdose_s739N/final_model.zip` | 660,000,170 … 780,000,170 |

  Round 1's dose is ≈ 62 to 89 thousand steps short of 20M because the parents landed a few rollouts past
  620,000,170; the targets are fixed steps (`x77_rule.target`).
- **A look** follows rounds 2, 4, 6 and 8 (§5, §6). After an odd round the chain archives and goes on.
- **Seeds 7391 / 7392 / 7393**, typed on round 1 and inherited after (unused at the registration: no run dir, no
  registration and no spec names them).
- **Pin `9e97cad5709da21a1f9d4d8846096c87eb17b1d0`** (tag `ce3d-pin-9e97cad5`, off main), the lineages' own
  training pin through CE-3d, X72, X74 and X76, on every launch of every round.
- **`--trunk-precision fp32` on every launch**, typed so that the chain's argv gate and the dry run's `(TYPED)`
  line can check it.
- **The X76 run dirs are never written.** Round 1 is a fork so that X76's read finals, which may be the nominated
  ones at X77's GO, stay where a nomination names them.
- **After EVERY round, before anything else is launched,** each lineage's `final_model.zip`,
  `final_model.magnet.pt`, `model_config.json` and `metadata.json` are COPIED to
  `/home/goodlad/gen3ai_archive/x77_swap_dose/finals/r<k>/rb_x77_swapdose_s739N/` and their sha256 recorded
  (`finals.json` beside them, X72's schema): the next round overwrites the run dir's final, and every cross and
  read of X77 plays the archive copy, never a run dir's live file. ≈ 0.25 GiB a round.
- **No interval restart falls inside a launch** (`--restart-interval-hours 24`; an fp32 launch is 4.9 to 5.5 h).
- **The chain may be PAUSED between rounds** by the orchestrator (a `NO_GO` marker) to give the card to a
  higher-ranked item or to free disk (§13). A pause is not a stop: it sets no label, and the chain resumes at the
  next round's first launch. A launch is never interrupted for a pause.

**One asymmetry, as in X72, X74 and X76, stated as a limit.** A fork re-seeds the opponent pool; a restart keeps
the pool it has. The first look's rows (round 2) descend from a fresh pool and its columns (X76's round 8) from an
inherited one. X76's first look, after a fork, read +2.14 beside +2.10 and +2.06 for the looks after it: no step
at the fork that the meter can see.

### 3.1 The design choices, each decided

| choice | decided | why, and what was rejected |
|---|---|---|
| **round size** | **+20M**, three launches a round | It is the unit every tool, guard and measured rate of this line is built and tested at: the shared round constant of `main.x72`, the floor's marks (+5M, +10M, +15M), the magnet-refresh guard (nine refreshes owed a round), the archive's `finals.json`, the read's `hi1` one round before `hi2`. A +40M round would save twelve process starts (minutes) and cost a rebuild of all of those, a launch of ≈ 10 h, and a `hi1` 40M before `hi2`. Rejected. |
| **look cadence** | **every second round** (40M), X76's | The slow fall of the look's D (2.14 → 1.83) argues for looking LESS often only if looking costs something. It costs ≈ 0.45 GPU-h in ≈ 31. A look every fourth round was simulated ([`power_look_every_4.log`](power_look_every_4.log), a comparison): when the gain truly ends it trains 80M instead of 40M past the end (after "+0.9, +0.9, then nothing" it runs 7.9 to 8.0 rounds, 121 to 123 GPU-h, where the registered rule stops after 4.3 to 4.7, 67 to 72 GPU-h). What the sparser look buys is protection against stopping on fork luck, and X76's own looks show that luck is small here (§6.4). Rejected. |
| **cap** | **eight rounds** (620M → 780M) | The in-house rule will not find a plateau at any affordable cap: at X76's fade of 0.10 (its average) to 0.23 (its last) pp a look, a `FLAT` is 6.5 to 15 looks away (260M to 590M). So the cap is set by the Kakuna read and by price, as X76's was (§8.4). **Eight is the smallest cap at which the read resolves its own bar:** a true +1.25 pp per 80M reads `DOSE-PAYS` 90 to 97 % of the time at eight rounds and 68 to 77 % at six, and a true zero closes the line 84 to 96 % against 62 to 76 % (74 % and 67 % at eight rounds if the finals of one arm differ by 1.5 pp). **A longer cap costs ≈ 31 GPU-h per two rounds, all of it spent before any Kakuna game says whether the dose past 620M pays at all,** and what it buys is mostly resolution of rates UNDER the bar: at the bar itself ten rounds add 3 to 6 points, while a true +1 would read `DOSE-PAYS` 89 to 98 % of the time against 70 to 86 %, and a true +0.5 38 to 43 % against 27 to 32 %. The bar is the price below which the card is better spent elsewhere, so sharper sight under it is not worth a quarter more card; eight rounds is also a review point, ≈ 129 GPU-h spent on a label. Six, ten and twelve rounds rejected. |
| **trunk precision** | **fp32**, typed on every launch | The lineages' record has been fp32 since 388M; past 380M every bf16 read of lineage 7371 tripped a bf16 gate (X74's Amendment 1), and X75 lost a lineage to a bf16 sentinel; X76's 24 fp32 launches passed every gate to 620M. bf16 would be ≈ 25 % faster and would confound the new dose with a precision switch on files that bf16 stopped representing. Rejected. |
| **training pin** | **`9e97cad5`** | The lineages' own; any other pin is a second lever. |
| **play pin (crosses)** | **`333a73dd`** | X72's, X74's and X76's: a look's D is set beside X76's four only at one play pin and protocol. The checkout `/home/goodlad/dev/gen3ai-reads/ce3d_play_333a73dd` verified at the registration (`rev-parse`). |
| **read pin (Kakuna)** | **`15136b61`**, engine E6 | X72's, X74's, X75's and X76's read pin, at which X76's files of this training pin and precision play. |
| **entropy floor** | **0.2419 nats**, X72's number, statistic and marks, unchanged | The lineages fell from ≈ 0.363 (460M) to ≈ 0.343 (620M), ≈ 0.02 nats per 160M; at that pace they end near 0.32 at 780M, 0.08 above the floor. Raising the floor toward where the lineages are would turn a guard against collapse into a stop rule about entropy, with no measurement behind the new number; lowering or removing it would drop the only guard on the lever that was switched off. Neither. |
| **bar** | **+1.25 pp per 80M**, X76's | The same price rule gives the same quarter point (§8.3). |
| **the read** | X76's design, 12 files, 43,200 games, fresh deals | A third round a block (18 files, 64,800 games) keeps the blocks' distance and would narrow the interval by up to a fifth (arithmetic, not simulated), but doubles the trace of X76's own dose in `late_U` (4g / K for 2g / K, §8.6 limit 1). Twice the games narrows the half-width by a tenth (0.69 → 0.61 pp per 80M) and costs a second ≈ 43 h of lanes, which lengthens the wait for the verdict by about a day. Both rejected (§8.4). |

## 4. The launch commands, their validation, and the GO

### 4.1 The commands

```bash
# round 1, lineage N (1..3)
python -m main.launcher --restart-interval-hours 24 --pin-commit 9e97cad5709da21a1f9d4d8846096c87eb17b1d0 \
  --model /home/goodlad/dev/gen3ai/models/rb_x76_swapdose_s738N/final_model.zip \
  --steps 640000170 --device cuda --trunk-precision fp32 --seed 739N --run-name rb_x77_swapdose_s739N
# rounds 2 … 8 (TARGET = 620000170 + 20000000 × k)
python -m main.launcher --restart-interval-hours 24 --pin-commit 9e97cad5709da21a1f9d4d8846096c87eb17b1d0 \
  --model /home/goodlad/dev/gen3ai/models/rb_x77_swapdose_s739N/final_model.zip --steps TARGET --device cuda \
  --trunk-precision fp32
# a CRASH RESUME of a launch the chain had started (§11 (c)): the restart form, with
#   --model /home/goodlad/dev/gen3ai/models/rb_x77_swapdose_s739N/<the file that run's latest.txt names>
```

### 4.2 What was validated, on CPU, at the registration

Run from a worktree at `bc0064010` with `CUDA_VISIBLE_DEVICES=""`, nice 19 on the agent cores; nothing was created
under `models/` (no `rb_x77*` directory existed after the runs). The exit codes below were read from the shell at
the registration; the recorded files hold each command's output and not its exit code.

- **`python -m main.checkargs --argv "<round-1 argv>" --pin 9e97cad5…`: exit 0, all three**
  ([`checkargs_x77_r1_s7391.txt`](checkargs_x77_r1_s7391.txt), `…s7392`, `…s7393`; the argvs are
  [`argv_x77_r1_s7391.txt`](argv_x77_r1_s7391.txt) and its two siblings).
- **`python -m main.launcher --dry-run …`: exit 3, all three** ([`dryrun_x77_r1_s7391.txt`](dryrun_x77_r1_s7391.txt)
  and siblings), stopping at exactly the registering shell's own two refusals (the hidden card; nice 19). Each
  resolves: role `FORK of …/rb_x76_swapdose_s738N`; run dir `…/rb_x77_swapdose_s739N [would be created]`; pin
  `9e97cad5…` (source: `pin_commit`); 74 unset flags inherited from the PARENT's record, among them **`ent_coef 0.0`
  (production: 0.05)**, **`magnet_kl_coef 0.05` (inherited; production: 0.0)**, `n_epochs` 10, K9(b) `warn`,
  `checkpoint_every_steps` 1,000,000; **`trunk_precision 'fp32' (TYPED)`**; `--steps 640,000,170 vs checkpoint at
  620,089,588 (sidecar) → +19,910,582` (lineage 1); `fork arch: compatible`; `gpu health: OK`; restarts every 24 h;
  disk 37.79 GiB free against **14.18 GiB REQUIRED**.
- **The restart form** cannot be dry-run on a run that does not exist. Its shape was run against the banked
  `rb_x76_swapdose_s7381`
  ([`dryrun_restart_form_on_banked_x76_s7381.txt`](dryrun_restart_form_on_banked_x76_s7381.txt); a dry run creates
  nothing, and X77 never launches this form on an X76 run): role `RESTART of …`, the same pin, `ent_coef 0.0`,
  `magnet_kl_coef 0.05`, trunk fp32 (TYPED), **13.45 GiB REQUIRED**.
- **The crash-resume form** (a restart whose `--model` is a periodic checkpoint) was run the same way against the
  banked `rb_x76_swapdose_s7382` and its `checkpoints/checkpoint_620000150_steps.zip`
  ([`dryrun_crash_resume_form_on_banked_x76_s7382.txt`](dryrun_crash_resume_form_on_banked_x76_s7382.txt)): role
  `RESTART of …`, `--steps 640,000,170 vs checkpoint at 620,000,150 (sidecar)`, 13.60 GiB REQUIRED, the same two
  refusals and no other.

**What X72's, X74's and X76's launches already exercised on the card at this pin** (so not UNVERIFIED here): a
magnet start from a final's sidecar on a fork; a same-run restart loading the run's own final; a restart from a
periodic checkpoint; 36 fp32 launches (X74's twelve, X76's twenty-four) with every startup gate and canary
passing; a fork whose parent's record holds two precisions; the entropy floor's reader on a live run.

**UNVERIFIED, each with the check that covers it:**

1. **The dry run from a nice-0 shell with the card visible** (no lease in the registering session): G3.
2. **The fp32 gates past 620M.** Nothing has run past that. Each launch's own startup gate is the check, and a
   FATAL is §11's `LINEAGE-HELD`.
3. **The rate across the fork**: `fork_lr None (untyped default)`; the fork's first learning rate against the
   parent's last is REPORTED (§9), with no bar, as in X72, X74 and X76.
4. **That X76's round-7 and round-8 archive copies load at the read pin.** X76's read is playing them there now
   (the orchestrator's brief of 2026-12-18; not checked here, since the registering agent read nothing of that
   state). X76's record is the check.

### 4.3 What every START must show (the chain's banner check; CE-3d's, X72's, X74's and X76's, verbatim)

```json
{"expect": "beside the entropy bonus (ent_coef 0; the KL's own entropy part adds 0.05 to that weight)",
 "void": ["ent_coef   | 0.05 ", "ent_coef   | 0.1 ", "ent_coef   | 0.0125 ", "[ModelVersion] FATAL"],
 "within_min": 30}
```

It is checked after EVERY start of the training process (the launch, and any crash or interval restart): a start
that came up without the magnet, or with an entropy bonus, is stopped by the chain and is VOID.

### 4.4 The GO conditions (the orchestrator's, with the Training session)

| | condition |
|---|---|
| **G0** | **the launch condition (§0): `x77_rule.py launch-condition <X76's record of record> <X76's probe verdict file or NOT-READ> <the record's sha256>` exits 0 AND prints `"launch": "LAUNCH-ALLOWED"`; §18 carries the dated line (the record's path, its sha256, X76's ledger entry, the probe verdict's path and sha256, the output), written before the GO; the GO marker names the same record path and sha256.** Any other output ⇒ no GO; exit 4 on the record of record ⇒ this file is retired |
| G1 | the card is empty, nothing registered ahead of X77 is unfinished on it, and the launching session holds the GPU lease |
| G2 | the three parents hash to §2's sha256, in the run dirs and in X76's round-8 archive copies |
| G3 | the launcher's dry run of the next launch exits 0 with the card visible from a nice-0 shell, and prints the role, pin, `ent_coef 0.0`, `magnet_kl_coef 0.05` and `trunk_precision 'fp32' (TYPED)` of §4.2 |
| G4 | free disk ≥ that dry run's REQUIRED figure before every launch, and ≥ REQUIRED + 5.0 GiB before the FIRST launch of every round (§13). Short ⇒ HOLD; the chain deletes nothing |
| G5 | the play checkout at `333a73dd` (§5) and the off-main pin tag `ce3d-pin-9e97cad5` exist and verify |
| G6 | the round tools `python -m main.x77.finals` / `cross` / `floor` and the window chain exist, accept X77's lineages and are checked (§15, §16): the chain's `--check` shows no FAIL and its fixtures pass |
| G7 | the GO marker names a commit that carries this file unchanged since the registration except for §0's dated line, or a dated amendment |

## 5. The look's cross (the meter of the stop rule)

X76's §5 with X77's files. After round k (k = 2, 4, 6, 8), once the three round-k finals pass §11 and are archived:

- **rows** = the three round-k finals; **columns** = the three round-(k−2) finals (round 0 = X76's round-8
  archive copies at §2's sha256); every row against every column, **9 cells × 4,000 mirrored pairs = 72,000
  games**.
- **Protocol: X70's deciding cross, unchanged**, as X72, X74 and X76 played it: each file's network, both sides
  greedy, batches of 500 pairs, schedule seed 0, the players' eval team builder (no panel),
  `--oracle-reveal-mode off`, purpose `ab`, label `x77_swap_dose`, family `x77_round_h2h`, request `x77_r<k>`.
- **Play pin `333a73ddda7829b9ccdf9e17ef04624eb40edeba`** (the checkout
  `/home/goodlad/dev/gen3ai-reads/ce3d_play_333a73dd` read-only if it verifies, else a fresh detached one).
- **Venue: the card**, ≈ 0.45 GPU-h (X76's four crosses took 33, 25, 26 and 25 minutes). One venue a cross.
- **`INCONCLUSIVE`** iff any cell is missing, not `OK`, or holds other than exactly 4,000 completed pairs after the
  driver's resume. Then no statistic is computed and the chain HOLDs.
- **One look a cross.** A cross is played once; no top-up, no replay. A cross whose play was cut by a fault of the
  box is RESUMED in the same work dir (the driver completes the missing cells; the pairs are fixed by the
  schedule seed): that is the same look.

## 6. The stop rule ([`x77_rule.py`](x77_rule.py); self-check [`selfcheck.log`](selfcheck.log))

### 6.1 The statistic and the class: X72's, as X76 ran them, unchanged

D = mean of the nine `h` − 50. SE = √(0.3125 / 9) pp. The **90 % interval is D ± 0.3065 pp** (fixed finals: game
noise is its only noise). **`GAIN`** iff its lower end > 0; **`LOSS`** iff its upper end < 0; **`FLAT`**
otherwise. **Rule 8:** an end within 1e-9 pp of 0 fires nothing (the class is `FLAT`) and is recorded.

`x77_rule.py` restates X76's functions, and its self-check RUNS X76's frozen `x76_rule.py` beside them and requires
equal output: on twenty matrices; on every (round, class, floor) input of the action table; on ten floor inputs,
X76's round-8 entropies among them; on seventeen Kakuna verdicts; and on the unit conversion at every read round.
It reproduces X76's four banked looks (class, interval and action) from the chain's own records in `inputs/`,
whose sha256 it pins.

### 6.2 What the interval claims, and what a look's D is not

The interval is about six files and makes no claim about the recipe (X72's §6.2). X70's `rect_stat` interval,
which treats the lineages as a sample of forks, is REPORTED beside every class and never decides.

**A look's D does not add up, and X76 measured by how much.** Its four looks, each against the files of 40M
earlier, read +2.14, +2.10, +2.06 and +1.83 pp: +8.13 pp in sum. Its round-8 finals against the files of 160M
earlier (X74's round 4) read **+4.06 pp**, half of that, and against the files of 320M earlier (the banked swap
finals) +5.08 pp, where the twelve looks of X72, X74 and X76 over the same dose sum to ≈ 19.5 pp (X72's four
+2.00, +1.78, +1.82, +1.52 and X74's four +1.30, +1.48, +0.71, +0.81, as X76's PREREG §1 tabulates them from the
ledger, and X76's four). A network that
beats its own file of 40M ago by 2 pp is largely beating THAT file: the margin over an older file grows far more
slowly than the looks suggest. So `GAIN` at a look says "still moving against its own recent file" and nothing
about how much stronger the network is in general, and **no D of this registration is quoted as a strength**.
The strength meter is §8's. §9 reports the cumulative crosses so that the two can be read side by side.

### 6.3 The next action (a pure function; `x77_rule.next_action`, equal to X76's on every input)

| after round k | action | arm label | the round that is READ |
|---|---|---|---|
| the entropy floor fired in round k (§7) | STOP; no cross is played after it | `ENT-FLOOR` | k − 1 |
| k odd | CONTINUE to round k + 1 (no cross exists; `x77_rule.py after-round k`) | — | — |
| k even, cross `INCONCLUSIVE` | HOLD: nothing is launched, the orchestrator rules | — | — |
| k even, `LOSS` | STOP | `DOSE-HARM` | k − 2 |
| k even, `FLAT` | STOP | `PLATEAU-AT-REACH` | k |
| k even, `GAIN`, k < 8 | CONTINUE to round k + 1 | — | — |
| `GAIN`, k = 8 | STOP | `NOT-AT-PLATEAU-AT-CAP` | 8 |

**A read round below 4 plays no Kakuna game and no probe under this registration** (§8.6 limit 4): a `LOSS` or a
`FLAT` at the first look, a `LOSS` at the second, or the floor before round 5. X76's verdict and the standing
candidate then stand.

### 6.4 Operating characteristics ([`power.log`](power.log): `x77_rule.py simulate`, 50,000 reps, seed 20261218)

X72's chain model as X76 ran it, at its three spreads of fork luck (sig_L / sig_F = a lineage's persistent offset /
one look's fresh fork-to-fork SD, in pp), on gain paths set from X76's looks (a look's true gain is the sum of its
two rounds'):

| true gain by round (pp per 20M) | P(`PLATEAU-AT-REACH`) at 0 / 0.3, 0.5 / 0.5, 0 / 1.0 | P(`DOSE-HARM`) | P(cap) | P(a Kakuna read) | mean rounds | mean training GPU-h |
|---|---|---|---|---|---|---|
| none | 0.80 / 0.63 / 0.40 | 0.20 / 0.37 / 0.60 | 0.00 / 0.00 / 0.00 | 0.11 / 0.14 / 0.16 | 2.3 / 2.5 / 2.9 | 35.8 / 39.2 / 43.9 |
| +0.9 every round (X76's last look, held) | 0.00 / 0.00 / 0.12 | 0.00 / 0.00 / 0.02 | 1.00 / 1.00 / 0.86 | 1.00 / 1.00 / 0.96 | 8.0 / 8.0 / 7.6 | 123.2 / 123.1 / 116.4 |
| +0.85, 0.85, 0.8, 0.8, 0.75, 0.75, 0.7, 0.7 (X76's fade, −0.1 pp a look) | 0.00 / 0.01 / 0.21 | 0.00 / 0.00 / 0.05 | 1.00 / 0.99 / 0.73 | 1.00 / 1.00 / 0.94 | 8.0 / 8.0 / 7.3 | 123.2 / 122.9 / 112.7 |
| +0.7, 0.7, 0.45, 0.45, 0.25, 0.25, 0.1, 0.1 (a fast fade) | 0.74 / 0.68 / 0.53 | 0.05 / 0.14 / 0.38 | 0.22 / 0.18 / 0.10 | 1.00 / 0.99 / 0.83 | 7.4 / 7.0 / 5.8 | 113.8 / 107.1 / 89.8 |
| +0.5 every round | 0.04 / 0.22 / 0.47 | 0.00 / 0.01 / 0.20 | 0.96 / 0.77 / 0.34 | 0.99 / 0.94 / 0.74 | 7.9 / 7.3 / 5.7 | 121.2 / 112.3 / 87.9 |
| +0.25 every round | 0.75 / 0.78 / 0.54 | 0.01 / 0.10 / 0.42 | 0.24 / 0.12 / 0.04 | 0.74 / 0.64 / 0.45 | 5.2 / 4.6 / 4.0 | 80.2 / 70.4 / 61.2 |
| +0.9, 0.9, then nothing | 0.80 / 0.64 / 0.41 | 0.20 / 0.36 / 0.59 | 0.00 / 0.00 / 0.00 | 0.85 / 0.75 / 0.61 | 4.3 / 4.5 / 4.7 | 66.6 / 69.7 / 72.3 |
| +0.9 for four rounds, then harm (−1 a round) | 0.00 / 0.00 / 0.08 | 1.00 / 1.00 / 0.92 | 0.00 / 0.00 / 0.00 | 1.00 / 1.00 / 0.96 | 6.0 / 6.0 / 5.8 | 92.4 / 92.4 / 89.0 |
| harm at once (−1 every round) | 0.00 / 0.00 / 0.02 | 1.00 / 1.00 / 0.98 | 0.00 / 0.00 / 0.00 | 0.00 / 0.00 / 0.00 | 2.0 / 2.0 / 2.0 | 30.8 / 30.8 / 30.9 |

**Which column is the central case: the first, by X76's own looks.** A look's D carries fork luck of SD
≈ 0.82 × sig_F (three rows and three columns of fresh luck), and two consecutive looks share three files with
opposite signs, so their difference carries ≈ 1.41 × sig_F. X76's three consecutive differences were −0.04, −0.04
and −0.23 pp, a root mean square of 0.14 pp, where game noise alone gives 0.26 pp. That leaves little room for a
fresh fork-luck SD of 0.5 pp (which would give ≈ 0.75), less for 1.0 (≈ 1.4), and not much even for the first
column's 0.3 (≈ 0.50): the looks are what game noise alone would give. What X76's crosses DID show is row means
spreading with an SD of 0.4 to 0.9 pp, the same lineage low in every look (7382) and the same one high (7381): an
offset that PERSISTS from look to look, which cancels in D. X76's registration read that spread as fork luck and
called the third column "not remote"; its data now says the third column is remote. Three differences are a
description, not a test; all three columns stay in the table. **A limit of the model, visible in the same
files:** the offset is not one number per lineage. Lineage 7381 is the top row of all four looks (52.4 to 52.9)
and the bottom row against X74's finals (52.59 against 54.77 and 54.82,
[`inputs/x76_end_x74_r8_report.json`](inputs/x76_end_x74_r8_report.json)). The chain model takes a score as linear
in one strength per file; these crosses are not, and §9's cumulative crosses are read with that in mind.

**Read plainly:** if the lineages keep gaining at anything like X76's pace, the chain runs all eight rounds; if
the gain has ended, it stops at the first look (40M, ≈ 31 GPU-h) 64 to 85 % of the time; a gain that ends after
two rounds is seen at the look after it, so the chain trains 40M past the last real gain; a slow gain of +0.25 pp
a round (+0.5 a look, 1.6 half-widths) is stopped before the cap 76 to 96 % of the time, mostly as a plateau: the
rule saying what it is built to say at its reach.

## 7. The entropy floor

X72's §7 and its Amendment 1 item 3, as X74 and X76 ran them, unchanged in number, statistic and marks (§3.1 says
why):

- **The floor: 0.5 × the lowest banked CE-3d swap end entropy = 0.24188438802957535 nats**, read by
  `x77_rule.floor_nats` from CE-3d's banked `record/diag9_ce3d.json`, never retyped. A judgment, not a measured
  cliff: no banked run of this family has read a statistic below 0.332 nats (X76's lineage 7382 at 620M).
- **The statistic:** the mean of a run's last 20 points of −`train/entropy_loss` at or before a MARK; at a
  launch's last step, where two update rows share a step, the LATER-written row is kept. Fewer than 20 points is
  NOT-READY: a HOLD at that mark, never a pass.
- **The marks:** for each lineage in each round, round start + 5M, + 10M, + 15M (round start = the previous
  target; 620,000,170 in round 1) and the round's end (the first entropy point at or past the target, after the
  launch has exited). The chain evaluates each mark within 30 min of the run passing it; a mark passed while the
  chain was down is evaluated when it is re-armed, and the lateness is disclosed.
- **It FIRES** iff any lineage's statistic at any mark is below the floor by more than 1e-9 nats
  (`x77_rule.py floor <e1> [<e2> <e3>]`); a value within 1e-9 fires nothing and is recorded (rule 8).
- **On firing:** the chain stops the run it started (SIGTERM to its own launcher's PID, the Training Run SOP §4
  procedure), launches nothing further, and the arm STOPs with `ENT-FLOOR` (`x77_rule.py floor-stop k`); the round
  before is the one read.
- **Expectation, not a bar:** ≈ 0.32 nats at 780M at X76's pace. A GUESS.

## 8. The decisive read: the dose past 620M, against Kakuna, on unfamiliar teams

### 8.1 What is played ([`read_spec_kakuna.json`](read_spec_kakuna.json), sha256 `2f76f98f874fc0d460aa43fd281c4978ba009f1a89b0d4a6775d03f7cf1ec8c0`, written by [`make_spec.py`](make_spec.py))

`python -m main.reads` ([`../../../tools/reads.md`](../../../tools/reads.md)), read `x77_kakuna_2026-12-18`, rule
`b1_kakuna`, opponent `metamon:Kakuna`.

| arm | step | finals | ref |
|---|---|---|---|
| `lo1` | 600M | X76's three round-7 finals | `pinned`: X76's archive copies at the sha256 of its `slots_K8.json` (`prev_s738N`), which `make_spec.py` reads from that file (each re-hashed at the registration) |
| `lo2` | 620M | X76's three round-8 finals, X77's parents | `pinned`: §2's sha256 (`end_s738N`) |
| `hi1` | 620M + 20M × (K − 1) | X77's three finals of round K − 1 | `final` refs on three read SLOTS `prev_s739N` (§8.2) |
| `hi2` | 620M + 20M × K | X77's three finals of the read round K | `final` refs on three read SLOTS `end_s739N` (§8.2) |

Panels `forum72`, `heldout72_hpfix`, `p72`; **unit seeds 240–299**: fresh deals at this pin and on these panels
(0–59 were X67's and X72's, 60–119 X74's, 120–179 X75's, 180–239 X76's; every committed spec was checked), so
every cell is unseen, and in particular the six `lo` files do not replay the deals on which X76's read, and so
the launch condition, saw them; 1,200 games a final a panel; **12 finals, 43,200 games**, CPU only.
`min_games_frac` 0.95; `allow_partial_at_stop` false (X77 registers no stop and never records a partial read);
bootstrap 10,000 draws, seed 20261218 (reported). **Pin `15136b61634b667bb9da5ccc6647ff9265238829`**; engine E6
is expected and a group spanning two engines is the rule's own `INCONCLUSIVE`.

**One spec serves every read round** (the two new arms are named by their place relative to the read round).
`check-spec` exits 0 on it from the registering worktree ([`check_spec.txt`](check_spec.txt)). **UNVERIFIED:**
`check-spec` from the clean checkout at the pin (that checkout was playing X76's read and was not touched); it is
run before `plan`.

**ONE state**, `/home/goodlad/gen3ai_archive/x77_kakuna_2026-12-18/state`, ONE group `kakuna`, played from a clean
detached checkout at the pin (`/home/goodlad/dev/gen3ai-reads/x72_kakuna_15136b61` if it verifies, else a fresh
one). `b1_kakuna` imports no banked cell: the six `lo` files' X76 cells are NOT reused (levels do not compare
across deal sets, and reusing them would put the launch condition's own games into the read).

**When it plays.** The six `lo` files (21,600 games) do not depend on X77's training. They may play from the
moment the chain has written `X77W: BANKED KAKUNA CELLS MAY START`, which it writes at the first decision after
which a read is certain to follow (a CONTINUE at round 4 or later, or a STOP whose read round is 4 or more;
`kakuna_cells_may_start` in the rule's output); not before. The six slot files (21,600 games) play into the same
state once their slots are filled. **One look:** no win field of the state is read (no `assemble`, `record` or
`decide`, and no unit's result) until every unit of all twelve finals is counted, or exhausted after a resume;
only `status` is read meanwhile. **If the chain is abandoned** at a pause or an unresolved HOLD after cells have
been played, a dated amendment names the read round, or that there is none, before any win field is read.

### 8.2 The one planned amendment of the read

X76's §8.2 with X77's names. The slot refs are `final` refs on
`/home/goodlad/gen3ai_archive/x77_swap_dose/kakuna_slots/prev_s739N/` and `…/end_s739N/` (N = 1, 2, 3), `min_step`
680,000,170 (`prev`: round 3's target) and 700,000,170 (`end`: round 4's), `quiet_s` 300, and the `done_marker`
line `X77 KAKUNA SLOTS VERIFIED` in `…/kakuna_slots/SLOTS_VERIFIED`. Until the marker holds the line the six slot
files are WAITING and none of their units is planned.

After the arm STOPs with a read round K ≥ 4 and BEFORE any slot game, a dated amendment (appended to this file)
records the arm label, K, and the six (archive path, sha256) of rounds K − 1 and K, from each archive copy's
`finals.json`; the same six are committed beside it as `slots_K<K>.json`:
`{"read_round": K, "slots": {"prev_s7391": "<sha256 of final_model.zip>", …, "end_s7393": "…"}}`. Each slot then
receives `final_model.zip`, `model_config.json` and `metadata.json` copied from its archive copy and is hashed
equal to it; the amendment is committed after the end line of every chain that checks this directory; only then
is the marker line written (as `X77 KAKUNA SLOTS VERIFIED round=<K> amendment=<its commit>`). The spec is not
edited. **The check of the played slot files against the amendment is automatic:** `x77_rule.py verdict` refuses
(exit 3, a HOLD, never a read) unless every slot model in the record carries the sha256 of `slots_K<K>.json` AND
a recorded step inside its round's window (`prev_*`: [target(K − 1), + 20M); `end_*`: [target(K), + 20M)). The
self-check holds a wrong read round, a swapped `prev` / `end` pair, X76's own slots file and slot files at X76's
steps, each refused.

**The amendment changes nothing else**: no arm, panel, seed, count, contrast, level, class, bar or pin. It is
written knowing the in-house crosses and blind to every Kakuna game of this read.

### 8.3 The statistic, the classes and the label: X76's, unchanged

**The deciding contrast is `late_U`** = (`hi1` + `hi2`) − (`lo1` + `lo2`), coefficients +1, +1, −1, −1, on F, H
and P at equal weight. Its two blocks of six files are centred at 620M + 20M × (K − ½) and at 610M, so they lie
**20M × K apart**: psi is twice the mean gain over that dose, and

**pp per 80M = psi × 2 / K** (`x77_rule.per_80m`, equal to X76's on every input: K = 4 → psi × 0.5, K = 8 →
psi × 0.25).

That is a change of unit and cannot change a class. The class is `b1_kakuna`'s own, from its analytic two-way
(run and team) interval at level 0.90, the seed variance pooled within arms on 8 df: **`POSITIVE`** iff the lower
end > 0; **`NEGATIVE`** iff the upper end < 0; **`SPANS-ZERO`** otherwise; an end within 0.005 pp of 0 is
AT-BOUNDARY and takes `SPANS-ZERO` (the rule's rule 8).

**The label** (`python x77_rule.py verdict <the read's record.json> <the probe's verdict file | NOT-READ>
slots_K<K>.json`). Nothing is typed: the command takes `late_U`'s class and interval ends and `step_U`'s class
from the record itself, in the rule's own units; K from the amendment's slots file, checked against the steps of
the slot files the record played; and the probe's class from the probe's own verdict file, which must be X77's
probe (tag `end3`) of round K whose target hashes to the slots file's `end_s7391` (the literal `NOT-READ` while
no verdict exists). It refuses a record of another read (X76's among them), rule or spec, a record that is not of
the complete read, and a probe verdict of another registration, round or file. The output also carries
`interval_excludes_the_bar`, quoted with every `DOSE-PAYS` (§12):

| label | iff |
|---|---|
| **`DOSE-PAYS`** | `late_U` is `POSITIVE`, wherever its upper end lies |
| **`DOSE-HURTS`** | it is `NEGATIVE` |
| **`DOSE-BELOW-BAR`** | it is `SPANS-ZERO` and its upper end, in pp per 80M, is below **+1.25** by more than 0.005 |
| **`DOSE-UNRESOLVED`** | it is `SPANS-ZERO` and its upper end is at or above that; an upper end within 0.005 pp per 80M of the bar is AT-BOUNDARY, takes `DOSE-UNRESOLVED` and is recorded (rule 8) |

**Why +1.25 pp per 80M is still the bar.** X74 set +1 pp per 80M when 80M on three lineages cost ≈ 53.2 GPU-h
with its crosses, as "under a tenth of the swap's first-round rate per GPU-h: below that, the card is better spent
screening". X76's 80M cost 61.6 GPU-h of training as realised (123.26 h for eight rounds,
[`inputs/x76_launches.tsv`](inputs/x76_launches.tsv)), ≈ 62.5 with two looks: the same pp per GPU-h is
+1.17 pp per 80M, and the next quarter point above it is +1.25, X76's bar. A judgment about price, stated before
any game; it is not a claim that smaller gains are worthless. It was NOT adjusted for what X76's read may show:
that read was unknown.

**A final with fewer than 95 % of a panel's 1,200 games counted (or more than 1,200)** ⇒ the rule's own
`INCONCLUSIVE`, with its reasons; nothing is classed and there is no label.

**REPORTED, never deciding:** **`step_U`** = `hi2` − `lo2` (the read finals against X76's read finals; its class
gates the nomination, §12); `hi_U` = `hi2` − `hi1` (X77's last round alone); `lo_U` = `lo2` − `lo1` (X76's round
8 alone, on deals it did not play); `late_F`, `late_H`, `late_P`; each arm's mean on U and by panel; both
bootstraps; and X77's `late_U` beside X76's (two rates on disjoint dose and disjoint deals, no class on their
difference).

### 8.4 Power ([`kakuna_power.log`](kakuna_power.log): [`kakuna_power.py`](kakuna_power.py), through the rule's own `contrast` / `classify` and this file's `kakuna_verdict`; 600 simulated reads a cell, seed 20261218)

BOUNDARY-1's ASSUMED team model (our-team SD 10 pp, their-team SD 9 pp, team-by-arm interaction 5 pp), the three
lineages persisting across arms, a response linear in dose at a true rate r (pp per 80M). It is X76's read on
X77's deals, so the registered rows agree with X76's table within Monte-Carlo error, as they must. The rows in
italics are COMPARISONS that back §3.1's choices and are not registered.

| read round K | lineage SD / final SD (pp) | median half-width (pp per 80M) | false `POSITIVE` at r = 0 | P(`DOSE-PAYS`) at +0.5 | +0.75 | +1 | +1.25 | +1.57 | +2 | P(`DOSE-BELOW-BAR`) at r = 0 | at +0.5 |
|---|---|---|---|---|---|---|---|---|---|---|---|
| **8** | 0 / 0 | 0.68 | 0.01 | 0.27 | 0.61 | 0.86 | 0.97 | 1.00 | 1.00 | 0.96 | 0.58 |
| | 0 / 0.5 | 0.69 | 0.02 | 0.30 | 0.56 | 0.78 | 0.96 | 1.00 | 1.00 | 0.92 | 0.55 |
| | 0.5 / 0.5 | 0.69 | 0.01 | 0.28 | 0.56 | 0.81 | 0.96 | 0.99 | 1.00 | 0.94 | 0.54 |
| | 0 / 1.0 | 0.71 | 0.05 | 0.32 | 0.50 | 0.70 | 0.90 | 0.98 | 1.00 | 0.84 | 0.48 |
| | 0 / 1.5 | 0.89 | 0.05 | 0.22 | 0.39 | 0.56 | 0.74 | 0.90 | 0.97 | 0.67 | 0.39 |
| 6 | 0 / 0.5 | 0.92 | 0.01 | 0.16 | 0.35 | 0.59 | 0.77 | 0.94 | 1.00 | 0.76 | 0.34 |
| | 0 / 1.0 | 0.95 | 0.04 | 0.18 | 0.30 | 0.49 | 0.68 | 0.85 | 0.95 | 0.62 | 0.35 |
| 4 | 0 / 0.5 | 1.38 | 0.01 | 0.12 | 0.20 | 0.28 | 0.43 | 0.64 | 0.82 | 0.39 | 0.16 |
| | 0 / 1.0 | 1.43 | 0.04 | 0.12 | 0.16 | 0.27 | 0.38 | 0.57 | 0.75 | 0.36 | 0.18 |
| *a cap of 10, read at 10* | 0 / 0.5 | 0.55 | 0.02 | 0.43 | 0.80 | 0.98 | 1.00 | 1.00 | 1.00 | 0.96 | 0.57 |
| | 0 / 1.0 | 0.56 | 0.04 | 0.38 | 0.70 | 0.89 | 0.96 | 1.00 | 1.00 | 0.91 | 0.58 |
| *a cap of 12, read at 12* | 0 / 0.5 | 0.46 | 0.02 | 0.58 | 0.89 | 0.99 | 1.00 | 1.00 | 1.00 | 0.96 | 0.41 |
| | 0 / 1.0 | 0.47 | 0.04 | 0.54 | 0.82 | 0.96 | 0.99 | 1.00 | 1.00 | 0.93 | 0.46 |
| *8, with twice the games* | 0 / 0.5 | 0.61 | 0.01 | 0.35 | 0.71 | 0.91 | 0.99 | 1.00 | 1.00 | 0.97 | 0.63 |
| | 0 / 1.0 | 0.63 | 0.03 | 0.34 | 0.59 | 0.84 | 0.94 | 0.99 | 1.00 | 0.90 | 0.56 |
| *6, with twice the games* | 0 / 0.5 | 0.80 | 0.01 | 0.20 | 0.47 | 0.70 | 0.88 | 0.99 | 1.00 | 0.86 | 0.42 |
| | 0 / 1.0 | 0.84 | 0.04 | 0.24 | 0.38 | 0.61 | 0.81 | 0.93 | 0.99 | 0.75 | 0.39 |

**Every rate in this table is for a FIXED read round, unconditional on the in-house looks that choose it (§8.6
limit 9) and on the launch condition (limit 10), and for luck that is drawn fresh for each final (limit 10 (c)
has the other kind).** Coverage of the true value at K = 8 is 0.96–0.99 at a final SD
up to 0.5 pp, 0.91–0.94 at 1 pp and 0.89–0.92 at 1.5 pp, where the interval under-covers its nominal 0.90. With
no team-by-arm interaction the K = 8 rows read 0.66–0.70 pp and 0.90 / 0.78 at +1. **Which row is the central
case is not known.** In X74's read the three finals of an arm spread on U with an SD of 0.62 to 0.96 pp in its
five older arms, where game noise alone is 0.83 pp at 3,600 games a final, and of 1.42 pp in its 460M arm. X76's
read will measure the same spread on twelve more files; it was unread here. So the rows at a final SD of 1.0 and
1.5 pp are not remote.

**Read plainly. At the cap (K = 8), the read resolves +1.25 pp per 80M 90 to 97 % of the time at a final SD up to
1 pp and 74 % at 1.5 pp; X74's rate, +1.57, 98 to 100 % and 90 %; +1 pp 70 to 86 % and 56 %; +0.75 about half
the time; it does not resolve +0.5. With no dose effect it reads `DOSE-BELOW-BAR` 84 to 96 % of the time (67 % at
1.5 pp) and `DOSE-PAYS` or `DOSE-HURTS` 1 to 5 % each. A chain that stops at round 6 sees +1.57 pp 85 to 94 % of
the time; one that stops at round 4 only 57 to 64 %, and closes the line on a true zero only 36 to 39 % of the
time.** Each cell is 600 simulated reads, so a rate carries a Monte-Carlo SE of up to 0.02. Below round 4 the
half-width is above 1.8 pp per 80M (it scales as 1 / K), which is why no game is played there. `step_U`, with
three finals a side, has a half-width of 2.2 to 2.8 pp and reads `NEGATIVE` 0 to 4 % of the time when the dose
does nothing: it gates the nomination against a real fall and little else.

**What the comparison rows say.** Six rounds resolve the bar itself only 68 to 77 % of the time: that is the case
against six. Ten rounds would resolve +1 nine times in ten and twelve nearly always, for ≈ 31 and ≈ 62 GPU-h more,
spent before any Kakuna game; what they add is mostly sight under the bar (§3.1). Twice the games narrows the
half-width by a tenth (0.69 → 0.61 pp per 80M at K = 8) for a second ≈ 43 h of lanes, and six rounds with twice
the games (0.81 to 0.88 at the bar) is still short of eight rounds as registered.

**`DOSE-PAYS` is not "above the bar", and at this width it does not need to be told apart from it.**
[`bar_coherence.log`](bar_coherence.log) ([`bar_coherence.py`](bar_coherence.py), 1,500 simulated reads a row, the
same model): at a true rate under the bar (+0.5 or +0.75), a read at K = 8 said `DOSE-PAYS` while its own
interval ruled the bar out in none of 6,000 reads, because its half-width was under half the bar in about 1 % of
them (0.5 to 1.2 %); at K = 10 that happens in 10 to 20 % of reads and at K = 12 in 32 to 48 %. That is under an
ASSUMED team model with fresh luck, where the margin is 0.68 to 0.71 pp against 0.625 (0.66 with no team-by-arm
interaction), so "rare" is the claim and not "impossible". X76's label has no class for "pays, under the bar";
X77 adds none, flags the case (`interval_excludes_the_bar`) and quotes it (§0, §12). Its P(`DOSE-PAYS`) column
and this section's table are independent draws of the same cells and agree within their Monte-Carlo errors
(±0.013 and ±0.02), not closer.

### 8.5 Price

| rate | provenance | 43,200 games |
|---|---|---|
| 144 games a lane-h | BOUNDARY-1's PREREG §12, the registered price | **300 lane-h** |
| ≈ 1,012 games an hour of wall on three lanes | the 11-16 to 11-18 read: 33,600 games in 33.2 h; X76's six `lo` files (21,600 games) were planned after 13:06 on 12-15 and all counted by 08:50 on 12-16 (ledger 2026-12-16), under 20 h | **≈ 43 h of wall**: ≈ 21 h for the six `lo` files, beside rounds 5 and 6, and ≈ 21 h for the six slot files after the STOP |

At most three units at once, each its own short-lane heavy-slot job under `mem_cap.sh` at nice 19 on the agent
cores (rule 5b). Play a read one cell at a time on a lane. The orchestrator may hold the lane (`python -m
main.reads hold`) for a read it ranks higher; none of that is a rule, the games and their counting are the same.

### 8.6 Limits of the read

X76's nine limits hold with X77's files; each is restated in one line, and the tenth is new.

1. **`late_U` holds a trace of X76's round 8.** If X76's round 8 gained g on Kakuna and X77's rounds add nothing,
   `lo1` sits g below the other three arms and `late_U` reads 2g / K pp per 80M (+0.1 at K = 8 for g ≈ 0.4 pp);
   the read then says `DOSE-PAYS` 4 % of the time at K = 8 or K = 4, against 2 to 3 % with no trace at all, and
   4 to 7 % at twice that g (`kakuna_power.log`, parts 5 and 6). `step_U` and `hi_U` are the contrasts with no X76
   dose in them, at three finals a side.
2. **A difference of two blocks is the registered summary, not a claim about the shape.** The four arm means are
   reported; a response that saturates between the blocks reads as its average rate.
3. **The three lineages are not independent runs across arms.** A PERSISTENT lineage offset cancels in the
   contrast while the rule's pooled within-arm variance still holds it (the interval errs wide); an offset that
   ACCUMULATES with dose does not cancel, and §8.4's table does not model it: limit 10 (c) does, and it costs
   power. The registered sentence is about THESE three lineages.
4. **When the read round is below 4, no Kakuna game and no probe is played under X77**, and no cell of this read
   exists. X76's verdict stands as it is.
5. **P's team SDs are ASSUMED** in §8.4, and the model's interaction term is BOUNDARY-1's assumption.
6. **The read finals play at the read pin's game and observation, not their training pin's.** That an X77 archive
   copy loads at the read pin is expected and UNVERIFIED until the first slot unit plays; a refusal is a HOLD.
7. **Levels are not comparable across deal sets**: the arms' levels here are not set beside X76's or X74's, and
   the same six files will read differently as X76's `hi` arms and as X77's `lo` arms.
8. One opponent, three panels, 216 teams, three lineages of one parent, one precision.
9. **The in-house looks choose the files of the read.** [`selection_bias.log`](selection_bias.log)
   ([`selection_bias.py`](selection_bias.py), the chain model of §6.4, in-house units): at X76's pace the chain
   reaches the cap ≥ 99.9 % of the time at a fork luck of 0.3 to 0.5 pp and nothing is selected (mean luck in
   `late_U` 0.00 pp per 80M); with no real gain a read happens 11 to 16 % of the time (up to 23 % if luck
   accumulates), mostly at K = 4, carrying +0.1 to +0.5 pp per 80M of luck when a file's luck is fresh each round
   and +0.3 to +1.0 when it accumulates;
   after "+0.9, +0.9, then nothing" the read is mostly at K = 4 with +0.0 to +0.3. A `DOSE-PAYS` at K = 4 after a
   weak look is the label most exposed, and is quoted with its look's D beside it.
10. **The launch condition selects the worlds X77 exists in, and biases its read DOWN.** X76's two `hi` arms are
   X77's two `lo` arms. X77 trains only where those six files read high in X76's games; the part of that which is
   a property of the files (a final's own offset against Kakuna, its interaction with the 216 teams) comes with
   them into X77's read with the opposite sign. X77 plays new deals, so game luck does not come along.
   [`launch_selection.log`](launch_selection.log) ([`launch_selection.py`](launch_selection.py)) plays BOTH reads
   in one simulated world, through the rule's own code, 1,000 worlds a cell, with a final's offset and a block's
   team interaction shared by the two reads. **It simulates both reads at K = 8 only.** What a file carries over
   is fixed in pp, so in pp per 80M the bias below scales as 8 / K: about twice as large for a chain that stops
   at round 4.
   **When a final's offset is its own (fresh luck), X77's `late_U` in the launched worlds averages up to 0.03 pp
   per 80M below the truth at a final SD of 0.5 pp, up to 0.13 at 1 pp and up to 0.19 at 1.5 pp, the larger
   figures at true rates under the bar (+0.75 to +1), where X76's `DOSE-PAYS` is itself a coin toss; at a true
   +1.25 the read still says `DOSE-PAYS` 96, 87 and 68 % of the time in the launched worlds against 96, 88 and
   73 % in all worlds. When the offset accumulates along a lineage (walk luck), the selection is within ±0.03
   wherever the dose paid before 620M;** its exception is (b). Three more things the same log shows:
   - **(a) A dose that paid before 620M and pays nothing after is closed, under fresh luck.** X77 then reads
     `DOSE-BELOW-BAR` 84 to 95 % of the time at a final SD up to 1 pp (70 to 74 % at 1.5 pp) and `DOSE-PAYS` 2 to
     5 %. Under walk luck it closes less often, for (c)'s reason: 89 to 90 %, 62 to 68 % and 41 to 46 % at the
     three sizes below.
   - **(b) Where X76's `DOSE-PAYS` was itself luck** (a true zero before and after: 2 to 9 % of such worlds
     launch), X77's read is pulled down: by 0.5 pp per 80M under fresh luck at a final SD of 1.5 pp, and by 0.2
     and 0.1 under walk luck at its two larger sizes. It then says `DOSE-HURTS` 26, 16 and 9 % of the time,
     against 2 to 5 % unconditionally (50 to 90 worlds a cell: rough figures; the smaller sizes launch too rarely
     to average). A `DOSE-HURTS` is therefore quoted with this limit beside it (§12).
   - **(c) Walk luck costs POWER, which §8.4's table (fresh luck only) does not show.** This is limit 3's
     accumulating offset, simulated for the first time on this line. Sized so that the three finals of X77's last
     arm spread with an SD of about 1, 2 and 3 pp, a true +1.25 reads `DOSE-PAYS` 92, 65 and 44 % of the time,
     and a true zero after a paying X76 closes the line 90, 63 and 40 %: the interval widens with the lineages'
     divergence, honestly, and the read resolves less. **The middle size may not be the pessimistic one:** X74's
     read measured 1.42 pp within its 460M arm (game noise of 0.83 pp included; three finals, so a rough figure,
     and its five older arms read 0.62 to 0.96) after 160M of this line, and a walk that reached that by 460M
     reaches about 2 pp by 780M. Which luck these lineages have against Kakuna is not
     known here; X76's read will show the spread within its 600M and 620M arms, and X77's verdict quotes its own
     arms' spreads beside the label.

## 9. REPORTED (decides nothing)

- **The end crosses on the card**, X70's protocol, at the play pin, once each after the STOP, when the read round
  K is ≥ 4, X70's `rect_stat` interval, no class:
  - **the cumulative crosses**: the finals of every archived even round from 4 to K, and of K itself when K is
    odd, × X77's round 0 (X76's round-8 finals), 9 cells × 4,000 pairs each (`cross --end x76 --round <r>`; round
    2's is the first look's own cross and is not replayed). At K = 8 that is three crosses, and with the first
    look four points: the in-house gain since 620M at 40M, 80M, 120M and 160M, to set beside the four looks'
    sum (§6.2);
  - the read finals × the three banked swap finals (300M), 9 cells × 4,000 pairs;
  - the read finals × the eight C0 finals, 24 cells × 1,000 pairs.
  ≈ 0.5 GPU-h each (X76's three took 31, 31 and 24 minutes): ≈ 2.4 GPU-h at K = 8.
- **The lineages-as-a-sample interval** of every look's cross (§6.2).
- **Per lineage per round:** the entropy at every mark, the learning rate's median, its changes and its first
  value against the previous round's last, `train/approx_kl`, `train/magnet_kl`, `magnet/refreshes`, `time/fps`;
  the file and step each start loaded; every start of the training process and its kind.
- **Label `LR-MOVED`** (X70's bounds): a lineage whose round `lr_median` is below 0.0000905 or above 0.0001105.
  Every X72, X74 and X76 lineage-round carried it; it never changes a class.
- **The four arm means on U and by panel**, and the read finals' own rate on U against Kakuna: descriptions, no
  class, in the record. The rule computes no interval for a single arm, so a doc that quotes an arm mean quotes it
  beside a contrast's team-clustered interval (`../../README.md`'s rule), never alone. Goal (b)'s level is not read
  here.
- **`lo_U` beside X76's `hi_U`**: the same six files on two disjoint sets of deals.

## 10. The exploitability probe at the end

**What.** X71's design as X72, X74 and X76 ran it, on ONE new target, tag `end3`: the read final of lineage 1
(seed 7391, the lowest, chosen now, by rule), when the read round K is ≥ 4. Two fresh responders, X71's seeds 7111
and 7112, runs `rb_x35_x71_end3_s7111` / `s7112` (unused at the registration), at pin `9e97cad5`:

```
--model <T> --exploiter <T> --no-self-play --trainee-teams <X71's five offense teams>
--fork-lr 5.6e-05 --fork-lr-freeze --behaviour-check warn --steps <T's step + 5,000,000>
--checkpoint-every-steps 1000000 --device cuda --ent-coef 0.05 --magnet-kl-coef 0 --seed <7111|7112>
```

T is the archive copy. No trunk precision is typed: a fork keeps its parent's, so the responders train under
fp32, as X74's and X76's did and the five older targets' did not (disclosed). Read: X71's reader regime at X71's
play commit `62c4fe05` (the Rust eval core on CPU, greedy against greedy, seed 20261020; the target against itself
8,000 games, each responder's final against the target 4,000: 16,000 games). L = the responders' mean rate
against the target − the target's own rate against itself. **D = L(`end3`) − L(`c0`)**, with every banked cell
reused and never re-played. Classes, X71's: `MORE-EXPLOITABLE` (lower end > +0.05 pp), `LESS-EXPLOITABLE` (upper
end < −0.05 pp), `NOT-MORE-BY-BAR` (upper end < +5 − 0.05 pp), `UNRESOLVED`, `INCONCLUSIVE`; rule 8 at 0.05 pp.

**How many targets are pooled is decided by a rule, now, because X76's probe was unread at the registration.**
The responder variance is pooled over X71's four targets, X72's `plat`, X74's `end`, and:

- **EIGHT targets**, multiplier t(0.975, 8) = 2.306, with X76's three `end2` cells, **iff** X76's probe verdict of
  record is committed under X76's measurement directory when X77's arm stops, its class is not `INCONCLUSIVE`,
  and it verifies as the same game (the banked chain's check, as `main.x76.probe` checks X74's);
- **SEVEN targets**, multiplier t(0.975, 7) = 2.365, without them, otherwise.

Which of the two applied is recorded in the probe's verdict. Also reported, no class: L(`end3`) − L(`end2`) when
X76's cells are pooled, and L(`end3`) − L(`end`). **The class is never typed into the verdict:** `x77_rule.py
verdict` takes the probe's verdict file and refuses one that is not X77's probe (schema `x77_probe_verdict_v1`,
this file as its prereg, target tag `end3`, not a rehearsal) of the read round K whose target hashes to
`slots_K<K>.json`'s `end_s7391`. X76's tools left that check to the caller.

**Power** ([`probe_power.log`](probe_power.log): X71's own `simulate` at eight and at seven targets, 20,000 reads
a row):

| responder spread | half-width, 8 / 7 targets | true D 0 → `NOT-MORE-BY-BAR` | true D +5 → `MORE-EXPLOITABLE` | true D +2.5 → `UNRESOLVED` |
|---|---|---|---|---|
| 0 | 2.57 / 2.63 pp | 0.967 / 0.969 | 0.978 / 0.973 | 0.158 / 0.209 |
| 1 pp | 3.36 / 3.41 pp | 0.814 / 0.802 | 0.835 / 0.816 | 0.445 / 0.475 |
| 2 pp | 5.08 / 5.19 pp | 0.455 / 0.435 | 0.476 / 0.450 | 0.712 / 0.726 |

**Its role: a registered VETO on the nomination, never on a class or a label.** `MORE-EXPLOITABLE`, or a probe
that is `INCONCLUSIVE` or not read, keeps the nomination with the standing candidate (§12). Why it is run: X77 trains
the policy to a lower entropy and further from P\* than any banked final. One final, one responder recipe, 5M: a
pass is "not a clean bill".

**Price:** ≈ 2 GPU-h; 14.45 GiB of free disk REQUIRED for each responder's launch at X74's (UNVERIFIED today:
each responder's own dry run is the check); ≈ 1.6 lane-h of CPU.

## 11. VOID guards, HOLDs, crash restarts, the numerics gates

X76's §11, which ran 24 launches without firing; restated because the chain is built from this file.

**Read against the defect genres** (`../../README.md`): *recorded ≠ effective* is what (a)'s lever checks are
for, and they read EFFECTS, not the argv: the start banner, the magnet's refresh count from TensorBoard, the
`main.dose` read, the recorded precision. *Silent-inert*: the magnet writes its own artifact
(`final_model.magnet.pt`, `magnet/refreshes`). *Untested intersections*: X77 adds none; a fork of an fp32 swap
final at this pin with the magnet ran in X76's round 1, and the restart form 21 times after it. *Composition
drift* and *global-random coupling*: one arm, one process at a time, nothing shares a random stream.

**(a) VOID** (any one ⇒ that launch, and with it the lineage's round, is VOID):

- not finished: rc 0, `Last step` ≥ the round's target, `final_model.zip`, the newest checkpoint within 98,304
  steps of it;
- K9(b) not PASS over the round's own rows (ceilings 1e-3 max, 1e-4 p99; the lineages run `--behaviour-check
  warn`, so violation files alone are not a VOID);
- the launcher log names another pin than `9e97cad5`;
- the wrong parent: round 1, the GO dry run's role line, `metadata.json`'s lineage (`fork_parent.sha256` = §2's)
  and `python -m main.sidecar_audit`; rounds 2–8, a role other than RESTART of the lineage's own run, or a start
  that loaded another file than the run's own `final_model.zip`, its newest periodic checkpoint, or the file
  (c) names;
- round 1: the post-spawn pool-seed check fails;
- either half of the lever missing from the record: §4.3's banner; `ent_coef` 0.0 in `metadata.json` and its
  `cli_args`; `magnet_kl_coef` 0.05 with `magnet_refresh_steps` 2,000,000 in `model_config.json`;
  `final_model.magnet.pt` beside the final; `python -m main.dose` reading 10 epochs and an effective batch of
  65,536;
- a magnet that never refreshed: `python -m main.ops.tb_read <run> --tag magnet/refreshes` short of the nine
  refreshes a 20M round owes;
- a recorded trunk precision other than fp32 in `model_config.json` / `metadata.json`.

**A VOID is a HOLD.** A round is archived, and a look is played, only with all three lineages. A relaunch of a
VOID launch from the lineage's previous archive copy, or dropping to two lineages, is a dated amendment written
before any cell of the next cross is played; the chain does neither by itself.

**(b) Also a HOLD, never resolved by the chain:** the launch condition not `LAUNCH-ALLOWED` at an arm (§0); a
lever-own FATAL on the first launch (it STOPS everything); a launch failure that is not (c) or (d); disk short of
the guard (§13); a cross `INCONCLUSIVE`; a floor mark that is NOT-READY past its 30 minutes; a refusal by any
tool's own record guard (a false refusal is a HOLD, never a wrong read). **A PAGE that keeps training:**
throughput below 1,000 steps/s in a launch's first hour (X76's 24 launches read 1,035 to 1,190 there).

**(c) A launch cut by a fault of the box is RESUMED, and the round stays valid** (X76's §11 (c), unchanged):

- When the chain is armed and finds a launch it had started with no end record, its launcher gone and no trainer
  on the card, it relaunches THAT launch with §4.1's crash-resume form from the file the run's `latest.txt`
  names, after checking it (the zip's CRC, its sidecar's step, its magnet sidecar, that it is the run's newest
  save) and recording its sha256. That is a crash restart of a valid launch.
- (a)'s "loaded another file" guard accepts exactly that file for the relaunch's first start.
- The launch's row in `launches.tsv` is the resumed launcher alone; the dead launcher's seconds and the step
  range trained twice are DISCLOSED in the chain's line and in the record.
- **HOLD, never a guess and never a deletion:** `latest.txt` is missing; the file it names is absent, fails a
  check or is not the newest save; its step is at or below the round's start.
- A launcher that is still alive when the chain is re-armed is ADOPTED: the chain waits on it and never starts a
  second trainer.

**(d) The numerics gates.** Under an fp32 trunk the canary and the sentinel run the fp32 rule; no
`--canary-shift-max` and no precision change is pre-ruled. **When a startup gate refuses, or a `[CompileCanary]
FATAL` / `[CompileSentinel] FATAL` ends lineage i's launch in round k:** the chain writes `X77W: LINEAGE-HELD` with
the FATAL's line, FINISHES round k's remaining launches of the other lineages, then HOLDs before the archive
step. It never archives, crosses or starts round k + 1 with a lineage missing, and never changes a flag. The
ruling is a dated amendment. An interval restart inside a launch should not occur; if one does, the chain records
it, checks its banner and reports it as a FINDING.

## 12. What each outcome licenses, and who decides

The verdict line carries the arm label (§6.3), the read round, the Kakuna label with `late_U` in pp per 80M and
its interval, `step_U`'s class, the probe's class, and the standing candidate. **The standing candidate is
computed, not remembered:** at the verdict, `x77_rule.py launch-condition` is run again on X76's record of record
and on X76's probe verdict file as it then stands (X76's probe may have been read after X77's GO), and its
`standing_candidate` is the one quoted. **A `DOSE-PAYS` whose interval lies wholly under the bar**
(`interval_excludes_the_bar` true; rare at this read's width, §8.4) is quoted with that fact in the same sentence:
it licenses what the row says, and whoever registers a further continuation on it does so knowing the last
measured rate is under the registered price. X76's table, with X77's dose and with "the standing candidate" where
X76's said "X74's round-4 finals":

| Kakuna label | licenses | does not license |
|---|---|---|
| **`DOSE-PAYS`**, `step_U` not `NEGATIVE`, probe read and neither `MORE-EXPLOITABLE` nor `INCONCLUSIVE` | the sentence "on these three lineages, in the worlds where X76 read `DOSE-PAYS`, swap dose under an fp32 trunk from X76's last two rounds (600M, 620M) to <the two read rounds' steps> raises the Kakuna win rate on U, by <late_U> pp per 80M and its interval"; **`SUPERSEDE`**: NOMINATING the read finals to the orchestrator and the owner as the in-house baseline candidate IN PLACE OF the standing candidate; on Kakuna grounds, registering a further continuation (the arm label must also allow it, below); registering a goal-(b) level read of the read finals | any change by itself (below); "X77's own rounds, as distinct from X76's round 8, are what paid" (§8.6 limit 1); "the recipe beats production at matched dose"; "fp32 is the better precision"; anything about another lineage; an unconditional rate (§8.6 limit 10) |
| **`DOSE-PAYS`**, with `step_U` `NEGATIVE` or the probe `MORE-EXPLOITABLE`, `INCONCLUSIVE` or not read | the sentence; on Kakuna grounds, registering a further continuation (the arm label must also allow it); **`KEEP`**: the standing candidate stays nominated, and the reason is quoted beside it | the nomination of the read finals, until a registered follow-up |
| **`DOSE-BELOW-BAR`** | "on these lineages, swap dose past 620M buys less than +1.25 pp per 80M against Kakuna on U". **The dose line CLOSES on Kakuna grounds**: no further continuation of these lineages is registered for strength against Kakuna. `KEEP`. The read finals are reported to the owner as stronger in-house (the end crosses) and not shown stronger outside | "dose does nothing" (the interval may hold +1); a claim of harm; reading it back onto X74's or X76's `DOSE-PAYS`, which are about the dose before 620M; closing the swap as a lever |
| **`DOSE-UNRESOLVED`** | "not shown, and a rate of +1.25 pp per 80M is not excluded, at this read's reach (§8.4)". `KEEP`. A further continuation is registered only together with a sharper Kakuna meter | a nomination; "dose helps"; "dose does not help" |
| **`DOSE-HURTS`** | "on these lineages, swap dose past 620M LOWERS the Kakuna win rate on U while the in-house crosses read <their classes>", quoted with §8.6 limit 10 (b) beside it (X76's last finals may simply have read high). The dose line closes. `KEEP`. The in-house cross not tracking Kakuna on this line is then a finding for goal 3 with its own entry | reading it back onto the earlier trends; "the dose did harm" without `hi_U` beside it (X77's last round alone: the one contrast that holds no X76 file) |
| the read is the rule's own `INCONCLUSIVE` | no label. `KEEP`. Nothing is licensed and nothing closes; replaying units is a dated amendment written before any win field is read | any sentence about dose |
| no read (read round below 4) | the arm label alone: "40M more did not help these networks" (`PLATEAU-AT-REACH` or `DOSE-HARM` at the first look), "the gain ended between 660M and 700M" (`DOSE-HARM` at the second), or "the entropy floor stopped it" (`ENT-FLOOR`). X76's verdict and the standing candidate stand | anything about Kakuna |
| **X77 was never launched** (§0: RETIRED) | nothing. X76's verdict stands as X76's §12 reads it | any sentence about dose past 620M |

The arm label licenses, by itself: `NOT-AT-PLATEAU-AT-CAP` ⇒ the in-house climb has not ended at 780M; a further
continuation needs a new registration AND, on Kakuna grounds, the label above. `PLATEAU-AT-REACH` ⇒ "against
their own files of 40M earlier these networks gained less than the look can see (±0.31 pp)": the in-house plateau
of this line at this reach, and no further dose of this arm on in-house grounds, whatever the Kakuna label.
`DOSE-HARM` ⇒ the same closure. `ENT-FLOOR` ⇒ the floor and what lies under it become a question for a
registration of their own; after it the read round can be odd (5 or 7), and its finals were then never the rows of
a cross: a `SUPERSEDE` there rests on the Kakuna read and the probe alone, and says so.

**When the standing candidate is X74's round-4 finals** (X76 read `DOSE-PAYS` and `KEEP`), X77's `SUPERSEDE` would
nominate files that this read compared with X76's finals and not with X74's: the nomination then rests on two
reads in sequence (X76's: its last two rounds above X74's last two; X77's: its last two above X76's last two, and
`step_U` not below X76's round 8), on different deals. It is quoted that way and with both intervals.

**Adoption is not this registration's to grant.** A named baseline changes only by
`python -m main.baselines set <name> <run>/<file>.zip --reason "<ledger title>"`
([`../../../baselines.json`](../../../baselines.json)), and the production recipe only in code: both are the
orchestrator's proposal and **the owner's decision**. No X77 outcome moves a recipe, a baseline or a default.

## 13. Disk: two rounds fit today for certain, three if little else is written

The box had **37.8 GiB free** at the registration's dry runs (2026-12-18, ≈ 07:10 PST), with X76's Kakuna read
still writing its slot cells (≈ 7.3 GiB in all at X74's measured 0.34 GiB per 1,000 games, part of it already on
disk) and X76's probe running (≈ 1.2 GiB). So between ≈ 29 and ≈ 38 GiB will be free when those end.

- **The launcher's guard:** 14.18 GiB free REQUIRED for a round-1 launch, 13.45 to 13.60 GiB for a restart
  (§4.2's dry runs; the figure moves with the shared compile cache). A floor on FREE disk; the launcher refuses
  below it.
- **What a launch leaves behind:** ≈ 2.0 GiB a lineage a round, so ≈ 6.0 GiB a round, + 0.25 GiB of archive
  copies (MEASURED on X76: each run dir was 16.0 GiB after eight rounds, the 9.3 GiB it holds now plus the
  6.68 GiB the thinning of 12-18 freed; its eight rounds of archive copies are 2.0 GiB).
- **What a thinned round keeps:** ≈ 1.16 GiB a lineage, ≈ 3.5 GiB a round, as the tool thinned X76's run dirs on
  12-18; of that, 0.45 GiB a lineage a round is `checkpoint_*.magnet.pt` sidecars whose checkpoints the thinning
  removed (144 of 160 a run, 25.7 MiB each: the tool's plan lists them as "unrecognised name — kept"). Without
  them a thinned round keeps ≈ 2.1 GiB.
- **The Kakuna state:** ≈ 14.7 GiB for 43,200 games, half of it from round 4's decision on.

| to launch all of | free disk needed at X77's start, nothing thinned, nothing else writing | with closed rounds thinned as on 12-18 | and the orphaned magnet sidecars removed too |
|---|---|---|---|
| round 1 | ≈ 19.2 GiB | — | — |
| round 2 | ≈ 24.9 GiB | ≈ 22.4 GiB | ≈ 21.0 GiB |
| round 3 | ≈ 31.1 GiB | ≈ 26.1 GiB | ≈ 23.3 GiB |
| round 4 | ≈ 37.4 GiB | ≈ 29.9 GiB | ≈ 25.7 GiB |
| round 6, with the six `lo` files' cells (≈ 7.3 GiB) | ≈ 57.1 GiB | ≈ 44.6 GiB | ≈ 37.6 GiB |
| round 8, with them | ≈ 69.6 GiB | ≈ 52.1 GiB | ≈ 42.3 GiB |
| the probe's two responders after it (14.45 GiB REQUIRED each) | ≈ 72 GiB | ≈ 52 GiB | ≈ 41 GiB |
| everything, consumed by the end | ≈ 66 GiB: 50 of runs and archive copies, 14.7 of Kakuna state, 1.2 of responders | ≈ 46 GiB | ≈ 35 GiB |

**Today's disk carries rounds 1 and 2 untouched for certain (24.9 GiB), round 3 (31.1) only if X76's read and
probe have little left to write, and round 4 not at all. With every closed round thinned as X76's were, eight
rounds need ≈ 14 to 23 GiB more than the box will have (52.1 against 29 to 38); with the orphaned sidecars removed
as well, X77's as it goes and X76's 10.9 GiB first (item 2 below), the plan needs ≈ 42 GiB against ≈ 40 to 49:
it fits only at the upper end.** The chain checks G4 before EVERY launch and before every round and, when
it is short, **HOLDs: freeing disk is a deletion, a deletion of run data is the owner's act, and the chain never
thins, moves or deletes anything to pass the guard.** What can be freed, cheapest first, none of it registered
here:

1. **Under the owner's standing grant of 2026-12-07** (periodic checkpoints judged unneeded; first of every
   10M-step bucket, the last, and every cited one kept; `src/main/ops/archive_grooming/`), at a pause between
   rounds, by the orchestrator and never the chain: X77's own checkpoints of rounds already archived (≈ 2.5 GiB a
   round as the tool runs today). X77 needs of a closed round only its archive copy; a crash resume needs only
   the newest checkpoint of the live launch.
2. **The orphaned magnet sidecars, a FINDING of this registration:** X76's three run dirs hold ≈ 10.9 GiB of
   `checkpoint_*.magnet.pt` beside checkpoints the 12-18 thinning removed (X72's and X74's thinned run dirs hold
   none: ten or eleven zips and as many sidecars each). Whether the 12-07 grant covers a removed checkpoint's
   sidecar is the orchestrator's reading, and teaching the tool the name is a build; neither is done here.
3. **The owner's decision:** releasing a Kakuna state that is read and recorded: X74's (22 GiB), and X76's
   (≈ 14.7 GiB) once its record is banked. G0 and the chain read X76's COMMITTED record and probe verdict, never
   the state, so releasing X76's state after its record is committed takes nothing from §0.

**Never freed while X77 is registered and not retired:** X76's round-7 and round-8 archive copies
(`…/x76_swap_dose/finals/r7/`, `r8/`: X77's six `lo` files and its parents' twins); the three X76 run dirs'
`final_model.zip` with `final_model.magnet.pt` (X77's parents); and, in the repository, X76's record of record
and its probe verdict file, which §0 and §12 read at every arm and again at the verdict.

The training has the first claim on the disk: the orchestrator holds the Kakuna lane whenever free disk is within
5 GiB of the next round's need, and the cells then play after the STOP.

## 14. Cost (all of it only if §0 allows the launch)

| item | GPU-h | provenance |
|---|---|---|
| training, a round (3 × +20M, fp32) | ≈ 15.4 | MEASURED: X76's eight rounds took 16.10, 16.03, 15.74, 14.94, 15.68, 15.09, 14.79 and 14.88 h of launcher wall ([`inputs/x76_launches.tsv`](inputs/x76_launches.tsv): 17,602 to 19,937 s a launch, **4.9 to 5.5 GPU-h a launch**) |
| training, eight rounds | ≈ 123 | X76's realised total was 123.26 h; the cap is rounds, not hours |
| a look's cross (72,000 games) | ≈ 0.45, ≈ 1.8 in all | X76's four crosses took 33, 25, 26 and 25 minutes |
| the reported end crosses (§9), five at K = 8 | ≈ 2.4 | X76's three took 31, 31 and 24 minutes |
| the probe's two responders | ≈ 2 | X74's realised |
| **total at the cap** | **≈ 129** | the rows above. By §6.4's chain table: ≈ 36–44 of training with no gain, ≈ 67–72 when the gain ends after the first 40M, ≈ 113–123 at X76's pace |
| **if §0 does not allow the launch** | **0** | |

| item | CPU | provenance |
|---|---|---|
| the Kakuna read, 43,200 games | 300 lane-h at 144 a lane-h; ≈ 43 h of wall on three lanes at the realised rate | §8.5 |
| the probe's read, 16,000 games | ≈ 1.6 lane-h | X71's realised |
| the floor's and the diagnostics' readers | minutes | X72's |

Wall: two rounds and their look are ≈ 31 h of card; eight rounds, the end crosses and the probe ≈ 5.4 days of
card; the verdict ≈ 1 day after the STOP when the `lo` cells played beside the rounds, ≈ 2 days when they did
not. Any G4 HOLD or pause adds to it.

**FINDING on the price.** The brief this registration was written from prices a fork at "≈ 4.2 GPU-h". X76's 24
launches say 4.9 to 5.5 (mean 5.14); nothing in `inputs/x76_launches.tsv` is near 4.2. Every figure here uses the
measured ones.

## 15. Tool paths: what exists, what is NOT built (each an UNVERIFIED path until built and checked)

**Nothing in this table is built before §0 allows the launch**, except what the orchestrator chooses to stage: a
retired registration needs none of it.

| piece | state |
|---|---|
| the launch condition, the stop rule, the floor's arithmetic, the Kakuna label | `x77_rule.py`, self-check OK, twenty-six mutations caught, the command line run on sixteen sets of files; it reads no game and no run. UNVERIFIED until they exist: that X76's real record and probe verdict file are accepted (§0) |
| the launch commands, the pin, the inherited lever, the typed precision | dry-run and checkargs recorded (§4.2) |
| the Kakuna spec and rule | `read_spec_kakuna.json` validates at HEAD; `b1_kakuna` is the banked rule; the six pinned files hash to the spec |
| the powers and the selections | `power.log`, `power_look_every_4.log`, `kakuna_power.log`, `bar_coherence.log`, `selection_bias.log`, `launch_selection.log`, `probe_power.log`: executed |
| **the archive step, the look's cross, the floor's reader, the end crosses** | **NOT built: `python -m main.x77.finals` / `cross` / `floor`.** By parameterisation only: X72's shared code under a FOURTH parameter set, a `main.x77.spec` in the shape of `main.x76.spec` (seeds 7391–7393, `rb_x77_swapdose_s{seed}`, parents §2, round 0 = X76's round-8 archive copies through `main.x76.spec.x76_spec`, round-0 target 620,000,170, eight rounds, `cross_back` 2, trunk fp32, archive dir and label `x77_swap_dose`), three thin entry points, and tests that pin every restated value to this file and to `x77_rule.py`. `--end x76` (at ANY archived round, which the shared code already allows: `plan_end` checks only 1..`max_rounds`; its report labels that round `read_round`, which §9's cumulative crosses at rounds 4 and 6 are not, a wording for the build unit to settle), `swap` and `c0` come with it. G6 |
| **the slots step** (§8.2) | **NOT built: `main.x77.slots`.** `main.x76.slots` is X76's own code with X76's names in it (`main.x76.spec`, the marker line, the read's spec); X77 needs it parameterised by registration, or a second copy with its own tests. Needed only after the STOP |
| **the probe at an eighth target** | **NOT built: `main.x77.probe`.** A `ProbeSpec` with tag `end3`, lineage 7391, `upstream` = X76's probe spec and X76's committed verdict (which did not exist at this registration), `min_round` 4, AND §10's fallback to seven targets, which the banked chain's "any link that no longer verifies is a refusal" does not do today. Its verdict file must keep the shared code's shape (`schema`, `prereg`, `round`, `cls`, `plan.tag`, `plan.rehearsal`, `plan.round`, `plan.target_sha256`), which `x77_rule.py verdict` reads. Needed only after the STOP |
| **the window chain** | **NOT built: `~/gen3ai_archive/x77_window_chain.sh`** with its helper and fixtures, from §16 (X76's chain with X77's names and G0). G6 |
| **the launch condition's caller** | **NOT built, and nothing to build:** `x77_rule.py launch-condition` is run by hand by the orchestrator on X76's record of record and by the chain at every arm (§16 step 1), with the record's sha256 |
| the post-STOP driver (the end crosses, the responders, the slots step in order) | NOT built for X76 either; run from the commands of [`../../../tools/x76_tools.md`](../../../tools/x76_tools.md)'s pattern |
| a fix to the thinning tool for `checkpoint_*.magnet.pt` (§13 (2)) | NOT built, NOT registered; a FINDING |
| an import path in `b1_kakuna` for same-pin banked cells | NOT built, NOT registered, not wanted (§8.1) |

Each is a build unit with its own review; none may change a number, a class or a rule of this file.

## 16. The window chain: its build spec

X76's §16 as its chain ran it (24 launches, eight archives, four crosses, no HOLD), with X77's names and ONE new
step, the launch condition. Files: `~/gen3ai_archive/x77_window_chain.sh`, `x77_window_helper.py`,
`x77_window_fixtures.py`; journal `~/.claude/jobs/x35/x77/`; lines `X77W: …` appended to
`~/.claude/jobs/x35/status.txt`; GO marker `…/x77/GO_X77`; pause marker `…/x77/NO_GO`.

1. **At every arm, before anything:** **G0 first**: the chain runs `x77_rule.py launch-condition` on the X76 record
   path, the probe verdict path (or `NOT-READ`) and the record sha256 that the GO marker names, and requires exit
   0 AND the printed `"launch": "LAUNCH-ALLOWED"`; anything else writes ONE `X77W: HOLD: launch condition
   <output>` line, launches nothing and exits 3 (an exit 4 is reported as `RETIRE`; whether it retires the
   registration is §0's question about the record, not the chain's). Then
   G1–G7 of §4.4, preconditions first; any failure writes ONE `X77W: HOLD: <why>` line, launches nothing and exits
   3. Then the chain DERIVES where the experiment stands from its journal and the disk (`launches.tsv`, each
   launch's start and end records, the decision files, `python -m main.x77.finals verify --round k` for every
   completed round, the cross work dirs) and continues from there. A first arm is the case "nothing exists".
   There is ONE script and ONE `arm` verb: no resume copy.
2. **Before EACH launch:** the dry run from a nice-0 shell with the card visible exits 0 and prints the expected
   role (round 1: `FORK of …/rb_x76_swapdose_s738N`; later: `RESTART` of the lineage's own
   `rb_x77_swapdose_s739N`), the pin, `ent_coef 0.0`, `magnet_kl_coef 0.05`, trunk fp32 (TYPED), and the expected
   `--steps`; G4. A `NO_GO` marker between rounds pauses (§3); it is never read inside a round.
3. **After EVERY start of the training process** (the launch, a crash restart, an interval restart): record its
   kind and the file and step it loaded; §4.3's banner within 30 min, else stop that run and HOLD.
4. **During each launch:** the floor at the + 5M, + 10M, + 15M marks and at the end (§7); firing ⇒ SIGTERM the
   chain's own launcher PID, launch nothing, `x77_rule.py floor-stop k`, STOP. Throughput below 1,000 steps/s in
   the first hour ⇒ PAGE, keep training.
5. **After each launch:** §11 (a)'s VOID list. Any VOID ⇒ HOLD. A gate FATAL ⇒ §11 (d).
6. **After each round:** copy the three finals with sidecar, `model_config.json` and `metadata.json` to the
   archive and record sha256 (§3) BEFORE the next launch. **Odd round:** `x77_rule.py after-round k`, then the
   next round. **Even round:** play the cross once on the card at the play pin (§5); `x77_rule.py decide-round k
   h.json`; act on `next.action` and on nothing else: `CONTINUE` ⇒ step 2 for the next round; `STOP` ⇒ step 7;
   `HOLD` ⇒ stop and report. The first time a decision's `next.kakuna_cells_may_start` is true, write
   `X77W: BANKED KAKUNA CELLS MAY START` once; the chain starts no read itself.
7. **The chain ENDS at the stop decision** with one end line carrying the arm label and the read round. After it,
   when the read round is ≥ 4, a post driver plays the end crosses (§9) and the probe's two responders (§10),
   each with its own dry run, disk check and X71's G6 record check. Below 4: nothing more on the card.
8. **Then, off the card:** the amendment of §8.2 and the slots; the slot files' Kakuna cells; the probe's read;
   `record`; `x77_rule.py verdict`. The verdict is written by the read, not by the chain.
9. **Never:** a launch while the launch condition is anything but `LAUNCH-ALLOWED`; a write under an X76 or any
   other banked run dir; a deletion, thinning or move to pass the disk guard; a relaunch of a VOID launch; a
   second look at a cross; a launch on a `HOLD`; a signal to a process the chain did not start; a second trainer
   beside a live one. A HOLD in this chain stops every chain behind it. The registration dir is frozen while the
   chain is live: a record lands under it only after the chain's end line, or the GO is re-issued for the new
   commit.
10. **Fixtures**, replayed on synthetic journals in temp dirs in the real interleaved order of X76's lines: the
    launch condition at each of its four outputs (only `LAUNCH-ALLOWED` arms), a record whose sha256 is not the
    GO marker's, and an exit 0 whose output is not `LAUNCH-ALLOWED`; the clean path to the cap; a `FLAT`
    at round 4 and at round 2; a `LOSS` at round 6; the floor in rounds 3 and 5; every VOID; G4 short before a
    round and before a launch; the pause marker; a gate FATAL on one lineage; and every crash point (mid-launch
    with the launcher dead and `latest.txt` good, missing, stale or below the round's start; mid-launch with the
    launcher alive; between launches; before and after an archive; before, during and after a cross; between
    rounds).

## 17. What this file does NOT do

It authorises no launch, and under any X76 label but `DOSE-PAYS` it never will. It builds no tool and no chain
(§15). It trains no control and registers no matched-dose claim, no lineage-level claim, no precision comparison,
no second β or refresh cadence, no entropy bonus beside the magnet, no fresh-run arm, no ninth round, no sharper
Kakuna meter (so it is not the continuation X76's `DOSE-UNRESOLVED` would allow), no Kakuna column for the files
between 460M and 580M or for C0, no class on `step_U`, `hi_U`, `lo_U`, any end cross, the difference between
X76's rate and X77's, or goal (b)'s level, and no rule for what lies below the entropy floor. It does NOT register
the goal-(b) level read that X74 licensed, nor one of X76's finals. It moves no recipe, baseline or default. It
does not thin, delete or move run data, and it writes nothing under an X76 run dir. It does not read, quote or
depend on any Kakuna game or probe game of X76.

## 18. The registration's record, and amendments

Registered from a worktree at `bc0064010`, on 2026-12-18, while X76's Kakuna read was playing its six slot files
and X76's probe was running. **What was known when it was written:** X76's four in-house looks, its stop record
and Amendment 1, its three end crosses, its chain's launch, floor and throughput lines, its run dirs' and archive
copies' sizes and hashes. **What was not read:** any file under
`/home/goodlad/gen3ai_archive/x76_kakuna_2026-12-12/` (not opened, not listed, not sized), any record of that
read, and X76's probe (`…/x76_swap_dose/probe_r8/` was not opened).

Executed at the registration, all on CPU at nice 19 on the agent cores: the three dry runs and `checkargs` of
§4.2 and the two restart-form dry runs; `x77_rule.py self-check` (OK), its twenty-six mutations
([`selfcheck_mutations.py`](selfcheck_mutations.py), all caught), the launch condition's command line on sixteen
sets of files ([`launch_condition_cli_check.py`](launch_condition_cli_check.py)), `simulate` and `simulate 4`;
`make_spec.py` and `check-spec`
(exit 0); `kakuna_power.py` and `launch_selection.py` (in short-lane pieces, as their docstrings say);
`bar_coherence.py`; `selection_bias.py`; `probe_power.py`; the sha256 of the three parents in their run dirs and
of the six pinned X76 archive copies.

**Reviewed before landing (2026-12-18), twice, by an agent that had not seen the draft's reasoning and was held
to the same blindness.** First pass: no BLOCKER, four MAJOR and fifteen MINOR findings; second pass, on the fixes:
seventeen fixed, two partly, five new MINOR; all acted on here before the registration. The four MAJOR: (1)
nothing stopped an amendment from reshaping the design after X76's number is known, so the design now closes when
X76's record exists (the status paragraph); (2) the launch condition took X76's record by a typed path, so it now
names the record of record, REQUIRES the file's sha256, which §0's dated line and the GO marker carry, and refuses
a record that is not of the complete read; (3) the draft argued that eight rounds is the largest cap at which
`DOSE-PAYS` cannot contradict the bar, which was oversold ("cannot" was "in about 1 % of simulated reads, under
an assumed model") and preferred a blunter meter: the cap now rests on the bar's resolution and on price, and the
case is flagged in both verdicts and quoted (§0, §8.4, §12); (4) the self-check passed with the launch
condition's own guards removed, so the guards are now a pure function it tests input by input, directly and
through the launch condition, with six more mutations. Among the smaller ones: X76's read spec is pinned too; the
caller requires the printed output as well as exit 0; a probe's class is read from its verdict file and never
typed, for X76's probe and for X77's; the standing candidate is recomputed at the verdict; the retirement line
has a form for "no label", and the table a row for a read that cannot be recorded; §8.6 limit 10 says it is
simulated at K = 8 only and how it scales, and its walk-luck rows are named; `bar_coherence.py` was re-run at
1,500 reads a row through the rule's own `classify` after it and `kakuna_power.log` disagreed on three cells by
about three Monte-Carlo errors (at 1,500 reads the same cells differ by about two: sampling, not a difference of
model); §13 no longer counts disk that X76's read is still writing; and §6.4 states that the "persistent offset"
is not one number per lineage. The review walked every X76 outcome through the text and the code, re-derived the
unit conversion and §6's arithmetic, re-hashed the pinned files and the nine finals, checked each table against
its log, and confirmed against `src/main/x72/probe.py` and `src/main/reads/record.py` that the two readers added
here refuse no file of the shape that code writes.

**Amendments** follow the rule of the status paragraph: before X76's Kakuna record exists, a dated amendment may
change this file; after it, only §0's line, §8.2's amendment and operational amendments, each stating whether
X76's label was known when it was written.

### §0's dated line (2026-12-19)

RETIRED 2026-12-19: X76's Kakuna label is `DOSE-BELOW-BAR` (ledger 2026-12-19, VERDICT *X76 ENDS*); X77 was never launched.

**What the line rests on** (written knowing X76's label: the line is its consequence). X76's record of record is
[`../x76_swap_dose_2026-12-12/record/kakuna_read.json`](../x76_swap_dose_2026-12-12/record/kakuna_read.json),
sha256 `9370d38a9e6854945d5d7f0c97c2c4d3ee1f78c22480fe17fb24cc32edb38a45`, the file `python -m main.reads record`
wrote for the read `x76_kakuna_2026-12-12` from the clean checkout at pin `15136b61` once every unit was counted
(2,160 of 2,160, `COMPLETE`), and the one X76's verdict entry cites. X76's probe verdict is
[`../x76_swap_dose_2026-12-12/record/probe_verdict.json`](../x76_swap_dose_2026-12-12/record/probe_verdict.json),
sha256 `51d7a538fa3ba9fb62a815f15a9540e935af9f4041467a693a08377908c5a53d`. Run from this directory on those two
committed files with the record's sha256 as the third argument, `python x77_rule.py launch-condition` exits **4**
and prints `"launch": "NOT-LAUNCHED-RETIRE"`: X76's label `DOSE-BELOW-BAR` (`late_U` +0.338 pp per 80M, 90 %
[−0.265, +0.941], bar +1.25, not at its boundary), X76's nomination `KEEP`, the standing candidate "X74's round-4
finals (460M)", X76's arm label `NOT-AT-PLATEAU-AT-CAP`, read round 8, probe class `NOT-MORE-BY-BAR`,
`x76_interval_excludes_the_bar` true (reported; it decides nothing). The input is X76's record of record, so by §0
the exit 4 retires this registration. §0's UNVERIFIED item is closed by the same run: a real `main.reads record`
output and a real `x76_probe_verdict.json` are accepted by the function.

**What exists under X77, and what does not.** No GO was issued and no GO marker was written; no `rb_x77_*` run, no
archive directory, no slot, no Kakuna state and no game exists. §15's table is the registration's and is not
edited: after it, and before X76's record existed, the orchestrator staged the tools §15 lists as not built
(`main.x77.finals` / `cross` / `floor`, `main.x77.slots`, `main.x77.probe`, and the window chain
`~/gen3ai_archive/x77_window_chain.sh` with its helper and fixtures;
[`../../../tools/x77_tools.md`](../../../tools/x77_tools.md)). They were never run on an X77 run and are UNUSED;
they stay in the repository as tested code, and nothing more is built for this file.
