# WIDE-A, stage 1: GO, and it is final (read once, 2026-12-29 01:35 PST)

The result of legs i and ii of [`../wide_reads_2026-12-25/PREREG.md`](../wide_reads_2026-12-25/PREREG.md) (full tier, blind).
It is in a folder of its own because leg ii-b was still playing, blind, when this was written, and nothing is
committed to the registration's folder while a leg plays. Leg ii-b is REPORTED only and cannot move this page's line.

**Words.** *The finals*: our strongest networks, X74's three round-4 finals at 460M steps. *P\**: X26 at 280M steps.
*Kakuna*: Metamon's strongest public model, checkpoint 34; both sides play greedy. *A wide team*: one with a species
or a move our 719 training teams lack, or one of 18 moves whose state our self-play almost never produces. *`wide72`*
and *`nonwide72`*: 72 wide teams and 72 matched teams that are not wide, from public ladder replays, never trained on.
"pp" is percentage points of win rate; intervals are 90 %.

## The line

| registered number | value | bar | files fixed, clustered on teams | two-way (seeds and teams) |
|---|---:|---:|---|---|
| `G`: the finals' win rate on `nonwide72` minus on `wide72`, both sides drawing from the panel | **+7.44 pp** | 3 | [+3.45, +11.44] | [+3.05, +11.84] |
| `D_fork`: on `wide72`, five P\* + 20M forks trained with half procedural teams minus eight on our pool alone | **+3.00 pp** | 1 | [+1.24, +4.76] | [+0.29, +5.72] |

Both point estimates clear their bars by far more than the 0.005 pp margin: **GO**. The registered words: "the wide
gap G is 3 pp or more and the procedural forks minus their controls on wide72 is +1.0 pp or more (point estimates)".

**What the line licenses, all of it:** WIDE-1 goes to the owner as a proposal, with these two numbers. It approves no
launch, adopts nothing, and moves no baseline, recipe or default. Its draft is
`designs/research_state/measurements/wide1_2026-12-29/DRAFT.md`, landing after this page.

## What it shows

- Against this Kakuna, on these 144 teams, the finals score 53.89 % [51.02, 56.76] on the teams that are not wide and
  46.44 % [43.52, 49.37] on the wide ones. The two levels are quoted together or not at all (PREREG §7): the panels
  are replay reconstructions, not "the ladder".
- Each of the three finals shows a gap: +8.25, +5.00 and +9.08 pp. P\* shows one too, +8.67 pp [+4.01, +13.33]. The
  finals' gap minus P\*'s is −1.22 pp [−5.37, +2.93]: no sign that the training between the two closed it.
- Networks we already own that trained on wider teams beat their controls on `wide72`.

## What cuts against it

1. **It is a rule on two point estimates, and it lets some nothings through** (PREREG §9). With no gap at all, `G`
   passes 10 times in 100; with a gap of 2 pp, 34. A lever that does nothing passes `D_fork` 21 times in 100 (18 with
   these thirteen files taken as given). Both together with nothing there: 2 in 100. A GO is not a claim that either
   number is separated from its bar.
2. **The intervals are wide.** `G` could be 3 or 12. `D_fork`'s two-way interval reaches down to +0.29, under its own
   bar of 1; one of the rule's two reported bootstraps of it (`rao_wu`) runs from −0.01 to +5.99. The five forks are
   not alike: 47.7, 48.2, 47.7, 43.0 and 46.3 %, against 41.3 to 46.2 % for the eight controls.
3. **Half of `G`'s variance is the choice of 72 + 72 teams**, which more games do not buy down. The banked prior on
   older panels ran from −1.0 to +11.5 pp by panel, and on the panel with the same source as these it was +4.4 and −1.0.
4. **`D_fork` is not WIDE-1's lever.** It is half of both sides' teams at the rates of Smogon usage, for 20M steps, from
   P\*. WIDE-1 would be a quarter, every team wide, from the finals, which play a different recipe. No run of that kind
   exists. The same forks had already read NULL on forum teams against Kakuna (+0.55 pp [−1.26, +2.36], 95 %) and cost
   3.28 pp on our own pool in-house: what they gain here is not free and is not general.
5. **`D_fork` is seen after passing**, so it is expected to sit above the truth: by about +0.1 pp if the truth is +3,
   +1.0 if it is +1, +1.7 if it is 0.
6. **Whether the gain is about WIDTH is open.** Leg ii-b asks it (the same files on `nonwide72`). Until it is read,
   "training on wider teams helps on wide teams" and "it helps on any unfamiliar ladder team" are both alive.
7. **From scratch the same lever is not separated**: `D_scratch` +2.61 pp, two-way [−1.97, +7.19] (REPORTED).
8. **A gap is relative to Kakuna**, which learned from human replays of this kind. It mixes what we handle badly with
   what Kakuna handles well. It says nothing of another opponent, another checkpoint, or people.

## Reported only: the gap by kind of wide team

Not registered as a test; 24 teams a kind, three overlapping intervals, and no contrast between kinds was planned.

| kind of wide team | `G_k` | we pilot one, against our level on `wide72` | Kakuna pilots one, the same |
|---|---|---|---|
| a: a species our pool lacks | +5.18 [−1.38, +11.75] | −4.14 [−8.62, +0.33] | +6.40 [+2.80, +10.00] |
| b: a move our pool lacks | +6.13 [+0.32, +11.94] | +2.23 [−1.67, +6.13] | −0.92 [−4.10, +2.26] |
| c: a rare-state move (here mostly rain, sun, Destiny Bond, Endure) | +10.81 [+4.97, +16.66] | +1.84 [−1.49, +5.18] | −5.21 [−8.61, −1.81] |

It is a hint for the design of a corpus and no more. `wide72` holds almost no screens and no Encore beyond one team, so
none of this measures them.

## The incident: units played more than once

**Nine attempts at eight units did not count, and all eight counted later**: 480 of 480 and 570 of 570. (The first
count, five units, was short; [`replay_check.log`](replay_check.log) lists them from legs i and ii's `units.jsonl`.)

| arm | units replayed | failed attempts |
|---|---|---:|
| `nom` (leg i) | `nom_s7371__wide72__867`, `nom_s7371__nonwide72__877`, `nom_s7373__nonwide72__840` | 3 |
| `c0` (leg ii) | `c0_s3504__wide72__1212`, `c0_s3507__wide72__1212` | 2 |
| `proc` (leg ii) | `proc_s3505__wide72__1212` | 1 |
| `br` (leg ii) | `br_s5112__wide72__1218` (twice), `br_s5112__wide72__1228` | 3 |
| `pstar`, `c50` | none | 0 |

- **The cause, each time:** a game reached our 250-turn cap, we forfeited it, and that tripped Metamon's known
  long-tail fault: Kakuna left the next game (hazard H5 / H21, `../../../ops/EXTERNAL_ANCHORS_SOP.md` §3.1). The guard
  voids the whole unit and it is played again at the same seed.
- **`br_s5112__wide72__1218` used up both its lives.** The coordinator ruled one more supervisor life from PREREG §10
  before any result was read (resumed 01:33, records 01:35), and it counted on the third attempt. PREREG §10 would also
  have allowed stopping at 569 units: Z3's read left such a unit uncounted. The choice touches `D_scratch` alone,
  which is REPORTED: +2.70 pp without that unit, +2.61 with it.
- **Does playing again drop the very long games? No.** The play is deterministic up to the fault, so the replay reaches the same
  capped game again: in all nine cases it is in the counted unit at the same place, booked as the same loss. No capped
  game left the read. The only games that differ are ones played after the fault, two games on, where the first
  attempt was already spoiled; one of them changed its result.
- **So the effect of replaying on `G` and `D_fork` is zero.** What the cap itself could do is a separate question: all
  54 capped games of the 21,000 are booked as our losses. If every capped game of one side only had been a win, `G`
  would be +7.11 pp and `D_fork` +2.84 pp at worst. Both still pass.

## Other disclosures

- One of `wide72`'s 72 teams (`team_011259`) was never dealt in leg ii; leg i dealt all 144.
- The rule's own verdict lines, REPORTED: leg i's `cand_nonwide72` SPANS-ZERO (the finals minus P\* on `nonwide72`,
  +1.89 pp, two-way [−4.40, +8.18]); leg ii's `D_fork` POSITIVE.
- Both records are COMPLETE, on one engine and one regime each, with no re-derived guard hit on any unit.
- Cost: 21,000 games, 17.9 h of one CPU lane at three units at once, 0 GPU-h.

## Files

| file | what |
|---|---|
| [`stage1.json`](stage1.json), [`stage1.log`](stage1.log) | the one verdict, copied byte for byte |
| [`records_summary.json`](records_summary.json) | the two records without their per-deal rows, with the sha256 of the archived originals (`summarize_records.py`) |
| [`replay_check.log`](replay_check.log) | the replayed units and the capped games (`replay_check.py`) |

The archive is `~/gen3ai_archive/wide_reads_2026-12-25/`. Leg ii-b's state there stays closed until its one look.
