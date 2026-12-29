# WIDE-A, stage 2 (leg ii-b): the leg does not settle whether the gain is about width (read once, 2026-12-29 09:41 PST)

The result of [`../wide_reads_2026-12-25/PREREG.md`](../wide_reads_2026-12-25/PREREG.md) §6 (full tier, blind, REPORTED only). Stage 1 was
recomputed from its own two records and came out identical; **its line, `GO`, stands and this page cannot move it**
([stage 1's page](../wide_reads_stage1_2026-12-29/RESULT.md), which also defines the words used here).

**The question.** Five of our forks, trained for 20M steps with half of the teams procedural, lead their eight controls
against Kakuna on 72 *wide* teams (`D_fork` +3.00 pp). Is that a gain on wide teams, or on any unfamiliar ladder team?
The same files played the 72 matched teams that are not wide, `nonwide72`: 570 of 570 units, 11,400 games.

## The numbers

pp of win rate, 90 % intervals. The first number is the one the registration says to read first.

| | value | files fixed, clustered on teams | two-way (seeds and teams) |
|---|---:|---|---|
| **`D_fork` on `nonwide72`** (forks minus controls) | **+1.92** | [+0.21, +3.63] | [−0.67, +4.51] |
| `D_fork`, `wide72` minus `nonwide72` | +1.08 | [−1.22, +3.39] | [−2.67, +4.84] |
| `D_scratch` on `nonwide72` (the same lever from scratch, 3 files against 3 at 50M) | +4.83 | [+1.53, +8.14] | [+0.01, +9.65] |
| `D_scratch`, `wide72` minus `nonwide72` | −2.22 | [−6.08, +1.63] | [−8.57, +4.12] |

The rule's own verdict line: `D_fork_nonwide SPANS-ZERO`. It classes `D_scratch_nonwide` POSITIVE, by 0.01 pp.

| each arm's level and gap | `nonwide72` | `wide72` | gap, two-way |
|---|---:|---:|---|
| the five forks | 51.40 % | 46.57 % | +4.83 [+0.05, +9.61] |
| their eight controls | 49.48 % | 43.56 % | +5.92 [+1.43, +10.40] |
| breadth from scratch, 50M | 45.11 % | 40.83 % | +4.28 [−1.15, +9.70] |
| its control, 50M | 40.28 % | 38.22 % | +2.06 [−3.51, +7.62] |

## What it says

**The question stays open.**

- **On ordinary unfamiliar teams the forks' lead is +1.92 pp, about two thirds of their lead on wide teams.** These
  thirteen files, on teams like these, do lead (the files-fixed interval is above 0). That another five forks would is not
  resolved (two-way it holds 0).
- **Nothing here shows a gain that belongs to width.** The difference is +1.08 pp and both its intervals hold 0. The leg was
  played only because `D_fork` had passed on `wide72`, and PREREG §6 says that selection alone gives a positive difference
  of up to about 2 pp: +1.7 if the lever does nothing, +1.0 at a true +1, +0.5 at +2, +0.1 at +3.
- **Nor does it show that width is irrelevant.** Two-way the difference could be +4.8, more than the whole gain on wide
  teams, or −2.7. The interval is ±3.8 pp around a gain of 3: a leg of this size could have separated only a difference
  larger than that gain.
- **From scratch the point leans the other way**: the lever's lead is larger on the teams that are not wide. That
  difference holds 0 too, and it is six 50M-step files.
- The forks still score lower on wide teams than on the others. The lever did not close the gap.

## What the leg cannot say

1. **That the lever helps on unfamiliar teams in general.** The two-way interval holds 0, and the same thirteen files read
   NULL on forum teams against Kakuna (+0.55 pp [−1.26, +2.36], 95 %) and cost 1.02 pp there in-house, 3.28 on our own pool.
2. **That `D_scratch` is a gain.** Its lower end is 0.01 pp above zero, with 4 seed degrees of freedom, and it is one of several
   reported numbers. The same six files on forum teams read +1.67 pp [−1.85, +5.18] (Z3a, 90 %).
3. **Anything about WIDE-1's lever**, a quarter of the teams, every one wide, from the finals. No such run exists.
4. **Anything about another opponent, another Kakuna checkpoint, or people.** The two panels are 72 replay reconstructions each.

## What follows

- **WIDE-1 is ON HOLD by the coordinator:** not proposed for purchase, no approval asked. Its corpus is all wide, and the
  evidence does not show that an all-wide corpus is the right one ([its draft](../wide1_2026-12-29/DRAFT.md) §9). WIDE-A's `GO`
  allowed a proposal; it never required one.
- WIDE-A is finished. Nothing is adopted; no baseline, recipe or default moves.

## Units replayed, capped games, other disclosures

- **One attempt did not count; the unit counted on its second play.** `proc_s3502__nonwide72__1204`, the fault of stage 1: a game
  reached our 250-turn cap, we forfeited, and Kakuna left (H5 / H21). The counted unit holds the same capped game at the same
  place, booked as the same loss. One later game differs, in its length and not in its result, so replaying moved no number.
- **16 capped games of 11,400**, all booked as our losses: 10 for the controls, 2 for the forks, 4 for breadth from scratch, 0 for its
  control. Had every capped game of one side only been a win, `D_fork` on `nonwide72` would be between +1.71 and +1.99 pp.
- One of the 72 teams (`team_009237`) was never dealt in this leg; leg i dealt it.
- The record is COMPLETE on the engine of legs i and ii, with no re-derived guard hit on any of its 570 units.
- Cost: 8.1 h of one CPU lane at three units at once, 0 GPU-h. All of WIDE-A: 32,400 games, 26 h.

## Files

| file | what |
|---|---|
| [`stage2.json`](stage2.json), [`stage2.log`](stage2.log) | the one verdict, copied byte for byte |
| [`records_summary.json`](records_summary.json) | leg ii-b's record without its per-deal rows, with the sha256 of the archived original |
| [`replay_check.log`](replay_check.log) | the replayed unit, the capped games, the team never dealt |
| [`check_leg_iib.py`](check_leg_iib.py) | writes both |

The archive is `~/gen3ai_archive/wide_reads_2026-12-25/`.
