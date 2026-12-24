# `main.deals`: a registration's deals are fresh, or the reuse is declared

The design of record of `src/main/deals.py`. Always-current.

**Why.** A read that calls its games FRESH claims that no other read has played its deals. Until 2026-12-24 that was
prose, and it was wrong twice in a week: AVG's three finals replayed 63 of G1's cells (the same files, references,
panels and schedule seed 0; `research_state/measurements/avg_2026-12-22/PREREG.md` §10), and H1 OPP-T's control would
have replayed G3's before its Amendment 2 moved it to schedule seed 1. A replayed control is known before it is
played, and one draw of game luck sits in every read that shares it.

## What a deal is

A deal is what fixes a game before a model moves: both sides' teams and the battle's seed.

| family | a claim is | a deal is | why |
|---|---|---|---|
| `anchor` | a committed `gen3_read_spec_v1` file (`main.reads`), its anchor groups | (team set, unit seed, game) | `main.x35.kakuna` passes the unit seed as `--team-seed` and `--seed-base`; game `g` of a 20-game unit is the deal a per-game unit `g` plays |
| `cross` | the committed manifest of a `main.refcal.spec.REGISTRATIONS` entry, with the entry's legs and schedule seed | (the two files' sha256 in either order, leg, schedule seed) | `main.h2h.play.cycle_seed` hashes the schedule seed, the two content hashes and the batch (one a cell); the leg is the team source |

The opponent and our model are NOT part of an anchor deal: they say who plays it. Two arms on one deal are paired
(common random numbers), which is a design choice, so it is declared. In the cross the files are part of the seed, so
a shared cell is always a replay, game for game. The format is `gen3ou` in both. A group's imported models play
nothing and claim nothing. A manifest row with no sha256 yet (a slot an amendment fills) names no cell until it has one.

**Adjacent unit seeds share a team stream, which is not a shared deal** (traced at `15136b61` and on the banked
rows, 2026-12-24). Unit `u` deals OUR teams from `random.Random(u)` and the peer's from `random.Random(u + 1)`
(`main/anchors/runner.py` `peer_plan`: `team_seed + 1`), each by `.choice` over the panel's 72 files in one order. So
the peer's teams in unit `u` are our teams in unit `u + 1` (7,786 of 7,786 adjacent unit pairs on `forum72`,
`heldout72_hpfix` and `p72` in X74, X76, Z12, Z3a and Z3b), and a unit's two halves replay its ten team pairings with
the roles swapped. The battle seeds are hashed from the unit seed and the game and are shared by nothing, so no game
is replayed and the rule below has nothing to refuse. What it means for a read: **a level is unbiased; adjacent units
are negatively correlated** (lag 1: -0.07 on the unit win rate, -0.01 on an arm contrast on common deals), because a
strong team helps whichever side pilots it, so units are slightly more informative than independent draws. `b1_kakuna`
clusters by team in either role and never by unit (`reads.md` §5), so it is unaffected. **A rule that resamples UNITS
as independent draws must say so and cite this paragraph.** No play pin changes for it.

## The rule

The record of used deals is DERIVED from the committed tree at every check, never kept by hand: every read spec
under `designs/research_state/measurements/` (drafts and smoke specs too: a named seed is a taken seed) and every
registration's manifest. Two claims that share a deal are refused unless one of these holds.

1. **One of the two declares it** in `deal_reuse.json` beside its claim file:

   ```json
   {"schema": "gen3_deal_reuse_v1",
    "reuse": [{"claim": "read_spec_kakuna.json",
               "of": "designs/research_state/measurements/<other read>/read_spec_kakuna.json",
               "deals": 3200,
               "why": "PREREG §4: the control is paired with <other read>'s on common deals"}]}
   ```

   `claim` is a file of that directory, `of` the other claim (repo-relative), `deals` the EXACT count shared, `why`
   the design reason. The count is checked, so a declaration cannot outlive a change of either file. A declaration
   that shares nothing, names no claim, repeats a pair or carries another field is refused too.
2. **Both were registered before the check**: `designs/research_state/deal_claims_legacy.json`, 48 claims with their
   sha256 (measured 2026-12-24: 272 pairs among 62 claims shared a deal; 270 between read specs, G1 with H2 on 168
   cells, G1 with AVG on 63). Their overlaps were prose and are not judged. The list is CLOSED: an entry is only
   removed (its file is gone, or it changed and is a new claim), and a claim that shares nothing is not on it. The
   precedent is `main.reads.rederive.REGISTERED_BEFORE`.

So **fresh is the default and needs no word**: a new registration without a `deal_reuse.json` shares no deal with
any committed claim, or it does not land. A new spec field was not an option: a read is planned by the code of its
play pin (`15136b61` for the current family), whose parser refuses an unknown field.

## Where it refuses, each before a game

| where | what |
|---|---|
| `src/main/deals_test.py::test_the_committed_tree_shares_no_undeclared_deal` | the routine gate: the registration commit cannot ship |
| `python -m main.reads check-spec` (both modes) and `plan` | a `SpecError`; `check-spec` prints the standing under `deals` |
| `python -m main.refcal.cross plan` / `drive` | exit 3, before a file is hashed (`main.refcal.spec.fresh_deals`) |

A hook checks the claim in ITS OWN checkout (the one whose measurements tree holds the file). A file under no such
tree (a state's `spec.json`, a scratch copy) is not a claim and reads `"checked": false`. `plan` at an older pin runs
that pin's code, which has no hook: there the gate and `check-spec` at HEAD are what hold.

```bash
python -m main.deals check                       # every claim; exit 1 names each problem and the entry to paste
python -m main.deals show --claim <spec or manifest>
python -m main.deals free --width 40 [--from N]  # the lowest block of unit seeds no committed spec names, any team set
```

`free` is the first half of the rule G3 SIXES, H1 OPP-T and COOL registered by hand (their frozen
`unit_seeds_check.py`). Its second half, no cell directory under the archive carrying the seed, stays that script's.

## Not in the record

Each is a game this check cannot see, so "fresh" there is still the registration's own word:

- the S lane of a read spec (its cells are keyed by files of a reference population that is not committed);
- games outside a spec or a registration: a rehearsal (`main.refcal.cross --rehearsal-pairs` plays the reserved
  schedule seed 990000, which no registration may take, so its cells are no registration's: `refcal_tools.md`), a smoke,
  Kakuna units planned without a spec (`python -m main.x35.kakuna plan`), the `main.x7N` round and end crosses,
  `main.anchors` run by hand;
- TRAINING seeds, which arms share on purpose.

## Verified by execution (2026-12-24)

- The committed tree: 62 claims, 0 undeclared, 0 declared, 272 legacy pairs. H1 OPP-T's three claims (Kakuna unit
  seeds 900-939; the gate cross on schedule seed 1; the half-dose leg on seed 0) and COOL's two (940-979; seed 2) share
  no deal with any claim and are held by the rule, not grandfathered. H2 XCAL's manifest shares 168 cells with G1's
  (its eight C0 files, registered as a replay in its PREREG) and is legacy.
- AVG held to the rule on the committed manifests: refused, 63 cells, rows `fin_s7371` to `fin_s7373`; on another
  seed, fresh. H1's gate on schedule seed 0: refused, 84 cells against G3's.
- The raw scan names the same games as `main.reads.spec.load` for all 55 committed specs.
- **UNVERIFIED:** a real registration carrying a `deal_reuse.json` (none exists yet; the path is tested on
  miniature trees).
