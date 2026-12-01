# X73 (ENT-STACK): build note for PREREG §14, 2026-12-01

A dated note beside the registration. It changes no number, class or rule of [`PREREG.md`](PREREG.md), and it
edits none of its registered sections: §14's table still reads as it did on 2026-11-28.

**Built 2026-12-01, in `src/main/x73/`** (`git log -- src/main/x73` names the commits; the map, the commands the
window chain calls, every exit code and what was executed are in
[`designs/tools/x73_tools.md`](../../../tools/x73_tools.md)):

| §14's piece | state now |
|---|---|
| the paired cross's plan, driver and reader | BUILT: `python -m main.x73.cross` (plan, the load step of §4.2 item 2, driver, reader; `d.json` is `x73_rule.py decide`'s input). `--reported` is §5.3's cross |
| the floor's reader | BUILT: `python -m main.x73.floor` (marks from the parent final's own step; `x73_rule.py floor` is run, not restated) |
| the VOID-guard reader | BUILT: `python -m main.x73.guards` (one record a fork; the cross's plan requires it) |
| the window chain | NOT built (§13; the Training session's) |
| a paired-by-parent contrast in `b1_kakuna` | NOT built, NOT registered (§8) |

**§9's UNVERIFIED, answered by executing both readers (2026-12-01, CPU, read-only).** The judge of a B1-lineage
fork's own rows is the X35 kit's: `python -m main.x35.kit k9b --run-dir <fork>` (`main.x35.batch.k9b_read`).
`python -m main.b1.look check-run` cannot judge a fork.

| run | the kit's `k9b` | `main.b1.look check-run --arm-end` |
|---|---|---|
| `rb_b1c_s5101` (fresh, 300M) | exit 0, PASS, 3,045 rows a tag, fork step 0 | exit 0, `ok: true`, PASS, the same 3,045 rows |
| a stand-in fork: `rb_b1c_s5101`'s real 250M to 300M rows as own rows, an earlier leg's file as the inherited one, fork step 250,071,457 | exit 0, PASS, 507 rows a tag (the count of own rows, checked independently) | exit 3, `ok: false`: "its pin entry starts at 250071457, not step 0" and "lineage is not a FRESH run"; its K9(b) field reads the same 507 rows PASS |

`check-run` also addresses a run by BOUNDARY-1 arm and seed, so it cannot name an `rb_x73_*` directory at all. No
fork of a BOUNDARY-1 run is banked, so the second row is a stand-in built from real rows, not a real fork.

**Two names the registration leaves open, chosen by the build:**

- the reported cross's request is `x73_fork_vs_parent` (§5.3 names its family `x73_fork_vs_parent_h2h` only);
- a fork's guard record is `<guards dir>/<run>.guards.json`, schema `x73_void_guards_v1`.

**Still UNVERIFIED after the build:** any cross on the card (no lease was held); a real swap final loading in the
play tool at `15136b61` (§4.2 item 2: the load step checks it, and `cross load-check --seed 7351` can run it right
after the first swap launch); every guard on a real X73 fork.

## 2026-12-01, later: the cross holds on a planned batch with no row (the ONE look)

A fix to the build, blind (no X73 fork, game or read exists). It changes no number, class or rule of
[`PREREG.md`](PREREG.md) and edits none of its sections.

- **The exposure.** `main.h2h play-many` at the play pin exits 0 after dropping a batch whose ledger claim was
  voided while it played (by reading `play_planned` at `15136b61`). `cross drive` read at once, so the ONE look of
  §5.1 would have been spent on an `INCONCLUSIVE` read of a cross a re-run could have completed.
- **The fix, under §5.1's own words** ("exactly 16,000 completed pairs after the driver's resume"). While a planned
  cell's rows hold fewer pairs than planned and no read exists, `cross drive` and `cross read` exit 5, write only
  `<work dir>/incomplete_hold.json` and read nothing; a re-run of `drive` in the same work dir plays the missing
  batches and then reads. `--accept-incomplete` reads the cross as it stands (`INCONCLUSIVE`), only after an
  earlier hold in that work dir, and `drive` plays once more first. The reported cross holds the same way.
- **The window chain needs no change.** It HOLDs on any `drive` exit other than 0 or 6 and retries nothing, so
  exit 5 stops it with the look unspent. **The GO marker's `commit=` must be Amendment 1's commit or a
  descendant** (`git log -1 --format=%H -- PREREG.md` in this directory names it). The chain
  refuses a GO whose commit predates a change to `PREREG.md` or `x73_rule.py`, and it runs main's `main.x73`:
  Amendment 1's commit carries this fix (`git log -S incomplete_hold -- src/main/x73`), where a GO at
  `10168127c` would be refused.
- **A cell whose rows carry a voided pair or an aborted game has `ok: false` whatever its completed count.**
  §5.1 lists missing, not `OK` and other than exactly 16,000 completed pairs, and names no such row. **RULED and
  registered 2026-12-01: PREREG §16.1 (Amendment 1) adopts it**, as the A3 PREREG's §16.1 does for G-F. The play
  tool at `15136b61` cannot write such a row (its `src/main/h2h` differs from `333a73dd`'s in one test file;
  the check was executed at `333a73dd`), and a voided pair inside the planned batches already leaves a cell short
  of 16,000. So the two readings differ only for a row no registered play wrote, beside 16,000 completed pairs.
- **The hold itself is registered too:** PREREG §16.2 (Amendment 1) records that a planned batch with no row is a
  HOLD and that a read with a missing cell comes only from `--accept-incomplete` after an earlier hold.

Detail and exit codes: [`designs/tools/x73_tools.md`](../../../tools/x73_tools.md).
