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
