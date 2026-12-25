# The Rust core's VERSION, READING and LEGALITY — `BattleVersion`, `present()`, `legal_actions()` (M2)

<!-- ALWAYS-CURRENT (this tree OWNS what it holds; see the root CLAUDE.md). State the truth, never
narrate a change. The code is `src/rust_sim/src/version.rs` + `src/rust_sim/src/present/`; the
program is `designs/endstate/program_rust_core.md` §2 M2. -->

The Rust Core Program's M2 (`gen3_core_version_v1`, `gen3_core_present_v1`, `gen3_core_search_v1`).
Built alongside the Python path: **training reads none of it** (§6 of the program — the cutover is
M6); SEARCH runs on it (§4 below — its one successor road since the deletion pass, program §4 M2).

| | |
|---|---|
| **Version** | `src/rust_sim/src/version.rs` — `BattleVersion`, `SideStream`, `Origin`, `parse_matches_step`, `streams_equal`; its engine is `src/rust_sim/src/engine.rs` |
| **Reading** | `src/rust_sim/src/present/` — `BoardReading` (poke-env's `Battle` + `Pokemon` for one side), `present()`, `legal_actions()` / `mask()`, `check_view()` (the board audit), `tables.rs` (GENERATED from poke-env) |
| **Python transport** | `src/agents/battle/core_view.py` (a `LiveView` / `LegalActions` from the core's JSON — no rule applied) |
| **Gates** | `cargo test` (`present::tests` one pin per rule, `tests/version_test.rs`, `tests/engine_split_test.rs`); `src/agents/battle/core_corpus_test.py` (`sim`: the engine board audit at every decision of the commit corpus, `parse == step`); the three search gates with `core` as a road (§5). (`rust_core_present_test.py` — every rule against poke-env ITSELF — and slice V (`rust_core_parity_views.py`, COMMIT + MILESTONE) were DELETED in P6 slice 6c.) |

---

## 1. The interface rule — the view is built from ONE SIDE'S STREAM, the board is a REFEREE

`present(reading: &BoardReading) -> OneSidedView` has **no board parameter**. A
`BoardReading` is built only from one side's lines (its protocol + its own `|request|`s, each
`Line::parse` of the shipped text), so a board-derived fact cannot reach the view by construction —
a training-only leak does not compile. The omniscient board is used in exactly two places, both
outside the view:

* **the audit** — `check_view(view, board, side, dex, pp_synced) -> Audit` asserts every SIM-FACT
  field of a view against the engine (`BattleVersion::audit`); `core_events --views` runs it at every decision (`core_corpus_test.py` replays it);
* **the step path's owner truth** — on a CORE session (source recording on: the parity replay) each
  shipped line carries its source record's action SCOPE (`BridgeSession::side_scopes`), which the
  native window record keeps and the parse-reproduces-step gate holds the line-order owner to. It
  carries no LINE: every version folds `parse(render)`, the one observation path (program §6c) —
  the typed-at-source shortcut and its integrity mode are DELETED (program §4 M4 row).

## 2. `BattleVersion`

A battle is a chain of immutable versions, one per decision boundary: `parent: Option<Arc<…>>`
(history; a fork is an `Arc` clone), per side a `SideStream` (the `BoardReading` + M1's event `Reader`),
the transition's per-side `CoreEvent`s, a memoized per-side view (`OnceLock`), its `Origin`, and — on
a step-built version only — the ENGINE (`engine::Engine`, the referee and the stepper).

**The engine is not the transport** (`gen3_core_engine_split_v1`, the pre-M3 hand-off). A
`BridgeSession` is an `Engine` (the `Battle`, the `FullBattleDriver` turn loop, the open boundary, the
requests as TYPED values — `engine::Request`) wrapped in a TRANSPORT (the per-side chunks with their
reframe + HP-privacy fold, the `|request|` JSON as shipped, the command queue, the committed `script`
and the seed anchors). The engine advances over a caller-owned command queue and reports every
emission to an `EngineSink`; the transport is that sink for `sim_bridge` (byte-identical — the
41-battle transcript gate). A version owns the ENGINE only: a fork clones it and wraps the clone in a
FRESH transport (`BridgeSession::resume` — no chunks, no script, no seed anchors; the outstanding
requests' issued bytes SHARED with the engine, which rendered each once at issue) for as long as it is being driven.

| constructor | origin | what |
|---|---|---|
| `root(sess, names, teams, want)` / `root_with(…, trackers)` | `Step` | a fork tree's root: every line `sess` shipped is folded from its TEXT, then the transport is dropped; `want` names the sides that carry a stream (a search reads one) |
| `fork_session()` / `step(cmds, dex)` / `step_with(f)` / `child(sess)` | `Step` | a FORK: an engine clone in a fresh transport, driven, its lines folded from their TEXT; the child keeps the engine |
| `observe_root(&sess, …)` / `observe(&sess)` | `Observed` | a LINEAR replay OBSERVING a session the caller drives (the parity harness): no engine, no copy; the caller's session is the referee (`audit_on(side, board, dex)`) |
| `parse_root` / `parse_step` / `parse_advance` / `parse_advance_lean` | `Parse` | ONE side's text, no engine — what a real server sends |

**The gate** — `parse_matches_step(step_built, parse_built, side)`: the whole board reading (the
`BoardReading`), the transition's events and the view equal, version by version. `core_events` runs it at
every step of every corpus battle (both sides), and `tests/version_test.rs` pins the properties one
battle can show: the chain equals its parse twin; a fork leaves its parent untouched; a fork chain
equals the observed linear replay; a fork's transport carries the engine and NO wire history, its
requests rendered to the parent wire's bytes; a NON-recording fork (a search tree's: no scopes, owners
by line order) folds the same stream as a recording one (with teeth); the audit
passes the truth and catches a tampered view; a parse-built version refuses to step or audit.
`tests/engine_split_test.rs` pins the split itself on the trapping golden and a disabled-move reject:
at every boundary the typed request renders the shipped bytes, and a resumed engine clone emits the
same chunks and commits as the full session it was cloned from.

**Errors are typed** (`gen3_core_error_v1`, `src/rust_sim/src/core_error.rs`). Every fallible core
call returns `CoreResult<T>`; a `CoreError` is one of three things, never an undifferentiated string:

| variant | means | example |
|---|---|---|
| `Refusal { exc: PyExc, msg }` | the input is one poke-env REFUSES, and the core refuses it with the SAME Python exception class (`KeyError`, `ValueError`, `IndexError`, `AssertionError`, `RuntimeError`, `NotImplementedError`, `UnknownMessageType`, `UnsupportedMessageType`) | `\|gen\|4` → `RuntimeError`; an unknown keyword → `UnknownMessageType`; `\|turn\|two` → `ValueError` |
| `Malformed(msg)` | input no protocol can carry (an undecodable request, a record that does not parse, a choice naming nothing, a client re-sending a refused choice) | `\|request\|{"side":` |
| `Fault(msg)` | the core contradicting itself (a gate disagreement, a conservation miss, a version asked for what its origin cannot do, an upstream engine desync) — a BUG | `parse_matches_step` failing |

The message is the pre-`CoreError` string byte for byte (`From<CoreError> for String` at the
transport boundary), so `sim_bridge`'s `__ERR__` frames are unchanged. The engine's fatal condition is
typed too (`Engine::fatal_error`). **The class is what the core reports**:
`rust_core_present_test.py::test_refusals_raise_the_same_class` (deleted in P6 slice 6c) fed each refusing line to poke-env and
to the core (`core_events --present-stream` reports `core_error {kind, class, message}`) and required
the same class; the Rust pins are `core_error::tests` and `present/tests.rs::a_line_poke_env_would_raise_on_is_refused`.

## 3. `present()` — the TRUE reading; poke-env's mistakes are FINDINGS, never rules

🚨 **Parity with poke-env is not the goal; truth is** (owner directive, 2026-09-23). `present()`
applies every poke-env PRESENTATION rule (slot order, the sighting-count PP, the volatile lifecycle,
item / ability disclosure, the opponent's hidden spread, weather and screen turns, the legality
parse — V1–V9, V11–V15, V17, each NAMED, applied at one site, pinned by a Rust unit test (and, until P6 slice 6c, by a
scenario replayed through poke-env itself, `rust_core_present_test.py`); the table is in
`src/rust_sim/src/present/mod.rs`). Where poke-env is WRONG about a sim fact the stream can
establish, `present()` carries the TRUTH and **never a rule whose only purpose is to reproduce the
mistake**; the disagreement was a FINDING in `agents/battle/poke_env_findings.py` (deleted in P6 slice 6c with every comparison of
the core against poke-env): one field, a VALUE-AWARE predicate, the reproduction, the truth's source, whether it reaches
the obs. Every such comparison (slice V's core column, the present pins, the one-sided fuzz gate's core road) routed a
field difference through it — a difference no finding explained was a divergence, and a finding that stopped firing failed
the pin that expected it. The disagreements are now recorded in this section only; the TRUTH is held by the engine board
audit, not by a second reading. **The fork is not fixed
from M2**: fixing it moves the training-input boundary, the owner's call; when it lands, the entry is
deleted and the check tightens.

**The registry is EMPTY.** M2 registered three findings; all three were FIXED in the fork as
`gen3_pe_reading_fixes_v1` (2026-09-24, a TRAINING-INPUT change, `designs/CHANGELOG.md`) and their
entries deleted, so every comparison of the core against poke-env is now exact:

| was | field | upstream poke-env read | the truth (source) — what both read now | fork fix |
|---|---|---|---|---|
| **PE-V10** | `boosts` | a fainted mon kept its stages until switched out | none — the faint's `clearVolatile` zeroes them (`sim/pokemon.ts`; the Rust board) | `Pokemon.faint` clears them |
| **PE-R1b** | `status_counter` | +1 per `\|turn\|` while active — ONE AHEAD for a mon that entered after the residual, ONE BEHIND at a decision between the residual and the next `\|turn\|`; frozen at a faint | the toxic STAGE: residual `[from] psn` chips since the switch-in, cap 15 (`data/conditions.ts` `tox`; the Rust board's `Toxic(stage)`) | `Pokemon.note_residual_chip` from the `-damage` handler; `Battle.switch` resets it; `end_turn` no longer ticks |
| **PE-V16** | `volatiles` | a damaging Fire move of the holder's own ENDED Flash Fire (`Pokemon.moved`, any gen) | `flashfire` lasts until the holder leaves the field (`data/abilities.ts`; the Rust board, probe-verified) | the branch in `Pokemon.moved` removed |

All three reached the obs (the fainted active's stages in `active_context`, the per-mon toxic slot,
the `flashfire` volatile slot). The fork and its pin tests are deleted (T27 P6 slices 6e / 6d-2), as are the
`rust_core_present_test.py` that asserted the two readings EQUAL at the truth (6c) and the view road, which
reproduced poke-env and followed; this crate's `present::tests` pin the truth.

**The CALLED-MOVE class — fixed in the fork AND mirrored here (`gen3_called_move_reading_v1`).**
gen3's `useMoveInner` announces a move another move called in the BARE form
`|move|<user>|<called>|<target>|[from] <Caller>` and `attrLastMove` may append `[still]` (which blanks
the target), `[miss]` (twice, seen) or `[notarget]` after it. Upstream poke-env knew only the
modern `[from]move: Metronome`, so a Metronome / Assist / Nature Power call RAISED `Unhandled move
message format` (a live ladder game lost on the timer), and a `[still]`-blanked one was silently
added to the actor's OWN moveset. The truth, from the sim: the called move is not the actor's
(Metronome draws from the dex, Assist from a teammate, Nature Power is always Swift in gen 3), is
not revealed, and costs no PP anywhere — gen 3 charges no Pressure for a sourced move (measured:
Metronome's PP is the same against a Pressure foe). `GEN3_BARE_MOVE_CALLERS` joins the random
callers to the Magic Coat / Mirror Move / Snatch branch, and `_canonical_from_tail` puts a
multi-flag tail in the order the single-pass strip consumes; `BoardReading::move_line` mirrors both
(`is_gen3_bare_move_caller`, `canonical_from_tail`). Every shape is one the real sim emitted
(`harness/probe_called_move_shapes.js`: 1,500 battles, 25,419 sourced `|move|` lines, 31 shapes);
pins: `poke_env/battle/called_move_reading_test.py` (23 fail on upstream), `present::called_move_tests`,
`rust_core_present_test.py` (deleted in P6 slice 6c), and the node-bridge battle `agents/battle/called_move_bridge_integration_test.py`
(both players encode every decision; p2's reading of p1's caller PP equals p1's own `|request|`).
Not a training-input change: every line it changes used to raise (or, for the `[still]` shape, only
Metronome / Assist / Nature Power reach it — none is on a pool team or engine-playable).

**The full-name caller tag (`gen3_called_move_tag_v2`, not a training-input change).** Showdown master's
gen3 names the caller in full, `[from] move: <Caller>` (upstream `202b6b385`, 2026-11-10; on the public
server from 2026-11-13 by our banked replays), for Sleep Talk, Metronome, Nature Power, Mirror Move and
Assist; the pin and our simulator write `[from] <Caller>`. `BoardReading::move_line` rewrites the full-name
form of the four callers whose called move is not the user's own to the bare form
(`gen3_caller_bare_tag`) before the generic `[from] move:` branch, which refused Mirror Move and Assist
and looked the caller up in the moveset (a refusal when the caller was itself called: Metronome -> Nature
Power -> Swift); Sleep Talk keeps its branch (bare is rewritten to full, as before). Magic Coat, Snatch and
Pursuit are still written bare by master; their full-name spelling, which no engine prints, is rewritten the same
way, so an upstream change of those three cannot refuse a Pursuit (no Pressure rule rides them). ONE reading for both
forms but for Pressure, below: `tests/called_move_tag_forms_test.rs` reads master's own streams
(`harness/probe_called_move_tags.js`, one battle per caller, both seats) in both forms;
`present::called_move_tests` pins the moveset.

**Master's Pressure rule for a called move (`gen3_called_move_pressure_v1`, not a training-input change).**
Master charges the CALLER's move one more PP when the called move is aimed at a Pressure Pokemon (upstream
`9b5c760fc`, 2026-10-01; measured on master's simulator: Sleep Talk 16 -> 14 after calling Return into a
Pressure Zapdos); the pin charges a called move nothing. The tag change is the LATER upstream commit, so a
line in master's form says the stream follows master's rule: `move_line` charges the caller's move (when
the user holds it; a caller that was itself called has no slot, as in the sim) by the predicate an unsourced
move uses (`pressure_on`), for a full-name tag only. The bare form keeps the pinned rule, byte for byte.
The test above holds the Pressure holder's reading of the opponent's caller PP equal to the caller's own
`|request|` at every decision in master's form, to one PP per use in the pinned form, and everything else
equal. **The window this cannot repair:** a public stream from the day the server took the Pressure change
(upstream 2026-10-01; a replay holds no PP, so the deployment day cannot be read from one) to the tag
change (upstream 2026-11-10; first seen in our banked replays on 2026-11-13) carries master's rule in the
BARE form, so its opponent caller PP still reads one too high per called move aimed at the viewer's
Pressure Pokemon. Our own PP is the request's and is right in every form.

**Knock Off on master (`gen3_knock_off_switch_in_v1`, not a training-input change).** On master (upstream
`41898849e`, 2026-10-09) a Pokemon that was ever hit by Knock Off can take a new item (Thief, Covet, Trick)
and loses it at every switch-in with NO `-enditem` line: only `-hint|In Gens 3-4, Knock Off makes a Pokémon
lose its held item every time it switches in.` precedes the switch. `PMon::knocked_off` is set by the
`-enditem|…|[from] move: Knock Off` line and `PMon::switch_in` clears the item, so the reading follows the
simulator without depending on the hint's wording. On the pin a knocked-off Pokemon can never take an item
(`setItem` refuses), so it already enters holding nothing: the rule changes no pinned reading. Pin:
`present::knock_off_tests` (a public replay's lines; 16 banked replays hold the hint). Found by
`main.live.sim_scan` comparing the reading with master's simulator.

**The live-reader reading fixes (`gen3_live_reader_reading_v1`, 2026-10-19, a TRAINING-INPUT
change).** Five more places where the reading (poke-env's, mirrored) disagreed with a sim fact the
stream establishes; each is fixed at its source and pinned on a REAL player stream of the pinned
Showdown (`harness/probe_live_reader_reading.js` →
`tests/vectors/live_reader_reading/`, read by `present::live_reader_reading_tests`; each pin failed
before its fix):

| class | the old reading | the truth (source) | the fix |
|---|---|---|---|
| a Mimic / Transform copy of HIDDEN POWER | the copy kept the bare `hiddenpower` (the `-activate…\|move: Mimic\|Hidden Power` line names no type), so the move-type cell and `own_hp_typed_id` read it untyped | the sim types Hidden Power by its USER (`sim/pokemon.ts`: the request's `hiddenpower<type>`; neither Mimic nor `transformInto` copies `hpType`) | `PMon::learn_move` types a still-bare own Hidden Power from the request id; the Mimic overlay is KEYED by `retrieve_id` like every base move |
| a pending YAWN when the target sleeps another way | any `hp slp` token (Rest's `-heal …\|slp`) ended it | the `yawn` volatile ends only at its own residual `-end …\|move: Yawn\|[silent]` (`data/moves.ts`), so a Rest + Chesto Berry mon still falls asleep | `set_hp_status` no longer ends it |
| a move CALLED by Sleep Talk into Pressure | charged the caller a second, Pressure PP | gen 3 charges no Pressure for a sourced move (`data/mods/gen3/scripts.ts` `useMoveInner`) | the called-move branch of `move_line` charges none |
| `-activate\|<mon>\|item: Focus Band` | started an effect only; the item stayed unknown | the band is disclosed (not consumed) | `activate` sets the item, public |
| `-activate\|<target>\|move: Spite\|<move>\|<n>` / Lock-On / Mind Reader | Spite cut nothing; MIND_READER ended at the next `\|turn\|`, LOCK_ON only at a switch-out | Spite cuts `n` PP; both moves add `lockon` (`duration: 2`, silent end at the residual of the turn after) | `activate` cuts the PP; `PMon::upkeep` ends both at the second `\|upkeep\|` |

The first four are reachable in training (the engine plays Mimic, Yawn, Rest, Chesto Berry, Sleep
Talk, Pressure and Focus Band); Spite, Lock-On and Mind Reader fail loud in the engine, so those
three reach only live and replay reads.

**Not findings — INFORMATION LIMITS**, read as poke-env reads them because no client can know
better: V15 (an own mon the current request did not re-sync holds the sighting count of its PP,
which lags an un-announced Pressure deduction — the audit checks it can only lag), V14 / R4 (a
Transformed own mon's copied ability; a gen-3 request states neither) and **R4b**, an UNSTATED
SKILL SWAP: gen 3 prints `|-activate|<user>|Skill Swap|||[of] <target>` with both names empty
(`sim/battle.ts` `skillSwap`, `gen <= 4`) and its request carries only `baseAbility`, so the reading
swaps only when it knows both abilities; against an unrevealed foe ability our own mon keeps reading
its SET ability while the sim holds the foe's. The audit applies R4b exactly there (the engine's
ability is not the set's and the view still reads the set's), counts it in `rules_fired`, and
checks every other field (`tests/version_test.rs::the_audit_applies_the_unstated_skill_swap_limit`;
found by the trackers fuzz, `procedural_51321` turn 3). Explosion's PP (7 vs 6) is V15.

**A BENCHED badly-poisoned mon's counter — RESOLVED, both sides right** (was UNRESOLVED). The sim
keeps the stage the mon left with in `effectState.stage`; poke-env and the view read 0. The stored
value is a DEAD STORE: in the pinned Showdown its only reader is `tox.onResidual`, which runs for
ACTIVE mons only (`fieldEvent('Residual')`), and every entry runs `tox.onSwitchIn` (stage = 0)
before any residual (gen 3 inherits `tox` unchanged through gen 4's mod, whose `runSwitch` fires
`runEvent('SwitchIn')`); no other code reads `.stage`. So 0 is the benched mon's stage in every
respect that can act — the next chip after its re-entry is 1/16 — and it is what the obs should
hold (the damage op prices the next tick as `(stage + 1) / 16` on EVERY slot, benched included). It
is not an information limit (the chips are on the stream); the audit now CHECKS it
(`status_counter[tox-benched]`: a benched badly-poisoned mon reads 0).

The board audit (`check_view`) checks every SIM-FACT field against the engine at the truth — the
three fixed findings' fields and the benched toxic stage included (Flash Fire joined the audited
volatiles) — and names what it cannot check (V9, V14, V15) in `rules_fired`.

**Ingrain and Nightmare are audited in both directions** since `gen3_b5_moves_v1` modeled the two moves: the engine
holds both in `search::volatile_names`, and `version_test.rs::the_audit_catches_a_view_that_reports_an_ingrain_or_nightmare_the_engine_does_not_hold`
pins the reporting direction. Their READING is pinned on the sim's own emission strings
(`present::tests::ingrain_and_nightmare_are_read_off_the_sims_own_lines_…`: `-start|…|move: Ingrain`, `-start|…|Nightmare`,
the silent `-end` on waking, the switch-out clear).

**What a protocol line has revealed** (`gen3_obs_facts_v1`; rules V18 / V19): `PMove.seen`
(`moved(reveal)`), `PMon.item_public` (`set_item`, `-enditem`, a Trick swap) and `ability_public`
(`set_ability`; the request path writes through `set_ability_from_request`, the oracle overlay too, so
neither reads as a reveal), and `BoardReading.upkeep_turn` (an `|upkeep|`, read before
`BATTLE_IGNORED`); the view carries `MoveView.seen`, `MonView.item_public` / `ability_public` and
`OneSidedView.residual_done`.

**What the move fired against** (`gen3_hp_fire_time_target_v1`, F-M5-1): the `|move|` handler's damaging-move capture
(`DamagingMoveRead`, poke-env's `DamagingMoveEvent`) also snapshots the target's TYPES and ABILITY and whether the USER
is transformed, at the line — a later faint / switch-out clears a Transform overlay, so the next decision's board is
not the board the hit landed on. It also snapshots whether the target holds the `foresight` volatile
(`target_foresight`, `gen3_hp_foresight_v1`): Foresight / Odor Sleuth lift a Ghost's Fighting immunity. `MonView.transformed` (`Pokemon.transformed`) is on the Rust view only — not in
`OneSidedView::json`, so the Python `LivePokemon` shape is unchanged; the Hidden-Power belief reads both
(`designs/rust_sim/trackers.md` §5).

`legal_actions()` is `LegalActions.from_battle` over the raw `|request|` (the `BoardReading` keeps its
text) and `mask()` the 11-dim mask; until P6 slice 6c slice V compared both to `Gen3ActionMasker` on every decision (deleted; the cargo `present::tests` pin the legality rules).

**The poke-env data the reading consults is FROZEN, Rust-owned source** (P1 of the poke-env retirement, T27,
2026-10-07): `tables.rs` was GENERATED from poke-env's pokedex, move table, `Effect` lifecycle sets, `SideCondition`,
type names and ignore set by a Python generator that imported poke-env (deleted, with its freshness test). The rows are
edited directly, nothing re-derives them from the fork (retired in P6), and the per-rule pins in `present/tests.rs` plus
the engine-truth audit are the checks.

## 4. Search on the core

`search_driver`'s `open_root` takes `core: "text"` (the one path; `"typed"` is REFUSED — the typed
shortcut is deleted, program §4 M4) and `side` (the one stream a tree folds); a core root is a
`BattleVersion`, and every `expand_many` arm's successor IS a version (`NodeState::Core`). Per arm
and wanted side it returns, with `rows` (what SEARCH sends, `gen3_core_encoder_v1`),
`core_pN = {mid, row, mask, tokens}` — the leaf's observation ENCODED on its version (the tree folds
the trackers: `open_root`'s `trackers`), its mask and its choice tokens (`present::choice_tokens`),
`row: null` where the side does not decide — and search wraps the row with `np.frombuffer`
(`designs/rust_sim/encoder.md` §5); no Python tracker, view or encoder touches the successor.
Without `rows` it returns the M2 payload `core_pN = {view, legal, request, events (the readings),
mid}` (no Python consumer since `CoreSuccessorFactory`'s deletion, program §4 M4 row).

* **D10 — a leaf AT the intermediate decision.** An arm whose ply opens a second decision (a KO's
  replacement, a refused trapped switch) returns the version AT that decision (`mid`), built from
  the engine snapshot `resolve_turn_capturing(Capture { sessions: true })` takes there; the child
  node IS that leaf. So a forced switch is a NON-BRANCHABLE node on the core road, where the old
  (deleted) protocol / view roads expanded a D10 node from end-of-turn with the intermediate tokens
  — a semantic difference at depth ≥ 2, recorded as a finding (§6).
* **`recorded_exact` is REFUSED on core** (`resolve_turn_exact` has no production consumer on this
  path and no capture rule).
* **The INTEGRITY mode is DELETED** with the typed shortcut (its only job was typed == text):
  `expand_many` REFUSES an `integrity` key, and `--search-integrity` / `--core-path` are gone
  (`designs/deleted_flags.md`). Every battery row is stamped `materializer: "core"` and `core_path:
  "text"` (so a row stays comparable to the rows written before the deletions).
* **The core is the ONLY road.** The protocol and view roads, `SearchConfig.materializer` and
  `--materializer` are deleted (program §4 M2 rows; `designs/deleted_flags.md`); search is rust-only.

## 5. The gates, and what each proves

| gate | proves |
|---|---|
| `core_corpus_test.py` (`sim`, via `core_events --views`) | at every decision of the 12 recorded battles, both viewers: the board audit (`present::audit::check_view` — the view against the omniscient engine) finds no divergence, and parse == step at every version. Slice V (`rust_core_parity_views.py`: `present()` + `legal_actions()` + the mask == the `LiveView` / `LegalActions` training builds, type-strict, COMMIT + MILESTONE) was DELETED in P6 slice 6c |
| ~~`core_row_parity_fuzz_test.py`~~ (deleted in P6 slice 6c) | was: on real bridge battles, search's encoded arm rows (D10 leaves included) == the poke-env replay's successor rows, byte for byte. Search's rows now have no second reading; `tests/encoder_test.rs` holds step-built == parse-built bytes |
| `search_test.py` | the core road's wiring: a deeper ply branches from its parent's driver node; an arm with no core payload RAISES; every root opens `core="text"` with the trackers; search is rust-only |

## 6. Measurements and findings

Record: [`designs/research_state/measurements/rust_core_m2_2026-09-23/`](../research_state/measurements/rust_core_m2_2026-09-23/README.md)
(interleaved, one binary or road per process, the load stated with every table).

* **Slice V with the core column** (at `969c4e30` — the code of `9f77695d`, before its rebase onto main): MILESTONE 142,360 decisions, 81.7 M field
  comparisons, 26.2 M board-audit checks, **0 divergences**; COMMIT 1,838 decisions, 0. The
  findings' rates per 1,000 decisions then (pool · `production` policy · procedural): PE-V10 4.64 ·
  12.27 · 6.45; PE-R1b 2.69 · 0.58 · 6.04; PE-V16 0 · 0 · 0.
* **Slice V with the registry EMPTY** (at `c97358e8`, `gen3_pe_reading_fixes_v1`,
  [`../research_state/measurements/pe_reading_fixes_2026-09-24/`](../research_state/measurements/pe_reading_fixes_2026-09-24/README.md)):
  MILESTONE 142,410 decisions, 81.7 M field comparisons, 26.3 M board-audit checks (the benched
  toxic stage now among them), **0 divergences, 0 findings**; COMMIT 1,838 decisions, 0; procedural
  (seed 23, 29,783 decisions) the core column clean, findings `{}`.
* **The core road's cost**: 1.41× the view road's Rust `expand_many` per successor [1.36, 1.48], and
  the whole searched decision 0.926× [0.920, 0.944] at wide B.
* **The typed shortcut saves nothing measurable** (fold typed/text 1.019× [0.983, 1.316]; −0.1 % of
  the decision wall) — the program's §6 records the recommendation to delete it.
* **Findings** — the D10 leaf is the version AT the intermediate decision, so a forced switch is a
  non-branchable node on the core road where the old roads expanded it from end-of-turn with the
  intermediate tokens (a depth ≥ 2 difference, not a parity break: the gates' depth-1 decisions
  agree); `recorded_exact` is refused on core.

---

## Moved from the leaf (2026-10-10)

> Moved VERBATIM from `src/rust_sim/CLAUDE.md` in the 2026-10-10 leaf cleanup (links re-based;
> statements found FALSE against the code were corrected in place, each saying so). The leaf keeps a
> one-line pointer here. Frozen original: `designs/research_state/claude_md_archive/src_rust_sim_CLAUDE_2026-10-10.md`.

### The core's VERSION and READING — M2 (`gen3_core_version_v1`, `gen3_core_present_v1`)

**`present(reading)` takes NO BOARD** — the view is built from one side's stream alone, so a
board fact cannot reach it by construction; the omniscient board is a REFEREE (`check_view`, the
audit `core_corpus_test.py` replays). 🚨 **Every version folds `parse(render)`** — the one observation path (program
§6c); the typed-at-source shortcut and its integrity mode are DELETED (program §4 M4 row). A core
session's lines carry only the engine's SCOPE (`BridgeSession::side_scopes`, the owner truth). 🚨 **`present()` is the TRUE reading — parity with poke-env was never the goal.** Where
poke-env was wrong about a sim fact the stream establishes, the view carries the truth and the
disagreement was a registered FINDING (`agents/battle/poke_env_findings.py`, deleted in P6 slice 6c — one field, a
value-aware predicate, the reproduction, whether it reached the obs; EMPTY since M2's three,
PE-V10 / PE-R1b / PE-V16, were fixed in the fork as `gen3_pe_reading_fixes_v1`); never add a rule
whose only purpose is to reproduce a poke-env mistake, and the fork is deleted (T27 P6), so there is nothing to fix there. Search runs on it:
every successor is a `BattleVersion` (`search_driver`'s `open_root` `core: "text"` / `side`; the
protocol / view roads are deleted, program §4 M2). Contract, the rules, the search road, the
gates: [`designs/rust_sim/present.md`](present.md).

🚨 **The poke-env tables are FROZEN, Rust-owned source** (P1 of the poke-env retirement; they were GENERATED from
poke-env's data by a Python generator that imported it, now deleted): edit `present/tables.rs` directly. Nothing
re-derives them from the fork any more, so a change to the fork's data (none is planned: it is retired in P6) is NOT
picked up — the engine-truth audit and the per-rule pins are the checks.

🚨 **A TRAINING SESSION BUILDS NO CORE RECORDING unless asked.** A reader opts in (`new_core`).
The one exception is OPT-IN per battle: START's `core_obs` key makes the child fold a PARSE chain with
trackers per requested side (its own `present()` reading) and ship
`__OBS__` rows (`designs/rust_sim/encoder.md` §5a); absent, not one byte changes.
