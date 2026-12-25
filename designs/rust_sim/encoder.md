# The Rust core's ENCODER — the observation row on the version (M4)

<!-- ALWAYS-CURRENT (this tree OWNS what it holds; see the root CLAUDE.md). State the truth, never
narrate a change. The code is `src/rust_sim/src/encoder/`; the program is
`designs/endstate/program_rust_core.md` §2 M4. -->

The Rust Core Program's M4 (`gen3_core_encoder_v1`, `gen3_core_obs_layout_v1`,
`gen3_core_obs_wire_v1`, `gen3_core_parity_obs_v1`) and the M6 cutover's Rust half
(`gen3_bridge_core_obs_v1`, `gen3_core_parse_obs_gate_v1`). Built alongside the Python path: **training
reads it only through `sim_bridge`'s OPT-IN core observation mode (§5a), which the Python env turns on
under its own flag, default OFF** — with the flag off, no training byte changes.

| | |
|---|---|
| **Encoder** | `src/rust_sim/src/encoder/mod.rs` (`encode`, `encode_slice`, `prefill`, the active context, global env, board, pair history and event-window writers), `slot.rs` (the 122-dim per-mon slot; `populated_slot` is the ONE writer of a populated slot), `hypothesis.rs` (X5's hypothesis row, §10), `oracle.rs` (the diagnostic ORACLE REVEAL, §11), `data.rs` (the dex / prior tables, read from `data/pokemon/`), `layout.rs` (Rust-OWNED source, §4), `wire.rs` (the row on the wire) |
| **Version** | `BattleVersion::encode(side, &mut [f32; OBS_DIM])` — the side's reading, its view, its legality, its TRACKERS (required) |
| **Python** | `agents/observation/constants.py` (the layout the MODEL reads, held equal to `layout.rs` by `rust_core_obs_layout_test.py`), `agents/battle/core_obs.py` (`wrap_row` / `check_row`), `agents/battle/core_replay.py` (`run_core`: `core_events --obs` from Python) |
| **Bridge** | `src/rust_sim/src/bin/sim_bridge.rs` — the `core_obs` START key and the `__OBS__` frame (§5a) |
| **Gates** | `core_corpus_test.py` (the commit corpus through `core_events --obs`: the PARSE chain's row, §6, fully-written rows), the obs golden (`golden_obs_core_test.py`), the four checks of §6a, `rust_core_obs_layout_test.py`, `core_obs_test.py`, `cargo test` (`encoder::tests`, `tests/encoder_test.rs`, `tests/sim_bridge_core_obs_test.rs`) |

---

## 1. What it is

`encode(inputs, out)` is `Gen3ObservationEncoder.encode(battle, hp_tracker, legal, progress_clock,
recency, pair_history, event_window)` — the call the deleted Python `Gen3Env.embed_battle` made for the trainee — over
the core's reading of ONE side's stream. It reads the same two surfaces the Python encoder reads:

* the **view** (`present()`, the `LiveView`): species / base stats, status, HP fraction, counters,
  spread, protect streak, boosts, volatiles, weather, side conditions, fainted counts;
* the **raw reading** (`BoardReading`'s `PMon`, poke-env's `Pokemon`): the item and consumed item,
  the types (`type_1` / `type_2`, temporary types included), the ability, the moveset (sorted by
  `Move.id`, the category from poke-env's pre-split table), the active mon's request-slot moves;

plus the legality (`LegalActions`: the request-order move block, the trapping bits) and the side's
**trackers** (M3: the HP belief, the progress clock, recency, pair history, the event window, the
wish and sleep folds). A stream built without trackers REFUSES to encode (a structurally-zero
tracker block is never written silently).

🚨 **The encoder never fixes semantics.** Every value is what the reading and the trackers hold. A
fact that is wrong there (the M3 loss catalogue's GIGO: stat drops recorded as rises, a Protect
block as a hit, …) is fixed THERE, in both languages, the same day — the encoder reproduces it.

## 2. Float exactness — the gate is BYTES

Each cell is the Python float expression evaluated in f64 in the SAME order, rounded ONCE to f32 at
the write (numpy's float32 assignment is round-to-nearest; so is `as f32`). Where the Python code
compares against an already-stored float32 (the volatile block's `max(vec[idx], value)`), the Rust
code compares against the f32 cell too. The clamps keep Python's argument order (`max(-1.0,
min(1.0, x))`: the first extreme wins). Logs (`ln` of the clock scalars) call the same libm the
Python `math` module calls on this box. The committed constants — `SAT_LUT`, `LOG_MAX_TURNS`, the
sleep tables — are written by the generator with `repr`, so each literal parses to the exact f64.
Slice O compares the float32 rows by BYTES (`tobytes()`), stricter than `np.array_equal`: a `-0.0`
for a `0.0` is a divergence.

## 3. Every cell is WRITTEN — the NaN poison

Test and fuzz builds (`debug_assertions` or the `emission-selfcheck` feature — `cargo test`, the
`selfcheck` profile every pytest session and fuzzer runs) fill the row with NaN before encoding;
release builds zero-fill (`encoder::prefill`, `NAN_POISON`). A slot, block or appended tail cell no
branch wrote reads NaN and fails `core_corpus_test.py` (slice O's byte compare did, until P6 slice 6c) and
`tests/encoder_test.rs::every_cell_is_written_at_every_decision_under_the_nan_poison` (teeth: removing
the active-flag write fails it at cells 121 / 243 / 853). **The honest limit:** each sub-encoder zeroes
its own sub-block first (Python's `np.zeros` per sub-encoder), so a skipped cell INSIDE a sub-block
reads 0, not NaN — that class is caught by the byte gate against the Python value, not by the poison.

## 4. The layout is Rust-OWNED source (since P6 slice 6d-2)

`src/rust_sim/src/encoder/layout.rs` holds every offset and dim, `EventCol`, the event-type and item-transition ids,
the volatile slot table (`VOLATILE_SLOTS`, `VOLATILE_TO_SLOT`, `NOT_A_VOLATILE`, `CANT_REASONS_LIVE`), the faint-cause
vocabulary, `TYPE_TO_IDX`, the status / weather / screen maps, the saturation LUT, the sleep-wake tables, the protect
floor, the pre-split category map and the five categorical VOCABULARIES (`VOCAB_SPECIES` / `_MOVES` / `_ITEMS` / `_ABILITIES` /
`_TYPES`, the rows of the model's embedding tables; `data::tables()` REFUSES to load a dex num at or past its bound, and every
categorical id the encoder writes is read out of those tables, so no id can reach a row out of range:
`gen3_vocab_bounds_v1`). It was RENDERED from the Python encoder's constants and internals until T27 P6
slice 6d-2 (2026-10-08) deleted the Python encoder's encode path (the generator module is gone); it is now edited DIRECTLY (the P1 precedent for `core_events/schema.rs` and `present/tables.rs`), and its
header says so.

What the MODEL reads still lives in Python — `agents/observation/constants.py` (the extractor slices by those offsets),
`gen3_effects.VOLATILE_SLOTS` / `CANT_REASONS_LIVE`, the faint-cause vocabulary (`agents/battle/faint_causes.py`),
`TypeEncoder.TYPE_TO_IDX`, `pokemon._STATUS_STR_IDX` — so the two must agree. `rust_core_obs_layout_test.py` (routine)
PARSES `layout.rs` and holds every value both sides carry EQUAL: every shared `usize` constant (108 on 2026-10-08,
asserted ≥ 100 and to include the eight block offsets and `OBS_DIM == OFFSET_OBS_FACTS + OBS_FACTS_DIM ==
Gen3ObservationEncoder.dimension`), `EventCol`, `EVENT_STATUS_IDS`, the obs-facts tables and those vocabularies. A
layout change is therefore a TWO-place edit (`layout.rs` + `constants.py`, or the vocabulary) that the gate refuses
until both sides move. The tables only the encoder reads (the LUT, the wake tables, the weather map, …) have no
Python twin any more. The dex and prior tables are NOT in the layout: `data.rs` reads
`data/pokemon/{species,items,abilities,moves,ability_priors,natures}.json` at runtime exactly as the facade does, so a
`tools/` regeneration reaches both readers.
A species / item / ability / move row with no numeric `num` is a LOAD ERROR on both sides (`data.rs::num_of`; `gen3_data._base.load_dex_json`) — neither reads a missing `num` as 0 any more (F-X5-5; no shipped row trips it).

**A HELD item the data does not know refuses the decision, with six declared exceptions (`gen3_ereader_berries_v1`,
not a training-input change).** `slot.rs::item` raises `Unrecognized item` for any held item absent from
`gen3_items.json`. The public server allows six such items in gen 3 OU since Showdown master `7a11af514`
(2026-12-22): the e-Reader berries Drash, Eggant, Ginema, Pumkin, Touga and Yago (`slot.rs::EREADER_BERRIES`, the ONE
declaration). A Pokemon holding one is encoded as holding an item of UNKNOWN identity (the three item cells zero,
as for an unrevealed item); any other unknown name still raises. The reading keeps the real name
(`OneSidedView`'s `item`; `live_reader`'s `VIEW`), so a person can be shown it; the FRAME carries no names, so the
add-on shows it only once its reader hands it the view. **The cost:** the network is told nothing about the berry,
so its advice around a held one ignores it (a Drash Berry curing poison, a Ginema Berry undoing Intimidate). An
EATEN item the data does not know was already read as no known item. No pinned stream reaches the rule: the pinned
validator rejects each of the six and the item data holds none (`tests/ereader_berries_test.rs`,
`src/main/live/ereader_berries_test.py`); our simulator itself does not refuse an unknown item id in an unvalidated
Custom Game. **They belong in the item vocabulary the next time it changes** (a new id each: a `data/` and
weight-shape change, not made here).

## 5. The row on the wire

`wire::frame(row)` = `{"dtype":"<f4","shape":[OBS_DIM],"b64":…}` (the head is GENERATED into `layout.rs` as `FRAME_HEAD`; 2845 since `gen3_obs_facts_v1`, the X5 version break) — the row's little-endian float32 bytes,
in the reply of a pipe that already exists (`core_events --obs`; the process and the pipe protocol
are kept, program M4 "Transport"). Python wraps it with `np.frombuffer` (`core_obs.wrap_row`, a
read-only view, no copy) and REFUSES — never converts — a wrong dtype, shape or byte length;
`check_row` refuses an array that is not float32, `(OBS_DIM,)` and C-contiguous. On the Rust side
`encode` takes `&mut [f32; OBS_DIM]` (the shape is the type) and `encode_slice` refuses a slice of any
other length before touching it. Pins: `core_obs_test.py`, `tests/encoder_test.rs`.

## 5a. The row on the TRAINING wire — `sim_bridge`'s core observation mode

The training env talks to the `sim_bridge` / env core over its stdin/stdout pipe (the Python session that used to do this, `bridge_session.py`, was deleted in U3). The mode is OPT-IN per battle: START's `core_obs` key

```text
"core_obs": {"sides": ["p1"] | ["p2"] | ["p1","p2"]}
```

(`sides` REQUIRED when the key is present; an unknown key — the two clock booleans the key once carried,
`decision_tense` / `switch_freeze`, were deleted with training's `--progress-decision-tense` /
`--progress-switch-freeze` in the flag census, P11d, and are refused like any unknown key — or an empty /
repeated / unknown side is a loud `__ERR__`). The chains are built with `ClockConfig::default()`; the one
exception is a TEETH hook of a test / self-check build, `POKESIM_SIM_BRIDGE_TEETH=clock_start` (every chain's
clock starts at `n` = 1; compiled out of `--release`), which a gate that compares the bridge's rows with another
route's uses to prove it can SEE a clock divergence. **Absent or `null`, the child's stdout is BYTE-identical to the pre-mode binary.**

**The observation comes through the parser** (program §6c). Per requested side the child keeps a
PARSE-built version chain with trackers and NO native record (`BattleVersion::parse_root_unrecorded(side,
name, packed team, cfg)` — the row never reads the record, trackers.md §2), advanced by
`parse_advance_lean` over exactly the lines that side was newly shipped in the write (incremental —
never the whole stream again; LEAN — the chain keeps no per-transition events and MOVES each line's
readings to the trackers, every other read equal to `parse_advance`'s). The pins below hold this
chain's rows to `core_events --obs`'s recording, event-keeping chains byte for byte. Every `CHOOSE` of a requested side is noted on its
chain (`note_choice`, the raw token) BEFORE the command is fed, the order `core_events` uses. For
each write (START's first emission, every `CHOOSE` / `FORCELOSE`), each requested side whose chain
took a DECISION at the write's boundary gets ONE frame, written **BEFORE that write's chunk frames**
(p1's first): the parent fires each chunk as an un-awaited task, so the row must already be stashed
when the request chunk is dispatched.

```text
__OBS__ p1 {"frame":{"dtype":"<f4","shape":[2845],"b64":…},"mask":[11 ints],
            "tokens":{"<idx>":"<choice>",…},"turn":<int>,"line":<int>,"rqid":<int>|null,"n":<int>}
```

| field | is |
|---|---|
| `frame` | `wire::frame` of `BattleVersion::encode` (§5; NaN-prefilled in test / self-check builds, zero-filled in release); the whole object is `wire::obs_json_into` |
| `mask` | `present::mask` — the 11-dim action mask |
| `tokens` | `present::choice_tokens` — the real mapper's choice string per legal action (§7) |
| `turn` | the reading's turn at the decision |
| `line` | the side's stream index of the `\|request\|` it decided on |
| `rqid` | the request JSON's `rqid` when it carries one — the engine never writes one, so `null` on the bridge |
| `n` | the frame's 0-based index among THIS side's frames in the current battle (0 at every START) — the alignment key a consumer counts its own decisions against |

**The per-side state is ONE type, `pokesim::side_reader::SideReader`** (`src/rust_sim/src/side_reader.rs`):
the chain, the folded-line cursor, the decision count, the alignment checks and the sticky failure. `sim_bridge` holds
one per requested side; the `live_reader` session of live websocket play holds one for its side
([`live_reader.md`](live_reader.md)) — so a live game's rows are built by the code that builds training's.

A decision's request must be the LAST line the side was shipped in the write, and a write opens at
most one decision per side — either violation, and every parse / fold / encode failure, is a FATAL
`__ERR__` written IN PLACE of the write's chunks, and the mode stays failed for the rest of the
battle (never a skipped frame, never a fall-back). A battle that ends ships no frame for its terminal
board (no decision). The chains are dropped at every battle reset, and each START builds its own. The
mode builds the core's reading on its own parse chain: the core source recording stays OFF.

**Pins** (`tests/sim_bridge_core_obs_test.rs`, real binaries, the bridge corpus's real teams under a
seeded random policy that also sends rejected choices and forfeits): every `__OBS__` row equals
`core_events --obs`'s row for the same battle BYTE for byte, mask and tokens equal, one per decision,
NaN-free, before its request chunk; a recycled persistent child equals a fresh one, and a one-side
request ships that side only; OFF (absent / `null`) is byte-identical and ON adds only the `__OBS__`
lines; the two clock booleans reach the rows; a malformed key is refused.

**Cost** (2026-09-25, release, the box carrying a production run, everything at `nice 19`, so the
absolute figures are load-inflated and move with the load; **UNVERIFIED:** the figures on an idle
box). Process level, `bench_core_obs_cost`'s scripts (`CORE_OBS_BENCH_BATTLES=34`: 34 battles /
6,085 commands) replayed through ONE persistent child, OFF vs ON, the pre-change and the current
binary alternating one process per run, 10 rounds: ON adds **+55.0 µs per frame** for `["p1"]`
(2,755 frames; per-round 54–56; load 18), against +125.0 for the pre-change binary in the same run
(OFF ≈ 20.3 µs per command for both binaries); a load-26 repeat read +105.0 vs +209.7, both sides +75.7 vs
+176.5 per frame (5,482 frames, 8 rounds, load 31). A fresh child also pays a ONE-TIME **≈ 3.7 ms**
at its first frame (the encoder tables and the HP priors — the trackers share the bridge's dex,
`trackers::dex`; it was ≈ 8.9 ms), so ONE ~100-frame battle reads ≈ 90 µs per frame (219 before);
a training child is recycled every 5,000 battles, so the steady state is the figure.

In-process, per frame (`bench_core_obs_stages` in the same file: 17 battles, 1,396 frames, median
of 8 interleaved rounds against the pre-change code, load 18–28; its attribution re-runs between
the stages inflate the production stages against the process figure): **the fold 36.7 µs** (80.5
before) and **the frame 12.7 µs** (33.9 before). Attribution, each piece re-run standalone on the
same input: a TRACKERLESS parse chain 24.7 (the line parse 1.8; the request JSON, parsed once for
both reading folds, 7.4; the M1 reading fold ≈ 4.2 beyond the JSON; the board reading ≈ 5.9 beyond
the JSON on request lines and 5.0 on the others), then `present()` 6.3, the tracker decide 3.2,
legality 0.5 and ≈ 2 of decision bookkeeping by difference; the frame = the encode (view memoized)
6.0 + the base64 frame and tokens JSON 3.6 + legality and `choice_tokens` 0.9 + the rest of the JSON.

What the mode no longer pays (each change byte-identical: `tests/sim_bridge_core_obs_test.rs`, slice
O, the parse-path gate): the request JSON parsed twice and every line split two or three times (once
per reading fold); a char-at-a-time JSON string reader allocating every key (the request vocabulary
is interned, `jsonval::JStr`); the pokemon array, every request record and the teambuilder cloned
per request, and the spent backfill scan; a moveset COPY at every move read; a binary search of the
move table at every move row read (an id index now) and SipHash on the encoder's tables; allocating
`to_id` / item-key folds on ASCII; 36 × 5 owned-key map lookups in the pair block (one pass per map
now); the HP parse's filtered copies; a `Reading` clone per line into an event nobody reads
(`parse_advance_lean`); the native window record, built per line and read by nothing on this
path (`parse_root_unrecorded`); a char-at-a-time base64 of the 10 KB row and the frame JSON copied three
times (the line is now built once as bytes and written with one `write_all`); and a SECOND gen-3
dex load at the first decision.

## 6. The row's gates — slice O (the Python-row comparison) is DELETED

Until P6 slice 6c (2026-10-08) **slice O** (`agents/battle/rust_core_parity_obs.py`, inside slice T's decision loop) held
the core's row BYTE-equal, plus the 11-dim mask and the choice tokens, to the row the Python `Gen3ObservationEncoder`
path encodes (the real `EpisodeTracker`, the legality snapshot, the incremental assembler), at every decision of both
viewers, in three tiers (COMMIT, MILESTONE on every played battle, FRESH on new battles). It is deleted with the Python
stack it compared against — §6a says what replaces it. What stays is everything that reads the core alone:

`core_events --obs` folds each side's PARSE chain (one side's text, trackers on, the same `note_choice` tokens — the chain
§5a ships to training) and REFUSES a battle unless it decides at exactly the step chain's decisions and encodes a
BYTE-identical row with an equal mask and equal tokens (`version::parse_encode_matches_step`,
`gen3_core_parse_obs_gate_v1`; the first differing cell named by `encoder::cell_name`) — so every `--obs` replay also gates
the encode path the bridge ships. `python3 -m pytest src/agents/battle/core_corpus_test.py -q` (`sim`, ~4 s) replays the
12 recorded battles through it and holds the rows: every one is the observation (`core_obs.wrap_row`), fully WRITTEN (the
self-check build NaN-prefills a row, so an unwritten cell reads NaN) with no `-0.0`, every obs block nonzero somewhere (a
replay cannot be green on zeros), and each decision's choice tokens are exactly the legal actions of its mask.

**The obs golden is the CORE's** (P6 of the poke-env retirement, 2026-10-08). Its battles are BANKED as
input logs (`training/golden_obs_battles.json`, recorded once while the core's rows, the Python capture's and
the committed hashes all agreed), and `agents.training.golden_obs_core` replays them through `core_events --obs`
and hashes the trainee's rows against `training/golden_obs_fixture.json`: `golden_obs_core_test.py` (`sim`) in the
routine gate, `python -m agents.training.golden_obs_core --check | --write` by hand (a `--write` names the first
moved decision and the count — review it). The Python capture that recorded those battles
(`golden_obs_capture.py`) and its byte test (`gen3_data_obs_parity_integration_test.py`) are deleted (slice 6c).

**Teeth** (`core_corpus_test.py::test_the_row_check_has_teeth`): a NaN cell and a `-0.0` in a core row each fail.
(The former tooth — a Python encoder change the core does not mirror fails slice O on exactly that field — went with
the comparison.)

## 6a. What replaces the Python oracle (P6 of the poke-env retirement)

Slice O held the core's row to a SECOND implementation (the Python encoder), which was never a truth — `present.md`
§3 already says parity with poke-env is not the goal. With the Python stack retired (T27 P6, 2026-10-08) the
row is held by four checks, none of which needs Python:

| check | proves | where |
|---|---|---|
| ENGINE-TRUTH audit | the reading's sim-fact fields equal the omniscient engine at every decision | `present/audit.rs` (`check_view`), `tests/obs_facts_truth_test.rs` |
| ROUND-TRIP chain | our emitted text is Node Showdown's; `parse(emit) == step`; the PARSE chain decides and encodes byte-identically to the step chain at every decision | the protocol / writeline / byte-fuzz gates, `tests/core_events_test.rs`, `core_events --obs`'s parse-chain gate (`gen3_core_parse_obs_gate_v1`) |
| TWO ROADS, ONE ROW | the live reader (a foreign stream through `SideReader`) writes the training row | P4 gate (a) (2,224 battles, 0 differences), `src/main/live/live_integration_test.py` in miniature, `sim_bridge_core_obs_test.rs` (the bridge, `core_events --obs` and `--obs-stream` agree) |
| FROZEN GOLDENS | a banked battle set's rows do not move unless deliberately re-recorded | the obs golden above (`golden_obs_core`), the K9 learner golden |

**The named loss** (survey §A4.2): an independent second reading of facts the engine cannot audit (beliefs,
inferred items, HP-percentage folds). Those are checked against the engine where a truth exists; the rest is now
read once.

## 7. Search takes rows

Search (the core, its one road) opens its tree with the TRACKERS on and expands with
`rows` (`search_driver`'s `expand_many`): each wanted side's leaf version is ENCODED in the driver and
comes back as `core_pN = {mid, row, mask, tokens}` — the `<f4` frame, the 11-dim mask and the choice
string per legal action (`present::choice_tokens`, the real mapper's `action_to_order` mirrored: a
switch is `switch <Pokemon.name>`, a move the first available `Move.id` matching the request slot —
Hidden Power by prefix, `recharge` as `move 1` — the round trip back to the index enforced). `row:
null` where the side does not decide (a `wait` request, the battle over, no legal action). Python
(`SearchEngine._materialize_core`) wraps the row with `np.frombuffer` and scores it: no view JSON, no
event fold, no Python tracker, no Python encoder and no Python prefix fork run on a core successor.
Until slice 6c slice O compared the tokens against the real mapper at every decision (12,677 at COMMIT) and
`core_row_parity_fuzz_test` compared each arm's row to the poke-env replay's, byte for byte; both are deleted, and
`core_corpus_test.py` holds each decision's tokens equal to its legal actions.

## 8. The encoder benchmark

🚨 **`python -m agents.observation.rust_encoder_benchmark` is the MANDATORY before / after benchmark of an
observation change** (P6): `core_events --obs --obs-bench` at a seeded sample of the obs golden's banked decisions,
both shapes below, median / p90 / max over decisions; release build; it warns on a contended box and never
rescales. The retired Python benchmark (next paragraph) printed the same core timing beside the Python encoder's.

The Python benchmark that printed a CORE row beside the Python encoder's (`obs_build_benchmark.py`, which replayed the
profiled battle's recorded input log through `core_events --obs --obs-bench SIDE K REPS` and asserted the row byte-equal to
the Python row before it printed a time) is deleted (slice 6c); `rust_encoder_benchmark` above is the same core timing
without the Python half.

## 9. Measurements

Recorded in [`../research_state/measurements/rust_core_m4_2026-09-24/`](../research_state/measurements/rust_core_m4_2026-09-24/README.md).

## 10. X5's hypothesis row — the one SYNTHETIC input (`gen3_x5_dex_rows_v1`)

X5 (`designs/endstate/design_x5_belief_tokens.md` §3.4, build unit U1) gives each unrevealed opponent
seat a CONCRETE species hypothesis, encoded from the per-mon row THIS encoder writes for "species s
present, unrevealed set, full HP, no status". The encoder never meets that state on its own (an
opponent mon enters the reading only by appearing), so `encoder::hypothesis::hypothesis_slot(species)`
builds the smallest synthetic input and hands it to the SAME slot writer the team loop uses
(`slot::populated_slot` — the real path and this one cannot render a mon differently):

| input | built as |
|---|---|
| the raw reading | `PMon::from_species(s)` (poke-env's `Pokemon(species=…)`: the pokedex's stats, types and the one-ability inference, as a real switch-in builds it) + `set_hp_status("100/100")` |
| the view | `present::view::mon_view(mon, active = false, own = false)` — what `present()` builds for an opponent mon |
| the trackers | `SideTrackers::new` — a side that has seen nothing (recency saturated, no Hidden-Power evidence, no sleep source, no last action) |
| the tail | not trapped, not active |

Every cell is written (a test / self-check build NaN-prefills the slot; a leftover NaN is a FAULT).
`core_events --dex-rows` prints the rows for the species ids on stdin; `python -m
agents.model.hypothesis_dex_rows --write` renders them into the COMMITTED table
`src/agents/model/hypothesis_dex_rows.json` (one row per base-form species, keyed by num; 386 rows).

**The declared cell classes** (`hypothesis::CELLS`, tiling the 122 cells; the artifact carries them):
`species` (species, types — depend on the species) · `default` (species_known, the opponent's empty
spread, the Hidden-Power block, protect odds, the trapping bits — a fresh mon carries the same) ·
`revealed_on_field` (item, ability, moves — zero / the Smogon prior here; the FIELD can reveal them,
and the real row's own flag cell says when) · `on_field` (status, HP fraction, the status counters,
the sleep belief, recency, last action, the active flag — the mon's state on the field).

**Gates.**
* `hypothesis_dex_rows_sim_test.py` (`sim`): the table regenerated through the encoder is BYTE-equal
  to the committed file; and it runs the cross-check below in the self-check build.
* `tests/hypothesis_dex_rows_test.rs` — the REAL-STATE cross-check: over a fixed seeded set of real
  Rust battles, at each opponent mon's FIRST appearance (the first decision of the viewing side with
  the mon in its reading, on the PARSE chain), the encoder's real slot equals `hypothesis_slot` of that
  species byte for byte on every cell outside the `on_field` blocks and outside a `revealed_on_field`
  block whose flag the real row set. COVERAGE: every one of the 386 base-form species (constructed teams
  of six in num order, first pokedex ability, Leftovers, Roar / Toxic / Seismic Toss / Protect, a
  switch-preferring seeded policy) — 33 battles, 388 first appearances, 38,301 cells compared, 0
  differing; the field revealed 21 items and 12 abilities. REALISM: the bridge corpus's 21 real team
  pairs — 252 first appearances of 52 species, 24,689 cells compared, 0 differing (85 items, 1 ability
  revealed) (2026-10-03).
* `encoder::hypothesis::tests` (`cargo test`): the cells tile the slot, a pristine row's fixed cells,
  an unknown species refused, and the comparator's teeth (each compared class, a signed zero, an item
  cell that differs without its reveal flag).

## 11. The ORACLE REVEAL — a diagnostic observation mode, never production (`gen3_oracle_reveal_v1`)

`--oracle-reveal <spec>` (`designs/endstate/design_x5_belief_tokens.md` §7.6 "As built"; backlog X32; generalised
2026-10-12 to the information-lever spec, `designs/endstate/design_information_levers.md` §6) writes graded facts of the
opponent's TRUE team into the opponent team block of the observation from turn 1: at the X32 levels the species
(`species`, as if the game had a team preview) or the whole SET (`full`); in general any spec the OBS consumer honours
(`agents.info_levers.consumers.OBS`). It enters the shared trunk through the row; it is not a side input to any head. The code is
`src/rust_sim/src/encoder/oracle.rs`; the mode is the Rust env core's `Spec.oracle_reveal` (a REQUIRED spec key,
`protocol.SPEC_KEYS`), and `off` leaves every row byte-identical to the encoder that had no reveal. The key takes ONE level
(a string: both sides, the run's recorded mode) or a PER-SIDE pair `[p1, p2]` (`core::spec::Reveal`; each side's chain told
the other side's team at its own side's level), which only the head-to-head engine declares (`main.h2h`'s one-sided /
both-sided oracle cells, X5 A/B §7.7(a)); a symmetric spec is always written as the string, so its text is unchanged.
`oracle_reveal_test.rs::a_per_side_reveal_writes_each_side_exactly_as_the_symmetric_core_of_its_level` pins that a split
core's side rows (obs, mask, every label column) are bit-identical to the symmetric core of that side's level.

**The spec (`OracleSpec`).** Per (class ∈ `species`, `moves`, `item`, `ability`, `spread`) × (part ∈ seen, unseen) a
mass in 1/10,000ths (0 = not told), source `truth` only. `OracleSpec::parse` accepts EXACTLY the level names `off` /
`species` / `full` and the CANONICAL clause text `agents.info_levers.spec.InfoReveal.canonical` writes (strict: the input
must equal the parser's own canonical rendering of what it parsed); it refuses by name `hp` / `counters` (no cell), a
`~placebo` / `~map` source (no prior sampler), an unseen set-class part without `species:unseen`, and anything else. The
spec key carries each side's LABEL (`OracleSpec::label`: the level name for a level, whichever text it was given as, else
the canonical text), so an `off` / `species` / `full` spec's JSON text is unchanged. `species` = `species:unseen`, `full`
= `species:unseen,moves:both,item:both,ability:both,spread:both`; `the_level_clause_texts_reproduce_the_level_bytes` pins
that the clause texts reproduce the levels' pinned digests.

**Mass: a per-episode Bernoulli.** The row can only state a fact or not: a lever of mass p fires for a WHOLE episode with
probability p, decided at `Oracle::new` per (episode seed words, side, the mon's packed index, class) by `uniform_bp`
(splitmix64; ONE draw per (mon, class), compared with the mass of the part that applies, so a class told at equal masses
stays told when the mon is revealed); mass 1 needs no hash. `PINNED_HALF_MASS_FIRES` pins the draw's count over a fixed
set (a change to the hash moves which episodes a recorded run was told). A never-seen mon has a tail slot only where its
`species:unseen` lever FIRES; its slot carries the set facts whose `(class, unseen)` lever fires (`told_slot`; with none
fired it is `hypothesis_slot`); a SEEN mon is overlaid with the unrevealed facts whose `(class, seen)` lever fires
(`Oracle::overlay`; none fired = the reading's own, no lookup at all when the spec tells no seen part). The Hidden Power
TYPE is a SPREAD fact (the IVs determine it), not a `moves` one (`told_move_id`): with the spread told a Hidden Power is
the owner's typed move (an own mon's row; `full`'s bytes unchanged), with only `moves` told it is the BARE `hiddenpower`,
written exactly as a Hidden Power play revealed (type 0, the Hidden-Power belief cells as play left them); `hp_revealed`
is 1 exactly when the spread is told.

| piece | is |
|---|---|
| `Oracle` | the OTHER side's packed team (`team::unpack`, species ids by `to_id`), built per episode and side by `rust_env`'s `Env::start` and held on that side's `SideStream` (`BattleVersion::with_oracle`; an `Arc`, so a fork shares it); `Inputs.oracle` carries it into `encode` |
| the tail | `slot::team`, for the OPPONENT block only: after the seen mons (reveal order, `off`'s bytes) one slot per unseen mon in dex-num order, each `hypothesis_slot(species)` — the row the encoder writes for a never-seen mon, §10 — copied from the `OracleMon` built at episode start |
| `Oracle::tail(revealed)` | the unseen mons whose species is TOLD: one oracle entry consumed per revealed mon over the WHOLE team (told or not), matched by DEX NUM (a forme shares its base species' num), a revealed mon the oracle team does not hold is a FAULT; then the untold ones dropped. The encoder AND the label writers call it, so the row and the labels share one slot order (an unstated mon stays a belief target) |
| `slot_cells(told)` + `check_slot` | the producer's THROWING guard, per told / untold set-class combination (all sixteen): all 122 cells declared (`SpeciesDerived` / `SetFact` / `Zero` / `One`; each declaration tiles the slot; an untold item / moves / spread is `Zero`, an untold ability the species' prior, `hp_revealed` `One` iff the spread is told) and every built tail slot checked bit for bit |
| `told_slot` / `Oracle::overlay` | an UNSEEN told mon's slot is the row of an OWN mon at full HP holding exactly its told facts (the same `populated_slot`, a `PMon` built like an own mon's reading, a view with `spread_known` only when the spread is told); at all four classes it is the X32 `full` slot byte for byte. A SEEN mon's slot is the reading's with only its told facts play has not revealed written on top |

**What a tail slot carries.** The species' dex row (num, base stats, types) and the ability block (the Smogon prior,
or the one ability of a one-ability species) — derived from the species alone — plus the pristine state of a mon that
has never been on the field: `species_known` 1, HP fraction 1.0, recency "never seen", full Protect odds. Item, status,
counters, moves, spread, the Hidden-Power block, the sleep belief, the last action and the trapped / active flags are
exactly 0.0. A mon is never marked seen, acted or active by being listed. The pair-history block needs no change: an
unseen slot's pair cells are the never-interacted values, bit-for-bit an absent slot's.

**The `full` level.** Item, ability, the four moves (a bare Hidden Power typed from the set's declared type or its IVs, as the owner's request spells it) and the spread block (`PMon::backfill_spread`, the own mon's own backfill: nature lower-cased, `serious` if none) are written for every opponent mon, `hp_revealed` is 1 (probs 0, as for an own mon), and every other cell is the never-seen mon's. The slot writer's spread block and `hp_revealed` follow the view's `spread_known` (own: true; an opponent under `off` / `species`: false). A seen mon keeps what play revealed: the item only while the reading's is the unknown sentinel (`None` is a consumed / removed item, not an unknown one), the ability only while none is revealed, an observed move keeps its slot and tracked PP, a bare `hiddenpower` the reading learned stands for the typed one, a transformed mon gains no move. The independent oracle is the OPPOSING chain's own-team slot of the same mon in the same battle.

**Scope.** The reveal exists on the Rust env core's chains (training, the in-loop eval core). `sim_bridge`'s `core_obs`
mode, `core_events --obs` and the search chains (`search_driver`, the env core's search, the fork arm) build
`off` rows: the Python `Gen3ObservationEncoder` has no reveal (which is why the deleted slice O gated `off` only).

**Gates.** `src/rust_env/tests/oracle_reveal_test.rs`: `off_is_inert` (the off obs / mask / label bytes pinned to a
digest recorded on `e0d56693`, the commit before the build), `species_bytes_are_pinned`, `full_bytes_are_pinned`, the
DIFFERENTIALS `species_differs_from_off_only_in_the_declared_cells` and `full_differs_from_off_only_in_the_opponent_block_and_tells_the_true_set`
(real battles, `off` against the level, every decision, both sides; `full` also against the opposing chain's own row), the
edge cases (formes, Species-Clause duplicates, a reveal in play, a revealed mon off the oracle team, a real Forecast battle
through a forme change at both levels);
`the_level_clause_texts_reproduce_the_level_bytes` (the X32 levels' clause texts give the pinned digests),
`a_partial_spec_tells_exactly_its_fired_levers` (the PARTIAL-spec differential: a mixed spec with masses below 1 and the
`ki_moves` lever, every block of every opponent slot equal to `off`'s, the never-seen row's or the opposing chain's own row
exactly as the lever that fired for that (episode, side, mon, class) says — recomputed from the public `fires`, not read
off the core's oracle — and the label columns aligned with the stated slots);
`encoder::oracle::tests` (the cells tile the slot for every combination, the guard's teeth per block, partial overlays,
the spec text's round trips and named refusals, the pinned mass-0.5 count); `label_lookup_guard_test.rs` (the
labels' consumer guard); `src/utils/rust_env/oracle_reveal_integration_test.py` (the real core from Python: every
canonical text Python writes is one the core parses, a preset reaches it as its label, a mass-0.5 `species:unseen`
lever's pinned count over a fixed corpus with the belief labels on exactly the unstated mons).

## 12. The OBS-FACTS block — the row's LAST block (`gen3_obs_facts_v1`)

`encoder::facts::obs_facts(inputs, tables, out)` is `agents/observation/obs_facts.py`'s
`encode_obs_facts`, cell for cell (f64, one round at the write): what the opponent has seen of our team,
the opponent active's Choice-lock evidence, the actives' Encore / Taunt / Disable / Uproar / partial-trap
turns and each side's screen turns (`ARCHITECTURE`-level detail: `designs/observation/per_block_reference.md`).
`encode_into` writes it at `OFFSET_OBS_FACTS` (2761) as step 8, the row's last block (appended at the X5
version break, config v144, part 3: `OBS_DIM` 2761 → 2845, the prefix byte-identical; `cell_name` names a
cell `obs_facts+k`). `BattleVersion::encode_facts(side, &mut [f32; OBS_FACTS_DIM])` computes the block
alone from the same inputs (the engine-truth test reads it). The obs golden covers it through the whole row, and `core_corpus_test.py` requires `obs_facts` nonzero somewhere (until
P6 slice 6c, slice O's whole-row byte comparison did, with `obs_facts` one of its non-vacuity blocks); the separate
`"facts"` field `core_events
--obs` shipped beside the row while the block was outside it, and slice O's `[FACTS]` comparison of it,
were DELETED as redundant with the row compare. The reading half is `present/` (V18 / V19) and the fold is
`trackers::facts` (`trackers.md`). The ENGINE truth test is `tests/obs_facts_truth_test.rs`: 60 seeded
random-legal battles, every decision, the encoded screens equal the engine's remaining duration, the
engine's volatile durations inside the encoded bounds, no NOT-locked proof while the engine holds
`choicelock` and the first move IS the locked move.

---

## Moved from the leaf (2026-10-10)

> Moved VERBATIM from `src/rust_sim/CLAUDE.md` in the 2026-10-10 leaf cleanup (links re-based;
> statements found FALSE against the code were corrected in place, each saying so). The leaf keeps a
> one-line pointer here. Frozen original: `designs/research_state/claude_md_archive/src_rust_sim_CLAUDE_2026-10-10.md`.

### The ENCODER — the observation row on the version — M4 (`gen3_core_encoder_v1`)

`BattleVersion::encode(side, out)` writes the `OBS_DIM`-dim row the deleted Python `Gen3ObservationEncoder.encode` built for
the trainee, from that side's stream alone: the view for the
current-board facts, the raw `PMon` for the item / type / ability / move sub-encoders (Python reads
the raw `Pokemon` there too), the legality, and the M3 trackers (REQUIRED — a stream without them
refuses). 🚨 **The encoder reproduces, it never fixes**: a wrong tracker value is fixed in the tracker,
in both languages. 🚨 **The gate is BYTES** — f64 in Python's order, one round to f32 at the write;
the obs golden hashes `tobytes()`, so a `-0.0` fails. 🚨 **Test / fuzz builds NaN-prefill the row** (release
zero-fills), so an unwritten slot or block reads NaN. 🚨 **`encoder/layout.rs` is Rust-OWNED source** (since P6
slice 6d-2; its Python generator went with the Python encoder): edit it directly, together with
`agents/observation/constants.py` — `src/agents/observation/rust_core_obs_layout_test.py` PARSES it and fails when any
value the MODEL also reads (every shared offset / dim, `EventCol`, the obs-facts tables, the volatile / cant /
faint-cause / type / status vocabularies) differs. Contract, the wire frame, the
gates: [`designs/rust_sim/encoder.md`](encoder.md).

| gate | proves |
|---|---|
| `src/agents/battle/core_corpus_test.py` (`sim`) | the core's rows over the COMMIT corpus are fully WRITTEN (no NaN from the self-check build's prefill, no `-0.0`), every obs block is nonzero somewhere, and each decision's choice tokens are exactly its legal actions (slice O's Python-row comparison was DELETED in P6 slice 6c, `designs/rust_sim/encoder.md` §6a) |
| `src/agents/training/golden_obs_core_test.py` (`sim`; `python -m agents.training.golden_obs_core --check`) | the core, replaying the banked golden battles, writes rows that hash to `training/golden_obs_fixture.json` exactly, in order |
| `tests/hypothesis_dex_rows_test.rs` (`cargo test`; also run by `agents/model/hypothesis_dex_rows_sim_test.py`, `sim`) | X5's hypothesis row (`encoder::hypothesis::hypothesis_slot`, the ONE synthetic input the encoder takes — "species s present, unrevealed set, full HP, no status", through the same `slot::populated_slot` writer) equals the slot the encoder writes at the REAL first appearance of every base-form species (and every corpus mon), byte for byte, outside the DECLARED `on_field` / field-revealed blocks of `hypothesis::CELLS`; the committed table it feeds (`agents/model/hypothesis_dex_rows.json`, via `core_events --dex-rows`) is byte-gated by the same sim test — [`designs/rust_sim/encoder.md`](encoder.md) §10 |
| `src/rust_env/tests/oracle_reveal_test.rs` (`cargo test` in `src/rust_env`) | the diagnostic ORACLE REVEAL (`encoder/oracle.rs`, `--oracle-reveal`; [`encoder.md`](encoder.md) §11): `off` is byte-identical (the obs / mask / label bytes pinned to a digest recorded before the build); `species` differs from `off` ONLY in the opponent block's unseen tail (real battles, both sides, every decision), which is the true unseen species' `hypothesis_slot` in dex-num order; `full` additionally tells the set, checked against the OPPOSING chain's own-team slot of the same mon; `off`, `species` and `full` each byte-pinned, and the levels' clause texts reproduce those pins; a PARTIAL spec (masses below 1) tells exactly its fired levers, labels aligned; formes, Species-Clause duplicates, a reveal in play, a real Forecast battle |
| `tests/encoder_test.rs` (`cargo test`) | no NaN left at any decision; step-built == parse-built bytes; the trackerless and wrong-length refusals; `version::parse_encode_matches_step` refuses a parse chain whose trackers fold differently |
| `core_events --obs` (every replay, `core_corpus_test.py` included) — the PARSE-chain gate (`gen3_core_parse_obs_gate_v1`) | each side's parse chain (trackers on, the same `note_choice` tokens) decides at exactly the step chain's decisions, one per write, and encodes a BYTE-identical row, mask and tokens — the encode path `sim_bridge`'s `core_obs` ships |
| `tests/sim_bridge_core_obs_test.rs` (`cargo test`) | `sim_bridge`'s `__OBS__` rows == `core_events --obs`'s, byte for byte, one per decision, before the request chunk; recycled child == fresh child; OFF byte-identical; the bridge rows equal an in-process parse chain's and the `POKESIM_SIM_BRIDGE_TEETH=clock_start` hook reaches them; a malformed key (incl. the deleted clock booleans) refused; the parse-chain gate refuses (`POKESIM_CORE_EVENTS_TEETH=parse_clock`, a test-build hook that starts the parse chain's clock at another `n`) |
| `src/utils/rust_env/successors_integration_test.py` (`sim`) | the in-process successors' rows == the `search_driver` binary's (`expand_many`'s `rows`: row + mask + `present::choice_tokens`), byte for byte. ⚠️ The poke-env replay's comparison of those rows, D10 leaves included (`core_row_parity_fuzz_test.py`), was DELETED in P6 slice 6c: search's successor rows now have no second reading |
