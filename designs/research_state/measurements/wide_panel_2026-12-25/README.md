# wide72 and nonwide72: a held-out panel of wide teams and its matched control (2026-12-25)

**Status: DRAWN and REGISTERED (2026-12-25).** Both panels are in [`heldout_panels.json`](../../heldout_panels.json),
held out from `training`, not sealed, outside U. No game has been played on either. The rule below was committed in
its own commit before the draw and is unchanged; "The draw" at the end is what the draw did.

**Why.** Our training pool under-represents wide teams: 12 % of pool teams against 30 to 47 % of the teams people
build (the wider-game plan of 2026-12-25, its §1). A *wide* team holds a species the pool lacks, or a move it lacks, or
one of 18 moves whose state our self-play games almost never produce (`gen3_wide_team_v1`,
[`src/main/wide_teams.py`](../../../../src/main/wide_teams.py)). Stage A of that plan measures our networks against
Kakuna (Metamon's strongest public model) on wide teams people played, before any training is spent on width.

**What the two panels are.**

- **`wide72`**: 72 wide teams, 24 of each kind: (a) a species the pool lacks, (b) a move the pool lacks (Hidden Power
  is one move whatever its type), (c) one of the 18 rare-state moves. A team's kind is the first that applies.
- **`nonwide72`**: its MATCHED CONTROL: 72 teams that are not wide, from the same source, the same seeded order, the
  same Hidden Power repair, the same exclusions and the same validation. The two panels differ only in the wide rule.

The quantity they exist for is a DIFFERENCE: a network's score on `nonwide72` minus its score on `wide72`. Neither
panel is part of U (the three unfamiliar panels `heldout72_hpfix`, `forum72`, `p72`), and no meter that reports "U"
may count them. Both are held out from training: registered in
[`heldout_panels.json`](../../heldout_panels.json) BEFORE any training corpus is cut from wide teams, so every later
corpus builder and the `--team-mix` startup guard exclude them and their near neighbours.

## The draw rule (written 2026-12-25 18:25 PST, BEFORE any team was drawn; `scripts/make_wide_panels.py`)

**Blind.** No strength rule, no rating table, no win rate and no banked result of any kind enters the draw. The script
reads team text.

**Source.** Metamon's public `hl_05_26/gen3ou` team set, the archived copy `heldout72` was drawn from
(`~/gen3ai_archive/metamon_cache_2026-09-24/teams/hl_05_26/gen3ou`): 22,862 files `team_NNNNNN.gen3ou_team` (the
directory's `index.csv` is not a team).

**Order.** The file names sorted, then shuffled ONCE with `random.Random(20261225)`. The list is walked ONCE, and
that one walk fills both panels. Nothing is hand-picked.

**The team text.** Each candidate is repaired and sanitised exactly as `heldout72_hpfix` was:
`agents.gen3_data.hp_repair.repair_team` (`gen3_hp_repair_v1`) with `team_seed(20261225, team id)`, which types only
an UNTYPED Hidden Power whose IVs are absent or all 31 (side by EVs, nature and moves; type by the species' Smogon
usage on that side); then `heldout72`'s sanitiser with the validator's IV table (nickname-free, every Hidden Power
spelled `Hidden Power [Type]` with that type's `IVs:` line, one blank line between mons, one newline at the end).
Every rule below reads this text.

**The class.** `main.wide_teams.classify` against the pool AS LOADED (`TeamLoader(data/teams).get_all_teams()`: 719
teams, 69 species, 109 moves at this commit; the manifests record the sha256 of both sets). A wide team's class is its
kind (a, b or c); any other team's class is `nonwide`.

**Each candidate, in order, meets these rules; the first that applies is its fate, written to `draw_log.jsonl`:**

1. `not_six`: not exactly six Pokémon. Rejected.
2. `quota_full`: its class is full (24 of kind a, 24 of b, 24 of c for `wide72`; 72 `nonwide` for `nonwide72`).
   Skipped.
3. The EXCLUSIONS (matcher `gen3_team_overlap_v1`: a mon set is the normalised species and its sorted moves, Hidden
   Power typed; "radius 4" = an exact copy or 4 or more mon sets shared with ONE team; "radius 3" = 3 or more).
   Rejected at the first that holds:
   1. `pool`: radius 4 against the training pool.
   2. `panel`: radius 4 against every registered panel (`home72`, `away`, `heldout72`, `heldout72_hpfix`, `forum72`,
      `p72`, the sealed `forum216b`) and every diagnostic panel (`rc72`, `rc72b`).
   3. `corpus_r4`: radius 4 against the kept teams of every training corpus: `w_forum_v1` (tier ABC),
      `d3_setmut_v1`, `n1_proc_v1`, `x62_recomb_v1`, `x63_union_v1` (all teams).
   4. `human_corpus_r4`: radius 4 against the local human corpus `hr_spec_v1.r3`.
   5. `corpus_r3`: radius 3 against `n1_proc_v1` and `x62_recomb_v1`, the two corpora whose own builders refuse a
      held-out neighbour at 3.
   6. `n1p72_r3`: radius 3 against `n1p72`, the held-out procedural panel `n1_proc_v1`'s build draws first.
   7. `human_corpus_r3`: radius 3 against `hr_spec_v1.r3` (its builder's second net is at 3).
   8. `w_forum_source`: radius 4 against every source row of `w_forum_v1` that survives its pool and panel rules
      (the rows it hands to the validator: the kept teams, the teams its curator cap left out, and the few it drops
      later), recomputed from `build_w_forum`'s own functions with the panels of its build.
   9. `pool_sets`: more than 2 of its six mon sets are mon sets of the pool (of any pool team).
4. VALIDATION, on the same text. Rejected at the first that fails:
   1. `validator`: the pinned `TeamValidator('gen3ou')` through `src/rust_sim/harness/ladder_corpus_filter.js`, as
      the corpus builders call it (Showdown must import six Pokémon).
   2. `engine`: a species, move, item or ability the Rust engine does not run (`scan_move_probe`, the corpus builders'
      coverage oracle, asked live).
   3. `level`: a Pokémon not at level 100 by Showdown's packed team (`build_w_forum.level_defects`); the outputs are
      re-checked with `utils.team_corpora.check_label_encodable`.
   4. `hidden_power`: a Hidden Power that does not play its named type at power 70 as written, or whose IVs the
      validator rewrites (`utils.bridge.hp_set_check`, `heldout72_hpfix`'s third check).
5. `drawn`: radius 4 against a team already drawn into EITHER new panel. Rejected.
6. Accepted: into `wide72` if wide, into `nonwide72` if not.

The walk stops at the candidate that fills the last open class. Each panel is then checked by the registry's own
distinct-teams guard (`main.heldout_panels.check_distinct`, no exception allowed). If the source runs out first the
script fails and nothing is written: the rule has no fallback, and a shortfall is reported, not patched.

**The human corpus enters as counts.** `hr_spec_v1.r3` is human replay data and never leaves this machine. The script
reads it for rules 3.4 and 3.7 only; the manifests record its size and sha256 and how many candidates those rules
removed, and the draw log names the rule beside the PUBLIC candidate's file name. No team text, id or account of the
human corpus is written anywhere.

**Why the exclusions are this strict.** Registering a panel changes the registry's sha256, which every corpus
manifest pins, so each of the five corpora is rebuilt by its own builder. Runs have trained on those corpora, so their
bytes must not move. Radius 4 against the kept teams is not enough for that, for three measured reasons:

- `build_w_forum` applies its panel rule BEFORE its seeded shuffle and curator cap. A panel team near any source row
  that reaches the shuffle re-permutes a whole tier: with one such row removed, 856 corpus ids changed and 1,471 of
  1,981 rows moved (rule 3.8).
- `build_x62_recomb` refuses, while it draws, any partial six that shares 3 mon sets with one held-out team (it did so
  1,602 times against the panels of its build), and every set it draws is a pool mon set. A panel team with at most 2
  pool mon sets can never trigger it (rule 3.9).
- `build_n1_proc` and the human corpus's second net use radius 3, and `n1_proc_v1`'s build also draws the frozen
  panel `n1p72` (rules 3.5 to 3.7).

So after the draw, every corpus's data sha256 and tier sha256 must come out of its own builder unchanged. A change
would be a build error to report, never a reason to redraw.

**History of the design.** The first design had a forum-built half, drawn from the 1,963 forum teams that
`w_forum_v1`'s curator cap left out. It was dropped before any draw: those teams sit inside `w_forum_v1`'s shuffle, so
registering any of them changes that corpus; only three curators were eligible; and 290 of their 309 wide teams hold
3 or more pool mon sets. No corpus builder is changed by this panel.

## What a reader must know about these teams

- **They are replay reconstructions.** `hl_05_26` teams are rebuilt from ladder replays: the Pokémon, moves and
  items a replay showed are the player's, and every field it did not show is a draw from usage statistics. A wide
  feature can therefore be a fill and not the player's choice (a kind (b) or (c) move more easily than a kind (a)
  species, which the replay shows). `heldout72_hpfix` (H) has the same nature.
- **The source is Kakuna's kind of data.** Metamon builds its training data from replays of this kind, so these
  teams resemble what Kakuna was trained on more than a forum team does.
- **Both properties are shared by the two panels**, which come from one walk of one list, so they cancel in the
  difference `nonwide72` minus `wide72`. Neither panel's LEVEL is comparable with U's.
- **`nonwide72` is not a panel of familiar teams.** Rule 3.9 applies to both panels: every team holds at most 2 mon
  sets the pool holds. Both panels are therefore further from the pool, set by set, than a typical ladder team (in the
  whole source, 8,738 of 15,787 non-wide candidates and 2,833 of 7,075 wide ones hold 3 or more pool mon sets). The
  control differs from `wide72` in width, not in familiarity of sets.
- **Hidden Power.** `hl_05_26` spells Hidden Power without a type in most files. The repair draws a type from Smogon
  usage; the player's own type was not recorded.
- **"Wide" is relative to the pool at this commit.** The manifests carry the pool's fingerprints. If the pool changes,
  a team's kind can change; the tests fail then, and the panels stay what they are.

## What was counted before the rule was fixed

Text only, the whole source, no order, no validator (`scripts/make_wide_panels.py --supply`; the manifests repeat it):

| class | candidates | pass every exclusion |
|---|---|---|
| a (a species the pool lacks) | 1,523 | 1,040 |
| b (a move the pool lacks) | 1,540 | 934 |
| c (a rare-state move) | 4,012 | 2,112 |
| nonwide | 15,787 | 6,657 |

Rule 3.9 (`pool_sets`) removes the most (11,571 candidates fail it); rule 3.8 (`w_forum_source`) is the first rule
failed by 28 candidates and is failed at all by 387. Supply is not a constraint on either panel.

## Files

| file | what |
|---|---|
| `scripts/make_wide_panels.py` | the draw (`--supply` counts only; `--check` exits 1 unless the committed files reproduce). It needs the source archive and the local human corpus, so it reproduces on this machine only |
| `teams_wide72/`, `teams_nonwide72/` | the panels, `team_NNNNNN.txt` (the source file's stem) |
| `wide72_manifest.json`, `nonwide72_manifest.json` | per team: the source file and its sha256, the written file's sha256, its place in the order, kind, the features that make it wide, whether Hidden Power was repaired and every repair draw; the pool fingerprints; every reference with its identity; the supply; the fates by class |
| `draw_log.jsonl` | every examined candidate, in order: its class and its fate |
| `anchors_wide72_kakuna.json`, `anchors_nonwide72_kakuna.json` | the Kakuna cells (below) |
| `scripts/make_kakuna_cells.py` | writes the two cell configs; `install` makes the two out-of-repo team copies a unit needs |

## The Kakuna cells (added 2026-12-25, after the draw; no team, manifest or registry byte moved)

A Kakuna unit plays a panel only when `main.x35.kakuna.PANEL_CELLS` names it. Both panels are named there through
`MATCHED_CELLS`, a table of their own: held out, **not part of U**, not named by `--teamsets unfamiliar`, and read
only as the difference between the two panels (`../wide_reads_2026-12-25/PREREG.md`).

- **The configs** are X37a's committed forum72 cell (`anchors_x37a_forum72.json`, sha256 `0546e7c3…15ea6`) with four
  values changed: the note, Metamon's team set (`gen3ai_wide72` / `gen3ai_nonwide72`), our team dir and Foul Play's
  team dir. Kakuna's entry (checkpoint 34) and everything else are forum72's. sha256: `anchors_wide72_kakuna.json`
  `a9ec8f24e033c9b830c9a907aa49e7653cf9b087117a395c875f819ee68883dc`, `anchors_nonwide72_kakuna.json`
  `1d5a99acefc41d3cd44d2cb6200198664fdcb3d201853b260ee04285cdce7914`; `PANEL_CELLS` pins both.
- **Both sides' team files are byte copies of `teams_<panel>/`**, outside git as every cell's are: ours in
  `/home/goodlad/dev/gen3ai-reads/wide_stage_a_2026-12-25/teams_<panel>/<id>.txt`, Metamon's in
  `/home/goodlad/dev/metamon/cache/teams/gen3ai_<panel>/gen3ou/<id>.gen3ou_team`. `python
  scripts/make_kakuna_cells.py install` creates them (new directories only; it refuses a directory holding anything
  else and never writes over a file). **Not installed at registration**: it is the operator's first step before a unit,
  and `python -m main.x35.kakuna panels` reports both cells as missing until then.
- **Before every unit** the runner re-checks the config's sha256 and both directories' count and content digest
  against the registry row, as for every panel cell.

## The draw (run 2026-12-25 18:27 PST, `scripts/make_wide_panels.py`, one run, no redraw)

**712 candidates examined of 22,862; both panels full; the walk stopped at the 24th team of kind b.**

| class | accepted | skipped, class full | rejected | of which `pool_sets` / `corpus_r3` / `human_corpus_r3` / `corpus_r4` / `panel` / `pool` |
|---|---|---|---|---|
| a (a species the pool lacks) | 24 | 11 | 17 | 9 / 4 / 2 / 0 / 1 / 1 |
| b (a move the pool lacks) | 24 | 0 | 13 | 8 / 2 / 1 / 2 / 0 / 0 |
| c (a rare-state move) | 24 | 76 | 21 | 13 / 4 / 1 / 2 / 1 / 0 |
| nonwide | 72 | 335 | 95 | 54 / 31 / 7 / 1 / 2 / 0 |

- **No candidate failed validation** (the validator, the engine, level 100, Hidden Power at its named type), none was
  a neighbour of an earlier draw, and none was first rejected by `n1p72_r3`, `human_corpus_r4` or `w_forum_source`.
  The classes filled at order index 242 (`nonwide`), 283 (c), 514 (a) and 711 (b).
- **The human corpus removed 11 of the 712** (rule 3.7, radius 3; rule 3.4 removed none): counts only.
- **Identity.**

| panel | teams | content digest (`gen3_team_set_digest_v1`) | manifest sha256 |
|---|---|---|---|
| `wide72` | 72 (24 / 24 / 24) | `3ca0eb3bd561be578ae568aef480cc63a6af1a975189cbc637a019f51b937e28` | `b443cc2d333821f85c459176af90509ef10536289313354bf03e1ef328d5c2fd` |
| `nonwide72` | 72 | `100284146d28bf90a4961d1e3c26b24ce8af08d0a7214797900432550ce2ba57` | `f288d74fa7c59d96770d39a7860c42da29f033681fac4687c6bfbebf3e7bd49f` |

- **The pool the wide rule read:** 719 teams, 69 species (sha256 `6d837241…9a2b`), 109 moves with Hidden Power as one
  (sha256 `352b248b…327f`); in full in the manifests.
- **What makes `wide72` wide.**
  - Kind a, 24 teams, 23 species the pool lacks: Blastoise 4, Tauros 3, Gorebyss, Kabutops, Qwilfish, Lanturn and
    Nidoking 2 each, and one each of Crobat, Ursaring, Kingler, Ampharos, Lapras, Dodrio, Golduck, Magcargo, Cradily,
    Roselia, Hypno, Ninjask, Scizor, Shedinja, Nidoqueen and Banette (some teams hold two).
  - Kind b, 24 teams: Heal Bell 6, Fake Out 5, Stun Spore 4, Moonlight 2, and one each of High Jump Kick, Acid
    Armor, Iron Tail, Ancient Power, Dragon Breath, Reflect, Rollout and Metronome.
  - Kind c, 24 teams: Rain Dance 11, Sunny Day 6, Destiny Bond 6, Endure 5, Mean Look 1, Light Screen 1 (a team can
    carry two).
  - Of the 18 rare-state moves, the panel holds no Yawn, Torment, Block, Trick or Haze; Safeguard, Encore, Mirror
    Coat and Pain Split appear once each (on kind a teams), Reflect once. The quotas are by kind, not by move.
- **Hidden Power was repaired on 70 of `wide72`'s teams (186 sets) and on all 72 of `nonwide72`'s (180 sets)**: the
  source spells it untyped; every draw is in the manifests.
- **Distance, re-measured after the draw** (most mon sets shared with ONE team): at most 2 with the pool, with every
  registered and diagnostic panel, with `n1p72`, with `w_forum_v1`, `n1_proc_v1`, `x62_recomb_v1` and the human
  corpus, and within and between the two new panels; at most 3 with `d3_setmut_v1` and with a `w_forum_v1` source
  row (one `nonwide72` team each; both rules are at radius 4). No team holds more than 2 pool mon sets (`wide72`:
  6 hold none, 27 one, 39 two; `nonwide72`: 6, 23, 43).

**What registering forced, and what it did not move.** The five corpora were rebuilt by their own builders after the
two rows were added. Every data file is byte-identical, and every data sha256 and tier sha256 is unchanged:

| corpus | data sha256 (before = after) | what changed in its manifest |
|---|---|---|
| `w_forum_v1` | `6c642b60…1485` | the registry's sha256; the panel list gains the two |
| `d3_setmut_v1` | `fa367429…6778` | the registry's sha256; the excluded list gains the two |
| `n1_proc_v1` | `99e3425a…bad6` | the same, and the descriptive distance histograms gain the two panels |
| `x62_recomb_v1` | `60a4d2e0…5ea6` | the same, the two panels' content sha256, and `n1p72`'s manifest sha256; its in-draw refusals are unchanged (1,602) |
| `x63_union_v1` | `f5cdc121…28a7` | the same, and its components' manifest sha256 |

`n1_proc_v1`'s builder also rewrote `n1p72`'s manifest (the registry's sha256, the excluded list, the histograms, and
one more candidate counted under its `panel` rule past the 72nd accepted team): `n1p72`'s 72 team files are unchanged.

**One change to the script after the draw.** The manifests first recorded `n1p72` by its manifest's sha256, which
`n1_proc_v1`'s rebuild then moved. The script now records `n1p72` by content digest. It was re-run with the two panels
registered: all 144 team files and `draw_log.jsonl` reproduced byte for byte, and only the two manifests were
rewritten (that one field). The registry pins the manifests as rewritten.
