# WIDE-A — the wide gap, and the wider-team lever on files we already own, against Kakuna on `wide72` and `nonwide72`: PREREG (2026-12-25)

**Tier: FULL. Status: REGISTERED by this file's landing commit, BLIND: before any game of the read.** Its two numbers
feed a GO rule for one later GPU experiment, so it is a full registration (`../../README.md` § Registration tiers).
Changes are dated amendments in §15, written before a stage's look. No game of it is played before the coordinator's
word (§12); COOL's Kakuna read goes first on the CPU after 2026-12-27 11:00 PST.

**Words.** *The pool*: the 719 teams training plays (`data/teams` as the loader loads it). *Kakuna*: Metamon's
strongest public model (checkpoint 34), our outside yardstick; both sides play greedy. *The nominated finals*: our
strongest networks, X74's three round-4 finals at 460M steps. *P\**: X26 at 280M steps, the named baseline
`pstar_plateau`. *A wide team* (`main.wide_teams`, `gen3_wide_team_v1`): a team that holds a species the pool lacks
(kind a), else a move the pool lacks, Hidden Power counted as one move (kind b), else one of 18 moves whose state
our self-play almost never produces (kind c: Reflect, Light Screen, Safeguard, Encore, Yawn, Torment, Mean Look,
Block, Rain Dance, Sunny Day, Heal Bell, Trick, Haze, Pain Split, Mirror Coat, Destiny Bond, Endure, Fake Out).
*`wide72`*: 72 wide teams, 24 of each kind. *`nonwide72`*: its matched control, 72 teams that are not wide. Both were
drawn by one seeded walk of Metamon's public ladder-replay team set `hl_05_26`, by the same rules, and are held out
from training (`../wide_panel_2026-12-25/README.md`); neither is part of U. *U*: the three older panels of teams we
never trained on (`forum72`, `heldout72_hpfix`, `p72`). *A deal*: one (panel, unit seed, game): the two teams and
the seed of one game. *A unit*: the 20 games of one file on one panel at one unit seed. "pp" is percentage points of
win rate; a tie is a non-win; intervals are 90 % unless marked.

## 0. One screen

- **Why.** The wider-game plan (`~/.cache/gen3ai/handoffs/wider_game_plan_2026-12-25.md`, accepted by the coordinator
  on 2026-12-25) found that wide teams are 12 % of our training teams and 30 to 47 % of the teams people build, and
  proposed one GPU experiment (WIDE-1, about 18 GPU-h). Stage A, this page, asks at zero GPU whether that experiment
  is worth its hours.
- **Leg i, the wide gap (§4).** Against Kakuna, both sides drawing from one panel, how much lower do the three
  nominated finals score on `wide72` than on `nonwide72`? `G` = their mean rate on `nonwide72` minus on `wide72`.
- **Leg ii, the lever on files we own (§5).** On `wide72`, do networks already trained on wider teams beat their
  controls? `D_fork` = the five P\* + 20M forks trained with half procedural teams minus the eight P\* + 20M forks
  on the pool alone. `D_scratch` = BOUNDARY-1's breadth cell at 50M minus its control cell (REPORTED).
- **Leg ii-b, REPORTED and CONDITIONAL (§6).** The same two contrasts on `nonwide72`, to tell a gain on WIDE teams
  from a gain on any unfamiliar ladder team. **It is played only if `D_fork` passes its threshold**: with no gain
  on `wide72` there is nothing to explain.
- **The GO rule (§7), on point estimates:** GO iff `G` ≥ 3 pp and `D_fork` ≥ +1.0 pp. Otherwise NO-GO.
- **Two stages, one look each (§10).** Stage 1 reads legs i and ii and its GO line is FINAL. Stage 2 exists only
  when stage 1 says leg ii-b is played, and can move nothing of stage 1.
- **Three specs** (`b1_kakuna`, one each): 23 files. **Certain: 1,050 units, 21,000 games** (legs i and ii).
  **Conditional: 570 units, 11,400 games** (leg ii-b); 32,400 if it is played. The side pin `f1e7aa16` = the read
  pin `15136b61` plus one registration commit (§3).
- **Reach (§9), measured on banked reads.** `G` has a standard error of about 2.4 pp at 1,200 games a file a panel,
  half of it carried by the 144 teams. A true gap of 5 pp passes 80 times in 100, of 3 pp one time in two, of 0 one
  time in ten. `D_fork` at 600 games a file: a +3 pp lever passes 95 times in 100, a lever with no effect 21.
- **Nothing is adopted.** Stage B is not approved by this read: its outcome goes to the owner.

## 1. What the banked games already say, and why they do not decide

`python wide_rule.py banked` ([`banked.log`](banked.log)), from committed records at the read pin, split by the
registered module. **DESCRIPTIVE, NOT BLIND**: these games' rates were known when the rule was written, the split is
post hoc, and the 216 teams of U are reused by every row.

| banked games (the three nominated finals) | neither team wide | both teams wide | gap | 90 %, teams resampled | 90 %, cluster sandwich |
|---|---:|---:|---:|---|---|
| Z1's deals, F + H + P pooled | 54.47 % | 48.34 % | +6.13 pp | [+0.21, +12.41] | [+1.77, +10.48] |
| X76's read's deals, F + H + P pooled | 54.39 % | 50.86 % | +3.53 pp | [−3.30, +9.03] | [−0.80, +7.86] |
| Z1's deals, the mean of each panel's own gap | | | +5.38 pp | | [+1.16, +9.61] |
| X76's read's deals, the mean of each panel's own gap | | | +1.43 pp | | [−3.15, +6.01] |

- **The plan's two figures reproduce through the registered module**: +6.13 and +3.53 pp, with 78 wide teams among
  U's 216 (20, 19 and 39). The plan's intervals were [−0.3, +11.9] and [−3.1, +8.9] (its own 2,000 draws).
- **FINDING: the pooled figure mixes panels.** Two thirds of the both-wide deals are `p72`'s (396 of 604 a file on
  Z1's deals) and most neither-wide deals are `forum72`'s and `heldout72_hpfix`'s, and the finals score 49.4 to 51.7 %
  on `p72` against 52.6 to 55.6 % on the other two. Panel by panel the gap is +11.48 (`forum72`), +4.36
  (`heldout72_hpfix`) and +0.32 pp (`p72`) on Z1's deals and +5.05, −1.00 and +0.25 on X76's. On the panel that
  shares the new panels' source, `heldout72_hpfix`, it reads +4.4 and −1.0 pp, each on about 100 both-wide games a
  file and neither separated from zero. So the prior for `G` is "between 0 and 8 pp", not "about 5".
- **P\*** on Z1's deals: +7.95 pp pooled, +6.97 pp as the mean of the panels' own gaps [+2.17, +11.78].
- **The from-scratch lever's own six files** on `forum72` (Z3a's deals): `br` minus `c50` is +1.67 pp
  [−0.10, +3.44] over every deal, +3.08 pp [+0.05, +6.12] where we pilot a wide team (292 games a file), +0.11 pp
  where Kakuna pilots one and −0.43 pp [−6.39, +5.53] where both teams are wide (78 games a file). The plan's §3
  hint (+3.9 pp for both breadth cells against both pool cells) was another contrast.
- **Two interval methods, and which is right.** "Teams resampled" is the plan's: a game is weighted by the product
  of its two teams' draw counts. §9's simulation shows it is too wide here (it multiplies the game-level noise as
  well as the team-level). The cluster sandwich is the registered rule's; for a split that keeps few teams it may
  be too narrow. Both are printed; neither decides anything.

**Why a blind read when banked games exist.** The banked split reuses 216 teams of which 78 are wide, the wide ones
are concentrated in the panel that is weakest for both pilots, and the cut was made after the rates were known.
`wide72` and `nonwide72` are 144 new teams drawn by a rule written before the draw, alike in everything but width.

## 2. What is played

| arm | file | step | sha256 | what it is |
|---|---|---:|---|---|
| `nom` | `~/gen3ai_archive/x74_swap_dose/finals/r4/rb_x74_swapdose_s7371/final_model.zip` | 460,088,622 | `86382132…0b77b18` | our strongest networks |
| `nom` | `…/rb_x74_swapdose_s7372/final_model.zip` | 460,062,308 | `f9ca2dd0…742a9c` | |
| `nom` | `…/rb_x74_swapdose_s7373/final_model.zip` | 460,062,946 | `e1f7ba5c…e77735c` | |
| `pstar` | `models/rb_x26_s2601/checkpoints/checkpoint_280000170_steps.zip` | 280,000,170 | `814823c5…5ab91ed` | the named baseline |
| `proc` | `models/rb_x35_n1p_s3501/final_model.zip` … `s3505` (five) | 300,061,085 to 300,062,207 | `31261274…`, `4d0f4bdb…`, `b96d4eae…`, `a4a8f9aa…`, `712756da…` | P\* + 20M with half of both sides' teams procedural (Smogon usage): the lever, fork form |
| `c0` | `models/rb_x35_c0_s3501/final_model.zip` … `s3508` (eight) | 300,061,133 to 300,062,191 | `09a6a2df…`, `7e9a9890…`, `99096be8…`, `26835480…`, `bb10cd96…`, `21409eee…`, `455f73c8…`, `8db0a96e…` | P\* + 20M on the pool alone: its control |
| `br` | `models/rb_b1br_s5105/checkpoints/checkpoint_50000082_steps.zip`, `s5106` (`…50000139…`), `s5112` (`…50000126…`) | 50M | `09774228…`, `756bddc0…`, `426e4433…` | BOUNDARY-1's breadth cell (from scratch, half procedural teams, width 128): the lever, from scratch |
| `c50` | `models/rb_b1c_s5101/checkpoints/checkpoint_50000412_steps.zip`, `s5102` (`…50000041…`), `s5110` (`…50000220…`) | 50M | `f706243d…`, `c46ddab8…`, `cbcccec7…` | BOUNDARY-1's control cell: its control |

- **Where each row comes from.** `nom` and `pstar`: Z1's spec (`../z12_nominated_level_2026-12-19/`), the same
  bytes. `proc` and `c0`: H2's `files.json` (`../h2_xcal_2026-12-21/`), which names each run's `final_model.zip`;
  the brief's "300M checkpoints" are these files (the worker's ruling). `br` and `c50`: Z3's `make_spec.py`
  (`../z3_b1_factors_kakuna_2026-12-19/`), the 50M periodic checkpoints BOUNDARY-1's look played. **All 23 were
  re-hashed at this registration and equal those records**; the side pin's own loader reads each as recorded
  ([`pin_load.log`](pin_load.log)). The full digests are in the specs.
- **Opponent:** `metamon:Kakuna`, greedy against greedy, both sides drawing from the panel (a symmetric cell).
- **Seeds and games.**

| leg | spec | files | panels | unit seeds | games a file a panel | units | games |
|---|---|---:|---|---|---:|---:|---:|
| i | [`read_spec_gap.json`](read_spec_gap.json) | 4 | `nonwide72`, `wide72` | 840–899 | 1,200 | 480 | 9,600 |
| ii | [`read_spec_lever.json`](read_spec_lever.json) | 19 | `wide72` | 1200–1229 | 600 | 570 | 11,400 |
| ii-b, only if `D_fork` passes (§6) | [`read_spec_lever_nonwide.json`](read_spec_lever_nonwide.json) | 19 | `nonwide72` | 1200–1229 | 600 | 570 | 11,400 |

- **The seeds are fresh** ([`unit_seeds_check.log`](unit_seeds_check.log)). `python -m main.deals free` names
  840–899 and everything from 1200 as free; `python -m main.deals check` reads the tree with these specs as 65
  claims, 0 undeclared; each spec is `fresh`, sharing a deal with no claim. No cell directory under
  `~/gen3ai_archive` carries a seed of either block (26,685 cell names read; the blind experiments' states are not
  walked, their seeds being in their committed specs).
- **Leg ii and leg ii-b share ONE seed block, on purpose.** They play different panels, so no deal is shared (a deal
  is a panel, a seed and a game: `main.deals` reads them as two fresh claims). The same seeds give both panels the
  same deal skeleton: the lane deals slot `i` of a panel's 72 sorted files from `random.Random(seed)`, so which slot
  meets which, and how often each is used, is identical on the two panels. That is also the design of leg i, where
  the rule forces one seed block for both panels. So every wide-minus-nonwide difference on this page has one
  design, and none is moved by one panel drawing a luckier skeleton. Separate blocks would buy nothing: the teams
  differ, so the games are independent either way. **If leg ii-b is not played, its block on `nonwide72` stays
  reserved**: the spec stays committed, so `main.deals` keeps its 600 deals taken, and they are never played or
  reused.
- **Each block is contiguous, which is what balances team strength.** A unit deals our ten teams from stream `u` and
  Kakuna's from stream `u + 1` and plays each pairing twice in the same roles (`../../../tools/deals.md`). Over a
  contiguous block of `n` seeds, `n − 1` of the `n` streams are piloted once by each side, so a team that is simply
  strong helps both pilots almost equally and cancels in a panel's level. A block is never split or thinned.

## 3. The pin, the checkout, the specs

**The problem.** `wide72` and `nonwide72` were registered on 2026-12-25; the read pin of X72, X74, X75, X76, Z1 and
Z3 is `15136b61634b667bb9da5ccc6647ff9265238829`, which does not know them. A Kakuna unit plays a panel only when
`PANEL_CELLS`, a table in `src/main/x35/kakuna.py`, names it with a committed anchors config pinned by sha256, and
that file is on the reads' play path. A data-only commit cannot add a panel. The worker ruled (2026-12-25) for a
side pin with the two table rows; playing at a main commit would move 98 play-path files, and playing by hand would
lose every `main.reads` guard.

**The side pin: `f1e7aa16fbc8f6f399e484516c69e1a325a0c009`**, the local branch `wide-stage-a-read-pin`: the read
pin plus ONE commit ([`side_pin_proof.log`](side_pin_proof.log), `python side_pin_proof.py`).

| what the commit carries | why it is a registration and not play code |
|---|---|
| `designs/research_state/heldout_panels.json`: the two rows appended | every older row and every top-level field is byte-identical; the file is byte-equal to this branch's (sha256 `0eac99c4bbb9ae2330a69a6f15f52f71a2253cc2f0155037d2f80bd8cd243ab9`). A panel's identity is its own row |
| `../wide_panel_2026-12-25/`: the 144 team files, two manifests, the draw log, README, scripts | byte-equal to this branch's folder |
| the two anchors configs there | X37a's committed `forum72` cell with four values changed: the note, Metamon's team set, our team dir, Foul Play's team dir |
| `src/main/x35/kakuna.py`: nine added lines, none removed | TABLE LINES ONLY: `MATCHED_CELLS` (`wide72`, `nonwide72`), merged into `PANEL_CELLS` as `DIAGNOSTIC_CELLS` is. No function is touched; `UNFAMILIAR` is unchanged |
| `kakuna_test.py`, `heldout_panels_test.py` | the three assertions that list the panel set and the cell set |

- **The play path** (computed by the pin's own `main.reads.playpath`, and again by this branch's): 1,747 files at
  both commits; exactly two differ, `heldout_panels.json` and `kakuna.py`. Digests `4e548728…d9b289` (read pin) and
  `462a7b4c…f3b4a5` (side pin).
- **The engine is the read pin's.** No Rust source, Cargo file, `data/` byte, model or inference file moves. The
  checkout's own build stamps `port=f0fe71f6c54757b2/95;env=c0b7c649acfb48d8/130`, the engine of X74, X76, Z1 and
  Z3.
- **The regime differs from Z1's, by construction.** Both panels are new, so their per-panel ids and the three group
  ids are new and are read from the first units; no banked row is imported or pooled by any rule here. Expected and
  UNVERIFIED until a unit stamps them: the same peer code as Z1's units (`9cc9caacde85f8ea`) and policy mode `eval`.
  Whether Metamon's older packer played one of these files differently (`peer_pack_changed`) is a regime stamp only
  the first unit computes; it is one value per panel.
- **The clean checkout: `/home/goodlad/dev/gen3ai-reads/wide_reads_f1e7aa16`**, a detached worktree at the side
  pin, bootstrapped with its own Rust build, tracked tree clean. `python -m main.reads check-spec` exits 0 there for
  each spec, `is_head: true`, `play_path_differs_at_head: 0`
  ([`check_spec_at_pin_gap.txt`](check_spec_at_pin_gap.txt), [`…_lever.txt`](check_spec_at_pin_lever.txt),
  [`…_lever_nonwide.txt`](check_spec_at_pin_lever_nonwide.txt)).
- **A PLAY pin, never a training pin.** Four tests are red at the side pin by design: three corpus manifests record
  the registry's sha256 (this branch rebuilt them) and one gate tracks the human rowsets. No Kakuna unit reads a
  corpus or a rowset.
- **Can the side pin play every team? Yes, by its own checks, with no game** ([`pin_coverage.log`](pin_coverage.log),
  `python pin_checks.py coverage` from the checkout). For all 144 teams: the pinned validator accepts each; the
  engine's coverage oracle `scan_move_probe` (the checkout's build) answers `ran` for all 121 species, 203 move, 19
  item and 72 ability ids counted per panel (79 + 42 species, 119 + 84 moves); the data facade resolves each; our
  side builds and validates 72 packs a panel and the validator's re-pack plays the same sets; Kakuna's pack check
  passes on every paste. The pin's team-set digest of each directory equals its registry row.
- **Can one group hold the forks and BOUNDARY-1's files? Yes** ([`pin_load.log`](pin_load.log), `python
  pin_checks.py load`). The play tool's loader at the side pin loads all 23 files `bare` in mode `eval`. Those two
  values are the only parts of a unit's regime id that depend on the file, so leg ii is one spec, not two.
- **Three specs, because of the rule's shape.** `b1_kakuna` takes ONE anchor group in which every file plays every
  panel at one seed range. Leg i needs four files on both panels; leg ii nineteen files on one; leg ii-b is
  planned and played only after stage 1, so it is a read of its own. sha256: `read_spec_gap.json`
  `3ac1cd3f09d8f4e8f651a6b4ac47fe4df816b5cb0c6410e75186569b14444284`; `read_spec_lever.json`
  `39d2c3c124cc07af7ed00d7cbe339ed99f4d1b0c8cf0405ba1a60e4f55d3ea55`; `read_spec_lever_nonwide.json`
  `2bfba5333e0533d98b27d3aa18fdaf8002b51c12ecc89186451d9c8f35cfe950`. All by [`make_spec.py`](make_spec.py);
  `allow_partial_at_stop` false, `rederived_guards` `count`.
- **The rule's own verdict lines are REPORTED, never deciding.** The rule classifies contrasts of arms on equally
  weighted panels with a two-way interval; it knows neither a difference between panels nor a threshold. Leg i's
  spec registers `nom` minus `pstar` on each panel so that the spec is valid (a group needs a contrast); legs ii
  and ii-b register `D_fork` and `D_scratch` themselves, and [`wide_rule.py`](wide_rule.py) refuses to run unless
  its own numbers equal the rule's for those contrasts to 1e-9.

## 4. Leg i: the wide gap

`python wide_rule.py verdict` computes everything from the records' `inputs` through the rule's own functions;
[`selfcheck.log`](selfcheck.log) shows it reproducing Z1's committed verdict (16 statistics, one of them with
panel weights of both signs, which is `G`'s shape) and X76's and Z3a's committed records (12 contrasts) to 1e-9.

    G = mean over the three `nom` files of [wins / games on nonwide72]
      − mean over the three `nom` files of [wins / games on wide72]

- **What differs between the two terms is the wide rule.** Both panels share their source, the walk, the repair and
  the exclusions. In each term both sides draw from the same panel on a contiguous seed block, so team strength is
  balanced (§2). What is left in a panel's level is how our networks handle those teams relative to how Kakuna
  does.
- **The GO rule reads the point estimate**, compared with 3 pp by exact fractions of the counted games (§7).
- **The interval, REPORTED: files fixed, clustered on teams, 90 %.** The rule's `V_T`: the cluster sandwich of the
  per-game linear terms, clusters across the three files, each panel a stratum; once with the team we pilot as the
  cluster, once with a team as one cluster in either role; the wider is quoted. It reads "these three files, on
  other teams and deals like these". Beside it the rule's two-way interval (2 seed degrees of freedom).

## 5. Leg ii: the lever on files we already own

Both sides draw from `wide72`; every file of the group plays the same deals (common random numbers).

    D_fork    = mean(the five `proc` files) − mean(the eight `c0` files)      on wide72
    D_scratch = mean(the three `br` files)  − mean(the three `c50` files)     on wide72

- **`D_fork` is in the GO rule** as a point estimate. **`D_scratch` is REPORTED and is not in the rule**: it is the
  same lever from scratch at 50M, where BOUNDARY-1 found breadth costs 5 pp in-house and stopped the cells.
- Each is quoted with its files-fixed interval and with the rule's two-way interval (seeds × teams: 11 and 4 seed
  degrees of freedom), which is the one that reads "a lever like this, on other seeds".
- **What the lever was.** Half of both sides' teams from 12,000 procedural teams drawn from Smogon usage
  (`n1_proc_v1`). 2.3 % of them carry Reflect, and 1.6 to 2.7 % of the Pokémon slots in corpora of this kind hold a
  species the pool lacks (the plan's §3 and §5). It is a usage-level dose of width, not the targeted corpus WIDE-1 would train on.

## 6. Leg ii-b: the same lever on `nonwide72` — REPORTED, CONDITIONAL on leg ii

**The question it answers.** The October forks' reported gains sat on the panels that were both the widest and the
nearest to their corpus (`p72` +2.86 pp, `heldout72_hpfix` +4.14 pp, against `forum72` +0.55 pp). A gain on
`wide72` alone cannot say whether training on wider teams helps on WIDE teams or on any unfamiliar ladder team.
`nonwide72` is unfamiliar ladder teams that are not wide.

- **The condition.** Leg ii-b is played **iff, in the stage-1 verdict, `D_fork` passes its threshold by §7's own
  comparison**: above +1.0 pp by more than 0.005 pp. If `D_fork` does not pass (AT-BOUNDARY included), or leg ii is
  VOID, leg ii-b is NOT played, and the record says: **"leg ii-b not played: the lever leg did not pass, so there is
  nothing to explain"**. The condition reads `D_fork` alone: neither `G`, `D_scratch` nor the GO line enters it (a
  VOID leg i leaves it standing).
- **When it is not played** its spec stays committed, byte for byte, and its seed block 1200–1229 on `nonwide72`
  stays reserved: never played, never reused (§2).
- **What is reported when it is played:** `D_fork` and `D_scratch` on `nonwide72`; each contrast's difference,
  `wide72` minus `nonwide72`; and each arm's own gap. All through §4's intervals, the two records merged by file.
- **It decides nothing, is not in the GO rule, and cannot move the GO line.** The line is final at stage 1 (§10);
  `wide_rule.py` computes stage 1 from the records of legs i and ii alone, and stage 2 refuses unless those two
  records reproduce the stage-1 verdict on file exactly. A VOID of leg ii-b voids its own numbers only.
- **What the condition does to its numbers.** `D_fork` on `nonwide72` is not selected by the condition and is read
  as it stands. `D_fork` on `wide72` is seen beside it only after it passed, so there it is expected to exceed the
  truth, and with it the `wide72`-minus-`nonwide72` difference: by +1.7 pp when the lever has no effect on either
  panel, +1.0 at a true +1, +0.5 at +2 and +0.1 at +3 (§9). **So leg ii-b's first number is `D_fork` on `nonwide72`
  itself; a positive difference of up to about 2 pp is what selection alone gives.**
- **Its price is its own and conditional:** 11,400 games, about 10 to 11 hours of one lane at three units at once
  (§11); nothing if `D_fork` does not pass.

## 7. The GO rule

Accepted by the coordinator on 2026-12-25 with the plan; word for word:

> GO if A3-i's wide gap is 3 pp or more (point estimate) **and** A3-ii's procedural forks minus their controls is
> +1.0 pp or more on W72 (point estimate; a no-effect lever passes about one time in five, a +3 pp lever 19 times in
> 20, ESTIMATE). The owner may also say GO for the ladder's sake alone. Otherwise NO-GO, and the record says "team
> width is not what limits us against Kakuna".

**Its terms.** "A3-i's wide gap" is `G` of §4. "A3-ii's procedural forks minus their controls on W72" is `D_fork`
of §5. W72 is the panel `wide72`. `D_scratch` is REPORTED and is not in the rule; nor is anything of leg ii-b, which is
played after the GO line is final (§6, §10).

**How it is compared.** `G` and `D_fork` are exact fractions of the counted wins and games. A leg passes iff its
value exceeds its threshold by more than 0.005 pp. A value within 0.005 pp of its threshold, on either side, is
flagged AT-BOUNDARY and that leg does not pass (root rule 8; Z1's precedent). `wide_rule.py verdict` at stage 1
prints both legs, the line `GO` or `NO-GO` with the registered words and whether leg ii-b is played, and exits 0;
it exits 3 with no GO line when VOID (§10). The same comparison of `D_fork` is leg ii-b's condition (§6).

**The quote's ESTIMATE, measured (§9).** For `D_fork` at this read's 600 games a file: a lever with no effect
passes 21 times in 100 (18 if these thirteen files are taken as given), a +3 pp lever 95 times in 100 (96).
For `G` at 1,200 games: a true gap of 0 passes 10 times in 100, of 3 pp 50, of 5 pp 80.

**Every number is reported with its team-clustered interval**, and with the two-way interval where an arm holds
several files, but the rule reads the point estimates, as registered. So a GO is not a claim that either number is
separated from its threshold, and a NO-GO is not a claim that it is below it.

**What each outcome licenses** (the plan's §2.5 and §6.4, restated).

| outcome | licenses | does not license |
|---|---|---|
| `GO` | Stage B, WIDE-1, goes to the OWNER as a proposal with these two numbers: three forks of the nominated finals trained 20M more steps with a quarter of both sides' teams from a Smogon-built corpus in which every team is wide, against X76's banked round-1 finals, read on `wide72` against Kakuna; about 18 GPU-h, hard cap 23; its own full registration, its own corpus (cut after `wide72`, never from it) and its own outcomes (`WIDER`, `WIDER-AT-A-PRICE`, `NOT-SEPARATED`, `NOT-DELIVERED`, `BEHIND` / `TOO-COSTLY`) | a launch: Stage B is NOT approved by this read. "Width limits us": the rule reads point estimates. Any adoption |
| `NO-GO` | the record says "team width is not what limits us against Kakuna"; WIDE-1's GPU hours go to the next card; the owner may still say GO for the ladder's sake alone (the plan's §2.4: a third to a half of the teams people bring are wide, and that exposure is not measured here) | "width does nothing"; "the model plays wide teams as well as others"; anything about people on the ladder |

**Never licensed, whatever the line:** a baseline, recipe or default change; a statement about another opponent or
another Kakuna checkpoint; a ranking of files; a level of ours "on wide teams" quoted without `nonwide72`'s beside
it (the panels are ladder reconstructions, §8).

## 8. REPORTED, never deciding, never pooled into the verdict

- **Leg ii-b's numbers, when it is played** (§6), at stage 2.
- **`G` for P\***, and the finals' `G` minus P\*'s on the same deals; each `nom` file's own `G`; every arm's level
  on each panel; the rule's verdict lines and bootstraps; ties, turn caps and counted units per cell.
- **`G` by kind of wide team** (24 teams each). For kind k: the piloting shift (our rate when we pilot a kind-k
  team minus our rate on all of `wide72`), the facing shift (the same when Kakuna pilots one), and
  `G_k = L(nonwide72) − [R(we pilot k) + R(Kakuna pilots k) − L(wide72)]`. A team that is merely weak moves the two
  shifts in opposite directions, so their sum is what is left of our own handling (first order; the plan's §2.2
  method). The three `G_k` average to `G` when the kinds are dealt equally often.
- **The banked games of the same files on `forum72` and `heldout72_hpfix`** (Z1's and X76's reads), split by the
  module into deals where neither team is wide and deals where both are: §1 and [`banked.log`](banked.log). They
  were computed before any game of this read and are not recomputed with it.
- **What `wide72` can and cannot speak for.**
  - Its content follows what the source's players brought. Kind a: 23 species the pool lacks (Blastoise 4, Tauros
    3, and 21 others once or twice). Kind b: Heal Bell 6, Fake Out 5, Stun Spore 4, Moonlight 2 and eight moves once
    each. Kind c: Rain Dance 11, Sunny Day 6, Destiny Bond 6, Endure 5.
  - Reflect, Light Screen, Encore, Safeguard, Mirror Coat, Pain Split and Mean Look are on ONE team each, and no
    team carries Yawn, Torment, Block, Trick or Haze. **It measures the wide game as played, not screens or
    Encore.** A small `G` says nothing about a team built around a screen.
  - Its teams are replay reconstructions: the Pokémon and the moves a replay showed are a person's, the unrevealed
    fields are usage draws and Hidden Power is repaired (70 teams, 186 sets; all 72 of `nonwide72`). Both panels
    share this, so it cancels in `G` to first order, but a level on either panel is not a level "on ladder teams".
  - Metamon builds its training data from replays of this kind, so both panels resemble what Kakuna trained on more
    than a forum team does. That too is shared by the two panels.
  - "Wide" is relative to the pool at this commit (719 teams, 69 species, 109 moves; fingerprints in the manifests).

## 9. Power ([`power.log`](power.log): `python wide_rule.py power`)

**How it was measured.** The plan's ±2 pp and "one in five, 19 in 20" were arithmetic on other frames' intervals.
Here every variance is the registered estimator's (the rule's cluster sandwich, the wider scheme), computed on the
archived unit rows of four RECORDED reads at the read pin (Z1, X74's, X76's and Z3a), restricted to the first and
the last contiguous block of 30, 40 and 60 unit seeds. The sandwich clustered on the DEAL instead of the team gives
the part that is binomial noise and the luck of the pairing (more games buy it); the rest is carried by the teams
(more games do not). P(pass) is a normal approximation at the measured standard error.

**`G`: a difference of two levels on two different sets of 72 teams, so team variance does not cancel.** One
panel's level of the three finals, nine banked cells (three reads × three panels):

| games a file a panel | 600 | 800 | 1,200 |
|---|---:|---:|---:|
| SE of one panel's level, the nine cells (min to max) | 1.76 to 2.38 pp | 1.61 to 2.21 | 1.37 to 1.96 |
| mean variance (pp²), of which deal-level | 4.16, 2.88 | 3.50, 2.17 | 2.78, 1.47 |
| **SE of `G`**, two panels like the mean banked cell (the central case) | 2.88 pp | 2.64 | **2.36** |
| SE of `G`, both panels like `heldout72_hpfix` (their source) | 2.76 | 2.50 | 2.19 |
| SE of `G`, `wide72` like `p72`, `nonwide72` like `heldout72_hpfix` | 2.93 | 2.66 | 2.36 |

| P(`G` ≥ 3 pp), central case, at a true gap of | 0 | 2 | 3 | 4 | 5 | 6 | 8 |
|---|---:|---:|---:|---:|---:|---:|---:|
| 600 games | 0.15 | 0.36 | 0.50 | 0.63 | 0.76 | 0.85 | 0.96 |
| 800 games | 0.13 | 0.35 | 0.50 | 0.65 | 0.77 | 0.87 | 0.97 |
| **1,200 games** | **0.10** | 0.34 | 0.50 | 0.66 | **0.80** | 0.90 | 0.98 |

- **How much is the 72 teams.** Fitting V = A + B / games through 600 and 1,200: A = 1.41 pp² a panel, which is 34 %
  of a level's variance at 600 games and **51 % at 1,200**. With unlimited games the SE of `G` would still be
  1.68 pp: P(`G` ≥ 3 | a true 5) could not exceed 0.88, nor P(`G` ≥ 3 | a true 0) fall under 0.04. A sharper `G`
  needs more teams, and each panel has 72.
- **Three checks of the measurement.** (1) The deal part by replication: one panel's level on three reads' deals
  shares its teams, and its variance across the three reads is 1.04 pp² (6 df) against the measured 1.47. (2) A
  simulation with known truth through the lane's deal and this file's code (1,000 simulated reads a row): the true
  SD of `G` is 2.27 to 2.36 pp where the sandwich says 2.41 to 2.42, its 90 % interval covers 0.89 to 0.93, and P(`G` ≥ 3)
  is 0.087 at a true 0 and 0.792 at a true 5 where the normal approximation says 0.093 and 0.801. (3) The plan's
  team bootstrap on the same simulated reads says 3.30 pp where the truth is 2.50: it is too wide, which is why
  §1's two interval columns differ.
- **Wide teams are not more varied than the others** in the banked reads: the mean squared team sum of a level's
  linear terms, wide teams over the rest, has a geometric mean of 0.99 over the nine cells (0.40 to 2.13).

**`D_fork` (5 files against 8) and `D_scratch` (3 against 3): contrasts on common deals, so the teams cancel.**

| | games a file | SE, files fixed | deal-level share | SE, seeds resampled | P(D ≥ +1.0 pp) at a true 0 / +1 / +2 / +3 / +5 (seeds resampled) |
|---|---:|---:|---:|---:|---|
| `D_fork` | **600** | 1.10 pp | 91 % | **1.24** | 0.21 / 0.50 / 0.79 / **0.95** / 1.00 |
| `D_fork` | 800 | 0.95 | 91 % | 1.10 | 0.18 / 0.50 / 0.82 / 0.96 / 1.00 |
| `D_fork` | 1,200 | 0.79 | 89 % | 0.97 | 0.15 / 0.50 / 0.85 / 0.98 / 1.00 |
| `D_scratch` | **600** | 1.52 | 96 % | 1.52 | 0.25 / 0.50 / 0.74 / 0.91 / 1.00 |
| `D_scratch` | 800 | 1.32 | 97 % | 1.32 | 0.22 / 0.50 / 0.78 / 0.94 / 1.00 |
| `D_scratch` | 1,200 | 1.06 | 99 % | 1.06 | 0.17 / 0.50 / 0.83 / 0.97 / 1.00 |

- **`D_scratch` is measured on its own six files** (Z3a's rows on `forum72`). Their within-arm variance at 1,200
  games (0.37 pp²) is below what sampling alone gives (2.39 pp²), so no between-seed variance is detected.
- **`D_fork`'s files have no archived unit rows at this pin**, so its files-fixed variance is measured on X74's 18
  sibling files of one parent: 200 seeded splits into 5 against 8 on each U panel (0.76 to 1.63 pp across splits at
  600 games). The between-file variance is the real files' own, from their committed rates on `forum72` (1,200
  games each): 0.70 pp² for `proc` and 1.42 for `c0` after subtracting sampling (1.88 pp²); taken without that
  subtraction (an upper reading, 2.58 and 3.30) the SE at 600 games is 1.46 pp and a +3 pp lever passes 0.91.
- **Here more games do buy precision**: nine tenths of the variance is deal-level.
- **Half-widths of the 90 % intervals at the chosen sizes** (the t quantile times the measured SE): `G` ±3.9 pp;
  `D_fork` ±1.8 pp with the files fixed and about ±2.2 pp two-way (11 seed degrees of freedom); `D_scratch`
  ±2.5 pp and about ±3.2 pp (4).

**The choice of games, by the brief's rule** (the smallest of 600, 800 and 1,200 that gives P(`G` ≥ 3 | a true 5)
≥ 0.80 with P(`G` ≥ 3 | a true 0) ≤ 0.10, and P(`D_fork` ≥ 1 | a true +3) ≥ 0.90):

- **Leg i: 1,200 games a file a panel, and no size meets the rule.** At 1,200 the central case gives 0.801 and
  0.101: the first bar is met and the second is missed by 0.001. At 600 and 800 both are missed (0.755 / 0.149,
  0.775 / 0.128). If both panels behave like `heldout72_hpfix` the figures at 1,200 are 0.82 and 0.09.
- **What leg i can and cannot see.** It tells a gap of 6 pp or more from none (0.90 against 0.10). It cannot tell
  2 pp from 4 pp (0.34 against 0.66), and at a true 3 pp the rule is a coin. The 90 % interval of `G` will be
  about ±3.9 pp wide on each side.
- **Leg ii: 600 games a file** meets the rule (0.947; 0.914 on the upper reading). **Leg ii-b: 600**, as leg ii, so
  that each wide-minus-nonwide difference weighs its two panels alike.

**How often leg ii-b is played.** It is the lever leg's own pass probability:

| true `D_fork` | 0 | +1 | +2 | +3 | +5 |
|---|---:|---:|---:|---:|---:|
| P(leg ii-b is played), seeds resampled | 0.21 | 0.50 | 0.79 | 0.95 | 1.00 |
| the same, these thirteen files taken as given | 0.18 | 0.50 | 0.82 | 0.96 | 1.00 |
| expected games in all (21,000 certain) | 23,375 | 26,682 | 29,999 | 31,791 | 32,393 |
| E[`D_fork` on `wide72`, given played] minus the truth | +1.70 pp | +0.99 | +0.45 | +0.14 | +0.00 |

The last row is the selection §6 names: leg ii-b's wide-minus-nonwide difference inherits it when the lever's true
effect is the same on both panels.

**P(GO)** = P(`G` ≥ 3) × P(`D_fork` ≥ 1): the two legs play different files on different seeds, and `wide72`'s
team effects cancel inside `D_fork`.

| true `G` \ true `D_fork` | 0 | +1 | +2 | +3 | +5 |
|---|---:|---:|---:|---:|---:|
| 0 pp | 0.02 | 0.05 | 0.08 | 0.10 | 0.10 |
| 2 pp | 0.07 | 0.17 | 0.26 | 0.32 | 0.33 |
| 3 pp | 0.10 | 0.25 | 0.39 | 0.47 | 0.50 |
| 4 pp | 0.14 | 0.33 | 0.52 | 0.63 | 0.66 |
| 5 pp | 0.17 | 0.40 | 0.63 | 0.76 | 0.80 |
| 6 pp | 0.19 | 0.45 | 0.71 | 0.85 | 0.90 |
| 8 pp | 0.20 | 0.49 | 0.78 | 0.93 | 0.98 |

## 10. Validity, blinding, two stages with one look each

- **`main.reads`' guards run unchanged** in each read: the model bytes re-hashed before every unit, the pin and
  clean-tree guard, one regime id per (group, panel), one engine, the side identities, the re-derived forced-end
  and peer-fault guards in `count` mode, the rule's own refusals (a unit without per-game rows, Kakuna's team per
  game or the turn-cap flag; a deal whose teams differ between files) and its INCONCLUSIVE conditions (a file-panel
  under 95 % of its registered games, or over a quarter of its games at our turn cap). Before every unit the runner
  re-checks the cell's config and both sides' team directories against the registry row.
- **STAGE 1: legs i and ii, read once, together.** Legs i and ii stay blind to each other until both are complete:
  before every planned unit of BOTH is counted, only `python -m main.reads status`, the slot status and supervisor
  event lines are read, a lane's log only through `grep -v -i won`; no `cells.json`, no `assemble`, no cell file,
  of either leg. Then `python -m main.reads record` ONCE per leg, then `wide_rule.py verdict --gap … --lever … --out
  <stage1.json>` ONCE. It gives `G`, `D_fork`, `D_scratch`, every reported number of the two legs, **the GO line,
  which is FINAL and never recomputed**, and one line saying whether leg ii-b is played (§6). The script refuses
  to write over a stage's verdict file.
- **STAGE 2: leg ii-b, only when stage 1 says play, read once.** Only then is leg ii-b planned and played, blind
  until its last unit by the same rule. Then one `record`, then `wide_rule.py verdict --gap … --lever …
  --lever-nonwide … --stage1 <stage1.json> --out <stage2.json>` ONCE, on the three records together. It recomputes
  stage 1 from the first two records and **refuses unless the result equals the stage-1 verdict on file exactly**;
  it copies the GO line from stage 1 and adds leg ii-b's REPORTED numbers. **A stage-2 verdict after a stage 1 that
  said "not played" is refused**, as is leg ii-b's record given without the stage-1 file.
- **Nothing of leg ii-b can move the GO line.** Stage 1 takes two records and nothing else; stage 2 changes no
  stage-1 number. [`selfcheck.log`](selfcheck.log) step 7 and [`rehearse.log`](rehearse.log) hold it on synthetic
  records: a leg ii-b record of any content (a planted effect of −20 pp, every file 30 pp up, VOID, of another
  rule, on another engine) leaves stage 1's line and numbers unchanged; other records for legs i or ii, or an
  edited stage-1 file, are refused; a stage 2 after "not played" (`D_fork` not passing, or leg ii VOID) is refused.
- **VOID.** At stage 1 `wide_rule.py verdict` exits 3 and prints no GO line when a record of leg i or leg ii is of
  another rule or spec, not `COMPLETE`, with `cells_inconclusive`, with the rule's decision INCONCLUSIVE, with other
  arms or other bytes than §2's, or when the two records are on two engines. A leg that is VOID reports no number;
  the other leg's numbers stand. Leg ii VOID: leg ii-b is not played. Leg i VOID with leg ii valid: the GO line is
  VOID and leg ii-b's condition is still read from `D_fork`. At stage 2 a VOID of leg ii-b (the same conditions, or
  another engine than leg ii's) voids leg ii-b's numbers only. A VOID is reported with its reasons; nothing is
  re-dealt on other seeds without a dated amendment.
- **No partial read.** `--hours` bounds a supervisor's life and is not a registered stop; a lane that ends early is
  resumed until every planned unit is counted or uncounted by a guard.
- **One look a stage.** No interim look and no stopping rule inside a stage; leg ii-b is never planned, played or
  read before stage 1's verdict is written, and never after a stage 1 that said "not played".
- **The operator's smoke (§12) is in no read**: its games are at unit seed 9991 in scratch states, and
  `wide_rule.py` refuses its records as VOID (another spec).

## 11. Price, lanes, disk

| | units | games | one lane, three units at once | one unit at a time | disk |
|---|---:|---:|---:|---:|---:|
| leg i | 480 | 9,600 | 8.5 to 9.3 h | 15.4 h | 3.3 GiB |
| leg ii | 570 | 11,400 | 10.1 to 11.0 h | 18.2 h | 4.6 GiB |
| **CERTAIN: stage 1** | **1,050** | **21,000** | **18.6 to 20.3 h** | **33.6 h** | **7.9 GiB** |
| CONDITIONAL: leg ii-b, only if `D_fork` passes | 570 | 11,400 | 10.1 to 11.0 h | 18.2 h | 4.6 GiB |
| if leg ii-b is played | 1,620 | 32,400 | 28.7 to 31.3 h | 51.8 h | 12.5 GiB |

- **How likely the conditional part is** (§9): 0.21 if the lever has no effect on `wide72`, 0.50 at a true +1 pp,
  0.95 at +3. It cannot start before stage 1 is read, so it never runs beside legs i and ii.
- **Rate, measured at this pin.** Three units at once: Z3 played 14,380 games in 13.9 h and 21,580 in 19.1 h (1,035
  and 1,130 games an hour); X76's read about 1,012. One unit alone: 115 s for 20 games (Z1's smoke), 625 an hour.
  **UNVERIFIED on these panels:** weather, Destiny Bond and stall teams may run longer games; the smoke measures it.
- **Lanes.** `--concurrency 3` at most, and what the heavy slots admit: each unit is its own 12 GiB short-lane
  `mem_cap` job at nice 19 on the agent cores. The lanes are shared with COOL's Kakuna read (19,200 games), the
  Foul Play read and the owner's add-on. **COOL's Kakuna read goes first on the CPU after 2026-12-27 11:00 PST**
  (the coordinator's ruling). Placing legs i and ii, and whether they run one after the other or one lane each, is
  the coordinator's; the two do not depend on each other's order. Leg ii-b follows stage 1, if at all.
- **Disk.** About 0.33 MiB a game (X76's state) plus the model copies (0.22, 0.93 and 0.93 GiB), in
  `~/gen3ai_archive/wide_reads_2026-12-25/`. The box had 99 GiB free (90 % used) on 2026-12-25. The states are never
  deleted by this unit.
- **GPU: none.**

## 12. The launch checklist, in two stages (the operator's; nothing here was run for the registration unless marked DONE)

**The coordinator's rulings (2026-12-25, before landing and before any game).** The Metamon cache install (step 2),
the smoke (step 3) and the start of the legs (step 4) each **wait for the coordinator's word**. COOL's Kakuna read
goes first on the CPU after Sunday 2026-12-27 11:00 PST.

`<main>` is the main checkout once this page has landed; `CO` = `/home/goodlad/dev/gen3ai-reads/wide_reads_f1e7aa16`;
`W` = `<main>/designs/research_state/measurements/wide_reads_2026-12-25`; `A` =
`~/gen3ai_archive/wide_reads_2026-12-25`. Every command with `CUDA_VISIBLE_DEVICES=""`; the env's interpreter.

```bash
# 0. DONE at registration: the side pin, the checkout, its Rust build, check-spec (exit 0), plan in a scratch state.
# 1. the coordinator, at landing: keep the side pin on the remote under a tag, as the earlier play pins are
git -C <main> tag wide-reads-play-f1e7aa16 f1e7aa16fbc8f6f399e484516c69e1a325a0c009
git -C <main> push origin refs/tags/wide-reads-play-f1e7aa16
# 2. ON THE COORDINATOR'S WORD: the two team sets, outside git (ADDITIVE: new directories only; it refuses anything
#    that exists with other bytes)
for d in /home/goodlad/dev/metamon/cache/teams/gen3ai_*; do
  echo "$(cd $d && find . -type f -print0 | sort -z | xargs -0 sha256sum | sha256sum | cut -c1-64)  $d"; done > before.txt
python <main>/designs/research_state/measurements/wide_panel_2026-12-25/scripts/make_kakuna_cells.py install --dry-run
python <main>/designs/research_state/measurements/wide_panel_2026-12-25/scripts/make_kakuna_cells.py install
#    then the same hash loop into after.txt: every line of before.txt must be in after.txt unchanged (the 19 lines of
#    metamon_team_sets_before.txt in this folder are the state on 2026-12-25), plus two new lines
cd $CO && export PYTHONPATH=$PWD/src && git status --short | wc -l      # 0
python -m main.x35.kakuna panels                                        # all seven cells OK
# 3. ON THE COORDINATOR'S WORD: THE SMOKE, in no read: 18 units, 360 games, unit seed 9991, about 35 minutes one
#    unit at a time
python $W/make_spec.py --smoke $A/smoke
for s in gap lever; do
  python -m main.reads plan --spec $A/smoke/smoke_$s.json --state $A/smoke/${s}_state
  nice -n 19 taskset -c "$(python -m utils.core_split agent-cpus)" python -m main.reads run \
      --state $A/smoke/${s}_state --lane anchor --hours 2 --concurrency 1
  python -m main.reads record --state $A/smoke/${s}_state --out $A/smoke/${s}_record.json
done
python $W/wide_rule.py verdict --gap $A/smoke/gap_record.json --lever $A/smoke/lever_record.json \
    --out $A/smoke/verdict.json                                         # from <main>: exit 3, VOID (another spec)
# 4. STAGE 1, ON THE COORDINATOR'S WORD and after COOL's Kakuna read is placed: legs i and ii (either order, or one
#    lane each). Leg ii-b is NOT planned here.
for leg in gap lever; do
  python -m main.reads check-spec --spec $W/read_spec_$leg.json
  python -m main.reads plan --spec $W/read_spec_$leg.json --state $A/$leg/state
  setsid nohup nice -n 19 taskset -c "$(python -m utils.core_split agent-cpus)" python -m main.reads run \
      --state $A/$leg/state --lane anchor --hours 48 --concurrency 3 > $A/$leg/anchor_lane.log 2>&1 &
done
# 5. STAGE 1's look, when every planned unit of BOTH legs is counted (status only, until then): ONE record a leg,
#    ONE verdict. Its GO line is FINAL. It prints whether leg ii-b is played.
for leg in gap lever; do
  python -m main.reads record --state $A/$leg/state --out $A/$leg/record.json; done
python $W/wide_rule.py verdict --gap $A/gap/record.json --lever $A/lever/record.json --out $A/stage1.json  # from <main>
# 6. STAGE 2, ONLY IF stage 1 printed "leg ii-b IS PLAYED". Otherwise STOP: the record says "leg ii-b not played: the
#    lever leg did not pass, so there is nothing to explain", and unit seeds 1200-1229 on nonwide72 are never played.
python -m main.reads check-spec --spec $W/read_spec_lever_nonwide.json
python -m main.reads plan --spec $W/read_spec_lever_nonwide.json --state $A/lever_nonwide/state
setsid nohup nice -n 19 taskset -c "$(python -m utils.core_split agent-cpus)" python -m main.reads run \
    --state $A/lever_nonwide/state --lane anchor --hours 48 --concurrency 3 > $A/lever_nonwide/anchor_lane.log 2>&1 &
# 7. STAGE 2's look, when every planned unit of leg ii-b is counted: ONE record, ONE verdict on the three records.
python -m main.reads record --state $A/lever_nonwide/state --out $A/lever_nonwide/record.json
python $W/wide_rule.py verdict --gap $A/gap/record.json --lever $A/lever/record.json \
    --lever-nonwide $A/lever_nonwide/record.json --stage1 $A/stage1.json --out $A/stage2.json    # from <main>
```

**What the smoke proves, and what a failure looks like.** It is the first time either cell plays.
1. Both cells play at the side pin: the install is right, Kakuna's peer packs every file it draws, the units count.
   A failure is a unit refused at preflight naming the cell, or a peer startup error naming a file.
2. **One regime id a panel with every family in one group** (two `proc`, one `c0`, two `br`, one `c50` on both
   panels in the smoke's lever group). §3 settled this from the loader; the smoke shows it on real units. A refusal
   would be the group INCONCLUSIVE with "spans" two ids, peer codes or policy modes in `status` or at `record`; the
   remedy is then an amendment splitting leg ii (and leg ii-b) by family on the same seed block, before any read
   game.
3. A panel unit writes its capture and per-game rows with Kakuna's team draws, so the rule's inputs assemble.
4. `record` and `wide_rule.py verdict` run on real records; the verdict refuses them as VOID (another spec).
5. The rate on these panels, against §11's price; and the `peer_pack_changed` stamp of each panel.
The smoke's games enter nothing; a smoke that fails is fixed and re-run before the first read unit.

**Rehearsed for the registration, with no game:** `check-spec` (exit 0, three specs and the two smoke specs);
`plan` for each spec in scratch states (480, 570 and 570 units planned, the models copied and re-hashed, with
neither team set installed); `status` on a planned state; `python -m main.x35.kakuna panels` (the five older cells
OK, the two new ones missing only their two directories); `wide_rule.py selfcheck`; and `wide_rule.py rehearse`
([`rehearse.log`](rehearse.log)): synthetic records with a planted gap and lever effect, decided by the rule's own
`decide` on the registered params, give GO with leg ii-b played and NO-GO with it not played, as planted; a record
on other bytes, not `COMPLETE` or of another spec is VOID; the two stages keep their order (§10), on the command
line too: a stage's verdict file is written once, stage 2 needs stage 1's file, and stage 2 after "not played" is
refused and writes nothing.

## 13. Limits

1. **Two panels of 72 teams from one source.** `G` generalises to teams like these, drawn from `hl_05_26` by this
   walk. It is not a gap "on wide teams people build" in general: forum-built teams could not be used (the first
   design's forum stratum would have re-cut a training corpus).
2. **One opponent, one regime.** Kakuna, checkpoint 34, greedy against greedy, this engine. Kakuna is not a person:
   the plan's ladder exposure (§2.4) is not measured.
3. **`G` is about three sibling files of one parent**; the two-way interval beside it has 2 seed degrees of freedom.
4. **The lever in leg ii is not WIDE-1's.** The forks trained on usage-level procedural teams for 20M steps from
   P\*, not on a targeted wide corpus from the nominated finals. A small `D_fork` bounds that lever, on these teams.
5. **`D_scratch`'s cells are 50M-step networks** that BOUNDARY-1 stopped for an in-house cost; their levels are far
   below the finals'.
6. **The rule reads point estimates** at thresholds the read cannot resolve finely (§9): about one GO in ten is
   expected with no gap at all and one NO-GO in five with a 5 pp gap and a strong lever.
7. **Team strength cancels to first order only**: one stream of each block is piloted by one side alone, and a
   team's strength may not help both pilots equally.
8. **The deals of a unit seed are not independent draws**; the team-clustered interval covers it, and the `dyadic`
   scheme is the design-faithful one.
9. **Leg ii-b is seen only after `D_fork` passed on `wide72`** (the coordinator's ruling, §15). Its
   wide-minus-nonwide differences are therefore selected upward, by up to about 1.7 pp when the lever does nothing
   (§6, §9); `D_fork` on `nonwide72` is not. And when `D_fork` does not pass, whether the lever helps on non-wide
   unfamiliar ladder teams is simply not measured here.

## 14. FINDINGS of the registration

1. **A panel registered after the pin cannot be played by a data-only commit** (§3): the cell table is in a
   play-path code file. Settled by the worker's ruling for a side pin; the table edit is nine added lines.
2. **The pooled banked prior mixes panels** (§1): within panels the gap is +5.4 and +1.4 pp, not +6.1 and +3.5.
3. **The plan's team-bootstrap intervals are too wide** for a statistic with game-level noise (§9, check 3); the
   registered sandwich is calibrated in simulation.
4. **Leg i meets the brief's power rule at no size**: 0.801 and 0.101 at 1,200 games, the second bar missed by
   0.001; half of `G`'s variance is the teams.
5. **`proc` and `c0` are `final_model.zip` files** at about 300.06M steps, not periodic checkpoints (§2).
6. **`deals.md` says a unit's two halves replay its pairings "with the roles swapped"**; the banked rows show each
   pairing played twice in the SAME team roles (541 of 569 ordered pairs of one Z1 cell hold two games; 70 have
   their reverse). The halves swap who challenges. This page's balance argument (§2) rests on the adjacent seed
   streams, not on a swap inside the unit. The doc is not changed here.
7. **Not installed:** the two team sets are in neither Metamon's cache nor our byte-copy directory; `check-spec`
   and `plan` do not need them. The install waits for the coordinator's word (§12).
8. **UNVERIFIED until the smoke:** that a unit on either cell plays; the per-panel regime ids, the peer code and
   `peer_pack_changed`; the game rate on these teams.
9. **The side pin is local.** Its branch and commit exist only in this box's repository until the coordinator
   pushes the tag (§12 step 1); a clone without it refuses the specs' pin.
10. **Four tests are red at the side pin by design** (§3), and three tests of `src/main/b1/arms_test.py` are red on
    the registering branch for a reason outside this unit (a constant that pins a rebuilt corpus manifest).
11. **`power` reads archived states**, which are not committed; [`power.log`](power.log) carries each state file's
    sha256.
12. **The condition selects what leg ii-b shows** (§6, §9, §13 item 9): a statistical consequence of playing it only
    after a pass, stated so that its difference is not read as "the gain is specific to wide teams" on selection
    alone.
13. **Where the ruling was silent, this page chose:** a VOID leg i does not stop leg ii-b (its condition reads
    `D_fork` alone), and a VOID leg reports no number while the other leg's numbers stand (§10).

## 15. The registration's record, the rulings before landing, and amendments

Registered 2026-12-25 by the reads agent on the Stage A worker's dispatch, before any game of the read and with no
blind experiment's file opened. The GO rule and the design are the worker's, accepted by the coordinator with the
plan. Gates run: listed in the registering commits' bodies.

**Rulings of the coordinator on 2026-12-25, all before this page landed and before any game; each is part of the
registration as it lands, not an amendment.**
1. **Leg ii-b is CONDITIONAL.** Verbatim: "The nonwide lever leg: make it CONDITIONAL before landing: it is played
   only if the lever leg on wide72 passes. Same cells, seeds and wording, so it costs nothing if there is nothing to
   explain." The first draft of this page left the leg to the coordinator to remove before landing; that mechanism
   is gone, and `wide_rule.py` registers all three legs. `read_spec_lever_nonwide.json` is unchanged byte for byte
   (sha256 `2bfba533…cfe950`), and what is reported from it is what §6 lists. The worker fixed what "conditional"
   means: the condition, the two stages and the refusals of §6 and §10.
2. **The Metamon cache install, the smoke and the start of the legs wait for the coordinator's word**, and COOL's
   Kakuna read goes first on the CPU after Sunday 2026-12-27 11:00 PST (§12).
3. **The rowset retirement commit** (the three human rowsets `hr_spec_v1.r1`, `.r2` and `.r3` marked RETIRED on the
   registration of the two panels) **was accepted by the coordinator.**

Amendments: none.
