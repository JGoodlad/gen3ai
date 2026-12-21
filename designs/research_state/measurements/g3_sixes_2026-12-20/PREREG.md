# G3 SIXES — do new sixes of familiar sets lift the swap line on unfamiliar teams, and at what price on home72: PRE-REGISTRATION (2026-12-20)

**Tier: FULL. Status: REGISTERED by this file's landing commit, BLIND: before any training step of a G3 fork and
before any game of either meter.** No G3 fork exists (`models/` holds no `rb_g3_sixes_*` directory), the six files
of the read have never met the seven references on an unfamiliar panel, and neither arm has played Kakuna (§2).
Nothing below changes after the first training step except by a dated amendment written before the step or the
game it governs. A verdict here can open or close a lever family on the strongest line and can name a candidate,
so it is a full registration (`../../README.md` § Registration tiers).

**What licenses it.** The research-programme review of 2026-12-19
([`reviews/next_card_2026-12-19.md`](../../reviews/next_card_2026-12-19.md)) ranks it third (its G3), gated on G1.
G1 REF-CAL read `TRACKS` on 2026-12-20 ([its PREREG](../g1_refcal_2026-12-19/PREREG.md) §7: "G3's gate opens: a
fork lever may be registered with this cross as the gate of its Kakuna read, the gate's own rule fixed by that
registration"; ledger 2026-12-20, VERDICT *G1 REF-CAL ENDS*). G1's step (a) read `TRANSITIVE_IMPROVEMENT`, so the
review's G2 has no case and is not registered. The orchestrator (session gen3ai-42) dispatched this unit to the
leased agent `g3-sixes`.

**Words.**

| code | meaning |
|---|---|
| Kakuna | Metamon's strongest public model; the goal meter is our win rate against it |
| U | the three registered panels of teams we never trained on: `forum72` (F), `heldout72_hpfix` (H), `p72` (P); 72 teams each |
| home72 | 72 of our training teams |
| the swap | the recipe `--ent-coef 0 --magnet-kl-coef 0.05` (the entropy bonus replaced by a pull toward a trailing copy of the policy); its three sibling lineages are the strongest line on the goal meter |
| the nominated finals | X74's three round-4 finals at 460M (`rb_x74_swapdose_s7371` / `s7372` / `s7373`), nominated to the owner and not adopted (`STATUS.md` §6 item 9): the three PARENTS here |
| the sixes corpus | `x62_recomb_v1`: 12,000 teams, each six verbatim sets of the 719-team training pool recombined so that no team shares more than two sets with a pool team (X62's design, `designs/endstate/design_x62_team_recombination.md`) |
| `six` / `ctl` | the two arms: `six` = the three G3 forks (a parent + 20M with the team mix); `ctl` = X76's three round-1 finals (the same parents + 20M with no team mix) |
| the gate cross | G1's fixed-reference cross: a file against seven frozen references (X67's three finals, X70's four), both sides piloting a U panel, 500 mirrored pairs a cell |
| H[f] | a file's in-house score: the mean of its 21 gate cells (7 references × 3 panels), in pp |
| r = 1 | the owner's exchange rate between home72 and unfamiliar teams (`STATUS.md` §6 item 4): a breadth lever is a candidate when Δ_home72 + Δ_U ≥ 0 against Kakuna |
| pp | percentage points of win rate |

---

## 0. One screen

| | |
|---|---|
| question | On the nominated finals, does +20M with half of BOTH sides' teams drawn from the sixes corpus raise play on unfamiliar teams, and what does it cost on home72? |
| the one lever | the team mix: `--team-mix x62_recomb_v1@ALL:0.5 --team-mix-sides both` |
| arm | three forks, one a parent: `rb_g3_sixes_s7381` / `s7382` / `s7383`, 460M → 480,000,170 steps, at the corpus-only side pin `3b5f47b7` |
| control (not trained here) | X76's banked round-1 finals: the same parents, the same seeds, the same target, the swap's pin `9e97cad5`; archive copies, sha256 in §3 |
| meter 1, the GATE | the gate cross on U, six rows × seven references × three panels × 500 pairs = 126,000 games on the card at pin `15136b61`. D = the mean paired lead of `six` over `ctl`, 90 % interval: `AHEAD` / `NOT-SEPARATED` / `BEHIND` (§6) |
| meter 2, only on `AHEAD` | Kakuna on U and on home72: six files × four panels × unit seeds 800–839 = 19,200 games, rule `b1_kakuna`, pin `15136b61` (§8) |
| candidate | iff the gate is `AHEAD`, the Kakuna net Δ_home72 + Δ_U is ≥ 0 (r = 1), and Δ_U is not NEGATIVE (§9) |
| price | ≈ 15.8 GPU-h of training, ≈ 1.7 GPU-h of gate cross; hard stops 19.0 and 4.0 (§10). Kakuna: CPU lanes, about 19 h at three units at once |

**The gate's reach:** a 90 % half-width of 0.79 pp in-house; a true in-house lead of +1.5 pp reads `AHEAD` 87 to 100
times in 100, +1.0 pp 58 to 79 (§6.3). At G1's slope the review's GUESS for this lever (Kakuna +1.0 pp on U) is an
in-house lead of about +1.8 pp. **The Kakuna read's reach:** ±2.2 pp on U and a standard error of about 2.2 pp on
the net (§8.3): it can show a large gain or a large cost, and at a true net of ±1 pp it calls the sign right two
times in three. Both are stated before any game.

---

## 1. Why, and what it can and cannot say

- **The one registered result about WHERE the deficit lives is context.** H-CTX: familiar sets in new sixes play
  like unfamiliar teams (−10.1 pp [−14.2, −6.0] against home72). The sixes corpus is its direct lever, was built on
  2026-10-26 and has never been read alone (X63 used it as two thirds of a union and read NOT PURSUED).
- **Five team levers at the plateau missed on Kakuna alone** (D1 and D3 UNDECIDED, N1-P NULL, X63 NOT PURSUED,
  X60-T NO-TRANSFER). A three-fork Kakuna read resolves about ±2 pp and these levers have read +1 to +2.5 pp, so a
  sixth read on Kakuna alone would be a sixth UNDECIDED. G1's `TRACKS` gives a meter that resolves ±0.8 pp for
  about 1.7 GPU-h.
- **The control is free.** X76's round 1 carried the same three parents +20M at the unchanged recipe, pin, seeds
  and precision. Its finals are banked (§3).

**It cannot say** that the corpus does nothing, on a class other than `AHEAD`: one corpus, one share, one dose,
both sides, three sibling lineages of one ancestor, a proxy calibrated in sample. It supports no goal claim and
adopts nothing: Kakuna decides candidacy, the owner decides a baseline. It is not a dose read (20M only), and it
is not X62 as designed (X62 forked P\* at `f4b25238` against C0; this forks the swap line at 460M).

**It is the first out-of-sample test of G1's proxy, and a one-sided one.** G1's PREREG asks G2 and G3 to register
their two-meter reads as that test. G2 is not run, and under this gate Kakuna plays only when the proxy says
`AHEAD`: a proxy that wrongly reads "not ahead" is never caught here. §9 reports the comparison on `AHEAD`.

---

## 2. What was looked at before this file landed

- **Read, as inputs:** G1's committed record (the 47 files' cells: none is one of the six files here); X76's
  committed Kakuna record (its `hi2` and `lo2` arms, for §8.3's reach); the X74 and X76 archive `finals.json`; the
  corpus manifest and data. No read state was opened.
- **Not played, as far as the records show:** any game of an X76 round-1 final (480M) against a reference of the
  gate cross, on any panel; any Kakuna game of an X76 round-1 final (X76's read played its round-7 and round-8
  finals and X74's round-3 and round-4 finals); X76's own crosses played rounds 2, 4, 6 and 8, not round 1.
  **UNVERIFIED** row by row: the archive ledger was not searched for these sha256.
- **Run for this registration, CPU only, no game:** the pin's own startup team phase on the G3 argv, the
  pack-regime audit, `checkargs`, the launcher's dry run, `check-spec`, the rule's self-check and power (§4, §6, §8).
- **During training** the agent reads launcher status lines, the startup banner, throughput and the guards of
  §5.3. A trainer's own evaluation lines (pool teams, in-house) are not a meter of this registration and are not
  read for a result.

---

## 3. The arm, and the control that is not trained

| lineage | parent (X74 round 4, 460M) | parent sha256 | `six`: the G3 fork | `ctl`: X76's round-1 final (archive copy) | `ctl` step | `ctl` sha256 |
|---|---|---|---|---|---:|---|
| 1 | `rb_x74_swapdose_s7371/final_model.zip` | `86382132…0b77b18` | `rb_g3_sixes_s7381` | `x76_swap_dose/finals/r1/rb_x76_swapdose_s7381/final_model.zip` | 480,052,004 | `57373ac7f74553e7eba15bf43a2ba64c2eeb28fab14f29e2b0b7fde3ecd05fca` |
| 2 | `rb_x74_swapdose_s7372/final_model.zip` | `f9ca2dd0…742a9c` | `rb_g3_sixes_s7382` | `…/rb_x76_swapdose_s7382/final_model.zip` | 480,025,390 | `121acf2b4d041768468ab95e77eb6e2f793528d3c136681488b16bba079fd098` |
| 3 | `rb_x74_swapdose_s7373/final_model.zip` | `e1f7ba5c…e77735c` | `rb_g3_sixes_s7383` | `…/rb_x76_swapdose_s7383/final_model.zip` | 480,026,231 | `b8c2e696af86bc404eefbc3f365c466e08b5a275ce8249931447156fc2571a74` |

- **The control exists and verifies (executed 2026-12-20).** Each archive copy under
  `/home/goodlad/gen3ai_archive/x76_swap_dose/finals/r1/` hashes to the sha256 its own `finals.json` records (the
  table's). [`files.json`](files.json) (written by [`make_files.py`](make_files.py) `register`; `check` re-hashes)
  pins them and G1's seven references. **They are never thinned, moved or modified by this unit.** The X76 run dirs
  themselves now hold the 620M finals; only the archive copies are the control.
- **The parents verify.** Each run dir's `final_model.zip` hashes to the full digest X74's Amendment 2 and X76's
  PREREG §2 record, and to its archive copy under `x74_swap_dose/finals/r4/` (executed 2026-12-20).
- **Pairing.** A pair is one parent: the `six` fork and the `ctl` file start from the same bytes, with the same
  typed seed (7381 / 7382 / 7383, X76's round-1 seeds; D3's, N1-P's and X60-T's arms shared C0's seeds the same
  way) and the same target step. A fork re-seeds the opponent pool in both arms.
- **The lever, in full:** `--team-mix x62_recomb_v1@ALL:0.5 --team-mix-sides both`. On each side every fresh team
  draw comes from the corpus with probability 0.5, else from that side's own draw (the trainee: the pool with a
  10 % bias toward the sample teams; the opponent: the pool). Evaluation inside training stays on the pool.
- **Everything else is the parent's record:** `--ent-coef 0`, `--magnet-kl-coef 0.05`, 10 epochs, the fp32 trunk
  (typed, as X76 typed it), K9(b) `warn`, the 1M checkpoint cadence (§4.2).
- **What the arms do not share, stated as limits.** The pins differ by one commit that changes no executed line
  for the control's argv (§4.1). The control trained on 2026-12-13, the forks train a week later on the same box
  and interpreter (the launcher checks the recorded torch). The corpus adds about 18 s to a start.

---

## 4. The side pin, and the proof that the team mix is the only difference

### 4.1 The pin

**`3b5f47b7976f497ecd55688acf415cae66570c78`** (tag `g3-sixes-pin-3b5f47b7`, off main) = the swap lineages' pin
`9e97cad5709da21a1f9d4d8846096c87eb17b1d0` (tag `ce3d-pin-9e97cad5`) + ONE commit confined to
`src/utils/team_corpora/`: the corpus's two committed files (`x62_recomb_v1/manifest.json`, sha256
`42044186…2f6b6c`; `x62_recomb_v1/teams.jsonl.gz`, sha256 `60a4d2e0…fc5ea6`; tier `ALL` `f2032638…74d69`), byte
for byte main's (equal git blobs), and the one `CORPORA` line. This is D3's, N1-P's and X63-U's pattern on
`f4b25238`, carried to the swap's pin. `9e97cad5` knows only the forum corpus, so the lever cannot be typed there.
Executed ([`pin_checks/soak_carryover.log`](pin_checks/soak_carryover.log)): `git diff --stat 9e97cad5 3b5f47b7`
lists exactly those three paths; the `__init__.py` diff is the one line.

### 4.2 What was executed, on CPU, no game, nothing created under `models/`

- **`python -m main.checkargs --argv "<argv>" --pin 3b5f47b7…`: exit 0, all three**
  ([`checkargs_g3_s7381.txt`](checkargs_g3_s7381.txt) and siblings; the argvs are
  [`argv_g3_s7381.txt`](argv_g3_s7381.txt) and siblings): 10 flags, 8 accepted by the pinned parser, 2
  launcher-owned, 0 unrecognized.
- **`python -m main.launcher --dry-run …`: exit 3, all three** ([`dryrun_g3_s7381.txt`](dryrun_g3_s7381.txt) and
  siblings), stopping at exactly the registering shell's own two refusals (the hidden card; nice 19), as X76's
  registration did.
- **Against X76's round-1 launch** ([`dryrun_diff_vs_x76_r1.txt`](dryrun_diff_vs_x76_r1.txt): the banked X76
  outputs diffed line by line with G3's, per lineage): the dry runs differ only in the run dir, the pin and its
  parser, the checkout they ran from, and the disk guard's figures of the day; `checkargs` only in the flag
  counts and the pin. Role, parent, steps (`→ +19,911,548` for lineage 1), seed, every restored recipe knob and
  every recipe-surface line are identical.
- **The resolved config, key by key** ([`config_diff.py`](config_diff.py) `argv`,
  [`config_diff_argv.log`](config_diff_argv.log)): both argvs through the G3 pin's own trainer parser, 190 keys
  compared a lineage. **The only differences are `run_name`, `team_mix` (None → `x62_recomb_v1@ALL:0.5`) and
  `team_mix_sides` (None → `both`).** The dry run does not print the team mix, which is why this check exists.
- **The pinned trainer's startup team phase on the G3 argv**
  ([`pin_checks/startup_team_phase_mix.txt`](pin_checks/startup_team_phase_mix.txt), X63's harness): `[TEAM-MIX]
  x62_recomb_v1@ALL (12000 teams, tier sha f20326386208) share 0.50 on both sides; eval stays on the pool`; `held-out
  panels: 0 hits over 5 panel(s); 0 corpus team(s) pack identically to a pool team`; 20.4 s against 2.3 s without
  the mix. The matchup record gains a `mix` block on each side and nothing else (the harness's bare argv shows
  `mix: bots`; a real launch restores `self_play` from the parent's record, as the dry run shows).
- **After each fork's first save** the same script's `metadata` mode compares the run's recorded `cli_args` with the
  control's archived round-1 record: a difference outside `run_name`, `run_dir`, `team_mix`, `team_mix_sides` (and
  the lever's two names in the typed-flag set) is a VOID (§5.3).

### 4.3 The pack oracle: the corpus's share of Frustration sets is 0.125 %

The pin family predates `d8d674b99` and launches without the pack oracle, so a Frustration set plays at base
power 1 (`STATUS.md` §7 risk 4: above 2 % of a new corpus's teams, the arm needs a packer-backport pin and its
own control). Measured by the X35 pack audit's method on this corpus alone, packed under the G3 pin's own `src`
([`pin_checks/x62_pack_regime_audit.py`](pin_checks/x62_pack_regime_audit.py),
[`pin_checks/x62_pack_regime_3b5f47b7.log`](pin_checks/x62_pack_regime_3b5f47b7.log)): **15 of 12,000 teams
(0.125 %) are MATERIAL, every one a Frustration at base power 1**; 48 more differ only in an inert happiness
field; 0 fail Showdown's validator; 0 raise in the pin's packer. The pool's own share is the same 0.125 %. Under
the 2 % rule: no backport, and the free control stands. Per side about 0.5 × 0.125 % of draws.

### 4.4 The label path

`x62_recomb_v1` has no soak record of its own. All 12,000 of its teams are rows of `x63_union_v1` (0 missing,
executed), which passed the label-path soak on main (178,760 battles, 0 core errors) and the crash soak at X63-U's
pin on `f4b25238` (17,876 battles, 0 core errors); the env core, the packer, the observation and `data/` are
byte-identical between `f4b25238` and `9e97cad5`, and between X63-U's pin and this one
([`pin_checks/soak_carryover.log`](pin_checks/soak_carryover.log)). X63-U trained 100M steps on those teams.
**UNVERIFIED by execution at this pin:** a soak with this pin's own env core (it is the same code; not rebuilt).

---

## 5. The launches

### 5.1 The commands

```bash
# lineage N (1..3), one at a time in lineage order, from main, nice 0, the trainer cores, the GPU lease held
python -m main.launcher --restart-interval-hours 24 --pin-commit 3b5f47b7976f497ecd55688acf415cae66570c78 \
  --model /home/goodlad/dev/gen3ai/models/rb_x74_swapdose_s737N/final_model.zip \
  --steps 480000170 --device cuda --trunk-precision fp32 --seed 738N --run-name rb_g3_sixes_s738N \
  --team-mix x62_recomb_v1@ALL:0.5 --team-mix-sides both
```

X76's round-1 command with two flags added and the pin and run name changed. [`launch_driver.sh`](launch_driver.sh)
runs them: for each fork the launcher's dry run must exit 0 with the card visible and print the role, the pin,
`ent_coef 0.0`, `magnet_kl_coef 0.05` and `trunk_precision 'fp32' (TYPED)`; the launch runs detached, never under
a timeout; a launch that does not end with exit 0 and a final at the target is a HOLD and nothing further starts.
No interval restart falls inside a launch (24 h against about 5 h). The X74 and X76 run dirs are never written.

### 5.2 GO conditions

| | condition |
|---|---|
| G1 | this file is on `main`; the agent `g3-sixes` holds the GPU lease; the card is empty |
| G2 | the three parents and the three control files hash to §3 (re-checked by `make_files.py check` and the dry run's role line) |
| G3 | the pin tag `g3-sixes-pin-3b5f47b7` resolves to §4.1's commit; the dry run of the next launch exits 0 from a nice-0 shell |
| G4 | free disk ≥ the dry run's REQUIRED figure before every launch (the launcher's own guard). Short ⇒ HOLD; the agent may delete only its own G3 forks' `compile_cache/` directories (a cache), nothing else |

### 5.3 What every start must show, VOID, HOLD

**The banner** (checked by the agent within 60 minutes of every start of a training process, crash restarts
included): the magnet line "beside the entropy bonus (ent_coef 0; …" in the launcher log (X76 §4.3's `expect`), the
line `[TEAM-MIX] x62_recomb_v1@ALL (12000 teams, tier sha f20326386208) share 0.50 on both sides`, and none of
X76's void strings (`ent_coef   | 0.05 `, `ent_coef   | 0.1 `, `ent_coef   | 0.0125 `, `[ModelVersion] FATAL`). A
start without either line, or with a void string, is stopped by its launcher's process group and is VOID.

**VOID** (any one voids that fork): not finished (launcher exit 0, a `final_model.zip` at or past 480,000,170, the
newest checkpoint within 98,304 steps of it); a recorded pin other than `3b5f47b7`; the wrong parent (the dry
run's role line; `metadata.json`'s lineage); §4.2's `metadata` config diff not OK; the team mix missing from the
record (`metadata.json`'s `cli_args` and its newest `matchup_history` entry: a `mix` block naming the corpus, tier
`ALL`, share 0.5, n 12,000 and §4.1's three sha256 on BOTH sides); either half of the swap missing (`ent_coef`
0.0, `magnet_kl_coef` 0.05, `final_model.magnet.pt` beside the final); a recorded trunk precision other than
fp32; K9(b) not PASS over the fork's own rows at X76's ceilings (the lineages run `--behaviour-check warn`, so
violation files alone are not a VOID).

**A VOID or a failed launch is a HOLD.** The gate's statistic needs three pairs. A relaunch of a fork from its
parent or from its newest checkpoint, or a read on two pairs, is a dated amendment written before any gate game,
and the orchestrator's ruling. The launcher's own crash restarts (at most 3, from the run's newest checkpoint,
the team mix inherited from the run's record) are valid and are disclosed with the steps trained twice; each
owes the banner. A startup numerics FATAL (the fp32 canary or sentinel) holds that fork; the driver starts
nothing further and the orchestrator rules.

**A PAGE that keeps training:** throughput below 1,000 steps/s in a launch's first hour (X74's fp32 launches read
1,094 to 1,128).

### 5.4 After the last fork: Amendment 1, planned

Before any game of either meter, a dated amendment records what training produced and fixes the files:

1. `make_files.py archive`: each fork's `final_model.zip`, `final_model.magnet.pt`, `model_config.json` and
   `metadata.json` copied to `/home/goodlad/gen3ai_archive/g3_sixes/finals/rb_g3_sixes_s738N/` with a
   `finals.json` (X72's schema), hashed before and after;
2. `make_files.py arm`: the three `six` rows added to [`files.json`](files.json) (until then the cross tool refuses
   the manifest: three rows, six registered), and `make_files.py slots`: the Kakuna read's three slots filled from
   the archive and verified against the manifest, the marker line written;
3. §5.3's guards per fork, the GPU-hours, and every restart, HOLD or disclosure.

The amendment may not change a rule, a bar, a seed, a panel or a pair count.

---

## 6. Meter 1: the gate cross

### 6.1 What is played

G1's step-(b) cross, unchanged but for the rows (`python -m main.refcal.cross --registration g3_sixes`,
`designs/tools/refcal_tools.md`): six rows (`ctl_s7381`–`ctl_s7383`, `six_s7381`–`six_s7383`) against G1's seven
references (the same files at the same sha256, copied from G1's manifest), 42 cells a leg, 500 mirrored pairs a
cell. X70's protocol at the play pin `15136b61634b667bb9da5ccc6647ff9265238829` from the clean checkout
`/home/goodlad/dev/gen3ai-reads/x72_kakuna_15136b61`: `main.h2h play-many`, both sides greedy, batches of 500
pairs, schedule seed 0, `--oracle-reveal-mode off`, purpose `ab`, label `g3_sixes`, family `g3sixes_<leg>_h2h`,
request `g3sixes_<leg>`. Three deciding legs, `forum72`, `heldout72_hpfix`, `p72` (both sides draw from the panel),
126,000 games, on the card, into their own ledger root `/home/goodlad/gen3ai_archive/g3_sixes/_ledger`. **One look
a leg**: a work dir with a `read.json` is finished; no top-up, no replay. A `pool` leg (the players' evaluation
team builder) is REPORTED, played after the gate's file is written; the orchestrator may drop it.

The control files are played fresh beside the forks, in the same legs, engine and venue: no banked cell is reused
(G1's rows hold neither arm).

### 6.2 The statistic and the classes ([`g3_rule.py`](g3_rule.py) `gate`; self-check [`selfcheck.log`](selfcheck.log))

    d_N = H[six_s738N] − H[ctl_s738N]   (N = 1, 2, 3: a pair shares its parent and its seed)
    D   = (d_1 + d_2 + d_3) / 3
    V   = max(s² / 3, V_FLOOR),  s² the sample variance of the d_N (2 df)
    V_FLOOR = 2 × 0.5² / 3 + V_GAME,  V_GAME = the six files' own game-noise variance of H (from each cell's
              five-way pair counts), summed / 9
    interval = D ∓ 1.645 × √V   (90 %)

| class | when | next |
|---|---|---|
| **`AHEAD`** | the lower end is above 0 | the Kakuna read is played (§8) |
| `NOT-SEPARATED` | the interval holds 0 | no Kakuna game |
| `BEHIND` | the upper end is below 0 | no Kakuna game |
| `INCONCLUSIVE` | a leg missing, not read, or not the registered leg, rows, references or pin; two legs under one regime; two venues. A leg is not read when a cell lacks exactly 500 completed pairs or its rows carry a voided pair or an aborted game (the tool's conservative reading: such a row is never read on its completed pairs; this section names no such row) | nothing; the leg's look is spent, and a re-play needs a dated amendment naming the cause |

An end within 0.005 pp of 0 is AT-BOUNDARY and yields `NOT-SEPARATED` (root rule 8). The label `SAMPLE-WIDER`
(s² / 3 above the floor) says which variance ran; it never changes the class.

**Why this interval** (X73's, on this cross). The claim is about the lever across lineages, so the three pairs
are a sample; but a Student-t interval on 2 df cannot resolve 1 pp. The floor is a fact-derived planning figure:
0.5 pp of luck a fork, on each side of a pair, plus the game noise the read itself measures.
[`noise.log`](noise.log) (`g3_rule.py noise`, on G1's banked U cross): a file's game-noise SD of H is 0.311 to
0.321 pp; C0's eight forks of one parent spread by an SD of 0.16 pp, below game noise (no spread seen); the swap's
three LINEAGES at one dose spread beyond game noise by an SD of 0 to 0.50 pp, and a lineage's own level cancels
in a pair. 0.5 pp a fork is at or above every banked figure. **G1's measured half-width:** game noise alone gives
D ±0.42 pp; with the floor ±0.79 pp.

**REPORTED, never deciding:** the Student-t interval on 2 df; the pair-redraw bootstrap (files fixed, 10,000
draws, seed 20261220); D on each panel; each d_N and each H; the pool leg's D (the in-house price on familiar
teams); and D × G1's slope `b_S` = +0.545 [+0.293, +0.724] Kakuna pp per in-house pp, a description of what the
gate predicts for Kakuna.

### 6.3 Power ([`power.log`](power.log): `g3_rule.py power`, 50,000 reps a row, seed 20261220)

Model: d_N = effect + τ_N + e_N − f_N + game noise; σ_τ the lever-by-parent SD, σ_F a fork's luck SD on each side.

| σ_τ / σ_F (pp) | median half-width | false `AHEAD` at 0 | coverage at 0 | P(`AHEAD`) at +0.5 | +1.0 | +1.5 | +2.0 | +3.0 |
|---|---:|---:|---:|---:|---:|---:|---:|---:|
| 0 / 0 (C0's banked spread) | 0.79 | 0.001 | 1.00 | 0.13 | 0.79 | 1.00 | 1.00 | 1.00 |
| 0 / 0.3 | 0.79 | 0.012 | 0.98 | 0.19 | 0.69 | 0.97 | 1.00 | 1.00 |
| 0 / 0.5 (the floor) | 0.79 | 0.039 | 0.92 | 0.22 | 0.58 | 0.87 | 0.98 | 1.00 |
| 0 / 0.7 | 0.86 | 0.066 | 0.87 | 0.22 | 0.49 | 0.74 | 0.90 | 0.99 |
| 0 / 1.0 | 1.17 | 0.092 | 0.82 | 0.21 | 0.38 | 0.58 | 0.75 | 0.94 |
| 0.5 / 0.3 | 0.79 | 0.032 | 0.93 | 0.22 | 0.60 | 0.89 | 0.98 | 1.00 |
| 0.5 / 0.5 | 0.79 | 0.055 | 0.89 | 0.22 | 0.53 | 0.80 | 0.94 | 1.00 |
| 1.0 / 0.5 | 1.03 | 0.084 | 0.83 | 0.22 | 0.43 | 0.65 | 0.82 | 0.97 |

**Read plainly.** While forks spread no more than the floor, a false `AHEAD` stays under 4 % (5.5 % if the lift
also varies by parent at SD 0.5 pp) and an in-house lead of +1.5 pp is seen 87 to 100 times in 100. In Kakuna pp
at G1's slope, +1.0 / +1.5 / +2.0 pp in-house are about +0.55 / +0.82 / +1.09 pp; the review's GUESS (Kakuna +1.0
pp on U) is an in-house lead of about +1.8 pp [+1.4, +3.4], which the gate sees at least 9 times in 10 in the
floor's regime. A lever worth less than about +0.5 pp against Kakuna mostly reads `NOT-SEPARATED`: that is the
futility the gate is for, and it is why `NOT-SEPARATED` never means "no effect". **Limits:** the scenarios are
mine; the slope is an in-sample fit on dose contrasts of this family, and whether it converts a TEAM lever's
in-house lead is exactly what §9's out-of-sample line tests.

---

## 7. The order of reads, and blinding

1. No read game of this registration is played while a G3 fork trains (X14's condition, ruled to cover every
   read game). Z reads already playing on the CPU lanes are another agent's and stay.
2. After the last fork: Amendment 1 (§5.4), landed. Then, under the GPU lease: `make_files.py check`,
   `g3_rule.py selfcheck`, `main.refcal.cross load-check`, the three U legs in the order `forum72`,
   `heldout72_hpfix`, `p72`. A CPU rehearsal of the tool path is allowed and not required; if run, it plays the
   control row `ctl_s7381` only, into its own scratch ledger root, and is never a look (G1's Amendment 1).
3. `g3_rule.py gate` ONCE on the three reports → `gate.json`: the registered class. Then the pool leg and a second
   `gate --pool` that must print the same class. Then the lease is released.
4. **Only on `AHEAD`:** the Kakuna read (§8) on the CPU lanes. On any other class no Kakuna game is played under
   this registration.
5. **Blind until each meter's last unit.** Before the third U leg is read, no cell, row mean or grand mean of any
   leg is read (the driver prints a grand mean at the end of a leg: its output is read only through
   `grep -v 'grand mean'` until then). Before every planned Kakuna unit is counted, only `python -m main.reads
   status`, slot status and supervisor event lines are read, a lane's log only through `grep -v -i won`; then
   `python -m main.reads record` ONCE, then `g3_rule.py verdict`.

---

## 8. Meter 2: Kakuna, on U and on home72 (only on `AHEAD`)

### 8.1 What is played ([`read_spec_kakuna.json`](read_spec_kakuna.json), sha256 `d08ad938dc8073c9fe28942b5e2ecc299276f00472903c1fcf09a7ed6e800a7f`, written by [`make_spec.py`](make_spec.py))

- **Six files:** `ctl_s7381`–`ctl_s7383`, pinned at §3's sha256; `six_s7381`–`six_s7383`, `final` refs on three
  read slots under `/home/goodlad/gen3ai_archive/g3_sixes/kakuna_slots/` that stay empty until Amendment 1 fills
  and verifies them (X76's mechanism).
- **Panels:** `forum72`, `heldout72_hpfix`, `p72` and `home72`. **Opponent:** `metamon:Kakuna`, greedy against
  greedy. **Unit seeds 800–839**: 40 units of 20 games a file a panel, 800 games a file a panel, 960 units,
  **19,200 games**, one state, one look, rule `b1_kakuna`.
- **The seeds are fresh** ([`unit_seeds_check.log`](unit_seeds_check.log), Z1 / Z2's script): no committed read
  spec names a unit seed from 800 to 899 (Z1 / Z2 hold 400–459, Z3 460–579, X65 600–674, X66 700–784), and no cell
  directory under the archive carries one.
- **Pin `15136b61`**, the read pin of X72, X74, X75, X76 and Z1 / Z2, from the same clean checkout as the gate
  cross. `python -m main.reads check-spec` from that checkout: exit 0, `play_path_differs_at_head: 0`
  ([`check_spec_at_pin.txt`](check_spec_at_pin.txt)).
- **Why 800 games a file a panel, not 1,200.** The lanes are shared with Z3's 36,000 games and the CPU is the
  programme's binding limit; thinning X76's record to 800 games widens the U half-width from 1.93 to 2.18 pp
  (§8.3), and 9,600 games buy that back. The team term binds, not the game count.

### 8.2 The statistics (the rule's own; nothing is recomputed)

| name | what it is | class |
|---|---|---|
| `six_U` | `six` minus `ctl` on the three U panels at equal weight, the same deals | POSITIVE / SPANS-ZERO / NEGATIVE on the rule's two-way (seeds × teams) 90 % interval, the wider of its two team schemes |
| `six_home` | the same on home72 | the same |
| `six_net` | `six_home` + `six_U`: the owner's r = 1 | the rule's net sign: `>= 0` iff the sum is above 0.005 pp, else `< 0` |
| `six_F`, `six_H`, `six_P` | `six_U` on each panel | REPORTED |

### 8.3 Reach ([`kakuna_power.log`](kakuna_power.log): `g3_rule.py kakuna-power`)

Measured before any game on X76's committed record (three files against three on the same deals, this pin),
thinned to 800 games a file a panel (40 thinnings), through the rule's own `contrast`:

| statistic | SE | 90 % half-width | P(POSITIVE) at +2 / +3 / +4 pp |
|---|---:|---:|---|
| `six_U` | 1.02 pp | 2.18 pp | 0.43 / 0.79 / 0.96 |
| `six_home`, by PROXY (one U panel standing in for home72) | 1.74–1.90 pp | 3.70–4.04 pp | 0.14–0.16 / 0.29–0.34 / 0.49–0.57 |
| `six_net`, by PROXY | 2.15–2.25 pp | 4.57–4.79 pp | P(sign `>= 0`) at a true net of −2 / −1 / 0 / +1 / +2 pp: 0.18 / 0.32 / 0.50 / 0.68 / 0.82 |

**Read plainly: the Kakuna read is WEAK by registration.** It resolves a gain on U of 3 pp or more, and its
candidate call is a sign call on a quantity whose standard error is about 2.2 pp. At the review's GUESS (U +1.0,
home72 −1.5: a net of −0.5) it would call `>= 0` about four times in ten. That is the price of r = 1 as the
owner set it and of three forks; the intervals are reported with the label so that no reader takes a sign for a
resolved effect. home72 has no banked cell of these files at this pin; its reach is a proxy.

### 8.4 Validity, VOID, one look

`main.reads`' guards run unchanged (bytes re-hashed before every unit, the pin and clean-tree guard, one regime
per group and panel, one engine, the re-derived forced-end and peer-fault guards in `count` mode, the rule's own
refusals and INCONCLUSIVE conditions: a file-panel under 95 % of 800 games or over a quarter of its games at our
turn cap). home72 units write no capture at this pin (Z1 / Z2's finding), so the re-derived forced-end check reads
`unavailable` there. **VOID** (`g3_rule.py verdict` exits 3): a record of another rule, read or spec, not
COMPLETE, with `cells_inconclusive`, with the rule's decision not CLASSIFIED, or with other bytes than
`files.json`'s six. A VOID is reported with its reasons; no re-deal on other seeds without a dated amendment.
There is no interim look and no stopping rule; `--hours` bounds a supervisor's life and is not a registered stop.

---

## 9. The verdict, and what each outcome licenses ([`g3_rule.py`](g3_rule.py) `verdict`)

| gate | Kakuna | label | what it licenses |
|---|---|---|---|
| `NOT-SEPARATED` or `BEHIND` | not played | **`NOT-AHEAD`** | Team breadth in fork form closes on the swap line as it did on P\* (the review's sentence): no further +20M team-mix fork is registered on these lineages, and the from-scratch form (the review's G4) is the only team-breadth item left. With the interval, never "the corpus does nothing". `BEHIND` adds that the mix COST in-house play on unfamiliar teams at this share. |
| `AHEAD` | net `>= 0`, `six_U` POSITIVE | **`CANDIDATE (U POSITIVE)`** | The first team lever with a resolved Kakuna gain on this line. The three forks are a candidate at r = 1; the orchestrator may register a longer continuation or a stack, and may bring it to the owner beside item 9. Nothing is adopted and `baselines.json` does not move. |
| `AHEAD` | net `>= 0`, `six_U` SPANS-ZERO | **`CANDIDATE (U NOT RESOLVED)`** | The first team lever with a case on this line: ahead on the proxy and not negative at r = 1. It licenses registering a larger read or a longer run of the lever; it is not a Kakuna gain and is never quoted as one. |
| `AHEAD` | net `< 0` | **`PRICE-TOO-HIGH`** | The lever lifts the proxy and fails the owner's exchange rate on Kakuna. Not a candidate. A lower share or the opponent side alone would be a new registration. |
| `AHEAD` | `six_U` NEGATIVE | **`NOT-A-CANDIDATE (U NEGATIVE)`** | Not a candidate whatever the net: the lever's purpose is U. It is also a contradiction of the proxy (below). |
| `INCONCLUSIVE` / VOID | | `GATE-INCONCLUSIVE` / `VOID` | Nothing. |

**The proxy's out-of-sample line (REPORTED on `AHEAD`).** The gate predicts `six_U` inside
[lo(b_S) × lo(D), hi(b_S) × hi(D)]. `PROXY-NOT-CONTRADICTED` when the rule's 90 % interval of `six_U` overlaps
that range, else `PROXY-CONTRADICTED`. One-sided by construction (§1), and weak: the Kakuna interval is ±2.2 pp
wide. A `PROXY-CONTRADICTED` is a finding for the next card's meter; it does not change this registration's
label.

**Never licensed, whatever the label:** adoption or a baseline move; "the recipe with the team mix beats the
swap at matched dose" as a recipe claim (three lineages of one ancestor); a claim about another corpus, share,
side or dose; a ranking of the three forks; anything from the trainer's own evaluation lines.

**Who decides.** The class and the label are this file's. What is registered next is the orchestrator's; a
baseline is the owner's.

---

## 10. Cost, hard stops, disk

| part | games / steps | GPU-h | hard stop |
|---|---:|---:|---|
| three forks, +19.9M steps each | ≈ 59.8M steps | ≈ 15.8 (X76's fp32 launches took 296 to 299 minutes each; the first may pay a cold compile cache, about 15 minutes) | 19.0 GPU-h of launcher wall in all: past it the driver starts no fork (HOLD). A single launch past 7.0 h is stopped by its process group and is VOID |
| the gate cross, three U legs | 126,000 | ≈ 1.2 (67 games/s on one architecture, a cold engine 11–16 min a leg) | 1.0 GPU-h a leg: a leg past it is ended and resumed by re-running `drive` (recorded batches are skipped), never read short |
| the pool leg | 42,000 | ≈ 0.4 | the same |
| Kakuna, only on `AHEAD` | 19,200 | 0 | none in wall time: about 19 h at three units at once (X76: about 1,012 games an hour), longer beside Z3 |

**A timeout is never an outcome:** a cell without exactly 500 completed pairs is `INCONCLUSIVE` by the tool; a
Kakuna unit is counted whole or not at all.

**Disk (a hazard).** 38.6 GiB free at the registration. A fork writes about 5.7 GiB (20 checkpoints, 20 pool
snapshots, traces, its own compile cache) and the launcher's guard asked 24.77 GiB before the first (it counts
the shared compile cache's room to its 20 GiB cap). The third launch may meet the guard: G4 says what the agent
may delete. The Kakuna state needs about 6.5 GiB beside Z1 / Z2's and Z3's. Nothing of another experiment is
deleted by this unit.

---

## 11. Tool paths: what exists, what is not built

| piece | state |
|---|---|
| the side pin | BUILT, tag `g3-sixes-pin-3b5f47b7`; §4's checks executed |
| the launch driver | BUILT ([`launch_driver.sh`](launch_driver.sh)); its dry-run patterns were tested on the banked dry run; **its launch path runs for the first time at the launch** |
| the gate cross driver for six rows | BUILT with this registration: `main.refcal.cross --registration g3_sixes` (G1's driver, parameterised; G1's behaviour pinned unchanged by its tests). Unit-tested on stand-in manifests and ledgers; **it has not played a leg**. G1's four legs ran the same code path on the card |
| the manifest, the archive step, the slots step | BUILT ([`make_files.py`](make_files.py)); `register` and `check` executed; `archive`, `arm` and `slots` run for the first time under Amendment 1 |
| the gate rule and the verdict | BUILT ([`g3_rule.py`](g3_rule.py)), self-checked on hand-built cases; `verdict`'s reading of a real record's fields was checked against X76's committed record's shape, not run on one |
| the Kakuna spec | BUILT, `check-spec` exit 0 at the pin |
| a window chain | NOT BUILT: the agent runs §7 in order and stops at the first non-zero exit |

---

## 12. UNVERIFIED, and hazards

1. That a +20M fork at share 0.5 keeps the swap's numerics gates quiet (the fp32 canary passed twenty launches on
   this lineage; none trained on corpus teams). Each start's own gate is the check; a FATAL is §5.3's HOLD.
2. That fork luck on this cross is at or under 0.5 pp a fork for forks that DIFFER in their team distribution
   (the banked figures are forks of one recipe). `SAMPLE-WIDER` and the Student-t interval tell the reader.
3. That G1's slope, fitted on dose and recipe contrasts, converts a team lever's lead (§6.3, §9).
4. The six files were trained under an fp32 trunk; the references and G1's calibration files mostly under bf16.
   The play tool serves all of them one way, as G1's legs and X76's read did.
5. X70's four references are `LR-MOVED` in their own registration: a property of the columns, the same for both arms.
6. The venue's effect on a cell (the card against the CPU) is `STATUS.md`'s open item; every gate leg is on the card.
7. The corpus's 15 Frustration teams play at base power 1 in training (§4.3), as the pool's own do in both arms.
8. `files.json` and the spec hold absolute paths on this box; a moved file refuses the plan, nothing is substituted.
9. Disk (§10).
10. The first launch of the driver, and the cross driver's first leg under this registration (§11).

---

## 13. What this file does not do

It adopts nothing, moves no baseline and no recipe, and re-reads no banked read. It registers no second round,
no other share, side or corpus, and no G2. It does not change G1's rule, files or record. It plays no Kakuna
game unless the gate reads `AHEAD`.

## 14. The registration's record, and amendments

Registered 2026-12-20 by agent `g3-sixes` on the orchestrator's dispatch, before any training step. Beside this
file: the three argv, `checkargs` and dry-run files, `dryrun_diff_vs_x76_r1.txt`, `config_diff.py` and its log,
`pin_checks/`, `files.json`, `make_files.py`, `g3_rule.py`, `selfcheck.log`, `noise.log`, `power.log`,
`kakuna_power.log`, `read_spec_kakuna.json`, `make_spec.py`, `check_spec_at_pin.txt`, `unit_seeds_check.py` and
its log, `launch_driver.sh`. Gate: the routine gate (the cross driver changed under `src/`). Amendments: none yet;
Amendment 1 is planned (§5.4).

### Amendment T1 (2026-12-20): each fork is thinned once it has ended and before the next one launches; the launch driver v2

Written on the orchestrator's ruling of 2026-12-20 (session gen3ai-42, on this file's disk hazard, §10 and §12
item 9; the owner's cleanup grant of 2026-12-07 and its 10M-bucket rule), **while fork 1 trains, before any fork
has ended and before any game**. "Amendments: none yet" above was true at registration; the planned amendment of
§5.4 keeps its name, Amendment 1. **This amendment moves no lever, argv, pin, seed, target, file of either meter,
statistic, bar or class.** §5.2's G4 is superseded where item 1 says so; nothing else in §0 to §13 changes.

1. **The ruling.** Free disk would likely fall under the launcher's guard before fork 3. The agent may thin each
   of ITS OWN forks once that fork has ended and before the next one launches, with the grooming tool
   (`python -m main.ops.archive_grooming.dryrun --thin-run <run> --apply`): the final and the 10M nodes are kept,
   a thinned checkpoint's magnet sidecar goes with it. Each fork's final sha256 is recorded BEFORE the thin and
   re-checked after. Also allowed, as registered: the fork's own `compile_cache/` directory. **Nothing else on
   disk:** not X76's round-1 control files, not any other run, not a Kakuna state, not a fork's snapshots or
   traces (no `--drop-snapshots`). If the launcher's disk guard still refuses a launch after that, the driver
   HOLDs and the orchestrator is told; nothing further is deleted.
2. **The boundary step** ([`launch_driver_v2.sh`](launch_driver_v2.sh) `boundary N`, run by the driver after
   forks 1 and 2): (i) §5.3's one guard that reads files a thin removes is evaluated first, the newest checkpoint
   within 98,304 steps of the final, and a failure is a HOLD with nothing thinned; (ii) the sha256 of
   `final_model.zip`, `final_model.magnet.pt`, `model_config.json` and `metadata.json` are written to
   `/home/goodlad/gen3ai_archive/g3_sixes/boundary_s738N.sha_before.txt`; (iii) the tool's own plan without
   `--apply`: a refusal by the tool (it refuses a live run, a run another process holds open, a named
   checkpoint) thins nothing and is not a HOLD; (iv) `--apply`; (v) the four files are hashed again and ANY
   difference is a HOLD; (vi) the fork's `compile_cache/` is removed. The tool itself sha-checks every file it
   keeps before and after, and writes its own log under `~/gen3ai_archive/retention_thin/`.
3. **What a thin cannot touch that a meter reads.** Both meters read the forks' finals only, from the archive
   copies Amendment 1 makes (`make_files.py archive` hashes the run dir's four files again, and Amendment 1
   compares them with the boundary step's record). No registered read names a periodic checkpoint of a G3 fork.
   The checkpoints' `.json` sidecars, `tb/`, the logs and the K9(b) evidence are not candidates of the tool.
   **What is given up:** a thinned fork can no longer be crash-resumed from, or read at, a 1M step between its
   10M nodes; no part of this registration does either.
4. **Fork 3** is followed by no launch, so the driver does not thin it. The agent may run `boundary 3` by hand
   after `make_files.py archive` has copied and hashed its finals, if the Kakuna state needs the room.
5. **The hand-over from the running driver, without a signal.** The v1 driver (`launch_driver.sh`, armed 05:56
   PST) is waiting on fork 1's launcher and would launch fork 2 by itself. It is not edited and not signalled.
   An EMPTY directory `models/rb_g3_sixes_s7382` (the agent's own run dir name) is created before fork 1 ends:
   v1's own registered rule ("the run dir exists without a final at the target") then makes it HOLD at the
   boundary and exit, launching nothing. v2 (`run <token file> <v1's pid>`) waits for v1's exit, requires v1's
   END line of fork 1 at launcher exit 0 and a final at the target, removes the marker with `rmdir` (which
   refuses a non-empty directory), runs fork 1's boundary step, and then launches forks 2 and 3 with v1's launch
   code unchanged (the same dry-run conditions, the same HOLDs, the same 19.0 GPU-h hard stop, counting fork
   1's seconds from v1's END line). That v1 HOLD line in `driver.status` is this hand-over, not a fault.
6. **Verified by execution (CPU, stand-in run dirs in a scratch models directory, 2026-12-20).** `boundary` on a
   stand-in fork with 20 checkpoints: the plan, `--apply` (18 zips and 18 magnet sidecars removed; the 470M and
   480M nodes, every `.json` sidecar, the final, its magnet sidecar and the snapshots kept), the four hashes equal
   before and after, `compile_cache/` removed, and a second call a no-op. On a stand-in carrying the LIVE fork's
   name the tool refused ("a launcher / trainer process names it") and the step thinned nothing.
   **UNVERIFIED until fork 1's boundary:** the step on a real fork; v2's wait-and-adopt path and its launch path
   (the launch code is v1's, which launched fork 1).

### Amendment T2 (2026-12-20): the registered config guard fired on fork 1's first save; the cause is the guard's key list, and its rule is made exact

Written on the orchestrator's ruling of 2026-12-20 (session gen3ai-42), **made and landed while fork 1 trains:
before any fork has ended and before any game of either meter.** **No lever, argv, pin, seed, target, file of
either meter, statistic, bar or class changes.** It replaces one sentence of §4.2 (its last bullet) and the
matching clause of §5.3's VOID list; the forks are NOT void.

1. **What happened.** §4.2 registered that after each fork's first save `config_diff.py metadata` compares the
   run's recorded `cli_args` with the control's archived round-1 record, and that "a difference outside
   `run_name`, `run_dir`, `team_mix`, `team_mix_sides` (and the lever's two names in the typed-flag set) is a
   VOID". Run at 06:23 PST on fork 1's first save (`rb_g3_sixes_s7381`, 24 minutes of cold compile after its
   05:56 launch), **the registered guard read `CONFIG-DIFF FAIL`**
   ([`record_guard/registered_guard_FAIL_s7381.log`](record_guard/registered_guard_FAIL_s7381.log)): "the
   differing keys are ['_explicit_flags', '_matchup_spec', '_matchup_spec_hash', 'run_dir', 'run_name',
   'team_mix', 'team_mix_sides'], not exactly ['_explicit_flags', 'run_dir', 'run_name', 'team_mix',
   'team_mix_sides']".
2. **The cause: the trainer records derived keys the expected set did not list.** The expected set was written
   from the parser's keys (the `argv` mode's 190). The trainer's record holds 210, among them `_matchup_spec`,
   the RESOLVED matchup the run plays, and `_matchup_spec_hash`, its hash: with a team mix typed, both must
   differ from a control that typed none. The structural comparison
   ([`record_guard/matchup_spec_diff_s7381.log`](record_guard/matchup_spec_diff_s7381.log)) found that the two
   recorded specs differ at `/opponent_teams/mix` and `/trainee_teams/mix` and nowhere else, each absent in the
   control and, in the fork, the registered block (corpus `x62_recomb_v1`, tier `ALL`, share 0.5, n 12,000 and
   §4.1's three sha256); "the resolved matchup spec differs ONLY by the registered mix block on both sides:
   True"; the hashes `fb823b7177` → `f7942f2136`, the second the one the fork's startup banner printed. A defect
   of the guard, not of the fork's configuration. Every other §5.3 check on that start read as registered (the
   recorded pin, the fork parent, the banner on both sides, `ent_coef` 0.0, `magnet_kl_coef` 0.05, no void
   string).
3. **The ruling, and who made it.** The agent reported the FAIL at once, did not stop the fork and did not
   change the guard. The orchestrator ruled: the forks are not void; the check becomes EXACT, not a wider
   allow-list.
4. **The amended rule** ([`config_diff.py`](config_diff.py) `metadata`, as code; pinned by
   [`config_diff_test.py`](config_diff_test.py), which fails on a third differing path, on a block that is not
   the registered one or sits on one side only, on a `mix` block in the control's record, and on a hash
   mismatch). The fork's recorded `cli_args` may differ from the control's in `run_name`, `run_dir`, `team_mix`
   (None → `x62_recomb_v1@ALL:0.5`), `team_mix_sides` (None → `both`), the typed-flag set by those two names, and:
   - **`_matchup_spec`** ONLY at `/trainee_teams/mix` and `/opponent_teams/mix`; each absent in the control
     and, in the fork, equal key for key to the registered block. Any other differing path is a VOID;
   - **`_matchup_spec_hash`** equal to the hash the pin's own code computes from the fork's recorded
     `_matchup_spec` (`MatchupSpec.spec_hash` of the blob `3b5f47b7:src/agents/training/matchup_spec.py`, read
     with `git show` and executed; the recorded value is never trusted), and different from the control's. The
     control's recorded hash is checked against the same function.
   **A FAIL under this rule is a VOID with no further ruling.**
5. **Re-run on fork 1** (its record at step 460,088,622): **`CONFIG-DIFF OK`**, exit 0, 210 keys compared
   ([`config_diff_metadata_s7381.log`](config_diff_metadata_s7381.log)); the pin's own function gives
   `fb823b7177` for the control's recorded spec and `f7942f2136` for the fork's. The control's record against
   itself FAILs, as it must. The check is run on each later fork's first save too, and its log filed beside
   this one.
6. **Limits.** The amended rule was written after the registered one fired, by the agent whose run it fired
   on; it was the orchestrator's ruling, not the agent's, and it reads no game and no training result. The
   `argv` mode and its registered log are unchanged.

### Amendment T3 (2026-12-20): the boundary step also drops an ended fork's pool snapshots; the launch driver v3

Written on the orchestrator's second disk ruling of 2026-12-20 (session gen3ai-42; the owner's 12-07 grant covers
pool snapshots), **while fork 1 trains, before any fork has ended and before any game**. It changes Amendment T1
in two places and nothing else: no lever, argv, pin, seed, target, file of either meter, statistic, bar or class.

1. **Why.** The agent reported at 10:06 PST that free disk was falling about 2 GiB an hour (41.6 GiB at 06:13,
   29.8 at 10:06), that a fork's own `compile_cache/` is 12 KB (the cache lives in the shared directory), so that
   Amendment T1's step frees only about 1.4 GiB a fork, and that fork 3 would land at about the launcher's guard.
   The orchestrator freed 11 GiB itself (a recorded, closed read's game traces, not this unit's) and pre-authorised
   `--drop-snapshots` on this unit's OWN forks once each has ended. Recorded for the drift: the public prober's
   request stream grew the syslog by about 2.2 GB since midnight; it is not this unit's and is not touched.
2. **What changes in the boundary step** ([`launch_driver_v3.sh`](launch_driver_v3.sh), = v2 with this one
   change): the grooming tool's plan and its `--apply` both carry `--drop-snapshots`, so the ended fork's
   `snapshots/` pool (20 snapshots and the pool's four metadata files, about 1.1 GiB) is dropped whole, unless
   the tool's own rule keeps it (a run forks it, a record names it). Amendment T1 item 1's "not a fork's
   snapshots" is superseded for the snapshots; **traces, `tb/`, `best_model/`, the K9(b) evidence and every
   other file stay untouched, and nothing else is deleted.** The newest-checkpoint guard, the four hashes
   before and after, the HOLD on any difference and the HOLD when the launcher's guard still refuses are
   Amendment T1's, unchanged. A dropped pool means that fork can no longer be resumed as a self-play run; no
   part of this registration resumes an ended fork, and no meter reads a snapshot.
3. **The hand-over.** v2 was still waiting for v1 and had launched nothing; it is stopped by its own process
   group (the agent started it) and v3 is armed in its place with the same arguments. v1, the marker and fork
   1's launcher are not touched. Fork 3's `boundary 3`, if run by hand (Amendment T1 item 4), is v3's.
4. **Verified by execution (CPU, a stand-in run dir with a 24-file pool in a scratch models directory).** `boundary`
   under v3: 18 zips, 18 magnet sidecars and the 24 pool files removed; the 470M and 480M nodes, every `.json`
   sidecar, the final and its magnet sidecar, `best_model/`, `eval_traces/` and `tb/` kept; the four hashes equal
   before and after. **UNVERIFIED until fork 1's boundary:** the step on a real fork (as Amendment T1 item 6).

### Amendment 1 (2026-12-20, the planned amendment of §5.4): the three forks ended; their finals are FIXED before any game

Written after the third fork ended (22:03 PST) and **before any game of either meter**. It records what training
produced and completes the two files §5.4 names. It changes no rule, bar, seed, panel or pair count.

1. **The three forks ended at the target, each in one launch with one child start** (no crash restart, no interval
   restart; [`record_training/driver.status.txt`](record_training/driver.status.txt)):

   | fork | launched (PST) | launcher wall | final step | `final_model.zip` sha256 (archive copy) |
   |---|---|---:|---:|---|
   | `rb_g3_sixes_s7381` | 05:56 | 19,890 s | 480,052,036 | `c3539bc90335ef19d3a766376f464a292912a4e705bffaea328b1a55d7ca940f` |
   | `rb_g3_sixes_s7382` | 11:28 | 19,049 s | 480,025,068 | `e590763acc295571406f600b4fa0536708c25df45932ef2111eb337a7abcdf9a` |
   | `rb_g3_sixes_s7383` | 16:50 | 18,800 s | 480,026,199 | `acfae947e74fc8542e8828402cdedf9f352e3fd1e227ad30602fd09eee4b5362` |

   **57,739 s = 16.04 GPU-h of launcher wall** (§10 priced ≈ 15.8; the hard stop was 19.0). Fork 1's first start
   paid a cold compile cache of about 24 minutes. The control's steps are 480,052,004 / 480,025,390 / 480,026,231:
   each pair ends within 322 steps of its partner.
2. **§5.3's guards, per fork** ([`record_training/`](record_training/): `guards_s7381.txt`, `guards_s7382.txt`,
   `guards_s7383.txt`): launcher exit 0; a final at or past the target; the newest checkpoint 51,809 / 25,019 /
   25,998 steps before the final; the recorded pin `3b5f47b7`; the fork parent at §3's sha256; the banner on
   every start (the team-mix line on both sides, the magnet line, no void string); `ent_coef` 0.0;
   `magnet_kl_coef` 0.05 with its 2M refresh and `final_model.magnet.pt` beside the final; the trunk fp32; the
   team mix in `cli_args` and, in the one `matchup_history` entry (`f7942f2136`), the registered block on both
   sides; **K9(b) PASS on all three** (judged max 4.1e-4 / 3.0e-4 / 3.9e-4 against 1e-3; p99 4.6e-5 / 4.8e-5 /
   4.3e-5 against 1e-4; 203 rows each); **the config check `CONFIG-DIFF OK` under Amendment T2's rule on each
   fork's first save and at its final** (`config_diff_metadata_s7381.log`, `…s7382.log`, `…s7383.log`). No
   fork is VOID. Throughput in each first hour was above the 1,000 steps/s page line (about 1,100 to 1,250).
3. **The archive step** (`make_files.py archive`): each fork's four files copied to
   `/home/goodlad/gen3ai_archive/g3_sixes/finals/rb_g3_sixes_s738N/` with a `finals.json`, hashed before and
   after the copy. For forks 1 and 2 the four archive hashes equal the record the boundary step wrote BEFORE
   thinning (`boundary_s738N.sha_before.txt`), checked file by file.
4. **The manifest is complete** (`make_files.py arm`; [`files.json`](files.json), sha256
   `0366395027c2324b7c861aae357192c2e4b35276a1f3a32936281dcc081941d8`): six rows, seven references;
   `make_files.py check` re-hashed all 13 at their paths; `python -m main.refcal.cross load-check --registration
   g3_sixes` loaded all 13 in the play tool at pin `15136b61` on the CPU
   ([`load_check_15136b61.log`](load_check_15136b61.log)); `g3_rule.py selfcheck` PASS.
5. **The Kakuna slots are filled and verified** (`make_files.py slots`): `six_s7381` / `s7382` / `s7383` under
   `/home/goodlad/gen3ai_archive/g3_sixes/kakuna_slots/`, each `final_model.zip` at the manifest's sha256, the
   marker line written. The spec is unchanged (sha256 `d08ad938…800a7f`). No Kakuna game is played unless the
   gate reads `AHEAD`.
6. **Disclosures of the training window.**
   - Amendments T1, T2 and T3 above (the thinning, the config guard, the pool snapshots).
   - **Fork 2's boundary step ran twice.** The driver's attempt at 16:46 thinned nothing: the grooming tool
     refused because two end-of-run processes of the fork itself (its snapshot ladder) still held the run dir
     open. They exited; the agent re-ran the step by hand at 16:48 (18 zips and 18 magnet sidecars, 1.20 GiB; the
     four kept files hash as before). Fork 1's step ran once at 11:28 (18 and 18, 0.99 GiB).
   - **The pools were kept by the tool, then removed by hand on a ruling.** With `--drop-snapshots` the tool
     kept both ended forks' `snapshots/` by its own rule (committed scripts of this registration name the runs).
     Fork 3's dry run at 16:46 was then REFUSED by the launcher's disk guard (21.00 GiB free against 21.13
     required, 139.4 MiB short, after a 14 GiB burst of the system log between 15:15 and 16:10 that is not this
     unit's); the driver held and launched nothing. On the orchestrator's ruling (16:49; the owner's grants of
     12-07 and 12-20) the agent removed `rb_g3_sixes_s7381/snapshots` (24 files, 1,147,596,150 bytes) and
     `rb_g3_sixes_s7382/snapshots` (24 files, 1,147,596,475 bytes) by hand, after confirming no process had
     either run dir open; the four kept files of each fork hash as recorded before the thin. The driver was
     re-armed and fork 3 launched at 16:50 (23.13 GiB against 21.13). **The card was idle 3.8 minutes** at that
     boundary and 1 minute at the first. Fork 3 is not thinned.
   - The relaunched driver counted launcher seconds from zero; the total above is summed from the three END
     lines.
   - No trainer evaluation line was read for a result.
7. **Next, as §7 registers:** the three U legs on the card under the lease, `g3_rule.py gate` once, the pool leg,
   the lease released; Kakuna only on `AHEAD`.

## 15. The READ (2026-12-21)

**The gate reads `NOT-SEPARATED`: D = +0.14 pp [−0.65, +0.94] (90 %). No Kakuna game is played. Label
`NOT-AHEAD (NOT-SEPARATED)`.** The record is [`record/`](record/): the four legs' `report.json`, `gate.json` (the
registered class, written once from the three U legs before the pool leg was played), `gate_with_pool.json` (the
same class, D, interval and pairs, with the pool leg's REPORTED block), `verdict.json` and the legs' status lines.

- **What was played.** The three U legs on the card at pin `15136b61`, 42 cells × 500 mirrored pairs each, 126,000
  games, every cell whole, three distinct regimes (`0c972bc06eab468f`, `04c74bb478c5f351`, `88f0de6fbb7e15a9`), one
  venue; 22:08 to 23:32 PST on 2026-12-20 (1,721 + 1,604 + 1,717 s). Then the pool leg, 42,000 games, 23:32 to
  00:00 (1,661 s). One look a leg; no leg was resumed, held or re-played. Blind: no cell, row mean or grand mean was
  read before the third U leg was read and `g3_rule.py gate` had written its file.
- **The statistic.** H in pp, 21 cells a file:

  | lineage | `ctl` (X76 round 1) | `six` (the G3 fork) | d_N |
  |---|---:|---:|---:|
  | 1 (s7381) | 53.55 | 52.86 | −0.69 |
  | 2 (s7382) | 53.76 | 54.33 | +0.57 |
  | 3 (s7383) | 53.87 | 54.43 | +0.56 |

  D = +0.144; s² = 0.525 pp², so s² / 3 = 0.175 is under the floor 0.233 and the floor ran (no `SAMPLE-WIDER`);
  SE 0.483, half-width 0.79 pp; no end at the boundary.
- **REPORTED, deciding nothing.** The Student-t interval on 2 df: [−1.08, +1.37]. The pair-redraw bootstrap (files
  fixed): [−0.28, +0.57]. D by panel: `forum72` −0.30, `heldout72_hpfix` +0.03, `p72` +0.70. Converted by G1's
  slope: about +0.08 Kakuna pp (the products of the interval ends run −0.47 to +0.68). **The pool leg** (familiar
  teams, 7 cells a file): D = −0.64 pp [−1.64, +0.36], pairs −0.22 / −0.45 / −1.24: the in-house price on
  familiar teams is not separated from zero either, with all three pairs negative.
- **What it licenses (§9).** Team breadth in fork form closes on the swap line as it did on P\*: no further +20M
  team-mix fork is registered on these lineages, and the from-scratch form is the only team-breadth item left.
  With the interval, never "the corpus does nothing": the gate saw an in-house lead of +1.5 pp at least 87 times in
  100 and mostly cannot see one under about +0.8 pp (§6.3); by G1's slope that is roughly a Kakuna effect of
  +0.4 pp. One corpus, one share, one dose, both sides, three lineages of one ancestor.
- **The proxy's out-of-sample test did not happen.** Kakuna plays only on `AHEAD` (§1), so G1's `TRACKS` remains
  an in-sample fit; nothing here confirms or contradicts it. The slots stay filled and the spec stays checked: the
  Kakuna read of these six files is one registration away if a later card wants the cell.
- **Cost.** Training 16.04 GPU-h (Amendment 1), the cross 1.86 GPU-h (6,703 s), 17.90 GPU-h in all against a
  priced ≈ 17.5; no hard stop was reached. The lease was held from 05:56 PST on 2026-12-20 to 00:01 on 2026-12-21
  and is released; the card is free. No CPU lane was used for a game.
- **Kept on disk:** the three forks' run dirs (forks 1 and 2 thinned to their 10M nodes and final, their pools
  removed; fork 3 whole), the archive copies of the finals, the slots, the legs' ledger root and work dirs under
  `/home/goodlad/gen3ai_archive/g3_sixes/`. Nothing of the control or of any other experiment was touched.
