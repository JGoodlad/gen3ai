"""X35's LAUNCH KIT, the Python half of ``launch_x35.sh`` (``design_compute_efficiency.md`` §5.6.1-§5.6.3, §5.6.8;
STAGED_PLAN §2-§4). It BUILDS argvs and CHECKS preconditions; it never launches anything.

EVERY ARM'S ARGV comes from the frozen call record (``main.x35.refpop``'s file for the arm's side: P* or T*, its
step, A1's archive with labels), so the launch cannot drift from what R froze. The forms are the staging's validated
stand-ins (``argv_*_standin.txt``, each ``checkargs`` / ``launcher --dry-run`` checked at ``9ebda190``), in one
canonical flag order (the order carries no meaning to the trainer's parser):

* production (``--behaviour-check warn``, F14; +20M): ``c0``; ``a1`` (the 8 archive nodes, share 0.5);
  ``a2`` (``--pfsp-scale 2.5 --n-sentinels 10``); ``d1`` (X38, the pool WIDENING arm of
  ``design_diversity_teams_opponents.md`` §4.2: ``--team-mix w_forum_v1@ABC:0.5 --team-mix-sides both``, read
  against C0 by ``main.x35.d1``'s own rule, not R1); ``d3`` (X41, SET MUTATION, §4.5 (a): ``--team-mix
  d3_setmut_v1@ALL:0.3 --team-mix-sides both``, read against C0 by the same D1 rule; its own corpus-only pin
  ``batch.D3_PIN``, like D1's; ``x41_d3_setmut_2026-10-25/PREREG.md``); ``n1p`` (X61P, N1-P: Procgen-scale procedural
  breadth at the plateau, ``--team-mix n1_proc_v1@ALL:0.5 --team-mix-sides both``, read against C0 by the D1 rule on
  ``forum72`` alone; its own corpus-only pin ``batch.N1P_PIN``; ``x61p_n1_production_2026-10-26/PREREG.md``);
* the TWO-PHASE kits. Phase 1 (+5M, F16's ``--no-self-play`` where the parent self-plays): ``a3_mx`` -- a main
  exploiter of P* (seeds 3511-3513) -- and ``a6_lx`` -- a league exploiter of P* + the archive, share 1.0, stable
  PFSP (seeds 3521-3523). Between the phases, ``phase1-record`` writes ONE write-once record of the three
  exploiter finals (path, step, sha256), refusing a missing or short final; ``verify-phase1`` judges that record in
  full (the registered runs, each one's final, recorded lineage, pin and argv; its dose is REPORTED against C0's, never refused: :func:`verify_phase1`). Phase 2
  (+20M): ``a3`` / ``a6`` carry those finals as ``--stable-opponents`` at share 0.4 with ``--stable-opponent-pfsp``
  (the registered round-1 B recipe), seeds 3501-3505, b-OFF = C0. ``describe --plan`` is ``arm_chain plan``'s: before
  phase 1 has finished a phase-2 arm is built from declared PLACEHOLDERS (shape only), at the boundary from the
  record, judged in full (:func:`describe_for_plan`);
* the G-E READERS (``main.x35.ge``, F27 closed for the readers, 2026-10-20; +5M): ``ge_a1`` / ``ge_a2`` / ``ge_d1`` /
  ``ge_d3`` / ``ge_n1p`` / ``ge_x60t`` (AM-X60T-2) / ``ge_c0`` -- one fresh best responder of the arm's seed-3501 FINAL (``--model F --exploiter F --no-self-play``, the
  pinned offense 5-team archetype, ``--fork-lr 5.6e-05 --fork-lr-freeze``), launched only when the arm's primary reads
  GAIN (``stage-check``); the kit seed is the TARGET's, the reader trains at seed 3531. X35-A3's deciding read takes
  SIX: ``ge_a3`` and ``ge_c0`` at the target seeds 3501-3503, allowed by A3's registration (``main.x35.ge``);
  ``describe --plan`` builds a reader whose target has not finished on a declared PLACEHOLDER target (shape only);
* toy (``--behaviour-check warn`` under X34's registered GIGO ceilings, C3, orchestrator 2026-10-19; +70M; the X34
  toy extras): ``toy_c0``, ``toy_a1``, ``toy_a2``, and ``toy_x47`` -- X47 / depth growth (``design_bot_ideas_screen.md``
  §2.1), the toy C0 argv + the ONE lever ``--grow trunk_layers=4`` (seeds 3601-3603), read against ``toy_c0``;
* BATCH 2 (STAGED_PLAN §4.1-§4.3, F-AS-8; ``batch.BATCH2_STAGES``), each the side's C0 argv token for token + ONE
  lever, at the side's written pin: ``sprt`` / ``toy_sprt`` (``--promotion-sprt``, §4.2) and ``lrfloor`` /
  ``toy_lrfloor`` (``--min-lr`` two controller rungs above the start's rate: 1.7361e-4 / 2.0833e-4, §4.1.1-§4.1.2).
  Their registered VOID guards are read by ``python -m main.x35.kit void --arm <arm> --run-dir <run>``
  (``main.x35.batch2_void``);
* R0, the EXPLOITABILITY CURVE (``main.x35.r0``; launch sheet §0 AM-R0, 2026-10-20; ``batch.R0_STAGES``): ``toy_r0`` /
  ``r0`` -- one fresh best responder of the side's start node (T* / P*), the G-E reader's argv with that node as the
  target, +20M (the toy with its side extras), side-pinned, read at fixed checkpoints by ``python -m main.x35.r0 play``;
* X52, the PRACTICE CEILING (``main.x35.x52``; launch sheet §0 AM-X52, 2026-10-22; ``batch.X52_STAGES``): ``x52`` --
  C0's argv token for token at +5M + the ONE lever ``--trainee-teams <the 36 practised files>`` (verified against
  their manifest at every build), seeds 3501-3502, side-pinned at the production pin;
* X48, PER-TOKEN-KIND FFN EXPERTS (``design_bot_ideas_screen.md`` §2.2; PREREG
  ``x48_kffn_production_2026-10-27/PREREG.md``): ``x48`` -- C0's argv token for token + the ONE lever ``--grow
  trunk_ffn_by_kind=on`` (B-KFFN, a DECLARED function-preserving growth at the fork), seeds 3501-3503 ONLY (N4's
  one-look screen rule: no look 2), side-pinned at the production pin (B-KFFN ``3f69e6e2e`` is an ancestor of
  ``f4b25238``), read against C0 s3501-s3503 at the same pin, re-played in X48's read;
* X67, THE ENTROPY SCREEN (BOUNDARY-1's recipe-knob screen, ``boundary1_scratch_2026-11-09/DRAFT_DESIGN.md`` §9.1;
  PREREG ``x67_entropy_screen_2026-11-09/PREREG.md``): ``x67`` -- C0's argv token for token + the ONE lever
  ``--ent-coef 0.0125`` (:data:`X67_LEVER`; a typed recipe knob on a fork is applied, an untyped one is inherited from
  P*'s run: 0.05), seeds 6701-6703 ONLY (one look), side-pinned at the production pin, read head to head against the
  banked C0 finals at the same pin;
* CE-3d, THE TRAILING-MAGNET SCREEN (``EXPERIMENT_BACKLOG.md`` CE-3d / X35-A4, T56; ``designs/training/magnet_kl.md``;
  PREREG ``ce3d_magnet_screen_2026-11-11/PREREG.md``, Amendment 1): ``ce3d_swap`` -- C0's argv token for token +
  ``--ent-coef 0 --magnet-kl-coef 0.05`` (:data:`CE3D_SWAP_LEVER`: a reverse-KL pull toward a frozen copy of the
  policy refreshed every 2,000,000 steps IN PLACE OF the entropy bonus; the KL carries 0.05 of entropy weight of its
  own, so the weight on the entropy gradient stays C0's 0.05), seeds 7321-7323. One look, at its own pin
  ``batch.CE3D_PIN`` (the production side pin + the magnet's backport + the startup fit check's fix, PREREG
  Amendment 3; the first of the two commits alone, ``batch.CE3D_MAGNET_PIN``, is refused), read head to head
  against the banked C0 finals. The registration's two arms (``ce3d_mag``, ``ce3d_ent``) were dropped before any launch;
* X70, THE ENT-0 CONTROL (CE-3d's follow-up, licensed by its PASS; PREREG ``x70_ent0_control_2026-11-13/PREREG.md``):
  ``x70`` -- the swap's argv token for token MINUS ``--magnet-kl-coef 0.05``, i.e. C0's + the ONE flag ``--ent-coef 0``
  (:data:`X70_LEVER`: no entropy bonus and no magnet), seeds 7331-7334, at the swap's own training pin
  ``batch.CE3D_PIN``. One look, read head to head against the three banked swap forks (the deciding cross isolates
  ``--magnet-kl-coef 0.05`` at ``--ent-coef 0``);
* X71, THE EXPLOITABILITY PROBE's RESPONDERS (``main.x35.x71``; PREREG ``x71_exploitability_probe_2026-11-16``):
  ``x71_c0`` / ``x71_x67`` / ``x71_swap`` / ``x71_x70`` -- a fresh best responder of ONE target final (the target
  arm's lowest seed), the G-E reader's argv at +5M with ``--ent-coef 0.05 --magnet-kl-coef 0`` TYPED; the kit seed is
  the responder's TRAINING seed (7111, 7112), at ``batch.CE3D_PIN``. The target is judged in full (:func:`x71_target`);
  X70's missing final is a declared placeholder under ``describe --plan`` only, never a launch argv;
* X35-A3′ (``main.x35.a3p``; the A3 PREREG's §15, Amendment 1): ``a3p`` -- P* +20M meeting the NINE banked exploiters
  of ``a3prime/opponents_a3p.json`` as stable opponents (share 0.4, PFSP, ``--magnet-kl-coef 0`` typed), seeds
  3501-3503, every opponent's file re-hashed at each build -- and its decider's six responders ``a3pr_a3ps3501`` ...
  ``a3pr_c0s3503`` -- X71's argv on ONE target final each (an A3′ final or a banked C0 final), training seed 7113
  only. All at ``batch.CE3D_PIN``; allowed only while §15 is the registered amendment in the checkout. An A3′
  final that does not exist yet is a declared placeholder under ``describe --plan`` only (:func:`a3p_target`);
* X63-C, THE X63 CONTROL REPLICATE (``design_x63_long_breadth_continuation.md``; ``reviews/x63_review_2026-10-27.md``
  B1 fix 3; PREREG ``x63c_control_replicate_2026-10-28/PREREG.md``): ``x63c`` -- X26c's recorded argv token for token
  with only ``--seed`` (6302) and ``--run-name`` changed, +100M, side-pinned at the production pin. It has NO lever:
  it measures the +100M seed spread. Its START NODE is not P*: it forks X26 @380,000,195 (:data:`X63C_START`, the
  checkpoint X26c forked; ``describe`` refuses it if its sha256 moved), and its pool reference is X26c's own recorded
  seeded set (:func:`reference_pool_names`), never the production side's P* record (``pool-check`` writes nothing);
* X63-U, THE X63 TREATMENT (``design_x63_long_breadth_continuation.md`` §2; PREREG ``x63_2026-10-29/PREREG.md``):
  ``x63u`` -- X63-C's arm (the same start node X26 @380,000,195, :data:`X26_380M_START`; the same pool reference,
  X26c's recorded seed; +100M) with X26c's recorded argv token for token + N1-P's lever pattern: the ONE lever
  ``--team-mix x63_union_v1@ALL:0.8 --team-mix-sides both`` (:data:`X63U_LEVER`), in N1-P's slot, so ``checkargs``
  against X26c shows only those four tokens and the run name. Stage A runs seed 2601 (X26c's own seed); Stage B's
  6302 is registered by AM-X63-BSPEC (trained speculatively, read only if Stage A fires Stage B); Stage C's seed is a
  later amendment. Its own corpus-only pin ``batch.X63U_PIN`` (AM-X63U, AM-N1P's pattern) and its
  corpus identity :data:`X63U_CORPUS` are checked by ``pin-check`` and ``corpus-check``.
* N4, THE TOY CAPACITY SCREEN (``design_n4_capacity_screen.md``; PREREG ``n4_capacity_screen_2026-10-27/PREREG.md``):
  ``toy_c0n4`` (C0', the same-pin control) -- toy C0's argv token for token at seeds 3641-3643 -- and ``toy_n4ffn`` --
  C0''s argv + the ONE lever ``--grow trunk_ffn_dim=1024`` (B-FFNW, T69: every trunk FFN 256 -> 1,024 as a zero-init
  branch, bit-identical at the fork). Both launch at ONE arm-level pin ``batch.N4_PIN`` (a main commit carrying T69 and
  these arms, AM-N4-PIN), never the toy side pin ``4609c155``, which cannot carry the width field.
* X60-T, H-TEAMS (``design_human_replay_lever.md`` §6.3-§6.4; AM-X60T): ``x60t`` -- C0's argv token for token + the
  ONE human-data clause ``--human-data teams:hr_spec_v1.r3@0.5`` (:data:`X60T_LEVER`, N1-P's slot), run
  ``rb_x60t_s<seed>``, seeds 3501-3503 at look 1 and 3504-3508 on its look-1 CONTINUE, at its own pin
  ``batch.X60T_PIN`` (D1's pin + the switch's backport + the corpus's sha256 stub). ``pin-check --arm x60t`` and
  ``corpus-check --arm x60t`` read the pin's stub AND the LOCAL corpus (never in git) by sha256, with its two soak
  records (:func:`human_corpus_check`). C0's top-up seeds 3506-3508 (C0's argv, the side pin) run on the same CONTINUE.

    python -m main.x35.kit describe --arm a1 --seed 3501 --call <R_production.json> [--phase1 <record>]
    python -m main.x35.kit describe --arm ge_a1 --seed 3501 --call <R_production.json> [--models-dir D]   # a G-E reader
    python -m main.x35.kit phase1-record --arm a3 --call <R_production.json> --out <stage>/phase1_a3.json
    python -m main.x35.kit verify-phase1 <stage>/phase1_a3.json   # the REGISTERED exploiters, each run judged (T55)
    python -m main.x35.kit describe --arm a3 --seed 3501 --call <R_production.json> --plan --stage <stage>   # as arm_chain plan
    python -m main.x35.kit live                    # exit 1 while any TRAINING run is live (pre-check 1; an agent's CPU smoke is not one)
    python -m main.x35.kit disk --required-gib 20.68 [--thinning]   # pre-check 8 (F22)
    python -m main.x35.kit validate-run --arm toy_x47 --seed 3601 --call <R_toy.json> --dryrun F --checkargs F \\
        --rc-dryrun 0 --rc-checkargs 0     # ``validate_batch1.sh``'s verdict on one argv's transcripts (exit 1 = FAIL)

THE 2026-10-19 AMENDMENTS, and AM-8 / AM-9 of 2026-10-20 (``main.x35.batch``; ``launch_x35.sh`` pre-checks 2b / 2c / 9 /
10 / 11):

    python -m main.x35.kit pin-check --side toy --pin <sha> --stage <stage> [--arm A] [--write --t62 NA_TOY]  # AM-1 / AM-D1-FIX
    python -m main.x35.kit required-check --side production --pin <sha> --stage <stage>   # AM-8: the side's FP32_ALT commit
    python -m main.x35.kit pool-check --arm c0 --call <R> --stage <stage> [--write]       # POOL: one seeded set
    python -m main.x35.kit gate <six_finals_S.json> --stage <stage> --write              # AM-2: G1, exit 1 = HOLD
    python -m main.x35.kit stage-check --arm d1 --seed 3501 --stage <stage>               # AM-9 / AM-3 / AM-4 / AM-8
    python -m main.x35.kit k9b --run-dir models/<run> --stage <stage>                     # AM-6, at each arm's end
    python -m main.x35.kit k9b-batch --stage <stage> [--out-dir <scratch>]                  # AM-6 pre-check
    python -m main.x35.kit corpus-check --arm d1 --pin <sha>                              # D1-CORPUS: pre-check 2d
"""
from __future__ import annotations

import argparse
import datetime as dt
import json
import os
import re
import shlex
import shutil
import sys
from dataclasses import dataclass
from pathlib import Path
from typing import Any, Dict, List, Mapping, Optional, Sequence, Tuple

from main.x35 import a3p as _A3P
from main.x35 import batch as _B
from main.x35 import ge as _GE
from main.x35 import r0 as _R0
from main.x35 import x52 as _X52
from main.x35 import x71 as _X71
from main.x35.batch import STAGES as BATCH_STAGES
from main.x35.batch import BatchError
from main.x35.refpop import RefPopError, sha256_file
from main.x35.refpop import verify as verify_call

L_PROD = 20_000_000
L_EXPLOITER = 5_000_000
L_TOY = 70_000_000
CKPT_EVERY = "1000000"
#: F22: the launcher's REQUIRED headroom for one 20M production fork (dry-run, 2026-10-17).
FORK_GIB = 20.68
PHASE1_SCHEMA = "x35_phase1_exploiters_v1"
#: What the planner's placeholder record carries where a finished run's final would have its sha256 (never a hash).
PHASE1_PLACEHOLDER_SHA = "<sha256 of the final, declared by phase1-record when the exploiter ends>"
#: The DOSE a registered phase-1 arm's exploiters trained at, ``(dose rate, relative tolerance)``: the main exploiter
#: types no recipe knob, so it inherits P*'s recipe as C0's forks did, and the registration states C0's dose, 2.044e-08
#: (``python -m main.dose``, eight C0 forks), within 10 % (X35-A3 PREREG §3 and §4: R0's 0.53x is why it is not an
#: exploiter). REPORT-ONLY: the PREREG registers a dose bound for the phase-2 forks (§9), not the phase-1 exploiters, so
#: :func:`verify_phase1` warns on a dose off this row (or an arm with none) and never refuses.
PHASE1_DOSE: Dict[str, Tuple[float, float]] = {"a3_mx": (2.044e-08, 0.10)}
TOY_EXTRAS = ["--snapshot-ladder-games", "0", "--supply-starve-cycles", "self_play_pool=0"]
#: D1 / X38's ONE lever (``design_diversity_teams_opponents.md`` §4.2): half of each side's draws from the pin-safe
#: forum corpus (``utils.team_corpora``, tier ABC = 1,982 teams since AMENDMENT D1-CORPUS), both sides; eval stays on
#: the pool.
D1_LEVER = ("--team-mix", "w_forum_v1@ABC:0.5", "--team-mix-sides", "both")
#: AMENDMENT D1-CORPUS (2026-10-20, BATCH1_LAUNCH_SHEET.md §0, before any D1 launch): the corpus D1_LEVER names IS this
#: one. It is ``w_forum_v1`` rebuilt after X54's sealed confirmation panel ``forum216b`` was carved out of its AB tier
#: (``designs/research_state/measurements/forum216b_x54_2026-10-20/``). It was 2,424 teams, tier sha ``7bcdc835c107``.
#: The PIN must carry it (:func:`corpus_check`, launch pre-check 2d): a pin from before the carve would train D1 on the
#: panel X54 confirms on. The pin must also carry a PASSing crash soak OF THIS corpus (``soak_selfcheck.json`` naming its
#: data sha256): the rebuild re-selected the C tier, and 323 of its teams were in no soaked corpus.
#: AM-D1-FIX (2026-10-22): the registered 1,982 (tier sha ``73a76e808431``) minus ``sfv2_5051``, a level-5 team the env's
#: label path cannot encode (it crash-looped D1 s3501); every other team and its order unchanged. The soak must be the
#: LABEL-PATH soak (:data:`D1_SOAK_SCHEMA`): v1 declared no label family and passed the crashing team.
D1_CORPUS = {"corpus": "w_forum_v1", "tier": "ABC", "n": 1981,
             "tier_sha256": "1218f1e7d3f88cf790324e00d806cf0d5a52f91139da765c3701e0692cc1ab99",
             "data_sha256": "6c642b60d4044192b0fb54acde13a6b3fc3cee65ca47fff0a3221018b6271485"}
#: The soak record's schema corpus-check accepts (``utils.team_corpora.soak``: every core label family declared).
D1_SOAK_SCHEMA = "gen3_team_corpus_soak_v2"
#: X41 / D3's ONE lever (``design_diversity_teams_opponents.md`` §4.5 (a); ``design_beat_metamon_path.md`` §6.4; the
#: registration ``x41_d3_setmut_2026-10-25/PREREG.md``): with probability 0.3 per episode and side, the team is a pool
#: team with 1-2 mons' moves / item / nature / EVs resampled from Smogon usage (``utils.team_corpora.build_d3_setmut``),
#: both sides as D1; eval stays on the pool.
D3_LEVER = ("--team-mix", "d3_setmut_v1@ALL:0.3", "--team-mix-sides", "both")
#: The corpus D3_LEVER names, as built and soaked with the label path (its own pin carries it: ``batch.D3_PIN``).
D3_CORPUS = {"corpus": "d3_setmut_v1", "tier": "ALL", "n": 2876,
             "tier_sha256": "625d664aff2125dc39a0c574eb62bfaa8f28d8b2c7aa107a1cbf2cd9d248bcd3",
             "data_sha256": "fa3674297fcaed2c7508401d2c69774a5289f63902ce8107b18859dd916f6778"}
#: X61P / N1-P's ONE lever (the X61 review's recommended design N1-P; ``x61p_n1_production_2026-10-26/PREREG.md``):
#: with probability 0.5 per episode and side (D1's share), the team is one of 12,000 whole procedural teams drawn from
#: Smogon usage only (``utils.team_corpora.build_n1_proc``), both sides; eval stays on the pool.
N1P_LEVER = ("--team-mix", "n1_proc_v1@ALL:0.5", "--team-mix-sides", "both")
#: The corpus N1P_LEVER names, as built and soaked with the label path (de269480; its own pin carries the same bytes).
N1P_CORPUS = {"corpus": "n1_proc_v1", "tier": "ALL", "n": 12000,
              "tier_sha256": "d59f44f0b33bd3532a2434b4b9cc4d77da6b871e4a642dd71a9b38d3d875314f",
              "data_sha256": "99e3425aa687e7d0663525e4ab1df2a3cb52c8d6bf162df35da0bccf7c20bad6"}
#: X63-U's ONE lever (``design_x63_long_breadth_continuation.md`` §2): with probability 0.8 per episode and side, the
#: team is drawn uniformly from the union corpus ``x63_union_v1`` (x62 + n1 + d3), both sides; eval stays on the pool.
#: N1-P's pattern, in N1-P's slot of the argv.
X63U_LEVER = ("--team-mix", "x63_union_v1@ALL:0.8", "--team-mix-sides", "both")
#: The corpus X63U_LEVER names (AM-X63U), from the committed manifest at X63-U's own pin (``batch.X63U_PIN``);
#: :func:`corpus_check` REFUSES an identity with any field None.
X63U_CORPUS: Dict[str, Any] = {"corpus": "x63_union_v1", "tier": "ALL", "n": 17876,
                               "tier_sha256": "f324b6b10fcae17567a285d7ecdf4ff98e439d403a9d3a1131568b3fbc7d3f5e",
                               "data_sha256": "f5cdc121ab6d8ec9b13dff60570183add14f30379ddaa68863d36529007128a7"}
#: The arms whose argv names a team corpus, and the identity their pin must carry.
ARM_CORPUS = {"d1": D1_CORPUS, "d3": D3_CORPUS, "n1p": N1P_CORPUS, "x63u": X63U_CORPUS}
#: X60-T's ONE lever (``design_human_replay_lever.md`` §6.4, H-TEAMS; AM-X60T): the human-data switch's ``teams``
#: clause. With probability 0.5 per episode and side (D1's dose), the team is one of ``hr_spec_v1.r3``'s 2,295 human
#: ladder teams (the whole corpus, both sides, exactly ``--team-mix <corpus>@ALL:0.5 --team-mix-sides both``); eval
#: stays on the pool. In N1-P's slot of C0's argv; nothing else changes.
X60T_CLAUSE = "teams:hr_spec_v1.r3@0.5"
X60T_LEVER = ("--human-data", X60T_CLAUSE)
#: The HUMAN corpus X60T_CLAUSE names (``utils.team_corpora.human``): its stub at ``batch.X60T_PIN`` and its LOCAL
#: files (``utils.paths.human_teams_dir()``; never in git) must carry exactly this identity, with BOTH soak records
#: (the side pin's env, ``soak_selfcheck.json``; main's env, ``soak_main.json``) PASSing on the label path.
X60T_CORPUS: Dict[str, Any] = {
    "corpus": "hr_spec_v1.r3", "tier": "ALL", "n": 2295,
    "tier_sha256": "31ca149cc4c09a03b09929eb62eccb7c6c38030cb460556a66ad8c25fd0a4dcb",
    "data_sha256": "2e86457282f719eafaa75c6477c08420a03fafeb0e21f9ee5c24e1d2703afe88",
    "manifest_sha256": "71783ac88917a96a7ec0d61e3e29f17d1cdc2b3633edfd5cd9b00b55701d6bfb",
    "soak_sha256": "30b5cec4d843389cee5499035ff1968c2b9df118e4b9951f4b58ab33477b9e7a",
    "soak_main_sha256": "cd800def19e45bfc2e6ff1126e574cf938c5a781bb4a95df7d60685ffd693a41"}
#: The human-data clause each arm's transcripts must show (in BOTH tools); every other arm must show ``off``.
ARM_HUMAN_DATA: Dict[str, str] = {"x60t": X60T_CLAUSE}
#: The human corpus each human-data arm names (:func:`human_corpus_check`).
ARM_HUMAN_CORPUS: Dict[str, Dict[str, Any]] = {"x60t": X60T_CORPUS}
#: X47's ONE lever (``design_bot_ideas_screen.md`` §2.1; B-GROW, T64): the toy's 2 attention rounds become 4 at the
#: fork, the 2 new rounds identity-init, so the grown network starts as T*'s function bit for bit (the child refuses
#: to start otherwise: ``FATAL_CONFIG``). ``--dry-run`` prints ``grow : DECLARED trunk_layers 2 -> 4``.
X47_LEVER = ("--grow", "trunk_layers=4")
#: What ``checkargs`` / ``--dry-run`` print for it ("DECLARED <this> (parent from its model_config.json)").
X47_GROWTH = "trunk_layers 2 -> 4"
#: X48's ONE lever (``design_bot_ideas_screen.md`` §2.2; B-KFFN, T66; PREREG ``x48_kffn_production_2026-10-27``): every
#: round's shared FFN is untied into five per-token-kind experts at the fork, each a COPY of the shared FFN with its
#: AdamW state (ruling Q-K3), so the grown network starts as P*'s function bit for bit at the 64-row gate (the child
#: refuses to start otherwise: ``[GrowFork] FATAL``). +0.79M parameters, ≈ 0 extra FLOPs.
X48_LEVER = ("--grow", "trunk_ffn_by_kind=on")
#: What ``checkargs`` / ``--dry-run`` print for it (the 2026-10-27 transcripts at ``f4b25238``).
X48_GROWTH = "trunk_ffn_by_kind 'off' -> 'on'"
#: X67's ONE lever (PREREG ``x67_entropy_screen_2026-11-09`` §2): the entropy bonus's coefficient, a quarter of the
#: 0.05 that P*'s run recorded and every C0 fork inherits. A fork applies a TYPED ``--ent-coef`` (``model_build``'s
#: resume path sets ``model.ent_coef``); ``checkargs`` prints it as the arm's one recipe difference from its parent.
X67_LEVER = ("--ent-coef", "0.0125")
#: CE-3d's SWAP (PREREG ``ce3d_magnet_screen_2026-11-11`` §2, Amendment 1; ``designs/training/magnet_kl.md``): the
#: loss gains 0.05 x KL(pi || pi_magnet) over the legal actions, pi_magnet a frozen copy of the policy replaced by the
#: current weights every 2,000,000 env steps (the untyped ``--magnet-refresh-steps`` default: nine refreshes land in
#: +20M), and LOSES the entropy bonus (``--ent-coef 0``). KL(pi || pi_magnet) = -H(pi) - sum pi log pi_magnet, so the
#: weight on the entropy gradient stays the 0.05 that C0 inherits and the arm differs from C0 by the cross-entropy
#: pull toward the magnet. TWO flags, typed together, ``--ent-coef`` first. ``--magnet-kl-coef`` exists at
#: ``batch.CE3D_PIN`` (and its parent ``batch.CE3D_MAGNET_PIN``, where a launch on the card dies at the startup fit
#: check) only; a fork applies a typed ``--ent-coef 0`` (``model_build``'s resume path assigns it
#: unconditionally; the pin's CPU smoke printed ``ent_coef 0`` in the magnet's attach line).
CE3D_SWAP_LEVER = ("--ent-coef", "0", "--magnet-kl-coef", "0.05")
#: X70's ONE flag (PREREG ``x70_ent0_control_2026-11-13`` §2): the swap's lever MINUS the magnet. No entropy bonus and
#: no anchor: the policy loss and the value loss alone. ``magnet_kl_coef`` is untyped, so the run records the pin's
#: default 0.0 and builds no magnet (no T2 magnet slot, no sidecar, no ``magnet/`` meter).
X70_LEVER = CE3D_SWAP_LEVER[:2]
#: N4's ONE lever (``design_n4_capacity_screen.md`` §2; B-FFNW, T69; PREREG ``n4_capacity_screen_2026-10-27`` §2): every
#: trunk round's FFN grows 256 -> 1,024 hidden units as a branch whose output weights start at ZERO, so the grown toy
#: starts as T*'s function bit for bit at the 64-row gate (``FATAL_CONFIG`` otherwise). +394,752 parameters on the toy.
N4_LEVER = ("--grow", "trunk_ffn_dim=1024")
#: What ``checkargs`` / ``--dry-run`` print for it (the 2026-10-31 transcripts on T*, CPU).
N4_GROWTH = "trunk_ffn_dim 256 -> 1024"
#: X63's START NODE (``x63_review_2026-10-27.md`` B1 fix 3), shared by X63-C and X63-U: X26 @380,000,195, the
#: checkpoint X26c (``rb_x26c_s2601``) forked at ``f4b25238`` (its ``metadata.json`` ``original_command``). The file is
#: resolved in the run directory of the call record's P* (the same run, ``rb_x26_s2601``), as P*'s own path is; the
#: sha256 was computed read-only with ``sha256sum`` on 2026-10-28 (``main.lineage``'s short ``7e0ebe942eaa``).
X26_380M_START: Dict[str, Any] = {"label": "x26_380m", "run": "rb_x26_s2601", "file": "checkpoint_380000195_steps.zip",
                                  "step": 380_000_195,
                                  "sha256": "7e0ebe942eaaac69f1a5ef123d236fbb69f1e7a9fe32011f4d7e0e833dfbf6fd"}
#: X63-C's name for it (the same dict object).
X63C_START = X26_380M_START
#: The arms whose start node is a REGISTERED node, not the call record's P* (:func:`start_node`).
START_NODES: Dict[str, Dict[str, Any]] = {"x63c": X26_380M_START, "x63u": X26_380M_START}
#: The run whose recorded ``pool_seed.json`` is X63's pool reference: X26c forked the same checkpoint at the same pin,
#: so its seeded set is the set X63-C's and X63-U's forks must seed (a sibling of the start node's run under
#: ``models/``). A team mix draws the TRAINEE's and the opponent's teams; it does not change the snapshot pool's seed.
X26C_POOL_REFERENCE_RUN = "rb_x26c_s2601"
X63C_POOL_REFERENCE_RUN = X26C_POOL_REFERENCE_RUN
#: The arms whose pool reference is a sibling run's recorded seed (:func:`reference_pool_names`), not the side's record.
POOL_REFERENCE_RUNS: Dict[str, str] = {"x63c": X26C_POOL_REFERENCE_RUN, "x63u": X26C_POOL_REFERENCE_RUN}
#: The declared growth each growing arm's transcripts must show (in BOTH tools); every other arm must show none.
ARM_GROWTH: Dict[str, str] = {"toy_x47": X47_GROWTH, "x48": X48_GROWTH, "toy_n4ffn": N4_GROWTH}
#: The recipe knobs a recipe-lever arm TYPES, ``(knob, printed value, flag)`` each, as ``checkargs`` / ``--dry-run``
#: name them on the RECIPE SURFACE: both transcripts must print ``<knob> <value> (TYPED)`` for EVERY one (the lever
#: reached the resolved config), and no other arm's argv may type the flag. "It launches" is not "it is the
#: experiment": without this, X67's transcripts pass as C0's. The value is the PRINTED spelling, matched as text: the
#: swap types ``--ent-coef 0`` and both tools print ``0.0``.
ARM_TYPED_RECIPE: Dict[str, Tuple[Tuple[str, str, str], ...]] = {
    "x67": (("ent_coef", X67_LEVER[1], X67_LEVER[0]),),
    "ce3d_swap": (("ent_coef", "0.0", CE3D_SWAP_LEVER[0]), ("magnet_kl_coef", CE3D_SWAP_LEVER[3], CE3D_SWAP_LEVER[2])),
    "x70": (("ent_coef", "0.0", X70_LEVER[0]),),
}
#: The recipe flags an arm types AT PRODUCTION'S OWN VALUE (X71's responders: ``--ent-coef 0.05 --magnet-kl-coef 0``,
#: so the learner does not follow its target's record). The recipe surface lists only what DIFFERS from production, so
#: neither tool prints a ``(TYPED)`` line for them and none is asked for; a printed one fails the arm. That the typed
#: value reaches the run is UNVERIFIED by either transcript (X71 PREREG §4.2): the run's own record is the check (G6).
ARM_TYPED_AT_PRODUCTION: Dict[str, Tuple[str, ...]] = {r: (_X71.RECIPE[0], _X71.RECIPE[2]) for r in _X71.X71_ARMS}
#: X35-A3′ (A3 PREREG §15.3-§15.4): the fork types ``--magnet-kl-coef 0`` (the record says the magnet is off in so
#: many words), its responders X71's two flags.
ARM_TYPED_AT_PRODUCTION[_A3P.FORK_ARM] = (_A3P.FORK_LEVER_TAIL[3],)
ARM_TYPED_AT_PRODUCTION.update({r: (_X71.RECIPE[0], _X71.RECIPE[2]) for r in _A3P.RESPONDER_ARMS})
#: C3 (orchestrator, 2026-10-19): the toy arms run ``--behaviour-check warn`` (K9(b)), as T*'s own run X34 does
#: (``x34_toy_deep_stage_2026-10-17/STAGED_LAUNCH.md`` §7, c9516bac / 96c663d4). The mechanism is the flag plus
#: ceilings READ BY HAND (``main.ops.tb_read``, at every restart and daily); the trainer enforces none: STOP the arm on
#: any update with judged max >= 1e-3, p99 >= 1e-4 or a non-finite value; within ``rule8_rel`` of a ceiling is
#: recorded, no fire (standing rule 8). The toy has no belief tokens, so the production tau class cannot occur and
#: X26's Amendment 6 does not apply. ``describe`` carries them for the toy arms only (production's are the sheet's).
K9B_TOY_CEILINGS: Dict[str, Any] = {"judged_max": 1e-3, "p99": 1e-4, "non_finite": "STOP", "rule8_rel": 1e-9}
#: Batch 2's SPRT arm (STAGED_PLAN §4.2, AM-RP-f): the ONE lever, both sides (T6, ``gen3_sprt_promotion_v1``).
SPRT_LEVER = ("--promotion-sprt",)
#: Batch 2's LR-F arm (STAGED_PLAN §4.1.1 toy, §4.1.2 production): the ONE lever, ``--min-lr`` two controller rungs
#: (x1.44) above the start's saved rate, typed exactly as the validated ``checkargs`` transcripts type it.
LRF_LEVER = {"production": ("--min-lr", "1.7361e-4"), "toy": ("--min-lr", "2.0833e-4")}


@dataclass(frozen=True)
class Arm:
    name: str
    side: str            # the call record's side: production | toy
    length: int
    seeds: Tuple[int, ...]
    run: str             # run-name format
    phase: int           # 0 single phase, 1 exploiters, 2 folded in, 3 a G-E reader (main.x35.ge), 4 R0 (main.x35.r0),
    #                      5 an X71 responder (main.x35.x71), 6 an A3′ decider responder (main.x35.a3p)
    behaviour: str
    phase1_of: Optional[str] = None  # phase 2: the phase-1 arm whose record it reads


PROD_SEEDS = tuple(range(3501, 3506))
TOY_SEEDS = tuple(range(3601, 3606))
#: X48: ONE look at three seeds under N4's screen rule (PREREG x48_kffn_production_2026-10-27 §3); more is a new registration
X48_SEEDS = (3501, 3502, 3503)
#: X67: ONE look at three NEW seeds (PREREG x67_entropy_screen_2026-11-09 §3: disjoint from every registered sibling's,
#: C0's 3501-3508 included); more is a new registration
X67_SEEDS = (6701, 6702, 6703)
#: CE-3d: ONE look at three NEW seeds (PREREG ce3d_magnet_screen_2026-11-11 §3, Amendment 1: disjoint from every
#: registered sibling's, C0's 3501-3508 and the six seeds of the two dropped arms, ``batch.CE3D_RETIRED_SEEDS``,
#: included); more is a new registration
CE3D_SWAP_SEEDS = (7321, 7322, 7323)
#: X70: ONE look at four NEW seeds (PREREG x70_ent0_control_2026-11-13 §3: disjoint from every registered sibling's and
#: from ``batch.CE3D_RETIRED_SEEDS``; four, not three, is §6's power choice); more is a new registration
X70_SEEDS = (7331, 7332, 7333, 7334)
#: X63-C: one seed, the control replicate of X63 (review B1 fix 3); more is a new registration
X63C_SEEDS = (6302,)
#: X63-C's length: X63's +100M continuation from X26 @380M (X26c's own +100M).
L_X63C = 100_000_000
#: X63-U: Stage A's 2601 is X26c's own seed, so its argv differs from X26c's only by the lever and the run name.
#: Stage B's 6302 (X63-C's seed) joins by AM-X63-BSPEC (PREREG §17, 2026-10-30): it TRAINS SPECULATIVELY before Stage
#: A's verdict and is played and read only if Stage A's registered rule fires Stage B. Stage C's 6303 is a later
#: amendment; until then the kit refuses it.
X63U_SEEDS = (2601, 6302)
#: X63-U's length: the same +100M as X63-C and X26c.
L_X63U = L_X63C
#: N4: ONE look at three seeds per arm (PREREG n4_capacity_screen_2026-10-27 §3: no look 2); more is a new registration
N4_SEEDS = (3641, 3642, 3643)
#: X60-T (AM-X60T): look 1 at 3501-3503, look 2 at 3504-3508 (only on its look-1 CONTINUE; ``batch.X60T_STAGES``)
X60T_SEEDS = tuple(range(3501, 3509))
#: C0: the batch-1 seeds + AM-X60T's top-up 3506-3508 (C0's argv at the side pin; gated on x60t's look-1 CONTINUE)
C0_SEEDS = PROD_SEEDS + (3506, 3507, 3508)
X47_SEEDS = TOY_SEEDS   # X47: look 1 at 3601-3603, look 2 at 3604-3605 (AM-4, orchestrator 2026-10-19), against toy C0 at the same seeds
ARMS: Dict[str, Arm] = {a.name: a for a in (
    Arm("c0", "production", L_PROD, C0_SEEDS, "rb_x35_c0_s{seed}", 0, "warn"),
    Arm("a1", "production", L_PROD, PROD_SEEDS, "rb_x35_a1arch_s{seed}", 0, "warn"),
    Arm("a2", "production", L_PROD, PROD_SEEDS, "rb_x35_a2pfsp_s{seed}", 0, "warn"),
    Arm("d1", "production", L_PROD, PROD_SEEDS, "rb_x35_d1wide_s{seed}", 0, "warn"),
    # X41 / D3, set mutation (PREREG x41_d3_setmut_2026-10-25): look 1 s3501-s3503, look 2 s3504-s3505, as D1's
    Arm("d3", "production", L_PROD, PROD_SEEDS, "rb_x35_d3mut_s{seed}", 0, "warn"),
    # X61P / N1-P, procedural breadth (PREREG x61p_n1_production_2026-10-26): look 1 s3501-s3503, look 2 s3504-s3505
    Arm("n1p", "production", L_PROD, PROD_SEEDS, "rb_x35_n1p_s{seed}", 0, "warn"),
    # X60-T, H-TEAMS (AM-X60T): C0's argv + --human-data teams:hr_spec_v1.r3@0.5; its own pin batch.X60T_PIN
    Arm("x60t", "production", L_PROD, X60T_SEEDS, "rb_x60t_s{seed}", 0, "warn"),
    # X48, per-token-kind FFN experts (PREREG x48_kffn_production_2026-10-27): N4's one-look screen at s3501-s3503
    Arm("x48", "production", L_PROD, X48_SEEDS, "rb_x35_x48kffn_s{seed}", 0, "warn"),
    # X67, the entropy screen (PREREG x67_entropy_screen_2026-11-09): C0 + --ent-coef 0.0125, one look at s6701-s6703
    Arm("x67", "production", L_PROD, X67_SEEDS, "rb_x35_x67ent_s{seed}", 0, "warn"),
    # CE-3d, the trailing-magnet screen (PREREG ce3d_magnet_screen_2026-11-11, Amendments 1 and 3), at batch.CE3D_PIN, one
    # look: the swap (C0 + --ent-coef 0 --magnet-kl-coef 0.05), read against the banked C0 finals
    Arm("ce3d_swap", "production", L_PROD, CE3D_SWAP_SEEDS, "rb_x35_ce3dswap_s{seed}", 0, "warn"),
    # X70, the ent-0 control (PREREG x70_ent0_control_2026-11-13), at batch.CE3D_PIN, one look: the swap's argv minus
    # the magnet (C0 + --ent-coef 0), read against the three banked swap forks
    Arm("x70", "production", L_PROD, X70_SEEDS, "rb_x35_x70ent0_s{seed}", 0, "warn"),
    # X63-C, the X63 control replicate (review B1 fix 3): X26c's argv, seed and run changed; start X26 @380M, not P*
    Arm("x63c", "production", L_X63C, X63C_SEEDS, "rb_x63c_s{seed}", 0, "warn"),
    # X63-U, the X63 treatment (PREREG x63_2026-10-29): X26c's argv + the union team mix; start X26 @380M; own pin
    Arm("x63u", "production", L_X63U, X63U_SEEDS, "rb_x63u_s{seed}", 0, "warn"),
    Arm("a3_mx", "production", L_EXPLOITER, (3511, 3512, 3513), "rb_x35_mx_s{seed}", 1, "warn"),
    Arm("a3", "production", L_PROD, PROD_SEEDS, "rb_x35_a3mx_s{seed}", 2, "warn", phase1_of="a3_mx"),
    Arm("a6_lx", "production", L_EXPLOITER, (3521, 3522, 3523), "rb_x35_lx_s{seed}", 1, "warn"),
    Arm("a6", "production", L_PROD, PROD_SEEDS, "rb_x35_a6lx_s{seed}", 2, "warn", phase1_of="a6_lx"),
    Arm("toy_c0", "toy", L_TOY, TOY_SEEDS, "rb_x35t_c0_s{seed}", 0, "warn"),
    Arm("toy_a1", "toy", L_TOY, TOY_SEEDS, "rb_x35t_a1arch_s{seed}", 0, "warn"),
    Arm("toy_a2", "toy", L_TOY, TOY_SEEDS, "rb_x35t_a2pfsp_s{seed}", 0, "warn"),
    Arm("toy_x47", "toy", L_TOY, X47_SEEDS, "rb_x35t_x47d4_s{seed}", 0, "warn"),
    # N4, the toy capacity screen (PREREG n4_capacity_screen_2026-10-27): C0' and the width growth at ONE pin, N4_PIN
    Arm("toy_c0n4", "toy", L_TOY, N4_SEEDS, "rb_x35t_c0n4_s{seed}", 0, "warn"),
    Arm("toy_n4ffn", "toy", L_TOY, N4_SEEDS, "rb_x35t_n4ffn_s{seed}", 0, "warn"),
    # batch 2 (F-AS-8): look 1 at s3501-s3503 / s3601-s3603, look 2 at the side's last two seeds, as C0's
    Arm("sprt", "production", L_PROD, PROD_SEEDS, "rb_x35_sprt_s{seed}", 0, "warn"),
    Arm("lrfloor", "production", L_PROD, PROD_SEEDS, "rb_x35_lrfloor_s{seed}", 0, "warn"),
    Arm("toy_sprt", "toy", L_TOY, TOY_SEEDS, "rb_x35t_sprt_s{seed}", 0, "warn"),
    Arm("toy_lrfloor", "toy", L_TOY, TOY_SEEDS, "rb_x35t_lrfloor_s{seed}", 0, "warn"),
)}
#: ARM ALIASES: the ONE table of alternative spellings a launch sheet or an operator may type; every kit subcommand
#: that takes ``--arm`` resolves it through :func:`canonical_arm` (argparse ``type=``), so ``x47`` == ``toy_x47``
#: everywhere (``describe``, ``validate-run``, ``stage-check``, ``pool-check``, ``pool-seed-check``).
ARM_ALIASES: Dict[str, str] = {"x47": "toy_x47"}


def canonical_arm(name: str) -> str:
    """The kit arm a typed name stands for (an alias resolves; every other string passes through for the caller's
    own refusal)."""
    return ARM_ALIASES.get(name, name)


#: The G-E READERS (``main.x35.ge``): the kit seed is the TARGET's seed; the run is ``rb_x35_ge_<target tag>_s<seed>``
#: (the tag after ``rb_x35_``, or after ``rb_`` for a target named outside X35's prefix: ``rb_x60t_s{seed}`` ->
#: ``rb_x35_ge_x60t_s{seed}``).
def _reader_run(target_run: str) -> str:
    tag = target_run[len("rb_x35_"):] if target_run.startswith("rb_x35_") else target_run[len("rb_"):]
    return "rb_x35_ge_" + tag


ARMS.update({r: Arm(r, ARMS[t].side, _GE.L_READER, _GE.target_seeds(r), _reader_run(ARMS[t].run), _GE.READER_PHASE,
                    "warn")
             for r, t in _GE.READER_ARMS.items()})
#: R0, the exploitability curve (``main.x35.r0``, AM-R0): the kit seed is the training seed.
ARMS.update({r: Arm(r, side, _R0.L_R0, _R0.R0_SEEDS[r], "rb_x35t_r0_s{seed}" if side == "toy" else "rb_x35_r0_s{seed}",
                    _R0.R0_PHASE, "warn") for r, side in _R0.R0_ARMS.items()})
#: X52, the practice ceiling (``main.x35.x52``, AM-X52): a single-phase production fork, C0's argv at +5M + its lever.
ARMS.update({r: Arm(r, side, _X52.L_X52, _X52.X52_SEEDS, "rb_x35_x52prac_s{seed}", 0, "warn")
             for r, side in _X52.X52_ARMS.items()})
#: X71, the exploitability probe's responders (``main.x35.x71``, X71 PREREG §3): the kit seed is the training seed.
ARMS.update({r: Arm(r, "production", _X71.L_RESP, _X71.SEEDS, _X71.run_format(r), _X71.X71_PHASE, "warn")
             for r in _X71.X71_ARMS})
#: X35-A3′ (``main.x35.a3p``, A3 PREREG §15): the main fork (a single-phase production fork at its own seeds) and the
#: decider's six responders (the kit seed is the TRAINING seed, 7113 only; the arm names the target).
ARMS[_A3P.FORK_ARM] = Arm(_A3P.FORK_ARM, "production", _A3P.L_FORK, _A3P.FORK_SEEDS, _A3P.FORK_RUN, 0, "warn")
ARMS.update({r: Arm(r, "production", _A3P.L_RESP, _A3P.RESP_SEEDS, _A3P.run_format(r), _A3P.RESP_PHASE, "warn")
             for r in _A3P.RESPONDER_ARMS})
#: The arms that fork ONE target final (``describe``'s parent is the target's run, never P*'s).
TARGET_PHASES = (_GE.READER_PHASE, _X71.X71_PHASE, _A3P.RESP_PHASE)
assert all(v in ARMS for v in ARM_ALIASES.values()) and not set(ARM_ALIASES) & set(ARMS)
#: Batch 1 + X47, in GPU order: AM-9 (orchestrator, 2026-10-20; it moved the toy block ahead of production, which waits
#: for the FP32_ALT build), stage by stage in ``main.x35.batch.STAGES``: T1 toy C0 + X47 (C2's interleave, toy A1 out) ->
#: T1b X47 look 2 with toy C0 s3604-s3605 (AM-4: X47 look 1 CONTINUE) -> P1 the A1 / C0 ABBA (s3501-s3503) -> [G1,
#: AM-2] -> P2 C0 s3504-s3505 -> P3 A1 s3504-s3505 (A1 look 1 CONTINUE) -> P4 D1 (G1 PASS) -> T2 toy A1 (AM-3:
#: production's FINAL class); A2 / toy A2 DROPPED (AM-RP-c, 2026-10-20: ``batch.DROPPED``). The conditional stages launch only when ``batch.stage_status`` says ALLOWED
#: (``launch_x35.sh`` pre-check 9), and no production fork before its FP32_ALT commit is named (AM-8).
BATCH1: Tuple[Tuple[str, int], ...] = tuple(f for _, forks in BATCH_STAGES for f in forks)
#: Batch 2 (F-AS-8), ``batch.BATCH2_STAGES`` flattened: SPRT and LR-F at each side's pin, look 1 then look 2.
BATCH2: Tuple[Tuple[str, int], ...] = tuple(f for _, forks in _B.BATCH2_STAGES for f in forks)


class KitError(ValueError):
    """A precondition of the kit does not hold (named; the launch script HOLDs on it)."""


def _arm(name: str, seed: int) -> Arm:
    name = canonical_arm(name)
    if name not in ARMS:
        raise KitError(f"arm {name!r} is not one of {sorted(ARMS)}")
    a = ARMS[name]
    if seed not in a.seeds:
        raise KitError(f"seed {seed} is not registered for {name} ({list(a.seeds)})")
    return a


def archive_spec(call: Mapping[str, Any]) -> str:
    """A1's ``--stable-opponents`` value: N_8 … N_1 as explicit ``<zip>:<label>`` (§5.6.3: 8 unique labels)."""
    arch = sorted(call["archive"], key=lambda e: -int(e["k"]))
    return ",".join(f"{e['path']}:{e['label']}" for e in arch)


def run_name(arm: str, seed: int) -> str:
    return _arm(arm, seed).run.format(seed=seed)


def start_node(arm: str, call: Mapping[str, Any]) -> Dict[str, Any]:
    """The node ``arm`` forks: ``{label, path, step, sha256}``. The call record's P* for every arm but those with a
    registered start node (:data:`START_NODES`: X63-C's X26 @380M), whose file is resolved in P*'s run directory and
    must be the registered run's."""
    node = START_NODES.get(canonical_arm(arm))
    if node is None:
        p = call["pstar"]
        return {"label": p.get("label"), "path": str(p["path"]), "step": int(p["step"]), "sha256": p.get("sha256")}
    run_dir = _run_dir_of(str(call["pstar"]["path"]))
    if Path(run_dir).name != node["run"]:
        raise KitError(f"arm {arm} forks {node['run']} @{node['step']:,}, but the call record's P* is in "
                       f"{Path(run_dir).name}, not {node['run']}")
    return {"label": node["label"], "path": str(Path(run_dir) / "checkpoints" / node["file"]), "step": node["step"],
            "sha256": node["sha256"]}


def verify_start_node(arm: str, call: Mapping[str, Any]) -> None:
    """A registered start node (:data:`START_NODES`) whose file exists must still hash to its registered sha256."""
    if canonical_arm(arm) not in START_NODES:
        return
    s = start_node(arm, call)
    if os.path.exists(s["path"]):
        got = sha256_file(s["path"])
        if got != s["sha256"]:
            raise KitError(f"arm {arm}'s start node {s['path']} has sha256 {got[:12]}, not the registered "
                           f"{s['sha256'][:12]} (START_NODES): the file moved")


def build_argv(arm: str, seed: int, call: Mapping[str, Any], phase1: Optional[Mapping[str, Any]] = None,
               target: Optional[Mapping[str, Any]] = None, *, plan: bool = False) -> List[str]:
    """The trainer argv (the launcher's own flags excluded) of one arm × seed. A G-E reader needs its ``target``
    (:func:`reader_target`). ``plan`` lets a phase-2 arm take the planner's PLACEHOLDER record
    (:func:`phase1_placeholder_record`) and a reader a PLACEHOLDER target (``ge.placeholder_target``), which are
    otherwise refused: an argv built from either is never a launch."""
    a = _arm(arm, seed)
    if call.get("side") != a.side:
        raise KitError(f"arm {arm} reads the {a.side} call record, got side {call.get('side')!r}")
    if a.phase == _GE.READER_PHASE:
        if target is None:
            raise KitError(f"arm {arm} is a G-E reader: it needs its target final (reader_target)")
        if target.get("placeholder") and not plan:
            raise KitError(f"arm {arm}: a PLACEHOLDER target is for planning only, never a launch argv")
        return _GE.build_reader_argv(arm, seed, target, behaviour=a.behaviour, ckpt_every=CKPT_EVERY)
    if a.phase == _R0.R0_PHASE:
        return _R0.build_r0_argv(arm, seed, call, run_name=run_name(arm, seed), behaviour=a.behaviour,
                                 ckpt_every=CKPT_EVERY, extras=TOY_EXTRAS if a.side == "toy" else ())
    if a.phase == _X71.X71_PHASE:
        if target is None:
            raise KitError(f"arm {arm} is an X71 responder: it needs its target final (x71_target)")
        try:
            return _X71.build_x71_argv(a.name, seed, target, run_name=run_name(arm, seed), behaviour=a.behaviour,
                                       ckpt_every=CKPT_EVERY, plan=plan)
        except _X71.X71Error as exc:
            raise KitError(str(exc)) from exc
    if a.phase == _A3P.RESP_PHASE:
        if target is None:
            raise KitError(f"arm {arm} is an A3′ responder: it needs its target final (a3p_target)")
        try:
            return _A3P.build_responder_argv(a.name, seed, target, run_name=run_name(arm, seed),
                                             behaviour=a.behaviour, ckpt_every=CKPT_EVERY, plan=plan)
        except _A3P.A3PError as exc:
            raise KitError(str(exc)) from exc
    p = call["pstar"]
    s = start_node(arm, call)
    start, step = str(s["path"]), int(s["step"])
    head = ["--model", start]
    lever: List[str] = []
    if arm == "a3_mx":
        head += ["--exploiter", start, "--no-self-play"]
    elif arm == "a6_lx":
        prefix = str(p.get("label") or "x26_pstar")
        lever = ["--stable-opponents", f"{start}:{prefix}," + archive_spec(call),
                 "--stable-opponent-selfplay-share", "1.0", "--stable-opponent-pfsp"]
    elif arm in ("a1", "toy_a1"):
        lever = ["--stable-opponents", archive_spec(call), "--stable-opponent-selfplay-share", "0.5"]
    elif arm in ("a2", "toy_a2"):
        lever = ["--pfsp-scale", "2.5", "--n-sentinels", "10"]
    elif arm == "d1":
        lever = list(D1_LEVER)
    elif arm == "d3":
        lever = list(D3_LEVER)
    elif arm == "n1p":
        lever = list(N1P_LEVER)
    elif arm == "x63u":
        lever = list(X63U_LEVER)
    elif arm == "x60t":
        lever = list(X60T_LEVER)
    elif arm == "toy_x47":
        lever = list(X47_LEVER)
    elif arm == "x48":
        lever = list(X48_LEVER)
    elif arm == "x67":
        lever = list(X67_LEVER)
    elif arm == "ce3d_swap":
        lever = list(CE3D_SWAP_LEVER)
    elif arm == "x70":
        lever = list(X70_LEVER)
    elif arm == _A3P.FORK_ARM:
        try:
            lever = _A3P.fork_lever(call)
        except _A3P.A3PError as exc:
            raise KitError(f"arm {arm}: {exc}") from exc
    elif arm == "toy_n4ffn":
        lever = list(N4_LEVER)
    elif arm in ("sprt", "toy_sprt"):
        lever = list(SPRT_LEVER)
    elif arm in ("lrfloor", "toy_lrfloor"):
        lever = list(LRF_LEVER[a.side])
    elif arm in _X52.X52_ARMS:
        try:
            lever = _X52.lever()
        except _X52.X52Error as exc:
            raise KitError(f"arm {arm}: {exc}") from exc
    elif a.phase == 2:
        if phase1 is None:
            raise KitError(f"arm {arm} is phase 2: it needs the {a.phase1_of} phase-1 record")
        if phase1.get("placeholder") and not plan:
            raise KitError(f"arm {arm}: a PLACEHOLDER phase-1 record is for planning only, never a launch argv")
        if phase1.get("arm") != a.phase1_of or phase1.get("pstar_sha256") != p["sha256"]:
            raise KitError(f"the phase-1 record is for {phase1.get('arm')} from P* "
                           f"{str(phase1.get('pstar_sha256'))[:12]}, not {a.phase1_of} from {str(p['sha256'])[:12]}")
        lever = ["--stable-opponents", ",".join(f"{e['path']}:{e['label']}" for e in phase1["exploiters"]),
                 "--stable-opponent-selfplay-share", "0.4", "--stable-opponent-pfsp"]
    out = head + ["--behaviour-check", a.behaviour, "--steps", str(step + a.length),
                  "--checkpoint-every-steps", CKPT_EVERY]
    if a.side == "toy":
        out += TOY_EXTRAS
    return out + ["--device", "cuda"] + lever + ["--seed", str(seed), "--run-name", run_name(arm, seed)]


def _run_dir_of(path: str) -> str:
    p = Path(path)
    return str(p.parent.parent if p.parent.name == "checkpoints" else p.parent)


def parent_run_dir(call: Mapping[str, Any], arm: Optional[str] = None) -> str:
    """The run the fork's dry-run must name: the start node's run directory (P*'s unless ``arm`` registers its own)."""
    return _run_dir_of(str(start_node(arm, call)["path"]) if arm else str(call["pstar"]["path"]))


def reader_target(arm: str, seed: int, call: Mapping[str, Any], *, models_dir: Optional[str] = None,
                  standin: Optional[str] = None) -> Dict[str, Any]:
    """A G-E reader's target: the target arm's FINISHED ``final_model.zip`` under ``models_dir`` (at least P*'s step
    + the arm's length, from the call record), or -- VALIDATION ONLY -- a ``standin`` model file (its own step)."""
    a = _arm(arm, seed)
    if a.phase != _GE.READER_PHASE:
        raise KitError(f"arm {arm} is not a G-E reader")
    if standin:
        return _GE.standin_target(standin, _final_step(standin))
    t = ARMS[_GE.READER_ARMS[arm]]
    try:
        return _GE.target_final(arm, seed, models_dir or "", min_step=int(call["pstar"]["step"]) + t.length)
    except _GE.ReaderError as exc:
        raise KitError(str(exc)) from exc


def x71_target(arm: str, seed: int, call: Mapping[str, Any], *, models_dir: Optional[str] = None,
               plan: bool = False) -> Dict[str, Any]:
    """An X71 responder's target (``main.x35.x71.target``): the registered final under ``models_dir``, judged in
    full; with ``plan``, X70's not-yet-existing final is its DECLARED PLACEHOLDER (never a launch value)."""
    a = _arm(arm, seed)
    if a.phase != _X71.X71_PHASE:
        raise KitError(f"arm {arm} is not an X71 responder")
    try:
        return _X71.target(a.name, models_dir or "", plan=plan,
                           floor=int(call["pstar"]["step"]) + ARMS[_X71.target_arm(a.name)].length)
    except _X71.X71Error as exc:
        raise KitError(str(exc)) from exc


def a3p_target(arm: str, seed: int, call: Mapping[str, Any], *, models_dir: Optional[str] = None,
               plan: bool = False) -> Dict[str, Any]:
    """An A3′ responder's target (``main.x35.a3p.target``): the registered final under ``models_dir``, judged in
    full; with ``plan``, an A3′ final that does not exist yet is its DECLARED PLACEHOLDER (never a launch value)."""
    a = _arm(arm, seed)
    if a.phase != _A3P.RESP_PHASE:
        raise KitError(f"arm {arm} is not an A3′ responder")
    try:
        return _A3P.target(a.name, models_dir or "", plan=plan, floor=int(call["pstar"]["step"]) + _A3P.L_FORK)
    except _A3P.A3PError as exc:
        raise KitError(str(exc)) from exc


def describe(arm: str, seed: int, call: Mapping[str, Any], phase1: Optional[Mapping[str, Any]] = None,
             target: Optional[Mapping[str, Any]] = None, *, plan: bool = False) -> Dict[str, Any]:
    a = _arm(arm, seed)
    argv = build_argv(arm, seed, call, phase1, target, plan=plan)
    verify_start_node(arm, call)
    parent = _run_dir_of(str(target["path"])) if a.phase in TARGET_PHASES and target else parent_run_dir(call, arm)
    return {"arm": a.name, "seed": seed, "side": a.side, "phase": a.phase, "run_name": run_name(arm, seed),
            "parent_run_dir": parent, "delta_steps": a.length, "delta_text": f"+{a.length:,} steps",
            "behaviour": a.behaviour, "k9b_ceilings": dict(K9B_TOY_CEILINGS) if a.side == "toy" else None,
            "target": dict(target) if target else None,
            "argv": argv, "argv_shell": " ".join(shlex.quote(x) for x in argv)}


# ------------------------------------------------------------------------------------------- the phase-1 record
def _final_step(zip_path: str) -> int:
    from agents.training.fixed_opponent_pool import resolve_model_ref

    try:
        r = resolve_model_ref(zip_path, warn=False)
    except (FileNotFoundError, ValueError) as exc:
        raise KitError(f"{zip_path}: does not resolve as a model ({exc})") from exc
    if r.num_timesteps is None:
        raise KitError(f"{zip_path}: no recorded step")
    return int(r.num_timesteps)


def _phase1_expected(arm: str, call: Mapping[str, Any], models_dir: str) -> List[Dict[str, Any]]:
    """The exploiters a phase-1 arm REGISTERS, one per registered seed: its run, the label the record and the banner
    carry, the path its FINAL lands at (``<models_dir>/<run>/final_model.zip``) and the step floor (P* + the arm's
    length). ``phase1_record`` writes them, ``verify_phase1`` and the planner's placeholders are judged against them."""
    a, p = ARMS[arm], call["pstar"]
    out = []
    for s in a.seeds:
        rn = run_name(arm, s)
        out.append({"run": rn, "label": rn.replace("rb_x35_", ""), "seed": s,
                    "path": str(Path(models_dir) / rn / "final_model.zip"), "step": int(p["step"]) + a.length})
    return out


def phase1_record(arm: str, call: Mapping[str, Any], models_dir: str, out: str,
                  now: Optional[dt.datetime] = None) -> Dict[str, Any]:
    """Freeze the three exploiter finals of a phase-1 arm (``a3_mx`` / ``a6_lx``); write-once."""
    a = ARMS.get(arm)
    if a is None or a.phase != 1:
        raise KitError(f"{arm!r} is not a phase-1 arm ({[n for n, x in ARMS.items() if x.phase == 1]})")
    if os.path.exists(out):
        raise KitError(f"{out} exists: a phase-1 record is written ONCE")
    p = call["pstar"]
    want = int(p["step"]) + a.length
    ex: List[Dict[str, Any]] = []
    finals = [(e["run"], Path(e["path"])) for e in _phase1_expected(arm, call, models_dir)]
    for rn, z in finals:
        if not z.is_file():
            raise KitError(f"{rn}: no final_model.zip (an interrupted or running exploiter is not a phase-1 final)")
    for rn, z in finals:
        step = _final_step(str(z))
        if step < want:
            raise KitError(f"{rn}: final at {step:,} < the registered {want:,} (P* + {a.length:,})")
        ex.append({"label": rn.replace("rb_x35_", ""), "run": rn, "path": str(z.resolve()), "step": step,
                   "sha256": sha256_file(z)})
    t = now or dt.datetime.now(dt.timezone.utc)
    doc = {"schema": PHASE1_SCHEMA, "arm": arm, "pstar_sha256": p["sha256"], "pstar_step": int(p["step"]),
           "written_at": t.isoformat(), "exploiters": ex}
    Path(out).parent.mkdir(parents=True, exist_ok=True)
    Path(out).write_text(json.dumps(doc, indent=1, sort_keys=True) + "\n")
    return doc


def phase1_record_path(stage: str, phase2_arm: str) -> str:
    """Where a phase-2 arm reads its phase-1 record: ``<stage>/phase1_<arm>.json`` (``launch_x35.sh``'s default)."""
    return os.path.join(stage, f"phase1_{canonical_arm(phase2_arm)}.json")


def side_pin(stage: str, side: str) -> str:
    """The side's registered pin (``x35_pin_batch1_<side>.txt`` in the stage folder), the one every phase-1 exploiter
    must have trained at."""
    rec = _B.read_pin_file(_B.pin_path(stage, side), side)
    if rec is None:
        raise KitError(f"no {os.path.basename(_B.pin_path(stage, side))} in {stage}: the {side} pin the exploiters "
                       "must have trained at is not recorded")
    return str(rec["sha"])


def phase1_shape_problems(doc: Mapping[str, Any], arm: str, call: Mapping[str, Any], models_dir: str,
                          *, placeholder: bool = False) -> List[str]:
    """The problems with a phase-1 record's SHAPE, which touch no run and no checkpoint: its schema and arm, P*, and
    exactly the registered exploiters (run, label, final path, step floor, a sha256 field). The planner's
    PLACEHOLDER record is judged by this alone (``placeholder``: its sha256 is the declared marker, not a hash);
    :func:`verify_phase1` judges a real record by this and then by the runs."""
    a, p = ARMS[arm], call["pstar"]
    probs: List[str] = []
    if doc.get("schema") != PHASE1_SCHEMA:
        probs.append(f"schema {doc.get('schema')!r} != {PHASE1_SCHEMA}")
    if doc.get("arm") != arm:
        probs.append(f"the record is for arm {doc.get('arm')!r}, not {arm}")
    if doc.get("pstar_sha256") != p["sha256"] or doc.get("pstar_step") != int(p["step"]):
        probs.append(f"the record is from P* {str(doc.get('pstar_sha256'))[:12]} @{doc.get('pstar_step')}, not the "
                     f"call record's {str(p['sha256'])[:12]} @{int(p['step'])}")
    ex = doc.get("exploiters")
    want = _phase1_expected(arm, call, models_dir)
    if not isinstance(ex, list) or not all(isinstance(e, dict) for e in ex):
        return probs + ["the record's exploiters are not a list of entries"]
    if [e.get("run") for e in ex] != [w["run"] for w in want]:
        return probs + [f"the record names {[e.get('run') for e in ex]}, not the {len(want)} registered exploiters "
                        f"{[w['run'] for w in want]}"]
    for e, w in zip(ex, want):
        if e.get("label") != w["label"]:
            probs.append(f"{w['run']}: label {e.get('label')!r} != {w['label']!r}")
        if os.path.realpath(str(e.get("path"))) != os.path.realpath(w["path"]):
            probs.append(f"{w['run']}: path {e.get('path')} is not its final {w['path']}")
        step = e.get("step")
        if not isinstance(step, int) or isinstance(step, bool) or step < w["step"]:
            probs.append(f"{w['run']}: step {step!r} < the registered {w['step']:,} (P* + {a.length:,})")
        sha = e.get("sha256")
        if placeholder:
            if sha != PHASE1_PLACEHOLDER_SHA:
                probs.append(f"{w['run']}: a placeholder carries the declared sha256 marker, not {sha!r}")
        elif not (isinstance(sha, str) and re.fullmatch(r"[0-9a-f]{64}", sha)):
            probs.append(f"{w['run']}: sha256 {sha!r} is not a sha256")
    return probs


def phase1_placeholder_record(arm: str, call: Mapping[str, Any], models_dir: str) -> Dict[str, Any]:
    """The record phase 1 WILL write, with every value known before it runs filled in (P*, the three runs, labels and
    final paths, the step floor) and the two that only a finished run has (the final's sha256 and its exact step)
    DECLARED as placeholders. For ``plan`` only: :func:`build_argv` refuses it unless ``plan`` is set."""
    p = call["pstar"]
    return {"schema": PHASE1_SCHEMA, "arm": arm, "pstar_sha256": p["sha256"], "pstar_step": int(p["step"]),
            "placeholder": True,
            "exploiters": [{"label": w["label"], "run": w["run"], "path": w["path"], "step": w["step"],
                            "sha256": PHASE1_PLACEHOLDER_SHA} for w in _phase1_expected(arm, call, models_dir)]}


def _trainer_argv(command: str) -> Tuple[List[str], Optional[str]]:
    """``(the trainer argv, the --pin-commit)`` of a run's recorded launcher command: the script path dropped and
    the two flags the kit's launch adds (``--restart-interval-hours N --pin-commit SHA``) taken out."""
    toks = shlex.split(command)[1:]
    out: List[str] = []
    pin: Optional[str] = None
    i = 0
    while i < len(toks):
        if toks[i] == "--restart-interval-hours" and i + 1 < len(toks):
            i += 2
        elif toks[i] == "--pin-commit" and i + 1 < len(toks):
            pin = toks[i + 1]
            i += 2
        else:
            out.append(toks[i])
            i += 1
    return out, pin


def _exploiter_run_problems(arm: str, w: Mapping[str, Any], e: Mapping[str, Any], call: Mapping[str, Any],
                            models_dir: str, pin: str, warns: Optional[List[str]] = None) -> List[str]:
    """What the RUN behind one recorded exploiter must show (``w`` = :func:`_phase1_expected`'s row): the final is
    the registered file with the recorded hash and step; the run's RECORDED lineage is an exploiter fork of P*; every
    pin the run recorded is the side's; its recorded command is the kit's argv for this seed. Its dose is
    compared with C0's. The dose is REPORT-ONLY: the A3 PREREG registers a dose bound for the phase-2 forks (§9),
    not for the phase-1 exploiters, so a dose off the reference goes to ``warns``, never to the problems (the argv
    check already catches a wrongly launched exploiter). Each read goes through ``main.lineage`` /
    ``main.sidecar_audit`` / ``main.dose``."""
    from agents.training.lineage import read_original_command
    from main import dose as _dose
    from main import lineage as _lin
    from main import sidecar_audit as _audit

    run, p = w["run"], call["pstar"]
    warns = warns if warns is not None else []
    rd = str(Path(models_dir) / run)
    z = Path(str(e["path"]))
    probs: List[str] = []
    if not z.is_file():
        probs.append(f"{run}: its final_model.zip is missing")
    else:
        if sha256_file(z) != e["sha256"]:
            probs.append(f"{run}: its final_model.zip sha256 changed since the record")
        try:
            got = _final_step(str(z))
        except KitError as exc:
            probs.append(str(exc))
        else:
            if got != e["step"]:
                probs.append(f"{run}: the final's own step {got:,} != the record's {e['step']:,}")
    row = _lin.read_run(rd)
    if row["error"]:
        return probs + [f"{run}: {rd}: {row['error']}"]
    if not row["recorded"] or row["derived"]:
        probs.append(f"{run}: its lineage is not a RECORDED block (derived or absent: a guess, not provenance)")
    if row["role"] != "exploiter":
        probs.append(f"{run}: lineage role {row['role']!r}, not 'exploiter'")
    fp, tgt = row.get("fork_parent") or {}, row.get("exploiter_target") or {}
    pstar = os.path.realpath(str(p["path"]))
    if fp.get("sha256") != p["sha256"] or os.path.realpath(str(fp.get("resolved_file") or fp.get("path"))) != pstar:
        probs.append(f"{run}: its fork parent is {fp.get('path')} ({str(fp.get('sha256'))[:12]}), not P* {p['path']}")
    if row.get("fork_step") != int(p["step"]):
        probs.append(f"{run}: fork step {row.get('fork_step')} != P*'s {int(p['step'])}")
    if os.path.realpath(str(tgt.get("resolved_file") or tgt.get("path"))) != pstar:
        probs.append(f"{run}: its exploiter target is {tgt.get('path')}, not P* {p['path']}")
    probs += [f"{run}: lineage link: {c}" for c in row["checks"]]
    if not isinstance(row["num_timesteps"], int) or row["num_timesteps"] < w["step"]:
        probs.append(f"{run}: the run's own step {row['num_timesteps']} < the registered {w['step']:,}")
    aud = _audit.audit_run(rd)
    hashes = [str(h) for h in [aud["git_hash"], *[x.get("git_hash") for x in aud["pin_history"] if isinstance(x, dict)]]
              if h]
    if not hashes:
        probs.append(f"{run}: no recorded pin (metadata.json without git_hash / pin_history)")
    bad = sorted({h[:12] for h in hashes if not _B.same_sha(h, pin)})
    if bad:
        probs.append(f"{run}: recorded pin(s) {bad} != the side pin {pin[:12]}")
    if aud["n_unexplained"]:
        probs.append(f"{run}: {aud['n_unexplained']} checkpoint sidecar(s) name a commit its pin history does not")
    cmd = read_original_command(rd)
    if cmd is None:
        probs.append(f"{run}: no recorded original_command")
    else:
        argv, cmd_pin = _trainer_argv(cmd)
        want = build_argv(arm, int(w["seed"]), call)
        if cmd_pin is None or not _B.same_sha(cmd_pin, pin):
            probs.append(f"{run}: launched with --pin-commit {cmd_pin}, not the side pin {pin[:12]}")
        if argv != want:
            diff = next((i for i, (x, y) in enumerate(zip(argv, want)) if x != y), min(len(argv), len(want)))
            probs.append(f"{run}: its recorded command is not the kit's argv for {arm} s{w['seed']}: token {diff} is "
                         f"{(argv[diff:diff + 1] or ['<end>'])[0]!r}, the kit's {(want[diff:diff + 1] or ['<end>'])[0]!r}")
    ref = PHASE1_DOSE.get(arm)
    if ref is None:
        warns.append(f"{run}: no registered dose reference for arm {arm} (PHASE1_DOSE): its dose is not compared")
    else:
        d = _dose.read_run(rd)
        if d["error"] or d["dose_rate"] is None:
            warns.append(f"{run}: its dose is unreadable ({d['error']})")
        elif abs(d["dose_rate"] / ref[0] - 1.0) > ref[1]:
            warns.append(f"{run}: dose rate {d['dose_rate']:.3e} ({d['dose_rate'] / ref[0]:.2f}x) is outside the "
                         f"reference {ref[0]:.3e} +/- {ref[1]:.0%} (read from {d['source']})")
    return probs


def verify_phase1(path: str, *, call: Mapping[str, Any], models_dir: str, pin: str,
                  warns: Optional[List[str]] = None) -> List[str]:
    """Every problem with a phase-1 record (empty = it is the REGISTERED phase 1). Not "do three files hash": the
    record must name exactly the registered exploiters of its arm (:func:`phase1_shape_problems`), and each must be a
    trained exploiter of P* as registered (:func:`_exploiter_run_problems`: the final's hash and step, the run's
    recorded lineage, pin and argv; its dose is reported, not judged). A placeholder record never verifies. ``warns``,
    when given, receives the report-only lines (a dose off C0's reference)."""
    try:
        doc = json.loads(Path(path).read_text())
    except (OSError, ValueError) as exc:
        return [f"{path}: unreadable ({exc})"]
    arm = doc.get("arm") if isinstance(doc, dict) else None
    if not isinstance(arm, str) or arm not in ARMS or ARMS[arm].phase != 1:
        return [f"{path}: arm {arm!r} is not a phase-1 arm ({[n for n, x in ARMS.items() if x.phase == 1]})"]
    if doc.get("placeholder"):
        return [f"{path}: a PLACEHOLDER record is for planning only, never a phase-1 record"]
    probs = phase1_shape_problems(doc, arm, call, models_dir)
    if probs:
        return probs
    for w, e in zip(_phase1_expected(arm, call, models_dir), doc["exploiters"]):
        probs += _exploiter_run_problems(arm, w, e, call, models_dir, pin, warns)
    return probs


def describe_for_plan(arm: str, seed: int, call: Mapping[str, Any], *, stage: str, models_dir: str,
                      target: Optional[Mapping[str, Any]] = None) -> Dict[str, Any]:
    """``describe`` as ``arm_chain plan`` asks it, offline, before the arm can launch. A phase-2 arm needs its phase-1
    record, and BEFORE phase 1 has run there is none, so:

    * no record, and phase 1 not finished (some exploiter has no final): the argv is built from the PLACEHOLDER record
      (:func:`phase1_placeholder_record`: every value known now filled in, the finals' hashes declared), judged for
      SHAPE only, and the result says so (``phase1.mode`` ``PLACEHOLDER``);
    * the three finals exist and there is no record: the phase boundary has passed and the record is the step it is
      waiting for, so the plan is REFUSED;
    * a record: it is judged in full by :func:`verify_phase1`, exactly as the launch judges it; a problem refuses the
      plan, none gives the argv the launch will run (``phase1.mode`` ``RECORD``).

    A READER (X35-A3's ``ge_a3`` before the A3 forks have run) is planned the same way: with no ``target`` given, its
    target's FINISHED final is read as the launch reads it (:func:`reader_target`; a short or unreadable final refuses
    the plan), and a target with NO ``final_model.zip`` yet gives the argv built on the declared PLACEHOLDER target
    (``ge.placeholder_target``: the registered run and path, the step the arm's registered floor), judged for SHAPE
    only; the result says so (``phase1.mode`` ``TARGET-PLACEHOLDER``, the arm chain's plan note).

    An X71 responder (``main.x35.x71``) follows the same pattern: with no ``target`` given it is
    ``x71_target(..., plan=True)`` -- the registered final judged in full, or, for X70's while it has no final, its
    DECLARED PLACEHOLDER, judged for shape only (``phase1.mode`` ``TARGET-PLACEHOLDER``).

    An A3′ responder (``main.x35.a3p``) likewise: ``a3p_target(..., plan=True)`` -- a banked C0 final or a finished
    A3′ fork judged in full, or an A3′ fork that has no final yet as its DECLARED PLACEHOLDER.

    Any other arm is ``describe`` unchanged. Never a launch path: ``launch_x35.sh`` passes the real record."""
    a = _arm(arm, seed)
    if a.phase == _A3P.RESP_PHASE:
        if target is None:
            target = a3p_target(arm, seed, call, models_dir=models_dir, plan=True)
        doc = describe(arm, seed, call, None, target, plan=True)
        if target.get("placeholder"):
            doc["phase1"] = {"mode": _A3P.PLACEHOLDER_MODE,
                             "note": f"the target {target['run']} has no final yet: its path is the registered one "
                                     "and its step the floor, judged for shape only; the kit judges the real final "
                                     "in full at the launch (A3 PREREG §15.8 item 2, §15.9)"}
        return doc
    if a.phase == _X71.X71_PHASE:
        if target is None:
            target = x71_target(arm, seed, call, models_dir=models_dir, plan=True)
        doc = describe(arm, seed, call, None, target, plan=True)
        if target.get("placeholder"):
            doc["phase1"] = {"mode": _X71.PLACEHOLDER_MODE,
                             "note": f"the target {target['run']} has no final yet: its path is the registered one "
                                     "and its step the floor, judged for shape only; the kit judges the real final "
                                     "in full at the launch (X71 PREREG G5)"}
        return doc
    if a.phase == _GE.READER_PHASE:
        if target is None:
            t_arm = ARMS[_GE.READER_ARMS[a.name]]
            if os.path.isfile(os.path.join(models_dir, run_name(t_arm.name, seed), "final_model.zip")):
                target = reader_target(arm, seed, call, models_dir=models_dir)
            else:
                target = _GE.placeholder_target(a.name, seed, models_dir, int(call["pstar"]["step"]) + t_arm.length)
        doc = describe(arm, seed, call, None, target, plan=True)
        if target.get("placeholder"):
            doc["phase1"] = {"mode": _GE.TARGET_PLACEHOLDER_MODE,
                             "note": f"the target {target['run']} has no final yet: its path is the registered one "
                                     "and its step the arm's floor, judged for shape only; the kit judges the real "
                                     "final in full at the launch"}
        return doc
    if a.phase != 2:
        return describe(arm, seed, call, None, target)
    rec = phase1_record_path(stage, a.name)
    if os.path.exists(rec):
        probs = verify_phase1(rec, call=call, models_dir=models_dir, pin=side_pin(stage, a.side))
        if probs:
            more = f" (+{len(probs) - 1} more)" if len(probs) > 1 else ""
            raise KitError(f"arm {arm}: the phase-1 record does not verify: {probs[0]}{more} (kit verify-phase1 {rec})")
        doc = describe(arm, seed, call, _load(rec), target)
        doc["phase1"] = {"mode": "RECORD", "file": rec}
        return doc
    done = [w["run"] for w in _phase1_expected(str(a.phase1_of), call, models_dir) if os.path.isfile(w["path"])]
    if len(done) == len(ARMS[str(a.phase1_of)].seeds):
        raise KitError(f"arm {arm}: phase 1 ({a.phase1_of}) has finished and its record is NOT written: phase1-record, "
                       f"verify-phase1, ship it ({rec})")
    ph = phase1_placeholder_record(str(a.phase1_of), call, models_dir)
    probs = phase1_shape_problems(ph, str(a.phase1_of), call, models_dir, placeholder=True)
    if probs:
        raise KitError(f"arm {arm}: the phase-1 placeholder record is malformed: {probs[0]}")
    doc = describe(arm, seed, call, ph, target, plan=True)
    doc["phase1"] = {"mode": "PLACEHOLDER", "finals_present": done,
                     "note": "the exploiter finals do not exist yet: their paths are the registered ones, judged for "
                             "shape only; the phase boundary judges the record in full (verify-phase1)"}
    return doc


# ------------------------------------------------------------------------------ validating one argv's transcripts
_DRY_K9B = re.compile(r"^\s+K9\(b\) check\s*: (\w+)", re.M)
_CHK_K9B = re.compile(r"^\s+K9\(b\) behaviour check\s*: (\w+)", re.M)
_DRY_GROW = re.compile(r"^\s+grow\s+: DECLARED (.+?) \(parent", re.M)
_CHK_GROW = re.compile(r"^\s+declared growth \(--grow\)\s*: (.+?)\s+\(parent", re.M)
_DRY_GIB = re.compile(r"([0-9.]+) GiB REQUIRED")
_HUMAN_DATA = re.compile(r"^\s+human data\s+: (.+)$", re.M)


def check_validation(d: Mapping[str, Any], dryrun: str, checkargs: str, rc_checkargs: int,
                     rc_dryrun: int) -> Tuple[bool, str]:
    """``validate_batch1.sh``'s verdict on ONE argv: ``(ok, one line)``. ``d`` is :func:`describe`'s record. PASS iff
    both tools exited 0, the dry run says "would launch" as a FORK of the start node's run with the arm's +steps and
    the arm's K9(b) mode, ``checkargs`` prints the same mode, the trainer's own arch check passed, and the DECLARED
    growth line is the arm's own (:data:`ARM_GROWTH`: X47's, X48's, N4's; in BOTH tools) and absent for every other arm (the
    always-printed "(child-only: a declared growth's …)" note is not a growth line); a recipe-lever arm's knob prints
    TYPED at its value in BOTH tools (:data:`ARM_TYPED_RECIPE`: X67's one, the CE-3d swap's two, X70's one), and no arm shows
    another arm's typed knob."""
    probs: List[str] = []
    if rc_checkargs != 0:
        probs.append(f"checkargs exit {rc_checkargs}")
    if rc_dryrun != 0:
        probs.append(f"dry-run exit {rc_dryrun}")
    if dryrun.count("this command would launch") != 1:
        probs.append("the dry-run does not say 'would launch' exactly once")
    if f"role        : FORK of {d['parent_run_dir']}" not in dryrun:
        probs.append(f"the dry-run role is not FORK of {d['parent_run_dir']}")
    if d["delta_text"] not in dryrun:
        probs.append(f"the dry-run step arithmetic is not {d['delta_text']}")
    if "✓ fork arch" not in dryrun:
        probs.append("no '✓ fork arch' line (the trainer's own architecture check)")
    for tool, rx, text in (("dry-run", _DRY_K9B, dryrun), ("checkargs", _CHK_K9B, checkargs)):
        m = rx.search(text)
        if m is None or m.group(1) != d["behaviour"]:
            probs.append(f"{tool} K9(b) mode {m.group(1) if m else None!r} != the arm's {d['behaviour']!r}")
    gd, gc = _DRY_GROW.search(dryrun), _CHK_GROW.search(checkargs)
    want = ARM_GROWTH.get(d["arm"])
    if "--grow" in d["argv"] and want is None:
        probs.append(f"{d['arm']}'s argv types --grow but the arm declares no growth (ARM_GROWTH)")
    for tool, g in (("dry-run", gd), ("checkargs", gc)):
        got = g.group(1) if g else None
        if got != want:
            probs.append(f"{tool} declared growth {got!r} != {want!r}")
    typed = ARM_TYPED_RECIPE.get(d["arm"], ())
    typed_value = {k: value for k, value, _flag in typed}
    for knob, flag in sorted({(k, f) for rows in ARM_TYPED_RECIPE.values() for k, _value, f in rows}):   # each knob once
        rx = re.compile(rf"^\s+{re.escape(knob)}\s+(\S+)\s+\(TYPED\)", re.M)
        if knob in typed_value:
            for tool, text in (("dry-run", dryrun), ("checkargs", checkargs)):
                got_typed = [m.group(1) for m in rx.finditer(text)]
                if got_typed != [typed_value[knob]]:
                    probs.append(f"{tool} typed {knob} {got_typed!r} != the arm's lever [{typed_value[knob]!r}]")
            continue
        if flag in d["argv"] and flag not in ARM_TYPED_AT_PRODUCTION.get(d["arm"], ()):
            probs.append(f"{d['arm']}'s argv types {flag} but the arm declares no typed {knob} (ARM_TYPED_RECIPE)")
        if rx.search(checkargs):        # checkargs marks TYPED only what the ARGV typed (the dry run also what it restored)
            probs.append(f"checkargs shows a TYPED {knob}, but {d['arm']} declares none: another arm's transcript")
    hd_want = ARM_HUMAN_DATA.get(d["arm"])
    for tool, text in (("dry-run", dryrun), ("checkargs", checkargs)):
        hd = _HUMAN_DATA.search(text)
        got_hd = hd.group(1).strip() if hd else None
        if hd_want is not None and (got_hd is None or not got_hd.startswith(hd_want)):
            probs.append(f"{tool} human data {got_hd!r} != the arm's clause {hd_want!r}")
        if hd_want is None and got_hd is not None and not got_hd.startswith("off"):
            probs.append(f"{tool} human data {got_hd!r}, but {d['arm']} types no clause")
    if hd_want is not None:
        want_stamp = f"[HUMAN-DATA] lever=teams rowset={ARM_HUMAN_CORPUS[d['arm']]['corpus']} " \
                     f"rows_sha={ARM_HUMAN_CORPUS[d['arm']]['data_sha256']}"
        for tool, text in (("dry-run", dryrun), ("checkargs", checkargs)):
            if want_stamp not in text:
                probs.append(f"{tool} prints no '{want_stamp[:60]}...' stamp")
    gib = _DRY_GIB.search(dryrun)
    if gib is None:
        probs.append("the dry-run printed no REQUIRED GiB")
    line = (f"{d['arm']}_s{d['seed']} checkargs={rc_checkargs} dryrun={rc_dryrun} "
            f"would_launch={dryrun.count('this command would launch')} delta=[{d['delta_text']}] "
            f"gib=[{gib.group(1) if gib else None}] role=[FORK of {d['parent_run_dir']}] k9b=[{d['behaviour']}] "
            f"grow=[{('DECLARED ' + gd.group(1)) if gd else 'none'}] human_data=[{hd_want or 'off'}] "
            + ("typed=[" + ", ".join(f"{k} {value}" for k, value, _flag in typed) + "] " if typed else "")
            + "verdict=" + ("PASS" if not probs else "FAIL " + "; ".join(probs)))
    return not probs, line


# ---------------------------------------------------------------------------------- the post-spawn pool check
#: Arms whose fork does NOT self-play, so nothing is seeded (F16: the main exploiter types --no-self-play).
NO_POOL_ARMS = frozenset({"a3_mx", *_GE.READER_ARMS, *_R0.R0_ARMS, *_X71.X71_ARMS, *_A3P.RESPONDER_ARMS})
POOL_SEED_SCHEMA = 2
_FILTER_RE = re.compile(r"\[step filter <= (\d+): (?:DROPPED (\d+) later snapshot\(s\) at steps \[([0-9, ]*)\]"
                        r"|none later)")
PENDING = "PENDING"


def check_pool_seed(arm: str, run_dir: str, call: Mapping[str, Any], log_text: str,
                    fork_num_timesteps: Optional[int],
                    expected_names: Optional[Sequence[str]] = None) -> Tuple[str, List[str]]:
    """T54's post-spawn check (``--dry-run`` cannot preview it: the seed runs in the child). ``(status, problems)``,
    status PASS / FAIL / PENDING (the record is not written yet). FAIL iff ``pool_seed.json`` is not schema 2, its
    ``fork_step`` is NULL (T54 only WARNS and seeds unfiltered when it cannot read the step: a HOLD here) or differs
    from the start node's ``num_timesteps`` (and its step: the call record's P*, or the arm's registered
    :data:`START_NODES` entry), a seeded snapshot is later than it, or the startup
    line "[step filter <= N: …]" disagrees with the record (or says the filter is OFF), or -- POOL, 2026-10-19 --
    the seeded names differ from ``expected_names`` (the side's recorded set, ``batch.POOL_FILE``)."""
    from agents.training.pool_seed import SEED_RECORD_FILE, pool_dir_for, snapshot_step

    if arm in NO_POOL_ARMS:
        return "PASS", []
    p = Path(pool_dir_for(run_dir)) / SEED_RECORD_FILE
    if not p.is_file():
        return PENDING, [f"{p} not written yet"]
    try:
        rec = json.loads(p.read_text())
    except ValueError as exc:
        return PENDING, [f"{p}: not yet parseable ({exc})"]
    probs: List[str] = []
    if rec.get("schema") != POOL_SEED_SCHEMA:
        probs.append(f"pool_seed.json schema {rec.get('schema')!r} != {POOL_SEED_SCHEMA} (a pin without T54?)")
    fs = rec.get("fork_step")
    want = int(start_node(arm, call)["step"])
    who = "P*" if canonical_arm(arm) not in START_NODES else f"the start node {START_NODES[canonical_arm(arm)]['label']}"
    if fs is None:
        probs.append("fork_step is NULL: T54 could not read the fork step and seeded UNFILTERED")
    else:
        if fork_num_timesteps is None or int(fs) != int(fork_num_timesteps):
            probs.append(f"fork_step {fs} != {who}'s num_timesteps {fork_num_timesteps}")
        if int(fs) != want:
            probs.append(f"fork_step {fs} != the call record's P* step {want}" if who == "P*"
                         else f"fork_step {fs} != {who}'s registered step {want}")
        late = [n for n in rec.get("snapshots") or [] if (st := snapshot_step(n)) is None or st > int(fs)]
        if late:
            probs.append(f"seeded snapshot(s) later than fork_step {fs} (or unnamed): {late}")
    if expected_names is not None and sorted(rec.get("snapshots") or []) != sorted(expected_names):
        got = set(rec.get("snapshots") or [])
        probs.append(f"the seeded set is not the batch's recorded set: missing {sorted(set(expected_names) - got)}, "
                     f"extra {sorted(got - set(expected_names))}")
    if "step filter OFF" in log_text:
        probs.append("the startup line says the step filter is OFF")
    m = _FILTER_RE.findall(log_text)
    if not m:
        if not probs:
            return PENDING, ["the startup '[step filter <= N: …]' line is not in the log yet"]
    else:
        n, k, steps = m[-1]
        logged = sorted(int(x) for x in steps.replace(" ", "").split(",") if x) if k else []
        if fs is not None and int(n) != int(fs):
            probs.append(f"the startup line's step filter {n} != the record's fork_step {fs}")
        if logged != sorted(rec.get("dropped_steps") or []) or (k and int(k) != len(logged)):
            probs.append(f"the startup line's dropped steps {logged} != the record's {rec.get('dropped_steps')}")
    return ("FAIL" if probs else "PASS"), probs


def reference_pool_names(arm: str, call: Mapping[str, Any]) -> List[str]:
    """The seeded set an arm with a pool REFERENCE RUN (:data:`POOL_REFERENCE_RUNS`: X63-C's X26c) must seed: that run's
    recorded ``pool_seed.json`` names, a sibling of the start node's run. The record must be schema 2, seeded from the
    start node's run at the start node's step (else it is not the same fork and is no reference)."""
    from agents.training.pool_seed import SEED_RECORD_FILE, pool_dir_for

    arm = canonical_arm(arm)
    ref = POOL_REFERENCE_RUNS.get(arm)
    if ref is None:
        raise KitError(f"arm {arm} has no pool reference run (its reference is the side's record, batch.POOL_FILE)")
    s = start_node(arm, call)
    parent = _run_dir_of(s["path"])
    path = Path(pool_dir_for(str(Path(parent).parent / ref))) / SEED_RECORD_FILE
    try:
        rec = json.loads(path.read_text())
    except (OSError, ValueError) as exc:
        raise KitError(f"{arm}'s pool reference {path} is unreadable ({exc})") from exc
    probs = []
    if rec.get("schema") != POOL_SEED_SCHEMA:
        probs.append(f"schema {rec.get('schema')!r} != {POOL_SEED_SCHEMA}")
    if rec.get("fork_step") != s["step"]:
        probs.append(f"fork_step {rec.get('fork_step')!r} != the start node's {s['step']}")
    if rec.get("parent_run_name") != Path(parent).name:
        probs.append(f"seeded from {rec.get('parent_run_name')!r}, not the start node's run {Path(parent).name}")
    names = rec.get("snapshots")
    if not names or not isinstance(names, list):
        probs.append("no seeded snapshot names")
    if probs:
        raise KitError(f"{arm}'s pool reference {path} is not a seed of its start node: " + "; ".join(probs))
    return [str(n) for n in names]


def reference_pool_check(arm: str, call: Mapping[str, Any], *, write: bool = False) -> Tuple[bool, str]:
    """``pool-check`` for an arm with a pool reference run (X63-C): the start node's seeded set, computed as
    :func:`batch.expected_pool` computes P*'s, must name exactly the reference run's recorded set. It NEVER writes a
    record (``write`` only says so): the side's ``batch.POOL_FILE`` is P*'s set and belongs to the side's arms."""
    s = start_node(arm, call)
    now = _B.expected_pool(_run_dir_of(s["path"]), int(s["step"]))
    have = sorted(x["name"] for x in now["snapshots"])
    want = sorted(reference_pool_names(arm, call))
    ref = POOL_REFERENCE_RUNS[canonical_arm(arm)]
    note = f"; --write records nothing for {arm} (the side's record is P*'s set)" if write else ""
    if have != want:
        return False, (f"the start node's seeded set is not {ref}'s recorded set: missing {sorted(set(want) - set(have))}, "
                       f"extra {sorted(set(have) - set(want))}{note}")
    return True, (f"pool set == {ref}'s recorded seed ({len(have)} snapshot(s) at or below {s['step']:,}, digest "
                  f"{now['digest'][:12]}){note}")


# ------------------------------------------------------------------------------------------------ pre-checks
def live_runs() -> Dict[str, int]:
    """The live TRAINING runs (``kit live``, GO pre-check 1): ``core_split.training_runs``, so an agent's own CPU-only
    smoke on the agent cores is no reason to HOLD a launch (it shares no GPU and no trainer core)."""
    from utils import core_split

    return core_split.training_runs()


def disk_check(models_dir: str, required_gib: float, *, thinning: bool,
               existing: Optional[Sequence[str]] = None, free_gib: Optional[float] = None,
               stage: Optional[str] = None) -> Tuple[bool, str]:
    """Pre-check 8 (F22): free disk covers EVERY not-yet-created batch-1 AND batch-2 fork (:data:`BATCH1` +
    :data:`BATCH2`, F-AS-8) at ``required_gib`` each, or the operator declares ``thinning`` (finished arms are being
    thinned to their 10M nodes + final). With ``stage``, a conditional fork its records have REFUSED (AM-7:
    ``batch.stage_status``) is not counted; a PENDING one is (the conservative side)."""
    from main.x35.batch import REFUSED, stage_status

    have = set(existing) if existing is not None else {d for d in os.listdir(models_dir)
                                                        if d.startswith("rb_x35")}
    remaining = [run_name(a, s) for a, s in BATCH1 + BATCH2 if run_name(a, s) not in have
                 and (stage is None or stage_status(stage, a, s)[0] != REFUSED)]
    free = free_gib if free_gib is not None else shutil.disk_usage(models_dir).free / 2 ** 30
    need = len(remaining) * required_gib
    msg = f"{free:.1f} GiB free; {len(remaining)} batch-1/2 fork(s) to create x {required_gib:.2f} = {need:.1f} GiB"
    if free >= need:
        return True, msg
    if thinning and free >= required_gib:
        return True, msg + " -- short for the whole batch, THINNING declared (F22): this launch alone fits"
    return False, msg + (" -- not even this launch fits" if free < required_gib else
                         " -- thin finished arms (F22) or pass --thinning")


def _sha256_or_none(path: Path) -> Optional[str]:
    return sha256_file(str(path)) if path.is_file() else None


def human_corpus_check(arm: str, pin: str, repo: str, *, local_dir: Optional[str] = None) -> Tuple[bool, str]:
    """``(ok, line)`` for a HUMAN-DATA arm (:data:`ARM_HUMAN_CORPUS`, AM-X60T): the stub committed AT ``pin``
    (``src/utils/team_corpora/human_corpora.json``) registers exactly the arm's corpus with its identity; the LOCAL
    corpus (``local_dir``, default ``utils.paths.human_teams_dir()/<id>``; never in git) matches it by sha256 (manifest,
    data, both soak records); the manifest marks it human data with a tier ``ALL`` of ``n`` rows; and BOTH soak
    records PASS on the label path over this data (``soak_selfcheck.json`` at the side pin's env, ``soak_main.json``
    at main's)."""
    import subprocess

    from main.x35.batch import D1_PIN_BASE

    want = ARM_HUMAN_CORPUS[canonical_arm(arm)]
    cid = want["corpus"]
    p = subprocess.run(["git", "-C", repo, "show", f"{pin}:src/utils/team_corpora/human_corpora.json"],
                       capture_output=True, text=True)
    if p.returncode != 0:
        return False, f"the pin {pin[:12]} holds no human_corpora.json: {p.stderr.strip()[-200:]}"
    stubs = (json.loads(p.stdout).get("corpora") or {})
    if set(stubs) != {cid}:
        return False, f"the pin {pin[:12]}'s stub registers {sorted(stubs)}, not exactly [{cid!r}]"
    st = stubs[cid]
    bad = [f"{k} {st.get(k)} != {want[k]}" for k in ("n", "tier", "tier_sha256", "data_sha256", "manifest_sha256",
                                                     "soak_sha256") if st.get(k) != want[k]]
    if st.get("human_data") is not True:
        bad.append("the stub does not say human_data: true")
    if bad:
        return False, f"the pin {pin[:12]}'s stub of {cid} is not {arm}'s registered corpus: " + "; ".join(bad)
    if local_dir is None:
        from utils.paths import human_teams_dir
        local_dir = str(human_teams_dir() / cid)
    d = Path(local_dir)
    files = {"manifest_sha256": d / "manifest.json", "data_sha256": d / "teams.jsonl.gz",
             "soak_sha256": d / "soak_selfcheck.json", "soak_main_sha256": d / "soak_main.json"}
    got = {k: _sha256_or_none(f) for k, f in files.items()}
    bad = [f"{files[k].name} {str(v)[:12]} != {want[k][:12]}" for k, v in got.items() if v != want[k]]
    if bad:
        return False, f"the LOCAL corpus {d} is not {arm}'s registered {cid}: " + "; ".join(bad)
    man = json.loads(files["manifest_sha256"].read_text())
    tier = (man.get("tiers") or {}).get(want["tier"]) or {}
    if not (man.get("human_data") is True and tier.get("n") == want["n"] and tier.get("sha256") == want["tier_sha256"]):
        return False, f"the LOCAL manifest of {cid} does not mark human data with tier {want['tier']} = {want['n']} rows"
    lines = []
    for key, env_want in (("soak_sha256", D1_PIN_BASE), ("soak_main_sha256", None)):
        soak = json.loads(files[key].read_text())
        sc = soak.get("corpus", {})
        if not (soak.get("schema") == D1_SOAK_SCHEMA and soak.get("labels") and soak.get("verdict") == "PASS"
                and soak.get("core_errors") == [] and sc.get("tier") == want["tier"]
                and sc.get("data_sha256") == want["data_sha256"]
                and soak.get("battles_finished") == soak.get("battles_planned") > 0
                and (env_want is None or soak.get("env_pin") == env_want)):
            return False, (f"{files[key].name} is not a PASSing label-path soak of {cid}"
                           + (f" at the side pin's env {env_want[:12]}" if env_want else "") +
                           f" (schema {soak.get('schema')}, verdict {soak.get('verdict')}, env {soak.get('env_pin')})")
        lines.append(f"{files[key].name} {soak['battles_finished']} battles PASS at env "
                     f"{str(soak.get('env_pin'))[:12]}")
    return True, (f"{cid}@{want['tier']}: the pin {pin[:12]}'s stub and the LOCAL corpus agree: {want['n']} teams, "
                  f"data {want['data_sha256'][:12]}, manifest {want['manifest_sha256'][:12]}; " + "; ".join(lines))


def corpus_check(arm: str, pin: str, repo: str) -> Tuple[bool, str]:
    """``(ok, line)``: the team corpus ``arm`` names (:data:`ARM_CORPUS`) is, AT ``pin``, the registered identity
    (count, tier sha256 and data sha256, read from the pin's committed manifest). An arm that names no corpus passes.
    A HUMAN-DATA arm (:data:`ARM_HUMAN_CORPUS`) is :func:`human_corpus_check`'s."""
    import subprocess

    if canonical_arm(arm) in ARM_HUMAN_CORPUS:
        return human_corpus_check(arm, pin, repo)
    want = ARM_CORPUS.get(canonical_arm(arm))
    if want is None:
        return True, f"{arm} names no team corpus"
    unset = [k for k in ("n", "tier_sha256", "data_sha256") if want.get(k) is None]
    if unset:
        return False, (f"{arm}'s registered corpus {want['corpus']}@{want['tier']} is a PLACEHOLDER "
                       f"({', '.join(unset)} unset): no launch until the registration fills its identity from the "
                       f"committed manifest")
    rel = f"src/utils/team_corpora/{want['corpus']}/manifest.json"
    p = subprocess.run(["git", "-C", repo, "show", f"{pin}:{rel}"], capture_output=True, text=True)
    if p.returncode != 0:
        return False, f"the pin {pin[:12]} holds no {rel}: {p.stderr.strip()[-200:]}"
    man = json.loads(p.stdout)
    tier = man.get("tiers", {}).get(want["tier"], {})
    got = {"n": tier.get("n"), "tier_sha256": tier.get("sha256"), "data_sha256": man.get("data_sha256")}
    bad = {k: (got[k], want[k]) for k in got if got[k] != want[k]}
    if bad:
        return False, (f"the pin {pin[:12]}'s {want['corpus']}@{want['tier']} is not {arm}'s registered corpus "
                       f"(AMENDMENT D1-CORPUS / AM-D3 / AM-N1P / AM-X63U): "
                       + "; ".join(f"{k} {g} != {w}" for k, (g, w) in bad.items()))
    soak_rel = f"src/utils/team_corpora/{want['corpus']}/soak_selfcheck.json"
    p = subprocess.run(["git", "-C", repo, "show", f"{pin}:{soak_rel}"], capture_output=True, text=True)
    soak = json.loads(p.stdout) if p.returncode == 0 else {}
    sc = soak.get("corpus", {})
    if not (soak.get("schema") == D1_SOAK_SCHEMA and soak.get("labels")
            and soak.get("verdict") == "PASS" and soak.get("core_errors") == [] and sc.get("tier") == want["tier"]
            and sc.get("data_sha256") == want["data_sha256"]
            and soak.get("battles_finished") == soak.get("battles_planned") > 0):
        return False, (f"the pin {pin[:12]} carries no PASSing LABEL-PATH crash soak of {arm}'s corpus ({soak_rel}: "
                       f"schema {soak.get('schema')}, labels {soak.get('labels')}, data "
                       f"{str(sc.get('data_sha256'))[:12]}, verdict {soak.get('verdict')}; want {D1_SOAK_SCHEMA}, data "
                       f"{want['data_sha256'][:12]}): run `python -m utils.team_corpora.soak {want['corpus']} --tier "
                       f"{want['tier']} --rounds 10 --out {soak_rel}` and commit it (D1-CORPUS, AM-D1-FIX)")
    return True, (f"{want['corpus']}@{want['tier']} at the pin {pin[:12]}: {want['n']} teams, tier sha "
                  f"{want['tier_sha256'][:12]} (the registered corpus), soaked with the label path: "
                  f"{soak['battles_finished']} battles, 0 core errors")


def _load(path: str) -> Dict[str, Any]:
    return dict(json.loads(Path(path).read_text()))


def _cli_target(a: argparse.Namespace, call: Mapping[str, Any]) -> Optional[Dict[str, Any]]:
    """The target of a G-E reader, an X71 responder or an A3′ responder arm on the CLI (None for every other arm,
    and for any of them under ``--plan`` with no stand-in: :func:`describe_for_plan` resolves it, a PLACEHOLDER while
    its target has not finished)."""
    if ARMS[a.arm].phase not in TARGET_PHASES:
        return None
    if getattr(a, "plan", False) and not a.target_standin:
        return None
    from utils.paths import main_models_dir

    md = a.models_dir or str(main_models_dir() or "")
    if ARMS[a.arm].phase == _X71.X71_PHASE:
        return x71_target(a.arm, a.seed, call, models_dir=md)       # a launch: never a placeholder
    if ARMS[a.arm].phase == _A3P.RESP_PHASE:
        return a3p_target(a.arm, a.seed, call, models_dir=md)       # a launch: never a placeholder
    return reader_target(a.arm, a.seed, call, models_dir=md, standin=a.target_standin)


def main(argv: Optional[Sequence[str]] = None) -> int:
    ap = argparse.ArgumentParser(prog="python -m main.x35.kit", description=__doc__.split("\n\n")[0])
    sub = ap.add_subparsers(dest="cmd", required=True)
    d = sub.add_parser("describe")
    d.add_argument("--arm", required=True, type=canonical_arm, choices=sorted(ARMS))
    d.add_argument("--seed", required=True, type=int)
    d.add_argument("--call", required=True, help="the frozen R file of the arm's side (main.x35.refpop)")
    d.add_argument("--phase1", default=None, help="the phase-1 record (phase-2 arms)")
    d.add_argument("--plan", action="store_true",
                   help="as `arm_chain plan` asks it (needs --stage): a phase-2 arm reads <stage>/phase1_<arm>.json and "
                        "judges it in full, or, before phase 1 has finished, is built from declared PLACEHOLDERS")
    d.add_argument("--stage", default=None, help="--plan: the stage folder (the phase-1 record and the side's pin)")
    d.add_argument("--models-dir", default=None, help="G-E readers: where the target's final is; --plan: where the "
                                                      "phase-1 finals are (default: main's)")
    d.add_argument("--target-standin", default=None,
                   help="G-E readers, VALIDATION ONLY: a stand-in target model file (never a launch value)")
    d.add_argument("--field", default=None, help="print one field (argv = one token per line, argv_shell, "
                                                 "run_name, parent_run_dir, delta_text, side, phase)")
    r = sub.add_parser("phase1-record")
    r.add_argument("--arm", required=True, choices=("a3", "a6"))
    r.add_argument("--call", required=True)
    r.add_argument("--models-dir", default=None)
    r.add_argument("--out", required=True)
    v = sub.add_parser("verify-phase1", help="the record names the REGISTERED exploiters and each run is a trained "
                                             "exploiter of P* as registered: exit 0 / 1")
    v.add_argument("file")
    v.add_argument("--stage", default=None, help="the stage folder: the side's pin file (default: the record's folder)")
    v.add_argument("--call", default=None, help="the frozen R file (default: <stage>/reference_population_<side>.json)")
    v.add_argument("--models-dir", default=None, help="where the exploiters' runs are (default: main's)")
    sub.add_parser("live")
    q = sub.add_parser("pool-seed-check", help="T54's post-spawn check: exit 0 PASS, 1 FAIL, 3 PENDING")
    q.add_argument("--arm", required=True, type=canonical_arm, choices=sorted(ARMS))
    q.add_argument("--run-dir", required=True)
    q.add_argument("--call", required=True)
    q.add_argument("--log", action="append", default=[], help="a log holding the startup line (repeatable)")
    q.add_argument("--stage", default=None, help="compare the seeded names with the side's recorded set (POOL)")
    pc = sub.add_parser("pin-check", help="AM-1 (one pin PER SIDE): the pin == the side's X35_PIN_1 and every side-pinned "
                                          "run (batch 1 + 2 + the G-E readers) of that side's recorded pin; exit 0 / 1")
    pc.add_argument("--pin", required=True, help="the full sha")
    pc.add_argument("--side", required=True, choices=_B.SIDES)
    pc.add_argument("--stage", required=True)
    pc.add_argument("--models-dir", default=None)
    pc.add_argument("--write", action="store_true",
                    help="GO only: write x35_pin_batch1_<side>.txt if it does not exist")
    pc.add_argument("--t62", default=None, choices=_B.T62_VERDICTS,
                    help="the side's T62 token (production FP32_ALT, toy NA_TOY): the first GO of a side records it")
    pc.add_argument("--arm", default=None, type=canonical_arm, choices=sorted(ARMS),
                    help="the launching arm: an arm with its own pin (AM-D1-FIX: d1) must launch at it")
    pc.add_argument("--repo", default=None, help="the git checkout an arm's own pin is checked in (default: this one)")
    rc = sub.add_parser("required-check", help="AM-8: the side's own required commits (production: FP32_ALT) are real "
                                               "and in the pin; a placeholder refuses; exit 0 / 1")
    rc.add_argument("--side", required=True, choices=_B.SIDES)
    rc.add_argument("--pin", required=True, help="the full sha")
    rc.add_argument("--stage", required=True)
    rc.add_argument("--repo", default=None, help="the git checkout the commits are looked up in (default: this one)")
    cc = sub.add_parser("corpus-check", help="AMENDMENT D1-CORPUS: the arm's team corpus AT the pin is its registered "
                                             "identity (an arm with no corpus passes); exit 0 / 1")
    cc.add_argument("--arm", required=True, type=canonical_arm, choices=sorted(ARMS))
    cc.add_argument("--pin", required=True, help="the full sha")
    cc.add_argument("--repo", default=None, help="the git checkout the pin is read from (default: this one)")
    po = sub.add_parser("pool-check", help="POOL: the seeded set == the side's record; exit 0 / 1")
    po.add_argument("--arm", required=True, type=canonical_arm, choices=sorted(ARMS))
    po.add_argument("--call", required=True)
    po.add_argument("--stage", required=True)
    po.add_argument("--write", action="store_true", help="GO only: record the set if the side has no record")
    g = sub.add_parser("gate", help="AM-2's G1 from {a1: {seed: S}, c0: {seed: S}}: exit 0 PASS, 1 HOLD")
    g.add_argument("input")
    g.add_argument("--stage", default=None, help="with --write: where x35_gate_g1.json is written (once)")
    g.add_argument("--write", action="store_true")
    sc = sub.add_parser("stage-check", help="AM-7 / AM-3 / AM-4: may this fork launch now? exit 0 ALLOWED, 1 not")
    sc.add_argument("--arm", required=True, type=canonical_arm, choices=sorted(ARMS))
    sc.add_argument("--seed", required=True, type=int)
    sc.add_argument("--stage", required=True)
    kb = sub.add_parser("k9b", help="AM-6: K9(b) over the fork's own rows at arm end: exit 0 PASS, 1 VOID, 3 INCONCLUSIVE")
    kb.add_argument("--run-dir", required=True)
    kb.add_argument("--stage", "--out-dir", dest="stage", default=None,
                    help="write the record <dir>/k9b/<run>.json (REFUSED inside the main checkout; no write when omitted)")
    kq = sub.add_parser("k9b-batch", help="AM-6 pre-check: every finished batch-1/2 arm's K9(b) record PASSes; exit 0 / 1")
    kq.add_argument("--stage", required=True, help="READ only: records already shipped there")
    kq.add_argument("--models-dir", default=None)
    kq.add_argument("--out-dir", default=None,
                    help="where a missing record is written (default a scratch dir outside every checkout; REFUSED "
                         "inside the main checkout)")
    vr = sub.add_parser("validate-run", help="the verdict on one argv's checkargs + dry-run transcripts: exit 0 PASS, 1 FAIL")
    vr.add_argument("--arm", required=True, type=canonical_arm, choices=sorted(ARMS))
    vr.add_argument("--seed", required=True, type=int)
    vr.add_argument("--call", required=True)
    vr.add_argument("--phase1", default=None)
    vr.add_argument("--models-dir", default=None)
    vr.add_argument("--target-standin", default=None, help="G-E readers: the stand-in the transcripts were built on")
    vr.add_argument("--dryrun", required=True, help="the --dry-run transcript")
    vr.add_argument("--checkargs", required=True, help="the checkargs transcript")
    vr.add_argument("--rc-dryrun", required=True, type=int)
    vr.add_argument("--rc-checkargs", required=True, type=int)
    vo = sub.add_parser("void", help="batch 2's registered VOID guards at arm end (SPRT V-S1 / V-S2, LR-F's KL): exit 0 "
                                     "PASS, 1 VOID, 3 INCONCLUSIVE")
    vo.add_argument("--arm", required=True, type=canonical_arm, choices=sorted(_B.BATCH2_ARMS))
    vo.add_argument("--run-dir", required=True)
    k = sub.add_parser("disk")
    k.add_argument("--required-gib", type=float, default=FORK_GIB)
    k.add_argument("--models-dir", default=None)
    k.add_argument("--thinning", action="store_true")
    k.add_argument("--stage", default=None, help="skip the conditional forks the stage's records REFUSED (AM-7)")
    a = ap.parse_args(argv)
    try:
        if a.cmd == "describe":
            call = _load(a.call)
            probs = verify_call(a.call)
            if probs:
                raise KitError(f"the call record {a.call} does not verify: {probs}")
            if a.plan:
                if not a.stage or a.phase1:
                    raise KitError("describe --plan reads the phase-1 record from --stage, and takes no --phase1")
                from utils.paths import main_models_dir

                doc = describe_for_plan(a.arm, a.seed, call, stage=a.stage,
                                        models_dir=a.models_dir or str(main_models_dir() or ""),
                                        target=_cli_target(a, call))
            else:
                doc = describe(a.arm, a.seed, call, _load(a.phase1) if a.phase1 else None, _cli_target(a, call))
            if a.field == "argv":
                print("\n".join(doc["argv"]))  # one token per line: the launch script's mapfile
            else:
                print(doc[a.field] if a.field else json.dumps(doc, indent=1))
            return 0
        if a.cmd == "phase1-record":
            from utils.paths import main_models_dir

            md = a.models_dir or str(main_models_dir() or "")
            doc = phase1_record(f"{a.arm}_{'mx' if a.arm == 'a3' else 'lx'}", _load(a.call), md, a.out)
            print(f"[x35 kit] phase-1 record {a.out}: " + ", ".join(e["label"] for e in doc["exploiters"]))
            return 0
        if a.cmd == "verify-phase1":
            from utils.paths import main_models_dir

            stage = a.stage or os.path.dirname(os.path.abspath(a.file))
            doc = _load(a.file)
            side = ARMS[doc["arm"]].side if doc.get("arm") in ARMS else "production"
            call_file = a.call or os.path.join(stage, f"reference_population_{side}.json")
            warns: List[str] = []
            bad = verify_call(call_file)
            if bad:
                raise KitError(f"the call record {call_file} does not verify: {bad}")
            probs = verify_phase1(a.file, call=_load(call_file), models_dir=a.models_dir or str(main_models_dir() or ""),
                                  pin=side_pin(stage, side), warns=warns)
            for x in warns:
                print(f"[x35 kit] WARN (report-only, never a refusal): {x}", file=sys.stderr)
            for x in probs:
                print(f"[x35 kit] {x}", file=sys.stderr)
            print(f"[x35 kit] verify-phase1: {'PASS' if not probs else 'FAIL'} ({len(warns)} warning(s))", file=sys.stderr)
            return 0 if not probs else 1
        if a.cmd == "pool-seed-check":
            from agents.training.lineage import checkpoint_num_timesteps

            call = _load(a.call)
            text = "".join(Path(x).read_text(errors="replace") for x in a.log if os.path.isfile(x))
            if a.arm in POOL_REFERENCE_RUNS:      # X63-C / X63-U: X26c's recorded seed, never the side's record
                names: Optional[List[str]] = reference_pool_names(a.arm, call)
            else:
                names = _B.recorded_pool_names(a.stage, ARMS[a.arm].side) if a.stage else None
            if a.stage and names is None:
                print(f"[x35 kit] pool seed: FAIL: no recorded {ARMS[a.arm].side} set in {a.stage} (POOL)")
                return 1
            status, probs = check_pool_seed(a.arm, a.run_dir, call, text,
                                            checkpoint_num_timesteps(str(start_node(a.arm, call)["path"])), names)
            print(f"[x35 kit] pool seed: {status}" + (f": {probs}" if probs else ""))
            return {"PASS": 0, "FAIL": 1}.get(status, 3)
        if a.cmd == "validate-run":
            vcall = _load(a.call)
            ok, line = check_validation(describe(a.arm, a.seed, vcall, _load(a.phase1) if a.phase1 else None,
                                                 _cli_target(a, vcall)),
                                        Path(a.dryrun).read_text(errors="replace"),
                                        Path(a.checkargs).read_text(errors="replace"), a.rc_checkargs, a.rc_dryrun)
            print(line)
            return 0 if ok else 1
        if a.cmd in ("pin-check", "k9b-batch"):
            from utils.paths import main_models_dir

            md = a.models_dir or str(main_models_dir() or "")
            if a.cmd == "k9b-batch":
                ok, lines = _B.k9b_batch(a.stage, md, out_dir=a.out_dir)
            else:
                ok, lines = _B.pin_check(a.pin, a.stage, md, a.side, a.t62, arm=a.arm, repo=a.repo)
                if ok and a.write:
                    lines.append(_B.pin_write_if_absent(a.pin, a.stage, a.side, a.t62, arm=a.arm))
            for x in lines:
                print(f"[x35 kit] {a.cmd}: {x}")
            return 0 if ok else 1
        if a.cmd == "required-check":
            from utils.paths import repo_root

            ok, lines = _B.required_check(a.stage, a.side, a.pin, a.repo or str(repo_root()))
            for x in lines:
                print(f"[x35 kit] required-check {a.side}: {x}")
            return 0 if ok else 1
        if a.cmd == "corpus-check":
            from utils.paths import repo_root

            ok, line = corpus_check(a.arm, a.pin, a.repo or str(repo_root()))
            print(f"[x35 kit] corpus-check: {'PASS' if ok else 'FAIL'}: {line}")
            return 0 if ok else 1
        if a.cmd == "pool-check":
            call = _load(a.call)
            if a.arm in POOL_REFERENCE_RUNS:      # X63-C / X63-U: X26c's seed; never writes the side's record
                ok, line = reference_pool_check(a.arm, call, write=a.write)
            else:
                ok, line = _B.pool_check(a.stage, ARMS[a.arm].side, call, parent_run_dir(call), write=a.write)
            print(f"[x35 kit] pool-check: {'PASS' if ok else 'FAIL'}: {line}")
            return 0 if ok else 1
        if a.cmd == "gate":
            doc = _load(a.input)
            g1 = _B.gate_g1(doc)
            print(json.dumps(g1.as_dict(), indent=1))
            if a.write:
                if not a.stage:
                    raise KitError("gate --write needs --stage")
                print(f"[x35 kit] G1 written to {_B.write_g1(a.stage, g1, doc)}")
            return 0 if g1.verdict == _B.PASS else 1
        if a.cmd == "stage-check":
            _arm(a.arm, a.seed)
            st, why = _B.stage_status(a.stage, a.arm, a.seed)
            print(f"[x35 kit] stage-check {a.arm} s{a.seed}: {st}: {why}")
            return 0 if st == _B.ALLOWED else 1
        if a.cmd == "k9b":
            k = _B.k9b_read(a.run_dir)
            print(json.dumps(k.as_dict(), indent=1))
            if a.stage:
                print(f"[x35 kit] K9(b) record {_B.k9b_record(a.stage, k)}")
            return {"PASS": 0, "VOID": 1}.get(k.verdict, 3)
        if a.cmd == "void":
            from main.x35 import batch2_void as _V

            res = _V.read_void(a.arm, a.run_dir)
            print(json.dumps(res.as_dict(), indent=1))
            return {"PASS": 0, "VOID": 1}.get(res.verdict, 3)
        if a.cmd == "live":
            live = live_runs()
            for rd, pid in sorted(live.items()):
                print(f"LIVE {rd} pid {pid}")
            return 1 if live else 0
        from utils.paths import main_models_dir

        ok, msg = disk_check(a.models_dir or str(main_models_dir() or "."), a.required_gib, thinning=a.thinning,
                             stage=a.stage)
        print(f"[x35 kit] disk: {msg}")
        return 0 if ok else 1
    except (KitError, BatchError, RefPopError, FileNotFoundError, ValueError) as exc:
        print(f"[x35 kit] REFUSED: {exc}", file=sys.stderr)
        return 2


if __name__ == "__main__":
    raise SystemExit(main())
