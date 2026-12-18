"""X77, the swap lineages carried past 620M under an fp32 trunk IF X76's Kakuna label is DOSE-PAYS: THE LAUNCH
CONDITION, THE STOP RULE of the rounds, THE ENTROPY FLOOR, and THE KAKUNA VERDICT (PREREG §0, §6, §7, §8.3, §12).

A frozen record of one registration, never a tool. It reads no game and no run: ``launch-condition`` takes X76's
Kakuna read record and X76's probe verdict file and runs X76's FROZEN rule on them, ``decide-round`` takes a matrix a
cross reader hands it, ``floor`` takes entropies a diagnostics reader hands it, ``verdict`` takes X77's own Kakuna
read's record, X77's probe's verdict file and the planned amendment's slots file. No label and no probe class is
ever typed: each is read from the file that holds it (or is the literal ``NOT-READ`` while no probe verdict exists).

THE LAUNCH CONDITION (PREREG §0). X77 was registered BEFORE X76's Kakuna read was counted, and it trains only if
that read's label is DOSE-PAYS. ``launch_condition`` loads ``../x76_swap_dose_2026-12-12/x76_rule.py`` and X76's
committed ``slots_K8.json`` (both, and X76's read spec, pinned here by sha256), requires X76's chain's stop record to
say STOP / NOT-AT-PLATEAU-AT-CAP / read round 8 and X76's record to be of the COMPLETE read, and calls X76's OWN
``verdict_from_record`` on that record:

    X76's label DOSE-PAYS                                     -> LAUNCH-ALLOWED  (the GO stays the orchestrator's)
    DOSE-BELOW-BAR, DOSE-UNRESOLVED or DOSE-HURTS             -> NOT-LAUNCHED-RETIRE  (X77 never trains; the
                                                                 registration is retired with a dated line)
    X76's read is the rule's own INCONCLUSIVE (no label)      -> WAIT  (nothing is launched, nothing is retired)
    X76's rule REFUSES the record, the record is not of the
    complete read, a pinned file moved, or the probe verdict
    is not X76's probe of its round-8 final of lineage 7381   -> REFUSED  (a HOLD, never a launch)

    X76's probe class enters X76's NOMINATION only (SUPERSEDE / KEEP), and so names THE STANDING CANDIDATE, the
    finals nominated to the owner (X76's round-8 finals / X74's round-4 finals). It never gates the launch: X76's
    PREREG §12 licensed "a further continuation, on Kakuna grounds" on the label alone, before any X76 game.

THE ROUNDS. X77's round k (k = 1..8) carries the three lineages from 620M + 20M (k - 1) to 620M + 20M k. Round 0 is
X76's round 8: the three finals ``rb_x76_swapdose_s7381..s7383`` at 620M, X76's read finals.

THE CROSS, ITS CLASS, THE ACTION TABLE, THE FLOOR AND THE KAKUNA LABEL ARE X76's, UNCHANGED
(``../x76_swap_dose_2026-12-12/x76_rule.py``, itself X72's cross and class; the self-check runs that frozen file
beside this one on a grid of matrices, on every (round, class, floor) input, on the floor's inputs and on a grid of
Kakuna verdicts, and requires equal output). X77 looks after every SECOND round (rounds 2, 4, 6, 8): the three
round-k finals (rows) play the three round-(k-2) finals (columns), 9 cells x 4,000 mirrored pairs, both sides
greedy; ``h[i][j]`` is row i's score against column j in pp. A look's D is the gain of 40M of dose AGAINST THE FILES
OF 40M EARLIER; X76 measured that it does not add up across looks (four looks summed to +8.13 pp, the 160M cross read
+4.06 pp), so it is a stop-rule step and never a strength.

    D = mean(h) - 50;  SE = sqrt(0.3125 / 9) pp;  90 % interval D +- 0.3065 pp (fixed finals: game noise only)
    GAIN iff the lower end > 0;  LOSS iff the upper end < 0;  FLAT otherwise;  rule 8: an end within 1e-9 pp of 0
    fires nothing and is recorded.

THE NEXT ACTION (PREREG §6.3), a pure function of the round, the cross's class and the floor:

    floor fired in round k           -> STOP,  ENT-FLOOR,              read round k-1  (no cross is played after it)
    k odd (no look)                  -> CONTINUE to round k+1          (``after-round``; no cross exists)
    cross INCONCLUSIVE               -> HOLD   (the orchestrator's; nothing is launched)
    LOSS  (k even)                   -> STOP,  DOSE-HARM,              read round k-2  (the last files not shown harmed)
    FLAT  (k even)                   -> STOP,  PLATEAU-AT-REACH,       read round k
    GAIN and k < 8                   -> CONTINUE to round k+1
    GAIN and k = 8                   -> STOP,  NOT-AT-PLATEAU-AT-CAP,  read round 8

A READ ROUND BELOW 4 PLAYS NO KAKUNA GAME AND NO PROBE under this registration (``kakuna_read`` in the action): under
80M of new dose the Kakuna meter's half-width is above 1.8 pp per 80M (PREREG §8.4). ``kakuna_cells_may_start`` is
true from the first decision after which a Kakuna read is certain to follow (a CONTINUE at k >= 4, or a STOP whose
read round is >= 4): the two banked arms may play from then.

THE ENTROPY FLOOR is X72's number, unchanged: half the LOWEST banked CE-3d swap end entropy, read from CE-3d's
banked ``record/diag9_ce3d.json`` and never retyped (0.5 x 0.48377 = 0.24188 nats).

THE KAKUNA VERDICT (PREREG §8.3, §12). The read has four arms of three finals each: ``lo1`` / ``lo2`` (X76's
round-7 and round-8 finals, 600M and 620M) and ``hi1`` / ``hi2`` (the finals of X77's round K - 1 and round K, K the
read round). The deciding contrast is ``late_U`` = (hi1 + hi2) - (lo1 + lo2), on F, H and P at equal weight, with
``b1_kakuna``'s 90 % interval and class (POSITIVE / SPANS-ZERO / NEGATIVE; AT-BOUNDARY within 0.005 pp is
SPANS-ZERO). The two blocks' dose centroids are 20M x K apart, so the rule's psi is 2 x (the mean gain over 20M x K)
and ``per_80m`` = psi x 2 / K turns it into pp of win rate per 80M steps of dose, the unit of X74's trend and of
X76's label. That is a unit conversion and never a class. ``verdict`` reads the class and the interval ends FROM THE
READ'S RECORD, and the read round and the slot files' sha256 FROM THE AMENDMENT'S SLOTS FILE, never from a typed
number:

    DOSE-PAYS        iff late_U is POSITIVE
    DOSE-HURTS       iff late_U is NEGATIVE
    DOSE-BELOW-BAR   iff late_U is SPANS-ZERO and its upper end, per 80M, < BAR - 0.005   (BAR = +1.25 pp per 80M)
    DOSE-UNRESOLVED  iff late_U is SPANS-ZERO and its upper end, per 80M, >= BAR - 0.005  (an end within 0.005 of the
                                                                          bar is AT-BOUNDARY: UNRESOLVED, recorded)
    (the read's record is the rule's own INCONCLUSIVE -> NO label: nothing is licensed and nothing closes, KEEP)
    nomination: SUPERSEDE (X77's read finals replace THE STANDING CANDIDATE, which the launch condition names
                for X76's nomination of record) iff DOSE-PAYS and step_U (hi2 - lo2) is not NEGATIVE and the probe
                is read and neither MORE-EXPLOITABLE nor INCONCLUSIVE; otherwise KEEP (that candidate stays).
    further dose on Kakuna grounds: MAY-REGISTER iff DOSE-PAYS; CLOSED iff DOSE-BELOW-BAR or DOSE-HURTS;
                NOT-WITHOUT-A-SHARPER-METER iff DOSE-UNRESOLVED.

    python x77_rule.py self-check                   # X76's frozen rule reproduced, hand cases, the tables, the spec
    python x77_rule.py simulate                     # the chain's operating characteristics (PREREG §6.4)
    python x77_rule.py simulate 4                   # COMPARISON, NOT REGISTERED: the same chain with a look every 80M
    python x77_rule.py launch-condition <X76's record.json> <X76's probe verdict.json | NOT-READ> <sha256>
                                                    # exit 0 LAUNCH-ALLOWED, 4 NOT-LAUNCHED-RETIRE, 5 WAIT, 3 REFUSED;
                                                    # the sha256 is what the record FILE must hash to (the one §0's
                                                    # dated line and the GO marker carry: REQUIRED); the caller checks
                                                    # the exit code AND the printed "launch"
    python x77_rule.py decide-round <k> <h.json>    # k EVEN; h.json = {"h_pp": [[...] x 3] x 3} -> JSON verdict + action
    python x77_rule.py after-round <k>              # k ODD: the action after a round with no look (CONTINUE)
    python x77_rule.py floor-stop <k>               # the STOP record when the entropy floor fired in round k
    python x77_rule.py floor <e1> [<e2> <e3>]       # lineages' statistics (nats) -> fired or not
    python x77_rule.py verdict <record.json> <probe verdict.json | NOT-READ> <slots.json>
                                                    # X77's read's record (python -m main.reads record); X77's probe's
                                                    # verdict file, or NOT-READ; the amendment's slots file (§8.2):
                                                    # {"read_round": K, "slots": {label: sha256 of final_model.zip}};
                                                    # K is CHECKED against the steps of the slot files the record played

Run with ``PYTHONPATH=<a checkout>/src`` (``main.h2h.cross`` supplies ``t_ppf`` and ``RULE8_EPS``).
"""
from __future__ import annotations

import hashlib
import importlib.util
import json
import math
import sys
from pathlib import Path
from typing import Any, Dict, List, Optional, Sequence, Tuple

from main.h2h.cross import RULE8_EPS, t_ppf

HERE = Path(__file__).resolve().parent
X76_DIR = HERE.parent / "x76_swap_dose_2026-12-12"
CE3D_RECORD = HERE.parent / "ce3d_magnet_screen_2026-11-11" / "record"

GAIN, LOSS, FLAT, INCONCLUSIVE = "GAIN", "LOSS", "FLAT", "INCONCLUSIVE"
Z_095 = 1.6448536269514722                   # the standard normal's 0.95 quantile
CONTINUE, STOP, HOLD = "CONTINUE", "STOP", "HOLD"
ENT_FLOOR, DOSE_HARM, PLATEAU, CAP = "ENT-FLOOR", "DOSE-HARM", "PLATEAU-AT-REACH", "NOT-AT-PLATEAU-AT-CAP"
N = 3                                        # three lineages: rows and columns
PAIRS = 4000
MAX_ROUNDS = 8                               # X77's own rounds, 1..8 (620M -> 780M)
LOOK_ROUNDS = 2                              # a look (a cross and a decision) after every second round: 2, 4, 6, 8
MIN_READ_ROUND = 4                           # a read round below this plays no Kakuna game and no probe (§8.4)
ROUND_STEPS = 20_000_000
ROUND0_TARGET = 620_000_170                  # X76's round-8 target; X77's round k targets this + 20M k
CI_LEVEL = 0.90
FLOOR_FRACTION = 0.5                         # of the lowest banked CE-3d swap end entropy (X72's floor, unchanged)
ENT_EPS_NATS = 1e-9
GPU_H_A_ROUND = 15.4                         # the price only. MEASURED on X76's eight fp32 rounds: 123.26 h of launcher
                                             # wall for 24 launches of +20M, 14.79 to 16.10 h a round
                                             # (inputs/x76_launches.tsv)

# ---- the Kakuna verdict ----
POSITIVE, NEGATIVE, SPANS = "POSITIVE", "NEGATIVE", "SPANS-ZERO"
KAKUNA_CLASSES = (POSITIVE, NEGATIVE, SPANS)
DOSE_PAYS, DOSE_HURTS, DOSE_BELOW_BAR, DOSE_UNRESOLVED = "DOSE-PAYS", "DOSE-HURTS", "DOSE-BELOW-BAR", "DOSE-UNRESOLVED"
BAR_PP_PER_80M = 1.25                        # the futility bar on late_U's UPPER end, pp per 80M of dose (§8.3)
ARM_ORDER = ("lo1", "lo2", "hi1", "hi2")
#: an arm's dose index (rounds past 620M) at read round K: lo1 = -1 (600M), lo2 = 0 (620M), hi1 = K - 1, hi2 = K
LATE = {"lo1": -1, "lo2": -1, "hi1": 1, "hi2": 1}
STEP = {"hi2": 1, "lo2": -1}
LATE_CONTRAST, STEP_CONTRAST = "late_U", "step_U"
SPEC = HERE / "read_spec_kakuna.json"
SPEC_SHA256 = "2f76f98f874fc0d460aa43fd281c4978ba009f1a89b0d4a6775d03f7cf1ec8c0"
READ_NAME, READ_RULE = "x77_kakuna_2026-12-18", "b1_kakuna"
SEEDS = (7391, 7392, 7393)
X76_SEEDS = (7381, 7382, 7383)               # the lo arms: X76's round-7 and round-8 finals
SLOT_LABELS = tuple(f"{slot}_s{s}" for slot in ("prev", "end") for s in SEEDS)
INCONCLUSIVE_READ = "INCONCLUSIVE"
KAKUNA_EPS_PP = 0.005                        # b1_kakuna's AT-BOUNDARY band (main.b1.kakuna_rule.EPS_PP)
MORE_EXPLOITABLE = "MORE-EXPLOITABLE"
PROBE_CLASSES = (MORE_EXPLOITABLE, "LESS-EXPLOITABLE", "NOT-MORE-BY-BAR", "UNRESOLVED", "INCONCLUSIVE", "NOT-READ")
SUPERSEDE, KEEP = "SUPERSEDE", "KEEP"
MAY_REGISTER, CLOSED, NEEDS_METER = "MAY-REGISTER", "CLOSED", "NOT-WITHOUT-A-SHARPER-METER"

# ---- the launch condition (PREREG §0): X76's frozen rule, its committed slots file, its chain's stop record ----
LAUNCH_ALLOWED, NOT_LAUNCHED, WAIT, REFUSED = "LAUNCH-ALLOWED", "NOT-LAUNCHED-RETIRE", "WAIT", "REFUSED"
X76_RULE = X76_DIR / "x76_rule.py"
X76_RULE_SHA256 = "5870b3cc494178813c2f6be5ccd19071fbe1661c31aee3400c81dd6d03bff009"
X76_SLOTS = X76_DIR / "slots_K8.json"
X76_SLOTS_SHA256 = "d5a9958e010fee07bace16f0f49e582509d048da6051f3b2213cd167660be0d7"
X76_READ_ROUND = 8
#: X76's four looks as its window chain wrote them (``~/.claude/jobs/x35/x76/decide_r<k>.json``, copied byte for
#: byte to ``inputs/``): round -> sha256. Round 8's is X76's STOP record, the one its Amendment 1 cites.
X76_LOOKS = {2: "d2a228e79161aff418f447ae2643df23f5a1746fd313ac323f24b130bf0f4ee2",
             4: "a2f1e0700c31be2196974e6625bbf3045eaa18cce9c923b92eca55507be20e1c",
             6: "823f7e843ba1fef8be50c13d69a2659ff98c285fb7600ba9e7f8a060c786ba70",
             8: "c1b6a92a5c79fe8b59705e34de4064be4573cd7d0a975c688dd69fd533c785fa"}
CANDIDATE_X76, CANDIDATE_X74 = "X76's round-8 finals (620M)", "X74's round-4 finals (460M)"
EXIT_OF_LAUNCH = {LAUNCH_ALLOWED: 0, REFUSED: 3, NOT_LAUNCHED: 4, WAIT: 5}
X76_SPEC = X76_DIR / "read_spec_kakuna.json"
X76_SPEC_SHA256 = "9d56879afede7028a38333bdf0b43fb5a62a71785c3ac7ed042ffd4bcd9534c7"
X76_PREREG = "designs/research_state/measurements/x76_swap_dose_2026-12-12/PREREG.md"
PREREG = "designs/research_state/measurements/x77_swap_dose_2026-12-18/PREREG.md"
#: a probe's verdict file is ``main.x72.probe``'s ``<tag>_probe_verdict.json`` (schema ``<tag>_probe_verdict_v1``): its
#: class is READ from that file, never typed. What identifies X76's probe (target tag ``end2`` = the round-8 final of
#: lineage 7381, slot ``end_s7381`` of X76's slots file) and X77's own (``end3`` = the read final of lineage 7391).
X76_PROBE = {"schema": "x76_probe_verdict_v1", "tag": "end2", "slot": "end_s7381", "prereg": X76_PREREG}
PROBE = {"schema": "x77_probe_verdict_v1", "tag": "end3", "slot": "end_s7391", "prereg": PREREG}
NOT_READ, COMPLETE = "NOT-READ", "COMPLETE"


def cell_var(pairs: int) -> float:
    """One cell's binomial variance at 50 %, pp^2: 2500 / games."""
    return 2500.0 / (2 * pairs)


CELL_VAR_PP2 = cell_var(PAIRS)               # 0.3125


def _mean(xs: Sequence[float]) -> float:
    return math.fsum(xs) / len(xs)


def _var(xs: Sequence[float]) -> float:
    m = _mean(xs)
    return math.fsum((x - m) ** 2 for x in xs) / (len(xs) - 1)


def rect_stat(h: Sequence[Sequence[float]], *, cv: float = CELL_VAR_PP2) -> Dict[str, Any]:
    """X70's statistic on an r x c matrix (pp), with its registered binomial floors: REPORTED, never deciding."""
    r, c = len(h), len(h[0])
    rows = [_mean(line) for line in h]
    cols = [_mean([h[i][j] for i in range(r)]) for j in range(c)]
    raw_r, raw_c = _var(rows), _var(cols)
    s2r, s2c = max(raw_r, cv / c), max(raw_c, cv / r)
    tr, tc = s2r / r, s2c / c
    v = tr + tc
    df = v * v / (tr * tr / (r - 1) + tc * tc / (c - 1))
    d = _mean([x for line in h for x in line]) - 50.0
    q = t_ppf(0.5 + CI_LEVEL / 2.0, df)
    se = math.sqrt(v)
    return {"delta_hat_pp": d, "se_pp": se, "df": df, "t_0.95": q, "interval90_pp": [d - q * se, d + q * se],
            "s2_rows_raw": raw_r, "s2_cols_raw": raw_c, "s2_rows": s2r, "s2_cols": s2c,
            "floor_rows_bound": raw_r < cv / c, "floor_cols_bound": raw_c < cv / r,
            "row_means_pp": rows, "col_means_pp": cols, "shape": [r, c], "cell_var_pp2": cv}


def fixed_stat(h: Sequence[Sequence[float]], *, cv: float = CELL_VAR_PP2) -> Dict[str, Any]:
    """The deciding statistic: the mean of the cells against 50, game noise only (the finals are fixed)."""
    n = sum(len(line) for line in h)
    d = _mean([x for line in h for x in line]) - 50.0
    se = math.sqrt(cv / n)
    return {"delta_hat_pp": d, "se_pp": se, "z_0.95": Z_095, "interval90_pp": [d - Z_095 * se, d + Z_095 * se],
            "cells": n, "cell_var_pp2": cv}


def _shape_problems(h: Sequence[Sequence[float]]) -> List[str]:
    if len(h) != N or any(len(line) != N for line in h):
        return [f"the round cross is {N} x {N}; got {[len(line) for line in h]}"]
    if not all(math.isfinite(x) and 0.0 <= x <= 100.0 for line in h for x in line):
        return ["a cell is not a finite score in [0, 100] pp"]
    return []


def decide_round(h: Sequence[Sequence[float]], inconclusive: Sequence[str] = ()) -> Dict[str, Any]:
    """The class of one look's cross (rows = round k's finals, columns = round k-2's; pp; 4,000 pairs a cell)."""
    reasons: List[str] = list(inconclusive) or _shape_problems(h)
    if reasons:
        return {"outcome": INCONCLUSIVE, "reasons": reasons}
    st = fixed_stat(h)
    lo, hi = st["interval90_pp"]
    near = [name for name, end in (("lower end vs 0", lo), ("upper end vs 0", hi)) if abs(end) <= RULE8_EPS]
    above = lo > 0.0 and "lower end vs 0" not in near
    below = hi < 0.0 and "upper end vs 0" not in near
    seed = rect_stat(h)
    return {"outcome": GAIN if above else LOSS if below else FLAT, "near_boundary": near, **st,
            "reported_lineages_as_a_sample": {k: seed[k] for k in (
                "interval90_pp", "se_pp", "df", "row_means_pp", "col_means_pp", "floor_rows_bound", "floor_cols_bound")}}


def target(k: int) -> int:
    """The registered target step of X77's round ``k`` (0 = X76's round 8)."""
    if k not in range(0, MAX_ROUNDS + 1):
        raise ValueError(f"round {k!r} is not 0..{MAX_ROUNDS}")
    return ROUND0_TARGET + k * ROUND_STEPS


def has_look(k: int) -> bool:
    """Whether a cross is played after X77's round ``k``: after every second round."""
    if isinstance(k, bool) or not isinstance(k, int) or k not in range(1, MAX_ROUNDS + 1):
        raise ValueError(f"round {k!r} is not 1..{MAX_ROUNDS}")
    return k % LOOK_ROUNDS == 0


def kakuna_read(read_round: Optional[int]) -> Optional[bool]:
    """Whether a STOP with this read round is followed by the Kakuna read and the probe (§8.4: only from round 4)."""
    return None if read_round is None else read_round >= MIN_READ_ROUND


def _next(k: int, action: str, arm_label: Optional[str], read_round: Optional[int], **more: Any) -> Dict[str, Any]:
    may = (action == CONTINUE and k >= MIN_READ_ROUND) or (action == STOP and read_round >= MIN_READ_ROUND)
    return {"action": action, "arm_label": arm_label, "read_round": read_round, **more,
            "kakuna_read": kakuna_read(read_round), "kakuna_cells_may_start": bool(may)}


def next_action(k: int, outcome: Optional[str], floor_fired: bool) -> Dict[str, Any]:
    """What follows X77's round ``k`` (1..8). ``outcome`` is the class of the look's cross after an EVEN round, and
    None after an odd round (no cross exists) or when the floor fired (the cross is not played)."""
    look = has_look(k)
    if floor_fired:
        return _next(k, STOP, ENT_FLOOR, k - 1)
    if not look:
        if outcome is not None:
            raise ValueError(f"round {k} has no look: no cross class ({outcome!r}) can follow it")
        return _next(k, CONTINUE, None, None, next_round=k + 1)
    if outcome == LOSS:
        return _next(k, STOP, DOSE_HARM, k - LOOK_ROUNDS)
    if outcome == FLAT:
        return _next(k, STOP, PLATEAU, k)
    if outcome == GAIN:
        if k < MAX_ROUNDS:
            return _next(k, CONTINUE, None, None, next_round=k + 1)
        return _next(k, STOP, CAP, k)
    return _next(k, HOLD, None, None,
                 reason=f"the cross of round {k} is {outcome!r}: nothing is launched, the orchestrator rules")


def swap_end_entropies() -> List[float]:
    """The three banked CE-3d swap forks' end entropies (nats), from CE-3d's banked diagnostics; never retyped."""
    rec = json.loads((CE3D_RECORD / "diag9_ce3d.json").read_text())["summary"]["swap_end_entropy"]
    return [float(rec[f"rb_x35_ce3dswap_s{s}"]) for s in (7321, 7322, 7323)]


def floor_nats(swap_ends: Optional[Sequence[float]] = None) -> float:
    return FLOOR_FRACTION * min(swap_end_entropies() if swap_ends is None else swap_ends)


def floor(stats: Sequence[float], swap_ends: Optional[Sequence[float]] = None) -> Dict[str, Any]:
    """Does the entropy floor fire on these lineages' statistics (nats; 1 to 3 of them, in lineage order)?"""
    xs = [float(x) for x in stats]
    if not 1 <= len(xs) <= N or not all(math.isfinite(x) and x >= 0.0 for x in xs):
        return {"fired": None, "reasons": [f"needs 1 to {N} finite statistics >= 0; got {xs}"]}
    bar = floor_nats(swap_ends)
    near = [i + 1 for i, x in enumerate(xs) if abs(x - bar) <= ENT_EPS_NATS]
    below = [i + 1 for i, x in enumerate(xs) if x < bar - ENT_EPS_NATS]
    return {"fired": bool(below), "below_floor": below, "within_1e-9_of_the_floor": near, "floor_nats": bar,
            "stats_nats": xs}


# ------------------------------------------------------------------------------------------------- the Kakuna verdict
def dose_steps(read_round: int) -> int:
    """The dose between the two blocks' centroids at read round ``read_round`` (4..8): 20M x K."""
    if isinstance(read_round, bool) or not isinstance(read_round, int) or read_round not in range(MIN_READ_ROUND, MAX_ROUNDS + 1):
        raise ValueError(f"read round {read_round!r} is not {MIN_READ_ROUND}..{MAX_ROUNDS} "
                         f"(a read round below {MIN_READ_ROUND} plays no Kakuna game)")
    return read_round * ROUND_STEPS


def per_80m(psi: float, read_round: int) -> float:
    """``late_U``'s psi (or an interval end), in the rule's own units, as pp per 80M of dose: psi x 2 / K."""
    return psi * (2 * 4 * ROUND_STEPS) / (len(ARM_ORDER) * dose_steps(read_round))


def late_psi(means_pp: Sequence[float]) -> float:
    """The contrast ``late_U`` on four arm means (lo1, lo2, hi1, hi2; pp), as the rule computes psi."""
    return math.fsum(LATE[a] * m for a, m in zip(ARM_ORDER, means_pp))


def kakuna_verdict(read_round: int, late_class: str, lo: float, hi: float, step_class: str,
                   probe_class: str) -> Dict[str, Any]:
    """The label and the licences of PREREG §8.3 / §12. ``late_class``, ``lo`` and ``hi`` are ``late_U``'s class and
    interval ends AS THE RECORD HOLDS THEM (the rule's own units); ``step_class`` is ``step_U``'s."""
    dose_steps(read_round)
    probs = []
    if late_class not in KAKUNA_CLASSES or step_class not in KAKUNA_CLASSES:
        probs.append(f"the late_U / step_U classes must be one of {KAKUNA_CLASSES}; got {late_class!r} / {step_class!r}")
    if probe_class not in PROBE_CLASSES:
        probs.append(f"the probe's class must be one of {PROBE_CLASSES}; got {probe_class!r}")
    if not (math.isfinite(lo) and math.isfinite(hi) and lo <= hi):
        probs.append(f"late_U's interval [{lo}, {hi}] is not finite and ordered")
    elif late_class == POSITIVE and not lo > KAKUNA_EPS_PP:
        probs.append(f"late_U is POSITIVE but its lower end is {lo} (not above the {KAKUNA_EPS_PP} band)")
    elif late_class == NEGATIVE and not hi < -KAKUNA_EPS_PP:
        probs.append(f"late_U is NEGATIVE but its upper end is {hi} (not below the {KAKUNA_EPS_PP} band)")
    elif late_class == SPANS and (lo > KAKUNA_EPS_PP or hi < -KAKUNA_EPS_PP):
        probs.append(f"late_U is SPANS-ZERO but [{lo}, {hi}] clears 0 by more than the {KAKUNA_EPS_PP} band")
    if probs:
        return {"label": None, "problems": probs}
    lo80, hi80 = per_80m(lo, read_round), per_80m(hi, read_round)
    near_bar = abs(hi80 - BAR_PP_PER_80M) <= KAKUNA_EPS_PP
    if late_class == POSITIVE:
        label = DOSE_PAYS
    elif late_class == NEGATIVE:
        label = DOSE_HURTS
    elif hi80 < BAR_PP_PER_80M - KAKUNA_EPS_PP:
        label = DOSE_BELOW_BAR
    else:
        label = DOSE_UNRESOLVED
    supersede = (label == DOSE_PAYS and step_class != NEGATIVE
                 and probe_class not in (MORE_EXPLOITABLE, "INCONCLUSIVE", "NOT-READ"))
    return {"label": label, "deciding_contrast": LATE_CONTRAST, "read_round": read_round,
            "at_boundary_of_the_bar": near_bar, "bar_pp_per_80M": BAR_PP_PER_80M, "dose_steps": dose_steps(read_round),
            "interval90_pp_per_80M": [lo80, hi80], "nomination": SUPERSEDE if supersede else KEEP,
            "further_dose_on_kakuna_grounds": {DOSE_PAYS: MAY_REGISTER, DOSE_HURTS: CLOSED, DOSE_BELOW_BAR: CLOSED,
                                               DOSE_UNRESOLVED: NEEDS_METER}[label]}


def spec_sha256() -> str:
    """The sha256 of the registered spec's bytes (what a record of this read carries as ``spec_sha256``)."""
    return hashlib.sha256(SPEC.read_bytes()).hexdigest()


def slot_round(label: str, read_round: int) -> int:
    """The X77 round whose final a slot holds at read round K: ``prev_*`` = K - 1, ``end_*`` = K."""
    return read_round - 1 if label.startswith("prev_") else read_round


def slot_problems(record: Dict[str, Any], slots_doc: Any) -> List[str]:
    """§8.2's check, automatic: the amendment's slots file names a read round 4..8 and one sha256 for each of the six
    slot labels; every slot file the record played carries exactly that sha256, AND ITS RECORDED STEP LIES IN ITS
    ROUND'S WINDOW [target(round), target(round) + 20M): ``prev_*`` in round K - 1's, ``end_*`` in round K's. So a
    slots file that names the wrong read round, or a ``prev`` / ``end`` pair that was swapped, is refused: the read
    round is checked against the files that were played, never taken on trust. A problem is a HOLD, never a read."""
    if not isinstance(slots_doc, dict):
        return ["the slots file is not a JSON object {read_round, slots}"]
    out: List[str] = []
    k = slots_doc.get("read_round")
    if isinstance(k, bool) or not isinstance(k, int) or k not in range(MIN_READ_ROUND, MAX_ROUNDS + 1):
        out.append(f"the slots file's read_round is {k!r}, not {MIN_READ_ROUND}..{MAX_ROUNDS}")
    slots = slots_doc.get("slots")
    if not isinstance(slots, dict) or sorted(slots) != sorted(SLOT_LABELS):
        out.append(f"the slots file names {sorted(slots) if isinstance(slots, dict) else slots!r}, "
                   f"the read's slots are {sorted(SLOT_LABELS)}")
        return out
    models = record.get("models") if isinstance(record.get("models"), dict) else {}
    for lab in SLOT_LABELS:
        mod = models.get(lab) if isinstance(models.get(lab), dict) else {}
        want, got = slots.get(lab), mod.get("sha256")
        if not (isinstance(want, str) and len(want) == 64) or got != want:
            out.append(f"{lab}: the record played sha256 {str(got)[:16]}..., the amendment pins {str(want)[:16]}...")
        if out and out[0].startswith("the slots file's read_round"):
            continue
        step, lo = mod.get("step"), target(slot_round(lab, k))
        if isinstance(step, bool) or not isinstance(step, int) or not lo <= step < lo + ROUND_STEPS:
            out.append(f"{lab}: the record's file is at step {step!r}, outside round {slot_round(lab, k)}'s window "
                       f"[{lo}, {lo + ROUND_STEPS}) that read round {k} gives it")
    return out


def completeness_problems(record: Dict[str, Any]) -> List[str]:
    """A read's record must be of the WHOLE read. ``main.reads record`` itself refuses to write one while a unit is
    uncounted (``record.check``) unless the spec registered a reduced read, which neither X76's nor X77's does; this
    is the second line behind it: ``completeness.class`` must be ``COMPLETE`` (a reduced read says
    ``INCOMPLETE_BY_STOP``) and ``cells_inconclusive`` must be the empty list. An absent field is refused."""
    comp = record.get("completeness")
    cls = comp.get("class") if isinstance(comp, dict) else None
    probs = [] if cls == COMPLETE else [f"the record's completeness is {comp!r}, not class {COMPLETE!r}"]
    if record.get("cells_inconclusive") != []:
        probs.append(f"the record's cells_inconclusive is {record.get('cells_inconclusive')!r}, not the empty list")
    return probs


def probe_class(probe: Any, ident: Dict[str, str], read_round: Any, target_sha256: Any) -> Any:
    """A probe's class, FROM ITS VERDICT FILE: ``(class, [])`` or ``(None, problems)``. ``probe`` is the literal
    ``NOT-READ`` (no verdict exists yet) or the verdict document itself; a class typed on the command line is
    refused. The document must be THE probe of THE read final: the registration's schema and prereg, the target tag,
    not a rehearsal, its round the read round, and its target the ``final_model.zip`` the slots file pins for lineage
    1's read final. So a verdict of another registration, round or file cannot stand in for it."""
    if isinstance(probe, str) and probe == NOT_READ:
        return NOT_READ, []
    if not isinstance(probe, dict):
        return None, [f"the probe's verdict must be the literal {NOT_READ} or the verdict FILE's JSON object: a "
                      f"typed class ({probe!r}) is refused"]
    plan = probe.get("plan") if isinstance(probe.get("plan"), dict) else {}
    cls = probe["cls"].get(ident["tag"]) if isinstance(probe.get("cls"), dict) else None
    checks = (("schema", probe.get("schema"), ident["schema"]), ("prereg", probe.get("prereg"), ident["prereg"]),
              ("target tag", plan.get("tag"), ident["tag"]), ("rehearsal flag", plan.get("rehearsal"), False),
              ("round", probe.get("round"), read_round), ("planned round", plan.get("round"), read_round),
              ("target's sha256", plan.get("target_sha256"), target_sha256))
    probs = [f"the probe verdict's {what} is {got!r}, not {want!r}" for what, got, want in checks
             if got != want or isinstance(got, bool) != isinstance(want, bool)]
    if not isinstance(cls, str) or cls not in PROBE_CLASSES or cls == NOT_READ:
        probs.append(f"the probe verdict's class of {ident['tag']!r} is {cls!r}")
    return (None, probs) if probs else (cls, [])


def verdict_from_record(record: Any, probe: Any, slots_doc: Any) -> Dict[str, Any]:
    """PREREG §8.3 / §12 from the read's RECORD (``python -m main.reads record``, schema ``gen3_read_record_v1``), the
    probe's VERDICT FILE (or the literal ``NOT-READ``) and the amendment's slots file: the read round comes from the
    slots file, the class and interval ends of ``late_U`` and the class of ``step_U`` from ``decision.contrasts`` as
    the rule wrote them, the probe's class from its own verdict. A record of another read, rule or spec, a VOID or
    incomplete record, a contrast whose coefficients are not the registered ones, a slot file that is not the
    amendment's, or a probe verdict that is not of the read final is REFUSED (``label`` None with ``problems``). The
    rule's own INCONCLUSIVE gives NO label: nothing is licensed, nothing closes, and the standing candidate stays
    nominated."""
    if not isinstance(record, dict):
        return {"label": None, "problems": ["the record is not a JSON object"]}
    probs: List[str] = []
    for key, want in (("read", READ_NAME), ("rule", READ_RULE), ("spec_sha256", spec_sha256())):
        if record.get(key) != want:
            probs.append(f"the record's {key} is {record.get(key)!r}, not {want!r}")
    if record.get("void"):
        probs.append(f"the record is VOID: {record.get('void')!r}")
    probs.extend(completeness_problems(record))
    if not probs:
        probs.extend(slot_problems(record, slots_doc))
    probe_cls = None
    if not probs:
        probe_cls, probe_probs = probe_class(probe, PROBE, slots_doc["read_round"], slots_doc["slots"][PROBE["slot"]])
        probs.extend(probe_probs)
    if probs:
        return {"label": None, "problems": probs}
    read_round = int(slots_doc["read_round"])
    dec = record.get("decision") if isinstance(record.get("decision"), dict) else {}
    head = dec.get("decision") if isinstance(dec.get("decision"), dict) else {}
    if head.get("class") == INCONCLUSIVE_READ:
        return {"label": None, "kakuna_read": INCONCLUSIVE_READ, "reasons": head.get("reasons"), "nomination": KEEP,
                "read_round": read_round, "further_dose_on_kakuna_grounds": None,
                "note": "the read is the rule's own INCONCLUSIVE: no label, nothing licensed, nothing closed (PREREG §12)"}
    if head.get("class") != "CLASSIFIED":
        probs.append(f"the record's decision class is {head.get('class')!r}, neither CLASSIFIED nor INCONCLUSIVE")
    contrasts = dec.get("contrasts") if isinstance(dec.get("contrasts"), dict) else {}
    late, step = contrasts.get(LATE_CONTRAST), contrasts.get(STEP_CONTRAST)
    if not probs and not (isinstance(late, dict) and isinstance(step, dict)):
        probs.append(f"the record holds no {LATE_CONTRAST} or no {STEP_CONTRAST}")
    if not probs and late.get("arms") != LATE:
        probs.append(f"the record's {LATE_CONTRAST} coefficients are {late.get('arms')}, not the registered {LATE}")
    if not probs and step.get("arms") != STEP:
        probs.append(f"the record's {STEP_CONTRAST} coefficients are {step.get('arms')}, not the registered {STEP}")
    if not probs:
        try:
            lo, hi, psi = float(late["lo_pp"]), float(late["hi_pp"]), float(late["psi_pp"])
            late_class, step_class = late["class"], step["class"]
        except (KeyError, TypeError, ValueError) as exc:
            probs.append(f"the record's {LATE_CONTRAST} / {STEP_CONTRAST} lacks a class, psi or an interval end: {exc!r}")
    if probs:
        return {"label": None, "problems": probs}
    out = kakuna_verdict(read_round, late_class, lo, hi, step_class, probe_cls)
    if out.get("label") is not None:
        out.update(late_pp_per_80M=per_80m(psi, read_round),
                   late_in_the_rules_own_units={"psi": late["psi_pp"], "interval90": [late["lo_pp"], late["hi_pp"]],
                                                "pp_per_80M_per_unit": per_80m(1.0, read_round)},
                   late_class=late["class"], step_U_class=step["class"], probe_class=probe_cls,
                   interval_excludes_the_bar=bool(out["interval90_pp_per_80M"][1] < BAR_PP_PER_80M - KAKUNA_EPS_PP))
    return out


# ------------------------------------------------------------------------------------------------ the launch condition
def _frozen(path: Path, name: str) -> Any:
    spec = importlib.util.spec_from_file_location(name, path)
    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)
    return mod


def _sha256(path: Path) -> str:
    return hashlib.sha256(path.read_bytes()).hexdigest()


def x76_look_record(k: int) -> Dict[str, Any]:
    """X76's look after its round ``k`` as its chain wrote it (``inputs/x76_decide_r<k>.json``, sha256 checked)."""
    path = HERE / "inputs" / f"x76_decide_r{k}.json"
    if _sha256(path) != X76_LOOKS[k]:
        raise ValueError(f"{path.name} is not the record X76's chain wrote (sha256 {_sha256(path)[:16]}...)")
    return json.loads(path.read_text())


def launch_guards(stop: Any, slots_doc: Any, rule_sha: str, slots_sha: str, spec_sha: str) -> List[str]:
    """The PINNED half of the launch condition, a pure function of what was read from disk: X76's frozen rule, its
    committed slots file and its registered read spec are byte for byte the files this registration pinned; X76's
    chain's stop record says STOP / NOT-AT-PLATEAU-AT-CAP / read round 8 (the arm half of X76's §12); and the slots
    file names read round 8."""
    probs = [f"{name} hashes to {got[:16]}..., not the pinned {want[:16]}..."
             for name, got, want in (("X76's x76_rule.py", rule_sha, X76_RULE_SHA256),
                                     ("X76's slots_K8.json", slots_sha, X76_SLOTS_SHA256),
                                     ("X76's read_spec_kakuna.json", spec_sha, X76_SPEC_SHA256)) if got != want]
    nxt = stop if isinstance(stop, dict) else {}
    if (nxt.get("action"), nxt.get("arm_label"), nxt.get("read_round")) != (STOP, CAP, X76_READ_ROUND):
        probs.append(f"X76's stop record is {stop!r}, not {STOP} / {CAP} / read round {X76_READ_ROUND}")
    if not isinstance(slots_doc, dict) or slots_doc.get("read_round") != X76_READ_ROUND \
            or isinstance(slots_doc.get("read_round"), bool):
        probs.append(f"X76's slots file does not name read round {X76_READ_ROUND}")
    return probs


def read_pinned() -> Tuple[Any, Any, str, str, str]:
    """What :func:`launch_guards` judges, read from disk: X76's stop record's ``next`` block, its slots document,
    and the sha256 of its rule file, its slots file and its read spec. An unreadable input comes back as None or
    as the empty string, which the guards refuse."""
    def sha(path: Path) -> str:
        try:
            return _sha256(path)
        except OSError:
            return ""

    stop, slots_doc = None, None
    try:
        stop = x76_look_record(X76_READ_ROUND).get("next")
    except (OSError, ValueError):
        pass
    try:
        slots_doc = json.loads(X76_SLOTS.read_text())
    except (OSError, ValueError):
        pass
    return stop, slots_doc, sha(X76_RULE), sha(X76_SLOTS), sha(X76_SPEC)


def launch_condition(x76_record: Any, x76_probe: Any, pinned: Optional[Tuple[Any, Any, str, str, str]] = None) -> Dict[str, Any]:
    """PREREG §0: may X77 be launched? A pure function of X76's Kakuna read RECORD and X76's probe VERDICT FILE (or
    the literal ``NOT-READ``), computed BY X76's FROZEN RULE (``verdict_from_record``, with X76's committed
    ``slots_K8.json``): neither X76's label nor its probe's class is typed. Both halves of X76's §12 must hold: its
    arm label ``NOT-AT-PLATEAU-AT-CAP`` with read round 8 (:func:`launch_guards`, on :func:`read_pinned`'s inputs;
    ``pinned`` is given only by the self-check, to route a moved pin through this function) and its Kakuna label
    ``DOSE-PAYS``. X76's probe class is passed through to X76's nomination and names the standing candidate; it does
    not gate the launch. The SIZE of X76's ``late_U`` is never used: ``x76_interval_excludes_the_bar`` is reported
    for the dated line of §0 and decides nothing."""
    stop, slots_doc, rule_sha, slots_sha, spec_sha = read_pinned() if pinned is None else pinned
    probs: List[str] = launch_guards(stop, slots_doc, rule_sha, slots_sha, spec_sha)
    if not isinstance(x76_record, dict):
        probs.append("X76's record is not a JSON object")
    else:
        probs.extend(f"X76's record: {p}" for p in completeness_problems(x76_record))
    if probs:
        return {"launch": REFUSED, "problems": probs}
    cls, probe_probs = probe_class(x76_probe, X76_PROBE, X76_READ_ROUND,
                                   (slots_doc.get("slots") or {}).get(X76_PROBE["slot"]))
    if probe_probs:
        return {"launch": REFUSED, "problems": [f"X76's probe: {p}" for p in probe_probs]}
    x76 = _frozen(X76_RULE, "x76_rule_frozen")
    v = x76.verdict_from_record(x76_record, cls, slots_doc)
    base = {"x76_arm_label": stop["arm_label"], "x76_read_round": X76_READ_ROUND, "x76_probe_class": cls,
            "x76_verdict": v}
    if v.get("problems"):
        return {"launch": REFUSED, "problems": [f"X76's rule refuses the record: {p}" for p in v["problems"]], **base}
    if v.get("label") is None:
        return {"launch": WAIT, "x76_label": None, "standing_candidate": CANDIDATE_X74,
                "note": "X76's read is the rule's own INCONCLUSIVE: no label exists, nothing is launched and "
                        "nothing is retired (PREREG §0)", **base}
    return {"launch": LAUNCH_ALLOWED if v["label"] == x76.DOSE_PAYS else NOT_LAUNCHED, "x76_label": v["label"],
            "x76_nomination": v["nomination"],
            "standing_candidate": CANDIDATE_X76 if v["nomination"] == x76.SUPERSEDE else CANDIDATE_X74,
            "x76_interval_excludes_the_bar": bool(v["interval90_pp_per_80M"][1] < x76.BAR_PP_PER_80M - x76.KAKUNA_EPS_PP),
            **base}


def read_probe_arg(arg: str) -> Tuple[Any, Optional[str]]:
    """A command line's probe argument: the literal ``NOT-READ``, or the path of the probe's verdict file (its JSON
    document and the file's sha256). Anything else, a typed class among it, is no readable file and raises."""
    if arg == NOT_READ:
        return NOT_READ, None
    path = Path(arg)
    return json.loads(path.read_text()), _sha256(path)


def launch_from_files(record_path: str, probe_arg: str, want_sha256: str) -> Dict[str, Any]:
    """:func:`launch_condition` on FILES, as the orchestrator and the window chain run it: X76's record, which must
    hash to ``want_sha256`` (the sha256 §0's dated line and the GO marker carry: the record is identified by its
    content, never by its path alone), and X76's probe verdict file or ``NOT-READ``. The output names both files'
    sha256."""
    try:
        raw = Path(record_path).read_bytes()
        record = json.loads(raw)
    except (OSError, ValueError) as exc:
        return {"launch": REFUSED, "problems": [f"X76's record is missing or not JSON: {exc}"]}
    got = hashlib.sha256(raw).hexdigest()
    if got != want_sha256:
        return {"launch": REFUSED, "problems": [f"X76's record hashes to {got}, not the {want_sha256} that was named"]}
    try:
        probe, probe_sha = read_probe_arg(probe_arg)
    except (OSError, ValueError) as exc:
        return {"launch": REFUSED, "problems": [f"X76's probe must be the literal {NOT_READ} or its verdict file "
                                                f"(a class is never typed): {exc}"]}
    res = launch_condition(record, probe)
    res.update(x76_record_sha256=got, x76_probe_verdict_sha256=probe_sha)
    return res


# -------------------------------------------------------------------------------------------------------- self-check
def self_check() -> Dict[str, Any]:
    probs: List[str] = []
    for path, want in ((X76_RULE, X76_RULE_SHA256), (X76_SLOTS, X76_SLOTS_SHA256)):
        if _sha256(path) != want:
            probs.append(f"{path.name} hashes to {_sha256(path)}, not the pinned {want}")
    x76 = _frozen(X76_RULE, "x76_rule_frozen")
    # 1. the round class, the reported interval, the action table and the floor are X76's frozen rule's, by execution
    if ((MAX_ROUNDS, LOOK_ROUNDS, MIN_READ_ROUND, ROUND_STEPS, N, PAIRS, CI_LEVEL, FLOOR_FRACTION, BAR_PP_PER_80M,
         KAKUNA_EPS_PP, ARM_ORDER, LATE, STEP, READ_RULE)
            != (x76.MAX_ROUNDS, x76.LOOK_ROUNDS, x76.MIN_READ_ROUND, x76.ROUND_STEPS, x76.N, x76.PAIRS, x76.CI_LEVEL,
                x76.FLOOR_FRACTION, x76.BAR_PP_PER_80M, x76.KAKUNA_EPS_PP, x76.ARM_ORDER, x76.LATE, x76.STEP,
                x76.READ_RULE)):
        probs.append("a constant of the rounds, the cross, the floor, the bar or the contrasts is not X76's")
    grid = [[[50.0 + a + 0.37 * i - 0.21 * j for j in range(3)] for i in range(3)]
            for a in (-2.0, -0.5, -0.3066, -0.3064, -0.1, 0.0, 0.1, 0.3064, 0.3066, 0.5, 0.71, 0.81, 1.52, 1.83, 2.0, 2.14)]
    grid += [[[52.0] * 3, [50.5] * 3, [49.6] * 3], [[53.0] * 3, [50.0] * 3, [47.5] * 3], [[51.0] * 3 for _ in range(2)],
             [[float("nan")] * 3 for _ in range(3)]]
    for h in grid:
        ours, theirs = decide_round(h), x76.decide_round(h)
        if json.dumps(ours, sort_keys=True) != json.dumps(theirs, sort_keys=True):
            probs.append(f"decide_round differs from X76's frozen rule on {h}")
    # the action table, every round and every input, by hand AND against X76's frozen rule (the same cap and cadence)
    for k in range(1, MAX_ROUNDS + 1):
        look = k % 2 == 0
        if has_look(k) != look:
            probs.append(f"has_look({k}) is {has_look(k)}")
        for oc, fl in ((None, True), (GAIN, True), (LOSS, False), (FLAT, False), (GAIN, False), (INCONCLUSIVE, False),
                       (None, False)):
            if not look and not fl and oc is not None:
                try:
                    next_action(k, oc, fl)
                    probs.append(f"round {k} has no look but took the cross class {oc}")
                except ValueError:
                    pass
                continue
            ours = next_action(k, oc, fl)
            if fl:
                want = (STOP, ENT_FLOOR, k - 1)
            elif not look:
                want = (CONTINUE, None, None)
            elif oc == LOSS:
                want = (STOP, DOSE_HARM, k - 2)
            elif oc == FLAT:
                want = (STOP, PLATEAU, k)
            elif oc == GAIN:
                want = (CONTINUE, None, None) if k < MAX_ROUNDS else (STOP, CAP, MAX_ROUNDS)
            else:
                want = (HOLD, None, None)
            if (ours["action"], ours["arm_label"], ours["read_round"]) != want:
                probs.append(f"next_action({k}, {oc}, {fl}) = {ours}, not {want}")
            if json.dumps(ours, sort_keys=True) != json.dumps(x76.next_action(k, oc, fl), sort_keys=True):
                probs.append(f"next_action({k}, {oc}, {fl}) differs from X76's frozen rule")
            rr = ours["read_round"]
            if ours["kakuna_read"] != (None if rr is None else rr >= MIN_READ_ROUND):
                probs.append(f"next_action({k}, {oc}, {fl}): kakuna_read {ours['kakuna_read']} at read round {rr}")
            may = (want[0] == CONTINUE and k >= 4) or (want[0] == STOP and rr >= 4)
            if ours["kakuna_cells_may_start"] is not may:
                probs.append(f"next_action({k}, {oc}, {fl}): kakuna_cells_may_start {ours['kakuna_cells_may_start']}")
            if want[0] == CONTINUE and ours.get("next_round") != k + 1:
                probs.append(f"next_action({k}, {oc}, {fl}) does not continue to round {k + 1}")
    # the one decision after which a read is certain: not round 2's CONTINUE (a LOSS at round 4 reads round 2)
    if next_action(2, GAIN, False)["kakuna_cells_may_start"] or not next_action(4, GAIN, False)["kakuna_cells_may_start"]:
        probs.append("kakuna_cells_may_start: round 2's CONTINUE must be False and round 4's True")
    if next_action(4, LOSS, False)["kakuna_read"] or not next_action(6, LOSS, False)["kakuna_read"]:
        probs.append("a LOSS at round 4 reads round 2 (no Kakuna read); a LOSS at round 6 reads round 4 (a read)")
    for bad in (0, 9, True, 2.0):
        try:
            next_action(bad, None, True)
            probs.append(f"round {bad!r} was given an action")
        except ValueError:
            pass
    if floor_nats() != x76.floor_nats() or abs(floor_nats() - 0.5 * 0.4837687760591507) > 1e-15:
        probs.append(f"the floor is {floor_nats()}, X76's is {x76.floor_nats()}")
    for xs in ([0.38, 0.384, 0.377], [0.365, 0.358, 0.365], [0.3421749770641327, 0.3319902181625366, 0.35468674302101133],
               [0.45, 0.2, 0.45], [0.24], [floor_nats(), 0.4, 0.4], [floor_nats() - 2e-9], [], [float("nan")], [0.4] * 4):
        if floor(xs) != x76.floor(xs):
            probs.append(f"floor({xs}) differs from X76's frozen rule")
    # 2. X76's four banked looks, from its chain's own records (inputs/, sha256 pinned): this rule and X76's frozen
    #    one both reproduce each class, interval and action; round 8's is the STOP that licenses X77 on the arm side
    looks = {}
    for k in sorted(X76_LOOKS):
        try:
            rec = x76_look_record(k)
        except (OSError, ValueError) as exc:
            probs.append(f"X76's look {k}: {exc}")
            continue
        got = decide_round([[50.0 + rec["delta_hat_pp"]] * 3 for _ in range(3)])
        if got["outcome"] != rec["outcome"] or any(abs(a - b) > 1e-9 for a, b in zip(got["interval90_pp"], rec["interval90_pp"])):
            probs.append(f"X76's look {k}: {got['outcome']} {got['interval90_pp']} != {rec['outcome']} {rec['interval90_pp']}")
        if x76.next_action(k, rec["outcome"], False) != rec["next"] or next_action(k, rec["outcome"], False) != rec["next"]:
            probs.append(f"X76's look {k}: the recorded action {rec['next']} is not the rule's")
        looks[f"round {k}"] = [rec["outcome"], round(rec["delta_hat_pp"], 3)] + [round(x, 3) for x in rec["interval90_pp"]]
    stop = x76_look_record(X76_READ_ROUND)["next"] if not probs else {}
    if not probs and (stop["action"], stop["arm_label"], stop["read_round"]) != (STOP, CAP, 8):
        probs.append(f"X76's stop record is {stop}")
    half = fixed_stat([[50.0] * 3 for _ in range(3)])["interval90_pp"][1]
    if abs(half - 0.30650) > 5e-6:
        probs.append(f"the deciding half-width is {half}, not 0.30650 pp")
    # 3. the targets and the dose: round 0 is X76's round 8
    if [target(k) for k in range(MAX_ROUNDS + 1)] != [620000170 + 20000000 * k for k in range(9)] or target(8) != 780000170:
        probs.append(f"the targets: {[target(k) for k in range(MAX_ROUNDS + 1)]}")
    if target(0) != x76.target(x76.MAX_ROUNDS):
        probs.append("round 0's target is not X76's round-8 target")
    if [dose_steps(k) for k in range(4, 9)] != [20_000_000 * k for k in range(4, 9)]:
        probs.append(f"the doses: {[dose_steps(k) for k in range(4, 9)]}")
    for bad in (0, 1, 2, 3, 9, True, 4.0):
        try:
            dose_steps(bad)
            probs.append(f"read round {bad!r} was given a dose")
        except ValueError:
            pass
    # 4. late_U: a line of r pp per 80M reads exactly r at every read round; a flat response reads 0; the limit case;
    #    the unit conversion is X76's
    for k in range(MIN_READ_ROUND, MAX_ROUNDS + 1):
        for r in (1.0, 1.25, 1.57, -0.4):
            line = [50.0 + r / 4.0 * x for x in (-1, 0, k - 1, k)]
            if abs(per_80m(late_psi(line), k) - r) > 1e-12:
                probs.append(f"late_U at K = {k}: a {r} pp per 80M line reads {per_80m(late_psi(line), k)}")
            if per_80m(late_psi(line), k) != x76.per_80m(x76.late_psi(line), k):
                probs.append(f"late_U at K = {k}: per_80m differs from X76's frozen rule")
        if abs(per_80m(late_psi([51.3] * 4), k)) > 1e-12:
            probs.append(f"late_U at K = {k}: a flat response does not read 0")
        # X76's round 8 gained g on Kakuna and X77 adds NOTHING (lo1 = -g, the rest level): late_U reads 2 g / K per 80M
        if abs(per_80m(late_psi([50.0 - 0.4, 50.0, 50.0, 50.0]), k) - 2 * 0.4 / k) > 1e-12:
            probs.append(f"late_U at K = {k}: 'X76's round 8 and then flat' is not 2 g / K")
    if sum(LATE.values()) != 0 or sum(STEP.values()) != 0 or tuple(LATE) != ARM_ORDER:
        probs.append("the registered coefficients do not sum to 0, or the arm order is not lo1, lo2, hi1, hi2")
    # 5. the committed spec registers exactly these contrasts, late_U alone as deciding, on these arms and slots; its
    #    two banked arms are X76's read finals at the sha256 of X76's committed slots file and of its archive paths
    spec = json.loads(SPEC.read_text())
    par = spec["decision"]["params"]
    panels = ["forum72", "heldout72_hpfix", "p72"]
    if par["contrasts"].get(LATE_CONTRAST) != {"arms": LATE, "panels": panels}:
        probs.append(f"read_spec_kakuna.json {LATE_CONTRAST}: {par['contrasts'].get(LATE_CONTRAST)}")
    if par["contrasts"].get(STEP_CONTRAST) != {"arms": STEP, "panels": panels}:
        probs.append(f"read_spec_kakuna.json {STEP_CONTRAST}: {par['contrasts'].get(STEP_CONTRAST)}")
    deciding = sorted(set(par["contrasts"]) - set(par["reported_contrasts"]))
    if deciding != [LATE_CONTRAST] or par["level"] != CI_LEVEL or spec["decision"].get("allow_partial_at_stop") is not False:
        probs.append(f"read_spec_kakuna.json: not-reported contrasts {deciding}, level {par['level']}, "
                     f"allow_partial_at_stop {spec['decision'].get('allow_partial_at_stop')}")
    arms = {a: sorted(k for k, m in spec["models"].items() if m["arm"] == a) for a in ARM_ORDER}
    slots = sorted(k for k, m in spec["models"].items() if m["ref"]["kind"] == "final")
    if (sorted(m["arm"] for m in spec["models"].values()) != sorted(a for a in ARM_ORDER for _ in range(N))
            or slots != sorted(SLOT_LABELS) or arms["hi1"] != [f"prev_s{s}" for s in SEEDS]
            or arms["hi2"] != [f"end_s{s}" for s in SEEDS] or arms["lo1"] != [f"lo1_s{s}" for s in X76_SEEDS]
            or arms["lo2"] != [f"lo2_s{s}" for s in X76_SEEDS]):
        probs.append(f"read_spec_kakuna.json: arms {arms}, slots {slots}")
    banked = json.loads(X76_SLOTS.read_text())
    for s in X76_SEEDS:
        for arm, rnd, slot in (("lo1", 7, "prev"), ("lo2", 8, "end")):
            ref = spec["models"][f"{arm}_s{s}"]["ref"]
            want = {"kind": "pinned", "sha256": banked["slots"][f"{slot}_s{s}"],
                    "path": f"/home/goodlad/gen3ai_archive/x76_swap_dose/finals/r{rnd}/rb_x76_swapdose_s{s}/final_model.zip"}
            if ref != want:
                probs.append(f"read_spec_kakuna.json {arm}_s{s}: {ref} is not X76's round-{rnd} archive copy {want}")
    if (spec["read"] != READ_NAME or spec["decision"]["rule"] != READ_RULE
            or spec["anchor"]["kakuna"]["unit_seeds"] != "240-299" or spec["pin"] != json.loads(x76.SPEC.read_text())["pin"]
            or par["games_per_panel"] != 1200 or par["min_games_frac"] != 0.95):
        probs.append("read_spec_kakuna.json: the read name, the rule, the unit seeds, the pin or the game counts")
    if any(m["ref"]["min_step"] != target(MIN_READ_ROUND - (1 if k.startswith("prev") else 0))
           for k, m in spec["models"].items() if m["ref"]["kind"] == "final"):
        probs.append("read_spec_kakuna.json: a slot's min_step is not round 3's (prev) or round 4's (end) target")
    if spec_sha256() != SPEC_SHA256:
        probs.append(f"read_spec_kakuna.json hashes to {spec_sha256()}, not the registered {SPEC_SHA256}")
    # 6. the Kakuna verdict table (in the rule's own units: K / 2 units = 1 pp per 80M, so the bar is 1.25 K / 2),
    #    by hand AND against X76's frozen rule (the label, the nomination and the licence are the same functions)
    def u(k: int, pp80: float) -> float:
        return pp80 * k / 2.0

    cases = {
        "POSITIVE at K 8, step spans, probe passes": ((8, POSITIVE, u(8, 0.5), u(8, 2.2), SPANS, "NOT-MORE-BY-BAR"), DOSE_PAYS, SUPERSEDE, MAY_REGISTER),
        "POSITIVE at K 5, step positive, probe LESS": ((5, POSITIVE, u(5, 0.2), u(5, 2.6), POSITIVE, "LESS-EXPLOITABLE"), DOSE_PAYS, SUPERSEDE, MAY_REGISTER),
        "POSITIVE at K 4, probe UNRESOLVED": ((4, POSITIVE, 0.4, 6.0, SPANS, "UNRESOLVED"), DOSE_PAYS, SUPERSEDE, MAY_REGISTER),
        "POSITIVE whose upper end is under the bar": ((8, POSITIVE, u(8, 0.1), u(8, 1.0), SPANS, "NOT-MORE-BY-BAR"), DOSE_PAYS, SUPERSEDE, MAY_REGISTER),
        "POSITIVE, step NEGATIVE": ((8, POSITIVE, 2.0, 9.0, NEGATIVE, "NOT-MORE-BY-BAR"), DOSE_PAYS, KEEP, MAY_REGISTER),
        "POSITIVE, probe MORE-EXPLOITABLE": ((8, POSITIVE, 2.0, 9.0, SPANS, MORE_EXPLOITABLE), DOSE_PAYS, KEEP, MAY_REGISTER),
        "POSITIVE, probe not read": ((8, POSITIVE, 2.0, 9.0, SPANS, "NOT-READ"), DOSE_PAYS, KEEP, MAY_REGISTER),
        "POSITIVE, probe INCONCLUSIVE": ((8, POSITIVE, 2.0, 9.0, SPANS, "INCONCLUSIVE"), DOSE_PAYS, KEEP, MAY_REGISTER),
        "SPANS at K 8, upper end 1.0 pp per 80M": ((8, SPANS, u(8, -0.4), u(8, 1.0), SPANS, "NOT-MORE-BY-BAR"), DOSE_BELOW_BAR, KEEP, CLOSED),
        "SPANS at K 8, upper end 1.5 pp per 80M": ((8, SPANS, u(8, -0.1), u(8, 1.5), SPANS, "NOT-MORE-BY-BAR"), DOSE_UNRESOLVED, KEEP, NEEDS_METER),
        "SPANS at K 4, upper end 1.2 pp per 80M": ((4, SPANS, -3.0, u(4, 1.2), SPANS, "NOT-READ"), DOSE_BELOW_BAR, KEEP, CLOSED),
        "SPANS at K 4, upper end 1.3 pp per 80M": ((4, SPANS, -3.0, u(4, 1.3), SPANS, "NOT-READ"), DOSE_UNRESOLVED, KEEP, NEEDS_METER),
        "rule 8, upper end exactly the bar": ((8, SPANS, -1.0, u(8, BAR_PP_PER_80M), SPANS, "NOT-MORE-BY-BAR"), DOSE_UNRESOLVED, KEEP, NEEDS_METER),
        "rule 8, upper end 0.004 pp per 80M under the bar": ((8, SPANS, -1.0, u(8, BAR_PP_PER_80M - 0.004), SPANS, "NOT-MORE-BY-BAR"), DOSE_UNRESOLVED, KEEP, NEEDS_METER),
        "upper end 0.006 pp per 80M under the bar": ((8, SPANS, -1.0, u(8, BAR_PP_PER_80M - 0.006), SPANS, "NOT-MORE-BY-BAR"), DOSE_BELOW_BAR, KEEP, CLOSED),
        "AT-BOUNDARY lower end (SPANS at +0.004)": ((8, SPANS, 0.004, 7.0, SPANS, "NOT-MORE-BY-BAR"), DOSE_UNRESOLVED, KEEP, NEEDS_METER),
        "NEGATIVE": ((5, NEGATIVE, -6.0, -0.5, NEGATIVE, "NOT-MORE-BY-BAR"), DOSE_HURTS, KEEP, CLOSED),
    }
    got = {}
    for name, (args, label, nom, further) in cases.items():
        v = kakuna_verdict(*args)
        got[name] = [v.get("label"), v.get("nomination"), v.get("further_dose_on_kakuna_grounds")]
        if got[name] != [label, nom, further] or (name.startswith("rule 8") and not v["at_boundary_of_the_bar"]):
            probs.append(f"verdict {name}: {v}")
        if json.dumps(v, sort_keys=True) != json.dumps(x76.kakuna_verdict(*args), sort_keys=True):
            probs.append(f"verdict {name}: differs from X76's frozen rule")
    for bad in ((0, SPANS, -1.0, 1.0, SPANS, "NOT-READ"), (2, SPANS, -1.0, 1.0, SPANS, "NOT-READ"),
                (3, SPANS, -1.0, 1.0, SPANS, "NOT-READ"), (9, SPANS, -1.0, 1.0, SPANS, "NOT-READ")):
        try:
            kakuna_verdict(*bad)
            probs.append(f"read round {bad[0]} was given a Kakuna verdict")
        except ValueError:
            pass
    for bad in ((8, POSITIVE, -0.1, 3.0, SPANS, "NOT-READ"), (8, NEGATIVE, -3.0, 0.1, SPANS, "NOT-READ"),
                (8, SPANS, 0.2, 3.0, SPANS, "NOT-READ"), (8, "GAIN", 0.2, 3.0, SPANS, "NOT-READ"),
                (8, SPANS, -1.0, 1.0, SPANS, "PASS"), (8, SPANS, 1.0, -1.0, SPANS, "NOT-READ"),
                (8, SPANS, float("nan"), 1.0, SPANS, "NOT-READ")):
        if kakuna_verdict(*bad).get("label") is not None:
            probs.append(f"an inconsistent input was labelled: {bad}")
    # 7. the verdict from a RECORD, the probe's VERDICT FILE and the amendment's slots file: no number and no class is
    #    typed; a foreign record, a record that is not complete, and a probe verdict that is not of the read final are
    #    refused
    sha = {lab: hashlib.sha256(lab.encode()).hexdigest() for lab in SLOT_LABELS}

    def slots_file(k: Any, **over: Any) -> Dict[str, Any]:
        return {"read_round": k, "slots": {**sha, **over}}

    def probe_doc(c: Any, ident: Dict[str, str] = PROBE, k: Any = 8, target: Any = None, **over: Any) -> Dict[str, Any]:
        # a probe verdict in the shape main.x72.probe writes (X74's banked one is read below as the real specimen)
        doc = {"schema": ident["schema"], "prereg": ident["prereg"], "round": k, "cls": {ident["tag"]: c},
               "plan": {"tag": ident["tag"], "rehearsal": False, "round": k,
                        "target_sha256": sha[PROBE["slot"]] if target is None else target}}
        doc.update(over)
        return doc

    def rec(cls: str, psi: float, lo: float, hi: float, step_cls: str = SPANS, k: int = 8, **over: Any) -> Dict[str, Any]:
        # a record whose slot files are rounds k - 1 and k's finals (a final lands a few rollouts past its target)
        doc = {"read": READ_NAME, "rule": READ_RULE, "spec_sha256": spec_sha256(), "void": None,
               "completeness": {"class": COMPLETE}, "cells_inconclusive": [],
               "models": {lab: {"sha256": s, "step": target(slot_round(lab, k)) + 61_234} for lab, s in sha.items()},
               "decision": {"decision": {"class": "CLASSIFIED"}, "contrasts": {
                   LATE_CONTRAST: {"class": cls, "psi_pp": psi, "lo_pp": lo, "hi_pp": hi, "arms": dict(LATE)},
                   STEP_CONTRAST: {"class": step_cls, "psi_pp": 0.1, "lo_pp": -2.0, "hi_pp": 2.2, "arms": dict(STEP)}}}}
        doc.update(over)
        return doc

    passes = probe_doc("NOT-MORE-BY-BAR")
    rec_cases = {
        "K 8, +1.5 pp per 80M [0.5, 2.5]: PAYS, SUPERSEDE": ((rec(POSITIVE, 6.0, 2.0, 10.0), passes, slots_file(8)), DOSE_PAYS, SUPERSEDE),
        "K 8, PAYS, the probe MORE-EXPLOITABLE: KEEP": ((rec(POSITIVE, 6.0, 2.0, 10.0), probe_doc(MORE_EXPLOITABLE), slots_file(8)), DOSE_PAYS, KEEP),
        "K 8, PAYS, the probe INCONCLUSIVE: KEEP": ((rec(POSITIVE, 6.0, 2.0, 10.0), probe_doc("INCONCLUSIVE"), slots_file(8)), DOSE_PAYS, KEEP),
        "K 8, PAYS, the probe not read: KEEP": ((rec(POSITIVE, 6.0, 2.0, 10.0), NOT_READ, slots_file(8)), DOSE_PAYS, KEEP),
        "K 8, upper end 1.5 pp per 80M (6 rule units): UNRESOLVED": ((rec(SPANS, 2.0, -2.0, 6.0), NOT_READ, slots_file(8)), DOSE_UNRESOLVED, KEEP),
        "K 8, upper end 1.0 pp per 80M (4 rule units): BELOW-BAR": ((rec(SPANS, 1.0, -2.0, 4.0), NOT_READ, slots_file(8)), DOSE_BELOW_BAR, KEEP),
        "the same numbers at K 4 (4 rule units = 2 pp per 80M): UNRESOLVED": ((rec(SPANS, 1.0, -2.0, 4.0, k=4), NOT_READ, slots_file(4)), DOSE_UNRESOLVED, KEEP),
        "K 6, PAYS but step_U NEGATIVE": ((rec(POSITIVE, 6.0, 2.0, 10.0, NEGATIVE, k=6), probe_doc("NOT-MORE-BY-BAR", k=6), slots_file(6)), DOSE_PAYS, KEEP),
        "K 5 (an ENT-FLOOR stop in round 6), PAYS": ((rec(POSITIVE, 6.0, 2.0, 10.0, k=5), probe_doc("LESS-EXPLOITABLE", k=5), slots_file(5)), DOSE_PAYS, SUPERSEDE),
    }
    got_rec = {}
    for name, (args, label, nom) in rec_cases.items():
        v = verdict_from_record(*args)
        got_rec[name] = [v.get("label"), v.get("nomination")]
        if got_rec[name] != [label, nom]:
            probs.append(f"record verdict {name}: {v}")
    v = verdict_from_record(rec(POSITIVE, 6.0, 2.0, 10.0), passes, slots_file(8))
    if (abs(v.get("late_pp_per_80M", 0.0) - 1.5) > 1e-12 or v.get("interval90_pp_per_80M") != [0.5, 2.5]
            or v.get("read_round") != 8 or v.get("probe_class") != "NOT-MORE-BY-BAR" or v.get("interval_excludes_the_bar")):
        probs.append(f"record verdict: the per-80M figures are {v}")
    v = verdict_from_record(rec(POSITIVE, 2.0, 0.4, 4.0), passes, slots_file(8))      # PAYS at [0.1, 1.0] pp per 80M
    if v.get("label") != DOSE_PAYS or v.get("interval_excludes_the_bar") is not True:
        probs.append(f"a DOSE-PAYS whose interval lies under the bar is not flagged: {v}")
    inc = verdict_from_record(rec(SPANS, 0.0, -1.0, 1.0, decision={"decision": {"class": "INCONCLUSIVE", "reasons": ["x"]},
                                                                   "contrasts": {}}), NOT_READ, slots_file(8))
    if inc.get("label") is not None or inc.get("nomination") != KEEP or inc.get("kakuna_read") != INCONCLUSIVE_READ:
        probs.append(f"an INCONCLUSIVE record: {inc}")
    good = rec(POSITIVE, 6.0, 2.0, 10.0)
    swapped = rec(POSITIVE, 6.0, 2.0, 10.0)
    for s_ in SEEDS:                                               # the prev / end files exchanged, hashes and all
        swapped["models"][f"prev_s{s_}"], swapped["models"][f"end_s{s_}"] = (
            swapped["models"][f"end_s{s_}"], swapped["models"][f"prev_s{s_}"])
    swapped_slots = {"read_round": 8, "slots": {lab: swapped["models"][lab]["sha256"] for lab in SLOT_LABELS}}
    no_step = rec(POSITIVE, 6.0, 2.0, 10.0)
    del no_step["models"]["end_s7391"]["step"]
    no_ends = rec(POSITIVE, 6.0, 2.0, 10.0)
    del no_ends["decision"]["contrasts"][LATE_CONTRAST]["lo_pp"]
    wrong_coef = rec(POSITIVE, 6.0, 2.0, 10.0)
    wrong_coef["decision"]["contrasts"][LATE_CONTRAST]["arms"]["hi2"] = 2
    wrong_model = rec(POSITIVE, 6.0, 2.0, 10.0)
    wrong_model["models"]["end_s7392"] = {"sha256": "0" * 64}
    x76_steps = rec(POSITIVE, 6.0, 2.0, 10.0)                       # X76's own slot files' steps under X77's labels
    for lab in SLOT_LABELS:
        x76_steps["models"][lab]["step"] = x76.target(x76.slot_round(lab, 8)) + 61_234
    no_completeness = rec(POSITIVE, 6.0, 2.0, 10.0)
    del no_completeness["completeness"]
    x74_verdict = json.loads((X76_DIR.parent / "x74_swap_dose_2026-12-04" / "record" / "probe_verdict.json").read_text())
    refused = {
        "X76's read": (rec(POSITIVE, 6.0, 2.0, 10.0, read=x76.READ_NAME), NOT_READ, slots_file(8)),
        "X76's spec": (rec(POSITIVE, 6.0, 2.0, 10.0, spec_sha256=x76.SPEC_SHA256), NOT_READ, slots_file(8)),
        "another rule": (rec(POSITIVE, 6.0, 2.0, 10.0, rule="d1"), NOT_READ, slots_file(8)),
        "a VOID record": (rec(POSITIVE, 6.0, 2.0, 10.0, void={"why": "x"}), NOT_READ, slots_file(8)),
        "a record of a reduced read": (rec(POSITIVE, 6.0, 2.0, 10.0, completeness={"class": "INCOMPLETE_BY_STOP"}), NOT_READ, slots_file(8)),
        "a record with no completeness block": (no_completeness, NOT_READ, slots_file(8)),
        "a record with an inconclusive cell": (rec(POSITIVE, 6.0, 2.0, 10.0, cells_inconclusive=["end_s7391/forum72"]), NOT_READ, slots_file(8)),
        "a record that is not an object": ([good], NOT_READ, slots_file(8)),
        "X74's banked record": (json.loads((X76_DIR.parent / "x74_swap_dose_2026-12-04" / "record" / "kakuna_read.json").read_text()), NOT_READ, slots_file(8)),
        "coefficients that are not the registered ones": (wrong_coef, NOT_READ, slots_file(8)),
        "a slot file the amendment does not pin": (wrong_model, NOT_READ, slots_file(8)),
        "a slots file with another sha256": (good, NOT_READ, slots_file(8, prev_s7391="f" * 64)),
        "a slots file missing a label": (good, NOT_READ, {"read_round": 8, "slots": {k: s for k, s in sha.items() if k != "end_s7393"}}),
        "X76's slots file": (good, NOT_READ, banked),
        "slot files at X76's steps (600M, 620M)": (x76_steps, NOT_READ, slots_file(8)),
        "read round 3 in the slots file": (good, NOT_READ, slots_file(3)),
        "a slots file that names read round 8 for round-3 and round-4 files": (rec(SPANS, 1.0, -2.0, 4.0, k=4), NOT_READ, slots_file(8)),
        "a slots file that names read round 4 for round-7 and round-8 files": (good, NOT_READ, slots_file(4)),
        "the prev and end files swapped": (swapped, NOT_READ, swapped_slots),
        "a slot file with no recorded step": (no_step, NOT_READ, slots_file(8)),
        "a CLASSIFIED record whose late_U has no interval end": (no_ends, NOT_READ, slots_file(8)),
        "read round 9 in the slots file": (good, NOT_READ, slots_file(9)),
        "a read round that is not an integer": (good, NOT_READ, slots_file("8")),
        "no slots file": (good, NOT_READ, None),
        "a probe class typed instead of the verdict file": (good, "NOT-MORE-BY-BAR", slots_file(8)),
        "a probe verdict of another round": (good, probe_doc("NOT-MORE-BY-BAR", k=6), slots_file(8)),
        "a probe verdict of another final (lineage 7392's)": (good, probe_doc("NOT-MORE-BY-BAR", target=sha["end_s7392"]), slots_file(8)),
        "a probe verdict of the round before (the prev file)": (good, probe_doc("NOT-MORE-BY-BAR", target=sha["prev_s7391"]), slots_file(8)),
        "X76's probe verdict": (good, probe_doc("NOT-MORE-BY-BAR", X76_PROBE), slots_file(8)),
        "X74's banked probe verdict": (good, x74_verdict, slots_file(8)),
        "a rehearsal's probe verdict": (good, probe_doc("NOT-MORE-BY-BAR", plan={"tag": PROBE["tag"], "rehearsal": True, "round": 8, "target_sha256": sha[PROBE["slot"]]}), slots_file(8)),
        "a probe verdict with no class of end3": (good, probe_doc("NOT-MORE-BY-BAR", cls={"end2": "NOT-MORE-BY-BAR"}), slots_file(8)),
        "a probe verdict whose class is NOT-READ": (good, probe_doc(NOT_READ), slots_file(8)),
    }
    for name, (doc, pr, sl) in refused.items():
        v = verdict_from_record(doc, pr, sl)
        if v.get("label") is not None or not v.get("problems"):
            probs.append(f"record verdict labelled {name}: {v}")
    # the probe-verdict reader on a REAL verdict file of the shared probe code: X74's banked one, under X74's identity
    x74_ident = {"schema": "x74_probe_verdict_v1", "tag": "end",
                 "prereg": "designs/research_state/measurements/x74_swap_dose_2026-12-04/PREREG.md"}
    x74_target = "8638213219123338c61b6ad488a6e23200c2a32bf66ea548a90b1e16b0a77b18"      # X74's lineage-1 round-4 final
    if probe_class(x74_verdict, x74_ident, 4, x74_target) != ("NOT-MORE-BY-BAR", []):
        probs.append(f"X74's banked probe verdict does not read as NOT-MORE-BY-BAR: {probe_class(x74_verdict, x74_ident, 4, x74_target)}")
    if probe_class(x74_verdict, x74_ident, 3, x74_target)[0] is not None or probe_class(x74_verdict, x74_ident, 4, "0" * 64)[0] is not None:
        probs.append("X74's banked probe verdict was accepted for another round or another target")
    # 8. THE LAUNCH CONDITION (PREREG §0), on synthetic X76 records and probe verdicts that carry X76's REAL committed
    #    slot sha256 and its registered spec's sha256, so X76's frozen rule accepts them: every label, every probe class,
    #    no label, refusals; then the pinned guards, each fired alone
    def x76_rec(cls: str, psi: float, lo: float, hi: float, step_cls: str = SPANS, **over: Any) -> Dict[str, Any]:
        doc = {"read": x76.READ_NAME, "rule": x76.READ_RULE, "spec_sha256": x76.spec_sha256(), "void": None,
               "completeness": {"class": COMPLETE}, "cells_inconclusive": [],
               "models": {lab: {"sha256": banked["slots"][lab], "step": x76.target(x76.slot_round(lab, 8)) + 61_234}
                          for lab in x76.SLOT_LABELS},
               "decision": {"decision": {"class": "CLASSIFIED"}, "contrasts": {
                   LATE_CONTRAST: {"class": cls, "psi_pp": psi, "lo_pp": lo, "hi_pp": hi, "arms": dict(x76.LATE)},
                   STEP_CONTRAST: {"class": step_cls, "psi_pp": 0.1, "lo_pp": -2.0, "hi_pp": 2.2, "arms": dict(x76.STEP)}}}}
        doc.update(over)
        return doc

    def x76_probe(c: Any, **over: Any) -> Dict[str, Any]:
        return probe_doc(c, X76_PROBE, 8, banked["slots"][X76_PROBE["slot"]], **over)

    pays, x76_bad = x76_rec(POSITIVE, 6.0, 2.0, 10.0), x76_rec(POSITIVE, 6.0, 2.0, 10.0)
    x76_bad["models"]["end_s7381"]["sha256"] = "0" * 64
    x76_early = x76_rec(POSITIVE, 6.0, 2.0, 10.0)
    del x76_early["completeness"]
    ok_probe = x76_probe("NOT-MORE-BY-BAR")
    launch_cases = {
        "DOSE-PAYS, probe NOT-MORE-BY-BAR": ((pays, ok_probe), LAUNCH_ALLOWED, DOSE_PAYS, CANDIDATE_X76),
        "DOSE-PAYS, probe LESS-EXPLOITABLE": ((pays, x76_probe("LESS-EXPLOITABLE")), LAUNCH_ALLOWED, DOSE_PAYS, CANDIDATE_X76),
        "DOSE-PAYS, probe UNRESOLVED": ((pays, x76_probe("UNRESOLVED")), LAUNCH_ALLOWED, DOSE_PAYS, CANDIDATE_X76),
        "DOSE-PAYS, probe MORE-EXPLOITABLE": ((pays, x76_probe(MORE_EXPLOITABLE)), LAUNCH_ALLOWED, DOSE_PAYS, CANDIDATE_X74),
        "DOSE-PAYS, probe INCONCLUSIVE": ((pays, x76_probe("INCONCLUSIVE")), LAUNCH_ALLOWED, DOSE_PAYS, CANDIDATE_X74),
        "DOSE-PAYS, probe NOT-READ": ((pays, NOT_READ), LAUNCH_ALLOWED, DOSE_PAYS, CANDIDATE_X74),
        "DOSE-PAYS, step_U NEGATIVE": ((x76_rec(POSITIVE, 6.0, 2.0, 10.0, NEGATIVE), ok_probe), LAUNCH_ALLOWED, DOSE_PAYS, CANDIDATE_X74),
        "DOSE-PAYS with an upper end under the bar": ((x76_rec(POSITIVE, 2.0, 0.4, 4.0), ok_probe), LAUNCH_ALLOWED, DOSE_PAYS, CANDIDATE_X76),
        "DOSE-BELOW-BAR (upper end 1.0 pp per 80M)": ((x76_rec(SPANS, 1.0, -2.0, 4.0), ok_probe), NOT_LAUNCHED, DOSE_BELOW_BAR, CANDIDATE_X74),
        "DOSE-UNRESOLVED (upper end 1.5 pp per 80M)": ((x76_rec(SPANS, 2.0, -2.0, 6.0), ok_probe), NOT_LAUNCHED, DOSE_UNRESOLVED, CANDIDATE_X74),
        "DOSE-UNRESOLVED at the bar's boundary (rule 8)": ((x76_rec(SPANS, 2.0, -1.0, u(8, BAR_PP_PER_80M)), NOT_READ), NOT_LAUNCHED, DOSE_UNRESOLVED, CANDIDATE_X74),
        "DOSE-HURTS": ((x76_rec(NEGATIVE, -6.0, -10.0, -2.0, NEGATIVE), ok_probe), NOT_LAUNCHED, DOSE_HURTS, CANDIDATE_X74),
        "X76's read INCONCLUSIVE (no label)": ((x76_rec(SPANS, 0.0, -1.0, 1.0, decision={"decision": {"class": "INCONCLUSIVE", "reasons": ["x"]}, "contrasts": {}}), NOT_READ), WAIT, None, CANDIDATE_X74),
        "REFUSED: X77's own record": ((rec(POSITIVE, 6.0, 2.0, 10.0), NOT_READ), REFUSED, None, None),
        "REFUSED: X74's banked record": ((json.loads((X76_DIR.parent / "x74_swap_dose_2026-12-04" / "record" / "kakuna_read.json").read_text()), NOT_READ), REFUSED, None, None),
        "REFUSED: a slot file X76's amendment does not pin": ((x76_bad, NOT_READ), REFUSED, None, None),
        "REFUSED: a VOID record": ((x76_rec(POSITIVE, 6.0, 2.0, 10.0, void={"why": "x"}), NOT_READ), REFUSED, None, None),
        "REFUSED: a record with no completeness block": ((x76_early, NOT_READ), REFUSED, None, None),
        "REFUSED: a record with an inconclusive cell": ((x76_rec(POSITIVE, 6.0, 2.0, 10.0, cells_inconclusive=["end_s7381/p72"]), NOT_READ), REFUSED, None, None),
        "REFUSED: a record of a reduced read": ((x76_rec(POSITIVE, 6.0, 2.0, 10.0, completeness={"class": "INCOMPLETE_BY_STOP"}), NOT_READ), REFUSED, None, None),
        "REFUSED: a record that is not an object": (([], NOT_READ), REFUSED, None, None),
        "REFUSED: a POSITIVE whose lower end is not above 0": ((x76_rec(POSITIVE, 6.0, -0.1, 10.0), NOT_READ), REFUSED, None, None),
        "REFUSED: a probe class typed instead of the verdict file": ((pays, "NOT-MORE-BY-BAR"), REFUSED, None, None),
        "REFUSED: a probe class that is not one": ((pays, x76_probe("PASS")), REFUSED, None, None),
        "REFUSED: X77's own probe verdict": ((pays, probe_doc("NOT-MORE-BY-BAR")), REFUSED, None, None),
        "REFUSED: X74's banked probe verdict": ((pays, x74_verdict), REFUSED, None, None),
        "REFUSED: X76's probe verdict of another round": ((pays, x76_probe("NOT-MORE-BY-BAR", round=6)), REFUSED, None, None),
        "REFUSED: X76's probe verdict of another final": ((pays, probe_doc("NOT-MORE-BY-BAR", X76_PROBE, 8, banked["slots"]["end_s7382"])), REFUSED, None, None),
    }
    got_launch = {}
    for name, (args, want, label, cand) in launch_cases.items():
        res = launch_condition(*args)
        got_launch[name] = [res.get("launch"), res.get("x76_label"), res.get("standing_candidate")]
        if got_launch[name] != [want, label, cand] or (want == REFUSED) != bool(res.get("problems")):
            probs.append(f"launch condition {name}: {res}")
    flagged = launch_condition(x76_rec(POSITIVE, 2.0, 0.4, 4.0), ok_probe)
    if flagged.get("x76_interval_excludes_the_bar") is not True or launch_condition(pays, ok_probe).get("x76_interval_excludes_the_bar") is not False:
        probs.append("x76_interval_excludes_the_bar is not True for [0.1, 1.0] and False for [0.5, 2.5] pp per 80M")
    if sorted(EXIT_OF_LAUNCH) != sorted((LAUNCH_ALLOWED, NOT_LAUNCHED, WAIT, REFUSED)) or len(set(EXIT_OF_LAUNCH.values())) != 4 \
            or EXIT_OF_LAUNCH[LAUNCH_ALLOWED] != 0:
        probs.append(f"the launch condition's exit codes: {EXIT_OF_LAUNCH}")
    # the pinned guards, a pure function: all good on the pinned inputs; each input moved ALONE is refused
    good_stop = {"action": STOP, "arm_label": CAP, "read_round": X76_READ_ROUND}
    pins = (X76_RULE_SHA256, X76_SLOTS_SHA256, X76_SPEC_SHA256)
    guard_cases = {
        "the pinned inputs": ((good_stop, banked, *pins), 0),
        "the files on disk": ((stop, banked, _sha256(X76_RULE), _sha256(X76_SLOTS), _sha256(X76_SPEC)), 0),
        "X76's rule file changed": ((good_stop, banked, "0" * 64, pins[1], pins[2]), 1),
        "X76's slots file changed": ((good_stop, banked, pins[0], "0" * 64, pins[2]), 1),
        "X76's read spec changed": ((good_stop, banked, pins[0], pins[1], "0" * 64), 1),
        "a stop record that reads PLATEAU-AT-REACH": (({**good_stop, "arm_label": PLATEAU}, banked, *pins), 1),
        "a stop record with read round 6": (({**good_stop, "read_round": 6}, banked, *pins), 1),
        "a record that CONTINUEs": (({"action": CONTINUE, "arm_label": None, "read_round": None}, banked, *pins), 1),
        "no stop record": ((None, banked, *pins), 1),
        "a slots file of read round 6": ((good_stop, {**banked, "read_round": 6}, *pins), 1),
        "no slots file": ((good_stop, None, *pins), 1),
        "everything moved": (({}, {}, "0" * 64, "1" * 64, "2" * 64), 5),
    }
    got_guards = {}
    for name, (args, n_problems) in guard_cases.items():
        got_guards[name] = len(launch_guards(*args))
        if got_guards[name] != n_problems:
            probs.append(f"launch guards, {name}: {launch_guards(*args)}")
    if x76.spec_sha256() != X76_SPEC_SHA256 or x76.SPEC_SHA256 != X76_SPEC_SHA256:
        probs.append("X76's read spec is not the one its rule registered")
    # ... and THROUGH the launch condition: the same DOSE-PAYS record is allowed on the pinned inputs and refused when
    # any one of them is moved (so the function cannot stop calling its guards unnoticed)
    got_routed = {}
    for name, (args, n_problems) in guard_cases.items():
        res = launch_condition(pays, ok_probe, pinned=args)
        got_routed[name] = res.get("launch")
        if got_routed[name] != (LAUNCH_ALLOWED if n_problems == 0 else REFUSED) or len(res.get("problems", [])) != n_problems:
            probs.append(f"launch condition on {name}: {res.get('launch')} with {res.get('problems')}")
    if read_pinned() != (stop, banked, *pins):
        probs.append("read_pinned() does not return the pinned inputs from disk")
    try:
        from main.b1.kakuna_rule import EPS_PP
        if float(EPS_PP) != KAKUNA_EPS_PP:
            probs.append(f"main.b1.kakuna_rule.EPS_PP is {EPS_PP}, not {KAKUNA_EPS_PP}")
    except ImportError as exc:                                      # the registration's own check needs the rule's code
        probs.append(f"main.b1.kakuna_rule is not importable: {exc}")
    return {"self_check": "OK" if not probs else "MISMATCH", "problems": probs,
            "x76_frozen_rule_matrices_compared": len(grid), "x76_frozen_rule_sha256": _sha256(X76_RULE),
            "x76_banked_looks": looks, "x76_stop_record": stop,
            "deciding_half_width_pp": half, "floor_nats": floor_nats(),
            "targets": {f"round {k}": target(k) for k in range(MAX_ROUNDS + 1)},
            "dose_steps": {f"read round {k}": dose_steps(k) for k in range(MIN_READ_ROUND, MAX_ROUNDS + 1)},
            "late_U": {"arms": LATE, "pp_per_80M_per_rule_unit": {f"read round {k}": per_80m(1.0, k)
                                                                  for k in range(MIN_READ_ROUND, MAX_ROUNDS + 1)}},
            "bar_pp_per_80M": BAR_PP_PER_80M, "verdict_cases": got, "record_verdict_cases": got_rec,
            "refused_records": sorted(refused), "launch_condition_cases": got_launch,
            "launch_guard_problems": got_guards, "launch_condition_on_each_guard_case": got_routed,
            "spec_sha256": spec_sha256()}


# ----------------------------------------------------------------------------------------------- operating characteristics
#: per-round true gains (pp), X77's round 1..8; a look's true gain is the sum of its two rounds'. X76's four looks
#: read +2.14, +2.10, +2.06, +1.83 pp per 40M (inputs/x76_decide_r*.json), so its last look is 0.9 a round.
GAIN_PATHS = {"no gain": (0.0,) * 8,
              "0.9 every round (X76's last look, held)": (0.9,) * 8,
              "0.85, 0.85, 0.8, 0.8, 0.75, 0.75, 0.7, 0.7 (X76's fade, -0.1 pp a look)": (0.85, 0.85, 0.8, 0.8, 0.75, 0.75, 0.7, 0.7),
              "0.7, 0.7, 0.45, 0.45, 0.25, 0.25, 0.1, 0.1 (a fast fade)": (0.7, 0.7, 0.45, 0.45, 0.25, 0.25, 0.1, 0.1),
              "0.5 every round": (0.5,) * 8,
              "0.25 every round": (0.25,) * 8,
              "0.9, 0.9, then nothing": (0.9, 0.9, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0),
              "0.9, 0.9, 0.9, 0.9, then harm": (0.9, 0.9, 0.9, 0.9, -1.0, -1.0, -1.0, -1.0),
              "harm at once": (-1.0,) * 8}
#: (sigma_L, sigma_F, tau) in pp: a lineage's persistent strength (cancels between a row and its own column), one
#: round's fresh fork-to-fork spread, a final-by-final interaction: X72's, X74's and X76's chain scenarios,
#: unchanged
CHAIN_SCENARIOS = ((0.0, 0.3, 0.0), (0.5, 0.5, 0.0), (0.0, 1.0, 0.0))
SIG_E_1000 = 1.05                            # the cell noise banked 1,000-pair crosses measured (X70's figure)
HALF_FIXED = Z_095 * math.sqrt(CELL_VAR_PP2 / (N * N))   # 0.3065 pp: the deciding half-width


def simulate(reps: int = 50000, seed: int = 20261218, look: int = LOOK_ROUNDS) -> Dict[str, Any]:
    """X72's chain model as X76 ran it, unchanged, over eight rounds with a look after every second: the
    strength of lineage i's round-k final is G_k + a_i + u_ik, a ~ N(0, sig_L^2) persistent, u ~ N(0, sig_F^2) fresh
    at each look; a cell is 50 + row - column + e, e ~ N(0, 1.05^2 * 1000 / pairs + tau^2). Score is taken linear
    in strength. A look's true gain is the sum of its two rounds' gains. ``look`` = 4 is the COMPARISON of PREREG
    §3.1 (a look after every fourth round): never the registered rule."""
    import numpy as np

    rng = np.random.default_rng(seed)
    chains = []
    for sig_l, sig_f, tau in CHAIN_SCENARIOS:
        sig_cell = math.sqrt(SIG_E_1000 ** 2 * 1000.0 / PAIRS + tau ** 2)
        for name, gains in GAIN_PATHS.items():
            a = rng.normal(0, sig_l, (reps, N))
            prev = a + rng.normal(0, sig_f, (reps, N))
            alive = np.ones(reps, dtype=bool)
            stop_round = np.zeros(reps, dtype=int)
            read_round = np.zeros(reps, dtype=int)
            label = np.zeros(reps, dtype=int)                 # 1 PLATEAU, 2 DOSE-HARM, 3 CAP
            for k in range(look, MAX_ROUNDS + 1, look):                     # a look after rounds 2, 4, 6, 8
                g = sum(gains[k - look:k])                                  # the look's true gain: two rounds' dose
                cur = a + rng.normal(0, sig_f, (reps, N))
                base = cur[:, :, None] - prev[:, None, :] + rng.normal(0, sig_cell, (reps, N, N))
                m = base.mean(axis=(1, 2))
                gain, loss = (m + g - HALF_FIXED) > 0, (m + g + HALF_FIXED) < 0
                ends = alive & (~gain | (k == MAX_ROUNDS))
                stop_round[ends] = k
                label[ends & ~gain & ~loss] = 1
                label[ends & loss] = 2
                label[ends & gain] = 3
                read_round[ends] = np.where(loss[ends], k - look, k)
                alive &= gain & (k < MAX_ROUNDS)
                prev = cur
            chains.append({"sigma_L": sig_l, "sigma_F": sig_f, "tau": tau, "path": name, "gains_pp": list(gains),
                           "p_stop_after_round": [round(float((stop_round == k).mean()), 3)
                                                  for k in range(look, MAX_ROUNDS + 1, look)],
                           "p_read_round": [round(float((read_round == k).mean()), 3)
                                            for k in range(0, MAX_ROUNDS + 1, look)],
                           "p_kakuna_read": round(float((read_round >= MIN_READ_ROUND).mean()), 3),
                           "p_plateau": round(float((label == 1).mean()), 3), "p_dose_harm": round(float((label == 2).mean()), 3),
                           "p_cap": round(float((label == 3).mean()), 3),
                           "mean_rounds": round(float(stop_round.mean()), 2),
                           "mean_training_gpu_h": round(float(stop_round.mean()) * GPU_H_A_ROUND, 1)})
    return {"reps": reps, "seed": seed, "pairs": PAIRS, "sigma_e_at_1000_pairs": SIG_E_1000, "look": look,
            "chains": chains}


def _print_sim(res: Dict[str, Any]) -> None:
    look = res["look"]
    if look != LOOK_ROUNDS:
        print(f"COMPARISON, NOT THE REGISTERED RULE: a look after every {look} round(s) (PREREG §3.1)")
    print(f"THE CHAIN of at most {MAX_ROUNDS} rounds, a look after every {look} (CONTINUE iff GAIN; deciding "
          f"half-width {HALF_FIXED:.4f} pp), "
          f"{GPU_H_A_ROUND} GPU-h of training a round; reps {res['reps']}, rng {res['seed']}; cell noise SD "
          f"{res['sigma_e_at_1000_pairs']} pp at 1,000 pairs (x sqrt(1000 / {res['pairs']})), plus tau")
    print("sig_L  sig_F   tau  path (true gain a round, pp)                               P(stop after each look)   "
          "P(read round 0 and each look's round)   P(a Kakuna read: read round >= 4)  P(PLATEAU-AT-REACH)  P(DOSE-HARM)  P(CAP)  "
          "mean rounds  mean GPU-h")
    for c in res["chains"]:
        print(f"{c['sigma_L']:>5.2f}  {c['sigma_F']:>5.2f}  {c['tau']:>4.2f}  {c['path']:<58} "
              + " / ".join(f"{p:.3f}" for p in c["p_stop_after_round"]) + "   "
              + " / ".join(f"{p:.3f}" for p in c["p_read_round"])
              + f"   {c['p_kakuna_read']:.3f}   {c['p_plateau']:.3f}  {c['p_dose_harm']:.3f}  {c['p_cap']:.3f}  "
                f"{c['mean_rounds']:.2f}  {c['mean_training_gpu_h']:.1f}")


def main(argv: Sequence[str]) -> int:
    cmd = argv[1] if len(argv) > 1 else "self-check"
    if cmd == "self-check":
        res = self_check()
        print(json.dumps(res, indent=1))
        return 0 if res["self_check"] == "OK" else 1
    if cmd == "simulate" and len(argv) in (2, 3):
        _print_sim(simulate(look=int(argv[2]) if len(argv) == 3 else LOOK_ROUNDS))
        return 0
    if cmd in ("after-round", "floor-stop") and len(argv) == 3:
        try:
            k = int(argv[2])
            if cmd == "after-round" and has_look(k):
                raise ValueError(f"round {k} has a look: its action is decide-round's, from the cross")
            nxt = next_action(k, None, cmd == "floor-stop")
        except ValueError as exc:
            print(f"REFUSED: {exc}", file=sys.stderr)
            return 2
        print(json.dumps({"round": k, "target_step": target(k), "look": False, "floor_fired": cmd == "floor-stop",
                          "next": nxt}, indent=1))
        return 0
    if cmd == "decide-round" and len(argv) == 4:
        try:
            k = int(argv[2])
            if not has_look(k):
                raise ValueError(f"round {k} has no look: no cross is played after it (use after-round)")
        except ValueError as exc:
            print(f"REFUSED: {exc}", file=sys.stderr)
            return 2
        d = decide_round(json.loads(Path(argv[3]).read_text())["h_pp"])
        print(json.dumps({"round": k, "target_step": target(k), "look": True, **d,
                          "next": next_action(k, d["outcome"], False)}, indent=1))
        return 0
    if cmd == "floor" and 3 <= len(argv) <= 2 + N:
        res = floor([float(x) for x in argv[2:]])
        print(json.dumps(res, indent=1))
        return 0 if res["fired"] is not None else 1
    if cmd == "launch-condition" and len(argv) == 5:
        res = launch_from_files(argv[2], argv[3], argv[4])
        print(json.dumps(res, indent=1))
        return EXIT_OF_LAUNCH[res["launch"]]
    if cmd == "verdict" and len(argv) == 5:
        try:
            record, slots_doc = json.loads(Path(argv[2]).read_text()), json.loads(Path(argv[4]).read_text())
            probe, _ = read_probe_arg(argv[3])
        except (OSError, ValueError) as exc:
            print(json.dumps({"label": None, "problems": [f"REFUSED: an input file is missing or not JSON (the probe is "
                                                          f"the literal {NOT_READ} or its verdict file): {exc}"]}, indent=1))
            return 3
        res = verdict_from_record(record, probe, slots_doc)
        print(json.dumps(res, indent=1))
        return 0 if res.get("label") is not None or res.get("kakuna_read") == INCONCLUSIVE_READ else 3
    print(__doc__)
    return 2


if __name__ == "__main__":
    sys.exit(main(sys.argv))
