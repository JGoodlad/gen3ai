"""X76, the swap lineages carried past 460M under an fp32 trunk, toward their plateau, and the NEW dose read on
Kakuna: THE STOP RULE of the rounds, THE ENTROPY FLOOR, and THE KAKUNA VERDICT (PREREG §6, §7, §8.3, §12).

A frozen record of one registration, never a tool. It reads no game and no run: ``decide-round`` takes a matrix a
cross reader hands it, ``floor`` takes entropies a diagnostics reader hands it, ``verdict`` takes the Kakuna read's
record, the probe's class and the planned amendment's slots file.

THE ROUNDS. X76's round k (k = 1..8) carries the three lineages from 460M + 20M (k - 1) to 460M + 20M k. Round 0 is
X74's round 4: the three finals ``rb_x74_swapdose_s7371..s7373`` at 460M, the networks nominated to the owner.

THE CROSS AND ITS CLASS ARE X72's, UNCHANGED (``../x72_swap_plateau_2026-11-25/x72_rule.py``; the self-check runs
that frozen file beside this one on a grid of matrices and requires equal classes and intervals). WHAT CHANGES IS
WHEN IT IS PLAYED: X76 looks after every SECOND round (rounds 2, 4, 6, 8), and the three round-k finals (rows) play
the three round-(k-2) finals (columns), 9 cells x 4,000 mirrored pairs, both sides greedy; ``h[i][j]`` is row i's
score against column j in pp. So a look's D is the gain of 40M of dose, where X72's and X74's was the gain of 20M.

    D = mean(h) - 50;  SE = sqrt(0.3125 / 9) pp;  90 % interval D +- 0.3065 pp (fixed finals: game noise only)
    GAIN iff the lower end > 0;  LOSS iff the upper end < 0;  FLAT otherwise;  rule 8: an end within 1e-9 pp of 0
    fires nothing and is recorded.

THE NEXT ACTION (PREREG §6.3), a pure function of the round, the cross's class and the floor: X72's and X74's
table, with a look every second round and the cap at EIGHT rounds:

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

THE KAKUNA VERDICT (PREREG §8.3, §12). The read has four arms of three finals each: ``lo1`` / ``lo2`` (X74's
round-3 and round-4 finals, 440M and 460M) and ``hi1`` / ``hi2`` (the finals of X76's round K - 1 and round K, K the
read round). The deciding contrast is ``late_U`` = (hi1 + hi2) - (lo1 + lo2), on F, H and P at equal weight, with
``b1_kakuna``'s 90 % interval and class (POSITIVE / SPANS-ZERO / NEGATIVE; AT-BOUNDARY within 0.005 pp is
SPANS-ZERO). The two blocks' dose centroids are 20M x K apart, so the rule's psi is 2 x (the mean gain over 20M x K)
and ``per_80m`` = psi x 2 / K turns it into pp of win rate per 80M steps of dose, the unit of X74's trend. That is a
unit conversion and never a class. ``verdict`` reads the class and the interval ends FROM THE READ'S RECORD, and the
read round and the slot files' sha256 FROM THE AMENDMENT'S SLOTS FILE, never from a typed number:

    DOSE-PAYS        iff late_U is POSITIVE
    DOSE-HURTS       iff late_U is NEGATIVE
    DOSE-BELOW-BAR   iff late_U is SPANS-ZERO and its upper end, per 80M, < BAR - 0.005   (BAR = +1.25 pp per 80M)
    DOSE-UNRESOLVED  iff late_U is SPANS-ZERO and its upper end, per 80M, >= BAR - 0.005  (an end within 0.005 of the
                                                                          bar is AT-BOUNDARY: UNRESOLVED, recorded)
    (the read's record is the rule's own INCONCLUSIVE -> NO label: nothing is licensed and nothing closes, KEEP)
    nomination: SUPERSEDE (the read finals replace X74's round-4 finals as the candidate nominated to the owner)
                iff DOSE-PAYS and step_U (hi2 - lo2) is not NEGATIVE and the probe is read and neither
                MORE-EXPLOITABLE nor INCONCLUSIVE; otherwise KEEP (X74's round-4 finals stay the candidate).
    further dose on Kakuna grounds: MAY-REGISTER iff DOSE-PAYS; CLOSED iff DOSE-BELOW-BAR or DOSE-HURTS;
                NOT-WITHOUT-A-SHARPER-METER iff DOSE-UNRESOLVED.

    python x76_rule.py self-check                   # X72's frozen rule reproduced, hand cases, the tables, the spec
    python x76_rule.py simulate                     # the chain's operating characteristics (PREREG §6.4)
    python x76_rule.py simulate 1                   # COMPARISON, NOT REGISTERED: the same chain with a look every round
    python x76_rule.py decide-round <k> <h.json>    # k EVEN; h.json = {"h_pp": [[...] x 3] x 3} -> JSON verdict + action
    python x76_rule.py after-round <k>              # k ODD: the action after a round with no look (CONTINUE)
    python x76_rule.py floor-stop <k>               # the STOP record when the entropy floor fired in round k
    python x76_rule.py floor <e1> [<e2> <e3>]       # lineages' statistics (nats) -> fired or not
    python x76_rule.py verdict <record.json> <probe class> <slots.json>
                                                    # the read's record (python -m main.reads record); the probe's
                                                    # class, or NOT-READ; the amendment's slots file (§8.2):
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
from typing import Any, Dict, List, Optional, Sequence

from main.h2h.cross import RULE8_EPS, t_ppf

HERE = Path(__file__).resolve().parent
X72_DIR = HERE.parent / "x72_swap_plateau_2026-11-25"
X74_DIR = HERE.parent / "x74_swap_dose_2026-12-04"
CE3D_RECORD = HERE.parent / "ce3d_magnet_screen_2026-11-11" / "record"

GAIN, LOSS, FLAT, INCONCLUSIVE = "GAIN", "LOSS", "FLAT", "INCONCLUSIVE"
Z_095 = 1.6448536269514722                   # the standard normal's 0.95 quantile
CONTINUE, STOP, HOLD = "CONTINUE", "STOP", "HOLD"
ENT_FLOOR, DOSE_HARM, PLATEAU, CAP = "ENT-FLOOR", "DOSE-HARM", "PLATEAU-AT-REACH", "NOT-AT-PLATEAU-AT-CAP"
N = 3                                        # three lineages: rows and columns
PAIRS = 4000
MAX_ROUNDS = 8                               # X76's own rounds, 1..8 (460M -> 620M)
X72_MAX_ROUNDS = 4                           # the cap of the frozen rule the self-check runs beside this one
LOOK_ROUNDS = 2                              # a look (a cross and a decision) after every second round: 2, 4, 6, 8
MIN_READ_ROUND = 4                           # a read round below this plays no Kakuna game and no probe (§8.4)
ROUND_STEPS = 20_000_000
ROUND0_TARGET = 460_000_170                  # X74's round-4 target; X76's round k targets this + 20M k
CI_LEVEL = 0.90
FLOOR_FRACTION = 0.5                         # of the lowest banked CE-3d swap end entropy (X72's floor, unchanged)
ENT_EPS_NATS = 1e-9
GPU_H_A_ROUND = 15.8                         # the price only. MEASURED on X74's fp32 rounds 2, 3 and 4: 15.86, 15.64
                                             # and 15.85 h of launcher wall for three +20M launches (launches.tsv)

# ---- the Kakuna verdict ----
POSITIVE, NEGATIVE, SPANS = "POSITIVE", "NEGATIVE", "SPANS-ZERO"
KAKUNA_CLASSES = (POSITIVE, NEGATIVE, SPANS)
DOSE_PAYS, DOSE_HURTS, DOSE_BELOW_BAR, DOSE_UNRESOLVED = "DOSE-PAYS", "DOSE-HURTS", "DOSE-BELOW-BAR", "DOSE-UNRESOLVED"
BAR_PP_PER_80M = 1.25                        # the futility bar on late_U's UPPER end, pp per 80M of dose (§8.3)
ARM_ORDER = ("lo1", "lo2", "hi1", "hi2")
#: an arm's dose index (rounds past 460M) at read round K: lo1 = -1 (440M), lo2 = 0 (460M), hi1 = K - 1, hi2 = K
LATE = {"lo1": -1, "lo2": -1, "hi1": 1, "hi2": 1}
STEP = {"hi2": 1, "lo2": -1}
LATE_CONTRAST, STEP_CONTRAST = "late_U", "step_U"
SPEC = HERE / "read_spec_kakuna.json"
SPEC_SHA256 = "9d56879afede7028a38333bdf0b43fb5a62a71785c3ac7ed042ffd4bcd9534c7"
READ_NAME, READ_RULE = "x76_kakuna_2026-12-12", "b1_kakuna"
SEEDS = (7381, 7382, 7383)
SLOT_LABELS = tuple(f"{slot}_s{s}" for slot in ("prev", "end") for s in SEEDS)
INCONCLUSIVE_READ = "INCONCLUSIVE"
KAKUNA_EPS_PP = 0.005                        # b1_kakuna's AT-BOUNDARY band (main.b1.kakuna_rule.EPS_PP)
MORE_EXPLOITABLE = "MORE-EXPLOITABLE"
PROBE_CLASSES = (MORE_EXPLOITABLE, "LESS-EXPLOITABLE", "NOT-MORE-BY-BAR", "UNRESOLVED", "INCONCLUSIVE", "NOT-READ")
SUPERSEDE, KEEP = "SUPERSEDE", "KEEP"
MAY_REGISTER, CLOSED, NEEDS_METER = "MAY-REGISTER", "CLOSED", "NOT-WITHOUT-A-SHARPER-METER"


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
    """The registered target step of X76's round ``k`` (0 = X74's round 4)."""
    if k not in range(0, MAX_ROUNDS + 1):
        raise ValueError(f"round {k!r} is not 0..{MAX_ROUNDS}")
    return ROUND0_TARGET + k * ROUND_STEPS


def has_look(k: int) -> bool:
    """Whether a cross is played after X76's round ``k``: after every second round."""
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
    """What follows X76's round ``k`` (1..8). ``outcome`` is the class of the look's cross after an EVEN round, and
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
    """The X76 round whose final a slot holds at read round K: ``prev_*`` = K - 1, ``end_*`` = K."""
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


def verdict_from_record(record: Dict[str, Any], probe_class: str, slots_doc: Any) -> Dict[str, Any]:
    """PREREG §8.3 / §12 from the read's RECORD (``python -m main.reads record``, schema ``gen3_read_record_v1``) and
    the amendment's slots file: the read round comes from the slots file, the class and interval ends of ``late_U``
    and the class of ``step_U`` from ``decision.contrasts`` as the rule wrote them. A record of another read, rule or
    spec, a VOID record, a contrast whose coefficients are not the registered ones, or a slot file that is not the
    amendment's is REFUSED (``label`` None with ``problems``). The rule's own INCONCLUSIVE gives NO label: nothing is
    licensed, nothing closes, and X74's finals stay nominated."""
    probs: List[str] = []
    for key, want in (("read", READ_NAME), ("rule", READ_RULE), ("spec_sha256", spec_sha256())):
        if record.get(key) != want:
            probs.append(f"the record's {key} is {record.get(key)!r}, not {want!r}")
    if record.get("void"):
        probs.append(f"the record is VOID: {record.get('void')!r}")
    if probe_class not in PROBE_CLASSES:
        probs.append(f"the probe's class must be one of {PROBE_CLASSES}; got {probe_class!r}")
    if not probs:
        probs.extend(slot_problems(record, slots_doc))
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
    out = kakuna_verdict(read_round, late_class, lo, hi, step_class, probe_class)
    if out.get("label") is not None:
        out.update(late_pp_per_80M=per_80m(psi, read_round),
                   late_in_the_rules_own_units={"psi": late["psi_pp"], "interval90": [late["lo_pp"], late["hi_pp"]],
                                                "pp_per_80M_per_unit": per_80m(1.0, read_round)},
                   late_class=late["class"], step_U_class=step["class"], probe_class=probe_class)
    return out


# -------------------------------------------------------------------------------------------------------- self-check
def _frozen(path: Path, name: str) -> Any:
    spec = importlib.util.spec_from_file_location(name, path)
    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)
    return mod


def self_check() -> Dict[str, Any]:
    probs: List[str] = []
    x72 = _frozen(X72_DIR / "x72_rule.py", "x72_rule_frozen")
    # 1. the round class, the reported interval and the floor are X72's frozen rule's, by execution; the action is
    #    X72's wherever its four-round table and this eight-round one can agree
    grid = [[[50.0 + a + 0.37 * i - 0.21 * j for j in range(3)] for i in range(3)]
            for a in (-2.0, -0.5, -0.3066, -0.3064, -0.1, 0.0, 0.1, 0.3064, 0.3066, 0.5, 0.71, 0.81, 1.52, 2.0)]
    grid += [[[52.0] * 3, [50.5] * 3, [49.6] * 3], [[53.0] * 3, [50.0] * 3, [47.5] * 3], [[51.0] * 3 for _ in range(2)],
             [[float("nan")] * 3 for _ in range(3)]]
    for h in grid:
        ours, theirs = decide_round(h), x72.decide_round(h)
        if json.dumps(ours, sort_keys=True) != json.dumps(theirs, sort_keys=True):
            probs.append(f"decide_round differs from X72's frozen rule on {h}")
    # the action table, every round and every input, by hand; where a look's table and X72's four-round table can
    # agree (the classes of a cross that is not a GAIN: FLAT reads its own round, INCONCLUSIVE holds) they do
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
            rr = ours["read_round"]
            if ours["kakuna_read"] != (None if rr is None else rr >= MIN_READ_ROUND):
                probs.append(f"next_action({k}, {oc}, {fl}): kakuna_read {ours['kakuna_read']} at read round {rr}")
            may = (want[0] == CONTINUE and k >= 4) or (want[0] == STOP and rr >= 4)
            if ours["kakuna_cells_may_start"] is not may:
                probs.append(f"next_action({k}, {oc}, {fl}): kakuna_cells_may_start {ours['kakuna_cells_may_start']}")
            if want[0] == CONTINUE and ours.get("next_round") != k + 1:
                probs.append(f"next_action({k}, {oc}, {fl}) does not continue to round {k + 1}")
            if look and k <= X72_MAX_ROUNDS and oc in (FLAT, INCONCLUSIVE) and not fl:
                theirs = x72.next_action(k, oc, fl)
                if any(ours[key] != theirs[key] for key in ("action", "arm_label", "read_round")):
                    probs.append(f"next_action({k}, {oc}, {fl}) differs from X72's frozen rule")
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
    if floor_nats() != x72.floor_nats() or abs(floor_nats() - 0.5 * 0.4837687760591507) > 1e-15:
        probs.append(f"the floor is {floor_nats()}, X72's is {x72.floor_nats()}")
    for xs in ([0.38, 0.384, 0.377], [0.365, 0.358, 0.365], [0.45, 0.2, 0.45], [0.24], [floor_nats(), 0.4, 0.4],
               [floor_nats() - 2e-9], [], [float("nan")], [0.4] * 4):
        if floor(xs) != x72.floor(xs):
            probs.append(f"floor({xs}) differs from X72's frozen rule")
    # 2. banked rounds reproduced from their D: X72's round 1, and X74's rounds 3 and 4 as its chain recorded them
    r1 = json.loads((X72_DIR / "record" / "decide_r1.json").read_text())
    d1 = decide_round([[50.0 + r1["delta_hat_pp"]] * 3 for _ in range(3)])
    if d1["outcome"] != r1["outcome"] or any(abs(a - b) > 1e-9 for a, b in zip(d1["interval90_pp"], r1["interval90_pp"])):
        probs.append(f"X72's banked round 1: {d1['outcome']} {d1['interval90_pp']} != {r1['outcome']} {r1['interval90_pp']}")
    for d_pp, lo_hi in ((0.708, (0.402, 1.015)), (0.806, (0.499, 1.112))):     # PREREG §1: X74's rounds 3 and 4
        got = decide_round([[50.0 + d_pp] * 3 for _ in range(3)])
        if got["outcome"] != GAIN or any(abs(a - b) > 1.5e-3 for a, b in zip(got["interval90_pp"], lo_hi)):
            probs.append(f"X74's banked D {d_pp}: {got['outcome']} {got['interval90_pp']}")
    half = fixed_stat([[50.0] * 3 for _ in range(3)])["interval90_pp"][1]
    if abs(half - 0.30650) > 5e-6:
        probs.append(f"the deciding half-width is {half}, not 0.30650 pp")
    # 3. the targets and the dose
    if [target(k) for k in range(MAX_ROUNDS + 1)] != [460000170 + 20000000 * k for k in range(9)] or target(8) != 620000170:
        probs.append(f"the targets: {[target(k) for k in range(MAX_ROUNDS + 1)]}")
    x74 = _frozen(X74_DIR / "x74_rule.py", "x74_rule_frozen")
    if target(0) != x74.target(x74.MAX_ROUNDS) or ROUND_STEPS != x74.ROUND_STEPS or (N, PAIRS) != (x74.N, x74.PAIRS):
        probs.append("round 0's target, the round's steps or the cross's shape are not X74's")
    if [dose_steps(k) for k in range(4, 9)] != [20_000_000 * k for k in range(4, 9)]:
        probs.append(f"the doses: {[dose_steps(k) for k in range(4, 9)]}")
    for bad in (0, 1, 2, 3, 9, True, 4.0):
        try:
            dose_steps(bad)
            probs.append(f"read round {bad!r} was given a dose")
        except ValueError:
            pass
    # 4. late_U: a line of r pp per 80M reads exactly r at every read round; a flat response reads 0; the limit case
    for k in range(MIN_READ_ROUND, MAX_ROUNDS + 1):
        for r in (1.0, 1.57, -0.4):
            line = [50.0 + r / 4.0 * x for x in (-1, 0, k - 1, k)]
            if abs(per_80m(late_psi(line), k) - r) > 1e-12:
                probs.append(f"late_U at K = {k}: a {r} pp per 80M line reads {per_80m(late_psi(line), k)}")
        if abs(per_80m(late_psi([51.3] * 4), k)) > 1e-12:
            probs.append(f"late_U at K = {k}: a flat response does not read 0")
        # X74's round 4 gained g on Kakuna and X76 adds NOTHING (lo1 = -g, the rest level): late_U reads 2 g / K per 80M
        if abs(per_80m(late_psi([50.0 - 0.4, 50.0, 50.0, 50.0]), k) - 2 * 0.4 / k) > 1e-12:
            probs.append(f"late_U at K = {k}: 'X74's round 4 and then flat' is not 2 g / K")
    if sum(LATE.values()) != 0 or sum(STEP.values()) != 0 or tuple(LATE) != ARM_ORDER:
        probs.append("the registered coefficients do not sum to 0, or the arm order is not lo1, lo2, hi1, hi2")
    # the committed spec registers exactly these contrasts, late_U alone as deciding, on these arms and slots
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
            or arms["hi2"] != [f"end_s{s}" for s in SEEDS]):
        probs.append(f"read_spec_kakuna.json: arms {arms}, slots {slots}")
    if spec["read"] != READ_NAME or spec["decision"]["rule"] != READ_RULE or spec["anchor"]["kakuna"]["unit_seeds"] != "180-239":
        probs.append("read_spec_kakuna.json: the read name, the rule or the unit seeds")
    if any(m["ref"]["min_step"] != target(MIN_READ_ROUND - (1 if k.startswith("prev") else 0))
           for k, m in spec["models"].items() if m["ref"]["kind"] == "final"):
        probs.append("read_spec_kakuna.json: a slot's min_step is not round 3's (prev) or round 4's (end) target")
    if spec_sha256() != SPEC_SHA256:
        probs.append(f"read_spec_kakuna.json hashes to {spec_sha256()}, not the registered {SPEC_SHA256}")
    # 5. the Kakuna verdict table (in the rule's own units: K / 2 units = 1 pp per 80M, so the bar is 1.25 K / 2)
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
    # 6. the verdict from a RECORD and the amendment's slots file: no number is typed; a foreign record is refused
    sha = {lab: hashlib.sha256(lab.encode()).hexdigest() for lab in SLOT_LABELS}

    def slots(k: Any, **over: Any) -> Dict[str, Any]:
        return {"read_round": k, "slots": {**sha, **over}}

    def rec(cls: str, psi: float, lo: float, hi: float, step_cls: str = SPANS, k: int = 8, **over: Any) -> Dict[str, Any]:
        # a record whose slot files are rounds k - 1 and k's finals (a final lands a few rollouts past its target)
        doc = {"read": READ_NAME, "rule": READ_RULE, "spec_sha256": spec_sha256(), "void": None,
               "models": {lab: {"sha256": s, "step": target(slot_round(lab, k)) + 61_234} for lab, s in sha.items()},
               "decision": {"decision": {"class": "CLASSIFIED"}, "contrasts": {
                   LATE_CONTRAST: {"class": cls, "psi_pp": psi, "lo_pp": lo, "hi_pp": hi, "arms": dict(LATE)},
                   STEP_CONTRAST: {"class": step_cls, "psi_pp": 0.1, "lo_pp": -2.0, "hi_pp": 2.2, "arms": dict(STEP)}}}}
        doc.update(over)
        return doc

    rec_cases = {
        "K 8, +1.5 pp per 80M [0.5, 2.5]: PAYS, SUPERSEDE": ((rec(POSITIVE, 6.0, 2.0, 10.0), "NOT-MORE-BY-BAR", slots(8)), DOSE_PAYS, SUPERSEDE),
        "K 8, upper end 1.5 pp per 80M (6 rule units): UNRESOLVED": ((rec(SPANS, 2.0, -2.0, 6.0), "NOT-READ", slots(8)), DOSE_UNRESOLVED, KEEP),
        "K 8, upper end 1.0 pp per 80M (4 rule units): BELOW-BAR": ((rec(SPANS, 1.0, -2.0, 4.0), "NOT-READ", slots(8)), DOSE_BELOW_BAR, KEEP),
        "the same numbers at K 4 (4 rule units = 2 pp per 80M): UNRESOLVED": ((rec(SPANS, 1.0, -2.0, 4.0, k=4), "NOT-READ", slots(4)), DOSE_UNRESOLVED, KEEP),
        "K 6, PAYS but step_U NEGATIVE": ((rec(POSITIVE, 6.0, 2.0, 10.0, NEGATIVE, k=6), "NOT-MORE-BY-BAR", slots(6)), DOSE_PAYS, KEEP),
        "K 5 (an ENT-FLOOR stop in round 6), PAYS": ((rec(POSITIVE, 6.0, 2.0, 10.0, k=5), "NOT-MORE-BY-BAR", slots(5)), DOSE_PAYS, SUPERSEDE),
    }
    got_rec = {}
    for name, (args, label, nom) in rec_cases.items():
        v = verdict_from_record(*args)
        got_rec[name] = [v.get("label"), v.get("nomination")]
        if got_rec[name] != [label, nom]:
            probs.append(f"record verdict {name}: {v}")
    v = verdict_from_record(rec(POSITIVE, 6.0, 2.0, 10.0), "NOT-MORE-BY-BAR", slots(8))
    if abs(v.get("late_pp_per_80M", 0.0) - 1.5) > 1e-12 or v.get("interval90_pp_per_80M") != [0.5, 2.5] or v.get("read_round") != 8:
        probs.append(f"record verdict: the per-80M figures are {v}")
    inc = verdict_from_record(rec(SPANS, 0.0, -1.0, 1.0, decision={"decision": {"class": "INCONCLUSIVE", "reasons": ["x"]},
                                                                   "contrasts": {}}), "NOT-READ", slots(8))
    if inc.get("label") is not None or inc.get("nomination") != KEEP or inc.get("kakuna_read") != INCONCLUSIVE_READ:
        probs.append(f"an INCONCLUSIVE record: {inc}")
    good = rec(POSITIVE, 6.0, 2.0, 10.0)
    swapped = rec(POSITIVE, 6.0, 2.0, 10.0)
    for s_ in SEEDS:                                               # the prev / end files exchanged, hashes and all
        swapped["models"][f"prev_s{s_}"], swapped["models"][f"end_s{s_}"] = (
            swapped["models"][f"end_s{s_}"], swapped["models"][f"prev_s{s_}"])
    swapped_slots = {"read_round": 8, "slots": {lab: swapped["models"][lab]["sha256"] for lab in SLOT_LABELS}}
    no_step = rec(POSITIVE, 6.0, 2.0, 10.0)
    del no_step["models"]["end_s7381"]["step"]
    no_ends = rec(POSITIVE, 6.0, 2.0, 10.0)
    del no_ends["decision"]["contrasts"][LATE_CONTRAST]["lo_pp"]
    wrong_coef = rec(POSITIVE, 6.0, 2.0, 10.0)
    wrong_coef["decision"]["contrasts"][LATE_CONTRAST]["arms"]["hi2"] = 2
    wrong_model = rec(POSITIVE, 6.0, 2.0, 10.0)
    wrong_model["models"]["end_s7382"] = {"sha256": "0" * 64}
    refused = {
        "another read": (rec(POSITIVE, 6.0, 2.0, 10.0, read="x74_kakuna_2026-12-04"), slots(8)),
        "another spec": (rec(POSITIVE, 6.0, 2.0, 10.0, spec_sha256="0" * 64), slots(8)),
        "another rule": (rec(POSITIVE, 6.0, 2.0, 10.0, rule="d1"), slots(8)),
        "a VOID record": (rec(POSITIVE, 6.0, 2.0, 10.0, void={"why": "x"}), slots(8)),
        "X74's banked record": (json.loads((X74_DIR / "record" / "kakuna_read.json").read_text()), slots(8)),
        "coefficients that are not the registered ones": (wrong_coef, slots(8)),
        "a slot file the amendment does not pin": (wrong_model, slots(8)),
        "a slots file with another sha256": (good, slots(8, prev_s7381="f" * 64)),
        "a slots file missing a label": (good, {"read_round": 8, "slots": {k: s for k, s in sha.items() if k != "end_s7383"}}),
        "read round 3 in the slots file": (good, slots(3)),
        "a slots file that names read round 8 for round-3 and round-4 files": (rec(SPANS, 1.0, -2.0, 4.0, k=4), slots(8)),
        "a slots file that names read round 4 for round-7 and round-8 files": (good, slots(4)),
        "the prev and end files swapped": (swapped, swapped_slots),
        "a slot file with no recorded step": (no_step, slots(8)),
        "a CLASSIFIED record whose late_U has no interval end": (no_ends, slots(8)),
        "read round 9 in the slots file": (good, slots(9)),
        "a read round that is not an integer": (good, slots("8")),
        "no slots file": (good, None),
    }
    for name, (doc, sl) in refused.items():
        v = verdict_from_record(doc, "NOT-READ", sl)
        if v.get("label") is not None or not v.get("problems"):
            probs.append(f"record verdict labelled {name}: {v}")
    try:
        from main.b1.kakuna_rule import EPS_PP
        if float(EPS_PP) != KAKUNA_EPS_PP:
            probs.append(f"main.b1.kakuna_rule.EPS_PP is {EPS_PP}, not {KAKUNA_EPS_PP}")
    except ImportError as exc:                                      # the registration's own check needs the rule's code
        probs.append(f"main.b1.kakuna_rule is not importable: {exc}")
    return {"self_check": "OK" if not probs else "MISMATCH", "problems": probs,
            "x72_frozen_rule_matrices_compared": len(grid), "deciding_half_width_pp": half, "floor_nats": floor_nats(),
            "targets": {f"round {k}": target(k) for k in range(MAX_ROUNDS + 1)},
            "dose_steps": {f"read round {k}": dose_steps(k) for k in range(MIN_READ_ROUND, MAX_ROUNDS + 1)},
            "late_U": {"arms": LATE, "pp_per_80M_per_rule_unit": {f"read round {k}": per_80m(1.0, k)
                                                                  for k in range(MIN_READ_ROUND, MAX_ROUNDS + 1)}},
            "bar_pp_per_80M": BAR_PP_PER_80M, "verdict_cases": got, "record_verdict_cases": got_rec,
            "refused_records": sorted(refused), "spec_sha256": spec_sha256()}


# ----------------------------------------------------------------------------------------------- operating characteristics
#: per-round true gains (pp), X76's round 1..8. X74's four measured rounds read +1.30, +1.48, +0.71, +0.81.
GAIN_PATHS = {"no gain": (0.0,) * 8,
              "0.75 every round (X74's last two rounds, held)": (0.75,) * 8,
              "0.5 every round": (0.5,) * 8,
              "0.7, 0.6, 0.5, 0.45, 0.4, 0.35, 0.3, 0.3 (a slow fade)": (0.7, 0.6, 0.5, 0.45, 0.4, 0.35, 0.3, 0.3),
              "0.6, 0.4, 0.2, then nothing": (0.6, 0.4, 0.2, 0.0, 0.0, 0.0, 0.0, 0.0),
              "0.7, 0.7, then nothing": (0.7, 0.7, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0),
              "0.7, 0.7, 0.7, 0.7, then harm": (0.7, 0.7, 0.7, 0.7, -1.0, -1.0, -1.0, -1.0),
              "harm at once": (-1.0,) * 8}
#: (sigma_L, sigma_F, tau) in pp: a lineage's persistent strength (cancels between a row and its own column), one
#: round's fresh fork-to-fork spread, a final-by-final interaction: X72's and X74's chain scenarios, unchanged
CHAIN_SCENARIOS = ((0.0, 0.3, 0.0), (0.5, 0.5, 0.0), (0.0, 1.0, 0.0))
SIG_E_1000 = 1.05                            # the cell noise banked 1,000-pair crosses measured (X70's figure)
HALF_FIXED = Z_095 * math.sqrt(CELL_VAR_PP2 / (N * N))   # 0.3065 pp: the deciding half-width


def simulate(reps: int = 50000, seed: int = 20261212, look: int = LOOK_ROUNDS) -> Dict[str, Any]:
    """X72's chain model, unchanged (its ``simulate``), over eight rounds with a look after every second: the
    strength of lineage i's round-k final is G_k + a_i + u_ik, a ~ N(0, sig_L^2) persistent, u ~ N(0, sig_F^2) fresh
    at each look; a cell is 50 + row - column + e, e ~ N(0, 1.05^2 * 1000 / pairs + tau^2). Score is taken linear
    in strength. A look's true gain is the sum of its two rounds' gains. ``look`` = 1 is the COMPARISON of PREREG §1
    (a look after every round, X72's and X74's cadence): never the registered rule."""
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
        print(f"COMPARISON, NOT THE REGISTERED RULE: a look after every {look} round(s) (PREREG §1)")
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
    if cmd == "verdict" and len(argv) == 5:
        try:
            record, slots_doc = json.loads(Path(argv[2]).read_text()), json.loads(Path(argv[4]).read_text())
        except (OSError, ValueError) as exc:
            print(json.dumps({"label": None, "problems": [f"REFUSED: an input file is missing or not JSON: {exc}"]}, indent=1))
            return 3
        res = verdict_from_record(record, argv[3], slots_doc)
        print(json.dumps(res, indent=1))
        return 0 if res.get("label") is not None or res.get("kakuna_read") == INCONCLUSIVE_READ else 3
    print(__doc__)
    return 2


if __name__ == "__main__":
    sys.exit(main(sys.argv))
