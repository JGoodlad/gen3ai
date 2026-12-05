"""X74, the swap lineages carried a further four rounds and read on Kakuna for the DOSE: THE STOP RULE of the rounds,
THE ENTROPY FLOOR, and THE KAKUNA VERDICT (PREREG §6, §7, §8.3, §12).

A frozen record of one registration, never a tool. It reads no game and no run: ``decide-round`` takes a matrix a
cross reader hands it, ``floor`` takes entropies a diagnostics reader hands it, ``verdict`` takes the classes and
interval ends that the Kakuna read's record and the probe's verdict file hold.

THE ROUNDS. X74's round k (k = 1..4) carries the three lineages from 380M + 20M (k - 1) to 380M + 20M k. Round 0 is
X72's round 4: the three finals ``rb_x72_swapplat_s7341..s7343`` at 380M, the networks nominated to the owner. The
"dose index" of round k is 4 + k (dose index 0 = the banked CE-3d swap finals at 300M, P* + 20M of the swap).

THE ROUND CROSS AND ITS CLASS ARE X72's, UNCHANGED (``../x72_swap_plateau_2026-11-25/x72_rule.py``; the self-check
runs that frozen file beside this one on a grid of matrices and requires equal classes and intervals). After round
k the three round-k finals (rows) play the three round-(k-1) finals (columns), 9 cells x 4,000 mirrored pairs, both
sides greedy; ``h[i][j]`` is row i's score against column j in pp.

    D = mean(h) - 50;  SE = sqrt(0.3125 / 9) pp;  90 % interval D +- 0.3065 pp (fixed finals: game noise only)
    GAIN iff the lower end > 0;  LOSS iff the upper end < 0;  FLAT otherwise;  rule 8: an end within 1e-9 pp of 0
    fires nothing and is recorded.

THE NEXT ACTION (PREREG §6.3), a pure function of the round, the cross's class and the floor:

    floor fired in round k           -> STOP,  ENT-FLOOR,              read round k-1  (the cross of round k is not played)
    cross INCONCLUSIVE               -> HOLD   (the orchestrator's; nothing is launched)
    LOSS                             -> STOP,  DOSE-HARM,              read round k-1
    FLAT                             -> STOP,  PLATEAU-AT-REACH,       read round k
    GAIN and k < 4                   -> CONTINUE to round k+1
    GAIN and k = 4                   -> STOP,  NOT-AT-PLATEAU-AT-CAP,  read round 4

"read round 0" means X72's round-4 finals: no Kakuna game and no probe is played under this registration.

THE ENTROPY FLOOR is X72's number, unchanged: half the LOWEST banked CE-3d swap end entropy, read from CE-3d's
banked ``record/diag9_ce3d.json`` and never retyped (0.5 x 0.48377 = 0.24188 nats).

THE KAKUNA VERDICT (PREREG §8.3, §12). The read has six arms of three finals each, one per DOSE INDEX x: ``d0`` (the
banked swap finals, x = 0), ``d1``..``d4`` (X72's round-1..4 finals, x = 1..4) and ``end`` (the finals of X74's read
round K, x = 4 + K). The deciding contrast is the LINEAR DOSE TREND ``trend_K<K>``: the least-squares slope of the arm
means on x, registered in the spec with the INTEGER coefficients of :data:`TREND` (they sum to 0; ``b1_kakuna`` reads
only arms and coefficients), on F, H and P at equal weight, with the rule's 90 % interval and class (POSITIVE /
SPANS-ZERO / NEGATIVE, the rule's own; AT-BOUNDARY within 0.005 pp is SPANS-ZERO). The rule's psi is in the
coefficients' own units; ``per_80m`` turns it into pp of win rate per 80M steps of dose (four rounds), the unit X72's
``dose_U`` (+0.80 pp over 80M) is in. That is a unit conversion and never a class. This file adds ONE label and TWO
licences. ``verdict`` reads the class and the interval ends FROM THE READ'S RECORD (the rule's own units), never from a
typed number, so a unit cannot be mistaken; it refuses a record of another read, rule or spec:

    DOSE-PAYS        iff trend is POSITIVE
    DOSE-HURTS       iff trend is NEGATIVE
    DOSE-BELOW-BAR   iff trend is SPANS-ZERO and its upper end, per 80M, < BAR - 0.005   (BAR = +1.0 pp per 80M)
    DOSE-UNRESOLVED  iff trend is SPANS-ZERO and its upper end, per 80M, >= BAR - 0.005  (an end within 0.005 of the
                                                                          bar is AT-BOUNDARY: UNRESOLVED, recorded)
    (the read's record is the rule's own INCONCLUSIVE -> NO label: nothing is licensed and nothing closes, KEEP)
    nomination: SUPERSEDE (the read finals replace X72's round-4 finals as the candidate nominated to the owner)
                iff DOSE-PAYS and step_U (end - d4) is not NEGATIVE and the probe is read and neither
                MORE-EXPLOITABLE nor INCONCLUSIVE; otherwise KEEP (X72's round-4 finals stay the candidate).
    further dose on Kakuna grounds: MAY-REGISTER iff DOSE-PAYS; CLOSED iff DOSE-BELOW-BAR or DOSE-HURTS;
                NOT-WITHOUT-A-SHARPER-METER iff DOSE-UNRESOLVED.

    python x74_rule.py self-check                   # X72's frozen rule reproduced, hand cases, both tables
    python x74_rule.py simulate                     # the chain's operating characteristics (PREREG §6.4)
    python x74_rule.py decide-round <k> <h.json>    # h.json = {"h_pp": [[...] x 3] x 3} -> one JSON verdict + action
    python x74_rule.py floor <e1> [<e2> <e3>]       # lineages' statistics (nats) -> fired or not
    python x74_rule.py verdict <K> <record.json> <probe class>   # the read's record (python -m main.reads record);
                                                    # the probe's class, or NOT-READ when the probe has no verdict yet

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
CE3D_RECORD = HERE.parent / "ce3d_magnet_screen_2026-11-11" / "record"

GAIN, LOSS, FLAT, INCONCLUSIVE = "GAIN", "LOSS", "FLAT", "INCONCLUSIVE"
Z_095 = 1.6448536269514722                   # the standard normal's 0.95 quantile
CONTINUE, STOP, HOLD = "CONTINUE", "STOP", "HOLD"
ENT_FLOOR, DOSE_HARM, PLATEAU, CAP = "ENT-FLOOR", "DOSE-HARM", "PLATEAU-AT-REACH", "NOT-AT-PLATEAU-AT-CAP"
N = 3                                        # three lineages: rows and columns
PAIRS = 4000
MAX_ROUNDS = 4                               # X74's own rounds, 1..4 (dose index 5..8)
ROUND0_DOSE_INDEX = 4                        # X74's round 0 = X72's round 4 = 80M past the banked swap finals
ROUND_STEPS = 20_000_000
ROUND0_TARGET = 380_000_170                  # X72's round-4 target; X74's round k targets this + 20M k
CI_LEVEL = 0.90
FLOOR_FRACTION = 0.5                         # of the lowest banked CE-3d swap end entropy (X72's floor, unchanged)
ENT_EPS_NATS = 1e-9
GPU_H_A_ROUND = 12.9                         # the price only. MEASURED on X72: 13.79 h for round 1 (a fork, with its
                                             # compiles) and 13.08, 12.75, 12.91 h after; a fork round costs ~0.9 more

# ---- the Kakuna verdict ----
POSITIVE, NEGATIVE, SPANS = "POSITIVE", "NEGATIVE", "SPANS-ZERO"
KAKUNA_CLASSES = (POSITIVE, NEGATIVE, SPANS)
DOSE_PAYS, DOSE_HURTS, DOSE_BELOW_BAR, DOSE_UNRESOLVED = "DOSE-PAYS", "DOSE-HURTS", "DOSE-BELOW-BAR", "DOSE-UNRESOLVED"
BAR_PP_PER_80M = 1.0                         # the futility bar on the trend's UPPER end, pp per 80M of dose (§8.3)
#: read round K -> the registered integer coefficients of ``trend_K<K>`` by arm (x = the arm's dose index; an arm
#: with coefficient 0 is not named: the rule refuses a zero coefficient). c_arm = m (x_arm - mean(x)), m the least
#: integer that clears the fractions; psi = sum(c_arm mean_arm) = m S b, with S = sum((x - mean(x))^2) and b the
#: least-squares slope per dose index (20M). ``unit`` = m S, so pp per 80M = 4 psi / unit.
TREND = {
    1: {"x": (0, 1, 2, 3, 4, 5), "arms": {"d0": -5, "d1": -3, "d2": -1, "d3": 1, "d4": 3, "end": 5}, "unit": 35},
    2: {"x": (0, 1, 2, 3, 4, 6), "arms": {"d0": -8, "d1": -5, "d2": -2, "d3": 1, "d4": 4, "end": 10}, "unit": 70},
    3: {"x": (0, 1, 2, 3, 4, 7), "arms": {"d0": -17, "d1": -11, "d2": -5, "d3": 1, "d4": 7, "end": 25}, "unit": 185},
    4: {"x": (0, 1, 2, 3, 4, 8), "arms": {"d0": -3, "d1": -2, "d2": -1, "d4": 1, "end": 5}, "unit": 40},
}
ARM_ORDER = ("d0", "d1", "d2", "d3", "d4", "end")
SPEC = HERE / "read_spec_kakuna.json"
READ_NAME, READ_RULE, STEP_CONTRAST = "x74_kakuna_2026-12-04", "b1_kakuna", "step_U"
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
    """The class of one round cross (rows = round k's finals, columns = round k-1's; pp; 4,000 pairs a cell)."""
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
    """The registered target step of X74's round ``k`` (0 = X72's round 4)."""
    if k not in range(0, MAX_ROUNDS + 1):
        raise ValueError(f"round {k!r} is not 0..{MAX_ROUNDS}")
    return ROUND0_TARGET + k * ROUND_STEPS


def next_action(k: int, outcome: Optional[str], floor_fired: bool) -> Dict[str, Any]:
    """What follows X74's round ``k`` (1..4). ``outcome`` is the round cross's class, or None when the floor fired
    (the cross of a floored round is not played)."""
    if k not in range(1, MAX_ROUNDS + 1):
        raise ValueError(f"round {k!r} is not 1..{MAX_ROUNDS}")
    if floor_fired:
        return {"action": STOP, "arm_label": ENT_FLOOR, "read_round": k - 1}
    if outcome == LOSS:
        return {"action": STOP, "arm_label": DOSE_HARM, "read_round": k - 1}
    if outcome == FLAT:
        return {"action": STOP, "arm_label": PLATEAU, "read_round": k}
    if outcome == GAIN:
        if k < MAX_ROUNDS:
            return {"action": CONTINUE, "arm_label": None, "read_round": None, "next_round": k + 1}
        return {"action": STOP, "arm_label": CAP, "read_round": k}
    return {"action": HOLD, "arm_label": None, "read_round": None,
            "reason": f"the cross of round {k} is {outcome!r}: nothing is launched, the orchestrator rules"}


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
    """The dose between the ``d0`` arm (300M) and the read finals of X74's round ``read_round`` (1..4)."""
    if read_round not in range(1, MAX_ROUNDS + 1):
        raise ValueError(f"read round {read_round!r} is not 1..{MAX_ROUNDS} (read round 0 plays no Kakuna game)")
    return (ROUND0_DOSE_INDEX + read_round) * ROUND_STEPS


def per_80m(psi: float, read_round: int) -> float:
    """``trend_K<read_round>``'s psi (or an interval end), in the rule's own units, as pp per 80M of dose."""
    dose_steps(read_round)
    return 4.0 * psi / TREND[read_round]["unit"]


def trend_psi(means_pp: Sequence[float], read_round: int) -> float:
    """The contrast ``trend_K<read_round>`` on six arm means (d0..d4, end; pp), as the rule computes psi."""
    co = TREND[read_round]["arms"]
    return math.fsum(co.get(a, 0) * m for a, m in zip(ARM_ORDER, means_pp))


def kakuna_verdict(read_round: int, trend_class: str, lo: float, hi: float, step_class: str,
                   probe_class: str) -> Dict[str, Any]:
    """The label and the licences of PREREG §8.3 / §12. ``trend_class``, ``lo`` and ``hi`` are ``trend_K<read_round>``'s
    class and interval ends AS THE RECORD HOLDS THEM (the rule's own units); ``step_class`` is ``step_U``'s."""
    dose_steps(read_round)
    probs = []
    if trend_class not in KAKUNA_CLASSES or step_class not in KAKUNA_CLASSES:
        probs.append(f"the trend / step_U classes must be one of {KAKUNA_CLASSES}; got {trend_class!r} / {step_class!r}")
    if probe_class not in PROBE_CLASSES:
        probs.append(f"the probe's class must be one of {PROBE_CLASSES}; got {probe_class!r}")
    if not (math.isfinite(lo) and math.isfinite(hi) and lo <= hi):
        probs.append(f"the trend's interval [{lo}, {hi}] is not finite and ordered")
    elif trend_class == POSITIVE and not lo > KAKUNA_EPS_PP:
        probs.append(f"the trend is POSITIVE but its lower end is {lo} (not above the {KAKUNA_EPS_PP} band)")
    elif trend_class == NEGATIVE and not hi < -KAKUNA_EPS_PP:
        probs.append(f"the trend is NEGATIVE but its upper end is {hi} (not below the {KAKUNA_EPS_PP} band)")
    elif trend_class == SPANS and (lo > KAKUNA_EPS_PP or hi < -KAKUNA_EPS_PP):
        probs.append(f"the trend is SPANS-ZERO but [{lo}, {hi}] clears 0 by more than the {KAKUNA_EPS_PP} band")
    if probs:
        return {"label": None, "problems": probs}
    lo80, hi80 = per_80m(lo, read_round), per_80m(hi, read_round)
    near_bar = abs(hi80 - BAR_PP_PER_80M) <= KAKUNA_EPS_PP
    if trend_class == POSITIVE:
        label = DOSE_PAYS
    elif trend_class == NEGATIVE:
        label = DOSE_HURTS
    elif hi80 < BAR_PP_PER_80M - KAKUNA_EPS_PP:
        label = DOSE_BELOW_BAR
    else:
        label = DOSE_UNRESOLVED
    supersede = (label == DOSE_PAYS and step_class != NEGATIVE
                 and probe_class not in (MORE_EXPLOITABLE, "INCONCLUSIVE", "NOT-READ"))
    return {"label": label, "deciding_contrast": f"trend_K{read_round}", "at_boundary_of_the_bar": near_bar,
            "bar_pp_per_80M": BAR_PP_PER_80M, "dose_steps": dose_steps(read_round), "interval90_pp_per_80M": [lo80, hi80],
            "nomination": SUPERSEDE if supersede else KEEP,
            "further_dose_on_kakuna_grounds": {DOSE_PAYS: MAY_REGISTER, DOSE_HURTS: CLOSED, DOSE_BELOW_BAR: CLOSED,
                                               DOSE_UNRESOLVED: NEEDS_METER}[label]}


def spec_sha256() -> str:
    """The sha256 of the registered spec's bytes (what a record of this read carries as ``spec_sha256``)."""
    return hashlib.sha256(SPEC.read_bytes()).hexdigest()


def verdict_from_record(read_round: int, record: Dict[str, Any], probe_class: str) -> Dict[str, Any]:
    """PREREG §8.3 / §12 from the read's RECORD (``python -m main.reads record``, schema ``gen3_read_record_v1``): the
    class and interval ends of ``trend_K<read_round>`` and the class of ``step_U`` are taken from
    ``decision.contrasts`` as the rule wrote them. A record of another read, rule or spec, a VOID record, or a
    contrast whose coefficients are not the registered ones is REFUSED (``label`` None with ``problems``). The rule's
    own INCONCLUSIVE gives NO label: nothing is licensed, nothing closes, and X72's finals stay nominated."""
    dose_steps(read_round)
    probs: List[str] = []
    for key, want in (("read", READ_NAME), ("rule", READ_RULE), ("spec_sha256", spec_sha256())):
        if record.get(key) != want:
            probs.append(f"the record's {key} is {record.get(key)!r}, not {want!r}")
    if record.get("void"):
        probs.append(f"the record is VOID: {record.get('void')!r}")
    if probe_class not in PROBE_CLASSES:
        probs.append(f"the probe's class must be one of {PROBE_CLASSES}; got {probe_class!r}")
    dec = record.get("decision") if isinstance(record.get("decision"), dict) else {}
    head = dec.get("decision") if isinstance(dec.get("decision"), dict) else {}
    if not probs and head.get("class") == INCONCLUSIVE_READ:
        return {"label": None, "kakuna_read": INCONCLUSIVE_READ, "reasons": head.get("reasons"), "nomination": KEEP,
                "further_dose_on_kakuna_grounds": None,
                "note": "the read is the rule's own INCONCLUSIVE: no label, nothing licensed, nothing closed (PREREG §12)"}
    if not probs and head.get("class") != "CLASSIFIED":
        probs.append(f"the record's decision class is {head.get('class')!r}, neither CLASSIFIED nor INCONCLUSIVE")
    name = f"trend_K{read_round}"
    contrasts = dec.get("contrasts") if isinstance(dec.get("contrasts"), dict) else {}
    trend, step = contrasts.get(name), contrasts.get(STEP_CONTRAST)
    if not probs and not (isinstance(trend, dict) and isinstance(step, dict)):
        probs.append(f"the record holds no {name} or no {STEP_CONTRAST}")
    if not probs and {a: int(c) for a, c in trend.get("arms", {}).items() if float(c) == int(c)} != TREND[read_round]["arms"]:
        probs.append(f"the record's {name} coefficients are {trend.get('arms')}, not the registered {TREND[read_round]['arms']}")
    if not probs and step.get("arms") != {"end": 1, "d4": -1}:
        probs.append(f"the record's {STEP_CONTRAST} coefficients are {step.get('arms')}")
    if probs:
        return {"label": None, "problems": probs}
    out = kakuna_verdict(read_round, trend["class"], float(trend["lo_pp"]), float(trend["hi_pp"]), step["class"], probe_class)
    if out.get("label") is not None:
        out.update(trend_pp_per_80M=per_80m(float(trend["psi_pp"]), read_round),
                   trend_in_the_rules_own_units={"psi": trend["psi_pp"], "interval90": [trend["lo_pp"], trend["hi_pp"]],
                                                 "pp_per_80M_per_unit": 4.0 / TREND[read_round]["unit"]},
                   trend_class=trend["class"], step_U_class=step["class"], probe_class=probe_class)
    return out


# -------------------------------------------------------------------------------------------------------- self-check
def _x72_rule() -> Any:
    spec = importlib.util.spec_from_file_location("x72_rule_frozen", X72_DIR / "x72_rule.py")
    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)
    return mod


def self_check() -> Dict[str, Any]:
    probs: List[str] = []
    x72 = _x72_rule()
    # 1. the round class, the reported interval, the action and the floor are X72's frozen rule's, by execution
    grid = [[[50.0 + a + 0.37 * i - 0.21 * j for j in range(3)] for i in range(3)]
            for a in (-2.0, -0.5, -0.3066, -0.3064, -0.1, 0.0, 0.1, 0.3064, 0.3066, 0.5, 1.52, 2.0)]
    grid += [[[52.0] * 3, [50.5] * 3, [49.6] * 3], [[53.0] * 3, [50.0] * 3, [47.5] * 3], [[51.0] * 3 for _ in range(2)],
             [[float("nan")] * 3 for _ in range(3)]]
    for h in grid:
        ours, theirs = decide_round(h), x72.decide_round(h)
        if json.dumps(ours, sort_keys=True) != json.dumps(theirs, sort_keys=True):
            probs.append(f"decide_round differs from X72's frozen rule on {h}")
    for k in range(1, MAX_ROUNDS + 1):
        for oc, fl in ((None, True), (GAIN, True), (LOSS, False), (FLAT, False), (GAIN, False), (INCONCLUSIVE, False)):
            if next_action(k, oc, fl) != x72.next_action(k, oc, fl):
                probs.append(f"next_action({k}, {oc}, {fl}) differs from X72's frozen rule")
    if floor_nats() != x72.floor_nats() or abs(floor_nats() - 0.5 * 0.4837687760591507) > 1e-15:
        probs.append(f"the floor is {floor_nats()}, X72's is {x72.floor_nats()}")
    for xs in ([0.38, 0.384, 0.377], [0.45, 0.2, 0.45], [0.24], [floor_nats(), 0.4, 0.4], [floor_nats() - 2e-9], [],
               [float("nan")], [0.4] * 4):
        if floor(xs) != x72.floor(xs):
            probs.append(f"floor({xs}) differs from X72's frozen rule")
    # 2. X72's banked round 1 (record/decide_r1.json) from its D: the same class and interval
    r1 = json.loads((X72_DIR / "record" / "decide_r1.json").read_text())
    d1 = decide_round([[50.0 + r1["delta_hat_pp"]] * 3 for _ in range(3)])
    if d1["outcome"] != r1["outcome"] or any(abs(a - b) > 1e-9 for a, b in zip(d1["interval90_pp"], r1["interval90_pp"])):
        probs.append(f"X72's banked round 1: {d1['outcome']} {d1['interval90_pp']} != {r1['outcome']} {r1['interval90_pp']}")
    half = fixed_stat([[50.0] * 3 for _ in range(3)])["interval90_pp"][1]
    if abs(half - 0.30650) > 5e-6:
        probs.append(f"the deciding half-width is {half}, not 0.30650 pp")
    # 3. the targets, the dose, and the trend table
    if [target(k) for k in range(5)] != [380000170, 400000170, 420000170, 440000170, 460000170]:
        probs.append(f"the targets: {[target(k) for k in range(5)]}")
    if [dose_steps(k) for k in range(1, 5)] != [100_000_000, 120_000_000, 140_000_000, 160_000_000]:
        probs.append(f"the doses: {[dose_steps(k) for k in range(1, 5)]}")
    from fractions import Fraction
    for k, t in TREND.items():
        x = dict(zip(ARM_ORDER, t["x"]))
        if t["x"] != (0, 1, 2, 3, 4, ROUND0_DOSE_INDEX + k):
            probs.append(f"trend_K{k}: the dose indices are {t['x']}")
        xb = Fraction(sum(t["x"]), 6)
        s_xx = sum((Fraction(v) - xb) ** 2 for v in t["x"])
        ratios = {Fraction(c) / (Fraction(x[a]) - xb) for a, c in t["arms"].items()}
        zero = [a for a in ARM_ORDER if a not in t["arms"]]
        if sum(t["arms"].values()) != 0 or len(ratios) != 1 or any(Fraction(x[a]) != xb for a in zero):
            probs.append(f"trend_K{k}: the coefficients are not m (x - mean(x)) summing to 0: {t['arms']}")
        elif next(iter(ratios)) * s_xx != t["unit"]:
            probs.append(f"trend_K{k}: unit {t['unit']} is not m S = {next(iter(ratios)) * s_xx}")
        # an exactly linear response of 0.25 pp a dose index (1 pp per 80M) reads exactly 1 pp per 80M; a flat one 0
        lin = per_80m(trend_psi([50.0 + 0.25 * v for v in t["x"]], k), k)
        if abs(lin - 1.0) > 1e-12 or abs(per_80m(trend_psi([51.3] * 6, k), k)) > 1e-12:
            probs.append(f"trend_K{k}: a 1 pp per 80M line reads {lin}")
    # X72's gain and then nothing (d0..d4 rising 0.8 pp, the end level with d4) reads the least-squares slope
    if abs(per_80m(trend_psi([50.0, 50.2, 50.4, 50.6, 50.8, 50.8], 4), 4) - 0.4) > 1e-12:
        probs.append("trend_K4 on 'X72's 0.8 pp and then flat' is not 0.4 pp per 80M")
    # the committed spec registers exactly this table, and nothing else as deciding
    spec = json.loads(SPEC.read_text())["decision"]["params"]
    for k, t in TREND.items():
        c = spec["contrasts"].get(f"trend_K{k}", {})
        if c.get("arms") != t["arms"] or c.get("panels") != ["forum72", "heldout72_hpfix", "p72"]:
            probs.append(f"read_spec_kakuna.json trend_K{k}: {c}")
    deciding = sorted(set(spec["contrasts"]) - set(spec["reported_contrasts"]))
    if deciding != [f"trend_K{k}" for k in TREND] or spec["level"] != CI_LEVEL:
        probs.append(f"read_spec_kakuna.json: not-reported contrasts {deciding}, level {spec['level']}")
    if spec["contrasts"].get("step_U", {}).get("arms") != {"end": 1, "d4": -1}:
        probs.append(f"read_spec_kakuna.json step_U: {spec['contrasts'].get('step_U')}")
    # 4. the Kakuna verdict table (K = 4: 10 rule units = 1 pp per 80M, so the bar is 10)
    u4 = TREND[4]["unit"] / 4.0
    bar = BAR_PP_PER_80M * u4
    cases = {
        "POSITIVE, step spans, probe passes": ((4, POSITIVE, 2.0, 16.0, SPANS, "NOT-MORE-BY-BAR"), DOSE_PAYS, SUPERSEDE, MAY_REGISTER),
        "POSITIVE, step positive, probe LESS": ((4, POSITIVE, 2.0, 16.0, POSITIVE, "LESS-EXPLOITABLE"), DOSE_PAYS, SUPERSEDE, MAY_REGISTER),
        "POSITIVE at K = 3, probe UNRESOLVED": ((3, POSITIVE, 9.0, 80.0, SPANS, "UNRESOLVED"), DOSE_PAYS, SUPERSEDE, MAY_REGISTER),
        "POSITIVE, step NEGATIVE": ((4, POSITIVE, 2.0, 16.0, NEGATIVE, "NOT-MORE-BY-BAR"), DOSE_PAYS, KEEP, MAY_REGISTER),
        "POSITIVE, probe MORE-EXPLOITABLE": ((4, POSITIVE, 2.0, 16.0, SPANS, MORE_EXPLOITABLE), DOSE_PAYS, KEEP, MAY_REGISTER),
        "POSITIVE, probe not read": ((4, POSITIVE, 2.0, 16.0, SPANS, "NOT-READ"), DOSE_PAYS, KEEP, MAY_REGISTER),
        "POSITIVE, probe INCONCLUSIVE": ((4, POSITIVE, 2.0, 16.0, SPANS, "INCONCLUSIVE"), DOSE_PAYS, KEEP, MAY_REGISTER),
        "SPANS, upper end 0.75 pp per 80M": ((4, SPANS, -7.0, 7.5, SPANS, "NOT-MORE-BY-BAR"), DOSE_BELOW_BAR, KEEP, CLOSED),
        "SPANS, upper end 1.25 pp per 80M": ((4, SPANS, -2.0, 12.5, SPANS, "NOT-MORE-BY-BAR"), DOSE_UNRESOLVED, KEEP, NEEDS_METER),
        "SPANS at K = 1, upper end 0.9 pp per 80M": ((1, SPANS, -9.0, 0.9 * 35 / 4, SPANS, "NOT-READ"), DOSE_BELOW_BAR, KEEP, CLOSED),
        "SPANS at K = 1, upper end 1.1 pp per 80M": ((1, SPANS, -9.0, 1.1 * 35 / 4, SPANS, "NOT-READ"), DOSE_UNRESOLVED, KEEP, NEEDS_METER),
        "rule 8, upper end exactly the bar": ((4, SPANS, -4.5, bar, SPANS, "NOT-MORE-BY-BAR"), DOSE_UNRESOLVED, KEEP, NEEDS_METER),
        "rule 8, upper end 0.004 pp per 80M under the bar": ((4, SPANS, -4.5, bar - 0.004 * u4, SPANS, "NOT-MORE-BY-BAR"), DOSE_UNRESOLVED, KEEP, NEEDS_METER),
        "upper end 0.006 pp per 80M under the bar": ((4, SPANS, -4.5, bar - 0.006 * u4, SPANS, "NOT-MORE-BY-BAR"), DOSE_BELOW_BAR, KEEP, CLOSED),
        "AT-BOUNDARY lower end (SPANS at +0.004)": ((4, SPANS, 0.004, 14.5, SPANS, "NOT-MORE-BY-BAR"), DOSE_UNRESOLVED, KEEP, NEEDS_METER),
        "NEGATIVE": ((2, NEGATIVE, -30.0, -2.0, NEGATIVE, "NOT-MORE-BY-BAR"), DOSE_HURTS, KEEP, CLOSED),
    }
    got = {}
    for name, (args, label, nom, further) in cases.items():
        v = kakuna_verdict(*args)
        got[name] = [v.get("label"), v.get("nomination"), v.get("further_dose_on_kakuna_grounds")]
        if got[name] != [label, nom, further] or (name.startswith("rule 8") and not v["at_boundary_of_the_bar"]):
            probs.append(f"verdict {name}: {v}")
    for bad in ((0, SPANS, -1.0, 1.0, SPANS, "NOT-READ"), (5, SPANS, -1.0, 1.0, SPANS, "NOT-READ")):
        try:
            kakuna_verdict(*bad)
            probs.append(f"read round {bad[0]} was given a Kakuna verdict")
        except ValueError:
            pass
    for bad in ((4, POSITIVE, -0.1, 3.0, SPANS, "NOT-READ"), (4, NEGATIVE, -3.0, 0.1, SPANS, "NOT-READ"),
                (4, SPANS, 0.2, 3.0, SPANS, "NOT-READ"), (4, "GAIN", 0.2, 3.0, SPANS, "NOT-READ"),
                (4, SPANS, -1.0, 1.0, SPANS, "PASS"), (4, SPANS, 1.0, -1.0, SPANS, "NOT-READ"),
                (4, SPANS, float("nan"), 1.0, SPANS, "NOT-READ")):
        if kakuna_verdict(*bad).get("label") is not None:
            probs.append(f"an inconsistent input was labelled: {bad}")
    # 5. the verdict from a RECORD: units cannot be mistyped, and a foreign record is refused
    def rec(k: int, cls: str, psi: float, lo: float, hi: float, step_cls: str = SPANS, **over: Any) -> Dict[str, Any]:
        doc = {"read": READ_NAME, "rule": READ_RULE, "spec_sha256": spec_sha256(), "void": None,
               "decision": {"decision": {"class": "CLASSIFIED"}, "contrasts": {
                   f"trend_K{k}": {"class": cls, "psi_pp": psi, "lo_pp": lo, "hi_pp": hi, "arms": dict(TREND[k]["arms"])},
                   STEP_CONTRAST: {"class": step_cls, "psi_pp": 0.1, "lo_pp": -2.0, "hi_pp": 2.2, "arms": {"end": 1, "d4": -1}}}}}
        doc.update(over)
        return doc

    rec_cases = {
        "K 4, +1.2 pp per 80M [0.3, 2.1]: PAYS, SUPERSEDE": ((4, rec(4, POSITIVE, 12.0, 3.0, 21.0), "NOT-MORE-BY-BAR"), DOSE_PAYS, SUPERSEDE),
        "K 4, upper end 1.2 pp per 80M (12 rule units): UNRESOLVED": ((4, rec(4, SPANS, 4.0, -4.0, 12.0), "NOT-READ"), DOSE_UNRESOLVED, KEEP),
        "K 4, upper end 0.9 pp per 80M (9 rule units): BELOW-BAR": ((4, rec(4, SPANS, 1.0, -7.0, 9.0), "NOT-READ"), DOSE_BELOW_BAR, KEEP),
        "K 1, upper end 1.2 pp per 80M (10.5 rule units): UNRESOLVED": ((1, rec(1, SPANS, 2.0, -6.5, 10.5), "NOT-READ"), DOSE_UNRESOLVED, KEEP),
        "K 4, PAYS but step_U NEGATIVE": ((4, rec(4, POSITIVE, 12.0, 3.0, 21.0, NEGATIVE), "NOT-MORE-BY-BAR"), DOSE_PAYS, KEEP),
    }
    got_rec = {}
    for name, (args, label, nom) in rec_cases.items():
        v = verdict_from_record(*args)
        got_rec[name] = [v.get("label"), v.get("nomination")]
        if got_rec[name] != [label, nom]:
            probs.append(f"record verdict {name}: {v}")
    v = verdict_from_record(4, rec(4, POSITIVE, 12.0, 3.0, 21.0), "NOT-MORE-BY-BAR")
    if abs(v.get("trend_pp_per_80M", 0.0) - 1.2) > 1e-12 or v.get("interval90_pp_per_80M") != [per_80m(3.0, 4), per_80m(21.0, 4)]:
        probs.append(f"record verdict: the per-80M figures are {v}")
    inc = verdict_from_record(4, rec(4, SPANS, 0.0, -1.0, 1.0, decision={"decision": {"class": "INCONCLUSIVE", "reasons": ["x"]},
                                                                           "contrasts": {}}), "NOT-READ")
    if inc.get("label") is not None or inc.get("nomination") != KEEP or inc.get("kakuna_read") != INCONCLUSIVE_READ:
        probs.append(f"an INCONCLUSIVE record: {inc}")
    refused = {
        "another read": rec(4, POSITIVE, 12.0, 3.0, 21.0, read="x72_kakuna_2026-11-25"),
        "another spec": rec(4, POSITIVE, 12.0, 3.0, 21.0, spec_sha256="0" * 64),
        "another rule": rec(4, POSITIVE, 12.0, 3.0, 21.0, rule="d1"),
        "a VOID record": rec(4, POSITIVE, 12.0, 3.0, 21.0, void={"why": "x"}),
        "the wrong K's contrast": rec(3, POSITIVE, 12.0, 3.0, 21.0),
        "X72's banked record": json.loads((X72_DIR / "record" / "kakuna_read.json").read_text()),
    }
    for name, doc in refused.items():
        v = verdict_from_record(4, doc, "NOT-READ")
        if v.get("label") is not None or not v.get("problems"):
            probs.append(f"record verdict labelled {name}: {v}")
    wrong_coef = rec(4, POSITIVE, 12.0, 3.0, 21.0)
    wrong_coef["decision"]["contrasts"]["trend_K4"]["arms"]["end"] = 4
    if verdict_from_record(4, wrong_coef, "NOT-READ").get("label") is not None:
        probs.append("a record whose trend coefficients are not the registered ones was labelled")
    if spec_sha256() != "b1d358daee642b88ebe3cbb2eeddb51fa054071f98fa7ac07faeb45aedf040c4":
        probs.append(f"read_spec_kakuna.json hashes to {spec_sha256()}, not the registered sha256")
    try:
        from main.b1.kakuna_rule import EPS_PP
        if float(EPS_PP) != KAKUNA_EPS_PP:
            probs.append(f"main.b1.kakuna_rule.EPS_PP is {EPS_PP}, not {KAKUNA_EPS_PP}")
    except ImportError as exc:                                      # the registration's own check needs the rule's code
        probs.append(f"main.b1.kakuna_rule is not importable: {exc}")
    return {"self_check": "OK" if not probs else "MISMATCH", "problems": probs,
            "x72_frozen_rule_matrices_compared": len(grid), "deciding_half_width_pp": half, "floor_nats": floor_nats(),
            "targets": {f"round {k}": target(k) for k in range(5)},
            "dose_steps": {f"read round {k}": dose_steps(k) for k in range(1, 5)},
            "trend": {f"trend_K{k}": {"arms": t["arms"], "pp_per_80M_per_rule_unit": 4.0 / t["unit"]} for k, t in TREND.items()},
            "bar_pp_per_80M": BAR_PP_PER_80M, "verdict_cases": got, "record_verdict_cases": got_rec,
            "spec_sha256": spec_sha256()}


# ----------------------------------------------------------------------------------------------- operating characteristics
#: per-round true gains (pp), X74's round 1..4. X72's four measured rounds read +2.00, +1.78, +1.82, +1.52.
GAIN_PATHS = {"no gain": (0.0, 0.0, 0.0, 0.0), "1.5 every round (X72's last round, held)": (1.5, 1.5, 1.5, 1.5),
              "1.3, 1.1, 0.9, 0.7 (X72's fade, continued)": (1.3, 1.1, 0.9, 0.7), "1, 0.5, 0.25, 0": (1.0, 0.5, 0.25, 0.0),
              "1, then nothing": (1.0, 0.0, 0.0, 0.0), "0.5 every round": (0.5, 0.5, 0.5, 0.5),
              "1, then harm": (1.0, -1.0, -1.0, -1.0), "harm at once": (-1.0, -1.0, -1.0, -1.0)}
#: (sigma_L, sigma_F, tau) in pp: a lineage's persistent strength (cancels between a row and its own column), one
#: round's fresh fork-to-fork spread, a final-by-final interaction. X72's four crosses measured row means spreading
#: with an SD of 0.43, 0.70, 0.94 and 0.71 pp (decide_r1..r4), so sigma_F runs to 1.0 here.
CHAIN_SCENARIOS = ((0.0, 0.3, 0.0), (0.5, 0.5, 0.0), (0.0, 1.0, 0.0))
SIG_E_1000 = 1.05                            # the cell noise banked 1,000-pair crosses measured (X70's figure)
HALF_FIXED = Z_095 * math.sqrt(CELL_VAR_PP2 / (N * N))   # 0.3065 pp: the deciding half-width


def simulate(reps: int = 50000, seed: int = 20261204) -> Dict[str, Any]:
    """X72's chain model, unchanged (its ``simulate``): the strength of lineage i's round-k final is G_k + a_i + u_ik,
    a ~ N(0, sig_L^2) persistent, u ~ N(0, sig_F^2) fresh each round; a cell is 50 + row - column + e,
    e ~ N(0, 1.05^2 * 1000 / pairs + tau^2). Score is taken linear in strength."""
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
            for k, g in enumerate(gains, start=1):
                cur = a + rng.normal(0, sig_f, (reps, N))
                base = cur[:, :, None] - prev[:, None, :] + rng.normal(0, sig_cell, (reps, N, N))
                m = base.mean(axis=(1, 2))
                gain, loss = (m + g - HALF_FIXED) > 0, (m + g + HALF_FIXED) < 0
                ends = alive & (~gain | (k == MAX_ROUNDS))
                stop_round[ends] = k
                label[ends & ~gain & ~loss] = 1
                label[ends & loss] = 2
                label[ends & gain] = 3
                read_round[ends] = np.where(loss[ends], k - 1, k)
                alive &= gain & (k < MAX_ROUNDS)
                prev = cur
            chains.append({"sigma_L": sig_l, "sigma_F": sig_f, "tau": tau, "path": name, "gains_pp": list(gains),
                           "p_stop_after_round": [round(float((stop_round == k).mean()), 3) for k in range(1, MAX_ROUNDS + 1)],
                           "p_read_round": [round(float((read_round == k).mean()), 3) for k in range(0, MAX_ROUNDS + 1)],
                           "p_plateau": round(float((label == 1).mean()), 3), "p_dose_harm": round(float((label == 2).mean()), 3),
                           "p_cap": round(float((label == 3).mean()), 3),
                           "mean_rounds": round(float(stop_round.mean()), 2),
                           "mean_training_gpu_h": round(float(stop_round.mean()) * GPU_H_A_ROUND, 1)})
    return {"reps": reps, "seed": seed, "pairs": PAIRS, "sigma_e_at_1000_pairs": SIG_E_1000, "chains": chains}


def _print_sim(res: Dict[str, Any]) -> None:
    print(f"THE CHAIN of at most {MAX_ROUNDS} rounds (CONTINUE iff GAIN; deciding half-width {HALF_FIXED:.4f} pp), "
          f"{GPU_H_A_ROUND} GPU-h of training a round; reps {res['reps']}, rng {res['seed']}; cell noise SD "
          f"{res['sigma_e_at_1000_pairs']} pp at 1,000 pairs (x sqrt(1000 / {res['pairs']})), plus tau")
    print("sig_L  sig_F   tau  path (true gain a round, pp)                 P(stop after round 1 / 2 / 3 / 4)   "
          "P(read round 0 / 1 / 2 / 3 / 4)   P(PLATEAU-AT-REACH)  P(DOSE-HARM)  P(CAP)  mean rounds  mean GPU-h")
    for c in res["chains"]:
        print(f"{c['sigma_L']:>5.2f}  {c['sigma_F']:>5.2f}  {c['tau']:>4.2f}  {c['path']:<44} "
              + " / ".join(f"{p:.3f}" for p in c["p_stop_after_round"]) + "   "
              + " / ".join(f"{p:.3f}" for p in c["p_read_round"])
              + f"   {c['p_plateau']:.3f}  {c['p_dose_harm']:.3f}  {c['p_cap']:.3f}  {c['mean_rounds']:.2f}  {c['mean_training_gpu_h']:.1f}")


def main(argv: Sequence[str]) -> int:
    cmd = argv[1] if len(argv) > 1 else "self-check"
    if cmd == "self-check":
        res = self_check()
        print(json.dumps(res, indent=1))
        return 0 if res["self_check"] == "OK" else 1
    if cmd == "simulate":
        _print_sim(simulate())
        return 0
    if cmd == "decide-round" and len(argv) == 4:
        k = int(argv[2])
        d = decide_round(json.loads(Path(argv[3]).read_text())["h_pp"])
        print(json.dumps({"round": k, "target_step": target(k), **d, "next": next_action(k, d["outcome"], False)}, indent=1))
        return 0
    if cmd == "floor" and 3 <= len(argv) <= 2 + N:
        res = floor([float(x) for x in argv[2:]])
        print(json.dumps(res, indent=1))
        return 0 if res["fired"] is not None else 1
    if cmd == "verdict" and len(argv) == 5:
        res = verdict_from_record(int(argv[2]), json.loads(Path(argv[3]).read_text()), argv[4])
        print(json.dumps(res, indent=1))
        return 0 if res.get("label") is not None or res.get("kakuna_read") == INCONCLUSIVE_READ else 1
    print(__doc__)
    return 2


if __name__ == "__main__":
    sys.exit(main(sys.argv))
