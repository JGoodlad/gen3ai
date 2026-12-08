"""X75's rule: the leg-by-leg stop of the three forks of BOUNDARY-1's candidates past 300M, and the Kakuna DOSE label.

A frozen record of a registration (PREREG.md beside it), not a tool. It reads no game and no run: every input is typed,
or comes from the chain's `legs.tsv`, or from a `main.reads` record. Pure functions, deterministic, no draw.

    python x75_rule.py selfcheck                          the tables below against the three specs and against themselves
    python x75_rule.py next <status> <legs_done>          one run's next action after a leg (PREREG §6.1)
    python x75_rule.py precision-stop <legs_done>         the action when a run's canary FATALs or its startup gate refuses (§7)
    python x75_rule.py read-round <l1> <l2> <l3>          the read round L from the three runs' completed legs (§6.3)
    python x75_rule.py hours-stop <legs.tsv>              the hours stop from the chain's leg table (§6.2)
    python x75_rule.py g4 <round> <REQUIRED GiB> <free GiB>   the disk check before a leg-round's first leg (§13)
    python x75_rule.py verdict <record.json> [<slots.json>]   the Kakuna label from the read's own record (§8.3)

The stop rule is BOUNDARY-1's Amendment 6 item 3 (`python -m main.plateau status <run> --lineage-run <parent> --json`,
field `tier1.status`); this file restates the action it implies, the new bound and the hours stop. The Kakuna class is
`b1_kakuna`'s own; this file converts its psi to pp per 100M, names the label and the licence, and takes the read round
from WHICH of the three registered specs the record carries: no read round is typed.
"""
from __future__ import annotations

import hashlib
import json
import sys
from pathlib import Path
from typing import Any, Dict, List, Optional, Sequence

HERE = Path(__file__).resolve().parent
RULE = "b1_kakuna"
READ_ROUNDS = (0, 1, 2)


def spec_path(L: int) -> Path:
    return HERE / f"read_spec_kakuna_L{L}.json"


def read_name(L: int) -> str:
    return f"x75_kakuna_L{L}_2026-12-07"


PARENTS = ("rb_b1c_s5101", "rb_b1c_s5102", "rb_b1c_s5110")
RUNS = ("rb_x75_b1c_s5101", "rb_x75_b1c_s5102", "rb_x75_b1c_s5110")
PIN = "15136b61634b667bb9da5ccc6647ff9265238829"
LEG_STEPS = 50_000_000
START_MARK = 300_000_000
MAX_LEGS = 2                                  # the bound: 400M
#: THE hours stop, in seconds of launcher wall summed over the chain's legs.tsv: 1.25 x 6 legs x Segment B's mean leg
#: (448,696 s over twelve legs = 37,391.33 s a leg). 280,435 s = 77.9 GPU-h. One number; nothing else states it.
HOURS_STOP_S = 280_435

# -- the stop rule (per run, read only at a leg end) ---------------------------------------------------------------
TIER1_PLATEAU = "TIER1_PLATEAU"
CONTINUE_STATUSES = ("CLIMBING", "FLAT_ONCE", "CONTINUE", "NOT_YET")
STOP, GO_ON, HOLD = "STOP", "CONTINUE", "HOLD"
#: what the CHAIN does when a lineage stops (§6.3): a lineage that stops before finishing leg 1 fixes the read round
#: at 0, so the chain finishes the leg in flight, launches nothing further and HOLDs for the orchestrator's ruling;
#: a stop at or after leg 1 leaves L >= 1 possible and the chain goes on with the other lineages as registered.
CHAIN_HOLD, CHAIN_GO_ON = "HOLD-AFTER-THE-LEG-IN-FLIGHT", "CONTINUE"


def chain_after_stop(legs_done: int) -> str:
    return CHAIN_HOLD if legs_done == 0 else CHAIN_GO_ON
LABEL_PLATEAU = "TIER1-PLATEAU"
LABEL_BOUND = "NOT-PLATEAUED-AT-BOUND"
LABEL_PRECISION = "PRECISION-STOP"


def _check_legs(legs_done: int) -> None:
    if legs_done not in range(0, MAX_LEGS + 1):
        raise ValueError(f"legs_done {legs_done} outside 0..{MAX_LEGS}")


def target(leg: int) -> int:
    """The `--steps` of leg 1 or 2: the next multiple of 50M."""
    if leg not in range(1, MAX_LEGS + 1):
        raise ValueError(f"leg {leg} is not registered (1..{MAX_LEGS})")
    return START_MARK + leg * LEG_STEPS


def next_action(status: str, legs_done: int) -> Dict[str, Any]:
    """One run's action after `legs_done` completed legs (0 = before the first), from its Tier-1 status."""
    _check_legs(legs_done)
    mark = START_MARK + legs_done * LEG_STEPS
    if status == TIER1_PLATEAU:
        return {"action": STOP, "label": LABEL_PLATEAU, "stop_mark": mark, "chain": chain_after_stop(legs_done)}
    if status not in CONTINUE_STATUSES:
        return {"action": HOLD, "label": None, "why": f"status {status!r} is not one the rule names"}
    if legs_done == MAX_LEGS:
        return {"action": STOP, "label": LABEL_BOUND, "stop_mark": mark, "chain": CHAIN_GO_ON}
    return {"action": GO_ON, "label": None, "next_target": target(legs_done + 1)}


def precision_stop(legs_done: int) -> Dict[str, Any]:
    """A run whose canary FATALed or whose startup gate refused: it STOPS at its last completed leg (PREREG §7)."""
    _check_legs(legs_done)
    return {"action": STOP, "label": LABEL_PRECISION, "stop_mark": START_MARK + legs_done * LEG_STEPS,
            "chain": chain_after_stop(legs_done)}


def read_round(legs_done: Sequence[int]) -> int:
    """L = the number of leg marks ALL three runs reached: the least of the three runs' completed legs."""
    if len(legs_done) != len(RUNS):
        raise ValueError(f"need three leg counts, got {list(legs_done)}")
    for x in legs_done:
        _check_legs(x)
    return min(legs_done)


def hours_stop(realised_s: float) -> bool:
    """True iff no further leg may launch: the summed leg walls reached HOURS_STOP_S."""
    return realised_s >= HOURS_STOP_S


def legs_seconds(tsv_text: str) -> int:
    """The realised seconds: the sum of column 5 (the wall, seconds) of the chain's legs.tsv, Segment B's schema
    (run, target, start epoch, end epoch, wall seconds, launcher rc). A row with rc other than 0 is refused: by
    Segment B's ruling a faulted launch is no row."""
    total = 0
    for n, line in enumerate(tsv_text.splitlines(), 1):
        if not line.strip():
            continue
        cols = line.split("\t")
        if len(cols) != 6 or cols[5].strip() != "0":
            raise ValueError(f"legs.tsv line {n}: want 6 tab-separated columns with rc 0, got {line!r}")
        total += int(cols[4])
    return total


# -- G4, the disk check before a leg-round's first leg (PREREG §13) ------------------------------------------------
#: GiB a leg-round needs BEYOND its first leg's own REQUIRED figure: its other two legs' writes plus what the Kakuna
#: lanes write while it trains. Constants, always applied (no "lanes held" variant).
G4_EXTRA_GIB = {1: 2 * 3.5 + 11.0, 2: 2 * 2.8 + 3.8}


def g4(leg_round: int, required_gib: float, free_gib: float) -> Dict[str, Any]:
    if leg_round not in G4_EXTRA_GIB:
        raise ValueError(f"leg-round {leg_round} is not registered (1 or 2)")
    need = required_gib + G4_EXTRA_GIB[leg_round]
    return {"leg_round": leg_round, "needed_gib": round(need, 2), "free_gib": free_gib, "ok": bool(free_gib >= need)}


# -- the Kakuna label ----------------------------------------------------------------------------------------------
POSITIVE, NEGATIVE, SPANS = "POSITIVE", "NEGATIVE", "SPANS-ZERO"
DOSE_PAYS, DOSE_HURTS, DOSE_BELOW_BAR, DOSE_UNRESOLVED = "DOSE-PAYS", "DOSE-HURTS", "DOSE-BELOW-BAR", "DOSE-UNRESOLVED"
BAR_PP_PER_100M = 1.2
KAKUNA_EPS_PP = 0.005                         # b1_kakuna's AT-BOUNDARY band, reused for the bar and the late segment
ARM_ORDER = ("d200", "d250", "d300", "d350", "d400")
#: x = the dose index, 50M a step from 200M. The integer coefficients are the centred x scaled to integers; psi is
#: sum(coef * arm mean); the least-squares slope per 50M is psi / div50, so pp per 100M = psi * 2 / div50. `late` is
#: the contrast about the LAST 50M or 100M the read round holds, which gates the continuation licence (§12).
TREND = {
    0: {"x": (0, 1, 2), "arms": {"d200": -1, "d300": 1}, "div50": 2, "late": "trend_L0", "lead": "lead300_U"},
    1: {"x": (0, 1, 2, 3), "arms": {"d200": -3, "d250": -1, "d300": 1, "d350": 3}, "div50": 10,
        "late": "step350_U", "lead": "lead350_U"},
    2: {"x": (0, 1, 2, 3, 4), "arms": {"d200": -2, "d250": -1, "d350": 1, "d400": 2}, "div50": 10,
        "late": "step400_U", "lead": "lead400_U"},
}
SLOT_MARKS = {0: (), 1: (350,), 2: (350, 400)}
CONTINUATION, NO_CONTINUATION = "CONTINUATION-MAY-BE-REGISTERED", "NO-CONTINUATION-LICENCE"


def _check_round(L: int) -> None:
    if L not in TREND:
        raise ValueError(f"read round {L} is not registered (0, 1 or 2)")


def per_100m(psi: float, L: int) -> float:
    _check_round(L)
    return psi * 2.0 / TREND[L]["div50"]


def trend_psi(means_pp: Sequence[float], L: int) -> float:
    """psi of `trend_L<L>` from the arm means in ARM_ORDER (only the first len(x) are used)."""
    _check_round(L)
    t = TREND[L]
    return sum(t["arms"].get(a, 0) * m for a, m in zip(ARM_ORDER[:len(t["x"])], means_pp))


def kakuna_verdict(L: int, trend_class: str, lo: float, hi: float) -> Dict[str, Any]:
    """The label from `trend_L<L>`'s class and interval ends (the rule's units, pp of psi). A POSITIVE trend reads
    DOSE-PAYS wherever its upper end lies: the bar only splits a trend that is not positive."""
    _check_round(L)
    lo100, hi100 = per_100m(lo, L), per_100m(hi, L)
    at_bar = abs(hi100 - BAR_PP_PER_100M) <= KAKUNA_EPS_PP
    if trend_class == POSITIVE:
        label = DOSE_PAYS
    elif trend_class == NEGATIVE:
        label = DOSE_HURTS
    elif trend_class == SPANS:
        label = DOSE_BELOW_BAR if (hi100 < BAR_PP_PER_100M and not at_bar) else DOSE_UNRESOLVED
    else:
        raise ValueError(f"class {trend_class!r} is not b1_kakuna's")
    return {"read_round": L, "contrast": f"trend_L{L}", "class": trend_class, "label": label,
            "lo_pp_per_100m": lo100, "hi_pp_per_100m": hi100, "bar_pp_per_100m": BAR_PP_PER_100M,
            "at_bar_boundary": bool(trend_class == SPANS and at_bar)}


def continuation_licence(label: str, late_class: str, late_psi_pp: float) -> Dict[str, Any]:
    """§12's licence to REGISTER a further continuation on Kakuna grounds: the label is DOSE-PAYS AND the late
    segment's own contrast is not NEGATIVE AND its point estimate is above 0 by more than 0.005 pp (rule 8)."""
    late_ok = late_class != NEGATIVE and late_psi_pp > KAKUNA_EPS_PP
    ok = label == DOSE_PAYS and late_ok
    return {"licence": CONTINUATION if ok else NO_CONTINUATION, "late_class": late_class, "late_psi_pp": late_psi_pp,
            "late_at_boundary": bool(abs(late_psi_pp) <= KAKUNA_EPS_PP)}


def spec_sha256(L: int) -> str:
    return hashlib.sha256(spec_path(L).read_bytes()).hexdigest()


def round_of_record(record: Dict[str, Any]) -> int:
    """The read round a record belongs to: the registered spec whose sha256 AND read name it carries. Refuses any
    other record; the read round is never typed."""
    sha, name = record.get("spec_sha256"), record.get("read")
    for L in READ_ROUNDS:
        if spec_path(L).exists() and sha == spec_sha256(L):
            if name != read_name(L) or record.get("rule") != RULE:
                raise ValueError(f"the record carries the L{L} spec's sha256 but read {name!r}, rule {record.get('rule')!r}")
            return L
    raise ValueError(f"not X75's record: its spec_sha256 {str(sha)[:16]}... is none of the three registered specs'")


def slot_problems(L: int, record: Dict[str, Any], slots: Optional[Dict[str, str]]) -> List[str]:
    """§8.2's check, made automatic: every slot file the record played hashes to the amendment's `slots` map
    ({label: sha256}, committed with the amendment as `slots_L<L>.json`). A problem is a HOLD, never a read."""
    want = [f"d{m}_s{p.rsplit('_s', 1)[1]}" for m in SLOT_MARKS[L] for p in PARENTS]
    if not want:
        return []
    if slots is None:
        return [f"read round {L} plays slot files and no amendment slots map was given"]
    out = []
    if sorted(slots) != sorted(want):
        out.append(f"the slots map names {sorted(slots)}, the read round's slots are {sorted(want)}")
    models = record.get("models") or {}
    for lab in want:
        got = (models.get(lab) or {}).get("sha256")
        if got is None or got != slots.get(lab):
            out.append(f"{lab}: the record played sha256 {str(got)[:16]}..., the amendment pins {str(slots.get(lab))[:16]}...")
    return out


def verdict_from_record(record: Dict[str, Any], slots: Optional[Dict[str, str]] = None) -> Dict[str, Any]:
    """The label and the licence from a `main.reads record` file. The read round comes from the record's spec; a slot
    file off the amendment's sha256 refuses; no number is typed."""
    L = round_of_record(record)
    problems = slot_problems(L, record, slots)
    if problems:
        raise ValueError("slot files off the amendment (a HOLD, §8.2): " + "; ".join(problems))
    dec = record["decision"]
    if dec["decision"]["class"] != "CLASSIFIED":
        return {"read_round": L, "label": None, "class": "INCONCLUSIVE", "reasons": dec["decision"].get("reasons")}
    c = dec["contrasts"][f"trend_L{L}"]
    out = kakuna_verdict(L, c["class"], float(c["lo_pp"]), float(c["hi_pp"]))
    out["psi_pp_per_100m"] = per_100m(float(c["psi_pp"]), L)
    late = dec["contrasts"][TREND[L]["late"]]
    out["continuation"] = continuation_licence(out["label"], late["class"], float(late["psi_pp"]))
    out["continuation"]["late_contrast"] = TREND[L]["late"]
    lead = dec["contrasts"][TREND[L]["lead"]]
    out["lead"] = {"contrast": TREND[L]["lead"], "class": lead["class"], "psi_pp": lead["psi_pp"],
                   "lo_pp": lead["lo_pp"], "hi_pp": lead["hi_pp"],
                   "nomination_read_may_be_registered": bool(out["label"] == DOSE_PAYS and lead["class"] == POSITIVE)}
    for name, r in dec["contrasts"].items():
        if name not in (f"trend_L{L}", TREND[L]["late"], TREND[L]["lead"]):
            out.setdefault("reported", {})[name] = {"class": r["class"], "psi_pp": r["psi_pp"],
                                                    "lo_pp": r["lo_pp"], "hi_pp": r["hi_pp"]}
    return out


# -- the self-check ------------------------------------------------------------------------------------------------
def _fake_record(L: int, trend: Sequence[Any], late: Sequence[Any], lead: Sequence[Any],
                 slot_sha: str = "a" * 64) -> Dict[str, Any]:
    def c(cls: str, psi: float, lo: float, hi: float) -> Dict[str, Any]:
        return {"class": cls, "psi_pp": psi, "lo_pp": lo, "hi_pp": hi}
    cons = {f"trend_L{L}": c(*trend), TREND[L]["lead"]: c(*lead)}
    if TREND[L]["late"] != f"trend_L{L}":
        cons[TREND[L]["late"]] = c(*late)
    models = {f"d{m}_s{p.rsplit('_s', 1)[1]}": {"sha256": slot_sha} for m in SLOT_MARKS[L] for p in PARENTS}
    return {"read": read_name(L), "rule": RULE, "spec_sha256": spec_sha256(L), "models": models,
            "decision": {"decision": {"class": "CLASSIFIED"}, "contrasts": cons}}


def self_check() -> Dict[str, Any]:
    problems: List[str] = []

    def refuses(fn: Any, *a: Any) -> bool:
        try:
            fn(*a)
        except ValueError:
            return True
        except Exception as e:  # noqa: BLE001 - anything but a clean refusal is the defect this guards
            problems.append(f"{fn.__name__}{a} raised {type(e).__name__}, not a clean refusal")
            return True
        return False

    for L, t in TREND.items():
        xs = t["x"]
        xbar = sum(xs) / len(xs)
        coef = [t["arms"].get(a, 0) for a in ARM_ORDER[:len(xs)]]
        if sum(coef) != 0:
            problems.append(f"L{L}: coefficients do not sum to 0")
        scale = {round(c / (x - xbar), 9) for c, x in zip(coef, xs) if abs(x - xbar) > 1e-12}
        if len(scale) != 1 or any(c != 0 for c, x in zip(coef, xs) if abs(x - xbar) <= 1e-12):
            problems.append(f"L{L}: coefficients are not the centred dose index")
        line = [0.5 * x for x in xs]            # exactly 1 pp per 100M
        if abs(per_100m(trend_psi(line, L), L) - 1.0) > 1e-12:
            problems.append(f"L{L}: a line of 1 pp per 100M reads {per_100m(trend_psi(line, L), L)}")
        if abs(per_100m(trend_psi([7.0] * len(xs), L), L)) > 1e-12:
            problems.append(f"L{L}: a flat line does not read 0")
        if not spec_path(L).exists():
            problems.append(f"read_spec_kakuna_L{L}.json is missing")
            continue
        spec = json.loads(spec_path(L).read_text())
        cons = spec["decision"]["params"]["contrasts"]
        if cons.get(f"trend_L{L}", {}).get("arms") != dict(t["arms"]):
            problems.append(f"spec L{L}: trend arms differ from the rule's")
        if [k for k in cons if k.startswith("trend_L")] != [f"trend_L{L}"]:
            problems.append(f"spec L{L}: it must hold its own trend and no other")
        if t["late"] not in cons or t["lead"] not in cons:
            problems.append(f"spec L{L}: the late or the lead contrast is missing")
        arms = sorted({m["arm"] for m in spec["models"].values()})
        want = sorted([f"d{200 + 50 * i}" for i in range(len(xs))] + ["nom"])
        if arms != want:
            problems.append(f"spec L{L}: arms {arms} != {want} (only its own models)")
        slots = sorted(k for k, m in spec["models"].items() if m["ref"]["kind"] == "final")
        if slots != sorted(f"d{m}_s{p.rsplit('_s', 1)[1]}" for m in SLOT_MARKS[L] for p in PARENTS):
            problems.append(f"spec L{L}: its slot models are not the read round's")
        if spec.get("read") != read_name(L) or spec["decision"]["rule"] != RULE or spec.get("pin") != PIN:
            problems.append(f"spec L{L}: read / rule / pin differ from the rule's constants")
    # the stop rule's table
    table = {(TIER1_PLATEAU, 0): STOP, (TIER1_PLATEAU, 1): STOP, (TIER1_PLATEAU, 2): STOP,
             ("CLIMBING", 0): GO_ON, ("CLIMBING", 1): GO_ON, ("CLIMBING", 2): STOP,
             ("FLAT_ONCE", 1): GO_ON, ("FLAT_ONCE", 2): STOP, ("NOT_YET", 0): GO_ON, ("CONTINUE", 1): GO_ON,
             ("MISSING_NODE", 1): HOLD, ("", 0): HOLD}
    for (st, n), want_a in table.items():
        if next_action(st, n)["action"] != want_a:
            problems.append(f"next_action({st!r}, {n}) != {want_a}")
    if next_action("CLIMBING", 2)["label"] != LABEL_BOUND or next_action(TIER1_PLATEAU, 1)["label"] != LABEL_PLATEAU:
        problems.append("stop labels")
    if precision_stop(1) != {"action": STOP, "label": LABEL_PRECISION, "stop_mark": 350_000_000, "chain": CHAIN_GO_ON}:
        problems.append("precision_stop")
    # a lineage that stops before finishing leg 1 fixes L at 0: the chain HOLDs; a later stop does not
    if (precision_stop(0)["chain"], precision_stop(1)["chain"], precision_stop(2)["chain"],
            next_action(TIER1_PLATEAU, 0)["chain"], next_action(TIER1_PLATEAU, 1)["chain"],
            next_action("CLIMBING", 2)["chain"]) != (CHAIN_HOLD, CHAIN_GO_ON, CHAIN_GO_ON, CHAIN_HOLD, CHAIN_GO_ON,
                                                    CHAIN_GO_ON):
        problems.append("chain_after_stop")
    if (target(1), target(2)) != (350_000_000, 400_000_000):
        problems.append("targets")
    if [read_round(x) for x in ((0, 0, 0), (1, 1, 1), (2, 1, 2), (2, 2, 2), (1, 0, 0), (2, 2, 0))] != [0, 1, 1, 2, 0, 0]:
        problems.append("read_round")
    # the hours stop: ONE number, in seconds, from the leg table
    if hours_stop(HOURS_STOP_S - 1) or not hours_stop(HOURS_STOP_S) or HOURS_STOP_S != round(1.25 * 6 * 448_696 / 12):
        problems.append("hours stop")
    if (g4(1, 15.68, 33.67)["ok"], g4(1, 15.68, 33.69)["ok"], g4(1, 15.68, 62.0)["needed_gib"],
            g4(2, 15.64, 25.03)["ok"], g4(2, 15.64, 25.05)["ok"]) != (False, True, 33.68, False, True):
        problems.append("g4")
    if not refuses(g4, 3, 15.6, 60.0):
        problems.append("g4 accepted leg-round 3")
    tsv = "rb_x75_b1c_s5101\t350000000\t1\t37571\t37570\t0\nrb_x75_b1c_s5102\t350000000\t2\t36991\t36989\t0\n"
    if legs_seconds(tsv) != 74_559 or hours_stop(legs_seconds(tsv)):
        problems.append("legs_seconds")
    if not refuses(legs_seconds, "rb_x75_b1c_s5101\t350000000\t1\t2\t1452\t1\n"):
        problems.append("legs_seconds accepted a row with rc 1")
    # an unregistered read round is a clean refusal everywhere
    for fn, a in ((per_100m, (1.0, 3)), (trend_psi, ([0.0] * 5, 3)), (kakuna_verdict, (3, SPANS, -1.0, 1.0)),
                  (read_round, ((3, 0, 0),)), (next_action, ("CLIMBING", 3)), (target, (3,))):
        if not refuses(fn, *a):
            problems.append(f"{fn.__name__}{a} did not refuse")

    def psi_of(v100: float, L: int) -> float:
        return v100 * TREND[L]["div50"] / 2.0
    cases = [(2, POSITIVE, 0.2, 2.0, DOSE_PAYS), (2, POSITIVE, 0.1, 0.9, DOSE_PAYS), (2, NEGATIVE, -2.0, -0.2, DOSE_HURTS),
             (2, SPANS, -0.5, 1.0, DOSE_BELOW_BAR), (2, SPANS, -0.5, 1.5, DOSE_UNRESOLVED),
             (2, SPANS, -0.5, 1.2 - 0.004, DOSE_UNRESOLVED), (2, SPANS, -0.5, 1.2 - 0.006, DOSE_BELOW_BAR),
             (1, SPANS, -0.5, 1.2 + 0.004, DOSE_UNRESOLVED), (0, SPANS, -0.5, 1.1, DOSE_BELOW_BAR)]
    for L, cls, lo100, hi100, want_l in cases:
        got = kakuna_verdict(L, cls, psi_of(lo100, L), psi_of(hi100, L))["label"]
        if got != want_l:
            problems.append(f"label L{L} {cls} hi {hi100}: {got} != {want_l}")
    lic = [(DOSE_PAYS, SPANS, 0.4, CONTINUATION), (DOSE_PAYS, POSITIVE, 2.0, CONTINUATION),
           (DOSE_PAYS, SPANS, 0.004, NO_CONTINUATION), (DOSE_PAYS, SPANS, -0.3, NO_CONTINUATION),
           (DOSE_PAYS, NEGATIVE, -2.5, NO_CONTINUATION), (DOSE_UNRESOLVED, POSITIVE, 2.0, NO_CONTINUATION)]
    for label, cls, psi, want_c in lic:
        if continuation_licence(label, cls, psi)["licence"] != want_c:
            problems.append(f"licence {label} {cls} {psi} != {want_c}")
    # the record path: the read round from the spec the record carries, the slots against the amendment
    if all(spec_path(L).exists() for L in READ_ROUNDS):
        good = {f"d{m}_s{s}": "a" * 64 for m in (350, 400) for s in ("5101", "5102", "5110")}
        rec2 = _fake_record(2, (POSITIVE, 10.0, 2.0, 18.0), (SPANS, 0.9, -1.4, 3.2), (SPANS, 1.0, -1.2, 3.2))
        v = verdict_from_record(rec2, good)
        if (v["read_round"], v["label"], v["continuation"]["licence"]) != (2, DOSE_PAYS, CONTINUATION):
            problems.append("verdict_from_record L2")
        if abs(v["psi_pp_per_100m"] - 2.0) > 1e-12 or v["lead"]["nomination_read_may_be_registered"]:
            problems.append("verdict_from_record L2 units / lead")
        if not refuses(verdict_from_record, rec2, None) or not refuses(verdict_from_record, rec2, {**good, "d400_s5110": "b" * 64}):
            problems.append("a slot file off the amendment was not refused")
        rec1 = _fake_record(1, (SPANS, 1.0, -2.0, 4.0), (SPANS, 0.2, -2.0, 2.4), (POSITIVE, 3.0, 0.5, 5.5))
        v1 = verdict_from_record(rec1, {k: x for k, x in good.items() if k.startswith("d350")})
        if (v1["read_round"], v1["label"], v1["continuation"]["licence"]) != (1, DOSE_BELOW_BAR, NO_CONTINUATION):
            problems.append("verdict_from_record L1")
        rec0 = _fake_record(0, (POSITIVE, 3.0, 0.5, 5.5), (), (SPANS, 0.0, -2.0, 2.0))
        v0 = verdict_from_record(rec0)
        if (v0["read_round"], v0["label"], v0["continuation"]["licence"]) != (0, DOSE_PAYS, CONTINUATION):
            problems.append("verdict_from_record L0")
        for bad in ({**rec2, "spec_sha256": "0" * 64}, {**rec2, "read": read_name(1)}, {**rec2, "rule": "other"}):
            if not refuses(verdict_from_record, bad, good):
                problems.append("a record of another read, rule or spec was not refused")
    # a missing or unreadable input file is a clean REFUSED (exit 3) at the command line, never a traceback
    import contextlib
    import io
    for argv in (["verdict", str(HERE / "no_such_record.json")], ["hours-stop", str(HERE / "no_such_legs.tsv")],
                 ["verdict", str(spec_path(2)), str(HERE / "no_such_slots.json")], ["verdict", str(HERE / "x75_rule.py")]):
        buf = io.StringIO()
        try:
            with contextlib.redirect_stdout(buf):
                rc = main(argv)
        except Exception as e:  # noqa: BLE001 - a traceback here is the defect this case guards
            problems.append(f"main({argv[0]} <missing or unreadable file>) raised {type(e).__name__}")
            continue
        if rc != 3 or not buf.getvalue().startswith("REFUSED:"):
            problems.append(f"main({argv}) -> rc {rc}, {buf.getvalue()[:40]!r}: want a REFUSED, exit 3")
    return {"ok": not problems, "problems": problems, "hours_stop_s": HOURS_STOP_S, "bar_pp_per_100m": BAR_PP_PER_100M,
            "targets": [target(1), target(2)],
            "spec_sha256": {str(L): (spec_sha256(L) if spec_path(L).exists() else None) for L in READ_ROUNDS}}


def main(argv: Sequence[str]) -> int:
    try:
        if not argv or argv[0] == "selfcheck":
            res = self_check()
            print(json.dumps(res, indent=1))
            return 0 if res["ok"] else 1
        if argv[0] == "next" and len(argv) == 3:
            print(json.dumps(next_action(argv[1], int(argv[2])), indent=1))
            return 0
        if argv[0] == "precision-stop" and len(argv) == 2:
            print(json.dumps(precision_stop(int(argv[1])), indent=1))
            return 0
        if argv[0] == "read-round" and len(argv) == 4:
            print(read_round([int(x) for x in argv[1:]]))
            return 0
        if argv[0] == "hours-stop" and len(argv) == 2:
            s = legs_seconds(Path(argv[1]).read_text())
            print(json.dumps({"realised_s": s, "hours_stop_s": HOURS_STOP_S, "realised_gpu_h": round(s / 3600.0, 2),
                              "no_further_leg": hours_stop(s)}, indent=1))
            return 0
        if argv[0] == "g4" and len(argv) == 4:
            print(json.dumps(g4(int(argv[1]), float(argv[2]), float(argv[3])), indent=1))
            return 0
        if argv[0] == "verdict" and len(argv) in (2, 3):
            slots = json.loads(Path(argv[2]).read_text()) if len(argv) == 3 else None
            print(json.dumps(verdict_from_record(json.loads(Path(argv[1]).read_text()), slots), indent=1))
            return 0
    except (ValueError, OSError, KeyError, TypeError) as e:     # OSError: a missing file; ValueError holds a JSON error
        print(f"REFUSED: {type(e).__name__}: {e}")
        return 3
    print(__doc__)
    return 2


if __name__ == "__main__":
    sys.exit(main(sys.argv[1:]))
