"""G1 REF-CAL's FROZEN RULE (PREREG §6-§8): does a fixed-reference in-house cross on the U panels track the banked
Kakuna reads?  Registered before any in-house game on a U panel was played; never edited after the first leg starts.

    python refcal_rule.py selfcheck                      # the rule's own checks on the committed records (no game)
    python refcal_rule.py kakuna                         # the banked Kakuna side as the rule reads it
    python refcal_rule.py power [--sims N]               # the operating characteristics (power.log)
    python refcal_rule.py decide --legs R1 R2 R3 [--pool RP] [--out verdict.json]

``decide`` takes the three U legs' ``report.json`` (``python -m main.refcal.cross``, schema ``g1_refcal_leg_v1``);
``--pool`` is the pool leg, REPORTED beside and never deciding.

THE DATA.  47 calibrated files f (``files.json``) and 59 file-reads (f, r): file f's rate against Kakuna on U in the
banked read r (x72, x74, x75, x76).  K[f, r] is the mean over the three U panels of wins / games (a tie a non-win:
``b1_kakuna``'s own rate), in pp, from the committed record.  H[f] is the file's in-house score, in pp: the unweighted
mean over the 21 cells (7 references x 3 U panels) of the cell score (wins + half the draws over the games).

THE STATISTICS (each a function of H and K; arm coefficients are READ from the Kakuna records, never restated).

* ``b_S``: the least-squares slope of K on H over the 39 swap-family file-reads, both centred WITHIN their read
  (files that shared Kakuna deals).  ``b_pre``: the same without X76's 12 file-reads (the slope learned at <= 460M).
  ``b_swap1`` / ``b_swap2`` / ``b_swap3``: ``b_S`` on ONE lineage's file-reads (the replication across lineages;
  only their POINT is read).
* ``c1``: the in-house contrast of X72's ``plat_U`` (the 380M swap finals minus C0).   Kakuna: POSITIVE.
* ``c2``: the in-house contrast of X74's ``dose_U`` (460M minus 300M).                 Kakuna: POSITIVE.
* ``p3``: the PREDICTED Kakuna dose effect of X76's ``late_U``, ``b_pre`` x its in-house contrast / 4, pp per 80M;
  ``d3`` = the banked Kakuna ``late_U`` / 4 minus ``p3``.                               Kakuna: DOSE-BELOW-BAR.
* ``p4``: the same for X75's ``trend_L1``, ``b_S`` x its in-house contrast / 5, pp per 100M; ``d4`` likewise.
                                                                                        Kakuna: DOSE-BELOW-BAR.

THE INTERVALS.  One bootstrap, ``DRAWS`` draws at ``SEED``, the 47 files FIXED (the claim is about these files;
three swap lineages cannot carry a lineage-clustered interval).  ``lo`` / ``hi`` are the 5 % / 95 % percentiles (the
90 % interval every CONDITION reads); ``lo99`` / ``hi99`` the 0.5 % / 99.5 % ones (the 99 % interval a CONTRADICTION
needs: DOES-NOT-TRACK is a finding, and five contradiction tests at 90 % would call a perfect proxy one in six times).  Kakuna side: per read and panel,
the teams WE pilot resampled with replacement, ONE resample shared by every file of the read (``b1_kakuna``'s index
scheme; the shared deals stay shared).  In-house side: each cell's 500 pairs redrawn from its own pentanomial counts.

THE CLASS (rule 8: an end within its EPS of its threshold is AT-BOUNDARY and can only yield UNRESOLVED).

    TRACKS          iff  lo(b_S) > 0  and  lo(b_pre) > 0  and  lo(c1) > 0  and  lo(c2) > 0
                         and  hi(p3) < 1.25 pp per 80M  and  hi(p4) < 1.2 pp per 100M      (90 % ends)
                         and  each lineage's own slope b_swap1, b_swap2, b_swap3 > 0        (points)
                         and no contradiction below
    DOES-NOT-TRACK  iff  a CONTRADICTION at 99 %: hi99(b_S) < 0, hi99(c1) < 0, hi99(c2) < 0, or the 99 % interval
                         of d3 or of d4 excludes 0 (the in-house cross predicts a dose effect the Kakuna games
                         exclude)
    UNRESOLVED      otherwise
    INCONCLUSIVE    a leg is missing, not read, or not the registered leg: no statistic, no class

STDLIB + numpy.
"""
from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path
from typing import Any, Dict, List, Mapping, Optional, Sequence, Tuple

import numpy as np

HERE = Path(__file__).resolve().parent
REPO = HERE.parents[3]
MANIFEST = HERE / "files.json"
LEG_SCHEMA = "g1_refcal_leg_v1"
READS = ("x72", "x74", "x75", "x76")
PANELS = ("forum72", "heldout72_hpfix", "p72")
PAIRS = 500
N_REFS = 7
DRAWS = 10_000
SEED = 20261219
LEVEL = 0.90                 # the interval every condition reads
CONTRA_LEVEL = 0.99          # the interval a contradiction needs
#: the four calls: name -> (read, the record's contrast, divisor to the record's dose unit, the banked class)
CALLS = {"c1": ("x72", "plat_U", 1.0, "POSITIVE"), "c2": ("x74", "dose_U", 1.0, "POSITIVE"),
         "c3": ("x76", "late_U", 4.0, "SPANS-ZERO"), "c4": ("x75", "trend_L1", 5.0, "SPANS-ZERO")}
BAR_PP_PER_80M = 1.25        # X76's registered futility bar on late_U's upper end (x76_rule.BAR_PP_PER_80M)
BAR_PP_PER_100M = 1.2        # X75's registered bar on trend_L1's upper end (x75_rule.BAR_PP_PER_100M)
EPS_PP = 0.005               # b1_kakuna's AT-BOUNDARY band, for every pp quantity
EPS_SLOPE = 0.005            # the same band for the slopes (Kakuna pp per in-house pp)
PAIR_POINTS = np.array([0.0, 0.5, 1.0, 1.5, 2.0])   # a mirrored pair's game points, the row file's side
LINEAGES = ("swap1", "swap2", "swap3")              # files.json's swap lineages (the seed's last digit)
TRACKS, NOT, UNRESOLVED, INCONCLUSIVE = "TRACKS", "DOES-NOT-TRACK", "UNRESOLVED", "INCONCLUSIVE"


class RuleError(Exception):
    """An input that is not what the registration names (a refusal, never a fallback)."""


# ------------------------------------------------------------------------------------------------- the Kakuna side
class Kakuna:
    """The banked Kakuna side: the 59 file-reads, their point rates, their per-team counts and the calls' weights."""

    def __init__(self, manifest: Mapping[str, Any]):
        cal = manifest["calibrated"]
        self.ids: List[str] = [c["id"] for c in cal]
        self.family = np.array([c["family"] for c in cal])
        self.lineage = [c["lineage"] for c in cal]
        by_sha = {c["sha256"]: i for i, c in enumerate(cal)}
        self.fr_read: List[str] = []
        self.fr_label: List[str] = []
        self.fr_file: List[int] = []
        self.k_pp: List[float] = []
        self.counts: Dict[str, Dict[str, Tuple[np.ndarray, np.ndarray]]] = {}   # read -> panel -> (wins, games)
        self.w_k: Dict[str, np.ndarray] = {}          # call -> weights over the 59 file-reads
        self.w_h: Dict[str, np.ndarray] = {}          # call -> weights over the 47 files
        self.banked: Dict[str, Dict[str, Any]] = {}   # call -> the record's own psi / interval / class
        for tag in READS:
            rec = json.loads((REPO / manifest["kakuna_records"][tag]).read_text())
            if rec["code"]["pin"] != manifest["play_pin"] or rec["completeness"]["class"] != "COMPLETE":
                raise RuleError(f"{tag}: not a COMPLETE read at the pin")
            labels = list(rec["models"])
            start = len(self.fr_read)
            for lab in labels:
                sha = rec["models"][lab]["sha256"]
                if sha not in by_sha or cal[by_sha[sha]]["kakuna"].get(tag, {}).get("key") != lab:
                    raise RuleError(f"{tag}: {lab} is not a calibrated file of files.json")
                rates = [rec["decision"]["per_run"][lab][p]["rate"] for p in PANELS]
                self.fr_read.append(tag)
                self.fr_label.append(lab)
                self.fr_file.append(by_sha[sha])
                self.k_pp.append(100.0 * float(np.mean(rates)))
            self.counts[tag] = {}
            for p in PANELS:
                cells = [np.array(rec["inputs"]["cells"][lab][p]["rows"], dtype=float).reshape(-1, 6)
                         for lab in labels]
                n_teams = int(max(c[:, 0].max() for c in cells)) + 1
                w, n = np.zeros((len(labels), n_teams)), np.zeros((len(labels), n_teams))
                for i, c in enumerate(cells):
                    np.add.at(w[i], c[:, 0].astype(int), c[:, 3])
                    np.add.at(n[i], c[:, 0].astype(int), c[:, 2])
                    got = w[i].sum() / n[i].sum()
                    if abs(got - rec["decision"]["per_run"][labels[i]][p]["rate"]) > 1e-12:
                        raise RuleError(f"{tag}: {labels[i]} on {p}: the rows give {got}, the record another rate")
                if np.any(n.sum(axis=0) == 0):              # the resample is over the teams we PILOTED
                    raise RuleError(f"{tag}: a team of {p} was piloted by no file of the read")
                self.counts[tag][p] = (w, n)
            for call, (ctag, cname, div, klass) in CALLS.items():
                if ctag != tag:
                    continue
                con = rec["decision"]["contrasts"][cname]
                wk, wh = np.zeros(len(labels)), np.zeros(len(cal))
                for arm, coef in con["arms"].items():
                    runs = rec["decision"]["arms"][arm]
                    for lab in runs:
                        wk[labels.index(lab)] += coef / len(runs)
                        wh[by_sha[rec["models"][lab]["sha256"]]] += coef / len(runs)
                if con["class"] != klass or sorted(con["panels"]) != sorted(PANELS):
                    raise RuleError(f"{tag}: {cname} is {con['class']} on {con['panels']}, registered {klass} on U")
                self.w_h[call] = wh
                self.banked[call] = {"read": tag, "contrast": cname, "divisor": div, "class": klass,
                                     "psi_pp": con["psi_pp"] / div, "lo_pp": con["lo_pp"] / div,
                                     "hi_pp": con["hi_pp"] / div}
                self.w_k[call] = np.concatenate([np.zeros(start), wk])
        n_fr = len(self.fr_read)
        self.w_k = {c: np.concatenate([w, np.zeros(n_fr - len(w))]) for c, w in self.w_k.items()}
        self.k = np.array(self.k_pp)
        self.fr_file_a = np.array(self.fr_file)
        self.fr_read_a = np.array(self.fr_read)
        self.swap = self.family[self.fr_file_a] == "swap"
        self.fr_lineage = np.array(self.lineage)[self.fr_file_a]
        if sorted(set(self.fr_lineage[self.swap])) != list(LINEAGES):
            raise RuleError(f"the swap lineages are {sorted(set(self.fr_lineage[self.swap]))}, not {LINEAGES}")
        for call, b in self.banked.items():           # the rule reads the record as the record reads itself
            got = float(self.k @ self.w_k[call]) / b["divisor"]
            if abs(got - b["psi_pp"]) > 1e-9:
                raise RuleError(f"{call}: the rule's Kakuna contrast {got} is not the record's {b['psi_pp']}")

    def bootstrap(self, draws: int, rng: np.random.Generator) -> np.ndarray:
        """``draws x 59`` resampled K (pp): per read and panel ONE resample of the teams we pilot, every file's."""
        out = np.zeros((draws, len(self.fr_read)))
        col = 0
        for tag in READS:
            n_files = self.counts[tag][PANELS[0]][0].shape[0]
            acc = np.zeros((draws, n_files))
            for p in PANELS:
                w, n = self.counts[tag][p]
                pick = rng.integers(0, w.shape[1], size=(draws, w.shape[1]))
                cnt = np.stack([np.bincount(row, minlength=w.shape[1]) for row in pick]).astype(float)
                acc += (cnt @ w.T) / (cnt @ n.T)
            out[:, col:col + n_files] = 100.0 * acc / len(PANELS)
            col += n_files
        return out


# ----------------------------------------------------------------------------------------------- the in-house side
def load_legs(paths: Sequence[Path], manifest: Mapping[str, Any],
              want: Sequence[Optional[str]] = PANELS) -> Tuple[np.ndarray, List[str]]:
    """``(counts, problems)``: ``counts`` is legs x 47 x 7 x 5 pentanomial pair counts in ``want``'s leg order.
    Each leg is ONE venue and ONE regime, and no two legs share a regime (a leg's panel is in its regime: a U leg
    that played the pool, or two legs on one panel, is refused)."""
    rows = [c["sha256"] for c in manifest["calibrated"]]
    cols = [r["sha256"] for r in manifest["references"]]
    by_panel: Dict[Optional[str], np.ndarray] = {}
    regimes: Dict[Optional[str], str] = {}
    problems: List[str] = []
    for path in paths:
        doc = json.loads(Path(path).read_text())
        where = f"{path}"
        if doc.get("schema") != LEG_SCHEMA or doc.get("rehearsal") or not doc.get("read"):
            problems.append(f"{where}: not a read {LEG_SCHEMA} leg ({doc.get('inconclusive') or 'no reason given'})")
            continue
        if (doc.get("play_pin") != manifest["play_pin"] or doc.get("pairs") != PAIRS
                or doc.get("row_sha256") != rows or doc.get("col_sha256") != cols):
            problems.append(f"{where}: not the registered cross (pin, pairs, the 47 rows and 7 columns in order)")
            continue
        if len(doc.get("played_on") or ()) != 1 or len(doc.get("regime_ids") or ()) != 1:
            problems.append(f"{where}: more than one venue or regime")
            continue
        cnt = np.array(doc["pair_counts"], dtype=float)
        mat = np.array(doc["matrix_pp"], dtype=float)
        if cnt.shape != (len(rows), len(cols), 5) or np.any(cnt.sum(axis=2) != PAIRS):
            problems.append(f"{where}: a cell does not hold exactly {PAIRS} pairs")
            continue
        if np.max(np.abs(100.0 * (cnt @ PAIR_POINTS) / (2 * PAIRS) - mat)) > 1e-9:
            problems.append(f"{where}: pair_counts do not reproduce matrix_pp")
            continue
        if doc.get("panel") in by_panel:
            problems.append(f"{where}: leg {doc.get('panel')} given twice")
        by_panel[doc.get("panel")] = cnt
        regimes[doc.get("panel")] = str(doc["regime_ids"][0])
    if len(set(regimes.values())) != len(regimes):
        problems.append(f"two legs share a regime id: {regimes}")
    missing = [str(p) for p in want if p not in by_panel]
    if missing or len(by_panel) != len(want):
        problems.append(f"legs wanted {list(want)}, missing {missing}, got {sorted(map(str, by_panel))}")
    if problems:
        return np.zeros((0, len(rows), len(cols), 5)), problems
    return np.stack([by_panel[p] for p in want]), []


def scores(counts: np.ndarray) -> np.ndarray:
    """H (47,) in pp from legs x 47 x 7 x 5 counts: the mean over legs and references of the cell score."""
    return (100.0 * (counts @ PAIR_POINTS) / (2 * PAIRS)).mean(axis=(0, 2))


def bootstrap_scores(counts: np.ndarray, draws: int, rng: np.random.Generator) -> np.ndarray:
    """``draws x 47`` resampled H: each cell's pairs redrawn from its own pentanomial counts."""
    legs, n_rows, n_cols, _ = counts.shape
    out = np.zeros((draws, n_rows))
    for leg in range(legs):
        for i in range(n_rows):
            for j in range(n_cols):
                c = counts[leg, i, j]
                out[:, i] += rng.multinomial(int(c.sum()), c / c.sum(), size=draws) @ PAIR_POINTS
    return 100.0 * out / (2 * PAIRS * legs * n_cols)


# -------------------------------------------------------------------------------------------------- the statistics
def slope(h: np.ndarray, k: np.ndarray, files: np.ndarray, reads: np.ndarray, mask: np.ndarray) -> np.ndarray:
    """The within-read least-squares slope of K on H over the file-reads in ``mask``; ``h`` is (..., 47), ``k`` is
    (..., 59), broadcast over leading (bootstrap) axes."""
    x, y = h[..., files[mask]], k[..., mask]
    r = reads[mask]
    xc, yc = np.array(x, dtype=float), np.array(y, dtype=float)
    for tag in np.unique(r):
        g = r == tag
        xc[..., g] = x[..., g] - x[..., g].mean(axis=-1, keepdims=True)
        yc[..., g] = y[..., g] - y[..., g].mean(axis=-1, keepdims=True)
    return (xc * yc).sum(axis=-1) / (xc * xc).sum(axis=-1)


def statistics(kk: Kakuna, h: np.ndarray, k: np.ndarray) -> Dict[str, np.ndarray]:
    """Every deciding quantity (module docstring) from H (..., 47) and K (..., 59)."""
    pre = kk.swap & (kk.fr_read_a != "x76")
    b_s = slope(h, k, kk.fr_file_a, kk.fr_read_a, kk.swap)
    b_pre = slope(h, k, kk.fr_file_a, kk.fr_read_a, pre)
    out = {"b_S": b_s, "b_pre": b_pre, "c1": h @ kk.w_h["c1"], "c2": h @ kk.w_h["c2"]}
    for name in LINEAGES:
        out["b_" + name] = slope(h, k, kk.fr_file_a, kk.fr_read_a, kk.swap & (kk.fr_lineage == name))
    for call, b in (("c3", b_pre), ("c4", b_s)):
        div = CALLS[call][2]
        pred = b * (h @ kk.w_h[call]) / div
        out["p" + call[1]] = pred
        out["d" + call[1]] = (k @ kk.w_k[call]) / div - pred
    return out


def intervals(point: Mapping[str, Any], boot: Mapping[str, np.ndarray]) -> Dict[str, Dict[str, float]]:
    qs = [(1 - LEVEL) / 2, 1 - (1 - LEVEL) / 2, (1 - CONTRA_LEVEL) / 2, 1 - (1 - CONTRA_LEVEL) / 2]
    out: Dict[str, Dict[str, float]] = {}
    for name in point:
        lo, hi, lo99, hi99 = (float(x) for x in np.quantile(boot[name], qs))
        out[name] = {"point": float(point[name]), "lo": lo, "hi": hi, "lo99": lo99, "hi99": hi99}
    return out


def classify(q: Mapping[str, Mapping[str, float]]) -> Dict[str, Any]:
    """The class from the intervals (module docstring). Returns the class, each condition and each contradiction."""
    def above(x: float, thr: float, eps: float) -> Optional[bool]:      # None = AT-BOUNDARY
        return None if abs(x - thr) <= eps else x > thr

    need = {"lo(b_S) > 0": above(q["b_S"]["lo"], 0.0, EPS_SLOPE),
            "lo(b_pre) > 0": above(q["b_pre"]["lo"], 0.0, EPS_SLOPE),
            "lo(c1) > 0": above(q["c1"]["lo"], 0.0, EPS_PP),
            "lo(c2) > 0": above(q["c2"]["lo"], 0.0, EPS_PP),
            "hi(p3) < 1.25 pp per 80M": _neg(above(q["p3"]["hi"], BAR_PP_PER_80M, EPS_PP)),
            "hi(p4) < 1.2 pp per 100M": _neg(above(q["p4"]["hi"], BAR_PP_PER_100M, EPS_PP)),
            **{f"b_{name} > 0": above(q["b_" + name]["point"], 0.0, EPS_SLOPE) for name in LINEAGES}}
    contra = {"hi99(b_S) < 0": _neg(above(q["b_S"]["hi99"], 0.0, EPS_SLOPE)),
              "hi99(c1) < 0": _neg(above(q["c1"]["hi99"], 0.0, EPS_PP)),
              "hi99(c2) < 0": _neg(above(q["c2"]["hi99"], 0.0, EPS_PP)),
              "d3's 99 % interval excludes 0": _excludes(q["d3"], above),
              "d4's 99 % interval excludes 0": _excludes(q["d4"], above)}
    if any(v is True for v in contra.values()):
        klass = NOT
    elif all(v is True for v in need.values()) and all(v is False for v in contra.values()):
        klass = TRACKS
    else:
        klass = UNRESOLVED
    return {"class": klass, "conditions": need, "contradictions": contra,
            "at_boundary": sorted(k for k, v in {**need, **contra}.items() if v is None)}


def _neg(v: Optional[bool]) -> Optional[bool]:
    return None if v is None else not v


def _excludes(iv: Mapping[str, float], above: Any) -> Optional[bool]:
    lo, hi = above(iv["lo99"], 0.0, EPS_PP), above(iv["hi99"], 0.0, EPS_PP)
    if lo is True or hi is False:
        return True
    return None if (lo is None or hi is None) else False


def decide(kk: Kakuna, counts: np.ndarray, draws: int = DRAWS, seed: int = SEED) -> Dict[str, Any]:
    """The verdict from the three U legs' pair counts: the statistics, their intervals, the class."""
    rng = np.random.default_rng(seed)
    h = scores(counts)
    point = statistics(kk, h, kk.k)
    kb = kk.bootstrap(draws, rng)
    hb = bootstrap_scores(counts, draws, rng)
    q = intervals(point, statistics(kk, hb, kb))
    return {"schema": "g1_refcal_verdict_v1", **classify(q), "quantities": q, "level": LEVEL,
            "contradiction_level": CONTRA_LEVEL,
            "bootstrap": {"draws": draws, "seed": seed}, "banked_kakuna": kk.banked,
            "h_pp": dict(zip(kk.ids, (float(x) for x in h)))}


def reported(kk: Kakuna, counts: np.ndarray, pool: Optional[np.ndarray]) -> Dict[str, Any]:
    """REPORTED, never deciding: the slope per panel, with one read left out, on all three families, and on the
    pool leg; each call's in-house contrast in its own pp."""
    h = scores(counts)
    out: Dict[str, Any] = {"decides": "nothing"}
    out["b_S_per_panel"] = {p: float(slope(scores(counts[i:i + 1]), kk.k, kk.fr_file_a, kk.fr_read_a, kk.swap))
                            for i, p in enumerate(PANELS)}
    out["b_S_without_read"] = {t: float(slope(h, kk.k, kk.fr_file_a, kk.fr_read_a, kk.swap & (kk.fr_read_a != t)))
                               for t in READS}
    out["b_all_families"] = float(slope(h, kk.k, kk.fr_file_a, kk.fr_read_a, np.ones(len(kk.k), dtype=bool)))
    out["inhouse_contrast_pp"] = {c: float(h @ kk.w_h[c]) / CALLS[c][2] for c in CALLS}
    if pool is not None:
        hp = scores(pool)
        out["pool"] = {"b_S": float(slope(hp, kk.k, kk.fr_file_a, kk.fr_read_a, kk.swap)),
                       "inhouse_contrast_pp": {c: float(hp @ kk.w_h[c]) / CALLS[c][2] for c in CALLS},
                       "h_pp": dict(zip(kk.ids, (float(x) for x in hp))),
                       "corr_with_U": float(np.corrcoef(h, hp)[0, 1])}
    return out


# ------------------------------------------------------------------------------------------------------- the power
#: the in-house game noise of one file's H, pp: a mirrored pair's score has sd ~ 0.33 (X76's banked end crosses:
#: pair_sd 0.329), so 33 / sqrt(21 cells x 500 pairs)
H_NOISE_PP = 33.0 / (21 * PAIRS) ** 0.5
#: scenario -> (beta: Kakuna pp per in-house pp of TRUE skill; late: true Kakuna pp per 80M past 460M; tread: an
#: in-house-only gain, pp per 40M of dose, on the swap line; tread_b1: the same per 50M on BOUNDARY-1's lineages;
#: related: whether H carries the true skill at all)
SCENARIOS: Dict[str, Dict[str, Any]] = {
    "perfect proxy, beta 0.5": dict(beta=0.5, late=0.0, tread=0.0, tread_b1=0.0, related=True),
    "perfect proxy, beta 1.0": dict(beta=1.0, late=0.0, tread=0.0, tread_b1=0.0, related=True),
    "perfect proxy, beta 0.25": dict(beta=0.25, late=0.0, tread=0.0, tread_b1=0.0, related=True),
    "perfect proxy, beta 2.0 (the in-house scale compressed)": dict(beta=2.0, late=0.0, tread=0.0, tread_b1=0.0, related=True),
    "perfect proxy, beta 4.0": dict(beta=4.0, late=0.0, tread=0.0, tread_b1=0.0, related=True),
    "perfect proxy, beta 0.5, late +0.34 pp per 80M": dict(beta=0.5, late=0.34, tread=0.0, tread_b1=0.0, related=True),
    "proxy + treadmill 1 pp per 40M": dict(beta=0.5, late=0.0, tread=1.0, tread_b1=0.0, related=True),
    "proxy + treadmill 2 pp per 40M": dict(beta=0.5, late=0.0, tread=2.0, tread_b1=0.0, related=True),
    "proxy + treadmill 4 pp per 40M (the predecessor cross's size)":
        dict(beta=0.5, late=0.0, tread=4.0, tread_b1=0.0, related=True),
    "pure treadmill 2 pp per 40M, no skill": dict(beta=0.5, late=0.0, tread=2.0, tread_b1=0.0, related=False),
    "unrelated to Kakuna (family offsets only)": dict(beta=0.5, late=0.0, tread=0.0, tread_b1=0.0, related=False),
    "perfect on the swap line, B1 treadmill 2 pp per 50M":
        dict(beta=0.5, late=0.0, tread=0.0, tread_b1=2.0, related=True),
}
RISE_PP = 3.4        # X74 dose_U: the banked Kakuna rise from 300M to 460M
C0_PP = -2.5         # X72 s0_U: C0 below the 300M swap finals
B1_PP = -1.2         # X75 lead300_U (-2.9) below the 380M swap finals (+1.7 at 380M)
SEED_VAR_PP2 = 0.34  # X76's record: the seed term of a file's Kakuna rate


def truth(kk: Kakuna, manifest: Mapping[str, Any], scn: Mapping[str, Any],
          rng: np.random.Generator) -> Tuple[np.ndarray, np.ndarray]:
    """One draw of the TRUE (Kakuna skill, in-house score) of the 47 files, in pp, under a scenario."""
    dose = np.array([round(c["step"] / 1e7) * 10.0 for c in manifest["calibrated"]])
    swap, b1 = kk.family == "swap", kk.family == "b1"
    theta = np.where(swap, RISE_PP * np.clip(dose - 300, 0, 160) / 160 + scn["late"] * np.clip(dose - 460, 0, None) / 80,
                     np.where(b1, B1_PP, C0_PP)) + rng.normal(0.0, SEED_VAR_PP2 ** 0.5, size=len(dose))
    offset = np.where(swap, 0.0, np.where(b1, B1_PP, C0_PP)) / scn["beta"]
    skill = theta / scn["beta"] if scn["related"] else offset + rng.normal(0.0, 1.5, size=len(dose))
    h = skill + np.where(swap, scn["tread"] * (dose - 300) / 40, 0.0) + np.where(b1, scn["tread_b1"] * (dose - 200) / 50, 0.0)
    return theta, h


def power(kk: Kakuna, manifest: Mapping[str, Any], sims: int, draws: int = 2000, seed: int = SEED,
          h_noise: float = H_NOISE_PP) -> Dict[str, Any]:
    """Class frequencies per scenario. The Kakuna noise of a simulated read is a draw of the BANKED reads' own team
    bootstrap deviations (so the shared deals and the real game counts are kept); the in-house noise is normal at
    ``h_noise``. A simulated data set's intervals reuse the same deviation pool, as the rule's bootstrap would."""
    rng = np.random.default_rng(seed)
    dev = kk.bootstrap(draws, rng) - kk.k                       # draws x 59 Kakuna noise, pp
    out: Dict[str, Any] = {}
    for name, scn in SCENARIOS.items():
        tally = {TRACKS: 0, UNRESOLVED: 0, NOT: 0}
        for _ in range(sims):
            theta, h_true = truth(kk, manifest, scn, rng)
            k_obs = theta[kk.fr_file_a] + dev[rng.integers(0, draws)]
            h_obs = h_true + rng.normal(0.0, h_noise, size=len(h_true))
            hb = h_obs + rng.normal(0.0, h_noise, size=(draws, len(h_true)))
            q = intervals(statistics(kk, h_obs, k_obs), statistics(kk, hb, k_obs + dev))
            tally[classify(q)["class"]] += 1
        out[name] = {k: v / sims for k, v in tally.items()}
    return out


# --------------------------------------------------------------------------------------------------- the selfcheck
def _synthetic_counts(h: np.ndarray) -> np.ndarray:
    """3 x 47 x 7 x 5 pair counts whose cell score is ``h[f]`` rounded to a whole pair (decisive pairs only)."""
    won = np.rint(PAIRS * h / 100.0).astype(int)
    cell = np.zeros((len(h), 5))
    cell[:, 4], cell[:, 0] = won, PAIRS - won
    return np.broadcast_to(cell[None, :, None, :], (len(PANELS), len(h), N_REFS, 5)).copy()


def selfcheck() -> List[str]:
    problems: List[str] = []
    manifest = json.loads(MANIFEST.read_text())
    kk = Kakuna(manifest)                                      # raises unless the records read as registered
    if (len(kk.ids), len(kk.k), int(kk.swap.sum())) != (47, 59, 39):
        problems.append(f"{len(kk.ids)} files, {len(kk.k)} file-reads, {int(kk.swap.sum())} swap file-reads")
    want = {"c3": (0.34, -0.27, 0.94), "c4": (0.04, -1.11, 1.18)}     # the ledger's banked dose readings
    for call, nums in want.items():
        b = kk.banked[call]
        if any(abs(round(b[key], 2) - x) > 1e-9 for key, x in zip(("psi_pp", "lo_pp", "hi_pp"), nums)):
            problems.append(f"{call}: the record gives {b['psi_pp']:.3f} [{b['lo_pp']:.3f}, {b['hi_pp']:.3f}]")
    # a perfect proxy (H an exact line in each file's mean banked Kakuna rate) has a positive slope, and the rule is
    # deterministic at its seed
    k_file = np.array([kk.k[kk.fr_file_a == i].mean() for i in range(len(kk.ids))])
    counts = _synthetic_counts(50.0 + 2.0 * (k_file - k_file.mean()))
    a, b = decide(kk, counts, draws=400), decide(kk, counts, draws=400)
    if a != b:
        problems.append("the rule is not deterministic at its seed")
    if not a["quantities"]["b_S"]["point"] > 0.2:
        problems.append(f"a perfect proxy's slope reads {a['quantities']['b_S']['point']}")
    if abs(float(scores(counts)[0]) - 100.0 * counts[0, 0, 0, 4] / PAIRS) > 1e-9:
        problems.append("scores() does not reproduce a decisive cell")
    # the class table, on hand-set intervals of b_S, b_pre, c1, c2, p3, p4, d3, d4: (lo, hi) at 90 %, and the 99 %
    # ends either given, (lo, hi, lo99, hi99), or 0.3 of the 90 % width further out
    def q(**kw: Tuple[float, ...]) -> Dict[str, Dict[str, float]]:
        base: Dict[str, Tuple[float, ...]] = {
            "b_S": (0.2, 0.9), "b_pre": (0.1, 1.0), "c1": (3.0, 5.0), "c2": (2.0, 4.0), "p3": (-0.2, 0.6),
            "p4": (-0.5, 0.5), "d3": (-0.8, 0.9), "d4": (-1.0, 1.0), "b_swap1": (0.1, 0.9), "b_swap2": (0.1, 0.9),
            "b_swap3": (0.1, 0.9)}
        base.update(kw)
        out: Dict[str, Dict[str, float]] = {}
        for k, v in base.items():
            lo, hi = v[0], v[1]
            lo99, hi99 = (v[2], v[3]) if len(v) == 4 else (lo - 0.3 * (hi - lo), hi + 0.3 * (hi - lo))
            out[k] = {"point": (lo + hi) / 2, "lo": lo, "hi": hi, "lo99": lo99, "hi99": hi99}
        return out

    cases = [("every condition met", q(), TRACKS),
             ("the slope spans zero", q(b_S=(-0.1, 0.9)), UNRESOLVED),
             ("one lineage's own slope is negative (its point; its interval is not read)",
              q(b_swap2=(-0.5, 0.1)), UNRESOLVED),
             ("a lineage's slope interval spans zero, its point positive", q(b_swap3=(-0.2, 0.6)), TRACKS),
             ("the pre-X76 slope spans zero", q(b_pre=(-0.1, 1.0)), UNRESOLVED),
             ("rule 8: the slope's lower end 0.004 above zero", q(b_S=(0.004, 0.9)), UNRESOLVED),
             ("the slope's lower end 0.006 above zero", q(b_S=(0.006, 0.9)), TRACKS),
             ("the in-house 380M-over-C0 contrast spans zero", q(c1=(-0.5, 5.0)), UNRESOLVED),
             ("the in-house 460M-over-300M contrast is negative at 99 %", q(c2=(-4.0, -1.0, -4.5, -0.5)), NOT),
             ("negative at 90 % only", q(c2=(-4.0, -1.0, -4.5, 0.5)), UNRESOLVED),
             ("the predicted late effect's upper end over X76's bar", q(p3=(0.2, 1.4)), UNRESOLVED),
             ("rule 8: that upper end 0.004 under the bar", q(p3=(0.2, BAR_PP_PER_80M - 0.004)), UNRESOLVED),
             ("that upper end 0.006 under the bar", q(p3=(0.2, BAR_PP_PER_80M - 0.006)), TRACKS),
             ("the predicted B1 trend's upper end over X75's bar", q(p4=(0.2, 1.3)), UNRESOLVED),
             ("the in-house cross predicts a late gain Kakuna excludes at 99 %",
              q(p3=(0.3, 1.0), d3=(-1.9, -0.4, -2.3, -0.2)), NOT),
             ("it excludes that gain at 90 % only: the conditions still hold", q(d3=(-1.9, -0.2, -2.3, 0.1)), TRACKS),
             ("it predicts a late loss Kakuna excludes at 99 %", q(d3=(0.5, 1.9, 0.3, 2.2)), NOT),
             ("the same on B1's lineages", q(d4=(-2.0, -0.3, -2.4, -0.1)), NOT),
             ("rule 8: d3's 99 % upper end 0.004 under zero", q(d3=(-1.9, -0.3, -2.3, -0.004)), UNRESOLVED),
             ("a negative slope at 99 %", q(b_S=(-0.9, -0.2, -1.1, -0.1)), NOT),
             ("a contradiction beats met conditions", q(d4=(0.3, 1.0, 0.1, 1.2)), NOT)]
    for name, iv, expect in cases:
        got = classify(iv)["class"]
        if got != expect:
            problems.append(f"class table: {name}: {got}, expected {expect}")
    # legs through the reader's schema: three registered legs load; a shared regime, a short cell, a wrong row
    # order, a rehearsal and a missing leg are each refused
    import tempfile

    def leg(tmp: Path, panel: str, **edit: Any) -> Path:
        doc: Dict[str, Any] = {
            "schema": LEG_SCHEMA, "read": True, "rehearsal": False, "panel": panel, "pairs": PAIRS,
            "play_pin": manifest["play_pin"], "row_sha256": [c["sha256"] for c in manifest["calibrated"]],
            "col_sha256": [r["sha256"] for r in manifest["references"]],
            "played_on": [{"device": "cuda", "backend": "graph", "rows": 329}], "regime_ids": ["r_" + panel],
            "pair_counts": counts[0].tolist(), "matrix_pp": (100.0 * (counts[0] @ PAIR_POINTS) / (2 * PAIRS)).tolist()}
        doc.update(edit)
        path = tmp / f"{panel}_{len(list(tmp.iterdir()))}.json"
        path.write_text(json.dumps(doc))
        return path

    with tempfile.TemporaryDirectory() as td:
        tmp = Path(td)
        good = [leg(tmp, p) for p in PANELS]
        got, why = load_legs(good, manifest)
        if why or got.shape != (3, 47, N_REFS, 5) or not np.array_equal(got, counts):
            problems.append(f"three registered legs did not load: {why}")
        short = counts[0].copy()
        short[3, 2, 4] -= 1
        bad = {"a shared regime": [good[0], good[1], leg(tmp, "p72", regime_ids=["r_forum72"])],
               "a cell one pair short": [good[0], good[1], leg(tmp, "p72", pair_counts=short.tolist())],
               "rows out of order": [good[0], good[1], leg(tmp, "p72", row_sha256=list(reversed(
                   [c["sha256"] for c in manifest["calibrated"]])))],
               "a rehearsal": [good[0], good[1], leg(tmp, "p72", rehearsal=True)],
               "another pin": [good[0], good[1], leg(tmp, "p72", play_pin="0" * 40)],
               "two regimes in a leg": [good[0], good[1], leg(tmp, "p72", regime_ids=["a", "b"])],
               "a missing leg": good[:2], "no leg": []}
        for name, paths in bad.items():
            if not load_legs(paths, manifest)[1]:
                problems.append(f"legs: {name} was not refused")
    return problems


# ------------------------------------------------------------------------------------------------------------ CLI
def main(argv: Optional[Sequence[str]] = None) -> int:
    ap = argparse.ArgumentParser(prog="refcal_rule.py", description=(__doc__ or "").split("\n\n")[0])
    sub = ap.add_subparsers(dest="cmd", required=True)
    sub.add_parser("selfcheck")
    sub.add_parser("kakuna")
    pw = sub.add_parser("power")
    pw.add_argument("--sims", type=int, default=400)
    pw.add_argument("--pairs", type=int, default=PAIRS, help="pairs a cell, for the in-house noise only (a what-if)")
    d = sub.add_parser("decide")
    d.add_argument("--legs", nargs=3, required=True, help="the three U legs' report.json")
    d.add_argument("--pool", default=None, help="the pool leg's report.json (REPORTED)")
    d.add_argument("--out", default=None)
    a = ap.parse_args(argv)
    manifest = json.loads(MANIFEST.read_text())
    if a.cmd == "selfcheck":
        problems = selfcheck()
        for p in problems:
            print("PROBLEM:", p)
        print(f"selfcheck: {'OK' if not problems else 'FAILED'} ({len(problems)} problem(s))")
        return 1 if problems else 0
    kk = Kakuna(manifest)
    if a.cmd == "kakuna":
        print("file-reads: id, read, arm label, K (pp, the mean of the three U panels' rates)")
        for i in range(len(kk.k)):
            print(f"  {kk.ids[kk.fr_file[i]]:12s} {kk.fr_read[i]}  {kk.fr_label[i]:12s} {kk.k[i]:6.2f}")
        for call, b in kk.banked.items():
            print(f"{call}: {b['read']} {b['contrast']} / {b['divisor']:g}: {b['psi_pp']:+.2f} "
                  f"[{b['lo_pp']:+.2f}, {b['hi_pp']:+.2f}] {b['class']}")
        return 0
    if a.cmd == "power":
        noise = 33.0 / (21 * a.pairs) ** 0.5
        print(f"REF-CAL power: {a.sims} simulated data sets a scenario, 2000 bootstrap draws each, seed {SEED}; "
              f"{a.pairs} pairs a cell: in-house noise {noise:.3f} pp a file; Kakuna noise = the banked reads' own "
              f"team bootstrap")
        for name, freq in power(kk, manifest, a.sims, h_noise=noise).items():
            print(f"  {name:62s} TRACKS {freq[TRACKS]:.3f}  UNRESOLVED {freq[UNRESOLVED]:.3f}  "
                  f"DOES-NOT-TRACK {freq[NOT]:.3f}")
        return 0
    counts, problems = load_legs([Path(p) for p in a.legs], manifest)
    if problems:
        out: Dict[str, Any] = {"schema": "g1_refcal_verdict_v1", "class": INCONCLUSIVE, "reasons": problems}
    else:
        pool = None
        if a.pool:
            # the four legs together: the pool leg's regime must be none of the U legs'
            _, pp = load_legs([Path(p) for p in (*a.legs, a.pool)], manifest, want=(*PANELS, None))
            pc, _ = load_legs([Path(a.pool)], manifest, want=(None,))
            pool = pc if not pp else None
            problems = pp
        out = decide(kk, counts)
        out["reported"] = reported(kk, counts, pool)
        out["pool_problems"] = problems
    text = json.dumps(out, indent=1)
    if a.out:
        Path(a.out).write_text(text + "\n")
    print(f"REF-CAL: {out['class']}")
    for name, iv in (out.get("quantities") or {}).items():
        print(f"  {name:6s} {iv['point']:+8.3f}  90 % [{iv['lo']:+.3f}, {iv['hi']:+.3f}]")
    for r in out.get("reasons", []):
        print("  -", r)
    return 0 if out["class"] != INCONCLUSIVE else 6


if __name__ == "__main__":
    sys.exit(main())
