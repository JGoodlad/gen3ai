"""H2 XCAL's FROZEN RULE (PREREG §6-§8): is the fixed-reference cross's prediction contradicted by a banked Kakuna
contrast OUTSIDE the files G1 calibrated it on?  Registered before Z3's second record existed and before any H2 game;
never edited after the first leg starts.

    python xcal_rule.py selfcheck                 # the rule's own checks on committed records and stand-ins (no game)
    python xcal_rule.py kakuna                    # the banked Kakuna side as the rule reads it (Z3's is not read here)
    python xcal_rule.py power [--sims N]          # the operating characteristics (power.log)
    python xcal_rule.py decide --legs F H P --z3a <Z3a record.json> --z3b <Z3b record.json> [--out verdict.json]

``decide`` takes the three legs' ``report.json`` (``python -m main.refcal.cross --registration h2_xcal``, schema
``h2_xcal_leg_v1``) and Z3's two ``main.reads`` records. It is run ONCE, after Z3's own rule has read both records
(Z3's PREREG §7) and after the three legs are read.  Run from the repo root with ``PYTHONPATH=src``.

THE SIX CONTRASTS (``files.json``'s ``contrasts``; arm coefficients and panels are read from the manifest, which
copied Z3's from Z3's committed specs).  For contrast k:

* ``K_k``  the banked Kakuna contrast, in pp.  Z3's two (``breadth_F``, ``width_U``): from Z3's record, the mean over
  the contrast's panels of each file's wins / games, combined by the arm coefficients; the rule refuses unless that
  reproduces the record's own ``psi_pp``.  The four breadth levers on P* (``d1_U``, ``d3_U``, ``n1p_F``, ``x60t_F``):
  the committed look-2 record's point, with the GAME noise of its own interval (below).
* ``C_k``  the in-house contrast, in in-house pp: the same arms and panels on H, where H[f, panel] is the unweighted
  mean over the seven references of the cell score (wins + half the draws over the games).
* ``b_S``  G1's slope (Kakuna pp per in-house pp), with G1's own 10,000 bootstrap draws, REGENERATED from G1's
  committed record by G1's frozen rule file at G1's seed; the rule refuses unless they reproduce G1's committed
  ``verdict.json`` (point and the four interval ends).
* ``p_k = b_S x C_k``  the Kakuna effect the cross PREDICTS;  ``d_k = K_k - p_k``.

THE INTERVALS.  10,000 draws, the files FIXED on both meters (the same files are on both sides of ``d_k``).  Four
independent parts:

* ``b_S``'s draws (above);
* the in-house side: each cell's 500 pairs redrawn from its own pentanomial counts;
* the Kakuna side's game noise: for Z3, per panel ONE resample with replacement of the teams we pilot, shared by
  every file of the read (G1's scheme, ``b1_kakuna``'s index scheme); for the four banked levers, a normal draw at
  the record's point with the record's own files-fixed SE (D1's rule: the half-width of its UNWIDENED 95 % interval
  / 1.959964; X60's rule: the square root of its binomial term ``vbin``);
* THE FILE SCATTER of the proxy: a normal draw with SD ``SIGMA_F_PP`` x sqrt(the sum of the contrast's squared file
  weights).  A file's Kakuna rate is not an exact line in its in-house score: on G1's own record the within-read
  residuals of K on ``b_S`` x H scatter by more than the game noise of both meters, and ``SIGMA_F_PP`` is the SD
  of that excess (:func:`g1_side`; regenerated from G1's committed record and held to the registered value).
  Without it the rule would test "a perfect proxy file by file", which G1 did not measure.

``lo`` / ``hi`` are the 5 % / 95 % percentiles, ``lo99`` / ``hi99`` the 0.5 % / 99.5 %.

THE CLASS (rule 8: a 99 % end within EPS_PP of 0 is AT-BOUNDARY and excludes nothing).

    XCAL-CONTRADICTED         iff  for some contrast that is READ the 99 % interval of d_k excludes 0
    NOT-CONTRADICTED          iff  all six contrasts are READ and none is contradicted
    NOT-CONTRADICTED-PARTIAL  iff  no READ contrast is contradicted and a Z3 contrast is NOT-READ (its record VOID by
                                   Z3's own conditions): the class of the others, never the full one
    INCONCLUSIVE              a leg is missing, not read, or not the registered leg: no statistic, no class

A record that is not the registered READ at all (another read's file, or the two given in the wrong order), a file
that is not the registered one, or a non-finite interval is a REFUSAL (exit 3, no verdict written), never a class.

SECONDARY, each a registered label that licenses only what PREREG §7 says and never changes the class:

* ``slope_z3a``  the least-squares slope of the Kakuna rate on the in-house score across Z3a's twelve files on
  forum72 (the first out-of-family slope): POSITIVE iff its 90 % lower end is above 0, NEGATIVE iff its upper end is
  below 0, else NOT-RESOLVED.  REPORTED beside: the same on the logit scale, and across Z3b's six files on U.
* each breadth lever's in-house lead over C0 (``C_k`` of the four banked contrasts) with a 90 % Welch interval over
  files: LEAD-RESOLVED-2PP iff the lower end is above 0 and the point is at or above +2; WITHIN-1PP iff the point is
  inside +-1 and the interval inside +-2; else BETWEEN.

numpy + scipy.stats (Student's t for the Welch interval).
"""
from __future__ import annotations

import argparse
import copy
import importlib.util
import json
import math
import sys
import tempfile
from pathlib import Path
from typing import Any, Dict, List, Mapping, Optional, Sequence, Tuple

import numpy as np

HERE = Path(__file__).resolve().parent
REPO = HERE.parents[3]
MANIFEST = HERE / "files.json"
G1_DIR = HERE.parent / "g1_refcal_2026-12-19"
LEG_SCHEMA = "h2_xcal_leg_v1"
PANELS = ("forum72", "heldout72_hpfix", "p72")
ORDER = ("breadth_F", "width_U", "d1_U", "d3_U", "n1p_F", "x60t_F")
LEVERS = ("d1_U", "d3_U", "n1p_F", "x60t_F")
PAIRS = 500
N_REFS = 7
DRAWS = 10_000
SEED = 20261221
LEVEL = 0.90                 # the reported interval, and the secondary labels'
CONTRA_LEVEL = 0.99          # the interval a contradiction needs
Z95 = 1.959963984540054      # the normal quantile of the banked levers' 95 % intervals
EPS_PP = 0.005               # b1_kakuna's AT-BOUNDARY band, for every pp quantity
EPS_SLOPE = 0.005            # the same band for a slope (Kakuna pp per in-house pp)
#: the proxy's file scatter, Kakuna pp a file: the SD of the excess of G1's within-read residuals of K on b_S x H
#: over the game noise of both meters, on all 59 file-reads (:func:`g1_side` regenerates it and refuses otherwise)
SIGMA_F_PP = 0.598057
#: files.json as registered (PREREG section 3)
MANIFEST_SHA256 = "19b0942fe1a1f15b828a3483f62c8d3d185f4fe94188e198e65e8cc151561c5d"
LEAD_BAR_PP, NEAR_BAR_PP, NEAR_END_PP = 2.0, 1.0, 2.0     # the secondary labels' bars, in-house pp
PAIR_POINTS = np.array([0.0, 0.5, 1.0, 1.5, 2.0])         # a mirrored pair's game points, the row file's side
CONTRADICTED, NOT_CONTRA, PARTIAL, INCONCLUSIVE = ("XCAL-CONTRADICTED", "NOT-CONTRADICTED",
                                                   "NOT-CONTRADICTED-PARTIAL", "INCONCLUSIVE")
READ, NOT_READ = "READ", "NOT-READ"
#: the ledger's banked readings of the four levers (pp, rounded as ledgered): the selfcheck holds the records to them
LEDGERED = {"d1_U": (2.10, -0.92, 5.11), "d3_U": (2.33, -0.69, 5.35), "n1p_F": (0.55, -1.26, 2.36),
            "x60t_F": (-0.23, -1.95, 1.49)}


class RuleError(Exception):
    """An input that is not what the registration names (a refusal, never a fallback)."""


def _g1() -> Any:
    """G1's frozen rule file, loaded by path (it is never edited; this rule only calls it)."""
    spec = importlib.util.spec_from_file_location("g1_refcal_rule", G1_DIR / "refcal_rule.py")
    assert spec is not None and spec.loader is not None
    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)
    return mod


def rng_for(part: int, seed: int = SEED) -> np.random.Generator:
    """One generator a part (0 = the in-house redraw, 1 + i = the Kakuna game noise of contrast ``ORDER[i]``,
    101 + i = its file scatter), so a NOT-READ contrast changes no other contrast's draws."""
    return np.random.default_rng([seed, part])


def load_manifest() -> Dict[str, Any]:
    """``files.json`` at its registered sha256; anything else is a :class:`RuleError`."""
    import hashlib

    raw = MANIFEST.read_bytes()
    got = hashlib.sha256(raw).hexdigest()
    if got != MANIFEST_SHA256:
        raise RuleError(f"{MANIFEST} has sha256 {got}, not the registered {MANIFEST_SHA256}")
    doc: Dict[str, Any] = json.loads(raw)
    return doc


# ---------------------------------------------------------------------------------------------------- G1's slope
def g1_side(manifest: Mapping[str, Any]) -> Tuple[float, np.ndarray, float]:
    """``(b_S, its 10,000 bootstrap draws, the file scatter)``, regenerated from G1's committed record by G1's own
    rule at G1's seed; a :class:`RuleError` unless the slope's point and four interval ends are G1's committed
    ``verdict.json``'s and the scatter is :data:`SIGMA_F_PP`.

    The file scatter: e[i] = (K[i] - its read's mean K) - b_S x (H[file of i] - its read's mean H) over all 59
    file-reads; ``obs`` = sum(e^2) / (59 - 4 reads - 1 slope); ``noise`` = the same residual's variance over the
    bootstrap draws (the game noise of both meters at the point slope), summed over file-reads / (59 - 4); the
    scatter is sqrt(max(0, obs - noise))."""
    g1 = _g1()
    g1_manifest = json.loads((G1_DIR / "files.json").read_text())
    kk = g1.Kakuna(g1_manifest)
    counts, problems = g1.load_legs([REPO / p for p in manifest["slope_from"]["legs"]], g1_manifest)
    if problems:
        raise RuleError(f"G1's committed legs do not load: {problems}")
    rng = np.random.default_rng(g1.SEED)                       # G1's decide(), draw for draw
    h = g1.scores(counts)
    kb = kk.bootstrap(g1.DRAWS, rng)
    hb = g1.bootstrap_scores(counts, g1.DRAWS, rng)
    point = float(g1.slope(h, kk.k, kk.fr_file_a, kk.fr_read_a, kk.swap))
    draws = np.asarray(g1.slope(hb, kb, kk.fr_file_a, kk.fr_read_a, kk.swap), dtype=float)
    want = json.loads((REPO / manifest["slope_from"]["verdict"]).read_text())["quantities"]["b_S"]
    got = dict(zip(("lo", "hi", "lo99", "hi99"), (float(x) for x in np.quantile(draws, [0.05, 0.95, 0.005, 0.995]))),
               point=point)
    off = {k: (got[k], want[k]) for k in want if abs(got[k] - want[k]) > 1e-9}
    if off or len(draws) != DRAWS:
        raise RuleError(f"G1's slope does not regenerate from its committed record: {off}")

    def resid(hv: np.ndarray, kv: np.ndarray) -> np.ndarray:
        x, y = hv[..., kk.fr_file_a], kv
        out = np.zeros_like(np.asarray(y, dtype=float))
        for tag in np.unique(kk.fr_read_a):
            g = kk.fr_read_a == tag
            out[..., g] = ((y[..., g] - y[..., g].mean(axis=-1, keepdims=True))
                           - point * (x[..., g] - x[..., g].mean(axis=-1, keepdims=True)))
        return out

    n, n_reads = len(kk.k), len(np.unique(kk.fr_read_a))
    e, eb = resid(h, kk.k), resid(hb, kb)
    obs = float((e ** 2).sum() / (n - n_reads - 1))
    noise = float(eb.var(axis=0).sum() / (n - n_reads))
    sigma = math.sqrt(max(0.0, obs - noise))
    if abs(sigma - SIGMA_F_PP) > 1e-6:
        raise RuleError(f"the file scatter regenerates as {sigma!r} (residual variance {obs:.4f}, game noise "
                        f"{noise:.4f} pp^2 on {n} file-reads), not the registered {SIGMA_F_PP}")
    return point, draws, sigma


# ----------------------------------------------------------------------------------------------- the in-house side
def leg_rows(manifest: Mapping[str, Any], panel: str) -> List[Mapping[str, Any]]:
    return [c for c in manifest["calibrated"] if panel in c["legs"]]


def load_legs(paths: Sequence[Path], manifest: Mapping[str, Any]) -> Tuple[Dict[str, np.ndarray], List[str]]:
    """``({panel: rows-of-that-leg x 7 x 5 pentanomial pair counts}, problems)``. Each leg is ONE venue and ONE
    regime, carries exactly the manifest's rows of that leg in order, and no two legs share a regime."""
    cols = [r["sha256"] for r in manifest["references"]]
    by_panel: Dict[str, np.ndarray] = {}
    regimes: Dict[str, str] = {}
    problems: List[str] = []
    for path in paths:
        doc = json.loads(Path(path).read_text())
        where, panel = f"{path}", doc.get("panel")
        if doc.get("schema") != LEG_SCHEMA or doc.get("rehearsal") or not doc.get("read"):
            problems.append(f"{where}: not a read {LEG_SCHEMA} leg ({doc.get('inconclusive') or 'no reason given'})")
            continue
        if panel not in PANELS or doc.get("leg") != panel:
            problems.append(f"{where}: leg {doc.get('leg')!r} / panel {panel!r} is not one of {list(PANELS)}")
            continue
        rows = [c["sha256"] for c in leg_rows(manifest, panel)]
        if (doc.get("play_pin") != manifest["play_pin"] or doc.get("pairs") != PAIRS
                or doc.get("row_sha256") != rows or doc.get("col_sha256") != cols):
            problems.append(f"{where}: not the registered leg (pin, pairs, the {len(rows)} rows of {panel} and the "
                            f"7 columns in order)")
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
        if panel in by_panel:
            problems.append(f"{where}: leg {panel} given twice")
        by_panel[panel] = cnt
        regimes[panel] = str(doc["regime_ids"][0])
    if len(set(regimes.values())) != len(regimes):
        problems.append(f"two legs share a regime id: {regimes}")
    missing = [p for p in PANELS if p not in by_panel]
    if missing:
        problems.append(f"legs wanted {list(PANELS)}, missing {missing}")
    return ({}, problems) if problems else (by_panel, [])


def scores(counts: Mapping[str, np.ndarray]) -> Dict[str, np.ndarray]:
    """``{panel: H (rows of the leg,)}`` in pp: the mean over the references of the cell score."""
    return {p: (100.0 * (c @ PAIR_POINTS) / (2 * PAIRS)).mean(axis=1) for p, c in counts.items()}


def bootstrap_scores(counts: Mapping[str, np.ndarray], draws: int, rng: np.random.Generator) -> Dict[str, np.ndarray]:
    """``{panel: draws x rows}`` resampled H: each cell's pairs redrawn from its own pentanomial counts."""
    out: Dict[str, np.ndarray] = {}
    for p in PANELS:
        c = counts[p]
        acc = np.zeros((draws, c.shape[0]))
        for i in range(c.shape[0]):
            for j in range(c.shape[1]):
                acc[:, i] += rng.multinomial(int(c[i, j].sum()), c[i, j] / c[i, j].sum(), size=draws) @ PAIR_POINTS
        out[p] = 100.0 * acc / (2 * PAIRS * c.shape[1])
    return out


def file_h(manifest: Mapping[str, Any], h: Mapping[str, np.ndarray], fid: str, panels: Sequence[str]) -> np.ndarray:
    """File ``fid``'s H on ``panels`` (their unweighted mean); ``h`` is point (rows,) or draws (draws, rows)."""
    acc = None
    for p in panels:
        ids = [c["id"] for c in leg_rows(manifest, p)]
        x = h[p][..., ids.index(fid)]
        acc = x if acc is None else acc + x
    assert acc is not None
    return np.asarray(acc) / len(panels)


def inhouse(manifest: Mapping[str, Any], name: str, h: Mapping[str, np.ndarray]) -> np.ndarray:
    """``C_k`` of contrast ``name`` from H (point or draws)."""
    con = manifest["contrasts"][name]
    out = 0.0
    for arm, coef in con["arms"].items():
        ids = con["files"][arm]
        out = out + coef * sum(file_h(manifest, h, f, con["panels"]) for f in ids) / len(ids)
    return np.asarray(out)


def welch(manifest: Mapping[str, Any], name: str, h: Mapping[str, np.ndarray], level: float = LEVEL) -> Dict[str, float]:
    """The contrast over FILES with a Welch-Satterthwaite t interval (each arm's files a sample of its recipe)."""
    from scipy.stats import t as student_t

    con = manifest["contrasts"][name]
    point, var, den = 0.0, 0.0, 0.0
    for arm, coef in con["arms"].items():
        x = np.array([float(file_h(manifest, h, f, con["panels"])) for f in con["files"][arm]])
        v = coef * coef * x.var(ddof=1) / len(x)
        point += coef * float(x.mean())
        var += v
        den += v * v / (len(x) - 1)
    df = var * var / den if den > 0 else float("inf")
    half = float(student_t.ppf(0.5 + level / 2, df)) * math.sqrt(var) if var > 0 else 0.0
    return {"point": point, "lo": point - half, "hi": point + half, "se": math.sqrt(var), "df": float(df)}


# ------------------------------------------------------------------------------------------------- the Kakuna side
def banked(manifest: Mapping[str, Any], name: str) -> Dict[str, Any]:
    """A breadth lever's banked Kakuna contrast from its committed look-2 record: point, 95 % interval, SE (pp)."""
    con = manifest["contrasts"][name]
    rel = manifest["kakuna_records"][con["read"]]["record"]
    rec = json.loads((REPO / rel).read_text())
    if con["read"] == "x60t":
        look = rec["decision"]["primary"]["look2"]
        order = rec["decision"]["primary"]["order"]
        if (look["finals"], look["panels"]) != (8, 1) or rec["look"] != 2 or [
                len(order["on"]), len(order["off"])] != [len(con["files"]["on"]), len(con["files"]["off"])]:
            raise RuleError(f"{rel}: not X60-T's look 2 at eight finals a side on one panel")
        point, lo, hi = (100.0 * look[k] for k in ("delta", "lo", "hi"))
        se = 100.0 * math.sqrt(look["vbin"])                  # the binomial term alone: X60's seed term left out
    else:
        h = rec["h"]
        if h["look"] != 2 or not h["final"] or sorted(h["on"]["per_panel"]) != sorted(con["panels"]):
            raise RuleError(f"{rel}: not a final look 2 on {con['panels']}")
        point, (lo, hi) = float(h["delta_pp"]), (float(x) for x in h["ci95_pp"])
        lo0, hi0 = (float(x) for x in h["ci95_unwidened_pp"])  # before the overdispersion factor: files fixed
        se = (hi0 - lo0) / (2 * Z95)
    if not (math.isfinite(se) and 0 < se <= (hi - lo) / (2 * Z95) + 1e-9):
        raise RuleError(f"{rel}: its files-fixed SE {se} is not inside its registered interval's")
    return {"record": rel, "point": point, "lo95": lo, "hi95": hi, "se": se, "se_registered": (hi - lo) / (2 * Z95),
            "status": READ}


def z3_void(rec: Mapping[str, Any], manifest: Mapping[str, Any], name: str) -> List[str]:
    """Why Z3's record is VOID for this rule (``[]`` = it is not): Z3's own conditions (``z3_rule.void_reasons``)."""
    want = manifest["kakuna_records"][manifest["contrasts"][name]["read"]]
    why = []
    if rec.get("rule") != "b1_kakuna":
        why.append(f"the record's rule is {rec.get('rule')!r}, not b1_kakuna")
    if rec.get("read") != want["read"] or rec.get("spec_sha256") != want["spec_sha256"]:
        why.append(f"the record is {rec.get('read')!r} at spec {rec.get('spec_sha256')!r}, not {want['read']} at "
                   f"{want['spec_sha256']}")
    if (rec.get("completeness") or {}).get("class") != "COMPLETE":
        why.append(f"the record's completeness is {(rec.get('completeness') or {}).get('class')!r}, not COMPLETE")
    if rec.get("cells_inconclusive"):
        why.append(f"cells_inconclusive: {rec['cells_inconclusive']}")
    dec = (rec.get("decision") or {}).get("decision") or {}
    if dec.get("class") != "CLASSIFIED":
        why.append(f"the rule's decision is {dec.get('class')!r}: {dec.get('reasons')}")
    elif name not in (dec.get("contrasts") or {}):
        why.append(f"the rule's verdict line carries no deciding contrast {name}")
    return why


def record_psi(rec: Mapping[str, Any], name: str) -> float:
    """A ``b1_kakuna`` record's contrast as this rule computes one, in pp: over the contrast's arms, the coefficient
    times the mean over the arm's files of the mean over the contrast's panels of wins / games."""
    con = rec["decision"]["contrasts"][name]
    return 100.0 * math.fsum(
        coef * float(np.mean([np.mean([rec["decision"]["per_run"][lab][p]["rate"] for p in con["panels"]])
                              for lab in rec["decision"]["arms"][arm]]))
        for arm, coef in con["arms"].items())


def z3_side(rec: Mapping[str, Any], manifest: Mapping[str, Any], name: str, draws: int,
            rng: np.random.Generator) -> Dict[str, Any]:
    """Z3's Kakuna side of contrast ``name``: the point (held to the record's ``psi_pp``), the contrast's draws and
    each file's rate and draws on the contrast's panels (files in manifest order). VOID -> ``NOT-READ``."""
    con = manifest["contrasts"][name]
    tag = con["read"]
    want = manifest["kakuna_records"][tag]["read"]
    if rec.get("read") != want:                # another read's record (or the two swapped) is not a VOID Z3 read
        raise RuleError(f"{name}: the record given is the read {rec.get('read')!r}, not {want}")
    why = z3_void(rec, manifest, name)
    if why:
        return {"status": NOT_READ, "reasons": why}
    ids = [f for arm in con["arms"] for f in con["files"][arm]]
    rows = {c["id"]: c for c in manifest["calibrated"]}
    labels = [rows[f]["kakuna"][tag]["key"] for f in ids]
    weights = np.array([con["arms"][rows[f]["kakuna"][tag]["arm"]] / len(con["files"][rows[f]["kakuna"][tag]["arm"]])
                        for f in ids])
    rcon = rec["decision"]["contrasts"][name]
    if rcon["arms"] != con["arms"] or sorted(rcon["panels"]) != sorted(con["panels"]):
        raise RuleError(f"{name}: the record's arms or panels are not the registered ones")
    for f, lab in zip(ids, labels):
        m = rec["models"].get(lab) or {}
        arm = rows[f]["kakuna"][tag]["arm"]
        if m.get("sha256") != rows[f]["sha256"] or lab not in rec["decision"]["arms"].get(arm, ()):
            raise RuleError(f"{name}: {lab} is not the registered file {f} of arm {arm}")
    if sorted(x for arm in con["arms"] for x in rec["decision"]["arms"][arm]) != sorted(labels):
        raise RuleError(f"{name}: the record's arms hold other files than the registered ones")
    rate = np.zeros(len(ids))
    boot = np.zeros((draws, len(ids)))
    for p in con["panels"]:
        cells = [np.array(rec["inputs"]["cells"][lab][p]["rows"], dtype=float).reshape(-1, 6) for lab in labels]
        n_teams = int(max(c[:, 0].max() for c in cells)) + 1
        w, n = np.zeros((len(ids), n_teams)), np.zeros((len(ids), n_teams))
        for i, c in enumerate(cells):
            np.add.at(w[i], c[:, 0].astype(int), c[:, 3])
            np.add.at(n[i], c[:, 0].astype(int), c[:, 2])
            got = w[i].sum() / n[i].sum()
            if abs(got - rec["decision"]["per_run"][labels[i]][p]["rate"]) > 1e-12:
                raise RuleError(f"{name}: {labels[i]} on {p}: the rows give {got}, the record another rate")
            rate[i] += got
        keep = n.sum(axis=0) > 0                             # the resample is over the teams we PILOTED
        w, n = w[:, keep], n[:, keep]                        # (b1_kakuna's bootstrap_rates: the ids that occur)
        n_teams = int(keep.sum())
        if n_teams < 2 or np.any(n.sum(axis=1) == 0):
            raise RuleError(f"{name}: {p} holds {n_teams} piloted team(s), or a file with no game")
        pick = rng.integers(0, n_teams, size=(draws, n_teams))
        cnt = np.stack([np.bincount(row, minlength=n_teams) for row in pick]).astype(float)
        boot += (cnt @ w.T) / (cnt @ n.T)
    if not np.all(np.isfinite(boot)):
        raise RuleError(f"{name}: a resample left a file with no game")
    rate, boot = 100.0 * rate / len(con["panels"]), 100.0 * boot / len(con["panels"])
    point = float(rate @ weights)
    if abs(point - rcon["psi_pp"]) > 1e-9:
        raise RuleError(f"{name}: the rule's Kakuna contrast {point} is not the record's {rcon['psi_pp']}")
    return {"status": READ, "point": point, "draws": boot @ weights, "ids": ids, "file_rate": rate,
            "file_draws": boot, "record_class": rcon["class"], "record_lo": rcon["lo_pp"], "record_hi": rcon["hi_pp"]}


# -------------------------------------------------------------------------------------------------- the statistics
def interval(point: float, draws: np.ndarray) -> Dict[str, float]:
    qs = [(1 - LEVEL) / 2, 1 - (1 - LEVEL) / 2, (1 - CONTRA_LEVEL) / 2, 1 - (1 - CONTRA_LEVEL) / 2]
    lo, hi, lo99, hi99 = (float(x) for x in np.quantile(draws, qs))
    return {"point": float(point), "lo": lo, "hi": hi, "lo99": lo99, "hi99": hi99}


def above(x: float, thr: float, eps: float) -> Optional[bool]:
    """``x > thr``, or None when ``x`` is within ``eps`` of ``thr`` (AT-BOUNDARY, rule 8)."""
    return None if abs(x - thr) <= eps else x > thr


def excludes_zero(iv: Mapping[str, float]) -> Optional[bool]:
    """Whether the 99 % interval excludes 0; None = an end is AT-BOUNDARY and nothing is excluded. A non-finite
    end is a :class:`RuleError` (never a class)."""
    if not (math.isfinite(iv["lo99"]) and math.isfinite(iv["hi99"])):
        raise RuleError(f"a 99 % interval is not finite: {dict(iv)}")
    lo, hi = above(iv["lo99"], 0.0, EPS_PP), above(iv["hi99"], 0.0, EPS_PP)
    if lo is True or hi is False:
        return True
    return None if (lo is None or hi is None) else False


def classify(contra: Mapping[str, Optional[bool]], status: Mapping[str, str]) -> Dict[str, Any]:
    """The class from each contrast's contradiction (True / False / None = AT-BOUNDARY) and READ status."""
    read = [k for k in ORDER if status[k] == READ]
    fired = [k for k in read if contra[k] is True]
    if fired:
        klass = CONTRADICTED
    elif len(read) == len(ORDER):
        klass = NOT_CONTRA
    else:
        klass = PARTIAL
    return {"class": klass, "contradicted_by": fired, "read": read, "not_read": [k for k in ORDER if k not in read],
            "at_boundary": [k for k in read if contra[k] is None]}


def slope_of(x: np.ndarray, y: np.ndarray) -> np.ndarray:
    """The least-squares slope of ``y`` on ``x`` over the last axis (both centred), broadcast over leading axes."""
    xc, yc = x - x.mean(axis=-1, keepdims=True), y - y.mean(axis=-1, keepdims=True)
    den = (xc * xc).sum(axis=-1)
    if np.any(den == 0):
        raise RuleError("a slope over files that all hold the same score is not defined")
    return np.asarray((xc * yc).sum(axis=-1) / den)


def logit(pp: np.ndarray) -> np.ndarray:
    p = np.clip(np.asarray(pp, dtype=float) / 100.0, 1e-6, 1 - 1e-6)
    return np.asarray(np.log(p / (1 - p)))


def slope_label(iv: Mapping[str, float]) -> str:
    if not (math.isfinite(iv["lo"]) and math.isfinite(iv["hi"])):
        return "NOT-RESOLVED"
    lo, hi = above(iv["lo"], 0.0, EPS_SLOPE), above(iv["hi"], 0.0, EPS_SLOPE)
    return "POSITIVE" if lo is True else ("NEGATIVE" if hi is False else "NOT-RESOLVED")


def lead_label(w: Mapping[str, float]) -> str:
    """A breadth lever's secondary label from its Welch interval (module docstring)."""
    resolved = above(w["lo"], 0.0, EPS_PP) is True and above(w["point"], LEAD_BAR_PP, EPS_PP) is True
    near = (above(abs(w["point"]), NEAR_BAR_PP, EPS_PP) is False and above(w["hi"], NEAR_END_PP, EPS_PP) is False
            and above(-w["lo"], NEAR_END_PP, EPS_PP) is False)
    return "LEAD-RESOLVED-2PP" if resolved else ("WITHIN-1PP" if near else "BETWEEN")


def weights_sq(manifest: Mapping[str, Any], name: str) -> float:
    """The sum over the contrast's files of its squared file weight (coefficient / files of the arm)."""
    con = manifest["contrasts"][name]
    return math.fsum(coef * coef / len(con["files"][arm]) for arm, coef in con["arms"].items())


def decide(manifest: Mapping[str, Any], counts: Mapping[str, np.ndarray], z3: Mapping[str, Mapping[str, Any]],
           draws: int = DRAWS, seed: int = SEED,
           g1: Optional[Tuple[float, np.ndarray, float]] = None) -> Dict[str, Any]:
    """The verdict from the three legs' pair counts and Z3's two records (``z3``: ``{"z3a": rec, "z3b": rec}``)."""
    b_point, b_draws, sigma_f = g1 if g1 is not None else g1_side(manifest)
    b_draws = b_draws[:draws]
    h = scores(counts)
    hb = bootstrap_scores(counts, draws, rng_for(0, seed))
    quantities: Dict[str, Any] = {}
    contra: Dict[str, Optional[bool]] = {}
    status: Dict[str, str] = {}
    sides: Dict[str, Dict[str, Any]] = {}
    for i, name in enumerate(ORDER):
        con = manifest["contrasts"][name]
        rng = rng_for(1 + i, seed)
        c_point, c_draws = float(inhouse(manifest, name, h)), inhouse(manifest, name, hb)
        if con["kind"] == "z3":
            side = z3_side(z3[con["read"]], manifest, name, draws, rng)
            k_draws = side.get("draws")
        else:
            side = banked(manifest, name)
            k_draws = side["point"] + side["se"] * rng.standard_normal(draws)
        sides[name] = side
        status[name] = side["status"]
        scatter = sigma_f * math.sqrt(weights_sq(manifest, name))
        q: Dict[str, Any] = {"status": side["status"], "panels": con["panels"],
                             "inhouse_pp": interval(c_point, c_draws),
                             "predicted_pp": interval(b_point * c_point, b_draws * c_draws),
                             "file_scatter_sd_pp": scatter}
        if side["status"] == READ:
            q["kakuna_pp"] = interval(side["point"], k_draws)
            s_draws = scatter * rng_for(101 + i, seed).standard_normal(draws)
            q["d_pp"] = interval(side["point"] - b_point * c_point, k_draws - b_draws * c_draws + s_draws)
            contra[name] = excludes_zero(q["d_pp"])
            q["contradicted"] = contra[name]
            if con["kind"] == "banked":
                q["kakuna_banked"] = {k: side[k] for k in ("record", "point", "lo95", "hi95", "se",
                                                           "se_registered")}
            else:
                q["kakuna_record"] = {"class": side["record_class"], "lo_pp": side["record_lo"],
                                      "hi_pp": side["record_hi"], "its interval": "Z3's own, with the seed term"}
        else:
            contra[name] = None
            q["reasons"] = side["reasons"]
        quantities[name] = q
    out = {"schema": "h2_xcal_verdict_v1", **classify(contra, status), "quantities": quantities, "level": LEVEL,
           "contradiction_level": CONTRA_LEVEL, "bootstrap": {"draws": draws, "seed": seed},
           "b_S": interval(b_point, b_draws), "sigma_f_pp": sigma_f,
           "h_pp": {p: {c["id"]: float(x) for c, x in zip(leg_rows(manifest, p), h[p])} for p in PANELS},
           "secondary": secondary(manifest, h, hb, sides)}
    return out


def secondary(manifest: Mapping[str, Any], h: Mapping[str, np.ndarray], hb: Mapping[str, np.ndarray],
              sides: Mapping[str, Mapping[str, Any]]) -> Dict[str, Any]:
    """The registered secondary labels and what is REPORTED beside them; none of it changes the class."""
    out: Dict[str, Any] = {"changes_the_class": False}
    for key, name in (("slope_z3a", "breadth_F"), ("slope_z3b", "width_U")):
        side = sides[name]
        if side["status"] != READ:
            out[key] = {"status": NOT_READ}
            continue
        panels = manifest["contrasts"][name]["panels"]
        x = np.array([float(file_h(manifest, h, f, panels)) for f in side["ids"]])
        xb = np.stack([file_h(manifest, hb, f, panels) for f in side["ids"]], axis=-1)
        iv = interval(float(slope_of(x, side["file_rate"])), slope_of(xb, side["file_draws"]))
        lg = interval(float(slope_of(logit(x), logit(side["file_rate"]))),
                      slope_of(logit(xb), logit(side["file_draws"])))
        out[key] = {"status": READ, "files": side["ids"], "slope": iv, "label": slope_label(iv), "logit_slope": lg,
                    "h_pp": [float(v) for v in x], "kakuna_pp": [float(v) for v in side["file_rate"]]}
    leads = {}
    for name in LEVERS:
        w = welch(manifest, name, h)
        leads[name] = {"welch90": w, "label": lead_label(w),
                       "game_noise90": interval(float(inhouse(manifest, name, h)), inhouse(manifest, name, hb))}
    out["leads"] = leads
    out["all_within_1pp"] = all(v["label"] == "WITHIN-1PP" for v in leads.values())
    out["welch90_of_z3"] = {name: welch(manifest, name, h) for name in ("breadth_F", "width_U")}
    g1_h = json.loads((REPO / manifest["slope_from"]["verdict"]).read_text())["h_pp"]
    diff = {c["id"]: float(file_h(manifest, h, c["id"], PANELS)) - g1_h[c["id"]]
            for c in manifest["calibrated"] if c["family"] == "c0"}
    out["c0_minus_g1_pp"] = {"per_file": diff, "max_abs": max(abs(v) for v in diff.values()),
                             "note": "C0's eight files against the same references on U, here and in G1's legs"}
    return out


# ------------------------------------------------------------------------------------------------------- the power
#: Z3's two contrasts' FILES-FIXED Kakuna SE, pp, ANTICIPATED: the square root of the team term V_T that Z3's
#: power.log measured on cells of the same shape in X75's record (0.77 and 0.43 pp^2); not read from Z3
Z3_SE_ANTICIPATED = {"breadth_F": 0.77 ** 0.5, "width_U": 0.43 ** 0.5}
PAIR_SD_PP = 33.0            # a mirrored pair's score sd, pp (G1's power: X76's banked end crosses, 0.329)
#: a COMMITTED record of Z3's rule and schema (never Z3's): the selfcheck's stand-ins and formula check read it
X75_RECORD = REPO / "designs/research_state/measurements/x75_b1_dose_2026-12-07/record/kakuna_read.json"


def anticipated_se(manifest: Mapping[str, Any]) -> Dict[str, Dict[str, float]]:
    """Per contrast: the Kakuna SE (banked, or Z3's anticipated) and the in-house SE of C_k from the pair noise."""
    out = {}
    for name in ORDER:
        con = manifest["contrasts"][name]
        se_k = Z3_SE_ANTICIPATED[name] if con["kind"] == "z3" else banked(manifest, name)["se"]
        file_se = PAIR_SD_PP / math.sqrt(N_REFS * PAIRS * len(con["panels"]))
        se_c = file_se * math.sqrt(sum(coef * coef / len(con["files"][arm]) for arm, coef in con["arms"].items()))
        out[name] = {"se_k": se_k, "se_c": se_c, "scatter": SIGMA_F_PP * math.sqrt(weights_sq(manifest, name))}
    return out


#: the file scatters a simulated world may truly have, pp: none, the registered one, and the upper end of what
#: G1's record supports (its excess variance is itself an estimate on 54 df)
SCATTER_WORLDS = (0.0, SIGMA_F_PP, 0.9)


def power(manifest: Mapping[str, Any], sims: int, draws: int = 2000, seed: int = SEED) -> Dict[str, Any]:
    """P(a contrast's 99 % interval of d excludes 0) when the banked Kakuna effect is the cross's true conversion
    plus ``delta`` pp, at a true in-house contrast of ``c_true``; and the family-wise false alarm at delta 0. The
    true slope of each simulated world is a draw of G1's own bootstrap (the conversion is itself an estimate), the
    Kakuna and in-house game noises are normal at :func:`anticipated_se`, and the world's files scatter about the
    conversion by ``sigma_true`` a file (the per-contrast rows: the registered :data:`SIGMA_F_PP`). The rule's own
    draws always carry the REGISTERED scatter."""
    rng = np.random.default_rng(seed)
    b_point, b_all, sigma_f = g1_side(manifest)
    se = anticipated_se(manifest)
    out: Dict[str, Any] = {"se": se, "per_contrast": {}, "family": {}, "sigma_f": sigma_f}
    deltas = (0.0, 2.0, 3.0, 4.0, 6.0)
    hits0 = {(c, w): np.zeros(sims, dtype=bool) for c in (0.0, -3.0) for w in SCATTER_WORLDS}
    for name in ORDER:
        s = se[name]
        root_w2 = math.sqrt(weights_sq(manifest, name))
        rows = {}
        for c_true in (0.0, -3.0):
            for sigma_true in SCATTER_WORLDS:
                for delta in (deltas if sigma_true == SIGMA_F_PP else (0.0,)):
                    beta = rng.choice(b_all, size=sims)
                    k_obs = (beta * c_true + delta + rng.normal(0.0, s["se_k"], size=sims)
                             + sigma_true * root_w2 * rng.standard_normal(sims))
                    c_obs = c_true + rng.normal(0.0, s["se_c"], size=sims)
                    kb = k_obs[:, None] + rng.normal(0.0, s["se_k"], size=(sims, draws))
                    cb = c_obs[:, None] + rng.normal(0.0, s["se_c"], size=(sims, draws))
                    bb = rng.choice(b_all, size=(sims, draws))
                    d = kb - bb * cb + sigma_f * root_w2 * rng.standard_normal((sims, draws))
                    lo, hi = np.quantile(d, [0.005, 0.995], axis=1)
                    hit = (lo > EPS_PP) | (hi < -EPS_PP)
                    if delta == 0.0:
                        hits0[(c_true, sigma_true)] |= hit
                    if sigma_true == SIGMA_F_PP:
                        rows[f"c_true {c_true:+.0f}, delta {delta:+.0f}"] = float(hit.mean())
                        if delta == 0.0:
                            rows[f"c_true {c_true:+.0f}: median 99 % half-width of d"] = float(np.median((hi - lo) / 2))
        out["per_contrast"][name] = rows
    out["family"] = {f"c_true {c:+.0f}, true file scatter {w:.2f} pp": float(h.mean()) for (c, w), h in hits0.items()}
    out["b_S"] = b_point
    return out


# --------------------------------------------------------------------------------------------------- the selfcheck
def _synthetic_counts(manifest: Mapping[str, Any], lift: Optional[Mapping[str, float]] = None) -> Dict[str, np.ndarray]:
    """Legs whose every cell of a row scores 50 pp plus the row's family lift (``lift``: family -> pp) plus 0.2 pp
    on every second row of a family (so files differ and every registered contrast is still exactly the lift), in
    decisive and split pairs; deterministic."""
    out = {}
    for p in PANELS:
        rows = leg_rows(manifest, p)
        cnt = np.zeros((len(rows), N_REFS, 5))
        nth: Dict[str, int] = {}
        for i, r in enumerate(rows):
            k = nth.get(r["family"], 0)
            nth[r["family"]] = k + 1
            won = int(round(PAIRS * (50.0 + (lift or {}).get(r["family"], 0.0)) / 100.0)) - 100 + k % 2
            for j in range(N_REFS):
                cnt[i, j] = [PAIRS - 200 - won - j, 0, 200 + 2 * j, 0, won - j]
        out[p] = cnt
    return out


def _stand_in_z3(manifest: Mapping[str, Any], name: str) -> Dict[str, Any]:
    """A stand-in for a Z3 record, built from X75's COMMITTED record of the same rule and shape (never Z3's): the
    files of contrast ``name`` take X75's files' cells in order, on the contrast's panels."""
    x75 = json.loads(X75_RECORD.read_text())
    con = manifest["contrasts"][name]
    tag = con["read"]
    rows = {c["id"]: c for c in manifest["calibrated"]}
    ids = [f for arm in con["arms"] for f in con["files"][arm]]
    donors = [lab for arm in ("d200", "d250", "d300", "d350") for lab in x75["decision"]["arms"][arm]][:len(ids)]
    models, per_run, cells, arms = {}, {}, {}, {arm: [] for arm in con["arms"]}
    for f, donor in zip(ids, donors):
        key, arm = rows[f]["kakuna"][tag]["key"], rows[f]["kakuna"][tag]["arm"]
        models[key] = {"sha256": rows[f]["sha256"], "arm": arm}
        per_run[key] = {p: {"rate": x75["decision"]["per_run"][donor][p]["rate"]} for p in con["panels"]}
        cells[key] = {p: {"rows": x75["inputs"]["cells"][donor][p]["rows"]} for p in con["panels"]}
        arms[arm].append(key)
    psi = 100.0 * sum(coef * np.mean([np.mean([per_run[k][p]["rate"] for p in con["panels"]]) for k in arms[arm]])
                      for arm, coef in con["arms"].items())
    want = manifest["kakuna_records"][tag]
    return {"rule": "b1_kakuna", "read": want["read"], "spec_sha256": want["spec_sha256"],
            "completeness": {"class": "COMPLETE"}, "cells_inconclusive": [], "models": models,
            "decision": {"decision": {"class": "CLASSIFIED", "contrasts": {name: "SPANS-ZERO"}}, "arms": arms,
                         "per_run": per_run, "contrasts": {name: {
                             "arms": con["arms"], "panels": con["panels"], "psi_pp": float(psi), "class": "SPANS-ZERO",
                             "lo_pp": float(psi) - 3.0, "hi_pp": float(psi) + 3.0}}},
            "inputs": {"cells": cells}}


def selfcheck() -> List[str]:
    problems: List[str] = []
    manifest = load_manifest()                                 # raises unless files.json is the registered one
    # 1. the manifest: six contrasts whose files are rows played on every panel of the contrast; 97 row-legs
    rows = {c["id"]: c for c in manifest["calibrated"]}
    if sorted(manifest["contrasts"]) != sorted(ORDER):
        problems.append(f"the manifest's contrasts are {sorted(manifest['contrasts'])}")
    for name, con in manifest["contrasts"].items():
        if abs(sum(con["arms"].values())) > 1e-12 or any(
                not set(con["panels"]) <= set(rows[f]["legs"]) for ids in con["files"].values() for f in ids):
            problems.append(f"{name}: coefficients do not sum to 0, or a file is not played on its panels")
    if [len(leg_rows(manifest, p)) for p in PANELS] != [49, 24, 24]:
        problems.append("the rows of the three legs are not 49 / 24 / 24")
    # 2. G1's slope and the file scatter regenerate from G1's committed record (g1_side raises otherwise); the sums
    #    of squared file weights are the six contrasts' shapes
    b_point, b_draws, sigma_f = g1_side(manifest)
    if abs(b_point - 0.545345210008485) > 1e-9 or len(b_draws) != DRAWS or not 0.3 < sigma_f < 0.9:
        problems.append(f"b_S regenerates as {b_point}, the file scatter as {sigma_f}")
    if any(abs(weights_sq(manifest, k) - v) > 1e-12 for k, v in zip(ORDER, (1 / 3, 2 / 3, 0.4, 0.4, 0.4, 0.25))):
        problems.append("the sums of squared file weights are not 1/3, 2/3, 2/5, 2/5, 2/5, 1/4")
    # 3. the four banked contrasts read as ledgered
    for name, nums in LEDGERED.items():
        b = banked(manifest, name)
        if any(abs(round(b[k], 2) - x) > 1e-9 for k, x in zip(("point", "lo95", "hi95"), nums)) or not (
                0 < b["se"] <= b["se_registered"] + 1e-9):
            problems.append(f"{name}: the record gives {b['point']:.3f} [{b['lo95']:.3f}, {b['hi95']:.3f}], "
                            f"files-fixed SE {b['se']:.3f}")
    # 4. the Z3 reader. The rule's formula for a b1_kakuna contrast reproduces the psi_pp of REAL committed
    #    contrasts of that rule (X75's, on one dose trend and one lead); then, on stand-ins built from X75's
    #    record: the point reproduces, the files-fixed team bootstrap is deterministic, a VOID record is NOT-READ
    x75 = json.loads(X75_RECORD.read_text())
    for cname in x75["decision"]["contrasts"]:
        want = x75["decision"]["contrasts"][cname]["psi_pp"]
        if abs(record_psi(x75, cname) - want) > 1e-9:
            problems.append(f"X75's {cname}: this rule's formula gives {record_psi(x75, cname)}, the record {want}")
    z3 = {"z3a": _stand_in_z3(manifest, "breadth_F"), "z3b": _stand_in_z3(manifest, "width_U")}
    for name, tag in (("breadth_F", "z3a"), ("width_U", "z3b")):
        a = z3_side(z3[tag], manifest, name, 400, rng_for(1))
        b = z3_side(z3[tag], manifest, name, 400, rng_for(1))
        if a["status"] != READ or not np.array_equal(a["draws"], b["draws"]):
            problems.append(f"{name}: the stand-in record did not read deterministically")
        elif not 0.3 < float(np.std(a["draws"])) < 2.5:
            problems.append(f"{name}: the files-fixed team bootstrap sd is {float(np.std(a['draws'])):.2f} pp")
        for edit in ({"rule": "x60"}, {"completeness": {"class": "PARTIAL"}}, {"spec_sha256": "0" * 64},
                     {"cells_inconclusive": ["x"]}):
            if z3_side({**z3[tag], **edit}, manifest, name, 10, rng_for(1))["status"] != NOT_READ:
                problems.append(f"{name}: a record with {edit} was read")
        wrong = copy.deepcopy(z3[tag])
        next(iter(wrong["models"].values()))["sha256"] = "0" * 64
        other = z3["z3b" if tag == "z3a" else "z3a"]
        for label, rec in (("a record of another file", wrong), ("the other read's record", other),
                           ("a record of no read", {**z3[tag], "read": "x"})):
            try:
                z3_side(rec, manifest, name, 10, rng_for(1))
                problems.append(f"{name}: {label} was read or called VOID, not refused")
            except RuleError:
                pass
        # a team no file of the read piloted is left out of the resample (b1_kakuna's own scheme), not a crash
        holed = copy.deepcopy(z3[tag])
        panel = manifest["contrasts"][name]["panels"][0]
        for cell in holed["inputs"]["cells"].values():
            cell[panel]["rows"] = [r for r in np.array(cell[panel]["rows"]).reshape(-1, 6).tolist() if r[0] != 7]
        for key in holed["decision"]["per_run"]:
            kept = np.array(holed["inputs"]["cells"][key][panel]["rows"], dtype=float)
            holed["decision"]["per_run"][key][panel]["rate"] = float(kept[:, 3].sum() / kept[:, 2].sum())
        holed["decision"]["contrasts"][name]["psi_pp"] = record_psi(holed, name)
        if z3_side(holed, manifest, name, 50, rng_for(1))["status"] != READ:
            problems.append(f"{name}: a read with an unpiloted team did not read")
    # 5. the whole decide path on synthetic legs: deterministic; level legs are not a contradiction; a D1 arm
    #    +20 in-house pp over C0 predicts about +11 Kakuna pp against a banked +2.10 and IS one
    g1 = (b_point, b_draws, sigma_f)
    flat = _synthetic_counts(manifest)
    a, b = decide(manifest, flat, z3, draws=400, g1=g1), decide(manifest, flat, z3, draws=400, g1=g1)
    if a != b:
        problems.append("the rule is not deterministic at its seed")
    if a["class"] != NOT_CONTRA or a["read"] != list(ORDER):
        problems.append(f"level legs read {a['class']} ({a['contradicted_by']})")
    if abs(a["quantities"]["d1_U"]["inhouse_pp"]["point"]) > 1e-9 or not a["secondary"]["all_within_1pp"]:
        problems.append("level legs do not give a zero in-house contrast labelled WITHIN-1PP")
    if a["secondary"]["c0_minus_g1_pp"]["max_abs"] > 10 or a["secondary"]["slope_z3a"]["status"] != READ:
        problems.append("the secondary block is not whole")
    hot = decide(manifest, _synthetic_counts(manifest, {"d1": 25.0}), z3, draws=400, g1=g1)
    if hot["class"] != CONTRADICTED or hot["contradicted_by"] != ["d1_U"]:
        problems.append(f"a D1 arm +25 pp in-house reads {hot['class']} ({hot['contradicted_by']})")
    if hot["secondary"]["leads"]["d1_U"]["label"] != "LEAD-RESOLVED-2PP" or abs(
            hot["quantities"]["d1_U"]["inhouse_pp"]["point"] - 25.0) > 1e-9 or hot["secondary"]["all_within_1pp"]:
        problems.append("the D1 arm's lift is not read as a resolved lead of +25 in-house pp")
    if set(a["h_pp"]) != set(PANELS) or [len(a["h_pp"][p]) for p in PANELS] != [49, 24, 24]:
        problems.append("the verdict does not carry every file's score on every leg it played")
    json.dumps(a)                                              # the verdict serialises
    part = decide(manifest, flat, {**z3, "z3b": {**z3["z3b"], "completeness": {"class": "PARTIAL"}}}, draws=400,
                  g1=g1)
    if part["class"] != PARTIAL or part["not_read"] != ["width_U"] or part["quantities"]["breadth_F"] != a[
            "quantities"]["breadth_F"]:
        problems.append(f"a VOID Z3b reads {part['class']}, or it moved another contrast's draws")
    # 6. the class table and rule 8
    ok = {k: READ for k in ORDER}
    cases = [("nothing fires", {k: False for k in ORDER}, ok, NOT_CONTRA),
             ("one fires", {**{k: False for k in ORDER}, "n1p_F": True}, ok, CONTRADICTED),
             ("an end AT-BOUNDARY excludes nothing", {**{k: False for k in ORDER}, "d3_U": None}, ok, NOT_CONTRA),
             ("a Z3 contrast NOT-READ", {**{k: False for k in ORDER}, "width_U": None},
              {**ok, "width_U": NOT_READ}, PARTIAL),
             ("a fired contrast beats a NOT-READ one", {**{k: False for k in ORDER}, "width_U": None, "d1_U": True},
              {**ok, "width_U": NOT_READ}, CONTRADICTED)]
    for label, contra, status, expect in cases:
        if classify(contra, status)["class"] != expect:
            problems.append(f"class table: {label}: {classify(contra, status)['class']}, expected {expect}")
    ends = [((-1.0, 3.0), False), ((0.2, 3.0), True), ((-3.0, -0.2), True), ((0.004, 3.0), None),
            ((-3.0, -0.004), None), ((0.006, 3.0), True), ((-3.0, 0.004), None)]
    for (lo99, hi99), expect in ends:
        if excludes_zero({"lo99": lo99, "hi99": hi99}) is not expect:
            problems.append(f"rule 8: a 99 % interval [{lo99}, {hi99}] reads {excludes_zero({'lo99': lo99, 'hi99': hi99})}")
    try:
        excludes_zero({"lo99": float("nan"), "hi99": 1.0})
        problems.append("a non-finite interval was classed")
    except RuleError:
        pass
    labels = [({"point": 2.5, "lo": 0.5, "hi": 4.5}, "LEAD-RESOLVED-2PP"), ({"point": 2.5, "lo": -0.5, "hi": 5.5}, "BETWEEN"),
              ({"point": 1.9, "lo": 0.5, "hi": 3.3}, "BETWEEN"), ({"point": 2.004, "lo": 0.5, "hi": 3.5}, "BETWEEN"),
              ({"point": 0.4, "lo": -0.5, "hi": 1.3}, "WITHIN-1PP"), ({"point": -0.9, "lo": -1.9, "hi": 0.1}, "WITHIN-1PP"),
              ({"point": 0.4, "lo": -1.4, "hi": 2.2}, "BETWEEN"), ({"point": 0.998, "lo": 0.1, "hi": 1.9}, "BETWEEN"),
              ({"point": -1.5, "lo": -1.9, "hi": -1.1}, "BETWEEN")]
    for w, expect in labels:
        if lead_label(w) != expect:
            problems.append(f"lead label: {w} reads {lead_label(w)}, expected {expect}")
    for iv, expect in (({"lo": 0.1, "hi": 0.9}, "POSITIVE"), ({"lo": -0.1, "hi": 0.9}, "NOT-RESOLVED"),
                       ({"lo": 0.004, "hi": 0.9}, "NOT-RESOLVED"), ({"lo": -0.9, "hi": -0.1}, "NEGATIVE")):
        if slope_label(iv) != expect:
            problems.append(f"slope label: {iv} reads {slope_label(iv)}, expected {expect}")
    # 7. legs through the reader's schema: the three registered legs load; each way a leg can be off is refused
    def leg(tmp: Path, panel: str, edit: Optional[Mapping[str, Any]] = None) -> Path:
        cnt = flat[panel]
        doc: Dict[str, Any] = {
            "schema": LEG_SCHEMA, "read": True, "rehearsal": False, "leg": panel, "panel": panel, "pairs": PAIRS,
            "play_pin": manifest["play_pin"], "row_sha256": [c["sha256"] for c in leg_rows(manifest, panel)],
            "col_sha256": [r["sha256"] for r in manifest["references"]],
            "played_on": [{"device": "cuda", "backend": "graph", "rows": int(cnt.shape[0] * N_REFS)}],
            "regime_ids": ["r_" + panel], "pair_counts": cnt.tolist(),
            "matrix_pp": (100.0 * (cnt @ PAIR_POINTS) / (2 * PAIRS)).tolist()}
        doc.update(edit or {})
        path = tmp / f"{panel}_{len(list(tmp.iterdir()))}.json"
        path.write_text(json.dumps(doc))
        return path

    with tempfile.TemporaryDirectory() as td:
        tmp = Path(td)
        good = [leg(tmp, p) for p in PANELS]
        got, why = load_legs(good, manifest)
        if why or any(not np.array_equal(got[p], flat[p]) for p in PANELS):
            problems.append(f"three registered legs did not load: {why}")
        short = flat["p72"].copy()
        short[3, 2, 4] -= 1
        f_rows = [c["sha256"] for c in leg_rows(manifest, "forum72")]
        p_rows = [c["sha256"] for c in leg_rows(manifest, "p72")]
        bad = {"a shared regime": [good[0], good[1], leg(tmp, "p72", dict(regime_ids=["r_forum72"]))],
               "a cell one pair short": [good[0], good[1], leg(tmp, "p72", dict(pair_counts=short.tolist()))],
               "forum72's rows on p72": [good[0], good[1], leg(tmp, "p72", dict(row_sha256=f_rows))],
               "rows out of order": [good[0], good[1], leg(tmp, "p72", dict(row_sha256=p_rows[::-1]))],
               "a rehearsal": [good[0], good[1], leg(tmp, "p72", dict(rehearsal=True))],
               "G1's schema": [good[0], good[1], leg(tmp, "p72", dict(schema="g1_refcal_leg_v1"))],
               "another pin": [good[0], good[1], leg(tmp, "p72", dict(play_pin="0" * 40))],
               "two regimes in a leg": [good[0], good[1], leg(tmp, "p72", dict(regime_ids=["a", "b"]))],
               "the pool": [good[0], good[1], leg(tmp, "p72", dict(leg="pool", panel=None))],
               "a leg twice": [good[0], good[1], good[2], leg(tmp, "p72")],
               "a missing leg": good[:2], "no leg": []}
        for label, paths in bad.items():
            if not load_legs(paths, manifest)[1]:
                problems.append(f"legs: {label} was not refused")
    return problems


# ------------------------------------------------------------------------------------------------------------ CLI
def show(out: Mapping[str, Any]) -> None:
    print(f"H2 XCAL: {out['class']}" + (f" (contradicted by {', '.join(out['contradicted_by'])})"
                                         if out.get("contradicted_by") else "")
          + (f"; NOT-READ: {', '.join(out['not_read'])}" if out.get("not_read") else ""))
    for r in out.get("reasons", []):
        print("  -", r)
    if "quantities" not in out:
        return
    b = out["b_S"]
    print(f"  b_S (G1) {b['point']:+.3f}  90 % [{b['lo']:+.3f}, {b['hi']:+.3f}]")
    for name, q in out["quantities"].items():
        c, p = q["inhouse_pp"], q["predicted_pp"]
        line = (f"  {name:10s} in-house {c['point']:+6.2f} [{c['lo']:+.2f}, {c['hi']:+.2f}]  predicted "
                f"{p['point']:+6.2f} [{p['lo']:+.2f}, {p['hi']:+.2f}]")
        if q["status"] == READ:
            k, d = q["kakuna_pp"], q["d_pp"]
            line += (f"  Kakuna {k['point']:+6.2f} [{k['lo']:+.2f}, {k['hi']:+.2f}]  d {d['point']:+6.2f} 99 % "
                     f"[{d['lo99']:+.2f}, {d['hi99']:+.2f}] "
                     + {True: "CONTRADICTED", False: "not contradicted", None: "AT-BOUNDARY"}[q["contradicted"]])
        else:
            line += "  NOT-READ: " + "; ".join(q["reasons"])
        print(line)
    s = out["secondary"]
    for key in ("slope_z3a", "slope_z3b"):
        if s[key]["status"] == READ:
            iv, lg = s[key]["slope"], s[key]["logit_slope"]
            print(f"  {key}: {iv['point']:+.3f} [{iv['lo']:+.3f}, {iv['hi']:+.3f}] {s[key]['label']}; logit "
                  f"{lg['point']:+.3f} [{lg['lo']:+.3f}, {lg['hi']:+.3f}]")
    for name, v in s["leads"].items():
        w = v["welch90"]
        print(f"  lead {name:7s} {w['point']:+.2f} in-house pp, Welch 90 % [{w['lo']:+.2f}, {w['hi']:+.2f}] "
              f"({w['df']:.1f} df) {v['label']}")
    print(f"  C0 here minus G1's legs: max |difference| {s['c0_minus_g1_pp']['max_abs']:.2f} in-house pp")


def main(argv: Optional[Sequence[str]] = None) -> int:
    ap = argparse.ArgumentParser(prog="xcal_rule.py", description=(__doc__ or "").split("\n\n")[0])
    sub = ap.add_subparsers(dest="cmd", required=True)
    sub.add_parser("selfcheck")
    sub.add_parser("kakuna")
    pw = sub.add_parser("power")
    pw.add_argument("--sims", type=int, default=2000)
    d = sub.add_parser("decide")
    d.add_argument("--legs", nargs=3, required=True, help="the three legs' report.json")
    d.add_argument("--z3a", required=True, help="Z3a's main.reads record (read by Z3's own rule first)")
    d.add_argument("--z3b", required=True, help="Z3b's main.reads record")
    d.add_argument("--out", default=None)
    a = ap.parse_args(argv)
    try:
        return run(a)
    except RuleError as exc:
        print(f"REFUSED (exit 3), nothing decided and nothing written: {exc}", file=sys.stderr)
        return 3


def run(a: argparse.Namespace) -> int:
    manifest = load_manifest()
    if a.cmd == "selfcheck":
        problems = selfcheck()
        for p in problems:
            print("PROBLEM:", p)
        print(f"selfcheck: {'OK' if not problems else 'FAILED'} ({len(problems)} problem(s)): files.json at its "
              f"registered sha256 and its six contrasts; G1's slope and the file scatter ({SIGMA_F_PP} pp) "
              f"regenerated from its committed record; the four banked contrasts as ledgered; "
              f"the rule's Kakuna formula against X75's five committed contrasts and the Z3 reader on stand-ins "
              f"built from that record; decide on synthetic legs "
              f"(deterministic, level legs NOT-CONTRADICTED, a +25 pp D1 arm XCAL-CONTRADICTED, a VOID Z3b "
              f"NOT-CONTRADICTED-PARTIAL; another read's record, another file and a non-finite interval refused; a "
              f"team no file piloted left out of the resample); the class table and rule 8; twelve ways a leg can "
              f"be off refused")
        return 1 if problems else 0
    if a.cmd == "kakuna":
        b_point, b_draws, sigma_f = g1_side(manifest)
        iv = interval(b_point, b_draws)
        print(f"b_S, regenerated from G1's committed record: {iv['point']:+.4f}  90 % [{iv['lo']:+.4f}, "
              f"{iv['hi']:+.4f}]  99 % [{iv['lo99']:+.4f}, {iv['hi99']:+.4f}]")
        print(f"the proxy's file scatter, regenerated from the same record: {sigma_f:.4f} Kakuna pp a file")
        for name in ORDER:
            con = manifest["contrasts"][name]
            n = {arm: len(ids) for arm, ids in con["files"].items()}
            if con["kind"] == "z3":
                print(f"{name}: Z3 ({manifest['kakuna_records'][con['read']]['read']}), files {n} on "
                      f"{con['panels']}: NOT READ at this registration (the record is given to decide)")
            else:
                b = banked(manifest, name)
                print(f"{name}: {b['record']}: {b['point']:+.2f} pp, registered 95 % [{b['lo95']:+.2f}, "
                      f"{b['hi95']:+.2f}] (SE {b['se_registered']:.2f}); files-fixed SE {b['se']:.2f}, file scatter "
                      f"{sigma_f * math.sqrt(weights_sq(manifest, name)):.2f}; files {n} on {con['panels']}")
        return 0
    if a.cmd == "power":
        got = power(manifest, a.sims)
        print(f"H2 XCAL's reach, BEFORE any game and blind to Z3: {a.sims} simulated worlds a row, 2000 draws each, "
              f"seed {SEED}. In each world the banked Kakuna contrast is (a draw of G1's b_S) x c_true + delta + "
              f"game noise + the files' scatter about the conversion; P = the share of worlds whose 99 % interval of "
              f"d excludes 0. c_true is the true in-house contrast, in-house pp. Z3's two Kakuna SEs are ANTICIPATED "
              f"(the team term Z3's power.log measured on X75's cells), the four levers' are their records' "
              f"files-fixed ones. The rule's draws carry the REGISTERED file scatter, {got['sigma_f']:.4f} pp a file; "
              f"the per-contrast rows are worlds whose true scatter is that.")
        for name in ORDER:
            s, rows = got["se"][name], got["per_contrast"][name]
            print(f"\n{name}: Kakuna game-noise SE {s['se_k']:.2f} pp, file scatter of the contrast "
                  f"{s['scatter']:.2f} pp, in-house SE of the contrast {s['se_c']:.2f} pp")
            for c in ("+0", "-3"):
                print(f"  c_true {c}: median 99 % half-width of d {rows[f'c_true {c}: median 99 % half-width of d']:.2f}"
                      f" pp; P(contradicted) at delta 0 / 2 / 3 / 4 / 6 pp: "
                      + " / ".join(f"{rows[f'c_true {c}, delta {d:+.0f}']:.3f}" for d in (0, 2, 3, 4, 6)))
        print("\nfamily-wise: P(at least one of the six contradicted) with no discrepancy anywhere, by the worlds' "
              "TRUE file scatter (the union bound of six tests at 99 % is 0.060 when the registered scatter is the "
              "true one):")
        for k, v in got["family"].items():
            print(f"  {k}: {v:.3f}")
        return 0
    counts, problems = load_legs([Path(p) for p in a.legs], manifest)
    if problems:
        out: Dict[str, Any] = {"schema": "h2_xcal_verdict_v1", "class": INCONCLUSIVE, "reasons": problems}
    else:
        z3 = {"z3a": json.loads(Path(a.z3a).expanduser().read_text()),
              "z3b": json.loads(Path(a.z3b).expanduser().read_text())}
        out = decide(manifest, counts, z3)
    if a.out:
        Path(a.out).write_text(json.dumps(out, indent=1) + "\n")
    show(out)
    return 0 if out["class"] != INCONCLUSIVE else 6


if __name__ == "__main__":
    sys.exit(main(sys.argv[1:]))
