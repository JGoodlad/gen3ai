"""DOES IT WORK: the tracker on banked bot games whose two teams are known (``designs/tools/luck_tracker.md`` §6).

``run`` crawls a list of ``ws_frontend`` captures one game at a time, appending one JSON line per (game, seat, mode)
to ``--out`` (a rerun skips what is there: resumable; ``--shard i/n`` splits the list between processes). ``stats``
reads those lines and prints what the design promises:

* total luck averages about zero (interval: a bootstrap over GAMES, the two seats of a game drawn together);
* how far the two seats' totals are from opposite;
* the winner's luck;
* the slope of (result - starting estimate) on total luck, which says whether the estimate's swings are the right
  size, and the material score's agreement (the second opinion);
* with ``--mode hidden`` lines present: how far the answer moves when the opponent's sets are hidden.

Modes: ``truth`` (both teams known), ``hidden`` (the opponent's sets sampled, as the owner would see the game),
``truth2`` (truth with the forward's SECOND pick for a choice nobody made: the sensitivity read).
"""
from __future__ import annotations

import argparse
import hashlib
import json
import resource
import sys
import time
from pathlib import Path
from typing import Any, Dict, List, Optional, Sequence

import numpy as np


def _key(path: str, side: str, mode: str) -> str:
    return f"{path}|{side}|{mode}"


def run(args: argparse.Namespace) -> int:
    from main.luck import engine as E
    from main.luck import game as G
    from main.luck import tracker as T

    paths = [ln.strip() for ln in Path(args.list).read_text().splitlines() if ln.strip()]
    i, n = (int(x) for x in args.shard.split("/"))
    paths = [p for j, p in enumerate(paths) if j % n == i][: args.limit]
    out = Path(args.out)
    done = set()
    if out.exists():
        for ln in out.read_text().splitlines():
            try:
                d = json.loads(ln)
                done.add(_key(d["path"], d["side"], d["mode"]))
            except ValueError:
                continue
    fwd = E.model_forward(args.model)
    rr = E.Reroller(fwd)
    t_all = time.time()
    left = 0
    for p in paths:
        for side in args.sides.split(","):
            if _key(p, side, args.mode) in done:
                continue
            if args.max_seconds is not None and time.time() - t_all > args.max_seconds:
                left += 1                           # a bounded chunk: the next run goes on from here
                continue
            t0, c0 = time.time(), time.process_time()
            ch0 = resource.getrusage(resource.RUSAGE_CHILDREN)
            rec: Dict[str, Any] = {"path": p, "side": side, "mode": args.mode}
            prov = None
            try:
                g = G.from_capture(p, side)
                if args.mode in ("truth", "truth2"):
                    prov = E.TruthStates(g, redraws=args.redraws)
                else:
                    from main.luck import worlds as WD

                    prov = WD.HiddenStates(g, n_worlds=args.worlds, budget_s=args.world_budget)
                cfg = T.Config(n_seeds=args.n_seeds, invent="second" if args.mode == "truth2" else "first",
                               budget_s=args.budget)
                res = T.track(prov.game, prov, rr, cfg,
                              key=hashlib.sha256(p.encode()).hexdigest()[:16])
                for s in res["steps"]:
                    for e in s["events"]:
                        e.pop("line", None)
                        e.pop("other", None)
                rec.update(ok=True, res=res, dropped=getattr(prov, "dropped", 0), build=getattr(prov, "record", None))
            except Exception as e:                  # a game the tracker cannot read is a named line, never a crash
                rec.update(ok=False, error=f"{type(e).__name__}: {str(e)[:400]}")
            finally:
                if prov is not None:
                    prov.close()
            ch1 = resource.getrusage(resource.RUSAGE_CHILDREN)
            rec.update(wall_s=round(time.time() - t0, 2), cpu_s=round(time.process_time() - c0, 2),
                       cpu_children_s=round(ch1.ru_utime + ch1.ru_stime - ch0.ru_utime - ch0.ru_stime, 2))
            with out.open("a") as f:
                f.write(json.dumps(rec) + "\n")
            print(f"[{time.time() - t_all:7.0f}s] {Path(p).parent.parent.name} {side} {args.mode} "
                  f"{'ok' if rec['ok'] else rec['error'][:120]} cpu {rec['cpu_s']}", flush=True)
    print(f"left for the next chunk: {left}", flush=True)
    return 3 if left else 0


# ------------------------------------------------------------------------------------------------ the statistics
def _boot(vals: np.ndarray, groups: np.ndarray, fn, n: int = 2000, seed: int = 20261225):
    """A percentile interval of ``fn`` over a bootstrap of GROUPS (games)."""
    rng = np.random.default_rng(seed)
    ug = np.unique(groups)
    idx = {g: np.flatnonzero(groups == g) for g in ug}
    out = []
    for _ in range(n):
        pick = rng.choice(ug, size=len(ug), replace=True)
        rows = np.concatenate([idx[g] for g in pick])
        out.append(fn(rows))
    return float(np.percentile(out, 2.5)), float(np.percentile(out, 97.5))


PHASES = ((1, 5), (6, 15), (16, 30), (31, 10 ** 6))


def _phases(full: List[dict]) -> Dict[str, Any]:
    """Does a swing of a given size mean the same early and late? Per phase of the game (by turn):

    * ``slope``: over STEPS, the slope of (result - the step's expected estimate) on the step's luck. A calibrated
      estimate gives 1 (what follows a step is, on average, unrelated to its dice); below 1 the estimate swings too
      much on that phase's dice, above 1 too little. Interval: a bootstrap over games.
    * ``big``: the steps whose luck is at least 10 points either way: their mean luck against the mean of what the
      result then showed (result - expected), signed by the luck's direction.
    * ``events``: the sizes of single-event credits (the damage-roll remainders left out).
    * ``game_slopes``: ONE regression of (result - start) on the game's luck split by phase."""
    rows = []
    for gi, r in enumerate(full):
        for st in r["res"]["steps"]:
            rows.append((gi, st["turn"], st["luck"], r["res"]["result"] - st["expected"]))
    a = np.array(rows, dtype=np.float64)
    out: Dict[str, Any] = {}
    games = a[:, 0]
    for lo, hi in PHASES:
        name = f"turns {lo}-{hi}" if hi < 10 ** 6 else f"turns {lo}+"
        m = (a[:, 1] >= lo) & (a[:, 1] <= hi)
        if m.sum() < 30:
            continue
        x, y = a[m, 2], a[m, 3]
        gm = games[m]

        def slope(i, x=x, y=y):
            v = float(np.sum(x[i] ** 2))
            return float(np.sum(x[i] * y[i]) / v) if v > 0 else 0.0

        idx = np.arange(len(x))
        d: Dict[str, Any] = {"steps": int(m.sum()), "luck_sd": float(x.std()),
                             "slope": [slope(idx), *_boot(x, gm, slope, n=1000)]}
        big = np.abs(x) >= 0.10
        if big.sum() >= 5:
            sg = np.sign(x[big])
            d["big"] = {"n": int(big.sum()), "mean_abs_luck": float(np.abs(x[big]).mean()),
                        "mean_result_minus_expected_signed": float((y[big] * sg).mean()),
                        "ratio": float((y[big] * sg).mean() / np.abs(x[big]).mean())}
        ev = [abs(e["credit"]) for r in full for st in r["res"]["steps"] if lo <= st["turn"] <= hi
              for e in st["events"] if e["kind"] != "numbers"]
        crit = [e["credit"] for r in full for st in r["res"]["steps"] if lo <= st["turn"] <= hi
                for e in st["events"] if e["kind"] != "numbers" and "was a critical hit" in e["name"]]
        if ev:
            ev_a = np.array(ev)
            d["events"] = {"n": len(ev), "abs_credit_median": float(np.median(ev_a)),
                           "abs_credit_p90": float(np.percentile(ev_a, 90)),
                           "abs_credit_p99": float(np.percentile(ev_a, 99)), "abs_credit_max": float(ev_a.max()),
                           "over_10_points_per_seat_game": float((ev_a > 0.10).sum() / len(full)),
                           "over_20_points_per_seat_game": float((ev_a > 0.20).sum() / len(full))}
        if crit:
            c = np.abs(np.array(crit))
            d["crits"] = {"n": len(crit), "abs_credit_median": float(np.median(c)),
                          "abs_credit_p90": float(np.percentile(c, 90)), "abs_credit_max": float(c.max())}
        out[name] = d
    # the same step slope for every turn after the fifth, as one phase
    m6 = a[:, 1] >= 6
    if m6.sum() >= 30:
        x6, y6, g6 = a[m6, 2], a[m6, 3], games[m6]

        def slope6(i):
            v = float(np.sum(x6[i] ** 2))
            return float(np.sum(x6[i] * y6[i]) / v) if v > 0 else 0.0

        out["turns 6+ (one phase)"] = {"steps": int(m6.sum()),
                                       "slope": [slope6(np.arange(len(x6))), *_boot(x6, g6, slope6, n=1000)]}
    # one regression: result - start on the luck of each phase
    X, Y, G = [], [], []
    for gi, r in enumerate(full):
        v = [sum(st["luck"] for st in r["res"]["steps"] if lo <= st["turn"] <= hi) for lo, hi in PHASES]
        X.append(v)
        Y.append(r["res"]["result"] - r["res"]["ledger"]["start"])
        G.append(r["path"])
    Xa, Ya, Ga = np.array(X), np.array(Y), np.array(G)

    def fit(i):
        A = np.column_stack([np.ones(len(i)), Xa[i]])
        return np.linalg.lstsq(A, Ya[i], rcond=None)[0][1:]

    coef = fit(np.arange(len(Ya)))
    rng = np.random.default_rng(20261225)
    ug = np.unique(Ga)
    where = {g: np.flatnonzero(Ga == g) for g in ug}
    bs = np.array([fit(np.concatenate([where[g] for g in rng.choice(ug, size=len(ug), replace=True)]))
                   for _ in range(1000)])
    out["game_slopes"] = {(f"turns {lo}-{hi}" if hi < 10 ** 6 else f"turns {lo}+"):
                          [float(coef[j]), float(np.percentile(bs[:, j], 2.5)), float(np.percentile(bs[:, j], 97.5))]
                          for j, (lo, hi) in enumerate(PHASES)}
    return out


def load(path: str) -> List[dict]:
    rows = []
    for ln in Path(path).read_text().splitlines():
        try:
            rows.append(json.loads(ln))
        except ValueError:
            continue
    return rows


def stats(args: argparse.Namespace) -> int:
    rows = [r for f in args.files for r in load(f)]
    out: Dict[str, Any] = {}
    for mode in sorted({r["mode"] for r in rows}):
        rs = [r for r in rows if r["mode"] == mode]
        ok = [r for r in rs if r.get("ok")]
        full = [r for r in ok if r["res"]["ledger"]["complete"] and r["res"]["ended_by"] == "played"]
        d: Dict[str, Any] = {"lines": len(rs), "read": len(ok), "complete_and_played": len(full),
                             "errors": sorted({r["error"][:80] for r in rs if not r.get("ok")})[:8],
                             "left_out_steps": int(sum(len(r["res"]["left_out"]) for r in ok)),
                             "steps": int(sum(r["res"]["steps_total"] for r in ok))}
        why: Dict[str, int] = {}
        for r in ok:
            for lo in r["res"]["left_out"]:
                k = lo["why"][:70]
                why[k] = why.get(k, 0) + 1
        d["left_out_why"] = dict(sorted(why.items(), key=lambda x: -x[1])[:6])
        if full:
            L = np.array([r["res"]["luck"]["total"] for r in full])
            games = np.array([r["path"] for r in full])
            res_ = np.array([r["res"]["result"] for r in full])
            start = np.array([r["res"]["ledger"]["start"] for r in full])
            fu = np.array([r["res"]["ledger"]["follow_up"] for r in full])
            rem = np.array([r["res"]["ledger"]["remainder"] for r in full])
            mat = np.array([r["res"]["second_opinion"]["material_luck"] for r in full])
            all_i = np.arange(len(full))
            d["n_seat_games"] = len(full)
            d["n_games"] = int(len(np.unique(games)))
            d["luck_mean"] = [float(L.mean()), *_boot(L, games, lambda i: float(L[i].mean()))]
            d["luck_sd"] = float(L.std(ddof=1))
            d["luck_abs_mean"] = float(np.abs(L).mean())
            d["luck_abs_quantiles_50_80_95"] = [float(np.percentile(np.abs(L), q)) for q in (50, 80, 95)]
            for sd in ("p1", "p2"):
                m = np.array([r["side"] == sd for r in full])
                if m.any():
                    ii = np.flatnonzero(m)
                    d[f"luck_mean_{sd}"] = [float(L[m].mean()), *_boot(L, games, lambda i: float(
                        L[np.intersect1d(i, ii)].mean()) if len(np.intersect1d(i, ii)) else 0.0)]
            win = res_ == 1.0
            lose = res_ == 0.0
            if win.any() and lose.any():
                wi, li = np.flatnonzero(win), np.flatnonzero(lose)
                d["winner_luck_mean"] = [float(L[win].mean()), *_boot(L, games, lambda i: float(
                    L[np.intersect1d(i, wi)].mean()))]
                d["loser_luck_mean"] = [float(L[lose].mean()), *_boot(L, games, lambda i: float(
                    L[np.intersect1d(i, li)].mean()))]
                d["winner_luck_positive_share"] = float((L[win] > 0).mean())
            # the two seats of one game
            by: Dict[str, Dict[str, float]] = {}
            for r in full:
                by.setdefault(r["path"], {})[r["side"]] = r["res"]["luck"]["total"]
            pairs = np.array([[v["p1"], v["p2"]] for v in by.values() if len(v) == 2])
            if len(pairs) > 2:
                s_ = pairs.sum(axis=1)
                d["seats"] = {"games": int(len(pairs)), "sum_mean": float(s_.mean()), "sum_sd": float(s_.std(ddof=1)),
                              "sum_abs_median": float(np.median(np.abs(s_))),
                              "corr_p1_minus_p2": float(np.corrcoef(pairs[:, 0], -pairs[:, 1])[0, 1]),
                              "each_sd": [float(pairs[:, 0].std(ddof=1)), float(pairs[:, 1].std(ddof=1))]}
            # the slope: (result - start) on luck; 1 means the estimate's swings are the right size
            y = res_ - start

            def slope(i):
                x, yy = L[i], y[i]
                return float(np.cov(x, yy)[0, 1] / np.var(x, ddof=1))

            d["slope_result_on_luck"] = [slope(all_i), *_boot(L, games, slope)]
            d["corr_result_luck"] = float(np.corrcoef(L, y)[0, 1])
            d["ledger_means"] = {"start": float(start.mean()), "luck": float(L.mean()), "follow_up": float(fu.mean()),
                                 "remainder": float(rem.mean()), "result": float(res_.mean())}
            d["follow_up_abs_mean"] = float(np.abs(fu).mean())
            d["remainder_sd"] = float(rem.std(ddof=1))
            # the second opinion
            d["material"] = {"corr_with_luck": float(np.corrcoef(L, mat)[0, 1]),
                             "same_sign_share": float((np.sign(L) == np.sign(mat)).mean()),
                             "same_sign_share_when_abs_luck_over_10pt": float(
                                 (np.sign(L) == np.sign(mat))[np.abs(L) > 0.1].mean()) if (np.abs(L) > 0.1).any()
                             else None,
                             "winner_material_luck_mean": float(mat[win].mean()) if win.any() else None,
                             "mean": float(mat.mean())}
            top_same = []
            for r in full:
                st = r["res"]["steps"]
                if st:
                    a = max(st, key=lambda s: abs(s["luck"]))
                    b = max(st, key=lambda s: abs(s["luck_material"]))
                    if abs(a["luck"]) > 0.05:
                        top_same.append(a["k"] == b["k"])
            d["material"]["top_step_agrees_share"] = float(np.mean(top_same)) if top_same else None
            d["material"]["top_step_n"] = len(top_same)
            d["by_phase"] = _phases(full)
            # calibration of the estimate itself, over every decision
            est, outc = [], []
            for r in full:
                est += r["res"]["estimates"]
                outc += [r["res"]["result"]] * len(r["res"]["estimates"])
            est_a, out_a = np.array(est), np.array(outc)
            bins = np.linspace(0, 1, 11)
            cal = []
            for lo, hi in zip(bins[:-1], bins[1:]):
                m = (est_a >= lo) & (est_a < hi if hi < 1 else est_a <= hi)
                if m.sum() >= 20:
                    cal.append([round(float(lo), 1), int(m.sum()), round(float(est_a[m].mean()), 3),
                                round(float(out_a[m].mean()), 3)])
            d["calibration_bins_lo_n_meanEstimate_winRate"] = cal
            # the choice nobody made
            d["invented"] = {
                "share_of_lines_mean": float(np.mean([r["res"]["invented"]["share_of_lines"] for r in full])),
                "abs_luck_weighted_share_mean": float(np.mean([r["res"]["invented"]["abs_luck_weighted_share"]
                                                               for r in full])),
                "steps_with_any_share": float(sum(r["res"]["invented"]["steps_with_any"] for r in full)
                                              / max(1, sum(r["res"]["steps_covered"] for r in full))),
                "realised_steps_share": float(sum(r["res"]["invented"]["realised_steps"] for r in full)
                                              / max(1, sum(r["res"]["steps_covered"] for r in full)))}
            d["redrawn_steps_share"] = float(sum(r["res"]["redrawn_steps"] for r in full)
                                             / max(1, sum(r["res"]["steps_covered"] for r in full)))
            d["se_dice_mean"] = float(np.mean([r["res"]["luck"]["se_dice"] for r in full]))
            d["cpu_s_per_game"] = {"mean": float(np.mean([r["cpu_s"] for r in full])),
                                   "median": float(np.median([r["cpu_s"] for r in full])),
                                   "p90": float(np.percentile([r["cpu_s"] for r in full], 90)),
                                   "max": float(np.max([r["cpu_s"] for r in full]))}
            d["steps_per_game_mean"] = float(np.mean([r["res"]["steps_total"] for r in full]))
        out[mode] = d
    # pairs of modes on the same (game, seat)
    idx: Dict[str, Dict[str, dict]] = {}
    for r in rows:
        if r.get("ok"):
            idx.setdefault(f"{r['path']}|{r['side']}", {})[r["mode"]] = r
    for a, b in (("truth", "hidden"), ("truth", "truth2")):
        both = [(v[a], v[b]) for v in idx.values() if a in v and b in v]
        if not both:
            continue
        cmp_: Dict[str, Any] = {"pairs": len(both)}
        same = [(x, y) for x, y in both
                if x["res"]["ledger"]["complete"] and y["res"]["ledger"]["complete"]]
        cmp_["both_complete"] = len(same)
        if same:
            la = np.array([x["res"]["luck"]["total"] for x, _ in same])
            lb = np.array([y["res"]["luck"]["total"] for _, y in same])
            dd = lb - la
            cmp_.update(diff_mean=float(dd.mean()), diff_sd=float(dd.std(ddof=1)) if len(dd) > 1 else 0.0,
                        diff_abs_median=float(np.median(np.abs(dd))),
                        diff_abs_p80=float(np.percentile(np.abs(dd), 80)),
                        diff_abs_p95=float(np.percentile(np.abs(dd), 95)),
                        corr=float(np.corrcoef(la, lb)[0, 1]) if len(dd) > 2 else None,
                        slope_b_on_a=float(np.cov(la, lb)[0, 1] / np.var(la, ddof=1)) if len(dd) > 2 else None,
                        same_sign_when_abs_over_10pt=float((np.sign(la) == np.sign(lb))[np.abs(la) > 0.1].mean())
                        if (np.abs(la) > 0.1).any() else None)
            if b == "hidden":
                sdw = np.array([y["res"]["luck"]["sd_worlds"] for _, y in same])
                cmp_["stated_sd_worlds_mean"] = float(sdw.mean())
                z = np.abs(dd) / np.maximum(1e-9, np.sqrt(sdw ** 2 + np.array(
                    [y["res"]["luck"]["se_dice"] ** 2 + x["res"]["luck"]["se_dice"] ** 2 for x, y in same])))
                cmp_["share_within_1_stated_sd"] = float((z <= 1).mean())
                cmp_["share_within_2_stated_sd"] = float((z <= 2).mean())
                tops = []
                for x, y in same:
                    if x["res"]["top_events"] and y["res"]["top_events"] and abs(x["res"]["top_events"][0]["credit"]) > 0.05:
                        tops.append(x["res"]["top_events"][0]["k"] == y["res"]["top_events"][0]["k"])
                cmp_["top_event_same_step_share"] = float(np.mean(tops)) if tops else None
                cmp_["top_event_n"] = len(tops)
        covered = [(x["res"]["steps_covered"], y["res"]["steps_covered"], x["res"]["steps_total"]) for x, y in both]
        cmp_["steps_covered_share_b"] = float(sum(c[1] for c in covered) / max(1, sum(c[2] for c in covered)))
        tot = [y["cpu_s"] + y.get("cpu_children_s", 0.0) for _, y in both]
        cmp_["cpu_s_b_with_children"] = {"mean": float(np.mean(tot)), "median": float(np.median(tot)),
                                         "p90": float(np.percentile(tot, 90)), "max": float(np.max(tot))}
        out[f"{a}_vs_{b}"] = cmp_
    print(json.dumps(out, indent=1))
    return 0


def main(argv: Optional[Sequence[str]] = None) -> int:
    ap = argparse.ArgumentParser(prog="python -m main.luck.validate", description=__doc__.split("\n\n")[0])
    sub = ap.add_subparsers(dest="cmd", required=True)
    r = sub.add_parser("run")
    r.add_argument("--list", required=True, help="a file of capture paths, one per line")
    r.add_argument("--out", required=True)
    r.add_argument("--model", required=True)
    r.add_argument("--mode", choices=("truth", "hidden", "truth2"), default="truth")
    r.add_argument("--sides", default="p1,p2")
    r.add_argument("--n-seeds", type=int, default=32)
    r.add_argument("--redraws", type=int, default=4)
    r.add_argument("--worlds", type=int, default=6)
    r.add_argument("--world-budget", type=float, default=480.0,
                   help="wall seconds for a game's team building (hidden mode); past it the game is covered up to there")
    r.add_argument("--budget", type=float, default=None)
    r.add_argument("--limit", type=int, default=10 ** 9)
    r.add_argument("--shard", default="0/1")
    r.add_argument("--max-seconds", type=float, default=None,
                   help="stop starting games after this long (exit 3 when some are left): one bounded chunk")
    s = sub.add_parser("stats")
    s.add_argument("files", nargs="+")
    a = ap.parse_args(argv)
    return run(a) if a.cmd == "run" else stats(a)


if __name__ == "__main__":
    sys.exit(main())
