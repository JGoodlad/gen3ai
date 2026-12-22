"""search-finals load / parity / offline-search check (agent `search-finals`, 2026-12-22). Scratch tool, not shipped.

Runs with PYTHONPATH = the checkout under test's `src`, inside MAIN's scripts/ops/cpu_lane.sh, CUDA hidden, 1 thread.

  rows    build the two fixed position sets (run at ONE checkout; the engine is E6 at all three)
  parity  per model: the strict load the live player does, then RAW path vs SEARCH-forward path on the positions
  xver    compare the per-model probability dumps of two checkouts
  search  offline `_search` (the live searcher's own, seeded carry) at banked S'-HONEST sample states

No game is played and no game result is opened (records' q / log_pi / pick only).
"""
from __future__ import annotations

import argparse
import glob
import json
import os
import sys
import time
import traceback
from pathlib import Path

for _k in ("OMP_NUM_THREADS", "MKL_NUM_THREADS", "OPENBLAS_NUM_THREADS"):
    os.environ[_k] = "1"
os.environ["CUDA_VISIBLE_DEVICES"] = ""
assert not os.environ.get("GEN3AI_TEST_ALLOW_GPU")

import numpy as np

E6 = "port=f0fe71f6c54757b2/95;env=c0b7c649acfb48d8/130"
SEARCH = "r0s4_honest_inc@10"
CELLS = Path.home() / "gen3ai_archive/sprime_honest_play_2026-11-06/anchor/u/pstar_s/cells"
PANELS = ["heldout72_hpfix", "forum72", "p72"]
GUARD_TOL = 1e-5        # the live searcher's own root guard (search_side._search): a logit gap above this FAILS a game


def _labelled(items):
    out = {}
    for it in items:
        k, _, v = it.partition("=")
        out[k] = v
    return out


def _sha(path):
    import hashlib

    h = hashlib.sha256()
    with open(path, "rb") as f:
        for b in iter(lambda: f.read(1 << 20), b""):
            h.update(b)
    return h.hexdigest()


# ------------------------------------------------------------------------------------------------ rows
def cmd_rows(a):
    import torch

    torch.set_num_threads(1)
    out = Path(a.out)
    out.mkdir(parents=True, exist_ok=True)
    # set A: in-house training self-play positions the trainer's numerics check kept (X76's three run dirs)
    rows, masks, src = [], [], []
    for run in ("rb_x76_swapdose_s7381", "rb_x76_swapdose_s7382", "rb_x76_swapdose_s7383"):
        files = sorted(glob.glob(f"/home/goodlad/dev/gen3ai/models/{run}/behaviour_violation_u*_rows.npz"))[:16]
        for f in files:
            z = np.load(f)
            rows.append(z["scan_obs__observation"].astype(np.float32))
            masks.append(z["scan_obs__action_mask"].astype(np.int8))
            src += [f"{run}/{Path(f).name}#{i}" for i in range(len(z["scan_obs__observation"]))]
    np.savez_compressed(out / "rowsA.npz", rows=np.concatenate(rows), masks=np.concatenate(masks), src=np.array(src))
    print("set A", np.concatenate(rows).shape, flush=True)
    # set B: the live decisions of S'-HONEST's hashed re-score sample, in its REGISTERED order, rows rebuilt from the
    # kept honest logs by the identity guard's own root replay (refused unless it is the live row, byte for byte)
    from agents.battle.core_obs import wrap_row
    from main.value_search import live_identity as LI

    order = LI.sampled(CELLS, PANELS)
    print("sampled records", len(order), flush=True)
    scorer = LI._scorer_for(a.pstar, a.pstar_sha256, E6, SEARCH)
    rows, masks, keys, cells = [], [], [], []
    for e in order[: a.n]:
        _truth, d = scorer.root(e["rec"])
        rows.append(np.array(wrap_row(d["frame"]), dtype=np.float32))
        masks.append(np.asarray(e["rec"]["mask"], dtype=np.int8))
        keys.append(e["key"])
        cells.append(e["cell"])
    scorer.close()
    np.savez_compressed(out / "rowsB.npz", rows=np.stack(rows), masks=np.stack(masks), src=np.array(keys),
                        cells=np.array(cells))
    print("set B", np.stack(rows).shape, flush=True)


# ------------------------------------------------------------------------------------------------ parity
def _masked(lg, m):
    lg = np.where(m.astype(bool), lg.astype(np.float64), -np.inf)
    x = lg - lg.max(axis=1, keepdims=True)
    p = np.exp(x)
    return lg, p / p.sum(axis=1, keepdims=True)


def cmd_parity(a):
    import torch

    torch.set_num_threads(1)
    from main.anchors import core_side as CS
    from main.anchors.session import OurSideState
    from main.policy_spectrum.qhat import check_winprob, logits_and_values

    sets = {Path(p).stem: np.load(p) for p in a.rows}
    doc = {"checkout": a.tag, "torch": torch.__version__, "threads": torch.get_num_threads(), "models": {}}
    out = Path(a.out)
    out.mkdir(parents=True, exist_ok=True)
    for label, zp in _labelled(a.zips).items():
        m = {"zip": zp, "sha256": _sha(zp)}
        doc["models"][label] = m
        state = OurSideState()
        t0 = time.time()
        try:
            model = CS.load_policy(zp, "cpu", "bare", state)          # what sign_gate.GateScorer and the live unit's first try do
            m["bare_load"] = "OK"
        except Exception as exc:                                       # noqa: BLE001 - the refusal IS the answer
            m["bare_load"] = f"REFUSED {type(exc).__name__}: {exc}"
            m["bare_traceback_tail"] = traceback.format_exc().splitlines()[-6:]
            try:
                st2 = OurSideState()
                CS.load_policy(zp, "cpu", "auto", st2)
                m["auto_load"] = f"OK via {st2.model_loader}"
            except Exception as exc2:                                  # noqa: BLE001
                m["auto_load"] = f"REFUSED {type(exc2).__name__}: {exc2}"
            print(label, m["bare_load"][:300], "| auto:", m["auto_load"][:200], flush=True)
            continue
        m["load_s"] = round(time.time() - t0, 1)
        m["model_loader"] = state.model_loader
        m["policy_mode"] = getattr(state, "policy_mode", None) or (CS.policy_mode(model) if hasattr(CS, "policy_mode") else None)
        try:
            m["critic_mode"] = check_winprob(model)
        except Exception as exc:                                       # noqa: BLE001
            m["critic_mode"] = f"REFUSED {type(exc).__name__}: {exc}"
        policy = CS.CorePolicy(model, stochastic=False, temperature=1.0)
        try:
            from main.anchors.search_side import LiveSearcher

            s = LiveSearcher(model, policy, SEARCH, out / f"{label}.devnull.jsonl")
            m["live_searcher"] = {"constructed": True, "search": s.search, "preset": s.preset.as_dict()}
            s.close()
        except Exception as exc:                                       # noqa: BLE001
            m["live_searcher"] = f"REFUSED {type(exc).__name__}: {exc}"
        dump = {}
        for name, z in sets.items():
            rows, masks = z["rows"].astype(np.float32), z["masks"].astype(np.int8)
            n = len(rows)
            # RAW path: CorePolicy.decide's arithmetic, one row at a time, plus decide() itself
            raw = np.zeros((n, 11), dtype=np.float64)
            dec = np.zeros(n, dtype=np.int64)
            with torch.no_grad():
                for i in range(n):
                    obs_t = torch.as_tensor(rows[i][None]).to(model.device)
                    mask_t = torch.as_tensor(masks[i][None]).to(model.device)
                    dist = model.policy.get_distribution({"observation": obs_t, "action_mask": mask_t})
                    raw[i] = (dist.distribution.logits + (mask_t - 1.0) * 1e9).double().numpy()[0]
                    dec[i] = policy.decide(rows[i], masks[i])[1]
            # SEARCH path: the forward LiveSearcher hands the search (qhat.logits_and_values), batch 1 as _search's root
            # call does, and one batch of up to 1024 as the leaf engine does
            b1 = np.concatenate([logits_and_values(model, rows[i:i + 1], masks[i:i + 1].astype(np.uint8), batch=1024)
                                 for i in range(n)])
            bN = logits_and_values(model, rows, masks.astype(np.uint8), batch=1024)
            legal = masks.astype(bool)
            rl, rp = _masked(np.where(legal, raw, 0.0), masks)
            res = {"n": int(n), "n_ge2_legal": int((legal.sum(1) >= 2).sum())}
            srt = np.sort(np.where(legal, rl, -np.inf), axis=1)
            gap = srt[:, -1] - srt[:, -2]
            near = (legal.sum(1) >= 2) & (gap <= GUARD_TOL)
            res["near_tie_top2_excluded"] = int(near.sum())
            res["decide_equals_raw_argmax"] = int((dec == rl.argmax(1)).sum())
            for tag, o in (("search_b1", b1), ("search_b1024", bN)):
                sl, sp = _masked(o[:, :11], masks)
                dl = np.abs(np.where(legal, sl - rl, 0.0))
                dp = np.abs(np.where(legal, sp - rp, 0.0))
                top_s, top_r = sl.argmax(1), rl.argmax(1)
                # the live guard's FAIL condition: the search forward's first action is not the acting argmax AND its
                # logit leads the acting argmax's by more than GUARD_TOL
                lead = sl[np.arange(n), top_s] - sl[np.arange(n), top_r]
                res[tag] = {"max_abs_logit_diff": float(dl.max()), "max_abs_prob_diff": float(dp.max()),
                            "argmax_equal": int((top_s == top_r).sum()),
                            "argmax_equal_excl_near_ties": int(((top_s == top_r) & ~near).sum()),
                            "n_excl_near_ties": int((~near).sum()),
                            "live_guard_would_fail": int(((top_s != top_r) & (lead > GUARD_TOL)).sum())}
                dump[f"{name}__{tag}"] = sp.astype(np.float64)
            res["v_b1_vs_b1024_max_abs"] = float(np.abs(b1[:, 11] - bN[:, 11]).max())
            # sharpness, positions with >= 2 legal actions
            g2 = legal.sum(1) >= 2
            p = rp[g2]
            ent = -(np.where(p > 0, p * np.log(np.where(p > 0, p, 1.0)), 0.0)).sum(1)
            ps = np.sort(p, axis=1)
            lgap = np.log(ps[:, -1]) - np.log(np.maximum(ps[:, -2], 1e-300))
            q = lambda x: [round(float(v), 4) for v in np.quantile(x, [0.1, 0.25, 0.5, 0.75, 0.9])]   # noqa: E731
            res["sharpness"] = {"entropy_nats_mean": round(float(ent.mean()), 4), "entropy_q10_25_50_75_90": q(ent),
                                "top_prob_mean": round(float(ps[:, -1].mean()), 4), "top_prob_q": q(ps[:, -1]),
                                "top_ge_0.99": round(float((ps[:, -1] >= 0.99).mean()), 4),
                                "loggap_top_second_mean": round(float(lgap.mean()), 4), "loggap_q": q(lgap)}
            dump[f"{name}__raw"] = rp
            m[name] = res
            print(label, name, json.dumps(res), flush=True)
        np.savez_compressed(out / f"{label}.probs.npz", **dump)
        del model
    (out / "parity.json").write_text(json.dumps(doc, indent=1, sort_keys=True))


# ------------------------------------------------------------------------------------------------ xver
def cmd_xver(a):
    res = {}
    for f in sorted(Path(a.a).glob("*.probs.npz")):
        g = Path(a.b) / f.name
        if not g.is_file():
            res[f.stem] = "missing in b"
            continue
        za, zb = np.load(f), np.load(g)
        res[f.stem] = {k: {"max_abs_prob_diff": float(np.abs(za[k] - zb[k]).max()),
                           "argmax_equal": int((za[k].argmax(1) == zb[k].argmax(1)).sum()), "n": int(len(za[k]))}
                       for k in za.files if k in zb.files}
    print(json.dumps(res, indent=1, sort_keys=True))
    Path(a.out).write_text(json.dumps(res, indent=1, sort_keys=True))


# ------------------------------------------------------------------------------------------------ search
def cmd_search(a):
    """The live searcher's own `_search` at the first N sampled states, SEEDED carry (the decision's last step only).
    P*: must reproduce the live record (the identity tooth of this harness). A final: its own greedy action anchors."""
    import torch

    torch.set_num_threads(1)
    from agents.battle.core_obs import wrap_row
    from main.value_search import live_identity as LI

    order = LI.sampled(CELLS, PANELS)[: a.n]
    out = Path(a.out)
    out.parent.mkdir(parents=True, exist_ok=True)
    done = set()
    if out.is_file():
        done = {json.loads(l)["key"] for l in open(out)}
    scorer = LI._scorer_for(a.zip, _sha(a.zip), E6, SEARCH)
    fields = LI.compare_fields(SEARCH)
    t_start, cpu0 = time.time(), time.process_time()
    for e in order:
        if e["key"] in done:
            continue
        if time.process_time() - cpu0 > a.budget_cpu_s:
            print("budget reached", flush=True)
            break
        rec = e["rec"]
        row_out = {"key": e["key"], "cell": e["cell"], "panel": e["panel"], "turn": rec.get("turn"),
                   "n_legal": rec.get("n_legal"), "label": a.label}
        try:
            LI._prepare_carry(scorer, rec, "seeded")
            _truth, d = scorer.root(rec)
            row = np.array(wrap_row(d["frame"]), dtype=np.float32)
            mask = np.asarray(rec["mask"], dtype=np.int8)
            argmax = int(scorer.s.policy.decide(row, mask)[1])
            s = scorer.s._search(rec["log"], int(rec["at"]), rec["side"], row, mask, d, rec["key"], argmax)
            keep = {k: s.get(k) for k in ("searched", "why", "played", "deviation", "q", "log_pi", "root_v", "spent",
                                          "cpu_s", "wall_s", "world_cpu_s", "playout_cpu_s")}
            row_out.update(pi_argmax=argmax, search=keep, live_pi_argmax=rec.get("pi_argmax"),
                           live_searched=rec.get("searched"), live_cpu_s=rec.get("cpu_s"),
                           live_playout_cpu_s=rec.get("playout_cpu_s"), live_world_cpu_s=rec.get("world_cpu_s"))
            if a.identity:
                rec2 = dict(rec)
                mism = LI.compare(rec2, {"search": s}, fields) if argmax == int(rec["pi_argmax"]) else \
                    [{"field": "pi_argmax", "live": rec["pi_argmax"], "offline": argmax}]
                row_out["mismatch_fields"] = [x["field"] for x in mism]
            if a.honest_only:
                # the BUILDER's identity across code versions: the fields that do not depend on the network
                hf = tuple(LI.HONEST_FIELDS) + ("searched", "why")
                row_out["honest_mismatch_fields"] = [x["field"] for x in LI.compare(dict(rec), {"search": s}, hf)]
                row_out["honest_fields_compared"] = list(hf)
        except Exception as exc:                                       # noqa: BLE001
            row_out["error"] = f"{type(exc).__name__}: {str(exc)[:500]}"
        with open(out, "a") as f:
            f.write(json.dumps(row_out, sort_keys=True, default=str) + "\n")
    scorer.close()
    print(f"done {a.label}: wall {time.time() - t_start:.0f}s process cpu {time.process_time() - cpu0:.0f}s", flush=True)


def main():
    p = argparse.ArgumentParser()
    sub = p.add_subparsers(dest="cmd", required=True)
    r = sub.add_parser("rows"); r.add_argument("--out", required=True); r.add_argument("--n", type=int, default=512)
    r.add_argument("--pstar", required=True); r.add_argument("--pstar-sha256", required=True)
    q = sub.add_parser("parity"); q.add_argument("--rows", nargs="+", required=True)
    q.add_argument("--zips", nargs="+", required=True); q.add_argument("--out", required=True)
    q.add_argument("--tag", required=True)
    x = sub.add_parser("xver"); x.add_argument("--a", required=True); x.add_argument("--b", required=True)
    x.add_argument("--out", required=True)
    s = sub.add_parser("search"); s.add_argument("--zip", required=True); s.add_argument("--label", required=True)
    s.add_argument("--n", type=int, default=160); s.add_argument("--out", required=True)
    s.add_argument("--budget-cpu-s", type=float, default=900.0); s.add_argument("--identity", action="store_true")
    s.add_argument("--honest-only", action="store_true")
    a = p.parse_args()
    {"rows": cmd_rows, "parity": cmd_parity, "xver": cmd_xver, "search": cmd_search}[a.cmd](a)


if __name__ == "__main__":
    sys.exit(main())
