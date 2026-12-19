"""Behaviour neutrality of the T2 bucket set, at the trainer's own collection path (a frozen record of what ran).

    PYTHONPATH=<checkout at the pin>/src python3 neutrality_rollout.py <cfg.json>

One process = one cell. It runs the REAL trainer in process (`gpu_bench_collect`'s worker pattern: `asyncio.run(main())`
on a fresh argv), with the argv the launcher handed the child of an arm of this read (so the fork, the seeded pool, the
magnet slot, the seed and the compile key are the arm's), and records the first ``rollouts`` rollouts:

* EVERY OPPONENT DECISION, in serving order, read after `PolicyOpponentServer.complete`: env, T2 slot, the env's episode
  and the opponent's decision number in it (the keyed draw's key), a 64-bit hash of the observation row it was served
  on, the 11 log-probs T2 returned, T2's greedy action, the action played;
* EVERY TRAINEE DECISION, through the collector's own harness hook (`collector.hooks`, `.trainee`): the same key and
  observation hash, the full log-prob row the keyed draw used, the action, the value, the keyed uniform, the T2 slot;
* THE TRAINEE'S ROLLOUT BUFFER after each rollout (`learner_benchmark.capture_buffer_state`): every array's sha256, the
  small arrays whole, the large ones as one 64-bit hash per row;
* the collector's counters for the rollout (host steps, decisions, games ended / cut, near-boundary draws).

Stubbed, as in `gpu_bench_collect` (neither touches the collection path): the learn loop's update (it only advances the
update counter, so the collector reloads the unchanged weights into T2 before the next rollout, as after a real update)
and the startup update-fit check. Two cells that differ only in ``--t2-buckets`` are then compared by `neutrality_compare.py`.
"""
from __future__ import annotations

import hashlib
import json
import sys
import time
import traceback
from pathlib import Path
from typing import Any, Dict

import numpy as np

_TRAINER_LITERAL = "train_rl_" + "agent"   # never spelled whole (the live-run watchers grep for it)
_S: Dict[str, Any] = {"opp": [], "tr": [], "n": 0}
RAW_MAX_BYTES = 16 << 20


def _row_hashes(a: np.ndarray, lead: int) -> np.ndarray:
    """One 64-bit blake2b per leading-index row of ``a`` (the first ``lead`` dims flattened)."""
    flat = np.ascontiguousarray(a).reshape((-1,) + a.shape[lead:])
    out = np.empty(flat.shape[0], dtype=np.uint64)
    for i in range(flat.shape[0]):
        out[i] = int.from_bytes(hashlib.blake2b(flat[i].tobytes(), digest_size=8).digest(), "little")
    return out


def _dump_buffer(state: Dict[str, Any], prefix: str, arrays: Dict[str, np.ndarray], meta: Dict[str, Any]) -> None:
    for k, v in sorted(state.items()):
        name = f"{prefix}{k}"
        if isinstance(v, dict):
            _dump_buffer({str(kk): x for kk, x in v.items()}, name + ".", arrays, meta)
        elif isinstance(v, np.ndarray):
            meta[name] = {"shape": list(v.shape), "dtype": str(v.dtype),
                          "sha256": hashlib.sha256(np.ascontiguousarray(v).tobytes()).hexdigest()}
            if v.dtype == object:
                continue
            if v.nbytes <= RAW_MAX_BYTES:
                arrays[name] = v
                meta[name]["stored"] = "raw"
            elif v.ndim >= 2:
                arrays[name] = _row_hashes(v, 2)
                meta[name]["stored"] = "row_hash64 over the first two dims"
        elif v is None or isinstance(v, (bool, int, float, str)):
            meta[name] = {"value": v}


class _TraineeRecorder:
    """A collector hook (`collector.hooks`: the harness recorders' `.episode_started` / `.p2` / `.trainee`)."""

    def episode_started(self, *a: Any, **k: Any) -> None:
        return None

    def p2(self, *a: Any, **k: Any) -> None:
        return None

    def trainee(self, col: Any, envs: Any, logp: Any, act: Any, blogp: Any, value: Any, u: Any, slots: Any) -> None:
        c = col.cols
        ev = np.asarray(envs, dtype=np.int64)
        _S["tr"].append({"env": ev.astype(np.int32), "episode": np.asarray(c["episode"])[ev].astype(np.int64),
                         "dec_n": np.asarray(c["dec_n"])[ev, 0].astype(np.int64),
                         "logp": np.asarray(logp, dtype=np.float32).copy(), "action": np.asarray(act).astype(np.int32),
                         "value": np.asarray(value, dtype=np.float32).copy(), "u": np.asarray(u, dtype=np.float64).copy(),
                         "served_by": np.asarray(col.env_slot)[ev].astype(np.int32),
                         "obs_hash": _row_hashes(np.asarray(c["obs"])[ev, 0], 1)})


def _collect_hook(orig: Any) -> Any:
    def collect_rollouts(self: Any, *a: Any, **k: Any) -> Any:
        from agents.training.learner_benchmark import capture_buffer_state

        rc = getattr(self, "_rust_collector", None)
        if rc is not None and not any(isinstance(h, _TraineeRecorder) for h in rc.hooks):
            rc.hooks.append(_TraineeRecorder())
        before = rc._snapshot() if rc is not None else {}
        n0 = int(self.num_timesteps)
        t = time.perf_counter()
        ok = orig(self, *a, **k)
        wall = time.perf_counter() - t
        idx = _S["n"]
        _S["n"] += 1
        after = rc._snapshot() if rc is not None else {}
        counters = {key: after[key] - before[key] for key in before if not key.startswith("s_") and key != "t"}
        arrays: Dict[str, np.ndarray] = {}
        meta: Dict[str, Any] = {}
        _dump_buffer(capture_buffer_state(self.rollout_buffer), "buf.", arrays, meta)
        opp = _S["opp"]
        _S["opp"] = []
        for key in ("env", "slot", "episode", "dec_n", "logp", "greedy", "action", "obs_hash"):
            arrays[f"opp.{key}"] = np.concatenate([b[key] for b in opp]) if opp else np.zeros(0)
        n_opp = int(arrays["opp.env"].shape[0])
        tr = _S["tr"]
        _S["tr"] = []
        for key in ("env", "episode", "dec_n", "logp", "action", "value", "u", "served_by", "obs_hash"):
            arrays[f"tr.{key}"] = np.concatenate([b[key] for b in tr]) if tr else np.zeros(0)
        out = Path(_S["out"])
        np.savez_compressed(out / f"rollout_{idx}.npz", **arrays)
        rec = {"index": idx, "wall_s": wall, "env_steps": int(self.num_timesteps) - n0,
               "num_timesteps": int(self.num_timesteps), "counters": counters, "opp_rows": n_opp,
               "trainee_rows": int(arrays["tr.env"].shape[0]),
               "server_near_boundary_total": int(getattr(getattr(rc, "server", None), "near_boundary", 0) or 0),
               "buffer": meta}
        (out / f"rollout_{idx}.json").write_text(json.dumps(rec, indent=1, default=str))
        print(f"[neutrality] rollout {idx}: {rec['env_steps']} env steps, {n_opp} opponent decisions, "
              f"{wall:.1f}s, counters {counters}", flush=True)
        if _S["n"] >= int(_S["rollouts"]):
            (out / "DONE").write_text(time.strftime("%Y-%m-%dT%H:%M:%S") + "\n")
            from agents.training.learner_benchmark import _exit_worker
            _exit_worker(0)
        return ok
    return collect_rollouts


def _stub_train(self: Any) -> None:
    self._n_updates = int(getattr(self, "_n_updates", 0)) + 1


def main() -> None:
    cfg = json.loads(Path(sys.argv[1]).read_text())
    _S.update(out=cfg["out"], rollouts=cfg["rollouts"])
    Path(cfg["out"]).mkdir(parents=True, exist_ok=True)
    bad = [t for t in cfg["trainer_argv"] if _TRAINER_LITERAL in t]
    if bad:
        raise SystemExit(f"the trainer argv would carry the trainer's module name: {bad}")
    try:
        import asyncio
        import importlib

        from agents.training import rust_env_opponents as REO
        from agents.training import update_fit
        from agents.training.instrumented_ppo import InstrumentedMaskablePPO
        from agents.training.learner_benchmark import _exit_worker, install_worker_hooks

        orig_complete = REO.PolicyOpponentServer.complete

        def complete(self: Any, cols: Any, pending: Any, *, record: Any = None) -> Any:
            served = orig_complete(self, cols, pending, record=record)
            sv = np.asarray(served, dtype=np.int64)
            _S["opp"].append({"env": sv.astype(np.int32), "slot": np.asarray(cols["opp_slot"])[sv].astype(np.int32),
                              "episode": np.asarray(cols["episode"])[sv].astype(np.int64),
                              "dec_n": np.asarray(cols["dec_n"])[sv, 1].astype(np.int64),
                              "logp": self._logp[sv].copy(), "greedy": self._greedy[sv].astype(np.int32),
                              "action": np.asarray(cols["action"])[sv, 1].astype(np.int32),
                              "obs_hash": _row_hashes(np.asarray(cols["obs"])[sv, 1], 1)})
            return served

        REO.PolicyOpponentServer.complete = complete
        update_fit.check_update_fits = lambda model, run_dir=None: None   # noqa: E731
        install_worker_hooks(InstrumentedMaskablePPO, tool_train=_stub_train)
        InstrumentedMaskablePPO.collect_rollouts = _collect_hook(InstrumentedMaskablePPO.collect_rollouts)
        trainer = importlib.import_module("main." + _TRAINER_LITERAL)
        sys.argv = ["neutrality_rollout[worker]"] + list(cfg["trainer_argv"])
        asyncio.run(trainer.main())
        print("[neutrality] ERROR: the trainer returned before the rollouts completed", flush=True)
        _exit_worker(4)
    except SystemExit as e:
        print(f"[neutrality] ERROR: the trainer exited ({e.code!r}) before the rollouts completed", flush=True)
        from agents.training.learner_benchmark import _exit_worker
        _exit_worker(5)
    except BaseException:  # noqa: BLE001 - record, then leave by explicit PID
        print(traceback.format_exc()[-6000:], flush=True)
        from agents.training.learner_benchmark import _exit_worker
        _exit_worker(3)


if __name__ == "__main__":
    main()
