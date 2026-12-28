"""BATCH-LONG (DRAFT §6.1): the trainer's HOST memory for one rollout, measured with the pin's own classes. A record.

    PYTHONPATH=<clean checkout of 9e97cad5>/src python host_memory.py --rows 393216 [--cycles 2] [--out x.json]

No network, no env and no card. What runs is the pin's own code at the real sizes: the trainee's observation space
from the parent's recorded arguments (``trainee_spaces``), the arena at the capacity ``RustEnvDecl.capacity`` declares
(``rust_rollout.store.RowStore``), its writer (``write_rows``), the game log, ``fill_complete`` with its provenance
copy, and the learner's ``RolloutBuffer`` through its flatten and one epoch of the staged gather's host takes. The
rows are random bytes-in-place (every page of a row that a real run touches is touched); game lengths are drawn from
the run's logged mean of 43.4 decisions a game. The magnet's column is allocated as ``magnet.fill_column`` returns it.

RSS is read from /proc/self/status, the peak (VmHWM) reset before each stage through /proc/self/clear_refs.
"""
import argparse
import json
import sys
import time
from pathlib import Path
from types import SimpleNamespace

import numpy as np

MODELS = Path("/home/goodlad/dev/gen3ai/models")
PARENT = MODELS / "rb_x74_swapdose_s7371"
G = 1 << 30


def status(key):
    for line in open("/proc/self/status", encoding="utf-8"):
        if line.startswith(key + ":"):
            return int(line.split()[1]) * 1024
    raise SystemExit(f"no {key}")


def reset_peak():
    with open("/proc/self/clear_refs", "w", encoding="utf-8") as f:
        f.write("5")


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--rows", type=int, required=True)
    ap.add_argument("--n-envs", type=int, default=256)
    ap.add_argument("--micro", type=int, default=2048)
    ap.add_argument("--cycles", type=int, default=2)
    ap.add_argument("--out")
    a = ap.parse_args()
    from agents.training.rollout_buffer import RolloutBuffer
    from agents.training.rust_rollout import store as S
    from agents.training.rust_rollout.build import RustEnvDecl, trainee_spaces
    from agents.training.rust_rollout.trigger import ragged_accumulation, trigger_for

    args = SimpleNamespace(**json.loads((PARENT / "metadata.json").read_text())["cli_args"])
    space, act = trainee_spaces(args)
    trig = trigger_for(n_envs=a.n_envs, n_steps=384, micro_batch=a.micro, target=a.rows)
    decl = RustEnvDecl(n_envs=a.n_envs, n_steps=384, micro_batch=a.micro, target=a.rows, device="cpu", backend="eager")
    cap = decl.capacity(trig)
    row_obs = {k: int(np.prod(sp.shape)) * np.dtype(sp.dtype).itemsize for k, sp in space.spaces.items()}
    out = {"schema": "batch_long_host_memory_v1", "rows": a.rows, "n_envs": a.n_envs, "quantum": trig.quantum,
           "ragged_last_group_control_shape": ragged_accumulation(98304, 2048, 32),
           "ragged_last_group_at_128": ragged_accumulation(a.rows, 2048, 128), "arena_rows": cap,
           "obs_bytes_a_row": sum(row_obs.values()), "obs_keys": len(row_obs),
           "largest_key": max(row_obs.items(), key=lambda kv: kv[1]), "stages": []}
    t_prev = [time.perf_counter()]

    def stage(name):
        now = time.perf_counter()
        rec = {"stage": name, "rss_gib": round(status("VmRSS") / G, 3), "peak_gib": round(status("VmHWM") / G, 3),
               "seconds": round(now - t_prev[0], 2)}
        out["stages"].append(rec)
        print(f"{name:44s} RSS {rec['rss_gib']:7.3f} GiB   peak {rec['peak_gib']:7.3f} GiB   {rec['seconds']:7.2f} s",
              flush=True)
        reset_peak()
        t_prev[0] = time.perf_counter()

    reset_peak()
    stage("imports and the observation space")
    base = status("VmRSS")
    st = S.RowStore(space, cap)
    log = S.GameLog(st, a.n_envs, gamma=1.0, gae_lambda=0.8, max_game_rows=decl.resolved_max_game_rows)
    out["arena_declared_gib"] = round(sum(x.nbytes for x in [*st.obs.values(), *(v for v in vars(st).values() if isinstance(v, np.ndarray))]) / G, 3)
    buf = RolloutBuffer(a.rows // a.n_envs, space, act, device="cpu", gae_lambda=0.8, gamma=1.0, n_envs=a.n_envs)
    out["buffer_declared_gib"] = round(sum(x.nbytes for x in [*buf.observations.values(), *(v for v in vars(buf).values() if isinstance(v, np.ndarray))]) / G, 3)
    stage("arena and buffer declared (pages untouched)")
    rng = np.random.default_rng(20261228)
    envs = np.arange(a.n_envs)
    left = rng.integers(1, 87, a.n_envs)
    starts = np.ones(a.n_envs, dtype=np.float32)
    label = [k for k in st.obs if k not in (S.KEY_OBSERVATION, S.KEY_MASK, S.KEY_OPP_CLASS)]
    cols = {"obs": np.ones((a.n_envs, 2, *space.spaces[S.KEY_OBSERVATION].shape), dtype=np.float32),
            "mask": np.ones((a.n_envs, 2, *space.spaces[S.KEY_MASK].shape), dtype=np.float32),
            "episode": np.zeros(a.n_envs, dtype=np.int64), "dec_n": np.ones((a.n_envs, 2), dtype=np.int32)}
    for k in label:
        cols[k] = np.ones((a.n_envs, 2, *space.spaces[k].shape), dtype=space.spaces[k].dtype)
    ones = np.ones(a.n_envs, dtype=np.float32)
    lp_all = np.full((a.n_envs, 11), -2.0, dtype=np.float32)
    for c in range(1, a.cycles + 1):
        while not trig.ready(log.completed_rows):
            slots = st.alloc(a.n_envs)
            S.write_rows(st, slots, cols, envs, label_keys=label, opp_class=np.zeros(a.n_envs), actions=np.zeros(a.n_envs, dtype=np.int64),
                         logp=-ones, values=0.5 * ones, version=np.full(a.n_envs, c, dtype=np.int64), u=0.5 * ones,
                         margin=ones, starts=starts, logp_all=lp_all, served_by=np.zeros(a.n_envs, dtype=np.int32))
            log.add(envs, slots)
            starts[:] = 0.0
            left -= 1
            for e in np.nonzero(left == 0)[0]:
                log.end(int(e), reward=1.0, outcome=1.0, draw=False, forfeit=False, terminated=True, truncated=False,
                        episode=0, opp_class=0)
                left[e], starts[e] = rng.integers(1, 87), 1.0
        out.setdefault("live_rows_at_trigger", []).append(st.live_count)
        stage(f"cycle {c}: collected to the trigger")
        t0 = time.perf_counter()
        rep, versions = S.fill_complete(buf, log, trig.take(), current_version=c)
        out.setdefault("fill_s", []).append(round(time.perf_counter() - t0, 2))
        buf.magnet_logp = np.full((buf.buffer_size, a.n_envs, 11), -2.0, dtype=np.float32)
        stage(f"cycle {c}: filled, with provenance and magnet")
        idx = np.random.permutation(a.rows)
        it = buf.get(a.micro)
        next(it)                                     # the flatten happens here, once an update
        stage(f"cycle {c}: flattened (the first micro-batch)")
        for s in range(0, a.rows, a.micro):          # the staged gather's host takes, one epoch
            sel = idx[s:s + a.micro]
            for arr in buf.observations.values():
                np.take(arr, sel, axis=0)
        stage(f"cycle {c}: one epoch of host gathers")
        assert int((buf.observations[S.KEY_WIN_MASK] == 1.0).sum()) == a.rows, "a row was not labelled"
        del it
    top = max(max(s["peak_gib"], s["rss_gib"]) for s in out["stages"])
    out["base_gib"], out["peak_gib"], out["rollout_gib"] = round(base / G, 3), top, round(top - base / G, 3)
    print(json.dumps({k: v for k, v in out.items() if k != "stages"}))
    if a.out:
        Path(a.out).write_text(json.dumps(out, indent=1) + "\n")
    return 0


if __name__ == "__main__":
    sys.exit(main())
