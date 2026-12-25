"""GROW-1's CPU smoke: the entry every smoke process starts through (PLAIN-1's `smoke_entry.py`, plus a crash save).
Run with the checkout's `src` FIRST on PYTHONPATH: it runs that checkout's trainer module as `__main__` with the
arguments it is given, so a backgrounded argv never carries the trainer script's name (root rule 3).

`GROW1_SMOKE_SIGKILL_AT_UPDATE=K`: at the K-th `train()` call the process SIGKILLs itself before the update runs
(what an out-of-memory kill or a power loss leaves: the restart resumes the last PERIODIC checkpoint).
`GROW1_SMOKE_LEAK_AFTER_UPDATE=K`: the K-th `train()` runs, then the leak guard's stop is raised where the guard
raises it (`CudaMemoryLeakError`): the trainer writes its COMMITTED crash save (`final_model_exception.zip`, named by
`latest.txt`) and exits 6; the restart resumes that save. Unset: nothing is patched.
"""
import os
import runpy
import signal
import sys


def main():
    kill_at = os.environ.get("GROW1_SMOKE_SIGKILL_AT_UPDATE")
    leak_at = os.environ.get("GROW1_SMOKE_LEAK_AFTER_UPDATE")
    if kill_at or leak_at:
        from agents.training.instrumented_ppo.ppo import InstrumentedMaskablePPO as P
        real, calls = P.train, {"n": 0}

        def train(self):
            calls["n"] += 1
            if kill_at and calls["n"] == int(kill_at):
                print(f"[GROW1-SMOKE] injected SIGKILL at update {kill_at}, step {self.num_timesteps}", flush=True)
                os.kill(os.getpid(), signal.SIGKILL)
            out = real(self)
            if leak_at and calls["n"] == int(leak_at):
                from agents.training.learner_lifecycle import CudaMemoryLeakError
                print(f"[GROW1-SMOKE] injected leak stop after update {leak_at}, step {self.num_timesteps}", flush=True)
                raise CudaMemoryLeakError("[LearnerLifecycle] STOP — CUDA MEMORY LEAK: raised by GROW-1's smoke")
            return out

        P.train = train
    sys.argv = ["grow1_smoke_entry", *sys.argv[1:]]
    runpy.run_module("main.train_rl_agent", run_name="__main__", alter_sys=False)


if __name__ == "__main__":
    main()
