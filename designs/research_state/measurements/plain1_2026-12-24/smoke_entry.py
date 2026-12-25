"""PLAIN-1's CPU smoke: the entry every smoke process starts through (COOL's `smoke_entry.py`, reduced). Run with the
`src` of the pin's checkout FIRST on PYTHONPATH: it runs the pin's own trainer module as `__main__` with the arguments
it is given, so a backgrounded argv never carries the trainer script's name (root rule 3).

`PLAIN1_SMOKE_SIGKILL_AT_UPDATE=K`: at the K-th `train()` call the process SIGKILLs itself before the update runs, which
is what an out-of-memory kill or a power loss leaves. Unset: nothing is patched.
"""
import os
import runpy
import signal
import sys


def main():
    at = os.environ.get("PLAIN1_SMOKE_SIGKILL_AT_UPDATE")
    if at:
        from agents.training.instrumented_ppo.ppo import InstrumentedMaskablePPO as P
        real, calls = P.train, {"n": 0}

        def train(self):
            calls["n"] += 1
            if calls["n"] == int(at):
                print(f"[PLAIN1-SMOKE] injected SIGKILL at update {at}, step {self.num_timesteps}", flush=True)
                os.kill(os.getpid(), signal.SIGKILL)
            return real(self)

        P.train = train
    sys.argv = ["plain1_smoke_entry", *sys.argv[1:]]
    runpy.run_module("main.train_rl_agent", run_name="__main__", alter_sys=False)


if __name__ == "__main__":
    main()
