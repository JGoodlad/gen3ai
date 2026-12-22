"""COOL's CPU smoke of the cosine at the swap's pin (PREREG §5.2 G9, Amendment 0): the entry every smoke process is
started through. Run with the ``src`` of a checkout of the pin FIRST on ``PYTHONPATH``; it runs the pin's own trainer
(``main.train_rl_agent`` as ``__main__``, the code ``python src/main/train_rl_agent.py`` runs) with the arguments it
is given, unchanged.

Why an entry at all: (1) a backgrounded argv must not carry the trainer script's name (root rule 3: the live-run
watchers key on it); (2) two of the smoke's four runs need the process to DIE at a chosen update, which no flag of
the trainer does. The death is injected around the learner's ``train()`` and nowhere else:

* ``COOL_SMOKE_SIGKILL_AT_UPDATE=K``: at the K-th call of ``train()`` the process sends itself SIGKILL, before the
  update runs. No Python handler runs: what an out-of-memory kill, a power loss or the launcher's SIGKILL leaves.
* ``COOL_SMOKE_RAISE_AT_UPDATE=K``: at the K-th call ``train()`` raises ``RuntimeError`` before the update runs:
  an exception inside ``learn()``, which the pin's own handler in ``main.train.model_build`` then saves and re-raises.

Neither variable set: nothing is patched. The learning-rate callback, the checkpoint writers, the sidecar reader and
the exception handler under test are the pin's files, untouched. ``COOL_SMOKE_ARGV_RECORD=<file>`` appends one line
``<date> <time> child <pid>: <argv>`` in the launch driver's child-argv format.
"""
import datetime
import os
import runpy
import shlex
import signal
import sys


def _inject(kind, at):
    from agents.training.instrumented_ppo.ppo import InstrumentedMaskablePPO as P
    real, calls = P.train, {"n": 0}

    def train(self):
        calls["n"] += 1
        if calls["n"] == at:
            print(f"[COOL-SMOKE] injected {kind} at update call {at}, step {self.num_timesteps}", flush=True)
            if kind == "SIGKILL":
                os.kill(os.getpid(), signal.SIGKILL)
            raise RuntimeError(f"COOL smoke: injected fault at update call {at}")
        return real(self)

    P.train = train


def main():
    rec = os.environ.get("COOL_SMOKE_ARGV_RECORD")
    if rec:
        with open(rec, "a", encoding="utf-8") as f:
            f.write(f"{datetime.datetime.now():%Y-%m-%d %H:%M:%S} child {os.getpid()}: "
                    + " ".join(shlex.quote(a) for a in sys.argv[1:]) + "\n")
    for var, kind in (("COOL_SMOKE_SIGKILL_AT_UPDATE", "SIGKILL"), ("COOL_SMOKE_RAISE_AT_UPDATE", "exception")):
        if os.environ.get(var):
            _inject(kind, int(os.environ[var]))
    sys.argv = ["cool_smoke_entry", *sys.argv[1:]]
    runpy.run_module("main.train_rl_agent", run_name="__main__", alter_sys=False)


if __name__ == "__main__":
    main()
