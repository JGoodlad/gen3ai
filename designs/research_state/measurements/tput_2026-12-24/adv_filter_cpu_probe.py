"""A frozen record, not a tool: ONE filtered and ONE unfiltered update on the K9 learner golden's 64 real rows (CPU,
eager, fp32 trunk), and how far each moved the policy on the rows it trained against the rows it dropped.

    PYTHONPATH=src python designs/research_state/measurements/tput_2026-12-24/adv_filter_cpu_probe.py OUT.json

For each arm the policy's log-probability of the taken action is read on ALL 64 rows before and after the update
(the same eager forward both times) and the per-row estimate (exp(d) - 1) - d, d = logp_after - logp_before (the
estimator `train/approx_kl` uses), is averaged over the kept rows, the dropped rows and all rows. "Kept" is the
filtered arm's selection in both arms, so the unfiltered arm is the control for "those rows move more anyway".

64 rows of a freshly initialised, perturbed network are a SIZING read of the mechanism, never an effect size.
"""
from __future__ import annotations

import json
import os
import sys
from typing import Any, Dict

import numpy as np
import torch

FRACTION = 0.5


def _logp(model: Any, obs: Dict[str, torch.Tensor], actions: torch.Tensor, masks: torch.Tensor) -> np.ndarray:
    with torch.no_grad():
        _v, log_prob, _e, _lp, _m = model.policy.evaluate_actions_functional(obs, actions, masks)
    return log_prob.double().numpy().copy()


def _arm(fraction: float) -> Dict[str, Any]:
    from agents.training import learner_golden as LG
    from agents.training.instrumented_ppo import adv_filter as AF

    model = LG.build_learner(trunk_precision="fp32")
    LG.load_buffer_into(model)
    buf = model.rollout_buffer
    n = buf.buffer_size * buf.n_envs
    model.adv_filter_fraction = fraction
    model.grad_accum_steps = 1                       # both arms: one optimizer step per 16-row micro-batch
    flat = lambda a: torch.as_tensor(np.ascontiguousarray(AF.flat(buf, a)))      # noqa: E731
    obs = {k: flat(v) for k, v in buf.observations.items()}
    actions = flat(buf.actions).long().reshape(-1)
    masks = flat(buf.action_masks).reshape(n, -1)
    raw = AF.flat(buf, buf.advantages).reshape(-1).astype(np.float64)
    ret = AF.flat(buf, buf.returns).reshape(-1).astype(np.float64)
    val = AF.flat(buf, buf.values).reshape(-1).astype(np.float64)
    sel = AF.select(raw, int(model.batch_size), FRACTION)
    kept = np.zeros(n, dtype=bool)
    kept[sel.rows] = True
    before = _logp(model, obs, actions, masks)
    np.random.seed(LG.UPDATE_SEED)
    torch.manual_seed(LG.UPDATE_SEED)
    model.train()
    d = _logp(model, obs, actions, masks) - before
    kl = (np.exp(d) - 1.0) - d
    log = model.logger.name_to_value
    return {"fraction": fraction, "rows": int(n), "kept_rows": int(kept.sum()), "batch_size": int(model.batch_size),
            "n_epochs": int(model.n_epochs), "optimizer_steps": int(model.n_epochs) * (int(kept.sum() if fraction < 1 else n)
                                                                                         // int(model.batch_size)),
            "policy_move_kl": {"kept": float(kl[kept].mean()), "dropped": float(kl[~kept].mean()),
                               "all": float(kl.mean())},
            "logged": {k: float(v) for k, v in log.items()
                       if k in ("train/approx_kl", "train/clip_fraction", "train/value_loss")
                       or k.startswith("adv_filter/")},
            "targets": {"return_mean_kept": float(ret[kept].mean()), "return_mean_all": float(ret.mean()),
                        "value_mean_kept": float(val[kept].mean()), "value_mean_all": float(val.mean()),
                        "abs_adv_mean_kept": float(np.abs(raw[kept]).mean()), "abs_adv_mean_all": float(np.abs(raw).mean())}}


def main() -> int:
    torch.set_num_threads(1)
    out = {"schema": "gen3_adv_filter_cpu_probe_v1", "device": "cpu", "torch": torch.__version__,
           "loadavg": list(os.getloadavg()), "selection_fraction": FRACTION,
           "unfiltered": _arm(1.0), "filtered": _arm(FRACTION),
           "note": "64 golden rows, a perturbed fresh network: a sizing read of the mechanism, not an effect size"}
    text = json.dumps(out, indent=1)
    print(text)
    if len(sys.argv) > 1:
        with open(sys.argv[1], "w") as f:
            f.write(text + "\n")
    return 0


if __name__ == "__main__":
    sys.exit(main())
