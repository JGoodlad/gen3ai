"""COOL: what the PIN'S OWN learning-rate code does with a run's recorded arguments, and what a restart does in
mid-decay. Run by ``lever_guard.py`` (and by hand for ``lr_probe.log``) in a subprocess whose ``PYTHONPATH`` is the
``src`` of a clean checkout of the swap's pin ``9e97cad5``; never imported. CPU only: no model, no env core, no game,
no training step; the only files written are sidecars in a scratch directory under the system temp dir.

stdin: one JSON object ``{"cli_args": <a metadata.json's cli_args>, "fork_step": <the parent's step>,
"optimizer_lr": <the learning rate the parent's optimizer was saved at>}``. stdout: one JSON object.

WHAT IS EXECUTED, AND WHAT IS ONLY READ. The pin builds its learning-rate callback in ``main.train.callbacks``
(``build_callbacks``) and seeds it on a ``--model`` launch in ``main.train.model_build``; both are long functions
that need a live model, so they are not called. This probe (i) checks that the lines of those two functions it
restates are in the pin's files, word for word (``anchors``: a missing anchor is a failure, never a pass), then
(ii) EXECUTES the pin's own classes on a stand-in model: ``agents.training.adaptive_lr_callback`` (the two
controllers) and ``agents.model.snapshot`` (the sidecar writer and reader a restart goes through).

* ``mode``: ``cosine`` when ``cli_args.anneal_lr_start_steps`` is set (the pin's ``annealing_mode``), else
  ``kl_controller``; ``callback``: the class the pin constructs for it.
* ``kl_controller`` (the control's mode): over 60 updates at a KL above the band the pin's controller cuts the rate
  by its factor after each cool-down, down to ``--min-lr``; below the band it raises it. So the controller is alive
  in that mode (``moved_down``, ``moved_up``).
* ``cosine`` (the fork's mode), a start at ``fork_step`` with NO sidecar beside the parent's final (the parents'
  state: ``handoff_from`` says where the cosine's start came from):
  - ``phase_at_start`` (2 = the cosine from the first update), ``handoff_lr`` (the cosine's start);
  - ``lr_at``: the rate the pin installs at eleven steps from the fork step to the target, and ``max_rel_err``
    against ``floor + (handoff - floor) * (1 + cos(pi * x)) / 2``;
  - ``kl_ignored``: the same updates replayed with a KL far above, far below and inside the controller's band
    install the same rates to the last bit, and no update raises the rate (the KL ladder is never reached);
  - ``floors``: the rate at the target is ``--anneal-min-lr`` whatever ``--min-lr`` and ``--max-lr`` are (the
    schedule is replayed with ``--min-lr`` above every rate it installs and with ``--max-lr`` below them);
  - ``restart``: a restart at mid-decay from (a) a checkpoint whose sidecar the pin's writer wrote with the
    callback's ``handoff_lr`` (a periodic, forced or interrupted save), read back by the pin's reader: the rates
    after it equal the uninterrupted run's; (b) a zip with NO sidecar (the pin's ``final_model_exception.zip``; its
    resume-path ``final_model.zip``): the pin takes the optimizer's already-decayed rate as a NEW cosine start, and
    the rates after it are below the registered ones by the factor reported.
"""
import json
import math
import os
import sys
import tempfile

N_UPDATE = 98_304                                    # the lineages' update, in steps
ANCHORS = {
    "main/train/config.py": ["annealing_mode = args.anneal_lr_start_steps is not None"],
    "main/train/callbacks.py": [
        "resumed_handoff_lr: float | None = None",
        "if annealing_mode and args.model and os.path.exists(args.model):",
        "_meta = read_checkpoint_metadata(args.model)",
        "lr_callback = TwoPhaseLRCallback(",
        "anneal_start_steps=args.anneal_lr_start_steps,",
        "anneal_min_lr=args.anneal_min_lr,",
        "handoff_lr=resumed_handoff_lr,",
        "lr_callback = AdaptivePPOCallback(",
        "(lambda: lr_callback.handoff_lr) if isinstance(lr_callback, TwoPhaseLRCallback) else None"],
    "main/train/model_build.py": [
        "if lr_callback.handoff_lr is None:",
        "lr_callback._handoff_lr = model.policy.optimizer.param_groups[0][\"lr\"]",
        "resume_lr = lr_callback._cosine_lr_at(t)",
        # the resume path's crash save: no sidecar, and the default pointer moves latest.txt to it
        "final_path = os.path.join(model_dir, \"final_model_exception\")\n            commit_checkpoint(model, model_dir, final_path)\n            raise"],
    "main/train/run_io.py": ["(pointer or _write_latest_txt)(model_dir, os.path.relpath(final, model_dir))",
                             "handoff_lr = self._handoff_lr_fn() if self._handoff_lr_fn is not None else None"],
    "main/train/lifecycle.py": [
        "record_checkpoint(model_dir, zip_path, lr, epochs, hparams=hparams, handoff_lr=_handoff())"],
}


class _Logger:
    def __init__(self):
        self.name_to_value = {}
        self.recorded = {}

    def record(self, key, value):
        self.recorded.setdefault(key, []).append(value)


class _Model:
    """What the pin's two callbacks read and set on the learner: nothing else is touched by them."""

    def __init__(self, step, lr):
        self.num_timesteps = int(step)
        self.n_epochs = 10
        self.logger = _Logger()
        group = {"lr": float(lr)}
        self.policy = type("P", (), {"optimizer": type("O", (), {"param_groups": [group]})()})()
        self.lr_schedule = lambda _p: float(lr)

    def installed(self):
        return float(self.lr_schedule(1.0))

    def train_like(self):
        """What the pin's ``train()`` does with the schedule before an update: the optimizer takes its value."""
        self.policy.optimizer.param_groups[0]["lr"] = self.installed()


def cosine(t, handoff, floor, start, total):
    x = max(0.0, min(1.0, (t - start) / (total - start)))
    return floor + (handoff - floor) * 0.5 * (1.0 + math.cos(math.pi * x))


def _anchors(src_root):
    missing = []
    for rel, wanted in ANCHORS.items():
        text = open(os.path.join(src_root, rel), encoding="utf-8").read()
        missing += [f"{rel}: {w[:70]!r}" for w in wanted if w not in text]
    return missing


def _build(A, cli, handoff, quiet=0):
    """The pin's ``build_callbacks`` branch (``anchors`` holds its lines)."""
    if cli.get("anneal_lr_start_steps") is not None:
        return A.TwoPhaseLRCallback(initial_lr=cli["lr"], total_steps=cli["steps"],
                                    anneal_start_steps=cli["anneal_lr_start_steps"],
                                    anneal_min_lr=cli["anneal_min_lr"], min_lr=cli["min_lr"], max_lr=cli["max_lr"],
                                    handoff_lr=handoff, verbose=quiet)
    return A.AdaptivePPOCallback(initial_lr=cli["lr"], min_lr=cli["min_lr"], max_lr=cli["max_lr"], verbose=quiet)


def _start(A, cli, step, optimizer_lr, handoff):
    """A ``--model`` start at ``step`` from a zip whose optimizer holds ``optimizer_lr`` and whose sidecar gave
    ``handoff`` (None = no sidecar, or one with no handoff): the pin's resume branch, then ``training_start``."""
    model = _Model(step, optimizer_lr)
    cb = _build(A, cli, handoff)
    cb.init_callback(model)
    source = "the sidecar"
    if isinstance(cb, A.TwoPhaseLRCallback) and cb.phase(step) == 2:
        if cb.handoff_lr is None:                                   # model_build's Phase-2 branch (anchored)
            cb._handoff_lr = model.policy.optimizer.param_groups[0]["lr"]
            source = "the optimizer's saved rate (no handoff in a sidecar)"
        resume_lr = cb._cosine_lr_at(step)
        model.lr_schedule = lambda _p: resume_lr
        cb._current_lr = resume_lr
    else:                                                           # Phase 1 / the pure controller: the saved rate
        saved = model.policy.optimizer.param_groups[0]["lr"]
        cb._current_lr = saved
        model.lr_schedule = lambda _p: saved
        source = "none (not in the cosine phase)"
    cb.on_training_start()
    return model, cb, source


def _run(model, cb, steps, kl):
    """Updates up to each step of ``steps``: the update trains at the installed rate, the rollout ends, the
    callback installs the next rate. Returns the rate installed AFTER each rollout end."""
    out = []
    for t in steps:
        model.train_like()
        model.num_timesteps = int(t)
        model.logger.name_to_value["train/approx_kl"] = kl
        cb._on_rollout_end()
        out.append(model.installed())
    return out


def main():
    from agents.model import snapshot as SN
    from agents.training import adaptive_lr_callback as A

    req = json.load(sys.stdin)
    cli, fork_step, opt_lr = req["cli_args"], int(req["fork_step"]), float(req["optimizer_lr"])
    src_root = os.path.dirname(os.path.dirname(os.path.dirname(os.path.abspath(A.__file__))))
    out = {"anchors_missing": _anchors(src_root), "optimizer_lr": opt_lr, "fork_step": fork_step}
    annealing = cli.get("anneal_lr_start_steps") is not None
    out["mode"] = "cosine" if annealing else "kl_controller"
    out["callback"] = type(_build(A, cli, None)).__name__

    if not annealing:
        steps = [fork_step + N_UPDATE * (i + 1) for i in range(60)]
        m, cb, _ = _start(A, cli, fork_step, opt_lr, None)
        down = _run(m, cb, steps, 0.5)
        m, cb, _ = _start(A, cli, fork_step, opt_lr, None)
        up = _run(m, cb, steps, 1e-5)
        m, cb, _ = _start(A, cli, fork_step, opt_lr, None)
        flat = _run(m, cb, steps, cb.target_kl)
        out["kl_controller"] = {"moved_down": down[-1] < opt_lr, "moved_up": up[-1] > opt_lr,
                                "held_inside_band": set(flat) == {opt_lr}, "lr_after_60_high_kl": down[-1],
                                "lr_after_60_low_kl": up[-1], "band": [cb.target_kl / cb.kl_factor,
                                                                       cb.target_kl * cb.kl_factor],
                                "lr_factor": cb.lr_factor, "cooldown_rollouts": cb.cooldown_rollouts}
        json.dump(out, sys.stdout, sort_keys=True)
        return

    start, total, floor = int(cli["anneal_lr_start_steps"]), int(cli["steps"]), float(cli["anneal_min_lr"])
    steps = list(range(fork_step + N_UPDATE, total, N_UPDATE)) + [total]
    model, cb, source = _start(A, cli, fork_step, opt_lr, None)
    handoff = float(cb.handoff_lr)
    base = _run(model, cb, steps, cb.target_kl)
    want = [cosine(t, handoff, floor, start, total) for t in steps]
    grid = sorted({0, *(round(k * (len(steps) - 1) / 10) for k in range(11))})
    out.update({
        "phase_at_start": cb.phase(fork_step), "frozen": bool(cb.frozen), "handoff_lr": handoff,
        "handoff_from": source, "n_updates": len(steps),
        "lr_at_start": cosine(fork_step, handoff, floor, start, total),
        "lr_at": [[steps[i], base[i]] for i in grid],
        "max_rel_err": max(abs(a - b) / b for a, b in zip(base, want)),
        "lr_at_target": base[-1], "lr_at_half": base[len(base) // 2],
        "lr_annealing_recorded": len(model.logger.recorded.get("train/lr_annealing", [])),
        "monotone_down": all(b <= a for a, b in zip([out["optimizer_lr"], *base], base))})

    same = True
    for kl in (0.5, 1e-5, float("nan")):               # far above the band, far below it, and a reading the
        m2, c2, _ = _start(A, cli, fork_step, opt_lr, None)   # controller would refuse: none of them is read
        same = same and _run(m2, c2, steps, kl) == base
    out["kl_ignored"] = same

    floors = {}
    for name, edit in (("min_lr_above_every_rate", {"min_lr": 2e-4, "lr": 3e-4}),
                       ("max_lr_below_every_rate", {"max_lr": 5e-7, "min_lr": 1e-7, "lr": 3e-7})):
        m3, c3, _ = _start(A, dict(cli, **edit), fork_step, opt_lr, None)
        floors[name] = _run(m3, c3, steps, 0.5) == base
    out["floors"] = floors

    # ---- a restart in mid-decay, through the pin's own sidecar writer and reader
    k = len(steps) // 2
    t_stop, lr_stop = steps[k], base[k]                       # the checkpoint's step; its optimizer's saved rate
    tmp = tempfile.mkdtemp(prefix="cool_lr_probe_")
    good = os.path.join(tmp, "checkpoint_%d_steps.zip" % t_stop)
    open(good, "wb").close()
    SN.write_checkpoint_metadata(good, lr_stop, 10, hparams=None, git_hash="probe", handoff_lr=cb.handoff_lr,
                                 num_timesteps=t_stop)
    h_read = SN.read_checkpoint_metadata(good).get("handoff_lr")
    m4, c4, src4 = _start(A, cli, t_stop, lr_stop, float(h_read) if isinstance(h_read, (int, float)) else None)
    after_good = _run(m4, c4, steps[k + 1:], cb.target_kl)
    bare = os.path.join(tmp, "final_model_exception.zip")
    open(bare, "wb").close()
    h_bare = SN.read_checkpoint_metadata(bare).get("handoff_lr")
    m5, c5, src5 = _start(A, cli, t_stop, lr_stop, float(h_bare) if isinstance(h_bare, (int, float)) else None)
    after_bare = _run(m5, c5, steps[k + 1:], cb.target_kl)
    reg = base[k + 1:]
    q = len(reg) // 2
    out["restart"] = {
        "at_step": t_stop, "optimizer_lr_there": lr_stop,
        "from_a_sidecar_with_handoff": {"handoff_read": h_read, "handoff_from": src4,
                                        "equals_uninterrupted": after_good == reg,
                                        "lr_at_restart": c4._cosine_lr_at(t_stop)},
        "from_a_zip_with_no_sidecar": {"handoff_read": h_bare, "handoff_taken": float(c5.handoff_lr),
                                       "handoff_from": src5, "equals_uninterrupted": after_bare == reg,
                                       "lr_at_restart": c5._cosine_lr_at(t_stop),
                                       "registered_lr_at_restart": cosine(t_stop, handoff, floor, start, total),
                                       "ratio_to_registered_midway": after_bare[q] / reg[q],
                                       "ratio_to_registered_at_restart": c5._cosine_lr_at(t_stop) / lr_stop}}
    for f in os.listdir(tmp):
        os.remove(os.path.join(tmp, f))
    os.rmdir(tmp)
    json.dump(out, sys.stdout, sort_keys=True)


if __name__ == "__main__":
    main()
