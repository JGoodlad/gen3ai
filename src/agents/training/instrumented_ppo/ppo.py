"""`InstrumentedMaskablePPO` — the class, and `train()`: the whole FOLD SEQUENCE in ONE module.

⚠️ **The fold sequence is not split, and that is the design.** `train()` is a vendored copy of
upstream `sb3_contrib.MaskablePPO.train` (hash-pinned in the hub) with our terms folded in, and the
ORDER in which those terms are folded is a CONTRACT — see `train()`'s own docstring for the
numbered version. Splitting the sequence across modules would make an ordering that is currently
straight-line source order into something a reader has to reassemble, and the one property that
matters about it (no flag combination reorders these) would stop being visible.

Everything that is NOT the sequence has moved out. The per-term losses live in `value_terms`
and `aux_terms`; the knobs in `hparams`; the noise-scale machinery in `noise_scale`.
Three modules hold the rest of what `train()` used to spell out inline, and each is a mixin whose
methods `train()` calls in place:

    train_setup.py      the pre-loop half — the opponent-intent label alignment, the FOLD FLAGS
                        (`FoldFlags`) and the once-per-call probes (`ProbeSetup`). Both containers
                        are unpacked back into the locals the loop is written against, so the fold
                        body is unchanged by their existence.
    metrics_export.py   the ~400-line `self.logger.record` tail — diagnostics, no gradient. One
                        method per TB prefix group, each taking the accumulators this call filled.
    rollout_probes.py   `collect_rollouts` and the episode-start read — per-ROLLOUT work that is
                        not part of the fold at all.

**A source-level pin that says "in `train()`" should read `train_step_source()`** (below), which is
`train()` plus those delegates. The fold, its setup and its export are one train step; which of the
three a given line sits in is a decomposition detail, and a pin that depends on it breaks on a move
that changed nothing.
"""
import inspect
import time

import numpy as np
import torch as th
from sb3_contrib import MaskablePPO
from stable_baselines3.common.utils import explained_variance

from agents.training.grad_balance import (
    cell_family_metrics,
    edge_family_metrics,
    grad_balance_metrics_fresh,
)
from agents.training.instrumented_ppo.adv_filter import release as _adv_filter_release
from agents.training.instrumented_ppo.aux_terms import AuxTerms
from agents.training.instrumented_ppo.capacity_terms import CapacityTerms
from agents.training.instrumented_ppo.calibration import (   # the MODULE path, never the hub:
    CalibrationAccumulator as _CalibrationAccumulator,        # a submodule importing the package
    as_numpy as _calib_as_numpy,                              # __init__ back closes the import
    contested_mask as _calib_contested_mask,                  # cycle `ppo` sits at the end of
    sigmoid as _calib_sigmoid,                                # (pinned by the hub-contract test).
)
from agents.training.instrumented_ppo.constants import _WIN_CONTESTED_TAU
from agents.training.instrumented_ppo.diagnostics_cadence import micro_retains_graph as _micro_retains_graph
from agents.training.instrumented_ppo.hparams import PpoHyperparameters
from agents.training.instrumented_ppo.loop import OwnedLoop   # gen3_owned_ppo_loop_v1: the loop is ours
from agents.training.instrumented_ppo.learner_gates import (   # K9(b) dispatch + K9(c)
    behaviour_gate_mode,
    check_buffer_finite,
    check_full_micro_batches,
    check_kl_finite,
    check_label_vocab_buffer,
    check_loss_finite,
    check_loss_finite_read,
    clip_grad_norm_checked,
)
from agents.training.instrumented_ppo.metrics_export import TrainMetricsExport
from agents.training.instrumented_ppo.host_reads import HostReadQueue as _HostReadQueue
from agents.training.instrumented_ppo.micro_step import pack as _pack_micro
from agents.training.instrumented_ppo.micro_step import unpack as _unpack_micro
from agents.model.masked_categorical import MaskedPi as _MaskedPi
from agents.training.instrumented_ppo.noise_scale import NoiseScaleDiagnostics
from agents.training.instrumented_ppo.noise_scale_terms import NULL_TAGGER
from agents.training.instrumented_ppo.noise_scale_terms import tag_terms as _tag_terms
from agents.training.instrumented_ppo.phase_hook import current as _current_phase_hook
from agents.training.instrumented_ppo.probe_forward import ProbeForward as _ProbeForward
from agents.training.instrumented_ppo.probe_forward import R1_PROBE_TERMS as _R1_PROBE_TERMS   # noqa: F401
from agents.training.instrumented_ppo.probe_forward import balance_terms as _probe_balance_terms
from agents.training.instrumented_ppo.probe_forward import probe_aux_terms as _probe_aux_terms
from agents.training.instrumented_ppo.probe_forward import select_probe_terms
from agents.training.instrumented_ppo.ridealong_terms import (RideAlongAccumulator,
                                                             RideAlongTerms)
from agents.training.instrumented_ppo.rollout_probes import RolloutProbes
from agents.training.instrumented_ppo.train_setup import TrainSetup
from agents.training.magnet import MagnetError as _MagnetError
from agents.training.magnet import TAG_COEF as _MAGNET_TAG_COEF
from agents.training.magnet import TAG_KL as _MAGNET_TAG_KL
from agents.training.magnet import anneal_weight as _magnet_anneal_weight
from agents.training import online_teacher as _online_teacher
from agents.training.instrumented_ppo.value_terms import ValueTerms
from agents.training.rank_metrics import rank_probe_from_stash
from agents.training.instrumented_ppo.device_batches import install as _devb_install
from agents.training.instrumented_ppo.device_batches import uninstall as _devb_uninstall
from agents.training.instrumented_ppo.device_batches import DEFAULT_MODE as _DEVB_DEFAULT


def train_step_source() -> str:
    """`train()` plus every method it delegates a piece of the train step to, concatenated.

    THE unit a source-level pin should read. Before the setup and the metrics export moved out of
    `train()`, `inspect.getsource(InstrumentedMaskablePPO.train)` WAS the train step, and a dozen
    tests in this tree pin properties of it that way — that a flag is resolved with `is_winprob`,
    that a term is tagged `value` and not `aux`, that the noise-scale fold goes through the shared
    debiased EMA. Those properties are about the train step, not about which of three files a line
    ended up in, so they read this. The fold's own ORDERING pins stay on `train()` itself, where
    straight-line source order is the thing being checked.
    """
    import agents.training.instrumented_ppo.micro_step as _ms
    return "\n".join(inspect.getsource(fn) for fn in (
        InstrumentedMaskablePPO.train,
        _ms.micro_step,                       # K8 region R1: fold steps 1-3a (gen3_learner_micro_step_v1)
        _ms.win_prob_terms,
        TrainSetup._micro_static,
        TrainSetup._align_opp_intent_labels,
        TrainSetup._resolve_fold_flags,
        TrainSetup._train_probe_setup,
        _probe_balance_terms,                 # the grad-balance probe's terms (gen3_probe_own_graph_v1)
        _probe_aux_terms,
        TrainMetricsExport._record_grad_balance_metrics,
        TrainMetricsExport._record_signal_metrics,
        TrainMetricsExport._record_noise_scale_metrics,
        TrainMetricsExport._record_head_metrics,
        TrainMetricsExport._record_capacity_metrics,
        _micro_reader,
        _calibration_reader,
    ))


# ------------------------------------------------------------------ the deferred host reads' callbacks
def _magnet_args(st, rollout_data):
    """R1's optional tenth argument (`gen3_magnet_kl_v1`): the micro-batch's magnet column when `--magnet-kl-coef`
    is on, nothing when it is off. On with no column (a buffer the collector's magnet pass did not fill) is a typed
    error, never a silently unregularised update."""
    if not st.magnet_coef > 0.0:
        return ()
    col = getattr(rollout_data, "magnet_logp", None)
    if col is None:
        raise _MagnetError("--magnet-kl-coef > 0 but the rollout buffer has no magnet column: the collector's fill "
                           "writes it (`agents.training.magnet.fill_column`); this buffer was filled without one")
    return (col,)


def _micro_reader(packed, sink, last, box, *, epoch, approx_kl_divs, deferred):
    """The host side of ONE micro-batch's read (`gen3_batched_host_reads_v1`): route every present metric
    into the per-update lists (``sink``, by group) in the order the inline read did, record the loss value
    (``last``) and the values the fold reads back (``box``) — and, for a DEFERRED read, make the K9(c)
    verdicts the inline fold made right after it: the loss (`check_loss_finite_read`, naming the terms the
    inline check would name) and the approx-KL (appended to its epoch's list, then `check_kl_finite`)."""
    def apply(host):
        rd = _unpack_micro(packed, host)
        vals = dict(rd.values)
        approx_kl = vals.pop("approx_kl/")
        for mk, mv in vals.items():
            grp, _, key = mk.partition("/")
            if grp in ("belief", "aux", "win_prob"):
                sink[grp].setdefault(key, []).append(mv)
            else:
                sink[grp].append(mv)
        last["loss"] = rd.loss
        box.update(present=rd.present, finite=rd.loss_finite, approx_kl=approx_kl)
        if not deferred:
            return
        t, pres = rd.terms, rd.present
        terms = {"policy": t["policy"], "entropy": t["entropy"], "value": t.get("value", 0.0),
                 **select_probe_terms(t, pres)}
        if "magnet" in t:
            terms["magnet"] = t["magnet"]
        if "opp_intent" in t and pres.get("opp_intent", False):
            terms["opp_intent"] = t["opp_intent"]
        check_loss_finite_read(rd.loss_finite, rd.loss, terms, epoch=epoch,
                               micro=len(sink["pg_losses"]) - 1)
        kl = np.float32(approx_kl)
        approx_kl_divs.append(kl)
        check_kl_finite(float(kl), epoch=epoch)
    return apply


def _calibration_reader(logits, target, mask, margin, calib_all, calib_contested):
    """``(flat, apply)`` for `HostReadQueue.push`: epoch 0's four calibration columns as ONE device copy
    (made now — the extractor's stash is replaced by the next forward), folded into the two accumulators
    on the host exactly as the inline read folded them. None when a column is not float32 (the caller
    reads inline)."""
    cols = [logits, target, mask] + ([margin] if margin is not None else [])
    if any(c.dtype != th.float32 for c in cols):
        return None
    sizes = [int(c.numel()) for c in cols]
    flat = th.cat([c.detach().reshape(-1) for c in cols])

    def apply(host):
        o1, o2, o3 = sizes[0], sizes[0] + sizes[1], sizes[0] + sizes[1] + sizes[2]
        cp = _calib_sigmoid(host[:o1])
        cy, ck_mask = host[o1:o2], host[o2:o3]
        calib_all.observe(cp, cy, ck_mask)
        cmar = _calib_contested_mask(host[o3:o3 + sizes[3]] if margin is not None else None,
                                     _WIN_CONTESTED_TAU)
        if cmar is not None and cmar.size == cp.size:
            calib_contested.observe(cp, cy, ck_mask * cmar)
    return flat, apply


def _noise_small_reader(box, accum):
    """The noise scale's small-batch point, `accum² · ‖.grad‖²` after group 0's first micro-batch, set
    when its deferred read lands (`_global_grad_sq` read inline gave the same float32 value)."""
    def apply(host):
        box["v"] = (accum ** 2) * float(host[0])
    return apply


class InstrumentedMaskablePPO(PpoHyperparameters,
                              NoiseScaleDiagnostics,
                              ValueTerms,
                              AuxTerms,
                              CapacityTerms,
                              RideAlongTerms,
                              TrainSetup,
                              TrainMetricsExport,
                              RolloutProbes,
                              OwnedLoop,
                              MaskablePPO):
    """MaskablePPO with `train/clip_fraction_vf` instrumentation added.

    Behaviour-identical to `MaskablePPO` except for the additional TensorBoard
    metric. See module docstring for drift-detection details.

    Rollout collection is the Rust collector's (`RolloutProbes.collect_rollouts`).
    """

    def train(self) -> None:
        """
        Update policy using the currently gathered rollout buffer.

        Vendored from `sb3_contrib.MaskablePPO.train` (hash pinned in
        `_EXPECTED_UPSTREAM_TRAIN_HASH`). The only deltas vs upstream are
        marked with `# +INSTRUMENTATION` comments.

        ------------------------------------------------------------------------------------
        THE FOLD ORDER IS A CONTRACT, and it is STRAIGHT-LINE SOURCE ORDER — in TWO parts
        ------------------------------------------------------------------------------------
        Every `loss = loss + <term>` runs in the order it is written, unconditionally — **no flag
        combination reorders them.** Each term is guarded by its own flag, and a term that is off
        contributes nothing rather than moving anyone else. Since K8 (`gen3_learner_micro_step_v1`)
        the sequence is TWO straight lines read in order: steps 1 to 3a (the PPO loss, the belief
        bank, opponent intent, the win-prob BCE) are the body of `micro_step.micro_step` — ONE
        function, compiled as the declared region R1 under --compile-trainer — and the steps after
        3a are folded below, onto R1's loss, as the DECLARED EAGER TAIL. Each part is checkable by
        reading; `instrumented_ppo_hub_contract_test` pins both orders.

        The sequence, per minibatch (1 to 3a inside R1, `micro_step.micro_step`):

          1. `loss = pg_term + ent_coef * entropy_loss + vf_term`   (the upstream PPO loss;
             `pg_term` is the UNSCALED `policy_loss` tensor at `policy_grad_coef == 1.0` — the default,
             byte-identical to upstream — else `policy_grad_coef * policy_loss` (`--policy-grad-coef`; 0.0 removes
             the policy-gradient term alone — entropy and the
             value term keep their own coefficients))
          2. the BELIEF bank — species/moves aux, opponent-intent (+ the set-valued beta term),
             move belief, spread belief, nature/EV, HP-type, item belief, move-latent
          3. (3a) the WIN-PROB BCE — the last R1 term

        The declared EAGER TAIL after R1 runs NO forward of its own. Its two loss folds, both OFF by
        default and both reading R1's OUTPUTS only, sit right after the R1 call:
        (3b) THE ANNEALED ANCHOR's weight (`gen3_magnet_anneal_v1`, `agents.training.magnet`): with
        `--magnet-anneal-steps` declared, `(w − 1) ·` R1's OWN magnet term is added to R1's loss
        right after the R1 call, so the term's weight is β · w while R1 keeps its declared β. It
        reads R1's output and nothing else; with no anneal (w = 1) nothing is folded and `loss` IS
        R1's loss.
        (3c) THE ONLINE TEACHER (`gen3_online_teacher_v1`, `agents.training.online_teacher`; GROW-1
        stage A): with `--online-teacher`, R1's own policy-gradient, entropy and win-prob (outcome)
        terms are SUBTRACTED from R1's loss (each then carries a cotangent of exactly 0: scored, not
        trained) and c_pi · KL(teacher ‖ student) + c_v · BCE(student win probability, teacher win
        probability) are added, from R1's masked log-probabilities, R1's critic values and the
        buffer's two teacher columns.
        Everything else in the tail (the ride-along heads' update, the capacity probes,
        the rank probe) READS the extractor STASHES that this
        minibatch's `evaluate_actions` forward left behind (`last_win_prob_logits`,
        `last_value_pooled`, …) and writes no `.grad` into the policy. Any future tail fold that
        runs its OWN extractor forward would CLOBBER those stashes, so it must follow every
        stash reader — moving a reader below it does not crash, it silently scores the wrong
        states. `instrumented_ppo_hub_contract_test.py` pins R1's order and that the R1 call
        precedes the tail's readers by reading the source. (The TD-consistency auxiliary and the
        counterfactual block — cf-winprob, cf-evidential, cf-twin, cf-shadow — were the tail's
        own-forward folds; deleted in deletion passes P11c and L4.)

        **THE GRADIENT PROBES RE-RUN R1, and sit where that is safe** (gen3_probe_own_graph_v1,
        `probe_forward.py`): the grad-balance probe and the per-term noise probe take each gradient
        from their OWN forward of the micro-batch, AFTER its `backward()` and BEFORE the optimizer
        step. That is after every stash reader of the micro-batch (the re-run re-stashes equal
        values: same rows, same parameters), after the real graph is gone (so the card never holds
        a retained graph plus a second traversal), and before the parameters move. They fold
        nothing and write no `.grad`.

        The steps AFTER the loop (the grad-accum flush, the noise-scale fold, and the ~260 lines
        of `self.logger.record`) are diagnostics and carry no gradient.

        **CAPACITY TELEMETRY is NOT a fold step, and is placed to make that unarguable.**
        `--capacity-telemetry` (gen3_capacity_telemetry_v1) runs entirely AFTER the optimizer step
        for the minibatch, so it appears nowhere in the sequence above and no `loss = loss + …`
        line belongs to it. Its three probes carry no gradient into the policy by construction —
        the canary owns its own optimizer over its own params on a detached input, the half-batch
        cosine reads gradients with `autograd.grad` (which never writes `.grad`), and the velocity
        probe is `no_grad`. The one thing it needs from inside the fold is a SNAPSHOT of this
        minibatch's `value_pooled`, taken right after `evaluate_actions` for the same reason steps
        2-4 sit where they do: the own-forward folds replace the stash.
        """
        # +INSTRUMENTATION: the wall clock of the WHOLE call, recorded as `train/train_ms`. It is
        # the denominator every "this probe costs X% of the train step" claim in this file needs,
        # and reading it live is the only way that claim can stay true as the fold grows.
        _t_train0 = time.perf_counter()
        # +PHASE HOOK (gen3_learner_phase_hook_v1): BENCHMARK-ONLY segment marks, read ONCE here.
        # None in production, so every `if _ph is not None:` below is the whole cost; see
        # `phase_hook.py` for what each name books. No mark sits inside a compiled region.
        _ph = _current_phase_hook()
        if _ph is not None: _ph("start")
        # Switch to train mode (this affects batch norm / dropout)
        self.policy.set_training_mode(True)
        # Update optimizer learning rate
        self._update_learning_rate(self.policy.optimizer)
        # +OPPONENT INTENT (gen3_opp_intent_v1): row-align the one-ahead intent labels to the
        # predictions ONCE, here, while the [n_steps, n_envs] structure and `episode_starts` still
        # exist — after `get()` shuffles, the adjacency is gone. See `train_setup.py`.
        self._align_opp_intent_labels()
        # +K9(c) FAIL-CLOSED: the buffer's trained quantities (rewards, values, log-probs, advantages,
        # returns, every float label key) are finite, ONCE per update and BEFORE any forward
        # (`learner_gates`).
        check_buffer_finite(self.rollout_buffer)
        # +FULL MICRO-BATCHES (gen3_learner_full_micro_v1): every micro-batch holds `batch_size` rows — a
        # short last one would be weighted as if full by the accumulation below (`learner_gates`).
        check_full_micro_batches(self.rollout_buffer, self.batch_size)
        # +LABEL VOCAB (gen3_label_vocab_raise_v1): every categorical label is inside its head's vocabulary, once
        # per update before any forward (the compiled micro-step cannot raise on data — `learner_gates`).
        check_label_vocab_buffer(self.rollout_buffer, self.policy.features_extractor)
        # +K9(b) / STALENESS (M5 Lane G): before any optimizer step; a no-op unless --behaviour-check.
        # Lane G's pre-loop probe (its own forward, age-bucketed by the rows' policy versions; a buffer
        # with no version record is judged as every row current) — the ONE implementation
        # (`learner_gates.behaviour_gate_mode`; the python core's in-loop variant went with it, U4).
        if behaviour_gate_mode(self) == "probe":
            self._behaviour_probe()
        # +X14 OVERLAP (gen3_overlap_collect_v1): K9(b) on the overlapped rows under their behaviour snapshot, then
        # the decoupled-PPO buffer rewrite — a no-op unless --overlap-collect (`train_setup._overlap_prepare`).
        self._overlap_prepare()
        # +ADVANTAGE FILTER (gen3_adv_filter_v1): choose the rows this update trains on — a no-op unless
        # --adv-filter-fraction < 1 (`train_setup._adv_filter_prepare`, `adv_filter.py`).
        self._adv_filter_prepare()

        # Compute current clip range
        clip_range = self.clip_range(self._current_progress_remaining)  # type: ignore[operator]
        # Optional: clip range for the value function
        if self.clip_range_vf is not None:
            clip_range_vf = self.clip_range_vf(self._current_progress_remaining)  # type: ignore[operator]

        entropy_losses = []
        pg_losses, value_losses = [], []
        clip_fractions = []
        vf_clip_fractions: list[float] = []  # +INSTRUMENTATION
        belief_metrics: dict[str, list[float]] = {}  # +BELIEF: per-minibatch aux diagnostics (dict of lists)
        win_prob_metrics: dict[str, list[float]] = {}  # +WIN-PROB: per-minibatch diagnostics (dict of lists)
        # +WIN-PROB CALIBRATION: reliability-diagram BIN COUNTS over epoch 0, pooled and restricted
        # to material-EVEN decisions. Bin counts rather than per-minibatch ECEs because an ECE is
        # nonlinear in the populations (see `calibration.CalibrationAccumulator`).
        calib_all = _CalibrationAccumulator()
        calib_contested = _CalibrationAccumulator()
        # Shared sink for the per-minibatch aux diagnostics that already carry their OWN full TB
        # key (`opp_intent/*`), so they are recorded verbatim rather than under a prefix.
        aux_metrics: dict[str, list[float]] = {}
        # Compute once: WHICH terms this call folds — and, for the counterfactual family, the one
        # per-rollout buffer poll. Every flag is read by exactly the guard of the term it names,
        # and the reasoning for each sits beside its computation in `train_setup._resolve_fold_flags`.
        # Unpacked back into locals so the EAGER TAIL below reads as it was written; the R1 terms'
        # flags (the belief rows, the fork mask, the policy-gradient coefficient) are read by
        # `_micro_static` instead — the region's static flags.
        _f = self._resolve_fold_flags()
        belief_aux_on, move_belief_on = _f.belief_aux_on, _f.move_belief_on
        move_latent_on = _f.move_latent_on
        critic_winprob, win_prob_on = _f.critic_winprob, _f.win_prob_on
        # +FORK ARM (gen3_fork_v1): the `fork/*` family is recorded ONCE, by the collector's own pass
        # (`rust_rollout/fork.py` `RustForkPass.record`, at the collection's step: these are facts about the
        # COLLECTION, not about this update). `train()` used to record the same stash again, so every key had
        # TWO producers and the later write won silently (`gen3_metric_producer_guard_v1`); it records
        # nothing for the arm now. The stash (`model._fork_metrics`) stays for the benchmark and the tests.
        # +RIDE-ALONG (gen3_ridealong_heads_v1): the detached heads' `ridealong/*` sink.
        ridealong_acc = RideAlongAccumulator()

        continue_training = True

        # The once-per-train() probes and the gradient sampler —
        # `train_setup._train_probe_setup`. Unpacked into the names the fold's `_ntg` seam uses.
        _p = self._train_probe_setup()
        shared_trunk, grad_balance = _p.shared_trunk, _p.grad_balance
        rank_metrics, edge_metrics = _p.rank_metrics, _p.edge_metrics
        cell_metrics, grad_norms, capacity = _p.cell_metrics, _p.grad_norms, _p.capacity
        capacity_metrics = _p.capacity_metrics
        signal_metrics, accum, noise_g_small_sq = _p.signal_metrics, _p.accum, _p.noise_g_small_sq
        noise_g_big_sq, _ns_terms = _p.noise_g_big_sq, _p.ns_terms
        diag = _p.diag   # gen3_diagnostics_cadence_v1: which optional probes run on THIS call
        # +PER-EPOCH (gen3_ppo_per_epoch_diag_v1): one (approx_kl, clip_fraction) pair per epoch the
        # loop actually ran, folded from the SAME per-minibatch numbers the stock tags already average
        # — no extra forward, no extra device sync. An early KL stop leaves fewer than n_epochs rows.
        epoch_approx_kl: list[float] = []
        epoch_clip_fraction: list[float] = []
        # +R1 (gen3_learner_micro_step_v1): the region's static flags, resolved ONCE, and the
        # per-update lists its diagnostics are routed into (by name).
        _micro_st = self._micro_static(_f)
        if getattr(self, "_compiled_micro_step", None) is not None:
            # K8: the compiled R1 runs ONLY at its startup declaration; a lever that moved since is
            # a typed FATAL naming the field (the sentinel's guard dump is the backstop).
            from agents.model.compile_regions import check_r1_declared
            check_r1_declared(self, _micro_st)
        # +MAGNET (gen3_magnet_kl_v1): each micro-batch's KL(π ‖ π_mag); empty (and no tag) with the magnet off
        magnet_kls: list[float] = []
        # +ANNEALED ANCHOR (gen3_magnet_anneal_v1): the anchor's multiplier w for THIS update, read once — a pure
        # function of the env step and the magnet's saved step; exactly 1.0 with no anneal (then nothing is folded)
        _anchor_w = _magnet_anneal_weight(self)
        # +ONLINE TEACHER (gen3_online_teacher_v1): the run's frozen teacher (None = OFF) and this update's meters
        _teacher = _online_teacher.active(self)
        _teacher_meters = _online_teacher.Meters() if _teacher is not None else None
        _ppo_lists = {"pg_losses": pg_losses, "clip_fractions": clip_fractions,
                      "value_losses": value_losses, "entropy_losses": entropy_losses,
                      "vf_clip_fractions": vf_clip_fractions, "magnet_kl": magnet_kls}
        # +HOST READS (gen3_batched_host_reads_v1, T25 item 1): every device->host read the update can
        # DEFER — a micro-batch's metrics and its K9(c) verdicts, epoch 0's calibration rows, the noise
        # scale's small-batch norm — is queued as a device tensor and made in ONE transfer at the next
        # optimizer step, which reads its gradient norm anyway. A micro-batch is read AT ONCE only when
        # something before its backward needs its values (`_read_now` below). Same float32 values, same
        # order, same verdicts: only WHEN the host blocks moves (`host_reads.py`).
        _hr = _HostReadQueue()
        _rd_sink = {"belief": belief_metrics, "aux": aux_metrics, "win_prob": win_prob_metrics,
                    **_ppo_lists}
        _last_read: dict = {}                          # the newest micro-batch's read (`train/loss`)
        _noise_small = {"v": noise_g_small_sq, "taken": noise_g_small_sq is not None}
        if _ph is not None: _ph("setup")
        # +K8 (gen3_device_batches_v1 / gen3_device_batch_mode_v1): how the micro-batches reach the
        # device — `--device-batch` (`device_batches.MODES`: one resident copy of the flattened buffer,
        # or each micro-batch STAGED by a prefetch thread, or sb3's host path); the same permutation
        # draw and bit-identical batches in every mode; removed after the epoch loop.
        _devb = _devb_install(self.rollout_buffer, mode=getattr(self, "device_batch_mode", _DEVB_DEFAULT))
        for epoch in range(self.n_epochs):
            approx_kl_divs = []
            _epoch_cf_start = len(clip_fractions)   # +PER-EPOCH: this epoch's slice of the running list
            # +GRAD-ACCUM: start each accumulation group with a clean grad buffer; count micro-batches.
            self.policy.optimizer.zero_grad()
            micro_in_group = 0
            # Do a complete pass on the rollout buffer
            for rollout_data in self.rollout_buffer.get(self.batch_size):
                if _ph is not None: _ph("batch")
                # +NOISE-SCALE PER-TERM: collect on epoch 0's FIRST accumulation group only — the
                # same window the total's two points are read from, so both readings score the very
                # same data and a disagreement can only be the gradient. NULL elsewhere ⇒ the
                # tagging below (`_tag_terms`) is a pure passthrough and no probe forward is built.
                _ntg = _ns_terms if (epoch == 0 and _ns_terms.micros < accum) else NULL_TAGGER
                # +R1 (gen3_learner_micro_step_v1, M5 Lane K8): `evaluate_actions` AND fold steps 1-3a —
                # the upstream PPO loss, the belief bank's hidden_move site, the opponent-intent fold,
                # the latent and revealed sites, the win-prob BCE — as ONE function
                # (`micro_step.micro_step`), in exactly this source order inside it. Compiled as one
                # `fullgraph=True` region under --compile-trainer (`self._micro_region`), eager
                # otherwise; the steps after 3a below are the DECLARED EAGER TAIL, in contract order.
                # +R1 ROUTE (gen3_r1_graphed_route_v1, `--learner-cudagraphs on`): a micro-step a gradient
                # probe samples takes the un-graphed compiled route (the one the probe's own forwards
                # take), every other one the graphed route — decided HERE, before the call, from the
                # probes' state.
                _retains = _micro_retains_graph(
                    _ntg, grad_balance_pending=bool(shared_trunk and diag.grad_balance and not grad_balance))
                # +MAGNET: the rows' magnet column is R1's tenth argument ONLY with the magnet on — off, the
                # call (and the compiled region's signature) is the nine-argument one.
                _r1_args = (self.policy, rollout_data.observations,
                            rollout_data.actions, rollout_data.action_masks,
                            rollout_data.old_log_prob, rollout_data.old_values,
                            self._micro_advantages(rollout_data), rollout_data.returns,
                            _micro_st, *_magnet_args(_micro_st, rollout_data))
                _mo = self._micro_region(_retains)(*_r1_args)
                actions = (rollout_data.actions.long().flatten() if _micro_st.discrete
                           else rollout_data.actions)
                values = _mo.values
                advantages = _mo.advantages
                loss = _mo.loss
                # +ANNEALED ANCHOR (3b, gen3_magnet_anneal_v1): R1 folded β · KL(π ‖ π_anchor) at its DECLARED β; the
                # anneal's weight is applied here, on R1's own term (no forward, no stash read): the loss carries
                # β · w · KL. w == 1.0 (no anneal, or age 0) folds nothing and `loss` stays R1's own tensor.
                if _anchor_w != 1.0 and "magnet" in _mo.terms:
                    loss = loss + (_anchor_w - 1.0) * _mo.terms["magnet"]
                # +ONLINE TEACHER (3c, gen3_online_teacher_v1): DISTILLATION. R1's policy-gradient, entropy and
                # outcome terms leave the loss (cotangent exactly 0) and the two teacher terms join it, from R1's
                # OUTPUTS (its masked log-probabilities, its critic values). No forward, no stash read or write.
                # Its meters ride the next optimizer step's host read.
                _teacher_terms: dict[str, th.Tensor] = {}
                if _teacher is not None:
                    _tf = _online_teacher.fold(_teacher, _mo, rollout_data)
                    loss, _teacher_terms = _tf.loss, _tf.terms
                    _hr.push(_tf.flat, _teacher_meters.reader(epoch))
                # The ride-along readers' stash, built OUTSIDE the region.
                if _mo.logp is not None:
                    self.policy._last_pi_distribution = _MaskedPi(_mo.logp, _mo.masks_bool)
                # +INSTRUMENTATION: effective rank of the trunk / value_cls / policy / vf reps, ONCE per
                # train() (first minibatch) — read from R1's OWN forward's stashes (K8,
                # gen3_rank_device_v1: no second forward; the spectra on the device, one host read).
                # HERE, before the tail: a tail fold that re-forwards would overwrite the stashes.
                if shared_trunk and diag.rank and not rank_metrics:
                    rank_metrics = rank_probe_from_stash(self.policy.features_extractor)
                # THE micro-batch's diagnostics (every metric + presence + the loss's finiteness and
                # value + every term + the approx-KL) as ONE device tensor, routed into the per-update
                # lists in micro-batch order by `_micro_reader`. +HOST READS: read AT ONCE only when
                # something before this backward needs a value — the KL early stop, the capacity probes,
                # the per-term noise tagger, the grad-balance probe still waiting for its sample — else
                # at the next optimizer step, where `_micro_reader` makes this micro-batch's K9(c) loss
                # and KL verdicts from it, still before that step.
                _read_now = (self.target_kl is not None or capacity is not None
                             or _ntg is not NULL_TAGGER
                             or bool(shared_trunk and diag.grad_balance and not grad_balance))
                _rd_box: dict = {}
                _pk = _pack_micro(_mo)
                _hr.push(_pk.flat, _micro_reader(_pk, _rd_sink, _last_read, _rd_box, epoch=epoch,
                                                 approx_kl_divs=approx_kl_divs, deferred=not _read_now))
                if _read_now:
                    _hr.drain()
                    _mpres, _mfinite, _approx_kl = _rd_box["present"], _rd_box["finite"], _rd_box["approx_kl"]
                else:                  # the deferred read makes the K9(c) verdicts itself
                    _mpres, _mfinite, _approx_kl = {}, True, None
                _tag_terms(_ntg, _mo.terms, _mo.term_groups, _mpres)    # the noise-scale per-term tagger
                _policy_grad_term, _ent_term = _mo.terms["policy"], _mo.terms["entropy"]
                _vf_term = _mo.terms.get("value", 0.0)

                # +CAPACITY: snapshot THIS forward's `value_pooled` before any later forward
                # replaces the stash. Detached in the snapshot itself, so nothing downstream can
                # accidentally hand the canary a live graph.
                cap_features = (
                    self._capacity_snapshot_features(self.policy.features_extractor,
                                                     int(values.shape[0]))
                    if capacity is not None else None)
                if _ph is not None: _ph("forward")
                # +RIDE-ALONG (gen3_ridealong_heads_v1): the DETACHED heads' own step, on THIS
                # forward's stashes. Every input is stop-grad and the heads have their own optimizer;
                # their grads are back to None when it returns, so nothing below — the tail, the clip,
                # the probes — can see them. A no-op (one attribute read) when the policy has no heads.
                self._ridealong_update(rollout_data, values, actions, epoch, ridealong_acc)
                if _ph is not None: _ph("ridealong")

                # (The in-training SCAFFOLDING GAUGE — a paired (V, win-prob logit) rank read here — was
                # RETIRED in P11d: under the win-prob critic V IS sigmoid(logit), a tautology. The offline
                # `python -m main.scaffolding_gauge` still reads old shaped runs' traces.)

                # +WIN-PROB CALIBRATION (gen3_winprob_calibration_export_v1): the reliability half
                # of the head's diagnostics. Brier is a PROPER score and decomposes as
                # reliability − resolution + uncertainty, so it can stay flat while calibration
                # drifts; ECE/MCE/the per-bin gaps isolate the reliability term. Accumulated in BIN
                # COUNTS across the minibatches of EPOCH 0 (an ECE is nonlinear in the bin
                # populations — the mean of per-minibatch ECEs is not the pooled ECE) and folded
                # once at the end. Read-only: detached, no gradient, no RNG. +HOST READS: the four
                # columns ride the next optimizer step's transfer (`_calibration_reader`).
                if win_prob_on and epoch == 0:
                    _cz = getattr(self.policy.features_extractor, "last_win_prob_logits", None)
                    _ct = rollout_data.observations.get("win_target")
                    _cm = rollout_data.observations.get("win_mask")
                    if _cz is not None and _ct is not None and _cm is not None:
                        _cmg = rollout_data.observations.get("win_margin")
                        _calib_q = _calibration_reader(_cz, _ct, _cm, _cmg, calib_all, calib_contested)
                        if _calib_q is not None:
                            _hr.push(*_calib_q)
                        else:          # a non-float32 column: the inline read, unchanged
                            _cp = _calib_sigmoid(_calib_as_numpy(_cz).reshape(-1))
                            _cy = _calib_as_numpy(_ct).reshape(-1)
                            _ck_mask = _calib_as_numpy(_cm).reshape(-1)
                            calib_all.observe(_cp, _cy, _ck_mask)
                            _cmar = _calib_contested_mask(_calib_as_numpy(_cmg), _WIN_CONTESTED_TAU)
                            if _cmar is not None and _cmar.size == _cp.size:
                                calib_contested.observe(_cp, _cy, _ck_mask * _cmar)

                # Per-term auxiliary pull on the shared trunk, for the grad-balance probe — EVERY
                # active scaffold competes with policy/value there, so each is broken out INDIVIDUALLY
                # (not lumped into one "belief" norm) and the probe puts them on one common denominator
                # so policy/value/each-aux are mutually comparable + sum to ~1 (grad_balance.py). Only
                # the terms set this minibatch are included (a belief term is None on a zero-believed
                # minibatch; win_prob None when its head is off).
                # R1's terms (gen3_learner_micro_step_v1), in the inline fold's registration order —
                # a term is registered exactly when the inline fold had one (`present`) — then the
                # opponent-intent term, the fight detector (`probe_forward.probe_aux_terms`).
                aux_probe_terms: dict[str, th.Tensor] = _probe_aux_terms(_mo.terms, _mpres)
                win_prob_term = aux_probe_terms.get("win_prob")
                aux_on = belief_aux_on or move_belief_on or move_latent_on
                # The belief terms only materialize on a minibatch with scored (believed = HIDDEN) slots;
                # wait for one so their shares aren't silently dropped from the single per-train() sample.
                # spread_belief scores on REVEALED slots (near-always present) so it does NOT gate this —
                # it rides whichever minibatch the probe samples (incl. the first, for a spread-only run).
                belief_present = any(
                    k in aux_probe_terms for k in ("species_belief", "move_belief", "move_latent")
                )
                # +K9(c) FAIL-CLOSED: the assembled loss must be finite before anything reads its graph
                # (the backward) or re-runs its forward (the probes after it). A NaN/Inf is a typed FATAL
                # naming the term(s), never a skipped step (`learner_gates.check_loss_finite`).
                # R1's finiteness rode the micro-batch's one host read; the full check (its own read)
                # runs only when the eager tail folded something onto the region's loss, or to NAME
                # the non-finite term(s) on a failure.
                if loss is not _mo.loss or not _mfinite:
                    check_loss_finite(loss, {"policy": _policy_grad_term, "entropy": _ent_term,
                                             "value": _vf_term, **aux_probe_terms,
                                             **{k: v for k, v in _mo.terms.items() if k == "magnet"},
                                             **_teacher_terms},
                                      epoch=epoch, micro=len(pg_losses) - 1)
                if _ph is not None: _ph("loss")

                # +INSTRUMENTATION: is THIS the micro-batch the shared-trunk gradient balance samples?
                # Once per train(). When an aux is ON, wait for a minibatch that actually HAS scored slots
                # (belief_present) so the per-aux shares aren't silently dropped for the call; when off,
                # the first minibatch. Skipped when the extractor exposes no shared-trunk params (a
                # non-Gen3 policy). The probe itself runs after this micro-batch's backward (below).
                _gb_due = bool(shared_trunk and diag.grad_balance and not grad_balance
                               and (not aux_on or belief_present)
                               and (not win_prob_on or win_prob_term is not None))   # grad/win_prob_share

                # Calculate approximate form of reverse KL Divergence for early stopping
                # see issue #417: https://github.com/DLR-RM/stable-baselines3/issues/417
                # and discussion in PR #419: https://github.com/DLR-RM/stable-baselines3/pull/419
                # and Schulman blog: http://joschu.net/blog/kl-approx.html
                # (computed inside R1; read with the micro-batch's one host read — a float32 scalar,
                # as sb3's `.cpu().numpy()` produced, so `np.mean` folds it in float32 exactly as before)
                # +HOST READS: a DEFERRED read appends it and makes the K9(c) check in `_micro_reader`,
                # at the next optimizer step — there is no early stop to decide (`target_kl` is None).
                if _read_now:
                    approx_kl_div = np.float32(_approx_kl)
                    approx_kl_divs.append(approx_kl_div)
                    # +K9(c): a NaN/Inf KL can ride a FINITE loss (an overflowed ratio on a positive-
                    # advantage row takes the clipped branch) and would pin the KL->LR controller's EMA
                    # forever; the host read above is the micro-batch's own, so the check is free.
                    check_kl_finite(float(approx_kl_div), epoch=epoch)

                if (_read_now and self.target_kl is not None
                        and approx_kl_div > 1.5 * self.target_kl):
                    continue_training = False
                    if self.verbose >= 1:
                        print(f"Early stopping at step {epoch} due to reaching max kl: {approx_kl_div:.2f}")
                    # +GRAD-ACCUM: discard the partial accumulation group — a true (batch_size·accum)
                    # batch checks KL over the whole effective batch and would discard it as one unit,
                    # mirroring stock's discard-the-current-minibatch on a KL trip.
                    self.policy.optimizer.zero_grad()
                    micro_in_group = 0
                    break
                if _ph is not None: _ph("kl")

                # Optimization step. +GRAD-ACCUM: accumulate the 1/accum-scaled gradient (accum
                # micro-batches of size batch_size sum to the exact (batch_size·accum) gradient) and
                # step only when the group is full. accum==1 ⇒ one step per minibatch (upstream).
                (loss / accum).backward()
                micro_in_group += 1
                if _ph is not None: _ph("backward")
                # +INSTRUMENTATION: per-edge-family liveness, sampled ONCE per train() and read
                # HERE because it wants `.grad` populated but not yet cleared by the optimizer
                # step. Parameters only — no forward touched, so the hot path pays nothing.
                if diag.liveness and not edge_metrics:
                    edge_metrics = edge_family_metrics(self.policy.features_extractor)
                # +INSTRUMENTATION: the same read for the zero-init POINTER CELLS (the move-resolution
                # family's projections, `grad_balance.CELL_FAMILIES`). Same window, same reason: a cell
                # that never comes off its zero init is invisible without it.
                if diag.liveness and not cell_metrics:
                    cell_metrics = cell_family_metrics(self.policy.features_extractor)
                if _ph is not None: _ph("probes")
                # +NOISE-SCALE: after the FIRST micro-batch of group 0 (epoch 0), .grad holds exactly
                # g_1/accum (this micro's gradient, scaled) → ‖g_1‖² = accum²·‖.grad‖². The single
                # micro-batch (B=batch_size) sample for the noise-scale estimate.
                # +HOST READS: the norm stays on the device and rides the group's step transfer.
                if accum >= 2 and epoch == 0 and micro_in_group == 1 and not _noise_small["taken"]:
                    _noise_small["taken"] = True
                    _ns_sq = self._global_grad_sq_t(self.policy.parameters())
                    if _ns_sq is None or _ns_sq.dtype != th.float32:
                        _noise_small["v"] = (accum ** 2) * (float(_ns_sq) if _ns_sq is not None else 0.0)
                    else:
                        _hr.push(_ns_sq.reshape(1), _noise_small_reader(_noise_small, accum))
                if _ph is not None: _ph("noise_base")
                # +PROBES' OWN GRAPH (gen3_probe_own_graph_v1, `probe_forward.py`): the two per-term
                # gradient probes run HERE — after this micro-batch's backward (its graph is gone, so
                # the card holds one forward's graph at a time, never a retained one plus a second
                # traversal) and before the optimizer step (the parameters are still the ones the
                # forward above read). Each gradient comes from its OWN re-run of R1 on these rows;
                # `autograd.grad` writes no `.grad`, so the accumulation above is untouched. A probe
                # that raises — out of memory included — is NOT caught: the startup fit check ran this
                # very path (`update_fit.dry_update`), so it fits or the run never started.
                _probe_fw = (_ProbeForward(self._micro_region(True), _r1_args, _mpres,
                                           ent_coef=self.ent_coef, vf_coef=self.vf_coef,
                                           critic_winprob=critic_winprob)
                             if (_gb_due or _ntg is not NULL_TAGGER) else None)
                # +INSTRUMENTATION: the shared-trunk gradient balance, each ACTIVE scaffold broken out
                # on the trunk (species/move/move-latent belief + win-prob, ≈0 under read_only; none →
                # RL heads only), the terms AS FOLDED (`probe_forward.balance_terms`).
                if _gb_due:
                    grad_balance = grad_balance_metrics_fresh(_probe_fw.balance_terms, shared_trunk)
                if _ph is not None: _ph("probes")
                # +NOISE-SCALE PER-TERM: this micro-batch's per-group gradients.
                if _ntg is not NULL_TAGGER:
                    _ntg.flush_micro(_probe_fw.grouped_terms)
                if _ph is not None: _ph("noise_probe")
                if micro_in_group == accum:
                    # +INSTRUMENTATION: pre-clip total grad norm (per step). +K9(c): a NaN/Inf norm is a
                    # typed FATAL BEFORE the in-place clip and the optimizer step (`learner_gates`).
                    # +HOST READS: the norm is read in the SAME transfer as everything this group
                    # deferred, whose K9(c) verdicts are made first (`learner_gates`).
                    grad_norm = clip_grad_norm_checked(self.policy, self.max_grad_norm, epoch=epoch,
                                                       reads=_hr)
                    grad_norms.append(grad_norm)
                    # +NOISE-SCALE: the accumulated group gradient (B=batch_size·accum) — pre-clip norm
                    # from clip_grad_norm_. Captured on group 0 (same data as the micro-batch above).
                    if accum >= 2 and epoch == 0 and noise_g_big_sq is None:
                        noise_g_big_sq = grad_norm * grad_norm
                    self.policy.optimizer.step()
                    self.policy.optimizer.zero_grad()
                    micro_in_group = 0
                if _ph is not None: _ph("optim")

                # +CAPACITY TELEMETRY: LAST in the minibatch body, deliberately — after the loss
                # fold, after `loss.backward()`, after the optimizer step. Nothing it does can
                # reach `loss` or `.grad` from here, which is the point: the placement is the
                # proof. It costs one `if` per minibatch when the flag is off.
                if capacity is not None:
                    self._capacity_observe(capacity, rollout_data, actions, advantages,
                                           shared_trunk, clip_range, cap_features)
                if _ph is not None: _ph("capacity")

            # +GRAD-ACCUM: flush a trailing partial group (#minibatches not divisible by accum — the live
            # 98,304 / 65,536 shape's half step). Rescale its accumulated grad from 1/accum to
            # 1/micro_in_group so the short group's step is the mean over ITS rows. EXACT: every
            # micro-batch is full (`check_full_micro_batches` above, gen3_learner_full_micro_v1), so the
            # group is micro_in_group equal-size micro-batches (instrumented_ppo_test
            # .test_grad_accum_matches_full_batch). A SUBSET-normalised aux / belief term is still a mean
            # of per-micro means inside a group (F-LG-12; measured immaterial at the live shape, |bias| <= 1e-5:
            # designs/training/step_size_and_batch.md "Subset-normalised terms under accumulation").
            if micro_in_group > 0:
                if micro_in_group < accum:
                    _rescale = accum / micro_in_group
                    for _p in self.policy.parameters():
                        if _p.grad is not None:
                            _p.grad.mul_(_rescale)
                grad_norms.append(clip_grad_norm_checked(self.policy, self.max_grad_norm, epoch=epoch,
                                                         reads=_hr))
                self.policy.optimizer.step()
                self.policy.optimizer.zero_grad()
                micro_in_group = 0
            # +HOST READS: nothing is left pending at an epoch's end (every micro-batch joined a step,
            # or was read at once); the drain is free then, and keeps the per-epoch slices honest.
            _hr.drain()

            # +PER-EPOCH: close this epoch's pair. Placed AFTER the minibatch loop so a KL early stop
            # (which `break`s out of it) still records the partial epoch, tripping minibatch included.
            if approx_kl_divs:
                epoch_approx_kl.append(float(np.mean(approx_kl_divs)))
            if len(clip_fractions) > _epoch_cf_start:
                epoch_clip_fraction.append(float(np.mean(clip_fractions[_epoch_cf_start:])))

            self._n_updates += 1
            if _ph is not None: _ph("epoch_end")
            if not continue_training:
                break
        if _devb is not None and _devb.nbytes:   # gen3_cuda_ledger_v1: the update's device copy
            self.logger.record("lifecycle/device_batch_mib", _devb.nbytes / (1 << 20))
        _devb_uninstall(self.rollout_buffer)   # +K8: the device copy is the update's, not the run's
        _adv_filter_release(self)              # +ADVANTAGE FILTER: so is the row selection (a no-op when off)
        _hr.drain()                            # +HOST READS: nothing pending (a KL early stop's break)
        noise_g_small_sq = _noise_small["v"]

        # +CAPACITY TELEMETRY: the once-per-train() half — fold the per-minibatch canary/cosine
        # samples and (on cadence) run the frozen probe batch through the extractor for the
        # feature-velocity read. Outside the epoch loop, no gradient, `{}` when the flag is off.
        if capacity is not None:
            capacity_metrics = self._capacity_finish(capacity)

        explained_var = explained_variance(self.rollout_buffer.values.flatten(), self.rollout_buffer.returns.flatten())

        # Logs
        self.logger.record("train/entropy_loss", np.mean(entropy_losses))
        self.logger.record("train/policy_gradient_loss", np.mean(pg_losses))
        self.logger.record("train/value_loss", np.mean(value_losses))
        self.logger.record("train/approx_kl", np.mean(approx_kl_divs))
        self.logger.record("train/clip_fraction", np.mean(clip_fractions))
        if magnet_kls:                  # +MAGNET: the update's mean KL(π ‖ π_mag) (every epoch's micro-batches)
            self.logger.record(_MAGNET_TAG_KL, float(np.mean(magnet_kls)))
            if int(getattr(self, "magnet_anneal_steps", 0) or 0) > 0:   # +ANNEALED ANCHOR: the weight in force, β · w
                self.logger.record(_MAGNET_TAG_COEF, float(_micro_st.magnet_coef) * float(_anchor_w))
        if _teacher_meters is not None:  # +ONLINE TEACHER: the update's `teacher/*` meters (held-out = the first pass)
            _teacher_meters.record(self.logger)
        # +PER-EPOCH (gen3_ppo_per_epoch_diag_v1): `train/approx_kl` above is the LAST epoch's mean
        # (stock SB3 resets its list per epoch) while `train/clip_fraction` pools EVERY epoch — the
        # per-epoch series is what shows how the policy drifts across the n_epochs passes.
        for _k, _kl in enumerate(epoch_approx_kl):
            self.logger.record(f"train/approx_kl_epoch_{_k}", _kl)
        for _k, _cf in enumerate(epoch_clip_fraction):
            self.logger.record(f"train/clip_fraction_epoch_{_k}", _cf)
        # +HOST READS: the last micro-batch's loss, from its read (the float32 value `loss.item()` gave)
        self.logger.record("train/loss", (_last_read["loss"] if ("loss" in _last_read and loss is _mo.loss)
                                          else loss.item()))
        self.logger.record("train/explained_variance", explained_var)
        self.logger.record("train/n_updates", self._n_updates, exclude="tensorboard")
        self.logger.record("train/clip_range", clip_range)
        if self.clip_range_vf is not None:
            self.logger.record("train/clip_range_vf", clip_range_vf)
            # +INSTRUMENTATION: average fraction of value updates that hit the clip bound
            if vf_clip_fractions:
                self.logger.record("train/clip_fraction_vf", float(np.mean(vf_clip_fractions)))

        self._record_grad_balance_metrics(grad_balance, rank_metrics, edge_metrics, cell_metrics,
                                          grad_norms)
        self._record_signal_metrics(signal_metrics)
        self._record_noise_scale_metrics(accum, noise_g_small_sq, noise_g_big_sq, _ns_terms)
        self._record_head_metrics(belief_metrics, win_prob_metrics, calib_all, calib_contested,
                                  critic_winprob, win_prob_on, grad_balance)
        self._record_capacity_metrics(capacity_metrics, aux_metrics)
        self._record_ridealong_metrics(ridealong_acc)
        # +INSTRUMENTATION: LAST line of train(), so it bounds the whole call — the honest
        # denominator for `train/noise_per_term_ms` and for every other probe's cost claim.
        if _ph is not None: _ph("logging")
        self.logger.record("train/train_ms", 1000.0 * (time.perf_counter() - _t_train0))
