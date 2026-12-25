"""What the add-on asks the network for, as ONE module with a fixed list of tensor outputs.

The panel reads the same stashes the prober's ``/game`` panels read (``main.prober.model_capture``), but as plain
output tensors: so the box (PyTorch) and the browser (the same module exported to ONNX) hand the extension the same
named arrays, and one decoder in the extension (``extension/decode.js``) turns them into words. The arrays are the
network's own numbers; every rule that names or orders them lives in the decoder, which is held equal to the prober's
own views by ``decode_oracle_test.py``.

Shapes are for one row (the batch axis is dropped by :func:`run_row`). ``S`` = the species axis, ``M`` = the move
axis, ``I`` = the item axis, ``K`` = the move seats, ``F`` = K + 8 flat opponent-action candidates.
"""
from __future__ import annotations

from typing import Any, Dict, List, Tuple

import numpy as np
import torch

#: (name, kind) of every output, in order. ``f`` = float32, ``i`` = integer / bool (exported as int32).
OUTPUTS: Tuple[Tuple[str, str], ...] = (
    ("logp", "f"),            # [11] masked, normalised log-probabilities of our actions
    ("win_prob", "f"),        # [1]  the win-probability head (= the critic)
    ("intent_p", "f"),        # [F]  softmax of the flat opponent pointer over its live candidates
    ("intent_live", "i"),     # [F]
    ("intent_cand", "i"),     # [F]  move nums on the K seats, species nums on the slots, 0 on the two OTHERs
    ("species_pi", "f"),      # [S]  P(species s is one of their unrevealed mons); sums to the hidden count
    ("slot_is_hyp", "i"),     # [6]  the opponent slot is unrevealed and holds a hypothesis
    ("slot_species", "i"),    # [6]  that hypothesis's species num (0 on a revealed slot)
    ("slot_pi", "f"),         # [6]  its presence
    ("other_mass", "f"),      # [1]  presence mass outside the hypotheses
    ("seat_nums", "i"),       # [K]  their active's move seats
    ("seat_live", "i"),       # [K]
    ("seat_revealed", "i"),   # [K]
    ("move_p", "f"),          # [6, M]  P(move m is in the set of the mon in slot j)
    ("item_p", "f"),          # [6, I]  softmax over held items
    ("nature_p", "f"),        # [6, N]  softmax over natures
    ("spread", "f"),          # [6, 5]  believed level-100 atk, def, spa, spd, spe
)


class ReadoutError(ValueError):
    """The checkpoint does not build a head the panel shows (named, never replaced by zeros)."""


class AssistReadout(torch.nn.Module):
    """``(observation [B, D], action_mask [B, 11]) -> OUTPUTS`` for one loaded policy."""

    def __init__(self, policy: Any) -> None:
        super().__init__()
        self.policy = policy

    def forward(self, observation: torch.Tensor, action_mask: torch.Tensor) -> Tuple[torch.Tensor, ...]:
        pol = self.policy
        pi_features, _ = pol.extract_features({"observation": observation, "action_mask": action_mask})
        logits = pol._pointer_logits(pol.mlp_extractor.forward_actor(pi_features))
        masked = logits + (action_mask - 1.0) * 1e9
        fe = pol.features_extractor
        flat, fi, hs = fe.last_flat_intent_logits, fe.last_flat_intent, fe.last_hypothesis
        live = fi.live
        intent = torch.softmax(torch.where(live, flat, torch.full_like(flat, -1e9)), dim=-1) * live
        mv = hs.moves
        out: Dict[str, torch.Tensor] = {
            "logp": torch.log_softmax(masked, dim=-1),
            "win_prob": torch.sigmoid(fe.last_win_prob_logits).reshape(-1, 1),
            "intent_p": intent, "intent_live": live, "intent_cand": fi.cand_ids,
            "species_pi": hs.species.pi, "slot_is_hyp": hs.slot_is_hypothesis, "slot_species": hs.slot_species,
            "slot_pi": hs.slot_pi, "other_mass": hs.other_mass.reshape(-1, 1),
            "seat_nums": mv.seat_nums, "seat_live": mv.seat_live, "seat_revealed": mv.seat_revealed,
            "move_p": torch.sigmoid(fe.last_move_belief_logits),
            "item_p": torch.softmax(fe.last_item_logits, dim=-1),
            "nature_p": torch.softmax(fe.last_spread_nature_logits, dim=-1),
            "spread": fe.last_spread_belief,
        }
        return tuple(out[n].to(torch.float32 if k == "f" else torch.int32) for n, k in OUTPUTS)


def build_readout(policy: Any) -> AssistReadout:
    """The readout of a loaded policy, refusing one that lacks a head the panel shows."""
    policy.set_training_mode(False)
    fe = policy.features_extractor
    mod = AssistReadout(policy)
    from agents.model.extra_obs_keys import required_extra_obs_keys
    extra = [e.key for e in required_extra_obs_keys(fe)]
    if extra:
        raise ReadoutError(f"the policy's forward reads obs keys {extra} the live reader does not produce")
    dim = int(policy.observation_space["observation"].shape[0])
    with torch.no_grad():
        policy.extract_features({"observation": torch.zeros(1, dim), "action_mask": torch.ones(1, 11)})
    missing: List[str] = [n for n in ("last_win_prob_logits", "last_flat_intent_logits", "last_flat_intent",
                                      "last_hypothesis", "last_move_belief_logits", "last_item_logits",
                                      "last_spread_nature_logits", "last_spread_belief") if getattr(fe, n, None) is None]
    if missing:
        raise ReadoutError(f"this model does not build {missing}: the add-on cannot show it")
    if fe.last_hypothesis.moves is None:
        raise ReadoutError("this model holds no move group for the opponent's active Pokemon")
    return mod


def run_row(mod: AssistReadout, row: np.ndarray, mask: np.ndarray) -> Dict[str, np.ndarray]:
    """One decision through the readout: name -> array without the batch axis."""
    obs = torch.as_tensor(np.array(row, dtype=np.float32, copy=True)[None])
    m = torch.as_tensor(np.asarray(mask, dtype=np.float32)[None])
    with torch.no_grad():
        outs = mod(obs, m)
    return {n: t[0].cpu().numpy() for (n, _), t in zip(OUTPUTS, outs)}
