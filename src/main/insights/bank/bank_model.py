"""The MODEL side of a trace-bank test. Run it with the code of the model's training pin on ``PYTHONPATH``:

    cd ~/.cache/gen3ai/h1_opp_t/pin_9e97cad5
    export PYTHONPATH=$PWD/src PYTHONDONTWRITEBYTECODE=1 CUDA_VISIBLE_DEVICES="" OMP_NUM_THREADS=1 MKL_NUM_THREADS=1
    python <script> <this directory> <out dir> ...          # the script loads pin_boot.py by path first

Everything about the observation is read from the extractor's own layout (:func:`obs_ix`); nothing is a typed
index. The model is loaded as the blind-spots audit loaded it (``main.prober.model.ProbeModel``, its ``lib.py``):
at the pin the audit reproduced the stored logits of the exact checkpoint, on main it did not.

* :data:`FINALS`, :func:`load_final`: the three X74 round-4 finals;
* :func:`obs_ix`, :func:`names`, :func:`prior_tables`: the layout, the move / species names, the prior table;
* :func:`trace_games`, :func:`read_game`, :func:`record_lines`: the banked eval traces of the X74 runs;
* :func:`pool_teams`: the training teams, as the pin's ``TeamLoader`` loads them;
* :func:`forward`: one no-grad forward -> the move belief of every opposing slot and the flat-intent forecast;
* :func:`prior_check`: the prior table against a forward with the move head zeroed.
"""
from __future__ import annotations

import glob
import gzip
import inspect
import json
import os
from typing import Any, Dict, List, Sequence, Tuple

import numpy as np
import torch

from main.insights.bank import bank_pure as P

torch.set_num_threads(1)

FINALS = {s: os.path.expanduser(f"~/gen3ai_archive/x74_swap_dose/finals/r4/rb_x74_swapdose_s{s}/final_model.zip")
          for s in (7371, 7372, 7373)}
#: Showdown's own move aliases that a pool paste uses (``deps/pokemon-showdown/data/aliases.ts``).
MOVE_ALIASES = {"wisp": "willowisp"}
RUN = "rb_x74_swapdose_s{seed}"


def models_dir() -> str:
    """The main checkout's ``models/`` (``utils.paths.main_models_dir``, which the pin has too); none raises."""
    from utils.paths import main_models_dir

    d = main_models_dir()
    if d is None:
        raise RuntimeError("no models/ run archive here (utils.paths.main_models_dir is None)")
    return str(d)


def load_probe(path: str) -> Any:
    """A checkpoint for a trace replay, whatever tree runs: a pin older than the gap policy has no ``use`` to declare
    (there the code IS the checkpoint's own); every later tree is told what the model is for."""
    from main.prober.model import ProbeModel

    if "use" not in inspect.signature(ProbeModel.load).parameters:
        at_an_old_pin = ProbeModel.load
        return at_an_old_pin(path, "cpu")
    return ProbeModel.load(path, "cpu", use="trace_replay")


def load_final(seed: int) -> Any:
    return load_probe(FINALS[seed])


def extractor(pm: Any) -> Any:
    return pm._policy.features_extractor


def obs_ix(fe: Any) -> P.ObsIx:
    """The opposing team's cells and the event window, from the extractor's layout and the encoder's constants."""
    import agents.observation.constants as C

    lay = fe.pokemon_encoder.layout
    part = lay["parts"]["opp_team"]
    n_slots, slot_dim = (int(x) for x in part["reshape"])
    sl = fe.unpack._slices["opp_team"]
    if (sl.start, sl.stop) != (int(part["start"]), int(part["end"])):
        raise RuntimeError("the layout and the unpacker disagree on the opposing team block")
    pk = lay["pokemon"]
    mv = pk["moves"]
    slots = mv["layout"]["slots"]
    sld = mv["layout"]["slot_layout"]
    ew = fe.unpack._slices["event_window"]
    if ew.start != int(lay["event_window_offset"]) or ew.stop - ew.start != int(lay["event_window_dim"]):
        raise RuntimeError("the layout and the unpacker disagree on the event window")
    if slot_dim - 1 != int(C.POKEMON_ACTIVE_OFFSET):
        raise RuntimeError("the active flag is not the last cell of a slot")
    ec = C.EventCol
    return P.ObsIx(
        opp_start=int(part["start"]), n_slots=n_slots, slot_dim=slot_dim,
        species=int(pk["species"]["offset"] + pk["species"]["layout"]["species_id"]["offset"]),
        move_slots=tuple(int(mv["offset"] + s["offset"]) for s in slots), move_slot_dim=int(slots[0]["dim"]),
        move_id=int(sld["id"]["offset"]), hp=int(pk["hp"]["offset"]), active=int(C.POKEMON_ACTIVE_OFFSET),
        last_action=int(C.POKEMON_LAST_ACTION_OFFSET), ew_start=int(ew.start), ew_n=int(lay["event_window_n"]),
        ew_dim=int(lay["event_token_dim"]), ev_type=int(ec.TYPE), ev_actor_side=int(ec.ACTOR_SIDE),
        ev_actor_species=int(ec.ACTOR_SPECIES), ev_move=int(ec.MOVE), ev_t_move=int(C.EVENT_T_MOVE),
        total_dim=int(lay["total_dim"]))


def names() -> Dict[str, Dict]:
    """move num <-> id and species num <-> id, from the data facade (typed Hidden Powers keep their own nums)."""
    from agents import gen3_data

    mv = {m: int(gen3_data.moves.get(m).num) for m in gen3_data.moves.raw() if gen3_data.moves.get(m)}
    sp = {s: int(gen3_data.species.get(s).num) for s in gen3_data.species.raw() if gen3_data.species.get(s)}
    return {"move_num": mv, "move_name": {v: k for k, v in mv.items()},
            "species_num": sp, "species_name": {v: k for k, v in sp.items()}}


def prior_tables(fe: Any) -> Dict[str, np.ndarray]:
    """The network's own prior: [S,M] per-move shares and logits, the learnable-move table (the candidate rule
    main's ``offpool_belief`` uses) and the Hidden Power family."""
    from agents.model import belief_tables as BT
    from agents.model.hypothesis_set import TYPED_HP_NUMS
    from agents.observation.moves import HIDDEN_POWER_MOVE_NUM

    mb = fe.move_belief
    if not getattr(mb, "prior_fusion", False):
        raise RuntimeError("the move belief has no prior fusion: there is no prior to compare with")
    probs = mb.move_prior_probs.double().numpy().copy()
    hp = np.zeros(probs.shape[1], dtype=bool)
    hp[[int(HIDDEN_POWER_MOVE_NUM), *(int(x) for x in TYPED_HP_NUMS)]] = True
    return {"probs": probs, "logits": mb.move_prior_logits.double().numpy().copy(),
            "legal": probs > 2.0 * float(BT._ILLEGAL_PROB), "hp_family": hp,
            "hp_num": np.array(int(HIDDEN_POWER_MOVE_NUM))}


# ------------------------------------------------------------------------------------------------ the traces
def trace_games(min_step: int = 0, seeds: Sequence[int] = (7371, 7372, 7373)) -> List[Dict[str, Any]]:
    """Every banked eval game of the X74 runs at or after ``min_step``, in a fixed order."""
    out, models = [], models_dir()
    for s in seeds:
        for d in sorted(glob.glob(f"{models}/{RUN.format(seed=s)}/eval_traces/step_*")):
            step = int(d.rsplit("_", 1)[1])
            if step < min_step:
                continue
            for f in sorted(glob.glob(d + "/*/*_states.npz")):
                out.append({"run": s, "step": step, "opp": f.split("/")[-2],
                            "name": os.path.basename(f)[: -len("_states.npz")], "states": f})
    return out


def read_game(g: Dict[str, Any]) -> Dict[str, Any]:
    """One game: its rows, its result, which side is ours, and both logged teams (species id, move ids)."""
    base = g["states"][: -len("_states.npz")]
    z = np.load(g["states"])
    from main.prober.core_trace import load_summary_meta

    meta = load_summary_meta(base + "_summary.json")
    recon = json.load(open(base + "_reconstruction.json"))
    log = recon["input_log"]
    if isinstance(log, str):
        import ast

        log = ast.literal_eval(log)
    teams, player = {}, {}
    for line in log:
        for side in ("p1", "p2"):
            pre = f">player {side} "
            if line.startswith(pre):
                d = json.loads(line[len(pre):])
                teams[side] = P.parse_packed_team(d["team"])
                player[d["name"]] = side
    me = meta["trace_source"]["trainee_side"]
    return {"obs": z["obs"], "mask": z["action_mask"], "actions": z["actions"], "result": meta["result"], "me": me,
            "me_by_name": player.get(recon.get("trainee_username")), "teams": teams,
            "commands": recon.get("commands", []),
            "records": {s: os.path.join(os.path.dirname(base), r) for s, r in meta["trace_source"]["records"].items()}}


def record_lines(path: str) -> List[str]:
    out = []
    with gzip.open(path, "rt") as fh:
        for line in fh:
            r = json.loads(line)
            if "text" in r:
                out.append(r["text"])
    return out


def pool_teams(nm: Dict[str, Dict]) -> Tuple[List[List[Tuple[int, Tuple[int, ...]]]], Dict[str, Any]]:
    """The training teams as the pin's ``TeamLoader`` loads them (its own ``data/teams``), as
    ``[(species num, move nums with Hidden Power folded)]`` per team, and what was read."""
    from utils.team_loader import TeamLoader
    from utils.team_packing import Teambuilder

    tl = TeamLoader()
    texts = tl.get_all_teams()
    hp = nm["move_num"][P.HIDDEN_POWER]
    teams, unknown = [], []
    for t in texts:
        team = []
        for m in Teambuilder.parse_showdown_team(t):
            sp = nm["species_num"].get(P.to_id(m.species or m.nickname))
            mv = []
            for x in m.moves:
                mid = P.fold_hp(P.to_id(x))
                mid = MOVE_ALIASES.get(mid, mid)
                n = hp if mid == P.HIDDEN_POWER else nm["move_num"].get(mid)
                if n is None:
                    unknown.append(mid)
                else:
                    mv.append(int(n))
            if sp is None:
                unknown.append(P.to_id(m.species or m.nickname))
            else:
                team.append((int(sp), tuple(sorted(set(mv)))))
        teams.append(team)
    info = {"base_dir": tl.base_dir, "teams": len(teams), "sample": len(tl.get_sample_teams()),
            "others": len(tl.get_other_teams()), "sets": sum(len(t) for t in teams),
            "distinct_teams": len({P.team_signature(t) for t in teams}), "unknown_names": sorted(set(unknown))}
    return teams, info


def game_team(team: Sequence[Tuple[str, Sequence[str]]], nm: Dict[str, Dict]) -> Dict[int, Tuple[int, ...]]:
    """A logged team -> species num -> its move nums, Hidden Power folded (a name the facade lacks raises)."""
    hp = nm["move_num"][P.HIDDEN_POWER]
    out = {}
    for sp, moves in team:
        out[int(nm["species_num"][sp])] = tuple(sorted({
            hp if P.fold_hp(m) == P.HIDDEN_POWER else int(nm["move_num"][MOVE_ALIASES.get(m, m)]) for m in moves}))
    return out


# ------------------------------------------------------------------------------------------------ forwards
def forward(pm: Any, obs: np.ndarray, mask: np.ndarray) -> Dict[str, np.ndarray]:
    """One no-grad forward. ``move_logits`` [B,6,M] is the belief every consumer reads (shown moves pinned, the
    Hidden Power channels a typed composition); ``intent`` [B,F] the flat-intent forecast as shares, with the
    move seats' nums and whether each seat is live."""
    pol = pm._policy
    fe = pol.features_extractor
    mt = torch.as_tensor(mask)
    with torch.no_grad():
        pol.get_distribution(pm._pin(torch.as_tensor(obs), mt))
        fi = fe.last_flat_intent
        return {"move_logits": fe.last_move_belief_logits.float().numpy().copy(),
                "intent": torch.softmax(fe.last_flat_intent_logits.float(), -1).numpy().copy(),
                "seat_nums": fi.seat_nums.numpy().copy(), "seat_on": fi.seat_on.numpy().copy(), "k": int(fi.k)}


def prior_check(pm: Any, obs: np.ndarray, mask: np.ndarray, ix: P.ObsIx) -> Dict[str, Any]:
    """Is "the belief with its learned correction zeroed" the prior table? A forward with the move head's weight
    and bias set to zero (restored afterwards) against ``move_prior_logits[species]`` with the shown moves pinned,
    on the REVEALED opposing slots, outside the Hidden Power family. Also the size of the learned correction."""
    fe = extractor(pm)
    mb = fe.move_belief
    tab = prior_tables(fe)
    o = P.read_opp(obs, ix)
    net = forward(pm, obs, mask)["move_logits"].astype(np.float64)
    w, b = mb.move_head.weight.data.clone(), mb.move_head.bias.data.clone()
    try:
        mb.move_head.weight.data.zero_()
        mb.move_head.bias.data.zero_()
        zero = forward(pm, obs, mask)["move_logits"].astype(np.float64)
    finally:
        mb.move_head.weight.data.copy_(w)
        mb.move_head.bias.data.copy_(b)
    again = forward(pm, obs, mask)["move_logits"].astype(np.float64)
    table = tab["logits"][np.clip(o["species"], 0, tab["logits"].shape[0] - 1)].astype(np.float64)   # [B,6,M]
    pinned = np.zeros(table.shape, dtype=bool)
    r, j, k = np.nonzero(o["shown"] > 0)
    pinned[r, j, o["shown"][r, j, k]] = True
    table = np.where(pinned, P.REVEAL_LOGIT, table)
    use = (o["species"] > 0)[:, :, None] & ~tab["hp_family"][None, None, :]
    free = use & ~pinned
    return {"rows": int(len(obs)), "revealed_slots": int((o["species"] > 0).sum()),
            "max_abs_zeroed_head_minus_table": float(np.abs(zero - table)[use].max()),
            "max_abs_restored_minus_first": float(np.abs(again - net).max()),
            "mean_abs_learned_correction": float(np.abs(net - table)[free & tab["legal"][np.clip(o["species"], 0, None)]].mean()),
            "max_abs_net_minus_pin_on_shown": float(np.abs(net - P.REVEAL_LOGIT)[use & pinned].max()) if (use & pinned).any() else None}
