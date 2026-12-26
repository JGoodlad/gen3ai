"""The SPECTATOR side of a trace-bank test: decision rows built from a public log (or from a past-self game pushed
through the spectator view) by the blind-spots audit's pipeline at the model's training pin, and one forward of
several finals that keeps the move belief at chosen (row, slot) pairs and the flat-intent forecast of every row.

Run with the pin's code on ``PYTHONPATH`` and a ``live_reader`` built from the pin's Rust sources
(``$POKESIM_LIVE_READER_BIN``; see ``run_stage_b.sh``). The pipeline is the audit's
(``model_blindspots_2026-12-25/intent_cal/scan_spec.py``): ``main.x50_r1.points.decision_points`` for the viewer,
``main.x50_r1.extract.read_spectator`` (a ``LiveReader`` opened with no team), and one ``prefix_guard`` a seat.
"""
from __future__ import annotations

from typing import Any, Dict, List, Optional, Sequence, Tuple

import numpy as np

from main.insights.bank import bank_model as BM
from main.insights.bank import bank_pure as P

def refusal_types() -> Tuple[type, ...]:
    """Errors after which a seat is refused (counted) and the reader restarted, as the audit did."""
    from main.live.reader import ReaderRefusal
    from main.x50_r1 import extract as E
    from main.x50_r1 import spectate as S
    from main.x50_r1.points import PointError

    return (ReaderRefusal, PointError, S.SpectateError, E.LabelError, E.GuardError, RuntimeError, KeyError, IndexError)


def public_lines(text: str) -> List[str]:
    from main.live.replay_scan import battle_lines

    return battle_lines(text)


def read_seat(reader: Any, lines: Sequence[str], seat: str, name: str, guard_key: str) -> Dict[str, np.ndarray]:
    """One viewer seat's decisions over public lines: rows, masks, the decision points, turns, forced flags; the
    audit's one prefix guard (a mismatch raises ``GuardError``)."""
    from main.x50_r1 import extract as E
    from main.x50_r1.points import decision_points

    pts = decision_points(list(lines), seat)
    read = E.read_spectator(reader, lines, seat, name, points=pts)
    n = len(read.rows)
    if n:
        k = E.guard_index(guard_key, seat, n)
        E.prefix_guard(reader, lines, seat, name, pts, k, read.rows[k])
    return {"obs": np.stack(read.rows).astype(np.float32) if n else np.zeros((0, 0), np.float32),
            "mask": np.stack(read.masks).astype(bool) if n else np.zeros((0, 0), bool),
            "pos": np.array(read.pos, np.int32), "turn": np.array(read.turn, np.int32),
            "forced": np.array(read.forced, bool), "placeholder": np.array(read.placeholder, bool)}


def trace_spectator_lines(records: Dict[str, str]) -> List[str]:
    """A banked game's two seat records merged into the public log a spectator would see."""
    from main.x50_r1 import spectate as S

    _, s1 = S.read_stream(records["p1"])
    _, s2 = S.read_stream(records["p2"])
    return S.spectator_view(public_lines("\n".join(s1)), public_lines("\n".join(s2))).lines


def player_name(lines: Sequence[str], seat: str) -> str:
    from main.x50_r1 import extract as E

    return E.player_info(lines).get(seat, {}).get("name") or seat


def forward_keep(models: Dict[int, Any], obs: np.ndarray, mask: np.ndarray, keep_rows: np.ndarray, keep_slots: np.ndarray,
                 boom_nums: Sequence[int], batch: int = 256, intent: bool = True) -> Dict[int, Dict[str, np.ndarray]]:
    """Each final over ``obs``: the belief logits [len(keep), M] at the (row, slot) pairs to keep, the logits of the
    ``boom_nums`` moves for every opposing slot [R, 6, len(boom)], and the flat-intent shares with their seats."""
    out: Dict[int, Dict[str, np.ndarray]] = {}
    for seed, pm in models.items():
        keep, boom, it, sn, so = [], [], [], [], []
        k = None
        for lo in range(0, len(obs), batch):
            f = BM.forward(pm, obs[lo: lo + batch], mask[lo: lo + batch])
            sel = (keep_rows >= lo) & (keep_rows < lo + batch)
            keep.append(f["move_logits"][keep_rows[sel] - lo, keep_slots[sel]])
            boom.append(f["move_logits"][:, :, list(boom_nums)])
            if intent:
                it.append(f["intent"].astype(np.float32))
                sn.append(f["seat_nums"])
                so.append(f["seat_on"])
            k = f["k"]
        d = {"keep": np.concatenate(keep) if keep else np.zeros((0, 0), np.float32),
             "boom": np.concatenate(boom) if boom else np.zeros((0, 6, len(boom_nums)), np.float32)}
        if intent:
            d.update(intent=np.concatenate(it), seat_nums=np.concatenate(sn), seat_on=np.concatenate(so), k=np.array(k))
        out[seed] = d
    return out


def moment_truth(sp_num: int, final: Optional[Sequence[str]], shown: Sequence[int], move_num: Dict[str, int],
                 hp_num: int) -> Tuple[List[int], int]:
    """The protocol's final shown moves of the Pokemon as nums (folded Hidden Power = ``hp_num``) and a code:
    0 = four moves and the moment's shown set a subset (truth); 1 = not a subset; 2 = fewer than four;
    3 = more than four; 4 = no protocol Pokemon of that species (or the side held a species twice);
    5 = a move name the facade lacks."""
    if final is None:
        return [], 4
    nums = [int(hp_num) if P.fold_hp(m) == P.HIDDEN_POWER else move_num.get(m) for m in final]
    if any(x is None for x in nums):
        return [], 5
    nums = sorted(set(int(x) for x in nums))
    if not set(int(x) for x in shown) <= set(nums):
        return nums, 1
    if len(nums) < 4:
        return nums, 2
    if len(nums) > 4:
        return nums, 3
    return nums, 0
