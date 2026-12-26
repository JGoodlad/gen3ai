"""PLAIN-1 Amendment 1: what a plain network of production's COST would be. Counts the forward arithmetic and the parameters of plain
networks at the pin (CPU, no training), fits the cell times the 2026-12-25 profile measured to that arithmetic, and predicts each
candidate's cycle. PYTHONPATH=<pin>/src, cwd <pin>:   python size_candidates.py > size_candidates.log"""
import argparse
import json
from pathlib import Path

import torch
from torch.utils.flop_counter import FlopCounterMode

from agents.inference.service.decision import DecisionModule
from main.b1.arms import build_argv, resolved_namespace
from main.fresh_checkpoint import build_fresh_model

torch.set_num_threads(1)
HERE = Path(__file__).resolve().parent
PIN = "15136b61634b667bb9da5ccc6647ff9265238829"
LEVER = json.loads((HERE / "fresh_arm_plain1.json").read_text())["lever"]
CORE = LEVER[:LEVER.index("--d-model")]


def plain(d, layers, history=True):
    return [*CORE, "--d-model", str(d), "--trunk-ffn-dim", str(2 * d), "--trunk-layers", str(layers), *([] if history else ["--no-history-events"])]


def count(extra):
    c = build_argv("c", 5101, PIN, 50_000_000)
    k = c.index("--checkpoint-every-steps")
    if "--trunk-layers" in extra and "--allow-nonproduction-arch" not in extra:
        extra = [*extra, "--allow-nonproduction-arch"]
    m, _a, _p = build_fresh_model(1, args=argparse.Namespace(**resolved_namespace(c[:k] + extra + c[k:])))
    pol = m.policy
    pol.set_training_mode(False)
    obs = torch.zeros(4, pol.observation_space.spaces["observation"].shape[0])
    f = FlopCounterMode(display=False)
    with f:                                    # the counter tracks modules through autograd: grad stays on
        DecisionModule(pol)(obs, torch.ones(4, 11, dtype=torch.bool))
    return sum({id(p): p.numel() for p in pol.parameters()}.values()), f.get_total_flops() / 4 / 1e6


# measured: update_s (ten passes), collection_s, on this card: the profile of 2026-12-25; the toy is a run (review §2.3)
MEASURED = {"plain 128x2 no history (the toy)": (plain(128, 2, False), 9.2, None), "plain 256x3": (plain(256, 3), 28.05, 18.05),
            "plain 384x4 no history": (plain(384, 4, False), 31.14, None)}
CAND = {"plain 256x4": plain(256, 4), "plain 288x4": plain(288, 4), "plain 320x3": plain(320, 3), "plain 320x4": plain(320, 4),
        "plain 352x3": plain(352, 3), "plain 384x3": plain(384, 3)}
PROD_CYCLE = 69.02
rows = {n: (*count(a), u, c) for n, (a, u, c) in MEASURED.items()}
xs = [(r[1], r[2]) for r in rows.values()]
mx, my = sum(x for x, _ in xs) / 3, sum(y for _, y in xs) / 3
b = sum((x - mx) * (y - my) for x, y in xs) / sum((x - mx) ** 2 for x, _ in xs)
a = my - b * mx
print(f"update_s = {a:.2f} + {b:.4f} x forward MFLOP, from the three measured plain updates; residuals " + ", ".join(f"{y - a - b * x:+.2f}" for x, y in xs))
f256 = rows["plain 256x3"][1]
wait, rest = 8.73, 18.05 - 8.73        # the measured collection: the card's part scales with arithmetic (assumed), the rest does not
for n, (p, f, u, c) in rows.items():
    print(f"MEASURED {n:34s} {p:>10,} parameters {f:6.0f} MFLOP | update {u:5.1f}" + (f" collection {c:.1f} rho {(u + c) / PROD_CYCLE:.2f}" if c else ""))
for n, arg in CAND.items():
    p, f = count(arg)
    lo, hi = rest + wait, rest + wait * f / f256
    u = a + b * f
    print(f"ESTIMATE {n:34s} {p:>10,} parameters {f:6.0f} MFLOP | update {u:5.1f} collection {lo:.1f} to {hi:.1f} rho {(u + lo) / PROD_CYCLE:.2f} to {(u + hi) / PROD_CYCLE:.2f}")
p, f = count([])
print(f"production {p:,} parameters {f:.0f} MFLOP | measured cycle {PROD_CYCLE}")
