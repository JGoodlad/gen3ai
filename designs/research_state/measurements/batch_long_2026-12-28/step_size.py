"""BATCH-LONG (DRAFT §1.2): what four times the batch does to the size of a step, from banked logs and a two-line model.
A record. ``PYTHONPATH=<this checkout>/src python step_size.py``. Reads four training scalars of banked runs through
``main.ops.run_ref.scalar_events``; no game result.

1. MEASURED: how the policy change per update (KL) follows the learning rate on this line, from COOL's three forks (the
   only runs of the line whose rate moved by more than two notches), and where it meets the controller's band [0.005, 0.02].
2. MODEL: Adam divides each step by a running size of the gradient, the root of v, whose memory is 1 / (1 - 0.999) = 1,000
   steps = 50 updates at 20 steps an update. With r = the noise ratio at the old batch, v = 1/r + 1 before and 1/r + 1/4
   after (noise variance a row unchanged, four times the rows). So: the size of a step after the switch, while v still
   remembers the old batch; then drift and wander per row trained on, against the old batch at the same learning rate."""
import math
import statistics as st
from pathlib import Path

from main.ops.run_ref import scalar_events

MODELS = Path("/home/goodlad/dev/gen3ai/models")
LO, HI = 0.005, 0.02
pts = []
print("1. MEASURED, COOL's forks: KL per update against the learning rate of that update")
for s in (7381, 7382, 7383):
    ev = scalar_events(MODELS / f"rb_cool_s{s}", ["train/learning_rate", "train/approx_kl"])
    kl = {e.step: e.value for e in ev["train/approx_kl"]}
    pts += [(e.value, kl[e.step]) for e in ev["train/learning_rate"] if e.step in kl and e.step > 460_300_000]
h = 6.977041180841337e-05
for a, b in ((0.9, 1.01), (0.7, 0.9), (0.5, 0.7), (0.35, 0.5), (0.25, 0.35), (0.15, 0.25), (0.08, 0.15), (0.03, 0.08)):
    v = [k for lr, k in pts if a <= lr / h < b]
    print(f"   rate {a:4.2f} to {min(b, 1):4.2f} of the start: median KL {st.median(v):.4f}  (n {len(v)})")
top = [(math.log(lr), math.log(k)) for lr, k in pts if lr / h >= 0.25]
mx, my = st.fmean(x for x, _ in top), st.fmean(y for _, y in top)
slope = sum((x - mx) * (y - my) for x, y in top) / sum((x - mx) ** 2 for x, _ in top)
below = sorted(lr / h for lr, k in pts if k < LO)
print(f"   KL goes as (rate)^{slope:.2f} above a quarter of the start; it is first under the band's lower edge {LO} at "
      f"{below[-1]:.2f} of the start (median of the rows under it {st.median(below):.2f})")
print("\n2. MODEL, by noise ratio r at the old batch: the size of a step after the switch over its settled size, by steps trained")
print("      r | at once | +10M | +20M | +30M | +40M | mean over +40M | +80M || drift and wander a row, settled | with the transient, over +40M")
for r in (5.0, 13.0, 22.0, 35.0):
    old, new = 1 / r + 1, 1 / r + 0.25
    f = lambda m: math.sqrt(new / (new + (old - new) * math.exp(-(m * 1e6 / 393216 * 20) / 1000)))
    mean = st.fmean(f(x / 10) for x in range(0, 401))
    drift, wander = 0.25 * math.sqrt(old / new), math.sqrt(0.25) * 0.5 * math.sqrt(old / new)
    assert abs(drift - wander) < 1e-12
    print(f"   {r:4.0f} | {f(0):7.2f} | {f(10):4.2f} | {f(20):4.2f} | {f(30):4.2f} | {f(40):4.2f} | {mean:14.2f} | {f(80):4.2f} || {drift:32.2f} | {drift * mean:.2f}")
print("   Drift and wander fall by the SAME factor: under this model four times the batch at one learning rate is the old")
print("   batch at about half the rate (Adam's square-root rule). COOL's forks trained at 0.51 to 0.60 of their control's.")
