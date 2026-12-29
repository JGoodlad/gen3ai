# GROW-1, Amendment 1 (2026-12-29, before any strength number of a student is read)

To [`../grow1_2026-12-24/PREREG.md`](../grow1_2026-12-24/PREREG.md). It has a folder of its own because stage A is running and nothing is
committed to the registration's folder under a live driver. **It changes no launch, no bar and no rule of the driver.** It fixes how a
failure would be read, and what has to happen before anything follows from one. Written by the orchestrator.

## What was found

PREREG §3.3 named it as UNVERIFIED: how low the learning-rate controller settles while a student distils. It settles about ten times down.

| student 1, mean over the million steps from | 0M | 3M | 6M | 9M | 12M |
|---|---:|---:|---:|---:|---:|
| learning rate | 2.9e-4 | 1.5e-4 | 7.6e-5 | 3.8e-5 | 2.8e-5 |
| `train/approx_kl` (the student's own movement an update) | 0.132 | 0.080 | 0.044 | 0.025 | 0.019 |
| first-pass agreement with the teacher | 0.548 | 0.731 | 0.760 | 0.772 | 0.777 |
| first-pass KL from the teacher (nats) | 0.79 | 0.43 | 0.36 | 0.33 | 0.32 |

The controller aims at an `approx_kl` of 0.01 and cuts the rate by 1.2 whenever its running mean is over 0.02. That is a trust region for
policy-gradient steps. Here the loss is a regression onto a fixed teacher, 96 optimizer steps an update, and moving is the purpose. The rate stopped
falling only when the movement came down to 0.02. The registered stop measure was then met at 12.5M steps (agreement gained 0.0047 over the
last 2M steps, bar 0.005).

**So the plateau has two explanations and this run cannot separate them:** the student is as close as this route brings it, or it stopped
closing because its rate was cut. Nothing here says a higher rate would copy better: that is not tested.

## What is fixed now, before the look

1. **The driver goes on as registered**: student 1's look, students 2 and 3, gate A at -1.0 pp. A `CONTINUE` is read exactly as registered.
2. **A `STOP` at student 1's look, or a `STOP-ROUTE`, is NOT read as "online distillation did not copy the teacher"** while every student was trained at a rate the
   controller had cut. It reads: "with this controller, the copy was not close enough". It does not end the experiment: it is a HOLD.
3. **The second 20M does not start from the cut rate.** A plain resume keeps the saved rate, so as written it would repeat the confound. If gate A reads
   `SECOND-20M`, the driver is stopped before that leg and the leg's rate schedule is registered first, by a further dated amendment.
4. **Any changed schedule** is registered before it trains, is chosen on the training meters above and never on a cross's number, and stays inside stage A's
   26 GPU-h. The owner is told of it first.
5. The three students of one gate share one recipe. If a changed schedule is used, it is used for all three.
