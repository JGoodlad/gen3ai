# Training — THE TRAILING MAGNET (`--magnet-kl-coef`, `gen3_magnet_kl_v1`) and THE ANNEALED ANCHOR (`--magnet-anneal-steps`)

**Owner of:** `src/agents/training/magnet.py` (the term, the magnet's state, the sidecar, the collector's side), the
three flags, and the magnet's seams in the collector, the checkpoint commit, R1 and `train()`'s eager tail. §10 is the
annealed anchor (GROW-1's hand-over from a distilled checkpoint to PPO; OFF by default, used once, by its stage B, §10). Experiment CE-3d / X35-A4, task T56.
**OFF by default.** Its screen is READ, PASS
([`../research_state/measurements/ce3d_magnet_screen_2026-11-11/PREREG.md`](../research_state/measurements/ce3d_magnet_screen_2026-11-11/PREREG.md) §16):
three forks of P\* with the magnet IN PLACE OF the entropy bonus (`--ent-coef 0 --magnet-kl-coef 0.05`, §2's swap),
trained at a BACKPORT of this lever onto the production side pin (tag `ce3d-pin-9e97cad5`, `main.x35.batch.CE3D_PIN`;
config v161 there, the two fields un-versioned; the first launch at the backport's first commit, tag
`ce3d-pin-333a73dd` = `batch.CE3D_MAGNET_PIN`, died at step 0 in the startup fit check, §4). Against the eight banked C0
finals head to head: **D +3.97 pp, 90 % interval [+3.31, +4.63]**; label ENT-LOW (end entropy 0.49 nats against C0's
1.01). Against X67's three finals (reported, deciding nothing): **+1.01 pp [−0.12, +2.13]**, read "the swap's gain
over C0 is plausibly the lower uniform push alone". The PASS licenses REGISTERING a follow-up (`--ent-coef 0` with no
magnet, at the same pin, on new seeds). That follow-up, **X70**, is READ 2026-11-22: **`ANCHOR-ADDS`**
([`../research_state/measurements/x70_ent0_control_2026-11-13/PREREG.md`](../research_state/measurements/x70_ent0_control_2026-11-13/PREREG.md) §15).
Four forks at `--ent-coef 0` with NO magnet (kit arm `x70`, the swap's argv minus `--magnet-kl-coef 0.05`) at the same
pin played the three swap forks head to head on the card: the swap ahead by **+0.73 pp, 90 % interval [+0.22, +1.23]**
(Welch df 5.00; 96,000 games, one look). Labels: `ENT-BELOW-SWAP` (the no-magnet forks ended at 0.463–0.477 nats, each
below every swap fork's 0.484–0.496, so the reading is "the anchor OR its entropy level") and `LR-MOVED` on all four
forks (the KL controller cut their rate three times against the swap's once). Reported, deciding nothing: the
no-magnet forks beat the eight C0 finals by +3.00 pp [+2.48, +3.51], beside the swap's own +3.97 over the same
finals (two crosses, the earlier one on the CPU; no interval on their difference). No β = 0 fork collapsed with no regulariser over 20M steps. The class licenses REGISTERING the
matched-realised-entropy arm first (a small entropy bonus tuned to end near 0.49 nats, against the swap); it is
proposed, not registered. Nothing moves a recipe, and the flags stay OFF.

```
loss += β · mean over rows of KL(π_θ(·|s) ‖ π_mag(·|s))       β = --magnet-kl-coef (unset = 0 = OFF)
```

`π_mag` (the magnet) is a frozen copy of the policy's own weights. It is replaced by the current weights at the first
update boundary at or after `--magnet-refresh-steps` env steps since it was last set (unset = 2,000,000). The entropy
bonus is untouched: the term sits beside it.

## 1. Where it comes from, and what it is not

- **Magnetic Mirror Descent** (Sokota et al., ICLR 2023, arXiv:2206.05825) regularises every policy step toward a
  magnet with the REVERSE KL, KL(π ‖ ρ). A uniform magnet is exactly the entropy bonus PPO already has; a magnet that
  trails the policy moves the fixed point from a regularised (quantal-response) equilibrium toward a Nash equilibrium.
  Its deep form is PPO plus a reverse-KL loss term, which is what this is.
- **R-NaD / DeepNash** (Perolat et al., *Science* 2022, arXiv:2206.15378) is the same idea as a reward transform,
  −η · log(π / π_reg), with π_reg replaced every Δm steps.
- **Not taken from R-NaD:** the interpolation between two consecutive regularisation policies (the magnet here jumps
  at a refresh), and the opponent-side term of the reward transform (the loss regularises the learner's own
  distribution only). Neither paper's convergence result is claimed for this spelling; **UNVERIFIED:** that a
  trailing magnet damps our treadmill is CE-3d's question, not a property of the build.

## 2. The direction, and what β does to the entropy bonus

The term is KL(π ‖ π_mag), the expectation under the LEARNER's distribution (MMD's and R-NaD's direction). Over a
row's legal actions

```
KL(π ‖ π_mag) = −H(π) − Σ_a π(a) · log π_mag(a)
```

so β is two things at once: **β more weight on the entropy bonus's own gradient**, and a cross-entropy pull toward the
magnet. At the card's β = 0.05 beside `ent_coef` 0.05 the entropy gradient's weight is 0.10. An arm that reads the
pull alone needs an entropy-matched control (`--ent-coef 0.10` and no magnet), or the swap
`--ent-coef 0 --magnet-kl-coef 0.05` (MMD's own form: the uniform magnet replaced by the trailing one at the same
weight; the registered screen's arm, whose loss is the unchanged recipe's plus the cross-entropy term). The swap is
still two effects on the policy: the pull is zero at π = π_mag, so it also removes the standing push toward uniform.
`magnet_learner_test.py` pins the identity: against a masked-uniform magnet the term's gradient is the entropy
bonus's at `ent_coef + β`.

## 3. Legal actions only

Both distributions are the masked ones over the row's own legal set, the mask the row was played under: the
learner's from R1's own forward (`masked_categorical`), the magnet's from T2 on the same observation and mask.
`reverse_kl_rows` sums legal entries only; an illegal entry contributes exactly 0 to the value and (two `where`s, so
no 0 · ∞) to the gradient, whatever the column holds there. A non-finite value on a LEGAL entry of the magnet's column
is `NonFiniteLearnerError` at the fill (FATAL_NONFINITE), never repaired.

## 4. Where the magnet's log-probabilities come from

T2, at the fill. With β > 0 `RustEnvDecl.magnet` declares ONE more T2 slot: the last declared (after eval's), in the
trainee's slot group, at the trainee's full bucket. At each fill the collector serves every row of the filled buffer
through it once (`RustCollector._fill` → `magnet.fill_column`, in flushes of at most the declared arena) and writes
`RolloutBuffer.magnet_logp`, `[n_steps, n_envs, n_actions]` float32 with 0.0 on illegal entries. The column rides the
buffer's `get` beside its rows in every device-batch mode, and R1 reads it as a tenth argument.

**The startup fit check serves its own column.** The update-fit check's dry update (`update_fit.dry_update`, CUDA,
before any rollout) runs one real `train()` on a fixture rollout that no fill made. It serves the fixture's rows
through the same slot (`update_fit.FILL_INPUTS` → `fill_column`), so that update trains with the term and the pass's
memory is in the measured demand (`learner_lifecycle.md` "The fill's inputs"). It records no `magnet/*` meter. Before
2026-11-11 the fixture had no column, and every β > 0 launch on CUDA died there at step 0 (CE-3d's first fork).

**R1 never runs a second forward.** The alternative, a frozen-copy forward per micro-batch inside the update, costs a
whole extra forward of every epoch (ten per rollout at production's `n_epochs`); one T2 pass per rollout is the cheap
spelling. Cost on the GPU: one more full-bucket slot of CUDA-graph captures and one more weight copy on the card, and
one extra inference pass over the buffer per rollout. **Measured (CE-3d's three forks, PREREG §16.7):** `magnet/forward_ms`
median 3,505 to 3,517 ms a rollout, ≈ 4.9 % of a ≈ 71 s iteration, against the task card's estimate of ≈ +3 %; the
`time/fps` comparison with C0 is across pins, days and CPU load, not a controlled one. The fit check passed on the
card three times (`update_fit.json` written, no OOM).

T2 serves the fp32 function; production's R1 runs a bf16 trunk. So with the magnet equal to the current weights the
term is a small positive floor, not 0, on a bf16 run: at most ≈ 0.010 nats, the first update's `train/magnet_kl` after
a refresh in the CE-3d forks (PREREG §16.7; an upper bound, since it already holds that update's own drift). On an fp32 learner it is exactly 0.0
(`magnet_learner_test.py`).

**Compile.** β = 0 keeps R1's nine-argument call, so the compiled program, its cache key and the gate fixture are
unchanged. β > 0 appends the column, and `magnet_kl_coef` joins the compile key only when set
(`COMPILE_ARG_KEYS_WHEN_SET`). The compile gate's fixture column is the masked uniform, not a real magnet.

## 5. The cadence

An update boundary is the top of the next collection: the loop calls `RustCollector.after_update` once the update
counter has moved, at the env step the last fill ended on. There `magnet.refresh_if_due` compares the magnet's age
(`num_timesteps` minus the step it was set at) with the cadence. At or past it, the magnet becomes the weights the
learner just stepped to, and T2's magnet slot is reloaded with them (`magnet@<step>`).

- The cadence counts total env steps, and a collection's count is the decisions the core played, not
  `n_envs × n_steps`. A refresh therefore lands up to one rollout after the nominal step.
- **A restart can delay one refresh by one rollout.** The last update of a process has no boundary after it. A
  refresh due exactly there waits for the first boundary of the next process.
- A static magnet (R-NaD's anchor, or "P\* forever" on a fork) is a cadence the run never reaches. An ANNEALED anchor
  (§10) is static by rule: `Magnet.due` is never true while an anneal is declared.

## 6. The state, the sidecar, a resume and a fork

The magnet is ONE host (CPU) copy of the served weights plus the env step it was set at (`Magnet`, held as
`model._magnet`). It is not a module of the policy (every reader and strict load would carry a second network) and it
is not in the checkpoint zip. It is a **sidecar**, `<checkpoint stem>.magnet.pt`, written atomically by
`run_io.commit_checkpoint` right after the zip and before the caller's sidecars and `latest.txt`. So every resumable
checkpoint of a magnet run carries its magnet, at the cost of one more weight copy per checkpoint on disk.

What a `--model` launch does (`magnet.attach`, called before the Rust env's startup because the collector declares
the slot iff the learner holds a magnet):

| the launch | the magnet |
|---|---|
| fresh | the initial weights, set at step 0 |
| the checkpoint has a sidecar | the sidecar's weights and step (its age survives the restart) |
| a same-run resume, the run recorded β > 0, no sidecar | **REFUSED** (`MagnetError`, FATAL_CONFIG): the file was lost, and re-seeding would change the regulariser mid-run |
| a fork, or the lever turned on at this launch, no sidecar | the loaded weights at the loaded step, announced on the `[MAGNET]` line |

A sidecar is also refused when it was set after the checkpoint's own step, when its keys are not this policy's, or
when it cannot be read. **Snapshots and `best_model` files carry no sidecar** (they are not written by the commit
protocol), so a fork from one seeds a new magnet. The per-run thinning deletes a checkpoint's sidecar with its zip
(`python -m main.ops.archive_grooming.dryrun --thin-run`, `designs/research_state/models_retention_policy.md`).

Both flags are recorded in `model_config.json` (config v170: `magnet_kl_coef`, `magnet_refresh_steps`) and inherited
on a flagless resume or fork; a typed value wins.

**UNVERIFIED on the card** (PREREG §16.9, CE3D-R4): a resume WITH the sidecar (no CE-3d fork restarted), a β = 0
learner at the backport pin, and the play-pin row of PREREG §4.3.

## 7. Refusals

| combination | why | where |
|---|---|---|
| β > 0 with `--fork-fraction > 0` | the column is served for the buffer's played rows only; the fork arm appends successor rows | `magnet.validate_decl` (`RustEnvDecl`), and `combination_checks` `magnet_kl_vs_fork_arm` |
| β > 0 with `--overlap-collect` | the magnet's pass runs on the main thread at the fill, while the overlap's worker owns the T2 flush | the same two places, `magnet_kl_vs_overlap_collect` |
| β > 0 and no column in the buffer | a run that would train without its regulariser | `MagnetError` in `PPO._magnet_args`, `ValueError` in `micro_step` |
| β > 0 and the startup dry update has nothing to serve its fixture's column (no magnet, no collector, no slot) | the fit check would measure an update without the term | `FillInputMissing` in `update_fit.provide_fill_inputs`, before `train()` |
| β < 0, or a cadence ≤ 0 | not a regulariser | the parser |
| `--magnet-anneal-steps` > 0 with β = 0, or an anneal < 0 | an anneal scales a term that must exist | `combination_checks` `magnet_anneal_needs_magnet_kl`, the parser, and `MagnetError` in `magnet.attach` |

## 8. Telemetry

| tag | producer | reads |
|---|---|---|
| `train/magnet_kl` | `ppo.train` | the term's mean KL (nats) over the update's micro-batches, before β |
| `magnet/age_steps` | `magnet.fill` | env steps since the magnet was set, at this fill |
| `magnet/refreshes` | `magnet.fill` | refreshes this process has made |
| `magnet/forward_ms` | `magnet.fill` | wall time of the magnet's pass over the buffer |

| `train/magnet_coef` | `ppo.train` | the weight in force for the update, β · w; only with `--magnet-anneal-steps` (§10) |

None is emitted with the magnet off. `train/magnet_kl` rising toward the cadence and dropping at a refresh is the
expected saw-tooth; a flat ≈ 0 between refreshes means the policy is not moving.

## 9. Tests (each fails on revert)

- `agents/training/magnet_test.py`: the term against a hand sum; illegal entries inert in value and gradient; the
  direction and the entropy split; the cadence; the sidecar's place in the commit order; the resume and fork table of
  §6; the refusals; the flags, the version fields and the migration; the compile key.
- `agents/training/magnet_learner_test.py`: β = 0 is R1's nine-argument call and reproduces the recorded fp32 learner
  golden bit for bit even with a column in the buffer; β > 0 against the learner's own log-probs is exactly 0; against
  the masked uniform it is `log n_legal − H` and the entropy bonus's gradient.
- `agents/training/rust_rollout/magnet_integration_test.py` (`slow`, real core and real T2): the slot is last and
  never the trainee's; the column is the magnet's legal-only log-probs; frozen between refreshes; refreshed at the
  boundary whose age reaches the cadence; a resume into a new learner and collector serves the same column bit for
  bit; a whole `learn()` logs the meters with the replayed ages; the startup dry update, in the launch's order,
  trains on the column the real slot serves for its fixture and leaves the learner, the live buffer and the first
  real rollout as they were.
- `agents/training/update_fit_test.py`: the dry update with β > 0 trains with the term on a served column and
  restores exactly; with nothing to serve it, it refuses by name before `train()`; `check_update_fits`' CUDA branch
  is driven on the CPU learner with the lever on.
- `agents/training/magnet_anneal_test.py` (§10): the weight against hand values; an annealed anchor is never due; the
  phase changes at the right step (active at age N − 1, expired at age N, the expired anchor still saved and never
  re-seeded by a resume or a fork); the update at weight w is the constant-coefficient β · w update and not the β
  one; at age 0 nothing is folded; weight 0 in the crossing process and in the next process is the recorded fp32
  golden bit for bit; the refusals; the flag's class.
- `agents/training/rust_rollout/magnet_integration_test.py` (`slow`): an annealed anchor's slot is never reloaded
  across update boundaries past the refresh cadence; a process that starts past the anneal declares no magnet slot
  and fills no column.

## 10. The annealed anchor (`--magnet-anneal-steps N`, `gen3_magnet_anneal_v1`)

**OFF by default (0). Used once: GROW-1's stage B, three students, 2026-12-30 to 2027-01-01, gate B `NOT-AHEAD`** ([result](../research_state/measurements/grow1_stage_b_2027-01-01/RESULT.md): the route lost to plain continuation; what the anchor did is not separated). Built for GROW-1's stage B
([`../research_state/reviews/scale_and_architecture_2026-12-24.md`](../research_state/reviews/scale_and_architecture_2026-12-24.md) §3.5;
the staged form Loxias describes: PPO with a KL anchor to the distilled checkpoint annealed 1 → 0, then plain PPO).

```
loss += β · w · mean over rows of KL(π_θ(·|s) ‖ π_anchor(·|s))      w = max(0, 1 − age / N)
```

- **The anchor is the magnet, static.** `age` is `num_timesteps` minus the step the magnet was set at. On a fork of
  a file with no sidecar (a distilled run has no magnet) §6 seeds the magnet at the loaded weights and the loaded
  step, so the anneal starts at weight β on the distilled checkpoint. While an anneal is declared the magnet is never
  refreshed and `--magnet-refresh-steps` is unused.
- **Direction.** The magnet's: KL(π ‖ π_anchor), the learner's expectation. §2 holds with β · w for β: at weight 1 the
  term carries a full entropy-bonus gradient beside its pull, and both vanish together.
- **The weight is saved state.** `w` is a function of the env step and the magnet's `step`, which the sidecar holds
  (§6). It is read once per `train()`, at the step the fill ended on, so every micro-batch of an update has one
  weight and a resume lands on the weight the uninterrupted run had.
- **Where it is applied.** R1 folds β · KL at its DECLARED β, a compile-time constant (`check_r1_declared` refuses a
  coefficient that moved). `train()` adds `(w − 1) ·` R1's own magnet term in the eager tail
  (`ppo_step.md`, fold 9), with no forward of its own. R1's program, its compile key and the gate fixture are those
  of a constant β. At `w = 1` nothing is folded.
- **The end.** At age ≥ N the weight is exactly 0.0. The process that crosses it keeps the slot and the column and
  folds the term at weight 0: the term's cotangent is exactly 0, so its gradients are plain PPO's bit for bit. The
  NEXT process start finds the anchor expired (`Magnet.active` False): no T2 slot, no column, R1's coefficient 0
  (`magnet.effective_coef`), no fill input for the startup fit check. Both make the same update
  (`magnet_anneal_test.py`). The expired anchor stays the run's state and its sidecar is written with every
  checkpoint, so a resume of the run is not refused (§6's lost-sidecar rule) and a fork of that checkpoint does not
  re-anchor. A fork of a snapshot or a `best_model` file carries no sidecar and DOES seed a new anchor at full weight
  (§6's fork row): type `--magnet-kl-coef 0` on such a fork to continue plain.
- **Records.** `--magnet-anneal-steps` is a RECORDED run flag (`main/train/launch_flags.py`): a restart and a fork
  restore it from the source run's `metadata.json` unless it is typed, beside the inherited β.
- **What reads the declared β, not β · w:** the grad-balance and per-term noise probes re-run R1, so during an
  anneal their `magnet` share is the term at β. `train/magnet_kl` is the KL before any weight.
- **Cost.** A fold on R1's loss makes `train()` take the full K9(c) loss check with its own host read on every
  micro-batch while 0 < w < 1 or w = 0 in-process (`ppo.train`: `loss is not _mo.loss`), where a plain update defers
  that read to the optimizer step. On the card the fold ran on the compiled R1 route (GROW-1's memory cell: 256 wide,
  micro-batch 1,024, 66.6 to 69.0 s an update, the anchor's pass 4.85 s); its own cost was not separated.
- **With the advantage filter** (`--adv-filter-fraction`, `ppo_step.md` "The advantage filter"): allowed. The filter
  chooses the rows the buffer serves and the anchor's column is gathered with them, so the term is taken over the
  kept rows, as the filter puts every loss term on them; `w` does not depend on the selection
  (`magnet_anneal_test.py`).
