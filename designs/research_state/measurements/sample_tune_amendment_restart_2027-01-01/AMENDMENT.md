ORCHESTRATOR-GO: the orchestrator, 2027-01-01, by the brief of this unit: "a planned stop for a reboot is a valid restart, disclosed with any steps trained twice", and "Ship Part 1 to main as soon as its tests and the static tier pass"

# SAMPLE-TUNE, Amendment 1: a fork stopped for a reboot is resumed (2027-01-01, before any game of either meter)

To [`../sample_tune_2026-12-31/PREREG.md`](../sample_tune_2026-12-31/PREREG.md) §5.3. Written by an agent of the orchestrator's. **It changes no lever, gate, bar, seed, label, file or game count.** It says when a
half-finished fork may go on, with which command, and how the guards are read across the restart. The registration's folder is not edited: its driver is sourced by [`resume.sh`](resume.sh) here.

**What was known when it was written.** No `rb_samp_*` fork has finished, and no game of the 32, of U or of Kakuna has been played by one. While copying a checkpoint's sidecar the agent's screen showed fork 1's own
in-training evaluation block (the trainer writes it into every sidecar). PREREG §5.3 says those lines are not a meter here. Nothing below uses them, and they are not repeated.

## What happened

The owner rebooted the machine to play. `rb_samp_s7381` was asked to stop at 11:17:51 PST on 2027-01-01, after 7,185 s. It saved `final_model_interrupted.zip` at step 466,682,236 and its launcher ended with exit 0; the driver ended on
its HOLD. The save's rate is the schedule's own at exactly that step, so the last update had finished: **no step of this stop is trained twice, and none is lost.**
**The graphics driver changed across the stop:** fork 1 ran on NVIDIA 595.112.07 before it and runs on 595.112.13 (kernel 7.0.0-56) after it; forks 2 and 3 run on .13 throughout. By the machine's package log the
three controls (trained 2026-12-24 and 25) ran on .07, so this is one more difference between a fork and its control, which the registration did not have. A minor driver release is not expected to change what is learned;
**that is not tested**, and the read says so.

## The rules

1. **A valid restart.** A fork whose last launch ended because someone asked for the stop (launcher exit 0, or 9 when the stop could not save), or because the power went (no END line), goes on from its newest sound save. A fork may be
   resumed any number of times. **Not covered, and still a HOLD and a ruling of its own:** a crash (any other exit, or a `final_model_exception.zip` in the run), a GPU fault, a VOID start.
2. **A sound save** is COOL's §5.4: a periodic or forced checkpoint, or `final_model_interrupted.zip`, never `final_model_exception.zip`. Checked by [`resume_tools.py`](resume_tools.py) `pick`: the zip and its anchor copy (`.magnet.pt`) read whole;
   the sidecar carries `handoff_lr` 6.977041180841337e-05 and this training pin; its rate lies on the registered schedule at its own step. Of the sound ones, the one with the most steps.
3. **The command** is the fork's registered one with the value of `--model` replaced by that save, and nothing else (H1's Amendment 3 did the same). For fork 1:

   ```
   python -m main.launcher --restart-interval-hours 24 --pin-commit aa8e613f4585573448a9f58b4539531e8825312f --model /home/goodlad/dev/gen3ai/models/rb_samp_s7381/final_model_interrupted.zip --steps 480000170 --device cuda --trunk-precision fp32 --seed 7381 --run-name rb_samp_s7381 --anneal-lr-start-steps 460000000 --anneal-min-lr 1e-6 --team-mix smogon32_v1@ALL:0.4 --team-mix-sides trainee
   ```

   It is not typed by hand: `resume.sh go <lease token file> <lease owner>` checks, dry-runs, records and starts it, then runs the fork's guards and boundary step, then the driver's own `run` for the forks that are left.
4. **The guards across a restart**, decided now:

   | guard | read how |
   |---|---|
   | starts | as registered, over every launch of the fork. The first start names the parent; each later one a sound save of the fork's own |
   | record, curve | as registered, unchanged. `curve` keeps the later launch's rows where a step range was trained twice, and holds them to the same schedule |
   | log counts | as registered, over the launches' logs joined in order: the line `No persisted handoff_lr on resume` still exactly once in all |
   | **config** | the registered comparison fails after any restart. It is read with exactly three traces put back: `model` (must be a save in the fork's own run dir), `_recipe_record_role` (`fork` → `restart`), and the label of where three knobs were read, their values equal. **Any other key is a FAIL and the fork is VOID.** The list is what H1's fork 3, the one real resume on these lineages, left in its record |
   | **games by team** | the same band, 0.55 to 0.65 of the control's. The steps are those really played into the run's table: a resume from a save behind the table plays some again, one from a save ahead of it lost the games between |

5. **Hard stops count a fork's launches together.** 7.0 h a fork, by hand as registered (`resume.sh` writes the clock time as `STOP-BY`); 19.0 GPU-h over all launches. A launch cut by a power loss counts to its last write.
6. **A fork that died before its first sound save** (fork 1's first came 35 minutes after its launch, start-up included) is set aside, not resumed: `resume.sh set-aside N` moves its run dir and logs to the archive, and the driver launches it again from its parent. Its hours count.
7. **Disclosed at the read,** for each restart: the save, its step, the steps trained twice, the hours. `resume.sh` writes them to `driver.status` (`RESUME-FROM`) and to `resume_s738N.session<k>.json` beside it.

## What a restart does not carry over

The network, the optimizer, the schedule, the anchor copy and its refresh clock, the step count and the opponents' pool are restored. Random draws are not: the trainer seeds a new segment from the seed and the step, so games after a resume are
new ones and not a replay. Games in flight are dropped. A power cut costs the steps since the last checkpoint: up to 1M, about 15 minutes.

## Checked, and not

- [`resume_test.py`](resume_test.py), 30 tests: saves with planted damage; the guards on real banked records with planted defects; and a whole `go` with a stand-in launcher, for a clean stop, a power cut, a second stop, a crash, a fault and a re-seeded schedule.
- The real dry run of fork 1's command on a copy of its save, at the pin: role RESTART, +13,317,934 steps, 480,000,170 the target, the schedule TYPED. Its only refusals were the test shell's (card hidden, low priority). The pin's own parser on both command lines differs in `model` alone.
- **Not run:** this resume with the real launcher on the card. H1's fork 3 was resumed by the same command form on 2026-12-24.
- COOL's smoke at the pin (its `smoke.log`) restarted a killed run from a checkpoint and its rate stayed on the schedule; the restart from an interrupted save rests on COOL §5.4's reading of the code and on this fork's sidecar.
